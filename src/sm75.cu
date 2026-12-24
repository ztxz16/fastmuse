#include "device.cuh"
#include <cuda_fp16.h>
#include <cublasLt.h>

namespace fastmuse {
// Preserve the checkpoint formats. K/V are stored in the same FP16
// representation the attention MMA consumes, avoiding repeated conversion.
// Turing tensor cores accept FP16 inputs and accumulate in FP32.
struct DensePlans {
    cublasHandle_t blas{};
    cublasLtHandle_t lt{};
    // Prefer complete waves on the narrow O and Down shards. The algorithms
    // are optional: revalidate tile support and scratch size with the
    // installed toolkit, otherwise keep the normal GemmEx heuristic.
    struct Tile {
        cublasLtMatrixLayoutOpaque_t a{}, b{}, c{};
        cublasLtMatmulDescOpaque_t op{};
        cublasLtMatmulAlgo_t algo{};
        bool choose(cublasLtHandle_t handle, int m, int n, int k) {
            // Avoid a short final wave. The narrower tile benefits O
            // at medium batch sizes. No split-K or reduced accumulation.
            if (m < 256 || (m < 1024 && n != F && n != Packed / 2) || (n == F && m >= 4096) ||
                (k == F && m < 4096))
                return false;
            bool narrow = n == H / 2 && k == Q && (m == 1024 || m == 2048);
            int id = narrow ? 21 : 5;
            int tile = narrow ? CUBLASLT_MATMUL_TILE_64x128 : CUBLASLT_MATMUL_TILE_128x128;
            int swizzle = narrow ? 0 : 1;
            if (cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F, CUDA_R_16F,
                                       CUDA_R_32F, CUDA_R_32F, id, &algo) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile,
                                                     sizeof(tile)) ||
                cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swizzle,
                                                     sizeof(swizzle)))
                return false;
            GPU(cublasLtMatrixLayoutInit(&a, CUDA_R_16F, k, n, k));
            GPU(cublasLtMatrixLayoutInit(&b, CUDA_R_16F, k, m, k));
            GPU(cublasLtMatrixLayoutInit(&c, CUDA_R_32F, n, m, n));
            GPU(cublasLtMatmulDescInit(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
            cublasOperation_t trans = CUBLAS_OP_T;
            GPU(cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
            cublasLtMatmulHeuristicResult_t check{};
            return cublasLtMatmulAlgoCheck(handle, &op, &a, &b, &c, &c, &algo, &check) ==
                       CUBLAS_STATUS_SUCCESS &&
                   check.state == CUBLAS_STATUS_SUCCESS && check.workspaceSize <= BlasBytes;
        }
    };
    // All GEMMs reuse the same buffers. Capture each shape once so the
    // cuBLASLt heuristic never allocates memory while the engine is sealed.
    struct Entry {
        int m, n, k;
        cudaGraphExec_t exec;
    };
    Entry table[128]{};
    int count = 0;
    void prepare(Device &d, int m, int n, int k) {
        require(!sealed() && count < 128, "Too many Turing GEMM plans");
        float alpha = 1, beta = 0;
        Tile tile;
        bool tuned = tile.choose(lt, m, n, k);
        cudaGraph_t graph;
        GPU(cudaStreamBeginCapture(d.stream, cudaStreamCaptureModeThreadLocal));
        if (tuned)
            GPU(cublasLtMatmul(lt, &tile.op, &alpha, weight, &tile.a, input, &tile.b, &beta, output, &tile.c,
                               output, &tile.c, &tile.algo, d.t.blasSpace, BlasBytes, d.stream));
        else
            GPU(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, weight, CUDA_R_16F, k, input,
                             CUDA_R_16F, k, &beta, output, CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        GPU(cudaStreamEndCapture(d.stream, &graph));
        auto &e = table[count++];
        e = {m, n, k, nullptr};
        GPU(cudaGraphInstantiate(&e.exec, graph, 0));
        GPU(cudaGraphDestroy(graph));
    }
    void launch(Device &d, int rows, int n, int k) {
        for (int i = 0; i < count; ++i) {
            auto &e = table[i];
            if (e.m == bucket(rows) && e.n == n && e.k == k) {
                GPU(cudaGraphLaunch(e.exec, d.stream));
                return;
            }
        }
        require(false, "Unplanned Turing GEMM shape");
    }
    __half *weight{}, *input{};
    float *output{};
};

void createPlans(Device &d) {
    d.plans = new DensePlans;
    GPU(cublasCreate(&d.plans->blas));
    GPU(cublasLtCreate(&d.plans->lt));
    GPU(cublasSetStream(d.plans->blas, d.stream));
}
// Interleave one stripe at a time before serving the first request.
constexpr int PackRows = 1024;
void planTuring(Device &d, Allocation &arena, int m, bool peer) {
    auto &p = *d.plans;
    const int tp = peer ? 2 : 1;
    const size_t weights = std::max(size_t(F) * H * (2 / tp), d.draft.fc ? size_t(H) * H * DraftLayers : 0);
    p.weight = arena.take<__half>(weights);
    p.input = arena.take<__half>(size_t(m) * (d.draft.fc ? H * DraftLayers : F));
    p.output = arena.take<float>(size_t(m) * 2 * F / tp);
    if (!arena.ptr)
        return;
    GPU(cublasSetWorkspace(p.blas, d.t.blasSpace, BlasBytes));
    for (int rows = 32; rows <= m; rows *= 2) {
        p.prepare(d, rows, Packed / tp, H);
        p.prepare(d, rows, H / tp, Q);
        p.prepare(d, rows, 2 * F / tp, H);
        p.prepare(d, rows, H / tp, F);
        if (d.draft.fc) {
            p.prepare(d, rows, Rank, H);
            p.prepare(d, rows, 2 * DraftKV, H);
            p.prepare(d, rows, H, H * DraftLayers);
            p.prepare(d, rows, Dynamic, H);
            p.prepare(d, rows, DraftQKV, H);
            p.prepare(d, rows, H, Q);
            p.prepare(d, rows, H, F);
        }
    }
}
void freePlans(Device &d) {
    if (!d.plans)
        return;
    for (int i = 0; i < d.plans->count; ++i)
        GPU(cudaGraphExecDestroy(d.plans->table[i].exec));
    GPU(cublasDestroy(d.plans->blas));
    GPU(cublasLtDestroy(d.plans->lt));
    delete d.plans;
}

namespace {
__device__ __forceinline__ unsigned halves(unsigned u) {
    __half2 h = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<__nv_bfloat162 *>(&u)));
    return *reinterpret_cast<unsigned *>(&h);
}
__device__ __forceinline__ unsigned fp8Pair(unsigned v) {
    return ((v & 0x007f007fu) << 7) | ((v & 0x00800080u) << 8);
}
__device__ __forceinline__ void mma(float4 &p, unsigned a, unsigned b, unsigned x) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(p.x), "+f"(p.y), "+f"(p.z), "+f"(p.w)
                 : "r"(a), "r"(b), "r"(x));
}

// Interleave 16 rows so a warp reads consecutive sectors of the same
// weight tile. One scale group per FP8 row, one MMA fragment per BF16 row.
// This is a permutation only. Both decode and prefill consume this layout.
template <int Width> __device__ __forceinline__ int offset(int row, int k, int col) {
    return (row & ~15) * k + (col / Width * 16 + row % 16) * Width + col % Width;
}
template <class T, int Width> __global__ void interleave(const T *src, T *dst, int k) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * (16 / sizeof(T));
    *reinterpret_cast<uint4 *>(dst + offset<Width>(i / k, k, i % k)) =
        *reinterpret_cast<const uint4 *>(src + i);
}
template <class T, int Width> void packWeights(Device &d, T *w, int n, int k) {
    // Chunking keeps the temporary footprint within the prefill workspace.
    constexpr int Rows = PackRows;
    static_assert(size_t(Rows) * H * DraftLayers <= size_t(F) * H);
    auto *src = reinterpret_cast<T *>(d.plans->weight);
    for (int i = 0; i < n; i += Rows) {
        auto *dst = w + size_t(i) * k;
        size_t bytes = size_t(std::min(Rows, n - i)) * k * sizeof(T);
        GPU(cudaMemcpyAsync(src, dst, bytes, cudaMemcpyDeviceToDevice, d.stream));
        interleave<T, Width><<<bytes / (16 * 128), 128, 0, d.stream>>>(src, dst, k);
    }
}

// Each warp accumulates disjoint K tiles of the same 16x8 output.
// Decode the E4M3 bit pattern as half / 256, then apply the compensation
// together with the checkpoint's scale after each 128-element dot.
template <bool FP8, int Tiles, bool Product = false>
__global__ void small(const B *x, const void *weight, const float *scales, B *y, int m, int n, int k,
                      B *mirror = nullptr) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int row = lane / 4, col = lane % 4, base = blockIdx.x * (Product ? 8 : 16);
    int r = base + row, t = blockIdx.y * (8 * Tiles);
    float4 sum[Tiles] = {};
#pragma unroll 2
    for (int g = warp; g < k / 128; g += 4) {
        float4 block[Tiles] = {};
        const int j = g * 128 + col * 2;
        if constexpr (FP8) {
#pragma unroll
            for (int chunk = 0; chunk < 2; ++chunk) {
                int off = g * 128 + chunk * 64 + col * 16;
                auto *w = static_cast<const unsigned char *>(weight);
                uint4 u = loadStreaming(w + offset<128>(r, k, off));
                uint4 v = loadStreaming(w + offset<128>(r + (Product ? F / 2 : 8), k, off));
#pragma unroll
                for (int b = 0; b < Tiles; ++b) {
                    const B *xp = x + size_t(min(t + 8 * b + row, m - 1)) * k + off;
                    uint4 l = *reinterpret_cast<const uint4 *>(xp);
                    uint4 h = *reinterpret_cast<const uint4 *>(xp + 8);
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        unsigned a = reinterpret_cast<unsigned *>(&u)[p];
                        unsigned c = reinterpret_cast<unsigned *>(&v)[p];
                        uint2 values =
                            p < 2 ? reinterpret_cast<uint2 *>(&l)[p] : reinterpret_cast<uint2 *>(&h)[p - 2];
                        mma(block[b], fp8Pair(__byte_perm(a, 0, 0x4140)), fp8Pair(__byte_perm(c, 0, 0x4140)),
                            halves(values.x));
                        mma(block[b], fp8Pair(__byte_perm(a, 0, 0x4342)), fp8Pair(__byte_perm(c, 0, 0x4342)),
                            halves(values.y));
                    }
                }
            }
            float s = scales[size_t(r / 128) * (k / 128) + g] * 256.f;
            float u = Product ? scales[size_t((r + F / 2) / 128) * (k / 128) + g] * 256.f : s;
#pragma unroll
            for (int b = 0; b < Tiles; ++b) {
                sum[b].x += block[b].x * s;
                sum[b].y += block[b].y * s;
                sum[b].z += block[b].z * u;
                sum[b].w += block[b].w * u;
            }
        } else {
            auto *w = static_cast<const B *>(weight);
#pragma unroll
            for (int p = 0; p < 16; ++p) {
                int off = j + p * 8;
                unsigned a = halves(*reinterpret_cast<const unsigned *>(w + offset<8>(r, k, off)));
                unsigned c = halves(
                    *reinterpret_cast<const unsigned *>(w + offset<8>(r + (Product ? F / 2 : 8), k, off)));
#pragma unroll
                for (int b = 0; b < Tiles; ++b) {
                    auto *xp = x + size_t(min(t + b * 8 + row, m - 1)) * k + off;
                    mma(sum[b], a, c, halves(*reinterpret_cast<const unsigned *>(xp)));
                }
            }
        }
    }
    __shared__ float4 partial[Tiles][4][32];
#pragma unroll
    for (int b = 0; b < Tiles; ++b)
        partial[b][warp][lane] = sum[b];
    __syncthreads();
    if (warp < Tiles) {
        float4 out = partial[warp][0][lane];
#pragma unroll
        for (int i = 1; i < 4; ++i) {
            auto val = partial[warp][i][lane];
            out.x += val.x;
            out.y += val.y;
            out.z += val.z;
            out.w += val.w;
        }
        int tok = t + 8 * warp + 2 * col;
        auto store = [&](int t, float a, float b) {
            if (t >= m)
                return;
            if constexpr (Product) {
                float gate = float(B(a)), up = float(B(b));
                B val = B((gate / (1.f + expf(-gate))) * up);
                y[t * n + r] = val;
                mirror[t * n + r] = val;
            } else {
                B va = B(a), vb = B(b);
                y[t * n + r] = va;
                y[t * n + r + 8] = vb;
                if (mirror) {
                    mirror[t * n + r] = va;
                    mirror[t * n + r + 8] = vb;
                }
            }
        };
        store(tok, out.x, out.z);
        store(tok + 1, out.y, out.w);
    }
}
__global__ void toHalf(const B *src, __half *dst, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size / 2)
        reinterpret_cast<unsigned *>(dst)[i] = halves(reinterpret_cast<const unsigned *>(src)[i]);
}
__global__ void expand(const uint8_t *w, const float *scales, __half *dst, int k) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    int i = id * 4;
    unsigned a = *reinterpret_cast<const unsigned *>(w + offset<128>(i / k, k, i % k));
    auto s = __float2half2_rn(256.f * scales[(i / k / 128) * (k / 128) + (i % k) / 128]);
    unsigned l = fp8Pair(__byte_perm(a, 0, 0x4140)), h = fp8Pair(__byte_perm(a, 0, 0x4342));
    __half2 lo = __hmul2(*reinterpret_cast<__half2 *>(&l), s);
    __half2 hi = __hmul2(*reinterpret_cast<__half2 *>(&h), s);
    *reinterpret_cast<uint2 *>(dst + i) =
        make_uint2(*reinterpret_cast<unsigned *>(&lo), *reinterpret_cast<unsigned *>(&hi));
}
__global__ void expandBf(const B *w, __half *dst, int k) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    auto v = *reinterpret_cast<const uint4 *>(w + offset<8>(i / k, k, i % k));
    *reinterpret_cast<uint4 *>(dst + i) = make_uint4(halves(v.x), halves(v.y), halves(v.z), halves(v.w));
}
__global__ void toBf(const float *src, B *dst, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size)
        dst[i] = B(src[i]);
}
template <bool FP8> void gemm(Device &d, const void *w, const float *scales, int m, int n, int k) {
    auto &p = *d.plans;
    if (m < bucket(m))
        GPU(cudaMemsetAsync(p.input + size_t(m) * k, 0, size_t(bucket(m) - m) * k * sizeof(__half), d.stream));
    if constexpr (FP8)
        expand<<<n * k / 1024, 256, 0, d.stream>>>(static_cast<const uint8_t *>(w), scales, p.weight, k);
    else
        expandBf<<<n * k / 2048, 256, 0, d.stream>>>(static_cast<const B *>(w), p.weight, k);
    p.launch(d, m, n, k);
}
template <bool FP8>
void linear(Device &d, B *x, const void *w, const float *scales, B *y, int m, int n, int k, int stride = 0,
            B *mirror = nullptr) {
    auto &p = *d.plans;
    if (m <= TuringSmallRows || (!FP8 && (stride || n == Vocab || n == 2 * F))) {
        if (!stride)
            stride = n;
        if (m <= 8)
            small<FP8, 1><<<n / 16, 128, 0, d.stream>>>(x, w, scales, y, m, stride, k, mirror);
        else
            small<FP8, 2>
                <<<dim3(n / 16, (m + 15) / 16), 128, 0, d.stream>>>(x, w, scales, y, m, stride, k, mirror);
        return;
    }
    toHalf<<<(m * k + 511) / 512, 256, 0, d.stream>>>(x, p.input, m * k);
    gemm<FP8>(d, w, scales, m, n, k);
    toBf<<<(m * n + 255) / 256, 256, 0, d.stream>>>(p.output, y, m * n);
}
} // namespace
void packTuring(Device &d) {
    // The model is loaded before the workspace exists. Reorder once after
    // planning, on each owning stream, before any warmup or graph capture.
    auto pack = [&](Device &rank, bool right) {
        for (auto &l : d.model.layer)
            for (auto w : {l.qkv, l.o, l.gateup, l.down})
                packWeights<uint8_t, 128>(rank, right ? w.other : w.w, w.n / (d.peer ? 2 : 1), w.k);
        if (!right)
            packWeights<B, 8>(rank, d.model.head, Vocab, H);
        auto &draft = d.draft;
        if (!draft.fc || right)
            return;
        packWeights<B, 8>(rank, draft.fc, H, H * DraftLayers);
        packWeights<B, 8>(rank, draft.selector, Rank, H);
        for (auto &l : draft.layers) {
            for (int j = 0; j < 2; ++j)
                packWeights<B, 8>(rank, l.kernel[j], Dynamic, H);
            packWeights<B, 8>(rank, l.qkv, DraftQKV, H);
            packWeights<B, 8>(rank, l.o, H, Q);
            packWeights<B, 8>(rank, l.gateup, 2 * F, H);
            packWeights<B, 8>(rank, l.down, H, F);
        }
    };
    pack(d, false);
    if (d.peer) {
        GPU(cudaSetDevice(d.peer->device));
        pack(*d.peer, true);
        GPU(cudaStreamSynchronize(d.peer->stream));
        GPU(cudaSetDevice(d.device));
    }
    GPU(cudaStreamSynchronize(d.stream));
}
void dense(Device &d, B *x, B *w, B *y, int m, int n, int k) {
    linear<false>(d, x, w, nullptr, y, m, n, k);
}
void projectTuring(Device &d, Matrix w, B *x, B *y, int m) {
    linear<true>(d, x, w.w, w.s, y, m, w.n, w.k);
}
} // namespace fastmuse
