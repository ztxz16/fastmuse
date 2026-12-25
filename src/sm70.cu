#include "device.cuh"
#include <cuda_fp16.h>
#include <cublasLt.h>
#include <mma.h>
#include <type_traits>
#include <cuda.h>

namespace fastmuse {
#include "norm.cuh"
#include "storage70.cuh"

// All scratch is shared across layers. The FP8 checkpoint is the only resident
// copy of the target projections. Dense prefill expands one stripe at a time.
struct Fanout {
    B *left{}, *right{};
    template <class T> __device__ void send(int offset, T v) const {
        if (left) {
            *reinterpret_cast<T *>(left + offset) = v;
            *reinterpret_cast<T *>(right + offset) = v;
        }
    }
};

struct DensePlans {
    Fanout fan, attention, residual;
    B *kvTail{};
    cublasHandle_t blas{};
    cublasLtHandle_t lt{};
    B *packedHead{};
    bool compactDraft = false;
    __half *input{}, *weight{}, *converted{};
    float *output{};
    // Prefill broadcasts from one producer to either one or three peers.
    cudaStream_t writers[3]{};
    cudaEvent_t computed{}, saved[3]{};
    __half *features{}, *mid{};
    // Bind the GEMM directly to its producer when it already outputs FP16.
    __half *normalized{}, *intermediate{}, *attended{};
    __half *operand(int k, bool fp8 = false) const {
        if (fp8 && normalized) {
            if (k == H)
                return normalized;
            if (k == Q && attended)
                return attended;
            return intermediate;
        }
        if (features && k == H * DraftLayers)
            return features;
        if (mid && k == F)
            return mid;
        return converted;
    }
    // 2560 columns keep the 80 SMs of a V100 busy at 1024 input rows.
    // The same scratch covers a half-width stripe of the 5H draft input.
    static constexpr int stripe = 2560;
    int maxRows = 0;
    struct Partner {
        Device rank;
        Allocation scratch;
        cudaEvent_t ready{}, done{};
    } *partner = nullptr;
    struct Plan {
        int rows, cols, k;
        __half *source;
        cudaGraphExec_t exec;
    };
    std::vector<Plan> graphs;
    int step(int k) const { return k > F ? stripe / 2 : stripe; }

    // Fit irregular prompts without rounding the entire prefill to a power of two.
    static int gemmRows(int rows) { return rows <= 512 ? bucket(rows) : (rows + 127) / 128 * 128; }

    // Ranks in the heuristic list were measured with CUDA 12.8 on V100.
    // Driver/library combinations can return different lists or no entry at all.
    static int preferredLtIndex(int rows, int width, int k) {
        if (width == 768 && k == F && rows >= 4096)
            return 1;
        if (width == 1920 && k == H && rows >= 4096)
            return 4;
        if (width == 512 && k == H && rows == 4096)
            return 1;
        if (width == 1536 && k == H && rows == 4096)
            return 2;
        if (width == 384 && k == Q && rows == 4096)
            return 1;
        if (width == 768 && k == Q && rows == 4096)
            return 2;
        return -1;
    }

    bool captureLt(Device &d, int rows, int width, int k, __half *source, cudaGraph_t &graph) {
        int idx = preferredLtIndex(rows, width, k);
        if (idx < 0 || !lt)
            return false;

        cublasLtMatmulDesc_t op{};
        cublasLtMatrixLayout_t a{}, b{}, c{};
        cublasLtMatmulPreference_t pref{};
        cublasOperation_t transpose = CUBLAS_OP_T;
        size_t space = BlasBytes;
        cublasLtMatmulHeuristicResult_t choices[16]{};
        int count = 0;
        float alpha = 1.f, beta = 0.f;
        auto launch = [&] {
            return cublasLtMatmul(lt, op, &alpha, weight, a, source, b, &beta, output, c, output, c,
                                  &choices[idx].algo, d.t.blasSpace, space, d.stream);
        };
        // Try the chosen plan once before starting capture. On any setup error
        // keep the regular cuBLAS path and release only initialized descriptors.
        bool ok = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transpose,
                                                 sizeof(transpose)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatrixLayoutCreate(&a, CUDA_R_16F, k, width, k) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatrixLayoutCreate(&b, CUDA_R_16F, k, rows, k) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatrixLayoutCreate(&c, CUDA_R_16F, width, rows, width) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &space,
                                                       sizeof(space)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulAlgoGetHeuristic(lt, op, a, b, c, c, pref, 16, choices, &count) ==
                      CUBLAS_STATUS_SUCCESS &&
                  idx < count && choices[idx].state == CUBLAS_STATUS_SUCCESS &&
                  choices[idx].workspaceSize <= space && launch() == CUBLAS_STATUS_SUCCESS;
        if (ok) {
            GPU(cudaStreamBeginCapture(d.stream, cudaStreamCaptureModeThreadLocal));
            GPU(launch());
            GPU(cudaStreamEndCapture(d.stream, &graph));
        }
        if (pref)
            cublasLtMatmulPreferenceDestroy(pref);
        if (c)
            cublasLtMatrixLayoutDestroy(c);
        if (b)
            cublasLtMatrixLayoutDestroy(b);
        if (a)
            cublasLtMatrixLayoutDestroy(a);
        if (op)
            cublasLtMatmulDescDestroy(op);
        return ok;
    }
    void prepareWidth(Device &d, int maxRows, int width, int k, bool target = false) {
        if (width <= 0)
            return;
        __half *source = operand(k, target);
        for (int rows = target ? 512 : 32; rows <= maxRows; rows = gemmRows(rows + 1)) {
            bool found = false;
            for (auto &g : graphs)
                found |= g.rows == rows && g.cols == width && g.k == k && g.source == source;
            if (found)
                continue;
            cudaGraph_t graph;
            float alpha = 1.f, beta = 0.f;
            bool usedLt = target && captureLt(d, rows, width, k, source, graph);
            if (!usedLt) {
                GPU(cudaStreamBeginCapture(d.stream, cudaStreamCaptureModeThreadLocal));
                GPU(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, width, rows, k, &alpha, weight, CUDA_R_16F, k,
                                 source, CUDA_R_16F, k, &beta, output, CUDA_R_16F, width, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                GPU(cudaStreamEndCapture(d.stream, &graph));
            }
            cudaGraphExec_t exec;
            GPU(cudaGraphInstantiate(&exec, graph, 0));
            GPU(cudaGraphDestroy(graph));
            graphs.push_back({rows, width, k, source, exec});
        }
    }
    void prepare(Device &d, int maxRows, int n, int k, bool target = false) {
        int limit = step(k);
        for (int width : {limit, n % limit})
            if (width > 0 && width <= n)
                prepareWidth(d, maxRows, width, k, target);
    }
    void launch(Device &d, int m, int n, int k, __half *source) {
        int rows = gemmRows(m);
        for (auto &g : graphs)
            if (g.rows == rows && g.cols == n && g.k == k && g.source == source) {
                GPU(cudaGraphLaunch(g.exec, d.stream));
                return;
            }
        require(false, "Missing SM70 GEMM plan");
    }
};

namespace {
void preloadPrefill();
void preloadNorm();
} // namespace
B *voltaTail(Device &d, Layer &layer, int heads) {
    return d.plans->kvTail + size_t(&layer - d.model.layer) * d.batch * 2 * heads * 16 * D;
}
int voltaAttentionRows(const Device &d, B *&first, B *&second) {
    first = d.plans->attention.left;
    second = d.plans->attention.right;
    return d.plans->maxRows;
}
// The projection reader consumes a separate tile sequence for each rank.
// Keep all checkpoint pointers and column strides, including TP4's midpoint.
template <int Ranks> static void packRank(Device &d, Device &rank, bool right, int part, bool release = false) {
    constexpr size_t head = size_t(Vocab / Ranks) * H;
    constexpr size_t outProj = size_t(H / Ranks) * Q;
    constexpr size_t gates = size_t(2 * F / Ranks) * H;
    constexpr size_t down = size_t(H / Ranks) * F;
    auto &p = *rank.plans;
    GPU(cudaSetDevice(rank.device));
    p.packedHead = (right ? d.model.otherHead : d.model.head) + part * head;
    compactMatrix<head>(rank, p.packedHead, release);
    if (d.draft.fc) {
        for (auto &l : d.draft.layers) {
            compactMatrix<outProj, Q>(rank, (right ? l.otherO : l.o) + part * outProj, release);
            compactMatrix<gates>(rank, (right ? l.otherGate : l.gateup) + part * gates, release);
            compactMatrix<down, F>(rank, (right ? l.otherDown : l.down) + part * down, release);
        }
        p.compactDraft = true;
    }
    GPU(cudaSetDevice(d.device));
}

void createPlans(Device &d) {
    initAttentionTuring();
    preloadPrefill();
    preloadNorm();
    d.plans = new DensePlans;
    GPU(cublasCreate(&d.plans->blas));
    GPU(cublasSetStream(d.plans->blas, d.stream));
    if (cublasLtCreate(&d.plans->lt) != CUBLAS_STATUS_SUCCESS)
        d.plans->lt = nullptr;
    if (d.model.embed && !d.peer && d.gg.target == GGLayout::None && d.gg.draft == GGLayout::None) {
        cudaPointerAttributes attrs{};
        GPU(cudaPointerGetAttributes(&attrs, d.model.embed));
        packRank<1>(d, d, false, 0, attrs.type == cudaMemoryTypeHost);
    }
}
void freePlans(Device &d) {
    if (d.plans) {
        if (auto *p = d.plans->partner) {
            GPU(cudaSetDevice(p->rank.device));
            freePlans(p->rank);
            GPU(cudaStreamDestroy(p->rank.stream));
            GPU(cudaEventDestroy(p->done));
            GPU(cudaSetDevice(d.device));
            GPU(cudaEventDestroy(p->ready));
            delete p;
        }
        for (auto &g : d.plans->graphs)
            GPU(cudaGraphExecDestroy(g.exec));
        if (d.plans->computed) {
            GPU(cudaEventDestroy(d.plans->computed));
            for (int i = 0; i < 3; ++i) {
                if (!d.plans->writers[i])
                    break;
                GPU(cudaStreamDestroy(d.plans->writers[i]));
                GPU(cudaEventDestroy(d.plans->saved[i]));
            }
        }
        if (d.plans->lt)
            GPU(cublasLtDestroy(d.plans->lt));
        GPU(cublasDestroy(d.plans->blas));
        delete d.plans;
    }
}
bool selectTuringTP(const GGFiles &files, GGWeights &) {
    return !files.target && !files.assistant;
}
void loadQ8(const void *, void *, size_t, int, int, cudaStream_t) {
    require(false, "Q8 tiles are specific to SM75");
}
void planTuring(Device &d, Allocation &arena, int m, bool peer, bool direct, bool secondary) {
    auto &p = *d.plans;
    p.maxRows = m;
    // Keep the engine's cache stride. An incomplete 16-row tile needs
    // one aligned slot per layer. Secondary cache sizes are assigned
    // after this allocation pass, so reserve their small tails up front.
    if ((secondary && direct) || (!secondary && ((d.model.layer[0].cap | d.model.layer[3].cap) & 15)))
        p.kvTail = arena.take<B>(size_t(L) * d.batch * 2 * (direct ? 1 : 2) * 16 * D);
    int widest = (d.draft.fc || d.draft.capacity) ? H * DraftLayers : F;
    if (direct) {
        size_t elems = size_t(m) * H;
        if (secondary)
            elems = std::max((size_t(m) * 2 + 4) * H, size_t(std::min(m, TuringSmallRows)) * H * DraftLayers);
        p.input = arena.take<__half>(elems);
    }
    p.weight = arena.take<__half>(size_t(p.stripe) * F);
    if (!peer && d.gg.target == GGLayout::None && d.gg.draft == GGLayout::None) {
        // Gate/up is fused. Split its unused 6H staging area into the 5H
        // draft feature capture and one H buffer for ordinary projections.
        // FC and Down may convert their inputs in place at the last use.
        static_assert(2 * F >= (DraftLayers + 1) * H);
        if (arena.ptr) {
            p.converted = reinterpret_cast<__half *>(d.t.gateup);
            if (d.draft.fc) {
                d.draft.features = d.t.gateup;
                p.features = p.converted;
                p.converted += size_t(m) * H * DraftLayers;
                p.mid = reinterpret_cast<__half *>(d.t.mid);
            }
            // Attention and prefill GEMMs are sequential on the same stream.
            static_assert(DensePlans::stripe <= 32 * 130);
            p.output = d.t.partial;
        }
    } else {
        p.converted = arena.take<__half>(size_t(m) * widest);
        p.output = arena.take<float>(size_t(m) * p.stripe);
    }
    if (!arena.ptr)
        return;
    GPU(cublasSetWorkspace(p.blas, d.t.blasSpace, BlasBytes));
    bool four = voltaFour();
    bool parallel = direct || (secondary && four);
    if (parallel || (!peer && d.gg.target == GGLayout::None)) {
        p.normalized = direct ? p.input : reinterpret_cast<__half *>(d.t.x);
        p.intermediate = reinterpret_cast<__half *>(d.t.mid);
        if (!peer)
            p.attended = reinterpret_cast<__half *>(d.t.attention);
    }
    if (m >= 512 && parallel) {
        GPU(cudaEventCreateWithFlags(&p.computed, cudaEventDisableTiming));
        for (int i = 0; i < (four ? 3 : 1); ++i) {
            GPU(cudaStreamCreateWithFlags(&p.writers[i], cudaStreamNonBlocking));
            GPU(cudaEventCreateWithFlags(&p.saved[i], cudaEventDisableTiming));
        }
    }
    int tp = peer ? 2 : 1;
    p.prepare(d, m, Packed / tp, H, true);
    p.prepare(d, m, 2 * F / tp, H, true);
    p.prepare(d, m, H / tp, Q, true);
    p.prepare(d, m, H / tp, F, true);
    if (!peer) {
        // 1-card wide 5120-col stripes (fits existing p.weight & p.output with 0 extra VRAM):
        // GateUp: 7x5120+2560+1536, QKV: 5120+2560+1024, O: 5120+1536.
        p.prepareWidth(d, m, 5120, H, true);
        p.prepareWidth(d, m, 5120, Q, true);
    } else if (!four) {
        // 2-card wide stripes: GateUp 3x5120+3840+768, QKV 4352 (1 stripe).
        p.prepareWidth(d, m, 5120, H, true);
        p.prepareWidth(d, m, 3840, H, true);
        p.prepareWidth(d, m, 768, H, true);
        p.prepareWidth(d, m, Packed / 2, H, true);
    }
    int ranks = direct ? 2 : 1;
    p.prepare(d, m, Vocab / ranks, H);
    if (d.draft.fc || d.draft.capacity) {
        p.prepare(d, m, H / ranks, H * DraftLayers);
        for (int width : {2 * DraftKV, Dynamic, DraftQKV, 2 * F})
            p.prepare(d, m, width / ranks, H);
        p.prepare(d, m, H / ranks, F);
        p.prepare(d, m, H / ranks, Q);
        p.prepare(d, m, Rank, H);
    }
    if (four) {
        p.prepare(d, m, Packed / 4, H, true);
        p.prepare(d, m, F / 2, H, true);
        p.prepare(d, m, H / 4, Q, true);
        p.prepare(d, m, H / 4, F, true);
        // Pipelined multi-stripe widths for TP4: GateUp (5120+2560+1920+384),
        // Down (1280+384), O (640+640+384), primary QKV (1920+256), partner QKV (1664+512).
        p.prepareWidth(d, m, 5120, H, true);
        p.prepareWidth(d, m, 1920, H, true);
        p.prepareWidth(d, m, 384, H, true);
        p.prepareWidth(d, m, 256, H, true);
        p.prepareWidth(d, m, 1280, F, true);
        p.prepareWidth(d, m, 384, F, true);
        p.prepareWidth(d, m, 640, Q, true);
        p.prepareWidth(d, m, 384, Q, true);
        p.prepareWidth(d, m, 1664, H, true);
        p.prepareWidth(d, m, 512, H, true);
        p.prepare(d, m, Vocab / 4, H);
        if (d.draft.fc || d.draft.capacity) {
            p.prepare(d, m, H / 4, H * DraftLayers);
            p.prepare(d, m, DraftKV, H);
            p.prepare(d, m, DraftQKV / 4, H);
            p.prepare(d, m, Dynamic / 4, H);
            p.prepare(d, m, H / 4, Q);
            p.prepare(d, m, H / 4, F);
            p.prepare(d, m, F / 2, H);
        }
    }
}

namespace {
__device__ __forceinline__ unsigned fp8Lop3Ea(unsigned a, unsigned b, unsigned c) {
    unsigned res;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}
__device__ __forceinline__ unsigned fp8Dequant2(unsigned word, unsigned sel, __half2 s) {
    unsigned p = __byte_perm(word, 0, sel);
    unsigned h = fp8Lop3Ea(p, 0x80008000u, (p >> 1) & 0x3f803f80u);
    __half2 r = __hmul2(*reinterpret_cast<__half2 *>(&h), s);
    return *reinterpret_cast<unsigned *>(&r);
}
__device__ __forceinline__ void fp8Dequant8(unsigned a, unsigned b, __half2 s, uint4 &out) {
    out.x = fp8Dequant2(a, 0x1404u, s);
    out.y = fp8Dequant2(a, 0x3424u, s);
    out.z = fp8Dequant2(b, 0x1404u, s);
    out.w = fp8Dequant2(b, 0x3424u, s);
}
__device__ __forceinline__ unsigned halves(unsigned pair) {
    auto v = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&pair)));
    return *reinterpret_cast<const unsigned *>(&v);
}
__device__ __forceinline__ uint4 bf16x8ToHalf(uint4 v) {
    return make_uint4(halves(v.x), halves(v.y), halves(v.z), halves(v.w));
}

__global__ void convertInput(const B *src, __half *out, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i * 8 < size)
        reinterpret_cast<uint4 *>(out)[i] = bf16x8ToHalf(reinterpret_cast<const uint4 *>(src)[i]);
}
template <bool FP8>
__global__ void expandStripe(const void *raw, const float *scales, __half *dst, int n, int k, int pairOffset,
                             int rowBase = 0) {
    int col = blockIdx.y;
    int at = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (at >= k)
        return;
    int row = col + (col >= n / 2 ? pairOffset : 0);
    int index = row * k + at;
    uint4 v;
    if constexpr (FP8) {
        uint2 packed = *reinterpret_cast<const uint2 *>(static_cast<const uint8_t *>(raw) + index);
        auto scale = __float2half2_rn(__ldg(scales + ((rowBase + row) >> 7) * (k >> 7) + (at >> 7)) * 256.f);
        fp8Dequant8(packed.x, packed.y, scale, v);
    } else {
        v = bf16x8ToHalf(*reinterpret_cast<const uint4 *>(static_cast<const B *>(raw) + index));
    }
    *reinterpret_cast<uint4 *>(dst + col * k + at) = v;
}
__device__ __forceinline__ B product(float a, float b) {
    float x = float(B(a));
    return B(x / (1.f + expf(-x)) * float(B(b)));
}
#include "prefill70.cuh"
template <bool Product, bool HalfOut>
__global__ void saveStripe(const __half *__restrict__ input, B *y, B *mirror, int n, int stride, Fanout fan,
                           int offset) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    int row = blockIdx.y;
    const __half *src = input + size_t(row) * n;
    int cols = Product ? n / 2 : n;
    if (i >= cols)
        return;
    uint4 aRaw = *reinterpret_cast<const uint4 *>(src + i);
    unsigned outWords[4];
    auto toF2 = [](unsigned u) { return __half22float2(*reinterpret_cast<const __half2 *>(&u)); };
    auto pack2 = [](float a, float b) -> unsigned {
        if constexpr (HalfOut) {
            __half2 h = __floats2half2_rn(a, b);
            return *reinterpret_cast<const unsigned *>(&h);
        } else {
            __nv_bfloat162 bf = __floats2bfloat162_rn(a, b);
            return *reinterpret_cast<const unsigned *>(&bf);
        }
    };
    if constexpr (Product) {
        uint4 uRaw = *reinterpret_cast<const uint4 *>(src + i + cols);
        unsigned av[4] = {aRaw.x, aRaw.y, aRaw.z, aRaw.w};
        unsigned uv[4] = {uRaw.x, uRaw.y, uRaw.z, uRaw.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fa = toF2(av[j]), fu = toF2(uv[j]);
            outWords[j] = pack2(float(product(fa.x, fu.x)), float(product(fa.y, fu.y)));
        }
    } else {
        unsigned av[4] = {aRaw.x, aRaw.y, aRaw.z, aRaw.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = toF2(av[j]);
            if constexpr (HalfOut) {
                __nv_bfloat162 bf = __floats2bfloat162_rn(f.x, f.y);
                __half2 h = __float22half2_rn(__bfloat1622float2(bf));
                outWords[j] = *reinterpret_cast<const unsigned *>(&h);
            } else {
                __nv_bfloat162 bf = __floats2bfloat162_rn(f.x, f.y);
                outWords[j] = *reinterpret_cast<const unsigned *>(&bf);
            }
        }
    }
    uint4 v = make_uint4(outWords[0], outWords[1], outWords[2], outWords[3]);
    int dest = row * stride + i;
    *reinterpret_cast<uint4 *>(y + dest) = v;
    if (mirror)
        *reinterpret_cast<uint4 *>(mirror + dest) = v;
    fan.send(offset + dest, v);
}
template <bool FP8, bool Product>
void prefill(Device &d, const B *x, const void *w, const float *s, B *y, int m, int n, int k, int stride,
             B *mirror, bool halfIn, bool halfOut) {
    auto &p = *d.plans;
    if (!halfIn)
        convertInput<<<(m * k + 2047) / 2048, 256, 0, d.stream>>>(x, p.operand(k, FP8), m * k);
    if constexpr (FP8) {
        if (m < (d.plans->fan.left ? 513 : 512)) {
            const auto *a = halfIn ? reinterpret_cast<const __half *>(x) : p.operand(k, FP8);
            if (m <= 32)
                return fusedPrefill<32, 64, 16, 32, Product>(d, a, w, s, y, m, n, k, stride, mirror, halfOut);
            if (m <= 64) {
                if constexpr (Product)
                    return fusedPrefill<64, 64, 32, 32, true>(d, a, w, s, y, m, n, k, stride, mirror, halfOut);
                else
                    return fusedPrefill<64, 128, 32, 64, false>(d, a, w, s, y, m, n, k, stride, mirror,
                                                                halfOut);
            }
            if constexpr (Product) {
                // A quarter of Gate/Up spans 78 wide tiles, which would
                // leave half the resident CTA slots empty for one row tile.
                if (n == F / 2 && m <= 128)
                    return fusedPrefill<128, 64, 32, 64, true>(d, a, w, s, y, m, n, k, stride, mirror, halfOut);
            }
            return fusedPrefill<128, 128, 64, 64, Product>(d, a, w, s, y, m, n, k, stride, mirror, halfOut);
        }
    }
    if (halfIn && reinterpret_cast<const __half *>(x) != p.operand(k, FP8))
        GPU(cudaMemcpyAsync(p.operand(k, FP8), x, size_t(m) * k * sizeof(B), cudaMemcpyDeviceToDevice,
                            d.stream));
    Fanout scatter = Product ? p.fan : Fanout{};
    if (FP8 && !Product && k != H)
        scatter = p.residual;
    int step = p.step(k);
    const bool tp4 = FP8 && p.computed && mirror && scatter.left;
    const bool tp2 = FP8 && p.computed && mirror && !scatter.left;
    const bool tp1 = FP8 && !mirror && !d.peer && d.gg.target == GGLayout::None;
    const bool partnerQkv =
        FP8 && !Product && p.computed && !mirror && d.device >= 2 && k == H && n == Packed / 4;
    const bool primaryQkv4 =
        FP8 && !Product && p.computed && !mirror && d.device < 2 && k == H && n == Packed / 4;
    const bool tp4Gate = tp4 && Product && n == F / 2;
    const bool tp2Gate = tp2 && Product && n == F;
    const bool tp1Gate = tp1 && Product && n == 2 * F;
    const bool tp1Qkv = tp1 && !Product && k == H && n == Packed;
    if (tp4 && !Product) {
        if (n == H / 4 && k == F)
            step = 1280; // 1280 (92 TF) + 384: overlaps NV1 DMA with stripe 2 GEMM
        else if (n == H / 4 && k == Q)
            step = 640; // 640 + 640 + 384: hides both 640-col NV1 DMAs, exposes only 384 cols
    } else if (tp4Gate || tp2Gate || tp1Gate || tp1Qkv || (tp1 && !Product && k == Q && n == H)) {
        step = 5120; // 94.3 TF wide stripes using existing p.weight & p.output (0 extra VRAM)
    } else if (FP8 && !Product && p.computed && !mirror && k == H && n == Packed / 2) {
        step = Packed / 2; // 2-card QKV 4352 in 1 stripe
    } else if (primaryQkv4) {
        step = 1920; // 1920 (90.4 TF) + 256 beats 2176 (81.5 TF)
    } else if (partnerQkv) {
        step = 1664; // 1664 + 512 staged in race-free d.t.proj, overlaps NV2 DMA
    }
    // For multi-stripe TP projections, store locally and overlap NVLink
    // copies with the next GEMM. With four ranks, the two attention ranks
    // are y and mirror. Partners 2 and 3 are the two scatter destinations.
    const bool push = FP8 && p.computed && ((mirror && n > step) || partnerQkv);
    B *dstY = partnerQkv ? d.t.proj : y;
    const int dstStride = partnerQkv ? n : stride;
    B *receivers[] = {partnerQkv ? y : mirror, scatter.left, scatter.right};
    if (push && !partnerQkv && scatter.left && d.device >= 2)
        std::swap(dstY, receivers[d.device - 1]);
    for (int start = 0; start < n;) {
        int cols = std::min(step, n - start);
        if (tp4Gate && n - start == 4864)
            cols = 2560; // 5120 + 2560 + 1920 + 384: hides all NV1 DMA, exposes only 192 product cols
        else if (tp4Gate && n - start == 2304)
            cols = 1920;
        else if (tp2Gate && n - start == 4608)
            cols = 3840; // 3x5120 + 3840 + 768: 94.3/90.5 TF + tiny 384-col exposed NV2 DMA
        else if (tp1Gate && n - start == 4096)
            cols = 2560; // 7x5120 + 2560 + 1536
        else if (tp1Qkv && n - start == 3584)
            cols = 2560; // 5120 + 2560 + 1024
        int offset = Product ? start / 2 : start;
        int gap = Product ? (n - cols) / 2 : 0;
        auto *src = static_cast<const char *>(w) + size_t(offset) * k * (FP8 ? 1 : 2);
        expandStripe<FP8>
            <<<dim3((k + 1023) / 1024, cols), 128, 0, d.stream>>>(src, s, p.weight, cols, k, gap, offset);
        p.launch(d, m, cols, k, p.operand(k, FP8));
        int width = Product ? cols / 2 : cols;
        int thr = width <= 512 ? 64 : (width <= 1024 ? 128 : 256);
        dim3 sGrid((width + thr * 8 - 1) / (thr * 8), m);
        if (halfOut)
            saveStripe<Product, true>
                <<<sGrid, thr, 0, d.stream>>>(reinterpret_cast<const __half *>(p.output), dstY + offset,
                                              mirror && !push ? mirror + offset : nullptr, cols, dstStride,
                                              push ? Fanout{} : scatter, offset);
        else
            saveStripe<Product, false>
                <<<sGrid, thr, 0, d.stream>>>(reinterpret_cast<const __half *>(p.output), dstY + offset,
                                              mirror && !push ? mirror + offset : nullptr, cols, dstStride,
                                              push ? Fanout{} : scatter, offset);
        if (push) {
            size_t srcPitch = dstStride * sizeof(B);
            size_t dstPitch = stride * sizeof(B);
            GPU(cudaEventRecord(p.computed, d.stream));
            for (int i = 0; i < 3 && receivers[i]; ++i) {
                auto writer = p.writers[i];
                GPU(cudaStreamWaitEvent(writer, p.computed, 0));
                GPU(cudaMemcpy2DAsync(receivers[i] + offset, dstPitch, dstY + offset, srcPitch,
                                      width * sizeof(B), m, cudaMemcpyDeviceToDevice, writer));
            }
        }
        start += cols;
    }
    if (push)
        for (int i = 0; i < 3 && receivers[i]; ++i) {
            GPU(cudaEventRecord(p.saved[i], p.writers[i]));
            GPU(cudaStreamWaitEvent(d.stream, p.saved[i], 0));
        }
}

void preloadPrefill() {
    // The engine warms 17, 192 and 257 rows. The intermediate 64-row
    // path and large cuBLAS fallback must also be loaded before sealing.
    // Request 96 KB shared-memory carveout for large-tile blockFP8 kernels so
    // Volta fits 2-3 blocks/SM instead of 1 block/SM (48 KB default).
    cudaFuncAttributes attr;
    auto load = [&](auto kernel) { GPU(cudaFuncGetAttributes(&attr, kernel)); };
    auto loadSmem = [&](auto kernel) {
        GPU(cudaFuncGetAttributes(&attr, kernel));
        GPU(cudaFuncSetAttribute(reinterpret_cast<const void *>(kernel),
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    };
    load(blockFP8<32, 64, 16, 32, false>);
    load(blockFP8<32, 64, 16, 32, true>);
    loadSmem(blockFP8<64, 128, 32, 64, false>);
    loadSmem(blockFP8<64, 64, 32, 32, true>);
    loadSmem(blockFP8<128, 128, 64, 64, false>);
    loadSmem(blockFP8<128, 128, 64, 64, true>);
    loadSmem(blockFP8<128, 64, 32, 64, true>);
    load(MusePostNormResidualKernel<true, false, false, MusePair *>);
    load(MusePostNormResidualKernel<true, false, true, std::nullptr_t>);
    load(combineK);
    load(expandStripe<true>);
    load(expandStripe<false>);
    load(saveStripe<true, true>);
    load(saveStripe<true, false>);
    load(saveStripe<false, true>);
    load(saveStripe<false, false>);
}

// Keep a single virtual weight address for each projection. The two outer ranks
// place disjoint rows on their partners, before the first graph capture.
template <class T> __global__ void transposeMiddle(T *v, size_t quarter) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < quarter) {
        T x = v[quarter + i];
        v[quarter + i] = v[2 * quarter + i];
        v[2 * quarter + i] = x;
    }
}
static void setupPartner(Device &d, Device &r, bool right) {
    auto *p = r.plans->partner = new DensePlans::Partner;
    Device &a = p->rank;
    a.device = r.device + 2;
    a.draft.capacity = r.draft.capacity;
    const int m = r.plans->maxRows;
    GPU(cudaSetDevice(r.device));
    GPU(cudaEventCreateWithFlags(&p->ready, cudaEventDisableTiming));
    GPU(cudaSetDevice(a.device));
    for (int other : {0, 1, 2, 3}) {
        if (other == a.device)
            continue;
        int can = 0;
        GPU(cudaDeviceCanAccessPeer(&can, a.device, other));
        require(can, "SM70 TP4 requires peer access across all devices");
        auto status = cudaDeviceEnablePeerAccess(other, 0);
        if (status == cudaErrorPeerAccessAlreadyEnabled)
            cudaGetLastError();
        else
            GPU(status);
    }
    GPU(cudaEventCreateWithFlags(&p->done, cudaEventDisableTiming));
    GPU(cudaStreamCreateWithFlags(&a.stream, cudaStreamNonBlocking));
    createPlans(a);
    auto allocate = [&] {
        a.t.blasSpace = p->scratch.take<char>(BlasBytes);
        a.t.x = p->scratch.take<B>(size_t(m) * (d.draft.fc ? H * DraftLayers : F));
        a.t.mid = p->scratch.take<B>(size_t(m) * F);
        planTuring(a, p->scratch, m, true, false, true);
    };
    allocate();
    p->scratch.reserve();
    allocate();
    // During the target pass only the first H columns of the partner
    // input workspace are live. Draft FC is ordered after this pass.
    static_assert(F >= 3 * H);
    a.t.hidden = a.t.x + size_t(m) * H;
    a.t.proj = a.t.hidden + size_t(m) * H;
    GPU(cudaSetDevice(r.device));
    // The checkpoint stores [gate0, gate1, up0, up1]. Each partner
    // consumes its own [gate, up] pair after this in-place permutation.
    auto pair = [&](void *ptr, size_t bytes) {
        size_t q = bytes / (4 * sizeof(uint4));
        transposeMiddle<<<(q + 255) / 256, 256, 0, r.stream>>>(static_cast<uint4 *>(ptr), q);
    };
    constexpr size_t size = size_t(F) * H;
    for (auto &l : d.model.layer) {
        auto &w = l.gateup;
        pair(right ? w.other : w.w, size);
        float *s = right ? w.otherScales : w.s;
        constexpr size_t q = size / (128 * 128 * 4);
        transposeMiddle<<<(q + 255) / 256, 256, 0, r.stream>>>(s, q);
        // The partner owns the aligned tail of the weight allocation.
        // Put its scales there once so decode never fetches them over NVLink.
        for (auto matrix : {l.qkv, l.o, l.gateup, l.down}) {
            size_t half = size_t(matrix.n / 4) * matrix.k;
            size_t scales = half / (128 * 128);
            auto *tail = (right ? matrix.other : matrix.w) + 2 * half;
            auto *source = (right ? matrix.otherScales : matrix.s) + scales;
            require((half % VoltaStorage::Page) &&
                        half % VoltaStorage::Page + scales * sizeof(float) <= VoltaStorage::Page,
                    "Insufficient padding for SM70 partner scales");
            GPU(cudaMemcpyAsync(tail, source, scales * sizeof(float), cudaMemcpyDeviceToDevice, r.stream));
            GPU(cudaMemsetAsync(source, 0, scales * sizeof(float), r.stream));
        }
    }
    if (d.draft.fc)
        for (auto &l : d.draft.layers)
            pair(right ? l.otherGate : l.gateup, size * sizeof(B));
    GPU(cudaStreamSynchronize(r.stream));
}
} // namespace

void packTuring(Device &d) {
    require(!d.w8a8, "SM70 requires FP8-block weights");
    if (!voltaFour()) {
        if (d.sent && d.gg.target == GGLayout::None && d.gg.draft == GGLayout::None) {
            packRank<2>(d, d, false, 0);
            packRank<2>(d, *d.peer, true, 0);
        }
        return;
    }
    int count;
    GPU(cudaGetDeviceCount(&count));
    require(d.sent && d.device == 0 && d.peer->device == 1 && count == 4,
            "SM70 TP4 expects four visible GPUs, --device 0 --tp 1 and bidirectional P2P");
    setupPartner(d, d, false);
    setupPartner(d, *d.peer, true);
    // Each quarter of the gate product is delivered directly to the two
    // attention ranks and both partners. No rank needs to fetch the full
    // intermediate over a single link before the down projection.
    Device &left = d.plans->partner->rank;
    Device &right = d.peer->plans->partner->rank;
    packRank<4>(d, d, false, 0);
    packRank<4>(d, *d.peer, true, 0);
    packRank<4>(d, left, false, 1);
    packRank<4>(d, right, true, 1);
    for (auto *r : {&d, d.peer, &left, &right}) {
        GPU(cudaSetDevice(r->device));
        if (r->device < 2) {
            for (int other : {2, 3}) {
                auto status = cudaDeviceEnablePeerAccess(other, 0);
                if (status == cudaErrorPeerAccessAlreadyEnabled)
                    cudaGetLastError();
                else
                    GPU(status);
            }
        }
        int offset = (r->device % 2) * (F / 2) + (r->device / 2) * (F / 4);
        r->plans->fan = {left.t.mid + offset, right.t.mid + offset};
        int col = (r->device % 2) * (H / 2) + (r->device / 2) * (H / 4);
        r->plans->residual = {left.t.proj + col, right.t.proj + col};
        if (r->device < 2) {
            int at = r->device * (Q / 2);
            r->plans->attention = {left.t.mid + at, right.t.mid + at};
        }
    }
    GPU(cudaSetDevice(d.device));
}

namespace {

__device__ __forceinline__ uint4 unpack8(uint2 lo, unsigned e, unsigned mask) {
    mask &= 255;
    unsigned signs0 = ((mask & 15) * 0x10204080u) & 0x80808080u;
    unsigned signs1 = ((mask >> 4) * 0x10204080u) & 0x80808080u;
    unsigned hi0 = ((e & 0x0f0f0f0fu) + 0x32323232u) | signs0;
    unsigned hi1 = (((e >> 4) & 0x0f0f0f0fu) + 0x32323232u) | signs1;
    return make_uint4(halves(__byte_perm(lo.x, hi0, 0x5140)), halves(__byte_perm(lo.x, hi0, 0x7362)),
                      halves(__byte_perm(lo.y, hi1, 0x5140)), halves(__byte_perm(lo.y, hi1, 0x7362)));
}

__device__ __forceinline__ void readPacked16(const void *src, int row, int k, int at, uint4 *out) {
    const auto &tile = static_cast<const PackedTile *>(src)[(row / 8) * (k / 64) + at / 64];
    const int lane = threadIdx.x & 31;
    uint4 lo = tile.low[lane];
    uint2 e = tile.exponent[lane];
    unsigned sign = tile.sign[lane];
    out[0] = unpack8(make_uint2(lo.x, lo.y), e.x, sign);
    out[1] = unpack8(make_uint2(lo.z, lo.w), e.y, sign >> 8);
}

template <bool Compact> __global__ void bfDot(const B *x, const B *weights, B *out, int k) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int col = blockIdx.x * 4 + warp, logicalLane = lane;
    if constexpr (Compact) {
        col = blockIdx.x * 8 + (lane & 3) + ((lane & 16) >> 2);
        logicalLane = (warp >> 1) * 8 + ((lane >> 1) & 6) + (warp & 1);
    }
    float sum = 0;
    for (int i = logicalLane * 8; i < k; i += 256) {
        uint4 a = bf16x8ToHalf(*reinterpret_cast<const uint4 *>(x + i));
        uint4 w;
        if constexpr (Compact) {
            const auto &tile = reinterpret_cast<const PackedTile *>(weights)[(col / 8) * (k / 64) + i / 64];
            int part = lane * 2 + (warp & 1);
            w = unpack8(reinterpret_cast<const uint2 *>(tile.low)[part],
                        reinterpret_cast<const unsigned *>(tile.exponent)[part],
                        reinterpret_cast<const uint8_t *>(tile.sign)[part]);
        } else
            w = bf16x8ToHalf(*reinterpret_cast<const uint4 *>(weights + col * k + i));
#pragma unroll
        for (int j = 0; j < 8; ++j)
            sum += __half2float(reinterpret_cast<const __half *>(&w)[j]) *
                   __half2float(reinterpret_cast<const __half *>(&a)[j]);
    }
    if constexpr (Compact) {
        // Restore the original 32-lane reduction order.
        __shared__ float tmp[8][33];
        tmp[col & 7][logicalLane] = sum;
        __syncthreads();
        col = blockIdx.x * 8 + warp;
        sum = tmp[warp][lane];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    if constexpr (Compact) {
        __shared__ __align__(16) B packed[8];
        if (lane == 0)
            packed[warp] = B(sum);
        __syncthreads();
        if (threadIdx.x == 0)
            *reinterpret_cast<uint4 *>(out + blockIdx.x * 8) = *reinterpret_cast<const uint4 *>(packed);
    } else if (lane == 0) {
        out[col] = B(sum);
    }
}

// Multi-column FP8 GEMV for TP4 m=1: one warp per output column streams exact
// 512B/iter (0 idle threads on Q/H/F), reuses x and scales in L1 across 8 warps,
// pipelines weight loads with unroll, and writes one coalesced 16B uint4 vector.
template <int K, bool Product, int Cols>
__global__ void fp8DotMulti(const B *__restrict__ x, const uint8_t *__restrict__ w,
                            const float *__restrict__ scales, B *out, B *mirror, int cols, Fanout fan = {}) {
    static_assert(K % 512 == 0 && (Cols == 4 || Cols == 8));
    constexpr int Parts = Product ? 2 : 1;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int base = blockIdx.x * Cols;
    const int col = base + warp;
    const int kBlocks = K >> 7;
    const uint8_t *wPtr[Parts];
    const float *sPtr[Parts];
#pragma unroll
    for (int p = 0; p < Parts; ++p) {
        int row = col + p * cols;
        wPtr[p] = w + size_t(row) * K + lane * 16;
        sPtr[p] = scales + (row >> 7) * kBlocks + (lane >> 3);
    }
    float sum[Parts][2]{};
    constexpr int Unroll = Product ? 2 : 4;
#pragma unroll Unroll
    for (int t = 0; t < K; t += 512) {
        const B *xp = x + t + lane * 16;
        uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(xp));
        uint4 a1 = __ldg(reinterpret_cast<const uint4 *>(xp + 8));
        float2 af0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a0.x));
        float2 af1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a0.y));
        float2 af2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a0.z));
        float2 af3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a0.w));
        float2 af4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a1.x));
        float2 af5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a1.y));
        float2 af6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a1.z));
        float2 af7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a1.w));
        const int sb = t >> 7;
#pragma unroll
        for (int p = 0; p < Parts; ++p) {
            uint4 v = *reinterpret_cast<const uint4 *>(wPtr[p] + t);
            auto scale = __float2half2_rn(__ldg(sPtr[p] + sb) * 256.f);
            uint4 b0, b1;
            fp8Dequant8(v.x, v.y, scale, b0);
            fp8Dequant8(v.z, v.w, scale, b1);
            auto acc2 = [&](float2 af, unsigned hb) {
                float2 bf = __half22float2(*reinterpret_cast<const __half2 *>(&hb));
                sum[p][0] = fmaf(af.x, bf.x, sum[p][0]);
                sum[p][1] = fmaf(af.y, bf.y, sum[p][1]);
            };
            acc2(af0, b0.x);
            acc2(af1, b0.y);
            acc2(af2, b0.z);
            acc2(af3, b0.w);
            acc2(af4, b1.x);
            acc2(af5, b1.y);
            acc2(af6, b1.z);
            acc2(af7, b1.w);
        }
    }
    __shared__ __align__(16) B packed[Cols];
    float ret[Parts];
#pragma unroll
    for (int p = 0; p < Parts; ++p) {
        float s = sum[p][0] + sum[p][1];
#pragma unroll
        for (int d = 16; d; d >>= 1)
            s += __shfl_down_sync(0xffffffffu, s, d);
        ret[p] = s;
    }
    if (lane == 0)
        packed[warp] = Product ? product(ret[0], ret[1]) : B(ret[0]);
    __syncthreads();
    if (threadIdx.x == 0) {
        if constexpr (Cols == 8) {
            uint4 val = *reinterpret_cast<const uint4 *>(packed);
            *reinterpret_cast<uint4 *>(out + base) = val;
            if (mirror)
                *reinterpret_cast<uint4 *>(mirror + base) = val;
            if constexpr (Product)
                fan.send(base, val);
        } else {
            uint2 val = *reinterpret_cast<const uint2 *>(packed);
            *reinterpret_cast<uint2 *>(out + base) = val;
            if (mirror)
                *reinterpret_cast<uint2 *>(mirror + base) = val;
            if constexpr (Product)
                fan.send(base, val);
        }
    }
}

// 2-warps-per-column FP8 GEMV for TP4 m=1: halves K per warp to eliminate
// tail-wave underutilization on 80 SMs while preserving coalesced 8B P2P writes.
template <int K, bool Product, int Cols>
__global__ void fp8DotMulti2W(const B *__restrict__ x, const uint8_t *__restrict__ w,
                              const float *__restrict__ scales, B *out, B *mirror, int cols, Fanout fan = {}) {
    static_assert(K % 512 == 0 && Cols == 4);
    constexpr int Parts = Product ? 2 : 1;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int cIdx = warp >> 1, kPart = warp & 1;
    const int base = blockIdx.x * Cols, col = base + cIdx, kBlocks = K >> 7;
    const uint8_t *wPtr[Parts];
    const float *sPtr[Parts];
#pragma unroll
    for (int p = 0; p < Parts; ++p) {
        int row = col + p * cols;
        wPtr[p] = w + size_t(row) * K + lane * 16;
        sPtr[p] = scales + (row >> 7) * kBlocks + (lane >> 3);
    }
    float sum[Parts][2]{};
#pragma unroll 2
    for (int t = kPart * 512; t < K; t += 1024) {
        const B *xp = x + t + lane * 16;
        uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(xp));
        uint4 a1 = __ldg(reinterpret_cast<const uint4 *>(xp + 8));
        float2 af0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a0.x));
        float2 af1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a0.y));
        float2 af2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a0.z));
        float2 af3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a0.w));
        float2 af4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a1.x));
        float2 af5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a1.y));
        float2 af6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a1.z));
        float2 af7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a1.w));
        const int sb = t >> 7;
#pragma unroll
        for (int p = 0; p < Parts; ++p) {
            uint4 v = *reinterpret_cast<const uint4 *>(wPtr[p] + t);
            auto scale = __float2half2_rn(__ldg(sPtr[p] + sb) * 256.f);
            uint4 b0, b1;
            fp8Dequant8(v.x, v.y, scale, b0);
            fp8Dequant8(v.z, v.w, scale, b1);
            auto acc2 = [&](float2 af, unsigned hb) {
                float2 bf = __half22float2(*reinterpret_cast<const __half2 *>(&hb));
                sum[p][0] = fmaf(af.x, bf.x, sum[p][0]);
                sum[p][1] = fmaf(af.y, bf.y, sum[p][1]);
            };
            acc2(af0, b0.x);
            acc2(af1, b0.y);
            acc2(af2, b0.z);
            acc2(af3, b0.w);
            acc2(af4, b1.x);
            acc2(af5, b1.y);
            acc2(af6, b1.z);
            acc2(af7, b1.w);
        }
    }
    __shared__ float part[Parts][Cols][2];
    __shared__ __align__(8) B packed[Cols];
#pragma unroll
    for (int p = 0; p < Parts; ++p) {
        float s = sum[p][0] + sum[p][1];
#pragma unroll
        for (int d = 16; d; d >>= 1)
            s += __shfl_down_sync(0xffffffffu, s, d);
        if (lane == 0)
            part[p][cIdx][kPart] = s;
    }
    __syncthreads();
    if (threadIdx.x < Cols) {
        int c = threadIdx.x;
        float r0 = part[0][c][0] + part[0][c][1];
        if constexpr (Product) {
            float r1 = part[1][c][0] + part[1][c][1];
            packed[c] = product(r0, r1);
        } else {
            packed[c] = B(r0);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint2 val = *reinterpret_cast<const uint2 *>(packed);
        *reinterpret_cast<uint2 *>(out + base) = val;
        if (mirror)
            *reinterpret_cast<uint2 *>(mirror + base) = val;
        if constexpr (Product)
            fan.send(base, val);
    }
}

// Single-row streaming FP8 GEMV for 1/2-card m=1 (maximal HBM2 DRAM row-buffer locality, 64 warps/SM).
template <int K, bool Product>
__global__ void fp8Dot(const B *__restrict__ x, const uint8_t *__restrict__ w, const float *scales, B *out,
                       B *mirror, int cols, Fanout fan = {}) {
    constexpr int Parts = Product ? 2 : 1;
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const int col = blockIdx.x;
    float sum[Parts][2]{};
#pragma unroll 2
    for (int t = threadIdx.x * 16; t < K; t += 4096) {
        uint4 a[2];
        a[0] = *reinterpret_cast<const uint4 *>(x + t);
        a[1] = *reinterpret_cast<const uint4 *>(x + t + 8);
#pragma unroll
        for (int p = 0; p < Parts; ++p) {
            int row = col + p * cols;
            uint4 v = *reinterpret_cast<const uint4 *>(w + row * K + t);
            auto scale = __float2half2_rn(scales[(row / 128) * (K / 128) + t / 128] * 256.f);
            uint4 b[2];
            fp8Dequant8(v.x, v.y, scale, b[0]);
            fp8Dequant8(v.z, v.w, scale, b[1]);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float src = float(reinterpret_cast<const B *>(&a[i])[j]);
                    sum[p][j & 1] += src * __half2float(reinterpret_cast<const __half *>(&b[i])[j]);
                }
        }
    }
    __shared__ float part[Parts][8];
#pragma unroll
    for (int p = 0; p < Parts; ++p) {
        float a = sum[p][0] + sum[p][1];
#pragma unroll
        for (int d = 16; d; d /= 2)
            a += __shfl_down_sync(0xffffffffu, a, d);
        if (lane == 0)
            part[p][warp] = a;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float ret[Parts]{};
#pragma unroll
        for (int p = 0; p < Parts; ++p)
#pragma unroll
            for (int w = 0; w < 8; ++w)
                ret[p] += part[p][w];
        B val = Product ? product(ret[0], ret[1]) : B(ret[0]);
        out[col] = val;
        if (mirror)
            mirror[col] = val;
        if constexpr (Product)
            fan.send(col, val);
    }
}
// An SM70 warp contains four independent octets. Each octet computes
// an 8x8 dot tile on a disjoint K range, sharing the same activation
// fragment between the gate and up projections.
__device__ __forceinline__ void mma8(float *acc, uint2 a, uint2 w) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]),
                   "+f"(acc[6]), "+f"(acc[7])
                 : "r"(a.x), "r"(a.y), "r"(w.x), "r"(w.y));
}

// Coalesced-load FP8 batchDot: each warp loads 512 contiguous FP8 bytes of one
// row per iteration into padded shared memory (eliminating 8-way LSU replay),
// then consumes 64 K elements in two 8-element steps (keeping live regs <= 80
// for 3 blocks/SM on M=16). TwoCols=true shares activations 2x and shares one
// 128-row scale across 16 output columns.
template <bool Product, bool TwoCols, int Fixed, int Rows, int MinBlocks = 1>
__global__ __launch_bounds__(256, MinBlocks) void batchDotCoal(const B *__restrict__ x,
                                                               const uint8_t *__restrict__ w,
                                                               const float *__restrict__ scales, B *out, int m,
                                                               int n, int stride, B *mirror, Fanout fan = {}) {
    static_assert(Fixed % 512 == 0 && !(Product && TwoCols));
    constexpr int Warps = 8, Parts = (Product || TwoCols) ? 2 : 1, Tiles = Rows / 8;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int octet = (lane >> 2) & 3, r = (lane & 3) + ((lane & 16) >> 2);
    const int base = blockIdx.x * (TwoCols ? 16 : 8);
    const int row0 = min(int(blockIdx.y * Rows) + r, m - 1);
    const int row1 = Tiles == 2 ? min(int(blockIdx.y * Rows) + r + 8, m - 1) : row0;
    const int colOff = Product ? (n / 2) : 8;
    const uint8_t *wLoad0 = w + size_t(base + warp) * Fixed + lane * 16;
    const uint8_t *wLoad1 = (Parts == 2) ? (w + size_t(base + warp + colOff) * Fixed + lane * 16) : nullptr;
    const int sBase0 = (base >> 7) * (Fixed >> 7);
    const int sBase1 = Product ? ((base + n / 2) >> 7) * (Fixed >> 7) : sBase0;
    const int smIdx = warp * 4 + octet;

    union {
        uint4 wbuf[Parts][8][33];
        float sums[Parts][Warps][Rows * 8];
    } __shared__ smem;
    float acc[Tiles][Parts][8]{};

#pragma unroll 1
    for (int baseK = 0; baseK < Fixed; baseK += 512) {
        smem.wbuf[0][warp][lane] = *reinterpret_cast<const uint4 *>(wLoad0 + baseK);
        if constexpr (Parts == 2)
            smem.wbuf[1][warp][lane] = *reinterpret_cast<const uint4 *>(wLoad1 + baseK);
        __syncthreads();
        int offset = baseK + warp * 64 + octet * 16;
        int sOff = (baseK >> 7) + (warp >> 1);
        auto sc0 = __float2half2_rn(__ldg(scales + sBase0 + sOff) * 256.f);
        auto sc1 = Product ? __float2half2_rn(__ldg(scales + sBase1 + sOff) * 256.f) : sc0;
        {
            uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(x + row0 * Fixed + offset));
            uint4 a1;
            if constexpr (Tiles == 2)
                a1 = __ldg(reinterpret_cast<const uint4 *>(x + row1 * Fixed + offset));
            uint2 raw0 = *reinterpret_cast<const uint2 *>(&smem.wbuf[0][r][smIdx].x);
            uint4 b;
            fp8Dequant8(raw0.x, raw0.y, sc0, b);
            mma8(acc[0][0], make_uint2(a0.x, a0.y), make_uint2(b.x, b.y));
            mma8(acc[0][0], make_uint2(a0.z, a0.w), make_uint2(b.z, b.w));
            if constexpr (Tiles == 2) {
                mma8(acc[1][0], make_uint2(a1.x, a1.y), make_uint2(b.x, b.y));
                mma8(acc[1][0], make_uint2(a1.z, a1.w), make_uint2(b.z, b.w));
            }
            if constexpr (Parts == 2) {
                uint2 raw1 = *reinterpret_cast<const uint2 *>(&smem.wbuf[1][r][smIdx].x);
                fp8Dequant8(raw1.x, raw1.y, sc1, b);
                mma8(acc[0][1], make_uint2(a0.x, a0.y), make_uint2(b.x, b.y));
                mma8(acc[0][1], make_uint2(a0.z, a0.w), make_uint2(b.z, b.w));
                if constexpr (Tiles == 2) {
                    mma8(acc[1][1], make_uint2(a1.x, a1.y), make_uint2(b.x, b.y));
                    mma8(acc[1][1], make_uint2(a1.z, a1.w), make_uint2(b.z, b.w));
                }
            }
        }
        {
            uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(x + row0 * Fixed + offset + 8));
            uint4 a1;
            if constexpr (Tiles == 2)
                a1 = __ldg(reinterpret_cast<const uint4 *>(x + row1 * Fixed + offset + 8));
            uint2 raw0 = *reinterpret_cast<const uint2 *>(&smem.wbuf[0][r][smIdx].z);
            uint4 b;
            fp8Dequant8(raw0.x, raw0.y, sc0, b);
            mma8(acc[0][0], make_uint2(a0.x, a0.y), make_uint2(b.x, b.y));
            mma8(acc[0][0], make_uint2(a0.z, a0.w), make_uint2(b.z, b.w));
            if constexpr (Tiles == 2) {
                mma8(acc[1][0], make_uint2(a1.x, a1.y), make_uint2(b.x, b.y));
                mma8(acc[1][0], make_uint2(a1.z, a1.w), make_uint2(b.z, b.w));
            }
            if constexpr (Parts == 2) {
                uint2 raw1 = *reinterpret_cast<const uint2 *>(&smem.wbuf[1][r][smIdx].z);
                fp8Dequant8(raw1.x, raw1.y, sc1, b);
                mma8(acc[0][1], make_uint2(a0.x, a0.y), make_uint2(b.x, b.y));
                mma8(acc[0][1], make_uint2(a0.z, a0.w), make_uint2(b.z, b.w));
                if constexpr (Tiles == 2) {
                    mma8(acc[1][1], make_uint2(a1.x, a1.y), make_uint2(b.x, b.y));
                    mma8(acc[1][1], make_uint2(a1.z, a1.w), make_uint2(b.z, b.w));
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int p = 0; p < Parts; ++p)
#pragma unroll
        for (int t = 0; t < Tiles; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = acc[t][p][i];
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                int rr = (r & 5) + (i & 2), cc = (r & 2) + (i & 5);
                if (octet == 0)
                    smem.sums[p][warp][t * 64 + rr * 8 + cc] = v;
            }
    __syncthreads();
    int i = threadIdx.x, rr = blockIdx.y * Rows + (i >> 3);
    if (i < Rows * 8) {
        if constexpr (TwoCols) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                float v = 0.f;
#pragma unroll
                for (int j = 0; j < Warps; ++j)
                    v += smem.sums[p][j][i];
                B res = B(v);
                unsigned u = *reinterpret_cast<const uint16_t *>(&res);
                unsigned u1 = __shfl_down_sync(0xffffffffu, u, 1, 8);
                unsigned p0 = u | (u1 << 16);
                unsigned p1 = __shfl_down_sync(0xffffffffu, p0, 2, 8);
                unsigned p2 = __shfl_down_sync(0xffffffffu, p0, 4, 8);
                unsigned p3 = __shfl_down_sync(0xffffffffu, p1, 4, 8);
                if ((i & 7) == 0 && rr < m) {
                    uint4 vec = make_uint4(p0, p1, p2, p3);
                    int idx = rr * stride + base + p * 8;
                    *reinterpret_cast<uint4 *>(out + idx) = vec;
                    if (mirror)
                        *reinterpret_cast<uint4 *>(mirror + idx) = vec;
                }
            }
        } else {
            float v[Parts]{};
#pragma unroll
            for (int p = 0; p < Parts; ++p)
#pragma unroll
                for (int j = 0; j < Warps; ++j)
                    v[p] += smem.sums[p][j][i];
            B result;
            if constexpr (Product) {
                result = product(v[0], v[1]);
                __half h = __float2half(float(result));
                result = *reinterpret_cast<B *>(&h);
            } else {
                result = B(v[0]);
            }
            unsigned u = *reinterpret_cast<const uint16_t *>(&result);
            unsigned u1 = __shfl_down_sync(0xffffffffu, u, 1, 8);
            unsigned p0 = u | (u1 << 16);
            unsigned p1 = __shfl_down_sync(0xffffffffu, p0, 2, 8);
            unsigned p2 = __shfl_down_sync(0xffffffffu, p0, 4, 8);
            unsigned p3 = __shfl_down_sync(0xffffffffu, p1, 4, 8);
            if ((i & 7) == 0 && rr < m) {
                uint4 vec = make_uint4(p0, p1, p2, p3);
                int idx = rr * stride + base;
                *reinterpret_cast<uint4 *>(out + idx) = vec;
                if (mirror)
                    *reinterpret_cast<uint4 *>(mirror + idx) = vec;
                if constexpr (Product)
                    fan.send(idx, vec);
            }
        }
    }
}

// Coalesced double-buffered BF16 batchDot for large Draft projections (M=16).
template <bool TwoCols, int Fixed, int Rows, int MinBlocks = 3>
__global__ __launch_bounds__(256, MinBlocks) void batchDotCoalBF16(const B *__restrict__ x,
                                                                   const B *__restrict__ w, B *out, int m,
                                                                   int stride, B *mirror) {
    static_assert(Fixed % 256 == 0);
    constexpr int Warps = 8, Parts = TwoCols ? 2 : 1, Tiles = Rows / 8;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int octet = (lane >> 2) & 3, r = (lane & 3) + ((lane & 16) >> 2);
    const int base = blockIdx.x * (TwoCols ? 16 : 8);
    const int row0 = min(int(blockIdx.y * Rows) + r, m - 1);
    const int row1 = Tiles == 2 ? min(int(blockIdx.y * Rows) + r + 8, m - 1) : row0;
    const B *wLoad0 = w + size_t(base + warp) * Fixed + lane * 8;
    const B *wLoad1 = TwoCols ? (w + size_t(base + warp + 8) * Fixed + lane * 8) : nullptr;
    const int stCol = lane ^ ((warp & 3) << 1);
    const int ldCol = (warp * 4 + octet) ^ ((r & 3) << 1);

    union {
        uint4 wbuf[2][Parts][8][32];
        float sums[Parts][Warps][Rows * 8];
    } __shared__ smem;
    float acc[Tiles][Parts][8]{};

    smem.wbuf[0][0][warp][stCol] = bf16x8ToHalf(*reinterpret_cast<const uint4 *>(wLoad0));
    if constexpr (Parts == 2)
        smem.wbuf[0][1][warp][stCol] = bf16x8ToHalf(*reinterpret_cast<const uint4 *>(wLoad1));
    __syncthreads();

    int stage = 0;
#pragma unroll 1
    for (int baseK = 0; baseK < Fixed; baseK += 256) {
        uint4 next0{}, next1{};
        const bool hasNext = (baseK + 256 < Fixed);
        if (hasNext) {
            next0 = *reinterpret_cast<const uint4 *>(wLoad0 + baseK + 256);
            if constexpr (Parts == 2)
                next1 = *reinterpret_cast<const uint4 *>(wLoad1 + baseK + 256);
        }
        int offset = baseK + warp * 32 + octet * 8;
        uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(x + row0 * Fixed + offset));
        uint4 a1;
        if constexpr (Tiles == 2)
            a1 = __ldg(reinterpret_cast<const uint4 *>(x + row1 * Fixed + offset));
        uint4 b0 = smem.wbuf[stage][0][r][ldCol];
        mma8(acc[0][0], make_uint2(a0.x, a0.y), make_uint2(b0.x, b0.y));
        mma8(acc[0][0], make_uint2(a0.z, a0.w), make_uint2(b0.z, b0.w));
        if constexpr (Tiles == 2) {
            mma8(acc[1][0], make_uint2(a1.x, a1.y), make_uint2(b0.x, b0.y));
            mma8(acc[1][0], make_uint2(a1.z, a1.w), make_uint2(b0.z, b0.w));
        }
        if constexpr (Parts == 2) {
            uint4 b1 = smem.wbuf[stage][1][r][ldCol];
            mma8(acc[0][1], make_uint2(a0.x, a0.y), make_uint2(b1.x, b1.y));
            mma8(acc[0][1], make_uint2(a0.z, a0.w), make_uint2(b1.z, b1.w));
            if constexpr (Tiles == 2) {
                mma8(acc[1][1], make_uint2(a1.x, a1.y), make_uint2(b1.x, b1.y));
                mma8(acc[1][1], make_uint2(a1.z, a1.w), make_uint2(b1.z, b1.w));
            }
        }
        if (hasNext) {
            stage ^= 1;
            smem.wbuf[stage][0][warp][stCol] = bf16x8ToHalf(next0);
            if constexpr (Parts == 2)
                smem.wbuf[stage][1][warp][stCol] = bf16x8ToHalf(next1);
            __syncthreads();
        }
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < Parts; ++p)
#pragma unroll
        for (int t = 0; t < Tiles; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = acc[t][p][i];
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                int rr = (r & 5) + (i & 2), cc = (r & 2) + (i & 5);
                if (octet == 0)
                    smem.sums[p][warp][t * 64 + rr * 8 + cc] = v;
            }
    __syncthreads();
    int i = threadIdx.x, rr = blockIdx.y * Rows + (i >> 3);
    if (i < Rows * 8) {
#pragma unroll
        for (int p = 0; p < Parts; ++p) {
            float v = 0.f;
#pragma unroll
            for (int j = 0; j < Warps; ++j)
                v += smem.sums[p][j][i];
            B res = B(v);
            unsigned u = *reinterpret_cast<const uint16_t *>(&res);
            unsigned u1 = __shfl_down_sync(0xffffffffu, u, 1, 8);
            unsigned p0 = u | (u1 << 16);
            unsigned p1 = __shfl_down_sync(0xffffffffu, p0, 2, 8);
            unsigned p2 = __shfl_down_sync(0xffffffffu, p0, 4, 8);
            unsigned p3 = __shfl_down_sync(0xffffffffu, p1, 4, 8);
            if ((i & 7) == 0 && rr < m) {
                uint4 vec = make_uint4(p0, p1, p2, p3);
                int idx = rr * stride + base + p * 8;
                *reinterpret_cast<uint4 *>(out + idx) = vec;
                if (mirror)
                    *reinterpret_cast<uint4 *>(mirror + idx) = vec;
            }
        }
    }
}

// One weight vector feeds one or two independent 8-row MMA groups.
template <bool FP8, bool Product, int Warps, bool Compact = false, int Fixed = 0, int Unroll = 1, int Rows = 8>
__device__ __forceinline__ void batchDotImpl(const B *__restrict__ x, const void *__restrict__ w,
                                             const float *__restrict__ scales, B *out, int m, int n, int width,
                                             int stride, B *mirror, Fanout fan) {
    const int k = Fixed ? Fixed : width;
    constexpr int Parts = Product ? 2 : 1;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int octet = (lane >> 2) & 3;
    const int r = (lane & 3) + ((lane & 16) >> 2);
    const int base = blockIdx.x * 8;
    constexpr int Tiles = Rows / 8;
    static_assert((Rows == 8 || Rows == 16) && Warps * 32 >= Rows * 8);
    int row[Tiles];
#pragma unroll
    for (int t = 0; t < Tiles; ++t)
        row[t] = min(int(blockIdx.y * Rows) + r + t * 8, m - 1);
    const int c = base + r;
    float acc[Tiles][Parts][8]{};
#pragma unroll Unroll
    for (int offset = warp * 64 + octet * 16; offset < k; offset += Warps * 64) {
        uint4 a[Tiles][2], b[Parts][2];
#pragma unroll
        for (int p = 0; p < Parts; ++p) {
            int col = c + p * (n / 2);
            int index = col * k + offset;
            if constexpr (FP8) {
                const auto *src = static_cast<const uint8_t *>(w) + index;
                uint4 raw = *reinterpret_cast<const uint4 *>(src);
                uint2 u = make_uint2(raw.x, raw.y);
                uint2 v = make_uint2(raw.z, raw.w);
                auto scale = __float2half2_rn(scales[col / 128 * (k / 128) + offset / 128] * 256.f);
                fp8Dequant8(u.x, u.y, scale, b[p][0]);
                fp8Dequant8(v.x, v.y, scale, b[p][1]);
            } else if constexpr (Compact) {
                readPacked16(w, col, k, offset, b[p]);
            } else {
                const auto *src = static_cast<const B *>(w) + index;
                b[p][0] = bf16x8ToHalf(*reinterpret_cast<const uint4 *>(src));
                b[p][1] = bf16x8ToHalf(*reinterpret_cast<const uint4 *>(src + 8));
            }
        }
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            auto *src = x + row[t] * k + offset;
            a[t][0] = *reinterpret_cast<const uint4 *>(src);
            a[t][1] = *reinterpret_cast<const uint4 *>(src + 8);
        }
#pragma unroll
        for (int step = 0; step < 2; ++step) {
#pragma unroll
            for (int p = 0; p < Parts; ++p) {
                uint4 v = b[p][step];
#pragma unroll
                for (int t = 0; t < Tiles; ++t) {
                    uint4 u = a[t][step];
                    mma8(acc[t][p], make_uint2(u.x, u.y), make_uint2(v.x, v.y));
                    mma8(acc[t][p], make_uint2(u.z, u.w), make_uint2(v.z, v.w));
                }
            }
        }
    }
    __shared__ float sums[Parts][Warps][Rows * 8];
#pragma unroll
    for (int p = 0; p < Parts; ++p)
#pragma unroll
        for (int t = 0; t < Tiles; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = acc[t][p][i];
                v += __shfl_xor_sync(0xffffffff, v, 4);
                v += __shfl_xor_sync(0xffffffff, v, 8);
                int rr = (r & 5) + (i & 2);
                int cc = (r & 2) + (i & 5);
                if (octet == 0)
                    sums[p][warp][t * 64 + rr * 8 + cc] = v;
            }
    __syncthreads();
    int i = threadIdx.x;
    int rr = blockIdx.y * Rows + i / 8;
    if (i < Rows * 8) {
        float v[Parts]{};
#pragma unroll
        for (int p = 0; p < Parts; ++p)
#pragma unroll
            for (int j = 0; j < Warps; ++j)
                v[p] += sums[p][j][i];
        B result;
        if constexpr (Product) {
            result = product(v[0], v[1]);
            if (FP8 || m > 1) {
                __half h = __float2half(float(result));
                result = *reinterpret_cast<B *>(&h);
            }
        } else {
            result = B(v[0]);
        }
        unsigned u = *reinterpret_cast<const uint16_t *>(&result);
        unsigned u1 = __shfl_down_sync(0xffffffffu, u, 1, 8);
        unsigned p0 = u | (u1 << 16);
        unsigned p1 = __shfl_down_sync(0xffffffffu, p0, 2, 8);
        unsigned p2 = __shfl_down_sync(0xffffffffu, p0, 4, 8);
        unsigned p3 = __shfl_down_sync(0xffffffffu, p1, 4, 8);
        if ((i & 7) == 0 && rr < m) {
            uint4 vec = make_uint4(p0, p1, p2, p3);
            int idx = rr * stride + base;
            *reinterpret_cast<uint4 *>(out + idx) = vec;
            if (mirror)
                *reinterpret_cast<uint4 *>(mirror + idx) = vec;
            if constexpr (Product)
                fan.send(idx, vec);
        }
    }
}
template <bool FP8, bool Product, int Warps, bool Compact = false, int Fixed = 0, int Unroll = 1, int Rows = 8>
__global__ void batchDot(const B *__restrict__ x, const void *__restrict__ w, const float *__restrict__ scales,
                         B *out, int m, int n, int width, int stride, B *mirror, Fanout fan = {}) {
    batchDotImpl<FP8, Product, Warps, Compact, Fixed, Unroll, Rows>(x, w, scales, out, m, n, width, stride,
                                                                    mirror, fan);
}
template <bool FP8, bool Product, int Warps, bool Compact, int Fixed, int Unroll, int Rows, int MinBlocks>
__global__ __launch_bounds__(Warps * 32,
                             MinBlocks) void batchDotLB(const B *__restrict__ x, const void *__restrict__ w,
                                                        const float *__restrict__ scales, B *out, int m, int n,
                                                        int width, int stride, B *mirror, Fanout fan = {}) {
    batchDotImpl<FP8, Product, Warps, Compact, Fixed, Unroll, Rows>(x, w, scales, out, m, n, width, stride,
                                                                    mirror, fan);
}
template <bool FP8, bool Product = false>
void localLinear(Device &d, const B *x, const void *w, const float *s, B *y, int m, int n, int k, int stride,
                 B *mirror = nullptr, bool halfIn = false, bool halfOut = false) {
    const bool compact =
        !FP8 && (Product ? d.plans->compactDraft
                         : (w == d.plans->packedHead) || (d.plans->compactDraft && (k == F || k == Q)));
    if (m > TuringSmallRows && !compact)
        return prefill<FP8, Product>(d, x, w, s, y, m, n, k, stride, mirror, halfIn, halfOut);
    if constexpr (FP8) {
        if (m == 1) {
            int cols = Product ? n / 2 : n;
            auto *weight = static_cast<const uint8_t *>(w);
            if (d.plans->fan.left) {
                if constexpr (Product)
                    fp8DotMulti2W<H, true, 4>
                        <<<cols / 4, 256, 0, d.stream>>>(x, weight, s, y, mirror, cols, d.plans->fan);
                else if (k == F)
                    fp8DotMulti2W<F, false, 4><<<cols / 4, 256, 0, d.stream>>>(x, weight, s, y, nullptr, cols);
                else if (k == H)
                    fp8DotMulti<H, false, 4><<<cols / 4, 128, 0, d.stream>>>(x, weight, s, y, nullptr, cols);
                else
                    fp8DotMulti2W<Q, false, 4><<<cols / 4, 256, 0, d.stream>>>(x, weight, s, y, nullptr, cols);
            } else {
                if constexpr (Product)
                    fp8Dot<H, true><<<cols, 256, 0, d.stream>>>(x, weight, s, y, mirror, cols, d.plans->fan);
                else if (k == F)
                    fp8Dot<F, false><<<cols, 256, 0, d.stream>>>(x, weight, s, y, nullptr, cols);
                else if (k == H)
                    fp8Dot<H, false><<<cols, 256, 0, d.stream>>>(x, weight, s, y, nullptr, cols);
                else
                    fp8Dot<Q, false><<<cols, 256, 0, d.stream>>>(x, weight, s, y, nullptr, cols);
            }
            return;
        }
    } else if (!Product && m == 1) {
        const auto *src = static_cast<const B *>(w);
        if (compact)
            bfDot<true><<<n / 8, 256, 0, d.stream>>>(x, src, y, k);
        else
            bfDot<false><<<n / 4, 128, 0, d.stream>>>(x, src, y, k);
        return;
    }
    const bool draftDownHalf = !FP8 && !Product && compact && k == F && m > 1;
    if (!halfIn && !draftDownHalf) {
        convertInput<<<(m * k + 2047) / 2048, 256, 0, d.stream>>>(x, d.plans->operand(k), m * k);
        x = reinterpret_cast<B *>(d.plans->operand(k));
    }
    auto run = [&](auto rows) {
        constexpr int M = decltype(rows)::value;
        dim3 grid(n / (Product ? 16 : 8), (m + M - 1) / M);
        if constexpr (FP8) {
            auto *weight = static_cast<const uint8_t *>(w);
            if constexpr (Product) {
                if constexpr (M == 16)
                    batchDotCoal<true, false, H, 16, 3>
                        <<<grid, 256, 0, d.stream>>>(x, weight, s, y, m, n, stride, mirror, d.plans->fan);
                else
                    batchDotCoal<true, false, H, 8, 4>
                        <<<grid, 256, 0, d.stream>>>(x, weight, s, y, m, n, stride, mirror, d.plans->fan);
            } else if (k == F) {
                if (M == 16 && n >= H / 2) {
                    dim3 grid2(n / 16, (m + M - 1) / M);
                    batchDotCoal<false, true, F, 16, 3>
                        <<<grid2, 256, 0, d.stream>>>(x, weight, s, y, m, n, stride, mirror);
                } else if (M == 8 && n == H / 2) {
                    dim3 grid2(n / 16, (m + M - 1) / M);
                    batchDotCoal<false, true, F, 8, 4>
                        <<<grid2, 256, 0, d.stream>>>(x, weight, s, y, m, n, stride, mirror);
                } else {
                    batchDot<true, false, 8, false, F, M == 8 ? 1 : 4, M>
                        <<<grid, 256, 0, d.stream>>>(x, w, s, y, m, n, k, stride, mirror);
                }
            } else if (k == H) {
                dim3 grid2(n / 16, (m + M - 1) / M);
                if constexpr (M == 16) {
                    if (n > H / 2)
                        batchDotCoal<false, true, H, 16, 3>
                            <<<grid2, 256, 0, d.stream>>>(x, weight, s, y, m, n, stride, mirror);
                    else
                        batchDotCoal<false, true, H, 16, 1>
                            <<<grid2, 256, 0, d.stream>>>(x, weight, s, y, m, n, stride, mirror);
                } else
                    batchDotCoal<false, true, H, 8, 4>
                        <<<grid2, 256, 0, d.stream>>>(x, weight, s, y, m, n, stride, mirror);
            } else {
                if (M == 16 && n >= H / 2) {
                    dim3 grid2(n / 16, (m + M - 1) / M);
                    batchDotCoal<false, true, Q, 16, 3>
                        <<<grid2, 256, 0, d.stream>>>(x, weight, s, y, m, n, stride, mirror);
                } else
                    batchDot<true, false, 8, false, Q, M == 8 ? 1 : 4, M>
                        <<<grid, 256, 0, d.stream>>>(x, w, s, y, m, n, k, stride, mirror);
            }
        } else {
            if (compact) {
                if constexpr (Product) {
                    if constexpr (M == 16)
                        batchDotLB<false, true, 8, true, H, 1, 16, 3><<<grid, 256, 0, d.stream>>>(
                            x, w, nullptr, y, m, n, k, stride, mirror, d.plans->fan);
                    else
                        batchDotLB<false, true, 8, true, H, 2, 8, 4><<<grid, 256, 0, d.stream>>>(
                            x, w, nullptr, y, m, n, k, stride, mirror, d.plans->fan);
                } else if (k == F) {
                    if (M == 16 && n == H / 2)
                        batchDot<false, false, 4, true, F, 1, 16><<<grid, 128, 0, d.stream>>>(
                            x, w, nullptr, y, m, n, k, stride, mirror, d.plans->fan);
                    else if (M == 8 && n == H / 2)
                        batchDot<false, false, 4, true, F, 2, 8><<<grid, 128, 0, d.stream>>>(
                            x, w, nullptr, y, m, n, k, stride, mirror, d.plans->fan);
                    else if (M == 8)
                        batchDotLB<false, false, 8, true, F, 2, 8, 4><<<grid, 256, 0, d.stream>>>(
                            x, w, nullptr, y, m, n, k, stride, mirror, d.plans->fan);
                    else
                        batchDot<false, false, 8, true, F, 1, M><<<grid, 256, 0, d.stream>>>(
                            x, w, nullptr, y, m, n, k, stride, mirror, d.plans->fan);
                } else if (k == Q) {
                    if (n == H / 2 && M == 16)
                        batchDot<false, false, 4, true, Q, 2, M><<<grid, 128, 0, d.stream>>>(
                            x, w, nullptr, y, m, n, k, stride, mirror, d.plans->fan);
                    else
                        batchDot<false, false, 8, true, Q, 1, M><<<grid, 256, 0, d.stream>>>(
                            x, w, nullptr, y, m, n, k, stride, mirror, d.plans->fan);
                } else
                    batchDot<false, false, 4, true, H, 2, M>
                        <<<grid, 128, 0, d.stream>>>(x, w, nullptr, y, m, n, k, stride, mirror, d.plans->fan);
            } else if constexpr (!Product) {
                if (k == H) {
                    if (M == 16 && n >= DraftQKV / 2) {
                        dim3 grid2(n / 16, (m + M - 1) / M);
                        batchDotCoalBF16<true, H, 16, 3>
                            <<<grid2, 256, 0, d.stream>>>(x, static_cast<const B *>(w), y, m, stride, mirror);
                    } else
                        batchDot<false, false, 8, false, H, 1, M><<<grid, 256, 0, d.stream>>>(
                            x, w, nullptr, y, m, n, k, stride, mirror, d.plans->fan);
                } else if (k == H * DraftLayers)
                    batchDot<false, false, 8, false, H * DraftLayers, 1, M>
                        <<<grid, 256, 0, d.stream>>>(x, w, nullptr, y, m, n, k, stride, mirror, d.plans->fan);
                else
                    batchDot<false, false, 4, false, 0, 1, M>
                        <<<grid, 128, 0, d.stream>>>(x, w, nullptr, y, m, n, k, stride, mirror, d.plans->fan);
            } else
                batchDot<false, true, 8, false, 0, 1, M><<<grid, 256, 0, d.stream>>>(
                    x, w, nullptr, y, m, n, k, stride, mirror, d.plans->fan);
        }
    };
    if (m <= 8)
        run(std::integral_constant<int, 8>{});
    else
        run(std::integral_constant<int, 16>{});
}
__global__ void copyRows(const B *src, B *dst, int vectors) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vectors)
        reinterpret_cast<uint4 *>(dst)[i] = reinterpret_cast<const uint4 *>(src)[i];
}

B *peerResidual(Device &peer, int m);
template <bool FP8, bool Product = false>
void linear(Device &d, const B *x, const void *w, const float *s, B *y, int m, int n, int k, int stride,
            B *mirror = nullptr, bool halfIn = false, bool halfOut = false, bool pushed = false) {
    auto *p = d.plans->partner;
    bool split = FP8 || n == Vocab / 2 || (n == H / 2 && (k == Q || k == F || k == H * DraftLayers)) ||
                 (Product && n == F) || (n == DraftQKV / 2 && k == H) || (n == Dynamic / 2 && k == H);
    if (!p || !split)
        return localLinear<FP8, Product>(d, x, w, s, y, m, n, k, stride, mirror, halfIn, halfOut);
    auto &a = p->rank;
    int rows = n / 2;
    int offset = Product ? rows / 2 : rows;
    auto *weights = static_cast<const char *>(w) + size_t(rows) * k * (FP8 ? 1 : 2);
    auto *scales = FP8 ? reinterpret_cast<const float *>(weights + size_t(rows) * k) : nullptr;
    GPU(cudaEventRecord(p->ready, d.stream));
    GPU(cudaSetDevice(a.device));
    GPU(cudaStreamWaitEvent(a.stream, p->ready, 0));
    bool sentMid = k == F || (FP8 && k == Q);
    if (FP8 && !Product && !pushed && k == H && m > TuringSmallRows) {
        // Snapshot the initial embedding before the first QKV join.
        // Post-normalization updates the primary residual in place.
        const B *res = d.device ? peerResidual(d, m) : d.t.hidden;
        copyRows<<<(m * H + 1023) / 1024, 128, 0, a.stream>>>(res, a.t.hidden, m * H / 8);
    }
    if (!sentMid && !pushed)
        copyRows<<<(m * k + 1023) / 1024, 128, 0, a.stream>>>(x, a.t.x, m * k / 8);
    localLinear<FP8, Product>(a, sentMid ? a.t.mid : a.t.x, weights, scales, y + offset, m, rows, k, stride,
                              mirror ? mirror + offset : nullptr, halfIn, halfOut);
    GPU(cudaEventRecord(p->done, a.stream));
    GPU(cudaSetDevice(d.device));
    localLinear<FP8, Product>(d, x, w, s, y, m, rows, k, stride, mirror, halfIn, halfOut);
    GPU(cudaStreamWaitEvent(d.stream, p->done, 0));
}

// Enqueue a dependency in both directions. Before either rank can
// consume the full activation both halves must be visible. The two
// events are reused only after both waits have been submitted.
void exchangeBarrier(Device &d) {
    auto &peer = *d.peer;
    GPU(cudaEventRecord(d.sent, d.stream));
    GPU(cudaSetDevice(peer.device));
    GPU(cudaEventRecord(d.received, peer.stream));
    GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
    GPU(cudaSetDevice(d.device));
    GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
}
// During paired prefill each device replays the same residual path. O
// and Down exchange only their half of the result. The full normalized
// input is then immediately available locally for QKV or GateUp.
B *peerResidual(Device &peer, int m) {
    return reinterpret_cast<B *>(peer.plans->input) + size_t(bucket(m)) * H;
}

// Vectorized 128-bit post-norm + residual + next-norm for H = 6656 (832 uint4s = 26 warps).
// Prefill (Preload=false): defers weight/residual loads past reductions so REG <= 32
// (2 blocks/SM = 52 warps/SM). Decode (Preload=true, m <= 16 <= 80 SMs): preloads weights
// and residual before reductions to hide HBM latency behind __syncthreads/rsqrtf.
template <bool Half, bool Preload = false, bool Broadcast = false, bool Capture = false>
__global__ __launch_bounds__(832, Preload ? 1 : 2) void normResidual832(
    const B *__restrict__ projected, B *hidden, const float *__restrict__ postWeight,
    const float *__restrict__ nextWeight, B *normalized, float postEps, float nextEps, B *peer = nullptr,
    Fanout fan = {}, B *capture = nullptr, B *peerCapture = nullptr) {
    constexpr int Vecs = H / 8; // 832
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int base = blockIdx.x * Vecs + tid;
    __shared__ float warpSums[26];

    uint4 pv = __ldg(reinterpret_cast<const uint4 *>(projected) + base);
    uint4 hv{};
    float4 pw0{}, pw1{};
    if constexpr (Preload) {
        hv = reinterpret_cast<const uint4 *>(hidden)[base];
        pw0 = __ldg(reinterpret_cast<const float4 *>(postWeight) + tid * 2);
        pw1 = __ldg(reinterpret_cast<const float4 *>(postWeight) + tid * 2 + 1);
    }
    float2 p0 = __bfloat1622float2(*reinterpret_cast<const MusePair *>(&pv.x));
    float2 p1 = __bfloat1622float2(*reinterpret_cast<const MusePair *>(&pv.y));
    float2 p2 = __bfloat1622float2(*reinterpret_cast<const MusePair *>(&pv.z));
    float2 p3 = __bfloat1622float2(*reinterpret_cast<const MusePair *>(&pv.w));
    float sum = (p0.x * p0.x + p0.y * p0.y) + (p1.x * p1.x + p1.y * p1.y) + (p2.x * p2.x + p2.y * p2.y) +
                (p3.x * p3.x + p3.y * p3.y);
#pragma unroll
    for (int d = 16; d; d >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (lane == 0)
        warpSums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float s = lane < 26 ? warpSums[lane] : 0.f;
#pragma unroll
        for (int d = 16; d; d >>= 1)
            s += __shfl_down_sync(0xffffffffu, s, d);
        if (lane == 0)
            warpSums[0] = rsqrtf(__fdiv_rn(s, 6656.f) + postEps);
    }
    __syncthreads();
    float scale = warpSums[0];

    if constexpr (!Preload) {
        hv = reinterpret_cast<const uint4 *>(hidden)[base];
        pw0 = __ldg(reinterpret_cast<const float4 *>(postWeight) + tid * 2);
        pw1 = __ldg(reinterpret_cast<const float4 *>(postWeight) + tid * 2 + 1);
    }
    auto addPost = [&](float2 p, unsigned hbits, float wx, float wy) -> MusePair {
        MusePair post = __floats2bfloat162_rn(p.x * scale * wx, p.y * scale * wy);
        float2 a = __bfloat1622float2(*reinterpret_cast<const MusePair *>(&hbits));
        float2 b = __bfloat1622float2(post);
        return __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
    };
    MusePair r0 = addPost(p0, hv.x, pw0.x, pw0.y);
    MusePair r1 = addPost(p1, hv.y, pw0.z, pw0.w);
    MusePair r2 = addPost(p2, hv.z, pw1.x, pw1.y);
    MusePair r3 = addPost(p3, hv.w, pw1.z, pw1.w);
    uint4 outH = make_uint4(*reinterpret_cast<const unsigned *>(&r0), *reinterpret_cast<const unsigned *>(&r1),
                            *reinterpret_cast<const unsigned *>(&r2), *reinterpret_cast<const unsigned *>(&r3));
    reinterpret_cast<uint4 *>(hidden)[base] = outH;
    if constexpr (Capture) {
        int capIdx = blockIdx.x * (DraftLayers * Vecs) + tid;
        reinterpret_cast<uint4 *>(capture)[capIdx] = outH;
        if (peerCapture)
            reinterpret_cast<uint4 *>(peerCapture)[capIdx] = outH;
    }
    if (!nextWeight)
        return;

    float4 nw0{}, nw1{};
    if constexpr (Preload) {
        nw0 = __ldg(reinterpret_cast<const float4 *>(nextWeight) + tid * 2);
        nw1 = __ldg(reinterpret_cast<const float4 *>(nextWeight) + tid * 2 + 1);
    }
    float2 y0 = __bfloat1622float2(r0), y1 = __bfloat1622float2(r1), y2 = __bfloat1622float2(r2),
           y3 = __bfloat1622float2(r3);
    float sum2 = (y0.x * y0.x + y0.y * y0.y) + (y1.x * y1.x + y1.y * y1.y) + (y2.x * y2.x + y2.y * y2.y) +
                 (y3.x * y3.x + y3.y * y3.y);
#pragma unroll
    for (int d = 16; d; d >>= 1)
        sum2 += __shfl_down_sync(0xffffffffu, sum2, d);
    if (lane == 0)
        warpSums[warp] = sum2;
    __syncthreads();
    if (warp == 0) {
        float s = lane < 26 ? warpSums[lane] : 0.f;
#pragma unroll
        for (int d = 16; d; d >>= 1)
            s += __shfl_down_sync(0xffffffffu, s, d);
        if (lane == 0)
            warpSums[0] = rsqrtf(__fdiv_rn(s, 6656.f) + nextEps);
    }
    __syncthreads();
    float scale2 = warpSums[0];

    if constexpr (!Preload) {
        nw0 = __ldg(reinterpret_cast<const float4 *>(nextWeight) + tid * 2);
        nw1 = __ldg(reinterpret_cast<const float4 *>(nextWeight) + tid * 2 + 1);
    }
    auto normOut = [&](float2 y, float wx, float wy) -> unsigned {
        MusePair n = __floats2bfloat162_rn(y.x * scale2 * wx, y.y * scale2 * wy);
        if constexpr (Half) {
            __half2 h = __float22half2_rn(__bfloat1622float2(n));
            return *reinterpret_cast<const unsigned *>(&h);
        }
        return *reinterpret_cast<const unsigned *>(&n);
    };
    uint4 outN = make_uint4(normOut(y0, nw0.x, nw0.y), normOut(y1, nw0.z, nw0.w), normOut(y2, nw1.x, nw1.y),
                            normOut(y3, nw1.z, nw1.w));
    reinterpret_cast<uint4 *>(normalized)[base] = outN;
    if constexpr (Broadcast) {
        reinterpret_cast<uint4 *>(peer)[base] = outN;
        fan.send(base * 8, outN);
    }
}
void preloadNorm() {
    cudaFuncAttributes attr;
    auto load = [&](auto kernel) { GPU(cudaFuncGetAttributes(&attr, kernel)); };
    load(normResidual832<false, true, false, false>);
    load(normResidual832<false, true, false, true>);
    load(normResidual832<false, true, true, false>);
    load(normResidual832<false, true, true, true>);
    load(normResidual832<true, false, false, false>);
    load(normResidual832<true, false, false, true>);
    load(normResidual832<true, true, false, false>);
    load(normResidual832<true, true, false, true>);
    load(normResidual832<true, true, true, false>);
    load(normResidual832<true, true, true, true>);
    load(fp8DotMulti<H, false, 4>);
    load(fp8DotMulti2W<H, true, 4>);
    load(fp8DotMulti2W<F, false, 4>);
    load(fp8DotMulti2W<Q, false, 4>);
    load(batchDotCoal<true, false, H, 8, 4>);
    load(batchDotCoal<true, false, H, 16, 3>);
    load(batchDotCoal<false, true, F, 8, 4>);
    load(batchDotCoal<false, true, F, 16, 3>);
    load(batchDotCoal<false, true, H, 8, 4>);
    load(batchDotCoal<false, true, H, 16, 1>);
    load(batchDotCoal<false, true, H, 16, 3>);
    load(batchDotCoal<false, true, Q, 16, 3>);
    load(batchDotCoalBF16<true, H, 16, 3>);
    GPU(cudaFuncSetAttribute(reinterpret_cast<const void *>(batchDotCoalBF16<true, H, 16, 3>),
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    load(batchDotLB<false, true, 8, true, H, 1, 16, 3>);
    load(batchDotLB<false, true, 8, true, H, 2, 8, 4>);
    load(batchDot<false, false, 4, true, F, 2, 8>);
    load(batchDotLB<false, false, 8, true, F, 2, 8, 4>);
    load(batchDot<false, false, 4, true, H, 2, 8>);
    load(batchDot<false, false, 4, true, H, 2, 16>);
}

template <bool Half>
void decodeNorm(Device &d, int m, const float *post, const float *next, B *capture, B *peerCapture) {
    auto &peer = *d.peer;
    Fanout fan{};
    if (d.plans->partner)
        fan = {d.plans->partner->rank.t.x, peer.plans->partner->rank.t.x};
    if (capture)
        normResidual832<Half, true, true, true><<<m, 832, 0, d.stream>>>(
            d.t.proj, d.t.hidden, post, next, d.t.x, 1.e-8f, 1.e-5f, peer.t.hidden, fan, capture, peerCapture);
    else
        normResidual832<Half, true, true, false><<<m, 832, 0, d.stream>>>(
            d.t.proj, d.t.hidden, post, next, d.t.x, 1.e-8f, 1.e-5f, peer.t.hidden, fan);
}
} // namespace
void parallelNorm(Device &d, int m, const float *post, const float *next, B *capture, B *peerCapture) {
    if (m <= TuringSmallRows) {
        if (d.peer) {
            if (m == 1)
                return decodeNorm<false>(d, m, post, next, capture, peerCapture);
            return decodeNorm<true>(d, m, post, next, capture, peerCapture);
        }
        auto launchLocal = [&](auto halfTag) {
            constexpr bool Half = decltype(halfTag)::value;
            if (capture)
                normResidual832<Half, true, false, true><<<m, 832, 0, d.stream>>>(
                    d.t.proj, d.t.hidden, post, next, d.t.x, 1.e-8f, 1.e-5f, nullptr, {}, capture);
            else
                normResidual832<Half, true, false, false>
                    <<<m, 832, 0, d.stream>>>(d.t.proj, d.t.hidden, post, next, d.t.x, 1.e-8f, 1.e-5f);
        };
        if (m == 1)
            launchLocal(std::false_type{});
        else
            launchLocal(std::true_type{});
        return;
    }
    auto normalize = [&](Device &rank, B *residual, const float *pw, const float *nw, B *save) {
        auto *src = rank.t.proj;
        auto *dst = reinterpret_cast<B *>(rank.plans->normalized);
        if (auto *p = rank.plans->partner) {
            auto &a = p->rank;
            GPU(cudaEventRecord(p->ready, rank.stream));
            GPU(cudaSetDevice(a.device));
            GPU(cudaStreamWaitEvent(a.stream, p->ready, 0));
            auto *stage = reinterpret_cast<float *>(a.t.mid);
            copyRows<<<(H + 511) / 512, 128, 0, a.stream>>>(reinterpret_cast<const B *>(pw), a.t.mid, H / 4);
            copyRows<<<(H + 511) / 512, 128, 0, a.stream>>>(reinterpret_cast<const B *>(nw), a.t.mid + 2 * H,
                                                            H / 4);
            normResidual832<true, false, false, false>
                <<<m, 832, 0, a.stream>>>(a.t.proj, a.t.hidden, stage, stage + H, a.t.x, 1.e-8f, 1.e-5f);
            GPU(cudaSetDevice(rank.device));
        }
        if (save)
            normResidual832<true, false, false, true>
                <<<m, 832, 0, rank.stream>>>(src, residual, pw, nw, dst, 1.e-8f, 1.e-5f, nullptr, {}, save);
        else
            normResidual832<true, false, false, false>
                <<<m, 832, 0, rank.stream>>>(src, residual, pw, nw, dst, 1.e-8f, 1.e-5f);
    };
    if (d.peer) {
        auto &peer = *d.peer;
        GPU(cudaSetDevice(peer.device));
        auto *tmp = reinterpret_cast<float *>(peerResidual(peer, m) + size_t(bucket(m)) * H);
        auto stage = [&](const float *x, float *y) {
            copyRows<<<(H + 511) / 512, 128, 0, peer.stream>>>(reinterpret_cast<const B *>(x),
                                                               reinterpret_cast<B *>(y), H / 4);
        };
        stage(post, tmp);
        stage(next, tmp + H);
        normalize(peer, peerResidual(peer, m), tmp, tmp + H, peerCapture);
        GPU(cudaSetDevice(d.device));
    }
    normalize(d, d.t.hidden, post, next, capture);
}
B *peerResidualBuffer(Device &d, int m) {
    return peerResidual(*d.peer, m);
}
void *rankInput(Device &r) {
    return r.plans->input;
}
float *stagePeerFloats(Device &d, int m, const float *src, int count) {
    auto &peer = *d.peer;
    auto *tmp = reinterpret_cast<float *>(peerResidual(peer, m) + size_t(bucket(m)) * H);
    copyRows<<<(count + 511) / 512, 128, 0, peer.stream>>>(reinterpret_cast<const B *>(src),
                                                           reinterpret_cast<B *>(tmp), count / 4);
    return tmp;
}
void copyPeerBytes(Device &r, const B *src, B *dst, int vectors) {
    copyRows<<<(vectors + 127) / 128, 128, 0, r.stream>>>(src, dst, vectors);
}
void copyRowsToPeer(Device &d, int m) {
    static_assert(sizeof(Row) == 16);
    copyRows<<<(m + 127) / 128, 128, 0, d.stream>>>(reinterpret_cast<B *>(d.t.row),
                                                    reinterpret_cast<B *>(d.peer->t.row), m);
}

void runDraftFcPrefill(Device &d, int m) {
    auto &peer = *d.peer;
    auto &w = d.draft;
    forkPeer(d);
    linear<false>(peer, peer.draft.features, w.otherFc, nullptr, peer.t.proj + H / 2, m, H / 2, H * DraftLayers,
                  H, d.t.proj + H / 2);
    GPU(cudaSetDevice(d.device));
    linear<false>(d, w.features, w.fc, nullptr, d.t.proj, m, H / 2, H * DraftLayers, H, peer.t.proj);
    exchangeBarrier(d);
}
void runDraftKvPrefill(Device &d, B *x, B *w, B *y, int m) {
    linear<false>(d, x, w, nullptr, y, m, DraftKV, H, DraftKV);
}
// Direct 1-hop TP4 execution for small decode batches: all three remote ranks
// wait directly on GPU 0's event, exchange directly after attention/GateUp,
// and fan directly back into GPU 0 after O/Down (eliminating 2-hop relay chains).
template <bool Ffn> static void pairedSmall4(Device &d, Layer &l, int index, int m) {
    auto &peer = *d.peer;
    auto *lp = d.plans->partner;
    auto *rp = peer.plans->partner;
    auto &left = lp->rank;
    auto &right = rp->rank;

    if (!Ffn && index == 0)
        copyRowsToPeer(d, m);
    // 1-hop fan-out from GPU 0 to GPUs 1, 2, 3
    GPU(cudaEventRecord(d.sent, d.stream));
    GPU(cudaSetDevice(right.device));
    GPU(cudaStreamWaitEvent(right.stream, d.sent, 0));
    if (!Ffn && index == 0)
        copyPeerBytes(right, d.t.x, right.t.x, m * H / 8);
    GPU(cudaSetDevice(left.device));
    GPU(cudaStreamWaitEvent(left.stream, d.sent, 0));
    if (!Ffn && index == 0)
        copyPeerBytes(left, d.t.x, left.t.x, m * H / 8);
    GPU(cudaSetDevice(peer.device));
    GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
    if (!Ffn && index == 0)
        copyPeerBytes(peer, d.t.x, peer.t.hidden, m * H / 8);

    Matrix w1 = Ffn ? l.gateup : l.qkv;
    const int n1 = w1.n / 4;
    const int offP = Ffn ? n1 / 2 : n1;
    const int stride1 = Ffn ? F : Packed / 2;
    const bool halfIn1 = m > 1 && (Ffn || index > 0);
    auto *wL = w1.w + size_t(n1) * w1.k;
    auto *sL = reinterpret_cast<const float *>(wL + size_t(n1) * w1.k);
    auto *wR = w1.other + size_t(n1) * w1.k;
    auto *sR = reinterpret_cast<const float *>(wR + size_t(n1) * w1.k);

    // First stage: QKV (+ attendShard on 0,1) or GateUp (all 4)
    GPU(cudaSetDevice(right.device));
    localLinear<true, Ffn>(right, right.t.x, wR, sR, Ffn ? peer.t.mid + F / 2 + offP : peer.t.packed + offP, m,
                           n1, w1.k, stride1, Ffn ? d.t.mid + F / 2 + offP : nullptr, halfIn1);
    GPU(cudaEventRecord(rp->done, right.stream));

    GPU(cudaSetDevice(left.device));
    localLinear<true, Ffn>(left, left.t.x, wL, sL, Ffn ? d.t.mid + offP : d.t.packed + offP, m, n1, w1.k,
                           stride1, Ffn ? peer.t.mid + offP : nullptr, halfIn1);
    GPU(cudaEventRecord(lp->done, left.stream));

    GPU(cudaSetDevice(peer.device));
    localLinear<true, Ffn>(peer, peer.t.hidden, w1.other, w1.otherScales,
                           Ffn ? peer.t.mid + F / 2 : peer.t.packed, m, n1, w1.k, stride1,
                           Ffn ? d.t.mid + F / 2 : nullptr, halfIn1);
    if constexpr (!Ffn) {
        GPU(cudaStreamWaitEvent(peer.stream, rp->done, 0));
        attendShard(peer, peer.model.layer[index], m, localLayer(index), peer.t.mid + Q / 2, d.t.mid + Q / 2,
                    nullptr);
    }
    GPU(cudaEventRecord(d.received, peer.stream));

    GPU(cudaSetDevice(d.device));
    localLinear<true, Ffn>(d, d.t.x, w1.w, w1.s, Ffn ? d.t.mid : d.t.packed, m, n1, w1.k, stride1,
                           Ffn ? peer.t.mid : nullptr, halfIn1);
    if constexpr (!Ffn) {
        GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
        attendShard(d, d.model.layer[index], m, localLayer(index), d.t.mid, peer.t.mid, nullptr);
    }
    GPU(cudaEventRecord(d.sent, d.stream));

    // Direct 1-hop exchange waits (all waits enqueued BEFORE any next event record!)
    GPU(cudaSetDevice(right.device));
    GPU(cudaStreamWaitEvent(right.stream, d.sent, 0));
    GPU(cudaStreamWaitEvent(right.stream, d.received, 0));
    if constexpr (Ffn)
        GPU(cudaStreamWaitEvent(right.stream, lp->done, 0));

    GPU(cudaSetDevice(left.device));
    GPU(cudaStreamWaitEvent(left.stream, d.sent, 0));
    GPU(cudaStreamWaitEvent(left.stream, d.received, 0));
    if constexpr (Ffn)
        GPU(cudaStreamWaitEvent(left.stream, rp->done, 0));

    GPU(cudaSetDevice(peer.device));
    GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
    if constexpr (Ffn) {
        GPU(cudaStreamWaitEvent(peer.stream, lp->done, 0));
        GPU(cudaStreamWaitEvent(peer.stream, rp->done, 0));
    }

    GPU(cudaSetDevice(d.device));
    GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
    if constexpr (Ffn) {
        GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
        GPU(cudaStreamWaitEvent(d.stream, rp->done, 0));
    }

    // Second stage: O or Down (all 4 write directly to GPU 0's d.t.proj, 1-hop fan-in!)
    Matrix w2 = Ffn ? l.down : l.o;
    const int n2 = H / 4;
    auto *wL2 = w2.w + size_t(n2) * w2.k;
    auto *sL2 = reinterpret_cast<const float *>(wL2 + size_t(n2) * w2.k);
    auto *wR2 = w2.other + size_t(n2) * w2.k;
    auto *sR2 = reinterpret_cast<const float *>(wR2 + size_t(n2) * w2.k);

    GPU(cudaSetDevice(right.device));
    localLinear<true>(right, right.t.mid, wR2, sR2, d.t.proj + 3 * n2, m, n2, w2.k, H, nullptr, m > 1);
    GPU(cudaEventRecord(rp->done, right.stream));

    GPU(cudaSetDevice(left.device));
    localLinear<true>(left, left.t.mid, wL2, sL2, d.t.proj + n2, m, n2, w2.k, H, nullptr, m > 1);
    GPU(cudaEventRecord(lp->done, left.stream));

    GPU(cudaSetDevice(peer.device));
    localLinear<true>(peer, peer.t.mid, w2.other, w2.otherScales, d.t.proj + H / 2, m, n2, w2.k, H, nullptr,
                      m > 1);
    GPU(cudaEventRecord(d.received, peer.stream));

    GPU(cudaSetDevice(d.device));
    localLinear<true>(d, d.t.mid, w2.w, w2.s, d.t.proj, m, n2, w2.k, H, nullptr, m > 1);
    GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
    GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
    GPU(cudaStreamWaitEvent(d.stream, rp->done, 0));
}
template <bool Ffn> static void paired(Device &d, Layer &l, int index, int m) {
    if (m <= TuringSmallRows && d.plans->partner)
        return pairedSmall4<Ffn>(d, l, index, m);
    auto &peer = *d.peer;
    bool large = m > TuringSmallRows;
    if (!large) {
        if (index == 0)
            copyRowsToPeer(d, m);
        forkPeer(d);
        if (index == 0)
            copyPeerBytes(peer, d.t.x, peer.t.hidden, m * H / 8);
    }
    auto first = [&](Device &r, Device &other, bool right) {
        Matrix w = Ffn ? l.gateup : l.qkv;
        B *src = large ? reinterpret_cast<B *>(r.plans->input) : (right ? r.t.hidden : r.t.x);
        int off = right ? (Ffn ? F : Q) / 2 : 0;
        B *dst = Ffn ? r.t.mid + off : r.t.packed;
        linear<true, Ffn>(r, src, right ? w.other : w.w, right ? w.otherScales : w.s, dst, m, w.n / 2, w.k,
                          Ffn ? F : Packed / 2, Ffn ? other.t.mid + off : nullptr,
                          large || (m > 1 && (Ffn || index > 0)), Ffn && large, Ffn || index > 0);
        if constexpr (!Ffn)
            attendShard(r, r.model.layer[index], m, localLayer(index), r.t.mid + off, other.t.mid + off,
                        nullptr);
    };
    GPU(cudaSetDevice(peer.device));
    first(peer, d, true);
    GPU(cudaSetDevice(d.device));
    first(d, peer, false);
    exchangeBarrier(d);
    auto second = [&](Device &r, Device &other, bool right) {
        Matrix w = Ffn ? l.down : l.o;
        int offset = right ? H / 2 : 0;
        B *dst = (large ? r.t.proj : d.t.proj) + offset;
        linear<true>(r, r.t.mid, right ? w.other : w.w, right ? w.otherScales : w.s, dst, m, H / 2, w.k, H,
                     large ? other.t.proj + offset : nullptr, m > 1);
    };
    GPU(cudaSetDevice(peer.device));
    second(peer, d, true);
    GPU(cudaSetDevice(d.device));
    second(d, peer, false);
    if (large)
        exchangeBarrier(d);
    else
        joinPeer(d);
}
void parallelAttention(Device &d, int layer, int m, bool) {
    paired<false>(d, d.model.layer[layer], layer, m);
}
void parallelFfn(Device &d, Layer &l, int m, bool) {
    if (!d.peer) {
        auto w = l.gateup;
        linear<true, true>(d, d.t.x, w.w, w.s, d.t.mid, m, 2 * F, H, F, nullptr, m > 1, m > 1);
        w = l.down;
        linear<true>(d, d.t.mid, w.w, w.s, d.t.proj, m, H, F, H, nullptr, m > 1);
        return;
    }
    paired<true>(d, l, -1, m);
}
// CUDA graph capture accepts kernels on a P2P stream, but not
// cudaMemcpyPeerAsync. Stage the shared input in the peer's L2 and
// have each shard write its own output columns without a gather buffer.
void densePair(Device &d, B *x, B *w, B *other, B *y, int m, int n, int k, bool peerReady) {
    if (!other) {
        if (!d.gg.parts.empty() && ggLinear(d, w, x, y, m, n, k))
            return;
        linear<false>(d, x, w, nullptr, y, m, n, k, n);
        return;
    }
    auto &peer = *d.peer;
    auto run = [&](Device &rank, B *weights, B *out) {
        B *input = x;
        if (&rank == &peer) {
            input = reinterpret_cast<B *>(peer.plans->input);
            if (!peerReady)
                copyRows<<<(m * k + 1023) / 1024, 128, 0, peer.stream>>>(x, input, m * k / 8);
        }
        if (n == Vocab)
            vocabLinear(rank, input, weights, out, m, n);
        else
            draftLinear(rank, input, weights, out, m, n / 2, k, n);
    };
    GPU(cudaEventRecord(d.sent, d.stream));
    GPU(cudaSetDevice(peer.device));
    GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
    run(peer, other, y + n / 2);
    GPU(cudaEventRecord(d.received, peer.stream));
    GPU(cudaSetDevice(d.device));
    run(d, w, y);
    GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
}
B *peerNormBuffer(Device &d) {
    return reinterpret_cast<B *>(d.peer->plans->input);
}
void forkPeer(Device &d) {
    auto &peer = *d.peer;
    GPU(cudaEventRecord(d.sent, d.stream));
    GPU(cudaSetDevice(peer.device));
    GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
}
void joinPeer(Device &d) {
    auto &peer = *d.peer;
    GPU(cudaSetDevice(peer.device));
    GPU(cudaEventRecord(d.received, peer.stream));
    GPU(cudaSetDevice(d.device));
    GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
}
void barrierPeer(Device &d) {
    exchangeBarrier(d);
}

void draftLinear(Device &d, B *x, B *w, B *y, int m, int n, int k, int stride) {
    linear<false>(d, x, w, nullptr, y, m, n, k, stride);
}
void draftLinearHalf(Device &d, B *x, B *w, B *y, int m, int n, int k, int stride, bool halfIn) {
    linear<false>(d, x, w, nullptr, y, m, n, k, stride, nullptr, halfIn);
}
void vocabLinear(Device &d, B *x, B *w, B *y, int m, int stride) {
    linear<false>(d, x, w, nullptr, y, m, Vocab / 2, H, stride);
}
void draftGateUp(Device &d, B *x, B *w, B *y, B *mirror, int m) {
    linear<false, true>(d, x, w, nullptr, y, m, mirror ? F : 2 * F, H, F, mirror);
}
void draftGateUpHalf(Device &d, B *x, B *w, B *y, B *mirror, int m, bool halfIn) {
    linear<false, true>(d, x, w, nullptr, y, m, mirror ? F : 2 * F, H, F, mirror, halfIn);
}
void denseHalf(Device &d, B *x, B *w, B *y, int m, int n, int k, bool halfIn) {
    linear<false>(d, x, w, nullptr, y, m, n, k, n, nullptr, halfIn);
}
void voltaPartnerBuffers(Device &d, B *&leftX, B *&rightX) {
    if (d.plans->partner && d.peer && d.peer->plans->partner) {
        leftX = d.plans->partner->rank.t.x;
        rightX = d.peer->plans->partner->rank.t.x;
    } else {
        leftX = rightX = nullptr;
    }
}
void voltaPartnerMid(Device &d, B *&leftMid, B *&rightMid) {
    if (d.plans->partner && d.peer && d.peer->plans->partner) {
        leftMid = d.plans->partner->rank.t.mid;
        rightMid = d.peer->plans->partner->rank.t.mid;
    } else {
        leftMid = rightMid = nullptr;
    }
}
// Direct 1-hop TP4/TP2 LM head: broadcasts from GPU 0 to all ranks (no copyRows,
// no convertInput when halfIn=true) and joins partners directly onto their primaries.
void vocabForkVolta(Device &d, const B *x, const B *peerX, B *y, B *peerY, int m, int stride, bool halfIn) {
    auto &peer = *d.peer;
    if (!d.plans->partner) {
        forkPeer(d);
        localLinear<false>(peer, peerX, d.model.otherHead, nullptr, peerY, m, Vocab / 2, H, Vocab / 2, nullptr,
                           halfIn);
        GPU(cudaSetDevice(d.device));
        localLinear<false>(d, x, d.model.head, nullptr, y, m, Vocab / 2, H, stride, nullptr, halfIn);
        return;
    }
    auto *lp = d.plans->partner;
    auto *rp = peer.plans->partner;
    auto &left = lp->rank;
    auto &right = rp->rank;
    constexpr int qv = Vocab / 4;
    auto *wL = d.model.head + size_t(qv) * H;
    auto *wR = d.model.otherHead + size_t(qv) * H;
    GPU(cudaEventRecord(d.sent, d.stream));
    GPU(cudaSetDevice(right.device));
    GPU(cudaStreamWaitEvent(right.stream, d.sent, 0));
    localLinear<false>(right, right.t.x, wR, nullptr, peerY + qv, m, qv, H, Vocab / 2, nullptr, halfIn);
    GPU(cudaEventRecord(rp->done, right.stream));
    GPU(cudaSetDevice(left.device));
    GPU(cudaStreamWaitEvent(left.stream, d.sent, 0));
    localLinear<false>(left, left.t.x, wL, nullptr, y + qv, m, qv, H, stride, nullptr, halfIn);
    GPU(cudaEventRecord(lp->done, left.stream));
    GPU(cudaSetDevice(peer.device));
    GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
    localLinear<false>(peer, peerX, d.model.otherHead, nullptr, peerY, m, qv, H, Vocab / 2, nullptr, halfIn);
    GPU(cudaStreamWaitEvent(peer.stream, rp->done, 0));
    GPU(cudaSetDevice(d.device));
    localLinear<false>(d, x, d.model.head, nullptr, y, m, qv, H, stride, nullptr, halfIn);
    GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
}
// Direct 1-hop TP4 Draft FC for decode (fuses partner copyRows + convertInput).
void draftFcVolta4(Device &d, int m) {
    auto &peer = *d.peer;
    auto &w = d.draft;
    auto *lp = d.plans->partner;
    auto *rp = peer.plans->partner;
    auto &left = lp->rank;
    auto &right = rp->rank;
    constexpr int K = H * DraftLayers;
    constexpr int qFc = H / 4;
    auto *wL = w.fc + size_t(qFc) * K;
    auto *wR = w.otherFc + size_t(qFc) * K;
    GPU(cudaEventRecord(d.sent, d.stream));
    auto launchPartner = [&](Device &rank, const B *srcFeat, B *weight, int colOff) {
        GPU(cudaSetDevice(rank.device));
        GPU(cudaStreamWaitEvent(rank.stream, d.sent, 0));
        if (m > 1) {
            convertInput<<<(m * K + 2047) / 2048, 256, 0, rank.stream>>>(srcFeat, rank.plans->operand(K),
                                                                         m * K);
            localLinear<false>(rank, reinterpret_cast<const B *>(rank.plans->operand(K)), weight, nullptr,
                               d.t.proj + colOff, m, qFc, K, H, nullptr, true);
        } else {
            copyRows<<<(m * K + 1023) / 1024, 128, 0, rank.stream>>>(srcFeat, rank.t.x, m * K / 8);
            localLinear<false>(rank, rank.t.x, weight, nullptr, d.t.proj + colOff, m, qFc, K, H, nullptr,
                               false);
        }
    };
    launchPartner(right, peer.draft.features, wR, 3 * qFc);
    GPU(cudaEventRecord(rp->done, right.stream));
    launchPartner(left, w.features, wL, qFc);
    GPU(cudaEventRecord(lp->done, left.stream));
    GPU(cudaSetDevice(peer.device));
    GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
    localLinear<false>(peer, peer.draft.features, w.otherFc, nullptr, d.t.proj + H / 2, m, qFc, K, H);
    GPU(cudaEventRecord(d.received, peer.stream));
    GPU(cudaSetDevice(d.device));
    localLinear<false>(d, w.features, w.fc, nullptr, d.t.proj, m, qFc, K, H);
    GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
    GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
    GPU(cudaStreamWaitEvent(d.stream, rp->done, 0));
}
// Direct 1-hop TP4 Draft FFN (GateUp -> exchange -> Down) without copyRows/convertInput.
void draftFfnVolta4(Device &d, DraftLayer &l, int m, bool halfIn) {
    auto &peer = *d.peer;
    auto *lp = d.plans->partner;
    auto *rp = peer.plans->partner;
    auto &left = lp->rank;
    auto &right = rp->rank;
    constexpr int qGate = F / 2;
    constexpr int qOff = F / 4;
    auto *gL = l.gateup + size_t(qGate) * H;
    auto *gR = l.otherGate + size_t(qGate) * H;
    GPU(cudaEventRecord(d.sent, d.stream));
    GPU(cudaSetDevice(right.device));
    GPU(cudaStreamWaitEvent(right.stream, d.sent, 0));
    localLinear<false, true>(right, right.t.x, gR, nullptr, peer.t.mid + F / 2 + qOff, m, qGate, H, F,
                             d.t.mid + F / 2 + qOff, halfIn);
    GPU(cudaEventRecord(rp->done, right.stream));
    GPU(cudaSetDevice(left.device));
    GPU(cudaStreamWaitEvent(left.stream, d.sent, 0));
    localLinear<false, true>(left, left.t.x, gL, nullptr, d.t.mid + qOff, m, qGate, H, F, peer.t.mid + qOff,
                             halfIn);
    GPU(cudaEventRecord(lp->done, left.stream));
    GPU(cudaSetDevice(peer.device));
    GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
    localLinear<false, true>(peer, peerNormBuffer(d), l.otherGate, nullptr, peer.t.mid + F / 2, m, qGate, H, F,
                             d.t.mid + F / 2, halfIn);
    GPU(cudaEventRecord(d.received, peer.stream));
    GPU(cudaSetDevice(d.device));
    localLinear<false, true>(d, d.t.proj, l.gateup, nullptr, d.t.mid, m, qGate, H, F, peer.t.mid, halfIn);
    GPU(cudaEventRecord(d.sent, d.stream));

    GPU(cudaSetDevice(right.device));
    GPU(cudaStreamWaitEvent(right.stream, d.sent, 0));
    GPU(cudaStreamWaitEvent(right.stream, d.received, 0));
    GPU(cudaStreamWaitEvent(right.stream, lp->done, 0));
    GPU(cudaSetDevice(left.device));
    GPU(cudaStreamWaitEvent(left.stream, d.sent, 0));
    GPU(cudaStreamWaitEvent(left.stream, d.received, 0));
    GPU(cudaStreamWaitEvent(left.stream, rp->done, 0));
    GPU(cudaSetDevice(peer.device));
    GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
    GPU(cudaStreamWaitEvent(peer.stream, lp->done, 0));
    GPU(cudaStreamWaitEvent(peer.stream, rp->done, 0));
    GPU(cudaSetDevice(d.device));
    GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
    GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
    GPU(cudaStreamWaitEvent(d.stream, rp->done, 0));

    constexpr int qDown = H / 4;
    auto *dL = l.down + size_t(qDown) * F;
    auto *dR = l.otherDown + size_t(qDown) * F;
    const bool downHalf = m > 1;
    GPU(cudaSetDevice(right.device));
    localLinear<false>(right, right.t.mid, dR, nullptr, d.t.proj + 3 * qDown, m, qDown, F, H, nullptr,
                       downHalf);
    GPU(cudaEventRecord(rp->done, right.stream));
    GPU(cudaSetDevice(left.device));
    localLinear<false>(left, left.t.mid, dL, nullptr, d.t.proj + qDown, m, qDown, F, H, nullptr, downHalf);
    GPU(cudaEventRecord(lp->done, left.stream));
    GPU(cudaSetDevice(peer.device));
    localLinear<false>(peer, peer.t.mid, l.otherDown, nullptr, d.t.proj + H / 2, m, qDown, F, H, nullptr,
                       downHalf);
    GPU(cudaEventRecord(d.received, peer.stream));
    GPU(cudaSetDevice(d.device));
    localLinear<false>(d, d.t.mid, l.down, nullptr, d.t.proj, m, qDown, F, H, nullptr, downHalf);
    GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
    GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
    GPU(cudaStreamWaitEvent(d.stream, rp->done, 0));
}
// Direct 1-hop TP4 Draft QKV (sharded across all 4 GPUs: 1536 rows each!).
void draftQkvForkVolta4(Device &d, DraftLayer &l, int m, bool halfIn) {
    auto &peer = *d.peer;
    auto *lp = d.plans->partner;
    auto *rp = peer.plans->partner;
    auto &left = lp->rank;
    auto &right = rp->rank;
    constexpr int qQkv = DraftQKV / 4; // 1536
    auto *wL = l.qkv + size_t(qQkv) * H;
    auto *wR = l.otherQkv + size_t(qQkv) * H;
    GPU(cudaEventRecord(d.sent, d.stream));
    GPU(cudaSetDevice(right.device));
    GPU(cudaStreamWaitEvent(right.stream, d.sent, 0));
    localLinear<false>(right, right.t.x, wR, nullptr, peer.t.packed + qQkv, m, qQkv, H, DraftQKV / 2, nullptr,
                       halfIn);
    GPU(cudaEventRecord(rp->done, right.stream));
    GPU(cudaSetDevice(left.device));
    GPU(cudaStreamWaitEvent(left.stream, d.sent, 0));
    localLinear<false>(left, left.t.x, wL, nullptr, d.t.packed + qQkv, m, qQkv, H, DraftQKV / 2, nullptr,
                       halfIn);
    GPU(cudaEventRecord(lp->done, left.stream));
    GPU(cudaSetDevice(peer.device));
    GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
    localLinear<false>(peer, peerNormBuffer(d), l.otherQkv, nullptr, peer.t.packed, m, qQkv, H, DraftQKV / 2,
                       nullptr, halfIn);
    GPU(cudaStreamWaitEvent(peer.stream, rp->done, 0));
    GPU(cudaSetDevice(d.device));
    localLinear<false>(d, d.t.proj, l.qkv, nullptr, d.t.packed, m, qQkv, H, DraftQKV / 2, nullptr, halfIn);
    GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
}
// Direct 1-hop TP4 Draft O (13-bit compact, inputs already fanned to all 4 ranks in mid/attention).
void draftOVolta4(Device &d, DraftLayer &l, int m, bool halfIn) {
    auto &peer = *d.peer;
    auto *lp = d.plans->partner;
    auto *rp = peer.plans->partner;
    auto &left = lp->rank;
    auto &right = rp->rank;
    GPU(cudaSetDevice(peer.device));
    GPU(cudaEventRecord(d.received, peer.stream));
    GPU(cudaSetDevice(d.device));
    GPU(cudaEventRecord(d.sent, d.stream));
    GPU(cudaSetDevice(right.device));
    GPU(cudaStreamWaitEvent(right.stream, d.sent, 0));
    GPU(cudaStreamWaitEvent(right.stream, d.received, 0));
    GPU(cudaSetDevice(left.device));
    GPU(cudaStreamWaitEvent(left.stream, d.sent, 0));
    GPU(cudaStreamWaitEvent(left.stream, d.received, 0));
    GPU(cudaSetDevice(peer.device));
    GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
    GPU(cudaSetDevice(d.device));
    GPU(cudaStreamWaitEvent(d.stream, d.received, 0));

    constexpr int qO = H / 4;
    auto *wL = l.o + size_t(qO) * Q;
    auto *wR = l.otherO + size_t(qO) * Q;
    GPU(cudaSetDevice(right.device));
    localLinear<false>(right, right.t.mid, wR, nullptr, d.t.proj + 3 * qO, m, qO, Q, H, nullptr, halfIn);
    GPU(cudaEventRecord(rp->done, right.stream));
    GPU(cudaSetDevice(left.device));
    localLinear<false>(left, left.t.mid, wL, nullptr, d.t.proj + qO, m, qO, Q, H, nullptr, halfIn);
    GPU(cudaEventRecord(lp->done, left.stream));
    GPU(cudaSetDevice(peer.device));
    localLinear<false>(peer, peer.t.mid, l.otherO, nullptr, d.t.proj + H / 2, m, qO, Q, H, nullptr, halfIn);
    GPU(cudaEventRecord(d.received, peer.stream));
    GPU(cudaSetDevice(d.device));
    localLinear<false>(d, d.t.attention, l.o, nullptr, d.t.proj, m, qO, Q, H, nullptr, halfIn);
    GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
    GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
    GPU(cudaStreamWaitEvent(d.stream, rp->done, 0));
}
// Direct 1-hop TP4 / TP2 / 1-card Draft Dynamic projection (sharded 4 ways on TP4).
void draftDynamicVolta(Device &d, const B *x, const B *peerX, B *w, B *otherW, B *y, int m, bool halfIn) {
    if (!otherW) {
        localLinear<false>(d, x, w, nullptr, y, m, Dynamic, H, Dynamic, nullptr, halfIn);
        return;
    }
    auto &peer = *d.peer;
    if (!d.plans->partner || m > TuringSmallRows) {
        forkPeer(d);
        localLinear<false>(peer, peerX, otherW, nullptr, y + Dynamic / 2, m, Dynamic / 2, H, Dynamic, nullptr,
                           halfIn);
        GPU(cudaSetDevice(d.device));
        localLinear<false>(d, x, w, nullptr, y, m, Dynamic / 2, H, Dynamic, nullptr, halfIn);
        joinPeer(d);
        return;
    }
    auto *lp = d.plans->partner;
    auto *rp = peer.plans->partner;
    auto &left = lp->rank;
    auto &right = rp->rank;
    constexpr int qDyn = Dynamic / 4; // 416
    auto *wL = w + size_t(qDyn) * H;
    auto *wR = otherW + size_t(qDyn) * H;
    GPU(cudaEventRecord(d.sent, d.stream));
    GPU(cudaSetDevice(right.device));
    GPU(cudaStreamWaitEvent(right.stream, d.sent, 0));
    localLinear<false>(right, right.t.x, wR, nullptr, y + 3 * qDyn, m, qDyn, H, Dynamic, nullptr, halfIn);
    GPU(cudaEventRecord(rp->done, right.stream));
    GPU(cudaSetDevice(left.device));
    GPU(cudaStreamWaitEvent(left.stream, d.sent, 0));
    localLinear<false>(left, left.t.x, wL, nullptr, y + qDyn, m, qDyn, H, Dynamic, nullptr, halfIn);
    GPU(cudaEventRecord(lp->done, left.stream));
    GPU(cudaSetDevice(peer.device));
    GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
    localLinear<false>(peer, peerX, otherW, nullptr, y + 2 * qDyn, m, qDyn, H, Dynamic, nullptr, halfIn);
    GPU(cudaEventRecord(d.received, peer.stream));
    GPU(cudaSetDevice(d.device));
    localLinear<false>(d, x, w, nullptr, y, m, qDyn, H, Dynamic, nullptr, halfIn);
    GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
    GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
    GPU(cudaStreamWaitEvent(d.stream, rp->done, 0));
}
// Under TP4 Draft QKV sharding, rows 2048..3071 (l.kv / l.otherKv) reside physically
// on the partner GPU. Run Draft KV locally on the partner so weights never traverse NVLink.
void draftKvVolta(Device &d, B *x, B *w, B *y, int m, bool halfIn, bool prefill) {
    auto *p = d.plans->partner;
    if (!p) {
        localLinear<false>(d, x, w, nullptr, y, m, DraftKV, H, DraftKV, nullptr, halfIn);
        return;
    }
    auto &a = p->rank;
    GPU(cudaEventRecord(p->ready, d.stream));
    GPU(cudaSetDevice(a.device));
    GPU(cudaStreamWaitEvent(a.stream, p->ready, 0));
    if (prefill)
        copyRows<<<(m * H + 1023) / 1024, 128, 0, a.stream>>>(x, a.t.x, m * H / 8);
    localLinear<false>(a, a.t.x, w, nullptr, y, m, DraftKV, H, DraftKV, nullptr, halfIn);
    GPU(cudaEventRecord(p->done, a.stream));
    GPU(cudaSetDevice(d.device));
    GPU(cudaStreamWaitEvent(d.stream, p->done, 0));
}
// 1-hop batched TP4 Draft KV projection: partners wait directly on GPU 0's d.sent,
// execute all 5 layers back-to-back into primaries' mid scratch, and signal once.
void draftKvBatchForkVolta4(Device &d, int m, bool halfIn) {
    auto &peer = *d.peer;
    auto &w = d.draft;
    auto *lp = d.plans->partner;
    auto *rp = peer.plans->partner;
    auto &left = lp->rank;
    auto &right = rp->rank;
    static_assert(DraftLayers * DraftKV <= F);
    GPU(cudaEventRecord(d.sent, d.stream));
    GPU(cudaSetDevice(right.device));
    GPU(cudaStreamWaitEvent(right.stream, d.sent, 0));
    for (int i = 0; i < DraftLayers; ++i)
        localLinear<false>(right, right.t.x, w.layers[i].otherKv(), nullptr,
                           peer.t.mid + size_t(i) * m * DraftKV, m, DraftKV, H, DraftKV, nullptr, halfIn);
    GPU(cudaEventRecord(rp->done, right.stream));
    GPU(cudaSetDevice(left.device));
    GPU(cudaStreamWaitEvent(left.stream, d.sent, 0));
    for (int i = 0; i < DraftLayers; ++i)
        localLinear<false>(left, left.t.x, w.layers[i].kv(), nullptr, d.t.mid + size_t(i) * m * DraftKV, m,
                           DraftKV, H, DraftKV, nullptr, halfIn);
    GPU(cudaEventRecord(lp->done, left.stream));
    GPU(cudaSetDevice(peer.device));
    GPU(cudaStreamWaitEvent(peer.stream, rp->done, 0));
    GPU(cudaSetDevice(d.device));
    GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
}
namespace {
__global__ void copyScoresHalf(const B *src, B *dst, int rows) {
    constexpr int HalfV = Vocab / 2;
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    int total = rows * HalfV;
    if (i < total) {
        int r = i / HalfV, c = i % HalfV;
        *reinterpret_cast<uint4 *>(dst + size_t(r) * Vocab + HalfV + c) =
            *reinterpret_cast<const uint4 *>(src + size_t(r) * HalfV + c);
    }
}
} // namespace
void gatherScoresTuring(Device &d, int rows) {
    auto &peer = *d.peer;
    forkPeer(d);
    int vecs = rows * (Vocab / 2) / 8;
    copyScoresHalf<<<(vecs + 255) / 256, 256, 0, peer.stream>>>(peer.t.scores, d.t.scores, rows);
    joinPeer(d);
}
void dense(Device &d, B *x, B *w, B *y, int m, int n, int k) {
    densePair(d, x, w, w == d.model.head ? d.model.otherHead : nullptr, y, m, n, k);
}
void projectTuring(Device &d, Matrix w, B *x, B *y, int m) {
    linear<true>(d, x, w.w, w.s, y, m, w.n, w.k, w.n, nullptr,
                 m > 1 && (w.k == H || w.k == Q) && d.plans->normalized);
}
} // namespace fastmuse
