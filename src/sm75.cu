#include "device.cuh"
#include <cuda_fp16.h>
#include <cublasLt.h>
#include <type_traits>

namespace fastmuse {
#include "norm.cuh"
// Preserve the checkpoint formats. K/V are stored in the same FP16
// representation the attention MMA consumes, avoiding repeated conversion.
// Turing tensor cores accept FP16 inputs and accumulate in FP32.

// All GGUF projections share enough space for half of the FP16 Down weights.
constexpr size_t GgPanelElements = size_t(H / 2) * F;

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
    __half *weight{}, *input{}, *shared{};
    float *output{};
    bool ggPanel{};
    int maxPartialRows{};
    size_t partialFloats{};
};

#include "nvfp4.cuh"

// SM75 prefill uses 128x128 tiles with 8 warps and 32 KiB of shared memory.
// Unpack directly into the MMA pipeline. The epilogue applies SwiGLU or
// rounds to BF16 and writes each shard to both devices where required.
template <int V> struct Fp8StageTag {
    static constexpr int value = V;
};
__device__ __forceinline__ unsigned fp8Lop3Ea(unsigned a, unsigned b, unsigned c) {
    unsigned res;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}
__device__ __forceinline__ int fp8Swiz4(int row, int col4) {
    return col4 ^ ((row >> 1) & 3);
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

// Set the half exponent to 10, so mantissa bits encode integers. XOR
// translates two's-complement bytes into unsigned values biased by 128.
__device__ __forceinline__ unsigned q8Pair(unsigned a, unsigned sel, __half2 scale) {
    unsigned v = __byte_perm(a ^ 0x80808080u, 0x64646464u, sel);
    auto h = __hmul2(__hsub2(*reinterpret_cast<__half2 *>(&v), __float2half2_rn(1152.f)), scale);
    return *reinterpret_cast<unsigned *>(&h);
}
template <bool Q8, bool NV = false>
__device__ __forceinline__ void decode8(unsigned a, unsigned b, __half2 scale, uint4 &v) {
    if constexpr (NV) {
        v = nv::unpack(a, scale);
    } else if constexpr (Q8) {
        v = make_uint4(q8Pair(a, 0x4140, scale), q8Pair(a, 0x4342, scale), q8Pair(b, 0x4140, scale),
                       q8Pair(b, 0x4342, scale));
    } else
        fp8Dequant8(a, b, scale, v);
}
__device__ __forceinline__ __half2 q8Scale(const Q8Tile *tile, int row) {
    return __half2half2(__ushort_as_half(__ldg(tile->d + (row & 15))));
}
__device__ __forceinline__ void fp8Mma1688(float c[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ void fp8StU4(uint32_t addr, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
__device__ __forceinline__ void fp8LdM4(uint32_t d[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(addr));
}
template <int GroupM> __device__ __forceinline__ void fp8TileCoord(int tilesM, int tilesN, int &bm, int &bn) {
    int linear = blockIdx.x;
    if constexpr (GroupM == 1) {
        bm = linear / tilesN;
        bn = linear % tilesN;
    } else {
        int groupSize = GroupM * tilesN;
        int groupId = linear / groupSize;
        int firstM = groupId * GroupM;
        int curGroupM = min(GroupM, tilesM - firstM);
        int inGroup = linear % groupSize;
        bm = firstM + (inGroup % curGroupM);
        bn = inGroup / curGroupM;
    }
}

template <int GroupM, bool TailM, bool Q8 = false, bool NV = false, bool BfInput = false>
__global__ __launch_bounds__(256,
                             2) void fp8GateUp128(const __half *__restrict__ A, const uint8_t *__restrict__ W,
                                                  const float *__restrict__ S, __half *__restrict__ outLocal,
                                                  __half *__restrict__ outRemote, int M, int startCol,
                                                  float factor = 1.f, int mid = F / 2) {
    constexpr int BM = 128, BN_PAIR = 64, K = H, K128 = K / 128;
    const int tilesN = NV ? mid / BN_PAIR : (F / 2) / BN_PAIR;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;

    extern __shared__ char dynRaw[];
    struct MainS {
        uint4 sA[2][128][4];
        uint4 sB[2][128][4];
    };
    auto &main = *reinterpret_cast<MainS *>(dynRaw);
    auto *epi = reinterpret_cast<__half(*)[72]>(dynRaw);

    float accG[2][4][4] = {};
    float accU[2][4][4] = {};

    const __half *pA0, *pA1;
    const uint8_t *pW;
    const float *pS = nullptr;
    const Q8Tile *tile = nullptr;
    const NvTile *nvTile = nullptr;
    const int qrow = tid >> 1;
    {
        int bm, bn;
        fp8TileCoord<GroupM>((M + 127) >> 7, tilesN, bm, bn);
        int mBase = bm * BM, nBase = bn * BN_PAIR;
        int aCol = tid & 3, aRowBase = tid >> 2;
        if constexpr (TailM) {
            int r0 = min(mBase + aRowBase, M - 1);
            int r1 = min(mBase + aRowBase + 64, M - 1);
            pA0 = A + size_t(r0) * K + aCol * 8;
            pA1 = A + size_t(r1) * K + aCol * 8;
        } else {
            pA0 = A + size_t(mBase + aRowBase) * K + aCol * 8;
            pA1 = pA0 + size_t(64) * K;
        }
        int bCol = tid & 1, bRow = tid >> 1;
        int wRow = (bRow < 64) ? (nBase + bRow) : (nBase + (NV ? mid : F / 2) + bRow - 64);
        if constexpr (NV) {
            nvTile = reinterpret_cast<const NvTile *>(W) + (wRow / 16) * (K / 32);
            pW = nvTile->q[wRow % 16] + (tid & 1) * 8;
        } else if constexpr (Q8) {
            tile = reinterpret_cast<const Q8Tile *>(W) + (wRow / 16) * (K / 32);
            pW = reinterpret_cast<const uint8_t *>(tile->q[wRow % 16]) + (tid & 1) * 16;
        } else {
            pW = W + size_t(wRow & ~15) * K + size_t(wRow & 15) * 128 + bCol * 16;
            pS = S + (wRow >> 7) * K128;
        }
    }

    const uint32_t stsA0 =
        static_cast<uint32_t>(__cvta_generic_to_shared(&main.sA[0][tid >> 2][fp8Swiz4(tid >> 2, tid & 3)]));
    const uint32_t stsB0 = static_cast<uint32_t>(
        __cvta_generic_to_shared(&main.sB[0][tid >> 1][fp8Swiz4(tid >> 1, (tid & 1) * 2)]));
    const uint32_t baseLdA = static_cast<uint32_t>(
        __cvta_generic_to_shared(&main.sA[0][wm * 32 + lane][fp8Swiz4(wm * 32 + lane, 0)]));
    const uint32_t baseLdB = static_cast<uint32_t>(
        __cvta_generic_to_shared(&main.sB[0][wn * 32 + lane][fp8Swiz4(wn * 32 + lane, 0)]));

    auto readA = [](const __half *ptr) {
        auto v = __ldg(reinterpret_cast<const uint4 *>(ptr));
        if constexpr (BfInput)
            return bf16x8ToHalf(v);
        return v;
    };
    uint4 rA0 = readA(pA0);
    uint4 rA1 = readA(TailM ? pA1 : (pA0 + size_t(64) * K));
    uint4 rW = projectionChunk<NV>(pW);
    __half2 sVal;
    float fScaleNext = 0;
    if constexpr (NV)
        sVal = nv::scale(nvTile->scale[qrow & 15][tid & 1]);
    else if constexpr (Q8)
        sVal = q8Scale(tile, qrow);
    else {
        sVal = __float2half2_rn(256.f * __ldg(pS));
        fScaleNext = __ldg(pS + 1);
    }
    {
        uint4 wTmp;
        decode8<Q8, NV>(rW.x, rW.y, sVal, wTmp);
        fp8StU4(stsB0, wTmp);
        decode8<Q8, NV>(rW.z, rW.w, sVal, wTmp);
        fp8StU4(stsB0 ^ 16u, wTmp);
    }
    fp8StU4(stsA0, rA0);
    fp8StU4(stsA0 + 4096u, rA1);
    __syncthreads();

    uint32_t aFrag[2][4], bg[4], bu[4];
    fp8LdM4(aFrag[0], baseLdA);
    fp8LdM4(bg, baseLdB);
    fp8LdM4(bu, baseLdB + 4096u);

    auto runSub = [&](auto stTag, int nextAOff, int nextWOff, bool doNext, __half2 useScale) {
        constexpr int st = decltype(stTag)::value;
        constexpr uint32_t stOff = st ? 8192u : 0u;
        constexpr uint32_t nst = (st ^ 1) ? 8192u : 0u;
        if (doNext) {
            rA0 = readA(pA0 + nextAOff);
            rA1 = readA((TailM ? pA1 : (pA0 + size_t(64) * K)) + nextAOff);
            rW = projectionChunk<NV>(pW + nextWOff);
            if constexpr (NV)
                useScale = nv::scale((++nvTile)->scale[qrow & 15][tid & 1]);
            else if constexpr (Q8)
                useScale = q8Scale(++tile, qrow);
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int cur = ks & 1, nxt = cur ^ 1;
            if (ks < 3)
                fp8LdM4(aFrag[nxt], (baseLdA ^ uint32_t((ks + 1) << 4)) + stOff);
            if (ks == 2 && doNext) {
                uint4 wTmp;
                decode8<Q8, NV>(rW.x, rW.y, useScale, wTmp);
                fp8StU4(stsA0 + nst, rA0);
                fp8StU4(stsB0 + nst, wTmp);
            }
            if (ks == 3 && doNext) {
                uint4 wTmp;
                decode8<Q8, NV>(rW.z, rW.w, useScale, wTmp);
                fp8StU4(stsA0 + nst + 4096u, rA1);
                fp8StU4((stsB0 ^ 16u) + nst, wTmp);
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int nIdx = (mi & 1) ? (3 - ni) : ni;
                    fp8Mma1688(accG[mi][nIdx], aFrag[cur][mi * 2], aFrag[cur][mi * 2 + 1], bg[nIdx]);
                }
            }
            if (ks < 3)
                fp8LdM4(bg, (baseLdB ^ uint32_t((ks + 1) << 4)) + stOff);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int nIdx = (mi & 1) ? (3 - ni) : ni;
                    fp8Mma1688(accU[mi][nIdx], aFrag[cur][mi * 2], aFrag[cur][mi * 2 + 1], bu[nIdx]);
                }
            }
            if (ks < 3)
                fp8LdM4(bu, (baseLdB ^ uint32_t((ks + 1) << 4)) + stOff + 4096u);
        }
        if (doNext) {
            __syncthreads();
            fp8LdM4(aFrag[0], baseLdA + nst);
            fp8LdM4(bg, baseLdB + nst);
            fp8LdM4(bu, baseLdB + nst + 4096u);
        }
    };

#pragma unroll 1
    for (int k128 = 0; k128 < K128; k128++) {
        bool hasNext = k128 + 1 < K128;
        constexpr int Step = NV ? sizeof(NvTile) : Q8 ? sizeof(Q8Tile) : 32;
        constexpr int Next = (Q8 || NV) ? 4 * Step : 2048;
        runSub(Fp8StageTag<0>{}, 32, Step, true, sVal);
        runSub(Fp8StageTag<1>{}, 64, 2 * Step, true, sVal);
        runSub(Fp8StageTag<0>{}, 96, 3 * Step, true, sVal);
        if (!NV && !Q8 && hasNext) {
            sVal = __float2half2_rn(256.f * fScaleNext);
            if (k128 + 2 < K128)
                fScaleNext = __ldg(pS + k128 + 2);
        }
        runSub(Fp8StageTag<1>{}, 128, Next, hasNext, sVal);
        pA0 += 128;
        if constexpr (TailM)
            pA1 += 128;
        pW += Next;
    }

    __syncthreads();
    const int g = lane >> 2, t = lane & 3;
    auto swiglu = [=](float ga, float up) -> __half {
        if constexpr (NV) {
            ga *= factor;
            up *= factor;
        }
        float gf = roundBf16Fast(ga), uf = roundBf16Fast(up);
        float value = roundBf16Fast((gf / (1.f + expf(-gf))) * uf);
        if constexpr (BfInput)
            return __ushort_as_half(uint16_t(__float_as_uint(value) >> 16));
        return __float2half_rn(value);
    };
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = wm * 32 + mi * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c = wn * 32 + ni * 8 + 2 * t;
            *reinterpret_cast<__half2 *>(&epi[r0][c]) = __halves2half2(
                swiglu(accG[mi][ni][0], accU[mi][ni][0]), swiglu(accG[mi][ni][1], accU[mi][ni][1]));
            *reinterpret_cast<__half2 *>(&epi[r1][c]) = __halves2half2(
                swiglu(accG[mi][ni][2], accU[mi][ni][2]), swiglu(accG[mi][ni][3], accU[mi][ni][3]));
        }
    }
    __syncthreads();
    int bm, bn;
    fp8TileCoord<GroupM>((M + 127) >> 7, tilesN, bm, bn);
    int mBase = bm * BM, nBase = bn * BN_PAIR;
    const int eCol = tid & 7, eRowBase = tid >> 3;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = eRowBase + i * 32;
        if (!TailM || mBase + r < M) {
            uint4 v = *reinterpret_cast<const uint4 *>(&epi[r][eCol * 8]);
            size_t outOff = size_t(mBase + r) * F + startCol + nBase + eCol * 8;
            if constexpr (NV) {
                stGlobalCs4(outLocal + outOff, v);
                if (outRemote)
                    stGlobalCs4(outRemote + outOff, v);
            } else {
                *reinterpret_cast<uint4 *>(outLocal + outOff) = v;
                *reinterpret_cast<uint4 *>(outRemote + outOff) = v;
            }
        }
    }
}

template <int GroupM, int K_CONST, bool DualWrite, bool TailM, bool Q8 = false, bool BfInput = false,
          bool NV = false>
__global__
__launch_bounds__(256, 2) void fp8GemmBf16_128(const __half *__restrict__ A, const uint8_t *__restrict__ W,
                                               const float *__restrict__ S, B *__restrict__ outLocal,
                                               B *__restrict__ outRemote, int M, int N, int dstStride,
                                               int startCol, float factor = 1.f, int inner = K_CONST) {
    constexpr int BM = 128, BN = 128;
    const int K = NV ? inner : K_CONST, K128 = K / 128;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;

    extern __shared__ char dynRaw[];
    struct MainS {
        uint4 sA[2][128][4];
        uint4 sB[2][128][4];
    };
    auto &main = *reinterpret_cast<MainS *>(dynRaw);
    auto *epi = reinterpret_cast<B(*)[136]>(dynRaw);

    float acc[4][4][4] = {};

    const __half *pA0, *pA1;
    const uint8_t *pW;
    const float *pS = nullptr;
    const Q8Tile *tile = nullptr;
    const NvTile *nvTile = nullptr;
    const int qrow = tid >> 1;
    {
        int bm, bn;
        fp8TileCoord<GroupM>((M + 127) >> 7, N >> 7, bm, bn);
        int mBase = bm * BM, nBase = bn * BN;
        if constexpr (TailM) {
            int r0 = min(mBase + (tid >> 2), M - 1);
            int r1 = min(mBase + (tid >> 2) + 64, M - 1);
            pA0 = A + size_t(r0) * K + (tid & 3) * 8;
            pA1 = A + size_t(r1) * K + (tid & 3) * 8;
        } else {
            pA0 = A + size_t(mBase + (tid >> 2)) * K + (tid & 3) * 8;
            pA1 = pA0 + size_t(64) * K;
        }
        int wRow = nBase + (tid >> 1);
        if constexpr (NV) {
            nvTile = reinterpret_cast<const NvTile *>(W) + (wRow / 16) * (K / 32);
            pW = nvTile->q[wRow % 16] + (tid & 1) * 8;
        } else if constexpr (Q8) {
            tile = reinterpret_cast<const Q8Tile *>(W) + (wRow / 16) * (K / 32);
            pW = reinterpret_cast<const uint8_t *>(tile->q[wRow % 16]) + (tid & 1) * 16;
        } else {
            pW = W + size_t(wRow & ~15) * K + size_t(wRow & 15) * 128 + (tid & 1) * 16;
            pS = S + (wRow >> 7) * K128;
        }
    }

    const uint32_t stsA0 =
        static_cast<uint32_t>(__cvta_generic_to_shared(&main.sA[0][tid >> 2][fp8Swiz4(tid >> 2, tid & 3)]));
    const uint32_t stsB0 = static_cast<uint32_t>(
        __cvta_generic_to_shared(&main.sB[0][tid >> 1][fp8Swiz4(tid >> 1, (tid & 1) * 2)]));
    const uint32_t baseLdA = static_cast<uint32_t>(
        __cvta_generic_to_shared(&main.sA[0][wm * 64 + lane][fp8Swiz4(wm * 64 + lane, 0)]));
    const uint32_t baseLdB = static_cast<uint32_t>(
        __cvta_generic_to_shared(&main.sB[0][wn * 32 + lane][fp8Swiz4(wn * 32 + lane, 0)]));

    auto readA = [](const __half *ptr) {
        auto v = __ldg(reinterpret_cast<const uint4 *>(ptr));
        if constexpr (BfInput)
            return bf16x8ToHalf(v);
        return v;
    };
    uint4 rA0 = readA(pA0);
    uint4 rA1 = readA(TailM ? pA1 : (pA0 + size_t(64) * K));
    uint4 rW = projectionChunk<NV>(pW);
    __half2 sVal;
    float fScaleNext = 0;
    if constexpr (NV)
        sVal = nv::scale(nvTile->scale[qrow & 15][tid & 1]);
    else if constexpr (Q8)
        sVal = q8Scale(tile, qrow);
    else {
        sVal = __float2half2_rn(256.f * __ldg(pS));
        fScaleNext = __ldg(pS + 1);
    }
    {
        uint4 wTmp;
        decode8<Q8, NV>(rW.x, rW.y, sVal, wTmp);
        fp8StU4(stsB0, wTmp);
        decode8<Q8, NV>(rW.z, rW.w, sVal, wTmp);
        fp8StU4(stsB0 ^ 16u, wTmp);
    }
    fp8StU4(stsA0, rA0);
    fp8StU4(stsA0 + 4096u, rA1);
    __syncthreads();

    uint32_t a0[4], a1[4], bFrag[2][4];
    fp8LdM4(a0, baseLdA);
    fp8LdM4(a1, baseLdA + 2048u);
    fp8LdM4(bFrag[0], baseLdB);

    auto runSub = [&](auto stTag, int nextAOff, int nextWOff, bool doNext, __half2 useScale) {
        constexpr int st = decltype(stTag)::value;
        constexpr uint32_t stOff = st ? 8192u : 0u;
        constexpr uint32_t nst = (st ^ 1) ? 8192u : 0u;
        if (doNext) {
            rA0 = readA(pA0 + nextAOff);
            rA1 = readA((TailM ? pA1 : (pA0 + size_t(64) * K)) + nextAOff);
            rW = projectionChunk<NV>(pW + nextWOff);
            if constexpr (NV)
                useScale = nv::scale((++nvTile)->scale[qrow & 15][tid & 1]);
            else if constexpr (Q8)
                useScale = q8Scale(++tile, qrow);
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int cur = ks & 1, nxt = cur ^ 1;
            if (ks < 3)
                fp8LdM4(bFrag[nxt], (baseLdB ^ uint32_t((ks + 1) << 4)) + stOff);
            if (ks == 2 && doNext) {
                uint4 wTmp;
                decode8<Q8, NV>(rW.x, rW.y, useScale, wTmp);
                fp8StU4(stsA0 + nst, rA0);
                fp8StU4(stsB0 + nst, wTmp);
            }
            if (ks == 3 && doNext) {
                uint4 wTmp;
                decode8<Q8, NV>(rW.z, rW.w, useScale, wTmp);
                fp8StU4(stsA0 + nst + 4096u, rA1);
                fp8StU4((stsB0 ^ 16u) + nst, wTmp);
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int nIdx = (mi & 1) ? (3 - ni) : ni;
                    fp8Mma1688(acc[mi][nIdx], a0[mi * 2], a0[mi * 2 + 1], bFrag[cur][nIdx]);
                }
            }
            if (ks < 3)
                fp8LdM4(a0, (baseLdA ^ uint32_t((ks + 1) << 4)) + stOff);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int nIdx = (mi & 1) ? (3 - ni) : ni;
                    fp8Mma1688(acc[mi + 2][nIdx], a1[mi * 2], a1[mi * 2 + 1], bFrag[cur][nIdx]);
                }
            }
            if (ks < 3)
                fp8LdM4(a1, (baseLdA ^ uint32_t((ks + 1) << 4)) + stOff + 2048u);
        }
        if (doNext) {
            __syncthreads();
            fp8LdM4(a0, baseLdA + nst);
            fp8LdM4(a1, baseLdA + nst + 2048u);
            fp8LdM4(bFrag[0], baseLdB + nst);
        }
    };

#pragma unroll 1
    for (int k128 = 0; k128 < K128; k128++) {
        bool hasNext = k128 + 1 < K128;
        constexpr int Step = NV ? sizeof(NvTile) : Q8 ? sizeof(Q8Tile) : 32;
        constexpr int Next = (Q8 || NV) ? 4 * Step : 2048;
        runSub(Fp8StageTag<0>{}, 32, Step, true, sVal);
        runSub(Fp8StageTag<1>{}, 64, 2 * Step, true, sVal);
        runSub(Fp8StageTag<0>{}, 96, 3 * Step, true, sVal);
        if (!NV && !Q8 && hasNext) {
            sVal = __float2half2_rn(256.f * fScaleNext);
            if (k128 + 2 < K128)
                fScaleNext = __ldg(pS + k128 + 2);
        }
        runSub(Fp8StageTag<1>{}, 128, Next, hasNext, sVal);
        pA0 += 128;
        if constexpr (TailM)
            pA1 += 128;
        pW += Next;
    }

    int bm, bn;
    fp8TileCoord<GroupM>((M + 127) >> 7, N >> 7, bm, bn);
    int mBase = bm * BM, nBase = bn * BN;
    const int g = lane >> 2, t = lane & 3;
    const int eCol = tid & 15, eRowBase = tid >> 4;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        __syncthreads();
        if (wm == pass) {
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int c = wn * 32 + ni * 8 + 2 * t;
                    if constexpr (NV) {
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[mi][ni][j] *= factor;
                    }
                    *reinterpret_cast<__nv_bfloat162 *>(&epi[r0][c]) =
                        floats2Bf162RnFast(acc[mi][ni][0], acc[mi][ni][1]);
                    *reinterpret_cast<__nv_bfloat162 *>(&epi[r1][c]) =
                        floats2Bf162RnFast(acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = eRowBase + i * 16;
            if (!TailM || mBase + pass * 64 + r < M) {
                uint4 v = *reinterpret_cast<const uint4 *>(&epi[r][eCol * 8]);
                size_t outOff = size_t(mBase + pass * 64 + r) * dstStride + startCol + nBase + eCol * 8;
                if constexpr (NV) {
                    stGlobalCs4(outLocal + outOff, v);
                    if (outRemote)
                        stGlobalCs4(outRemote + outOff, v);
                } else {
                    *reinterpret_cast<uint4 *>(outLocal + outOff) = v;
                    if constexpr (DualWrite)
                        *reinterpret_cast<uint4 *>(outRemote + outOff) = v;
                }
            }
        }
    }
}

template <int GroupM, int K_CONST, bool DualWrite, bool TailM, bool HalfW = false, bool Product = false>
__global__ __launch_bounds__(256, 2) void bf16GemmBf16_128(const B *__restrict__ A, const B *__restrict__ W,
                                                           B *__restrict__ outLocal, B *__restrict__ outRemote,
                                                           int M, int N, int dstStride, int startCol) {
    static_assert(!Product || (HalfW && K_CONST == H));
    constexpr int BM = 128, BN = 128, K = K_CONST, K64 = K / 64;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;

    extern __shared__ char dynRaw[];
    struct MainS {
        uint4 sA[2][128][4];
        uint4 sB[2][128][4];
    };
    auto &main = *reinterpret_cast<MainS *>(dynRaw);
    auto *epi = reinterpret_cast<B(*)[136]>(dynRaw);

    float acc[4][4][4] = {};

    const B *pA0, *pA1, *pW0;
    {
        int bm, bn;
        fp8TileCoord<GroupM>((M + 127) >> 7, N >> 7, bm, bn);
        int mBase = bm * BM, nBase = bn * (Product ? BN / 2 : BN);
        if constexpr (TailM) {
            int r0 = min(mBase + (tid >> 2), M - 1);
            int r1 = min(mBase + (tid >> 2) + 64, M - 1);
            pA0 = A + size_t(r0) * K + (tid & 3) * 8;
            pA1 = A + size_t(r1) * K + (tid & 3) * 8;
        } else {
            pA0 = A + size_t(mBase + (tid >> 2)) * K + (tid & 3) * 8;
            pA1 = pA0 + size_t(64) * K;
        }
        int wGrp = tid >> 6;
        int wKChunk = (tid >> 4) & 3;
        int wSub = tid & 15;
        int wRow0 = nBase + wGrp * 16 + wSub;
        pW0 = W + size_t(wRow0 & ~15) * K + size_t(wKChunk * 16 + wSub) * 8;
    }

    const int wRowLocal0 = ((tid >> 6) << 4) + (tid & 15);
    const int wKCol = (tid >> 4) & 3;
    const uint32_t stsA0 =
        static_cast<uint32_t>(__cvta_generic_to_shared(&main.sA[0][tid >> 2][fp8Swiz4(tid >> 2, tid & 3)]));
    const uint32_t stsB0 =
        static_cast<uint32_t>(__cvta_generic_to_shared(&main.sB[0][wRowLocal0][fp8Swiz4(wRowLocal0, wKCol)]));
    const uint32_t baseLdA = static_cast<uint32_t>(
        __cvta_generic_to_shared(&main.sA[0][wm * 64 + lane][fp8Swiz4(wm * 64 + lane, 0)]));
    const int bRow = Product ? wn * 16 + (lane & 15) + (lane >> 4) * 64 : wn * 32 + lane;
    const uint32_t baseLdB =
        static_cast<uint32_t>(__cvta_generic_to_shared(&main.sB[0][bRow][fp8Swiz4(bRow, 0)]));

    {
        uint4 rA0 = __ldg(reinterpret_cast<const uint4 *>(pA0));
        uint4 rW0 = __ldg(reinterpret_cast<const uint4 *>(pW0));
        fp8StU4(stsA0, bf16x8ToHalf(rA0));
        fp8StU4(stsB0, (HalfW ? rW0 : bf16x8ToHalf(rW0)));
        uint4 rA1 = __ldg(reinterpret_cast<const uint4 *>(TailM ? pA1 : (pA0 + size_t(64) * K)));
        uint4 rW1 = __ldg(reinterpret_cast<const uint4 *>(pW0 + size_t(Product ? N / 2 : 64) * K));
        fp8StU4(stsA0 + 4096u, bf16x8ToHalf(rA1));
        fp8StU4(stsB0 + 4096u, (HalfW ? rW1 : bf16x8ToHalf(rW1)));
    }
    __syncthreads();

    uint32_t a0[4], a1[4], bFrag[2][4];
    fp8LdM4(a0, baseLdA);
    fp8LdM4(a1, baseLdA + 2048u);
    fp8LdM4(bFrag[0], baseLdB);

    auto runSub = [&](auto stTag, int nextAOff, int nextWOff, bool doNext) {
        constexpr int st = decltype(stTag)::value;
        constexpr uint32_t stOff = st ? 8192u : 0u;
        constexpr uint32_t nst = (st ^ 1) ? 8192u : 0u;
        uint4 rA, rW;
        if (doNext) {
            rA = __ldg(reinterpret_cast<const uint4 *>(pA0 + nextAOff));
            rW = __ldg(reinterpret_cast<const uint4 *>(pW0 + nextWOff));
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int cur = ks & 1, nxt = cur ^ 1;
            if (ks < 3)
                fp8LdM4(bFrag[nxt], (baseLdB ^ uint32_t((ks + 1) << 4)) + stOff);
            if (ks == 1 && doNext) {
                fp8StU4(stsA0 + nst, bf16x8ToHalf(rA));
                rA = __ldg(reinterpret_cast<const uint4 *>((TailM ? pA1 : (pA0 + size_t(64) * K)) + nextAOff));
            }
            if (ks == (HalfW ? 1 : 2) && doNext) {
                fp8StU4(stsB0 + nst, (HalfW ? rW : bf16x8ToHalf(rW)));
                rW = __ldg(reinterpret_cast<const uint4 *>(pW0 + size_t(Product ? N / 2 : 64) * K + nextWOff));
            }
            if (ks == (HalfW ? 2 : 3) && doNext) {
                fp8StU4(stsA0 + nst + 4096u, bf16x8ToHalf(rA));
                fp8StU4(stsB0 + nst + 4096u, (HalfW ? rW : bf16x8ToHalf(rW)));
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int nIdx = (mi & 1) ? (3 - ni) : ni;
                    fp8Mma1688(acc[mi][nIdx], a0[mi * 2], a0[mi * 2 + 1], bFrag[cur][nIdx]);
                }
            }
            if (ks < 3)
                fp8LdM4(a0, (baseLdA ^ uint32_t((ks + 1) << 4)) + stOff);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int nIdx = (mi & 1) ? (3 - ni) : ni;
                    fp8Mma1688(acc[mi + 2][nIdx], a1[mi * 2], a1[mi * 2 + 1], bFrag[cur][nIdx]);
                }
            }
            if (ks < 3)
                fp8LdM4(a1, (baseLdA ^ uint32_t((ks + 1) << 4)) + stOff + 2048u);
        }
        if (doNext) {
            __syncthreads();
            fp8LdM4(a0, baseLdA + nst);
            fp8LdM4(a1, baseLdA + nst + 2048u);
            fp8LdM4(bFrag[0], baseLdB + nst);
        }
    };

#pragma unroll 1
    for (int k64 = 0; k64 < K64; ++k64) {
        runSub(Fp8StageTag<0>{}, 32, 512, true);
        runSub(Fp8StageTag<1>{}, 64, 1024, k64 + 1 < K64);
        pA0 += 64;
        if constexpr (TailM)
            pA1 += 64;
        pW0 += 1024;
    }

    int bm, bn;
    fp8TileCoord<GroupM>((M + 127) >> 7, N >> 7, bm, bn);
    int mBase = bm * BM, nBase = bn * BN;
    const int g = lane >> 2, t = lane & 3;
    if constexpr (Product) {
        // Columns 0..15 of a warp are gate values and 16..31 are up values.
        // Match the standalone BF16 projection and SwiGLU rounding points.
        __syncthreads();
        auto *tile = reinterpret_cast<B(*)[72]>(dynRaw);
        auto product = [](float a, float b) {
            float v = float(B(a));
            return B(v / (1.f + expf(-v)) * float(B(b)));
        };
#pragma unroll
        for (int mi = 0; mi < 4; mi++) {
#pragma unroll
            for (int ni = 0; ni < 2; ni++) {
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    int row = wm * 64 + mi * 16 + g + r * 8, col = wn * 16 + ni * 8 + 2 * t;
                    auto z = acc[mi][ni] + r * 2, u = acc[mi][ni + 2] + r * 2;
                    *reinterpret_cast<__nv_bfloat162 *>(&tile[row][col]) =
                        __nv_bfloat162(product(z[0], u[0]), product(z[1], u[1]));
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int it = 0; it < 4; it++) {
            int row = it * 32 + tid / 8, col = tid % 8 * 8;
            if (!TailM || mBase + row < M) {
                auto v = *reinterpret_cast<const uint4 *>(&tile[row][col]);
                int pos = (mBase + row) * dstStride + bn * 64 + col;
                *reinterpret_cast<uint4 *>(outLocal + pos) = v;
                if constexpr (DualWrite)
                    *reinterpret_cast<uint4 *>(outRemote + pos) = v;
            }
        }
        return;
    }
    const int eCol = tid & 15, eRowBase = tid >> 4;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        __syncthreads();
        if (wm == pass) {
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int c = wn * 32 + ni * 8 + 2 * t;
                    *reinterpret_cast<__nv_bfloat162 *>(&epi[r0][c]) =
                        floats2Bf162RnFast(acc[mi][ni][0], acc[mi][ni][1]);
                    *reinterpret_cast<__nv_bfloat162 *>(&epi[r1][c]) =
                        floats2Bf162RnFast(acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = eRowBase + i * 16;
            if (!TailM || mBase + pass * 64 + r < M) {
                uint4 v = *reinterpret_cast<const uint4 *>(&epi[r][eCol * 8]);
                size_t outOff = size_t(mBase + pass * 64 + r) * dstStride + startCol + nBase + eCol * 8;
                *reinterpret_cast<uint4 *>(outLocal + outOff) = v;
                if constexpr (DualWrite)
                    *reinterpret_cast<uint4 *>(outRemote + outOff) = v;
            }
        }
    }
}

void initFp8DirectTuring() {
    auto cfg = [](const void *fn) {
        GPU(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768));
        GPU(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    };
    cfg((const void *)fp8GateUp128<4, false, false, true, false>);
    cfg((const void *)fp8GateUp128<4, false, false, true, true>);
    cfg((const void *)fp8GateUp128<4, true, false, true, false>);
    cfg((const void *)fp8GateUp128<4, true, false, true, true>);
    cfg((const void *)fp8GemmBf16_128<4, 0, false, false, false, false, true>);
    cfg((const void *)fp8GemmBf16_128<4, 0, false, false, false, true, true>);
    cfg((const void *)fp8GemmBf16_128<4, 0, false, true, false, false, true>);
    cfg((const void *)fp8GemmBf16_128<4, 0, false, true, false, true, true>);
    cfg((const void *)fp8GateUp128<4, false>);
    cfg((const void *)fp8GateUp128<4, true>);
    cfg((const void *)fp8GemmBf16_128<4, H, false, false>);
    cfg((const void *)fp8GemmBf16_128<4, H, false, true>);
    cfg((const void *)fp8GemmBf16_128<4, Q, true, false>);
    cfg((const void *)fp8GemmBf16_128<4, Q, true, true>);
    cfg((const void *)fp8GemmBf16_128<2, F, true, false>);
    cfg((const void *)fp8GemmBf16_128<2, F, true, true>);
    cfg((const void *)bf16GemmBf16_128<2, H * DraftLayers, true, false>);
    cfg((const void *)bf16GemmBf16_128<2, H * DraftLayers, true, true>);
    cfg((const void *)bf16GemmBf16_128<4, H, false, false>);
    cfg((const void *)bf16GemmBf16_128<4, H, false, true>);
}

namespace {
void initQ8Turing();
}

void createPlans(Device &d) {
    initAttentionTuring();
    initDraftTuring();
    initFp8DirectTuring();
    initQ8Turing();
    d.plans = new DensePlans;
    GPU(cublasCreate(&d.plans->blas));
    GPU(cublasLtCreate(&d.plans->lt));
    GPU(cublasSetStream(d.plans->blas, d.stream));
}
// Head-sharded TP uses the same activation and KV layout for both networks.
// Mixed GGUF text pairs can share the head split, while keeping their
// own per-tensor representation. The vision encoder runs on rank zero.
bool selectTuringTP(const GGFiles &files, GGWeights &weights) {
    auto supportsTiles = [](const gguf::Reader &reader) {
        for (auto &[name, tensor] : reader.tensors)
            if (tensor.shape.size() == 2 && tensor.type != gguf::Q8_0 && name != "v.position_embd.weight")
                return false;
        return true;
    };
    if ((files.target && !supportsTiles(*files.target)) ||
        (files.assistant && !supportsTiles(*files.assistant)))
        return false;
    if (files.target)
        weights.target = GGLayout::Q8Tiles;
    if (files.assistant)
        weights.draft = GGLayout::Q8Tiles;
    if (files.projector && supportsTiles(*files.projector))
        weights.projector = GGLayout::Q8Tiles;
    return true;
}
// Interleave one stripe at a time before serving the first request.
constexpr int PackRows = 1024;
void planTuring(Device &d, Allocation &arena, const Layout &layout, bool peer, bool direct, bool secondary) {
    auto &p = *d.plans;
    const int m = layout.rows;
    // A separate GEMM plan is only needed for a non-tiled draft selector.
    const int verifyRows = bucket(layout.outputs);
    const int firstGemm = bucket(turingRowLimit(d) + 1);
    auto planSelector = [&]() {
        if (verifyRows < firstGemm)
            return;
        p.output = arena.take<float>(size_t(verifyRows) * Rank);
        if (!arena.ptr)
            return;
        GPU(cublasSetWorkspace(p.blas, d.t.blasSpace, BlasBytes));
        for (int rows = firstGemm; rows <= verifyRows; rows *= 2)
            p.prepare(d, rows, Rank, H);
    };
    // One slot covers 16 heads with D outputs and two statistics on
    // the smaller rank. Match the existing partial buffer in engine.cpp.
    p.maxPartialRows = std::max(m, 64);
    p.partialFloats = size_t(p.maxPartialRows) * (secondary ? 16 : 32) * (D + 2);
    if (d.gg.target == GGLayout::Native && (!layout.depth || d.gg.draft == GGLayout::Native)) {
        // Dequantize one panel per GEMM instead of expanding the same weights
        // once per 64 prompt rows. The scratch area is shared by all layers.
        if (m >= GgPanelMin) {
            p.ggPanel = true;
            p.weight = arena.take<__half>(GgPanelElements);
        }
        return;
    }
    if (direct) {
        // Direct GEMMs read packed weights. A single stripe suffices for the
        // initial permutation. Only non-tiled selectors can require cuBLAS.
        constexpr size_t stripe = size_t(PackRows) * H * DraftLayers;
        static_assert(stripe >= size_t(Rank) * H && H * DraftLayers >= F);
        // Packing and the draft selector never overlap the target projections.
        // Keep one shared scratch area large enough for the widest INT8 input.
        size_t scratch = d.w8a8 ? std::max(stripe, size_t(m) * F / 2) : stripe;
        // Both ranks load packed targets directly. An NVFP4 assistant only
        // needs BF16 packing for the selector and convolution, both K=H.
        if (d.nvTarget || d.gg.target == GGLayout::Q8Tiles) {
            if (!layout.depth || d.gg.draft == GGLayout::Q8Tiles)
                scratch = 0;
            else if (d.nvDraft)
                scratch = size_t(PackRows) * H;
        }
        p.weight = arena.take<__half>(scratch);
        // The peer also holds its residual and two FP32 norm weights here.
        // Reserve staging for the largest small-row draft FC.
        size_t input = size_t(m) * H;
        if (secondary)
            input = std::max((size_t(m) * 2 + 4) * H, size_t(std::min(m, directTileRows(d))) * H * DraftLayers);
        p.input = arena.take<__half>(input);
        p.shared = reinterpret_cast<__half *>(d.t.mid);
        if (d.w8a8) {
            d.t.quant = reinterpret_cast<uint8_t *>(p.weight);
            d.t.scales = arena.take<float>(m);
        }
        if (!secondary && d.draft.selector && d.gg.draft == GGLayout::None && !tiledGraphs(d))
            planSelector();
        return;
    }
    if (d.nvTarget && (!d.draft.fc || d.nvDraft)) {
        if (d.draft.fc)
            p.weight = arena.take<__half>(size_t(PackRows) * H);
        return;
    }
    const int tp = peer ? 2 : 1;
    const size_t weights = std::max(size_t(F) * H * (2 / tp), d.draft.fc ? size_t(H) * H * DraftLayers : 0);
    p.weight = arena.take<__half>(weights);
    if (d.w8a8) {
        // Weight packing has finished before the first activation is quantized.
        require(weights * sizeof(__half) >= size_t(m) * F, "Insufficient W8A8 scratch");
        d.t.quant = reinterpret_cast<uint8_t *>(p.weight);
        d.t.scales = arena.take<float>(m);
    }
    p.input = arena.take<__half>(size_t(m) * (d.draft.fc ? H * DraftLayers : F));
    p.output = arena.take<float>(size_t(m) * 2 * F / tp);
    if (!arena.ptr)
        return;
    GPU(cublasSetWorkspace(p.blas, d.t.blasSpace, BlasBytes));
    for (int rows = firstGemm; rows <= m; rows *= 2) {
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
template <int Tiles, int Warps, bool Product = false>
__device__ __forceinline__ void finishSmall(const float4 (&sum)[Tiles], B *y, int m, int n, int r, int t,
                                            B *mirror = nullptr, float factor = 1.f) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, col = lane & 3;
    __shared__ float4 partial[Tiles][Warps][32];
#pragma unroll
    for (int b = 0; b < Tiles; ++b)
        partial[b][warp][lane] = sum[b];
    __syncthreads();
    if (warp < Tiles) {
        float4 out = partial[warp][0][lane];
#pragma unroll
        for (int i = 1; i < Warps; ++i) {
            auto val = partial[warp][i][lane];
            out.x += val.x;
            out.y += val.y;
            out.z += val.z;
            out.w += val.w;
        }
        int tok = t + 8 * warp + 2 * col;
        auto store = [&](int tt, float a, float b) {
            if (tt >= m)
                return;
            a *= factor;
            b *= factor;
            if constexpr (Product) {
                float gate = roundBf16Fast(a), up = roundBf16Fast(b);
                B val = __ushort_as_bfloat16(floatToBf16BitsFast((gate / (1.f + expf(-gate))) * up));
                y[tt * n + r] = val;
                if (mirror)
                    mirror[tt * n + r] = val;
            } else {
                B va = __ushort_as_bfloat16(floatToBf16BitsFast(a));
                B vb = __ushort_as_bfloat16(floatToBf16BitsFast(b));
                y[tt * n + r] = va;
                y[tt * n + r + 8] = vb;
                if (mirror) {
                    mirror[tt * n + r] = va;
                    mirror[tt * n + r + 8] = vb;
                }
            }
        };
        store(tok, out.x, out.z);
        store(tok + 1, out.y, out.w);
    }
}

// The last warp of each O/Down tile stages one uint4 per output channel.
// H/2 channels cover both FP32 norm vectors before exchangeBarrier.
struct NormStage {
    const uint4 *post{}, *next{};
    uint4 *dst{};
};

template <int Width, int Warps> __device__ __forceinline__ void stageNorm(NormStage stage, int baseCol) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (stage.dst && blockIdx.z == 0 && blockIdx.y == 0 && warp == Warps - 1 && lane < Width) {
        int i = baseCol + lane;
        uint4 v = i < H / 4 ? __ldg(stage.post + i) : __ldg(stage.next + i - H / 4);
        stGlobalCs4(stage.dst + i, v);
    }
}

// Keep the K partitions in their original FP32 reduction order.
// Gate/Up emits 16 fused outputs, a plain projection emits 32 columns.
template <bool Product, bool HalfOut, int Warps, int Tiles>
__device__ __forceinline__ void finishPair(const float4 (&sumG)[Tiles], const float4 (&sumU)[Tiles],
                                           float factor, B *y, B *mirror, int m, int stride, int t, int baseCol,
                                           NormStage stage = {}) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = lane >> 2, col = lane & 3;
    constexpr int Width = Product ? 16 : 32;
    __shared__ union {
        float4 partial[Tiles][Warps][32];
        uint16_t out[Tiles][8][Width];
    } smem;
    auto reduce = [&](const float4 (&values)[Tiles], bool first) {
#pragma unroll
        for (int b = 0; b < Tiles; ++b)
            smem.partial[b][warp][lane] = values[b];
        __syncthreads();
        if constexpr (!Product) {
            if (first)
                stageNorm<Width, Warps>(stage, baseCol);
        }
        float4 out{};
        if (warp < Tiles) {
            out = smem.partial[warp][0][lane];
#pragma unroll
            for (int i = 1; i < Warps; ++i) {
                auto v = smem.partial[warp][i][lane];
                out.x += v.x;
                out.y += v.y;
                out.z += v.z;
                out.w += v.w;
            }
        }
        __syncthreads();
        return out;
    };
    float4 gOut = reduce(sumG, true);
    float4 uOut = reduce(sumU, false);
    if (warp < Tiles) {
        if constexpr (!Product) {
            auto store = [&](float4 a, int offset) {
                smem.out[warp][2 * col][row + offset] = floatToBf16BitsFast(a.x * factor);
                smem.out[warp][2 * col][row + offset + 8] = floatToBf16BitsFast(a.z * factor);
                smem.out[warp][2 * col + 1][row + offset] = floatToBf16BitsFast(a.y * factor);
                smem.out[warp][2 * col + 1][row + offset + 8] = floatToBf16BitsFast(a.w * factor);
            };
            store(gOut, 0);
            store(uOut, 16);
        } else {
            auto cvt = [&](float a, float b) -> uint16_t {
                float gate = float(B(a * factor)), up = float(B(b * factor));
                B val = B((gate / (1.f + expf(-gate))) * up);
                if constexpr (HalfOut)
                    return __half_as_ushort(__float2half_rn(float(val)));
                return __bfloat16_as_ushort(val);
            };
            smem.out[warp][2 * col][row] = cvt(gOut.x, uOut.x);
            smem.out[warp][2 * col][row + 8] = cvt(gOut.z, uOut.z);
            smem.out[warp][2 * col + 1][row] = cvt(gOut.y, uOut.y);
            smem.out[warp][2 * col + 1][row + 8] = cvt(gOut.w, uOut.w);
        }
        __syncwarp();
        if (lane < Width) {
            int rr = lane / (Width / 8), h2 = lane % (Width / 8);
            int tt = t + 8 * warp + rr;
            if (tt < m) {
                uint4 v = reinterpret_cast<const uint4 *>(smem.out[warp][rr])[h2];
                *reinterpret_cast<uint4 *>(y + size_t(tt) * stride + baseCol + h2 * 8) = v;
                if (mirror)
                    stGlobalCs4(mirror + size_t(tt) * stride + baseCol + h2 * 8, v);
            }
        }
    }
}

// Adjacent Gate/Up tiles reuse activation fragments, with one K group live.
template <int Tiles, bool HalfIn>
__global__ __launch_bounds__(256, Tiles <= 4 ? 2 : 1) void smallNvGate32(const B *__restrict__ x,
                                                                         const NvTile *__restrict__ w,
                                                                         float factor, B *__restrict__ y, int m,
                                                                         int n, int stride,
                                                                         B *__restrict__ mirror) {
    static_assert(Tiles >= 3 && Tiles <= 6);
    constexpr int Warps = 8, Groups = H / 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = lane >> 2, col = lane & 3;
    const int t = blockIdx.y * (8 * Tiles);
    int offset[Tiles];
#pragma unroll
    for (int i = 0; i < Tiles; ++i)
        offset[i] = min(t + 8 * i + row, m - 1) * H + 8 * col;

    // The packed matrix holds all gate columns followed by all up columns.
    // Accumulate in the order gate0, up0, gate1, up1.
    const unsigned start = 2 * blockIdx.x * Groups;
    float4 sum[4][Tiles] = {};
#pragma unroll 1
    for (int g = warp; g < Groups; g += Warps) {
        uint4 xv[Tiles];
#pragma unroll
        for (int i = 0; i < Tiles; ++i) {
            uint4 v = __ldg(reinterpret_cast<const uint4 *>(x + (offset[i] + g * 32)));
            xv[i] = HalfIn ? v : bf16x8ToHalf(v);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto &v = w[start + g + (j / 2 + (j % 2) * (n / 32)) * Groups];
            unsigned lo = __ldcs(reinterpret_cast<const unsigned *>(v.q[row]) + col);
            unsigned hi = __ldcs(reinterpret_cast<const unsigned *>(v.q[row + 8]) + col);
            uint4 a = nv::unpack(lo, nv::scale(__ldcs(&v.scale[row][col / 2])));
            uint4 b = nv::unpack(hi, nv::scale(__ldcs(&v.scale[row + 8][col / 2])));
#pragma unroll
            for (int i = 0; i < Tiles; ++i) {
#pragma unroll
                for (int h = 0; h < 4; ++h)
                    mma(sum[j][i], reinterpret_cast<unsigned *>(&a)[h], reinterpret_cast<unsigned *>(&b)[h],
                        reinterpret_cast<unsigned *>(&xv[i])[h]);
            }
        }
    }

    const int baseCol = blockIdx.x * 32;
    finishPair<true, HalfIn, Warps>(sum[0], sum[1], factor, y, mirror, m, stride, t, baseCol);
    __syncthreads(); // The second tile reuses the reduction buffer.
    finishPair<true, HalfIn, Warps>(sum[2], sum[3], factor, y, mirror, m, stride, t, baseCol + 16);
}

// Interleave 16 channels across the MMA output. Short K at 9-16 rows benefits
// from paired 64-bit loads. Longer reductions prefetch one K group ahead.
template <bool Product, int Warps, int Tiles, bool HalfIn, int SplitK = 1, bool Wide = false, bool Pair = false>
__global__ __launch_bounds__(Warps * 32) void smallNv(const B *__restrict__ x, const NvTile *__restrict__ w,
                                                      float factor, B *__restrict__ y, int m, int n, int k,
                                                      int stride, B *__restrict__ mirror,
                                                      float4 *__restrict__ scratch = nullptr,
                                                      int *__restrict__ done = nullptr, NormStage stage = {}) {
    static_assert(!Pair || (!Product && !Wide && SplitK == 1));
    constexpr bool FullGateTile = Product && Tiles >= 2;
    constexpr bool HalfOut = Product && HalfIn;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = lane >> 2, col = lane & 3;
    const int t = blockIdx.y * (8 * Tiles);
    const int groups = k >> 5;

    const B *xPtr[Tiles];
#pragma unroll
    for (int i = 0; i < Tiles; ++i)
        xPtr[i] = x + size_t(min(t + 8 * i + row, m - 1)) * k + 8 * col;

    constexpr int Width = Pair ? 32 : 16;
    // Reuse each activation load across two 16-channel fragments. Gate/Up uses
    // matching columns in both halves, plain projections use adjacent columns.
    if constexpr (FullGateTile || Pair) {
        static_assert(SplitK == 1);
        const int baseCol = blockIdx.x * Width;
        const NvTile *wG = w + (baseCol >> 4) * groups;
        const NvTile *wU = wG + (Pair ? 1 : (n >> 5)) * groups;
        const int odd = col & 1, half = col >> 1;
        const int myRow = odd ? (row + 8) : row;
        float4 sumG[Tiles] = {}, sumU[Tiles] = {};

        auto step = [&](uint2 qG, uint8_t sG, uint2 qU, uint8_t sU, const uint4 xv[Tiles]) {
            unsigned mG = odd ? qG.y : qG.x, snG = odd ? qG.x : qG.y;
            unsigned pG = __shfl_xor_sync(0xffffffffu, snG, 1);
            unsigned spG = __shfl_xor_sync(0xffffffffu, unsigned(sG), 1);
            uint4 aG = nv::unpack(odd ? pG : mG, nv::scale(odd ? uint8_t(spG) : sG));
            uint4 bG = nv::unpack(odd ? mG : pG, nv::scale(odd ? sG : uint8_t(spG)));
            unsigned mU = odd ? qU.y : qU.x, snU = odd ? qU.x : qU.y;
            unsigned pU = __shfl_xor_sync(0xffffffffu, snU, 1);
            unsigned spU = __shfl_xor_sync(0xffffffffu, unsigned(sU), 1);
            uint4 aU = nv::unpack(odd ? pU : mU, nv::scale(odd ? uint8_t(spU) : sU));
            uint4 bU = nv::unpack(odd ? mU : pU, nv::scale(odd ? sU : uint8_t(spU)));
#pragma unroll
            for (int i = 0; i < Tiles; ++i) {
                uint4 v = HalfIn ? xv[i] : bf16x8ToHalf(xv[i]);
#pragma unroll
                for (int p = 0; p < 4; ++p)
                    mma(sumG[i], reinterpret_cast<unsigned *>(&aG)[p], reinterpret_cast<unsigned *>(&bG)[p],
                        reinterpret_cast<unsigned *>(&v)[p]);
#pragma unroll
                for (int p = 0; p < 4; ++p)
                    mma(sumU[i], reinterpret_cast<unsigned *>(&aU)[p], reinterpret_cast<unsigned *>(&bU)[p],
                        reinterpret_cast<unsigned *>(&v)[p]);
            }
        };

        int g = warp;
        if (g < groups) {
            uint2 cqG = __ldcs(reinterpret_cast<const uint2 *>(wG[g].q[myRow]) + half);
            uint8_t csG = __ldcs(&wG[g].scale[myRow][half]);
            uint2 cqU = __ldcs(reinterpret_cast<const uint2 *>(wU[g].q[myRow]) + half);
            uint8_t csU = __ldcs(&wU[g].scale[myRow][half]);
            uint4 curX[Tiles];
#pragma unroll
            for (int i = 0; i < Tiles; ++i)
                curX[i] = __ldg(reinterpret_cast<const uint4 *>(xPtr[i] + g * 32));
#pragma unroll 1
            for (; g + Warps < groups; g += Warps) {
                const int ng = g + Warps;
                uint2 nqG = __ldcs(reinterpret_cast<const uint2 *>(wG[ng].q[myRow]) + half);
                uint8_t nsG = __ldcs(&wG[ng].scale[myRow][half]);
                uint2 nqU = __ldcs(reinterpret_cast<const uint2 *>(wU[ng].q[myRow]) + half);
                uint8_t nsU = __ldcs(&wU[ng].scale[myRow][half]);
                uint4 nxtX[Tiles];
#pragma unroll
                for (int i = 0; i < Tiles; ++i)
                    nxtX[i] = __ldg(reinterpret_cast<const uint4 *>(xPtr[i] + ng * 32));
                step(cqG, csG, cqU, csU, curX);
                cqG = nqG;
                csG = nsG;
                cqU = nqU;
                csU = nsU;
#pragma unroll
                for (int i = 0; i < Tiles; ++i)
                    curX[i] = nxtX[i];
            }
            step(cqG, csG, cqU, csU, curX);
        }

        finishPair<Product, HalfOut, Warps>(sumG, sumU, factor, y, mirror, m, stride, t, baseCol, stage);
        return;
    }

    const int baseCol = blockIdx.x * (Product ? 8 : 16);
    const int r = baseCol + row;
    const int r2 = r + (Product ? n / 2 : 8);
    const int sp = (SplitK > 1) ? blockIdx.z : 0;
    constexpr int GStride = Warps * SplitK;

    float4 sum[Tiles] = {};
    if constexpr (Wide) {
        const int odd = col & 1, half = col >> 1;
        const int myCh = odd ? r2 : r;
        const NvTile *myW = w + (myCh >> 4) * groups;
        const int myRow = myCh & 15;
#pragma unroll 2
        for (int g = sp * Warps + warp; g < groups; g += GStride) {
            uint2 q2 = __ldcs(reinterpret_cast<const uint2 *>(myW[g].q[myRow]) + half);
            uint8_t sc = __ldcs(&myW[g].scale[myRow][half]);
            unsigned mine = odd ? q2.y : q2.x, send = odd ? q2.x : q2.y;
            unsigned peer = __shfl_xor_sync(0xffffffffu, send, 1);
            unsigned scPeer = __shfl_xor_sync(0xffffffffu, unsigned(sc), 1);
            uint4 a = nv::unpack(odd ? peer : mine, nv::scale(odd ? uint8_t(scPeer) : sc));
            uint4 b = nv::unpack(odd ? mine : peer, nv::scale(odd ? sc : uint8_t(scPeer)));
#pragma unroll
            for (int i = 0; i < Tiles; ++i) {
                uint4 raw = __ldg(reinterpret_cast<const uint4 *>(xPtr[i] + g * 32));
                uint4 v = HalfIn ? raw : bf16x8ToHalf(raw);
#pragma unroll
                for (int p = 0; p < 4; ++p)
                    mma(sum[i], reinterpret_cast<unsigned *>(&a)[p], reinterpret_cast<unsigned *>(&b)[p],
                        reinterpret_cast<unsigned *>(&v)[p]);
            }
        }
    } else {
        int g = sp * Warps + warp;
        if (g < groups) {
            const NvTile *wA = w + (r >> 4) * groups, *wB = w + (r2 >> 4) * groups;
            const int rA = r & 15, rB = r2 & 15, scIdx = col >> 1;
            unsigned qa = __ldcs(reinterpret_cast<const unsigned *>(wA[g].q[rA]) + col);
            unsigned qb = __ldcs(reinterpret_cast<const unsigned *>(wB[g].q[rB]) + col);
            uint8_t sa = __ldcs(&wA[g].scale[rA][scIdx]);
            uint8_t sb = __ldcs(&wB[g].scale[rB][scIdx]);
            uint4 curX[Tiles];
#pragma unroll
            for (int i = 0; i < Tiles; ++i)
                curX[i] = __ldg(reinterpret_cast<const uint4 *>(xPtr[i] + g * 32));
#pragma unroll 1
            for (; g + GStride < groups; g += GStride) {
                const int ng = g + GStride;
                unsigned nqa = __ldcs(reinterpret_cast<const unsigned *>(wA[ng].q[rA]) + col);
                unsigned nqb = __ldcs(reinterpret_cast<const unsigned *>(wB[ng].q[rB]) + col);
                uint8_t nsa = __ldcs(&wA[ng].scale[rA][scIdx]);
                uint8_t nsb = __ldcs(&wB[ng].scale[rB][scIdx]);
                uint4 nxtX[Tiles];
#pragma unroll
                for (int i = 0; i < Tiles; ++i)
                    nxtX[i] = __ldg(reinterpret_cast<const uint4 *>(xPtr[i] + ng * 32));
                uint4 a = nv::unpack(qa, nv::scale(sa));
                uint4 b = nv::unpack(qb, nv::scale(sb));
#pragma unroll
                for (int i = 0; i < Tiles; ++i) {
                    uint4 v = HalfIn ? curX[i] : bf16x8ToHalf(curX[i]);
#pragma unroll
                    for (int p = 0; p < 4; ++p)
                        mma(sum[i], reinterpret_cast<unsigned *>(&a)[p], reinterpret_cast<unsigned *>(&b)[p],
                            reinterpret_cast<unsigned *>(&v)[p]);
                    curX[i] = nxtX[i];
                }
                qa = nqa;
                qb = nqb;
                sa = nsa;
                sb = nsb;
            }
            {
                uint4 a = nv::unpack(qa, nv::scale(sa));
                uint4 b = nv::unpack(qb, nv::scale(sb));
#pragma unroll
                for (int i = 0; i < Tiles; ++i) {
                    uint4 v = HalfIn ? curX[i] : bf16x8ToHalf(curX[i]);
#pragma unroll
                    for (int p = 0; p < 4; ++p)
                        mma(sum[i], reinterpret_cast<unsigned *>(&a)[p], reinterpret_cast<unsigned *>(&b)[p],
                            reinterpret_cast<unsigned *>(&v)[p]);
                }
            }
        }
    }

    __shared__ union {
        float4 partial[Tiles][Warps][32];
        uint16_t out[Tiles][8][16];
    } smem;
#pragma unroll
    for (int b = 0; b < Tiles; ++b)
        smem.partial[b][warp][lane] = sum[b];
    __syncthreads();

    auto emitWarp = [&](float4 out, int wIdx) {
        if constexpr (Product) {
            auto cvt = [&](float a, float b) -> uint16_t {
                float gate = roundBf16Fast(a * factor), up = roundBf16Fast(b * factor);
                float val = roundBf16Fast((gate / (1.f + expf(-gate))) * up);
                if constexpr (HalfOut)
                    return __half_as_ushort(__float2half_rn(val));
                return uint16_t(__float_as_uint(val) >> 16);
            };
            uint16_t v0 = cvt(out.x, out.z), v1 = cvt(out.y, out.w);
            smem.out[wIdx][2 * col][row] = v0;
            smem.out[wIdx][2 * col + 1][row] = v1;
            __syncwarp();
            if (lane < 8) {
                int tt = t + 8 * wIdx + lane;
                if (tt < m) {
                    uint4 v = *reinterpret_cast<const uint4 *>(smem.out[wIdx][lane]);
                    *reinterpret_cast<uint4 *>(y + size_t(tt) * stride + baseCol) = v;
                    if (mirror)
                        stGlobalCs4(mirror + size_t(tt) * stride + baseCol, v);
                }
            }
        } else {
            uint16_t a0 = floatToBf16BitsFast(out.x * factor);
            uint16_t b0 = floatToBf16BitsFast(out.z * factor);
            uint16_t a1 = floatToBf16BitsFast(out.y * factor);
            uint16_t b1 = floatToBf16BitsFast(out.w * factor);
            smem.out[wIdx][2 * col][row] = a0;
            smem.out[wIdx][2 * col][row + 8] = b0;
            smem.out[wIdx][2 * col + 1][row] = a1;
            smem.out[wIdx][2 * col + 1][row + 8] = b1;
            __syncwarp();
            if (lane < 16) {
                int rr = lane >> 1, h2 = lane & 1;
                int tt = t + 8 * wIdx + rr;
                if (tt < m) {
                    uint4 v = reinterpret_cast<const uint4 *>(smem.out[wIdx][rr])[h2];
                    B *p0 = y + size_t(tt) * stride + baseCol + h2 * 8;
                    *reinterpret_cast<uint4 *>(p0) = v;
                    if (mirror)
                        stGlobalCs4(mirror + size_t(tt) * stride + baseCol + h2 * 8, v);
                }
            }
        }
    };

    if constexpr (!Product)
        stageNorm<Width, Warps>(stage, baseCol);
    if constexpr (SplitK == 1) {
        float4 out{};
        if (warp < Tiles) {
            out = smem.partial[warp][0][lane];
#pragma unroll
            for (int i = 1; i < Warps; ++i) {
                auto val = smem.partial[warp][i][lane];
                out.x += val.x;
                out.y += val.y;
                out.z += val.z;
                out.w += val.w;
            }
        }
        if constexpr (Tiles > 1)
            __syncthreads();
        if (warp < Tiles)
            emitWarp(out, warp);
    } else {
        static_assert(SplitK == 2 && Warps == 4 && Tiles == 1);
        // Exact 8-warp reduction order for SplitK==2, Warps==4:
        // sp==0 writes (((w0+w1)+w2)+w3) to slot 0; sp==1 writes w4..w7 to slots 1..4.
        const int tileId = blockIdx.y * gridDim.x + blockIdx.x;
        float4 *baseSlot = scratch + size_t(tileId) * (1 + Warps) * Tiles * 32;
        if (sp == 0) {
            if (warp < Tiles) {
                float4 out = smem.partial[warp][0][lane];
#pragma unroll
                for (int i = 1; i < Warps; ++i) {
                    auto val = smem.partial[warp][i][lane];
                    out.x += val.x;
                    out.y += val.y;
                    out.z += val.z;
                    out.w += val.w;
                }
                baseSlot[warp * 32 + lane] = out;
            }
        } else {
#pragma unroll
            for (int b = 0; b < Tiles; ++b)
                baseSlot[((1 + warp) * Tiles + b) * 32 + lane] = sum[b];
        }
        __threadfence();
        __syncthreads();
        __shared__ int isLast;
        if (threadIdx.x == 0) {
            int prev = atomicAdd(&done[tileId], 1);
            isLast = (prev == SplitK - 1);
            if (isLast)
                done[tileId] = 0;
        }
        __syncthreads();
        if (isLast && warp < Tiles) {
            float4 out = __ldcg(baseSlot + warp * 32 + lane);
#pragma unroll
            for (int i = 0; i < Warps; ++i) {
                float4 val = __ldcg(baseSlot + ((1 + i) * Tiles + warp) * 32 + lane);
                out.x += val.x;
                out.y += val.y;
                out.z += val.z;
                out.w += val.w;
            }
            emitWarp(out, warp);
        }
    }
}

// One CTA reuses the FP16 activation fragments across two output tiles.
// E4M3 is decoded without rounding the FP32 block scales to half precision.
template <int Tiles, bool Product, int Warps = 4>
__global__ __launch_bounds__(Warps * 32) void smallFp8Pair(const B *__restrict__ x,
                                                           const uint8_t *__restrict__ w,
                                                           const float *__restrict__ scales, B *y, B *mirror,
                                                           int m, int stride, int k, NormStage stage) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = lane >> 2, col = lane & 3;
    // Adjacent CTAs share a weight tile in L2 on wide projections.
    const int t = (Product ? blockIdx.x : blockIdx.y) * (Tiles * 8);
    const int base = Product ? blockIdx.y * 16 : blockIdx.x * 32;
    constexpr int delta = Product ? F / 2 : 16;
    float4 sums[2][Tiles] = {};
    int src[Tiles];
#pragma unroll
    for (int i = 0; i < Tiles; ++i)
        src[i] = min(t + 8 * i + row, m - 1) * k + col * 16;
#pragma unroll 1
    for (int g = warp; g < k / 128; g += Warps) {
        float4 partial[2][Tiles] = {};
#pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk) {
            const int off = g * 128 + chunk * 64;
            uint4 data[Tiles][2];
#pragma unroll
            for (int i = 0; i < Tiles; ++i) {
                auto *p = reinterpret_cast<const uint4 *>(x + src[i] + off);
                data[i][0] = p[0];
                data[i][1] = p[1];
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                auto *p = w + offset<128>(base + j * delta + row, k, off + col * 16);
                uint4 a = loadStreaming(p);
                uint4 b = loadStreaming(p + 8 * 128);
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    unsigned u = reinterpret_cast<unsigned *>(&a)[h / 2];
                    unsigned v = reinterpret_cast<unsigned *>(&b)[h / 2];
                    unsigned z = h % 2 ? 0x3424u : 0x1404u;
                    unsigned aa = __byte_perm(u, 0, z);
                    unsigned bb = __byte_perm(v, 0, z);
                    aa = fp8Lop3Ea(aa, 0x80008000u, (aa >> 1) & 0x3f803f80u);
                    bb = fp8Lop3Ea(bb, 0x80008000u, (bb >> 1) & 0x3f803f80u);
#pragma unroll
                    for (int i = 0; i < Tiles; ++i)
                        mma(partial[j][i], aa, bb, reinterpret_cast<unsigned *>(data[i])[h]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float s = scales[(base + j * delta) / 128 * (k / 128) + g] * 256.f;
#pragma unroll
            for (int i = 0; i < Tiles; ++i) {
                sums[j][i].x += partial[j][i].x * s;
                sums[j][i].y += partial[j][i].y * s;
                sums[j][i].z += partial[j][i].z * s;
                sums[j][i].w += partial[j][i].w * s;
            }
        }
    }
    if constexpr (Tiles <= Warps) {
        finishPair<Product, true, Warps>(sums[0], sums[1], 1.f, y, mirror, m, stride, t, base, stage);
    } else {
        using Head = float4[Warps];
        using Tail = float4[Tiles - Warps];
        finishPair<Product, true, Warps>(*reinterpret_cast<Head *>(sums[0]), *reinterpret_cast<Head *>(sums[1]),
                                         1.f, y, mirror, m, stride, t, base, stage);
        __syncthreads();
        finishPair<Product, true, Warps>(*reinterpret_cast<Tail *>(sums[0] + Warps),
                                         *reinterpret_cast<Tail *>(sums[1] + Warps), 1.f, y, mirror, m, stride,
                                         t + Warps * 8, base);
    }
}

// Keep the packed BF16 vocabulary and draft weights. Reuse each converted
// activation across two adjacent fragments or a matched gate and up pair.
template <int Tiles, bool Product, int Warps = 4>
__global__ __launch_bounds__(Warps * 32) void smallBfPair(const B *__restrict__ x, const B *__restrict__ w,
                                                          B *y, B *mirror, int m, int stride, int k) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = lane >> 2, col = lane & 3;
    const int t = blockIdx.x * (Tiles * 8), base = blockIdx.y * (Product ? 16 : 32);
    constexpr int delta = Product ? F / 2 : 16;
    float4 sums[2][Tiles] = {};
    int src[Tiles];
#pragma unroll
    for (int i = 0; i < Tiles; ++i)
        src[i] = min(t + 8 * i + row, m - 1) * k + col * 2;
#pragma unroll 1
    for (int g = warp; g < k / 128; g += Warps) {
#pragma unroll
        for (int h = 0; h < 16; ++h) {
            const int off = g * 128 + h * 8;
            unsigned v[Tiles];
#pragma unroll
            for (int i = 0; i < Tiles; ++i)
                v[i] = halves(*reinterpret_cast<const unsigned *>(x + src[i] + off));
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                auto *p = w + offset<8>(base + j * delta + row, k, off + col * 2);
                auto a = halves(*reinterpret_cast<const unsigned *>(p));
                auto b = halves(*reinterpret_cast<const unsigned *>(p + 64));
#pragma unroll
                for (int i = 0; i < Tiles; ++i)
                    mma(sums[j][i], a, b, v[i]);
            }
        }
    }
    finishPair<Product, false, Warps>(sums[0], sums[1], 1.f, y, mirror, m, stride, t, base);
}

template <bool FP8, int Tiles, bool Product = false, int Warps = 4>
__global__ __launch_bounds__(Warps * 32) void small(const B *x, const void *weight, const float *scales, B *y,
                                                    int m, int n, int k, B *mirror = nullptr) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int row = lane / 4, col = lane % 4, base = blockIdx.x * (Product ? 8 : 16);
    int r = base + row, t = blockIdx.y * (8 * Tiles);
    float4 sum[Tiles] = {};
#pragma unroll 2
    for (int g = warp; g < k / 128; g += Warps) {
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
                        mma(block[b], fp8Pair(__byte_perm(a, 0, 0x4140)),
                            fp8Pair(__byte_perm(c, 0, 0x4140)), halves(values.x));
                        mma(block[b], fp8Pair(__byte_perm(a, 0, 0x4342)),
                            fp8Pair(__byte_perm(c, 0, 0x4342)), halves(values.y));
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
    finishSmall<Tiles, Warps, Product>(sum, y, m, n, r, t, mirror);
}

// Pipeline one 16-byte weight load ahead. Packed input uses [K/32, m, 32] FP16.
template <int Tiles, int Warps, bool PackedX = false>
__global__ __launch_bounds__(Warps * 32) void smallQ8(const B *__restrict__ x, const Q8Tile *__restrict__ tiles,
                                                      B *__restrict__ y, int m, int n, int k) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = lane >> 2, col = lane & 3;
    const int r = blockIdx.x * 16 + row, r2 = r + 8;
    const int t = blockIdx.y * (8 * Tiles);
    const int groups = k >> 5;
    const bool isB = (col & 1) != 0;
    const int halfIdx = col >> 1;
    const int myRow = isB ? r2 : r;
    const Q8Tile *myTiles = tiles + (myRow >> 4) * groups;
    const int myInTile = myRow & 15;

    float4 sum[Tiles] = {};
    int g = warp;
    if (g < groups) {
        uint4 curW = loadStreaming(reinterpret_cast<const uint4 *>(myTiles[g].q[myInTile]) + halfIdx);
        uint16_t curS = __ldg(myTiles[g].d + myInTile);
#pragma unroll 1
        for (; g < groups; g += Warps) {
            uint4 nxtW{};
            uint16_t nxtS = 0;
            const int ng = g + Warps;
            if (ng < groups) {
                nxtW = loadStreaming(reinterpret_cast<const uint4 *>(myTiles[ng].q[myInTile]) + halfIdx);
                nxtS = __ldg(myTiles[ng].d + myInTile);
            }
            uint2 mine = isB ? make_uint2(curW.z, curW.w) : make_uint2(curW.x, curW.y);
            uint2 send = isB ? make_uint2(curW.x, curW.y) : make_uint2(curW.z, curW.w);
            uint2 peer = {__shfl_xor_sync(0xffffffffu, send.x, 1), __shfl_xor_sync(0xffffffffu, send.y, 1)};
            uint32_t sPeer = __shfl_xor_sync(0xffffffffu, uint32_t(curS), 1);
            uint2 a = isB ? peer : mine;
            uint2 b = isB ? mine : peer;
            __half2 sc0 = __half2half2(__ushort_as_half(isB ? uint16_t(sPeer) : curS));
            __half2 sc1 = __half2half2(__ushort_as_half(isB ? curS : uint16_t(sPeer)));
            uint4 u, v;
            decode8<true>(a.x, a.y, sc0, u);
            decode8<true>(b.x, b.y, sc1, v);
#pragma unroll
            for (int i = 0; i < Tiles; ++i) {
                uint4 val;
                if constexpr (PackedX) {
                    const uint4 *xp = reinterpret_cast<const uint4 *>(x) +
                                      (size_t(g) * m + min(t + 8 * i + row, m - 1)) * 4 + col;
                    val = __ldg(xp);
                } else {
                    auto *src = x + size_t(min(t + 8 * i + row, m - 1)) * k + g * 32 + col * 8;
                    val = bf16x8ToHalf(__ldg(reinterpret_cast<const uint4 *>(src)));
                }
#pragma unroll
                for (int z = 0; z < 4; ++z)
                    mma(sum[i], reinterpret_cast<unsigned *>(&u)[z], reinterpret_cast<unsigned *>(&v)[z],
                        reinterpret_cast<unsigned *>(&val)[z]);
            }
            curW = nxtW;
            curS = nxtS;
        }
    }
    finishSmall<Tiles, Warps>(sum, y, m, n, r, t);
}

// Software-pipelined (1-ahead) uint2 streaming Q8 kernel for large vocab head (N >= 32768).
template <int Tiles, int Warps = 8>
__global__ __launch_bounds__(Warps * 32) void smallQ8Head(const B *__restrict__ x,
                                                          const Q8Tile *__restrict__ tiles, B *__restrict__ y,
                                                          int m, int n, int k) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = lane >> 2, col = lane & 3, base = blockIdx.x * 16;
    const int r = base + row, t = blockIdx.y * (8 * Tiles), groups = k >> 5;
    const Q8Tile *tBase = tiles + blockIdx.x * groups;
    float4 sum[Tiles] = {};
    int g = warp;
    if (g < groups) {
        uint2 ca = __ldcs(reinterpret_cast<const uint2 *>(tBase[g].q[row]) + col);
        uint2 cb = __ldcs(reinterpret_cast<const uint2 *>(tBase[g].q[row + 8]) + col);
        uint16_t cs0 = __ldg(tBase[g].d + row), cs1 = __ldg(tBase[g].d + row + 8);
#pragma unroll 1
        for (; g < groups; g += Warps) {
            uint2 na{}, nb{};
            uint16_t ns0 = 0, ns1 = 0;
            const int ng = g + Warps;
            if (ng < groups) {
                na = __ldcs(reinterpret_cast<const uint2 *>(tBase[ng].q[row]) + col);
                nb = __ldcs(reinterpret_cast<const uint2 *>(tBase[ng].q[row + 8]) + col);
                ns0 = __ldg(tBase[ng].d + row);
                ns1 = __ldg(tBase[ng].d + row + 8);
            }
            uint4 u, v;
            decode8<true>(ca.x, ca.y, __half2half2(__ushort_as_half(cs0)), u);
            decode8<true>(cb.x, cb.y, __half2half2(__ushort_as_half(cs1)), v);
#pragma unroll
            for (int i = 0; i < Tiles; ++i) {
                auto *src = x + size_t(min(t + 8 * i + row, m - 1)) * k + g * 32 + col * 8;
                auto val = bf16x8ToHalf(__ldg(reinterpret_cast<const uint4 *>(src)));
#pragma unroll
                for (int z = 0; z < 4; ++z)
                    mma(sum[i], reinterpret_cast<unsigned *>(&u)[z], reinterpret_cast<unsigned *>(&v)[z],
                        reinterpret_cast<unsigned *>(&val)[z]);
            }
            ca = na;
            cb = nb;
            cs0 = ns0;
            cs1 = ns1;
        }
    }
    finishSmall<Tiles, Warps>(sum, y, m, n, r, t);
}

// Two-pass contiguous Q8 GateUp: streams 16 contiguous gate rows (full Q8Tile)
// followed by 16 contiguous up rows, avoiding interleaved gate/up loads,
// optionally consuming [K/32, m, 32] FP16 activations and emitting [F/32, m, 32]
// FP16 packed outputs for Down.
template <int Tiles, int Warps = 8, bool PackedX = false, bool OutPackHalf = false>
__global__ __launch_bounds__(Warps * 32) void gateUpQ8(const B *__restrict__ x,
                                                            const Q8Tile *__restrict__ tiles, B *__restrict__ y,
                                                            int m, int n, int k, B *__restrict__ mirror,
                                                            int outOffset = 0) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = lane >> 2, col = lane & 3;
    const int base = blockIdx.x * 16;
    const int r = base + row;
    const int t = blockIdx.y * (8 * Tiles);
    const int groups = k >> 5;

    auto runPass = [&](const Q8Tile *baseTiles, float4 sum[Tiles]) {
#pragma unroll 4
        for (int g = warp; g < groups; g += Warps) {
            const Q8Tile *tg = baseTiles + g;
            auto a = __ldcs(reinterpret_cast<const uint2 *>(tg->q[row]) + col);
            auto b = __ldcs(reinterpret_cast<const uint2 *>(tg->q[row + 8]) + col);
            uint4 u, v;
            decode8<true>(a.x, a.y, q8Scale(tg, row), u);
            decode8<true>(b.x, b.y, q8Scale(tg, row + 8), v);
#pragma unroll
            for (int i = 0; i < Tiles; ++i) {
                uint4 val;
                if constexpr (PackedX) {
                    const uint4 *xp = reinterpret_cast<const uint4 *>(x) +
                                      (size_t(g) * m + min(t + 8 * i + row, m - 1)) * 4 + col;
                    val = __ldg(xp);
                } else {
                    auto *src = x + size_t(min(t + 8 * i + row, m - 1)) * k + g * 32 + col * 8;
                    val = bf16x8ToHalf(__ldg(reinterpret_cast<const uint4 *>(src)));
                }
#pragma unroll
                for (int z = 0; z < 4; ++z)
                    mma(sum[i], reinterpret_cast<unsigned *>(&u)[z], reinterpret_cast<unsigned *>(&v)[z],
                        reinterpret_cast<unsigned *>(&val)[z]);
            }
        }
    };

    float4 sumG[Tiles] = {}, sumU[Tiles] = {};
    runPass(tiles + (base >> 4) * groups, sumG);
    runPass(tiles + ((base + F / 2) >> 4) * groups, sumU);

    __shared__ float4 pG[Tiles][Warps][32], pU[Tiles][Warps][32];
#pragma unroll
    for (int b = 0; b < Tiles; ++b) {
        pG[b][warp][lane] = sumG[b];
        pU[b][warp][lane] = sumU[b];
    }
    __syncthreads();
    if (warp < Tiles) {
        float4 og = pG[warp][0][lane], ou = pU[warp][0][lane];
#pragma unroll
        for (int i = 1; i < Warps; ++i) {
            auto vg = pG[warp][i][lane], vu = pU[warp][i][lane];
            og.x += vg.x;
            og.y += vg.y;
            og.z += vg.z;
            og.w += vg.w;
            ou.x += vu.x;
            ou.y += vu.y;
            ou.z += vu.z;
            ou.w += vu.w;
        }
        int tok = t + 8 * warp + 2 * col;
        auto emit = [&](int tt, float ga, float ua, float gb, float ub) {
            if (tt >= m)
                return;
            float g0 = float(B(ga)), u0 = float(B(ua));
            float g1 = float(B(gb)), u1 = float(B(ub));
            B v0 = B((g0 / (1.f + expf(-g0))) * u0);
            B v1 = B((g1 / (1.f + expf(-g1))) * u1);
            if constexpr (OutPackHalf) {
                int colGlob = outOffset + base;
                size_t idx0 = (size_t(colGlob >> 5) * m + tt) * 32 + (colGlob & 16) + row;
                __half h0 = __float2half_rn(float(v0)), h1 = __float2half_rn(float(v1));
                reinterpret_cast<__half *>(y)[idx0] = h0;
                reinterpret_cast<__half *>(y)[idx0 + 8] = h1;
                reinterpret_cast<__half *>(mirror)[idx0] = h0;
                reinterpret_cast<__half *>(mirror)[idx0 + 8] = h1;
            } else {
                y[tt * n + outOffset + r] = v0;
                y[tt * n + outOffset + r + 8] = v1;
                mirror[tt * n + outOffset + r] = v0;
                mirror[tt * n + outOffset + r + 8] = v1;
            }
        };
        emit(tok, og.x, ou.x, og.z, ou.z);
        emit(tok + 1, og.y, ou.y, og.w, ou.w);
    }
}

template <bool FP8, bool Q8, bool Product = false>
void launchSmall(Device &d, const B *x, const void *w, const float *scales, B *y, int m, int n, int k,
                 int stride, B *mirror = nullptr, bool packedX = false, int outOffset = 0,
                 bool outPackHalf = false) {
    if constexpr (Q8) {
        auto *tiles = static_cast<const Q8Tile *>(w);
        if constexpr (Product) {
            if (m <= 8) {
                if (packedX)
                    gateUpQ8<1, 8, true, true>
                        <<<n / 32, 256, 0, d.stream>>>(x, tiles, y, m, stride, k, mirror, outOffset);
                else if (outPackHalf)
                    gateUpQ8<1, 8, false, true>
                        <<<n / 32, 256, 0, d.stream>>>(x, tiles, y, m, stride, k, mirror, outOffset);
                else
                    gateUpQ8<1, 8, false, false>
                        <<<n / 32, 256, 0, d.stream>>>(x, tiles, y, m, stride, k, mirror, outOffset);
            } else {
                gateUpQ8<2, 8, false, false><<<dim3(n / 32, (m + 15) / 16), 256, 0, d.stream>>>(
                    x, tiles, y, m, stride, k, mirror, outOffset);
            }
            return;
        }
        if (m <= 8) {
            if (n <= 1024 && !packedX)
                smallQ8<1, 16, false><<<n / 16, 512, 0, d.stream>>>(x, tiles, y, m, stride, k);
            else if (n >= 32768 && !packedX)
                smallQ8Head<1, 8><<<n / 16, 256, 0, d.stream>>>(x, tiles, y, m, stride, k);
            else if (packedX)
                smallQ8<1, 8, true><<<n / 16, 256, 0, d.stream>>>(x, tiles, y, m, stride, k);
            else
                smallQ8<1, 8, false><<<n / 16, 256, 0, d.stream>>>(x, tiles, y, m, stride, k);
        } else {
            if (n >= 32768)
                smallQ8Head<2, 8><<<dim3(n / 16, (m + 15) / 16), 256, 0, d.stream>>>(x, tiles, y, m, stride, k);
            else
                smallQ8<2, 8, false>
                    <<<dim3(n / 16, (m + 15) / 16), 256, 0, d.stream>>>(x, tiles, y, m, stride, k);
        }
        return;
    }
    B *yOut = y + outOffset;
    B *mOut = mirror ? mirror + outOffset : nullptr;
    if constexpr (!FP8 && !Q8) {
        if (m > 16 && n % 32 == 0 && k >= H && blockFp8(d)) {
            auto run = [&](auto count) {
                constexpr int Tiles = decltype(count)::value;
                dim3 grid((m + 8 * Tiles - 1) / (8 * Tiles), n / 32);
                smallBfPair<Tiles, Product>
                    <<<grid, 128, 0, d.stream>>>(x, static_cast<const B *>(w), yOut, mOut, m, stride, k);
            };
            if ((m + 23) / 24 * 3 < (m + 31) / 32 * 4)
                run(std::integral_constant<int, 3>{});
            else
                run(std::integral_constant<int, 4>{});
            return;
        }
    }
    if (m <= 8) {
        if (!FP8 && !Product && d.gg.target == GGLayout::Q8Tiles && n <= 1024 && k >= 1024)
            small<FP8, 1, Product, 8>
                <<<n / 16, 256, 0, d.stream>>>(x, w, scales, yOut, m, stride, k, mOut);
        else
            small<FP8, 1, Product, 4><<<n / 16, 128, 0, d.stream>>>(x, w, scales, yOut, m, stride, k, mOut);
    } else if (m > 24)
        small<FP8, 4, Product, 4>
            <<<dim3(n / 16, (m + 31) / 32), 128, 0, d.stream>>>(x, w, scales, yOut, m, stride, k, mOut);
    else if (m > 16)
        small<FP8, 3, Product, 4><<<n / 16, 128, 0, d.stream>>>(x, w, scales, yOut, m, stride, k, mOut);
    else
        small<FP8, 2, Product, 4>
            <<<dim3(n / 16, (m + 15) / 16), 128, 0, d.stream>>>(x, w, scales, yOut, m, stride, k, mOut);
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
    *reinterpret_cast<uint4 *>(dst + i) = bf16x8ToHalf(v);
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
void linear(Device &d, B *x, const void *w, const float *scales, B *y, int m, int n, int k) {
    auto &p = *d.plans;
    if (m <= turingRowLimit(d) || (!FP8 && (n == Vocab || n == 2 * F || tiledGraphs(d)))) {
        launchSmall<FP8, false>(d, x, w, scales, y, m, n, k, n);
        return;
    }
    toHalf<<<(m * k + 511) / 512, 256, 0, d.stream>>>(x, p.input, m * k);
    gemm<FP8>(d, w, scales, m, n, k);
    toBf<<<(m * n + 255) / 256, 256, 0, d.stream>>>(p.output, y, m * n);
}
} // namespace
// Use one group for 1-48 rows. Beyond that, balance the 24/32-row tiles
// to avoid paying for a full extra group just past a multiple of 32.
template <class Launch> void dispatchRows(int m, Launch launch) {
    if (m <= 8)
        launch(std::integral_constant<int, 1>{});
    else if (m <= 16)
        launch(std::integral_constant<int, 2>{});
    else if (m > 32 && m <= 40)
        launch(std::integral_constant<int, 5>{});
    else if (m > 40 && m <= 48)
        launch(std::integral_constant<int, 6>{});
    else if ((m + 23) / 24 * 3 < (m + 31) / 32 * 4)
        launch(std::integral_constant<int, 3>{});
    else
        launch(std::integral_constant<int, 4>{});
}

template <int K, bool Product, bool Dual>
void launchFp8Project(Device &r, const B *x, const uint8_t *w, const float *scale, B *y, B *mirror, int m,
                      int n, int stride, NormStage stage) {
    // Both ranks consume FP16 fragments after BF16 rounding. Keep the
    // final partial tile on the small kernel when that avoids padding.
    const int tail = m <= Fp8Rows ? m : (m % 128 <= 32 ? m % 128 : 0);
    const int full = m - tail;
    if (full) {
        auto run = [&](auto tag) {
            constexpr bool pad = decltype(tag)::value;
            const int blocks = ((full + 127) / 128) * (n / 128);
            auto *a = reinterpret_cast<const __half *>(x);
            if constexpr (Product)
                fp8GateUp128<4, pad><<<blocks, 256, 32768, r.stream>>>(
                    a, w, scale, reinterpret_cast<__half *>(y), reinterpret_cast<__half *>(mirror), full, 0);
            else
                fp8GemmBf16_128<K == F ? 2 : 4, K, Dual, pad>
                    <<<blocks, 256, 32768, r.stream>>>(a, w, scale, y, mirror, full, n, stride, 0);
        };
        if (full % 128)
            run(std::true_type{});
        else
            run(std::false_type{});
    }
    if (tail) {
        dispatchRows(tail, [&](auto count) {
            constexpr int Tiles = decltype(count)::value;
            const int groups = (tail + 8 * Tiles - 1) / (8 * Tiles);
            dim3 grid(Product ? groups : n / 32, Product ? n / 32 : groups);
            smallFp8Pair<Tiles, Product><<<grid, 128, 0, r.stream>>>(x + full * K, w, scale, y + full * stride,
                                                                     mirror ? mirror + full * stride : nullptr,
                                                                     tail, stride, K, stage);
        });
    }
}

static void launchNvProject(Device &d, const B *x, const void *weights, B *out, int m, int n, int k, int stride,
                            B *mirror, bool product, bool halfInput, NormStage stage) {
    float factor = d.nvScales.at(weights);
    const int tail = m <= NvRows || n % 128 || n >= Vocab / 2 ? m : (m % 128 <= 64 ? m % 128 : 0);
    if (tail) {
        const int full = m - tail;
        const auto *input = x + full * k;
        auto *dst = out + full * stride;
        auto *other = mirror ? mirror + full * stride : nullptr;
        auto *tiles = static_cast<const NvTile *>(weights);
        auto run = [&](auto count, auto halfIn) {
            constexpr int Tiles = decltype(count)::value;
            constexpr bool HalfIn = decltype(halfIn)::value;
            constexpr int Rows = 8 * Tiles;
            dim3 grid(n / 16, (tail + Rows - 1) / Rows);
            if (product) {
                if constexpr (Tiles >= 3) {
                    if (k == H && n % 64 == 0) {
                        smallNvGate32<Tiles, HalfIn><<<dim3(n / 64, grid.y), 256, 0, d.stream>>>(
                            input, tiles, factor, dst, tail, n, stride, other);
                        return;
                    }
                }
                // Gate and up each occupy a whole number of 16-channel tiles.
                if constexpr (Tiles >= 2)
                    grid.x = n / 32;
                smallNv<true, 8, Tiles, HalfIn>
                    <<<grid, 256, 0, d.stream>>>(input, tiles, factor, dst, tail, n, k, stride, other);
                return;
            }
            if constexpr (Tiles >= 3) {
                if (n % 32 == 0) {
                    grid.x = n / 32;
                    smallNv<false, 8, Tiles, HalfIn, 1, false, true><<<grid, 256, 0, d.stream>>>(
                        input, tiles, factor, dst, tail, n, k, stride, other, nullptr, nullptr, stage);
                    return;
                }
            }
            // Reuse the attention workspace. Each rank's counters are past its
            // entire partial area, which is also used for top-k between rounds.
            if constexpr (Tiles == 1) {
                if (n == H / 2 && k >= F && d.t.partial && d.plans && d.plans->maxPartialRows >= n / 16) {
                    auto *scratch = reinterpret_cast<float4 *>(d.t.partial);
                    auto *done = reinterpret_cast<int *>(d.t.partial + d.plans->partialFloats);
                    grid.z = 2;
                    smallNv<false, 4, 1, HalfIn, 2><<<grid, 128, 0, d.stream>>>(
                        input, tiles, factor, dst, tail, n, k, stride, other, scratch, done, stage);
                    return;
                }
            }
            if constexpr (Tiles == 2) {
                if (k < F) {
                    smallNv<false, 8, Tiles, HalfIn, 1, true><<<grid, 256, 0, d.stream>>>(
                        input, tiles, factor, dst, tail, n, k, stride, other, nullptr, nullptr, stage);
                    return;
                }
            }
            smallNv<false, 8, Tiles, HalfIn><<<grid, 256, 0, d.stream>>>(
                input, tiles, factor, dst, tail, n, k, stride, other, nullptr, nullptr, stage);
        };
        auto rows = [&](auto count) {
            if (halfInput)
                run(count, std::true_type{});
            else
                run(count, std::false_type{});
        };
        dispatchRows(tail, rows);
        if (!full)
            return;
        m = full;
    }
    int blocks = ((m + 127) / 128) * (n / 128);
    auto *a = reinterpret_cast<const __half *>(x);
    auto *w = static_cast<const uint8_t *>(weights);
    const bool tailM = (m & 127) != 0;
    auto prefill = [&](auto bf, auto tail) {
        constexpr bool BfInput = decltype(bf)::value;
        constexpr bool TailM = decltype(tail)::value;
        if (product)
            fp8GateUp128<4, TailM, false, true, BfInput>
                <<<blocks, 256, 32768, d.stream>>>(a, w, nullptr, reinterpret_cast<__half *>(out),
                                                   reinterpret_cast<__half *>(mirror), m, 0, factor, n / 2);
        else
            fp8GemmBf16_128<4, 0, false, TailM, false, BfInput, true>
                <<<blocks, 256, 32768, d.stream>>>(a, w, nullptr, out, mirror, m, n, stride, 0, factor, k);
    };
    if (halfInput) {
        if (tailM)
            prefill(std::false_type{}, std::true_type{});
        else
            prefill(std::false_type{}, std::false_type{});
    } else {
        if (tailM)
            prefill(std::true_type{}, std::true_type{});
        else
            prefill(std::true_type{}, std::false_type{});
    }
}

void nvProject(Device &d, const B *x, const void *weights, B *out, int m, int n, int k, int stride, B *mirror,
               bool product, bool halfInput) {
    launchNvProject(d, x, weights, out, m, n, k, stride, mirror, product, halfInput, {});
}
#include "w8a8.cuh"
#include "mmq8.cuh"

namespace {
template <bool Gate = false, bool Dual = false>
__global__ void groupActivations(const B *x, GGIntTile *out, int m, int k, GGIntTile *other = nullptr) {
    constexpr int rows = 16;
    const int r = threadIdx.x / 4, j = threadIdx.x % 4;
    int row = min(int(blockIdx.y) * rows + r, m - 1);
    const int width = Dual ? k / 2 : k;
    auto in = reinterpret_cast<const uint4 *>(x + row * width * (Gate ? 2 : 1)) + blockIdx.x * 4 + j;
    uint4 inputs = __ldg(in);
    if constexpr (Gate) {
        uint4 up = __ldg(in + width / 8);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            auto p = bf162ToFloat2Fast(reinterpret_cast<const unsigned *>(&inputs)[i]);
            auto u = bf162ToFloat2Fast(reinterpret_cast<const unsigned *>(&up)[i]);
            reinterpret_cast<__nv_bfloat162 *>(&inputs)[i] =
                __floats2bfloat162_rn(p.x / (1.f + expf(-p.x)) * u.x, p.y / (1.f + expf(-p.y)) * u.y);
        }
    }
    int tile = blockIdx.y * (k / 32) + blockIdx.x;
    storeGroup<Dual, B, GGIntTile>(inputs, out + tile, Dual ? other + tile : nullptr, r);
}
template <int K, bool Dual, class Tile>
void intTiles(Device &d, GGIntTile *a, Tile *w, B *y, B *mirror, int m, int n, int stride, const float *offsets,
              float factor) {
    int grid = ((m + 127) / 128) * (n / 128);
    mmq8_128t<K, false, Dual, Tile>
        <<<grid, 128, 32768, d.stream>>>(a, w, y, mirror, m, n, stride, offsets, factor);
}
template <int Step> __global__ void inputSums(const GGIntTile *a, float *y, int m, int k) {
    const int group = blockIdx.x * 2 + (threadIdx.x / 128);
    int row = blockIdx.y * 16 + (threadIdx.x % 128) / 8;
    const int idx = threadIdx.x % 8;
    const auto &tile = a[blockIdx.y * (k / 32) + group];
    const int r = row % 16;
    const int *src = reinterpret_cast<const int *>(tile.q[r]);
    int sum = __dp4a(src[idx], 0x01010101, 0);
#pragma unroll
    for (int delta = Step / 8; delta; delta >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, delta, Step / 4);
    if (row < m && idx % (Step / 4) == 0)
        y[row * (k / Step) + group * (32 / Step) + idx / (Step / 4)] = float(sum) * tile.d[r];
}

// For weights w = d*q + offset, add sum_g offset[g] * sum_{i in g} x[i].
// The inner dimension is K/16 or K/32. Preserve the full FP32 group sums.
__global__ __launch_bounds__(256, 2) void affineBias(const float *__restrict__ a, const float *__restrict__ b,
                                                     float *__restrict__ out, int m, int n, int rank) {
    const int t = threadIdx.x, row = blockIdx.y * 128, col = blockIdx.x * 128;
    int r = t / 16, c = t % 16;
    __shared__ float as[16][132], bs[16][132];
    float z[8][8] = {};
    int r0 = t / 4, j = (t % 4) * 4;
    int r1 = r0 + 64;
    const float *x0 = a + min(row + r0, m - 1) * rank + j;
    const float *x1 = a + min(row + r1, m - 1) * rank + j;
    const float *y0 = b + (col + r0) * rank + j;
    const float *y1 = b + (col + r1) * rank + j;
#pragma unroll 1
    for (int p = 0; p < rank; p += 16) {
        float4 ax = *reinterpret_cast<const float4 *>(x0 + p);
        float4 ay = *reinterpret_cast<const float4 *>(x1 + p);
        float4 bx = *reinterpret_cast<const float4 *>(y0 + p);
        float4 by = *reinterpret_cast<const float4 *>(y1 + p);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; i++) {
            as[j + i][r0] = reinterpret_cast<float *>(&ax)[i];
            as[j + i][r1] = reinterpret_cast<float *>(&ay)[i];
            bs[j + i][r0] = reinterpret_cast<float *>(&bx)[i];
            bs[j + i][r1] = reinterpret_cast<float *>(&by)[i];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 16; i++) {
            float a0[8], b0[8];
#pragma unroll
            for (int k = 0; k < 8; k++) {
                a0[k] = as[i][r * 4 + k % 4 + (k / 4) * 64];
                b0[k] = bs[i][c * 4 + k % 4 + (k / 4) * 64];
            }
#pragma unroll
            for (int v = 0; v < 8; v++)
#pragma unroll
                for (int u = 0; u < 8; u++)
                    z[v][u] += a0[v] * b0[u];
        }
    }
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        int m0 = row + r * 4 + v % 4 + (v / 4) * 64;
        if (m0 < m) {
            auto *dst = reinterpret_cast<float4 *>(out + m0 * n + col + c * 4);
            dst[0] = make_float4(z[v][0], z[v][1], z[v][2], z[v][3]);
            dst[16] = make_float4(z[v][4], z[v][5], z[v][6], z[v][7]);
        }
    }
}

// Reuse activations for contiguous projections. Weight panels grow from the
// front. Keep the activation tiles at the same address for all weight types.
// For affine blocks the two FP32 matrices and the correction also live in
// this arena. A prepacked FFN input already lives in the intermediate buffer.
template <class Tile>
void groupedPanel(Device &d, gguf::Type type, const uint8_t *w, size_t pitch, const B *x, B *y, int m, int n,
                  int k, int stride, B *mirror, bool *grouped, GGIntTile *packed = nullptr) {
    auto weights = reinterpret_cast<Tile *>(d.plans->weight);
    constexpr size_t capacity = GgPanelElements * sizeof(__half);
    static_assert(H % 512 == 0 && Q % 512 == 0 && F % 512 == 0);
    const int step = ggOffsetStep(type);
    const int rank = step ? k / step : 0;
    // Packed Down inputs already live in mid. Otherwise the FFN input and
    // weights must share the same workspace, so slice the input into 2K rows.
    const int chunk = packed && !step ? m : (k == F && !packed ? 2048 : 4096);
    const float factor = type == gguf::Q6_K ? 1.f : .125f;
    for (int row = 0; row < m; row += chunk) {
        const int len = std::min(m - row, chunk), rows = (len + 15) / 16;
        const size_t actBytes = packed ? 0 : size_t(rows) * (k / 32) * sizeof(GGIntTile);
        const size_t reserved = actBytes + size_t(len) * rank * sizeof(float);
        const size_t perCol = size_t(k / 32) * sizeof(Tile) / 16 + (step ? (rank + len) * sizeof(float) : 0);
        require(reserved + 128 * perCol <= capacity, "GGUF panel too small");
        const size_t available = capacity - reserved;
        const int cols = packed && !step ? H / 2 : std::min(n, int(available / perCol) / 128 * 128);
        auto *base = reinterpret_cast<uint8_t *>(weights);
        auto *sums = reinterpret_cast<float *>(base + available);
        auto *act =
            packed ? packed + row / 16 * (k / 32) : reinterpret_cast<GGIntTile *>(base + capacity - actBytes);
        if (!packed && (!grouped || !*grouped || m > chunk))
            groupActivations<><<<dim3(k / 32, rows), 64, 0, d.stream>>>(x + row * k, act, len, k);
        if (grouped)
            *grouped = m <= chunk;
        if (step == 16)
            inputSums<16><<<dim3(k / 64, rows), 256, 0, d.stream>>>(act, sums, len, k);
        else if (step == 32)
            inputSums<32><<<dim3(k / 64, rows), 256, 0, d.stream>>>(act, sums, len, k);
        for (int col = 0; col < n; col += cols) {
            const int cnt = std::min(cols, n - col);
            auto *bias = step ? reinterpret_cast<float *>(weights + size_t(cnt) * k / 512) : nullptr;
            auto *off = step ? bias + rank * cnt : nullptr;
            ggUnpackInt(type, w + col * pitch, weights, cnt * k, k, d.stream, bias);
            if (step)
                affineBias<<<dim3(cnt / 128, (len + 127) / 128), 256, 0, d.stream>>>(sums, bias, off, len, cnt,
                                                                                     rank);
            auto *y0 = y + row * stride + col;
            auto *y1 = mirror ? mirror + row * stride + col : nullptr;
            if (k == H)
                intTiles<H, false>(d, act, weights, y0, y1, len, cnt, stride, off, factor);
            else if (k == Q && mirror)
                intTiles<Q, true>(d, act, weights, y0, y1, len, cnt, stride, off, factor);
            else if (k == Q)
                intTiles<Q, false>(d, act, weights, y0, y1, len, cnt, stride, off, factor);
            else if (mirror)
                intTiles<F, true>(d, act, weights, y0, y1, len, cnt, stride, off, factor);
            else
                intTiles<F, false>(d, act, weights, y0, y1, len, cnt, stride, off, factor);
        }
    }
}
template <int K, bool Dual = false, bool Product = false>
void packedHalfGemm(Device &d, const B *x, B *y, int m, int n, int stride, B *mirror) {
    int grid = ((m + 127) / 128) * (n / 128);
    auto w = reinterpret_cast<const B *>(d.plans->weight);
    if (m % 128)
        bf16GemmBf16_128<4, K, Dual, true, true, Product>
            <<<grid, 256, 32768, d.stream>>>(x, w, y, mirror, m, n, stride, 0);
    else
        bf16GemmBf16_128<4, K, Dual, false, true, Product>
            <<<grid, 256, 32768, d.stream>>>(x, w, y, mirror, m, n, stride, 0);
}
} // namespace

// Each CTA reads corresponding gate and up columns from two slices.
// A8 outputs are already in the K32 layout expected by the Down panel.
bool ggProduct75(Device &d, Matrix w, int m, B *mirror, int offset, bool packed) {
    B *x = d.t.x, *dst = d.t.mid;
    if (m < GgPanelMin || d.gg.target != GGLayout::Native || (d.gg.a8 && m >= GgIntMin && !packed) ||
        !d.plans || !d.plans->ggPanel || w.k != H || (w.n != 2 * F && w.n != F))
        return false;
    auto first = d.gg.parts.find(w.w);
    if (first == d.gg.parts.end() || !first->second.mma || first->second.rows != w.n / 2 ||
        first->second.cols != H)
        return false;
    auto second = std::next(first);
    if (second == d.gg.parts.end() || !second->second.mma || second->second.rows != w.n / 2 ||
        second->second.cols != H)
        return false;
    constexpr int width = GgPanelElements / (2 * H);
    static_assert(width % 64 == 0 && (F / 2) % width == 0);
    if (packed) {
        int step = ggGroupSize(first->second.type);
        if (!step || step != ggGroupSize(second->second.type) || ggOffsetStep(first->second.type) ||
            ggOffsetStep(second->second.type))
            return false;
        // Fused K16 Gate/Up uses one implicit 1/8 factor on both halves.
        // Q6_K uses unscaled signed coefficients, so use independent panels.
        if (first->second.type == gguf::Q6_K || second->second.type == gguf::Q6_K)
            return false;
        auto run = [&](auto *weights) {
            using Tile = std::remove_pointer_t<decltype(weights)>;
            constexpr int slice = 4096;
            constexpr int capacity = GgPanelElements * sizeof(__half) / sizeof(GGIntTile);
            static_assert((2 * width / 16 * sizeof(Tile) + slice / 16 * sizeof(GGIntTile)) * (H / 32) <=
                          capacity * sizeof(GGIntTile));
            auto *act = reinterpret_cast<GGIntTile *>(weights) + capacity - (slice / 16) * (H / 32);
            for (int row = 0; row < m; row += slice) {
                int len = std::min(m - row, slice);
                groupActivations<>
                    <<<dim3(H / 32, (len + 15) / 16), 64, 0, d.stream>>>(x + row * H, act, len, H);
                for (int i = 0; i < w.n / 2; i += width) {
                    auto unpack = [&](auto it, Tile *p) {
                        auto t = it->second.type;
                        ggUnpackInt(t, static_cast<const uint8_t *>(it->first) + i * gguf::rowBytes(t, H), p,
                                    width * H, H, d.stream);
                    };
                    unpack(first, weights);
                    unpack(second, weights + width / 16 * (H / 32));
                    int idx = row / 16 * (F / 32) + (i + offset) / 32;
                    auto shift = [&](B *p) {
                        return reinterpret_cast<B *>(reinterpret_cast<GGIntTile *>(p) + idx);
                    };
                    int blocks = ((len + 127) / 128) * (2 * width / 128);
                    if (mirror)
                        mmq8_128t<H, true, true, Tile><<<blocks, 128, GgProductShared, d.stream>>>(
                            act, weights, shift(dst), shift(mirror), len, 2 * width, F);
                    else
                        mmq8_128t<H, true, false, Tile><<<blocks, 128, GgProductShared, d.stream>>>(
                            act, weights, shift(dst), nullptr, len, 2 * width, F);
                }
            }
        };
        if (step == 16)
            run(reinterpret_cast<GGShortTile *>(d.plans->weight));
        else
            run(reinterpret_cast<GGIntTile *>(d.plans->weight));
        return true;
    }
    dst += offset;
    if (mirror)
        mirror += offset;
    auto panel = d.plans->weight;
    for (int i = 0; i < w.n / 2; i += width) {
        auto unpack = [&](auto it, __half *p) {
            auto t = it->second.type;
            ggUnpackHalf(t, static_cast<const uint8_t *>(it->first) + i * gguf::rowBytes(t, H), p, width * H, H,
                         d.stream);
        };
        unpack(first, panel);
        unpack(second, panel + width * H);
        if (mirror)
            packedHalfGemm<H, true, true>(d, x, dst + i, m, 2 * width, F, mirror + i);
        else
            packedHalfGemm<H, false, true>(d, x, dst + i, m, 2 * width, F, nullptr);
    }
    return true;
}

bool ggCanDown75(const Device &d, Matrix w, int m) {
    if (!d.gg.a8 || d.gg.target != GGLayout::Native || m < GgIntMin || !d.plans || !d.plans->ggPanel)
        return false;
    auto p = d.gg.parts.find(w.w);
    return p != d.gg.parts.end() && p->second.mma && ggGroupSize(p->second.type) && p->second.rows == w.n &&
           w.k == F && (w.n == H || w.n == H / 2);
}

// A K32 quantized gate output fits in the usual BF16 intermediate. Both
// ranks consume the same tiles without re-quantizing the exchanged values.
void ggGate75(Device &d, int m, B *remote, int offset) {
    static_assert(size_t(GgIntMin + 15) * sizeof(GGIntTile) <= GgIntMin * 16 * 32 * sizeof(B));
    auto dst = reinterpret_cast<GGIntTile *>(d.t.mid) + offset / 32;
    if (remote)
        groupActivations<true, true><<<dim3(F / 64, (m + 15) / 16), 64, 0, d.stream>>>(
            d.t.gateup, dst, m, F, reinterpret_cast<GGIntTile *>(remote) + offset / 32);
    else
        groupActivations<true><<<dim3(F / 32, (m + 15) / 16), 64, 0, d.stream>>>(d.t.gateup, dst, m, F);
}
void ggDown75(Device &d, Matrix w, int m, B *y, B *mirror) {
    auto type = d.gg.parts.find(w.w)->second.type;
    auto a = reinterpret_cast<GGIntTile *>(d.t.mid);
    const size_t pitch = gguf::rowBytes(type, F);
    if (ggGroupSize(type) == 16)
        groupedPanel<GGShortTile>(d, type, w.w, pitch, nullptr, y, m, w.n, F, H, mirror, nullptr, a);
    else
        groupedPanel<GGIntTile>(d, type, w.w, pitch, nullptr, y, m, w.n, F, H, mirror, nullptr, a);
}

bool ggPanel75(Device &d, gguf::Type type, const uint8_t *w, size_t pitch, const B *x, B *y, int m, int n,
               int k, int stride, B *mirror, bool *grouped) {
    if (m < GgPanelMin || !d.plans || !d.plans->ggPanel || stride % 8 || n % 128 ||
        reinterpret_cast<uintptr_t>(y) % 16)
        return false;
    if (mirror && k != Q && k != F)
        return false;
    int width;
    if (k == H || k == Q)
        width = H;
    else if (k == F)
        width = H / 2;
    else if (k == H * DraftLayers)
        width = H / 4;
    else
        return false;
    if (d.gg.a8 && m >= GgIntMin && k != H * DraftLayers && ggGroupSize(type) &&
        (n >= 1024 || (grouped && *grouped))) {
        if (ggGroupSize(type) == 16)
            groupedPanel<GGShortTile>(d, type, w, pitch, x, y, m, n, k, stride, mirror, grouped);
        else
            groupedPanel<GGIntTile>(d, type, w, pitch, x, y, m, n, k, stride, mirror, grouped);
        return true;
    }
    if (grouped)
        *grouped = false;
    for (int col = 0; col < n; col += width) {
        int count = std::min(n - col, width);
        ggUnpackHalf(type, w + col * pitch, d.plans->weight, count * k, k, d.stream);
        if (mirror) {
            if (k == Q)
                packedHalfGemm<Q, true>(d, x, y + col, m, count, stride, mirror + col);
            else
                packedHalfGemm<F, true>(d, x, y + col, m, count, stride, mirror + col);
        } else if (k == H)
            packedHalfGemm<H>(d, x, y + col, m, count, stride, nullptr);
        else if (k == Q)
            packedHalfGemm<Q>(d, x, y + col, m, count, stride, nullptr);
        else if (k == F)
            packedHalfGemm<F>(d, x, y + col, m, count, stride, nullptr);
        else
            packedHalfGemm<H * DraftLayers>(d, x, y + col, m, count, stride, nullptr);
    }
    return true;
}

// Each CTA reads a contiguous 64-block run from a mapped, double-buffered
// input window. The first device write is to the final TP tile, including
// the per-head Q/K permutation. No device-side staging or weight copy.
static __global__ void importQ8(const uint4 *src, Q8Tile *dst, int groups, int rope) {
    __shared__ uint4 buf[136]; // 64 x (2-byte FP16 scale + 32 signed bytes)
    int t = threadIdx.x;
    for (int i = t; i < 136; i += 128)
        buf[i] = src[blockIdx.x * 136 + i];
    __syncthreads();
    int block = blockIdx.x * 64 + t / 2;
    int r = block / groups, g = block % groups;
    if (rope) {
        int i = r % rope;
        r = r - i + i % 2 * (rope / 2) + i / 2;
    }
    auto &tile = dst[(r / 16) * groups + g];
    auto *raw = reinterpret_cast<const uint16_t *>(buf) + (t / 2) * 17;
    if (!(t & 1))
        tile.d[r % 16] = raw[0];
    const auto *data = raw + 1 + (t & 1) * 8;
    uint4 value;
    memcpy(&value, data, sizeof(value));
    reinterpret_cast<uint4 *>(tile.q[r % 16])[t & 1] = value;
}
void loadQ8(const void *src, void *dst, size_t bytes, int cols, int rope, cudaStream_t stream) {
    importQ8<<<bytes / (64 * 34), 128, 0, stream>>>(static_cast<const uint4 *>(src), static_cast<Q8Tile *>(dst),
                                                    cols / 32, rope);
    GPU(cudaGetLastError());
}
void packTuring(Device &d) {
    // The model is loaded before the workspace exists. Reorder once after
    // planning, on each owning stream, before any warmup or graph capture.
    auto pack = [&](Device &rank, bool right) {
        if (!d.fqTarget && !d.nvTarget && d.gg.target == GGLayout::None) {
            for (auto &l : d.model.layer)
                for (auto w : {l.qkv, l.o, l.gateup, l.down})
                    if (rank.w8a8)
                        packWeights<uint8_t, 64>(rank, right ? w.other : w.w, w.n / 2, w.k);
                    else
                        packWeights<uint8_t, 128>(rank, right ? w.other : w.w, w.n / (d.peer ? 2 : 1), w.k);
            if (!right || d.model.otherHead)
                packWeights<B, 8>(rank, right ? d.model.otherHead : d.model.head,
                                  d.model.otherHead ? Vocab / 2 : Vocab, H);
        }
        auto &draft = d.draft;
        if (d.gg.draft != GGLayout::None || !draft.fc || (right && !draft.otherFc))
            return;
        auto denseWeight = [&](B *w, B *other, int n, int k) {
            packWeights<B, 8>(rank, right ? other : w, other ? n / 2 : n, k);
        };
        if (!d.nvDraft)
            denseWeight(draft.fc, draft.otherFc, H, H * DraftLayers);
        if (!right)
            denseWeight(draft.selector, nullptr, Rank, H);
        for (auto &l : draft.layers) {
            for (int j = 0; j < 2; ++j)
                denseWeight(l.kernel[j], l.otherKernel[j], Dynamic, H);
            if (d.nvDraft)
                continue;
            denseWeight(l.qkv, l.otherQkv, DraftQKV, H);
            denseWeight(l.o, l.otherO, H, Q);
            denseWeight(l.gateup, l.otherGate, 2 * F, H);
            denseWeight(l.down, l.otherDown, H, F);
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
namespace {
__global__ void copyRows(const B *src, B *dst, int vectors) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vectors)
        reinterpret_cast<uint4 *>(dst)[i] = reinterpret_cast<const uint4 *>(src)[i];
}
__global__ void copyFloatPair(const uint4 *src0, const uint4 *src1, uint4 *dst, int halfVecs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < halfVecs)
        dst[i] = __ldg(src0 + i);
    else if (i < 2 * halfVecs)
        dst[i] = __ldg(src1 + (i - halfVecs));
}

// Enqueue a dependency in both directions. Before either rank can
// consume the full activation both halves must be visible. The two
// events are reused only after both waits have been submitted.
// During paired prefill each device replays the same residual path. O
// and Down exchange only their half of the result. The full normalized
// input is then immediately available locally for QKV or GateUp.
B *peerResidual(Device &peer, int m) {
    return reinterpret_cast<B *>(peer.plans->input) + size_t(bucket(m)) * H;
}
void startQ8Pair(Device &d, B *x, Matrix w, B *local, B *other, int m, bool product, bool first = false) {
    auto &peer = *d.peer;
    const int k = w.k, n = w.n / 2;
    GPU(cudaEventRecord(d.sent, d.stream));
    GPU(cudaSetDevice(peer.device));
    GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
    if (first)
        copyRows<<<(m * k + 1023) / 1024, 128, 0, peer.stream>>>(x, peer.t.hidden, m * k / 8);
    auto run = [&](Device &rank, Device &mirror, B *input, uint8_t *weight, B *out, int offset) {
        const bool packX = packSmallQ8(d.gg.target, m);
        if (product)
            launchSmall<false, true, true>(rank, input, weight, nullptr, rank.t.mid, m, n, k, F, mirror.t.mid,
                                           packX, offset, packX);
        else
            launchSmall<false, true>(rank, input, weight, nullptr, out, m, n, k, n, nullptr, packX);
    };
    run(peer, d, peer.t.hidden, w.other, other, F / 2);
    GPU(cudaSetDevice(d.device));
    run(d, peer, x, w.w, local, 0);
}
void endQ8Pair(Device &d, Matrix w, B *x, B *other, B *y, int m, bool packedX = false) {
    auto &peer = *d.peer;
    GPU(cudaSetDevice(peer.device));
    auto run = [&](Device &rank, B *input, uint8_t *weight, B *out) {
        launchSmall<false, true>(rank, input, weight, nullptr, out, m, w.n / 2, w.k, w.n, nullptr, packedX);
    };
    run(peer, other, w.other, y + w.n / 2);
    GPU(cudaEventRecord(d.received, peer.stream));
    GPU(cudaSetDevice(d.device));
    run(d, x, w.w, y);
    GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
}
} // namespace

int partialSlotsTuring(const Device &d) {
    return d.plans->maxPartialRows;
}

void parallelNorm(Device &d, int m, const float *post, const float *next, B *capture, B *peerCapture,
                  bool prefill) {
    auto &peer = *d.peer;
    if ((d.nvTarget || blockFp8(d)) && m <= turingRowLimit(d)) {
        auto *staged = reinterpret_cast<const float *>(peer.plans->input + size_t(m) * H);
        GPU(cudaSetDevice(peer.device));
        if (peerCapture)
            MusePostNormResidualKernel<true, false, true><<<m, 1024, 0, peer.stream>>>(
                (MusePair *)peer.t.proj, (MusePair *)peer.t.hidden, (const float2 *)staged,
                (const float2 *)(staged + H), (MusePair *)peer.plans->input, 1.e-8f, 1.e-5f, nullptr,
                (MusePair *)peerCapture, DraftLayers * (H / 2));
        else
            MusePostNormResidualKernel<true, false, false><<<m, 1024, 0, peer.stream>>>(
                (MusePair *)peer.t.proj, (MusePair *)peer.t.hidden, (const float2 *)staged,
                (const float2 *)(staged + H), (MusePair *)peer.plans->input, 1.e-8f, 1.e-5f);
        GPU(cudaSetDevice(d.device));
        if (capture)
            MusePostNormResidualKernel<true, false, true><<<m, 1024, 0, d.stream>>>(
                (MusePair *)d.t.proj, (MusePair *)d.t.hidden, (const float2 *)post, (const float2 *)next,
                (MusePair *)d.t.x, 1.e-8f, 1.e-5f, nullptr, (MusePair *)capture, DraftLayers * (H / 2));
        else
            MusePostNormResidualKernel<true, false, false>
                <<<m, 1024, 0, d.stream>>>((MusePair *)d.t.proj, (MusePair *)d.t.hidden, (const float2 *)post,
                                           (const float2 *)next, (MusePair *)d.t.x, 1.e-8f, 1.e-5f);
        return;
    }
    GPU(cudaSetDevice(peer.device));
    auto *tmp = reinterpret_cast<float *>(peerResidual(peer, m) + size_t(bucket(m)) * H);
    copyFloatPair<<<(2 * (H / 4) + 127) / 128, 128, 0, peer.stream>>>(reinterpret_cast<const uint4 *>(post),
                                                                      reinterpret_cast<const uint4 *>(next),
                                                                      reinterpret_cast<uint4 *>(tmp), H / 4);
    auto normalize = [&](auto half, auto q8Out, Device &rank, B *residual, const float *pw, const float *nw,
                         B *save) {
        constexpr bool Half = decltype(half)::value;
        constexpr bool Q8Out = decltype(q8Out)::value;
        auto *src = reinterpret_cast<MusePair *>(rank.t.proj);
        auto *hidden = reinterpret_cast<MusePair *>(residual);
        if constexpr (Q8Out) {
            auto *q8Dst = reinterpret_cast<Q8Tile *>(rank.t.mid) + ((m + 15) / 16) * (F / 32);
            if (save)
                MusePostNormResidualQ8TileKernel<true><<<(m + 15) / 16, 1024, 0, rank.stream>>>(
                    src, hidden, (const float2 *)pw, (const float2 *)nw, q8Dst, 1.e-8f, 1.e-5f, m,
                    (MusePair *)save, DraftLayers * (H / 2));
            else
                MusePostNormResidualQ8TileKernel<false><<<(m + 15) / 16, 1024, 0, rank.stream>>>(
                    src, hidden, (const float2 *)pw, (const float2 *)nw, q8Dst, 1.e-8f, 1.e-5f, m);
            return;
        }
        auto *dst = reinterpret_cast<MusePair *>(rank.plans->input);
        if (save)
            MusePostNormResidualKernel<Half, false, true><<<m, 1024, 0, rank.stream>>>(
                src, hidden, (const float2 *)pw, (const float2 *)nw, dst, 1.e-8f, 1.e-5f, nullptr,
                (MusePair *)save, DraftLayers * (H / 2));
        else
            MusePostNormResidualKernel<Half, false, false><<<m, 1024, 0, rank.stream>>>(
                src, hidden, (const float2 *)pw, (const float2 *)nw, dst, 1.e-8f, 1.e-5f);
    };
    auto both = [&](auto half, auto q8Out) {
        normalize(half, q8Out, peer, peerResidual(peer, m), tmp, tmp + H, peerCapture);
        GPU(cudaSetDevice(d.device));
        normalize(half, q8Out, d, d.t.hidden, post, next, capture);
    };
    if (d.w8a8)
        both(std::false_type{}, std::false_type{});
    else if (useQ8Mma(d, m, prefill))
        both(std::false_type{}, std::true_type{});
    else
        both(std::true_type{}, std::false_type{});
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
void runDraftFcPrefill(Device &d, int m, int first) {
    const size_t offset = size_t(first) * DraftLayers * H;
    auto &peer = *d.peer;
    auto &w = d.draft;
    const int grid = ((m + 127) >> 7) * ((H / 2) >> 7);
    const bool tail = (m & 127) != 0;
    auto run = [&](Device &r, B *feat, B *weights, B *outLocal, B *outRemote, int startCol) {
        if (r.nvDraft)
            nvProject(r, feat, weights, outLocal + startCol, m, H / 2, H * DraftLayers, H,
                      outRemote + startCol);
        else if (r.gg.draft == GGLayout::Q8Tiles && m >= Q8MmaMinRows)
            q8Project<H * DraftLayers, false, true, Q8Input::QuantBf16Front>(
                r, feat, reinterpret_cast<const uint8_t *>(weights), outLocal, outRemote, m, H / 2, H, startCol);
        else if (r.gg.draft == GGLayout::Q8Tiles)
            fp8GemmBf16_128<2, H * DraftLayers, true, true, true, true><<<grid, 256, 32768, r.stream>>>(
                reinterpret_cast<const __half *>(feat), reinterpret_cast<const uint8_t *>(weights), nullptr,
                outLocal, outRemote, m, H / 2, H, startCol);
        else if (!tail)
            bf16GemmBf16_128<2, H * DraftLayers, true, false>
                <<<grid, 256, 32768, r.stream>>>(feat, weights, outLocal, outRemote, m, H / 2, H, startCol);
        else
            bf16GemmBf16_128<2, H * DraftLayers, true, true>
                <<<grid, 256, 32768, r.stream>>>(feat, weights, outLocal, outRemote, m, H / 2, H, startCol);
    };
    forkPeer(d);
    run(peer, peer.draft.features + offset, w.otherFc, peer.t.proj, d.t.proj, H / 2);
    GPU(cudaSetDevice(d.device));
    run(d, w.features + offset, w.fc, d.t.proj, peer.t.proj, 0);
    exchangeBarrier(d);
}
void runDraftKvPrefill(Device &r, B *x, B *w, B *y, int m, bool quantize) {
    const int grid = ((m + 127) >> 7) * (DraftKV >> 7);
    if (r.nvDraft)
        nvProject(r, x, w, y, m, DraftKV, H, DraftKV);
    else if (r.gg.draft == GGLayout::Q8Tiles && m >= Q8MmaMinRows) {
        if (quantize)
            q8Project<H, false, false, Q8Input::QuantBf16Back>(r, x, reinterpret_cast<const uint8_t *>(w), y,
                                                               nullptr, m, DraftKV, DraftKV, 0);
        else
            q8Project<H, false, false, Q8Input::PackedBack>(r, nullptr, reinterpret_cast<const uint8_t *>(w), y,
                                                            nullptr, m, DraftKV, DraftKV, 0);
    } else if (r.gg.draft == GGLayout::Q8Tiles)
        fp8GemmBf16_128<4, H, false, true, true, true><<<grid, 256, 32768, r.stream>>>(
            reinterpret_cast<const __half *>(x), reinterpret_cast<const uint8_t *>(w), nullptr, y, nullptr, m,
            DraftKV, DraftKV, 0);
    else if ((m & 127) == 0)
        bf16GemmBf16_128<4, H, false, false>
            <<<grid, 256, 32768, r.stream>>>(x, w, y, nullptr, m, DraftKV, DraftKV, 0);
    else
        bf16GemmBf16_128<4, H, false, true>
            <<<grid, 256, 32768, r.stream>>>(x, w, y, nullptr, m, DraftKV, DraftKV, 0);
}

namespace {
template <int K, bool Product, bool Dual, int GroupM = 4>
void projectW8A8(Device &r, const B *x, const uint8_t *weight, const float *scale, B *dst, B *other, int m,
                 int n, int stride) {
    if (m <= turingRowLimit(r)) {
        quantToken<K, false><<<m, 512, 0, r.stream>>>(x, r.t.quant, r.t.scales);
        if (m <= 8)
            int8Small<Product, 1><<<n / 16, 128, 0, r.stream>>>(r.t.quant, weight, r.t.scales, scale, dst,
                                                                other, m, stride, K);
        else
            int8Small<Product, 2><<<n / 16, 128, 0, r.stream>>>(r.t.quant, weight, r.t.scales, scale, dst,
                                                                other, m, stride, K);
    } else {
        quantToken<K, true><<<m, 512, 0, r.stream>>>(x, r.t.quant, r.t.scales);
        int grid = ((m + 127) / 128) * (n / 128);
        int8Prefill<K, Product, Dual, GroupM><<<grid, 256, 32768, r.stream>>>(
            r.t.quant, weight, r.t.scales, scale, dst, other, m, n, stride);
    }
}

// In paired prefill and FP8/NVFP4 decode both ranks own a normalized input and residual.
// Other decode paths broadcast normalized BF16 and only rank 0 needs the final output.
template <int K, bool Product, bool Dual, int GroupM = 4>
void pairedProject(Device &d, Matrix w, const B *input, const B *peerInput, B *y, B *peerY, int m,
                   const float *auxPost = nullptr, const float *auxNext = nullptr) {
    auto &peer = *d.peer;
    int n = w.n / 2;
    int stride = Product ? F : (Dual ? 2 * n : n);
    const bool parallel = !d.w8a8 && m <= turingRowLimit(d);
    auto run = [&](Device &r, bool right) {
        const auto *x = right ? peerInput : input;
        const auto *weight = right ? w.other : w.w;
        const auto *scale = right ? w.otherScales : w.s;
        int shift = (right && Dual) ? stride / 2 : 0;
        auto *dst = (right ? peerY : y) + shift;
        auto *other = Dual ? (right ? y : peerY) + shift : nullptr;
        if (!d.w8a8) {
            NormStage stage{};
            if constexpr (Dual && !Product) {
                if (parallel) {
                    if (!auxNext) {
                        dst = y + shift;
                        other = nullptr;
                    } else if (!right) {
                        stage = {reinterpret_cast<const uint4 *>(auxPost),
                                 reinterpret_cast<const uint4 *>(auxNext),
                                 reinterpret_cast<uint4 *>(peer.plans->input + size_t(m) * H)};
                    }
                }
            }
            if (d.nvTarget)
                launchNvProject(r, x, weight, dst, m, n, K, stride, other, Product, true, stage);
            else
                launchFp8Project<K, Product, Dual>(r, x, weight, scale, dst, other, m, n, stride, stage);
            return;
        }
        if (Dual && !Product && m <= turingRowLimit(d))
            dst = y + shift;
        projectW8A8<K, Product, Dual, GroupM>(r, x, weight, scale, dst, other, m, n, stride);
    };
    // Only W8A8 decode depends on rank 0's input broadcast.
    if (m <= turingRowLimit(d) && K == H && d.w8a8)
        forkPeer(d);
    else
        GPU(cudaSetDevice(peer.device));
    run(peer, true);
    GPU(cudaSetDevice(d.device));
    run(d, false);
    if constexpr (Dual) {
        if (!Product && m <= turingRowLimit(d) && !(parallel && auxNext))
            joinPeer(d);
        else
            exchangeBarrier(d);
    }
}
void pairedAttention(Device &d, int layer, int m, AttentionBatch batch) {
    auto &peer = *d.peer;
    auto &l = d.model.layer[layer];
    bool smallRows = m <= turingRowLimit(d);
    if (!layer && smallRows && d.w8a8) {
        copyRowsToPeer(d, m);
        copyRows<<<(m * H + 1023) / 1024, 128, 0, d.stream>>>(d.t.x, peer.t.hidden, m * H / 8);
    }
    const B *peerIn = (smallRows && d.w8a8) ? peer.t.hidden : reinterpret_cast<B *>(peer.plans->input);
    pairedProject<H, false, false>(d, l.qkv, smallRows ? d.t.x : reinterpret_cast<B *>(d.plans->input), peerIn,
                                   d.t.packed, peer.t.packed, m);
    GPU(cudaSetDevice(peer.device));
    attendShard(peer, peer.model.layer[layer], m, localLayer(layer), peer.t.mid + Q / 2, d.t.mid + Q / 2,
                batch);
    GPU(cudaSetDevice(d.device));
    attendShard(d, l, m, localLayer(layer), d.t.mid, peer.t.mid, batch);
    exchangeBarrier(d);
    pairedProject<Q, false, true>(d, l.o, d.t.mid, peer.t.mid, d.t.proj, peer.t.proj, m,
                                  (smallRows && !d.w8a8) ? l.post : nullptr,
                                  (smallRows && !d.w8a8) ? l.ff : nullptr);
}
void pairedFfn(Device &d, Layer &l, int m, const float *nextPre) {
    auto &peer = *d.peer;
    bool smallRows = m <= turingRowLimit(d);
    const B *peerIn = (smallRows && d.w8a8) ? peer.t.hidden : reinterpret_cast<B *>(peer.plans->input);
    pairedProject<H, true, true>(d, l.gateup, smallRows ? d.t.x : reinterpret_cast<B *>(d.plans->input), peerIn,
                                 d.t.mid, peer.t.mid, m);
    pairedProject<F, false, true, 2>(d, l.down, d.t.mid, peer.t.mid, d.t.proj, peer.t.proj, m,
                                     (smallRows && !d.w8a8 && nextPre) ? l.out : nullptr,
                                     (smallRows && !d.w8a8) ? nextPre : nullptr);
}

} // namespace

void parallelAttention(Device &d, int layer, int m, bool prefill, AttentionBatch batch) {
    if (d.gg.target != GGLayout::Q8Tiles)
        return pairedAttention(d, layer, m, batch);
    auto &peer = *d.peer;
    auto &l = d.model.layer[layer];
    if (m > turingRowLimit(d)) {
        const int tilesM = (m + 127) >> 7;
        const bool q8Mma = useQ8Mma(d, m, prefill);
        auto runQkv = [&](Device &r, uint8_t *w, float *s) {
            int grid = tilesM * ((Packed / 2) >> 7);
            if (q8Mma)
                q8Project<H, false, false, Q8Input::PackedBack>(r, nullptr, w, r.t.packed, nullptr, m,
                                                                Packed / 2, Packed / 2, 0);
            else
                fp8GemmBf16_128<4, H, false, true, true><<<grid, 256, 32768, r.stream>>>(
                    r.plans->input, w, s, r.t.packed, nullptr, m, Packed / 2, Packed / 2, 0);
        };
        GPU(cudaSetDevice(peer.device));
        runQkv(peer, l.qkv.other, l.qkv.otherScales);
        attendShard(peer, peer.model.layer[layer], m, localLayer(layer),
                    q8Mma ? peer.t.mid : peer.t.mid + Q / 2, q8Mma ? d.t.mid : d.t.mid + Q / 2, batch,
                    q8Mma ? (Q / 64) : -1);
        GPU(cudaSetDevice(d.device));
        runQkv(d, l.qkv.w, l.qkv.s);
        attendShard(d, l, m, localLayer(layer), d.t.mid, peer.t.mid, batch, q8Mma ? 0 : -1);
        exchangeBarrier(d);
        auto runO = [&](Device &r, Device &other, uint8_t *w, float *s, int startCol) {
            int grid = tilesM * ((H / 2) >> 7);
            if (q8Mma)
                q8Project<Q, false, true, Q8Input::PackedFront>(r, nullptr, w, r.t.proj, other.t.proj, m, H / 2,
                                                                H, startCol);
            else
                fp8GemmBf16_128<4, Q, true, true, true><<<grid, 256, 32768, r.stream>>>(
                    r.plans->shared, w, s, r.t.proj, other.t.proj, m, H / 2, H, startCol);
        };
        GPU(cudaSetDevice(peer.device));
        runO(peer, d, l.o.other, l.o.otherScales, H / 2);
        GPU(cudaSetDevice(d.device));
        runO(d, peer, l.o.w, l.o.s, 0);
        exchangeBarrier(d);
        return;
    }
    if (!layer)
        copyRowsToPeer(d, m);
    startQ8Pair(d, d.t.x, l.qkv, d.t.packed, peer.t.packed, m, false, layer == 0);
    // The last attention reduction already owns the final gated
    // values. Write the same local shard into both O inputs.
    attendShard(d, l, m, localLayer(layer), d.t.mid, peer.t.mid, batch);
    GPU(cudaSetDevice(peer.device));
    attendShard(peer, peer.model.layer[layer], m, localLayer(layer), peer.t.mid + Q / 2, d.t.mid + Q / 2,
                batch);
    GPU(cudaSetDevice(d.device));
    exchangeBarrier(d);
    endQ8Pair(d, l.o, d.t.mid, peer.t.x, d.t.proj, m);
}

void parallelFfn(Device &d, Layer &l, int m, bool prefill, const float *nextPre) {
    if (d.gg.target != GGLayout::Q8Tiles)
        return pairedFfn(d, l, m, nextPre);
    auto &peer = *d.peer;
    if (m > turingRowLimit(d)) {
        const int tilesM = (m + 127) >> 7;
        auto runGu = [&](Device &r, Device &other, uint8_t *w, float *s, int startCol) {
            int grid = tilesM * ((F / 2) / 64);
            if (useQ8Mma(d, m, prefill))
                q8Project<H, true, true, Q8Input::PackedBack>(r, nullptr, w, r.plans->shared,
                                                              other.plans->shared, m, F, F, startCol);
            else
                fp8GateUp128<4, true, true><<<grid, 256, 32768, r.stream>>>(
                    r.plans->input, w, s, r.plans->shared, other.plans->shared, m, startCol);
        };
        GPU(cudaSetDevice(peer.device));
        runGu(peer, d, l.gateup.other, l.gateup.otherScales, F / 2);
        GPU(cudaSetDevice(d.device));
        runGu(d, peer, l.gateup.w, l.gateup.s, 0);
        exchangeBarrier(d);
        auto runDown = [&](Device &r, Device &other, uint8_t *w, float *s, int startCol) {
            int grid = tilesM * ((H / 2) >> 7);
            if (useQ8Mma(d, m, prefill))
                q8Project<F, false, true, Q8Input::PackedFront>(r, nullptr, w, r.t.proj, other.t.proj, m, H / 2,
                                                                H, startCol);
            else
                fp8GemmBf16_128<2, F, true, true, true><<<grid, 256, 32768, r.stream>>>(
                    r.plans->shared, w, s, r.t.proj, other.t.proj, m, H / 2, H, startCol);
        };
        GPU(cudaSetDevice(peer.device));
        runDown(peer, d, l.down.other, l.down.otherScales, H / 2);
        GPU(cudaSetDevice(d.device));
        runDown(d, peer, l.down.w, l.down.s, 0);
        exchangeBarrier(d);
        return;
    }
    startQ8Pair(d, d.t.x, l.gateup, nullptr, nullptr, m, true);
    exchangeBarrier(d);
    const bool packMid = packSmallQ8(d.gg.target, m);
    endQ8Pair(d, l.down, d.t.mid, peer.t.x, d.t.proj, m, packMid);
}

// CUDA graph capture accepts kernels on a P2P stream, but not
// cudaMemcpyPeerAsync. Stage the shared input in the peer's L2 and
// have each shard write its own output columns without a gather buffer.
void densePair(Device &d, B *x, B *w, B *other, B *y, int m, int n, int k, bool peerReady) {
    if (!other) {
        if (d.gg.draft == GGLayout::Q8Tiles && w == d.draft.selector)
            return draftLinear(d, x, w, y, m, n, k, n);
        if ((d.nvTarget || d.nvDraft) && d.nvScales.count(w))
            return nvProject(d, x, w, y, m, n, k, n);
        if (!d.gg.parts.empty() && ggLinear(d, w, x, y, m, n, k))
            return;
        linear<false>(d, x, w, nullptr, y, m, n, k);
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
void draftLinear(Device &d, B *x, B *w, B *y, int m, int n, int k, int stride, bool packedX) {
    if (d.nvDraft && d.nvScales.count(w))
        return nvProject(d, x, w, y, m, n, k, stride);
    if (d.gg.draft == GGLayout::Q8Tiles)
        launchSmall<false, true>(d, x, w, nullptr, y, m, n, k, stride, nullptr, packedX);
    else
        launchSmall<false, false>(d, x, w, nullptr, y, m, n, k, stride);
}
// The vocabulary always belongs to the target, including during drafting.
void vocabLinear(Device &d, B *x, B *w, B *y, int m, int stride, bool halfInput) {
    if (d.nvTarget)
        return nvProject(d, x, w, y, m, Vocab / 2, H, stride, nullptr, false, halfInput);
    if (d.gg.target == GGLayout::Q8Tiles)
        launchSmall<false, true>(d, x, w, nullptr, y, m, Vocab / 2, H, stride);
    else
        launchSmall<false, false>(d, x, w, nullptr, y, m, Vocab / 2, H, stride);
}
void draftGateUp(Device &d, B *x, B *w, B *y, B *mirror, int m, int outOffset, bool packedX, bool outPackHalf) {
    if (d.nvDraft)
        return nvProject(d, x, w, y + outOffset, m, F, H, F, mirror + outOffset, true);
    if (d.gg.draft == GGLayout::Q8Tiles)
        launchSmall<false, true, true>(d, x, w, nullptr, y, m, F, H, F, mirror, packedX, outOffset, outPackHalf);
    else
        launchSmall<false, false, true>(d, x, w, nullptr, y, m, F, H, F, mirror, false, outOffset, false);
}
void projectTuring(Device &d, Matrix w, B *x, B *y, int m) {
    if (d.nvTarget) {
        // Column TP uses the standalone BF16 SwiGLU instead of fused FP16 output.
        bool halfInput = w.k != F || w.n == H;
        return nvProject(d, x, w.w, y, m, w.n, w.k, w.n, nullptr, false, halfInput);
    }
    if (d.w8a8) {
        if (w.k == H)
            return projectW8A8<H, false, false>(d, x, w.w, w.s, y, nullptr, m, w.n, w.n);
        if (w.k == Q)
            return projectW8A8<Q, false, false>(d, x, w.w, w.s, y, nullptr, m, w.n, w.n);
        return projectW8A8<F, false, false, 2>(d, x, w.w, w.s, y, nullptr, m, w.n, w.n);
    }
    linear<true>(d, x, w.w, w.s, y, m, w.n, w.k);
}
} // namespace fastmuse
