__device__ __forceinline__ uint32_t MusePackFp8x4(float v0, float v1, float v2, float v3) {
#if defined(FASTMUSE_SM75) || __CUDA_ARCH__ < 890
    return __nv_fp8x4_e4m3(make_float4(v0, v1, v2, v3)).__x;
#else
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(v1), "f"(v0));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(v3), "f"(v2));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#endif
}
#if FASTMUSE_SM != 70
__device__ __forceinline__ void MuseAttnMmaBf16F32(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#ifdef FASTMUSE_SM75
    // Q, cached K/V and the probability fragment were converted once
    // at their producers. Accumulate with the same two FP32 MMA steps.
#pragma unroll
    for (int i = 0; i < 2; ++i)
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[i * 2]), "r"(a[i * 2 + 1]), "r"(i ? b1 : b0));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ uint32_t MuseAttnPackBf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
#ifdef FASTMUSE_SM75
    __half2 h = __float22half2_rn(__bfloat1622float2(v));
    return *reinterpret_cast<const uint32_t *>(&h);
#else
    return *reinterpret_cast<const uint32_t *>(&v);
#endif
}
#endif

// The split and unsplit paths round the gate and product identically.
template <bool FUSE_FP8_QUANT>
__device__ __forceinline__ void storeHead(const B *qkv, B *outBf16, B *mirror, uint8_t *outFp8,
                                          float *outScales, int qkvStride, int gateOffset, int qHeadBase,
                                          int qHeads, int batch, int b, int h, float4 oTot, float lTot,
                                          bool halfOutput = true, B *first = nullptr, B *second = nullptr) {
    const int lane = threadIdx.x & 31;
    float invL = (lTot > 0.f) ? (1.f / lTot) : 0.f;
    const __nv_bfloat16 *gPtr =
        qkv + size_t(b) * qkvStride + gateOffset + size_t(qHeadBase + h) * 128 + lane * 4;
    uint2 gRaw = *reinterpret_cast<const uint2 *>(gPtr);
    float2 gf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gRaw.x));
    float2 gf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gRaw.y));
    float oArr[4] = {oTot.x * invL, oTot.y * invL, oTot.z * invL, oTot.w * invL};
    float gArr[4] = {gf0.x, gf0.y, gf1.x, gf1.y};
    float vals[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float ob = __bfloat162float(__float2bfloat16_rn(oArr[i]));
        float gp = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-gArr[i]))));
        vals[i] = __bfloat162float(__float2bfloat16_rn(ob * gp));
    }
    if constexpr (FUSE_FP8_QUANT) {
        float mx = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3])));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
        mx = __shfl_sync(0xffffffffu, mx, 0);
        float qScale = fmaxf(mx, 1.0e-10f) * (1.0f / 448.0f);
        if (lane == 0)
            outScales[size_t(qHeadBase + h) * batch + b] = qScale;
        float invS = 1.0f / qScale;
        reinterpret_cast<uint32_t *>(outFp8 + size_t(b) * qHeads * 128 + size_t(qHeadBase + h) * 128)[lane] =
            MusePackFp8x4(vals[0] * invS, vals[1] * invS, vals[2] * invS, vals[3] * invS);
    } else {
        uint2 packed;
        __nv_bfloat162 p0 = __floats2bfloat162_rn(vals[0], vals[1]);
        __nv_bfloat162 p1 = __floats2bfloat162_rn(vals[2], vals[3]);
        packed.x = *reinterpret_cast<const uint32_t *>(&p0);
        packed.y = *reinterpret_cast<const uint32_t *>(&p1);
        size_t pos = size_t(b) * Q + size_t(qHeadBase + h) * 128 + lane * 4;
#ifdef FASTMUSE_SM75
#if FASTMUSE_SM == 70
        if (batch > 1 && halfOutput) {
#else
        if (mirror && batch > 16 && halfOutput) {
#endif
            __half2 h0 = __float22half2_rn(make_float2(vals[0], vals[1]));
            __half2 h1 = __float22half2_rn(make_float2(vals[2], vals[3]));
            packed.x = *reinterpret_cast<const uint32_t *>(&h0);
            packed.y = *reinterpret_cast<const uint32_t *>(&h1);
        }
        if (mirror) {
            *reinterpret_cast<uint2 *>(mirror + pos) = packed;
#if FASTMUSE_SM == 70
            if (first) {
                *reinterpret_cast<uint2 *>(first + pos) = packed;
                *reinterpret_cast<uint2 *>(second + pos) = packed;
            }
#endif
        }
#endif
        *reinterpret_cast<uint2 *>(outBf16 + pos) = packed;
    }
}

#if FASTMUSE_SM == 70
#include "attention70.cuh"
#else
template <bool FUSE_FP8_QUANT, bool SHARD = false>
__global__ __launch_bounds__(128, 2) void groupedAttention(
    const __nv_bfloat16 *__restrict__ qkv, const __nv_bfloat16 *__restrict__ pagedK,
    const __nv_bfloat16 *__restrict__ pagedV, const Row *rows, int capacity,
    __nv_bfloat16 *__restrict__ outBf16, uint8_t *__restrict__ outFp8, float *__restrict__ outScales,
    float *__restrict__ partialO, float2 *__restrict__ partialML, int *__restrict__ doneCnt, int batch,
    int headCount, int qkvStride, int gateOffset, int windowLeft, float scale, int numSplits,
    __nv_bfloat16 *mirror = nullptr) {
#ifdef FASTMUSE_SM75
    constexpr int kvHeads = SHARD ? 1 : 2;
#else
    const int kvHeads = headCount;
#endif
    const int pairIdx = blockIdx.x;
    const int splitIdx = blockIdx.y;
    const int b = pairIdx / kvHeads;
    const int kvh = pairIdx % kvHeads;
    const int qHeadBase = kvh * 16;
    const int qHeads = kvHeads * 16;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int kvLen = rows[b].pos + 1;
    const size_t slotOffset = size_t(rows[b].slot) * capacity;
    const int kvStart = (windowLeft >= 0) ? max(0, kvLen - 1 - windowLeft) : 0;
    const int totalValid = max(0, kvLen - kvStart);

    const int totalTiles = (totalValid + 15) >> 4;
    const int tileStart = (totalTiles * splitIdx) / numSplits;
    const int tileEnd = (totalTiles * (splitIdx + 1)) / numSplits;

    __shared__ union {
        __nv_bfloat16 vTile[4][16][136];
        struct {
#ifdef FASTMUSE_SM75
            // Avoid bank conflicts in the inter-warp reduction.
            float o[2][16][136];
#else
            float o[2][16][128];
#endif
            float m[4][16];
            float l[4][16];
        } red;
    } smem;

    const float scaleLog2 = scale * 1.4426950408889634f;
    const size_t tokElemStride = size_t(kvHeads) * 128;
    const size_t kvhOff = size_t(kvh) * 128;

    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    float oAcc[16][4];
#pragma unroll
    for (int d = 0; d < 16; ++d)
        oAcc[d][0] = oAcc[d][1] = oAcc[d][2] = oAcc[d][3] = 0.0f;

    if (tileStart + warp < tileEnd) {
        const __nv_bfloat16 *qRow0 = qkv + size_t(b) * qkvStride + size_t(qHeadBase + g) * 128;
        const __nv_bfloat16 *qRow1 = qkv + size_t(b) * qkvStride + size_t(qHeadBase + g + 8) * 128;
        uint32_t qReg[8][4];
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int kOff = kh * 64 + t * 16;
            uint4 q0a = *reinterpret_cast<const uint4 *>(qRow0 + kOff);
            uint4 q0b = *reinterpret_cast<const uint4 *>(qRow0 + kOff + 8);
            uint4 q1a = *reinterpret_cast<const uint4 *>(qRow1 + kOff);
            uint4 q1b = *reinterpret_cast<const uint4 *>(qRow1 + kOff + 8);
            int idx = kh * 4;
            qReg[idx + 0][0] = q0a.x;
            qReg[idx + 0][1] = q1a.x;
            qReg[idx + 0][2] = q0a.y;
            qReg[idx + 0][3] = q1a.y;
            qReg[idx + 1][0] = q0a.z;
            qReg[idx + 1][1] = q1a.z;
            qReg[idx + 1][2] = q0a.w;
            qReg[idx + 1][3] = q1a.w;
            qReg[idx + 2][0] = q0b.x;
            qReg[idx + 2][1] = q1b.x;
            qReg[idx + 2][2] = q0b.y;
            qReg[idx + 2][3] = q1b.y;
            qReg[idx + 3][0] = q0b.z;
            qReg[idx + 3][1] = q1b.z;
            qReg[idx + 3][2] = q0b.w;
            qReg[idx + 3][3] = q1b.w;
        }
#ifdef FASTMUSE_SM75
        int ringStart = kvStart % capacity;
        auto getKvOffset = [&](int tok) -> size_t {
            int rel = tok - kvStart + ringStart;
            if (rel >= capacity)
                rel -= capacity;
            return (slotOffset + rel) * tokElemStride + kvhOff;
        };
#else
        auto getKvOffset = [&](int tok) -> size_t {
            return (slotOffset + tok % capacity) * tokElemStride + kvhOff;
        };
#endif
        const int vRow = lane & 15;
        for (int tile = tileStart + warp; tile < tileEnd; tile += 4) {
            const int baseTok = kvStart + tile * 16;
            float sA[4] = {}, sB[4] = {};
            int tokA = baseTok + g, tokB = baseTok + 8 + g;
#ifdef FASTMUSE_SM75
            size_t offA = getKvOffset(min(tokA, kvLen - 1));
            size_t offB = getKvOffset(min(tokB, kvLen - 1));
#else
            size_t offA = (tokA < kvLen) ? getKvOffset(tokA) : 0;
            size_t offB = (tokB < kvLen) ? getKvOffset(tokB) : 0;
#endif
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                int kOff = kh * 64 + t * 16;
#ifdef FASTMUSE_SM75
                uint4 k0a = loadStreaming(pagedK + offA + kOff);
                uint4 k0b = loadStreaming(pagedK + offA + kOff + 8);
#else
                uint4 k0a = (tokA < kvLen) ? loadStreaming(pagedK + offA + kOff) : make_uint4(0, 0, 0, 0);
                uint4 k0b = (tokA < kvLen) ? loadStreaming(pagedK + offA + kOff + 8) : make_uint4(0, 0, 0, 0);
#endif
                int idx = kh * 4;
                MuseAttnMmaBf16F32(sA, qReg[idx + 0], k0a.x, k0a.y);
                MuseAttnMmaBf16F32(sA, qReg[idx + 1], k0a.z, k0a.w);
                MuseAttnMmaBf16F32(sA, qReg[idx + 2], k0b.x, k0b.y);
                MuseAttnMmaBf16F32(sA, qReg[idx + 3], k0b.z, k0b.w);
#ifdef FASTMUSE_SM75
                uint4 k1a = loadStreaming(pagedK + offB + kOff);
                uint4 k1b = loadStreaming(pagedK + offB + kOff + 8);
#else
                uint4 k1a = (tokB < kvLen) ? loadStreaming(pagedK + offB + kOff) : make_uint4(0, 0, 0, 0);
                uint4 k1b = (tokB < kvLen) ? loadStreaming(pagedK + offB + kOff + 8) : make_uint4(0, 0, 0, 0);
#endif
                MuseAttnMmaBf16F32(sB, qReg[idx + 0], k1a.x, k1a.y);
                MuseAttnMmaBf16F32(sB, qReg[idx + 1], k1a.z, k1a.w);
                MuseAttnMmaBf16F32(sB, qReg[idx + 2], k1b.x, k1b.y);
                MuseAttnMmaBf16F32(sB, qReg[idx + 3], k1b.z, k1b.w);
            }
#ifdef FASTMUSE_SM75
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                int v = c * 2 + (lane >> 4), col = (lane & 15) * 8;
                int tok = baseTok + v;
                size_t pos = getKvOffset(min(tok, kvLen - 1));
                *reinterpret_cast<uint4 *>(&smem.vTile[warp][v][col]) = loadStreaming(pagedV + pos + col);
            }
#endif
            if (baseTok + 2 * t >= kvLen) {
                sA[0] = -INFINITY;
                sA[2] = -INFINITY;
            }
            if (baseTok + 2 * t + 1 >= kvLen) {
                sA[1] = -INFINITY;
                sA[3] = -INFINITY;
            }
            if (baseTok + 8 + 2 * t >= kvLen) {
                sB[0] = -INFINITY;
                sB[2] = -INFINITY;
            }
            if (baseTok + 8 + 2 * t + 1 >= kvLen) {
                sB[1] = -INFINITY;
                sB[3] = -INFINITY;
            }
            float rMax0 = fmaxf(fmaxf(sA[0], sA[1]), fmaxf(sB[0], sB[1]));
            float rMax1 = fmaxf(fmaxf(sA[2], sA[3]), fmaxf(sB[2], sB[3]));
            rMax0 = fmaxf(rMax0, __shfl_xor_sync(0xffffffffu, rMax0, 1));
            rMax0 = fmaxf(rMax0, __shfl_xor_sync(0xffffffffu, rMax0, 2));
            rMax1 = fmaxf(rMax1, __shfl_xor_sync(0xffffffffu, rMax1, 1));
            rMax1 = fmaxf(rMax1, __shfl_xor_sync(0xffffffffu, rMax1, 2));
            float newM0 = fmaxf(m0, rMax0 * scaleLog2);
            float newM1 = fmaxf(m1, rMax1 * scaleLog2);
#ifdef FASTMUSE_SM75
            // Each participating warp has at least one valid score.
            // Masked lanes and the initial -inf exponentiate to zero.
            float alpha0 = exp2f(m0 - newM0);
            float alpha1 = exp2f(m1 - newM1);
            float pA0 = exp2f(sA[0] * scaleLog2 - newM0);
            float pA1 = exp2f(sA[1] * scaleLog2 - newM0);
            float pB0 = exp2f(sB[0] * scaleLog2 - newM0);
            float pB1 = exp2f(sB[1] * scaleLog2 - newM0);
            float pA2 = exp2f(sA[2] * scaleLog2 - newM1);
            float pA3 = exp2f(sA[3] * scaleLog2 - newM1);
            float pB2 = exp2f(sB[2] * scaleLog2 - newM1);
            float pB3 = exp2f(sB[3] * scaleLog2 - newM1);
#else
            float alpha0 = isinf(m0) ? 0.0f : exp2f(m0 - newM0);
            float alpha1 = isinf(m1) ? 0.0f : exp2f(m1 - newM1);
            float pA0 = isinf(sA[0]) ? 0.0f : exp2f(sA[0] * scaleLog2 - newM0);
            float pA1 = isinf(sA[1]) ? 0.0f : exp2f(sA[1] * scaleLog2 - newM0);
            float pB0 = isinf(sB[0]) ? 0.0f : exp2f(sB[0] * scaleLog2 - newM0);
            float pB1 = isinf(sB[1]) ? 0.0f : exp2f(sB[1] * scaleLog2 - newM0);
            float pA2 = isinf(sA[2]) ? 0.0f : exp2f(sA[2] * scaleLog2 - newM1);
            float pA3 = isinf(sA[3]) ? 0.0f : exp2f(sA[3] * scaleLog2 - newM1);
            float pB2 = isinf(sB[2]) ? 0.0f : exp2f(sB[2] * scaleLog2 - newM1);
            float pB3 = isinf(sB[3]) ? 0.0f : exp2f(sB[3] * scaleLog2 - newM1);
#endif
            float rowL0 = (pA0 + pA1) + (pB0 + pB1);
            float rowL1 = (pA2 + pA3) + (pB2 + pB3);
            rowL0 += __shfl_xor_sync(0xffffffffu, rowL0, 1);
            rowL0 += __shfl_xor_sync(0xffffffffu, rowL0, 2);
            rowL1 += __shfl_xor_sync(0xffffffffu, rowL1, 1);
            rowL1 += __shfl_xor_sync(0xffffffffu, rowL1, 2);
#ifdef FASTMUSE_SM75
            l0 = __fmul_rn(l0, alpha0) + rowL0;
            l1 = __fmul_rn(l1, alpha1) + rowL1;
#else
            l0 = l0 * alpha0 + rowL0;
            l1 = l1 * alpha1 + rowL1;
#endif
            m0 = newM0;
            m1 = newM1;
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                oAcc[d][0] *= alpha0;
                oAcc[d][1] *= alpha0;
                oAcc[d][2] *= alpha1;
                oAcc[d][3] *= alpha1;
            }
#ifndef FASTMUSE_SM75
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                int col = t * 32 + c * 8;
                *reinterpret_cast<uint4 *>(&smem.vTile[warp][g][col]) =
                    (tokA < kvLen) ? loadStreaming(pagedV + offA + col) : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4 *>(&smem.vTile[warp][g + 8][col]) =
                    (tokB < kvLen) ? loadStreaming(pagedV + offB + col) : make_uint4(0, 0, 0, 0);
            }
#endif
            __syncwarp();
            uint32_t pFrag[4] = {MuseAttnPackBf16x2(pA0, pA1), MuseAttnPackBf16x2(pA2, pA3),
                                 MuseAttnPackBf16x2(pB0, pB1), MuseAttnPackBf16x2(pB2, pB3)};
#ifdef FASTMUSE_SM75
#pragma unroll
            for (int d = 0; d < 16; d += 2) {
                uint32_t sAddr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&smem.vTile[warp][vRow][(d + (lane >> 4)) * 8]));
                uint32_t b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                             : "r"(sAddr));
                MuseAttnMmaBf16F32(oAcc[d], pFrag, b0, b1);
                MuseAttnMmaBf16F32(oAcc[d + 1], pFrag, b2, b3);
            }
#else
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                uint32_t sAddr =
                    static_cast<uint32_t>(__cvta_generic_to_shared(&smem.vTile[warp][vRow][d * 8]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared::cta.b16 {%0, %1}, [%2];"
                             : "=r"(b0), "=r"(b1)
                             : "r"(sAddr));
                MuseAttnMmaBf16F32(oAcc[d], pFrag, b0, b1);
            }
#endif
            __syncwarp();
        }
    }

    __syncthreads();
    if (t == 0) {
        smem.red.m[warp][g] = m0;
        smem.red.m[warp][g + 8] = m1;
        smem.red.l[warp][g] = l0;
        smem.red.l[warp][g + 8] = l1;
    }
    if (warp >= 2) {
        int slot = warp - 2;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            int col = d * 8 + 2 * t;
            smem.red.o[slot][g][col] = oAcc[d][0];
            smem.red.o[slot][g][col + 1] = oAcc[d][1];
            smem.red.o[slot][g + 8][col] = oAcc[d][2];
            smem.red.o[slot][g + 8][col + 1] = oAcc[d][3];
        }
    }
    __syncthreads();
    if (warp < 2) {
        int partner = warp + 2;
        float mp0 = smem.red.m[partner][g], mp1 = smem.red.m[partner][g + 8];
        float lp0 = smem.red.l[partner][g], lp1 = smem.red.l[partner][g + 8];
        float nm0 = fmaxf(m0, mp0), nm1 = fmaxf(m1, mp1);
        float a0 = isinf(m0) ? 0.f : exp2f(m0 - nm0), b0 = isinf(mp0) ? 0.f : exp2f(mp0 - nm0);
        float a1 = isinf(m1) ? 0.f : exp2f(m1 - nm1), b1 = isinf(mp1) ? 0.f : exp2f(mp1 - nm1);
        m0 = nm0;
        l0 = l0 * a0 + lp0 * b0;
        m1 = nm1;
        l1 = l1 * a1 + lp1 * b1;
        if (t == 0) {
            smem.red.m[warp][g] = m0;
            smem.red.m[warp][g + 8] = m1;
            smem.red.l[warp][g] = l0;
            smem.red.l[warp][g + 8] = l1;
        }
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            int col = d * 8 + 2 * t;
            smem.red.o[warp][g][col] = oAcc[d][0] * a0 + smem.red.o[warp][g][col] * b0;
            smem.red.o[warp][g][col + 1] = oAcc[d][1] * a0 + smem.red.o[warp][g][col + 1] * b0;
            smem.red.o[warp][g + 8][col] = oAcc[d][2] * a1 + smem.red.o[warp][g + 8][col] * b1;
            smem.red.o[warp][g + 8][col + 1] = oAcc[d][3] * a1 + smem.red.o[warp][g + 8][col + 1] * b1;
        }
    }
    __syncthreads();

    const size_t pairSplitBase = size_t(pairIdx) * numSplits + splitIdx;
    for (int hi = 0; hi < 4; ++hi) {
        int h = warp * 4 + hi;
        float mw0 = smem.red.m[0][h], mw1 = smem.red.m[1][h];
        float mMax = fmaxf(mw0, mw1);
        float e0 = isinf(mw0) ? 0.f : exp2f(mw0 - mMax);
        float e1 = isinf(mw1) ? 0.f : exp2f(mw1 - mMax);
        float lSum = smem.red.l[0][h] * e0 + smem.red.l[1][h] * e1;
        float4 v0 = *reinterpret_cast<const float4 *>(&smem.red.o[0][h][lane * 4]);
        float4 v1 = *reinterpret_cast<const float4 *>(&smem.red.o[1][h][lane * 4]);
        float4 ov = {v0.x * e0 + v1.x * e1, v0.y * e0 + v1.y * e1, v0.z * e0 + v1.z * e1,
                     v0.w * e0 + v1.w * e1};

        if (numSplits == 1) {
            storeHead<FUSE_FP8_QUANT>(qkv, outBf16, mirror, outFp8, outScales, qkvStride, gateOffset, qHeadBase,
                                      qHeads, batch, b, h, ov, lSum);
        } else {
            if (lane == 0)
                partialML[pairSplitBase * 16 + h] = {mMax, lSum};
            *reinterpret_cast<float4 *>(partialO + (pairSplitBase * 16 + h) * 128 + lane * 4) = ov;
        }
    }
#ifdef FASTMUSE_SM75
    // Splits are read by a separate kernel, no device-wide last-CTA fence.
    return;
#else
    if (numSplits == 1)
        return;

    __threadfence();
    __syncthreads();
    __shared__ bool isLast;
    if (threadIdx.x == 0) {
        int prev = atomicAdd(&doneCnt[pairIdx], 1);
        isLast = (prev == numSplits - 1);
        if (isLast)
            doneCnt[pairIdx] = 0;
    }
    __syncthreads();
    if (!isLast)
        return;

    const size_t pairBase = size_t(pairIdx) * numSplits;
    for (int hi = 0; hi < 4; ++hi) {
        int h = warp * 4 + hi;
        float mMax = -INFINITY;
        for (int s = 0; s < numSplits; ++s)
            mMax = fmaxf(mMax, partialML[(pairBase + s) * 16 + h].x);
        float lTot = 0.0f;
        float4 oTot = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < numSplits; ++s) {
            float2 ml = partialML[(pairBase + s) * 16 + h];
            if (isinf(ml.x) || ml.y == 0.0f)
                continue;
            float w = exp2f(ml.x - mMax);
            lTot += ml.y * w;
            float4 os =
                *reinterpret_cast<const float4 *>(partialO + ((pairBase + s) * 16 + h) * 128 + lane * 4);
            oTot.x = fmaf(os.x, w, oTot.x);
            oTot.y = fmaf(os.y, w, oTot.y);
            oTot.z = fmaf(os.z, w, oTot.z);
            oTot.w = fmaf(os.w, w, oTot.w);
        }
        storeHead<FUSE_FP8_QUANT>(qkv, outBf16, mirror, outFp8, outScales, qkvStride, gateOffset, qHeadBase,
                                  qHeads, batch, b, h, oTot, lTot);
    }
#endif
}

#endif
#ifdef FASTMUSE_SM75
template <int numSplits, int Heads>
__global__ void mergeAttention(const B *qkv, B *outBf16, B *mirror, const float *partialO,
                               const float2 *partialML, int batch) {
    const int lane = threadIdx.x & 31;
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int pairIdx = i / 16, b = pairIdx / Heads, h = i % 16, qHeadBase = (pairIdx % Heads) * 16;
    const size_t pairBase = size_t(pairIdx) * numSplits;
    {
        float mMax = -INFINITY;
        for (int s = 0; s < numSplits; ++s)
            mMax = fmaxf(mMax, partialML[(pairBase + s) * 16 + h].x);
        float lTot = 0.0f;
        float4 oTot = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < numSplits; ++s) {
            float2 ml = partialML[(pairBase + s) * 16 + h];
            if (isinf(ml.x) || ml.y == 0.0f)
                continue;
            float w = exp2f(ml.x - mMax);
            lTot += ml.y * w;
            float4 os =
                *reinterpret_cast<const float4 *>(partialO + ((pairBase + s) * 16 + h) * 128 + lane * 4);
            oTot.x = fmaf(os.x, w, oTot.x);
            oTot.y = fmaf(os.y, w, oTot.y);
            oTot.z = fmaf(os.z, w, oTot.z);
            oTot.w = fmaf(os.w, w, oTot.w);
        }
        storeHead<false>(qkv, outBf16, mirror, nullptr, nullptr, Heads * (Packed / 2), Heads * (Q / 2 + KV),
                         qHeadBase, 16 * Heads, batch, b, h, oTot, lTot);
    }
}
#endif

#if FASTMUSE_SM != 70
#ifdef FASTMUSE_SM75
// Share a KV tile between two prefill rows on SM75 TP2.
// Global layers pair (2k, 2k+1) with kvStart0==kvStart1==0; local sliding-window layers pair
// (grp*128+i, grp*128+i+64) so kvStart1-kvStart0 is 0 or 64 (a full 4-warp stride = 4 tiles).
// Each warp executes the exact same tile=warp, warp+4,... order and 4-warp tree reduction as
// groupedAttention. Unrelated rows fall back to independent tiles.
template <bool LocalPair64>
__global__ __launch_bounds__(128, 2) void groupedAttentionPrefill2(
    const __nv_bfloat16 *__restrict__ qkv, const __nv_bfloat16 *__restrict__ pagedK,
    const __nv_bfloat16 *__restrict__ pagedV, const Row *rows, int capacity,
    __nv_bfloat16 *__restrict__ outBf16, __nv_bfloat16 *__restrict__ mirror, int batch, int windowLeft,
    float scale, bool halfOutput = true) {
    constexpr int qkvStride = Packed / 2, gateOffset = Q / 2 + KV;
    int b0, b1;
    if constexpr (LocalPair64) {
        int grp = blockIdx.x >> 6;
        int idx = blockIdx.x & 63;
        b0 = grp * 128 + idx;
        b1 = b0 + 64;
    } else {
        b0 = blockIdx.x * 2;
        b1 = b0 + 1;
    }
    if (b0 >= batch)
        return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int vRow = lane & 15;

    const Row r0 = rows[b0];
    const int kvLen0 = r0.pos + 1;
    const int kvStart0 = LocalPair64 ? max(0, kvLen0 - 1 - windowLeft) : 0;
    const int totalTiles0 = (max(0, kvLen0 - kvStart0) + 15) >> 4;

    const bool hasB1 = (b1 < batch);
    const Row r1 = hasB1 ? rows[b1] : r0;
    const int kvLen1 = hasB1 ? (r1.pos + 1) : 0;
    const int kvStart1 = (hasB1 && LocalPair64) ? max(0, kvLen1 - 1 - windowLeft) : 0;
    const int totalTiles1 = hasB1 ? ((max(0, kvLen1 - kvStart1) + 15) >> 4) : 0;

    const int diff = kvStart1 - kvStart0;
    const int shiftTiles = diff >> 4;
    const bool shared = hasB1 && (r0.slot == r1.slot) && (diff >= 0) && (diff <= capacity) &&
                        ((diff & 63) == 0) && (shiftTiles <= totalTiles0);

    __shared__ union {
        __nv_bfloat16 vTile[4][16][136];
        struct {
            float o[2][16][136];
            float m[4][16];
            float l[4][16];
        } red;
    } smem;

    const float scaleLog2 = scale * 1.4426950408889634f;

    auto loadQ = [&](int b, uint32_t qReg[8][4]) {
        const __nv_bfloat16 *qRow0 = qkv + size_t(b) * qkvStride + size_t(g) * 128;
        const __nv_bfloat16 *qRow1 = qkv + size_t(b) * qkvStride + size_t(g + 8) * 128;
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int kOff = kh * 64 + t * 16, idx = kh * 4;
            uint4 q0a = *reinterpret_cast<const uint4 *>(qRow0 + kOff);
            uint4 q0b = *reinterpret_cast<const uint4 *>(qRow0 + kOff + 8);
            uint4 q1a = *reinterpret_cast<const uint4 *>(qRow1 + kOff);
            uint4 q1b = *reinterpret_cast<const uint4 *>(qRow1 + kOff + 8);
            qReg[idx + 0][0] = q0a.x;
            qReg[idx + 0][1] = q1a.x;
            qReg[idx + 0][2] = q0a.y;
            qReg[idx + 0][3] = q1a.y;
            qReg[idx + 1][0] = q0a.z;
            qReg[idx + 1][1] = q1a.z;
            qReg[idx + 1][2] = q0a.w;
            qReg[idx + 1][3] = q1a.w;
            qReg[idx + 2][0] = q0b.x;
            qReg[idx + 2][1] = q1b.x;
            qReg[idx + 2][2] = q0b.y;
            qReg[idx + 2][3] = q1b.y;
            qReg[idx + 3][0] = q0b.z;
            qReg[idx + 3][1] = q1b.z;
            qReg[idx + 3][2] = q0b.w;
            qReg[idx + 3][3] = q1b.w;
        }
    };

    auto reduceAndStore = [&](int b, float m0, float m1, float l0, float l1, float oAcc[16][4]) {
        __syncthreads();
        if (t == 0) {
            smem.red.m[warp][g] = m0;
            smem.red.m[warp][g + 8] = m1;
            smem.red.l[warp][g] = l0;
            smem.red.l[warp][g + 8] = l1;
        }
        if (warp >= 2) {
            int slot = warp - 2;
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                int col = d * 8 + 2 * t;
                smem.red.o[slot][g][col] = oAcc[d][0];
                smem.red.o[slot][g][col + 1] = oAcc[d][1];
                smem.red.o[slot][g + 8][col] = oAcc[d][2];
                smem.red.o[slot][g + 8][col + 1] = oAcc[d][3];
            }
        }
        __syncthreads();
        if (warp < 2) {
            int partner = warp + 2;
            float mp0 = smem.red.m[partner][g], mp1 = smem.red.m[partner][g + 8];
            float lp0 = smem.red.l[partner][g], lp1 = smem.red.l[partner][g + 8];
            float nm0 = fmaxf(m0, mp0), nm1 = fmaxf(m1, mp1);
            float a0 = isinf(m0) ? 0.f : exp2f(m0 - nm0), bb0 = isinf(mp0) ? 0.f : exp2f(mp0 - nm0);
            float a1 = isinf(m1) ? 0.f : exp2f(m1 - nm1), bb1 = isinf(mp1) ? 0.f : exp2f(mp1 - nm1);
            m0 = nm0;
            l0 = l0 * a0 + lp0 * bb0;
            m1 = nm1;
            l1 = l1 * a1 + lp1 * bb1;
            if (t == 0) {
                smem.red.m[warp][g] = m0;
                smem.red.m[warp][g + 8] = m1;
                smem.red.l[warp][g] = l0;
                smem.red.l[warp][g + 8] = l1;
            }
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                int col = d * 8 + 2 * t;
                smem.red.o[warp][g][col] = oAcc[d][0] * a0 + smem.red.o[warp][g][col] * bb0;
                smem.red.o[warp][g][col + 1] = oAcc[d][1] * a0 + smem.red.o[warp][g][col + 1] * bb0;
                smem.red.o[warp][g + 8][col] = oAcc[d][2] * a1 + smem.red.o[warp][g + 8][col] * bb1;
                smem.red.o[warp][g + 8][col + 1] = oAcc[d][3] * a1 + smem.red.o[warp][g + 8][col + 1] * bb1;
            }
        }
        __syncthreads();
        for (int hi = 0; hi < 4; ++hi) {
            int h = warp * 4 + hi;
            float mw0 = smem.red.m[0][h], mw1 = smem.red.m[1][h];
            float mMax = fmaxf(mw0, mw1);
            float e0 = isinf(mw0) ? 0.f : exp2f(mw0 - mMax);
            float e1 = isinf(mw1) ? 0.f : exp2f(mw1 - mMax);
            float lSum = smem.red.l[0][h] * e0 + smem.red.l[1][h] * e1;
            float4 v0 = *reinterpret_cast<const float4 *>(&smem.red.o[0][h][lane * 4]);
            float4 v1 = *reinterpret_cast<const float4 *>(&smem.red.o[1][h][lane * 4]);
            float4 ov = {v0.x * e0 + v1.x * e1, v0.y * e0 + v1.y * e1, v0.z * e0 + v1.z * e1,
                         v0.w * e0 + v1.w * e1};
            storeHead<false>(qkv, outBf16, mirror, nullptr, nullptr, qkvStride, gateOffset, 0, 16, batch, b, h,
                             ov, lSum, halfOutput);
        }
    };

    if (shared) {
        const int endTile = max(totalTiles0, (LocalPair64 ? shiftTiles : 0) + totalTiles1);
        const int maxKvLen = max(kvLen0, kvLen1);
        const size_t slotOffset = size_t(r0.slot) * capacity;
        const int ringStart = LocalPair64 ? (kvStart0 % capacity) : 0;
        auto getKvOffset = [&](int tok) -> size_t {
            if constexpr (!LocalPair64) {
                int rel = tok;
                if (rel >= capacity)
                    rel -= capacity;
                return (slotOffset + rel) * 128;
            } else {
                int rel = tok - kvStart0 + ringStart;
                if (rel >= capacity)
                    rel -= capacity;
                if (rel >= capacity)
                    rel -= capacity;
                return (slotOffset + rel) * 128;
            }
        };

        float m0_0 = -INFINITY, m1_0 = -INFINITY, l0_0 = 0.f, l1_0 = 0.f;
        float m0_1 = -INFINITY, m1_1 = -INFINITY, l0_1 = 0.f, l1_1 = 0.f;
        float oAcc0[16][4] = {}, oAcc1[16][4] = {};

        if (warp < endTile) {
            uint32_t qReg0[8][4], qReg1[8][4];
            loadQ(b0, qReg0);
            loadQ(b1, qReg1);

            for (int tile = warp; tile < endTile; tile += 4) {
                const int baseTok = (LocalPair64 ? kvStart0 : 0) + tile * 16;
                const bool do0 = (tile < totalTiles0);
                const bool do1 = LocalPair64 ? ((tile >= shiftTiles) && (tile < shiftTiles + totalTiles1))
                                             : (tile < totalTiles1);
                float sA0[4] = {}, sB0[4] = {}, sA1[4] = {}, sB1[4] = {};
                size_t offA = getKvOffset(min(baseTok + g, maxKvLen - 1));
                size_t offB = getKvOffset(min(baseTok + 8 + g, maxKvLen - 1));
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    int kOff = kh * 64 + t * 16, idx = kh * 4;
                    uint4 k0a = __ldg(reinterpret_cast<const uint4 *>(pagedK + offA + kOff));
                    uint4 k0b = __ldg(reinterpret_cast<const uint4 *>(pagedK + offA + kOff + 8));
                    MuseAttnMmaBf16F32(sA0, qReg0[idx + 0], k0a.x, k0a.y);
                    MuseAttnMmaBf16F32(sA0, qReg0[idx + 1], k0a.z, k0a.w);
                    MuseAttnMmaBf16F32(sA0, qReg0[idx + 2], k0b.x, k0b.y);
                    MuseAttnMmaBf16F32(sA0, qReg0[idx + 3], k0b.z, k0b.w);
                    MuseAttnMmaBf16F32(sA1, qReg1[idx + 0], k0a.x, k0a.y);
                    MuseAttnMmaBf16F32(sA1, qReg1[idx + 1], k0a.z, k0a.w);
                    MuseAttnMmaBf16F32(sA1, qReg1[idx + 2], k0b.x, k0b.y);
                    MuseAttnMmaBf16F32(sA1, qReg1[idx + 3], k0b.z, k0b.w);

                    uint4 k1a = __ldg(reinterpret_cast<const uint4 *>(pagedK + offB + kOff));
                    uint4 k1b = __ldg(reinterpret_cast<const uint4 *>(pagedK + offB + kOff + 8));
                    MuseAttnMmaBf16F32(sB0, qReg0[idx + 0], k1a.x, k1a.y);
                    MuseAttnMmaBf16F32(sB0, qReg0[idx + 1], k1a.z, k1a.w);
                    MuseAttnMmaBf16F32(sB0, qReg0[idx + 2], k1b.x, k1b.y);
                    MuseAttnMmaBf16F32(sB0, qReg0[idx + 3], k1b.z, k1b.w);
                    MuseAttnMmaBf16F32(sB1, qReg1[idx + 0], k1a.x, k1a.y);
                    MuseAttnMmaBf16F32(sB1, qReg1[idx + 1], k1a.z, k1a.w);
                    MuseAttnMmaBf16F32(sB1, qReg1[idx + 2], k1b.x, k1b.y);
                    MuseAttnMmaBf16F32(sB1, qReg1[idx + 3], k1b.z, k1b.w);
                }
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    int v = c * 2 + (lane >> 4), col = (lane & 15) * 8;
                    size_t pos = getKvOffset(min(baseTok + v, maxKvLen - 1));
                    *reinterpret_cast<uint4 *>(&smem.vTile[warp][v][col]) =
                        __ldg(reinterpret_cast<const uint4 *>(pagedV + pos + col));
                }

                auto softmaxStep = [&](float sA[4], float sB[4], int kvLen, float &m0, float &m1, float &l0,
                                       float &l1, float oAcc[16][4], uint32_t pFrag[4]) {
                    if (baseTok + 2 * t >= kvLen) {
                        sA[0] = -INFINITY;
                        sA[2] = -INFINITY;
                    }
                    if (baseTok + 2 * t + 1 >= kvLen) {
                        sA[1] = -INFINITY;
                        sA[3] = -INFINITY;
                    }
                    if (baseTok + 8 + 2 * t >= kvLen) {
                        sB[0] = -INFINITY;
                        sB[2] = -INFINITY;
                    }
                    if (baseTok + 8 + 2 * t + 1 >= kvLen) {
                        sB[1] = -INFINITY;
                        sB[3] = -INFINITY;
                    }
                    float rMax0 = fmaxf(fmaxf(sA[0], sA[1]), fmaxf(sB[0], sB[1]));
                    float rMax1 = fmaxf(fmaxf(sA[2], sA[3]), fmaxf(sB[2], sB[3]));
                    rMax0 = fmaxf(rMax0, __shfl_xor_sync(0xffffffffu, rMax0, 1));
                    rMax0 = fmaxf(rMax0, __shfl_xor_sync(0xffffffffu, rMax0, 2));
                    rMax1 = fmaxf(rMax1, __shfl_xor_sync(0xffffffffu, rMax1, 1));
                    rMax1 = fmaxf(rMax1, __shfl_xor_sync(0xffffffffu, rMax1, 2));
                    float newM0 = fmaxf(m0, rMax0 * scaleLog2), newM1 = fmaxf(m1, rMax1 * scaleLog2);
                    float alpha0 = exp2f(m0 - newM0), alpha1 = exp2f(m1 - newM1);
                    float pA0 = exp2f(sA[0] * scaleLog2 - newM0), pA1 = exp2f(sA[1] * scaleLog2 - newM0);
                    float pB0 = exp2f(sB[0] * scaleLog2 - newM0), pB1 = exp2f(sB[1] * scaleLog2 - newM0);
                    float pA2 = exp2f(sA[2] * scaleLog2 - newM1), pA3 = exp2f(sA[3] * scaleLog2 - newM1);
                    float pB2 = exp2f(sB[2] * scaleLog2 - newM1), pB3 = exp2f(sB[3] * scaleLog2 - newM1);
                    float rowL0 = (pA0 + pA1) + (pB0 + pB1), rowL1 = (pA2 + pA3) + (pB2 + pB3);
                    rowL0 += __shfl_xor_sync(0xffffffffu, rowL0, 1);
                    rowL0 += __shfl_xor_sync(0xffffffffu, rowL0, 2);
                    rowL1 += __shfl_xor_sync(0xffffffffu, rowL1, 1);
                    rowL1 += __shfl_xor_sync(0xffffffffu, rowL1, 2);
                    l0 = __fmul_rn(l0, alpha0) + rowL0;
                    l1 = __fmul_rn(l1, alpha1) + rowL1;
                    m0 = newM0;
                    m1 = newM1;
#pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        oAcc[d][0] *= alpha0;
                        oAcc[d][1] *= alpha0;
                        oAcc[d][2] *= alpha1;
                        oAcc[d][3] *= alpha1;
                    }
                    pFrag[0] = MuseAttnPackBf16x2(pA0, pA1);
                    pFrag[1] = MuseAttnPackBf16x2(pA2, pA3);
                    pFrag[2] = MuseAttnPackBf16x2(pB0, pB1);
                    pFrag[3] = MuseAttnPackBf16x2(pB2, pB3);
                };

                uint32_t pFrag0[4] = {}, pFrag1[4] = {};
                if (do0)
                    softmaxStep(sA0, sB0, kvLen0, m0_0, m1_0, l0_0, l1_0, oAcc0, pFrag0);
                if (do1)
                    softmaxStep(sA1, sB1, kvLen1, m0_1, m1_1, l0_1, l1_1, oAcc1, pFrag1);
                __syncwarp();
#pragma unroll
                for (int d = 0; d < 16; d += 2) {
                    uint32_t sAddr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&smem.vTile[warp][vRow][(d + (lane >> 4)) * 8]));
                    uint32_t vb0, vb1, vb2, vb3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 {%0, %1, %2, %3}, [%4];"
                                 : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3)
                                 : "r"(sAddr));
                    if (do0) {
                        MuseAttnMmaBf16F32(oAcc0[d], pFrag0, vb0, vb1);
                        MuseAttnMmaBf16F32(oAcc0[d + 1], pFrag0, vb2, vb3);
                    }
                    if (do1) {
                        MuseAttnMmaBf16F32(oAcc1[d], pFrag1, vb0, vb1);
                        MuseAttnMmaBf16F32(oAcc1[d + 1], pFrag1, vb2, vb3);
                    }
                }
                __syncwarp();
            }
        }
        reduceAndStore(b0, m0_0, m1_0, l0_0, l1_0, oAcc0);
        reduceAndStore(b1, m0_1, m1_1, l0_1, l1_1, oAcc1);
        return;
    }

    for (int pass = 0; pass < (hasB1 ? 2 : 1); ++pass) {
        if (pass)
            __syncthreads();
        int b = pass ? b1 : b0;
        Row r = pass ? r1 : r0;
        int kvLen = pass ? kvLen1 : kvLen0;
        int kvStart = pass ? kvStart1 : kvStart0;
        int totalTiles = pass ? totalTiles1 : totalTiles0;
        size_t slotOffset = size_t(r.slot) * capacity;
        int ringStart = kvStart % capacity;
        auto getKvOffset = [&](int tok) -> size_t {
            int rel = tok - kvStart + ringStart;
            if (rel >= capacity)
                rel -= capacity;
            return (slotOffset + rel) * 128;
        };
        float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
        float oAcc[16][4] = {};
        if (warp < totalTiles) {
            uint32_t qReg[8][4];
            loadQ(b, qReg);
            for (int tile = warp; tile < totalTiles; tile += 4) {
                int baseTok = kvStart + tile * 16;
                float sA[4] = {}, sB[4] = {};
                size_t offA = getKvOffset(min(baseTok + g, kvLen - 1));
                size_t offB = getKvOffset(min(baseTok + 8 + g, kvLen - 1));
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    int kOff = kh * 64 + t * 16, idx = kh * 4;
                    uint4 k0a = __ldg(reinterpret_cast<const uint4 *>(pagedK + offA + kOff));
                    uint4 k0b = __ldg(reinterpret_cast<const uint4 *>(pagedK + offA + kOff + 8));
                    MuseAttnMmaBf16F32(sA, qReg[idx + 0], k0a.x, k0a.y);
                    MuseAttnMmaBf16F32(sA, qReg[idx + 1], k0a.z, k0a.w);
                    MuseAttnMmaBf16F32(sA, qReg[idx + 2], k0b.x, k0b.y);
                    MuseAttnMmaBf16F32(sA, qReg[idx + 3], k0b.z, k0b.w);
                    uint4 k1a = __ldg(reinterpret_cast<const uint4 *>(pagedK + offB + kOff));
                    uint4 k1b = __ldg(reinterpret_cast<const uint4 *>(pagedK + offB + kOff + 8));
                    MuseAttnMmaBf16F32(sB, qReg[idx + 0], k1a.x, k1a.y);
                    MuseAttnMmaBf16F32(sB, qReg[idx + 1], k1a.z, k1a.w);
                    MuseAttnMmaBf16F32(sB, qReg[idx + 2], k1b.x, k1b.y);
                    MuseAttnMmaBf16F32(sB, qReg[idx + 3], k1b.z, k1b.w);
                }
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    int v = c * 2 + (lane >> 4), col = (lane & 15) * 8;
                    size_t pos = getKvOffset(min(baseTok + v, kvLen - 1));
                    *reinterpret_cast<uint4 *>(&smem.vTile[warp][v][col]) =
                        __ldg(reinterpret_cast<const uint4 *>(pagedV + pos + col));
                }
                if (baseTok + 2 * t >= kvLen) {
                    sA[0] = -INFINITY;
                    sA[2] = -INFINITY;
                }
                if (baseTok + 2 * t + 1 >= kvLen) {
                    sA[1] = -INFINITY;
                    sA[3] = -INFINITY;
                }
                if (baseTok + 8 + 2 * t >= kvLen) {
                    sB[0] = -INFINITY;
                    sB[2] = -INFINITY;
                }
                if (baseTok + 8 + 2 * t + 1 >= kvLen) {
                    sB[1] = -INFINITY;
                    sB[3] = -INFINITY;
                }
                float rMax0 = fmaxf(fmaxf(sA[0], sA[1]), fmaxf(sB[0], sB[1]));
                float rMax1 = fmaxf(fmaxf(sA[2], sA[3]), fmaxf(sB[2], sB[3]));
                rMax0 = fmaxf(rMax0, __shfl_xor_sync(0xffffffffu, rMax0, 1));
                rMax0 = fmaxf(rMax0, __shfl_xor_sync(0xffffffffu, rMax0, 2));
                rMax1 = fmaxf(rMax1, __shfl_xor_sync(0xffffffffu, rMax1, 1));
                rMax1 = fmaxf(rMax1, __shfl_xor_sync(0xffffffffu, rMax1, 2));
                float newM0 = fmaxf(m0, rMax0 * scaleLog2), newM1 = fmaxf(m1, rMax1 * scaleLog2);
                float alpha0 = exp2f(m0 - newM0), alpha1 = exp2f(m1 - newM1);
                float pA0 = exp2f(sA[0] * scaleLog2 - newM0), pA1 = exp2f(sA[1] * scaleLog2 - newM0);
                float pB0 = exp2f(sB[0] * scaleLog2 - newM0), pB1 = exp2f(sB[1] * scaleLog2 - newM0);
                float pA2 = exp2f(sA[2] * scaleLog2 - newM1), pA3 = exp2f(sA[3] * scaleLog2 - newM1);
                float pB2 = exp2f(sB[2] * scaleLog2 - newM1), pB3 = exp2f(sB[3] * scaleLog2 - newM1);
                float rowL0 = (pA0 + pA1) + (pB0 + pB1), rowL1 = (pA2 + pA3) + (pB2 + pB3);
                rowL0 += __shfl_xor_sync(0xffffffffu, rowL0, 1);
                rowL0 += __shfl_xor_sync(0xffffffffu, rowL0, 2);
                rowL1 += __shfl_xor_sync(0xffffffffu, rowL1, 1);
                rowL1 += __shfl_xor_sync(0xffffffffu, rowL1, 2);
                l0 = __fmul_rn(l0, alpha0) + rowL0;
                l1 = __fmul_rn(l1, alpha1) + rowL1;
                m0 = newM0;
                m1 = newM1;
#pragma unroll
                for (int d = 0; d < 16; ++d) {
                    oAcc[d][0] *= alpha0;
                    oAcc[d][1] *= alpha0;
                    oAcc[d][2] *= alpha1;
                    oAcc[d][3] *= alpha1;
                }
                __syncwarp();
                uint32_t pFrag[4] = {MuseAttnPackBf16x2(pA0, pA1), MuseAttnPackBf16x2(pA2, pA3),
                                     MuseAttnPackBf16x2(pB0, pB1), MuseAttnPackBf16x2(pB2, pB3)};
#pragma unroll
                for (int d = 0; d < 16; d += 2) {
                    uint32_t sAddr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&smem.vTile[warp][vRow][(d + (lane >> 4)) * 8]));
                    uint32_t vb0, vb1, vb2, vb3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 {%0, %1, %2, %3}, [%4];"
                                 : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3)
                                 : "r"(sAddr));
                    MuseAttnMmaBf16F32(oAcc[d], pFrag, vb0, vb1);
                    MuseAttnMmaBf16F32(oAcc[d + 1], pFrag, vb2, vb3);
                }
                __syncwarp();
            }
        }
        reduceAndStore(b, m0, m1, l0, l1, oAcc);
    }
}
#endif
#endif
