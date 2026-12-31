#pragma once
#include "core.h"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != FASTMUSE_SM * 10
#error "Unexpected CUDA architecture for this FastMuse build"
#endif

#ifdef FASTMUSE_SM75
#include <cuda_fp16.h>
#endif

namespace fastmuse {
// Only target rows may refer to vision features. The draft takes one anchor
// per chain and fills its remaining positions with masks.
__device__ inline bool copyFeature(const Row &row, B *out, const B *features, int limit) {
    if (row.feature < 0)
        return false;
    const auto *src = features + (size_t(row.slot) * limit + row.feature) * H;
    for (int i = threadIdx.x; i < H / 8; i += blockDim.x)
        reinterpret_cast<uint4 *>(out)[i] = reinterpret_cast<const uint4 *>(src)[i];
    return true;
}

#if FASTMUSE_SM >= 80
__device__ __forceinline__ void mmaBF16(float4 &d, unsigned a, unsigned b, unsigned c, unsigned e, unsigned x,
                                        unsigned y) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a), "r"(b), "r"(c), "r"(e), "r"(x), "r"(y));
}

// Pack 8x32 activation tiles for GGUF and NVFP4 projections.
// Q4_K minima multiply the sum of the original activations in each group.
// Computing each sum once avoids duplicating the correction across channels.
template <bool Pack, bool WithSum>
__global__ void arrangeActivation(const B *x, B *dest, float *sums, int m, int k) {
    int row = blockIdx.y * 8 + threadIdx.x / 32;
    int g = blockIdx.x * 8 + (threadIdx.x % 32) / 4;
    alignas(16) B v[8];
    int base = min(row, m - 1) * k + g * 32 + threadIdx.x % 4 * 8;
    *reinterpret_cast<uint4 *>(v) = *reinterpret_cast<const uint4 *>(x + base);
    int idx = (blockIdx.y * (k / 32) + g) * 8 + threadIdx.x / 32;
    if constexpr (Pack)
        reinterpret_cast<uint4 *>(dest)[idx * 4 + threadIdx.x % 4] = *reinterpret_cast<uint4 *>(v);
    if constexpr (!WithSum)
        return;
    float s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        s += float(v[i]);
    s += __shfl_xor_sync(0xffffffff, s, 1);
    s += __shfl_xor_sync(0xffffffff, s, 2);
    if (threadIdx.x % 4 == 0)
        sums[idx] = s;
}

#endif
#if FASTMUSE_SM >= 75
// Each warp accumulates part of a 16-channel tile for R groups of
// eight tokens. Sum in warp order and mask the last partial row group.
template <int W, int R, class Store>
__device__ __forceinline__ void finishMma(float4 (&acc)[R], int rows, Store put) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __shared__ float4 partial[R][W][32];
#pragma unroll
    for (int t = 0; t < R; t++)
        partial[t][warp][lane] = acc[t];
    __syncthreads();
    for (int t = warp; t < R; t += W) {
        float4 d = partial[t][0][lane];
#pragma unroll
        for (int w = 1; w < W; ++w) {
            auto v = partial[t][w][lane];
            d.x += v.x;
            d.y += v.y;
            d.z += v.z;
            d.w += v.w;
        }
        int row = (blockIdx.y * R + t) * 8 + 2 * (lane % 4);
        int col = blockIdx.x * 16 + lane / 4;
        if (row < rows) {
            put(row, col, d.x);
            put(row, col + 8, d.z);
        }
        if (row + 1 < rows) {
            put(row + 1, col, d.y);
            put(row + 1, col + 8, d.w);
        }
    }
}
#endif
__device__ __forceinline__ const B *embeddingRow(const B *table, const B *other, int id) {
    if (other && id >= Vocab / 2)
        return other + size_t(id - Vocab / 2) * H;
    return table + size_t(id) * H;
}
// Round-to-nearest-even IEEE-754 BF16 <-> FP32 bit conversions.
__device__ __forceinline__ float bf16ToFloatFast(uint16_t u) {
    return __uint_as_float(uint32_t(u) << 16);
}
__device__ __forceinline__ float2 bf162ToFloat2Fast(unsigned pair) {
    return make_float2(__uint_as_float(pair << 16), __uint_as_float(pair & 0xffff0000u));
}
#ifdef FASTMUSE_SM75
__device__ __forceinline__ float2 bf162ToFloat2Fast(__nv_bfloat162 p) {
    return bf162ToFloat2Fast(*reinterpret_cast<const unsigned *>(&p));
}
__device__ __forceinline__ uint16_t floatToBf16BitsFast(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u)
        return 0x7fffu;
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
__device__ __forceinline__ float roundBf16Fast(float f) {
    return bf16ToFloatFast(floatToBf16BitsFast(f));
}
__device__ __forceinline__ __nv_bfloat162 floats2Bf162RnFast(float a, float b) {
    uint32_t packed = uint32_t(floatToBf16BitsFast(a)) | (uint32_t(floatToBf16BitsFast(b)) << 16);
    return *reinterpret_cast<const __nv_bfloat162 *>(&packed);
}
__device__ __forceinline__ void stGlobalCs2(void *p, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" ::"l"(p), "r"(v.x), "r"(v.y) : "memory");
}
__device__ __forceinline__ void stGlobalCs4(void *p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}
__device__ __forceinline__ unsigned halves(unsigned pair) {
    auto v = __float22half2_rn(bf162ToFloat2Fast(pair));
    return *reinterpret_cast<const unsigned *>(&v);
}
__device__ __forceinline__ uint4 bf16x8ToHalf(uint4 v) {
    return make_uint4(halves(v.x), halves(v.y), halves(v.z), halves(v.w));
}
__device__ __forceinline__ float fastExp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint32_t packHalf2(float a, float b) {
    __half2 h = __float22half2_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t *>(&h);
}

__device__ __forceinline__ void attentionMma(float d[4], uint32_t a0, uint32_t a1, uint32_t b) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b));
}
__device__ __forceinline__ void attentionPV(float lo[4], float hi[4], const uint32_t p[4],
                                           uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
    attentionMma(lo, p[0], p[1], b0);
    attentionMma(lo, p[2], p[3], b1);
    attentionMma(hi, p[0], p[1], b2);
    attentionMma(hi, p[2], p[3], b3);
}
#endif

// Streaming loads keep the activation working set hot while reading weights or KV.
__device__ __forceinline__ uint4 loadStreaming(const void *p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}
} // namespace fastmuse
