#pragma once
#include "core.h"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != FASTMUSE_SM * 10
#error "Unexpected CUDA architecture for this FastMuse build"
#endif

#ifdef FASTMUSE_SM75
#include <cuda_fp16.h>
#endif

namespace fastmuse {
#ifdef FASTMUSE_SM75
__device__ __forceinline__ unsigned halves(unsigned pair) {
    auto v = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&pair)));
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
