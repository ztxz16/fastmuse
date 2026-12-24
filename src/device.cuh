#pragma once
#include "core.h"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != FASTMUSE_SM * 10
#error "Unexpected CUDA architecture for this FastMuse build"
#endif

namespace fastmuse {
// Streaming loads keep the activation working set hot while reading weights or KV.
__device__ __forceinline__ uint4 loadStreaming(const void *p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}
} // namespace fastmuse
