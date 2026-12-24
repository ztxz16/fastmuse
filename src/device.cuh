#pragma once
#include "core.h"

#if defined(__CUDA_ARCH__) && defined(FASTMUSE_SM75) && __CUDA_ARCH__ != 750
#error "The Turing backend requires SM75"
#elif defined(__CUDA_ARCH__) && !defined(FASTMUSE_SM75) && __CUDA_ARCH__ != 1200
#error "The blockwise FP8 backend requires SM120a"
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
