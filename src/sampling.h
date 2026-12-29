#pragma once
#include "fastmuse.h"

namespace fastmuse {
#ifdef __CUDACC__
__host__ __device__
#endif
inline double nextDraw(uint64_t &state) {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return double((state * 2685821657736338717ULL) >> 11) * 0x1p-53;
}

int sample(Sampling &, Result *, int);
struct Device;
void sampleGpu(Device &, int first, int width, Sampling);
} // namespace fastmuse
