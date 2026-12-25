#pragma once
#include <cmath>

namespace fastmuse {
// DFlash2 adds a learned transition score after this optional transform.
// Scaling the unary score alone changes the winning candidate.
struct DraftLogits {
    float scale = 1.f, cap = 0.f;
#ifdef __CUDACC__
    __host__ __device__
#endif
    float operator()(float score) const {
        score *= scale;
        return cap > 0.f ? cap * tanhf(score / cap) : score;
    }
};
} // namespace fastmuse
