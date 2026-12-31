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

constexpr int DraftTop = 16;

// Each tested proposal consumes a draft draw and an independent acceptance draw.
// Untested positions and greedy tree branches consume no draws.
#ifdef __CUDACC__
__host__ __device__
#endif
inline double acceptanceDraw(uint64_t &state) {
    nextDraw(state);
    return nextDraw(state);
}

// Scores are the unnormalized weights actually used by the draft selector.
struct Proposal {
    const Result *items;
    double total;
#ifdef __CUDACC__
    __host__ __device__
#endif
    explicit Proposal(const Result *row) : items(row), total(0) {
        for (int i = 0; i < DraftTop; ++i)
            total += items[i].score;
    }
#ifdef __CUDACC__
    __host__ __device__
#endif
    double probability(int token) const {
        double w = 0;
        for (int i = 0; i < DraftTop; ++i)
            if (items[i].token == token)
                w += items[i].score;
        return w / total;
    }
#ifdef __CUDACC__
    __host__ __device__
#endif
    int draw(double u) const {
        double x = u * total;
        int last = 0;
        for (int i = 0; i < DraftTop; ++i) {
            if (items[i].score > 0)
                last = i;
            x -= items[i].score;
            if (x < 0)
                return items[i].token;
        }
        return items[last].token;
    }
};

int sample(Sampling &, Result *work, int n, int token = -1, const Result *draft = nullptr);
struct Device;
void sampleGpu(Device &, int first, int width, Sampling, const Result *chain = nullptr);
} // namespace fastmuse
