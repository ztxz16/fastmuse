#pragma once
#include "core.h"

namespace fastmuse::tree {
// Only internal verification rows have a feature below -1. Each set bit
// identifies a node on the path from the anchor to this row, excluding
// the anchor. Logical positions are used for RoPE even on sibling branches.
constexpr int Width = MaxLookahead + 1;
static_assert(Width <= 16);
__host__ __device__ inline unsigned path(const Row &row) {
    return row.feature < -1 ? unsigned(~row.feature) : 0;
}

#ifdef __CUDACC__
__device__ inline int location(const Row &row, int token) {
#if FASTMUSE_SM == 120
    unsigned mask = path(row);
    int depth = __popc(mask);
    int index = depth - (row.pos - token);
    if (index > 0)
        token += int(__fns(mask, 0, index)) - index;
#endif
    return token;
}
#endif

inline bool enabled(const Device &d, int width) {
    return FASTMUSE_SM == 120 && !d.peer && d.draft.pred && width >= 4 && width <= Width;
}

// A deterministic proposal consumes exactly one target draw. On a mismatch
// that draw is already distributed as the residual. Sibling branches must
// never advance the sampler or match children of a different prefix.
template <class Select>
inline int verify(const Row *nodes, int width, bool branching, Step &out, Select select) {
    int current = 0;
    out.count = 0;
    for (;;) {
        int token = select(current);
        out.ids[out.count++] = token;
        int next = current + 1;
        if (branching) {
            const unsigned parent = path(nodes[current]);
            while (next < width && (nodes[next].id != token || path(nodes[next]) != (parent | (1u << next))))
                ++next;
        } else if (next < width && nodes[next].id != token) {
            return current;
        }
        if (next == width)
            return current;
        current = next;
    }
}

struct Moves {
    struct Sequence {
        int slot, start, count;
        unsigned path;
    } seq[MaxBatch];
};
void compact(Device &d, const Moves &moves, int count);
} // namespace fastmuse::tree
