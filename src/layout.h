#pragma once
#include "fastmuse.h"
#include <algorithm>

namespace fastmuse {
constexpr int H = 6656, Q = 4096, KV = 256, D = 128, F = 19968, L = 52, Packed = 2 * (Q + KV), Window = 2048;
constexpr int DraftLayers = 5, DraftKV = 1024, DraftQKV = Q + 2 * DraftKV, Rank = 256;
constexpr int Dynamic = 4 * (H / 16), Mask = 201818;
constexpr int VisionWidth = 1536, VisionMLP = 8960, VisionDepth = 50, Patch = 1176;
constexpr size_t VisionMaxMatrix = size_t(H) * Q;
// Split by output channels. The main rank also owns the text workspace.
// Keep both shards aligned to full 128-column tiles.
constexpr int VisionMlpMain = 3840, VisionOutMain = 640;
constexpr int VisionMlpPeer = VisionMLP - VisionMlpMain;
static_assert(VisionMlpMain % 128 == 0 && VisionMlpPeer % 128 == 0 && VisionOutMain % 128 == 0 &&
              (VisionWidth - VisionOutMain) % 128 == 0 && VisionMLP >= 5 * VisionWidth / 2);
constexpr int GlobalLayers = L / 4;
constexpr bool localLayer(int index) {
    return index % 4 != 3;
}

// Keep HTTP preallocation and Launch v1's host memory estimate in sync.
constexpr size_t httpClients(int batch) {
    return batch + 12;
}
// Allow UTF-8 and JSON escaping without reserving 16 MiB per short-context client.
constexpr size_t httpInputBytes(int context) {
    return std::max(size_t(1) << 20, size_t(context) * 16);
}

// Bound the number of cuBLASLt plans. Padded rows never enter attention or KV.
constexpr int bucket(int rows) {
    if (rows <= 4)
        return rows;
    int size = 8;
    while (size < rows)
        size *= 2;
    return size;
}

constexpr size_t BlasBytes = 32u << 20;
constexpr int draftTileRows(int k) {
    return int(BlasBytes / (2 * k + (k / 256) * sizeof(float))) / 32 * 32;
}
constexpr int DraftPanelMin = 65;
// A short final tile splits K across warps. Do not move a retained row
// between that reduction and the serial per-group prefill reduction.
constexpr bool draftPanelOnly(int rows) {
    auto wide = [rows](int k) { return (rows - 1) % draftTileRows(k) + 1 >= DraftPanelMin; };
    return wide(H * DraftLayers) && wide(H);
}

// Draft KV is projected independently from each target row. With forward-only
// appends, no future draft query needs more than the tail of each slot. The
// validated ends are inclusive. A zero run count keeps the entire batch.
template <class Emit> void draftSpans(int rows, const int *ends, int runs, Emit emit) {
    int first = 0, begin = 0;
    if (runs && draftPanelOnly(rows)) {
        for (int i = 0; i < runs; ++i) {
            int end = ends[i] + 1, tail = end - Window;
            if (tail > begin && (begin == first || draftPanelOnly(begin - first)) &&
                draftPanelOnly(rows - tail)) {
                if (first < begin)
                    emit(first, begin - first);
                first = tail;
            }
            begin = end;
        }
    }
    emit(first, rows - first);
}

// The CLI, HTTP prefix cache and FastLLM Hub must agree on the amount of history
// that survives a batched append. Depth excludes the anchor. Zero disables drafting.
struct Layout {
    int context, depth, outputs, rows, localKv, draftKv;
    int width(int active) const { return std::min({depth + 1, active <= 8 ? MaxLookahead + 1 : 8, context}); }
    Layout(int batch, int limit, int chunk, int lookahead, bool window = true)
        : context(limit), depth(lookahead) {
        // A shrinking batch can verify more rows after it drops to eight slots.
        outputs = std::max(std::min(8, batch) * width(1), batch * width(batch));
        rows = bucket(std::max(chunk, outputs));
        int ring = std::min(context, Window + rows);
        localKv = window ? ring : context;
        draftKv = depth ? ring : 0;
    }
    explicit Layout(const Config &c)
        : Layout(c.batch, c.context, c.chunk, c.draft ? c.lookahead : 0, c.window) {}
    bool reusable(int retained, int matched) const {
        // A rejected speculative suffix might already have wrapped the ring.
        int past = std::min(context, retained + depth);
        int cap = depth ? draftKv : localKv;
        return past <= cap || matched >= past - (cap - Window);
    }
};
} // namespace fastmuse
