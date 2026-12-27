#pragma once
#include "fastmuse.h"
#include <fastllm_runtime/draft_stats.h>
#include <algorithm>
#include <array>
#include <bit>

namespace fastmuse {
// Physical rows per sequence, including the anchor. The same indices address
// the graphs, their path recipes and the timing history, even at a short tail.
struct DraftWidths {
    static constexpr int capacity = 5;
    using Timings = std::array<double, capacity>;
    int rows[capacity]{1}, count = 1;
    bool startShort;
    DraftWidths(int limit, bool adaptive, bool shortStep = false)
        : startShort(adaptive && shortStep && limit > 2) {
        if (startShort)
            rows[count++] = 2;
        if (adaptive && limit > 4)
            rows[count++] = 4;
        if (adaptive && limit > 8)
            rows[count++] = 8;
        if (limit > 1)
            rows[count++] = limit;
    }
    int fitting(int remaining) const {
        int i = count - 1;
        while (i && rows[i] > remaining)
            --i;
        return i;
    }
};

// Request-local acceptance follows a slot through changes in batch size.
// Timing and imbalance are properties of the batch, indexed by graph width.
struct DraftHistory {
    using Stats = flrt::draft::Statistics;
    struct Costs {
        Stats::Cost time[DraftWidths::capacity]{};
        Stats::Cost imbalance[DraftWidths::capacity]{};

        void observe(const DraftWidths &w, int index, const Step *out, int batch, double ms) {
            time[index].Update(ms);
            if (!w.startShort || !index)
                return;
            // Uneven output lengths reduce throughput in closed batches.
            double total = 0, inverse = 0;
            for (int i = 0; i < batch; ++i) {
                total += out[i].count;
                inverse += 1. / out[i].count;
            }
            imbalance[index].Update(total * inverse / (batch * batch));
        }
    };
    // The same width can have different indices when the batch size changes.
    double missed[MaxLookahead + 1]{};
    static constexpr int probeInterval = 6;
    static constexpr double coldAcceptance = 0.70, minGain = 0.02;
    Stats::ContinuationEstimate positions[MaxLookahead]{};
    Stats::Estimate pooled;
    int round = 0, plain = 0;

    void reset() { *this = DraftHistory{}; }

    // DFlash launches one width for the whole batch. Sum the expected tokens
    // from each request, rather than mixing independent acceptance histories.
    static int choose(const DraftWidths &w, int last, const DraftWidths::Timings &warmMs,
                      const Costs &costs, const DraftHistory *slots, const Row *anchors, int batch) {
        if (!last)
            return 0;
        bool cold = true, probe = false;
        double tokens[DraftWidths::capacity]{};
        for (int lane = 0; lane < batch; ++lane) {
            const auto &h = slots[anchors[lane].slot];
            cold &= h.round == 0;
            probe |= h.plain >= probeInterval;
            const double prior = h.pooled.Predict(coldAcceptance);
            double survival = 1, emitted = 1;
            int pos = 0;
            for (int i = 0; i <= last; ++i) {
                while (pos < w.rows[i] - 1) {
                    survival *= h.positions[pos++].PredictAt(prior, h.round);
                    emitted += survival;
                }
                tokens[i] += std::max(1., emitted - h.missed[w.rows[i] - 1]);
            }
        }
        if (cold)
            return w.startShort ? 1 : std::min(last, w.fitting(8));

        double best = 0;
        int choice = 0;
        for (int i = 0; i <= last; ++i) {
            const double ms = costs.time[i].samples ? costs.time[i].value : warmMs[i];
            double score = tokens[i] / std::max(ms, 1e-6);
            if (w.startShort && costs.imbalance[i].samples)
                score /= costs.imbalance[i].value;
            if (score > best * (1 + minGain)) {
                best = score;
                choice = i;
            }
        }
        return !choice && probe ? 1 : choice;
    }

    // A shallow path can still need a late sibling. Estimate the extra
    // tokens lost if the same best-first tree had a smaller node budget.
    void observePath(const DraftWidths &w, int index, unsigned path) {
        int accepted = std::popcount(path);
        for (int i = 1; i < index; ++i) {
            int kept = std::popcount(path & ((1u << w.rows[i]) - 1));
            int lost = std::min(accepted, w.rows[i] - 1) - kept;
            auto &estimate = missed[w.rows[i] - 1];
            estimate += 0.10 * (lost - estimate);
        }
    }

    void observe(int width, const Step &out) {
        ++round;
        if (width == 1) {
            ++plain;
            return;
        }
        plain = 0;
        const int accepted = out.count - 1;
        for (int j = 0; j < accepted; ++j) {
            positions[j].UpdateAt(true, round);
            pooled.Update(true);
        }
        // A mismatch ends the trial. The remaining suffix was never tested.
        if (accepted < width - 1) {
            positions[accepted].UpdateAt(false, round);
            pooled.Update(false);
        }
    }
};
} // namespace fastmuse
