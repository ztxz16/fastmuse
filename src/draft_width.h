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

// DFlash proposes a whole block inside a graph. Choose before launching it,
// using only finished steps. All lanes in the batch use the same graph.
struct DraftHistory {
    using Stats = flrt::draft::Statistics;
    static constexpr int probeInterval = 6;
    static constexpr double coldAcceptance = 0.70, minGain = 0.02;
    Stats::Cost costs[DraftWidths::capacity]{};
    Stats::Cost imbalance[DraftWidths::capacity]{};
    double missed[DraftWidths::capacity]{};
    Stats::ContinuationEstimate positions[MaxLookahead]{};
    Stats::Estimate pooled;
    int round = 0, plain = 0;

    int choose(const DraftWidths &w, int last, const DraftWidths::Timings &warmMs) const {
        if (!last)
            return 0;
        if (!round)
            return w.startShort ? 1 : std::min(last, w.fitting(8));
        // A run of ordinary steps gives no new evidence about the draft.
        if (plain >= probeInterval)
            return 1;

        // Estimate E[emitted] = 1 + sum(P(accept first k)). A verified
        // mismatch ends the trial, and an untested suffix stays unknown.
        const double prior = pooled.Predict(coldAcceptance);
        double survival = 1, tokens = 1, best = 0;
        int choice = 0, pos = 0;
        for (int i = 0; i <= last; ++i) {
            while (pos < w.rows[i] - 1) {
                survival *= positions[pos++].PredictAt(prior, round);
                tokens += survival;
            }
            // The warm replay is a prior only. Use live wall time (including
            // sampling) as soon as we have a measurement for this shape.
            const double ms = costs[i].samples ? costs[i].value : warmMs[i];
            double score = std::max(1., tokens - missed[i]) / std::max(ms, 1e-6);
            if (w.startShort && imbalance[i].samples)
                score /= imbalance[i].value;
            if (score > best * (1 + minGain)) {
                best = score;
                choice = i;
            }
        }
        return choice;
    }

    // A shallow path can still need a late sibling. Estimate the extra
    // tokens lost if the same best-first tree had a smaller node budget.
    void observePath(const DraftWidths &w, int index, unsigned path) {
        int accepted = std::popcount(path);
        for (int i = 1; i < index; ++i) {
            int kept = std::popcount(path & ((1u << w.rows[i]) - 1));
            int lost = std::min(accepted, w.rows[i] - 1) - kept;
            missed[i] += 0.10 * (lost - missed[i]);
        }
    }

    void observe(const DraftWidths &w, int index, const Step *out, int batch, double ms) {
        const int width = w.rows[index];
        costs[index].Update(ms);
        ++round;
        if (width == 1) {
            ++plain;
            return;
        }
        plain = 0;
        // For a closed batch a few easy sequences can finish long before
        // the rest. Correct the mean yield toward the harmonic mean, which
        // accounts for the time each slot needs to generate the same length.
        double total = 0, inverse = 0;
        for (int i = 0; i < batch; ++i) {
            if (w.startShort) {
                total += out[i].count;
                inverse += 1. / out[i].count;
            }
            const int accepted = out[i].count - 1;
            for (int j = 0; j < accepted; ++j) {
                positions[j].UpdateAt(true, round);
                pooled.Update(true);
            }
            if (accepted < width - 1) {
                positions[accepted].UpdateAt(false, round);
                pooled.Update(false);
            }
        }
        if (w.startShort)
            imbalance[index].Update(total * inverse / (batch * batch));
    }
};
} // namespace fastmuse
