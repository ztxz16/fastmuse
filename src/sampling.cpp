#include "sampling.h"
#include <algorithm>
#include <cmath>

namespace fastmuse {
// Draw from the temperature-scaled distribution, restricted in order by
// top-k then top-p. Scratch belongs to the engine, never to a request.
int sample(Sampling &s, Result *work, int n, int token, const Result *draft) {
    auto order = [](const Result &a, const Result &b) {
        return a.score == b.score ? a.token < b.token : a.score > b.score;
    };
    int k = s.topK > 0 ? std::min(s.topK, n) : n;
    std::partial_sort(work, work + k, work + n, order);
    float best = work[0].score;
    double mass = 0;
    for (int i = 0; i < k; i++) {
        work[i].score = expf((work[i].score - best) / std::max(s.temperature, 1.e-6f));
        mass += work[i].score;
    }
    double kept = 0;
    int count = 0;
    do {
        kept += work[count++].score;
    } while (count < k && kept < mass * s.topP);
    if (draft) {
        const Proposal q(draft);
        double p = 0;
        for (int i = 0; i < count; ++i)
            if (work[i].token == token)
                p = work[i].score / kept;
        if (acceptanceDraw(s.state) * q.probability(token) < p)
            return token;

        // Draw from (p - q)+ on the entire retained target support, including
        // tokens outside the draft shortlist. A rejected token has no mass.
        double residual = 0;
        for (int i = 0; i < count; ++i) {
            auto &item = work[i];
            item.score = float(std::max(0., item.score / kept - q.probability(item.token)));
            residual += item.score;
        }
        kept = residual;
    }
    double u = nextDraw(s.state) * kept;
    int last = 0;
    for (int i = 0; i < count; i++) {
        if (work[i].score > 0)
            last = i;
        u -= work[i].score;
        if (u < 0)
            return work[i].token;
    }
    return work[last].token;
}
} // namespace fastmuse
