#include "sampling.h"
#include <algorithm>
#include <cmath>

namespace fastmuse {
// Draw from the temperature-scaled distribution, restricted in order by
// top-k then top-p. Scratch belongs to the engine, never to a request.
int sample(Sampling &s, Result *work, int n) {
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
    double u = nextDraw(s.state) * kept;
    for (int i = 0; i < count; i++) {
        u -= work[i].score;
        if (u < 0)
            return work[i].token;
    }
    return work[count - 1].token;
}
} // namespace fastmuse
