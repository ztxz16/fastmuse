#include "sampling.h"
#include <cmath>
#include <cstdio>

using namespace fastmuse;

namespace {
// Check the distribution of the emitted token, not just the acceptance rate.
// The target has support outside the proposal and vice versa.
bool check(int topK, float topP, double p0, double p1, double p2) {
    Result q[DraftTop] = {{0, 6}, {1, 1}, {3, 3}};
    Sampling s{1.f, topP, topK, 773};
    constexpr int trials = 200000;
    int hist[4]{}, accepted = 0;
    for (int i = 0; i < trials; ++i) {
        Result p[] = {{2, 0.f}, {0, std::log(2.f)}, {1, std::log(7.f)}};
        auto rng = s.state;
        int token = Proposal(q).draw(nextDraw(rng));
        int got = sample(s, p, 3, token, q);
        if (got < 0 || got > 2)
            return false;
        ++hist[got];
        accepted += got == token;
        nextDraw(rng);
        if (got != token)
            nextDraw(rng);
        if (s.state != rng)
            return false;
    }
    auto close = [](int count, double value) { return std::abs(double(count) / trials - value) < .004; };
    std::printf("k=%d p=%g counts=%d,%d,%d accepted=%d\n", topK, topP, hist[0], hist[1], hist[2], accepted);
    return close(hist[0], p0) && close(hist[1], p1) && close(hist[2], p2) && close(accepted, p0 + .1);
}
} // namespace

int main() {
    if (!check(0, 1.f, .2, .7, .1) || !check(2, 1.f, 2. / 9, 7. / 9, 0) ||
        !check(3, .6f, 0, 1, 0))
        return 1;
    Sampling s{.7f, 1.f, 0, 123};
    for (int i = 0; i < 500; ++i) {
        Result q[DraftTop] = {{1, 1}, {2, 1}};
        Result p[] = {{1, 0.f}, {2, 0.f}};
        auto rng = s.state;
        int token = Proposal(q).draw(nextDraw(rng));
        nextDraw(rng);
        if (sample(s, p, 2, token, q) != token || s.state != rng)
            return 1;
    }
    return 0;
}
