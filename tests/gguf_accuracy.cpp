// Compare next-token distributions on identical prefixes, including short verification shapes.
// Input is UTF-8 text, one independent sequence per line.
#include "fastmuse.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace fastmuse;

struct Sample {
    int token;
    std::vector<float> scores;
};

static double normalize(float *x) {
    double peak = *std::max_element(x, x + Vocab), sum = 0;
    for (int i = 0; i < Vocab; ++i)
        sum += std::exp(x[i] - peak);
    if (!(sum > 0 && std::isfinite(sum)))
        throw std::runtime_error("Non-finite logits");
    return peak + std::log(sum);
}

struct Stats {
    int n = 0, match = 0;
    double kl = 0, ref = 0, test = 0;
    void add(const Sample &s, float *x) {
        const auto *y = s.scores.data();
        const double norm = normalize(x);
        ++n;
        match += std::max_element(y, y + Vocab) - y == std::max_element(x, x + Vocab) - x;
        ref -= y[s.token];
        test += norm - x[s.token];
        for (int i = 0; i < Vocab; ++i)
            kl += std::exp(double(y[i])) * (y[i] - x[i] + norm);
    }
    void print(int rows) const {
        if (!n)
            throw std::runtime_error("Empty sample");
        std::printf("rows=%d n=%d top1=%.4f KL=%.6f ppl_bf16=%.4f ppl_a8=%.4f delta_pct=%+.3f\n",
                    rows, n, double(match) / n, kl / n, std::exp(ref / n), std::exp(test / n),
                    100 * std::expm1((test - ref) / n));
    }
};

int main(int argc, char **argv) try {
    if (argc != 3)
        throw std::invalid_argument("Usage: gguf_accuracy MODEL.gguf CORPUS.txt");
    Config config;
    config.model = argv[1];
    config.context = 2048;
    config.chunk = 512;
    Tokenizer tokenizer(config.model);
    std::ifstream input(argv[2]);
    if (!input)
        throw std::runtime_error("Cannot open corpus");
    std::vector<std::vector<int>> corpus;
    for (std::string line; std::getline(input, line);) {
        if (line.empty())
            continue;
        std::vector<int> ids(config.context);
        ids[0] = 200000;
        int n = tokenizer.encode(line, ids.data() + 1, int(ids.size()) - 1);
        if (n < 16)
            throw std::runtime_error("Expected 16 to 2047 tokens per sequence");
        ids.resize(n + 1);
        corpus.push_back(std::move(ids));
    }
    if (corpus.empty())
        throw std::runtime_error("Empty corpus");
    constexpr int widths[]{1, 4, 8};
    Stats stats[3];
    // Bound reference memory by processing one small group at a time.
    constexpr size_t group = 256;
    std::vector<Sample> references(group);
    for (auto &s : references)
        s.scores.resize(Vocab);
    std::vector<float> scores(Vocab);
    config.ggufA8 = false;
    Config quantized = config;
    quantized.ggufA8 = true;
    Engine baseline(config), candidate(quantized);
    baseline.warm();
    candidate.warm();
    Row rows[8];
    for (int i = 0; i < 3; ++i) {
        const int m = widths[i];
        for (const auto &seq : corpus) {
            const size_t count = (seq.size() - 1) / m;
            for (size_t first = 0; first < count; first += group) {
                auto run = [&](Engine &engine, bool compare) {
                    for (size_t j = first; j < std::min(count, first + group); ++j) {
                        auto &ref = references[j - first];
                        int pos = int(j) * m;
                        for (int k = 0; k < m; ++k)
                            rows[k] = {seq[pos + k], 0, pos + k};
                        auto *out = compare ? scores.data() : ref.scores.data();
                        engine.forward(rows, m, 1, out);
                        if (compare) {
                            stats[i].add(ref, out);
                        } else {
                            ref.token = seq[pos + m];
                            double z = normalize(out);
                            for (auto &v : ref.scores)
                                v = float(v - z);
                        }
                    }
                };
                run(baseline, false);
                run(candidate, true);
            }
        }
        stats[i].print(m);
    }
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
