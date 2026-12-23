#include "fastmuse.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace fastmuse;

namespace {
constexpr int turns = 12, batch = 2;
size_t run(Config config, float *logits) {
    Engine engine(config);
    engine.warm();
    std::vector<Row> rows(config.chunk);
    int pos[batch] = {};
    int id[batch] = {};
    Sampling random[batch] = {{2.f, 1.f, 64, 19}, {2.f, 1.f, 64, 23}};
    Sampling *samplers[] = {&random[0], &random[1]};
    seal();
    // Both slots wrap. Reset the second one while the first keeps decoding.
    for (int slot = 0; slot < batch; slot++) {
        int length = slot ? 4097 : 5123;
        for (int &i = pos[slot]; i < length;) {
            int n = std::min(config.chunk, length - i);
            for (int j = 0; j < n; j++)
                rows[j] = {i + j ? 500 + ((i + j) * 97 + slot * 1531) % 31000 : 200000, slot, i + j};
            auto result = engine.forward(rows.data(), n, i + n == length ? 1 : 0);
            i += n;
            if (i == length)
                id[slot] = result[0].token;
        }
    }
    for (int turn = 0; turn < turns; turn++) {
        if (turn == turns / 2) {
            pos[1] = 0;
            id[1] = 200000;
        }
        for (int b = 0; b < batch; b++)
            rows[b] = {id[b], b, pos[b]++};
        // The score returned for a sampled token must belong to that token.
        auto *scores = logits + turn * Vocab * batch;
        bool sample = turn == turns - 1;
        auto y = engine.forward(rows.data(), batch, batch, scores, sample ? samplers : nullptr);
        for (int b = 0; b < batch; b++) {
            id[b] = y[b].token;
            if (unsigned(id[b]) >= Vocab || (sample && y[b].score != scores[b * Vocab + id[b]])) {
                unseal();
                std::fprintf(stderr, "Unexpected token or sampled score at slot %d\n", b);
                return 0;
            }
        }
    }
    unseal();
    return engine.bytes();
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    Config c;
    c.model = argv[1];
    c.batch = batch;
    c.chunk = 256;
    c.context = 8192;
    Tokenizer codec(c.model);
    int prompt[64];
    int n = codec.encode("Write a Python function for the nth Fibonacci number.\n\ndef fib(n):\n", prompt, 64);
    constexpr int expected[] = {10064, 262,  13940, 1023, 393,   290,  64114,
                                75714, 1416, 1574,  1251, 16483, 2736, 1960};
    if (n != 14 || std::memcmp(prompt, expected, sizeof(expected))) {
        std::fprintf(stderr, "Unexpected tokenizer result\n");
        return 1;
    }
    std::vector<float> ring(turns * Vocab * batch), full(ring.size());
    size_t small = run(c, ring.data());
    c.window = false;
    size_t large = run(c, full.data());
    if (!small || small >= large)
        return 1;
    for (size_t i = 0; i < ring.size(); i++) {
        if (!std::isfinite(full[i]) || std::memcmp(&ring[i], &full[i], sizeof(float))) {
            std::fprintf(stderr, "Logit mismatch at %zu, %g vs %g\n", i, ring[i], full[i]);
            return 1;
        }
    }
    std::printf("%zu logits identical, %zu bytes saved\n", ring.size(), large - small);
}
