#include "fastmuse.h"
#include "sampling.h"
#include "metadata.h"
#include "gguf.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace fastmuse;

namespace {
constexpr int turns = 12, batch = 2;
size_t run(Config config, float *logits, Step *steps) {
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
            // Split the first chunk to cover two projection boundaries after
            // seal while keeping the original one- and three-token tails.
            if (i < config.chunk)
                n = i ? config.chunk - i : (slot ? 25 : 33);
            for (int j = 0; j < n; j++)
                rows[j] = {i + j ? 500 + ((i + j) * 97 + slot * 1531) % 31000 : 200000, slot, i + j};
            auto result = engine.forward(rows.data(), n, i + n == length ? 1 : 0);
            if (config.peer < 0 && engine.lastGraphReplay() != (config.graphs && n == 1 && i + n == length)) {
                unseal();
                std::fprintf(stderr, "Incorrect prefill replay marker at %d, rows=%d\n", i, n);
                return 0;
            }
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
        // Compare both GPU sampling paths with the full-logit
        // reference, including a greedy slot and the RNG state after sampling.
        constexpr int limits[] = {20, 32, 33, 64, 65, 0, Vocab};
        if (turn < int(std::size(limits))) {
            Sampling trial{1.f, .95f, limits[turn], 103}, reference = trial;
            Sampling *active[] = {&trial, nullptr};
            auto compact = engine.forward(rows.data(), batch, batch, nullptr, active);
            Result saved[batch];
            std::copy_n(compact, batch, saved);
            active[0] = &reference;
            auto full = engine.forward(rows.data(), batch, batch, scores, active);
            for (int b = 0; b < batch; ++b) {
                if (full[b].token != saved[b].token || full[b].score != saved[b].score ||
                    reference.state != trial.state) {
                    unseal();
                    std::fprintf(stderr, "Sampling mismatch at slot %d, top-k %d\n", b, trial.topK);
                    return 0;
                }
            }
        }
        auto y = engine.forward(rows.data(), batch, batch, scores, sample ? samplers : nullptr);
        if (config.peer < 0 && engine.lastGraphReplay() != config.graphs) {
            unseal();
            std::fprintf(stderr, "Incorrect decode replay marker\n");
            return 0;
        }
        for (int b = 0; b < batch; b++) {
            id[b] = y[b].token;
            if (unsigned(id[b]) >= Vocab || (sample && y[b].score != scores[b * Vocab + id[b]])) {
                unseal();
                std::fprintf(stderr, "Unexpected token or sampled score at slot %d\n", b);
                return 0;
            }
        }
    }
    if (config.draft) {
        // Verify a graph with two slots, one reused after a ring wrap.
        for (int b = 0; b < batch; ++b)
            rows[b] = {id[b], b, pos[b]};
        random[0].topK = 0;
        uint64_t before[] = {random[0].state, random[1].state};
        int width = engine.step(rows.data(), batch, steps, samplers);
        for (int b = 0; b < batch; ++b) {
            const auto &step = steps[b];
            // Check both the GPU full vocabulary and host shortlist streams.
            // One final draw supplies either the residual or the bonus.
            int tested = std::min(step.count, width - 1);
            for (int i = 0; i < 2 * tested + 1; ++i)
                nextDraw(before[b]);
            if (before[b] != random[b].state) {
                unseal();
                std::fprintf(stderr, "Wrong number of draft draws at slot %d\n", b);
                return 0;
            }
            if (width != config.lookahead + 1 || step.count < 1 || step.count > width ||
                !std::all_of(step.ids, step.ids + step.count, [](int i) { return unsigned(i) < Vocab; })) {
                unseal();
                std::fprintf(stderr, "Invalid draft verification result\n");
                return 0;
            }
        }
    }
    unseal();
    return engine.bytes();
}
} // namespace

int main(int argc, char **argv) {
    bool tp = (argc == 4 || argc == 5) && !std::strcmp(argv[2], "--tp") && !std::strcmp(argv[3], "1");
    bool draft = argc == 4 && !std::strcmp(argv[2], "--draft");
    if (argc != 2 && !tp && !draft) {
        std::fprintf(stderr, "usage: test_runtime MODEL [--tp 1 [DRAFT] | --draft DRAFT]\n");
        return 2;
    }
    Config c;
    c.model = argv[1];
    auto format = meta::Format::FP8;
    if (!gguf::modelFile(c.model))
        meta::validateConfig(c.model, false, &format);
    if (tp || format == meta::Format::W8A8)
        c.peer = 1;
    if (draft || argc == 5)
        c.draft = argv[argc - 1];
    c.batch = batch;
    // Exercise both the contiguous and wrapped prefill paths before decode.
    c.chunk = 1024;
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
    Step a[batch]{}, b[batch]{};
    size_t small = run(c, ring.data(), a);
    c.window = false;
    size_t large = run(c, full.data(), b);
    if (!small || small >= large)
        return 1;
    for (int i = 0; i < batch; i++) {
        if (a[i].count != b[i].count || !std::equal(a[i].ids, a[i].ids + a[i].count, b[i].ids)) {
            std::fprintf(stderr, "Draft verification mismatch at slot %d\n", i);
            return 1;
        }
    }
    for (size_t i = 0; i < ring.size(); i++) {
        if (!std::isfinite(full[i]) || std::memcmp(&ring[i], &full[i], sizeof(float))) {
            std::fprintf(stderr, "Logit mismatch at %zu, %g vs %g\n", i, ring[i], full[i]);
            return 1;
        }
    }
    if (tp && (FASTMUSE_SM >= 80 || format == meta::Format::FractionalQ4 ||
               (FASTMUSE_SM == 75 && gguf::modelFile(c.model)))) {
        // Keep the window and prompts fixed. Compare the uncaptured peer
        // stream path, including mixed sampling and draft verification.
        c.window = true;
        c.graphs = false;
        if (!run(c, full.data(), b) || std::memcmp(ring.data(), full.data(), ring.size() * sizeof(float))) {
            std::fprintf(stderr, "Eager and graph logits differ\n");
            return 1;
        }
        for (int i = 0; i < batch; ++i)
            if (a[i].count != b[i].count || !std::equal(a[i].ids, a[i].ids + a[i].count, b[i].ids)) {
                std::fprintf(stderr, "Eager and graph draft verification differ at slot %d\n", i);
                return 1;
            }
    }
    std::printf("%zu logits identical, %zu bytes saved\n", ring.size(), large - small);
}
