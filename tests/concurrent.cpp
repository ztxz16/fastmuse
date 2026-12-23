// Submit distinct prompts as one batch. Always generate 128 tokens, even after EOS.
#include "fastmuse.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace fastmuse;
namespace {
constexpr int tokens = 128;
const char *prompts[] = {"Write a Python function for the nth Fibonacci number.\n\ndef fib(n):\n",
                         "Explain why a lunar eclipse occurs in one paragraph.\n",
                         "List all positive integers from 1 to 100, separated by commas.\n1, 2, 3,",
                         "Write a C++ function to compute the sum of an array.\n"};
} // namespace
int main(int argc, char **argv) {
    if (argc < 3 || argc > 5)
        return 2;
    Config c;
    c.model = argv[1];
    c.batch = std::atoi(argv[2]);
    if (c.batch < 1 || c.batch > MaxBatch)
        return 2;
    c.chunk = 2048;
    c.context = 2048;
    if (argc >= 4)
        c.draft = argv[3];
    c.lookahead = argc > 4 ? std::atoi(argv[4]) : 15;
    Tokenizer codec(c.model);
    Engine engine(c);
    engine.warm();
    std::vector<Row> input;
    Row rows[MaxBatch];
    Step result[MaxBatch];
    int length[MaxBatch], ids[MaxBatch][tokens];
    for (int i = 0; i < c.batch; i++) {
        int words[32] = {200000};
        int count = 1 + codec.encode(prompts[i % 4], words + 1, 31);
        if (count <= 1)
            return 2;
        length[i] = count;
        for (int j = 0; j < count; j++)
            input.push_back({words[j], i, j});
    }
    using Clock = std::chrono::steady_clock;
    for (int round = 0; round < 3; round++) {
        int live = c.batch, generated[MaxBatch] = {};
        int iterations = 0, proposed = 0, accepted = 0;
        seal();
        auto start = Clock::now();
        auto y = engine.forward(input.data(), int(input.size()), live);
        for (int i = 0; i < live; i++) {
            ids[i][generated[i]++] = y[i].token;
            rows[i] = {y[i].token, i, length[i]};
        }
        auto first = Clock::now();
        while (live) {
            iterations++;
            int width = engine.step(rows, live, result);
            int write = 0;
            for (int i = 0; i < live; i++) {
                int slot = rows[i].slot;
                const auto &s = result[i];
                if (s.count < 1 || s.count > width)
                    return 1;
                proposed += width - 1;
                accepted += s.count - 1;
                for (int j = 0; j < s.count && generated[slot] < tokens; j++) {
                    if (unsigned(s.ids[j]) >= Vocab)
                        return 1;
                    ids[slot][generated[slot]++] = s.ids[j];
                }
                int count = generated[slot];
                if (count < tokens)
                    rows[write++] = {ids[slot][count - 1], slot, length[slot] + count - 1};
            }
            live = write;
        }
        auto end = Clock::now();
        unseal();
        std::printf(
            "batch=%d width=%d run=%d rounds=%d accepted=%d/%d ttft_ms=%.3f decode_tps=%.2f e2e_tps=%.2f\n",
            c.batch, c.draft ? c.lookahead : 0, round, iterations, accepted, proposed,
            std::chrono::duration<double, std::milli>(first - start).count(),
            (tokens - 1) * c.batch / std::chrono::duration<double>(end - first).count(),
            tokens * c.batch / std::chrono::duration<double>(end - start).count());
        if (round == 0) {
            std::printf("first_ids");
            for (int id : ids[0])
                std::printf(" %d", id);
            std::puts("");
        }
        std::fflush(stdout);
    }
}
