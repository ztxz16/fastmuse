#include "core.h"
#include "sampling.h"
#include <algorithm>
#include <random>

using namespace fastmuse;

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    constexpr int rows = 5;
    std::vector<float> caps(Bf16Values);
    std::vector<uint16_t> order(Bf16Values);
    buildSamplingTables(caps.data(), order.data());
    std::vector<B> scores(rows * Vocab);
    std::mt19937 rng(42);
    for (int i = 0; i < Vocab; ++i) {
        scores[i] = -3.f;
        scores[Vocab + i] = i % 2 ? 0.f : -0.f;
        // Distinct raw logits tie after the CPU soft cap, across tile boundaries.
        scores[2 * Vocab + i] = i % 257 ? -1.f : float(2048 + i);
        scores[3 * Vocab + i] = float(int(rng() % 65536) - 32768) / 1024.f;
        scores[4 * Vocab + i] = i >= Vocab - SampleTop ? 1.f : -INFINITY;
    }
    Device d{};
    Allocation a;
    auto allocate = [&] {
        d.t.scores = a.take<B>(scores.size());
        d.t.partial = a.take<float>(rows * 32 * 130);
        d.t.cappedOrder = a.take<uint16_t>(order.size());
        d.t.softcapTable = a.take<float>(caps.size());
        d.t.choices = a.take<Result>(rows * SampleTop);
        d.t.blasSpace = a.take<char>(BlasBytes);
        d.t.results = a.take<Result>(rows);
        d.t.row = a.take<Row>(rows);
        d.draft.candidates = a.take<Result>((rows - 1) * DraftTop);
    };
    allocate();
    a.reserve();
    allocate();
    GPU(cudaMemcpy(d.t.scores, scores.data(), scores.size() * sizeof(B), cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(d.t.cappedOrder, order.data(), order.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(d.t.softcapTable, caps.data(), caps.size() * sizeof(float), cudaMemcpyHostToDevice));
    shortlist(d, rows);
    Result got[rows * SampleTop];
    GPU(cudaMemcpy(got, d.t.choices, sizeof(got), cudaMemcpyDeviceToHost));
    std::vector<Result> ref(Vocab);
    Row nodes[rows]{};
    for (int r = 0; r < rows; ++r)
        nodes[r].pos = 123 + (r + 1) / 2; // Include siblings at the same depth.
    GPU(cudaMemcpy(d.t.row, nodes, sizeof(nodes), cudaMemcpyHostToDevice));
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < Vocab; ++i)
            ref[i] = {i, softcap(float(scores[r * Vocab + i]))};
        std::partial_sort(ref.begin(), ref.begin() + SampleTop, ref.end(), [](Result a, Result b) {
            return a.score == b.score ? a.token < b.token : a.score > b.score;
        });
        for (int i = 0; i < SampleTop; ++i) {
            const auto &v = got[r * SampleTop + i];
            if (v.token != ref[i].token || v.score != ref[i].score) {
                std::fprintf(stderr, "Shortlist mismatch at row %d rank %d: %d vs %d\n", r, i, v.token,
                             ref[i].token);
                return 1;
            }
        }
    }
    for (Sampling s : {Sampling{1.f, 1.f, 0, 123}, Sampling{.65f, .9f, 0, 19},
                       Sampling{.8f, .97f, 65, 257}, Sampling{1.f, .5f, 1024, 41},
                       Sampling{2.f, .99f, Vocab, 7}, Sampling{.001f, .01f, 257, 101}}) {
        sampleGpu(d, 0, rows, s);
        GPU(cudaMemcpy(got, d.t.results, rows * sizeof(Result), cudaMemcpyDeviceToHost));
        for (int r = 0; r < rows; ++r) {
            for (int i = 0; i < Vocab; ++i)
                ref[i] = {i, softcap(float(scores[r * Vocab + i]))};
            Sampling trial = s;
            for (int i = nodes[0].pos; i < nodes[r].pos; ++i)
                nextDraw(trial.state);
            int id = sample(trial, ref.data(), Vocab);
            if (got[r].token != id || got[r].score != softcap(float(scores[r * Vocab + id]))) {
                std::fprintf(stderr, "GPU draw mismatch at row %d k=%d p=%g: %d vs %d\n", r,
                             s.topK, s.topP, got[r].token, id);
                return 1;
            }
        }
        Result chain[(rows - 1) * DraftTop]{};
        auto rngState = s.state;
        for (int r = 0; r < rows - 1; ++r) {
            auto *q = chain + r * DraftTop;
            for (int i = 0; i < DraftTop; ++i)
                q[i] = {r == 2 ? 257 * i : i, 1.f};
            nodes[r + 1].id = Proposal(q).draw(nextDraw(rngState));
            nextDraw(rngState);
        }
        GPU(cudaMemcpy(d.t.row, nodes, sizeof(nodes), cudaMemcpyHostToDevice));
        GPU(cudaMemcpy(d.draft.candidates, chain, sizeof(chain), cudaMemcpyHostToDevice));
        sampleGpu(d, 0, rows, s, d.draft.candidates);
        GPU(cudaMemcpy(got, d.t.results, rows * sizeof(Result), cudaMemcpyDeviceToHost));
        for (int r = 0; r < rows; ++r) {
            for (int i = 0; i < Vocab; ++i)
                ref[i] = {i, softcap(float(scores[r * Vocab + i]))};
            Sampling trial = s;
            for (int i = 0; i < r; ++i)
                acceptanceDraw(trial.state);
            bool last = r == rows - 1;
            int id = sample(trial, ref.data(), Vocab, last ? -1 : nodes[r + 1].id,
                            last ? nullptr : chain + r * DraftTop);
            if (got[r].token != id || got[r].score != softcap(float(scores[r * Vocab + id]))) {
                std::fprintf(stderr, "GPU rejection mismatch at row %d k=%d p=%g: %d vs %d\n", r,
                             s.topK, s.topP, got[r].token, id);
                return 1;
            }
        }
    }
}
