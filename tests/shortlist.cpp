#include "core.h"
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
}
