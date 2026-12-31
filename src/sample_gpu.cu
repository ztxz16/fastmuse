#include "core.h"
#include "sampling.h"
#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>

namespace fastmuse {
namespace {
constexpr int Threads = 256;
constexpr int Tiles = (Vocab + Threads - 1) / Threads;

// Sort only the upper 16 bits. The stable radix sort preserves token order
// for tied scores, including values that tie only after soft-capping.
__global__ void makeKeys(const B *left, const B *right, const uint16_t *order, uint64_t *keys) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < Vocab) {
        B value = right && i >= Vocab / 2 ? right[i - Vocab / 2] : left[i];
        unsigned bits = __bfloat16_as_ushort(value);
        keys[i] = (uint64_t(order[bits]) << 48) | (uint64_t(bits) << 32) | unsigned(i);
    }
}

__device__ float score(const float *caps, uint64_t key) {
    return caps[uint16_t(key >> 32)];
}

struct Cut {
    double mass;
    int keep;
    double p;
    float score;
};

// Keep the prefix sum within each tile. Only the tile totals need a second scan.
template <bool Residual = false>
__global__ void probabilities(const uint64_t *keys, const float *caps, int k, float temp,
                              double *prefix, double *totals, Cut *cut = nullptr,
                              const Result *draft = nullptr, const Row *proposal = nullptr) {
    using Scan = cub::BlockScan<double, Threads>;
    __shared__ typename Scan::TempStorage scratch;
    int i = blockIdx.x * Threads + threadIdx.x;
    double weight = 0;
    if (i < (Residual ? cut->keep : k)) {
        float value = score(caps, keys[i]);
        weight = expf((value - score(caps, keys[0])) / fmaxf(temp, 1.e-6f));
        if constexpr (Residual) {
            int id = int(uint32_t(keys[i]));
            weight /= cut->mass;
            if (id == proposal->id) {
                cut->p = weight;
                cut->score = value;
            }
            weight = fmax(0., weight - Proposal(draft).probability(id));
        }
    }
    double sum;
    Scan(scratch).InclusiveSum(weight, sum);
    if (i < k)
        prefix[i] = sum;
    if (threadIdx.x == Threads - 1)
        totals[blockIdx.x] = sum;
}

// top-p keeps the crossing token (>=), while sampling uses a half-open CDF (>).
template <bool Draw>
__device__ int locate(const double *prefix, const double *totals, int count, double target,
                      double &mass) {
    int tile = 0;
    double before = 0;
    while ((tile + 1) * Threads < count) {
        double end = before + totals[tile];
        if (Draw ? end > target : end >= target)
            break;
        before = end;
        ++tile;
    }
    int lo = tile * Threads, hi = min(lo + Threads, count) - 1;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        double end = before + prefix[mid];
        if (Draw ? end > target : end >= target)
            hi = mid;
        else
            lo = mid + 1;
    }
    mass = before + prefix[lo];
    return lo;
}

__device__ Cut truncateP(const double *prefix, const double *totals, int k, float topP) {
    double mass = 0;
    for (int i = 0; i < (k + Threads - 1) / Threads; ++i)
        mass += totals[i];
    if (topP < 1)
        k = 1 + locate<false>(prefix, totals, k, mass * topP, mass);
    return {mass, k, 0., 0.f};
}

__global__ void limitTarget(const double *prefix, const double *totals, int k, float topP, Cut *cut) {
    *cut = truncateP(prefix, totals, k, topP);
}

__global__ void draw(const uint64_t *keys, const float *caps, const double *prefix, const double *totals,
                     int k, Sampling s, const Row *nodes, int offset, Result *out,
                     const Result *draft, const Cut *cut, bool verify) {
    // Prior positions in a proposal chain use two draws each. The bonus
    // position is a normal target draw at the end of that chain.
    int depth = verify ? 2 * offset : (offset ? nodes[offset].pos - nodes[0].pos : 0);
    for (int i = 0; i < depth; ++i)
        nextDraw(s.state);
    if (draft) {
        int id = nodes[offset + 1].id;
        if (acceptanceDraw(s.state) * Proposal(draft).probability(id) < cut->p) {
            *out = {id, cut->score};
            return;
        }
        k = cut->keep;
    }
    auto dist = truncateP(prefix, totals, k, draft ? 1.f : s.topP);
    int index = locate<true>(prefix, totals, dist.keep, nextDraw(s.state) * dist.mass, dist.mass);
    uint64_t key = keys[index];
    *out = {int(uint32_t(key)), score(caps, key)};
}
} // namespace

void sampleGpu(Device &d, int first, int width, Sampling s, const Result *chain) {
    auto &t = d.t;
    // The output projection has finished. Reuse its workspace one row at a
    // time, and reuse the unsorted keys for the CDF once the sort completes.
    auto *keys = static_cast<uint64_t *>(t.blasSpace);
    auto *sorted = keys + Vocab;
    auto *prefix = reinterpret_cast<double *>(keys);
    auto *totals = reinterpret_cast<double *>(sorted + Vocab);
    constexpr size_t offset = (sizeof(uint64_t) * 2 * Vocab + sizeof(double) * Tiles + 255) & ~size_t(255);
    static_assert(offset < BlasBytes);
    auto *scratch = static_cast<char *>(t.blasSpace) + offset;
    int k = s.topK > 0 && s.topK < Vocab ? s.topK : Vocab;
    for (int row = first; row < first + width; ++row) {
        const B *left = t.scores + row * (d.sent ? ShardStride : Vocab);
        const B *right = d.sent ? d.peer->t.scores + row * (Vocab / 2) : nullptr;
        makeKeys<<<Tiles, Threads, 0, d.stream>>>(left, right, t.cappedOrder, keys);
        size_t bytes = BlasBytes - offset;
        GPU(cub::DeviceRadixSort::SortKeysDescending(scratch, bytes, keys, sorted, Vocab, 48, 64, d.stream));
        probabilities<<<(k + Threads - 1) / Threads, Threads, 0, d.stream>>>(
            sorted, t.softcapTable, k, s.temperature, prefix, totals);
        auto *cut = reinterpret_cast<Cut *>(scratch); // radix sort is finished
        const Result *draft = chain && row + 1 < first + width ? chain + (row - first) * DraftTop : nullptr;
        if (draft) {
            limitTarget<<<1, 1, 0, d.stream>>>(prefix, totals, k, s.topP, cut);
            probabilities<true><<<(k + Threads - 1) / Threads, Threads, 0, d.stream>>>(
                sorted, t.softcapTable, k, s.temperature, prefix, totals, cut, draft, t.row + row + 1);
        }
        draw<<<1, 1, 0, d.stream>>>(sorted, t.softcapTable, prefix, totals, k, s, t.row + first, row - first,
                                    t.results + row, draft, cut, chain != nullptr);
    }
    GPU(cudaGetLastError());
}
} // namespace fastmuse
