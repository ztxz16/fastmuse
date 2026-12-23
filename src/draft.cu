#include "core.h"
#include <cub/block/block_radix_sort.cuh>
namespace fastmuse {
namespace {
constexpr int Tile = 2048, Tiles = (Vocab + Tile - 1) / Tile, Top = 16;
static_assert(Tiles * Top <= Tile);
__device__ float sumWarp(float x) {
    for (int i = 16; i; i >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, i);
    return x;
}
template <bool SkipAnchor = false> __global__ void normalize(const B *x, const B *weight, B *y, int width = 0) {
    const int tid = threadIdx.x, row = blockIdx.x;
    int base = row * H;
    if constexpr (SkipAnchor)
        base += (row / (width - 1) + 1) * H;
    __shared__ float sums[16];
    float sum = 0;
    for (int i = tid; i < H; i += 512) {
        float v = float(x[base + i]);
        sum += v * v;
    }
    sum = sumWarp(sum);
    if (tid % 32 == 0)
        sums[tid / 32] = sum;
    __syncthreads();
    float inv = rsqrtf(sumWarp(tid % 32 < 16 ? sums[tid % 32] : 0) / H + 1e-5f);
    for (int i = tid; i < H; i += 512)
        y[row * H + i] = B(float(x[base + i]) * inv * float(weight[i]));
}
// The same K/V rows of the original QKV weight serve both accepted target
// features and mask tokens. A rejected suffix is unreachable past the anchor.
template <bool Append>
__global__ void positions(B *packed, const B *qw, const B *kw, B *kv, const Row *rows, int cap, int width) {
    int r = blockIdx.x, h = blockIdx.y * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    int head = Append ? h + 32 : h;
    auto row = rows[r / width];
    int pos = row.pos + r % width;
    B *src = packed + size_t(r) * (Append ? 2 * DraftKV : DraftQKV) + h * D;
    B *out = src;
    if (Append)
        out = kv + (size_t(row.slot) * cap + pos % cap) * 2 * DraftKV + h * D;
    if (head >= 40) {
        if (Append)
            for (int i = lane; i < D; i += 32)
                out[i] = src[i];
        return;
    }
    const B *w = head < 32 ? qw : kw;
    float sum = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float f = float(src[lane + i * 32]);
        sum += f * f;
    }
    float s = rsqrtf(sumWarp(sum) / 128 + 1.e-5f);
#pragma unroll
    for (int i = 0; i < 2; i++) {
        int j = lane + i * 32;
        float a = float(B(float(src[j]) * s * float(w[j])));
        float b = float(B(float(src[j + 64]) * s * float(w[j + 64])));
        float angle = pos / powf(500000.f, float(j) / 64);
        float c = cosf(angle), sn = sinf(angle);
        out[j] = B(a * c - b * sn);
        out[j + 64] = B(a * sn + b * c);
    }
}
__global__ void convolve(B *src, B *delta, B *base, B *out, int width, int side) {
    int r = blockIdx.y, h = blockIdx.x * 256 + threadIdx.x;
    int i = r * H + h;
    B v = B(0.f);
#pragma unroll
    for (int tap = 0; tap < 2; tap++) {
        if (tap > r % width)
            break;
        int b = side * 2 + tap;
        B coef = __hadd(base[b * H + h], delta[(r * 4 + b) * (H / 16) + h / 16]);
        v = __hadd(v, __hmul(coef, src[i - tap * H]));
    }
    out[i] = side ? __hadd(out[i], v) : v;
}
__global__ void embed(const B *tokens, B *hidden, const Row *anchors, int width) {
    int r = blockIdx.x;
    int id = r % width ? Mask : anchors[r / width].id;
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        hidden[r * H + i] = tokens[size_t(id) * H + i];
}
__global__ void draftAttention(const B *qkv, const B *cache, const Row *rows, int cap, int width, B *out) {
    const int r = blockIdx.y, h = blockIdx.x, slot = r / width, warp = threadIdx.x / 32,
              lane = threadIdx.x % 32;
    const Row anchor = rows[slot];
    const int start = max(0, anchor.pos + r % width - Window + 1), end = anchor.pos + width;
    float q[4], acc[4] = {}, mx = -INFINITY, den = 0;
    for (int j = 0; j < 4; j++)
        q[j] = float(qkv[r * DraftQKV + h * D + lane + j * 32]);
    for (int tok = start + warp; tok < end; tok += 4) {
        const B *k = tok < anchor.pos ? cache + (size_t(anchor.slot) * cap + tok % cap) * 2 * DraftKV
                                      : qkv + (slot * width + tok - anchor.pos) * DraftQKV + Q;
        k += (h / 4) * D + lane;
        float dot = 0;
        for (int j = 0; j < 4; j++)
            dot += q[j] * float(k[32 * j]);
        float score = sumWarp(dot) * 0.0883883476483f;
        float newMax = fmaxf(mx, score), a = __expf(mx - newMax), p = __expf(score - newMax);
        den = den * a + p;
        for (int j = 0; j < 4; j++)
            acc[j] = acc[j] * a + p * float(k[DraftKV + 32 * j]);
        mx = newMax;
    }
    __shared__ float val[4][128], stats[4][2];
    if (!lane) {
        stats[warp][0] = mx;
        stats[warp][1] = den;
    }
    for (int j = 0; j < 4; j++)
        val[warp][lane + j * 32] = acc[j];
    __syncthreads();
    int d = threadIdx.x;
    mx = -INFINITY;
    for (int w = 0; w < 4; w++)
        mx = fmaxf(mx, stats[w][0]);
    float sum = 0;
    den = 0;
    for (int w = 0; w < 4; w++) {
        float a = __expf(stats[w][0] - mx);
        sum += val[w][d] * a;
        den += stats[w][1] * a;
    }
    out[r * Q + h * D + d] = B(sum / den);
}

template <bool Final> __global__ void top(const B *scores, Result *tmp, Result *out) {
    using Sort = cub::BlockRadixSort<float, 256, 8, int>;
    __shared__ typename Sort::TempStorage storage;
    int ids[8];
    float vals[8];
    int row = blockIdx.y;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int i = blockIdx.x * Tile + threadIdx.x * 8 + j;
        if (Final) {
            Result r = i < Tiles * Top ? tmp[row * Tiles * Top + i] : Result{-1, -INFINITY};
            ids[j] = r.token;
            vals[j] = r.score;
        } else {
            ids[j] = i;
            vals[j] = i < Vocab ? float(scores[row * Vocab + i]) : -INFINITY;
        }
    }
    Sort(storage).SortDescendingBlockedToStriped(vals, ids);
    if (threadIdx.x < Top) {
        if (Final)
            out[row * Top + threadIdx.x] = {ids[0], softcap(vals[0])};
        else
            tmp[(row * Tiles + blockIdx.x) * Top + threadIdx.x] = {ids[0], vals[0]};
    }
}
__global__ void selectDraft(const B *pred, const B *succ, const B *features, const Result *top16,
                            const Row *anchors, Row *proposals, int width) {
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int start = blockIdx.x * width;
    Row anchor = anchors[blockIdx.x];
    __shared__ float scores[Top];
    __shared__ int previous;
    if (!tid) {
        previous = anchor.id;
        proposals[start] = anchor;
    }
    __syncthreads();
    for (int i = 1; i < width; i++) {
        int r = blockIdx.x * (width - 1) + i - 1;
        auto candidate = top16[r * Top + warp];
        float dot = 0;
        for (int j = lane; j < Rank; j += 32)
            dot += float(pred[previous * Rank + j]) * float(features[r * Rank + j]) *
                   float(succ[candidate.token * Rank + j]);
        dot = sumWarp(dot);
        if (!lane)
            scores[warp] = dot + candidate.score;
        __syncthreads();
        if (!tid) {
            int best = 0;
            for (int j = 1; j < Top; j++)
                if (scores[j] > scores[best])
                    best = j;
            previous = top16[r * Top + best].token;
            proposals[start + i] = {previous, anchor.slot, anchor.pos + i};
        }
        __syncthreads();
    }
}
} // namespace
void draftPlan(Device &d, Allocation &space, const Layout &layout) {
    int m = layout.rows, outputs = bucket(layout.outputs);
    auto &w = d.draft;
    w.capacity = layout.draftKv;
    for (auto &l : w.layers)
        l.cache = space.take<B>(size_t(d.batch) * w.capacity * 2 * DraftKV);
    w.features = space.take<B>(size_t(m) * DraftLayers * H);
    w.dynamic = space.take<B>(outputs * Dynamic);
    w.projection = space.take<B>(outputs * Rank);
    w.anchors = space.take<Row>(d.batch);
    w.candidates = space.take<Result>(outputs * Top);
    w.tiles = space.take<Result>(outputs * Top * Tiles);
}
void appendDraft(Device &d, int m) {
    auto &w = d.draft;
    auto &a = d.t;
    dense(d, w.features, w.fc, a.proj, m, H, H * DraftLayers);
    normalize<><<<m, 512, 0, d.stream>>>(a.proj, w.hiddenNorm, a.x);
    for (auto &l : w.layers) {
        dense(d, a.x, l.qkv + Q * H, a.packed, m, DraftKV * 2, H);
        positions<true>
            <<<dim3(m, 4), 128, 0, d.stream>>>(a.packed, nullptr, l.knorm, l.cache, a.row, w.capacity, 1);
    }
}
void propose(Device &d, int batch, int width) {
    auto &w = d.draft;
    auto &a = d.t;
    int m = batch * width;
    auto stream = d.stream;
    embed<<<m, 256, 0, stream>>>(d.model.embed, a.hidden, w.anchors, width);
    for (auto &l : w.layers) {
        for (int j = 0; j < 2; j++) {
            normalize<><<<m, 512, 0, stream>>>(a.hidden, j ? l.post : l.pre, a.x);
            dense(d, a.x, l.kernel[j], w.dynamic, m, Dynamic, H);
            convolve<<<dim3(H / 256, m), 256, 0, stream>>>(a.x, w.dynamic, l.base[j], a.proj, width, 0);
            if (!j) {
                dense(d, a.proj, l.qkv, a.packed, m, DraftQKV, H);
                positions<false><<<dim3(m, 12), 128, 0, stream>>>(a.packed, l.qnorm, l.knorm, nullptr,
                                                                  w.anchors, w.capacity, width);
                draftAttention<<<dim3(32, m), 128, 0, stream>>>(a.packed, l.cache, w.anchors, w.capacity, width,
                                                                a.attention);
                dense(d, a.attention, l.o, a.proj, m, H, Q);
            } else {
                dense(d, a.proj, l.gateup, a.gateup, m, 2 * F, H);
                activate(d, m, false);
                dense(d, a.mid, l.down, a.proj, m, H, F);
            }
            convolve<<<dim3(H / 256, m), 256, 0, stream>>>(a.proj, w.dynamic, l.base[j], a.hidden, width, 1);
        }
    }
    int n = m - batch;
    normalize<true><<<n, 512, 0, stream>>>(a.hidden, w.norm, a.selected, width);
    dense(d, a.selected, w.selector, w.projection, n, Rank, H);
    dense(d, a.selected, d.model.head, a.scores, n, Vocab, H);
    top<false><<<dim3(Tiles, n), 256, 0, stream>>>(a.scores, w.tiles, nullptr);
    top<true><<<dim3(1, n), 256, 0, stream>>>(nullptr, w.tiles, w.candidates);
    selectDraft<<<batch, 512, 0, stream>>>(w.pred, w.succ, w.projection, w.candidates, w.anchors, a.row, width);
}

void warmDense(Device &d, int m, int outputs) {
    auto &t = d.t;
    auto &w = d.draft;
    for (int n = 1; n <= m; n = n < 4 ? n + 1 : 2 * n) {
        if (n <= outputs)
            dense(d, t.selected, d.model.head, t.scores, n, Vocab, H);
        if (!w.fc)
            continue;

        dense(d, w.features, w.fc, t.proj, n, H, H * DraftLayers);
        for (auto &l : w.layers)
            dense(d, t.x, l.qkv + Q * H, t.packed, n, DraftKV * 2, H);
        if (n > outputs)
            continue;
        for (auto &l : w.layers) {
            dense(d, t.x, l.kernel[0], w.dynamic, n, Dynamic, H);
            dense(d, t.x, l.kernel[1], w.dynamic, n, Dynamic, H);
            dense(d, t.proj, l.qkv, t.packed, n, DraftQKV, H);
            dense(d, t.attention, l.o, t.proj, n, H, Q);
            dense(d, t.proj, l.gateup, t.gateup, n, 2 * F, H);
            dense(d, t.mid, l.down, t.proj, n, H, F);
        }
        dense(d, t.selected, w.selector, w.projection, n, Rank, H);
    }
    GPU(cudaStreamSynchronize(d.stream));
}
} // namespace fastmuse
