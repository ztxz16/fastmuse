#include "core.h"
#include "q8.cuh"
#include <cub/block/block_radix_sort.cuh>
namespace fastmuse {
namespace {
constexpr int Tile = 2048, Tiles = (Vocab + Tile - 1) / Tile, Top = 16;
__device__ float sumWarp(float x) {
    for (int i = 16; i; i >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, i);
    return x;
}
template <bool SkipAnchor = false>
__global__ void normalize(const B *x, const B *weight, B *y, int width = 0, B *mirror = nullptr) {
    const int tid = threadIdx.x, row = blockIdx.x;
    int base = row * H;
    if constexpr (SkipAnchor)
        base += (row / (width - 1) + 1) * H;
    __shared__ float sums[16];
    float vals[13], vw[13];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 13; ++j) {
        int i = tid + j * 512;
        float v = float(__ldg(x + base + i));
        vals[j] = v;
        vw[j] = float(__ldg(weight + i));
        sum += v * v;
    }
    sum = sumWarp(sum);
    if ((tid & 31) == 0)
        sums[tid >> 5] = sum;
    __syncthreads();
    float inv = rsqrtf(sumWarp((tid & 31) < 16 ? sums[tid & 31] : 0.f) / H + 1e-5f);
#pragma unroll
    for (int j = 0; j < 13; ++j) {
        int i = tid + j * 512;
        B outVal = B(vals[j] * inv * vw[j]);
        y[row * H + i] = outVal;
        if (mirror)
            mirror[row * H + i] = outVal;
    }
}
// The same K/V rows of the original QKV weight serve both accepted target
// features and mask tokens. A rejected suffix is unreachable past the anchor.
template <bool Append, bool Half = false>
__global__ void positions(B *packed, const B *qw, const B *kw, B *kv, const Row *rows, int cap, int width) {
    constexpr int QH = Half ? 16 : 32;
    constexpr int KVH = Half ? 4 : 8;
    constexpr int KVStride = Half ? DraftKV : 2 * DraftKV;
    constexpr int QKVStride = Half ? DraftQKV / 2 : DraftQKV;
    int r = blockIdx.x, h = blockIdx.y * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    int head = Append ? h + QH : h;
    auto row = rows[r / width];
    int pos = row.pos + r % width;
    B *src = packed + size_t(r) * (Append ? KVStride : QKVStride) + h * D;
    B *out = src;
    if (Append)
        out = kv + (size_t(row.slot) * cap + pos % cap) * KVStride + h * D;
    if (head >= QH + KVH) {
        if constexpr (Append) {
            for (int i = lane; i < D; i += 32)
                out[i] = src[i];
        }
        return;
    }
    const B *w = head < QH ? qw : kw;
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
__global__ void convolve(B *src, B *delta, B *base, B *out, int width, int side, B *mirror = nullptr) {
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
    B res = side ? __hadd(out[i], v) : v;
    out[i] = res;
    if (mirror)
        mirror[i] = res;
}
__global__ void residual(B *hidden, const B *projection, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        hidden[i] = __hadd(hidden[i], projection[i]);
}
#ifdef FASTMUSE_SM75
__global__ void embedQ8(const B *tokens, B *hidden, const Row *anchors, int width) {
    int r = blockIdx.x, id = r % width ? Mask : anchors[r / width].id;
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        hidden[r * H + i] = q8Embedding(tokens, id, i);
}
#endif
__global__ void embed(const B *__restrict__ tokens, B *__restrict__ hidden, const Row *__restrict__ anchors,
                      int width) {
    int r = blockIdx.x;
    int id = r % width ? Mask : anchors[r / width].id;
    const uint4 *src = reinterpret_cast<const uint4 *>(tokens + size_t(id) * H);
    uint4 *dst = reinterpret_cast<uint4 *>(hidden + size_t(r) * H);
    for (int i = threadIdx.x; i < H / 8; i += blockDim.x)
        dst[i] = __ldg(src + i);
}
#ifdef FASTMUSE_SM75
__device__ __forceinline__ void bf16x8ToFloat(uint4 raw, float out[8]) {
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.w));
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
    out[4] = f2.x;
    out[5] = f2.y;
    out[6] = f3.x;
    out[7] = f3.y;
}
// Four query heads share one KV head. Each half warp handles a token,
// loading K and V once for all four queries in original BF16/FP32 precision.
template <int Splits, bool Half = false, int Groups = 16>
__global__ void draftGrouped(const B *__restrict__ qkv, const B *__restrict__ cache, const Row *rows, int cap,
                             int width, B *out, float *partial, B *mirror = nullptr) {
    constexpr int N = 4;
    constexpr int QH = Half ? 16 : 32;
    constexpr int KVHalf = Half ? DraftKV / 2 : DraftKV;
    constexpr int QKVStride = Half ? DraftQKV / 2 : DraftQKV;
    constexpr int Vec = 8;
    int tid = threadIdx.x;
    int r = blockIdx.x / (QH / N), h = (blockIdx.x % (QH / N)) * N;
    int lane = tid & 15, grp = tid >> 4, slot = r / width;
    const Row anchor = rows[slot];
    int start = max(0, anchor.pos + r % width - Window + 1), end = anchor.pos + width;
    int split = blockIdx.y;
    int step = (end - start + Splits - 1) / Splits;
    start += split * step;
    end = min(end, start + step);
    float q[N][Vec], acc[N][Vec] = {}, mx[N], den[N] = {};
#pragma unroll
    for (int i = 0; i < N; i++) {
        mx[i] = -INFINITY;
        uint4 a = __ldg(reinterpret_cast<const uint4 *>(qkv + r * QKVStride + (h + i) * D + lane * Vec));
        bf16x8ToFloat(a, q[i]);
    }
    const B *past = cache + (size_t(anchor.slot) * cap) * 2 * KVHalf + (h / 4) * D + lane * Vec;
    const B *block = qkv + slot * width * QKVStride + QH * D + (h / 4) * D + lane * Vec;
    unsigned mask = 0xffffu << (tid & 16);
    int tok = start + grp;
    int ring = tok < anchor.pos ? (tok % cap) : 0;
#pragma unroll 1
    for (; tok < end; tok += Groups) {
        const B *k;
        if (tok < anchor.pos) {
            k = past + size_t(ring) * (2 * KVHalf);
            if (cap >= Groups) {
                ring += Groups;
                if (ring >= cap)
                    ring -= cap;
            } else {
                ring = (tok + Groups) % cap;
            }
        } else {
            k = block + (tok - anchor.pos) * QKVStride;
        }
        uint4 keys = __ldg(reinterpret_cast<const uint4 *>(k));
        uint4 values = __ldg(reinterpret_cast<const uint4 *>(k + KVHalf));
        float kf[Vec], vf[Vec];
        bf16x8ToFloat(keys, kf);
        bf16x8ToFloat(values, vf);
#pragma unroll
        for (int i = 0; i < N; i++) {
            float dot = 0.f;
#pragma unroll
            for (int j = 0; j < Vec; j++)
                dot += q[i][j] * kf[j];
#pragma unroll
            for (int j = 8; j; j >>= 1)
                dot += __shfl_xor_sync(mask, dot, j, 16);
            float score = dot * 0.0883883476483f;
            float newMax = fmaxf(mx[i], score), a = __expf(mx[i] - newMax), p = __expf(score - newMax);
            den[i] = den[i] * a + p;
#pragma unroll
            for (int j = 0; j < Vec; j++)
                acc[i][j] = acc[i][j] * a + p * vf[j];
            mx[i] = newMax;
        }
    }
    __shared__ float val[Groups][D], stats[Groups][2];
#pragma unroll
    for (int i = 0; i < N; i++) {
        if (i)
            __syncthreads();
        if (!lane) {
            stats[grp][0] = mx[i];
            stats[grp][1] = den[i];
        }
        for (int j = 0; j < Vec / 4; ++j)
            reinterpret_cast<float4 *>(val[grp])[lane * Vec / 4 + j] = reinterpret_cast<float4 *>(acc[i])[j];
        __syncthreads();
        if (tid < D) {
            float peak = -INFINITY;
            for (int w = 0; w < Groups; ++w)
                peak = fmaxf(peak, stats[w][0]);
            float sum = 0.f, mass = 0;
#pragma unroll
            for (int w = 0; w < Groups; ++w) {
                float a = stats[w][1] > 0 ? __expf(stats[w][0] - peak) : 0.f;
                sum += val[w][tid] * a;
                mass += stats[w][1] * a;
            }
            if constexpr (Splits == 1) {
                B res = B(sum / mass);
                out[r * Q + (h + i) * D + tid] = res;
                if (mirror)
                    mirror[r * Q + (h + i) * D + tid] = res;
            } else {
                auto *dst = partial + ((r * QH + h + i) * Splits + split) * (D + 2);
                dst[tid] = sum;
                if (!tid) {
                    dst[D] = peak;
                    dst[D + 1] = mass;
                }
            }
        }
    }
}
template <int Splits, bool Half = false>
__global__ void draftMerge(const float *p, B *out, B *mirror = nullptr) {
    constexpr int QH = Half ? 16 : 32;
    int j = threadIdx.x;
    p += blockIdx.x * Splits * (D + 2);
    float mx = -INFINITY, s = 0, den = 0;
    for (int i = 0; i < Splits; ++i)
        mx = fmaxf(mx, p[i * (D + 2) + D]);
#pragma unroll
    for (int i = 0; i < Splits; ++i) {
        const auto *v = p + i * (D + 2);
        float a = __expf(v[D] - mx);
        s += a * v[j];
        den += a * v[D + 1];
    }
    int r = blockIdx.x / QH, h = blockIdx.x % QH;
    B res = B(s / den);
    out[r * Q + h * D + j] = res;
    if (mirror)
        mirror[r * Q + h * D + j] = res;
}
#else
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

#endif
#ifndef FASTMUSE_SM75
__global__ void top(const B *scores, Result *tmp) {
    using Sort = cub::BlockRadixSort<float, 256, 8, int>;
    __shared__ typename Sort::TempStorage storage;
    int ids[8];
    float vals[8];
    int row = blockIdx.y;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int i = blockIdx.x * Tile + threadIdx.x * 8 + j;
        ids[j] = i;
        vals[j] = i < Vocab ? float(scores[row * Vocab + i]) : -INFINITY;
    }
    Sort(storage).SortDescendingBlockedToStriped(vals, ids);
    if (threadIdx.x < Top)
        tmp[(row * Tiles + blockIdx.x) * Top + threadIdx.x] = {ids[0], vals[0]};
}
#endif
template <int Count, int K, bool ApplyCap> __global__ void mergeTop(const Result *tmp, Result *out) {
    constexpr int Items = 8;
    static_assert(Count * K <= Items * 256);
    using Sort = cub::BlockRadixSort<float, 256, Items, int>;
    __shared__ typename Sort::TempStorage storage;
    int ids[Items];
    float vals[Items];
    int row = blockIdx.y;
#pragma unroll
    for (int j = 0; j < Items; j++) {
        int i = threadIdx.x * Items + j;
        Result r = i < Count * K ? tmp[row * Count * K + i] : Result{-1, -INFINITY};
        ids[j] = r.token;
        vals[j] = r.score;
    }
    Sort(storage).SortDescendingBlockedToStriped(vals, ids);
    if (threadIdx.x < K)
        out[row * K + threadIdx.x] = {ids[0], ApplyCap ? softcap(vals[0]) : vals[0]};
}
__global__ void selectDraft(const B *pred, const B *succ, const B *features, const Result *top16,
                            const Row *anchors, Row *proposals, int width) {
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int start = blockIdx.x * width;
    Row anchor = anchors[blockIdx.x];
    if (!pred) {
        if (tid < width)
            proposals[start + tid] = tid ? Row{top16[(blockIdx.x * (width - 1) + tid - 1) * Top].token,
                                               anchor.slot, anchor.pos + tid}
                                         : anchor;
        return;
    }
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
#ifdef FASTMUSE_SM75
namespace {
// Apply the CPU's soft cap before ranking. It can turn different raw
// logits into ties. Stable radix order then preserves the token-ID tie
// break both within and across tiles. The host still does top-p and RNG.
constexpr int SampleTile = 4096, SampleTiles = (Vocab + SampleTile - 1) / SampleTile;
constexpr int HalfSampleTiles = (Vocab / 2 + SampleTile - 1) / SampleTile;
constexpr int HalfTiles = (Vocab / 2 + Tile - 1) / Tile;
static_assert(2 * HalfSampleTiles * SampleTop * sizeof(Result) <= 32 * 130 * sizeof(float));
static_assert(Vocab / 2 % SampleTile == 0 || Vocab / 2 % SampleTile >= SampleTop);
static_assert(Vocab / 2 % Tile == 0 || Vocab / 2 % Tile >= Top);
template <int K, int Size, bool Capped>
__global__ void rankTile(const B *scores, const uint16_t *rank, const float *table, Result *tiles,
                         int cols = Vocab, int stride = Vocab, int tokenOffset = 0, int tileOffset = 0,
                         int totalTiles = 0) {
    constexpr int Items = Size / 256;
    static_assert(Size % 256 == 0 && Size <= 65536);
    using Sort = cub::BlockRadixSort<unsigned, 256, Items>;
    __shared__ typename Sort::TempStorage storage;
    unsigned keys[Items];
    int base = blockIdx.x * Size;
    auto *row = scores + size_t(blockIdx.y) * stride;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        unsigned i = threadIdx.x * Items + j, order = 0;
        if (base + i < cols) {
            unsigned raw = __bfloat16_as_ushort(row[base + i]);
            if constexpr (Capped)
                order = rank[raw];
            else
                order = (raw & 0x7fff) ? (raw & 0x8000 ? ~raw : raw ^ 0x8000) : 0x8000;
        }
        keys[j] = (order << 16) | i;
    }
    Sort(storage).SortDescendingBlockedToStriped(keys, 16, 32);
    if (threadIdx.x < K) {
        int idx = base + (keys[0] & 0xffff);
        B v = row[idx];
        float value = Capped ? table[__bfloat16_as_ushort(v)] : float(v);
        int numTiles = totalTiles ? totalTiles : gridDim.x;
        tiles[(blockIdx.y * numTiles + tileOffset + blockIdx.x) * K + threadIdx.x] = {tokenOffset + idx, value};
    }
}
} // namespace
void shortlist(Device &d, int count) {
    auto &t = d.t;
    auto *tmp = reinterpret_cast<Result *>(t.partial);
    if (d.sent) {
        auto &peer = *d.peer;
        forkPeer(d);
        rankTile<SampleTop, SampleTile, true><<<dim3(HalfSampleTiles, count), 256, 0, peer.stream>>>(
            peer.t.scores, peer.t.cappedOrder, peer.t.softcapTable, tmp, Vocab / 2, Vocab / 2, Vocab / 2,
            HalfSampleTiles, 2 * HalfSampleTiles);
        GPU(cudaSetDevice(d.device));
        rankTile<SampleTop, SampleTile, true><<<dim3(HalfSampleTiles, count), 256, 0, d.stream>>>(
            t.scores, t.cappedOrder, t.softcapTable, tmp, Vocab / 2, Vocab, 0, 0, 2 * HalfSampleTiles);
        joinPeer(d);
        mergeTop<2 * HalfSampleTiles, SampleTop, false><<<dim3(1, count), 256, 0, d.stream>>>(tmp, t.choices);
        return;
    }
    rankTile<SampleTop, SampleTile, true>
        <<<dim3(SampleTiles, count), 256, 0, d.stream>>>(t.scores, t.cappedOrder, t.softcapTable, tmp);
    mergeTop<SampleTiles, SampleTop, false><<<dim3(1, count), 256, 0, d.stream>>>(tmp, t.choices);
}
#endif
void draftPlan(Device &d, Allocation &space, const Layout &layout) {
    int m = layout.rows, outputs = bucket(layout.outputs);
    auto &w = d.draft;
    w.capacity = layout.draftKv;
#ifdef FASTMUSE_SM75
    int kvWidth = d.sent ? DraftKV : 2 * DraftKV;
    int tileSlots = d.sent ? 2 * HalfTiles : Tiles;
#else
    int kvWidth = 2 * DraftKV;
    int tileSlots = Tiles;
#endif
    for (auto &l : w.layers)
        l.cache = space.take<B>(size_t(d.batch) * w.capacity * kvWidth);
    w.features = space.take<B>(size_t(m) * DraftLayers * H);
    if (w.selector) {
        w.dynamic = space.take<B>(outputs * Dynamic);
        w.projection = space.take<B>(outputs * Rank);
    }
    w.anchors = space.take<Row>(d.batch);
    w.candidates = space.take<Result>(outputs * Top);
    w.tiles = space.take<Result>(outputs * Top * tileSlots);
}
void appendDraft(Device &d, int m) {
    auto &w = d.draft;
    auto &a = d.t;
#ifdef FASTMUSE_SM75
    if (d.sent) {
        auto &peer = *d.peer;
        bool smallRows = m <= TuringSmallRows;
        if (smallRows) {
            forkPeer(d);
            draftLinear(peer, peer.draft.features, w.otherFc, a.proj + H / 2, m, H / 2, H * DraftLayers, H);
            GPU(cudaSetDevice(d.device));
            draftLinear(d, w.features, w.fc, a.proj, m, H / 2, H * DraftLayers, H);
            joinPeer(d);
            normalize<><<<m, 512, 0, d.stream>>>(a.proj, w.hiddenNorm, a.x, 0, peerNormBuffer(d));
            forkPeer(d);
            for (int i = 0; i < DraftLayers; ++i) {
                auto &l = w.layers[i];
                draftLinear(peer, peerNormBuffer(d), l.otherKv(), peer.t.packed, m, DraftKV, H, DraftKV);
                positions<true, true><<<dim3(m, 2), 128, 0, peer.stream>>>(
                    peer.t.packed, nullptr, l.knorm, peer.draft.layers[i].cache, peer.t.row, w.capacity, 1);
            }
            GPU(cudaSetDevice(d.device));
            for (int i = 0; i < DraftLayers; ++i) {
                auto &l = w.layers[i];
                draftLinear(d, a.x, l.kv(), a.packed, m, DraftKV, H, DraftKV);
                positions<true, true><<<dim3(m, 2), 128, 0, d.stream>>>(a.packed, nullptr, l.knorm, l.cache,
                                                                        a.row, w.capacity, 1);
            }
            joinPeer(d);
            return;
        }
        runDraftFcPrefill(d, m);
        GPU(cudaSetDevice(peer.device));
        B *normLocal = peer.t.x + size_t(m) * H;
        copyPeerBytes(peer, w.hiddenNorm, normLocal, H / 8);
        normalize<><<<m, 512, 0, peer.stream>>>(peer.t.proj, normLocal, peer.t.x);
        for (int i = 0; i < DraftLayers; ++i) {
            auto &l = w.layers[i];
            runDraftKvPrefill(peer, peer.t.x, l.otherKv(), peer.t.packed, m, i == 0);
            positions<true, true><<<dim3(m, 2), 128, 0, peer.stream>>>(
                peer.t.packed, nullptr, l.knorm, peer.draft.layers[i].cache, peer.t.row, w.capacity, 1);
        }
        GPU(cudaSetDevice(d.device));
        normalize<><<<m, 512, 0, d.stream>>>(a.proj, w.hiddenNorm, a.x);
        for (int i = 0; i < DraftLayers; ++i) {
            auto &l = w.layers[i];
            runDraftKvPrefill(d, a.x, l.kv(), a.packed, m, i == 0);
            positions<true, true>
                <<<dim3(m, 2), 128, 0, d.stream>>>(a.packed, nullptr, l.knorm, l.cache, a.row, w.capacity, 1);
        }
        joinPeer(d);
        return;
    }
#endif
    densePair(d, w.features, w.fc, w.otherFc, a.proj, m, H, H * DraftLayers);
    normalize<><<<m, 512, 0, d.stream>>>(a.proj, w.hiddenNorm, a.x);
    for (auto &l : w.layers) {
        dense(d, a.x, l.kv(), a.packed, m, DraftKV * 2, H);
        positions<true>
            <<<dim3(m, 4), 128, 0, d.stream>>>(a.packed, nullptr, l.knorm, l.cache, a.row, w.capacity, 1);
    }
}
static void draftFfn(Device &d, DraftLayer &l, int m, bool warm) {
    auto &a = d.t;
#ifdef FASTMUSE_SM75
    if (d.sent) {
        auto &peer = *d.peer;
        forkPeer(d);
        draftGateUp(peer, peerNormBuffer(d), l.otherGate, peer.t.mid + F / 2, a.mid + F / 2, m);
        GPU(cudaSetDevice(d.device));
        draftGateUp(d, a.proj, l.gateup, a.mid, peer.t.mid, m);
        barrierPeer(d);
        GPU(cudaSetDevice(peer.device));
        draftLinear(peer, peer.t.mid, l.otherDown, a.proj + H / 2, m, H / 2, F, H);
        GPU(cudaSetDevice(d.device));
        draftLinear(d, a.mid, l.down, a.proj, m, H / 2, F, H);
        joinPeer(d);
        return;
    }
#endif
    densePair(d, a.proj, l.gateup, l.otherGate, a.gateup, m, 2 * F, H);
    if (!warm)
        activate(d, m, false);
    densePair(d, a.mid, l.down, l.otherDown, a.proj, m, H, F);
}
void propose(Device &d, int batch, int width) {
    auto &w = d.draft;
    auto &a = d.t;
    int m = batch * width;
    auto stream = d.stream;
    if (d.gg.target == GGLayout::Native)
        ggEmbed(d, w.anchors, a.hidden, m, width);
#ifdef FASTMUSE_SM75
    else if (d.gg.target == GGLayout::Q8Tiles)
        embedQ8<<<m, 256, 0, stream>>>(d.model.embed, a.hidden, w.anchors, width);
#endif
    else
        embed<<<m, 256, 0, stream>>>(d.model.embed, a.hidden, w.anchors, width);
    for (int li = 0; li < DraftLayers; ++li) {
        auto &l = w.layers[li];
        for (int j = 0; j < 2; j++) {
#ifdef FASTMUSE_SM75
            B *peerIn = d.sent ? peerNormBuffer(d) : nullptr;
#else
            B *peerIn = nullptr;
#endif
            normalize<>
                <<<m, 512, 0, stream>>>(a.hidden, j ? l.post : l.pre, l.kernel[j] ? a.x : a.proj, 0, peerIn);
            if (l.kernel[j]) {
                densePair(d, a.x, l.kernel[j], l.otherKernel[j], w.dynamic, m, Dynamic, H, peerIn != nullptr);
                convolve<<<dim3(H / 256, m), 256, 0, stream>>>(a.x, w.dynamic, l.base[j], a.proj, width, 0,
                                                               peerIn);
            }
            if (!j) {
#ifdef FASTMUSE_SM75
                if (d.sent) {
                    auto &peer = *d.peer;
                    forkPeer(d);
                    draftLinear(peer, peerIn, l.otherQkv, peer.t.packed, m, DraftQKV / 2, H, DraftQKV / 2);
                    positions<false, true><<<dim3(m, 6), 128, 0, peer.stream>>>(
                        peer.t.packed, l.qnorm, l.knorm, nullptr, w.anchors, w.capacity, width);
                    if (m <= 16) {
                        draftGrouped<4, true, 16><<<dim3(4 * m, 4), 256, 0, peer.stream>>>(
                            peer.t.packed, peer.draft.layers[li].cache, w.anchors, w.capacity, width,
                            peer.t.mid + Q / 2, peer.t.partial, a.attention + Q / 2);
                        draftMerge<4, true><<<16 * m, 128, 0, peer.stream>>>(peer.t.partial, peer.t.mid + Q / 2,
                                                                             a.attention + Q / 2);
                    } else {
                        draftGrouped<1, true, 16><<<4 * m, 256, 0, peer.stream>>>(
                            peer.t.packed, peer.draft.layers[li].cache, w.anchors, w.capacity, width,
                            peer.t.mid + Q / 2, nullptr, a.attention + Q / 2);
                    }
                    GPU(cudaSetDevice(d.device));
                    draftLinear(d, a.proj, l.qkv, a.packed, m, DraftQKV / 2, H, DraftQKV / 2);
                    positions<false, true><<<dim3(m, 6), 128, 0, stream>>>(a.packed, l.qnorm, l.knorm, nullptr,
                                                                           w.anchors, w.capacity, width);
                    if (m <= 16) {
                        draftGrouped<4, true, 16>
                            <<<dim3(4 * m, 4), 256, 0, stream>>>(a.packed, l.cache, w.anchors, w.capacity,
                                                                 width, a.attention, a.partial, peer.t.mid);
                        draftMerge<4, true><<<16 * m, 128, 0, stream>>>(a.partial, a.attention, peer.t.mid);
                    } else {
                        draftGrouped<1, true, 16><<<4 * m, 256, 0, stream>>>(
                            a.packed, l.cache, w.anchors, w.capacity, width, a.attention, nullptr, peer.t.mid);
                    }
                    barrierPeer(d);
                    GPU(cudaSetDevice(peer.device));
                    draftLinear(peer, peer.t.mid, l.otherO, a.proj + H / 2, m, H / 2, Q, H);
                    GPU(cudaSetDevice(d.device));
                    draftLinear(d, a.attention, l.o, a.proj, m, H / 2, Q, H);
                    joinPeer(d);
                } else
#endif
                {
                    densePair(d, a.proj, l.qkv, l.otherQkv, a.packed, m, DraftQKV, H);
                    positions<false><<<dim3(m, 12), 128, 0, stream>>>(a.packed, l.qnorm, l.knorm, nullptr,
                                                                      w.anchors, w.capacity, width);
#ifdef FASTMUSE_SM75
                    if (m <= 16) {
                        draftGrouped<4, false, 16><<<dim3(8 * m, 4), 256, 0, stream>>>(
                            a.packed, l.cache, w.anchors, w.capacity, width, a.attention, a.partial);
                        draftMerge<4><<<32 * m, 128, 0, stream>>>(a.partial, a.attention);
                    } else {
                        draftGrouped<1, false, 16><<<8 * m, 256, 0, stream>>>(
                            a.packed, l.cache, w.anchors, w.capacity, width, a.attention, nullptr);
                    }
#else
                    draftAttention<<<dim3(32, m), 128, 0, stream>>>(a.packed, l.cache, w.anchors, w.capacity,
                                                                    width, a.attention);
#endif
                    densePair(d, a.attention, l.o, l.otherO, a.proj, m, H, Q);
                }
            } else {
                draftFfn(d, l, m, false);
            }
            if (l.kernel[j])
                convolve<<<dim3(H / 256, m), 256, 0, stream>>>(a.proj, w.dynamic, l.base[j], a.hidden, width,
                                                               1);
            else
                residual<<<m * H / 256, 256, 0, stream>>>(a.hidden, a.proj, m * H);
        }
    }
    int n = m - batch;
#ifdef FASTMUSE_SM75
    if (d.sent) {
        auto &peer = *d.peer;
        normalize<true><<<n, 512, 0, stream>>>(a.hidden, w.norm, a.selected, width, peerNormBuffer(d));
        forkPeer(d);
        vocabLinear(peer, peerNormBuffer(d), d.model.otherHead, peer.t.scores, n, Vocab / 2);
        rankTile<Top, Tile, false>
            <<<dim3(HalfTiles, n), 256, 0, peer.stream>>>(peer.t.scores, nullptr, nullptr, w.tiles, Vocab / 2,
                                                          Vocab / 2, Vocab / 2, HalfTiles, 2 * HalfTiles);
        GPU(cudaSetDevice(d.device));
        if (w.selector)
            dense(d, a.selected, w.selector, w.projection, n, Rank, H);
        vocabLinear(d, a.selected, d.model.head, a.scores, n, Vocab);
        rankTile<Top, Tile, false><<<dim3(HalfTiles, n), 256, 0, stream>>>(
            a.scores, nullptr, nullptr, w.tiles, Vocab / 2, Vocab, 0, 0, 2 * HalfTiles);
        joinPeer(d);
        mergeTop<2 * HalfTiles, Top, true><<<dim3(1, n), 256, 0, stream>>>(w.tiles, w.candidates);
        selectDraft<<<batch, 512, 0, stream>>>(w.pred, w.succ, w.projection, w.candidates, w.anchors, a.row,
                                               width);
        return;
    }
#endif
    normalize<true><<<n, 512, 0, stream>>>(a.hidden, w.norm, a.selected, width);
    if (w.selector)
        dense(d, a.selected, w.selector, w.projection, n, Rank, H);
    dense(d, a.selected, d.model.head, a.scores, n, Vocab, H);
#ifdef FASTMUSE_SM75
    rankTile<Top, Tile, false><<<dim3(Tiles, n), 256, 0, stream>>>(a.scores, nullptr, nullptr, w.tiles);
#else
    top<<<dim3(Tiles, n), 256, 0, stream>>>(a.scores, w.tiles);
#endif
    mergeTop<Tiles, Top, true><<<dim3(1, n), 256, 0, stream>>>(w.tiles, w.candidates);
    selectDraft<<<batch, 512, 0, stream>>>(w.pred, w.succ, w.projection, w.candidates, w.anchors, a.row, width);
}

void warmDense(Device &d, int m, int outputs) {
    auto &t = d.t;
    auto &w = d.draft;
#ifndef FASTMUSE_SM75
    // Capture the activation bindings for native GGUF once per row count.
    // All layers share the tile buffer and read their own compressed blocks.
    if (d.gg.prefill) {
        auto &l = d.model.layer[0];
        for (int n = ggRows(GGPrefillMin); n <= m; n = ggRows(n + 1)) {
            project(d, l.qkv, t.x, t.packed, n);
            project(d, l.o, t.attention, t.proj, n);
            project(d, l.gateup, t.x, t.gateup, n);
            project(d, l.down, t.mid, t.proj, n);
        }
    }
#endif
    for (int n = 1; n <= m; n = n < 4 ? n + 1 : 2 * n) {
        if (n <= outputs)
            dense(d, t.selected, d.model.head, t.scores, n, Vocab, H);
        if (!w.fc)
            continue;

#ifdef FASTMUSE_SM75
        if (d.sent) {
            auto &peer = *d.peer;
            bool smallRows = n <= TuringSmallRows;
            if (smallRows)
                densePair(d, w.features, w.fc, w.otherFc, t.proj, n, H, H * DraftLayers);
            else
                runDraftFcPrefill(d, n);
            forkPeer(d);
            for (int i = 0; i < DraftLayers; ++i) {
                auto &l = w.layers[i];
                if (smallRows)
                    draftLinear(peer, peerNormBuffer(d), l.otherKv(), peer.t.packed, n, DraftKV, H, DraftKV);
                else
                    runDraftKvPrefill(peer, peer.t.x, l.otherKv(), peer.t.packed, n, i == 0);
            }
            GPU(cudaSetDevice(d.device));
            for (int i = 0; i < DraftLayers; ++i) {
                auto &l = w.layers[i];
                if (smallRows)
                    draftLinear(d, t.x, l.kv(), t.packed, n, DraftKV, H, DraftKV);
                else
                    runDraftKvPrefill(d, t.x, l.kv(), t.packed, n, i == 0);
            }
            joinPeer(d);
        } else
#endif
        {
            densePair(d, w.features, w.fc, w.otherFc, t.proj, n, H, H * DraftLayers);
            for (auto &l : w.layers)
                dense(d, t.x, l.kv(), t.packed, n, DraftKV * 2, H);
        }
        if (n > outputs)
            continue;
        for (auto &l : w.layers) {
            if (l.kernel[0]) {
                densePair(d, t.x, l.kernel[0], l.otherKernel[0], w.dynamic, n, Dynamic, H);
                densePair(d, t.x, l.kernel[1], l.otherKernel[1], w.dynamic, n, Dynamic, H);
            }
            densePair(d, t.proj, l.qkv, l.otherQkv, t.packed, n, DraftQKV, H);
            densePair(d, t.attention, l.o, l.otherO, t.proj, n, H, Q);
            draftFfn(d, l, n, true);
        }
        if (w.selector)
            dense(d, t.selected, w.selector, w.projection, n, Rank, H);
    }
    GPU(cudaStreamSynchronize(d.stream));
}
} // namespace fastmuse
