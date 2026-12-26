#pragma once

// Reuse each 16-token KV tile across up to eight query rows.
// The softmax, accumulators and split-K partials stay in FP32.
template <int Splits, bool Half>
__global__ void draftGroupedWMMA(const B *__restrict__ qkv, const B *__restrict__ cache,
                                 const Row *__restrict__ rows, int cap, int width,
                                 float *__restrict__ partial) {
    using namespace nvcuda::wmma;
    using Left = fragment<matrix_a, 16, 16, 16, __half, row_major>;
    using Right = fragment<matrix_b, 16, 16, 16, __half, col_major>;
    using RightV = fragment<matrix_b, 16, 16, 16, __half, row_major>;
    using Acc = fragment<accumulator, 16, 16, 16, float>;
    constexpr int QH = Half ? 16 : 32;
    constexpr int KVH = Half ? 4 : 8;
    constexpr int KVHalf = Half ? DraftKV / 2 : DraftKV;
    constexpr int QKVStride = Half ? DraftQKV / 2 : DraftQKV;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kv = blockIdx.x % KVH;
    const int rg = blockIdx.x / KVH;
    const int r0 = rg * 8;
    const int split = blockIdx.y;

    const Row anchor = rows[0];
    const int minStart = max(0, anchor.pos + r0 - Window + 1);
    const int maxStart = max(0, anchor.pos + min(r0 + 7, width - 1) - Window + 1);
    const int end = anchor.pos + width;
    const int totalTokens = end - minStart;
    const int totalTiles = (totalTokens + 15) >> 4;
    const int activeSplits = min(Splits, max(1, (totalTiles + 1) >> 1));
    if (split >= activeSplits)
        return;

    const int lo = (totalTiles * split) / activeSplits;
    const int hi = (totalTiles * (split + 1)) / activeSplits;
    const int rr = (lane & 1) + ((lane & 16) >> 2) + ((lane & 4) << 1);
    const int cc = lane & 10;

    __shared__ __align__(32) __half sK[2][16][128];
    __shared__ __align__(32) __half sV[2][16][128];
    auto cvt4 = [](uint4 v) {
        return make_uint4(draftBf2Half2(v.x), draftBf2Half2(v.y), draftBf2Half2(v.z), draftBf2Half2(v.w));
    };

    for (int idx = tid; idx < 32 * 16; idx += 64) {
        int qr = idx >> 4, d8 = idx & 15;
        int r = min(r0 + (qr >> 2), width - 1);
        int qh = kv * 4 + (qr & 3);
        uint4 v = cvt4(__ldg(reinterpret_cast<const uint4 *>(qkv + size_t(r) * QKVStride + qh * D + d8 * 8)));
        reinterpret_cast<uint4 *>(qr < 16 ? &sK[0][qr][0] : &sV[0][qr - 16][0])[d8] = v;
    }
    __syncthreads();

    Left query[8];
    Acc acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        load_matrix_sync(query[j], warp == 0 ? &sK[0][0][j * 16] : &sV[0][0][j * 16], D);
        fill_fragment(acc[j], 0.f);
    }
    __syncthreads();

    const B *past = cache + size_t(anchor.slot) * cap * (2 * KVHalf) + kv * D;
    const B *blockBase = qkv + QH * D + kv * D;
    auto loadTile = [&](int t, uint4 kvR[4], uint4 vvR[4]) {
        int baseTok = minStart + t * 16;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            int idx = tid + u * 64;
            int tr = idx >> 4, d8 = idx & 15;
            int tok = baseTok + tr;
            if (tok < anchor.pos) {
                const B *kp = past + size_t(tok % cap) * (2 * KVHalf) + d8 * 8;
                kvR[u] = __ldg(reinterpret_cast<const uint4 *>(kp));
                vvR[u] = __ldg(reinterpret_cast<const uint4 *>(kp + KVHalf));
            } else if (tok < end) {
                const B *kp = blockBase + size_t(tok - anchor.pos) * QKVStride + d8 * 8;
                kvR[u] = __ldg(reinterpret_cast<const uint4 *>(kp));
                vvR[u] = __ldg(reinterpret_cast<const uint4 *>(kp + KVHalf));
            } else {
                kvR[u] = make_uint4(0, 0, 0, 0);
                vvR[u] = make_uint4(0, 0, 0, 0);
            }
        }
    };
    auto storeTile = [&](int st, const uint4 kvR[4], const uint4 vvR[4]) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            int idx = tid + u * 64;
            int tr = idx >> 4, d8 = idx & 15;
            reinterpret_cast<uint4 *>(&sK[st][tr][0])[d8] = cvt4(kvR[u]);
            reinterpret_cast<uint4 *>(&sV[st][tr][0])[d8] = cvt4(vvR[u]);
        }
    };

    const int qRow0 = warp * 16 + rr;
    const int qRow1 = qRow0 + 2;
    const int myStart[2] = {max(0, anchor.pos + min(r0 + (qRow0 >> 2), width - 1) - Window + 1),
                            max(0, anchor.pos + min(r0 + (qRow1 >> 2), width - 1) - Window + 1)};
    float mx[2] = {-INFINITY, -INFINITY}, sum[2]{};
    constexpr float kScaleLog2 = 1.4426950408889634f * 0.08838834764831845f;

    if (lo < hi) {
        uint4 kr[4], vr[4];
        loadTile(lo, kr, vr);
        storeTile(0, kr, vr);
    }
    __syncthreads();
    int stage = 0;

#pragma unroll 1
    for (int t = lo; t < hi; ++t) {
        uint4 nkr[4], nvr[4];
        const bool hasNext = (t + 1 < hi);
        if (hasNext)
            loadTile(t + 1, nkr, nvr);
        Acc score;
        fill_fragment(score, 0.f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            Right kf;
            load_matrix_sync(kf, &sK[stage][0][j * 16], D);
            mma_sync(score, query[j], kf, score);
        }
        if (hasNext)
            storeTile(stage ^ 1, nkr, nvr);

        const int tileTok0 = minStart + t * 16;
        const bool interior = (tileTok0 >= maxStart && tileTok0 + 16 <= end);
        float decay[2];
        unsigned probs[2][2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float a[4], peak = mx[i];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float z = score.x[i * 2 + (j & 1) + (j & 2) * 2] * kScaleLog2;
                if (interior) {
                    a[j] = z;
                } else {
                    int tok = tileTok0 + cc + (j & 1) + (j & 2) * 2;
                    a[j] = (tok >= myStart[i] && tok < end) ? z : -INFINITY;
                }
                peak = fmaxf(peak, a[j]);
            }
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 8));
            decay[i] = exp2f(mx[i] - peak);
            mx[i] = peak;
            float total = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a[j] = exp2f(a[j] - peak);
                total += a[j];
            }
            total += __shfl_xor_sync(0xffffffffu, total, 2);
            total += __shfl_xor_sync(0xffffffffu, total, 8);
            sum[i] = sum[i] * decay[i] + total;
            __half2 p0 = __floats2half2_rn(a[0], a[1]), p1 = __floats2half2_rn(a[2], a[3]);
            probs[i][0] = *reinterpret_cast<unsigned *>(&p0);
            probs[i][1] = *reinterpret_cast<unsigned *>(&p1);
        }
        if (__any_sync(0xffffffffu, decay[0] != 1.f || decay[1] != 1.f)) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    acc[j].x[i] *= decay[(i & 2) >> 1];
        }
        Left p;
        auto *frag = reinterpret_cast<unsigned *>(p.x);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            unsigned self = (lane & 2) ? probs[1][j] : probs[0][j];
            unsigned pass = (lane & 2) ? probs[0][j] : probs[1][j];
            unsigned pair = __shfl_xor_sync(0xffffffffu, pass, 2);
            unsigned lo_w = (lane & 2) ? pair : self, hi_w = (lane & 2) ? self : pair;
            unsigned a = __shfl_xor_sync(0xffffffffu, lo_w, 8), b = __shfl_xor_sync(0xffffffffu, hi_w, 8);
            frag[2 * j] = (lane & 8) ? a : lo_w;
            frag[2 * j + 1] = (lane & 8) ? b : hi_w;
            frag[2 * j + 4] = (lane & 8) ? lo_w : a;
            frag[2 * j + 5] = (lane & 8) ? hi_w : b;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            RightV vf;
            load_matrix_sync(vf, &sV[stage][0][j * 16], D);
            mma_sync(acc[j], p, vf, acc[j]);
        }
        if (hasNext) {
            stage ^= 1;
            __syncthreads();
        }
    }

    float *dst = partial + (((rg * KVH + kv) * 2 + warp) * Splits + split) * 16 * (D + 2);
#pragma unroll
    for (int j = 0; j < 8; ++j)
        store_matrix_sync(dst + j * 16, acc[j], D + 2, mem_row_major);
    if (!cc) {
        dst[rr * (D + 2) + D] = mx[0];
        dst[rr * (D + 2) + D + 1] = sum[0];
        dst[(rr + 2) * (D + 2) + D] = mx[1];
        dst[(rr + 2) * (D + 2) + D + 1] = sum[1];
    }
}

template <int Splits, bool Half>
__global__ void draftMergeWMMA(const float *__restrict__ partial, const Row *__restrict__ rows, int width,
                               B *out, B *mirror = nullptr, B *first = nullptr, B *second = nullptr,
                               bool halfOut = false) {
    constexpr int QH = Half ? 16 : 32;
    constexpr int KVH = Half ? 4 : 8;
    const int lane = threadIdx.x;
    const int r = blockIdx.x / QH, h = blockIdx.x % QH;
    const int rg = r >> 3, rLocal = r & 7, kv = h >> 2, qOff = h & 3;
    const int qr = (rLocal << 2) | qOff;
    const int wIdx = qr >> 4, rowInW = qr & 15;
    const Row anchor = rows[0];
    const int minStart = max(0, anchor.pos + rg * 8 - Window + 1);
    const int totalTiles = (anchor.pos + width - minStart + 15) >> 4;
    const int activeSplits = min(Splits, max(1, (totalTiles + 1) >> 1));

    const float *base = partial + (((rg * KVH + kv) * 2 + wIdx) * Splits) * 16 * (D + 2) + rowInW * (D + 2);
    constexpr int stride = 16 * (D + 2);
    float mx = -INFINITY;
    for (int s = 0; s < activeSplits; ++s)
        mx = fmaxf(mx, base[s * stride + D]);
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, den = 0.f;
    for (int s = 0; s < activeSplits; ++s) {
        const float *v = base + s * stride;
        float w = v[D + 1] > 0.f ? exp2f(v[D] - mx) : 0.f;
        float2 lo = __ldg(reinterpret_cast<const float2 *>(v + lane * 4));
        float2 hi = __ldg(reinterpret_cast<const float2 *>(v + lane * 4 + 2));
        s0 = fmaf(w, lo.x, s0);
        s1 = fmaf(w, lo.y, s1);
        s2 = fmaf(w, hi.x, s2);
        s3 = fmaf(w, hi.y, s3);
        den += w * v[D + 1];
    }
    float inv = 1.f / den;
    auto pack2 = [&](float a, float b) -> unsigned {
        __nv_bfloat162 bf = __floats2bfloat162_rn(a * inv, b * inv);
        if (halfOut) {
            __half2 hv = __float22half2_rn(__bfloat1622float2(bf));
            return *reinterpret_cast<const unsigned *>(&hv);
        }
        return *reinterpret_cast<const unsigned *>(&bf);
    };
    uint2 res = make_uint2(pack2(s0, s1), pack2(s2, s3));
    int idx = r * Q + h * D + lane * 4;
    *reinterpret_cast<uint2 *>(out + idx) = res;
    if (mirror)
        *reinterpret_cast<uint2 *>(mirror + idx) = res;
    if (first) {
        *reinterpret_cast<uint2 *>(first + idx) = res;
        *reinterpret_cast<uint2 *>(second + idx) = res;
    }
}

// Each split stores eight rows of partials per query head. For widths above
// eight, two groups share the same scratch budget by halving their split count.
constexpr int DraftWmmaMinCapacity = 4096;
template <bool Half> constexpr int DraftSplits = Half ? 60 : 20;

template <bool Half, int Groups>
static void runDraftWMMA(Device &rank, const B *qkv, const B *cache, const Row *anchors, int cap, int width,
                         float *partial, B *out, B *mirror, B *first, B *second, bool halfOut) {
    // Layout caps draftKv at Window + rows, so this dispatch implies enough partial rows.
    static_assert(DraftWmmaMinCapacity >= Window + 8 * DraftSplits<Half>);
    constexpr int Splits = DraftSplits<Half> / Groups;
    constexpr int KVH = Half ? 4 : 8;
    draftGroupedWMMA<Splits, Half>
        <<<dim3(KVH * Groups, Splits), 64, 0, rank.stream>>>(qkv, cache, anchors, cap, width, partial);
    draftMergeWMMA<Splits, Half>
        <<<4 * KVH * width, 32, 0, rank.stream>>>(partial, anchors, width, out, mirror, first, second, halfOut);
}

template <bool Half, class Load> static void loadDraftWMMA(Load load) {
    constexpr int Splits = DraftSplits<Half>;
    load(draftGroupedWMMA<Splits, Half>);
    load(draftMergeWMMA<Splits, Half>);
    load(draftGroupedWMMA<Splits / 2, Half>);
    load(draftMergeWMMA<Splits / 2, Half>);
}
