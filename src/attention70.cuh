// A graph captured for a large cache also replays at short positions. Keep the
// original split count through 8K, then add one CTA per 128 cached tokens.
__device__ __forceinline__ int voltaActiveSplits(int tiles, int splits, int per) {
    int active = min(splits, (tiles + per - 1) / per);
    return splits <= 64 ? active : min(active, max(64, (tiles + 7) / 8));
}

// The INT4 path keeps FP32 partials in row order. WMMA fragments are
// opaque, so exchange scores and probabilities through shared memory.
template <int Heads>
__global__ void fractionalGroup(const B *packed, const B *keys, const B *values, const B *tail,
                                const Row *rows, int cap, bool local, int splits, float *out, float2 *stats) {
    using namespace nvcuda::wmma;
    using Left = fragment<matrix_a, 16, 16, 16, __half, row_major>;
    using Right = fragment<matrix_b, 16, 16, 16, __half, col_major>;
    using Acc = fragment<accumulator, 16, 16, 16, float>;
    int g = blockIdx.x, kv = g % Heads, l = threadIdx.x, h = l / 2, col = (l % 2) * 8;
    Row row = rows[g / Heads];
    int len = row.pos + 1, start = local ? max(0, len - Window) : 0;
    int count = (len + 15) / 16 - start / 16;
    int active = voltaActiveSplits(count, splits, 2);
    if (blockIdx.y >= active)
        return;
    int lo = start / 16 + count * blockIdx.y / active;
    int hi = start / 16 + count * (blockIdx.y + 1) / active;
    __shared__ __align__(32) float mat[256];
    __shared__ __align__(32) __half probs[256];
    float mx = -INFINITY, sum = 0, v[8][8]{};
    Left q[8];
    const B *query = packed + g / Heads * (Heads * Packed / 2) + kv * 16 * D;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        load_matrix_sync(q[j], reinterpret_cast<const __half *>(query) + j * 16, D);
    for (int i = lo; i < hi; ++i) {
        int t = (i * 16) % ((cap + 15) & ~15);
        size_t offset = (size_t(row.slot) * cap + t) * (Heads * D) + kv * 16 * D;
        auto *kp = reinterpret_cast<const __half *>(keys) + offset;
        auto *vp = reinterpret_cast<const __half *>(values) + offset;
        if (t == (cap & ~15)) {
            kp = reinterpret_cast<const __half *>(tail) + (row.slot * (2 * Heads) + kv) * 16 * D;
            vp = kp + Heads * 16 * D;
        }
        Acc score;
        fill_fragment(score, 0.f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            Right k;
            load_matrix_sync(k, kp + j * 256, 16);
            mma_sync(score, q[j], k, score);
        }
        store_matrix_sync(mat, score, 16, mem_row_major);
        __syncwarp();
        float z[8], peak = mx;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int tok = i * 16 + col + j;
            z[j] = tok >= start && tok < len ? mat[l * 8 + j] * (1.4426950408889634f * 0.08838834764831845f) : -INFINITY;
            peak = fmaxf(peak, z[j]);
        }
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 1));
        float decay = exp2f(mx - peak), denom = 0;
        mx = peak;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float p = exp2f(z[j] - peak);
            probs[l * 8 + j] = __float2half(p);
            denom += p;
        }
        sum = sum * decay + (denom + __shfl_xor_sync(0xffffffff, denom, 1));
        __syncwarp();
        Left p;
        load_matrix_sync(p, probs, 16);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            Right value;
            load_matrix_sync(value, vp + j * 256, 16);
            fill_fragment(score, 0.f);
            mma_sync(score, p, value, score);
            __syncwarp();
            store_matrix_sync(mat, score, 16, mem_row_major);
            __syncwarp();
#pragma unroll
            for (int k = 0; k < 8; ++k)
                v[j][k] = v[j][k] * decay + mat[l * 8 + k];
        }
        __syncwarp();
    }
    int part = (g * 16 + h) * splits + blockIdx.y;
    if (!col)
        stats[part] = make_float2(mx, sum);
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int k = 0; k < 8; ++k)
            out[part * D + j * 16 + col + k] = v[j][k];
}

// Each warp processes 16 GQA query heads against one common 16-key block.
// An SM70 FP32 accumulator lane owns two rows and two pairs of columns
// in each row. Bits 1 and 3 of the lane select the four column groups.
template <int Heads, bool Split>
__global__ void voltaGroup(const B *qkv, const B *keys, const B *values, const B *tail, const Row *rows,
                           int capacity, B *out, B *mirror, float *partial, float2 *stats, int m, bool local,
                           int splits, int per, B *first, B *second, bool halfOut) {
    using namespace nvcuda::wmma;
    using Left = fragment<matrix_a, 16, 16, 16, __half, row_major>;
    using Right = fragment<matrix_b, 16, 16, 16, __half, col_major>;
    using Acc = fragment<accumulator, 16, 16, 16, float>;
    const int lane = threadIdx.x;
    // Schedule longest causal rows first in unsplit prefill to eliminate the tail wave.
    const int g = Split ? int(blockIdx.x) : (Heads * m - 1 - int(blockIdx.x));
    const int r = g / Heads, kv = g % Heads;
    constexpr int stride = Heads * (Packed / 2), ld = Heads * D;
    const Row row = rows[r];
    int len = row.pos + 1, start = local ? max(0, len - Window) : 0;
    int tiles = ((len + 15) >> 4) - (start >> 4);
    int active = voltaActiveSplits(tiles, splits, per);
    if (blockIdx.y >= active)
        return;
    int lo = (start >> 4) + tiles * blockIdx.y / active;
    int hi = (start >> 4) + tiles * (blockIdx.y + 1) / active;
    int part = g * 16 * splits + blockIdx.y;
    int rr = (lane & 1) + ((lane & 16) >> 2) + ((lane & 4) << 1);
    int cc = lane & 10;
    size_t base = size_t(row.slot) * capacity * ld + kv * 16 * D;
    const auto *q = reinterpret_cast<const __half *>(qkv + r * stride + kv * 16 * D);
    const auto *k = reinterpret_cast<const __half *>(keys + base);
    const auto *v = reinterpret_cast<const __half *>(values + base);
    Left query[8];
    Acc acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        load_matrix_sync(query[j], q + 16 * j, D);
        fill_fragment(acc[j], 0.f);
    }
    // Inputs are nonpositive. Flush exponentials below FP32's normal
    // range before the FP16 probability conversion.
    auto exponent = [](float x) {
        if constexpr (Split)
            return exp2f(x);
        float value;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(value) : "f"(x));
        return value;
    };
    float mx[2] = {-INFINITY, -INFINITY}, sum[2]{};
    const int padded = (capacity + 15) & ~15;
    const int capMask = capacity & ~15;
    int pos = lo * 16 % padded;
    auto keyAt = [&](int offset) {
        if (tail && offset == capMask)
            return reinterpret_cast<const __half *>(tail) + (size_t(row.slot) * 2 * Heads + kv) * 16 * D;
        return k + size_t(offset) * ld;
    };
    constexpr float kScaleLog2 = 1.4426950408889634f * 0.08838834764831845f;
#pragma unroll 1
    for (int t = lo; t < hi; ++t) {
        const auto *kp = keyAt(pos);
        const auto *vp = (tail && pos == capMask) ? kp + Heads * 16 * D : v + size_t(pos) * ld;
        Right valuesTile[8];
        Acc score;
        fill_fragment(score, 0.f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            Right key;
            load_matrix_sync(key, kp + j * 256, 16);
            mma_sync(score, query[j], key, score);
            // Overlap the V load with score normalization.
            load_matrix_sync(valuesTile[j], vp + j * 256, 16);
        }
        float decay[2];
        unsigned probs[2][2];
        auto asBits = [](__half2 pair) { return *reinterpret_cast<unsigned *>(&pair); };
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float a[4], peak = mx[i];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int at = 16 * t + cc + (j & 1) + (j & 2) * 2;
                float z = score.x[i * 2 + (j & 1) + (j & 2) * 2] * kScaleLog2;
                a[j] = at >= start && at < len ? z : -INFINITY;
            }
            peak = fmaxf(peak, fmaxf(fmaxf(a[0], a[1]), fmaxf(a[2], a[3])));
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 2));
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 8));
            decay[i] = exponent(mx[i] - peak);
            mx[i] = peak;
            float total = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a[j] = exponent(a[j] - peak);
                total += a[j];
            }
            total += __shfl_xor_sync(0xffffffff, total, 2);
            total += __shfl_xor_sync(0xffffffff, total, 8);
            sum[i] = sum[i] * decay[i] + total;
            probs[i][0] = asBits(__floats2half2_rn(a[0], a[1]));
            probs[i][1] = asBits(__floats2half2_rn(a[2], a[3]));
        }
        // On Volta an A fragment holds an entire row. Lane bit 1
        // selects the accumulator row and bit 3 replicates the row.
        Left prob;
        auto *frag = reinterpret_cast<unsigned *>(prob.x);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            unsigned self = (lane & 2) ? probs[1][j] : probs[0][j];
            unsigned pass = (lane & 2) ? probs[0][j] : probs[1][j];
            unsigned pair = __shfl_xor_sync(0xffffffffu, pass, 2);
            unsigned lo = (lane & 2) ? pair : self;
            unsigned hi = (lane & 2) ? self : pair;
            unsigned a = __shfl_xor_sync(0xffffffffu, lo, 8);
            unsigned b = __shfl_xor_sync(0xffffffffu, hi, 8);
            frag[2 * j] = (lane & 8) ? a : lo;
            frag[2 * j + 1] = (lane & 8) ? b : hi;
            frag[2 * j + 4] = (lane & 8) ? lo : a;
            frag[2 * j + 5] = (lane & 8) ? hi : b;
        }
        if (__any_sync(0xffffffff, decay[0] != 1.f || decay[1] != 1.f)) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    acc[j].x[i] *= decay[(i & 2) >> 1];
        }
        pos = pos + 16 == padded ? 0 : pos + 16;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            mma_sync(acc[j], prob, valuesTile[j], acc[j]);
    }
    if constexpr (Split) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            store_matrix_sync(partial + part * D + j * 16, acc[j], D * splits, mem_row_major);
        if (!cc) {
            stats[part + rr * splits] = make_float2(mx[0], sum[0]);
            stats[part + (rr + 2) * splits] = make_float2(mx[1], sum[1]);
        }
        return;
    }

    // Apply the attention gate in the accumulator's native lane layout.
    // This saves the shared-memory transpose and the 16 serial head stores.
    // Coalesce peer stores. Adjacent accumulator lanes refer to different
    // rows and writing those pairs directly is expensive over NVLink.
    __shared__ __align__(32) B gated[Heads == 1 && !Split ? 16 : 1][136];
    float inv[2] = {1.f / sum[0], 1.f / sum[1]};
    const B *gates = qkv + r * stride + Heads * (Q / 2 + KV) + kv * 16 * D;
    int baseOut = r * Q + kv * 16 * D;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            int at = (rr + (i & 2)) * D + 16 * j + cc + (i & 4);
            float2 gate = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(gates + at));
            auto apply = [&](float x, float g) {
                float ob = float(B(x * inv[(i & 2) >> 1]));
                float gp = float(B(1.f / (1.f + expf(-g))));
                return B(ob * gp);
            };
            auto a = apply(acc[j].x[i], gate.x);
            auto b = apply(acc[j].x[i + 1], gate.y);
            __nv_bfloat162 value = __halves2bfloat162(a, b);
            if (halfOut) {
                __half2 h = __floats2half2_rn(float(a), float(b));
                value = *reinterpret_cast<__nv_bfloat162 *>(&h);
            }
            if constexpr (Heads == 1) {
                *reinterpret_cast<__nv_bfloat162 *>(&gated[at / D][at % D]) = value;
            } else {
                *reinterpret_cast<__nv_bfloat162 *>(out + baseOut + at) = value;
            }
        }
    }
    if constexpr (Heads == 1) {
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = i * 256 + lane * 8;
            uint4 v = *reinterpret_cast<uint4 *>(&gated[idx / D][idx % D]);
            *reinterpret_cast<uint4 *>(out + baseOut + idx) = v;
            if (mirror)
                *reinterpret_cast<uint4 *>(mirror + baseOut + idx) = v;
            if (first) {
                *reinterpret_cast<uint4 *>(first + baseOut + idx) = v;
                *reinterpret_cast<uint4 *>(second + baseOut + idx) = v;
            }
        }
    }
}

// Merge CTAs also gather the opposite head shard. When the pair splits
// eight rows, gather the missing four rows of our own shard as well.
struct VoltaHalfReceive {
    uint64_t *slots{};
    B *dst{};
    int first{};
    int row = -1;
    static constexpr int half = Q / 16; // uint4 vectors
    int blocks(int m, int threads) const {
        int rows = row >= 0 ? 12 : m;
        return slots ? (rows * half + threads - 1) / threads : 0;
    }
    __device__ void copy(int block, int m) const {
        int i = block * blockDim.x + threadIdx.x;
        int r = i / half, col = first;
        if (r >= (row >= 0 ? 12 : m))
            return;
        if (row >= 0 && r >= 8) {
            r = r - 8 + (4 - row);
            col = half - first;
        }
        int v = r * (Q / 8) + col + i % half;
        reinterpret_cast<uint4 *>(dst)[v] = takeVec16(slots + v * 2);
    }
};

template <int Heads, int Warps, int Limit = 64>
__global__ void voltaMerge(const B *qkv, B *out, B *mirror, const float *partial, const float2 *stats,
                           const Row *rows, int m, bool local, int splits, int per, B *first, B *second,
                           bool halfOut, bool push = false, VoltaHalfReceive receive = {}) {
    if constexpr (Heads == 1) {
        if (blockIdx.x >= m * 16) {
            receive.copy(blockIdx.x - m * 16, m);
            return;
        }
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int head = blockIdx.x, g = head / 16, h = head % 16, r = g / Heads;
    int len = rows[r].pos + 1;
    int begin = local ? max(0, len - Window) : 0;
    int tiles = (len + 15) / 16 - begin / 16;
    int active = voltaActiveSplits(tiles, splits, per);
    int start = (g * 16 + h) * splits;
    if (active == 1) {
        if (warp)
            return;
        float4 o = __ldg(reinterpret_cast<const float4 *>(partial) + size_t(start) * 32 + lane);
        float sum = stats[start].y;
        storeHead<false>(qkv, out, mirror, nullptr, nullptr, Heads * (Packed / 2), Heads * (Q / 2 + KV),
                         (g % Heads) * 16, 16 * Heads, m, r, h, o, sum, halfOut, first, second, push);
        return;
    }
    if (active <= 8) {
        if (warp)
            return;
        float mMax = -INFINITY;
        float4 values[8];
        float2 weights[8];
        const auto *p = reinterpret_cast<const float4 *>(partial) + size_t(start) * 32 + lane;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            values[i] = i < active ? __ldg(p + i * 32) : float4{};
            weights[i] = i < active ? stats[start + i] : make_float2(-INFINITY, 0.f);
            mMax = fmaxf(mMax, weights[i].x);
        }
        float sum = 0.f;
        float4 o{};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float mult = exp2f(weights[i].x - mMax);
            sum += weights[i].y * mult;
            o.x = fmaf(values[i].x, mult, o.x);
            o.y = fmaf(values[i].y, mult, o.y);
            o.z = fmaf(values[i].z, mult, o.z);
            o.w = fmaf(values[i].w, mult, o.w);
        }
        storeHead<false>(qkv, out, mirror, nullptr, nullptr, Heads * (Packed / 2), Heads * (Q / 2 + KV),
                         (g % Heads) * 16, 16 * Heads, m, r, h, o, sum, halfOut, first, second, push);
        return;
    }
    // Warp 0 computes the split weights. Each warp streams whole 512-byte partial rows.
    static_assert(Limit % 32 == 0);
    __shared__ float sw[Limit];
    __shared__ float sSum;
    __shared__ float4 buf[Warps][32];
    if (warp == 0) {
        float2 ml[Limit / 32];
        float peak = -INFINITY;
#pragma unroll
        for (int i = 0; i < Limit / 32; ++i) {
            int s = lane + 32 * i;
            ml[i] = s < active ? stats[start + s] : make_float2(-INFINITY, 0.f);
            peak = fmaxf(peak, ml[i].x);
        }
#pragma unroll
        for (int step = 16; step; step >>= 1)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < Limit / 32; ++i) {
            int s = lane + 32 * i;
            float w = exp2f(ml[i].x - peak);
            sw[s] = w;
            sum += w * ml[i].y;
        }
#pragma unroll
        for (int step = 16; step; step >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, step);
        if (lane == 0)
            sSum = sum;
    }
    __syncthreads();
    float4 o{};
    const auto *p = reinterpret_cast<const float4 *>(partial) + size_t(start) * 32 + lane;
#pragma unroll 2
    for (int s = warp; s < active; s += Warps) {
        float4 a = __ldg(p + s * 32);
        float mult = sw[s];
        o.x = fmaf(a.x, mult, o.x);
        o.y = fmaf(a.y, mult, o.y);
        o.z = fmaf(a.z, mult, o.z);
        o.w = fmaf(a.w, mult, o.w);
    }
    if constexpr (Warps > 1) {
        buf[warp][lane] = o;
        __syncthreads();
        if (warp)
            return;
#pragma unroll
        for (int w = 1; w < Warps; ++w) {
            float4 b = buf[w][lane];
            o.x += b.x;
            o.y += b.y;
            o.z += b.z;
            o.w += b.w;
        }
    }
    storeHead<false>(qkv, out, mirror, nullptr, nullptr, Heads * (Packed / 2), Heads * (Q / 2 + KV),
                     (g % Heads) * 16, 16 * Heads, m, r, h, o, sSum, halfOut, first, second, push);
}

// Multi-warp m=1 decode attention with overlapped V loads and compact 2-pass FP32 in-CTA reduction.
// Preserves full FP32 partials and stats (no FP16 split-O rounding) and supports arbitrary cap/tail up to 1M.
template <int Heads, int Warps>
__global__ void voltaDecodeOverlap(const B *__restrict__ qkv, const B *__restrict__ keys,
                                   const B *__restrict__ values, const B *__restrict__ tail,
                                   const Row *__restrict__ rows, int capacity, float *__restrict__ partial,
                                   float2 *__restrict__ stats, bool local, int splits) {
    using namespace nvcuda::wmma;
    using Left = fragment<matrix_a, 16, 16, 16, __half, row_major>;
    using Right = fragment<matrix_b, 16, 16, 16, __half, col_major>;
    using Acc = fragment<accumulator, 16, 16, 16, float>;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = blockIdx.x, splitIdx = blockIdx.y;
    const int kv = g % Heads;
    constexpr int ld = Heads * D;
    const Row row = rows[0];
    const int len = row.pos + 1;
    const int start = local ? max(0, len - Window) : 0;
    const int tiles = ((len + 15) >> 4) - (start >> 4);
    int active = min(splits, (tiles + Warps - 1) / Warps);
    if (active < 1)
        active = 1;
    if (splitIdx >= active)
        return;

    const int lo = (start >> 4) + int((int64_t(tiles) * splitIdx) / active);
    const int hi = (start >> 4) + int((int64_t(tiles) * (splitIdx + 1)) / active);

    const int rr = (lane & 1) + ((lane & 16) >> 2) + ((lane & 4) << 1);
    const int cc = lane & 10;
    const size_t base = size_t(row.slot) * capacity * ld + kv * 16 * D;
    const auto *q = reinterpret_cast<const __half *>(qkv + kv * 16 * D);
    const auto *k = reinterpret_cast<const __half *>(keys + base);
    const auto *v = reinterpret_cast<const __half *>(values + base);

    Left query[8];
    Acc acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        load_matrix_sync(query[j], q + 16 * j, D);
        fill_fragment(acc[j], 0.f);
    }
    float mx[2] = {-INFINITY, -INFINITY}, sum[2]{};
    const int padded = (capacity + 15) & ~15;
    const int capMask = capacity & ~15;
    constexpr float kScaleLog2 = 1.4426950408889634f * 0.08838834764831845f;
    const int fullLo = (start + 15) >> 4;
    const int fullHi = len >> 4;

#pragma unroll 1
    for (int t = lo + warp; t < hi; t += Warps) {
        const int pos = (t * 16) % padded;
        const auto *kp = (tail && pos == capMask) ? reinterpret_cast<const __half *>(tail) +
                                                        (size_t(row.slot) * 2 * Heads + kv) * 16 * D
                                                  : k + size_t(pos) * ld;
        const auto *vp = (tail && pos == capMask) ? kp + Heads * 16 * D : v + size_t(pos) * ld;
        Right valuesTile[8];
        Acc score;
        fill_fragment(score, 0.f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            Right key;
            load_matrix_sync(key, kp + j * 256, 16);
            mma_sync(score, query[j], key, score);
            load_matrix_sync(valuesTile[j], vp + j * 256, 16);
        }
        float decay[2];
        unsigned probs[2][2];
        auto asBits = [](__half2 pair) { return *reinterpret_cast<unsigned *>(&pair); };
        const bool interior = (t >= fullLo && t < fullHi);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float a[4], peak = mx[i];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float z = score.x[i * 2 + (j & 1) + (j & 2) * 2] * kScaleLog2;
                if (interior) {
                    a[j] = z;
                } else {
                    int at = 16 * t + cc + (j & 1) + (j & 2) * 2;
                    a[j] = (at >= start && at < len) ? z : -INFINITY;
                }
            }
            peak = fmaxf(peak, fmaxf(fmaxf(a[0], a[1]), fmaxf(a[2], a[3])));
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
            probs[i][0] = asBits(__floats2half2_rn(a[0], a[1]));
            probs[i][1] = asBits(__floats2half2_rn(a[2], a[3]));
        }
        Left prob;
        auto *frag = reinterpret_cast<unsigned *>(prob.x);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            unsigned self = (lane & 2) ? probs[1][j] : probs[0][j];
            unsigned pass = (lane & 2) ? probs[0][j] : probs[1][j];
            unsigned pair = __shfl_xor_sync(0xffffffffu, pass, 2);
            unsigned lo_w = (lane & 2) ? pair : self;
            unsigned hi_w = (lane & 2) ? self : pair;
            unsigned a = __shfl_xor_sync(0xffffffffu, lo_w, 8);
            unsigned b = __shfl_xor_sync(0xffffffffu, hi_w, 8);
            frag[2 * j] = (lane & 8) ? a : lo_w;
            frag[2 * j + 1] = (lane & 8) ? b : hi_w;
            frag[2 * j + 4] = (lane & 8) ? lo_w : a;
            frag[2 * j + 5] = (lane & 8) ? hi_w : b;
        }
        if (__any_sync(0xffffffffu, decay[0] != 1.f || decay[1] != 1.f)) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    acc[j].x[i] *= decay[(i & 2) >> 1];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j)
            mma_sync(acc[j], prob, valuesTile[j], acc[j]);
    }

    const int part = g * 16 * splits + splitIdx;
    __shared__ float sM[Warps][16];
    __shared__ float sL[Warps][16];
    __shared__ float sW[Warps][16];
    __shared__ float sO[Warps][16][64];
    if (!cc) {
        sM[warp][rr] = mx[0];
        sL[warp][rr] = sum[0];
        sM[warp][rr + 2] = mx[1];
        sL[warp][rr + 2] = sum[1];
    }
    __syncthreads();
    if (tid < 16) {
        int h = tid;
        float peak = sM[0][h];
#pragma unroll
        for (int w = 1; w < Warps; ++w)
            peak = fmaxf(peak, sM[w][h]);
        float total = 0.f;
#pragma unroll
        for (int w = 0; w < Warps; ++w) {
            float wt = (sL[w][h] > 0.f) ? exp2f(sM[w][h] - peak) : 0.f;
            sW[w][h] = wt;
            total += wt * sL[w][h];
        }
        stats[part + h * splits] = make_float2(peak, total);
    }
    constexpr int Threads = Warps * 32;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            store_matrix_sync(&sO[warp][0][j * 16], acc[half * 4 + j], 64, mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < 16 * 16; idx += Threads) {
            int h = idx >> 4;
            int d4 = idx & 15;
            float4 o{};
#pragma unroll
            for (int w = 0; w < Warps; ++w) {
                float wt = sW[w][h];
                float4 v = reinterpret_cast<const float4 *>(&sO[w][h][0])[d4];
                o.x = fmaf(v.x, wt, o.x);
                o.y = fmaf(v.y, wt, o.y);
                o.z = fmaf(v.z, wt, o.z);
                o.w = fmaf(v.w, wt, o.w);
            }
            reinterpret_cast<float4 *>(partial + size_t(part + h * splits) * D)[half * 16 + d4] = o;
        }
        if (half == 0)
            __syncthreads();
    }
}

// Each warp computes 32 output channels and keeps its FP32 partials in registers.
// Double-buffer the scores so a single barrier suffices per tile.
template <int Heads, int Warps>
__global__ void voltaDecodeDSplitDB(const B *__restrict__ qkv, const B *__restrict__ keys,
                                    const B *__restrict__ values, const B *__restrict__ tail,
                                    const Row *__restrict__ rows, int capacity, float *__restrict__ partial,
                                    float2 *__restrict__ stats, bool local, int splits) {
    using namespace nvcuda::wmma;
    using Left = fragment<matrix_a, 16, 16, 16, __half, row_major>;
    using Right = fragment<matrix_b, 16, 16, 16, __half, col_major>;
    using Acc = fragment<accumulator, 16, 16, 16, float>;
    static_assert(Warps == 4);
    constexpr int Chunks = 8 / Warps;

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = int(blockIdx.x), splitIdx = int(blockIdx.y);
    const int kv = g % Heads;
    constexpr int ld = Heads * D;
    const Row row = rows[0];
    const int len = row.pos + 1;
    const int start = local ? max(0, len - Window) : 0;
    const int tiles = ((len + 15) >> 4) - (start >> 4);
    int active = min(splits, tiles);
    if (active < 1)
        active = 1;
    if (splitIdx >= active)
        return;

    const int lo = (start >> 4) + int((int64_t(tiles) * splitIdx) / active);
    const int hi = (start >> 4) + int((int64_t(tiles) * (splitIdx + 1)) / active);
    const int part = g * 16 * splits + splitIdx;
    const int rr = (lane & 1) + ((lane & 16) >> 2) + ((lane & 4) << 1);
    const int cc = lane & 10;
    const size_t base = size_t(row.slot) * capacity * ld + kv * 16 * D;
    const auto *q = reinterpret_cast<const __half *>(qkv + kv * 16 * D);
    const auto *k = reinterpret_cast<const __half *>(keys + base);
    const auto *v = reinterpret_cast<const __half *>(values + base);

    const int jBase = warp * Chunks;
    Left query[Chunks];
    Acc acc[Chunks];
#pragma unroll
    for (int c = 0; c < Chunks; ++c) {
        load_matrix_sync(query[c], q + (jBase + c) * 16, D);
        fill_fragment(acc[c], 0.f);
    }
    __shared__ float sScore[2][Warps][8][32];
    float mx[2] = {-INFINITY, -INFINITY}, sum[2]{};
    const int padded = (capacity + 15) & ~15;
    const int capMask = capacity & ~15;
    int pos = int((int64_t(lo) * 16) % padded);
    int stage = 0;
    constexpr float kScaleLog2 = 1.4426950408889634f * 0.08838834764831845f;
    const int fullLo = (start + 15) >> 4;
    const int fullHi = len >> 4;

#pragma unroll 1
    for (int t = lo; t < hi; ++t) {
        const auto *kp = (tail && pos == capMask) ? reinterpret_cast<const __half *>(tail) +
                                                        (size_t(row.slot) * 2 * Heads + kv) * 16 * D
                                                  : k + size_t(pos) * ld;
        const auto *vp = (tail && pos == capMask) ? kp + Heads * 16 * D : v + size_t(pos) * ld;
        Right valuesTile[Chunks];
        Acc score;
        fill_fragment(score, 0.f);
#pragma unroll
        for (int c = 0; c < Chunks; ++c) {
            Right key;
            load_matrix_sync(key, kp + (jBase + c) * 256, 16);
            mma_sync(score, query[c], key, score);
            load_matrix_sync(valuesTile[c], vp + (jBase + c) * 256, 16);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
            sScore[stage][warp][i][lane] = score.x[i];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float s = sScore[stage][0][i][lane];
#pragma unroll
            for (int w = 1; w < Warps; ++w)
                s += sScore[stage][w][i][lane];
            score.x[i] = s;
        }
        stage ^= 1;
        const bool needMask = (t < fullLo) || (t >= fullHi);
        float decay[2];
        unsigned probs[2][2];
        auto asBits = [](__half2 pair) { return *reinterpret_cast<unsigned *>(&pair); };
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float a[4], peak = mx[i];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float z = score.x[i * 2 + (j & 1) + (j & 2) * 2] * kScaleLog2;
                if (needMask) {
                    int at = 16 * t + cc + (j & 1) + (j & 2) * 2;
                    a[j] = at >= start && at < len ? z : -INFINITY;
                } else {
                    a[j] = z;
                }
            }
            peak = fmaxf(peak, fmaxf(fmaxf(a[0], a[1]), fmaxf(a[2], a[3])));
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
            probs[i][0] = asBits(__floats2half2_rn(a[0], a[1]));
            probs[i][1] = asBits(__floats2half2_rn(a[2], a[3]));
        }
        Left prob;
        auto *frag = reinterpret_cast<unsigned *>(prob.x);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            unsigned self = (lane & 2) ? probs[1][j] : probs[0][j];
            unsigned pass = (lane & 2) ? probs[0][j] : probs[1][j];
            unsigned pair = __shfl_xor_sync(0xffffffffu, pass, 2);
            unsigned lo_w = (lane & 2) ? pair : self;
            unsigned hi_w = (lane & 2) ? self : pair;
            unsigned a = __shfl_xor_sync(0xffffffffu, lo_w, 8);
            unsigned b = __shfl_xor_sync(0xffffffffu, hi_w, 8);
            frag[2 * j] = (lane & 8) ? a : lo_w;
            frag[2 * j + 1] = (lane & 8) ? b : hi_w;
            frag[2 * j + 4] = (lane & 8) ? lo_w : a;
            frag[2 * j + 5] = (lane & 8) ? hi_w : b;
        }
        if (__any_sync(0xffffffffu, decay[0] != 1.f || decay[1] != 1.f)) {
#pragma unroll
            for (int c = 0; c < Chunks; ++c)
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    acc[c].x[i] *= decay[(i & 2) >> 1];
        }
        pos = pos + 16 == padded ? 0 : pos + 16;
#pragma unroll
        for (int c = 0; c < Chunks; ++c)
            mma_sync(acc[c], prob, valuesTile[c], acc[c]);
    }
#pragma unroll
    for (int c = 0; c < Chunks; ++c)
        store_matrix_sync(partial + part * D + (jBase + c) * 16, acc[c], D * splits, mem_row_major);
    if (warp == 0 && !cc) {
        stats[part + rr * splits] = make_float2(mx[0], sum[0]);
        stats[part + (rr + 2) * splits] = make_float2(mx[1], sum[1]);
    }
}

// Split the FP32 merge across output channels before applying the BF16 gate.
template <int Heads, int Warps, int DSplits, int Limit>
__global__ void voltaMergeFast(const B *__restrict__ qkv, B *__restrict__ out, B *__restrict__ mirror,
                               const float *__restrict__ partial, const float2 *__restrict__ stats,
                               const Row *__restrict__ rows, bool local, int splits, int warpFactor, B *first,
                               B *second, bool push) {
    static_assert(DSplits == 4 && Limit % 32 == 0);
    constexpr int Vecs = 32 / DSplits;       // 8 lanes per 32-elem chunk = 4 BF16s/lane
    constexpr int SplitsPerWarp = 32 / Vecs; // 4
    constexpr int TotalStripes = Warps * SplitsPerWarp;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int dPart = blockIdx.x % DSplits;
    const int head = blockIdx.x / DSplits;
    const int g = head / 16, h = head % 16;

    const int len = rows[0].pos + 1;
    const int begin = local ? max(0, len - Window) : 0;
    const int tiles = ((len + 15) >> 4) - (begin >> 4);
    int active = warpFactor == 0 ? min(splits, tiles)
                                 : (warpFactor == 1 ? voltaActiveSplits(tiles, splits, 1)
                                                    : min(splits, (tiles + warpFactor - 1) / warpFactor));
    if (active < 1)
        active = 1;
    const int start = (g * 16 + h) * splits;

    __shared__ float sw[Limit];
    __shared__ float sSum;
    if (warp == 0) {
        float2 ml[Limit / 32];
        float peak = -INFINITY;
#pragma unroll
        for (int i = 0; i < Limit / 32; ++i) {
            int s = lane + 32 * i;
            ml[i] = s < active ? stats[start + s] : make_float2(-INFINITY, 0.f);
            peak = fmaxf(peak, ml[i].x);
        }
#pragma unroll
        for (int step = 16; step; step >>= 1)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < Limit / 32; ++i) {
            int s = lane + 32 * i;
            float w = (s < active && ml[i].y > 0.f) ? exp2f(ml[i].x - peak) : 0.f;
            sw[s] = w;
            sum += w * ml[i].y;
        }
#pragma unroll
        for (int step = 16; step; step >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, step);
        if (lane == 0)
            sSum = sum;
    }
    __syncthreads();

    const int vecLane = lane & (Vecs - 1);
    const int subSplit = lane / Vecs;
    const int myStripe = warp * SplitsPerWarp + subSplit;
    const int d4 = dPart * Vecs + vecLane;

    float4 o{};
    const auto *p = reinterpret_cast<const float4 *>(partial) + size_t(start) * 32 + d4;
    for (int s = myStripe; s < active; s += TotalStripes) {
        float4 a = __ldg(p + size_t(s) * 32);
        float mult = sw[s];
        o.x = fmaf(a.x, mult, o.x);
        o.y = fmaf(a.y, mult, o.y);
        o.z = fmaf(a.z, mult, o.z);
        o.w = fmaf(a.w, mult, o.w);
    }
    o.x += __shfl_xor_sync(0xffffffffu, o.x, Vecs);
    o.y += __shfl_xor_sync(0xffffffffu, o.y, Vecs);
    o.z += __shfl_xor_sync(0xffffffffu, o.z, Vecs);
    o.w += __shfl_xor_sync(0xffffffffu, o.w, Vecs);
    o.x += __shfl_xor_sync(0xffffffffu, o.x, Vecs * 2);
    o.y += __shfl_xor_sync(0xffffffffu, o.y, Vecs * 2);
    o.z += __shfl_xor_sync(0xffffffffu, o.z, Vecs * 2);
    o.w += __shfl_xor_sync(0xffffffffu, o.w, Vecs * 2);

    __shared__ float4 buf[Warps][Vecs];
    if constexpr (Warps > 1) {
        if (subSplit == 0)
            buf[warp][vecLane] = o;
        __syncthreads();
        if (warp > 0 || subSplit > 0)
            return;
#pragma unroll
        for (int w = 1; w < Warps; ++w) {
            float4 b = buf[w][vecLane];
            o.x += b.x;
            o.y += b.y;
            o.z += b.z;
            o.w += b.w;
        }
    } else if (subSplit > 0) {
        return;
    }

    float invL = sSum > 0.f ? 1.f / sSum : 0.f;
    const size_t headOff = size_t((g % Heads) * 16 + h) * 128 + d4 * 4;
    uint2 gRaw = *reinterpret_cast<const uint2 *>(qkv + Heads * (Q / 2 + KV) + headOff);
    float2 gf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gRaw.x));
    float2 gf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gRaw.y));
    float oArr[4] = {o.x * invL, o.y * invL, o.z * invL, o.w * invL};
    float gArr[4] = {gf0.x, gf0.y, gf1.x, gf1.y};
    float vals[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float ob = __bfloat162float(__float2bfloat16_rn(oArr[i]));
        float gp = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-gArr[i]))));
        vals[i] = __bfloat162float(__float2bfloat16_rn(ob * gp));
    }
    __nv_bfloat162 p0 = __floats2bfloat162_rn(vals[0], vals[1]);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(vals[2], vals[3]);
    uint2 packed = {*reinterpret_cast<const uint32_t *>(&p0), *reinterpret_cast<const uint32_t *>(&p1)};
    if (push) {
        uint64_t val = (uint64_t(packed.y) << 32) | packed.x;
        sendWord(reinterpret_cast<uint64_t *>(mirror + headOff), val);
        sendWord(reinterpret_cast<uint64_t *>(first + headOff), val);
        sendWord(reinterpret_cast<uint64_t *>(second + headOff), val);
        *reinterpret_cast<uint2 *>(out + headOff) = packed;
        return;
    }
    if (mirror) {
        *reinterpret_cast<uint2 *>(mirror + headOff) = packed;
        if (first) {
            *reinterpret_cast<uint2 *>(first + headOff) = packed;
            *reinterpret_cast<uint2 *>(second + headOff) = packed;
        }
    }
    *reinterpret_cast<uint2 *>(out + headOff) = packed;
}

// Multi-row KV-reuse prefill attention for SM70 (pure FP32 accumulation & FP32 split-K partials).
// Warps consecutive query rows (each 16 GQA heads) share double-buffered KV tiles in dynamic
// shared memory (64 KB for W=8, T=4, S=2 -> 1 CTA barrier per 4 tiles, overlapped smem stores).
template <int Heads, int Warps, int Tiles, int Stages, bool SplitK, bool Paired = false>
__global__ void voltaPrefillMR(const B *__restrict__ qBase, int qStride, const B *__restrict__ gBase,
                               int gStride, const B *__restrict__ keys, const B *__restrict__ values,
                               const Row *__restrict__ rows, int capacity, B *out, B *mirror, float *partial,
                               float2 *stats, int m, bool local, B *first, B *second, bool halfOut,
                               int numSplits, int pairSide = 0, const B *tail = nullptr, int maxSplitN = 0) {
    using namespace nvcuda::wmma;
    using Left = fragment<matrix_a, 16, 16, 16, __half, row_major>;
    using Right = fragment<matrix_b, 16, 16, 16, __half, col_major>;
    using Acc = fragment<accumulator, 16, 16, 16, float>;

    constexpr int Threads = Warps * 32;
    constexpr int ld = Heads * D;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    int rowStart = 0, rowEnd = m;
    if constexpr (Paired) {
        static_assert(SplitK && Warps == 4);
        rowStart = pairSide;
        rowEnd = pairSide + 4;
    } else if (pairSide != 0) {
        int splitN;
        if (local) {
            splitN = (m * 15 / 32) & ~7;
        } else {
            double pos0 = double(rows[0].pos);
            double md = double(m);
            double cCopy = double(capacity) * (7.2e6 / 65792.0);
            double disc = pos0 * pos0 + 0.5 * md * md + md * pos0 - cCopy;
            double nd = disc > 0.0 ? (sqrt(disc) - pos0) : (0.5 * md);
            splitN = (int(nd) + 4) & ~7;
        }
        int hiCap = maxSplitN > 0 ? min(maxSplitN, (m - 8) & ~7) : ((m - 8) & ~7);
        if (splitN < 8)
            splitN = 8;
        if (splitN > hiCap)
            splitN = hiCap;
        if (pairSide == 1)
            rowEnd = splitN;
        else
            rowStart = splitN;
    }

    const int rowSpan = rowEnd - rowStart;
    const int rowBlocks = (rowSpan + Warps - 1) / Warps;
    if (int(blockIdx.x) >= Heads * rowBlocks)
        return;
    const int g = Heads * rowBlocks - 1 - int(blockIdx.x);
    const int rb = g / Heads, kv = g % Heads;
    const int splitIdx = SplitK ? int(blockIdx.y) : 0;
    const int r0 = rowStart + rb * Warps;
    // The two ranks must use the same causal tile boundaries.
    const int rLast = Paired ? m - 1 : min(r0 + Warps - 1, rowEnd - 1);
    const int r = r0 + warp;
    const bool valid = r < rowEnd;
    const Row row = rows[valid ? r : (rowEnd - 1)];

    const int len0 = rows[r0].pos + 1;
    const int lenLast = rows[rLast].pos + 1;
    const int start0 = local ? max(0, len0 - Window) : 0;
    const int baseTileStart = start0 >> 4;
    const int baseTileEnd = (lenLast + 15) >> 4;
    const int totalTiles = baseTileEnd - baseTileStart;

    int tileStart = baseTileStart;
    int tileEnd = baseTileEnd;
    if constexpr (SplitK) {
        int activeSplits = m <= 16 ? min(numSplits, max(1, (totalTiles + Tiles - 1) / Tiles))
                                   : min(numSplits, max(1, totalTiles / 64));
        if (splitIdx >= activeSplits)
            return;
        tileStart = baseTileStart + (totalTiles * splitIdx) / activeSplits;
        tileEnd = baseTileStart + (totalTiles * (splitIdx + 1)) / activeSplits;
    }

    const int myLen = row.pos + 1;
    const int myStart = local ? max(0, myLen - Window) : 0;
    const int myLo = max(tileStart, myStart >> 4);
    const int myHi = min(tileEnd, (myLen + 15) >> 4);
    const int fullLo = max(tileStart, (myStart + 15) >> 4);
    const int fullHi = min(tileEnd, myLen >> 4);
    const int rr = (lane & 1) + ((lane & 16) >> 2) + ((lane & 4) << 1);
    const int cc = lane & 10;

    size_t base = size_t(row.slot) * capacity * ld + kv * 16 * D;
    const auto *q =
        reinterpret_cast<const __half *>(qBase + size_t(valid ? r : (m - 1)) * qStride + kv * 16 * D);
    const auto *k = reinterpret_cast<const __half *>(keys + base);
    const auto *v = reinterpret_cast<const __half *>(values + base);

    Left query[8];
    Acc acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        load_matrix_sync(query[j], q + 16 * j, D);
        fill_fragment(acc[j], 0.f);
    }

    extern __shared__ __align__(32) char dynSmem[];
    auto *skBase = reinterpret_cast<__half *>(dynSmem);
    auto *svBase = skBase + Stages * Tiles * 2048;
    auto *oHalf = reinterpret_cast<float *>(dynSmem);

    auto exponent = [&](float x) {
        if constexpr (SplitK) {
            if (m <= 16)
                return exp2f(x);
        }
        float value;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(value) : "f"(x));
        return value;
    };
    auto asBits = [](__half2 pair) { return *reinterpret_cast<unsigned *>(&pair); };
    constexpr float kScaleLog2 = 1.4426950408889634f * 0.08838834764831845f;
    const int padded = (capacity + 15) & ~15;
    const int capMask = capacity & ~15;
    constexpr int VecsPerTile = 256 / Threads;

    auto loadTileToReg = [&](int t, uint4(&kr)[VecsPerTile], uint4(&vr)[VecsPerTile]) {
        if (t < tileEnd) {
            int pos = (t * 16) % padded;
            const auto *kp =
                (tail && pos == capMask)
                    ? reinterpret_cast<const uint4 *>(tail + (size_t(row.slot) * 2 * Heads + kv) * 16 * D)
                    : reinterpret_cast<const uint4 *>(k + size_t(pos) * ld);
            const auto *vp = (tail && pos == capMask)
                                 ? reinterpret_cast<const uint4 *>(
                                       tail + (size_t(row.slot) * 2 * Heads + Heads + kv) * 16 * D)
                                 : reinterpret_cast<const uint4 *>(v + size_t(pos) * ld);
#pragma unroll
            for (int u = 0; u < VecsPerTile; ++u) {
                int idx = tid + u * Threads;
                kr[u] = __ldg(kp + idx);
                vr[u] = __ldg(vp + idx);
            }
        }
    };
    auto storeRegToSmem = [&](int st, int ti, const uint4(&kr)[VecsPerTile], const uint4(&vr)[VecsPerTile]) {
        auto *sk = reinterpret_cast<uint4 *>(skBase + (st * Tiles + ti) * 2048);
        auto *sv = reinterpret_cast<uint4 *>(svBase + (st * Tiles + ti) * 2048);
#pragma unroll
        for (int u = 0; u < VecsPerTile; ++u) {
            int idx = tid + u * Threads;
            sk[idx] = kr[u];
            sv[idx] = vr[u];
        }
    };
    auto makeProb = [&](const unsigned probs[2][2], Left &prob) {
        auto *frag = reinterpret_cast<unsigned *>(prob.x);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            unsigned self = (lane & 2) ? probs[1][j] : probs[0][j];
            unsigned pass = (lane & 2) ? probs[0][j] : probs[1][j];
            unsigned pair = __shfl_xor_sync(0xffffffffu, pass, 2);
            unsigned lo_w = (lane & 2) ? pair : self;
            unsigned hi_w = (lane & 2) ? self : pair;
            unsigned a = __shfl_xor_sync(0xffffffffu, lo_w, 8);
            unsigned b = __shfl_xor_sync(0xffffffffu, hi_w, 8);
            frag[2 * j] = (lane & 8) ? a : lo_w;
            frag[2 * j + 1] = (lane & 8) ? b : hi_w;
            frag[2 * j + 4] = (lane & 8) ? lo_w : a;
            frag[2 * j + 5] = (lane & 8) ? hi_w : b;
        }
    };

    float mx[2] = {-INFINITY, -INFINITY}, sum[2]{};

    if (tileStart < tileEnd) {
        uint4 kr[Tiles][VecsPerTile], vr[Tiles][VecsPerTile];
#pragma unroll
        for (int ti = 0; ti < Tiles; ++ti)
            loadTileToReg(tileStart + ti, kr[ti], vr[ti]);
#pragma unroll
        for (int ti = 0; ti < Tiles; ++ti)
            storeRegToSmem(0, ti, kr[ti], vr[ti]);
    }
    __syncthreads();

    int stage = 0;
#pragma unroll 1
    for (int t = tileStart; t < tileEnd; t += Tiles) {
        uint4 nkr[Tiles][VecsPerTile], nvr[Tiles][VecsPerTile];
        const bool hasNext = (t + Tiles < tileEnd);
        if (hasNext) {
#pragma unroll
            for (int ti = 0; ti < Tiles; ++ti)
                loadTileToReg(t + Tiles + ti, nkr[ti], nvr[ti]);
        }

        if (t >= fullLo && t + Tiles <= fullHi) {
            Acc s[Tiles];
#pragma unroll
            for (int ti = 0; ti < Tiles; ++ti)
                fill_fragment(s[ti], 0.f);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#pragma unroll
                for (int ti = 0; ti < Tiles; ++ti) {
                    Right kf;
                    load_matrix_sync(kf, skBase + (stage * Tiles + ti) * 2048 + j * 256, 16);
                    mma_sync(s[ti], query[j], kf, s[ti]);
                }
            }
            if constexpr (Stages == 2) {
                if (hasNext) {
#pragma unroll
                    for (int ti = 0; ti < Tiles; ++ti)
                        storeRegToSmem(stage ^ 1, ti, nkr[ti], nvr[ti]);
                }
            }
            float decay[2];
            unsigned probs[Tiles][2][2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float a[Tiles][4];
                float peak = mx[i];
#pragma unroll
                for (int ti = 0; ti < Tiles; ++ti) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        a[ti][j] = s[ti].x[i * 2 + (j & 1) + (j & 2) * 2] * kScaleLog2;
                        peak = fmaxf(peak, a[ti][j]);
                    }
                }
                peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
                peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 8));
                decay[i] = exponent(mx[i] - peak);
                mx[i] = peak;
                float total = 0.f;
#pragma unroll
                for (int ti = 0; ti < Tiles; ++ti) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        a[ti][j] = exponent(a[ti][j] - peak);
                        total += a[ti][j];
                    }
                    probs[ti][i][0] = asBits(__floats2half2_rn(a[ti][0], a[ti][1]));
                    probs[ti][i][1] = asBits(__floats2half2_rn(a[ti][2], a[ti][3]));
                }
                total += __shfl_xor_sync(0xffffffffu, total, 2);
                total += __shfl_xor_sync(0xffffffffu, total, 8);
                sum[i] = sum[i] * decay[i] + total;
            }
            if (__any_sync(0xffffffffu, decay[0] != 1.f || decay[1] != 1.f)) {
#pragma unroll
                for (int j = 0; j < 8; ++j)
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        acc[j].x[i] *= decay[(i & 2) >> 1];
            }
#pragma unroll
            for (int ti = 0; ti < Tiles; ++ti) {
                Left p;
                makeProb(probs[ti], p);
                const __half *sv = svBase + (stage * Tiles + ti) * 2048;
                Right vf, nvf;
                load_matrix_sync(vf, sv, 16);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j + 1 < 8)
                        load_matrix_sync(nvf, sv + (j + 1) * 256, 16);
                    mma_sync(acc[j], p, vf, acc[j]);
                    vf = nvf;
                }
            }
        } else {
            if constexpr (Stages == 2) {
                if (hasNext) {
#pragma unroll
                    for (int ti = 0; ti < Tiles; ++ti)
                        storeRegToSmem(stage ^ 1, ti, nkr[ti], nvr[ti]);
                }
            }
#pragma unroll
            for (int ti = 0; ti < Tiles; ++ti) {
                int tc = t + ti;
                if (tc >= myLo && tc < myHi) {
                    const __half *sk = skBase + (stage * Tiles + ti) * 2048;
                    const __half *sv = svBase + (stage * Tiles + ti) * 2048;
                    Acc score;
                    fill_fragment(score, 0.f);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        Right kf;
                        load_matrix_sync(kf, sk + j * 256, 16);
                        mma_sync(score, query[j], kf, score);
                    }
                    float decay[2];
                    unsigned probs[2][2];
                    bool fullTile = (tc >= fullLo && tc < fullHi);
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        float a[4], peak = mx[i];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float z = score.x[i * 2 + (j & 1) + (j & 2) * 2] * kScaleLog2;
                            if (fullTile) {
                                a[j] = z;
                            } else {
                                int at = 16 * tc + cc + (j & 1) + (j & 2) * 2;
                                a[j] = (at >= myStart && at < myLen) ? z : -INFINITY;
                            }
                        }
                        peak = fmaxf(peak, fmaxf(fmaxf(a[0], a[1]), fmaxf(a[2], a[3])));
                        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
                        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 8));
                        decay[i] = exponent(mx[i] - peak);
                        mx[i] = peak;
                        float total = 0.f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            a[j] = exponent(a[j] - peak);
                            total += a[j];
                        }
                        total += __shfl_xor_sync(0xffffffffu, total, 2);
                        total += __shfl_xor_sync(0xffffffffu, total, 8);
                        sum[i] = sum[i] * decay[i] + total;
                        probs[i][0] = asBits(__floats2half2_rn(a[0], a[1]));
                        probs[i][1] = asBits(__floats2half2_rn(a[2], a[3]));
                    }
                    Left p;
                    makeProb(probs, p);
                    if (__any_sync(0xffffffffu, decay[0] != 1.f || decay[1] != 1.f)) {
#pragma unroll
                        for (int j = 0; j < 8; ++j)
#pragma unroll
                            for (int i = 0; i < 8; ++i)
                                acc[j].x[i] *= decay[(i & 2) >> 1];
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        Right vf;
                        load_matrix_sync(vf, sv + j * 256, 16);
                        mma_sync(acc[j], p, vf, acc[j]);
                    }
                }
            }
        }

        if (hasNext) {
            if constexpr (Stages == 2) {
                stage ^= 1;
            } else {
                __syncthreads();
#pragma unroll
                for (int ti = 0; ti < Tiles; ++ti)
                    storeRegToSmem(0, ti, nkr[ti], nvr[ti]);
            }
            __syncthreads();
        }
    }

    if constexpr (SplitK) {
        if (!valid)
            return;
        size_t headBase = (size_t(splitIdx) * m * Heads + size_t(r) * Heads + kv) * 16;
        float *pDst = partial + headBase * D;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            store_matrix_sync(pDst + j * 16, acc[j], D, mem_row_major);
        if (!cc) {
            stats[headBase + rr] = make_float2(mx[0], sum[0]);
            stats[headBase + rr + 2] = make_float2(mx[1], sum[1]);
        }
        return;
    }

    // All warps synchronize before reusing dynSmem as oHalf (avoid deadlock if m % Warps != 0).
    __syncthreads();
    if (!valid)
        return;
    float inv0 = 1.f / sum[0], inv1 = 1.f / sum[1];
    const B *gates = gBase + size_t(r) * gStride + kv * 16 * D;
    size_t baseOut = size_t(r) * Q + kv * 16 * D;
    float *myO = oHalf + warp * 1024;
    const int c8 = (lane & 7) * 8;
    const int hOff = lane >> 3; // Four heads per iteration, coalesced 16-byte stores.
#pragma unroll
    for (int halfIdx = 0; halfIdx < 2; ++halfIdx) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
                acc[halfIdx * 4 + j].x[i] *= (i & 2) ? inv1 : inv0;
            store_matrix_sync(myO + j * 16, acc[halfIdx * 4 + j], 64, mem_row_major);
        }
        __syncwarp();
        int colBase = halfIdx * 64 + c8;
#pragma unroll 1
        for (int h = hOff; h < 16; h += 4) {
            float4 ov0 = *reinterpret_cast<const float4 *>(myO + h * 64 + c8);
            float4 ov1 = *reinterpret_cast<const float4 *>(myO + h * 64 + c8 + 4);
            uint4 gRaw = *reinterpret_cast<const uint4 *>(gates + h * D + colBase);
            auto packPair = [&](float x0, float x1, unsigned gbits) -> unsigned {
                float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gbits));
                auto apply = [](float x, float g) {
                    float ob = float(B(x));
                    float gp = float(B(1.f / (1.f + expf(-g))));
                    return B(ob * gp);
                };
                B a = apply(x0, gf.x), b = apply(x1, gf.y);
                if (halfOut) {
                    __half2 hv = __floats2half2_rn(float(a), float(b));
                    return *reinterpret_cast<const unsigned *>(&hv);
                }
                __nv_bfloat162 bv = __halves2bfloat162(a, b);
                return *reinterpret_cast<const unsigned *>(&bv);
            };
            uint4 v = make_uint4(packPair(ov0.x, ov0.y, gRaw.x), packPair(ov0.z, ov0.w, gRaw.y),
                                 packPair(ov1.x, ov1.y, gRaw.z), packPair(ov1.z, ov1.w, gRaw.w));
            size_t dstIdx = baseOut + h * D + colBase;
            *reinterpret_cast<uint4 *>(out + dstIdx) = v;
            if (mirror)
                *reinterpret_cast<uint4 *>(mirror + dstIdx) = v;
            if (first) {
                *reinterpret_cast<uint4 *>(first + dstIdx) = v;
                *reinterpret_cast<uint4 *>(second + dstIdx) = v;
            }
        }
        __syncwarp();
    }
}

template <int Heads, int Warps>
__global__ void voltaPrefillMergeK(const B *__restrict__ qkv, B *__restrict__ out,
                                   const float *__restrict__ partial, const float2 *__restrict__ stats,
                                   const Row *__restrict__ rows, int m, int numSplits, bool halfOut) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int headIdx = blockIdx.x * (blockDim.x >> 5) + warp;
    const int totalHeads = m * Heads * 16;
    if (headIdx >= totalHeads)
        return;
    const int g = headIdx >> 4, h = headIdx & 15;
    const int r = g / Heads, kv = g % Heads;
    const int r0 = (r / Warps) * Warps;
    const int rLast = min(r0 + Warps - 1, m - 1);
    const int totalTiles = (rows[rLast].pos + 16) >> 4;
    const int activeSplits = min(numSplits, max(1, totalTiles / 64));
    const size_t splitStrideHeads = size_t(m) * Heads * 16;

    float mMax = -INFINITY;
    float2 ml[8];
    for (int s = 0; s < activeSplits; ++s) {
        ml[s] = stats[size_t(s) * splitStrideHeads + headIdx];
        mMax = fmaxf(mMax, ml[s].x);
    }
    float sum = 0.f;
    float w[8];
    for (int s = 0; s < activeSplits; ++s) {
        w[s] = (ml[s].y > 0.f) ? exp2f(ml[s].x - mMax) : 0.f;
        sum += w[s] * ml[s].y;
    }
    float4 o{};
    for (int s = 0; s < activeSplits; ++s) {
        float4 v = __ldg(
            reinterpret_cast<const float4 *>(partial + (size_t(s) * splitStrideHeads + headIdx) * D) + lane);
        o.x = fmaf(v.x, w[s], o.x);
        o.y = fmaf(v.y, w[s], o.y);
        o.z = fmaf(v.z, w[s], o.z);
        o.w = fmaf(v.w, w[s], o.w);
    }
    storeHead<false>(qkv, out, nullptr, nullptr, nullptr, Heads * (Packed / 2), Heads * (Q / 2 + KV), kv * 16,
                     16 * Heads, m, r, h, o, sum, halfOut);
}

// Multi-warp FP32 split-K merge for multi-row verify attention (m = 2..16, up to 128 splits).
template <int Heads, int Warps, int Limit, int Tiles = 4>
__global__ void voltaVerifyMerge(const B *__restrict__ qkv, B *__restrict__ out, B *__restrict__ mirror,
                                 const float *__restrict__ partial, const float2 *__restrict__ stats,
                                 const Row *__restrict__ rows, int m, int numSplits, B *first, B *second,
                                 bool halfOut, bool push = false, VoltaHalfReceive receive = {}) {
    if constexpr (Heads == 1) {
        int count = (receive.row >= 0 ? 4 : m) * 16;
        if (blockIdx.x >= count) {
            receive.copy(blockIdx.x - count, m);
            return;
        }
    }
    static_assert(Limit % 32 == 0);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int headIdx = blockIdx.x + (receive.row >= 0 ? receive.row * 16 : 0);
    const int g = headIdx >> 4, h = headIdx & 15;
    const int r = g / Heads, kv = g % Heads;
    const int r0 = (r / 8) * 8;
    const int rLast = min(r0 + 7, m - 1);
    const int totalTiles = (rows[rLast].pos + 16) >> 4;
    const int activeSplits = min(numSplits, max(1, (totalTiles + Tiles - 1) / Tiles));
    const size_t splitStrideHeads = size_t(m) * Heads * 16;

    __shared__ float sw[Limit];
    __shared__ float sSum;
    __shared__ float4 buf[Warps][32];
    if (warp == 0) {
        float2 ml[Limit / 32];
        float peak = -INFINITY;
#pragma unroll
        for (int i = 0; i < Limit / 32; ++i) {
            int s = lane + 32 * i;
            ml[i] =
                s < activeSplits ? stats[size_t(s) * splitStrideHeads + headIdx] : make_float2(-INFINITY, 0.f);
            peak = fmaxf(peak, ml[i].x);
        }
#pragma unroll
        for (int step = 16; step; step >>= 1)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < Limit / 32; ++i) {
            int s = lane + 32 * i;
            float w = (s < activeSplits && ml[i].y > 0.f) ? exp2f(ml[i].x - peak) : 0.f;
            sw[s] = w;
            sum += w * ml[i].y;
        }
#pragma unroll
        for (int step = 16; step; step >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, step);
        if (lane == 0)
            sSum = sum;
    }
    __syncthreads();
    float4 o{};
    for (int s = warp; s < activeSplits; s += Warps) {
        float4 a = __ldg(
            reinterpret_cast<const float4 *>(partial + (size_t(s) * splitStrideHeads + headIdx) * D) + lane);
        float mult = sw[s];
        o.x = fmaf(a.x, mult, o.x);
        o.y = fmaf(a.y, mult, o.y);
        o.z = fmaf(a.z, mult, o.z);
        o.w = fmaf(a.w, mult, o.w);
    }
    buf[warp][lane] = o;
    __syncthreads();
    if (warp)
        return;
#pragma unroll
    for (int w = 1; w < Warps; ++w) {
        float4 b = buf[w][lane];
        o.x += b.x;
        o.y += b.y;
        o.z += b.z;
        o.w += b.w;
    }
    storeHead<false>(qkv, out, mirror, nullptr, nullptr, Heads * (Packed / 2), Heads * (Q / 2 + KV), kv * 16,
                     16 * Heads, m, r, h, o, sSum, halfOut, first, second, push);
}

bool voltaPrefillPair(Device &d, B *keys, B *replica, int capacity, int m, bool local, B *out, B *mirror);
void voltaPrefillRows(cudaStream_t stream, const B *qBase, int qStride, const B *gBase, int gStride,
                      const Row *rows, B *keys, B *values, int capacity, int m, bool local, B *out, B *mirror,
                      B *first, B *second, int pairSide = 0, int maxSplitN = 0) {
    constexpr size_t kSmemBytes = 65536;
    voltaPrefillMR<1, 8, 4, 2, false><<<(m + 7) / 8, 256, kSmemBytes, stream>>>(
        qBase, qStride, gBase, gStride, keys, values, rows, capacity, out, mirror, nullptr, nullptr, m, local,
        first, second, true, 1, pairSide, nullptr, maxSplitN);
}

int voltaAttentionRows(const Device &d, B *&first, B *&second);
B *voltaTail(Device &d, Layer &layer, int heads);
float *voltaPrefillScratch(const Device &d, size_t &bytes);

B *voltaReplica(Device &d, Layer &layer);

// A prefill or a change of verification width only refreshes touched tiles.
// The local window can cross its ring boundary in the middle of an append.

__global__ void copyCacheTiles(const B *src, B *dst, const Row *rows, int m, int cap) {
    int begin = rows[0].pos >> 4;
    int tile = begin + blockIdx.x;
    if (tile > (rows[m - 1].pos >> 4))
        return;
    size_t i = (size_t(blockIdx.y) * cap * D + size_t(tile * 16 % cap) * D) / 8 + threadIdx.x;
    reinterpret_cast<uint4 *>(dst)[i] = reinterpret_cast<const uint4 *>(src)[i];
}

template <int Heads>
void runVoltaGroup(Device &d, Layer &layer, B *tail, int m, bool local, B *out, B *mirror, B *remote0 = nullptr,
                   B *remote1 = nullptr, bool pushOut = false, VoltaHalfReceive receive = {}) {
    // Capture a fixed grid. Each replay bounds its active splits by the
    // current position, keeping short prompts cheap and long KV reads parallel.
    auto &a = d.t;
    int capacity = layer.cap;
    B *keys = layer.cache, *values = keys + size_t(d.batch) * capacity * Heads * D;
    if (d.fqTarget) {
        // Partition KV identically for one token and a full 16-row draft.
        static_assert(size_t(1024) * 32 * (D + 2) * sizeof(float) <= BlasBytes);
        int splits = std::max(1, std::min(64, 1024 / m));
        float *partial = m * splits > 64 && splits > 1 ? static_cast<float *>(a.blasSpace) : a.partial;
        auto *stats = reinterpret_cast<float2 *>(partial + size_t(m) * Heads * (Q / 2) * splits);
        fractionalGroup<Heads><<<dim3(m * Heads, splits), 32, 0, d.stream>>>(
            a.packed, keys, values, tail, a.row, capacity, local, splits, partial, stats);
        voltaMerge<Heads, 4><<<m * Heads * 16, 128, 0, d.stream>>>(
            a.packed, out, mirror, partial, stats, a.row, m, local, splits, 2, nullptr, nullptr, false);
        return;
    }
    B *replica = nullptr;
    if constexpr (Heads == 1) {
        replica = voltaReplica(d, layer);
        if (replica)
            copyCacheTiles<<<dim3((m + 30) / 16, 2), 256, 0, d.stream>>>(keys, replica, a.row, m, capacity);
    }
    int groups = Heads * m;
    bool halfOut = m > 1 && (mirror || (!d.peer && !d.fqTarget && d.gg.target == GGLayout::None));
    B *first, *second;
    int slots = std::max(64, voltaAttentionRows(d, first, second)) / m;
    if (remote0) {
        first = remote0;
        second = remote1;
    }
    if (m == 1 && d.batch == 1) {
        if constexpr (Heads == 2) {
            constexpr int S = 40;
            auto *stats = reinterpret_cast<float2 *>(a.partial + size_t(Heads) * S * 16 * D);
            if (local || capacity <= 8192) {
                voltaDecodeDSplitDB<2, 4><<<dim3(2, S), 128, 0, d.stream>>>(
                    a.packed, keys, values, tail, a.row, capacity, a.partial, stats, local, S);
                voltaMergeFast<2, 4, 4, 64><<<2 * 16 * 4, 128, 0, d.stream>>>(
                    a.packed, out, mirror, a.partial, stats, a.row, local, S, 0, first, second, false);
            } else {
                voltaDecodeOverlap<2, 4><<<dim3(2, S), 128, 0, d.stream>>>(
                    a.packed, keys, values, tail, a.row, capacity, a.partial, stats, false, S);
                voltaMergeFast<2, 4, 4, 64><<<2 * 16 * 4, 128, 0, d.stream>>>(
                    a.packed, out, mirror, a.partial, stats, a.row, false, S, 4, first, second, false);
            }
        } else {
            const bool push = remote0 != nullptr;
            if (local || capacity <= 8192) {
                constexpr int S = 64;
                auto *stats = reinterpret_cast<float2 *>(a.partial + size_t(Heads) * S * 16 * D);
                voltaDecodeDSplitDB<1, 4><<<dim3(1, S), 128, 0, d.stream>>>(
                    a.packed, keys, values, tail, a.row, capacity, a.partial, stats, local, S);
                voltaMergeFast<1, 4, 4, 64><<<16 * 4, 128, 0, d.stream>>>(
                    a.packed, out, mirror, a.partial, stats, a.row, local, S, 0, first, second, push);
            } else {
                int s = std::min(slots, 80);
                auto *stats = reinterpret_cast<float2 *>(a.partial + size_t(Heads) * s * 16 * D);
                voltaDecodeOverlap<1, 4><<<dim3(1, s), 128, 0, d.stream>>>(
                    a.packed, keys, values, tail, a.row, capacity, a.partial, stats, false, s);
                voltaMergeFast<1, 4, 4, 128><<<16 * 4, 128, 0, d.stream>>>(
                    a.packed, out, mirror, a.partial, stats, a.row, false, s, 4, first, second, push);
            }
        }
        return;
    }
    if (d.batch == 1 && m >= 2 && m <= 16 && !local && capacity > 8192) {
        int maxS = (m <= 8 ? 80 : 40) / Heads;
        int sk = std::min(slots, maxS);
        if (sk >= 2) {
            constexpr int qStride = Heads * (Packed / 2);
            const B *gBase = a.packed + Heads * (Q / 2 + KV);
            int blocks = Heads * ((m + 7) / 8);
            auto *st = reinterpret_cast<float2 *>(a.partial + size_t(sk) * m * Heads * 16 * D);
            voltaPrefillMR<Heads, 8, 4, 2, true><<<dim3(blocks, sk), 256, 65536, d.stream>>>(
                a.packed, qStride, gBase, qStride, keys, values, a.row, capacity, out, mirror, a.partial, st, m,
                false, first, second, halfOut, sk, 0, tail);
            voltaVerifyMerge<Heads, 4, 128><<<m * Heads * 16 + receive.blocks(m, 128), 128, 0, d.stream>>>(
                a.packed, out, mirror, a.partial, st, a.row, m, sk, first, second, halfOut,
                pushOut || remote0 != nullptr, receive);
            return;
        }
    }
    int limit = groups <= 4 ? 64 : groups <= 8 ? 48 : groups < 256 ? std::max(2, 384 / groups) : 1;
    // Target 256 CTAs in total for one long-context decode token.
    // Bound the graph grid by the existing partial workspace and cache capacity.
    using LongSplits = std::integral_constant<int, 256 / Heads>;
    if (m == 1 && !local && capacity > 8192)
        limit = std::min(LongSplits::value, (capacity + 127) / 128);
    int splits = std::min(slots, limit);
    if (splits <= 1) {
        if constexpr (Heads == 1) {
            if (m > 512 && first && mirror && !tail && d.batch == 1 &&
                voltaPrefillPair(d, keys, replica, capacity, m, local, out, mirror))
                return;
        }
        if (d.batch == 1 && !tail && m >= 128) {
            constexpr int qStride = Heads * (Packed / 2);
            const B *gBase = a.packed + Heads * (Q / 2 + KV);
            constexpr size_t kSmemBytes = 65536;
            if constexpr (Heads == 2) {
                if (!local && m <= 1024 && !mirror && !first) {
                    size_t scratchBytes = 0;
                    float *scratch = voltaPrefillScratch(d, scratchBytes);
                    size_t perSplit = size_t(m) * Heads * 16 * (D * sizeof(float) + sizeof(float2));
                    int sk = std::min(3, int(scratchBytes / std::max<size_t>(perSplit, 1)));
                    if (sk >= 2 && scratch) {
                        int blocks = Heads * ((m + 7) / 8);
                        auto *st = reinterpret_cast<float2 *>(scratch + size_t(sk) * m * Heads * 16 * D);
                        voltaPrefillMR<Heads, 8, 4, 2, true><<<dim3(blocks, sk), 256, kSmemBytes, d.stream>>>(
                            a.packed, qStride, gBase, qStride, keys, values, a.row, capacity, out, nullptr,
                            scratch, st, m, false, nullptr, nullptr, halfOut, sk);
                        int totalHeads = m * Heads * 16;
                        voltaPrefillMergeK<Heads, 8><<<(totalHeads + 7) / 8, 256, 0, d.stream>>>(
                            a.packed, out, scratch, st, a.row, m, sk, halfOut);
                        return;
                    }
                }
            }
            int blocks = Heads * ((m + 7) / 8);
            voltaPrefillMR<Heads, 8, 4, 2, false><<<blocks, 256, kSmemBytes, d.stream>>>(
                a.packed, qStride, gBase, qStride, keys, values, a.row, capacity, out, mirror, nullptr, nullptr,
                m, local, first, second, halfOut, 1);
            return;
        }
        voltaGroup<Heads, false><<<groups, 32, 0, d.stream>>>(a.packed, keys, values, tail, a.row, capacity,
                                                              out, mirror, nullptr, nullptr, m, local, 1, 1,
                                                              first, second, halfOut);
        return;
    }
    int per = groups <= 4 || groups > 48 ? 1 : groups <= 12 ? 4 : 2;
    auto *stats = reinterpret_cast<float2 *>(a.partial + size_t(groups) * splits * 16 * D);
    voltaGroup<Heads, true><<<dim3(groups, splits), 32, 0, d.stream>>>(
        a.packed, keys, values, tail, a.row, capacity, out, mirror, a.partial, stats, m, local, splits, per,
        first, second, halfOut);
    auto merge = [&](auto threads) {
        constexpr int Warps = decltype(threads)::value;
        constexpr int Limit = Warps == 16 ? LongSplits::value : 64;
        int blocks = groups * 16 + receive.blocks(m, Warps * 32);
        voltaMerge<Heads, Warps, Limit><<<blocks, Warps * 32, 0, d.stream>>>(
            a.packed, out, mirror, a.partial, stats, a.row, m, local, splits, per, first, second, halfOut,
            pushOut || remote0 != nullptr, receive);
    };
    if (splits > 64)
        merge(std::integral_constant<int, 16>{});
    else if (groups <= 12)
        merge(std::integral_constant<int, 8>{});
    else if (groups <= 24)
        merge(std::integral_constant<int, 4>{});
    else
        merge(std::integral_constant<int, 1>{});
}

template <int Heads> void initVoltaAttention() {
    cudaFuncAttributes attr;
    auto load = [&](auto kernel) { GPU(cudaFuncGetAttributes(&attr, kernel)); };
    auto loadDyn64 = [&](auto kernel) {
        GPU(cudaFuncGetAttributes(&attr, kernel));
        GPU(cudaFuncSetAttribute(reinterpret_cast<const void *>(kernel),
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        GPU(cudaFuncSetAttribute(reinterpret_cast<const void *>(kernel),
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    };
    load(voltaGroup<Heads, true>);
    load(voltaGroup<Heads, false>);
    load(voltaMerge<Heads, 1>);
    load(voltaMerge<Heads, 4>);
    load(voltaMerge<Heads, 8>);
    load(voltaMerge<Heads, 16, 256 / Heads>);
    loadDyn64(voltaPrefillMR<Heads, 8, 4, 2, false>);
    loadDyn64(voltaPrefillMR<Heads, 8, 4, 2, true>);
    if constexpr (Heads == 1) {
        load(voltaPrefillMR<1, 4, 2, 1, true, true>);
        load(voltaVerifyMerge<1, 8, 160, 2>);
    }
    load(voltaVerifyMerge<Heads, 4, 128>);
    if constexpr (Heads == 2) {
        load(voltaDecodeDSplitDB<2, 4>);
        load(voltaDecodeOverlap<2, 4>);
        load(voltaMergeFast<2, 4, 4, 64>);
        load(voltaPrefillMergeK<Heads, 8>);
    } else {
        load(voltaDecodeDSplitDB<1, 4>);
        load(voltaDecodeOverlap<1, 4>);
        load(voltaMergeFast<1, 4, 4, 64>);
        load(voltaMergeFast<1, 4, 4, 128>);
    }
}
