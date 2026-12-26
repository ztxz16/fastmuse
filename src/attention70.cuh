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
    int active = min(splits, (tiles + per - 1) / per);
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
    union {
        __half probs[16][24];
        B gated[Heads == 1 && !Split ? 16 : 1][136];
    } __shared__ __align__(32) smem;
    auto &probs = smem.probs;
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
    // Overlapping valuesTile[8] loads with softmax hides V latency while keeping
    // register pressure at 232 (lower than Prefetch=7's 254, faster on 4K & 64K).
    constexpr int Prefetch = 0;
    Right ahead[Prefetch ? Prefetch : 1];
    auto keyAt = [&](int offset) {
        if (tail && offset == capMask)
            return reinterpret_cast<const __half *>(tail) + (size_t(row.slot) * 2 * Heads + kv) * 16 * D;
        return k + size_t(offset) * ld;
    };
    if constexpr (Prefetch > 0) {
        const auto *initKp = keyAt(pos);
#pragma unroll
        for (int j = 0; j < Prefetch; ++j)
            load_matrix_sync(ahead[j], initKp + j * 256, 16);
    }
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
            if (j < Prefetch)
                key = ahead[j];
            else
                load_matrix_sync(key, kp + j * 256, 16);
            mma_sync(score, query[j], key, score);
            // Overlap the V load with score normalization.
            load_matrix_sync(valuesTile[j], vp + j * 256, 16);
        }
        float decay[2];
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
            auto *target = reinterpret_cast<__half2 *>(&probs[rr + 2 * i][cc]);
            target[0] = __floats2half2_rn(a[0], a[1]);
            target[2] = __floats2half2_rn(a[2], a[3]);
        }
        __syncwarp();
        Left prob;
        load_matrix_sync(prob, &probs[0][0], 24);
        __syncwarp();
        if (__any_sync(0xffffffff, decay[0] != 1.f || decay[1] != 1.f)) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    acc[j].x[i] *= decay[(i & 2) >> 1];
        }
        pos = pos + 16 == padded ? 0 : pos + 16;
        const auto *nextKp = Prefetch ? keyAt(pos) : nullptr;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            mma_sync(acc[j], prob, valuesTile[j], acc[j]);
            if (j < Prefetch)
                load_matrix_sync(ahead[j], nextKp + j * 256, 16);
        }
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
    auto &gated = smem.gated;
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

template <int Heads, int Warps>
__global__ void voltaMerge(const B *qkv, B *out, B *mirror, const float *partial, const float2 *stats,
                           const Row *rows, int m, bool local, int splits, int per, B *first, B *second,
                           bool halfOut) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int head = blockIdx.x, g = head / 16, h = head % 16, r = g / Heads;
    int len = rows[r].pos + 1;
    int begin = local ? max(0, len - Window) : 0;
    int tiles = (len + 15) / 16 - begin / 16;
    int active = min(splits, (tiles + per - 1) / per);
    int start = (g * 16 + h) * splits;
    if (active == 1) {
        if (warp)
            return;
        float4 o = __ldg(reinterpret_cast<const float4 *>(partial) + size_t(start) * 32 + lane);
        float sum = stats[start].y;
        storeHead<false>(qkv, out, mirror, nullptr, nullptr, Heads * (Packed / 2), Heads * (Q / 2 + KV),
                         (g % Heads) * 16, 16 * Heads, m, r, h, o, sum, halfOut, first, second);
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
                         (g % Heads) * 16, 16 * Heads, m, r, h, o, sum, halfOut, first, second);
        return;
    }
    // Coalesced 512B warp-per-split reduction: warp 0 computes normalized split
    // weights once, then each warp streams full contiguous 512B partial rows.
    __shared__ float sw[64];
    __shared__ float sSum;
    __shared__ float4 buf[Warps][32];
    if (warp == 0) {
        float2 ml0 = lane < active ? stats[start + lane] : make_float2(-INFINITY, 0.f);
        float2 ml1 = lane + 32 < active ? stats[start + lane + 32] : make_float2(-INFINITY, 0.f);
        float peak = fmaxf(ml0.x, ml1.x);
#pragma unroll
        for (int step = 16; step; step >>= 1)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
        float w0 = lane < active ? exp2f(ml0.x - peak) : 0.f;
        float w1 = lane + 32 < active ? exp2f(ml1.x - peak) : 0.f;
        sw[lane] = w0;
        sw[lane + 32] = w1;
        float sum = w0 * ml0.y + w1 * ml1.y;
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
                     (g % Heads) * 16, 16 * Heads, m, r, h, o, sSum, halfOut, first, second);
}

int voltaAttentionRows(const Device &d, B *&first, B *&second);
B *voltaTail(Device &d, Layer &layer, int heads);

template <int Heads>
void runVoltaGroup(Device &d, B *keys, B *values, B *tail, int capacity, int m, bool local, B *out, B *mirror) {
    // Capture a fixed grid. Each replay bounds its active splits by the
    // current position, keeping short prompts cheap and long KV reads parallel.
    auto &a = d.t;
    int groups = Heads * m;
    bool halfOut = m > 1 && (mirror || (!d.peer && d.gg.target == GGLayout::None));
    B *first, *second;
    int slots = std::max(64, voltaAttentionRows(d, first, second)) / m;
    int limit = groups <= 4 ? 64 : groups <= 8 ? 48 : groups < 256 ? std::max(2, 384 / groups) : 1;
    int splits = std::min(slots, limit);
    if (splits <= 1) {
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
        voltaMerge<Heads, Warps><<<groups * 16, Warps * 32, 0, d.stream>>>(
            a.packed, out, mirror, a.partial, stats, a.row, m, local, splits, per, first, second, halfOut);
    };
    if (groups <= 12)
        merge(std::integral_constant<int, 8>{});
    else if (groups <= 24)
        merge(std::integral_constant<int, 4>{});
    else
        merge(std::integral_constant<int, 1>{});
}

template <int Heads> void initVoltaAttention() {
    cudaFuncAttributes attr;
    auto load = [&](auto kernel) { GPU(cudaFuncGetAttributes(&attr, kernel)); };
    load(voltaGroup<Heads, true>);
    load(voltaGroup<Heads, false>);
    load(voltaMerge<Heads, 1>);
    load(voltaMerge<Heads, 4>);
    load(voltaMerge<Heads, 8>);
}
