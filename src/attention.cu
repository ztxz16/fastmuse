#include "device.cuh"
#include <cuda_fp8.h>

namespace fastmuse {
#include "attention.cuh"

#ifdef FASTMUSE_FLASHINFER
template <typename Cache>
void flashPrefill(B *packed, Cache *k, Cache *v, float *tmp, int rows, int keys, bool local, cudaStream_t);

// Use the same gate, rounding and optional per-head FP8 packing as groupedAttention.
template <bool Quant>
__global__ void finishPrefill(const B *packed, const float *tmp, B *out, uint8_t *quant, float *scales,
                              int rows) {
    const int warp = blockIdx.x * 4 + threadIdx.x / 32;
    const int idx = warp * 32 + threadIdx.x % 32;
    const auto *src = reinterpret_cast<const __nv_bfloat162 *>(tmp);
    float2 a = __bfloat1622float2(src[2 * idx]), b = __bfloat1622float2(src[2 * idx + 1]);
    float4 val = make_float4(a.x, a.y, b.x, b.y);
    storeHead<Quant>(packed, out, nullptr, quant, scales, Packed, Q + 2 * KV, 0, Q / D, rows,
                     warp / (Q / D), warp % (Q / D), val, 1.f);
}

// Both layouts must use the same attention reduction, even across a ring wrap.
// Only gather the visible window. The FFN scratch is idle until after attention.
static_assert((Window - 1 + AttentionPrefillMin) * 2 * KV <= AttentionPrefillMin * F);
__global__ void gatherWindow(const uint4 *k, const uint4 *v, uint4 *dst, int first, int count, int cap) {
    constexpr int stride = KV * sizeof(B) / sizeof(uint4);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count * stride) {
        int src = first * stride + i;
        if (src >= cap * stride)
            src -= cap * stride;
        dst[i] = k[src];
        dst[count * stride + i] = v[src];
    }
}

template <typename Cache>
static void contiguousPrefill(Device &d, Layer &l, Cache *k, Cache *v, int m, bool local, const Row &first) {
    int begin = local ? std::max(0, first.pos - Window + 1) : 0;
    int count = first.pos + m - begin, offset = begin % l.cap;
    size_t base = size_t(first.slot) * l.cap * KV;
    auto &a = d.t;
    // The 257-row warmup starts at position zero, so explicitly exercise the
    // gather there before the runtime seals CUDA's lazy kernel initialization.
    if (sizeof(Cache) == sizeof(B) && local && (offset + count > l.cap || (m == AttentionPrefillMin && !sealed()))) {
        int vectors = count * KV * sizeof(B) / sizeof(uint4);
        gatherWindow<<<(vectors + 255) / 256, 256, 0, d.stream>>>(
            reinterpret_cast<const uint4 *>(k + base), reinterpret_cast<const uint4 *>(v + base),
            reinterpret_cast<uint4 *>(a.mid), offset, count, l.cap);
        k = reinterpret_cast<Cache *>(a.mid);
        v = k + count * KV;
    } else {
        k += base + offset * KV;
        v += base + offset * KV;
    }
    // No split-KV. The existing partial workspace holds at least Q floats per row.
    flashPrefill(a.packed, k, v, a.partial, m, count, local, d.stream);
    int blocks = m * (Q / D) / 4;
    if (!d.peer && d.gg.target == GGLayout::None)
        finishPrefill<true><<<blocks, 128, 0, d.stream>>>(a.packed, a.partial, nullptr, a.quant, a.scales, m);
    else
        finishPrefill<false><<<blocks, 128, 0, d.stream>>>(a.packed, a.partial, a.attention, nullptr, nullptr, m);
}
#endif

template <int Heads, typename Cache>
__global__ void scatterQkv(B *packed, Cache *k, Cache *v, const Row *rows, int cap, bool rotary) {
    int r = blockIdx.x, head = blockIdx.y * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (head >= 18 * Heads)
        return;
    const Row row = rows[r];
    const auto offset = (size_t(row.slot) * cap + row.pos % cap) * (Heads * D) + (head % Heads) * D;
    using Pair = __nv_bfloat162;
    Pair *src = reinterpret_cast<Pair *>(packed + size_t(r) * (17 * 2 * D * Heads) + head * D) + lane;
    // Store the operands exactly as consumed by the MMA. On SM75 a
    // cached operand used to be converted on every access, for every Q.
    auto operand = [](Pair pair) {
#ifdef FASTMUSE_SM75
        auto value = __float22half2_rn(bf162ToFloat2Fast(pair));
        return *reinterpret_cast<Pair *>(&value);
#else
        return pair;
#endif
    };
    auto store = [&](Cache *cache, Pair left, Pair right) {
        if constexpr (sizeof(Cache) == 1) {
            auto *dst = reinterpret_cast<uint16_t *>(cache + offset) + lane;
            dst[0] = __nv_fp8x2_e4m3(__bfloat1622float2(left)).__x;
            dst[32] = __nv_fp8x2_e4m3(__bfloat1622float2(right)).__x;
        } else {
            auto *dst = reinterpret_cast<Pair *>(cache + offset) + lane;
            dst[0] = operand(left);
            dst[32] = operand(right);
        }
    };
    if (head >= 17 * Heads) {
        store(v, src[0], src[32]);
        return;
    }
#ifdef FASTMUSE_SM75
    float2 a = bf162ToFloat2Fast(src[0]), b = bf162ToFloat2Fast(src[32]);
#else
    float2 a = __bfloat1622float2(src[0]), b = __bfloat1622float2(src[32]);
#endif
    float l = a.x * a.x + a.y * a.y, h = b.x * b.x + b.y * b.y;
    for (int d = 16; d; d >>= 1) {
        l += __shfl_down_sync(0xffffffff, l, d);
        h += __shfl_down_sync(0xffffffff, h, d);
    }
    float scale = rsqrtf(__shfl_sync(0xffffffff, l + h, 0) / 128.f + 1.e-5f);
    float w = head < 16 * Heads ? 3.87f : 1.f;
#ifdef FASTMUSE_SM75
    Pair left = floats2Bf162RnFast(a.x * scale * w, a.y * scale * w);
    Pair right = floats2Bf162RnFast(b.x * scale * w, b.y * scale * w);
    if (sizeof(Cache) == sizeof(B) && rotary) {
        float2 lf = bf162ToFloat2Fast(left), rf = bf162ToFloat2Fast(right);
        auto rotateF = [&](float &lo, float &hi, int d) {
            float angle = float(row.pos) / powf(500000.f, float(d) / 64);
            float c = cosf(angle), s = sinf(angle), x = lo, y = hi;
            lo = roundBf16Fast(x * c - y * s);
            hi = roundBf16Fast(__fmaf_rn(x, s, __fmul_rn(y, c)));
        };
        rotateF(lf.x, rf.x, 2 * lane);
        rotateF(lf.y, rf.y, 2 * lane + 1);
        Pair *dst = head < 16 * Heads ? src : reinterpret_cast<Pair *>(k + offset) + lane;
        __half2 h0 = __floats2half2_rn(lf.x, lf.y);
        __half2 h1 = __floats2half2_rn(rf.x, rf.y);
        dst[0] = *reinterpret_cast<Pair *>(&h0);
        dst[32] = *reinterpret_cast<Pair *>(&h1);
        return;
    }
#else
    Pair left = __floats2bfloat162_rn(a.x * scale * w, a.y * scale * w);
    Pair right = __floats2bfloat162_rn(b.x * scale * w, b.y * scale * w);
    if (rotary) {
        auto rotate = [&](B &lo, B &hi, int d) {
            float angle = float(row.pos) / powf(500000.f, float(d) / 64);
            float c = cosf(angle), s = sinf(angle), x = float(lo), y = float(hi);
            lo = B(x * c - y * s);
            hi = B(__fmaf_rn(x, s, __fmul_rn(y, c)));
        };
        rotate(left.x, right.x, 2 * lane);
        rotate(left.y, right.y, 2 * lane + 1);
    }
#endif
    if (head < 16 * Heads) {
        src[0] = operand(left);
        src[32] = operand(right);
    } else
        store(k, left, right);
}
template <int Heads, typename Cache>
static void runAttention(Device &d, Layer &l, int m, bool local, B *output, B *mirror,
                         AttentionBatch batch, int q8GroupOffset = -1) {
    auto &a = d.t;
    constexpr bool fp8 = sizeof(Cache) == 1;
    auto *k = reinterpret_cast<Cache *>(l.cache), *v = k + size_t(d.batch) * l.cap * (Heads * D);
    scatterQkv<Heads><<<dim3(m, (18 * Heads + 3) / 4), 128, 0, d.stream>>>(a.packed, k, v, a.row, l.cap, local);
#ifdef FASTMUSE_SM75
    // A short append to a long prefix would launch only ceil(m/4) blocks
    // per KV head. Reuse the verifier's split-KV reduction for a single run.
    const int pairs = m * Heads;
    const bool splitPrompt = fp8 && batch.prompt && batch.runs <= 1 && q8GroupOffset < 0 &&
                             a.blasSpace && m >= 4 && pairs <= 256 && batch.prompt[0].pos >= 16384;
    // A CTA shares KV across four queries. Bound the tail of every
    // unaligned request without copying or padding any rows.
    if (!splitPrompt && batch.prompt && q8GroupOffset < 0 && m >= AttentionPrefillMin) {
        auto launch = [&](int start, int n, int spans) {
            const dim3 blocks((n + 3) / 4, Heads, spans);
            const bool halfOutput = Heads == 1 ? !d.w8a8 : d.nvTarget;
            const float scale = 1.f / sqrtf(float(D));
            auto *x = a.packed + start * Heads * (Packed / 2);
            auto *y = output + start * Q;
            auto *other = mirror ? mirror + start * Q : nullptr;
            if (!fp8 && local)
                prefillTuring<true, Heads, false><<<blocks, 128, 0, d.stream>>>(
                    x, k, v, a.row + start, l.cap, y, other, n, Window - 1, scale, -1, halfOutput);
            else
                prefillTuring<false, Heads, false><<<blocks, 128, 0, d.stream>>>(
                    x, k, v, a.row + start, l.cap, y, other, n, -1, scale, -1, halfOutput);
        };
        int longest = 0, maxEnd = 0, start = 0;
        const int runs = std::max(batch.runs, 1);
        const auto endRow = [&](int i) { return runs == 1 ? m : batch.ends[i] + 1; };
        for (int i = 0; i < runs; ++i) {
            int end = endRow(i);
            longest = std::max(longest, end - start);
            maxEnd = std::max(maxEnd, batch.prompt[end - 1].pos + 1);
            start = end;
        }
        // Short TP prompts have too little parallelism after sharing KV.
        if (longest >= AttentionPrefillMin && (fp8 || Heads == 2 || (m >= 384 && maxEnd > Window))) {
            start = 0;
            for (int i = 0; i < runs; ++i) {
                int end = endRow(i);
                int n = end - start;
                // A complete four-row tile cannot cross this boundary.
                if (end != m && n % 4 == 0)
                    continue;
                int spans = 1;
                while (i + 1 < runs && endRow(i + 1) - end == n) {
                    end += n;
                    ++spans;
                    ++i;
                }
                launch(start, n, spans);
                start = end;
            }
            return;
        }
    }
#elif defined(FASTMUSE_FLASHINFER)
    if constexpr (Heads == 2) {
        if (batch.prompt && batch.runs <= 1 && m >= AttentionPrefillMin)
            return contiguousPrefill(d, l, k, v, m, local, *batch.prompt);
    }
#endif
    int splits = m <= 4 ? 8 : m <= 16 ? 4 : m <= 32 ? 2 : 1;
    float *scratch = a.partial;
#ifdef FASTMUSE_SM75
    const bool splitShard = Heads == 1 && (d.gg.target == GGLayout::Q8Tiles || d.nvTarget);
    if (splitShard && m <= 8)
        splits = m <= 4 ? 16 : 8;
    if (m == 1 && l.cap > Window / 2)
        splits = Heads == 1 && !local && l.cap > 4 * Window ? 32 : 16;
    // Four queries from the same request share one KV tile. Keep very small
    // groups on the warp-reduced kernel, particularly in the sliding window.
    const bool longKv = !local && l.cap > 4 * Window;
    const bool wideSplit = fp8 && pairs == 4 && l.cap >= 131072;
    const bool verify = batch.width >= 4 && batch.width % 4 == 0 && a.blasSpace && q8GroupOffset < 0 &&
                        (m <= 64 || ((d.nvTarget || (Heads == 1 && blockFp8(d))) && pairs <= 512)) &&
                        (pairs > 16 || (!local && pairs >= 12) || (longKv && pairs >= 8) || wideSplit);
    // The idle BLAS workspace covers 1024 (row, KV head, partition) triples.
    static_assert(1024 * 16 * (D + 2) * sizeof(float) <= BlasBytes);
    const bool splitTiles = verify || splitPrompt;
    if (splitTiles) {
        if (wideSplit)
            splits = 128;
        else if ((splitPrompt && pairs <= 8) ||
            (Heads == 1 && !local && pairs == 8 && batch.width == 8 && l.cap >= 65536))
            splits = 64;
        else if (pairs <= 16)
            splits = longKv ? 32 : 16;
        else if (pairs <= 32)
            splits = longKv ? 16 : 8;
        else
            splits = pairs <= 64 ? 8 : pairs <= 128 ? 4 : 2;
        scratch = static_cast<float *>(a.blasSpace);
    } else if (longKv && a.blasSpace && pairs <= 16) {
        // Ordinary decode and short verification widths otherwise launch as
        // few as 16 CTAs. Keep the graph fixed, cap active work at run time.
        splits = pairs <= 2 ? 64 : pairs <= 4 ? 32 : 16;
        scratch = static_cast<float *>(a.blasSpace);
    }
#endif
    const size_t heads = size_t(m) * (Heads * 16) * splits;
    auto *ml = reinterpret_cast<float2 *>(scratch + heads * D);
#ifdef FASTMUSE_SM75
    if constexpr (Heads == 1) {
        // Both shards use the same crossover. Only the first owns the TP events.
        if (m > directTileRows(d) && !splitTiles) {
            if (q8GroupOffset >= 0) {
                const int blocks = (m + 3) / 4;
                const float scale = 1.f / sqrtf(128.f);
                if (!fp8 && local)
                    prefillTuring<true, 1, true><<<blocks, 128, 0, d.stream>>>(
                        a.packed, k, v, a.row, l.cap, output, mirror, m, Window - 1, scale, q8GroupOffset, true);
                else
                    prefillTuring<false, 1, true><<<blocks, 128, 0, d.stream>>>(
                        a.packed, k, v, a.row, l.cap, output, mirror, m, -1, scale, q8GroupOffset, true);
                return;
            }
            if constexpr (!fp8) {
                if (local) {
                    int blocks = ((m + 127) / 128) * 64;
                    groupedAttentionPrefill2<true><<<blocks, 128, 0, d.stream>>>(
                        a.packed, k, v, a.row, l.cap, output, mirror, m, Window - 1, 1.f / sqrtf(128.f), !d.w8a8);
                } else {
                    groupedAttentionPrefill2<false><<<(m + 1) / 2, 128, 0, d.stream>>>(
                        a.packed, k, v, a.row, l.cap, output, mirror, m, -1, 1.f / sqrtf(128.f), !d.w8a8);
                }
                return;
            }
        }
    }
    auto runGrouped = [&](auto halfOut) {
        constexpr bool HalfOut = decltype(halfOut)::value;
        if (splitTiles) {
            dim3 grid((m + 3) / 4, Heads, splits);
            if (!fp8 && local)
                prefillTuring<true, Heads, false, true><<<grid, 128, 0, d.stream>>>(
                    a.packed, k, v, a.row, l.cap, output, mirror, m, Window - 1,
                    1.f / sqrtf(float(D)), -1, HalfOut, scratch, ml);
            else
                prefillTuring<false, Heads, false, true><<<grid, 128, 0, d.stream>>>(
                    a.packed, k, v, a.row, l.cap, output, mirror, m, -1,
                    1.f / sqrtf(float(D)), -1, HalfOut, scratch, ml);
        } else {
            auto grouped = [&](auto cache) {
                groupedAttention<false, Heads == 1, decltype(cache)::value, HalfOut>
                    <<<dim3(Heads * m, splits), 128, 0, d.stream>>>(
                        a.packed, k, v, a.row, l.cap, output, nullptr, nullptr, scratch, ml, nullptr, m, Heads,
                        Heads * (Packed / 2), Heads * (Q / 2 + KV), local ? Window - 1 : -1,
                        1.f / sqrtf(float(D)), splits, mirror);
            };
            if (splitShard && m > 1)
                grouped(std::true_type{});
            else
                grouped(std::false_type{});
        }
        if (splits == 1)
            return;
        const int Threads = (m <= 2 || (Heads == 1 && m <= 8)) ? 32 : (Heads == 1 && m <= 16) ? 64 : 128;
        int blocks = Heads * m * 16 * 32 / Threads;
        if (splits == 128)
            mergeAttention<128, Heads, HalfOut>
                <<<blocks, Threads, 0, d.stream>>>(a.packed, output, mirror, scratch, ml, m);
        else if (splits == 64)
            mergeAttention<64, Heads, HalfOut>
                <<<blocks, Threads, 0, d.stream>>>(a.packed, output, mirror, scratch, ml, m);
        else if (splits == 32)
            mergeAttention<32, Heads, HalfOut>
                <<<blocks, Threads, 0, d.stream>>>(a.packed, output, mirror, scratch, ml, m);
        else if (splits == 16)
            mergeAttention<16, Heads, HalfOut>
                <<<blocks, Threads, 0, d.stream>>>(a.packed, output, mirror, scratch, ml, m);
        else if (splits == 8)
            mergeAttention<8, Heads, HalfOut>
                <<<blocks, Threads, 0, d.stream>>>(a.packed, output, mirror, scratch, ml, m);
        else if (splits == 4)
            mergeAttention<4, Heads, HalfOut>
                <<<blocks, Threads, 0, d.stream>>>(a.packed, output, mirror, scratch, ml, m);
        else
            mergeAttention<2, Heads, HalfOut>
                <<<blocks, Threads, 0, d.stream>>>(a.packed, output, mirror, scratch, ml, m);
    };
    if (d.nvTarget || (Heads == 1 && !d.w8a8 && (blockFp8(d) || m > TuringSmallRows)))
        runGrouped(std::true_type{});
    else
        runGrouped(std::false_type{});
#else
    auto *done = reinterpret_cast<int *>(ml + heads);
    if (splits > 1)
        GPU(cudaMemsetAsync(done, 0, Heads * m * sizeof(int), d.stream));
    if (m >= 8 && !d.peer && d.gg.target == GGLayout::None)
        groupedAttention<true><<<dim3(Heads * m, splits), 128, 0, d.stream>>>(
            a.packed, k, v, a.row, l.cap, nullptr, a.quant, a.scales, a.partial, ml, done, m, Heads,
            Heads * (Packed / 2), Heads * (Q / 2 + KV), local ? Window - 1 : -1, 1.f / sqrtf(128.f), splits);
    else
        groupedAttention<false, Heads == 1><<<dim3(Heads * m, splits), 128, 0, d.stream>>>(
            a.packed, k, v, a.row, l.cap, output, nullptr, nullptr, a.partial, ml, done, m, Heads,
            Heads * (Packed / 2), Heads * (Q / 2 + KV), local ? Window - 1 : -1, 1.f / sqrtf(128.f), splits,
            mirror);
#endif
}
template <int Heads>
static void dispatchAttention(Device &d, Layer &l, int m, bool local, B *output, B *mirror,
                              AttentionBatch batch, int q8GroupOffset = -1) {
    if (l.fp8)
        runAttention<Heads, __nv_fp8_e4m3>(d, l, m, false, output, mirror, batch, q8GroupOffset);
    else
        runAttention<Heads, B>(d, l, m, local, output, mirror, batch, q8GroupOffset);
}
void attend(Device &d, Layer &l, int m, bool local, AttentionBatch batch) {
    dispatchAttention<2>(d, l, m, local, d.t.attention, nullptr, batch);
}
#ifdef FASTMUSE_SM75
void initAttentionTuring() {
    auto cfg = [](const void *fn) {
        GPU(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    };
    cfg((const void *)prefillTuring<true, 1, false, true>);
    cfg((const void *)prefillTuring<false, 1, false, true>);
    cfg((const void *)prefillTuring<false, 1, false, true, __nv_fp8_e4m3>);
    cfg((const void *)prefillTuring<true, 2, false, true>);
    cfg((const void *)prefillTuring<false, 2, false, true>);
    cfg((const void *)prefillTuring<false, 2, false, true, __nv_fp8_e4m3>);
    cfg((const void *)groupedAttentionPrefill2<true>);
    cfg((const void *)groupedAttentionPrefill2<false>);
    cfg((const void *)prefillTuring<true, 1, false>);
    cfg((const void *)prefillTuring<true, 2, false>);
    cfg((const void *)prefillTuring<true, 1, true>);
    cfg((const void *)prefillTuring<false, 1, false>);
    cfg((const void *)prefillTuring<false, 1, false, false, __nv_fp8_e4m3>);
    cfg((const void *)prefillTuring<false, 2, false>);
    cfg((const void *)prefillTuring<false, 2, false, false, __nv_fp8_e4m3>);
    cfg((const void *)prefillTuring<false, 1, true>);
    cfg((const void *)prefillTuring<false, 1, true, false, __nv_fp8_e4m3>);
    cfg((const void *)groupedAttention<false, true, false, false>);
    cfg((const void *)groupedAttention<false, true, true, false>);
    cfg((const void *)groupedAttention<false, true, false, true>);
    cfg((const void *)groupedAttention<false, true, true, true>);
    cfg((const void *)groupedAttention<false, false, false, false>);
    cfg((const void *)groupedAttention<false, false, false, true>);
}
void attendShard(Device &d, Layer &l, int m, bool local, B *output, B *mirror, AttentionBatch batch,
                 int q8GroupOffset) {
    dispatchAttention<1>(d, l, m, local, output, mirror, batch, q8GroupOffset);
}
#endif
} // namespace fastmuse
