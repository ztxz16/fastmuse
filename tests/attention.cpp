#include "core.h"
#include <cuda_fp16.h>
#include <cuda_fp8.h>

using namespace fastmuse;

namespace {
// Zero Q and K give an exact uniform distribution. Put impulses on both
// sides of each mask boundary so even a one-token error changes the result.
template <typename Cache, int n = AttentionPrefillMin, bool decode = false>
bool checkMask(bool local) {
    constexpr int start = 2 * Window + 17;
    constexpr int pulses[] = {start - Window, start - Window + 1, start - 1, start + 1, start + n - 1};
    Device d{};
    d.batch = 2;
    d.gg.target = decode ? GGLayout::None : GGLayout::Native;
    Layer l{};
    l.fp8 = sizeof(Cache) == 1;
    l.cap = local ? Window + bucket(n) : start + n;
    auto &a = d.t;
    Allocation mem;
    auto plan = [&] {
        l.cache = reinterpret_cast<B *>(mem.take<Cache>(2 * d.batch * l.cap * KV));
        a.row = mem.take<Row>(n);
        a.packed = mem.take<B>(n * Packed);
        a.attention = mem.take<B>(n * Q);
        a.partial = mem.take<float>(n * (32 * 130 + 2));
#if FASTMUSE_SM >= 80
        if constexpr (decode)
            a.blasSpace = mem.take<char>(verifyAttentionBytes(n));
#endif
        if constexpr (!decode && n < AttentionPrefillMin)
            a.blasSpace = mem.take<char>(BlasBytes);
        a.mid = mem.take<B>(n * F);
    };
    plan();
    mem.reserve();
    plan();
    GPU(cudaMemset(mem.ptr, 0, mem.used));
    std::vector<Row> rows(n);
    // Packed V is BF16. Scatter converts it to the native cache representation.
    std::vector<Cache> history(l.cap * KV, Cache(0.f));
    std::vector<B> packed(n * Packed, B(0.f)), output(n * Q);
    for (int i = 0; i < n; ++i)
        rows[i] = {1, 1, start + i};
    for (int t : pulses)
        for (int j = 0; j < KV; ++j) {
            float value = j < D ? 256.f : -128.f;
            if (t < start)
                history[(t % l.cap) * KV + j] = Cache(value);
            else
                packed[(t - start) * Packed + Q + KV + j] = B(value);
        }
    auto *slot = reinterpret_cast<Cache *>(l.cache) + (d.batch + 1) * l.cap * KV;
    GPU(cudaMemcpy(slot, history.data(), history.size() * sizeof(Cache), cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(a.row, rows.data(), n * sizeof(Row), cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(a.packed, packed.data(), packed.size() * sizeof(B), cudaMemcpyHostToDevice));
    attend(d, l, n, local, {decode ? nullptr : rows.data(), nullptr, 0, 1, decode});
    GPU(cudaMemcpy(output.data(), a.attention, output.size() * sizeof(B), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
        int end = start + i + 1, begin = local ? end - Window : 0;
        int count = 0;
        for (int t : pulses)
            count += t >= begin && t < end;
        for (int j = 0; j < Q; ++j) {
            // A zero gate gives sigmoid(0) = 0.5.
            float ref = count * (j < Q / 2 ? 128.f : -64.f) / (end - begin);
            float got = float(output[i * Q + j]);
            if (!std::isfinite(got) || std::fabs(got - ref) > .005f * std::fabs(ref)) {
                std::fprintf(stderr, "attention local=%d row=%d col=%d got=%g expected=%g\n",
                             local, i, j, got, ref);
                return false;
            }
        }
    }
    return true;
}

// Distinct impulses make slot aliasing visible. Exercise short and long
// sequences together, including empty KV splits and a wrapped sliding window.
bool checkBatch(bool local, bool shard, int width, int count = 4, bool nv = true, bool fp8 = false,
                bool prompt = false) {
    const int starts[] = {count == 1 ? 131072 : 5 * Window + 13, 0, 30, 2 * Window + 17};
    // Two equal unaligned spans between a full group and a one-row tail.
    const int sizes[] = {513, 5, 5, 1};
    const int slots[] = {2, 0, 3, 1};
    std::vector<Row> rows;
    int ends[MaxBatch];
    for (int i = 0; i < count; ++i) {
        const int slot = count == 4 ? slots[i] : (i + count / 2) % count;
        for (int j = 0; j < (width ? width : sizes[i % 4]); ++j)
            rows.push_back({1, slot, starts[i % 4] + j});
        ends[i] = int(rows.size()) - 1;
    }
    const int n = int(rows.size()), channels = shard ? D : KV;
    const int stride = shard ? Packed / 2 : Packed;
    Device d{};
    d.batch = count;
    d.nvTarget = nv;
    Layer l{};
    l.fp8 = fp8;
    l.cap = local ? Window + bucket(n) : starts[0] + n;
    auto &a = d.t;
    Allocation mem;
    auto plan = [&] {
        l.cache = mem.take<B>((fp8 ? 1 : 2) * d.batch * l.cap * channels);
        a.row = mem.take<Row>(n);
        a.packed = mem.take<B>(n * stride);
        a.attention = mem.take<B>(n * Q);
        a.mid = mem.take<B>(size_t(n) * F);
        a.partial = mem.take<float>(std::max(n, 64) * (32 * 130 + 2));
        a.blasSpace = mem.take<char>(BlasBytes);
    };
    plan();
    mem.reserve();
    plan();
    GPU(cudaMemset(mem.ptr, 0, mem.used));
    GPU(cudaMemset(a.blasSpace, 0xff, BlasBytes));
    std::vector<B> packed(n * stride, B(0.f));
    // Keep slot impulses exactly representable, including the largest slot.
    const float amplitude = fp8 ? 4.f : 256.f;
    for (int i = 0; i < n; ++i)
        if (!i || rows[i].slot != rows[i - 1].slot)
            for (int j = 0; j < channels; ++j)
                packed[i * stride + 17 * channels + j] = B(amplitude * (rows[i].slot + 1));
    GPU(cudaMemcpy(a.row, rows.data(), n * sizeof(Row), cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(a.packed, packed.data(), packed.size() * sizeof(B), cudaMemcpyHostToDevice));
    AttentionBatch batch = width && !prompt ? AttentionBatch{nullptr, nullptr, 0, width}
                                            : AttentionBatch{rows.data(), ends, count};
    if (shard)
        attendShard(d, l, n, local, a.attention, nullptr, batch);
    else
        attend(d, l, n, local, batch);
#ifdef FASTMUSE_SM75
    std::vector<__half> out(n * Q);
#else
    std::vector<B> out(n * Q);
#endif
    GPU(cudaMemcpy(out.data(), a.attention, out.size() * sizeof(B), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
        int length = rows[i].pos + 1;
        float ref = .5f * amplitude * (rows[i].slot + 1) / (local ? std::min(Window, length) : length);
        for (int j = 0; j < 16 * channels; ++j) {
            float got = float(out[i * Q + j]);
            if (!std::isfinite(got) || std::fabs(got - ref) > .005f * ref) {
                std::fprintf(stderr, "local=%d shard=%d width=%d row=%d col=%d got=%g expected=%g\n",
                             local, shard, width, i, j, got, ref);
                return false;
            }
        }
    }
    return true;
}
} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count)
        return 77;
#ifdef FASTMUSE_SM75
    using Native = __half;
#else
    using Native = B;
#endif
    if (!checkMask<__nv_fp8_e4m3>(false))
        return 1;
#if FASTMUSE_SM >= 80
    if (!checkMask<B, 128>(true) || !checkMask<__nv_fp8_e4m3, 128>(false))
        return 1;
#endif
#if FASTMUSE_SM == 80 || FASTMUSE_SM == 86
    if (!checkMask<B, 512, true>(true) || !checkMask<__nv_fp8_e4m3, 257, true>(false))
        return 1;
#endif
    for (bool local : {false, true}) {
        if (!checkMask<Native>(local))
            return 1;
#ifdef FASTMUSE_SM75
        if (!local && (!checkBatch(false, true, 8, 1) || !checkBatch(false, false, 1, 1)))
            return 1;
        if (!local) {
            for (int width : {1, 4, 8})
                if (!checkBatch(false, true, width, 1, true, true))
                    return 1;
            for (int n : {5, 31, 128, 255})
                if (!checkBatch(false, true, n, 1, true, true, true))
                    return 1;
        }
        // Exercise both TP formats with real slot boundaries up to 512 verification rows.
        for (bool nv : {false, true}) {
            for (int batch : {3, 4, 9, 17, 33, MaxBatch})
                if (!checkBatch(local, true, 8, batch, nv))
                    return 1;
            if (!checkBatch(local, true, 1, 17, nv))
                return 1;
        }
        for (bool shard : {false, true})
            for (int width : {0, 1, 4, 8, 16})
                if (!checkBatch(local, shard, width) ||
                    (!local && !checkBatch(false, shard, width, 4, true, true)))
                    return 1;
#else
        // Head-sharded decode and verification use a full-width destination.
        // Also exercise the compact KV stride on a contiguous long append.
        for (int width : {1, 4, 8, 16})
            if (!checkBatch(local, true, width) || (!local && !checkBatch(false, true, width, 4, true, true)))
                return 1;
        if (!checkBatch(local, true, 257, 1, true, false, true))
            return 1;
#endif
    }
    return 0;
}
