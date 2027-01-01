#include "core.h"
#include <bit>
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
        if constexpr (!decode)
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
    auto check = [&](int countRows) {
        for (int i = 0; i < countRows; ++i) {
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
    };
    if (!check(n))
        return false;
#ifndef FASTMUSE_SM75
    // The replay cases exercise native GGUF. Larger eight-way splits
    // spill from partial into the shared BLAS workspace.
    if constexpr (decode)
        return true;
    GPU(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking));
    bool ok = true;
    for (int m : {1, 4, 8, 17, 32, 33}) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        GPU(cudaStreamBeginCapture(d.stream, cudaStreamCaptureModeThreadLocal));
        attend(d, l, m, local, {});
        GPU(cudaStreamEndCapture(d.stream, &graph));
        GPU(cudaGraphInstantiate(&exec, graph, 0));
        for (int repeat = 0; repeat < 2; ++repeat) {
            GPU(cudaMemsetAsync(a.partial, 0x7f, n * (32 * 130 + 2) * sizeof(float), d.stream));
            if (m > 8)
                GPU(cudaMemsetAsync(a.blasSpace, 0x7f, verifyAttentionBytes(m), d.stream));
            GPU(cudaMemsetAsync(a.attention, 0xff, m * Q * sizeof(B), d.stream));
            GPU(cudaGraphLaunch(exec, d.stream));
            GPU(cudaStreamSynchronize(d.stream));
            GPU(cudaMemcpy(output.data(), a.attention, m * Q * sizeof(B), cudaMemcpyDeviceToHost));
            ok &= check(m);
        }
        GPU(cudaGraphExecDestroy(exec));
        GPU(cudaGraphDestroy(graph));
    }
    GPU(cudaStreamDestroy(d.stream));
    return ok;
#else
    return true;
#endif
}

// Distinct impulses make slot aliasing visible. Exercise short and long
// sequences together, including empty KV splits and a wrapped sliding window.
#if FASTMUSE_SM == 75
// A second request used to change the first request's FP8 KV partition count
// at both the 1024 and 4096 token boundaries. Compare the output bits.
bool checkVerifyBatch() {
    constexpr int width = 8, n = 2 * width, stride = Packed / 2;
    Device d{};
    d.batch = 2;
    d.w8a8 = true;
    Layer l{};
    l.fp8 = true;
    l.cap = 65536;
    auto &a = d.t;
    Allocation mem;
    auto plan = [&] {
        l.cache = mem.take<B>(d.batch * l.cap * D);
        a.row = mem.take<Row>(n);
        a.packed = mem.take<B>(n * stride);
        a.attention = mem.take<B>(n * Q);
        a.partial = mem.take<float>(64 * (32 * 130 + 2));
        a.blasSpace = mem.take<char>(BlasBytes);
    };
    plan();
    mem.reserve();
    plan();
    GPU(cudaMemset(mem.ptr, 0, mem.used));
    unsigned state = 17;
    auto value = [&] {
        state = 1664525u * state + 1013904223u;
        return (int(state >> 23) - 256) / 128.f;
    };
    std::vector<B> packed(n * stride);
    for (auto &v : packed)
        v = B(value());
    std::vector<__nv_fp8_e4m3> cache(4096 * D);
    for (int start : {768, 1600}) {
        Row rows[n];
        for (int i = 0; i < n; ++i)
            rows[i] = {1, i / width, start + i % width};
        GPU(cudaMemcpy(a.row, rows, sizeof(rows), cudaMemcpyHostToDevice));
        for (int i = 0; i < 4; ++i) {
            for (auto &v : cache)
                v = __nv_fp8_e4m3(value());
            auto *dst = reinterpret_cast<__nv_fp8_e4m3 *>(l.cache) + size_t(i) * l.cap * D;
            GPU(cudaMemcpy(dst, cache.data(), cache.size(), cudaMemcpyHostToDevice));
        }
        auto run = [&](int count) {
            GPU(cudaMemcpy(a.packed, packed.data(), packed.size() * sizeof(B), cudaMemcpyHostToDevice));
            attendShard(d, l, count, false, a.attention, nullptr, {nullptr, nullptr, 0, width});
            std::vector<uint16_t> out(width * Q);
            GPU(cudaMemcpy(out.data(), a.attention, out.size() * sizeof(B), cudaMemcpyDeviceToHost));
            return out;
        };
        auto single = run(width);
        if (single != run(n)) {
            std::fprintf(stderr, "batch-dependent verifier attention at position %d\n", start);
            return false;
        }
    }
    return true;
}
#endif

bool checkBatch(bool local, bool shard, int width, int count = 4, bool nv = true, bool fp8 = false,
                bool prompt = false, bool native = false, int capacity = 0) {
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
    if (native)
        d.gg.target = GGLayout::Native;
    Layer l{};
    l.fp8 = fp8;
    l.cap = local ? Window + bucket(n) : std::max(capacity, starts[0] + n);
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
            // Generic GGUF shards feed BF16 directly to the next projection.
            float got = native ? float(std::bit_cast<B>(out[i * Q + j])) : float(out[i * Q + j]);
            if (!std::isfinite(got) || std::fabs(got - ref) > .005f * ref) {
                std::fprintf(stderr, "local=%d shard=%d width=%d row=%d col=%d got=%g expected=%g\n",
                             local, shard, width, i, j, got, ref);
                return false;
            }
        }
    }
    return true;
}
#if FASTMUSE_SM >= 80
// The draft sees all proposed tokens, but the left edge of its window
// advances with the query. Exercise both a wrapped history and empty splits.
bool checkDraft(int batch, int width, bool shard) {
    const int m = batch * width, heads = shard ? 16 : 32;
    const int kv = heads / 4 * D, stride = heads * D + 2 * kv;
    const int cap = batch == 2 ? Window + width + 3 : 48;
    std::vector<Row> anchors(batch);
    std::vector<B> packed(m * stride, B(0.f)), cache(size_t(batch) * cap * 2 * kv, B(0.f));
    for (int b = 0; b < batch; ++b) {
        const int pos = batch == 2 && b ? 2 * cap + 9 : b % 31;
        anchors[b] = {1, batch - 1 - b, pos};
        for (int i = 0; i < width; i++)
            for (int h = 0; h < heads; h++)
                packed[(b * width + i) * stride + h * D + (i * 11 + h * 7) % D] = B(float((h % 3) + 1));
        for (int j = std::max(0, pos - Window + 1); j < pos + width; j++) {
            auto *k = j < pos ? cache.data() + (size_t(anchors[b].slot) * cap + j % cap) * 2 * kv
                              : packed.data() + (b * width + j - pos) * stride + heads * D;
            for (int h = 0; h < heads / 4; h++) {
                for (int d = 0; d < D; d++) {
                    k[h * D + d] = B(float((j * 5 + h + d) % 7 - 3));
                    k[kv + h * D + d] = B(float((j + 3 * h + 5 * d) % 13 - 6));
                }
                if (j == pos - Window + 1 || j == pos + width - 1)
                    k[kv + h * D] = B(128.f);
            }
        }
    }
    Allocation mem;
    Device dev{};
    B *x, *past, *y, *mirror;
    Row *rows;
    auto plan = [&] {
        x = mem.take<B>(packed.size());
        past = mem.take<B>(cache.size());
        rows = mem.take<Row>(batch);
        y = mem.take<B>(m * Q);
        mirror = shard ? mem.take<B>(m * Q) : nullptr;
        dev.t.blasSpace = mem.take<char>(BlasBytes);
    };
    plan();
    mem.reserve();
    plan();
    GPU(cudaMemcpy(x, packed.data(), packed.size() * sizeof(B), cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(past, cache.data(), cache.size() * sizeof(B), cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(rows, anchors.data(), batch * sizeof(Row), cudaMemcpyHostToDevice));
    draftAttention(dev, x, past, rows, cap, width, m, y, mirror);
    std::vector<B> got(m * Q), other(m * Q);
    GPU(cudaMemcpy(got.data(), y, got.size() * sizeof(B), cudaMemcpyDeviceToHost));
    if (shard)
        GPU(cudaMemcpy(other.data(), mirror, other.size() * sizeof(B), cudaMemcpyDeviceToHost));
    for (int r = 0; r < m; r++)
        for (int h = 0; h < heads; h++) {
            const auto &row = anchors[r / width];
            const int i = r % width, col = (i * 11 + h * 7) % D;
            double sum = 0, v[3]{};
            const int dims[] = {0, 43, D - 1};
            for (int j = std::max(0, row.pos + i - Window + 1); j < row.pos + width; j++) {
                const auto *k = j < row.pos ? cache.data() + (size_t(row.slot) * cap + j % cap) * 2 * kv
                                            : packed.data() + (r - i + j - row.pos) * stride + heads * D;
                k += h / 4 * D;
                double weight = std::exp(double(h % 3 + 1) * float(k[col]) / std::sqrt(double(D)));
                sum += weight;
                for (int t = 0; t < 3; t++)
                    v[t] += weight * float(k[kv + dims[t]]);
            }
            for (int t = 0; t < 3; t++) {
                int idx = r * Q + h * D + dims[t];
                double ref = v[t] / sum;
                if (!(std::abs(float(got[idx]) - ref) <= .004 * std::abs(ref) + .0001) ||
                    (shard && float(got[idx]) != float(other[idx]))) {
                    std::fprintf(stderr, "Draft mismatch at row %d head %d channel %d: %.7g vs %.7g\n", r, h,
                                 dims[t], float(got[idx]), ref);
                    return false;
                }
            }
        }
    return true;
}
#endif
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
#if FASTMUSE_SM == 75
    if (!checkVerifyBatch())
        return 1;
#endif
    if (!checkMask<__nv_fp8_e4m3>(false))
        return 1;
#if FASTMUSE_SM >= 80
    for (bool shard : {false, true})
        if (!checkDraft(2, 15, shard) || !checkDraft(4, 16, shard) || !checkDraft(16, 8, shard) ||
            !checkDraft(32, 8, shard) || !checkDraft(64, 8, shard))
            return 1;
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
#if FASTMUSE_SM == 75
        for (int width : {1, 4, 8})
            for (bool fp8 : {false, true})
                if (!(local && fp8) && !checkBatch(local, true, width, 1, false, fp8, false, true))
                    return 1;
        if (!checkBatch(local, true, 0, 4, false, false, true, true))
            return 1;
#endif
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
        // Both cases exceed one BLAS scratch slab with per-request split depth.
        if (!local && (!checkBatch(false, true, 8, 8, true, true, false, false, 65536) ||
                       !checkBatch(false, true, 4, 8, true, true, false, false, 131072)))
            return 1;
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
