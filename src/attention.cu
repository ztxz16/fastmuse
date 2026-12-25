#include "device.cuh"
#include <cuda_fp8.h>
#if FASTMUSE_SM == 70
#include <mma.h>
#include <type_traits>
#endif

namespace fastmuse {
#include "attention.cuh"

#if FASTMUSE_SM == 70
// Exact IEEE-754 float32 values of 500000.0 ** (-d / 64.0) for d = 0..63.
__constant__ float kRopeInvFreq70[64] = {
    1.000000000e+00f, 8.146172166e-01f, 6.636012197e-01f, 5.405809879e-01f, 4.403665960e-01f, 3.587302268e-01f,
    2.922278345e-01f, 2.380538136e-01f, 1.939227432e-01f, 1.579728127e-01f, 1.286873668e-01f, 1.048309505e-01f,
    8.539710194e-02f, 6.956595182e-02f, 5.666962266e-02f, 4.616405070e-02f, 3.760603070e-02f, 3.063452058e-02f,
    2.495540865e-02f, 2.032910660e-02f, 1.656044088e-02f, 1.349041983e-02f, 1.098952815e-02f, 8.952259086e-03f,
    7.292664610e-03f, 5.940730218e-03f, 4.839421250e-03f, 3.942275885e-03f, 3.211446106e-03f, 2.616099315e-03f,
    2.131119603e-03f, 1.736046746e-03f, 1.414213562e-03f, 1.152042765e-03f, 9.384738514e-04f, 7.644969737e-04f,
    6.227724371e-04f, 5.073211505e-04f, 4.132725589e-04f, 3.366589372e-04f, 2.742481884e-04f, 2.234072890e-04f,
    1.819914323e-04f, 1.482533553e-04f, 1.207697351e-04f, 9.838111146e-05f, 8.014294872e-05f, 6.528582890e-05f,
    5.318295734e-05f, 4.332375465e-05f, 3.529227615e-05f, 2.874969687e-05f, 2.341999971e-05f, 1.907833393e-05f,
    1.554154005e-05f, 1.266040636e-05f, 1.031338525e-05f, 8.401461855e-06f, 6.843975370e-06f, 5.575220257e-06f,
    4.541670478e-06f, 3.699723038e-06f, 3.013858077e-06f, 2.455140702e-06f,
};
#endif

template <int Heads, bool Prefill = false>
__global__ void scatterQkv(B *packed, B *k, B *v, const Row *rows, int cap, bool rotary,
                           const float *raw = nullptr, B *tail = nullptr) {
    int r = blockIdx.x, head = blockIdx.y * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (head >= (Prefill ? 34 : 18) * Heads)
        return;
    const Row row = rows[r];
#if FASTMUSE_SM != 70
    const auto offset = (size_t(row.slot) * cap + row.pos % cap) * (Heads * D) + (head % Heads) * D;
#endif
    using Pair = __nv_bfloat162;
    Pair *src = reinterpret_cast<Pair *>(packed + size_t(r) * (17 * 2 * D * Heads) + head * D) + lane;
    auto read = [&](int index) {
        if constexpr (Prefill) {
            int pos = r * (17 * 2 * D * Heads) + head * D + 2 * (lane + index);
            return __float22bfloat162_rn(*reinterpret_cast<const float2 *>(raw + pos));
        }
        return src[index];
    };
    if constexpr (Prefill) {
        if (head >= 18 * Heads) {
            src[0] = read(0);
            src[32] = read(32);
            return;
        }
    }
    // Store the operands exactly as consumed by the MMA. On SM75 a
    // cached operand used to be converted on every access, for every Q.
    auto operand = [](Pair pair) {
#ifdef FASTMUSE_SM75
        auto value = __float22half2_rn(__bfloat1622float2(pair));
        return *reinterpret_cast<Pair *>(&value);
#else
        return pair;
#endif
    };
#if FASTMUSE_SM == 70
    // Only a partial tile at the end needs a separate padded allocation.
    int token = row.pos % ((cap + 15) & ~15);
    size_t tile = (size_t(row.slot) * cap + (token & ~15)) * Heads * D + (head % Heads) * 16 * D;
    if (token >= (cap & ~15)) {
        k = tail + size_t(row.slot) * 2 * Heads * 16 * D;
        v = k + Heads * 16 * D;
        tile = (head % Heads) * 16 * D;
    }
#endif
    if (head >= 17 * Heads) {
#if FASTMUSE_SM == 70
        B *dst = v + tile + (token & 15) + lane * 32;
        Pair a = operand(read(0)), b = operand(read(32));
        dst[0] = a.x;
        dst[16] = a.y;
        dst[64 * 16] = b.x;
        dst[65 * 16] = b.y;
#else
        auto *dst = reinterpret_cast<Pair *>(v + offset) + lane;
        dst[0] = operand(read(0));
        dst[32] = operand(read(32));
#endif
        return;
    }
    float2 a = __bfloat1622float2(read(0)), b = __bfloat1622float2(read(32));
    float l = a.x * a.x + a.y * a.y, h = b.x * b.x + b.y * b.y;
    for (int d = 16; d; d >>= 1) {
        l += __shfl_down_sync(0xffffffff, l, d);
        h += __shfl_down_sync(0xffffffff, h, d);
    }
    float scale = rsqrtf(__shfl_sync(0xffffffff, l + h, 0) / 128.f + 1.e-5f);
    float w = head < 16 * Heads ? 3.87f : 1.f;
    Pair left = __floats2bfloat162_rn(a.x * scale * w, a.y * scale * w);
    Pair right = __floats2bfloat162_rn(b.x * scale * w, b.y * scale * w);
    if (rotary) {
        auto rotate = [&](B &lo, B &hi, int d) {
#if FASTMUSE_SM == 70
            float angle = float(row.pos) * kRopeInvFreq70[d];
            float s, c;
            __sincosf(angle, &s, &c);
#else
            float angle = float(row.pos) / powf(500000.f, float(d) / 64);
            float c = cosf(angle), s = sinf(angle);
#endif
            float x = float(lo), y = float(hi);
            lo = B(x * c - y * s);
            hi = B(__fmaf_rn(x, s, __fmul_rn(y, c)));
        };
        rotate(left.x, right.x, 2 * lane);
        rotate(left.y, right.y, 2 * lane + 1);
    }
#if FASTMUSE_SM == 70
    if (head >= 16 * Heads) {
        auto *dst = reinterpret_cast<Pair *>(k + tile + (lane / 8) * 256 + (token & 15) * 16) + (lane & 7);
        dst[0] = operand(left);
        dst[64 * 8] = operand(right);
        return;
    }
    Pair *dst = src;
#else
    Pair *dst = head < 16 * Heads ? src : reinterpret_cast<Pair *>(k + offset) + lane;
#endif
    dst[0] = operand(left);
    dst[32] = operand(right);
}
template <int Heads>
static void runAttention(Device &d, Layer &l, int m, bool local, B *output, B *mirror = nullptr,
                         const float *raw = nullptr) {
    auto &a = d.t;
    auto *k = l.cache, *v = k + size_t(d.batch) * l.cap * (Heads * D);
    B *tail = nullptr;
#if FASTMUSE_SM == 70
    if (l.cap & 15)
        tail = voltaTail(d, l, Heads);
#endif
    if (raw)
        scatterQkv<Heads, true><<<dim3(m, (34 * Heads + 3) / 4), 128, 0, d.stream>>>(a.packed, k, v, a.row,
                                                                                     l.cap, local, raw, tail);
    else
        scatterQkv<Heads><<<dim3(m, (18 * Heads + 3) / 4), 128, 0, d.stream>>>(a.packed, k, v, a.row, l.cap,
                                                                               local, nullptr, tail);
#if FASTMUSE_SM == 70
    runVoltaGroup<Heads>(d, k, v, tail, l.cap, m, local, output, mirror);
#else
    const int splits = m <= 4 ? 8 : m <= 16 ? 4 : m <= 32 ? 2 : 1;
    const size_t heads = size_t(m) * (Heads * 16) * splits;
    auto *ml = reinterpret_cast<float2 *>(a.partial + heads * 128);
    auto *done = reinterpret_cast<int *>(ml + heads);
#ifdef FASTMUSE_SM75
    if constexpr (Heads == 1) {
        if (m > TuringSmallRows) {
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
#else
    if (splits > 1)
        GPU(cudaMemsetAsync(done, 0, Heads * m * sizeof(int), d.stream));
    if (m >= 8 && !d.peer && d.gg.target == GGLayout::None)
        groupedAttention<true><<<dim3(Heads * m, splits), 128, 0, d.stream>>>(
            a.packed, k, v, a.row, l.cap, nullptr, a.quant, a.scales, a.partial, ml, done, m, Heads,
            Heads * (Packed / 2), Heads * (Q / 2 + KV), local ? Window - 1 : -1, 1.f / sqrtf(128.f), splits);
    else
#endif
    groupedAttention<false, Heads == 1><<<dim3(Heads * m, splits), 128, 0, d.stream>>>(
        a.packed, k, v, a.row, l.cap, output, nullptr, nullptr, a.partial, ml, done, m, Heads,
        Heads * (Packed / 2), Heads * (Q / 2 + KV), local ? Window - 1 : -1, 1.f / sqrtf(128.f), splits,
        mirror);
#ifdef FASTMUSE_SM75
    if (splits == 1)
        return;
    const int Threads = (m <= 2) ? 32 : 128;
    int blocks = Heads * m * 16 * 32 / Threads;
    if (splits == 8)
        mergeAttention<8, Heads><<<blocks, Threads, 0, d.stream>>>(a.packed, output, mirror, a.partial, ml, m);
    else if (splits == 4)
        mergeAttention<4, Heads><<<blocks, Threads, 0, d.stream>>>(a.packed, output, mirror, a.partial, ml, m);
    else
        mergeAttention<2, Heads><<<blocks, Threads, 0, d.stream>>>(a.packed, output, mirror, a.partial, ml, m);
#endif
#endif
}
void attend(Device &d, Layer &l, int m, bool local) {
    runAttention<2>(d, l, m, local, d.t.attention);
}
#ifdef FASTMUSE_SM75
void initAttentionTuring() {
#if FASTMUSE_SM == 70
    initVoltaAttention<1>();
    initVoltaAttention<2>();
#else
    GPU(cudaFuncSetAttribute((const void *)groupedAttentionPrefill2<true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    GPU(cudaFuncSetAttribute((const void *)groupedAttentionPrefill2<false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    GPU(cudaFuncSetAttribute((const void *)groupedAttention<false, true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100));
#endif
}
void attendShard(Device &d, Layer &l, int m, bool local, B *output, B *mirror, const float *raw) {
    runAttention<1>(d, l, m, local, output, mirror, raw);
}
#endif
} // namespace fastmuse
