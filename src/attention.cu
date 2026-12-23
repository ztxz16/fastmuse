#include "device.cuh"

namespace fastmuse {
#include "attention.cuh"

__global__ void scatterQkv(B *packed, B *k, B *v, const Row *rows, int cap, bool rotary) {
    int r = blockIdx.x, head = blockIdx.y * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    const Row row = rows[r];
    const auto offset = (size_t(row.slot) * cap + row.pos % cap) * KV + (head & 1) * D;
    using Pair = __nv_bfloat162;
    Pair *src = reinterpret_cast<Pair *>(packed + size_t(r) * Packed + head * D) + lane;
    if (head >= 34) {
        auto *dst = reinterpret_cast<Pair *>(v + offset) + lane;
        dst[0] = src[0];
        dst[32] = src[32];
        return;
    }
    float2 a = __bfloat1622float2(src[0]), b = __bfloat1622float2(src[32]);
    float l = a.x * a.x + a.y * a.y, h = b.x * b.x + b.y * b.y;
    for (int d = 16; d; d >>= 1) {
        l += __shfl_down_sync(0xffffffff, l, d);
        h += __shfl_down_sync(0xffffffff, h, d);
    }
    float scale = rsqrtf(__shfl_sync(0xffffffff, l + h, 0) / 128.f + 1.e-5f);
    float w = head < 32 ? 3.87f : 1.f;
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
    Pair *dst = head < 32 ? src : reinterpret_cast<Pair *>(k + offset) + lane;
    dst[0] = left;
    dst[32] = right;
}
void attend(Device &d, Layer &l, int m, bool local) {
    auto &a = d.t;
    auto *k = l.cache, *v = k + size_t(d.batch) * l.cap * KV;
    scatterQkv<<<dim3(m, 9), 128, 0, d.stream>>>(a.packed, k, v, a.row, l.cap, local);
    const int splits = m <= 4 ? 8 : m <= 16 ? 4 : m <= 32 ? 2 : 1;
    const size_t heads = size_t(m) * 32 * splits;
    auto *ml = reinterpret_cast<float2 *>(a.partial + heads * 128);
    auto *done = reinterpret_cast<int *>(ml + heads);
    if (splits > 1)
        GPU(cudaMemsetAsync(done, 0, 2 * m * sizeof(int), d.stream));
    if (m >= 8 && !d.peer)
        groupedAttention<true><<<dim3(2 * m, splits), 128, 0, d.stream>>>(
            a.packed, k, v, a.row, l.cap, nullptr, a.quant, a.scales, a.partial, ml, done, m, 2, Packed,
            Q + 2 * KV, local ? Window - 1 : -1, 1.f / sqrtf(128.f), splits);
    else
        groupedAttention<false><<<dim3(2 * m, splits), 128, 0, d.stream>>>(
            a.packed, k, v, a.row, l.cap, a.attention, nullptr, nullptr, a.partial, ml, done, m, 2, Packed,
            Q + 2 * KV, local ? Window - 1 : -1, 1.f / sqrtf(128.f), splits);
}
} // namespace fastmuse
