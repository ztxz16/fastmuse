#include "device.cuh"
#include "tree.h"
#include "sampling.h"
#include "ggdecode.cuh"
#include "q8.cuh"
#include <type_traits>
#if FASTMUSE_SM == 70
#include <mma.h>
#endif
#include <cub/block/block_radix_sort.cuh>
namespace fastmuse {
namespace {
constexpr int Tile = 2048, Tiles = (Vocab + Tile - 1) / Tile, Top = DraftTop;
__device__ float sumWarp(float x) {
    for (int i = 16; i; i >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, i);
    return x;
}
#if FASTMUSE_SM == 70
// Exact IEEE-754 float32 values of 500000.0 ** (-d / 64.0) for d = 0..63.
__constant__ float kDraftRopeInvFreq70[64] = {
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

template <bool SkipAnchor = false, bool PackHalf = false>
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
        if constexpr (PackHalf) {
            size_t dstIdx = (size_t(i >> 5) * gridDim.x + row) * 32 + (i & 31);
            __half hv = __float2half_rn(float(outVal));
            reinterpret_cast<__half *>(y)[dstIdx] = hv;
            if (mirror)
                reinterpret_cast<__half *>(mirror)[dstIdx] = hv;
        } else {
            y[row * H + i] = outVal;
            if (mirror)
                mirror[row * H + i] = outVal;
        }
    }
}
// The same K/V rows of the original QKV weight serve both accepted target
// features and mask tokens. A rejected suffix is unreachable past the anchor.
#if FASTMUSE_SM == 70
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
        out = kv + (size_t(row.slot) * cap + tree::location(row, pos) % cap) * KVStride + h * D;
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
        float angle = float(pos) * kDraftRopeInvFreq70[j];
        float sn, c;
        __sincosf(angle, &sn, &c);
        out[j] = B(a * c - b * sn);
        out[j + 64] = B(a * sn + b * c);
    }
}
__device__ __forceinline__ unsigned draftBf2Half2(unsigned u) {
    __half2 h = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u)));
    return *reinterpret_cast<const unsigned *>(&h);
}
template <bool SkipAnchor = false, bool HalfOut = false>
__global__ __launch_bounds__(832, 2) void normalize832(const B *__restrict__ x, const B *__restrict__ weight,
                                                       B *y, int width = 0, B *mirror = nullptr,
                                                       B *left = nullptr, B *right = nullptr,
                                                       B *halfLocal = nullptr) {
    constexpr int Vecs = H / 8; // 832
    const int tid = threadIdx.x, row = blockIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    int srcRow = row;
    if constexpr (SkipAnchor)
        srcRow += row / (width - 1) + 1;
    __shared__ float sums[26];
    uint4 xv = __ldg(reinterpret_cast<const uint4 *>(x + size_t(srcRow) * H) + tid);
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&xv.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&xv.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&xv.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&xv.w));
    float sum = (f0.x * f0.x + f0.y * f0.y) + (f1.x * f1.x + f1.y * f1.y) + (f2.x * f2.x + f2.y * f2.y) +
                (f3.x * f3.x + f3.y * f3.y);
    sum = sumWarp(sum);
    if (lane == 0)
        sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float s = lane < 26 ? sums[lane] : 0.f;
        s = sumWarp(s);
        if (lane == 0)
            sums[0] = rsqrtf(s / float(H) + 1e-5f);
    }
    __syncthreads();
    float inv = sums[0];
    uint4 wv = __ldg(reinterpret_cast<const uint4 *>(weight) + tid);
    auto pack2 = [&](float2 f, unsigned wb) -> unsigned {
        float2 w = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wb));
        __nv_bfloat162 b = __floats2bfloat162_rn(f.x * inv * w.x, f.y * inv * w.y);
        if constexpr (HalfOut) {
            __half2 h = __float22half2_rn(__bfloat1622float2(b));
            return *reinterpret_cast<const unsigned *>(&h);
        }
        return *reinterpret_cast<const unsigned *>(&b);
    };
    uint4 outV = make_uint4(pack2(f0, wv.x), pack2(f1, wv.y), pack2(f2, wv.z), pack2(f3, wv.w));
    size_t dstIdx = size_t(row) * Vecs + tid;
    reinterpret_cast<uint4 *>(y)[dstIdx] = outV;
    uint4 peerV = outV;
    if constexpr (!HalfOut) {
        if (halfLocal) {
            peerV = make_uint4(draftBf2Half2(outV.x), draftBf2Half2(outV.y), draftBf2Half2(outV.z),
                               draftBf2Half2(outV.w));
            reinterpret_cast<uint4 *>(halfLocal)[dstIdx] = peerV;
        }
    }
    if (mirror)
        reinterpret_cast<uint4 *>(mirror)[dstIdx] = peerV;
    if (left) {
        reinterpret_cast<uint4 *>(left)[dstIdx] = peerV;
        reinterpret_cast<uint4 *>(right)[dstIdx] = peerV;
    }
}
template <bool HalfOut = false>
__global__ void convolveVec(const B *__restrict__ src, const B *__restrict__ delta, const B *__restrict__ base,
                            B *out, int width, int side, B *mirror = nullptr, B *left = nullptr,
                            B *right = nullptr) {
    const int r = blockIdx.y;
    const int vec = blockIdx.x * 64 + threadIdx.x; // 0 .. 831
    const int h = vec << 3;
    const size_t i = size_t(r) * H + h;
    __nv_bfloat162 v[4] = {__float2bfloat162_rn(0.f), __float2bfloat162_rn(0.f), __float2bfloat162_rn(0.f),
                           __float2bfloat162_rn(0.f)};
#pragma unroll
    for (int tap = 0; tap < 2; ++tap) {
        if (tap > r % width)
            break;
        int b = side * 2 + tap;
        B dVal = __ldg(delta + (r * 4 + b) * (H / 16) + (vec >> 1));
        __nv_bfloat162 d2 = __bfloat162bfloat162(dVal);
        uint4 bv = __ldg(reinterpret_cast<const uint4 *>(base + size_t(b) * H + h));
        uint4 sv = __ldg(reinterpret_cast<const uint4 *>(src + i - size_t(tap) * H));
        unsigned bArr[4] = {bv.x, bv.y, bv.z, bv.w};
        unsigned sArr[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            __nv_bfloat162 coef = __hadd2(*reinterpret_cast<const __nv_bfloat162 *>(&bArr[k]), d2);
            v[k] = __hadd2(v[k], __hmul2(coef, *reinterpret_cast<const __nv_bfloat162 *>(&sArr[k])));
        }
    }
    if (side) {
        uint4 ov = *reinterpret_cast<const uint4 *>(out + i);
        unsigned oArr[4] = {ov.x, ov.y, ov.z, ov.w};
#pragma unroll
        for (int k = 0; k < 4; ++k)
            v[k] = __hadd2(*reinterpret_cast<const __nv_bfloat162 *>(&oArr[k]), v[k]);
    }
    uint4 res = *reinterpret_cast<const uint4 *>(v);
    if constexpr (HalfOut)
        res =
            make_uint4(draftBf2Half2(res.x), draftBf2Half2(res.y), draftBf2Half2(res.z), draftBf2Half2(res.w));
    *reinterpret_cast<uint4 *>(out + i) = res;
    if (mirror)
        *reinterpret_cast<uint4 *>(mirror + i) = res;
    if (left) {
        *reinterpret_cast<uint4 *>(left + i) = res;
        *reinterpret_cast<uint4 *>(right + i) = res;
    }
}
__global__ void residualVec(B *hidden, const B *__restrict__ projection, int vecs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vecs) {
        uint4 h = reinterpret_cast<const uint4 *>(hidden)[i];
        uint4 p = reinterpret_cast<const uint4 *>(projection)[i];
        auto add2 = [](unsigned a, unsigned b) -> unsigned {
            __nv_bfloat162 r = __hadd2(*reinterpret_cast<const __nv_bfloat162 *>(&a),
                                       *reinterpret_cast<const __nv_bfloat162 *>(&b));
            return *reinterpret_cast<const unsigned *>(&r);
        };
        reinterpret_cast<uint4 *>(hidden)[i] =
            make_uint4(add2(h.x, p.x), add2(h.y, p.y), add2(h.z, p.z), add2(h.w, p.w));
    }
}
#else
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
        out = kv + (size_t(row.slot) * cap + tree::location(row, pos) % cap) * KVStride + h * D;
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
#ifdef FASTMUSE_SM75
        float f = bf16ToFloatFast(__bfloat16_as_ushort(src[lane + i * 32]));
#else
        float f = float(src[lane + i * 32]);
#endif
        sum += f * f;
    }
    float s = rsqrtf(sumWarp(sum) / 128 + 1.e-5f);
#pragma unroll
    for (int i = 0; i < 2; i++) {
        int j = lane + i * 32;
#ifdef FASTMUSE_SM75
        float a = roundBf16Fast(bf16ToFloatFast(__bfloat16_as_ushort(src[j])) * s *
                                bf16ToFloatFast(__bfloat16_as_ushort(__ldg(w + j))));
        float b = roundBf16Fast(bf16ToFloatFast(__bfloat16_as_ushort(src[j + 64])) * s *
                                bf16ToFloatFast(__bfloat16_as_ushort(__ldg(w + j + 64))));
        float angle = pos / powf(500000.f, float(j) / 64);
        float c = cosf(angle), sn = sinf(angle);
        out[j] = __ushort_as_bfloat16(floatToBf16BitsFast(a * c - b * sn));
        out[j + 64] = __ushort_as_bfloat16(floatToBf16BitsFast(a * sn + b * c));
#else
        float a = float(B(float(src[j]) * s * float(w[j])));
        float b = float(B(float(src[j + 64]) * s * float(w[j + 64])));
        float angle = pos / powf(500000.f, float(j) / 64);
        float c = cosf(angle), sn = sinf(angle);
        out[j] = B(a * c - b * sn);
        out[j + 64] = B(a * sn + b * c);
#endif
    }
}
#ifdef FASTMUSE_SM75
constexpr int ConvThreads = 64, ConvColumns = 8 * ConvThreads;
#else
constexpr int ConvThreads = 256, ConvColumns = ConvThreads;
#endif
static_assert(H % ConvColumns == 0);
__global__ void convolve(B *src, B *delta, B *base, B *out, int width, int side, B *mirror = nullptr) {
#ifdef FASTMUSE_SM75
    const int r = blockIdx.y, tid = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t vecIdx = size_t(r) * (H / 8) + tid;
    float acc[8] = {};
    const int pos = r % width;
#pragma unroll
    for (int tap = 0; tap < 2; ++tap) {
        if (tap > pos)
            break;
        int b = side * 2 + tap;
        float dVal = bf16ToFloatFast(__bfloat16_as_ushort(__ldg(delta + (r * 4 + b) * (H / 16) + (tid >> 1))));
        uint4 bVec = __ldg(reinterpret_cast<const uint4 *>(base + size_t(b) * H) + tid);
        uint4 sVec = __ldg(reinterpret_cast<const uint4 *>(src + size_t(r - tap) * H) + tid);
        const uint16_t *bp = reinterpret_cast<const uint16_t *>(&bVec);
        const uint16_t *sp = reinterpret_cast<const uint16_t *>(&sVec);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float coef = roundBf16Fast(bf16ToFloatFast(bp[k]) + dVal);
            float prod = roundBf16Fast(coef * bf16ToFloatFast(sp[k]));
            acc[k] = roundBf16Fast(acc[k] + prod);
        }
    }
    if (side) {
        uint4 oVec = reinterpret_cast<const uint4 *>(out)[vecIdx];
        const uint16_t *op = reinterpret_cast<const uint16_t *>(&oVec);
#pragma unroll
        for (int k = 0; k < 8; ++k)
            acc[k] = roundBf16Fast(bf16ToFloatFast(op[k]) + acc[k]);
    }
    uint4 vOut;
    auto *bp = reinterpret_cast<uint16_t *>(&vOut);
#pragma unroll
    for (int k = 0; k < 8; ++k)
        bp[k] = uint16_t(__float_as_uint(acc[k]) >> 16);
    reinterpret_cast<uint4 *>(out)[vecIdx] = vOut;
    if (mirror)
        stGlobalCs4(reinterpret_cast<uint4 *>(mirror) + vecIdx, vOut);
#else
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
#endif
}
__global__ void residual(B *hidden, const B *projection, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        hidden[i] = __hadd(hidden[i], projection[i]);
}
#endif
#ifdef FASTMUSE_SM75
__global__ void embedQ8(const B *__restrict__ tokens, B *__restrict__ hidden, const Row *anchors, int width) {
    const int r = blockIdx.x;
    const int id = r % width ? Mask : anchors[r / width].id;
    const auto *rowBase = reinterpret_cast<const uint16_t *>(tokens) + size_t(id) * (H / 32) * 17;
    uint4 *dst = reinterpret_cast<uint4 *>(hidden + size_t(r) * H);
    for (int idx = threadIdx.x; idx < H / 8; idx += blockDim.x) {
        const int grp = idx >> 2, sub = idx & 3;
        const uint16_t *block = rowBase + grp * 17;
        const float scale = __half2float(__ushort_as_half(__ldg(block)));
        uint16_t q16[4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
            q16[k] = __ldg(block + 1 + sub * 4 + k);
        const int8_t *q8 = reinterpret_cast<const int8_t *>(q16);
        uint4 out;
        auto *ov = reinterpret_cast<B *>(&out);
#pragma unroll
        for (int k = 0; k < 8; ++k)
            ov[k] = B(scale * float(q8[k]));
        dst[idx] = out;
    }
}
#endif
__global__ void embed(const B *__restrict__ tokens, B *__restrict__ hidden, const Row *__restrict__ anchors,
                      int width, const B *other) {
    int r = blockIdx.x;
    int id = r % width ? Mask : anchors[r / width].id;
    const uint4 *src = reinterpret_cast<const uint4 *>(embeddingRow(tokens, other, id));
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
                             int width, B *out, float *partial, B *mirror = nullptr
#if FASTMUSE_SM == 70
                             ,
                             B *first = nullptr, B *second = nullptr, bool halfOut = false
#endif
) {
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
#if FASTMUSE_SM == 70
            float score = dot * (1.4426950408889634f * 0.08838834764831845f);
            float newMax = fmaxf(mx[i], score), a = exp2f(mx[i] - newMax), p = exp2f(score - newMax);
#else
            float score = dot * 0.0883883476483f;
            float newMax = fmaxf(mx[i], score), a = __expf(mx[i] - newMax), p = __expf(score - newMax);
#endif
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
#if FASTMUSE_SM == 70
                float a = stats[w][1] > 0 ? exp2f(stats[w][0] - peak) : 0.f;
#else
                float a = stats[w][1] > 0 ? __expf(stats[w][0] - peak) : 0.f;
#endif
                sum += val[w][tid] * a;
                mass += stats[w][1] * a;
            }
            if constexpr (Splits == 1) {
                B res = B(sum / mass);
#if FASTMUSE_SM == 70
                if (halfOut) {
                    __half hv = __float2half(float(res));
                    res = *reinterpret_cast<B *>(&hv);
                }
#endif
                out[r * Q + (h + i) * D + tid] = res;
                if (mirror)
                    mirror[r * Q + (h + i) * D + tid] = res;
#if FASTMUSE_SM == 70
                if (first) {
                    first[r * Q + (h + i) * D + tid] = res;
                    second[r * Q + (h + i) * D + tid] = res;
                }
#endif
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
#if FASTMUSE_SM == 70
#include "draft70.cuh"

// Single-warp coalesced uint2 merge for SM70 draft attention (256B coalesced P2P writes).
template <int Splits, bool Half = false>
__global__ void draftMergeVec(const float *__restrict__ p, B *out, B *mirror = nullptr, B *first = nullptr,
                              B *second = nullptr, bool halfOut = false) {
    constexpr int QH = Half ? 16 : 32;
    const int lane = threadIdx.x;
    p += blockIdx.x * Splits * (D + 2);
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < Splits; ++i)
        mx = fmaxf(mx, p[i * (D + 2) + D]);
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, den = 0.f;
#pragma unroll
    for (int i = 0; i < Splits; ++i) {
        const auto *v = p + i * (D + 2);
        float a = exp2f(v[D] - mx);
        float2 lo = __ldg(reinterpret_cast<const float2 *>(v + lane * 4));
        float2 hi = __ldg(reinterpret_cast<const float2 *>(v + lane * 4 + 2));
        s0 = fmaf(a, lo.x, s0);
        s1 = fmaf(a, lo.y, s1);
        s2 = fmaf(a, hi.x, s2);
        s3 = fmaf(a, hi.y, s3);
        den += a * v[D + 1];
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
    int r = blockIdx.x / QH, h = blockIdx.x % QH;
    int idx = r * Q + h * D + lane * 4;
    *reinterpret_cast<uint2 *>(out + idx) = res;
    if (mirror)
        *reinterpret_cast<uint2 *>(mirror + idx) = res;
    if (first) {
        *reinterpret_cast<uint2 *>(first + idx) = res;
        *reinterpret_cast<uint2 *>(second + idx) = res;
    }
}
#endif
template <int Splits, bool Half = false>
__global__ void draftMerge(const float *p, B *out, B *mirror = nullptr
#if FASTMUSE_SM == 70
                           ,
                           B *first = nullptr, B *second = nullptr, bool halfOut = false
#endif
) {
    constexpr int QH = Half ? 16 : 32;
    int j = threadIdx.x;
    p += blockIdx.x * Splits * (D + 2);
    float mx = -INFINITY, s = 0, den = 0;
    for (int i = 0; i < Splits; ++i)
        mx = fmaxf(mx, p[i * (D + 2) + D]);
#pragma unroll
    for (int i = 0; i < Splits; ++i) {
        const auto *v = p + i * (D + 2);
        // Empty splits write only statistics; the value lanes can contain stale data.
        if (v[D + 1] == 0.f)
            continue;
        float a = __expf(v[D] - mx);
        s += a * v[j];
        den += a * v[D + 1];
    }
    int r = blockIdx.x / QH, h = blockIdx.x % QH;
    B res = B(s / den);
#if FASTMUSE_SM == 70
    if (halfOut) {
        __half hv = __float2half(float(res));
        res = *reinterpret_cast<B *>(&hv);
    }
#endif
    out[r * Q + h * D + j] = res;
    if (mirror)
        mirror[r * Q + h * D + j] = res;
#if FASTMUSE_SM == 70
    if (first) {
        first[r * Q + h * D + j] = res;
        second[r * Q + h * D + j] = res;
    }
#endif
}
#if FASTMUSE_SM == 70
template <bool Half>
static void runDraftAttentionVolta(Device &rank, const B *qkv, const B *cache, const Row *anchors, int cap,
                                   int width, int m, B *out, float *partial, B *mirror, B *first, B *second,
                                   bool halfOut) {
    constexpr int QH = Half ? 16 : 32;
    if (!rank.fqDraft && m == width && width >= 2 && width <= 16 && cap >= DraftWmmaMinCapacity) {
        if (width <= 8)
            runDraftWMMA<Half, 1>(rank, qkv, cache, anchors, cap, width, partial, out, mirror, first, second,
                                  halfOut);
        else
            runDraftWMMA<Half, 2>(rank, qkv, cache, anchors, cap, width, partial, out, mirror, first, second,
                                  halfOut);
        return;
    }
    if (m <= 16) {
        draftGrouped<4, Half, 16><<<dim3((QH / 4) * m, 4), 256, 0, rank.stream>>>(qkv, cache, anchors, cap,
                                                                                  width, out, partial, mirror);
        draftMergeVec<4, Half><<<QH * m, 32, 0, rank.stream>>>(partial, out, mirror, first, second, halfOut);
    } else {
        draftGrouped<1, Half, 16><<<(QH / 4) * m, 256, 0, rank.stream>>>(qkv, cache, anchors, cap, width, out,
                                                                         nullptr, mirror, first, second, false);
    }
}
#endif
#if FASTMUSE_SM == 75

// Software-pipelined HMMA Shared-KV Draft Attention for SM75 TP2 (width <= 8):
// Each CTA owns 1 KV head x up to 8 tokens (2 warps x 4 tokens x 4 Q heads = 16 MMA rows/warp),
// sharing one 16-token K/V tile across the active rows.
template <int Splits>
__global__ __launch_bounds__(64, 3) void draftGroupedMma(const B *__restrict__ qkv, const B *__restrict__ cache,
                                                         const Row *rows, int cap, int width, float *partial) {
    constexpr int QH = 16, KVHalf = DraftKV / 2, QKVStride = DraftQKV / 2, BN = 16;
    const int kvH = blockIdx.x & 3;
    const int slot = blockIdx.x >> 2;
    const int split = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const Row anchor = rows[slot];
    const int tokBase = slot * width + warp * 4;
    const int kvStart = max(0, anchor.pos - Window + 1);
    const int kvEnd = anchor.pos + width;
    const int totalTiles = (kvEnd - kvStart + BN - 1) / BN;
    const int tileStart = (totalTiles * split) / Splits;
    const int tileEnd = (totalTiles * (split + 1)) / Splits;

    const int hBase = kvH * 4;
    if (tileStart >= tileEnd) {
        if (lane < 16) {
            int rLocal = lane >> 2, hLocal = lane & 3;
            if (warp * 4 + rLocal < width) {
                int r = tokBase + rLocal;
                auto *dst = partial + ((r * QH + hBase + hLocal) * Splits + split) * (D + 2);
                dst[D] = -INFINITY;
                dst[D + 1] = 0.f;
            }
        }
        return;
    }

    int r0Local = warp * 4 + (g >> 2), h0Local = g & 3;
    int r1Local = warp * 4 + ((g + 8) >> 2), h1Local = (g + 8) & 3;
    int r0 = slot * width + min(r0Local, width - 1);
    int r1 = slot * width + min(r1Local, width - 1);
    const B *qPtr0 = qkv + size_t(r0) * QKVStride + size_t(hBase + h0Local) * D;
    const B *qPtr1 = qkv + size_t(r1) * QKVStride + size_t(hBase + h1Local) * D;
    uint32_t qReg[16][2];
#pragma unroll
    for (int d = 0; d < 16; ++d) {
        qReg[d][0] = halves(__ldg(reinterpret_cast<const unsigned *>(qPtr0 + d * 8 + t * 2)));
        qReg[d][1] = halves(__ldg(reinterpret_cast<const unsigned *>(qPtr1 + d * 8 + t * 2)));
    }

    __shared__ union {
        struct {
            uint4 k[BN][16];
            uint4 v[BN][16];
        } kv;
        float o[2][2048];
    } smem;
    auto swiz = [](int r, int c) { return c ^ (r & 7); };

    const B *past = cache + (size_t(anchor.slot) * cap) * (2 * KVHalf) + kvH * D;
    const B *block = qkv + size_t(slot) * width * QKVStride + QH * D + kvH * D;

    uint4 buf[4];
    auto fetchTile = [&](int baseTok, bool isV) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = i * 64 + tid;
            int rr = idx >> 4, cc = idx & 15;
            int tok = min(baseTok + rr, kvEnd - 1);
            const B *ptr = (tok < anchor.pos) ? (past + size_t(tok % cap) * (2 * KVHalf))
                                              : (block + size_t(tok - anchor.pos) * QKVStride);
            if (isV)
                ptr += KVHalf;
            buf[i] = __ldg(reinterpret_cast<const uint4 *>(ptr + cc * 8));
        }
    };
    auto storeTile = [&](uint4 dst[BN][16]) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = i * 64 + tid;
            int rr = idx >> 4, cc = idx & 15;
            dst[rr][swiz(rr, cc)] = bf16x8ToHalf(buf[i]);
        }
    };

    const float scaleLog2 = 0.0883883476483f * 1.4426950408889634f;
    const int myStart0 = max(0, anchor.pos + min(r0Local, width - 1) - Window + 1);
    const int myStart1 = max(0, anchor.pos + min(r1Local, width - 1) - Window + 1);
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    float oAcc[16][4] = {};

    fetchTile(kvStart + tileStart * BN, false);
    storeTile(smem.kv.k);
    __syncthreads();

#pragma unroll 1
    for (int tile = tileStart; tile < tileEnd; ++tile) {
        const int baseTok = kvStart + tile * BN;
        fetchTile(baseTok, true);

        float s[2][4] = {};
        const int kRow = lane & 15;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            uint32_t qa0 = qReg[d][0], qa1 = qReg[d][1];
            uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.k[kRow][swiz(kRow, d)]));
            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                         : "=r"(b0), "=r"(b1)
                         : "r"(addr));
            attentionMma(s[0], qa0, qa1, b0);
            attentionMma(s[1], qa0, qa1, b1);
        }

        storeTile(smem.kv.v);
        const bool hasNext = (tile + 1 < tileEnd);
        __syncthreads();
        if (hasNext)
            fetchTile(baseTok + BN, false);

        if (baseTok < myStart1 || baseTok + BN > kvEnd) {
#pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                int t0 = baseTok + nb * 8 + 2 * t, t1 = t0 + 1;
                if (t0 < myStart0 || t0 >= kvEnd)
                    s[nb][0] = -INFINITY;
                if (t1 < myStart0 || t1 >= kvEnd)
                    s[nb][1] = -INFINITY;
                if (t0 < myStart1 || t0 >= kvEnd)
                    s[nb][2] = -INFINITY;
                if (t1 < myStart1 || t1 >= kvEnd)
                    s[nb][3] = -INFINITY;
            }
        }
        float rMax0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
        float rMax1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
        rMax0 = fmaxf(rMax0, __shfl_xor_sync(0xffffffffu, rMax0, 1));
        rMax0 = fmaxf(rMax0, __shfl_xor_sync(0xffffffffu, rMax0, 2));
        rMax1 = fmaxf(rMax1, __shfl_xor_sync(0xffffffffu, rMax1, 1));
        rMax1 = fmaxf(rMax1, __shfl_xor_sync(0xffffffffu, rMax1, 2));
        float newM0 = fmaxf(m0, rMax0 * scaleLog2);
        float newM1 = fmaxf(m1, rMax1 * scaleLog2);
        float alpha0 = (isinf(m0) || isinf(newM0)) ? 0.f : fastExp2(m0 - newM0);
        float alpha1 = (isinf(m1) || isinf(newM1)) ? 0.f : fastExp2(m1 - newM1);
        float pA0 = isinf(s[0][0]) ? 0.f : fastExp2(fmaf(s[0][0], scaleLog2, -newM0));
        float pA1 = isinf(s[0][1]) ? 0.f : fastExp2(fmaf(s[0][1], scaleLog2, -newM0));
        float pB0 = isinf(s[1][0]) ? 0.f : fastExp2(fmaf(s[1][0], scaleLog2, -newM0));
        float pB1 = isinf(s[1][1]) ? 0.f : fastExp2(fmaf(s[1][1], scaleLog2, -newM0));
        float pA2 = isinf(s[0][2]) ? 0.f : fastExp2(fmaf(s[0][2], scaleLog2, -newM1));
        float pA3 = isinf(s[0][3]) ? 0.f : fastExp2(fmaf(s[0][3], scaleLog2, -newM1));
        float pB2 = isinf(s[1][2]) ? 0.f : fastExp2(fmaf(s[1][2], scaleLog2, -newM1));
        float pB3 = isinf(s[1][3]) ? 0.f : fastExp2(fmaf(s[1][3], scaleLog2, -newM1));
        float rowL0 = (pA0 + pA1) + (pB0 + pB1), rowL1 = (pA2 + pA3) + (pB2 + pB3);
        rowL0 += __shfl_xor_sync(0xffffffffu, rowL0, 1);
        rowL0 += __shfl_xor_sync(0xffffffffu, rowL0, 2);
        rowL1 += __shfl_xor_sync(0xffffffffu, rowL1, 1);
        rowL1 += __shfl_xor_sync(0xffffffffu, rowL1, 2);
        l0 = __fmul_rn(l0, alpha0) + rowL0;
        l1 = __fmul_rn(l1, alpha1) + rowL1;
        m0 = newM0;
        m1 = newM1;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            oAcc[d][0] *= alpha0;
            oAcc[d][1] *= alpha0;
            oAcc[d][2] *= alpha1;
            oAcc[d][3] *= alpha1;
        }
        uint32_t pFrag[4] = {packHalf2(pA0, pA1), packHalf2(pA2, pA3), packHalf2(pB0, pB1),
                             packHalf2(pB2, pB3)};
        const int vr = lane & 15, dOff = lane >> 4;
#pragma unroll
        for (int d = 0; d < 16; d += 2) {
            uint32_t addr =
                static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.v[vr][swiz(vr, d + dOff)]));
            uint32_t vb0, vb1, vb2, vb3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3)
                         : "r"(addr));
            attentionPV(oAcc[d], oAcc[d + 1], pFrag, vb0, vb1, vb2, vb3);
        }
        if (hasNext) {
            __syncthreads();
            storeTile(smem.kv.k);
            __syncthreads();
        }
    }
    __shared__ float sM[2][16], sL[2][16];
    if (t == 0) {
        sM[warp][g] = m0 * 0.6931471805599453f;
        sM[warp][g + 8] = m1 * 0.6931471805599453f;
        sL[warp][g] = l0;
        sL[warp][g + 8] = l1;
    }
    // Both warps must finish reading V before reusing the union for output.
    __syncthreads();
    float *dstO = smem.o[warp];
#pragma unroll
    for (int d = 0; d < 16; ++d) {
        int col = d * 8 + 2 * t;
        dstO[g * 128 + col] = oAcc[d][0];
        dstO[g * 128 + col + 1] = oAcc[d][1];
        dstO[(g + 8) * 128 + col] = oAcc[d][2];
        dstO[(g + 8) * 128 + col + 1] = oAcc[d][3];
    }
    __syncthreads();
    for (int i = 0; i < 16; ++i) {
        int rLocal = warp * 4 + (i >> 2), hLocal = i & 3;
        if (rLocal < width) {
            int r = slot * width + rLocal;
            auto *dst = partial + ((r * QH + hBase + hLocal) * Splits + split) * (D + 2);
            float4 v = *reinterpret_cast<const float4 *>(smem.o[warp] + i * 128 + lane * 4);
            *reinterpret_cast<float2 *>(dst + lane * 4) = make_float2(v.x, v.y);
            *reinterpret_cast<float2 *>(dst + lane * 4 + 2) = make_float2(v.z, v.w);
            if (lane == 0) {
                dst[D] = sM[warp][i];
                dst[D + 1] = sL[warp][i];
            }
        }
    }
}
static void draftAttention(Device &rank, const B *qkvBuf, const B *cacheBuf, const Row *anchors, int cap,
                           int width, int m, B *outLocal, B *outMirror) {
    int batch = m / width;
    if (!rank.w8a8 && width <= 8) {
        const int slots = partialSlotsTuring(rank);
        auto runMma = [&](auto count) {
            constexpr int splits = decltype(count)::value;
            draftGroupedMma<splits><<<dim3(batch * 4, splits), 64, 0, rank.stream>>>(
                qkvBuf, cacheBuf, anchors, cap, width, rank.t.partial);
            draftMerge<splits, true><<<16 * m, 128, 0, rank.stream>>>(rank.t.partial, outLocal, outMirror);
        };
        if (batch == 1 && m * 32 <= slots)
            return runMma(std::integral_constant<int, 32>{});
        if (batch <= 2 && m * 16 <= slots)
            return runMma(std::integral_constant<int, 16>{});
        if (m * 8 <= slots)
            return runMma(std::integral_constant<int, 8>{});
    }
    if (m <= 16) {
        draftGrouped<4, true, 16><<<dim3(4 * m, 4), 256, 0, rank.stream>>>(
            qkvBuf, cacheBuf, anchors, cap, width, outLocal, rank.t.partial, outMirror);
        draftMerge<4, true><<<16 * m, 128, 0, rank.stream>>>(rank.t.partial, outLocal, outMirror);
    } else {
        draftGrouped<1, true, 16><<<4 * m, 256, 0, rank.stream>>>(qkvBuf, cacheBuf, anchors, cap, width,
                                                                  outLocal, nullptr, outMirror);
    }
}
#endif
#else
#include "draft_swa.cuh"
#endif
#if FASTMUSE_SM >= 75
#include "draft_pair.cuh"
// SM75 keeps the legacy FP8, INT4, NVFP4 and all-Q8 draft buffers.
// Native GGUF uses the same paired projections as Ampere and newer.
bool pairedDraft(const Device &d) {
    return d.sent && (FASTMUSE_SM >= 80 || d.gg.target == GGLayout::Native);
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
// Target scores already include their transform. Only rescale assistant logits here.
template <int Count, int K, bool DraftScores>
__global__ void mergeTop(const Result *tmp, Result *out, DraftLogits logits = {}) {
#ifdef FASTMUSE_SM75
    constexpr int Items = (Count * K + 255) / 256;
    static_assert(Items >= 1 && Items <= 8);
#else
    constexpr int Items = 8;
    static_assert(Count * K <= Items * 256);
#endif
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
        out[row * K + threadIdx.x] = {ids[0], DraftScores ? logits(vals[0]) : vals[0]};
}
template <bool Branch = false>
__global__ void selectDraft(const B *pred, const B *succ, const B *features, Result *top16,
                            const Row *anchors, Row *proposals, int width, gguf::Type codeType,
                            const Sampling *sampling) {
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int start = blockIdx.x * width;
    Row anchor = anchors[blockIdx.x];
    const Sampling sampler = sampling[blockIdx.x];
    const bool random = sampler.temperature > 0.f;
    uint64_t state = sampler.state;
    if (!pred && !random) {
        if (tid < width)
            proposals[start + tid] = tid ? Row{top16[(blockIdx.x * (width - 1) + tid - 1) * Top].token,
                                               anchor.slot, anchor.pos + tid}
                                         : anchor;
        return;
    }
    __shared__ float scores[Top];
    __shared__ float frontier[(tree::Width - 1) * Top], priority;
    __shared__ int previous;
    if (!tid) {
        if constexpr (Branch)
            priority = 0;
        previous = anchor.id;
        proposals[start] = anchor;
    }
    __syncthreads();
    for (int i = 1; i < width; i++) {
        int depth = Branch && !random ? proposals[start + i - 1].pos - anchor.pos : i - 1;
        int r = blockIdx.x * (width - 1) + depth;
        auto candidate = top16[r * Top + warp];
        float dot = 0;
        auto code = [&](const B *base, int token, int j) {
            if (codeType == gguf::Q4_0)
                return float(
                    B(gguf::unpack<gguf::Q4_0>(reinterpret_cast<const uint8_t *>(base), token * Rank + j)));
            if (codeType == gguf::Q8_0)
                return float(q8Embedding<Rank>(base, token, j));
#ifdef FASTMUSE_SM75
            return bf16ToFloatFast(__bfloat16_as_ushort(__ldg(base + token * Rank + j)));
#else
            return float(base[token * Rank + j]);
#endif
        };
        if (pred) {
            for (int j = lane; j < Rank; j += 32) {
#ifdef FASTMUSE_SM75
                float fj = bf16ToFloatFast(__bfloat16_as_ushort(__ldg(features + r * Rank + j)));
                dot += code(pred, previous, j) * fj * code(succ, candidate.token, j);
#else
                dot += code(pred, previous, j) * float(features[r * Rank + j]) * code(succ, candidate.token, j);
#endif
            }
            dot = sumWarp(dot);
        }
        if (!lane)
            scores[warp] = dot + candidate.score;
        __syncthreads();
        if (random) {
            // Sample a single conditional chain. Each next transition uses the
            // sampled predecessor. The verifier reads these same 16 weights.
            if (!warp) {
                float logit = lane < Top ? scores[lane] : -INFINITY;
                float best = logit;
                for (int a = 16; a; a /= 2)
                    best = fmaxf(best, __shfl_xor_sync(0xffffffff, best, a));
                Result *q = top16 + r * Top;
                if (lane < Top)
                    q[lane].score = expf((logit - best) / fmaxf(sampler.temperature, 1.e-6f));
                __syncwarp();
                if (!lane) {
                    previous = Proposal(q).draw(nextDraw(state));
                    nextDraw(state); // Reserved for accepting this position.
                    proposals[start + i] = {previous, anchor.slot, anchor.pos + i};
                }
            }
        } else if constexpr (Branch) {
            // Expand the last selected prefix. Keep unselected siblings available
            // when the top path reaches an uncertain transition. This ranking
            // only decides which tokens to verify, never which tokens to emit.
            if (!warp) {
                // Soften overconfident draft scores before comparing paths
                // of different depths. Target sampling is independent of this.
                constexpr float inverseTemperature = 0.7f;
                float s = lane < Top ? inverseTemperature * scores[lane] : -INFINITY;
                float mx = s;
                for (int a = 16; a; a /= 2)
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, a));
                float z = sumWarp(expf(s - mx));
                if (lane < Top)
                    frontier[(i - 1) * Top + lane] = priority + s - mx - logf(z);
                __syncwarp();
                float best = -INFINITY;
                int pick = 0;
                for (int k = lane; k < i * Top; k += 32) {
                    if (frontier[k] > best) {
                        best = frontier[k];
                        pick = k;
                    }
                }
                for (int a = 16; a; a /= 2) {
                    float v = __shfl_down_sync(0xffffffff, best, a);
                    int k = __shfl_down_sync(0xffffffff, pick, a);
                    if (v > best || (v == best && k < pick)) {
                        best = v;
                        pick = k;
                    }
                }
                if (!lane) {
                    int parent = pick / Top;
                    Row prev = proposals[start + parent];
                    int step = prev.pos + 1 - anchor.pos;
                    unsigned path = tree::path(prev) | (1u << i);
                    int idx = blockIdx.x * (width - 1) + step - 1;
                    previous = top16[idx * Top + pick % Top].token;
                    proposals[start + i] = {previous, anchor.slot, prev.pos + 1, ~int(path)};
                    priority = best;
                    frontier[pick] = -INFINITY;
                }
            }
        } else if (!tid) {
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
namespace {
// Apply the CPU's soft cap before ranking. It can turn different raw
// logits into ties. Stable radix order then preserves the token-ID tie
// break both within and across tiles. The host still does top-p and RNG.
// Keep 16 values per thread and double the tile width for K=64. Both
// ranks together still fit the merge block and the attention scratch.
constexpr int SampleThreads = 512, SampleTile = 16 * SampleThreads;
constexpr int SampleTiles = (Vocab + SampleTile - 1) / SampleTile;
constexpr int HalfSampleTiles = (Vocab / 2 + SampleTile - 1) / SampleTile;
constexpr int HalfTiles = (Vocab / 2 + Tile - 1) / Tile;
static_assert(2 * HalfSampleTiles * SampleTop * sizeof(Result) <= 32 * 130 * sizeof(float));
static_assert(Vocab / 2 % SampleTile == 0 || Vocab / 2 % SampleTile >= SampleTop);
static_assert(Vocab / 2 % Tile == 0 || Vocab / 2 % Tile >= Top);
template <int K, int Size, bool Capped>
__global__ void rankTile(const B *__restrict__ scores, const uint16_t *__restrict__ rank,
                         const float *__restrict__ table, Result *__restrict__ tiles, int cols = Vocab,
                         int stride = Vocab, int tokenOffset = 0, int tileOffset = 0, int totalTiles = 0) {
    constexpr int Threads = Capped ? SampleThreads : 256;
    constexpr int Items = Size / Threads;
    static_assert(K <= Threads);
    static_assert(Size % Threads == 0 && Items % 8 == 0 && Size <= 65536);
    constexpr int Vecs = Items / 8;
    using Sort = cub::BlockRadixSort<unsigned, Threads, Items>;
    __shared__ typename Sort::TempStorage storage;
    unsigned keys[Items];
    int base = blockIdx.x * Size;
    auto *row = scores + size_t(blockIdx.y) * stride;
#pragma unroll
    for (int v = 0; v < Vecs; ++v) {
        unsigned i0 = threadIdx.x * Items + v * 8;
        uint4 raw4 = make_uint4(0, 0, 0, 0);
        if (base + int(i0) + 7 < cols) {
            raw4 = __ldg(reinterpret_cast<const uint4 *>(row + base + i0));
        } else if (base + int(i0) < cols) {
            uint16_t *p = reinterpret_cast<uint16_t *>(&raw4);
            for (int e = 0; e < 8 && base + int(i0) + e < cols; ++e)
                p[e] = __bfloat16_as_ushort(row[base + i0 + e]);
        }
        const uint16_t *p = reinterpret_cast<const uint16_t *>(&raw4);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned i = i0 + e, order = 0;
            if (base + int(i) < cols) {
                unsigned raw = p[e];
                if constexpr (Capped)
                    order = __ldg(rank + raw);
                else
                    order = (raw & 0x7fff) ? (raw & 0x8000 ? ~raw : raw ^ 0x8000) : 0x8000;
            }
            keys[v * 8 + e] = (order << 16) | i;
        }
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
#if FASTMUSE_SM >= 80
void draftAttention(Device &d, const B *qkv, const B *cache, const Row *rows, int cap, int width, int m, B *out,
                    B *mirror) {
    if (mirror)
        draftSwa<true>(d, qkv, cache, rows, cap, width, m, out, mirror);
    else
        draftSwa<false>(d, qkv, cache, rows, cap, width, m, out);
}
#endif
void shortlist(Device &d, int count) {
    auto &t = d.t;
    auto *tmp = reinterpret_cast<Result *>(t.partial);
    if (d.sent) {
        auto &peer = *d.peer;
        forkPeer(d);
        rankTile<SampleTop, SampleTile, true><<<dim3(HalfSampleTiles, count), SampleThreads, 0, peer.stream>>>(
            peer.t.scores, peer.t.cappedOrder, peer.t.softcapTable, tmp, Vocab / 2, Vocab / 2, Vocab / 2,
            HalfSampleTiles, 2 * HalfSampleTiles);
        GPU(cudaSetDevice(d.device));
        rankTile<SampleTop, SampleTile, true><<<dim3(HalfSampleTiles, count), SampleThreads, 0, d.stream>>>(
            t.scores, t.cappedOrder, t.softcapTable, tmp, Vocab / 2, ShardStride, 0,
            0, 2 * HalfSampleTiles);
        joinPeer(d);
        mergeTop<2 * HalfSampleTiles, SampleTop, false><<<dim3(1, count), 256, 0, d.stream>>>(tmp, t.choices);
        return;
    }
    rankTile<SampleTop, SampleTile, true><<<dim3(SampleTiles, count), SampleThreads, 0, d.stream>>>(
        t.scores, t.cappedOrder, t.softcapTable, tmp);
    mergeTop<SampleTiles, SampleTop, false><<<dim3(1, count), 256, 0, d.stream>>>(tmp, t.choices);
}
void draftPlan(Device &d, Allocation &space, const Layout &layout) {
    int m = layout.rows, outputs = bucket(layout.outputs);
    auto &w = d.draft;
    w.capacity = layout.draftKv;
    int kvWidth = d.sent ? DraftKV : 2 * DraftKV;
    int tileSlots = d.sent ? 2 * HalfTiles : Tiles;
    for (auto &l : w.layers)
        l.cache = space.take<B>(size_t(d.batch) * w.capacity * kvWidth);
#if FASTMUSE_SM == 70
    // A single-device fused FFN leaves the gate/up activation free.
    // planTuring will bind this capture buffer after tensor planning.
    if (d.peer || d.fqTarget || d.gg.target != GGLayout::None || d.gg.draft != GGLayout::None)
#endif
        w.features = space.take<B>(size_t(m) * DraftLayers * H);
    if (w.selector) {
        w.dynamic = space.take<B>(outputs * Dynamic);
        w.projection = space.take<B>(outputs * Rank);
    }
    w.anchors = space.take<Row>(d.batch);
    w.sampling = space.take<Sampling>(d.batch);
    w.candidates = space.take<Result>(outputs * Top);
    w.tiles = space.take<Result>(outputs * Top * tileSlots);
}
#if FASTMUSE_SM == 70
void appendDraft(Device &d, int m, int first, bool) {
    auto &w = d.draft;
    auto &a = d.t;
    if (d.sent) {
        auto &peer = *d.peer;
        bool smallRows = m <= TuringSmallRows;
        if (smallRows && !first) {
            B *leftX = nullptr, *rightX = nullptr;
            voltaPartnerBuffers(d, leftX, rightX);
            if (leftX) {
                draftFcVolta4(d, m);
            } else if (d.nvDraft) {
                forkPeer(d);
                draftLinearNVFP4(peer, w.fc4, true, peer.draft.features, a.proj + H / 2, m, H / 2,
                                 H * DraftLayers, H, nullptr, false);
                GPU(cudaSetDevice(d.device));
                draftLinearNVFP4(d, w.fc4, false, w.features, a.proj, m, H / 2, H * DraftLayers, H, nullptr,
                                 false);
                joinPeer(d);
            } else {
                forkPeer(d);
                draftLinear(peer, peer.draft.features, w.otherFc, a.proj + H / 2, m, H / 2, H * DraftLayers, H);
                GPU(cudaSetDevice(d.device));
                draftLinear(d, w.features, w.fc, a.proj, m, H / 2, H * DraftLayers, H);
                joinPeer(d);
            }
            const bool halfKv = m > 1 && d.gg.draft == GGLayout::None;
            if (halfKv)
                normalize832<false, true>
                    <<<m, 832, 0, d.stream>>>(a.proj, w.hiddenNorm, a.x, 0, peerNormBuffer(d), leftX, rightX);
            else
                normalize832<false, false>
                    <<<m, 832, 0, d.stream>>>(a.proj, w.hiddenNorm, a.x, 0, peerNormBuffer(d), leftX, rightX);
            if (leftX) {
                draftKvBatchForkVolta4(d, m, halfKv);
                GPU(cudaSetDevice(peer.device));
                for (int i = 0; i < DraftLayers; ++i) {
                    auto &l = w.layers[i];
                    positions<true, true><<<dim3(m, 2), 128, 0, peer.stream>>>(
                        peer.t.mid + size_t(i) * m * DraftKV, nullptr, l.knorm, peer.draft.layers[i].cache,
                        peer.t.row, w.capacity, 1);
                }
                GPU(cudaSetDevice(d.device));
                for (int i = 0; i < DraftLayers; ++i) {
                    auto &l = w.layers[i];
                    positions<true, true><<<dim3(m, 2), 128, 0, d.stream>>>(
                        a.mid + size_t(i) * m * DraftKV, nullptr, l.knorm, l.cache, a.row, w.capacity, 1);
                }
                joinPeer(d);
                return;
            }
            forkPeer(d);
            for (int i = 0; i < DraftLayers; ++i) {
                auto &l = w.layers[i];
                if (d.nvDraft)
                    draftKvVoltaNVFP4(peer, l.qkv4, true, peerNormBuffer(d), peer.t.packed, m, halfKv, false);
                else
                    draftKvVolta(peer, peerNormBuffer(d), l.otherKv(), peer.t.packed, m, halfKv, false);
                positions<true, true><<<dim3(m, 2), 128, 0, peer.stream>>>(
                    peer.t.packed, nullptr, l.knorm, peer.draft.layers[i].cache, peer.t.row, w.capacity, 1);
            }
            GPU(cudaSetDevice(d.device));
            for (int i = 0; i < DraftLayers; ++i) {
                auto &l = w.layers[i];
                if (d.nvDraft)
                    draftKvVoltaNVFP4(d, l.qkv4, false, a.x, a.packed, m, halfKv, false);
                else
                    draftKvVolta(d, a.x, l.kv(), a.packed, m, halfKv, false);
                positions<true, true><<<dim3(m, 2), 128, 0, d.stream>>>(a.packed, nullptr, l.knorm, l.cache,
                                                                        a.row, w.capacity, 1);
            }
            joinPeer(d);
            return;
        }
        runDraftFcPrefill(d, m, first);
        GPU(cudaSetDevice(peer.device));
        B *normLocal = peer.t.x + size_t(m) * H;
        copyPeerBytes(peer, w.hiddenNorm, normLocal, H / 8);
        normalize832<false, false><<<m, 832, 0, peer.stream>>>(peer.t.proj, normLocal, peer.t.x);
        for (int i = 0; i < DraftLayers; ++i) {
            auto &l = w.layers[i];
            if (d.nvDraft)
                draftKvVoltaNVFP4(peer, l.qkv4, true, peer.t.x, peer.t.packed, m, false, i == 0);
            else
                draftKvVolta(peer, peer.t.x, l.otherKv(), peer.t.packed, m, false, i == 0);
            positions<true, true><<<dim3(m, 2), 128, 0, peer.stream>>>(
                peer.t.packed, nullptr, l.knorm, peer.draft.layers[i].cache, peer.t.row + first, w.capacity, 1);
        }
        GPU(cudaSetDevice(d.device));
        normalize832<false, false><<<m, 832, 0, d.stream>>>(a.proj, w.hiddenNorm, a.x);
        for (int i = 0; i < DraftLayers; ++i) {
            auto &l = w.layers[i];
            if (d.nvDraft)
                draftKvVoltaNVFP4(d, l.qkv4, false, a.x, a.packed, m, false, i == 0);
            else
                draftKvVolta(d, a.x, l.kv(), a.packed, m, false, i == 0);
            positions<true, true><<<dim3(m, 2), 128, 0, d.stream>>>(
                a.packed, nullptr, l.knorm, l.cache, a.row + first, w.capacity, 1);
        }
        joinPeer(d);
        return;
    }
    if (d.nvDraft)
        draftLinearNVFP4(d, w.fc4, false, w.features, a.proj, m, H, H * DraftLayers, H, nullptr, false);
    else
        densePair(d, w.features + size_t(first) * DraftLayers * H, w.fc, w.otherFc, a.proj, m, H,
                  H * DraftLayers);
    const bool halfKv1 = m > 1 && m <= TuringSmallRows && d.gg.draft == GGLayout::None;
    if (halfKv1)
        normalize832<false, true><<<m, 832, 0, d.stream>>>(a.proj, w.hiddenNorm, a.x);
    else
        normalize832<false, false><<<m, 832, 0, d.stream>>>(a.proj, w.hiddenNorm, a.x);
    for (auto &l : w.layers) {
        if (d.nvDraft)
            draftKvVoltaNVFP4(d, l.qkv4, false, a.x, a.packed, m, halfKv1, false);
        else if (halfKv1)
            denseHalf(d, a.x, l.kv(), a.packed, m, DraftKV * 2, H, true);
        else
            dense(d, a.x, l.kv(), a.packed, m, DraftKV * 2, H);
        positions<true>
            <<<dim3(m, 4), 128, 0, d.stream>>>(a.packed, nullptr, l.knorm, l.cache, a.row + first,
                                                w.capacity, 1);
    }
}
static void draftFfn(Device &d, DraftLayer &l, int m, bool warm, bool halfIn = false) {
    auto &a = d.t;
    if (d.sent) {
        B *leftX = nullptr, *rightX = nullptr;
        voltaPartnerBuffers(d, leftX, rightX);
        if (leftX && m <= TuringSmallRows) {
            draftFfnVolta4(d, l, m, halfIn);
            return;
        }
        auto &peer = *d.peer;
        forkPeer(d);
        if (d.nvDraft)
            draftLinearNVFP4(peer, l.gateup4, true, peerNormBuffer(d), peer.t.mid + F / 2, m, F, H, F,
                             a.mid + F / 2, halfIn, true);
        else
            draftGateUpHalf(peer, peerNormBuffer(d), l.otherGate, peer.t.mid + F / 2, a.mid + F / 2, m, halfIn);
        GPU(cudaSetDevice(d.device));
        if (d.nvDraft)
            draftLinearNVFP4(d, l.gateup4, false, a.proj, a.mid, m, F, H, F, peer.t.mid, halfIn, true);
        else
            draftGateUpHalf(d, a.proj, l.gateup, a.mid, peer.t.mid, m, halfIn);
        exchangeBarrier(d);
        GPU(cudaSetDevice(peer.device));
        if (d.nvDraft)
            draftLinearNVFP4(peer, l.down4, true, peer.t.mid, a.proj + H / 2, m, H / 2, F, H, nullptr, m > 1);
        else
            draftLinearHalf(peer, peer.t.mid, l.otherDown, a.proj + H / 2, m, H / 2, F, H, m > 1);
        GPU(cudaSetDevice(d.device));
        if (d.nvDraft)
            draftLinearNVFP4(d, l.down4, false, a.mid, a.proj, m, H / 2, F, H, nullptr, m > 1);
        else
            draftLinearHalf(d, a.mid, l.down, a.proj, m, H / 2, F, H, m > 1);
        joinPeer(d);
        return;
    }
    // An unsharded draft consumes the local half-precision convolution
    // output even when the target uses column TP.
    if (d.gg.draft == GGLayout::None) {
        if (d.nvDraft) {
            draftLinearNVFP4(d, l.gateup4, false, a.proj, a.mid, m, 2 * F, H, F, nullptr, halfIn, true);
            draftLinearNVFP4(d, l.down4, false, a.mid, a.proj, m, H, F, H, nullptr, m > 1);
        } else {
            draftGateUpHalf(d, a.proj, l.gateup, a.mid, nullptr, m, halfIn);
            draftLinearHalf(d, a.mid, l.down, a.proj, m, H, F, H, m > 1);
        }
        return;
    }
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
    if (d.fqTarget)
        fqEmbed(d, d, w.anchors, a.hidden, m, width);
    else if (d.gg.target == GGLayout::Native)
        ggEmbed(d, w.anchors, a.hidden, m, width);
    else if (d.gg.target == GGLayout::Q8Tiles)
        embedQ8<<<m, 256, 0, stream>>>(d.model.embed, a.hidden, w.anchors, width);
    else if (d.nvTarget)
        nvfp4EmbedDraft(d, d.model.embed4, a.hidden, w.anchors, m, width);
    else
        embed<<<m, 256, 0, stream>>>(d.model.embed, a.hidden, w.anchors, width, d.model.otherEmbed);
    B *leftX = nullptr, *rightX = nullptr, *leftMid = nullptr, *rightMid = nullptr;
    if (d.sent) {
        voltaPartnerBuffers(d, leftX, rightX);
        voltaPartnerMid(d, leftMid, rightMid);
    }
    const bool voltaHalf = m > 1 && m <= TuringSmallRows && d.gg.draft == GGLayout::None;
    for (int li = 0; li < DraftLayers; ++li) {
        auto &l = w.layers[li];
        for (int j = 0; j < 2; j++) {
            B *peerIn = d.sent ? peerNormBuffer(d) : nullptr;
            if (l.kernel[j]) {
                if (voltaHalf) {
                    normalize832<false, false><<<m, 832, 0, stream>>>(a.hidden, j ? l.post : l.pre, a.x, 0,
                                                                      peerIn, leftX, rightX, a.proj);
                    draftDynamicVolta(d, a.proj, peerIn, l.kernel[j], l.otherKernel[j], w.dynamic, m, true);
                    convolveVec<true><<<dim3(13, m), 64, 0, stream>>>(a.x, w.dynamic, l.base[j], a.proj, width,
                                                                      0, peerIn, leftX, rightX);
                } else {
                    normalize832<false, false>
                        <<<m, 832, 0, stream>>>(a.hidden, j ? l.post : l.pre, a.x, 0, peerIn);
                    densePair(d, a.x, l.kernel[j], l.otherKernel[j], w.dynamic, m, Dynamic, H,
                              peerIn != nullptr);
                    convolveVec<false><<<dim3(13, m), 64, 0, stream>>>(a.x, w.dynamic, l.base[j], a.proj, width,
                                                                       0, peerIn, leftX, rightX);
                }
            } else if (voltaHalf) {
                normalize832<false, true>
                    <<<m, 832, 0, stream>>>(a.hidden, j ? l.post : l.pre, a.proj, 0, peerIn, leftX, rightX);
            } else {
                normalize832<false, false>
                    <<<m, 832, 0, stream>>>(a.hidden, j ? l.post : l.pre, a.proj, 0, peerIn, leftX, rightX);
            }
            if (!j) {
                if (d.sent) {
                    auto &peer = *d.peer;
                    if (leftX && m <= TuringSmallRows) {
                        draftQkvForkVolta4(d, l, m, voltaHalf);
                        GPU(cudaSetDevice(peer.device));
                        positions<false, true><<<dim3(m, 6), 128, 0, peer.stream>>>(
                            peer.t.packed, l.qnorm, l.knorm, nullptr, w.anchors, w.capacity, width);
                        runDraftAttentionVolta<true>(peer, peer.t.packed, peer.draft.layers[li].cache,
                                                     w.anchors, w.capacity, width, m, peer.t.mid + Q / 2,
                                                     peer.t.partial, a.attention + Q / 2, leftMid + Q / 2,
                                                     rightMid + Q / 2, voltaHalf);
                        GPU(cudaSetDevice(d.device));
                        positions<false, true><<<dim3(m, 6), 128, 0, stream>>>(
                            a.packed, l.qnorm, l.knorm, nullptr, w.anchors, w.capacity, width);
                        runDraftAttentionVolta<true>(d, a.packed, l.cache, w.anchors, w.capacity, width, m,
                                                     a.attention, a.partial, peer.t.mid, leftMid, rightMid,
                                                     voltaHalf);
                        draftOVolta4(d, l, m, voltaHalf);
                    } else {
                        forkPeer(d);
                        if (d.nvDraft)
                            draftLinearNVFP4(peer, l.qkv4, true, peerIn, peer.t.packed, m, DraftQKV / 2, H,
                                             DraftQKV / 2, nullptr, voltaHalf);
                        else
                            draftLinearHalf(peer, peerIn, l.otherQkv, peer.t.packed, m, DraftQKV / 2, H,
                                            DraftQKV / 2, voltaHalf);
                        positions<false, true><<<dim3(m, 6), 128, 0, peer.stream>>>(
                            peer.t.packed, l.qnorm, l.knorm, nullptr, w.anchors, w.capacity, width);
                        runDraftAttentionVolta<true>(peer, peer.t.packed, peer.draft.layers[li].cache,
                                                     w.anchors, w.capacity, width, m, peer.t.mid + Q / 2,
                                                     peer.t.partial, a.attention + Q / 2, nullptr, nullptr,
                                                     voltaHalf);
                        GPU(cudaSetDevice(d.device));
                        if (d.nvDraft)
                            draftLinearNVFP4(d, l.qkv4, false, a.proj, a.packed, m, DraftQKV / 2, H,
                                             DraftQKV / 2, nullptr, voltaHalf);
                        else
                            draftLinearHalf(d, a.proj, l.qkv, a.packed, m, DraftQKV / 2, H, DraftQKV / 2,
                                            voltaHalf);
                        positions<false, true><<<dim3(m, 6), 128, 0, stream>>>(
                            a.packed, l.qnorm, l.knorm, nullptr, w.anchors, w.capacity, width);
                        runDraftAttentionVolta<true>(d, a.packed, l.cache, w.anchors, w.capacity, width, m,
                                                     a.attention, a.partial, peer.t.mid, nullptr, nullptr,
                                                     voltaHalf);
                        exchangeBarrier(d);
                        GPU(cudaSetDevice(peer.device));
                        if (d.nvDraft)
                            draftLinearNVFP4(peer, l.o4, true, peer.t.mid, a.proj + H / 2, m, H / 2, Q, H,
                                             nullptr, voltaHalf);
                        else
                            draftLinearHalf(peer, peer.t.mid, l.otherO, a.proj + H / 2, m, H / 2, Q, H,
                                            voltaHalf);
                        GPU(cudaSetDevice(d.device));
                        if (d.nvDraft)
                            draftLinearNVFP4(d, l.o4, false, a.attention, a.proj, m, H / 2, Q, H, nullptr,
                                             voltaHalf);
                        else
                            draftLinearHalf(d, a.attention, l.o, a.proj, m, H / 2, Q, H, voltaHalf);
                        joinPeer(d);
                    }
                } else
                {
                    if (d.nvDraft)
                        draftLinearNVFP4(d, l.qkv4, false, a.proj, a.packed, m, DraftQKV, H, DraftQKV, nullptr,
                                         voltaHalf);
                    else if (voltaHalf)
                        denseHalf(d, a.proj, l.qkv, a.packed, m, DraftQKV, H, true);
                    else
                        densePair(d, a.proj, l.qkv, l.otherQkv, a.packed, m, DraftQKV, H);
                    positions<false><<<dim3(m, 12), 128, 0, stream>>>(a.packed, l.qnorm, l.knorm, nullptr,
                                                                      w.anchors, w.capacity, width);
                    runDraftAttentionVolta<false>(d, a.packed, l.cache, w.anchors, w.capacity, width, m,
                                                  a.attention, a.partial, nullptr, nullptr, nullptr, voltaHalf);
                    if (d.nvDraft)
                        draftLinearNVFP4(d, l.o4, false, a.attention, a.proj, m, H, Q, H, nullptr, voltaHalf);
                    else if (voltaHalf)
                        denseHalf(d, a.attention, l.o, a.proj, m, H, Q, true);
                    else
                        densePair(d, a.attention, l.o, l.otherO, a.proj, m, H, Q);
                }
            } else {
                draftFfn(d, l, m, false, voltaHalf);
            }
            if (l.kernel[j])
                convolveVec<false>
                    <<<dim3(13, m), 64, 0, stream>>>(a.proj, w.dynamic, l.base[j], a.hidden, width, 1);
            else
                residualVec<<<(m * H / 8 + 255) / 256, 256, 0, stream>>>(a.hidden, a.proj, m * H / 8);
        }
    }
#else
#ifdef FASTMUSE_SM75
void initDraftTuring() {
    auto cfg = [](const void *fn) {
        GPU(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    };
    cfg((const void *)draftGroupedMma<8>);
    cfg((const void *)draftGroupedMma<16>);
    cfg((const void *)draftGroupedMma<32>);
}
#endif
void appendDraft(Device &d, int m, int first, bool prefill) {
    auto &w = d.draft;
    auto &a = d.t;
    if (pairedDraft(d))
        return appendPair(d, m, false, first);
#ifdef FASTMUSE_SM75
    if (d.sent) {
        auto &peer = *d.peer;
        bool smallRows = m <= turingRowLimit(d);
        if (smallRows && !first) {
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
        runDraftFcPrefill(d, m, first);
        GPU(cudaSetDevice(peer.device));
        B *normLocal = peer.t.x + size_t(m) * H;
        copyPeerBytes(peer, w.hiddenNorm, normLocal, H / 8);
        normalize<><<<m, 512, 0, peer.stream>>>(peer.t.proj, normLocal, peer.t.x);
        for (int i = 0; i < DraftLayers; ++i) {
            auto &l = w.layers[i];
            runDraftKvPrefill(peer, peer.t.x, l.otherKv(), peer.t.packed, m, i == 0);
            positions<true, true><<<dim3(m, 2), 128, 0, peer.stream>>>(
                peer.t.packed, nullptr, l.knorm, peer.draft.layers[i].cache, peer.t.row + first, w.capacity, 1);
        }
        GPU(cudaSetDevice(d.device));
        normalize<><<<m, 512, 0, d.stream>>>(a.proj, w.hiddenNorm, a.x);
        for (int i = 0; i < DraftLayers; ++i) {
            auto &l = w.layers[i];
            runDraftKvPrefill(d, a.x, l.kv(), a.packed, m, i == 0);
            positions<true, true><<<dim3(m, 2), 128, 0, d.stream>>>(
                a.packed, nullptr, l.knorm, l.cache, a.row + first, w.capacity, 1);
        }
        joinPeer(d);
        return;
    }
    densePair(d, w.features + size_t(first) * DraftLayers * H, w.fc, w.otherFc, a.proj, m, H, H * DraftLayers);
#else
    dense(d, w.features + size_t(first) * DraftLayers * H, w.fc, a.proj, m, H, H * DraftLayers, prefill);
#endif
    normalize<><<<m, 512, 0, d.stream>>>(a.proj, w.hiddenNorm, a.x);
    for (auto &l : w.layers) {
        dense(d, a.x, l.kv(), a.packed, m, DraftKV * 2, H, prefill);
        positions<true>
            <<<dim3(m, 4), 128, 0, d.stream>>>(a.packed, nullptr, l.knorm, l.cache, a.row + first,
                                                w.capacity, 1);
    }
}
static void draftFfn(Device &d, DraftLayer &l, int m, bool warm, bool packedX = false) {
    auto &a = d.t;
#ifdef FASTMUSE_SM75
    if (d.sent) {
        auto &peer = *d.peer;
        const bool packMid = packSmallQ8(d.gg.draft, m);
        forkPeer(d);
        draftGateUp(peer, peerNormBuffer(d), l.otherGate, peer.t.mid, a.mid, m, F / 2, packedX, packMid);
        GPU(cudaSetDevice(d.device));
        draftGateUp(d, a.proj, l.gateup, a.mid, peer.t.mid, m, 0, packedX, packMid);
        exchangeBarrier(d);
        GPU(cudaSetDevice(peer.device));
        draftLinear(peer, peer.t.mid, l.otherDown, a.proj + H / 2, m, H / 2, F, H, packMid);
        GPU(cudaSetDevice(d.device));
        draftLinear(d, a.mid, l.down, a.proj, m, H / 2, F, H, packMid);
        joinPeer(d);
        return;
    }
    if (d.nvDraft) {
        nvProject(d, a.proj, l.gateup, a.mid, m, 2 * F, H, F, nullptr, true);
        nvProject(d, a.mid, l.down, a.proj, m, H, F, H);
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
    if (d.fqTarget)
        fqEmbed(d, d, w.anchors, a.hidden, m, width);
    else if (d.gg.target == GGLayout::Native)
        ggEmbed(d, w.anchors, a.hidden, m, width);
    else if (d.nvTarget)
        nvEmbedding(d, d, w.anchors, a.hidden, m, width);
#ifdef FASTMUSE_SM75
    else if (d.gg.target == GGLayout::Q8Tiles)
        embedQ8<<<m, 256, 0, stream>>>(d.model.embed, a.hidden, w.anchors, width);
#endif
    else
        embed<<<m, 256, 0, stream>>>(d.model.embed, a.hidden, w.anchors, width, d.model.otherEmbed);
    const bool paired = pairedDraft(d);
    B *peerIn = paired ? d.peer->t.proj : nullptr;
#ifdef FASTMUSE_SM75
    if (d.sent && !paired)
        peerIn = peerNormBuffer(d);
#endif
    for (int li = 0; li < DraftLayers; ++li) {
        auto &l = w.layers[li];
        for (int j = 0; j < 2; j++) {
#ifdef FASTMUSE_SM75
            const bool packQ8 = d.sent && !l.kernel[j] && packSmallQ8(d.gg.draft, m);
#else
            constexpr bool packQ8 = false;
#endif
            if (packQ8)
                normalize<false, true><<<m, 512, 0, stream>>>(a.hidden, j ? l.post : l.pre, a.proj, 0, peerIn);
            else
                normalize<><<<m, 512, 0, stream>>>(
                    a.hidden, j ? l.post : l.pre, l.kernel[j] ? a.x : a.proj, 0,
                    paired && l.kernel[j] ? nullptr : peerIn);
            if (l.kernel[j]) {
                densePair(d, a.x, l.kernel[j], l.otherKernel[j], w.dynamic, m, Dynamic, H, peerIn != nullptr);
                convolve<<<dim3(H / ConvColumns, m), ConvThreads, 0, stream>>>(a.x, w.dynamic, l.base[j],
                                                                               a.proj, width, 0, peerIn);
            }
            if (paired) {
                draftBlock(d, li, m, width, j != 0);
            } else if (!j) {
#ifdef FASTMUSE_SM75
                if (d.sent) {
                    auto &peer = *d.peer;
                    forkPeer(d);
                    draftLinear(peer, peerIn, l.otherQkv, peer.t.packed, m, DraftQKV / 2, H, DraftQKV / 2, packQ8);
                    positions<false, true><<<dim3(m, 6), 128, 0, peer.stream>>>(
                        peer.t.packed, l.qnorm, l.knorm, nullptr, w.anchors, w.capacity, width);
                    draftAttention(peer, peer.t.packed, peer.draft.layers[li].cache, w.anchors, w.capacity,
                                   width, m, peer.t.mid + Q / 2, a.attention + Q / 2);
                    GPU(cudaSetDevice(d.device));
                    draftLinear(d, a.proj, l.qkv, a.packed, m, DraftQKV / 2, H, DraftQKV / 2, packQ8);
                    positions<false, true><<<dim3(m, 6), 128, 0, stream>>>(a.packed, l.qnorm, l.knorm, nullptr,
                                                                           w.anchors, w.capacity, width);
                    draftAttention(d, a.packed, l.cache, w.anchors, w.capacity, width, m, a.attention,
                                   peer.t.mid);
                    exchangeBarrier(d);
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
                    draftAttention(d, a.packed, l.cache, w.anchors, w.capacity, width, m, a.attention);
#endif
                    densePair(d, a.attention, l.o, l.otherO, a.proj, m, H, Q);
                }
            } else {
                draftFfn(d, l, m, false, packQ8);
            }
            if (l.kernel[j])
                convolve<<<dim3(H / ConvColumns, m), ConvThreads, 0, stream>>>(a.proj, w.dynamic, l.base[j],
                                                                               a.hidden, width, 1);
            else
                residual<<<m * H / 256, 256, 0, stream>>>(a.hidden, a.proj, m * H);
        }
    }
#endif
    int n = m - batch;
#ifdef FASTMUSE_SM75
    if (d.sent && !pairedTarget(d)) {
        auto &peer = *d.peer;
#if FASTMUSE_SM == 70
        const bool halfOut = n > 1 && d.gg.draft == GGLayout::None;
        if (halfOut)
            normalize832<true, true>
                <<<n, 832, 0, stream>>>(a.hidden, w.norm, a.selected, width, peerNormBuffer(d), leftX, rightX);
        else
            normalize832<true, false>
                <<<n, 832, 0, stream>>>(a.hidden, w.norm, a.selected, width, peerNormBuffer(d), leftX, rightX);
        vocabForkVolta(d, a.selected, peerNormBuffer(d), a.scores, peer.t.scores, n, Vocab, halfOut);
        GPU(cudaSetDevice(peer.device));
#else
        normalize<true><<<n, 512, 0, stream>>>(a.hidden, w.norm, a.selected, width, peerNormBuffer(d));
        forkPeer(d);
        vocabLinear(peer, peerNormBuffer(d), d.model.otherHead, peer.t.scores, n, Vocab / 2);
#endif
        rankTile<Top, Tile, false>
            <<<dim3(HalfTiles, n), 256, 0, peer.stream>>>(peer.t.scores, nullptr, nullptr, w.tiles, Vocab / 2,
                                                          Vocab / 2, Vocab / 2, HalfTiles, 2 * HalfTiles);
        GPU(cudaSetDevice(d.device));
#if FASTMUSE_SM == 70
        if (w.selector) {
            if (halfOut)
                denseHalf(d, a.selected, w.selector, w.projection, n, Rank, H, true);
            else
                dense(d, a.selected, w.selector, w.projection, n, Rank, H);
        }
#else
        if (w.selector)
            dense(d, a.selected, w.selector, w.projection, n, Rank, H);
        vocabLinear(d, a.selected, d.model.head, a.scores, n, Vocab);
#endif
        rankTile<Top, Tile, false><<<dim3(HalfTiles, n), 256, 0, stream>>>(
            a.scores, nullptr, nullptr, w.tiles, Vocab / 2, Vocab, 0, 0, 2 * HalfTiles);
        joinPeer(d);
        mergeTop<2 * HalfTiles, Top, true><<<dim3(1, n), 256, 0, stream>>>(w.tiles, w.candidates, w.logits);
        selectDraft<<<batch, 512, 0, stream>>>(w.pred, w.succ, w.projection, w.candidates, w.anchors, a.row,
                                               width, w.codeType, w.sampling);
        return;
    }
#endif
#if FASTMUSE_SM == 70
    const bool halfOut1 = n > 1 && !d.fqTarget && d.gg.draft == GGLayout::None;
    if (halfOut1) {
        normalize832<true, true><<<n, 832, 0, stream>>>(a.hidden, w.norm, a.selected, width);
        if (w.selector)
            denseHalf(d, a.selected, w.selector, w.projection, n, Rank, H, true);
    } else {
        normalize832<true, false><<<n, 832, 0, stream>>>(a.hidden, w.norm, a.selected, width);
        if (w.selector)
            dense(d, a.selected, w.selector, w.projection, n, Rank, H);
    }
#else
    normalize<true><<<n, 512, 0, stream>>>(a.hidden, w.norm, a.selected, width);
    if (w.selector)
        dense(d, a.selected, w.selector, w.projection, n, Rank, H);
#endif
    if (pairedTarget(d)) {
        auto &peer = *d.peer;
        pairedVocab(d, n, true);
        forkPeer(d);
        rankTile<Top, Tile, false>
            <<<dim3(HalfTiles, n), 256, 0, peer.stream>>>(peer.t.scores, nullptr, nullptr, w.tiles, Vocab / 2,
                                                          Vocab / 2, Vocab / 2, HalfTiles, 2 * HalfTiles);
        GPU(cudaSetDevice(d.device));
        rankTile<Top, Tile, false><<<dim3(HalfTiles, n), 256, 0, d.stream>>>(
            a.scores, nullptr, nullptr, w.tiles, Vocab / 2, ShardStride, 0, 0, 2 * HalfTiles);
        joinPeer(d);
        mergeTop<2 * HalfTiles, Top, true><<<dim3(1, n), 256, 0, stream>>>(w.tiles, w.candidates, w.logits);
    } else {
#if FASTMUSE_SM == 70
        if (d.nvTarget)
            vocabNVFP4Single(d, a.selected, a.scores, n, halfOut1);
        else if (halfOut1)
            denseHalf(d, a.selected, d.model.head, a.scores, n, Vocab, H, true);
        else
#endif
            dense(d, a.selected, d.model.head, a.scores, n, Vocab, H);
#ifdef FASTMUSE_SM75
        rankTile<Top, Tile, false><<<dim3(Tiles, n), 256, 0, stream>>>(a.scores, nullptr, nullptr, w.tiles);
#else
        top<<<dim3(Tiles, n), 256, 0, stream>>>(a.scores, w.tiles);
#endif
        mergeTop<Tiles, Top, true><<<dim3(1, n), 256, 0, stream>>>(w.tiles, w.candidates, w.logits);
    }
#if FASTMUSE_SM >= 80
    if (tree::enabled(d, width)) {
        selectDraft<true><<<batch, 512, 0, stream>>>(w.pred, w.succ, w.projection, w.candidates, w.anchors,
                                                     a.row, width, w.codeType, w.sampling);
        return;
    }
#endif
    selectDraft<<<batch, 512, 0, stream>>>(w.pred, w.succ, w.projection, w.candidates, w.anchors, a.row, width,
                                           w.codeType, w.sampling);
}

#if FASTMUSE_SM >= 80
namespace tree {
struct Cache {
    uint4 *base;
    int capacity;
    int vectors;
};
struct Caches {
    Cache layers[L + DraftLayers];
};

// Each vector belongs to the same thread for the entire move. Traverse
// in logical order because each source is at or after its destination.
__global__ void gatherPath(Caches storage, Moves moves, int batch) {
    auto [slot, start, count, path] = moves.seq[blockIdx.y];
    auto [base, cap, stride] = storage.layers[blockIdx.x];
    for (int i = 1; i <= count; ++i) {
        int offset = int(__fns(path, 0, i)) - i;
        if (!offset)
            continue;
        size_t dst = size_t(slot) * cap + (start + i) % cap;
        size_t src = size_t(slot) * cap + (start + i + offset) % cap;
        for (int j = threadIdx.x; j < 2 * stride; j += blockDim.x) {
            if (blockIdx.x < L) {
                size_t col = (j >= stride ? size_t(batch) * cap * stride : 0) + j % stride;
                base[dst * stride + col] = base[src * stride + col];
            } else {
                base[dst * 2 * stride + j] = base[src * 2 * stride + j];
            }
        }
    }
}

void compact(Device &d, const Moves &moves, int count) {
    Caches storage;
    for (int i = 0; i < L; ++i) {
        auto &l = d.model.layer[i];
        storage.layers[i] = {reinterpret_cast<uint4 *>(l.cache), l.cap,
                             (d.sent ? KV / 2 : KV) / (l.fp8 ? 16 : 8)};
    }
    for (int i = 0; i < DraftLayers; ++i)
        storage.layers[L + i] = {reinterpret_cast<uint4 *>(d.draft.layers[i].cache), d.draft.capacity,
                                 d.sent ? DraftKV / 16 : DraftKV / 8};
    gatherPath<<<dim3(L + DraftLayers, count), 64, 0, d.stream>>>(storage, moves, d.batch);
    if (d.sent) {
        for (int i = 0; i < L; ++i)
            storage.layers[i].base = reinterpret_cast<uint4 *>(d.peer->model.layer[i].cache);
        for (int i = 0; i < DraftLayers; ++i)
            storage.layers[L + i].base = reinterpret_cast<uint4 *>(d.peer->draft.layers[i].cache);
        forkPeer(d);
        gatherPath<<<dim3(L + DraftLayers, count), 64, 0, d.peer->stream>>>(storage, moves, d.batch);
        joinPeer(d);
    }
}
} // namespace tree
#endif

void warmDense(Device &d, int m, int outputs) {
    auto &t = d.t;
    auto &w = d.draft;
#if FASTMUSE_SM == 70
    {
        cudaFuncAttributes attr;
        auto load = [&](auto kernel) { GPU(cudaFuncGetAttributes(&attr, kernel)); };
        load(normalize832<false, false>);
        load(normalize832<false, true>);
        load(normalize832<true, false>);
        load(normalize832<true, true>);
        load(convolveVec<false>);
        load(convolveVec<true>);
        load(residualVec);
        load(draftMergeVec<4, true>);
        load(draftMergeVec<4, false>);
        loadDraftWMMA<true>(load);
        loadDraftWMMA<false>(load);
    }
#endif
#if FASTMUSE_SM == 75
    // Exercise the first aligned prefill tile above the small-row path.
    constexpr int warmRows = (NvRows / 128 + 1) * 128;
    if (d.nvTarget && (!d.peer || d.sent) && m >= warmRows) {
        auto &l = d.model.layer[0];
        auto warmNv = [&](Device &r, const B *inBuf, const void *gu, const void *dn) {
            for (bool halfInput : {true, false}) {
                nvProject(r, inBuf, gu, r.t.mid, warmRows, d.sent ? F : 2 * F, H, F, nullptr, true, halfInput);
                nvProject(r, r.t.mid, dn, r.t.proj, warmRows, d.sent ? H / 2 : H, F, H, nullptr, false, halfInput);
            }
        };
        if (d.sent) {
            auto &peer = *d.peer;
            forkPeer(d);
            warmNv(peer, peerNormBuffer(d), l.gateup.other, l.down.other);
            GPU(cudaSetDevice(d.device));
            warmNv(d, t.x, l.gateup.w, l.down.w);
            joinPeer(d);
        } else {
            warmNv(d, t.x, l.gateup.w, l.down.w);
        }
    }
#endif
#ifndef FASTMUSE_SM75
    // A ragged verification batch can select a different tile than any of
    // the graph buckets. Touch both Ampere kernels before sealing.
    if (ampereFp8(d))
        for (int n : {17, 33})
            if (n <= outputs) {
                if (d.sent)
                    warmPair(d, n, false);
                else
                    project(d, d.model.layer[0].qkv, t.x, t.packed, n, false);
            }
    // Capture the activation bindings for tiled prefill once per row count.
    // All layers share the tile buffer and read their own compressed blocks.
    const bool draftPanels = d.gg.prefill && d.gg.draft == GGLayout::Native && w.fc && !d.sent;
    if (d.gg.prefill || d.nvTarget || fp8Panel(d, m)) {
        auto &l = d.model.layer[0];
        int first = d.nvTarget ? panelRows(MmaPrefillMin) : d.gg.prefill ? GGPrefillMin : LongPanelMin;
        for (int n = first; n <= m; n = panelRows(n + 1, d.gg.prefill)) {
            if (d.sent) {
                warmPair(d, n, true);
                continue;
            }
            project(d, l.qkv, t.x, t.packed, n);
            project(d, l.o, t.attention, t.proj, n);
            project(d, l.gateup, t.x, t.gateup, n);
            project(d, l.down, t.mid, t.proj, n);
            // Prompt features and KV use the same scratch, but have distinct graph bindings.
            if (draftPanels) {
                dense(d, w.features, w.fc, t.proj, n, H, H * DraftLayers, true);
                for (auto &layer : w.layers)
                    dense(d, t.x, layer.kv(), t.packed, n, DraftKV * 2, H, true);
            }
        }
    }
#endif
    for (int n = 1; n <= m; n = n < 4 ? n + 1 : 2 * n) {
        if (n <= outputs) {
            if (pairedTarget(d))
                pairedVocab(d, n, true);
#if FASTMUSE_SM == 70
            else if (d.nvTarget && !d.sent)
                vocabNVFP4Single(d, t.selected, t.scores, n, n > 1);
            else if (d.nvTarget)
                vocabForkVolta(d, t.selected, peerNormBuffer(d), t.scores, d.peer->t.scores, n, Vocab, n > 1);
#endif
            else
                dense(d, t.selected, d.model.head, t.scores, n, Vocab, H);
        }
        if (!w.fc)
            continue;

#if FASTMUSE_SM >= 75
        if (pairedDraft(d)) {
            appendPair(d, n, true);
        } else
#endif
#ifdef FASTMUSE_SM75
        if (d.sent) {
            auto &peer = *d.peer;
            bool smallRows = n <= turingRowLimit(d);
            if (smallRows)
                densePair(d, w.features, w.fc, w.otherFc, t.proj, n, H, H * DraftLayers);
            else
                runDraftFcPrefill(d, n);
            forkPeer(d);
            for (int li = 0; li < DraftLayers; ++li) {
                auto &l = w.layers[li];
#if FASTMUSE_SM == 70
                draftKvVolta(peer, smallRows ? peerNormBuffer(d) : peer.t.x, l.otherKv(), peer.t.packed, n,
                             n > 1 && smallRows, !smallRows && li == 0);
#else
                if (smallRows)
                    draftLinear(peer, peerNormBuffer(d), l.otherKv(), peer.t.packed, n, DraftKV, H, DraftKV);
                else
                    runDraftKvPrefill(peer, peer.t.x, l.otherKv(), peer.t.packed, n, li == 0);
#endif
            }
            GPU(cudaSetDevice(d.device));
            for (int li = 0; li < DraftLayers; ++li) {
                auto &l = w.layers[li];
#if FASTMUSE_SM == 70
                draftKvVolta(d, t.x, l.kv(), t.packed, n, n > 1 && smallRows, !smallRows && li == 0);
#else
                if (smallRows)
                    draftLinear(d, t.x, l.kv(), t.packed, n, DraftKV, H, DraftKV);
                else
                    runDraftKvPrefill(d, t.x, l.kv(), t.packed, n, li == 0);
#endif
            }
            joinPeer(d);
        } else
#else
        if (draftPanels && n >= GGPrefillMin && n > outputs)
            continue;
        else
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
#if FASTMUSE_SM >= 75
            if (pairedDraft(d)) {
                draftBlock(d, int(&l - w.layers), n, 0, false);
                draftBlock(d, int(&l - w.layers), n, 0, true);
                continue;
            }
#endif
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
