#include "core.h"
#include "q8.cuh"
#if FASTMUSE_SM == 70
#include <cuda_fp16.h>
#endif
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
#if FASTMUSE_SM == 70
        float angle = float(pos) * kDraftRopeInvFreq70[j];
        float sn, c;
        __sincosf(angle, &sn, &c);
#else
        float angle = pos / powf(500000.f, float(j) / 64);
        float c = cosf(angle), sn = sinf(angle);
#endif
        out[j] = B(a * c - b * sn);
        out[j + 64] = B(a * sn + b * c);
    }
}
#if FASTMUSE_SM != 70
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
#else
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
#endif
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
template <int Count, int K, bool DraftScores>
__global__ void mergeTop(const Result *tmp, Result *out, DraftLogits logits = {}) {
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
        out[row * K + threadIdx.x] = {ids[0], DraftScores ? logits(vals[0]) : vals[0]};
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
#if FASTMUSE_SM == 70
    // A single-device fused FFN leaves the gate/up activation free.
    // planTuring will bind this capture buffer after tensor planning.
    if (d.peer || d.gg.target != GGLayout::None || d.gg.draft != GGLayout::None)
#endif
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
#if FASTMUSE_SM == 70
            B *leftX = nullptr, *rightX = nullptr;
            voltaPartnerBuffers(d, leftX, rightX);
            if (leftX) {
                draftFcVolta4(d, m);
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
                draftKvVolta(peer, peerNormBuffer(d), l.otherKv(), peer.t.packed, m, halfKv, false);
                positions<true, true><<<dim3(m, 2), 128, 0, peer.stream>>>(
                    peer.t.packed, nullptr, l.knorm, peer.draft.layers[i].cache, peer.t.row, w.capacity, 1);
            }
            GPU(cudaSetDevice(d.device));
            for (int i = 0; i < DraftLayers; ++i) {
                auto &l = w.layers[i];
                draftKvVolta(d, a.x, l.kv(), a.packed, m, halfKv, false);
                positions<true, true><<<dim3(m, 2), 128, 0, d.stream>>>(a.packed, nullptr, l.knorm, l.cache,
                                                                        a.row, w.capacity, 1);
            }
            joinPeer(d);
            return;
#else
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
#endif
        }
        runDraftFcPrefill(d, m);
        GPU(cudaSetDevice(peer.device));
        B *normLocal = peer.t.x + size_t(m) * H;
        copyPeerBytes(peer, w.hiddenNorm, normLocal, H / 8);
#if FASTMUSE_SM == 70
        normalize832<false, false><<<m, 832, 0, peer.stream>>>(peer.t.proj, normLocal, peer.t.x);
        for (int i = 0; i < DraftLayers; ++i) {
            auto &l = w.layers[i];
            draftKvVolta(peer, peer.t.x, l.otherKv(), peer.t.packed, m, false, i == 0);
            positions<true, true><<<dim3(m, 2), 128, 0, peer.stream>>>(
                peer.t.packed, nullptr, l.knorm, peer.draft.layers[i].cache, peer.t.row, w.capacity, 1);
        }
        GPU(cudaSetDevice(d.device));
        normalize832<false, false><<<m, 832, 0, d.stream>>>(a.proj, w.hiddenNorm, a.x);
        for (int i = 0; i < DraftLayers; ++i) {
            auto &l = w.layers[i];
            draftKvVolta(d, a.x, l.kv(), a.packed, m, false, i == 0);
            positions<true, true>
                <<<dim3(m, 2), 128, 0, d.stream>>>(a.packed, nullptr, l.knorm, l.cache, a.row, w.capacity, 1);
        }
#else
        normalize<><<<m, 512, 0, peer.stream>>>(peer.t.proj, normLocal, peer.t.x);
        for (int i = 0; i < DraftLayers; ++i) {
            auto &l = w.layers[i];
            runDraftKvPrefill(peer, peer.t.x, l.otherKv(), peer.t.packed, m);
            positions<true, true><<<dim3(m, 2), 128, 0, peer.stream>>>(
                peer.t.packed, nullptr, l.knorm, peer.draft.layers[i].cache, peer.t.row, w.capacity, 1);
        }
        GPU(cudaSetDevice(d.device));
        normalize<><<<m, 512, 0, d.stream>>>(a.proj, w.hiddenNorm, a.x);
        for (int i = 0; i < DraftLayers; ++i) {
            auto &l = w.layers[i];
            runDraftKvPrefill(d, a.x, l.kv(), a.packed, m);
            positions<true, true>
                <<<dim3(m, 2), 128, 0, d.stream>>>(a.packed, nullptr, l.knorm, l.cache, a.row, w.capacity, 1);
        }
#endif
        joinPeer(d);
        return;
    }
#endif
    densePair(d, w.features, w.fc, w.otherFc, a.proj, m, H, H * DraftLayers);
#if FASTMUSE_SM == 70
    const bool halfKv1 = m > 1 && m <= TuringSmallRows && d.gg.draft == GGLayout::None;
    if (halfKv1)
        normalize832<false, true><<<m, 832, 0, d.stream>>>(a.proj, w.hiddenNorm, a.x);
    else
        normalize832<false, false><<<m, 832, 0, d.stream>>>(a.proj, w.hiddenNorm, a.x);
    for (auto &l : w.layers) {
        if (halfKv1)
            denseHalf(d, a.x, l.kv(), a.packed, m, DraftKV * 2, H, true);
        else
            dense(d, a.x, l.kv(), a.packed, m, DraftKV * 2, H);
        positions<true>
            <<<dim3(m, 4), 128, 0, d.stream>>>(a.packed, nullptr, l.knorm, l.cache, a.row, w.capacity, 1);
    }
#else
    normalize<><<<m, 512, 0, d.stream>>>(a.proj, w.hiddenNorm, a.x);
    for (auto &l : w.layers) {
        dense(d, a.x, l.kv(), a.packed, m, DraftKV * 2, H);
        positions<true>
            <<<dim3(m, 4), 128, 0, d.stream>>>(a.packed, nullptr, l.knorm, l.cache, a.row, w.capacity, 1);
    }
#endif
}
static void draftFfn(Device &d, DraftLayer &l, int m, bool warm, bool halfIn = false) {
    auto &a = d.t;
#ifdef FASTMUSE_SM75
    if (d.sent) {
#if FASTMUSE_SM == 70
        B *leftX = nullptr, *rightX = nullptr;
        voltaPartnerBuffers(d, leftX, rightX);
        if (leftX && m <= TuringSmallRows) {
            draftFfnVolta4(d, l, m, halfIn);
            return;
        }
        auto &peer = *d.peer;
        forkPeer(d);
        draftGateUpHalf(peer, peerNormBuffer(d), l.otherGate, peer.t.mid + F / 2, a.mid + F / 2, m, halfIn);
        GPU(cudaSetDevice(d.device));
        draftGateUpHalf(d, a.proj, l.gateup, a.mid, peer.t.mid, m, halfIn);
        barrierPeer(d);
        GPU(cudaSetDevice(peer.device));
        draftLinearHalf(peer, peer.t.mid, l.otherDown, a.proj + H / 2, m, H / 2, F, H, m > 1);
        GPU(cudaSetDevice(d.device));
        draftLinearHalf(d, a.mid, l.down, a.proj, m, H / 2, F, H, m > 1);
        joinPeer(d);
        return;
#else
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
#endif
    }
#endif
#if FASTMUSE_SM == 70
    if (!d.peer && d.gg.draft == GGLayout::None) {
        draftGateUpHalf(d, a.proj, l.gateup, a.mid, nullptr, m, halfIn);
        draftLinearHalf(d, a.mid, l.down, a.proj, m, H, F, H, m > 1);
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
#if FASTMUSE_SM == 70
    B *leftX = nullptr, *rightX = nullptr, *leftMid = nullptr, *rightMid = nullptr;
    if (d.sent) {
        voltaPartnerBuffers(d, leftX, rightX);
        voltaPartnerMid(d, leftMid, rightMid);
    }
    const bool voltaHalf = m > 1 && m <= TuringSmallRows && d.gg.draft == GGLayout::None;
#endif
    for (int li = 0; li < DraftLayers; ++li) {
        auto &l = w.layers[li];
        for (int j = 0; j < 2; j++) {
#ifdef FASTMUSE_SM75
            B *peerIn = d.sent ? peerNormBuffer(d) : nullptr;
#else
            B *peerIn = nullptr;
#endif
#if FASTMUSE_SM == 70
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
#else
            normalize<>
                <<<m, 512, 0, stream>>>(a.hidden, j ? l.post : l.pre, l.kernel[j] ? a.x : a.proj, 0, peerIn);
            if (l.kernel[j]) {
                densePair(d, a.x, l.kernel[j], l.otherKernel[j], w.dynamic, m, Dynamic, H, peerIn != nullptr);
                convolve<<<dim3(H / 256, m), 256, 0, stream>>>(a.x, w.dynamic, l.base[j], a.proj, width, 0,
                                                               peerIn);
            }
#endif
            if (!j) {
#ifdef FASTMUSE_SM75
                if (d.sent) {
                    auto &peer = *d.peer;
#if FASTMUSE_SM == 70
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
                        draftLinearHalf(peer, peerIn, l.otherQkv, peer.t.packed, m, DraftQKV / 2, H,
                                        DraftQKV / 2, voltaHalf);
                        positions<false, true><<<dim3(m, 6), 128, 0, peer.stream>>>(
                            peer.t.packed, l.qnorm, l.knorm, nullptr, w.anchors, w.capacity, width);
                        runDraftAttentionVolta<true>(peer, peer.t.packed, peer.draft.layers[li].cache,
                                                     w.anchors, w.capacity, width, m, peer.t.mid + Q / 2,
                                                     peer.t.partial, a.attention + Q / 2, nullptr, nullptr,
                                                     voltaHalf);
                        GPU(cudaSetDevice(d.device));
                        draftLinearHalf(d, a.proj, l.qkv, a.packed, m, DraftQKV / 2, H, DraftQKV / 2,
                                        voltaHalf);
                        positions<false, true><<<dim3(m, 6), 128, 0, stream>>>(
                            a.packed, l.qnorm, l.knorm, nullptr, w.anchors, w.capacity, width);
                        runDraftAttentionVolta<true>(d, a.packed, l.cache, w.anchors, w.capacity, width, m,
                                                     a.attention, a.partial, peer.t.mid, nullptr, nullptr,
                                                     voltaHalf);
                        barrierPeer(d);
                        GPU(cudaSetDevice(peer.device));
                        draftLinearHalf(peer, peer.t.mid, l.otherO, a.proj + H / 2, m, H / 2, Q, H, voltaHalf);
                        GPU(cudaSetDevice(d.device));
                        draftLinearHalf(d, a.attention, l.o, a.proj, m, H / 2, Q, H, voltaHalf);
                        joinPeer(d);
                    }
#else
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
#endif
                } else
#endif
                {
#if FASTMUSE_SM == 70
                    if (voltaHalf)
                        denseHalf(d, a.proj, l.qkv, a.packed, m, DraftQKV, H, true);
                    else
                        densePair(d, a.proj, l.qkv, l.otherQkv, a.packed, m, DraftQKV, H);
#else
                    densePair(d, a.proj, l.qkv, l.otherQkv, a.packed, m, DraftQKV, H);
#endif
                    positions<false><<<dim3(m, 12), 128, 0, stream>>>(a.packed, l.qnorm, l.knorm, nullptr,
                                                                      w.anchors, w.capacity, width);
#ifdef FASTMUSE_SM75
#if FASTMUSE_SM == 70
                    runDraftAttentionVolta<false>(d, a.packed, l.cache, w.anchors, w.capacity, width, m,
                                                  a.attention, a.partial, nullptr, nullptr, nullptr, voltaHalf);
#else
                    if (m <= 16) {
                        draftGrouped<4, false, 16><<<dim3(8 * m, 4), 256, 0, stream>>>(
                            a.packed, l.cache, w.anchors, w.capacity, width, a.attention, a.partial);
                        draftMerge<4><<<32 * m, 128, 0, stream>>>(a.partial, a.attention);
                    } else {
                        draftGrouped<1, false, 16><<<8 * m, 256, 0, stream>>>(
                            a.packed, l.cache, w.anchors, w.capacity, width, a.attention, nullptr);
                    }
#endif
#else
                    draftAttention<<<dim3(32, m), 128, 0, stream>>>(a.packed, l.cache, w.anchors, w.capacity,
                                                                    width, a.attention);
#endif
#if FASTMUSE_SM == 70
                    if (voltaHalf)
                        denseHalf(d, a.attention, l.o, a.proj, m, H, Q, true);
                    else
                        densePair(d, a.attention, l.o, l.otherO, a.proj, m, H, Q);
#else
                    densePair(d, a.attention, l.o, l.otherO, a.proj, m, H, Q);
#endif
                }
            } else {
#if FASTMUSE_SM == 70
                draftFfn(d, l, m, false, voltaHalf);
#else
                draftFfn(d, l, m, false);
#endif
            }
#if FASTMUSE_SM == 70
            if (l.kernel[j])
                convolveVec<false>
                    <<<dim3(13, m), 64, 0, stream>>>(a.proj, w.dynamic, l.base[j], a.hidden, width, 1);
            else
                residualVec<<<(m * H / 8 + 255) / 256, 256, 0, stream>>>(a.hidden, a.proj, m * H / 8);
#else
            if (l.kernel[j])
                convolve<<<dim3(H / 256, m), 256, 0, stream>>>(a.proj, w.dynamic, l.base[j], a.hidden, width,
                                                               1);
            else
                residual<<<m * H / 256, 256, 0, stream>>>(a.hidden, a.proj, m * H);
#endif
        }
    }
    int n = m - batch;
#ifdef FASTMUSE_SM75
    if (d.sent) {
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
                                               width);
        return;
    }
#endif
#if FASTMUSE_SM == 70
    const bool halfOut1 = n > 1 && d.gg.draft == GGLayout::None;
    if (halfOut1) {
        normalize832<true, true><<<n, 832, 0, stream>>>(a.hidden, w.norm, a.selected, width);
        if (w.selector)
            denseHalf(d, a.selected, w.selector, w.projection, n, Rank, H, true);
        denseHalf(d, a.selected, d.model.head, a.scores, n, Vocab, H, true);
    } else {
        normalize832<true, false><<<n, 832, 0, stream>>>(a.hidden, w.norm, a.selected, width);
        if (w.selector)
            dense(d, a.selected, w.selector, w.projection, n, Rank, H);
        dense(d, a.selected, d.model.head, a.scores, n, Vocab, H);
    }
#else
    normalize<true><<<n, 512, 0, stream>>>(a.hidden, w.norm, a.selected, width);
    if (w.selector)
        dense(d, a.selected, w.selector, w.projection, n, Rank, H);
    dense(d, a.selected, d.model.head, a.scores, n, Vocab, H);
#endif
#ifdef FASTMUSE_SM75
    rankTile<Top, Tile, false><<<dim3(Tiles, n), 256, 0, stream>>>(a.scores, nullptr, nullptr, w.tiles);
#else
    top<<<dim3(Tiles, n), 256, 0, stream>>>(a.scores, w.tiles);
#endif
    mergeTop<Tiles, Top, true><<<dim3(1, n), 256, 0, stream>>>(w.tiles, w.candidates, w.logits);
    selectDraft<<<batch, 512, 0, stream>>>(w.pred, w.succ, w.projection, w.candidates, w.anchors, a.row, width);
}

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
    }
#endif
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
            for (int li = 0; li < DraftLayers; ++li) {
                auto &l = w.layers[li];
#if FASTMUSE_SM == 70
                draftKvVolta(peer, smallRows ? peerNormBuffer(d) : peer.t.x, l.otherKv(), peer.t.packed, n,
                             n > 1 && smallRows, !smallRows && li == 0);
#else
                if (smallRows)
                    draftLinear(peer, peerNormBuffer(d), l.otherKv(), peer.t.packed, n, DraftKV, H, DraftKV);
                else
                    runDraftKvPrefill(peer, peer.t.x, l.otherKv(), peer.t.packed, n);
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
                    runDraftKvPrefill(d, t.x, l.kv(), t.packed, n);
#endif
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
