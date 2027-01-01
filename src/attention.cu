#include "device.cuh"
#include "tree.h"
#include <cuda_fp8.h>
#if FASTMUSE_SM == 70
#include <mma.h>
#include <type_traits>
#endif

namespace fastmuse {
// Match the trained fractional Q4 round trip on global K and V. Each
// half warp contains one 32-element group, before the cache layout cast.
__device__ __forceinline__ __nv_bfloat162 fqCachePair(__nv_bfloat162 x) {
    float2 p = __bfloat1622float2(x);
    float lo = fminf(p.x, p.y), hi = fmaxf(p.x, p.y);
#pragma unroll
    for (int n = 8; n; n >>= 1) {
        lo = fminf(lo, __shfl_xor_sync(0xffffffff, lo, n));
        hi = fmaxf(hi, __shfl_xor_sync(0xffffffff, hi, n));
    }
    float span = hi > lo ? hi - lo : fabsf(hi);
    float scale = float(__float2half_rn(fmaxf(__fdiv_rn(span, 15.f), 0x1p-24f)));
    float offset = float(__float2half_rn(__fdiv_rn(lo, scale)));
    auto convert = [&](float a) {
        float code = fminf(15.f, fmaxf(0.f, rintf(__fdiv_rn(a, scale) - offset)));
        return (code + offset) * scale;
    };
    return __floats2bfloat162_rn(convert(p.x), convert(p.y));
}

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

template <int Heads, bool Prefill = false, bool SkipV = false, bool Receive = false, bool RemoteQK = false, bool Fractional = false>
__global__ void scatterQkv(B *packed, B *k, B *v, const Row *rows, int cap, bool rotary,
                           const float *raw = nullptr, B *tail = nullptr, uint64_t *values = nullptr,
                           uint64_t *mail = nullptr) {
    int r = blockIdx.x, head = blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    constexpr int inputs = (Prefill || Receive) ? 34 : (SkipV ? 17 : 18);
    if (head >= inputs * Heads)
        return;
    const Row row = rows[r];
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
        auto value = __float22half2_rn(__bfloat1622float2(pair));
        return *reinterpret_cast<Pair *>(&value);
    };
    // Only a partial tile at the end needs a separate padded allocation.
    int token = row.pos % ((cap + 15) & ~15);
    size_t tile = (size_t(row.slot) * cap + (token & ~15)) * Heads * D + (head % Heads) * 16 * D;
    if (token >= (cap & ~15)) {
        k = tail + size_t(row.slot) * 2 * Heads * 16 * D;
        v = k + Heads * 16 * D;
        tile = (head % Heads) * 16 * D;
    }
    // The last 17 warps take one V head and 16 gate heads from the partner
    // while the first 17 normalize Q and K. V goes straight to its KV tile.
    if constexpr (Receive) {
        static_assert(Heads == 1 && !Prefill);
        if (head >= 17) {
            int idx = (head - 17) * 32 + lane;
            auto *value = values + size_t(r) * (17 * 32) + idx;
            uint64_t raw4 = RemoteQK ? *value : takeWord(value);
            if (head == 17) {
                auto *dst = reinterpret_cast<__half *>(v + tile + (token & 15) + lane * 4 * 16);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    dst[i * 16] = __float2half(float(reinterpret_cast<const B *>(&raw4)[i]));
            } else {
                reinterpret_cast<uint64_t *>(packed + size_t(r) * (17 * 2 * D) + 17 * D)[idx] = raw4;
            }
            return;
        }
    }
    if (head >= 17 * Heads) {
        B *dst = v + tile + (token & 15) + lane * 32;
        Pair a = operand(Fractional ? fqCachePair(read(0)) : read(0));
        Pair b = operand(Fractional ? fqCachePair(read(32)) : read(32));
        dst[0] = a.x;
        dst[16] = a.y;
        dst[64 * 16] = b.x;
        dst[65 * 16] = b.y;
        return;
    }
    if constexpr (RemoteQK) {
        // Receive coalesced words before the lane layout changes for RoPE.
        static_assert(Receive && Heads == 1);
        int i = r * (Packed / 8) + head * 32 + lane;
        reinterpret_cast<uint64_t *>(packed)[i] = takeWord(mail + i);
        __syncwarp();
    }
    float2 a = __bfloat1622float2(read(0)), b = __bfloat1622float2(read(32));
    float l = a.x * a.x + a.y * a.y, h = b.x * b.x + b.y * b.y;
    for (int d = 16; d; d >>= 1) {
        l += __shfl_down_sync(0xffffffff, l, d);
        h += __shfl_down_sync(0xffffffff, h, d);
    }
    float scale = rsqrtf(__shfl_sync(0xffffffff, l + h, 0) / 128.f + 1.e-5f);
    float w = head < 16 * Heads ? 3.87f : 1.f;
    Pair left = voltaRoundBF2(a.x * scale * w, a.y * scale * w);
    Pair right = voltaRoundBF2(b.x * scale * w, b.y * scale * w);
    if (rotary) {
        auto rotate = [&](B &lo, B &hi, int d) {
            float angle = float(row.pos) * kRopeInvFreq70[d];
            float s, c;
            __sincosf(angle, &s, &c);
            float x = float(lo), y = float(hi);
            lo = B(x * c - y * s);
            hi = B(__fmaf_rn(x, s, __fmul_rn(y, c)));
        };
        rotate(left.x, right.x, 2 * lane);
        rotate(left.y, right.y, 2 * lane + 1);
    }
    if (head >= 16 * Heads) {
        auto *dst = reinterpret_cast<Pair *>(k + tile + (lane / 8) * 256 + (token & 15) * 16) + (lane & 7);
        dst[0] = operand(Fractional ? fqCachePair(left) : left);
        dst[64 * 8] = operand(Fractional ? fqCachePair(right) : right);
        return;
    }
    Pair *dst = src;
    dst[0] = operand(left);
    dst[32] = operand(right);
}
// 16-row coalesced SM70 prefill QKV scatter: computes RoPE sin/cos once per row (17x fewer
// __sincosf ops) and transposes V in 4 KB shared memory for coalesced 16B uint4 tile stores
// (eliminating 16x V write amplification). Bit-exact vs scatterQkv with runtime alignment guard.
template <int Heads>
__global__ void scatterQkvPrefill16(B *packed, B *k, B *v, const Row *rows, int cap, int m, bool rotary,
                                    B *tail) {
    using Pair = __nv_bfloat162;
    const int r0 = blockIdx.x * 16;
    const int kv = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int rowStride = 17 * 2 * D * Heads;
    const int padded = (cap + 15) & ~15;
    const int capMask = cap & ~15;

    auto operand = [](Pair pair) {
        auto value = __float22half2_rn(__bfloat1622float2(pair));
        return *reinterpret_cast<Pair *>(&value);
    };

    __shared__ float sCos[16][64];
    __shared__ float sSin[16][64];
    __shared__ uint16_t sV[16][128];

    if (rotary) {
        for (int idx = tid; idx < 16 * 64; idx += 256) {
            int rr = idx >> 6, d = idx & 63;
            int pos = rows[r0 + rr].pos;
            float s, c;
            __sincosf(float(pos) * kRopeInvFreq70[d], &s, &c);
            sSin[rr][d] = s;
            sCos[rr][d] = c;
        }
        __syncthreads();
    }

    auto normRopeHead = [&](Pair *src, int rr, float w, Pair &outL, Pair &outR) {
        float2 a = __bfloat1622float2(src[0]), b = __bfloat1622float2(src[32]);
        float l = a.x * a.x + a.y * a.y, h = b.x * b.x + b.y * b.y;
#pragma unroll
        for (int d = 16; d; d >>= 1) {
            l += __shfl_down_sync(0xffffffffu, l, d);
            h += __shfl_down_sync(0xffffffffu, h, d);
        }
        float scale = rsqrtf(__shfl_sync(0xffffffffu, l + h, 0) / 128.f + 1.e-5f);
        Pair left = __floats2bfloat162_rn(a.x * scale * w, a.y * scale * w);
        Pair right = __floats2bfloat162_rn(b.x * scale * w, b.y * scale * w);
        if (rotary) {
            auto rot = [&](B &lo, B &hi, int d) {
                float s = sSin[rr][d], c = sCos[rr][d];
                float x = float(lo), y = float(hi);
                lo = B(x * c - y * s);
                hi = B(__fmaf_rn(x, s, __fmul_rn(y, c)));
            };
            rot(left.x, right.x, 2 * lane);
            rot(left.y, right.y, 2 * lane + 1);
        }
        outL = operand(left);
        outR = operand(right);
    };

    // 1. 16 Q heads x 16 rows = 256 heads -> 8 warps do 32 heads each.
    for (int item = warp; item < 256; item += 8) {
        int rr = item >> 4, qh = item & 15;
        int head = kv * 16 + qh;
        Pair *src = reinterpret_cast<Pair *>(packed + size_t(r0 + rr) * rowStride + head * D) + lane;
        Pair outL, outR;
        normRopeHead(src, rr, 3.87f, outL, outR);
        src[0] = outL;
        src[32] = outR;
    }

    const Row rFirst = rows[r0];
    const Row rLast = rows[r0 + 15];
    const int tok0 = rFirst.pos % padded;
    const bool aligned = (tok0 & 15) == 0 && rLast.slot == rFirst.slot && rLast.pos == rFirst.pos + 15 &&
                         (!tail || tok0 < capMask);

    // 2. K head (16 rows)
    if (aligned) {
        size_t tileBase = (size_t(rFirst.slot) * cap + tok0) * Heads * D + kv * 16 * D;
        for (int rr = warp; rr < 16; rr += 8) {
            int head = 16 * Heads + kv;
            Pair *src = reinterpret_cast<Pair *>(packed + size_t(r0 + rr) * rowStride + head * D) + lane;
            Pair outL, outR;
            normRopeHead(src, rr, 1.f, outL, outR);
            auto *dst = reinterpret_cast<Pair *>(k + tileBase + (lane / 8) * 256 + rr * 16) + (lane & 7);
            dst[0] = outL;
            dst[64 * 8] = outR;
        }
        // 3. V head (16 rows) -> transpose in sV[16][128] -> coalesced 16B uint4 stores!
        for (int rr = warp; rr < 16; rr += 8) {
            int head = 17 * Heads + kv;
            Pair *src = reinterpret_cast<Pair *>(packed + size_t(r0 + rr) * rowStride + head * D) + lane;
            Pair a = operand(src[0]), b = operand(src[32]);
            reinterpret_cast<Pair *>(&sV[rr][0])[lane] = a;
            reinterpret_cast<Pair *>(&sV[rr][0])[lane + 32] = b;
        }
        __syncthreads();
        int d = tid >> 1;
        int half8 = tid & 1;
        uint16_t tmp[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            tmp[j] = sV[half8 * 8 + j][d];
        reinterpret_cast<uint4 *>(v + tileBase + d * 16)[half8] = *reinterpret_cast<const uint4 *>(tmp);
    } else {
        for (int rr = warp; rr < 16; rr += 8) {
            Row row = rows[r0 + rr];
            int token = row.pos % padded;
            B *kd = k, *vd = v;
            size_t tile = (size_t(row.slot) * cap + (token & ~15)) * Heads * D + kv * 16 * D;
            if (tail && token >= capMask) {
                kd = tail + size_t(row.slot) * 2 * Heads * 16 * D;
                vd = kd + Heads * 16 * D;
                tile = kv * 16 * D;
            }
            int kHead = 16 * Heads + kv;
            Pair *kSrc = reinterpret_cast<Pair *>(packed + size_t(r0 + rr) * rowStride + kHead * D) + lane;
            Pair outL, outR;
            normRopeHead(kSrc, rr, 1.f, outL, outR);
            auto *kDst =
                reinterpret_cast<Pair *>(kd + tile + (lane / 8) * 256 + (token & 15) * 16) + (lane & 7);
            kDst[0] = outL;
            kDst[64 * 8] = outR;

            int vHead = 17 * Heads + kv;
            Pair *vSrc = reinterpret_cast<Pair *>(packed + size_t(r0 + rr) * rowStride + vHead * D) + lane;
            Pair va = operand(vSrc[0]), vb = operand(vSrc[32]);
            B *vDst = vd + tile + (token & 15) + lane * 32;
            vDst[0] = va.x;
            vDst[16] = va.y;
            vDst[64 * 16] = vb.x;
            vDst[65 * 16] = vb.y;
        }
    }
}
template <int Heads>
static void runAttention(Device &d, Layer &l, int m, bool local, B *output, B *mirror = nullptr,
                         const float *raw = nullptr) {
    auto &a = d.t;
    auto *k = l.cache, *v = k + size_t(d.batch) * l.cap * (Heads * D);
    B *tail = nullptr;
    if (l.cap & 15)
        tail = voltaTail(d, l, Heads);
    if (d.fqTarget && !local)
        scatterQkv<Heads, false, false, false, false, true>
            <<<dim3(m, (18 * Heads + 3) / 4), 128, 0, d.stream>>>(a.packed, k, v, a.row, l.cap, local, nullptr, tail);
    else if (raw)
        scatterQkv<Heads, true><<<dim3(m, (34 * Heads + 3) / 4), 128, 0, d.stream>>>(a.packed, k, v, a.row,
                                                                                     l.cap, local, raw, tail);
    else if (m == 1)
        scatterQkv<Heads>
            <<<dim3(1, 18 * Heads), 32, 0, d.stream>>>(a.packed, k, v, a.row, l.cap, local, nullptr, tail);
    else if (m >= 128 && (m & 15) == 0 && d.batch == 1)
        scatterQkvPrefill16<Heads>
            <<<dim3(m / 16, Heads), 256, 0, d.stream>>>(a.packed, k, v, a.row, l.cap, m, local, tail);
    else
        scatterQkv<Heads><<<dim3(m, (18 * Heads + 3) / 4), 128, 0, d.stream>>>(a.packed, k, v, a.row, l.cap,
                                                                               local, nullptr, tail);
    runVoltaGroup<Heads>(d, l, tail, m, local, output, mirror);
}
// Each device processes four positions, retaining all 16 query heads per
// warp. Both devices scatter the same KV updates, including rejected rows
// that will be overwritten on the next pass.
void verifyVoltaPair(Device &d, Device &aux, Layer &l, uint64_t *values, uint64_t *mail, uint64_t *slots,
                     uint64_t *auxSlots, B *other, B *far) {
    int cap = l.cap;
    B *keys = l.cache, *replica = voltaReplica(d, l);
    int col = d.device * Q / 2;
    bool local = localLayer(&l - d.model.layer);
    scatterQkv<1, false, false, true><<<dim3(8, 9), 128, 0, d.stream>>>(
        d.t.packed, keys, keys + cap * D, d.t.row, cap, local, nullptr, nullptr, values);
    auto run = [&](Device &rank, B *k, uint64_t *send, uint64_t *take, int base) {
        auto &a = rank.t;
        // Two four-warp CTAs per SM reuse KV tiles across the four rows.
        constexpr int sk = 160;
        size_t bytes = 0;
        float *partial = voltaPrefillScratch(rank, bytes);
        require(partial && bytes >= size_t(sk) * 8 * 16 * (D + 2) * sizeof(float),
                "Missing paired attention scratch");
        auto *st = reinterpret_cast<float2 *>(partial + sk * 8 * 16 * D);
        B *out = a.mid + col;
        B *mirror = reinterpret_cast<B *>(send) + col;
        VoltaHalfReceive recv{take, a.mid, col ? 0 : Q / 16, base};
        int blocks = 4 * 16 + recv.blocks(8, 256);
        if (local) {
            auto *q = a.packed + base * (Packed / 2);
            auto *r = a.row + base;
            int off = base * Q;
            constexpr int splits = Window / 64 + 1;
            voltaGroup<1, true><<<dim3(4, splits), 32, 0, rank.stream>>>(
                q, k, k + cap * D, nullptr, r, cap, out + off, mirror + off, partial, st, 4, true, splits, 4,
                other + off, far + off, true);
            voltaMerge<1, 8, 64><<<blocks, 256, 0, rank.stream>>>(q, out + off, mirror + off, partial, st, r, 4,
                                                                  true, splits, 4, other + off, far + off, true,
                                                                  true, recv);
            return;
        }
        voltaPrefillMR<1, 4, 2, 1, true, true><<<dim3(1, sk), 128, 16384, rank.stream>>>(
            a.packed, Packed / 2, a.packed + 18 * D, Packed / 2, k, k + cap * D, a.row, cap, out, mirror,
            partial, st, 8, false, other, far, true, sk, base);
        voltaVerifyMerge<1, 8, sk, 2><<<blocks, 256, 0, rank.stream>>>(
            a.packed, out, mirror, partial, st, a.row, 8, sk, other, far, true, true, recv);
    };
    run(d, keys, auxSlots, slots, 4);
    GPU(cudaSetDevice(aux.device));
    scatterQkv<1, false, false, true, true>
        <<<dim3(8, 9), 128, 0, aux.stream>>>(aux.t.packed, replica, replica + cap * D, aux.t.row, cap, local,
                                             nullptr, nullptr, reinterpret_cast<uint64_t *>(aux.t.proj), mail);
    run(aux, replica, slots, auxSlots, 0);
    GPU(cudaSetDevice(d.device));
}

void attendVoltaReady(Device &d, Layer &l, bool local, B *out, B *mirror, cudaEvent_t ready, B *remote0,
                      B *remote1, uint64_t *values) {
    auto &a = d.t;
    auto *k = l.cache;
    auto *v = k + size_t(d.batch) * l.cap * D;
    B *tail = l.cap & 15 ? voltaTail(d, l, 1) : nullptr;
    if (values) {
        scatterQkv<1, false, false, true>
            <<<dim3(1, 9), 128, 0, d.stream>>>(a.packed, k, v, a.row, l.cap, local, nullptr, tail, values);
    } else {
        // The partner GEMV writes V and gates. Only Q and K are local dependencies.
        scatterQkv<1, false, true>
            <<<dim3(1, 5), 128, 0, d.stream>>>(a.packed, k, v, a.row, l.cap, local, nullptr, tail);
        GPU(cudaStreamWaitEvent(d.stream, ready, 0));
    }
    runVoltaGroup<1>(d, l, tail, 1, local, out, mirror, remote0, remote1);
}
void attendVoltaPush(Device &d, Layer &l, int m, bool local, B *out, B *mirror, B *remote0, B *remote1,
                     uint64_t *values, uint64_t *receive) {
    auto &a = d.t;
    auto *k = l.cache;
    auto *v = k + size_t(d.batch) * l.cap * D;
    B *tail = l.cap & 15 ? voltaTail(d, l, 1) : nullptr;
    if (values)
        scatterQkv<1, false, false, true>
            <<<dim3(m, 9), 128, 0, d.stream>>>(a.packed, k, v, a.row, l.cap, local, nullptr, tail, values);
    else
        scatterQkv<1><<<dim3(m, 5), 128, 0, d.stream>>>(a.packed, k, v, a.row, l.cap, local, nullptr, tail);
    runVoltaGroup<1>(d, l, tail, m, local, out, mirror, remote0, remote1, true,
                     {receive, a.mid, out == a.mid ? Q / 16 : 0});
}
void attend(Device &d, Layer &l, int m, bool local, AttentionBatch) {
    runAttention<2>(d, l, m, local, d.t.attention);
}
void initAttentionTuring() {
    initVoltaAttention<1>();
    initVoltaAttention<2>();
    cudaFuncAttributes attr;
    GPU(cudaFuncGetAttributes(&attr, scatterQkv<1, false, false, true>));
    GPU(cudaFuncGetAttributes(&attr, scatterQkv<1, false, true>));
}
void attendShard(Device &d, Layer &l, int m, bool local, B *output, B *mirror, const float *raw) {
    runAttention<1>(d, l, m, local, output, mirror, raw);
}
#else
#ifdef FASTMUSE_FLASHINFER
template <typename Cache>
void flashPrefill(B *packed, Cache *k, Cache *v, float *tmp, int rows, int keys, int heads, bool local,
                  cudaStream_t);

// Use the same gate, rounding and optional per-head FP8 packing as groupedAttention.
template <int Heads, bool Quant>
__global__ void finishPrefill(const B *packed, const float *tmp, B *out, B *mirror, uint8_t *quant,
                              float *scales, int rows) {
    const int warp = blockIdx.x * 4 + threadIdx.x / 32;
    const int idx = warp * 32 + threadIdx.x % 32;
    const auto *src = reinterpret_cast<const __nv_bfloat162 *>(tmp);
    float2 a = __bfloat1622float2(src[2 * idx]), b = __bfloat1622float2(src[2 * idx + 1]);
    float4 val = make_float4(a.x, a.y, b.x, b.y);
    constexpr int qHeads = Heads * 16;
    storeHead<Quant>(packed, out, mirror, quant, scales, Heads * (Packed / 2), Heads * (Q / 2 + KV), 0, Q / D,
                     rows, warp / qHeads, warp % qHeads, val, 1.f);
}

// Both layouts must use the same attention reduction, even across a ring wrap.
// Only gather the visible window. The FFN scratch is idle until after attention.
static_assert((Window - 1 + AttentionPrefillMin) * 2 * KV <= AttentionPrefillMin * F);
template <int Channels>
__global__ void gatherWindow(const uint4 *k, const uint4 *v, uint4 *dst, int first, int count, int cap) {
    constexpr int stride = Channels * sizeof(B) / sizeof(uint4);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count * stride) {
        int src = first * stride + i;
        if (src >= cap * stride)
            src -= cap * stride;
        dst[i] = k[src];
        dst[count * stride + i] = v[src];
    }
}

template <int Heads, typename Cache>
static void contiguousPrefill(Device &d, Layer &l, Cache *k, Cache *v, int m, bool local, const Row &first,
                              B *output, B *mirror) {
    constexpr int channels = Heads * D;
    int begin = local ? std::max(0, first.pos - Window + 1) : 0;
    int count = first.pos + m - begin, offset = begin % l.cap;
    size_t base = size_t(first.slot) * l.cap * channels;
    auto &a = d.t;
    // The 257-row warmup starts at position zero, so explicitly exercise the
    // gather there before the runtime seals CUDA's lazy kernel initialization.
    if (sizeof(Cache) == sizeof(B) && local && (offset + count > l.cap || (m == AttentionPrefillMin && !sealed()))) {
        int vectors = count * channels * sizeof(B) / sizeof(uint4);
        gatherWindow<channels><<<(vectors + 255) / 256, 256, 0, d.stream>>>(
            reinterpret_cast<const uint4 *>(k + base), reinterpret_cast<const uint4 *>(v + base),
            reinterpret_cast<uint4 *>(a.mid), offset, count, l.cap);
        k = reinterpret_cast<Cache *>(a.mid);
        v = k + count * channels;
    } else {
        k += base + offset * channels;
        v += base + offset * channels;
    }
    // No split-KV. The existing partial workspace holds at least Q floats per row.
    flashPrefill(a.packed, k, v, a.partial, m, count, Heads, local, d.stream);
    int blocks = m * Heads * 4;
    if (packActivation(d, m))
        finishPrefill<Heads, true>
            <<<blocks, 128, 0, d.stream>>>(a.packed, a.partial, nullptr, nullptr, a.quant, a.scales, m);
    else
        finishPrefill<Heads, false>
            <<<blocks, 128, 0, d.stream>>>(a.packed, a.partial, output, mirror, nullptr, nullptr, m);
}
#endif

template <int Heads, typename Cache>
__global__ void scatterQkv(B *packed, Cache *k, Cache *v, const Row *rows, int cap, bool rotary, bool fq) {
    int r = blockIdx.x, head = blockIdx.y * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (head >= 18 * Heads)
        return;
    const Row row = rows[r];
    const auto offset =
        (size_t(row.slot) * cap + tree::location(row, row.pos) % cap) * (Heads * D) + (head % Heads) * D;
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
            if (fq) {
                left = fqCachePair(left);
                right = fqCachePair(right);
            }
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
    auto *k = reinterpret_cast<Cache *>(l.cache), *v = k + size_t(d.batch) * l.cap * (Heads * D);
    scatterQkv<Heads><<<dim3(m, (18 * Heads + 3) / 4), 128, 0, d.stream>>>(a.packed, k, v, a.row, l.cap, local, d.fqTarget && !local);
#ifdef FASTMUSE_SM75
    constexpr bool fp8 = sizeof(Cache) == 1;
    // A short append to a long prefix would launch only ceil(m/4) blocks
    // per KV head. Reuse the verifier's split-KV reduction for a single run.
    // All verification requests have the same width. Choose their reduction
    // depth independently of the number of requests sharing this launch.
    const int rowWidth = !batch.prompt && batch.width >= 4 && batch.width % 4 == 0 ? batch.width : m;
    const int pairs = rowWidth * Heads;
    const bool halfOutput = Heads == 1 ? !d.w8a8 && !d.fqTarget && d.gg.target != GGLayout::Native : d.nvTarget;
    const bool splitPrompt = fp8 && batch.prompt && batch.runs <= 1 && q8GroupOffset < 0 &&
                             a.blasSpace && m >= 4 && pairs <= 256 && batch.prompt[0].pos >= 16384;
    // A CTA shares KV across four queries. Bound the tail of every
    // unaligned request without copying or padding any rows.
    if (!splitPrompt && batch.prompt && q8GroupOffset < 0 && m >= AttentionPrefillMin) {
        auto launch = [&](int start, int n, int spans) {
            const dim3 blocks((n + 3) / 4, Heads, spans);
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
        if (longest >= AttentionPrefillMin &&
            (fp8 || Heads == 2 || d.fqTarget || d.gg.target == GGLayout::Native ||
             (m >= 384 && maxEnd > Window))) {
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
    if (batch.prompt && batch.runs <= 1 && m >= AttentionPrefillMin) {
        // On Ampere one KV head per rank fits the grouped kernel well. It
        // writes the gate and peer shard directly. Warmup has no runs,
        // so it still primes both FlashInfer output formats for long KV.
        constexpr bool grouped =
            Heads == 1 && (FASTMUSE_SM == 80 || FASTMUSE_SM == 86) && sizeof(Cache) == sizeof(B);
        bool bounded = local || batch.prompt->pos + m <= 4096;
        // Use the same prefill reduction on one and two GPUs for W4A8.
        if (d.fqTarget || !grouped || !bounded || !batch.runs)
            return contiguousPrefill<Heads>(d, l, k, v, m, local, *batch.prompt, output, mirror);
    }
#endif
    int splits = m <= 4 ? 8 : m <= 16 ? 4 : m <= 32 ? 2 : 1;
    float *scratch = a.partial;
#if FASTMUSE_SM >= 80
    // Use the same KV partitioning for a decode row and its verification
    // tree. At 16 slots the widest graph has 128 rows and fits in BLAS scratch.
    constexpr int verifyRows = 128;
    static_assert(verifyAttentionBytes(verifyRows) <= BlasBytes);
    const bool small = Heads == 1 && shortVerification(d, m, batch);
    if (((d.gg.target != GGLayout::None || d.fqTarget || d.nvTarget || m < Fp8PackMin || small) && m <= verifyRows) ||
        (batch.decode && ampereFp8(d))) {
        splits = 8;
        if (m * splits > 64)
            scratch = static_cast<float *>(a.blasSpace);
    }
#endif
#ifdef FASTMUSE_SM75
    const bool splitShard = Heads == 1 && (d.gg.target != GGLayout::None || d.nvTarget);
    if (splitShard && m <= 8)
        splits = m <= 4 ? 16 : 8;
    if (m == 1 && l.cap > Window / 2)
        splits = Heads == 1 && !local && l.cap > 4 * Window ? 32 : 16;
    // Four queries from the same request share one KV tile. Keep very small
    // groups on the warp-reduced kernel, particularly in the sliding window.
    const bool longKv = !local && l.cap > 4 * Window;
    const bool wideSplit = fp8 && pairs == 4 && l.cap >= 131072;
    const bool verify = batch.width >= 4 && batch.width % 4 == 0 && a.blasSpace && q8GroupOffset < 0 &&
                        (m <= 64 || ((d.nvTarget || (Heads == 1 && blockFp8(d))) && m * Heads <= 512)) &&
                        (pairs > 16 || (!local && pairs >= 12) || (longKv && pairs >= 8) || wideSplit);
    // The idle BLAS workspace covers 1024 (row, KV head, partition) triples.
    static_assert(1024 * 16 * (D + 2) * sizeof(float) <= BlasBytes);
    const bool fixedFq = d.fqTarget && m <= 64;
    const bool splitTiles = !fixedFq && (verify || splitPrompt);
    if (fixedFq) {
        // Match the decode reduction order when verifying draft tokens.
        static_assert(size_t(1024) * 32 * (D + 2) * sizeof(float) <= BlasBytes);
        splits = 16;
        if (m * splits > 64)
            scratch = static_cast<float *>(a.blasSpace);
    } else if (splitTiles) {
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
    } else if (longKv && a.blasSpace && m * Heads <= 16) {
        // Ordinary decode and short verification widths otherwise launch as
        // few as 16 CTAs. Keep the graph fixed, cap active work at run time.
        splits = pairs <= 2 ? 64 : pairs <= 4 ? 32 : 16;
        scratch = static_cast<float *>(a.blasSpace);
    }
#endif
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
                const float scale = 1.f / sqrtf(128.f);
                if (local) {
                    int blocks = ((m + 127) / 128) * 64;
                    groupedAttentionPrefill2<true><<<blocks, 128, 0, d.stream>>>(
                        a.packed, k, v, a.row, l.cap, output, mirror, m, Window - 1, scale, halfOutput);
                } else {
                    groupedAttentionPrefill2<false><<<(m + 1) / 2, 128, 0, d.stream>>>(
                        a.packed, k, v, a.row, l.cap, output, mirror, m, -1, scale, halfOutput);
                }
                return;
            }
        }
    }
    auto runGrouped = [&](auto halfOut, int start, int rows) {
        auto *packed = a.packed + start * Heads * (Packed / 2);
        auto *out = output + start * Q;
        auto *peerOut = mirror ? mirror + start * Q : nullptr;
        auto *stats = reinterpret_cast<float2 *>(scratch + size_t(rows) * Heads * 16 * splits * D);
        constexpr bool HalfOut = decltype(halfOut)::value;
        if (splitTiles) {
            dim3 grid((rows + 3) / 4, Heads, splits);
            if (!fp8 && local)
                prefillTuring<true, Heads, false, true><<<grid, 128, 0, d.stream>>>(
                    packed, k, v, a.row + start, l.cap, out, peerOut, rows, Window - 1,
                    1.f / sqrtf(float(D)), -1, HalfOut, scratch, stats, rowWidth);
            else
                prefillTuring<false, Heads, false, true><<<grid, 128, 0, d.stream>>>(
                    packed, k, v, a.row + start, l.cap, out, peerOut, rows, -1,
                    1.f / sqrtf(float(D)), -1, HalfOut, scratch, stats, rowWidth);
        } else {
            auto grouped = [&](auto cache) {
                groupedAttention<false, Heads == 1, decltype(cache)::value, decltype(halfOut)::value>
                    <<<dim3(Heads * rows, splits), 128, 0, d.stream>>>(
                        packed, k, v, a.row + start, l.cap, out, nullptr, nullptr, scratch, stats, nullptr, rows, Heads,
                        Heads * (Packed / 2), Heads * (Q / 2 + KV), local ? Window - 1 : -1,
                        1.f / sqrtf(float(D)), splits, peerOut);
            };
            if (splitShard && rows > 1)
                grouped(std::true_type{});
            else
                grouped(std::false_type{});
        }
        if (splits == 1)
            return;
        const int Threads = (rows <= 2 || (Heads == 1 && rows <= 8)) ? 32 : (Heads == 1 && rows <= 16) ? 64 : 128;
        int blocks = Heads * rows * 16 * 32 / Threads;
        if (splits == 128)
            mergeAttention<128, Heads, HalfOut>
                <<<blocks, Threads, 0, d.stream>>>(packed, out, peerOut, scratch, stats, rows);
        else if (splits == 64)
            mergeAttention<64, Heads, HalfOut>
                <<<blocks, Threads, 0, d.stream>>>(packed, out, peerOut, scratch, stats, rows);
        else if (splits == 32)
            mergeAttention<32, Heads, HalfOut>
                <<<blocks, Threads, 0, d.stream>>>(packed, out, peerOut, scratch, stats, rows);
        else if (splits == 16)
            mergeAttention<16, Heads, HalfOut>
                <<<blocks, Threads, 0, d.stream>>>(packed, out, peerOut, scratch, stats, rows);
        else if (splits == 8)
            mergeAttention<8, Heads, HalfOut>
                <<<blocks, Threads, 0, d.stream>>>(packed, out, peerOut, scratch, stats, rows);
        else if (splits == 4)
            mergeAttention<4, Heads, HalfOut>
                <<<blocks, Threads, 0, d.stream>>>(packed, out, peerOut, scratch, stats, rows);
        else
            mergeAttention<2, Heads, HalfOut>
                <<<blocks, Threads, 0, d.stream>>>(packed, out, peerOut, scratch, stats, rows);
    };
    // Large verification batches can need more than the BLAS scratch
    // capacity. Reuse it in whole-request groups without changing splits.
    int step = m;
    if (verify && splitTiles) {
        const int maxRows = int(BlasBytes / (size_t(Heads) * 16 * (D + 2) * sizeof(float) * splits));
        static_assert(size_t(MaxLookahead + 1) * Heads * 16 * (D + 2) * sizeof(float) * 64 <= BlasBytes);
        step = std::min(m, maxRows / rowWidth * rowWidth);
    }
    for (int start = 0; start < m; start += step) {
        const int rows = std::min(m - start, step);
        if (d.nvTarget || (halfOutput && (blockFp8(d) || m > TuringSmallRows)))
            runGrouped(std::true_type{}, start, rows);
        else
            runGrouped(std::false_type{}, start, rows);
    }
#else
    const size_t heads = size_t(m) * (Heads * 16) * splits;
    auto *ml = reinterpret_cast<float2 *>(scratch + heads * D);
    auto *done = reinterpret_cast<int *>(ml + heads);
    // The eight-way path never fuses activation quantization. One warp
    // per head replaces the last-block fence and the counter reset.
    if (splits == 8)
        done = nullptr;
    if (splits > 1 && done)
        GPU(cudaMemsetAsync(done, 0, Heads * m * sizeof(int), d.stream));
    if (!small && packActivation(d, m, batch.decode))
        groupedAttention<true><<<dim3(Heads * m, splits), 128, 0, d.stream>>>(
            a.packed, k, v, a.row, l.cap, nullptr, a.quant, a.scales, scratch, ml, done, m, Heads,
            Heads * (Packed / 2), Heads * (Q / 2 + KV), local ? Window - 1 : -1, 1.f / sqrtf(128.f), splits);
    else
        groupedAttention<false, Heads == 1><<<dim3(Heads * m, splits), 128, 0, d.stream>>>(
            a.packed, k, v, a.row, l.cap, output, nullptr, nullptr, scratch, ml, done, m, Heads,
            Heads * (Packed / 2), Heads * (Q / 2 + KV), local ? Window - 1 : -1, 1.f / sqrtf(128.f), splits,
            mirror);
    if (!done) {
        int threads = m <= 4 ? 32 : 64;
        mergeAttention<8, Heads><<<Heads * m * 16 * 32 / threads, threads, 0, d.stream>>>(
            a.packed, output, mirror, scratch, ml, m);
    }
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
#else
void attendShard(Device &d, Layer &l, int m, bool local, B *output, B *mirror, AttentionBatch batch) {
    dispatchAttention<1>(d, l, m, local, output, mirror, batch);
}
#endif
#endif
} // namespace fastmuse
