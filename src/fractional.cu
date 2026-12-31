#include "device.cuh"
#include <cuda_fp16.h>
#if FASTMUSE_SM == 70
#include <mma.h>
#endif

namespace fastmuse {
namespace fq {
__device__ __forceinline__ float2 params(unsigned bits) {
    return __half22float2(*reinterpret_cast<__half2 *>(&bits));
}
__device__ __forceinline__ unsigned four(unsigned a) {
    unsigned u = (a | (a << 8)) & 0x00ff00ffu;
    return (u | (u << 4)) & 0x0f0f0f0fu;
}
__global__ void pack(const uint16_t *q, const uint16_t *s, const uint16_t *z, FqTile *dst, int groups,
                     bool draft) {
    int row = threadIdx.x / 4, lane = threadIdx.x % 4;
    int g = (blockIdx.y * 16 + row) * groups + blockIdx.x;
    auto &tile = dst[blockIdx.y * groups + blockIdx.x];
    if (!lane)
        tile.params[row] = s[g] | (unsigned(z[g]) << 16);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        auto *a = q + g * 64 + j * 8 + lane;
        auto &w = tile.q[j][threadIdx.x % 32];
        if (draft) {
            auto *p = reinterpret_cast<const uint8_t *>(q + g * 64 + j * 8) + lane;
            unsigned v = (p[0] & 15) | ((p[4] & 15) << 8) | ((p[8] & 15) << 4) | ((p[12] & 15) << 12);
            unsigned u = (p[0] >> 4) | ((p[4] >> 4) << 8) | (p[8] & 240) | ((p[12] & 240) << 8);
            (row < 8 ? w.x : w.y) = v | (u << 16);
        } else
            (row < 8 ? w.x : w.y) = four(a[0]) | (four(a[4]) << 4);
    }
}
__global__ void expand(const unsigned *q, const __half *s, const __half *z, B *dst) {
    int i = blockIdx.x * 256 + threadIdx.x;
    unsigned word = q[i];
    float scale = float(s[i / 32]), offset = float(z[i / 32]);
    uint4 out;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        reinterpret_cast<B *>(&out)[j] = B((float((word >> (4 * j)) & 15u) + offset) * scale);
    reinterpret_cast<uint4 *>(dst)[i] = out;
}
__global__ void embed(const FqTile *w, const Row *rows, B *out, int width,
                      const B *features, int limit) {
    int r = blockIdx.x;
    if (!width && copyFeature(rows[r], out + r * H, features, limit))
        return;
    int id = width ? (r % width ? Mask : rows[r / width].id) : rows[r].id;
    for (int i = threadIdx.x; i < H / 8; i += blockDim.x) {
        const auto &tile = w[(id / 16) * (H / 256) + i / 32];
        int t = i % 4;
        const auto pair = tile.q[i % 32 / 4][id % 8 * 4 + t];
        auto p = params(tile.params[id % 16]);
        unsigned v = id % 16 < 8 ? pair.x : pair.y;
        uint4 x;
#pragma unroll
        for (int j = 0; j < 8; j++)
            reinterpret_cast<B *>(&x)[j] = B((float((v >> (8 * (j % 4) + 4 * (j / 4))) & 15u) + p.y) * p.x);
        auto *dst = reinterpret_cast<uint2 *>(out + r * H) + (i / 4) * 8 + t;
        dst[0] = make_uint2(x.x, x.y);
        dst[4] = make_uint2(x.z, x.w);
    }
}
__device__ __forceinline__ unsigned encode(uint2 a, float scale) {
    unsigned v = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float f = float(reinterpret_cast<B *>(&a)[i]);
        int b = max(-127, min(127, __float2int_rn(__fdiv_rn(f, scale))));
        v |= (unsigned(b) & 255u) << (8 * i);
    }
    return v;
}
// Keep 8 token columns together for each K32 MMA. No target row shares
// a quantization scale with any other row, including speculative branches.
template <int K> __global__ void quant(const B *x, uint2 *out, float2 *stats, int rows) {
    constexpr int G = K / 256, Threads = 512;
    int r = blockIdx.x, lane = threadIdx.x & 31;
    auto *p = reinterpret_cast<const uint2 *>(x + min(r, rows - 1) * K);
    constexpr int I = (G + 15) / 16;
    uint2 a[I], b[I];
    float peak = 0.f;
#pragma unroll
    for (int j = 0; j < I; ++j) {
        int i = threadIdx.x + j * Threads;
        if (i < K / 8) {
            int col = i / 4 * 8 + i % 4;
            a[j] = p[col];
            b[j] = p[col + 4];
#pragma unroll
            for (int t = 0; t < 4; t++) {
                peak = fmaxf(peak, fabsf(float(reinterpret_cast<B *>(&a[j])[t])));
                peak = fmaxf(peak, fabsf(float(reinterpret_cast<B *>(&b[j])[t])));
            }
        }
    }
    __shared__ float red[16];
    for (int i = 16; i; i >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, i));
    if (!lane)
        red[threadIdx.x / 32] = peak;
    __syncthreads();
    peak = red[lane % 16];
    for (int i = 8; i; i >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, i));
    float scale = float(__float2half_rn(fmaxf(__fdiv_rn(peak, 127.f), 0x1p-24f)));
#pragma unroll
    for (int j = 0; j < I; ++j) {
        int g = threadIdx.x / 32 + j * 16;
        if (g < G) {
            unsigned u = encode(a[j], scale), v = encode(b[j], scale);
            int sum = __dp4a(int(u), 0x01010101, __dp4a(int(v), 0x01010101, 0));
            for (int i = 16; i; i >>= 1)
                sum += __shfl_down_sync(0xffffffff, sum, i);
            if (!lane)
                stats[g * gridDim.x + r] = make_float2(scale, float(sum));
            int idx = ((r / 8 * G + g) * 8 + lane / 4) * 32 + (r % 8) * 4 + lane % 4;
            out[idx] = make_uint2(u, v);
            // Keep MMA loads coalesced even when the final token tile is incomplete.
            if (gridDim.x > 1 && r + 1 == gridDim.x)
                for (int i = 1; i < 8 - r % 8; ++i)
                    out[idx + i * 4] = make_uint2(0, 0);
        }
    }
}
#if FASTMUSE_SM >= 75
__device__ __forceinline__ void dot(int4 &c, uint2 w, uint2 x) {
    constexpr unsigned mask = 0x0f0f0f0fu;
    unsigned a = w.x & mask, b = w.y & mask, d = (w.x >> 4) & mask, e = (w.y >> 4) & mask;
#if FASTMUSE_SM >= 80
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(c.x), "+r"(c.y), "+r"(c.z), "+r"(c.w)
        : "r"(a), "r"(b), "r"(d), "r"(e), "r"(x.x), "r"(x.y));
#else
    auto mma = [](int &i, int &j, unsigned v, unsigned u) {
        asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1},{%2},{%3},{%0,%1};"
            : "+r"(i), "+r"(j)
            : "r"(v), "r"(u));
    };
    mma(c.x, c.y, a, x.x);
    mma(c.z, c.w, b, x.x);
    mma(c.x, c.y, d, x.y);
    mma(c.z, c.w, e, x.y);
#endif
}
// A warp reuses each K32 operand across the entire register tile. Keep
// the grid in column bands so adjacent CTAs reuse the same weight panel.
template <int R, int C, int X, int Y, bool Gate = false, int K = 0, bool Dual = false>
__global__ void panel(const FqTile *__restrict__ weights, const uint2 *__restrict__ x,
                      const float2 *__restrict__ stats, B *y, int m, int n, int stride, int g,
                      B *mirror = nullptr) {
    const int groups = K ? K / 256 : g;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int row = lane / 4, col = (lane % 4) * 2;
    // Interleave adjacent output tiles to reuse the activation panel.
    // The TP2 O, Down and QKV widths span an even number of tiles, but
    // not a multiple of four. Keep the original order on partial bands.
    unsigned block = blockIdx.x, group = blockIdx.y;
    if constexpr (!Gate || Dual) {
        auto interleave = [&](unsigned band) {
            unsigned index = (group % band) * gridDim.x + block;
            block = index / band;
            group = group / band * band + index % band;
        };
        if (gridDim.y % 4 == 0)
            interleave(4);
        else if (FASTMUSE_SM == 75 && (Dual || n == Packed / 2) && gridDim.y % 2 == 0)
            interleave(2);
    }
    int first = (block * Y + warp / X) * R;
    constexpr int N = Gate ? C / 2 : C;
    int column = (group * X + warp % X) * N;
    auto source = [&](int c) {
        int index = column + c % N;
        if constexpr (!K || FASTMUSE_SM < 120)
            index = min(index, n / 16 - 1);
        return index + (c / N) * (n / 16);
    };
    if (first * 8 >= m || column * 16 >= n)
        return;
    static_assert(R == 4);
    int rows = (m + 31) & ~31;
    float4 acc[C][R]{};
    // Issue loads for the next 256-element group before correcting
    // the current partial sums. Wrap to group zero to keep loads in bounds.
    // Limit live operands on Turing, especially during paired Down writes.
    constexpr int Ahead = FASTMUSE_SM >= 120 ? 4 : ((FASTMUSE_SM >= 80 || (Dual && K == F)) ? 2 : 3);
    uint2 headX[Ahead][R], headW[Ahead][C];
    auto activation = [&](int i, int j, int r) {
        return __ldg(x + (((first + r) * groups + i) * 8 + j) * 32 + lane);
    };
    auto weight = [&](int i, int j, int c) {
        return __ldg(&weights[source(c) * groups + i].q[j][lane]);
    };
    auto prefetch = [&](int i) {
#pragma unroll
        for (int j = 0; j < Ahead; ++j) {
#pragma unroll
            for (int r = 0; r < R; ++r)
                headX[j][r] = activation(i, j, r);
#pragma unroll
            for (int c = 0; c < C; ++c)
                headW[j][c] = weight(i, j, c);
        }
    };
    prefetch(0);
#pragma unroll 1
    for (int i = 0; i < groups; i++) {
        // Start at the bit pattern of 1.5 * 2^23. Every K256 prefix fits
        // within +/-487680, so subtracting the bias recovers the exact
        // signed dot product without an integer-to-float conversion.
        constexpr bool biased = (FASTMUSE_SM >= 120 && Gate) || (Dual && (Gate || K == F));
        constexpr int bias = 0x4b400000;
        int4 sum[C][R]{};
        if constexpr (biased) {
#pragma unroll
            for (int c = 0; c < C; ++c)
#pragma unroll
                for (int r = 0; r < R; ++r)
                    sum[c][r] = make_int4(bias, bias, bias, bias);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint2 z[R];
#pragma unroll
            for (int r = 0; r < R; ++r)
                z[r] = j < Ahead ? headX[j][r] : activation(i, j, r);
#pragma unroll
            for (int c = 0; c < C; ++c) {
                auto w = j < Ahead ? headW[j][c] : weight(i, j, c);
#pragma unroll
                for (int r = 0; r < R; ++r)
                    dot(sum[c][r], w, z[r]);
            }
        }
        prefetch(i + 1 < groups ? i + 1 : 0);
#pragma unroll
        for (int c = 0; c < C; ++c) {
            auto &tile = weights[(source(c) * groups + i)];
            auto a = params(tile.params[row]), b = params(tile.params[row + 8]);
#pragma unroll
            for (int r = 0; r < R; r++) {
                int t = (first + r) * 8 + col;
                float p = stats[i * rows + t].y, q = stats[i * rows + t + 1].y;
                auto &s = sum[c][r];
                auto &v = acc[c][r];
                auto value = [](int x) {
                    if constexpr (biased)
                        return __int_as_float(x) - __int_as_float(bias);
                    return float(x);
                };
                v.x += (value(s.x) + a.y * p) * a.x;
                v.y += (value(s.y) + a.y * q) * a.x;
                v.z += (value(s.z) + b.y * p) * b.x;
                v.w += (value(s.w) + b.y * q) * b.x;
            }
        }
    }
    // Transpose each warp's MMA fragments in shared memory. Both the local
    // store and its peer copy then write aligned 16-byte vectors.
    constexpr int Width = N * 16, Pitch = Width + 8;
    __shared__ __align__(16) B tile[Dual ? X * Y * 32 * Pitch : 1];
    B *buf = tile + (Dual ? warp * 32 * Pitch : 0);
#pragma unroll
    for (int c = 0; c < N; ++c) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            auto v = acc[c][r];
            int t = (first + r) * 8 + col, dst = (column + c) * 16 + row;
            auto result = [&](float x, float scale, int index) {
                B a = B(x * scale);
                if constexpr (Gate) {
                    B up = B(reinterpret_cast<float *>(&acc[c + N][r])[index] * scale);
                    float g = float(a);
                    return B((g / (1.f + expf(-g))) * float(up));
                }
                return a;
            };
            if constexpr (Dual) {
                B *ptr = buf + (r * 8 + col) * Pitch + c * 16 + row;
                ptr[0] = result(v.x, stats[t].x, 0);
                ptr[8] = result(v.z, stats[t].x, 2);
                ptr[Pitch] = result(v.y, stats[t + 1].x, 1);
                ptr[Pitch + 8] = result(v.w, stats[t + 1].x, 3);
            } else {
                if (t < m && dst < n) {
                    y[t * stride + dst] = result(v.x, stats[t].x, 0);
                    y[t * stride + dst + 8] = result(v.z, stats[t].x, 2);
                }
                if (t + 1 < m && dst < n) {
                    y[(t + 1) * stride + dst] = result(v.y, stats[t + 1].x, 1);
                    y[(t + 1) * stride + dst + 8] = result(v.w, stats[t + 1].x, 3);
                }
            }
        }
    }
    if constexpr (Dual) {
        __syncwarp();
#pragma unroll
        for (int j = 0; j < Width / 8; ++j) {
            int index = j * 32 + lane, r = index / (Width / 8), c = index % (Width / 8) * 8;
            int pos = (first * 8 + r) * stride + column * 16 + c;
            if (first * 8 + r < m) {
                uint4 v = *reinterpret_cast<uint4 *>(buf + r * Pitch + c);
                *reinterpret_cast<uint4 *>(y + pos) = v;
                *reinterpret_cast<uint4 *>(mirror + pos) = v;
            }
        }
    }
}
template <int R, int W, bool Single = false>
__global__ void project(const FqTile *__restrict__ weights, const uint2 *__restrict__ x,
                        const float2 *__restrict__ stats, B *y, int m, int stride, int groups) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int row = lane / 4, col = 2 * (lane % 4);
    int first = blockIdx.y * R;
    if constexpr (Single) {
        static_assert(R == 1);
        m = 1;
        col = 0;
        first = 0;
    }
    float4 acc[R]{};
    weights += blockIdx.x * groups;
#pragma unroll 1
    for (int i = warp; i < groups; i += W) {
        auto &tile = weights[i];
        int4 sums[R]{};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            auto w = __ldg(&tile.q[j][lane]);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int block = min(first + r, (m - 1) / 8);
                int l = Single ? lane % 4 : lane;
                dot(sums[r], w, __ldg(x + ((block * groups + i) * 8 + j) * 32 + l));
            }
        }
        auto a = params(tile.params[row]), b = params(tile.params[row + 8]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            int t = (first + r) * 8 + col;
            float2 p = stats[i * m + min(m - 1, t)], q = stats[i * m + min(m - 1, t + 1)];
            auto &s = sums[r];
            auto &v = acc[r];
            v.x += (float(s.x) + a.y * p.y) * (a.x * p.x);
            v.y += (float(s.y) + a.y * q.y) * (a.x * q.x);
            v.z += (float(s.z) + b.y * p.y) * (b.x * p.x);
            v.w += (float(s.w) + b.y * q.y) * (b.x * q.x);
        }
    }
    // The same warp order is required for every row in a verification tree.
    if constexpr (Single) {
        // Only column zero survives. Skip the other seven accumulators and
        // reduce eight independent pairs of output channels in the first warp.
        __shared__ float2 parts[8][W];
        if (lane % 4 == 0)
            parts[row][warp] = make_float2(acc[0].x, acc[0].z);
        __syncthreads();
        if (threadIdx.x < 8) {
            float2 v = parts[lane][0];
#pragma unroll
            for (int i = 1; i < W; ++i) {
                v.x += parts[lane][i].x;
                v.y += parts[lane][i].y;
            }
            y[blockIdx.x * 16 + lane] = B(v.x);
            y[blockIdx.x * 16 + lane + 8] = B(v.y);
        }
    } else {
        finishMma<W>(acc, m, [&](int r, int c, float v) { y[r * stride + c] = B(v); });
    }
}
#else
// Every input is an integer in [-127,127] or [0,15]. Both operands fit
// binary16 exactly; FP32 can represent every partial dot product in K256.
template <bool Activation>
__device__ __forceinline__ void unpack(__half *dst, unsigned q) {
    if constexpr (Activation)
        q ^= 0x80808080u;
    // Form 1024 + byte in binary16, then remove the exponent bias and
    // the 128 added by flipping the sign bit of an INT8 activation.
    unsigned magic = Activation ? 0x64806480 : 0x64006400;
    auto pair = [&](unsigned v) {
        auto f = __hsub2(*reinterpret_cast<__half2 *>(&v), *reinterpret_cast<__half2 *>(&magic));
        return *reinterpret_cast<unsigned *>(&f);
    };
    unsigned u = __byte_perm(q, 0x64646464, 0x4140);
    unsigned v = __byte_perm(q, 0x64646464, 0x4342);
    *reinterpret_cast<uint2 *>(dst) = make_uint2(pair(u), pair(v));
}
template <int R, int C, int Warps>
__global__ void voltaPanel(const FqTile *__restrict__ weights, const uint2 *__restrict__ x,
                           const float2 *__restrict__ stats, B *y, int m, int n, int stride, int groups) {
    using namespace nvcuda::wmma;
    using Left = fragment<matrix_a, 16, 16, 16, __half, row_major>;
    using Right = fragment<matrix_b, 16, 16, 16, __half, col_major>;
    using Acc = fragment<accumulator, 16, 16, 16, float>;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int first = (blockIdx.x * Warps + warp) * R, column = blockIdx.y * C;
    if (first * 16 >= m)
        return;
    constexpr int Pitch = 40;
    __shared__ __align__(32) __half sh[Warps][C + R][16][Pitch];
    auto &tile = sh[warp];
    int row = lane / 4, t = (lane % 4) * 4;
    float res[C][R][8]{};
#pragma unroll 1
    for (int i = 0; i < groups; i++) {
        Acc prod[C][R];
#pragma unroll
        for (int c = 0; c < C; ++c)
#pragma unroll
            for (int r = 0; r < R; ++r)
                fill_fragment(prod[c][r], 0.f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int c = 0; c < C; ++c) {
                auto w = weights[min(column + c, n / 16 - 1) * groups + i].q[j][lane];
                unpack<false>(&tile[c][row][t], w.x & 0x0f0f0f0fu);
                unpack<false>(&tile[c][row][t + 16], (w.x >> 4) & 0x0f0f0f0fu);
                unpack<false>(&tile[c][row + 8][t], w.y & 0x0f0f0f0fu);
                unpack<false>(&tile[c][row + 8][t + 16], (w.y >> 4) & 0x0f0f0f0fu);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    int block = min((first + r) * 2 + b, (m - 1) / 8);
                    auto u = x[((block * groups + i) * 8 + j) * 32 + lane];
                    unpack<true>(&tile[C + r][b * 8 + row][t], u.x);
                    unpack<true>(&tile[C + r][b * 8 + row][t + 16], u.y);
                }
            }
            __syncwarp();
#pragma unroll
            for (int k = 0; k < 32; k += 16) {
                Left a[C];
#pragma unroll
                for (int c = 0; c < C; ++c)
                    load_matrix_sync(a[c], &tile[c][0][k], Pitch);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    Right b;
                    load_matrix_sync(b, &tile[C + r][0][k], Pitch);
#pragma unroll
                    for (int c = 0; c < C; ++c)
                        mma_sync(prod[c][r], a[c], b, prod[c][r]);
                }
            }
            __syncwarp();
        }
        // WMMA fragment locations are architecture dependent. Reuse this
        // warp's staging area to make each K256 result explicitly row-major.
        float *s = reinterpret_cast<float *>(&tile[0][0][0]);
#pragma unroll
        for (int c = 0; c < C; ++c) {
            auto p = params(weights[min(column + c, n / 16 - 1) * groups + i].params[lane / 2]);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                store_matrix_sync(s, prod[c][r], 16, mem_row_major);
                __syncwarp();
#pragma unroll
                for (int u = 0; u < 8; u++) {
                    int rr = (first + r) * 16 + (lane % 2) * 8 + u;
                    res[c][r][u] += (s[lane * 8 + u] + p.y * stats[i * m + min(rr, m - 1)].y) * p.x;
                }
                __syncwarp();
            }
        }
    }
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int u = 0; u < 8; u++) {
                int rr = (first + r) * 16 + (lane % 2) * 8 + u, dst = (column + c) * 16 + lane / 2;
                if (rr < m && dst < n)
                    y[rr * stride + dst] = B(res[c][r][u] * stats[rr].x);
            }
}
// Small Volta projections use DP4A to avoid staging a full WMMA tile.
template <int R, int W>
__global__ void volta(const FqTile *weights, const uint2 *x, const float2 *stats, B *y, int m, int stride,
                      int groups) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int c = blockIdx.y * 16 + lane / 4, t = lane % 4;
    const int first = blockIdx.x * R;
    float2 total[R]{};
    for (int g = warp; g < groups; g += W) {
        auto &tile = weights[blockIdx.y * groups + g];
        int2 v[R]{};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            auto q = tile.q[j][lane];
#pragma unroll
            for (int i = 0; i < R; ++i) {
                int r = min(m - 1, first + i);
                auto b = x[((r / 8 * groups + g) * 8 + j) * 32 + (r % 8) * 4 + t];
                auto dot4 = [&](unsigned a, int acc) {
                    acc = __dp4a(int(a & 0x0f0f0f0fu), int(b.x), acc);
                    return __dp4a(int((a >> 4) & 0x0f0f0f0fu), int(b.y), acc);
                };
                v[i].x = dot4(q.x, v[i].x);
                v[i].y = dot4(q.y, v[i].y);
            }
        }
        auto a = params(tile.params[lane / 4]), b = params(tile.params[8 + lane / 4]);
#pragma unroll
        for (int i = 0; i < R; ++i) {
            auto p = stats[g * m + min(m - 1, first + i)];
            float sum = t ? 0.f : p.y;
            total[i].x += (v[i].x + a.y * sum) * a.x;
            total[i].y += (v[i].y + b.y * sum) * b.x;
        }
    }
    __shared__ float2 split[W][R][32];
    if constexpr (W > 1) {
#pragma unroll
        for (int i = 0; i < R; ++i)
            split[warp][i][lane] = total[i];
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
        if (warp == i % W && first + i < m) {
            // Start at warp zero for every row, including verification rows.
            float2 a = W == 1 ? total[i] : split[0][i][lane];
#pragma unroll
            for (int j = 1; j < W; ++j) {
                a.x += split[j][i][lane].x;
                a.y += split[j][i][lane].y;
            }
            for (int j = 1; j <= 2; j *= 2) {
                a.x += __shfl_xor_sync(0xffffffff, a.x, j);
                a.y += __shfl_xor_sync(0xffffffff, a.y, j);
            }
            if (!t) {
                y[(first + i) * stride + c] = B(a.x * stats[first + i].x);
                y[(first + i) * stride + c + 8] = B(a.y * stats[first + i].x);
            }
        }
    }
}
#endif
#if FASTMUSE_SM >= 80
// The assistant is W4A16. Keep its inputs in BF16 and accumulate both
// the matrix product and the fractional zero point term in FP32.
__global__ void prepareDraft(const B *x, uint4 *tiles, float *sum, int m, int groups) {
    int r = blockIdx.y * 8 + threadIdx.x / 32, l = threadIdx.x % 32;
    auto p = reinterpret_cast<const unsigned *>(x + (min(m - 1, r) * groups + blockIdx.x) * 256) +
             (l / 4) * 16 + l % 4;
    uint4 v = make_uint4(p[0], p[4], p[8], p[12]);
    tiles[((blockIdx.y * groups + blockIdx.x) * 8 + l / 4) * 32 + (r % 8) * 4 + l % 4] = v;
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        s += float(reinterpret_cast<B *>(&v)[i]);
    for (int j = 16; j; j >>= 1)
        s += __shfl_xor_sync(0xffffffff, s, j);
    if (!l)
        sum[(blockIdx.y * groups + blockIdx.x) * 8 + r % 8] = s;
}
__device__ __forceinline__ unsigned codes(unsigned v) {
    unsigned bits = (v & 0x000f000fu) | 0x43004300u;
    auto pair = __hsub2(*reinterpret_cast<__nv_bfloat162 *>(&bits), __float2bfloat162_rn(128.f));
    return *reinterpret_cast<unsigned *>(&pair);
}
__device__ __forceinline__ void draftDot(float4 &p, uint2 w, uint4 x) {
    mmaBF16(p, codes(w.x), codes(w.y), codes(w.x >> 8), codes(w.y >> 8), x.x, x.y);
    mmaBF16(p, codes(w.x >> 4), codes(w.y >> 4), codes(w.x >> 12), codes(w.y >> 12), x.z, x.w);
}
__device__ __forceinline__ void draftAccumulate(float4 &v, float4 p, float2 s, float2 a, float2 b) {
    v.x += (p.x + s.x * a.y) * a.x;
    v.y += (p.y + s.y * a.y) * a.x;
    v.z += (p.z + s.x * b.y) * b.x;
    v.w += (p.w + s.y * b.y) * b.x;
}
// Reuse the same BF16 input for several output channels. Only unpack
// the current K32 slice, keeping the assistant's weights in INT4.
template <int R, int C, int X, int Y>
__global__ void draftPanel(const FqTile *__restrict__ weights, const uint4 *__restrict__ tiles,
                           const float *__restrict__ sum, B *y, int m, int n, int groups) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, row = lane / 4;
    int first = (blockIdx.x * Y + warp / X) * R, column = (blockIdx.y * X + warp % X) * C;
    if (first * 8 >= m || column * 16 >= n)
        return;
    float4 acc[C][R]{};
#pragma unroll 1
    for (int i = 0; i < groups; ++i) {
        float4 prod[C][R]{};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint4 x[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int block = min(first + r, (m - 1) / 8);
                x[r] = __ldg(tiles + ((block * groups + i) * 8 + j) * 32 + lane);
            }
#pragma unroll
            for (int c = 0; c < C; ++c) {
                auto w = __ldg(&weights[(min(n / 16 - 1, column + c) * groups + i)].q[j][lane]);
#pragma unroll
                for (int r = 0; r < R; ++r)
                    draftDot(prod[c][r], w, x[r]);
            }
        }
#pragma unroll
        for (int c = 0; c < C; ++c) {
            auto &tile = weights[min(n / 16 - 1, column + c) * groups + i];
            auto a = params(tile.params[row]), b = params(tile.params[row + 8]);
#pragma unroll
            for (int r = 0; r < R; r++) {
                int block = min(first + r, (m - 1) / 8);
                float2 s = reinterpret_cast<const float2 *>(sum)[(block * groups + i) * 4 + lane % 4];
                draftAccumulate(acc[c][r], prod[c][r], s, a, b);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < C; ++c) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            auto v = acc[c][r];
            int t = (first + r) * 8 + (lane % 4) * 2, dst = (column + c) * 16 + row;
            if (t < m && dst < n) {
                y[t * n + dst] = B(v.x);
                y[t * n + dst + 8] = B(v.z);
            }
            if (t + 1 < m && dst < n) {
                y[(t + 1) * n + dst] = B(v.y);
                y[(t + 1) * n + dst + 8] = B(v.w);
            }
        }
    }
}
template <int R, int W>
__global__ void draft(const FqTile *__restrict__ weights, const uint4 *__restrict__ tiles,
                      const float *__restrict__ sum, B *y, int m, int n, int groups) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, row = lane / 4;
    int first = blockIdx.y * R;
    float4 acc[R]{};
#pragma unroll 1
    for (int i = warp; i < groups; i += W) {
        auto &tile = weights[blockIdx.x * groups + i];
        float4 prod[R]{};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            auto w = __ldg(&tile.q[j][lane]);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int block = min(first + r, (m - 1) / 8);
                auto x = __ldg(tiles + ((block * groups + i) * 8 + j) * 32 + lane);
                draftDot(prod[r], w, x);
            }
        }
        auto a = params(tile.params[row]), b = params(tile.params[row + 8]);
#pragma unroll
        for (int r = 0; r < R; r++) {
            int block = min(first + r, (m - 1) / 8);
            float2 s = reinterpret_cast<const float2 *>(sum)[(block * groups + i) * 4 + lane % 4];
            draftAccumulate(acc[r], prod[r], s, a, b);
        }
    }
    finishMma<W>(acc, m, [&](int r, int c, float v) { y[r * n + c] = B(v); });
}
#endif
} // namespace fq
#if FASTMUSE_SM >= 80
void fqDraftLinear(Device &d, const B *input, const void *weights, B *y, int m, int n, int k) {
    require(n > 0 && n % 16 == 0 && k > 0 && k % 256 == 0 && k <= H * DraftLayers,
            "Invalid INT4 draft projection");
    auto w = static_cast<const FqTile *>(weights);
    int g = k / 256;
    int limit = draftTileRows(k);
    for (int base = 0; base < m; base += limit) {
        int rows = std::min(m - base, limit);
        int blocks = (rows + 7) / 8;
        auto *x = static_cast<uint4 *>(d.t.blasSpace);
        auto *sum = reinterpret_cast<float *>(x + blocks * k);
        fq::prepareDraft<<<dim3(g, blocks), 256, 0, d.stream>>>(input + base * k, x, sum, rows, g);
        if (rows >= DraftPanelMin) {
            constexpr int R = 3, C = 4, X = 1, Y = 2;
            dim3 grid((blocks + R * Y - 1) / (R * Y), (n / 16 + C * X - 1) / (C * X));
            fq::draftPanel<R, C, X, Y><<<grid, X * Y * 32, 0, d.stream>>>(w, x, sum, y + base * n, rows, n, g);
        } else if (rows <= 8)
            fq::draft<1, 8><<<dim3(n / 16, blocks), 256, 0, d.stream>>>(w, x, sum, y + base * n, rows, n, g);
        else if (rows <= 16)
            fq::draft<2, 8><<<dim3(n / 16, 1), 256, 0, d.stream>>>(w, x, sum, y + base * n, rows, n, g);
        else
            fq::draft<4, 4>
                <<<dim3(n / 16, (blocks + 3) / 4), 128, 0, d.stream>>>(w, x, sum, y + base * n, rows, n, g);
    }
}
#endif
void loadFqTiles(const void *src, void *dst, int groups, int rows, bool draft, cudaStream_t stream) {
    auto q = static_cast<const uint16_t *>(src);
    auto s = q + rows * groups * 64, z = s + rows * groups;
    if (draft && FASTMUSE_SM < 80)
        fq::expand<<<rows * groups / 8, 256, 0, stream>>>(
            reinterpret_cast<const unsigned *>(q), reinterpret_cast<const __half *>(s),
            reinterpret_cast<const __half *>(z), static_cast<B *>(dst));
    else
        fq::pack<<<dim3(groups, rows / 16), 64, 0, stream>>>(q, s, z, static_cast<FqTile *>(dst), groups,
                                                             draft);
}
void fqEmbed(Device &rank, const Device &owner, const Row *rows, B *dst, int m, int width) {
    fq::embed<<<m, 256, 0, rank.stream>>>(reinterpret_cast<const FqTile *>(owner.model.embed), rows, dst,
                                          width, owner.vision.features, owner.vision.limit);
}

static int fqProject(Device &d, const B *input, const void *weights, B *y, int m, int n, int k, int stride,
                     B *peer) {
    auto w = static_cast<const FqTile *>(weights);
    int g = k / 256;
    require(n % 16 == 0 && (k == H || k == Q || k == F), "Invalid INT4 shape");
    if (!stride)
        stride = n;
    // A half-width GateUp output is consumed directly by the Down projection.
    require(stride >= n || (FASTMUSE_SM >= 75 && k == H && n == 2 * F && stride == F), "Invalid INT4 output stride");
    const int limit = fqTileRows(k);
    for (int base = 0; base < m; base += limit) {
        int rows = std::min(m - base, limit);
        // Pad a prefill tile by repeating the final input row. Its masked
        // columns never leave the kernel. Keep decode and verification compact.
        bool panel = FASTMUSE_SM >= 75 && (rows > 64 || stride < n);
        // A short tail uses a different reduction order. Leave it to the
        // ordinary projection and exchange at the same workspace boundary.
        if (peer && !panel)
            return base;
        int count = panel ? (rows + 31) & ~31 : rows;
        auto *x = static_cast<uint2 *>(d.t.blasSpace);
        auto *stats = reinterpret_cast<float2 *>(x + ((count + 7) / 8) * k);
        auto *src = input + base * k;
        if (k == H)
            fq::quant<H><<<count, 512, 0, d.stream>>>(src, x, stats, rows);
        else if (k == F)
            fq::quant<F><<<count, 512, 0, d.stream>>>(src, x, stats, rows);
        else
            fq::quant<Q><<<count, 512, 0, d.stream>>>(src, x, stats, rows);
#if FASTMUSE_SM == 75
        if (peer) {
            auto publish = [&](auto width) {
                constexpr int K = decltype(width)::value;
                constexpr bool Gate = K == H;
                static_assert((Gate ? F : H / 2) % 128 == 0);
                dim3 blocks((rows + 63) / 64, n / 128);
                fq::panel<4, 4, 2, 2, Gate, K, true><<<blocks, 128, 0, d.stream>>>(
                    w, x, stats, y + base * stride, rows, stride / 2, stride, g, peer + base * stride);
            };
            if (k == H)
                publish(std::integral_constant<int, H>{});
            else if (k == Q)
                publish(std::integral_constant<int, Q>{});
            else
                publish(std::integral_constant<int, F>{});
            continue;
        }
#endif
#if FASTMUSE_SM >= 75
        auto launch = [&](auto r, auto a) {
            constexpr int R = decltype(r)::value, W = decltype(a)::value;
            fq::project<R, W><<<dim3(n / 16, (rows + R * 8 - 1) / (R * 8)), W * 32, 0, d.stream>>>(
                w, x, stats, y + base * stride, rows, stride, g);
        };
        if (n == 2 * F && stride == F) {
            // Blackwell reuses one input tile across all four GateUp warps.
            constexpr int X = FASTMUSE_SM >= 120 ? 4 : 2, Y = 4 / X;
            static_assert(F % (32 * X) == 0);
            dim3 blocks((rows + 32 * Y - 1) / (32 * Y), F / (32 * X));
            fq::panel<4, 4, X, Y, true, H>
                <<<blocks, 128, 0, d.stream>>>(w, x, stats, y + base * stride, rows, F, stride, g);
        } else if (rows == 1)
            fq::project<1, 8, true><<<n / 16, 256, 0, d.stream>>>(w, x, stats, y + base * stride, 1, stride, g);
        else if (rows <= 8)
            launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{});
        else if (rows <= 16)
            launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 8>{});
        else if (rows <= 64)
            launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
        else {
            constexpr int R = 4, C = 4, X = 2, Y = 2;
            dim3 blocks((rows + R * Y * 8 - 1) / (R * Y * 8), (n + C * X * 16 - 1) / (C * X * 16));
            auto run = [&](auto width) {
                constexpr int K = decltype(width)::value;
                fq::panel<R, C, X, Y, false, K>
                    <<<blocks, X * Y * 32, 0, d.stream>>>(w, x, stats, y + base * stride, rows, n, stride, g);
            };
#if FASTMUSE_SM >= 120
            // Specialize the three full-width projection shapes. Keep the
            // clamped column loads for uneven shards and the vocabulary.
            if (n % (C * 16) == 0) {
                if (k == H)
                    run(std::integral_constant<int, H>{});
                else if (k == Q)
                    run(std::integral_constant<int, Q>{});
                else
                    run(std::integral_constant<int, F>{});
            } else
#endif
                run(std::integral_constant<int, 0>{});
        }
#else
        if (rows > 64) {
            constexpr int R = 2, C = 4, W = 2;
            dim3 grid((rows + 16 * R * W - 1) / (16 * R * W), (n / 16 + C - 1) / C);
            fq::voltaPanel<R, C, W><<<grid, W * 32, 0, d.stream>>>(w, x, stats, y + base * stride, rows, n,
                                                                   stride, g);
        } else if (rows == 1)
            fq::volta<1, 8>
                <<<dim3(rows, n / 16), 256, 0, d.stream>>>(w, x, stats, y + base * stride, rows, stride, g);
        else if (rows <= 16)
            fq::volta<4, 8><<<dim3((rows + 3) / 4, n / 16), 256, 0, d.stream>>>(w, x, stats, y + base * stride,
                                                                                rows, stride, g);
        else
            fq::volta<16, 1><<<dim3((rows + 15) / 16, n / 16), 32, 0, d.stream>>>(
                w, x, stats, y + base * stride, rows, stride, g);
#endif
    }
    return m;
}

void fqLinear(Device &d, const B *input, const void *weights, B *y, int m, int n, int k, int stride) {
    fqProject(d, input, weights, y, m, n, k, stride, nullptr);
}

#if FASTMUSE_SM == 75
int fqPaired(Device &d, Matrix w, const B *input, B *local, B *peer, int m) {
    const bool gate = w.k == H && w.n == F;
    const bool output = (w.k == Q || w.k == F) && w.n == H / 2;
    if (!gate && !output)
        return 0;
    return fqProject(d, input, w.w, local, m, w.n, w.k, gate ? F : H, peer);
}
#endif
} // namespace fastmuse
