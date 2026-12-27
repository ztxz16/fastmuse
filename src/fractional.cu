#include "device.cuh"
#include <cuda_fp16.h>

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
__global__ void embed(const FqTile *w, const Row *rows, B *out, int width) {
    int r = blockIdx.x;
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
template <int K> __global__ void quant(const B *x, uint2 *out, float2 *stats, bool pad) {
    constexpr int G = K / 256, Threads = 512;
    int r = blockIdx.x, lane = threadIdx.x & 31;
    auto *p = reinterpret_cast<const uint2 *>(x + r * K);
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
#if FASTMUSE_SM >= 75
            // Keep MMA loads coalesced even when the final token tile is incomplete.
            if (pad && r + 1 == gridDim.x)
                for (int i = 1; i < 8 - r % 8; ++i)
                    out[idx + i * 4] = make_uint2(0, 0);
#endif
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
template <int R, int C, int X, int Y, bool Gate = false>
__global__ void panel(const FqTile *__restrict__ weights, const uint2 *__restrict__ x,
                      const float2 *__restrict__ stats, B *y, int m, int n, int stride, int groups) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int row = lane / 4, col = (lane % 4) * 2;
    int first = (blockIdx.x * Y + warp / X) * R;
    constexpr int N = Gate ? C / 2 : C;
    int column = (blockIdx.y * X + warp % X) * N;
    auto source = [&](int c) { return min(column + c % N, n / 16 - 1) + (c / N) * (n / 16); };
    if (first * 8 >= m || column * 16 >= n)
        return;
    float4 acc[C][R]{};
#pragma unroll 1
    for (int i = 0; i < groups; i++) {
        int4 sum[C][R]{};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint2 z[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int block = min(first + r, (m - 1) / 8);
                z[r] = __ldg(x + ((block * groups + i) * 8 + j) * 32 + lane);
            }
#pragma unroll
            for (int c = 0; c < C; ++c) {
                auto &tile = weights[(source(c) * groups + i)];
                auto w = __ldg(&tile.q[j][lane]);
#pragma unroll
                for (int r = 0; r < R; ++r)
                    dot(sum[c][r], w, z[r]);
            }
        }
#pragma unroll
        for (int c = 0; c < C; ++c) {
            auto &tile = weights[(source(c) * groups + i)];
            auto a = params(tile.params[row]), b = params(tile.params[row + 8]);
#pragma unroll
            for (int r = 0; r < R; r++) {
                int t = (first + r) * 8 + col;
                float p = stats[i * m + min(m - 1, t)].y, q = stats[i * m + min(m - 1, t + 1)].y;
                auto &s = sum[c][r];
                auto &v = acc[c][r];
                v.x += (float(s.x) + a.y * p) * a.x;
                v.y += (float(s.y) + a.y * q) * a.x;
                v.z += (float(s.z) + b.y * p) * b.x;
                v.w += (float(s.w) + b.y * q) * b.x;
            }
        }
    }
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
// Volta has DP4A but no INT8 MMA. Split the grouped reduction across
// warps, and retain a row tile so even long prompts read each code once
// per tile. The correction is identical to that of the IMMA path.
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
                mmaBF16(prod[r], codes(w.x), codes(w.y), codes(w.x >> 8), codes(w.y >> 8), x.x, x.y);
                mmaBF16(prod[r], codes(w.x >> 4), codes(w.y >> 4), codes(w.x >> 12), codes(w.y >> 12), x.z,
                        x.w);
            }
        }
        auto a = params(tile.params[row]), b = params(tile.params[row + 8]);
#pragma unroll
        for (int r = 0; r < R; r++) {
            int block = min(first + r, (m - 1) / 8);
            float2 s = reinterpret_cast<const float2 *>(sum)[(block * groups + i) * 4 + lane % 4];
            auto &v = acc[r];
            v.x += (prod[r].x + s.x * a.y) * a.x;
            v.y += (prod[r].y + s.y * a.y) * a.x;
            v.z += (prod[r].z + s.x * b.y) * b.x;
            v.w += (prod[r].w + s.y * b.y) * b.x;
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
    int limit = int(BlasBytes / (2 * k + g * sizeof(float))) / 32 * 32;
    for (int base = 0; base < m; base += limit) {
        int rows = std::min(m - base, limit);
        int blocks = (rows + 7) / 8;
        auto *x = static_cast<uint4 *>(d.t.blasSpace);
        auto *sum = reinterpret_cast<float *>(x + blocks * k);
        fq::prepareDraft<<<dim3(g, blocks), 256, 0, d.stream>>>(input + base * k, x, sum, rows, g);
        if (rows <= 8)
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
                                          width);
}
void fqLinear(Device &d, const B *input, const void *weights, B *y, int m, int n, int k, int stride) {
    auto w = static_cast<const FqTile *>(weights);
    int g = k / 256;
    require(n % 16 == 0 && (k == H || k == Q || k == F), "Invalid INT4 shape");
    if (!stride)
        stride = n;
    // A half-width GateUp output is consumed directly by the Down projection.
    require(stride >= n || (FASTMUSE_SM >= 75 && n == 2 * F && stride == F), "Invalid INT4 output stride");
    int limit = int(BlasBytes / (k + g * sizeof(float2))) / 32 * 32;
    for (int base = 0; base < m; base += limit) {
        int rows = std::min(m - base, limit);
        auto *x = static_cast<uint2 *>(d.t.blasSpace);
        auto *stats = reinterpret_cast<float2 *>(x + ((rows + 7) / 8) * k);
        auto *src = input + base * k;
        // The single-token kernel broadcasts column zero. A fused GateUp
        // panel may still have one row left at the end of a long prompt.
        bool pad = rows > 1 || stride < n;
        if (k == H)
            fq::quant<H><<<rows, 512, 0, d.stream>>>(src, x, stats, pad);
        else if (k == F)
            fq::quant<F><<<rows, 512, 0, d.stream>>>(src, x, stats, pad);
        else
            fq::quant<Q><<<rows, 512, 0, d.stream>>>(src, x, stats, pad);
#if FASTMUSE_SM >= 75
        auto launch = [&](auto r, auto a) {
            constexpr int R = decltype(r)::value, W = decltype(a)::value;
            fq::project<R, W><<<dim3(n / 16, (rows + R * 8 - 1) / (R * 8)), W * 32, 0, d.stream>>>(
                w, x, stats, y + base * stride, rows, stride, g);
        };
        if (n == 2 * F && stride == F) {
            dim3 blocks((rows + 63) / 64, F / 64);
            fq::panel<4, 4, 2, 2, true>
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
            fq::panel<R, C, X, Y>
                <<<blocks, X * Y * 32, 0, d.stream>>>(w, x, stats, y + base * stride, rows, n, stride, g);
        }
#else
        if (rows == 1)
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
}
} // namespace fastmuse
