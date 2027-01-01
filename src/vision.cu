#include "core.h"
#include <mma.h>
#include <cuda_fp16.h>
namespace fastmuse {
namespace {
using namespace nvcuda;
constexpr int W = VisionWidth;
static_assert(sizeof(B) * VisionMLP * W <= BlasBytes && 3 * W <= VisionMLP);

__device__ float e4m3(uint8_t code) {
    if ((code & 127) == 127)
        return __uint_as_float(0x7fc00000u);
    // Rebase the exponent by eight, retaining E4M3 subnormals.
    return __half2float(__ushort_as_half(((code & 127) << 7) | ((code & 128) << 8))) * 256.f;
}

__global__ void expandProjection(VisionProjection p, B *dst, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    int g = i / 32;
    float w;
    if (p.kind == VisionProjection::MXFP8) {
        // E8M0 has no zero. Its lowest exponent represents 2^-127.
        unsigned exponent = p.scales[g];
        unsigned bits = exponent ? exponent << 23 : 1u << 22;
        float scale = __uint_as_float(exponent == 255 ? 0x7fc00000u : bits);
        w = e4m3(p.data[i]) * scale;
    } else if (p.kind == VisionProjection::Symmetric8) {
        w = int8_t(p.data[i]) * __half2float(reinterpret_cast<const __half *>(p.scales)[g]);
    } else {
        int v = (p.data[i / 2] >> (4 * (i % 2))) & 15;
        if (p.kind == VisionProjection::Affine4) {
            w = v * __half2float(reinterpret_cast<const __half *>(p.scales)[g]) +
                __half2float(reinterpret_cast<const __half *>(p.minimum)[g]);
        } else {
            constexpr float e2m1[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
            w = (v & 8 ? -1.f : 1.f) * e2m1[v & 7] * e4m3(p.scales[i / 16]) * p.factor;
        }
    }
    dst[i] = B(w);
}
__global__ void patches(const uint8_t *pixels, B *out, int width, int height, int cols) {
    int id = blockIdx.x;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        int plane = i / 196;
        int r = (id / width) * 14 + i % 196 / 14, c = (id % width) * 14 + i % 14;
        auto x = pixels[((plane / 3 * height * 14 + r) * width * 14 + c) * 3 + plane % 3];
        out[id * cols + i] = B(float(x) * (2.f / 255.f) - 1.f);
    }
}
#ifdef FASTMUSE_SM75
__device__ __forceinline__ uint4 bf16x8ToHalfx8(uint4 raw) {
    uint4 out;
    const __nv_bfloat162 *in = reinterpret_cast<const __nv_bfloat162 *>(&raw);
    __half2 *o = reinterpret_cast<__half2 *>(&out);
#pragma unroll
    for (int i = 0; i < 4; i++)
        o[i] = __floats2half2_rn(__bfloat162float(in[i].x), __bfloat162float(in[i].y));
    return out;
}
// Eight warps own eight 16-column strips (128 columns) and R 16-row tiles.
// A weight tile is loaded once and reused across the R row tiles, and the
// activation tile is loaded once for all eight output strips (half the
// activation traffic of a 4-warp/64-column CTA). Every row still accumulates
// K in the same order as the single-tile kernel, so results are bit-identical.
template <int R, bool Mirror = false>
__global__ __launch_bounds__(256) void multiplyRows(const B *x, const B *weight, const B *bias, B *out,
                                                    int rows, int n, int k, bool activation, bool residual,
                                                    B *peer = nullptr, int stride = 0) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int rowBase = blockIdx.y * 16 * R;
    const int col = blockIdx.x * 128 + warp * 16;
    __shared__ float product[8][256];
    __shared__ __half tail[R][256], tiles[8][256];
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r)
        wmma::fill_fragment(acc[r], 0.f);
    const int full = k / 16 * 16;
    // One 16-byte vector per lane covers a 16x16 tile: 32 lanes x 8 BF16.
    const int brow = lane >> 1, bhalf = lane & 1;
    const int arow = lane >> 1, ahalf = lane & 1;
    for (int i = 0; i < full; i += 16) {
        uint4 wraw = *reinterpret_cast<const uint4 *>(weight + (col + brow) * k + i + bhalf * 8);
        *reinterpret_cast<uint4 *>(&tiles[warp][brow * 16 + bhalf * 8]) = bf16x8ToHalfx8(wraw);
#pragma unroll
        for (int r = threadIdx.x >> 5; r < R; r += blockDim.x >> 5) {
            int rw = rowBase + r * 16 + arow;
            uint4 araw = {0, 0, 0, 0};
            if (rw < rows)
                araw = *reinterpret_cast<const uint4 *>(x + rw * k + i + ahalf * 8);
            *reinterpret_cast<uint4 *>(&tail[r][arow * 16 + ahalf * 8]) = bf16x8ToHalfx8(araw);
        }
        __syncthreads();
        wmma::load_matrix_sync(b, tiles[warp], 16);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            wmma::load_matrix_sync(a, tail[r], 16);
            wmma::mma_sync(acc[r], a, b, acc[r]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        wmma::store_matrix_sync(product[warp], acc[r], 16, wmma::mem_row_major);
        __syncwarp();
        int row = rowBase + r * 16;
        for (int i = lane; i < 256; i += 32) {
            int rr = row + i / 16, c = col + i % 16;
            if (rr >= rows)
                continue;
            float v = product[warp][i];
            for (int j = full; j < k; j++)
                v += float(x[rr * k + j]) * float(weight[c * k + j]);
            if (bias)
                v += float(bias[c]);
            if (activation)
                v = 0.5f * v * (1.f + erff(v * 0.70710678118f));
            int dst = rr * (Mirror ? stride : n) + c;
            if (residual)
                v += float(out[dst]);
            out[dst] = B(v);
            if constexpr (Mirror)
                peer[dst] = B(v);
        }
        __syncwarp();
    }
}
#endif
// A warp owns one 16x16 output tile. The final eight columns of the
// 1176-wide patch embedding are accumulated without padding the weights.
template <bool Q8 = false>
__global__ void multiply(const B *x, const B *weight, const B *bias, B *out, int rows, int n, int k,
                         bool activation, bool residual) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int row = blockIdx.y * 16, col = blockIdx.x * 64 + warp * 16;
    __shared__ float product[4][256];
#ifdef FASTMUSE_SM75
    __shared__ __half tail[16 * 16], tiles[4][16 * 16];
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.f);
    int full = k / 16 * 16;
    for (int i = 0; i < full; i += 16) {
        for (int j = threadIdx.x; j < 256; j += 128)
            tail[j] = __float2half(row + j / 16 < rows ? float(x[(row + j / 16) * k + i + j % 16]) : 0.f);
        for (int j = lane; j < 256; j += 32) {
            if constexpr (Q8) {
                auto &tile = reinterpret_cast<const Q8Tile *>(weight)[(col / 16) * (k / 32) + i / 32];
                tiles[warp][j] =
                    __hmul(__ushort_as_half(tile.d[j / 16]), __int2half_rn(tile.q[j / 16][i % 32 + j % 16]));
            } else
                tiles[warp][j] = __float2half(float(weight[(col + j / 16) * k + i + j % 16]));
        }
        __syncthreads();
        wmma::load_matrix_sync(a, tail, 16);
        wmma::load_matrix_sync(b, tiles[warp], 16);
        __syncthreads();
        wmma::mma_sync(acc, a, b, acc);
    }
#else
    __shared__ B tail[16 * 16];
    wmma::fragment<wmma::matrix_a, 16, 16, 16, B, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, B, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.f);
    int full = k / 16 * 16;
    for (int i = 0; i < full; i += 16) {
        if (row + 16 > rows) {
            for (int j = threadIdx.x; j < 256; j += 128)
                tail[j] = row + j / 16 < rows ? x[(row + j / 16) * k + i + j % 16] : B(0.f);
            __syncthreads();
            wmma::load_matrix_sync(a, tail, 16);
            __syncthreads();
        } else
            wmma::load_matrix_sync(a, x + row * k + i, k);
        wmma::load_matrix_sync(b, weight + col * k + i, k);
        wmma::mma_sync(acc, a, b, acc);
    }
#endif
    wmma::store_matrix_sync(product[warp], acc, 16, wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < 256; i += 32) {
        int r = row + i / 16, c = col + i % 16;
        if (r >= rows)
            continue;
        float v = product[warp][i];
        for (int j = full; j < k; j++)
            v += float(x[r * k + j]) * float(weight[c * k + j]);
        if (bias)
            v += float(bias[c]);
        if (activation)
            v = 0.5f * v * (1.f + erff(v * 0.70710678118f));
        if (residual)
            v += float(out[r * n + c]);
        out[r * n + c] = B(v);
    }
}
__global__ void addPosition(B *x, const B *table, int h, int w) {
    int r = blockIdx.x;
    float u = (r % h + .5f) * 32 / h - .5f, v = (r / h + .5f) * 32 / w - .5f;
    int left = floorf(u), top = floorf(v);
    for (int j = threadIdx.x; j < W; j += 256) {
        float f = 0;
        for (int y = top; y <= top + 1; y++)
            for (int a = left; a <= left + 1; a++)
                if (y >= 0 && y < 32 && a >= 0 && a < 32)
                    f += float(table[(y * 32 + a) * W + j]) * (1.f - fabsf(a - u)) * (1.f - fabsf(y - v));
        x[r * W + j] = B(float(x[r * W + j]) + f);
    }
}
__device__ float reduce(float v) {
    for (int i = 16; i; i >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, i);
    return v;
}
__global__ void layerNorm(const B *x, B *y, const B *gamma, const B *beta) {
    __shared__ float total[8], squares[8];
    int tid = threadIdx.x, base = blockIdx.x * W;
    float a = 0, b = 0;
    for (int j = tid; j < W; j += 256) {
        float f = float(x[base + j]);
        a += f;
        b += f * f;
    }
    a = reduce(a);
    b = reduce(b);
    if (tid % 32 == 0) {
        total[tid / 32] = a;
        squares[tid / 32] = b;
    }
    __syncthreads();
    int lane = tid % 32;
    float mean = reduce(lane < 8 ? total[lane] : 0) / W;
    float inv = rsqrtf(fmaxf(0.f, reduce(lane < 8 ? squares[lane] : 0) / W - mean * mean) + 1.e-5f);
    for (int j = tid; j < W; j += 256)
        y[base + j] = B((float(x[base + j]) - mean) * inv * float(gamma[j]) + float(beta[j]));
}
__global__ void rope(B *qkv, int width, int dim) {
    int r = blockIdx.x;
    for (int i = threadIdx.x; i < dim; i += 256) {
        int d = i % 48;
        int j = r * dim * 3 + i / 48 * 96 + d;
        float angle = (1 + (d < 24 ? r % width : r / width)) / powf(10000.f, float(d % 24) / 24);
        float a = float(qkv[j]), b = float(qkv[j + 48]);
        qkv[j] = B(a * cosf(angle) - b * sinf(angle));
        qkv[j + 48] = B(a * sinf(angle) + b * cosf(angle));
    }
}
// dim is the local packed embedding width (3*dim rows per token); a TP rank
// runs only its own heads, and each head's result is independent.
__global__ void attention(const B *x, B *out, int height, int width, bool local, int dim, B *peer = nullptr) {
    int r = blockIdx.y, h = blockIdx.x;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int startX = local ? r % width / 32 * 32 : 0, startY = local ? r / width / 32 * 32 : 0;
    int nx = local ? min(width - startX, 32) : width, ny = local ? min(height - startY, 32) : height;
    float q[3], acc[3] = {}, den = 0, mx = -INFINITY;
    for (int j = 0; j < 3; j++)
        q[j] = float(x[r * 3 * dim + h * 96 + j * 32 + lane]);
    for (int i = warp; i < nx * ny; i += 4) {
        int pos = (startY + i / nx) * width + startX + i % nx;
        auto k = x + pos * 3 * dim + dim + h * 96 + lane;
        float score = 0;
        for (int j = 0; j < 3; j++)
            score += q[j] * float(k[32 * j]);
        score = reduce(score) * 0.10206207261596575f;
        float next = fmaxf(mx, score), a = __expf(mx - next), b = __expf(score - next);
        mx = next;
        den = den * a + b;
        for (int j = 0; j < 3; j++)
            acc[j] = acc[j] * a + float(k[dim + 32 * j]) * b;
    }
    __shared__ float partial[4][98];
    for (int j = 0; j < 3; j++)
        partial[warp][lane + 32 * j] = acc[j];
    if (!lane) {
        partial[warp][96] = mx;
        partial[warp][97] = den;
    }
    __syncthreads();
    if (threadIdx.x >= 96)
        return;
    mx = -INFINITY;
    den = 0;
    for (int i = 0; i < 4; i++)
        mx = fmaxf(mx, partial[i][96]);
    float sum = 0;
    for (int i = 0; i < 4; i++) {
        float w = __expf(partial[i][96] - mx);
        sum += partial[i][threadIdx.x] * w;
        den += partial[i][97] * w;
    }
    int dst = r * W + h * 96 + threadIdx.x;
    out[dst] = B(sum / den);
    if (peer)
        peer[dst] = B(sum / den);
}
__global__ void fold(const B *src, B *dst, int width) {
    int r = blockIdx.x / width, c = blockIdx.x % width;
    int base = (r / 2 * (width / 2) + c / 2) * 4 * W + r % 2 * 2 + c % 2;
    for (int j = threadIdx.x; j < W; j += 256)
        dst[base + 4 * j] = src[blockIdx.x * W + j];
}
void visionGemm(Device &d, B *in, const B *weight, const B *bias, B *out, int n, int cols, int k,
                bool gelu = false, bool add = false) {
    if (d.gg.projector == GGLayout::Native && weight != d.vision.embedding) {
        require(ggLinear(d, weight, in, out, n, cols, k, {cols, false, bias, gelu, add}),
                "Missing GGUF projector");
        return;
    }
#ifdef FASTMUSE_SM75
    if (d.gg.projector == GGLayout::Q8Tiles && weight != d.vision.embedding) {
        dim3 grid(cols / 64, (n + 15) / 16);
        multiply<true><<<grid, 128, 0, d.stream>>>(in, weight, bias, out, n, cols, k, gelu, add);
    } else if (FASTMUSE_SM == 75 && cols % 128 == 0 && k % 8 == 0) {
        constexpr int R = 8;
        dim3 grid(cols / 128, (n + 16 * R - 1) / (16 * R));
        multiplyRows<R><<<grid, 256, 0, d.stream>>>(in, weight, bias, out, n, cols, k, gelu, add);
    } else {
        dim3 grid(cols / 64, (n + 15) / 16);
        multiply<false><<<grid, 128, 0, d.stream>>>(in, weight, bias, out, n, cols, k, gelu, add);
    }
#else
    dim3 grid(cols / 64, (n + 15) / 16);
    multiply<false><<<grid, 128, 0, d.stream>>>(in, weight, bias, out, n, cols, k, gelu, add);
#endif
}
#if FASTMUSE_SM == 75
// SM75 BF16 vision TP. Each rank computes a disjoint range of output
// channels and publishes them directly into the peer's next input. No
// dot product crosses ranks, so the single-device order is preserved.
void encodeFrameTp(Device &d, int slot, int offset, int h, int w) {
    auto &mv = d.vision;
    auto &peer = *d.peer;
    auto &pv = peer.vision;
    const int n = h * w;
    constexpr int localW = W / 2, localHeads = 16 / 2;

    auto on = [](Device &r) { GPU(cudaSetDevice(r.device)); };
    // Enqueue the same stage on both ranks' streams, then return to the primary.
    auto both = [&](auto fn) {
        on(d);
        fn(d, mv);
        on(peer);
        fn(peer, pv);
        on(d);
    };
    auto project = [&](int layer, int j, int cols, int k, int left) {
        both([&](Device &r, Vision &v) {
            const bool main = &r == &d;
            auto &o = main ? pv : mv;
            const auto &l = v.layer[layer];
            const int start = main ? 0 : left, width = main ? left : cols - left;
            const B *x = j == 1 ? v.att : j == 2 ? v.normal : v.mid;
            B *dst = j == 2 ? v.mid : v.hidden;
            B *remote = j == 2 ? o.mid : o.hidden;
            dim3 grid(width / 128, (n + 127) / 128);
            multiplyRows<8, true><<<grid, 256, 0, r.stream>>>(
                x, l.weight[j], l.bias[j], dst + start, n, width, k, j == 2, j != 2, remote + start, cols);
        });
        exchangeBarrier(d);
    };
    on(d);
    patches<<<n, 256, 0, d.stream>>>(mv.pixels, mv.mid, w, h, Patch);
    visionGemm(d, mv.mid, mv.embedding, nullptr, mv.normal, n, W, Patch, false);
    // Legacy Glimmer samples the table in xy order; 1.5 uses ij indexing.
    addPosition<<<n, 256, 0, d.stream>>>(mv.normal, mv.pos, mv.ijPositions ? w : h, mv.ijPositions ? h : w);
    layerNorm<<<n, 256, 0, d.stream>>>(mv.normal, mv.hidden, mv.pre, mv.preBias);
    forkPeer(d);
    copyPeerBytes(peer, mv.hidden, pv.hidden, n * W / 8);
    on(d);
    exchangeBarrier(d);
    for (int i = 0; i < VisionDepth; i++) {
        both([&](Device &r, Vision &v) {
            layerNorm<<<n, 256, 0, r.stream>>>(v.hidden, v.normal, v.layer[i].norm[0], v.layer[i].shift[0]);
        });
        both([&](Device &r, Vision &v) {
            visionGemm(r, v.normal, v.layer[i].weight[0], v.layer[i].bias[0], v.packed, n, 3 * localW, W, false);
        });
        both([&](Device &r, Vision &v) {
            rope<<<n, 256, 0, r.stream>>>(v.packed, w, localW);
        });
        both([&](Device &r, Vision &v) {
            bool local = i % 4 != 3 && i != 49;
            const int first = &r == &d ? 0 : localW;
            auto &o = &r == &d ? pv : mv;
            attention<<<dim3(localHeads, n), 128, 0, r.stream>>>(
                v.packed, v.att + first, h, w, local, localW, o.att + first);
        });
        exchangeBarrier(d);
        project(i, 1, W, W, VisionOutMain);
        both([&](Device &r, Vision &v) {
            layerNorm<<<n, 256, 0, r.stream>>>(v.hidden, v.normal, v.layer[i].norm[1], v.layer[i].shift[1]);
        });
        project(i, 2, VisionMLP, W, VisionMlpMain);
        project(i, 3, W, VisionMLP, VisionOutMain);
    }
    // The adapter has one full copy on the peer rank.
    on(peer);
    layerNorm<<<n, 256, 0, peer.stream>>>(pv.hidden, pv.normal, pv.post, pv.postBias);
    fold<<<n, 256, 0, peer.stream>>>(pv.normal, pv.hidden, w);
    const int m = n / 4;
    visionGemm(peer, pv.hidden, pv.fc1, nullptr, pv.mid, m, 4096, 4 * W, true);
    visionGemm(peer, pv.mid, pv.fc2, nullptr, pv.normal, m, 4096, 4096, true);
    visionGemm(peer, pv.normal, pv.project, nullptr, pv.features + (size_t(slot) * pv.limit + offset) * H,
               m, H, 4096);
    GPU(cudaPeekAtLastError());
    joinPeer(d);
    GPU(cudaPeekAtLastError());
}
#endif
} // namespace
void encodeFrame(Device &d, int slot, int offset, int h, int w) {
#if FASTMUSE_SM == 75
    if (d.vision.tp) {
        encodeFrameTp(d, slot, offset, h, w);
        return;
    }
#endif
    auto &v = d.vision;
    int n = h * w;
    auto stream = d.stream;
    int cols = v.mergedPatch ? Patch / 2 : Patch;
    patches<<<n, 256, 0, stream>>>(v.pixels, v.mid, w, h, cols);
    visionGemm(d, v.mid, v.embedding, nullptr, v.normal, n, W, cols);
    // Legacy Glimmer samples the table in xy order. Glimmer 1.5 uses
    // row-major ij indexing, significant for non-square patch grids.
    addPosition<<<n, 256, 0, stream>>>(v.normal, v.pos, v.ijPositions ? w : h, v.ijPositions ? h : w);
    layerNorm<<<n, 256, 0, stream>>>(v.normal, v.hidden, v.pre, v.preBias);
    for (int i = 0; i < VisionDepth; i++) {
        const auto &l = v.layer[i];
        // Use the idle language GEMM scratch on this stream. Q/K/V can
        // use different formats and occupy consecutive rows in the same buffer.
        auto weight = [&](int index, int size) {
            if (l.weight[index])
                return l.weight[index];
            auto *base = static_cast<B *>(d.t.blasSpace);
            for (int j = 0; j < (index ? 1 : 3); ++j)
                expandProjection<<<(size + 255) / 256, 256, 0, stream>>>(
                    l.packed[index ? index + 2 : j], base + j * size, size);
            return base;
        };
        layerNorm<<<n, 256, 0, stream>>>(v.hidden, v.normal, l.norm[0], l.shift[0]);
        visionGemm(d, v.normal, weight(0, W * W), l.bias[0], v.packed, n, W * 3, W);
        rope<<<n, 256, 0, stream>>>(v.packed, w, W);
        attention<<<dim3(16, n), 128, 0, stream>>>(v.packed, v.att, h, w, i % 4 != 3 && i != 49, W);
        visionGemm(d, v.att, weight(1, W * W), l.bias[1], v.hidden, n, W, W, false, true);
        layerNorm<<<n, 256, 0, stream>>>(v.hidden, v.normal, l.norm[1], l.shift[1]);
        visionGemm(d, v.normal, weight(2, VisionMLP * W), l.bias[2], v.mid, n, VisionMLP, W, true);
        visionGemm(d, v.mid, weight(3, VisionMLP * W), l.bias[3], v.hidden, n, W, VisionMLP, false, true);
    }
    layerNorm<<<n, 256, 0, stream>>>(v.hidden, v.normal, v.post, v.postBias);
    fold<<<n, 256, 0, stream>>>(v.normal, v.hidden, w);
    n /= 4;
    visionGemm(d, v.hidden, v.fc1, nullptr, v.mid, n, 4096, 4 * W, true);
    visionGemm(d, v.mid, v.fc2, nullptr, v.packed, n, 4096, 4096, true);
    visionGemm(d, v.packed, v.project, nullptr, v.features + (size_t(slot) * v.limit + offset) * H, n, H, 4096);
    GPU(cudaPeekAtLastError());
}
} // namespace fastmuse
