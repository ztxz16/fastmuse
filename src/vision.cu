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
__global__ void rope(B *qkv, int width) {
    int r = blockIdx.x;
    for (int i = threadIdx.x; i < W; i += 256) {
        int d = i % 48;
        int j = r * W * 3 + i / 48 * 96 + d;
        float angle = (1 + (d < 24 ? r % width : r / width)) / powf(10000.f, float(d % 24) / 24);
        float a = float(qkv[j]), b = float(qkv[j + 48]);
        qkv[j] = B(a * cosf(angle) - b * sinf(angle));
        qkv[j + 48] = B(a * sinf(angle) + b * cosf(angle));
    }
}
__global__ void attention(const B *x, B *out, int height, int width, bool local) {
    int r = blockIdx.y, h = blockIdx.x;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int startX = local ? r % width / 32 * 32 : 0, startY = local ? r / width / 32 * 32 : 0;
    int nx = local ? min(width - startX, 32) : width, ny = local ? min(height - startY, 32) : height;
    float q[3], acc[3] = {}, den = 0, mx = -INFINITY;
    for (int j = 0; j < 3; j++)
        q[j] = float(x[r * 3 * W + h * 96 + j * 32 + lane]);
    for (int i = warp; i < nx * ny; i += 4) {
        int pos = (startY + i / nx) * width + startX + i % nx;
        auto k = x + pos * 3 * W + W + h * 96 + lane;
        float score = 0;
        for (int j = 0; j < 3; j++)
            score += q[j] * float(k[32 * j]);
        score = reduce(score) * 0.10206207261596575f;
        float next = fmaxf(mx, score), a = __expf(mx - next), b = __expf(score - next);
        mx = next;
        den = den * a + b;
        for (int j = 0; j < 3; j++)
            acc[j] = acc[j] * a + float(k[W + 32 * j]) * b;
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
    out[r * W + h * 96 + threadIdx.x] = B(sum / den);
}
__global__ void fold(const B *src, B *dst, int width) {
    int r = blockIdx.x / width, c = blockIdx.x % width;
    int base = (r / 2 * (width / 2) + c / 2) * 4 * W + r % 2 * 2 + c % 2;
    for (int j = threadIdx.x; j < W; j += 256)
        dst[base + 4 * j] = src[blockIdx.x * W + j];
}
} // namespace
void encodeFrame(Device &d, int slot, int offset, int h, int w) {
    auto &v = d.vision;
    int n = h * w;
    auto stream = d.stream;
    auto gemm = [&](B *in, B *weight, B *out, int cols, int k, B *bias = nullptr, bool gelu = false,
                    bool add = false) {
        if (d.gg.projector == GGLayout::Native && weight != v.embedding) {
            require(ggLinear(d, weight, in, out, n, cols, k, {cols, false, bias, gelu, add}),
                    "Missing GGUF projector");
            return;
        }
        dim3 grid(cols / 64, (n + 15) / 16);
#ifdef FASTMUSE_SM75
        if (d.gg.projector == GGLayout::Q8Tiles && weight != v.embedding)
            multiply<true><<<grid, 128, 0, stream>>>(in, weight, bias, out, n, cols, k, gelu, add);
        else
#endif
            multiply<false><<<grid, 128, 0, stream>>>(in, weight, bias, out, n, cols, k, gelu, add);
    };
    int cols = v.mergedPatch ? Patch / 2 : Patch;
    patches<<<n, 256, 0, stream>>>(v.pixels, v.mid, w, h, cols);
    gemm(v.mid, v.embedding, v.normal, W, cols);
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
        gemm(v.normal, weight(0, W * W), v.packed, W * 3, W, l.bias[0]);
        rope<<<n, 256, 0, stream>>>(v.packed, w);
        attention<<<dim3(16, n), 128, 0, stream>>>(v.packed, v.att, h, w, i % 4 != 3 && i != 49);
        gemm(v.att, weight(1, W * W), v.hidden, W, W, l.bias[1], false, true);
        layerNorm<<<n, 256, 0, stream>>>(v.hidden, v.normal, l.norm[1], l.shift[1]);
        gemm(v.normal, weight(2, VisionMLP * W), v.mid, VisionMLP, W, l.bias[2], true);
        gemm(v.mid, weight(3, VisionMLP * W), v.hidden, W, VisionMLP, l.bias[3], false, true);
    }
    layerNorm<<<n, 256, 0, stream>>>(v.hidden, v.normal, v.post, v.postBias);
    fold<<<n, 256, 0, stream>>>(v.normal, v.hidden, w);
    n /= 4;
    gemm(v.hidden, v.fc1, v.mid, 4096, 4 * W, nullptr, true);
    gemm(v.mid, v.fc2, v.packed, 4096, 4096, nullptr, true);
    gemm(v.packed, v.project, v.features + (size_t(slot) * v.limit + offset) * H, H, 4096);
    GPU(cudaPeekAtLastError());
}
} // namespace fastmuse
