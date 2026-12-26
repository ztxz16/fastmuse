#include <fastllm_runtime/paths.h>
#include "core.h"
#include "ggdecode.cuh"
#include <mma.h>

namespace fastmuse {
namespace {
using namespace gguf;
namespace wm = nvcuda::wmma;

struct Output {
    B *data;
    const B *bias;
    int stride;
    bool gelu, add;

    __device__ void put(int row, int col, float v) const {
        auto &dst = data[size_t(row) * stride + col];
        if (bias)
            v += float(bias[col]);
        if (gelu)
            v *= .5f * (1.f + erff(v * .70710678118f));
        if (add)
            v += float(dst);
        dst = B(v);
    }
};

#if FASTMUSE_SM == 120
#include "ggmma.cuh"
#endif

template <Type T>
__global__ void gather(const uint8_t *w, size_t pitch, const Row *rows, B *out, int width, const B *features,
                       int limit) {
    int r = blockIdx.x;
    Row src = rows[width ? r / width : r];
    int token = width && r % width ? Mask : src.id;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        B &v = out[size_t(r) * H + i];
        if (!width && src.feature >= 0)
            v = features[(size_t(src.slot) * limit + src.feature) * H + i];
        else
            v = B(unpack<T>(w + size_t(token) * pitch, i));
    }
}

// Return the K offset of the first four values. Q4_K stores the
// next four in the high nibbles, 32 columns after the first four.
template <Type T> __device__ __forceinline__ int unpack8(const uint8_t *w, int lane, float (&values)[8]) {
    static_assert(T == Q4_K || T == Q8_0);
    int offset;
    if constexpr (T == Q8_0) {
        const uint8_t *p = w + lane / 4 * 34;
        auto *q = reinterpret_cast<const uint16_t *>(p + 2 + lane % 4 * 8);
        float d = fp16(p);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            unsigned v = q[i];
            values[i * 2] = d * int8_t(v);
            values[i * 2 + 1] = d * int8_t(v >> 8);
        }
        offset = lane * 8;
    } else {
        const auto *sc = w + 4;
        unsigned q = reinterpret_cast<const unsigned *>(w + 16)[lane];
        int group = lane / 8 * 2;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int g = group + i;
            int ds = g < 4 ? sc[g] & 63 : (sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4);
            int dm = g < 4 ? sc[g + 4] & 63 : (sc[g + 4] >> 4) | ((sc[g] >> 6) << 4);
            float d = fp16(w) * ds, bias = fp16(w + 2) * dm;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                values[i * 4 + j] = d * ((q >> (8 * j + 4 * i)) & 15) - bias;
        }
        offset = group * 32 + lane % 8 * 4;
    }
    return offset;
}

// A warp consumes a complete 256-column group at once. Each lane can
// reuse the block metadata for eight products and the whole verification
// prefix. The Q8_0 payload is only two-byte aligned in the file.
template <Type T, int Rows>
__global__ void packedDot(const uint8_t *w, size_t pitch, const B *x, Output out, int m, int n, int k) {
    int c = blockIdx.x * 4 + threadIdx.x / 32;
    if (c >= n)
        return;
    int lane = threadIdx.x % 32;
    int row = blockIdx.y * Rows;
    float acc[Rows]{};
    w += c * pitch;
    constexpr int bytes = 256 / format(T).block * format(T).bytes;
    for (int first = 0; first < k; first += 256, w += bytes) {
        float values[8];
        int offset = unpack8<T>(w, lane, values);
#pragma unroll
        for (int r = 0; r < Rows; r++) {
            if (row + r >= m)
                continue;
            const B *in = x + size_t(row + r) * k + first + offset;
            union {
                uint2 packed;
                B b[4];
            } lo, hi;
            lo.packed = *reinterpret_cast<const uint2 *>(in);
            hi.packed = *reinterpret_cast<const uint2 *>(in + (T == Q8_0 ? 4 : 32));
#pragma unroll
            for (int i = 0; i < 4; i++) {
                acc[r] += values[i] * float(lo.b[i]);
                acc[r] += values[i + 4] * float(hi.b[i]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; r++) {
#pragma unroll
        for (int step = 16; step; step /= 2)
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], step);
        if (!lane && row + r < m)
            out.put(row + r, c, acc[r]);
    }
}

// Four independent requests reuse the same unpacked coefficients. The last
// group reads and writes only real rows, including ragged verification tails.
template <Type T>
__global__ void dot(const uint8_t *w, size_t pitch, const B *x, Output out, int m, int n, int k) {
    int c = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (c >= n)
        return;
    int row = blockIdx.y * 4;
    float acc[4]{};
    for (int j = lane; j < k; j += 32) {
        float v = unpack<T>(w + c * pitch, j);
#pragma unroll
        for (int r = 0; r < 4; r++)
            if (row + r < m)
                acc[r] += v * float(x[size_t(row + r) * k + j]);
    }
#pragma unroll
    for (int r = 0; r < 4; r++) {
#pragma unroll
        for (int s = 16; s; s /= 2)
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], s);
        if (!lane && row + r < m)
            out.put(row + r, c, acc[r]);
    }
}

// Stage only one K slice per CTA. No dequantized matrix is materialized
// in global memory. Accumulation, bias and the optional vision epilogue are FP32.
#ifndef FASTMUSE_SM75
template <Type T> __global__ void unpackTile(const uint8_t *w, B *dst, int groups) {
    constexpr int bytes = 256 / format(T).block * format(T).bytes;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int group = i / 32;
    if (group >= groups)
        return;
    float values[8];
    int offset = unpack8<T>(w + size_t(group) * bytes, i % 32, values);
    B *out = dst + group * 256 + offset;
    alignas(16) B v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        v[j] = B(values[j]);
    if constexpr (T == Q8_0) {
        *reinterpret_cast<uint4 *>(out) = *reinterpret_cast<uint4 *>(v);
    } else {
        *reinterpret_cast<uint2 *>(out) = *reinterpret_cast<uint2 *>(v);
        *reinterpret_cast<uint2 *>(out + 32) = *reinterpret_cast<uint2 *>(v + 4);
    }
}

template <Type T>
bool prefillGemm(Device &d, const uint8_t *w, size_t pitch, B *x, Output out, int m, int n, int k, bool mma) {
    const int step = GGTileBytes / sizeof(B) / k / 128 * 128;
    if (!step)
        return false;
    for (int r = 0; r < n; r += step) {
        int rows = std::min(n - r, step);
        auto graph = ggGemm(d, x, out.data + r, m, rows, k, out.stride);
        if (!graph)
            return false;
        int groups = rows * k / 256;
#if FASTMUSE_SM == 120
        if (mma)
            ggmma::expand<T><<<groups / 16, 256, 0, d.stream>>>(reinterpret_cast<const uint4 *>(w + r * pitch),
                                                                static_cast<B *>(d.t.blasSpace), k / 256);
        else
#endif
            unpackTile<T><<<(groups + 7) / 8, 256, 0, d.stream>>>(w + r * pitch,
                                                                  static_cast<B *>(d.t.blasSpace), groups);
        GPU(cudaGraphLaunch(graph, d.stream));
    }
    return true;
}
#endif

template <Type T>
__global__ void tile(const uint8_t *w, size_t pitch, const B *x, Output out, int m, int n, int k) {
#if __CUDA_ARCH__ >= 800
    using Operand = B;
#else
    using Operand = __half;
#endif
    auto coefficient = [](float v) {
#if FASTMUSE_SM == 70
        // Keep BF16 model rounding before adapting the operand to Volta's
        // FP16 Tensor Cores. Direct FP32 -> FP16 can double-round on output.
        v = float(B(v));
#endif
        return Operand(v);
    };
    constexpr bool packed = T == Q4_K || T == Q8_0;
    constexpr int depth = packed ? 128 : 32;
    constexpr int ld = depth + 8;
    __shared__ __align__(32) Operand a[64 * ld], b[64 * ld];
    __shared__ __align__(32) float tmp[4][256];
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int row = blockIdx.y * 64, col = blockIdx.x * 64;
    int r0 = warp / 2 * 32, c0 = warp % 2 * 32;
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[2][2];
    for (auto &pair : acc)
        for (auto &f : pair)
            wm::fill_fragment(f, 0.f);
    for (int z = 0; z < k; z += depth) {
        if constexpr (packed) {
            constexpr int bytes = 256 / format(T).block * format(T).bytes;
            for (int i = tid / 16; i < 64; i += 8) {
                int j = (tid % 16) * 8;
                auto *dst = a + i * ld + j;
                if (row + i < m) {
                    const B *src = x + size_t(row + i) * k + z + j;
#if __CUDA_ARCH__ >= 800
                    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(src);
#else
#pragma unroll
                    for (int t = 0; t < 8; ++t)
                        dst[t] = __float2half(float(src[t]));
#endif
                } else {
                    *reinterpret_cast<uint4 *>(dst) = {};
                }
                if (col + i < n) {
                    const uint8_t *p = w + (col + i) * pitch + (z / 256) * bytes;
                    float values[8];
                    int o = unpack8<T>(p, (z % 256) / 8 + tid % 16, values) - z % 256;
                    auto *outTile = b + i * ld + o;
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        outTile[t] = coefficient(values[t]);
                        outTile[t + (T == Q8_0 ? 4 : 32)] = coefficient(values[t + 4]);
                    }
                } else {
                    *reinterpret_cast<uint4 *>(b + i * ld + j) = {};
                }
            }
        } else {
            for (int i = warp; i < 64; i += 4) {
                a[i * ld + lane] = Operand(row + i < m ? float(x[size_t(row + i) * k + z + lane]) : 0.f);
                b[i * ld + lane] = coefficient(col + i < n ? unpack<T>(w + (col + i) * pitch, z + lane) : 0.f);
            }
        }
        __syncthreads();
#pragma unroll
        for (int s = 0; s < depth; s += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, Operand, wm::row_major> lhs[2];
            wm::fragment<wm::matrix_b, 16, 16, 16, Operand, wm::col_major> rhs[2];
#pragma unroll
            for (int i = 0; i < 2; i++) {
                wm::load_matrix_sync(lhs[i], a + (r0 + i * 16) * ld + s, ld);
                wm::load_matrix_sync(rhs[i], b + (c0 + i * 16) * ld + s, ld);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    wm::mma_sync(acc[i][j], lhs[i], rhs[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            wm::store_matrix_sync(tmp[warp], acc[i][j], 16, wm::mem_row_major);
            __syncwarp();
            for (int l = lane; l < 256; l += 32) {
                int r = row + r0 + 16 * i + l / 16, c = col + c0 + 16 * j + l % 16;
                if (r < m && c < n)
                    out.put(r, c, tmp[warp][l]);
            }
            __syncwarp();
        }
    }
}

template <class Fn> void dispatch(Type type, Fn fn) {
#define HANDLE(t)                                                                                              \
    case t:                                                                                                    \
        return fn(std::integral_constant<Type, t>{})
    switch (type) {
        HANDLE(F32);
        HANDLE(F16);
        HANDLE(BF16);
        HANDLE(Q4_0);
        HANDLE(Q4_1);
        HANDLE(Q5_0);
        HANDLE(Q5_1);
        HANDLE(Q8_0);
        HANDLE(Q2_K);
        HANDLE(Q3_K);
        HANDLE(Q4_K);
        HANDLE(Q5_K);
        HANDLE(Q6_K);
        HANDLE(IQ1_S);
        HANDLE(IQ1_M);
        HANDLE(IQ2_XXS);
        HANDLE(IQ2_XS);
        HANDLE(IQ2_S);
        HANDLE(IQ3_XXS);
        HANDLE(IQ3_S);
        HANDLE(IQ4_NL);
        HANDLE(IQ4_XS);
    default:
        require(false, "Unsupported GGUF projection");
    }
#undef HANDLE
}
} // namespace

#if FASTMUSE_SM == 120
void loadGGMma(gguf::Type type, const void *src, void *dst, size_t bytes, int k, int rope,
               cudaStream_t stream) {
    require(GGPart::canTile(type, k) && (!rope || rope == D) && bytes &&
                bytes % ((rope ? rope : 16) * gguf::rowBytes(type, k)) == 0,
            "Invalid GGUF MMA tile dimensions or type");
    void *mapped;
    GPU(cudaHostGetDevicePointer(&mapped, const_cast<void *>(src), 0));
    dim3 grid(k / 256, bytes / (16 * gguf::rowBytes(type, k)));
    auto launch = [&](auto tag) {
        constexpr auto t = decltype(tag)::value;
        ggmma::pack<t><<<grid, t == Q8_0 ? 256 : 128, 0, stream>>>(static_cast<const uint8_t *>(mapped),
                                                                   static_cast<uint4 *>(dst), k / 256, rope);
    };
    if (type == Q4_K)
        launch(std::integral_constant<Type, Q4_K>{});
    else if (type == Q4_0)
        launch(std::integral_constant<Type, Q4_0>{});
    else
        launch(std::integral_constant<Type, Q8_0>{});
}
#endif

void ggEmbed(Device &d, const Row *rows, B *out, int m, int width) {
    dispatch(d.gg.embedding, [&](auto type) {
        gather<decltype(type)::value><<<m, 256, 0, d.stream>>>(reinterpret_cast<const uint8_t *>(d.model.embed),
                                                               gguf::rowBytes(type, H), rows, out, width,
                                                               d.vision.features, d.vision.limit);
    });
}

bool ggLinear(Device &d, const void *weights, B *x, B *y, int m, int n, int k, GGOptions opts) {
    auto stream = d.stream;
    auto part = d.gg.parts.find(weights);
    if (part == d.gg.parts.end())
        return false;
    for (int offset = 0; offset < n; ++part) {
        require(part != d.gg.parts.end() && part->second.cols == k && part->second.rows <= n - offset,
                "Invalid GGUF projection span");
        const auto *w = static_cast<const uint8_t *>(part->first);
        int cols = part->second.rows;
        Output out{y + offset, opts.bias ? opts.bias + offset : nullptr, opts.stride ? opts.stride : n,
                   opts.gelu, opts.add};
        size_t pitch = gguf::rowBytes(part->second.type, k);
#if FASTMUSE_SM == 120
        if (part->second.mma) {
            // Adjacent Q/K/V and Gate/Up slabs share a launch if no padding or
            // format boundary separates them. Submatrix keys stay addressable.
            while (offset + cols < n) {
                auto next = std::next(part);
                if (next == d.gg.parts.end() || next->first != w + cols * pitch || !next->second.mma ||
                    next->second.type != part->second.type || next->second.cols != k ||
                    offset + cols + next->second.rows > n)
                    break;
                part = next;
                cols += part->second.rows;
            }
        }
#endif
        dispatch(part->second.type, [&](auto tag) {
            constexpr Type t = decltype(tag)::value;
            if constexpr (t == Q4_K || t == Q8_0) {
#ifndef FASTMUSE_SM75
                // For short prompts MMA can reuse the original tiles without
                // writing and rereading an expanded BF16 panel.
                const int threshold = part->second.mma ? GGMmaPrefillMin : GGPrefillMin;
                if (opts.prefill && d.gg.prefill && m >= threshold && k % 256 == 0 && !out.bias && !out.gelu &&
                    !out.add && prefillGemm<t>(d, w, pitch, x, out, m, cols, k, part->second.mma)) {
                    flrt::paths::hit(flrt::paths::Gemm);
                    return;
                }
#endif
            }
#if FASTMUSE_SM == 120
            if constexpr (t == Q4_K || t == Q8_0 || t == Q4_0) {
                if (part->second.mma) {
                    flrt::paths::hit(flrt::paths::Tile);
                    ggmma::launch<t>(d, w, x, out, m, cols, k);
                    return;
                }
            }
#endif
            if constexpr (t == Q4_K || t == Q8_0) {
                if (m <= 32 && k % 256 == 0) {
                    flrt::paths::hit(flrt::paths::PackedDot);
                    if (m == 1)
                        packedDot<t, 1><<<(cols + 3) / 4, 128, 0, stream>>>(w, pitch, x, out, m, cols, k);
                    else if (m <= 4)
                        packedDot<t, 4><<<dim3((cols + 3) / 4, (m + 3) / 4), 128, 0, stream>>>(w, pitch, x, out,
                                                                                               m, cols, k);
                    else
                        packedDot<t, 8><<<dim3((cols + 3) / 4, (m + 7) / 8), 128, 0, stream>>>(w, pitch, x, out,
                                                                                               m, cols, k);
                    return;
                }
            }
            const bool scalar = m <= 8 || t == F32 || k % 32 || (t == Q8_0 && k % 128);
            flrt::paths::hit(scalar ? flrt::paths::GenericDot : flrt::paths::Tile);
            if (scalar)
                dot<t><<<dim3((cols + 3) / 4, (m + 3) / 4), 128, 0, stream>>>(w, pitch, x, out, m, cols, k);
            else
                tile<t>
                    <<<dim3((cols + 63) / 64, (m + 63) / 64), 128, 0, stream>>>(w, pitch, x, out, m, cols, k);
        });
        offset += cols;
    }
    return true;
}
} // namespace fastmuse
