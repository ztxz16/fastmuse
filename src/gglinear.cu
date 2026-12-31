#include <fastllm_runtime/paths.h>
#include "device.cuh"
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

#include "ggint8.cuh"
#if FASTMUSE_SM >= 80
#include "ggmma.cuh"
#elif FASTMUSE_SM == 75
#include "ggtiles75.cuh"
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

template <Type T> constexpr bool hasPackedDot =
    T == Q4_K || T == Q8_0 || T == Q2_0 || T == Q2_K || isIQ<T>;

// Return the K offset of the first four values. Q4_K stores the
// next four in the high nibbles, 32 columns after the first four.
template <Type T> __device__ __forceinline__ int unpack8(const uint8_t *w, int lane, float (&values)[8]) {
    static_assert(a8Supported<T>);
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
    } else if constexpr (T == Q4_K) {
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
    } else {
        // Reuse packed codebook lookups and scales across eight BF16 values.
        // Only Q4_K uses two non-contiguous groups.
        constexpr auto f = format(T);
        offset = lane * 8;
        const auto *p = w + offset / f.block * f.bytes;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            auto v = a8Weights<T>(p, (offset % f.block) / 32, offset % 32 + i * 4);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                values[i * 4 + j] = v.d * int8_t(unsigned(v.q) >> (8 * j)) + v.offset;
        }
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
    int row = Rows == 1 ? 0 : blockIdx.y * Rows;
    float acc[Rows]{};
    w += c * pitch;
    constexpr int bytes = 256 / format(T).block * format(T).bytes;
    // Overlap independent codebook reads without changing BF16 accumulation order.
#pragma unroll (Rows == 1 && isIQ<T> ? 2 : 1)
    for (int first = 0; first < k; first += 256, w += bytes) {
        float values[8];
        int offset = unpack8<T>(w, lane, values);
#pragma unroll
        for (int r = 0; r < Rows; r++) {
            if (Rows > 1 && row + r >= m)
                continue;
            const B *in = x + size_t(row + r) * k + first + offset;
            union {
                uint4 packed;
                uint2 halves[2];
                B b[8];
            } input;
            if constexpr (Rows == 1 && isIQ<T>) {
                input.packed = *reinterpret_cast<const uint4 *>(in);
            } else {
                input.halves[0] = *reinterpret_cast<const uint2 *>(in);
                input.halves[1] = *reinterpret_cast<const uint2 *>(in + (T == Q4_K ? 32 : 4));
            }
#pragma unroll
            for (int i = 0; i < 4; i++) {
                acc[r] += values[i] * float(input.b[i]);
                acc[r] += values[i + 4] * float(input.b[i + 4]);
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

// Transpose each 8x32 activation group once. Each lane then gets the same
// eight columns as dot(), in the same order, with a single vector load.
__global__ void packStripes(const B *x, uint4 *dst, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    x += i / 32 * 256 + i % 32;
    union {
        uint4 data;
        B v[8];
    } packed;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        packed.v[j] = x[32 * j];
    dst[i] = packed.data;
}

// Decode four columns 32 apart from one half of a K block. The upper bits
// and scales are shared. Both block layouts have only two-byte alignment.
template <Type T>
__device__ __forceinline__ void unpackStripe(const uint8_t *w, int lane, int half, float *v) {
    if constexpr (T == Q3_K) {
        unsigned lo = w[32 + 32 * half + lane], hi = w[lane] >> (4 * half);
        float d = fp16(w + 108);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int s = 2 * i + lane / 16;
            int a = (w[96 + s] >> (4 * half)) & 15;
            int b = (w[104 + s % 4] >> (4 * half + 2 * (s / 4))) & 3;
            int q = ((lo >> (2 * i)) & 3) | (((hi >> i) & 1) << 2);
            v[i] = d * (a + 16 * b - 32) * (q - 4);
        }
    } else if constexpr (T == Q6_K) {
        unsigned hi = w[128 + 32 * half + lane];
        float d = fp16(w + 208);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int lo = w[64 * half + 32 * (i % 2) + lane] >> (4 * (i / 2));
            int q = (lo & 15) | (((hi >> (2 * i)) & 3) << 4);
            v[i] = d * int8_t(w[192 + 8 * half + 2 * i + lane / 16]) * (q - 32);
        }
    } else {
        static_assert(T == Q4_0);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            v[i] = unpack<T>(w, 128 * half + 32 * i + lane);
    }
}

template <Type T, int Rows>
__global__ void stripedDot(const uint8_t *w, size_t pitch, const uint4 *x, Output out, int m, int n, int k) {
    int c = blockIdx.x * 4 + threadIdx.x / 32;
    if (c >= n)
        return;
    int lane = threadIdx.x % 32;
    float acc[Rows]{};
    w += c * pitch;
    constexpr int bytes = 256 / format(T).block * format(T).bytes;
#pragma unroll 2
    for (int first = 0; first < k; first += 256, w += bytes) {
        float values[8];
        unpackStripe<T>(w, lane, 0, values);
        unpackStripe<T>(w, lane, 1, values + 4);
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (r >= m)
                continue;
            union {
                uint4 data;
                B v[8];
            } in;
            in.data = x[(size_t(r) * k + first) / 8 + lane];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                acc[r] += values[i] * float(in.v[i]);
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int s = 16; s; s /= 2)
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], s);
        if (!lane && r < m)
            out.put(r, c, acc[r]);
    }
}

// Several independent requests reuse the same unpacked coefficients. The last
// group reads and writes only real rows, including ragged verification tails.
template <Type T, int Rows = 4>
__global__ void dot(const uint8_t *w, size_t pitch, const B *x, Output out, int m, int n, int k) {
    int c = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (c >= n)
        return;
    int row = blockIdx.y * Rows;
    float acc[Rows]{};
    if constexpr (T == BF16 && Rows == 8) {
        // One coalesced 128-bit load per lane. Reuse each BF16 weight
        // across a verification tile without rounding the operands to FP16.
        for (int j = lane * 8; j < k; j += 256) {
            uint4 weights = *reinterpret_cast<const uint4 *>(w + c * pitch + j * 2);
#pragma unroll
            for (int r = 0; r < Rows; r++) {
                const auto *src = x + min(row + r, m - 1) * k + j;
                uint4 data = *reinterpret_cast<const uint4 *>(src);
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    acc[r] += float(reinterpret_cast<const B *>(&weights)[i]) *
                              float(reinterpret_cast<const B *>(&data)[i]);
            }
        }
    } else {
        for (int j = lane; j < k; j += 32) {
            float v = unpack<T>(w + c * pitch, j);
#pragma unroll
            for (int r = 0; r < Rows; r++)
                if (row + r < m)
                    acc[r] += v * float(x[size_t(row + r) * k + j]);
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; r++) {
#pragma unroll
        for (int s = 16; s; s /= 2)
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], s);
        if (!lane && row + r < m)
            out.put(row + r, c, acc[r]);
    }
}

// Reuse the prefill scratch buffer one output-channel tile at a time.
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
    if constexpr (T != Q4_K) {
        *reinterpret_cast<uint4 *>(out) = *reinterpret_cast<uint4 *>(v);
    } else {
        *reinterpret_cast<uint2 *>(out) = *reinterpret_cast<uint2 *>(v);
        *reinterpret_cast<uint2 *>(out + 32) = *reinterpret_cast<uint2 *>(v + 4);
    }
}

template <Type T>
bool prefillGemm(Device &d, const uint8_t *w, size_t pitch, B *x, Output out, int m, int n, int k, bool mma) {
    return panelProject(d, x, out.data, m, n, k, out.stride, [&](int r, int rows, B *buf) {
        int groups = rows * k / 256;
        if constexpr (T == Q4_K || T == Q8_0 || T == Q4_0) {
            if (mma) {
                ggmma::expand<T><<<groups / 16, 256, 0, d.stream>>>(reinterpret_cast<const uint4 *>(w + r * pitch),
                                                                    buf, k / 256);
                return;
            }
        }
        unpackTile<T><<<(groups + 7) / 8, 256, 0, d.stream>>>(w + r * pitch, buf, groups);
    });
}
#endif

// Shared-memory fallback for unseen graph bindings and shorter sequences.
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
    constexpr bool packed = hasPackedDot<T>;
    constexpr bool striped = T == Q3_K || T == Q6_K;
    constexpr int depth = packed || striped ? 128 : 32;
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
                        outTile[t + (T == Q4_K ? 32 : 4)] = coefficient(values[t + 4]);
                    }
                } else {
                    *reinterpret_cast<uint4 *>(b + i * ld + j) = {};
                }
            }
        } else if constexpr (striped) {
            for (int i = warp; i < 64; i += 4) {
                float values[4]{};
                if (col + i < n)
                    unpackStripe<T>(w + (col + i) * pitch + (z / 256) * format(T).bytes, lane,
                                    (z / 128) % 2, values);
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    int j = lane + 32 * t;
                    a[i * ld + j] = Operand(row + i < m ? float(x[size_t(row + i) * k + z + j]) : 0.f);
                    b[i * ld + j] = coefficient(values[t]);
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
        HANDLE(Q2_0);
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

#if FASTMUSE_SM == 75
void ggUnpackInt(gguf::Type type, const uint8_t *src, void *dst, int elements, int k, cudaStream_t stream,
                 float *offsets) {
    require(!ggOffsetStep(type) || offsets, "Missing GGUF offset workspace");
    dispatch(type, [&](auto tag) {
        constexpr Type t = decltype(tag)::value;
        if constexpr (ggGroupSize(t) != 0)
            gg75::groupInt<t><<<elements / 4096, 256, 0, stream>>>(
                src, static_cast<GGTile<ggGroupSize(t)> *>(dst), offsets, k);
    });
}
void ggUnpackHalf(gguf::Type type, const uint8_t *src, void *dst, int elements, int k, cudaStream_t stream) {
    dispatch(type, [&](auto tag) {
        constexpr Type t = decltype(tag)::value;
        if constexpr (gg75::supported<t>)
            gg75::expand<t><<<elements / 4096, 256, 0, stream>>>(src, static_cast<__half *>(dst), k);
    });
}
#endif

#if FASTMUSE_SM >= 75
void loadGGMma(gguf::Type type, const void *src, void *dst, size_t bytes, int k, int rope,
               cudaStream_t stream) {
    require(GGPart::canTile(type, k) && (!rope || rope == D) && bytes &&
                bytes % ((rope ? rope : 16) * gguf::rowBytes(type, k)) == 0,
            "Invalid GGUF MMA tile dimensions or type");
    void *mapped;
    GPU(cudaHostGetDevicePointer(&mapped, const_cast<void *>(src), 0));
    dim3 grid(k / 256, bytes / (16 * gguf::rowBytes(type, k)));
#if FASTMUSE_SM == 75
    dispatch(type, [&](auto tag) {
        constexpr Type t = decltype(tag)::value;
        if constexpr (gg75::supported<t>)
            gg75::pack<t><<<grid, 128, 0, stream>>>(static_cast<const uint8_t *>(mapped),
                                                    static_cast<uint8_t *>(dst), k / 256, rope);
    });
#else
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
#endif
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
#if FASTMUSE_SM == 75
    bool grouped = false;
#endif
    constexpr int maxA8Rows = FASTMUSE_SM == 75 ? 16 : 8;
    InputLayout prepared = InputLayout::None;
#ifndef FASTMUSE_SM75
    // A 65..127 row tail already has a 128-row allocation. Reuse that
    // prewarmed binding, without enabling extra workspace for small contexts.
    const bool tiledPrefill = opts.prefill && d.gg.prefill && panelRows(m, true) <= bucket(m);
#endif
    for (int offset = 0; offset < n; ++part) {
        require(part != d.gg.parts.end() && part->second.cols == k && part->second.rows <= n - offset,
                "Invalid GGUF projection span");
        const auto *w = static_cast<const uint8_t *>(part->first);
        int cols = part->second.rows;
        Output out{y + offset, opts.bias ? opts.bias + offset : nullptr, opts.stride ? opts.stride : n,
                   opts.gelu, opts.add};
        size_t pitch = gguf::rowBytes(part->second.type, k);
#ifndef FASTMUSE_SM75
        // A staged projection reads the host once, even for several verification rows.
        // Large prefill GEMMs use this workspace themselves. Fall back to direct mapped reads.
        if (part->second.host && !tiledPrefill &&
            cols * pitch <= (d.gg.prefill ? PanelBytes : BlasBytes)) {
            GPU(cudaMemcpyAsync(d.t.blasSpace, part->second.host, cols * pitch, cudaMemcpyHostToDevice, stream));
            w = static_cast<const uint8_t *>(d.t.blasSpace);
            prepared = InputLayout::None;
        }
#endif
#if FASTMUSE_SM >= 75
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
#if FASTMUSE_SM == 75
        if (m >= GgPanelMin && part->second.mma && !out.bias && !out.gelu && !out.add &&
            ggPanel75(d, part->second.type, w, pitch, x, out.data, m, cols, k, out.stride, nullptr, &grouped)) {
            flrt::paths::hit(flrt::paths::Gemm);
            offset += cols;
            continue;
        }
#endif
        dispatch(part->second.type, [&](auto tag) {
            constexpr Type t = decltype(tag)::value;
#if FASTMUSE_SM == 75
            if constexpr (gg75::supported<t>) {
                if (part->second.mma) {
                    flrt::paths::hit(flrt::paths::Tile);
                    if (m <= maxA8Rows && d.gg.a8)
                        gg75::launch<t, true>(d, w, x, out, m, cols, k, prepared);
                    else
                        gg75::launch<t, false>(d, w, x, out, m, cols, k, prepared);
                    return;
                }
            }
#endif
            const bool resident = d.t.blasSpace && !part->second.host && !part->second.mma;
            if constexpr (a8Supported<t>) {
                if (resident && m <= maxA8Rows && d.gg.a8 && k % format(t).block == 0 &&
                    size_t(m) * (k / 32) * sizeof(A8Block) <= BlasBytes) {
                    flrt::paths::hit(flrt::paths::PackedDot);
                    linearA8<t>(w, pitch, x, out, m, cols, k, stream, d.t.blasSpace, prepared);
                    return;
                }
#ifndef FASTMUSE_SM75
                // For short prompts MMA can reuse the original tiles without
                // writing and rereading an expanded BF16 panel.
                const bool panel = part->second.mma ? opts.prefill && d.gg.prefill && m >= MmaPrefillMin
                                                    : tiledPrefill;
                if (panel && k % 256 == 0 && !out.bias && !out.gelu &&
                    !out.add && prefillGemm<t>(d, w, pitch, x, out, m, cols, k, part->second.mma)) {
                    flrt::paths::hit(flrt::paths::Gemm);
                    return;
                }
#endif
            }
#if FASTMUSE_SM >= 80
            if constexpr (t == Q4_K || t == Q8_0 || t == Q4_0) {
                if (part->second.mma) {
                    flrt::paths::hit(flrt::paths::Tile);
                    ggmma::launch<t>(d, w, x, out, m, cols, k);
                    return;
                }
            }
#endif
            if constexpr (t == Q3_K || t == Q6_K || t == Q4_0) {
                if (resident && m <= 8 && k % 256 == 0 && size_t(m) * k * sizeof(B) <= BlasBytes) {
                    auto *packed = static_cast<uint4 *>(d.t.blasSpace);
                    if (prepared != InputLayout::Stripes) {
                        int count = m * k / 8;
                        packStripes<<<(count + 127) / 128, 128, 0, stream>>>(x, packed, count);
                        prepared = InputLayout::Stripes;
                    }
                    flrt::paths::hit(flrt::paths::PackedDot);
                    int blocks = (cols + 3) / 4;
                    if (m == 1)
                        stripedDot<t, 1><<<blocks, 128, 0, stream>>>(w, pitch, packed, out, m, cols, k);
                    else if (m <= 4)
                        stripedDot<t, 4><<<blocks, 128, 0, stream>>>(w, pitch, packed, out, m, cols, k);
                    else
                        stripedDot<t, 8><<<blocks, 128, 0, stream>>>(w, pitch, packed, out, m, cols, k);
                    return;
                }
            }
            if constexpr (hasPackedDot<t>) {
                if (m <= 32 && k % 256 == 0) {
                    flrt::paths::hit(flrt::paths::PackedDot);
                    // The single-row IQ vector load needs a 16-byte aligned input.
                    if (m == 1 && (!isIQ<t> || reinterpret_cast<uintptr_t>(x) % 16 == 0))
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
#if FASTMUSE_SM == 75
            if constexpr (t == BF16) {
                if (m > 4 && m <= 32 && k % 256 == 0 && !(reinterpret_cast<uintptr_t>(x) % 16) &&
                    !(reinterpret_cast<uintptr_t>(w) % 16)) {
                    flrt::paths::hit(flrt::paths::GenericDot);
                    dot<t, 8>
                        <<<dim3((cols + 3) / 4, (m + 7) / 8), 128, 0, stream>>>(w, pitch, x, out, m, cols, k);
                    return;
                }
            }
#endif
            const bool scalar = m <= 8 || t == F32 || k % 32 || (hasPackedDot<t> && k % 128);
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
