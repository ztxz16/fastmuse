#pragma once

// Included by gglinear.cu after Output. One 16 x 256 tile occupies the
// original GGUF byte count. Each of the 16 rows has 16 bytes of metadata,
// followed collectively by warp-ordered pairs of 8-column fragments.
namespace ggmma {
using U = unsigned;
template <Type T> constexpr int pitch = format(T).bytes * (256 / format(T).block);
template <Type T> __device__ __forceinline__ U encode(const uint8_t *w, int j, int lane) {
    const uint8_t *q;
    int shift;
    if constexpr (T == Q4_K) {
        q = w + 16 + j / 2 * 32 + lane * 8;
        shift = 4 * (j % 2);
    } else {
        q = w + j * 18 + 2 + (lane % 2) * 8;
        shift = 4 * (lane / 2);
    }
    U v = 0;
#pragma unroll
    for (int t = 0; t < 8; ++t)
        v |= U((q[t] >> shift) & 15) << (4 * (t / 2) + 16 * (t % 2));
    return v;
}

template <Type T> __device__ __forceinline__ uint4 header(const uint8_t *p) {
    uint4 h{};
    if constexpr (T == Q4_K) {
        h.x = *reinterpret_cast<const U *>(p);
        auto *s = p + 4;
        // Store eight (scale, minimum) pairs in the original 96 bits.
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            U a = j < 4 ? s[j] & 63 : (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
            U b = j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
            U pair = a | b << 6;
            int bit = j * 12;
            if (bit < 32)
                h.y |= pair << bit;
            if (bit > 20 && bit < 64)
                h.z |= bit < 32 ? pair >> (32 - bit) : pair << (bit - 32);
            if (bit > 52)
                h.w |= bit < 64 ? pair >> (64 - bit) : pair << (bit - 64);
        }
    } else {
        auto *v = reinterpret_cast<uint16_t *>(&h);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            v[i] = word(p + i * format(T).bytes);
    }
    return h;
}

// Read the mapped upload window once. Q and K rows undergo the same rotary
// permutation as the native loader. Embeddings and codebooks never use tiles.
template <Type T> __global__ void pack(const uint8_t *src, uint4 *dst, int groups, int rope) {
    constexpr int bytes = pitch<T>;
    __shared__ __align__(16) uint8_t buf[16][bytes];
    int tid = threadIdx.x;
    // 16 bytes per vector irrespective of quantization.
    for (int i = tid; i < bytes; i += blockDim.x) {
        int r = i / (bytes / 16), col = i % (bytes / 16);
        int row = blockIdx.y * 16 + r;
        if (rope) {
            int pos = row % rope;
            row = row - pos + (pos % (rope / 2)) * 2 + pos / (rope / 2);
        }
        auto *p = src + (size_t(row) * groups + blockIdx.x) * bytes;
        reinterpret_cast<uint4 *>(buf[r])[col] = reinterpret_cast<const uint4 *>(p)[col];
    }
    __syncthreads();
    dst += (blockIdx.y * groups + blockIdx.x) * bytes;
    if (tid < 16)
        dst[tid] = header<T>(buf[tid]);
    int g = tid % 32 / 4, l = tid % 4, j = tid / 32;
    if constexpr (T == Q8_0) {
        auto part = [&](int row, int first) {
            auto *q = buf[row] + j * 34 + 2 + l * 8 + first;
            return U(q[0]) | U(q[1]) << 16 | U(q[2]) << 8 | U(q[3]) << 24;
        };
        dst[16 + tid] = {part(g, 0), part(g + 8, 0), part(g, 4), part(g + 8, 4)};
    } else {
        dst[16 + tid] = {encode<T>(buf[g], 2 * j, l), encode<T>(buf[g + 8], 2 * j, l),
                         encode<T>(buf[g], 2 * j + 1, l), encode<T>(buf[g + 8], 2 * j + 1, l)};
    }
}

// The two subtracts below form exact pairs of integers in BF16. Use
// 128 + magnitude minus 128 (positive) or 256 (negative) for signed Q8.
__device__ __forceinline__ U subtract(U t, U bias) {
    U out;
#if __CUDA_ARCH__ >= 900
    asm("sub.rn.bf16x2 %0,%1,%2;" : "=r"(out) : "r"(t), "r"(bias));
#else
    asm("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(out) : "r"(bias), "r"(0xbf80bf80u), "r"(t));
#endif
    return out;
}
__device__ __forceinline__ U lo4(U v, U bias) {
    return subtract((v & 0x000f000f) | 0x43004300u, bias);
}
__device__ __forceinline__ U lo8(U v) {
    return subtract((v & 0x007f007f) | 0x43004300u, (v & 0x00800080) | 0x43004300u);
}
__device__ __forceinline__ void mma(float4 &d, U a, U b, U c, U e, U x, U y) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a), "r"(b), "r"(c), "r"(e), "r"(x), "r"(y));
}
template <Type T> __device__ __forceinline__ float4 dot4(U a, U b, uint4 x) {
    float4 d = {};
    constexpr U bias = T == Q4_K ? 0x43004300u : 0x43084308u;
    mma(d, lo4(a, bias), lo4(b, bias), lo4(a >> 4, bias), lo4(b >> 4, bias), x.x, x.y);
    mma(d, lo4(a >> 8, bias), lo4(b >> 8, bias), lo4(a >> 12, bias), lo4(b >> 12, bias), x.z, x.w);
    return d;
}
__device__ __forceinline__ float4 dot8(uint4 a, uint4 x) {
    float4 d = {};
    mma(d, lo8(a.x), lo8(a.y), lo8(a.x >> 8), lo8(a.y >> 8), x.x, x.y);
    mma(d, lo8(a.z), lo8(a.w), lo8(a.z >> 8), lo8(a.w >> 8), x.z, x.w);
    return d;
}
__device__ __forceinline__ float halfBits(U i) {
    return __half2float(__ushort_as_half(i));
}
template <Type T> __device__ __forceinline__ float2 factors(uint4 p, int i) {
    if constexpr (T == Q4_K) {
        int bit = i * 12;
        U a = bit < 32   ? __funnelshift_r(p.y, p.z, bit)
              : bit < 64 ? __funnelshift_r(p.z, p.w, bit)
                         : p.w >> (bit - 64);
        return {halfBits(p.x) * float(a & 63), halfBits(p.x >> 16) * float((a >> 6) & 63)};
    } else {
        U a = i < 2 ? p.x : i < 4 ? p.y : i < 6 ? p.z : p.w;
        return {halfBits(a >> (16 * (i % 2))), 0};
    }
}
template <Type T> __global__ void expand(const uint4 *weights, B *out, int groups) {
    int j = threadIdx.x / 32, lane = threadIdx.x % 32;
    int tile = blockIdx.x;
    const uint4 *w = weights + tile * pitch<T>;
    uint4 p = w[16 + (T == Q8_0 ? j : j / 2) * 32 + lane];
    int row = lane / 4;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        int r = row + half * 8;
        uint4 meta = w[r];
        auto [d, bias] = factors<T>(meta, j);
        U lo = half ? p.y : p.x, hi = half ? p.w : p.z;
        alignas(16) B v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int q;
            if constexpr (T == Q8_0)
                q = int8_t((i < 4 ? lo : hi) >> ((i % 4 / 2) * 8 + (i % 2) * 16));
            else
                q = int(((j % 2 ? hi : lo) >> (i / 2 * 4 + (i % 2) * 16)) & 15) - (T == Q4_0 ? 8 : 0);
            v[i] = B(d * q - bias);
        }
        int index = ((tile / groups * 16 + r) * groups + tile % groups) * 256 + j * 32 + lane % 4 * 8;
        *reinterpret_cast<uint4 *>(out + index) = *reinterpret_cast<uint4 *>(v);
    }
}

// Q4_K minima multiply the sum of the original activations in each group.
// Computing each sum once avoids duplicating the correction across channels.
template <bool Pack, bool WithSum> __global__ void arrange(const B *x, B *dest, float *sums, int m, int k) {
    int row = blockIdx.y * 8 + threadIdx.x / 32;
    int g = blockIdx.x * 8 + (threadIdx.x % 32) / 4;
    alignas(16) B v[8];
    int base = min(row, m - 1) * k + g * 32 + threadIdx.x % 4 * 8;
    *reinterpret_cast<uint4 *>(v) = *reinterpret_cast<const uint4 *>(x + base);
    int idx = (blockIdx.y * (k / 32) + g) * 8 + threadIdx.x / 32;
    if constexpr (Pack)
        reinterpret_cast<uint4 *>(dest)[idx * 4 + threadIdx.x % 4] = *reinterpret_cast<uint4 *>(v);
    if constexpr (!WithSum)
        return;
    float s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        s += float(v[i]);
    s += __shfl_xor_sync(0xffffffff, s, 1);
    s += __shfl_xor_sync(0xffffffff, s, 2);
    if (threadIdx.x % 4 == 0)
        sums[idx] = s;
}
// The model is much larger than L1. Keep space there for activation fragments.
__device__ __forceinline__ uint4 weight(const uint4 *p) {
    uint4 v;
    asm("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3},[%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
}
template <Type T, int W, int R>
__global__ void mul(const uint4 *__restrict__ data, const B *__restrict__ x, const float2 *__restrict__ sum,
                    Output out, int k, int m) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane / 4, l = lane % 4;
    int row = blockIdx.y * 8 * R;
    int nt = k / 256;
    float4 total[R] = {};
    for (int i = warp; i < nt; i += W) {
        const uint4 *w = data + (blockIdx.x * nt + i) * pitch<T>;
        uint4 p = weight(w + g), q = weight(w + g + 8);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            uint4 a = weight(w + 16 + (T == Q8_0 ? j : j / 2) * 32 + lane);
            float2 u = factors<T>(p, j), v = factors<T>(q, j);
#pragma unroll
            for (int r = 0; r < R; r++) {
                int block = int(blockIdx.y) * R + r;
                auto *activation = reinterpret_cast<const uint4 *>(x);
                uint4 xx;
                if constexpr (R == 1)
                    xx = activation[min(row + g, m - 1) * (k / 8) + (i * 8 + j) * 4 + l];
                else
                    xx = activation[((block * nt + i) * 8 + j) * 32 + lane];
                float4 d;
                if constexpr (T == Q8_0)
                    d = dot8(a, xx);
                else
                    d = dot4<T>((j & 1) ? a.z : a.x, (j & 1) ? a.w : a.y, xx);
                float4 &acc = total[r];
                if constexpr (T == Q4_K) {
                    float2 z = sum[((block * nt + i) * 8 + j) * 4 + l];
                    acc.x -= z.x * u.y;
                    acc.y -= z.y * u.y;
                    acc.z -= z.x * v.y;
                    acc.w -= z.y * v.y;
                }
                acc.x += u.x * d.x;
                acc.y += u.x * d.y;
                acc.z += v.x * d.z;
                acc.w += v.x * d.w;
            }
        }
    }
    __shared__ float4 tmp[R][W][32];
    if constexpr (W > 1) {
#pragma unroll
        for (int r = 0; r < R; r++)
            tmp[r][warp][lane] = total[r];
        __syncthreads();
        if (warp)
            return;
    }
#pragma unroll
    for (int t = 0; t < R; t++) {
        auto acc = total[t];
#pragma unroll
        for (int i = 1; i < W; i++) {
            auto b = tmp[t][i][lane];
            acc.x += b.x;
            acc.y += b.y;
            acc.z += b.z;
            acc.w += b.w;
        }
        int c = blockIdx.x * 16 + g;
        int r = row + t * 8 + 2 * l;
        if (r < m) {
            out.put(r, c, acc.x);
            out.put(r, c + 8, acc.z);
        }
        if (r + 1 < m) {
            out.put(r + 1, c, acc.y);
            out.put(r + 1, c + 8, acc.w);
        }
    }
}
template <Type T> void launch(Device &d, const uint8_t *w, B *x, Output out, int m, int n, int k) {
    auto *weights = reinterpret_cast<const uint4 *>(w);
    // The activation tiles and optional Q4_K sums share the existing
    // workspace. No second set of model weights is allocated.
    int limit = int(BlasBytes / (k * (sizeof(B) * 32 + sizeof(float)))) * 32;
    for (int start = 0; start < m; start += limit) {
        int count = std::min(limit, m - start);
        auto run = [&](auto size) {
            constexpr int R = decltype(size)::value;
            int blocks = (count + 8 * R - 1) / (8 * R);
            auto *packed = static_cast<B *>(d.t.blasSpace);
            auto *sums = reinterpret_cast<float *>(packed + (R > 1 ? blocks * 8 * R * k : 0));
            if constexpr (R > 1 || T == Q4_K)
                arrange<R != 1, T == Q4_K>
                    <<<dim3(k / 256, blocks * R), 256, 0, d.stream>>>(x, packed, sums, count, k);
            auto dot = [&](auto warps) {
                constexpr int W = decltype(warps)::value;
                mul<T, W, R><<<dim3(n / 16, blocks), W * 32, 0, d.stream>>>(
                    weights, R == 1 ? x : packed, reinterpret_cast<const float2 *>(sums), out, k, count);
            };
            if constexpr (R == 4)
                dot(std::integral_constant<int, 2>{});
            else if (k == H)
                dot(std::integral_constant<int, 7>{});
            else
                dot(std::integral_constant<int, 8>{});
        };
        if (count <= 8)
            run(std::integral_constant<int, 1>{});
        else if (count <= 16)
            run(std::integral_constant<int, 2>{});
        else
            run(std::integral_constant<int, 4>{});
        out.data += size_t(count) * out.stride;
        x += size_t(count) * k;
    }
}
} // namespace ggmma
