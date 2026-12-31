#pragma once

// Adapted from FastLLM's GGUF MMVQ (fastllm-gguf-q3-k-gemv.cuh) and
// short-row MMQ (gguf_mmq/fastllm-gguf-mmq.cu). Included inside gglinear.cu.
// Keep the activation scale in FP32. Affine weights apply their offset to
// the signed integer dot, so no separate FP16 activation sum is needed.
struct A8Block {
    float d;
    int q[8];
};

// Four IQ rows use contiguous 16-byte loads per lane. Keep the scales
// after all the payloads so groups of 32 bytes stay naturally aligned.
template <Type T> constexpr bool iq4Rows = FASTMUSE_SM >= 80 && isIQ<T> && format(T).block == 256;

// Pack the same K block across all rows for MMA. Each K16 half
// is contiguous, with four words per row and no padding.
template <bool Interleaved = false>
__global__ void quantizeA8(const B *x, A8Block *dst, int blocks, bool separate) {
    const int row = threadIdx.x / 32;
    const int index = Interleaved ? row * gridDim.x + blockIdx.x : (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (index >= blocks)
        return;
    int lane = threadIdx.x % 32;
    float v = float(x[index * 32 + lane]);
    float peak = fabsf(v);
#pragma unroll
    for (int i = 16; i; i /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, i));
    float d = peak / 127.f;
    int q = d ? __float2int_rn(v / d) : 0;
    if constexpr (Interleaved) {
        int rows = blockDim.x / 32;
        int offset = (blockIdx.x * 2 + lane / 16) * (rows * 16) + row * 16 + lane % 16;
        reinterpret_cast<int8_t *>(dst)[offset] = int8_t(q);
        if (!lane)
            reinterpret_cast<float *>(dst)[blocks * 8 + blockIdx.x * rows + row] = d;
    } else if (separate) {
        if (!lane)
            reinterpret_cast<float *>(dst)[blocks * 8 + index] = d;
        reinterpret_cast<int8_t *>(dst)[index * 32 + lane] = int8_t(q);
    } else {
        if (!lane)
            dst[index].d = d;
        reinterpret_cast<int8_t *>(dst[index].q)[lane] = int8_t(q);
    }
}

// K blocks may start on a two-byte boundary.
__device__ __forceinline__ unsigned loadA8Word(const uint8_t *p) {
    const auto *v = reinterpret_cast<const uint16_t *>(p);
    return v[0] | (unsigned(v[1]) << 16);
}

template <Type T> constexpr bool a8Affine = T == Q2_K || T == Q4_K || T == Q5_K || T == Q4_1 || T == Q5_1;
template <Type T> constexpr bool a8Supported =
    T == Q2_0 || T == Q3_K || T == Q6_K || a8Affine<T> || T == Q4_0 || T == Q5_0 || T == Q8_0 ||
    isIQ<T>;

struct A8Weights {
    int q;
    float d, offset;
};

// Four consecutive signed bytes, at byte offset l within group g of 32.
// Unrolling four adjacent K groups reuses the same low bits and high masks.
template <Type T> __device__ __forceinline__ A8Weights a8Weights(const uint8_t *p, int g, int l) {
    if constexpr (isIQ<T>) {
        auto v = iqValues<T>(p, g * 32 + l);
        return {v.q, v.d, 0};
    } else if constexpr (T == Q2_0) {
        unsigned v = p[2 + g * 8 + l / 4];
        v = (v | (v << 12)) & 0x000f000f;
        v = (v | (v << 6)) & 0x03030303;
        return {int(__vsub4(v, 0x01010101)), fp16(p), 0};
    } else if constexpr (T == Q2_K) {
        int sc = p[2 * g + l / 16];
        unsigned v = loadA8Word(p + 16 + g / 4 * 32 + l) >> (2 * (g % 4));
        return {int(v & 0x03030303), fp16(p + 80) * (sc & 15), -fp16(p + 82) * (sc >> 4)};
    } else if constexpr (T == Q3_K) {
        int s = 2 * g + l / 16;
        unsigned low = loadA8Word(p + 32 + g / 4 * 32 + l) >> (2 * (g % 4));
        unsigned neg = ~loadA8Word(p + l) >> g;
        int q = (low & 0x03030303) | ((neg & 0x01010101) * 0xfc);
        int lo = (p[96 + s % 8] >> (4 * (s / 8))) & 15;
        int hi = (p[104 + s % 4] >> (2 * (s / 4))) & 3;
        return {q, fp16(p + 108) * (lo + 16 * hi - 32), 0};
    } else if constexpr (T == Q6_K) {
        unsigned lo = loadA8Word(p + g / 4 * 64 + g % 2 * 32 + l) >> (4 * (g / 2 % 2));
        unsigned hi = loadA8Word(p + 128 + g / 4 * 32 + l) >> (2 * (g % 4));
        unsigned q = (lo & 0x0f0f0f0f) | ((hi & 0x03030303) << 4);
        return {int(__vsub4(q, 0x20202020)), fp16(p + 208) * int8_t(p[192 + 2 * g + l / 16]), 0};
    } else if constexpr (T == Q4_K || T == Q5_K) {
        const auto *a = p + 4;
        int sc = g < 4 ? a[g] & 63 : (a[g + 4] & 15) | ((a[g - 4] >> 6) << 4);
        int mn = g < 4 ? a[g + 4] & 63 : (a[g + 4] >> 4) | ((a[g] >> 6) << 4);
        int q = (loadA8Word(p + (T == Q4_K ? 16 : 48) + g / 2 * 32 + l) >> (4 * (g % 2))) & 0x0f0f0f0f;
        if constexpr (T == Q5_K)
            q |= ((loadA8Word(p + 16 + l) >> g) & 0x01010101) << 4;
        return {q, fp16(p) * sc, -fp16(p + 2) * mn};
    } else if constexpr (T == Q8_0) {
        return {int(loadA8Word(p + 2 + l)), fp16(p), 0};
    } else {
        constexpr bool five = T == Q5_0 || T == Q5_1;
        const auto *h = p + (a8Affine<T> ? 4 : 2);
        unsigned q = (loadA8Word(h + (five ? 4 : 0) + l % 16) >> (4 * (l / 16))) & 0x0f0f0f0f;
        if constexpr (five)
            q |= (((h[l / 8] >> (l % 8)) & 15) * 0x00204081u & 0x01010101) << 4;
        if constexpr (a8Affine<T>)
            return {int(q), fp16(p), fp16(p + 2)};
        return {int(__vsub4(q, five ? 0x10101010 : 0x08080808)), fp16(p), 0};
    }
}

// Keep the short DP4A paths at their original occupancy on SM120.
// The same register budget causes spills in the SM80 four-row kernels.
template <Type T, int Rows>
__global__
#if FASTMUSE_SM == 120
__launch_bounds__(128, (Rows == 1 ? 12 : 9))
#endif
void mmvq(const uint8_t *w, size_t pitch, const A8Block *x, Output out, int m, int n, int blocks) {
    int c = blockIdx.x * 4 + threadIdx.x / 32;
    if (c >= n)
        return;
    constexpr auto f = format(T);
    constexpr int groups = f.block == 256 && !isIQ<T> ? 4 : 1;
    // Single-row IQ projections amortize scale and codebook loads over
    // 16 or 32 products. Keep groups inside one weight and activation scale.
    // IQ1_S and IQ3_S also have 32-wide scales, but benefit from more lanes.
    constexpr bool singleIQ = Rows == 1 && isIQ<T>;
    constexpr bool wide = T == IQ2_XXS || T == IQ3_XXS || T == IQ4_XS || T == IQ4_NL;
    constexpr bool four = Rows == 4 && iq4Rows<T>;
    constexpr int words = four ? 4 : singleIQ ? (wide ? 8 : 4) : (isIQ<T> || T == Q2_0 ? 2 : 1);
    constexpr int lanes = 8 / words;
    const int lane = threadIdx.x % 32;
    const int j = lane % lanes * words;
    float acc[Rows]{};
    w += c * pitch;
#pragma unroll (four || (singleIQ && T != IQ3_S) ? 2 : 1)
    for (int b = lane / lanes * groups; b < blocks; b += 32 / lanes * groups) {
        auto *p = w + b / (f.block / 32) * f.bytes;
#pragma unroll
        for (int i = 0; i < groups; ++i) {
            int g = b % (f.block / 32) + i;
            auto a = a8Weights<T>(p, g, j * 4);
            int q[words];
            q[0] = a.q;
#pragma unroll
            for (int h = 1; h < words; ++h)
                q[h] = a8Weights<T>(p, g, (j + h) * 4).q;
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                if constexpr (four) {
                    int index = r * blocks + b;
                    union {
                        int4 packed;
                        int q[4];
                    } v;
                    v.packed = reinterpret_cast<const int4 *>(x)[2 * index + j / 4];
                    int sum = 0;
#pragma unroll
                    for (int h = 0; h < 4; ++h)
                        sum = __dp4a(q[h], v.q[h], sum);
                    float scale = reinterpret_cast<const float *>(x)[Rows * blocks * 8 + index];
                    acc[r] += scale * (a.d * sum);
                    continue;
                }
                if (r >= m)
                    continue;
                const auto &v = x[r * blocks + b + i];
                int sum = 0;
#pragma unroll
                for (int h = 0; h < words; ++h)
                    sum = __dp4a(q[h], v.q[j + h], sum);
                float dot = a.d * sum;
                if constexpr (a8Affine<T>)
                    dot += a.offset * __dp4a(0x01010101, v.q[j], 0);
                acc[r] += v.d * dot;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int i = 16; i; i /= 2)
            acc[r] += __shfl_down_sync(0xffffffff, acc[r], i);
        if (lane == 0 && r < m)
            out.put(r, c, acc[r]);
    }
}

#if FASTMUSE_SM >= 75
// Decode eight neighboring IQ values per lane. Each sign byte serves
// both four-byte operands, and IQ2_S needs just one table lookup.
template <Type T> constexpr bool mmqOctets = T == IQ2_S || T == IQ3_S || T == IQ3_XXS;

struct MmqPair {
    A8Weights lo, hi;
};

// A full MMA tile reuses the codebook across all K iterations.
// The smaller partial tiles use the original device table directly.
template <bool Stage, int Threads, typename Word, int Entries>
__device__ __forceinline__ const Word *mmqTable(const Word (&src)[Entries]) {
    if constexpr (Stage) {
        __shared__ Word table[Entries];
        for (int i = threadIdx.x; i < Entries; i += Threads)
            table[i] = src[i];
        __syncthreads();
        return table;
    } else {
        return src;
    }
}

// IQ2_S and IQ3_S pack the upper bits for two K32 groups in one word.
// Select this lane's bit pair once for both iterations of the unrolled loop.
__device__ __forceinline__ unsigned mmqHighPair(const uint8_t *p, int g, int j) {
    unsigned high = word(p + 66 + (g & ~1)) >> (2 * j);
    return high >> (8 * (g & 1));
}

template <Type T, typename Word>
__device__ __forceinline__ MmqPair mmqPair(const uint8_t *p, int g, int j, const Word *grid) {
    static_assert(mmqOctets<T>);
    if constexpr (T == IQ2_S) {
        const auto *q = p + 2 + g * 4 + j;
        unsigned index = q[0] | ((mmqHighPair(p, g, j) & 3) << 8);
        uint64_t entry = grid[index];
        int lo = iqApplySigns(unsigned(entry), q[32]);
        int hi = iqApplySigns(unsigned(entry >> 32), q[32] >> 4);
        // Each K16 half has its own scale. Exchange a word with lane j ^ 2
        // to form [0, 2, 1, 3] in the first half and [4, 6, 5, 7] in the next.
        int keep = j < 2 ? lo : hi;
        int peer = __shfl_xor_sync(0xffffffff, j < 2 ? hi : lo, 2);
        unsigned sc = p[74 + g];
        float d = fp16(p);
        return {{j < 2 ? keep : peer, d * (.5f + (sc & 15)) * .25f, 0},
                {j < 2 ? peer : keep, d * (.5f + (sc >> 4)) * .25f, 0}};
    } else {
        unsigned codes = word(p + 2 + g * 8 + j * 2);
        unsigned lo = codes & 255, hi = codes >> 8, signs;
        float d = fp16(p);
        if constexpr (T == IQ3_S) {
            unsigned high = mmqHighPair(p, g, j);
            lo |= (high & 1) << 8;
            hi |= (high & 2) << 7;
            signs = p[74 + g * 4 + j];
            d *= 1 + 2 * nibble(p + 106, g);
        } else {
            const auto *h = p + 66 + g * 4;
            unsigned bits = word(h) | (word(h + 2) << 16);
            signs = iqSigns((bits >> (7 * j)) & 127);
            d *= .5f * (.5f + (bits >> 28));
        }
        return {{iqApplySigns(grid[lo], signs), d, 0}, {iqApplySigns(grid[hi], signs >> 4), d, 0}};
    }
}

// A warp computes a 16-channel by 8-token tile. K is split between
// warps to keep narrow projections parallel. Q3_K and Q6_K use
// independent scales on the two 16-element halves of each Q8 block.
template <Type T, bool Tile = false>
constexpr int mmqWarps = Tile && isIQ<T> ? 16 : (Tile && format(T).block == 256 ? 8 : 4);

template <Type T, bool Tile = false>
__global__ __launch_bounds__(32 * mmqWarps<T, Tile>) void mmq(
    const uint8_t *w, size_t pitch, const A8Block *x, Output out, int m, int n, int blocks) {
    constexpr auto f = format(T);
    // Neighboring groups reuse the same super-block metadata.
    constexpr int warps = mmqWarps<T, Tile>;
#if FASTMUSE_SM == 75
    // Native (untiled) GGUF weights use contiguous A8 rows on Turing.
    int first = blockIdx.y * 8;
    x += first * blocks;
    out.data += first * out.stride;
    m = min(8, m - first);
#endif
    constexpr bool pair = (Tile && isIQ<T> && f.block == 256) ||
                          (FASTMUSE_SM >= 80 && (T == IQ1_S || T == IQ1_M || T == IQ2_XXS ||
                                                T == IQ2_XS || T == IQ3_S));
    constexpr int groups = pair ? 2 : (f.block == 256 && !isIQ<T> ? 4 : 1);
    constexpr bool full = FASTMUSE_SM >= 80 && (T == Q2_0 || T == IQ3_XXS || T == IQ3_S ||
                                                 T == IQ2_XXS || T == IQ1_S || T == IQ4_XS || T == IQ4_NL);
    [[maybe_unused]] const auto grid = [] {
        if constexpr (T == IQ2_S)
            return mmqTable<Tile, warps * 32>(iq2s_grid);
        else if constexpr (T == IQ3_XXS)
            return mmqTable<Tile, warps * 32>(iq3xxs_grid);
        else if constexpr (T == IQ3_S)
            return mmqTable<Tile, warps * 32>(iq3s_grid);
        else
            return nullptr;
    }();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int c = blockIdx.x * 16 + lane / 4, r = lane % 4 * 2;
    float acc[4]{};
    for (int b = warp * groups; b < blocks; b += warps * groups) {
        const auto *p = w + b / (f.block / 32) * f.bytes;
#pragma unroll
        for (int i = 0; i < groups; ++i) {
            int g = b % (f.block / 32) + i;
            const int *input;
            float d0, d1;
            if constexpr (Tile) {
                const auto *words = reinterpret_cast<const int *>(x);
                input = words + (b + i) * 64 + lane;
                const auto *scales = reinterpret_cast<const float2 *>(words + blocks * 64);
                float2 d = scales[(b + i) * 4 + lane % 4];
                d0 = d.x;
                d1 = d.y;
            } else if constexpr (FASTMUSE_SM >= 80) {
                // Partial tiles have exactly m rows. Replicate the last valid row
                // in unused lanes and mask only the output stores.
                const auto *words = reinterpret_cast<const int *>(x);
                int row = min(lane / 4, m - 1);
                input = words + ((b + i) * m * 2 + row) * 4 + lane % 4;
                const auto *scales = reinterpret_cast<const float *>(words + blocks * m * 8);
                d0 = scales[(b + i) * m + min(r, m - 1)];
                d1 = scales[(b + i) * m + min(r + 1, m - 1)];
            } else {
                // Pad the last M/N tile with valid rows and mask only the stores.
                const auto &v = x[min(lane / 4, m - 1) * blocks + b + i];
                input = v.q + lane % 4;
                d0 = __shfl_sync(0xffffffff, v.d, r * 4);
                d1 = __shfl_sync(0xffffffff, v.d, (r + 1) * 4);
            }
            constexpr bool octets = FASTMUSE_SM >= 80 && mmqOctets<T>;
            const int halfStride = Tile ? 32 : (FASTMUSE_SM >= 80 ? 4 * m : 4);
            MmqPair left, right;
            int2 values;
            if constexpr (octets) {
                int j = lane % 4;
                left = mmqPair<T>(p + min(c, n - 1) * pitch, g, j, grid);
                right = mmqPair<T>(p + min(c + 8, n - 1) * pitch, g, j, grid);
                if constexpr (T == IQ2_S) {
                    // Match the [0, 2, 1, 3] word order used by mmqPair.
                    input += j % 2 - j / 2;
                    values = make_int2(input[0], input[halfStride]);
                } else {
                    // K32 consumes adjacent words from the same 8-value group.
                    const int *v = input - j + (j / 2) * halfStride + (j % 2) * 2;
                    values = *reinterpret_cast<const int2 *>(v);
                }
            }
#pragma unroll
            for (int h = 0; h < (full ? 1 : 2); ++h) {
                int j = lane % 4 + h * 4;
                auto a0 = octets ? (h ? left.hi : left.lo) : a8Weights<T>(p + min(c, n - 1) * pitch, g, j * 4);
                auto a1 = octets ? (h ? right.hi : right.lo) : a8Weights<T>(p + min(c + 8, n - 1) * pitch, g, j * 4);
                int q = octets ? (h ? values.y : values.x) : input[h * halfStride];
                int dot[4];
#if FASTMUSE_SM == 75
                asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {0,0};"
                    : "=r"(dot[0]), "=r"(dot[1]) : "r"(a0.q), "r"(q));
                asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {0,0};"
                    : "=r"(dot[2]), "=r"(dot[3]) : "r"(a1.q), "r"(q));
#else
                if constexpr (full) {
                    int a2 = octets ? left.hi.q : a8Weights<T>(p + min(c, n - 1) * pitch, g, j * 4 + 16).q;
                    int a3 = octets ? right.hi.q : a8Weights<T>(p + min(c + 8, n - 1) * pitch, g, j * 4 + 16).q;
                    int q1 = octets ? values.y : input[halfStride];
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
                        : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3])
                        : "r"(a0.q), "r"(a1.q), "r"(a2), "r"(a3), "r"(q), "r"(q1));
                } else {
                    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {0,0,0,0};"
                        : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3])
                        : "r"(a0.q), "r"(a1.q), "r"(q));
                }
#endif
                acc[0] += float(dot[0]) * a0.d * d0;
                acc[1] += float(dot[1]) * a0.d * d1;
                acc[2] += float(dot[2]) * a1.d * d0;
                acc[3] += float(dot[3]) * a1.d * d1;
                if constexpr (a8Affine<T>) {
                    // Four lanes hold the 16 activation bytes of one sub-block.
                    int sum = __dp4a(0x01010101, q, 0);
                    sum += __shfl_xor_sync(0xffffffff, sum, 1);
                    sum += __shfl_xor_sync(0xffffffff, sum, 2);
                    float s0 = d0 * __shfl_sync(0xffffffff, sum, r * 4);
                    float s1 = d1 * __shfl_sync(0xffffffff, sum, (r + 1) * 4);
                    acc[0] += a0.offset * s0;
                    acc[1] += a0.offset * s1;
                    acc[2] += a1.offset * s0;
                    acc[3] += a1.offset * s1;
                }
            }
        }
    }
    __shared__ float partial[warps][4][32];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        partial[warp][i][lane] = acc[i];
    __syncthreads();
    if (warp >= 4)
        return;
    int row = r + warp % 2, col = c + warp / 2 * 8;
    if (row < m && col < n) {
        float sum = 0;
#pragma unroll
        for (int i = 0; i < warps; ++i)
            sum += partial[i][warp][lane];
        out.put(row, col, sum);
    }
}
#endif

// A concatenated projection can reuse the prepared input until its layout changes.
enum class InputLayout { None, Stripes, A8, A8Separate, TileHalf, TileA8 };

template <Type T>
void linearA8(const uint8_t *w, size_t pitch, const B *x, Output out, int m, int n, int k,
              cudaStream_t stream, void *scratch, InputLayout &prepared) {
    auto *packed = static_cast<A8Block *>(scratch);
    const bool separate = iq4Rows<T> && m == 4;
    const auto layout = separate ? InputLayout::A8Separate : InputLayout::A8;
    if (prepared != layout) {
        int count = m * (k / 32);
        if (FASTMUSE_SM >= 80 && m > 1 && !separate)
            quantizeA8<true><<<k / 32, m * 32, 0, stream>>>(x, packed, count, false);
        else
            quantizeA8<<<(count + 3) / 4, 128, 0, stream>>>(x, packed, count, separate);
        prepared = layout;
    }
    int grid = (n + 3) / 4;
    if constexpr (iq4Rows<T>) {
        if (separate) {
            mmvq<T, 4><<<grid, 128, 0, stream>>>(w, pitch, packed, out, m, n, k / 32);
            return;
        }
    }
    if (m == 1)
        mmvq<T, 1><<<grid, 128, 0, stream>>>(w, pitch, packed, out, m, n, k / 32);
#if FASTMUSE_SM >= 75
#if FASTMUSE_SM >= 80
    else if (m == 8)
        mmq<T, true><<<(n + 15) / 16, 32 * mmqWarps<T, true>, 0, stream>>>(w, pitch, packed, out, m, n, k / 32);
#endif
    else
        mmq<T><<<dim3((n + 15) / 16, (m + 7) / 8), 128, 0, stream>>>(w, pitch, packed, out, m, n, k / 32);
#else
    else if (m <= 4)
        mmvq<T, 4><<<grid, 128, 0, stream>>>(w, pitch, packed, out, m, n, k / 32);
    else
        mmvq<T, 8><<<grid, 128, 0, stream>>>(w, pitch, packed, out, m, n, k / 32);
#endif
}
