#pragma once

// Block formats and scalar reconstruction adapted from FastLLM's
// third_party/gguf/ggml-dequantize.cpp. See third_party/ggml/LICENSE.
#include "gguf.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace fastmuse::gguf {
#include "../third_party/ggml/iq_tables.cuh"

// Pack the IQ4 table in four words so all four lookups stay in registers.
__device__ constexpr unsigned iq4Word(int a, int b, int c, int d) {
    return uint8_t(a) | (unsigned(uint8_t(b)) << 8) | (unsigned(uint8_t(c)) << 16) |
           (unsigned(uint8_t(d)) << 24);
}

__device__ inline unsigned word(const uint8_t *p) {
    // Device and mapped arenas are aligned, and all GGUF block strides
    // and half-word offsets are even, including the 98-byte IQ3_XXS block.
    return *reinterpret_cast<const uint16_t *>(p);
}
__device__ inline float fp16(const uint8_t *p) {
    return __half2float(__ushort_as_half(word(p)));
}
__device__ inline int nibble(const uint8_t *p, int j) {
    return (p[j / 2] >> (4 * (j & 1))) & 15;
}
// Expand four IQ weights together for DP4A, integer MMA and BF16 tiles.
// The low seven bits encode the signs, the last sign restores even parity.
__device__ __forceinline__ unsigned iqSigns(unsigned code) {
    return code | ((__popc(code) & 1) << 7);
}

__device__ __forceinline__ int iqApplySigns(unsigned grid, unsigned signs) {
    // One bit per byte. Negate the selected positive codebook values
    // without propagating carries into neighboring bytes.
    unsigned bits = (signs & 15) * 0x00204081u & 0x01010101u;
    return int((grid ^ (bits * 255u)) + bits);
}

struct IQValues {
    int q;
    float d;
};

template <Type T> constexpr bool isIQ =
    T == IQ1_S || T == IQ1_M || T == IQ2_XXS || T == IQ2_XS || T == IQ2_S ||
    T == IQ3_XXS || T == IQ3_S || T == IQ4_NL || T == IQ4_XS;

// i is a multiple of four within the weight block.
template <Type T> __device__ __forceinline__ IQValues iqValues(const uint8_t *p, int i) {
    static_assert(isIQ<T>);
    const int l = i % 32;
    [[maybe_unused]] const int g = i / 32, s = i / 16;
    if constexpr (T == IQ4_NL || T == IQ4_XS) {
        float d = fp16(p);
        if constexpr (T == IQ4_XS) {
            int scale = nibble(p + 4, g) | (((word(p + 2) >> (2 * g)) & 3) << 4);
            d *= scale - 32;
        }
        const uint8_t *codes = p + (T == IQ4_NL ? 2 : 8) + g * 16 + l % 16;
        unsigned bytes = word(codes) | (word(codes + 2) << 16);
        unsigned indices = (bytes >> (4 * (l / 16))) & 0x0f0f0f0f;
        unsigned pairs = (indices | (indices >> 4)) & 0x00ff00ff;
        unsigned sel = (pairs | (pairs >> 8)) & 0x7777;
        unsigned low = __byte_perm(iq4Word(-127, -104, -83, -65), iq4Word(-49, -35, -22, -10), sel);
        unsigned high = __byte_perm(iq4Word(1, 13, 25, 38), iq4Word(53, 69, 89, 113), sel);
        unsigned mask = ((indices & 0x08080808) >> 3) * 255u;
        unsigned grid = (mask & high) | (~mask & low);
        return {int(grid), d};
    }
    const int j = i / 8;
    [[maybe_unused]] const int w = j % 4;
    if constexpr (T == IQ1_S || T == IQ1_M) {
        int idx, scale;
        bool neg;
        float d;
        if constexpr (T == IQ1_S) {
            int h = word(p + 34 + 2 * g);
            idx = p[2 + j] | (((h >> (3 * w)) & 7) << 8);
            scale = (h >> 12) & 7;
            neg = h & 0x8000;
            d = fp16(p);
        } else {
            int h = nibble(p + 32, j);
            idx = p[j] | ((h & 7) << 8);
            scale = (word(p + 48 + 2 * (s / 4)) >> (3 * (s % 4))) & 7;
            neg = h & 8;
            unsigned u = (p[49] >> 4) | (p[51] & 240) | ((p[53] & 240) << 4) | ((p[55] & 240) << 8);
            d = __half2float(__ushort_as_half(u));
        }
        // Fold the signed eighth into each code, keeping the scale exact.
        unsigned grid = unsigned(iq1s_grid[idx] >> (8 * (l & 4)));
        unsigned q = __vadd4((grid & 0x1f1f1f1f) << 3, neg ? 0xffffffff : 0x01010101);
        return {int(q), d * (2 * scale + 1) * .125f};
    }
    float d = fp16(p);
    int signs = 0;
    unsigned grid = 0;
    if constexpr (T == IQ2_XXS || T == IQ3_XXS) {
        const uint8_t *h = p + (T == IQ2_XXS ? 6 + 8 * g : 66 + 4 * g);
        unsigned bits = word(h) | (word(h + 2) << 16);
        signs = iqSigns((bits >> (7 * w)) & 127);
        d *= (0.5f + (bits >> 28)) * (T == IQ2_XXS ? .25f : .5f);
        if constexpr (T == IQ2_XXS)
            grid = iq2xxs_grid[h[w - 4]] >> (32 * ((l / 4) & 1));
        else
            grid = iq3xxs_grid[p[2 + i / 4]];
    } else if constexpr (T == IQ2_XS) {
        unsigned code = word(p + 2 + 2 * j);
        grid = iq2xs_grid[code & 511] >> (32 * ((l / 4) & 1));
        signs = iqSigns(code >> 9);
        d *= (.5f + nibble(p + 66, s)) * .25f;
    } else if constexpr (T == IQ2_S) {
        int idx = p[2 + j] | (((p[66 + g] >> (2 * w)) & 3) << 8);
        grid = iq2s_grid[idx] >> (32 * ((l / 4) & 1));
        signs = p[34 + j];
        d *= (.5f + nibble(p + 74, s)) * .25f;
    } else if constexpr (T == IQ3_S) {
        grid = iq3s_grid[p[2 + i / 4] | (((p[66 + g] >> (l / 4)) & 1) << 8)];
        signs = p[74 + j];
        d *= 1 + 2 * nibble(p + 106, g);
    }
    return {iqApplySigns(grid, signs >> (l & 4)), d};
}

// One warp addresses a 32-element slice. All loads are valid even when
// the next block starts on a two-byte boundary (Q5_0, Q6_K, IQ2_XXS).
template <Type T> __device__ __forceinline__ float unpack(const uint8_t *row, int col) {
    constexpr auto f = format(T);
    const uint8_t *p = row + (col / f.block) * f.bytes;
    [[maybe_unused]] const int i = col % f.block; // Scalar formats have no in-block offset.
    if constexpr (T == F32)
        return *reinterpret_cast<const float *>(p);
    if constexpr (T == F16)
        return fp16(p);
    if constexpr (T == BF16)
        return __uint_as_float(word(p) << 16);
    if constexpr (T == Q2_0)
        return fp16(p) * (int((p[2 + i / 4] >> (2 * (i % 4))) & 3) - 1);
    if constexpr (T == Q8_0)
        return fp16(p) * int8_t(p[2 + i]);
    if constexpr (T == Q4_0 || T == Q4_1 || T == Q5_0 || T == Q5_1) {
        constexpr bool five = T == Q5_0 || T == Q5_1, affine = T == Q4_1 || T == Q5_1;
        const uint8_t *h = p + (affine ? 4 : 2);
        int v = (h[(five ? 4 : 0) + i % 16] >> (4 * (i / 16))) & 15;
        if constexpr (five)
            v |= ((h[i / 8] >> (i % 8)) & 1) << 4;
        if constexpr (affine)
            return fp16(p) * v + fp16(p + 2);
        return fp16(p) * (v - (five ? 16 : 8));
    }
    if constexpr (T == Q2_K || T == Q3_K) {
        const int l = i & 31, g = i / 32, s = i / 16;
        int v = (p[(T == Q2_K ? 16 : 32) + i / 128 * 32 + l] >> (2 * (g % 4))) & 3;
        if constexpr (T == Q2_K)
            return fp16(p + 80) * (p[s] & 15) * v - fp16(p + 82) * (p[s] >> 4);
        int scale = ((p[96 + s % 8] >> (4 * (s / 8))) & 15) | (((p[104 + s % 4] >> (2 * (s / 4))) & 3) << 4);
        return fp16(p + 108) * (scale - 32) * (v - ((p[l] >> g) & 1 ? 0 : 4));
    }
    if constexpr (T == Q4_K || T == Q5_K) {
        const int l = i & 31, g = i / 32;
        auto *a = p + 4;
        int sc = g < 4 ? a[g] & 63 : (a[g + 4] & 15) | ((a[g - 4] >> 6) << 4);
        int mn = g < 4 ? a[g + 4] & 63 : (a[g + 4] >> 4) | ((a[g] >> 6) << 4);
        int v = (p[(T == Q4_K ? 16 : 48) + g / 2 * 32 + l] >> (4 * (g & 1))) & 15;
        if constexpr (T == Q5_K)
            v |= ((p[16 + l] >> g) & 1) << 4;
        return fp16(p) * sc * v - fp16(p + 2) * mn;
    }
    if constexpr (T == Q6_K) {
        const int l = i & 31, g = i / 32, s = i / 16;
        int lo = (p[i / 128 * 64 + i % 64] >> (4 * ((g >> 1) & 1))) & 15;
        int hi = (p[128 + i / 128 * 32 + l] >> (2 * (g % 4))) & 3;
        return fp16(p + 208) * int8_t(p[192 + s]) * (lo + 16 * hi - 32);
    }
    if constexpr (isIQ<T>) {
        auto v = iqValues<T>(p, i & ~3);
        return v.d * int8_t(unsigned(v.q) >> (8 * (i % 4)));
    }
    return 0;
}
} // namespace fastmuse::gguf
