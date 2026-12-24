#pragma once

// Block formats and scalar reconstruction adapted from FastLLM's
// third_party/gguf/ggml-dequantize.cpp. See third_party/ggml/LICENSE.
#include "gguf.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace fastmuse::gguf {
#include "../third_party/ggml/iq_tables.cuh"

static __device__ const int8_t iq4[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                          1,    13,   25,  38,  53,  69,  89,  113};

__device__ inline unsigned word(const uint8_t *p) {
    return p[0] | (unsigned(p[1]) << 8);
}
__device__ inline float fp16(const uint8_t *p) {
    return __half2float(__ushort_as_half(word(p)));
}
__device__ inline int nibble(const uint8_t *p, int j) {
    return (p[j / 2] >> (4 * (j & 1))) & 15;
}
__device__ inline int signedGrid(unsigned grid, int signs, int lane) {
    int v = (grid >> (8 * (lane & 3))) & 255;
    return (signs >> (lane & 7)) & 1 ? -v : v;
}

// One warp addresses a 32-element slice. All loads are valid even when
// the next block starts on a two-byte boundary (Q5_0, Q6_K, IQ2_XXS).
template <Type T> __device__ __forceinline__ float unpack(const uint8_t *row, int col) {
    constexpr auto f = format(T);
    const uint8_t *p = row + (col / f.block) * f.bytes;
    int i = col % f.block, l = i & 31, g = i / 32, s = i / 16;
    if constexpr (T == F32)
        return *reinterpret_cast<const float *>(p);
    if constexpr (T == F16)
        return fp16(p);
    if constexpr (T == BF16)
        return __uint_as_float(word(p) << 16);
    if constexpr (T == Q8_0)
        return fp16(p) * int8_t(p[2 + i]);
    if constexpr (T == Q4_0 || T == Q4_1 || T == Q5_0 || T == Q5_1) {
        constexpr bool five = T == Q5_0 || T == Q5_1, affine = T == Q4_1 || T == Q5_1;
        const uint8_t *h = p + (affine ? 4 : 2);
        int v = (h[(five ? 4 : 0) + i % 16] >> (4 * s)) & 15;
        if constexpr (five)
            v |= ((h[i / 8] >> (i % 8)) & 1) << 4;
        if constexpr (affine)
            return fp16(p) * v + fp16(p + 2);
        return fp16(p) * (v - (five ? 16 : 8));
    }
    if constexpr (T == Q2_K || T == Q3_K) {
        int v = (p[(T == Q2_K ? 16 : 32) + i / 128 * 32 + l] >> (2 * (g % 4))) & 3;
        if constexpr (T == Q2_K)
            return fp16(p + 80) * (p[s] & 15) * v - fp16(p + 82) * (p[s] >> 4);
        int scale = ((p[96 + s % 8] >> (4 * (s / 8))) & 15) | (((p[104 + s % 4] >> (2 * (s / 4))) & 3) << 4);
        return fp16(p + 108) * (scale - 32) * (v - ((p[l] >> g) & 1 ? 0 : 4));
    }
    if constexpr (T == Q4_K || T == Q5_K) {
        auto *a = p + 4;
        int sc = g < 4 ? a[g] & 63 : (a[g + 4] & 15) | ((a[g - 4] >> 6) << 4);
        int mn = g < 4 ? a[g + 4] & 63 : (a[g + 4] >> 4) | ((a[g] >> 6) << 4);
        int v = (p[(T == Q4_K ? 16 : 48) + g / 2 * 32 + l] >> (4 * (g & 1))) & 15;
        if constexpr (T == Q5_K)
            v |= ((p[16 + l] >> g) & 1) << 4;
        return fp16(p) * sc * v - fp16(p + 2) * mn;
    }
    if constexpr (T == Q6_K) {
        int lo = (p[i / 128 * 64 + i % 64] >> (4 * ((g >> 1) & 1))) & 15;
        int hi = (p[128 + i / 128 * 32 + l] >> (2 * (g % 4))) & 3;
        return fp16(p + 208) * int8_t(p[192 + s]) * (lo + 16 * hi - 32);
    }
    if constexpr (T == IQ4_NL || T == IQ4_XS) {
        int v = (p[(T == IQ4_NL ? 2 : 8) + g * 16 + l % 16] >> ((l / 16) * 4)) & 15;
        if constexpr (T == IQ4_NL)
            return fp16(p) * iq4[v];
        int scale = nibble(p + 4, g) | (((word(p + 2) >> (2 * g)) & 3) << 4);
        return fp16(p) * (scale - 32) * iq4[v];
    }
    int j = i / 8, w = j % 4;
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
        return d * (2 * scale + 1) * (int8_t(iq1s_grid[idx] >> (8 * (l & 7))) + (neg ? -.125f : .125f));
    }
    float d = fp16(p);
    int signs = 0;
    unsigned grid = 0;
    if constexpr (T == IQ2_XXS || T == IQ3_XXS) {
        const uint8_t *h = p + (T == IQ2_XXS ? 6 + 8 * g : 66 + 4 * g);
        unsigned bits = word(h) | (word(h + 2) << 16);
        signs = ksigns_iq2xs[(bits >> (7 * w)) & 127];
        d *= (0.5f + (bits >> 28)) * (T == IQ2_XXS ? .25f : .5f);
        if constexpr (T == IQ2_XXS)
            grid = iq2xxs_grid[h[w - 4]] >> (32 * ((l / 4) & 1));
        else
            grid = iq3xxs_grid[p[2 + i / 4]];
    } else if constexpr (T == IQ2_XS) {
        unsigned code = word(p + 2 + 2 * j);
        grid = iq2xs_grid[code & 511] >> (32 * ((l / 4) & 1));
        signs = ksigns_iq2xs[code >> 9];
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
    } else {
        return 0;
    }
    return d * signedGrid(grid, signs, l);
}
} // namespace fastmuse::gguf
