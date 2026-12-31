#pragma once

// One CTA per 16 x 256 weight tile. Each lane reads two groups of eight
// codes (two output columns, a shared K offset). The checkpoint's
// scales, sign information and codebook indices are preserved.
namespace gg75 {
using U = unsigned;
template <Type T> constexpr bool iq3 = T == IQ3_XXS || T == IQ3_S;
template <Type T> constexpr bool iq2 = T == IQ2_XXS || T == IQ2_XS || T == IQ2_S;
template <Type T> constexpr bool iq1 = T == IQ1_S || T == IQ1_M;
template <Type T> constexpr bool smallK = T == Q2_K || T == Q3_K || T == Q2_0;
template <Type T> constexpr bool affine = ggOffsetStep(T) != 0;
template <Type T>
constexpr bool sub16 = T == IQ2_XS || T == IQ2_S || T == IQ1_M || T == Q2_K || T == Q3_K || T == Q6_K;
template <Type T> constexpr bool supported = GGPart::canTile(T, 256);
template <Type T> constexpr int bytes = format(T).bytes * (256 / format(T).block);

template <Type T> struct Tile {
    static constexpr int payload = T == Q8_0                       ? 4096
                                   : iq1<T>                        ? 512
                                   : iq3<T> || iq2<T> || smallK<T> ? 1024
                                                                   : 2048;
    static constexpr int extra = T == Q6_K ? 1024 : T == Q5_K || T == Q3_K || iq3<T> ? 512 : iq1<T> ? 256 : 0;
    static constexpr int header = bytes<T> * 16 - payload - extra;
    static_assert(header > 0 && header % 32 == 0);
};
template <Type T> __device__ __forceinline__ U code(const uint8_t *p, int g, int j) {
    int idx = g * 4 + j;
    if constexpr (T == IQ2_XS)
        return word(p + 2 + 2 * idx);
    if constexpr (T == IQ2_S)
        return p[2 + idx] | (p[34 + idx] << 8);
    if constexpr (T == Q2_0)
        return word(p + (g / 2) * 18 + 2 + (g % 2) * 8 + j * 2);
    if constexpr (T == Q2_K || T == Q3_K || T == Q6_K) {
        // Put four 2-bit codes from each half in the same lane.
        auto base = p + (T == Q2_K ? 16 : T == Q3_K ? 32 : 128) + g / 4 * 32 + j * 8;
        U q = 0;
#pragma unroll
        for (int t = 0; t < 8; t++)
            q |= ((U(base[t]) >> (2 * (g % 4))) & 3) << (t * 2);
        return q;
    }
    return 0;
}
// The activation fragments and MMA use the same order for every format.
// Adjacent lanes handle 8 neighboring weights, and never cross a scale.
template <Type T> __global__ void pack(const uint8_t *src, uint8_t *dst, int groups, int rope) {
    constexpr int sz = bytes<T>;
    constexpr int header = Tile<T>::header;
    __shared__ __align__(16) uint8_t tmp[16][(sz + 3) / 4 * 4];
    int tid = threadIdx.x;
    for (int i = tid; i < 8 * sz; i += blockDim.x) {
        int r = i / (sz / 2), j = i % (sz / 2);
        int row = blockIdx.y * 16 + r;
        if (rope) {
            int pos = row % rope;
            row = row - pos + (pos % (rope / 2)) * 2 + pos / (rope / 2);
        }
        auto *p = src + (size_t(row) * groups + blockIdx.x) * sz;
        reinterpret_cast<uint16_t *>(tmp[r])[j] = word(p + 2 * j);
    }
    __syncthreads();
    dst += (blockIdx.y * groups + blockIdx.x) * 16 * sz;
    if (tid < 16) {
        auto p = tmp[tid];
        if constexpr (T == Q8_0 || T == Q2_0) {
#pragma unroll
            for (int g = 0; g < 256 / format(T).block; g++)
                reinterpret_cast<uint16_t *>(dst)[16 * g + tid] = word(p + g * format(T).bytes);
        } else if constexpr (T == Q6_K) {
            reinterpret_cast<uint16_t *>(dst)[tid] = word(p + 208);
#pragma unroll
            for (int g = 0; g < 8; g++)
                reinterpret_cast<uint16_t *>(dst + 32)[g * 16 + tid] = word(p + 192 + g * 2);
        } else if constexpr (T == Q3_K) {
            reinterpret_cast<uint16_t *>(dst)[tid] = word(p + 108);
#pragma unroll
            for (int i = 0; i < 3; i++)
                reinterpret_cast<U *>(dst + 32)[i * 16 + tid] = loadA8Word(p + 96 + i * 4);
        } else if constexpr (T == Q2_K) {
            reinterpret_cast<U *>(dst)[tid] = loadA8Word(p + 80);
#pragma unroll
            for (int g = 0; g < 8; g++)
                reinterpret_cast<uint16_t *>(dst + 64)[g * 16 + tid] = word(p + g * 2);
        } else if constexpr (T == IQ1_M) {
            reinterpret_cast<uint2 *>(dst)[tid] = make_uint2(loadA8Word(p + 48), loadA8Word(p + 52));
        } else if constexpr (T == IQ1_S || iq2<T>) {
            reinterpret_cast<uint16_t *>(dst)[tid] = word(p);
            if constexpr (T == IQ2_XS || T == IQ2_S) {
#pragma unroll
                for (int i = 0; i < (T == IQ2_S ? 16 : 8); i++)
                    dst[32 + 16 * i + tid] = p[66 + i];
            }
        } else if constexpr (iq3<T>) {
            reinterpret_cast<uint16_t *>(dst)[tid] = word(p);
            if constexpr (T == IQ3_S) {
                reinterpret_cast<U *>(dst + 32)[tid] = loadA8Word(p + 106);
                reinterpret_cast<uint2 *>(dst + 96)[tid] = make_uint2(loadA8Word(p + 66), loadA8Word(p + 70));
            }
        } else if constexpr (T == IQ4_XS) {
            reinterpret_cast<uint2 *>(dst)[tid] = make_uint2(loadA8Word(p), loadA8Word(p + 4));
        } else {
            reinterpret_cast<uint4 *>(dst)[tid] = *reinterpret_cast<const uint4 *>(p);
        }
    }
    const int lane = tid % 32, c = lane / 4, j = lane % 4;
    auto lo = tmp[c], hi = tmp[c + 8];
    auto data = reinterpret_cast<U *>(dst + header);
    auto extra = data + Tile<T>::payload / 4;
    for (int g = tid / 32; g < 8; g += blockDim.x / 32) {
        int i = g * 32 + lane;
        if constexpr (T == Q8_0) {
            auto p = lo + 34 * g + 2 + j * 8, q = hi + 34 * g + 2 + j * 8;
            reinterpret_cast<uint4 *>(data)[i] =
                make_uint4(loadA8Word(p), loadA8Word(p + 4), loadA8Word(q), loadA8Word(q + 4));
        } else if constexpr (T == IQ2_XXS) {
            if (j == 0) {
                auto p = lo + 2 + 8 * g, q = hi + 2 + 8 * g;
                reinterpret_cast<uint4 *>(data)[g * 8 + c] =
                    make_uint4(loadA8Word(p), loadA8Word(p + 4), loadA8Word(q), loadA8Word(q + 4));
            }
        } else if constexpr (iq1<T>) {
            int l = T == IQ1_S ? 2 : 0;
            reinterpret_cast<uint16_t *>(data)[i] = lo[l + 4 * g + j] | U(hi[l + 4 * g + j]) << 8;
            if (j == 0) {
                auto highWord = [&](const uint8_t *p) { return word(p + (T == IQ1_S ? 34 : 32) + 2 * g); };
                extra[g * 8 + c] = highWord(lo) | highWord(hi) << 16;
            }
        } else if constexpr (iq2<T> || smallK<T>) {
            data[i] = code<T>(lo, g, j) | code<T>(hi, g, j) << 16;
            if constexpr (T == Q3_K) {
                auto highWord = [&](const uint8_t *p) {
                    U h = 0;
#pragma unroll
                    for (int t = 0; t < 8; t++)
                        h |= ((U(p[j * 8 + t]) >> g) & 1) << t;
                    return h;
                };
                reinterpret_cast<uint16_t *>(extra)[i] = highWord(lo) | (highWord(hi) << 8);
            }
        } else if constexpr (iq3<T>) {
            auto ix = [&](const uint8_t *p) { return word(p + 2 + g * 8 + j * 2); };
            data[i] = ix(lo) | (ix(hi) << 16);
            if (j == 0) {
                constexpr int s = T == IQ3_S ? 74 : 66;
                reinterpret_cast<uint2 *>(extra)[g * 8 + c] =
                    make_uint2(loadA8Word(lo + s + 4 * g), loadA8Word(hi + s + 4 * g));
            }
        } else {
            auto octet = [&](const uint8_t *p) {
                if constexpr (T == Q6_K) {
                    auto q = p + g / 4 * 64 + (g % 2) * 32 + j * 8;
                    int shift = 4 * (g / 2 % 2);
                    return ((loadA8Word(q) >> shift) & 0x0f0f0f0f) |
                           (((loadA8Word(q + 4) >> shift) & 0x0f0f0f0f) << 4);
                } else if constexpr (T == IQ4_XS) {
                    auto base = p + 8 + g * 16 + j % 2 * 8;
                    U a = (loadA8Word(base) >> (4 * (j / 2))) & 0x0f0f0f0f;
                    U b = (loadA8Word(base + 4) >> (4 * (j / 2))) & 0x0f0f0f0f;
                    return a | (b << 4);
                } else {
                    auto base = p + (T == Q5_K ? 48 : 16) + (g / 2) * 32 + j * 8;
                    U a = (loadA8Word(base) >> (4 * (g % 2))) & 0x0f0f0f0f;
                    U b = (loadA8Word(base + 4) >> (4 * (g % 2))) & 0x0f0f0f0f;
                    return a | (b << 4);
                }
            };
            reinterpret_cast<uint2 *>(data)[i] = make_uint2(octet(lo), octet(hi));
            if constexpr (T == Q6_K)
                extra[i] = code<T>(lo, g, j) | code<T>(hi, g, j) << 16;
            if constexpr (T == Q5_K) {
                auto high = [&](const uint8_t *p) {
                    U h = 0;
#pragma unroll
                    for (int k = 0; k < 8; k++)
                        h |= ((p[16 + 8 * j + k] >> g) & 1) << k;
                    return h;
                };
                reinterpret_cast<uint16_t *>(extra)[i] = high(lo) | (high(hi) << 8);
            }
        }
    }
}

template <Type T> __device__ __forceinline__ auto table() {
    if constexpr (iq1<T>)
        return iq1s_grid;
    else if constexpr (T == IQ2_S)
        return iq2s_grid;
    else if constexpr (T == IQ2_XS)
        return iq2xs_grid;
    else if constexpr (T == IQ2_XXS)
        return iq2xxs_grid;
    else if constexpr (T == IQ3_S)
        return iq3s_grid;
    else
        return iq3xxs_grid;
}
__device__ __forceinline__ U iq1MScale(const uint8_t *p) {
    return (p[1] >> 4) | (p[3] & 240) | ((p[5] & 240) << 4) | ((p[7] & 240) << 8);
}
struct Stripe {
    U a, b;
    float d, offset;
};

__device__ __forceinline__ U lut(U indices) {
    unsigned pairs = (indices | (indices >> 4)) & 0x00ff00ff;
    unsigned sel = (pairs | (pairs >> 8)) & 0x7777;
    unsigned low = __byte_perm(iq4Word(-127, -104, -83, -65), iq4Word(-49, -35, -22, -10), sel);
    unsigned high = __byte_perm(iq4Word(1, 13, 25, 38), iq4Word(53, 69, 89, 113), sel);
    unsigned mask = ((indices & 0x08080808) >> 3) * 255u;
    return (mask & high) | (~mask & low);
}
__device__ __forceinline__ U bit4(U bits) {
    return ((bits & 15) * 0x00204081u & 0x01010101u) << 4;
}

__device__ __forceinline__ U unpack2(U v) {
    v &= 255;
    v = (v | (v << 12)) & 0x000f000f;
    return (v | (v << 6)) & 0x03030303;
}
template <Type T, bool Fold = false, typename Grid>
__device__ __forceinline__ void read(const uint8_t *src, int g, int lane, Grid grid, Stripe (&a)[2]) {
    const auto *data = reinterpret_cast<const U *>(src + Tile<T>::header);
    const auto *extra = data + Tile<T>::payload / 4;
    int i = g * 32 + lane, c = lane / 4, j = lane % 4;
    if constexpr (T == Q8_0) {
        uint4 u = reinterpret_cast<const uint4 *>(data)[i];
        a[0] = {u.x, u.y, fp16(src + 32 * g + 2 * c), 0};
        a[1] = {u.z, u.w, fp16(src + 32 * g + 2 * (c + 8)), 0};
    } else if constexpr (iq1<T> || iq2<T>) {
        U codes = 0, high = 0;
        uint4 bits;
        if constexpr (T == IQ2_XXS)
            bits = reinterpret_cast<const uint4 *>(data)[g * 8 + c];
        else if constexpr (iq1<T>) {
            codes = word(reinterpret_cast<const uint8_t *>(data) + 2 * i);
            high = extra[g * 8 + c];
        } else
            codes = data[i];
#pragma unroll
        for (int s = 0; s < 2; s++) {
            int r = c + 8 * s;
            U id, sign;
            float d;
            if constexpr (iq1<T>) {
                U h = high >> (16 * s);
                id = (codes >> (8 * s)) & 255;
                if constexpr (T == IQ1_S) {
                    id |= ((h >> (3 * j)) & 7) << 8;
                    sign = (h >> 15) & 1;
                    d = Fold ? float(2 * ((h >> 12) & 7) + 1)
                             : fp16(src + 2 * r) * (2 * ((h >> 12) & 7) + 1) * .125f;
                } else {
                    id |= ((h >> (4 * j)) & 7) << 8;
                    sign = (h >> (4 * j + 3)) & 1;
                    auto p = src + 8 * r;
                    U u = iq1MScale(p);
                    U sc = (word(p + 2 * (g / 2)) >> (3 * ((g % 2) * 2 + j / 2))) & 7;
                    d = Fold ? float(2 * sc + 1) : __half2float(__ushort_as_half(u)) * (2 * sc + 1) * .125f;
                }
            } else if constexpr (T == IQ2_XXS) {
                id = ((s ? bits.z : bits.x) >> (8 * j)) & 255;
                U h = s ? bits.w : bits.y;
                sign = iqSigns((h >> (7 * j)) & 127);
                d = Fold ? float(2 * (h >> 28) + 1) : fp16(src + 2 * r) * (.5f + (h >> 28)) * .25f;
            } else {
                U q = (codes >> (16 * s)) & 65535;
                if constexpr (T == IQ2_XS) {
                    id = q & 511;
                    sign = iqSigns(q >> 9);
                } else {
                    id = (q & 255) | (((U(src[32 + 16 * g + r]) >> (2 * j)) & 3) << 8);
                    sign = q >> 8;
                }
                int sc = (src[(T == IQ2_XS ? 32 : 160) + g * 16 + r] >> (4 * (j / 2))) & 15;
                d = Fold ? float(2 * sc + 1) : fp16(src + 2 * r) * (.5f + sc) * .25f;
            }
            if constexpr (sizeof(*grid) == 4) {
                U selectors = grid[id];
                if constexpr (iq1<T>) {
                    selectors |= sign ? 0x44444444 : 0u;
                } else {
                    // Expand bit 2 of each PRMT selector in parallel for both octets.
                    U v = ((sign & 0x07) | ((sign & 0x70) << 12)) * 0x124u;
                    selectors |= (v & 0x4440444u) | (((sign & 8) | ((sign & 128) << 12)) << 11);
                }
                // IQ1 selector 3 represents -1. Folded values use an
                // unsigned byte bias for conversion to half below.
                constexpr U bias = Fold ? 0x80808080u : 0;
                constexpr U lo = ((iq1<T>) ? 0xf9000901u : 0x002b1908u) ^ bias;
                constexpr U hi = ((iq1<T>) ? 0xf70007ffu : 0x00d5e7f8u) ^ bias;
                a[s] = {__byte_perm(lo, hi, selectors), __byte_perm(lo, hi, selectors >> 16), d, 0};
            } else {
                uint64_t entry = grid[id];
                auto decode = [&](U q) {
                    if constexpr (iq1<T>)
                        return U(__vadd4((q & 0x1f1f1f1f) << 3, sign ? 0xffffffff : 0x01010101));
                    else
                        return U(iqApplySigns(q, sign));
                };
                U l = decode(U(entry));
                if constexpr (!iq1<T>)
                    sign >>= 4;
                a[s] = {l, decode(U(entry >> 32)), d, 0};
            }
        }
    } else if constexpr (smallK<T> || T == Q6_K) {
        U codes = T == Q6_K ? extra[i] : data[i];
        U signs = T == Q3_K ? word(reinterpret_cast<const uint8_t *>(extra) + i * 2) : 0;
#pragma unroll
        for (int s = 0; s < 2; s++) {
            int r = c + 8 * s;
            U q = codes >> (16 * s), l = unpack2(q), h = unpack2(q >> 8);
            if constexpr (T == Q2_0) {
                a[s] = {U(__vsub4(l, 0x01010101)), U(__vsub4(h, 0x01010101)), fp16(src + 32 * (g / 2) + 2 * r),
                        0};
            } else if constexpr (T == Q2_K) {
                U sc = src[64 + 32 * g + 2 * r + j / 2];
                a[s] = {l, h, fp16(src + 4 * r) * (sc & 15), -fp16(src + 4 * r + 2) * (sc >> 4)};
            } else if constexpr (T == Q3_K) {
                int z = 2 * g + j / 2;
                int qlo = (src[32 + 64 * (z % 8 / 4) + r * 4 + z % 4] >> (4 * (z / 8))) & 15;
                int qhi = (src[160 + r * 4 + z % 4] >> (2 * (z / 4))) & 3;
                U neg = (~signs) >> (8 * s);
                l |= (bit4(neg) >> 4) * 252;
                h |= (bit4(neg >> 4) >> 4) * 252;
                a[s] = {l, h, Fold ? float(qlo + 16 * qhi - 32) : fp16(src + 2 * r) * (qlo + 16 * qhi - 32), 0};
            } else {
                U low = data[2 * i + s];
                l = U(__vsub4((low & 0x0f0f0f0f) | (l << 4), 0x20202020));
                h = U(__vsub4(((low >> 4) & 0x0f0f0f0f) | (h << 4), 0x20202020));
                a[s] = {l, h, fp16(src + 2 * r) * int8_t(src[32 + 32 * g + 2 * r + j / 2]), 0};
            }
        }
    } else if constexpr (iq3<T>) {
        U ids = data[i];
        uint2 signs = reinterpret_cast<const uint2 *>(extra)[g * 8 + c];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            int row = c + s * 8;
            U q = (ids >> (16 * s)) & 65535;
            U l = q & 255, h = q >> 8, mask = s ? signs.y : signs.x;
            float d = fp16(src + 2 * row);
            if constexpr (T == IQ3_S) {
                U high = src[96 + row * 8 + g] >> (2 * j);
                l |= (high & 1) << 8;
                h |= (high & 2) << 7;
                mask >>= j * 8;
                d *= 1 + 2 * nibble(src + 32 + row * 4, g);
            } else {
                d *= .5f * (.5f + (mask >> 28));
                mask = iqSigns((mask >> (7 * j)) & 127);
            }
            a[s] = {U(iqApplySigns(grid[l], mask)), U(iqApplySigns(grid[h], mask >> 4)), d, 0};
        }
    } else {
        uint2 codes = reinterpret_cast<const uint2 *>(data)[i];
        U high = T == Q5_K ? word(reinterpret_cast<const uint8_t *>(extra) + 2 * i) : 0;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            U u = s ? codes.y : codes.x;
            U l = u & 0x0f0f0f0f, h = (u >> 4) & 0x0f0f0f0f;
            int row = c + s * 8;
            if constexpr (T == IQ4_XS) {
                auto p = src + row * 8;
                int scale = nibble(p + 4, g) | ((word(p + 2) >> (2 * g) & 3) << 4);
                a[s] = {lut(l), lut(h), fp16(p) * (scale - 32), 0};
            } else {
                if constexpr (T == Q5_K) {
                    l |= bit4(high >> (s * 8));
                    h |= bit4(high >> (s * 8 + 4));
                }
                const auto *p = src + row * 16;
                const auto *v = p + 4;
                int scale = g < 4 ? v[g] & 63 : (v[g + 4] & 15) | ((v[g - 4] >> 6) << 4);
                int minv = g < 4 ? v[g + 4] & 63 : (v[g + 4] >> 4) | ((v[g] >> 6) << 4);
                a[s] = {l, h, fp16(p) * scale, -fp16(p + 2) * minv};
            }
        }
    }
}

// Keep both 16- and 32-element scale groups exact. For Q3_K negate the
// signed product and the scale to fit the full range [-128,124] in a byte.
template <Type T> __global__ void groupInt(const uint8_t *w, GGTile<ggGroupSize(T)> *y, float *offsets, int k) {
    const int g = threadIdx.x / 32, lane = threadIdx.x % 32;
    auto *base = w + size_t(blockIdx.x) * 16 * bytes<T>;
    Stripe a[2];
    read<T, T == Q3_K || T == IQ1_M || T == IQ2_S || T == IQ2_XS>(base, g, lane, table<T>(), a);
    auto &tile = y[blockIdx.x * 8 + g];
#pragma unroll
    for (int s = 0; s < 2; s++) {
        int r = lane / 4 + s * 8;
        uint2 q{a[s].a, a[s].b};
        float d = a[s].d;
        if constexpr (affine<T>) {
            constexpr int step = ggOffsetStep(T);
            if (lane % (step / 8) == 0) {
                int row = (blockIdx.x / (k / 256)) * 16 + r;
                int col = (blockIdx.x % (k / 256)) * 256 + g * 32 + (lane % 4) * 8;
                offsets[row * (k / step) + col / step] = a[s].offset;
            }
            if constexpr (T == Q2_K) {
                int factor = base[64 + g * 32 + r * 2 + lane % 4 / 2] & 15;
                // Every 2-bit code times the 4-bit factor fits in its own byte.
                q.x *= factor;
                q.y *= factor;
                d = fp16(base + 4 * r);
            }
        }
        if constexpr (T == Q3_K) {
#pragma unroll
            for (int j = 0; j < 8; j++)
                reinterpret_cast<int8_t *>(&q)[j] *= -int(d);
            d = -fp16(base + 2 * r);
        }
        if constexpr (ggGroupSize(T) == 16) {
            // Keep the original FP16 superblock and both integer multipliers.
            U coeff = T == Q6_K ? base[32 + 32 * g + 2 * r + (lane % 4) / 2] : U(d);
            U scale = T == IQ1_M ? iq1MScale(base + 8 * r) : word(base + 2 * r);
            U other = __shfl_xor_sync(0xffffffff, coeff, 2);
            if (lane % 4 == 0)
                tile.d[r] = __uint_as_float(scale | (coeff << 16) | (other << 24));
        } else if (lane % 4 == 0) {
            tile.d[r] = d;
        }
        reinterpret_cast<uint2 *>(tile.q[r])[lane % 4] = q;
    }
}

// Write 8 contiguous weights for each of 16 output channels.
template <Type T> __global__ void expand(const uint8_t *w, __half *y, int k) {
    const int g = threadIdx.x / 32, lane = threadIdx.x % 32;
    int group = blockIdx.x % (k / 256);
    int base = blockIdx.x / (k / 256) * 16 + lane / 4;
    Stripe a[2];
    read<T>(w + size_t(blockIdx.x) * 16 * bytes<T>, g, lane, table<T>(), a);
#pragma unroll
    for (int s = 0; s < 2; s++) {
        alignas(16) __half v[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            U q = j < 4 ? a[s].a : a[s].b;
            v[j] = __float2half(a[s].d * int8_t(q >> (8 * (j % 4))) + a[s].offset);
        }
        auto dst =
            y + size_t(base & ~15) * k + (group * 256 + g * 32 + lane % 4 * 8) * 16 + (lane / 4 + s * 8) * 8;
        *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<uint4 *>(v);
    }
}

// Retain the BF16 input's full significand on Turing and accumulate in
// FP32. The selectable A8 mode uses the original per-32 FP32 scale.
template <bool A8> struct Inputs {
    using Vec = std::conditional_t<A8, uint2, uint4>;
    Vec values[32];
    float2 scale[4], sum[3][4];
};
template <bool A8> __global__ void prepare(const B *x, Inputs<A8> *dst, int m, int k) {
    int b = blockIdx.x, row = blockIdx.y * 8 + threadIdx.x / 32, l = threadIdx.x % 32;
    float v = row < m ? float(x[row * k + b * 32 + l]) : 0.f;
    float d = 1.f;
    auto &a = dst[blockIdx.y * (k / 32) + b];
    int pos = row % 8 * 32 + l;
    if constexpr (A8) {
        float peak = fabsf(v);
#pragma unroll
        for (int i = 16; i; i /= 2)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, i));
        d = peak / 127.f;
        int q = d ? __float2int_rn(v / d) : 0;
        reinterpret_cast<int8_t *>(a.values)[pos] = int8_t(q);
        v = float(q);
    } else {
        auto h = __float2half(v);
        reinterpret_cast<__half *>(a.values)[pos] = h;
        v = __half2float(h);
    }
#pragma unroll
    for (int i = 8; i; i /= 2)
        v += __shfl_xor_sync(0xffffffff, v, i);
    if (l % 16 == 0)
        reinterpret_cast<float *>(a.sum[1 + l / 16])[row % 8] = v * d;
    v += __shfl_xor_sync(0xffffffff, v, 16);
    if (l == 0) {
        if constexpr (A8)
            reinterpret_cast<float *>(a.scale)[row % 8] = d;
        reinterpret_cast<float *>(a.sum[0])[row % 8] = v * d;
    }
}

// All eight-bit integer codes are exactly representable in half precision.
__device__ __forceinline__ U halfPair(U q, U sel) {
    U v = __byte_perm(q ^ 0x80808080u, 0x64646464u, sel);
    U a;
    asm("sub.rn.f16x2 %0,%1,%2;" : "=r"(a) : "r"(v), "r"(0x64806480u));
    return a;
}
__device__ __forceinline__ void mma(float c[4], U a, U b, U x) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a), "r"(b), "r"(x));
}
__device__ __forceinline__ void imma(int *c, U a, U x) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a), "r"(x));
}

template <Type T, bool A8, int Warps, int Tiles = 1>
__global__ __launch_bounds__(32 * Warps) void project(const uint8_t *w, const Inputs<A8> *x, Output out, int m,
                                                      int k) {
    static_assert(Tiles == 1 || A8 || (T != Q2_K && T != Q6_K));
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, j = lane % 4;
    auto grid = [] {
        if constexpr (iq1<T> || iq2<T>) {
            constexpr int count = iq1<T> ? 2048 : T == IQ2_S ? 1024 : T == IQ2_XS ? 512 : 256;
            // Each codebook vector expands to eight selectors for PRMT.
            // IQ1 uses {-1,0,1}; IQ2 uses {8,25,43}. Bit 2 selects the sign.
            __shared__ unsigned compressed[count];
            for (int i = threadIdx.x; i < count; i += 32 * Warps) {
                auto v = table<T>()[i];
                auto partial = [](U a) {
                    a = (iq1<T>) ? (a & 0x03030303) : ((a >> 4) & 0x03030303);
                    return a | (a >> 4);
                };
                compressed[i] = __byte_perm(partial(U(v)), partial(U(v >> 32)), 0x6420);
            }
            __syncthreads();
            return (U *)compressed;
        } else if constexpr (T == IQ3_S)
            return mmqTable<true, 32 * Warps>(iq3s_grid);
        else if constexpr (T == IQ3_XXS)
            return mmqTable<true, 32 * Warps>(iq3xxs_grid);
        else
            return nullptr;
    }();
    float acc[Tiles][4]{};
    int groups = k / 256;
    w += size_t(blockIdx.x) * groups * 16 * bytes<T>;
    x += blockIdx.y * groups * 8 * Tiles;
    constexpr bool Fold = !A8 && (sub16<T> || iq1<T> || iq2<T>) && T != Q2_K && T != Q6_K;
    for (int b = warp; b < groups; b += Warps) {
        auto base = w + b * 16 * bytes<T>;
        float block[Tiles][4]{};
        constexpr int Unroll = Tiles > 1                     ? ((iq2<T> || iq1<T> || T == Q3_K) ? 2 : 4)
                               : iq3<T> && !A8 && Warps == 4 ? 2
                                                             : 8;
#pragma unroll Unroll
        for (int g = 0; g < 8; g++) {
            Stripe a[2];
            read<T, Fold>(base, g, lane, grid, a);
            // Reorder each weight stripe once, before sharing it across the
            // two activation tiles. Both tiles use the same K16 boundaries.
            auto exchange = [&](U &l, U &h) {
                U peer = __shfl_xor_sync(0xffffffff, j < 2 ? h : l, 2);
                if (j < 2)
                    h = peer;
                else
                    l = peer;
            };
            if constexpr (sub16<T> && !Fold) {
                exchange(a[0].a, a[0].b);
                exchange(a[1].a, a[1].b);
            }
#pragma unroll
            for (int t = 0; t < Tiles; t++) {
                const auto &v = x[t * groups * 8 + b * 8 + g];
                auto u = v.values[lane];
                // These formats encode an integer K16 scale under one K256
                // superblock scale. The largest possible product is 43*31=1333,
                // exactly representable in FP16. Accumulate the dot in FP32
                // before applying the common scale, avoiding cross-lane swaps.
                if constexpr (Fold) {
                    U d0 = U(__half_as_ushort(__float2half(a[0].d))) * 65537u,
                      d1 = U(__half_as_ushort(__float2half(a[1].d))) * 65537u;
                    auto cvt = [](U v, U sel, U d) {
                        U q = __byte_perm(v ^ ((iq2<T> || iq1<T>) ? 0u : 0x80808080u), 0x64646464u, sel);
                        U neg;
                        asm("mul.rn.f16x2 %0,%1,%2;" : "=r"(neg) : "r"(d), "r"(0xe480e480u));
                        asm("fma.rn.f16x2 %0,%1,%2,%3;" : "=r"(q) : "r"(q), "r"(d), "r"(neg));
                        return q;
                    };
                    mma(block[t], cvt(a[0].a, 0x4140, d0), cvt(a[1].a, 0x4140, d1), u.x);
                    mma(block[t], cvt(a[0].a, 0x4342, d0), cvt(a[1].a, 0x4342, d1), u.y);
                    mma(block[t], cvt(a[0].b, 0x4140, d0), cvt(a[1].b, 0x4140, d1), u.z);
                    mma(block[t], cvt(a[0].b, 0x4342, d0), cvt(a[1].b, 0x4342, d1), u.w);
                } else {
                    if constexpr (sub16<T>) {
                        if constexpr (A8)
                            exchange(u.x, u.y);
                        else {
                            exchange(u.x, u.z);
                            exchange(u.y, u.w);
                        }
                    }
#pragma unroll
                    for (int part = 0; part < ((sub16<T>) ? 2 : 1); part++) {
                        float dot[4]{};
                        if constexpr (A8) {
                            int s[4]{};
                            imma(s, part ? a[0].b : a[0].a, part ? u.y : u.x);
                            imma(s + 2, part ? a[1].b : a[1].a, part ? u.y : u.x);
                            if constexpr (!sub16<T>) {
                                imma(s, a[0].b, u.y);
                                imma(s + 2, a[1].b, u.y);
                            }
                            float2 d = v.scale[j];
#pragma unroll
                            for (int i = 0; i < 4; i++)
                                dot[i] = float(s[i]) * (i % 2 ? d.y : d.x);
                        } else {
                            U l = part ? a[0].b : a[0].a, h = part ? a[1].b : a[1].a;
                            mma(dot, halfPair(l, 0x4140), halfPair(h, 0x4140), part ? u.z : u.x);
                            mma(dot, halfPair(l, 0x4342), halfPair(h, 0x4342), part ? u.w : u.y);
                            if constexpr (!sub16<T>) {
                                mma(dot, halfPair(a[0].b, 0x4140), halfPair(a[1].b, 0x4140), u.z);
                                mma(dot, halfPair(a[0].b, 0x4342), halfPair(a[1].b, 0x4342), u.w);
                            }
                        }
#pragma unroll
                        for (int i = 0; i < 4; i++) {
                            float scale = a[i / 2].d;
                            if constexpr (sub16<T>)
                                scale = __shfl_sync(0xffffffff, scale, 2 * part, 4);
                            acc[t][i] += scale * dot[i];
                            if constexpr (affine<T>) {
                                float offset = a[i / 2].offset;
                                if constexpr (sub16<T>)
                                    offset = __shfl_sync(0xffffffff, offset, 2 * part, 4);
                                float2 sums = v.sum[(sub16<T>) ? part + 1 : 0][j];
                                acc[t][i] += offset * (i % 2 ? sums.y : sums.x);
                            }
                        }
                    }
                }
            }
        }
        if constexpr (Fold) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int row = lane / 4 + i / 2 * 8;
                float d;
                if constexpr (T == IQ1_M) {
                    auto p = base + 8 * row;
                    U u = iq1MScale(p);
                    d = __half2float(__ushort_as_half(u)) * .125f;
                } else
                    d = fp16(base + 2 * row) * ((iq2<T> || iq1<T>) ? .125f : 1.f);
#pragma unroll
                for (int t = 0; t < Tiles; t++)
                    acc[t][i] += block[t][i] * d;
            }
        }
    }
    __shared__ float partial[Tiles][Warps][4][32];
#pragma unroll
    for (int t = 0; t < Tiles; t++)
#pragma unroll
        for (int i = 0; i < 4; i++)
            partial[t][warp][i][lane] = acc[t][i];
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 4 * Tiles; q += Warps) {
        int p = q + warp, t = p / 4, i = p % 4;
        int row = (blockIdx.y * Tiles + t) * 8 + j * 2 + i % 2, col = blockIdx.x * 16 + lane / 4 + i / 2 * 8;
        if (t < Tiles && row < m) {
            float s = 0;
#pragma unroll
            for (int l = 0; l < Warps; l++)
                s += partial[t][l][i][lane];
            out.put(row, col, s);
        }
    }
}
template <Type T, bool A8>
void launch(Device &d, const uint8_t *w, B *x, Output out, int m, int n, int k, InputLayout &prepared) {
    constexpr int warps = T == IQ1_M || T == IQ1_S || T == IQ2_XXS || T == Q2_0 || T == Q4_K || T == Q5_K ||
                                  T == Q8_0 || (!A8 && (T == IQ2_XS || iq3<T>))
                              ? 4
                              : 8;
    constexpr int per = sizeof(Inputs<A8>);
    int rows = int(BlasBytes / (per * (k / 32))) * 8;
    auto *buf = static_cast<Inputs<A8> *>(d.t.blasSpace);
    constexpr auto layout = A8 ? InputLayout::TileA8 : InputLayout::TileHalf;
    for (int first = 0; first < m; first += rows) {
        int count = std::min(m - first, rows), tiles = (count + 7) / 8;
        if (prepared != layout || m > rows)
            prepare<A8><<<dim3(k / 32, tiles), 256, 0, d.stream>>>(x + first * k, buf, count, k);
        prepared = m > rows ? InputLayout::None : layout;
        // Neighboring verification tiles can reuse one GGUF read and codebook
        // lookup. Leave a single tile for a tail without padded weight reads.
        int done = 0;
        if constexpr (A8 || (T != Q6_K && T != Q2_K)) {
            if (tiles >= 2) {
                // Two tiles benefit from a wider split along K. IQ1 uses
                // the larger codebook and favors smaller thread blocks.
                constexpr int W = !A8 || iq1<T> ? 4 : T == IQ3_XXS ? 13 : 16;
                project<T, A8, W, 2><<<dim3(n / 16, tiles / 2), 32 * W, 0, d.stream>>>(w, buf, out, count, k);
                done = tiles / 2 * 16;
            }
        }
        if (done < count) {
            auto tail = out;
            tail.data += size_t(done) * tail.stride;
            const auto *in = buf + done / 8 * (k / 32);
            dim3 grid(n / 16, tiles - done / 8);
            // Thin K/V shards have many more K groups than outputs. Increase
            // the number of warps per output tile instead of a grid reduction.
            auto run = [&](auto countWarps) {
                constexpr int W = decltype(countWarps)::value;
                project<T, A8, W><<<grid, W * 32, 0, d.stream>>>(w, in, tail, count - done, k);
            };
            if constexpr (T == Q5_K || T == Q4_K || T == IQ4_XS || T == Q8_0) {
                if (k >= 4096 && n <= 2048 && grid.y == 1)
                    run(std::integral_constant<int, 16>{});
                else
                    run(std::integral_constant<int, warps>{});
            } else if constexpr (!A8 && iq3<T>) {
                // Feed extra warps on the shorter attention and FFN shards.
                // 13 partitions exactly cover both H/256 and F/256 groups.
                constexpr int W = T == IQ3_S ? 13 : 8;
                if (n <= H / 2 || (n > H && n <= F / 2))
                    run(std::integral_constant<int, W>{});
                else
                    run(std::integral_constant<int, warps>{});
            } else
                run(std::integral_constant<int, warps>{});
        }
        out.data += size_t(count) * out.stride;
    }
}
} // namespace gg75
