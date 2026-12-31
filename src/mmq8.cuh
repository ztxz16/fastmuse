namespace {
// Quantize 32 consecutive values across four lanes. Each lane contributes
// eight values. Pad only to a 16-row tile, never read beyond the input.
template <bool Mirror, typename T = __half, class Tile = Q8Tile>
__device__ __forceinline__ void storeGroup(uint4 v, Tile *dst, Tile *peer, int r) {
    int lane = threadIdx.x & 3;
    float a[8], maxv = 0.f;
    if constexpr (std::is_same_v<T, __half>) {
        const __half2 *h = reinterpret_cast<const __half2 *>(&v);
        __half2 peak = __habs2(h[0]);
#pragma unroll
        for (int i = 1; i < 4; ++i)
            peak = __hmax2(peak, __habs2(h[i]));
        maxv = fmaxf(__low2float(peak), __high2float(peak));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __half22float2(h[i]);
            a[i * 2] = f.x;
            a[i * 2 + 1] = f.y;
        }
    } else {
        auto *p = reinterpret_cast<const T *>(&v);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            a[i] = __bfloat162float(p[i]);
            maxv = fmaxf(maxv, fabsf(a[i]));
        }
    }
    maxv = fmaxf(maxv, __shfl_xor_sync(0xffffffff, maxv, 2));
    maxv = fmaxf(maxv, __shfl_xor_sync(0xffffffff, maxv, 1));
    constexpr bool wide = std::is_same_v<Tile, GGIntTile>;
    float inv = maxv ? 127.f / maxv : 0.f;
    float scale = maxv / 127.f;
    uint2 z;
#pragma unroll
    for (int i = 0; i < 8; i++)
        reinterpret_cast<signed char *>(&z)[i] =
            wide ? (scale ? __float2int_rn(a[i] / scale) : 0) : __float2int_rn(a[i] * inv);
    reinterpret_cast<uint2 *>(dst->q[r])[lane] = z;
    if constexpr (Mirror)
        reinterpret_cast<uint2 *>(peer->q[r])[lane] = z;
    if (lane == 0) {
        std::conditional_t<wide, float, uint16_t> s;
        if constexpr (wide)
            s = scale;
        else
            s = __half_as_ushort(__float2half_rn(maxv * (1.f / 127.f)));
        dst->d[r] = s;
        if constexpr (Mirror)
            peer->d[r] = s;
    }
}
template <int K> __global__ void quantGroups(const B *x, Q8Tile *out, int m) {
    int row = blockIdx.x * 16 + threadIdx.x / 16, group = blockIdx.y * 4 + (threadIdx.x % 16) / 4;
    uint4 v = *reinterpret_cast<const uint4 *>(x + size_t(min(row, m - 1)) * K + group * 32 + (threadIdx.x & 3) * 8);
    storeGroup<false, B, Q8Tile>(v, out + blockIdx.x * (K / 32) + group, nullptr, row % 16);
}

// Each warp owns 32 x 32 outputs. Register accumulators are FP32;
// the integer dot restarts at each Q8_0 scale boundary.
template <int K, bool Product, bool Dual, int GroupM>
__global__ __launch_bounds__(512, 1) void mmq8(const Q8Tile *__restrict__ a, const Q8Tile *__restrict__ w,
                                               B *__restrict__ local, B *__restrict__ remote, int m, int n,
                                               int stride) {
    constexpr int Rows = 128, Cols = 128, Stage = 2, Depth = 2 * Stage, Width = Product ? Cols / 2 : Cols;
    static_assert(K % (32 * Depth) == 0);
    constexpr int Threads = 512;
    int bm, bn;
    fp8TileCoord<GroupM>((m + Rows - 1) / Rows, n / Cols, bm, bn);
    const int tid = threadIdx.x, lane = tid & 31;
    const int wm = tid / 128, wn = tid / 32 % 4;
    constexpr int Step = 2 * Depth;
    extern __shared__ uint4 sm[];
    constexpr int DS = (Rows + Cols) * Step;
    auto *scales = reinterpret_cast<float *>(sm + DS);
    // A store covers both halves of four rows, an ldmatrix reads one
    // half of eight. Give each access all eight 16-byte bank groups.
    auto ptr = [&](int r, int c) {
        const int bank = (r & 3) * 2 + ((r >> 2) & 1);
        return sm + r * Step + (c ^ bank);
    };
    const int wr = wm * 32 + (lane >> 2);
    const int wc = wn * 16 + 2 * (lane & 3);
    float acc[4][4][2] = {};
    // Eight warps fetch activations and eight fetch weights. One warp
    // streams two neighboring groups for a 16-row tile, then converts
    // its scales once for all the warps that reuse them.
    const int index = tid / 32;
    const int row = tid / 2;
    const int aidx = min(bm * (Rows / 16) + index, (m - 1) / 16);
    const int wi = index % 8;
    const int widx = bn * (Width / 16) + (Product ? (wi % 4 + (wi / 4) * (n / 32)) : wi);
    const auto *base = index < Rows / 16 ? (a + aidx * (K / 32)) : (w + widx * (K / 32));
    const unsigned off = unsigned(__cvta_generic_to_shared(ptr(row, lane & 1)));
    uint4 data[Stage];
    uint16_t scale[Stage];
    auto fetch = [&](int j) {
#pragma unroll
        for (int i = 0; i < Stage; i++) {
            auto *tile = base + j + i;
            data[i] = __ldg(reinterpret_cast<const uint4 *>(tile->q) + lane);
            scale[i] = __ldg(tile->d + lane / 2);
        }
    };
    // Interleave the four activation scales for each lane so a single
    // vector load supplies all four rows. Weight scales are already paired.
    int sr = row / 32 * 32 + row % 8 * 4 + row % 32 / 8;
    if (row >= Rows)
        sr = row;
    auto put = [&](int pos) {
#pragma unroll
        for (int i = 0; i < Stage; i++) {
            fp8StU4(off ^ ((pos + i) * 32), data[i]);
            if (!(lane & 1))
                scales[(pos + i) * (Rows + Cols) + sr] = __half2float(__ushort_as_half(scale[i]));
        }
    };
    fetch(0);
    put(0);
    __syncthreads();
    unsigned la = unsigned(__cvta_generic_to_shared(ptr(wm * 32 + lane, 0)));
    unsigned lb =
        unsigned(__cvta_generic_to_shared(ptr(Rows + wn * 16 + lane % 16 + (lane / 16) * (Cols / 2), 0)));
#pragma unroll 1
    for (int j = 0; j < K / 32; j += Stage) {
        // Ping-pong between disjoint K slices. Only one block barrier is
        // needed to publish the next stage and retire the current reads.
        const int slot = j & Stage;
        bool more = j + Stage < K / 32;
        if (more)
            fetch(j + Stage);
#pragma unroll
        for (int f = 0; f < Stage; f++) {
            int g = f + slot;
            unsigned al[4], ah[4], bl[4], bh[4];
            fp8LdM4(al, la ^ (32 * g));
            fp8LdM4(ah, la ^ (32 * g + 16));
            fp8LdM4(bl, lb ^ (32 * g));
            fp8LdM4(bh, lb ^ (32 * g + 16));
            alignas(16) float s[4];
            *reinterpret_cast<float4 *>(s) =
                *reinterpret_cast<const float4 *>(scales + g * (Rows + Cols) + wm * 32 + (lane >> 2) * 4);
            float2 t[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                t[i] = *reinterpret_cast<float2 *>(scales + g * (Rows + Cols) + Rows + wc + (i % 2) * 8 +
                                                   (i / 2) * (Cols / 2));
            }
            // The fused epilogue needs more registers. Release the
            // staged data before the final dot products. A uniform
            // final store repeats the last tile in the unused buffer.
            if (Product && f + 1 == Stage) {
                put(slot ^ Stage);
                __syncthreads();
            }
#pragma unroll
            for (int i = 0; i < 4; i++) {
#pragma unroll
                for (int z = 0; z < 4; z++) {
                    // Split conversions between I2F and FP32 subtraction.
                    // 0x4b400000 encodes 1.5 * 2^23. Adding a signed
                    // 32-term dot to its mantissa is exact (|dot| <= 2^19).
                    constexpr int Offset = 0x4b400000;
                    const bool bias = Product ? i % 2 == 0 : (i + z) % 2 != 0;
                    int v[2] = {bias ? Offset : 0, bias ? Offset : 0};
                    imma(v, al[i], bl[z]);
                    imma(v, ah[i], bh[z]);
                    acc[i][z][0] +=
                        (bias ? __int_as_float(v[0]) - __int_as_float(Offset) : float(v[0])) * (s[i] * t[z].x);
                    acc[i][z][1] +=
                        (bias ? __int_as_float(v[1]) - __int_as_float(Offset) : float(v[1])) * (s[i] * t[z].y);
                }
            }
        }
        if (!Product && more) {
            put(slot ^ Stage);
            __syncthreads();
        }
    }
    __syncthreads();
    auto *tile = reinterpret_cast<B *>(sm);
    auto swizzle = [](int r, int c) { return ((r & 3) * 8) ^ c; };
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int r = wr + 8 * i;
#pragma unroll
        for (int l = 0; l < 2; l++) {
#pragma unroll
            for (int p = 0; p < 2; p++) {
                int c = wc + 8 * l + p;
                B x = B(acc[i][l][p]), y = B(acc[i][l + 2][p]);
                if constexpr (Product)
                    reinterpret_cast<__half *>(tile)[r * Width + swizzle(r, c)] =
                        __float2half(float(B(float(x) / (1 + expf(-float(x))) * float(y))));
                else {
                    tile[r * Width + swizzle(r, c)] = x;
                    tile[r * Width + swizzle(r, c + Cols / 2)] = y;
                }
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Rows * Width / (8 * Threads); i++) {
        int idx = i * Threads + tid, r = idx / (Width / 8), c = idx % (Width / 8) * 8;
        if constexpr (Product) {
            uint4 v = *reinterpret_cast<uint4 *>(tile + r * Width + swizzle(r, c));
            int tileIndex = (bm * (Rows / 16) + r / 16) * (stride / 32) + bn * (Width / 32) + c / 32;
            // All lanes of a warp cover the same 16-row tile, including
            // the last partially populated tile of an append.
            if (bm * Rows + (r & ~15) < m)
                storeGroup<true>(v, reinterpret_cast<Q8Tile *>(local) + tileIndex,
                                 reinterpret_cast<Q8Tile *>(remote) + tileIndex, r % 16);
        } else if (bm * Rows + r < m) {
            uint4 v = *reinterpret_cast<uint4 *>(tile + r * Width + swizzle(r, c));
            int pos = (bm * Rows + r) * stride + bn * Width + c;
            *reinterpret_cast<uint4 *>(local + pos) = v;
            if constexpr (Dual)
                *reinterpret_cast<uint4 *>(remote + pos) = v;
        }
    }
}

template <int GroupN> __device__ __forceinline__ void fp8TileCoordN(int tilesM, int tilesN, int &bm, int &bn) {
    int linear = blockIdx.x, groupSize = GroupN * tilesM, groupId = linear / groupSize;
    int firstN = groupId * GroupN, curGroupN = min(GroupN, tilesN - firstN), inGroup = linear % groupSize;
    bn = firstN + (inGroup % curGroupN);
    bm = inGroup / curGroupN;
}

template <int I2F_Pairs> __device__ __forceinline__ bool mmq8UseBias(int i, int z) {
    int idx = i * 4 + z;
    return (((idx + 1) * I2F_Pairs) / 32) == ((idx * I2F_Pairs) / 32);
}

__device__ __forceinline__ void immaInit(int d[2], unsigned a, unsigned b, int init) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};"
        : "=r"(d[0]), "=r"(d[1])
        : "r"(a), "r"(b), "r"(init), "r"(init));
}

// Two alternating 128 x 32 INT8 panels for both operands, plus the
// activation and weight scales for each stage. A short weight group
// uses two independent scales for the two halves of the dot product.
constexpr int GgScaleCount = 256;
constexpr int GgProductShared = 16384 + 2 * GgScaleCount * sizeof(float);
template <class Tile> using GgActivation = std::conditional_t<std::is_same_v<Tile, Q8Tile>, Q8Tile, GGIntTile>;

// Four warps, 64x64 results each. Interleave IMMA and conversion of the
// previous row. PipeMode 0 uses the simple loop, 1 overlaps rows and 2 also
// moves the inter-tile barrier between the two halves of the warp tile.
template <int K, bool Product, bool Dual, class Tile = Q8Tile>
__global__ __launch_bounds__(128, 2) void mmq8_128t(const GgActivation<Tile> *__restrict__ a,
                                                    const Tile *__restrict__ w, B *__restrict__ local,
                                                    B *__restrict__ remote, int m, int n, int stride,
                                                    const float *offsets = nullptr, float factor = .125f) {
    constexpr int Rows = 128, Cols = 128, Width = Product ? Cols / 2 : Cols;
    constexpr int Groups = K / 32;
    constexpr int Group = Product && std::is_same_v<Tile, Q8Tile> ? 4 : 8;
    constexpr bool Split = std::is_same_v<Tile, GGShortTile>;
    constexpr int PipeMode = !std::is_same_v<Tile, Q8Tile> ? 0 : K == Q ? 1 : (!Product && K == H ? 2 : 0);
    constexpr int I2F_Pairs = K == Q ? 16 : (!Product && K == H ? 18 : 14);
    constexpr bool MidBar = PipeMode == 2;
    static_assert(Groups >= 2 && Groups % 2 == 0);
    int bm, bn;
    if constexpr (Product)
        fp8TileCoordN<Group>((m + Rows - 1) / Rows, n / Cols, bm, bn);
    else
        fp8TileCoord<Group>((m + Rows - 1) / Rows, n / Cols, bm, bn);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;

    extern __shared__ uint4 sm[];
    float *scales = reinterpret_cast<float *>(sm + 1024);
    auto dataAddr = [&](int r, int c) -> unsigned {
        return unsigned(__cvta_generic_to_shared(sm + r * 2 + (c ^ ((r >> 2) & 1))));
    };

    const int r0 = tid >> 1, r1 = r0 + 64, col = tid & 1, inT = r0 & 15;
    const int t0 = r0 >> 4, t1 = r1 >> 4;
    const auto *pa0 = a + min(bm * 8 + t0, (m - 1) / 16) * Groups;
    const auto *pa1 = a + min(bm * 8 + t1, (m - 1) / 16) * Groups;
    const int w0Idx = bn * (Width / 16) + t0;
    const int w1Idx = bn * (Width / 16) + (Product ? ((t1 - 4) + n / 32) : t1);
    const Tile *pw0 = w + w0Idx * Groups;
    const Tile *pw1 = w + w1Idx * Groups;

    const uint8_t *pA0 = reinterpret_cast<const uint8_t *>(pa0->q[inT]) + col * 16;
    const uint8_t *pA1 = reinterpret_cast<const uint8_t *>(pa1->q[inT]) + col * 16;
    const uint8_t *pB0 = reinterpret_cast<const uint8_t *>(pw0->q[inT]) + col * 16;
    const uint8_t *pB1 = reinterpret_cast<const uint8_t *>(pw1->q[inT]) + col * 16;
    auto *pS0 = pw0->d + inT;
    auto *pS1 = pw1->d + inT;
    auto *pS2 = pa0->d + inT;
    auto *pS3 = pa1->d + inT;
    static_assert(sizeof(Tile) == sizeof(*pa0));
    const unsigned stA0 = dataAddr(r0, col);
    auto permA = [](int r) { return (r & ~31) + (r & 7) * 4 + ((r & 31) >> 3); };
    auto permB = [](int r) { return 128 + (r & ~31) + ((r >> 1) & 3) * 8 + ((r >> 3) & 3) * 2 + (r & 1); };
    const int sr0 = (col == 0) ? permA(r0) : permB(r0);

    const unsigned la0 = dataAddr(wm * 64 + lane, 0), la0H = la0 ^ 16u;
    const unsigned lb0 = dataAddr(128 + wn * 32 + lane, 0), lb0H = lb0 ^ 16u;
    const int sOffA0 = wm * 64 + (lane >> 2) * 4;
    const int sOffB0 = 128 + wn * 32 + (lane & 3) * 8;

    float acc[8][8][2] = {};
    uint4 rA0, rA1, rB0, rB1;
    using Scale = std::conditional_t<std::is_same_v<Tile, Q8Tile>, uint16_t, float>;
    Scale rS0, rS1;

    auto get = [](const uint8_t *p) {
        if constexpr (std::is_same_v<Tile, Q8Tile>) {
            return __ldg(reinterpret_cast<const uint4 *>(p));
        } else {
            uint4 a;
            asm("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];"
                : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
                : "l"(p));
            return a;
        }
    };
    auto fetch = [&]() {
        rA0 = get(pA0);
        rA1 = get(pA1);
        rB0 = get(pB0);
        rB1 = get(pB1);
        rS0 = __ldg(col ? pS0 : pS2);
        rS1 = __ldg(col ? pS1 : pS3);
        pA0 += sizeof(*pa0);
        pA1 += sizeof(*pa1);
        pB0 += sizeof(Tile);
        pB1 += sizeof(Tile);
        pS0 += sizeof(Tile) / sizeof(Scale);
        pS2 += sizeof(*pa0) / sizeof(Scale);
        pS1 += sizeof(Tile) / sizeof(Scale);
        pS3 += sizeof(*pa1) / sizeof(Scale);
    };
    auto put = [&](unsigned noff, int nst) {
        unsigned sb = stA0 + noff;
        fp8StU4(sb, rA0);
        fp8StU4(sb + 2048u, rA1);
        fp8StU4(sb + 4096u, rB0);
        fp8StU4(sb + 6144u, rB1);
        float *scDst = scales + nst * GgScaleCount + sr0;
        if constexpr (std::is_same_v<Tile, Q8Tile>) {
            scDst[0] = __half2float(__ushort_as_half(rS0));
            scDst[64] = __half2float(__ushort_as_half(rS1));
        } else {
            scDst[0] = rS0;
            scDst[64] = rS1;
        }
    };

    // The 32-term INT8 dot product fits inside +/- 2^19. Biasing the
    // accumulator at 1.5 * 2^23 makes each integer step one FP32 ULP.
    constexpr int Offset = 0x4b400000;
    // Signed K16 multipliers can exceed the bias trick's exact range.
    // Combine both INT32 products before converting to FP32.
    auto splitDot = [&](int nb, const unsigned al[8], const unsigned ah[8], const unsigned bl[4],
                        const unsigned bh[4], const float s[8], const float t[4][2], bool doPut, unsigned noff,
                        int nst) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (doPut && j == 2)
                put(noff, nst);
#pragma unroll
            for (int b = 0; b < 8; b += 4) {
                int lo[4][2], hi[4][2];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    immaInit(lo[r], al[b + r], bl[j], 0);
                    immaInit(hi[r], ah[b + r], bh[j], 0);
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
#pragma unroll
                    for (int a = 0; a < 2; ++a) {
                        unsigned bits = __float_as_uint(t[j][a]);
                        int p = int(int8_t(bits >> 16));
                        int h = int(int8_t(bits >> 24));
                        int sum = p * lo[r][a] + h * hi[r][a];
                        float d = __half2float(__ushort_as_half(bits));
                        acc[b + r][nb * 4 + j][a] += float(sum) * s[b + r] * d;
                    }
                }
            }
        }
    };

    auto doHalfStd = [&](int nb, const unsigned al[8], const unsigned ah[8], const unsigned bl[4],
                         const unsigned bh[4], const float s[8], const float t[4][2], bool doPut, int putRow,
                         unsigned noff, int nst) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (doPut && i == putRow)
                put(noff, nst);
            int v[4][2];
            float sc0[4], sc1[4];
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const bool bias = mmq8UseBias<I2F_Pairs>(i, z);
                immaInit(v[z], al[i], bl[z], bias ? Offset : 0);
                sc0[z] = s[i] * t[z][0];
                sc1[z] = s[i] * t[z][1];
            }
#pragma unroll
            for (int z = 0; z < 4; ++z)
                imma(v[z], ah[i], bh[z]);
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const bool bias = mmq8UseBias<I2F_Pairs>(i, z);
                acc[i][nb * 4 + z][0] +=
                    (bias ? __int_as_float(v[z][0]) - __int_as_float(Offset) : float(v[z][0])) * sc0[z];
                acc[i][nb * 4 + z][1] +=
                    (bias ? __int_as_float(v[z][1]) - __int_as_float(Offset) : float(v[z][1])) * sc1[z];
            }
        }
    };

    // Interleave the two conversion paths with IMMA, keeping four
    // partial rows live per column on SM75.
    auto doCol = [&](int nb, const unsigned al[8], const unsigned ah[8], const unsigned bl[4],
                     const unsigned bh[4], const float s[8], const float t[4][2], bool doPut, unsigned noff,
                     int nst) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (doPut && j == 2)
                put(noff, nst);
#pragma unroll
            for (int b = 0; b < 8; b += 4) {
                int v[4][2];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const bool bias = mmq8UseBias<5>(Product ? j : b + r, Product ? b + r : j);
                    immaInit(v[r], al[b + r], bl[j], bias ? Offset : 0);
                }
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                        : "+r"(v[r][0]), "+r"(v[r][1])
                        : "r"(ah[b + r]), "r"(bh[j]));
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const bool bias = mmq8UseBias<5>(Product ? j : b + r, Product ? b + r : j);
#pragma unroll
                    for (int a = 0; a < 2; ++a) {
                        const float d = t[j][a];
                        float dot = bias ? __fmaf_rn(__int_as_float(v[r][a]), d, -__int_as_float(Offset) * d)
                                         : float(v[r][a]) * d;
                        acc[b + r][nb * 4 + j][a] += dot * s[b + r];
                    }
                }
            }
        }
    };

    auto doHalfPipe = [&](int nb, const unsigned al[8], const unsigned ah[8], const unsigned bl[4],
                          const unsigned bh[4], const float s[8], const float t[4][2], bool doPut, int putRow,
                          unsigned noff, int nst) {
        int vp[4][2];
        float scp0[4], scp1[4];
#pragma unroll
        for (int z = 0; z < 4; ++z) {
            const bool bias = mmq8UseBias<I2F_Pairs>(0, z);
            immaInit(vp[z], al[0], bl[z], bias ? Offset : 0);
            scp0[z] = s[0] * t[z][0];
            scp1[z] = s[0] * t[z][1];
        }
#pragma unroll
        for (int z = 0; z < 4; ++z)
            imma(vp[z], ah[0], bh[z]);
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (doPut && i == putRow)
                put(noff, nst);
            int vc[4][2];
            float scc0[4], scc1[4];
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const bool bias = mmq8UseBias<I2F_Pairs>(i, z);
                immaInit(vc[z], al[i], bl[z], bias ? Offset : 0);
                scc0[z] = s[i] * t[z][0];
                scc1[z] = s[i] * t[z][1];
            }
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const bool biasP = mmq8UseBias<I2F_Pairs>(i - 1, z);
                acc[i - 1][nb * 4 + z][0] +=
                    (biasP ? __int_as_float(vp[z][0]) - __int_as_float(Offset) : float(vp[z][0])) * scp0[z];
                acc[i - 1][nb * 4 + z][1] +=
                    (biasP ? __int_as_float(vp[z][1]) - __int_as_float(Offset) : float(vp[z][1])) * scp1[z];
                imma(vc[z], ah[i], bh[z]);
                vp[z][0] = vc[z][0];
                vp[z][1] = vc[z][1];
                scp0[z] = scc0[z];
                scp1[z] = scc1[z];
            }
        }
#pragma unroll
        for (int z = 0; z < 4; ++z) {
            const bool biasP = mmq8UseBias<I2F_Pairs>(7, z);
            acc[7][nb * 4 + z][0] +=
                (biasP ? __int_as_float(vp[z][0]) - __int_as_float(Offset) : float(vp[z][0])) * scp0[z];
            acc[7][nb * 4 + z][1] +=
                (biasP ? __int_as_float(vp[z][1]) - __int_as_float(Offset) : float(vp[z][1])) * scp1[z];
        }
    };

    fetch();
    put(0u, 0);
    __syncthreads();
    if constexpr (MidBar)
        fetch(); // pre-fetch j = 1

#pragma unroll 1
    for (int j = 0; j < Groups; ++j) {
        const int st = j & 1;
        const unsigned off = unsigned(st) * 8192u;
        const unsigned noff = off ^ 8192u;
        const float *sc = scales + st * GgScaleCount;
        const bool hasNext = (j + 1 < Groups);
        const bool hasNext2 = (j + 2 < Groups);

        if constexpr (!MidBar) {
            if (hasNext)
                fetch();
        }

        const unsigned la = la0 + off, laH = la0H + off;
        const unsigned lb = lb0 + off, lbH = lb0H + off;

        unsigned al[8], ah[8];
        fp8LdM4(al, la);
        fp8LdM4(ah, laH);
        fp8LdM4(al + 4, la + 1024u);
        fp8LdM4(ah + 4, laH + 1024u);
        alignas(16) float s[8];
        *reinterpret_cast<float4 *>(s) = *reinterpret_cast<const float4 *>(sc + sOffA0);
        *reinterpret_cast<float4 *>(s + 4) = *reinterpret_cast<const float4 *>(sc + sOffA0 + 32);

        if constexpr (Split) {
#pragma unroll
            for (int i = 0; i < 8; i++)
                s[i] *= factor;
        }
        if constexpr (MidBar) {
            {
                unsigned bl[4], bh[4];
                fp8LdM4(bl, lb);
                fp8LdM4(bh, lbH);
                alignas(16) float t[4][2];
                const float *tb = sc + sOffB0;
                *reinterpret_cast<float4 *>(&t[0][0]) = *reinterpret_cast<const float4 *>(tb);
                *reinterpret_cast<float4 *>(&t[2][0]) = *reinterpret_cast<const float4 *>(tb + 4);
                doHalfPipe(0, al, ah, bl, bh, s, t, hasNext, 6, noff, st ^ 1);
            }
            {
                unsigned bl[4], bh[4];
                fp8LdM4(bl, lb + 2048u);
                fp8LdM4(bh, lbH + 2048u);
                alignas(16) float t[4][2];
                const float *tb = sc + sOffB0 + 64;
                *reinterpret_cast<float4 *>(&t[0][0]) = *reinterpret_cast<const float4 *>(tb);
                *reinterpret_cast<float4 *>(&t[2][0]) = *reinterpret_cast<const float4 *>(tb + 4);
                if (hasNext)
                    __syncthreads();
                if (hasNext2)
                    fetch();
                doHalfPipe(1, al, ah, bl, bh, s, t, false, 0, 0u, 0);
            }
        } else {
#pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                unsigned bl[4], bh[4];
                fp8LdM4(bl, lb + unsigned(nb) * 2048u);
                fp8LdM4(bh, lbH + unsigned(nb) * 2048u);
                alignas(16) float t[4][2];
                const float *tb = sc + sOffB0 + nb * 64;
                *reinterpret_cast<float4 *>(&t[0][0]) = *reinterpret_cast<const float4 *>(tb);
                *reinterpret_cast<float4 *>(&t[2][0]) = *reinterpret_cast<const float4 *>(tb + 4);
                if constexpr (Split) {
                    splitDot(nb, al, ah, bl, bh, s, t, nb == 1 && hasNext, noff, st ^ 1);
                } else if constexpr (!std::is_same_v<Tile, Q8Tile>)
                    doCol(nb, al, ah, bl, bh, s, t, nb == 1 && hasNext, noff, st ^ 1);
                else if constexpr (PipeMode == 1)
                    doHalfPipe(nb, al, ah, bl, bh, s, t, nb == 1 && hasNext, 4, noff, st ^ 1);
                else
                    doHalfStd(nb, al, ah, bl, bh, s, t, nb == 1 && hasNext, 4, noff, st ^ 1);
            }
            if (hasNext)
                __syncthreads();
        }
    }

    if constexpr (!Product && std::is_same_v<Tile, GGIntTile>) {
        // Offsets are the low-rank product of the block minima and
        // the dequantized sums within the corresponding input groups.
        if (offsets) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = bm * Rows + wm * 64 + (lane >> 2) + i * 8;
                int c = bn * Cols + wn * 32 + 2 * (lane & 3);
                const float *row = offsets + min(m - 1, r) * n + c;
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    float2 p = *reinterpret_cast<const float2 *>(row + (l & 3) * 8 + (l / 4) * 64);
                    acc[i][l][0] += p.x;
                    acc[i][l][1] += p.y;
                }
            }
        }
    }
    // Single-pass epilogue with packed 32-bit SMEM stores (STS.32)
    __syncthreads();
    auto *tile = reinterpret_cast<B *>(sm);
    auto swiz = [](int r, int c) { return ((r & 3) * 8) ^ c; };
    const int wc0 = wn * 32 + 2 * (lane & 3), wrBase = wm * 64 + (lane >> 2);
    if constexpr (Product) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = wrBase + 8 * i;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                int c = wc0 + 8 * l;
                B x0 = B(acc[i][l][0]), y0 = B(acc[i][l + 4][0]);
                B x1 = B(acc[i][l][1]), y1 = B(acc[i][l + 4][1]);
                float fx0 = float(x0), fx1 = float(x1);
                if constexpr (std::is_same_v<Tile, Q8Tile>) {
                    float v0 = float(B(fx0 / (1.f + __expf(-fx0)) * float(y0)));
                    float v1 = float(B(fx1 / (1.f + __expf(-fx1)) * float(y1)));
                    *reinterpret_cast<__half2 *>(reinterpret_cast<__half *>(tile) + r * Width + swiz(r, c)) =
                        __float22half2_rn(make_float2(v0, v1));
                } else {
                    *reinterpret_cast<__nv_bfloat162 *>(tile + r * Width + swiz(r, c)) = __floats2bfloat162_rn(
                        fx0 / (1.f + expf(-fx0)) * float(y0), fx1 / (1.f + expf(-fx1)) * float(y1));
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int idx = k * 128 + tid, r = idx >> 3, c = (idx & 7) * 8, gr = bm * Rows + r;
            uint4 v = *reinterpret_cast<uint4 *>(tile + r * Width + swiz(r, c));
            int tileIndex = (bm * (Rows / 16) + r / 16) * (stride / 32) + bn * (Width / 32) + c / 32;
            // All four lanes in an activation group share the row predicate.
            if ((gr & ~15) >= m)
                continue;
            if constexpr (!std::is_same_v<Tile, Q8Tile>)
                storeGroup<Dual, B, GGIntTile>(
                    v, reinterpret_cast<GGIntTile *>(local) + tileIndex,
                    Dual ? reinterpret_cast<GGIntTile *>(remote) + tileIndex : nullptr, r & 15);
            else
                storeGroup<true>(v, reinterpret_cast<Q8Tile *>(local) + tileIndex,
                                 reinterpret_cast<Q8Tile *>(remote) + tileIndex, r & 15);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = wrBase + 8 * i;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                int c = wc0 + 8 * l;
                *reinterpret_cast<__nv_bfloat162 *>(tile + r * Cols + swiz(r, c)) =
                    __floats2bfloat162_rn(acc[i][l][0], acc[i][l][1]);
                *reinterpret_cast<__nv_bfloat162 *>(tile + r * Cols + swiz(r, c + Cols / 2)) =
                    __floats2bfloat162_rn(acc[i][l + 4][0], acc[i][l + 4][1]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            int idx = k * 128 + tid, r = idx >> 4, c = (idx & 15) * 8, gr = bm * Rows + r;
            if (gr < m) {
                uint4 v = *reinterpret_cast<uint4 *>(tile + r * Cols + swiz(r, c));
                int pos = gr * stride + bn * Width + c;
                *reinterpret_cast<uint4 *>(local + pos) = v;
                if constexpr (Dual)
                    *reinterpret_cast<uint4 *>(remote + pos) = v;
            }
        }
    }
}

template <bool Product> constexpr int Q8SharedBytes = Product ? GgProductShared : 32768;

template <int K, bool Product, bool Dual> void initQ8Projection() {
    auto fn = mmq8_128t<K, Product, Dual, Q8Tile>;
    GPU(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, Q8SharedBytes<Product>));
    GPU(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
}
void initQ8Turing() {
    initQ8Projection<H, true, true>();
    initQ8Projection<F, false, true>();
    initQ8Projection<H, false, false>();
    initQ8Projection<Q, false, true>();
    initQ8Projection<H * DraftLayers, false, true>();
}

enum class Q8Input { PackedFront, PackedBack, QuantBf16Front, QuantBf16Back };

template <int K, bool Product, bool Dual, Q8Input Mode>
void q8Project(Device &d, const void *src, const uint8_t *w, void *out, void *mirror, int m, int n,
               int stride, int start) {
    // The front of mid holds the attention output (FP16/Q8), SwiGLU output, or
    // draft prefill input. Stage the other projections' input after this range.
    static_assert(!Product || Dual);
    // The worst-case partial tile at the dispatch threshold needs up to
    // 15 extra rows. mid contains m * F BF16 values on each rank.
    constexpr int cols = Mode == Q8Input::QuantBf16Front ? K : F + H;
    static_assert(size_t(Q8MmaMinRows + 15) * cols * 34 / 32 <= size_t(Q8MmaMinRows) * F * sizeof(B));
    auto *a = reinterpret_cast<Q8Tile *>(d.t.mid);
    if constexpr (Mode == Q8Input::PackedBack || Mode == Q8Input::QuantBf16Back)
        a += ((m + 15) / 16) * (F / 32);
    if constexpr (Mode == Q8Input::QuantBf16Front || Mode == Q8Input::QuantBf16Back) {
        quantGroups<K><<<dim3((m + 15) / 16, K / 128), 256, 0, d.stream>>>(
            static_cast<const B *>(src), a, m);
    }
    // Product output has a full TP stride in groups, including the first
    // 16 rows of the peer shard. Other stores are indexed in BF16 units.
    if constexpr (Product)
        start = (start / 32) * sizeof(Q8Tile) / sizeof(B);
    int grid = ((m + 127) / 128) * (n / 128);
    auto *dstL = static_cast<B *>(out) + start;
    auto *dstR = Dual ? static_cast<B *>(mirror) + start : nullptr;
    if (grid > 68) {
        mmq8_128t<K, Product, Dual><<<grid, 128, Q8SharedBytes<Product>, d.stream>>>(
            a, reinterpret_cast<const Q8Tile *>(w), dstL, dstR, m, n, stride);
        return;
    }
    // Reuse the same memory for coalescing the epilogue.
    constexpr size_t shared = 2 * 128 * 4 * (32 + sizeof(float));
    static_assert(shared >= 128 * 128 * sizeof(B));
    mmq8<K, Product, Dual, 4>
        <<<grid, 512, shared, d.stream>>>(a, reinterpret_cast<const Q8Tile *>(w), dstL, dstR, m, n, stride);
}
} // namespace
