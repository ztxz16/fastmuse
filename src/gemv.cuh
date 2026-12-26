__device__ __forceinline__ float2 GemvDecodeFp8Pair(uint32_t bytes) {
    uint32_t bits = ((bytes & 0x007f007fu) << 7) | ((bytes & 0x00800080u) << 8);
    __half2 pair = __halves2half2(__ushort_as_half(bits), __ushort_as_half(bits >> 16));
    return __half22float2(__hmul2(pair, __float2half2_rn(256.f)));
}
// 128-bit .cs prefetched BF16xFP8 GEMV for B=1, 2, 3, 4, 8 on 128-column scale blocks.
template <int B, int ROWS>
__global__ __launch_bounds__(128, 4) void GemvBF16FP8Cs128Kernel(const __nv_bfloat16 *__restrict__ x,
                                                                 const uint8_t *__restrict__ w,
                                                                 const float *__restrict__ scales,
                                                                 __nv_bfloat16 *__restrict__ out, int K,
                                                                 int N) {
    const int baseRow = blockIdx.x * ROWS;
    if (baseRow >= N)
        return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sg = lane >> 3;
    const int sl = lane & 7;
    const int numKBlocks = K >> 7;
    constexpr int PASSES = ROWS / 4;

    float sum[PASSES][B] = {};
    uint4 wCur[PASSES];
    float scCur[PASSES];
    {
        const int kOff0 = warp * 128 + sl * 16;
#pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            int r = baseRow + p * 4 + sg;
            wCur[p] = loadStreaming(w + size_t(r) * K + kOff0);
            scCur[p] = __ldg(scales + size_t(r >> 7) * numKBlocks + warp);
        }
    }
#pragma unroll 1
    for (int kb = warp; kb < numKBlocks; kb += 4) {
        const int nextKb = kb + 4;
        uint4 wNext[PASSES];
        float scNext[PASSES];
        if (nextKb < numKBlocks) {
            const int kOffN = nextKb * 128 + sl * 16;
#pragma unroll
            for (int p = 0; p < PASSES; ++p) {
                int r = baseRow + p * 4 + sg;
                wNext[p] = loadStreaming(w + size_t(r) * K + kOffN);
                scNext[p] = __ldg(scales + size_t(r >> 7) * numKBlocks + nextKb);
            }
        }
        const int kOff = kb * 128 + sl * 16;
        float2 a[B][8];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const uint4 x0 = *reinterpret_cast<const uint4 *>(x + size_t(b) * K + kOff);
            const uint4 x1 = *reinterpret_cast<const uint4 *>(x + size_t(b) * K + kOff + 8);
            a[b][0] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x0.x));
            a[b][1] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x0.y));
            a[b][2] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x0.z));
            a[b][3] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x0.w));
            a[b][4] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x1.x));
            a[b][5] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x1.y));
            a[b][6] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x1.z));
            a[b][7] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x1.w));
        }
#pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            float2 g0 = GemvDecodeFp8Pair(__byte_perm(wCur[p].x, 0, 0x4140));
            float2 g1 = GemvDecodeFp8Pair(__byte_perm(wCur[p].x, 0, 0x4342));
            float2 g2 = GemvDecodeFp8Pair(__byte_perm(wCur[p].y, 0, 0x4140));
            float2 g3 = GemvDecodeFp8Pair(__byte_perm(wCur[p].y, 0, 0x4342));
            float2 g4 = GemvDecodeFp8Pair(__byte_perm(wCur[p].z, 0, 0x4140));
            float2 g5 = GemvDecodeFp8Pair(__byte_perm(wCur[p].z, 0, 0x4342));
            float2 g6 = GemvDecodeFp8Pair(__byte_perm(wCur[p].w, 0, 0x4140));
            float2 g7 = GemvDecodeFp8Pair(__byte_perm(wCur[p].w, 0, 0x4342));
#pragma unroll
            for (int b = 0; b < B; ++b) {
                float d = a[b][0].x * g0.x + a[b][0].y * g0.y + a[b][1].x * g1.x + a[b][1].y * g1.y +
                          a[b][2].x * g2.x + a[b][2].y * g2.y + a[b][3].x * g3.x + a[b][3].y * g3.y +
                          a[b][4].x * g4.x + a[b][4].y * g4.y + a[b][5].x * g5.x + a[b][5].y * g5.y +
                          a[b][6].x * g6.x + a[b][6].y * g6.y + a[b][7].x * g7.x + a[b][7].y * g7.y;
                sum[p][b] = fmaf(d, scCur[p], sum[p][b]);
            }
            wCur[p] = wNext[p];
            scCur[p] = scNext[p];
        }
    }
    __shared__ float sm[4][ROWS][B];
#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            float v = sum[p][b];
            v += __shfl_down_sync(0xffffffffu, v, 4);
            v += __shfl_down_sync(0xffffffffu, v, 2);
            v += __shfl_down_sync(0xffffffffu, v, 1);
            if (sl == 0)
                sm[warp][p * 4 + sg][b] = v;
        }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < ROWS * B; idx += 128) {
        int r = idx / B, b = idx % B;
        float v = sm[0][r][b] + sm[1][r][b] + sm[2][r][b] + sm[3][r][b];
        out[size_t(b) * N + baseRow + r] = __float2bfloat16_rn(v);
    }
}

// Preserve BF16 activations for short FP8 projections. E4M3 values,
// including subnormals, are exact in BF16.
__device__ __forceinline__ unsigned fp8Pair(unsigned x) {
#if __CUDA_ARCH__ < 890
    // Move each E4M3 field into the corresponding BF16 field. A single
    // non-FTZ multiply restores the bias (127 - 7), even for subnormals.
    unsigned u = __byte_perm(x, 0, 0x4140);
    unsigned v = ((u & 0x007f007f) << 4) | ((u & 0x00800080) << 8), out;
    asm("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(out) : "r"(v), "r"(0x7b807b80u), "r"(0u));
    return out;
#else
    __half2 v = __nv_cvt_fp8x2_to_halfraw2(static_cast<unsigned short>(x), __NV_E4M3);
    auto f = __half22float2(v);
    auto p = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<unsigned *>(&p);
#endif
}

// Expand two adjacent E4M3 values to half at 1/256 of their value, including
// subnormals. Restore the combined exponent bias once per 128-wide dot product.
constexpr float ScaleCorrection = FASTMUSE_SM < 89 ? 256.f * 256.f : 1.f;
#if __CUDA_ARCH__ < 890
template <int Offset> __device__ __forceinline__ unsigned expandPair(unsigned word) {
    unsigned u = __byte_perm(word, 0, Offset ? 0x4342 : 0x4140);
    return ((u & 0x007f007fu) << 7) | ((u & 0x00800080u) << 8);
}
__device__ __forceinline__ void mmaHalf(float4 &d, unsigned a, unsigned b, unsigned x) {
    unsigned lo = expandPair<0>(a), hi = expandPair<1>(a);
    unsigned lo8 = expandPair<0>(b), hi8 = expandPair<1>(b);
    unsigned xl = expandPair<0>(x), xh = expandPair<1>(x);
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
                 : "r"(lo), "r"(lo8), "r"(hi), "r"(hi8), "r"(xl), "r"(xh));
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                 : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
                 : "r"(lo), "r"(lo8), "r"(xl));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                 : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
                 : "r"(hi), "r"(hi8), "r"(xh));
#endif
}
#endif
__device__ __forceinline__ void mma32(float4 &d, unsigned a, unsigned b, unsigned c, unsigned e, unsigned x,
                                      unsigned y) {
#if __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
                 : "r"(a), "r"(b), "r"(c), "r"(e), "r"(x), "r"(y));
#else
    mmaHalf(d, a, b, x);
    mmaHalf(d, c, e, y);
#endif
}

// FP8 tensor core decode for a single tile of 8 to 16 rows.
template <int BT, int WARPS, bool BF16 = false>
__global__ __launch_bounds__(WARPS * 32, 4) void Fp8DecodeNoSmemPrefetchKernel(
    const uint8_t *__restrict__ x, const uint8_t *__restrict__ w, const float *__restrict__ sx,
    const float *__restrict__ sw, __nv_bfloat16 *__restrict__ out, int B, int K, int N) {
    const int col = blockIdx.x * 16;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = lane >> 2;
    const int quad = lane & 3;
    const int groups = K >> 7;
    const uint8_t *w0 = w + size_t(col + row) * K;
    const uint8_t *w1 = w + size_t(col + row + 8) * K;
    const float *swRow = sw + size_t(col >> 7) * groups;

    int tok[BT];
#pragma unroll
    for (int bt = 0; bt < BT; ++bt)
        tok[bt] = min(bt * 8 + row, B - 1);

    float4 sum[BT];
#pragma unroll
    for (int bt = 0; bt < BT; ++bt)
        sum[bt] = {0.f, 0.f, 0.f, 0.f};

    uint4 lw0a, lw1a, lw0b, lw1b;
    if (warp < groups) {
        int k0 = warp * 128 + quad * 16;
        lw0a = loadStreaming(w0 + k0);
        lw1a = loadStreaming(w1 + k0);
        lw0b = loadStreaming(w0 + k0 + 64);
        lw1b = loadStreaming(w1 + k0 + 64);
    }

#pragma unroll 1
    for (int g = warp; g < groups; g += WARPS) {
        const float wScale = __ldg(swRow + g) * (BF16 ? 1.f : ScaleCorrection);
        const int nextG = g + WARPS;
        uint4 nw0a, nw1a, nw0b, nw1b;
        if (nextG < groups) {
            int kN = nextG * 128 + quad * 16;
            nw0a = loadStreaming(w0 + kN);
            nw1a = loadStreaming(w1 + kN);
            nw0b = loadStreaming(w0 + kN + 64);
            nw1b = loadStreaming(w1 + kN + 64);
        }
        int k0 = g * 128 + quad * 16;
#pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            float4 d = {0.f, 0.f, 0.f, 0.f};
            float s0 = wScale, s1 = wScale;
            if constexpr (BF16) {
                auto *p = reinterpret_cast<const __nv_bfloat16 *>(x) + size_t(tok[bt]) * K + k0;
                auto dot = [&](unsigned u, unsigned v, unsigned x0, unsigned x1) {
                    mmaBF16(d, fp8Pair(u), fp8Pair(v), fp8Pair(u >> 16), fp8Pair(v >> 16), x0, x1);
                };
                auto four = [&](uint4 a, uint4 b, const __nv_bfloat16 *v) {
                    auto lo = *reinterpret_cast<const uint4 *>(v);
                    auto hi = *reinterpret_cast<const uint4 *>(v + 8);
                    dot(a.x, b.x, lo.x, lo.y);
                    dot(a.y, b.y, lo.z, lo.w);
                    dot(a.z, b.z, hi.x, hi.y);
                    dot(a.w, b.w, hi.z, hi.w);
                };
                four(lw0a, lw1a, p);
                four(lw0b, lw1b, p + 64);
            } else {
                uint4 lxa = *reinterpret_cast<const uint4 *>(x + size_t(tok[bt]) * K + k0);
                uint4 lxb = *reinterpret_cast<const uint4 *>(x + size_t(tok[bt]) * K + k0 + 64);
                mma32(d, lw0a.x, lw1a.x, lw0a.y, lw1a.y, lxa.x, lxa.y);
                mma32(d, lw0a.z, lw1a.z, lw0a.w, lw1a.w, lxa.z, lxa.w);
                mma32(d, lw0b.x, lw1b.x, lw0b.y, lw1b.y, lxb.x, lxb.y);
                mma32(d, lw0b.z, lw1b.z, lw0b.w, lw1b.w, lxb.z, lxb.w);
                int t0 = min(bt * 8 + quad * 2, B - 1);
                int t1 = min(bt * 8 + quad * 2 + 1, B - 1);
                s0 = __ldg(sx + size_t(g) * B + t0) * wScale;
                s1 = __ldg(sx + size_t(g) * B + t1) * wScale;
            }
            sum[bt].x = fmaf(d.x, s0, sum[bt].x);
            sum[bt].y = fmaf(d.y, s1, sum[bt].y);
            sum[bt].z = fmaf(d.z, s0, sum[bt].z);
            sum[bt].w = fmaf(d.w, s1, sum[bt].w);
        }
        lw0a = nw0a;
        lw1a = nw1a;
        lw0b = nw0b;
        lw1b = nw1b;
    }
    finishMma<WARPS>(sum, B, [&](int r, int c, float v) { out[r * N + c] = __float2bfloat16_rn(v); });
}
