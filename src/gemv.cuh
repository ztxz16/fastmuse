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

#if FASTMUSE_SM == 120
// Preserve BF16 activations on the ragged tail between GEMV and the
// block-scaled FP8 path. E4M3 values, including subnormals, are exact in
// both FP16 and BF16. Apply one FP32 scale per 128 terms.
__device__ __forceinline__ unsigned fp8Pair(unsigned x) {
    __half2 v = __nv_cvt_fp8x2_to_halfraw2(static_cast<unsigned short>(x), __NV_E4M3);
    auto f = __half22float2(v);
    auto p = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<unsigned *>(&p);
}
template <int Warps>
__global__ void fp8Short(const B *__restrict__ x, const uint8_t *__restrict__ w,
                         const float *__restrict__ scale, B *y, int m, int n, int k) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4;
    int col = blockIdx.x * 16 + g, row = 2 * (lane % 4);
    float4 acc{};
    for (int b = warp; b < k / 128; b += Warps) {
        float s = scale[col / 128 * (k / 128) + b];
        float4 d{};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int off = b * 128 + j * 64 + (lane % 4) * 16;
            uint4 a = loadStreaming(w + size_t(col) * k + off);
            uint4 z = loadStreaming(w + size_t(col + 8) * k + off);
            auto *v = reinterpret_cast<const uint4 *>(x + min(g, m - 1) * k + off);
            uint4 lo = v[0], hi = v[1];
            auto dot = [&](unsigned u, unsigned p, unsigned x0, unsigned x1) {
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
                    : "r"(fp8Pair(u)), "r"(fp8Pair(p)), "r"(fp8Pair(u >> 16)), "r"(fp8Pair(p >> 16)), "r"(x0),
                      "r"(x1));
            };
            dot(a.x, z.x, lo.x, lo.y);
            dot(a.y, z.y, lo.z, lo.w);
            dot(a.z, z.z, hi.x, hi.y);
            dot(a.w, z.w, hi.z, hi.w);
        }
        acc.x += d.x * s;
        acc.y += d.y * s;
        acc.z += d.z * s;
        acc.w += d.w * s;
    }
    __shared__ float4 partial[Warps][32];
    partial[warp][lane] = acc;
    __syncthreads();
    if (warp)
        return;
#pragma unroll
    for (int i = 1; i < Warps; i++) {
        float4 a = partial[i][lane];
        acc.x += a.x;
        acc.y += a.y;
        acc.z += a.z;
        acc.w += a.w;
    }
    if (row < m) {
        y[row * n + col] = B(acc.x);
        y[row * n + col + 8] = B(acc.z);
    }
    if (row + 1 < m) {
        y[(row + 1) * n + col] = B(acc.y);
        y[(row + 1) * n + col + 8] = B(acc.w);
    }
}
#endif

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
template <int BT, int WARPS>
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
        const float wScale = __ldg(swRow + g) * ScaleCorrection;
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
            uint4 lxa = *reinterpret_cast<const uint4 *>(x + size_t(tok[bt]) * K + k0);
            uint4 lxb = *reinterpret_cast<const uint4 *>(x + size_t(tok[bt]) * K + k0 + 64);
            mma32(d, lw0a.x, lw1a.x, lw0a.y, lw1a.y, lxa.x, lxa.y);
            mma32(d, lw0a.z, lw1a.z, lw0a.w, lw1a.w, lxa.z, lxa.w);
            mma32(d, lw0b.x, lw1b.x, lw0b.y, lw1b.y, lxb.x, lxb.y);
            mma32(d, lw0b.z, lw1b.z, lw0b.w, lw1b.w, lxb.z, lxb.w);
            int t0 = min(bt * 8 + quad * 2, B - 1);
            int t1 = min(bt * 8 + quad * 2 + 1, B - 1);
            float s0 = __ldg(sx + size_t(g) * B + t0) * wScale;
            float s1 = __ldg(sx + size_t(g) * B + t1) * wScale;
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
    __shared__ float4 sm[BT][WARPS][32];
#pragma unroll
    for (int bt = 0; bt < BT; ++bt)
        sm[bt][warp][lane] = sum[bt];
    __syncthreads();
    if (warp < BT) {
        int bt = warp;
        float4 v = sm[bt][0][lane];
#pragma unroll
        for (int wIdx = 1; wIdx < WARPS; ++wIdx) {
            float4 tmp = sm[bt][wIdx][lane];
            v.x += tmp.x;
            v.y += tmp.y;
            v.z += tmp.z;
            v.w += tmp.w;
        }
        int t0 = bt * 8 + quad * 2;
        if (t0 < B) {
            out[size_t(t0) * N + col + row] = __float2bfloat16_rn(v.x);
            out[size_t(t0) * N + col + row + 8] = __float2bfloat16_rn(v.z);
        }
        if (t0 + 1 < B) {
            out[size_t(t0 + 1) * N + col + row] = __float2bfloat16_rn(v.y);
            out[size_t(t0 + 1) * N + col + row + 8] = __float2bfloat16_rn(v.w);
        }
    }
}
