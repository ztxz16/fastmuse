// Match the paired BF16 loads and 1024-lane reduction of RMSNormKernelInner1.
// Keep both BF16 roundings before the next RMSNorm, including across layers.
namespace {
using MusePair = __nv_bfloat162;

__device__ __forceinline__ float MuseRmsScale(float sum, float eps, float *warpSums) {
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int d = 16; d; d >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, d);
    if (lane == 0)
        warpSums[threadIdx.x / 32] = sum;
    __syncthreads();
    sum = warpSums[lane];
#pragma unroll
    for (int d = 16; d; d >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, d);
    return rsqrtf(__fdiv_rn(__shfl_sync(0xffffffff, sum, 0), 6656.f) + eps);
}

#if FASTMUSE_SM == 70
template <bool Half = false, bool Broadcast = false, bool Capture = false, class Peer = MusePair *>
__global__ __launch_bounds__(1024) void MusePostNormResidualKernel(
    const MusePair *projected, MusePair *hidden, const float2 *postWeight, const float2 *nextWeight,
    MusePair *normalized, float postEps, float nextEps, Peer peer = nullptr, MusePair *capture = nullptr,
    int captureStride = 0, MusePair *peerCapture = nullptr) {
    constexpr int pairs = 6656 / 2;
    int offset = blockIdx.x * pairs;
    __shared__ float partial[2][32];
    MusePair values[4], hid[4];
    float2 pw[4], nw[4];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = threadIdx.x + j * 1024;
        if (i < pairs) {
            values[j] = __ldg(projected + offset + i);
            hid[j] = hidden[offset + i];
            pw[j] = __ldg(postWeight + i);
            float2 v = __bfloat1622float2(values[j]);
            sum += v.x * v.x + v.y * v.y;
        }
    }
    float scale = MuseRmsScale(sum, postEps, partial[0]);
    sum = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = threadIdx.x + j * 1024;
        if (i < pairs) {
            float2 v = __bfloat1622float2(values[j]);
            MusePair post = __floats2bfloat162_rn(v.x * scale * pw[j].x, v.y * scale * pw[j].y);
            float2 a = __bfloat1622float2(hid[j]), b = __bfloat1622float2(post);
            values[j] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
            hidden[offset + i] = values[j];
            if constexpr (Capture) {
                capture[blockIdx.x * captureStride + i] = values[j];
                if (peerCapture)
                    peerCapture[blockIdx.x * captureStride + i] = values[j];
            }
            float2 y = __bfloat1622float2(values[j]);
            sum += y.x * y.x + y.y * y.y;
            if (nextWeight)
                nw[j] = __ldg(nextWeight + i);
        }
    }
    if (!nextWeight)
        return;
    scale = MuseRmsScale(sum, nextEps, partial[1]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = threadIdx.x + j * 1024;
        if (i < pairs) {
            float2 v = __bfloat1622float2(values[j]);
            MusePair y = __floats2bfloat162_rn(v.x * scale * nw[j].x, v.y * scale * nw[j].y);
            if constexpr (Half)
                reinterpret_cast<__half2 *>(normalized)[offset + i] = __float22half2_rn(__bfloat1622float2(y));
            else
                normalized[offset + i] = y;
            if constexpr (Broadcast) {
                if constexpr (std::is_pointer_v<Peer>)
                    peer[offset + i] = y;
                else
                    peer.store(offset + i, y);
            }
        }
    }
}
#else
#ifdef FASTMUSE_SM75
// Four lanes quantize a shared 32-value group. Each lane stores eight bytes.
__device__ __forceinline__ uint2 quantizeNormGroup(uint4 v, uint16_t &scale) {
    auto *p = reinterpret_cast<const __half *>(&v);
    float a[8], maxv = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        a[i] = __half2float(p[i]);
        maxv = fmaxf(maxv, fabsf(a[i]));
    }
    maxv = fmaxf(maxv, __shfl_xor_sync(0xffffffff, maxv, 2));
    maxv = fmaxf(maxv, __shfl_xor_sync(0xffffffff, maxv, 1));
    float inv = maxv ? 127.f / maxv : 0.f;
    uint2 z;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        reinterpret_cast<signed char *>(&z)[i] = __float2int_rn(a[i] * inv);
    scale = __half_as_ushort(__float2half_rn(maxv * (1.f / 127.f)));
    return z;
}

// Quantize one normalized row staged in shared memory directly into Q8Tile
// format, matching quantGroups<H> bit-for-bit including tail-tile padding.
__device__ __forceinline__ void storeQ8RowFromSmem(const __half2 *sBuf, Q8Tile *q8Out, int row, int m) {
    const int tid = threadIdx.x;
    if (tid < (H / 32) * 4) {
        const int group = tid >> 2;
        const int lane = tid & 3;
        uint4 v = reinterpret_cast<const uint4 *>(sBuf)[group * 4 + lane];
        uint16_t s;
        uint2 z = quantizeNormGroup(v, s);
        Q8Tile *dst = q8Out + (row >> 4) * (H / 32) + group;
        int r = row & 15;
        reinterpret_cast<uint2 *>(dst->q[r])[lane] = z;
        if (lane == 0)
            dst->d[r] = s;
        if (row == m - 1 && r < 15) {
            for (int pad = r + 1; pad < 16; ++pad) {
                reinterpret_cast<uint2 *>(dst->q[pad])[lane] = z;
                if (lane == 0)
                    dst->d[pad] = s;
            }
        }
    }
}

// 16-row-per-CTA fused PostNorm+Residual+NextNorm+Q8Tile kernel (1024t, 4-row SMEM flush):
// 1) Loads postWeight & nextWeight ONCE per 16 rows (16x less weight traffic).
// 2) Buffers 4 rows of quantized bytes in sQ[208][4][4] (26 KiB) and flushes
//    128 contiguous bytes (8 x uint4) per Q8Tile — eliminating partial-line write thrashing.
// 3) Stages scales in sScale[208][16] and flushes dst->d[0..15] via coalesced uint4 writes.
// 4) Preserves exact 1024-lane MuseRmsScale reduction & BF16/FP16 rounding bit-for-bit.
template <bool Capture = false>
__global__ __launch_bounds__(1024, 1) void MusePostNormResidualQ8TileKernel(
    const MusePair *__restrict__ projected, MusePair *__restrict__ hidden, const float2 *__restrict__ postWeight,
    const float2 *__restrict__ nextWeight, Q8Tile *__restrict__ q8Out, float postEps, float nextEps, int m,
    MusePair *__restrict__ capture = nullptr, int captureStride = 0) {
    constexpr int pairs = H / 2;
    constexpr int groups = H / 32; // 208
    __shared__ float partial[2][32];
    __shared__ __align__(16) __half2 q8Buf[pairs];
    __shared__ __align__(16) uint2 sQ[groups][4][4];
    __shared__ __align__(16) uint16_t sScale[groups][16];

    float2 pw[4], nw[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = threadIdx.x + j * 1024;
        if (i < pairs) {
            pw[j] = __ldg(postWeight + i);
            nw[j] = __ldg(nextWeight + i);
        }
    }

    const int rowBase = blockIdx.x * 16;
    Q8Tile *tileBase = q8Out + size_t(blockIdx.x) * groups;
    const int validRows = min(16, m - rowBase);

    for (int r = 0; r < validRows; ++r) {
        const int row = rowBase + r;
        const size_t offset = size_t(row) * pairs;
        MusePair values[4], hid[4];
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int i = threadIdx.x + j * 1024;
            if (i < pairs) {
                values[j] = __ldg(projected + offset + i);
                hid[j] = hidden[offset + i];
                float2 v = __bfloat1622float2(values[j]);
                sum += v.x * v.x + v.y * v.y;
            }
        }
        float scale = MuseRmsScale(sum, postEps, partial[0]);
        sum = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int i = threadIdx.x + j * 1024;
            if (i < pairs) {
                float2 v = __bfloat1622float2(values[j]);
                MusePair post = __floats2bfloat162_rn(v.x * scale * pw[j].x, v.y * scale * pw[j].y);
                float2 a = __bfloat1622float2(hid[j]), b = __bfloat1622float2(post);
                values[j] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
                hidden[offset + i] = values[j];
                if constexpr (Capture)
                    capture[size_t(row) * captureStride + i] = values[j];
                float2 y = __bfloat1622float2(values[j]);
                sum += y.x * y.x + y.y * y.y;
            }
        }
        scale = MuseRmsScale(sum, nextEps, partial[1]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int i = threadIdx.x + j * 1024;
            if (i < pairs) {
                float2 v = __bfloat1622float2(values[j]);
                MusePair y = __floats2bfloat162_rn(v.x * scale * nw[j].x, v.y * scale * nw[j].y);
                q8Buf[i] = __float22half2_rn(__bfloat1622float2(y));
            }
        }
        __syncthreads();
        const int r4 = r & 3;
        if (threadIdx.x < groups * 4) {
            const int grp = threadIdx.x >> 2;
            const int lane = threadIdx.x & 3;
            uint4 v = reinterpret_cast<const uint4 *>(q8Buf)[grp * 4 + lane];
            uint16_t s;
            uint2 z = quantizeNormGroup(v, s);
            sQ[grp][r4][lane] = z;
            if (lane == 0)
                sScale[grp][r] = s;
            if (r + 1 == validRows && validRows < 16) {
                Q8Tile *dst = tileBase + grp;
                for (int pad = validRows; pad < 16; ++pad) {
                    reinterpret_cast<uint2 *>(dst->q[pad])[lane] = z;
                    if (lane == 0)
                        sScale[grp][pad] = s;
                }
            }
        }
        if (r4 == 3 || r + 1 == validRows) {
            __syncthreads();
            const int rStart = r & ~3;
            const int flushRows = r4 + 1;
            for (int i = threadIdx.x; i < groups * 8; i += 1024) {
                int grp = i >> 3, off = i & 7;
                int rr = off >> 1, h2 = off & 1;
                if (rr < flushRows)
                    reinterpret_cast<uint4 *>(tileBase[grp].q[rStart + rr])[h2] =
                        reinterpret_cast<const uint4 *>(sQ[grp][rr])[h2];
            }
            if (r + 1 < validRows)
                __syncthreads();
        } else {
            __syncthreads();
        }
    }
    __syncthreads();
    if (threadIdx.x < groups * 2) {
        const int grp = threadIdx.x >> 1;
        const int half = threadIdx.x & 1;
        reinterpret_cast<uint4 *>(tileBase[grp].d)[half] =
            reinterpret_cast<const uint4 *>(sScale[grp])[half];
    }
}
#endif

template <bool Half = false, bool Broadcast = false, bool Capture = false, bool PackHalf = false>
__global__ __launch_bounds__(1024) void MusePostNormResidualKernel(
    const MusePair *projected, MusePair *hidden, const float2 *postWeight, const float2 *nextWeight,
    MusePair *normalized, float postEps, float nextEps, MusePair *peer = nullptr, MusePair *capture = nullptr,
    int captureStride = 0, MusePair *peerCapture = nullptr, int m = 0) {
    constexpr int pairs = 6656 / 2;
    const int tid = threadIdx.x;
    const int offset = blockIdx.x * pairs;
    __shared__ float partial[2][32];
#ifdef FASTMUSE_SM75
    if constexpr (!PackHalf) {
        const bool has3 = tid < (pairs - 3072);
        float2 vf[4], hf[4], pw[4], nw[4];
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            int i = tid + j * 1024;
            vf[j] = bf162ToFloat2Fast(__ldg(projected + offset + i));
            hf[j] = bf162ToFloat2Fast(hidden[offset + i]);
            pw[j] = __ldg(postWeight + i);
            sum += vf[j].x * vf[j].x + vf[j].y * vf[j].y;
        }
        if (has3) {
            int i = tid + 3072;
            vf[3] = bf162ToFloat2Fast(__ldg(projected + offset + i));
            hf[3] = bf162ToFloat2Fast(hidden[offset + i]);
            pw[3] = __ldg(postWeight + i);
            sum += vf[3].x * vf[3].x + vf[3].y * vf[3].y;
        }
        float scale = MuseRmsScale(sum, postEps, partial[0]);
        sum = 0.f;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            int i = tid + j * 1024;
            MusePair post = floats2Bf162RnFast(vf[j].x * scale * pw[j].x, vf[j].y * scale * pw[j].y);
            float2 b = bf162ToFloat2Fast(post);
            MusePair res = floats2Bf162RnFast(hf[j].x + b.x, hf[j].y + b.y);
            hidden[offset + i] = res;
            if constexpr (Capture) {
                capture[blockIdx.x * captureStride + i] = res;
                if (peerCapture)
                    peerCapture[blockIdx.x * captureStride + i] = res;
            }
            vf[j] = bf162ToFloat2Fast(res);
            sum += vf[j].x * vf[j].x + vf[j].y * vf[j].y;
            if (nextWeight)
                nw[j] = __ldg(nextWeight + i);
        }
        if (has3) {
            int i = tid + 3072;
            MusePair post = floats2Bf162RnFast(vf[3].x * scale * pw[3].x, vf[3].y * scale * pw[3].y);
            float2 b = bf162ToFloat2Fast(post);
            MusePair res = floats2Bf162RnFast(hf[3].x + b.x, hf[3].y + b.y);
            hidden[offset + i] = res;
            if constexpr (Capture) {
                capture[blockIdx.x * captureStride + i] = res;
                if (peerCapture)
                    peerCapture[blockIdx.x * captureStride + i] = res;
            }
            vf[3] = bf162ToFloat2Fast(res);
            sum += vf[3].x * vf[3].x + vf[3].y * vf[3].y;
            if (nextWeight)
                nw[3] = __ldg(nextWeight + i);
        }
        if (!nextWeight)
            return;
        scale = MuseRmsScale(sum, nextEps, partial[1]);
        auto emit = [&](int i, float2 v, float2 w) {
            MusePair y = floats2Bf162RnFast(v.x * scale * w.x, v.y * scale * w.y);
            if constexpr (Half) {
                __half2 h2 = __float22half2_rn(bf162ToFloat2Fast(y));
                reinterpret_cast<__half2 *>(normalized)[offset + i] = h2;
                if constexpr (Broadcast)
                    reinterpret_cast<__half2 *>(peer)[offset + i] = h2;
            } else {
                normalized[offset + i] = y;
                if constexpr (Broadcast)
                    peer[offset + i] = y;
            }
        };
#pragma unroll
        for (int j = 0; j < 3; ++j)
            emit(tid + j * 1024, vf[j], nw[j]);
        if (has3)
            emit(tid + 3072, vf[3], nw[3]);
        return;
    }
#endif
    MusePair values[4], hid[4];
    float2 pw[4], nw[4];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = tid + j * 1024;
        if (i < pairs) {
            values[j] = __ldg(projected + offset + i);
            hid[j] = hidden[offset + i];
            pw[j] = __ldg(postWeight + i);
            float2 v = __bfloat1622float2(values[j]);
            sum += v.x * v.x + v.y * v.y;
        }
    }
    float scale = MuseRmsScale(sum, postEps, partial[0]);
    sum = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = tid + j * 1024;
        if (i < pairs) {
            float2 v = __bfloat1622float2(values[j]);
            MusePair post = __floats2bfloat162_rn(v.x * scale * pw[j].x, v.y * scale * pw[j].y);
            float2 a = __bfloat1622float2(hid[j]), b = __bfloat1622float2(post);
            values[j] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
            hidden[offset + i] = values[j];
            if constexpr (Capture) {
                capture[blockIdx.x * captureStride + i] = values[j];
                if (peerCapture)
                    peerCapture[blockIdx.x * captureStride + i] = values[j];
            }
            float2 y = __bfloat1622float2(values[j]);
            sum += y.x * y.x + y.y * y.y;
            if (nextWeight)
                nw[j] = __ldg(nextWeight + i);
        }
    }
    if (!nextWeight)
        return;
    scale = MuseRmsScale(sum, nextEps, partial[1]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = tid + j * 1024;
        if (i < pairs) {
            float2 v = __bfloat1622float2(values[j]);
            MusePair y = __floats2bfloat162_rn(v.x * scale * nw[j].x, v.y * scale * nw[j].y);
#ifdef FASTMUSE_SM75
            if constexpr (PackHalf) {
                __half2 h2 = __float22half2_rn(bf162ToFloat2Fast(y));
                size_t dstIdx = (size_t(i >> 4) * m + blockIdx.x) * 16 + (i & 15);
                reinterpret_cast<__half2 *>(normalized)[dstIdx] = h2;
                if constexpr (Broadcast)
                    reinterpret_cast<__half2 *>(peer)[dstIdx] = h2;
                continue;
            }
#endif
            if constexpr (Half) {
                __half2 h2 = __float22half2_rn(__bfloat1622float2(y));
                reinterpret_cast<__half2 *>(normalized)[offset + i] = h2;
                if constexpr (Broadcast)
                    reinterpret_cast<__half2 *>(peer)[offset + i] = h2;
            } else {
                normalized[offset + i] = y;
                if constexpr (Broadcast)
                    peer[offset + i] = y;
            }
        }
    }
}
#endif
} // namespace
