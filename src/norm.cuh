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
} // namespace
