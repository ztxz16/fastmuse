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

__global__ __launch_bounds__(1024) void MusePostNormResidualKernel(const MusePair *projected, MusePair *hidden,
                                                                   const float2 *postWeight,
                                                                   const float2 *nextWeight,
                                                                   MusePair *normalized, float postEps,
                                                                   float nextEps) {
    constexpr int pairs = 6656 / 2;
    int offset = blockIdx.x * pairs;
    __shared__ float partial[2][32];
    MusePair values[4];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = threadIdx.x + j * 1024;
        if (i < pairs) {
            values[j] = projected[offset + i];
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
            float2 v = __bfloat1622float2(values[j]), w = postWeight[i];
            MusePair post = __floats2bfloat162_rn(v.x * scale * w.x, v.y * scale * w.y);
            float2 a = __bfloat1622float2(hidden[offset + i]), b = __bfloat1622float2(post);
            values[j] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
            hidden[offset + i] = values[j];
            float2 y = __bfloat1622float2(values[j]);
            sum += y.x * y.x + y.y * y.y;
        }
    }
    if (!nextWeight)
        return;
    scale = MuseRmsScale(sum, nextEps, partial[1]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = threadIdx.x + j * 1024;
        if (i < pairs) {
            float2 v = __bfloat1622float2(values[j]), w = nextWeight[i];
            normalized[offset + i] = __floats2bfloat162_rn(v.x * scale * w.x, v.y * scale * w.y);
        }
    }
}
} // namespace
