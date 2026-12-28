#include "device.cuh"
#include <cuda_fp8.h>
namespace fastmuse {
#ifndef FASTMUSE_SM75
#include "gemv.cuh"
#ifdef FASTMUSE_PORTABLE
#include "portable.cuh"
#if FASTMUSE_SM < 89
#include "verify_fp8.cuh"
// Ampere has BF16 tensor cores but lacks native FP8 MMA. Expand one
// panel into the existing workspace, keeping the activation in BF16.
__global__ void expandFp8(const uint8_t *w, const float *scale, B *out, int k) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    float s = scale[i / (128 * k) * (k / 128) + (i % k) / 128] * 256.f;
    uint2 val = *reinterpret_cast<const uint2 *>(w + i);
    auto convert = [&](unsigned bits) {
        auto f = __half22float2(*reinterpret_cast<const __half2 *>(&bits));
        auto p = __floats2bfloat162_rn(f.x * s, f.y * s);
        return *reinterpret_cast<unsigned *>(&p);
    };
    reinterpret_cast<uint4 *>(out)[i / 8] =
        make_uint4(convert(expandPair<0>(val.x)), convert(expandPair<1>(val.x)), convert(expandPair<0>(val.y)),
                   convert(expandPair<1>(val.y)));
}
static bool fp8Prefill(Device &d, Matrix w, B *x, B *y, int m) {
    return panelProject(d, x, y, m, w.n, w.k, w.n, [&](int r, int rows, B *buf) {
        expandFp8<<<rows * w.k / 2048, 256, 0, d.stream>>>(w.w + r * w.k, w.s + r / 128 * (w.k / 128), buf,
                                                           w.k);
    });
}
#endif
#else
// Independent instantiations let Ninja compile the three tile sizes in parallel.
template <int Rows> bool tile(void *, void *, float *, float *, void *, int, int, int, cudaStream_t);
static bool blockGemm(void *x, void *w, float *sx, float *sw, void *y, int m, int n, int k,
                      cudaStream_t stream) {
    // The larger FFN matrices have enough column tiles to keep the GPU
    // occupied with fewer trips through K at verification batch sizes.
    const int threshold = n >= F ? 97 : k >= F ? Fp8DownTile64Min : 129;
    auto run = m > 256 ? tile<128> : (m >= threshold ? tile<64> : tile<32>);
    return run(x, w, sx, sw, y, m, n, k, stream);
}
#endif
#endif
__device__ __forceinline__ B swiglu(const B *input, int i, int width = F) {
    int src = i + i / width * width;
    float g = float(input[src]);
    return B((g / (1.f + expf(-g))) * float(input[src + width]));
}
__global__ void gateProduct(const B *input, B *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = swiglu(input, i);
}

template <bool SwiGLU, bool Paired = false>
__global__ void groupQuant(B *x, uint8_t *out, float *scales, int m, int k) {
    const int lane = threadIdx.x % 32, group = blockIdx.x * 4 + threadIdx.x / 32;
    const int idx = group * 128 + 4 * lane;
    if (idx >= m * k)
        return;
    float v[4], a = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        v[j] = float(SwiGLU ? swiglu(x, idx + j, Paired ? F / 2 : F) : x[idx + j]);
        a = fmaxf(a, fabsf(v[j]));
    }
    for (int i = 16; i; i >>= 1)
        a = fmaxf(a, __shfl_down_sync(0xffffffff, a, i));
    float scale = fmaxf(__shfl_sync(0xffffffff, a, 0), 1e-10f) * (1.f / 448.f);
    if (!lane)
        scales[(group % (k / 128)) * m + idx / k] = scale;
    float inv = 1.f / scale;
    auto val = __nv_fp8x4_e4m3(make_float4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv));
    int dst = Paired ? idx + idx / (F / 2) * (F / 2) : idx;
    *reinterpret_cast<unsigned *>(out + dst) = val.__x;
}
void activate(Device &d, int m, bool pack) {
    static_assert(F % 512 == 0);
    auto &a = d.t;
    if (pack)
        groupQuant<true><<<m * F / 512, 128, 0, d.stream>>>(a.gateup, a.quant, a.scales, m, F);
    else
        gateProduct<<<m * F / 256, 256, 0, d.stream>>>(a.gateup, a.mid);
}
static void localProject(Device &d, Matrix w, B *x, B *y, int m, bool verify = false) {
#ifdef FASTMUSE_SM75
    projectTuring(d, w, x, y, m);
#else
    auto &a = d.t;
    if (verify || (m < Fp8PackMin && (FASTMUSE_SM < 89 || (FASTMUSE_SM == 120 && m > 4)))) {
        auto *input = reinterpret_cast<const uint8_t *>(x);
        if (m > 8)
            Fp8DecodeNoSmemPrefetchKernel<2, 4, true>
                <<<w.n / 16, 128, 0, d.stream>>>(input, w.w, nullptr, w.s, y, m, w.k, w.n);
        else if (FASTMUSE_SM == 120 && w.n >= F)
            Fp8DecodeNoSmemPrefetchKernel<1, 8, true>
                <<<w.n / 16, 256, 0, d.stream>>>(input, w.w, nullptr, w.s, y, m, w.k, w.n);
        else
            Fp8DecodeNoSmemPrefetchKernel<1, 4, true>
                <<<w.n / 16, 128, 0, d.stream>>>(input, w.w, nullptr, w.s, y, m, w.k, w.n);
        return;
    }
    if (m == 1)
        GemvBF16FP8Cs128Kernel<1, 4><<<w.n / 4, 128, 0, d.stream>>>(x, w.w, w.s, y, w.k, w.n);
    else if (m == 2)
        GemvBF16FP8Cs128Kernel<2, 4><<<w.n / 4, 128, 0, d.stream>>>(x, w.w, w.s, y, w.k, w.n);
    else if (m == 3)
        GemvBF16FP8Cs128Kernel<3, 4><<<w.n / 4, 128, 0, d.stream>>>(x, w.w, w.s, y, w.k, w.n);
    else if (m < 8) {
        // Workspaces are padded to the next power of two. Dispatch once
        // for ragged tails instead of rereading the entire model per row.
        if (m <= 4)
            GemvBF16FP8Cs128Kernel<4, 4><<<w.n / 4, 128, 0, d.stream>>>(x, w.w, w.s, y, w.k, w.n);
        else
            GemvBF16FP8Cs128Kernel<8, 4><<<w.n / 4, 128, 0, d.stream>>>(x, w.w, w.s, y, w.k, w.n);
    } else {
        if (x)
            groupQuant<false><<<(m * w.k + 511) / 512, 128, 0, d.stream>>>(x, a.quant, a.scales, m, w.k);
        if (m <= 8)
            Fp8DecodeNoSmemPrefetchKernel<1, 4>
                <<<w.n / 16, 128, 0, d.stream>>>(a.quant, w.w, a.scales, w.s, y, m, w.k, w.n);
        else if (m <= 16)
            Fp8DecodeNoSmemPrefetchKernel<2, 4>
                <<<w.n / 16, 128, 0, d.stream>>>(a.quant, w.w, a.scales, w.s, y, m, w.k, w.n);
#ifdef FASTMUSE_PORTABLE
        else if (m <= 32)
            portable::launch<32, 64>(d, w, y, m);
        else
            portable::launch<64, 64>(d, w, y, m);
#else
        else
            require(blockGemm(a.quant, w.w, a.scales, w.s, y, m, w.n, w.k, d.stream),
                    "Block GEMM not supported");
#endif
    }
#endif
}

// Keep remote reads coalesced and load each activation only once from rank 0.
__global__ void copyInput(const uint4 *src, uint4 *dst, int count, const float *scales, float *otherScales) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = src[i];
    // The scale plane is stored in group-major order. Copy it verbatim.
    if (scales && i < count / 8)
        otherScales[i] = scales[i];
}

// Scatter compact projections into disjoint column ranges of the output.
__global__ void storeHalf(const uint4 *src, uint4 *dst, int width, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i + i / width * width] = src[i];
}
static void launchProjection(Device &rank, Matrix matrix, B *input, B *dst, int m, bool prefill,
                             int outputStride = 0, bool verify = false) {
    if (rank.fqTarget)
        return fqLinear(rank, input, matrix.w, dst, m, matrix.n, matrix.k, outputStride);
#if FASTMUSE_SM >= 80
    if (rank.nvTarget)
        return nvLinear(rank, input, matrix.w, dst, m, matrix.n, matrix.k, prefill);
#endif
    if (rank.gg.target == GGLayout::Native) {
        int stride = outputStride ? outputStride : matrix.n;
        require(ggLinear(rank, matrix.w, input, dst, m, matrix.n, matrix.k, {stride, prefill}),
                "Missing GGUF projection");
    } else {
#if FASTMUSE_SM == 80 || FASTMUSE_SM == 86
        if (!prefill && m > 16) {
            if (m <= 32)
                verifyFp8<4><<<dim3(matrix.n / 64, 1), 128, 0, rank.stream>>>(input, matrix.w, matrix.s, dst, m,
                                                                              matrix.k, matrix.n);
            else
                verifyFp8<8><<<dim3(matrix.n / 64, (m + 63) / 64), 128, 0, rank.stream>>>(
                    input, matrix.w, matrix.s, dst, m, matrix.k, matrix.n);
            return;
        }
        if (prefill && input && fp8Panel(rank, m) && fp8Prefill(rank, matrix, input, dst, m))
            return;
#endif
        localProject(rank, matrix, input, dst, m, verify);
    }
}
#include "paired.cuh"

void project(Device &d, Matrix w, B *x, B *y, int m, bool prefill) {
    auto run = [&](Device &rank, Matrix matrix, B *input, B *dst, int stride = 0) {
        launchProjection(rank, matrix, input, dst, m, prefill, stride);
    };
    if (!d.peer) {
        run(d, w, x, y);
        return;
    }
    auto &peer = *d.peer;
    Matrix left{w.w, w.s, w.n / 2, w.k}, right{w.other, w.otherScales, w.n / 2, w.k};
#if FASTMUSE_SM == 70
    left.s4 = w.s4;
    right.s4 = w.otherS4;
    left.scale2 = right.scale2 = w.scale2;
#endif
    auto shard = [&](Device &rank, Matrix mat, B *src, B *tmp, B *dst) {
        // Native GGUF and INT4 accept the full output stride and write in place.
        if (stridedColumns(d) || m == 1)
            return run(rank, mat, src, dst, w.n);
        run(rank, mat, src, tmp);
        int count = m * mat.n / 8;
        storeHalf<<<(count + 255) / 256, 256, 0, rank.stream>>>(
            reinterpret_cast<const uint4 *>(tmp), reinterpret_cast<uint4 *>(dst), mat.n / 8, count);
    };
    if (!d.stage) {
        // Send the same FP8 groups and FP32 scales to both GEMMs. When the
        // previous operation already packed its output there is no BF16 x.
        B *otherInput = peer.t.x;
        auto *src = reinterpret_cast<const uint4 *>(x);
        auto *dst = reinterpret_cast<uint4 *>(otherInput);
        int count = m * w.k / 8;
        const float *scales = nullptr;
#ifndef FASTMUSE_SM75
        if (packActivation(d, m, !prefill)) {
            if (x)
                groupQuant<false>
                    <<<(m * w.k + 511) / 512, 128, 0, d.stream>>>(x, d.t.quant, d.t.scales, m, w.k);
            count /= 2;
            src = reinterpret_cast<const uint4 *>(d.t.quant);
            dst = reinterpret_cast<uint4 *>(peer.t.quant);
            scales = d.t.scales;
            x = otherInput = nullptr;
        }
#endif
        // Both streams write disjoint column ranges of the same output.
        // Cross-device events let this fork/join be replayed in CUDA Graphs.
        GPU(cudaEventRecord(d.splitStart, d.stream));
        GPU(cudaSetDevice(peer.device));
        GPU(cudaStreamWaitEvent(peer.stream, d.splitStart, 0));
        copyInput<<<(count + 255) / 256, 256, 0, peer.stream>>>(src, dst, count, scales, peer.t.scales);
        shard(peer, right, otherInput, peer.t.proj, y + w.n / 2);
        GPU(cudaEventRecord(d.splitDone, peer.stream));
        GPU(cudaSetDevice(d.device));
        shard(d, left, x, d.t.q, y);
        GPU(cudaStreamWaitEvent(d.stream, d.splitDone, 0));
        return;
    }
    size_t inBytes = size_t(m) * w.k * sizeof(B);
    size_t rowBytes = size_t(w.n / 2) * sizeof(B);
    // Cross-device events do not require peer memory access. Both transfers
    // reuse the same pinned buffer in stream order, including the next layer.
    GPU(cudaMemcpyAsync(d.stage, x, inBytes, cudaMemcpyDeviceToHost, d.stream));
    GPU(cudaEventRecord(d.splitStart, d.stream));
    shard(d, left, x, d.t.q, y);
    GPU(cudaSetDevice(peer.device));
    GPU(cudaStreamWaitEvent(peer.stream, d.splitStart, 0));
    GPU(cudaMemcpyAsync(peer.t.x, d.stage, inBytes, cudaMemcpyHostToDevice, peer.stream));
    run(peer, right, peer.t.x, peer.t.proj);
    GPU(cudaMemcpyAsync(d.stage, peer.t.proj, rowBytes * m, cudaMemcpyDeviceToHost, peer.stream));
    GPU(cudaEventRecord(d.splitDone, peer.stream));
    GPU(cudaSetDevice(d.device));
    GPU(cudaStreamWaitEvent(d.stream, d.splitDone, 0));
    GPU(cudaMemcpy2DAsync(y + w.n / 2, rowBytes * 2, d.stage, rowBytes, rowBytes, m, cudaMemcpyHostToDevice,
                          d.stream));
}
} // namespace fastmuse
