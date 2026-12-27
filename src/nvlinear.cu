#include "device.cuh"
#include <cuda_fp16.h>

namespace fastmuse {
#include "nvfp4.cuh"

namespace nv {
__global__ void expand(const NvTile *weights, uint4 *out, int groups, float factor) {
    // Read every byte of a tile together, then write 64 contiguous bytes per row.
    int row = threadIdx.x / 4, lane = threadIdx.x % 4;
    auto &tile = weights[blockIdx.y * groups + blockIdx.x];
    int i = ((blockIdx.y * 16 + row) * groups + blockIdx.x) * 4 + lane;
    out[i] = fragment(tile, row, lane, factor);
}

// Keep activations in BF16. Apply the tensor scale once in FP32 after reduction.
template <int R, int W>
__global__ void mul(const NvTile *__restrict__ weights, const uint4 *__restrict__ x, B *y, int m, int n, int k,
                    float factor) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int g = lane / 4, l = lane % 4, start = blockIdx.y * R * 8;
    float4 total[R]{};
    const int groups = k / 32;
    weights += blockIdx.x * groups;
    // Wider tiles already have four independent rows of MMA work. Avoid
    // keeping several iterations of unpacked fragments live at once.
#pragma unroll(R == 4 ? 1 : 4)
    for (int j = warp; j < groups; j += W) {
        uint4 a = fragment(weights[j], g, l);
        uint4 b = fragment(weights[j], g + 8, l);
#pragma unroll
        for (int r = 0; r < R; r++) {
            int row = min(start + 8 * r + g, m - 1);
            uint4 v =
                R == 1 ? x[(row * groups + j) * 4 + l] : x[((blockIdx.y * R + r) * groups + j) * 32 + lane];
            auto &d = total[r];
            mmaBF16(d, a.x, b.x, a.y, b.y, v.x, v.y);
            mmaBF16(d, a.z, b.z, a.w, b.w, v.z, v.w);
        }
    }
    finishMma<W>(total, m, [&](int r, int c, float v) { y[r * n + c] = B(v * factor); });
}
} // namespace nv

void nvLinear(Device &d, B *x, const void *weights, B *y, int m, int n, int k, bool prefill) {
    // All Muse target, draft and vocabulary projections use full 256-column tiles.
    require(k > 0 && k % 256 == 0 && size_t(k) * 32 * sizeof(B) <= BlasBytes, "Invalid NVFP4 input width");
    const auto *w = static_cast<const NvTile *>(weights);
    float factor = d.nvScales.at(weights);
    if (prefill && m >= MmaPrefillMin && panelProject(d, x, y, m, n, k, n, [&](int r, int rows, B *buf) {
            nv::expand<<<dim3(k / 32, rows / 16), 64, 0, d.stream>>>(
                w + r / 16 * (k / 32), reinterpret_cast<uint4 *>(buf), k / 32, factor);
        }))
        return;
    auto run = [&](auto size) {
        constexpr int R = decltype(size)::value;
        // Match the eight partial sums of single-token decoding.
        constexpr int W = 8;
        constexpr int rows = 8 * R;
        // A fallback projection may span the entire prompt. Reuse the existing
        // BLAS scratch in bounded tiles, including the last padded block.
        const int limit = int(BlasBytes / (sizeof(B) * k * rows)) * rows;
        for (int first = 0; first < m; first += limit) {
            int count = std::min(m - first, limit);
            int blocks = (count + rows - 1) / rows;
            B *input = x + first * k;
            if constexpr (R > 1) {
                auto *packed = static_cast<B *>(d.t.blasSpace);
                arrangeActivation<true, false>
                    <<<dim3(k / 256, blocks * R), 256, 0, d.stream>>>(input, packed, nullptr, count, k);
                input = packed;
            }
            nv::mul<R, W><<<dim3(n / 16, blocks), W * 32, 0, d.stream>>>(
                w, reinterpret_cast<const uint4 *>(input), y + first * n, count, n, k, factor);
        }
    };
    if (m <= 8)
        run(std::integral_constant<int, 1>{});
    else if (m <= 16)
        run(std::integral_constant<int, 2>{});
    else
        run(std::integral_constant<int, 4>{});
}
} // namespace fastmuse
