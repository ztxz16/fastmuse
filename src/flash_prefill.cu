#include "device.cuh"
#include <cuda_fp8.h>
#include <attention/default_prefill_params.cuh>
#include <attention/prefill.cuh>

namespace fastmuse {
template <typename Cache>
void flashPrefill(B *packed, Cache *k, Cache *v, float *tmp, int rows, int keys, int heads, bool local,
                  cudaStream_t stream) {
    using Params = flashinfer::SinglePrefillParams<B, Cache, B>;
    // scatterQkv already applied Q/K normalization and local RoPE. Q remains
    // interleaved with K/V and the gate, while cache rows are contiguous NHD.
    Params p(packed, k, v, nullptr, reinterpret_cast<B *>(tmp), nullptr, nullptr, 16 * heads, heads, rows, keys,
             heads * (Packed / 2), D, heads * D, D, D, local ? Window - 1 : -1, 0.f, 1.f / sqrtf(float(D)), 1.f,
             1.f);
    auto launch = [&](auto window) {
        using Variant = flashinfer::DefaultAttention<false, decltype(window)::value, false, false>;
        GPU((flashinfer::SinglePrefillWithKVCacheDispatched<D, D, flashinfer::PosEncodingMode::kNone,
              false, flashinfer::MaskMode::kCausal, Variant, Params, false>(p, nullptr, stream)));
    };
    if (local)
        launch(std::true_type{});
    else
        launch(std::false_type{});
}
template void flashPrefill(B *, B *, B *, float *, int, int, int, bool, cudaStream_t);
template void flashPrefill(B *, __nv_fp8_e4m3 *, __nv_fp8_e4m3 *, float *, int, int, int, bool, cudaStream_t);
} // namespace fastmuse
