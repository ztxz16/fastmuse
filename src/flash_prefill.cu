#include "device.cuh"
#include <attention/default_prefill_params.cuh>
#include <attention/prefill.cuh>

namespace fastmuse {
void flashPrefill(B *packed, B *k, B *v, float *tmp, int rows, int keys, bool local, cudaStream_t stream) {
    using Params = flashinfer::SinglePrefillParams<B, B, B>;
    // scatterQkv already applied Q/K normalization and local RoPE. Q remains
    // interleaved with K/V and the gate, while cache rows are contiguous NHD.
    Params p(packed, k, v, nullptr, reinterpret_cast<B *>(tmp), nullptr, nullptr, Q / D, KV / D, rows, keys,
             Packed, D, KV, D, D, local ? Window - 1 : -1, 0.f, 1.f / sqrtf(float(D)), 1.f, 1.f);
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
} // namespace fastmuse
