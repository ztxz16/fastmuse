#pragma once
#include "core.h"
#include <cuda_fp16.h>

namespace fastmuse {
// Embeddings stay in file order. Only the requested rows are unpacked.
// 34-byte blocks are aligned to two bytes, not four.
template <int Width = H> __device__ __forceinline__ B q8Embedding(const B *base, int token, int col) {
    auto *block = reinterpret_cast<const uint16_t *>(base) + (size_t(token) * (Width / 32) + col / 32) * 17;
    float scale = __half2float(__ushort_as_half(*block));
    return B(scale * float(reinterpret_cast<const int8_t *>(block + 1)[col % 32]));
}
} // namespace fastmuse
