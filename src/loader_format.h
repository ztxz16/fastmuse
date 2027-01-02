#pragma once

#include <cstddef>
#include <string_view>

namespace fastmuse::loaderfmt {
struct Format {
    size_t bytes;
    const char *dtype;
    bool convert;
};

constexpr Format format(bool w8a8, std::string_view name, bool quantized, bool expand) {
    const bool f32Scale = w8a8 && name.ends_with(".weight_scale");
    return {quantized ? size_t{1} : f32Scale ? size_t{4} : size_t{2},
            quantized ? (w8a8 ? "I8" : "F8_E4M3") : f32Scale ? "F32" : "BF16",
            expand && !quantized && !f32Scale};
}

constexpr size_t scaleSplitBytes(size_t elementBytes, size_t scales) {
    return elementBytes * scales;
}
} // namespace fastmuse::loaderfmt
