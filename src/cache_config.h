#pragma once
#include "layout.h"
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

namespace fastmuse::cachecfg {
inline constexpr uint64_t BytesPerMiB = uint64_t(1) << 20;

inline bool cacheRamMiBFits(uint64_t mib) {
    return mib <= uint64_t(std::numeric_limits<size_t>::max() / BytesPerMiB);
}

inline std::optional<size_t> cacheRamBytes(uint64_t mib) {
    if (!cacheRamMiBFits(mib))
        return std::nullopt;
    return size_t(mib) * size_t(BytesPerMiB);
}

// Parse a non-negative integer MiB budget. Returns nullopt for negative values,
// non-digits, trailing characters, uint64 overflow, or values whose byte budget
// cannot be represented by size_t.
inline std::optional<uint64_t> parseCacheRamMiB(std::string_view text) {
    uint64_t value = 0;
    auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || !cacheRamMiBFits(value))
        return std::nullopt;
    return value;
}
} // namespace fastmuse::cachecfg
