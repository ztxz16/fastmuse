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

// Both launch paths reserve the same HTTP, tokenizer and sampling buffers.
inline int64_t serverMiB(int batch, int context, int threads, bool prefix, int media = 0) {
    const size_t input = httpInputBytes(context);
    const size_t request = media ? 16 * BytesPerMiB : input;
    const size_t buffers = httpClients(batch) * (request - BytesPerMiB) + input - BytesPerMiB +
                           size_t(batch + 1) * context * sizeof(int);
    const size_t sampler = prefix ? Vocab * (size_t(batch + 1) * sizeof(float) + sizeof(Result)) : 0;
    return 1024 + 16 * threads + (buffers + sampler + BytesPerMiB - 1) / BytesPerMiB;
}

// Hold at most two displaced full prompts. Global KV grows with context,
// local and draft KV only with the ring. Never size this per active slot.
inline uint64_t autoCacheMiB(const Layout &l, bool fp8, int64_t spareMiB) {
    if (spareMiB < 2048)
        return 0;
    const uint64_t target = 2ull * KV * ((fp8 ? 1ull : 2ull) * GlobalLayers * l.context +
                                         2ull * (L - GlobalLayers) * l.localKv);
    const uint64_t draft = 4ull * DraftKV * DraftLayers * l.draftKv;
    const uint64_t entry = target + draft + sizeof(int) * l.context + sizeof(float) * Vocab;
    return std::min<uint64_t>({4096, uint64_t(spareMiB) / 8, (2 * entry + BytesPerMiB - 1) / BytesPerMiB});
}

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
