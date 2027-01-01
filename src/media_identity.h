#pragma once
#include <algorithm>
#include <cstdint>
#include <cstddef>

namespace fastmuse::mediaid {
// Fixed-size multimodal prefix identity, one Trail per slot/request. Request
// handling runs after seal(), so every table is a plain fixed array and
// comparisons are allocation-free. Prompts with more groups than MaxGroups
// disable visual prefix caching for that request instead of rejecting it.
inline constexpr int MaxGroups = 512;
inline constexpr int MaxVideoPairs = 48;

struct Digest {
    uint64_t h0 = 0, h1 = 0;
    bool operator==(const Digest &o) const { return h0 == o.h0 && h1 == o.h1; }
    bool operator!=(const Digest &o) const { return !(*this == o); }
};

struct PairHash {
    uint64_t h0, h1;
};

// Same RGB-pair + geometry fingerprint semantics as the vision feature cache
// (two adjacent RGB24 frames, resized to a multiple of 28, make one unit).
inline PairHash hashMediaPair(const unsigned char *pair, int height, int width, int frames) {
    const size_t bytes = size_t(height) * width * 3;
    const size_t hashBytes = bytes * size_t(frames);
    uint64_t hash[2] = {1469598103934665603ull, 1099511628211ull};
    for (size_t i = 0; i < hashBytes; i++) {
        hash[0] = (hash[0] ^ pair[i]) * 1099511628211ull;
        hash[1] = (hash[1] ^ (uint64_t(pair[i]) + 0x9e3779b97f4a7c15ull)) * 14029467366897019727ull;
    }
    hash[0] ^= uint64_t(height) * 0x9e3779b97f4a7c15ull ^ uint64_t(width);
    hash[1] ^= uint64_t(width) * 0x94d049bb133111ebull ^ uint64_t(height);
    return {hash[0], hash[1]};
}

inline uint64_t mix(uint64_t state, uint64_t v) {
    state ^= v + 0x9e3779b97f4a7c15ull + (state << 6) + (state >> 2);
    return state;
}

// Stable identity for one image_url/video_url entry: kind, output geometry,
// frame count, frame order and the exact RGB pairs fed to Engine::image.
inline Digest makeGroupDigest(bool video, int rows, int cols, int frames, const PairHash *pairs,
                              const int *frameIndices = nullptr) {
    uint64_t h0 = 1469598103934665603ull;
    uint64_t h1 = 1099511628211ull;
    h0 = mix(h0, uint64_t(video ? 0x56494445ull : 0x494d4147ull));
    h1 = mix(h1, uint64_t(video ? 0x4944454full : 0x47414d49ull));
    h0 = mix(h0, uint64_t(rows));
    h1 = mix(h1, uint64_t(cols));
    h0 = mix(h0, uint64_t(frames));
    h1 = mix(h1, uint64_t(frames) ^ 0x9e3779b97f4a7c15ull);
    const int count = (frames + 1) / 2;
    for (int i = 0; i < count; i++) {
        h0 = mix(h0, pairs[i].h0);
        h1 = mix(h1, pairs[i].h1);
        if (frameIndices) {
            int first = frameIndices[2 * i];
            int second = 2 * i + 1 < frames ? frameIndices[2 * i + 1] : first;
            h0 = mix(h0, uint64_t(uint32_t(first)));
            h1 = mix(h1, uint64_t(uint32_t(second)) ^ (uint64_t(uint32_t(first)) << 32));
        }
    }
    return {h0, h1};
}

struct GroupId {
    Digest digest{};
    int featureEnd = 0; // cumulative feature-token count after this group
};

struct Trail {
    int count = 0;
    bool overflow = false;
    GroupId groups[MaxGroups];

    void clear() {
        count = 0;
        overflow = false;
    }
    bool add(const Digest &digest, int featureEnd) {
        if (count >= MaxGroups) {
            overflow = true;
            return false;
        }
        groups[count].digest = digest;
        groups[count].featureEnd = featureEnd;
        count++;
        return true;
    }
};

// Largest feature-prefix length <= `features` covered by identical leading
// media groups in cached and request prompts. Groups are ordered; a prefix
// that ends inside a group still requires that group's identity because its
// KV rows were produced from those pixels. Returns 0 if either identity table
// overflowed, which also prevents caching such requests.
inline int safeFeaturePrefix(const Trail &cached, const Trail &request, int features) {
    if (features <= 0)
        return 0;
    if (cached.overflow || request.overflow)
        return 0;
    int start = 0;
    int safe = 0;
    for (int g = 0; g < request.count && start < features; g++) {
        const int end = request.groups[g].featureEnd;
        if (g >= cached.count || cached.groups[g].featureEnd != end ||
            cached.groups[g].digest != request.groups[g].digest)
            return start;
        safe = std::min(end, features);
        start = end;
    }
    return safe;
}

inline bool matchesPrefix(const Trail &cached, const Trail &request, int featuresInPrefix) {
    if (featuresInPrefix <= 0)
        return !cached.overflow && !request.overflow;
    if (cached.overflow || request.overflow)
        return false;
    return safeFeaturePrefix(cached, request, featuresInPrefix) == featuresInPrefix;
}

inline bool isFeatureToken(int id) {
    return id == 200091 || id == 200092;
}
inline int countFeatureTokens(const int *tokens, int count) {
    int features = 0;
    for (int i = 0; i < count; i++)
        features += isFeatureToken(tokens[i]);
    return features;
}
// Token position of global feature token `featureIndex` in tokens[0..count),
// or count when it lies outside the prefix. Used to clamp a token prefix
// before an image whose identity differs.
inline int featureTokenPosition(const int *tokens, int count, int featureIndex) {
    int seen = 0;
    for (int i = 0; i < count; i++) {
        if (!isFeatureToken(tokens[i]))
            continue;
        if (seen == featureIndex)
            return i;
        seen++;
    }
    return count;
}
} // namespace fastmuse::mediaid
