#pragma once
#include <algorithm>
#include <cstdint>

namespace fastmuse::admission {
// Pure decisions shared by the HTTP server and its unit test. Keeping these
// out of the socket loop lets ctest cover the exact-cache rules without a GPU.
struct SlotInfo {
    bool busy = false;
    bool logitsReady = false;
    int retained = 0;
    int logitsLen = 0;
    int exactPrefix = 0;
    uint64_t stamp = 0; // Last use, for deterministic LRU tie-breaks.
    bool visual = false;
};

// Full-prompt cache hit. The caller checks the token sequence and, for visual
// prompts, the per-image content/geometry identity for every media group in
// the prefix. The slot's cached logits must have been produced by the identical
// full-prompt prefill (same tokens and same pixels), so the first token is
// sampled from the same distribution.
inline bool fullHit(const SlotInfo &s, int prompt, int matched, bool reusable) {
    if (s.busy || s.retained < prompt || !s.logitsReady || s.logitsLen != prompt)
        return false;
    return matched == prompt && reusable;
}

// Partial reuse is limited to complete prefill chunks of a slot whose retained
// KV was produced by full-chunk prefill. The caller still applies
// layout.reusable to the returned boundary and, for visual prompts, clamps the
// boundary to a prefix covered by identical media identities.
inline int partialBoundary(const SlotInfo &s, int prompt, int matched, int chunk) {
    if (s.busy || prompt <= 1 || chunk <= 0)
        return 0;
    int reuse = std::min(prompt - 1, s.retained);
    int m = std::min({matched, reuse, prompt - 1});
    int exact = std::min(reuse, s.exactPrefix);
    return (std::min(m, exact) / chunk) * chunk;
}

// The caller has selected a reusable partial hit. If it is a continuation,
// the original chunks stay in this slot and need no host backup.
inline bool extendsPrompt(const SlotInfo &s, int matched) {
    return s.logitsReady && s.logitsLen > 0 && matched >= s.logitsLen;
}

// Idle slot to overwrite on a cache miss. Empty slots (retained==0) go first,
// then cached visual slots, then text slots. Within the text tier, when
// hotWindow > 0 (host cache-ram makes evicted prefixes recoverable), stale
// prefixes are evicted before recently used ones. Within every tier keep the
// largest retained prefix and on a tie evict the least recently used slot.
// Protecting text prefixes keeps mixed text/image sessions from letting a long
// visual prefix evict the reusable text history.
inline int pickVictim(const SlotInfo *s, int batch, uint64_t now = 0, uint64_t hotWindow = 0) {
    int best = -1;
    auto tier = [&](const SlotInfo &slot) {
        if (slot.retained == 0)
            return 0;
        if (slot.visual)
            return 1;
        if (hotWindow > 0 && now > slot.stamp && now - slot.stamp > hotWindow)
            return 2;
        return 3;
    };
    for (int i = 0; i < batch; i++) {
        if (s[i].busy)
            continue;
        if (best < 0) {
            best = i;
            continue;
        }
        int ti = tier(s[i]), tb = tier(s[best]);
        if (ti != tb) {
            if (ti < tb)
                best = i;
            continue;
        }
        if (s[i].retained < s[best].retained ||
            (s[i].retained == s[best].retained && s[i].stamp < s[best].stamp))
            best = i;
    }
    return best;
}

// Among partial-reuse candidates prefer the most reused tokens. On a tie keep
// the slot with the larger retained prefix (evict the smaller one), then the
// least recently used slot.
inline bool preferPartial(const SlotInfo &candidate, int candidateCached, const SlotInfo &current,
                          int currentCached) {
    if (candidateCached != currentCached)
        return candidateCached > currentCached;
    if (candidate.retained != current.retained)
        return candidate.retained < current.retained;
    return candidate.stamp < current.stamp;
}

// Cache metadata after a request stops before completion (client abort, send
// failure). Cacheable visual requests keep the same safe metadata as text
// whenever their media identity was recorded; uncacheable visual prompts
// (identity overflow) expose nothing. A request stopped during prefill keeps
// only completed chunk-aligned rows; one stopped during decode keeps the full
// prompt plus every forwarded generated row except the last token (same
// boundary as the normal completion path). This never makes decode KV reusable:
// partial reuse is capped by exactPrefix, still the prefill chunk boundary.
struct Retained {
    int tokens = 0;
    int exactPrefix = 0;
    bool logitsReady = false;
    int logitsLen = 0;
};
inline Retained abortRetained(bool visual, bool decoding, int prompt, int generated, int offset, int chunk,
                              bool cacheable = true) {
    if ((visual && !cacheable) || chunk <= 0)
        return {};
    if (decoding)
        return {prompt + std::max(0, generated - 1), (prompt / chunk) * chunk, true, prompt};
    int completed = offset > 0 ? (offset / chunk) * chunk : 0;
    return {completed, completed, false, 0};
}
} // namespace fastmuse::admission
