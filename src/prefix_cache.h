#pragma once
#include "admission.h"
#include "layout.h"
#include "spill_pool.h"
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace fastmuse::prefixcache {
// Multi-entry host-RAM prefix cache metadata and admission rules. The Server
// owns the single pinned byte pool and every array below; it allocates them
// once in its constructor (before seal). Request paths only scan descriptors,
// compare tokens and copy bytes, so this header must stay free of heap or
// dynamic-container operations (checked by tests/prefix_alloc_guard.cpp).
//
struct Entry {
    bool valid = false;
    bool logitsReady = false;
    uint64_t stamp = 0;
    int kvRows = 0;
    int retained = 0; // Ring write extent. Only tokenCount rows are keyed.
    int exactPrefix = 0;
    int logitsLen = 0;
    int tokenCount = 0;
    size_t bytes = 0; // kv snapshot + token key + first-token logits
    size_t kvOffset = 0;
    size_t tokenOffset = 0;
    size_t logitOffset = 0;
};

struct StoreRequest {
    const int *tokens = nullptr;
    const float *logits = nullptr;
    int tokenCount = 0;
    int kvRows = 0;
    int retained = 0; // Ring write extent. Only tokenCount rows are keyed.
    int exactPrefix = 0;
    int logitsLen = 0;
    bool logitsReady = false;
    int exclude = -1; // entry being restored, protected from removal/touch-skip
};

struct Match {
    bool found = false;
    bool full = false;
    int index = -1;
    int cached = 0;
};

struct Stats {
    uint64_t stores = 0;
    uint64_t evictions = 0;
    uint64_t dedupRemovals = 0;
    uint64_t duplicates = 0;
    uint64_t fullHits = 0;
    uint64_t partialHits = 0;
    uint64_t failures = 0;
    uint64_t oversized = 0;
};

class PrefixCache {
  public:
    char *pool = nullptr;
    size_t budget = 0;
    size_t used = 0;
    Entry *entries = nullptr;
    int capacity = 0;
    int *active = nullptr;
    int *position = nullptr;
    int *freeList = nullptr;
    spillpool::Entry *sorted = nullptr;
    int activeCount = 0;
    int freeCount = 0;
    uint64_t clock = 0;
    Stats stats{};

    void init(char *memory, size_t bytes, Entry *slots, int slotCapacity, int *activeList, int *positions,
              int *freeSlots, spillpool::Entry *sortedScratch) {
        pool = memory;
        budget = bytes;
        used = 0;
        entries = slots;
        capacity = slotCapacity;
        active = activeList;
        position = positions;
        freeList = freeSlots;
        sorted = sortedScratch;
        activeCount = 0;
        freeCount = capacity > 0 ? capacity : 0;
        clock = 0;
        stats = Stats{};
        for (int i = 0; i < capacity; i++) {
            entries[i] = Entry{};
            position[i] = -1;
            freeList[i] = i;
        }
    }

    bool enabled() const {
        return pool && budget > 0 && entries && capacity > 0 && active && position && freeList && sorted;
    }
    const Entry &at(int i) const { return entries[i]; }
    Entry &at(int i) { return entries[i]; }
    int count() const { return activeCount; }
    int indexAt(int pos) const { return active[pos]; }

    // Copy a slot's reusable prefix into the pinned pool. The entry is charged
    // for KV bytes, token key and first-token logits together; an entry larger
    // than the whole budget is skipped without disrupting existing entries.
    // Containment dedup: entries fully contained in the incoming prefix are
    // dropped, while an existing entry containing/equal to the incoming prefix
    // keeps its slot and only refreshes recency (unless the incoming entry is
    // strictly richer for the same token sequence). LRU entries are evicted,
    // protected entry excluded, until the incoming entry fits. Compaction runs
    // before the engine save; a save failure leaves the slot untouched.
    template <class Save>
    bool store(const StoreRequest &r, size_t kvBytes, Save &&save) {
        if (!enabled() || !r.tokens || r.kvRows <= 0 || r.tokenCount <= 0 || kvBytes == 0)
            return false;
        if (r.logitsReady && !r.logits)
            return false;
        size_t tokenBytes = size_t(r.tokenCount) * sizeof(int);
        size_t logitBytes = r.logitsReady ? size_t(Vocab) * sizeof(float) : 0;
        if (kvBytes > budget || tokenBytes > budget - kvBytes) {
            ++stats.oversized;
            return false;
        }
        size_t need = kvBytes + tokenBytes;
        if (logitBytes > budget - need) {
            ++stats.oversized;
            return false;
        }
        need += logitBytes;

        // Pass 1: if any live entry already covers the incoming token sequence,
        // either skip (touching it) or, for an exact equal sequence where the
        // incoming entry carries strictly richer metadata, let pass 2 replace it.
        for (int a = 0; a < activeCount; ++a) {
            int idx = active[a];
            const Entry &e = entries[idx];
            int lim = e.tokenCount < r.tokenCount ? e.tokenCount : r.tokenCount;
            int lcp = commonPrefix(e, r.tokens, lim);
            bool covers = e.tokenCount >= r.tokenCount && lcp == r.tokenCount;
            if (!covers)
                continue;
            bool equal = e.tokenCount == r.tokenCount;
            if (equal && idx != r.exclude && richer(r, e))
                continue;
            entries[idx].stamp = ++clock;
            ++stats.duplicates;
            return false;
        }

        // Pass 2: incoming prefix contains older entries; drop them to avoid
        // double charging the shared prefix. The active restore entry is kept.
        for (int a = 0; a < activeCount;) {
            int idx = active[a];
            if (idx == r.exclude) {
                ++a;
                continue;
            }
            const Entry &e = entries[idx];
            if (e.tokenCount <= r.tokenCount && commonPrefix(e, r.tokens, e.tokenCount) == e.tokenCount) {
                removeActive(idx);
                ++stats.dedupRemovals;
            } else {
                ++a;
            }
        }

        // Make room by byte budget and descriptor count, oldest stamp first.
        while (used > budget - need || activeCount >= capacity) {
            int victim = lruVictim(r.exclude);
            if (victim < 0)
                return false;
            removeActive(victim);
            ++stats.evictions;
        }

        for (int a = 0; a < activeCount; ++a) {
            int idx = active[a];
            sorted[a] = {entries[idx].kvOffset, entries[idx].bytes, idx};
        }
        spillpool::Placement placement = spillpool::place(budget, sorted, activeCount, need);
        if (!placement.ok) {
            ++stats.failures;
            return false;
        }
        if (placement.compact) {
            size_t dest = 0;
            for (int i = 0; i < activeCount; ++i) {
                int idx = sorted[i].index;
                size_t from = sorted[i].offset;
                size_t bytes = sorted[i].bytes;
                if (from != dest)
                    std::memmove(pool + dest, pool + from, bytes);
                Entry &e = entries[idx];
                size_t delta = from - dest;
                e.kvOffset = dest;
                e.tokenOffset -= delta;
                if (e.logitsReady)
                    e.logitOffset -= delta;
                dest += bytes;
            }
        }
        size_t offset = placement.offset;
        if (!save(r.kvRows, pool + offset)) {
            ++stats.failures;
            return false;
        }
        size_t tokenOffset = offset + kvBytes;
        size_t logitOffset = tokenOffset + tokenBytes;
        std::memcpy(pool + tokenOffset, r.tokens, tokenBytes);
        if (r.logitsReady)
            std::memcpy(pool + logitOffset, r.logits, logitBytes);
        if (freeCount <= 0) {
            ++stats.failures;
            return false;
        }
        int idx = freeList[--freeCount];
        Entry &e = entries[idx];
        e = Entry{};
        e.valid = true;
        e.logitsReady = r.logitsReady;
        e.stamp = ++clock;
        e.kvRows = r.kvRows;
        e.retained = r.retained;
        e.exactPrefix = r.exactPrefix;
        e.logitsLen = r.logitsLen;
        e.tokenCount = r.tokenCount;
        e.bytes = need;
        e.kvOffset = offset;
        e.tokenOffset = tokenOffset;
        e.logitOffset = logitOffset;
        position[idx] = activeCount;
        active[activeCount++] = idx;
        used += need;
        ++stats.stores;
        return true;
    }

    // Exact full-prompt hit: exact token sequence plus cached first-token
    // logits for this prompt length, guarded by layout.reusable. Ties choose
    // the most recently used entry.
    bool findFull(const int *prompt, int promptLen, const Layout &layout, Match &out) const {
        out = Match{};
        if (!enabled() || !prompt || promptLen <= 0)
            return false;
        int best = -1;
        for (int a = 0; a < activeCount; ++a) {
            int idx = active[a];
            const Entry &e = entries[idx];
            if (!e.logitsReady || e.logitsLen != promptLen || e.retained < promptLen ||
                e.tokenCount < promptLen)
                continue;
            int j = 0;
            while (j < promptLen && tokenAt(e, j) == prompt[j])
                ++j;
            admission::SlotInfo si{false, true, e.retained, e.logitsLen, e.exactPrefix, e.stamp};
            if (!admission::fullHit(si, promptLen, j, layout.reusable(e.retained, promptLen)))
                continue;
            if (best < 0 || e.stamp > entries[best].stamp)
                best = idx;
        }
        if (best < 0)
            return false;
        out.found = true;
        out.full = true;
        out.index = best;
        out.cached = promptLen;
        return true;
    }

    // Best partial match: largest reusable chunk-aligned LCP that still obeys
    // layout.reusable. Ties choose the most recently used entry.
    bool findPartial(const int *prompt, int promptLen, const Layout &layout, int chunk, Match &out) const {
        out = Match{};
        if (!enabled() || !prompt || promptLen <= 1 || chunk <= 0)
            return false;
        int best = -1;
        int bestCached = 0;
        uint64_t bestStamp = 0;
        for (int a = 0; a < activeCount; ++a) {
            int idx = active[a];
            const Entry &e = entries[idx];
            if (e.retained <= 0)
                continue;
            int reuse = promptLen - 1 < e.retained ? promptLen - 1 : e.retained;
            if (reuse <= 0)
                continue;
            int limit = reuse < e.tokenCount ? reuse : e.tokenCount;
            int j = 0;
            while (j < limit && tokenAt(e, j) == prompt[j])
                ++j;
            admission::SlotInfo si{false, e.logitsReady, e.retained, e.logitsLen, e.exactPrefix, e.stamp};
            int jj = admission::partialBoundary(si, promptLen, j, chunk);
            if (!layout.reusable(e.retained, jj))
                jj = 0;
            if (jj > bestCached || (jj == bestCached && jj > 0 && e.stamp > bestStamp)) {
                best = idx;
                bestCached = jj;
                bestStamp = e.stamp;
            }
        }
        if (best < 0 || bestCached <= 0)
            return false;
        out.found = true;
        out.full = false;
        out.index = best;
        out.cached = bestCached;
        return true;
    }

    // Restore an entry into an idle slot through the supplied loader. On
    // success the entry stays cached and its stamp is refreshed; on failure the
    // entry is unchanged and the caller clears the slot's metadata.
    template <class Load>
    bool restore(int index, int slot, bool full, Load &&load) {
        if (!enabled() || index < 0 || index >= capacity || !entries[index].valid)
            return false;
        Entry &e = entries[index];
        if (!load(slot, e.kvRows, pool + e.kvOffset)) {
            ++stats.failures;
            return false;
        }
        e.stamp = ++clock;
        if (full)
            ++stats.fullHits;
        else
            ++stats.partialHits;
        return true;
    }

    void touch(int index) {
        if (index >= 0 && index < capacity && entries[index].valid)
            entries[index].stamp = ++clock;
    }

    void remove(int index) {
        if (index >= 0 && index < capacity && entries[index].valid)
            removeActive(index);
    }

    // Allocation-free stats formatter used by /metrics and /v1/capabilities:
    // writes a JSON object body (no enclosing braces) into `out` and returns
    // its length, or 0 when the buffer is too small.
    size_t formatStats(char *out, size_t cap) const {
        if (!out || cap == 0)
            return 0;
        size_t n = 0;
        bool overflow = false;
        auto put = [&](const char *text, size_t len) {
            if (overflow)
                return;
            if (len > cap - 1 - n) {
                overflow = true;
                return;
            }
            for (size_t i = 0; i < len; ++i)
                out[n + i] = text[i];
            n += len;
        };
        auto str = [&](const char *text) {
            size_t len = 0;
            while (text[len])
                ++len;
            put(text, len);
        };
        auto num = [&](uint64_t value) {
            char tmp[24];
            size_t len = 0;
            if (value == 0)
                tmp[len++] = '0';
            while (value > 0) {
                tmp[len++] = char('0' + value % 10);
                value /= 10;
            }
            char rev[24];
            for (size_t i = 0; i < len; ++i)
                rev[i] = tmp[len - 1 - i];
            put(rev, len);
        };
        str("\"enabled\":");
        str(enabled() ? "true" : "false");
        str(",\"entries\":");
        num(uint64_t(activeCount));
        str(",\"capacity_entries\":");
        num(uint64_t(capacity));
        str(",\"budget_bytes\":");
        num(uint64_t(budget));
        str(",\"used_bytes\":");
        num(uint64_t(used));
        str(",\"stores\":");
        num(stats.stores);
        str(",\"evictions\":");
        num(stats.evictions);
        str(",\"dedup_removals\":");
        num(stats.dedupRemovals);
        str(",\"duplicates\":");
        num(stats.duplicates);
        str(",\"full_hits\":");
        num(stats.fullHits);
        str(",\"partial_hits\":");
        num(stats.partialHits);
        str(",\"failures\":");
        num(stats.failures);
        str(",\"oversized\":");
        num(stats.oversized);
        if (overflow || n >= cap) {
            out[cap - 1] = 0;
            return 0;
        }
        out[n] = 0;
        return n;
    }

  private:
    void removeActive(int idx) {
        Entry &e = entries[idx];
        size_t bytes = e.bytes;
        int pos = position[idx];
        if (pos >= 0 && pos < activeCount) {
            int last = active[--activeCount];
            active[pos] = last;
            position[last] = pos;
        }
        position[idx] = -1;
        used = used >= bytes ? used - bytes : 0;
        e = Entry{};
        if (freeCount < capacity)
            freeList[freeCount++] = idx;
    }
    int lruVictim(int exclude) const {
        int best = -1;
        for (int a = 0; a < activeCount; ++a) {
            int idx = active[a];
            if (idx == exclude || !entries[idx].valid)
                continue;
            if (best < 0 || entries[idx].stamp < entries[best].stamp)
                best = idx;
        }
        return best;
    }
    int tokenAt(const Entry &e, int i) const {
        int value = 0;
        std::memcpy(&value, pool + e.tokenOffset + size_t(i) * sizeof(int), sizeof(int));
        return value;
    }
    int commonPrefix(const Entry &e, const int *tokens, int limit) const {
        int n = 0;
        while (n < limit && tokenAt(e, n) == tokens[n])
            ++n;
        return n;
    }
    static bool richer(const StoreRequest &r, const Entry &e) {
        if (r.kvRows != e.kvRows)
            return r.kvRows > e.kvRows;
        if (r.exactPrefix != e.exactPrefix)
            return r.exactPrefix > e.exactPrefix;
        if (r.logitsReady != e.logitsReady)
            return r.logitsReady;
        if (r.logitsReady && r.logitsLen != e.logitsLen)
            return r.logitsLen > e.logitsLen;
        // For identical keys, fewer writes leave more of the ring reusable.
        return r.retained < e.retained;
    }
};
} // namespace fastmuse::prefixcache
