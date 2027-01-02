#ifdef NDEBUG
#undef NDEBUG
#endif
#include "cache_config.h"
#include "cpu_vision_config.h"
#include "prefix_cache.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

using namespace fastmuse;
using namespace fastmuse::prefixcache;

namespace {
struct Harness {
    static constexpr int Batch = 4, Context = 262144, Chunk = 2048, Depth = 7;
    static constexpr int SlotTokens = 16384;
    Layout layout{Batch, Context, Chunk, Depth, true};
    size_t budget;
    std::vector<char> pool;
    std::vector<Entry> entries;
    std::vector<int> active, position, freeList;
    std::vector<spillpool::Entry> sorted;
    PrefixCache cache;
    std::vector<std::vector<int>> slotTokens;
    std::vector<std::vector<float>> slotLogits;
    unsigned char slotKv[Batch]{};
    bool failSave = false, failLoad = false;
    int saveCalls = 0, loadCalls = 0;
    unsigned char restoredTag = 0;

    static size_t kvBytes(int rows) { return size_t(rows) * 8; }

    explicit Harness(size_t b) : budget(b) {
        size_t minEntry = kvBytes(1) + sizeof(int);
        size_t cap = spillpool::capacity(budget, minEntry);
        if (cap > 1024)
            cap = 1024;
        assert(cap > 0);
        pool.assign(budget, 0);
        entries.assign(cap, Entry{});
        active.assign(cap, -1);
        position.assign(cap, -1);
        freeList.assign(cap, -1);
        sorted.assign(cap, spillpool::Entry{});
        cache.init(pool.data(), budget, entries.data(), int(cap), active.data(), position.data(),
                   freeList.data(), sorted.data());
        slotTokens.assign(Batch, std::vector<int>(SlotTokens, 0));
        slotLogits.assign(Batch, std::vector<float>(Vocab, 0.f));
        for (int s = 0; s < Batch; s++) {
            slotKv[s] = static_cast<unsigned char>(10 + s);
            for (int i = 0; i < Vocab; i++)
                slotLogits[s][i] = float(s * 1000000 + i);
        }
    }
    bool save(int slot, int rows, void *dst) {
        if (failSave)
            return false;
        std::memset(dst, slotKv[slot], kvBytes(rows));
        ++saveCalls;
        return true;
    }
    bool load(int slot, int rows, const void *src) {
        (void)rows;
        if (failLoad)
            return false;
        const unsigned char *p = static_cast<const unsigned char *>(src);
        restoredTag = p[0];
        slotKv[slot] = restoredTag;
        ++loadCalls;
        return true;
    }
    bool storeSlot(int slot, int kvRows, int retained, int exactPrefix, bool logitsReady, int logitsLen,
                   int exclude = -1) {
        int tc = std::min(std::max(retained, kvRows), Context);
        StoreRequest r;
        r.tokens = slotTokens[slot].data();
        r.logits = logitsReady ? slotLogits[slot].data() : nullptr;
        r.tokenCount = tc;
        r.kvRows = kvRows;
        r.retained = retained;
        r.exactPrefix = exactPrefix;
        r.logitsLen = logitsLen;
        r.logitsReady = logitsReady;
        r.exclude = exclude;
        return cache.store(r, kvBytes(kvRows),
                           [&](int rows, void *dst) { return save(slot, rows, dst); });
    }
    bool restoreEntry(int index, int slot, bool full) {
        return cache.restore(index, slot, full, [&](int to, int rows, const void *host) {
            return load(to, rows, host);
        });
    }
    int newestIndex() const {
        int best = -1;
        for (int a = 0; a < cache.count(); a++) {
            int idx = cache.indexAt(a);
            if (best < 0 || cache.at(idx).stamp > cache.at(best).stamp)
                best = idx;
        }
        return best;
    }
    int findIndexWithFirstToken(int token) const {
        for (int a = 0; a < cache.count(); a++) {
            int idx = cache.indexAt(a);
            const Entry &e = cache.at(idx);
            int value = 0;
            std::memcpy(&value, pool.data() + e.tokenOffset, sizeof(int));
            if (value == token)
                return idx;
        }
        return -1;
    }
    bool tokenDataEquals(int index, const int *tokens, int count) const {
        const Entry &e = cache.at(index);
        if (e.tokenCount < count)
            return false;
        return std::memcmp(pool.data() + e.tokenOffset, tokens, size_t(count) * sizeof(int)) == 0;
    }
    bool logitDataEquals(int index, const std::vector<float> &logits) const {
        const Entry &e = cache.at(index);
        if (!e.logitsReady)
            return false;
        return std::memcmp(pool.data() + e.logitOffset, logits.data(), size_t(Vocab) * sizeof(float)) == 0;
    }
};

void fillTokens(Harness &h, int slot, int first, int count) {
    for (int i = 0; i < count; i++)
        h.slotTokens[slot][i] = first + i;
}
} // namespace

int main() {
    static_assert(cachecfg::cpuVisionMiB(512, 24, true) == 3945);
    static_assert(cachecfg::cpuVisionMiB(4096, 24, true) == 5161);
    static_assert(cachecfg::cpuVisionMiB(512, 24, false) == 7507);
    static_assert(cachecfg::cpuVisionMiB(4096, 24, false) == 8723);
    static_assert(cachecfg::cpuVisionMiB(512, 24, true, false) == 3938);
    static_assert(cachecfg::cpuVisionMiB(4096, 24, true, false) == 5109);
    static_assert(cachecfg::cpuVisionMiB(512, 24, false, false) == 7500);
    static_assert(cachecfg::cpuVisionMiB(4096, 24, false, false) == 8671);
    static_assert(cachecfg::cpuVisionBytes(512, 24, true, false) == 4129240064);
    static_assert(cachecfg::cpuVisionBytes(512, 24, false) ==
                  cachecfg::cpuVisionBytes(512, 24, true) +
                      cachecfg::cpuVisionWeightElements() * sizeof(uint16_t) - VisionMaxMatrix * sizeof(float));
    Config listed;
    listed.cpuVisionCpus = "0-95";
    listed.cpuVisionThreads = 24;
    assert(cpuVisionThreadCount(listed) == 96);
    assert(cachecfg::cpuVisionMiB(4096, 96, true) > cachecfg::cpuVisionMiB(4096, 24, true));
    const Layout small(1, 8192, 1024, 7), large(4, 1048576, 2048, 7);
    assert(cachecfg::autoCacheMiB(large, false, 2047) == 0);
    assert(cachecfg::autoCacheMiB(large, false, 4096) == 512);
    assert(cachecfg::autoCacheMiB(large, false, 65536) == 4096);
    const auto budget = cachecfg::autoCacheMiB(small, false, 65536);
    assert(budget > 0 && budget < 1024);
    assert(cachecfg::autoCacheMiB(small, true, 65536) < budget);
    assert(cachecfg::autoCacheMiB(Layout(1, 8192, 1024, 0), false, 65536) < budget);
    auto parsesAs = [](std::string_view text, uint64_t expected) {
        auto value = cachecfg::parseCacheRamMiB(text);
        return value && *value == expected;
    };
    assert(parsesAs("0", 0));
    assert(parsesAs("1024", 1024));
    assert(parsesAs("16384", 16384));
    assert(parsesAs("16385", 16385));
    assert(parsesAs("65536", 65536));
    assert(parsesAs("1048576", 1048576)); // 1 TiB, no 16 GiB policy cap
    assert(!cachecfg::parseCacheRamMiB("-1"));
    assert(!cachecfg::parseCacheRamMiB("-0"));
    assert(!cachecfg::parseCacheRamMiB("abc"));
    assert(!cachecfg::parseCacheRamMiB("12x"));
    assert(!cachecfg::parseCacheRamMiB("+1"));
    assert(!cachecfg::parseCacheRamMiB(" 1"));
    assert(!cachecfg::parseCacheRamMiB("1 "));
    assert(!cachecfg::parseCacheRamMiB("1.5"));
    assert(!cachecfg::parseCacheRamMiB(""));
    assert(!cachecfg::parseCacheRamMiB("18446744073709551616")); // uint64 overflow
    const uint64_t maxMiB = uint64_t(std::numeric_limits<size_t>::max() / cachecfg::BytesPerMiB);
    assert(maxMiB >= 1048576);
    assert(parsesAs(std::to_string(maxMiB), maxMiB));
    assert(!cachecfg::parseCacheRamMiB(std::to_string(maxMiB + 1)));
    assert(cachecfg::cacheRamBytes(maxMiB).has_value());
    assert(*cachecfg::cacheRamBytes(maxMiB) <= std::numeric_limits<size_t>::max());
    assert(!cachecfg::cacheRamBytes(maxMiB + 1).has_value());

    // ---- multi-entry capacity by byte budget, not a fixed count -----------
    {
        // Entry = rows*8 KV + tokenCount*4 key. With rows=1, 4 tokens: 24 bytes.
        Harness h(1536);
        assert(h.cache.enabled());
        assert(h.cache.capacity >= 64); // budget/12 descriptors, far above 8
        for (int i = 0; i < 64; i++) {
            fillTokens(h, 0, 1000 + i, 4);
            assert(h.storeSlot(0, 1, 4, 0, false, 0));
        }
        assert(h.cache.count() == 64);
        assert(h.cache.used == 64 * 24);
        assert(h.cache.stats.stores == 64 && h.cache.stats.evictions == 0);
        // A 65th entry needs eviction; used never exceeds the budget.
        fillTokens(h, 0, 5000, 4);
        assert(h.storeSlot(0, 1, 4, 0, false, 0));
        assert(h.cache.count() == 64);
        assert(h.cache.used == 64 * 24 && h.cache.used <= h.budget);
        assert(h.cache.stats.evictions == 1);
        // Even at the exact byte boundary, it always fits.
        assert(h.cache.used <= h.budget);
    }

    // ---- LRU eviction and hit touch ---------------------------------------
    {
        Harness h(192); // 8 entries of 24 bytes
        int idxA = -1;
        for (int i = 0; i < 8; i++) {
            fillTokens(h, 0, 100 + i, 4);
            assert(h.storeSlot(0, 1, 4, 0, false, 0));
            if (i == 0)
                idxA = h.newestIndex();
        }
        assert(h.cache.count() == 8 && h.cache.used == 192);
        // Touch A so the next victim is the oldest untouched entry (100+1).
        h.cache.touch(idxA);
        fillTokens(h, 0, 900, 4);
        assert(h.storeSlot(0, 1, 4, 0, false, 0));
        assert(h.cache.count() == 8 && h.cache.used == 192);
        assert(h.cache.stats.evictions == 1);
        assert(h.cache.at(idxA).valid);
        assert(h.findIndexWithFirstToken(101) < 0);
        assert(h.findIndexWithFirstToken(900) >= 0);
        // Two touches keep A alive across another insertion.
        h.cache.touch(idxA);
        fillTokens(h, 0, 901, 4);
        assert(h.storeSlot(0, 1, 4, 0, false, 0));
        assert(h.cache.at(idxA).valid);
        assert(h.cache.count() == 8 && h.cache.used == 192);
    }

    // ---- dedup: equal, contained, contained-by, richer replacement --------
    {
        Harness h(2048);
        fillTokens(h, 0, 10, 4);
        assert(h.storeSlot(0, 1, 4, 0, false, 0));
        int idx = h.newestIndex();
        uint64_t stamp0 = h.cache.at(idx).stamp;
        assert(!h.storeSlot(0, 1, 4, 0, false, 0)); // equal prefix skipped
        assert(h.cache.count() == 1 && h.cache.used == 24);
        assert(h.cache.stats.duplicates == 1);
        assert(h.cache.at(idx).stamp > stamp0); // hot touch refreshes recency

        // Incoming longer prefix removes the contained shorter entry.
        fillTokens(h, 0, 10, 8);
        assert(h.storeSlot(0, 2, 8, 0, false, 0));
        assert(h.cache.count() == 1);
        assert(h.cache.stats.dedupRemovals == 1);
        assert(h.cache.used == 16 + 32); // kv 16 + tokens 32, no double charge
        int idxLong = h.newestIndex();
        assert(h.cache.at(idxLong).tokenCount == 8 && h.cache.at(idxLong).kvRows == 2);
        assert(h.tokenDataEquals(idxLong, h.slotTokens[0].data(), 8));

        // Incoming shorter prefix contained in an existing longer entry is
        // skipped and refreshes the existing entry's recency.
        uint64_t longStamp = h.cache.at(idxLong).stamp;
        fillTokens(h, 0, 10, 4);
        assert(!h.storeSlot(0, 1, 4, 0, false, 0));
        assert(h.cache.count() == 1 && h.cache.used == 48);
        assert(h.cache.stats.duplicates == 2);
        assert(h.cache.at(idxLong).stamp > longStamp);
    }
    {
        // Same token sequence, richer metadata replaces the weaker entry.
        Harness h(size_t(1) << 20);
        fillTokens(h, 0, 50, 4);
        assert(h.storeSlot(0, 1, 4, 0, false, 0));
        int weak = h.newestIndex();
        assert(!h.cache.at(weak).logitsReady);
        assert(h.storeSlot(0, 2, 4, 0, true, 4));
        assert(h.cache.count() == 1);
        int strong = h.newestIndex();
        const Entry &e = h.cache.at(strong);
        (void)weak; // descriptor slot may be reused by the replacement
        assert(e.valid && e.logitsReady && e.logitsLen == 4);
        assert(h.logitDataEquals(strong, h.slotLogits[0]));
        assert(h.tokenDataEquals(strong, h.slotTokens[0].data(), 4));
        Match m;
        assert(h.cache.findFull(h.slotTokens[0].data(), 4, h.layout, m));
        assert(m.index == strong && m.full && m.cached == 4);
        // Reverse (weaker incoming equal sequence) is skipped, strong stays.
        fillTokens(h, 1, 50, 4);
        assert(!h.storeSlot(1, 1, 4, 0, false, 0));
        assert(h.cache.count() == 1 && h.cache.at(strong).valid);
        assert(h.cache.stats.duplicates == 1);
    }

    // ---- best LCP / partial / full hit + layout.reusable ------------------
    {
        Harness h(size_t(4) << 20);
        // B matches 2048 prefix tokens, A matches 4096 and is chunk aligned.
        fillTokens(h, 0, 1, 2048);
        assert(h.storeSlot(0, 2048, 2048, 2048, false, 0));
        int idxB = h.newestIndex();
        // A shares the same prefix but extends to 4096.
        fillTokens(h, 0, 1, 4096);
        assert(h.storeSlot(0, 4096, 4096, 4096, false, 0));
        int idxA = h.newestIndex();
        // B is contained in A, so storing A should already have removed B
        // (the descriptor slot itself may be reused by A).
        assert(h.cache.count() == 1 && h.cache.at(idxA).tokenCount == 4096);
        assert(h.cache.stats.dedupRemovals == 1);
        (void)idxB;
        // Prompt extends A; best partial is A at 4096 (full chunk boundary).
        fillTokens(h, 1, 1, 6000);
        Match m;
        assert(h.cache.findPartial(h.slotTokens[1].data(), 6000, h.layout, Harness::Chunk, m));
        assert(!m.full && m.index == idxA && m.cached == 4096);
        // A prompt diverging before the end of an entry's reusable boundary
        // gets only the aligned earlier chunk (use a non-wrapped entry here;
        // the wrapped-window rejection is tested separately below).
        Harness hDiv(size_t(4) << 20);
        fillTokens(hDiv, 0, 1, 2048);
        assert(hDiv.storeSlot(0, 2048, 2048, 2048, false, 0));
        int idxDiv = hDiv.newestIndex();
        fillTokens(hDiv, 2, 1, 5000);
        hDiv.slotTokens[2][3000] = 999999;
        assert(hDiv.cache.findPartial(hDiv.slotTokens[2].data(), 5000, hDiv.layout, Harness::Chunk, m));
        assert(m.index == idxDiv && m.cached == 2048);
        // Now keep both B-like and A-like entries with different token keys.
        Harness h2(size_t(4) << 20);
        fillTokens(h2, 0, 70, 4096);
        assert(h2.storeSlot(0, 4096, 4096, 4096, false, 0));
        int idxLongKey = h2.newestIndex();
        fillTokens(h2, 0, 80, 2048);
        assert(h2.storeSlot(0, 2048, 2048, 2048, false, 0));
        int idxShortKey = h2.newestIndex();
        // Prompt starts with long-key prefix.
        fillTokens(h2, 1, 70, 5000);
        assert(h2.cache.findPartial(h2.slotTokens[1].data(), 5000, h2.layout, Harness::Chunk, m));
        assert(m.index == idxLongKey && m.cached == 4096);
        // Prompt starts with short-key prefix.
        fillTokens(h2, 2, 80, 3000);
        assert(h2.cache.findPartial(h2.slotTokens[2].data(), 3000, h2.layout, Harness::Chunk, m));
        assert(m.index == idxShortKey && m.cached == 2048);
    }
    {
        // Full hits require exact tokens + exact logits length; layout.reusable
        // can reject a token match whose retained window has wrapped.
        Harness h(size_t(2) << 20);
        fillTokens(h, 0, 51, 4);
        assert(h.storeSlot(0, 4, 4, 0, true, 4));
        int idx = h.newestIndex();
        Match m;
        assert(h.cache.findFull(h.slotTokens[0].data(), 4, h.layout, m));
        assert(m.full && m.index == idx && m.cached == 4);
        assert(!h.cache.findFull(h.slotTokens[0].data(), 5, h.layout, m));
        h.slotTokens[0][3] = 999999;
        assert(!h.cache.findFull(h.slotTokens[0].data(), 4, h.layout, m));
        // A wrapped window fails layout.reusable even with matching tokens.
        Harness hw(size_t(2) << 20);
        fillTokens(hw, 0, 7, 10000);
        assert(hw.storeSlot(0, 10000, 10000, 4096, true, 5000));
        int wrapped = hw.newestIndex();
        assert(hw.cache.at(wrapped).logitsReady);
        assert(!hw.cache.findFull(hw.slotTokens[0].data(), 5000, hw.layout, m));
        assert(!hw.cache.findPartial(hw.slotTokens[0].data(), 5000, hw.layout, Harness::Chunk, m));
    }

    // ---- restore success/failure, entry retention, LRU touch -------------
    {
        Harness h(size_t(1) << 20);
        fillTokens(h, 0, 31, 4);
        assert(h.storeSlot(0, 4, 4, 0, true, 4));
        int idx = h.newestIndex();
        Match m;
        assert(h.cache.findFull(h.slotTokens[0].data(), 4, h.layout, m));
        assert(m.index == idx);
        uint64_t stamp0 = h.cache.at(idx).stamp;
        h.failLoad = true;
        assert(!h.restoreEntry(idx, 1, true));
        assert(h.cache.stats.failures == 1);
        assert(h.cache.at(idx).valid && h.cache.at(idx).stamp == stamp0);
        assert(h.restoredTag == 0);
        // Failed restore did not alter the entry; a later load succeeds, keeps
        // the entry cached and refreshes recency.
        h.failLoad = false;
        h.slotLogits[1].assign(Vocab, 0.f);
        assert(h.restoreEntry(idx, 1, true));
        assert(h.restoredTag == h.slotKv[0]);
        assert(h.cache.at(idx).stamp > stamp0);
        assert(h.cache.stats.fullHits == 1 && h.cache.stats.failures == 1);
        assert(h.cache.at(idx).valid && h.cache.count() == 1);
        // Copy logits from the host pool (server does this after a full restore).
        const Entry &e = h.cache.at(idx);
        std::memcpy(h.slotLogits[1].data(), h.pool.data() + e.logitOffset, size_t(Vocab) * sizeof(float));
        for (int v = 0; v < Vocab; v++)
            assert(h.slotLogits[1][v] == h.slotLogits[0][v]);
        assert(h.cache.findFull(h.slotTokens[0].data(), 4, h.layout, m));
        assert(h.restoreEntry(idx, 1, true));
        assert(h.cache.stats.fullHits == 2 && h.cache.count() == 1);
    }

    // ---- compaction on save failure preserves live entries ----------------
    {
        Harness h(500);
        // Each entry rows=10, tokens=10 => kv 80 + token 40 = 120 bytes.
        fillTokens(h, 0, 100, 10);
        assert(h.storeSlot(0, 10, 10, 0, false, 0));
        int idxA = h.newestIndex();
        fillTokens(h, 0, 200, 10);
        assert(h.storeSlot(0, 10, 10, 0, false, 0));
        int idxB = h.newestIndex();
        fillTokens(h, 0, 300, 10);
        assert(h.storeSlot(0, 10, 10, 0, false, 0));
        int idxC = h.newestIndex();
        assert(h.cache.used == 360 && h.cache.at(idxA).kvOffset == 0 &&
               h.cache.at(idxB).kvOffset == 120 && h.cache.at(idxC).kvOffset == 240);
        h.cache.remove(idxB); // hole [120, 240)
        assert(h.cache.used == 240 && h.cache.count() == 2);
        // D rows=15, tokens=15 => kv 120 + token 60 = 180: neither the 120-byte
        // middle gap nor the 140-byte tail fits, so placement compacts A/C to
        // 0..240 and appends D at 240.
        fillTokens(h, 0, 400, 15);
        h.failSave = true;
        assert(!h.storeSlot(0, 15, 15, 0, false, 0));
        assert(h.cache.stats.failures == 1);
        assert(h.cache.count() == 2 && h.cache.used == 240);
        assert(!h.cache.at(idxB).valid && h.cache.at(idxA).valid && h.cache.at(idxC).valid);
        assert(h.cache.at(idxA).kvOffset == 0 && h.cache.at(idxC).kvOffset == 120);
        int aTokens[10];
        for (int i = 0; i < 10; i++)
            aTokens[i] = 100 + i;
        assert(h.tokenDataEquals(idxA, aTokens, 10));
        // C tokens were written from slot 0 at earlier step; current slotTokens
        // now hold D, so verify C's bytes via its old saved sequence.
        int cTokens[10];
        for (int i = 0; i < 10; i++)
            cTokens[i] = 300 + i;
        assert(h.tokenDataEquals(idxC, cTokens, 10));
        // Retry with save working: new entry lands in the free tail at 240.
        h.failSave = false;
        assert(h.storeSlot(0, 15, 15, 0, false, 0));
        int idxD = h.newestIndex();
        assert(h.cache.count() == 3 && h.cache.used == 420);
        assert(h.cache.at(idxD).kvOffset == 240);
        assert(h.tokenDataEquals(idxD, h.slotTokens[0].data(), 15));
        assert(h.tokenDataEquals(idxA, aTokens, 10));
        assert(h.tokenDataEquals(idxC, cTokens, 10));
    }

    // ---- oversized skip and budget boundaries -----------------------------
    {
        Harness h(256);
        // Entry with logits needs ~808 KiB > 256 bytes: skipped safely.
        fillTokens(h, 0, 1, 4);
        assert(!h.storeSlot(0, 4, 4, 0, true, 4));
        assert(h.cache.stats.oversized == 1);
        assert(h.cache.count() == 0 && h.cache.used == 0);
        fillTokens(h, 0, 2, 4);
        assert(h.storeSlot(0, 1, 4, 0, false, 0)); // 24 bytes
        fillTokens(h, 0, 3, 4);
        assert(h.storeSlot(0, 1, 4, 0, false, 0)); // 24 bytes
        // 60 tokens -> 8 + 240 = 248 bytes: evicts both entries, then fits.
        fillTokens(h, 0, 4, 60);
        assert(h.storeSlot(0, 1, 60, 0, false, 0));
        assert(h.cache.count() == 1 && h.cache.used == 248);
        assert(h.cache.stats.evictions == 2);
        // 63 tokens -> 8 + 252 = 260 > whole budget: skipped, cache untouched.
        fillTokens(h, 0, 5, 63);
        assert(!h.storeSlot(0, 1, 63, 0, false, 0));
        assert(h.cache.stats.oversized == 2);
        assert(h.cache.count() == 1 && h.cache.used == 248);
    }

    // ---- protected restore entry is not evicted/deduped -------------------
    {
        Harness h(96); // 4 entries of 24 bytes
        for (int i = 0; i < 4; i++) {
            fillTokens(h, 0, 700 + i, 4);
            assert(h.storeSlot(0, 1, 4, 0, false, 0));
        }
        int idxE1 = h.findIndexWithFirstToken(700);
        int idxE2 = h.findIndexWithFirstToken(701);
        assert(idxE1 >= 0 && idxE2 >= 0);
        assert(h.cache.count() == 4 && h.cache.used == 96);
        // E1 is LRU, but it is the entry being restored (excluded). D is stored
        // by evicting another non-excluded LRU entry; E1 survives.
        h.cache.touch(idxE2);
        fillTokens(h, 0, 800, 4);
        assert(h.storeSlot(0, 1, 4, 0, false, 0, idxE1));
        assert(h.cache.at(idxE1).valid);
        assert(h.cache.count() == 4 && h.cache.used == 96);
        assert(h.findIndexWithFirstToken(800) >= 0);
        // Excluded entry equal/contained: skip keeps the protected entry.
        fillTokens(h, 0, 700, 4);
        assert(!h.storeSlot(0, 1, 4, 0, false, 0, idxE1));
        assert(h.cache.at(idxE1).valid && h.cache.count() == 4);
    }
    {
        Harness h(512);
        fillTokens(h, 0, 10, 4);
        assert(h.storeSlot(0, 1, 4, 0, false, 0));
        int idxProt = h.newestIndex();
        // Incoming victim prefix contains the protected restore entry; the
        // protected entry must stay so the pending restore can still run.
        fillTokens(h, 1, 10, 8);
        assert(h.storeSlot(1, 2, 8, 0, false, 0, idxProt));
        assert(h.cache.at(idxProt).valid);
        assert(h.cache.count() == 2);
        assert(h.restoreEntry(idxProt, 2, false));
        assert(h.restoredTag == 10);
    }

    // ---- stats JSON formatting --------------------------------------------
    {
        Harness h(256);
        fillTokens(h, 0, 1, 4);
        assert(h.storeSlot(0, 1, 4, 0, false, 0));
        char buf[512];
        size_t n = h.cache.formatStats(buf, sizeof(buf));
        assert(n > 0);
        std::string s(buf, n);
        assert(s.find("\"enabled\":true") != std::string::npos);
        assert(s.find("\"entries\":1") != std::string::npos);
        assert(s.find("\"budget_bytes\":256") != std::string::npos);
        assert(s.find("\"used_bytes\":24") != std::string::npos);
        assert(s.find("\"stores\":1") != std::string::npos);
        char tiny[8];
        assert(h.cache.formatStats(tiny, sizeof(tiny)) == 0);
        // Disabled cache reports enabled:false with zero counters.
        PrefixCache disabled;
        char dbuf[512];
        size_t dn = disabled.formatStats(dbuf, sizeof(dbuf));
        assert(dn > 0);
        std::string ds(dbuf, dn);
        assert(ds.find("\"enabled\":false") != std::string::npos);
        assert(ds.find("\"entries\":0") != std::string::npos);
    }

    puts("prefix_cache OK");
    return 0;
}
