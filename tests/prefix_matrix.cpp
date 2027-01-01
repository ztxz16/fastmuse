// CPU-only behavioral model of the fastmuse 2-slot prefix cache. It mirrors
// Server::handle()/done() cache bookkeeping (src/server.cpp) on top of the
// real admission.h decisions and src/layout.h reusable() rule, and verifies
// the A-F retention matrix with and without host-backed prefix spill.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "admission.h"
#include "layout.h"
#include "prefix_cache.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace fastmuse;
using namespace fastmuse::admission;

static constexpr int Batch = 2, Chunk = 2048, Context = 262144, Depth = 7;

// Production snapshot geometry (2 ranks, 13 fp8 global + 39 bf16 local
// target layers, 5 bf16 draft layers), matching Engine::prefixSnapshotBytes.
static size_t snapshotBytes(int tokens) {
    int grow = std::min(tokens, Context), lrow = std::min(tokens, 4096), drow = std::min(tokens, 4096);
    size_t perRank = size_t(13) * 2 * 128 * size_t(grow) + size_t(39) * 2 * 256 * size_t(lrow) +
                     size_t(5) * 1024 * 2 * size_t(drow);
    return perRank * 2;
}
// Model budgets are scaled 1/1024 so CPU tests stay small. Token keys and the
// first-token logits payload are stored at full size by PrefixCache, exactly
// as in production; only KV snapshot bytes are shrunk.
static size_t kvBytes(int rows) {
    return snapshotBytes(rows) / 1024;
}

struct Model {
    struct Slot {
        bool busy = false, ready = false;
        std::vector<int> tokens;
        int retained = 0, exact = 0, logitsLen = 0;
        uint64_t stamp = 0;
        int kvTag = 0;
    };
    struct Active {
        int slot = -1;
        bool visual = false, full = false;
        int cached = 0, promptLen = 0;
    };

    Layout layout{Batch, Context, Chunk, Depth, true};
    bool spillOn = false;
    size_t budget = 0;
    Slot slots[Batch];
    uint64_t clock = 0;
    std::vector<std::vector<float>> logits;
    std::vector<char> pool;
    std::vector<prefixcache::Entry> cacheEntries;
    std::vector<int> cacheActive, cachePosition, cacheFreeList;
    std::vector<spillpool::Entry> cacheSorted;
    prefixcache::PrefixCache cache;
    int restoredTag = -1;

    explicit Model(bool spill = false, size_t spillBudget = 0) : spillOn(spill), budget(spillBudget) {
        logits.assign(Batch, std::vector<float>(Vocab, 0.f));
        for (int b = 0; b < Batch; b++)
            for (int i = 0; i < 1024; i++)
                logits[b][i] = float(b * 100000 + i);
        if (!spillOn || budget == 0)
            return;
        size_t minEntry = kvBytes(1) + sizeof(int);
        size_t cap = spillpool::capacity(budget, minEntry);
        if (cap > 256)
            cap = 256;
        if (cap == 0)
            return;
        pool.assign(budget, 0);
        cacheEntries.assign(cap, prefixcache::Entry{});
        cacheActive.assign(cap, -1);
        cachePosition.assign(cap, -1);
        cacheFreeList.assign(cap, -1);
        cacheSorted.assign(cap, spillpool::Entry{});
        cache.init(pool.data(), budget, cacheEntries.data(), int(cap), cacheActive.data(),
                   cachePosition.data(), cacheFreeList.data(), cacheSorted.data());
    }

    SlotInfo info(int i) const {
        return {slots[i].busy, slots[i].ready, slots[i].retained, slots[i].logitsLen,
                slots[i].exact, slots[i].stamp};
    }
    bool emptySpill() const { return cache.count() == 0; }
    bool spillStore(int index, int exclude) {
        if (!spillOn || !cache.enabled() || slots[index].retained <= 0)
            return false;
        int kvRows = std::max(slots[index].ready ? slots[index].logitsLen : 0, slots[index].exact);
        if (kvRows <= 0 || kvRows > Context)
            return false;
        int tokenCount = std::min(std::max(slots[index].retained, kvRows), Context);
        tokenCount = std::min<int>(tokenCount, int(slots[index].tokens.size()));
        if (tokenCount <= 0)
            return false;
        prefixcache::StoreRequest req;
        req.tokens = slots[index].tokens.data();
        req.logits = slots[index].ready ? logits[index].data() : nullptr;
        req.tokenCount = tokenCount;
        req.kvRows = kvRows;
        req.retained = slots[index].retained;
        req.exactPrefix = slots[index].exact;
        req.logitsLen = slots[index].logitsLen;
        req.logitsReady = slots[index].ready;
        req.exclude = exclude;
        int tag = slots[index].kvTag;
        return cache.store(req, kvBytes(kvRows),
                           [&](int, void *dst) {
                               std::memcpy(dst, &tag, sizeof(int));
                               return true;
                           });
    }

    Active begin(const std::vector<int> &prompt, bool visual, int tag) {
        int P = int(prompt.size());
        int victim = pickVictim(nullptr, 0); // placeholder, replaced below
        {
            std::vector<SlotInfo> infos(Batch);
            for (int i = 0; i < Batch; i++)
                infos[i] = info(i);
            victim = pickVictim(infos.data(), Batch, clock, spillOn ? 2 : 0);
        }
        if (victim < 0)
            return {-1, visual, false, 0, P};
        int slot = victim, cached = 0;
        bool full = false, skipSnapshot = false;
        bool restoredPartial = false;
        restoredTag = -1;
        if (!visual) {
            for (int i = 0; i < Batch && !full; i++) {
                auto c = info(i);
                if (c.busy || c.retained < P || !c.logitsReady || c.logitsLen != P)
                    continue;
                int j = 0;
                while (j < P && slots[i].tokens[j] == prompt[j])
                    ++j;
                if (fullHit(c, P, j, layout.reusable(c.retained, P))) {
                    slot = i;
                    cached = P;
                    full = true;
                }
            }
            if (!full) {
                for (int i = 0; i < Batch; i++) {
                    auto c = info(i);
                    if (c.busy)
                        continue;
                    int reuse = std::min(P - 1, c.retained);
                    int j = 0;
                    while (j < reuse && j < int(slots[i].tokens.size()) && slots[i].tokens[j] == prompt[j])
                        ++j;
                    int jj = partialBoundary(c, P, j, Chunk);
                    if (!layout.reusable(c.retained, jj))
                        jj = 0;
                    if (jj > 0 && preferPartial(c, jj, info(slot), cached)) {
                        slot = i;
                        cached = jj;
                        skipSnapshot = extendsPrompt(c, j);
                    }
                }
                if (spillOn && cache.enabled()) {
                    prefixcache::Match match;
                    int restoreIdx = -1, restoreCached = 0;
                    bool restoreFull = false;
                    if (cache.findFull(prompt.data(), P, layout, match)) {
                        restoreIdx = match.index;
                        restoreCached = match.cached;
                        restoreFull = true;
                    } else if (cache.findPartial(prompt.data(), P, layout, Chunk, match) &&
                               match.cached > cached) {
                        restoreIdx = match.index;
                        restoreCached = match.cached;
                        restoreFull = false;
                    }
                    if (restoreIdx >= 0) {
                        if (slots[victim].retained > 0)
                            spillStore(victim, restoreIdx);
                        // spillStore may compact/move the protected entry; the
                        // cache restore callback reads the current pool offset.
                        bool ok = cache.restore(restoreIdx, victim, restoreFull,
                                                [&](int, int, const void *src) {
                                                    std::memcpy(&restoredTag, src, sizeof(int));
                                                    return true;
                                                });
                        if (ok) {
                            skipSnapshot = true;
                            const auto &e = cache.at(restoreIdx);
                            if (restoreFull) {
                                slots[victim].ready = true;
                                slots[victim].logitsLen = e.logitsLen;
                                slots[victim].exact = e.exactPrefix;
                                slot = victim;
                                cached = P;
                                full = true;
                            } else {
                                restoredPartial = true;
                                slot = victim;
                                cached = restoreCached;
                            }
                        } else {
                            slots[victim].retained = 0;
                            slots[victim].ready = false;
                            slots[victim].logitsLen = 0;
                            slots[victim].exact = 0;
                            slot = victim;
                            cached = 0;
                            full = false;
                        }
                    }
                }
            }
        }
        if (!full && !skipSnapshot && slots[slot].retained > 0)
            spillStore(slot, -1);
        auto &s = slots[slot];
        s.busy = true;
        s.stamp = ++clock;
        if (full) {
            s.tokens = prompt;
            s.retained = P;
            if (restoredTag >= 0)
                s.kvTag = restoredTag;
        } else {
            s.tokens = prompt;
            s.retained = 0;
            s.ready = false;
            s.logitsLen = 0;
            s.exact = 0;
            s.kvTag = restoredPartial ? restoredTag : tag;
        }
        return {slot, visual, full, cached, P};
    }

    void finish(const Active &a, int gen) {
        auto &s = slots[a.slot];
        if (!a.visual && !a.full) {
            s.ready = true;
            s.logitsLen = a.promptLen;
            s.exact = (a.promptLen / Chunk) * Chunk;
        }
        s.retained = a.visual ? 0 : a.promptLen + gen - 1;
        s.stamp = ++clock;
        s.busy = false;
    }

    // One full request (admit + complete).
    Active run(const std::vector<int> &prompt, bool visual, int gen, int tag) {
        Active a = begin(prompt, visual, tag);
        if (a.slot >= 0)
            finish(a, gen);
        return a;
    }
};

static std::vector<int> makePrompt(int n, int base) {
    std::vector<int> p(n);
    for (int i = 0; i < n; i++)
        p[i] = base + i;
    return p;
}

int main() {
    const int Gen = 32;
    auto zh = makePrompt(1688, 1);
    auto en = makePrompt(1683, 100000);
    auto red = makePrompt(318, 200000);
    auto other = makePrompt(1000, 300000);
    auto longA = makePrompt(4961, 400000);
    auto longB = makePrompt(5018, 400000); // shares longA's prefix, differs later
    auto low = makePrompt(1688, 500000);

    printf("snapshot_bytes: 1688=%zu 1683=%zu 32696=%zu 4961=%zu\n", snapshotBytes(1688),
           snapshotBytes(1683), snapshotBytes(32696), snapshotBytes(4961));

    // A. Baseline: two concurrent identical prompts occupy both slots with the
    // same unique prefix; a third identical prompt full-hits slot 0.
    {
        Model m;
        auto a1 = m.begin(zh, false, 1);
        auto a2 = m.begin(zh, false, 2);
        assert(a1.slot == 0 && a2.slot == 1 && !a1.full && !a2.full);
        m.finish(a1, Gen);
        m.finish(a2, Gen);
        assert(m.slots[0].ready && m.slots[1].ready);
        assert(m.slots[0].retained == 1688 + Gen - 1 && m.slots[1].retained == 1688 + Gen - 1);
        auto hot = m.run(zh, false, Gen, 3);
        assert(hot.full && hot.cached == 1688 && hot.slot == 0);
        printf("[baseline] A same-prompt x2 concurrent: slots retained=%d/%d (1 unique prefix, 2 copies); 3rd cached=%d slot=%d\n",
               m.slots[0].retained, m.slots[1].retained, hot.cached, hot.slot);
    }

    // B. Baseline: two concurrent distinct prompts keep both prefixes and both
    // can be full-hit later.
    {
        Model m;
        auto a1 = m.begin(zh, false, 1);
        auto a2 = m.begin(en, false, 2);
        m.finish(a1, Gen);
        m.finish(a2, Gen);
        assert(m.slots[0].ready && m.slots[1].ready);
        auto zhHit = m.run(zh, false, Gen, 3);
        auto enHit = m.run(en, false, Gen, 4);
        assert(zhHit.full && zhHit.cached == 1688);
        assert(enHit.full && enHit.cached == 1683);
        printf("[baseline] B dual zh+en concurrent: retained=%d/%d; hot zh cached=%d, hot en cached=%d\n",
               m.slots[0].retained, m.slots[1].retained, zhHit.cached, enHit.cached);
    }

    // C. Baseline: with two text prefixes cached, a third cold request evicts
    // the shorter prefix; a third partial request matching one slot extends
    // that slot and leaves the other prefix intact.
    {
        Model m;
        m.run(zh, false, Gen, 1);
        m.run(en, false, Gen, 2);
        auto cold = m.run(other, false, Gen, 3);
        assert(cold.slot == 1 && !cold.full && cold.cached == 0); // en (1683) evicted
        auto zhHit = m.run(zh, false, Gen, 4);
        auto enAfter = m.run(en, false, Gen, 5);
        assert(zhHit.full && zhHit.cached == 1688);
        assert(!enAfter.full && enAfter.cached == 0);
        printf("[baseline] C third cold(1000): evicted slot=%d (shorter en 1683); zh hot=%d, en now cached=%d\n",
               cold.slot, zhHit.cached, enAfter.cached);
    }
    {
        Model m;
        m.run(zh, false, Gen, 1);
        m.run(longA, false, Gen, 2);
        // longB shares longA's prefix; partial reuse picks longA's slot even
        // though pickVictim initially chose the shorter zh slot.
        auto part = m.run(longB, false, Gen, 3);
        assert(part.slot == 1 && !part.full && part.cached == 4096);
        auto zhHit = m.run(zh, false, Gen, 4);
        assert(zhHit.full && zhHit.cached == 1688);
        printf("[baseline] C partial longB(5018) over longA(4961)+zh: cached=%d slot=%d; zh still hot=%d\n",
               part.cached, part.slot, zhHit.cached);
    }

    // D. Baseline: visual request evicts the shorter text prefix; zh survives.
    {
        Model m;
        m.run(zh, false, Gen, 1);
        m.run(en, false, Gen, 2);
        auto vis = m.run(red, true, Gen, 3);
        assert(vis.slot == 1 && !vis.full && vis.cached == 0);
        assert(m.slots[1].retained == 0 && !m.slots[1].ready);
        auto zhHit = m.run(zh, false, Gen, 4);
        auto enAfter = m.run(en, false, Gen, 5);
        assert(zhHit.full && zhHit.cached == 1688);
        assert(!enAfter.full && enAfter.cached == 0);
        // A second visual reuses the retained=0 visual slot and preserves zh.
        auto vis2 = m.run(red, true, Gen, 6);
        assert(vis2.slot == 1);
        auto zhHit2 = m.run(zh, false, Gen, 7);
        assert(zhHit2.full && zhHit2.cached == 1688);
        printf("[baseline] D visual: evicted slot=%d (shorter en); zh hot=%d; en cached=%d; visual2 slot=%d zh-after=%d\n",
               vis.slot, zhHit.cached, enAfter.cached, vis2.slot, zhHit2.cached);
    }

    // E. Baseline: while both slots are busy a new request gets no slot (503),
    // no queueing.
    {
        Model m;
        auto a1 = m.begin(zh, false, 1);
        auto a2 = m.begin(en, false, 2);
        auto third = m.begin(other, false, 3);
        assert(a1.slot >= 0 && a2.slot >= 0 && third.slot == -1);
        m.finish(a1, Gen);
        m.finish(a2, Gen);
        auto fourth = m.begin(other, false, 4);
        assert(fourth.slot >= 0);
        m.finish(fourth, Gen);
        printf("[baseline] E both busy: 3rd slot=%d (503); after finish 4th admitted slot=%d\n", third.slot, fourth.slot);
    }

    // F. Baseline: two concurrent visual requests evict both text prefixes;
    // repeated single visuals only reuse one visual slot.
    {
        Model m;
        m.run(zh, false, Gen, 1);
        m.run(en, false, Gen, 2);
        auto v1 = m.begin(red, true, 3);
        auto v2 = m.begin(other, true, 4);
        assert(v1.slot >= 0 && v2.slot >= 0 && v1.slot != v2.slot);
        m.finish(v1, Gen);
        m.finish(v2, Gen);
        auto zhAfter = m.run(zh, false, Gen, 5);
        auto enAfter = m.run(en, false, Gen, 6);
        assert(!zhAfter.full && !enAfter.full);
        printf("[baseline] F dual concurrent visuals: both text prefixes evicted; zh cached=%d, en cached=%d\n",
               zhAfter.cached, enAfter.cached);
    }

    // D-spill. With host spill the shorter prefix is snapshotted before the
    // visual request and restored as a full hit later; KV tag matches.
    {
        const size_t budget = size_t(8) << 20;
        Model m(true, budget);
        m.run(zh, false, Gen, 1);
        m.run(en, false, Gen, 2);
        int enTag = m.slots[1].kvTag;
        auto vis = m.run(red, true, Gen, 3);
        assert(vis.slot == 1 && !vis.full);
        auto zhHit = m.run(zh, false, Gen, 4);
        assert(zhHit.full && zhHit.cached == 1688);
        auto enRestored = m.run(en, false, Gen, 5);
        assert(enRestored.full && enRestored.cached == 1683 && m.slots[enRestored.slot].kvTag == enTag);
        // Repeated image interleaving: both prefixes remain recoverable.
        auto vis2 = m.run(red, true, Gen, 6);
        assert(vis2.slot >= 0 && !vis2.full);
        auto zh2 = m.run(zh, false, Gen, 7);
        auto en2 = m.run(en, false, Gen, 8);
        assert(zh2.full && zh2.cached == 1688);
        assert(en2.full && en2.cached == 1683);
        printf("[spill] D visual: evicted en slot=%d snapshotted; zh hot=%d; en restored full cached=%d tag=%d; repeat zh/en cached=%d/%d\n",
               vis.slot, zhHit.cached, enRestored.cached, m.slots[enRestored.slot].kvTag, zh2.cached, en2.cached);
    }

    // C-spill. A third cold request evicts/snapshots the shorter prefix; the
    // evicted prefix is restored on demand.
    {
        const size_t budget = size_t(8) << 20;
        Model m(true, budget);
        m.run(zh, false, Gen, 1);
        m.run(en, false, Gen, 2);
        int enTag = m.slots[1].kvTag;
        auto cold = m.run(other, false, Gen, 3);
        assert(cold.slot == 1 && !cold.full);
        auto zhHit = m.run(zh, false, Gen, 4);
        auto enRestored = m.run(en, false, Gen, 5);
        assert(zhHit.full && enRestored.full && enRestored.cached == 1683);
        assert(m.slots[enRestored.slot].kvTag == enTag);
        // The displaced cold request itself was snapshotted and is recoverable.
        auto otherRestored = m.run(other, false, Gen, 6);
        assert(otherRestored.full && otherRestored.cached == 1000);
        printf("[spill] C third cold: en snapshotted then restored cached=%d; cold other restored cached=%d\n",
               enRestored.cached, otherRestored.cached);
    }

    // Appending keeps the same slot. Branching inside the original prompt
    // overwrites a distinct text history and must still back it up.
    {
        Model m(true, size_t(8) << 20);
        m.run(longA, false, Gen, 1);
        auto next = m.run(longB, false, Gen, 2);
        assert(next.cached == 4096 && m.emptySpill());
        auto branch = longB;
        branch.back()++;
        auto fork = m.run(branch, false, Gen, 3);
        assert(fork.cached == 4096 && !m.emptySpill());
        assert(m.run(longB, false, Gen, 4).full);
    }

    // F-spill. Two concurrent visuals snapshot both text prefixes; both are
    // restored later.
    {
        const size_t budget = size_t(8) << 20;
        Model m(true, budget);
        m.run(zh, false, Gen, 1);
        m.run(en, false, Gen, 2);
        auto v1 = m.begin(red, true, 3);
        auto v2 = m.begin(other, true, 4);
        assert(v1.slot >= 0 && v2.slot >= 0);
        m.finish(v1, Gen);
        m.finish(v2, Gen);
        auto zhAfter = m.run(zh, false, Gen, 5);
        auto enAfter = m.run(en, false, Gen, 6);
        assert(zhAfter.full && zhAfter.cached == 1688);
        assert(enAfter.full && enAfter.cached == 1683);
        printf("[spill] F dual concurrent visuals: zh restored cached=%d, en restored cached=%d\n",
               zhAfter.cached, enAfter.cached);
    }

    // Spill hot policy: a stale long prefix is evicted/snapshotted instead of
    // a hot short prefix; the hot short prefix stays in GPU and the long one
    // is restored from host.
    {
        const size_t budget = size_t(16) << 20;
        Model m(true, budget);
        m.run(zh, false, Gen, 1);
        m.run(en, false, Gen, 2);
        m.run(en, false, Gen, 3); // en hot, zh becomes older than the 2-tick window
        auto vis = m.run(red, true, Gen, 4);
        assert(vis.slot == 0); // stale long zh evicted instead of hot short en
        auto enHit = m.run(en, false, Gen, 5);
        assert(enHit.full && enHit.cached == 1683);
        auto zhRestored = m.run(zh, false, Gen, 6);
        assert(zhRestored.full && zhRestored.cached == 1688);
        printf("[spill] hot policy: stale zh(1688) evicted slot=%d; hot en cached=%d; zh restored cached=%d\n",
               vis.slot, enHit.cached, zhRestored.cached);
    }

    // Spill budget smaller than one complete entry (KV + token key + logits):
    // the snapshot is skipped safely and the prefix is lost as documented.
    {
        size_t need = kvBytes(1683) + size_t(1683) * sizeof(int) + size_t(Vocab) * sizeof(float);
        size_t small = need - 1;
        Model m(true, small);
        m.run(zh, false, Gen, 1);
        m.run(en, false, Gen, 2);
        auto vis = m.run(red, true, Gen, 3);
        assert(vis.slot == 1);
        assert(m.emptySpill());
        auto enAfter = m.run(en, false, Gen, 4);
        assert(!enAfter.full && enAfter.cached == 0);
        printf("[spill] budget too small (%zu bytes < %zu): en lost, cached=%d\n", small, need,
               enAfter.cached);
    }

    puts("prefix_matrix OK");
    return 0;
}
