#ifdef NDEBUG
#undef NDEBUG
#endif
#include "admission.h"
#include <cassert>
#include <cstdio>

using namespace fastmuse::admission;

static SlotInfo slot(int retained = 100, int exact = 100, bool ready = true, int len = 100,
                     uint64_t stamp = 0, bool visual = false) {
    SlotInfo s;
    s.retained = retained;
    s.exactPrefix = exact;
    s.logitsReady = ready;
    s.logitsLen = len;
    s.stamp = stamp;
    s.visual = visual;
    return s;
}

int main() {
    // Full-prompt hits require the full match, valid prefill logits, and an
    // idle reusable slot. The caller checks the token sequence and text kind.
    assert(fullHit(slot(), 100, 100, true));
    assert(!fullHit(slot(), 100, 99, true));
    assert(!fullHit(slot(), 100, 100, false));
    assert(!fullHit(slot(99, 100, true, 100), 100, 100, true));
    assert(!fullHit(slot(100, 100, false, 100), 100, 100, true));
    assert(!fullHit(slot(100, 100, true, 99), 100, 100, true));
    // Decode extends retained beyond the prompt, but a full hit is still valid
    // for the exact original prompt whose prefill logits are cached.
    assert(fullHit(slot(32705, 30720, true, 32696), 32696, 32696, true));
    assert(!fullHit(slot(32705, 30720, false, 32696), 32696, 32696, true));
    SlotInfo busy = slot();
    busy.busy = true;
    assert(!fullHit(busy, 100, 100, true));
    // Uncacheable/empty visual slots expose no logits or chunks. A cacheable
    // visual slot follows the same admission rules; the caller verifies the
    // media identity for every group in the matched prefix.
    SlotInfo vis = slot(318, 0, false, 0, 0, true);
    assert(!fullHit(vis, 318, 318, true));
    assert(partialBoundary(vis, 318, 318, 2048) == 0);
    SlotInfo visWarm = slot(5000, 4096, true, 5000, 1, true);
    assert(fullHit(visWarm, 5000, 5000, true));
    assert(!fullHit(visWarm, 5000, 4999, true));
    assert(partialBoundary(visWarm, 5050, 5000, 2048) == 4096);

    // Partial reuse rounds down to complete 2048-token prefill chunks and is
    // capped by the slot's exact prefill boundary and prompt-1.
    assert(partialBoundary(slot(4972, 4096), 4972, 4096, 2048) == 4096);
    // A chunk-aligned prompt still keeps one full chunk as suffix: the last
    // prompt token's logits exist only for a full prefill chunk boundary.
    assert(partialBoundary(slot(4972, 4096), 4096, 4096, 2048) == 2048);
    assert(partialBoundary(slot(7467, 6144), 7485, 7460, 2048) == 6144);
    assert(partialBoundary(slot(100, 100), 100, 100, 2048) == 0);
    assert(partialBoundary(slot(2048, 2048), 2049, 2049, 2048) == 2048);
    assert(partialBoundary(slot(2048, 2048), 2048, 2048, 2048) == 0);
    assert(partialBoundary(slot(5000, 0), 5000, 5000, 2048) == 0);
    // Generated tokens retained after decode never raise the reusable prefix:
    // exactPrefix still caps partial reuse at prefill chunks.
    assert(partialBoundary(slot(7000, 4096), 5000, 5000, 2048) == 4096);
    assert(partialBoundary(slot(7000, 4096), 4972, 4972, 2048) == 4096);
    busy = slot(4972, 4096);
    busy.busy = true;
    assert(partialBoundary(busy, 4096, 4096, 2048) == 0);
    assert(partialBoundary(slot(4972, 4096), 1, 1, 2048) == 0);
    assert(partialBoundary(slot(4972, 4096), 4096, 4096, 0) == 0);

    // Slot victim choice: keep the largest retained prefix, evict visual
    // (retained=0) first, and use the oldest stamp on ties.
    SlotInfo slots[4];
    slots[0] = slot(10000, 8192, true, 10000, 5);
    slots[1] = slot(0, 0, false, 0, 1); // visual slot after removal of KV warm
    slots[2] = slot(4000, 2048, true, 4000, 2);
    slots[3] = slot(4000, 2048, true, 4000, 9);
    assert(pickVictim(slots, 4) == 1);
    slots[1].busy = true;
    assert(pickVictim(slots, 4) == 2); // equal retained, older stamp among 2/3
    slots[2].busy = true;
    assert(pickVictim(slots, 4) == 3);
    slots[0].busy = true;
    assert(pickVictim(slots, 4) == 3);
    slots[3].busy = true;
    assert(pickVictim(slots, 4) == -1);
    // Two-slot text vs visual: a visual request with no cached prefix is the
    // preferred victim, preserving both text prefixes when possible.
    SlotInfo two[2] = {slot(4096, 4096, true, 4096, 1), slot(0, 0, false, 0, 2)};
    assert(pickVictim(two, 2) == 1);
    // A cached visual slot is still evicted before any text slot, even when the
    // visual prefix is longer (mixed text/image sessions keep text history).
    SlotInfo mixed[2] = {slot(1000, 0, true, 1000, 1, false), slot(5000, 4096, true, 5000, 2, true)};
    assert(pickVictim(mixed, 2) == 1);
    // Among visual slots the original length/LRU ordering applies.
    SlotInfo visuals[2] = {slot(5000, 4096, true, 5000, 1, true), slot(4000, 2048, true, 4000, 2, true)};
    assert(pickVictim(visuals, 2) == 1);
    // Empty slots still precede cached visual slots.
    SlotInfo emptyVsVisual[2] = {slot(0, 0, false, 0, 1, false), slot(5000, 4096, true, 5000, 2, true)};
    assert(pickVictim(emptyVsVisual, 2) == 0);

    // Hot-aware victim selection (only enabled with host cache-ram). Empty
    // slots first; then cold prefixes; hot prefixes are protected. Within a
    // tier the frozen length/LRU rule still applies. hotWindow == 0 must
    // reproduce the frozen rules exactly (checked above).
    SlotInfo hotA[2] = {slot(32696, 30720, true, 32696, 1), slot(1688, 0, true, 1688, 7)};
    // now=7, window=2: stamp 1 is cold, stamp 7 is hot; evict the cold slot
    // even though it holds the larger prefix.
    assert(pickVictim(hotA, 2, 7, 2) == 0);
    // Both used within the window: fall back to keeping the larger prefix.
    assert(pickVictim(hotA, 2, 3, 2) == 1);
    // A stale long prefix is no longer pinned once the short one is hot.
    SlotInfo hotB[2] = {slot(32696, 30720, true, 32696, 1), slot(1688, 0, true, 1688, 20)};
    assert(pickVictim(hotB, 2, 20, 2) == 0);
    // Zero retained always wins over any protected prefix.
    SlotInfo hotC[2] = {slot(32696, 30720, true, 32696, 1), slot(0, 0, false, 0, 20)};
    assert(pickVictim(hotC, 2, 20, 2) == 1);
    // Same-tier length/LRU ordering is unchanged.
    SlotInfo hotD[2] = {slot(5000, 4096, true, 5000, 2), slot(4000, 2048, true, 4000, 3)};
    assert(pickVictim(hotD, 2, 30, 2) == 1);

    // Partial tie-break: maximize cached tokens; on a tie evict the slot with
    // the smaller retained prefix, then the oldest stamp.
    SlotInfo a = slot(4096, 2048, true, 3000, 4);
    SlotInfo b = slot(6000, 4096, true, 5000, 3);
    assert(preferPartial(b, 4096, a, 2048));
    assert(!preferPartial(a, 2048, b, 4096));
    assert(preferPartial(slot(3000, 2048, true, 3000, 1), 2048, slot(5000, 2048, true, 5000, 2), 2048));
    assert(!preferPartial(slot(5000, 2048, true, 5000, 1), 2048,
                          slot(3000, 2048, true, 3000, 2), 2048));
    assert(preferPartial(slot(4000, 2048, true, 4000, 1), 2048,
                         slot(4000, 2048, true, 4000, 2), 2048));
    assert(!preferPartial(slot(4000, 2048, true, 4000, 2), 2048,
                          slot(4000, 2048, true, 4000, 2), 2048));

    // Aborted requests preserve safe metadata. Prefill keeps completed
    // chunk-aligned rows; decode keeps prompt+generated-1 with the original
    // prefill chunk boundary. Cacheable visual prompts follow the same rules
    // (their media identity was recorded at admission); only identity-overflow
    // visual prompts expose nothing.
    auto prefillAbort = abortRetained(false, false, 32696, 0, 6392, 2048);
    assert(prefillAbort.tokens == 6144 && prefillAbort.exactPrefix == 6144);
    assert(!prefillAbort.logitsReady && prefillAbort.logitsLen == 0);
    auto partialAbort = abortRetained(false, false, 4972, 0, 4096, 2048);
    assert(partialAbort.tokens == 4096 && partialAbort.exactPrefix == 4096);
    assert(partialAbort.logitsReady == false && partialAbort.logitsLen == 0);
    auto decodeAbort = abortRetained(false, true, 32696, 10, 32696, 2048);
    assert(decodeAbort.tokens == 32705 && decodeAbort.exactPrefix == 30720);
    assert(decodeAbort.logitsReady && decodeAbort.logitsLen == 32696);
    auto firstAbort = abortRetained(false, true, 32696, 0, 32696, 2048);
    assert(firstAbort.tokens == 32696 && firstAbort.exactPrefix == 30720);
    assert(firstAbort.logitsReady && firstAbort.logitsLen == 32696);
    auto visualAbort = abortRetained(true, true, 5000, 10, 5000, 2048);
    assert(visualAbort.tokens == 5009 && visualAbort.exactPrefix == 4096);
    assert(visualAbort.logitsReady && visualAbort.logitsLen == 5000);
    auto visualPrefillAbort = abortRetained(true, false, 5000, 0, 2500, 2048);
    assert(visualPrefillAbort.tokens == 2048 && visualPrefillAbort.exactPrefix == 2048);
    assert(!visualPrefillAbort.logitsReady && visualPrefillAbort.logitsLen == 0);
    auto visualUncacheable = abortRetained(true, true, 5000, 10, 5000, 2048, false);
    assert(visualUncacheable.tokens == 0 && visualUncacheable.exactPrefix == 0);
    assert(!visualUncacheable.logitsReady && visualUncacheable.logitsLen == 0);
    auto visualUncacheablePrefill = abortRetained(true, false, 5000, 0, 2500, 2048, false);
    assert(visualUncacheablePrefill.tokens == 0 && !visualUncacheablePrefill.logitsReady);
    puts("server_logic OK");
}
