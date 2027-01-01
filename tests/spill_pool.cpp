#ifdef NDEBUG
#undef NDEBUG
#endif
#include "spill_pool.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <vector>

using namespace fastmuse::spillpool;

// Production snapshot geometry (2 ranks, 13 fp8 global + 39 bf16 local target
// layers, 5 bf16 draft layers), matching Engine::prefixSnapshotBytes, plus the
// token key and first-token logits stored in the same pool budget.
static size_t snapshotBytes(int tokens) {
    int grow = tokens < 262144 ? tokens : 262144;
    int lrow = tokens < 4096 ? tokens : 4096;
    size_t perRank = size_t(13) * 2 * 128 * size_t(grow) + size_t(39) * 2 * 256 * size_t(lrow) +
                     size_t(5) * 1024 * 2 * size_t(lrow);
    return perRank * 2;
}
static size_t entryBytes(int tokens) {
    return snapshotBytes(tokens) + size_t(tokens) * sizeof(int) + size_t(202048) * sizeof(float);
}

int main() {
    // Capacity is derived from the byte budget and the smallest possible entry
    // (not a fixed row count).
    {
        assert(capacity(0, 100) == 0);
        assert(capacity(1000, 0) == 0);
        assert(capacity(1000, 100) == 10);
        assert(capacity(999, 100) == 9);
        const size_t budget16 = size_t(16384) << 20;
        const size_t minEntry = snapshotBytes(1) + sizeof(int);
        size_t cap16 = capacity(budget16, minEntry);
        assert(cap16 > 8 && cap16 > 1000);
        // 16 GiB actually fits multiple 256K prefixes and dozens of 32K ones.
        assert(entryBytes(262144) < budget16 && budget16 / entryBytes(262144) >= 8);
        assert(entryBytes(32696) < budget16 && budget16 / entryBytes(32696) >= 36);
        assert(capacity(budget16, entryBytes(32696)) == budget16 / entryBytes(32696));
    }
    // Empty pool: first fit at 0.
    {
        auto p = place(100, nullptr, 0, 30);
        assert(p.ok && !p.compact && p.offset == 0 && p.count == 0);
    }
    // A free gap before a live entry is reused without compaction.
    {
        Entry e[1] = {{30, 30, 0}};
        auto p = place(100, e, 1, 20);
        assert(p.ok && !p.compact && p.offset == 0 && p.count == 1);
    }
    // Fragmentation: live [10,30), [60,90); gaps 0..10 (10), 30..60 (30),
    // 90..100 (10); need 35 forces packing [10,30)->0..20, [60,90)->20..50
    // and placing the incoming entry at 50.
    {
        size_t budget = 100;
        std::vector<unsigned char> arena(budget, 0);
        Entry e[2] = {{10, 20, 0}, {60, 30, 1}};
        std::memset(arena.data() + 10, 1, 20);
        std::memset(arena.data() + 60, 2, 30);
        auto p = place(budget, e, 2, 35);
        assert(p.ok && p.compact && p.offset == 50 && p.count == 2);
        // Entries are returned sorted by old offset; pack in that order.
        assert(e[0].index == 0 && e[0].offset == 10 && e[1].index == 1 && e[1].offset == 60);
        size_t dest = 0;
        for (int i = 0; i < p.count; i++) {
            std::memmove(arena.data() + dest, arena.data() + e[i].offset, e[i].bytes);
            dest += e[i].bytes;
        }
        assert(dest == 50);
        assert(arena[0] == 1 && arena[19] == 1 && arena[20] == 2 && arena[49] == 2);
        std::memset(arena.data() + p.offset, 3, 35);
        assert(arena[50] == 3 && arena[84] == 3);
    }
    // Compaction plan sorts out-of-order descriptors by offset before packing.
    {
        size_t budget = 200;
        std::vector<Entry> e = {{120, 40, 2}, {20, 30, 0}, {70, 25, 1}};
        auto p = place(budget, e.data(), 3, 105);
        assert(p.ok && p.compact && p.offset == 95);
        assert(e[0].index == 0 && e[1].index == 1 && e[2].index == 2);
        assert(e[0].offset == 20 && e[1].offset == 70 && e[2].offset == 120);
    }
    // Repeated insert/evict with compaction: every live entry keeps its bytes
    // and no two live ranges overlap.
    {
        size_t budget = 128;
        std::vector<unsigned char> arena(budget, 0);
        std::vector<Entry> entries;
        const size_t needs[] = {30, 20, 25, 10, 40, 15, 7, 33, 11, 22};
        for (int round = 0; round < 10; round++) {
            size_t need = needs[round % 10];
            auto probe = place(budget, entries.data(), int(entries.size()), need);
            while (!probe.ok) {
                // Evict the oldest live entry (lowest index here).
                int victim = 0;
                for (int i = 1; i < int(entries.size()); i++)
                    if (entries[i].index < entries[victim].index)
                        victim = i;
                entries.erase(entries.begin() + victim);
                probe = place(budget, entries.data(), int(entries.size()), need);
            }
            if (probe.compact) {
                size_t dest = 0;
                for (int i = 0; i < probe.count; i++) {
                    auto &src = entries[i];
                    std::memmove(arena.data() + dest, arena.data() + src.offset, src.bytes);
                    src.offset = dest;
                    dest += src.bytes;
                }
            }
            std::memset(arena.data() + probe.offset, round + 1, need);
            entries.push_back({probe.offset, need, round});
            for (size_t i = 0; i < entries.size(); i++) {
                for (size_t k = 0; k < entries[i].bytes; k++)
                    assert(arena[entries[i].offset + k] == entries[i].index + 1);
                for (size_t j = i + 1; j < entries.size(); j++)
                    assert(!(entries[i].offset < entries[j].offset + entries[j].bytes &&
                             entries[j].offset < entries[i].offset + entries[i].bytes));
            }
        }
    }
    // Arbitrary entry counts and sizes (descriptor-free allocator): fill a
    // 4 MiB budget with 64 varied entries, leave holes, then place another big
    // entry after compaction.
    {
        const size_t budget = size_t(4) << 20;
        std::vector<unsigned char> arena(budget, 0);
        std::vector<Entry> entries;
        size_t cursor = 0;
        for (int i = 0; i < 64; i++) {
            size_t bytes = 4096 + size_t(i * 37 % 9000);
            if (cursor + bytes > budget - 65536)
                break;
            std::memset(arena.data() + cursor, i + 1, bytes);
            entries.push_back({cursor, bytes, i});
            cursor += bytes + 512; // leave gaps
        }
        assert(entries.size() == 64);
        // Evict a few interior entries to create fragmentation.
        entries.erase(entries.begin() + 20);
        entries.erase(entries.begin() + 5);
        size_t need = 30000;
        auto p = place(budget, entries.data(), int(entries.size()), need);
        assert(p.ok);
        size_t dest = 0;
        if (p.compact) {
            for (int i = 0; i < p.count; i++) {
                int idx = entries[i].index;
                size_t from = entries[i].offset;
                std::memmove(arena.data() + dest, arena.data() + from, entries[i].bytes);
                for (size_t k = 0; k < entries[i].bytes; k++)
                    assert(arena[dest + k] == idx + 1);
                dest += entries[i].bytes;
            }
            std::memset(arena.data() + p.offset, 99, need);
            assert(dest == p.offset);
        } else {
            std::memset(arena.data() + p.offset, 99, need);
        }
    }
    // Dynamic-size entries: a 32K snapshot (~443.5 MiB) fits a 512 MiB pool
    // (not capped at budget/8). Leading hole forces compaction preserving the
    // small entry; exact-budget placement succeeds, one byte less fails.
    {
        size_t budget = size_t(512) << 20;
        size_t big = snapshotBytes(32696);
        assert(big < budget && big > budget / 8);
        auto p = place(budget, nullptr, 0, big);
        assert(p.ok && !p.compact && p.offset == 0);

        size_t small = snapshotBytes(1683);
        size_t exactBudget = big + small;
        Entry live[1] = {{4096, small, 0}};
        std::vector<unsigned char> arena(exactBudget, 0);
        std::memset(arena.data() + 4096, 7, small);
        auto q = place(exactBudget, live, 1, big);
        assert(q.ok && q.compact && q.offset == small && q.count == 1);
        assert(live[0].index == 0 && live[0].offset == 4096);
        std::memmove(arena.data(), arena.data() + live[0].offset, small);
        std::memset(arena.data() + q.offset, 9, 64);
        assert(arena[0] == 7 && arena[small - 1] == 7 && arena[q.offset] == 9);
        // Exact budget boundary: big+small fits, big+small+1 does not.
        Entry exact[1] = {{0, small, 0}};
        assert(place(exactBudget, exact, 1, big).ok);
        Entry over[1] = {{0, small, 0}};
        assert(!place(exactBudget - 1, over, 1, big).ok);
        // A 512 MiB pool cannot fit the 32K snapshot next to a 1.7K snapshot.
        Entry full[1] = {{0, small, 0}};
        assert(!place(budget, full, 1, big).ok);
        // A single entry larger than the whole budget is rejected safely.
        Entry fullBig[1] = {{0, big, 0}};
        assert(!place(big, fullBig, 1, small).ok);
        assert(!place(budget, nullptr, 0, budget + 1).ok);
    }
    // Invalid input: overlap, overflow, zero need, zero bytes, negative count.
    {
        Entry bad[2] = {{0, 50, 0}, {40, 20, 1}};
        assert(!place(100, bad, 2, 10).ok);
        Entry over[1] = {{80, 30, 0}};
        assert(!place(100, over, 1, 10).ok);
        Entry ok[1] = {{0, 10, 0}};
        assert(!place(100, ok, 1, 91).ok);
        assert(!place(100, ok, 1, 0).ok);
        assert(!place(100, ok, 1, 101).ok);
        assert(!place(100, ok, -1, 10).ok);
        Entry zero[1] = {{0, 0, 0}};
        assert(!place(100, zero, 1, 10).ok);
        Entry overflow[1] = {{SIZE_MAX - 4, 10, 0}};
        assert(!place(100, overflow, 1, 10).ok);
    }
    puts("spill_pool OK");
    return 0;
}
