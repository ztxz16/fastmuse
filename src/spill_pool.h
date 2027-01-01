#pragma once
#include <cstddef>

namespace fastmuse::spillpool {
// Allocation-free byte-arena placement for host-backed prefix snapshots.
// Request handling runs after the allocation guard is sealed, so every helper
// here uses only caller-provided storage on the stack or in Server.
//
// The cache entry count is bounded by the byte budget, not by a fixed row
// count: capacity() derives how many entries can fit from the smallest
// possible entry, and place() accepts any number of live entries through the
// caller-supplied Entry buffer. The caller owns the pool bytes and performs
// the compaction memmoves implied by Placement.

struct Entry {
    size_t offset = 0;
    size_t bytes = 0;
    int index = -1;
};

struct Placement {
    bool ok = false;
    bool compact = false;
    size_t offset = 0; // first usable byte for the incoming entry when ok
    int count = 0;     // live entries sorted by ascending offset in `entries`
};

// Maximum number of live entries whose smallest possible allocation fits in
// `budget`. A zero or overflowing minimum size disables the cache.
inline size_t capacity(size_t budget, size_t minEntryBytes) {
    if (budget == 0 || minEntryBytes == 0)
        return 0;
    return budget / minEntryBytes;
}

// Validate live entries, sort them by ascending offset in place, then find the
// first gap that can hold `need` bytes. If no gap is large enough but the packed
// total fits, return a compaction plan: on return `entries[0..count)` is in
// ascending old-offset order, and the caller packs each entry from byte zero in
// that order, placing the incoming entry at `result.offset` (the packed end).
// `need` may be as large as `budget`; entries are not capped to budget/8.
// `entries` must hold at least `count` elements (caller allocates it before
// seal). Request paths only read/write this array and the byte pool.
inline Placement place(size_t budget, Entry *entries, int count, size_t need) {
    Placement result;
    if (need == 0 || need > budget || count < 0)
        return result;
    if (count > 0 && !entries)
        return result;
    for (int i = 0; i < count; i++) {
        const Entry &e = entries[i];
        if (e.bytes == 0 || e.offset > budget || e.bytes > budget - e.offset)
            return result;
    }
    // In-place heap sort by old offset (O(n log n), no extra storage).
    auto sift = [&](int root, int end) {
        for (;;) {
            int child = root * 2 + 1;
            if (child >= end)
                break;
            if (child + 1 < end && entries[child].offset < entries[child + 1].offset)
                ++child;
            if (entries[root].offset >= entries[child].offset)
                break;
            Entry tmp = entries[root];
            entries[root] = entries[child];
            entries[child] = tmp;
            root = child;
        }
    };
    for (int i = count / 2 - 1; i >= 0; --i)
        sift(i, count);
    for (int end = count - 1; end > 0; --end) {
        Entry tmp = entries[0];
        entries[0] = entries[end];
        entries[end] = tmp;
        sift(0, end);
    }
    for (int i = 1; i < count; i++)
        if (entries[i - 1].offset + entries[i - 1].bytes > entries[i].offset)
            return result;
    result.count = count;
    size_t cursor = 0;
    for (int i = 0; i < count; i++) {
        if (entries[i].offset > cursor) {
            size_t gap = entries[i].offset - cursor;
            if (gap >= need) {
                result.ok = true;
                result.offset = cursor;
                return result;
            }
        }
        if (entries[i].offset + entries[i].bytes > cursor)
            cursor = entries[i].offset + entries[i].bytes;
    }
    if (budget - cursor >= need) {
        result.ok = true;
        result.offset = cursor;
        return result;
    }
    size_t total = 0;
    for (int i = 0; i < count; i++) {
        if (entries[i].bytes > budget - total)
            return result;
        total += entries[i].bytes;
    }
    if (need > budget - total)
        return result;
    result.ok = true;
    result.compact = true;
    result.offset = total;
    return result;
}
} // namespace fastmuse::spillpool
