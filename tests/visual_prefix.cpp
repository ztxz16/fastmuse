// CPU-only behavioral model of the fastmuse visual prefix cache: real
// admission.h decisions, real Layout::reusable, real media_identity.h trails,
// mirroring Server::handle()/done() media-identity matching, chunk clamping,
// feature-offset continuation and victim selection.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "admission.h"
#include "layout.h"
#include "media_identity.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <vector>

using namespace fastmuse;
using namespace fastmuse::admission;
using namespace fastmuse::mediaid;

static constexpr int Batch = 2, Chunk = 2048, Context = 262144, Depth = 7;

// Build a digest from explicit pixel/geometry parameters so tests can vary one
// property (content, size, order) at a time.
static Digest digestOf(unsigned seed, int rows, int cols, bool video = false, int frames = 1) {
    std::vector<unsigned char> pixels(size_t(rows) * 28 * cols * 28 * 3 * 2);
    for (size_t i = 0; i < pixels.size(); i++)
        pixels[i] = (unsigned char)(seed * 31 + i * 7);
    PairHash pairs[8];
    int count = (frames + 1) / 2;
    assert(count <= 8);
    int h = rows * 28, w = cols * 28;
    for (int i = 0; i < count; i++) {
        pixels[(i * 17) % pixels.size()] ^= (unsigned char)(i + 1);
        pairs[i] = hashMediaPair(pixels.data(), h, w, 2);
    }
    int indices[16];
    for (int i = 0; i < frames; i++)
        indices[i] = i;
    return makeGroupDigest(video, rows, cols, frames, pairs, video ? indices : nullptr);
}

static Trail trailOf(std::initializer_list<Digest> groups, std::initializer_list<int> counts) {
    Trail t;
    t.clear();
    int end = 0;
    auto d = groups.begin();
    auto c = counts.begin();
    for (; d != groups.end() && c != counts.end(); ++d, ++c) {
        end += *c;
        t.add(*d, end);
    }
    return t;
}

struct Prompt {
    std::vector<int> tokens;
    Trail trail;
    int features = 0;
};

// Tokens: text ids (1000+i) with feature placeholders 200091 inserted for each
// patch in `featureRanges` (start token position, patch count). Group digests
// follow the same order; trail.featureEnd tracks cumulative patch counts.
static Prompt makePrompt(int textPrefix, const std::vector<std::pair<int, int>> &featureRanges,
                         const std::vector<Digest> &digests, int textSuffix) {
    std::vector<int> fpos; // token positions of feature placeholders
    int total = textPrefix;
    for (auto [at, patches] : featureRanges) {
        assert(at >= total);
        total = at;
        for (int j = 0; j < patches; j++)
            fpos.push_back(total++);
    }
    total += textSuffix;
    Prompt p;
    p.tokens.resize(total);
    int next = 0;
    for (int i = 0; i < total; i++)
        p.tokens[i] = 1000 + (i % 97);
    for (int pos : fpos)
        p.tokens[pos] = (pos % 2) ? 200091 : 200092;
    p.features = int(fpos.size());
    int end = 0;
    for (size_t g = 0; g < digests.size(); g++) {
        int patches = featureRanges[g].second;
        end += patches;
        p.trail.add(digests[g], end);
    }
    return p;
}

struct Model {
    struct Slot {
        std::vector<int> tokens;
        int retained = 0, exact = 0, logitsLen = 0;
        bool ready = false, visual = false;
        uint64_t stamp = 0;
        Trail trail;
    };
    struct Result {
        int slot = -1;
        bool full = false, cacheVisual = false;
        int cached = 0, featureStart = 0, copiedFeatures = 0;
        int mediaSlot = -1;
    };
    Layout layout{Batch, Context, Chunk, Depth, true};
    Slot slots[Batch];
    uint64_t clock = 0;

    SlotInfo info(int i) const {
        return {false, slots[i].ready, slots[i].retained, slots[i].logitsLen,
                slots[i].exact, slots[i].stamp, slots[i].visual};
    }
    Result begin(const Prompt &p, bool visual) {
        std::vector<SlotInfo> infos(Batch);
        for (int i = 0; i < Batch; i++)
            infos[i] = info(i);
        Result r;
        int slot = pickVictim(infos.data(), Batch);
        assert(slot >= 0);
        int mediaSlot = slot;
        r.slot = slot;
        r.mediaSlot = mediaSlot;
        r.cacheVisual = !visual || !p.trail.overflow;
        bool full = false;
        if (r.cacheVisual) {
            for (int i = 0; i < Batch && !full; i++) {
                auto c = info(i);
                if (c.busy || c.retained < int(p.tokens.size()) || !c.logitsReady ||
                    c.logitsLen != int(p.tokens.size()))
                    continue;
                int j = 0;
                while (j < int(p.tokens.size()) && slots[i].tokens[j] == p.tokens[j])
                    ++j;
                if (matchesPrefix(slots[i].trail, p.trail, p.features) &&
                    fullHit(c, int(p.tokens.size()), j, layout.reusable(c.retained, int(p.tokens.size())))) {
                    slot = i;
                    r.cached = int(p.tokens.size());
                    r.full = true;
                    full = true;
                }
            }
            if (!full) {
                for (int i = 0; i < Batch; i++) {
                    auto c = info(i);
                    if (c.busy)
                        continue;
                    int prompt = int(p.tokens.size());
                    int reuse = std::min(prompt - 1, c.retained);
                    int j = 0;
                    while (j < reuse && j < int(slots[i].tokens.size()) && slots[i].tokens[j] == p.tokens[j])
                        ++j;
                    int jj = partialBoundary(c, prompt, j, Chunk);
                    if (!layout.reusable(c.retained, jj))
                        jj = 0;
                    if (jj > 0) {
                        int f = countFeatureTokens(p.tokens.data(), jj);
                        int allowed = safeFeaturePrefix(slots[i].trail, p.trail, f);
                        if (allowed < f) {
                            int pos = featureTokenPosition(p.tokens.data(), jj, allowed);
                            jj = std::min(jj, (pos / Chunk) * Chunk);
                            if (!layout.reusable(c.retained, jj))
                                jj = 0;
                        }
                    }
                    if (preferPartial(c, jj, info(slot), r.cached)) {
                        slot = i;
                        r.cached = jj;
                    }
                }
            }
        }
        r.slot = slot;
        if (r.full)
            return r;
        r.featureStart = countFeatureTokens(p.tokens.data(), r.cached);
        if (visual && slot != mediaSlot && p.features > r.featureStart)
            r.copiedFeatures = p.features - r.featureStart;
        auto &s = slots[slot];
        s.tokens = p.tokens;
        s.retained = 0;
        s.ready = false;
        s.logitsLen = 0;
        s.exact = 0;
        s.visual = visual;
        if (visual)
            s.trail = p.trail;
        else
            s.trail.clear();
        return r;
    }
    // Mirrors done(): ready/logits/exact are set at prefill finish, retained at
    // completion. Visual identity-overflow requests expose nothing.
    void finish(const Result &r, const Prompt &p, int gen) {
        auto &s = slots[r.slot];
        bool cacheable = !r.cacheVisual ? false : true;
        if (!r.full && cacheable) {
            s.ready = true;
            s.logitsLen = int(p.tokens.size());
            s.exact = (int(p.tokens.size()) / Chunk) * Chunk;
        }
        s.retained = cacheable ? int(p.tokens.size()) + gen - 1 : 0;
        if (!cacheable) {
            s.ready = false;
            s.logitsLen = 0;
            s.exact = 0;
        }
        s.stamp = ++clock;
    }
};

static Prompt textPrompt(int n) {
    Prompt p;
    p.tokens.resize(n);
    for (int i = 0; i < n; i++)
        p.tokens[i] = 1000 + (i % 97);
    return p;
}

int main() {
    const Digest red = digestOf(1, 4, 2);
    const Digest blue = digestOf(2, 4, 2);
    const Digest redBig = digestOf(1, 4, 3);
    const Digest other = digestOf(9, 4, 2);

    // 1. Visual full hit with identical tokens + pixels + geometry.
    {
        Model m;
        auto p = makePrompt(200, {{200, 32}}, {red}, 100);
        auto r1 = m.begin(p, true);
        assert(r1.slot == 0 && !r1.full && r1.cached == 0);
        m.finish(r1, p, 1);
        assert(m.slots[0].ready && m.slots[0].retained == int(p.tokens.size()));
        auto r2 = m.begin(p, true);
        assert(r2.full && r2.cached == int(p.tokens.size()) && r2.slot == 0);
        puts("visual prefix: same prompt+image full hit OK");
    }

    // 2. Same token placeholders, different pixels/geometry: never full hit.
    {
        Model m;
        auto pRed = makePrompt(100, {{100, 20}}, {red}, 500);
        auto r1 = m.begin(pRed, true);
        m.finish(r1, pRed, 1);
        auto pBlue = makePrompt(100, {{100, 20}}, {blue}, 500);
        auto r2 = m.begin(pBlue, true);
        assert(!r2.full && r2.cached == 0); // image starts before first chunk
        auto pBig = makePrompt(100, {{100, 20}}, {redBig}, 500);
        auto r3 = m.begin(pBig, true);
        assert(!r3.full && r3.cached == 0);
        // Image placed before chunk boundary but prompt long enough for a chunk:
        // even a mismatching image still allows reuse of the text prefix before it.
        auto pRed2 = makePrompt(1000, {{1000, 20}}, {red}, 2500);
        auto rr1 = m.begin(pRed2, true);
        m.finish(rr1, pRed2, 1);
        auto pBlue2 = makePrompt(1000, {{1000, 20}}, {blue}, 2500);
        auto rr2 = m.begin(pBlue2, true);
        assert(!rr2.full && rr2.slot == 0);
        // First image starts at token 1000; a chunk boundary at 2048 would
        // include it, so the prefix clamps to 0.
        assert(rr2.cached == 0);
        puts("visual prefix: different image/size rejected (no token-only hit) OK");
    }

    // 3. Different image after a full text chunk: reuse the pre-image prefix.
    {
        Model m;
        auto pRed = makePrompt(2100, {{2100, 20}}, {red}, 300);
        auto r1 = m.begin(pRed, true);
        m.finish(r1, pRed, 1);
        auto pBlue = makePrompt(2100, {{2100, 20}}, {blue}, 300);
        auto r2 = m.begin(pBlue, true);
        assert(!r2.full && r2.cached == 2048);
        assert(r2.featureStart == 0);
        puts("visual prefix: wrong image reuses only pre-image chunk OK");
    }

    // 4. Same image, extended prompt: partial hit, global feature offset continues.
    {
        Model m;
        auto p1 = makePrompt(1900, {{2000, 100}}, {red}, 400); // patches 2000..2099
        auto r1 = m.begin(p1, true);
        assert(!r1.full);
        m.finish(r1, p1, 1);
        // Extend the prompt by text; chunk boundary at 2048 splits the image.
        Prompt p2 = p1;
        for (int i = 0; i < 100; i++)
            p2.tokens.push_back(2000 + i);
        auto r2 = m.begin(p2, true);
        assert(!r2.full);
        assert(r2.cached == 2048);
        assert(r2.featureStart == 48); // first 48 of 100 patches are in the cached chunk
        puts("visual prefix: extended same-image partial hit keeps feature offset OK");
    }

    // 5. Multi-image order and video frame identities are order/content sensitive.
    {
        Model m;
        auto p = makePrompt(100, {{100, 10}, {200, 12}}, {red, blue}, 500);
        auto r1 = m.begin(p, true);
        m.finish(r1, p, 1);
        auto swap = makePrompt(100, {{100, 12}, {200, 10}}, {blue, red}, 500);
        auto r2 = m.begin(swap, true);
        assert(!r2.full && r2.cached == 0);
        auto same = makePrompt(100, {{100, 10}, {200, 12}}, {red, blue}, 500);
        auto r3 = m.begin(same, true);
        assert(r3.full);
        const Digest v1 = digestOf(3, 4, 2, true, 3);
        const Digest v2 = digestOf(3, 4, 2, true, 5);
        assert(v1 != v2);
        Trail a = trailOf({v1}, {24});
        Trail b = trailOf({v2}, {24});
        assert(!matchesPrefix(a, b, 24));
        assert(matchesPrefix(a, a, 24));
        puts("visual prefix: multi-image order and video identity OK");
    }

    // 6. Visual slots are evicted before text prefixes on a cold miss; text
    // prefixes survive mixed text/image interleaving.
    {
        Model m;
        auto text = textPrompt(3000);
        auto rt = m.begin(text, false);
        m.finish(rt, text, 1);
        auto visual = makePrompt(500, {{500, 40}}, {red}, 300);
        auto rv = m.begin(visual, true);
        m.finish(rv, visual, 1);
        assert(m.slots[0].visual == false && m.slots[1].visual == true);
        int textRetained = m.slots[0].retained;
        auto cold = textPrompt(100);
        auto rc = m.begin(cold, false);
        // slot 0 holds the text prefix (tier 2); slot 1 holds a visual prefix
        // (tier 1), so the visual slot is overwritten despite longer retained.
        assert(rc.slot == 1 && !rc.full);
        assert(m.slots[0].retained == textRetained);
        puts("visual prefix: victim selection protects text prefixes OK");
    }

    // 7. Visual partial hit on a text slot whose prefix is reused: features must
    // be copied from the decode victim into the matched slot for the suffix.
    {
        Model m;
        auto text = textPrompt(3000);
        auto rt = m.begin(text, false);
        m.finish(rt, text, 1);
        auto visualOther = makePrompt(500, {{500, 40}}, {other}, 200);
        auto rv = m.begin(visualOther, true);
        m.finish(rv, visualOther, 1);
        assert(m.slots[0].visual == false && m.slots[1].visual == true);
        // New visual request shares the first 3000 text tokens of slot 0, then
        // appends an image. Victim starts as slot 1 (visual tier); cache search
        // selects slot 0's text prefix (2048 chunk).
        Prompt req;
        req.tokens = text.tokens;
        for (int i = 0; i < 60; i++)
            req.tokens.push_back(200091);
        for (int i = 0; i < 50; i++)
            req.tokens.push_back(3000 + i);
        req.features = 60;
        req.trail.add(red, 60);
        auto r = m.begin(req, true);
        assert(!r.full);
        assert(r.mediaSlot == 1 && r.slot == 0);
        assert(r.cached == 2048);
        assert(r.featureStart == 0);
        assert(r.copiedFeatures == 60);
        puts("visual prefix: suffix features copied to matched slot OK");
    }

    // 8. Identity overflow disables visual caching instead of risking a match.
    {
        Model m;
        auto p = makePrompt(200, {{200, 20}}, {red}, 100);
        p.trail.overflow = true;
        auto r1 = m.begin(p, true);
        assert(!r1.full && r1.cached == 0 && !r1.cacheVisual);
        m.finish(r1, p, 1);
        assert(m.slots[0].retained == 0 && !m.slots[0].ready);
        p.trail.overflow = false;
        auto r2 = m.begin(p, true);
        assert(!r2.full && r2.cached == 0);
        puts("visual prefix: identity overflow excluded from cache OK");
    }

    // 9. Pure text path is unchanged: full/partial hits and output metadata.
    {
        Model m;
        auto p = textPrompt(5000);
        auto r1 = m.begin(p, false);
        m.finish(r1, p, 1);
        auto r2 = m.begin(p, false);
        assert(r2.full && r2.slot == 0 && r2.cached == 5000);
        Prompt ext = p;
        for (int i = 0; i < 50; i++)
            ext.tokens.push_back(42);
        auto r3 = m.begin(ext, false);
        assert(!r3.full && r3.cached == 4096);
        puts("visual prefix: text cache path unchanged OK");
    }

    puts("visual_prefix OK");
    return 0;
}
