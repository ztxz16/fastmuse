#include <fastllm_runtime/paths.h>
#include <fastllm_runtime/host.h>
#include <fastllm_runtime/memory/budget.h>
#include "core.h"
#include "sampling.h"
#include "draft_width.h"
#include "tree.h"
#include "metadata.h"
#include "gguf.h"
#include "media_identity.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <chrono>
#include <atomic>
namespace fastmuse {
void *allocateCpu(size_t bytes) {
    void *ptr = flrt::host::allocate(bytes);
    if (ptr) flrt::host::distribute(ptr, bytes);
    return ptr;
}
void releaseCpu(void *ptr, size_t bytes) { flrt::host::release(ptr, bytes); }

void buildSamplingTables(float *caps, uint16_t *order) {
    for (unsigned i = 0; i < Bf16Values; i++) {
        uint32_t bits = i << 16;
        float value;
        memcpy(&value, &bits, sizeof(value));
        caps[i] = softcap(value);
    }
    // Enumerate non-NaN BF16 values from -inf to +inf. Assign the
    // same key to ties *after* the CPU's tanh. Key zero is padding.
    float prev = -INFINITY;
    unsigned key = 0;
    for (int i = 0x7f; i <= 0xff80; ++i) {
        unsigned bits = i < 0x8000 ? i ^ 0xffff : i ^ 0x8000;
        require(caps[bits] >= prev, "Non-monotone softcap");
        if (caps[bits] > prev)
            ++key;
        order[bits] = key;
        prev = caps[bits];
    }
}

using Clock = std::chrono::steady_clock;
struct Engine::Impl {
    Config config;
    Layout layout{config};
    Device d;
    Allocation weights, space, peerWeights, peerSpace;
    Device peer;
    // Repeated-image cache: vision features are deterministic for a given
    // pixel buffer and grid size, so a hit skips the whole vision tower.
    struct ImageCacheEntry {
        uint64_t hash[2] = {0, 0};
        int height = 0, width = 0, tokens = 0;
        uint64_t stamp = 0;
    };
    static constexpr int ImageCacheEntries = 2;
    ImageCacheEntry imageCache[ImageCacheEntries]{};
    std::vector<B> imageCacheData;
    int imageCacheTokens = 0;
    uint64_t imageCacheClock = 0;
    struct Host {
        Row *rows = nullptr;
        Result *results = nullptr;
        Result *choices = nullptr;
        Sampling *sampling = nullptr;
        Result *proposals = nullptr;
        int *indices = nullptr;
        B *logits = nullptr;
    } host;
    struct StepGraph {
        cudaGraphExec_t exec = nullptr;
        flrt::paths::Recipe paths{};
        bool replay(cudaStream_t stream) const {
            if (!exec)
                return false;
            GPU(cudaGraphLaunch(exec, stream));
            flrt::paths::replay(paths);
            return true;
        }
    };
    struct BatchPlan {
        DraftWidths widths{1, false};
        StepGraph graphs[DraftWidths::capacity]{}; // Index zero is ordinary decode.
        DraftWidths::Timings warmMs{};
        DraftHistory::Costs costs[2]{}; // Greedy and sampled steps have different costs.
    } plans[MaxBatch + 1]{};
    DraftHistory history[MaxBatch]{};
    const Result *forward(const Row *rows, int n, int count, float *logits, Sampling **sampling, bool prompt,
                          bool forcePrefill);
    bool ready = false, replayed = false;
    Result work[Vocab];
    static bool stochastic(int n, Sampling **s) {
        if (s)
            for (int i = 0; i < n; i++)
                if (s[i] && s[i]->temperature > 0.f)
                    return true;
        return false;
    }
    enum class Scores { Host, Shortlist, DeviceDraw };
    static bool wide(const Sampling &s) { return s.topK <= 0 || s.topK > SampleTop; }
    Scores fetchScores(int batch, int rows, Sampling **sampling, bool logits = false) {
        if (!logits && stochastic(batch, sampling)) {
            bool small = false;
            int width = rows / batch;
            for (int i = 0; i < batch; ++i) {
                auto *s = sampling[i];
                if (!s || s->temperature <= 0)
                    continue;
                if (wide(*s))
                    sampleGpu(d, i * width, width, *s,
                              width > 1 ? d.draft.candidates + i * (width - 1) * DraftTop : nullptr);
                else
                    small = true;
            }
            if (small) {
                shortlist(d, rows);
                GPU(cudaMemcpyAsync(host.choices, d.t.choices, size_t(rows) * SampleTop * sizeof(Result),
                                    cudaMemcpyDeviceToHost, d.stream));
            }
            return small ? Scores::Shortlist : Scores::DeviceDraw;
        }
        if (logits) {
            if (d.sent) {
                // Copy disjoint halves into the pinned buffer directly. The left
                // projection has a wider source pitch on Volta and Turing.
                constexpr size_t half = Vocab / 2 * sizeof(B);
                forkPeer(d);
                GPU(cudaMemcpy2DAsync(host.logits + Vocab / 2, 2 * half, peer.t.scores, half, half, rows,
                                      cudaMemcpyDeviceToHost, peer.stream));
                GPU(cudaSetDevice(d.device));
                GPU(cudaMemcpy2DAsync(host.logits, 2 * half, d.t.scores, ShardStride * sizeof(B), half, rows,
                                      cudaMemcpyDeviceToHost, d.stream));
                joinPeer(d);
                return Scores::Host;
            }
            GPU(cudaMemcpyAsync(host.logits, d.t.scores, size_t(rows) * Vocab * sizeof(B),
                                cudaMemcpyDeviceToHost, d.stream));
        }
        return Scores::Host;
    }
    static void validateSampler(const Sampling &s) {
        require(s.state && std::isfinite(s.temperature) && s.topP > 0 && s.topP <= 1, "Invalid sampler");
    }
    Result select(Sampling *s, int index, Scores source = Scores::Host) {
        if (!s || s->temperature <= 0.f)
            return host.results[index];
        validateSampler(*s);
        if (source != Scores::Host && wide(*s)) {
            // Ordinary GPU sampling consumes a single draw.
            nextDraw(s->state);
            return host.results[index];
        }
        if (source == Scores::Shortlist) {
            auto *choices = host.choices + index * SampleTop;
            std::copy_n(choices, s->topK, work);
            int id = sample(*s, work, s->topK);
            for (int j = 0; j < s->topK; ++j)
                if (choices[j].token == id)
                    return choices[j];
            require(false, "Invalid top-k result");
        }
        for (int j = 0; j < Vocab; j++)
            work[j] = {j, softcap(float(host.logits[size_t(index) * Vocab + j]))};
        int id = sample(*s, work, Vocab);
        return {id, softcap(float(host.logits[size_t(index) * Vocab + id]))};
    }
    void draft(int batch, int w) {
        propose(d, batch, w);
        target(d, batch * w, batch * w, {nullptr, nullptr, 0, w});
    }
    // Run once eagerly so lazy CUDA initialization is complete before capture.
    template <class Run> double warmStep(StepGraph *graph, Run run) {
        auto stream = d.stream;
        auto start = Clock::now();
        run();
        GPU(cudaStreamSynchronize(stream));
        if (!graph)
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        cudaGraph_t g = nullptr;
        GPU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        {
            flrt::paths::Capture capture(graph->paths);
            run();
        }
        GPU(cudaStreamEndCapture(stream, &g));
        GPU(cudaGraphInstantiate(&graph->exec, g, 0));
        GPU(cudaGraphDestroy(g));
        start = Clock::now();
        GPU(cudaGraphLaunch(graph->exec, stream));
        GPU(cudaStreamSynchronize(stream));
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    void prepareDraft(int n, int index, bool capture) {
        auto &plan = plans[n];
        const int width = plan.widths.rows[index];
        auto stream = d.stream;
        int total = n * width;
        for (int i = 0; i < n; i++)
            host.rows[i] = {200000, i, 0};
        for (int i = 0; i < total; i++)
            host.indices[i] = i;
        GPU(cudaMemcpyAsync(d.draft.anchors, host.rows, n * sizeof(Row), cudaMemcpyHostToDevice, stream));
        GPU(cudaMemcpyAsync(d.t.indices, host.indices, total * sizeof(int), cudaMemcpyHostToDevice, stream));
        plan.warmMs[index] = warmStep(capture ? &plan.graphs[index] : nullptr, [&] { draft(n, width); });
#if FASTMUSE_SM >= 80
        if (tree::enabled(d, width))
            tree::compact(d, {}, 1);
#endif
    }
    void planCache(Allocation &pool, Layer &l, int i, int channels) {
        l.cap = localLayer(i) ? layout.localKv : config.context;
        l.fp8 = config.fp8Kv && !localLayer(i);
        l.channels = channels;
        size_t elements = size_t(config.batch) * l.cap * channels;
        l.cache = pool.take<B>(elements * (l.fp8 ? 1 : 2));
    }
    static void planSampling(Allocation &pool, Workspace &a) {
        a.softcapTable = pool.take<float>(Bf16Values);
        a.cappedOrder = pool.take<uint16_t>(Bf16Values);
    }
    // QKV and attention finish before the MLP, so their buffers can share
    // its storage. The adapter also uses normal after the final normalization.
    static void planVisionTp(Vision &v, Allocation &pool, size_t n) {
        v.hidden = pool.take<B>(n * VisionWidth);
        v.normal = pool.take<B>(n * VisionWidth);
        v.mid = pool.take<B>(n * VisionMLP);
        v.packed = v.mid;
        v.att = v.mid ? v.mid + n * (3 * VisionWidth / 2) : nullptr;
    }
    void plan() {
        auto &c = config;
        auto &a = d.t;
        int m = layout.rows;
        size_t outputs = bucket(layout.outputs);
        if (c.media) {
            auto &v = d.vision;
            v.limit = c.media;
            int n = std::min(4096, c.media) * 4;
            // Large multi-image histories can exceed the device budget.
            // Reuse the mapped arena for cacheable projected features.
            const size_t elements = size_t(c.media) * c.batch * H;
            if (c.prefix) {
                space.mappedBytes = elements * sizeof(B);
                v.features = static_cast<B *>(space.mappedDevice);
            } else {
                v.features = space.take<B>(elements);
            }
            if (v.tp) {
                peer.vision.limit = v.limit;
                peer.vision.features = v.features;
            }
            if (!c.cpuVision) {
                v.pixels = space.take<uint8_t>(n * Patch);
                if (v.tp) {
                    planVisionTp(v, space, n);
                } else {
                    v.hidden = space.take<B>(n * VisionWidth);
                    v.normal = space.take<B>(n * VisionWidth);
                    v.packed = space.take<B>(n * 3 * VisionWidth);
                    v.att = space.take<B>(n * VisionWidth);
                    v.mid = space.take<B>(n * VisionMLP);
                }
            }
        }
        if (c.draft)
            draftPlan(d, space, layout);
        for (int i = 0; i < L; i++) {
            auto &l = d.model.layer[i];
            // Keep enough tail space for a whole chunk. Later positions in a
            // batched append must not overwrite the first query's window.
            int channels = d.sent ? KV / 2 : KV;
            planCache(space, l, i, channels);
        }
        if (d.splitStart && !stridedColumns(d))
            a.q = space.take<B>(m * F);
        a.hidden = space.take<B>(m * H);
        a.x = space.take<B>(m * H);
        const bool paired = pairedTarget(d);
        int packed = paired ? Packed / 2 : Packed, temporaryRows = m;
#ifdef FASTMUSE_SM75
        if (d.sent) {
            // Legacy fused prefill writes directly into mid. Paired INT4 and
            // GGUF paths keep full rows. Draft warmup still joins both QKV shards.
            if (!paired)
                temporaryRows = std::min(m, std::max(turingRowLimit(d), int(outputs)));
            packed = c.draft ? std::max(Packed / 2, DraftQKV) : Packed / 2;
        }
#endif
        a.packed = space.take<B>(m * packed);
        a.proj = space.take<B>(m * H);
        a.attention = space.take<B>(temporaryRows * Q);
#if FASTMUSE_SM == 75
        // Paired shards need the unfused GateUp buffer for short rows.
        if (paired || (!d.sent && (d.peer || !d.nvTarget || (c.draft && !d.nvDraft))))
#endif
            a.gateup = space.take<B>(temporaryRows * (paired ? F : 2 * F));
        a.mid = space.take<B>(m * F);
        a.selected = space.take<B>(outputs * H);
        a.scores = space.take<B>(outputs * (paired ? ShardStride : Vocab));
        a.partial = space.take<float>(size_t(std::max(m, 64)) * (32 * 130 + 2));
#ifndef FASTMUSE_SM75
        if (blockFp8(d)) {
            a.scales = space.take<float>(m * F / 128);
            a.quant = space.take<uint8_t>(m * F);
        }
#endif
        a.results = space.take<Result>(outputs);
        a.row = space.take<Row>(m);
        a.indices = space.take<int>(outputs);
        size_t blasBytes = BlasBytes;
#ifndef FASTMUSE_SM75
        if (d.gg.prefill || fp8Panel(d, m) || (d.nvTarget && m >= MmaPrefillMin))
            blasBytes = PanelBytes;
        // Eight KV partitions per head also cover verification above 16 slots.
        if (ampereFp8(d))
            blasBytes = std::max(blasBytes, verifyAttentionBytes(outputs));
#endif
        a.blasSpace = space.take<char>(blasBytes);
        if (!c.cpu) {
            a.choices = space.take<Result>(outputs * SampleTop);
            planSampling(space, a);
#ifdef FASTMUSE_SM75
            if (FASTMUSE_SM == 75 || d.gg.target != GGLayout::Native ||
                (c.draft && d.gg.draft == GGLayout::None))
                planTuring(d, space, layout, d.peer != nullptr, d.sent != nullptr, false);
#endif
        }
    }
    void initCpu(const GGFiles &files) {
        weights.cpu = space.cpu = true;
        cpuInit(config.threads);
        const auto t = Clock::now();
        load(config, files, d, weights, peerWeights);
        fprintf(stderr, "load_ms=%.2f weights_bytes=%zu host_nodes=%zu\n",
                std::chrono::duration<double, std::milli>(Clock::now() - t).count(),
                weights.used, flrt::host::topology().nodes.size());
        plan();
        space.reserve();
        plan();
        host.results = d.t.results;
        host.logits = d.t.scores;
        host.indices = d.t.indices;
        host.rows = d.t.row;
    }
    // Capability alone does not guarantee a usable mapping (for example,
    // when the process has already exhausted the device's peer slots).
    static bool enablePeer(int device, int other) {
        GPU(cudaSetDevice(device));
        int canAccess = 0;
        auto status = cudaDeviceCanAccessPeer(&canAccess, device, other);
        if (status == cudaSuccess) {
            if (!canAccess)
                return false;
            status = cudaDeviceEnablePeerAccess(other, 0);
        }
        switch (status) {
        case cudaSuccess:
            return true;
        case cudaErrorPeerAccessAlreadyEnabled:
            cudaGetLastError();
            return true;
        case cudaErrorPeerAccessUnsupported:
        case cudaErrorInvalidDevice: // Both device IDs have already been selected successfully.
        case cudaErrorTooManyPeers:
        case cudaErrorNotSupported:
        case cudaErrorNotPermitted:
            cudaGetLastError();
            return false;
        default:
            GPU(status);
            return false;
        }
    }
    void initPeer(const GGFiles &files) {
        int m = layout.rows;
        GPU(cudaSetDevice(config.peer));
        GPU(cudaStreamCreateWithFlags(&peer.stream, cudaStreamNonBlocking));
        peer.device = config.peer;
        peer.batch = config.batch;
        peer.gg.a8 = d.gg.a8;
        const bool canWrite = enablePeer(peer.device, d.device);
        const bool bidirectional = canWrite && enablePeer(d.device, peer.device);
        GPU(cudaSetDevice(peer.device));
#ifdef FASTMUSE_SM75
        const bool ggPair = FASTMUSE_SM == 75 && files.target && (!config.draft || files.assistant);
        const bool direct = bidirectional && (selectTuringTP(files, d.gg) || ggPair);
#else
        const bool direct = bidirectional;
#endif
        // Split only BF16 vision weights on a direct, bidirectional pair.
        const bool requested = visionTpRequested(std::getenv("FASTMUSE_VISION_TP"));
        d.vision.tp = peer.vision.tp = FASTMUSE_SM == 75 && requested && direct && config.media && !config.cpuVision &&
                                       !files.target && !files.projector && !d.fqTarget && !d.nvTarget;
        if (config.media && requested)
            fprintf(stderr, "vision_tp=%d direct=%d\n", int(d.vision.tp), int(direct));
        peer.gg.target = d.gg.target;
        peer.gg.draft = d.gg.draft;
#ifdef FASTMUSE_SM75
        createPlans(peer);
#else
        const bool panels = d.gg.prefill || fp8Panel(d, m) || (d.nvTarget && m >= MmaPrefillMin);
        if (panels || direct) {
            peer.gg.prefill = d.gg.prefill;
            createPlans(peer);
        }
#endif
        // An asymmetric link still supports the original column-only path.
        const bool strided = stridedColumns(d);
        const bool staged = !direct && !(canWrite && (FASTMUSE_SM >= 80 || strided));
        auto allocate = [&] {
#ifdef FASTMUSE_SM75
            peer.t.blasSpace = peerSpace.take<char>(BlasBytes);
#else
            if (panels || (direct && ampereFp8(d)))
                peer.t.blasSpace = peerSpace.take<char>(
                    std::max(panels ? PanelBytes : BlasBytes, verifyAttentionBytes(bucket(layout.outputs))));
            else if (direct || d.gg.target == GGLayout::Native || d.nvTarget || d.fqTarget)
                peer.t.blasSpace = peerSpace.take<char>(BlasBytes);
#endif
            peer.t.x = peerSpace.take<B>(
                m * (direct && (FASTMUSE_SM >= 80 || d.gg.target == GGLayout::Native) ? H : F));
            int projected = direct ? m * H : (!staged && strided ? 0 : m * F);
#if FASTMUSE_SM == 70
            if (direct)
                projected = std::max(projected, std::min(m, TuringSmallRows) * F);
#endif
            auto &a = peer.t;
            a.proj = projected ? peerSpace.take<B>(projected) : nullptr;
            if (direct) {
                a.mid = (FASTMUSE_SM >= 80 || d.fqTarget || d.gg.target == GGLayout::Native)
                            ? peerSpace.take<B>(m * F)
                            : a.x;
                peer.draft.capacity = layout.draftKv;
            }
#ifdef FASTMUSE_SM75
            if (FASTMUSE_SM == 75 || d.gg.target != GGLayout::Native)
                planTuring(peer, peerSpace, layout, true, direct, true);
#endif
            if (direct) {
                const size_t outputs = bucket(layout.outputs);
#ifdef FASTMUSE_SM75
                if (!d.fqTarget && d.gg.target != GGLayout::Native) {
                    a.packed = a.proj;
                    a.hidden = peerSpace.take<B>(std::min(m, directTileRows(d)) * H);
                } else
#endif
                {
                    a.hidden = peerSpace.take<B>(m * H);
                    a.selected = peerSpace.take<B>(outputs * H);
                    a.packed = peerSpace.take<B>(m * (Packed / 2));
                    a.gateup = peerSpace.take<B>(m * F);
                    a.attention = peerSpace.take<B>(m * Q);
                }
                a.partial = peerSpace.take<float>(size_t(std::max(m, 64)) * (16 * 130 + 1));
                a.row = peerSpace.take<Row>(m);
                a.scores = peerSpace.take<B>(outputs * (Vocab / 2));
                planSampling(peerSpace, a);
                for (int i = 0; i < L; ++i)
                    planCache(peerSpace, peer.model.layer[i], i, KV / 2);
                if (config.draft) {
                    for (auto &l : peer.draft.layers)
                        l.cache = peerSpace.take<B>(size_t(config.batch) * layout.draftKv * DraftKV);
                    peer.draft.features = peerSpace.take<B>(size_t(m) * DraftLayers * H);
                }
            }
#ifndef FASTMUSE_SM75
            if (blockFp8(d)) {
                a.quant = peerSpace.take<uint8_t>(m * F);
                a.scales = peerSpace.take<float>(m * F / 128);
            }
#endif
            if (peer.vision.tp)
                planVisionTp(peer.vision, peerSpace, std::min(MaxImageTokens, config.media) * 4);
        };
        allocate();
#if FASTMUSE_SM != 70
        size_t available, total;
        GPU(cudaMemGetInfo(&available, &total));
        require(peerSpace.used <= available, "Insufficient peer GPU memory. Reduce batch, context or chunk");
#endif
        peerSpace.reserve();
        allocate();
#ifdef FASTMUSE_SM75
        GPU(cudaMemsetAsync(peerSpace.ptr, 0, peerSpace.used, peer.stream));
#else
        // The last GEMM may read extra activation rows up to the next bucket.
        if (direct || panels) {
            GPU(cudaMemsetAsync(peerSpace.ptr, 0, peerSpace.used, peer.stream));
            GPU(cudaStreamSynchronize(peer.stream));
        }
#endif
        GPU(cudaEventCreateWithFlags(direct ? &d.received : &d.splitDone, cudaEventDisableTiming));
        GPU(cudaSetDevice(d.device));
        GPU(cudaEventCreateWithFlags(direct ? &d.sent : &d.splitStart, cudaEventDisableTiming));
        if (staged)
            GPU(cudaHostAlloc(reinterpret_cast<void **>(&d.stage), size_t(m) * F * sizeof(B),
                              cudaHostAllocPortable));
        if (!direct)
            fprintf(stderr, "TP2 column parallel, transport=%s, KV and draft on device %d\n",
                    staged ? "pinned host memory" : "one-way peer access", d.device);
        d.peer = &peer;
    }
    void init(const Config &c) {
        require(c.model && c.batch > 0 && c.batch <= MaxBatch && c.chunk >= 1 && c.chunk <= 8192 &&
                    c.context > 0 && c.context <= MaxContext && c.threads >= 1 && c.threads <= 64,
                "Invalid limits");
        require(!c.adaptiveDraft || c.draft, "Automatic lookahead requires --draft");
        require(!c.draft || (c.lookahead >= 1 && c.lookahead <= MaxLookahead && c.context >= 2),
                "Invalid draft settings");
        require(c.media >= 0 && c.media <= MaxMedia && c.imageTokens > 0 &&
                    c.imageTokens <= MaxImageTokens && !(c.cpu && c.media),
                "Invalid visual budget or device");
        require(c.peer < 0 || (c.peer != c.device && !c.cpu), "Invalid TP pair");
        require(!c.draft || !c.cpu, "DFlash2 requires CUDA");
        require(!c.fp8Kv || !c.cpu, "FP8 KV requires CUDA");
#if FASTMUSE_SM == 70
        require(!c.fp8Kv, "FP8 KV requires SM75 or newer");
#endif
        const GGFiles files(c);
        require(!c.cpuVision || (c.media > 0 && !c.cpu && !files.target && !files.projector),
                "--cpu-vision requires --media on a safetensors model without --mmproj");
#if !FASTMUSE_CPU_VISION
        require(!c.cpuVision, "Binary built without FASTMUSE_CPU_VISION");
#endif
        d.gg.a8 = c.ggufA8 && (files.target || files.assistant);
        if (files.target)
            d.gg.target = GGLayout::Native;
        if (files.assistant)
            d.gg.draft = GGLayout::Native;
        if (files.projector)
            d.gg.projector = GGLayout::Native;
        auto targetFormat = meta::Format::FP8, draftFormat = meta::Format::BF16;
        if (c.draft && !files.assistant)
            require(meta::validateConfig(c.draft, true, &draftFormat, &d.draft.logits) >= c.context,
                    "Context exceeds draft limit");
        if (!files.target)
            require(meta::validateConfig(c.model, false, &targetFormat) >= c.context,
                    "Context exceeds target limit");
        peer.fqTarget = d.fqTarget = targetFormat == meta::Format::FractionalQ4;
        peer.fqDraft = d.fqDraft = draftFormat == meta::Format::FractionalQ4;
        require(!d.fqTarget || (!c.cpu && !c.fp8Kv),
                "Muse INT4 requires CUDA inference with the trained global KV quantization");
        require(!d.fqDraft || d.fqTarget, "Muse INT4 assistant requires the INT4 target");
        require(!d.fqTarget || !c.draft || d.fqDraft, "Use the matching INT4 assistant with Muse INT4");
        bool w8a8 = targetFormat == meta::Format::W8A8;
        bool nvTarget = targetFormat == meta::Format::NVFP4, nvDraft = draftFormat == meta::Format::NVFP4;
        require(!nvTarget || !c.cpu, "NVFP4 requires CUDA inference");
        require(!nvDraft || (!files.target && !c.cpu), "NVFP4 assistant requires a CUDA safetensors target");
        peer.nvTarget = d.nvTarget = nvTarget;
        peer.nvDraft = d.nvDraft = nvDraft;
#ifdef FASTMUSE_SM75
        require(!w8a8 || c.peer >= 0, "W8A8 requires the SM75 TP2 backend");
        peer.w8a8 = d.w8a8 = w8a8;
#else
        require(!w8a8, "W8A8 requires the SM75 TP2 backend");
        if (files.target && std::min(c.chunk, c.batch * c.context) >= GGPrefillMin) {
            for (const auto &[name, t] : files.target->tensors) {
                if (name.starts_with("blk.") && gguf::format(t.type).block > 1) {
                    d.gg.prefill = true;
                    break;
                }
            }
        }
#endif
        config = c;
        layout = Layout(c);
        if (c.media > 0 && c.prefix) {
            imageCacheTokens = std::min(c.media, c.imageTokens);
            imageCacheData.resize(size_t(ImageCacheEntries) * imageCacheTokens * H);
        }
        d.batch = c.batch;
        d.device = c.device;
        if (c.cpu) {
            initCpu(files);
            return;
        }
        GPU(cudaSetDevice(c.device));
        GPU(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking));
        auto t = Clock::now();
        // Decide the physical layout before planning either rank's weights.
        if (c.peer >= 0)
            initPeer(files);
        load(c, files, d, weights, peerWeights);
        fprintf(stderr, "load_ms=%.2f weights_bytes=%zu\n",
                std::chrono::duration<double, std::milli>(Clock::now() - t).count(),
                weights.used + peerWeights.used);
        createPlans(d);
        plan();
        size_t free = 0, total = 0;
        GPU(cudaMemGetInfo(&free, &total));
        constexpr size_t reserve = 256u << 20;
        if (flrt::memory::DeviceBudget{free, reserve}.available() <= space.used)
            throw std::runtime_error("Insufficient GPU memory. Free " + std::to_string(free >> 20) +
                                     " MiB, workspace " + std::to_string(space.used >> 20) +
                                     " MiB plus 256 MiB reserve. Reduce batch, context or chunk");
        space.reserve();
        plan();
#ifdef FASTMUSE_SM75
        packTuring(d);
#endif
        GPU(cudaMemsetAsync(space.ptr, 0, space.used, d.stream));
        GPU(cudaMallocHost((void **)&host.choices, sizeof(Result) * SampleTop * layout.outputs));
        if (c.draft) {
            GPU(cudaMallocHost((void **)&host.sampling, sizeof(Sampling) * c.batch));
            GPU(cudaMallocHost((void **)&host.proposals, sizeof(Result) * DraftTop * layout.outputs));
        }
        std::vector<float> caps(Bf16Values);
        std::vector<uint16_t> order(Bf16Values);
        buildSamplingTables(caps.data(), order.data());
        auto upload = [&](Device &r) {
            GPU(cudaMemcpyAsync(r.t.cappedOrder, order.data(), order.size() * sizeof(uint16_t),
                                cudaMemcpyHostToDevice, r.stream));
            GPU(cudaMemcpyAsync(r.t.softcapTable, caps.data(), caps.size() * sizeof(float),
                                cudaMemcpyHostToDevice, r.stream));
        };
        upload(d);
        if (d.sent) {
            GPU(cudaSetDevice(peer.device));
            upload(peer);
            GPU(cudaStreamSynchronize(peer.stream));
            GPU(cudaSetDevice(d.device));
        }
        GPU(cudaStreamSynchronize(d.stream));
        GPU(cudaMallocHost((void **)&host.rows, sizeof(Row) * std::max(c.chunk, layout.outputs)));
        GPU(cudaMallocHost((void **)&host.indices, sizeof(int) * layout.outputs));
        GPU(cudaMallocHost((void **)&host.results, sizeof(Result) * layout.outputs));
        GPU(cudaMallocHost((void **)&host.logits, size_t(layout.outputs) * Vocab * sizeof(B)));
    }
    ~Impl() {
        if (config.cpu)
            return;
        if (peer.stream) {
            GPU(cudaSetDevice(peer.device));
            if (d.splitDone)
                cudaEventDestroy(d.splitDone);
            if (d.received)
                cudaEventDestroy(d.received);
            freePlans(peer);
            GPU(cudaStreamDestroy(peer.stream));
            GPU(cudaSetDevice(config.device));
        }
        if (d.sent)
            cudaEventDestroy(d.sent);
        if (d.splitStart)
            cudaEventDestroy(d.splitStart);
        if (d.stage)
            cudaFreeHost(d.stage);
        if (d.stream)
            cudaStreamSynchronize(d.stream);
        for (auto &plan : plans)
            for (auto &graph : plan.graphs)
                if (graph.exec)
                    cudaGraphExecDestroy(graph.exec);
        freePlans(d);
        if (d.stream)
            cudaStreamDestroy(d.stream);
        if (host.rows)
            cudaFreeHost(host.rows);
        if (host.indices)
            cudaFreeHost(host.indices);
        if (host.choices)
            cudaFreeHost(host.choices);
        if (host.sampling)
            cudaFreeHost(host.sampling);
        if (host.proposals)
            cudaFreeHost(host.proposals);
        if (host.results)
            cudaFreeHost(host.results);
        if (host.logits)
            cudaFreeHost(host.logits);
    }
    void send(int n, int count) {
        GPU(cudaMemcpyAsync(d.t.row, host.rows, n * sizeof(Row), cudaMemcpyHostToDevice, d.stream));
        if (count)
            GPU(cudaMemcpyAsync(d.t.indices, host.indices, count * sizeof(int), cudaMemcpyHostToDevice,
                                d.stream));
    }
    double prepare(int n, int count, bool capture) {
        for (int i = 0; i < n; i++)
            host.rows[i] = {200000, i % count, 0};
        for (int i = 0; i < count; i++)
            host.indices[i] = i;
        if (n != count)
            for (int i = 0; i < n; i++)
                host.rows[i] = {200000, i / config.context, i % config.context};
        send(n, count);
        const Row *prompt = n > count && n <= config.context ? host.rows : nullptr;
        return warmStep(capture ? &plans[n].graphs[0] : nullptr, [&] { target(d, n, count, {prompt}); });
    }
    // Snapshot layout for each rank: every target layer's K then V rows followed by every draft
    // layer's rows, where only rows < min(tokens, cap) are copied. Local and
    // draft caches hold the ring rows; global KV rows need the full prefix. No
    // arithmetic is shared with inference; these helpers only move bytes.
    template <class F>
    size_t eachPrefixSlice(int slot, int tokens, F &&f) const {
        size_t offset = 0;
        auto visit = [&](const Device &r, bool peerRank) {
            for (int i = 0; i < L; i++) {
                const auto &l = r.model.layer[i];
                if (!l.cache || l.channels <= 0 || l.cap <= 0)
                    continue;
                int rows = std::min(tokens, l.cap);
                if (rows <= 0)
                    continue;
                size_t elem = l.fp8 ? 1 : 2;
                size_t rowBytes = size_t(l.channels) * elem;
                size_t cacheBytes = size_t(config.batch) * l.cap * rowBytes;
                size_t slotOffset = size_t(slot) * l.cap * rowBytes;
                const char *base = reinterpret_cast<const char *>(l.cache);
                for (int kv = 0; kv < 2; kv++) {
                    size_t bytes = size_t(rows) * rowBytes;
                    f(offset, base + kv * cacheBytes + slotOffset, bytes, r);
                    offset += bytes;
                }
            }
            int width = (peerRank || d.sent) ? DraftKV : 2 * DraftKV;
            for (int i = 0; i < DraftLayers; i++) {
                const auto &l = r.draft.layers[i];
                if (!l.cache || r.draft.capacity <= 0)
                    continue;
                int rows = std::min(tokens, r.draft.capacity);
                if (rows <= 0)
                    continue;
                size_t rowBytes = size_t(width) * sizeof(B);
                size_t bytes = size_t(rows) * rowBytes;
                const char *src = reinterpret_cast<const char *>(l.cache) +
                                  size_t(slot) * r.draft.capacity * rowBytes;
                f(offset, src, bytes, r);
                offset += bytes;
            }
        };
        visit(d, false);
        if (d.sent)
            visit(peer, true);
        return offset;
    }
    size_t prefixBytes(int tokens) const {
        if (config.cpu || FASTMUSE_SM == 70 || tokens <= 0 || tokens > config.context)
            return 0;
        return eachPrefixSlice(0, tokens, [](size_t, const char *, size_t, const Device &) {});
    }
    bool prefixTransfer(int slot, int tokens, void *host, bool save) const {
        if (config.cpu || FASTMUSE_SM == 70 || !host || tokens <= 0 || tokens > config.context ||
            slot < 0 || slot >= config.batch)
            return false;
        bool ok = true;
        int current = -1;
        auto *base = static_cast<char *>(host);
        eachPrefixSlice(slot, tokens, [&](size_t offset, const char *src, size_t bytes, const Device &r) {
            if (!ok)
                return;
            if (current != r.device) {
                current = r.device;
                if (cudaSetDevice(current) != cudaSuccess) {
                    ok = false;
                    return;
                }
            }
            ok = (save ? cudaMemcpyAsync(base + offset, src, bytes, cudaMemcpyDeviceToHost, r.stream)
                       : cudaMemcpyAsync(const_cast<char *>(src), base + offset, bytes, cudaMemcpyHostToDevice,
                                         r.stream)) == cudaSuccess;
        });
        // Drain both streams even after a failed copy. The host block may be
        // recycled by the very next admission. Always return to the main rank.
        auto drain = [&](const Device &r) {
            if (cudaSetDevice(r.device) != cudaSuccess || cudaStreamSynchronize(r.stream) != cudaSuccess)
                ok = false;
        };
        if (d.sent)
            drain(peer);
        drain(d);
        if (!ok)
            cudaGetLastError();
        return ok;
    }
};
Engine::Engine(const Config &c) : p(std::make_unique<Impl>()) {
    p->init(c);
}
Engine::~Engine() = default;
bool Engine::lastGraphReplay() const {
    return p->replayed;
}
size_t Engine::bytes() const {
    return p->space.used + p->weights.used + p->peerSpace.used + p->peerWeights.used;
}
bool Engine::supportsVideo() const {
    return p->d.vision.limit > 0 && !p->d.vision.mergedPatch;
}
void Engine::image(int slot, int offset, const unsigned char *pair, int height, int width) {
    auto &s = *p;
    auto &v = s.d.vision;
    require(pair && slot >= 0 && slot < s.config.batch && offset >= 0 && offset < v.limit && height > 0 &&
                width > 0 && height % 28 == 0 && width % 28 == 0 &&
                int64_t(height / 28) * (width / 28) <= std::min(v.limit - offset, 4096),
            "Image exceeds feature budget");
    auto stream = s.d.stream;
    size_t bytes = size_t(height) * width * 3;
    require(!v.mergedPatch || !memcmp(pair, pair + bytes, bytes),
            "Merged GGUF projector supports still images only");
    const int tokens = (height / 28) * (width / 28);
    const bool cacheable = tokens <= s.imageCacheTokens && s.space.mappedHost;
    uint64_t hash[2]{};
    int hit = -1;
    if (cacheable) {
        auto mediaHash = mediaid::hashMediaPair(pair, height, width, v.mergedPatch ? 1 : 2);
        hash[0] = mediaHash.h0;
        hash[1] = mediaHash.h1;
        for (int i = 0; i < Engine::Impl::ImageCacheEntries; i++) {
            const auto &e = s.imageCache[i];
            if (e.tokens == tokens && e.height == height && e.width == width && e.hash[0] == hash[0] &&
                e.hash[1] == hash[1]) {
                hit = i;
                break;
            }
        }
    }
    const size_t featureOffset = (size_t(slot) * v.limit + offset) * H;
    if (hit >= 0) {
        const size_t cacheOffset = size_t(hit) * s.imageCacheTokens * H;
        std::memcpy(static_cast<char *>(s.space.mappedHost) + featureOffset * sizeof(B),
                    s.imageCacheData.data() + cacheOffset, size_t(tokens) * H * sizeof(B));
        s.imageCache[hit].stamp = ++s.imageCacheClock;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        GPU(cudaStreamSynchronize(stream));
        return;
    }
#if FASTMUSE_CPU_VISION
    if (s.config.cpuVision) {
        if (s.space.mappedHost) {
            cpuVisionCompute(pair, height, width,
                             reinterpret_cast<B *>(static_cast<char *>(s.space.mappedHost) + featureOffset * sizeof(B)));
            std::atomic_thread_fence(std::memory_order_seq_cst);
            GPU(cudaStreamSynchronize(stream));
        } else {
            cpuVisionEncode(s.d, slot, offset, pair, height, width);
        }
    } else {
#endif
        GPU(cudaMemcpyAsync(v.pixels, pair, v.mergedPatch ? bytes : bytes * 2, cudaMemcpyHostToDevice, stream));
        encodeFrame(s.d, slot, offset, height / 14, width / 14);
        GPU(cudaStreamSynchronize(stream));
#if FASTMUSE_CPU_VISION
    }
#endif
    if (cacheable) {
        int victim = 0;
        for (int i = 0; i < Engine::Impl::ImageCacheEntries; i++) {
            if (!s.imageCache[i].tokens) {
                victim = i;
                break;
            }
            if (s.imageCache[i].stamp < s.imageCache[victim].stamp)
                victim = i;
        }
        const size_t cacheOffset = size_t(victim) * s.imageCacheTokens * H;
        std::memcpy(s.imageCacheData.data() + cacheOffset,
                    static_cast<char *>(s.space.mappedHost) + featureOffset * sizeof(B),
                    size_t(tokens) * H * sizeof(B));
        s.imageCache[victim] = {{hash[0], hash[1]}, height, width, tokens, ++s.imageCacheClock};
    }
}
void Engine::copyMediaFeatures(int dstSlot, int srcSlot, int firstFeature, int count) {
    auto &s = *p;
    auto &v = s.d.vision;
    require(dstSlot >= 0 && dstSlot < s.config.batch && srcSlot >= 0 && srcSlot < s.config.batch &&
                firstFeature >= 0 && count >= 0 && firstFeature <= v.limit && count <= v.limit - firstFeature,
            "Image feature copy out of range");
    if (!count || dstSlot == srcSlot)
        return;
    require(v.features != nullptr, "Missing image feature buffer");
    const size_t row = size_t(H) * sizeof(B);
    const size_t dstOffset = (size_t(dstSlot) * size_t(v.limit) + size_t(firstFeature)) * row;
    const size_t srcOffset = (size_t(srcSlot) * size_t(v.limit) + size_t(firstFeature)) * row;
    if (s.space.mappedHost) {
        std::memcpy(static_cast<char *>(s.space.mappedHost) + dstOffset, static_cast<char *>(s.space.mappedHost) + srcOffset,
                    size_t(count) * row);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        GPU(cudaStreamSynchronize(s.d.stream));
        return;
    }
    B *dst = v.features + (size_t(dstSlot) * size_t(v.limit) + size_t(firstFeature)) * H;
    const B *src = v.features + (size_t(srcSlot) * size_t(v.limit) + size_t(firstFeature)) * H;
    GPU(cudaMemcpyAsync(dst, src, size_t(count) * row, cudaMemcpyDeviceToDevice, s.d.stream));
    GPU(cudaStreamSynchronize(s.d.stream));
}

void Engine::warm() {
    auto &s = *p;
    if (s.ready)
        return;
    require(!sealed(), "Cannot warm during inference");
    if (s.config.cpu) {
        s.ready = true;
        return;
    }
    if (s.config.media && !s.config.cpuVision) {
        encodeFrame(s.d, 0, 0, 2, 2);
        // Native GGUF selects different dot and tile kernels for the vision
        // blocks (4*M patches) and the projection after folding (M features).
        // Touch both before the allocation guard forbids lazy module loading.
        if (s.d.gg.projector == GGLayout::Native) {
            for (int features : {2, 3, 5, 8, 9, 33}) {
                if (features > s.d.vision.limit)
                    break;
                encodeFrame(s.d, 0, 0, 2, features * 2);
            }
        }
        GPU(cudaStreamSynchronize(s.d.stream));
    }
    warmDense(s.d, s.layout.rows, bucket(s.layout.outputs));
    // Host-staged transfers cannot participate in graph capture.
    const bool capture = s.config.graphs && !s.d.stage;
    shortlist(s.d, s.layout.outputs);
    // Touch the residual scan before sealing, even when the first wide
    // request arrives long after narrow/greedy graph warmup.
    if (s.config.draft && s.layout.outputs >= 2) {
        std::fill_n(s.host.proposals, DraftTop, Result{0, 1.f});
        GPU(cudaMemcpyAsync(s.d.draft.candidates, s.host.proposals, DraftTop * sizeof(Result),
                            cudaMemcpyHostToDevice, s.d.stream));
        sampleGpu(s.d, 0, 2, {1.f, .95f, 0, 123}, s.d.draft.candidates);
    } else {
        sampleGpu(s.d, 0, 1, {1.f, .95f, 0, 123});
    }
#ifdef FASTMUSE_SM75
    const bool allShapes = capture && tiledGraphs(s.d);
    auto captureRows = [&](int rows) { return capture && (allShapes || rows <= turingRowLimit(s.d)); };
#else
    constexpr bool allShapes = false;
    auto captureRows = [&](int) { return capture; };
#endif
    for (int n = 1; n <= s.config.batch; ++n) {
        auto &plan = s.plans[n];
        bool shortStep = FASTMUSE_SM >= 80 && n >= 8 && (s.d.gg.target == GGLayout::Native || s.d.nvTarget);
        plan.widths = DraftWidths(s.layout.width(n), s.config.adaptiveDraft, shortStep);
        if (!allShapes && n > 8 && (n & (n - 1)) && n != s.config.batch)
            continue;
        plan.warmMs[0] = s.prepare(n, n, captureRows(n));
        for (int i = 1; i < plan.widths.count; ++i)
            s.prepareDraft(n, i, captureRows(n * plan.widths.rows[i]));
    }
    // Above eight slots the width limit is constant. For an unwarmed batch
    // use the next larger batch's cost prior until a live timing is available.
    if (s.config.adaptiveDraft)
        for (int n = s.config.batch - 1; n > 8; --n)
            if (!s.plans[n].warmMs[0])
                s.plans[n].warmMs = s.plans[n + 1].warmMs;
    // CUDA may lazily load a kernel on its first launch. Exercise each
    // dispatch boundary, including small tail chunks and packed verification.
    int maxRows = std::min(std::max(s.config.chunk, s.layout.outputs), s.config.context * s.config.batch);
    auto warmRows = [&](int n) {
        if (n <= maxRows && !(n <= 8 && n <= s.config.batch))
            s.prepare(n, 1, false);
    };
    if (s.d.gg.target == GGLayout::Native)
        warmRows(33);
    if (s.d.fqTarget)
        warmRows(65);
#ifdef FASTMUSE_SM75
    if (turingRowLimit(s.d) > TuringSmallRows) {
        // Touch the additional projection tile shapes before sealing.
        warmRows(25);
        warmRows(33);
        warmRows(41);
        warmRows(turingRowLimit(s.d) + 1);
    }
    constexpr int prefillRows = Q8MmaMinRows;
#if FASTMUSE_SM == 75
    if (s.d.gg.target == GGLayout::Native) {
        // The normal attention and Q8 shapes warm aligned and partial
        // panels respectively. Smaller chunks can still have a tail.
        static_assert(GgPanelMin == AttentionPrefillMin && prefillRows % 128);
        if (maxRows < prefillRows)
            warmRows(GgPanelMin + 1);
        if (s.d.gg.a8)
            warmRows(GgIntMin);
    }
#endif
#else
    // A later layer can use a different quantization than the first one.
    const int prefillRows = s.d.gg.prefill ? GGPrefillMin : 192;
#ifdef FASTMUSE_PORTABLE
    // Short chunks can reach the 64-row portable FP8 tile without
    // reaching either of the larger prefill warmup shapes.
    if (blockFp8(s.d) && maxRows < prefillRows)
        warmRows(33);
#endif
    if (s.d.gg.prefill && maxRows < AttentionPrefillMin)
        warmRows(MmaPrefillMin);
    if (fp8Panel(s.d, maxRows))
        warmRows(LongPanelMin);
#if FASTMUSE_SM == 120
    if (blockFp8(s.d) && maxRows < prefillRows)
        warmRows(Fp8DownTile64Min);
#endif
#endif
    for (int n : {2, 3, 4, 5, 8, 9, 17, prefillRows, AttentionPrefillMin})
        warmRows(n);
    s.ready = true;
}
const Result *Engine::forward(const Row *rows, int n, int count, float *logits, Sampling **sampling,
                              bool forcePrefill) {
    return p->forward(rows, n, count, logits, sampling, true, forcePrefill);
}

void Engine::resetHistory(int slot) {
    if (p->config.adaptiveDraft && slot >= 0 && slot < MaxBatch)
        p->history[slot].reset();
}

size_t Engine::prefixSnapshotBytes(int tokens) const {
    return p->prefixBytes(tokens);
}

void *Engine::pinHost(size_t bytes) const {
    if (p->config.cpu || bytes == 0)
        return nullptr;
    void *host = nullptr;
    if (cudaHostAlloc(&host, bytes, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    return host;
}

void Engine::unpinHost(void *host) const {
    if (host && cudaFreeHost(host) != cudaSuccess)
        cudaGetLastError();
}

bool Engine::prefixSnapshotSave(int slot, int tokens, void *host) const {
    return p->prefixTransfer(slot, tokens, host, true);
}

bool Engine::prefixSnapshotLoad(int slot, int tokens, const void *host) const {
    return p->prefixTransfer(slot, tokens, const_cast<void *>(host), false);
}

const Result *Engine::Impl::forward(const Row *rows, int n, int count, float *logits, Sampling **sampling,
                                    bool prompt, bool forcePrefill) {
    auto &s = *this;
    require(s.ready && rows && n > 0 && n <= std::max(s.config.chunk, s.config.batch) && count >= 0 &&
                count <= s.config.batch && count <= n,
            "Invalid inference shape");
    int runs = 0;
    uint64_t slots = 0;
    for (int i = 0; i < n; i++) {
        Row r = rows[i];
        require(r.feature >= -1 && r.feature < s.config.media, "Invalid media feature");
        require(unsigned(r.slot) < unsigned(s.config.batch) && unsigned(r.id) < Vocab &&
                    unsigned(r.pos) < unsigned(s.config.context),
                "Invalid row");
        if (i && rows[i - 1].slot == r.slot)
            require(rows[i - 1].pos + 1 == r.pos, "Nonconsecutive positions");
        else {
            require(!(slots & (1ull << r.slot)), "Discontinuous slot");
            slots |= 1ull << r.slot;
        }
        s.host.rows[i] = r;
        if (i == n - 1 || rows[i + 1].slot != r.slot)
            s.host.indices[runs++] = i;
    }
    require(!count || count == runs, "One result is returned per slot");
    // A prompt can be a single uncached token. Ordinary decode steps retain their history.
    if (prompt && s.config.adaptiveDraft)
        for (int i = 0; i < runs; ++i)
            s.history[rows[s.host.indices[i]].slot].reset();
    if (s.config.cpu) {
        cpuTarget(s.d, rows, n, s.host.indices, count, s.host.results, s.host.logits, logits);
        if (sampling)
            for (int i = 0; i < count; i++)
                s.host.results[i] = s.select(sampling[i], i);
        return s.host.results;
    }
    s.send(n, count);
    auto stream = s.d.stream;
    s.replayed = !forcePrefill && n == count && s.plans[n].graphs[0].replay(stream);
    if (!s.replayed) {
        AttentionBatch batch{(n > count || forcePrefill) ? s.host.rows : nullptr, s.host.indices, runs};
        // Prefix reuse can restart inside the prompt. Keep all draft rows in
        // that mode, and use the untrimmed path for full-cache comparisons.
        batch.trimDraft = s.d.fqDraft && s.config.window && !s.config.prefix && n > Window;
        target(s.d, n, count, batch, forcePrefill);
    }
    auto source = s.fetchScores(count, count, sampling, logits != nullptr);
    if (count)
        GPU(cudaMemcpyAsync(s.host.results, s.d.t.results, count * sizeof(Result), cudaMemcpyDeviceToHost,
                            stream));
    GPU(cudaStreamSynchronize(stream));
    if (sampling)
        for (int i = 0; i < count; i++)
            s.host.results[i] = s.select(sampling[i], i, source);
    if (logits)
        for (int i = 0; i < count * Vocab; i++)
            logits[i] = softcap(float(s.host.logits[i]));
    return s.host.results;
}

int Engine::step(const Row *anchors, int batch, Step *output, Sampling **sampling) {
    auto &s = *p;
    require(s.ready && anchors && output && batch >= 1 && batch <= s.config.batch, "Invalid batch");
    int remaining = s.config.context;
    uint64_t slots = 0;
    for (int i = 0; i < batch; i++) {
        auto a = anchors[i];
        require(unsigned(a.slot) < unsigned(s.config.batch) && unsigned(a.id) < Vocab && a.feature >= -1 &&
                    a.feature < s.config.media && unsigned(a.pos) < unsigned(s.config.context) &&
                    !(slots & (1ull << a.slot)),
                "Invalid anchor");
        slots |= 1ull << a.slot;
        remaining = std::min(remaining, s.config.context - a.pos);
    }
    const bool random = Impl::stochastic(batch, sampling);
    auto &plan = s.plans[batch];
    const auto &widths = plan.widths;
    int index = widths.fitting(remaining);
    DraftHistory::Costs *costs = nullptr;
    Clock::time_point start;
    if (s.config.adaptiveDraft && index) {
        costs = &plan.costs[random];
        // A full first tree also measures which branches smaller trees lose.
        if (random || batch != 1 || s.history[anchors[0].slot].round ||
            !tree::enabled(s.d, widths.rows[index]))
            index = DraftHistory::choose(widths, index, plan.warmMs, *costs, s.history, anchors, batch);
        start = Clock::now();
    }
    const int width = widths.rows[index];
    auto observe = [&] {
        if (!costs)
            return;
        costs->observe(widths, index, output, batch,
                       std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        for (int i = 0; i < batch; ++i)
            s.history[anchors[i].slot].observe(width, output[i]);
    };
    if (width == 1) {
        auto *values = s.forward(anchors, batch, batch, nullptr, sampling, false, false);
        for (int i = 0; i < batch; i++)
            output[i] = {{values[i].token}, 1};
        observe();
        return 1;
    }
    int m = width * batch;
    auto stream = s.d.stream;
    // Pass per-lane settings as data, so a captured graph can switch between
    // greedy and sampled requests, including a mixed batch or a reused slot.
    for (int i = 0; i < batch; ++i) {
        auto &spec = s.host.sampling[i];
        spec = sampling && sampling[i] ? *sampling[i] : Sampling{};
        if (spec.temperature > 0)
            Impl::validateSampler(spec);
    }
    GPU(cudaMemcpyAsync(s.d.draft.sampling, s.host.sampling, batch * sizeof(Sampling),
                        cudaMemcpyHostToDevice, stream));
    std::copy_n(anchors, batch, s.host.rows);
    for (int i = 0; i < m; i++)
        s.host.indices[i] = i;
    GPU(cudaMemcpyAsync(s.d.draft.anchors, s.host.rows, batch * sizeof(Row), cudaMemcpyHostToDevice, stream));
    GPU(cudaMemcpyAsync(s.d.t.indices, s.host.indices, m * sizeof(int), cudaMemcpyHostToDevice, stream));
    s.replayed = plan.graphs[index].replay(stream);
    if (!s.replayed)
        s.draft(batch, width);
    flrt::paths::verification(m, s.replayed);
    auto source = s.fetchScores(batch, m, sampling);
    if (source == Impl::Scores::Shortlist)
        GPU(cudaMemcpyAsync(s.host.proposals, s.d.draft.candidates,
                            size_t(batch) * (width - 1) * DraftTop * sizeof(Result),
                            cudaMemcpyDeviceToHost, stream));
    GPU(cudaMemcpyAsync(s.host.rows, s.d.t.row, m * sizeof(Row), cudaMemcpyDeviceToHost, stream));
    GPU(cudaMemcpyAsync(s.host.results, s.d.t.results, m * sizeof(Result), cudaMemcpyDeviceToHost, stream));
    GPU(cudaStreamSynchronize(stream));
    const bool branching = tree::enabled(s.d, width);
    tree::Moves moves{};
    int count = 0;
    for (int i = 0; i < batch; ++i) {
        const Row *nodes = s.host.rows + i * width;
        auto &o = output[i];
        auto *spec = sampling ? sampling[i] : nullptr;
        if (spec && spec->temperature > 0) {
            o.count = 0;
            const bool wide = Impl::wide(*spec);
            const auto *proposals = s.host.proposals + i * (width - 1) * DraftTop;
            for (int j = 0; j < width; ++j) {
                const int row = i * width + j;
                const bool bonus = j + 1 == width;
                const int proposed = bonus ? -1 : nodes[j + 1].id;
                int token;
                if (wide) {
                    token = s.host.results[row].token;
                } else {
                    auto *choices = s.host.choices + row * SampleTop;
                    const Result *q = bonus ? nullptr : proposals + j * DraftTop;
                    token = sample(*spec, choices, spec->topK, proposed, q);
                }
                o.ids[o.count++] = token;
                if (token != proposed)
                    break;
            }
            if (wide) {
                // Rejected and fully accepted chains both end with a fresh draw.
                for (int j = 0; j < std::min(o.count, width - 1); ++j)
                    acceptanceDraw(spec->state);
                nextDraw(spec->state);
            }
            continue;
        }
        int leaf = tree::verify(nodes, width, branching, o,
                                [&](int j) { return s.host.results[i * width + j].token; });
        if (!branching)
            continue;
        unsigned path = tree::path(nodes[leaf]);
        if (costs && batch == 1)
            s.history[anchors[i].slot].observePath(widths, index, path);
        if (leaf != o.count - 1)
            moves.seq[count++] = {nodes->slot, nodes->pos, o.count - 1, path};
    }
#if FASTMUSE_SM >= 80
    if (count)
        tree::compact(s.d, moves, count);
#endif
    observe();
    return width;
}
} // namespace fastmuse
