#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
namespace fastmuse {
constexpr int Vocab = 202048, MaxBatch = 64, MaxContext = 1 << 20, MaxLookahead = 15;
constexpr int MaxImageTokens = 4096;
constexpr int MaxMedia = 131072;
struct Config {
    const char *model = nullptr;
    const char *draft = nullptr;
    int batch = 1, context = 8192, chunk = 1024, threads = 16, device = 0;
    int lookahead = 7;
    int peer = -1, media = 0, imageTokens = MaxImageTokens;
    bool window = true, graphs = true, cpu = false, prefix = false;
    const char *mmproj = nullptr;
    bool adaptiveDraft = false; // Treat lookahead as a cap. Requires a draft.
    bool fp8Kv = false; // E4M3 storage for the target's full-attention layers only.
    bool hostEmbedding = false; // Keep single-GPU GGUF input embeddings in mapped host memory.
    bool hostDraft = false; // Offload large GGUF draft projections to pinned memory.
    bool ggufA8 = true; // Allow INT8 inputs for eligible CUDA GGUF projections (target or draft).
    bool cpuVision = false; // Run safetensors vision tower on CPU and copy features to GPU.
    int cpuVisionThreads = 24;
    int cpuVisionNuma = 0;
    const char *cpuVisionCpus = nullptr; // Explicit CPU list; otherwise derive from cpuVisionNuma or leave unbound.
    // Server budget in MiB for pinned KV snapshots, token IDs and logits.
    // Zero disables host snapshots. The CLI resolves the automatic budget.
    uint64_t cacheRamMiB = 0;
};
struct Row {
    int id, slot, pos, feature = -1;
};
struct Sampling {
    float temperature = 0.f, topP = 1.f;
    int topK = 0;
    uint64_t state = 12345;
};
struct ChatDefaults {
    Sampling sampling{1.f, .95f, 64};
    bool glimmer15 = false;
};
struct Step {
    int ids[MaxLookahead + 1]{};
    int count = 0;
};
struct Result {
    int token;
    float score; // Soft-capped logit of token, before temperature and truncation.
};
bool sealed();
void seal();
void unseal();

// One Engine owns one CUDA stream. An application batches independent sessions
// by submitting contiguous runs of Row records with their own slot and position.
class Engine {
  public:
    explicit Engine(const Config &);
    ~Engine();
    Engine(const Engine &) = delete;
    void warm();
    const Result *forward(const Row *rows, int count, int outputs, float *logits = nullptr,
                          Sampling **sampling = nullptr, bool forcePrefill = false);
    // Reset speculative draft history for one slot (used when a cached-prefill
    // request skips forward).
    void resetHistory(int slot);
    // Text snapshots contain committed KV on all ranks, followed by the draft KV.
    // Save and load require a pinned buffer of at least prefixSnapshotBytes(tokens) bytes.
    size_t prefixSnapshotBytes(int tokens) const;
    void *pinHost(size_t bytes) const;
    void unpinHost(void *host) const;
    bool prefixSnapshotSave(int slot, int tokens, void *host) const;
    bool prefixSnapshotLoad(int slot, int tokens, const void *host) const;
    // One previously emitted token (anchor) per slot. The caller advances
    // each cursor by its own Step::count and may independently stop any slot.
    // Returns the chosen width including the anchor (1 for ordinary decode).
    int step(const Row *anchors, int batch, Step *out, Sampling **sampling = nullptr);
    // Two interleaved RGB24 frames resized to a multiple of 28. The
    // projected features remain in this slot until its prompt is consumed.
    void image(int slot, int offset, const unsigned char *pair, int height, int width);
    // Copy projected image features for global feature indices
    // [firstFeature, firstFeature+count) between slot feature buffers. Used
    // when a visual prefix request hits a different slot than the one its
    // images were decoded into; KV/cache metadata is not modified.
    void copyMediaFeatures(int dstSlot, int srcSlot, int firstFeature, int count);
    // Whether the latest forward or step used a whole-step CUDA graph.
    bool lastGraphReplay() const;
    bool supportsVideo() const;
    size_t bytes() const;
    struct Impl;

  private:
    std::unique_ptr<Impl> p;
};
class Tokenizer {
  public:
    explicit Tokenizer(const char *model);
    ~Tokenizer();
    ChatDefaults chatDefaults() const;
    int encode(std::string_view text, int *out, int capacity, bool specials = false) const;
    std::string_view piece(int token) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> p;
};
} // namespace fastmuse
