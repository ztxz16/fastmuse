#pragma once
#include <set>
#include "layout.h"
#include "draft_logits.h"
#include "gguf.h"
#include <cuda_runtime_api.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <vector>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
namespace fastmuse {
using B = __nv_bfloat16;
inline void check(cudaError_t e, const char *expr, int line) {
    if (e == cudaSuccess)
        return;
    fprintf(stderr, "%s (%d): %s\n", expr, line, cudaGetErrorString(e));
    std::abort();
}
inline void check(cublasStatus_t e, const char *expr, int line) {
    if (e == CUBLAS_STATUS_SUCCESS)
        return;
    fprintf(stderr, "%s (%d): cublas error %d\n", expr, line, int(e));
    std::abort();
}
#define GPU(x) ::fastmuse::check((x), #x, __LINE__)
inline void require(bool ok, const char *msg) {
    if (!ok) {
        if (sealed()) {
            fprintf(stderr, "fastmuse: %s\n", msg);
            std::abort();
        }
        throw std::runtime_error(msg);
    }
}
// Q8_0 on Turing. A tile contains 16 rows of one 32-column group.
// Each half warp can read a contiguous sequence of signed bytes.
struct alignas(16) Q8Tile {
    int8_t q[16][32];
    uint16_t d[16];
};
static_assert(sizeof(Q8Tile) == 16 * 34);
#if FASTMUSE_SM == 70
struct NVFP4Mat {
    uint8_t *w = nullptr, *s = nullptr;
    uint8_t *other = nullptr, *otherS = nullptr;
    float scale2 = 0.f;
    int n = 0, k = 0;
};
#endif
// Groups of 16 E2M1 codes retain their original E4M3 scale byte.
// Repack the codes and scales once into the final row tiles, including the vocabulary.
struct alignas(16) NvTile {
    uint8_t q[16][16], scale[16][2];
};
static_assert(sizeof(NvTile) == 288);
// One 16-row group. Each warp reads both 8-row halves in MMA operand order.
struct alignas(16) FqTile {
    uint2 q[8][32];
    uint32_t params[16]; // FP16 scale and fractional offset, without rounding
};
static_assert(sizeof(FqTile) == 16 * (128 + 4));
struct Matrix {
    uint8_t *w = nullptr;
    float *s = nullptr;
    int n = 0, k = 0;
    uint8_t *other = nullptr;
    float *otherScales = nullptr;
#if FASTMUSE_SM == 70
    uint8_t *s4 = nullptr, *otherS4 = nullptr;
    float scale2 = 0.f;
    NVFP4Mat volta() const { return {w, s4, other, otherS4, scale2, n, k}; }
#endif
};
struct Layer {
    Matrix qkv, o, gateup, down;
    float *pre, *post, *ff, *out;
    B *cache;
    int cap;
    int channels = 0; // KV channels stored per token on this rank (for snapshots)
    bool fp8 = false;
};
struct DraftLayer {
    B *otherGate = nullptr, *otherDown = nullptr;
    B *otherKernel[2]{}, *otherQkv = nullptr, *otherO = nullptr;
    // Head-sharded TP puts half of Q, K, and V on each rank.
    // Set explicitly for packed GGUF and NVFP4 shards, whose row stride is not H BF16 values.
    B *packedKv = nullptr, *packedPeerKv = nullptr;
    B *kv() const { return packedKv ? packedKv : qkv + (otherQkv ? Q / 2 : Q) * H; }
    B *otherKv() const { return packedPeerKv ? packedPeerKv : otherQkv + (Q / 2) * H; }
    B *pre, *post, *kernel[2], *base[2], *qkv, *qnorm, *knorm, *o, *gateup, *down, *cache;
#if FASTMUSE_SM == 70
    NVFP4Mat qkv4, o4, gateup4, down4;
    uint8_t *kv4W() const { return qkv4.w + size_t(qkv4.other ? Q / 2 : Q) * (H / 2); }
    uint8_t *kv4S() const { return qkv4.s + size_t(qkv4.other ? Q / 2 : Q) * (H / 16); }
    uint8_t *otherKv4W() const { return qkv4.other + size_t(Q / 2) * (H / 2); }
    uint8_t *otherKv4S() const { return qkv4.otherS + size_t(Q / 2) * (H / 16); }
#endif
};
struct Draft {
    DraftLayer layers[DraftLayers]{};
    B *otherFc = nullptr;
    B *fc = nullptr, *norm, *hiddenNorm, *selector, *pred, *succ;
#if FASTMUSE_SM == 70
    NVFP4Mat fc4;
    bool loaded() const { return fc || fc4.w; }
#else
    bool loaded() const { return fc != nullptr; }
#endif
    B *features, *dynamic, *projection;
    gguf::Type codeType = gguf::BF16;
    DraftLogits logits;
    int capacity = 0;
    Row *anchors;
    Sampling *sampling;
    Result *candidates, *tiles;
};
// Checkpoint-order vision weights, expanded one projection at a time.
struct VisionProjection {
    enum Kind { Affine4, Symmetric8, NVFP4, MXFP8 } kind;
    const uint8_t *data, *scales, *minimum;
    float factor;
};
struct VisionLayer {
    VisionProjection packed[6]{}; // Q, K, V, output, up, down
    B *norm[2], *shift[2], *weight[4], *bias[4];
};
struct Vision {
    // Matrix-intra two-card tensor parallel for the BF16 safetensors vision
    // tower (SM75). Each rank keeps local weight shards and its own workspace;
    // the adapter stays in one full copy on the peer rank.
    bool tp = false;
    bool mergedPatch = false, ijPositions = false;
    VisionLayer layer[VisionDepth]{};
    B *embedding, *pos, *pre, *preBias, *post, *postBias, *fc1, *fc2, *project;
    B *hidden, *normal, *packed, *att, *mid, *features;
    uint8_t *pixels;
    int limit = 0;
};
struct Model {
    Layer layer[L]{};
    B *embed = nullptr, *otherEmbed = nullptr, *head = nullptr, *otherHead = nullptr;
#if FASTMUSE_SM == 70
    NVFP4Mat embed4, head4;
#endif
    float *norm = nullptr;
};
constexpr int SampleTop = 64;
constexpr int Bf16Values = 1 << 16;
// Volta and Turing projections write the left half at full vocabulary stride.
constexpr int ShardStride = FASTMUSE_SM >= 80 ? Vocab / 2 : Vocab;
struct Workspace {
    B *hidden, *x, *packed, *q, *proj, *attention, *gateup, *mid, *selected, *scores;
    float *partial, *scales;
    uint8_t *quant;
    Result *results;
    Result *choices;
    float *softcapTable;
    uint16_t *cappedOrder;
    Row *row;
    int *indices;
    void *blasSpace;
};
#if FASTMUSE_SM == 75
constexpr int GgPanelMin = 128, GgIntMin = 512;
// Spacing of affine offsets, independent of the signed-byte scale
// grouping below. Q2_K's two multipliers fold into the packed bytes.
inline constexpr int ggOffsetStep(gguf::Type t) {
    return t == gguf::Q2_K ? 16 : (t == gguf::Q4_K || t == gguf::Q5_K ? 32 : 0);
}
// Number of weights per scale after lossless unpacking to signed bytes.
inline constexpr int ggGroupSize(gguf::Type t) {
    using namespace gguf;
    switch (t) {
    case Q2_K:
    case Q4_K:
    case Q5_K:
    case IQ3_XXS:
    case IQ3_S:
    case IQ2_XXS:
    case IQ1_S:
    case IQ4_XS:
    case Q3_K:
    case Q2_0:
    case Q8_0:
        return 32;
    case IQ2_S:
    case IQ2_XS:
    case IQ1_M:
    case Q6_K:
        return 16;
    default:
        return 0;
    }
}
#endif

// Keys are the original device pointers. A logical QKV/GateUp matrix may
// contain a different GGML block type at each projection boundary.
struct GGPart {
    gguf::Type type;
    int rows, cols;
    bool mma = false;
    static constexpr bool canTile(gguf::Type t, int k) {
        if (k <= 0 || k > H * DraftLayers || k % 256)
            return false;
#if FASTMUSE_SM == 75
        return ggGroupSize(t) != 0;
#else
        return FASTMUSE_SM >= 80 && (t == gguf::Q4_K || t == gguf::Q4_0 || t == gguf::Q8_0);
#endif
    }
    const uint8_t *host = nullptr;
};
// Keep the validated readers alive only through weight transfer. The backend
// chooses the physical layout using these same headers, never by reopening files.
struct GGFiles {
    std::unique_ptr<gguf::Reader> target, assistant, projector;
    explicit GGFiles(const Config &);
};
enum class GGLayout { None, Native, Q8Tiles, MmaTiles };
struct GGWeights {
    GGLayout target = GGLayout::None, draft = GGLayout::None, projector = GGLayout::None;
    gguf::Type embedding = gguf::BF16;
    bool a8 = false;
    std::map<const void *, GGPart> parts;
#ifndef FASTMUSE_SM75
    bool prefill = false;
#endif
};
// Host-only dispatch metadata. Decode and verification graphs never retain
// request pointers. Ends are inclusive and refer to the validated row array.
struct AttentionBatch {
    const Row *prompt = nullptr;
    const int *ends = nullptr;
    int runs = 0;
    int width = 1;
    bool decode = false;
    bool trimDraft = false;
};
struct Device {
    GGWeights gg;
#ifdef FASTMUSE_SM75
    bool w8a8 = false;
#endif
    bool fqTarget = false, fqDraft = false;
    bool nvTarget = false, nvDraft = false;
    std::map<const void *, float> nvScales;
#if FASTMUSE_SM >= 80
    std::set<const void *> fqDraftWeights;
#endif
    cudaStream_t stream = nullptr;
    struct DensePlans *plans = nullptr;
    Workspace t{};
    Model model{};
    Draft draft{};
    Vision vision{};
    int batch = 1;
    int device = 0;
    Device *peer = nullptr;
    B *stage = nullptr;
    cudaEvent_t sent = nullptr, received = nullptr;
    cudaEvent_t splitStart = nullptr, splitDone = nullptr;
};
// Legacy FP8 and NVFP4 use architecture-specific exchange buffers.
inline bool pairedTarget(const Device &d) {
    return d.sent &&
           (FASTMUSE_SM >= 80 || d.fqTarget || (FASTMUSE_SM == 75 && d.gg.target == GGLayout::Native));
}
inline bool visionTpRequested(const char *value) {
    return !value || std::string_view(value) == "1" || std::string_view(value) == "true";
}
inline bool stridedColumns(const Device &d) {
    return d.fqTarget || d.gg.target == GGLayout::Native;
}
inline bool blockFp8(const Device &d) {
#ifdef FASTMUSE_SM75
    if (d.w8a8)
        return false;
#endif
    return d.gg.target == GGLayout::None && !d.fqTarget && !d.nvTarget;
}
void *allocateCpu(size_t bytes);
void releaseCpu(void *ptr, size_t bytes);
#if FASTMUSE_SM == 70
struct VoltaStorage {
    static constexpr size_t Page = 2u << 20;
    static constexpr size_t Embed = size_t(Vocab) * H * sizeof(B);
    static constexpr size_t Book = size_t(Vocab) * Rank * sizeof(B);
    size_t books[2]{}, bookCount = 0, mapped = 0;
    bool embedding = false, projections = false, fullHead = false, four;
    char *host = nullptr;
    std::vector<std::pair<size_t, size_t>> shards;

    VoltaStorage();
    ~VoltaStorage();
    void *take(size_t &used, void *base, size_t count, size_t bytes, bool fp8, bool bf16,
               bool packedShard = false);
    void allocate(void **base, size_t bytes);
    void unmap(void *base);

  private:
    void map(void **base, size_t bytes);
    void record(size_t start, size_t count);
    size_t reserve(size_t bytes);
    char *resolve(void *base, size_t start) const;
};
#endif
struct Allocation {
#if FASTMUSE_SM == 70
    VoltaStorage storage;
#endif
    void *ptr = nullptr;
    bool cpu = false;
    int device = 0;
    size_t used = 0, hostBytes = 0;
    static constexpr size_t aligned(size_t bytes) { return (bytes + 255) & ~size_t(255); }
    void *mappedHost = nullptr, *mappedDevice = nullptr;
    size_t mappedBytes = 0;
    Allocation() = default;
    ~Allocation() {
        if (mappedHost)
            cudaFreeHost(mappedHost);
        if (!ptr)
            return;
        if (cpu)
            releaseCpu(ptr, hostBytes);
        else {
            int previous = 0;
            cudaGetDevice(&previous);
            cudaSetDevice(device);
#if FASTMUSE_SM == 70
            if (storage.mapped)
                storage.unmap(ptr);
            else
#endif
                cudaFree(ptr);
            cudaSetDevice(previous);
        }
    }
    Allocation(const Allocation &) = delete;
#if FASTMUSE_SM == 70
    uint8_t *takeNVFP4(size_t bytes, bool split) {
        return static_cast<uint8_t *>(storage.take(used, ptr, bytes, aligned(bytes), false, false, split));
    }
#endif
    template <typename T> T *take(size_t count) {
        size_t bytes = aligned(sizeof(T) * count);
#if FASTMUSE_SM == 70
        if (!cpu)
            return static_cast<T *>(
                storage.take(used, ptr, count, bytes, std::is_same_v<T, uint8_t>, std::is_same_v<T, B>));
#endif
        size_t start = used;
        used += bytes;
        return ptr ? reinterpret_cast<T *>(static_cast<char *>(ptr) + start) : nullptr;
    }
    void reserve() {
        if (mappedBytes) {
            GPU(cudaHostAlloc(&mappedHost, mappedBytes, cudaHostAllocMapped));
            GPU(cudaHostGetDevicePointer(&mappedDevice, mappedHost, 0));
            mappedBytes = 0;
        }
        if (cpu) {
            hostBytes = used;
            ptr = allocateCpu(hostBytes);
            if (!ptr)
                throw std::bad_alloc();
        } else {
            GPU(cudaGetDevice(&device));
#if FASTMUSE_SM == 70
            storage.allocate(&ptr, used);
#else
            GPU(cudaMalloc(&ptr, used));
#endif
        }
        used = 0;
    }
};
// Keep the long-prompt dispatch threshold in sync with the pre-seal warmup.
#if FASTMUSE_SM == 75
constexpr int AttentionPrefillMin = 128;
#else
constexpr int AttentionPrefillMin = 257;
#endif
#ifndef FASTMUSE_SM75
constexpr int GGPrefillMin = 128, MmaPrefillMin = 192;
#if FASTMUSE_SM == 120
constexpr int Fp8DownTile64Min = 65;
#endif
// Round within the power-of-two allocation. Inactive rows stay out of KV.
// Four extra GGUF sizes keep 128-row granularity through 2048 without
// growing the set of prewarmed graphs for other weight formats.
constexpr int panelRows(int m, bool gguf = false) {
    const int step = m > 2048 ? 512 : (m > 1024 && !gguf ? 256 : 128);
    return (m + step - 1) / step * step;
}
constexpr size_t PanelBytes = 128u << 20;
constexpr int LongPanelMin = 896;
constexpr int Fp8PackMin = FASTMUSE_SM < 89 ? 17 : 8;
constexpr size_t verifyAttentionBytes(size_t rows) {
    return rows * 8 * (Q / D) * (D + 2) * sizeof(float);
}
inline bool ampereFp8(const Device &d) {
    return FASTMUSE_SM < 89 && blockFp8(d);
}
inline bool fp8Panel(const Device &d, int m) {
    return m >= LongPanelMin && ampereFp8(d);
}
// A small decode batch uses BF16 inputs. Preserve those inputs and
// its eight KV splits when a draft expands it into a single MMA tile.
inline bool shortVerification(const Device &d, int m, AttentionBatch batch) {
    return FASTMUSE_SM >= 89 && batch.decode && batch.width > 1 && m <= 16 && m / batch.width < Fp8PackMin &&
           blockFp8(d);
}
inline bool packActivation(const Device &d, int m, bool decode = false) {
    return m >= Fp8PackMin && !d.stage && blockFp8(d) &&
           !(FASTMUSE_SM < 89 && (decode || m >= LongPanelMin));
}
cudaGraphExec_t panelGemm(Device &, B *x, B *y, int rows, int n, int k, int stride);
// Share one bounded expansion buffer and the same pre-recorded GEMMs
// across formats. A missing plan falls back to the direct kernel.
template <class Expand>
bool panelProject(Device &d, B *x, B *y, int m, int n, int k, int stride, Expand expand) {
    const int step = PanelBytes / sizeof(B) / k / 128 * 128;
    if (!step)
        return false;
    for (int r = 0; r < n; r += step) {
        int rows = std::min(step, n - r);
        auto graph = panelGemm(d, x, y + r, m, rows, k, stride);
        if (!graph)
            return false;
        expand(r, rows, static_cast<B *>(d.t.blasSpace));
        GPU(cudaGraphLaunch(graph, d.stream));
    }
    return true;
}
#endif
struct GGOptions {
    int stride = 0;
    bool prefill = false;
    const B *bias = nullptr;
    bool gelu = false, add = false;
};
bool ggLinear(Device &, const void *weights, B *x, B *y, int rows, int n, int k, GGOptions = {});
#if FASTMUSE_SM >= 75
void loadGGMma(gguf::Type, const void *, void *, size_t bytes, int k, int rope, cudaStream_t);
#endif
void loadFqTiles(const void *src, void *dst, int groups, int rows, bool draft, cudaStream_t stream);
#if FASTMUSE_SM >= 80
void fqDraftLinear(Device &, const B *x, const void *weights, B *y, int m, int n, int k);
#endif
void fqEmbed(Device &rank, const Device &owner, const Row *rows, B *dst, int m, int width = 0);
constexpr int fqTileRows(int k) {
    return int(BlasBytes / (k + (k / 256) * sizeof(float2))) / 32 * 32;
}
void fqLinear(Device &, const B *x, const void *weights, B *y, int m, int n, int k, int stride = 0);
#if FASTMUSE_SM == 75
// Return the number of rows published to both ranks. Short tails keep
// the same reduction order as the ordinary INT4 projection.
int fqPaired(Device &, Matrix, const B *input, B *local, B *peer, int m);
#endif
void ggEmbed(Device &, const Row *, B *, int rows, int draftWidth = 0);
void load(const Config &, const GGFiles &, Device &, Allocation &, Allocation &);
void cpuTarget(Device &, const Row *, int, const int *, int, Result *, B *, float *);
void cpuInit(int);
void activate(Device &, int rows, bool pack);
__host__ __device__ inline float softcap(float score) {
    return 20.f * tanhf(score * 0.19611613513818404f / 20.f);
}
void project(Device &, Matrix, B *, B *, int, bool prefill = true);
void createPlans(Device &);
#if FASTMUSE_SM >= 75
void loadNvTiles(const void *src, void *dst, int groups, int rows, cudaStream_t);
void nvEmbedding(Device &, const Device &, const Row *, B *, int m, int width = 0);
#endif
#if FASTMUSE_SM >= 80
void nvLinear(Device &, B *x, const void *weights, B *y, int rows, int n, int k, bool prefill);
#endif
#ifdef FASTMUSE_SM75
constexpr int TuringSmallRows = 16;
constexpr int Q8MmaMinRows = 192;
bool selectTuringTP(const GGFiles &, GGWeights &);
void packTuring(Device &);
void loadQ8(const void *src, void *dst, size_t bytes, int cols, int rope, cudaStream_t);
B *peerResidualBuffer(Device &, int m);
void *rankInput(Device &);
void initAttentionTuring();
float *stagePeerFloats(Device &, int m, const float *src, int count);
void copyPeerBytes(Device &, const B *src, B *dst, int vectors);
void copyRowsToPeer(Device &, int m);
void runDraftFcPrefill(Device &, int m, int first = 0);
void densePair(Device &, B *x, B *w, B *other, B *y, int, int, int, bool peerReady = false);
void projectTuring(Device &, Matrix, B *, B *, int);
B *peerNormBuffer(Device &);
#if FASTMUSE_SM == 70
inline int turingRowLimit(const Device &) { return TuringSmallRows; }
inline int directTileRows(const Device &) { return TuringSmallRows; }
inline bool tiledGraphs(const Device &) { return false; }
void planTuring(Device &, Allocation &, int rows, bool peer, bool direct, bool secondary);
inline void planTuring(Device &d, Allocation &a, const Layout &layout, bool peer, bool direct, bool secondary) {
    planTuring(d, a, layout.rows, peer, direct, secondary);
}
void attendShard(Device &, Layer &, int, bool, B *output, B *mirror, const float *raw);
void parallelAttention(Device &, int, int, bool prefill);
void parallelFfn(Device &, Layer &, int, bool prefill);
void parallelNorm(Device &, int, const float *, const float *, B *capture = nullptr, B *peerCapture = nullptr);
void runDraftKvPrefill(Device &, B *x, B *w, B *y, int m);
void draftLinear(Device &, B *x, B *w, B *y, int m, int n, int k, int stride);
void vocabLinear(Device &, B *x, B *w, B *y, int rows, int stride);
void draftGateUp(Device &, B *x, B *w, B *y, B *mirror, int m);
#else
// Temporary INT8 panel. Activations have one FP32 scale per K32;
// K16 weights pack the FP16 base and two signed byte multipliers into one 32-bit slot.
template <int Step> struct alignas(16) GGTile {
    int8_t q[16][32];
    float d[16];
};
using GGIntTile = GGTile<32>;
using GGShortTile = GGTile<16>;
void ggUnpackInt(gguf::Type, const uint8_t *, void *, int elements, int k, cudaStream_t,
                 float *offsets = nullptr);
void ggUnpackHalf(gguf::Type, const uint8_t *, void *, int elements, int k, cudaStream_t);
bool ggProduct75(Device &, Matrix, int m, B *mirror, int offset, bool packOutput);
bool ggCanDown75(const Device &, Matrix, int m);
void ggGate75(Device &, int m, B *mirror, int offset);
void ggDown75(Device &, Matrix, int m, B *y, B *mirror);
bool ggPanel75(Device &, gguf::Type, const uint8_t *, size_t pitch, const B *x, B *y, int m, int n, int k,
               int stride, B *mirror = nullptr, bool *grouped = nullptr);
constexpr int Fp8Rows = 96, NvRows = 192;
// The projection crossover is independent of the graph capture policy.
inline int directTileRows(const Device &d) {
    return d.nvTarget ? NvRows : blockFp8(d) ? Fp8Rows : TuringSmallRows;
}
inline int turingRowLimit(const Device &d) {
    return d.sent || d.nvTarget ? directTileRows(d) : TuringSmallRows;
}
// These layouts use allocation-free kernels even for wide verification.
// The generic GGUF pair requires bidirectional P2P for full graph capture.
inline bool tiledGraphs(const Device &d) {
    if (d.gg.target == GGLayout::Native && (!d.peer || d.sent) &&
        (!d.draft.fc || d.gg.draft == GGLayout::Native))
        return true;
    return (d.sent && (d.nvTarget || blockFp8(d))) || (!d.peer && d.nvTarget && (!d.draft.fc || d.nvDraft));
}
inline bool packSmallQ8(GGLayout layout, int m) {
    return layout == GGLayout::Q8Tiles && m > 1 && m <= 8;
}
// Verification emits a score for every row. It must keep the original
// target activation precision even when the packed batch is large.
inline bool useQ8Mma(const Device &d, int m, bool prefill) {
    return d.gg.target == GGLayout::Q8Tiles && prefill && m >= Q8MmaMinRows;
}
void nvProject(Device &, const B *x, const void *weights, B *out, int m, int n, int k, int stride,
               B *mirror = nullptr, bool product = false, bool halfInput = false);
void planTuring(Device &, Allocation &, const Layout &, bool peer, bool direct, bool secondary);
void attendShard(Device &, Layer &, int, bool, B *output, B *mirror, AttentionBatch batch,
                 int q8GroupOffset = -1);
void parallelAttention(Device &, int, int, bool prefill, AttentionBatch batch);
void parallelFfn(Device &, Layer &, int, bool prefill, const float *nextPre);
void parallelNorm(Device &, int, const float *, const float *, B *capture, B *peerCapture, bool prefill);
void initDraftTuring();
int partialSlotsTuring(const Device &);
void runDraftKvPrefill(Device &, B *x, B *w, B *y, int m, bool quantize);
void draftLinear(Device &, B *x, B *w, B *y, int m, int n, int k, int stride, bool packedX = false);
void vocabLinear(Device &, B *x, B *w, B *y, int rows, int stride, bool halfInput = false);
void draftGateUp(Device &, B *x, B *w, B *y, B *mirror, int m, int outOffset, bool packedX,
                 bool outPackHalf);
#endif
#if FASTMUSE_SM == 70
void voltaPartnerBuffers(Device &, B *&leftX, B *&rightX);
void voltaPartnerMid(Device &, B *&leftMid, B *&rightMid);
void vocabForkVolta(Device &, const B *x, const B *peerX, B *y, B *peerY, int m, int stride, bool halfIn);
void draftFcVolta4(Device &, int m);
void draftFfnVolta4(Device &, DraftLayer &, int m, bool halfIn);
void draftQkvForkVolta4(Device &, DraftLayer &, int m, bool halfIn);
void draftOVolta4(Device &, DraftLayer &, int m, bool halfIn);
void draftKvVolta(Device &, B *x, B *w, B *y, int m, bool halfIn, bool prefill);
void draftKvBatchForkVolta4(Device &, int m, bool halfIn);
void draftDynamicVolta(Device &, const B *x, const B *peerX, B *w, B *otherW, B *y, int m, bool halfIn);
void draftLinearHalf(Device &, B *x, B *w, B *y, int m, int n, int k, int stride, bool halfIn);
void draftGateUpHalf(Device &, B *x, B *w, B *y, B *mirror, int m, bool halfIn);
void denseHalf(Device &, B *x, B *w, B *y, int m, int n, int k, bool halfIn);
void nvfp4EmbedRms(Device &, const NVFP4Mat &embed, B *dst, const Row *rows, int m, const B *features,
                   int limit);
void nvfp4EmbedDraft(Device &, const NVFP4Mat &embed, B *dst, const Row *anchors, int m, int width);
void vocabNVFP4Single(Device &, const B *x, B *y, int m, bool halfIn);
void draftLinearNVFP4(Device &, const NVFP4Mat &mat, bool right, const B *x, B *y, int m, int n, int k,
                      int stride, B *mirror, bool halfIn, bool product = false);
void draftKvVoltaNVFP4(Device &, const NVFP4Mat &qkv, bool right, const B *x, B *y, int m, bool halfIn,
                       bool prefill);
#endif
#endif
void freePlans(Device &);
void warmDense(Device &, int, int);
#ifdef FASTMUSE_SM75
inline void dense(Device &d, B *x, B *w, B *y, int m, int n, int k, bool = false) {
    if (d.fqTarget && n == Vocab)
        return fqLinear(d, x, w, y, m, n, k);
    densePair(d, x, w, w == d.model.head ? d.model.otherHead : nullptr, y, m, n, k);
}
#else
void dense(Device &, B *x, B *w, B *y, int rows, int n, int k, bool prefill = false);
inline void densePair(Device &d, B *x, B *w, B *, B *y, int m, int n, int k, bool = false) {
    dense(d, x, w, y, m, n, k);
}
#endif
void attend(Device &, Layer &, int rows, bool local, AttentionBatch batch);
void buildSamplingTables(float *caps, uint16_t *order);
void shortlist(Device &, int);
// Enter the peer stream from the primary stream. Both join operations
// return to the primary device. Only the barrier waits in both directions.
inline void forkPeer(Device &d) {
    GPU(cudaEventRecord(d.sent, d.stream));
    GPU(cudaSetDevice(d.peer->device));
    GPU(cudaStreamWaitEvent(d.peer->stream, d.sent, 0));
}
inline void joinPeer(Device &d) {
    GPU(cudaSetDevice(d.peer->device));
    GPU(cudaEventRecord(d.received, d.peer->stream));
    GPU(cudaSetDevice(d.device));
    GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
}
inline void exchangeBarrier(Device &d) {
    GPU(cudaEventRecord(d.sent, d.stream));
    GPU(cudaSetDevice(d.peer->device));
    GPU(cudaEventRecord(d.received, d.peer->stream));
    GPU(cudaStreamWaitEvent(d.peer->stream, d.sent, 0));
    GPU(cudaSetDevice(d.device));
    GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
}
#if FASTMUSE_SM >= 80
void draftAttention(Device &, const B *qkv, const B *cache, const Row *, int cap, int width, int m, B *out,
                    B *mirror = nullptr);
void attendShard(Device &, Layer &, int, bool, B *, B *, AttentionBatch);
void warmPair(Device &, int, bool);
#endif
void pairedVocab(Device &, int, bool);
void shareGate(Device &, Device &, int, bool, int first = 0);
void beginPair(Device &, int);
void pairedBlock(Device &, int, int, bool, AttentionBatch, const float *, const float *);
void encodeFrame(Device &, int, int, int, int);
void cpuVisionLoad(const Config &, bool ijPositions,
                   const std::function<void(const std::string &, const std::vector<int> &, float *)> &,
                   const std::function<void(const std::string &, const std::vector<int> &, B *)> &);
bool cpuVisionBf16Storage();
int cpuVisionThreadsInUse();
uint64_t cpuVisionFootprint();
void cpuVisionCompute(const unsigned char *pair, int height, int width, B *dst);
void cpuVisionEncode(Device &, int slot, int offset, const unsigned char *pair, int height, int width);
void appendDraft(Device &, int, int, bool prefill);
void propose(Device &, int, int);
void draftPlan(Device &, Allocation &, const Layout &);
void target(Device &, int rows, int outputs, AttentionBatch batch, bool forcePrefill = false);
} // namespace fastmuse
