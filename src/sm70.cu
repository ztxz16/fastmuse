#include "device.cuh"
#include <cuda_fp16.h>
#include <cublasLt.h>
#include <mma.h>
#include <type_traits>
#include <initializer_list>
#include <cuda.h>

namespace fastmuse {
#include "norm.cuh"
#include "storage70.cuh"
#include "exchange70.cuh"

// Layers share scratch space. Prefill expands one stripe at a time and keeps
// the original projection weights resident.
struct Fanout {
    B *left{}, *right{};
    template <class T> __device__ void send(int offset, T v) const {
        if (left) {
            *reinterpret_cast<T *>(left + offset) = v;
            *reinterpret_cast<T *>(right + offset) = v;
        }
    }
};

// Each stage has separate slots, in units of four BF16 values. A rank
// consumes and clears its row before it can produce the next projection.
// The O and Down fan-ins therefore precede reuse in the following layer.
constexpr int GateOffset = H;
constexpr int AttentionOffset = GateOffset + F / 2;
constexpr int ValueOffset = AttentionOffset + Q / 4;
constexpr int ExchangeWords = ValueOffset + (D + Q / 2) / 4;
constexpr int BatchNorm0 = ExchangeWords;
constexpr int BatchNorm1 = BatchNorm0 + TuringSmallRows * (H / 4);
constexpr int BatchGate = BatchNorm1 + TuringSmallRows * (H / 4);
constexpr int BatchAttn = BatchGate + TuringSmallRows * (F / 4);
constexpr int BatchVal = BatchAttn + TuringSmallRows * (Q / 4);
constexpr int TotalExchangeWords = BatchVal + TuringSmallRows * (Packed / 16);
static_assert(Q % 1024 == 0 && Packed / 4 == D + Q / 2);

struct RowExchange {
    uint64_t *rank[4]{};
};

struct DensePlans {
    Fanout fan, attention, residual;
    uint64_t *exchange{};
    RowExchange norm;
    bool peerWords = false;
    bool pushDecode = false;
    bool pushBatch = false;
    B *kvTail{};
    cublasHandle_t blas{};
    cublasLtHandle_t lt{};
    __half *input{}, *weight{}, *converted{};
    float *output{};
    // Prefill broadcasts from one producer to either one or three peers.
    cudaStream_t writers[3]{};
    cudaEvent_t computed{}, saved[3]{};
    __half *features{}, *mid{};
    // Bind the GEMM directly to its producer when it already outputs FP16.
    __half *normalized{}, *intermediate{}, *attended{};
    __half *operand(int k, bool fp8 = false) const {
        if (fp8 && normalized) {
            if (k == H)
                return normalized;
            if (k == Q && attended)
                return attended;
            return intermediate;
        }
        if (features && k == H * DraftLayers)
            return features;
        if (mid && k == F)
            return mid;
        return converted;
    }
    // 2560 columns keep the 80 SMs of a V100 busy at 1024 input rows.
    // The same scratch covers a half-width stripe of the 5H draft input.
    static constexpr int stripe = 2560;
    int weightStripe = stripe;
    int maxRows = 0;
    struct Partner {
        Device rank;
        Allocation scratch;
        cudaEvent_t ready{}, done{};
    } *partner = nullptr;
    struct Plan {
        int rows, cols, k;
        __half *source;
        cudaGraphExec_t exec;
    };
    std::vector<Plan> graphs;
    struct LtPlan {
        int rows, cols, k;
        cublasLtMatmulDesc_t op{};
        cublasLtMatrixLayout_t a{}, b{}, c{};
        cublasLtMatmulAlgo_t algo{};
        bool ok = false;
    };
    std::vector<LtPlan> ltPlans;
    int step(int k) const { return k > F ? weightStripe / 2 : weightStripe; }

    // Fit irregular prompts without rounding the entire prefill to a power of two.
    static int gemmRows(int rows) { return rows <= 512 ? bucket(rows) : (rows + 127) / 128 * 128; }

    // Ranks in the heuristic list were measured with CUDA 12.8 on V100 under
    // sustained random-weight TDP clocks. Driver/library combinations can
    // return different lists or no entry at all.
    static int preferredLtIndex(int rows, int width, int k) {
        if (rows == 8192) {
            if (k == H) {
                if (width == 5120 || width == 4352 || width == 4096 || width == 3840)
                    return 1;
                if (width == 1920 || width == 1664)
                    return 4;
                if (width == 768)
                    return 2;
            } else if (k == F) {
                if (width == 768 || width == 1024 || width == 512)
                    return 1;
                if (width == 1280)
                    return 4;
            } else if (k == Q) {
                if (width == 640 || width == 1920)
                    return 1;
                if (width == 384)
                    return 0;
                if (width == 768)
                    return 2;
                if (width == 1280)
                    return 3;
            }
            return -1;
        }
        if (rows == 1024 && k == F && width == 2560)
            return 2;
        if (width == 768 && k == F && rows >= 4096)
            return 1;
        if (width == 1920 && k == H && rows >= 4096)
            return 4;
        if (width == 512 && k == H && rows == 4096)
            return 1;
        if (width == 1536 && k == H && rows == 4096)
            return 2;
        if (width == 384 && k == Q && rows == 4096)
            return 1;
        if (width == 768 && k == Q && rows == 4096)
            return 2;
        return -1;
    }

    bool captureLt(Device &d, int rows, int width, int k, __half *source, cudaGraph_t &graph) {
        int idx = preferredLtIndex(rows, width, k);
        if (idx < 0 || !lt)
            return false;

        cublasLtMatmulDesc_t op{};
        cublasLtMatrixLayout_t a{}, b{}, c{};
        cublasLtMatmulPreference_t pref{};
        cublasOperation_t transpose = CUBLAS_OP_T;
        size_t space = BlasBytes;
        cublasLtMatmulHeuristicResult_t choices[16]{};
        int count = 0;
        float alpha = 1.f, beta = 0.f;
        auto launch = [&] {
            return cublasLtMatmul(lt, op, &alpha, weight, a, source, b, &beta, output, c, output, c,
                                  &choices[idx].algo, d.t.blasSpace, space, d.stream);
        };
        // Try the chosen plan once before starting capture. On any setup error
        // keep the regular cuBLAS path and release only initialized descriptors.
        bool ok = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transpose,
                                                 sizeof(transpose)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatrixLayoutCreate(&a, CUDA_R_16F, k, width, k) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatrixLayoutCreate(&b, CUDA_R_16F, k, rows, k) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatrixLayoutCreate(&c, CUDA_R_16F, width, rows, width) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &space,
                                                       sizeof(space)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulAlgoGetHeuristic(lt, op, a, b, c, c, pref, 16, choices, &count) ==
                      CUBLAS_STATUS_SUCCESS &&
                  idx < count && choices[idx].state == CUBLAS_STATUS_SUCCESS &&
                  choices[idx].workspaceSize <= space && launch() == CUBLAS_STATUS_SUCCESS;
        if (ok) {
            GPU(cudaStreamBeginCapture(d.stream, cudaStreamCaptureModeThreadLocal));
            GPU(launch());
            GPU(cudaStreamEndCapture(d.stream, &graph));
        }
        if (pref)
            cublasLtMatmulPreferenceDestroy(pref);
        if (c)
            cublasLtMatrixLayoutDestroy(c);
        if (b)
            cublasLtMatrixLayoutDestroy(b);
        if (a)
            cublasLtMatrixLayoutDestroy(a);
        if (op)
            cublasLtMatmulDescDestroy(op);
        return ok;
    }
    void prepareLtScaled(Device &d, int rows, int width, int k, __half *source) {
        if (!lt)
            return;
        int idx = preferredLtIndex(rows, width, k);
        if (idx < 0)
            return;
        for (auto &lp : ltPlans)
            if (lp.rows == rows && lp.cols == width && lp.k == k)
                return;
        LtPlan lp{rows, width, k};
        cublasLtMatmulPreference_t pref{};
        cublasOperation_t transpose = CUBLAS_OP_T;
        size_t space = BlasBytes;
        cublasLtMatmulHeuristicResult_t choices[16]{};
        int count = 0;
        float alpha = 1.f, beta = 0.f;
        bool ok =
            cublasLtMatmulDescCreate(&lp.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(lp.op, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)) ==
                CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&lp.a, CUDA_R_16F, k, width, k) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&lp.b, CUDA_R_16F, k, rows, k) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&lp.c, CUDA_R_16F, width, rows, width) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &space,
                                                 sizeof(space)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoGetHeuristic(lt, lp.op, lp.a, lp.b, lp.c, lp.c, pref, 16, choices, &count) ==
                CUBLAS_STATUS_SUCCESS &&
            idx < count && choices[idx].state == CUBLAS_STATUS_SUCCESS && choices[idx].workspaceSize <= space &&
            cublasLtMatmul(lt, lp.op, &alpha, weight, lp.a, source, lp.b, &beta, output, lp.c, output, lp.c,
                           &choices[idx].algo, d.t.blasSpace, space, d.stream) == CUBLAS_STATUS_SUCCESS;
        if (pref)
            cublasLtMatmulPreferenceDestroy(pref);
        if (ok) {
            lp.algo = choices[idx].algo;
            lp.ok = true;
            ltPlans.push_back(lp);
        } else {
            if (lp.c)
                cublasLtMatrixLayoutDestroy(lp.c);
            if (lp.b)
                cublasLtMatrixLayoutDestroy(lp.b);
            if (lp.a)
                cublasLtMatrixLayoutDestroy(lp.a);
            if (lp.op)
                cublasLtMatmulDescDestroy(lp.op);
        }
    }
    void prepareWidth(Device &d, int maxRows, int width, int k, bool target = false) {
        if (width <= 0)
            return;
        __half *source = operand(k, target);
        int startRows = (target && !d.nvTarget) ? 512 : 32;
        for (int rows = startRows; rows <= maxRows; rows = gemmRows(rows + 1)) {
            if (d.nvTarget && target)
                prepareLtScaled(d, rows, width, k, source);
            bool found = false;
            for (auto &g : graphs)
                found |= g.rows == rows && g.cols == width && g.k == k && g.source == source;
            if (found)
                continue;
            cudaGraph_t graph;
            float alpha = 1.f, beta = 0.f;
            bool usedLt = target && !d.nvTarget && captureLt(d, rows, width, k, source, graph);
            if (!usedLt) {
                GPU(cudaStreamBeginCapture(d.stream, cudaStreamCaptureModeThreadLocal));
                GPU(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, width, rows, k, &alpha, weight, CUDA_R_16F, k,
                                 source, CUDA_R_16F, k, &beta, output, CUDA_R_16F, width, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                GPU(cudaStreamEndCapture(d.stream, &graph));
            }
            cudaGraphExec_t exec;
            GPU(cudaGraphInstantiate(&exec, graph, 0));
            GPU(cudaGraphDestroy(graph));
            graphs.push_back({rows, width, k, source, exec});
        }
    }
    void prepare(Device &d, int maxRows, int n, int k, bool target = false) {
        int limit = step(k);
        for (int width : {limit, n % limit})
            if (width > 0 && width <= n)
                prepareWidth(d, maxRows, width, k, target);
    }
    void launch(Device &d, int m, int n, int k, __half *source) {
        int rows = gemmRows(m);
        for (auto &g : graphs)
            if (g.rows == rows && g.cols == n && g.k == k && g.source == source) {
                GPU(cudaGraphLaunch(g.exec, d.stream));
                return;
            }
        require(false, "Missing SM70 GEMM plan");
    }
    void launchScaled(Device &d, int m, int n, int k, __half *source, float alpha) {
        int gRows = gemmRows(m);
        int rows = (gRows <= maxRows) ? gRows : m;
        float beta = 0.f;
        if (lt) {
            for (auto &lp : ltPlans) {
                if (lp.rows == rows && lp.cols == n && lp.k == k && lp.ok) {
                    GPU(cublasLtMatmul(lt, lp.op, &alpha, weight, lp.a, source, lp.b, &beta, output, lp.c,
                                       output, lp.c, &lp.algo, d.t.blasSpace, BlasBytes, d.stream));
                    return;
                }
            }
        }
        GPU(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &alpha, weight, CUDA_R_16F, k, source,
                         CUDA_R_16F, k, &beta, output, CUDA_R_16F, n, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
};

namespace {
void preloadPrefill();
void preloadNorm();
} // namespace
B *voltaTail(Device &d, Layer &layer, int heads) {
    return d.plans->kvTail + size_t(&layer - d.model.layer) * d.batch * 2 * heads * 16 * D;
}
int voltaAttentionRows(const Device &d, B *&first, B *&second) {
    first = d.plans->attention.left;
    second = d.plans->attention.right;
    return d.plans->maxRows;
}
float *voltaPrefillScratch(const Device &d, size_t &bytes) {
    if (!d.plans || !d.plans->weight) {
        bytes = 0;
        return nullptr;
    }
    bytes = size_t(d.plans->weightStripe) * F * sizeof(__half);
    return reinterpret_cast<float *>(d.plans->weight);
}

B *voltaReplica(Device &d, Layer &layer) {
    auto *p = d.plans->partner;
    return p ? p->rank.model.layer[&layer - d.model.layer].cache : nullptr;
}
void verifyVoltaPair(Device &d, Device &aux, Layer &l, uint64_t *values, uint64_t *mail, uint64_t *slots,
                     uint64_t *auxSlots, B *other, B *far);
void attendVoltaReady(Device &d, Layer &l, bool local, B *out, B *mirror, cudaEvent_t ready,
                      B *remote0 = nullptr, B *remote1 = nullptr, uint64_t *values = nullptr);
void attendVoltaPush(Device &d, Layer &l, int m, bool local, B *out, B *mirror, B *remote0, B *remote1,
                     uint64_t *values, uint64_t *receive = nullptr);
void voltaPrefillRows(cudaStream_t stream, const B *qBase, int qStride, const B *gBase, int gStride,
                      const Row *rows, B *keys, B *values, int capacity, int m, bool local, B *out, B *mirror,
                      B *first, B *second, int pairSide = 0, int maxSplitN = 0);

// Partition queries by their causal lengths on device. The partner reads
// the copied KV data and its own slice of the queries from local memory.
bool voltaPrefillPair(Device &d, B *keys, B *replica, int capacity, int m, bool local, B *out, B *mirror) {
    auto &p = *d.plans->partner;
    Device &rank = p.rank;
    size_t kv = size_t(capacity) * D;
    int maxN = local ? ((m * 15 / 32) & ~7) : ((m * 11 / 16) & ~7);
    if (maxN < 8)
        maxN = 8;
    if (maxN > ((m - 8) & ~7))
        maxN = (m - 8) & ~7;
    size_t qElems = size_t(maxN) * (Q / 2);
    size_t rowElems = (size_t(m) * sizeof(Row) + sizeof(B) - 1) / sizeof(B);
    // Avoid staging an entire long cache for a small prompt or a short final chunk.
    size_t staging = replica ? 0 : 2 * kv;
    if (capacity > 32 * m || staging + qElems + rowElems > size_t(rank.plans->maxRows) * F)
        return false;
    auto *work = reinterpret_cast<B *>(rank.plans->converted);
    auto *cache = replica ? replica : work;
    auto *qBuf = work + staging;
    auto *rowBuf = reinterpret_cast<Row *>(qBuf + qElems);
    auto fan = d.plans->attention;
    GPU(cudaEventRecord(p.ready, d.stream));
    GPU(cudaSetDevice(rank.device));
    GPU(cudaStreamWaitEvent(rank.stream, p.ready, 0));
    if (!replica)
        GPU(cudaMemcpyAsync(cache, keys, 2 * kv * sizeof(B), cudaMemcpyDeviceToDevice, rank.stream));
    GPU(cudaMemcpy2DAsync(qBuf, (Q / 2) * sizeof(B), d.t.packed, (Packed / 2) * sizeof(B), (Q / 2) * sizeof(B),
                          maxN, cudaMemcpyDeviceToDevice, rank.stream));
    GPU(cudaMemcpyAsync(rowBuf, d.t.row, size_t(m) * sizeof(Row), cudaMemcpyDeviceToDevice, rank.stream));
    voltaPrefillRows(rank.stream, qBuf, Q / 2, rank.t.proj + D, Packed / 4, rowBuf, cache, cache + kv, capacity,
                     m, local, out, mirror, fan.left, fan.right, 1, maxN);
    GPU(cudaEventRecord(p.done, rank.stream));
    GPU(cudaSetDevice(d.device));
    voltaPrefillRows(d.stream, d.t.packed, Packed / 2, d.t.packed + (Q / 2 + KV), Packed / 2, d.t.row, keys,
                     keys + kv, capacity, m, local, out, mirror, fan.left, fan.right, 2, maxN);
    GPU(cudaStreamWaitEvent(d.stream, p.done, 0));
    return true;
}

void createPlans(Device &d) {
    initAttentionTuring();
    preloadPrefill();
    preloadNorm();
    d.plans = new DensePlans;
    GPU(cublasCreate(&d.plans->blas));
    GPU(cublasSetStream(d.plans->blas, d.stream));
    if (cublasLtCreate(&d.plans->lt) != CUBLAS_STATUS_SUCCESS)
        d.plans->lt = nullptr;
}
void freePlans(Device &d) {
    if (d.plans) {
        if (auto *p = d.plans->partner) {
            GPU(cudaSetDevice(p->rank.device));
            freePlans(p->rank);
            GPU(cudaStreamDestroy(p->rank.stream));
            GPU(cudaEventDestroy(p->done));
            GPU(cudaSetDevice(d.device));
            GPU(cudaEventDestroy(p->ready));
            delete p;
        }
        for (auto &g : d.plans->graphs)
            GPU(cudaGraphExecDestroy(g.exec));
        for (auto &lp : d.plans->ltPlans) {
            if (lp.c)
                cublasLtMatrixLayoutDestroy(lp.c);
            if (lp.b)
                cublasLtMatrixLayoutDestroy(lp.b);
            if (lp.a)
                cublasLtMatrixLayoutDestroy(lp.a);
            if (lp.op)
                cublasLtMatmulDescDestroy(lp.op);
        }
        if (d.plans->computed) {
            GPU(cudaEventDestroy(d.plans->computed));
            for (int i = 0; i < 3; ++i) {
                if (!d.plans->writers[i])
                    break;
                GPU(cudaStreamDestroy(d.plans->writers[i]));
                GPU(cudaEventDestroy(d.plans->saved[i]));
            }
        }
        if (d.plans->lt)
            GPU(cublasLtDestroy(d.plans->lt));
        GPU(cublasDestroy(d.plans->blas));
        delete d.plans;
    }
}
bool selectTuringTP(const GGFiles &files, GGWeights &) {
    return !files.target && !files.assistant;
}
void loadQ8(const void *, void *, size_t, int, int, cudaStream_t) {
    require(false, "Q8 tiles are specific to SM75");
}
void planTuring(Device &d, Allocation &arena, int m, bool peer, bool direct, bool secondary) {
    auto &p = *d.plans;
    p.maxRows = m;
    bool four = voltaFour();
    if (four || direct)
        p.exchange = arena.take<uint64_t>(TotalExchangeWords);
    // Keep the engine's cache stride. An incomplete 16-row tile needs
    // one aligned slot per layer. Secondary cache sizes are assigned
    // after this allocation pass, so reserve their small tails up front.
    if ((secondary && direct) || (!secondary && ((d.model.layer[0].cap | d.model.layer[3].cap) & 15)))
        p.kvTail = arena.take<B>(size_t(L) * d.batch * 2 * (direct ? 1 : 2) * 16 * D);
    int widest = (d.draft.loaded() || d.draft.capacity) ? H * DraftLayers : F;
    if (direct) {
        size_t elems = size_t(m) * H;
        if (secondary)
            elems = std::max((size_t(m) * 2 + 4) * H, size_t(std::min(m, TuringSmallRows)) * H * DraftLayers);
        p.input = arena.take<__half>(elems);
    }
    // Small single-GPU FP8 prefill uses fusedPrefill, bypassing the weight workspace.
    p.weightStripe = (!peer && !d.nvTarget && d.draft.loaded() && m <= 512) ? 128 : p.stripe;
    p.weight = arena.take<__half>(size_t(p.weightStripe) * F);
    if (!peer && !d.fqTarget && d.gg.target == GGLayout::None && d.gg.draft == GGLayout::None) {
        // Gate/up is fused. Split its unused 6H staging area into the 5H
        // draft feature capture and one H buffer for ordinary projections.
        // FC and Down may convert their inputs in place at the last use.
        static_assert(2 * F >= (DraftLayers + 1) * H);
        if (arena.ptr) {
            p.converted = reinterpret_cast<__half *>(d.t.gateup);
            if (d.draft.loaded()) {
                d.draft.features = d.t.gateup;
                p.features = p.converted;
                p.converted += size_t(m) * H * DraftLayers;
                p.mid = reinterpret_cast<__half *>(d.t.mid);
            }
            // Attention and prefill GEMMs are sequential on the same stream.
            static_assert(DensePlans::stripe <= 32 * 130);
            p.output = d.t.partial;
        }
    } else {
        p.converted = arena.take<__half>(size_t(m) * widest);
        p.output = arena.take<float>(size_t(m) * p.stripe);
    }
    if (!arena.ptr)
        return;
    GPU(cublasSetWorkspace(p.blas, d.t.blasSpace, BlasBytes));
    bool parallel = direct || (secondary && four);
    if (parallel || (!peer && d.gg.target == GGLayout::None)) {
        p.normalized = direct ? p.input : reinterpret_cast<__half *>(d.t.x);
        p.intermediate = reinterpret_cast<__half *>(d.t.mid);
        if (!peer)
            p.attended = reinterpret_cast<__half *>(d.t.attention);
    }
    if (m >= 512 && parallel) {
        GPU(cudaEventCreateWithFlags(&p.computed, cudaEventDisableTiming));
        for (int i = 0; i < (four ? 3 : 1); ++i) {
            GPU(cudaStreamCreateWithFlags(&p.writers[i], cudaStreamNonBlocking));
            GPU(cudaEventCreateWithFlags(&p.saved[i], cudaEventDisableTiming));
        }
    }
    int tp = peer ? 2 : 1;
    p.prepare(d, m, Packed / tp, H, true);
    p.prepare(d, m, 2 * F / tp, H, true);
    p.prepare(d, m, H / tp, Q, true);
    p.prepare(d, m, H / tp, F, true);
    if (!peer && p.weightStripe == p.stripe) {
        // 1-card wide 5120-col stripes (fits existing p.weight & p.output with 0 extra VRAM):
        // GateUp: 7x5120+2560+1536, QKV: 5120+3584, O: 5120+1536.
        p.prepareWidth(d, m, 5120, H, true);
        p.prepareWidth(d, m, 3584, H, true);
        p.prepareWidth(d, m, 5120, Q, true);
    } else if (peer && !four) {
        // 2-card wide stripes: GateUp 3x5120+3840+768, QKV 4352 (1 stripe).
        p.prepareWidth(d, m, 5120, H, true);
        p.prepareWidth(d, m, 3840, H, true);
        p.prepareWidth(d, m, 768, H, true);
        p.prepareWidth(d, m, Packed / 2, H, true);
    }
    int ranks = direct ? 2 : 1;
    p.prepare(d, m, Vocab / ranks, H);
    if (d.draft.loaded() || d.draft.capacity) {
        p.prepare(d, m, H / ranks, H * DraftLayers);
        for (int width : {2 * DraftKV, Dynamic, DraftQKV, 2 * F})
            p.prepare(d, m, width / ranks, H);
        p.prepare(d, m, H / ranks, F);
        p.prepare(d, m, H / ranks, Q);
        p.prepare(d, m, Rank, H);
    }
    if (four) {
        p.prepare(d, m, Packed / 4, H, true);
        p.prepare(d, m, F / 2, H, true);
        p.prepare(d, m, H / 4, Q, true);
        p.prepare(d, m, H / 4, F, true);
        // Pipelined multi-stripe widths for TP4: GateUp (5120+2560+1920+384),
        // Down (1280+384), O (640+640+384), primary QKV (1920+256), partner QKV (1664+512).
        p.prepareWidth(d, m, 5120, H, true);
        p.prepareWidth(d, m, 1920, H, true);
        p.prepareWidth(d, m, 384, H, true);
        p.prepareWidth(d, m, 256, H, true);
        p.prepareWidth(d, m, 1280, F, true);
        p.prepareWidth(d, m, 384, F, true);
        p.prepareWidth(d, m, 640, Q, true);
        p.prepareWidth(d, m, 384, Q, true);
        p.prepareWidth(d, m, 1664, H, true);
        p.prepareWidth(d, m, 512, H, true);
        p.prepare(d, m, Vocab / 4, H);
        if (d.draft.loaded() || d.draft.capacity) {
            p.prepare(d, m, H / 4, H * DraftLayers);
            p.prepare(d, m, DraftKV, H);
            p.prepare(d, m, DraftQKV / 4, H);
            p.prepare(d, m, Dynamic / 4, H);
            p.prepare(d, m, H / 4, Q);
            p.prepare(d, m, H / 4, F);
            p.prepare(d, m, F / 2, H);
        }
    }
}

namespace {
__device__ __forceinline__ unsigned fp8Lop3Ea(unsigned a, unsigned b, unsigned c) {
    unsigned res;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}
__device__ __forceinline__ unsigned fp8Dequant2(unsigned word, unsigned sel, __half2 s) {
    unsigned p = __byte_perm(word, 0, sel);
    unsigned h = fp8Lop3Ea(p, 0x80008000u, (p >> 1) & 0x3f803f80u);
    __half2 r = __hmul2(*reinterpret_cast<__half2 *>(&h), s);
    return *reinterpret_cast<unsigned *>(&r);
}
__device__ __forceinline__ void fp8Dequant8(unsigned a, unsigned b, __half2 s, uint4 &out) {
    out.x = fp8Dequant2(a, 0x1404u, s);
    out.y = fp8Dequant2(a, 0x3424u, s);
    out.z = fp8Dequant2(b, 0x1404u, s);
    out.w = fp8Dequant2(b, 0x3424u, s);
}
__device__ __forceinline__ unsigned halves(unsigned pair) {
    auto v = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&pair)));
    return *reinterpret_cast<const unsigned *>(&v);
}
__device__ __forceinline__ uint4 bf16x8ToHalf(uint4 v) {
    return make_uint4(halves(v.x), halves(v.y), halves(v.z), halves(v.w));
}

__global__ void convertInput(const B *src, __half *out, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i * 8 < size)
        reinterpret_cast<uint4 *>(out)[i] = bf16x8ToHalf(reinterpret_cast<const uint4 *>(src)[i]);
}
template <bool FP8>
__global__ void expandStripe(const void *raw, const float *scales, __half *dst, int n, int k, int pairOffset,
                             int rowBase = 0) {
    int col = blockIdx.y;
    int at = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (at >= k)
        return;
    int row = col + (col >= n / 2 ? pairOffset : 0);
    int index = row * k + at;
    uint4 v;
    if constexpr (FP8) {
        uint2 packed = *reinterpret_cast<const uint2 *>(static_cast<const uint8_t *>(raw) + index);
        auto scale = __float2half2_rn(__ldg(scales + ((rowBase + row) >> 7) * (k >> 7) + (at >> 7)) * 256.f);
        fp8Dequant8(packed.x, packed.y, scale, v);
    } else {
        v = bf16x8ToHalf(*reinterpret_cast<const uint4 *>(static_cast<const B *>(raw) + index));
    }
    *reinterpret_cast<uint4 *>(dst + col * k + at) = v;
}
__device__ __forceinline__ B product(float a, float b) {
    float x = float(B(a));
    return B(x / (1.f + expf(-x)) * float(B(b)));
}
#include "prefill70.cuh"
template <bool Product, bool HalfOut>
__global__ void saveStripe(const __half *__restrict__ input, B *y, B *mirror, int n, int stride, Fanout fan,
                           int offset) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    int row = blockIdx.y;
    const __half *src = input + size_t(row) * n;
    int cols = Product ? n / 2 : n;
    if (i >= cols)
        return;
    uint4 aRaw = *reinterpret_cast<const uint4 *>(src + i);
    unsigned outWords[4];
    auto toF2 = [](unsigned u) { return __half22float2(*reinterpret_cast<const __half2 *>(&u)); };
    auto pack2 = [](float a, float b) -> unsigned {
        if constexpr (HalfOut) {
            __half2 h = __floats2half2_rn(a, b);
            return *reinterpret_cast<const unsigned *>(&h);
        } else {
            __nv_bfloat162 bf = __floats2bfloat162_rn(a, b);
            return *reinterpret_cast<const unsigned *>(&bf);
        }
    };
    if constexpr (Product) {
        uint4 uRaw = *reinterpret_cast<const uint4 *>(src + i + cols);
        unsigned av[4] = {aRaw.x, aRaw.y, aRaw.z, aRaw.w};
        unsigned uv[4] = {uRaw.x, uRaw.y, uRaw.z, uRaw.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fa = toF2(av[j]), fu = toF2(uv[j]);
            outWords[j] = pack2(float(product(fa.x, fu.x)), float(product(fa.y, fu.y)));
        }
    } else {
        unsigned av[4] = {aRaw.x, aRaw.y, aRaw.z, aRaw.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = toF2(av[j]);
            if constexpr (HalfOut) {
                __nv_bfloat162 bf = __floats2bfloat162_rn(f.x, f.y);
                __half2 h = __float22half2_rn(__bfloat1622float2(bf));
                outWords[j] = *reinterpret_cast<const unsigned *>(&h);
            } else {
                __nv_bfloat162 bf = __floats2bfloat162_rn(f.x, f.y);
                outWords[j] = *reinterpret_cast<const unsigned *>(&bf);
            }
        }
    }
    uint4 v = make_uint4(outWords[0], outWords[1], outWords[2], outWords[3]);
    int dest = row * stride + i;
    *reinterpret_cast<uint4 *>(y + dest) = v;
    if (mirror)
        *reinterpret_cast<uint4 *>(mirror + dest) = v;
    fan.send(offset + dest, v);
}
template <bool FP8, bool Product>
void prefill(Device &d, const B *x, const void *w, const float *s, B *y, int m, int n, int k, int stride,
             B *mirror, bool halfIn, bool halfOut) {
    auto &p = *d.plans;
    if (!halfIn)
        convertInput<<<(m * k + 2047) / 2048, 256, 0, d.stream>>>(x, p.operand(k, FP8), m * k);
    if constexpr (FP8) {
        if (m < ((d.plans->fan.left || p.weightStripe < p.stripe) ? 513 : 512)) {
            const auto *a = halfIn ? reinterpret_cast<const __half *>(x) : p.operand(k, FP8);
            if (m <= 32)
                return fusedPrefill<32, 64, 16, 32, Product>(d, a, w, s, y, m, n, k, stride, mirror, halfOut);
            if (m <= 64) {
                if constexpr (Product)
                    return fusedPrefill<64, 64, 32, 32, true>(d, a, w, s, y, m, n, k, stride, mirror, halfOut);
                else
                    return fusedPrefill<64, 128, 32, 64, false>(d, a, w, s, y, m, n, k, stride, mirror,
                                                                halfOut);
            }
            if constexpr (Product) {
                // A quarter of Gate/Up spans 78 wide tiles, which would
                // leave half the resident CTA slots empty for one row tile.
                if (n == F / 2 && m <= 128)
                    return fusedPrefill<128, 64, 32, 64, true>(d, a, w, s, y, m, n, k, stride, mirror, halfOut);
            }
            return fusedPrefill<128, 128, 64, 64, Product>(d, a, w, s, y, m, n, k, stride, mirror, halfOut);
        }
    }
    if (halfIn && reinterpret_cast<const __half *>(x) != p.operand(k, FP8))
        GPU(cudaMemcpyAsync(p.operand(k, FP8), x, size_t(m) * k * sizeof(B), cudaMemcpyDeviceToDevice,
                            d.stream));
    Fanout scatter = Product ? p.fan : Fanout{};
    if (FP8 && !Product && k != H)
        scatter = p.residual;
    int step = p.step(k);
    const bool tp4 = FP8 && p.computed && mirror && scatter.left;
    const bool tp2 = FP8 && p.computed && mirror && !scatter.left;
    const bool tp1 = FP8 && !mirror && !d.peer && d.gg.target == GGLayout::None && p.weightStripe == p.stripe;
    const bool partnerQkv =
        FP8 && !Product && p.computed && !mirror && d.device >= 2 && k == H && n == Packed / 4;
    const bool tp4Gate = tp4 && Product && n == F / 2;
    const bool tp2Gate = tp2 && Product && n == F;
    const bool tp1Gate = tp1 && Product && n == 2 * F;
    const bool tp1Qkv = tp1 && !Product && k == H && n == Packed;
    if (tp4 && !Product) {
        if (n == H / 4 && k == F)
            step = 1280; // 1280 (idx=4: 87.3 TF) + 384: overlaps NV1 DMA with stripe 2 GEMM
        else if (n == H / 4 && k == Q)
            step = 640; // 640 + 640 + 384: hides both 640-col NV1 DMAs, exposes only 384 cols
    } else if (tp4Gate || tp2Gate || tp1Gate || tp1Qkv || (tp1 && !Product && k == Q && n == H)) {
        step = 5120; // wide stripes using existing p.weight & p.output (0 extra VRAM)
    } else if (FP8 && !Product && p.computed && !mirror && k == H && n == Packed / 2) {
        step = Packed / 2; // 2-card QKV 4352 in 1 stripe
    } else if (partnerQkv) {
        step = 1664; // 1664 (idx=4) + 512 staged in race-free d.t.proj, overlaps NV2 DMA
    }
    // For multi-stripe TP projections, store locally and overlap NVLink
    // copies with the next GEMM. With four ranks, the two attention ranks
    // are y and mirror. Partners 2 and 3 are the two scatter destinations.
    const bool push = FP8 && p.computed && ((mirror && n > step) || partnerQkv);
    B *dstY = partnerQkv ? d.t.proj : y;
    const int dstStride = partnerQkv ? n : stride;
    B *receivers[] = {partnerQkv ? y : mirror, scatter.left, scatter.right};
    if (push && !partnerQkv && scatter.left && d.device >= 2)
        std::swap(dstY, receivers[d.device - 1]);
    for (int start = 0; start < n;) {
        int cols = std::min(step, n - start);
        if (tp4Gate && n - start == 4864)
            cols = 2560; // 5120 + 2560 + 1920 + 384: hides all NV1 DMA, exposes only 192 product cols
        else if (tp4Gate && n - start == 2304)
            cols = 1920;
        else if (tp2Gate && n - start == 4608)
            cols = 3840; // 3x5120 + 3840 + 768: 93.7/92.0 TF + tiny 384-col exposed NV2 DMA
        else if (tp1Gate && n - start == 4096)
            cols = 2560; // 7x5120 + 2560 + 1536
        else if (tp1Qkv && n - start == 3584)
            cols = 3584; // 5120 + 3584 (eliminates 61.7 TF 1024 tail + 1 stripe launch)
        int offset = Product ? start / 2 : start;
        int gap = Product ? (n - cols) / 2 : 0;
        auto *src = static_cast<const char *>(w) + size_t(offset) * k * (FP8 ? 1 : 2);
        expandStripe<FP8>
            <<<dim3((k + 1023) / 1024, cols), 128, 0, d.stream>>>(src, s, p.weight, cols, k, gap, offset);
        p.launch(d, m, cols, k, p.operand(k, FP8));
        int width = Product ? cols / 2 : cols;
        int thr = width <= 512 ? 64 : (width <= 1024 ? 128 : 256);
        dim3 sGrid((width + thr * 8 - 1) / (thr * 8), m);
        if (halfOut)
            saveStripe<Product, true>
                <<<sGrid, thr, 0, d.stream>>>(reinterpret_cast<const __half *>(p.output), dstY + offset,
                                              mirror && !push ? mirror + offset : nullptr, cols, dstStride,
                                              push ? Fanout{} : scatter, offset);
        else
            saveStripe<Product, false>
                <<<sGrid, thr, 0, d.stream>>>(reinterpret_cast<const __half *>(p.output), dstY + offset,
                                              mirror && !push ? mirror + offset : nullptr, cols, dstStride,
                                              push ? Fanout{} : scatter, offset);
        if (push) {
            size_t srcPitch = dstStride * sizeof(B);
            size_t dstPitch = stride * sizeof(B);
            GPU(cudaEventRecord(p.computed, d.stream));
            for (int i = 0; i < 3 && receivers[i]; ++i) {
                auto writer = p.writers[i];
                GPU(cudaStreamWaitEvent(writer, p.computed, 0));
                GPU(cudaMemcpy2DAsync(receivers[i] + offset, dstPitch, dstY + offset, srcPitch,
                                      width * sizeof(B), m, cudaMemcpyDeviceToDevice, writer));
            }
        }
        start += cols;
    }
    if (push)
        for (int i = 0; i < 3 && receivers[i]; ++i) {
            GPU(cudaEventRecord(p.saved[i], p.writers[i]));
            GPU(cudaStreamWaitEvent(d.stream, p.saved[i], 0));
        }
}

void preloadPrefill() {
    // The engine warms 17, 192 and 257 rows. The intermediate 64-row
    // path and large cuBLAS fallback must also be loaded before sealing.
    // Request 96 KB shared-memory carveout for large-tile blockFP8 kernels so
    // Volta fits 2-3 blocks/SM instead of 1 block/SM (48 KB default).
    cudaFuncAttributes attr;
    auto load = [&](auto kernel) { GPU(cudaFuncGetAttributes(&attr, kernel)); };
    auto loadSmem = [&](auto kernel) {
        GPU(cudaFuncGetAttributes(&attr, kernel));
        GPU(cudaFuncSetAttribute(reinterpret_cast<const void *>(kernel),
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    };
    load(blockFP8<32, 64, 16, 32, false>);
    load(blockFP8<32, 64, 16, 32, true>);
    loadSmem(blockFP8<64, 128, 32, 64, false>);
    loadSmem(blockFP8<64, 64, 32, 32, true>);
    loadSmem(blockFP8<128, 128, 64, 64, false>);
    loadSmem(blockFP8<128, 128, 64, 64, true>);
    loadSmem(blockFP8<128, 64, 32, 64, true>);
    load(MusePostNormResidualKernel<true, false, false, MusePair *>);
    load(MusePostNormResidualKernel<true, false, true, std::nullptr_t>);
    load(combineK);
    load(expandStripe<true>);
    load(expandStripe<false>);
    load(saveStripe<true, true>);
    load(saveStripe<true, false>);
    load(saveStripe<false, true>);
    load(saveStripe<false, false>);
}

// Keep a single virtual weight address for each projection. The two outer ranks
// place disjoint rows on their partners, before the first graph capture.
template <class T> __global__ void transposeMiddle(T *v, size_t quarter) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < quarter) {
        T x = v[quarter + i];
        v[quarter + i] = v[2 * quarter + i];
        v[2 * quarter + i] = x;
    }
}
// TP4 Down, GateUp and QKVG store each group of eight output columns in K=64 stripes.
// Each CTA permutes one 16-byte plane (or all four scales) in place.
template <int K, class T, int Planes> __global__ void stripeProjection4(T *data) {
    constexpr int stripes = K / 64;
    static_assert(K % 256 == 0 && H % 32 == 0 && Packed % 32 == 0);
    __shared__ T tile[8 * stripes];
    T *base = data + blockIdx.x * 8 * stripes * Planes + blockIdx.y;
    for (int i = threadIdx.x; i < 8 * stripes; i += blockDim.x)
        tile[i] = base[i * Planes];
    __syncthreads();
    for (int i = threadIdx.x; i < 8 * stripes; i += blockDim.x)
        base[i * Planes] = tile[(i & 7) * stripes + i / 8];
}
static void setupPartner(Device &d, Device &r, bool right) {
    auto *p = r.plans->partner = new DensePlans::Partner;
    Device &a = p->rank;
    a.device = r.device + 2;
    a.nvTarget = r.nvTarget;
    a.nvDraft = r.nvDraft;
    a.draft.capacity = r.draft.capacity;
    const int m = r.plans->maxRows;
    GPU(cudaSetDevice(r.device));
    GPU(cudaEventCreateWithFlags(&p->ready, cudaEventDisableTiming));
    GPU(cudaSetDevice(a.device));
    for (int other : {0, 1, 2, 3}) {
        if (other == a.device)
            continue;
        int can = 0;
        GPU(cudaDeviceCanAccessPeer(&can, a.device, other));
        require(can, "SM70 TP4 requires peer access across all devices");
        auto status = cudaDeviceEnablePeerAccess(other, 0);
        if (status == cudaErrorPeerAccessAlreadyEnabled)
            cudaGetLastError();
        else
            GPU(status);
    }
    GPU(cudaEventCreateWithFlags(&p->done, cudaEventDisableTiming));
    GPU(cudaStreamCreateWithFlags(&a.stream, cudaStreamNonBlocking));
    createPlans(a);
    auto allocate = [&] {
        a.t.blasSpace = p->scratch.take<char>(BlasBytes);
        a.t.x = p->scratch.take<B>(size_t(m) * (d.draft.loaded() ? H * DraftLayers : F));
        a.t.mid = p->scratch.take<B>(size_t(m) * F);
        planTuring(a, p->scratch, m, true, false, true);
        // Four-row verification needs a local KV read on each partner. Only
        // mirror aligned single-slot caches, with a 1 GiB budget per partner.
        const int cap = r.model.layer[3].cap, ring = r.model.layer[0].cap;
        size_t bytes = (size_t(GlobalLayers) * cap + size_t(L - GlobalLayers) * ring) * 2 * D * sizeof(B);
        if (r.nvTarget && d.draft.loaded() && d.batch == 1 && cap > 8192 && !((cap | ring) & 15) &&
            bytes <= (size_t(1) << 30)) {
            for (int i = 0; i < L; ++i)
                a.model.layer[i].cache = p->scratch.take<B>(size_t(r.model.layer[i].cap) * 2 * D);
            a.t.packed = p->scratch.take<B>(8 * (Packed / 2));
            a.t.row = p->scratch.take<Row>(8);
        }
    };
    allocate();
    p->scratch.reserve();
    allocate();
    // During the target pass only the first H columns of the partner
    // input workspace are live. Draft FC is ordered after this pass.
    static_assert(F >= 3 * H);
    a.t.hidden = a.t.x + size_t(m) * H;
    a.t.proj = a.t.hidden + size_t(m) * H;
    GPU(cudaSetDevice(r.device));
    // The checkpoint stores [gate0, gate1, up0, up1]. Each partner
    // consumes its own [gate, up] pair after this in-place permutation.
    auto pair = [&](void *ptr, size_t bytes) {
        size_t q = bytes / (4 * sizeof(uint4));
        transposeMiddle<<<(q + 255) / 256, 256, 0, r.stream>>>(static_cast<uint4 *>(ptr), q);
    };
    constexpr size_t size = size_t(F) * H;
    // Each weight pointer spans two consecutive N/4 shards. Rearrange the
    // two halves in place before capturing any graph, preserving TP offsets.
    auto stripe = [&](auto width, int n, uint8_t *w, uint8_t *s) {
        constexpr int K = decltype(width)::value;
        stripeProjection4<K, uint4, 2><<<dim3(n / 8, 2), 256, 0, r.stream>>>(reinterpret_cast<uint4 *>(w));
        stripeProjection4<K, unsigned, 1><<<n / 8, 256, 0, r.stream>>>(reinterpret_cast<unsigned *>(s));
    };
    auto gatePair = [&](uint8_t *w, uint8_t *scales) {
        pair(w, size_t(F) * (H / 2));
        pair(scales, size_t(F) * (H / 16));
        stripe(std::integral_constant<int, H>{}, F, w, scales);
    };
    if (d.nvTarget) {
        for (auto &l : d.model.layer) {
            stripe(std::integral_constant<int, F>{}, H / 2, right ? l.down.other : l.down.w,
                   right ? l.down.otherS4 : l.down.s4);
            stripe(std::integral_constant<int, H>{}, Packed / 2, right ? l.qkv.other : l.qkv.w,
                   right ? l.qkv.otherS4 : l.qkv.s4);
            auto &w = l.gateup;
            gatePair(right ? w.other : w.w, right ? w.otherS4 : w.s4);
        }
    } else {
        for (auto &l : d.model.layer) {
            auto &w = l.gateup;
            pair(right ? w.other : w.w, size);
            float *s = right ? w.otherScales : w.s;
            constexpr size_t q = size / (128 * 128 * 4);
            transposeMiddle<<<(q + 255) / 256, 256, 0, r.stream>>>(s, q);
            // The partner owns the aligned tail of the weight allocation.
            // Put its scales there once so decode never fetches them over NVLink.
            for (auto matrix : {l.qkv, l.o, l.gateup, l.down}) {
                size_t half = size_t(matrix.n / 4) * matrix.k;
                size_t scales = half / (128 * 128);
                auto *tail = (right ? matrix.other : matrix.w) + 2 * half;
                auto *source = (right ? matrix.otherScales : matrix.s) + scales;
                require((half % VoltaStorage::Page) &&
                            half % VoltaStorage::Page + scales * sizeof(float) <= VoltaStorage::Page,
                        "Insufficient padding for SM70 partner scales");
                GPU(cudaMemcpyAsync(tail, source, scales * sizeof(float), cudaMemcpyDeviceToDevice, r.stream));
                GPU(cudaMemsetAsync(source, 0, scales * sizeof(float), r.stream));
            }
        }
    }
    if (d.draft.loaded()) {
        if (d.nvDraft) {
            for (auto &l : d.draft.layers) {
                stripe(std::integral_constant<int, F>{}, H / 2, right ? l.down4.other : l.down4.w,
                       right ? l.down4.otherS : l.down4.s);
                auto &g = l.gateup4;
                gatePair(right ? g.other : g.w, right ? g.otherS : g.s);
            }
        } else {
            for (auto &l : d.draft.layers)
                pair(right ? l.otherGate : l.gateup, size * sizeof(B));
        }
    }
    GPU(cudaStreamSynchronize(r.stream));
}
} // namespace

// Only publish words on topologies with native atomics on every directed
// link. The ordinary event path remains available outside graph capture.
static void initExchange(Device &d, std::initializer_list<Device *> ranks, int words) {
    const char *blocking = std::getenv("CUDA_LAUNCH_BLOCKING");
    d.plans->peerWords = !blocking || blocking[0] != '1';
    for (auto *rank : ranks) {
        GPU(cudaSetDevice(rank->device));
        for (auto *other : ranks) {
            if (rank == other)
                continue;
            int native = 0;
            GPU(cudaDeviceGetP2PAttribute(&native, cudaDevP2PAttrNativeAtomicSupported, rank->device,
                                          other->device));
            d.plans->peerWords &= native != 0;
        }
        GPU(cudaMemsetAsync(rank->plans->exchange, 0, words * sizeof(uint64_t), rank->stream));
    }
    GPU(cudaSetDevice(d.device));
}

void packTuring(Device &d) {
    require(!d.w8a8, "SM70 does not support W8A8 weights");
    if (!voltaFour()) {
        if (d.sent && d.gg.target == GGLayout::None && d.gg.draft == GGLayout::None)
            initExchange(d, {&d, d.peer}, TotalExchangeWords);
        return;
    }
    int count;
    GPU(cudaGetDeviceCount(&count));
    require(d.sent && d.device == 0 && d.peer->device == 1 && count == 4,
            "SM70 TP4 expects four visible GPUs, --device 0 --tp 1 and bidirectional P2P");
    setupPartner(d, d, false);
    setupPartner(d, *d.peer, true);
    // Each quarter of the gate product is delivered directly to the two
    // attention ranks and both partners. No rank needs to fetch the full
    // intermediate over a single link before the down projection.
    Device &left = d.plans->partner->rank;
    Device &right = d.peer->plans->partner->rank;
    for (auto *r : {&d, d.peer, &left, &right}) {
        GPU(cudaSetDevice(r->device));
        if (r->device < 2) {
            for (int other : {2, 3}) {
                auto status = cudaDeviceEnablePeerAccess(other, 0);
                if (status == cudaErrorPeerAccessAlreadyEnabled)
                    cudaGetLastError();
                else
                    GPU(status);
            }
        }
        int offset = (r->device % 2) * (F / 2) + (r->device / 2) * (F / 4);
        r->plans->fan = {left.t.mid + offset, right.t.mid + offset};
        int col = (r->device % 2) * (H / 2) + (r->device / 2) * (H / 4);
        r->plans->residual = {left.t.proj + col, right.t.proj + col};
        if (r->device < 2) {
            int at = r->device * (Q / 2);
            r->plans->attention = {left.t.mid + at, right.t.mid + at};
        }
    }
    initExchange(d, {&d, d.peer, &left, &right}, TotalExchangeWords);
}

namespace {

// Two warps per column accumulate BF16 products in FP32.
__global__ void bfDot4_2W(const B *__restrict__ x, const B *__restrict__ weights, B *out, int n, int k) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int cIdx = warp >> 1, kPart = warp & 1;
    const int base = blockIdx.x * 4;
    const int col = base + cIdx;
    float sum0 = 0.f, sum1 = 0.f;
    if (col < n) {
        const B *wRow = weights + size_t(col) * k;
#pragma unroll 4
        for (int i = kPart * 256 + lane * 8; i < k; i += 512) {
            uint4 a = __ldg(reinterpret_cast<const uint4 *>(x + i));
            uint4 w = loadStreaming(reinterpret_cast<const uint4 *>(wRow + i));
            float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a.x));
            float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w.x));
            sum0 = fmaf(a0.x, w0.x, sum0);
            sum1 = fmaf(a0.y, w0.y, sum1);
            float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a.y));
            float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w.y));
            sum0 = fmaf(a1.x, w1.x, sum0);
            sum1 = fmaf(a1.y, w1.y, sum1);
            float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a.z));
            float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w.z));
            sum0 = fmaf(a2.x, w2.x, sum0);
            sum1 = fmaf(a2.y, w2.y, sum1);
            float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a.w));
            float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w.w));
            sum0 = fmaf(a3.x, w3.x, sum0);
            sum1 = fmaf(a3.y, w3.y, sum1);
        }
    }
    float sum = sum0 + sum1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    __shared__ float part[4][2];
    __shared__ __align__(8) B packed[4];
    if (lane == 0)
        part[cIdx][kPart] = sum;
    __syncthreads();
    if (threadIdx.x < 4)
        packed[threadIdx.x] = B(part[threadIdx.x][0] + part[threadIdx.x][1]);
    __syncthreads();
    if (base + 4 <= n) {
        if (threadIdx.x == 0)
            *reinterpret_cast<uint2 *>(out + base) = *reinterpret_cast<const uint2 *>(packed);
    } else if (threadIdx.x < n - base) {
        out[base + threadIdx.x] = packed[threadIdx.x];
    }
}

__global__ void bfDot(const B *__restrict__ x, const B *__restrict__ weights, B *out, int n, int k) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int base = blockIdx.x * 8;
    const int col = base + warp;
    float sum0 = 0.f, sum1 = 0.f;
    if (col < n) {
        const B *wRow = weights + size_t(col) * k;
#pragma unroll 4
        for (int i = lane * 8; i < k; i += 256) {
            uint4 a = __ldg(reinterpret_cast<const uint4 *>(x + i));
            uint4 w = *reinterpret_cast<const uint4 *>(wRow + i);
            float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a.x));
            float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w.x));
            sum0 = fmaf(a0.x, w0.x, sum0);
            sum1 = fmaf(a0.y, w0.y, sum1);
            float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a.y));
            float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w.y));
            sum0 = fmaf(a1.x, w1.x, sum0);
            sum1 = fmaf(a1.y, w1.y, sum1);
            float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a.z));
            float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w.z));
            sum0 = fmaf(a2.x, w2.x, sum0);
            sum1 = fmaf(a2.y, w2.y, sum1);
            float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a.w));
            float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w.w));
            sum0 = fmaf(a3.x, w3.x, sum0);
            sum1 = fmaf(a3.y, w3.y, sum1);
        }
    }
    float sum = sum0 + sum1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    __shared__ __align__(16) B packed[8];
    if (lane == 0)
        packed[warp] = B(sum);
    __syncthreads();
    if (base + 8 <= n) {
        if (threadIdx.x == 0)
            *reinterpret_cast<uint4 *>(out + base) = *reinterpret_cast<const uint4 *>(packed);
    } else if (threadIdx.x < n - base) {
        out[base + threadIdx.x] = packed[threadIdx.x];
    }
}

// The TP4 partner owns V followed by all the gates. Deliver its first
// 128 columns straight into the transposed KV tile while the primary
// normalizes Q and K. The partner event now protects attention, not RoPE.
struct ValueTile {
    B *base{}, *tail{};
    const Row *rows{};
    int cap{};
    __device__ void store(int col, B value) const {
        Row r = rows[0];
        int t = r.pos % ((cap + 15) & ~15);
        B *v =
            t >= (cap & ~15) ? tail + (2 * r.slot + 1) * 16 * D : base + (size_t(r.slot) * cap + (t & ~15)) * D;
        reinterpret_cast<__half *>(v)[col * 16 + (t & 15)] = __float2half(float(value));
    }
};

// Each warp streams one output column.
template <int K, bool Product, int Cols, bool CacheV = false, bool Push = false>
__global__ void fp8DotMulti(const B *__restrict__ x, const uint8_t *__restrict__ w,
                            const float *__restrict__ scales, B *out, B *mirror, int cols, Fanout fan = {},
                            ValueTile cache = {}) {
    static_assert(K % 512 == 0 && (Cols == 4 || Cols == 8));
    constexpr int Parts = Product ? 2 : 1;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int base = blockIdx.x * Cols;
    const int col = base + warp;
    const int kBlocks = K >> 7;
    const uint8_t *wPtr[Parts];
    const float *sPtr[Parts];
#pragma unroll
    for (int p = 0; p < Parts; ++p) {
        int row = col + p * cols;
        wPtr[p] = w + size_t(row) * K + lane * 16;
        sPtr[p] = scales + (row >> 7) * kBlocks + (lane >> 3);
    }
    float sum[Parts][2]{};
    constexpr int Unroll = Product ? 2 : 4;
#pragma unroll Unroll
    for (int t = 0; t < K; t += 512) {
        const B *xp = x + t + lane * 16;
        uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(xp));
        uint4 a1 = __ldg(reinterpret_cast<const uint4 *>(xp + 8));
        float2 af0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a0.x));
        float2 af1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a0.y));
        float2 af2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a0.z));
        float2 af3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a0.w));
        float2 af4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a1.x));
        float2 af5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a1.y));
        float2 af6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a1.z));
        float2 af7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a1.w));
        const int sb = t >> 7;
#pragma unroll
        for (int p = 0; p < Parts; ++p) {
            uint4 v = loadStreaming(reinterpret_cast<const uint4 *>(wPtr[p] + t));
            auto scale = __float2half2_rn(__ldg(sPtr[p] + sb) * 256.f);
            uint4 b0, b1;
            fp8Dequant8(v.x, v.y, scale, b0);
            fp8Dequant8(v.z, v.w, scale, b1);
            auto acc2 = [&](float2 af, unsigned hb) {
                float2 bf = __half22float2(*reinterpret_cast<const __half2 *>(&hb));
                sum[p][0] = fmaf(af.x, bf.x, sum[p][0]);
                sum[p][1] = fmaf(af.y, bf.y, sum[p][1]);
            };
            acc2(af0, b0.x);
            acc2(af1, b0.y);
            acc2(af2, b0.z);
            acc2(af3, b0.w);
            acc2(af4, b1.x);
            acc2(af5, b1.y);
            acc2(af6, b1.z);
            acc2(af7, b1.w);
        }
    }
    __shared__ __align__(16) B packed[Cols];
    float ret[Parts];
#pragma unroll
    for (int p = 0; p < Parts; ++p) {
        float s = sum[p][0] + sum[p][1];
#pragma unroll
        for (int d = 16; d; d >>= 1)
            s += __shfl_down_sync(0xffffffffu, s, d);
        ret[p] = s;
    }
    if constexpr (CacheV) {
        static_assert(K == H && !Product && D % Cols == 0);
        if (base < D) {
            if (!lane)
                cache.store(col, B(ret[0]));
            return;
        }
    }
    if (lane == 0)
        packed[warp] = Product ? product(ret[0], ret[1]) : B(ret[0]);
    __syncthreads();
    if (threadIdx.x == 0) {
        if constexpr (Push) {
            static_assert(Cols == 4 && !CacheV);
            sendWord(reinterpret_cast<uint64_t *>(out + base), *reinterpret_cast<uint64_t *>(packed));
        } else if constexpr (Cols == 8) {
            uint4 val = *reinterpret_cast<const uint4 *>(packed);
            *reinterpret_cast<uint4 *>(out + base) = val;
            if (mirror)
                *reinterpret_cast<uint4 *>(mirror + base) = val;
            if constexpr (Product)
                fan.send(base, val);
        } else {
            uint2 val = *reinterpret_cast<const uint2 *>(packed);
            *reinterpret_cast<uint2 *>(out + base) = val;
            if (mirror)
                *reinterpret_cast<uint2 *>(mirror + base) = val;
            if constexpr (Product)
                fan.send(base, val);
        }
    }
}

// Two warps share a column and coalesce 8-byte peer writes.
template <int K, bool Product, int Cols, bool Push = false>
__global__ void fp8DotMulti2W(const B *__restrict__ x, const uint8_t *__restrict__ w,
                              const float *__restrict__ scales, B *out, B *mirror, int cols, Fanout fan = {}) {
    static_assert(K % 512 == 0 && Cols == 4);
    constexpr int Parts = Product ? 2 : 1;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int cIdx = warp >> 1, kPart = warp & 1;
    const int base = blockIdx.x * Cols, col = base + cIdx, kBlocks = K >> 7;
    const uint8_t *wPtr[Parts];
    const float *sPtr[Parts];
#pragma unroll
    for (int p = 0; p < Parts; ++p) {
        int row = col + p * cols;
        wPtr[p] = w + size_t(row) * K + lane * 16;
        sPtr[p] = scales + (row >> 7) * kBlocks + (lane >> 3);
    }
    float sum[Parts][2]{};
#pragma unroll 2
    for (int t = kPart * 512; t < K; t += 1024) {
        const B *xp = x + t + lane * 16;
        uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(xp));
        uint4 a1 = __ldg(reinterpret_cast<const uint4 *>(xp + 8));
        float2 af0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a0.x));
        float2 af1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a0.y));
        float2 af2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a0.z));
        float2 af3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a0.w));
        float2 af4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a1.x));
        float2 af5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a1.y));
        float2 af6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a1.z));
        float2 af7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a1.w));
        const int sb = t >> 7;
#pragma unroll
        for (int p = 0; p < Parts; ++p) {
            uint4 v = loadStreaming(reinterpret_cast<const uint4 *>(wPtr[p] + t));
            auto scale = __float2half2_rn(__ldg(sPtr[p] + sb) * 256.f);
            uint4 b0, b1;
            fp8Dequant8(v.x, v.y, scale, b0);
            fp8Dequant8(v.z, v.w, scale, b1);
            auto acc2 = [&](float2 af, unsigned hb) {
                float2 bf = __half22float2(*reinterpret_cast<const __half2 *>(&hb));
                sum[p][0] = fmaf(af.x, bf.x, sum[p][0]);
                sum[p][1] = fmaf(af.y, bf.y, sum[p][1]);
            };
            acc2(af0, b0.x);
            acc2(af1, b0.y);
            acc2(af2, b0.z);
            acc2(af3, b0.w);
            acc2(af4, b1.x);
            acc2(af5, b1.y);
            acc2(af6, b1.z);
            acc2(af7, b1.w);
        }
    }
    __shared__ float part[Parts][Cols][2];
    __shared__ __align__(8) B packed[Cols];
#pragma unroll
    for (int p = 0; p < Parts; ++p) {
        float s = sum[p][0] + sum[p][1];
#pragma unroll
        for (int d = 16; d; d >>= 1)
            s += __shfl_down_sync(0xffffffffu, s, d);
        if (lane == 0)
            part[p][cIdx][kPart] = s;
    }
    __syncthreads();
    if (threadIdx.x < Cols) {
        int c = threadIdx.x;
        float r0 = part[0][c][0] + part[0][c][1];
        if constexpr (Product) {
            float r1 = part[1][c][0] + part[1][c][1];
            packed[c] = product(r0, r1);
        } else {
            packed[c] = B(r0);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint2 val = *reinterpret_cast<const uint2 *>(packed);
        auto write = [&](B *dst) {
            if constexpr (Push) {
                uint64_t word = (uint64_t(val.y) << 32) | val.x;
                sendWord(reinterpret_cast<uint64_t *>(dst + base), word);
            } else
                *reinterpret_cast<uint2 *>(dst + base) = val;
        };
        write(out);
        if (mirror)
            write(mirror);
        if (Product && fan.left) {
            write(fan.left);
            write(fan.right);
        }
    }
}

// Separate gate and up loops limit register pressure. Stream weights to preserve activations in L2.
template <int K, bool Product, bool Publish = false>
__global__ void fp8Dot(const B *__restrict__ x, const uint8_t *__restrict__ w, const float *__restrict__ scales,
                       B *out, B *mirror, int cols, Fanout fan = {}) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int col = blockIdx.x;
    auto dotRow = [&](int row) {
        float s0 = 0.f, s1 = 0.f;
        const uint8_t *wRow = w + size_t(row) * K;
        const float *sRow = scales + (row >> 7) * (K >> 7);
#pragma unroll 2
        for (int t = threadIdx.x * 16; t < K; t += 4096) {
            uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(x + t));
            uint4 a1 = __ldg(reinterpret_cast<const uint4 *>(x + t + 8));
            uint4 v = loadStreaming(reinterpret_cast<const uint4 *>(wRow + t));
            auto sc = __float2half2_rn(__ldg(sRow + (t >> 7)) * 256.f);
            uint4 b0, b1;
            fp8Dequant8(v.x, v.y, sc, b0);
            fp8Dequant8(v.z, v.w, sc, b1);
            auto acc2 = [&](unsigned ax, unsigned bx) {
                float2 af = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&ax));
                float2 bf = __half22float2(*reinterpret_cast<const __half2 *>(&bx));
                s0 = fmaf(af.x, bf.x, s0);
                s1 = fmaf(af.y, bf.y, s1);
            };
            acc2(a0.x, b0.x);
            acc2(a0.y, b0.y);
            acc2(a0.z, b0.z);
            acc2(a0.w, b0.w);
            acc2(a1.x, b1.x);
            acc2(a1.y, b1.y);
            acc2(a1.z, b1.z);
            acc2(a1.w, b1.w);
        }
        float a = s0 + s1;
#pragma unroll
        for (int d = 16; d; d >>= 1)
            a += __shfl_down_sync(0xffffffffu, a, d);
        return a;
    };
    __shared__ float part[Product ? 2 : 1][8];
    float g = dotRow(col);
    if (lane == 0)
        part[0][warp] = g;
    if constexpr (Product) {
        float u = dotRow(col + cols);
        if (lane == 0)
            part[1][warp] = u;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float r0 = 0.f, r1 = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            r0 += part[0][w];
            if constexpr (Product)
                r1 += part[1][w];
        }
        B val = Product ? product(r0, r1) : B(r0);
        if constexpr (Publish) {
            if constexpr (Product)
                out[col] = val;
            unsigned word = __bfloat16_as_ushort(val) | 0x10000u;
            auto sendU32 = [&](B *dst) {
                auto *slot = reinterpret_cast<unsigned *>(dst) + col;
                asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(slot), "r"(word) : "memory");
            };
            sendU32(mirror);
            if constexpr (Product) {
                if (fan.left) {
                    sendU32(fan.left);
                    sendU32(fan.right);
                }
            }
        } else {
            out[col] = val;
            if (mirror)
                mirror[col] = val;
            if constexpr (Product)
                fan.send(col, val);
        }
    }
}
// An SM70 warp contains four independent octets. Each octet computes
// an 8x8 dot tile on a disjoint K range, sharing the same activation
// fragment between the gate and up projections.
__device__ __forceinline__ void mma8(float *acc, uint2 a, uint2 w) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]),
                   "+f"(acc[6]), "+f"(acc[7])
                 : "r"(a.x), "r"(a.y), "r"(w.x), "r"(w.y));
}
#include "nvfp4_70.cuh"

// Coalesced-load FP8 batchDot: each warp loads 512 contiguous FP8 bytes of one
// row per iteration into padded shared memory (eliminating 8-way LSU replay),
// then consumes 64 K elements in two 8-element steps (keeping live regs <= 80
// for 3 blocks/SM on M=16). TwoCols=true shares activations 2x and shares one
// 128-row scale across 16 output columns.
template <bool Product, bool TwoCols, int Fixed, int Rows, int MinBlocks = 1, bool Push = false>
__global__ __launch_bounds__(256, MinBlocks) void batchDotCoal(const B *__restrict__ x,
                                                               const uint8_t *__restrict__ w,
                                                               const float *__restrict__ scales, B *out, int m,
                                                               int n, int stride, B *mirror, Fanout fan = {}) {
    static_assert(Fixed % 512 == 0 && !(Product && TwoCols));
    constexpr int Warps = 8, Parts = (Product || TwoCols) ? 2 : 1, Tiles = Rows / 8;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int octet = (lane >> 2) & 3, r = (lane & 3) + ((lane & 16) >> 2);
    const int base = blockIdx.x * (TwoCols ? 16 : 8);
    const int row0 = min(int(blockIdx.y * Rows) + r, m - 1);
    const int row1 = Tiles == 2 ? min(int(blockIdx.y * Rows) + r + 8, m - 1) : row0;
    const int colOff = Product ? (n / 2) : 8;
    const uint8_t *wLoad0 = w + size_t(base + warp) * Fixed + lane * 16;
    const uint8_t *wLoad1 = (Parts == 2) ? (w + size_t(base + warp + colOff) * Fixed + lane * 16) : nullptr;
    const int sBase0 = (base >> 7) * (Fixed >> 7);
    const int sBase1 = Product ? ((base + n / 2) >> 7) * (Fixed >> 7) : sBase0;
    const int smIdx = warp * 4 + octet;

    union {
        uint4 wbuf[Parts][8][33];
        float sums[Parts][Warps][Rows * 8];
    } __shared__ smem;
    float acc[Tiles][Parts][8]{};

#pragma unroll 1
    for (int baseK = 0; baseK < Fixed; baseK += 512) {
        smem.wbuf[0][warp][lane] = loadStreaming(reinterpret_cast<const uint4 *>(wLoad0 + baseK));
        if constexpr (Parts == 2)
            smem.wbuf[1][warp][lane] = loadStreaming(reinterpret_cast<const uint4 *>(wLoad1 + baseK));
        __syncthreads();
        int offset = baseK + warp * 64 + octet * 16;
        int sOff = (baseK >> 7) + (warp >> 1);
        auto sc0 = __float2half2_rn(__ldg(scales + sBase0 + sOff) * 256.f);
        auto sc1 = Product ? __float2half2_rn(__ldg(scales + sBase1 + sOff) * 256.f) : sc0;
        {
            uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(x + row0 * Fixed + offset));
            uint4 a1;
            if constexpr (Tiles == 2)
                a1 = __ldg(reinterpret_cast<const uint4 *>(x + row1 * Fixed + offset));
            uint2 raw0 = *reinterpret_cast<const uint2 *>(&smem.wbuf[0][r][smIdx].x);
            uint4 b;
            fp8Dequant8(raw0.x, raw0.y, sc0, b);
            mma8(acc[0][0], make_uint2(a0.x, a0.y), make_uint2(b.x, b.y));
            mma8(acc[0][0], make_uint2(a0.z, a0.w), make_uint2(b.z, b.w));
            if constexpr (Tiles == 2) {
                mma8(acc[1][0], make_uint2(a1.x, a1.y), make_uint2(b.x, b.y));
                mma8(acc[1][0], make_uint2(a1.z, a1.w), make_uint2(b.z, b.w));
            }
            if constexpr (Parts == 2) {
                uint2 raw1 = *reinterpret_cast<const uint2 *>(&smem.wbuf[1][r][smIdx].x);
                fp8Dequant8(raw1.x, raw1.y, sc1, b);
                mma8(acc[0][1], make_uint2(a0.x, a0.y), make_uint2(b.x, b.y));
                mma8(acc[0][1], make_uint2(a0.z, a0.w), make_uint2(b.z, b.w));
                if constexpr (Tiles == 2) {
                    mma8(acc[1][1], make_uint2(a1.x, a1.y), make_uint2(b.x, b.y));
                    mma8(acc[1][1], make_uint2(a1.z, a1.w), make_uint2(b.z, b.w));
                }
            }
        }
        {
            uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(x + row0 * Fixed + offset + 8));
            uint4 a1;
            if constexpr (Tiles == 2)
                a1 = __ldg(reinterpret_cast<const uint4 *>(x + row1 * Fixed + offset + 8));
            uint2 raw0 = *reinterpret_cast<const uint2 *>(&smem.wbuf[0][r][smIdx].z);
            uint4 b;
            fp8Dequant8(raw0.x, raw0.y, sc0, b);
            mma8(acc[0][0], make_uint2(a0.x, a0.y), make_uint2(b.x, b.y));
            mma8(acc[0][0], make_uint2(a0.z, a0.w), make_uint2(b.z, b.w));
            if constexpr (Tiles == 2) {
                mma8(acc[1][0], make_uint2(a1.x, a1.y), make_uint2(b.x, b.y));
                mma8(acc[1][0], make_uint2(a1.z, a1.w), make_uint2(b.z, b.w));
            }
            if constexpr (Parts == 2) {
                uint2 raw1 = *reinterpret_cast<const uint2 *>(&smem.wbuf[1][r][smIdx].z);
                fp8Dequant8(raw1.x, raw1.y, sc1, b);
                mma8(acc[0][1], make_uint2(a0.x, a0.y), make_uint2(b.x, b.y));
                mma8(acc[0][1], make_uint2(a0.z, a0.w), make_uint2(b.z, b.w));
                if constexpr (Tiles == 2) {
                    mma8(acc[1][1], make_uint2(a1.x, a1.y), make_uint2(b.x, b.y));
                    mma8(acc[1][1], make_uint2(a1.z, a1.w), make_uint2(b.z, b.w));
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int p = 0; p < Parts; ++p)
#pragma unroll
        for (int t = 0; t < Tiles; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = acc[t][p][i];
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                int rr = (r & 5) + (i & 2), cc = (r & 2) + (i & 5);
                if (octet == 0)
                    smem.sums[p][warp][t * 64 + rr * 8 + cc] = v;
            }
    __syncthreads();
    int i = threadIdx.x, rr = blockIdx.y * Rows + (i >> 3);
    if (i < Rows * 8) {
        if constexpr (TwoCols) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                float v = 0.f;
#pragma unroll
                for (int j = 0; j < Warps; ++j)
                    v += smem.sums[p][j][i];
                B res = B(v);
                unsigned u = *reinterpret_cast<const uint16_t *>(&res);
                unsigned u1 = __shfl_down_sync(0xffffffffu, u, 1, 8);
                unsigned p0 = u | (u1 << 16);
                unsigned p1 = __shfl_down_sync(0xffffffffu, p0, 2, 8);
                unsigned p2 = __shfl_down_sync(0xffffffffu, p0, 4, 8);
                unsigned p3 = __shfl_down_sync(0xffffffffu, p1, 4, 8);
                if ((i & 7) == 0 && rr < m) {
                    uint4 vec = make_uint4(p0, p1, p2, p3);
                    int idx = rr * stride + base + p * 8;
                    if (out)
                        *reinterpret_cast<uint4 *>(out + idx) = vec;
                    if (mirror) {
                        if constexpr (Push)
                            sendVec16(mirror + idx, vec);
                        else
                            *reinterpret_cast<uint4 *>(mirror + idx) = vec;
                    }
                }
            }
        } else {
            float v[Parts]{};
#pragma unroll
            for (int p = 0; p < Parts; ++p)
#pragma unroll
                for (int j = 0; j < Warps; ++j)
                    v[p] += smem.sums[p][j][i];
            B result;
            if constexpr (Product) {
                result = product(v[0], v[1]);
                __half h = __float2half(float(result));
                result = *reinterpret_cast<B *>(&h);
            } else {
                result = B(v[0]);
            }
            unsigned u = *reinterpret_cast<const uint16_t *>(&result);
            unsigned u1 = __shfl_down_sync(0xffffffffu, u, 1, 8);
            unsigned p0 = u | (u1 << 16);
            unsigned p1 = __shfl_down_sync(0xffffffffu, p0, 2, 8);
            unsigned p2 = __shfl_down_sync(0xffffffffu, p0, 4, 8);
            unsigned p3 = __shfl_down_sync(0xffffffffu, p1, 4, 8);
            if ((i & 7) == 0 && rr < m) {
                uint4 vec = make_uint4(p0, p1, p2, p3);
                int idx = rr * stride + base;
                if (out)
                    *reinterpret_cast<uint4 *>(out + idx) = vec;
                if (mirror) {
                    if constexpr (Push)
                        sendVec16(mirror + idx, vec);
                    else
                        *reinterpret_cast<uint4 *>(mirror + idx) = vec;
                }
                if constexpr (Product) {
                    if constexpr (Push) {
                        if (fan.left) {
                            sendVec16(fan.left + idx, vec);
                            sendVec16(fan.right + idx, vec);
                        }
                    } else {
                        fan.send(idx, vec);
                    }
                }
            }
        }
    }
}

// Double-buffer BF16 tiles and accumulate the converted FP16 operands in FP32.
template <bool Product, bool TwoCols, int Fixed, int Rows, int MinBlocks = 3>
__global__ __launch_bounds__(256, MinBlocks) void batchDotCoalBF16(const B *__restrict__ x,
                                                                   const B *__restrict__ w, B *out, int m,
                                                                   int n, int stride, B *mirror,
                                                                   Fanout fan = {}) {
    static_assert(Fixed % 256 == 0 && !(Product && TwoCols));
    constexpr int Warps = 8, Parts = (Product || TwoCols) ? 2 : 1, Tiles = Rows / 8;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int octet = (lane >> 2) & 3, r = (lane & 3) + ((lane & 16) >> 2);
    const int base = blockIdx.x * (TwoCols ? 16 : 8);
    const int row0 = min(int(blockIdx.y * Rows) + r, m - 1);
    const int row1 = Tiles == 2 ? min(int(blockIdx.y * Rows) + r + 8, m - 1) : row0;
    const int colOff = Product ? (n / 2) : 8;
    const B *wLoad0 = w + size_t(base + warp) * Fixed + lane * 8;
    const B *wLoad1 = (Parts == 2) ? (w + size_t(base + warp + colOff) * Fixed + lane * 8) : nullptr;
    const int stCol = lane ^ ((warp & 3) << 1);
    const int ldCol = (warp * 4 + octet) ^ ((r & 3) << 1);

    union {
        uint4 wbuf[2][Parts][8][32];
        float sums[Parts][Warps][Rows * 8];
    } __shared__ smem;
    float acc[Tiles][Parts][8]{};

    smem.wbuf[0][0][warp][stCol] = bf16x8ToHalf(loadStreaming(reinterpret_cast<const uint4 *>(wLoad0)));
    if constexpr (Parts == 2)
        smem.wbuf[0][1][warp][stCol] = bf16x8ToHalf(loadStreaming(reinterpret_cast<const uint4 *>(wLoad1)));
    __syncthreads();

    int stage = 0;
#pragma unroll 1
    for (int baseK = 0; baseK < Fixed; baseK += 256) {
        uint4 next0{}, next1{};
        const bool hasNext = (baseK + 256 < Fixed);
        if (hasNext) {
            next0 = loadStreaming(reinterpret_cast<const uint4 *>(wLoad0 + baseK + 256));
            if constexpr (Parts == 2)
                next1 = loadStreaming(reinterpret_cast<const uint4 *>(wLoad1 + baseK + 256));
        }
        int offset = baseK + warp * 32 + octet * 8;
        uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(x + row0 * Fixed + offset));
        uint4 a1;
        if constexpr (Tiles == 2)
            a1 = __ldg(reinterpret_cast<const uint4 *>(x + row1 * Fixed + offset));
        uint4 b0 = smem.wbuf[stage][0][r][ldCol];
        mma8(acc[0][0], make_uint2(a0.x, a0.y), make_uint2(b0.x, b0.y));
        mma8(acc[0][0], make_uint2(a0.z, a0.w), make_uint2(b0.z, b0.w));
        if constexpr (Tiles == 2) {
            mma8(acc[1][0], make_uint2(a1.x, a1.y), make_uint2(b0.x, b0.y));
            mma8(acc[1][0], make_uint2(a1.z, a1.w), make_uint2(b0.z, b0.w));
        }
        if constexpr (Parts == 2) {
            uint4 b1 = smem.wbuf[stage][1][r][ldCol];
            mma8(acc[0][1], make_uint2(a0.x, a0.y), make_uint2(b1.x, b1.y));
            mma8(acc[0][1], make_uint2(a0.z, a0.w), make_uint2(b1.z, b1.w));
            if constexpr (Tiles == 2) {
                mma8(acc[1][1], make_uint2(a1.x, a1.y), make_uint2(b1.x, b1.y));
                mma8(acc[1][1], make_uint2(a1.z, a1.w), make_uint2(b1.z, b1.w));
            }
        }
        if (hasNext) {
            stage ^= 1;
            smem.wbuf[stage][0][warp][stCol] = bf16x8ToHalf(next0);
            if constexpr (Parts == 2)
                smem.wbuf[stage][1][warp][stCol] = bf16x8ToHalf(next1);
            __syncthreads();
        }
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < Parts; ++p)
#pragma unroll
        for (int t = 0; t < Tiles; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = acc[t][p][i];
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                int rr = (r & 5) + (i & 2), cc = (r & 2) + (i & 5);
                if (octet == 0)
                    smem.sums[p][warp][t * 64 + rr * 8 + cc] = v;
            }
    __syncthreads();
    int i = threadIdx.x, rr = blockIdx.y * Rows + (i >> 3);
    if (i < Rows * 8) {
        if constexpr (Product) {
            float v0 = 0.f, v1 = 0.f;
#pragma unroll
            for (int j = 0; j < Warps; ++j) {
                v0 += smem.sums[0][j][i];
                v1 += smem.sums[1][j][i];
            }
            B res = product(v0, v1);
            if (m > 1) {
                __half h = __float2half(float(res));
                res = *reinterpret_cast<B *>(&h);
            }
            unsigned u = *reinterpret_cast<const uint16_t *>(&res);
            unsigned u1 = __shfl_down_sync(0xffffffffu, u, 1, 8);
            unsigned p0 = u | (u1 << 16);
            unsigned p1 = __shfl_down_sync(0xffffffffu, p0, 2, 8);
            unsigned p2 = __shfl_down_sync(0xffffffffu, p0, 4, 8);
            unsigned p3 = __shfl_down_sync(0xffffffffu, p1, 4, 8);
            if ((i & 7) == 0 && rr < m) {
                uint4 vec = make_uint4(p0, p1, p2, p3);
                int idx = rr * stride + base;
                *reinterpret_cast<uint4 *>(out + idx) = vec;
                if (mirror)
                    *reinterpret_cast<uint4 *>(mirror + idx) = vec;
                fan.send(idx, vec);
            }
        } else {
#pragma unroll
            for (int p = 0; p < Parts; ++p) {
                float v = 0.f;
#pragma unroll
                for (int j = 0; j < Warps; ++j)
                    v += smem.sums[p][j][i];
                B res = B(v);
                unsigned u = *reinterpret_cast<const uint16_t *>(&res);
                unsigned u1 = __shfl_down_sync(0xffffffffu, u, 1, 8);
                unsigned p0 = u | (u1 << 16);
                unsigned p1 = __shfl_down_sync(0xffffffffu, p0, 2, 8);
                unsigned p2 = __shfl_down_sync(0xffffffffu, p0, 4, 8);
                unsigned p3 = __shfl_down_sync(0xffffffffu, p1, 4, 8);
                if ((i & 7) == 0 && rr < m) {
                    uint4 vec = make_uint4(p0, p1, p2, p3);
                    int idx = rr * stride + base + p * 8;
                    *reinterpret_cast<uint4 *>(out + idx) = vec;
                    if (mirror)
                        *reinterpret_cast<uint4 *>(mirror + idx) = vec;
                }
            }
        }
    }
}

// One weight vector feeds one or two independent 8-row MMA groups.
template <bool FP8, bool Product, int Warps, int Fixed = 0, int Unroll = 1, int Rows = 8, bool Push = false>
__device__ __forceinline__ void batchDotImpl(const B *__restrict__ x, const void *__restrict__ w,
                                             const float *__restrict__ scales, B *out, int m, int n, int width,
                                             int stride, B *mirror, Fanout fan) {
    const int k = Fixed ? Fixed : width;
    constexpr int Parts = Product ? 2 : 1;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int octet = (lane >> 2) & 3;
    const int r = (lane & 3) + ((lane & 16) >> 2);
    const int base = blockIdx.x * 8;
    constexpr int Tiles = Rows / 8;
    static_assert((Rows == 8 || Rows == 16) && Warps * 32 >= Rows * 8);
    int row[Tiles];
#pragma unroll
    for (int t = 0; t < Tiles; ++t)
        row[t] = min(int(blockIdx.y * Rows) + r + t * 8, m - 1);
    const int c = base + r;
    float acc[Tiles][Parts][8]{};
#pragma unroll Unroll
    for (int offset = warp * 64 + octet * 16; offset < k; offset += Warps * 64) {
        uint4 a[Tiles][2], b[Parts][2];
#pragma unroll
        for (int p = 0; p < Parts; ++p) {
            int col = c + p * (n / 2);
            int index = col * k + offset;
            if constexpr (FP8) {
                const auto *src = static_cast<const uint8_t *>(w) + index;
                uint4 raw = *reinterpret_cast<const uint4 *>(src);
                uint2 u = make_uint2(raw.x, raw.y);
                uint2 v = make_uint2(raw.z, raw.w);
                auto scale = __float2half2_rn(scales[col / 128 * (k / 128) + offset / 128] * 256.f);
                fp8Dequant8(u.x, u.y, scale, b[p][0]);
                fp8Dequant8(v.x, v.y, scale, b[p][1]);
            } else {
                const auto *src = static_cast<const B *>(w) + index;
                b[p][0] = bf16x8ToHalf(*reinterpret_cast<const uint4 *>(src));
                b[p][1] = bf16x8ToHalf(*reinterpret_cast<const uint4 *>(src + 8));
            }
        }
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            auto *src = x + row[t] * k + offset;
            a[t][0] = *reinterpret_cast<const uint4 *>(src);
            a[t][1] = *reinterpret_cast<const uint4 *>(src + 8);
        }
#pragma unroll
        for (int step = 0; step < 2; ++step) {
#pragma unroll
            for (int p = 0; p < Parts; ++p) {
                uint4 v = b[p][step];
#pragma unroll
                for (int t = 0; t < Tiles; ++t) {
                    uint4 u = a[t][step];
                    mma8(acc[t][p], make_uint2(u.x, u.y), make_uint2(v.x, v.y));
                    mma8(acc[t][p], make_uint2(u.z, u.w), make_uint2(v.z, v.w));
                }
            }
        }
    }
    __shared__ float sums[Parts][Warps][Rows * 8];
#pragma unroll
    for (int p = 0; p < Parts; ++p)
#pragma unroll
        for (int t = 0; t < Tiles; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = acc[t][p][i];
                v += __shfl_xor_sync(0xffffffff, v, 4);
                v += __shfl_xor_sync(0xffffffff, v, 8);
                int rr = (r & 5) + (i & 2);
                int cc = (r & 2) + (i & 5);
                if (octet == 0)
                    sums[p][warp][t * 64 + rr * 8 + cc] = v;
            }
    __syncthreads();
    int i = threadIdx.x;
    int rr = blockIdx.y * Rows + i / 8;
    if (i < Rows * 8) {
        float v[Parts]{};
#pragma unroll
        for (int p = 0; p < Parts; ++p)
#pragma unroll
            for (int j = 0; j < Warps; ++j)
                v[p] += sums[p][j][i];
        B result;
        if constexpr (Product) {
            result = product(v[0], v[1]);
            if (FP8 || m > 1) {
                __half h = __float2half(float(result));
                result = *reinterpret_cast<B *>(&h);
            }
        } else {
            result = B(v[0]);
        }
        unsigned u = *reinterpret_cast<const uint16_t *>(&result);
        unsigned u1 = __shfl_down_sync(0xffffffffu, u, 1, 8);
        unsigned p0 = u | (u1 << 16);
        unsigned p1 = __shfl_down_sync(0xffffffffu, p0, 2, 8);
        unsigned p2 = __shfl_down_sync(0xffffffffu, p0, 4, 8);
        unsigned p3 = __shfl_down_sync(0xffffffffu, p1, 4, 8);
        if ((i & 7) == 0 && rr < m) {
            uint4 vec = make_uint4(p0, p1, p2, p3);
            int idx = rr * stride + base;
            if (out)
                *reinterpret_cast<uint4 *>(out + idx) = vec;
            if (mirror) {
                if constexpr (Push)
                    sendVec16(mirror + idx, vec);
                else
                    *reinterpret_cast<uint4 *>(mirror + idx) = vec;
            }
            if constexpr (Product) {
                if constexpr (Push) {
                    if (fan.left) {
                        sendVec16(fan.left + idx, vec);
                        sendVec16(fan.right + idx, vec);
                    }
                } else {
                    fan.send(idx, vec);
                }
            }
        }
    }
}
template <bool FP8, bool Product, int Warps, int Fixed = 0, int Unroll = 1, int Rows = 8, bool Push = false>
__global__ void batchDot(const B *__restrict__ x, const void *__restrict__ w, const float *__restrict__ scales,
                         B *out, int m, int n, int width, int stride, B *mirror, Fanout fan = {}) {
    batchDotImpl<FP8, Product, Warps, Fixed, Unroll, Rows, Push>(x, w, scales, out, m, n, width, stride, mirror,
                                                                 fan);
}
// The other three ranks publish their BF16 output to rank 0. The old
// GateUp slots are free after the previous Down join. The next fork is
// ordered after this kernel has consumed and cleared all three shards.
constexpr int DynamicUnroll = H / (8 * 64);
__global__ void draftDynamicReceive(const B *x, const B *w, B *y, uint64_t *slots) {
    static_assert(Dynamic % 32 == 0 && H % 512 == 0);
    constexpr int cols = Dynamic / 4, group = cols / 8;
    if (blockIdx.x < group) {
        batchDotImpl<false, false, 8, H, DynamicUnroll, 8, false>(x, w, nullptr, y, 8, cols, H, Dynamic,
                                                                  nullptr, {});
    } else {
        int i = (blockIdx.x - group) * 256 + threadIdx.x;
        if (i < 8 * 3 * group) {
            int row = i / (3 * group);
            int v = i + (row + 1) * group; // skip rank 0 in every row
            reinterpret_cast<uint4 *>(y)[v] = takeVec16(slots + 2 * v);
        }
    }
}

template <bool FP8, bool Product = false, bool Push = false>
void localLinear(Device &d, const B *x, const void *w, const float *s, B *y, int m, int n, int k, int stride,
                 B *mirror = nullptr, bool halfIn = false, bool halfOut = false, Fanout fanOverride = {},
                 bool useFanOverride = false) {
    if (m > TuringSmallRows)
        return prefill<FP8, Product>(d, x, w, s, y, m, n, k, stride, mirror, halfIn, halfOut);
    if constexpr (FP8) {
        if (m == 1) {
            int cols = Product ? n / 2 : n;
            auto *weight = static_cast<const uint8_t *>(w);
            if constexpr (Product)
                fp8Dot<H, true><<<cols, 256, 0, d.stream>>>(x, weight, s, y, mirror, cols, d.plans->fan);
            else if (d.plans->fan.left && k == H)
                fp8DotMulti<H, false, 4><<<cols / 4, 128, 0, d.stream>>>(x, weight, s, y, nullptr, cols);
            else if (k == F)
                fp8Dot<F, false><<<cols, 256, 0, d.stream>>>(x, weight, s, y, nullptr, cols);
            else if (k == H)
                fp8Dot<H, false><<<cols, 256, 0, d.stream>>>(x, weight, s, y, nullptr, cols);
            else
                fp8Dot<Q, false><<<cols, 256, 0, d.stream>>>(x, weight, s, y, nullptr, cols);
            return;
        }
    } else if (!Product && m == 1) {
        const auto *src = static_cast<const B *>(w);
        if (k >= 512 && (k & 7) == 0 && n >= 1024)
            bfDot4_2W<<<(n + 3) / 4, 256, 0, d.stream>>>(x, src, y, n, k);
        else
            bfDot<<<(n + 7) / 8, 256, 0, d.stream>>>(x, src, y, n, k);
        return;
    }
    if (!halfIn) {
        convertInput<<<(m * k + 2047) / 2048, 256, 0, d.stream>>>(x, d.plans->operand(k), m * k);
        x = reinterpret_cast<B *>(d.plans->operand(k));
    }
    Fanout fan = useFanOverride ? fanOverride : d.plans->fan;
    auto run = [&](auto rows) {
        constexpr int M = decltype(rows)::value;
        dim3 grid(n / (Product ? 16 : 8), (m + M - 1) / M);
        if constexpr (FP8) {
            auto *weight = static_cast<const uint8_t *>(w);
            if constexpr (Product) {
                if constexpr (M == 16)
                    batchDotCoal<true, false, H, 16, 3, Push>
                        <<<grid, 256, 0, d.stream>>>(x, weight, s, y, m, n, stride, mirror, fan);
                else
                    batchDotCoal<true, false, H, 8, 4, Push>
                        <<<grid, 256, 0, d.stream>>>(x, weight, s, y, m, n, stride, mirror, fan);
            } else if (k == F) {
                if (n >= H / 2 && (n & 15) == 0) {
                    dim3 grid2(n / 16, (m + M - 1) / M);
                    batchDotCoal<false, true, F, M, M == 8 ? 4 : 3, Push>
                        <<<grid2, 256, 0, d.stream>>>(x, weight, s, y, m, n, stride, mirror);
                } else {
                    batchDot<true, false, 8, F, M == 8 ? 1 : 4, M, Push>
                        <<<grid, 256, 0, d.stream>>>(x, w, s, y, m, n, k, stride, mirror);
                }
            } else if (k == H) {
                dim3 grid2(n / 16, (m + M - 1) / M);
                if constexpr (M == 16) {
                    if (n > H / 2)
                        batchDotCoal<false, true, H, 16, 3, Push>
                            <<<grid2, 256, 0, d.stream>>>(x, weight, s, y, m, n, stride, mirror);
                    else
                        batchDotCoal<false, true, H, 16, 1, Push>
                            <<<grid2, 256, 0, d.stream>>>(x, weight, s, y, m, n, stride, mirror);
                } else
                    batchDotCoal<false, true, H, 8, 4, Push>
                        <<<grid2, 256, 0, d.stream>>>(x, weight, s, y, m, n, stride, mirror);
            } else {
                if (n >= H / 2 && (n & 15) == 0) {
                    dim3 grid2(n / 16, (m + M - 1) / M);
                    batchDotCoal<false, true, Q, M, M == 8 ? 4 : 3, Push>
                        <<<grid2, 256, 0, d.stream>>>(x, weight, s, y, m, n, stride, mirror);
                } else {
                    batchDot<true, false, 8, Q, M == 8 ? 1 : 4, M, Push>
                        <<<grid, 256, 0, d.stream>>>(x, w, s, y, m, n, k, stride, mirror);
                }
            }
        } else {
            const auto *weight = static_cast<const B *>(w);
            if constexpr (!Product) {
                auto launchBF = [&](auto fixedTag) {
                    constexpr int K = decltype(fixedTag)::value;
                    bool useCoal2 =
                        (n & 15) == 0 && ((K == H && M == 16 && n >= DraftQKV / 2) || (K != H && n >= H / 2));
                    if (useCoal2) {
                        dim3 grid2(n / 16, (m + M - 1) / M);
                        batchDotCoalBF16<false, true, K, M, M == 8 ? 4 : 3>
                            <<<grid2, 256, 0, d.stream>>>(x, weight, y, m, n, stride, mirror);
                    } else {
                        batchDot<false, false, 8, K, 1, M>
                            <<<grid, 256, 0, d.stream>>>(x, w, nullptr, y, m, n, k, stride, mirror, fan);
                    }
                };
                if (k == H)
                    launchBF(std::integral_constant<int, H>{});
                else if (k == F)
                    launchBF(std::integral_constant<int, F>{});
                else if (k == Q)
                    launchBF(std::integral_constant<int, Q>{});
                else if (k == H * DraftLayers)
                    launchBF(std::integral_constant<int, H * DraftLayers>{});
                else
                    batchDot<false, false, 4, 0, 1, M>
                        <<<grid, 128, 0, d.stream>>>(x, w, nullptr, y, m, n, k, stride, mirror, fan);
            } else if ((n & 15) == 0) {
                batchDotCoalBF16<true, false, H, M, M == 8 ? 4 : 3>
                    <<<grid, 256, 0, d.stream>>>(x, weight, y, m, n, stride, mirror, fan);
            } else {
                batchDot<false, true, 8, H, 1, M>
                    <<<grid, 256, 0, d.stream>>>(x, w, nullptr, y, m, n, k, stride, mirror, fan);
            }
        }
    };
    if (m <= 8)
        run(std::integral_constant<int, 8>{});
    else
        run(std::integral_constant<int, 16>{});
}

template <bool Product, bool Target = false>
void prefillNVFP4(Device &d, const B *x, const uint8_t *w, const uint8_t *s, float scale2, B *y, int m, int n,
                  int k, int stride, B *mirror, bool halfIn, bool halfOut) {
    auto &p = *d.plans;
    if (!halfIn)
        convertInput<<<(m * k + 2047) / 2048, 256, 0, d.stream>>>(x, p.operand(k, Target), m * k);
    if (halfIn && reinterpret_cast<const __half *>(x) != p.operand(k, Target))
        GPU(cudaMemcpyAsync(p.operand(k, Target), x, size_t(m) * k * sizeof(B), cudaMemcpyDeviceToDevice,
                            d.stream));
    Fanout scatter = Product ? p.fan : Fanout{};
    if (Target && !Product && k != H)
        scatter = p.residual;
    int step = p.step(k);
    const bool tp4 = Target && p.computed && mirror && scatter.left;
    const bool tp2 = Target && p.computed && mirror && !scatter.left;
    const bool tp1 =
        Target && !mirror && !d.peer && d.gg.target == GGLayout::None && p.weightStripe == p.stripe;
    const bool partnerQkv =
        Target && !Product && p.computed && !mirror && d.device >= 2 && k == H && n == Packed / 4;
    const bool tp4Gate = tp4 && Product && n == F / 2;
    const bool tp2Gate = tp2 && Product && n == F;
    const bool tp1Gate = tp1 && Product && n == 2 * F;
    const bool tp1Qkv = tp1 && !Product && k == H && n == Packed;
    if (tp4 && !Product) {
        if (n == H / 4 && k == F)
            step = 1280;
        else if (n == H / 4 && k == Q)
            step = 640;
    } else if (tp4Gate || tp2Gate || tp1Gate || tp1Qkv || (tp1 && !Product && k == Q && n == H)) {
        step = 5120;
    } else if (Target && !Product && p.computed && !mirror && k == H && n == Packed / 2) {
        step = Packed / 2;
    } else if (partnerQkv) {
        step = 1664;
    }
    const bool push = Target && p.computed && ((mirror && n > step) || partnerQkv);
    B *dstY = partnerQkv ? d.t.proj : y;
    const int dstStride = partnerQkv ? n : stride;
    B *receivers[] = {partnerQkv ? y : mirror, scatter.left, scatter.right};
    if (push && !partnerQkv && scatter.left && d.device >= 2)
        std::swap(dstY, receivers[d.device - 1]);
    for (int start = 0; start < n;) {
        int cols = std::min(step, n - start);
        if (tp4Gate && n - start == 4864)
            cols = 2560;
        else if (tp4Gate && n - start == 2304)
            cols = 1920;
        else if (tp2Gate && n - start == 4608)
            cols = 3840;
        else if (tp1Gate && n - start == 4096)
            cols = 2560;
        else if (tp1Qkv && n - start == 3584)
            cols = 3584;
        int offset = Product ? start / 2 : start;
        int gap = Product ? (n - cols) / 2 : 0;
        const uint8_t *wSrc = w + size_t(offset) * (k >> 1);
        const uint8_t *sSrc = s + size_t(offset) * (k >> 4);
        if ((k == F && n == H / 4) || (Product && n == F / 2) || (Target && k == H && n == Packed / 4))
            expandStripeNVFP4<true>
                <<<dim3(k / 256, cols / 8), 128, 0, d.stream>>>(wSrc, sSrc, p.weight, cols, k, gap);
        else
            expandStripeNVFP4<false>
                <<<dim3((k + 2047) / 2048, cols), 128, 0, d.stream>>>(wSrc, sSrc, p.weight, cols, k, gap);
        p.launchScaled(d, m, cols, k, p.operand(k, Target), scale2 * 256.f);
        int width = Product ? cols / 2 : cols;
        int thr = width <= 512 ? 64 : (width <= 1024 ? 128 : 256);
        dim3 sGrid((width + thr * 8 - 1) / (thr * 8), m);
        if (halfOut)
            saveStripe<Product, true>
                <<<sGrid, thr, 0, d.stream>>>(reinterpret_cast<const __half *>(p.output), dstY + offset,
                                              mirror && !push ? mirror + offset : nullptr, cols, dstStride,
                                              push ? Fanout{} : scatter, offset);
        else
            saveStripe<Product, false>
                <<<sGrid, thr, 0, d.stream>>>(reinterpret_cast<const __half *>(p.output), dstY + offset,
                                              mirror && !push ? mirror + offset : nullptr, cols, dstStride,
                                              push ? Fanout{} : scatter, offset);
        if (push) {
            size_t srcPitch = dstStride * sizeof(B);
            size_t dstPitch = stride * sizeof(B);
            GPU(cudaEventRecord(p.computed, d.stream));
            for (int i = 0; i < 3 && receivers[i]; ++i) {
                auto writer = p.writers[i];
                GPU(cudaStreamWaitEvent(writer, p.computed, 0));
                GPU(cudaMemcpy2DAsync(receivers[i] + offset, dstPitch, dstY + offset, srcPitch,
                                      width * sizeof(B), m, cudaMemcpyDeviceToDevice, writer));
            }
        }
        start += cols;
    }
    if (push)
        for (int i = 0; i < 3 && receivers[i]; ++i) {
            GPU(cudaEventRecord(p.saved[i], p.writers[i]));
            GPU(cudaStreamWaitEvent(d.stream, p.saved[i], 0));
        }
}

template <bool Product = false, bool Push = false, bool Target = false>
void localLinearNVFP4(Device &d, const B *x, const uint8_t *w, const uint8_t *s, float scale2, B *y, int m,
                      int n, int k, int stride, B *mirror = nullptr, bool halfIn = false, bool halfOut = false,
                      Fanout fanOverride = {}, bool useFanOverride = false, NormStage stage = {}) {
    if (m > TuringSmallRows)
        return prefillNVFP4<Product, Target>(d, x, w, s, scale2, y, m, n, k, stride, mirror, halfIn, halfOut);
    Fanout fan = useFanOverride ? fanOverride : (Product ? d.plans->fan : Fanout{});
    if (m == 1) {
        int cols = Product ? n / 2 : n;
        if (Target && !Product && k == H && n == Packed / 4) {
            nvfp4Dot4<false, false, false, false, 1, true>
                <<<cols / 4, 128, 0, d.stream>>>(x, w, s, scale2, y, mirror, cols, k);
            return;
        }
        if (!Product && k == F && n == H / 4) {
            nvfp4Dot4<false, false, false, false, 2, true>
                <<<cols / 4, 256, 0, d.stream>>>(x, w, s, scale2, y, mirror, cols, k);
            return;
        }
        if (Product && n == F / 2) {
            nvfp4Dot4<true, false, false, false, 2, true>
                <<<cols / 4, 256, 0, d.stream>>>(x, w, s, scale2, y, mirror, cols, k, fan);
            return;
        }
        if (Product || k == F)
            nvfp4Dot4<Product, false, false, false, 2>
                <<<(cols + 3) / 4, 256, 0, d.stream>>>(x, w, s, scale2, y, mirror, cols, k, fan);
        else
            nvfp4Dot4<Product, false, false, false, 1>
                <<<(cols + 3) / 4, 128, 0, d.stream>>>(x, w, s, scale2, y, mirror, cols, k, fan);
        return;
    }
    if (!halfIn) {
        convertInput<<<(m * k + 2047) / 2048, 256, 0, d.stream>>>(x, d.plans->operand(k), m * k);
        x = reinterpret_cast<const B *>(d.plans->operand(k));
    }
    auto run = [&](auto rows) {
        constexpr int M = decltype(rows)::value;
        constexpr int MinB = (M == 8) ? 4 : 3;
        dim3 grid1(n / (Product ? 16 : 8) + stage.extra(), (m + M - 1) / M);
        if constexpr (Product) {
            if (n == F / 2) {
                batchDotNVFP4<true, false, H, M, MinB, Push, false, true>
                    <<<grid1, 256, 0, d.stream>>>(x, w, s, scale2, y, m, n, stride, mirror, fan, stage);
                return;
            }
            batchDotNVFP4<true, false, H, M, MinB, Push>
                <<<grid1, 256, 0, d.stream>>>(x, w, s, scale2, y, m, n, stride, mirror, fan, stage);
        } else {
            auto launchK = [&](auto fixedTag) {
                constexpr int K = decltype(fixedTag)::value;
                if constexpr (Target && K == H) {
                    if (n == Packed / 4) {
                        batchDotNVFP4<false, false, H, M, MinB, Push, false, true>
                            <<<grid1, 256, 0, d.stream>>>(x, w, s, scale2, y, m, n, stride, mirror, fan, stage);
                        return;
                    }
                }
                // Down uses the striped single-tile reader only for TP4.
                bool use2 = K == F ? n != H / 4 : ((n & 15) == 0 && n >= 3072);
                if (use2) {
                    dim3 grid2(n / 16 + stage.extra(), (m + M - 1) / M);
                    if constexpr (M == 8 && !Push && (K == F || K == Q)) {
                        if (n == H) {
                            batchDotNVFP4<false, true, K, M, K == F ? 3 : 2, false>
                                <<<grid2, 256, 0, d.stream>>>(x, w, s, scale2, y, m, n, stride, mirror, fan,
                                                              stage);
                            return;
                        }
                    }
                    batchDotNVFP4<false, true, K, M, MinB, Push>
                        <<<grid2, 256, 0, d.stream>>>(x, w, s, scale2, y, m, n, stride, mirror, fan, stage);
                } else {
                    batchDotNVFP4<false, false, K, M, MinB, Push>
                        <<<grid1, 256, 0, d.stream>>>(x, w, s, scale2, y, m, n, stride, mirror, fan, stage);
                }
            };
            if (k == H)
                launchK(std::integral_constant<int, H>{});
            else if (k == F)
                launchK(std::integral_constant<int, F>{});
            else if (k == Q)
                launchK(std::integral_constant<int, Q>{});
            else if constexpr (!Push) {
                if (k == H * DraftLayers)
                    launchK(std::integral_constant<int, H * DraftLayers>{});
                else
                    require(false, "Unsupported NVFP4 K dimension");
            } else {
                require(false, "Unsupported NVFP4 Push K dimension");
            }
        }
    };
    if (m <= 8)
        run(std::integral_constant<int, 8>{});
    else
        run(std::integral_constant<int, 16>{});
}
__global__ void copyRows(const B *src, B *dst, int vectors) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vectors)
        reinterpret_cast<uint4 *>(dst)[i] = reinterpret_cast<const uint4 *>(src)[i];
}

B *peerResidual(Device &peer, int m);
template <bool FP8, bool Product = false>
void linear(Device &d, const B *x, const void *w, const float *s, B *y, int m, int n, int k, int stride,
            B *mirror = nullptr, bool halfIn = false, bool halfOut = false, bool pushed = false) {
    auto *p = d.plans->partner;
    bool split = FP8 || n == Vocab / 2 || (n == H / 2 && (k == Q || k == F || k == H * DraftLayers)) ||
                 (Product && n == F) || (n == DraftQKV / 2 && k == H) || (n == Dynamic / 2 && k == H);
    if (!p || !split)
        return localLinear<FP8, Product>(d, x, w, s, y, m, n, k, stride, mirror, halfIn, halfOut);
    auto &a = p->rank;
    int rows = n / 2;
    int offset = Product ? rows / 2 : rows;
    auto *weights = static_cast<const char *>(w) + size_t(rows) * k * (FP8 ? 1 : 2);
    auto *scales = FP8 ? reinterpret_cast<const float *>(weights + size_t(rows) * k) : nullptr;
    GPU(cudaEventRecord(p->ready, d.stream));
    GPU(cudaSetDevice(a.device));
    GPU(cudaStreamWaitEvent(a.stream, p->ready, 0));
    bool sentMid = k == F || (FP8 && k == Q);
    if (FP8 && !Product && !pushed && k == H && m > TuringSmallRows) {
        // Snapshot the initial embedding before the first QKV join.
        // Post-normalization updates the primary residual in place.
        const B *res = d.device ? peerResidual(d, m) : d.t.hidden;
        copyRows<<<(m * H + 1023) / 1024, 128, 0, a.stream>>>(res, a.t.hidden, m * H / 8);
    }
    if (!sentMid && !pushed)
        copyRows<<<(m * k + 1023) / 1024, 128, 0, a.stream>>>(x, a.t.x, m * k / 8);
    localLinear<FP8, Product>(a, sentMid ? a.t.mid : a.t.x, weights, scales, y + offset, m, rows, k, stride,
                              mirror ? mirror + offset : nullptr, halfIn, halfOut);
    GPU(cudaEventRecord(p->done, a.stream));
    GPU(cudaSetDevice(d.device));
    localLinear<FP8, Product>(d, x, w, s, y, m, rows, k, stride, mirror, halfIn, halfOut);
    GPU(cudaStreamWaitEvent(d.stream, p->done, 0));
}

template <bool Product = false, bool Target = false>
void linearNVFP4(Device &d, const B *x, const uint8_t *w, const uint8_t *s, float scale2, B *y, int m, int n,
                 int k, int stride, B *mirror = nullptr, bool halfIn = false, bool halfOut = false,
                 bool pushed = false) {
    auto *p = d.plans->partner;
    bool split = Target || n == Vocab / 2 || (n == H / 2 && (k == Q || k == F || k == H * DraftLayers)) ||
                 (Product && n == F) || (n == DraftQKV / 2 && k == H);
    if (!p || !split)
        return localLinearNVFP4<Product, false, Target>(d, x, w, s, scale2, y, m, n, k, stride, mirror, halfIn,
                                                        halfOut);
    auto &a = p->rank;
    int rows = n / 2;
    int offset = Product ? rows / 2 : rows;
    const uint8_t *wP = w + size_t(rows) * (k >> 1);
    const uint8_t *sP = s + size_t(rows) * (k >> 4);
    GPU(cudaEventRecord(p->ready, d.stream));
    GPU(cudaSetDevice(a.device));
    GPU(cudaStreamWaitEvent(a.stream, p->ready, 0));
    bool sentMid = k == F || (Target && k == Q);
    if (Target && !Product && !pushed && k == H && m > TuringSmallRows) {
        const B *res = d.device ? peerResidual(d, m) : d.t.hidden;
        copyRows<<<(m * H + 1023) / 1024, 128, 0, a.stream>>>(res, a.t.hidden, m * H / 8);
    }
    if (!sentMid && !pushed)
        copyRows<<<(m * k + 1023) / 1024, 128, 0, a.stream>>>(x, a.t.x, m * k / 8);
    localLinearNVFP4<Product, false, Target>(a, sentMid ? a.t.mid : a.t.x, wP, sP, scale2, y + offset, m, rows,
                                             k, stride, mirror ? mirror + offset : nullptr, halfIn, halfOut);
    GPU(cudaEventRecord(p->done, a.stream));
    GPU(cudaSetDevice(d.device));
    localLinearNVFP4<Product, false, Target>(d, x, w, s, scale2, y, m, rows, k, stride, mirror, halfIn,
                                             halfOut);
    GPU(cudaStreamWaitEvent(d.stream, p->done, 0));
}

// Enqueue a dependency in both directions. Before either rank can
// consume the full activation both halves must be visible. The two
// events are reused only after both waits have been submitted.
void exchangeBarrier(Device &d) {
    auto &peer = *d.peer;
    GPU(cudaEventRecord(d.sent, d.stream));
    GPU(cudaSetDevice(peer.device));
    GPU(cudaEventRecord(d.received, peer.stream));
    GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
    GPU(cudaSetDevice(d.device));
    GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
}
// During paired prefill each device replays the same residual path. O
// and Down exchange only their half of the result. The full normalized
// input is then immediately available locally for QKV or GateUp.
B *peerResidual(Device &peer, int m) {
    return reinterpret_cast<B *>(peer.plans->input) + size_t(bucket(m)) * H;
}

__global__ void receiveColumns(unsigned *slots, B *x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned *src = slots + i;
    unsigned word;
    long long start = clock64();
    do {
        asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(word) : "l"(src) : "memory");
        if (clock64() - start > 3000000000LL)
            __trap();
    } while (!word);
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(src), "r"(0) : "memory");
    x[i] = __ushort_as_bfloat16(static_cast<unsigned short>(word));
}

__global__ void receiveColumnsSkip(unsigned *slots, B *x, int skipStart, int quarter) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int i = idx < skipStart ? idx : idx + quarter;
    unsigned *src = slots + i;
    unsigned word;
    long long start = clock64();
    do {
        asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(word) : "l"(src) : "memory");
        if (clock64() - start > 3000000000LL)
            __trap();
    } while (!word);
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(src), "r"(0) : "memory");
    x[i] = __ushort_as_bfloat16(static_cast<unsigned short>(word));
}

__global__ void receiveRow(uint64_t *slots, B *x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    reinterpret_cast<uint64_t *>(x)[i] = takeWord(slots + i);
}

__global__ void receiveVec16Kernel(uint64_t *slots, B *dst, int nVecs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nVecs)
        reinterpret_cast<uint4 *>(dst)[i] = takeVec16(slots + i * 2);
}

// Ranks 2 and 3 have no attention heads. Fetch both normalization vectors
// into the usual scratch while the other CTAs wait for the two attention halves.
__global__ void receiveAttention4(uint64_t *slots, B *dst, int nVecs, NormStage stage) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H / 2) {
        stage.copy(i);
    } else if (i < H / 2 + nVecs) {
        i -= H / 2;
        reinterpret_cast<uint4 *>(dst)[i] = takeVec16(slots + i * 2);
    }
}

__global__ void receiveRect2D(uint64_t *slots, B *dst, int m, int rowVecs, int colStartVec, int colsVec) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * colsVec;
    if (idx < total) {
        int r = idx / colsVec;
        int c = colStartVec + (idx % colsVec);
        int vecIdx = r * rowVecs + c;
        reinterpret_cast<uint4 *>(dst)[vecIdx] = takeVec16(slots + vecIdx * 2);
    }
}

__global__ void receiveMidSkip2D(uint64_t *slots, B *dst, int m, int rowVecs, int skipStartVec,
                                 int skipLenVec) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int recvCols = rowVecs - skipLenVec;
    int total = m * recvCols;
    if (idx < total) {
        int r = idx / recvCols;
        int lc = idx % recvCols;
        int c = lc < skipStartVec ? lc : lc + skipLenVec;
        int vecIdx = r * rowVecs + c;
        reinterpret_cast<uint4 *>(dst)[vecIdx] = takeVec16(slots + vecIdx * 2);
    }
}

// Vectorized 128-bit post-norm + residual + next-norm for H = 6656 (832 uint4s = 26 warps).
// Prefill (Preload=false): defers weight/residual loads past reductions so REG <= 32
// (2 blocks/SM = 52 warps/SM). Decode (Preload=true, m <= 16 <= 80 SMs): preloads weights
// and residual before reductions to hide HBM latency behind __syncthreads/rsqrtf.
template <bool Half, bool Preload = false, bool Broadcast = false, bool Capture = false, int Ranks = 0,
          int Part = 0>
__global__ __launch_bounds__(832, Preload ? 1 : 2) void normResidual832(
    const B *__restrict__ projected, B *hidden, const float *__restrict__ postWeight,
    const float *__restrict__ nextWeight, B *normalized, float postEps, float nextEps, B *peer = nullptr,
    Fanout fan = {}, B *capture = nullptr, B *peerCapture = nullptr, RowExchange exchange = {}) {
    constexpr int Vecs = H / 8; // 832
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int base = blockIdx.x * Vecs + tid;
    // Repeat the 26-value reduction in every warp to avoid a second CTA
    // barrier. Separate storage keeps the two passes independent.
    __shared__ float warpSums[2][26];
    auto normScale = [&](float local, float eps, int phase) {
#pragma unroll
        for (int d = 16; d; d >>= 1)
            local += __shfl_down_sync(0xffffffffu, local, d);
        if (lane == 0)
            warpSums[phase][warp] = local;
        __syncthreads();
        float s = lane < 26 ? warpSums[phase][lane] : 0.f;
#pragma unroll
        for (int d = 16; d; d >>= 1)
            s += __shfl_down_sync(0xffffffffu, s, d);
        return rsqrtf(__fdiv_rn(__shfl_sync(0xffffffffu, s, 0), 6656.f) + eps);
    };

    uint4 pv;
    constexpr unsigned kEmpty32 = 0x7f817f81u;
    if constexpr (Ranks == 4 || Ranks == 2) {
        static_assert(Part >= 0 && Part < Ranks);
        if (tid < Part * (Vecs / Ranks) || tid >= (Part + 1) * (Vecs / Ranks)) {
            if constexpr (Half) {
                // Batched producers publish vectors of eight values.
                pv = takeVec16(exchange.rank[0] + base * 2);
            } else {
                // Single-row producers publish scalar BF16 words.
                unsigned *src = reinterpret_cast<unsigned *>(exchange.rank[0]) +
                                (Ranks == 4 ? tid * 8 : (tid - Vecs / 2) * 8);
                uint4 a, b;
                long long start = clock64();
                do {
                    asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
                                 : "l"(src)
                                 : "memory");
                    asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
                                 : "l"(src + 4)
                                 : "memory");
                    if (clock64() - start > 3000000000LL)
                        __trap();
                } while (!(a.x && a.y && a.z && a.w && b.x && b.y && b.z && b.w));
                asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(src), "r"(0), "r"(0),
                             "r"(0), "r"(0)
                             : "memory");
                asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(src + 4), "r"(0), "r"(0),
                             "r"(0), "r"(0)
                             : "memory");
                pv = make_uint4(
                    (a.x & 0xffffu) | ((a.y & 0xffffu) << 16), (a.z & 0xffffu) | ((a.w & 0xffffu) << 16),
                    (b.x & 0xffffu) | ((b.y & 0xffffu) << 16), (b.z & 0xffffu) | ((b.w & 0xffffu) << 16));
            }
        } else
            pv = __ldg(reinterpret_cast<const uint4 *>(projected) + base);
    } else
        pv = __ldg(reinterpret_cast<const uint4 *>(projected) + base);
    uint4 hv{};
    float4 pw0{}, pw1{};
    if constexpr (Preload) {
        hv = reinterpret_cast<const uint4 *>(hidden)[base];
        pw0 = __ldg(reinterpret_cast<const float4 *>(postWeight) + tid * 2);
        pw1 = __ldg(reinterpret_cast<const float4 *>(postWeight) + tid * 2 + 1);
    }
    float2 p0 = __bfloat1622float2(*reinterpret_cast<const MusePair *>(&pv.x));
    float2 p1 = __bfloat1622float2(*reinterpret_cast<const MusePair *>(&pv.y));
    float2 p2 = __bfloat1622float2(*reinterpret_cast<const MusePair *>(&pv.z));
    float2 p3 = __bfloat1622float2(*reinterpret_cast<const MusePair *>(&pv.w));
    float sum = (p0.x * p0.x + p0.y * p0.y) + (p1.x * p1.x + p1.y * p1.y) + (p2.x * p2.x + p2.y * p2.y) +
                (p3.x * p3.x + p3.y * p3.y);
    float scale = normScale(sum, postEps, 0);

    if constexpr (!Preload) {
        hv = reinterpret_cast<const uint4 *>(hidden)[base];
        pw0 = __ldg(reinterpret_cast<const float4 *>(postWeight) + tid * 2);
        pw1 = __ldg(reinterpret_cast<const float4 *>(postWeight) + tid * 2 + 1);
    }
    auto addPost = [&](float2 p, unsigned hbits, float wx, float wy) -> MusePair {
        float2 b = make_float2(voltaRoundBF(p.x * scale * wx), voltaRoundBF(p.y * scale * wy));
        float2 a = __bfloat1622float2(*reinterpret_cast<const MusePair *>(&hbits));
        return voltaRoundBF2(a.x + b.x, a.y + b.y);
    };
    MusePair r0 = addPost(p0, hv.x, pw0.x, pw0.y);
    MusePair r1 = addPost(p1, hv.y, pw0.z, pw0.w);
    MusePair r2 = addPost(p2, hv.z, pw1.x, pw1.y);
    MusePair r3 = addPost(p3, hv.w, pw1.z, pw1.w);
    uint4 outH = make_uint4(*reinterpret_cast<const unsigned *>(&r0), *reinterpret_cast<const unsigned *>(&r1),
                            *reinterpret_cast<const unsigned *>(&r2), *reinterpret_cast<const unsigned *>(&r3));
    reinterpret_cast<uint4 *>(hidden)[base] = outH;
    if constexpr (Capture) {
        int capIdx = blockIdx.x * (DraftLayers * Vecs) + tid;
        reinterpret_cast<uint4 *>(capture)[capIdx] = outH;
        if (peerCapture)
            reinterpret_cast<uint4 *>(peerCapture)[capIdx] = outH;
    }
    if (!nextWeight)
        return;

    float4 nw0{}, nw1{};
    if constexpr (Preload) {
        nw0 = __ldg(reinterpret_cast<const float4 *>(nextWeight) + tid * 2);
        nw1 = __ldg(reinterpret_cast<const float4 *>(nextWeight) + tid * 2 + 1);
    }
    float2 y0 = __bfloat1622float2(r0), y1 = __bfloat1622float2(r1), y2 = __bfloat1622float2(r2),
           y3 = __bfloat1622float2(r3);
    float sum2 = (y0.x * y0.x + y0.y * y0.y) + (y1.x * y1.x + y1.y * y1.y) + (y2.x * y2.x + y2.y * y2.y) +
                 (y3.x * y3.x + y3.y * y3.y);
    float scale2 = normScale(sum2, nextEps, 1);

    if constexpr (!Preload) {
        nw0 = __ldg(reinterpret_cast<const float4 *>(nextWeight) + tid * 2);
        nw1 = __ldg(reinterpret_cast<const float4 *>(nextWeight) + tid * 2 + 1);
    }
    auto normOut = [&](float2 y, float wx, float wy) -> unsigned {
        float a = voltaRoundBF(y.x * scale2 * wx), b = voltaRoundBF(y.y * scale2 * wy);
        if constexpr (Half) {
            __half2 h = __floats2half2_rn(a, b);
            return *reinterpret_cast<const unsigned *>(&h);
        }
        return __byte_perm(__float_as_uint(a), __float_as_uint(b), 0x7632);
    };
    uint4 outN = make_uint4(normOut(y0, nw0.x, nw0.y), normOut(y1, nw0.z, nw0.w), normOut(y2, nw1.x, nw1.y),
                            normOut(y3, nw1.z, nw1.w));
    reinterpret_cast<uint4 *>(normalized)[base] = outN;
    if constexpr (Ranks > 0 && Broadcast) {
#pragma unroll
        for (int r = 1; r < Ranks; ++r) {
            auto *dst = reinterpret_cast<unsigned *>(exchange.rank[r] + base * 2);
            asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(dst), "r"(outN.x ^ kEmpty32),
                         "r"(outN.y ^ kEmpty32), "r"(outN.z ^ kEmpty32), "r"(outN.w ^ kEmpty32)
                         : "memory");
        }
    } else if constexpr (Broadcast) {
        reinterpret_cast<uint4 *>(peer)[base] = outN;
        fan.send(base * 8, outN);
    }
}
void preloadNorm() {
    cudaFuncAttributes attr;
    auto load = [&](auto kernel) { GPU(cudaFuncGetAttributes(&attr, kernel)); };
    load(normResidual832<true, true, false, false, 2>);
    load(normResidual832<true, true, false, true, 2>);
    load(normResidual832<true, true, false, false, 2, 1>);
    load(normResidual832<true, true, false, true, 2, 1>);
    load(normResidual832<true, true, false, false, 4, 0>);
    load(normResidual832<true, true, false, true, 4, 0>);
    load(normResidual832<true, true, false, false, 4, 1>);
    load(normResidual832<true, true, false, false, 4, 2>);
    load(normResidual832<true, true, false, true, 4, 2>);
    load(normResidual832<true, true, false, false, 4, 3>);
    load(receiveVec16Kernel);
    load(receiveAttention4);
    load(receiveRect2D);
    load(receiveMidSkip2D);
    load(normResidual832<true, true, true, false, 4>);
    load(normResidual832<true, true, true, true, 4>);
    load(normResidual832<true, true, true, false, 2>);
    load(normResidual832<true, true, true, true, 2>);
    load(batchDotCoal<true, false, H, 8, 4, true>);
    load(batchDotCoal<true, false, H, 16, 3, true>);
    load(batchDotCoal<false, true, H, 8, 4, true>);
    load(batchDotCoal<false, true, H, 16, 1, true>);
    load(batchDotCoal<false, true, H, 16, 3, true>);
    load(batchDotCoal<false, true, F, 8, 4, true>);
    load(batchDotCoal<false, true, F, 16, 3, true>);
    load(batchDotCoal<false, true, Q, 8, 4, true>);
    load(batchDotCoal<false, true, Q, 16, 3, true>);
    load(batchDot<true, false, 8, F, 1, 8, true>);
    load(batchDot<true, false, 8, F, 4, 16, true>);
    load(batchDot<true, false, 8, Q, 1, 8, true>);
    load(batchDot<true, false, 8, Q, 4, 16, true>);
    load(normResidual832<false, true, false, false>);
    load(normResidual832<false, true, false, true>);
    load(normResidual832<false, true, true, false>);
    load(normResidual832<false, true, true, true>);
    load(normResidual832<true, false, false, false>);
    load(normResidual832<true, false, false, true>);
    load(normResidual832<true, true, false, false>);
    load(normResidual832<true, true, false, true>);
    load(normResidual832<true, true, true, false>);
    load(normResidual832<true, true, true, true>);
    load(fp8DotMulti2W<F, false, 4, true>);
    load(fp8DotMulti2W<Q, false, 4, true>);
    load(fp8DotMulti2W<H, true, 4, true>);
    load(fp8DotMulti2W<H, true, 4>);
    load(fp8DotMulti2W<F, false, 4>);
    load(fp8DotMulti2W<Q, false, 4>);
    load(fp8DotMulti<H, false, 4>);
    load(fp8DotMulti<H, false, 4, true>);
    load(fp8DotMulti<H, false, 4, false, true>);
    load(fp8Dot<H, true, false>);
    load(fp8Dot<H, true, true>);
    load(fp8Dot<F, false, false>);
    load(fp8Dot<F, false, true>);
    load(fp8Dot<H, false, false>);
    load(fp8Dot<Q, false, false>);
    load(fp8Dot<Q, false, true>);
    load(normResidual832<false, true, true, false, 4>);
    load(normResidual832<false, true, true, true, 4>);
    load(normResidual832<false, true, true, false, 2>);
    load(normResidual832<false, true, true, true, 2>);
    load(receiveRow);
    load(receiveColumns);
    load(receiveColumnsSkip);
    load(batchDotCoal<true, false, H, 8, 4>);
    load(batchDotCoal<true, false, H, 16, 3>);
    load(batchDotCoal<false, true, F, 8, 4>);
    load(batchDotCoal<false, true, F, 16, 3>);
    load(batchDotCoal<false, false, F, 8, 4>);
    load(batchDotCoal<false, false, F, 16, 3>);
    load(batchDotCoal<false, true, H, 8, 4>);
    load(batchDotCoal<false, true, H, 16, 1>);
    load(batchDotCoal<false, true, H, 16, 3>);
    load(batchDotCoal<false, true, Q, 8, 4>);
    load(batchDotCoal<false, true, Q, 16, 3>);
    load(batchDotCoal<false, false, Q, 8, 4>);
    load(batchDotCoal<false, false, Q, 16, 3>);
    auto loadBF16 = [&](auto kernel) {
        load(kernel);
        GPU(cudaFuncSetAttribute(reinterpret_cast<const void *>(kernel),
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    };
    loadBF16(batchDotCoalBF16<true, false, H, 8, 4>);
    loadBF16(batchDotCoalBF16<true, false, H, 16, 3>);
    loadBF16(batchDotCoalBF16<false, true, H, 8, 4>);
    loadBF16(batchDotCoalBF16<false, true, H, 16, 3>);
    loadBF16(batchDotCoalBF16<false, false, H, 8, 4>);
    loadBF16(batchDotCoalBF16<false, false, H, 16, 4>);
    loadBF16(batchDotCoalBF16<false, true, F, 8, 4>);
    loadBF16(batchDotCoalBF16<false, true, F, 16, 3>);
    loadBF16(batchDotCoalBF16<false, false, F, 8, 4>);
    loadBF16(batchDotCoalBF16<false, false, F, 16, 4>);
    loadBF16(batchDotCoalBF16<false, true, Q, 8, 4>);
    loadBF16(batchDotCoalBF16<false, true, Q, 16, 3>);
    loadBF16(batchDotCoalBF16<false, false, Q, 8, 4>);
    loadBF16(batchDotCoalBF16<false, false, Q, 16, 4>);
    loadBF16(batchDotCoalBF16<false, true, H * DraftLayers, 8, 4>);
    loadBF16(batchDotCoalBF16<false, true, H * DraftLayers, 16, 3>);
    loadBF16(batchDotCoalBF16<false, false, H * DraftLayers, 8, 4>);
    loadBF16(batchDotCoalBF16<false, false, H * DraftLayers, 16, 4>);
    load(bfDot);
    load(bfDot4_2W);
    load(batchDot<false, true, 8, H, 1, 8>);
    load(batchDot<false, true, 8, H, 1, 16>);
    load(batchDot<false, false, 8, F, 1, 8>);
    load(batchDot<false, false, 8, F, 1, 16>);
    load(batchDot<false, false, 8, Q, 1, 8>);
    load(batchDot<false, false, 8, Q, 1, 16>);
    load(batchDot<false, false, 8, H, 1, 8>);
    load(batchDot<false, false, 8, H, DynamicUnroll, 8, true>);
    load(draftDynamicReceive);
    load(batchDot<false, false, 8, H, 1, 16>);
    load(nvfp4EmbedRmsKernel);
    load(nvfp4EmbedDraftKernel);
    load(expandStripeNVFP4<false>);
    load(expandStripeNVFP4<true>);
    load(nvfp4Dot4<false, false, false, false, 1>);
    load(nvfp4Dot4<false, false, false, false, 1, true>);
    load(nvfp4Dot4<false, false, false, false, 2>);
    load(nvfp4Dot4<false, false, false, false, 2, true>);
    load(nvfp4Dot4<true, false, false, false, 2>);
    load(nvfp4Dot4<true, false, false, false, 2, true>);
    load(nvfp4Dot4<true, true, false, false, 2, true>);
    load(batchDotNVFP4<true, false, H, 8, 4, false, false, true>);
    load(batchDotNVFP4<true, false, H, 16, 3, false, false, true>);
    load(batchDotNVFP4<true, false, H, 8, 4, true, false, true>);
    load(batchDotNVFP4<true, false, H, 16, 3, true, false, true>);
    load(nvfp4Dot4<false, true, false, false, 1>);
    load(nvfp4Dot4<false, true, false, false, 2>);
    load(nvfp4Dot4<false, true, false, false, 2, true>);
    load(nvfp4Dot4<true, true, false, false, 2>);
    load(nvfp4Dot4<false, false, true, false, 1, true>);
    load(nvfp4Dot4<false, false, false, true, 1, true>);
    load(batchDotNVFP4<true, false, H, 8, 4, false>);
    load(batchDotNVFP4<true, false, H, 16, 3, false>);
    load(batchDotNVFP4<true, false, H, 8, 4, true>);
    load(batchDotNVFP4<true, false, H, 8, 4, true, true>);
    load(batchDotNVFP4<true, false, H, 16, 3, true>);
    load(batchDotNVFP4<false, true, H, 8, 4, false>);
    load(batchDotNVFP4<false, true, H, 16, 3, false>);
    load(batchDotNVFP4<false, false, H, 8, 4, false>);
    load(batchDotNVFP4<false, false, H, 8, 4, false, false, true>);
    load(batchDotNVFP4<false, false, H, 16, 3, false>);
    load(batchDotNVFP4<false, false, H, 16, 3, false, false, true>);
    load(batchDotNVFP4<false, true, H, 8, 4, true>);
    load(batchDotNVFP4<false, true, H, 16, 3, true>);
    load(batchDotNVFP4<false, false, H, 8, 4, true>);
    load(batchDotNVFP4<false, false, H, 8, 4, true, false, true>);
    load(batchDotNVFP4<false, false, H, 16, 3, true>);
    load(batchDotNVFP4<false, false, H, 16, 3, true, false, true>);
    load(batchDotNVFP4<false, true, F, 8, 4, false>);
    load(batchDotNVFP4<false, true, F, 8, 3, false>);
    load(batchDotNVFP4<false, true, F, 16, 3, false>);
    load(batchDotNVFP4<false, false, F, 8, 4, false>);
    load(batchDotNVFP4<false, false, F, 16, 3, false>);
    load(batchDotNVFP4<false, true, F, 8, 4, true>);
    load(batchDotNVFP4<false, true, F, 16, 3, true>);
    load(batchDotNVFP4<false, false, F, 8, 4, true>);
    load(batchDotNVFP4<false, false, F, 16, 3, true>);
    load(batchDotNVFP4<false, true, Q, 8, 4, false>);
    load(batchDotNVFP4<false, true, Q, 8, 2, false>);
    load(batchDotNVFP4<false, true, Q, 16, 3, false>);
    load(batchDotNVFP4<false, false, Q, 8, 4, false>);
    load(batchDotNVFP4<false, false, Q, 16, 3, false>);
    load(batchDotNVFP4<false, true, Q, 8, 4, true>);
    load(batchDotNVFP4<false, true, Q, 16, 3, true>);
    load(batchDotNVFP4<false, false, Q, 8, 4, true>);
    load(batchDotNVFP4<false, false, Q, 16, 3, true>);
    load(batchDotNVFP4<false, true, H * DraftLayers, 8, 4, false>);
    load(batchDotNVFP4<false, true, H * DraftLayers, 16, 3, false>);
    load(batchDotNVFP4<false, false, H * DraftLayers, 8, 4, false>);
    load(batchDotNVFP4<false, false, H * DraftLayers, 16, 3, false>);
}

template <bool Half>
void decodeNorm(Device &d, int m, const float *post, const float *next, B *capture, B *peerCapture) {
    auto &peer = *d.peer;
    Fanout fan{};
    if (d.plans->partner)
        fan = {d.plans->partner->rank.t.x, peer.plans->partner->rank.t.x};
    if (Half && d.nvTarget && d.plans->pushBatch) {
        // The output projection published disjoint column shards directly to each rank.
        // Recompute the same residual and norm locally to avoid broadcasting H columns
        // back from rank 0. Only the two primary ranks capture DFlash2 features.
        auto launch = [&](auto count, auto part, Device &r, B *hidden, B *normalized, B *save) {
            constexpr int Ranks = decltype(count)::value, Part = decltype(part)::value;
            GPU(cudaSetDevice(r.device));
            auto *tmp = reinterpret_cast<float *>(r.plans->weight);
            RowExchange inbox{{d.plans->norm.rank[r.device]}};
            auto run = [&](auto keep) {
                normResidual832<true, true, false, decltype(keep)::value, Ranks, Part>
                    <<<m, 832, 0, r.stream>>>(r.t.proj, hidden, Part ? tmp : post, Part ? tmp + H : next,
                                              normalized, 1.e-8f, 1.e-5f, nullptr, {}, save, nullptr, inbox);
            };
            if constexpr (Part == 0 || Part == Ranks / 2) {
                if (save)
                    return run(std::true_type{});
            }
            run(std::false_type{});
        };
        auto primary = [&](auto count) {
            constexpr int Ranks = decltype(count)::value;
            launch(count, std::integral_constant<int, Ranks / 2>{}, peer, peerResidual(peer, m), peer.t.hidden,
                   peerCapture);
            launch(count, std::integral_constant<int, 0>{}, d, d.t.hidden, d.t.x, capture);
        };
        if (d.plans->partner) {
            auto four = std::integral_constant<int, 4>{};
            auto &left = d.plans->partner->rank;
            auto &right = peer.plans->partner->rank;
            launch(four, std::integral_constant<int, 3>{}, right, right.t.hidden, right.t.x, nullptr);
            launch(four, std::integral_constant<int, 1>{}, left, left.t.hidden, left.t.x, nullptr);
            primary(four);
        } else {
            primary(std::integral_constant<int, 2>{});
        }
        return;
    }
    if ((!Half && d.plans->pushDecode) || (Half && d.plans->pushBatch)) {
        auto broadcast = [&](auto count) {
            constexpr int Ranks = decltype(count)::value;
            if (capture)
                normResidual832<Half, true, true, true, Ranks>
                    <<<m, 832, 0, d.stream>>>(d.t.proj, d.t.hidden, post, next, d.t.x, 1.e-8f, 1.e-5f, nullptr,
                                              {}, capture, peerCapture, d.plans->norm);
            else
                normResidual832<Half, true, true, false, Ranks>
                    <<<m, 832, 0, d.stream>>>(d.t.proj, d.t.hidden, post, next, d.t.x, 1.e-8f, 1.e-5f, nullptr,
                                              {}, nullptr, nullptr, d.plans->norm);
        };
        if (d.plans->partner)
            broadcast(std::integral_constant<int, 4>{});
        else
            broadcast(std::integral_constant<int, 2>{});
        return;
    }
    if (capture)
        normResidual832<Half, true, true, true><<<m, 832, 0, d.stream>>>(
            d.t.proj, d.t.hidden, post, next, d.t.x, 1.e-8f, 1.e-5f, peer.t.hidden, fan, capture, peerCapture);
    else
        normResidual832<Half, true, true, false><<<m, 832, 0, d.stream>>>(
            d.t.proj, d.t.hidden, post, next, d.t.x, 1.e-8f, 1.e-5f, peer.t.hidden, fan);
}
} // namespace
void parallelNorm(Device &d, int m, const float *post, const float *next, B *capture, B *peerCapture) {
    if (m <= TuringSmallRows) {
        if (d.peer) {
            if (m == 1)
                return decodeNorm<false>(d, m, post, next, capture, peerCapture);
            return decodeNorm<true>(d, m, post, next, capture, peerCapture);
        }
        auto launchLocal = [&](auto halfTag) {
            constexpr bool Half = decltype(halfTag)::value;
            if (capture)
                normResidual832<Half, true, false, true><<<m, 832, 0, d.stream>>>(
                    d.t.proj, d.t.hidden, post, next, d.t.x, 1.e-8f, 1.e-5f, nullptr, {}, capture);
            else
                normResidual832<Half, true, false, false>
                    <<<m, 832, 0, d.stream>>>(d.t.proj, d.t.hidden, post, next, d.t.x, 1.e-8f, 1.e-5f);
        };
        if (m == 1)
            launchLocal(std::false_type{});
        else
            launchLocal(std::true_type{});
        return;
    }
    auto normalize = [&](Device &rank, B *residual, const float *pw, const float *nw, B *save) {
        auto *src = rank.t.proj;
        auto *dst = reinterpret_cast<B *>(rank.plans->normalized);
        if (auto *p = rank.plans->partner) {
            auto &a = p->rank;
            GPU(cudaEventRecord(p->ready, rank.stream));
            GPU(cudaSetDevice(a.device));
            GPU(cudaStreamWaitEvent(a.stream, p->ready, 0));
            auto *stage = reinterpret_cast<float *>(a.t.mid);
            copyRows<<<(H + 511) / 512, 128, 0, a.stream>>>(reinterpret_cast<const B *>(pw), a.t.mid, H / 4);
            copyRows<<<(H + 511) / 512, 128, 0, a.stream>>>(reinterpret_cast<const B *>(nw), a.t.mid + 2 * H,
                                                            H / 4);
            normResidual832<true, false, false, false>
                <<<m, 832, 0, a.stream>>>(a.t.proj, a.t.hidden, stage, stage + H, a.t.x, 1.e-8f, 1.e-5f);
            GPU(cudaSetDevice(rank.device));
        }
        if (save)
            normResidual832<true, false, false, true>
                <<<m, 832, 0, rank.stream>>>(src, residual, pw, nw, dst, 1.e-8f, 1.e-5f, nullptr, {}, save);
        else
            normResidual832<true, false, false, false>
                <<<m, 832, 0, rank.stream>>>(src, residual, pw, nw, dst, 1.e-8f, 1.e-5f);
    };
    if (d.peer) {
        auto &peer = *d.peer;
        GPU(cudaSetDevice(peer.device));
        auto *tmp = reinterpret_cast<float *>(peerResidual(peer, m) + size_t(bucket(m)) * H);
        auto stage = [&](const float *x, float *y) {
            copyRows<<<(H + 511) / 512, 128, 0, peer.stream>>>(reinterpret_cast<const B *>(x),
                                                               reinterpret_cast<B *>(y), H / 4);
        };
        stage(post, tmp);
        stage(next, tmp + H);
        normalize(peer, peerResidual(peer, m), tmp, tmp + H, peerCapture);
        GPU(cudaSetDevice(d.device));
    }
    normalize(d, d.t.hidden, post, next, capture);
}
B *peerResidualBuffer(Device &d, int m) {
    return peerResidual(*d.peer, m);
}
void *rankInput(Device &r) {
    return r.plans->input;
}
float *stagePeerFloats(Device &d, int m, const float *src, int count) {
    auto &peer = *d.peer;
    auto *tmp = reinterpret_cast<float *>(peerResidual(peer, m) + size_t(bucket(m)) * H);
    copyRows<<<(count + 511) / 512, 128, 0, peer.stream>>>(reinterpret_cast<const B *>(src),
                                                           reinterpret_cast<B *>(tmp), count / 4);
    return tmp;
}
void copyPeerBytes(Device &r, const B *src, B *dst, int vectors) {
    copyRows<<<(vectors + 127) / 128, 128, 0, r.stream>>>(src, dst, vectors);
}
void copyRowsToPeer(Device &d, int m) {
    static_assert(sizeof(Row) == 16);
    copyRows<<<(m + 127) / 128, 128, 0, d.stream>>>(reinterpret_cast<B *>(d.t.row),
                                                    reinterpret_cast<B *>(d.peer->t.row), m);
}

void runDraftFcPrefill(Device &d, int m) {
    auto &peer = *d.peer;
    auto &w = d.draft;
    forkPeer(d);
    if (d.nvDraft)
        linearNVFP4<false>(peer, peer.draft.features, w.fc4.other, w.fc4.otherS, w.fc4.scale2,
                           peer.t.proj + H / 2, m, H / 2, H * DraftLayers, H, d.t.proj + H / 2);
    else
        linear<false>(peer, peer.draft.features, w.otherFc, nullptr, peer.t.proj + H / 2, m, H / 2,
                      H * DraftLayers, H, d.t.proj + H / 2);
    GPU(cudaSetDevice(d.device));
    if (d.nvDraft)
        linearNVFP4<false>(d, w.features, w.fc4.w, w.fc4.s, w.fc4.scale2, d.t.proj, m, H / 2, H * DraftLayers,
                           H, peer.t.proj);
    else
        linear<false>(d, w.features, w.fc, nullptr, d.t.proj, m, H / 2, H * DraftLayers, H, peer.t.proj);
    exchangeBarrier(d);
}
void runDraftKvPrefill(Device &d, B *x, B *w, B *y, int m) {
    linear<false>(d, x, w, nullptr, y, m, DraftKV, H, DraftKV);
}
static bool canPublish(Device &d, int rows) {
    cudaStreamCaptureStatus status{};
    if (rows == 1 && d.plans->peerWords)
        GPU(cudaStreamIsCapturing(d.stream, &status));
    return status == cudaStreamCaptureStatusActive;
}
static bool canPublishBatch(Device &d, int rows) {
    cudaStreamCaptureStatus status{};
    if (rows >= 2 && rows <= TuringSmallRows && d.plans->peerWords)
        GPU(cudaStreamIsCapturing(d.stream, &status));
    return status == cudaStreamCaptureStatusActive;
}

// Local GateUp producers publish directly. Only trailing CTAs wait for the
// other three shards, so the next kernel on each stream can consume all of mid.
static void gateGather4(Device &rank, const B *x, int off, const uint8_t *w, const uint8_t *s, float scale2,
                        Device &other, Device &left, Device &right) {
    auto slot = [&](Device &dst) { return reinterpret_cast<B *>(dst.plans->exchange + BatchGate) + off; };
    constexpr int shard = F / 32;
    constexpr int blocks = shard + (8 * 3 * shard + 255) / 256;
    batchDotNVFP4<true, false, H, 8, 4, true, true><<<blocks, 256, 0, rank.stream>>>(
        x, w, s, scale2, rank.t.mid + off, 8, F / 2, F, slot(other), {slot(left), slot(right)}, {},
        rank.plans->exchange + BatchGate, off / 8);
}

// A captured step forks at the first QKV projection. Each rank publishes
// completed words for one row or release flags for a batch.
template <bool Ffn> static void pairedSmall4(Device &d, Layer &l, int index, int m) {
    auto &peer = *d.peer;
    auto *lp = d.plans->partner;
    auto *rp = peer.plans->partner;
    auto &left = lp->rank;
    auto &right = rp->rank;

    bool first = !Ffn && index == 0;
    if (first) {
        d.plans->pushDecode = canPublish(d, m);
        d.plans->pushBatch = canPublishBatch(d, m);
        copyRowsToPeer(d, m);
    }
    const bool push = d.plans->pushDecode;
    const bool pushB = d.plans->pushBatch;
    const bool share =
        !Ffn && pushB && m == 8 && left.model.layer[index].cache && right.model.layer[index].cache;
    if (first || (!push && !pushB)) {
        GPU(cudaEventRecord(d.sent, d.stream));
        auto start = [&](Device &rank, B *x) {
            GPU(cudaSetDevice(rank.device));
            GPU(cudaStreamWaitEvent(rank.stream, d.sent, 0));
            if (first) {
                copyPeerBytes(rank, d.t.x, x, m * H / 8);
                if (share && rank.device >= 2)
                    copyPeerBytes(rank, reinterpret_cast<const B *>(d.t.row), reinterpret_cast<B *>(rank.t.row),
                                  m);
                if (pushB && d.nvTarget)
                    copyPeerBytes(rank, d.t.hidden, rank.device == 1 ? peerResidual(peer, m) : rank.t.hidden,
                                  m * H / 8);
            }
        };
        start(right, right.t.x);
        start(left, left.t.x);
        start(peer, peer.t.hidden);
    }

    Matrix w1 = Ffn ? l.gateup : l.qkv;
    const bool nv4 = w1.s4 != nullptr;
    const int n1 = w1.n / 4;
    const int offP = Ffn ? n1 / 2 : n1;
    const int stride1 = Ffn ? F : Packed / 2;
    const bool halfIn1 = m > 1 && (Ffn || index > 0);
    auto *wL = w1.w + size_t(n1) * (nv4 ? (w1.k >> 1) : w1.k);
    auto *sL = nv4 ? nullptr : reinterpret_cast<const float *>(wL + size_t(n1) * w1.k);
    auto *s4L = nv4 ? w1.s4 + size_t(n1) * (w1.k >> 4) : nullptr;
    auto *wR = w1.other + size_t(n1) * (nv4 ? (w1.k >> 1) : w1.k);
    auto *sR = nv4 ? nullptr : reinterpret_cast<const float *>(wR + size_t(n1) * w1.k);
    auto *s4R = nv4 ? w1.otherS4 + size_t(n1) * (w1.k >> 4) : nullptr;

    if (pushB) {
        Matrix w2 = Ffn ? l.down : l.o;
        const int n2 = H / 4;
        auto *wL2 = w2.w + size_t(n2) * (nv4 ? (w2.k >> 1) : w2.k);
        auto *sL2 = nv4 ? nullptr : reinterpret_cast<const float *>(wL2 + size_t(n2) * w2.k);
        auto *s4L2 = nv4 ? w2.s4 + size_t(n2) * (w2.k >> 4) : nullptr;
        auto *wR2 = w2.other + size_t(n2) * (nv4 ? (w2.k >> 1) : w2.k);
        auto *sR2 = nv4 ? nullptr : reinterpret_cast<const float *>(wR2 + size_t(n2) * w2.k);
        auto *s4R2 = nv4 ? w2.otherS4 + size_t(n2) * (w2.k >> 4) : nullptr;
        const bool lastLayer = Ffn && (&l == &d.model.layer[L - 1]);
        const bool fuse = nv4 && m == 8;
        auto distributed = [&](Device &rank, int off, const uint8_t *w, const uint8_t *s4) {
            auto slot = [&](int delta) {
                return reinterpret_cast<B *>(d.plans->norm.rank[(rank.device + delta) % 4]) + off;
            };
            NormStage stage{};
            // Only receive-only ranks already staged the norm vectors.
            if (rank.device && (Ffn || !fuse || share || rank.device == 1))
                stage = {Ffn ? l.out : l.post, Ffn ? (&l)[1].pre : l.ff,
                         reinterpret_cast<float *>(rank.plans->weight)};
            localLinearNVFP4<false, true, true>(rank, rank.t.mid, w, s4, w2.scale2, rank.t.proj + off, m, n2,
                                                w2.k, H, slot(1), true, false, {slot(2), slot(3)}, true, stage);
        };
        if constexpr (!Ffn) {
            // During paired verification the two producers exchange QK and
            // V/gates in their epilogues. Both keep their own result in place.
            static_assert(TuringSmallRows * (Packed / 16) >= 8 * (Packed / 8));
            GPU(cudaSetDevice(right.device));
            if (nv4)
                localLinearNVFP4<false, true, true>(
                    right, right.t.x, wR, s4R, w1.scale2, share ? right.t.proj : nullptr, m, n1, w1.k,
                    Packed / 4, reinterpret_cast<B *>(peer.plans->exchange + BatchVal), halfIn1);
            else
                localLinear<true, false, true>(right, right.t.x, wR, sR, nullptr, m, n1, w1.k, Packed / 4,
                                               reinterpret_cast<B *>(peer.plans->exchange + BatchVal), halfIn1);
            GPU(cudaSetDevice(left.device));
            if (nv4)
                localLinearNVFP4<false, true, true>(
                    left, left.t.x, wL, s4L, w1.scale2, share ? left.t.proj : nullptr, m, n1, w1.k, Packed / 4,
                    reinterpret_cast<B *>(d.plans->exchange + BatchVal), halfIn1);
            else
                localLinear<true, false, true>(left, left.t.x, wL, sL, nullptr, m, n1, w1.k, Packed / 4,
                                               reinterpret_cast<B *>(d.plans->exchange + BatchVal), halfIn1);
            auto attnEx = [&](Device &dest, int off) {
                return reinterpret_cast<B *>(dest.plans->exchange + BatchAttn) + off;
            };
            GPU(cudaSetDevice(peer.device));
            if (nv4)
                localLinearNVFP4<false, true, true>(
                    peer, peer.t.hidden, w1.other, w1.otherS4, w1.scale2, peer.t.packed, m, n1, w1.k, stride1,
                    share ? reinterpret_cast<B *>(right.plans->exchange + BatchVal) : nullptr, halfIn1);
            else
                localLinear<true, false>(peer, peer.t.hidden, w1.other, w1.otherScales, peer.t.packed, m, n1,
                                         w1.k, stride1, nullptr, halfIn1);
            auto pair = [&](Device &rank, Device &aux, Device &other, Device &far, int off) {
                verifyVoltaPair(rank, aux, rank.model.layer[index], rank.plans->exchange + BatchVal,
                                aux.plans->exchange + BatchVal, rank.plans->exchange + BatchAttn,
                                aux.plans->exchange + BatchAttn, attnEx(other, off), attnEx(far, off));
            };
            if (share)
                pair(peer, right, d, left, Q / 2);
            else
                attendVoltaPush(peer, peer.model.layer[index], m, localLayer(index), peer.t.mid + Q / 2,
                                attnEx(d, Q / 2), attnEx(left, Q / 2), attnEx(right, Q / 2),
                                peer.plans->exchange + BatchVal,
                                fuse ? peer.plans->exchange + BatchAttn : nullptr);
            GPU(cudaSetDevice(d.device));
            if (nv4)
                localLinearNVFP4<false, true, true>(
                    d, d.t.x, w1.w, w1.s4, w1.scale2, d.t.packed, m, n1, w1.k, stride1,
                    share ? reinterpret_cast<B *>(left.plans->exchange + BatchVal) : nullptr, halfIn1);
            else
                localLinear<true, false>(d, d.t.x, w1.w, w1.s, d.t.packed, m, n1, w1.k, stride1, nullptr,
                                         halfIn1);
            if (share)
                pair(d, left, peer, right, 0);
            else
                attendVoltaPush(d, d.model.layer[index], m, localLayer(index), d.t.mid, attnEx(peer, 0),
                                attnEx(left, 0), attnEx(right, 0), d.plans->exchange + BatchVal,
                                fuse ? d.plans->exchange + BatchAttn : nullptr);

            // In the fused path, each attention merge already gathered the opposite half.
            constexpr int phase = BatchNorm0;
            auto &norm = d.plans->norm;
            norm = {{d.plans->exchange + phase, peer.plans->exchange + phase, left.plans->exchange + phase,
                     right.plans->exchange + phase}};
            auto recvAttnAndO = [&](Device &rank, int colOff, const uint8_t *weight, const float *scales,
                                    const uint8_t *scales4, B *nextX, int recvStartVec, int recvColsVec) {
                GPU(cudaSetDevice(rank.device));
                if (!share && fuse && recvColsVec == Q / 8) {
                    NormStage stage{l.post, l.ff, reinterpret_cast<float *>(rank.plans->weight)};
                    receiveAttention4<<<NormStage::blocks + (m * (Q / 8) + 255) / 256, 256, 0, rank.stream>>>(
                        rank.plans->exchange + BatchAttn, rank.t.mid, m * (Q / 8), stage);
                } else if (!share && recvColsVec == Q / 8)
                    receiveVec16Kernel<<<(m * (Q / 8) + 127) / 128, 128, 0, rank.stream>>>(
                        rank.plans->exchange + BatchAttn, rank.t.mid, m * (Q / 8));
                else if (!fuse)
                    receiveRect2D<<<(m * recvColsVec + 127) / 128, 128, 0, rank.stream>>>(
                        rank.plans->exchange + BatchAttn, rank.t.mid, m, Q / 8, recvStartVec, recvColsVec);
                if (nv4)
                    return distributed(rank, colOff, weight, scales4);
                if (rank.device > 0) {
                    localLinear<true, false, true>(rank, rank.t.mid, weight, scales, nullptr, m, n2, w2.k, H,
                                                   reinterpret_cast<B *>(norm.rank[0]) + colOff, true);
                    receiveVec16Kernel<<<(m * (H / 8) + 127) / 128, 128, 0, rank.stream>>>(
                        norm.rank[rank.device], nextX, m * (H / 8));
                } else {
                    localLinear<true, false>(rank, rank.t.mid, weight, scales, d.t.proj, m, n2, w2.k, H,
                                             nullptr, true);
                }
            };
            recvAttnAndO(right, 3 * n2, wR2, sR2, s4R2, right.t.x, 0, Q / 8);
            recvAttnAndO(left, n2, wL2, sL2, s4L2, left.t.x, 0, Q / 8);
            recvAttnAndO(peer, H / 2, w2.other, w2.otherScales, w2.otherS4, peer.t.hidden, 0, Q / 16);
            recvAttnAndO(d, 0, w2.w, w2.s, w2.s4, nullptr, Q / 16, Q / 16);
        } else {
            // GateUp publishes the local shard to the other three ranks.
            auto gatePush = [&](Device &rank, const B *x, int off, const uint8_t *weight, const float *scales,
                                const uint8_t *scales4, Device &o1, Device &o2, Device &o3) {
                GPU(cudaSetDevice(rank.device));
                auto slot = [&](Device &dest) {
                    return reinterpret_cast<B *>(dest.plans->exchange + BatchGate) + off;
                };
                if (fuse)
                    return gateGather4(rank, x, off, weight, scales4, w1.scale2, o1, o2, o3);
                if (nv4)
                    localLinearNVFP4<true, true, true>(rank, x, weight, scales4, w1.scale2, rank.t.mid + off, m,
                                                       n1, w1.k, F, slot(o1), true, false, {slot(o2), slot(o3)},
                                                       true);
                else
                    localLinear<true, true, true>(rank, x, weight, scales, rank.t.mid + off, m, n1, w1.k, F,
                                                  slot(o1), true, false, {slot(o2), slot(o3)}, true);
                receiveMidSkip2D<<<(m * 3 * (F / 32) + 127) / 128, 128, 0, rank.stream>>>(
                    rank.plans->exchange + BatchGate, rank.t.mid, m, F / 8, off / 8, F / 32);
            };
            gatePush(right, right.t.x, 3 * F / 4, wR, sR, s4R, d, peer, left);
            gatePush(left, left.t.x, F / 4, wL, sL, s4L, d, peer, right);
            gatePush(peer, peer.t.hidden, F / 2, w1.other, w1.otherScales, w1.otherS4, d, left, right);
            gatePush(d, d.t.x, 0, w1.w, w1.s, w1.s4, peer, left, right);

            // The final Down writes to rank 0 and joins via events.
            if (lastLayer) {
                auto lastDown = [&](Device &rank, const uint8_t *w, const float *s, const uint8_t *s4,
                                    int off) {
                    if (nv4)
                        localLinearNVFP4<false, false, true>(rank, rank.t.mid, w, s4, w2.scale2, d.t.proj + off,
                                                             m, n2, w2.k, H, nullptr, true);
                    else
                        localLinear<true>(rank, rank.t.mid, w, s, d.t.proj + off, m, n2, w2.k, H, nullptr,
                                          true);
                };
                GPU(cudaSetDevice(right.device));
                lastDown(right, wR2, sR2, s4R2, 3 * n2);
                GPU(cudaEventRecord(rp->done, right.stream));
                GPU(cudaSetDevice(left.device));
                lastDown(left, wL2, sL2, s4L2, n2);
                GPU(cudaEventRecord(lp->done, left.stream));
                GPU(cudaSetDevice(peer.device));
                lastDown(peer, w2.other, w2.otherScales, w2.otherS4, H / 2);
                GPU(cudaEventRecord(d.received, peer.stream));
                GPU(cudaSetDevice(d.device));
                lastDown(d, w2.w, w2.s, w2.s4, 0);
                d.plans->pushBatch = false;
                GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
                GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
                GPU(cudaStreamWaitEvent(d.stream, rp->done, 0));
            } else {
                constexpr int phase = BatchNorm1;
                auto &norm = d.plans->norm;
                norm = {{d.plans->exchange + phase, peer.plans->exchange + phase, left.plans->exchange + phase,
                         right.plans->exchange + phase}};
                auto downPush = [&](Device &rank, int colOff, const uint8_t *weight, const float *scales,
                                    const uint8_t *scales4, B *nextX) {
                    GPU(cudaSetDevice(rank.device));
                    if (nv4)
                        return distributed(rank, colOff, weight, scales4);
                    localLinear<true, false, true>(rank, rank.t.mid, weight, scales, nullptr, m, n2, w2.k, H,
                                                   reinterpret_cast<B *>(norm.rank[0]) + colOff, true);
                    receiveVec16Kernel<<<(m * (H / 8) + 127) / 128, 128, 0, rank.stream>>>(
                        norm.rank[rank.device], nextX, m * (H / 8));
                };
                downPush(right, 3 * n2, wR2, sR2, s4R2, right.t.x);
                downPush(left, n2, wL2, sL2, s4L2, left.t.x);
                downPush(peer, H / 2, w2.other, w2.otherScales, w2.otherS4, peer.t.hidden);
                GPU(cudaSetDevice(d.device));
                if (nv4)
                    return distributed(d, 0, w2.w, w2.s4);
                localLinear<true>(d, d.t.mid, w2.w, w2.s, d.t.proj, m, n2, w2.k, H, nullptr, true);
            }
        }
        return;
    }

    if (Ffn && push) {
        static_assert(F % 512 == 0);
        auto gate = [&](Device &rank, const B *x, int offset, const uint8_t *w, const float *scale,
                        const uint8_t *scale4, Device &o1, Device &o2, Device &o3) {
            GPU(cudaSetDevice(rank.device));
            auto slot = [&](Device &dest) {
                return reinterpret_cast<B *>(reinterpret_cast<unsigned *>(dest.plans->exchange + GateOffset) +
                                             offset);
            };
            if (nv4)
                nvfp4Dot4<true, true, false, false, 2, true><<<(n1 / 2 + 3) / 4, 256, 0, rank.stream>>>(
                    x, w, scale4, w1.scale2, rank.t.mid + offset, slot(o1), n1 / 2, H, {slot(o2), slot(o3)});
            else
                fp8Dot<H, true, true><<<n1 / 2, 256, 0, rank.stream>>>(x, w, scale, rank.t.mid + offset,
                                                                       slot(o1), n1 / 2, {slot(o2), slot(o3)});
            receiveColumnsSkip<<<(3 * F / 4) / 128, 128, 0, rank.stream>>>(
                reinterpret_cast<unsigned *>(rank.plans->exchange + GateOffset), rank.t.mid, offset, F / 4);
        };
        gate(right, right.t.x, 3 * F / 4, wR, sR, s4R, d, peer, left);
        gate(left, left.t.x, F / 4, wL, sL, s4L, d, peer, right);
        gate(peer, peer.t.hidden, F / 2, w1.other, w1.otherScales, w1.otherS4, d, left, right);
        gate(d, d.t.x, 0, w1.w, w1.s, w1.s4, peer, left, right);
    } else {
        auto partner = [&](Device &rank, Device &primary, Device &other, int off, const uint8_t *weight,
                           const float *scales, const uint8_t *scales4, cudaEvent_t done) {
            GPU(cudaSetDevice(rank.device));
            if (push) {
                auto *dst = reinterpret_cast<B *>(primary.plans->exchange + ValueOffset);
                if (nv4)
                    nvfp4Dot4<false, false, true, false, 1, true><<<(n1 + 3) / 4, 128, 0, rank.stream>>>(
                        rank.t.x, weight, scales4, w1.scale2, dst, nullptr, n1, H);
                else
                    fp8DotMulti<H, false, 4, false, true>
                        <<<n1 / 4, 128, 0, rank.stream>>>(rank.t.x, weight, scales, dst, nullptr, n1);
                return;
            }
            if (!Ffn && m == 1) {
                Layer &layer = primary.model.layer[index];
                ValueTile cache{layer.cache + size_t(primary.batch) * layer.cap * D,
                                layer.cap & 15 ? voltaTail(primary, layer, 1) : nullptr, primary.t.row,
                                layer.cap};
                if (nv4)
                    nvfp4Dot4<false, false, false, true, 1, true><<<(n1 + 3) / 4, 128, 0, rank.stream>>>(
                        rank.t.x, weight, scales4, w1.scale2, primary.t.packed + offP, nullptr, n1, H, {},
                        cache);
                else
                    fp8DotMulti<H, false, 4, true><<<n1 / 4, 128, 0, rank.stream>>>(
                        rank.t.x, weight, scales, primary.t.packed + offP, nullptr, n1, {}, cache);
            } else {
                if (nv4)
                    localLinearNVFP4<Ffn, false, true>(
                        rank, rank.t.x, weight, scales4, w1.scale2,
                        Ffn ? primary.t.mid + off + offP : primary.t.packed + offP, m, n1, w1.k, stride1,
                        Ffn ? other.t.mid + off + offP : nullptr, halfIn1);
                else
                    localLinear<true, Ffn>(rank, rank.t.x, weight, scales,
                                           Ffn ? primary.t.mid + off + offP : primary.t.packed + offP, m, n1,
                                           w1.k, stride1, Ffn ? other.t.mid + off + offP : nullptr, halfIn1);
            }
            GPU(cudaEventRecord(done, rank.stream));
        };
        partner(right, peer, d, F / 2, wR, sR, s4R, rp->done);
        partner(left, d, peer, 0, wL, sL, s4L, lp->done);
        auto attend = [&](Device &rank, Device &other, int off, cudaEvent_t ready) {
            Layer &layer = rank.model.layer[index];
            if (push) {
                auto slot = [&](Device &dest) {
                    return reinterpret_cast<B *>(dest.plans->exchange + AttentionOffset + off / 4);
                };
                attendVoltaReady(rank, layer, localLayer(index), rank.t.mid + off, slot(other), ready,
                                 slot(left), slot(right), rank.plans->exchange + ValueOffset);
            } else if (m == 1)
                attendVoltaReady(rank, layer, localLayer(index), rank.t.mid + off, other.t.mid + off, ready);
            else {
                GPU(cudaStreamWaitEvent(rank.stream, ready, 0));
                attendShard(rank, layer, m, localLayer(index), rank.t.mid + off, other.t.mid + off, nullptr);
            }
        };
        GPU(cudaSetDevice(peer.device));
        if (nv4)
            localLinearNVFP4<Ffn, false, true>(peer, peer.t.hidden, w1.other, w1.otherS4, w1.scale2,
                                               Ffn ? peer.t.mid + F / 2 : peer.t.packed, m, n1, w1.k, stride1,
                                               Ffn ? d.t.mid + F / 2 : nullptr, halfIn1);
        else
            localLinear<true, Ffn>(peer, peer.t.hidden, w1.other, w1.otherScales,
                                   Ffn ? peer.t.mid + F / 2 : peer.t.packed, m, n1, w1.k, stride1,
                                   Ffn ? d.t.mid + F / 2 : nullptr, halfIn1);
        if constexpr (!Ffn)
            attend(peer, d, Q / 2, rp->done);
        if (!push)
            GPU(cudaEventRecord(d.received, peer.stream));

        GPU(cudaSetDevice(d.device));
        if (nv4)
            localLinearNVFP4<Ffn, false, true>(d, d.t.x, w1.w, w1.s4, w1.scale2, Ffn ? d.t.mid : d.t.packed, m,
                                               n1, w1.k, stride1, Ffn ? peer.t.mid : nullptr, halfIn1);
        else
            localLinear<true, Ffn>(d, d.t.x, w1.w, w1.s, Ffn ? d.t.mid : d.t.packed, m, n1, w1.k, stride1,
                                   Ffn ? peer.t.mid : nullptr, halfIn1);
        if constexpr (!Ffn)
            attend(d, peer, 0, lp->done);
        if (push) {
            // Ranks 0 and 1 already wrote their half locally.
            auto collect = [&](Device &rank, int off, int n) {
                GPU(cudaSetDevice(rank.device));
                auto *src = rank.plans->exchange + AttentionOffset + off / 4;
                receiveRow<<<n / 512, 128, 0, rank.stream>>>(src, rank.t.mid + off);
            };
            collect(right, 0, Q);
            collect(left, 0, Q);
            collect(peer, 0, Q / 2);
            collect(d, Q / 2, Q / 2);
        } else {
            GPU(cudaEventRecord(d.sent, d.stream));

            // Enqueue all event waits before recording the next generation.
            GPU(cudaSetDevice(right.device));
            GPU(cudaStreamWaitEvent(right.stream, d.sent, 0));
            GPU(cudaStreamWaitEvent(right.stream, d.received, 0));
            if constexpr (Ffn)
                GPU(cudaStreamWaitEvent(right.stream, lp->done, 0));

            GPU(cudaSetDevice(left.device));
            GPU(cudaStreamWaitEvent(left.stream, d.sent, 0));
            GPU(cudaStreamWaitEvent(left.stream, d.received, 0));
            if constexpr (Ffn)
                GPU(cudaStreamWaitEvent(left.stream, rp->done, 0));

            GPU(cudaSetDevice(peer.device));
            GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
            if constexpr (Ffn) {
                GPU(cudaStreamWaitEvent(peer.stream, lp->done, 0));
                GPU(cudaStreamWaitEvent(peer.stream, rp->done, 0));
            }

            GPU(cudaSetDevice(d.device));
            GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
            if constexpr (Ffn) {
                GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
                GPU(cudaStreamWaitEvent(d.stream, rp->done, 0));
            }
        }
    }
    // Second stage: O or Down, with direct fan-in to rank 0.
    Matrix w2 = Ffn ? l.down : l.o;
    const int n2 = H / 4;
    auto *wL2 = w2.w + size_t(n2) * (nv4 ? (w2.k >> 1) : w2.k);
    auto *sL2 = nv4 ? nullptr : reinterpret_cast<const float *>(wL2 + size_t(n2) * w2.k);
    auto *s4L2 = nv4 ? w2.s4 + size_t(n2) * (w2.k >> 4) : nullptr;
    auto *wR2 = w2.other + size_t(n2) * (nv4 ? (w2.k >> 1) : w2.k);
    auto *sR2 = nv4 ? nullptr : reinterpret_cast<const float *>(wR2 + size_t(n2) * w2.k);
    auto *s4R2 = nv4 ? w2.otherS4 + size_t(n2) * (w2.k >> 4) : nullptr;

    if (push && (!Ffn || &l != &d.model.layer[L - 1])) {
        static_assert(H % 512 == 0);
        constexpr int phase = Ffn ? H / 2 : 0;
        auto &norm = d.plans->norm;
        norm = {{d.plans->exchange + phase, peer.plans->exchange + phase, left.plans->exchange + phase,
                 right.plans->exchange + phase}};
        auto project = [&](Device &rank, int offset, const uint8_t *weight, const float *scales,
                           const uint8_t *scales4, B *x) {
            GPU(cudaSetDevice(rank.device));
            auto *dst = reinterpret_cast<B *>(reinterpret_cast<unsigned *>(norm.rank[0]) + offset);
            if (nv4) {
                if (w2.k == F)
                    nvfp4Dot4<false, true, false, false, 2, true><<<n2 / 4, 256, 0, rank.stream>>>(
                        rank.t.mid, weight, scales4, w2.scale2, nullptr, dst, n2, w2.k);
                else
                    nvfp4Dot4<false, true, false, false, 1><<<(n2 + 3) / 4, 128, 0, rank.stream>>>(
                        rank.t.mid, weight, scales4, w2.scale2, nullptr, dst, n2, w2.k);
            } else
                fp8Dot<Ffn ? F : Q, false, true>
                    <<<n2, 256, 0, rank.stream>>>(rank.t.mid, weight, scales, nullptr, dst, n2);
            receiveRow<<<H / 512, 128, 0, rank.stream>>>(norm.rank[rank.device], x);
        };
        project(right, 3 * n2, wR2, sR2, s4R2, right.t.x);
        project(left, n2, wL2, sL2, s4L2, left.t.x);
        project(peer, 2 * n2, w2.other, w2.otherScales, w2.otherS4, peer.t.hidden);
        GPU(cudaSetDevice(d.device));
        if (nv4)
            localLinearNVFP4<false, false, true>(d, d.t.mid, w2.w, w2.s4, w2.scale2, d.t.proj, m, n2, w2.k, H,
                                                 nullptr, false);
        else
            localLinear<true>(d, d.t.mid, w2.w, w2.s, d.t.proj, m, n2, w2.k, H, nullptr, false);
        return;
    }
    auto run2 = [&](Device &rank, const uint8_t *w, const float *s, const uint8_t *s4, int off) {
        if (nv4)
            localLinearNVFP4<false, false, true>(rank, rank.t.mid, w, s4, w2.scale2, d.t.proj + off, m, n2,
                                                 w2.k, H, nullptr, m > 1);
        else
            localLinear<true>(rank, rank.t.mid, w, s, d.t.proj + off, m, n2, w2.k, H, nullptr, m > 1);
    };
    GPU(cudaSetDevice(right.device));
    run2(right, wR2, sR2, s4R2, 3 * n2);
    GPU(cudaEventRecord(rp->done, right.stream));

    GPU(cudaSetDevice(left.device));
    run2(left, wL2, sL2, s4L2, n2);
    GPU(cudaEventRecord(lp->done, left.stream));

    GPU(cudaSetDevice(peer.device));
    run2(peer, w2.other, w2.otherScales, w2.otherS4, H / 2);
    GPU(cudaEventRecord(d.received, peer.stream));

    GPU(cudaSetDevice(d.device));
    run2(d, w2.w, w2.s, w2.s4, 0);
    GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
    GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
    GPU(cudaStreamWaitEvent(d.stream, rp->done, 0));
}
template <bool Ffn> static void paired(Device &d, Layer &l, int index, int m) {
    if (m <= TuringSmallRows && d.plans->partner)
        return pairedSmall4<Ffn>(d, l, index, m);
    auto &peer = *d.peer;
    if (!Ffn && index == 0) {
        d.plans->pushDecode = canPublish(d, m);
        d.plans->pushBatch = canPublishBatch(d, m);
    }
    const bool push = d.plans->pushDecode;
    const bool pushB = d.plans->pushBatch;
    bool large = m > TuringSmallRows;
    const bool nv4 = d.nvTarget;
    if (pushB) {
        bool first = !Ffn && index == 0;
        if (first) {
            copyRowsToPeer(d, m);
            forkPeer(d);
            copyPeerBytes(peer, d.t.x, peer.t.hidden, m * H / 8);
            if (nv4)
                copyPeerBytes(peer, d.t.hidden, peerResidual(peer, m), m * H / 8);
        }
        Matrix w1 = Ffn ? l.gateup : l.qkv;
        Matrix w2 = Ffn ? l.down : l.o;
        const bool halfIn1 = Ffn || index > 0;
        const bool lastLayer = Ffn && (&l == &d.model.layer[L - 1]);

        NormStage stage{Ffn ? l.out : l.post, Ffn ? (lastLayer ? nullptr : (&l)[1].pre) : l.ff,
                        reinterpret_cast<float *>(peer.plans->weight)};
        if constexpr (!Ffn) {
            auto attnEx = [&](Device &dest, int off) {
                return reinterpret_cast<B *>(dest.plans->exchange + BatchAttn) + off;
            };
            GPU(cudaSetDevice(peer.device));
            if (nv4)
                localLinearNVFP4<false, false, true>(peer, peer.t.hidden, w1.other, w1.otherS4, w1.scale2,
                                                     peer.t.packed, m, w1.n / 2, w1.k, Packed / 2, nullptr,
                                                     halfIn1);
            else
                localLinear<true, false>(peer, peer.t.hidden, w1.other, w1.otherScales, peer.t.packed, m,
                                         w1.n / 2, w1.k, Packed / 2, nullptr, halfIn1);
            attendVoltaPush(peer, peer.model.layer[index], m, localLayer(index), peer.t.mid + Q / 2,
                            attnEx(d, Q / 2), nullptr, nullptr, nullptr);

            GPU(cudaSetDevice(d.device));
            if (nv4)
                localLinearNVFP4<false, false, true>(d, d.t.x, w1.w, w1.s4, w1.scale2, d.t.packed, m, w1.n / 2,
                                                     w1.k, Packed / 2, nullptr, halfIn1);
            else
                localLinear<true, false>(d, d.t.x, w1.w, w1.s, d.t.packed, m, w1.n / 2, w1.k, Packed / 2,
                                         nullptr, halfIn1);
            attendVoltaPush(d, d.model.layer[index], m, localLayer(index), d.t.mid, attnEx(peer, 0), nullptr,
                            nullptr, nullptr);

            constexpr int phase = BatchNorm0;
            d.plans->norm = {{d.plans->exchange + phase, peer.plans->exchange + phase}};
            GPU(cudaSetDevice(peer.device));
            receiveRect2D<<<(m * (Q / 16) + 127) / 128, 128, 0, peer.stream>>>(peer.plans->exchange + BatchAttn,
                                                                               peer.t.mid, m, Q / 8, 0, Q / 16);
            if (nv4)
                localLinearNVFP4<false, true, true>(
                    peer, peer.t.mid, w2.other, w2.otherS4, w2.scale2, peer.t.proj + H / 2, m, H / 2, w2.k, H,
                    reinterpret_cast<B *>(d.plans->norm.rank[0]) + H / 2, true, false, {}, false, stage);
            else
                localLinear<true, false, true>(peer, peer.t.mid, w2.other, w2.otherScales, nullptr, m, H / 2,
                                               w2.k, H, reinterpret_cast<B *>(d.plans->norm.rank[0]) + H / 2,
                                               true);
            if (!nv4)
                receiveVec16Kernel<<<(m * (H / 8) + 127) / 128, 128, 0, peer.stream>>>(
                    d.plans->norm.rank[1], peer.t.hidden, m * (H / 8));

            GPU(cudaSetDevice(d.device));
            receiveRect2D<<<(m * (Q / 16) + 127) / 128, 128, 0, d.stream>>>(d.plans->exchange + BatchAttn,
                                                                            d.t.mid, m, Q / 8, Q / 16, Q / 16);
            if (nv4)
                localLinearNVFP4<false, true, true>(d, d.t.mid, w2.w, w2.s4, w2.scale2, d.t.proj, m, H / 2,
                                                    w2.k, H, reinterpret_cast<B *>(d.plans->norm.rank[1]),
                                                    true);
            else
                localLinear<true>(d, d.t.mid, w2.w, w2.s, d.t.proj, m, H / 2, w2.k, H, nullptr, true);
        } else {
            GPU(cudaSetDevice(peer.device));
            if (nv4)
                localLinearNVFP4<true, true, true>(
                    peer, peer.t.hidden, w1.other, w1.otherS4, w1.scale2, peer.t.mid + F / 2, m, w1.n / 2, w1.k,
                    F, reinterpret_cast<B *>(d.plans->exchange + BatchGate) + F / 2, true);
            else
                localLinear<true, true, true>(
                    peer, peer.t.hidden, w1.other, w1.otherScales, peer.t.mid + F / 2, m, w1.n / 2, w1.k, F,
                    reinterpret_cast<B *>(d.plans->exchange + BatchGate) + F / 2, true);
            receiveRect2D<<<(m * (F / 16) + 127) / 128, 128, 0, peer.stream>>>(peer.plans->exchange + BatchGate,
                                                                               peer.t.mid, m, F / 8, 0, F / 16);

            GPU(cudaSetDevice(d.device));
            if (nv4)
                localLinearNVFP4<true, true, true>(d, d.t.x, w1.w, w1.s4, w1.scale2, d.t.mid, m, w1.n / 2, w1.k,
                                                   F, reinterpret_cast<B *>(peer.plans->exchange + BatchGate),
                                                   true);
            else
                localLinear<true, true, true>(d, d.t.x, w1.w, w1.s, d.t.mid, m, w1.n / 2, w1.k, F,
                                              reinterpret_cast<B *>(peer.plans->exchange + BatchGate), true);
            receiveRect2D<<<(m * (F / 16) + 127) / 128, 128, 0, d.stream>>>(d.plans->exchange + BatchGate,
                                                                            d.t.mid, m, F / 8, F / 16, F / 16);

            if (lastLayer) {
                GPU(cudaSetDevice(peer.device));
                if (nv4)
                    localLinearNVFP4<false, false, true>(peer, peer.t.mid, w2.other, w2.otherS4, w2.scale2,
                                                         d.t.proj + H / 2, m, H / 2, w2.k, H, nullptr, true);
                else
                    localLinear<true>(peer, peer.t.mid, w2.other, w2.otherScales, d.t.proj + H / 2, m, H / 2,
                                      w2.k, H, nullptr, true);
                GPU(cudaSetDevice(d.device));
                if (nv4)
                    localLinearNVFP4<false, false, true>(d, d.t.mid, w2.w, w2.s4, w2.scale2, d.t.proj, m, H / 2,
                                                         w2.k, H, nullptr, true);
                else
                    localLinear<true>(d, d.t.mid, w2.w, w2.s, d.t.proj, m, H / 2, w2.k, H, nullptr, true);
                d.plans->pushBatch = false;
                joinPeer(d);
            } else {
                constexpr int phase = BatchNorm1;
                d.plans->norm = {{d.plans->exchange + phase, peer.plans->exchange + phase}};
                GPU(cudaSetDevice(peer.device));
                if (nv4)
                    localLinearNVFP4<false, true, true>(
                        peer, peer.t.mid, w2.other, w2.otherS4, w2.scale2, peer.t.proj + H / 2, m, H / 2, w2.k,
                        H, reinterpret_cast<B *>(d.plans->norm.rank[0]) + H / 2, true, false, {}, false, stage);
                else
                    localLinear<true, false, true>(peer, peer.t.mid, w2.other, w2.otherScales, nullptr, m,
                                                   H / 2, w2.k, H,
                                                   reinterpret_cast<B *>(d.plans->norm.rank[0]) + H / 2, true);
                if (!nv4)
                    receiveVec16Kernel<<<(m * (H / 8) + 127) / 128, 128, 0, peer.stream>>>(
                        d.plans->norm.rank[1], peer.t.hidden, m * (H / 8));
                GPU(cudaSetDevice(d.device));
                if (nv4)
                    localLinearNVFP4<false, true, true>(d, d.t.mid, w2.w, w2.s4, w2.scale2, d.t.proj, m, H / 2,
                                                        w2.k, H, reinterpret_cast<B *>(d.plans->norm.rank[1]),
                                                        true);
                else
                    localLinear<true>(d, d.t.mid, w2.w, w2.s, d.t.proj, m, H / 2, w2.k, H, nullptr, true);
            }
        }
        return;
    }
    if (!large) {
        if (index == 0)
            copyRowsToPeer(d, m);
        if (!push || index == 0)
            forkPeer(d);
        if (index == 0)
            copyPeerBytes(peer, d.t.x, peer.t.hidden, m * H / 8);
    }
    auto first = [&](Device &r, Device &other, bool right) {
        Matrix w = Ffn ? l.gateup : l.qkv;
        B *src = large ? reinterpret_cast<B *>(r.plans->input) : (right ? r.t.hidden : r.t.x);
        int off = right ? (Ffn ? F : Q) / 2 : 0;
        B *dst = Ffn ? r.t.mid + off : r.t.packed;
        if (nv4)
            linearNVFP4<Ffn, true>(r, src, right ? w.other : w.w, right ? w.otherS4 : w.s4, w.scale2, dst, m,
                                   w.n / 2, w.k, Ffn ? F : Packed / 2, Ffn ? other.t.mid + off : nullptr,
                                   large || (m > 1 && (Ffn || index > 0)), Ffn && large, Ffn || index > 0);
        else
            linear<true, Ffn>(r, src, right ? w.other : w.w, right ? w.otherScales : w.s, dst, m, w.n / 2, w.k,
                              Ffn ? F : Packed / 2, Ffn ? other.t.mid + off : nullptr,
                              large || (m > 1 && (Ffn || index > 0)), Ffn && large, Ffn || index > 0);
        if constexpr (!Ffn)
            attendShard(r, r.model.layer[index], m, localLayer(index), r.t.mid + off, other.t.mid + off,
                        nullptr);
    };
    // Keep the attention event boundary and consume remote projections in the residual norm.
    if (push && Ffn) {
        static_assert(F % 256 == 0 && H % 512 == 0);
        auto gate = [&](Device &rank, Device &other, bool right) {
            GPU(cudaSetDevice(rank.device));
            auto w = l.gateup;
            auto *weight = static_cast<const uint8_t *>(right ? w.other : w.w);
            auto *dst = reinterpret_cast<B *>(other.plans->exchange + GateOffset);
            int off = right ? F / 2 : 0;
            if (nv4)
                nvfp4Dot4<true, true, false, false, 2><<<(F / 2 + 3) / 4, 256, 0, rank.stream>>>(
                    right ? rank.t.hidden : rank.t.x, weight, right ? w.otherS4 : w.s4, w.scale2,
                    rank.t.mid + off, dst, F / 2, H);
            else
                fp8Dot<H, true, true><<<F / 2, 256, 0, rank.stream>>>(right ? rank.t.hidden : rank.t.x, weight,
                                                                      right ? w.otherScales : w.s,
                                                                      rank.t.mid + off, dst, F / 2);
            receiveColumns<<<F / 256, 128, 0, rank.stream>>>(
                reinterpret_cast<unsigned *>(rank.plans->exchange + GateOffset), rank.t.mid + F / 2 - off);
        };
        gate(peer, d, true);
        gate(d, peer, false);
    } else {
        GPU(cudaSetDevice(peer.device));
        first(peer, d, true);
        GPU(cudaSetDevice(d.device));
        first(d, peer, false);
        exchangeBarrier(d);
    }
    auto second = [&](Device &r, Device &other, bool right) {
        Matrix w = Ffn ? l.down : l.o;
        int offset = right ? H / 2 : 0;
        B *dst = (large ? r.t.proj : d.t.proj) + offset;
        if (nv4)
            linearNVFP4<false, true>(r, r.t.mid, right ? w.other : w.w, right ? w.otherS4 : w.s4, w.scale2, dst,
                                     m, H / 2, w.k, H, large ? other.t.proj + offset : nullptr, m > 1);
        else
            linear<true>(r, r.t.mid, right ? w.other : w.w, right ? w.otherScales : w.s, dst, m, H / 2, w.k, H,
                         large ? other.t.proj + offset : nullptr, m > 1);
    };
    if (push && (!Ffn || &l != &d.model.layer[L - 1])) {
        constexpr int offset = Ffn ? H / 2 : 0;
        auto *recv = d.plans->exchange + offset;
        auto *send = peer.plans->exchange + offset;
        d.plans->norm = {{recv, send}};
        GPU(cudaSetDevice(peer.device));
        auto w = Ffn ? l.down : l.o;
        if (nv4) {
            if (w.k == F)
                nvfp4Dot4<false, true, false, false, 2><<<(H / 2 + 3) / 4, 256, 0, peer.stream>>>(
                    peer.t.mid, w.other, w.otherS4, w.scale2, nullptr, reinterpret_cast<B *>(recv), H / 2, w.k);
            else
                nvfp4Dot4<false, true, false, false, 1><<<(H / 2 + 3) / 4, 128, 0, peer.stream>>>(
                    peer.t.mid, w.other, w.otherS4, w.scale2, nullptr, reinterpret_cast<B *>(recv), H / 2, w.k);
        } else
            fp8Dot<Ffn ? F : Q, false, true>
                <<<H / 2, 256, 0, peer.stream>>>(peer.t.mid, static_cast<const uint8_t *>(w.other),
                                                 w.otherScales, nullptr, reinterpret_cast<B *>(recv), H / 2);
        receiveRow<<<H / 512, 128, 0, peer.stream>>>(send, peer.t.hidden);
        GPU(cudaSetDevice(d.device));
        second(d, peer, false);
        return;
    }
    GPU(cudaSetDevice(peer.device));
    second(peer, d, true);
    GPU(cudaSetDevice(d.device));
    second(d, peer, false);
    if (large)
        exchangeBarrier(d);
    else
        joinPeer(d);
}
void parallelAttention(Device &d, int layer, int m, bool) {
    paired<false>(d, d.model.layer[layer], layer, m);
}
void parallelFfn(Device &d, Layer &l, int m, bool) {
    if (!d.peer) {
        auto w = l.gateup;
        if (w.s4)
            linearNVFP4<true, true>(d, d.t.x, w.w, w.s4, w.scale2, d.t.mid, m, 2 * F, H, F, nullptr, m > 1,
                                    m > 1);
        else
            linear<true, true>(d, d.t.x, w.w, w.s, d.t.mid, m, 2 * F, H, F, nullptr, m > 1, m > 1);
        w = l.down;
        if (w.s4)
            linearNVFP4<false, true>(d, d.t.mid, w.w, w.s4, w.scale2, d.t.proj, m, H, F, H, nullptr, m > 1);
        else
            linear<true>(d, d.t.mid, w.w, w.s, d.t.proj, m, H, F, H, nullptr, m > 1);
        return;
    }
    paired<true>(d, l, -1, m);
}
// CUDA graph capture accepts kernels on a P2P stream, but not
// cudaMemcpyPeerAsync. Stage the shared input in the peer's L2 and
// have each shard write its own output columns without a gather buffer.
void densePair(Device &d, B *x, B *w, B *other, B *y, int m, int n, int k, bool peerReady) {
    if (!other) {
        if (!d.gg.parts.empty() && ggLinear(d, w, x, y, m, n, k))
            return;
        linear<false>(d, x, w, nullptr, y, m, n, k, n);
        return;
    }
    auto &peer = *d.peer;
    auto run = [&](Device &rank, B *weights, B *out) {
        B *input = x;
        if (&rank == &peer) {
            input = reinterpret_cast<B *>(peer.plans->input);
            if (!peerReady)
                copyRows<<<(m * k + 1023) / 1024, 128, 0, peer.stream>>>(x, input, m * k / 8);
        }
        if (n == Vocab)
            vocabLinear(rank, input, weights, out, m, n);
        else
            draftLinear(rank, input, weights, out, m, n / 2, k, n);
    };
    GPU(cudaEventRecord(d.sent, d.stream));
    GPU(cudaSetDevice(peer.device));
    GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
    run(peer, other, y + n / 2);
    GPU(cudaEventRecord(d.received, peer.stream));
    GPU(cudaSetDevice(d.device));
    run(d, w, y);
    GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
}
B *peerNormBuffer(Device &d) {
    return reinterpret_cast<B *>(d.peer->plans->input);
}
void forkPeer(Device &d) {
    auto &peer = *d.peer;
    GPU(cudaEventRecord(d.sent, d.stream));
    GPU(cudaSetDevice(peer.device));
    GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
}
void joinPeer(Device &d) {
    auto &peer = *d.peer;
    GPU(cudaSetDevice(peer.device));
    GPU(cudaEventRecord(d.received, peer.stream));
    GPU(cudaSetDevice(d.device));
    GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
}
void barrierPeer(Device &d) {
    exchangeBarrier(d);
}

void draftLinear(Device &d, B *x, B *w, B *y, int m, int n, int k, int stride) {
    linear<false>(d, x, w, nullptr, y, m, n, k, stride);
}
void draftLinearHalf(Device &d, B *x, B *w, B *y, int m, int n, int k, int stride, bool halfIn) {
    linear<false>(d, x, w, nullptr, y, m, n, k, stride, nullptr, halfIn);
}
void vocabLinear(Device &d, B *x, B *w, B *y, int m, int stride) {
    linear<false>(d, x, w, nullptr, y, m, Vocab / 2, H, stride);
}
void draftGateUp(Device &d, B *x, B *w, B *y, B *mirror, int m) {
    linear<false, true>(d, x, w, nullptr, y, m, mirror ? F : 2 * F, H, F, mirror);
}
void draftGateUpHalf(Device &d, B *x, B *w, B *y, B *mirror, int m, bool halfIn) {
    linear<false, true>(d, x, w, nullptr, y, m, mirror ? F : 2 * F, H, F, mirror, halfIn);
}
void denseHalf(Device &d, B *x, B *w, B *y, int m, int n, int k, bool halfIn) {
    linear<false>(d, x, w, nullptr, y, m, n, k, n, nullptr, halfIn);
}
void voltaPartnerBuffers(Device &d, B *&leftX, B *&rightX) {
    if (d.plans->partner && d.peer && d.peer->plans->partner) {
        leftX = d.plans->partner->rank.t.x;
        rightX = d.peer->plans->partner->rank.t.x;
    } else {
        leftX = rightX = nullptr;
    }
}
void voltaPartnerMid(Device &d, B *&leftMid, B *&rightMid) {
    if (d.plans->partner && d.peer && d.peer->plans->partner) {
        leftMid = d.plans->partner->rank.t.mid;
        rightMid = d.peer->plans->partner->rank.t.mid;
    } else {
        leftMid = rightMid = nullptr;
    }
}
// Direct 1-hop TP4/TP2 LM head: broadcasts from GPU 0 to all ranks (no copyRows,
// no convertInput when halfIn=true) and joins partners directly onto their primaries.
void vocabForkVolta(Device &d, const B *x, const B *peerX, B *y, B *peerY, int m, int stride, bool halfIn) {
    auto &peer = *d.peer;
    if (!d.plans->partner) {
        forkPeer(d);
        if (d.nvTarget)
            localLinearNVFP4<false>(peer, peerX, d.model.head4.other, d.model.head4.otherS,
                                    d.model.head4.scale2, peerY, m, Vocab / 2, H, Vocab / 2, nullptr, halfIn);
        else
            localLinear<false>(peer, peerX, d.model.otherHead, nullptr, peerY, m, Vocab / 2, H, Vocab / 2,
                               nullptr, halfIn);
        GPU(cudaSetDevice(d.device));
        if (d.nvTarget)
            localLinearNVFP4<false>(d, x, d.model.head4.w, d.model.head4.s, d.model.head4.scale2, y, m,
                                    Vocab / 2, H, stride, nullptr, halfIn);
        else
            localLinear<false>(d, x, d.model.head, nullptr, y, m, Vocab / 2, H, stride, nullptr, halfIn);
        return;
    }
    auto *lp = d.plans->partner;
    auto *rp = peer.plans->partner;
    auto &left = lp->rank;
    auto &right = rp->rank;
    constexpr int qv = Vocab / 4;
    GPU(cudaEventRecord(d.sent, d.stream));
    if (d.nvTarget) {
        const auto &h4 = d.model.head4;
        auto *wL = h4.w + size_t(qv) * (H / 2), *sL = h4.s + size_t(qv) * (H / 16);
        auto *wR = h4.other + size_t(qv) * (H / 2), *sR = h4.otherS + size_t(qv) * (H / 16);
        GPU(cudaSetDevice(right.device));
        GPU(cudaStreamWaitEvent(right.stream, d.sent, 0));
        localLinearNVFP4<false>(right, right.t.x, wR, sR, h4.scale2, peerY + qv, m, qv, H, Vocab / 2, nullptr,
                                halfIn);
        GPU(cudaEventRecord(rp->done, right.stream));
        GPU(cudaSetDevice(left.device));
        GPU(cudaStreamWaitEvent(left.stream, d.sent, 0));
        localLinearNVFP4<false>(left, left.t.x, wL, sL, h4.scale2, y + qv, m, qv, H, stride, nullptr, halfIn);
        GPU(cudaEventRecord(lp->done, left.stream));
        GPU(cudaSetDevice(peer.device));
        GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
        localLinearNVFP4<false>(peer, peerX, h4.other, h4.otherS, h4.scale2, peerY, m, qv, H, Vocab / 2,
                                nullptr, halfIn);
        GPU(cudaStreamWaitEvent(peer.stream, rp->done, 0));
        GPU(cudaSetDevice(d.device));
        localLinearNVFP4<false>(d, x, h4.w, h4.s, h4.scale2, y, m, qv, H, stride, nullptr, halfIn);
        GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
        return;
    }
    auto *wL = d.model.head + size_t(qv) * H;
    auto *wR = d.model.otherHead + size_t(qv) * H;
    GPU(cudaSetDevice(right.device));
    GPU(cudaStreamWaitEvent(right.stream, d.sent, 0));
    localLinear<false>(right, right.t.x, wR, nullptr, peerY + qv, m, qv, H, Vocab / 2, nullptr, halfIn);
    GPU(cudaEventRecord(rp->done, right.stream));
    GPU(cudaSetDevice(left.device));
    GPU(cudaStreamWaitEvent(left.stream, d.sent, 0));
    localLinear<false>(left, left.t.x, wL, nullptr, y + qv, m, qv, H, stride, nullptr, halfIn);
    GPU(cudaEventRecord(lp->done, left.stream));
    GPU(cudaSetDevice(peer.device));
    GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
    localLinear<false>(peer, peerX, d.model.otherHead, nullptr, peerY, m, qv, H, Vocab / 2, nullptr, halfIn);
    GPU(cudaStreamWaitEvent(peer.stream, rp->done, 0));
    GPU(cudaSetDevice(d.device));
    localLinear<false>(d, x, d.model.head, nullptr, y, m, qv, H, stride, nullptr, halfIn);
    GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
}
// Direct 1-hop TP4 Draft FC for decode (fuses partner copyRows + convertInput).
void draftFcVolta4(Device &d, int m) {
    auto &peer = *d.peer;
    auto &w = d.draft;
    auto *lp = d.plans->partner;
    auto *rp = peer.plans->partner;
    auto &left = lp->rank;
    auto &right = rp->rank;
    constexpr int K = H * DraftLayers;
    constexpr int qFc = H / 4;
    GPU(cudaEventRecord(d.sent, d.stream));
    if (d.nvDraft) {
        const auto &fc4 = w.fc4;
        auto *wL = fc4.w + size_t(qFc) * (K / 2), *sL = fc4.s + size_t(qFc) * (K / 16);
        auto *wR = fc4.other + size_t(qFc) * (K / 2), *sR = fc4.otherS + size_t(qFc) * (K / 16);
        auto launchPartner4 = [&](Device &rank, const B *srcFeat, const uint8_t *wt, const uint8_t *sc,
                                  int colOff) {
            GPU(cudaSetDevice(rank.device));
            GPU(cudaStreamWaitEvent(rank.stream, d.sent, 0));
            if (m > 1) {
                convertInput<<<(m * K + 2047) / 2048, 256, 0, rank.stream>>>(srcFeat, rank.plans->operand(K),
                                                                             m * K);
                localLinearNVFP4<false>(rank, reinterpret_cast<const B *>(rank.plans->operand(K)), wt, sc,
                                        fc4.scale2, d.t.proj + colOff, m, qFc, K, H, nullptr, true);
            } else {
                copyRows<<<(m * K + 1023) / 1024, 128, 0, rank.stream>>>(srcFeat, rank.t.x, m * K / 8);
                localLinearNVFP4<false>(rank, rank.t.x, wt, sc, fc4.scale2, d.t.proj + colOff, m, qFc, K, H,
                                        nullptr, false);
            }
        };
        launchPartner4(right, peer.draft.features, wR, sR, 3 * qFc);
        GPU(cudaEventRecord(rp->done, right.stream));
        launchPartner4(left, w.features, wL, sL, qFc);
        GPU(cudaEventRecord(lp->done, left.stream));
        GPU(cudaSetDevice(peer.device));
        GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
        localLinearNVFP4<false>(peer, peer.draft.features, fc4.other, fc4.otherS, fc4.scale2, d.t.proj + H / 2,
                                m, qFc, K, H);
        GPU(cudaEventRecord(d.received, peer.stream));
        GPU(cudaSetDevice(d.device));
        localLinearNVFP4<false>(d, w.features, fc4.w, fc4.s, fc4.scale2, d.t.proj, m, qFc, K, H);
        GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
        GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
        GPU(cudaStreamWaitEvent(d.stream, rp->done, 0));
        return;
    }
    auto *wL = w.fc + size_t(qFc) * K;
    auto *wR = w.otherFc + size_t(qFc) * K;
    auto launchPartner = [&](Device &rank, const B *srcFeat, B *weight, int colOff) {
        GPU(cudaSetDevice(rank.device));
        GPU(cudaStreamWaitEvent(rank.stream, d.sent, 0));
        if (m > 1) {
            convertInput<<<(m * K + 2047) / 2048, 256, 0, rank.stream>>>(srcFeat, rank.plans->operand(K),
                                                                         m * K);
            localLinear<false>(rank, reinterpret_cast<const B *>(rank.plans->operand(K)), weight, nullptr,
                               d.t.proj + colOff, m, qFc, K, H, nullptr, true);
        } else {
            copyRows<<<(m * K + 1023) / 1024, 128, 0, rank.stream>>>(srcFeat, rank.t.x, m * K / 8);
            localLinear<false>(rank, rank.t.x, weight, nullptr, d.t.proj + colOff, m, qFc, K, H, nullptr,
                               false);
        }
    };
    launchPartner(right, peer.draft.features, wR, 3 * qFc);
    GPU(cudaEventRecord(rp->done, right.stream));
    launchPartner(left, w.features, wL, qFc);
    GPU(cudaEventRecord(lp->done, left.stream));
    GPU(cudaSetDevice(peer.device));
    GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
    localLinear<false>(peer, peer.draft.features, w.otherFc, nullptr, d.t.proj + H / 2, m, qFc, K, H);
    GPU(cudaEventRecord(d.received, peer.stream));
    GPU(cudaSetDevice(d.device));
    localLinear<false>(d, w.features, w.fc, nullptr, d.t.proj, m, qFc, K, H);
    GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
    GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
    GPU(cudaStreamWaitEvent(d.stream, rp->done, 0));
}
// Direct 1-hop TP4 Draft FFN (GateUp -> exchange -> Down) without copyRows/convertInput.
void draftFfnVolta4(Device &d, DraftLayer &l, int m, bool halfIn) {
    auto &peer = *d.peer;
    auto *lp = d.plans->partner;
    auto *rp = peer.plans->partner;
    auto &left = lp->rank;
    auto &right = rp->rank;
    constexpr int qGate = F / 2;
    constexpr int qOff = F / 4;
    const bool nv4 = d.nvDraft;
    GPU(cudaEventRecord(d.sent, d.stream));
    const bool gather = nv4 && m == 8 && halfIn && canPublishBatch(d, m);
    if (gather) {
        const auto &g = l.gateup4;
        auto run = [&](Device &rank, const B *x, int off, const uint8_t *w, const uint8_t *s, Device &other,
                       Device &a, Device &b) {
            GPU(cudaSetDevice(rank.device));
            if (&rank != &d)
                GPU(cudaStreamWaitEvent(rank.stream, d.sent, 0));
            gateGather4(rank, x, off, w, s, g.scale2, other, a, b);
        };
        constexpr size_t wOffset = size_t(qGate) * (H / 2), sOffset = size_t(qGate) * (H / 16);
        run(right, right.t.x, 3 * qOff, g.other + wOffset, g.otherS + sOffset, d, peer, left);
        run(left, left.t.x, qOff, g.w + wOffset, g.s + sOffset, d, peer, right);
        run(peer, peerNormBuffer(d), 2 * qOff, g.other, g.otherS, d, left, right);
        run(d, d.t.proj, 0, g.w, g.s, peer, left, right);
    } else if (nv4) {
        const auto &g4 = l.gateup4;
        auto *gL = g4.w + size_t(qGate) * (H / 2), *gsL = g4.s + size_t(qGate) * (H / 16);
        auto *gR = g4.other + size_t(qGate) * (H / 2), *gsR = g4.otherS + size_t(qGate) * (H / 16);
        GPU(cudaSetDevice(right.device));
        GPU(cudaStreamWaitEvent(right.stream, d.sent, 0));
        localLinearNVFP4<true>(right, right.t.x, gR, gsR, g4.scale2, peer.t.mid + F / 2 + qOff, m, qGate, H, F,
                               d.t.mid + F / 2 + qOff, halfIn);
        GPU(cudaEventRecord(rp->done, right.stream));
        GPU(cudaSetDevice(left.device));
        GPU(cudaStreamWaitEvent(left.stream, d.sent, 0));
        localLinearNVFP4<true>(left, left.t.x, gL, gsL, g4.scale2, d.t.mid + qOff, m, qGate, H, F,
                               peer.t.mid + qOff, halfIn);
        GPU(cudaEventRecord(lp->done, left.stream));
        GPU(cudaSetDevice(peer.device));
        GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
        localLinearNVFP4<true>(peer, peerNormBuffer(d), g4.other, g4.otherS, g4.scale2, peer.t.mid + F / 2, m,
                               qGate, H, F, d.t.mid + F / 2, halfIn);
        GPU(cudaEventRecord(d.received, peer.stream));
        GPU(cudaSetDevice(d.device));
        localLinearNVFP4<true>(d, d.t.proj, g4.w, g4.s, g4.scale2, d.t.mid, m, qGate, H, F, peer.t.mid, halfIn);
        GPU(cudaEventRecord(d.sent, d.stream));
    } else {
        auto *gL = l.gateup + size_t(qGate) * H;
        auto *gR = l.otherGate + size_t(qGate) * H;
        GPU(cudaSetDevice(right.device));
        GPU(cudaStreamWaitEvent(right.stream, d.sent, 0));
        localLinear<false, true>(right, right.t.x, gR, nullptr, peer.t.mid + F / 2 + qOff, m, qGate, H, F,
                                 d.t.mid + F / 2 + qOff, halfIn);
        GPU(cudaEventRecord(rp->done, right.stream));
        GPU(cudaSetDevice(left.device));
        GPU(cudaStreamWaitEvent(left.stream, d.sent, 0));
        localLinear<false, true>(left, left.t.x, gL, nullptr, d.t.mid + qOff, m, qGate, H, F, peer.t.mid + qOff,
                                 halfIn);
        GPU(cudaEventRecord(lp->done, left.stream));
        GPU(cudaSetDevice(peer.device));
        GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
        localLinear<false, true>(peer, peerNormBuffer(d), l.otherGate, nullptr, peer.t.mid + F / 2, m, qGate, H,
                                 F, d.t.mid + F / 2, halfIn);
        GPU(cudaEventRecord(d.received, peer.stream));
        GPU(cudaSetDevice(d.device));
        localLinear<false, true>(d, d.t.proj, l.gateup, nullptr, d.t.mid, m, qGate, H, F, peer.t.mid, halfIn);
        GPU(cudaEventRecord(d.sent, d.stream));
    }

    if (!gather) {
        GPU(cudaSetDevice(right.device));
        GPU(cudaStreamWaitEvent(right.stream, d.sent, 0));
        GPU(cudaStreamWaitEvent(right.stream, d.received, 0));
        GPU(cudaStreamWaitEvent(right.stream, lp->done, 0));
        GPU(cudaSetDevice(left.device));
        GPU(cudaStreamWaitEvent(left.stream, d.sent, 0));
        GPU(cudaStreamWaitEvent(left.stream, d.received, 0));
        GPU(cudaStreamWaitEvent(left.stream, rp->done, 0));
        GPU(cudaSetDevice(peer.device));
        GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
        GPU(cudaStreamWaitEvent(peer.stream, lp->done, 0));
        GPU(cudaStreamWaitEvent(peer.stream, rp->done, 0));
        GPU(cudaSetDevice(d.device));
        GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
        GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
        GPU(cudaStreamWaitEvent(d.stream, rp->done, 0));
    }

    constexpr int qDown = H / 4;
    const bool downHalf = m > 1;
    if (nv4) {
        const auto &d4 = l.down4;
        auto *dL = d4.w + size_t(qDown) * (F / 2), *dsL = d4.s + size_t(qDown) * (F / 16);
        auto *dR = d4.other + size_t(qDown) * (F / 2), *dsR = d4.otherS + size_t(qDown) * (F / 16);
        GPU(cudaSetDevice(right.device));
        localLinearNVFP4<false>(right, right.t.mid, dR, dsR, d4.scale2, d.t.proj + 3 * qDown, m, qDown, F, H,
                                nullptr, downHalf);
        GPU(cudaEventRecord(rp->done, right.stream));
        GPU(cudaSetDevice(left.device));
        localLinearNVFP4<false>(left, left.t.mid, dL, dsL, d4.scale2, d.t.proj + qDown, m, qDown, F, H, nullptr,
                                downHalf);
        GPU(cudaEventRecord(lp->done, left.stream));
        GPU(cudaSetDevice(peer.device));
        localLinearNVFP4<false>(peer, peer.t.mid, d4.other, d4.otherS, d4.scale2, d.t.proj + H / 2, m, qDown, F,
                                H, nullptr, downHalf);
        GPU(cudaEventRecord(d.received, peer.stream));
        GPU(cudaSetDevice(d.device));
        localLinearNVFP4<false>(d, d.t.mid, d4.w, d4.s, d4.scale2, d.t.proj, m, qDown, F, H, nullptr, downHalf);
    } else {
        auto *dL = l.down + size_t(qDown) * F;
        auto *dR = l.otherDown + size_t(qDown) * F;
        GPU(cudaSetDevice(right.device));
        localLinear<false>(right, right.t.mid, dR, nullptr, d.t.proj + 3 * qDown, m, qDown, F, H, nullptr,
                           downHalf);
        GPU(cudaEventRecord(rp->done, right.stream));
        GPU(cudaSetDevice(left.device));
        localLinear<false>(left, left.t.mid, dL, nullptr, d.t.proj + qDown, m, qDown, F, H, nullptr, downHalf);
        GPU(cudaEventRecord(lp->done, left.stream));
        GPU(cudaSetDevice(peer.device));
        localLinear<false>(peer, peer.t.mid, l.otherDown, nullptr, d.t.proj + H / 2, m, qDown, F, H, nullptr,
                           downHalf);
        GPU(cudaEventRecord(d.received, peer.stream));
        GPU(cudaSetDevice(d.device));
        localLinear<false>(d, d.t.mid, l.down, nullptr, d.t.proj, m, qDown, F, H, nullptr, downHalf);
    }
    GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
    GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
    GPU(cudaStreamWaitEvent(d.stream, rp->done, 0));
}
// Direct 1-hop TP4 Draft QKV (sharded across all 4 GPUs: 1536 rows each!).
void draftQkvForkVolta4(Device &d, DraftLayer &l, int m, bool halfIn) {
    auto &peer = *d.peer;
    auto *lp = d.plans->partner;
    auto *rp = peer.plans->partner;
    auto &left = lp->rank;
    auto &right = rp->rank;
    constexpr int qQkv = DraftQKV / 4; // 1536
    GPU(cudaEventRecord(d.sent, d.stream));
    if (d.nvDraft) {
        const auto &q4 = l.qkv4;
        auto *wL = q4.w + size_t(qQkv) * (H / 2), *sL = q4.s + size_t(qQkv) * (H / 16);
        auto *wR = q4.other + size_t(qQkv) * (H / 2), *sR = q4.otherS + size_t(qQkv) * (H / 16);
        GPU(cudaSetDevice(right.device));
        GPU(cudaStreamWaitEvent(right.stream, d.sent, 0));
        localLinearNVFP4<false>(right, right.t.x, wR, sR, q4.scale2, peer.t.packed + qQkv, m, qQkv, H,
                                DraftQKV / 2, nullptr, halfIn);
        GPU(cudaEventRecord(rp->done, right.stream));
        GPU(cudaSetDevice(left.device));
        GPU(cudaStreamWaitEvent(left.stream, d.sent, 0));
        localLinearNVFP4<false>(left, left.t.x, wL, sL, q4.scale2, d.t.packed + qQkv, m, qQkv, H, DraftQKV / 2,
                                nullptr, halfIn);
        GPU(cudaEventRecord(lp->done, left.stream));
        GPU(cudaSetDevice(peer.device));
        GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
        localLinearNVFP4<false>(peer, peerNormBuffer(d), q4.other, q4.otherS, q4.scale2, peer.t.packed, m, qQkv,
                                H, DraftQKV / 2, nullptr, halfIn);
        GPU(cudaStreamWaitEvent(peer.stream, rp->done, 0));
        GPU(cudaSetDevice(d.device));
        localLinearNVFP4<false>(d, d.t.proj, q4.w, q4.s, q4.scale2, d.t.packed, m, qQkv, H, DraftQKV / 2,
                                nullptr, halfIn);
        GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
        return;
    }
    auto *wL = l.qkv + size_t(qQkv) * H;
    auto *wR = l.otherQkv + size_t(qQkv) * H;
    GPU(cudaSetDevice(right.device));
    GPU(cudaStreamWaitEvent(right.stream, d.sent, 0));
    localLinear<false>(right, right.t.x, wR, nullptr, peer.t.packed + qQkv, m, qQkv, H, DraftQKV / 2, nullptr,
                       halfIn);
    GPU(cudaEventRecord(rp->done, right.stream));
    GPU(cudaSetDevice(left.device));
    GPU(cudaStreamWaitEvent(left.stream, d.sent, 0));
    localLinear<false>(left, left.t.x, wL, nullptr, d.t.packed + qQkv, m, qQkv, H, DraftQKV / 2, nullptr,
                       halfIn);
    GPU(cudaEventRecord(lp->done, left.stream));
    GPU(cudaSetDevice(peer.device));
    GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
    localLinear<false>(peer, peerNormBuffer(d), l.otherQkv, nullptr, peer.t.packed, m, qQkv, H, DraftQKV / 2,
                       nullptr, halfIn);
    GPU(cudaStreamWaitEvent(peer.stream, rp->done, 0));
    GPU(cudaSetDevice(d.device));
    localLinear<false>(d, d.t.proj, l.qkv, nullptr, d.t.packed, m, qQkv, H, DraftQKV / 2, nullptr, halfIn);
    GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
}
// Direct 1-hop TP4 Draft O (native BF16 or NVFP4, inputs already fanned to all 4 ranks in mid/attention).
void draftOVolta4(Device &d, DraftLayer &l, int m, bool halfIn) {
    auto &peer = *d.peer;
    auto *lp = d.plans->partner;
    auto *rp = peer.plans->partner;
    auto &left = lp->rank;
    auto &right = rp->rank;
    GPU(cudaSetDevice(peer.device));
    GPU(cudaEventRecord(d.received, peer.stream));
    GPU(cudaSetDevice(d.device));
    GPU(cudaEventRecord(d.sent, d.stream));
    GPU(cudaSetDevice(right.device));
    GPU(cudaStreamWaitEvent(right.stream, d.sent, 0));
    GPU(cudaStreamWaitEvent(right.stream, d.received, 0));
    GPU(cudaSetDevice(left.device));
    GPU(cudaStreamWaitEvent(left.stream, d.sent, 0));
    GPU(cudaStreamWaitEvent(left.stream, d.received, 0));
    GPU(cudaSetDevice(peer.device));
    GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
    GPU(cudaSetDevice(d.device));
    GPU(cudaStreamWaitEvent(d.stream, d.received, 0));

    constexpr int qO = H / 4;
    if (d.nvDraft) {
        const auto &o4 = l.o4;
        auto *wL = o4.w + size_t(qO) * (Q / 2), *sL = o4.s + size_t(qO) * (Q / 16);
        auto *wR = o4.other + size_t(qO) * (Q / 2), *sR = o4.otherS + size_t(qO) * (Q / 16);
        GPU(cudaSetDevice(right.device));
        localLinearNVFP4<false>(right, right.t.mid, wR, sR, o4.scale2, d.t.proj + 3 * qO, m, qO, Q, H, nullptr,
                                halfIn);
        GPU(cudaEventRecord(rp->done, right.stream));
        GPU(cudaSetDevice(left.device));
        localLinearNVFP4<false>(left, left.t.mid, wL, sL, o4.scale2, d.t.proj + qO, m, qO, Q, H, nullptr,
                                halfIn);
        GPU(cudaEventRecord(lp->done, left.stream));
        GPU(cudaSetDevice(peer.device));
        localLinearNVFP4<false>(peer, peer.t.mid, o4.other, o4.otherS, o4.scale2, d.t.proj + H / 2, m, qO, Q, H,
                                nullptr, halfIn);
        GPU(cudaEventRecord(d.received, peer.stream));
        GPU(cudaSetDevice(d.device));
        localLinearNVFP4<false>(d, d.t.attention, o4.w, o4.s, o4.scale2, d.t.proj, m, qO, Q, H, nullptr,
                                halfIn);
    } else {
        auto *wL = l.o + size_t(qO) * Q;
        auto *wR = l.otherO + size_t(qO) * Q;
        GPU(cudaSetDevice(right.device));
        localLinear<false>(right, right.t.mid, wR, nullptr, d.t.proj + 3 * qO, m, qO, Q, H, nullptr, halfIn);
        GPU(cudaEventRecord(rp->done, right.stream));
        GPU(cudaSetDevice(left.device));
        localLinear<false>(left, left.t.mid, wL, nullptr, d.t.proj + qO, m, qO, Q, H, nullptr, halfIn);
        GPU(cudaEventRecord(lp->done, left.stream));
        GPU(cudaSetDevice(peer.device));
        localLinear<false>(peer, peer.t.mid, l.otherO, nullptr, d.t.proj + H / 2, m, qO, Q, H, nullptr, halfIn);
        GPU(cudaEventRecord(d.received, peer.stream));
        GPU(cudaSetDevice(d.device));
        localLinear<false>(d, d.t.attention, l.o, nullptr, d.t.proj, m, qO, Q, H, nullptr, halfIn);
    }
    GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
    GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
    GPU(cudaStreamWaitEvent(d.stream, rp->done, 0));
}
// Direct 1-hop TP4 / TP2 / 1-card Draft Dynamic projection (sharded 4 ways on TP4).
void draftDynamicVolta(Device &d, const B *x, const B *peerX, B *w, B *otherW, B *y, int m, bool halfIn) {
    if (!otherW) {
        localLinear<false>(d, x, w, nullptr, y, m, Dynamic, H, Dynamic, nullptr, halfIn);
        return;
    }
    auto &peer = *d.peer;
    if (!d.plans->partner || m > TuringSmallRows) {
        forkPeer(d);
        localLinear<false>(peer, peerX, otherW, nullptr, y + Dynamic / 2, m, Dynamic / 2, H, Dynamic, nullptr,
                           halfIn);
        GPU(cudaSetDevice(d.device));
        localLinear<false>(d, x, w, nullptr, y, m, Dynamic / 2, H, Dynamic, nullptr, halfIn);
        joinPeer(d);
        return;
    }
    auto *lp = d.plans->partner;
    auto *rp = peer.plans->partner;
    auto &left = lp->rank;
    auto &right = rp->rank;
    constexpr int qDyn = Dynamic / 4; // 416
    auto *wL = w + size_t(qDyn) * H;
    auto *wR = otherW + size_t(qDyn) * H;
    GPU(cudaEventRecord(d.sent, d.stream));
    if (d.nvDraft && m == 8 && halfIn && canPublishBatch(d, m)) {
        auto *slots = d.plans->exchange + BatchGate;
        auto launch = [&](Device &rank, const B *input, const B *weight, int off) {
            GPU(cudaSetDevice(rank.device));
            GPU(cudaStreamWaitEvent(rank.stream, d.sent, 0));
            batchDot<false, false, 8, H, DynamicUnroll, 8, true><<<qDyn / 8, 256, 0, rank.stream>>>(
                input, weight, nullptr, nullptr, m, qDyn, H, Dynamic, reinterpret_cast<B *>(slots) + off);
        };
        launch(right, right.t.x, wR, 3 * qDyn);
        launch(left, left.t.x, wL, qDyn);
        launch(peer, peerX, otherW, 2 * qDyn);
        GPU(cudaSetDevice(d.device));
        constexpr int blocks = qDyn / 8 + (3 * qDyn + 255) / 256;
        draftDynamicReceive<<<blocks, 256, 0, d.stream>>>(x, w, y, slots);
        return;
    }
    GPU(cudaSetDevice(right.device));
    GPU(cudaStreamWaitEvent(right.stream, d.sent, 0));
    localLinear<false>(right, right.t.x, wR, nullptr, y + 3 * qDyn, m, qDyn, H, Dynamic, nullptr, halfIn);
    GPU(cudaEventRecord(rp->done, right.stream));
    GPU(cudaSetDevice(left.device));
    GPU(cudaStreamWaitEvent(left.stream, d.sent, 0));
    localLinear<false>(left, left.t.x, wL, nullptr, y + qDyn, m, qDyn, H, Dynamic, nullptr, halfIn);
    GPU(cudaEventRecord(lp->done, left.stream));
    GPU(cudaSetDevice(peer.device));
    GPU(cudaStreamWaitEvent(peer.stream, d.sent, 0));
    localLinear<false>(peer, peerX, otherW, nullptr, y + 2 * qDyn, m, qDyn, H, Dynamic, nullptr, halfIn);
    GPU(cudaEventRecord(d.received, peer.stream));
    GPU(cudaSetDevice(d.device));
    localLinear<false>(d, x, w, nullptr, y, m, qDyn, H, Dynamic, nullptr, halfIn);
    GPU(cudaStreamWaitEvent(d.stream, d.received, 0));
    GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
    GPU(cudaStreamWaitEvent(d.stream, rp->done, 0));
}
// Under TP4 Draft QKV sharding, rows 2048..3071 (l.kv / l.otherKv) reside physically
// on the partner GPU. Run Draft KV locally on the partner so weights never traverse NVLink.
void draftKvVolta(Device &d, B *x, B *w, B *y, int m, bool halfIn, bool prefill) {
    auto *p = d.plans->partner;
    if (!p) {
        localLinear<false>(d, x, w, nullptr, y, m, DraftKV, H, DraftKV, nullptr, halfIn);
        return;
    }
    auto &a = p->rank;
    GPU(cudaEventRecord(p->ready, d.stream));
    GPU(cudaSetDevice(a.device));
    GPU(cudaStreamWaitEvent(a.stream, p->ready, 0));
    if (prefill)
        copyRows<<<(m * H + 1023) / 1024, 128, 0, a.stream>>>(x, a.t.x, m * H / 8);
    localLinear<false>(a, a.t.x, w, nullptr, y, m, DraftKV, H, DraftKV, nullptr, halfIn);
    GPU(cudaEventRecord(p->done, a.stream));
    GPU(cudaSetDevice(d.device));
    GPU(cudaStreamWaitEvent(d.stream, p->done, 0));
}
// 1-hop batched TP4 Draft KV projection: partners wait directly on GPU 0's d.sent,
// execute all 5 layers back-to-back into primaries' mid scratch, and signal once.
void draftKvBatchForkVolta4(Device &d, int m, bool halfIn) {
    auto &peer = *d.peer;
    auto &w = d.draft;
    auto *lp = d.plans->partner;
    auto *rp = peer.plans->partner;
    auto &left = lp->rank;
    auto &right = rp->rank;
    static_assert(DraftLayers * DraftKV <= F);
    GPU(cudaEventRecord(d.sent, d.stream));
    GPU(cudaSetDevice(right.device));
    GPU(cudaStreamWaitEvent(right.stream, d.sent, 0));
    for (int i = 0; i < DraftLayers; ++i) {
        if (d.nvDraft)
            localLinearNVFP4<false>(right, right.t.x, w.layers[i].otherKv4W(), w.layers[i].otherKv4S(),
                                    w.layers[i].qkv4.scale2, peer.t.mid + size_t(i) * m * DraftKV, m, DraftKV,
                                    H, DraftKV, nullptr, halfIn);
        else
            localLinear<false>(right, right.t.x, w.layers[i].otherKv(), nullptr,
                               peer.t.mid + size_t(i) * m * DraftKV, m, DraftKV, H, DraftKV, nullptr, halfIn);
    }
    GPU(cudaEventRecord(rp->done, right.stream));
    GPU(cudaSetDevice(left.device));
    GPU(cudaStreamWaitEvent(left.stream, d.sent, 0));
    for (int i = 0; i < DraftLayers; ++i) {
        if (d.nvDraft)
            localLinearNVFP4<false>(left, left.t.x, w.layers[i].kv4W(), w.layers[i].kv4S(),
                                    w.layers[i].qkv4.scale2, d.t.mid + size_t(i) * m * DraftKV, m, DraftKV, H,
                                    DraftKV, nullptr, halfIn);
        else
            localLinear<false>(left, left.t.x, w.layers[i].kv(), nullptr, d.t.mid + size_t(i) * m * DraftKV, m,
                               DraftKV, H, DraftKV, nullptr, halfIn);
    }
    GPU(cudaEventRecord(lp->done, left.stream));
    GPU(cudaSetDevice(peer.device));
    GPU(cudaStreamWaitEvent(peer.stream, rp->done, 0));
    GPU(cudaSetDevice(d.device));
    GPU(cudaStreamWaitEvent(d.stream, lp->done, 0));
}
void nvfp4EmbedRms(Device &d, const NVFP4Mat &embed, B *dst, const Row *rows, int m, const B *features,
                   int limit) {
    nvfp4EmbedRmsKernel<<<m, H / 16, 0, d.stream>>>(embed.w, embed.s, embed.scale2, dst, rows, features, limit);
}
void nvfp4EmbedDraft(Device &d, const NVFP4Mat &embed, B *dst, const Row *anchors, int m, int width) {
    nvfp4EmbedDraftKernel<<<m, H / 16, 0, d.stream>>>(embed.w, embed.s, embed.scale2, dst, anchors, width);
}
void vocabNVFP4Single(Device &d, const B *x, B *y, int m, bool halfIn) {
    const auto &h4 = d.model.head4;
    localLinearNVFP4<false>(d, x, h4.w, h4.s, h4.scale2, y, m, Vocab, H, Vocab, nullptr, halfIn);
}
void draftLinearNVFP4(Device &d, const NVFP4Mat &mat, bool right, const B *x, B *y, int m, int n, int k,
                      int stride, B *mirror, bool halfIn, bool product) {
    const uint8_t *wPtr = right ? mat.other : mat.w;
    const uint8_t *sPtr = right ? mat.otherS : mat.s;
    if (product)
        linearNVFP4<true>(d, x, wPtr, sPtr, mat.scale2, y, m, n, k, stride, mirror, halfIn);
    else
        linearNVFP4<false>(d, x, wPtr, sPtr, mat.scale2, y, m, n, k, stride, mirror, halfIn);
}
void draftKvVoltaNVFP4(Device &d, const NVFP4Mat &qkv, bool right, const B *x, B *y, int m, bool halfIn,
                       bool prefill) {
    const int nCols = qkv.other ? DraftKV : 2 * DraftKV;
    const size_t rowOff = size_t(qkv.other ? Q / 2 : Q);
    const uint8_t *wPtr = (right ? qkv.other : qkv.w) + rowOff * (H / 2);
    const uint8_t *sPtr = (right ? qkv.otherS : qkv.s) + rowOff * (H / 16);
    auto *p = d.plans->partner;
    if (!p) {
        localLinearNVFP4<false>(d, x, wPtr, sPtr, qkv.scale2, y, m, nCols, H, nCols, nullptr, halfIn);
        return;
    }
    auto &a = p->rank;
    GPU(cudaEventRecord(p->ready, d.stream));
    GPU(cudaSetDevice(a.device));
    GPU(cudaStreamWaitEvent(a.stream, p->ready, 0));
    if (prefill)
        copyRows<<<(m * H + 1023) / 1024, 128, 0, a.stream>>>(x, a.t.x, m * H / 8);
    localLinearNVFP4<false>(a, a.t.x, wPtr, sPtr, qkv.scale2, y, m, nCols, H, nCols, nullptr, halfIn);
    GPU(cudaEventRecord(p->done, a.stream));
    GPU(cudaSetDevice(d.device));
    GPU(cudaStreamWaitEvent(d.stream, p->done, 0));
}
namespace {
__global__ void copyScoresHalf(const B *src, B *dst, int rows) {
    constexpr int HalfV = Vocab / 2;
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    int total = rows * HalfV;
    if (i < total) {
        int r = i / HalfV, c = i % HalfV;
        *reinterpret_cast<uint4 *>(dst + size_t(r) * Vocab + HalfV + c) =
            *reinterpret_cast<const uint4 *>(src + size_t(r) * HalfV + c);
    }
}
} // namespace
void gatherScoresTuring(Device &d, int rows) {
    auto &peer = *d.peer;
    forkPeer(d);
    int vecs = rows * (Vocab / 2) / 8;
    copyScoresHalf<<<(vecs + 255) / 256, 256, 0, peer.stream>>>(peer.t.scores, d.t.scores, rows);
    joinPeer(d);
}
void dense(Device &d, B *x, B *w, B *y, int m, int n, int k) {
    if (d.fqTarget && n == Vocab)
        return fqLinear(d, x, w, y, m, n, k);
    densePair(d, x, w, w == d.model.head ? d.model.otherHead : nullptr, y, m, n, k);
}
void projectTuring(Device &d, Matrix w, B *x, B *y, int m) {
    bool halfIn = m > 1 && (w.k == H || w.k == Q) && d.plans->normalized;
    if (w.s4)
        linearNVFP4<false, true>(d, x, w.w, w.s4, w.scale2, y, m, w.n, w.k, w.n, nullptr, halfIn);
    else
        linear<true>(d, x, w.w, w.s, y, m, w.n, w.k, w.n, nullptr, halfIn);
}
} // namespace fastmuse
