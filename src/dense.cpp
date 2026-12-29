#include "core.h"
#include <cublasLt.h>
#include <tuple>
namespace fastmuse {
struct Plan {
    int m = 0, n = 0, k = 0;
    uint64_t workspace = 0;
    struct Replay {
        B *input, *weights, *output;
        cudaGraphExec_t graph;
    } ops[12]{};
    int count = 0;
    ~Plan() {
        for (int i = 0; i < count; i++)
            cudaGraphExecDestroy(ops[i].graph);
    }
    cublasLtMatrixLayoutOpaque_t a{}, b{}, c{};
    cublasLtMatmulDescOpaque_t op{};
    cublasLtMatmulAlgo_t algo{};
    bool init(cublasLtHandle_t h, int rows, int cols, int inner, int stride = 0, bool nv = false, bool gguf = false) {
        m = rows;
        n = cols;
        k = inner;
        GPU(cublasLtMatrixLayoutInit(&a, CUDA_R_16BF, k, n, k));
        auto layout = [&](int tokens) {
            GPU(cublasLtMatrixLayoutInit(&b, CUDA_R_16BF, k, tokens, k));
            GPU(cublasLtMatrixLayoutInit(&c, CUDA_R_16BF, n, tokens, stride ? stride : n));
        };
        // Down and attention projections benefit from wider tiles once
        // there are enough token rows to fill the GPU. Only hint the search.
        // Validate with the actual shape below and keep split-K disabled.
        const bool wide = ((k == F || k == Q) && m > 512) || (n == Packed / 2 && m >= 2048);
        // Short NVFP4 panels need more thread blocks, especially Gate/Up.
        const bool small = nv && m <= 512;
        const int panelHint = small ? (k == H && n == F / 2 ? 128 : 256) : (wide ? 16384 : 4096);
        // Keep enough CTAs for short native GGUF panels.
        layout(stride ? (gguf && m <= 256 ? 256 : panelHint) : m);
        GPU(cublasLtMatmulDescInit(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t trans = CUBLAS_OP_T;
        GPU(cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
        cublasLtMatmulPreferenceOpaque_t pref{};
        GPU(cublasLtMatmulPreferenceInit(&pref));
        workspace = stride ? 0 : BlasBytes;
        GPU(cublasLtMatmulPreferenceSetAttribute(&pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace,
                                                 sizeof(workspace)));
        cublasLtMatmulHeuristicResult_t choices[32]{};
        int found = 0;
        auto status =
            cublasLtMatmulAlgoGetHeuristic(h, &op, &a, &b, &c, &c, &pref, stride ? 32 : 1, choices, &found);
        if (stride && status == CUBLAS_STATUS_NOT_SUPPORTED)
            return false;
        GPU(status);
        if (stride)
            layout(m);
        for (int i = 0; i < found; i++) {
            if (choices[i].state != CUBLAS_STATUS_SUCCESS)
                continue;
            algo = choices[i].algo;
            if (!stride)
                return true;
            uint32_t split = 0, reduction = 0;
            GPU(cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split,
                                                     sizeof(split), nullptr));
            GPU(cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &reduction,
                                                     sizeof(reduction), nullptr));
            if (split > 1 || reduction)
                continue;
            cublasLtMatmulHeuristicResult_t checked{};
            if (cublasLtMatmulAlgoCheck(h, &op, &a, &b, &c, &c, &algo, &checked) == CUBLAS_STATUS_SUCCESS &&
                checked.state == CUBLAS_STATUS_SUCCESS && checked.workspaceSize == 0)
                return true;
        }
        return false;
    }
    void launch(Device &d, B *x, B *w, B *y, cudaGraphExec_t *record);
};
struct DensePlans {
    cublasLtHandle_t handle = nullptr;
    Plan plans[192]{};
    int used = 0;
    // Layers share the unpack buffer. The captured GEMM depends only
    // on the activation bindings, dimensions and physical output stride.
    using Key = std::tuple<B *, B *, int, int, int, int>;
    std::map<Key, cudaGraphExec_t> prefill;
    ~DensePlans() {
        for (auto &[key, graph] : prefill)
            if (graph)
                cudaGraphExecDestroy(graph);
    }
};
void createPlans(Device &d) {
    d.plans = new DensePlans;
    GPU(cublasLtCreate(&d.plans->handle));
}
void freePlans(Device &d) {
    if (!d.plans)
        return;
    cublasLtDestroy(d.plans->handle);
    delete d.plans;
}
void Plan::launch(Device &d, B *x, B *w, B *y, cudaGraphExec_t *record) {
    if (record)
        GPU(cudaStreamBeginCapture(d.stream, cudaStreamCaptureModeThreadLocal));
    float alpha = 1, beta = 0;
    GPU(cublasLtMatmul(d.plans->handle, &op, &alpha, w, &a, x, &b, &beta, y, &c, y, &c, &algo,
                       workspace ? d.t.blasSpace : nullptr, workspace, d.stream));
    if (record) {
        cudaGraph_t graph = nullptr;
        GPU(cudaStreamEndCapture(d.stream, &graph));
        GPU(cudaGraphInstantiate(record, graph, 0));
        GPU(cudaGraphDestroy(graph));
    }
}
cudaGraphExec_t panelGemm(Device &d, B *x, B *y, int rows, int n, int k, int stride) {
    auto &store = *d.plans;
    int m = panelRows(rows, d.gg.prefill);
    DensePlans::Key key{x, y, m, n, k, stride};
    auto it = store.prefill.find(key);
    if (it != store.prefill.end())
        return it->second;
    // A mixed-format layer may introduce a shape not seen during warmup.
    // The caller can always use the shared-memory kernel instead.
    if (sealed())
        return nullptr;
    auto &graph = store.prefill[key];
    Plan p;
    if (p.init(store.handle, m, n, k, stride, d.nvTarget, d.gg.prefill))
        p.launch(d, x, static_cast<B *>(d.t.blasSpace), y, &graph);
    return graph;
}
void dense(Device &d, B *x, B *w, B *y, int rows, int n, int k, bool prefill) {
    if (d.fqDraft && d.fqDraftWeights.count(w))
        return fqDraftLinear(d, x, w, y, rows, n, k);
    if (d.fqTarget && (n == Vocab || n == Vocab / 2))
        return fqLinear(d, x, w, y, rows, n, k);
    if (!d.nvScales.empty() && d.nvScales.count(w)) {
        // The draft's feature and KV projections can also span a long prompt.
        bool prompt = d.nvTarget && rows >= LongPanelMin && (k == DraftLayers * H || n == DraftKV * 2);
        return nvLinear(d, x, w, y, rows, n, k, prompt);
    }
    if (!d.gg.parts.empty() && ggLinear(d, w, x, y, rows, n, k, {0, prefill}))
        return;
    auto &store = *d.plans;
    int m = bucket(rows);
    int i = 0;
    for (; i < store.used; i++) {
        auto &p = store.plans[i];
        if (p.m == m && p.n == n && p.k == k)
            break;
    }
    if (i == store.used) {
        require(!sealed() && i < 192, "Unplanned BF16 shape");
        require(store.plans[i].init(store.handle, m, n, k), "Missing BF16 GEMM plan");
        ++store.used;
    }
    auto &p = store.plans[i];
    // Some cuBLASLt algorithms allocate on every dispatch, even with a
    // caller-owned workspace. Freeze the launch for every static pointer set.
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (!sealed())
        GPU(cudaStreamIsCapturing(d.stream, &capture));
    const bool record = capture == cudaStreamCaptureStatusNone;
    if (record) {
        for (int j = 0; j < p.count; j++) {
            auto &op = p.ops[j];
            if (op.input == x && op.weights == w && op.output == y) {
                GPU(cudaGraphLaunch(op.graph, d.stream));
                return;
            }
        }
        require(!sealed() && p.count < 12, "Unplanned dense binding");
        auto &op = p.ops[p.count++];
        op.input = x;
        op.weights = w;
        op.output = y;
        p.launch(d, x, w, y, &op.graph);
        GPU(cudaGraphLaunch(op.graph, d.stream));
    } else {
        p.launch(d, x, w, y, nullptr);
    }
}
} // namespace fastmuse
