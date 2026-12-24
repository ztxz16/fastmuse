#include "core.h"
#include <cublasLt.h>
namespace fastmuse {
struct Plan {
    int m = 0, n = 0, k = 0;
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
    void init(cublasLtHandle_t h, int rows, int cols, int inner) {
        m = rows;
        n = cols;
        k = inner;
        GPU(cublasLtMatrixLayoutInit(&a, CUDA_R_16BF, k, n, k));
        GPU(cublasLtMatrixLayoutInit(&b, CUDA_R_16BF, k, m, k));
        GPU(cublasLtMatrixLayoutInit(&c, CUDA_R_16BF, n, m, n));
        GPU(cublasLtMatmulDescInit(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t trans = CUBLAS_OP_T;
        GPU(cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
        cublasLtMatmulPreferenceOpaque_t pref{};
        GPU(cublasLtMatmulPreferenceInit(&pref));
        uint64_t bytes = BlasBytes;
        GPU(cublasLtMatmulPreferenceSetAttribute(&pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes,
                                                 sizeof(bytes)));
        cublasLtMatmulHeuristicResult_t result{};
        int count = 0;
        GPU(cublasLtMatmulAlgoGetHeuristic(h, &op, &a, &b, &c, &c, &pref, 1, &result, &count));
        require(count == 1 && result.state == CUBLAS_STATUS_SUCCESS, "Missing BF16 GEMM plan");
        algo = result.algo;
    }
};
struct DensePlans {
    cublasLtHandle_t handle = nullptr;
    Plan plans[192]{};
    int used = 0;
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
void dense(Device &d, B *x, B *w, B *y, int rows, int n, int k) {
    if (!d.gg.parts.empty() && ggLinear(d, w, x, y, rows, n, k, d.stream))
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
        store.plans[i].init(store.handle, m, n, k);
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
        GPU(cudaStreamBeginCapture(d.stream, cudaStreamCaptureModeThreadLocal));
    }
    float alpha = 1, beta = 0;
    GPU(cublasLtMatmul(store.handle, &p.op, &alpha, w, &p.a, x, &p.b, &beta, y, &p.c, y, &p.c, &p.algo,
                       d.t.blasSpace, BlasBytes, d.stream));
    if (record) {
        auto &op = p.ops[p.count++];
        cudaGraph_t graph = nullptr;
        GPU(cudaStreamEndCapture(d.stream, &graph));
        op.input = x;
        op.weights = w;
        op.output = y;
        GPU(cudaGraphInstantiate(&op.graph, graph, 0));
        GPU(cudaGraphDestroy(graph));
        GPU(cudaGraphLaunch(op.graph, d.stream));
    }
}
} // namespace fastmuse
