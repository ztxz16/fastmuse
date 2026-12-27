#include "core.h"
#include <random>

using namespace fastmuse;

// Exact dyadic inputs exercise signed FP8 subnormals, clipping endpoints,
// scale indexing and the last partial tile without depending on a checkpoint.
namespace {
template <class T> T *upload(Allocation &arena, const std::vector<T> &host) {
    auto *device = arena.take<T>(host.size());
    if (device)
        GPU(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return device;
}
enum class Path { Default, Panel, Decode, SplitPacked, SplitDecode };
bool checkProjection(int m, Path path = Path::Default) {
    const bool panel = path == Path::Panel;
    const bool decode = path == Path::Decode || path == Path::SplitDecode;
    const bool split = path == Path::SplitPacked || path == Path::SplitDecode;
    constexpr int k = 512, groups = k / 128;
    const int n = split ? 512 : m == 7 ? F : 384;
    std::mt19937 rng(m);
    std::vector<uint8_t> x(m * k), w(n * k);
    std::vector<float> sx(groups * m), sw(groups * (n / 128));
    std::vector<B> y(m * n);
    for (auto &v : x)
        v = (rng() % 2 ? 0x38 : 0x40) | (rng() & 128);
    for (auto &v : w)
        v = (rng() % 2 ? 0x01 : 0x0c) | (rng() & 128);
    for (int i = 0; i < n; ++i)
        w[i * k + i % k] = i % 2 ? 0xfe : 0x7e;
    for (auto &v : sx)
        v = float(1 << (rng() % 3));
    for (auto &v : sw)
        v = float(1 << (rng() % 2));
    Allocation arena;
    Device d, peer;
    Matrix mat;
    B *result, *input = nullptr;
    // Supply exactly the same values as the scaled FP8 fixture when the
    // backend consumes the original BF16 activations.
    std::vector<B> activations;
#ifdef FASTMUSE_SM75
    const bool bf16 = m < 8;
#else
    const bool bf16 = m < Fp8PackMin || panel || decode;
#endif
    if (bf16) {
        activations.resize(m * k);
        for (int i = 0; i < m * k; ++i) {
            float v = (x[i] & 127) == 0x38 ? 1.f : 2.f;
            activations[i] = B((x[i] & 128 ? -v : v) * sx[(i % k / 128) * m + i / k]);
        }
    }
    auto plan = [&] {
        if (bf16)
            input = upload(arena, activations);
        if (panel)
            d.t.blasSpace = arena.take<B>(n * k);
        d.t.quant = upload(arena, x);
        d.t.scales = upload(arena, sx);
        mat = {upload(arena, w), upload(arena, sw), n, k};
        if (split) {
            d.t.q = arena.take<B>(m * n / 2);
            peer.t.x = arena.take<B>(m * k);
            peer.t.quant = arena.take<uint8_t>(m * k);
            peer.t.scales = arena.take<float>(m * groups);
            peer.t.proj = arena.take<B>(m * n / 2);
        }
        result = arena.take<B>(m * n);
    };
    plan();
    arena.reserve();
    plan();
    if (panel)
        createPlans(d);
    if (panel || split)
        GPU(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking));
    if (split) {
        // Exercise the production fork/join, packed scale copy and scatter
        // on two streams even when the test runner has just one GPU.
        GPU(cudaGetDevice(&d.device));
        peer.device = d.device;
        d.peer = &peer;
        mat.other = mat.w + n * k / 2;
        mat.otherScales = mat.s + sw.size() / 2;
        GPU(cudaStreamCreateWithFlags(&peer.stream, cudaStreamNonBlocking));
        GPU(cudaEventCreateWithFlags(&d.splitStart, cudaEventDisableTiming));
        GPU(cudaEventCreateWithFlags(&d.splitDone, cudaEventDisableTiming));
        project(d, mat, input, result, m, !decode);
        GPU(cudaStreamSynchronize(d.stream));
        GPU(cudaMemsetAsync(result, 0, m * n * sizeof(B), d.stream));
        GPU(cudaStreamBeginCapture(d.stream, cudaStreamCaptureModeThreadLocal));
    }
    project(d, mat, input, result, m, !decode);
    if (split) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        GPU(cudaStreamEndCapture(d.stream, &graph));
        GPU(cudaGraphInstantiate(&exec, graph, 0));
        GPU(cudaGraphLaunch(exec, d.stream));
        GPU(cudaStreamSynchronize(d.stream));
        GPU(cudaGraphExecDestroy(exec));
        GPU(cudaGraphDestroy(graph));
        GPU(cudaEventDestroy(d.splitStart));
        GPU(cudaEventDestroy(d.splitDone));
        GPU(cudaStreamDestroy(peer.stream));
    }
    if (panel) {
        GPU(cudaStreamSynchronize(d.stream));
        freePlans(d);
    }
    if (panel || split)
        GPU(cudaStreamDestroy(d.stream));
    GPU(cudaMemcpy(y.data(), result, y.size() * sizeof(B), cudaMemcpyDeviceToHost));
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
            float ref = 0;
            for (int g = 0; g < groups; ++g) {
                float dot = 0;
                for (int p = g * 128; p < (g + 1) * 128; ++p) {
                    unsigned a = x[i * k + p], b = w[j * k + p];
                    float av = (a & 127) == 0x38 ? 1.f : 2.f;
                    float bv = (b & 127) == 1 ? 1.f / 512 : (b & 127) == 12 ? 12.f / 512 : 448.f;
                    dot += ((a ^ b) & 128 ? -av : av) * bv;
                }
                ref += dot * sx[g * m + i] * sw[j / 128 * groups + g];
            }
            if (float(y[i * n + j]) != float(B(ref))) {
                fprintf(stderr, "Projection mismatch m=%d at %d,%d: %g vs %g\n", m, i, j, float(y[i * n + j]),
                        float(B(ref)));
                return false;
            }
        }
    return true;
}
#if FASTMUSE_SM == 75
// The Turing vocabulary and draft paths must not narrow BF16 weights to half.
bool checkDense() {
    constexpr int rows = 35, n = 64, k = 768;
    std::vector<B> x(rows * k), w(n * k), y(rows * n);
    for (int i = 0; i < rows * k; ++i)
        x[i] = B(float(i % 7 - 3) / 65536.f);
    for (int i = 0; i < n * k; ++i)
        w[i] = B(float(i % 5 - 2) * 65536.f);
    Allocation arena;
    Device d;
    B *input, *weights, *output;
    auto plan = [&] {
        input = upload(arena, x);
        weights = upload(arena, w);
        output = arena.take<B>(rows * n);
    };
    plan();
    arena.reserve();
    plan();
    for (int m : {1, 3, 7, 13, 35}) {
        dense(d, input, weights, output, m, n, k);
        GPU(cudaMemcpy(y.data(), output, m * n * sizeof(B), cudaMemcpyDeviceToHost));
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) {
                float ref = 0;
                for (int p = 0; p < k; ++p)
                    ref += float(x[i * k + p]) * float(w[j * k + p]);
                if (float(y[i * n + j]) != float(B(ref))) {
                    fprintf(stderr, "Dense mismatch m=%d at %d,%d\n", m, i, j);
                    return false;
                }
            }
    }
    return true;
}
#endif
} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
#if FASTMUSE_SM == 80 || FASTMUSE_SM == 86
    if (!checkProjection(1) || !checkProjection(7) || !checkProjection(LongPanelMin, Path::Panel))
        return 1;
    for (int m : {17, 32, 33, 64, 65, 127, 128, 257, 512})
        if (!checkProjection(m, Path::Decode))
            return 1;
    if (!checkProjection(65, Path::SplitDecode))
        return 1;
#endif
#if FASTMUSE_SM >= 80
    if (!checkProjection(FASTMUSE_SM < 89 ? 17 : 9, Path::SplitPacked))
        return 1;
#endif
#if FASTMUSE_SM == 120
    // Exercise the BF16 tail and the transition to quantized decoding.
    for (int m : {5, 6, 7, 8, 9, 16})
#else
#if FASTMUSE_SM == 75
    if (!checkDense())
        return 1;
#endif
    for (int m : {8, 9, 16, 17, 31, 32, 33, 63, 64, 65, 129, 257})
#endif
        if (!checkProjection(m))
            return 1;
}
