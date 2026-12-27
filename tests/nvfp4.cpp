#include "core.h"
#include <cuda_fp16.h>
#include <cstring>
using namespace fastmuse;

namespace {
// Independent scalar decode, including the seven subnormals. The fixture
// exercises both scales of every packed word group and both nibble signs.
float value(const uint8_t *src, size_t count, size_t i) {
    static constexpr float table[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    int v = (src[i / 2] >> (4 * (i % 2))) & 15;
    int s = src[count / 2 + i / 16];
    float scale = s < 8 ? std::ldexp(float(s), -9) : std::ldexp(float(8 + s % 8), s / 8 - 10);
    return (v & 8 ? -1.f : 1.f) * table[v & 7] * scale;
}
constexpr float factor = .000731f;
bool verify() {
    constexpr int n = 256;
#if FASTMUSE_SM == 75
    constexpr int rows = 321, stride = F, offset = F / 2;
#else
    constexpr int rows = 384, stride = H;
#endif
    constexpr int count = n * H, blocks = count / (16 * 32);
    std::vector<uint8_t> raw(blocks * sizeof(NvTile));
    for (int i = 0; i < count / 2; ++i)
        raw[i] = uint8_t(i * 91 + i / 7);
    for (int i = 0; i < count / 16; ++i)
        raw[count / 2 + i] = (i * 43 + 1) % 127;
    Allocation a;
    Device d{};
    d.nvTarget = true;
    auto allocate = [&] {
        a.take<uint8_t>(raw.size());
        a.take<NvTile>(blocks);
        a.take<Row>(1);
        a.take<B>(rows * H);
        a.take<B>(rows * stride);
        a.take<B>(rows * stride);
    };
    allocate();
    a.reserve();
    auto *src = a.take<uint8_t>(raw.size());
    auto *w = a.take<NvTile>(blocks);
    auto *row = a.take<Row>(1);
    auto *x = a.take<B>(rows * H);
    auto *y = a.take<B>(rows * stride);
    auto *other = a.take<B>(rows * stride);
    d.nvScales.emplace(w, factor);
    GPU(cudaMemcpy(src, raw.data(), raw.size(), cudaMemcpyHostToDevice));
    loadNvTiles(src, w, H / 32, n, d.stream);
    d.model.embed = reinterpret_cast<B *>(w);
    Row token{n - 1, 0, 0};
    GPU(cudaMemcpy(row, &token, sizeof(token), cudaMemcpyHostToDevice));
    nvEmbedding(d, d, row, x, 1);
    std::vector<B> input(rows * H), out(rows * stride);
    GPU(cudaMemcpy(input.data(), x, H * sizeof(B), cudaMemcpyDeviceToHost));
    for (int j = 0; j < H; ++j)
        if (float(input[j]) != float(B(value(raw.data(), count, (n - 1) * H + j) * factor))) {
            std::fprintf(stderr, "NVFP4 embedding mismatch at %d\n", j);
            return false;
        }
#if FASTMUSE_SM >= 80
    // One-hot rows isolate nibble positions, both scales and the tensor factor.
    // The last prompt is padded by panelRows, but only real rows are read.
    std::fill(input.begin(), input.end(), B(0.f));
    for (int i = 0; i < rows; ++i)
        input[i * H + i * 53 % H] = B(1.f);
    GPU(cudaMemcpy(x, input.data(), input.size() * sizeof(B), cudaMemcpyHostToDevice));
    d.t.blasSpace = other;
    createPlans(d);
    GPU(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking));
    bool ok = true;
    for (int m : {1, 7, 8, 9, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 191, 192, 321}) {
        nvLinear(d, x, w, y, m, n, H, true);
        GPU(cudaStreamSynchronize(d.stream));
        GPU(cudaMemcpy(out.data(), y, m * n * sizeof(B), cudaMemcpyDeviceToHost));
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j)
                if (float(out[i * n + j]) != float(B(value(raw.data(), count, j * H + i * 53 % H) * factor))) {
                    std::fprintf(stderr, "NVFP4 mismatch at m=%d row=%d col=%d\n", m, i, j);
                    ok = false;
                    break;
                }
        if (!ok)
            break;
    }
    // Single-token and speculative batches must agree even when large and
    // small products cancel. The one-hot test cannot detect reordering.
    if (ok) {
        constexpr int batch = 129;
        for (int i = 0; i < batch * H; ++i)
            input[i] = B(std::ldexp(float((i * 17 + i / 11) % 87 - 43), i % 13 - 10));
        GPU(cudaMemcpy(x, input.data(), batch * H * sizeof(B), cudaMemcpyHostToDevice));
        for (int i = 0; i < batch; i += 8)
            nvLinear(d, x + i * H, w, y + i * n, std::min(8, batch - i), n, H, false);
        GPU(cudaStreamSynchronize(d.stream));
        std::vector<B> ref(batch * n);
        GPU(cudaMemcpy(ref.data(), y, ref.size() * sizeof(B), cudaMemcpyDeviceToHost));
        nvLinear(d, x, w, y, batch, n, H, false);
        GPU(cudaStreamSynchronize(d.stream));
        GPU(cudaMemcpy(out.data(), y, ref.size() * sizeof(B), cudaMemcpyDeviceToHost));
        if (std::memcmp(ref.data(), out.data(), ref.size() * sizeof(B))) {
            std::fprintf(stderr, "NVFP4 verification changed the BF16 projection\n");
            ok = false;
        }
    }
    freePlans(d);
    GPU(cudaStreamDestroy(d.stream));
    return ok;
#else
    std::vector<B> copy(out.size());
    // Two nonzero activations per row, in different tiles. The scalar
    // reference sum is exact in FP32 and independent of warp reduction order.
    for (bool half : {false, true}) {
        std::fill(input.begin(), input.end(), B(0.f));
        for (int t = 0; t < rows; ++t) {
            int j = (t * 53) % H;
            auto put = [&](int col, float f) {
                if (half)
                    reinterpret_cast<__half *>(input.data())[t * H + col] = __float2half(f);
                else
                    input[t * H + col] = B(f);
            };
            put(j, .5f);
            put(H - 1 - j, -.25f);
        }
        GPU(cudaMemcpy(x, input.data(), input.size() * sizeof(B), cudaMemcpyHostToDevice));
        for (int m : {1,  8,  16, 17, 24,  25,  31,  32,  33,  40,  41,  48, 49,
                      63, 64, 65, 96, 129, 192, 193, 256, 257, 265, 289, 321}) {
            for (bool product : {false, true}) {
                size_t bytes = m * stride * sizeof(B);
                GPU(cudaMemset(y, 0, bytes));
                GPU(cudaMemset(other, 0, bytes));
                nvProject(d, x, w, y + offset, m, n, H, stride, other + offset, product, half);
                GPU(cudaMemcpy(out.data(), y, bytes, cudaMemcpyDeviceToHost));
                GPU(cudaMemcpy(copy.data(), other, bytes, cudaMemcpyDeviceToHost));
                if (std::memcmp(out.data(), copy.data(), bytes))
                    return false;
                for (int t = 0; t < m; ++t) {
                    auto dot = [&](int c) {
                        int j = (t * 53) % H;
                        return float(B((.5f * value(raw.data(), count, c * H + j) -
                                        .25f * value(raw.data(), count, c * H + H - 1 - j)) *
                                       factor));
                    };
                    int cols = product ? n / 2 : n;
                    if (float(out[t * stride + offset - 1]) != 0 || float(out[t * stride + offset + cols]) != 0)
                        return false;
                    for (int c = 0; c < cols; ++c) {
                        float expected = dot(c);
                        if (product)
                            expected = float(B(expected / (1 + std::exp(-expected)) * dot(n / 2 + c)));
                        float got =
                            half && product
                                ? __half2float(reinterpret_cast<__half *>(out.data())[t * stride + offset + c])
                                : float(out[t * stride + offset + c]);
                        if (!std::isfinite(got) ||
                            std::abs(got - expected) > (product ? std::abs(expected) * .008f + 1.e-7f : 0.f)) {
                            std::fprintf(stderr, "NVFP4 m=%d half=%d gate=%d t=%d c=%d got=%g expected=%g\n", m,
                                         half, product, t, c, got, expected);
                            return false;
                        }
                    }
                }
            }
        }
    }
    return true;
#endif
}

#if FASTMUSE_SM == 75
void bench() {
    Device d{};
    d.nvTarget = true;
    createPlans(d);
    Allocation a;
    constexpr int m = 4096;
    constexpr size_t tiles = size_t(F) * H / 512;
    a.take<NvTile>(tiles);
    a.take<B>(m * F);
    a.take<B>(m * F);
    a.reserve();
    auto *w = a.take<NvTile>(tiles);
    B *x = a.take<B>(m * F), *y = a.take<B>(m * F);
    d.nvScales.emplace(w, factor);
    GPU(cudaMemset(w, 0x34, tiles * sizeof(NvTile)));
    GPU(cudaMemset(x, 0x32, m * F * sizeof(B)));
    cudaEvent_t begin, end;
    GPU(cudaEventCreate(&begin));
    GPU(cudaEventCreate(&end));
    for (int r : {1, 8, m}) {
        auto measure = [&](const char *label, int n, int k, bool fused) {
            auto run = [&] { nvProject(d, x, w, y, r, n, k, fused ? F : n, nullptr, fused, r == m); };
            int reps = r == m ? 5 : 50;
            run();
            GPU(cudaEventRecord(begin));
            for (int i = 0; i < reps; ++i)
                run();
            GPU(cudaEventRecord(end));
            GPU(cudaEventSynchronize(end));
            float ms;
            GPU(cudaEventElapsedTime(&ms, begin, end));
            ms /= reps;
            double weights = double(n) * k;
            std::printf("%s M=%d N=%d K=%d ms=%.4f weights_GB_s=%.1f TFLOP_s=%.2f\n", label, r, n, k, ms,
                        weights * (9. / 16) / ms / 1e6, 2 * r * weights / ms / 1e9);
        };
        measure("QKV", Packed / 2, H, false);
        measure("O", H / 2, Q, false);
        measure("GateUp+SwiGLU", F, H, true);
        measure("Down", H / 2, F, false);
    }
    GPU(cudaEventDestroy(begin));
    GPU(cudaEventDestroy(end));
    freePlans(d);
}
#endif
} // namespace

int main(int argc, char **argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count)
        return 77;
    if (!verify())
        return 1;
    std::puts("NVFP4 scalar reference passed");
#if FASTMUSE_SM == 75
    if (argc == 2 && !std::strcmp(argv[1], "--bench"))
        bench();
#endif
    return 0;
}
