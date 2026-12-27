#include <cuda_runtime.h>
#include "core.h"
#include <cuda_fp16.h>
#include <algorithm>
#include <vector>
using namespace fastmuse;

static void checkMatrix(int k) {
    constexpr int n = 32, maxRows = 129;
    const int groups = k / 256;
    size_t count = size_t(n) * k;
    std::vector<uint8_t> raw(count / 2 + count / 64);
    auto *s = reinterpret_cast<__half *>(raw.data() + count / 2);
    auto *z = s + n * groups;
    auto code = [](int i) { return ((i ^ (i >> 5)) * 7 + i / 177 + i / 13) & 15; };
    for (int i = 0; i < n * k; i += 2)
        raw[i / 2] = code(i) | (code(i + 1) << 4);
    for (int j = 0; j < n * groups; ++j) {
        s[j] = __half(float(j % 11 + 1) / 512.f);
        z[j] = __half(float(j % 17) / 8.f - 8.25f);
    }
    std::vector<B> in(maxRows * k), out(maxRows * n);
    for (int r = 0; r < maxRows; r++)
        for (int j = 0; j < k; ++j)
            in[r * k + j] = B(r == 1 ? 0.f : ((r * 17 + j * 3 + j / 17) % 213 - 91) * ((r % 7) + 1) / 32.f);
    Device d{};
    B *x, *y;
    void *buf;
    FqTile *w;
    GPU(cudaMalloc(&buf, raw.size()));
    GPU(cudaMalloc(&w, raw.size()));
    GPU(cudaMalloc(&d.t.blasSpace, BlasBytes));
    GPU(cudaMalloc(&x, in.size() * sizeof(B)));
    GPU(cudaMalloc(&y, std::max(count, out.size()) * sizeof(B)));
    GPU(cudaMemcpy(buf, raw.data(), raw.size(), cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(x, in.data(), in.size() * sizeof(B), cudaMemcpyHostToDevice));
    loadFqTiles(buf, w, groups, n, false, nullptr);
    std::vector<B> ref(out.size());
    for (int r = 0; r < maxRows; ++r) {
        float peak = 0;
        for (int j = 0; j < k; ++j)
            peak = std::max(peak, std::abs(float(in[r * k + j])));
        float scale = float(__half(std::max(peak / 127.f, 0x1p-24f)));
        std::vector<int> a(k);
        for (int j = 0; j < k; ++j)
            a[j] = std::clamp(int(std::nearbyint(float(in[r * k + j]) / scale)), -127, 127);
        for (int i = 0; i < n; ++i) {
            double v = 0;
            for (int j = 0; j < k; ++j) {
                int idx = i * k + j;
                v += double(code(idx) + float(z[idx / 256])) * float(s[idx / 256]) * a[j] * scale;
            }
            ref[r * n + i] = B(float(v));
        }
    }
    for (int m : {1, 7, 8, 9, 15, 16, 17, 32, 64, 65, maxRows}) {
        fqLinear(d, x, w, y, m, n, k);
        GPU(cudaMemcpy(out.data(), y, m * n * sizeof(B), cudaMemcpyDeviceToHost));
        for (int j = 0; j < m * n; ++j) {
            float v = float(ref[j]);
            if (!(std::abs(float(out[j]) - v) <= .008f * std::abs(v) + .00015f)) {
                fprintf(stderr, "FQ4 mismatch k=%d m=%d index=%d got=%g ref=%g\n", k, m, j, float(out[j]), v);
                std::exit(1);
            }
        }
    }
    // Moving an anchor into a verification row must preserve its rounding.
    for (int r = 1; r < 16; ++r)
        GPU(cudaMemcpy(x + r * k, x, k * sizeof(B), cudaMemcpyDeviceToDevice));
    fqLinear(d, x, w, y, 1, n, k);
    GPU(cudaMemcpy(ref.data(), y, n * sizeof(B), cudaMemcpyDeviceToHost));
    fqLinear(d, x, w, y, 16, n, k);
    GPU(cudaMemcpy(out.data(), y, 16 * n * sizeof(B), cudaMemcpyDeviceToHost));
    for (int j = 0; j < 16 * n; ++j) {
        if (float(out[j]) != float(ref[j % n])) {
            std::fprintf(stderr, "INT4 verification mismatch k=%d index=%d\n", k, j);
            std::exit(1);
        }
    }
    GPU(cudaMemcpy(x, in.data(), in.size() * sizeof(B), cudaMemcpyHostToDevice));
    if (k == H) {
        Row a[] = {{17, 0, 0}, {31, 0, 1}, {0, 0, 2}};
        Row *rows;
        GPU(cudaMalloc(&rows, sizeof(a)));
        GPU(cudaMemcpy(rows, a, sizeof(a), cudaMemcpyHostToDevice));
        d.model.embed = reinterpret_cast<B *>(w);
        fqEmbed(d, d, rows, y, 3);
        std::vector<B> got(3 * H);
        GPU(cudaMemcpy(got.data(), y, got.size() * sizeof(B), cudaMemcpyDeviceToHost));
        for (int i = 0; i < 3 * H; i++) {
            int pos = a[i / H].id * H + i % H;
            B expected = B((code(pos) + float(z[pos / 256])) * float(s[pos / 256]));
            if (float(got[i]) != float(expected))
                std::exit(1);
        }
        GPU(cudaFree(rows));
    }
#if FASTMUSE_SM >= 80
    // W4A16 must use the original activations, not their INT8 approximation.
    loadFqTiles(buf, w, groups, n, true, nullptr);
    for (int m : {3, 16, 33}) {
        fqDraftLinear(d, x, w, y, m, n, k);
        GPU(cudaMemcpy(out.data(), y, m * n * sizeof(B), cudaMemcpyDeviceToHost));
        for (int r = 0; r < m; ++r) {
            for (int i = 0; i < n; ++i) {
                double v = 0;
                for (int j = 0; j < k; ++j) {
                    int idx = i * k + j;
                    v += double(code(idx) + float(z[idx / 256])) * float(s[idx / 256]) * float(in[r * k + j]);
                }
                if (!(std::abs(float(out[r * n + i]) - v) <= .004 * std::abs(v) + .0002)) {
                    std::fprintf(stderr, "W4A16 mismatch k=%d m=%d row=%d column=%d\n", k, m, r, i);
                    std::exit(1);
                }
            }
        }
    }
#endif
    GPU(cudaFree(y));
    GPU(cudaFree(x));
    GPU(cudaFree(w));
    GPU(cudaFree(buf));
    GPU(cudaFree(d.t.blasSpace));
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    for (int k : {H, F, Q})
        checkMatrix(k);
    return 0;
}
