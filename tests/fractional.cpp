#include <cuda_runtime.h>
#include "core.h"
#include <cuda_fp16.h>
#include <algorithm>
#include <cstring>
#include <vector>
using namespace fastmuse;

// Two streams on one device exercise both TP2 column transports without
// depending on the test machine's topology. Include a ragged prefill tile.
static void checkColumns(void *workspace, FqTile *w, B *x, B *y, int rows, int n, int k) {
    Device d{}, peer{};
    d.t.blasSpace = workspace;
    GPU(cudaGetDevice(&d.device));
    peer.device = d.device;
    d.peer = &peer;
    d.fqTarget = peer.fqTarget = true;
    Matrix split{reinterpret_cast<uint8_t *>(w), nullptr, n, k,
                 reinterpret_cast<uint8_t *>(w + (n / 32) * (k / 256))};
    GPU(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking));
    GPU(cudaStreamCreateWithFlags(&peer.stream, cudaStreamNonBlocking));
    GPU(cudaEventCreateWithFlags(&d.splitStart, cudaEventDisableTiming));
    GPU(cudaEventCreateWithFlags(&d.splitDone, cudaEventDisableTiming));
    GPU(cudaMalloc(&peer.t.blasSpace, BlasBytes));
    GPU(cudaMalloc(&peer.t.x, rows * k * sizeof(B)));
    GPU(cudaMalloc(&peer.t.proj, rows * n / 2 * sizeof(B)));
    B *stage = nullptr;
    GPU(cudaMallocHost(&stage, rows * k * sizeof(B)));
    std::vector<B> ref(rows * n), got(rows * n);
    for (int m : {1, 5, rows}) {
        fqLinear(d, x, w, y, m, n, k);
        GPU(cudaStreamSynchronize(d.stream));
        GPU(cudaMemcpy(ref.data(), y, m * n * sizeof(B), cudaMemcpyDeviceToHost));
        for (bool host : {true, false}) {
            d.stage = host ? stage : nullptr;
            GPU(cudaMemsetAsync(y, 0, m * n * sizeof(B), d.stream));
            project(d, split, x, y, m);
            GPU(cudaStreamSynchronize(d.stream));
            GPU(cudaMemcpy(got.data(), y, m * n * sizeof(B), cudaMemcpyDeviceToHost));
            if (std::memcmp(ref.data(), got.data(), m * n * sizeof(B))) {
                std::fprintf(stderr, "INT4 column TP mismatch k=%d rows=%d staged=%d\n", k, m, host);
                std::exit(1);
            }
        }
    }
    GPU(cudaFreeHost(stage));
    GPU(cudaFree(peer.t.proj));
    GPU(cudaFree(peer.t.x));
    GPU(cudaFree(peer.t.blasSpace));
    GPU(cudaEventDestroy(d.splitStart));
    GPU(cudaEventDestroy(d.splitDone));
    GPU(cudaStreamDestroy(peer.stream));
    GPU(cudaStreamDestroy(d.stream));
}

static void checkMatrix(int k, int n) {
    constexpr int maxRows = 129;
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
    std::vector<B> ref(out.size()), panel(out.size());
    for (int r = 0; r < maxRows; ++r) {
        float peak = 0;
        for (int j = 0; j < k; ++j)
            peak = std::max(peak, std::abs(float(in[r * k + j])));
        float scale = float(__half(std::max(peak / 127.f, 0x1p-24f)));
        std::vector<int> a(k);
        for (int j = 0; j < k; ++j)
            a[j] = std::clamp(int(std::nearbyint(float(in[r * k + j]) / scale)), -127, 127);
        for (int i = 0; i < n; ++i) {
            // Use an integer K256 reference independent of MMA and of the
            // physical order of the packed GPU tile, including on Volta.
            double v = 0;
            float corrected = 0;
            for (int g = 0; g < groups; ++g) {
                int dot = 0, sum = 0, id = i * groups + g;
                for (int j = 0; j < 256; ++j) {
                    int x = a[g * 256 + j];
                    dot += code(id * 256 + j) * x;
                    sum += x;
                }
                float offset = float(z[id]), factor = float(s[id]);
                v += (double(dot) + double(offset) * sum) * factor * scale;
                corrected = std::fma(std::fma(offset, float(sum), float(dot)), factor, corrected);
            }
            panel[r * n + i] = B(corrected * scale);
            ref[r * n + i] = B(float(v));
        }
    }
    for (int m : {1, 7, 8, 9, 15, 16, 17, 32, 64, 65, maxRows}) {
        fqLinear(d, x, w, y, m, n, k);
        GPU(cudaMemcpy(out.data(), y, m * n * sizeof(B), cudaMemcpyDeviceToHost));
        for (int j = 0; j < m * n; ++j) {
            if (m > 64 && float(out[j]) != float(panel[j])) {
                std::fprintf(stderr, "INT4 panel mismatch k=%d m=%d index=%d got=%g ref=%g\n", k, m, j,
                             float(out[j]), float(panel[j]));
                std::exit(1);
            }
            float v = float(ref[j]);
            if (!(std::abs(float(out[j]) - v) <= .008f * std::abs(v) + .00015f)) {
                fprintf(stderr, "FQ4 mismatch k=%d m=%d index=%d got=%g ref=%g\n", k, m, j, float(out[j]), v);
                std::exit(1);
            }
        }
    }
#if FASTMUSE_SM == 75 || FASTMUSE_SM >= 120
    // Rotate the Up weights by n/2 so exchanging Gate and Up fails the test.
    auto repeatTiles = [&](FqTile *dst, int columns, int split) {
        int half = (n / 32) * groups;
        for (int i = 0; i < columns; i += n, dst += 2 * half) {
            int shift = i < split ? 0 : half;
            GPU(cudaMemcpy(dst, w + shift, raw.size() / 2, cudaMemcpyDeviceToDevice));
            GPU(cudaMemcpy(dst + half, w + half - shift, raw.size() / 2, cudaMemcpyDeviceToDevice));
        }
    };
    auto expected = [&](int i, int j) {
        auto *row = panel.data() + i % maxRows * n;
        float g = float(row[j % n]);
        if (k != H)
            return g;
        float up = float(row[(j + n / 2) % n]);
        return float(B((g / (1.f + std::exp(-g))) * up));
    };
#endif
#if FASTMUSE_SM == 75
    if (n == 64) {
        // Exercise both destinations on one GPU, including the untouched
        // half of each row. The Down case crosses the workspace boundary.
        const int width = (k == H ? F : H) / 2;
        const int columns = k == H ? 2 * width : width;
        const int limit = fqTileRows(k);
        const int m = k == F ? limit + 1 : 65;
        B *input, *local, *peer;
        FqTile *weights;
        const size_t bytes = size_t(m) * 2 * width * sizeof(B);
        GPU(cudaMalloc(&input, size_t(m) * k * sizeof(B)));
        GPU(cudaMalloc(&local, bytes));
        GPU(cudaMalloc(&peer, bytes));
        GPU(cudaMalloc(&weights, columns / n * raw.size()));
        for (int i = 0; i < m; i += maxRows)
            GPU(cudaMemcpy(input + i * k, x, std::min(m - i, maxRows) * k * sizeof(B),
                           cudaMemcpyDeviceToDevice));
        repeatTiles(weights, columns, width);
        GPU(cudaMemset(local, 0, bytes));
        GPU(cudaMemset(peer, 0, bytes));
        Matrix matrix{reinterpret_cast<uint8_t *>(weights), nullptr, columns, k};
        int done = fqPaired(d, matrix, input, local + width, peer + width, m);
        if (done != (k == F ? limit : m)) {
            std::fprintf(stderr, "INT4 TP unexpected row count k=%d m=%d done=%d\n", k, m, done);
            std::exit(1);
        }
        std::vector<B> got(m * 2 * width);
        for (auto *dst : {local, peer}) {
            GPU(cudaMemcpy(got.data(), dst, bytes, cudaMemcpyDeviceToHost));
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < 2 * width; ++j) {
                    float v = i < done && j >= width ? expected(i, j - width) : 0.f;
                    if (float(got[i * 2 * width + j]) != v) {
                        std::fprintf(stderr, "INT4 TP mismatch k=%d row=%d column=%d\n", k, i, j);
                        std::exit(1);
                    }
                }
            }
        }
        GPU(cudaFree(weights));
        GPU(cudaFree(peer));
        GPU(cudaFree(local));
        GPU(cudaFree(input));
    }
#endif
#if FASTMUSE_SM >= 120
    if (k == H && n == 64) {
        // Exercise the biased K256 accumulators in the fused GateUp kernel.
        FqTile *gate;
        B *mid;
        constexpr int m = 65;
        size_t bytes = raw.size();
        GPU(cudaMalloc(&gate, bytes * (2 * F / n)));
        GPU(cudaMalloc(&mid, m * F * sizeof(B)));
        repeatTiles(gate, 2 * F, F);
        fqLinear(d, x, gate, mid, m, 2 * F, H, F);
        std::vector<B> result(m * F);
        GPU(cudaMemcpy(result.data(), mid, result.size() * sizeof(B), cudaMemcpyDeviceToHost));
        for (int i = 0; i < m * F; ++i) {
            float v = expected(i / F, i % F);
            if (float(result[i]) != v) {
                std::fprintf(stderr, "INT4 GateUp mismatch at %d, got=%g ref=%g\n", i, float(result[i]), v);
                std::exit(1);
            }
        }
        GPU(cudaFree(mid));
        GPU(cudaFree(gate));
    }
#endif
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
    if (n == 64)
        checkColumns(d.t.blasSpace, w, x, y, maxRows, n, k);
#if FASTMUSE_SM >= 80
    // W4A16 must use the original activations, not their INT8 approximation.
    loadFqTiles(buf, w, groups, n, true, nullptr);
    for (int m : {3, 16, 33, 65, 97}) {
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
        checkMatrix(k, 64);
    checkMatrix(H, 32);
#if FASTMUSE_SM >= 75
    // Four column tiles and an incomplete final row tile.
    checkMatrix(Q, 512);
#endif
    return 0;
}
