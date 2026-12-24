#include "core.h"
#include <array>
#include <cstring>
using namespace fastmuse;
using namespace fastmuse::gguf;

namespace {
// FNV-1a over 256 BF16 words from FastLLM's CPU dequantize_row_*
// (third_party/gguf/ggml-dequantize.cpp, 78e1317), rounded to nearest even.
// Both zero signs are canonicalized before hashing.
struct Fixture {
    Type type;
    uint32_t hash;
    // SM75 WMMA uses FP16 inputs. These reference hashes include the
    // additional FP32 -> FP16 -> BF16 rounding on prefill only.
    uint32_t fp16Hash = hash;
};
constexpr Fixture cases[] = {{F32, 0x5c3812c5u},
                             {F16, 0x5c3812c5u},
                             {BF16, 0x5c3812c5u},
                             {Q4_0, 0x91d37fc5u},
                             {Q4_1, 0xf0f870bdu},
                             {Q5_0, 0x5f8ff8a5u},
                             {Q5_1, 0xd198ec97u},
                             {Q8_0, 0x28e0c499u},
                             {Q2_K, 0x188179f1u},
                             {Q3_K, 0xdf7afe35u},
                             {Q4_K, 0x00d8b9dbu, 0x77da07d1u},
                             {Q5_K, 0x6d25a397u},
                             {Q6_K, 0x3d667838u, 0x1c137062u},
                             {IQ2_XXS, 0x7b521dc5u},
                             {IQ2_XS, 0x17876089u},
                             {IQ2_S, 0xa28debaau},
                             {IQ3_XXS, 0x033711ceu},
                             {IQ3_S, 0x65b86d3au},
                             {IQ1_S, 0x04d77f9bu},
                             {IQ1_M, 0x40883dd8u},
                             {IQ4_NL, 0x53f641b5u},
                             {IQ4_XS, 0x020256d5u, 0x4ac3a5e3u}};
constexpr int K = 256, N = std::size(cases);
void fill(uint8_t *data, Type type) {
    auto [block, bytes] = format(type);
    for (int b = 0; b < K / block; b++) {
        uint8_t *p = data + b * bytes;
        for (int i = 0; i < bytes; ++i)
            p[i] = uint8_t(i * 73 + 17 + b * 41 + i * i * 13);
        auto scale = [&](int i, int h = 0x28) {
            p[i] = 0;
            p[i + 1] = h;
        };
        if (block == 1) {
            float f = (b % 17 - 8) / 8.f;
            B bf(f);
            __half h(f);
            if (type == F32)
                memcpy(p, &f, 4);
            else if (type == F16)
                memcpy(p, &h, 2);
            else
                memcpy(p, &bf, 2);
        } else if (type == IQ1_M) {
            for (int j = 0; j < 4; j++)
                p[49 + 2 * j] = (p[49 + 2 * j] & 15) | (((0x2800 >> (4 * j)) & 15) << 4);
        } else if (type == Q2_K) {
            scale(80);
            scale(82, 0x20);
        } else if (type == Q3_K || type == Q6_K) {
            scale(bytes - 2);
        } else {
            scale(0);
            if (type == Q4_K || type == Q5_K || type == Q4_1 || type == Q5_1)
                scale(2, 0x20);
        }
    }
}
uint32_t checksum(const uint16_t *src, int stride) {
    uint32_t hash = 2166136261;
    for (int r = 0; r < K; r++) {
        uint16_t v = src[r * stride];
        hash = (hash ^ (v == 0x8000 ? 0 : v)) * 16777619;
    }
    return hash;
}

// The second token starts at a format-dependent row offset. Repeat the
// independent fixture across the entire embedding, including the last block.
bool checkEmbedding() {
    Device d{};
    static_assert(H % K == 0);
    Allocation a;
    a.take<B>(4 * H);
    a.take<B>(H);
    a.take<Row>(1);
    a.reserve();
    d.model.embed = a.take<B>(4 * H);
    auto *y = a.take<B>(H);
    auto *row = a.take<Row>(1);
    Row token{1, 0, 0};
    GPU(cudaMemcpy(row, &token, sizeof(token), cudaMemcpyHostToDevice));
    std::vector<uint16_t> out(H);
    for (auto &test : cases) {
        size_t pitch = rowBytes(test.type, H);
        std::vector<uint8_t> src(pitch * 2);
        for (size_t j = pitch; j < src.size(); j += rowBytes(test.type, K))
            fill(src.data() + j, test.type);
        GPU(cudaMemcpy(d.model.embed, src.data(), src.size(), cudaMemcpyHostToDevice));
        d.gg.embedding = test.type;
        ggEmbed(d, row, y, 1, 0);
        GPU(cudaMemcpy(out.data(), y, H * sizeof(B), cudaMemcpyDeviceToHost));
        for (int j = 0; j < H; j += K)
            if (checksum(out.data() + j, 1) != test.hash) {
                fprintf(stderr, "GGUF embedding type %d failed at %d\n", test.type, j);
                return false;
            }
    }
    return true;
}
#ifndef FASTMUSE_SM75
// Replay a ragged mixed projection into the second half of a TP destination.
// Compare with the original WMMA kernel, including the untouched first half.
bool checkPrefill() {
    constexpr int cols = 128, stride = 4 * cols, rows = 257, padded = ggRows(rows);
    static_assert(padded <= bucket(rows));
    Device d{};
    d.gg.prefill = true;
    GPU(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking));
    createPlans(d);
    Allocation a;
    const size_t first = cols * rowBytes(Q4_K, K), second = cols * rowBytes(Q8_0, K);
    std::vector<uint8_t> weights(first + second);
    for (int i = 0; i < cols; ++i) {
        fill(weights.data() + i * rowBytes(Q4_K, K), Q4_K);
        fill(weights.data() + first + i * rowBytes(Q8_0, K), Q8_0);
    }
    std::vector<B> input(padded * K, B(0.f));
    for (int i = 0; i < padded; ++i)
        input[i * K + i % K] = B(1.f);
    B *x, *y;
    uint8_t *w;
    auto bind = [&] {
        w = a.take<uint8_t>(weights.size());
        x = a.take<B>(input.size());
        y = a.take<B>(padded * stride);
        d.t.blasSpace = a.take<B>(cols * K);
    };
    bind();
    a.reserve();
    bind();
    d.gg.parts.emplace(w, GGPart{Q4_K, cols, K});
    d.gg.parts.emplace(w + first, GGPart{Q8_0, cols, K});
    GPU(cudaMemcpyAsync(w, weights.data(), weights.size(), cudaMemcpyHostToDevice, d.stream));
    GPU(cudaMemcpyAsync(x, input.data(), input.size() * sizeof(B), cudaMemcpyHostToDevice, d.stream));
    auto run = [&](int m, bool prefill) {
        GPU(cudaMemsetAsync(y, 0, padded * stride * sizeof(B), d.stream));
        return ggLinear(d, w, x, y + 2 * cols, m, 2 * cols, K, {stride, prefill});
    };
    std::vector<uint16_t> ref(rows * stride), actual(ref.size()), fallback(GGPrefillMin * stride);
    auto read = [&](auto &dst) {
        GPU(cudaStreamSynchronize(d.stream));
        GPU(cudaMemcpy(dst.data(), y, dst.size() * sizeof(B), cudaMemcpyDeviceToHost));
    };
    bool ok = run(padded, true) && run(rows, false);
    read(ref);
    seal();
    ok &= ggGemm(d, x, y + 2 * cols, rows, cols, K, stride) != nullptr;
    ok &= ggGemm(d, x, y + 3 * cols, rows, cols, K, stride) != nullptr;
    ok &= run(rows, true);
    read(actual);
    // No graph was prepared for this shape. A later mixed-format layer
    // must still work without allocating a new plan after warmup.
    ok &= ggGemm(d, x, y + 2 * cols, GGPrefillMin, cols, K, stride) == nullptr;
    ok &= run(GGPrefillMin, true);
    read(fallback);
    unseal();
    freePlans(d);
    GPU(cudaStreamDestroy(d.stream));
    if (!ok || ref != actual || !std::equal(fallback.begin(), fallback.end(), ref.begin())) {
        fprintf(stderr, "GGUF BF16 prefill replay failed\n");
        return false;
    }
    return true;
}
#endif
} // namespace

int main(int argc, char **argv) {
    const bool projectionOnly = argc == 2 && std::strcmp(argv[1], "--projection-only") == 0;
    if (argc > 1 && !projectionOnly) return 2;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count)
        return 77;
    Device d{};
#ifndef FASTMUSE_SM75
    if (!projectionOnly && !checkPrefill())
        return 1;
#endif
    if (!checkEmbedding())
        return 1;
    Allocation a;
    a.take<uint8_t>(N * 1024);
    a.take<B>(K * K);
    a.take<B>(K * N);
    a.reserve();
    auto *base = a.take<uint8_t>(N * 1024);
    auto *x = a.take<B>(K * K);
    auto *y = a.take<B>(K * N);
    std::vector<B> id(K * K, B(0.f));
    for (int i = 0; i < K; ++i)
        id[i * K + i] = B(1.f);
    GPU(cudaMemcpy(x, id.data(), K * K * sizeof(B), cudaMemcpyHostToDevice));
    for (int i = 0; i < N; ++i) {
        uint8_t src[1024]{};
        auto *w = base + i * 1024;
        fill(src, cases[i].type);
        GPU(cudaMemcpy(w, src, sizeof(src), cudaMemcpyHostToDevice));
        d.gg.parts.emplace(w, GGPart{cases[i].type, 1, K});
    }
    // Multiply an identity by a mixed-format projection, exercising both the
    // Tensor Core path and short decode tails. No CPU library at test time.
    bool ok = true;
    for (int rows : {K, 32, 7, 1}) {
        for (int r = 0; r < K; r += rows)
            if (!ggLinear(d, base, x + r * K, y + r * N, std::min(rows, K - r), N, K))
                return 2;
        std::vector<uint16_t> out(K * N);
        GPU(cudaMemcpy(out.data(), y, out.size() * 2, cudaMemcpyDeviceToHost));
        for (int i = 0; i < N; i++) {
            uint32_t hash = checksum(out.data() + i, N);
            bool packed = cases[i].type == Q4_K || cases[i].type == Q8_0;
            bool halfTile = FASTMUSE_SM == 75 && (rows == K || (rows == 32 && !packed));
            uint32_t expected = halfTile ? cases[i].fp16Hash : cases[i].hash;
            if (hash != expected) {
                fprintf(stderr, "GGUF type %d rows %d got %x, expected %x\n", cases[i].type, rows, hash,
                        expected);
                ok = false;
            }
        }
    }
    return ok ? 0 : 1;
}
