#include "core.h"
#include "tree.h"
#include <array>
#include <algorithm>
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
                             {Q2_0, 0x9b1b6f45u}, // 64 values per block, decoded as (code - 1) * d.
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

// Compare with the original no-workspace dot path, including a final odd
// 256-column block, two-byte aligned rows and strided partial outputs.
template <int k = 3 * K, size_t Count> bool checkShort(const Type (&types)[Count], bool a8) {
    constexpr int cols = 19, stride = cols * Count + 8, rows = FASTMUSE_SM == 75 ? 17 : 9;
    Device d{};
    Allocation arena;
    std::vector<uint8_t> src;
    for (Type type : types) {
        size_t pos = src.size();
        size_t block = rowBytes(type, K);
        src.resize(pos + cols * rowBytes(type, k));
        std::array<uint8_t, K * sizeof(float)> sample{};
        fill(sample.data(), type);
        for (int j = 0; pos < src.size(); pos += block, ++j) {
            memcpy(src.data() + pos, sample.data(), std::min(block, src.size() - pos));
            if (type == IQ3_S || type == IQ3_XXS || type == IQ2_S) {
                // Walk every codebook entry and exercise both bytes of each high-bit pair.
                const int count = type == IQ2_S ? 4 : 8;
                const int extra = type == IQ2_S ? 2 : (type == IQ3_S ? 1 : 0);
                for (int g = 0; g < 8; ++g) {
                    unsigned high = 0;
                    for (int i = 0; i < count; ++i) {
                        int code = (((j * 8 + g) * count + i) * 137) & ((256 << extra) - 1);
                        src[pos + 2 + g * count + i] = uint8_t(code);
                        high |= (code >> 8) << (extra * i);
                    }
                    if (extra)
                        src[pos + 66 + g] = uint8_t(high);
                }
            } else {
                src[pos + 4] ^= uint8_t(j * 37);
            }
        }
    }
    std::vector<B> input(rows * k), reference(rows * k);
    for (int i = 0; i < rows * k; ++i) {
        if (a8) {
            // Use exactly representable scales and include empty blocks.
            // Non-integer values make a silent BF16 fallback fail the test.
            float d = (i / 32 % 7 == 0) ? 0.f : (i / 32 % 2 ? 1.f : .5f);
            float v = i % 32 ? float(i * 37 % 127 - 63) + .25f : -127.f;
            input[i] = B(d * v);
            reference[i] = B(d * floorf(v + .5f));
        } else {
            reference[i] = input[i] = B(float((i * 71 + i / 17) % 313 - 156) / 257.f);
        }
    }
    uint8_t *w;
    B *x, *y, *tmp;
    auto bind = [&] {
        w = arena.take<uint8_t>(src.size());
        x = arena.take<B>(input.size() + 4);
        y = arena.take<B>(rows * stride);
        tmp = arena.take<B>(input.size());
    };
    bind();
    arena.reserve();
    bind();
    size_t offset = 0;
    for (Type type : types) {
        d.gg.parts.emplace(w + offset, GGPart{type, cols, k});
        offset += cols * rowBytes(type, k);
    }
    GPU(cudaMemcpy(w, src.data(), src.size(), cudaMemcpyHostToDevice));
    std::vector<uint16_t> ref(rows * stride), actual(ref.size());
    for (int m = 1; m <= rows; ++m) {
        auto run = [&](B *scratch, auto &out) {
            d.t.blasSpace = scratch;
            d.gg.a8 = a8 && scratch != nullptr;
            // The last row count must bypass the A8 short path.
            const auto &values = (scratch || m == rows) ? input : reference;
            // Compare aligned IQ GEMV against its 8-byte aligned BF16 fallback.
            auto *in = x + (!a8 && scratch && m == 1 ? 4 : 0);
            GPU(cudaMemcpy(in, values.data(), values.size() * sizeof(B), cudaMemcpyHostToDevice));
            GPU(cudaMemset(y, 0, out.size() * sizeof(B)));
            // Keep the reference on the original dot path; the larger native
            // fallback may round the weights to half before multiplication.
            int step = !scratch && a8 && m < rows ? 8 : m;
            for (int i = 0; i < m; i += step)
                if (!ggLinear(d, w, in + i * k, y + 3 + i * stride, std::min(m - i, step),
                              cols * std::size(types), k, {stride}))
                    return false;
            GPU(cudaMemcpy(out.data(), y, out.size() * sizeof(B), cudaMemcpyDeviceToHost));
            return true;
        };
        if (!run(nullptr, ref) || !run(tmp, actual) || ref != actual) {
            for (size_t i = 0; i < ref.size(); ++i)
                if (ref[i] != actual[i]) {
                    fprintf(stderr, "GGUF short projection a8=%d m=%d index=%zu got %x expected %x\n",
                            int(a8), m, i, actual[i], ref[i]);
                    break;
                }
            return false;
        }
    }
    return true;
}
#if FASTMUSE_SM >= 80
bool checkTree() {
    // Both branches predict token 9. The second branch matches the target,
    // so node 3 must not contribute a token or advance the sampler.
    Row nodes[] = {{1, 2, 40}, {7, 2, 41, ~2}, {8, 2, 41, ~4}, {9, 2, 42, ~10}, {9, 2, 42, ~20}};
    int tokens[] = {8, 2, 9, 3, 11};
    Step out;
    int calls = 0;
    auto select = [&](int i) {
        ++calls;
        return tokens[i];
    };
    if (tree::verify(nodes, 5, false, out, select) != 0 || calls != 1 || out.count != 1 || out.ids[0] != 8)
        return false;
    calls = 0;
    int leaf = tree::verify(nodes, 5, true, out, select);
    return leaf == 4 && calls == 3 && out.count == 3 && out.ids[0] == 8 && out.ids[1] == 9 && out.ids[2] == 11;
}

#endif

#if FASTMUSE_SM >= 75
// Use the native projection as an independent reference. Distinct rows and
// blocks expose the direction of the GGUF rotary permutation. One-hot inputs
// visit every coefficient, including a partial final activation tile.
bool checkMma() {
    constexpr int cols = D, inner = 2 * K;
    Device d{};
    Allocation pool;
    uint8_t *a, *b;
    B *x, *y;
    auto bind = [&] {
        a = pool.take<uint8_t>(cols * rowBytes(Q8_0, inner));
        b = pool.take<uint8_t>(cols * rowBytes(Q8_0, inner));
        x = pool.take<B>(inner * inner);
        y = pool.take<B>(cols * inner);
        d.t.blasSpace = pool.take<B>(cols * inner);
    };
    bind();
    pool.reserve();
    bind();
    std::vector<B> input(inner * inner, B(0.f));
    for (int i = 0; i < inner; ++i)
        input[i * inner + i] = B(1.f);
    GPU(cudaMemcpy(x, input.data(), input.size() * sizeof(B), cudaMemcpyHostToDevice));
    uint8_t *raw;
    GPU(cudaHostAlloc(reinterpret_cast<void **>(&raw), cols * rowBytes(Q8_0, inner), cudaHostAllocMapped));
    std::vector<uint16_t> ref(cols * inner), out(ref.size());
    for (const auto &fixture : cases) {
        auto type = fixture.type;
        if (!GGPart::canTile(type, inner))
            continue;
        size_t pitch = rowBytes(type, inner);
        std::vector<uint8_t> native(pitch * cols);
        for (int i = 0; i < cols; ++i) {
            auto *row = raw + i * pitch;
            for (int j = 0; j < 2; ++j) {
                auto *p = row + j * pitch / 2;
                fill(p, type);
                auto [block, bytes] = format(type);
                for (int off = 0; off < K / block; ++off)
                    p[off * bytes] = uint8_t(i + j * cols);
            }
            int dest = i / 2 + i % 2 * (cols / 2);
            std::memcpy(native.data() + dest * pitch, row, pitch);
        }
        GPU(cudaMemcpy(a, native.data(), native.size(), cudaMemcpyHostToDevice));
        loadGGMma(type, raw, b, native.size(), inner, D, d.stream);
        d.gg.parts[a] = {type, cols, inner};
        d.gg.parts[b] = {type, cols, inner, true};
        auto project = [&](uint8_t *w, int rows, auto &result) {
            int count = int(result.size() / cols);
            for (int r = 0; r < count; r += rows)
                if (!ggLinear(d, w, x + r * inner, y + r * cols, std::min(rows, count - r), cols, inner))
                    return false;
            GPU(cudaMemcpy(result.data(), y, result.size() * sizeof(B), cudaMemcpyDeviceToHost));
            return true;
        };
        if (!project(a, 8, ref))
            return false;
        for (int rows : {1, 7, 8, 9, 16, 31, 64}) {
            if (!project(b, rows, out) || out != ref) {
                fprintf(stderr, "GGUF tiled projection type %d rows %d failed\n", type, rows);
                return false;
            }
        }
#if FASTMUSE_SM == 75
        d.gg.a8 = true;
        // A one-hot group is represented exactly as (127, scale=1/127).
        for (int rows : {8, 9, 15, 16}) {
            if (!project(b, rows, out) || out != ref) {
                fprintf(stderr, "GGUF tiled A8 projection type %d rows %d failed\n", type, rows);
                return false;
            }
        }
        // Non-integral inputs expose a silent half fallback or a second
        // K16 lane exchange when the same weights serve both tiles.
        std::vector<B> dense(16 * inner);
        for (size_t i = 0; i < dense.size(); ++i)
            dense[i] = B(float(int(i * 73 % 257) - 128) / 131.f);
        GPU(cudaMemcpy(x, dense.data(), dense.size() * sizeof(B), cudaMemcpyHostToDevice));
        std::vector<uint16_t> narrow(16 * cols), wide(narrow.size());
        if (!project(b, 8, narrow))
            return false;
        for (int rows = 9; rows <= 16; ++rows) {
            if (!project(b, rows, wide) || narrow != wide) {
                fprintf(stderr, "GGUF paired A8 projection type %d rows %d failed\n", type, rows);
                return false;
            }
        }
        GPU(cudaMemcpy(x, input.data(), dense.size() * sizeof(B), cudaMemcpyHostToDevice));
        d.gg.a8 = false;
#endif
    }
    GPU(cudaFreeHost(raw));
    return true;
}
#endif

#if FASTMUSE_SM == 75
// One hot input per row, including a partial 128-row block. Check the
// FP16 panel, both INT8 scale widths and the affine correction against
// the independent dequantization hashes. Guard both sides of each row.
bool checkTuringPanels() {
    constexpr int rows = GgIntMin + 1, cols = 1024, stride = cols + 16;
    Device d{};
    d.gg.target = GGLayout::Native;
    createPlans(d);
    Layout layout(1, 4096, rows, 0);
    Allocation pool;
    uint8_t *packed;
    B *x, *y;
    auto bind = [&] {
        planTuring(d, pool, layout, false, false, false);
        packed = pool.take<uint8_t>(cols * rowBytes(Q8_0, Q));
        x = pool.take<B>(rows * Q);
        y = pool.take<B>(rows * stride);
    };
    bind();
    pool.reserve();
    bind();
    std::vector<B> input(rows * Q, B(0.f));
    for (int i = 0; i < rows; i++)
        input[i * Q + (i * K + i % K) % Q] = B(1.f);
    GPU(cudaMemcpy(x, input.data(), input.size() * sizeof(B), cudaMemcpyHostToDevice));
    std::vector<uint16_t> out(rows * stride);
    uint8_t *raw;
    GPU(cudaHostAlloc(reinterpret_cast<void **>(&raw), cols * rowBytes(Q8_0, Q), cudaHostAllocMapped));
    bool ok = true;
    std::vector<uint16_t> reference;
    for (auto fixture : cases) {
        Type type = fixture.type;
        if (!GGPart::canTile(type, Q))
            continue;
        size_t bytes = cols * rowBytes(type, Q);
        for (size_t j = 0; j < bytes; j += rowBytes(type, K))
            fill(raw + j, type);
        loadGGMma(type, raw, packed, bytes, Q, 0, d.stream);
        d.gg.parts[packed] = {type, cols, Q, true};
        for (bool a8 : {false, true}) {
            d.gg.a8 = a8;
            GPU(cudaMemset(y, 0xcc, out.size() * sizeof(B)));
            if (!ggLinear(d, packed, x, y + 8, rows, cols, Q, {stride, true}))
                return false;
            GPU(cudaMemcpy(out.data(), y, out.size() * sizeof(B), cudaMemcpyDeviceToHost));
            if (!a8)
                reference = out;
            for (int j = 0; j < cols; ++j) {
                const uint16_t *p = out.data() + 8 + j;
                bool match;
                if (a8 && ggGroupSize(type)) {
                    // The one-hot input has an A8 scale of 1/127. Applying this
                    // scale and skipping the FP16 intermediate can each change
                    // the last bit of BF16 rounding on these fixtures.
                    auto ordered = [](uint16_t v) { return v & 0x8000 ? -int(v & 0x7fff) : int(v); };
                    match = true;
                    for (int i = 0; i < rows; ++i) {
                        int ref = ordered(reference[i * stride + 8 + j]);
                        match &= std::abs(ordered(p[i * stride]) - ref) <= 1;
                    }
                } else {
                    match = checksum(p, stride) == fixture.fp16Hash &&
                            checksum(p + K * stride, stride) == fixture.fp16Hash &&
                            p[(rows - 1) * stride] == p[0];
                }
                if (!match) {
                    fprintf(stderr, "SM75 panel type=%d a8=%d col=%d mismatch\n", type, a8, j);
                    ok = false;
                    break;
                }
            }
            for (int i = 0; i < rows; i++)
                for (int j = 0; j < 8; j++)
                    ok &= out[i * stride + j] == 0xcccc && out[i * stride + cols + 8 + j] == 0xcccc;
        }
    }
    // Exercise both halves at the largest IQ2 code and multiplier. The raw
    // K32 dot is +/-5,417,312 and cannot be converted with a mantissa bias.
    // Q6_K also needs signed (including -128) integer coefficients.
    std::fill(input.begin(), input.end(), B(0.f));
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < 32; ++j)
            input[i * Q + j] = B(float(i % 3 - 1));
    GPU(cudaMemcpy(x, input.data(), input.size() * sizeof(B), cudaMemcpyHostToDevice));
    for (auto type : {IQ2_S, Q6_K, Q2_K, Q4_K, Q5_K}) {
        auto pitch = rowBytes(type, Q);
        std::memset(raw, 0, cols * pitch);
        for (int j = 0; j < cols; ++j) {
            auto *p = raw + j * pitch;
            if (type == IQ2_S) {
                p[1] = 0x3c;
                std::memset(p + 2, 255, 4);
                p[66] = p[74] = 255;
            } else if (type == Q6_K) {
                // All codes are -32. Alternate signs on the second half.
                p[192] = 128;
                p[193] = (j & 1) ? 127 : 128;
                p[209] = 0x3c;
            } else if (type == Q2_K) {
                // For each K16, the exact value is scale * code - minimum.
                p[0] = 0xf3;
                p[1] = 0x25;
                std::memset(p + 16, 3, 32);
                p[81] = p[83] = 0x3c;
            } else {
                p[1] = p[3] = 0x3c;
                p[4] = 2;
                p[8] = 5;
                std::memset(p + (type == Q4_K ? 16 : 48), 3, 32);
            }
        }
        loadGGMma(type, raw, packed, cols * pitch, Q, 0, d.stream);
        d.gg.parts[packed] = {type, cols, Q, true};
        d.gg.a8 = true;
        GPU(cudaMemset(y, 0xcc, out.size() * sizeof(B)));
        if (!ggLinear(d, packed, x, y + 8, rows, cols, Q, {stride, true}))
            return false;
        GPU(cudaMemcpy(out.data(), y, out.size() * sizeof(B), cudaMemcpyDeviceToHost));
        for (int j = 0; j < cols; ++j) {
            int result = type == IQ2_S  ? 32 * 43 * 31 / 8
                         : type == Q6_K ? 16 * 32 * ((j & 1) ? 1 : 256)
                         : type == Q2_K ? 16 * ((3 * 3 - 15) + (5 * 3 - 2))
                                        : 32 * (2 * 3 - 5);
            for (int i = 0; i < rows; ++i) {
                B value;
                std::memcpy(&value, &out[i * stride + 8 + j], sizeof(B));
                if (float(value) != float(B(float((i % 3 - 1) * result)))) {
                    fprintf(stderr, "SM75 dense group type=%d row=%d col=%d got=%f expected=%d\n", type, i, j,
                            float(value), (i % 3 - 1) * result);
                    return false;
                }
            }
        }
    }
    GPU(cudaFreeHost(raw));
    freePlans(d);
    return ok;
}
#endif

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
template <int rows = 257>
bool checkPrefill(Type left, Type right, bool tiled = false) {
    constexpr int cols = 128, stride = 4 * cols, padded = panelRows(rows, true);
    static_assert(padded <= bucket(rows));
    Device d{};
    d.gg.prefill = true;
    GPU(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking));
    createPlans(d);
    Allocation a;
    const size_t first = cols * rowBytes(left, K), second = cols * rowBytes(right, K);
    std::vector<uint8_t> weights(first + second);
    for (int i = 0; i < cols; ++i) {
        fill(weights.data() + i * rowBytes(left, K), left);
        fill(weights.data() + first + i * rowBytes(right, K), right);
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
        d.t.blasSpace = a.take<B>(2 * padded * K);
    };
    bind();
    a.reserve();
    bind();
    d.gg.parts.emplace(w, GGPart{left, cols, K, tiled});
    d.gg.parts.emplace(w + first, GGPart{right, cols, K, tiled});
#if FASTMUSE_SM >= 80
    if (tiled) {
        GPU(cudaHostRegister(weights.data(), weights.size(), cudaHostRegisterMapped));
        loadGGMma(left, weights.data(), w, first, K, 0, d.stream);
        loadGGMma(right, weights.data() + first, w + first, second, K, 0, d.stream);
        GPU(cudaStreamSynchronize(d.stream));
        GPU(cudaHostUnregister(weights.data()));
    } else
#endif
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
    ok &= panelGemm(d, x, y + 2 * cols, rows, cols, K, stride) != nullptr;
    ok &= panelGemm(d, x, y + 3 * cols, rows, cols, K, stride) != nullptr;
    ok &= run(rows, true);
    read(actual);
    // No graph was prepared for this shape. A later mixed-format layer
    // must still work without allocating a new plan after warmup.
    ok &= panelGemm(d, x, y + 2 * cols, GGPrefillMin, cols, K, stride) == nullptr;
    ok &= run(GGPrefillMin, true);
    read(fallback);
    unseal();

    if (!tiled) {
        // The smallest tail that fits in a 128-row bucket reuses the graph.
        // The adjacent 64-row case must not touch a single padded output.
        constexpr int tail = GGPrefillMin / 2 + 1;
        static_assert(panelRows(tail, true) == bucket(tail) && panelRows(tail - 1, true) > bucket(tail - 1));
        std::vector<uint16_t> paddedTail(GGPrefillMin * stride);
        ok &= run(GGPrefillMin, true);
        seal();
        ok &= run(tail, true);
        read(paddedTail);
        ok &= std::equal(paddedTail.begin(), paddedTail.end(), ref.begin());
        ok &= run(tail - 1, true);
        read(paddedTail);
        auto end = paddedTail.begin() + (tail - 1) * stride;
        ok &= std::equal(paddedTail.begin(), end, ref.begin());
        ok &= std::all_of(end, paddedTail.end(), [](uint16_t x) { return x == 0; });
        unseal();
        // Draft KV uses dense() with contiguous outputs. The prompt may use
        // all padded rows, but verification of the same length must not.
        auto compact = [&](int m, bool prompt) {
            GPU(cudaMemsetAsync(y, 0, padded * stride * sizeof(B), d.stream));
            dense(d, x, reinterpret_cast<B *>(w), y, m, 2 * cols, K, prompt);
        };
        compact(GGPrefillMin, true);
        seal();
        for (bool prompt : {true, false}) {
            compact(tail, prompt);
            read(paddedTail);
            for (int i = 0; i < GGPrefillMin; ++i) {
                auto row = paddedTail.begin() + i * 2 * cols;
                if (i < tail || prompt)
                    ok &= std::equal(row, row + 2 * cols, ref.begin() + i * stride + 2 * cols);
                else
                    ok &= std::all_of(row, row + 2 * cols, [](uint16_t x) { return x == 0; });
            }
        }
        unseal();
    }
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
    static_assert(panelRows(1100, true) == 1152 && panelRows(1100) == 1280);
    static_assert(panelRows(2048, true) == 2048 && panelRows(2049, true) == panelRows(2049));
    if (!projectionOnly && (!checkPrefill(Q4_K, Q8_0) || !checkPrefill(Q2_0, IQ3_XXS) ||
                            !checkPrefill<1100>(IQ2_S, IQ3_S) || !checkPrefill<1100>(Q4_0, Q4_0)))
        return 1;
#endif
    constexpr Type stripes[] = {Q3_K, Q6_K, Q4_0};
    constexpr Type a8[] = {Q3_K, Q6_K, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q2_0,
                           Q2_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS};
    // Five Q2_0 blocks exercise a K tail and unaligned row starts.
    constexpr Type q2[] = {Q2_0};
    // Exercise multiple iterations and a partial warp for both 16- and
    // 32-value IQ dots. IQ4_NL also permits K not divisible by 256.
    constexpr Type iq[] = {IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS};
    // IQ2_S exchanges words between lanes, IQ3 consumes adjacent pairs.
    // Exercise both in a single projection with a shared 8-row activation tile.
    constexpr Type octets[] = {IQ3_S, IQ2_S, IQ3_XXS};
    constexpr Type nl[] = {IQ4_NL};
    if (!checkEmbedding() || !checkShort(stripes, false) || !checkShort(a8, true) ||
        !checkShort<320>(q2, true) || !checkShort<9 * K>(iq, true) || !checkShort<288>(nl, true) ||
        !checkShort<26 * K>(octets, true) || !checkShort(iq, false))
        return 1;
#if FASTMUSE_SM >= 80
    if (!checkTree() || (!projectionOnly && !checkPrefill(Q4_K, Q8_0, true)))
        return 1;
#endif
#if FASTMUSE_SM >= 75
    if (!checkMma())
        return 1;
#endif
#if FASTMUSE_SM == 75
    if (!projectionOnly && !checkTuringPanels())
        return 1;
#endif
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
            bool packed = cases[i].type == Q4_K || cases[i].type == Q8_0 || cases[i].type == IQ4_XS;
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
