#include <fastllm_runtime/host.h>
#include "core.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <omp.h>

namespace fastmuse {
namespace {
float values[256];
inline float toFloat(B v) {
    return std::bit_cast<float>(uint32_t(std::bit_cast<uint16_t>(v)) << 16);
}
inline B bf(float x) {
    uint32_t u = std::bit_cast<uint32_t>(x);
    return std::bit_cast<B>(uint16_t((u + 32767 + ((u >> 16) & 1)) >> 16));
}
void norm(const B *src, B *out, const float *w, int k, float eps, float factor = 1) {
    float sum = 0;
    for (int i = 0; i < k; i++) {
        float v = toFloat(src[i]);
        sum += v * v;
    }
    float s = factor / std::sqrt(sum / k + eps);
    for (int i = 0; i < k; i++)
        out[i] = bf(toFloat(src[i]) * s * (w ? w[i] : 1.f));
}
void projectCpu(const B *x, const Matrix &matrix, B *out) {
    alignas(64) float input[F];
    int k = matrix.k;
    for (int i = 0; i < k; i++)
        input[i] = toFloat(x[i]);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < matrix.n; i++) {
        auto *scale = matrix.s + (i / 128) * (k / 128);
        auto *w = matrix.w + size_t(i) * k;
        float sum = 0;
        for (int block = 0; block < k; block += 128) {
            float part = 0;
#pragma omp simd reduction(+ : part)
            for (int j = 0; j < 128; j++)
                part += input[block + j] * values[w[block + j]];
            sum += part * scale[block / 128];
        }
        out[i] = bf(sum);
    }
}
void attention(B *x, Layer &l, B *out, const Row &r, bool local) {
    for (int h = 0; h < 34; h++) {
        B *v = x + h * D;
        norm(v, v, nullptr, D, 1.e-5f, h < 32 ? 3.87f : 1.f);
        if (local)
            for (int i = 0; i < 64; i++) {
                float angle = r.pos / powf(500000.f, i / 64.f);
                float s = sinf(angle), c = cosf(angle), a = toFloat(v[i]), b = toFloat(v[i + 64]);
                v[i] = bf(a * c - b * s);
                v[i + 64] = bf(a * s + b * c);
            }
    }
    B *cache = l.cache + size_t(r.slot) * l.cap * 2 * KV;
    memcpy(cache + size_t(r.pos % l.cap) * 2 * KV, x + Q, 2 * KV * sizeof(B));
#pragma omp parallel for schedule(static)
    for (int h = 0; h < 32; h++) {
        float mix[D]{}, q[D];
        for (int i = 0; i < D; i++)
            q[i] = toFloat(x[h * D + i]);
        float mx = -INFINITY, den = 0;
        for (int i = local ? std::max(0, r.pos - Window + 1) : 0; i <= r.pos; i++) {
            const B *key = cache + size_t(i % l.cap) * 2 * KV + h / 16 * D;
            float dot = 0;
#pragma omp simd reduction(+ : dot)
            for (int j = 0; j < D; j++)
                dot += q[j] * toFloat(key[j]);
            dot /= sqrtf(float(D));
            float next = std::max(mx, dot), a = expf(mx - next), b = expf(dot - next);
            mx = next;
            den = den * a + b;
            for (int j = 0; j < D; j++)
                mix[j] = mix[j] * a + toFloat(key[j + KV]) * b;
        }
        for (int j = 0; j < D; j++) {
            int idx = h * D + j;
            B gate = bf(1.f / (1.f + expf(-toFloat(x[Q + 2 * KV + idx]))));
            out[idx] = bf(toFloat(bf(mix[j] / den)) * toFloat(gate));
        }
    }
}
} // namespace
void cpuInit(int threads) {
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    // Bind only pool workers, never the calling application thread.
    if (flrt::host::topology().nodes.size() > 1 && threads > 1) {
#pragma omp parallel
        {
            int i = omp_get_thread_num();
            if (i) flrt::host::pinTeamWorker(i, omp_get_num_threads());
        }
    }
#pragma omp parallel for
    for (int i = 0; i < 256; i++) {
        int exp = (i >> 3) & 15, frac = i & 7;
        float value = std::ldexp(float(exp ? 8 + frac : frac), (exp ? exp : 1) - 10);
        values[i] = (i & 128) ? -value : value;
    }
}
void cpuTarget(Device &d, const Row *rows, int m, const int *indices, int outputs, Result *results, B *scores,
               float *logits) {
    auto &t = d.t;
    int out = 0;
    for (int r = 0; r < m; r++) {
        auto &row = rows[r];
        norm(d.model.embed + size_t(row.id) * H, t.hidden, nullptr, H, 1e-5f);
        for (int i = 0; i < L; i++) {
            Layer &l = d.model.layer[i];
            norm(t.hidden, t.x, l.pre, H, 1e-5f);
            projectCpu(t.x, l.qkv, t.packed);
            attention(t.packed, l, t.attention, row, localLayer(i));
            projectCpu(t.attention, l.o, t.proj);
            norm(t.proj, t.x, l.post, H, 1e-8f);
            for (int j = 0; j < H; j++)
                t.hidden[j] = bf(toFloat(t.hidden[j]) + toFloat(t.x[j]));
            norm(t.hidden, t.x, l.ff, H, 1e-5f);
            projectCpu(t.x, l.gateup, t.gateup);
            for (int j = 0; j < F; j++) {
                float g = toFloat(t.gateup[j]);
                t.mid[j] = bf((g / (1.f + expf(-g))) * toFloat(t.gateup[j + F]));
            }
            projectCpu(t.mid, l.down, t.proj);
            norm(t.proj, t.x, l.out, H, 1e-8f);
            for (int j = 0; j < H; j++)
                t.hidden[j] = bf(toFloat(t.hidden[j]) + toFloat(t.x[j]));
        }
        if (out >= outputs || r != indices[out])
            continue;
        norm(t.hidden, t.x, d.model.norm, H, 1e-5f);
        float input[H];
        for (int j = 0; j < H; j++)
            input[j] = toFloat(t.x[j]);
        auto *dst = scores + size_t(out) * Vocab;
#pragma omp parallel for schedule(static)
        for (int v = 0; v < Vocab; v++) {
            auto *w = d.model.head + size_t(v) * H;
            float y = 0;
#pragma omp simd reduction(+ : y)
            for (int j = 0; j < H; j++)
                y += input[j] * toFloat(w[j]);
            dst[v] = bf(y);
        }
        int best = 0;
        for (int j = 0; j < Vocab; j++) {
            if (toFloat(dst[j]) > toFloat(dst[best]))
                best = j;
            if (logits)
                logits[size_t(out) * Vocab + j] = softcap(toFloat(dst[j]));
        }
        results[out++] = {best, softcap(toFloat(dst[best]))};
    }
}
} // namespace fastmuse
