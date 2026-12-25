#include "core.h"
#include "q8.cuh"
#include <cuda_fp16.h>
namespace fastmuse {
#include "norm.cuh"
template <bool Half = false, bool Q8 = false, bool Q8Out = false, bool PackHalf = false>
__global__ void rms(const B *in, void *out, const float *w, const int *indices, const Row *rows,
                    const B *features = nullptr, int limit = 0, B *mirror = nullptr, int m = 0) {
    const int r = blockIdx.x, base = indices ? indices[r] : rows ? rows[r].id : r;
    __shared__ float partial[32];
#ifdef FASTMUSE_SM75
    __shared__ __align__(16) __half2 q8Buf[Q8Out ? H / 2 : 1];
#endif
    const auto *src = Q8 ? nullptr : (const MusePair *)(in + size_t(base) * H);
    auto *dst = (MusePair *)((B *)out + size_t(r) * H);
    if (rows && rows[r].feature >= 0)
        src = (const MusePair *)(features + (size_t(rows[r].slot) * limit + rows[r].feature) * H);
    float2 x[4];
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int i = j * 1024 + threadIdx.x;
        if (i < H / 2) {
            if constexpr (Q8) {
                x[j] = src ? __bfloat1622float2(src[i])
                           : make_float2(float(q8Embedding(in, base, 2 * i)),
                                         float(q8Embedding(in, base, 2 * i + 1)));
            } else
                x[j] = __bfloat1622float2(src[i]);
            sum += x[j].x * x[j].x + x[j].y * x[j].y;
        }
    }
    float s = MuseRmsScale(sum, 1.e-5f, partial);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int i = j * 1024 + threadIdx.x;
        if (i < H / 2) {
            auto f = w ? ((const float2 *)w)[i] : make_float2(1, 1);
            auto outVal = __floats2bfloat162_rn(x[j].x * s * f.x, x[j].y * s * f.y);
#ifdef FASTMUSE_SM75
            if constexpr (Q8Out) {
                q8Buf[i] = __float22half2_rn(__bfloat1622float2(outVal));
                continue;
            }
            if constexpr (PackHalf) {
                reinterpret_cast<__half2 *>(out)[(size_t(i >> 4) * m + r) * 16 + (i & 15)] =
                    __float22half2_rn(__bfloat1622float2(outVal));
                continue;
            }
#endif
            if constexpr (Half)
                reinterpret_cast<__half2 *>(dst)[i] = __float22half2_rn(__bfloat1622float2(outVal));
            else
                dst[i] = outVal;
            if (mirror)
                ((MusePair *)(mirror + size_t(r) * H))[i] = outVal;
        }
    }
#ifdef FASTMUSE_SM75
    if constexpr (Q8Out) {
        __syncthreads();
        storeQ8RowFromSmem(q8Buf, reinterpret_cast<Q8Tile *>(out), r, m);
    }
#endif
}
__global__ void greedy(const B *input, Result *result, const float *table) {
    __shared__ Result best[256];
    Result v{-1, -INFINITY};
    const int tid = threadIdx.x;
    for (int i = tid; i < Vocab; i += 256) {
        float f = float(input[blockIdx.x * Vocab + i]);
        if (f > v.score)
            v = {i, f};
    }
    best[tid] = v;
    for (int j = 128; j; j /= 2) {
        __syncthreads();
        if (tid < j) {
            auto u = best[tid + j];
            if (u.score > v.score || (u.score == v.score && u.token < v.token))
                v = u;
            best[tid] = v;
        }
    }
    if (!tid)
        result[blockIdx.x] = {v.token, table ? table[__bfloat16_as_ushort(B(v.score))] : softcap(v.score)};
}
#ifdef FASTMUSE_SM75
__global__ void greedyHalf(const B *input, Result *result, int cols, int stride, int offset) {
    __shared__ Result best[256];
    Result v{-1, -INFINITY};
    const int tid = threadIdx.x;
    for (int i = tid; i < cols; i += 256) {
        float f = float(input[size_t(blockIdx.x) * stride + i]);
        if (f > v.score)
            v = {offset + i, f};
    }
    best[tid] = v;
    for (int j = 128; j; j /= 2) {
        __syncthreads();
        if (tid < j) {
            auto u = best[tid + j];
            if (u.score > v.score || (u.score == v.score && u.token < v.token))
                v = u;
            best[tid] = v;
        }
    }
    if (!tid)
        result[blockIdx.x] = v;
}
__global__ void greedyMerge(Result *dst, const Result *other, const float *table) {
    int r = blockIdx.x;
    auto a = dst[r], b = other[r];
    auto v = (b.score > a.score || (b.score == a.score && b.token < a.token)) ? b : a;
    dst[r] = {v.token, table ? table[__bfloat16_as_ushort(B(v.score))] : softcap(v.score)};
}
#endif
void target(Device &d, int m, int outputs) {
    auto &t = d.t;
    auto &model = d.model;
    const bool prefill = m > outputs;
    auto stream = d.stream;
    auto embedding = [&](Device &rank, B *dst) {
        if (d.gg.target == GGLayout::Native) {
            ggEmbed(d, rank.t.row, dst, m);
            rms<false><<<m, 1024, 0, rank.stream>>>(dst, dst, nullptr, nullptr, nullptr);
            return;
        }
#ifdef FASTMUSE_SM75
        if (d.nvTarget) {
            nvEmbedding(rank, d, rank.t.row, dst, m);
            rms<false><<<m, 1024, 0, rank.stream>>>(dst, dst, nullptr, nullptr, nullptr);
            return;
        }
        if (d.gg.target == GGLayout::Q8Tiles) {
            rms<false, true><<<m, 1024, 0, rank.stream>>>(model.embed, dst, nullptr, nullptr, rank.t.row,
                                                          d.vision.features, d.vision.limit);
            return;
        }
#endif
        rms<false><<<m, 1024, 0, rank.stream>>>(model.embed, dst, nullptr, nullptr, rank.t.row,
                                                d.vision.features, d.vision.limit);
    };
#ifdef FASTMUSE_SM75
    if (d.sent && m > TuringSmallRows) {
        auto &peer = *d.peer;
        copyRowsToPeer(d, m);
        forkPeer(d);
        GPU(cudaSetDevice(peer.device));
        float *preTmp = stagePeerFloats(d, m, model.layer[0].pre, H);
        B *peerRes = peerResidualBuffer(d, m);
        embedding(peer, peerRes);
        auto normalize = [&](Device &rank, B *src, const float *pre) {
            if (d.w8a8)
                rms<false><<<m, 1024, 0, rank.stream>>>(src, rankInput(rank), pre, nullptr, nullptr);
            else if (useQ8Mma(d, m, prefill))
                rms<false, false, true><<<m, 1024, 0, rank.stream>>>(
                    src, reinterpret_cast<Q8Tile *>(rank.t.mid) + ((m + 15) / 16) * (F / 32), pre, nullptr,
                    nullptr, nullptr, 0, nullptr, m);
            else
                rms<true><<<m, 1024, 0, rank.stream>>>(src, rankInput(rank), pre, nullptr, nullptr);
        };
        normalize(peer, peerRes, preTmp);
        GPU(cudaSetDevice(d.device));
        embedding(d, t.hidden);
        normalize(d, t.hidden, model.layer[0].pre);
    } else
#endif
    {
        embedding(d, t.hidden);
#ifdef FASTMUSE_SM75
        if (d.sent && packSmallQ8(d.gg.target, m))
            rms<false, false, false, true>
                <<<m, 1024, 0, stream>>>(t.hidden, t.x, model.layer[0].pre, nullptr, nullptr, nullptr, 0, nullptr, m);
        else
#endif
            rms<false><<<m, 1024, 0, stream>>>(t.hidden, t.x, model.layer[0].pre, nullptr, nullptr);
    }
    auto finish = [&](float *post, float *next, B *capture = nullptr, B *peerCapture = nullptr) {
#ifdef FASTMUSE_SM75
        if (d.sent && next) {
            if (m > TuringSmallRows)
                parallelNorm(d, m, post, next, capture, peerCapture, prefill);
            else if (packSmallQ8(d.gg.target, m)) {
                if (capture)
                    MusePostNormResidualKernel<false, true, true, true><<<m, 1024, 0, stream>>>(
                        (MusePair *)t.proj, (MusePair *)t.hidden, (float2 *)post, (float2 *)next, (MusePair *)t.x,
                        1.e-8f, 1.e-5f, (MusePair *)d.peer->t.hidden, (MusePair *)capture, DraftLayers * (H / 2),
                        (MusePair *)peerCapture, m);
                else
                    MusePostNormResidualKernel<false, true, false, true><<<m, 1024, 0, stream>>>(
                        (MusePair *)t.proj, (MusePair *)t.hidden, (float2 *)post, (float2 *)next, (MusePair *)t.x,
                        1.e-8f, 1.e-5f, (MusePair *)d.peer->t.hidden, nullptr, 0, nullptr, m);
            } else if (capture)
                MusePostNormResidualKernel<false, true, true><<<m, 1024, 0, stream>>>(
                    (MusePair *)t.proj, (MusePair *)t.hidden, (float2 *)post, (float2 *)next, (MusePair *)t.x,
                    1.e-8f, 1.e-5f, (MusePair *)d.peer->t.hidden, (MusePair *)capture, DraftLayers * (H / 2),
                    (MusePair *)peerCapture);
            else
                MusePostNormResidualKernel<false, true><<<m, 1024, 0, stream>>>(
                    (MusePair *)t.proj, (MusePair *)t.hidden, (float2 *)post, (float2 *)next, (MusePair *)t.x,
                    1.e-8f, 1.e-5f, (MusePair *)d.peer->t.hidden);
            return;
        }
#endif
        if (capture)
            MusePostNormResidualKernel<false, false, true><<<m, 1024, 0, stream>>>(
                (MusePair *)t.proj, (MusePair *)t.hidden, (float2 *)post, (float2 *)next, (MusePair *)t.x,
                1.e-8f, 1.e-5f, nullptr, (MusePair *)capture, DraftLayers * (H / 2));
        else
            MusePostNormResidualKernel<><<<m, 1024, 0, stream>>>((MusePair *)t.proj, (MusePair *)t.hidden,
                                                                 (float2 *)post, (float2 *)next,
                                                                 (MusePair *)t.x, 1.e-8f, 1.e-5f);
    };
    for (int i = 0; i < L; i++) {
        auto &l = model.layer[i];
#ifdef FASTMUSE_SM75
        bool packed = false;
#else
        bool packed = m >= 8 && !d.peer && d.gg.target == GGLayout::None;
#endif
#ifdef FASTMUSE_SM75
        if (d.sent)
            parallelAttention(d, i, m, prefill);
        else
#endif
        {
            project(d, l.qkv, t.x, t.packed, m, prefill);
            attend(d, l, m, localLayer(i));
            project(d, l.o, packed ? nullptr : t.attention, t.proj, m, prefill);
        }
        finish(l.post, l.ff);
#ifdef FASTMUSE_SM75
        if (d.sent)
            parallelFfn(d, l, m, prefill);
        else if (d.nvTarget) {
            nvProject(d, t.x, l.gateup.w, t.mid, m, 2 * F, H, F, nullptr, true);
            project(d, l.down, t.mid, t.proj, m, prefill);
        } else
#endif
        {
            project(d, l.gateup, t.x, t.gateup, m, prefill);
            activate(d, m, packed);
            project(d, l.down, packed ? nullptr : t.mid, t.proj, m, prefill);
        }
        // Capture the unnormalised residual after layers 1, 13, 25, 37 and 49.
        B *capture = (d.draft.fc && i % 12 == 1) ? d.draft.features + (i / 12) * H : nullptr;
#ifdef FASTMUSE_SM75
        B *peerCapture = (capture && d.sent) ? d.peer->draft.features + (i / 12) * H : nullptr;
#else
        B *peerCapture = nullptr;
#endif
        finish(l.out, i + 1 < L ? model.layer[i + 1].pre : nullptr, capture, peerCapture);
    }
    if (outputs) {
#ifdef FASTMUSE_SM75
        if (d.sent) {
            auto &peer = *d.peer;
            rms<false><<<outputs, 1024, 0, stream>>>(t.hidden, t.selected, model.norm, t.indices, nullptr,
                                                     nullptr, 0, peerNormBuffer(d));
            forkPeer(d);
            vocabLinear(peer, peerNormBuffer(d), model.otherHead, peer.t.scores, outputs, Vocab / 2);
            greedyHalf<<<outputs, 256, 0, peer.stream>>>(peer.t.scores, reinterpret_cast<Result *>(t.partial),
                                                         Vocab / 2, Vocab / 2, Vocab / 2);
            GPU(cudaSetDevice(d.device));
            vocabLinear(d, t.selected, model.head, t.scores, outputs, Vocab);
            greedyHalf<<<outputs, 256, 0, stream>>>(t.scores, t.results, Vocab / 2, Vocab, 0);
            joinPeer(d);
            greedyMerge<<<outputs, 1, 0, stream>>>(t.results, reinterpret_cast<Result *>(t.partial),
                                                   t.softcapTable);
        } else {
            rms<false><<<outputs, 1024, 0, stream>>>(t.hidden, t.selected, model.norm, t.indices, nullptr);
            dense(d, t.selected, model.head, t.scores, outputs, Vocab, H);
            greedy<<<outputs, 256, 0, stream>>>(t.scores, t.results, t.softcapTable);
        }
#else
        rms<false><<<outputs, 1024, 0, stream>>>(t.hidden, t.selected, model.norm, t.indices, nullptr);
        dense(d, t.selected, model.head, t.scores, outputs, Vocab, H);
        greedy<<<outputs, 256, 0, stream>>>(t.scores, t.results, nullptr);
#endif
    }
    if (d.draft.fc)
        appendDraft(d, m);
    GPU(cudaPeekAtLastError());
}
} // namespace fastmuse
