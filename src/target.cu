#include "core.h"
#include "q8.cuh"
#include <cuda_fp16.h>
namespace fastmuse {
#include "norm.cuh"
template <bool Half = false, bool Q8 = false>
__global__ void rms(const B *in, void *out, const float *w, const int *indices, const Row *rows,
                    const B *features = nullptr, int limit = 0, B *mirror = nullptr
#if FASTMUSE_SM == 70
                    ,
                    B *left = nullptr, B *right = nullptr
#endif
) {
    const int r = blockIdx.x, base = indices ? indices[r] : rows ? rows[r].id : r;
    __shared__ float partial[32];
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
            if constexpr (Half) {
                __half2 h = __float22half2_rn(__bfloat1622float2(outVal));
                reinterpret_cast<__half2 *>(dst)[i] = h;
#if FASTMUSE_SM == 70
                if (mirror)
                    reinterpret_cast<__half2 *>(mirror + size_t(r) * H)[i] = h;
                if (left) {
                    reinterpret_cast<__half2 *>(left + size_t(r) * H)[i] = h;
                    reinterpret_cast<__half2 *>(right + size_t(r) * H)[i] = h;
                }
#else
                if (mirror)
                    ((MusePair *)(mirror + size_t(r) * H))[i] = outVal;
#endif
            } else {
                dst[i] = outVal;
                if (mirror)
                    ((MusePair *)(mirror + size_t(r) * H))[i] = outVal;
#if FASTMUSE_SM == 70
                if (left) {
                    ((MusePair *)(left + size_t(r) * H))[i] = outVal;
                    ((MusePair *)(right + size_t(r) * H))[i] = outVal;
                }
#endif
            }
        }
    }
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
#if FASTMUSE_SM == 70
    bool localHalf = !d.peer && d.gg.target == GGLayout::None && m > 1;
#endif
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
#if FASTMUSE_SM == 70
        if (localHalf)
            rms<true><<<m, 1024, 0, stream>>>(t.hidden, t.x, model.layer[0].pre, nullptr, nullptr);
        else
#endif
            rms<false><<<m, 1024, 0, stream>>>(t.hidden, t.x, model.layer[0].pre, nullptr, nullptr);
    }
    auto finish = [&](float *post, float *next, B *capture = nullptr, B *peerCapture = nullptr) {
#ifdef FASTMUSE_SM75
#if FASTMUSE_SM == 70
        if ((d.sent || (!d.peer && d.gg.target == GGLayout::None)) && next)
            return parallelNorm(d, m, post, next, capture, peerCapture);
#else
        if (d.sent && next) {
            if (m > TuringSmallRows)
                parallelNorm(d, m, post, next, capture, peerCapture);
            else if (capture)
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
#if FASTMUSE_SM == 70
        if (d.sent || (!d.peer && d.gg.target == GGLayout::None))
#else
        if (d.sent)
#endif
            parallelFfn(d, l, m, prefill);
        else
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
#if FASTMUSE_SM == 70
            B *leftX = nullptr, *rightX = nullptr;
            voltaPartnerBuffers(d, leftX, rightX);
            bool halfHead = outputs > 1;
            if (halfHead)
                rms<true><<<outputs, 1024, 0, stream>>>(t.hidden, t.selected, model.norm, t.indices, nullptr,
                                                        nullptr, 0, peerNormBuffer(d), leftX, rightX);
            else
                rms<false><<<outputs, 1024, 0, stream>>>(t.hidden, t.selected, model.norm, t.indices, nullptr,
                                                         nullptr, 0, peerNormBuffer(d), leftX, rightX);
            vocabForkVolta(d, t.selected, peerNormBuffer(d), t.scores, peer.t.scores, outputs, Vocab, halfHead);
            GPU(cudaSetDevice(peer.device));
            greedyHalf<<<outputs, 256, 0, peer.stream>>>(peer.t.scores, reinterpret_cast<Result *>(t.partial),
                                                         Vocab / 2, Vocab / 2, Vocab / 2);
            GPU(cudaSetDevice(d.device));
            greedyHalf<<<outputs, 256, 0, stream>>>(t.scores, t.results, Vocab / 2, Vocab, 0);
            joinPeer(d);
            greedyMerge<<<outputs, 1, 0, stream>>>(t.results, reinterpret_cast<Result *>(t.partial),
                                                   t.softcapTable);
#else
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
#endif
        } else {
#if FASTMUSE_SM == 70
            if (outputs > 1 && d.gg.target == GGLayout::None) {
                rms<true><<<outputs, 1024, 0, stream>>>(t.hidden, t.selected, model.norm, t.indices, nullptr);
                denseHalf(d, t.selected, model.head, t.scores, outputs, Vocab, H, true);
            } else {
                rms<false><<<outputs, 1024, 0, stream>>>(t.hidden, t.selected, model.norm, t.indices, nullptr);
                dense(d, t.selected, model.head, t.scores, outputs, Vocab, H);
            }
#else
            rms<false><<<outputs, 1024, 0, stream>>>(t.hidden, t.selected, model.norm, t.indices, nullptr);
            dense(d, t.selected, model.head, t.scores, outputs, Vocab, H);
#endif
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
