#include "device.cuh"
#include "q8.cuh"
namespace fastmuse {
#include "norm.cuh"
#if FASTMUSE_SM == 70
template <bool Half = false, bool Q8 = false>
__global__ void rms(const B *in, void *out, const float *w, const int *indices, const Row *rows,
                    const B *features = nullptr, int limit = 0, B *mirror = nullptr
                    ,
                    B *left = nullptr, B *right = nullptr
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
                if (mirror)
                    reinterpret_cast<__half2 *>(mirror + size_t(r) * H)[i] = h;
                if (left) {
                    reinterpret_cast<__half2 *>(left + size_t(r) * H)[i] = h;
                    reinterpret_cast<__half2 *>(right + size_t(r) * H)[i] = h;
                }
            } else {
                dst[i] = outVal;
                if (mirror)
                    ((MusePair *)(mirror + size_t(r) * H))[i] = outVal;
                if (left) {
                    ((MusePair *)(left + size_t(r) * H))[i] = outVal;
                    ((MusePair *)(right + size_t(r) * H))[i] = outVal;
                }
            }
        }
    }
}
#else
#ifdef FASTMUSE_SM75
// Fuse initial NVFP4 embedding unit-RMSNorm + Layer 0 pre-RMSNorm + peer Row copy.
__global__ __launch_bounds__(1024) void embedNorm2(B *__restrict__ hidden, B *__restrict__ peerHidden,
                                                   B *__restrict__ x, B *__restrict__ peerX,
                                                   const float *__restrict__ pre,
                                                   const Row *__restrict__ srcRow, Row *__restrict__ peerRow,
                                                   int m) {
    constexpr int pairs = H / 2;
    const int r = blockIdx.x, tid = threadIdx.x;
    if (r == 0 && tid < m)
        peerRow[tid] = srcRow[tid];
    const bool has3 = tid < (pairs - 3072);
    const size_t offset = size_t(r) * pairs;
    __shared__ float partial[2][32];
    auto *hPtr = reinterpret_cast<MusePair *>(hidden) + offset;
    auto *phPtr = reinterpret_cast<MusePair *>(peerHidden) + offset;
    float2 vf[4];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        vf[j] = bf162ToFloat2Fast(hPtr[tid + j * 1024]);
        sum += vf[j].x * vf[j].x + vf[j].y * vf[j].y;
    }
    if (has3) {
        vf[3] = bf162ToFloat2Fast(hPtr[tid + 3072]);
        sum += vf[3].x * vf[3].x + vf[3].y * vf[3].y;
    }
    float s0 = MuseRmsScale(sum, 1.e-5f, partial[0]);
    sum = 0.f;
    float2 pw[4];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        int i = tid + j * 1024;
        MusePair h = floats2Bf162RnFast(vf[j].x * s0, vf[j].y * s0);
        hPtr[i] = h;
        phPtr[i] = h;
        vf[j] = bf162ToFloat2Fast(h);
        sum += vf[j].x * vf[j].x + vf[j].y * vf[j].y;
        pw[j] = __ldg(reinterpret_cast<const float2 *>(pre) + i);
    }
    if (has3) {
        int i = tid + 3072;
        MusePair h = floats2Bf162RnFast(vf[3].x * s0, vf[3].y * s0);
        hPtr[i] = h;
        phPtr[i] = h;
        vf[3] = bf162ToFloat2Fast(h);
        sum += vf[3].x * vf[3].x + vf[3].y * vf[3].y;
        pw[3] = __ldg(reinterpret_cast<const float2 *>(pre) + i);
    }
    float s1 = MuseRmsScale(sum, 1.e-5f, partial[1]);
    auto *xPtr = reinterpret_cast<__half2 *>(x) + offset;
    auto *pxPtr = reinterpret_cast<__half2 *>(peerX) + offset;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        int i = tid + j * 1024;
        MusePair y = floats2Bf162RnFast(vf[j].x * s1 * pw[j].x, vf[j].y * s1 * pw[j].y);
        __half2 h2 = __float22half2_rn(bf162ToFloat2Fast(y));
        xPtr[i] = h2;
        pxPtr[i] = h2;
    }
    if (has3) {
        int i = tid + 3072;
        MusePair y = floats2Bf162RnFast(vf[3].x * s1 * pw[3].x, vf[3].y * s1 * pw[3].y);
        __half2 h2 = __float22half2_rn(bf162ToFloat2Fast(y));
        xPtr[i] = h2;
        pxPtr[i] = h2;
    }
}
#endif
template <bool Half = false, bool Q8 = false, bool Q8Out = false, bool PackHalf = false>
__global__ void rms(const B *in, void *out, const float *w, const int *indices, const Row *rows,
                    const B *features = nullptr, int limit = 0, B *mirror = nullptr, int m = 0,
                    const B *otherEmbed = nullptr) {
    const int r = blockIdx.x, base = indices ? indices[r] : rows ? rows[r].id : r;
    __shared__ float partial[32];
#ifdef FASTMUSE_SM75
    __shared__ __align__(16) __half2 q8Buf[Q8Out ? H / 2 : 1];
#endif
    const auto *src = Q8 ? nullptr : reinterpret_cast<const MusePair *>(embeddingRow(in, otherEmbed, base));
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
            if constexpr (Half) {
                __half2 h2 = __float22half2_rn(__bfloat1622float2(outVal));
                reinterpret_cast<__half2 *>(dst)[i] = h2;
                if (mirror)
                    reinterpret_cast<__half2 *>(mirror + size_t(r) * H)[i] = h2;
            } else {
                dst[i] = outVal;
                if (mirror)
                    ((MusePair *)(mirror + size_t(r) * H))[i] = outVal;
            }
        }
    }
#ifdef FASTMUSE_SM75
    if constexpr (Q8Out) {
        __syncthreads();
        storeQ8RowFromSmem(q8Buf, reinterpret_cast<Q8Tile *>(out), r, m);
    }
#endif
}
#endif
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
__global__ __launch_bounds__(256) void greedyHalf(const B *__restrict__ input, Result *__restrict__ result,
                                                  int cols, int stride, int offset) {
    const int r = blockIdx.x, tid = threadIdx.x;
    const B *row = input + size_t(r) * stride;
    float best = -INFINITY;
    int bestIdx = -1;
    const int nVec = cols >> 3;
    for (int v = tid; v < nVec; v += 256) {
        uint4 raw = __ldg(reinterpret_cast<const uint4 *>(row + v * 8));
        const unsigned *p = reinterpret_cast<const unsigned *>(&raw);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float2 f = bf162ToFloat2Fast(p[e]);
            int idx = v * 8 + e * 2;
            if (f.x > best) {
                best = f.x;
                bestIdx = idx;
            }
            if (f.y > best) {
                best = f.y;
                bestIdx = idx + 1;
            }
        }
    }
    for (int i = nVec * 8 + tid; i < cols; i += 256) {
        float f = bf16ToFloatFast(__bfloat16_as_ushort(row[i]));
        if (f > best) {
            best = f;
            bestIdx = i;
        }
    }
    __shared__ float sVal[8];
    __shared__ int sIdx[8];
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best, d);
        int oi = __shfl_down_sync(0xffffffffu, bestIdx, d);
        if (ov > best || (ov == best && oi < bestIdx)) {
            best = ov;
            bestIdx = oi;
        }
    }
    if ((tid & 31) == 0) {
        sVal[tid >> 5] = best;
        sIdx[tid >> 5] = bestIdx;
    }
    __syncthreads();
    if (tid < 8) {
        best = sVal[tid];
        bestIdx = sIdx[tid];
#pragma unroll
        for (int d = 4; d; d >>= 1) {
            float ov = __shfl_down_sync(0xffu, best, d);
            int oi = __shfl_down_sync(0xffu, bestIdx, d);
            if (ov > best || (ov == best && oi < bestIdx)) {
                best = ov;
                bestIdx = oi;
            }
        }
        if (tid == 0)
            result[r] = {offset + bestIdx, best};
    }
}
__global__ void greedyMerge(Result *dst, const Result *other, const float *table) {
    int r = blockIdx.x;
    auto a = dst[r], b = other[r];
    auto v = (b.score > a.score || (b.score == a.score && b.token < a.token)) ? b : a;
    dst[r] = {v.token, table ? table[__bfloat16_as_ushort(B(v.score))] : softcap(v.score)};
}
__global__ void copySelected(const uint4 *x, uint4 *dst, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = x[i];
}

// Keep logits compact on their owning device. Only the winning token or
// the shortlist crosses PCIe unless a caller explicitly requests logits.
void pairedVocab(Device &d, int rows, bool draft) {
    auto &peer = *d.peer;
    constexpr int cols = Vocab / 2;
    auto *other = reinterpret_cast<Result *>(d.t.partial);
    forkPeer(d);
    int count = rows * (H / 8);
    copySelected<<<(count + 255) / 256, 256, 0, peer.stream>>>(
        reinterpret_cast<uint4 *>(d.t.selected), reinterpret_cast<uint4 *>(peer.t.selected), count);
    auto projectHead = [&](Device &r, B *weight, int stride) {
        if (r.fqTarget)
            fqLinear(r, r.t.selected, weight, r.t.scores, rows, cols, H, stride);
#if FASTMUSE_SM == 75
        else if (r.gg.target == GGLayout::Native)
            require(ggLinear(r, weight, r.t.selected, r.t.scores, rows, cols, H, {stride}),
                    "Missing GGUF vocabulary head");
#endif
        else
            dense(r, r.t.selected, weight, r.t.scores, rows, cols, H);
    };
    projectHead(peer, d.model.otherHead, cols);
    if (!draft)
        greedyHalf<<<rows, 256, 0, peer.stream>>>(peer.t.scores, other, cols, cols, cols);
    GPU(cudaSetDevice(d.device));
    projectHead(d, d.model.head, ShardStride);
    if (!draft)
        greedyHalf<<<rows, 256, 0, d.stream>>>(d.t.scores, d.t.results, cols, ShardStride, 0);
    joinPeer(d);
    if (!draft)
        greedyMerge<<<rows, 1, 0, d.stream>>>(
            d.t.results, other, FASTMUSE_SM >= 80 ? nullptr : d.t.softcapTable);
}
void target(Device &d, int m, int outputs, AttentionBatch batch, bool forcePrefill) {
    auto &t = d.t;
    auto &model = d.model;
    const bool prefill = forcePrefill || m > outputs;
    batch.decode = !prefill;
    auto stream = d.stream;
    auto embedding = [&](Device &rank, B *dst) {
        if (d.fqTarget) {
            fqEmbed(rank, d, rank.t.row, dst, m);
            rms<false><<<m, 1024, 0, rank.stream>>>(dst, dst, nullptr, nullptr, nullptr);
            return;
        }
        if (d.gg.target == GGLayout::Native) {
            ggEmbed(d, rank.t.row, dst, m);
            rms<false><<<m, 1024, 0, rank.stream>>>(dst, dst, nullptr, nullptr, nullptr);
            return;
        }
#if FASTMUSE_SM == 70
        if (d.nvTarget) {
            nvfp4EmbedRms(rank, d.model.embed4, dst, rank.t.row, m, d.vision.features, d.vision.limit);
            return;
        }
        if (d.gg.target == GGLayout::Q8Tiles) {
            rms<false, true><<<m, 1024, 0, rank.stream>>>(model.embed, dst, nullptr, nullptr, rank.t.row,
                                                          d.vision.features, d.vision.limit);
            return;
        }
        rms<false><<<m, 1024, 0, rank.stream>>>(model.embed, dst, nullptr, nullptr, rank.t.row,
                                                d.vision.features, d.vision.limit);
    };
    bool localHalf = !d.peer && !d.fqTarget && d.gg.target == GGLayout::None && m > 1;
    if (d.sent && !d.fqTarget && m > TuringSmallRows) {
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
    {
        embedding(d, t.hidden);
        if (localHalf)
            rms<true><<<m, 1024, 0, stream>>>(t.hidden, t.x, model.layer[0].pre, nullptr, nullptr);
        else
            rms<false><<<m, 1024, 0, stream>>>(t.hidden, t.x, model.layer[0].pre, nullptr, nullptr);
    }
#else
        if (d.nvTarget) {
            nvEmbedding(rank, d, rank.t.row, dst, m);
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
                                                d.vision.features, d.vision.limit, nullptr, 0, model.otherEmbed);
    };
#ifdef FASTMUSE_SM75
    if (d.sent && (d.nvTarget || blockFp8(d)) && m <= turingRowLimit(d)) {
        auto &peer = *d.peer;
        if (d.nvTarget) {
            nvEmbedding(d, d, t.row, t.hidden, m);
            embedNorm2<<<m, 1024, 0, stream>>>(t.hidden, peer.t.hidden, t.x, peerNormBuffer(d),
                                               model.layer[0].pre, t.row, peer.t.row, m);
        } else {
            embedding(d, t.hidden);
            rms<true><<<m, 1024, 0, stream>>>(t.hidden, t.x, model.layer[0].pre, nullptr, nullptr, nullptr, 0,
                                              peerNormBuffer(d));
            copyRowsToPeer(d, m);
            copyPeerBytes(d, t.hidden, peer.t.hidden, m * H / 8);
        }
        forkPeer(d);
        GPU(cudaSetDevice(d.device));
    } else if (d.sent && !pairedTarget(d) && m > turingRowLimit(d)) {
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
        else if (d.nvTarget)
            rms<true><<<m, 1024, 0, stream>>>(t.hidden, t.x, model.layer[0].pre, nullptr, nullptr);
        else
#endif
            rms<false><<<m, 1024, 0, stream>>>(t.hidden, t.x, model.layer[0].pre, nullptr, nullptr);
    }
#endif
    if (pairedTarget(d))
        beginPair(d, m);
    auto finish = [&](float *post, float *next, B *capture = nullptr, B *peerCapture = nullptr) {
        if (pairedTarget(d) && next) {
            auto &r = *d.peer;
            auto &a = r.t;
            GPU(cudaSetDevice(r.device));
            if (capture)
                MusePostNormResidualKernel<false, false, true><<<m, 1024, 0, r.stream>>>(
                    (MusePair *)a.proj, (MusePair *)a.hidden, (float2 *)a.partial, (float2 *)(a.partial + H),
                    (MusePair *)a.x, 1.e-8f, 1.e-5f, nullptr, (MusePair *)peerCapture, DraftLayers * (H / 2));
            else
                MusePostNormResidualKernel<>
                    <<<m, 1024, 0, r.stream>>>((MusePair *)a.proj, (MusePair *)a.hidden, (float2 *)a.partial,
                                               (float2 *)(a.partial + H), (MusePair *)a.x, 1.e-8f, 1.e-5f);
            GPU(cudaSetDevice(d.device));
        }
#if FASTMUSE_SM == 70
        if (!d.fqTarget && (d.sent || (!d.peer && d.gg.target == GGLayout::None)) && next)
            return parallelNorm(d, m, post, next, capture, peerCapture);
#elif defined(FASTMUSE_SM75)
        if (d.sent && !pairedTarget(d) && next) {
            if (m > turingRowLimit(d) || d.nvTarget || blockFp8(d))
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
                MusePostNormResidualKernel<false, true, false><<<m, 1024, 0, stream>>>(
                    (MusePair *)t.proj, (MusePair *)t.hidden, (float2 *)post, (float2 *)next, (MusePair *)t.x,
                    1.e-8f, 1.e-5f, (MusePair *)d.peer->t.hidden);
            return;
        }
        if (d.nvTarget && next) {
            if (capture)
                MusePostNormResidualKernel<true, false, true><<<m, 1024, 0, stream>>>(
                    (MusePair *)t.proj, (MusePair *)t.hidden, (float2 *)post, (float2 *)next, (MusePair *)t.x,
                    1.e-8f, 1.e-5f, nullptr, (MusePair *)capture, DraftLayers * (H / 2));
            else
                MusePostNormResidualKernel<true, false, false>
                    <<<m, 1024, 0, stream>>>((MusePair *)t.proj, (MusePair *)t.hidden, (float2 *)post,
                                             (float2 *)next, (MusePair *)t.x, 1.e-8f, 1.e-5f);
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
#if FASTMUSE_SM == 70
    // The final Volta Down joins on rank zero without a peer norm exchange.
    constexpr bool fuseFinalNorm = false;
#elif defined(FASTMUSE_SM75)
    // A full selection is in row order, so the last residual can feed the head directly.
    const bool fuseFinalNorm = d.nvTarget && outputs == m && (!d.sent || m <= turingRowLimit(d));
#endif
    for (int i = 0; i < L; i++) {
        auto &l = model.layer[i];
#ifdef FASTMUSE_SM75
        bool packed = false;
        float *nextNorm = (i + 1 < L) ? model.layer[i + 1].pre : (fuseFinalNorm ? model.norm : nullptr);
#else
        bool packed = packActivation(d, m, batch.decode);
#endif
        if (pairedTarget(d))
            pairedBlock(d, i, m, false, batch, l.post, l.ff);
#ifdef FASTMUSE_SM75
        else if (d.sent)
#if FASTMUSE_SM == 70
            parallelAttention(d, i, m, prefill);
#else
            parallelAttention(d, i, m, prefill, batch);
#endif
#endif
        else {
            project(d, l.qkv, t.x, t.packed, m, prefill);
            attend(d, l, m, localLayer(i), batch);
            project(d, l.o, packed ? nullptr : t.attention, t.proj, m, prefill);
        }
        finish(l.post, l.ff);
        if (pairedTarget(d))
            pairedBlock(d, i, m, true, batch, l.out, i + 1 < L ? model.layer[i + 1].pre : nullptr);
#if FASTMUSE_SM == 70
        else if (d.sent || (!d.peer && !d.fqTarget && d.gg.target == GGLayout::None))
            parallelFfn(d, l, m, prefill);
#elif defined(FASTMUSE_SM75)
        else if (d.sent)
            parallelFfn(d, l, m, prefill, nextNorm);
        else if (!d.peer && ggProduct75(d, l.gateup, m, nullptr, 0, false)) {
            project(d, l.down, t.mid, t.proj, m, prefill);
        } else if (!d.peer && ggCanDown75(d, l.down, m)) {
            if (!ggProduct75(d, l.gateup, m, nullptr, 0, true)) {
                project(d, l.gateup, t.x, t.gateup, m, prefill);
                ggGate75(d, m, nullptr, 0);
            }
            ggDown75(d, l.down, m, t.proj, nullptr);
        } else if (d.nvTarget && !d.peer) {
            nvProject(d, t.x, l.gateup.w, t.mid, m, 2 * F, H, F, nullptr, true, true);
            project(d, l.down, t.mid, t.proj, m, prefill);
        }
#endif
        else if (FASTMUSE_SM >= 75 && d.fqTarget && !d.peer && m > 64) {
            fqLinear(d, t.x, l.gateup.w, t.mid, m, 2 * F, H, F);
            project(d, l.down, t.mid, t.proj, m, prefill);
        } else {
            project(d, l.gateup, t.x, t.gateup, m, prefill);
            activate(d, m, packed);
            project(d, l.down, packed ? nullptr : t.mid, t.proj, m, prefill);
        }
        // Capture the unnormalised residual after layers 1, 13, 25, 37 and 49.
        B *capture = (d.draft.loaded() && i % 12 == 1) ? d.draft.features + (i / 12) * H : nullptr;
        B *peerCapture = (capture && d.sent) ? d.peer->draft.features + (i / 12) * H : nullptr;
#ifdef FASTMUSE_SM75
        finish(l.out, nextNorm, capture, peerCapture);
#else
        finish(l.out, i + 1 < L ? model.layer[i + 1].pre : nullptr, capture, peerCapture);
#endif
    }
    if (outputs && pairedTarget(d)) {
        rms<false><<<outputs, 1024, 0, stream>>>(t.hidden, t.selected, model.norm, t.indices, nullptr);
        pairedVocab(d, outputs, false);
    } else if (outputs) {
#if FASTMUSE_SM == 70
        if (d.sent) {
            auto &peer = *d.peer;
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
        } else {
            const bool halfHead = outputs > 1 && !d.fqTarget && d.gg.target == GGLayout::None;
            if (halfHead)
                rms<true><<<outputs, 1024, 0, stream>>>(t.hidden, t.selected, model.norm, t.indices, nullptr);
            else
                rms<false><<<outputs, 1024, 0, stream>>>(t.hidden, t.selected, model.norm, t.indices, nullptr);
            if (d.nvTarget)
                vocabNVFP4Single(d, t.selected, t.scores, outputs, halfHead);
            else if (halfHead)
                denseHalf(d, t.selected, model.head, t.scores, outputs, Vocab, H, true);
            else
                dense(d, t.selected, model.head, t.scores, outputs, Vocab, H);
            greedy<<<outputs, 256, 0, stream>>>(t.scores, t.results, t.softcapTable);
        }
#elif defined(FASTMUSE_SM75)
        if (d.sent) {
            auto &peer = *d.peer;
            if (!fuseFinalNorm) {
                if (d.nvTarget)
                    rms<true><<<outputs, 1024, 0, stream>>>(t.hidden, t.selected, model.norm, t.indices,
                                                            nullptr, nullptr, 0, peerNormBuffer(d));
                else
                    rms<false><<<outputs, 1024, 0, stream>>>(t.hidden, t.selected, model.norm, t.indices,
                                                             nullptr, nullptr, 0, peerNormBuffer(d));
                forkPeer(d);
            } else {
                GPU(cudaSetDevice(peer.device));
            }
            auto *peerGreedy = reinterpret_cast<Result *>(t.partial);
            vocabLinear(peer, peerNormBuffer(d), model.otherHead, peer.t.scores, outputs, Vocab / 2,
                        d.nvTarget);
            greedyHalf<<<outputs, 256, 0, peer.stream>>>(peer.t.scores, peerGreedy, Vocab / 2, Vocab / 2,
                                                         Vocab / 2);
            GPU(cudaSetDevice(d.device));
            vocabLinear(d, fuseFinalNorm ? t.x : t.selected, model.head, t.scores, outputs, Vocab, d.nvTarget);
            greedyHalf<<<outputs, 256, 0, stream>>>(t.scores, t.results, Vocab / 2, Vocab, 0);
            joinPeer(d);
            greedyMerge<<<outputs, 1, 0, stream>>>(t.results, peerGreedy, t.softcapTable);
        } else {
            if (d.nvTarget) {
                if (!fuseFinalNorm)
                    rms<true>
                        <<<outputs, 1024, 0, stream>>>(t.hidden, t.selected, model.norm, t.indices, nullptr);
                nvProject(d, fuseFinalNorm ? t.x : t.selected, model.head, t.scores, outputs, Vocab, H, Vocab,
                          nullptr, false, true);
            } else {
                rms<false><<<outputs, 1024, 0, stream>>>(t.hidden, t.selected, model.norm, t.indices, nullptr);
                dense(d, t.selected, model.head, t.scores, outputs, Vocab, H);
            }
            greedy<<<outputs, 256, 0, stream>>>(t.scores, t.results, t.softcapTable);
        }
#else
        rms<false><<<outputs, 1024, 0, stream>>>(t.hidden, t.selected, model.norm, t.indices, nullptr);
        dense(d, t.selected, model.head, t.scores, outputs, Vocab, H);
        greedy<<<outputs, 256, 0, stream>>>(t.scores, t.results, nullptr);
#endif
    }
    if (d.draft.loaded())
        draftSpans(m, batch.ends, batch.trimDraft ? batch.runs : 0,
                   [&](int first, int count) { appendDraft(d, count, first, prefill); });
    GPU(cudaPeekAtLastError());
}
} // namespace fastmuse
