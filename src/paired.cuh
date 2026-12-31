// Two-rank column sharding. The K dimension is never split, so each dot
// product (including the FP8 scale groups) retains its single-rank order.
namespace {
__global__ void seedPair(const uint4 *x, const uint4 *hidden, uint4 *px, uint4 *ph, const Row *rows, Row *other,
                         int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m * (H / 8)) {
        px[i] = x[i];
        ph[i] = hidden[i];
    }
    if (i < m)
        other[i] = rows[i];
}

// Publish only the activated half, not both projections. Quantized inputs
// share the same group-major scales, even for partially filled batches.
template <int Width>
__global__ void sharePacked(const uint4 *src, uint4 *dst, const float *scale, float *remote, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m * (Width / 32)) {
        int idx = i + i / (Width / 32) * (Width / 32);
        dst[idx] = src[idx];
    }
    if (i < m * (Width / 256))
        remote[i] = scale[i];
}
template <int Width> void publish(Device &rank, Device &other, int m, int offset) {
    auto &a = rank.t;
    auto &b = other.t;
    int group = m * (offset / 128);
    sharePacked<Width><<<(m * (Width / 32) + 255) / 256, 256, 0, rank.stream>>>(
        reinterpret_cast<uint4 *>(a.quant + offset), reinterpret_cast<uint4 *>(b.quant + offset),
        a.scales + group, b.scales + group, m);
}

__global__ void gatePair(const B *gu, B *out, B *mirror, int m) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= m * (F / 2))
        return;
    int j = i + i / (F / 2) * (F / 2);
    alignas(8) B v[4];
#pragma unroll
    for (int t = 0; t < 4; ++t)
        v[t] = swiglu(gu, i + t, F / 2);
    *reinterpret_cast<uint2 *>(out + j) = *reinterpret_cast<uint2 *>(v);
    *reinterpret_cast<uint2 *>(mirror + j) = *reinterpret_cast<uint2 *>(v);
}

// Push both norm vectors with the left shard. The previous barrier
// released the peer attention scratch. No persistent norm replica is needed.
__global__ void exchangeOutput(const uint4 *in, uint4 *out, uint4 *remote, int m, const float4 *post,
                               const float4 *next, float4 *norm) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m * (H / 16)) {
        int j = i + i / (H / 16) * (H / 16);
        uint4 v = in[i];
        out[j] = v;
        remote[j] = v;
    }
    if (norm && i < H / 4) {
        norm[i] = post[i];
        if (next)
            norm[H / 4 + i] = next[i];
    }
}

Matrix shard(Matrix w, bool right) {
    return {right ? w.other : w.w, right ? w.otherScales : w.s, w.n / 2, w.k};
}
} // namespace

void shareGate(Device &r, Device &other, int m, bool right, int first) {
    int offset = first * F + (right ? F / 2 : 0);
    gatePair<<<(m * (F / 2) + 1023) / 1024, 256, 0, r.stream>>>(r.t.gateup, r.t.mid + offset,
                                                                other.t.mid + offset, m);
}

void beginPair(Device &d, int m) {
    auto &peer = *d.peer;
    seedPair<<<(m * (H / 8) + 255) / 256, 256, 0, d.stream>>>(
        reinterpret_cast<uint4 *>(d.t.x), reinterpret_cast<uint4 *>(d.t.hidden),
        reinterpret_cast<uint4 *>(peer.t.x), reinterpret_cast<uint4 *>(peer.t.hidden), d.t.row, peer.t.row, m);
    forkPeer(d);
    GPU(cudaSetDevice(d.device));
}

void pairedBlock(Device &d, int layer, int m, bool ffn, AttentionBatch batch, const float *post,
                 const float *next) {
    auto &peer = *d.peer;
    auto &l = d.model.layer[layer];
    static_assert(Packed / 2 >= H / 2 && Packed >= DraftQKV);
#ifdef FASTMUSE_SM75
    constexpr bool verify = false, packed = false;
#else
    const bool verify = shortVerification(d, m, batch);
    const bool packed = !verify && packActivation(d, m, batch.decode);
#endif
#if FASTMUSE_SM == 75
    const bool a8Gate =
        ffn && ggCanDown75(d, shard(l.down, false), m) && ggCanDown75(peer, shard(l.down, true), m);
    const bool fused = d.fqTarget && !batch.decode && m > 64;
#endif
    auto first = [&](Device &r, Device &other, bool right) {
        auto &a = r.t;
        auto w = shard(ffn ? l.gateup : l.qkv, right);
        const int offset = right ? (ffn ? F : Q) / 2 : 0;
        int done = 0;
#if FASTMUSE_SM == 75
        if (ffn && ggProduct75(r, w, m, other.t.mid, offset, a8Gate))
            return;
        if (ffn && fused) {
            done = fqPaired(r, w, a.x, a.mid + offset, other.t.mid + offset, m);
            if (done == m)
                return;
        }
#endif
        // Keep the input separate from the peer's outgoing attention/FFN
        // data. A fast shard may finish before its sibling has read X.
        auto *quant = a.quant;
        auto *scales = a.scales;
        if (packed) {
            a.quant = reinterpret_cast<uint8_t *>(a.proj);
            a.scales = reinterpret_cast<float *>(a.quant + m * H);
        }
        launchProjection(r, w, a.x + done * w.k, ffn ? a.gateup : a.packed, m - done, !batch.decode, 0, verify);
        if (packed) {
            a.quant = quant + offset;
            a.scales = scales + m * (offset / 128);
        }
        if (ffn) {
#if FASTMUSE_SM == 75
            if (a8Gate) {
                ggGate75(r, m, other.t.mid, offset);
                return;
            }
#endif
            if (packed)
                groupQuant<true, true>
                    <<<(m * (F / 2) + 511) / 512, 128, 0, r.stream>>>(a.gateup, a.quant, a.scales, m, F / 2);
            else
                shareGate(r, other, m - done, right, done);
        } else {
#if FASTMUSE_SM == 70
            attendShard(r, r.model.layer[layer], m, localLayer(layer), a.attention + offset,
                        other.t.attention + offset, nullptr);
#else
            attendShard(r, r.model.layer[layer], m, localLayer(layer), a.attention + offset,
                        other.t.attention + offset, batch);
#endif
        }
        if (packed) {
            a.quant = quant;
            a.scales = scales;
            if (ffn)
                publish<F>(r, other, m, offset);
            else
                publish<Q>(r, other, m, offset);
        }
    };
    GPU(cudaSetDevice(peer.device));
    first(peer, d, true);
    GPU(cudaSetDevice(d.device));
    first(d, peer, false);
    exchangeBarrier(d);
    auto second = [&](Device &r, Device &other, bool right) {
        auto &a = r.t;
        auto *in = packed ? nullptr : (ffn ? a.mid : a.attention);
        auto w = shard(ffn ? l.down : l.o, right);
        const int offset = right ? H / 2 : 0;
        int done = 0;
#if FASTMUSE_SM == 75
        if (fused)
            done = fqPaired(r, w, in, a.proj + offset, other.t.proj + offset, m);
        else if (a8Gate) {
            ggDown75(r, w, m, a.proj + offset, other.t.proj + offset);
            done = m;
        } else if (r.gg.target == GGLayout::Native && m >= GgPanelMin) {
            auto part = r.gg.parts.find(w.w);
            if (part != r.gg.parts.end() && part->second.mma && part->second.rows == w.n &&
                ggPanel75(r, part->second.type, static_cast<const uint8_t *>(part->first),
                          gguf::rowBytes(part->second.type, w.k), in, a.proj + offset, m, w.n, w.k, H,
                          other.t.proj + offset))
                done = m;
        }
#endif
        int tail = m - done;
        if (tail)
            launchProjection(r, w, done ? in + done * w.k : in, a.packed, tail, !batch.decode, 0, verify);
        // After a fused write, only the left rank has norm parameters to
        // publish. The barrier below also covers any unfused tail.
        if (!tail && (right || !next))
            return;
        int start = tail ? done * H + offset : 0;
        int n = right ? tail * (H / 16) : std::max(tail * (H / 16), H / 4);
        exchangeOutput<<<(n + 255) / 256, 256, 0, r.stream>>>(
            reinterpret_cast<uint4 *>(a.packed), reinterpret_cast<uint4 *>(a.proj + start),
            reinterpret_cast<uint4 *>(other.t.proj + start), tail, reinterpret_cast<const float4 *>(post),
            reinterpret_cast<const float4 *>(next),
            right ? nullptr : reinterpret_cast<float4 *>(other.t.partial));
    };
    GPU(cudaSetDevice(peer.device));
    second(peer, d, true);
    GPU(cudaSetDevice(d.device));
    second(d, peer, false);
    exchangeBarrier(d);
}

#if FASTMUSE_SM >= 80
// Pre-record exactly the pointer bindings used in the paired panel path.
void warmPair(Device &d, int m, bool prefill) {
    auto &l = d.model.layer[0];
    auto warm = [&](Device &r, bool right) {
        auto &a = r.t;
        launchProjection(r, shard(l.qkv, right), a.x, a.packed, m, prefill);
        launchProjection(r, shard(l.o, right), a.attention, a.packed, m, prefill);
        launchProjection(r, shard(l.gateup, right), a.x, a.gateup, m, prefill);
        launchProjection(r, shard(l.down, right), a.mid, a.packed, m, prefill);
    };
    forkPeer(d);
    warm(*d.peer, true);
    GPU(cudaSetDevice(d.device));
    warm(d, false);
    joinPeer(d);
}
#endif
