// Draft layers retain the original BF16 reductions. The small convolution
// coefficients and the candidate selector stay on the primary stream.
template <bool Right> __global__ void writeDraftShard(const uint4 *input, uint4 *output, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m * (H / 16))
        output[i + (i / (H / 16) + int(Right)) * (H / 16)] = input[i];
}

static void draftOutput(Device &d, B *left, B *right, B *w, B *otherW, int m, int k) {
    auto &p = *d.peer;
    int blocks = (m * (H / 16) + 255) / 256;
    auto *out = reinterpret_cast<uint4 *>(d.t.proj);
    GPU(cudaSetDevice(p.device));
    dense(p, right, otherW, p.t.packed, m, H / 2, k);
    writeDraftShard<true><<<blocks, 256, 0, p.stream>>>(reinterpret_cast<uint4 *>(p.t.packed), out, m);
    GPU(cudaSetDevice(d.device));
    dense(d, left, w, d.t.packed, m, H / 2, k);
    writeDraftShard<false><<<blocks, 256, 0, d.stream>>>(reinterpret_cast<uint4 *>(d.t.packed), out, m);
    joinPeer(d);
}

static void appendPair(Device &d, int m, bool warm, int first = 0) {
    auto &p = *d.peer;
    auto &w = d.draft;
    forkPeer(d);
    const size_t offset = size_t(first) * DraftLayers * H;
    draftOutput(d, w.features + offset, p.draft.features + offset, w.fc, w.otherFc, m, H * DraftLayers);
    if (!warm)
        normalize<><<<m, 512, 0, d.stream>>>(d.t.proj, w.hiddenNorm, d.t.x, 0, p.t.x);
    auto run = [&](Device &r, bool right) {
        for (int i = 0; i < DraftLayers; ++i) {
            auto &l = w.layers[i];
            dense(r, r.t.x, right ? l.otherKv() : l.kv(), r.t.packed, m, DraftKV, H);
            if (!warm)
                positions<true, true><<<dim3(m, 2), 128, 0, r.stream>>>(
                    r.t.packed, nullptr, l.knorm, r.draft.layers[i].cache, r.t.row + first, w.capacity, 1);
        }
    };
    forkPeer(d);
    run(p, true);
    GPU(cudaSetDevice(d.device));
    run(d, false);
    joinPeer(d);
}

static void draftBlock(Device &d, int index, int m, int width, bool ffn) {
    auto &p = *d.peer;
    auto &w = d.draft;
    auto &l = w.layers[index];
    auto run = [&](Device &r, Device &other, bool right) {
        auto &a = r.t;
        if (ffn) {
            dense(r, a.proj, right ? l.otherGate : l.gateup, a.gateup, m, F, H);
            if (width)
                shareGate(r, other, m, right);
        } else {
            dense(r, a.proj, right ? l.otherQkv : l.qkv, a.packed, m, DraftQKV / 2, H);
            if (!width)
                return;
            positions<false, true><<<dim3(m, 6), 128, 0, r.stream>>>(a.packed, l.qnorm, l.knorm, nullptr,
                                                                     w.anchors, w.capacity, width);
            int offset = right ? Q / 2 : 0;
            draftAttention(r, a.packed, r.draft.layers[index].cache, w.anchors, w.capacity, width, m,
                           a.attention + offset, other.t.attention + offset);
        }
    };
    forkPeer(d);
    run(p, d, true);
    GPU(cudaSetDevice(d.device));
    run(d, p, false);
    exchangeBarrier(d);
    if (ffn)
        draftOutput(d, d.t.mid, p.t.mid, l.down, l.otherDown, m, F);
    else
        draftOutput(d, d.t.attention, p.t.attention, l.o, l.otherO, m, Q);
}
