#include "core.h"
namespace fastmuse {
#include "norm.cuh"
__global__ void rms(const B *in, B *out, const float *w, const int *indices, const Row *rows,
                    const B *features = nullptr, int limit = 0) {
    const int r = blockIdx.x, base = indices ? indices[r] : rows ? rows[r].id : r;
    __shared__ float partial[32];
    const auto *src = (const MusePair *)(in + size_t(base) * H);
    auto *dst = (MusePair *)(out + size_t(r) * H);
    if (rows && rows[r].feature >= 0)
        src = (const MusePair *)(features + (size_t(rows[r].slot) * limit + rows[r].feature) * H);
    float2 x[4];
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int i = j * 1024 + threadIdx.x;
        if (i < H / 2) {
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
            dst[i] = __floats2bfloat162_rn(x[j].x * s * f.x, x[j].y * s * f.y);
        }
    }
}
__global__ void greedy(const B *input, Result *result) {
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
        result[blockIdx.x] = {v.token, softcap(v.score)};
}
void target(Device &d, int m, int outputs) {
    auto &t = d.t;
    auto &model = d.model;
    auto stream = d.stream;
    rms<<<m, 1024, 0, stream>>>(model.embed, t.hidden, nullptr, nullptr, t.row, d.vision.features,
                                d.vision.limit);
    rms<<<m, 1024, 0, stream>>>(t.hidden, t.x, model.layer[0].pre, nullptr, nullptr);
    auto finish = [&](float *post, float *next) {
        MusePostNormResidualKernel<<<m, 1024, 0, stream>>>((MusePair *)t.proj, (MusePair *)t.hidden,
                                                           (float2 *)post, (float2 *)next, (MusePair *)t.x,
                                                           1.e-8f, 1.e-5f);
    };
    for (int i = 0; i < L; i++) {
        auto &l = model.layer[i];
        project(d, l.qkv, t.x, t.packed, m);
        attend(d, l, m, localLayer(i));
#ifdef FASTMUSE_SM75
        bool packed = false;
#else
        bool packed = m >= 8 && !d.peer;
#endif
        project(d, l.o, packed ? nullptr : t.attention, t.proj, m);
        finish(l.post, l.ff);
        project(d, l.gateup, t.x, t.gateup, m);
        activate(d, m, packed);
        project(d, l.down, packed ? nullptr : t.mid, t.proj, m);
        finish(l.out, i + 1 < L ? model.layer[i + 1].pre : nullptr);
        // Capture the unnormalised residual after layers 1, 13, 25, 37 and 49.
        if (d.draft.fc && i % 12 == 1) {
            GPU(cudaMemcpy2DAsync(d.draft.features + (i / 12) * H, DraftLayers * H * sizeof(B), t.hidden,
                                  H * sizeof(B), H * sizeof(B), m, cudaMemcpyDeviceToDevice, stream));
        }
    }
    if (outputs) {
        rms<<<outputs, 1024, 0, stream>>>(t.hidden, t.selected, model.norm, t.indices, nullptr);
        dense(d, t.selected, model.head, t.scores, outputs, Vocab, H);
        greedy<<<outputs, 256, 0, stream>>>(t.scores, t.results);
    }
    if (d.draft.fc)
        appendDraft(d, m);
    GPU(cudaPeekAtLastError());
}
} // namespace fastmuse
