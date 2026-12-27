// One warp owns four positions and their four queries per KV head.
// Both the live block and the circular history are read without repacking.
template <bool Half, int Splits>
__global__ void draftSplit(const B *__restrict__ qkv, const B *__restrict__ cache, const Row *rows, int cap,
                           int width, float *partial) {
    constexpr int KVW = Half ? DraftKV / 2 : DraftKV, Stride = Half ? DraftQKV / 2 : DraftQKV;
    constexpr int Heads = KVW / D, QH = Heads * 4;
    const int groups = (width + 3) / 4;
    const int split = blockIdx.x, head = blockIdx.y, slot = blockIdx.z / groups;
    const int row = (blockIdx.z % groups) * 4;
    const Row a = rows[slot];
    int l = threadIdx.x, g = l / 4, t = l % 4;
    int start = max(0, a.pos + row - Window + 1), end = a.pos + width;
    int tiles = (end - start + 15) / 16;
    int lo = start + 16 * (tiles * split / Splits), hi = start + 16 * (tiles * (split + 1) / Splits);
    const B *block = qkv + size_t(slot) * width * Stride;
    const B *hist = cache + size_t(a.slot) * cap * 2 * KVW;
    auto key = [&](int tok) {
        tok = min(tok, end - 1);
        return (tok < a.pos ? hist + size_t(tok % cap) * (2 * KVW) : block + (tok - a.pos) * Stride + QH * D) +
               head * D;
    };
    // The final two floats pad each split to a float4 boundary.
    auto dst = [&](int i) {
        int r = slot * width + row + i / 4;
        return partial + ((r * QH + head * 4 + (i & 3)) * Splits + split) * (D + 4);
    };
    if (lo >= hi) {
        if (l < 16 && row + l / 4 < width) {
            dst(l)[D] = -INFINITY;
            dst(l)[D + 1] = 0.f;
        }
        return;
    }
    unsigned q[2][16];
    float mx[2] = {-INFINITY, -INFINITY}, den[2] = {};
    // Keep the probabilities and weighted values in FP32. Each lane owns
    // four adjacent value channels for all 16 rows in the warp.
    float4 acc[16]{};
    __shared__ float p[16][18], decay[16];
#pragma unroll
    for (int u = 0; u < 2; u++) {
        const B *v = block + min(width - 1, row + g / 4 + u * 2) * Stride + (head * 4 + (g & 3)) * D;
#pragma unroll
        for (int j = 0; j < 16; j++)
            q[u][j] = __ldg(reinterpret_cast<const unsigned *>(v + j * 8) + t);
    }
#pragma unroll 1
    for (int base = lo; base < hi; base += 16) {
        float4 s[2]{};
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const auto *k = reinterpret_cast<const unsigned *>(key(base + 8 * h + g)) + t;
#pragma unroll
            for (int j = 0; j < 16; j += 2)
                mmaBF16(s[h], q[0][j], q[1][j], q[0][j + 1], q[1][j + 1], __ldg(k + j * 4),
                        __ldg(k + j * 4 + 4));
        }
        __syncwarp();
#pragma unroll
        for (int u = 0; u < 2; u++) {
            int r = g + 8 * u;
            int first = a.pos + row + r / 4 - Window + 1;
            float z[4], best = mx[u];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int tok = base + (j / 2) * 8 + t * 2 + j % 2;
                float x = reinterpret_cast<float *>(&s[j / 2])[2 * u + j % 2];
                z[j] = tok < end && tok >= first ? x * 0.0883883476483f : -INFINITY;
                best = fmaxf(best, z[j]);
            }
            best = fmaxf(best, __shfl_xor_sync(0xffffffff, best, 1));
            best = fmaxf(best, __shfl_xor_sync(0xffffffff, best, 2));
            float scale = __expf(mx[u] - best);
            mx[u] = best;
            float sum = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float w = __expf(z[j] - best);
                p[r][j / 2 * 8 + 2 * t + j % 2] = w;
                sum += w;
            }
            sum += __shfl_xor_sync(0xffffffff, sum, 1);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            den[u] = den[u] * scale + sum;
            if (!t)
                decay[r] = scale;
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 16; i++) {
            auto &v = acc[i];
            float scale = decay[i];
            v.x *= scale;
            v.y *= scale;
            v.z *= scale;
            v.w *= scale;
        }
#pragma unroll 4
        for (int j = 0; j < 16; j++) {
            uint2 bits = __ldg(reinterpret_cast<const uint2 *>(key(base + j) + KVW) + l);
            const B *vec = reinterpret_cast<const B *>(&bits);
            float x = float(vec[0]), y = float(vec[1]), z = float(vec[2]), w = float(vec[3]);
#pragma unroll
            for (int i = 0; i < 16; i++) {
                float f = p[i][j];
                acc[i].x += f * x;
                acc[i].y += f * y;
                acc[i].z += f * z;
                acc[i].w += f * w;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 16; i++) {
        if (row + i / 4 < width) {
            float *o = dst(i) + l * 4;
            *reinterpret_cast<float4 *>(o) = acc[i];
        }
    }
#pragma unroll
    for (int u = 0; u < 2; u++) {
        int i = g + 8 * u;
        if (!t && row + i / 4 < width) {
            dst(i)[D] = mx[u];
            dst(i)[D + 1] = den[u];
        }
    }
}
template <bool Half, int Splits> __global__ void draftReduce(const float *partial, B *out, B *mirror) {
    int h = blockIdx.x, d = threadIdx.x;
    const float *p = partial + h * Splits * (D + 4);
    float peak = -INFINITY;
#pragma unroll
    for (int s = 0; s < Splits; s++)
        peak = fmaxf(peak, p[s * (D + 4) + D]);
    float total = 0, sum = 0;
#pragma unroll
    for (int s = 0; s < Splits; s++) {
        auto *part = p + s * (D + 4);
        if (part[D + 1] > 0.f) {
            float f = __expf(part[D] - peak);
            total += part[d] * f;
            sum += part[D + 1] * f;
        }
    }
    int i = (Half ? h / 16 * 32 + h % 16 : h) * D + d;
    B x = B(total / sum);
    out[i] = x;
    if (Half)
        mirror[i] = x;
}
template <bool Half>
void draftSwa(Device &dev, const B *qkv, const B *cache, const Row *rows, int cap, int width, int m, B *out,
              B *mirror = nullptr) {
    constexpr int Heads = Half ? 16 : 32;
    float *partial = static_cast<float *>(dev.t.blasSpace);
    auto run = [&](auto n) {
        constexpr int S = decltype(n)::value;

        draftSplit<Half, S><<<dim3(S, Heads / 4, m / width * ((width + 3) / 4)), 32, 0, dev.stream>>>(
            qkv, cache, rows, cap, width, partial);
        draftReduce<Half, S><<<m * Heads, D, 0, dev.stream>>>(partial, out, mirror);
    };
    // Reuse the arena after the QKV projection and before the output
    // projection. A verification batch has at most 64 x 8 live rows.
    static_assert(size_t(384) * 32 * 4 * (D + 4) * sizeof(float) <= BlasBytes);
    static_assert(size_t(MaxBatch) * 8 * Heads * 2 * (D + 4) * sizeof(float) <= BlasBytes);
    if (m <= 32)
        run(std::integral_constant<int, 32>{});
    else if (m <= 96)
        run(std::integral_constant<int, 16>{});
    else if (m <= 192)
        run(std::integral_constant<int, 8>{});
    else if (m <= 384)
        run(std::integral_constant<int, 4>{});
    else
        run(std::integral_constant<int, 2>{});
}
