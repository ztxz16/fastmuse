// SM75 W8A8: symmetric per-token inputs and per-output-channel weights.
// Both dispatches read one checkpoint copy in 16-row x 64-byte tiles.
namespace {
__device__ __forceinline__ float warpMax8(float v) {
#pragma unroll
    for (int i = 16; i; i >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, i));
    return v;
}
template <int K, bool Tiled> __global__ void quantToken(const B *x, uint8_t *out, float *scales) {
    constexpr int Threads = 512, Steps = (K + Threads * 4 - 1) / (Threads * 4);
    const int tid = threadIdx.x, row = blockIdx.x;
    __shared__ float partial[16];
    uint2 values[Steps];
    float maximum = 0;
#pragma unroll
    for (int i = 0; i < Steps; ++i) {
        int j = tid + i * Threads;
        if (j < K / 4) {
            values[i] = reinterpret_cast<const uint2 *>(x + row * K)[j];
#pragma unroll
            for (int z = 0; z < 4; z++)
                maximum = fmaxf(maximum, fabsf(float(reinterpret_cast<B *>(&values[i])[z])));
        }
    }
    maximum = warpMax8(maximum);
    if (!(tid & 31))
        partial[tid / 32] = maximum;
    __syncthreads();
    maximum = warpMax8(partial[tid & 15]);
    float inv = maximum > 0 ? 127.f / maximum : 0.f;
    if (!tid)
        scales[row] = maximum / 127.f;
#pragma unroll
    for (int i = 0; i < Steps; ++i) {
        int j = tid + i * Threads;
        if (j < K / 4) {
            char4 packed;
#pragma unroll
            for (int z = 0; z < 4; z++)
                reinterpret_cast<signed char *>(&packed)[z] =
                    __float2int_rn(float(reinterpret_cast<B *>(&values[i])[z]) * inv);
            const int pos = Tiled ? offset<64>(row, K, j * 4) : row * K + j * 4;
            *reinterpret_cast<char4 *>(out + pos) = packed;
        }
    }
}

__device__ __forceinline__ void imma(int (&c)[2], unsigned a, unsigned b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                 "{%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a), "r"(b));
}

template <bool Product, int Tiles>
__global__ void int8Small(const uint8_t *a, const uint8_t *w, const float *sa, const float *sw, B *y, B *mirror,
                          int m, int stride, int k) {
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32, t = lane >> 2, c = lane & 3;
    int r = blockIdx.x * (Product ? 8 : 16) + t;
    constexpr int Step = Product ? F / 2 : 8;
    int sum[Tiles][2][2] = {};
#pragma unroll 2
    for (int j = warp * 64; j < k; j += 256) {
        uint4 u = loadStreaming(w + offset<64>(r, k, j + c * 16));
        uint4 v = loadStreaming(w + offset<64>(r + Step, k, j + c * 16));
#pragma unroll
        for (int i = 0; i < Tiles; ++i) {
            uint4 av = *reinterpret_cast<const uint4 *>(a + min(i * 8 + t, m - 1) * k + j + c * 16);
#pragma unroll
            for (int p = 0; p < 4; p++) {
                unsigned x = reinterpret_cast<unsigned *>(&av)[p];
                imma(sum[i][0], reinterpret_cast<unsigned *>(&u)[p], x);
                imma(sum[i][1], reinterpret_cast<unsigned *>(&v)[p], x);
            }
        }
    }
    __shared__ int4 partial[Tiles][4][32];
#pragma unroll
    for (int i = 0; i < Tiles; ++i)
        partial[i][warp][lane] = make_int4(sum[i][0][0], sum[i][0][1], sum[i][1][0], sum[i][1][1]);
    __syncthreads();
    if (warp < Tiles) {
        int4 s = partial[warp][0][lane];
#pragma unroll
        for (int i = 1; i < 4; ++i) {
            auto v = partial[warp][i][lane];
            s.x += v.x;
            s.y += v.y;
            s.z += v.z;
            s.w += v.w;
        }
        auto store = [&](int row, int p, int q) {
            if (row >= m)
                return;
            B g = B(float(p) * (sa[row] * sw[r]));
            B u = B(float(q) * (sa[row] * sw[r + Step]));
            int pos = row * stride + r;
            if constexpr (Product) {
                B v = B(float(g) / (1.f + expf(-float(g))) * float(u));
                y[pos] = v;
                mirror[pos] = v;
            } else {
                y[pos] = g;
                y[pos + Step] = u;
            }
        };
        int tok = warp * 8 + c * 2;
        store(tok, s.x, s.z);
        store(tok + 1, s.y, s.w);
    }
}

template <int K, bool Product, bool Dual, int GroupM>
__global__ __launch_bounds__(256, 2) void int8Prefill(const uint8_t *__restrict__ a,
                                                      const uint8_t *__restrict__ w,
                                                      const float *__restrict__ sa,
                                                      const float *__restrict__ sw, B *__restrict__ local,
                                                      B *__restrict__ remote, int m, int n, int stride) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    // A CTA produces 128 rows and 128 channels. For SwiGLU the two
    // 64-channel halves come from matching gate and up shards.
    constexpr int Width = Product ? 64 : 128;
    int bm, bn;
    fp8TileCoord<GroupM>((m + 127) / 128, n / 128, bm, bn);
    int row = tid >> 2, col = tid & 3;
    int wr = bn * Width + row;
    const auto *pa = a + offset<64>(min(bm * 128 + row, m - 1), K, col * 16);
    const auto *pb = a + offset<64>(min(bm * 128 + row + 64, m - 1), K, col * 16);
    const auto *pw = w + offset<64>(wr, K, col * 16);
    const auto *pu = pw + size_t(Product ? F / 2 : 64) * K;
    extern __shared__ uint4 sm[];
    auto addr = [&](int row, int col) {
        return unsigned(__cvta_generic_to_shared(sm + row * 4 + fp8Swiz4(row, col)));
    };
    // Two 16 KiB stages, each with 128 x 64 bytes from each operand.
    // A warp reads 32 activation rows and 2 x 32 output channels.
    unsigned store = addr(row, col);
    unsigned la = addr(wm * 32 + lane, 0);
    unsigned lb = addr(128 + wn * 32 + lane, 0);
    int acc[4][8][2] = {};
    uint4 ra = __ldg(reinterpret_cast<const uint4 *>(pa));
    uint4 rb = __ldg(reinterpret_cast<const uint4 *>(pb));
    uint4 rw = __ldg(reinterpret_cast<const uint4 *>(pw));
    uint4 ru = __ldg(reinterpret_cast<const uint4 *>(pu));
    auto writeStage = [&](unsigned off) {
        fp8StU4(store + off, ra);
        fp8StU4(store + off + 4096, rb);
        fp8StU4(store + off + 8192, rw);
        fp8StU4(store + off + 12288, ru);
    };
    writeStage(0);
    __syncthreads();
    unsigned af[2][4], bf[2][8];
    auto load = [&](int buf, unsigned off, int i) {
        fp8LdM4(af[buf], (la ^ (16u * i)) + off);
        fp8LdM4(bf[buf], (lb ^ (16u * i)) + off);
        fp8LdM4(bf[buf] + 4, (lb ^ (16u * i)) + off + 4096);
    };
    load(0, 0, 0);
#pragma unroll 1
    for (int j = 0; j < K / 64; ++j) {
        bool more = j + 1 < K / 64;
        unsigned stage = (j & 1) << 14;
        if (more) {
            pa += 1024;
            pb += 1024;
            pw += 1024;
            pu += 1024;
            ra = __ldg(reinterpret_cast<const uint4 *>(pa));
            rb = __ldg(reinterpret_cast<const uint4 *>(pb));
            rw = __ldg(reinterpret_cast<const uint4 *>(pw));
            ru = __ldg(reinterpret_cast<const uint4 *>(pu));
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            if (i != 3)
                load((i + 1) & 1, stage, i + 1);
            else if (more) {
                writeStage(stage ^ 16384);
                __syncthreads();
                load(0, stage ^ 16384, 0);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    int z = (u & 1) ? 7 - v : v;
                    imma(acc[u][z], af[i & 1][u], bf[i & 1][z]);
                }
            }
        }
    }
    __syncthreads();
    // Reuse the two stages for coalesced local and peer stores.
    auto swizzle = [](int r, int c) { return (r & 3) * 8 ^ c; };
    auto *tile = reinterpret_cast<B *>(sm);
    int c = wn * 32 + (lane & 3) * 2;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = wm * 32 + i * 8 + (lane >> 2);
        float scale = sa[min(m - 1, bm * 128 + r)];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int p = c + 8 * j;
            int idx = bn * Width + p;
#pragma unroll
            for (int v = 0; v < 2; ++v) {
                B g = B(float(acc[i][j][v]) * (scale * sw[idx + v]));
                B u = B(float(acc[i][j + 4][v]) * (scale * sw[idx + v + (Product ? F / 2 : 64)]));
                if constexpr (Product) {
                    B z = B(float(g) / (1.f + expf(-float(g))) * float(u));
                    tile[r * Width + swizzle(r, p + v)] = z;
                } else {
                    tile[r * Width + swizzle(r, p + v)] = g;
                    tile[r * Width + swizzle(r, p + 64 + v)] = u;
                }
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Width / 16; ++j) {
        int index = j * 256 + tid;
        int r = index / (Width / 8), c = index % (Width / 8) * 8;
        if (bm * 128 + r < m) {
            uint4 v = *reinterpret_cast<uint4 *>(tile + r * Width + swizzle(r, c));
            int pos = (bm * 128 + r) * stride + bn * Width + c;
            *reinterpret_cast<uint4 *>(local + pos) = v;
            if constexpr (Dual)
                *reinterpret_cast<uint4 *>(remote + pos) = v;
        }
    }
}
} // namespace
