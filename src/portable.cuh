// A block consumes one 128-column scale group at a time. Keep weights
// and activations packed in shared memory. Each warp computes 32 x 32.
namespace portable {
template <int M, int N> struct Block {
    static_assert(M % 32 == 0 && N % 32 == 0 && 128 % N == 0);
    static constexpr int Threads = (M / 32) * (N / 32) * 32;
    static constexpr int Count = (M + N) * 8;
    static_assert(Count % Threads == 0);
    uint4 tile[Count];

    __device__ static int offset(int row, int col) { return row * 8 + (col ^ (row & 7)); }

    __device__ void load(const uint8_t *x, const uint8_t *w, int first, int m, int k, int group) {
#pragma unroll
        for (int i = 0; i < Count; i += Threads) {
            int index = threadIdx.x + i, row = index / 8, col = index % 8;
            const uint8_t *base = row < N ? w + row * k : x + min(first + row - N, m - 1) * k;
            auto src = base + group * 128 + col * 16;
            auto dst = tile + offset(row, col);
#if __CUDA_ARCH__ >= 800
            asm volatile(
                "cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(unsigned(__cvta_generic_to_shared(dst))),
                "l"(src)
                : "memory");
#else
            *dst = *reinterpret_cast<const uint4 *>(src);
#endif
        }
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;" ::: "memory");
#endif
    }
    __device__ uint4 fragment(int base, int step) const {
        int lane = threadIdx.x % 32;
        unsigned addr = __cvta_generic_to_shared(tile + offset(base + lane % 16, 2 * step + lane / 16));
        uint4 f;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(f.x), "=r"(f.y), "=r"(f.z), "=r"(f.w)
                     : "r"(addr)
                     : "memory");
        return f;
    }
};

template <int M, int N>
__global__ void tiled(const uint8_t *__restrict__ x, const uint8_t *__restrict__ w,
                      const float *__restrict__ sx, const float *__restrict__ sw, B *__restrict__ y, int m,
                      int n, int k) {
    constexpr int Stages = FASTMUSE_SM >= 80 ? 2 : 1;
    __shared__ Block<M, N> buffer[Stages];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    // Adjacent CTAs reuse the same weight panel in L2.
    int first = blockIdx.x * M, col = blockIdx.y * N;
    int wm = warp / (N / 32) * 32, wn = warp % (N / 32) * 32;
    int r = first + wm + lane % 4 * 2, c = col + wn + lane / 4;
    int groups = k / 128;
    float4 sum[2][4] = {};
    w += size_t(col) * k;
    sw += (col / 128) * groups;
    if constexpr (Stages == 2)
        buffer[0].load(x, w, first, m, k, 0);
#pragma unroll 1
    for (int g = 0; g < groups; ++g) {
        auto &block = buffer[g % Stages];
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (g + 1 < groups)
            buffer[(g + 1) % Stages].load(x, w, first, m, k, g + 1);
#else
        block.load(x, w, first, m, k, g);
        __syncthreads();
#endif
        float4 dot[2][4] = {};
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            uint4 a[2], b[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                a[i] = block.fragment(wn + i * 16, step);
                b[i] = block.fragment(N + wm + i * 16, step);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    auto v = a[i], u = b[j];
                    mma32(dot[i][2 * j], v.x, v.y, v.z, v.w, u.x, u.z);
                    mma32(dot[i][2 * j + 1], v.x, v.y, v.z, v.w, u.y, u.w);
                }
        }
        if constexpr (Stages == 1)
            __syncthreads();
        float weightScale = sw[g] * ScaleCorrection;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float s0 = sx[g * m + min(r + 8 * j, m - 1)] * weightScale;
            float s1 = sx[g * m + min(r + 8 * j + 1, m - 1)] * weightScale;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float4 v = dot[i][j];
                auto &acc = sum[i][j];
                acc.x = fmaf(v.x, s0, acc.x);
                acc.y = fmaf(v.y, s1, acc.y);
                acc.z = fmaf(v.z, s0, acc.z);
                acc.w = fmaf(v.w, s1, acc.w);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int row = r + 8 * j, idx = row * n + c + 16 * i;
            float4 v = sum[i][j];
            if (row < m) {
                y[idx] = B(v.x);
                y[idx + 8] = B(v.z);
            }
            if (row + 1 < m) {
                y[idx + n] = B(v.y);
                y[idx + n + 8] = B(v.w);
            }
        }
}
template <int M, int N> void launch(Device &d, Matrix w, B *y, int m) {
    auto &t = d.t;
    tiled<M, N><<<dim3((m + M - 1) / M, w.n / N), Block<M, N>::Threads, 0, d.stream>>>(t.quant, w.w, t.scales,
                                                                                       w.s, y, m, w.n, w.k);
}
} // namespace portable
