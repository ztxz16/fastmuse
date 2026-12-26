
// FP8 block-scaled 128x128 weights. Retain a single FP8 weight copy,
// decode in registers and keep the two active K tiles in shared memory.
template <int M, int N, int WM, int WN, bool Product>
__global__ void blockFP8(const __half *__restrict__ input, const uint8_t *__restrict__ weight,
                         const float *__restrict__ scale, B *out, B *mirror, int m, int n, int k, int stride,
                         bool halfOut, float *partial, Fanout fan) {
    using namespace nvcuda::wmma;
    constexpr int K = 32, LD = 40, T = M / WM * (N / WN) * 32;
    constexpr int X = (M * 4 + T - 1) / T, W = (N * 2 + T - 1) / T;
    constexpr int OutN = Product ? N / 2 : N;
    static_assert(T % 4 == 0 && N * 2 >= T && (N * 2) % T == 0 && M * 4 >= T && (M * 4) % T == 0);
    __shared__ __align__(32) __half smem[2][M + N][LD];
    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int r0 = blockIdx.y * M, c0 = blockIdx.x * OutN;
    int wr = warp / (N / WN) * WM, wc = warp % (N / WN) * WN;
    int col = tid / 2;
    int sourceCol = Product ? (col % (N / 2) + (col >= N / 2 ? n / 2 : 0)) : col;
    const auto *wx = weight + (sourceCol + c0) * k + (tid % 2) * 16;
    const auto *ag = input + (r0 + tid / 4) * k + (tid % 4) * 8;
    const auto *sc = scale + (sourceCol + c0) / 128 * (k / 128);
    using A = fragment<matrix_a, 16, 16, 16, __half, row_major>;
    using Dst = fragment<matrix_b, 16, 16, 16, __half, col_major>;
    using Acc = fragment<accumulator, 16, 16, 16, float>;
    Acc acc[WM / 16][WN / 16];
#pragma unroll
    for (int i = 0; i < WM / 16; ++i)
#pragma unroll
        for (int j = 0; j < WN / 16; ++j)
            fill_fragment(acc[i][j], 0.f);
    uint4 a[X], b[W];
    __half2 factors[W];
    auto read = [&](int off) {
#pragma unroll
        for (int i = 0; i < X; ++i)
            a[i] = *reinterpret_cast<const uint4 *>(ag + i * (T / 4) * k + off);
#pragma unroll
        for (int i = 0; i < W; ++i) {
            int row = tid / 2 + i * T / 2;
            int src = Product ? (row % (N / 2) + (row >= N / 2 ? n / 2 : 0)) : row;
            b[i] = *reinterpret_cast<const uint4 *>(wx + (src - sourceCol) * k + off);
            factors[i] = __float2half2_rn(
                sc[((src + c0) / 128 - (sourceCol + c0) / 128) * (k / 128) + off / 128] * 256.f);
        }
    };
    auto commit = [&](int stage) {
#pragma unroll
        for (int i = 0; i < X; ++i)
            *reinterpret_cast<uint4 *>(&smem[stage][tid / 4 + i * (T / 4)][(tid % 4) * 8]) = a[i];
#pragma unroll
        for (int i = 0; i < W; ++i) {
            auto *dst = reinterpret_cast<uint4 *>(&smem[stage][M + tid / 2 + i * (T / 2)][(tid % 2) * 16]);
            uint4 p, q;
            fp8Dequant8(b[i].x, b[i].y, factors[i], p);
            fp8Dequant8(b[i].z, b[i].w, factors[i], q);
            dst[0] = p;
            dst[1] = q;
        }
    };
    auto consume = [&](int stage) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            A left[WM / 16];
            Dst right[WN / 16];
#pragma unroll
            for (int x = 0; x < WM / 16; ++x)
                load_matrix_sync(left[x], &smem[stage][wr + 16 * x][16 * j], LD);
#pragma unroll
            for (int y = 0; y < WN / 16; ++y) {
                int colTile = Product ? wc / 2 + (16 * y) % (WN / 2) + (y >= WN / 32 ? N / 2 : 0) : wc + y * 16;
                load_matrix_sync(right[y], &smem[stage][M + colTile][16 * j], LD);
            }
#pragma unroll
            for (int x = 0; x < WM / 16; ++x)
#pragma unroll
                for (int y = 0; y < WN / 16; ++y)
                    mma_sync(acc[x][y], left[x], right[y], acc[x][y]);
        }
    };
    int first = (k / K) * blockIdx.z / gridDim.z * K;
    int stop = (k / K) * (blockIdx.z + 1) / gridDim.z * K;
    read(first);
    commit(0);
    int stage = 0;
#pragma unroll 1
    for (int offset = first + K; offset < stop; offset += K) {
        __syncthreads();
        read(offset);
        consume(stage);
        stage ^= 1;
        commit(stage);
    }
    __syncthreads();
    consume(stage);
    if constexpr (!Product) {
        if (partial) {
            float *dst = partial + ((blockIdx.z * gridDim.y * M + r0 + wr) * n + c0 + wc);
#pragma unroll
            for (int x = 0; x < WM / 16; ++x)
#pragma unroll
                for (int y = 0; y < WN / 16; ++y)
                    store_matrix_sync(dst + (x * 16 * n + y * 16), acc[x][y], n, mem_row_major);
            return;
        }
    }
    __syncthreads();
    auto *tile = reinterpret_cast<B *>(smem);
    constexpr int LDout = OutN + 8;
    static_assert(LDout * M <= 2 * (M + N) * LD);
    // Volta m16n16k16 accumulator lane mapping.
    int rr = (lane & 1) + ((lane & 16) >> 2) + ((lane & 4) << 1);
    int cc = lane & 10;
#pragma unroll
    for (int x = 0; x < WM / 16; ++x)
#pragma unroll
        for (int y = 0; y < WN / (Product ? 32 : 16); ++y) {
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                B aa, bb;
                if constexpr (Product) {
                    aa = product(acc[x][y].x[i], acc[x][y + WN / 32].x[i]);
                    bb = product(acc[x][y].x[i + 1], acc[x][y + WN / 32].x[i + 1]);
                } else {
                    aa = B(acc[x][y].x[i]);
                    bb = B(acc[x][y].x[i + 1]);
                }
                int idx =
                    (wr + x * 16 + rr + (i & 2)) * LDout + (Product ? wc / 2 : wc) + y * 16 + cc + (i & 4);
                *reinterpret_cast<__nv_bfloat162 *>(tile + idx) = __halves2bfloat162(aa, bb);
            }
        }
    __syncthreads();
#pragma unroll
    for (int i = tid * 8; i < M * OutN; i += T * 8) {
        int r = i / OutN, c = i % OutN;
        if (r0 + r < m) {
            int dest = (r0 + r) * stride + c0 + c;
            uint4 v = *reinterpret_cast<uint4 *>(tile + r * LDout + c);
            if (halfOut)
                v = bf16x8ToHalf(v);
            *reinterpret_cast<uint4 *>(out + dest) = v;
            if (mirror)
                *reinterpret_cast<uint4 *>(mirror + dest) = v;
            if (!Product || halfOut)
                fan.send(dest, v);
        }
    }
}

__global__ void combineK(const float *partial, B *y, B *mirror, int split, int size, int n, int stride,
                         Fanout fan) {
    int i = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n)
        return;
    int row = blockIdx.y;
    auto p = reinterpret_cast<const float4 *>(partial + row * n + i);
    float4 v = p[0];
#pragma unroll 4
    for (int j = 1; j < split; ++j) {
        float4 u = p[j * size / 4];
        v.x += u.x;
        v.y += u.y;
        v.z += u.z;
        v.w += u.w;
    }
    __nv_bfloat162 total[2] = {__floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w)};
    uint2 val = *reinterpret_cast<uint2 *>(total);
    *reinterpret_cast<uint2 *>(y + row * stride + i) = val;
    if (mirror)
        *reinterpret_cast<uint2 *>(mirror + row * stride + i) = val;
    fan.send(row * stride + i, val);
}

template <int M, int N, int WM, int WN, bool Product>
void fusedPrefill(Device &d, const __half *input, const void *w, const float *s, B *y, int m, int n, int k,
                  int stride, B *mirror, bool halfOut) {
    constexpr int threads = M / WM * (N / WN) * 32;
    dim3 grid(n / N, (m + M - 1) / M);
    float *partial = nullptr;
    if constexpr (!Product) {
        // Small N shards need more CTAs than the output alone provides.
        // Use the cuBLAS expansion scratch for split-K, preserving FP32 sums.
        int size = n * M * grid.y;
        int maxSplit = d.plans->stripe * F / 2 / size;
        int blocks = grid.x * grid.y;
        int waves = M == 32 ? 320 : 160;
        // With 52 or 26 output tiles on 80 SMs, three K slices fill
        // nearly all the otherwise partially occupied final wave.
        int split = std::min(maxSplit, k == F ? std::max(3, waves / blocks) : waves / blocks);
        if (split > 1) {
            grid.z = split;
            partial = reinterpret_cast<float *>(d.plans->weight);
        }
    }
    Fanout fan = Product ? d.plans->fan : Fanout{};
    if (!Product && k != H)
        fan = d.plans->residual;
    blockFP8<M, N, WM, WN, Product><<<grid, threads, 0, d.stream>>>(
        input, static_cast<const uint8_t *>(w), s, y, mirror, m, n, k, stride, halfOut, partial, fan);
    if (partial)
        combineK<<<dim3((n + 1023) / 1024, m), 256, 0, d.stream>>>(partial, y, mirror, grid.z, n * M * grid.y,
                                                                   n, stride, fan);
}
