namespace {
// Verification emits a score for every row. It must keep the original
// target activation precision even when the packed batch is large.
bool useQ8Mma(const Device &d, int m, bool prefill) {
    return d.gg.target == GGLayout::Q8Tiles && prefill && m >= 192;
}

// Quantize 32 consecutive values across four lanes. Each lane contributes
// eight values. Pad only to a 16-row tile, never read beyond the input.
template <bool Mirror> __device__ __forceinline__ void storeGroup(uint4 v, Q8Tile *dst, Q8Tile *peer, int r) {
    int lane = threadIdx.x & 3;
    auto *p = reinterpret_cast<const __half *>(&v);
    float a[8], maxv = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        a[i] = __half2float(p[i]);
        maxv = fmaxf(maxv, fabsf(a[i]));
    }
    maxv = fmaxf(maxv, __shfl_xor_sync(0xffffffff, maxv, 2));
    maxv = fmaxf(maxv, __shfl_xor_sync(0xffffffff, maxv, 1));
    float inv = maxv ? 127.f / maxv : 0.f;
    uint2 z;
#pragma unroll
    for (int i = 0; i < 8; i++)
        reinterpret_cast<signed char *>(&z)[i] = __float2int_rn(a[i] * inv);
    reinterpret_cast<uint2 *>(dst->q[r])[lane] = z;
    if constexpr (Mirror)
        reinterpret_cast<uint2 *>(peer->q[r])[lane] = z;
    if (lane == 0) {
        uint16_t s = __half_as_ushort(__float2half_rn(maxv * (1.f / 127.f)));
        dst->d[r] = s;
        if constexpr (Mirror)
            peer->d[r] = s;
    }
}
template <int K> __global__ void quantGroups(const __half *x, Q8Tile *out, int m) {
    int row = blockIdx.x * 16 + threadIdx.x / 16, group = blockIdx.y * 4 + (threadIdx.x % 16) / 4;
    uint4 v = *reinterpret_cast<const uint4 *>(x + min(row, m - 1) * K + group * 32 + (threadIdx.x & 3) * 8);
    storeGroup<false>(v, out + blockIdx.x * (K / 32) + group, nullptr, row % 16);
}

// Each warp owns 32 x 32 outputs. Register accumulators are FP32;
// the integer dot restarts at each Q8_0 scale boundary.
template <int K, bool Product, bool Dual, int GroupM>
__global__ __launch_bounds__(512, 1) void mmq8(const Q8Tile *__restrict__ a, const Q8Tile *__restrict__ w,
                                               B *__restrict__ local, B *__restrict__ remote, int m, int n,
                                               int stride) {
    constexpr int Rows = 128, Cols = 128, Stage = 2, Depth = 2 * Stage, Width = Product ? Cols / 2 : Cols;
    static_assert(K % (32 * Depth) == 0);
    constexpr int Threads = 512;
    int bm, bn;
    fp8TileCoord<GroupM>((m + Rows - 1) / Rows, n / Cols, bm, bn);
    const int tid = threadIdx.x, lane = tid & 31;
    const int wm = tid / 128, wn = tid / 32 % 4;
    constexpr int Step = 2 * Depth;
    extern __shared__ uint4 sm[];
    constexpr int DS = (Rows + Cols) * Step;
    auto *scales = reinterpret_cast<float *>(sm + DS);
    // A store covers both halves of four rows, an ldmatrix reads one
    // half of eight. Give each access all eight 16-byte bank groups.
    auto ptr = [&](int r, int c) {
        const int bank = (r & 3) * 2 + ((r >> 2) & 1);
        return sm + r * Step + (c ^ bank);
    };
    const int wr = wm * 32 + (lane >> 2);
    const int wc = wn * 16 + 2 * (lane & 3);
    float acc[4][4][2] = {};
    // Eight warps fetch activations and eight fetch weights. One warp
    // streams two neighboring groups for a 16-row tile, then converts
    // its scales once for all the warps that reuse them.
    const int index = tid / 32;
    const int row = tid / 2;
    const int aidx = min(bm * (Rows / 16) + index, (m - 1) / 16);
    const int wi = index % 8;
    const int widx = bn * (Width / 16) + (Product ? (wi % 4 + (wi / 4) * (n / 32)) : wi);
    const auto *base = index < Rows / 16 ? (a + aidx * (K / 32)) : (w + widx * (K / 32));
    const unsigned off = unsigned(__cvta_generic_to_shared(ptr(row, lane & 1)));
    uint4 data[Stage];
    uint16_t scale[Stage];
    auto fetch = [&](int j) {
#pragma unroll
        for (int i = 0; i < Stage; i++) {
            auto *tile = base + j + i;
            data[i] = __ldg(reinterpret_cast<const uint4 *>(tile->q) + lane);
            scale[i] = __ldg(tile->d + lane / 2);
        }
    };
    // Interleave the four activation scales for each lane so a single
    // vector load supplies all four rows. Weight scales are already paired.
    int sr = row / 32 * 32 + row % 8 * 4 + row % 32 / 8;
    if (row >= Rows)
        sr = row;
    auto put = [&](int pos) {
#pragma unroll
        for (int i = 0; i < Stage; i++) {
            fp8StU4(off ^ ((pos + i) * 32), data[i]);
            if (!(lane & 1))
                scales[(pos + i) * (Rows + Cols) + sr] = __half2float(__ushort_as_half(scale[i]));
        }
    };
    fetch(0);
    put(0);
    __syncthreads();
    unsigned la = unsigned(__cvta_generic_to_shared(ptr(wm * 32 + lane, 0)));
    unsigned lb =
        unsigned(__cvta_generic_to_shared(ptr(Rows + wn * 16 + lane % 16 + (lane / 16) * (Cols / 2), 0)));
#pragma unroll 1
    for (int j = 0; j < K / 32; j += Stage) {
        // Ping-pong between disjoint K slices. Only one block barrier is
        // needed to publish the next stage and retire the current reads.
        const int slot = j & Stage;
        bool more = j + Stage < K / 32;
        if (more)
            fetch(j + Stage);
#pragma unroll
        for (int f = 0; f < Stage; f++) {
            int g = f + slot;
            unsigned al[4], ah[4], bl[4], bh[4];
            fp8LdM4(al, la ^ (32 * g));
            fp8LdM4(ah, la ^ (32 * g + 16));
            fp8LdM4(bl, lb ^ (32 * g));
            fp8LdM4(bh, lb ^ (32 * g + 16));
            alignas(16) float s[4];
            *reinterpret_cast<float4 *>(s) =
                *reinterpret_cast<const float4 *>(scales + g * (Rows + Cols) + wm * 32 + (lane >> 2) * 4);
            float2 t[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                t[i] = *reinterpret_cast<float2 *>(scales + g * (Rows + Cols) + Rows + wc + (i % 2) * 8 +
                                                   (i / 2) * (Cols / 2));
            }
            // The fused epilogue needs more registers. Release the
            // staged data before the final dot products. A uniform
            // final store repeats the last tile in the unused buffer.
            if (Product && f + 1 == Stage) {
                put(slot ^ Stage);
                __syncthreads();
            }
#pragma unroll
            for (int i = 0; i < 4; i++) {
#pragma unroll
                for (int z = 0; z < 4; z++) {
                    // Split conversions between I2F and FP32 subtraction.
                    // 0x4b400000 encodes 1.5 * 2^23. Adding a signed
                    // 32-term dot to its mantissa is exact (|dot| <= 2^19).
                    constexpr int Offset = 0x4b400000;
                    const bool bias = Product ? i % 2 == 0 : (i + z) % 2 != 0;
                    int v[2] = {bias ? Offset : 0, bias ? Offset : 0};
                    imma(v, al[i], bl[z]);
                    imma(v, ah[i], bh[z]);
                    acc[i][z][0] +=
                        (bias ? __int_as_float(v[0]) - __int_as_float(Offset) : float(v[0])) * (s[i] * t[z].x);
                    acc[i][z][1] +=
                        (bias ? __int_as_float(v[1]) - __int_as_float(Offset) : float(v[1])) * (s[i] * t[z].y);
                }
            }
        }
        if (!Product && more) {
            put(slot ^ Stage);
            __syncthreads();
        }
    }
    __syncthreads();
    auto *tile = reinterpret_cast<B *>(sm);
    auto swizzle = [](int r, int c) { return ((r & 3) * 8) ^ c; };
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int r = wr + 8 * i;
#pragma unroll
        for (int l = 0; l < 2; l++) {
#pragma unroll
            for (int p = 0; p < 2; p++) {
                int c = wc + 8 * l + p;
                B x = B(acc[i][l][p]), y = B(acc[i][l + 2][p]);
                if constexpr (Product)
                    reinterpret_cast<__half *>(tile)[r * Width + swizzle(r, c)] =
                        __float2half(float(B(float(x) / (1 + expf(-float(x))) * float(y))));
                else {
                    tile[r * Width + swizzle(r, c)] = x;
                    tile[r * Width + swizzle(r, c + Cols / 2)] = y;
                }
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Rows * Width / (8 * Threads); i++) {
        int idx = i * Threads + tid, r = idx / (Width / 8), c = idx % (Width / 8) * 8;
        if constexpr (Product) {
            uint4 v = *reinterpret_cast<uint4 *>(tile + r * Width + swizzle(r, c));
            int tileIndex = (bm * (Rows / 16) + r / 16) * (stride / 32) + bn * (Width / 32) + c / 32;
            // All lanes of a warp cover the same 16-row tile, including
            // the last partially populated tile of an append.
            if (bm * Rows + (r & ~15) < m)
                storeGroup<true>(v, reinterpret_cast<Q8Tile *>(local) + tileIndex,
                                 reinterpret_cast<Q8Tile *>(remote) + tileIndex, r % 16);
        } else if (bm * Rows + r < m) {
            uint4 v = *reinterpret_cast<uint4 *>(tile + r * Width + swizzle(r, c));
            int pos = (bm * Rows + r) * stride + bn * Width + c;
            *reinterpret_cast<uint4 *>(local + pos) = v;
            if constexpr (Dual)
                *reinterpret_cast<uint4 *>(remote + pos) = v;
        }
    }
}

template <int K, bool Product, bool Dual, bool PackedInput = false>
void q8Project(Device &d, const __half *src, const uint8_t *w, void *out, void *mirror, int m, int n,
               int stride, int start) {
    // The front of mid holds the attention output (FP16) or the packed
    // SwiGLU output. Stage the other projections' input after this range.
    static_assert(Q * 2 <= F * 34 / 32 && (PackedInput ? K == F : K <= H));
    static_assert(!Product || Dual);
    static_assert((F + H) * 34 / 32 <= F * 2);
    auto *a = reinterpret_cast<Q8Tile *>(d.t.mid);
    if constexpr (!PackedInput) {
        a += ((m + 15) / 16) * (F / 32);
        quantGroups<K><<<dim3((m + 15) / 16, K / 128), 256, 0, d.stream>>>(src, a, m);
    }
    // Product output has a full TP stride in groups, including the first
    // 16 rows of the peer shard. Other stores are indexed in BF16 units.
    if constexpr (Product)
        start = (start / 32) * sizeof(Q8Tile) / sizeof(B);
    int grid = ((m + 127) / 128) * (n / 128);
    // Reuse the same memory for coalescing the epilogue.
    constexpr size_t shared = 2 * 128 * 4 * (32 + sizeof(float));
    static_assert(shared >= 128 * 128 * sizeof(B));
    mmq8<K, Product, Dual, 4>
        <<<grid, 512, shared, d.stream>>>(a, reinterpret_cast<const Q8Tile *>(w), static_cast<B *>(out) + start,
                                          Dual ? static_cast<B *>(mirror) + start : nullptr, m, n, stride);
}
} // namespace
