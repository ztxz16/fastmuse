// Match four warp partial sums of the short-batch BF16 path.
// The four partial sums are evaluated in sequence instead of being spread
// across four warps. A double buffer broadcasts each activation tile to
// four independent groups of 16 output channels.
template <int R>
__global__ void verifyFp8(const B *__restrict__ x, const uint8_t *__restrict__ w, const float *__restrict__ sw,
                          B *__restrict__ y, int m, int k, int n) {
    constexpr int M = 8 * R, W = 4;
    static_assert(R == 4 || R == 8);
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int row = lane / 4, q = lane % 4;
    int col = blockIdx.x * W * 16 + warp * 16;
    int first = blockIdx.y * M;
    __shared__ uint4 tile[2][M][16];
    auto load = [&](int stage, int g) {
#pragma unroll
        for (int i = 0; i < M * 16; i += 32 * W) {
            int idx = i + threadIdx.x, r = idx / 16, j = idx % 16;
            auto *src = x + min(first + r, m - 1) * k + g * 128 + 8 * j;
            unsigned dst = __cvta_generic_to_shared(&tile[stage][r][j ^ (r & 7)]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float4 total[R]{};
    int groups = k / 128;
    int stage = 0;
    load(0, 0);
#pragma unroll 1
    for (int part = 0; part < 4; part++) {
        float4 sum[R]{};
#pragma unroll 1
        for (int g = part; g < groups; g += 4) {
            int next = g + 4 < groups ? g + 4 : part + 1;
            auto a0 = loadStreaming(w + (col + row) * k + g * 128 + 16 * q);
            auto b0 = loadStreaming(w + (col + row + 8) * k + g * 128 + 16 * q);
            auto a1 = loadStreaming(w + (col + row) * k + g * 128 + 16 * q + 64);
            auto b1 = loadStreaming(w + (col + row + 8) * k + g * 128 + 16 * q + 64);
            float s = sw[col / 128 * groups + g];
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (next < groups && (g + 4 < groups || part < 3))
                load(stage ^ 1, next);
            float4 acc[R]{};
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                auto a = p ? a1 : a0;
                auto b = p ? b1 : b0;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    auto src = tile[stage][r * 8 + row];
                    uint4 lo = src[(p * 8 + 2 * q) ^ row], hi = src[(p * 8 + 2 * q + 1) ^ row];
                    auto dot = [&](unsigned u, unsigned v, unsigned i, unsigned j) {
                        mmaBF16(acc[r], fp8Pair(u), fp8Pair(v), fp8Pair(u >> 16), fp8Pair(v >> 16), i, j);
                    };
                    dot(a.x, b.x, lo.x, lo.y);
                    dot(a.y, b.y, lo.z, lo.w);
                    dot(a.z, b.z, hi.x, hi.y);
                    dot(a.w, b.w, hi.z, hi.w);
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                auto &a = sum[r];
                a.x = fmaf(acc[r].x, s, a.x);
                a.y = fmaf(acc[r].y, s, a.y);
                a.z = fmaf(acc[r].z, s, a.z);
                a.w = fmaf(acc[r].w, s, a.w);
            }
            stage ^= 1;
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
            total[r].x += sum[r].x;
            total[r].y += sum[r].y;
            total[r].z += sum[r].z;
            total[r].w += sum[r].w;
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        auto a = total[r];
        int t = first + r * 8 + q * 2;
        int i = t * n + col + row;
        if (t < m) {
            y[i] = B(a.x);
            y[i + 8] = B(a.z);
        }
        if (t + 1 < m) {
            y[i + n] = B(a.y);
            y[i + 8 + n] = B(a.w);
        }
    }
}
