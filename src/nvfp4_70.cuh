#pragma once
// Each group of 16 E2M1 weights shares an E4M3 scale. Multiplying that scale by
// 2^6 offsets the 2^-14 unpacking factor. Apply the remaining 2^8 with scale_2
// in FP32 to keep the intermediate products in range.
__device__ __forceinline__ __half2 nvfp4ScaleMul64(uint8_t sByte) {
    unsigned dup = (unsigned(sByte) << 8) | (unsigned(sByte) << 24);
    unsigned h = fp8Lop3Ea(dup, 0x80008000u, (dup >> 1) & 0x3f803f80u);
    return __hmul2(*reinterpret_cast<__half2 *>(&h), __float2half2_rn(16384.f));
}

// Move sign and magnitude into the high byte of each FP16 value for four pairs
// at once. Interleave even/odd bytes before the same exact power-of-two scaling.
template <bool Interleave = false>
__device__ __forceinline__ void nvfp4Dequant8Fast(unsigned v, __half2 sc, uint4 &out) {
    unsigned lo = fp8Lop3Ea(v << 4, 0x80808080u, (v << 1) & 0x0e0e0e0eu);
    unsigned hi = fp8Lop3Ea(v, 0x80808080u, (v >> 3) & 0x0e0e0e0eu);
    auto pair = [&](unsigned bits) {
        if constexpr (!Interleave)
            bits &= 0xff00ff00u;
        __half2 r = __hmul2(*reinterpret_cast<__half2 *>(&bits), sc);
        return *reinterpret_cast<unsigned *>(&r);
    };
    if constexpr (Interleave) {
        // Interleave the high bytes first, then insert zeros with the same two selectors.
        unsigned a = __byte_perm(lo, hi, 0x5140), b = __byte_perm(lo, hi, 0x7362);
        out.x = pair(__byte_perm(a, 0, 0x1404));
        out.y = pair(__byte_perm(a, 0, 0x3424));
        out.z = pair(__byte_perm(b, 0, 0x1404));
        out.w = pair(__byte_perm(b, 0, 0x3424));
    } else {
        out.x = pair(__byte_perm(lo, hi, 0x4000));
        out.y = pair(__byte_perm(lo, hi, 0x5010));
        out.z = pair(__byte_perm(lo, hi, 0x6020));
        out.w = pair(__byte_perm(lo, hi, 0x7030));
    }
}

// Embedding lookup + RMSNorm directly from native NVFP4 embed_tokens (416 thr = 416 groups of 16 = 6656).
__global__ void nvfp4EmbedRmsKernel(const uint8_t *__restrict__ w, const uint8_t *__restrict__ s, float scale2,
                                    B *__restrict__ dst, const Row *__restrict__ rows,
                                    const B *__restrict__ features, int limit) {
    const int r = blockIdx.x, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const Row row = rows[r];
    float vals[16];
    float sum = 0.f;
    if (row.feature >= 0) {
        const B *src = features + (size_t(row.slot) * limit + row.feature) * H + tid * 16;
        uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(src));
        uint4 a1 = __ldg(reinterpret_cast<const uint4 *>(src + 8));
        unsigned raw[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw[j]));
            vals[2 * j] = f.x;
            vals[2 * j + 1] = f.y;
            sum += f.x * f.x + f.y * f.y;
        }
    } else {
        const size_t id = size_t(row.id);
        uint2 wb = __ldg(reinterpret_cast<const uint2 *>(w + id * (H / 2) + tid * 8));
        __half2 sc64 = nvfp4ScaleMul64(__ldg(s + id * (H / 16) + tid));
        uint4 h0, h1;
        nvfp4Dequant8Fast(wb.x, sc64, h0);
        nvfp4Dequant8Fast(wb.y, sc64, h1);
        const float scFinal = scale2 * 256.f;
        unsigned hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&hw[j]));
            f.x *= scFinal;
            f.y *= scFinal;
            vals[2 * j] = f.x;
            vals[2 * j + 1] = f.y;
            sum += f.x * f.x + f.y * f.y;
        }
    }
    __shared__ float warpSums[13];
#pragma unroll
    for (int d = 16; d; d >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (lane == 0)
        warpSums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 13 ? warpSums[lane] : 0.f;
#pragma unroll
        for (int d = 16; d; d >>= 1)
            tot += __shfl_down_sync(0xffffffffu, tot, d);
        if (lane == 0)
            warpSums[0] = rsqrtf(tot / float(H) + 1.e-5f);
    }
    __syncthreads();
    float inv = warpSums[0];
    unsigned out[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        __nv_bfloat162 b2 = __floats2bfloat162_rn(vals[2 * j] * inv, vals[2 * j + 1] * inv);
        out[j] = *reinterpret_cast<const unsigned *>(&b2);
    }
    auto *dPtr = reinterpret_cast<uint4 *>(dst + size_t(r) * H + tid * 16);
    dPtr[0] = make_uint4(out[0], out[1], out[2], out[3]);
    dPtr[1] = make_uint4(out[4], out[5], out[6], out[7]);
}

__global__ void nvfp4EmbedDraftKernel(const uint8_t *__restrict__ w, const uint8_t *__restrict__ s,
                                      float scale2, B *__restrict__ dst, const Row *__restrict__ anchors,
                                      int width) {
    const int r = blockIdx.x, tid = threadIdx.x;
    const size_t id = size_t(r % width ? Mask : anchors[r / width].id);
    uint2 wb = __ldg(reinterpret_cast<const uint2 *>(w + id * (H / 2) + tid * 8));
    __half2 sc64 = nvfp4ScaleMul64(__ldg(s + id * (H / 16) + tid));
    uint4 h0, h1;
    nvfp4Dequant8Fast(wb.x, sc64, h0);
    nvfp4Dequant8Fast(wb.y, sc64, h1);
    const float scFinal = scale2 * 256.f;
    unsigned hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
    unsigned out[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&hw[j]));
        __nv_bfloat162 b2 = __floats2bfloat162_rn(f.x * scFinal, f.y * scFinal);
        out[j] = *reinterpret_cast<const unsigned *>(&b2);
    }
    auto *dPtr = reinterpret_cast<uint4 *>(dst + size_t(r) * H + tid * 16);
    dPtr[0] = make_uint4(out[0], out[1], out[2], out[3]);
    dPtr[1] = make_uint4(out[4], out[5], out[6], out[7]);
}

// Expand NVFP4 stripe [cols, k] -> FP16 [cols, k] (exact e2m1 * fp8_e4m3 * 2^-8; alpha = scale2 * 256.f).
template <bool Striped>
__global__ void expandStripeNVFP4(const uint8_t *__restrict__ w, const uint8_t *__restrict__ s,
                                  __half *__restrict__ dst, int n, int k, int pairOffset) {
    int col, at;
    size_t pos;
    if constexpr (Striped) {
        // One warp reads a contiguous stripe of 8 columns x 64 K values.
        col = blockIdx.y * 8 + ((threadIdx.x >> 2) & 7);
        at = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 64 + (threadIdx.x & 3) * 16;
        pos = (blockIdx.y * 8 + (col >= n / 2 ? pairOffset : 0)) * k + (blockIdx.x * 128 + threadIdx.x) * 16;
    } else {
        col = blockIdx.y;
        at = (blockIdx.x * blockDim.x + threadIdx.x) * 16;
        if (at >= k)
            return;
        const int row = col + (col >= n / 2 ? pairOffset : 0);
        pos = size_t(row) * k + at;
    }
    uint2 wb = __ldg(reinterpret_cast<const uint2 *>(w + (pos >> 1)));
    uint8_t sb = __ldg(s + (pos >> 4));
    __half2 sc64 = nvfp4ScaleMul64(sb);
    uint4 h0, h1;
    nvfp4Dequant8Fast(wb.x, sc64, h0);
    nvfp4Dequant8Fast(wb.y, sc64, h1);
    auto *dPtr = reinterpret_cast<uint4 *>(dst + size_t(col) * k + at);
    dPtr[0] = h0;
    dPtr[1] = h1;
}

// High-occupancy streaming NVFP4 m=1 GEMV (4 cols/CTA x WarpsPerCol warps/col).
// WarpsPerCol=1 (128 thr) excels on wide N (LM Head/QKV/O); WarpsPerCol=2 (256 thr) excels on F/GateUp.
template <bool Product, bool PublishScalar = false, bool PushWord64 = false, bool CacheV = false,
          int WarpsPerCol = 1, bool Striped = false>
__global__ void nvfp4Dot4(const B *__restrict__ x, const uint8_t *__restrict__ w, const uint8_t *__restrict__ s,
                          float scale2, B *out, B *mirror, int cols, int k, Fanout fan = {},
                          ValueTile cache = {}) {
    static_assert(WarpsPerCol == 1 || WarpsPerCol == 2);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int cIdx = (WarpsPerCol == 2) ? (warp >> 1) : warp;
    const int kPart = (WarpsPerCol == 2) ? (warp & 1) : 0;
    const int base = blockIdx.x * 4;
    const int col = base + cIdx;
    const size_t wStride = size_t(k) >> 1;
    const size_t sStride = size_t(k) >> 4;
    const float scFinal = scale2 * 256.f;

    auto dotRow = [&](int row) -> float {
        static_assert(!Striped || (H % 16 == 0 && Packed % 16 == 0 && F % 32 == 0));
        if (!Striped && row >= (Product ? 2 * cols : cols))
            return 0.f;
        int ldLane = lane, ldPart = kPart;
        if constexpr (Striped) {
            // Read four adjacent output columns together. Undo the thread
            // permutation before the original ordered FP32 reduction.
            row = row - cIdx + ((threadIdx.x >> 1) & 3);
            ldLane = ((threadIdx.x >> 2) & 30) | (threadIdx.x & 1);
            ldPart = threadIdx.x >> 7;
        }
        const int first = Striped ? (row & ~7) * k + (row & 7) * 64 : 0;
        const uint8_t *wRow = w + (Striped ? (first >> 1) : size_t(row) * wStride);
        const uint8_t *sRow = s + (Striped ? (first >> 4) : size_t(row) * sStride);
        float s0 = 0.f, s1 = 0.f;
        for (int t = ldPart * 1024 + ldLane * 32; t < k; t += WarpsPerCol * 1024) {
            const int pos = Striped ? (t & ~63) * 8 + (t & 63) : t;
            uint4 wb = loadStreaming(reinterpret_cast<const uint4 *>(wRow + (pos >> 1)));
            uint16_t sb2 = __ldg(reinterpret_cast<const uint16_t *>(sRow + (pos >> 4)));
            __half2 sc0 = nvfp4ScaleMul64(uint8_t(sb2 & 0xffu));
            __half2 sc1 = nvfp4ScaleMul64(uint8_t(sb2 >> 8));
            auto acc8 = [&](unsigned w4, __half2 sc64, const B *xp) {
                uint4 h;
                nvfp4Dequant8Fast(w4, sc64, h);
                uint4 a = __ldg(reinterpret_cast<const uint4 *>(xp));
                auto mac2 = [&](unsigned ax, unsigned hx) {
                    float2 af = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&ax));
                    float2 bf = __half22float2(*reinterpret_cast<const __half2 *>(&hx));
                    s0 = fmaf(af.x, bf.x, s0);
                    s1 = fmaf(af.y, bf.y, s1);
                };
                mac2(a.x, h.x);
                mac2(a.y, h.y);
                mac2(a.z, h.z);
                mac2(a.w, h.w);
            };
            acc8(wb.x, sc0, x + t);
            acc8(wb.y, sc0, x + t + 8);
            acc8(wb.z, sc1, x + t + 16);
            acc8(wb.w, sc1, x + t + 24);
        }
        float sum = s0 + s1;
        if constexpr (Striped) {
            __shared__ float ordered[4][WarpsPerCol][34];
            ordered[row & 3][ldPart][ldLane] = sum;
            __syncthreads();
            sum = ordered[cIdx][kPart][lane];
            if constexpr (Product)
                __syncthreads();
        }
#pragma unroll
        for (int d = 16; d; d >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, d);
        return sum;
    };

    float g = dotRow(col);
    float u = 0.f;
    if constexpr (Product)
        u = dotRow(col + cols);

    if constexpr (WarpsPerCol == 2) {
        __shared__ float part[Product ? 2 : 1][4][2];
        __shared__ __align__(8) B packed[4];
        if (lane == 0) {
            part[0][cIdx][kPart] = g;
            if constexpr (Product)
                part[1][cIdx][kPart] = u;
        }
        __syncthreads();
        if (threadIdx.x < 4) {
            int c = threadIdx.x;
            int gc = base + c;
            if (gc < cols) {
                float r0 = (part[0][c][0] + part[0][c][1]) * scFinal;
                B val = Product ? product(r0, (part[1][c][0] + part[1][c][1]) * scFinal) : B(r0);
                if constexpr (PublishScalar) {
                    if (out)
                        out[gc] = val;
                    unsigned word = __bfloat16_as_ushort(val) | 0x10000u;
                    auto sendU32 = [&](B *dst) {
                        auto *slot = reinterpret_cast<unsigned *>(dst) + gc;
                        asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(slot), "r"(word) : "memory");
                    };
                    sendU32(mirror);
                    if constexpr (Product) {
                        if (fan.left) {
                            sendU32(fan.left);
                            sendU32(fan.right);
                        }
                    }
                } else {
                    packed[c] = val;
                }
            }
        }
        if constexpr (PublishScalar)
            return;
        __syncthreads();
        if (threadIdx.x == 0) {
            if constexpr (PushWord64) {
                sendWord(reinterpret_cast<uint64_t *>(out + base), *reinterpret_cast<const uint64_t *>(packed));
            } else if (base + 4 <= cols) {
                uint2 val = *reinterpret_cast<const uint2 *>(packed);
                if (out)
                    *reinterpret_cast<uint2 *>(out + base) = val;
                if (mirror)
                    *reinterpret_cast<uint2 *>(mirror + base) = val;
                if constexpr (Product)
                    fan.send(base, val);
            } else {
                for (int c = 0; c < cols - base; ++c) {
                    if (out)
                        out[base + c] = packed[c];
                    if (mirror)
                        mirror[base + c] = packed[c];
                }
            }
        }
        return;
    }

    g *= scFinal;
    if constexpr (Product)
        u *= scFinal;
    if constexpr (CacheV) {
        if (base < D) {
            if (!lane && col < cols)
                cache.store(col, B(g));
            return;
        }
    }
    __shared__ __align__(8) B packed[4];
    if (lane == 0 && col < cols) {
        B val = Product ? product(g, u) : B(g);
        if constexpr (PublishScalar) {
            if (out)
                out[col] = val;
            unsigned word = __bfloat16_as_ushort(val) | 0x10000u;
            auto sendU32 = [&](B *dst) {
                auto *slot = reinterpret_cast<unsigned *>(dst) + col;
                asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(slot), "r"(word) : "memory");
            };
            sendU32(mirror);
            if constexpr (Product) {
                if (fan.left) {
                    sendU32(fan.left);
                    sendU32(fan.right);
                }
            }
        } else {
            packed[cIdx] = val;
        }
    }
    if constexpr (PublishScalar)
        return;
    __syncthreads();
    if (threadIdx.x == 0) {
        if constexpr (PushWord64) {
            sendWord(reinterpret_cast<uint64_t *>(out + base), *reinterpret_cast<const uint64_t *>(packed));
        } else if (base + 4 <= cols) {
            uint2 val = *reinterpret_cast<const uint2 *>(packed);
            if (out)
                *reinterpret_cast<uint2 *>(out + base) = val;
            if (mirror)
                *reinterpret_cast<uint2 *>(mirror + base) = val;
            if constexpr (Product)
                fan.send(base, val);
        } else {
            for (int c = 0; c < cols - base; ++c) {
                if (out)
                    out[base + c] = packed[c];
                if (mirror)
                    mirror[base + c] = packed[c];
            }
        }
    }
}

// One pair of FP32 norm vectors lives in the peer's unused prefill scratch until
// the next normalization. No extra resident checkpoint tensors are allocated.
struct NormStage {
    const float *post{}, *next{};
    float *tmp{};
    static constexpr int blocks = 2 * H / (4 * 256);
    static_assert(blocks * 256 * 4 == 2 * H);
    int extra() const { return tmp ? blocks : 0; }

    __device__ void copy(int j) const {
        const float *src = j < H / 4 ? post : next;
        reinterpret_cast<float4 *>(tmp)[j] =
            __ldg(reinterpret_cast<const float4 *>(src) + (j < H / 4 ? j : j - H / 4));
    }
};

// Each step consumes two groups of 16 weights. Interleave activation loads with MMA
// instructions while keeping the original FP32 accumulation order.
__device__ __forceinline__ void nvfp4ProjectionStep(float *acc, uint4 w, uint16_t scales, const B *x) {
    auto load = [&](int i) { return __ldg(reinterpret_cast<const uint4 *>(x) + i); };
    auto dot = [&](uint4 a, unsigned bits, __half2 sc) {
        uint4 b;
        nvfp4Dequant8Fast<true>(bits, sc, b);
        mma8(acc, make_uint2(a.x, a.y), make_uint2(b.x, b.y));
        mma8(acc, make_uint2(a.z, a.w), make_uint2(b.z, b.w));
    };
    uint4 a0 = load(0), a1 = load(1);
    // Same conversion as nvfp4ScaleMul64, one E4M3 scale per half lane.
    unsigned packed = __byte_perm(scales, 0, 0x1404);
    unsigned h = fp8Lop3Ea(packed, 0x80008000u, (packed >> 1) & 0x3f803f80u);
    __half2 pair = __hmul2(*reinterpret_cast<__half2 *>(&h), __float2half2_rn(16384.f));
    dot(a0, w.x, __low2half2(pair));
    uint4 a2 = load(2), a3 = load(3);
    dot(a1, w.y, __low2half2(pair));
    dot(a2, w.z, __high2half2(pair));
    dot(a3, w.w, __high2half2(pair));
}

// Eight warps reduce disjoint K stripes with the original FP32 addition order.
template <bool Product, bool TwoCols, int Fixed, int Rows, int MinBlocks = 3, bool Push = false,
          bool Gather = false, bool StripedH = false>
__global__ __launch_bounds__(256, MinBlocks) void batchDotNVFP4(
    const B *__restrict__ x, const uint8_t *__restrict__ w, const uint8_t *__restrict__ s, float scale2, B *out,
    int m, int n, int stride, B *mirror, Fanout fan = {}, NormStage stage = {}, uint64_t *gateSlots = nullptr,
    int firstVec = 0) {
    static_assert(Fixed % 512 == 0 && !(Product && TwoCols));
    constexpr int Warps = 8, Parts = (Product || TwoCols) ? 2 : 1, Tiles = Rows / 8;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int octet = (lane >> 2) & 3, r = (lane & 3) + ((lane & 16) >> 2);
    int colTile = blockIdx.x;
    if constexpr (Gather) {
        // The trailing CTAs drain the other three shards. Producer CTAs never
        // wait for a peer. The end of this grid orders all writes before Down.
        static_assert(Product && Push && Rows == 8 && Fixed == H);
        constexpr int shard = F / 32;
        if (colTile >= shard) {
            int i = (colTile - shard) * 256 + threadIdx.x;
            if (i < m * 3 * shard) {
                int row = i / (3 * shard), v = i % (3 * shard);
                int col = v + (v >= firstVec ? shard : 0);
                int idx = row * (4 * shard) + col;
                // out is already offset to the local shard, slots cover the entire row.
                auto *rowBase = reinterpret_cast<uint4 *>(out) - firstVec;
                rowBase[idx] = takeVec16(gateSlots + 2 * idx);
            }
            return;
        }
    }
    if constexpr (Push && !Product && (Fixed == Q || Fixed == F)) {
        if (stage.tmp) {
            if (colTile < NormStage::blocks) {
                stage.copy(colTile * 256 + threadIdx.x);
                return;
            }
            colTile -= NormStage::blocks;
        }
    }
    const int base = colTile * (TwoCols ? 16 : 8);
    const int row0 = min(int(blockIdx.y * Rows) + r, m - 1);
    const int row1 = Tiles == 2 ? min(int(blockIdx.y * Rows) + r + 8, m - 1) : row0;
    const int colOff = Product ? (n / 2) : 8;
    const size_t wRowStride = size_t(Fixed) >> 1;
    const size_t sRowStride = size_t(Fixed) >> 4;
    // TP4 uses K=64 stripes for target QKVG, GateUp and Down.
    // Draft QKV has the same K as target QKVG, but retains its row-major layout.
    static_assert(!StripedH || (Fixed == H && !TwoCols));
    constexpr bool striped = Gather || StripedH || (Fixed == F && !TwoCols && !Product);
    const uint8_t *wPtr0 = w + size_t(base) * wRowStride + r * (striped ? 32 : wRowStride);
    const uint8_t *sPtr0 = s + size_t(base) * sRowStride + r * (striped ? 4 : sRowStride);
    const uint8_t *wPtr1 = nullptr, *sPtr1 = nullptr;
    if constexpr (Parts == 2) {
        // Keep both addresses independent so the paired loads can issue together.
        if constexpr (striped) {
            wPtr1 = w + size_t(base + colOff) * wRowStride + r * 32;
            sPtr1 = s + size_t(base + colOff) * sRowStride + r * 4;
        } else {
            wPtr1 = w + size_t(base + r + colOff) * wRowStride;
            sPtr1 = s + size_t(base + r + colOff) * sRowStride;
        }
    }

    float acc[Tiles][Parts][8]{};
    // Tune the two-column Down projection separately from the narrower TP shards.
    constexpr bool wideDown = Fixed == F && TwoCols && MinBlocks == 3 && Rows == 8;
    auto readWeight = [](const uint4 *p) {
        if constexpr (wideDown)
            return __ldg(p);
        return loadStreaming(p);
    };
    constexpr bool shard = !TwoCols && Rows == 8 && !Product;
    constexpr bool unroll2 =
        Gather || (shard && (Fixed == Q || Fixed == F)) || wideDown || (Rows == 8 && Fixed == H && TwoCols);
    // TP4 uses the striped layout for QKVG and a single output tile with peer writes for O.
    // Keep a compact loop for the 2..8 row verification kernels to limit instruction cache pressure.
    constexpr bool projection = shard && (StripedH || (Fixed == Q && Push));
    if constexpr (projection) {
        constexpr int step = Warps * 128, weightStep = StripedH ? step * 8 : step;
        const int first = warp * 128 + octet * 32;
        const int pos = StripedH ? (first & ~63) * 8 + (first & 63) : first;
        const B *row = x + row0 * Fixed;
#pragma unroll 1
        for (int it = 0; it < (Fixed + step - 1) / step; ++it) {
            // For K = 6656 only four warps have a final 128-element stripe.
            if constexpr (Fixed % step != 0) {
                if (it == Fixed / step && warp >= (Fixed % step) / 128)
                    break;
            }
            const int k = pos + it * weightStep;
            uint4 wb = loadStreaming(wPtr0 + (k >> 1));
            uint16_t sb = __ldg(reinterpret_cast<const uint16_t *>(sPtr0 + (k >> 4)));
            nvfp4ProjectionStep(acc[0][0], wb, sb, row + first + it * step);
        }
    } else {
#pragma unroll(unroll2 ? 2 : 1)
        for (int offset = warp * 128 + octet * 32; offset < Fixed; offset += Warps * 128) {
            const int pos = striped ? (offset & ~63) * 8 + (offset & 63) : offset;
            uint4 wb0 = readWeight(reinterpret_cast<const uint4 *>(wPtr0 + (pos >> 1)));
            uint16_t sb0 = __ldg(reinterpret_cast<const uint16_t *>(sPtr0 + (pos >> 4)));
            uint4 wb1{};
            uint16_t sb1 = 0;
            if constexpr (Parts == 2) {
                wb1 = readWeight(reinterpret_cast<const uint4 *>(wPtr1 + (pos >> 1)));
                sb1 = __ldg(reinterpret_cast<const uint16_t *>(sPtr1 + (pos >> 4)));
            }
            const B *xp0 = x + row0 * Fixed + offset;
            const B *xp1 = (Tiles == 2) ? (x + row1 * Fixed + offset) : nullptr;
            auto doHalf = [&](unsigned w0a, unsigned w0b, uint8_t s0b, unsigned w1a, unsigned w1b, uint8_t s1b,
                              int dOff) {
                __half2 sc0 = nvfp4ScaleMul64(s0b);
                __half2 sc1{};
                if constexpr (Parts == 2)
                    sc1 = nvfp4ScaleMul64(s1b);
                auto do8 = [&](unsigned u0, unsigned u1, int subOff) {
                    uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(xp0 + dOff + subOff));
                    uint4 a1;
                    if constexpr (Tiles == 2)
                        a1 = __ldg(reinterpret_cast<const uint4 *>(xp1 + dOff + subOff));
                    uint4 b;
                    nvfp4Dequant8Fast<shard && Fixed == F>(u0, sc0, b);
                    mma8(acc[0][0], make_uint2(a0.x, a0.y), make_uint2(b.x, b.y));
                    mma8(acc[0][0], make_uint2(a0.z, a0.w), make_uint2(b.z, b.w));
                    if constexpr (Tiles == 2) {
                        mma8(acc[1][0], make_uint2(a1.x, a1.y), make_uint2(b.x, b.y));
                        mma8(acc[1][0], make_uint2(a1.z, a1.w), make_uint2(b.z, b.w));
                    }
                    if constexpr (Parts == 2) {
                        nvfp4Dequant8Fast(u1, sc1, b);
                        mma8(acc[0][1], make_uint2(a0.x, a0.y), make_uint2(b.x, b.y));
                        mma8(acc[0][1], make_uint2(a0.z, a0.w), make_uint2(b.z, b.w));
                        if constexpr (Tiles == 2) {
                            mma8(acc[1][1], make_uint2(a1.x, a1.y), make_uint2(b.x, b.y));
                            mma8(acc[1][1], make_uint2(a1.z, a1.w), make_uint2(b.z, b.w));
                        }
                    }
                };
                do8(w0a, w1a, 0);
                do8(w0b, w1b, 8);
            };
            doHalf(wb0.x, wb0.y, uint8_t(sb0 & 0xffu), wb1.x, wb1.y, uint8_t(sb1 & 0xffu), 0);
            doHalf(wb0.z, wb0.w, uint8_t(sb0 >> 8), wb1.z, wb1.w, uint8_t(sb1 >> 8), 16);
        }
    }

    // Store adjacent projection results as float2. Pad each warp row by one pair.
    constexpr bool paired = projection || Gather || (shard && Fixed == F);
    __shared__ __align__(8) float sums[Parts][Warps][Rows * 8 + (paired ? 2 : 0)];
    if constexpr (paired) {
#pragma unroll
        for (int p = 0; p < Parts; p++) {
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                float a = acc[0][p][i], b = acc[0][p][i + 1];
                a += __shfl_xor_sync(0xffffffffu, a, 4);
                a += __shfl_xor_sync(0xffffffffu, a, 8);
                b += __shfl_xor_sync(0xffffffffu, b, 4);
                b += __shfl_xor_sync(0xffffffffu, b, 8);
                int rr = (r & 5) + (i & 2), cc = (r & 2) + (i & 4);
                if (octet == 0)
                    *reinterpret_cast<float2 *>(&sums[p][warp][rr * 8 + cc]) = make_float2(a, b);
            }
        }
    } else {
#pragma unroll
        for (int p = 0; p < Parts; ++p)
#pragma unroll
            for (int t = 0; t < Tiles; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float v = acc[t][p][i];
                    v += __shfl_xor_sync(0xffffffffu, v, 4);
                    v += __shfl_xor_sync(0xffffffffu, v, 8);
                    int rr = (r & 5) + (i & 2), cc = (r & 2) + (i & 5);
                    if (octet == 0)
                        sums[p][warp][t * 64 + rr * 8 + cc] = v;
                }
    }
    __syncthreads();
    const float scFinal = scale2 * 256.f;
    int i = threadIdx.x, rr = blockIdx.y * Rows + (i >> 3);
    if (i < Rows * 8) {
        if constexpr (TwoCols) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                float v = 0.f;
#pragma unroll
                for (int j = 0; j < Warps; ++j)
                    v += sums[p][j][i];
                B res = B(v * scFinal);
                unsigned u = *reinterpret_cast<const uint16_t *>(&res);
                unsigned u1 = __shfl_down_sync(0xffffffffu, u, 1, 8);
                unsigned p0 = u | (u1 << 16);
                unsigned p1 = __shfl_down_sync(0xffffffffu, p0, 2, 8);
                unsigned p2 = __shfl_down_sync(0xffffffffu, p0, 4, 8);
                unsigned p3 = __shfl_down_sync(0xffffffffu, p1, 4, 8);
                if ((i & 7) == 0 && rr < m) {
                    uint4 vec = make_uint4(p0, p1, p2, p3);
                    int idx = rr * stride + base + p * 8;
                    if (out)
                        *reinterpret_cast<uint4 *>(out + idx) = vec;
                    if (mirror) {
                        if constexpr (Push)
                            sendVec16(mirror + idx, vec);
                        else
                            *reinterpret_cast<uint4 *>(mirror + idx) = vec;
                    }
                }
            }
        } else {
            float v[Parts]{};
#pragma unroll
            for (int p = 0; p < Parts; ++p)
#pragma unroll
                for (int j = 0; j < Warps; ++j)
                    v[p] += sums[p][j][i];
            B result;
            if constexpr (Product) {
                result = product(v[0] * scFinal, v[1] * scFinal);
                __half h = __float2half(float(result));
                result = *reinterpret_cast<B *>(&h);
            } else {
                result = B(v[0] * scFinal);
            }
            unsigned u = *reinterpret_cast<const uint16_t *>(&result);
            unsigned u1 = __shfl_down_sync(0xffffffffu, u, 1, 8);
            unsigned p0 = u | (u1 << 16);
            unsigned p1 = __shfl_down_sync(0xffffffffu, p0, 2, 8);
            unsigned p2 = __shfl_down_sync(0xffffffffu, p0, 4, 8);
            unsigned p3 = __shfl_down_sync(0xffffffffu, p1, 4, 8);
            if ((i & 7) == 0 && rr < m) {
                uint4 vec = make_uint4(p0, p1, p2, p3);
                int idx = rr * stride + base;
                if (out)
                    *reinterpret_cast<uint4 *>(out + idx) = vec;
                if (mirror) {
                    if constexpr (Push)
                        sendVec16(mirror + idx, vec);
                    else
                        *reinterpret_cast<uint4 *>(mirror + idx) = vec;
                }
                if constexpr (Product || (Push && (Fixed == F || Fixed == Q))) {
                    if constexpr (Push) {
                        if (fan.left) {
                            sendVec16(fan.left + idx, vec);
                            sendVec16(fan.right + idx, vec);
                        }
                    } else {
                        fan.send(idx, vec);
                    }
                }
            }
        }
    }
}
