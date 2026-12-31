// An E2M1 value times its E4M3 block scale is exact in FP16 and BF16.
#pragma once
namespace nv {
__device__ __forceinline__ __half2 scale(uint8_t code) {
    // Interpret E4M3 as binary16 scaled by 1/256 (including subnormals).
    // Put the compensating factor in the magnitude table below.
    return __half2half2(__ushort_as_half(((code & 127u) << 7) | ((code & 128u) << 8)));
}
__device__ __forceinline__ unsigned highBytes(unsigned v) {
    // Four E2M1 magnitudes per permutation. Every scaled value has a zero
    // low byte. Scatter the sign bits before expanding to half2 pairs.
    unsigned mag = __byte_perm(0x5e5c5800u, 0x66646260u, v & 0x7777u);
    return mag | (__byte_perm(v << 4, v, 0x5140) & 0x80808080u);
}
__device__ __forceinline__ unsigned pair(unsigned high, unsigned sel, __half2 s) {
    unsigned bits = __byte_perm(high, 0, sel);
    __half2 v;
    memcpy(&v, &bits, sizeof(v));
    v = __hmul2(v, s);
    memcpy(&bits, &v, sizeof(v));
    return bits;
}
__device__ __forceinline__ uint4 unpack(unsigned v, __half2 s) {
    unsigned lo = highBytes(v), hi = highBytes(v >> 16);
    return make_uint4(pair(lo, 0x1404, s), pair(lo, 0x3424, s), pair(hi, 0x1404, s), pair(hi, 0x3424, s));
}
__global__ void importTiles(const uint4 *codes, const uint16_t *scales, NvTile *dst, int groups, int rows) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= rows * groups)
        return;
    int row = id / groups, g = id % groups;
    auto &tile = dst[(row / 16) * groups + g];
    *reinterpret_cast<uint4 *>(tile.q[row % 16]) = codes[id];
    *reinterpret_cast<uint16_t *>(tile.scale[row % 16]) = scales[id];
}
__device__ __forceinline__ uint4 fragment(const NvTile &tile, int row, int lane, float factor = 1.f) {
    auto v = unpack(reinterpret_cast<const unsigned *>(tile.q[row])[lane], scale(tile.scale[row][lane / 2]));
    uint4 result;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 x = __half22float2(reinterpret_cast<__half2 *>(&v)[j]);
#ifdef FASTMUSE_SM75
        reinterpret_cast<__nv_bfloat162 *>(&result)[j] = floats2Bf162RnFast(x.x * factor, x.y * factor);
#else
        reinterpret_cast<__nv_bfloat162 *>(&result)[j] = __floats2bfloat162_rn(x.x * factor, x.y * factor);
#endif
    }
    return result;
}
__global__ void embed(const NvTile *table, float factor, const Row *rows, B *y, int width,
                      const B *features, int limit) {
    int r = blockIdx.x;
    if (!width && copyFeature(rows[r], y + r * H, features, limit))
        return;
    int id = width ? (r % width ? Mask : rows[r / width].id) : rows[r].id;
    for (int i = threadIdx.x; i < H / 8; i += blockDim.x) {
        auto &tile = table[(id / 16) * (H / 32) + i / 4];
        reinterpret_cast<uint4 *>(y)[r * (H / 8) + i] = fragment(tile, id % 16, i % 4, factor);
    }
}
} // namespace nv
void loadNvTiles(const void *src, void *dst, int groups, int rows, cudaStream_t stream) {
    auto codes = static_cast<const uint4 *>(src);
    auto scales = reinterpret_cast<const uint16_t *>(codes + rows * groups);
    nv::importTiles<<<(rows * groups + 255) / 256, 256, 0, stream>>>(codes, scales, static_cast<NvTile *>(dst),
                                                                     groups, rows);
    GPU(cudaGetLastError());
}
void nvEmbedding(Device &rank, const Device &d, const Row *rows, B *dst, int m, int width) {
    auto *base = reinterpret_cast<const NvTile *>(d.model.embed);
    nv::embed<<<m, 256, 0, rank.stream>>>(base, d.nvScales.at(base), rows, dst, width,
                                            d.vision.features, d.vision.limit);
}

template <bool NV> __device__ __forceinline__ uint4 projectionChunk(const uint8_t *p) {
    if constexpr (NV) {
        auto v = __ldg(reinterpret_cast<const uint2 *>(p));
        return make_uint4(v.x, 0, v.y, 0);
    }
    return __ldg(reinterpret_cast<const uint4 *>(p));
}
