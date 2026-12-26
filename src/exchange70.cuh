#pragma once

// Keep the BF16 result in the high half of the register. The retained low
// bit breaks halfway ties to even. Match the CUDA canonical BF16 NaN.
__device__ __forceinline__ float voltaRoundBF(float x) {
    unsigned u = __float_as_uint(x);
    unsigned rounded = u + 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(isnan(x) ? 0x7fff0000u : rounded & 0xffff0000u);
}
__device__ __forceinline__ __nv_bfloat162 voltaRoundBF2(float x, float y) {
    unsigned lo = __float_as_uint(voltaRoundBF(x)), hi = __float_as_uint(voltaRoundBF(y));
    unsigned v = __byte_perm(lo, hi, 0x7632);
    return *reinterpret_cast<__nv_bfloat162 *>(&v);
}

// The ready indication and the data are the same atomic, system-scope
// access. No separate flag or ordering between different words is needed.
// The FP32-to-BF16 conversions here quiet NaNs, so a signalling NaN word
// is unreachable. XOR maps that reserved word to a zero-initialized slot.
constexpr uint64_t EmptyWord = 0x7f817f817f817f81ULL;
__device__ __forceinline__ void sendWord(uint64_t *slot, uint64_t data) {
    uint64_t word = data ^ EmptyWord;
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(slot), "l"(word) : "memory");
}

__device__ __forceinline__ uint64_t takeWord(uint64_t *slot) {
    uint64_t word;
    long long start = clock64();
    do {
        asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(word) : "l"(slot) : "memory");
        // A missing peer must fail the launch instead of spinning forever.
        if (clock64() - start > 3000000000LL)
            __trap();
    } while (!word);
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(slot), "l"(uint64_t(0)) : "memory");
    return word ^ EmptyWord;
}

constexpr unsigned EmptyWord32 = 0x7f817f81u;
__device__ __forceinline__ void sendVec16(void *slot, uint4 v) {
    auto *p = reinterpret_cast<unsigned *>(slot);
    asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x ^ EmptyWord32),
                 "r"(v.y ^ EmptyWord32), "r"(v.z ^ EmptyWord32), "r"(v.w ^ EmptyWord32)
                 : "memory");
}

__device__ __forceinline__ uint4 takeVec16(void *slot) {
    auto *p = reinterpret_cast<unsigned *>(slot);
    uint4 a;
    long long start = clock64();
    do {
        asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
                     : "l"(p)
                     : "memory");
        if (clock64() - start > 3000000000LL)
            __trap();
    } while (!(a.x && a.y && a.z && a.w));
    asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(0), "r"(0), "r"(0), "r"(0)
                 : "memory");
    return make_uint4(a.x ^ EmptyWord32, a.y ^ EmptyWord32, a.z ^ EmptyWord32, a.w ^ EmptyWord32);
}
