#pragma once

#include "core/math.cuh"
#include "sampling/sobol_tables.cuh"

#include <cstdint>

namespace pbrt {

PBRT_HD uint32_t HashU32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

PBRT_HD uint32_t HashCombine(uint32_t a, uint32_t b) {
    return HashU32(a ^ (b * 0x9e3779b9u + 0x85ebca6bu));
}

PBRT_HD uint32_t ReverseBits32(uint32_t n) {
#if defined(__CUDA_ARCH__)
    return __brev(n);
#else
    n = ((n & 0x55555555u) << 1) | ((n & 0xaaaaaaaau) >> 1);
    n = ((n & 0x33333333u) << 2) | ((n & 0xccccccccu) >> 2);
    n = ((n & 0x0f0f0f0fu) << 4) | ((n & 0xf0f0f0f0u) >> 4);
    n = ((n & 0x00ff00ffu) << 8) | ((n & 0xff00ff00u) >> 8);
    return (n << 16) | (n >> 16);
#endif
}

// Laine-Karras Owen scrambling in base 2 (Burley 2020)
PBRT_HD uint32_t LaineKarrasPermutation(uint32_t x, uint32_t seed) {
    x += seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return x;
}

PBRT_HD uint32_t OwenScramble(uint32_t x, uint32_t seed) {
    return ReverseBits32(LaineKarrasPermutation(ReverseBits32(x), seed));
}

// PBRT v4 2D Morton interleaving for ZSobol blue-noise sample ordering
PBRT_HD uint32_t EncodeMorton2D(uint32_t x, uint32_t y) {
    auto splitBits = [](uint32_t v) -> uint32_t {
        v &= 0x0000FFFFu;
        v = (v | (v << 8u)) & 0x00FF00FFu;
        v = (v | (v << 4u)) & 0x0F0F0F0Fu;
        v = (v | (v << 2u)) & 0x33333333u;
        v = (v | (v << 1u)) & 0x55555555u;
        return v;
    };
    return splitBits(x) | (splitBits(y) << 1u);
}

// Base-4 Owen-permuted Morton index per PBRT v4 ZSobolSampler (Pharr et al.)
PBRT_HD uint32_t ZSobolSampleIndex(uint32_t x, uint32_t y, uint32_t sampleIdx,
                                   uint32_t log2Spp = 8u, uint32_t seed = 0x517CC1B7u) {
    uint32_t morton = EncodeMorton2D(x & 0xFFu, y & 0xFFu);
    uint32_t shift = (log2Spp > 16u) ? 16u : log2Spp;
    uint32_t epoch = (shift < 32u) ? (sampleIdx >> shift) : 0u;
    uint32_t effSeed = (epoch == 0u) ? seed : HashCombine(seed, epoch * 0x9E3779B9u + 0x85EBCA6Bu);
    uint32_t sampleIndex = (morton << shift) | (sampleIdx & ((1u << shift) - 1u));
    if (epoch != 0u) {
        sampleIndex ^= HashCombine(epoch, morton);
    }
    // Apply 4-ary Owen digit permutations top-down over bit pairs
    uint32_t s = 0u;
    uint32_t nDigits = (shift + 16u + 1u) / 2u;
    if (nDigits > 16u) nDigits = 16u;
    for (int d = static_cast<int>(nDigits) - 1; d >= 0; --d) {
        uint32_t digitShift = static_cast<uint32_t>(d * 2);
        uint32_t digit = (sampleIndex >> digitShift) & 3u;
        uint32_t higher = sampleIndex >> (digitShift + 2u);
        uint32_t h = HashCombine(effSeed ^ static_cast<uint32_t>(d), higher);
        // Deterministic 4-element permutation via LCG shuffle of {0,1,2,3}
        uint32_t perm = ((digit ^ (h & 3u)) + ((h >> 2u) & 3u)) & 3u;
        s |= (perm << digitShift);
    }
    return s;
}

#if defined(__CUDACC__)
static __device__ __constant__ uint32_t kSobolDirs64Device[64][32] = PBRT_SOBOL_DIRS64_INIT;
#endif
inline constexpr uint32_t kSobolDirs64Host[64][32] = PBRT_SOBOL_DIRS64_INIT;

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    uint32_t
    SobolRaw(uint32_t index, uint32_t dim) {
    uint32_t d = dim & 63u;
    if (d == 0u) {
        return ReverseBits32(index);
    }
    uint32_t result = 0u;
#if defined(__CUDA_ARCH__)
    while (index != 0u) {
        uint32_t c = static_cast<uint32_t>(__ffs(static_cast<int>(index)) - 1);
        result ^= kSobolDirs64Device[d][c];
        index &= (index - 1u);
    }
#else
    uint32_t c = 0u;
    while (index != 0u) {
        if (index & 1u) {
            result ^= kSobolDirs64Host[d][c];
        }
        index >>= 1u;
        ++c;
    }
#endif
    return result;
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    float
    SobolSample1D(uint32_t sampleIdx, uint32_t dim, uint32_t pixelSeed) {
    uint32_t idx = OwenScramble(sampleIdx, HashCombine(pixelSeed, 0xA511E9B3u));
    uint32_t raw = SobolRaw(idx, dim & 63u);
    uint32_t scrambled = OwenScramble(raw, HashCombine(pixelSeed, dim + 1u));
    return fminf(static_cast<float>(scrambled) * 2.3283064365386963e-10f, 0.99999994f);
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    Vec2f
    SobolSample2D(uint32_t sampleIdx, uint32_t dimPair, uint32_t pixelSeed) {
    uint32_t d0 = (dimPair * 2u) & 63u;
    uint32_t d1 = (dimPair * 2u + 1u) & 63u;
    uint32_t pairSeed = HashCombine(pixelSeed, dimPair + 17u);
    uint32_t idx = OwenScramble(sampleIdx, HashCombine(pairSeed, 0x63D83595u));
    uint32_t r0 = OwenScramble(SobolRaw(idx, d0), HashCombine(pairSeed, 1u));
    uint32_t r1 = OwenScramble(SobolRaw(idx, d1), HashCombine(pairSeed, 2u));
    return {fminf(static_cast<float>(r0) * 2.3283064365386963e-10f, 0.99999994f),
            fminf(static_cast<float>(r1) * 2.3283064365386963e-10f, 0.99999994f)};
}

} // namespace pbrt
