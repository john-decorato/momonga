#pragma once

#include "core/math.cuh"
#include "sampling/sobol_tables.cuh"

#include <cstdint>

namespace pbrt {

inline constexpr uint32_t kSobolNumDims = 256u;
inline constexpr uint32_t kZSobolGlobalSeed = 0x517CC1B7u;

enum class SamplerType : uint8_t {
    kZSobol = 0,
    kOwenSobol = 1,
    kIndependent = 2,
};

PBRT_HD uint32_t PackSamplerConfig(SamplerType type, uint32_t log2Spp) {
    uint32_t s = (log2Spp > 16u) ? 16u : log2Spp;
    return (static_cast<uint32_t>(type) & 0xFFu) | ((s & 0xFFu) << 8u);
}

PBRT_HD SamplerType UnpackSamplerType(uint32_t cfg) {
    return static_cast<SamplerType>(cfg & 0xFFu);
}

PBRT_HD uint32_t UnpackSamplerLog2Spp(uint32_t cfg) {
    return (cfg >> 8u) & 0xFFu;
}

PBRT_HD uint32_t CeilLog2U32(uint32_t v) {
    if (v <= 1u) return 0u;
    uint32_t r = 0u;
    uint32_t p = 1u;
    while (p < v && r < 16u) {
        p <<= 1u;
        ++r;
    }
    return r;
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

#define PBRT_BASE4_PERMS_INIT                                                                      \
    {                                                                                              \
        {0u, 1u, 2u, 3u}, {0u, 1u, 3u, 2u}, {0u, 2u, 1u, 3u}, {0u, 2u, 3u, 1u}, {0u, 3u, 1u, 2u},  \
        {0u, 3u, 2u, 1u}, {1u, 0u, 2u, 3u}, {1u, 0u, 3u, 2u}, {1u, 2u, 0u, 3u}, {1u, 2u, 3u, 0u},  \
        {1u, 3u, 0u, 2u}, {1u, 3u, 2u, 0u}, {2u, 0u, 1u, 3u}, {2u, 0u, 3u, 1u}, {2u, 1u, 0u, 3u},  \
        {2u, 1u, 3u, 0u}, {2u, 3u, 0u, 1u}, {2u, 3u, 1u, 0u}, {3u, 0u, 1u, 2u}, {3u, 0u, 2u, 1u},  \
        {3u, 1u, 0u, 2u}, {3u, 1u, 2u, 0u}, {3u, 2u, 0u, 1u}, {3u, 2u, 1u, 0u},                    \
    }

#if defined(__CUDACC__)
static __device__ __constant__ uint8_t kBase4PermsDevice[24][4] = PBRT_BASE4_PERMS_INIT;
static __device__ __constant__ uint32_t kSobolDirs256Device[256][32] = PBRT_SOBOL_DIRS256_INIT;
#endif
inline constexpr uint8_t kBase4PermsHost[24][4] = PBRT_BASE4_PERMS_INIT;
inline constexpr uint32_t kSobolDirs256Host[256][32] = PBRT_SOBOL_DIRS256_INIT;

#undef PBRT_BASE4_PERMS_INIT

// Base-4 Owen-permuted Morton index per PBRT v4 ZSobolSampler (Pharr et al.)
// Must be called with a frame-global seed (e.g. kZSobolGlobalSeed) to preserve cross-pixel
// blue-noise stratification across neighboring pixels in Morton order.
PBRT_HD uint32_t ZSobolSampleIndex(uint32_t x, uint32_t y, uint32_t sampleIdx,
                                   uint32_t log2Spp = 8u, uint32_t seed = kZSobolGlobalSeed) {
    uint32_t morton = EncodeMorton2D(x & 0xFFu, y & 0xFFu);
    uint32_t shift = (log2Spp > 16u) ? 16u : log2Spp;
    uint32_t epoch = (shift < 32u) ? (sampleIdx >> shift) : 0u;
    uint32_t effSeed = (epoch == 0u) ? seed : HashCombine(seed, epoch * 0x9E3779B9u + 0x85EBCA6Bu);
    uint32_t sampleMask =
        (shift == 0u) ? 0u : ((shift == 32u) ? 0xFFFFFFFFu : ((1u << shift) - 1u));
    uint32_t sampleIndex = (morton << shift) | (sampleIdx & sampleMask);

    uint32_t totalBits = 16u + shift;
    uint32_t s = 0u;
    int topPairStart = static_cast<int>(totalBits) - 2;
    for (int bitPos = topPairStart; bitPos >= 0; bitPos -= 2) {
        uint32_t digitShift = static_cast<uint32_t>(bitPos);
        uint32_t digit = (sampleIndex >> digitShift) & 3u;
        uint32_t higher = (digitShift + 2u < 32u) ? (sampleIndex >> (digitShift + 2u)) : 0u;
        uint32_t h = HashCombine(effSeed ^ digitShift, higher);
        uint32_t pIdx = h % 24u;
#if defined(__CUDA_ARCH__)
        uint32_t perm = static_cast<uint32_t>(kBase4PermsDevice[pIdx][digit]);
#else
        uint32_t perm = static_cast<uint32_t>(kBase4PermsHost[pIdx][digit]);
#endif
        s |= (perm << digitShift);
    }
    if ((totalBits & 1u) != 0u) {
        uint32_t higher = s >> 1u;
        uint32_t h = HashCombine(effSeed ^ 0xA5A5u, higher);
        s |= ((sampleIndex & 1u) ^ (h & 1u));
    }
    return s;
}

PBRT_HD_NOINLINE uint32_t SobolRaw(uint32_t index, uint32_t dim) {
    uint32_t d = dim & 255u;
    if (d == 0u) {
        return ReverseBits32(index);
    }
    uint32_t result = 0u;
#if defined(__CUDA_ARCH__)
    while (index != 0u) {
        uint32_t c = static_cast<uint32_t>(__ffs(static_cast<int>(index)) - 1);
        result ^= kSobolDirs256Device[d][c];
        index &= (index - 1u);
    }
#else
    uint32_t c = 0u;
    while (index != 0u) {
        if (index & 1u) {
            result ^= kSobolDirs256Host[d][c];
        }
        index >>= 1u;
        ++c;
    }
#endif
    return result;
}

PBRT_HD_NOINLINE float SobolSample1D(uint32_t sampleIdx, uint32_t dim, uint32_t pixelSeed) {
    uint32_t epoch = dim >> 8u;
    uint32_t idxSeed = (epoch == 0u) ? HashCombine(pixelSeed, 0xA511E9B3u)
                                     : HashCombine(HashCombine(pixelSeed, epoch + 1u), 0xA511E9B3u);
    uint32_t idx = OwenScramble(sampleIdx, idxSeed);
    uint32_t raw = SobolRaw(idx, dim & 255u);
    uint32_t scrambled = OwenScramble(raw, HashCombine(pixelSeed, dim + 1u));
    return fminf(static_cast<float>(scrambled) * 2.3283064365386963e-10f, 0.99999994f);
}

PBRT_HD_NOINLINE Vec2f SobolSample2D(uint32_t sampleIdx, uint32_t dimPair, uint32_t pixelSeed) {
    uint32_t d0 = (dimPair * 2u) & 255u;
    uint32_t d1 = (dimPair * 2u + 1u) & 255u;
    uint32_t pairSeed = HashCombine(pixelSeed, dimPair + 17u);
    uint32_t idx = OwenScramble(sampleIdx, HashCombine(pairSeed, 0x63D83595u));
    uint32_t r0 = OwenScramble(SobolRaw(idx, d0), HashCombine(pairSeed, 1u));
    uint32_t r1 = OwenScramble(SobolRaw(idx, d1), HashCombine(pairSeed, 2u));
    return {fminf(static_cast<float>(r0) * 2.3283064365386963e-10f, 0.99999994f),
            fminf(static_cast<float>(r1) * 2.3283064365386963e-10f, 0.99999994f)};
}

// True cross-pixel blue-noise ZSobol evaluators:
// qmcIdx is already Owen-permuted across Morton pixel + sample hierarchy via ZSobolSampleIndex.
// Using globalSeed for output Owen scrambling preserves (0, m, 2)-net blue-noise correlation
// across neighboring pixels while decorrelating dimensions. When dim wraps past 256,
// Owen-scrambling qmcIdx per 256-dim epoch breaks dyadic half-locking across epochs while
// preserving stratification.
PBRT_HD_NOINLINE float ZSobolSample1D(uint32_t qmcIdx, uint32_t dim,
                                      uint32_t globalSeed = kZSobolGlobalSeed) {
    uint32_t epoch = dim >> 8u;
    uint32_t epochSeed = HashCombine(globalSeed, epoch + 1u);
    uint32_t idx =
        (epoch == 0u) ? qmcIdx : OwenScramble(qmcIdx, HashCombine(epochSeed, 0xA511E9B3u));
    uint32_t raw = SobolRaw(idx, dim & 255u);
    uint32_t scrambled = OwenScramble(raw, HashCombine(epochSeed, (dim & 255u) + 1u));
    return fminf(static_cast<float>(scrambled) * 2.3283064365386963e-10f, 0.99999994f);
}

PBRT_HD_NOINLINE Vec2f ZSobolSample2D(uint32_t qmcIdx, uint32_t dimPair,
                                      uint32_t globalSeed = kZSobolGlobalSeed) {
    uint32_t d0 = (dimPair * 2u) & 255u;
    uint32_t d1 = (dimPair * 2u + 1u) & 255u;
    uint32_t epoch = (dimPair * 2u) >> 8u;
    uint32_t epochSeed = HashCombine(globalSeed, epoch + 1u);
    uint32_t idx =
        (epoch == 0u) ? qmcIdx : OwenScramble(qmcIdx, HashCombine(epochSeed, 0xA511E9B3u));
    uint32_t r0 = OwenScramble(SobolRaw(idx, d0), HashCombine(epochSeed, d0 + 1u));
    uint32_t r1 = OwenScramble(SobolRaw(idx, d1), HashCombine(epochSeed, d1 + 1u));
    return {fminf(static_cast<float>(r0) * 2.3283064365386963e-10f, 0.99999994f),
            fminf(static_cast<float>(r1) * 2.3283064365386963e-10f, 0.99999994f)};
}

PBRT_HD_NOINLINE uint32_t ComputeSampleKey(uint32_t pix, uint32_t width, uint32_t sampleIdx,
                                           uint32_t samplerCfg) {
    if (UnpackSamplerType(samplerCfg) == SamplerType::kZSobol) {
        uint32_t w = (width > 0u) ? width : 1u;
        return ZSobolSampleIndex(pix % w, pix / w, sampleIdx, UnpackSamplerLog2Spp(samplerCfg),
                                 kZSobolGlobalSeed);
    }
    return sampleIdx;
}

PBRT_HD_NOINLINE float SampleQmc1D(uint32_t sampleKey, uint32_t dim, uint32_t pixelSeed,
                                   uint32_t samplerCfg) {
    SamplerType st = UnpackSamplerType(samplerCfg);
    if (st == SamplerType::kZSobol) {
        return ZSobolSample1D(sampleKey, dim, kZSobolGlobalSeed);
    }
    if (st == SamplerType::kOwenSobol) {
        return SobolSample1D(sampleKey, dim, pixelSeed);
    }
    uint32_t h = HashCombine(HashCombine(pixelSeed, sampleKey), dim + 0x63D83595u);
    return fminf(static_cast<float>(h) * 2.3283064365386963e-10f, 0.99999994f);
}

PBRT_HD_NOINLINE Vec2f SampleQmc2D(uint32_t sampleKey, uint32_t dimPair, uint32_t pixelSeed,
                                   uint32_t samplerCfg) {
    SamplerType st = UnpackSamplerType(samplerCfg);
    if (st == SamplerType::kZSobol) {
        return ZSobolSample2D(sampleKey, dimPair, kZSobolGlobalSeed);
    }
    if (st == SamplerType::kOwenSobol) {
        return SobolSample2D(sampleKey, dimPair, pixelSeed);
    }
    uint32_t base = HashCombine(pixelSeed, sampleKey);
    uint32_t h0 = HashCombine(base, dimPair * 2u + 0x9E3779B9u);
    uint32_t h1 = HashCombine(base, dimPair * 2u + 0x85EBCA6Bu);
    return {fminf(static_cast<float>(h0) * 2.3283064365386963e-10f, 0.99999994f),
            fminf(static_cast<float>(h1) * 2.3283064365386963e-10f, 0.99999994f)};
}

} // namespace pbrt
