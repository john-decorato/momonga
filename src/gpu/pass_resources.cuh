#pragma once

#include "accel/bvh_common.cuh"
#include "core/math.cuh"

#include <cstdint>

namespace pbrt {

struct RenderTile {
    uint32_t x = 0u;
    uint32_t y = 0u;
    uint32_t w = 0u;
    uint32_t h = 0u;
};

struct RenderCropWindow {
    float xMin = 0.0f;
    float xMax = 1.0f;
    float yMin = 0.0f;
    float yMax = 1.0f;

    PBRT_HD bool IsFullFrame() const {
        return xMin <= 0.0f && xMax >= 1.0f && yMin <= 0.0f && yMax >= 1.0f;
    }

    PBRT_HD RenderTile ToPixelTile(uint32_t w, uint32_t h) const {
        if (w == 0u || h == 0u) return RenderTile{0u, 0u, 0u, 0u};
        float cx0 = Clamp(xMin, 0.0f, 1.0f);
        float cx1 = Clamp(xMax, 0.0f, 1.0f);
        float cy0 = Clamp(yMin, 0.0f, 1.0f);
        float cy1 = Clamp(yMax, 0.0f, 1.0f);
        if (cx1 <= cx0 || cy1 <= cy0) return RenderTile{0u, 0u, 0u, 0u};
        uint32_t tx0 = static_cast<uint32_t>(floorf(cx0 * static_cast<float>(w)));
        uint32_t tx1 = static_cast<uint32_t>(ceilf(cx1 * static_cast<float>(w)));
        uint32_t ty0 = static_cast<uint32_t>(floorf(cy0 * static_cast<float>(h)));
        uint32_t ty1 = static_cast<uint32_t>(ceilf(cy1 * static_cast<float>(h)));
        if (tx0 > w) tx0 = w;
        if (tx1 > w) tx1 = w;
        if (ty0 > h) ty0 = h;
        if (ty1 > h) ty1 = h;
        if (tx1 <= tx0 || ty1 <= ty0) return RenderTile{0u, 0u, 0u, 0u};
        return RenderTile{tx0, ty0, tx1 - tx0, ty1 - ty0};
    }
};

enum LpeSymbol : uint8_t {
    kLpeCamera = 0u,
    kLpeReflectDiffuse = 1u,
    kLpeTransmitDiffuse = 2u,
    kLpeReflectGlossy = 3u,
    kLpeTransmitGlossy = 4u,
    kLpeReflectSpecular = 5u,
    kLpeTransmitSpecular = 6u,
    kLpeVolume = 7u,
    kLpeLightArea = 8u,
    kLpeLightPunctual = 9u,
    kLpeLightEnv = 10u,
    kLpeSymbolCount = 11u,
};

inline constexpr uint32_t kMaxLightGroups = 16u;
inline constexpr uint32_t kMaxLpeAovs = 16u;
inline constexpr uint32_t kMaxLpeDfaStates = 128u;
inline constexpr uint8_t kLpeDeadState = 0xFFu;
inline constexpr uint32_t kCryptoMaxSlots = 8u;
inline constexpr uint32_t kCryptoRanksPerLayer = 2u;
inline constexpr uint32_t kCryptoLayerCount = 3u;

struct alignas(16) GpuLpeDfa {
    uint8_t transitions[kMaxLpeDfaStates * kLpeSymbolCount]{};
    uint16_t acceptMask[kMaxLpeDfaStates]{};
    uint16_t aovGroupMask[kMaxLpeAovs]{};
    uint32_t stateCount = 0u;
    uint32_t aovCount = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
};
static_assert(sizeof(GpuLpeDfa) == 1712u, "GpuLpeDfa must be 1712 bytes");
static_assert(alignof(GpuLpeDfa) == 16u, "GpuLpeDfa must be 16-byte aligned");

PBRT_HD uint8_t StepLpeDfa(const GpuLpeDfa* dfa, uint8_t state, uint8_t sym) {
    if (dfa == nullptr || state == kLpeDeadState || state >= dfa->stateCount ||
        sym >= kLpeSymbolCount) {
        return kLpeDeadState;
    }
    return dfa->transitions[static_cast<uint32_t>(state) * kLpeSymbolCount + sym];
}

PBRT_HD uint16_t EvalLpeAcceptMask(const GpuLpeDfa* dfa, uint8_t state, uint8_t lightSym,
                                   uint32_t lightGroup) {
    if (dfa == nullptr || dfa->aovCount == 0u) return 0u;
    uint8_t nextS = StepLpeDfa(dfa, state, lightSym);
    if (nextS == kLpeDeadState || nextS >= dfa->stateCount) return 0u;
    uint16_t raw = dfa->acceptMask[nextS];
    if (raw == 0u) return 0u;
    uint32_t grpBit = 1u << (lightGroup & 15u);
    uint16_t out = 0u;
    uint32_t nAov = (dfa->aovCount < kMaxLpeAovs) ? dfa->aovCount : kMaxLpeAovs;
    for (uint32_t k = 0u; k < nAov; ++k) {
        uint16_t bit = static_cast<uint16_t>(1u << k);
        if ((raw & bit) != 0u && (dfa->aovGroupMask[k] & grpBit) != 0u) {
            out |= bit;
        }
    }
    return out;
}

PBRT_HD uint32_t PackPassTag(uint32_t lightGroupId, uint16_t lpeAcceptMask) {
    return (lightGroupId & 0xFFu) | (static_cast<uint32_t>(lpeAcceptMask) << 8u);
}

PBRT_HD uint32_t UnpackPassTagGroup(uint32_t passTag) {
    return passTag & 0xFFu;
}

PBRT_HD uint16_t UnpackPassTagLpeMask(uint32_t passTag) {
    return static_cast<uint16_t>((passTag >> 8u) & 0xFFFFu);
}

PBRT_HD uint8_t ClassifyBsdfLpeSymbol(bool isDelta, bool isDiffuse, bool isTransmission) {
    if (isDelta) {
        return isTransmission ? kLpeTransmitSpecular : kLpeReflectSpecular;
    }
    if (isDiffuse) {
        return isTransmission ? kLpeTransmitDiffuse : kLpeReflectDiffuse;
    }
    return isTransmission ? kLpeTransmitGlossy : kLpeReflectGlossy;
}

PBRT_HD uint32_t CryptoRotl32(uint32_t x, uint32_t r) {
    return (x << r) | (x >> (32u - r));
}

PBRT_HD uint32_t CryptoMurmurHash3_32(const char* key, uint32_t len, uint32_t seed = 0u) {
    const uint8_t* data = reinterpret_cast<const uint8_t*>(key);
    const uint32_t nblocks = len / 4u;
    uint32_t h1 = seed;
    constexpr uint32_t c1 = 0xCC9E2D51u;
    constexpr uint32_t c2 = 0x1B873593u;
    for (uint32_t i = 0u; i < nblocks; ++i) {
        uint32_t base = i * 4u;
        uint32_t k1 = static_cast<uint32_t>(data[base + 0u]) |
                      (static_cast<uint32_t>(data[base + 1u]) << 8u) |
                      (static_cast<uint32_t>(data[base + 2u]) << 16u) |
                      (static_cast<uint32_t>(data[base + 3u]) << 24u);
        k1 *= c1;
        k1 = CryptoRotl32(k1, 15u);
        k1 *= c2;
        h1 ^= k1;
        h1 = CryptoRotl32(h1, 13u);
        h1 = h1 * 5u + 0xE6546B64u;
    }
    const uint8_t* tail = data + nblocks * 4u;
    uint32_t k1 = 0u;
    uint32_t rem = len & 3u;
    if (rem == 3u) k1 ^= static_cast<uint32_t>(tail[2]) << 16u;
    if (rem >= 2u) k1 ^= static_cast<uint32_t>(tail[1]) << 8u;
    if (rem >= 1u) {
        k1 ^= static_cast<uint32_t>(tail[0]);
        k1 *= c1;
        k1 = CryptoRotl32(k1, 15u);
        k1 *= c2;
        h1 ^= k1;
    }
    h1 ^= len;
    h1 ^= h1 >> 16u;
    h1 *= 0x85EBCA6Bu;
    h1 ^= h1 >> 13u;
    h1 *= 0xC2B2AE35u;
    h1 ^= h1 >> 16u;
    return h1;
}

PBRT_HD uint32_t CryptoHashToFloatBits(uint32_t hash) {
    uint32_t e = (hash >> 23u) & 0xFFu;
    if (e == 0u || e == 0xFFu) {
        hash ^= (1u << 23u);
    }
    return hash;
}

PBRT_HD float CryptoBitsToFloat(uint32_t bits) {
    return BitsToFloat(bits);
}

PBRT_HD uint32_t CryptoHashFallbackId(bool isMaterial, uint32_t id) {
    char buf[32];
    uint32_t len = 0u;
    uint32_t v = id;
    if (isMaterial) {
        const char pfx[9] = {'m', 'a', 't', 'e', 'r', 'i', 'a', 'l', '_'};
        for (uint32_t i = 0u; i < 9u; ++i)
            buf[len++] = pfx[i];
    } else if ((id & 0x40000000u) != 0u) {
        const char pfx[6] = {'l', 'i', 'g', 'h', 't', '_'};
        for (uint32_t i = 0u; i < 6u; ++i)
            buf[len++] = pfx[i];
        uint32_t raw = id & 0x3FFFFFFFu;
        v = (raw > 0u) ? (raw - 1u) : 0u;
    } else {
        const char pfx[7] = {'o', 'b', 'j', 'e', 'c', 't', '_'};
        for (uint32_t i = 0u; i < 7u; ++i)
            buf[len++] = pfx[i];
    }
    char digits[12];
    uint32_t dlen = 0u;
    do {
        digits[dlen++] = static_cast<char>('0' + (v % 10u));
        v /= 10u;
    } while (v > 0u && dlen < 12u);
    for (uint32_t i = 0u; i < dlen; ++i) {
        buf[len++] = digits[dlen - 1u - i];
    }
    return CryptoHashToFloatBits(CryptoMurmurHash3_32(buf, len, 0u));
}

enum PassAovFlags : uint32_t {
    kPassAovNone = 0u,
    kPassAovAlpha = 1u << 0u,
    kPassAovShadowCatcher = 1u << 1u,
    kPassAovLightGroups = 1u << 2u,
    kPassAovLpe = 1u << 3u,
    kPassAovCryptomatte = 1u << 4u,
};

struct alignas(16) GpuPassFilmView {
    float* alphaAccum = nullptr;
    float* linearAlpha = nullptr;
    float* scLitR = nullptr;
    float* scLitG = nullptr;
    float* scLitB = nullptr;
    float* scUnoccR = nullptr;
    float* scUnoccG = nullptr;
    float* scUnoccB = nullptr;
    float* scBgR = nullptr;
    float* scBgG = nullptr;
    float* scBgB = nullptr;
    uint32_t* scSamples = nullptr;
    float* linearShadowCatcher = nullptr;
    float* lightGroupAccum = nullptr;
    float* linearLightGroups = nullptr;
    float* lpeAccum = nullptr;
    float* linearLpe = nullptr;
    const GpuLpeDfa* lpeDfa = nullptr;
    uint2* cryptoObjSlots = nullptr;
    uint2* cryptoMatSlots = nullptr;
    float* linearCryptoObj = nullptr;
    float* linearCryptoMat = nullptr;
    const uint32_t* objectCryptoHashes = nullptr;
    const uint32_t* materialCryptoHashes = nullptr;
    uint32_t passAovFlags = 0u;
    uint32_t objectCryptoHashCount = 0u;
    uint32_t materialCryptoHashCount = 0u;
    uint32_t lightGroupCount = 0u;
    uint32_t lpeCount = 0u;
    uint32_t filmPixelCount = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
};
static_assert(sizeof(GpuPassFilmView) == 224u, "GpuPassFilmView must be 224 bytes");
static_assert(alignof(GpuPassFilmView) == 16u, "GpuPassFilmView must be 16-byte aligned");

enum PassResourceFlags : uint32_t {
    kPassFlagNone = 0u,
    kPassFlagHasObjectVis = 1u << 0u,
    kPassFlagHasLightVis = 1u << 1u,
    kPassFlagHasLightLinks = 1u << 2u,
    kPassFlagHasShadowLinks = 1u << 3u,
    kPassFlagHasLightGroups = 1u << 4u,
};

inline constexpr uint64_t kDefaultLinkBit = 1ull;
inline constexpr uint64_t kDefaultLinkMask = ~0ull;
inline constexpr uint32_t kNoLightLinkObjId = 0xFFFFFFFFu;

struct alignas(16) GpuPassResources {
    const uint8_t* objectVisMasks = nullptr;
    const uint8_t* areaLightVisMasks = nullptr;
    const uint8_t* punctualLightVisMasks = nullptr;
    const uint8_t* infiniteLightVisMasks = nullptr;
    const uint64_t* objectLightLinkBits = nullptr;
    const uint64_t* objectShadowLinkBits = nullptr;
    const uint64_t* areaLightLinkMasks = nullptr;
    const uint64_t* areaShadowLinkMasks = nullptr;
    const uint64_t* punctualLightLinkMasks = nullptr;
    const uint64_t* punctualShadowLinkMasks = nullptr;
    const uint64_t* infiniteLightLinkMasks = nullptr;
    const uint64_t* infiniteShadowLinkMasks = nullptr;
    const uint8_t* areaLightGroups = nullptr;
    const uint8_t* punctualLightGroups = nullptr;
    const uint8_t* infiniteLightGroups = nullptr;
    uint32_t objectVisMaskCount = 0u;
    uint32_t areaLightVisMaskCount = 0u;
    uint32_t punctualLightVisMaskCount = 0u;
    uint32_t infiniteLightVisMaskCount = 0u;
    uint32_t objectLightLinkCount = 0u;
    uint32_t objectShadowLinkCount = 0u;
    uint32_t areaLightLinkCount = 0u;
    uint32_t areaShadowLinkCount = 0u;
    uint32_t punctualLightLinkCount = 0u;
    uint32_t punctualShadowLinkCount = 0u;
    uint32_t infiniteLightLinkCount = 0u;
    uint32_t infiniteShadowLinkCount = 0u;
    uint32_t areaLightGroupCount = 0u;
    uint32_t punctualLightGroupCount = 0u;
    uint32_t infiniteLightGroupCount = 0u;
    uint32_t lightGroupCount = 0u;
    uint32_t passFlags = 0u;
    uint32_t pad0 = 0u;
};
static_assert(sizeof(GpuPassResources) == 192u, "GpuPassResources must be 192 bytes");
static_assert(alignof(GpuPassResources) == 16u, "GpuPassResources must be 16-byte aligned");

PBRT_HD bool LookupPassVisMask(const uint8_t* masks, uint32_t count, uint32_t idx,
                               uint8_t rayVisMask) {
    if (masks == nullptr || idx >= count) return true;
    return (masks[idx] & rayVisMask) != 0u;
}

PBRT_HD uint64_t LookupPassBitMask(const uint64_t* bits, uint32_t count, uint32_t idx,
                                   uint64_t fallback) {
    return (bits != nullptr && idx < count) ? bits[idx] : fallback;
}

PBRT_HD bool IsObjectVisible(const GpuPassResources* passRes, uint32_t objectId,
                             uint8_t rayVisMask) {
    if (passRes == nullptr || (passRes->passFlags & kPassFlagHasObjectVis) == 0u) return true;
    return LookupPassVisMask(passRes->objectVisMasks, passRes->objectVisMaskCount, objectId,
                             rayVisMask);
}

PBRT_HD bool IsAreaLightVisible(const GpuPassResources* passRes, uint32_t lightId,
                                uint8_t rayVisMask) {
    if (passRes == nullptr || (passRes->passFlags & kPassFlagHasLightVis) == 0u) return true;
    return LookupPassVisMask(passRes->areaLightVisMasks, passRes->areaLightVisMaskCount, lightId,
                             rayVisMask);
}

PBRT_HD bool IsPunctualLightVisible(const GpuPassResources* passRes, uint32_t punctualIdx,
                                    uint8_t rayVisMask) {
    if (passRes == nullptr || (passRes->passFlags & kPassFlagHasLightVis) == 0u) return true;
    return LookupPassVisMask(passRes->punctualLightVisMasks, passRes->punctualLightVisMaskCount,
                             punctualIdx, rayVisMask);
}

PBRT_HD bool IsInfiniteLightVisible(const GpuPassResources* passRes, uint32_t infIdx,
                                    uint8_t rayVisMask) {
    if (passRes == nullptr || (passRes->passFlags & kPassFlagHasLightVis) == 0u) return true;
    return LookupPassVisMask(passRes->infiniteLightVisMasks, passRes->infiniteLightVisMaskCount,
                             infIdx, rayVisMask);
}

PBRT_HD uint64_t GetObjectLightLinkBits(const GpuPassResources* passRes, uint32_t objId) {
    if (passRes == nullptr || (passRes->passFlags & kPassFlagHasLightLinks) == 0u) {
        return kDefaultLinkBit;
    }
    return LookupPassBitMask(passRes->objectLightLinkBits, passRes->objectLightLinkCount, objId,
                             kDefaultLinkBit);
}

PBRT_HD uint64_t GetObjectShadowLinkBits(const GpuPassResources* passRes, uint32_t objId) {
    if (passRes == nullptr || (passRes->passFlags & kPassFlagHasShadowLinks) == 0u) {
        return kDefaultLinkBit;
    }
    return LookupPassBitMask(passRes->objectShadowLinkBits, passRes->objectShadowLinkCount, objId,
                             kDefaultLinkBit);
}

PBRT_HD bool IsLightLinkedMask(const GpuPassResources* passRes, uint32_t objId,
                               const uint64_t* masks, uint32_t count, uint32_t lightIdx) {
    return (GetObjectLightLinkBits(passRes, objId) &
            LookupPassBitMask(masks, count, lightIdx, kDefaultLinkMask)) != 0ull;
}

PBRT_HD bool IsAreaLightLinked(const GpuPassResources* passRes, uint32_t objId, uint32_t lightId) {
    if (passRes == nullptr || (passRes->passFlags & kPassFlagHasLightLinks) == 0u ||
        objId == kNoLightLinkObjId) {
        return true;
    }
    return IsLightLinkedMask(passRes, objId, passRes->areaLightLinkMasks,
                             passRes->areaLightLinkCount, lightId);
}

PBRT_HD bool IsPunctualLightLinked(const GpuPassResources* passRes, uint32_t objId,
                                   uint32_t punctualIdx) {
    if (passRes == nullptr || (passRes->passFlags & kPassFlagHasLightLinks) == 0u ||
        objId == kNoLightLinkObjId) {
        return true;
    }
    return IsLightLinkedMask(passRes, objId, passRes->punctualLightLinkMasks,
                             passRes->punctualLightLinkCount, punctualIdx);
}

PBRT_HD bool IsInfiniteLightLinked(const GpuPassResources* passRes, uint32_t objId,
                                   uint32_t infIdx) {
    if (passRes == nullptr || (passRes->passFlags & kPassFlagHasLightLinks) == 0u ||
        objId == kNoLightLinkObjId) {
        return true;
    }
    return IsLightLinkedMask(passRes, objId, passRes->infiniteLightLinkMasks,
                             passRes->infiniteLightLinkCount, infIdx);
}

PBRT_HD uint64_t GetAreaLightShadowMask(const GpuPassResources* passRes, uint32_t lightId) {
    if (passRes == nullptr || (passRes->passFlags & kPassFlagHasShadowLinks) == 0u) {
        return kDefaultLinkMask;
    }
    return LookupPassBitMask(passRes->areaShadowLinkMasks, passRes->areaShadowLinkCount, lightId,
                             kDefaultLinkMask);
}

PBRT_HD uint64_t GetPunctualLightShadowMask(const GpuPassResources* passRes, uint32_t punctualIdx) {
    if (passRes == nullptr || (passRes->passFlags & kPassFlagHasShadowLinks) == 0u) {
        return kDefaultLinkMask;
    }
    return LookupPassBitMask(passRes->punctualShadowLinkMasks, passRes->punctualShadowLinkCount,
                             punctualIdx, kDefaultLinkMask);
}

PBRT_HD uint64_t GetInfiniteLightShadowMask(const GpuPassResources* passRes, uint32_t infIdx) {
    if (passRes == nullptr || (passRes->passFlags & kPassFlagHasShadowLinks) == 0u) {
        return kDefaultLinkMask;
    }
    return LookupPassBitMask(passRes->infiniteShadowLinkMasks, passRes->infiniteShadowLinkCount,
                             infIdx, kDefaultLinkMask);
}

PBRT_HD bool IsObjectShadowLinked(const GpuPassResources* passRes, uint32_t hitObjId,
                                  uint64_t rayShadowLinkMask) {
    if (passRes == nullptr || (passRes->passFlags & kPassFlagHasShadowLinks) == 0u) {
        return true;
    }
    return (GetObjectShadowLinkBits(passRes, hitObjId) & rayShadowLinkMask) != 0ull;
}

PBRT_HD uint32_t ClampLightGroupId(const GpuPassResources* passRes, uint32_t g) {
    uint32_t maxG = (passRes != nullptr && passRes->lightGroupCount > 0u &&
                     passRes->lightGroupCount <= kMaxLightGroups)
                        ? passRes->lightGroupCount
                        : kMaxLightGroups;
    return (g < maxG) ? g : 0u;
}

PBRT_HD uint32_t LookupLightGroup(const GpuPassResources* passRes, const uint8_t* groups,
                                  uint32_t count, uint32_t idx) {
    if (groups == nullptr || idx >= count) return 0u;
    return ClampLightGroupId(passRes, groups[idx]);
}

PBRT_HD uint32_t GetAreaLightGroup(const GpuPassResources* passRes, uint32_t lightId) {
    if (passRes == nullptr || (passRes->passFlags & kPassFlagHasLightGroups) == 0u) return 0u;
    return LookupLightGroup(passRes, passRes->areaLightGroups, passRes->areaLightGroupCount,
                            lightId);
}

PBRT_HD uint32_t GetPunctualLightGroup(const GpuPassResources* passRes, uint32_t punctualIdx) {
    if (passRes == nullptr || (passRes->passFlags & kPassFlagHasLightGroups) == 0u) return 0u;
    return LookupLightGroup(passRes, passRes->punctualLightGroups, passRes->punctualLightGroupCount,
                            punctualIdx);
}

PBRT_HD uint32_t GetInfiniteLightGroup(const GpuPassResources* passRes, uint32_t infIdx) {
    if (passRes == nullptr || (passRes->passFlags & kPassFlagHasLightGroups) == 0u) return 0u;
    return LookupLightGroup(passRes, passRes->infiniteLightGroups, passRes->infiniteLightGroupCount,
                            infIdx);
}

inline constexpr uint32_t kPathDiffuseShift = 0u;
inline constexpr uint32_t kPathDiffuseMask = 0xFu;
inline constexpr uint32_t kPathDiffuseMax = kPathDiffuseMask;
inline constexpr uint32_t kPathGlossyShift = 4u;
inline constexpr uint32_t kPathGlossyMask = 0xFu;
inline constexpr uint32_t kPathGlossyMax = kPathGlossyMask;
inline constexpr uint32_t kPathTransShift = 8u;
inline constexpr uint32_t kPathTransMask = 0xFu;
inline constexpr uint32_t kPathTransMax = kPathTransMask;
inline constexpr uint32_t kPathSssShift = 12u;
inline constexpr uint32_t kPathSssMask = 0x7u;
inline constexpr uint32_t kPathSssMax = kPathSssMask;
inline constexpr uint32_t kPathStateHasNonSpecular = 1u << 15u;
inline constexpr uint32_t kPathLpeShift = 16u;
inline constexpr uint32_t kPathLpeMask = 0xFFu;
inline constexpr float kPathRegularizeMinRoughness = 0.15f;

inline constexpr uint32_t kBounceLimitUnlimited = 63u;
inline constexpr uint32_t kBounceCtrlRegularize = 1u << 24u;
inline constexpr uint32_t kBounceCtrlDefault = 0x00FFFFFFu;

PBRT_HD uint32_t EncodeBounceLimit6(int limit, uint32_t maxReachable = kPathDiffuseMax) {
    if (limit < 0 || static_cast<uint32_t>(limit) > maxReachable) {
        return kBounceLimitUnlimited;
    }
    return static_cast<uint32_t>(limit);
}

PBRT_HD uint32_t PackBounceControl(int maxDiff, int maxGloss, int maxTrans, int maxSss,
                                   bool regularize) {
    return (EncodeBounceLimit6(maxDiff, kPathDiffuseMax) & 0x3Fu) |
           ((EncodeBounceLimit6(maxGloss, kPathGlossyMax) & 0x3Fu) << 6u) |
           ((EncodeBounceLimit6(maxTrans, kPathTransMax) & 0x3Fu) << 12u) |
           ((EncodeBounceLimit6(maxSss, kPathSssMax) & 0x3Fu) << 18u) |
           (regularize ? kBounceCtrlRegularize : 0u);
}

PBRT_HD uint32_t UnpackMaxDiffuseDepth(uint32_t bounceCtrl) {
    return bounceCtrl & 0x3Fu;
}

PBRT_HD uint32_t UnpackMaxGlossyDepth(uint32_t bounceCtrl) {
    return (bounceCtrl >> 6u) & 0x3Fu;
}

PBRT_HD uint32_t UnpackMaxTransmissionDepth(uint32_t bounceCtrl) {
    return (bounceCtrl >> 12u) & 0x3Fu;
}

PBRT_HD uint32_t UnpackMaxSssDepth(uint32_t bounceCtrl) {
    return (bounceCtrl >> 18u) & 0x3Fu;
}

PBRT_HD bool IsPathRegularizationEnabled(uint32_t bounceCtrl) {
    return (bounceCtrl & kBounceCtrlRegularize) != 0u;
}

PBRT_HD bool HasPerTypeBounceLimit(uint32_t bounceCtrl) {
    return (bounceCtrl & 0x00FFFFFFu) != kBounceCtrlDefault;
}

PBRT_HD bool NeedsPathStateTracking(uint32_t bounceCtrl) {
    return bounceCtrl != kBounceCtrlDefault;
}

PBRT_HD uint32_t UnpackDiffuseBounces(uint32_t pathState) {
    return (pathState >> kPathDiffuseShift) & kPathDiffuseMask;
}

PBRT_HD uint32_t UnpackGlossyBounces(uint32_t pathState) {
    return (pathState >> kPathGlossyShift) & kPathGlossyMask;
}

PBRT_HD uint32_t UnpackTransmissionBounces(uint32_t pathState) {
    return (pathState >> kPathTransShift) & kPathTransMask;
}

PBRT_HD uint32_t UnpackSssBounces(uint32_t pathState) {
    return (pathState >> kPathSssShift) & kPathSssMask;
}

PBRT_HD bool PathHasNonSpecular(uint32_t pathState) {
    return (pathState & kPathStateHasNonSpecular) != 0u;
}

PBRT_HD uint32_t SetPathNonSpecular(uint32_t pathState) {
    return pathState | kPathStateHasNonSpecular;
}

PBRT_HD uint8_t UnpackLpeState(uint32_t pathState) {
    return static_cast<uint8_t>((pathState >> kPathLpeShift) & kPathLpeMask);
}

PBRT_HD uint32_t WithLpeState(uint32_t pathState, uint8_t lpeState) {
    return (pathState & ~(kPathLpeMask << kPathLpeShift)) |
           (static_cast<uint32_t>(lpeState) << kPathLpeShift);
}

PBRT_HD uint32_t IncrementDiffuseBounces(uint32_t pathState) {
    uint32_t c = UnpackDiffuseBounces(pathState);
    if (c < kPathDiffuseMax) ++c;
    return (pathState & ~(kPathDiffuseMask << kPathDiffuseShift)) | (c << kPathDiffuseShift);
}

PBRT_HD uint32_t IncrementGlossyBounces(uint32_t pathState) {
    uint32_t c = UnpackGlossyBounces(pathState);
    if (c < kPathGlossyMax) ++c;
    return (pathState & ~(kPathGlossyMask << kPathGlossyShift)) | (c << kPathGlossyShift);
}

PBRT_HD uint32_t IncrementTransmissionBounces(uint32_t pathState) {
    uint32_t c = UnpackTransmissionBounces(pathState);
    if (c < kPathTransMax) ++c;
    return (pathState & ~(kPathTransMask << kPathTransShift)) | (c << kPathTransShift);
}

PBRT_HD uint32_t IncrementSssBounces(uint32_t pathState) {
    uint32_t c = UnpackSssBounces(pathState);
    if (c < kPathSssMax) ++c;
    return (pathState & ~(kPathSssMask << kPathSssShift)) | (c << kPathSssShift);
}

PBRT_HD bool IsNonSpecularRoughness(float roughnessU, float roughnessV) {
    return roughnessU >= kPathRegularizeMinRoughness || roughnessV >= kPathRegularizeMinRoughness;
}

PBRT_HD bool TryAdvancePathBounceState(uint32_t bounceCtrl, uint32_t curPathState,
                                       uint8_t nextVisMask, bool isNonSpecularBounce,
                                       uint32_t* nextPathStateOut) {
    uint32_t nextPs =
        isNonSpecularBounce ? (curPathState | kPathStateHasNonSpecular) : curPathState;
    if (nextVisMask == kVisDiffuse) {
        uint32_t limit = UnpackMaxDiffuseDepth(bounceCtrl);
        uint32_t nextCnt = UnpackDiffuseBounces(curPathState) + 1u;
        if (limit < kBounceLimitUnlimited && nextCnt > limit) return false;
        nextPs = IncrementDiffuseBounces(nextPs);
    } else if (nextVisMask == kVisGlossy) {
        uint32_t limit = UnpackMaxGlossyDepth(bounceCtrl);
        uint32_t nextCnt = UnpackGlossyBounces(curPathState) + 1u;
        if (limit < kBounceLimitUnlimited && nextCnt > limit) return false;
        nextPs = IncrementGlossyBounces(nextPs);
    } else if (nextVisMask == kVisTransmission) {
        uint32_t limit = UnpackMaxTransmissionDepth(bounceCtrl);
        uint32_t nextCnt = UnpackTransmissionBounces(curPathState) + 1u;
        if (limit < kBounceLimitUnlimited && nextCnt > limit) return false;
        nextPs = IncrementTransmissionBounces(nextPs);
    } else if (nextVisMask == kVisSss) {
        uint32_t limit = UnpackMaxSssDepth(bounceCtrl);
        uint32_t nextCnt = UnpackSssBounces(curPathState) + 1u;
        if (limit < kBounceLimitUnlimited && nextCnt > limit) return false;
        nextPs = IncrementSssBounces(nextPs);
    }
    if (nextPathStateOut != nullptr) {
        *nextPathStateOut = nextPs;
    }
    return true;
}

PBRT_HD void ApplyPathRegularizationRoughness(float* roughness, float* roughnessV,
                                              float* clearcoatRoughness, float clearcoat,
                                              uint32_t bounceCtrl, uint32_t curPathState) {
    if (!IsPathRegularizationEnabled(bounceCtrl) || !PathHasNonSpecular(curPathState)) {
        return;
    }
    if (roughness != nullptr && *roughness < kPathRegularizeMinRoughness) {
        *roughness = kPathRegularizeMinRoughness;
    }
    if (roughnessV != nullptr && *roughnessV < kPathRegularizeMinRoughness) {
        *roughnessV = kPathRegularizeMinRoughness;
    }
    if (clearcoat > 0.0f && clearcoatRoughness != nullptr &&
        *clearcoatRoughness < kPathRegularizeMinRoughness) {
        *clearcoatRoughness = kPathRegularizeMinRoughness;
    }
}
} // namespace pbrt
