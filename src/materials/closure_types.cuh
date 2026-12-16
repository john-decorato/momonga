#pragma once

#include "core/math.cuh"
#include "gpu/pass_resources.cuh"
#include "materials/bsdf_eval.cuh"
#include "materials/hair_bsdf.cuh"
#include "materials/layered_bsdf.cuh"
#include "materials/material.cuh"
#include "materials/microfacet.cuh"
#include "materials/sss.cuh"
#include "materials/thin_film.cuh"
#include "spectral/spectrum.cuh"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace pbrt {

enum class ClosureTier : uint8_t {
    kStandard = 0u,
    kSpecial = 1u,
};

enum class ClosureLobeKind : uint8_t {
    kNone = 0u,
    kDiffuseEon = 1u,
    kDiffuseTransmission = 2u,
    kSubstrateDiffuse = 3u,
    kMicrofacetReflect = 4u,
    kMicrofacetGlass = 5u,
    kDeltaReflect = 6u,
    kDeltaGlass = 7u,
    kClearcoat = 8u,
    kSheenLtc = 9u,
    kInterface = 10u,
    kHair = 11u,
    kLayered = 12u,
    kSubsurface = 13u,
};

enum class LobeFresnelKind : uint8_t {
    kNone = 0u,
    kPerfect = 1u,
    kDielectric = 2u,
    kConductor = 3u,
    kPrincipledF82 = 4u,
    kSubstrateSchlick = 5u,
};

enum class LobeAttenKind : uint8_t {
    kNone = 0u,
    kDielectricPlastic = 1u,
    kPrincipledDiel = 2u,
};

enum class LobeSpdSlot : uint8_t {
    kNone = 0u,
    kAlbedo = 1u,
    kConductorEtaK = 2u,
    kGlassKt = 3u,
};

enum LobeFlags : uint16_t {
    kLobeFlagNone = 0u,
    kLobeFlagReflection = 1u << 0u,
    kLobeFlagTransmission = 1u << 1u,
    kLobeFlagDiffuse = 1u << 2u,
    kLobeFlagGlossy = 1u << 3u,
    kLobeFlagDelta = 1u << 4u,
    kLobeFlagCoat = 1u << 5u,
    kLobeFlagSheen = 1u << 6u,
    kLobeFlagThinWalled = 1u << 7u,
    kLobeFlagDispersive = 1u << 8u,
    kLobeFlagIridescent = 1u << 9u,
    kLobeFlagInterface = 1u << 10u,
    kLobeFlagUnderSheen = 1u << 11u,
    kLobeFlagUnderCoat = 1u << 12u,
    kLobeFlagSubsurface = 1u << 13u,
};

inline constexpr uint16_t kLobeMaskAll = 0xFFFFu;
inline constexpr uint16_t kLobeMaskDiffuse = kLobeFlagDiffuse;
inline constexpr uint16_t kLobeMaskGlossy = kLobeFlagGlossy | kLobeFlagCoat | kLobeFlagSheen;
inline constexpr uint16_t kLobeMaskDelta = kLobeFlagDelta;
inline constexpr uint16_t kLobeMaskNonDelta =
    kLobeFlagDiffuse | kLobeFlagGlossy | kLobeFlagCoat | kLobeFlagSheen | kLobeFlagSubsurface;
inline constexpr uint16_t kLobeMaskReflection = kLobeFlagReflection;
inline constexpr uint16_t kLobeMaskTransmission = kLobeFlagTransmission;

enum ClosureFlags : uint32_t {
    kClosureFlagNone = 0u,
    kClosureFlagHasDiffuse = 1u << 0u,
    kClosureFlagHasGlossy = 1u << 1u,
    kClosureFlagHasDelta = 1u << 2u,
    kClosureFlagHasReflection = 1u << 3u,
    kClosureFlagHasTransmission = 1u << 4u,
    kClosureFlagThinWalled = 1u << 5u,
    kClosureFlagDispersive = 1u << 6u,
    kClosureFlagIridescent = 1u << 7u,
    kClosureFlagInterface = 1u << 8u,
    kClosureFlagSubsurface = 1u << 9u,
    kClosureFlagHair = 1u << 10u,
    kClosureFlagLayered = 1u << 11u,
    kClosureFlagHasCoat = 1u << 12u,
    kClosureFlagHasSheen = 1u << 13u,
    kClosureFlagUnlit = 1u << 14u,
    kClosureFlagHoldout = 1u << 15u,
    kClosureFlagShadowCatcher = 1u << 16u,
    kClosureFlagSingleSided = 1u << 17u,
    kClosureFlagDoubleSided = 1u << 18u,
};

inline constexpr uint32_t kMaxClosureLobes = 7u;

struct alignas(16) ClosureLobe {
    Vec3f colorA{0.0f};
    float weight = 0.0f;
    Vec3f colorB{0.0f};
    float sampleWeight = 0.0f;
    float roughnessU = 0.0f;
    float roughnessV = 0.0f;
    float eta = 1.5f;
    float param0 = 0.0f;
    float param1 = 0.0f;
    float param2 = 0.0f;
    uint8_t kind = 0u;
    uint8_t fresnelKind = 0u;
    uint8_t attenKind = 0u;
    uint8_t spdSlot = 0u;
    uint16_t flags = 0u;
    uint16_t pad0 = 0u;
};
static_assert(sizeof(ClosureLobe) == 64, "ClosureLobe must be 64 bytes");
static_assert(alignof(ClosureLobe) == 16, "ClosureLobe must be 16-byte aligned");
static_assert(std::is_trivially_copyable_v<ClosureLobe> && std::is_standard_layout_v<ClosureLobe>,
              "ClosureLobe must be trivially copyable and standard layout");

struct alignas(16) SurfaceClosure {
    uint32_t flags = kClosureFlagNone;
    uint32_t sourceMatId = 0u;
    uint32_t dielectricPriority = 10u;
    uint32_t specialSubMatId = 0xFFFFFFFFu;

    float etaIOverride = -1.0f;
    float etaTOverride = -1.0f;
    float mediumEta1 = 1.0f;
    float dispersionAbbe = 0.0f;

    float iridescence = 0.0f;
    float iridescenceIor = 1.3f;
    float iridescenceThicknessNm = 350.0f;
    float opaqueScale = 1.0f;

    Vec3f coatColor{1.0f};
    float coatWeight = 0.0f;

    Vec3f sheenColor{0.0f};
    float sheenRoughness = 0.5f;

    float coatIor = 1.5f;
    float coatDarkening = 0.0f;
    float coatBaseAlbLum = 0.0f;
    float hairDualScatter = 0.0f;

    float hairH = 0.0f;
    uint32_t sssMode = 0u;
    float aovRoughness = 0.0f;
    float aovMetallic = 0.0f;

    Vec3f aovAlbedo{0.0f};
    ClosureTier tier = ClosureTier::kStandard;
    uint8_t lobeCount = 0u;
    uint16_t pad0 = 0u;

    Vec3f emission{0.0f};
    uint32_t pad1 = 0u;

    ClosureLobe lobes[kMaxClosureLobes]{};
};
static_assert(sizeof(SurfaceClosure) == 592, "SurfaceClosure must be 592 bytes");
static_assert(alignof(SurfaceClosure) == 16, "SurfaceClosure must be 16-byte aligned");
static_assert(std::is_trivially_copyable_v<SurfaceClosure> &&
                  std::is_standard_layout_v<SurfaceClosure>,
              "SurfaceClosure must be trivially copyable and standard layout");
inline constexpr uint32_t kClosureHeaderUint4Count = 9u;
inline constexpr uint32_t kClosureLobeUint4Count = 4u;
inline constexpr uint32_t kClosureUint4Count = sizeof(SurfaceClosure) / 16u;
static_assert(kClosureUint4Count == 37u, "SurfaceClosure must span 37 uint4 vectors");
static_assert(offsetof(SurfaceClosure, flags) == 0u, "flags offset");
static_assert(offsetof(SurfaceClosure, sourceMatId) == 4u, "sourceMatId offset");
static_assert(offsetof(SurfaceClosure, dielectricPriority) == 8u, "dielectricPriority offset");
static_assert(offsetof(SurfaceClosure, specialSubMatId) == 12u, "specialSubMatId offset");
static_assert(offsetof(SurfaceClosure, etaIOverride) == 16u, "etaIOverride offset");
static_assert(offsetof(SurfaceClosure, etaTOverride) == 20u, "etaTOverride offset");
static_assert(offsetof(SurfaceClosure, opaqueScale) == 44u, "opaqueScale offset");
static_assert(offsetof(SurfaceClosure, aovRoughness) == 104u, "aovRoughness offset");
static_assert(offsetof(SurfaceClosure, aovMetallic) == 108u, "aovMetallic offset");
static_assert(offsetof(SurfaceClosure, aovAlbedo) == 112u, "aovAlbedo offset");
static_assert(offsetof(SurfaceClosure, tier) == 124u, "tier offset");
static_assert(offsetof(SurfaceClosure, lobeCount) == 125u, "lobeCount offset");
static_assert(offsetof(SurfaceClosure, emission) == 128u, "emission offset");
static_assert(offsetof(SurfaceClosure, pad1) == 140u, "pad1 offset");
static_assert(offsetof(SurfaceClosure, lobes) == kClosureHeaderUint4Count * 16u, "lobes offset");
static_assert(offsetof(ClosureLobe, colorA) == 0u, "lobe colorA offset");
static_assert(offsetof(ClosureLobe, weight) == 12u, "lobe weight offset");
static_assert(offsetof(ClosureLobe, roughnessU) == 32u, "lobe roughnessU offset");
static_assert(offsetof(ClosureLobe, roughnessV) == 36u, "lobe roughnessV offset");
static_assert(offsetof(ClosureLobe, eta) == 40u, "lobe eta offset");
static_assert(offsetof(ClosureLobe, kind) == 56u, "lobe kind offset");
static_assert(offsetof(ClosureLobe, fresnelKind) == 57u, "lobe fresnelKind offset");
static_assert(offsetof(ClosureLobe, attenKind) == 58u, "lobe attenKind offset");
static_assert(offsetof(ClosureLobe, flags) == 60u, "lobe flags offset");

struct ClosureBuildParams {
    float mediumEta1 = 1.0f;
    float etaIOverride = -1.0f;
    float etaTOverride = -1.0f;
    float hairH = 0.0f;
    float uMix = 0.5f;
    uint32_t matId = 0u;
    const GpuMaterial* materials = nullptr;
    const GpuMaterialExt* materialExt = nullptr;
    uint32_t materialCount = 0u;
    const GpuMaterial* layeredBotMat = nullptr;
    const GpuMaterialExt* layeredBotExt = nullptr;
    bool forceThinWalled = false;
};

struct ClosureEvalContext {
    const float* dielectricELut = nullptr;
    const float* dielectricEAvgLut = nullptr;
    const float* sheenLtcLut = nullptr;
    const GpuMaterial* materials = nullptr;
    const GpuMaterialExt* materialExt = nullptr;
    uint32_t materialCount = 0u;
    const GpuMaterial* layeredBotMat = nullptr;
    const GpuMaterialExt* layeredBotExt = nullptr;
    uint32_t layerSeed = 0x9E3779B9u;
    TransportMode mode = TransportMode::kRadiance;
};

struct ClosureSpectralContext {
    const float* dielectricELut = nullptr;
    const float* dielectricEAvgLut = nullptr;
    const float* sheenLtcLut = nullptr;
    const GpuMaterial* materials = nullptr;
    const GpuMaterialExt* materialExt = nullptr;
    uint32_t materialCount = 0u;
    const GpuMaterial* layeredBotMat = nullptr;
    const GpuMaterialExt* layeredBotExt = nullptr;
    uint32_t layerSeed = 0x9E3779B9u;
    TransportMode mode = TransportMode::kRadiance;
    const float* rgb2specLut = nullptr;
    const GpuSpectralCurve* spectralCurves = nullptr;
    uint32_t spectralCurveCount = 0u;
    const float2* spdSamples = nullptr;
    const GpuMaterialSpectral* materialSpectral = nullptr;
    uint32_t materialSpectralCount = 0u;
    uint32_t topMedMatId = 0xFFFFFFFFu;
    uint32_t etaTMedMatId = 0xFFFFFFFFu;
};

template <typename SceneViewT>
PBRT_HD ClosureSpectralContext
MakeClosureSpectralContext(const SceneViewT& scene, uint32_t topMedMatId = 0xFFFFFFFFu,
                           uint32_t etaTMedMatId = 0xFFFFFFFFu, uint32_t layerSeed = 0x9E3779B9u,
                           TransportMode mode = TransportMode::kRadiance) {
    ClosureSpectralContext ctx{};
    ctx.dielectricELut = scene.dielectricELut;
    ctx.dielectricEAvgLut = scene.dielectricEAvgLut;
    ctx.sheenLtcLut = scene.sheenLtcLut;
    ctx.materials = scene.materials;
    ctx.materialExt = scene.materialExt;
    ctx.materialCount = (scene.materials != nullptr) ? 0xFFFFFFFFu : 0u;
    ctx.layeredBotMat = nullptr;
    ctx.layeredBotExt = nullptr;
    ctx.layerSeed = layerSeed;
    ctx.mode = mode;
    ctx.rgb2specLut = scene.rgb2specLut;
    ctx.spectralCurves = scene.spectralCurves;
    ctx.spectralCurveCount = scene.spectralCurveCount;
    ctx.spdSamples = scene.spdSamples;
    ctx.materialSpectral = scene.materialSpectral;
    ctx.materialSpectralCount = scene.materialSpectralCount;
    ctx.topMedMatId = topMedMatId;
    ctx.etaTMedMatId = etaTMedMatId;
    return ctx;
}

PBRT_HD ClosureEvalContext ToClosureEvalContext(const ClosureSpectralContext& sctx) {
    ClosureEvalContext ctx{};
    ctx.dielectricELut = sctx.dielectricELut;
    ctx.dielectricEAvgLut = sctx.dielectricEAvgLut;
    ctx.sheenLtcLut = sctx.sheenLtcLut;
    ctx.materials = sctx.materials;
    ctx.materialExt = sctx.materialExt;
    ctx.materialCount = sctx.materialCount;
    ctx.layeredBotMat = sctx.layeredBotMat;
    ctx.layeredBotExt = sctx.layeredBotExt;
    ctx.layerSeed = sctx.layerSeed;
    ctx.mode = sctx.mode;
    return ctx;
}

struct ClosureEvalResult {
    Vec3f f{0.0f};
    float pdfFwd = 0.0f;
    float pdfRev = 0.0f;
};

struct ClosureSample {
    Vec3f wiLocal{0.0f};
    Vec3f f{0.0f};
    float pdfFwd = 0.0f;
    float pdfRev = 0.0f;
    float sampledRoughness = 0.0f;
    uint16_t lobeFlags = 0u;
    ClosureLobeKind lobeKind = ClosureLobeKind::kNone;
    uint8_t lobeIdx = 0xFFu;
    bool isDelta = false;
    bool isTransmission = false;
    bool isDiffuse = false;
    bool valid = false;
};

struct ClosureSpectralEvalResult {
    float4 f4{0.0f, 0.0f, 0.0f, 0.0f};
    float pdfFwd = 0.0f;
    float pdfRev = 0.0f;
};

struct ClosureSpectralSample {
    float4 w4{0.0f, 0.0f, 0.0f, 0.0f};
    ClosureSample sample{};
    bool terminateSecondary = false;
};

namespace closure_detail {

inline constexpr uint32_t kAirMatSentinel = 0xFFFFFFFFu;
inline constexpr uint16_t kDirMaskBits = kLobeFlagReflection | kLobeFlagTransmission;
inline constexpr uint16_t kTypeMaskBits = kLobeFlagDiffuse | kLobeFlagGlossy | kLobeFlagDelta |
                                          kLobeFlagCoat | kLobeFlagSheen | kLobeFlagInterface |
                                          kLobeFlagSubsurface;

PBRT_HD float4 MakeF4(float x, float y, float z, float w) {
    return make_float4(x, y, z, w);
}

PBRT_HD float4 ZeroF4() {
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

PBRT_HD float4 OnesF4(bool secTerm) {
    return secTerm ? make_float4(1.0f, 0.0f, 0.0f, 0.0f) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
}

PBRT_HD float4 TermSec4(float4 v) {
    return make_float4(v.x, 0.0f, 0.0f, 0.0f);
}

PBRT_HD float4 MulF4(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

PBRT_HD float4 AddF4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

PBRT_HD float4 ScaleF4(float4 a, float s) {
    return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}

PBRT_HD float4 OneMinusF4(float4 v, bool secTerm) {
    return make_float4(fmaxf(0.0f, 1.0f - v.x), secTerm ? 0.0f : fmaxf(0.0f, 1.0f - v.y),
                       secTerm ? 0.0f : fmaxf(0.0f, 1.0f - v.z),
                       secTerm ? 0.0f : fmaxf(0.0f, 1.0f - v.w));
}

PBRT_HD float MaxCompF4(float4 v) {
    return fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
}

PBRT_HD bool IsFiniteF4(float4 v) {
    return isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w);
}

PBRT_HD bool LobeMatchesMask(uint16_t lobeFlags, uint16_t lobeMask) {
    if (lobeMask == kLobeMaskAll) return true;
    if (lobeMask == 0u) return false;
    uint16_t reqDir = static_cast<uint16_t>(lobeMask & kDirMaskBits);
    uint16_t reqType = static_cast<uint16_t>(lobeMask & kTypeMaskBits);
    if (reqDir != 0u && (lobeFlags & reqDir) == 0u) return false;
    if (reqType != 0u && (lobeFlags & reqType) == 0u) return false;
    if (reqDir == 0u && reqType == 0u) {
        return (lobeFlags & lobeMask) != 0u;
    }
    return true;
}

PBRT_HD bool LobeActiveForWo(const ClosureLobe& lobe, const Vec3f& wo) {
    auto kind = static_cast<ClosureLobeKind>(lobe.kind);
    switch (kind) {
    case ClosureLobeKind::kNone:
        return false;
    case ClosureLobeKind::kMicrofacetGlass:
    case ClosureLobeKind::kDeltaGlass:
    case ClosureLobeKind::kInterface:
        return fabsf(wo.z) >= 1e-6f;
    default:
        return wo.z > 1e-6f;
    }
}

PBRT_HD bool DirectionMatchesMask(const Vec3f& wo, const Vec3f& wi, uint16_t lobeMask) {
    uint16_t reqDir = static_cast<uint16_t>(lobeMask & kDirMaskBits);
    if (reqDir == 0u || reqDir == kDirMaskBits) return true;
    bool refl = SameHemisphere(wo, wi);
    if (refl) return (reqDir & kLobeFlagReflection) != 0u;
    return (reqDir & kLobeFlagTransmission) != 0u;
}

PBRT_HD float LobeEffectiveRoughness(const ClosureLobe& lobe) {
    if ((lobe.flags & kLobeFlagDelta) != 0u) return 0.0f;
    if ((lobe.flags & kLobeFlagDiffuse) != 0u) return 1.0f;
    return Clamp(0.5f * (lobe.roughnessU + lobe.roughnessV), 0.0f, 1.0f);
}

PBRT_HD const GpuMaterial* LookupMaterialSafe(const GpuMaterial* materials, uint32_t materialCount,
                                              uint32_t matId) {
    if (materials == nullptr || matId == kAirMatSentinel || matId >= materialCount) {
        return nullptr;
    }
    return &materials[matId];
}

PBRT_HD const GpuMaterialExt* LookupMaterialExtSafe(const GpuMaterial* materials,
                                                    const GpuMaterialExt* materialExt,
                                                    uint32_t materialCount, uint32_t matId,
                                                    bool requireHasExtFlag = true) {
    if (materialExt == nullptr || matId == kAirMatSentinel || matId >= materialCount) {
        return nullptr;
    }
    if (requireHasExtFlag && materials != nullptr &&
        (materials[matId].flags & kMatFlagHasExt) == 0u) {
        return nullptr;
    }
    return &materialExt[matId];
}

PBRT_HD GpuMaterialSpectral LookupSpectralEntry(const ClosureSpectralContext& sctx,
                                                uint32_t matId) {
    if (sctx.materialSpectral != nullptr && matId < sctx.materialSpectralCount) {
        return sctx.materialSpectral[matId];
    }
    return GpuMaterialSpectral{};
}

PBRT_HD float4 EvalRgbOrSpd4Ctx(const ClosureSpectralContext& sctx, const Vec3f& rgb, int32_t spdId,
                                const SampledWavelengths& sw) {
    if (spdId >= 0 && sctx.spectralCurves != nullptr &&
        static_cast<uint32_t>(spdId) < sctx.spectralCurveCount) {
        float c0 = fmaxf(0.0f, EvalSpectralCurve(sctx.spectralCurves, sctx.spectralCurveCount,
                                                 sctx.spdSamples, spdId, sw.lambda[0]));
        if (sw.secondaryTerminated) {
            return MakeF4(c0, 0.0f, 0.0f, 0.0f);
        }
        float c1 = fmaxf(0.0f, EvalSpectralCurve(sctx.spectralCurves, sctx.spectralCurveCount,
                                                 sctx.spdSamples, spdId, sw.lambda[1]));
        float c2 = fmaxf(0.0f, EvalSpectralCurve(sctx.spectralCurves, sctx.spectralCurveCount,
                                                 sctx.spdSamples, spdId, sw.lambda[2]));
        float c3 = fmaxf(0.0f, EvalSpectralCurve(sctx.spectralCurves, sctx.spectralCurveCount,
                                                 sctx.spdSamples, spdId, sw.lambda[3]));
        return MakeF4(c0, c1, c2, c3);
    }
    float4 out = EvalRgbSpectrum4(sctx.rgb2specLut, rgb, sw.lambda);
    return sw.secondaryTerminated ? TermSec4(out) : out;
}

PBRT_HD float EvalMatEtaAtLambda(const GpuMaterial& mat, uint32_t matId,
                                 const ClosureSpectralContext& sctx, float lambdaNm) {
    if (lambdaNm <= 0.0f) return mat.eta;
    if (sctx.materialSpectral != nullptr && matId < sctx.materialSpectralCount &&
        sctx.materialSpectral[matId].sellmeierSpdId >= 0) {
        return fmaxf(
            1.01f, EvalSpectralCurve(sctx.spectralCurves, sctx.spectralCurveCount, sctx.spdSamples,
                                     sctx.materialSpectral[matId].sellmeierSpdId, lambdaNm));
    }
    if (mat.dispersionAbbe > 0.0f) {
        return CauchyIOR(mat.eta, mat.dispersionAbbe, lambdaNm);
    }
    return mat.eta;
}

PBRT_HD float EvalClosureEtaAtLambda(const SurfaceClosure& c, const ClosureLobe& lobe,
                                     const ClosureSpectralContext& sctx, float lambdaNm) {
    if (lambdaNm <= 0.0f) return lobe.eta;
    if (sctx.materialSpectral != nullptr && c.sourceMatId < sctx.materialSpectralCount &&
        sctx.materialSpectral[c.sourceMatId].sellmeierSpdId >= 0) {
        return fmaxf(1.01f, EvalSpectralCurve(
                                sctx.spectralCurves, sctx.spectralCurveCount, sctx.spdSamples,
                                sctx.materialSpectral[c.sourceMatId].sellmeierSpdId, lambdaNm));
    }
    if (c.dispersionAbbe > 0.0f) {
        return CauchyIOR(lobe.eta, c.dispersionAbbe, lambdaNm);
    }
    return lobe.eta;
}

PBRT_HD float ResolveIncidentEtaSpectralCtx(const ClosureSpectralContext& sctx,
                                            uint32_t topMedMatId, float lambdaNm,
                                            float fallbackEta1) {
    if (topMedMatId == kAirMatSentinel) return fallbackEta1;
    const GpuMaterial* medMat = LookupMaterialSafe(sctx.materials, sctx.materialCount, topMedMatId);
    if (medMat == nullptr) return fallbackEta1;
    return fmaxf(1.0f, EvalMatEtaAtLambda(*medMat, topMedMatId, sctx, lambdaNm));
}

PBRT_HD bool IsMatDispersiveCtx(const GpuMaterial& mat, uint32_t matId,
                                const ClosureSpectralContext& sctx) {
    if (mat.dispersionAbbe > 0.0f) return true;
    return sctx.materialSpectral != nullptr && matId < sctx.materialSpectralCount &&
           sctx.materialSpectral[matId].sellmeierSpdId >= 0;
}

PBRT_HD bool IsClosureDispersiveCtx(const SurfaceClosure& c, const ClosureSpectralContext& sctx) {
    if (c.dispersionAbbe > 0.0f || (c.flags & kClosureFlagDispersive) != 0u) return true;
    if (sctx.materialSpectral != nullptr && c.sourceMatId < sctx.materialSpectralCount &&
        sctx.materialSpectral[c.sourceMatId].sellmeierSpdId >= 0) {
        return true;
    }
    if (sctx.topMedMatId != kAirMatSentinel) {
        const GpuMaterial* mI =
            LookupMaterialSafe(sctx.materials, sctx.materialCount, sctx.topMedMatId);
        if (mI != nullptr && IsMatDispersiveCtx(*mI, sctx.topMedMatId, sctx)) return true;
    }
    if (sctx.etaTMedMatId != kAirMatSentinel) {
        const GpuMaterial* mT =
            LookupMaterialSafe(sctx.materials, sctx.materialCount, sctx.etaTMedMatId);
        if (mT != nullptr && IsMatDispersiveCtx(*mT, sctx.etaTMedMatId, sctx)) return true;
    }
    return false;
}

PBRT_HD void ResolveClosureGlassEtasSpectral(const SurfaceClosure& c, const ClosureLobe& lobe,
                                             const ClosureSpectralContext& sctx, float lam,
                                             bool thinWalled, bool entering, float* outEtaMat,
                                             float* outEtaI, float* outEtaT) {
    float ek = EvalClosureEtaAtLambda(c, lobe, sctx, lam);
    *outEtaMat = ek;
    if (thinWalled) {
        *outEtaI =
            ResolveIncidentEtaSpectralCtx(sctx, sctx.topMedMatId, lam, fmaxf(1e-4f, c.mediumEta1));
        *outEtaT = ek;
    } else if (sctx.materials != nullptr &&
               (sctx.topMedMatId != kAirMatSentinel || sctx.etaTMedMatId != kAirMatSentinel)) {
        *outEtaI = ResolveIncidentEtaSpectralCtx(sctx, sctx.topMedMatId, lam, 1.0f);
        *outEtaT = ResolveIncidentEtaSpectralCtx(sctx, sctx.etaTMedMatId, lam, 1.0f);
    } else {
        float med1 = fmaxf(1e-4f, c.mediumEta1);
        *outEtaI = entering ? med1 : ek;
        *outEtaT = entering ? ek : med1;
    }
}

PBRT_HD float EvalThinFilmGlassLane(float cosH, float etaI, float etaT, bool thinWalled, float irid,
                                    float iridIor, float iridThickNm, float lam) {
    float fDiel = FresnelDielectric(cosH, etaI, etaT);
    if (thinWalled && fDiel < 1.0f) fDiel = (2.0f * fDiel) / (1.0f + fDiel);
    if (irid <= 1e-4f) return fDiel;
    float fIrid = EvalThinFilmAirySpectralImpl(cosH, etaI, iridIor, etaT, 0.0f, iridThickNm, lam);
    return Clamp(Lerp(irid, fDiel, fIrid), 0.0f, 1.0f);
}

PBRT_HD_NOINLINE float4 EvalThinFilmMetalCtx4(const ClosureSpectralContext& sctx, float cosTheta1,
                                              float filmIor, float thicknessNm, float4 eta3,
                                              float4 k3, const SampledWavelengths& sw,
                                              float eta1Override, float fallbackEta1) {
    float4 out = ZeroF4();
    auto evalLane = [&](float lam, float e3, float kk) -> float {
        float eta1 = (eta1Override > 0.0f)
                         ? eta1Override
                         : ResolveIncidentEtaSpectralCtx(sctx, sctx.topMedMatId, lam, fallbackEta1);
        return EvalThinFilmAirySpectralImpl(cosTheta1, eta1, filmIor, e3, kk, thicknessNm, lam);
    };
    out.x = evalLane(sw.lambda[0], eta3.x, k3.x);
    if (!sw.secondaryTerminated) {
        out.y = evalLane(sw.lambda[1], eta3.y, k3.y);
        out.z = evalLane(sw.lambda[2], eta3.z, k3.z);
        out.w = evalLane(sw.lambda[3], eta3.w, k3.w);
    }
    return out;
}

PBRT_HD_NOINLINE float4 EvalThinFilmDielectricCtx4(const ClosureSpectralContext& sctx,
                                                   float cosTheta1, float filmIor,
                                                   float thicknessNm, float eta3,
                                                   const SampledWavelengths& sw, float eta1Override,
                                                   float fallbackEta1) {
    float4 out = ZeroF4();
    auto evalLane = [&](float lam) -> float {
        float eta1 = (eta1Override > 0.0f)
                         ? eta1Override
                         : ResolveIncidentEtaSpectralCtx(sctx, sctx.topMedMatId, lam, fallbackEta1);
        return EvalThinFilmAirySpectralImpl(cosTheta1, eta1, filmIor, eta3, 0.0f, thicknessNm, lam);
    };
    out.x = evalLane(sw.lambda[0]);
    if (!sw.secondaryTerminated) {
        out.y = evalLane(sw.lambda[1]);
        out.z = evalLane(sw.lambda[2]);
        out.w = evalLane(sw.lambda[3]);
    }
    return out;
}

PBRT_HD_NOINLINE float4 EvalThinFilmPrincipledCtx4(const ClosureSpectralContext& sctx,
                                                   float cosTheta1, float filmIor,
                                                   float thicknessNm, float baseIor, float metallic,
                                                   float4 baseAlb4, const SampledWavelengths& sw,
                                                   float eta1Override, float fallbackEta1) {
    float4 out = ZeroF4();
    float m = Clamp(metallic, 0.0f, 1.0f);
    auto evalLane = [&](float lam, float albVal) -> float {
        float eta1 = (eta1Override > 0.0f)
                         ? eta1Override
                         : ResolveIncidentEtaSpectralCtx(sctx, sctx.topMedMatId, lam, fallbackEta1);
        float fDiel = (m < 1.0f - 1e-4f)
                          ? EvalThinFilmAirySpectralImpl(cosTheta1, eta1, filmIor, baseIor, 0.0f,
                                                         thicknessNm, lam)
                          : 0.0f;
        float fMet = 0.0f;
        if (m > 1e-4f) {
            float r = Clamp(albVal, 0.0f, 0.9999f);
            float inv = 1.0f / (1.0f + r);
            float nMet = (1.0f - r) * inv;
            float kMet = 2.0f * sqrtf(r) * inv;
            fMet = EvalThinFilmAirySpectralImpl(cosTheta1, eta1, filmIor, nMet, kMet, thicknessNm,
                                                lam);
        }
        return Lerp(m, fDiel, fMet);
    };
    out.x = evalLane(sw.lambda[0], baseAlb4.x);
    if (!sw.secondaryTerminated) {
        out.y = evalLane(sw.lambda[1], baseAlb4.y);
        out.z = evalLane(sw.lambda[2], baseAlb4.z);
        out.w = evalLane(sw.lambda[3], baseAlb4.w);
    }
    return out;
}

PBRT_HD float4 LiftSigmaASpectralCtx4(const float* rgb2specLut, const Vec3f& sigmaA,
                                      const SampledWavelengths& sw) {
    if (sigmaA.x <= 1e-7f && sigmaA.y <= 1e-7f && sigmaA.z <= 1e-7f) {
        return ZeroF4();
    }
    if (rgb2specLut != nullptr) {
        Vec3f tUnit(expf(-fmaxf(0.0f, sigmaA.x)), expf(-fmaxf(0.0f, sigmaA.y)),
                    expf(-fmaxf(0.0f, sigmaA.z)));
        float4 t4 = EvalRgbSpectrum4(rgb2specLut, tUnit, sw.lambda);
        return MakeF4(fmaxf(0.0f, -logf(fmaxf(1e-6f, t4.x))),
                      sw.secondaryTerminated ? 0.0f : fmaxf(0.0f, -logf(fmaxf(1e-6f, t4.y))),
                      sw.secondaryTerminated ? 0.0f : fmaxf(0.0f, -logf(fmaxf(1e-6f, t4.z))),
                      sw.secondaryTerminated ? 0.0f : fmaxf(0.0f, -logf(fmaxf(1e-6f, t4.w))));
    }
    float s = fmaxf(0.0f, Luminance(sigmaA));
    return sw.secondaryTerminated ? MakeF4(s, 0.0f, 0.0f, 0.0f) : MakeF4(s, s, s, s);
}

PBRT_HD uint32_t LobeDerivedClosureFlags(const ClosureLobe& lobe) {
    if (static_cast<ClosureLobeKind>(lobe.kind) == ClosureLobeKind::kNone) return 0u;
    uint32_t flags = 0u;
    bool contributes = (lobe.weight > 0.0f);
    bool active = contributes || (lobe.sampleWeight > 0.0f);
    if ((lobe.flags & kLobeFlagDiffuse) != 0u && contributes) flags |= kClosureFlagHasDiffuse;
    if ((lobe.flags & kLobeFlagGlossy) != 0u && active) flags |= kClosureFlagHasGlossy;
    if ((lobe.flags & kLobeFlagDelta) != 0u && active) flags |= kClosureFlagHasDelta;
    if ((lobe.flags & kLobeFlagReflection) != 0u && active) flags |= kClosureFlagHasReflection;
    if ((lobe.flags & kLobeFlagTransmission) != 0u && active) flags |= kClosureFlagHasTransmission;
    if ((lobe.flags & kLobeFlagCoat) != 0u && contributes) flags |= kClosureFlagHasCoat;
    if ((lobe.flags & kLobeFlagSheen) != 0u && contributes) flags |= kClosureFlagHasSheen;
    return flags;
}

PBRT_HD void RefreshClosureFlags(SurfaceClosure* c) {
    constexpr uint32_t kDerivedMask = kClosureFlagHasDiffuse | kClosureFlagHasGlossy |
                                      kClosureFlagHasDelta | kClosureFlagHasReflection |
                                      kClosureFlagHasTransmission | kClosureFlagHasCoat |
                                      kClosureFlagHasSheen;
    uint32_t f = c->flags & ~kDerivedMask;
    uint8_t n = c->lobeCount;
    for (uint8_t i = 0u; i < n && i < kMaxClosureLobes; ++i) {
        f |= LobeDerivedClosureFlags(c->lobes[i]);
    }
    c->flags = f;
}

} // namespace closure_detail

} // namespace pbrt
