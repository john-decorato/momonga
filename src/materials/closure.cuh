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

PBRT_HD float4 EvalThinFilmMetalCtx4(const ClosureSpectralContext& sctx, float cosTheta1,
                                     float filmIor, float thicknessNm, float4 eta3, float4 k3,
                                     const SampledWavelengths& sw, float eta1Override,
                                     float fallbackEta1) {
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

PBRT_HD float4 EvalThinFilmDielectricCtx4(const ClosureSpectralContext& sctx, float cosTheta1,
                                          float filmIor, float thicknessNm, float eta3,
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

PBRT_HD float4 EvalThinFilmPrincipledCtx4(const ClosureSpectralContext& sctx, float cosTheta1,
                                          float filmIor, float thicknessNm, float baseIor,
                                          float metallic, float4 baseAlb4,
                                          const SampledWavelengths& sw, float eta1Override,
                                          float fallbackEta1) {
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

struct ClosureSoASink {
    uint4* __restrict__ base;
    size_t stride;

    PBRT_D void StoreLobe(uint8_t idx, const ClosureLobe& lobe) const {
#if defined(__CUDA_ARCH__)
        const uint4* src = reinterpret_cast<const uint4*>(&lobe);
        size_t vecBase =
            kClosureHeaderUint4Count + static_cast<size_t>(idx) * kClosureLobeUint4Count;
        base[(vecBase + 0u) * stride] = src[0];
        base[(vecBase + 1u) * stride] = src[1];
        base[(vecBase + 2u) * stride] = src[2];
        base[(vecBase + 3u) * stride] = src[3];
#else
        (void)idx;
        (void)lobe;
#endif
    }

    PBRT_D void StoreHeader(uint32_t cFlags, uint32_t curMatId, uint32_t dielectricPriority,
                            uint32_t specialSubMatId, float etaIOverride, float etaTOverride,
                            float mediumEta1, float dispersionAbbe, float iridClamped,
                            float iridescenceIor, float iridescenceThicknessNm, float opaqueScale,
                            const Vec3f& coatColor, float coatWeight, const Vec3f& sheenColor,
                            float sheenRoughness, float coatIor, float coatDarkening,
                            float coatBaseAlbLum, float hairDualScatter, float hairH,
                            uint32_t sssMode, float aovRough, float aovMetal, const Vec3f& aovAlb,
                            ClosureTier tier, uint8_t lobeCount, const Vec3f& emission) const {
#if defined(__CUDA_ARCH__)
        base[0u * stride] = make_uint4(cFlags, curMatId, dielectricPriority, specialSubMatId);
        base[1u * stride] =
            make_uint4(__float_as_uint(etaIOverride), __float_as_uint(etaTOverride),
                       __float_as_uint(mediumEta1), __float_as_uint(dispersionAbbe));
        base[2u * stride] =
            make_uint4(__float_as_uint(iridClamped), __float_as_uint(iridescenceIor),
                       __float_as_uint(iridescenceThicknessNm), __float_as_uint(opaqueScale));
        base[3u * stride] = make_uint4(__float_as_uint(coatColor.x), __float_as_uint(coatColor.y),
                                       __float_as_uint(coatColor.z), __float_as_uint(coatWeight));
        base[4u * stride] =
            make_uint4(__float_as_uint(sheenColor.x), __float_as_uint(sheenColor.y),
                       __float_as_uint(sheenColor.z), __float_as_uint(sheenRoughness));
        base[5u * stride] =
            make_uint4(__float_as_uint(coatIor), __float_as_uint(coatDarkening),
                       __float_as_uint(coatBaseAlbLum), __float_as_uint(hairDualScatter));
        base[6u * stride] = make_uint4(__float_as_uint(hairH), sssMode, __float_as_uint(aovRough),
                                       __float_as_uint(aovMetal));
        uint32_t packedTierLobes =
            static_cast<uint32_t>(tier) | (static_cast<uint32_t>(lobeCount) << 8u);
        base[7u * stride] = make_uint4(__float_as_uint(aovAlb.x), __float_as_uint(aovAlb.y),
                                       __float_as_uint(aovAlb.z), packedTierLobes);
        base[8u * stride] = make_uint4(__float_as_uint(emission.x), __float_as_uint(emission.y),
                                       __float_as_uint(emission.z), 0u);
#else
        (void)cFlags;
        (void)curMatId;
        (void)dielectricPriority;
        (void)specialSubMatId;
        (void)etaIOverride;
        (void)etaTOverride;
        (void)mediumEta1;
        (void)dispersionAbbe;
        (void)iridClamped;
        (void)iridescenceIor;
        (void)iridescenceThicknessNm;
        (void)opaqueScale;
        (void)coatColor;
        (void)coatWeight;
        (void)sheenColor;
        (void)sheenRoughness;
        (void)coatIor;
        (void)coatDarkening;
        (void)coatBaseAlbLum;
        (void)hairDualScatter;
        (void)hairH;
        (void)sssMode;
        (void)aovRough;
        (void)aovMetal;
        (void)aovAlb;
        (void)tier;
        (void)lobeCount;
        (void)emission;
#endif
    }
};

struct ClosureLocalSink {
    SurfaceClosure* __restrict__ ptr;

    PBRT_HD void StoreLobe(uint8_t idx, const ClosureLobe& lobe) const { ptr->lobes[idx] = lobe; }

    PBRT_HD void StoreHeader(uint32_t cFlags, uint32_t curMatId, uint32_t dielectricPriority,
                             uint32_t specialSubMatId, float etaIOverride, float etaTOverride,
                             float mediumEta1, float dispersionAbbe, float iridClamped,
                             float iridescenceIor, float iridescenceThicknessNm, float opaqueScale,
                             const Vec3f& coatColor, float coatWeight, const Vec3f& sheenColor,
                             float sheenRoughness, float coatIor, float coatDarkening,
                             float coatBaseAlbLum, float hairDualScatter, float hairH,
                             uint32_t sssMode, float aovRough, float aovMetal, const Vec3f& aovAlb,
                             ClosureTier tier, uint8_t lobeCount, const Vec3f& emission) const {
        SurfaceClosure& c = *ptr;
        c.flags = cFlags;
        c.sourceMatId = curMatId;
        c.dielectricPriority = dielectricPriority;
        c.specialSubMatId = specialSubMatId;
        c.etaIOverride = etaIOverride;
        c.etaTOverride = etaTOverride;
        c.mediumEta1 = mediumEta1;
        c.dispersionAbbe = dispersionAbbe;
        c.iridescence = iridClamped;
        c.iridescenceIor = iridescenceIor;
        c.iridescenceThicknessNm = iridescenceThicknessNm;
        c.opaqueScale = opaqueScale;
        c.coatColor = coatColor;
        c.coatWeight = coatWeight;
        c.sheenColor = sheenColor;
        c.sheenRoughness = sheenRoughness;
        c.coatIor = coatIor;
        c.coatDarkening = coatDarkening;
        c.coatBaseAlbLum = coatBaseAlbLum;
        c.hairDualScatter = hairDualScatter;
        c.hairH = hairH;
        c.sssMode = sssMode;
        c.aovRoughness = aovRough;
        c.aovMetallic = aovMetal;
        c.aovAlbedo = aovAlb;
        c.tier = tier;
        c.lobeCount = lobeCount;
        c.pad0 = 0u;
        c.emission = emission;
        c.pad1 = 0u;
    }
};

template <typename Sink>
PBRT_HD bool PushLobeInto(const Sink& sink, uint8_t* lobeCount, uint32_t* cFlags,
                          const ClosureLobe& lobe) {
    uint8_t idx = *lobeCount;
    if (idx >= kMaxClosureLobes) return false;
    sink.StoreLobe(idx, lobe);
    *lobeCount = static_cast<uint8_t>(idx + 1u);
    *cFlags |= LobeDerivedClosureFlags(lobe);
    return true;
}

PBRT_HD void ReconstructHairMaterial(const SurfaceClosure& c, const ClosureLobe& lobe,
                                     GpuMaterial* outMat, GpuMaterialExt* outExt) {
    *outMat = MakeBaseMaterial(MaterialType::kHair);
    outMat->hairLongRough = lobe.roughnessU;
    outMat->hairAziRough = lobe.roughnessV;
    outMat->eta = lobe.eta;
    outMat->flags |= kMatFlagHasExt;
    InitDefaultMaterialExt(outExt);
    outExt->hairColorMode = 1u;
    outExt->hairSigmaA = Max(lobe.colorA, Vec3f(0.0f));
    outExt->hairCuticleAngle = lobe.param0;
    outExt->hairMedullaWeight = lobe.param1;
    outExt->hairMedullaRadius = lobe.param2;
    outExt->hairDualScatter = c.hairDualScatter;
}

PBRT_HD GpuMaterial ReconstructLayeredTopMaterial(const SurfaceClosure& c,
                                                  const ClosureLobe& lobe) {
    GpuMaterial topMat = MakeBaseMaterial(MaterialType::kLayered);
    topMat.albedo = lobe.colorA;
    topMat.eta = lobe.eta;
    topMat.roughness = lobe.roughnessU;
    topMat.roughnessV = lobe.roughnessV;
    topMat.layerBottomMatId = c.specialSubMatId;
    topMat.layerThickness = lobe.param0;
    topMat.attenuationSigma = lobe.colorB;
    topMat.iridescence = c.iridescence;
    topMat.iridescenceIor = c.iridescenceIor;
    topMat.iridescenceThicknessNm = c.iridescenceThicknessNm;
    return topMat;
}

PBRT_HD const GpuMaterial* ResolveLayeredBottomRgb(const SurfaceClosure& c, const ClosureLobe& lobe,
                                                   const ClosureEvalContext& ctx,
                                                   GpuMaterial* fallbackStorage,
                                                   const GpuMaterialExt** outBotExt) {
    *outBotExt = nullptr;
    if (ctx.layeredBotMat != nullptr) {
        *outBotExt = ctx.layeredBotExt;
        if (*outBotExt == nullptr && c.specialSubMatId != kAirMatSentinel) {
            *outBotExt = LookupMaterialExtSafe(ctx.materials, ctx.materialExt, ctx.materialCount,
                                               c.specialSubMatId);
        }
        return ctx.layeredBotMat;
    }
    const GpuMaterial* botPtr =
        LookupMaterialSafe(ctx.materials, ctx.materialCount, c.specialSubMatId);
    if (botPtr != nullptr) {
        *outBotExt = LookupMaterialExtSafe(ctx.materials, ctx.materialExt, ctx.materialCount,
                                           c.specialSubMatId);
        return botPtr;
    }
    *fallbackStorage = MakeMatteMaterial(lobe.colorA);
    return fallbackStorage;
}

PBRT_HD float ComputeSheenAttenScalar(const SurfaceClosure& c, const float* sheenLtcLut, float cosO,
                                      float cosI) {
    if ((c.flags & kClosureFlagHasSheen) == 0u && Luminance(c.sheenColor) <= 1e-4f) {
        return 1.0f;
    }
    float shAtten =
        1.0f - MaxComponent(c.sheenColor) *
                   fmaxf(SheenDirectionalAlbedoLtc(sheenLtcLut, cosO, c.sheenRoughness),
                         SheenDirectionalAlbedoLtc(sheenLtcLut, cosI, c.sheenRoughness));
    return Clamp(shAtten, 0.0f, 1.0f);
}

template <typename Policy>
PBRT_HD typename Policy::Color ComputeCoatModT(const SurfaceClosure& c, float cosO, float cosI,
                                               const Policy& policy) {
    using ColorT = typename Policy::Color;
    using CT = BsdfColorTraits<ColorT>;
    float cc = Clamp(c.coatWeight, 0.0f, 1.0f);
    if (cc <= 1e-4f) return CT::One();
    float coatIor = fmaxf(1.01f, c.coatIor);
    float f0Coat = DielectricF0(coatIor);
    float coatAttenO = cc * (f0Coat + (1.0f - f0Coat) * SchlickPow5(cosO));
    float coatAttenI = cc * (f0Coat + (1.0f - f0Coat) * SchlickPow5(cosI));
    float baseAtten = 1.0f - fmaxf(coatAttenO, coatAttenI);
    ColorT coatMod = CT::Splat(baseAtten);
    Vec3f cCol = Lerp(cc, Vec3f(1.0f), ClampVec(c.coatColor, 0.0f, 1.0f));
    if (fabsf(cCol.x - 1.0f) > 1e-6f || fabsf(cCol.y - 1.0f) > 1e-6f ||
        fabsf(cCol.z - 1.0f) > 1e-6f) {
        coatMod = CT::Mul(coatMod, policy.CoatColor(cCol));
    }
    float coatDarken = Clamp(c.coatDarkening, 0.0f, 1.0f);
    if (coatDarken > 0.0f) {
        float fAvgCoat = f0Coat + (1.0f - f0Coat) * (1.0f / 21.0f);
        float kr = Clamp(1.0f - (1.0f - fAvgCoat) / (coatIor * coatIor), 0.0f, 0.95f);
        float baseAlb = Clamp(c.coatBaseAlbLum, 0.0f, 1.0f);
        float darkenS = baseAlb / fmaxf(1e-4f, 1.0f - kr * (1.0f - baseAlb));
        coatMod = CT::Scale(coatMod, Lerp(cc * coatDarken, 1.0f, Clamp(darkenS, 0.0f, 1.0f)));
    }
    return coatMod;
}

template <typename ColorT>
PBRT_HD ColorT ApplyLobeCoatAndSheenT(const ClosureLobe& lobe, const ColorT& fIn, float sheenAtten,
                                      const ColorT& coatMod) {
    using CT = BsdfColorTraits<ColorT>;
    ColorT fOut = fIn;
    if ((lobe.flags & kLobeFlagUnderSheen) != 0u) {
        fOut = CT::Scale(fOut, sheenAtten);
    }
    if ((lobe.flags & kLobeFlagUnderCoat) != 0u) {
        fOut = CT::Mul(fOut, coatMod);
    }
    return fOut;
}

template <bool kUseIdxMask = false>
PBRT_HD float ActiveWeightSumForWo(const SurfaceClosure& c, const Vec3f& wo, uint16_t lobeMask,
                                   uint32_t* outActiveCount = nullptr,
                                   uint8_t lobeIdxMask = 0xFFu) {
    float sum = 0.0f;
    uint32_t count = 0u;
    for (uint8_t i = 0u; i < c.lobeCount && i < kMaxClosureLobes; ++i) {
        if constexpr (kUseIdxMask) {
            if ((lobeIdxMask & static_cast<uint8_t>(1u << i)) == 0u) continue;
        }
        const ClosureLobe& lobe = c.lobes[i];
        if (!LobeMatchesMask(lobe.flags, lobeMask)) continue;
        if (!LobeActiveForWo(lobe, wo)) continue;
        sum += fmaxf(0.0f, lobe.sampleWeight);
        ++count;
    }
    if (outActiveCount != nullptr) *outActiveCount = count;
    return sum;
}

PBRT_HD float NormalizedLobeProb(const ClosureLobe& lobe, float activeSum, uint32_t activeCount) {
    if (activeSum > 1e-8f) {
        return fmaxf(0.0f, lobe.sampleWeight) / activeSum;
    }
    return (activeCount > 0u) ? (1.0f / static_cast<float>(activeCount)) : 0.0f;
}

template <typename Policy>
PBRT_HD typename Policy::Color
EvalDiffuseEonLobeT(const SurfaceClosure& c, const ClosureLobe& lobe, const Vec3f& wo,
                    const Vec3f& wi, const Policy& policy, float* pdfFwdOut, float* pdfRevOut) {
    using ColorT = typename Policy::Color;
    using CT = BsdfColorTraits<ColorT>;
    *pdfFwdOut = 0.0f;
    *pdfRevOut = 0.0f;
    if (wo.z <= 1e-6f || wi.z <= 1e-6f) return CT::Zero();

    float cosO = wo.z;
    float cosI = wi.z;
    *pdfFwdOut = CosineHemispherePdf(cosI);
    *pdfRevOut = CosineHemispherePdf(cosO);

    if (lobe.weight <= 0.0f) return CT::Zero();

    ColorT alb = policy.LobeColorA(lobe);
    ColorT diff = EvalEonDiffuseT<ColorT>(alb, lobe.roughnessU, wo, wi);

    auto attenKind = static_cast<LobeAttenKind>(lobe.attenKind);
    if (attenKind == LobeAttenKind::kDielectricPlastic) {
        float etaI = fmaxf(1e-4f, policy.Eta1());
        float rMean = 0.5f * (lobe.roughnessU + lobe.roughnessV);
        float f0 = DielectricF0(lobe.eta, etaI);
        float fAvg = f0 + (1.0f - f0) * (1.0f / 21.0f);
        ColorT fMacroO = CT::Splat(FresnelDielectric(cosO, etaI, lobe.eta));
        ColorT fMacroI = CT::Splat(FresnelDielectric(cosI, etaI, lobe.eta));
        if ((lobe.flags & kLobeFlagIridescent) != 0u && c.iridescence > 1e-4f) {
            Vec3f wh = wo + wi;
            float whLen2 = LengthSquared(wh);
            if (whLen2 > 1e-12f) {
                wh = wh / sqrtf(whLen2);
                float woDotWh = Dot(wo, wh);
                float irid = Clamp(c.iridescence, 0.0f, 1.0f);
                ColorT Fbase = CT::Splat(FresnelDielectric(woDotWh, etaI, lobe.eta));
                ColorT F = CT::LerpVal(irid, Fbase, policy.DielectricThinFilm(woDotWh, lobe.eta));
                fMacroO = CT::MaxVal(fMacroO, F);
                fMacroI = CT::MaxVal(fMacroI, F);
            }
        }
        ColorT specCol = policy.LobeColorB(lobe);
        ColorT kD = ComputeReciprocalDiffAttenT<ColorT>(
            cosO, cosI, rMean, CT::Mul(specCol, fMacroO), CT::Mul(specCol, fMacroI),
            CT::Scale(specCol, fAvg));
        diff = CT::Mul(diff, kD);
    } else if (attenKind == LobeAttenKind::kPrincipledDiel) {
        float etaI = fmaxf(1e-4f, policy.Eta1());
        float rMean = 0.5f * (lobe.roughnessU + lobe.roughnessV);
        float f0Base = DielectricF0(lobe.eta, etaI);
        float m = Clamp(lobe.param0, 0.0f, 1.0f);
        float specFac = Clamp(lobe.param1, 0.0f, 1.0f);
        float tintFac = Clamp(lobe.param2, 0.0f, 1.0f);
        ColorT specCol = policy.LobeColorB(lobe);
        ColorT dielectricF0 = CT::Scale(CT::MinVal(CT::Scale(specCol, f0Base), CT::One()), specFac);
        ColorT specDiff = CT::Sub(CT::Splat(specFac), dielectricF0);
        ColorT fAvgDiel = CT::Add(dielectricF0, CT::Scale(specDiff, 1.0f / 21.0f));
        ColorT fMacroO = CT::Add(dielectricF0, CT::Scale(specDiff, SchlickPow5(cosO)));
        ColorT fMacroI = CT::Add(dielectricF0, CT::Scale(specDiff, SchlickPow5(cosI)));
        if ((lobe.flags & kLobeFlagIridescent) != 0u && c.iridescence > 1e-4f) {
            Vec3f wh = wo + wi;
            float whLen2 = LengthSquared(wh);
            if (whLen2 > 1e-12f) {
                wh = wh / sqrtf(whLen2);
                float woDotWh = Dot(wo, wh);
                float irid = Clamp(c.iridescence, 0.0f, 1.0f);
                ColorT F_diel = CT::Add(dielectricF0, CT::Scale(specDiff, SchlickPow5(woDotWh)));
                ColorT F_met = FresnelF82T<ColorT>(
                    woDotWh, alb,
                    CT::LerpVal(tintFac, CT::One(), CT::ClampVal(specCol, 0.0f, 1.0f)));
                ColorT F = CT::LerpVal(m, F_diel, F_met);
                ColorT fIrid = policy.PrincipledThinFilm(woDotWh, lobe.eta, m, alb);
                F = CT::LerpVal(irid, F, fIrid);
                fMacroO = CT::MaxVal(fMacroO, F);
                fMacroI = CT::MaxVal(fMacroI, F);
            }
        }
        ColorT kD =
            ComputeReciprocalDiffAttenT<ColorT>(cosO, cosI, rMean, fMacroO, fMacroI, fAvgDiel);
        diff = CT::Mul(diff, kD);
    }

    return CT::Scale(diff, lobe.weight);
}

template <typename Policy>
PBRT_HD typename Policy::Color EvalDiffuseTransLobeT(const ClosureLobe& lobe, const Vec3f& wo,
                                                     const Vec3f& wi, const Policy& policy,
                                                     float* pdfFwdOut, float* pdfRevOut) {
    using ColorT = typename Policy::Color;
    using CT = BsdfColorTraits<ColorT>;
    *pdfFwdOut = 0.0f;
    *pdfRevOut = 0.0f;
    if (wo.z <= 1e-6f || wi.z >= -1e-6f) return CT::Zero();

    float cosO = wo.z;
    float absCosI = -wi.z;
    *pdfFwdOut = CosineHemispherePdf(absCosI);
    *pdfRevOut = CosineHemispherePdf(cosO);

    if (lobe.weight <= 0.0f) return CT::Zero();

    Vec3f wiMir(wi.x, wi.y, absCosI);
    ColorT col = policy.LobeColorA(lobe);
    ColorT diff = EvalEonDiffuseT<ColorT>(col, lobe.roughnessU, wo, wiMir);

    auto attenKind = static_cast<LobeAttenKind>(lobe.attenKind);
    if (attenKind == LobeAttenKind::kDielectricPlastic) {
        float etaI = fmaxf(1e-4f, policy.Eta1());
        float rMean = 0.5f * (lobe.roughnessU + lobe.roughnessV);
        float f0 = DielectricF0(lobe.eta, etaI);
        float fAvg = f0 + (1.0f - f0) * (1.0f / 21.0f);
        ColorT specCol = policy.LobeColorB(lobe);
        ColorT kDT = ComputeReciprocalDiffAttenT<ColorT>(
            cosO, absCosI, rMean, CT::Scale(specCol, FresnelDielectric(cosO, etaI, lobe.eta)),
            CT::Scale(specCol, FresnelDielectric(absCosI, etaI, lobe.eta)),
            CT::Scale(specCol, fAvg));
        diff = CT::Mul(diff, kDT);
    } else if (attenKind == LobeAttenKind::kPrincipledDiel) {
        float etaI = fmaxf(1e-4f, policy.Eta1());
        float rMean = 0.5f * (lobe.roughnessU + lobe.roughnessV);
        float f0Base = DielectricF0(lobe.eta, etaI);
        float specFac = Clamp(lobe.param1, 0.0f, 1.0f);
        ColorT specCol = policy.LobeColorB(lobe);
        ColorT dielF0 = CT::Scale(CT::MinVal(CT::Scale(specCol, f0Base), CT::One()), specFac);
        ColorT specDiff = CT::Sub(CT::Splat(specFac), dielF0);
        ColorT fAvg = CT::Add(dielF0, CT::Scale(specDiff, 1.0f / 21.0f));
        ColorT fMO = CT::Add(dielF0, CT::Scale(specDiff, SchlickPow5(cosO)));
        ColorT fMI = CT::Add(dielF0, CT::Scale(specDiff, SchlickPow5(absCosI)));
        ColorT kDT = ComputeReciprocalDiffAttenT<ColorT>(cosO, absCosI, rMean, fMO, fMI, fAvg);
        diff = CT::Mul(diff, kDT);
    }

    return CT::Scale(diff, lobe.weight);
}

template <typename Policy>
PBRT_HD typename Policy::Color EvalSubstrateDiffuseLobeT(const ClosureLobe& lobe, const Vec3f& wo,
                                                         const Vec3f& wi, const Policy& policy,
                                                         float* pdfFwdOut, float* pdfRevOut) {
    using ColorT = typename Policy::Color;
    using CT = BsdfColorTraits<ColorT>;
    *pdfFwdOut = 0.0f;
    *pdfRevOut = 0.0f;
    if (wo.z <= 1e-6f || wi.z <= 1e-6f) return CT::Zero();

    *pdfFwdOut = CosineHemispherePdf(wi.z);
    *pdfRevOut = CosineHemispherePdf(wo.z);
    if (lobe.weight <= 0.0f) return CT::Zero();

    ColorT alb = policy.LobeColorA(lobe);
    ColorT specCol = policy.LobeColorB(lobe);
    float diffG = (28.0f / (23.0f * kPi)) * (1.0f - SchlickPow5(0.5f * wi.z)) *
                  (1.0f - SchlickPow5(0.5f * wo.z));
    ColorT oneMinusSpec = CT::Sub(CT::One(), specCol);
    return CT::Scale(CT::Scale(CT::Mul(alb, oneMinusSpec), diffG), lobe.weight);
}

template <typename Policy>
PBRT_HD typename Policy::Color EvalMicrofacetReflectLobeT(const SurfaceClosure& c,
                                                          const ClosureLobe& lobe, const Vec3f& wo,
                                                          const Vec3f& wi, const Policy& policy,
                                                          float* pdfFwdOut, float* pdfRevOut) {
    using ColorT = typename Policy::Color;
    using CT = BsdfColorTraits<ColorT>;
    *pdfFwdOut = 0.0f;
    *pdfRevOut = 0.0f;
    if (wo.z <= 1e-6f || wi.z <= 1e-6f) return CT::Zero();

    Vec3f wh = wo + wi;
    float whLen2 = LengthSquared(wh);
    if (whLen2 <= 1e-12f) return CT::Zero();
    wh = wh / sqrtf(whLen2);

    float cosO = wo.z;
    float cosI = wi.z;
    float woDotWh = Dot(wo, wh);
    if (woDotWh <= 1e-6f) return CT::Zero();

    float ax = RoughnessToAlpha(lobe.roughnessU);
    float ay = RoughnessToAlpha(lobe.roughnessV);
    float D = GGX_D(wh, ax, ay);
    float G = GGX_G(wo, wi, ax, ay);
    float specGeom = D * G / (4.0f * cosO * cosI);
    float inv4Dot = 1.0f / fmaxf(1e-6f, 4.0f * woDotWh);
    float specPdfFwd = PdfGGXVNDF(wo, wh, ax, ay) * inv4Dot;
    float specPdfRev = PdfGGXVNDF(wi, wh, ax, ay) * inv4Dot;
    float rMean = 0.5f * (lobe.roughnessU + lobe.roughnessV);
    float etaI = fmaxf(1e-4f, policy.Eta1());

    auto fKind = static_cast<LobeFresnelKind>(lobe.fresnelKind);
    if (fKind == LobeFresnelKind::kPerfect) {
        *pdfFwdOut = specPdfFwd;
        *pdfRevOut = specPdfRev;
        if (lobe.weight <= 0.0f) return CT::Zero();
        return CT::Scale(policy.LobeColorA(lobe), specGeom * lobe.weight);
    }

    if (fKind == LobeFresnelKind::kConductor) {
        float msProbFwd =
            (rMean > 0.02f) ? Clamp(1.0f - LookupGgxE(cosO, rMean), 0.0f, 0.45f) : 0.0f;
        float msProbRev =
            (rMean > 0.02f) ? Clamp(1.0f - LookupGgxE(cosI, rMean), 0.0f, 0.45f) : 0.0f;
        *pdfFwdOut = Lerp(msProbFwd, specPdfFwd, CosineHemispherePdf(cosI));
        *pdfRevOut = Lerp(msProbRev, specPdfRev, CosineHemispherePdf(cosO));
        if (lobe.weight <= 0.0f) return CT::Zero();

        ColorT etaC = policy.LobeColorA(lobe);
        ColorT kC = policy.LobeColorB(lobe);
        bool hasIrid = ((lobe.flags & kLobeFlagIridescent) != 0u) && (c.iridescence > 1e-4f);
        float irid = hasIrid ? Clamp(c.iridescence, 0.0f, 1.0f) : 0.0f;
        ColorT fIrid = hasIrid ? policy.MetalThinFilm(woDotWh, etaC, kC) : CT::Zero();
        ColorT fIridAvg = hasIrid ? policy.MetalThinFilm(0.667f, etaC, kC) : CT::Zero();
        ColorT res = CT::Zero();
        if constexpr (std::is_same_v<ColorT, float4>) {
            Vec3f out012 = EvalConductorLanesCore<Vec3f>(
                Vec3f(etaC.x, etaC.y, etaC.z), Vec3f(kC.x, kC.y, kC.z),
                Vec3f(fIrid.x, fIrid.y, fIrid.z), Vec3f(fIridAvg.x, fIridAvg.y, fIridAvg.z),
                hasIrid, irid, etaI, woDotWh, cosO, cosI, specGeom, rMean);
            float out3 = policy.SecondaryTerminated()
                             ? 0.0f
                             : EvalConductorLanesCore<float>(etaC.w, kC.w, fIrid.w, fIridAvg.w,
                                                             hasIrid, irid, etaI, woDotWh, cosO,
                                                             cosI, specGeom, rMean);
            res = MakeF4(out012.x, out012.y, out012.z, out3);
        } else {
            res = EvalConductorLanesCore<ColorT>(etaC, kC, fIrid, fIridAvg, hasIrid, irid, etaI,
                                                 woDotWh, cosO, cosI, specGeom, rMean);
        }
        return CT::Scale(res, lobe.weight);
    }

    *pdfFwdOut = specPdfFwd;
    *pdfRevOut = specPdfRev;
    if (lobe.weight <= 0.0f) return CT::Zero();

    if (fKind == LobeFresnelKind::kDielectric) {
        float Fbase = FresnelDielectric(woDotWh, etaI, lobe.eta);
        float f0 = DielectricF0(lobe.eta, etaI);
        float fAvg = f0 + (1.0f - f0) * (1.0f / 21.0f);
        ColorT F = CT::Splat(Fbase);
        if ((lobe.flags & kLobeFlagIridescent) != 0u && c.iridescence > 1e-4f) {
            float irid = Clamp(c.iridescence, 0.0f, 1.0f);
            F = CT::LerpVal(irid, F, policy.DielectricThinFilm(woDotWh, lobe.eta));
        }
        ColorT specCol = policy.LobeColorA(lobe);
        float msScalar = EvalKullaContyMultiScatterT<float>(fAvg, cosO, cosI, rMean);
        ColorT spec = CT::Mul(specCol, CT::Add(CT::Scale(F, specGeom), CT::Splat(msScalar)));
        return CT::Scale(spec, lobe.weight);
    }

    if (fKind == LobeFresnelKind::kSubstrateSchlick) {
        ColorT specCol = policy.LobeColorA(lobe);
        ColorT oneMinusSpec = CT::Sub(CT::One(), specCol);
        ColorT F = CT::Add(specCol, CT::Scale(oneMinusSpec, SchlickPow5(woDotWh)));
        ColorT fAvgSub = CT::Add(specCol, CT::Scale(oneMinusSpec, 1.0f / 21.0f));
        ColorT spec = CT::Add(CT::Scale(F, specGeom),
                              EvalKullaContyMultiScatterT<ColorT>(fAvgSub, cosO, cosI, rMean));
        return CT::Scale(spec, lobe.weight);
    }

    if (fKind != LobeFresnelKind::kPrincipledF82) {
        return CT::Zero();
    }

    ColorT alb = policy.LobeColorA(lobe);
    ColorT specCol = policy.LobeColorB(lobe);
    float m = Clamp(lobe.param0, 0.0f, 1.0f);
    float specFac = Clamp(lobe.param1, 0.0f, 1.0f);
    float tintFac = Clamp(lobe.param2, 0.0f, 1.0f);
    float f0Base = DielectricF0(lobe.eta, etaI);
    float schWh = SchlickPow5(woDotWh);
    bool hasIrid = ((lobe.flags & kLobeFlagIridescent) != 0u) && (c.iridescence > 1e-4f);
    float irid = hasIrid ? Clamp(c.iridescence, 0.0f, 1.0f) : 0.0f;
    ColorT fIrid = hasIrid ? policy.PrincipledThinFilm(woDotWh, lobe.eta, m, alb) : CT::Zero();

    float eO = LookupGgxE(cosO, rMean);
    float eI = LookupGgxE(cosI, rMean);
    float eAvgMs = 1.0f;
    float msGeom = 0.0f;
    if (rMean > 0.02f) {
        eAvgMs = LookupGgxEAvg(rMean);
        msGeom = (1.0f - eO) * (1.0f - eI) / (kPi * fmaxf(1e-4f, 1.0f - eAvgMs));
    }

    ColorT dielectricF0 = CT::Scale(CT::MinVal(CT::Scale(specCol, f0Base), CT::One()), specFac);
    ColorT F_diel =
        CT::Add(dielectricF0, CT::Scale(CT::Sub(CT::Splat(specFac), dielectricF0), schWh));
    ColorT F_met = FresnelF82T<ColorT>(
        woDotWh, alb, CT::LerpVal(tintFac, CT::One(), CT::ClampVal(specCol, 0.0f, 1.0f)));
    ColorT F = CT::LerpVal(m, F_diel, F_met);
    if (hasIrid) {
        F = CT::LerpVal(irid, F, fIrid);
    }
    ColorT fMs = CT::Zero();
    if (rMean > 0.02f) {
        ColorT fAvgDiel = CT::Add(
            dielectricF0, CT::Scale(CT::Sub(CT::Splat(specFac), dielectricF0), 1.0f / 21.0f));
        ColorT fAvgMet = CT::Add(alb, CT::Scale(CT::Sub(CT::One(), alb), 1.0f / 21.0f));
        fMs = CT::Scale(CT::LerpVal(m, KullaContyFmsFactorT<ColorT>(fAvgDiel, eAvgMs),
                                    KullaContyFmsFactorT<ColorT>(fAvgMet, eAvgMs)),
                        msGeom);
    }
    return CT::Scale(CT::Add(CT::Scale(F, specGeom), fMs), lobe.weight);
}

template <typename Policy>
PBRT_HD typename Policy::Color EvalClearcoatLobeT(const ClosureLobe& lobe, const Vec3f& wo,
                                                  const Vec3f& wi, const Policy&, float* pdfFwdOut,
                                                  float* pdfRevOut) {
    using ColorT = typename Policy::Color;
    using CT = BsdfColorTraits<ColorT>;
    *pdfFwdOut = 0.0f;
    *pdfRevOut = 0.0f;
    if (wo.z <= 1e-6f || wi.z <= 1e-6f) return CT::Zero();

    Vec3f wh = wo + wi;
    float whLen2 = LengthSquared(wh);
    if (whLen2 <= 1e-12f) return CT::Zero();
    wh = wh / sqrtf(whLen2);

    float woDotWh = fmaxf(1e-6f, Dot(wo, wh));
    float axC = RoughnessToAlpha(lobe.roughnessU);
    float ayC = RoughnessToAlpha(lobe.roughnessV);
    float inv4Dot = 1.0f / fmaxf(1e-6f, 4.0f * woDotWh);
    *pdfFwdOut = PdfGGXVNDF(wo, wh, axC, ayC) * inv4Dot;
    *pdfRevOut = PdfGGXVNDF(wi, wh, axC, ayC) * inv4Dot;
    if (lobe.weight <= 0.0f) return CT::Zero();

    float Dc = GGX_D(wh, axC, ayC);
    float Gc = GGX_G(wo, wi, axC, ayC);
    float f0Coat = DielectricF0(fmaxf(1.01f, lobe.eta));
    float Fc = f0Coat + (1.0f - f0Coat) * SchlickPow5(woDotWh);
    float fCC = lobe.weight * Fc * Dc * Gc / (4.0f * wo.z * wi.z);
    return CT::Splat(fCC);
}

template <typename Policy>
PBRT_HD typename Policy::Color EvalSheenLtcLobeT(const ClosureLobe& lobe, const Vec3f& wo,
                                                 const Vec3f& wi, const float* sheenLtcLut,
                                                 const Policy& policy, float* pdfFwdOut,
                                                 float* pdfRevOut) {
    using ColorT = typename Policy::Color;
    using CT = BsdfColorTraits<ColorT>;
    *pdfFwdOut = 0.0f;
    *pdfRevOut = 0.0f;
    if (wo.z <= 1e-5f || wi.z <= 1e-5f) return CT::Zero();

    float pdfFwd = 0.0f;
    float shGeom = EvalLtcSheen(sheenLtcLut, Vec3f(1.0f), lobe.roughnessU, wo, wi, &pdfFwd).x;
    float pdfRev = EvalLtcSheenPdf(sheenLtcLut, lobe.roughnessU, wi, wo, nullptr, nullptr);
    *pdfFwdOut = pdfFwd;
    *pdfRevOut = pdfRev;
    if (lobe.weight <= 0.0f || pdfFwd <= 0.0f) return CT::Zero();
    return CT::Scale(policy.LobeColorA(lobe), shGeom * lobe.weight);
}

PBRT_HD void ResolveGlassEtasRgb(const SurfaceClosure& c, const ClosureLobe& lobe, bool thinWalled,
                                 bool entering, float* outEtaI, float* outEtaT) {
    float med1 = fmaxf(1e-4f, c.mediumEta1);
    *outEtaI = (c.etaIOverride > 0.0f) ? c.etaIOverride
                                       : (thinWalled ? med1 : (entering ? med1 : lobe.eta));
    *outEtaT = (c.etaTOverride > 0.0f) ? c.etaTOverride
                                       : (thinWalled ? lobe.eta : (entering ? lobe.eta : med1));
}

PBRT_HD Vec3f EvalMicrofacetGlassRgb(const SurfaceClosure& c, const ClosureLobe& lobe,
                                     const Vec3f& wo, const Vec3f& wi,
                                     const ClosureEvalContext& ctx, uint16_t lobeMask,
                                     float* pdfFwdOut, float* pdfRevOut) {
    *pdfFwdOut = 0.0f;
    *pdfRevOut = 0.0f;
    if (fabsf(wo.z) < 1e-6f || fabsf(wi.z) < 1e-6f) return Vec3f(0.0f);
    if (!DirectionMatchesMask(wo, wi, lobeMask)) return Vec3f(0.0f);

    bool thinWalled = (lobe.flags & kLobeFlagThinWalled) != 0u;
    bool reflect = SameHemisphere(wo, wi);
    uint32_t gFlags = thinWalled ? kMatFlagThinWalled : kMatFlagNone;
    float etaI = 1.0f;
    float etaT = lobe.eta;
    ResolveGlassEtasRgb(c, lobe, thinWalled, wo.z > 0.0f, &etaI, &etaT);

    GlassMicrofacetTerms t =
        EvalGlassMirrorMicrofacet(lobe.roughnessU, lobe.roughnessV, lobe.eta, gFlags, wo, wi, etaI,
                                  etaT, ctx.dielectricELut, ctx.dielectricEAvgLut);

    float etaIRev = (thinWalled || reflect) ? etaI : etaT;
    float etaTRev = (thinWalled || reflect) ? etaT : etaI;
    GlassMicrofacetTerms tRev =
        EvalGlassMirrorMicrofacet(lobe.roughnessU, lobe.roughnessV, lobe.eta, gFlags, wi, wo,
                                  etaIRev, etaTRev, ctx.dielectricELut, ctx.dielectricEAvgLut);

    bool hasIrid = ((lobe.flags & kLobeFlagIridescent) != 0u) && (c.iridescence > 1e-4f);
    Vec3f g(0.0f);
    float pdfFwd = 0.0f;
    float pdfRev = 0.0f;
    if (hasIrid) {
        Vec3f Fv(0.0f);
        float pF = 0.0f;
        if (t.cosH > 1e-6f) {
            Fv = EvalGlassThinFilmFresnel(t.cosH, t.etaI, t.etaT, t.thinWalled, c.iridescence,
                                          c.iridescenceIor, c.iridescenceThicknessNm);
            pF = GlassThinFilmSampleProb(Fv);
        }
        g = CombineGlassMicrofacet<Vec3f>(t, Fv, pF, &pdfFwd);

        Vec3f FvRev(0.0f);
        float pFRev = 0.0f;
        if (tRev.cosH > 1e-6f) {
            FvRev =
                EvalGlassThinFilmFresnel(tRev.cosH, tRev.etaI, tRev.etaT, tRev.thinWalled,
                                         c.iridescence, c.iridescenceIor, c.iridescenceThicknessNm);
            pFRev = GlassThinFilmSampleProb(FvRev);
        }
        (void)CombineGlassMicrofacet<Vec3f>(tRev, FvRev, pFRev, &pdfRev);
    } else {
        float F = 0.0f;
        if (t.cosH > 1e-6f) {
            F = FresnelDielectric(t.cosH, t.etaI, t.etaT);
            if (t.thinWalled && F < 1.0f) F = (2.0f * F) / (1.0f + F);
        }
        float gs = CombineGlassMicrofacet<float>(t, F, F, &pdfFwd);
        g = Vec3f(gs);

        float FRev = 0.0f;
        if (tRev.cosH > 1e-6f) {
            FRev = FresnelDielectric(tRev.cosH, tRev.etaI, tRev.etaT);
            if (tRev.thinWalled && FRev < 1.0f) FRev = (2.0f * FRev) / (1.0f + FRev);
        }
        (void)CombineGlassMicrofacet<float>(tRev, FRev, FRev, &pdfRev);
    }

    *pdfFwdOut = pdfFwd;
    *pdfRevOut = pdfRev;
    if (lobe.weight <= 0.0f) return Vec3f(0.0f);

    float adjointScale = 1.0f;
    if (ctx.mode == TransportMode::kImportance && !thinWalled && !reflect) {
        adjointScale = (t.etaT * t.etaT) / fmaxf(1e-8f, t.etaI * t.etaI);
    }
    Vec3f col = reflect ? lobe.colorA : lobe.colorB;
    return col * g * (lobe.weight * adjointScale);
}

PBRT_HD float4 EvalMicrofacetGlassSpectral4(const SurfaceClosure& c, const ClosureLobe& lobe,
                                            const Vec3f& wo, const Vec3f& wi,
                                            const SampledWavelengths& sw,
                                            const ClosureSpectralContext& sctx, uint16_t lobeMask,
                                            float* pdfFwdOut, float* pdfRevOut) {
    *pdfFwdOut = 0.0f;
    *pdfRevOut = 0.0f;
    if (fabsf(wo.z) < 1e-6f || fabsf(wi.z) < 1e-6f) return ZeroF4();
    if (!DirectionMatchesMask(wo, wi, lobeMask)) return ZeroF4();

    bool thinWalled = (lobe.flags & kLobeFlagThinWalled) != 0u;
    bool reflect = SameHemisphere(wo, wi);
    bool entering = (wo.z > 0.0f);
    uint32_t gFlags = thinWalled ? kMatFlagThinWalled : kMatFlagNone;
    bool isDispersive = IsClosureDispersiveCtx(c, sctx);
    bool hasIrid = ((lobe.flags & kLobeFlagIridescent) != 0u) && (c.iridescence > 1e-4f);
    float irid = hasIrid ? Clamp(c.iridescence, 0.0f, 1.0f) : 0.0f;
    bool importanceMode = (sctx.mode == TransportMode::kImportance);

    GpuMaterialSpectral ms = LookupSpectralEntry(sctx, c.sourceMatId);
    int32_t ktSpd =
        (static_cast<LobeSpdSlot>(lobe.spdSlot) == LobeSpdSlot::kGlassKt) ? ms.albedoSpdId : -1;
    float4 col4 = reflect ? EvalRgbOrSpd4Ctx(sctx, lobe.colorA, -1, sw)
                          : EvalRgbOrSpd4Ctx(sctx, lobe.colorB, ktSpd, sw);

    if (isDispersive) {
        auto evalDispLane = [&](float lam, float etaIOver, float etaTOver, float* pdfOut,
                                float* pdfRevLaneOut) -> float {
            float ek = lobe.eta;
            float eI = 1.0f;
            float eT = ek;
            ResolveClosureGlassEtasSpectral(c, lobe, sctx, lam, thinWalled, entering, &ek, &eI,
                                            &eT);
            if (etaIOver > 0.0f && etaTOver > 0.0f) {
                eI = etaIOver;
                eT = etaTOver;
            }
            GlassMicrofacetTerms t =
                EvalGlassMirrorMicrofacet(lobe.roughnessU, lobe.roughnessV, ek, gFlags, wo, wi, eI,
                                          eT, sctx.dielectricELut, sctx.dielectricEAvgLut);
            float fVal = 0.0f;
            float pF = 0.0f;
            if (t.cosH > 1e-6f) {
                fVal = EvalThinFilmGlassLane(t.cosH, t.etaI, t.etaT, t.thinWalled, irid,
                                             c.iridescenceIor, c.iridescenceThicknessNm, lam);
                if (pdfOut != nullptr && hasIrid) {
                    Vec3f fvRgb = EvalGlassThinFilmFresnel(t.cosH, t.etaI, t.etaT, t.thinWalled,
                                                           c.iridescence, c.iridescenceIor,
                                                           c.iridescenceThicknessNm);
                    pF = GlassThinFilmSampleProb(fvRgb);
                } else {
                    pF = fVal;
                }
            }
            float g = CombineGlassMicrofacet<float>(t, fVal, pF, pdfOut);
            if (pdfRevLaneOut != nullptr) {
                float eIRev = (thinWalled || reflect) ? eI : eT;
                float eTRev = (thinWalled || reflect) ? eT : eI;
                GlassMicrofacetTerms tRev = EvalGlassMirrorMicrofacet(
                    lobe.roughnessU, lobe.roughnessV, ek, gFlags, wi, wo, eIRev, eTRev,
                    sctx.dielectricELut, sctx.dielectricEAvgLut);
                float fRev = 0.0f;
                float pFRev = 0.0f;
                if (tRev.cosH > 1e-6f) {
                    fRev = EvalThinFilmGlassLane(tRev.cosH, tRev.etaI, tRev.etaT, tRev.thinWalled,
                                                 irid, c.iridescenceIor, c.iridescenceThicknessNm,
                                                 lam);
                    if (hasIrid) {
                        Vec3f fvRgb = EvalGlassThinFilmFresnel(
                            tRev.cosH, tRev.etaI, tRev.etaT, tRev.thinWalled, c.iridescence,
                            c.iridescenceIor, c.iridescenceThicknessNm);
                        pFRev = GlassThinFilmSampleProb(fvRgb);
                    } else {
                        pFRev = fRev;
                    }
                }
                (void)CombineGlassMicrofacet<float>(tRev, fRev, pFRev, pdfRevLaneOut);
            }
            if (importanceMode && !thinWalled && !reflect) {
                g *= (t.etaT * t.etaT) / fmaxf(1e-8f, t.etaI * t.etaI);
            }
            return g;
        };

        float pdf0 = 0.0f;
        float pdfRev0 = 0.0f;
        float g0 = evalDispLane(sw.lambda[0], c.etaIOverride, c.etaTOverride, &pdf0, &pdfRev0);
        *pdfFwdOut = pdf0;
        *pdfRevOut = pdfRev0;
        if (lobe.weight <= 0.0f) return ZeroF4();
        if (sw.secondaryTerminated) {
            return MakeF4(col4.x * g0 * lobe.weight, 0.0f, 0.0f, 0.0f);
        }
        float g1 = evalDispLane(sw.lambda[1], -1.0f, -1.0f, nullptr, nullptr);
        float g2 = evalDispLane(sw.lambda[2], -1.0f, -1.0f, nullptr, nullptr);
        float g3 = evalDispLane(sw.lambda[3], -1.0f, -1.0f, nullptr, nullptr);
        return ScaleF4(MakeF4(col4.x * g0, col4.y * g1, col4.z * g2, col4.w * g3), lobe.weight);
    }

    float etaI0 = c.etaIOverride;
    float etaT0 = c.etaTOverride;
    if (etaI0 <= 0.0f || etaT0 <= 0.0f) {
        float med1 = ResolveIncidentEtaSpectralCtx(sctx, sctx.topMedMatId, sw.lambda[0],
                                                   fmaxf(1e-4f, c.mediumEta1));
        if (etaI0 <= 0.0f) etaI0 = thinWalled ? med1 : (entering ? med1 : lobe.eta);
        if (etaT0 <= 0.0f) etaT0 = thinWalled ? lobe.eta : (entering ? lobe.eta : med1);
    }
    GlassMicrofacetTerms t =
        EvalGlassMirrorMicrofacet(lobe.roughnessU, lobe.roughnessV, lobe.eta, gFlags, wo, wi, etaI0,
                                  etaT0, sctx.dielectricELut, sctx.dielectricEAvgLut);
    float etaIRev = (thinWalled || reflect) ? t.etaI : t.etaT;
    float etaTRev = (thinWalled || reflect) ? t.etaT : t.etaI;
    GlassMicrofacetTerms tRev =
        EvalGlassMirrorMicrofacet(lobe.roughnessU, lobe.roughnessV, lobe.eta, gFlags, wi, wo,
                                  etaIRev, etaTRev, sctx.dielectricELut, sctx.dielectricEAvgLut);

    float adjointScale = (importanceMode && !thinWalled && !reflect)
                             ? ((t.etaT * t.etaT) / fmaxf(1e-8f, t.etaI * t.etaI))
                             : 1.0f;

    if (hasIrid) {
        float4 F4 = ZeroF4();
        float pF = 0.0f;
        if (t.cosH > 1e-6f) {
            auto evalLane = [&](int k, float lam) -> float {
                float eI = t.etaI;
                float eT = t.etaT;
                if (t.thinWalled && sctx.topMedMatId != kAirMatSentinel &&
                    (k > 0 || c.etaIOverride <= 0.0f)) {
                    eI = ResolveIncidentEtaSpectralCtx(sctx, sctx.topMedMatId, lam,
                                                       fmaxf(1e-4f, c.mediumEta1));
                    eT = lobe.eta;
                }
                if (k == 0) {
                    Vec3f fvRgb =
                        EvalGlassThinFilmFresnel(t.cosH, eI, eT, t.thinWalled, c.iridescence,
                                                 c.iridescenceIor, c.iridescenceThicknessNm);
                    pF = GlassThinFilmSampleProb(fvRgb);
                }
                return EvalThinFilmGlassLane(t.cosH, eI, eT, t.thinWalled, irid, c.iridescenceIor,
                                             c.iridescenceThicknessNm, lam);
            };
            float f0 = evalLane(0, sw.lambda[0]);
            F4 = sw.secondaryTerminated
                     ? MakeF4(f0, 0.0f, 0.0f, 0.0f)
                     : MakeF4(f0, evalLane(1, sw.lambda[1]), evalLane(2, sw.lambda[2]),
                              evalLane(3, sw.lambda[3]));
        }
        float pdf0 = 0.0f;
        float4 g4 = CombineGlassMicrofacet<float4>(t, F4, pF, &pdf0);

        float pFRev = 0.0f;
        if (tRev.cosH > 1e-6f) {
            Vec3f fvRev =
                EvalGlassThinFilmFresnel(tRev.cosH, tRev.etaI, tRev.etaT, tRev.thinWalled,
                                         c.iridescence, c.iridescenceIor, c.iridescenceThicknessNm);
            pFRev = GlassThinFilmSampleProb(fvRev);
        }
        float pdfRev0 = 0.0f;
        (void)CombineGlassMicrofacet<float>(tRev, pFRev, pFRev, &pdfRev0);

        *pdfFwdOut = pdf0;
        *pdfRevOut = pdfRev0;
        if (lobe.weight <= 0.0f) return ZeroF4();
        float4 res =
            sw.secondaryTerminated ? MakeF4(col4.x * g4.x, 0.0f, 0.0f, 0.0f) : MulF4(col4, g4);
        return ScaleF4(res, lobe.weight * adjointScale);
    }

    float F = 0.0f;
    if (t.cosH > 1e-6f) {
        F = FresnelDielectric(t.cosH, t.etaI, t.etaT);
        if (t.thinWalled && F < 1.0f) F = (2.0f * F) / (1.0f + F);
    }
    float pdf0 = 0.0f;
    float g0 = CombineGlassMicrofacet<float>(t, F, F, &pdf0);

    float FRev = 0.0f;
    if (tRev.cosH > 1e-6f) {
        FRev = FresnelDielectric(tRev.cosH, tRev.etaI, tRev.etaT);
        if (tRev.thinWalled && FRev < 1.0f) FRev = (2.0f * FRev) / (1.0f + FRev);
    }
    float pdfRev0 = 0.0f;
    (void)CombineGlassMicrofacet<float>(tRev, FRev, FRev, &pdfRev0);

    *pdfFwdOut = pdf0;
    *pdfRevOut = pdfRev0;
    if (lobe.weight <= 0.0f || (g0 <= 0.0f && pdf0 <= 0.0f)) return ZeroF4();
    float s = g0 * lobe.weight * adjointScale;
    return sw.secondaryTerminated ? MakeF4(col4.x * s, 0.0f, 0.0f, 0.0f) : ScaleF4(col4, s);
}

struct ClosureRgbPolicy {
    using Color = Vec3f;
    const SurfaceClosure& c;
    const ClosureEvalContext& ctx;
    float eta1;

    PBRT_HD float Eta1() const { return eta1; }
    PBRT_HD Vec3f LobeColorA(const ClosureLobe& lobe) const { return lobe.colorA; }
    PBRT_HD Vec3f LobeColorB(const ClosureLobe& lobe) const { return lobe.colorB; }
    PBRT_HD Vec3f CoatColor(const Vec3f& col) const { return col; }
    PBRT_HD Vec3f MetalThinFilm(float cosTheta, const Vec3f& etaC, const Vec3f& kC) const {
        return EvalThinFilmConductorRGB(cosTheta, eta1, c.iridescenceIor, etaC, kC,
                                        c.iridescenceThicknessNm);
    }
    PBRT_HD Vec3f DielectricThinFilm(float cosTheta, float baseEta) const {
        return EvalThinFilmDielectricRGB(cosTheta, eta1, c.iridescenceIor, baseEta,
                                         c.iridescenceThicknessNm);
    }
    PBRT_HD Vec3f PrincipledThinFilm(float cosTheta, float baseEta, float m,
                                     const Vec3f& alb) const {
        return EvalIridescenceFresnel(cosTheta, c.iridescenceIor, c.iridescenceThicknessNm, alb,
                                      baseEta, eta1, m);
    }
    PBRT_HD Vec3f EvalMicrofacetGlass(const ClosureLobe& lobe, const Vec3f& wo, const Vec3f& wi,
                                      uint16_t lobeMask, float* pdfFwdOut, float* pdfRevOut) const {
        return EvalMicrofacetGlassRgb(c, lobe, wo, wi, ctx, lobeMask, pdfFwdOut, pdfRevOut);
    }
    PBRT_HD bool SecondaryTerminated() const { return false; }
};

struct ClosureSpectralPolicy {
    using Color = float4;
    const SurfaceClosure& c;
    const ClosureSpectralContext& sctx;
    GpuMaterialSpectral ms;
    const SampledWavelengths& sw;
    float eta1;
    float eta1Override;
    float fallbackEta1;

    PBRT_HD float Eta1() const { return eta1; }
    PBRT_HD float4 LobeColorA(const ClosureLobe& lobe) const {
        auto slot = static_cast<LobeSpdSlot>(lobe.spdSlot);
        int32_t spdId = -1;
        if (slot == LobeSpdSlot::kAlbedo) {
            spdId = ms.albedoSpdId;
        } else if (slot == LobeSpdSlot::kConductorEtaK) {
            spdId = ms.etaSpdId;
        }
        return EvalRgbOrSpd4Ctx(sctx, lobe.colorA, spdId, sw);
    }
    PBRT_HD float4 LobeColorB(const ClosureLobe& lobe) const {
        auto slot = static_cast<LobeSpdSlot>(lobe.spdSlot);
        int32_t spdId = -1;
        if (slot == LobeSpdSlot::kConductorEtaK) {
            spdId = ms.kSpdId;
        } else if (slot == LobeSpdSlot::kGlassKt) {
            spdId = ms.albedoSpdId;
        }
        return EvalRgbOrSpd4Ctx(sctx, lobe.colorB, spdId, sw);
    }
    PBRT_HD float4 CoatColor(const Vec3f& col) const { return EvalRgbOrSpd4Ctx(sctx, col, -1, sw); }
    PBRT_HD float4 MetalThinFilm(float cosTheta, float4 etaC, float4 kC) const {
        return EvalThinFilmMetalCtx4(sctx, cosTheta, c.iridescenceIor, c.iridescenceThicknessNm,
                                     etaC, kC, sw, eta1Override, fallbackEta1);
    }
    PBRT_HD float4 DielectricThinFilm(float cosTheta, float baseEta) const {
        return EvalThinFilmDielectricCtx4(sctx, cosTheta, c.iridescenceIor,
                                          c.iridescenceThicknessNm, baseEta, sw, eta1Override,
                                          fallbackEta1);
    }
    PBRT_HD float4 PrincipledThinFilm(float cosTheta, float baseEta, float m, float4 alb) const {
        return EvalThinFilmPrincipledCtx4(sctx, cosTheta, c.iridescenceIor,
                                          c.iridescenceThicknessNm, baseEta, m, alb, sw,
                                          eta1Override, fallbackEta1);
    }
    PBRT_HD float4 EvalMicrofacetGlass(const ClosureLobe& lobe, const Vec3f& wo, const Vec3f& wi,
                                       uint16_t lobeMask, float* pdfFwdOut,
                                       float* pdfRevOut) const {
        return EvalMicrofacetGlassSpectral4(c, lobe, wo, wi, sw, sctx, lobeMask, pdfFwdOut,
                                            pdfRevOut);
    }
    PBRT_HD bool SecondaryTerminated() const { return sw.secondaryTerminated; }
};

template <typename Policy, bool kNeedRev = true, bool kUseIdxMask = false>
PBRT_HD typename Policy::Color
EvalStandardLobesT(const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi,
                   const float* sheenLtcLut, uint16_t lobeMask, const Policy& policy,
                   float* pdfFwdOut, float* pdfRevOut, uint8_t lobeIdxMask = 0xFFu) {
    using ColorT = typename Policy::Color;
    using CT = BsdfColorTraits<ColorT>;
    *pdfFwdOut = 0.0f;
    if constexpr (kNeedRev) {
        if (pdfRevOut != nullptr) *pdfRevOut = 0.0f;
    }

    uint32_t activeFwdCount = 0u;
    float activeFwdSum = 0.0f;
    if constexpr (!kNeedRev && !kUseIdxMask) {
        if (c.lobeCount == 1u) {
            const ClosureLobe& l0 = c.lobes[0];
            if (LobeMatchesMask(l0.flags, lobeMask) && LobeActiveForWo(l0, wo)) {
                activeFwdCount = 1u;
                activeFwdSum = fmaxf(0.0f, l0.sampleWeight);
            }
        } else {
            activeFwdSum = ActiveWeightSumForWo<false>(c, wo, lobeMask, &activeFwdCount);
        }
    } else {
        activeFwdSum =
            ActiveWeightSumForWo<kUseIdxMask>(c, wo, lobeMask, &activeFwdCount, lobeIdxMask);
    }
    if (activeFwdCount == 0u) return CT::Zero();

    uint32_t activeRevDirectCount = 0u;
    float activeRevDirectSum = 0.0f;
    uint32_t activeRevFlipCount = 0u;
    float activeRevFlipSum = 0.0f;
    if constexpr (kNeedRev) {
        activeRevDirectSum =
            ActiveWeightSumForWo<kUseIdxMask>(c, wi, lobeMask, &activeRevDirectCount, lobeIdxMask);
        Vec3f woFlip(wi.x, wi.y, -wi.z);
        activeRevFlipSum = ActiveWeightSumForWo<kUseIdxMask>(c, woFlip, lobeMask,
                                                             &activeRevFlipCount, lobeIdxMask);
    }

    float sheenAtten = 1.0f;
    ColorT coatMod = CT::One();
    if (wo.z > 1e-6f && wi.z > 1e-6f) {
        if ((c.flags & kClosureFlagHasSheen) != 0u) {
            sheenAtten = ComputeSheenAttenScalar(c, sheenLtcLut, wo.z, wi.z);
        }
        if ((c.flags & kClosureFlagHasCoat) != 0u) {
            coatMod = ComputeCoatModT<Policy>(c, wo.z, wi.z, policy);
        }
    }

    ColorT fSum = CT::Zero();
    float pdfFwdSum = 0.0f;
    float pdfRevSum = 0.0f;

    uint8_t nLobes = c.lobeCount;
    for (uint8_t i = 0u; i < nLobes && i < kMaxClosureLobes; ++i) {
        if constexpr (kUseIdxMask) {
            if ((lobeIdxMask & static_cast<uint8_t>(1u << i)) == 0u) continue;
        }
        const ClosureLobe& lobe = c.lobes[i];
        if constexpr (!kNeedRev && !kUseIdxMask) {
            if (nLobes > 1u) {
                if (!LobeMatchesMask(lobe.flags, lobeMask)) continue;
                if (!LobeActiveForWo(lobe, wo)) continue;
            }
        } else {
            if (!LobeMatchesMask(lobe.flags, lobeMask)) continue;
            if (!LobeActiveForWo(lobe, wo)) continue;
        }

        auto kind = static_cast<ClosureLobeKind>(lobe.kind);
        if (kind == ClosureLobeKind::kDeltaReflect || kind == ClosureLobeKind::kDeltaGlass ||
            kind == ClosureLobeKind::kInterface || kind == ClosureLobeKind::kNone) {
            continue;
        }

        float pFwd = (!kNeedRev && !kUseIdxMask && nLobes == 1u)
                         ? 1.0f
                         : NormalizedLobeProb(lobe, activeFwdSum, activeFwdCount);
        float lobePdfFwd = 0.0f;
        float lobePdfRev = 0.0f;
        ColorT lobeF = CT::Zero();
        bool usesFlippedRev = false;

        switch (kind) {
        case ClosureLobeKind::kDiffuseEon:
            lobeF = EvalDiffuseEonLobeT(c, lobe, wo, wi, policy, &lobePdfFwd, &lobePdfRev);
            break;
        case ClosureLobeKind::kDiffuseTransmission:
            lobeF = EvalDiffuseTransLobeT(lobe, wo, wi, policy, &lobePdfFwd, &lobePdfRev);
            usesFlippedRev = true;
            break;
        case ClosureLobeKind::kSubstrateDiffuse:
            lobeF = EvalSubstrateDiffuseLobeT(lobe, wo, wi, policy, &lobePdfFwd, &lobePdfRev);
            break;
        case ClosureLobeKind::kMicrofacetReflect:
            lobeF = EvalMicrofacetReflectLobeT(c, lobe, wo, wi, policy, &lobePdfFwd, &lobePdfRev);
            break;
        case ClosureLobeKind::kClearcoat:
            lobeF = EvalClearcoatLobeT(lobe, wo, wi, policy, &lobePdfFwd, &lobePdfRev);
            break;
        case ClosureLobeKind::kSheenLtc:
            lobeF = EvalSheenLtcLobeT(lobe, wo, wi, sheenLtcLut, policy, &lobePdfFwd, &lobePdfRev);
            break;
        case ClosureLobeKind::kMicrofacetGlass:
            lobeF = policy.EvalMicrofacetGlass(lobe, wo, wi, lobeMask, &lobePdfFwd, &lobePdfRev);
            break;
        default:
            break;
        }

        if (wo.z > 1e-6f && wi.z > 1e-6f) {
            lobeF = ApplyLobeCoatAndSheenT(lobe, lobeF, sheenAtten, coatMod);
        }
        fSum = CT::Add(fSum, lobeF);
        pdfFwdSum += pFwd * lobePdfFwd;
        if constexpr (kNeedRev) {
            float pRev = usesFlippedRev
                             ? NormalizedLobeProb(lobe, activeRevFlipSum, activeRevFlipCount)
                             : NormalizedLobeProb(lobe, activeRevDirectSum, activeRevDirectCount);
            pdfRevSum += pRev * lobePdfRev;
        }
    }

    *pdfFwdOut = isfinite(pdfFwdSum) ? fmaxf(0.0f, pdfFwdSum) : 0.0f;
    if constexpr (kNeedRev) {
        if (pdfRevOut != nullptr) {
            *pdfRevOut = isfinite(pdfRevSum) ? fmaxf(0.0f, pdfRevSum) : 0.0f;
        }
    }
    return fSum;
}

PBRT_HD bool SelectActiveClosureLobe(const SurfaceClosure& c, const Vec3f& wo, uint16_t lobeMask,
                                     float uChoice, uint8_t* outIdx, float* outProb,
                                     float* outUInner) {
    uint32_t activeCount = 0u;
    float activeSum = ActiveWeightSumForWo(c, wo, lobeMask, &activeCount);
    if (activeCount == 0u) return false;

    float uc = Clamp(uChoice, 0.0f, 0.999999f);
    uint8_t chosenIdx = 0xFFu;
    float chosenProb = 0.0f;
    float cdfPrev = 0.0f;
    float cdf = 0.0f;
    uint8_t lastActiveIdx = 0xFFu;
    float lastActiveProb = 0.0f;
    float lastCdfPrev = 0.0f;

    for (uint8_t i = 0u; i < c.lobeCount && i < kMaxClosureLobes; ++i) {
        const ClosureLobe& lobe = c.lobes[i];
        if (!LobeMatchesMask(lobe.flags, lobeMask)) continue;
        if (!LobeActiveForWo(lobe, wo)) continue;
        float p = NormalizedLobeProb(lobe, activeSum, activeCount);
        if (p <= 0.0f) continue;
        lastActiveIdx = i;
        lastActiveProb = p;
        lastCdfPrev = cdf;
        if (uc < cdf + p && chosenIdx == 0xFFu) {
            chosenIdx = i;
            chosenProb = p;
            cdfPrev = cdf;
        }
        cdf += p;
    }
    if (chosenIdx == 0xFFu) {
        chosenIdx = lastActiveIdx;
        chosenProb = lastActiveProb;
        cdfPrev = lastCdfPrev;
    }
    if (chosenIdx == 0xFFu || chosenProb <= 0.0f) return false;

    *outIdx = chosenIdx;
    *outProb = chosenProb;
    *outUInner = Clamp((uc - cdfPrev) / fmaxf(1e-6f, chosenProb), 0.0f, 0.999999f);
    return true;
}

PBRT_HD Vec3f SampleLobeDirection(const SurfaceClosure& c, const ClosureLobe& lobe, const Vec3f& wo,
                                  const Vec2f& u, float uInner, const ClosureEvalContext& ctx,
                                  float glassEtaIOver, float glassEtaTOver, bool* outIsDelta,
                                  bool* outIsTrans, Vec3f* outDeltaF, float* outDeltaPdfFwd,
                                  float* outDeltaPdfRev, bool* outValid) {
    *outIsDelta = false;
    *outIsTrans = false;
    *outDeltaF = Vec3f(0.0f);
    *outDeltaPdfFwd = 0.0f;
    *outDeltaPdfRev = 0.0f;
    *outValid = false;

    auto kind = static_cast<ClosureLobeKind>(lobe.kind);
    if (kind == ClosureLobeKind::kDiffuseEon || kind == ClosureLobeKind::kSubstrateDiffuse) {
        if (wo.z <= 1e-6f) return Vec3f(0.0f);
        Vec3f wi = SampleCosineHemisphere(u);
        *outValid = (wi.z > 1e-6f);
        return wi;
    }
    if (kind == ClosureLobeKind::kDiffuseTransmission) {
        if (wo.z <= 1e-6f) return Vec3f(0.0f);
        Vec3f wi = SampleCosineHemisphere(u);
        wi.z = -wi.z;
        *outIsTrans = true;
        *outValid = (wi.z < -1e-6f);
        return wi;
    }
    if (kind == ClosureLobeKind::kMicrofacetReflect) {
        if (wo.z <= 1e-6f) return Vec3f(0.0f);
        auto fKind = static_cast<LobeFresnelKind>(lobe.fresnelKind);
        if (fKind == LobeFresnelKind::kConductor) {
            float rMean = 0.5f * (lobe.roughnessU + lobe.roughnessV);
            float msProb =
                (rMean > 0.02f) ? Clamp(1.0f - LookupGgxE(wo.z, rMean), 0.0f, 0.45f) : 0.0f;
            if (uInner >= (1.0f - msProb)) {
                Vec3f wi = SampleCosineHemisphere(u);
                *outValid = (wi.z > 1e-6f);
                return wi;
            }
        }
        float ax = RoughnessToAlpha(lobe.roughnessU);
        float ay = RoughnessToAlpha(lobe.roughnessV);
        Vec3f wh = SampleGGXVNDF(wo, ax, ay, u);
        Vec3f wi = Reflect(wo, wh);
        *outValid = (wi.z > 1e-6f);
        return wi;
    }
    if (kind == ClosureLobeKind::kClearcoat) {
        if (wo.z <= 1e-6f) return Vec3f(0.0f);
        float axC = RoughnessToAlpha(lobe.roughnessU);
        float ayC = RoughnessToAlpha(lobe.roughnessV);
        Vec3f wh = SampleGGXVNDF(wo, axC, ayC, u);
        Vec3f wi = Reflect(wo, wh);
        *outValid = (wi.z > 1e-6f);
        return wi;
    }
    if (kind == ClosureLobeKind::kSheenLtc) {
        if (wo.z <= 1e-5f) return Vec3f(0.0f);
        Vec3f wi = SampleLtcSheen(ctx.sheenLtcLut, lobe.roughnessU, wo, u, nullptr);
        *outValid = (wi.z > 1e-5f);
        return wi;
    }
    if (kind == ClosureLobeKind::kDeltaReflect) {
        if (wo.z <= 1e-6f) return Vec3f(0.0f);
        Vec3f wi(-wo.x, -wo.y, wo.z);
        Vec3f F = lobe.colorA;
        if (static_cast<LobeFresnelKind>(lobe.fresnelKind) == LobeFresnelKind::kConductor) {
            float etaI = fmaxf(1e-4f, (c.etaIOverride > 0.0f) ? c.etaIOverride : c.mediumEta1);
            F = FresnelConductor(wo.z, Vec3f(etaI), lobe.colorA, lobe.colorB);
            if ((lobe.flags & kLobeFlagIridescent) != 0u && c.iridescence > 1e-4f) {
                Vec3f fIrid = EvalThinFilmConductorRGB(wo.z, etaI, c.iridescenceIor, lobe.colorA,
                                                       lobe.colorB, c.iridescenceThicknessNm);
                F = Lerp(Clamp(c.iridescence, 0.0f, 1.0f), F, fIrid);
            }
        }
        *outIsDelta = true;
        *outDeltaF = F * (lobe.weight / fmaxf(1e-6f, AbsCosTheta(wi)));
        *outDeltaPdfFwd = 1.0f;
        *outDeltaPdfRev = 1.0f;
        *outValid = true;
        return wi;
    }
    if (kind == ClosureLobeKind::kInterface) {
        if (fabsf(wo.z) < 1e-6f) return Vec3f(0.0f);
        Vec3f wi = -wo;
        *outIsDelta = true;
        *outIsTrans = true;
        *outDeltaF = Vec3f(lobe.weight / fmaxf(1e-6f, fabsf(wi.z)));
        *outDeltaPdfFwd = 1.0f;
        *outDeltaPdfRev = 1.0f;
        *outValid = true;
        return wi;
    }
    if (kind == ClosureLobeKind::kDeltaGlass) {
        float cosO = CosTheta(wo);
        if (fabsf(cosO) < 1e-6f) return Vec3f(0.0f);
        bool thinWalled = (lobe.flags & kLobeFlagThinWalled) != 0u;
        bool entering = (cosO > 0.0f);
        float etaI = glassEtaIOver;
        float etaT = glassEtaTOver;
        if (etaI <= 0.0f || etaT <= 0.0f) {
            ResolveGlassEtasRgb(c, lobe, thinWalled, entering, &etaI, &etaT);
        }
        bool hasIrid = ((lobe.flags & kLobeFlagIridescent) != 0u) && (c.iridescence > 1e-4f);
        Vec3f Fv = EvalGlassThinFilmFresnel(fabsf(cosO), etaI, etaT, thinWalled,
                                            hasIrid ? c.iridescence : 0.0f, c.iridescenceIor,
                                            c.iridescenceThicknessNm);
        float pRefl = hasIrid ? GlassThinFilmSampleProb(Fv) : Fv.x;
        *outIsDelta = true;
        if (uInner < pRefl || pRefl >= 0.999999f) {
            Vec3f wi(-wo.x, -wo.y, wo.z);
            *outDeltaF = lobe.colorA * Fv * (lobe.weight / fmaxf(1e-6f, fabsf(wi.z)));
            *outDeltaPdfFwd = pRefl;
            *outDeltaPdfRev = pRefl;
            *outValid = true;
            return wi;
        }
        if (thinWalled) {
            Vec3f wi = -wo;
            *outIsTrans = true;
            *outDeltaF =
                lobe.colorB * (Vec3f(1.0f) - Fv) * (lobe.weight / fmaxf(1e-6f, fabsf(wi.z)));
            *outDeltaPdfFwd = 1.0f - pRefl;
            *outDeltaPdfRev = 1.0f - pRefl;
            *outValid = true;
            return wi;
        }
        Normal3f n = entering ? Normal3f(0.0f, 0.0f, 1.0f) : Normal3f(0.0f, 0.0f, -1.0f);
        Vec3f wi;
        if (!Refract(wo, n, etaI / etaT, &wi)) {
            return Vec3f(0.0f);
        }
        float factor =
            (ctx.mode == TransportMode::kImportance) ? 1.0f : ((etaI * etaI) / (etaT * etaT));
        *outIsTrans = true;
        *outDeltaF =
            lobe.colorB * (Vec3f(1.0f) - Fv) * (lobe.weight * factor / fmaxf(1e-6f, fabsf(wi.z)));
        *outDeltaPdfFwd = 1.0f - pRefl;
        Vec3f FvRev =
            EvalGlassThinFilmFresnel(fabsf(wi.z), etaT, etaI, false, hasIrid ? c.iridescence : 0.0f,
                                     c.iridescenceIor, c.iridescenceThicknessNm);
        float pReflRev = hasIrid ? GlassThinFilmSampleProb(FvRev) : FvRev.x;
        *outDeltaPdfRev = 1.0f - pReflRev;
        *outValid = true;
        return wi;
    }
    if (kind == ClosureLobeKind::kMicrofacetGlass) {
        float cosO = CosTheta(wo);
        if (fabsf(cosO) < 1e-6f) return Vec3f(0.0f);
        bool thinWalled = (lobe.flags & kLobeFlagThinWalled) != 0u;
        bool entering = (cosO > 0.0f);
        float etaI = glassEtaIOver;
        float etaT = glassEtaTOver;
        if (etaI <= 0.0f || etaT <= 0.0f) {
            ResolveGlassEtasRgb(c, lobe, thinWalled, entering, &etaI, &etaT);
        }
        float etaMatEff = thinWalled ? etaT : (entering ? etaT : etaI);
        GlassMultiScatterSetup ms =
            ComputeGlassMultiScatterSetup(lobe.roughnessU, lobe.roughnessV, etaMatEff, thinWalled,
                                          etaI, etaT, fabsf(cosO), ctx.dielectricELut);
        if (ms.msProb > 0.0f && uInner < ms.msProb) {
            float uBranch = uInner / ms.msProb;
            Vec3f wiCos = SampleCosineHemisphere(u);
            bool chooseReflect = (uBranch < ms.ratioR);
            Vec3f wi = chooseReflect ? (entering ? wiCos : -wiCos) : (entering ? -wiCos : wiCos);
            *outIsTrans = !chooseReflect;
            *outValid = (fabsf(wi.z) > 1e-6f);
            return wi;
        }
        float uRem =
            (ms.msProb > 0.0f) ? ((uInner - ms.msProb) / fmaxf(1e-6f, 1.0f - ms.msProb)) : uInner;
        float ax = RoughnessToAlpha(ms.rEffU);
        float ay = RoughnessToAlpha(ms.rEffV);
        Vec3f woPos = entering ? wo : -wo;
        Vec3f wh = SampleGGXVNDF(woPos, ax, ay, u);
        Vec3f whVis = entering ? wh : -wh;
        float woDotWhVis = Dot(wo, whVis);
        if (woDotWhVis <= 1e-6f) return Vec3f(0.0f);

        float F = FresnelDielectric(woDotWhVis, etaI, etaT);
        if (thinWalled && F < 1.0f) F = (2.0f * F) / (1.0f + F);
        bool hasIrid = ((lobe.flags & kLobeFlagIridescent) != 0u) && (c.iridescence > 1e-4f);
        float pF = hasIrid ? GlassThinFilmSampleProb(EvalGlassThinFilmFresnel(
                                 woDotWhVis, etaI, etaT, thinWalled, c.iridescence,
                                 c.iridescenceIor, c.iridescenceThicknessNm))
                           : F;
        if (uRem < pF) {
            Vec3f wi = Reflect(wo, whVis);
            if (!SameHemisphere(wo, wi)) return Vec3f(0.0f);
            *outValid = true;
            return wi;
        }
        if (thinWalled) {
            Vec3f wiRefl = Reflect(wo, whVis);
            if (!SameHemisphere(wo, wiRefl)) return Vec3f(0.0f);
            Vec3f wi(wiRefl.x, wiRefl.y, -wiRefl.z);
            *outIsTrans = true;
            *outValid = true;
            return wi;
        }
        Vec3f wi;
        if (!Refract(wo, whVis, etaI / etaT, &wi)) return Vec3f(0.0f);
        if (SameHemisphere(wo, wi)) return Vec3f(0.0f);
        *outIsTrans = true;
        *outValid = true;
        return wi;
    }
    return Vec3f(0.0f);
}

struct ClosureSpecLayeredSample {
    BSDFSample bs;
    float4 w4;
};

PBRT_HD float4 EvalLayeredTopFresnelCtx4(float cosTheta, float etaI, float etaT,
                                         const GpuMaterial& topMat, const SampledWavelengths& sw) {
    bool matched = (fabsf(etaI - etaT) <= 1e-4f);
    if (matched && topMat.iridescence <= 1e-4f) {
        return ZeroF4();
    }
    float fDiel = matched ? 0.0f : FresnelDielectric(cosTheta, etaI, etaT);
    if (topMat.iridescence <= 1e-4f) {
        return sw.secondaryTerminated ? MakeF4(fDiel, 0.0f, 0.0f, 0.0f)
                                      : MakeF4(fDiel, fDiel, fDiel, fDiel);
    }
    float irid = Clamp(topMat.iridescence, 0.0f, 1.0f);
    auto lane = [&](float lam) -> float {
        float fi = EvalThinFilmAirySpectralImpl(cosTheta, etaI, topMat.iridescenceIor, etaT, 0.0f,
                                                topMat.iridescenceThicknessNm, lam);
        return Clamp(Lerp(irid, fDiel, fi), 0.0f, 1.0f);
    };
    float f0 = lane(sw.lambda[0]);
    if (sw.secondaryTerminated) return MakeF4(f0, 0.0f, 0.0f, 0.0f);
    return MakeF4(f0, lane(sw.lambda[1]), lane(sw.lambda[2]), lane(sw.lambda[3]));
}

PBRT_HD float4 LayeredTransmittanceCtx4(float4 sig4, float thickness, float absCosTheta,
                                        bool secTerm) {
    if (thickness <= 1e-7f || MaxCompF4(sig4) <= 1e-7f) {
        return OnesF4(secTerm);
    }
    float dist = thickness / fmaxf(0.05f, absCosTheta);
    return MakeF4(expf(-sig4.x * dist), secTerm ? 0.0f : expf(-sig4.y * dist),
                  secTerm ? 0.0f : expf(-sig4.z * dist), secTerm ? 0.0f : expf(-sig4.w * dist));
}

template <bool kUseIdxMask>
PBRT_HD ClosureEvalResult EvalClosureStandardFwdT(const SurfaceClosure& c, const Vec3f& wo,
                                                  const Vec3f& wi, const ClosureEvalContext& ctx,
                                                  uint16_t lobeMask, uint8_t lobeIdxMask) {
    ClosureEvalResult res{};
    if constexpr (kUseIdxMask) {
        if (lobeIdxMask == 0u) return res;
    }
    if (c.lobeCount == 0u || lobeMask == 0u || c.tier != ClosureTier::kStandard) return res;
    if (fabsf(wo.z) < 1e-6f || fabsf(wi.z) < 1e-6f) return res;

    float eta1 = fmaxf(1e-4f, (c.etaIOverride > 0.0f) ? c.etaIOverride : c.mediumEta1);
    ClosureRgbPolicy policy{c, ctx, eta1};
    Vec3f fSum = EvalStandardLobesT<ClosureRgbPolicy, false, kUseIdxMask>(
        c, wo, wi, ctx.sheenLtcLut, lobeMask, policy, &res.pdfFwd, nullptr, lobeIdxMask);
    res.f = IsFinite(fSum) ? Max(fSum, Vec3f(0.0f)) : Vec3f(0.0f);
    return res;
}

template <bool kUseIdxMask>
PBRT_HD ClosureSpectralEvalResult EvalClosureStandardSpectral4FwdT(
    const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi, const SampledWavelengths& sw,
    const ClosureSpectralContext& sctx, uint16_t lobeMask, uint8_t lobeIdxMask) {
    ClosureSpectralEvalResult res{};
    if constexpr (kUseIdxMask) {
        if (lobeIdxMask == 0u) return res;
    }
    if (c.lobeCount == 0u || lobeMask == 0u || c.tier != ClosureTier::kStandard) return res;
    if (fabsf(wo.z) < 1e-6f || fabsf(wi.z) < 1e-6f) return res;

    float fallbackEta1 = fmaxf(1e-4f, c.mediumEta1);
    float eta1Over =
        (sctx.topMedMatId == kAirMatSentinel && c.etaIOverride > 0.0f) ? c.etaIOverride : -1.0f;
    float eta1 = (eta1Over > 0.0f) ? eta1Over
                                   : ResolveIncidentEtaSpectralCtx(sctx, sctx.topMedMatId,
                                                                   sw.lambda[0], fallbackEta1);
    GpuMaterialSpectral ms = LookupSpectralEntry(sctx, c.sourceMatId);
    ClosureSpectralPolicy policy{c, sctx, ms, sw, eta1, eta1Over, fallbackEta1};
    float4 fSum = EvalStandardLobesT<ClosureSpectralPolicy, false, kUseIdxMask>(
        c, wo, wi, sctx.sheenLtcLut, lobeMask, policy, &res.pdfFwd, nullptr, lobeIdxMask);
    if (sw.secondaryTerminated) {
        fSum = TermSec4(fSum);
    }
    res.f4 = IsFiniteF4(fSum) ? MakeF4(fmaxf(0.0f, fSum.x), fmaxf(0.0f, fSum.y),
                                       fmaxf(0.0f, fSum.z), fmaxf(0.0f, fSum.w))
                              : ZeroF4();
    return res;
}

template <bool kAllowSpecial = true, typename Sink>
PBRT_HD void BuildClosureIntoSink(const Sink& sink, const GpuMaterial& matIn,
                                  const GpuMaterialExt* extIn, const ClosureBuildParams& params);

} // namespace closure_detail

PBRT_HD SurfaceClosure
BuildClosureFromMaterial(const GpuMaterial& mat, const GpuMaterialExt* ext = nullptr,
                         const ClosureBuildParams& params = ClosureBuildParams{});

PBRT_HD_NOINLINE ClosureEvalResult EvalClosureStandardFwd(
    const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi,
    const ClosureEvalContext& ctx = ClosureEvalContext{}, uint16_t lobeMask = kLobeMaskAll) {
    return closure_detail::EvalClosureStandardFwdT<false>(c, wo, wi, ctx, lobeMask, 0xFFu);
}

PBRT_HD_NOINLINE ClosureEvalResult EvalClosureStandardIdxMaskFwd(
    const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi,
    const ClosureEvalContext& ctx = ClosureEvalContext{}, uint8_t lobeIdxMask = 0xFFu) {
    return closure_detail::EvalClosureStandardFwdT<true>(c, wo, wi, ctx, kLobeMaskAll, lobeIdxMask);
}

PBRT_HD ClosureSample SampleClosureStandardFwd(const SurfaceClosure& c, const Vec3f& wo,
                                               const Vec2f& u, float uChoice,
                                               const ClosureEvalContext& ctx = ClosureEvalContext{},
                                               uint16_t lobeMask = kLobeMaskAll) {
    ClosureSample s{};
    if (c.lobeCount == 0u || lobeMask == 0u || c.tier != ClosureTier::kStandard) return s;
    if (fabsf(wo.z) < 1e-6f) return s;

    uint8_t chosenIdx = 0xFFu;
    float chosenProb = 0.0f;
    float uInner = 0.0f;
    if (!closure_detail::SelectActiveClosureLobe(c, wo, lobeMask, uChoice, &chosenIdx, &chosenProb,
                                                 &uInner)) {
        return s;
    }

    const ClosureLobe& chosen = c.lobes[chosenIdx];
    bool isDelta = false;
    bool isTrans = false;
    Vec3f deltaF(0.0f);
    float deltaPdfFwd = 0.0f;
    float deltaPdfRev = 0.0f;
    bool dirValid = false;
    Vec3f wi = closure_detail::SampleLobeDirection(c, chosen, wo, u, uInner, ctx, c.etaIOverride,
                                                   c.etaTOverride, &isDelta, &isTrans, &deltaF,
                                                   &deltaPdfFwd, &deltaPdfRev, &dirValid);
    if (!dirValid) return s;
    if (!closure_detail::DirectionMatchesMask(wo, wi, lobeMask)) return s;

    s.wiLocal = wi;
    s.lobeFlags = chosen.flags;
    s.lobeKind = static_cast<ClosureLobeKind>(chosen.kind);
    s.lobeIdx = chosenIdx;
    s.isDelta = isDelta;
    s.isTransmission = !SameHemisphere(wo, wi);
    s.isDiffuse = ((chosen.flags & kLobeFlagDiffuse) != 0u) && !s.isTransmission;
    s.sampledRoughness = closure_detail::LobeEffectiveRoughness(chosen);

    if (isDelta) {
        s.f = deltaF;
        s.pdfFwd = deltaPdfFwd * chosenProb;
        s.pdfRev = 0.0f;
        s.valid = (s.pdfFwd > 1e-6f && IsFinite(s.f));
        return s;
    }

    ClosureEvalResult ev = EvalClosureStandardFwd(c, wo, wi, ctx, lobeMask);
    s.f = ev.f;
    s.pdfFwd = ev.pdfFwd;
    s.pdfRev = 0.0f;
    s.valid = (s.pdfFwd > 1e-6f && IsFinite(s.f));
    return s;
}

PBRT_HD_NOINLINE ClosureEvalResult EvalClosureStandard(
    const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi,
    const ClosureEvalContext& ctx = ClosureEvalContext{}, uint16_t lobeMask = kLobeMaskAll) {
    ClosureEvalResult res{};
    if (c.lobeCount == 0u || lobeMask == 0u || c.tier != ClosureTier::kStandard) return res;
    if (fabsf(wo.z) < 1e-6f || fabsf(wi.z) < 1e-6f) return res;

    float eta1 = fmaxf(1e-4f, (c.etaIOverride > 0.0f) ? c.etaIOverride : c.mediumEta1);
    closure_detail::ClosureRgbPolicy policy{c, ctx, eta1};
    Vec3f fSum = closure_detail::EvalStandardLobesT(c, wo, wi, ctx.sheenLtcLut, lobeMask, policy,
                                                    &res.pdfFwd, &res.pdfRev);
    res.f = IsFinite(fSum) ? Max(fSum, Vec3f(0.0f)) : Vec3f(0.0f);
    return res;
}

PBRT_HD ClosureSample SampleClosureStandard(const SurfaceClosure& c, const Vec3f& wo,
                                            const Vec2f& u, float uChoice,
                                            const ClosureEvalContext& ctx = ClosureEvalContext{},
                                            uint16_t lobeMask = kLobeMaskAll) {
    ClosureSample s{};
    if (c.lobeCount == 0u || lobeMask == 0u || c.tier != ClosureTier::kStandard) return s;
    if (fabsf(wo.z) < 1e-6f) return s;

    uint8_t chosenIdx = 0xFFu;
    float chosenProb = 0.0f;
    float uInner = 0.0f;
    if (!closure_detail::SelectActiveClosureLobe(c, wo, lobeMask, uChoice, &chosenIdx, &chosenProb,
                                                 &uInner)) {
        return s;
    }

    const ClosureLobe& chosen = c.lobes[chosenIdx];

    bool isDelta = false;
    bool isTrans = false;
    Vec3f deltaF(0.0f);
    float deltaPdfFwd = 0.0f;
    float deltaPdfRev = 0.0f;
    bool dirValid = false;
    Vec3f wi = closure_detail::SampleLobeDirection(c, chosen, wo, u, uInner, ctx, c.etaIOverride,
                                                   c.etaTOverride, &isDelta, &isTrans, &deltaF,
                                                   &deltaPdfFwd, &deltaPdfRev, &dirValid);
    if (!dirValid) return s;
    if (!closure_detail::DirectionMatchesMask(wo, wi, lobeMask)) return s;

    s.wiLocal = wi;
    s.lobeFlags = chosen.flags;
    s.lobeKind = static_cast<ClosureLobeKind>(chosen.kind);
    s.lobeIdx = chosenIdx;
    s.isDelta = isDelta;
    s.isTransmission = !SameHemisphere(wo, wi);
    s.isDiffuse = ((chosen.flags & kLobeFlagDiffuse) != 0u) && !s.isTransmission;
    s.sampledRoughness = closure_detail::LobeEffectiveRoughness(chosen);

    if (isDelta) {
        uint32_t activeRevCount = 0u;
        float activeRevSum = closure_detail::ActiveWeightSumForWo(c, wi, lobeMask, &activeRevCount);
        float pRev = closure_detail::NormalizedLobeProb(chosen, activeRevSum, activeRevCount);
        s.f = deltaF;
        s.pdfFwd = deltaPdfFwd * chosenProb;
        s.pdfRev = deltaPdfRev * pRev;
        s.valid = (s.pdfFwd > 1e-6f && IsFinite(s.f));
        return s;
    }

    ClosureEvalResult ev = EvalClosureStandard(c, wo, wi, ctx, lobeMask);
    s.f = ev.f;
    s.pdfFwd = ev.pdfFwd;
    s.pdfRev = ev.pdfRev;
    s.valid = (s.pdfFwd > 1e-6f && IsFinite(s.f));
    return s;
}

PBRT_HD_NOINLINE ClosureSpectralEvalResult EvalClosureStandardSpectral4Fwd(
    const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi, const SampledWavelengths& sw,
    const ClosureSpectralContext& sctx, uint16_t lobeMask = kLobeMaskAll) {
    return closure_detail::EvalClosureStandardSpectral4FwdT<false>(c, wo, wi, sw, sctx, lobeMask,
                                                                   0xFFu);
}

PBRT_HD_NOINLINE ClosureSpectralEvalResult EvalClosureStandardSpectral4IdxMaskFwd(
    const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi, const SampledWavelengths& sw,
    const ClosureSpectralContext& sctx, uint8_t lobeIdxMask = 0xFFu) {
    return closure_detail::EvalClosureStandardSpectral4FwdT<true>(c, wo, wi, sw, sctx, kLobeMaskAll,
                                                                  lobeIdxMask);
}

PBRT_HD_NOINLINE ClosureSpectralEvalResult EvalClosureStandardSpectral4(
    const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi, const SampledWavelengths& sw,
    const ClosureSpectralContext& sctx, uint16_t lobeMask = kLobeMaskAll) {
    ClosureSpectralEvalResult res{};
    if (c.lobeCount == 0u || lobeMask == 0u || c.tier != ClosureTier::kStandard) return res;
    if (fabsf(wo.z) < 1e-6f || fabsf(wi.z) < 1e-6f) return res;

    float fallbackEta1 = fmaxf(1e-4f, c.mediumEta1);
    float eta1Over = (sctx.topMedMatId == closure_detail::kAirMatSentinel && c.etaIOverride > 0.0f)
                         ? c.etaIOverride
                         : -1.0f;
    float eta1 = (eta1Over > 0.0f) ? eta1Over
                                   : closure_detail::ResolveIncidentEtaSpectralCtx(
                                         sctx, sctx.topMedMatId, sw.lambda[0], fallbackEta1);
    GpuMaterialSpectral ms = closure_detail::LookupSpectralEntry(sctx, c.sourceMatId);
    closure_detail::ClosureSpectralPolicy policy{c, sctx, ms, sw, eta1, eta1Over, fallbackEta1};
    float4 fSum = closure_detail::EvalStandardLobesT(c, wo, wi, sctx.sheenLtcLut, lobeMask, policy,
                                                     &res.pdfFwd, &res.pdfRev);
    if (sw.secondaryTerminated) {
        fSum = closure_detail::TermSec4(fSum);
    }
    res.f4 = closure_detail::IsFiniteF4(fSum)
                 ? closure_detail::MakeF4(fmaxf(0.0f, fSum.x), fmaxf(0.0f, fSum.y),
                                          fmaxf(0.0f, fSum.z), fmaxf(0.0f, fSum.w))
                 : closure_detail::ZeroF4();
    return res;
}

template <bool kNeedRev = true>
PBRT_HD ClosureSpectralSample SampleClosureStandardSpectral4T(const SurfaceClosure& c,
                                                              const Vec3f& wo, const Vec2f& u,
                                                              float uChoice,
                                                              const SampledWavelengths& sw,
                                                              const ClosureSpectralContext& sctx,
                                                              uint16_t lobeMask = kLobeMaskAll) {
    ClosureSpectralSample out{};
    if (c.lobeCount == 0u || lobeMask == 0u || c.tier != ClosureTier::kStandard) return out;
    if (fabsf(wo.z) < 1e-6f) return out;

    uint8_t chosenIdx = 0xFFu;
    float chosenProb = 0.0f;
    float uInner = 0.0f;
    if (!closure_detail::SelectActiveClosureLobe(c, wo, lobeMask, uChoice, &chosenIdx, &chosenProb,
                                                 &uInner)) {
        return out;
    }

    const ClosureLobe& chosen = c.lobes[chosenIdx];
    auto chosenKind = static_cast<ClosureLobeKind>(chosen.kind);
    bool isDispersive = closure_detail::IsClosureDispersiveCtx(c, sctx);

    float heroEtaI = c.etaIOverride;
    float heroEtaT = c.etaTOverride;
    if ((chosenKind == ClosureLobeKind::kDeltaGlass ||
         chosenKind == ClosureLobeKind::kMicrofacetGlass) &&
        (heroEtaI <= 0.0f || heroEtaT <= 0.0f)) {
        bool thinW = (chosen.flags & kLobeFlagThinWalled) != 0u;
        float ek0 = chosen.eta;
        closure_detail::ResolveClosureGlassEtasSpectral(c, chosen, sctx, sw.lambda[0], thinW,
                                                        wo.z > 0.0f, &ek0, &heroEtaI, &heroEtaT);
    }

    ClosureEvalContext evalCtx = ToClosureEvalContext(sctx);
    bool isDelta = false;
    bool isTrans = false;
    Vec3f deltaF(0.0f);
    float deltaPdfFwd = 0.0f;
    float deltaPdfRev = 0.0f;
    bool dirValid = false;
    Vec3f wi = closure_detail::SampleLobeDirection(c, chosen, wo, u, uInner, evalCtx, heroEtaI,
                                                   heroEtaT, &isDelta, &isTrans, &deltaF,
                                                   &deltaPdfFwd, &deltaPdfRev, &dirValid);
    if (!dirValid || !closure_detail::DirectionMatchesMask(wo, wi, lobeMask)) return out;

    out.sample.wiLocal = wi;
    out.sample.lobeFlags = chosen.flags;
    out.sample.lobeKind = chosenKind;
    out.sample.lobeIdx = chosenIdx;
    out.sample.isDelta = isDelta;
    out.sample.isTransmission = !SameHemisphere(wo, wi);
    out.sample.isDiffuse = ((chosen.flags & kLobeFlagDiffuse) != 0u) && !out.sample.isTransmission;
    out.sample.sampledRoughness = closure_detail::LobeEffectiveRoughness(chosen);

    if (isDelta) {
        out.sample.pdfFwd = deltaPdfFwd * chosenProb;
        if constexpr (kNeedRev) {
            uint32_t activeRevCount = 0u;
            float activeRevSum =
                closure_detail::ActiveWeightSumForWo(c, wi, lobeMask, &activeRevCount);
            float pRev = closure_detail::NormalizedLobeProb(chosen, activeRevSum, activeRevCount);
            out.sample.pdfRev = deltaPdfRev * pRev;
        }
        if (out.sample.pdfFwd <= 1e-6f) return out;

        float weightScale = chosen.weight / fmaxf(1e-6f, chosenProb);
        GpuMaterialSpectral ms = closure_detail::LookupSpectralEntry(sctx, c.sourceMatId);

        if (chosenKind == ClosureLobeKind::kInterface) {
            out.w4 = closure_detail::ScaleF4(closure_detail::OnesF4(sw.secondaryTerminated),
                                             weightScale);
        } else if (chosenKind == ClosureLobeKind::kDeltaReflect) {
            if (static_cast<LobeFresnelKind>(chosen.fresnelKind) == LobeFresnelKind::kConductor) {
                float4 eta4 =
                    closure_detail::EvalRgbOrSpd4Ctx(sctx, chosen.colorA, ms.etaSpdId, sw);
                float4 k4 = closure_detail::EvalRgbOrSpd4Ctx(sctx, chosen.colorB, ms.kSpdId, sw);
                float cosO = fmaxf(1e-6f, fabsf(wo.z));
                float fallbackEta1 = fmaxf(1e-4f, c.mediumEta1);
                float eta1Over =
                    (sctx.topMedMatId == closure_detail::kAirMatSentinel && c.etaIOverride > 0.0f)
                        ? c.etaIOverride
                        : -1.0f;
                float eta1 = (eta1Over > 0.0f)
                                 ? eta1Over
                                 : closure_detail::ResolveIncidentEtaSpectralCtx(
                                       sctx, sctx.topMedMatId, sw.lambda[0], fallbackEta1);
                Vec3f f012 = FresnelConductor(cosO, Vec3f(eta1), Vec3f(eta4.x, eta4.y, eta4.z),
                                              Vec3f(k4.x, k4.y, k4.z));
                float f3 = sw.secondaryTerminated
                               ? 0.0f
                               : FresnelConductorScalar(cosO, eta1, eta4.w, k4.w);
                if ((chosen.flags & kLobeFlagIridescent) != 0u && c.iridescence > 1e-4f) {
                    float irid = Clamp(c.iridescence, 0.0f, 1.0f);
                    float4 fIrid4 = closure_detail::EvalThinFilmMetalCtx4(
                        sctx, cosO, c.iridescenceIor, c.iridescenceThicknessNm, eta4, k4, sw,
                        eta1Over, fallbackEta1);
                    f012 = Lerp(irid, f012, Vec3f(fIrid4.x, fIrid4.y, fIrid4.z));
                    if (!sw.secondaryTerminated) f3 = Lerp(irid, f3, fIrid4.w);
                }
                out.w4 = closure_detail::ScaleF4(closure_detail::MakeF4(f012.x, f012.y, f012.z, f3),
                                                 weightScale);
            } else {
                float4 spec4 = closure_detail::EvalRgbOrSpd4Ctx(sctx, chosen.colorA, -1, sw);
                out.w4 = closure_detail::ScaleF4(spec4, weightScale);
            }
        } else if (chosenKind == ClosureLobeKind::kDeltaGlass) {
            bool thinWalled = (chosen.flags & kLobeFlagThinWalled) != 0u;
            bool entering = (wo.z > 0.0f);
            bool hasIrid = ((chosen.flags & kLobeFlagIridescent) != 0u) && (c.iridescence > 1e-4f);
            bool importanceMode = (sctx.mode == TransportMode::kImportance);
            float cosO = fabsf(wo.z);
            int32_t ktSpd = (static_cast<LobeSpdSlot>(chosen.spdSlot) == LobeSpdSlot::kGlassKt)
                                ? ms.albedoSpdId
                                : -1;

            if (hasIrid) {
                float irid = Clamp(c.iridescence, 0.0f, 1.0f);
                Vec3f FvRgb =
                    EvalGlassThinFilmFresnel(cosO, heroEtaI, heroEtaT, thinWalled, c.iridescence,
                                             c.iridescenceIor, c.iridescenceThicknessNm);
                float pRefl = GlassThinFilmSampleProb(FvRgb);
                float sampleProb = out.sample.isTransmission ? (1.0f - pRefl) : pRefl;
                float invProb = 1.0f / fmaxf(1e-6f, sampleProb);
                if (out.sample.isTransmission && isDispersive) {
                    out.terminateSecondary = true;
                }
                bool termSec =
                    sw.secondaryTerminated || (out.sample.isTransmission && isDispersive);
                float4 col4 = out.sample.isTransmission
                                  ? closure_detail::EvalRgbOrSpd4Ctx(sctx, chosen.colorB, ktSpd, sw)
                                  : closure_detail::EvalRgbOrSpd4Ctx(sctx, chosen.colorA, -1, sw);
                auto evalLane = [&](int k, float lam, float colVal) -> float {
                    float eI = heroEtaI;
                    float eT = heroEtaT;
                    if (k > 0 && isDispersive) {
                        float ek = chosen.eta;
                        closure_detail::ResolveClosureGlassEtasSpectral(
                            c, chosen, sctx, lam, thinWalled, entering, &ek, &eI, &eT);
                    }
                    float Fk = closure_detail::EvalThinFilmGlassLane(cosO, eI, eT, thinWalled, irid,
                                                                     c.iridescenceIor,
                                                                     c.iridescenceThicknessNm, lam);
                    if (out.sample.isTransmission) {
                        float etaRatio = (thinWalled || importanceMode)
                                             ? 1.0f
                                             : ((eI * eI) / fmaxf(1e-6f, eT * eT));
                        return colVal * etaRatio * (1.0f - Fk) * invProb;
                    }
                    return colVal * Fk * invProb;
                };
                float w0 = evalLane(0, sw.lambda[0], col4.x);
                float4 w4 = termSec ? closure_detail::MakeF4(w0, 0.0f, 0.0f, 0.0f)
                                    : closure_detail::MakeF4(w0, evalLane(1, sw.lambda[1], col4.y),
                                                             evalLane(2, sw.lambda[2], col4.z),
                                                             evalLane(3, sw.lambda[3], col4.w));
                out.w4 = closure_detail::ScaleF4(w4, weightScale);
            } else if (out.sample.isTransmission) {
                if (isDispersive) out.terminateSecondary = true;
                float etaRatio = (thinWalled || importanceMode)
                                     ? 1.0f
                                     : ((heroEtaI * heroEtaI) / fmaxf(1e-6f, heroEtaT * heroEtaT));
                float4 alb4 = closure_detail::EvalRgbOrSpd4Ctx(sctx, chosen.colorB, ktSpd, sw);
                float4 w4 = closure_detail::ScaleF4(alb4, etaRatio * weightScale);
                out.w4 =
                    (isDispersive || sw.secondaryTerminated) ? closure_detail::TermSec4(w4) : w4;
            } else {
                float4 spec4 = closure_detail::EvalRgbOrSpd4Ctx(sctx, chosen.colorA, -1, sw);
                if (!isDispersive || sw.secondaryTerminated) {
                    float4 w4 = closure_detail::ScaleF4(spec4, weightScale);
                    out.w4 = sw.secondaryTerminated ? closure_detail::TermSec4(w4) : w4;
                } else {
                    float f0 = FresnelDielectric(cosO, heroEtaI, heroEtaT);
                    if (thinWalled && f0 < 1.0f) f0 = (2.0f * f0) / (1.0f + f0);
                    f0 = fmaxf(1e-6f, f0);
                    auto scaleRefl = [&](float lam, float sVal) -> float {
                        float ek = chosen.eta;
                        float eI = 1.0f;
                        float eT = ek;
                        closure_detail::ResolveClosureGlassEtasSpectral(
                            c, chosen, sctx, lam, thinWalled, entering, &ek, &eI, &eT);
                        float fk = FresnelDielectric(cosO, eI, eT);
                        if (thinWalled && fk < 1.0f) fk = (2.0f * fk) / (1.0f + fk);
                        return sVal * Clamp(fk / f0, 0.0f, 4.0f);
                    };
                    float4 w4 = closure_detail::MakeF4(spec4.x, scaleRefl(sw.lambda[1], spec4.y),
                                                       scaleRefl(sw.lambda[2], spec4.z),
                                                       scaleRefl(sw.lambda[3], spec4.w));
                    out.w4 = closure_detail::ScaleF4(w4, weightScale);
                }
            }
        }
        if (sw.secondaryTerminated) out.w4 = closure_detail::TermSec4(out.w4);
        out.sample.f = Vec3f(out.w4.x * (out.sample.pdfFwd / fmaxf(1e-6f, fabsf(wi.z))));
        out.sample.valid = closure_detail::IsFiniteF4(out.w4);
        return out;
    }

    ClosureSpectralEvalResult ev =
        kNeedRev ? EvalClosureStandardSpectral4(c, wo, wi, sw, sctx, lobeMask)
                 : EvalClosureStandardSpectral4Fwd(c, wo, wi, sw, sctx, lobeMask);
    if (ev.pdfFwd <= 1e-6f) return out;
    bool termHere = (chosenKind == ClosureLobeKind::kMicrofacetGlass && isDispersive &&
                     out.sample.isTransmission);
    if (termHere) out.terminateSecondary = true;

    float fac = fabsf(wi.z) / fmaxf(1e-7f, ev.pdfFwd);
    float4 w4 = closure_detail::ScaleF4(ev.f4, fac);
    if (termHere || sw.secondaryTerminated) {
        w4 = closure_detail::TermSec4(w4);
    }
    out.w4 = w4;
    out.sample.f = Vec3f(ev.f4.x, ev.f4.y, ev.f4.z);
    out.sample.pdfFwd = ev.pdfFwd;
    out.sample.pdfRev = kNeedRev ? ev.pdfRev : 0.0f;
    out.sample.valid = closure_detail::IsFiniteF4(out.w4);
    return out;
}

PBRT_HD ClosureSpectralSample SampleClosureStandardSpectral4Fwd(const SurfaceClosure& c,
                                                                const Vec3f& wo, const Vec2f& u,
                                                                float uChoice,
                                                                const SampledWavelengths& sw,
                                                                const ClosureSpectralContext& sctx,
                                                                uint16_t lobeMask = kLobeMaskAll) {
    return SampleClosureStandardSpectral4T<false>(c, wo, u, uChoice, sw, sctx, lobeMask);
}

PBRT_HD ClosureSpectralSample SampleClosureStandardSpectral4(const SurfaceClosure& c,
                                                             const Vec3f& wo, const Vec2f& u,
                                                             float uChoice,
                                                             const SampledWavelengths& sw,
                                                             const ClosureSpectralContext& sctx,
                                                             uint16_t lobeMask = kLobeMaskAll) {
    return SampleClosureStandardSpectral4T<true>(c, wo, u, uChoice, sw, sctx, lobeMask);
}

PBRT_HD ClosureEvalResult EvalClosure(const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi,
                                      const ClosureEvalContext& ctx = ClosureEvalContext{},
                                      uint16_t lobeMask = kLobeMaskAll);

PBRT_HD ClosureSpectralEvalResult EvalClosureSpectral4(const SurfaceClosure& c, const Vec3f& wo,
                                                       const Vec3f& wi,
                                                       const SampledWavelengths& sw,
                                                       const ClosureSpectralContext& sctx,
                                                       uint16_t lobeMask = kLobeMaskAll);

PBRT_HD ClosureSpectralSample SampleClosureSpectral4(const SurfaceClosure& c, const Vec3f& wo,
                                                     const Vec2f& u, float uChoice,
                                                     const SampledWavelengths& sw,
                                                     const ClosureSpectralContext& sctx,
                                                     uint16_t lobeMask = kLobeMaskAll);

namespace closure_detail {

template <bool kNeedRev = true>
PBRT_HD ClosureSpectralEvalResult EvalClosureHairSpectral4T(const SurfaceClosure& c,
                                                            const Vec3f& wo, const Vec3f& wi,
                                                            const SampledWavelengths& sw,
                                                            const ClosureSpectralContext& sctx,
                                                            uint16_t lobeMask = kLobeMaskAll) {
    ClosureSpectralEvalResult res{};
    if (c.lobeCount == 0u || lobeMask == 0u) return res;
    const ClosureLobe& lobe = c.lobes[0];
    if (!LobeMatchesMask(lobe.flags, lobeMask)) return res;
    if (!DirectionMatchesMask(wo, wi, lobeMask)) return res;
    GpuMaterial hMat{};
    GpuMaterialExt hExt{};
    ReconstructHairMaterial(c, lobe, &hMat, &hExt);

    float sinThetaO = Clamp(wo.x, -0.9999f, 0.9999f);
    float cosThetaO = sqrtf(fmaxf(1e-6f, 1.0f - sinThetaO * sinThetaO));
    float phiO = atan2f(wo.y, wo.z);

    HairScatteringSetup st{};
    ComputeHairScatteringSetup(hMat, &hExt, sinThetaO, cosThetaO, c.hairH, &st);
    Vec3f apRgb[4];
    ComputeHairApRGB(st, lobe.colorA, apRgb);
    HairEvalTerms terms = ComputeHairEvalTerms(st, sinThetaO, cosThetaO, phiO, wi);
    float w[4];
    ComputeHairLobeWeights(apRgb, w);
    res.pdfFwd = DotHairTermsScalar(w, terms.mn);
    if constexpr (kNeedRev) {
        (void)EvalHairBSDFWithSigmaA(hMat, lobe.colorA, wi, wo, &res.pdfRev, c.hairH, &hExt);
    }
    if (res.pdfFwd <= 0.0f) return res;

    float4 sig4 = LiftSigmaASpectralCtx4(sctx.rgb2specLut, lobe.colorA, sw);
    auto evalLane = [&](float sig) -> float {
        float ap[4];
        ComputeHairApScalar(st, sig, ap);
        return DotHairTermsScalar(ap, terms.mn) * terms.invAbsCosI;
    };
    float f0 = evalLane(sig4.x);
    res.f4 = sw.secondaryTerminated
                 ? MakeF4(f0, 0.0f, 0.0f, 0.0f)
                 : MakeF4(f0, evalLane(sig4.y), evalLane(sig4.z), evalLane(sig4.w));
    return res;
}

PBRT_HD ClosureSpectralEvalResult EvalNonLayeredClosureSpectral4(const SurfaceClosure& c,
                                                                 const Vec3f& wo, const Vec3f& wi,
                                                                 const SampledWavelengths& sw,
                                                                 const ClosureSpectralContext& sctx,
                                                                 uint16_t lobeMask) {
    ClosureSpectralEvalResult res{};
    if (c.lobeCount == 0u || lobeMask == 0u) return res;

    if (c.tier == ClosureTier::kSpecial) {
        if (c.lobeCount != 1u) return res;
        const ClosureLobe& lobe = c.lobes[0];
        if (!LobeMatchesMask(lobe.flags, lobeMask)) return res;
        auto kind = static_cast<ClosureLobeKind>(lobe.kind);
        if (kind == ClosureLobeKind::kHair) {
            return EvalClosureHairSpectral4T<true>(c, wo, wi, sw, sctx, lobeMask);
        }
        if (kind == ClosureLobeKind::kSubsurface) {
            if (!DirectionMatchesMask(wo, wi, lobeMask)) return res;
            if (wo.z <= 1e-6f || wi.z <= 1e-6f) return res;
            GpuMaterialSpectral ms = LookupSpectralEntry(sctx, c.sourceMatId);
            float4 alb4 = EvalRgbOrSpd4Ctx(sctx, lobe.colorA, ms.albedoSpdId, sw);
            float4 f4 = EvalEonDiffuseT<float4>(alb4, lobe.roughnessU, wo, wi);
            res.f4 = ScaleF4(sw.secondaryTerminated ? TermSec4(f4) : f4, lobe.weight);
            res.pdfFwd = CosineHemispherePdf(wi.z);
            res.pdfRev = CosineHemispherePdf(wo.z);
            return res;
        }
        return res;
    }

    return EvalClosureStandardSpectral4(c, wo, wi, sw, sctx, lobeMask);
}

struct ClosureSpectralLayeredOps {
    using Color = float4;
    using SampleOut = ClosureSpecLayeredSample;

    const ClosureSpectralContext* sctx;
    const GpuMaterial* topMat;
    const GpuMaterial* botMat;
    const GpuMaterialExt* botExt;
    const SampledWavelengths* sw;
    const float4* sig4;
    uint32_t botId;
    float eta1;
    float eta2;

    PBRT_HD float4 Ones() const { return OnesF4(sw->secondaryTerminated); }
    PBRT_HD float4 OneMinus(float4 v) const { return OneMinusF4(v, sw->secondaryTerminated); }
    PBRT_HD float4 Finalize(float4 v) const { return sw->secondaryTerminated ? TermSec4(v) : v; }
    PBRT_HD float4 Transmittance(float absCosTheta) const {
        return LayeredTransmittanceCtx4(*sig4, topMat->layerThickness, absCosTheta,
                                        sw->secondaryTerminated);
    }
    PBRT_HD float4 TopFresnel(float cosTheta, float etaA, float etaB) const {
        return EvalLayeredTopFresnelCtx4(cosTheta, etaA, etaB, *topMat, *sw);
    }
    PBRT_HD float4 BotGlassFresnel(float cosTheta, float bEta, float e2) const {
        return EvalLayeredTopFresnelCtx4(cosTheta, bEta, e2, *botMat, *sw);
    }
    PBRT_HD float4 BotGlassAlbedo() const {
        GpuMaterialSpectral bMs = LookupSpectralEntry(*sctx, botId);
        return EvalRgbOrSpd4Ctx(*sctx, botMat->albedo, bMs.albedoSpdId, *sw);
    }
    PBRT_HD bool IsBotTransmissive() const { return IsLeafBottomTransmissive(*botMat, botExt); }
    PBRT_HD bool IsBotPureDelta(float) const { return IsLeafBottomPureDelta(*botMat); }
    PBRT_HD_NOINLINE float PdfLayered(const Vec3f& wo, const Vec3f& wi) const {
        LayeredEvalCtx pdfCtx{topMat,
                              botMat,
                              botExt,
                              sctx->dielectricELut,
                              sctx->dielectricEAvgLut,
                              sctx->sheenLtcLut,
                              nullptr,
                              eta1,
                              1,
                              1};
        return PdfLayeredLevel0(&pdfCtx, wo, wi);
    }
    PBRT_HD_NOINLINE float4 EvalTop(const Vec3f& wo, const Vec3f& wi, float* pdfOut) const {
        *pdfOut = 0.0f;
        if (IsLayeredTopSmooth(*topMat, eta1, eta2)) return ZeroF4();
        bool entering = (wo.z > 0.0f);
        float etaI = entering ? eta1 : eta2;
        float etaT = entering ? eta2 : eta1;
        bool matched = (fabsf(etaI - etaT) <= 1e-4f);
        uint32_t gFlags = matched ? kMatFlagThinWalled : kMatFlagNone;
        GlassMicrofacetTerms t =
            EvalGlassMirrorMicrofacet(topMat->roughness, topMat->roughnessV, eta2, gFlags, wo, wi,
                                      etaI, etaT, sctx->dielectricELut, sctx->dielectricEAvgLut);
        if (topMat->iridescence <= 1e-4f) {
            float F = 0.0f;
            if (t.cosH > 1e-6f) {
                F = FresnelDielectric(t.cosH, t.etaI, t.etaT);
                if (t.thinWalled && F < 1.0f) F = (2.0f * F) / (1.0f + F);
            }
            float g = CombineGlassMicrofacet<float>(t, F, F, nullptr);
            return sw->secondaryTerminated ? MakeF4(g, 0.0f, 0.0f, 0.0f) : MakeF4(g, g, g, g);
        }
        float4 F4 = (t.cosH > 1e-6f)
                        ? EvalLayeredTopFresnelCtx4(t.cosH, t.etaI, t.etaT, *topMat, *sw)
                        : ZeroF4();
        float4 g4 = CombineGlassMicrofacet<float4>(t, F4, 0.0f, nullptr);
        return sw->secondaryTerminated ? TermSec4(g4) : g4;
    }
    PBRT_HD float PdfTop(const Vec3f& wo, const Vec3f& wi) const {
        return EvalLayeredTopInterfacePacked(topMat, eta1, eta2, wo, wi, sctx->dielectricELut,
                                             sctx->dielectricEAvgLut)
            .w;
    }
    PBRT_HD_NOINLINE LayeredSampleResult<float4> SampleTop(const Vec3f& wo, const Vec2f& u,
                                                           float uChoice) const {
        LayeredSampleResult<float4> out{};
        out.weight = ZeroF4();
        out.bs = SampleLayeredTopInterface(topMat, eta1, eta2, wo, u, uChoice, sctx->dielectricELut,
                                           sctx->dielectricEAvgLut);
        if (!out.bs.valid) return out;
        bool entering = (wo.z > 0.0f);
        float etaI = entering ? eta1 : eta2;
        float etaT = entering ? eta2 : eta1;
        bool matched = (fabsf(etaI - etaT) <= 1e-4f);
        if (matched && topMat->iridescence <= 1e-4f) {
            out.weight = Ones();
            return out;
        }
        if (topMat->iridescence <= 1e-4f) {
            float w = out.bs.f.x * (fabsf(out.bs.wiLocal.z) / fmaxf(1e-7f, out.bs.pdf));
            out.weight = sw->secondaryTerminated ? MakeF4(w, 0.0f, 0.0f, 0.0f) : MakeF4(w, w, w, w);
            return out;
        }
        if (out.bs.isDelta) {
            float cosO = fabsf(wo.z);
            float4 F4 = EvalLayeredTopFresnelCtx4(cosO, etaI, etaT, *topMat, *sw);
            Vec3f fvRgb =
                EvalGlassThinFilmFresnel(cosO, etaI, etaT, matched, topMat->iridescence,
                                         topMat->iridescenceIor, topMat->iridescenceThicknessNm);
            float pRefl = GlassThinFilmSampleProb(fvRgb);
            if (!out.bs.isTransmission) {
                out.weight = ScaleF4(F4, 1.0f / fmaxf(1e-6f, pRefl));
            } else {
                float etaRatio = matched ? 1.0f : ((etaI * etaI) / fmaxf(1e-6f, etaT * etaT));
                out.weight = ScaleF4(OneMinus(F4), etaRatio / fmaxf(1e-6f, 1.0f - pRefl));
            }
            return out;
        }
        float dummyPdf = 0.0f;
        float4 f4 = EvalTop(wo, out.bs.wiLocal, &dummyPdf);
        out.weight = ScaleF4(f4, fabsf(out.bs.wiLocal.z) / fmaxf(1e-7f, out.bs.pdf));
        return out;
    }
    PBRT_HD SurfaceClosure BuildLeafBottomClosure(float woZ, float etaIn,
                                                  ClosureSpectralContext* outBotSctx) const {
        *outBotSctx = *sctx;
        outBotSctx->topMedMatId = kAirMatSentinel;
        outBotSctx->etaTMedMatId = kAirMatSentinel;
        outBotSctx->mode = TransportMode::kRadiance;

        GpuMaterial gMat = *botMat;
        ClosureBuildParams bp{};
        bp.mediumEta1 = etaIn;
        bp.matId = botId;
        bp.materials = sctx->materials;
        bp.materialExt = sctx->materialExt;
        bp.materialCount = sctx->materialCount;

        auto bType = static_cast<MaterialType>(botMat->type);
        if (bType == MaterialType::kGlass) {
            LayeredBottomGlassEtas be = ResolveLayeredBottomGlassEtas(*botMat, woZ, etaIn);
            if (be.matched) gMat.flags |= kMatFlagThinWalled;
            bp.etaIOverride = be.etaI;
            bp.etaTOverride = be.etaT;
        } else if (bType == MaterialType::kPrincipled && botExt != nullptr &&
                   (botExt->transmissionWeight > 1e-5f || botExt->subsurfaceWeight > 1e-5f ||
                    botExt->diffuseTransmissionWeight > 1e-5f)) {
            LayeredBottomGlassEtas be = ResolveLayeredBottomGlassEtas(*botMat, woZ, etaIn);
            bp.etaIOverride = be.etaI;
            bp.etaTOverride = be.etaT;
        }
        SurfaceClosure bc{};
        BuildClosureIntoSink<false>(ClosureLocalSink{&bc}, gMat, botExt, bp);
        return bc;
    }
    PBRT_HD_NOINLINE float4 EvalBot(const Vec3f& wo, const Vec3f& wi, uint32_t, float etaIn,
                                    float* pdfOut) const {
        *pdfOut = 0.0f;
        auto bType = static_cast<MaterialType>(botMat->type);
        if (bType == MaterialType::kMirror || bType == MaterialType::kInterface) {
            return ZeroF4();
        }
        if (bType == MaterialType::kGlass) {
            LayeredBottomGlassEtas be = ResolveLayeredBottomGlassEtas(*botMat, wo.z, etaIn);
            if (be.matched && botMat->iridescence <= 1e-4f) return ZeroF4();
        }
        ClosureSpectralContext botSctx{};
        SurfaceClosure bc = BuildLeafBottomClosure(wo.z, etaIn, &botSctx);
        ClosureSpectralEvalResult ev =
            EvalClosureStandardSpectral4Fwd(bc, wo, wi, *sw, botSctx, kLobeMaskAll);
        *pdfOut = ev.pdfFwd;
        return ev.f4;
    }
    PBRT_HD_NOINLINE LayeredSampleResult<float4>
    SampleBot(const Vec3f& wo, const Vec2f& u, float uChoice, uint32_t, float etaIn) const {
        LayeredSampleResult<float4> out{};
        out.weight = ZeroF4();
        out.bs = SampleLeafBottomBSDF(*botMat, wo, u, uChoice, etaIn, botExt, sctx->dielectricELut,
                                      sctx->dielectricEAvgLut, sctx->sheenLtcLut);
        if (!out.bs.valid) return out;

        auto bType = static_cast<MaterialType>(botMat->type);
        if (!out.bs.isDelta) {
            float dummyPdf = 0.0f;
            float4 f4 = EvalBot(wo, out.bs.wiLocal, 0u, etaIn, &dummyPdf);
            out.weight = ScaleF4(f4, fabsf(out.bs.wiLocal.z) / fmaxf(1e-7f, out.bs.pdf));
            return out;
        }
        if (bType == MaterialType::kMirror) {
            out.weight = EvalRgbOrSpd4Ctx(*sctx, botMat->specular, -1, *sw);
            return out;
        }
        if (bType == MaterialType::kInterface) {
            out.weight = Ones();
            return out;
        }
        if (bType == MaterialType::kMetal) {
            GpuMaterialSpectral bMs = LookupSpectralEntry(*sctx, botId);
            float4 eta4 = EvalRgbOrSpd4Ctx(*sctx, botMat->specular, bMs.etaSpdId, *sw);
            float4 k4 = EvalRgbOrSpd4Ctx(*sctx, botMat->k, bMs.kSpdId, *sw);
            float cosO = fmaxf(1e-6f, fabsf(wo.z));
            Vec3f f012 = FresnelConductor(cosO, Vec3f(etaIn), Vec3f(eta4.x, eta4.y, eta4.z),
                                          Vec3f(k4.x, k4.y, k4.z));
            float f3 =
                sw->secondaryTerminated ? 0.0f : FresnelConductorScalar(cosO, etaIn, eta4.w, k4.w);
            if (botMat->iridescence > 1e-4f) {
                float irid = Clamp(botMat->iridescence, 0.0f, 1.0f);
                float4 fIrid4 = EvalThinFilmMetalCtx4(*sctx, cosO, botMat->iridescenceIor,
                                                      botMat->iridescenceThicknessNm, eta4, k4, *sw,
                                                      etaIn, etaIn);
                f012 = Lerp(irid, f012, Vec3f(fIrid4.x, fIrid4.y, fIrid4.z));
                if (!sw->secondaryTerminated) f3 = Lerp(irid, f3, fIrid4.w);
            }
            out.weight = MakeF4(f012.x, f012.y, f012.z, f3);
            return out;
        }
        if (bType == MaterialType::kGlass) {
            LayeredBottomGlassEtas be = ResolveLayeredBottomGlassEtas(*botMat, wo.z, etaIn);
            GpuMaterialSpectral bMs = LookupSpectralEntry(*sctx, botId);
            if (be.matched && botMat->iridescence <= 1e-4f) {
                out.weight = EvalRgbOrSpd4Ctx(*sctx, botMat->albedo, bMs.albedoSpdId, *sw);
                return out;
            }
            bool thinW = be.matched || ((botMat->flags & kMatFlagThinWalled) != 0u);
            if (botMat->iridescence > 1e-4f) {
                float cosO = fabsf(wo.z);
                float irid = Clamp(botMat->iridescence, 0.0f, 1.0f);
                Vec3f fvRgb = EvalGlassThinFilmFresnel(cosO, be.etaI, be.etaT, thinW,
                                                       botMat->iridescence, botMat->iridescenceIor,
                                                       botMat->iridescenceThicknessNm);
                float pRefl = GlassThinFilmSampleProb(fvRgb);
                float invProb = 1.0f / fmaxf(1e-6f, out.bs.isTransmission ? (1.0f - pRefl) : pRefl);
                float4 col4 = out.bs.isTransmission
                                  ? EvalRgbOrSpd4Ctx(*sctx, botMat->albedo, bMs.albedoSpdId, *sw)
                                  : EvalRgbOrSpd4Ctx(*sctx, botMat->specular, -1, *sw);
                float etaRatio =
                    thinW ? 1.0f : ((be.etaI * be.etaI) / fmaxf(1e-6f, be.etaT * be.etaT));
                auto lane = [&](float lam, float cVal) -> float {
                    float Fk = EvalThinFilmGlassLane(cosO, be.etaI, be.etaT, thinW, irid,
                                                     botMat->iridescenceIor,
                                                     botMat->iridescenceThicknessNm, lam);
                    return out.bs.isTransmission ? (cVal * etaRatio * (1.0f - Fk) * invProb)
                                                 : (cVal * Fk * invProb);
                };
                float w0 = lane(sw->lambda[0], col4.x);
                out.weight = sw->secondaryTerminated
                                 ? MakeF4(w0, 0.0f, 0.0f, 0.0f)
                                 : MakeF4(w0, lane(sw->lambda[1], col4.y),
                                          lane(sw->lambda[2], col4.z), lane(sw->lambda[3], col4.w));
                return out;
            }
            if (out.bs.isTransmission) {
                float etaRatio =
                    thinW ? 1.0f : ((be.etaI * be.etaI) / fmaxf(1e-6f, be.etaT * be.etaT));
                float4 alb4 = EvalRgbOrSpd4Ctx(*sctx, botMat->albedo, bMs.albedoSpdId, *sw);
                out.weight = ScaleF4(alb4, etaRatio);
                return out;
            }
            out.weight = EvalRgbOrSpd4Ctx(*sctx, botMat->specular, -1, *sw);
            return out;
        }
        float fac = fabsf(out.bs.wiLocal.z) / fmaxf(1e-7f, out.bs.pdf);
        out.weight = ScaleF4(EvalRgbOrSpd4Ctx(*sctx, out.bs.f, -1, *sw), fac);
        return out;
    }
    PBRT_HD ClosureSpecLayeredSample SampleBotCollapsed(const Vec3f& wo, const Vec2f& u,
                                                        float uChoice, uint32_t seed,
                                                        float etaIn) const {
        LayeredSampleResult<float4> sb = SampleBot(wo, u, uChoice, seed, etaIn);
        return ClosureSpecLayeredSample{sb.bs, sb.weight};
    }
    PBRT_HD ClosureSpecLayeredSample EmptySample() const {
        return ClosureSpecLayeredSample{BSDFSample{}, ZeroF4()};
    }
    PBRT_HD ClosureSpecLayeredSample FinalizeSampleExit(const Vec3f& wo, const Vec3f& wiExit,
                                                        float4 betaExit, bool allDelta) const {
        ClosureSpecLayeredSample out = EmptySample();
        if (fabsf(wiExit.z) <= 1e-6f || !IsFiniteF4(betaExit) || MaxCompF4(betaExit) <= 0.0f) {
            return out;
        }
        out.bs.wiLocal = wiExit;
        out.bs.isTransmission = !SameHemisphere(wo, wiExit);
        out.bs.isDelta = allDelta;
        out.w4 = sw->secondaryTerminated ? TermSec4(betaExit) : betaExit;
        if (allDelta) {
            out.bs.pdf = 1.0f;
            out.bs.f = Vec3f(out.w4.x / fmaxf(1e-6f, fabsf(wiExit.z)));
            out.bs.valid = IsFiniteF4(out.w4);
        } else {
            out.bs.pdf = PdfLayered(wo, wiExit);
            if (out.bs.pdf > 1e-6f) {
                out.bs.f = Vec3f(out.w4.x * (out.bs.pdf / fmaxf(1e-6f, fabsf(wiExit.z))));
                out.bs.valid = IsFiniteF4(out.w4);
            }
        }
        return out;
    }
};

PBRT_HD const GpuMaterial*
ResolveSpectralLayeredBottomCtx(const SurfaceClosure& c, const ClosureLobe& lobe,
                                const ClosureSpectralContext& sctx, uint32_t* outBotId,
                                GpuMaterial* fallbackStorage, const GpuMaterialExt** outBotExt) {
    *outBotExt = nullptr;
    uint32_t botId = (c.specialSubMatId != kAirMatSentinel) ? c.specialSubMatId : c.sourceMatId;
    *outBotId = botId;
    const GpuMaterial* botPtr = sctx.layeredBotMat;
    if (botPtr != nullptr) {
        *outBotExt = sctx.layeredBotExt;
        if (*outBotExt == nullptr && c.specialSubMatId != kAirMatSentinel) {
            *outBotExt = LookupMaterialExtSafe(sctx.materials, sctx.materialExt, sctx.materialCount,
                                               c.specialSubMatId);
        }
    } else {
        botPtr = LookupMaterialSafe(sctx.materials, sctx.materialCount, c.specialSubMatId);
        if (botPtr != nullptr) {
            *outBotExt = LookupMaterialExtSafe(sctx.materials, sctx.materialExt, sctx.materialCount,
                                               c.specialSubMatId);
        } else {
            *fallbackStorage = MakeMatteMaterial(lobe.colorA);
            botPtr = fallbackStorage;
        }
    }
    if (static_cast<MaterialType>(botPtr->type) == MaterialType::kLayered) {
        if (botPtr->layerBottomMatId != kAirMatSentinel &&
            LookupMaterialSafe(sctx.materials, sctx.materialCount, botPtr->layerBottomMatId) !=
                nullptr) {
            *outBotId = botPtr->layerBottomMatId;
        }
        botPtr = ResolveLayeredInnerBottomPtr(*botPtr, sctx.materials, fallbackStorage);
        *outBotExt =
            LookupMaterialExtSafe(sctx.materials, sctx.materialExt, sctx.materialCount, *outBotId);
    }
    return botPtr;
}

template <bool kAllowSpecial, typename Sink>
PBRT_HD void BuildClosureIntoSink(const Sink& sink, const GpuMaterial& matIn,
                                  const GpuMaterialExt* extIn, const ClosureBuildParams& params) {
    std::conditional_t<kAllowSpecial, GpuMaterial, uint8_t> curMatStorage{};
    const GpuMaterial* curMatPtr = &matIn;
    const GpuMaterialExt* curExt = extIn;
    uint32_t curMatId = params.matId;
    const GpuMaterial* layBotOverride = params.layeredBotMat;
    const GpuMaterialExt* layBotExtOverride = params.layeredBotExt;

    if constexpr (kAllowSpecial) {
        constexpr int kMaxLayeredCollapsePasses = 2;
        constexpr int kMaxMixResolveDepth = 4;

        for (int resolvePass = 0; resolvePass < kMaxLayeredCollapsePasses; ++resolvePass) {
            if (static_cast<MaterialType>(curMatPtr->type) == MaterialType::kMix) {
                float uStep = Clamp(params.uMix, 0.0f, 0.999999f);
                for (int mixDepth = 0;
                     mixDepth < kMaxMixResolveDepth &&
                     static_cast<MaterialType>(curMatPtr->type) == MaterialType::kMix;
                     ++mixDepth) {
                    const GpuMaterialExt* mixExt = curExt;
                    if (mixExt == nullptr) {
                        mixExt = LookupMaterialExtSafe(params.materials, params.materialExt,
                                                       params.materialCount, curMatId, false);
                    }
                    if (mixExt == nullptr || params.materials == nullptr) {
                        break;
                    }
                    float wMix = Clamp(mixExt->mixAmount, 0.0f, 1.0f);
                    bool pick1 = (uStep < wMix);
                    uint32_t nextId = pick1 ? mixExt->mixMatId1 : mixExt->mixMatId0;
                    const GpuMaterial* nextMat =
                        LookupMaterialSafe(params.materials, params.materialCount, nextId);
                    if (nextMat == nullptr) {
                        break;
                    }
                    uStep =
                        pick1 ? Clamp(uStep / fmaxf(1e-6f, wMix), 0.0f, 0.999999f)
                              : Clamp((uStep - wMix) / fmaxf(1e-6f, 1.0f - wMix), 0.0f, 0.999999f);
                    curMatId = nextId;
                    curMatStorage = *nextMat;
                    curMatPtr = &curMatStorage;
                    curExt = LookupMaterialExtSafe(
                        params.materials, params.materialExt, params.materialCount, curMatId,
                        static_cast<MaterialType>(curMatPtr->type) != MaterialType::kMix);
                }
            }

            if (static_cast<MaterialType>(curMatPtr->type) == MaterialType::kLayered &&
                LayeredShouldCollapse(*curMatPtr, fmaxf(1.0f, params.mediumEta1))) {
                const GpuMaterial* botPtr = layBotOverride;
                const GpuMaterialExt* botExt = layBotExtOverride;
                uint32_t botId = curMatPtr->layerBottomMatId;
                if (botPtr == nullptr && botId != kAirMatSentinel) {
                    botPtr = LookupMaterialSafe(params.materials, params.materialCount, botId);
                    if (botPtr != nullptr) {
                        botExt = LookupMaterialExtSafe(params.materials, params.materialExt,
                                                       params.materialCount, botId);
                    }
                } else if (botPtr != nullptr && botExt == nullptr && botId != kAirMatSentinel) {
                    botExt = LookupMaterialExtSafe(params.materials, params.materialExt,
                                                   params.materialCount, botId);
                }
                if (botPtr != nullptr) {
                    curMatId = (botId != kAirMatSentinel) ? botId : curMatId;
                    curMatStorage = *botPtr;
                    curMatPtr = &curMatStorage;
                    curExt = botExt;
                    layBotOverride = nullptr;
                    layBotExtOverride = nullptr;
                    continue;
                }
            }
            break;
        }
    }

    const GpuMaterial& curMat = *curMatPtr;
    auto type = static_cast<MaterialType>(curMat.type);

    uint32_t cFlags = kClosureFlagNone;
    uint8_t lobeCount = 0u;
    if ((curMat.flags & kMatFlagThinWalled) != 0u) cFlags |= kClosureFlagThinWalled;
    if ((curMat.flags & kMatFlagUnlit) != 0u) cFlags |= kClosureFlagUnlit;
    if ((curMat.flags & kMatFlagHoldout) != 0u) cFlags |= kClosureFlagHoldout;
    if ((curMat.flags & kMatFlagShadowCatcher) != 0u) cFlags |= kClosureFlagShadowCatcher;
    if ((curMat.flags & kMatFlagSingleSided) != 0u) cFlags |= kClosureFlagSingleSided;
    if ((curMat.flags & kMatFlagDoubleSided) != 0u) cFlags |= kClosureFlagDoubleSided;
    if (curMat.dispersionAbbe > 0.0f) cFlags |= kClosureFlagDispersive;
    if (curMat.iridescence > 1e-4f) cFlags |= kClosureFlagIridescent;

    uint32_t specialSubMatId = kAirMatSentinel;
    float opaqueScale = 1.0f;
    Vec3f coatColor(1.0f);
    float coatWeight = 0.0f;
    Vec3f sheenColor(0.0f);
    float sheenRoughness = curMat.sheenRoughness;
    float coatIor = 1.5f;
    float coatDarkening = 0.0f;
    float hairDualScatter = 0.0f;
    uint32_t sssMode = 0u;
    Vec3f aovAlb = ClampVec(curMat.albedo, 0.0f, 1.0f);
    float aovRough = Clamp(0.5f * (curMat.roughness + curMat.roughnessV), 0.0f, 1.0f);
    float aovMetal = 0.0f;
    ClosureTier tier = ClosureTier::kStandard;

    bool hasIrid = (curMat.iridescence > 1e-4f);
    bool isThinWalled = (curMat.flags & kMatFlagThinWalled) != 0u;
    bool isSmooth = (curMat.roughness < 0.005f && curMat.roughnessV < 0.005f);

    switch (type) {
    case MaterialType::kMatte:
    case MaterialType::kMix: {
        ClosureLobe l{};
        l.kind = static_cast<uint8_t>(ClosureLobeKind::kDiffuseEon);
        l.colorA = curMat.albedo;
        l.weight = 1.0f;
        l.sampleWeight = 1.0f;
        l.roughnessU = curMat.roughness;
        l.roughnessV = curMat.roughnessV;
        l.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kAlbedo);
        l.flags = kLobeFlagReflection | kLobeFlagDiffuse;
        PushLobeInto(sink, &lobeCount, &cFlags, l);
        aovRough = Clamp(curMat.roughness, 0.0f, 1.0f);
        break;
    }

    case MaterialType::kTranslucent: {
        float pRefl = TranslucentReflectProb(curMat);
        float specProb = TranslucentSpecProb(curMat);
        if (specProb > 0.0f) {
            ClosureLobe ls{};
            ls.kind = static_cast<uint8_t>(ClosureLobeKind::kMicrofacetReflect);
            ls.fresnelKind = static_cast<uint8_t>(LobeFresnelKind::kDielectric);
            ls.colorA = curMat.specular;
            ls.weight = 1.0f;
            ls.sampleWeight = specProb;
            ls.roughnessU = curMat.roughness;
            ls.roughnessV = curMat.roughnessV;
            ls.eta = curMat.eta;
            ls.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kNone);
            ls.flags = kLobeFlagReflection | kLobeFlagGlossy;
            PushLobeInto(sink, &lobeCount, &cFlags, ls);
        }
        {
            ClosureLobe lr{};
            lr.kind = static_cast<uint8_t>(ClosureLobeKind::kDiffuseEon);
            lr.attenKind = static_cast<uint8_t>(
                (specProb > 0.0f) ? LobeAttenKind::kDielectricPlastic : LobeAttenKind::kNone);
            lr.colorA = curMat.albedo;
            lr.colorB = curMat.specular;
            lr.weight = 1.0f;
            lr.sampleWeight = (1.0f - specProb) * pRefl;
            lr.roughnessU = curMat.roughness;
            lr.roughnessV = curMat.roughnessV;
            lr.eta = curMat.eta;
            lr.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kAlbedo);
            lr.flags = kLobeFlagReflection | kLobeFlagDiffuse;
            PushLobeInto(sink, &lobeCount, &cFlags, lr);
        }
        {
            ClosureLobe lt{};
            lt.kind = static_cast<uint8_t>(ClosureLobeKind::kDiffuseTransmission);
            lt.attenKind = static_cast<uint8_t>(
                (specProb > 0.0f) ? LobeAttenKind::kDielectricPlastic : LobeAttenKind::kNone);
            lt.colorA = curMat.k;
            lt.colorB = curMat.specular;
            lt.weight = 1.0f;
            lt.sampleWeight = (1.0f - specProb) * (1.0f - pRefl);
            lt.roughnessU = curMat.roughness;
            lt.roughnessV = curMat.roughnessV;
            lt.eta = curMat.eta;
            lt.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kNone);
            lt.flags = kLobeFlagTransmission | kLobeFlagDiffuse;
            PushLobeInto(sink, &lobeCount, &cFlags, lt);
        }
        break;
    }

    case MaterialType::kMirror: {
        ClosureLobe l{};
        l.kind = static_cast<uint8_t>(isSmooth ? ClosureLobeKind::kDeltaReflect
                                               : ClosureLobeKind::kMicrofacetReflect);
        l.fresnelKind = static_cast<uint8_t>(LobeFresnelKind::kPerfect);
        l.colorA = curMat.specular;
        l.weight = 1.0f;
        l.sampleWeight = 1.0f;
        l.roughnessU = curMat.roughness;
        l.roughnessV = curMat.roughnessV;
        l.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kNone);
        l.flags = static_cast<uint16_t>(kLobeFlagReflection |
                                        (isSmooth ? kLobeFlagDelta : kLobeFlagGlossy));
        PushLobeInto(sink, &lobeCount, &cFlags, l);
        if (MaxComponent(aovAlb) <= 0.0f) {
            aovAlb = ClampVec(curMat.specular, 0.0f, 1.0f);
        }
        aovMetal = 1.0f;
        break;
    }

    case MaterialType::kMetal: {
        ClosureLobe l{};
        l.kind = static_cast<uint8_t>(isSmooth ? ClosureLobeKind::kDeltaReflect
                                               : ClosureLobeKind::kMicrofacetReflect);
        l.fresnelKind = static_cast<uint8_t>(LobeFresnelKind::kConductor);
        l.colorA = curMat.specular;
        l.colorB = curMat.k;
        l.weight = 1.0f;
        l.sampleWeight = 1.0f;
        l.roughnessU = curMat.roughness;
        l.roughnessV = curMat.roughnessV;
        l.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kConductorEtaK);
        l.flags = static_cast<uint16_t>(kLobeFlagReflection |
                                        (isSmooth ? kLobeFlagDelta : kLobeFlagGlossy) |
                                        (hasIrid ? kLobeFlagIridescent : kLobeFlagNone));
        PushLobeInto(sink, &lobeCount, &cFlags, l);
        aovMetal = 1.0f;
        break;
    }

    case MaterialType::kGlass: {
        ClosureLobe l{};
        l.kind = static_cast<uint8_t>(isSmooth ? ClosureLobeKind::kDeltaGlass
                                               : ClosureLobeKind::kMicrofacetGlass);
        l.fresnelKind = static_cast<uint8_t>(LobeFresnelKind::kDielectric);
        l.colorA = curMat.specular;
        l.colorB = curMat.albedo;
        l.weight = 1.0f;
        l.sampleWeight = 1.0f;
        l.roughnessU = curMat.roughness;
        l.roughnessV = curMat.roughnessV;
        l.eta = curMat.eta;
        l.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kGlassKt);
        l.flags = static_cast<uint16_t>(
            kLobeFlagReflection | kLobeFlagTransmission |
            (isSmooth ? kLobeFlagDelta : kLobeFlagGlossy) |
            (isThinWalled ? kLobeFlagThinWalled : kLobeFlagNone) |
            (hasIrid ? kLobeFlagIridescent : kLobeFlagNone) |
            ((curMat.dispersionAbbe > 0.0f) ? kLobeFlagDispersive : kLobeFlagNone));
        PushLobeInto(sink, &lobeCount, &cFlags, l);
        opaqueScale = 0.0f;
        break;
    }

    case MaterialType::kPlastic: {
        float specProb = GlossySpecProb(curMat);
        {
            ClosureLobe ls{};
            ls.kind = static_cast<uint8_t>(ClosureLobeKind::kMicrofacetReflect);
            ls.fresnelKind = static_cast<uint8_t>(LobeFresnelKind::kDielectric);
            ls.colorA = curMat.specular;
            ls.weight = 1.0f;
            ls.sampleWeight = specProb;
            ls.roughnessU = curMat.roughness;
            ls.roughnessV = curMat.roughnessV;
            ls.eta = curMat.eta;
            ls.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kNone);
            ls.flags = static_cast<uint16_t>(kLobeFlagReflection | kLobeFlagGlossy |
                                             (hasIrid ? kLobeFlagIridescent : kLobeFlagNone));
            PushLobeInto(sink, &lobeCount, &cFlags, ls);
        }
        {
            ClosureLobe ld{};
            ld.kind = static_cast<uint8_t>(ClosureLobeKind::kDiffuseEon);
            ld.attenKind = static_cast<uint8_t>(LobeAttenKind::kDielectricPlastic);
            ld.colorA = curMat.albedo;
            ld.colorB = curMat.specular;
            ld.weight = 1.0f;
            ld.sampleWeight = 1.0f - specProb;
            ld.roughnessU = curMat.roughness;
            ld.roughnessV = curMat.roughnessV;
            ld.eta = curMat.eta;
            ld.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kAlbedo);
            ld.flags = static_cast<uint16_t>(kLobeFlagReflection | kLobeFlagDiffuse |
                                             (hasIrid ? kLobeFlagIridescent : kLobeFlagNone));
            PushLobeInto(sink, &lobeCount, &cFlags, ld);
        }
        break;
    }

    case MaterialType::kSubstrate: {
        float specProb = GlossySpecProb(curMat);
        {
            ClosureLobe ls{};
            ls.kind = static_cast<uint8_t>(ClosureLobeKind::kMicrofacetReflect);
            ls.fresnelKind = static_cast<uint8_t>(LobeFresnelKind::kSubstrateSchlick);
            ls.colorA = curMat.specular;
            ls.weight = 1.0f;
            ls.sampleWeight = specProb;
            ls.roughnessU = curMat.roughness;
            ls.roughnessV = curMat.roughnessV;
            ls.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kNone);
            ls.flags = kLobeFlagReflection | kLobeFlagGlossy;
            PushLobeInto(sink, &lobeCount, &cFlags, ls);
        }
        {
            ClosureLobe ld{};
            ld.kind = static_cast<uint8_t>(ClosureLobeKind::kSubstrateDiffuse);
            ld.colorA = curMat.albedo;
            ld.colorB = curMat.specular;
            ld.weight = 1.0f;
            ld.sampleWeight = 1.0f - specProb;
            ld.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kAlbedo);
            ld.flags = kLobeFlagReflection | kLobeFlagDiffuse;
            PushLobeInto(sink, &lobeCount, &cFlags, ld);
        }
        break;
    }

    case MaterialType::kPrincipled: {
        PrincipledUberWeights uw{};
        bool isUber = (curExt != nullptr) &&
                      (curExt->transmissionWeight > 1e-5f || curExt->subsurfaceWeight > 1e-5f ||
                       curExt->diffuseTransmissionWeight > 1e-5f);
        if (isUber) {
            uw = ComputePrincipledUberWeights(curMat, *curExt);
        } else {
            uw.sssW = 0.0f;
            uw.dtW = 0.0f;
            uw.glassWeight = 0.0f;
            uw.remWeight = 1.0f;
            uw.sssTransProb = 0.0f;
            uw.dtTransWeight = 0.0f;
            uw.diffTransProb = 0.0f;
            uw.opaqueProb = 1.0f;
            uw.mEff = Clamp(curMat.metallic, 0.0f, 1.0f);
        }

        opaqueScale = uw.remWeight;
        aovMetal = Clamp(curMat.metallic, 0.0f, 1.0f);

        float cc = Clamp(curMat.clearcoat, 0.0f, 1.0f);
        float ccProb = (cc > 1e-4f) ? Clamp(cc * 0.25f, 0.0f, 0.4f) : 0.0f;
        float shProb = (Luminance(curMat.sheenColor) > 1e-4f)
                           ? Clamp(0.25f * MaxComponent(curMat.sheenColor), 0.05f, 0.35f)
                           : 0.0f;

        if (uw.remWeight > 1e-5f) {
            bool hasCoat = (ccProb > 0.0f);
            bool hasSheen = (shProb > 0.0f);
            float coatIorVal = 1.5f;
            if (hasCoat) {
                coatIorVal = (curExt != nullptr) ? fmaxf(1.01f, curExt->coatIor) : 1.5f;
                coatWeight = cc;
                coatIor = coatIorVal;
                coatColor =
                    (curExt != nullptr) ? ClampVec(curExt->coatColor, 0.0f, 1.0f) : Vec3f(1.0f);
                coatDarkening =
                    (curExt != nullptr) ? Clamp(curExt->coatDarkening, 0.0f, 1.0f) : 0.0f;
            }
            if (hasSheen) {
                sheenColor = curMat.sheenColor;
                sheenRoughness = curMat.sheenRoughness;
            }

            float specProb = Clamp(0.5f + 0.4f * uw.mEff, 0.15f, 0.95f);
            float specFac = Clamp(curMat.specularFactor, 0.0f, 1.0f);
            float tintFac =
                (curExt != nullptr) ? Clamp(curExt->specularTintFactor, 0.0f, 1.0f) : 1.0f;
            float diffSplitScale = (1.0f - uw.dtW) * (1.0f - 0.5f * uw.sssW);

            float wBaseProb = uw.opaqueProb * (1.0f - ccProb) * (1.0f - shProb);
            float wSampleDiff = wBaseProb * (1.0f - specProb);
            float wSampleSpec = wBaseProb * specProb;
            uint16_t underFlags =
                static_cast<uint16_t>((hasSheen ? kLobeFlagUnderSheen : kLobeFlagNone) |
                                      (hasCoat ? kLobeFlagUnderCoat : kLobeFlagNone) |
                                      (hasIrid ? kLobeFlagIridescent : kLobeFlagNone));

            if (wSampleDiff > 0.0f || (uw.remWeight * (1.0f - uw.mEff) * diffSplitScale) > 0.0f) {
                ClosureLobe ld{};
                ld.kind = static_cast<uint8_t>(ClosureLobeKind::kDiffuseEon);
                ld.attenKind = static_cast<uint8_t>(LobeAttenKind::kPrincipledDiel);
                ld.colorA = curMat.albedo;
                ld.colorB = curMat.specular;
                ld.weight = uw.remWeight * (1.0f - uw.mEff) * Clamp(diffSplitScale, 0.0f, 1.0f);
                ld.sampleWeight = wSampleDiff;
                ld.roughnessU = curMat.roughness;
                ld.roughnessV = curMat.roughnessV;
                ld.eta = curMat.eta;
                ld.param0 = uw.mEff;
                ld.param1 = specFac;
                ld.param2 = tintFac;
                ld.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kAlbedo);
                ld.flags =
                    static_cast<uint16_t>(kLobeFlagReflection | kLobeFlagDiffuse | underFlags);
                PushLobeInto(sink, &lobeCount, &cFlags, ld);
            }

            {
                ClosureLobe ls{};
                ls.kind = static_cast<uint8_t>(ClosureLobeKind::kMicrofacetReflect);
                ls.fresnelKind = static_cast<uint8_t>(LobeFresnelKind::kPrincipledF82);
                ls.colorA = curMat.albedo;
                ls.colorB = curMat.specular;
                ls.weight = uw.remWeight;
                ls.sampleWeight = wSampleSpec;
                ls.roughnessU = curMat.roughness;
                ls.roughnessV = curMat.roughnessV;
                ls.eta = curMat.eta;
                ls.param0 = uw.mEff;
                ls.param1 = specFac;
                ls.param2 = tintFac;
                ls.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kAlbedo);
                ls.flags =
                    static_cast<uint16_t>(kLobeFlagReflection | kLobeFlagGlossy | underFlags);
                PushLobeInto(sink, &lobeCount, &cFlags, ls);
            }

            if (hasSheen) {
                ClosureLobe lsh{};
                lsh.kind = static_cast<uint8_t>(ClosureLobeKind::kSheenLtc);
                lsh.colorA = curMat.sheenColor;
                lsh.weight = uw.remWeight;
                lsh.sampleWeight = uw.opaqueProb * (1.0f - ccProb) * shProb;
                lsh.roughnessU = curMat.sheenRoughness;
                lsh.roughnessV = curMat.sheenRoughness;
                lsh.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kNone);
                lsh.flags =
                    static_cast<uint16_t>(kLobeFlagReflection | kLobeFlagGlossy | kLobeFlagSheen |
                                          (hasCoat ? kLobeFlagUnderCoat : kLobeFlagNone));
                PushLobeInto(sink, &lobeCount, &cFlags, lsh);
            }

            if (hasCoat) {
                float axC = 0.0f;
                float ayC = 0.0f;
                ComputeClearcoatAlpha(curMat.clearcoatRoughness, curExt, &axC, &ayC);
                ClosureLobe lcc{};
                lcc.kind = static_cast<uint8_t>(ClosureLobeKind::kClearcoat);
                lcc.fresnelKind = static_cast<uint8_t>(LobeFresnelKind::kDielectric);
                lcc.colorA = Vec3f(1.0f);
                lcc.weight = uw.remWeight * cc;
                lcc.sampleWeight = uw.opaqueProb * ccProb;
                lcc.roughnessU = sqrtf(fmaxf(1e-6f, axC));
                lcc.roughnessV = sqrtf(fmaxf(1e-6f, ayC));
                lcc.eta = coatIorVal;
                lcc.param0 = cc;
                lcc.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kNone);
                lcc.flags = kLobeFlagReflection | kLobeFlagGlossy | kLobeFlagCoat;
                PushLobeInto(sink, &lobeCount, &cFlags, lcc);
            }
        }

        if (uw.glassWeight > 1e-5f) {
            ClosureLobe lg{};
            lg.kind = static_cast<uint8_t>(isSmooth ? ClosureLobeKind::kDeltaGlass
                                                    : ClosureLobeKind::kMicrofacetGlass);
            lg.fresnelKind = static_cast<uint8_t>(LobeFresnelKind::kDielectric);
            lg.colorA = curMat.specular;
            lg.colorB = curMat.albedo;
            lg.weight = uw.glassWeight;
            lg.sampleWeight = uw.glassWeight;
            lg.roughnessU = curMat.roughness;
            lg.roughnessV = curMat.roughnessV;
            lg.eta = curMat.eta;
            lg.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kGlassKt);
            lg.flags = static_cast<uint16_t>(
                kLobeFlagReflection | kLobeFlagTransmission |
                (isSmooth ? kLobeFlagDelta : kLobeFlagGlossy) |
                (isThinWalled ? kLobeFlagThinWalled : kLobeFlagNone) |
                (hasIrid ? kLobeFlagIridescent : kLobeFlagNone) |
                ((curMat.dispersionAbbe > 0.0f) ? kLobeFlagDispersive : kLobeFlagNone));
            PushLobeInto(sink, &lobeCount, &cFlags, lg);
        }

        float transWeightSum = ((uw.sssTransProb > 1e-5f) ? uw.sssTransProb : 0.0f) +
                               ((uw.dtTransWeight > 1e-5f) ? uw.dtTransWeight : 0.0f);
        float specFac = Clamp(curMat.specularFactor, 0.0f, 1.0f);
        if (uw.sssTransProb > 1e-5f) {
            ClosureLobe lt{};
            lt.kind = static_cast<uint8_t>(ClosureLobeKind::kDiffuseTransmission);
            lt.attenKind = static_cast<uint8_t>(LobeAttenKind::kPrincipledDiel);
            lt.colorA = curMat.albedo;
            lt.colorB = curMat.specular;
            lt.weight = uw.sssTransProb;
            lt.sampleWeight = (transWeightSum > 1e-8f)
                                  ? (uw.diffTransProb * (uw.sssTransProb / transWeightSum))
                                  : uw.diffTransProb;
            lt.roughnessU = curMat.roughness;
            lt.roughnessV = curMat.roughnessV;
            lt.eta = curMat.eta;
            lt.param1 = specFac;
            lt.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kAlbedo);
            lt.flags = kLobeFlagTransmission | kLobeFlagDiffuse;
            PushLobeInto(sink, &lobeCount, &cFlags, lt);
        }
        if (uw.dtTransWeight > 1e-5f && curExt != nullptr) {
            ClosureLobe lt{};
            lt.kind = static_cast<uint8_t>(ClosureLobeKind::kDiffuseTransmission);
            lt.attenKind = static_cast<uint8_t>(LobeAttenKind::kPrincipledDiel);
            lt.colorA = curExt->diffuseTransmissionColor;
            lt.colorB = curMat.specular;
            lt.weight = uw.dtTransWeight;
            lt.sampleWeight = (transWeightSum > 1e-8f)
                                  ? (uw.diffTransProb * (uw.dtTransWeight / transWeightSum))
                                  : uw.diffTransProb;
            lt.roughnessU = curMat.roughness;
            lt.roughnessV = curMat.roughnessV;
            lt.eta = curMat.eta;
            lt.param1 = specFac;
            lt.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kNone);
            lt.flags = kLobeFlagTransmission | kLobeFlagDiffuse;
            PushLobeInto(sink, &lobeCount, &cFlags, lt);
        }
        break;
    }

    case MaterialType::kInterface: {
        ClosureLobe l{};
        l.kind = static_cast<uint8_t>(ClosureLobeKind::kInterface);
        l.colorA = Vec3f(1.0f);
        l.weight = 1.0f;
        l.sampleWeight = 1.0f;
        l.eta = 1.0f;
        l.flags = kLobeFlagTransmission | kLobeFlagDelta | kLobeFlagInterface;
        PushLobeInto(sink, &lobeCount, &cFlags, l);
        cFlags |= kClosureFlagInterface;
        opaqueScale = 0.0f;
        aovRough = 0.0f;
        break;
    }

    case MaterialType::kSubsurface:
    case MaterialType::kHair:
    case MaterialType::kLayered: {
        if constexpr (kAllowSpecial) {
            if (type == MaterialType::kSubsurface) {
                tier = ClosureTier::kSpecial;
                sssMode = (curExt != nullptr) ? curExt->sssMode : 0u;
                float sssScale = (curExt != nullptr) ? fmaxf(0.0f, curExt->sssScale) : 1.0f;
                ClosureLobe l{};
                l.kind = static_cast<uint8_t>(ClosureLobeKind::kSubsurface);
                l.colorA = curMat.albedo;
                l.colorB = curMat.sssMeanFreePath * sssScale;
                l.weight = 1.0f;
                l.sampleWeight = 1.0f;
                l.roughnessU = curMat.roughness;
                l.roughnessV = curMat.roughnessV;
                l.eta = curMat.eta;
                l.param0 = curMat.sssAnisotropy;
                l.param1 = (curExt != nullptr) ? Clamp(curExt->sssDwivediWeight, 0.0f, 1.0f) : 0.5f;
                l.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kAlbedo);
                l.flags = kLobeFlagReflection | kLobeFlagDiffuse | kLobeFlagSubsurface;
                PushLobeInto(sink, &lobeCount, &cFlags, l);
                cFlags |= kClosureFlagSubsurface;
                aovRough = Clamp(curMat.roughness, 0.0f, 1.0f);
            } else if (type == MaterialType::kHair) {
                tier = ClosureTier::kSpecial;
                hairDualScatter =
                    (curExt != nullptr) ? Clamp(curExt->hairDualScatter, 0.0f, 1.0f) : 0.0f;
                ClosureLobe l{};
                l.kind = static_cast<uint8_t>(ClosureLobeKind::kHair);
                l.colorA = ResolveHairSigmaA(curMat, curExt);
                l.weight = 1.0f;
                l.sampleWeight = 1.0f;
                l.roughnessU = curMat.hairLongRough;
                l.roughnessV = curMat.hairAziRough;
                l.eta = curMat.eta;
                l.param0 = (curExt != nullptr) ? curExt->hairCuticleAngle : 2.0f;
                l.param1 = (curExt != nullptr) ? curExt->hairMedullaWeight : 0.0f;
                l.param2 = (curExt != nullptr) ? curExt->hairMedullaRadius : 0.5f;
                l.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kNone);
                l.flags = kLobeFlagReflection | kLobeFlagTransmission | kLobeFlagGlossy;
                PushLobeInto(sink, &lobeCount, &cFlags, l);
                cFlags |= kClosureFlagHair;
                aovRough = Clamp(0.5f * (curMat.hairLongRough + curMat.hairAziRough), 0.0f, 1.0f);
            } else {
                tier = ClosureTier::kSpecial;
                specialSubMatId = curMat.layerBottomMatId;
                bool botMayTransmit = true;
                const GpuMaterial* botPtr = params.layeredBotMat;
                const GpuMaterialExt* botExt = params.layeredBotExt;
                if (botPtr == nullptr && curMat.layerBottomMatId != kAirMatSentinel) {
                    botPtr = LookupMaterialSafe(params.materials, params.materialCount,
                                                curMat.layerBottomMatId);
                    if (botPtr != nullptr) {
                        botExt =
                            LookupMaterialExtSafe(params.materials, params.materialExt,
                                                  params.materialCount, curMat.layerBottomMatId);
                    }
                }
                if (botPtr != nullptr &&
                    static_cast<MaterialType>(botPtr->type) != MaterialType::kLayered) {
                    botMayTransmit = IsLeafBottomTransmissive(*botPtr, botExt);
                }
                ClosureLobe l{};
                l.kind = static_cast<uint8_t>(ClosureLobeKind::kLayered);
                l.colorA = curMat.albedo;
                l.colorB = Max(curMat.attenuationSigma, Vec3f(0.0f));
                l.weight = 1.0f;
                l.sampleWeight = 1.0f;
                l.roughnessU = curMat.roughness;
                l.roughnessV = curMat.roughnessV;
                l.eta = curMat.eta;
                l.param0 = curMat.layerThickness;
                l.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kNone);
                l.flags =
                    static_cast<uint16_t>(kLobeFlagReflection | kLobeFlagGlossy |
                                          (botMayTransmit ? kLobeFlagTransmission : kLobeFlagNone) |
                                          (hasIrid ? kLobeFlagIridescent : kLobeFlagNone));
                PushLobeInto(sink, &lobeCount, &cFlags, l);
                cFlags |= kClosureFlagLayered;
            }
        }
        break;
    }
    }

    float mediumEta1 = fmaxf(1e-4f, params.mediumEta1);
    float iridClamped = Clamp(curMat.iridescence, 0.0f, 1.0f);
    float coatBaseAlbLum = Clamp(Luminance(curMat.albedo), 0.0f, 1.0f);
    Vec3f emission =
        ((curMat.flags & kMatFlagUnlit) != 0u)
            ? curMat.albedo
            : ((curExt != nullptr) ? (curExt->emissionColor * curExt->emissionScale) : Vec3f(0.0f));
    sink.StoreHeader(cFlags, curMatId, curMat.dielectricPriority, specialSubMatId,
                     params.etaIOverride, params.etaTOverride, mediumEta1, curMat.dispersionAbbe,
                     iridClamped, curMat.iridescenceIor, curMat.iridescenceThicknessNm, opaqueScale,
                     coatColor, coatWeight, sheenColor, sheenRoughness, coatIor, coatDarkening,
                     coatBaseAlbLum, hairDualScatter, params.hairH, sssMode, aovRough, aovMetal,
                     aovAlb, tier, lobeCount, emission);
}

} // namespace closure_detail

template <bool kAllowSpecial = true>
PBRT_D void BuildClosureIntoSoA(uint4* __restrict__ closureVecs, uint32_t capacity, uint32_t slot,
                                const GpuMaterial& mat, const GpuMaterialExt* ext = nullptr,
                                const ClosureBuildParams& params = ClosureBuildParams{}) {
    closure_detail::ClosureSoASink sink{closureVecs + slot, static_cast<size_t>(capacity)};
    closure_detail::BuildClosureIntoSink<kAllowSpecial>(sink, mat, ext, params);
}

PBRT_HD SurfaceClosure BuildClosureFromMaterial(const GpuMaterial& mat, const GpuMaterialExt* ext,
                                                const ClosureBuildParams& params) {
    SurfaceClosure c{};
    closure_detail::ClosureLocalSink sink{&c};
    closure_detail::BuildClosureIntoSink<true>(sink, mat, ext, params);
    return c;
}

PBRT_HD bool ClosureHasFlag(const SurfaceClosure& c, uint32_t flag) {
    return (c.flags & flag) != 0u;
}

PBRT_HD bool ClosureIsInterface(const SurfaceClosure& c) {
    return (c.flags & kClosureFlagInterface) != 0u && c.lobeCount == 1u &&
           static_cast<ClosureLobeKind>(c.lobes[0].kind) == ClosureLobeKind::kInterface;
}

PBRT_HD bool ClosureHasNonDelta(const SurfaceClosure& c) {
    for (uint8_t i = 0u; i < c.lobeCount && i < kMaxClosureLobes; ++i) {
        const ClosureLobe& l = c.lobes[i];
        if (static_cast<ClosureLobeKind>(l.kind) == ClosureLobeKind::kNone) continue;
        if ((l.flags & kLobeFlagDelta) == 0u && (l.weight > 0.0f || l.sampleWeight > 0.0f)) {
            return true;
        }
    }
    return false;
}

PBRT_HD bool ClosureIsPureDelta(const SurfaceClosure& c) {
    return c.lobeCount > 0u && !ClosureHasNonDelta(c);
}

PBRT_HD bool ClosureHasDiffuse(const SurfaceClosure& c) {
    return (c.flags & kClosureFlagHasDiffuse) != 0u;
}

PBRT_HD bool ClosureHasRoughLobeAbove(const SurfaceClosure& c, float minRoughness) {
    for (uint8_t i = 0u; i < c.lobeCount && i < kMaxClosureLobes; ++i) {
        const ClosureLobe& l = c.lobes[i];
        if (static_cast<ClosureLobeKind>(l.kind) == ClosureLobeKind::kNone) continue;
        if ((l.flags & kLobeFlagDelta) != 0u) continue;
        if (l.weight <= 0.0f) continue;
        if (closure_detail::LobeEffectiveRoughness(l) >= minRoughness) {
            return true;
        }
    }
    return false;
}

PBRT_HD float ClosureMinNonDeltaRoughness(const SurfaceClosure& c) {
    float minR = 2.0f;
    for (uint8_t i = 0u; i < c.lobeCount && i < kMaxClosureLobes; ++i) {
        const ClosureLobe& l = c.lobes[i];
        if (static_cast<ClosureLobeKind>(l.kind) == ClosureLobeKind::kNone) continue;
        if ((l.flags & kLobeFlagDelta) != 0u) continue;
        if (l.weight <= 0.0f) continue;
        minR = fminf(minR, closure_detail::LobeEffectiveRoughness(l));
    }
    return (minR <= 1.0f) ? minR : 0.0f;
}

PBRT_HD bool ClosureLobeIsRoughReceiver(const ClosureLobe& lobe, float glossyThreshold) {
    auto kind = static_cast<ClosureLobeKind>(lobe.kind);
    if (kind == ClosureLobeKind::kNone || kind == ClosureLobeKind::kInterface) return false;
    if (lobe.weight <= 1e-6f || (lobe.flags & kLobeFlagDelta) != 0u) return false;
    if ((lobe.flags & kLobeFlagDiffuse) != 0u) return true;
    return sqrtf(fmaxf(0.0f, lobe.roughnessU * lobe.roughnessV)) > glossyThreshold;
}

PBRT_HD bool ClosureHasRoughReceiverLobe(const SurfaceClosure& c, float glossyThreshold) {
    if (ClosureHasFlag(c, kClosureFlagUnlit | kClosureFlagHoldout | kClosureFlagInterface)) {
        return false;
    }
    for (uint8_t i = 0u; i < c.lobeCount && i < kMaxClosureLobes; ++i) {
        if (ClosureLobeIsRoughReceiver(c.lobes[i], glossyThreshold)) {
            return true;
        }
    }
    return false;
}

struct ClosureRoughnessSplit {
    uint8_t roughMask = 0u;
    uint8_t sharpMask = 0u;
    float pSharp = 0.0f;
    bool hasNonDeltaRough = false;
    bool hasNonDeltaSharp = false;
};

namespace closure_detail {

PBRT_HD float EstimateLobeDirectionalEnergy(const SurfaceClosure& c, const ClosureLobe& lobe,
                                            const Vec3f& woLocal) {
    float cosO = fmaxf(1e-6f, fabsf(woLocal.z));
    float eta1 = fmaxf(1e-4f, (c.etaIOverride > 0.0f) ? c.etaIOverride : c.mediumEta1);
    auto kind = static_cast<ClosureLobeKind>(lobe.kind);
    float energy = 0.0f;

    switch (kind) {
    case ClosureLobeKind::kDiffuseEon:
    case ClosureLobeKind::kDiffuseTransmission: {
        float albLum = fmaxf(0.0f, Luminance(lobe.colorA));
        float atten = 1.0f;
        auto attenKind = static_cast<LobeAttenKind>(lobe.attenKind);
        if (attenKind == LobeAttenKind::kDielectricPlastic) {
            float fMacroO = FresnelDielectric(cosO, eta1, lobe.eta);
            float specLum = Clamp(Luminance(lobe.colorB), 0.0f, 1.0f);
            atten = fmaxf(0.0f, 1.0f - specLum * fMacroO);
        } else if (attenKind == LobeAttenKind::kPrincipledDiel) {
            float f0Base = DielectricF0(lobe.eta, eta1);
            float specFac = Clamp(lobe.param1, 0.0f, 1.0f);
            float specLum = Clamp(Luminance(lobe.colorB), 0.0f, 1.0f);
            float dF0 = Clamp(specLum * f0Base, 0.0f, 1.0f) * specFac;
            float fMacroO = dF0 + (specFac - dF0) * SchlickPow5(cosO);
            atten = fmaxf(0.0f, 1.0f - fMacroO);
        }
        energy = lobe.weight * albLum * atten;
        break;
    }
    case ClosureLobeKind::kSubstrateDiffuse: {
        float albLum = fmaxf(0.0f, Luminance(lobe.colorA));
        float specLum = Clamp(Luminance(lobe.colorB), 0.0f, 1.0f);
        float attenO = 1.0f - SchlickPow5(0.5f * cosO);
        energy = lobe.weight * albLum * fmaxf(0.0f, 1.0f - specLum) * attenO;
        break;
    }
    case ClosureLobeKind::kMicrofacetReflect:
    case ClosureLobeKind::kDeltaReflect: {
        auto fKind = static_cast<LobeFresnelKind>(lobe.fresnelKind);
        if (fKind == LobeFresnelKind::kPerfect) {
            energy = lobe.weight * fmaxf(0.0f, Luminance(lobe.colorA));
        } else if (fKind == LobeFresnelKind::kConductor) {
            Vec3f F = FresnelConductor(cosO, Vec3f(eta1), lobe.colorA, lobe.colorB);
            if ((lobe.flags & kLobeFlagIridescent) != 0u && c.iridescence > 1e-4f) {
                Vec3f fIrid = EvalThinFilmConductorRGB(cosO, eta1, c.iridescenceIor, lobe.colorA,
                                                       lobe.colorB, c.iridescenceThicknessNm);
                F = Lerp(Clamp(c.iridescence, 0.0f, 1.0f), F, fIrid);
            }
            energy = lobe.weight * fmaxf(0.0f, Luminance(F));
        } else if (fKind == LobeFresnelKind::kDielectric) {
            float F = FresnelDielectric(cosO, eta1, lobe.eta);
            float fLum = F;
            if ((lobe.flags & kLobeFlagIridescent) != 0u && c.iridescence > 1e-4f) {
                Vec3f fIrid = EvalThinFilmDielectricRGB(cosO, eta1, c.iridescenceIor, lobe.eta,
                                                        c.iridescenceThicknessNm);
                fLum = Lerp(Clamp(c.iridescence, 0.0f, 1.0f), F, fmaxf(0.0f, Luminance(fIrid)));
            }
            energy = lobe.weight * fmaxf(0.0f, Luminance(lobe.colorA)) * fLum;
        } else if (fKind == LobeFresnelKind::kSubstrateSchlick) {
            float specLum = Clamp(Luminance(lobe.colorA), 0.0f, 1.0f);
            float F = specLum + (1.0f - specLum) * SchlickPow5(cosO);
            energy = lobe.weight * F;
        } else if (fKind == LobeFresnelKind::kPrincipledF82) {
            Vec3f alb = lobe.colorA;
            Vec3f specCol = lobe.colorB;
            float m = Clamp(lobe.param0, 0.0f, 1.0f);
            float specFac = Clamp(lobe.param1, 0.0f, 1.0f);
            float tintFac = Clamp(lobe.param2, 0.0f, 1.0f);
            float f0Base = DielectricF0(lobe.eta, eta1);
            Vec3f dielF0 = Min(specCol * f0Base, Vec3f(1.0f)) * specFac;
            Vec3f fDiel = dielF0 + (Vec3f(specFac) - dielF0) * SchlickPow5(cosO);
            Vec3f f82Tint = Lerp(tintFac, Vec3f(1.0f), ClampVec(specCol, 0.0f, 1.0f));
            Vec3f fMet = FresnelF82(cosO, alb, f82Tint);
            Vec3f F = Lerp(m, fDiel, fMet);
            if ((lobe.flags & kLobeFlagIridescent) != 0u && c.iridescence > 1e-4f) {
                Vec3f fIrid = EvalIridescenceFresnel(
                    cosO, c.iridescenceIor, c.iridescenceThicknessNm, alb, lobe.eta, eta1, m);
                F = Lerp(Clamp(c.iridescence, 0.0f, 1.0f), F, fIrid);
            }
            energy = lobe.weight * fmaxf(0.0f, Luminance(F));
        }
        break;
    }
    case ClosureLobeKind::kClearcoat: {
        float f0Coat = DielectricF0(fmaxf(1.01f, lobe.eta));
        float Fc = f0Coat + (1.0f - f0Coat) * SchlickPow5(cosO);
        energy = lobe.weight * Fc;
        break;
    }
    case ClosureLobeKind::kSheenLtc: {
        float shE = SheenDirectionalAlbedo(cosO, lobe.roughnessU);
        energy = lobe.weight * fmaxf(0.0f, Luminance(lobe.colorA)) * shE;
        break;
    }
    case ClosureLobeKind::kMicrofacetGlass:
    case ClosureLobeKind::kDeltaGlass: {
        bool thinWalled = (lobe.flags & kLobeFlagThinWalled) != 0u;
        bool entering = (woLocal.z > 0.0f);
        float etaI = 1.0f;
        float etaT = lobe.eta;
        ResolveGlassEtasRgb(c, lobe, thinWalled, entering, &etaI, &etaT);
        float F = FresnelDielectric(cosO, etaI, etaT);
        if (thinWalled && F < 1.0f) {
            F = (2.0f * F) / (1.0f + F);
        }
        if ((lobe.flags & kLobeFlagIridescent) != 0u && c.iridescence > 1e-4f) {
            Vec3f fIrid = EvalGlassThinFilmFresnel(cosO, etaI, etaT, thinWalled, c.iridescence,
                                                   c.iridescenceIor, c.iridescenceThicknessNm);
            F = Clamp(Luminance(fIrid), 0.0f, 1.0f);
        }
        float reflLum = fmaxf(0.0f, Luminance(lobe.colorA));
        float transLum = fmaxf(0.0f, Luminance(lobe.colorB));
        energy = lobe.weight * (F * reflLum + (1.0f - F) * transLum);
        break;
    }
    default: {
        energy = lobe.weight * fmaxf(0.0f, Luminance(lobe.colorA));
        break;
    }
    }

    if ((lobe.flags & kLobeFlagUnderSheen) != 0u) {
        if ((c.flags & kClosureFlagHasSheen) != 0u || Luminance(c.sheenColor) > 1e-4f) {
            float shE = SheenDirectionalAlbedo(cosO, c.sheenRoughness);
            float shAtten = Clamp(1.0f - MaxComponent(c.sheenColor) * shE, 0.0f, 1.0f);
            energy *= shAtten;
        }
    }
    if ((lobe.flags & kLobeFlagUnderCoat) != 0u) {
        float cc = Clamp(c.coatWeight, 0.0f, 1.0f);
        if (cc > 1e-4f) {
            float coatIor = fmaxf(1.01f, c.coatIor);
            float f0Coat = DielectricF0(coatIor);
            float coatF = cc * (f0Coat + (1.0f - f0Coat) * SchlickPow5(cosO));
            float coatAtten = fmaxf(0.0f, 1.0f - coatF);
            Vec3f cCol = Lerp(cc, Vec3f(1.0f), ClampVec(c.coatColor, 0.0f, 1.0f));
            coatAtten *= fmaxf(0.0f, Luminance(cCol));
            float coatDarken = Clamp(c.coatDarkening, 0.0f, 1.0f);
            if (coatDarken > 0.0f) {
                float fAvgCoat = f0Coat + (1.0f - f0Coat) * (1.0f / 21.0f);
                float kr = Clamp(1.0f - (1.0f - fAvgCoat) / (coatIor * coatIor), 0.0f, 0.95f);
                float baseAlb = Clamp(c.coatBaseAlbLum, 0.0f, 1.0f);
                float darkenS = baseAlb / fmaxf(1e-4f, 1.0f - kr * (1.0f - baseAlb));
                coatAtten *= Lerp(cc * coatDarken, 1.0f, Clamp(darkenS, 0.0f, 1.0f));
            }
            energy *= coatAtten;
        }
    }

    return isfinite(energy) ? fmaxf(energy, 1e-4f * lobe.weight) : (1e-4f * lobe.weight);
}

} // namespace closure_detail

PBRT_HD ClosureRoughnessSplit PartitionClosureByRoughness(const SurfaceClosure& c,
                                                          const Vec3f& woLocal,
                                                          float glossyThreshold) {
    ClosureRoughnessSplit split{};
    float eRough = 0.0f;
    float eSharp = 0.0f;

    for (uint8_t i = 0u; i < c.lobeCount && i < kMaxClosureLobes; ++i) {
        const ClosureLobe& lobe = c.lobes[i];
        auto kind = static_cast<ClosureLobeKind>(lobe.kind);
        if (kind == ClosureLobeKind::kNone || kind == ClosureLobeKind::kInterface ||
            lobe.weight <= 1e-6f || !closure_detail::LobeActiveForWo(lobe, woLocal)) {
            continue;
        }

        float eLobe = closure_detail::EstimateLobeDirectionalEnergy(c, lobe, woLocal);
        uint8_t bit = static_cast<uint8_t>(1u << i);
        if (ClosureLobeIsRoughReceiver(lobe, glossyThreshold)) {
            split.roughMask |= bit;
            split.hasNonDeltaRough = true;
            eRough += eLobe;
        } else {
            split.sharpMask |= bit;
            if ((lobe.flags & kLobeFlagDelta) == 0u) {
                split.hasNonDeltaSharp = true;
            }
            eSharp += eLobe;
        }
    }

    if (split.sharpMask == 0u) {
        split.pSharp = 0.0f;
    } else if (split.roughMask == 0u) {
        split.pSharp = 1.0f;
    } else {
        split.pSharp = Clamp(eSharp / fmaxf(1e-6f, eRough + eSharp), 0.10f, 0.90f);
    }
    return split;
}

PBRT_HD void FilterClosureLobesInPlace(SurfaceClosure* c, uint8_t keepBitmask) {
    if (c == nullptr) return;
    uint8_t n =
        (c->lobeCount < kMaxClosureLobes) ? c->lobeCount : static_cast<uint8_t>(kMaxClosureLobes);
    uint8_t kept = 0u;
    for (uint8_t i = 0u; i < n; ++i) {
        if ((keepBitmask & static_cast<uint8_t>(1u << i)) != 0u) {
            if (kept != i) {
                c->lobes[kept] = c->lobes[i];
            }
            ++kept;
        }
    }
    for (uint8_t i = kept; i < kMaxClosureLobes; ++i) {
        c->lobes[i] = ClosureLobe{};
    }
    c->lobeCount = kept;
}

PBRT_HD void ApplyClosureRegularization(SurfaceClosure* c, float minRoughness) {
    if (c == nullptr || minRoughness <= 0.0f) return;
    float rMin = Clamp(minRoughness, 0.0f, 1.0f);
    float rDelta = fmaxf(0.005f, rMin);
    bool modifiedAny = false;

    for (uint8_t i = 0u; i < c->lobeCount && i < kMaxClosureLobes; ++i) {
        ClosureLobe& l = c->lobes[i];
        auto kind = static_cast<ClosureLobeKind>(l.kind);
        if (kind == ClosureLobeKind::kInterface || kind == ClosureLobeKind::kNone) {
            continue;
        }
        if (kind == ClosureLobeKind::kDeltaReflect) {
            l.kind = static_cast<uint8_t>(ClosureLobeKind::kMicrofacetReflect);
            l.roughnessU = fmaxf(l.roughnessU, rDelta);
            l.roughnessV = fmaxf(l.roughnessV, rDelta);
            l.flags = static_cast<uint16_t>((l.flags & ~kLobeFlagDelta) | kLobeFlagGlossy);
            modifiedAny = true;
        } else if (kind == ClosureLobeKind::kDeltaGlass) {
            l.kind = static_cast<uint8_t>(ClosureLobeKind::kMicrofacetGlass);
            l.roughnessU = fmaxf(l.roughnessU, rDelta);
            l.roughnessV = fmaxf(l.roughnessV, rDelta);
            l.flags = static_cast<uint16_t>((l.flags & ~kLobeFlagDelta) | kLobeFlagGlossy);
            modifiedAny = true;
        } else if (kind == ClosureLobeKind::kMicrofacetReflect ||
                   kind == ClosureLobeKind::kMicrofacetGlass ||
                   kind == ClosureLobeKind::kClearcoat || kind == ClosureLobeKind::kHair ||
                   kind == ClosureLobeKind::kLayered || kind == ClosureLobeKind::kSubsurface) {
            l.roughnessU = fmaxf(l.roughnessU, rMin);
            l.roughnessV = fmaxf(l.roughnessV, rMin);
            modifiedAny = true;
        } else if (kind == ClosureLobeKind::kSheenLtc) {
            l.roughnessU = fmaxf(l.roughnessU, rMin);
            l.roughnessV = fmaxf(l.roughnessV, rMin);
            c->sheenRoughness = fmaxf(c->sheenRoughness, rMin);
            modifiedAny = true;
        }
    }

    if (modifiedAny) {
        c->aovRoughness = fmaxf(c->aovRoughness, rMin);
        closure_detail::RefreshClosureFlags(c);
    }
}

PBRT_HD BSDFSample ClosureToBSDFSample(const ClosureSample& cs) {
    BSDFSample bs;
    bs.wiLocal = cs.wiLocal;
    bs.f = cs.f;
    bs.pdf = cs.pdfFwd;
    bs.isDelta = cs.isDelta;
    bs.isTransmission = cs.isTransmission;
    bs.isDiffuse = cs.isDiffuse;
    bs.valid = cs.valid;
    return bs;
}

PBRT_HD ClosureEvalResult EvalClosure(const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi,
                                      const ClosureEvalContext& ctx, uint16_t lobeMask) {
    ClosureEvalResult res{};
    if (c.lobeCount == 0u || lobeMask == 0u) return res;

    if (c.tier == ClosureTier::kSpecial) {
        if (c.lobeCount != 1u) return res;
        const ClosureLobe& lobe = c.lobes[0];
        if (!closure_detail::LobeMatchesMask(lobe.flags, lobeMask)) return res;
        auto kind = static_cast<ClosureLobeKind>(lobe.kind);
        if (kind == ClosureLobeKind::kHair) {
            if (!closure_detail::DirectionMatchesMask(wo, wi, lobeMask)) return res;
            GpuMaterial hMat{};
            GpuMaterialExt hExt{};
            closure_detail::ReconstructHairMaterial(c, lobe, &hMat, &hExt);
            res.f = EvalHairBSDFWithSigmaA(hMat, lobe.colorA, wo, wi, &res.pdfFwd, c.hairH, &hExt);
            (void)EvalHairBSDFWithSigmaA(hMat, lobe.colorA, wi, wo, &res.pdfRev, c.hairH, &hExt);
            return res;
        }
        if (kind == ClosureLobeKind::kLayered) {
            if (!closure_detail::DirectionMatchesMask(wo, wi, lobeMask)) return res;
            GpuMaterial topMat = closure_detail::ReconstructLayeredTopMaterial(c, lobe);
            GpuMaterial botFallback{};
            const GpuMaterialExt* botExt = nullptr;
            const GpuMaterial* botMat =
                closure_detail::ResolveLayeredBottomRgb(c, lobe, ctx, &botFallback, &botExt);
            float eta1 =
                (c.etaIOverride > 0.0f) ? fmaxf(1.0f, c.etaIOverride) : fmaxf(1.0f, c.mediumEta1);
            res.f = EvalLayeredBSDFWithBottom(
                topMat, *botMat, wo, wi, ctx.layerSeed, &res.pdfFwd, eta1, botExt,
                ctx.dielectricELut, ctx.dielectricEAvgLut, ctx.sheenLtcLut, ctx.materials);
            res.pdfRev =
                PdfLayeredBSDFWithBottom(topMat, *botMat, wi, wo, eta1, botExt, ctx.dielectricELut,
                                         ctx.dielectricEAvgLut, ctx.sheenLtcLut, ctx.materials);
            return res;
        }
        if (kind == ClosureLobeKind::kSubsurface) {
            if (!closure_detail::DirectionMatchesMask(wo, wi, lobeMask)) return res;
            if (wo.z <= 1e-6f || wi.z <= 1e-6f) return res;
            res.f = EvalEonDiffuse(lobe.colorA, lobe.roughnessU, wo, wi) * lobe.weight;
            res.pdfFwd = CosineHemispherePdf(wi.z);
            res.pdfRev = CosineHemispherePdf(wo.z);
            return res;
        }
        return res;
    }

    return EvalClosureStandard(c, wo, wi, ctx, lobeMask);
}

PBRT_HD Vec2f EvalClosurePdf(const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi,
                             const ClosureEvalContext& ctx = ClosureEvalContext{},
                             uint16_t lobeMask = kLobeMaskAll) {
    ClosureEvalResult r = EvalClosure(c, wo, wi, ctx, lobeMask);
    return Vec2f(r.pdfFwd, r.pdfRev);
}

template <bool kNeedRev = true>
PBRT_HD ClosureSample SampleClosureHairRgbT(const SurfaceClosure& c, const Vec3f& wo,
                                            const Vec2f& u, float uChoice,
                                            uint16_t lobeMask = kLobeMaskAll) {
    ClosureSample s{};
    if (c.lobeCount == 0u || lobeMask == 0u) return s;
    const ClosureLobe& lobe = c.lobes[0];
    if (!closure_detail::LobeMatchesMask(lobe.flags, lobeMask)) return s;
    GpuMaterial hMat{};
    GpuMaterialExt hExt{};
    closure_detail::ReconstructHairMaterial(c, lobe, &hMat, &hExt);
    BSDFSample bs = SampleHairBSDF(hMat, wo, u, uChoice, c.hairH, &hExt);
    if (!bs.valid || !closure_detail::DirectionMatchesMask(wo, bs.wiLocal, lobeMask)) {
        return s;
    }
    float pdfRev = 0.0f;
    if constexpr (kNeedRev) {
        (void)EvalHairBSDFWithSigmaA(hMat, lobe.colorA, bs.wiLocal, wo, &pdfRev, c.hairH, &hExt);
    }
    s.wiLocal = bs.wiLocal;
    s.f = bs.f;
    s.pdfFwd = bs.pdf;
    s.pdfRev = pdfRev;
    s.sampledRoughness = closure_detail::LobeEffectiveRoughness(lobe);
    s.lobeFlags = lobe.flags;
    s.lobeKind = ClosureLobeKind::kHair;
    s.lobeIdx = 0u;
    s.isDelta = false;
    s.isTransmission = !SameHemisphere(wo, bs.wiLocal);
    s.isDiffuse = false;
    s.valid = true;
    return s;
}

template <bool kNeedRev = true>
PBRT_HD ClosureSample SampleClosureLayeredRgbT(const SurfaceClosure& c, const Vec3f& wo,
                                               const Vec2f& u, float uChoice,
                                               const ClosureEvalContext& ctx,
                                               uint16_t lobeMask = kLobeMaskAll) {
    ClosureSample s{};
    if (c.lobeCount == 0u || lobeMask == 0u) return s;
    const ClosureLobe& lobe = c.lobes[0];
    if (!closure_detail::LobeMatchesMask(lobe.flags, lobeMask)) return s;
    GpuMaterial topMat = closure_detail::ReconstructLayeredTopMaterial(c, lobe);
    GpuMaterial botFallback{};
    const GpuMaterialExt* botExt = nullptr;
    const GpuMaterial* botMat =
        closure_detail::ResolveLayeredBottomRgb(c, lobe, ctx, &botFallback, &botExt);
    float eta1 = (c.etaIOverride > 0.0f) ? fmaxf(1.0f, c.etaIOverride) : fmaxf(1.0f, c.mediumEta1);
    BSDFSample bs = SampleLayeredBSDFWithBottom(
        topMat, *botMat, wo, u, uChoice, ctx.layerSeed, eta1, botExt, ctx.dielectricELut,
        ctx.dielectricEAvgLut, ctx.sheenLtcLut, ctx.materials);
    if (!bs.valid || !closure_detail::DirectionMatchesMask(wo, bs.wiLocal, lobeMask)) {
        return s;
    }
    s.wiLocal = bs.wiLocal;
    s.f = bs.f;
    s.pdfFwd = bs.pdf;
    if constexpr (kNeedRev) {
        s.pdfRev = bs.isDelta
                       ? bs.pdf
                       : PdfLayeredBSDFWithBottom(topMat, *botMat, bs.wiLocal, wo, eta1, botExt,
                                                  ctx.dielectricELut, ctx.dielectricEAvgLut,
                                                  ctx.sheenLtcLut, ctx.materials);
    }
    s.sampledRoughness = bs.isDelta ? 0.0f : closure_detail::LobeEffectiveRoughness(lobe);
    s.lobeFlags = lobe.flags;
    s.lobeKind = ClosureLobeKind::kLayered;
    s.lobeIdx = 0u;
    s.isDelta = bs.isDelta;
    s.isTransmission = bs.isTransmission;
    s.isDiffuse = bs.isDiffuse;
    s.valid = true;
    return s;
}

template <bool kNeedRev = true>
PBRT_HD ClosureSpectralEvalResult EvalLayeredMaterialSpectral4T(
    const GpuMaterial& topMat, const GpuMaterial* botMat, const GpuMaterialExt* botExt,
    uint32_t botId, uint16_t lobeFlags, float fallbackEta1, const Vec3f& wo, const Vec3f& wi,
    const SampledWavelengths& sw, const ClosureSpectralContext& sctx,
    uint16_t lobeMask = kLobeMaskAll) {
    ClosureSpectralEvalResult res{};
    if (lobeMask == 0u || !closure_detail::LobeMatchesMask(lobeFlags, lobeMask)) return res;
    if (!closure_detail::DirectionMatchesMask(wo, wi, lobeMask)) return res;
    if (fabsf(wo.z) <= 1e-6f || fabsf(wi.z) <= 1e-6f) return res;

    float eta1 = fmaxf(1.0f, closure_detail::ResolveIncidentEtaSpectralCtx(
                                 sctx, sctx.topMedMatId, sw.lambda[0], fmaxf(1.0f, fallbackEta1)));
    float eta2 = fmaxf(1.0f, topMat.eta);
    float4 sig4 = closure_detail::LiftSigmaASpectralCtx4(
        sctx.rgb2specLut, Max(topMat.attenuationSigma, Vec3f(0.0f)), sw);
    closure_detail::ClosureSpectralLayeredOps ops{&sctx, &topMat, botMat, botExt, &sw,
                                                  &sig4, botId,   eta1,   eta2};
    res.f4 = EvalLayeredWalkCore<closure_detail::ClosureSpectralLayeredOps,
                                 LayeredWalkMode::kFullBidirectional>(
        topMat, *botMat, eta1, eta2, kDefaultLayeredSamples, kDefaultLayeredMaxDepth, wo, wi,
        sctx.layerSeed, ops, &res.pdfFwd);
    if constexpr (kNeedRev) {
        res.pdfRev = ops.PdfLayered(wi, wo);
    }
    return res;
}

template <bool kNeedRev = true>
PBRT_HD ClosureSpectralEvalResult EvalClosureLayeredSpectral4T(const SurfaceClosure& c,
                                                               const Vec3f& wo, const Vec3f& wi,
                                                               const SampledWavelengths& sw,
                                                               const ClosureSpectralContext& sctx,
                                                               uint16_t lobeMask = kLobeMaskAll) {
    ClosureSpectralEvalResult res{};
    if (c.lobeCount == 0u || lobeMask == 0u) return res;
    const ClosureLobe& lobe = c.lobes[0];
    if (!closure_detail::LobeMatchesMask(lobe.flags, lobeMask)) return res;
    if (!closure_detail::DirectionMatchesMask(wo, wi, lobeMask)) return res;
    if (fabsf(wo.z) <= 1e-6f || fabsf(wi.z) <= 1e-6f) return res;
    GpuMaterial topMat = closure_detail::ReconstructLayeredTopMaterial(c, lobe);
    uint32_t botId = 0xFFFFFFFFu;
    GpuMaterial botFallback{};
    const GpuMaterialExt* botExt = nullptr;
    const GpuMaterial* botMat = closure_detail::ResolveSpectralLayeredBottomCtx(
        c, lobe, sctx, &botId, &botFallback, &botExt);
    float fallbackEta1 =
        (c.etaIOverride > 0.0f) ? fmaxf(1.0f, c.etaIOverride) : fmaxf(1.0f, c.mediumEta1);
    return EvalLayeredMaterialSpectral4T<kNeedRev>(topMat, botMat, botExt, botId, lobe.flags,
                                                   fallbackEta1, wo, wi, sw, sctx, lobeMask);
}

template <bool kNeedRev = true>
PBRT_HD ClosureSpectralSample SampleClosureHairSpectral4T(const SurfaceClosure& c, const Vec3f& wo,
                                                          const Vec2f& u, float uChoice,
                                                          const SampledWavelengths& sw,
                                                          const ClosureSpectralContext& sctx,
                                                          uint16_t lobeMask = kLobeMaskAll) {
    ClosureSpectralSample out{};
    if (c.lobeCount == 0u || lobeMask == 0u) return out;
    const ClosureLobe& lobe = c.lobes[0];
    if (!closure_detail::LobeMatchesMask(lobe.flags, lobeMask)) return out;
    GpuMaterial hMat{};
    GpuMaterialExt hExt{};
    closure_detail::ReconstructHairMaterial(c, lobe, &hMat, &hExt);
    BSDFSample bs = SampleHairBSDF(hMat, wo, u, uChoice, c.hairH, &hExt);
    if (!bs.valid || !closure_detail::DirectionMatchesMask(wo, bs.wiLocal, lobeMask)) {
        return out;
    }
    ClosureSpectralEvalResult ev =
        closure_detail::EvalClosureHairSpectral4T<kNeedRev>(c, wo, bs.wiLocal, sw, sctx, lobeMask);
    if (ev.pdfFwd <= 1e-6f) return out;
    float fac = fabsf(bs.wiLocal.z) / fmaxf(1e-7f, ev.pdfFwd);
    out.w4 = closure_detail::ScaleF4(ev.f4, fac);
    if (sw.secondaryTerminated) out.w4 = closure_detail::TermSec4(out.w4);
    out.sample.wiLocal = bs.wiLocal;
    out.sample.f = Vec3f(ev.f4.x, ev.f4.y, ev.f4.z);
    out.sample.pdfFwd = ev.pdfFwd;
    out.sample.pdfRev = ev.pdfRev;
    out.sample.sampledRoughness = closure_detail::LobeEffectiveRoughness(lobe);
    out.sample.lobeFlags = lobe.flags;
    out.sample.lobeKind = ClosureLobeKind::kHair;
    out.sample.lobeIdx = 0u;
    out.sample.isDelta = false;
    out.sample.isTransmission = !SameHemisphere(wo, bs.wiLocal);
    out.sample.isDiffuse = false;
    out.sample.valid = closure_detail::IsFiniteF4(out.w4);
    return out;
}

template <bool kNeedRev = true>
PBRT_HD ClosureSpectralSample SampleLayeredMaterialSpectral4T(
    const GpuMaterial& topMat, const GpuMaterial* botMat, const GpuMaterialExt* botExt,
    uint32_t botId, uint16_t lobeFlags, float lobeEffRough, float fallbackEta1, const Vec3f& wo,
    const Vec2f& u, float uChoice, const SampledWavelengths& sw, const ClosureSpectralContext& sctx,
    uint16_t lobeMask = kLobeMaskAll) {
    ClosureSpectralSample out{};
    if (lobeMask == 0u || fabsf(wo.z) <= 1e-6f ||
        !closure_detail::LobeMatchesMask(lobeFlags, lobeMask)) {
        return out;
    }
    float eta1 = fmaxf(1.0f, closure_detail::ResolveIncidentEtaSpectralCtx(
                                 sctx, sctx.topMedMatId, sw.lambda[0], fmaxf(1.0f, fallbackEta1)));
    float eta2 = fmaxf(1.0f, topMat.eta);
    float4 sig4 = closure_detail::LiftSigmaASpectralCtx4(
        sctx.rgb2specLut, Max(topMat.attenuationSigma, Vec3f(0.0f)), sw);
    closure_detail::ClosureSpectralLayeredOps ops{&sctx, &topMat, botMat, botExt, &sw,
                                                  &sig4, botId,   eta1,   eta2};
    closure_detail::ClosureSpecLayeredSample ls = SampleLayeredWalkCore(
        topMat, *botMat, eta1, eta2, kDefaultLayeredMaxDepth, wo, u, uChoice, sctx.layerSeed, ops);
    if (!ls.bs.valid || !closure_detail::DirectionMatchesMask(wo, ls.bs.wiLocal, lobeMask)) {
        return out;
    }
    out.w4 = ls.w4;
    out.sample.wiLocal = ls.bs.wiLocal;
    out.sample.f = ls.bs.f;
    out.sample.pdfFwd = ls.bs.pdf;
    if constexpr (kNeedRev) {
        out.sample.pdfRev = ls.bs.isDelta ? ls.bs.pdf : ops.PdfLayered(ls.bs.wiLocal, wo);
    }
    out.sample.sampledRoughness = ls.bs.isDelta ? 0.0f : lobeEffRough;
    out.sample.lobeFlags = lobeFlags;
    out.sample.lobeKind = ClosureLobeKind::kLayered;
    out.sample.lobeIdx = 0u;
    out.sample.isDelta = ls.bs.isDelta;
    out.sample.isTransmission = ls.bs.isTransmission;
    out.sample.isDiffuse = ls.bs.isDiffuse;
    out.sample.valid = closure_detail::IsFiniteF4(out.w4);
    return out;
}

template <bool kNeedRev = true>
PBRT_HD ClosureSpectralSample SampleClosureLayeredSpectral4T(const SurfaceClosure& c,
                                                             const Vec3f& wo, const Vec2f& u,
                                                             float uChoice,
                                                             const SampledWavelengths& sw,
                                                             const ClosureSpectralContext& sctx,
                                                             uint16_t lobeMask = kLobeMaskAll) {
    ClosureSpectralSample out{};
    if (c.lobeCount == 0u || lobeMask == 0u || fabsf(wo.z) <= 1e-6f) return out;
    const ClosureLobe& lobe = c.lobes[0];
    if (!closure_detail::LobeMatchesMask(lobe.flags, lobeMask)) return out;
    GpuMaterial topMat = closure_detail::ReconstructLayeredTopMaterial(c, lobe);
    uint32_t botId = 0xFFFFFFFFu;
    GpuMaterial botFallback{};
    const GpuMaterialExt* botExt = nullptr;
    const GpuMaterial* botMat = closure_detail::ResolveSpectralLayeredBottomCtx(
        c, lobe, sctx, &botId, &botFallback, &botExt);
    float fallbackEta1 =
        (c.etaIOverride > 0.0f) ? fmaxf(1.0f, c.etaIOverride) : fmaxf(1.0f, c.mediumEta1);
    return SampleLayeredMaterialSpectral4T<kNeedRev>(
        topMat, botMat, botExt, botId, lobe.flags, closure_detail::LobeEffectiveRoughness(lobe),
        fallbackEta1, wo, u, uChoice, sw, sctx, lobeMask);
}

PBRT_HD ClosureSample SampleClosure(const SurfaceClosure& c, const Vec3f& wo, const Vec2f& u,
                                    float uChoice,
                                    const ClosureEvalContext& ctx = ClosureEvalContext{},
                                    uint16_t lobeMask = kLobeMaskAll) {
    ClosureSample s{};
    if (c.lobeCount == 0u || lobeMask == 0u) return s;

    if (c.tier == ClosureTier::kSpecial) {
        if (c.lobeCount != 1u) return s;
        const ClosureLobe& lobe = c.lobes[0];
        if (!closure_detail::LobeMatchesMask(lobe.flags, lobeMask)) return s;
        auto kind = static_cast<ClosureLobeKind>(lobe.kind);
        if (kind == ClosureLobeKind::kHair) {
            return SampleClosureHairRgbT<true>(c, wo, u, uChoice, lobeMask);
        }
        if (kind == ClosureLobeKind::kLayered) {
            return SampleClosureLayeredRgbT<true>(c, wo, u, uChoice, ctx, lobeMask);
        }
        if (kind == ClosureLobeKind::kSubsurface) {
            if (wo.z <= 1e-6f) return s;
            Vec3f wi = SampleCosineHemisphere(u);
            if (wi.z <= 1e-6f || !closure_detail::DirectionMatchesMask(wo, wi, lobeMask)) {
                return s;
            }
            ClosureEvalResult ev = EvalClosure(c, wo, wi, ctx, lobeMask);
            s.wiLocal = wi;
            s.f = ev.f;
            s.pdfFwd = ev.pdfFwd;
            s.pdfRev = ev.pdfRev;
            s.sampledRoughness = closure_detail::LobeEffectiveRoughness(lobe);
            s.lobeFlags = lobe.flags;
            s.lobeKind = kind;
            s.lobeIdx = 0u;
            s.isDelta = false;
            s.isTransmission = false;
            s.isDiffuse = (lobe.flags & kLobeFlagDiffuse) != 0u;
            s.valid = (s.pdfFwd > 1e-6f && IsFinite(s.f));
            return s;
        }
        return s;
    }

    return SampleClosureStandard(c, wo, u, uChoice, ctx, lobeMask);
}

PBRT_HD ClosureSpectralEvalResult EvalClosureSpectral4(const SurfaceClosure& c, const Vec3f& wo,
                                                       const Vec3f& wi,
                                                       const SampledWavelengths& sw,
                                                       const ClosureSpectralContext& sctx,
                                                       uint16_t lobeMask) {
    ClosureSpectralEvalResult res{};
    if (c.lobeCount == 0u || lobeMask == 0u) return res;

    if (c.tier == ClosureTier::kSpecial) {
        if (c.lobeCount == 1u &&
            static_cast<ClosureLobeKind>(c.lobes[0].kind) == ClosureLobeKind::kLayered) {
            return EvalClosureLayeredSpectral4T<true>(c, wo, wi, sw, sctx, lobeMask);
        }
        return closure_detail::EvalNonLayeredClosureSpectral4(c, wo, wi, sw, sctx, lobeMask);
    }

    return EvalClosureStandardSpectral4(c, wo, wi, sw, sctx, lobeMask);
}

PBRT_HD ClosureSpectralSample SampleClosureSpectral4(const SurfaceClosure& c, const Vec3f& wo,
                                                     const Vec2f& u, float uChoice,
                                                     const SampledWavelengths& sw,
                                                     const ClosureSpectralContext& sctx,
                                                     uint16_t lobeMask) {
    ClosureSpectralSample out{};
    if (c.lobeCount == 0u || lobeMask == 0u) return out;

    if (c.tier == ClosureTier::kSpecial) {
        if (c.lobeCount != 1u) return out;
        const ClosureLobe& lobe = c.lobes[0];
        if (!closure_detail::LobeMatchesMask(lobe.flags, lobeMask)) return out;
        auto kind = static_cast<ClosureLobeKind>(lobe.kind);
        if (kind == ClosureLobeKind::kHair) {
            return SampleClosureHairSpectral4T<true>(c, wo, u, uChoice, sw, sctx, lobeMask);
        }
        if (kind == ClosureLobeKind::kLayered) {
            return SampleClosureLayeredSpectral4T<true>(c, wo, u, uChoice, sw, sctx, lobeMask);
        }
        if (kind == ClosureLobeKind::kSubsurface) {
            if (wo.z <= 1e-6f) return out;
            Vec3f wi = SampleCosineHemisphere(u);
            if (wi.z <= 1e-6f || !closure_detail::DirectionMatchesMask(wo, wi, lobeMask)) {
                return out;
            }
            ClosureSpectralEvalResult ev =
                closure_detail::EvalNonLayeredClosureSpectral4(c, wo, wi, sw, sctx, lobeMask);
            if (ev.pdfFwd <= 1e-6f) return out;
            float fac = fabsf(wi.z) / fmaxf(1e-7f, ev.pdfFwd);
            float4 w4 = closure_detail::ScaleF4(ev.f4, fac);
            if (sw.secondaryTerminated) w4 = closure_detail::TermSec4(w4);
            out.w4 = w4;
            out.sample.wiLocal = wi;
            out.sample.f = Vec3f(ev.f4.x, ev.f4.y, ev.f4.z);
            out.sample.pdfFwd = ev.pdfFwd;
            out.sample.pdfRev = ev.pdfRev;
            out.sample.sampledRoughness = closure_detail::LobeEffectiveRoughness(lobe);
            out.sample.lobeFlags = lobe.flags;
            out.sample.lobeKind = kind;
            out.sample.lobeIdx = 0u;
            out.sample.isDelta = false;
            out.sample.isTransmission = false;
            out.sample.isDiffuse = (lobe.flags & kLobeFlagDiffuse) != 0u;
            out.sample.valid = closure_detail::IsFiniteF4(out.w4);
            return out;
        }
        return out;
    }

    return SampleClosureStandardSpectral4(c, wo, u, uChoice, sw, sctx, lobeMask);
}

PBRT_HD bool ClosureSampleIsDiffuseDominant(const SurfaceClosure& c, const Vec3f& wo,
                                            const Vec3f& wi,
                                            const ClosureEvalContext& ctx = ClosureEvalContext{}) {
    if (!ClosureHasDiffuse(c)) return false;
    bool hasAnyGloss = ClosureHasFlag(c, kClosureFlagHasGlossy) ||
                       ClosureHasFlag(c, kClosureFlagHasCoat) ||
                       ClosureHasFlag(c, kClosureFlagHasSheen);
    if (!hasAnyGloss) {
        if (wo.z <= 1e-6f) return false;
        if (wi.z > 1e-6f) return true;
        return ClosureHasFlag(c, kClosureFlagHasTransmission) && wi.z < -1e-6f;
    }
    Vec3f fDiff = EvalClosureStandard(c, wo, wi, ctx, kLobeMaskDiffuse).f;
    Vec3f fGloss = EvalClosureStandard(c, wo, wi, ctx, kLobeMaskGlossy).f;
    float diffLum = Luminance(fDiff);
    float glossLum = Luminance(fGloss);
    return (diffLum > 0.0f && diffLum >= glossLum);
}

PBRT_HD uint8_t ClosureFindGlassLobe(const SurfaceClosure& c) {
    for (uint8_t i = 0u; i < c.lobeCount && i < kMaxClosureLobes; ++i) {
        const ClosureLobe& l = c.lobes[i];
        auto kind = static_cast<ClosureLobeKind>(l.kind);
        if ((kind == ClosureLobeKind::kDeltaGlass || kind == ClosureLobeKind::kMicrofacetGlass) &&
            (l.weight > 0.0f || l.sampleWeight > 0.0f)) {
            return i;
        }
    }
    return 0xFFu;
}

PBRT_HD bool ClosureHasDielectricTransmission(const SurfaceClosure& c) {
    return ClosureFindGlassLobe(c) != 0xFFu;
}

PBRT_HD bool ClosureIsAnisotropic(const SurfaceClosure& c) {
    if (ClosureHasFlag(c, kClosureFlagHair)) return true;
    for (uint8_t i = 0u; i < c.lobeCount && i < kMaxClosureLobes; ++i) {
        const ClosureLobe& l = c.lobes[i];
        auto kind = static_cast<ClosureLobeKind>(l.kind);
        if (kind == ClosureLobeKind::kNone || kind == ClosureLobeKind::kDiffuseEon ||
            kind == ClosureLobeKind::kDiffuseTransmission ||
            kind == ClosureLobeKind::kSubstrateDiffuse || kind == ClosureLobeKind::kDeltaReflect ||
            kind == ClosureLobeKind::kDeltaGlass || kind == ClosureLobeKind::kInterface ||
            kind == ClosureLobeKind::kSheenLtc) {
            continue;
        }
        if (kind == ClosureLobeKind::kHair) return true;
        if (fabsf(l.roughnessU - l.roughnessV) > 1e-4f) return true;
    }
    return false;
}

PBRT_HD uint8_t ClosureNeeVisMaskFromFlags(uint32_t cFlags) {
    if ((cFlags & kClosureFlagSubsurface) != 0u) {
        return static_cast<uint8_t>(kVisGlossy | kVisSss);
    }
    uint8_t mask = 0u;
    if ((cFlags & kClosureFlagHasDiffuse) != 0u) {
        mask |= kVisDiffuse;
    }
    if ((cFlags & (kClosureFlagHasGlossy | kClosureFlagHasCoat | kClosureFlagHasSheen)) != 0u) {
        mask |= kVisGlossy;
    }
    if ((cFlags & kClosureFlagHasTransmission) != 0u) {
        mask |= kVisTransmission;
    }
    if ((cFlags & kClosureFlagLayered) != 0u && (cFlags & kClosureFlagHasTransmission) == 0u) {
        mask |= kVisDiffuse;
    }
    return (mask != 0u) ? mask : kVisAll;
}

PBRT_HD uint8_t ClosureNeeVisMask(const SurfaceClosure& c) {
    return ClosureNeeVisMaskFromFlags(c.flags);
}

PBRT_HD_NOINLINE uint8_t
ClassifyClosureNeeLpeSymbol(const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi,
                            const ClosureEvalContext& ctx = ClosureEvalContext{}) {
    if (ClosureHasFlag(c, kClosureFlagSubsurface)) {
        return kLpeReflectGlossy;
    }
    if (wi.z * wo.z < 0.0f) {
        bool hasDiffTrans = false;
        bool hasGlossTrans = false;
        for (uint8_t i = 0u; i < c.lobeCount && i < kMaxClosureLobes; ++i) {
            const ClosureLobe& l = c.lobes[i];
            if (static_cast<ClosureLobeKind>(l.kind) == ClosureLobeKind::kNone) continue;
            if (l.weight <= 0.0f || (l.flags & kLobeFlagTransmission) == 0u) continue;
            if ((l.flags & kLobeFlagDiffuse) != 0u) {
                hasDiffTrans = true;
            } else if ((l.flags & (kLobeFlagGlossy | kLobeFlagCoat | kLobeFlagSheen)) != 0u) {
                hasGlossTrans = true;
            }
        }
        if (hasDiffTrans && !hasGlossTrans) return kLpeTransmitDiffuse;
        if (!hasDiffTrans) return kLpeTransmitGlossy;
        float diffLum = Luminance(
            EvalClosureStandard(c, wo, wi, ctx, kLobeMaskDiffuse | kLobeMaskTransmission).f);
        float glossLum = Luminance(
            EvalClosureStandard(c, wo, wi, ctx, kLobeMaskGlossy | kLobeMaskTransmission).f);
        return (diffLum > 0.0f && diffLum >= glossLum) ? kLpeTransmitDiffuse : kLpeTransmitGlossy;
    }
    return ClosureSampleIsDiffuseDominant(c, wo, wi, ctx) ? kLpeReflectDiffuse : kLpeReflectGlossy;
}

PBRT_HD bool ClosureIsSmsSpecularLobe(const SurfaceClosure& c, const ClosureSample& cs) {
    if (!cs.isDelta) return false;
    if (cs.lobeKind == ClosureLobeKind::kDeltaGlass) {
        return true;
    }
    if (cs.lobeKind == ClosureLobeKind::kDeltaReflect && cs.lobeIdx < c.lobeCount &&
        cs.lobeIdx < kMaxClosureLobes) {
        return static_cast<LobeFresnelKind>(c.lobes[cs.lobeIdx].fresnelKind) ==
               LobeFresnelKind::kPerfect;
    }
    return false;
}

} // namespace pbrt
