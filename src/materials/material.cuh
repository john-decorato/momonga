#pragma once

#include "core/math.cuh"

#include <cstdint>

namespace pbrt {

enum class MaterialCategory : uint8_t {
    kMatte = 0,
    kGlossy = 1,
    kGlassMirror = 2,
    kSpecial = 3,
};

enum class BsdfCategoryMode : int {
    kDynamic = -1,
    kMatte = 0,
    kGlossy = 1,
    kGlassMirror = 2,
    kSpecial = 3,
    kMatteOrGlossy = 4,
};

enum class MaterialType : uint8_t {
    kMatte = 0,
    kMirror = 1,
    kGlass = 2,
    kMetal = 3,
    kPlastic = 4,
    kPrincipled = 5,
    kTranslucent = 6,
    kSubstrate = 7,
    kSubsurface = 8,
    kHair = 9,
    kLayered = 10,
    kMix = 11,
    kInterface = 12,
};

enum MaterialFlags : uint32_t {
    kMatFlagNone = 0u,
    kMatFlagAnisoRoughTex = 1u << 0,
    kMatFlagAlphaMask = 1u << 1,
    kMatFlagDoubleSided = 1u << 2,
    kMatFlagAlphaBlend = 1u << 3,
    kMatFlagNormalTwoChannel = 1u << 4,
    kMatFlagClearcoatTex = 1u << 5,
    kMatFlagTransmissionTex = 1u << 6,
    kMatFlagThinWalled = 1u << 7,
    kMatFlagSheenTex = 1u << 8,
    kMatFlagIridescenceTex = 1u << 9,
    kMatFlagProcedural = 1u << 10,
    kMatFlagHasExt = 1u << 11,
    kMatFlagSingleSided = 1u << 12,
    kMatFlagUnlit = 1u << 13,
    kMatFlagHoldout = 1u << 14,
    kMatFlagShadowCatcher = 1u << 15,
};

struct alignas(16) GpuMaterial {
    Vec3f albedo;             // 12B (Kd / Kt / baseColor / translucent reflect*Kd)
    uint32_t type;            // 4B (MaterialType)
    Vec3f specular;           // 12B (Ks / Kr / conductor eta / specularColor)
    uint32_t category;        // 4B (MaterialCategory)
    Vec3f k;                  // 12B (conductor k / translucent transmit*Kd)
    float roughness;          // 4B (u-roughness)
    float roughnessV;         // 4B (v-roughness)
    float eta;                // 4B (dielectric IOR)
    float metallic;           // 4B (for Principled)
    uint32_t flags;           // 4B (MaterialFlags)
    int32_t albedoTexId;      // 4B (-1 if untextured)
    int32_t roughMetalTexId;  // 4B (-1 if untextured; G=roughness, B=metallic or R=roughV)
    int32_t specularTexId;    // 4B (-1 if untextured)
    int32_t bumpTexId;        // 4B (-1 if untextured)
    int32_t normalTexId;      // 4B (-1 if untextured; tangent-space normal map)
    float normalScale;        // 4B (1.0f default)
    int32_t emissiveTexId;    // 4B (-1 if untextured)
    float alphaCutoff;        // 4B (0.5f default)
    Vec3f attenuationSigma;   // 12B (Beer-Lambert absorption sigma_a for glass interiors)
    float opacity;            // 4B (baseColorFactor.a for ALPHA_BLEND/MASK, 1.0f default)
    float clearcoat;          // 4B (KHR_materials_clearcoat factor [0..1])
    float clearcoatRoughness; // 4B (KHR_materials_clearcoat roughness [0..1])
    float specularFactor;     // 4B (KHR_materials_specular scalar factor [0..1], 1.0f default)
    int32_t extraTexId;       // 4B (-1 if untextured; clearcoat or transmission texture)

    // Phase 2 extensions (80 bytes -> total 208 bytes)
    Vec3f sheenColor;             // 12B (KHR_materials_sheen)
    float sheenRoughness;         // 4B
    float iridescence;            // 4B (KHR_materials_iridescence factor)
    float iridescenceIor;         // 4B
    float iridescenceThicknessNm; // 4B
    float dispersionAbbe;         // 4B (Abbe number Vd for Cauchy spectral dispersion; 0 = off)
    Vec3f sssMeanFreePath;        // 12B (Random-walk SSS mean free path per channel)
    float sssAnisotropy;          // 4B (Henyey-Greenstein g inside SSS)
    float hairMelanin;            // 4B (Chiang 2016 hair melanin concentration)
    float hairMelaninRedness;     // 4B (pheomelanin/eumelanin balance)
    float hairLongRough;          // 4B (beta_m longitudinal roughness)
    float hairAziRough;           // 4B (beta_n azimuthal roughness)
    uint32_t dielectricPriority;  // 4B (Nested dielectrics priority; higher wins, default 10)
    uint32_t layerBottomMatId;    // 4B (Bottom material ID for kLayered; 0xFFFFFFFFu = none)
    float layerThickness;         // 4B (Top dielectric coat thickness for kLayered)
    int32_t proceduralNodeIdx;    // gpu-lint: allow-host-only
};
static_assert(sizeof(GpuMaterial) == 208, "GpuMaterial must be 208 bytes");
static_assert(alignof(GpuMaterial) == 16, "GpuMaterial must be 16-byte aligned");

// Cold extended material sidecar for P2.1+ Uber-material, Hair, SSS, & Mix/Interface lobes (176B)
struct alignas(16) GpuMaterialExt {
    Vec3f coatColor;           // 12B (OpenPBR / glTF coat tint, default 1,1,1)
    float coatIor;             // 4B (Coat dielectric IOR, default 1.5f)
    float coatAnisotropy;      // 4B (Coat GGX anisotropy [0..1), default 0.0f)
    float coatDarkening;       // 4B (OpenPBR coat darkening weight [0..1], default 1.0f)
    int32_t coatTexId;         // 4B (-1 if unset; fallback to extraTexId if kMatFlagClearcoatTex)
    int32_t coatRoughTexId;    // 4B (-1 if unset; G channel)
    int32_t coatNormalTexId;   // 4B (-1 if unset)
    float coatNormalScale;     // 4B (1.0f default)
    int32_t transmissionTexId; // 4B (-1 if unset; R channel)
    int32_t sheenColorTexId;   // 4B (-1 if unset; RGB)
    int32_t sheenRoughTexId;   // 4B (-1 if unset; A or G channel)
    int32_t thicknessTexId;    // 4B (-1 if unset; G channel for Beer-Lambert / thin film)
    int32_t iridescenceTexId;  // 4B (-1 if unset; R channel)
    int32_t iridescenceThickTexId; // 4B (-1 if unset; G channel)
    int32_t anisotropyTexId;       // 4B (-1 if unset; KHR_materials_anisotropy RG=dir, B=strength)
    int32_t roughnessUTexId;       // 4B (-1 if unset; explicit U roughness map)
    int32_t roughnessVTexId;       // 4B (-1 if unset; explicit V roughness map)
    float anisotropyRotation;      // 4B (Tangent rotation in radians)
    float transmissionWeight;      // 4B (Continuous glTF/OpenPBR transmission weight [0..1])
    float subsurfaceWeight;   // 4B (Continuous subsurface / diffuse transmission weight [0..1])
    float specularTintFactor; // 4B (OpenPBR specular color tint / F82 weight [0..1], 1.0f default)
    float mixAmount;          // 4B (Blend weight for MaterialType::kMix [0..1])
    uint32_t mixMatId0;       // 4B (First child material for MaterialType::kMix)
    uint32_t mixMatId1;       // 4B (Second child material for MaterialType::kMix)
    int32_t mixAmountTexId;   // 4B (-1 if unset; R channel blend weight for kMix)
    uint32_t uvSetMask;       // 4B (Bitmask selecting UV1 per map slot when available)
    Vec3f emissionColor;      // 12B (Material-level emission color factor)
    float emissionScale;      // 4B (Scalar emission multiplier, 1.0f default)
    Vec3f hairSigmaA;         // 12B (Direct sigma_a or target color for kHair)
    uint32_t hairColorMode;   // 4B (0=Chiang melanin, 1=direct sigma_a, 2=color inv, 3=PBRT eu/ph)
    float hairCuticleAngle;   // 4B (Cuticle tilt alpha in degrees, default 2.0f)
    float hairMedullaWeight;  // 4B (Medulla scattering blend weight [0..1], default 0.0f)
    float hairMedullaRadius;  // 4B (Inner medulla radius fraction [0..0.95], default 0.5f)
    float hairDualScatter;    // 4B (Dual Scattering multi-fiber lobe weight [0..1], default 0.0f)
    uint32_t sssMode;         // 4B (0=RW+Dwivedi, 1=RW standard, 2=Burley Normalized Diffusion)
    int32_t sssMfpTexId;      // 4B (-1 if unset; RGB/scalar texture modulating sssMeanFreePath)
    float sssScale;           // 4B (Physical multiplier on sssMeanFreePath, default 1.0f)
    float sssDwivediWeight;   // 4B (Dwivedi MIS blend weight [0..1] when sssMode==0, default 0.5f)
    int32_t insideMediumId;   // 4B (-1 if unset; mesh-bounded interior medium)
    int32_t outsideMediumId;  // 4B (-1 if unset; exterior medium on back-face exit)
    int32_t occlusionTexId = -1;
    float occlusionStrength = 1.0f;
    int32_t specularFactorTexId = -1;
    float iridescenceThicknessMinNm = 0.0f;
    Vec3f diffuseTransmissionColor{1.0f};
    float diffuseTransmissionWeight = 0.0f;
    int32_t diffuseTransmissionTexId = -1;
    int32_t diffuseTransmissionColorTexId = -1;
    uint32_t padExt0 = 0u;
    uint32_t padExt1 = 0u;
    uint32_t padExt2 = 0u;
    uint32_t padExt3 = 0u;
};
static_assert(sizeof(GpuMaterialExt) == 240, "GpuMaterialExt must be 240 bytes");
static_assert(alignof(GpuMaterialExt) == 16, "GpuMaterialExt must be 16-byte aligned");

PBRT_HD void InitDefaultMaterialExt(GpuMaterialExt* ext) {
    ext->coatColor = Vec3f(1.0f);
    ext->coatIor = 1.5f;
    ext->coatAnisotropy = 0.0f;
    ext->coatDarkening = 1.0f;
    ext->coatTexId = -1;
    ext->coatRoughTexId = -1;
    ext->coatNormalTexId = -1;
    ext->coatNormalScale = 1.0f;
    ext->transmissionTexId = -1;
    ext->sheenColorTexId = -1;
    ext->sheenRoughTexId = -1;
    ext->thicknessTexId = -1;
    ext->iridescenceTexId = -1;
    ext->iridescenceThickTexId = -1;
    ext->anisotropyTexId = -1;
    ext->roughnessUTexId = -1;
    ext->roughnessVTexId = -1;
    ext->anisotropyRotation = 0.0f;
    ext->transmissionWeight = 0.0f;
    ext->subsurfaceWeight = 0.0f;
    ext->specularTintFactor = 1.0f;
    ext->mixAmount = 0.5f;
    ext->mixMatId0 = 0u;
    ext->mixMatId1 = 0u;
    ext->mixAmountTexId = -1;
    ext->uvSetMask = 0u;
    ext->emissionColor = Vec3f(0.0f);
    ext->emissionScale = 1.0f;
    ext->hairSigmaA = Vec3f(0.0f);
    ext->hairColorMode = 0u;
    ext->hairCuticleAngle = 2.0f;
    ext->hairMedullaWeight = 0.0f;
    ext->hairMedullaRadius = 0.5f;
    ext->hairDualScatter = 0.0f;
    ext->sssMode = 0u;
    ext->sssMfpTexId = -1;
    ext->sssScale = 1.0f;
    ext->sssDwivediWeight = 0.5f;
    ext->insideMediumId = -1;
    ext->outsideMediumId = -1;
    ext->occlusionTexId = -1;
    ext->occlusionStrength = 1.0f;
    ext->specularFactorTexId = -1;
    ext->iridescenceThicknessMinNm = 0.0f;
    ext->diffuseTransmissionColor = Vec3f(1.0f);
    ext->diffuseTransmissionWeight = 0.0f;
    ext->diffuseTransmissionTexId = -1;
    ext->diffuseTransmissionColorTexId = -1;
    ext->padExt0 = 0u;
    ext->padExt1 = 0u;
    ext->padExt2 = 0u;
    ext->padExt3 = 0u;
}

PBRT_HD bool MaterialExtHasNonDefault(const GpuMaterialExt& ext) {
    return ext.coatColor.x != 1.0f || ext.coatColor.y != 1.0f || ext.coatColor.z != 1.0f ||
           ext.coatIor != 1.5f || ext.coatAnisotropy != 0.0f || ext.coatDarkening != 1.0f ||
           ext.coatTexId >= 0 || ext.coatRoughTexId >= 0 || ext.coatNormalTexId >= 0 ||
           ext.coatNormalScale != 1.0f || ext.transmissionTexId >= 0 || ext.sheenColorTexId >= 0 ||
           ext.sheenRoughTexId >= 0 || ext.thicknessTexId >= 0 || ext.iridescenceTexId >= 0 ||
           ext.iridescenceThickTexId >= 0 || ext.anisotropyTexId >= 0 || ext.roughnessUTexId >= 0 ||
           ext.roughnessVTexId >= 0 || ext.anisotropyRotation != 0.0f ||
           ext.transmissionWeight > 0.0f || ext.subsurfaceWeight > 0.0f ||
           ext.specularTintFactor != 1.0f || ext.mixAmountTexId >= 0 || ext.uvSetMask != 0u ||
           ext.emissionScale != 1.0f || ext.emissionColor.x != 0.0f ||
           ext.emissionColor.y != 0.0f || ext.emissionColor.z != 0.0f || ext.hairSigmaA.x != 0.0f ||
           ext.hairSigmaA.y != 0.0f || ext.hairSigmaA.z != 0.0f || ext.hairColorMode != 0u ||
           ext.hairCuticleAngle != 2.0f || ext.hairMedullaWeight != 0.0f ||
           ext.hairMedullaRadius != 0.5f || ext.hairDualScatter != 0.0f || ext.sssMode != 0u ||
           ext.sssMfpTexId >= 0 || ext.sssScale != 1.0f || ext.sssDwivediWeight != 0.5f ||
           ext.insideMediumId >= 0 || ext.outsideMediumId >= 0 || ext.occlusionTexId >= 0 ||
           ext.occlusionStrength != 1.0f || ext.specularFactorTexId >= 0 ||
           ext.iridescenceThicknessMinNm != 0.0f || ext.diffuseTransmissionColor.x != 1.0f ||
           ext.diffuseTransmissionColor.y != 1.0f || ext.diffuseTransmissionColor.z != 1.0f ||
           ext.diffuseTransmissionWeight > 0.0f || ext.diffuseTransmissionTexId >= 0 ||
           ext.diffuseTransmissionColorTexId >= 0;
}

PBRT_HD const GpuMaterialExt* LookupMaterialExtPtr(const GpuMaterialExt* materialExt,
                                                   uint32_t matFlags, uint32_t matId) {
    return (materialExt != nullptr && (matFlags & kMatFlagHasExt) != 0u) ? &materialExt[matId]
                                                                         : nullptr;
}

PBRT_HD int32_t ResolveCoatTexId(const GpuMaterial& mat, const GpuMaterialExt* ext) {
    if (ext != nullptr && ext->coatTexId >= 0) return ext->coatTexId;
    return ((mat.flags & kMatFlagClearcoatTex) != 0u) ? mat.extraTexId : -1;
}

PBRT_HD int32_t ResolveSheenColorTexId(const GpuMaterial& mat, const GpuMaterialExt* ext) {
    if (ext != nullptr && ext->sheenColorTexId >= 0) return ext->sheenColorTexId;
    return ((mat.flags & kMatFlagSheenTex) != 0u) ? mat.extraTexId : -1;
}

PBRT_HD int32_t ResolveTransmissionTexId(const GpuMaterial& mat, const GpuMaterialExt* ext) {
    if (ext != nullptr && ext->transmissionTexId >= 0) return ext->transmissionTexId;
    return ((mat.flags & kMatFlagTransmissionTex) != 0u) ? mat.extraTexId : -1;
}

PBRT_HD int32_t ResolveIridescenceTexId(const GpuMaterial& mat, const GpuMaterialExt* ext) {
    if (ext != nullptr && ext->iridescenceTexId >= 0) return ext->iridescenceTexId;
    return ((mat.flags & kMatFlagIridescenceTex) != 0u) ? mat.extraTexId : -1;
}

PBRT_HD bool MaterialHasAnySurfaceTexture(const GpuMaterial& mat) {
    return (mat.albedoTexId >= 0) || (mat.normalTexId >= 0) || (mat.bumpTexId >= 0) ||
           (mat.roughMetalTexId >= 0) || (mat.specularTexId >= 0) || (mat.extraTexId >= 0) ||
           (mat.emissiveTexId >= 0) || ((mat.flags & kMatFlagHasExt) != 0u) ||
           ((mat.flags & kMatFlagProcedural) != 0u);
}

struct BSDFSample {
    Vec3f wiLocal;
    Vec3f f;
    float pdf = 0.0f;
    bool isDelta = false;
    bool isTransmission = false;
    bool isDiffuse = false;
    bool valid = false;
};

inline MaterialCategory CategoryForType(MaterialType t) {
    switch (t) {
    case MaterialType::kMatte:
    case MaterialType::kTranslucent:
        return MaterialCategory::kMatte;
    case MaterialType::kMirror:
    case MaterialType::kGlass:
        return MaterialCategory::kGlassMirror;
    case MaterialType::kSubsurface:
    case MaterialType::kHair:
    case MaterialType::kLayered:
    case MaterialType::kMix:
    case MaterialType::kInterface:
        return MaterialCategory::kSpecial;
    case MaterialType::kMetal:
    case MaterialType::kPlastic:
    case MaterialType::kPrincipled:
    case MaterialType::kSubstrate:
    default:
        return MaterialCategory::kGlossy;
    }
}

PBRT_HD void InitDefaultMaterialFields(GpuMaterial* m) {
    m->eta = 1.5f;
    m->albedoTexId = -1;
    m->roughMetalTexId = -1;
    m->specularTexId = -1;
    m->bumpTexId = -1;
    m->normalTexId = -1;
    m->normalScale = 1.0f;
    m->emissiveTexId = -1;
    m->alphaCutoff = 0.5f;
    m->attenuationSigma = Vec3f(0.0f);
    m->opacity = 1.0f;
    m->clearcoat = 0.0f;
    m->clearcoatRoughness = 0.0f;
    m->specularFactor = 1.0f;
    m->extraTexId = -1;
    m->sheenColor = Vec3f(0.0f);
    m->sheenRoughness = 0.5f;
    m->iridescence = 0.0f;
    m->iridescenceIor = 1.3f;
    m->iridescenceThicknessNm = 350.0f;
    m->dispersionAbbe = 0.0f;
    m->sssMeanFreePath = Vec3f(0.05f);
    m->sssAnisotropy = 0.0f;
    m->hairMelanin = 0.3f;
    m->hairMelaninRedness = 0.5f;
    m->hairLongRough = 0.3f;
    m->hairAziRough = 0.3f;
    m->dielectricPriority = 10u;
    m->layerBottomMatId = 0xFFFFFFFFu;
    m->layerThickness = 0.1f;
    m->proceduralNodeIdx = -1;
}

PBRT_HD Vec3f DecodeTangentNormalTexel(float4 nTex, bool twoChannel, bool signedNormal,
                                       float normalScale) {
    float nx = signedNormal ? nTex.x : (nTex.x * 2.0f - 1.0f);
    float ny = signedNormal ? nTex.y : (nTex.y * 2.0f - 1.0f);
    float nz = (signedNormal || twoChannel || (nTex.z <= 0.0f))
                   ? sqrtf(fmaxf(0.0f, 1.0f - nx * nx - ny * ny))
                   : (nTex.z * 2.0f - 1.0f);
    Vec3f n(nx * normalScale, ny * normalScale, nz);
    return (LengthSquared(n) > 1e-8f) ? Normalize(n) : Vec3f(0.0f, 0.0f, 1.0f);
}

PBRT_HD GpuMaterial MakeMatteMaterial(const Vec3f& albedo, float roughness = 0.0f) {
    GpuMaterial m{};
    InitDefaultMaterialFields(&m);
    m.albedo = albedo;
    m.type = static_cast<uint32_t>(MaterialType::kMatte);
    m.category = static_cast<uint32_t>(MaterialCategory::kMatte);
    m.roughness = roughness;
    m.roughnessV = roughness;
    return m;
}

inline GpuMaterial MakeTranslucentMaterial(const Vec3f& reflectColor, const Vec3f& transmitColor) {
    GpuMaterial m{};
    InitDefaultMaterialFields(&m);
    m.albedo = reflectColor;
    m.k = transmitColor;
    m.type = static_cast<uint32_t>(MaterialType::kTranslucent);
    m.category = static_cast<uint32_t>(MaterialCategory::kMatte);
    return m;
}

inline GpuMaterial MakeMirrorMaterial(const Vec3f& reflectance) {
    GpuMaterial m{};
    InitDefaultMaterialFields(&m);
    m.albedo = reflectance;
    m.specular = reflectance;
    m.type = static_cast<uint32_t>(MaterialType::kMirror);
    m.category = static_cast<uint32_t>(MaterialCategory::kGlassMirror);
    m.roughness = 0.0f;
    m.roughnessV = 0.0f;
    return m;
}

inline GpuMaterial MakeGlassMaterial(const Vec3f& transmittance, float eta = 1.5f,
                                     float roughness = 0.0f) {
    GpuMaterial m{};
    InitDefaultMaterialFields(&m);
    m.albedo = transmittance;
    m.specular = Vec3f(1.0f);
    m.type = static_cast<uint32_t>(MaterialType::kGlass);
    m.category = static_cast<uint32_t>(MaterialCategory::kGlassMirror);
    m.roughness = roughness;
    m.roughnessV = roughness;
    m.eta = eta;
    return m;
}

inline GpuMaterial MakeGlassMaterial(const Vec3f& kr, const Vec3f& kt, float eta, float roughnessU,
                                     float roughnessV = -1.0f) {
    GpuMaterial m{};
    InitDefaultMaterialFields(&m);
    m.albedo = kt;
    m.specular = kr;
    m.type = static_cast<uint32_t>(MaterialType::kGlass);
    m.category = static_cast<uint32_t>(MaterialCategory::kGlassMirror);
    m.roughness = roughnessU;
    m.roughnessV = (roughnessV < 0.0f) ? roughnessU : roughnessV;
    m.eta = eta;
    return m;
}

inline GpuMaterial MakeMetalMaterial(const Vec3f& eta, const Vec3f& k, float roughness,
                                     float roughnessV = -1.0f) {
    GpuMaterial m{};
    InitDefaultMaterialFields(&m);
    // Approximate diffuse albedo AOV for OIDN from normal-incidence conductor Fresnel
    Vec3f num = (eta - Vec3f(1.0f)) * (eta - Vec3f(1.0f)) + k * k;
    Vec3f den = (eta + Vec3f(1.0f)) * (eta + Vec3f(1.0f)) + k * k;
    m.albedo = num / den;
    m.specular = eta;
    m.k = k;
    m.type = static_cast<uint32_t>(MaterialType::kMetal);
    m.category = static_cast<uint32_t>(MaterialCategory::kGlossy);
    m.roughness = roughness;
    m.roughnessV = (roughnessV < 0.0f) ? roughness : roughnessV;
    return m;
}

inline GpuMaterial MakePlasticMaterial(const Vec3f& kd, const Vec3f& ks, float roughness,
                                       float eta = 1.5f, float roughnessV = -1.0f) {
    GpuMaterial m{};
    InitDefaultMaterialFields(&m);
    m.albedo = kd;
    m.specular = ks;
    m.type = static_cast<uint32_t>(MaterialType::kPlastic);
    m.category = static_cast<uint32_t>(MaterialCategory::kGlossy);
    m.roughness = roughness;
    m.roughnessV = (roughnessV < 0.0f) ? roughness : roughnessV;
    m.eta = eta;
    return m;
}

inline GpuMaterial MakeSubstrateMaterial(const Vec3f& kd, const Vec3f& ks, float roughnessU,
                                         float roughnessV = -1.0f) {
    GpuMaterial m{};
    InitDefaultMaterialFields(&m);
    m.albedo = kd;
    m.specular = ks;
    m.type = static_cast<uint32_t>(MaterialType::kSubstrate);
    m.category = static_cast<uint32_t>(MaterialCategory::kGlossy);
    m.roughness = roughnessU;
    m.roughnessV = (roughnessV < 0.0f) ? roughnessU : roughnessV;
    return m;
}

inline GpuMaterial MakePrincipledMaterial(const Vec3f& baseColor, float metallic, float roughness,
                                          float eta = 1.5f, float roughnessV = -1.0f) {
    GpuMaterial m{};
    InitDefaultMaterialFields(&m);
    m.albedo = baseColor;
    m.specular = Vec3f(1.0f);
    m.type = static_cast<uint32_t>(MaterialType::kPrincipled);
    m.category = static_cast<uint32_t>(MaterialCategory::kGlossy);
    m.roughness = roughness;
    m.roughnessV = (roughnessV < 0.0f) ? roughness : roughnessV;
    m.metallic = metallic;
    m.eta = eta;
    return m;
}

inline GpuMaterial MakeSubsurfaceMaterial(const Vec3f& albedo, const Vec3f& meanFreePath,
                                          float eta = 1.35f, float g = 0.0f) {
    GpuMaterial m{};
    InitDefaultMaterialFields(&m);
    m.albedo = albedo;
    m.sssMeanFreePath = meanFreePath;
    m.sssAnisotropy = g;
    m.eta = eta;
    m.type = static_cast<uint32_t>(MaterialType::kSubsurface);
    m.category = static_cast<uint32_t>(MaterialCategory::kSpecial);
    return m;
}

inline GpuMaterial MakeHairMaterial(float melanin, float melaninRedness = 0.5f,
                                    float longRough = 0.25f, float aziRough = 0.25f,
                                    float eta = 1.55f) {
    GpuMaterial m{};
    InitDefaultMaterialFields(&m);
    m.hairMelanin = melanin;
    m.hairMelaninRedness = melaninRedness;
    m.hairLongRough = longRough;
    m.hairAziRough = aziRough;
    m.eta = eta;
    // Approximate hair base albedo for AOVs
    float e = expf(-melanin * 0.8f);
    m.albedo = Vec3f(e, e * 0.72f, e * 0.48f);
    m.type = static_cast<uint32_t>(MaterialType::kHair);
    m.category = static_cast<uint32_t>(MaterialCategory::kSpecial);
    return m;
}

inline GpuMaterial MakeLayeredMaterial(uint32_t bottomMatId, float coatEta = 1.5f,
                                       float coatRoughness = 0.05f, float thickness = 0.1f,
                                       const Vec3f& coatSigma = Vec3f(0.0f)) {
    GpuMaterial m{};
    InitDefaultMaterialFields(&m);
    m.albedo = Vec3f(0.8f);
    m.eta = coatEta;
    m.roughness = coatRoughness;
    m.roughnessV = coatRoughness;
    m.layerBottomMatId = bottomMatId;
    m.layerThickness = thickness;
    m.attenuationSigma = coatSigma;
    m.type = static_cast<uint32_t>(MaterialType::kLayered);
    m.category = static_cast<uint32_t>(MaterialCategory::kSpecial);
    return m;
}

inline GpuMaterial MakeMixMaterial(const Vec3f& approxAlbedo = Vec3f(0.5f)) {
    GpuMaterial m{};
    InitDefaultMaterialFields(&m);
    m.albedo = approxAlbedo;
    m.type = static_cast<uint32_t>(MaterialType::kMix);
    m.category = static_cast<uint32_t>(MaterialCategory::kSpecial);
    m.flags |= kMatFlagHasExt;
    return m;
}

inline GpuMaterial MakeInterfaceMaterial(uint32_t priority = 10u) {
    GpuMaterial m{};
    InitDefaultMaterialFields(&m);
    m.albedo = Vec3f(1.0f);
    m.eta = 1.0f;
    m.dielectricPriority = priority;
    m.type = static_cast<uint32_t>(MaterialType::kInterface);
    m.category = static_cast<uint32_t>(MaterialCategory::kSpecial);
    return m;
}

} // namespace pbrt
