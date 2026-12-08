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
    int32_t proceduralNodeIdx;    // 4B (Phase 6 procedural node index; -1 = none)
};
static_assert(sizeof(GpuMaterial) == 208, "GpuMaterial must be 208 bytes");
static_assert(alignof(GpuMaterial) == 16, "GpuMaterial must be 16-byte aligned");

struct BSDFSample {
    Vec3f wiLocal;
    Vec3f f;
    float pdf = 0.0f;
    bool isDelta = false;
    bool isTransmission = false;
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

} // namespace pbrt
