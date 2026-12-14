#pragma once

#include "materials/bsdf_eval.cuh"
#include "materials/hair_bsdf.cuh"
#include "materials/layered_bsdf.cuh"
#include "materials/material.cuh"
#include "materials/medium_stack.cuh"
#include "spectral/spectral_eval.cuh"
#include "spectral/spectrum.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace pbrt {

PBRT_HD GpuMaterialSpectral LookupMaterialSpectral(const DeviceSceneView& scene, uint32_t matId) {
    if (scene.materialSpectral != nullptr && matId < scene.materialSpectralCount) {
        return scene.materialSpectral[matId];
    }
    return GpuMaterialSpectral{};
}

struct SpectralBsdfEval {
    float4 f4;
    float pdf;
};

struct DeltaWeightResult {
    float4 w4;
    bool termSec;
};

inline constexpr uint64_t kAirSpectralMediumIds = 0xFFFFFFFFFFFFFFFFull;

PBRT_HD uint64_t PackSpectralMediumIds(uint32_t etaIMatId, uint32_t etaTMatId = kAirMediumEntry) {
    return static_cast<uint64_t>(etaIMatId) | (static_cast<uint64_t>(etaTMatId) << 32ull);
}

PBRT_HD uint32_t UnpackSpectralEtaIMatId(uint64_t packed) {
    return static_cast<uint32_t>(packed & 0xFFFFFFFFull);
}

PBRT_HD uint32_t UnpackSpectralEtaTMatId(uint64_t packed) {
    return static_cast<uint32_t>(packed >> 32ull);
}

PBRT_HD_NOINLINE float4 EvalThinFilmMetalSpectral4(const DeviceSceneView& scene,
                                                   uint32_t topMedMatId, float cosTheta1,
                                                   float filmIor, float thicknessNm, float4 eta3,
                                                   float4 k3, float4 lam4, bool secondaryTerminated,
                                                   float eta1Override = -1.0f) {
    float4 out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    auto evalLane = [&](float lam, float e3, float kk) -> float {
        float eta1 =
            (eta1Override > 0.0f)
                ? eta1Override
                : ResolveIncidentEtaSpectralFromTopMatId(
                      topMedMatId, scene.materials, scene.spectralCurves, scene.spectralCurveCount,
                      scene.spdSamples, scene.materialSpectral, scene.materialSpectralCount, lam);
        return EvalThinFilmAirySpectralImpl(cosTheta1, eta1, filmIor, e3, kk, thicknessNm, lam);
    };
    out.x = evalLane(lam4.x, eta3.x, k3.x);
    if (!secondaryTerminated) {
        out.y = evalLane(lam4.y, eta3.y, k3.y);
        out.z = evalLane(lam4.z, eta3.z, k3.z);
        out.w = evalLane(lam4.w, eta3.w, k3.w);
    }
    return out;
}

PBRT_HD_NOINLINE float4 EvalThinFilmDielectricSpectral4(const DeviceSceneView& scene,
                                                        uint32_t topMedMatId, float cosTheta1,
                                                        float filmIor, float thicknessNm,
                                                        float eta3, float4 lam4,
                                                        bool secondaryTerminated,
                                                        float eta1Override = -1.0f) {
    float4 out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    auto evalLane = [&](float lam) -> float {
        float eta1 =
            (eta1Override > 0.0f)
                ? eta1Override
                : ResolveIncidentEtaSpectralFromTopMatId(
                      topMedMatId, scene.materials, scene.spectralCurves, scene.spectralCurveCount,
                      scene.spdSamples, scene.materialSpectral, scene.materialSpectralCount, lam);
        return EvalThinFilmAirySpectralImpl(cosTheta1, eta1, filmIor, eta3, 0.0f, thicknessNm, lam);
    };
    out.x = evalLane(lam4.x);
    if (!secondaryTerminated) {
        out.y = evalLane(lam4.y);
        out.z = evalLane(lam4.z);
        out.w = evalLane(lam4.w);
    }
    return out;
}

PBRT_HD_NOINLINE float4 EvalThinFilmPrincipledSpectral4(
    const DeviceSceneView& scene, uint32_t topMedMatId, float cosTheta1, float filmIor,
    float thicknessNm, float baseIor, float metallic, float4 baseAlb4, float4 lam4,
    bool secondaryTerminated, float eta1Override = -1.0f) {
    float4 out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m = Clamp(metallic, 0.0f, 1.0f);
    auto evalLane = [&](float lam, float albVal) -> float {
        float eta1 =
            (eta1Override > 0.0f)
                ? eta1Override
                : ResolveIncidentEtaSpectralFromTopMatId(
                      topMedMatId, scene.materials, scene.spectralCurves, scene.spectralCurveCount,
                      scene.spdSamples, scene.materialSpectral, scene.materialSpectralCount, lam);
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
    out.x = evalLane(lam4.x, baseAlb4.x);
    if (!secondaryTerminated) {
        out.y = evalLane(lam4.y, baseAlb4.y);
        out.z = evalLane(lam4.z, baseAlb4.z);
        out.w = evalLane(lam4.w, baseAlb4.w);
    }
    return out;
}

PBRT_HD_NOINLINE float ResolveIncidentEtaSpectralDev(const DeviceSceneView& scene,
                                                     uint32_t topMedMatId, float lambda) {
    return ResolveIncidentEtaSpectralFromTopMatId(
        topMedMatId, scene.materials, scene.spectralCurves, scene.spectralCurveCount,
        scene.spdSamples, scene.materialSpectral, scene.materialSpectralCount, lambda);
}

struct SpectralMattePolicy {
    using Color = float4;
    const DeviceSceneView& scene;
    const GpuMaterial& mat;
    uint32_t matId;
    const SampledWavelengths& sw;
    uint32_t topMedMatId;
    float eta1Override;

    PBRT_HD float4 Albedo() const {
        GpuMaterialSpectral ms = LookupMaterialSpectral(scene, matId);
        return EvalRgbOrSpd4Sw(scene, mat.albedo, ms.albedoSpdId, sw);
    }
    PBRT_HD float4 TransmittanceK() const { return EvalRgbOrSpd4Sw(scene, mat.k, -1, sw); }
    PBRT_HD float4 Specular() const { return EvalRgbOrSpd4Sw(scene, mat.specular, -1, sw); }
    PBRT_HD float Eta1() const {
        if (eta1Override > 0.0f) return eta1Override;
        return (topMedMatId == kAirMediumEntry)
                   ? 1.0f
                   : ResolveIncidentEtaSpectralDev(scene, topMedMatId, sw.lambda[0]);
    }
    PBRT_HD float4 Finalize(float4 c) const {
        return sw.secondaryTerminated ? TerminateSecondary4(c) : c;
    }
};

PBRT_HD float4 EvalMatteBsdfSpectral4(const DeviceSceneView& scene, const GpuMaterial& mat,
                                      uint32_t matId, const Vec3f& woLocal, const Vec3f& wiLocal,
                                      const SampledWavelengths& sw, float* outPdf,
                                      uint32_t topMedMatId = kAirMediumEntry,
                                      float eta1Override = -1.0f) {
    SpectralMattePolicy policy{scene, mat, matId, sw, topMedMatId, eta1Override};
    return EvalMatteBSDFCore(mat, woLocal, wiLocal, policy, outPdf);
}

struct SpectralSheenCoatPolicy {
    using Color = float4;
    const DeviceSceneView& scene;
    const SampledWavelengths& sw;

    PBRT_HD float4 SheenColor(const Vec3f& c) const { return EvalRgbOrSpd4Sw(scene, c, -1, sw); }
    PBRT_HD float4 CoatColor(const Vec3f& c) const { return EvalRgbOrSpd4Sw(scene, c, -1, sw); }
    PBRT_HD float4 Finalize(float4 c) const {
        return sw.secondaryTerminated ? TerminateSecondary4(c) : c;
    }
};

PBRT_HD_NOINLINE SpectralBsdfEval ApplyPrincipledSheenAndCoatSpectral4(
    const DeviceSceneView& scene, const GpuMaterial& mat, const GpuMaterialExt* matExt,
    float4 baseBrdfIn, float basePdfIn, Vec3f wo, Vec3f wi, float encodedHeroLambda) {
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(encodedHeroLambda, &sw);
    SpectralSheenCoatPolicy scPolicy{scene, sw};
    SpectralBsdfEval res{make_float4(0.0f, 0.0f, 0.0f, 0.0f), 0.0f};
    res.f4 = ApplyPrincipledSheenAndCoatCore(Luminance(mat.albedo), mat.sheenColor,
                                             mat.sheenRoughness, mat.clearcoat,
                                             mat.clearcoatRoughness, matExt, scene.sheenLtcLut,
                                             baseBrdfIn, basePdfIn, wo, wi, scPolicy, &res.pdf);
    return res;
}

struct SpectralGlossyPolicy {
    using Color = float4;
    const DeviceSceneView& scene;
    const GpuMaterial& mat;
    GpuMaterialSpectral ms;
    const SampledWavelengths& sw;
    uint32_t topMedMatId;
    float eta1Override;

    PBRT_HD float Eta1() const {
        if (eta1Override > 0.0f) return eta1Override;
        return (topMedMatId == kAirMediumEntry)
                   ? 1.0f
                   : ResolveIncidentEtaSpectralDev(scene, topMedMatId, sw.lambda[0]);
    }
    PBRT_HD float4 Albedo() const { return EvalRgbOrSpd4Sw(scene, mat.albedo, ms.albedoSpdId, sw); }
    PBRT_HD float4 Specular() const { return EvalRgbOrSpd4Sw(scene, mat.specular, -1, sw); }
    PBRT_HD float4 ConductorEta() const {
        return EvalRgbOrSpd4Sw(scene, mat.specular, ms.etaSpdId, sw);
    }
    PBRT_HD float4 ConductorK() const { return EvalRgbOrSpd4Sw(scene, mat.k, ms.kSpdId, sw); }
    PBRT_HD float4 MetalThinFilm(float cosTheta, float, float4 etaC, float4 kC) const {
        float4 lam4 = make_float4(sw.lambda[0], sw.lambda[1], sw.lambda[2], sw.lambda[3]);
        return EvalThinFilmMetalSpectral4(scene, topMedMatId, cosTheta, mat.iridescenceIor,
                                          mat.iridescenceThicknessNm, etaC, kC, lam4,
                                          sw.secondaryTerminated, eta1Override);
    }
    PBRT_HD float4 DielectricThinFilm(float cosTheta, float) const {
        float4 lam4 = make_float4(sw.lambda[0], sw.lambda[1], sw.lambda[2], sw.lambda[3]);
        return EvalThinFilmDielectricSpectral4(scene, topMedMatId, cosTheta, mat.iridescenceIor,
                                               mat.iridescenceThicknessNm, mat.eta, lam4,
                                               sw.secondaryTerminated, eta1Override);
    }
    PBRT_HD float4 PrincipledThinFilm(float cosTheta, float, float m, float4 alb) const {
        float4 lam4 = make_float4(sw.lambda[0], sw.lambda[1], sw.lambda[2], sw.lambda[3]);
        return EvalThinFilmPrincipledSpectral4(scene, topMedMatId, cosTheta, mat.iridescenceIor,
                                               mat.iridescenceThicknessNm, mat.eta, m, alb, lam4,
                                               sw.secondaryTerminated, eta1Override);
    }
    PBRT_HD float4 ApplySheenAndCoat(const GpuMaterial& m, const GpuMaterialExt* matExt,
                                     const float* sheenLtcLut, float4 baseBrdf, float basePdf,
                                     const Vec3f& wo, const Vec3f& wi, float* pdfOut) const {
        (void)sheenLtcLut;
        float encLam = sw.secondaryTerminated ? -sw.lambda[0] : sw.lambda[0];
        SpectralBsdfEval r = ApplyPrincipledSheenAndCoatSpectral4(scene, m, matExt, baseBrdf,
                                                                  basePdf, wo, wi, encLam);
        *pdfOut = r.pdf;
        return r.f4;
    }
    PBRT_HD bool SecondaryTerminated() const { return sw.secondaryTerminated; }
    PBRT_HD float4 Finalize(float4 c) const {
        return sw.secondaryTerminated ? TerminateSecondary4(c) : c;
    }
};

PBRT_HD SpectralBsdfEval EvalGlossyBsdfSpectral4Core(
    const DeviceSceneView& scene, const GpuMaterial& mat, uint32_t matId, const Vec3f& woLocal,
    const Vec3f& wiLocal, float encodedHeroLambda, const GpuMaterialExt* matExtOverride,
    uint32_t topMedMatId, float diffSplitScale, float eta1Override) {
    SpectralBsdfEval res{make_float4(0.0f, 0.0f, 0.0f, 0.0f), 0.0f};
    if (!SameHemisphere(woLocal, wiLocal) || woLocal.z <= 0.0f || wiLocal.z <= 0.0f) {
        return res;
    }
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(encodedHeroLambda, &sw);
    GpuMaterialSpectral ms = LookupMaterialSpectral(scene, matId);
    const GpuMaterialExt* matExt =
        (matExtOverride != nullptr)
            ? matExtOverride
            : ((scene.materialExt != nullptr && (mat.flags & kMatFlagHasExt) != 0u)
                   ? &scene.materialExt[matId]
                   : nullptr);
    SpectralGlossyPolicy policy{scene, mat, ms, sw, topMedMatId, eta1Override};
    res.f4 = EvalGlossyBSDFCore(mat, woLocal, wiLocal, matExt, scene.sheenLtcLut, diffSplitScale,
                                policy, &res.pdf);
    return res;
}

PBRT_HD_NOINLINE SpectralBsdfEval EvalGlossyBsdfSpectral4Impl(
    const DeviceSceneView& scene, const GpuMaterial& mat, uint32_t matId, Vec3f woLocal,
    Vec3f wiLocal, float encodedHeroLambda, const GpuMaterialExt* matExtOverride,
    uint32_t topMedMatId, float diffSplitScale) {
    return EvalGlossyBsdfSpectral4Core(scene, mat, matId, woLocal, wiLocal, encodedHeroLambda,
                                       matExtOverride, topMedMatId, diffSplitScale, -1.0f);
}

PBRT_HD_NOINLINE SpectralBsdfEval EvalGlossyBsdfSpectral4WithEtaImpl(
    const DeviceSceneView& scene, const GpuMaterial& mat, uint32_t matId, Vec3f woLocal,
    Vec3f wiLocal, float encodedHeroLambda, const GpuMaterialExt* matExtOverride,
    uint32_t topMedMatId, float diffSplitScale, float eta1Override) {
    return EvalGlossyBsdfSpectral4Core(scene, mat, matId, woLocal, wiLocal, encodedHeroLambda,
                                       matExtOverride, topMedMatId, diffSplitScale, eta1Override);
}

PBRT_HD float4 EvalGlossyBsdfSpectral4(const DeviceSceneView& scene, const GpuMaterial& mat,
                                       uint32_t matId, const Vec3f& woLocal, const Vec3f& wiLocal,
                                       const SampledWavelengths& sw, float* outPdf,
                                       const GpuMaterialExt* matExtOverride = nullptr,
                                       float diffSplitScale = 1.0f,
                                       uint64_t packedMedIds = kAirSpectralMediumIds,
                                       float eta1Override = -1.0f) {
    float encLam = sw.secondaryTerminated ? -sw.lambda[0] : sw.lambda[0];
    uint32_t topMedMatId = UnpackSpectralEtaIMatId(packedMedIds);
    SpectralBsdfEval r =
        (eta1Override > 0.0f)
            ? EvalGlossyBsdfSpectral4WithEtaImpl(scene, mat, matId, woLocal, wiLocal, encLam,
                                                 matExtOverride, topMedMatId, diffSplitScale,
                                                 eta1Override)
            : EvalGlossyBsdfSpectral4Impl(scene, mat, matId, woLocal, wiLocal, encLam,
                                          matExtOverride, topMedMatId, diffSplitScale);
    if (outPdf != nullptr) *outPdf = r.pdf;
    return r.f4;
}

PBRT_HD void ResolveDispersiveGlassEtas(const DeviceSceneView& scene, const GpuMaterial& mat,
                                        uint32_t matId, float lam, bool thinWalled, bool entering,
                                        uint32_t etaIMatId, uint32_t etaTMatId, float* outEtaMat,
                                        float* outEtaI, float* outEtaT) {
    float ek = EvalDielectricEtaAtLambda(mat, scene.spectralCurves, scene.spectralCurveCount,
                                         scene.spdSamples, scene.materialSpectral,
                                         scene.materialSpectralCount, matId, lam);
    *outEtaMat = ek;
    if (thinWalled) {
        *outEtaI = ResolveIncidentEtaSpectralFromTopMatId(
            etaIMatId, scene.materials, scene.spectralCurves, scene.spectralCurveCount,
            scene.spdSamples, scene.materialSpectral, scene.materialSpectralCount, lam);
        *outEtaT = ek;
    } else if (scene.materials != nullptr &&
               (etaIMatId != kAirMediumEntry || etaTMatId != kAirMediumEntry)) {
        *outEtaI = ResolveIncidentEtaSpectralFromTopMatId(
            etaIMatId, scene.materials, scene.spectralCurves, scene.spectralCurveCount,
            scene.spdSamples, scene.materialSpectral, scene.materialSpectralCount, lam);
        *outEtaT = ResolveIncidentEtaSpectralFromTopMatId(
            etaTMatId, scene.materials, scene.spectralCurves, scene.spectralCurveCount,
            scene.spdSamples, scene.materialSpectral, scene.materialSpectralCount, lam);
    } else {
        *outEtaI = entering ? 1.0f : ek;
        *outEtaT = entering ? ek : 1.0f;
    }
}

PBRT_HD float EvalGlassThinFilmFresnelLane(float cosH, float etaI, float etaT, bool thinWalled,
                                           float irid, float iridIor, float iridThickNm,
                                           float lam) {
    float fDiel = FresnelDielectric(cosH, etaI, etaT);
    if (thinWalled && fDiel < 1.0f) fDiel = (2.0f * fDiel) / (1.0f + fDiel);
    if (irid <= 1e-4f) return fDiel;
    float fIrid = EvalThinFilmAirySpectral(cosH, etaI, iridIor, etaT, 0.0f, iridThickNm, lam);
    return Clamp(Lerp(irid, fDiel, fIrid), 0.0f, 1.0f);
}

PBRT_HD_NOINLINE SpectralBsdfEval EvalGlassMirrorThinFilmSpectral4Impl(
    const DeviceSceneView& scene, const GpuMaterial& mat, uint32_t matId, Vec3f woLocal,
    Vec3f wiLocal, float encodedHeroLambda, float etaI0, float etaT0, uint32_t etaIMatId) {
    SpectralBsdfEval res{make_float4(0.0f, 0.0f, 0.0f, 0.0f), 0.0f};
    GlassMicrofacetTerms t = EvalGlassMirrorMicrofacet(
        mat.roughness, mat.roughnessV, mat.eta, mat.flags, woLocal, wiLocal, etaI0, etaT0,
        scene.dielectricELut, scene.dielectricEAvgLut);
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(encodedHeroLambda, &sw);
    float4 F4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float pF = 0.0f;
    if (t.cosH > 1e-6f) {
        float irid = Clamp(mat.iridescence, 0.0f, 1.0f);
        auto evalLane = [&](int k, float lam) -> float {
            float eI = t.etaI;
            float eT = t.etaT;
            if (t.thinWalled && etaIMatId != kAirMediumEntry && (k > 0 || etaI0 <= 0.0f)) {
                eI = ResolveIncidentEtaSpectralDev(scene, etaIMatId, lam);
                eT = mat.eta;
            }
            if (k == 0) {
                Vec3f fvRgb =
                    EvalGlassThinFilmFresnel(t.cosH, eI, eT, t.thinWalled, mat.iridescence,
                                             mat.iridescenceIor, mat.iridescenceThicknessNm);
                pF = GlassThinFilmSampleProb(fvRgb);
            }
            return EvalGlassThinFilmFresnelLane(t.cosH, eI, eT, t.thinWalled, irid,
                                                mat.iridescenceIor, mat.iridescenceThicknessNm,
                                                lam);
        };
        float f0 = evalLane(0, sw.lambda[0]);
        F4 = sw.secondaryTerminated
                 ? make_float4(f0, 0.0f, 0.0f, 0.0f)
                 : make_float4(f0, evalLane(1, sw.lambda[1]), evalLane(2, sw.lambda[2]),
                               evalLane(3, sw.lambda[3]));
    }
    float pdf0 = 0.0f;
    float4 g4 = CombineGlassMicrofacet<float4>(t, F4, pF, &pdf0);
    res.pdf = pdf0;
    if (g4.x <= 0.0f && pdf0 <= 0.0f &&
        (sw.secondaryTerminated || (g4.y <= 0.0f && g4.z <= 0.0f && g4.w <= 0.0f))) {
        return res;
    }
    GpuMaterialSpectral ms = LookupMaterialSpectral(scene, matId);
    float4 col4 = t.reflect ? EvalRgbOrSpd4Sw(scene, mat.specular, -1, sw)
                            : EvalRgbOrSpd4Sw(scene, mat.albedo, ms.albedoSpdId, sw);
    res.f4 = sw.secondaryTerminated ? make_float4(col4.x * g4.x, 0.0f, 0.0f, 0.0f) : Mul4(col4, g4);
    return res;
}

PBRT_HD_NOINLINE float
EvalGlassMirrorDispersiveLane(const DeviceSceneView& scene, const GpuMaterial& mat, uint32_t matId,
                              Vec3f woLocal, Vec3f wiLocal, float lam, float etaI0, float etaT0,
                              uint64_t packedMedIds, bool entering, float* pdfOut) {
    bool thinWalled = (mat.flags & kMatFlagThinWalled) != 0u;
    float ek = mat.eta;
    float eI = 1.0f;
    float eT = ek;
    ResolveDispersiveGlassEtas(scene, mat, matId, lam, thinWalled, entering,
                               UnpackSpectralEtaIMatId(packedMedIds),
                               UnpackSpectralEtaTMatId(packedMedIds), &ek, &eI, &eT);
    if (etaI0 > 0.0f && etaT0 > 0.0f) {
        eI = etaI0;
        eT = etaT0;
    }
    GlassMicrofacetTerms t =
        EvalGlassMirrorMicrofacet(mat.roughness, mat.roughnessV, ek, mat.flags, woLocal, wiLocal,
                                  eI, eT, scene.dielectricELut, scene.dielectricEAvgLut);
    float fVal = 0.0f;
    float pF = 0.0f;
    if (t.cosH > 1e-6f) {
        float irid = Clamp(mat.iridescence, 0.0f, 1.0f);
        fVal = EvalGlassThinFilmFresnelLane(t.cosH, t.etaI, t.etaT, t.thinWalled, irid,
                                            mat.iridescenceIor, mat.iridescenceThicknessNm, lam);
        if (pdfOut != nullptr && irid > 1e-4f) {
            Vec3f fvRgb =
                EvalGlassThinFilmFresnel(t.cosH, t.etaI, t.etaT, t.thinWalled, mat.iridescence,
                                         mat.iridescenceIor, mat.iridescenceThicknessNm);
            pF = GlassThinFilmSampleProb(fvRgb);
        } else {
            pF = fVal;
        }
    }
    return CombineGlassMicrofacet<float>(t, fVal, pF, pdfOut);
}

PBRT_HD_NOINLINE SpectralBsdfEval EvalGlassMirrorBsdfSpectral4Impl(
    const DeviceSceneView& scene, const GpuMaterial& mat, uint32_t matId, Vec3f woLocal,
    Vec3f wiLocal, float encodedHeroLambda, float etaI0, float etaT0, uint64_t packedMedIds,
    bool entering) {
    SpectralBsdfEval res{make_float4(0.0f, 0.0f, 0.0f, 0.0f), 0.0f};
    if (mat.roughness < 0.005f && mat.roughnessV < 0.005f) {
        return res;
    }
    if (static_cast<MaterialType>(mat.type) == MaterialType::kMirror) {
        float pdf = 0.0f;
        float specScalar =
            EvalRoughMirrorGeom(mat.roughness, mat.roughnessV, woLocal, wiLocal, &pdf);
        if (pdf <= 1e-6f) return res;
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(encodedHeroLambda, &sw);
        float4 col4 = EvalRgbOrSpd4Sw(scene, mat.specular, -1, sw);
        res.f4 = Scale4(col4, specScalar);
        res.pdf = pdf;
        return res;
    }

    if (IsMaterialDispersive(mat, scene.materialSpectral, scene.materialSpectralCount, matId)) {
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(encodedHeroLambda, &sw);
        float pdf0 = 0.0f;
        float g0 = EvalGlassMirrorDispersiveLane(scene, mat, matId, woLocal, wiLocal, sw.lambda[0],
                                                 etaI0, etaT0, packedMedIds, entering, &pdf0);
        res.pdf = pdf0;
        GpuMaterialSpectral ms = LookupMaterialSpectral(scene, matId);
        float4 col4 = SameHemisphere(woLocal, wiLocal)
                          ? EvalRgbOrSpd4Sw(scene, mat.specular, -1, sw)
                          : EvalRgbOrSpd4Sw(scene, mat.albedo, ms.albedoSpdId, sw);
        if (sw.secondaryTerminated) {
            res.f4 = make_float4(col4.x * g0, 0.0f, 0.0f, 0.0f);
            return res;
        }
        float g1 = EvalGlassMirrorDispersiveLane(scene, mat, matId, woLocal, wiLocal, sw.lambda[1],
                                                 -1.0f, -1.0f, packedMedIds, entering, nullptr);
        float g2 = EvalGlassMirrorDispersiveLane(scene, mat, matId, woLocal, wiLocal, sw.lambda[2],
                                                 -1.0f, -1.0f, packedMedIds, entering, nullptr);
        float g3 = EvalGlassMirrorDispersiveLane(scene, mat, matId, woLocal, wiLocal, sw.lambda[3],
                                                 -1.0f, -1.0f, packedMedIds, entering, nullptr);
        res.f4 = make_float4(col4.x * g0, col4.y * g1, col4.z * g2, col4.w * g3);
        return res;
    }
    if (mat.iridescence > 1e-4f) {
        return EvalGlassMirrorThinFilmSpectral4Impl(scene, mat, matId, woLocal, wiLocal,
                                                    encodedHeroLambda, etaI0, etaT0,
                                                    UnpackSpectralEtaIMatId(packedMedIds));
    }

    float pdf0 = 0.0f;
    float g0 =
        EvalGlassMirrorGeom(mat.roughness, mat.roughnessV, mat.eta, mat.flags, woLocal, wiLocal,
                            &pdf0, etaI0, etaT0, scene.dielectricELut, scene.dielectricEAvgLut);
    res.pdf = pdf0;
    if (g0 <= 0.0f && pdf0 <= 0.0f) {
        return res;
    }
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(encodedHeroLambda, &sw);
    GpuMaterialSpectral ms = LookupMaterialSpectral(scene, matId);
    float4 col4 = SameHemisphere(woLocal, wiLocal)
                      ? EvalRgbOrSpd4Sw(scene, mat.specular, -1, sw)
                      : EvalRgbOrSpd4Sw(scene, mat.albedo, ms.albedoSpdId, sw);
    res.f4 = sw.secondaryTerminated ? make_float4(col4.x * g0, 0.0f, 0.0f, 0.0f) : Scale4(col4, g0);
    return res;
}

PBRT_HD float4 EvalGlassMirrorBsdfSpectral4(const DeviceSceneView& scene, const GpuMaterial& mat,
                                            uint32_t matId, const Vec3f& woLocal,
                                            const Vec3f& wiLocal, const SampledWavelengths& sw,
                                            float etaI0, float etaT0, uint64_t packedMedIds,
                                            bool entering, float* outPdf) {
    float encLam = sw.secondaryTerminated ? -sw.lambda[0] : sw.lambda[0];
    SpectralBsdfEval r = EvalGlassMirrorBsdfSpectral4Impl(
        scene, mat, matId, woLocal, wiLocal, encLam, etaI0, etaT0, packedMedIds, entering);
    if (outPdf != nullptr) *outPdf = r.pdf;
    return r.f4;
}

PBRT_HD float4 LiftSigmaASpectral4(const float* rgb2specLut, const Vec3f& sigmaA,
                                   const SampledWavelengths& sw) {
    if (sigmaA.x <= 1e-7f && sigmaA.y <= 1e-7f && sigmaA.z <= 1e-7f) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (rgb2specLut != nullptr) {
        Vec3f tUnit(expf(-fmaxf(0.0f, sigmaA.x)), expf(-fmaxf(0.0f, sigmaA.y)),
                    expf(-fmaxf(0.0f, sigmaA.z)));
        float4 t4 = EvalRgbSpectrum4(rgb2specLut, tUnit, sw.lambda);
        return make_float4(fmaxf(0.0f, -logf(fmaxf(1e-6f, t4.x))),
                           sw.secondaryTerminated ? 0.0f : fmaxf(0.0f, -logf(fmaxf(1e-6f, t4.y))),
                           sw.secondaryTerminated ? 0.0f : fmaxf(0.0f, -logf(fmaxf(1e-6f, t4.z))),
                           sw.secondaryTerminated ? 0.0f : fmaxf(0.0f, -logf(fmaxf(1e-6f, t4.w))));
    }
    float s = fmaxf(0.0f, Luminance(sigmaA));
    return sw.secondaryTerminated ? make_float4(s, 0.0f, 0.0f, 0.0f) : make_float4(s, s, s, s);
}

PBRT_HD_NOINLINE SpectralBsdfEval EvalHairBsdfSpectral4Impl(const float* rgb2specLut,
                                                            const GpuMaterial& mat,
                                                            const GpuMaterialExt* matExt,
                                                            Vec3f woLocal, Vec3f wiLocal,
                                                            float hairH, float encodedHeroLambda) {
    SpectralBsdfEval res{make_float4(0.0f, 0.0f, 0.0f, 0.0f), 0.0f};
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(encodedHeroLambda, &sw);

    float sinThetaO = Clamp(woLocal.x, -0.9999f, 0.9999f);
    float cosThetaO = sqrtf(fmaxf(1e-6f, 1.0f - sinThetaO * sinThetaO));
    float sinThetaI = Clamp(wiLocal.x, -0.9999f, 0.9999f);
    float cosThetaI = sqrtf(fmaxf(1e-6f, 1.0f - sinThetaI * sinThetaI));

    float phiO = atan2f(woLocal.y, woLocal.z);
    float phiI = atan2f(wiLocal.y, wiLocal.z);
    float phi = HairWrapAnglePi(phiI - phiO);

    HairScatteringSetup st{};
    ComputeHairScatteringSetup(mat, matExt, sinThetaO, cosThetaO, hairH, &st);

    Vec3f sigmaA0 = ResolveHairSigmaA(mat, matExt);
    Vec3f apRgb[4];
    ComputeHairApRGB(st, sigmaA0, apRgb);

    float mp[4];
    float np[4];
    ComputeHairMpNp(st, sinThetaO, cosThetaO, sinThetaI, cosThetaI, phi, mp, np);

    float w[4];
    ComputeHairLobeWeights(apRgb, w);
    float pdf =
        w[0] * mp[0] * np[0] + w[1] * mp[1] * np[1] + w[2] * mp[2] * np[2] + w[3] * mp[3] * np[3];
    res.pdf = pdf;
    if (pdf <= 0.0f) return res;

    float4 sig4 = LiftSigmaASpectral4(rgb2specLut, sigmaA0, sw);

    float invAbsCosI = 1.0f / fmaxf(1e-5f, fabsf(wiLocal.z));
    auto evalLane = [&](float sig) -> float {
        float ap[4];
        ComputeHairApScalar(st, sig, ap);
        float fSum = ap[0] * (mp[0] * np[0]) + ap[1] * (mp[1] * np[1]) + ap[2] * (mp[2] * np[2]) +
                     ap[3] * (mp[3] * np[3]);
        return fSum * invAbsCosI;
    };

    float f0 = evalLane(sig4.x);
    if (sw.secondaryTerminated) {
        res.f4 = make_float4(f0, 0.0f, 0.0f, 0.0f);
        return res;
    }
    res.f4 = make_float4(f0, evalLane(sig4.y), evalLane(sig4.z), evalLane(sig4.w));
    return res;
}

struct SpectralLayeredSample {
    BSDFSample bs;
    float4 w4;
};

struct LayeredSpecCall {
    const DeviceSceneView* scene = nullptr;
    const GpuMaterial* topMat = nullptr;
    uint32_t topMatId = 0u;
    const GpuMaterial* botMatOverride = nullptr;
    uint32_t botIdOverride = 0xFFFFFFFFu;
    const GpuMaterialExt* botExtOverride = nullptr;
    float encodedHeroLambda = 0.0f;
    uint32_t layerSeed = 0u;
    uint32_t topMedMatId = kAirMediumEntry;
    int nSamples = kDefaultLayeredSamples;
    int maxDepth = kDefaultLayeredMaxDepth;
};

PBRT_HD_NOINLINE SpectralBsdfEval EvalLayeredBsdfSpectral4Impl(const LayeredSpecCall* call,
                                                               Vec3f woLocal, Vec3f wiLocal);

PBRT_HD const GpuMaterial* ResolveSpectralLayeredBottom(const DeviceSceneView& scene,
                                                        const GpuMaterial& topMat,
                                                        uint32_t topMatId,
                                                        const GpuMaterial* botMatOverride,
                                                        uint32_t botIdOverride, uint32_t* outBotId,
                                                        GpuMaterial* fallbackStorage) {
    uint32_t botId = (botIdOverride != 0xFFFFFFFFu)
                         ? botIdOverride
                         : ((scene.materials != nullptr && topMat.layerBottomMatId != 0xFFFFFFFFu)
                                ? topMat.layerBottomMatId
                                : topMatId);
    *outBotId = botId;
    const GpuMaterial* botPtr = botMatOverride;
    if (botPtr == nullptr) {
        if (scene.materials != nullptr && topMat.layerBottomMatId != 0xFFFFFFFFu) {
            botPtr = &scene.materials[botId];
        } else {
            *fallbackStorage = MakeMatteMaterial(topMat.albedo);
            botPtr = fallbackStorage;
        }
    }
    if (static_cast<MaterialType>(botPtr->type) == MaterialType::kLayered) {
        botPtr = ResolveLayeredInnerBottomPtr(*botPtr, scene.materials, fallbackStorage);
    }
    return botPtr;
}

template <bool kIncludeLayered = true>
PBRT_HD float4 EvalSpecialBsdfSpectral4(const DeviceSceneView& scene, const GpuMaterial& mat,
                                        uint32_t matId, const Vec3f& woLocal, const Vec3f& wiLocal,
                                        float encodedHeroLambda, uint32_t layerSeed, float* outPdf,
                                        uint64_t packedMedIds = kAirSpectralMediumIds,
                                        const GpuMaterialExt* matExtOverride = nullptr,
                                        float hairH = 0.0f) {
    uint32_t topMedMatId = UnpackSpectralEtaIMatId(packedMedIds);
    auto type = static_cast<MaterialType>(mat.type);
    if (type == MaterialType::kHair) {
        const GpuMaterialExt* extPtr =
            (matExtOverride != nullptr)
                ? matExtOverride
                : ((scene.materialExt != nullptr && (mat.flags & kMatFlagHasExt) != 0u)
                       ? &scene.materialExt[matId]
                       : nullptr);
        SpectralBsdfEval r = EvalHairBsdfSpectral4Impl(scene.rgb2specLut, mat, extPtr, woLocal,
                                                       wiLocal, hairH, encodedHeroLambda);
        if (outPdf != nullptr) *outPdf = r.pdf;
        return r.f4;
    }

    if constexpr (kIncludeLayered) {
        if (type == MaterialType::kLayered) {
            uint32_t botId = 0xFFFFFFFFu;
            GpuMaterial botFallback{};
            const GpuMaterial* botPtr = ResolveSpectralLayeredBottom(
                scene, mat, matId, nullptr, 0xFFFFFFFFu, &botId, &botFallback);
            LayeredSpecCall call{&scene,
                                 &mat,
                                 matId,
                                 botPtr,
                                 botId,
                                 nullptr,
                                 encodedHeroLambda,
                                 layerSeed,
                                 topMedMatId,
                                 kDefaultLayeredSamples,
                                 kDefaultLayeredMaxDepth};
            SpectralBsdfEval r = EvalLayeredBsdfSpectral4Impl(&call, woLocal, wiLocal);
            if (outPdf != nullptr) *outPdf = r.pdf;
            return r.f4;
        }
    }

    (void)layerSeed;
    (void)matExtOverride;
    (void)hairH;
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(encodedHeroLambda, &sw);
    return EvalMatteBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, outPdf, topMedMatId);
}

PBRT_HD_NOINLINE float4 EvalPrincipledSssTransSpectral4(const GpuMaterial& mat,
                                                        const Vec3f& woLocal, const Vec3f& wiLocal,
                                                        float4 alb4, float4 spec4, float eta1Eff,
                                                        bool secondaryTerminated) {
    float4 out4 = EvalPrincipledSssTransCore<float4>(mat, woLocal, wiLocal, alb4, spec4, eta1Eff);
    return secondaryTerminated ? TerminateSecondary4(out4) : out4;
}

struct SpectralPrincipledUberPolicy {
    using Color = float4;
    const DeviceSceneView& scene;
    uint32_t matId;
    const SampledWavelengths& sw;
    float etaI0;
    float etaT0;
    uint64_t packedMedIds;
    bool entering;

    PBRT_HD float4 EvalGlass(const GpuMaterial& mat, const Vec3f& wo, const Vec3f& wi,
                             float* pdfOut) const {
        return EvalGlassMirrorBsdfSpectral4(scene, mat, matId, wo, wi, sw, etaI0, etaT0,
                                            packedMedIds, entering, pdfOut);
    }
    PBRT_HD float4 EvalOpaque(const GpuMaterial& opMat, const GpuMaterialExt& ext, const Vec3f& wo,
                              const Vec3f& wi, float diffSplitScale, float* pdfOut) const {
        float eta1Over = (UnpackSpectralEtaIMatId(packedMedIds) == kAirMediumEntry &&
                          etaI0 > 0.0f && fabsf(etaI0 - 1.0f) > 1e-4f)
                             ? etaI0
                             : -1.0f;
        return EvalGlossyBsdfSpectral4(scene, opMat, matId, wo, wi, sw, pdfOut, &ext,
                                       diffSplitScale, packedMedIds, eta1Over);
    }
    PBRT_HD float4 EvalSssTrans(const GpuMaterial& mat, const Vec3f& wo, const Vec3f& wi) const {
        GpuMaterialSpectral ms = LookupMaterialSpectral(scene, matId);
        float4 alb4 = EvalRgbOrSpd4Sw(scene, mat.albedo, ms.albedoSpdId, sw);
        float4 spec4 = EvalRgbOrSpd4Sw(scene, mat.specular, -1, sw);
        float eta1Eff = (etaI0 > 0.0f)
                            ? etaI0
                            : ResolveIncidentEtaSpectralDev(
                                  scene, UnpackSpectralEtaIMatId(packedMedIds), sw.lambda[0]);
        return EvalPrincipledSssTransSpectral4(mat, wo, wi, alb4, spec4, eta1Eff,
                                               sw.secondaryTerminated);
    }
    PBRT_HD float4 EvalDiffuseTrans(const GpuMaterial& mat, const GpuMaterialExt& ext,
                                    const Vec3f& wo, const Vec3f& wi) const {
        float4 dt4 = EvalRgbOrSpd4Sw(scene, ext.diffuseTransmissionColor, -1, sw);
        float4 spec4 = EvalRgbOrSpd4Sw(scene, mat.specular, -1, sw);
        float eta1Eff = (etaI0 > 0.0f)
                            ? etaI0
                            : ResolveIncidentEtaSpectralDev(
                                  scene, UnpackSpectralEtaIMatId(packedMedIds), sw.lambda[0]);
        return EvalPrincipledSssTransSpectral4(mat, wo, wi, dt4, spec4, eta1Eff,
                                               sw.secondaryTerminated);
    }
    PBRT_HD float4 Finalize(float4 c) const {
        return sw.secondaryTerminated ? TerminateSecondary4(c) : c;
    }
};

PBRT_HD_NOINLINE float4 EvalPrincipledUberBsdfSpectral4(
    const DeviceSceneView& scene, const GpuMaterial& mat, const GpuMaterialExt& ext, uint32_t matId,
    const Vec3f& woLocal, const Vec3f& wiLocal, const SampledWavelengths& sw, float etaI0,
    float etaT0, float* outPdf, uint64_t packedMedIds = kAirSpectralMediumIds,
    bool entering = true) {
    SpectralPrincipledUberPolicy policy{scene, matId, sw, etaI0, etaT0, packedMedIds, entering};
    return EvalPrincipledUberCore(mat, ext, woLocal, wiLocal, policy, outPdf);
}

template <BsdfCategoryMode kCategoryMode, bool kIncludeLayered = true>
PBRT_HD float4 EvalMaterialBsdfSpectral4(const DeviceSceneView& scene, const GpuMaterial& mat,
                                         uint32_t matId, const Vec3f& woLocal, const Vec3f& wiLocal,
                                         float encodedHeroLambda, uint32_t layerSeed, float etaI0,
                                         float etaT0, uint64_t packedMedIds, bool entering,
                                         float* outPdf,
                                         const GpuMaterialExt* matExtOverride = nullptr,
                                         float hairH = 0.0f) {
    if constexpr (kCategoryMode == BsdfCategoryMode::kGlossy) {
        (void)layerSeed;
        (void)etaI0;
        (void)etaT0;
        (void)entering;
        (void)hairH;
        SpectralBsdfEval r = EvalGlossyBsdfSpectral4Impl(
            scene, mat, matId, woLocal, wiLocal, encodedHeroLambda, matExtOverride,
            UnpackSpectralEtaIMatId(packedMedIds), 1.0f);
        if (outPdf != nullptr) *outPdf = r.pdf;
        return r.f4;
    } else if constexpr (kCategoryMode == BsdfCategoryMode::kGlassMirror) {
        (void)layerSeed;
        (void)matExtOverride;
        (void)hairH;
        SpectralBsdfEval r =
            EvalGlassMirrorBsdfSpectral4Impl(scene, mat, matId, woLocal, wiLocal, encodedHeroLambda,
                                             etaI0, etaT0, packedMedIds, entering);
        if (outPdf != nullptr) *outPdf = r.pdf;
        return r.f4;
    } else if constexpr (kCategoryMode == BsdfCategoryMode::kMatte) {
        (void)layerSeed;
        (void)etaI0;
        (void)etaT0;
        (void)entering;
        (void)matExtOverride;
        (void)hairH;
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(encodedHeroLambda, &sw);
        return EvalMatteBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, outPdf,
                                      UnpackSpectralEtaIMatId(packedMedIds));
    } else if constexpr (kCategoryMode == BsdfCategoryMode::kSpecial) {
        auto type = static_cast<MaterialType>(mat.type);
        if (type == MaterialType::kInterface) {
            if (outPdf != nullptr) *outPdf = 0.0f;
            return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        const GpuMaterialExt* extPtr =
            (matExtOverride != nullptr)
                ? matExtOverride
                : ((scene.materialExt != nullptr && (mat.flags & kMatFlagHasExt) != 0u)
                       ? &scene.materialExt[matId]
                       : nullptr);
        if (type == MaterialType::kPrincipled && extPtr != nullptr) {
            SampledWavelengths sw{};
            ReconstructHeroWavelengths(encodedHeroLambda, &sw);
            return EvalPrincipledUberBsdfSpectral4(scene, mat, *extPtr, matId, woLocal, wiLocal, sw,
                                                   etaI0, etaT0, outPdf, packedMedIds, entering);
        }
        return EvalSpecialBsdfSpectral4<kIncludeLayered>(scene, mat, matId, woLocal, wiLocal,
                                                         encodedHeroLambda, layerSeed, outPdf,
                                                         packedMedIds, extPtr, hairH);
    } else if constexpr (kCategoryMode == BsdfCategoryMode::kMatteOrGlossy) {
        (void)layerSeed;
        (void)etaI0;
        (void)etaT0;
        (void)entering;
        (void)hairH;
        if (static_cast<MaterialCategory>(mat.category) == MaterialCategory::kMatte) {
            SampledWavelengths sw{};
            ReconstructHeroWavelengths(encodedHeroLambda, &sw);
            return EvalMatteBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, outPdf,
                                          UnpackSpectralEtaIMatId(packedMedIds));
        }
        SpectralBsdfEval r = EvalGlossyBsdfSpectral4Impl(
            scene, mat, matId, woLocal, wiLocal, encodedHeroLambda, matExtOverride,
            UnpackSpectralEtaIMatId(packedMedIds), 1.0f);
        if (outPdf != nullptr) *outPdf = r.pdf;
        return r.f4;
    } else {
        auto type = static_cast<MaterialType>(mat.type);
        auto cat = static_cast<MaterialCategory>(mat.category);
        if (type == MaterialType::kInterface) {
            if (outPdf != nullptr) *outPdf = 0.0f;
            return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        const GpuMaterialExt* extPtr =
            (matExtOverride != nullptr)
                ? matExtOverride
                : ((scene.materialExt != nullptr && (mat.flags & kMatFlagHasExt) != 0u)
                       ? &scene.materialExt[matId]
                       : nullptr);
        if (type == MaterialType::kPrincipled && extPtr != nullptr) {
            SampledWavelengths sw{};
            ReconstructHeroWavelengths(encodedHeroLambda, &sw);
            return EvalPrincipledUberBsdfSpectral4(scene, mat, *extPtr, matId, woLocal, wiLocal, sw,
                                                   etaI0, etaT0, outPdf, packedMedIds, entering);
        }
        if (cat == MaterialCategory::kGlassMirror) {
            SpectralBsdfEval r = EvalGlassMirrorBsdfSpectral4Impl(scene, mat, matId, woLocal,
                                                                  wiLocal, encodedHeroLambda, etaI0,
                                                                  etaT0, packedMedIds, entering);
            if (outPdf != nullptr) *outPdf = r.pdf;
            return r.f4;
        }
        if (type == MaterialType::kHair || (kIncludeLayered && type == MaterialType::kLayered)) {
            return EvalSpecialBsdfSpectral4<kIncludeLayered>(scene, mat, matId, woLocal, wiLocal,
                                                             encodedHeroLambda, layerSeed, outPdf,
                                                             packedMedIds, extPtr, hairH);
        }
        if (cat == MaterialCategory::kGlossy || type == MaterialType::kPrincipled) {
            SpectralBsdfEval r =
                EvalGlossyBsdfSpectral4Impl(scene, mat, matId, woLocal, wiLocal, encodedHeroLambda,
                                            extPtr, UnpackSpectralEtaIMatId(packedMedIds), 1.0f);
            if (outPdf != nullptr) *outPdf = r.pdf;
            return r.f4;
        }
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(encodedHeroLambda, &sw);
        return EvalMatteBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, outPdf,
                                      UnpackSpectralEtaIMatId(packedMedIds));
    }
}

PBRT_HD_NOINLINE DeltaWeightResult EvalDeltaGlassWeight4Impl(const DeviceSceneView& scene,
                                                             const GpuMaterial& mat, uint32_t matId,
                                                             Vec3f woLocal, bool isTransmission,
                                                             uint64_t packedMedIds, bool entering,
                                                             bool isDispersive, float etaI0,
                                                             float etaT0, float encodedHeroLambda) {
    DeltaWeightResult res{make_float4(0.0f, 0.0f, 0.0f, 0.0f), false};
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(encodedHeroLambda, &sw);

    auto type = static_cast<MaterialType>(mat.type);
    if (type == MaterialType::kMirror) {
        res.w4 = EvalRgbOrSpd4Sw(scene, mat.specular, -1, sw);
        return res;
    }

    uint32_t etaIMatId = UnpackSpectralEtaIMatId(packedMedIds);
    uint32_t etaTMatId = UnpackSpectralEtaTMatId(packedMedIds);

    if (mat.iridescence > 1e-4f) {
        float cosO = fabsf(woLocal.z);
        bool thinWalled = (mat.flags & kMatFlagThinWalled) != 0u;
        bool ent = (woLocal.z > 0.0f);
        float irid = Clamp(mat.iridescence, 0.0f, 1.0f);

        float etaI0Eff = (etaI0 > 0.0f) ? etaI0 : (thinWalled ? 1.0f : (ent ? 1.0f : mat.eta));
        float etaT0Eff = (etaT0 > 0.0f) ? etaT0 : (thinWalled ? mat.eta : (ent ? mat.eta : 1.0f));
        Vec3f FvRgb =
            EvalGlassThinFilmFresnel(cosO, etaI0Eff, etaT0Eff, thinWalled, mat.iridescence,
                                     mat.iridescenceIor, mat.iridescenceThicknessNm);
        float pRefl = GlassThinFilmSampleProb(FvRgb);
        float sampleProb = isTransmission ? (1.0f - pRefl) : pRefl;
        float invProb = 1.0f / fmaxf(1e-6f, sampleProb);

        if (isTransmission && isDispersive) {
            res.termSec = true;
        }
        bool termSec = sw.secondaryTerminated || (isTransmission && isDispersive);

        GpuMaterialSpectral ms = LookupMaterialSpectral(scene, matId);
        float4 col4 = isTransmission ? EvalRgbOrSpd4Sw(scene, mat.albedo, ms.albedoSpdId, sw)
                                     : EvalRgbOrSpd4Sw(scene, mat.specular, -1, sw);

        auto evalLane = [&](int k, float lam, float colVal) -> float {
            float etaI = etaI0Eff;
            float etaT = etaT0Eff;
            if (k > 0 && isDispersive && scene.materials != nullptr) {
                float ek = mat.eta;
                ResolveDispersiveGlassEtas(scene, mat, matId, lam, thinWalled, entering, etaIMatId,
                                           etaTMatId, &ek, &etaI, &etaT);
            }
            float Fk =
                EvalGlassThinFilmFresnelLane(cosO, etaI, etaT, thinWalled, irid, mat.iridescenceIor,
                                             mat.iridescenceThicknessNm, lam);
            if (isTransmission) {
                float etaRatio = thinWalled ? 1.0f : ((etaI * etaI) / fmaxf(1e-6f, etaT * etaT));
                return colVal * etaRatio * (1.0f - Fk) * invProb;
            }
            return colVal * Fk * invProb;
        };

        float w0 = evalLane(0, sw.lambda[0], col4.x);
        if (termSec) {
            res.w4 = make_float4(w0, 0.0f, 0.0f, 0.0f);
            return res;
        }
        res.w4 = make_float4(w0, evalLane(1, sw.lambda[1], col4.y),
                             evalLane(2, sw.lambda[2], col4.z), evalLane(3, sw.lambda[3], col4.w));
        return res;
    }

    if (isTransmission) {
        if (isDispersive) res.termSec = true;
        GpuMaterialSpectral ms = LookupMaterialSpectral(scene, matId);
        float etaRatio = ((mat.flags & kMatFlagThinWalled) != 0u)
                             ? 1.0f
                             : ((etaI0 * etaI0) / fmaxf(1e-6f, etaT0 * etaT0));
        float4 alb4 = EvalRgbOrSpd4Sw(scene, mat.albedo, ms.albedoSpdId, sw);
        float4 w4 = Scale4(alb4, etaRatio);
        res.w4 = (isDispersive || sw.secondaryTerminated) ? TerminateSecondary4(w4) : w4;
        return res;
    }

    float4 spec4 = EvalRgbOrSpd4Sw(scene, mat.specular, -1, sw);
    if (!isDispersive || sw.secondaryTerminated) {
        res.w4 = sw.secondaryTerminated ? TerminateSecondary4(spec4) : spec4;
        return res;
    }
    float cosO = fabsf(woLocal.z);
    bool thinWalled = (mat.flags & kMatFlagThinWalled) != 0u;
    float f0 = FresnelDielectric(cosO, etaI0, etaT0);
    if (thinWalled && f0 < 1.0f) f0 = (2.0f * f0) / (1.0f + f0);
    f0 = fmaxf(1e-6f, f0);
    auto scaleRefl = [&](float lam, float sVal) -> float {
        float ek = mat.eta;
        float eI = 1.0f;
        float eT = ek;
        ResolveDispersiveGlassEtas(scene, mat, matId, lam, thinWalled, entering, etaIMatId,
                                   etaTMatId, &ek, &eI, &eT);
        float fk = FresnelDielectric(cosO, eI, eT);
        if (thinWalled && fk < 1.0f) fk = (2.0f * fk) / (1.0f + fk);
        return sVal * Clamp(fk / f0, 0.0f, 4.0f);
    };
    res.w4 = make_float4(spec4.x, scaleRefl(sw.lambda[1], spec4.y),
                         scaleRefl(sw.lambda[2], spec4.z), scaleRefl(sw.lambda[3], spec4.w));
    return res;
}

PBRT_HD_NOINLINE float4 EvalDeltaMetalWeight4Impl(const DeviceSceneView& scene,
                                                  const GpuMaterial& mat, uint32_t matId,
                                                  float cosOIn, uint64_t packedMedIds,
                                                  float encodedHeroLambda,
                                                  float eta1Override = -1.0f) {
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(encodedHeroLambda, &sw);
    GpuMaterialSpectral ms = LookupMaterialSpectral(scene, matId);
    float4 eta4 = EvalRgbOrSpd4Sw(scene, mat.specular, ms.etaSpdId, sw);
    float4 k4 = EvalRgbOrSpd4Sw(scene, mat.k, ms.kSpdId, sw);
    float cosO = fmaxf(1e-6f, fabsf(cosOIn));
    uint32_t topMedMatId = UnpackSpectralEtaIMatId(packedMedIds);
    float eta1 = (eta1Override > 0.0f)
                     ? eta1Override
                     : ((topMedMatId == kAirMediumEntry)
                            ? 1.0f
                            : ResolveIncidentEtaSpectralDev(scene, topMedMatId, sw.lambda[0]));
    Vec3f f012 =
        FresnelConductor(cosO, Vec3f(eta1), Vec3f(eta4.x, eta4.y, eta4.z), Vec3f(k4.x, k4.y, k4.z));
    float f3 = sw.secondaryTerminated
                   ? 0.0f
                   : FresnelConductor(cosO, Vec3f(eta1), Vec3f(eta4.w), Vec3f(k4.w)).x;
    if (mat.iridescence > 1e-4f) {
        float irid = Clamp(mat.iridescence, 0.0f, 1.0f);
        float4 lam4 = make_float4(sw.lambda[0], sw.lambda[1], sw.lambda[2], sw.lambda[3]);
        float4 fIrid4 = EvalThinFilmMetalSpectral4(scene, topMedMatId, cosO, mat.iridescenceIor,
                                                   mat.iridescenceThicknessNm, eta4, k4, lam4,
                                                   sw.secondaryTerminated, eta1Override);
        f012 = Lerp(irid, f012, Vec3f(fIrid4.x, fIrid4.y, fIrid4.z));
        if (!sw.secondaryTerminated) {
            f3 = Lerp(irid, f3, fIrid4.w);
        }
    }
    return make_float4(f012.x, f012.y, f012.z, f3);
}

PBRT_HD float4 OnesSpectral4(bool secTerm) {
    return secTerm ? make_float4(1.0f, 0.0f, 0.0f, 0.0f) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
}

PBRT_HD float4 OneMinusSpectral4(float4 v, bool secTerm) {
    return make_float4(fmaxf(0.0f, 1.0f - v.x), secTerm ? 0.0f : fmaxf(0.0f, 1.0f - v.y),
                       secTerm ? 0.0f : fmaxf(0.0f, 1.0f - v.z),
                       secTerm ? 0.0f : fmaxf(0.0f, 1.0f - v.w));
}

PBRT_HD float4 LayeredTransmittance4(float4 sig4, float thickness, float absCosTheta,
                                     bool secTerm) {
    if (thickness <= 1e-7f || MaxComponent4(sig4) <= 1e-7f) {
        return OnesSpectral4(secTerm);
    }
    float dist = thickness / fmaxf(0.05f, absCosTheta);
    return make_float4(expf(-sig4.x * dist), secTerm ? 0.0f : expf(-sig4.y * dist),
                       secTerm ? 0.0f : expf(-sig4.z * dist),
                       secTerm ? 0.0f : expf(-sig4.w * dist));
}

PBRT_HD float4 EvalLayeredTopFresnelSpectral4(float cosTheta, float etaI, float etaT,
                                              const GpuMaterial& topMat,
                                              const SampledWavelengths& sw) {
    bool matched = (fabsf(etaI - etaT) <= 1e-4f);
    if (matched && topMat.iridescence <= 1e-4f) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float fDiel = matched ? 0.0f : FresnelDielectric(cosTheta, etaI, etaT);
    if (topMat.iridescence <= 1e-4f) {
        return sw.secondaryTerminated ? make_float4(fDiel, 0.0f, 0.0f, 0.0f)
                                      : make_float4(fDiel, fDiel, fDiel, fDiel);
    }
    float irid = Clamp(topMat.iridescence, 0.0f, 1.0f);
    auto lane = [&](float lam) -> float {
        float fi = EvalThinFilmAirySpectral(cosTheta, etaI, topMat.iridescenceIor, etaT, 0.0f,
                                            topMat.iridescenceThicknessNm, lam);
        return Clamp(Lerp(irid, fDiel, fi), 0.0f, 1.0f);
    };
    float f0 = lane(sw.lambda[0]);
    if (sw.secondaryTerminated) return make_float4(f0, 0.0f, 0.0f, 0.0f);
    return make_float4(f0, lane(sw.lambda[1]), lane(sw.lambda[2]), lane(sw.lambda[3]));
}

struct LayeredSpecCtx {
    const DeviceSceneView* scene = nullptr;
    const GpuMaterial* topMat = nullptr;
    const GpuMaterial* botMat = nullptr;
    const GpuMaterialExt* botExt = nullptr;
    const SampledWavelengths* sw = nullptr;
    uint32_t botId = 0xFFFFFFFFu;
    float eta1 = 1.0f;
    float eta2 = 1.5f;
    float encodedHeroLambda = 0.0f;
};

PBRT_HD_NOINLINE float4 EvalLayeredTopInterfaceSpectral4(const LayeredSpecCtx* sctx, Vec3f wo,
                                                         Vec3f wi) {
    const DeviceSceneView& scene = *sctx->scene;
    const GpuMaterial& topMat = *sctx->topMat;
    const SampledWavelengths& sw = *sctx->sw;
    float eta1 = sctx->eta1;
    float eta2 = sctx->eta2;
    if (IsLayeredTopSmooth(topMat, eta1, eta2)) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    bool entering = (wo.z > 0.0f);
    float etaI = entering ? eta1 : eta2;
    float etaT = entering ? eta2 : eta1;
    bool matched = (fabsf(etaI - etaT) <= 1e-4f);
    uint32_t gFlags = matched ? kMatFlagThinWalled : kMatFlagNone;
    GlassMicrofacetTerms t =
        EvalGlassMirrorMicrofacet(topMat.roughness, topMat.roughnessV, eta2, gFlags, wo, wi, etaI,
                                  etaT, scene.dielectricELut, scene.dielectricEAvgLut);
    if (topMat.iridescence <= 1e-4f) {
        float F = 0.0f;
        if (t.cosH > 1e-6f) {
            F = FresnelDielectric(t.cosH, t.etaI, t.etaT);
            if (t.thinWalled && F < 1.0f) F = (2.0f * F) / (1.0f + F);
        }
        float g = CombineGlassMicrofacet<float>(t, F, F, nullptr);
        return sw.secondaryTerminated ? make_float4(g, 0.0f, 0.0f, 0.0f) : make_float4(g, g, g, g);
    }
    float4 F4 = (t.cosH > 1e-6f)
                    ? EvalLayeredTopFresnelSpectral4(t.cosH, t.etaI, t.etaT, topMat, sw)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 g4 = CombineGlassMicrofacet<float4>(t, F4, 0.0f, nullptr);
    return sw.secondaryTerminated ? TerminateSecondary4(g4) : g4;
}

PBRT_HD_NOINLINE SpectralBsdfEval EvalLayeredBottomSpectral4(const LayeredSpecCtx* sctx, Vec3f wo,
                                                             Vec3f wi, float etaIn) {
    SpectralBsdfEval out{make_float4(0.0f, 0.0f, 0.0f, 0.0f), 0.0f};
    const DeviceSceneView& scene = *sctx->scene;
    const GpuMaterial& botMat = *sctx->botMat;
    const SampledWavelengths& sw = *sctx->sw;
    uint32_t botId = sctx->botId;
    const GpuMaterialExt* botExt = sctx->botExt;
    auto bType = static_cast<MaterialType>(botMat.type);
    if (bType == MaterialType::kMirror || bType == MaterialType::kInterface) {
        return out;
    }
    if (bType == MaterialType::kGlass) {
        LayeredBottomGlassEtas be = ResolveLayeredBottomGlassEtas(botMat, wo.z, etaIn);
        if (be.matched && botMat.iridescence <= 1e-4f) {
            return out;
        }
        GpuMaterial gMat = botMat;
        if (be.matched) gMat.flags |= kMatFlagThinWalled;
        out.f4 = EvalGlassMirrorBsdfSpectral4(scene, gMat, botId, wo, wi, sw, be.etaI, be.etaT,
                                              kAirSpectralMediumIds, be.entering, &out.pdf);
        return out;
    }
    if (bType == MaterialType::kMatte || bType == MaterialType::kTranslucent) {
        out.f4 = EvalMatteBsdfSpectral4(scene, botMat, botId, wo, wi, sw, &out.pdf, kAirMediumEntry,
                                        etaIn);
        return out;
    }
    if (bType == MaterialType::kPrincipled && botExt != nullptr &&
        (botExt->transmissionWeight > 1e-5f || botExt->subsurfaceWeight > 1e-5f ||
         botExt->diffuseTransmissionWeight > 1e-5f)) {
        LayeredBottomGlassEtas be = ResolveLayeredBottomGlassEtas(botMat, wo.z, etaIn);
        out.f4 =
            EvalPrincipledUberBsdfSpectral4(scene, botMat, *botExt, botId, wo, wi, sw, be.etaI,
                                            be.etaT, &out.pdf, kAirSpectralMediumIds, be.entering);
        return out;
    }
    if (bType == MaterialType::kMetal || bType == MaterialType::kPlastic ||
        bType == MaterialType::kSubstrate || bType == MaterialType::kPrincipled) {
        out.f4 = EvalGlossyBsdfSpectral4(scene, botMat, botId, wo, wi, sw, &out.pdf, botExt, 1.0f,
                                         kAirSpectralMediumIds, etaIn);
        return out;
    }
    out.f4 =
        EvalMatteBsdfSpectral4(scene, botMat, botId, wo, wi, sw, &out.pdf, kAirMediumEntry, etaIn);
    return out;
}

PBRT_HD_NOINLINE SpectralLayeredSample SampleLayeredTopSpectral4(const LayeredSpecCtx* sctx,
                                                                 Vec3f wo, Vec2f u, float uChoice) {
    const DeviceSceneView& scene = *sctx->scene;
    const GpuMaterial& topMat = *sctx->topMat;
    const SampledWavelengths& sw = *sctx->sw;
    float eta1 = sctx->eta1;
    float eta2 = sctx->eta2;
    SpectralLayeredSample out{};
    out.w4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    out.bs = SampleLayeredTopInterface(&topMat, eta1, eta2, wo, u, uChoice, scene.dielectricELut,
                                       scene.dielectricEAvgLut);
    if (!out.bs.valid) return out;
    bool entering = (wo.z > 0.0f);
    float etaI = entering ? eta1 : eta2;
    float etaT = entering ? eta2 : eta1;
    bool matched = (fabsf(etaI - etaT) <= 1e-4f);
    if (matched && topMat.iridescence <= 1e-4f) {
        out.w4 = OnesSpectral4(sw.secondaryTerminated);
        return out;
    }
    if (topMat.iridescence <= 1e-4f) {
        float w = out.bs.f.x * (fabsf(out.bs.wiLocal.z) / fmaxf(1e-7f, out.bs.pdf));
        out.w4 =
            sw.secondaryTerminated ? make_float4(w, 0.0f, 0.0f, 0.0f) : make_float4(w, w, w, w);
        return out;
    }
    if (out.bs.isDelta) {
        float cosO = fabsf(wo.z);
        float4 F4 = EvalLayeredTopFresnelSpectral4(cosO, etaI, etaT, topMat, sw);
        Vec3f fvRgb =
            EvalGlassThinFilmFresnel(cosO, etaI, etaT, matched, topMat.iridescence,
                                     topMat.iridescenceIor, topMat.iridescenceThicknessNm);
        float pRefl = GlassThinFilmSampleProb(fvRgb);
        if (!out.bs.isTransmission) {
            out.w4 = Scale4(F4, 1.0f / fmaxf(1e-6f, pRefl));
        } else {
            float etaRatio = matched ? 1.0f : ((etaI * etaI) / fmaxf(1e-6f, etaT * etaT));
            out.w4 = Scale4(OneMinusSpectral4(F4, sw.secondaryTerminated),
                            etaRatio / fmaxf(1e-6f, 1.0f - pRefl));
        }
        return out;
    }
    float4 f4 = EvalLayeredTopInterfaceSpectral4(sctx, wo, out.bs.wiLocal);
    out.w4 = Scale4(f4, fabsf(out.bs.wiLocal.z) / fmaxf(1e-7f, out.bs.pdf));
    return out;
}

PBRT_HD_NOINLINE SpectralLayeredSample SampleLayeredBottomSpectral4(const LayeredSpecCtx* sctx,
                                                                    Vec3f wo, Vec2f u,
                                                                    float uChoice, float etaIn) {
    const DeviceSceneView& scene = *sctx->scene;
    const GpuMaterial& botMat = *sctx->botMat;
    const SampledWavelengths& sw = *sctx->sw;
    uint32_t botId = sctx->botId;
    const GpuMaterialExt* botExt = sctx->botExt;
    float encodedHeroLambda = sctx->encodedHeroLambda;
    SpectralLayeredSample out{};
    out.w4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    out.bs = SampleLeafBottomBSDF(botMat, wo, u, uChoice, etaIn, botExt, scene.dielectricELut,
                                  scene.dielectricEAvgLut, scene.sheenLtcLut);
    if (!out.bs.valid) return out;

    auto bType = static_cast<MaterialType>(botMat.type);
    if (!out.bs.isDelta) {
        SpectralBsdfEval eb = EvalLayeredBottomSpectral4(sctx, wo, out.bs.wiLocal, etaIn);
        out.w4 = Scale4(eb.f4, fabsf(out.bs.wiLocal.z) / fmaxf(1e-7f, out.bs.pdf));
        return out;
    }

    if (bType == MaterialType::kMirror) {
        out.w4 = EvalRgbOrSpd4Sw(scene, botMat.specular, -1, sw);
        return out;
    }
    if (bType == MaterialType::kInterface) {
        out.w4 = OnesSpectral4(sw.secondaryTerminated);
        return out;
    }
    if (bType == MaterialType::kMetal) {
        out.w4 = EvalDeltaMetalWeight4Impl(scene, botMat, botId, wo.z, kAirSpectralMediumIds,
                                           encodedHeroLambda, etaIn);
        return out;
    }
    if (bType == MaterialType::kGlass) {
        LayeredBottomGlassEtas be = ResolveLayeredBottomGlassEtas(botMat, wo.z, etaIn);
        if (be.matched && botMat.iridescence <= 1e-4f) {
            GpuMaterialSpectral bMs = LookupMaterialSpectral(scene, botId);
            out.w4 = EvalRgbOrSpd4Sw(scene, botMat.albedo, bMs.albedoSpdId, sw);
            return out;
        }
        GpuMaterial gMat = botMat;
        if (be.matched) gMat.flags |= kMatFlagThinWalled;
        DeltaWeightResult dr = EvalDeltaGlassWeight4Impl(
            scene, gMat, botId, wo, out.bs.isTransmission, kAirSpectralMediumIds, be.entering,
            false, be.etaI, be.etaT, encodedHeroLambda);
        out.w4 = dr.w4;
        return out;
    }
    float fac = fabsf(out.bs.wiLocal.z) / fmaxf(1e-7f, out.bs.pdf);
    out.w4 = Scale4(EvalRgbOrSpd4Sw(scene, out.bs.f, -1, sw), fac);
    return out;
}

PBRT_HD_NOINLINE float PdfLayeredSpecHelper(const LayeredSpecCtx* sctx, Vec3f woLocal,
                                            Vec3f wiLocal) {
    LayeredEvalCtx pdfCtx{sctx->topMat,
                          sctx->botMat,
                          sctx->botExt,
                          sctx->scene->dielectricELut,
                          sctx->scene->dielectricEAvgLut,
                          sctx->scene->sheenLtcLut,
                          nullptr,
                          sctx->eta1,
                          1,
                          1};
    return PdfLayeredLevel0(&pdfCtx, woLocal, wiLocal);
}

PBRT_HD LayeredSpecCtx BuildLayeredSpecCtx(const LayeredSpecCall* call,
                                           const SampledWavelengths* sw) {
    const DeviceSceneView& scene = *call->scene;
    const GpuMaterial& topMat = *call->topMat;
    const GpuMaterial& botMat = *call->botMatOverride;
    uint32_t botId = (call->botIdOverride != 0xFFFFFFFFu)
                         ? call->botIdOverride
                         : ((scene.materials != nullptr && topMat.layerBottomMatId != 0xFFFFFFFFu)
                                ? topMat.layerBottomMatId
                                : call->topMatId);
    const GpuMaterialExt* botExt = (call->botExtOverride != nullptr)
                                       ? call->botExtOverride
                                       : ((scene.materialExt != nullptr && botId != 0xFFFFFFFFu &&
                                           (botMat.flags & kMatFlagHasExt) != 0u)
                                              ? &scene.materialExt[botId]
                                              : nullptr);
    float eta1 =
        (call->topMedMatId == kAirMediumEntry)
            ? 1.0f
            : fmaxf(1.0f, ResolveIncidentEtaSpectralDev(scene, call->topMedMatId, sw->lambda[0]));
    float eta2 = fmaxf(1.0f, topMat.eta);
    return LayeredSpecCtx{
        &scene, &topMat, &botMat, botExt, sw, botId, eta1, eta2, call->encodedHeroLambda};
}

struct SpectralLayeredOps {
    using Color = float4;
    using SampleOut = SpectralLayeredSample;
    const LayeredSpecCtx* sctx;
    const float4* sig4;

    PBRT_HD float4 Ones() const { return OnesSpectral4(sctx->sw->secondaryTerminated); }
    PBRT_HD float4 OneMinus(float4 v) const {
        return OneMinusSpectral4(v, sctx->sw->secondaryTerminated);
    }
    PBRT_HD float4 Finalize(float4 v) const {
        return sctx->sw->secondaryTerminated ? TerminateSecondary4(v) : v;
    }
    PBRT_HD float4 Transmittance(float absCosTheta) const {
        return LayeredTransmittance4(*sig4, sctx->topMat->layerThickness, absCosTheta,
                                     sctx->sw->secondaryTerminated);
    }
    PBRT_HD float4 TopFresnel(float cosTheta, float etaA, float etaB) const {
        return EvalLayeredTopFresnelSpectral4(cosTheta, etaA, etaB, *sctx->topMat, *sctx->sw);
    }
    PBRT_HD float4 BotGlassFresnel(float cosTheta, float bEta, float e2) const {
        return EvalLayeredTopFresnelSpectral4(cosTheta, bEta, e2, *sctx->botMat, *sctx->sw);
    }
    PBRT_HD float4 BotGlassAlbedo() const {
        GpuMaterialSpectral bMs = LookupMaterialSpectral(*sctx->scene, sctx->botId);
        return EvalRgbOrSpd4Sw(*sctx->scene, sctx->botMat->albedo, bMs.albedoSpdId, *sctx->sw);
    }
    PBRT_HD bool IsBotTransmissive() const {
        return IsLeafBottomTransmissive(*sctx->botMat, sctx->botExt);
    }
    PBRT_HD bool IsBotPureDelta(float e2) const {
        (void)e2;
        return IsLeafBottomPureDelta(*sctx->botMat);
    }
    PBRT_HD float PdfLayered(const Vec3f& wo, const Vec3f& wi) const {
        return PdfLayeredSpecHelper(sctx, wo, wi);
    }
    PBRT_HD float4 EvalTop(const Vec3f& wo, const Vec3f& wi, float* pdfOut) const {
        *pdfOut = 0.0f;
        return EvalLayeredTopInterfaceSpectral4(sctx, wo, wi);
    }
    PBRT_HD float PdfTop(const Vec3f& wo, const Vec3f& wi) const {
        return EvalLayeredTopInterfacePacked(sctx->topMat, sctx->eta1, sctx->eta2, wo, wi,
                                             sctx->scene->dielectricELut,
                                             sctx->scene->dielectricEAvgLut)
            .w;
    }
    PBRT_HD LayeredSampleResult<float4> SampleTop(const Vec3f& wo, const Vec2f& u,
                                                  float uChoice) const {
        SpectralLayeredSample st = SampleLayeredTopSpectral4(sctx, wo, u, uChoice);
        return LayeredSampleResult<float4>{st.bs, st.w4};
    }
    PBRT_HD float4 EvalBot(const Vec3f& wo, const Vec3f& wi, uint32_t seed, float etaIn,
                           float* pdfOut) const {
        (void)seed;
        SpectralBsdfEval eb = EvalLayeredBottomSpectral4(sctx, wo, wi, etaIn);
        *pdfOut = eb.pdf;
        return eb.f4;
    }
    PBRT_HD LayeredSampleResult<float4> SampleBot(const Vec3f& wo, const Vec2f& u, float uChoice,
                                                  uint32_t seed, float etaIn) const {
        (void)seed;
        SpectralLayeredSample sb = SampleLayeredBottomSpectral4(sctx, wo, u, uChoice, etaIn);
        return LayeredSampleResult<float4>{sb.bs, sb.w4};
    }
    PBRT_HD SpectralLayeredSample SampleBotCollapsed(const Vec3f& wo, const Vec2f& u, float uChoice,
                                                     uint32_t seed, float etaIn) const {
        (void)seed;
        return SampleLayeredBottomSpectral4(sctx, wo, u, uChoice, etaIn);
    }
    PBRT_HD SpectralLayeredSample EmptySample() const {
        SpectralLayeredSample out{};
        out.w4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return out;
    }
    PBRT_HD SpectralLayeredSample FinalizeSampleExit(const Vec3f& wo, const Vec3f& wiExit,
                                                     float4 betaExit, bool allDelta) const {
        SpectralLayeredSample out = EmptySample();
        if (fabsf(wiExit.z) <= 1e-6f || !IsFinite4(betaExit) || MaxComponent4(betaExit) <= 0.0f) {
            return out;
        }
        out.bs.wiLocal = wiExit;
        out.bs.isTransmission = !SameHemisphere(wo, wiExit);
        out.bs.isDelta = allDelta;
        out.w4 = sctx->sw->secondaryTerminated ? TerminateSecondary4(betaExit) : betaExit;
        if (allDelta) {
            out.bs.pdf = 1.0f;
            out.bs.f = Vec3f(out.w4.x / fmaxf(1e-6f, fabsf(wiExit.z)));
            out.bs.valid = IsFinite4(out.w4);
        } else {
            out.bs.pdf = PdfLayeredSpecHelper(sctx, wo, wiExit);
            if (out.bs.pdf > 1e-6f) {
                out.bs.f = Vec3f(out.w4.x * (out.bs.pdf / fmaxf(1e-6f, fabsf(wiExit.z))));
                out.bs.valid = IsFinite4(out.w4);
            }
        }
        return out;
    }
};

PBRT_HD_NOINLINE SpectralBsdfEval EvalLayeredBsdfSpectral4Impl(const LayeredSpecCall* call,
                                                               Vec3f woLocal, Vec3f wiLocal) {
    SpectralBsdfEval res{make_float4(0.0f, 0.0f, 0.0f, 0.0f), 0.0f};
    if (fabsf(woLocal.z) <= 1e-6f || fabsf(wiLocal.z) <= 1e-6f || call->botMatOverride == nullptr) {
        return res;
    }
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(call->encodedHeroLambda, &sw);
    LayeredSpecCtx sctx = BuildLayeredSpecCtx(call, &sw);
    float4 sig4 = LiftSigmaASpectral4(sctx.scene->rgb2specLut,
                                      Max(sctx.topMat->attenuationSigma, Vec3f(0.0f)), sw);
    SpectralLayeredOps ops{&sctx, &sig4};
    res.f4 = EvalLayeredWalkCore<SpectralLayeredOps, LayeredWalkMode::kFullBidirectional>(
        *sctx.topMat, *sctx.botMat, sctx.eta1, sctx.eta2, call->nSamples, call->maxDepth, woLocal,
        wiLocal, call->layerSeed, ops, &res.pdf);
    return res;
}

PBRT_HD_NOINLINE SpectralLayeredSample SampleLayeredBsdfSpectral4Impl(const LayeredSpecCall* call,
                                                                      Vec3f woLocal, Vec2f u,
                                                                      float uChoice) {
    SpectralLayeredSample out{};
    out.w4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (fabsf(woLocal.z) <= 1e-6f || call->botMatOverride == nullptr) return out;
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(call->encodedHeroLambda, &sw);
    LayeredSpecCtx sctx = BuildLayeredSpecCtx(call, &sw);
    float4 sig4 = LiftSigmaASpectral4(sctx.scene->rgb2specLut,
                                      Max(sctx.topMat->attenuationSigma, Vec3f(0.0f)), sw);
    SpectralLayeredOps ops{&sctx, &sig4};
    return SampleLayeredWalkCore(*sctx.topMat, *sctx.botMat, sctx.eta1, sctx.eta2, call->maxDepth,
                                 woLocal, u, uChoice, call->layerSeed, ops);
}

PBRT_HD float4 EvalLayeredBsdfSpectral4(
    const DeviceSceneView& scene, const GpuMaterial& topMat, uint32_t topMatId,
    const Vec3f& woLocal, const Vec3f& wiLocal, const SampledWavelengths& sw, uint32_t layerSeed,
    float* outPdf = nullptr, uint64_t packedMedIds = kAirSpectralMediumIds,
    const GpuMaterial* botMatOverride = nullptr, uint32_t botIdOverride = 0xFFFFFFFFu,
    const GpuMaterialExt* botExtOverride = nullptr, int nSamples = kDefaultLayeredSamples,
    int maxDepth = kDefaultLayeredMaxDepth) {
    float encLam = sw.secondaryTerminated ? -sw.lambda[0] : sw.lambda[0];
    uint32_t botId = 0xFFFFFFFFu;
    GpuMaterial botFallback{};
    const GpuMaterial* botPtr = ResolveSpectralLayeredBottom(
        scene, topMat, topMatId, botMatOverride, botIdOverride, &botId, &botFallback);
    LayeredSpecCall call{&scene,   &topMat,   topMatId,
                         botPtr,   botId,     botExtOverride,
                         encLam,   layerSeed, UnpackSpectralEtaIMatId(packedMedIds),
                         nSamples, maxDepth};
    SpectralBsdfEval r = EvalLayeredBsdfSpectral4Impl(&call, woLocal, wiLocal);
    if (outPdf != nullptr) *outPdf = r.pdf;
    return r.f4;
}

PBRT_HD SpectralLayeredSample SampleLayeredBsdfSpectral4(
    const DeviceSceneView& scene, const GpuMaterial& topMat, uint32_t topMatId,
    const Vec3f& woLocal, const Vec2f& u, float uChoice, float encodedHeroLambda,
    uint32_t layerSeed, uint64_t packedMedIds = kAirSpectralMediumIds,
    const GpuMaterial* botMatOverride = nullptr, uint32_t botIdOverride = 0xFFFFFFFFu,
    const GpuMaterialExt* botExtOverride = nullptr, int maxDepth = kDefaultLayeredMaxDepth) {
    uint32_t botId = 0xFFFFFFFFu;
    GpuMaterial botFallback{};
    const GpuMaterial* botPtr = ResolveSpectralLayeredBottom(
        scene, topMat, topMatId, botMatOverride, botIdOverride, &botId, &botFallback);
    LayeredSpecCall call{&scene,
                         &topMat,
                         topMatId,
                         botPtr,
                         botId,
                         botExtOverride,
                         encodedHeroLambda,
                         layerSeed,
                         UnpackSpectralEtaIMatId(packedMedIds),
                         1,
                         maxDepth};
    return SampleLayeredBsdfSpectral4Impl(&call, woLocal, u, uChoice);
}

template <BsdfCategoryMode kCategoryMode, bool kIncludeLayered = true>
PBRT_HD float4 EvalSampledBsdfWeight4(const DeviceSceneView& scene, const GpuMaterial& mat,
                                      uint32_t matId, const Vec3f& woLocal, const BSDFSample& bs,
                                      uint64_t packedMedIds, bool entering, bool isDispersive,
                                      float etaI0, float etaT0, float encodedHeroLambda,
                                      uint32_t layerSeed, bool* outTerminateSecondary,
                                      const GpuMaterialExt* matExtOverride = nullptr,
                                      float hairH = 0.0f) {
    if (outTerminateSecondary != nullptr) *outTerminateSecondary = false;
    bool secTerm = (encodedHeroLambda < 0.0f);

    if constexpr (kCategoryMode == BsdfCategoryMode::kDynamic) {
        auto type = static_cast<MaterialType>(mat.type);
        auto cat = static_cast<MaterialCategory>(mat.category);
        if (type == MaterialType::kInterface) {
            return secTerm ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                           : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        }
        if constexpr (kIncludeLayered) {
            if (type == MaterialType::kLayered && bs.isDelta) {
                float fac = fabsf(bs.wiLocal.z) / fmaxf(1e-7f, bs.pdf);
                float4 w4 = Scale4(EvalRgbOrSpd4(scene, bs.f, -1, encodedHeroLambda), fac);
                return secTerm ? TerminateSecondary4(w4) : w4;
            }
        }
        if (cat == MaterialCategory::kGlassMirror || (bs.isDelta && bs.isTransmission)) {
            return EvalSampledBsdfWeight4<BsdfCategoryMode::kGlassMirror, kIncludeLayered>(
                scene, mat, matId, woLocal, bs, packedMedIds, entering, isDispersive, etaI0, etaT0,
                encodedHeroLambda, layerSeed, outTerminateSecondary, matExtOverride, hairH);
        }
        if (bs.isDelta && type == MaterialType::kMetal) {
            return EvalSampledBsdfWeight4<BsdfCategoryMode::kGlossy, kIncludeLayered>(
                scene, mat, matId, woLocal, bs, packedMedIds, entering, isDispersive, etaI0, etaT0,
                encodedHeroLambda, layerSeed, outTerminateSecondary, matExtOverride, hairH);
        }
        if (bs.isDelta && (type == MaterialType::kPrincipled || type == MaterialType::kGlass)) {
            return EvalSampledBsdfWeight4<BsdfCategoryMode::kGlassMirror, kIncludeLayered>(
                scene, mat, matId, woLocal, bs, packedMedIds, entering, isDispersive, etaI0, etaT0,
                encodedHeroLambda, layerSeed, outTerminateSecondary, matExtOverride, hairH);
        }
        float4 f4 = EvalMaterialBsdfSpectral4<BsdfCategoryMode::kDynamic, kIncludeLayered>(
            scene, mat, matId, woLocal, bs.wiLocal, encodedHeroLambda, layerSeed, etaI0, etaT0,
            packedMedIds, entering, nullptr, matExtOverride, hairH);
        float fac = fabsf(bs.wiLocal.z) / fmaxf(1e-7f, bs.pdf);
        float4 w4 = Scale4(f4, fac);
        return secTerm ? TerminateSecondary4(w4) : w4;
    } else if (!bs.isDelta) {
        bool termHere = false;
        if constexpr (kCategoryMode == BsdfCategoryMode::kGlassMirror) {
            termHere = (isDispersive && bs.isTransmission);
        }
        if (termHere && outTerminateSecondary != nullptr) *outTerminateSecondary = true;
        float4 f4 = EvalMaterialBsdfSpectral4<kCategoryMode>(
            scene, mat, matId, woLocal, bs.wiLocal, encodedHeroLambda, layerSeed, etaI0, etaT0,
            packedMedIds, entering, nullptr, matExtOverride, hairH);
        float fac = fabsf(bs.wiLocal.z) / fmaxf(1e-7f, bs.pdf);
        float4 w4 = Scale4(f4, fac);
        return (termHere || secTerm) ? TerminateSecondary4(w4) : w4;
    } else if constexpr (kCategoryMode == BsdfCategoryMode::kGlassMirror) {
        (void)hairH;
        DeltaWeightResult r =
            EvalDeltaGlassWeight4Impl(scene, mat, matId, woLocal, bs.isTransmission, packedMedIds,
                                      entering, isDispersive, etaI0, etaT0, encodedHeroLambda);
        if (r.termSec && outTerminateSecondary != nullptr) *outTerminateSecondary = true;
        return r.w4;
    } else if constexpr (kCategoryMode == BsdfCategoryMode::kGlossy) {
        (void)entering;
        (void)isDispersive;
        (void)etaI0;
        (void)etaT0;
        (void)hairH;
        if (static_cast<MaterialType>(mat.type) == MaterialType::kMetal) {
            return EvalDeltaMetalWeight4Impl(scene, mat, matId, woLocal.z, packedMedIds,
                                             encodedHeroLambda);
        }
        float fac = fabsf(bs.wiLocal.z) / fmaxf(1e-7f, bs.pdf);
        float4 w4 = Scale4(EvalRgbOrSpd4(scene, bs.f, -1, encodedHeroLambda), fac);
        return secTerm ? TerminateSecondary4(w4) : w4;
    } else {
        (void)packedMedIds;
        (void)entering;
        (void)isDispersive;
        (void)etaI0;
        (void)etaT0;
        (void)hairH;
        if (static_cast<MaterialType>(mat.type) == MaterialType::kInterface) {
            return secTerm ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                           : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        }
        float fac = fabsf(bs.wiLocal.z) / fmaxf(1e-7f, bs.pdf);
        float4 w4 = Scale4(EvalRgbOrSpd4(scene, bs.f, -1, encodedHeroLambda), fac);
        return secTerm ? TerminateSecondary4(w4) : w4;
    }
}

} // namespace pbrt
