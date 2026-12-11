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

PBRT_HD float EvalEonDiffuseScalar(float kd, float roughness, const Vec3f& wo, const Vec3f& wi) {
    float r = Clamp(roughness, 0.0f, 1.0f);
    if (r <= 0.0f) return kd * kInvPi;
    float c1 = 0.5f - 2.0f / (3.0f * kPi);
    float af = 1.0f / (1.0f + c1 * r);
    float muI = Clamp(AbsCosTheta(wi), 1e-6f, 1.0f);
    float muO = Clamp(AbsCosTheta(wo), 1e-6f, 1.0f);
    float s = wi.x * wo.x + wi.y * wo.y;
    float t = (s > 0.0f) ? fmaxf(muI, muO) : 1.0f;
    float fSs = af * (1.0f + r * (s / t)) * kInvPi;
    float eO = EonDirectionalAlbedo(muO, r);
    float eI = EonDirectionalAlbedo(muI, r);
    float eAvg = Clamp(af * (1.0f + r * 0.074260f), 0.01f, 0.9999f);
    float kdC = Clamp(kd, 0.0f, 1.0f);
    float rhoMs = (kdC * kdC * eAvg) / fmaxf(1e-5f, 1.0f - kdC * (1.0f - eAvg));
    float fMs = rhoMs * ((1.0f - eO) * (1.0f - eI) / (kPi * fmaxf(1e-5f, 1.0f - eAvg)));
    return fmaxf(0.0f, kd * fSs + fMs);
}

PBRT_HD float FresnelF82Scalar(float cosTheta, float f0, float f82Tint) {
    float c = Clamp(cosTheta, 0.0f, 1.0f);
    float fSchlick = f0 + (1.0f - f0) * SchlickPow5(c);
    float fSchlick82 = f0 + (1.0f - f0) * 0.46266437f;
    float b = (fSchlick82 - f82Tint * fSchlick82) * 17.651385f;
    float om = 1.0f - c;
    float om2 = om * om;
    return Clamp(fSchlick - b * (c * om2 * om2 * om2), 0.0f, 1.0f);
}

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
                                                   float4 k3, float4 lam4,
                                                   bool secondaryTerminated) {
    float4 out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    auto evalLane = [&](float lam, float e3, float kk) -> float {
        float eta1 = ResolveIncidentEtaSpectralFromTopMatId(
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
                                                        bool secondaryTerminated) {
    float4 out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    auto evalLane = [&](float lam) -> float {
        float eta1 = ResolveIncidentEtaSpectralFromTopMatId(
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

PBRT_HD_NOINLINE float4 EvalThinFilmPrincipledSpectral4(const DeviceSceneView& scene,
                                                        uint32_t topMedMatId, float cosTheta1,
                                                        float filmIor, float thicknessNm,
                                                        float baseIor, float metallic,
                                                        float4 baseAlb4, float4 lam4,
                                                        bool secondaryTerminated) {
    float4 out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m = Clamp(metallic, 0.0f, 1.0f);
    auto evalLane = [&](float lam, float albVal) -> float {
        float eta1 = ResolveIncidentEtaSpectralFromTopMatId(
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

PBRT_HD float4 EvalMatteBsdfSpectral4(const DeviceSceneView& scene, const GpuMaterial& mat,
                                      uint32_t matId, const Vec3f& woLocal, const Vec3f& wiLocal,
                                      const SampledWavelengths& sw, float* outPdf,
                                      uint32_t topMedMatId = kAirMediumEntry) {
    if (outPdf != nullptr) *outPdf = 0.0f;
    if (woLocal.z <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (static_cast<MaterialType>(mat.type) == MaterialType::kTranslucent) {
        float pRefl = TranslucentReflectProb(mat);
        float specProb = TranslucentSpecProb(mat);
        GpuMaterialSpectral ms = LookupMaterialSpectral(scene, matId);
        if (specProb <= 0.0f) {
            if (wiLocal.z > 0.0f) {
                if (outPdf != nullptr) *outPdf = pRefl * CosineHemispherePdf(wiLocal.z);
                float4 alb4 = EvalRgbOrSpd4Sw(scene, mat.albedo, ms.albedoSpdId, sw);
                return make_float4(
                    EvalEonDiffuseScalar(alb4.x, mat.roughness, woLocal, wiLocal),
                    EvalEonDiffuseScalar(alb4.y, mat.roughness, woLocal, wiLocal),
                    EvalEonDiffuseScalar(alb4.z, mat.roughness, woLocal, wiLocal),
                    sw.secondaryTerminated
                        ? 0.0f
                        : EvalEonDiffuseScalar(alb4.w, mat.roughness, woLocal, wiLocal));
            }
            if (wiLocal.z < 0.0f) {
                if (outPdf != nullptr) *outPdf = (1.0f - pRefl) * CosineHemispherePdf(-wiLocal.z);
                float4 tr4 = EvalRgbOrSpd4Sw(scene, mat.k, -1, sw);
                Vec3f wiMir(wiLocal.x, wiLocal.y, -wiLocal.z);
                return make_float4(
                    EvalEonDiffuseScalar(tr4.x, mat.roughness, woLocal, wiMir),
                    EvalEonDiffuseScalar(tr4.y, mat.roughness, woLocal, wiMir),
                    EvalEonDiffuseScalar(tr4.z, mat.roughness, woLocal, wiMir),
                    sw.secondaryTerminated
                        ? 0.0f
                        : EvalEonDiffuseScalar(tr4.w, mat.roughness, woLocal, wiMir));
            }
            return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        float eta1 = (topMedMatId == kAirMediumEntry)
                         ? 1.0f
                         : ResolveIncidentEtaSpectralDev(scene, topMedMatId, sw.lambda[0]);
        float cosO = woLocal.z;
        float rMean = 0.5f * (mat.roughness + mat.roughnessV);
        float f0 = (mat.eta - eta1) / fmaxf(1e-4f, mat.eta + eta1);
        f0 *= f0;
        float fAvg = f0 + (1.0f - f0) * (1.0f / 21.0f);
        float fO = FresnelDielectric(cosO, eta1, mat.eta);
        float4 spec4 = EvalRgbOrSpd4Sw(scene, mat.specular, -1, sw);
        Vec3f s012(spec4.x, spec4.y, spec4.z);
        if (wiLocal.z > 0.0f) {
            float cosI = wiLocal.z;
            float fI = FresnelDielectric(cosI, eta1, mat.eta);
            Vec3f wh = woLocal + wiLocal;
            float whLen2 = LengthSquared(wh);
            float specPdf = 0.0f;
            float specScalar = 0.0f;
            if (whLen2 > 1e-12f) {
                wh = wh / sqrtf(whLen2);
                float woDotWh = Dot(woLocal, wh);
                float ax = RoughnessToAlpha(mat.roughness);
                float ay = RoughnessToAlpha(mat.roughnessV);
                float F = FresnelDielectric(woDotWh, eta1, mat.eta);
                float D = GGX_D(wh, ax, ay);
                float G = GGX_G(woLocal, wiLocal, ax, ay);
                specPdf = PdfGGXVNDF(woLocal, wh, ax, ay) / fmaxf(1e-6f, 4.0f * woDotWh);
                specScalar = F * D * G / (4.0f * cosO * cosI) +
                             EvalKullaContyMultiScatter(Vec3f(fAvg), cosO, cosI, rMean).x;
            }
            if (outPdf != nullptr) {
                *outPdf = Lerp(specProb, pRefl * CosineHemispherePdf(cosI), specPdf);
            }
            float4 alb4 = EvalRgbOrSpd4Sw(scene, mat.albedo, ms.albedoSpdId, sw);
            Vec3f kD012 =
                ComputeReciprocalDiffAtten(cosO, cosI, rMean, s012 * fO, s012 * fI, s012 * fAvg);
            Vec3f out012 = Vec3f(EvalEonDiffuseScalar(alb4.x, mat.roughness, woLocal, wiLocal),
                                 EvalEonDiffuseScalar(alb4.y, mat.roughness, woLocal, wiLocal),
                                 EvalEonDiffuseScalar(alb4.z, mat.roughness, woLocal, wiLocal)) *
                               kD012 +
                           s012 * specScalar;
            float out3 = 0.0f;
            if (!sw.secondaryTerminated) {
                float kD3 = ComputeReciprocalDiffAtten(cosO, cosI, rMean, Vec3f(spec4.w * fO),
                                                       Vec3f(spec4.w * fI), Vec3f(spec4.w * fAvg))
                                .x;
                out3 = EvalEonDiffuseScalar(alb4.w, mat.roughness, woLocal, wiLocal) * kD3 +
                       spec4.w * specScalar;
            }
            return make_float4(out012.x, out012.y, out012.z, out3);
        }
        if (wiLocal.z < 0.0f) {
            float absCosI = -wiLocal.z;
            float fI = FresnelDielectric(absCosI, eta1, mat.eta);
            if (outPdf != nullptr) {
                *outPdf = (1.0f - specProb) * (1.0f - pRefl) * CosineHemispherePdf(absCosI);
            }
            float4 tr4 = EvalRgbOrSpd4Sw(scene, mat.k, -1, sw);
            Vec3f wiMir(wiLocal.x, wiLocal.y, absCosI);
            Vec3f kDT012 =
                ComputeReciprocalDiffAtten(cosO, absCosI, rMean, s012 * fO, s012 * fI, s012 * fAvg);
            float kDT3 = ComputeReciprocalDiffAtten(cosO, absCosI, rMean, Vec3f(spec4.w * fO),
                                                    Vec3f(spec4.w * fI), Vec3f(spec4.w * fAvg))
                             .x;
            return make_float4(
                EvalEonDiffuseScalar(tr4.x, mat.roughness, woLocal, wiMir) * kDT012.x,
                EvalEonDiffuseScalar(tr4.y, mat.roughness, woLocal, wiMir) * kDT012.y,
                EvalEonDiffuseScalar(tr4.z, mat.roughness, woLocal, wiMir) * kDT012.z,
                sw.secondaryTerminated
                    ? 0.0f
                    : EvalEonDiffuseScalar(tr4.w, mat.roughness, woLocal, wiMir) * kDT3);
        }
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    if (!SameHemisphere(woLocal, wiLocal) || wiLocal.z <= 0.0f) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (outPdf != nullptr) *outPdf = CosineHemispherePdf(wiLocal.z);
    GpuMaterialSpectral ms = LookupMaterialSpectral(scene, matId);
    float4 alb4 = EvalRgbOrSpd4Sw(scene, mat.albedo, ms.albedoSpdId, sw);
    return make_float4(EvalEonDiffuseScalar(alb4.x, mat.roughness, woLocal, wiLocal),
                       EvalEonDiffuseScalar(alb4.y, mat.roughness, woLocal, wiLocal),
                       EvalEonDiffuseScalar(alb4.z, mat.roughness, woLocal, wiLocal),
                       sw.secondaryTerminated
                           ? 0.0f
                           : EvalEonDiffuseScalar(alb4.w, mat.roughness, woLocal, wiLocal));
}

PBRT_HD_NOINLINE SpectralBsdfEval EvalGlossyBsdfSpectral4Impl(
    const DeviceSceneView& scene, const GpuMaterial& mat, uint32_t matId, Vec3f woLocal,
    Vec3f wiLocal, float encodedHeroLambda, const GpuMaterialExt* matExtOverride,
    uint32_t topMedMatId, float diffSplitScale) {
    SpectralBsdfEval res{make_float4(0.0f, 0.0f, 0.0f, 0.0f), 0.0f};
    if (!SameHemisphere(woLocal, wiLocal) || woLocal.z <= 0.0f || wiLocal.z <= 0.0f) {
        return res;
    }

    SampledWavelengths sw{};
    ReconstructHeroWavelengths(encodedHeroLambda, &sw);

    GpuMaterialSpectral ms = LookupMaterialSpectral(scene, matId);
    auto type = static_cast<MaterialType>(mat.type);
    if (type == MaterialType::kMetal && mat.roughness < 0.005f && mat.roughnessV < 0.005f) {
        return res;
    }

    Vec3f wh = woLocal + wiLocal;
    float whLen2 = LengthSquared(wh);
    if (whLen2 <= 1e-12f) return res;
    wh = wh / sqrtf(whLen2);

    float ax = RoughnessToAlpha(mat.roughness);
    float ay = RoughnessToAlpha(mat.roughnessV);
    float D = GGX_D(wh, ax, ay);
    float G = GGX_G(woLocal, wiLocal, ax, ay);
    float cosO = woLocal.z;
    float cosI = wiLocal.z;
    float woDotWh = Dot(woLocal, wh);
    float vndfPdf = PdfGGXVNDF(woLocal, wh, ax, ay);
    float specPdf = vndfPdf / fmaxf(1e-6f, 4.0f * woDotWh);
    float rMean = 0.5f * (mat.roughness + mat.roughnessV);
    float specGeom = D * G / (4.0f * cosO * cosI);
    float eta1 = (topMedMatId == kAirMediumEntry)
                     ? 1.0f
                     : ResolveIncidentEtaSpectralDev(scene, topMedMatId, sw.lambda[0]);

    if (type == MaterialType::kMetal) {
        float msProb = (rMean > 0.02f) ? Clamp(1.0f - LookupGgxE(cosO, rMean), 0.0f, 0.45f) : 0.0f;
        res.pdf = Lerp(msProb, specPdf, CosineHemispherePdf(cosI));
        float4 eta4 = EvalRgbOrSpd4Sw(scene, mat.specular, ms.etaSpdId, sw);
        float4 k4 = EvalRgbOrSpd4Sw(scene, mat.k, ms.kSpdId, sw);

        Vec3f eta012(eta4.x, eta4.y, eta4.z);
        Vec3f k012(k4.x, k4.y, k4.z);
        Vec3f F012 = FresnelConductor(woDotWh, Vec3f(eta1), eta012, k012);
        Vec3f fAvg012 = ComputeConductorFAvg(eta012, k012, eta1);

        float F3 = 0.0f;
        float fAvg3 = 0.0f;
        if (!sw.secondaryTerminated) {
            Vec3f eta3(eta4.w), kk3(k4.w);
            F3 = FresnelConductor(woDotWh, Vec3f(eta1), eta3, kk3).x;
            fAvg3 = ComputeConductorFAvg(eta3, kk3, eta1).x;
        }
        if (mat.iridescence > 1e-4f) {
            float irid = Clamp(mat.iridescence, 0.0f, 1.0f);
            float4 lam4 = make_float4(sw.lambda[0], sw.lambda[1], sw.lambda[2], sw.lambda[3]);
            float4 fIrid4 = EvalThinFilmMetalSpectral4(
                scene, topMedMatId, woDotWh, mat.iridescenceIor, mat.iridescenceThicknessNm, eta4,
                k4, lam4, sw.secondaryTerminated);
            float4 fIridAvg4 = EvalThinFilmMetalSpectral4(
                scene, topMedMatId, 0.667f, mat.iridescenceIor, mat.iridescenceThicknessNm, eta4,
                k4, lam4, sw.secondaryTerminated);
            F012 = Lerp(irid, F012, Vec3f(fIrid4.x, fIrid4.y, fIrid4.z));
            fAvg012 = Lerp(irid, fAvg012, Vec3f(fIridAvg4.x, fIridAvg4.y, fIridAvg4.z));
            if (!sw.secondaryTerminated) {
                F3 = Lerp(irid, F3, fIrid4.w);
                fAvg3 = Lerp(irid, fAvg3, fIridAvg4.w);
            }
        }
        Vec3f fMs012 = EvalKullaContyMultiScatter(fAvg012, cosO, cosI, rMean);
        Vec3f out012 = F012 * specGeom + fMs012;
        float out3 = 0.0f;
        if (!sw.secondaryTerminated) {
            float fMs3 = EvalKullaContyMultiScatter(Vec3f(fAvg3), cosO, cosI, rMean).x;
            out3 = F3 * specGeom + fMs3;
        }
        res.f4 = make_float4(out012.x, out012.y, out012.z, out3);
        return res;
    }

    float4 alb4 = EvalRgbOrSpd4Sw(scene, mat.albedo, ms.albedoSpdId, sw);
    float4 spec4 = EvalRgbOrSpd4Sw(scene, mat.specular, -1, sw);

    if (type == MaterialType::kPlastic) {
        float Fbase = FresnelDielectric(woDotWh, eta1, mat.eta);
        float f0 = (mat.eta - eta1) / fmaxf(1e-4f, mat.eta + eta1);
        f0 *= f0;
        float fAvg = f0 + (1.0f - f0) * (1.0f / 21.0f);
        float fOBase = FresnelDielectric(cosO, eta1, mat.eta);
        float fIBase = FresnelDielectric(cosI, eta1, mat.eta);
        Vec3f F012(Fbase);
        float F3 = Fbase;
        Vec3f fMO012(fOBase);
        Vec3f fMI012(fIBase);
        float fMO3 = fOBase;
        float fMI3 = fIBase;
        if (mat.iridescence > 1e-4f) {
            float irid = Clamp(mat.iridescence, 0.0f, 1.0f);
            float4 lam4 = make_float4(sw.lambda[0], sw.lambda[1], sw.lambda[2], sw.lambda[3]);
            float4 fIrid4 = EvalThinFilmDielectricSpectral4(
                scene, topMedMatId, woDotWh, mat.iridescenceIor, mat.iridescenceThicknessNm,
                mat.eta, lam4, sw.secondaryTerminated);
            F012 = Lerp(irid, F012, Vec3f(fIrid4.x, fIrid4.y, fIrid4.z));
            F3 = Lerp(irid, F3, fIrid4.w);
            fMO012 = Max(fMO012, F012);
            fMI012 = Max(fMI012, F012);
            fMO3 = fmaxf(fMO3, F3);
            fMI3 = fmaxf(fMI3, F3);
        }
        float msScalar = EvalKullaContyMultiScatter(Vec3f(fAvg), cosO, cosI, rMean).x;
        float specProb = GlossySpecProb(mat);
        res.pdf = Lerp(specProb, CosineHemispherePdf(cosI), specPdf);

        Vec3f s012(spec4.x, spec4.y, spec4.z);
        Vec3f a012(alb4.x, alb4.y, alb4.z);
        Vec3f kD012 = ComputeReciprocalDiffAtten(cosO, cosI, rMean, s012 * fMO012, s012 * fMI012,
                                                 s012 * fAvg);
        Vec3f out012 = Vec3f(EvalEonDiffuseScalar(a012.x, mat.roughness, woLocal, wiLocal),
                             EvalEonDiffuseScalar(a012.y, mat.roughness, woLocal, wiLocal),
                             EvalEonDiffuseScalar(a012.z, mat.roughness, woLocal, wiLocal)) *
                           kD012 +
                       s012 * (F012 * specGeom + Vec3f(msScalar));
        float out3 = 0.0f;
        if (!sw.secondaryTerminated) {
            float kD3 = ComputeReciprocalDiffAtten(cosO, cosI, rMean, Vec3f(spec4.w * fMO3),
                                                   Vec3f(spec4.w * fMI3), Vec3f(spec4.w * fAvg))
                            .x;
            out3 = EvalEonDiffuseScalar(alb4.w, mat.roughness, woLocal, wiLocal) * kD3 +
                   spec4.w * (F3 * specGeom + msScalar);
        }
        res.f4 = make_float4(out012.x, out012.y, out012.z, out3);
        return res;
    }

    if (type == MaterialType::kSubstrate) {
        float specProb = GlossySpecProb(mat);
        res.pdf = Lerp(specProb, CosineHemispherePdf(cosI), specPdf);
        float diffG = (28.0f / (23.0f * kPi)) * (1.0f - SchlickPow5(0.5f * cosI)) *
                      (1.0f - SchlickPow5(0.5f * cosO));
        float schWh = SchlickPow5(woDotWh);
        auto evalSub = [&](float a, float s) -> float {
            float fAvgS = s + (1.0f - s) * (1.0f / 21.0f);
            float fMsS = EvalKullaContyMultiScatter(Vec3f(fAvgS), cosO, cosI, rMean).x;
            return a * (1.0f - s) * diffG + (s + (1.0f - s) * schWh) * specGeom + fMsS;
        };
        float o3 = sw.secondaryTerminated ? 0.0f : evalSub(alb4.w, spec4.w);
        res.f4 = make_float4(evalSub(alb4.x, spec4.x), evalSub(alb4.y, spec4.y),
                             evalSub(alb4.z, spec4.z), o3);
        return res;
    }

    // kPrincipled: EON + F82 + LTC sheen + extended clearcoat + monochromatic Airy thin-film
    const GpuMaterialExt* matExt =
        (matExtOverride != nullptr)
            ? matExtOverride
            : ((scene.materialExt != nullptr && (mat.flags & kMatFlagHasExt) != 0u)
                   ? &scene.materialExt[matId]
                   : nullptr);
    float m = Clamp(mat.metallic, 0.0f, 1.0f);
    float f0Base = (mat.eta - eta1) / fmaxf(1e-4f, mat.eta + eta1);
    f0Base *= f0Base;
    float specFac = Clamp(mat.specularFactor, 0.0f, 1.0f);
    float tintFac = (matExt != nullptr) ? Clamp(matExt->specularTintFactor, 0.0f, 1.0f) : 1.0f;
    float schWh = SchlickPow5(woDotWh);
    float schO = SchlickPow5(cosO);
    float schI = SchlickPow5(cosI);

    float eO = LookupGgxE(cosO, rMean);
    float eI = LookupGgxE(cosI, rMean);
    float msGeom = 0.0f;
    float eAvgMs = 1.0f;
    if (rMean > 0.02f) {
        eAvgMs = LookupGgxEAvg(rMean);
        msGeom = (1.0f - eO) * (1.0f - eI) / (kPi * fmaxf(1e-4f, 1.0f - eAvgMs));
    }

    float4 fIridSpec4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (mat.iridescence > 1e-4f) {
        float4 lam4 = make_float4(sw.lambda[0], sw.lambda[1], sw.lambda[2], sw.lambda[3]);
        fIridSpec4 = EvalThinFilmPrincipledSpectral4(
            scene, topMedMatId, woDotWh, mat.iridescenceIor, mat.iridescenceThicknessNm, mat.eta, m,
            alb4, lam4, sw.secondaryTerminated);
    }

    Vec3f a012(alb4.x, alb4.y, alb4.z);
    Vec3f s012(spec4.x, spec4.y, spec4.z);
    Vec3f dF0_012 = Min(Vec3f(f0Base) * s012, Vec3f(1.0f)) * specFac;
    Vec3f f82Tint012 = Lerp(tintFac, Vec3f(1.0f), ClampVec(s012, 0.0f, 1.0f));
    Vec3f F_diel012 = dF0_012 + (Vec3f(specFac) - dF0_012) * schWh;
    Vec3f F_met012 = FresnelF82(woDotWh, a012, f82Tint012);
    Vec3f F012 = Lerp(m, F_diel012, F_met012);
    if (mat.iridescence > 1e-4f) {
        F012 = Lerp(Clamp(mat.iridescence, 0.0f, 1.0f), F012,
                    Vec3f(fIridSpec4.x, fIridSpec4.y, fIridSpec4.z));
    }
    Vec3f fAvgDiel012 = dF0_012 + (Vec3f(specFac) - dF0_012) * (1.0f / 21.0f);
    Vec3f fAvgMet012 = a012 + (Vec3f(1.0f) - a012) * (1.0f / 21.0f);
    Vec3f fMs012 = (rMean > 0.02f) ? Lerp(m, KullaContyFmsFactor(fAvgDiel012, eAvgMs),
                                          KullaContyFmsFactor(fAvgMet012, eAvgMs)) *
                                         msGeom
                                   : Vec3f(0.0f);
    Vec3f fMO = dF0_012 + (Vec3f(specFac) - dF0_012) * schO;
    Vec3f fMI = dF0_012 + (Vec3f(specFac) - dF0_012) * schI;
    if (mat.iridescence > 1e-4f) {
        fMO = Max(fMO, F012);
        fMI = Max(fMI, F012);
    }
    Vec3f specEO012 = Min(Vec3f(0.9999f), fMO * eO + fAvgDiel012 * (1.0f - eO));
    Vec3f specEI012 = Min(Vec3f(0.9999f), fMI * eI + fAvgDiel012 * (1.0f - eI));
    Vec3f kD012 =
        Max(Vec3f(0.0f), (Vec3f(1.0f) - specEO012) * (Vec3f(1.0f) - specEI012) /
                             Max(Vec3f(1e-4f), Vec3f(1.0f) - Min(Vec3f(0.9999f), fAvgDiel012)));
    float diffScale = (1.0f - m) * Clamp(diffSplitScale, 0.0f, 1.0f);
    Vec3f base012 = Vec3f(EvalEonDiffuseScalar(a012.x, mat.roughness, woLocal, wiLocal),
                          EvalEonDiffuseScalar(a012.y, mat.roughness, woLocal, wiLocal),
                          EvalEonDiffuseScalar(a012.z, mat.roughness, woLocal, wiLocal)) *
                        (kD012 * diffScale) +
                    F012 * specGeom + fMs012;

    float base3 = 0.0f;
    if (!sw.secondaryTerminated) {
        float dF0_3 = fminf(f0Base * spec4.w, 1.0f) * specFac;
        float f82_3 = Lerp(tintFac, 1.0f, Clamp(spec4.w, 0.0f, 1.0f));
        float F3 =
            Lerp(m, dF0_3 + (specFac - dF0_3) * schWh, FresnelF82Scalar(woDotWh, alb4.w, f82_3));
        if (mat.iridescence > 1e-4f) {
            F3 = Lerp(Clamp(mat.iridescence, 0.0f, 1.0f), F3, fIridSpec4.w);
        }
        float fAvgDiel3 = dF0_3 + (specFac - dF0_3) * (1.0f / 21.0f);
        float fAvgMet3 = alb4.w + (1.0f - alb4.w) * (1.0f / 21.0f);
        float fMs3 = (rMean > 0.02f) ? Lerp(m, KullaContyFmsFactor(Vec3f(fAvgDiel3), eAvgMs).x,
                                            KullaContyFmsFactor(Vec3f(fAvgMet3), eAvgMs).x) *
                                           msGeom
                                     : 0.0f;
        float fMO3 = dF0_3 + (specFac - dF0_3) * schO;
        float fMI3 = dF0_3 + (specFac - dF0_3) * schI;
        if (mat.iridescence > 1e-4f) {
            fMO3 = fmaxf(fMO3, F3);
            fMI3 = fmaxf(fMI3, F3);
        }
        float specEO3 = fminf(0.9999f, fMO3 * eO + fAvgDiel3 * (1.0f - eO));
        float specEI3 = fminf(0.9999f, fMI3 * eI + fAvgDiel3 * (1.0f - eI));
        float kD3 = fmaxf(0.0f, (1.0f - specEO3) * (1.0f - specEI3) /
                                    fmaxf(1e-4f, 1.0f - fminf(0.9999f, fAvgDiel3)));
        base3 = EvalEonDiffuseScalar(alb4.w, mat.roughness, woLocal, wiLocal) * (kD3 * diffScale) +
                F3 * specGeom + fMs3;
    }

    float4 out4 = make_float4(base012.x, base012.y, base012.z, base3);
    float specProb = GlossySpecProb(mat);
    float basePdf = Lerp(specProb, CosineHemispherePdf(cosI), specPdf);
    float shProb = SheenProb(mat);
    if (shProb > 0.0f) {
        float sheenPdf = 0.0f;
        float shGeom = EvalLtcSheen(scene.sheenLtcLut, Vec3f(1.0f), mat.sheenRoughness, woLocal,
                                    wiLocal, &sheenPdf)
                           .x;
        float4 sh4 = EvalRgbOrSpd4Sw(scene, mat.sheenColor, -1, sw);
        float shAtten =
            1.0f -
            MaxComponent(mat.sheenColor) *
                fmaxf(SheenDirectionalAlbedoLtc(scene.sheenLtcLut, cosO, mat.sheenRoughness),
                      SheenDirectionalAlbedoLtc(scene.sheenLtcLut, cosI, mat.sheenRoughness));
        float att = Clamp(shAtten, 0.0f, 1.0f);
        out4 = Add4(Scale4(out4, att), Scale4(sh4, shGeom));
        basePdf = Lerp(shProb, basePdf, sheenPdf);
    }

    float ccProb = ClearcoatProb(mat);
    if (ccProb > 0.0f) {
        float cc = Clamp(mat.clearcoat, 0.0f, 1.0f);
        float aCC = RoughnessToAlpha(mat.clearcoatRoughness);
        float coatAniso = (matExt != nullptr) ? Clamp(matExt->coatAnisotropy, -0.95f, 0.95f) : 0.0f;
        float aspect = sqrtf(1.0f - 0.9f * fabsf(coatAniso));
        float axC = fmaxf(1e-4f, (coatAniso >= 0.0f) ? (aCC / aspect) : (aCC * aspect));
        float ayC = fmaxf(1e-4f, (coatAniso >= 0.0f) ? (aCC * aspect) : (aCC / aspect));
        float Dc = GGX_D(wh, axC, ayC);
        float Gc = GGX_G(woLocal, wiLocal, axC, ayC);
        float coatIor = (matExt != nullptr) ? fmaxf(1.01f, matExt->coatIor) : 1.5f;
        float f0Coat = (coatIor - 1.0f) / (coatIor + 1.0f);
        f0Coat *= f0Coat;
        float Fc = f0Coat + (1.0f - f0Coat) * schWh;
        float fCC = cc * Fc * Dc * Gc / (4.0f * cosO * cosI);
        float coatAttenO = cc * (f0Coat + (1.0f - f0Coat) * schO);
        float coatAttenI = cc * (f0Coat + (1.0f - f0Coat) * schI);
        float baseAtten = 1.0f - fmaxf(coatAttenO, coatAttenI);
        float ccPdf = PdfGGXVNDF(woLocal, wh, axC, ayC) / fmaxf(1e-6f, 4.0f * woDotWh);
        res.pdf = Lerp(ccProb, basePdf, ccPdf);
        out4 = Scale4(out4, baseAtten);
        if (matExt != nullptr) {
            Vec3f cCol = Lerp(cc, Vec3f(1.0f), ClampVec(matExt->coatColor, 0.0f, 1.0f));
            float4 cCol4 = EvalRgbOrSpd4Sw(scene, cCol, -1, sw);
            float coatDarken = Clamp(matExt->coatDarkening, 0.0f, 1.0f);
            if (coatDarken > 0.0f) {
                float fAvgCoat = f0Coat + (1.0f - f0Coat) * (1.0f / 21.0f);
                float kr = Clamp(1.0f - (1.0f - fAvgCoat) / (coatIor * coatIor), 0.0f, 0.95f);
                float baseAlb = Clamp(Luminance(mat.albedo), 0.0f, 1.0f);
                float darkenS = baseAlb / fmaxf(1e-4f, 1.0f - kr * (1.0f - baseAlb));
                cCol4 = Scale4(cCol4, Lerp(cc * coatDarken, 1.0f, Clamp(darkenS, 0.0f, 1.0f)));
            }
            out4.x *= cCol4.x;
            out4.y *= cCol4.y;
            out4.z *= cCol4.z;
            out4.w *= cCol4.w;
        }
        out4.x += fCC;
        if (!sw.secondaryTerminated) {
            out4.y += fCC;
            out4.z += fCC;
            out4.w += fCC;
        }
        res.f4 = out4;
        return res;
    }

    res.pdf = basePdf;
    res.f4 = out4;
    return res;
}

PBRT_HD float4 EvalGlossyBsdfSpectral4(const DeviceSceneView& scene, const GpuMaterial& mat,
                                       uint32_t matId, const Vec3f& woLocal, const Vec3f& wiLocal,
                                       const SampledWavelengths& sw, float* outPdf,
                                       const GpuMaterialExt* matExtOverride = nullptr,
                                       float diffSplitScale = 1.0f,
                                       uint64_t packedMedIds = kAirSpectralMediumIds) {
    float encLam = sw.secondaryTerminated ? -sw.lambda[0] : sw.lambda[0];
    SpectralBsdfEval r =
        EvalGlossyBsdfSpectral4Impl(scene, mat, matId, woLocal, wiLocal, encLam, matExtOverride,
                                    UnpackSpectralEtaIMatId(packedMedIds), diffSplitScale);
    if (outPdf != nullptr) *outPdf = r.pdf;
    return r.f4;
}

PBRT_HD_NOINLINE SpectralBsdfEval EvalGlassMirrorBsdfSpectral4Impl(
    const DeviceSceneView& scene, const GpuMaterial& mat, uint32_t matId, Vec3f woLocal,
    Vec3f wiLocal, float encodedHeroLambda, float etaI0, float etaT0, uint64_t packedMedIds,
    bool entering) {
    SpectralBsdfEval res{make_float4(0.0f, 0.0f, 0.0f, 0.0f), 0.0f};
    if (static_cast<MaterialType>(mat.type) == MaterialType::kMirror ||
        (mat.roughness < 0.005f && mat.roughnessV < 0.005f)) {
        return res;
    }

    SampledWavelengths sw{};
    ReconstructHeroWavelengths(encodedHeroLambda, &sw);

    bool reflect = SameHemisphere(woLocal, wiLocal);
    bool isDisp =
        IsMaterialDispersive(mat, scene.materialSpectral, scene.materialSpectralCount, matId);
    GpuMaterialSpectral ms = LookupMaterialSpectral(scene, matId);
    uint32_t etaIMatId = UnpackSpectralEtaIMatId(packedMedIds);
    uint32_t etaTMatId = UnpackSpectralEtaTMatId(packedMedIds);

    if (mat.iridescence > 1e-4f) {
        bool thinWalled = (mat.flags & kMatFlagThinWalled) != 0u;
        bool ent = (woLocal.z > 0.0f);
        float irid = Clamp(mat.iridescence, 0.0f, 1.0f);
        float4 col4 = reflect ? EvalRgbOrSpd4Sw(scene, mat.specular, -1, sw)
                              : EvalRgbOrSpd4Sw(scene, mat.albedo, ms.albedoSpdId, sw);

        auto evalIdx = [&](int k, float lam, float* pdfPtr) -> float {
            float etaMat =
                isDisp
                    ? EvalDielectricEtaAtLambda(mat, scene.spectralCurves, scene.spectralCurveCount,
                                                scene.spdSamples, scene.materialSpectral,
                                                scene.materialSpectralCount, matId, lam)
                    : mat.eta;
            float etaI = 1.0f;
            float etaT = etaMat;
            if (k == 0 && etaI0 > 0.0f && etaT0 > 0.0f) {
                etaI = etaI0;
                etaT = etaT0;
            } else if (thinWalled) {
                etaI = ResolveIncidentEtaSpectralFromTopMatId(
                    etaIMatId, scene.materials, scene.spectralCurves, scene.spectralCurveCount,
                    scene.spdSamples, scene.materialSpectral, scene.materialSpectralCount, lam);
                etaT = etaMat;
            } else if (isDisp && scene.materials != nullptr &&
                       (etaIMatId != kAirMediumEntry || etaTMatId != kAirMediumEntry)) {
                etaI = ResolveIncidentEtaSpectralFromTopMatId(
                    etaIMatId, scene.materials, scene.spectralCurves, scene.spectralCurveCount,
                    scene.spdSamples, scene.materialSpectral, scene.materialSpectralCount, lam);
                etaT = ResolveIncidentEtaSpectralFromTopMatId(
                    etaTMatId, scene.materials, scene.spectralCurves, scene.spectralCurveCount,
                    scene.spdSamples, scene.materialSpectral, scene.materialSpectralCount, lam);
            } else if (isDisp) {
                etaI = entering ? 1.0f : etaMat;
                etaT = entering ? etaMat : 1.0f;
            } else {
                etaI = (etaI0 > 0.0f) ? etaI0 : (ent ? 1.0f : etaMat);
                etaT = (etaT0 > 0.0f) ? etaT0 : (ent ? etaMat : 1.0f);
            }
            float cosH = ComputeGlassHalfAngleCos(woLocal, wiLocal, etaI, etaT, thinWalled);
            float fOver = 0.0f;
            float pFOver = 0.0f;
            if (cosH > 1e-6f) {
                float fDiel = FresnelDielectric(cosH, etaI, etaT);
                if (thinWalled && fDiel < 1.0f) fDiel = (2.0f * fDiel) / (1.0f + fDiel);
                float fIrid = EvalThinFilmAirySpectralImpl(cosH, etaI, mat.iridescenceIor, etaT,
                                                           0.0f, mat.iridescenceThicknessNm, lam);
                fOver = Clamp(Lerp(irid, fDiel, fIrid), 0.0f, 1.0f);
                if (pdfPtr != nullptr) {
                    Vec3f FvRgb =
                        EvalGlassThinFilmFresnel(cosH, etaI, etaT, thinWalled, mat.iridescence,
                                                 mat.iridescenceIor, mat.iridescenceThicknessNm);
                    pFOver = GlassThinFilmSampleProb(FvRgb);
                }
            }
            return EvalGlassMirrorGeom(mat.roughness, mat.roughnessV, etaMat, mat.flags, woLocal,
                                       wiLocal, pdfPtr, etaI, etaT, scene.dielectricELut,
                                       scene.dielectricEAvgLut, fOver, pFOver);
        };

        float pdf0 = 0.0f;
        float g0 = evalIdx(0, sw.lambda[0], &pdf0);
        res.pdf = pdf0;
        if (sw.secondaryTerminated) {
            res.f4 = make_float4(col4.x * g0, 0.0f, 0.0f, 0.0f);
            return res;
        }
        float g1 = evalIdx(1, sw.lambda[1], nullptr);
        float g2 = evalIdx(2, sw.lambda[2], nullptr);
        float g3 = evalIdx(3, sw.lambda[3], nullptr);
        res.f4 = make_float4(col4.x * g0, col4.y * g1, col4.z * g2, col4.w * g3);
        return res;
    }

    float eta0 =
        isDisp ? EvalDielectricEtaAtLambda(mat, scene.spectralCurves, scene.spectralCurveCount,
                                           scene.spdSamples, scene.materialSpectral,
                                           scene.materialSpectralCount, matId, sw.lambda[0])
               : mat.eta;
    float pdf0 = 0.0f;
    float g0 =
        EvalGlassMirrorGeom(mat.roughness, mat.roughnessV, eta0, mat.flags, woLocal, wiLocal, &pdf0,
                            etaI0, etaT0, scene.dielectricELut, scene.dielectricEAvgLut);
    res.pdf = pdf0;
    if (!isDisp && g0 <= 0.0f && pdf0 <= 0.0f) {
        return res;
    }

    float4 col4 = reflect ? EvalRgbOrSpd4Sw(scene, mat.specular, -1, sw)
                          : EvalRgbOrSpd4Sw(scene, mat.albedo, ms.albedoSpdId, sw);

    if (!isDisp || sw.secondaryTerminated) {
        res.f4 =
            sw.secondaryTerminated ? make_float4(col4.x * g0, 0.0f, 0.0f, 0.0f) : Scale4(col4, g0);
        return res;
    }

    auto evalDisp = [&](float lam) -> float {
        float ek = EvalDielectricEtaAtLambda(mat, scene.spectralCurves, scene.spectralCurveCount,
                                             scene.spdSamples, scene.materialSpectral,
                                             scene.materialSpectralCount, matId, lam);
        float eI = entering ? 1.0f : ek;
        float eT = entering ? ek : 1.0f;
        if (scene.materials != nullptr &&
            (etaIMatId != kAirMediumEntry || etaTMatId != kAirMediumEntry)) {
            eI = ResolveIncidentEtaSpectralFromTopMatId(
                etaIMatId, scene.materials, scene.spectralCurves, scene.spectralCurveCount,
                scene.spdSamples, scene.materialSpectral, scene.materialSpectralCount, lam);
            eT = ResolveIncidentEtaSpectralFromTopMatId(
                etaTMatId, scene.materials, scene.spectralCurves, scene.spectralCurveCount,
                scene.spdSamples, scene.materialSpectral, scene.materialSpectralCount, lam);
        }
        return EvalGlassMirrorGeom(mat.roughness, mat.roughnessV, ek, mat.flags, woLocal, wiLocal,
                                   nullptr, eI, eT, scene.dielectricELut, scene.dielectricEAvgLut);
    };
    float g1 = evalDisp(sw.lambda[1]);
    float g2 = evalDisp(sw.lambda[2]);
    float g3 = evalDisp(sw.lambda[3]);
    res.f4 = make_float4(col4.x * g0, col4.y * g1, col4.z * g2, col4.w * g3);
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

    float4 sig4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (sigmaA0.x > 0.0f || sigmaA0.y > 0.0f || sigmaA0.z > 0.0f) {
        Vec3f tUnit(expf(-sigmaA0.x), expf(-sigmaA0.y), expf(-sigmaA0.z));
        float4 t4 = EvalRgbSpectrum4(rgb2specLut, tUnit, sw.lambda);
        sig4.x = -logf(fmaxf(1e-6f, t4.x));
        if (!sw.secondaryTerminated) {
            sig4.y = -logf(fmaxf(1e-6f, t4.y));
            sig4.z = -logf(fmaxf(1e-6f, t4.z));
            sig4.w = -logf(fmaxf(1e-6f, t4.w));
        }
    }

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

template <bool kIncludeLayered = true>
PBRT_HD float4 EvalSpecialBsdfSpectral4(const DeviceSceneView& scene, const GpuMaterial& mat,
                                        uint32_t matId, const Vec3f& woLocal, const Vec3f& wiLocal,
                                        const SampledWavelengths& sw, uint32_t layerSeed,
                                        float* outPdf,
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
        float encLam = sw.secondaryTerminated ? -sw.lambda[0] : sw.lambda[0];
        SpectralBsdfEval r = EvalHairBsdfSpectral4Impl(scene.rgb2specLut, mat, extPtr, woLocal,
                                                       wiLocal, hairH, encLam);
        if (outPdf != nullptr) *outPdf = r.pdf;
        return r.f4;
    }

    if constexpr (kIncludeLayered) {
        if (type == MaterialType::kLayered) {
            float encLam = sw.secondaryTerminated ? -sw.lambda[0] : sw.lambda[0];
            uint32_t botId = (scene.materials != nullptr && mat.layerBottomMatId != 0xFFFFFFFFu)
                                 ? mat.layerBottomMatId
                                 : matId;
            GpuMaterial botFallback{};
            const GpuMaterial* botPtr =
                (scene.materials != nullptr && mat.layerBottomMatId != 0xFFFFFFFFu)
                    ? &scene.materials[botId]
                    : (botFallback = MakeMatteMaterial(mat.albedo), &botFallback);
            if (static_cast<MaterialType>(botPtr->type) == MaterialType::kLayered) {
                botPtr = ResolveLayeredInnerBottomPtr(*botPtr, scene.materials, &botFallback);
            }
            LayeredSpecCall call{&scene,
                                 &mat,
                                 matId,
                                 botPtr,
                                 botId,
                                 nullptr,
                                 encLam,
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
    return EvalMatteBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, outPdf, topMedMatId);
}

PBRT_HD_NOINLINE float4 EvalPrincipledSssTransSpectral4(const GpuMaterial& mat,
                                                        const Vec3f& woLocal, const Vec3f& wiLocal,
                                                        float4 alb4, float4 spec4, float eta1Eff,
                                                        bool secondaryTerminated) {
    float cosO = woLocal.z;
    float absCosI = -wiLocal.z;
    float rMean = 0.5f * (mat.roughness + mat.roughnessV);
    float f0Base = (mat.eta - eta1Eff) / fmaxf(1e-4f, mat.eta + eta1Eff);
    f0Base *= f0Base;
    float specFac = Clamp(mat.specularFactor, 0.0f, 1.0f);
    Vec3f s012(spec4.x, spec4.y, spec4.z);
    Vec3f dF0_012 = Min(Vec3f(f0Base) * s012, Vec3f(1.0f)) * specFac;
    Vec3f fAvg012 = dF0_012 + (Vec3f(specFac) - dF0_012) * (1.0f / 21.0f);
    Vec3f fMO = dF0_012 + (Vec3f(specFac) - dF0_012) * SchlickPow5(cosO);
    Vec3f fMI = dF0_012 + (Vec3f(specFac) - dF0_012) * SchlickPow5(absCosI);
    Vec3f kDT012 = ComputeReciprocalDiffAtten(cosO, absCosI, rMean, fMO, fMI, fAvg012);
    Vec3f wiMir(wiLocal.x, wiLocal.y, absCosI);
    float fT3 = 0.0f;
    if (!secondaryTerminated) {
        float dF0_3 = fminf(f0Base * spec4.w, 1.0f) * specFac;
        float fAvg3 = dF0_3 + (specFac - dF0_3) * (1.0f / 21.0f);
        float fMO3 = dF0_3 + (specFac - dF0_3) * SchlickPow5(cosO);
        float fMI3 = dF0_3 + (specFac - dF0_3) * SchlickPow5(absCosI);
        float kDT3 =
            ComputeReciprocalDiffAtten(cosO, absCosI, rMean, Vec3f(fMO3), Vec3f(fMI3), Vec3f(fAvg3))
                .x;
        fT3 = EvalEonDiffuseScalar(alb4.w, mat.roughness, woLocal, wiMir) * kDT3;
    }
    return make_float4(EvalEonDiffuseScalar(alb4.x, mat.roughness, woLocal, wiMir) * kDT012.x,
                       EvalEonDiffuseScalar(alb4.y, mat.roughness, woLocal, wiMir) * kDT012.y,
                       EvalEonDiffuseScalar(alb4.z, mat.roughness, woLocal, wiMir) * kDT012.z, fT3);
}

PBRT_HD_NOINLINE float4 EvalPrincipledUberBsdfSpectral4(
    const DeviceSceneView& scene, const GpuMaterial& mat, const GpuMaterialExt& ext, uint32_t matId,
    const Vec3f& woLocal, const Vec3f& wiLocal, const SampledWavelengths& sw, float etaI0,
    float etaT0, float* outPdf, uint64_t packedMedIds = kAirSpectralMediumIds,
    bool entering = true) {
    if (outPdf != nullptr) *outPdf = 0.0f;
    if (fabsf(woLocal.z) < 1e-6f || fabsf(wiLocal.z) < 1e-6f) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float transW = Clamp(ext.transmissionWeight, 0.0f, 1.0f);
    float sssW = Clamp(ext.subsurfaceWeight, 0.0f, 1.0f);
    float m = Clamp(mat.metallic, 0.0f, 1.0f);
    float glassWeight = (1.0f - m) * transW;
    float remWeight = 1.0f - glassWeight;
    float sssTransProb = (1.0f - m) * (1.0f - transW) * sssW * 0.5f;
    float opaqueProb = fmaxf(0.0f, remWeight - sssTransProb);
    float mEff = (remWeight > 1e-6f) ? Clamp(m / remWeight, 0.0f, 1.0f) : 1.0f;

    GpuMaterialSpectral ms = LookupMaterialSpectral(scene, matId);
    float4 alb4 = EvalRgbOrSpd4Sw(scene, mat.albedo, ms.albedoSpdId, sw);
    float4 spec4 = EvalRgbOrSpd4Sw(scene, mat.specular, -1, sw);

    if (woLocal.z <= 0.0f) {
        if (glassWeight <= 1e-5f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float gPdf = 0.0f;
        float4 fg = EvalGlassMirrorBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, etaI0,
                                                 etaT0, packedMedIds, entering, &gPdf);
        if (outPdf != nullptr) *outPdf = gPdf;
        float4 out4 = Scale4(fg, glassWeight);
        return sw.secondaryTerminated ? TerminateSecondary4(out4) : out4;
    }

    if (wiLocal.z > 0.0f) {
        float4 fOpaque = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float opPdf = 0.0f;
        if (remWeight > 1e-5f) {
            GpuMaterial opMat = mat;
            opMat.metallic = mEff;
            fOpaque = EvalGlossyBsdfSpectral4(scene, opMat, matId, woLocal, wiLocal, sw, &opPdf,
                                              &ext, 1.0f - 0.5f * sssW, packedMedIds);
        }
        float4 fGlass = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float gPdf = 0.0f;
        if (glassWeight > 1e-5f) {
            float4 fg = EvalGlassMirrorBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, etaI0,
                                                     etaT0, packedMedIds, entering, &gPdf);
            fGlass = Scale4(fg, glassWeight);
        }
        if (outPdf != nullptr) *outPdf = glassWeight * gPdf + opaqueProb * opPdf;
        float4 out4 = Add4(Scale4(fOpaque, remWeight), fGlass);
        return sw.secondaryTerminated ? TerminateSecondary4(out4) : out4;
    }

    float4 fTotal = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float pdfTotal = 0.0f;
    if (glassWeight > 1e-5f) {
        float gPdf = 0.0f;
        float4 fg = EvalGlassMirrorBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, etaI0,
                                                 etaT0, packedMedIds, entering, &gPdf);
        fTotal = Add4(fTotal, Scale4(fg, glassWeight));
        pdfTotal += glassWeight * gPdf;
    }
    if (sssTransProb > 1e-5f) {
        float eta1Eff = (etaI0 > 0.0f)
                            ? etaI0
                            : ResolveIncidentEtaSpectralDev(
                                  scene, UnpackSpectralEtaIMatId(packedMedIds), sw.lambda[0]);
        float4 fDiffT = EvalPrincipledSssTransSpectral4(mat, woLocal, wiLocal, alb4, spec4, eta1Eff,
                                                        sw.secondaryTerminated);
        fTotal = Add4(fTotal, Scale4(fDiffT, sssTransProb));
        pdfTotal += sssTransProb * CosineHemispherePdf(-wiLocal.z);
    }
    if (outPdf != nullptr) *outPdf = pdfTotal;
    return sw.secondaryTerminated ? TerminateSecondary4(fTotal) : fTotal;
}

template <int kCategoryMode, bool kIncludeLayered = true>
PBRT_HD float4 EvalMaterialBsdfSpectral4(const DeviceSceneView& scene, const GpuMaterial& mat,
                                         uint32_t matId, const Vec3f& woLocal, const Vec3f& wiLocal,
                                         float encodedHeroLambda, uint32_t layerSeed, float etaI0,
                                         float etaT0, uint64_t packedMedIds, bool entering,
                                         float* outPdf,
                                         const GpuMaterialExt* matExtOverride = nullptr,
                                         float hairH = 0.0f) {
    if constexpr (kCategoryMode == 1) {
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
    } else if constexpr (kCategoryMode == 2) {
        (void)layerSeed;
        (void)matExtOverride;
        (void)hairH;
        SpectralBsdfEval r =
            EvalGlassMirrorBsdfSpectral4Impl(scene, mat, matId, woLocal, wiLocal, encodedHeroLambda,
                                             etaI0, etaT0, packedMedIds, entering);
        if (outPdf != nullptr) *outPdf = r.pdf;
        return r.f4;
    } else {
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(encodedHeroLambda, &sw);
        if constexpr (kCategoryMode == 0) {
            (void)layerSeed;
            (void)etaI0;
            (void)etaT0;
            (void)entering;
            (void)matExtOverride;
            (void)hairH;
            return EvalMatteBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, outPdf,
                                          UnpackSpectralEtaIMatId(packedMedIds));
        } else if constexpr (kCategoryMode == 3) {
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
                return EvalPrincipledUberBsdfSpectral4(scene, mat, *extPtr, matId, woLocal, wiLocal,
                                                       sw, etaI0, etaT0, outPdf, packedMedIds,
                                                       entering);
            }
            return EvalSpecialBsdfSpectral4<kIncludeLayered>(scene, mat, matId, woLocal, wiLocal,
                                                             sw, layerSeed, outPdf, packedMedIds,
                                                             extPtr, hairH);
        } else if constexpr (kCategoryMode == 4) {
            (void)layerSeed;
            (void)etaI0;
            (void)etaT0;
            (void)entering;
            (void)hairH;
            if (static_cast<MaterialCategory>(mat.category) == MaterialCategory::kMatte) {
                return EvalMatteBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, outPdf,
                                              UnpackSpectralEtaIMatId(packedMedIds));
            }
            return EvalGlossyBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, outPdf,
                                           matExtOverride, 1.0f, packedMedIds);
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
                return EvalPrincipledUberBsdfSpectral4(scene, mat, *extPtr, matId, woLocal, wiLocal,
                                                       sw, etaI0, etaT0, outPdf, packedMedIds,
                                                       entering);
            }
            if (cat == MaterialCategory::kGlassMirror) {
                return EvalGlassMirrorBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, etaI0,
                                                    etaT0, packedMedIds, entering, outPdf);
            }
            if (type == MaterialType::kHair ||
                (kIncludeLayered && type == MaterialType::kLayered)) {
                return EvalSpecialBsdfSpectral4<kIncludeLayered>(scene, mat, matId, woLocal,
                                                                 wiLocal, sw, layerSeed, outPdf,
                                                                 packedMedIds, extPtr, hairH);
            }
            if (cat == MaterialCategory::kGlossy || type == MaterialType::kPrincipled) {
                return EvalGlossyBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, outPdf,
                                               extPtr, 1.0f, packedMedIds);
            }
            return EvalMatteBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, outPdf,
                                          UnpackSpectralEtaIMatId(packedMedIds));
        }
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
                if (thinWalled) {
                    etaI = ResolveIncidentEtaSpectralFromTopMatId(
                        etaIMatId, scene.materials, scene.spectralCurves, scene.spectralCurveCount,
                        scene.spdSamples, scene.materialSpectral, scene.materialSpectralCount, lam);
                    etaT = EvalDielectricEtaAtLambda(
                        mat, scene.spectralCurves, scene.spectralCurveCount, scene.spdSamples,
                        scene.materialSpectral, scene.materialSpectralCount, matId, lam);
                } else if (etaIMatId != kAirMediumEntry || etaTMatId != kAirMediumEntry) {
                    etaI = ResolveIncidentEtaSpectralFromTopMatId(
                        etaIMatId, scene.materials, scene.spectralCurves, scene.spectralCurveCount,
                        scene.spdSamples, scene.materialSpectral, scene.materialSpectralCount, lam);
                    etaT = ResolveIncidentEtaSpectralFromTopMatId(
                        etaTMatId, scene.materials, scene.spectralCurves, scene.spectralCurveCount,
                        scene.spdSamples, scene.materialSpectral, scene.materialSpectralCount, lam);
                } else {
                    float ek = EvalDielectricEtaAtLambda(
                        mat, scene.spectralCurves, scene.spectralCurveCount, scene.spdSamples,
                        scene.materialSpectral, scene.materialSpectralCount, matId, lam);
                    etaI = entering ? 1.0f : ek;
                    etaT = entering ? ek : 1.0f;
                }
            }
            float fDiel = FresnelDielectric(cosO, etaI, etaT);
            if (thinWalled && fDiel < 1.0f) fDiel = (2.0f * fDiel) / (1.0f + fDiel);
            float fIrid = EvalThinFilmAirySpectralImpl(cosO, etaI, mat.iridescenceIor, etaT, 0.0f,
                                                       mat.iridescenceThicknessNm, lam);
            float Fk = Clamp(Lerp(irid, fDiel, fIrid), 0.0f, 1.0f);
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
        float ek = EvalDielectricEtaAtLambda(mat, scene.spectralCurves, scene.spectralCurveCount,
                                             scene.spdSamples, scene.materialSpectral,
                                             scene.materialSpectralCount, matId, lam);
        float eI = entering ? 1.0f : ek;
        float eT = entering ? ek : 1.0f;
        if (scene.materials != nullptr &&
            (etaIMatId != kAirMediumEntry || etaTMatId != kAirMediumEntry)) {
            eI = ResolveIncidentEtaSpectralFromTopMatId(
                etaIMatId, scene.materials, scene.spectralCurves, scene.spectralCurveCount,
                scene.spdSamples, scene.materialSpectral, scene.materialSpectralCount, lam);
            eT = ResolveIncidentEtaSpectralFromTopMatId(
                etaTMatId, scene.materials, scene.spectralCurves, scene.spectralCurveCount,
                scene.spdSamples, scene.materialSpectral, scene.materialSpectralCount, lam);
        }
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
                                                  float encodedHeroLambda) {
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(encodedHeroLambda, &sw);
    GpuMaterialSpectral ms = LookupMaterialSpectral(scene, matId);
    float4 eta4 = EvalRgbOrSpd4Sw(scene, mat.specular, ms.etaSpdId, sw);
    float4 k4 = EvalRgbOrSpd4Sw(scene, mat.k, ms.kSpdId, sw);
    float cosO = fmaxf(1e-6f, fabsf(cosOIn));
    uint32_t topMedMatId = UnpackSpectralEtaIMatId(packedMedIds);
    float eta1 = (topMedMatId == kAirMediumEntry)
                     ? 1.0f
                     : ResolveIncidentEtaSpectralDev(scene, topMedMatId, sw.lambda[0]);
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
                                                   sw.secondaryTerminated);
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

PBRT_HD float4 LiftLayeredSigmaA4(const DeviceSceneView& scene, const Vec3f& sigmaA,
                                  const SampledWavelengths& sw) {
    if (sigmaA.x <= 1e-7f && sigmaA.y <= 1e-7f && sigmaA.z <= 1e-7f) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    Vec3f tUnit(expf(-fmaxf(0.0f, sigmaA.x)), expf(-fmaxf(0.0f, sigmaA.y)),
                expf(-fmaxf(0.0f, sigmaA.z)));
    if (scene.rgb2specLut != nullptr) {
        float4 t4 = EvalRgbSpectrum4(scene.rgb2specLut, tUnit, sw.lambda);
        return make_float4(-logf(fmaxf(1e-6f, t4.x)),
                           sw.secondaryTerminated ? 0.0f : -logf(fmaxf(1e-6f, t4.y)),
                           sw.secondaryTerminated ? 0.0f : -logf(fmaxf(1e-6f, t4.z)),
                           sw.secondaryTerminated ? 0.0f : -logf(fmaxf(1e-6f, t4.w)));
    }
    float s = fmaxf(0.0f, Luminance(sigmaA));
    return sw.secondaryTerminated ? make_float4(s, 0.0f, 0.0f, 0.0f) : make_float4(s, s, s, s);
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
        float fi = EvalThinFilmAirySpectralImpl(cosTheta, etaI, topMat.iridescenceIor, etaT, 0.0f,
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
    if (topMat.iridescence <= 1e-4f) {
        float g =
            EvalGlassMirrorGeom(topMat.roughness, topMat.roughnessV, eta2, gFlags, wo, wi, nullptr,
                                etaI, etaT, scene.dielectricELut, scene.dielectricEAvgLut);
        return sw.secondaryTerminated ? make_float4(g, 0.0f, 0.0f, 0.0f) : make_float4(g, g, g, g);
    }
    float cosH = ComputeGlassHalfAngleCos(wo, wi, etaI, etaT, matched);
    float4 F4 = (cosH > 1e-6f) ? EvalLayeredTopFresnelSpectral4(cosH, etaI, etaT, topMat, sw)
                               : make_float4(-1.0f, -1.0f, -1.0f, -1.0f);
    float pF = -1.0f;
    if (cosH > 1e-6f) {
        Vec3f fvRgb =
            EvalGlassThinFilmFresnel(cosH, etaI, etaT, matched, topMat.iridescence,
                                     topMat.iridescenceIor, topMat.iridescenceThicknessNm);
        pF = GlassThinFilmSampleProb(fvRgb);
    }
    auto evalLane = [&](float fOver) -> float {
        return EvalGlassMirrorGeom(topMat.roughness, topMat.roughnessV, eta2, gFlags, wo, wi,
                                   nullptr, etaI, etaT, scene.dielectricELut,
                                   scene.dielectricEAvgLut, fOver, pF);
    };
    float g0 = evalLane(F4.x);
    if (sw.secondaryTerminated) return make_float4(g0, 0.0f, 0.0f, 0.0f);
    return make_float4(g0, evalLane(F4.y), evalLane(F4.z), evalLane(F4.w));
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
        bool entering = (wo.z > 0.0f);
        float bEta = fmaxf(1.0f, botMat.eta);
        float bEtaI = entering ? etaIn : bEta;
        float bEtaT = entering ? bEta : etaIn;
        bool matched = (fabsf(bEtaI - bEtaT) <= 1e-4f);
        if (matched && botMat.iridescence <= 1e-4f) {
            return out;
        }
        GpuMaterial gMat = botMat;
        if (matched) gMat.flags |= kMatFlagThinWalled;
        out.f4 = EvalGlassMirrorBsdfSpectral4(scene, gMat, botId, wo, wi, sw, bEtaI, bEtaT,
                                              kAirSpectralMediumIds, entering, &out.pdf);
        return out;
    }
    if (bType == MaterialType::kMatte || bType == MaterialType::kTranslucent) {
        out.f4 = EvalMatteBsdfSpectral4(scene, botMat, botId, wo, wi, sw, &out.pdf);
        return out;
    }
    if (bType == MaterialType::kPrincipled && botExt != nullptr &&
        (botExt->transmissionWeight > 1e-5f || botExt->subsurfaceWeight > 1e-5f)) {
        bool entering = (wo.z > 0.0f);
        float bEta = fmaxf(1.0f, botMat.eta);
        float bEtaI = entering ? etaIn : bEta;
        float bEtaT = entering ? bEta : etaIn;
        out.f4 = EvalPrincipledUberBsdfSpectral4(scene, botMat, *botExt, botId, wo, wi, sw, bEtaI,
                                                 bEtaT, &out.pdf, kAirSpectralMediumIds, entering);
        return out;
    }
    if (bType == MaterialType::kMetal) {
        if (!SameHemisphere(wo, wi) || wo.z <= 0.0f || wi.z <= 0.0f ||
            (botMat.roughness < 0.005f && botMat.roughnessV < 0.005f)) {
            return out;
        }
        Vec3f wh = wo + wi;
        float whLen2 = LengthSquared(wh);
        if (whLen2 <= 1e-12f) return out;
        wh = wh / sqrtf(whLen2);
        float ax = RoughnessToAlpha(botMat.roughness);
        float ay = RoughnessToAlpha(botMat.roughnessV);
        float D = GGX_D(wh, ax, ay);
        float G = GGX_G(wo, wi, ax, ay);
        float cosO = wo.z;
        float cosI = wi.z;
        float woDotWh = Dot(wo, wh);
        float specPdf = PdfGGXVNDF(wo, wh, ax, ay) / fmaxf(1e-6f, 4.0f * woDotWh);
        float rMean = 0.5f * (botMat.roughness + botMat.roughnessV);
        float msProb = (rMean > 0.02f) ? Clamp(1.0f - LookupGgxE(cosO, rMean), 0.0f, 0.45f) : 0.0f;
        out.pdf = Lerp(msProb, specPdf, CosineHemispherePdf(cosI));
        float specGeom = D * G / (4.0f * cosO * cosI);
        GpuMaterialSpectral ms = LookupMaterialSpectral(scene, botId);
        float4 eta4 = EvalRgbOrSpd4Sw(scene, botMat.specular, ms.etaSpdId, sw);
        float4 k4 = EvalRgbOrSpd4Sw(scene, botMat.k, ms.kSpdId, sw);
        Vec3f e012(eta4.x, eta4.y, eta4.z);
        Vec3f k012(k4.x, k4.y, k4.z);
        Vec3f f012 =
            FresnelConductor(woDotWh, Vec3f(etaIn), e012, k012) * specGeom +
            EvalKullaContyMultiScatter(ComputeConductorFAvg(e012, k012, etaIn), cosO, cosI, rMean);
        float f3 = 0.0f;
        if (!sw.secondaryTerminated) {
            Vec3f e3(eta4.w), kk3(k4.w);
            f3 = FresnelConductor(woDotWh, Vec3f(etaIn), e3, kk3).x * specGeom +
                 EvalKullaContyMultiScatter(ComputeConductorFAvg(e3, kk3, etaIn), cosO, cosI, rMean)
                     .x;
        }
        out.f4 = make_float4(f012.x, f012.y, f012.z, f3);
        return out;
    }
    if (bType == MaterialType::kPlastic || bType == MaterialType::kSubstrate ||
        bType == MaterialType::kPrincipled) {
        out.f4 = EvalGlossyBsdfSpectral4(scene, botMat, botId, wo, wi, sw, &out.pdf, botExt, 1.0f,
                                         kAirSpectralMediumIds);
        return out;
    }
    out.f4 = EvalMatteBsdfSpectral4(scene, botMat, botId, wo, wi, sw, &out.pdf);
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
        GpuMaterialSpectral ms = LookupMaterialSpectral(scene, botId);
        float4 eta4 = EvalRgbOrSpd4Sw(scene, botMat.specular, ms.etaSpdId, sw);
        float4 k4 = EvalRgbOrSpd4Sw(scene, botMat.k, ms.kSpdId, sw);
        float cosO = fmaxf(1e-6f, fabsf(wo.z));
        Vec3f f012 = FresnelConductor(cosO, Vec3f(etaIn), Vec3f(eta4.x, eta4.y, eta4.z),
                                      Vec3f(k4.x, k4.y, k4.z));
        float f3 = sw.secondaryTerminated
                       ? 0.0f
                       : FresnelConductor(cosO, Vec3f(etaIn), Vec3f(eta4.w), Vec3f(k4.w)).x;
        out.w4 = make_float4(f012.x, f012.y, f012.z, f3);
        return out;
    }
    if (bType == MaterialType::kGlass) {
        bool entering = (wo.z > 0.0f);
        float bEta = fmaxf(1.0f, botMat.eta);
        float bEtaI = entering ? etaIn : bEta;
        float bEtaT = entering ? bEta : etaIn;
        bool matched = (fabsf(bEtaI - bEtaT) <= 1e-4f);
        if (matched && botMat.iridescence <= 1e-4f) {
            GpuMaterialSpectral bMs = LookupMaterialSpectral(scene, botId);
            out.w4 = EvalRgbOrSpd4Sw(scene, botMat.albedo, bMs.albedoSpdId, sw);
            return out;
        }
        GpuMaterial gMat = botMat;
        if (matched) gMat.flags |= kMatFlagThinWalled;
        DeltaWeightResult dr = EvalDeltaGlassWeight4Impl(
            scene, gMat, botId, wo, out.bs.isTransmission, kAirSpectralMediumIds, entering, false,
            bEtaI, bEtaT, encodedHeroLambda);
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

PBRT_HD_NOINLINE SpectralBsdfEval EvalLayeredBsdfSpectral4Impl(const LayeredSpecCall* call,
                                                               Vec3f woLocal, Vec3f wiLocal) {
    SpectralBsdfEval res{make_float4(0.0f, 0.0f, 0.0f, 0.0f), 0.0f};
    if (fabsf(woLocal.z) <= 1e-6f || fabsf(wiLocal.z) <= 1e-6f || call->botMatOverride == nullptr) {
        return res;
    }

    const DeviceSceneView& scene = *call->scene;
    const GpuMaterial& topMat = *call->topMat;
    const GpuMaterial& botMat = *call->botMatOverride;
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(call->encodedHeroLambda, &sw);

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
            : fmaxf(1.0f, ResolveIncidentEtaSpectralDev(scene, call->topMedMatId, sw.lambda[0]));
    float eta2 = fmaxf(1.0f, topMat.eta);

    LayeredSpecCtx sctx{
        &scene, &topMat, &botMat, botExt, &sw, botId, eta1, eta2, call->encodedHeroLambda};

    if (LayeredShouldCollapse(topMat, eta1)) {
        return EvalLayeredBottomSpectral4(&sctx, woLocal, wiLocal, eta1);
    }

    res.pdf = PdfLayeredSpecHelper(&sctx, woLocal, wiLocal);

    bool enterTop = (woLocal.z > 0.0f);
    bool exitTop = (wiLocal.z > 0.0f);
    bool botTrans = IsLeafBottomTransmissive(botMat, botExt);
    if ((!enterTop || !exitTop) && !botTrans) {
        res.pdf = 0.0f;
        return res;
    }

    bool topMatchedIor = (fabsf(eta2 - eta1) <= 1e-4f);
    bool topHasIrid = (topMat.iridescence > 1e-4f);
    bool topSmooth = IsLayeredTopSmooth(topMat, eta1, eta2);
    bool botDelta = IsLeafBottomPureDelta(botMat);
    if (topSmooth && botDelta) {
        res.pdf = 0.0f;
        return res;
    }

    float4 sig4 = LiftLayeredSigmaA4(scene, Max(topMat.attenuationSigma, Vec3f(0.0f)), sw);
    int nSamplesEff = (call->nSamples > 0) ? call->nSamples : 1;
    int maxDepthEff = (call->maxDepth > 0) ? call->maxDepth : 1;
    auto bType = static_cast<MaterialType>(botMat.type);
    bool botSmoothGlass =
        (bType == MaterialType::kGlass) &&
        ((botMat.roughness < 0.005f && botMat.roughnessV < 0.005f) ||
         (fabsf(fmaxf(1.0f, botMat.eta) - eta2) <= 1e-4f && botMat.iridescence <= 1e-4f));

    float4 fDirect = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (enterTop && exitTop && !topSmooth) {
        fDirect = Add4(fDirect, EvalLayeredTopInterfaceSpectral4(&sctx, woLocal, wiLocal));
    } else if (!enterTop && !exitTop && !botDelta) {
        fDirect = Add4(fDirect, EvalLayeredBottomSpectral4(&sctx, woLocal, wiLocal, eta2).f4);
    }

    bool hasSmoothExit = false;
    Vec3f wSmoothExit(0.0f);
    float4 smoothExitTrans = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (exitTop && topSmooth) {
        if (topMatchedIor && !topHasIrid) {
            wSmoothExit = wiLocal;
            smoothExitTrans = OnesSpectral4(sw.secondaryTerminated);
            hasSmoothExit = true;
        } else {
            Vec3f wDown;
            if (Refract(wiLocal, Normal3f(0.0f, 0.0f, 1.0f), eta1 / eta2, &wDown) &&
                wDown.z < -1e-6f) {
                wSmoothExit = -wDown;
                float4 fI4 = EvalLayeredTopFresnelSpectral4(wiLocal.z, eta1, eta2, topMat, sw);
                smoothExitTrans = OneMinusSpectral4(fI4, sw.secondaryTerminated);
                hasSmoothExit = true;
            }
        }
    } else if (!exitTop && botSmoothGlass) {
        float bEta = fmaxf(1.0f, botMat.eta);
        GpuMaterialSpectral bMs = LookupMaterialSpectral(scene, botId);
        float4 bAlb4 = EvalRgbOrSpd4Sw(scene, botMat.albedo, bMs.albedoSpdId, sw);
        if (fabsf(bEta - eta2) <= 1e-4f && botMat.iridescence <= 1e-4f) {
            wSmoothExit = wiLocal;
            smoothExitTrans = bAlb4;
            hasSmoothExit = true;
        } else {
            Vec3f wUp;
            if (Refract(wiLocal, Normal3f(0.0f, 0.0f, -1.0f), bEta / eta2, &wUp) && wUp.z > 1e-6f) {
                wSmoothExit = -wUp;
                float4 fB4 =
                    EvalLayeredTopFresnelSpectral4(fabsf(wiLocal.z), bEta, eta2, botMat, sw);
                smoothExitTrans = Mul4(bAlb4, OneMinusSpectral4(fB4, sw.secondaryTerminated));
                hasSmoothExit = true;
            }
        }
    }

    if (enterTop && !exitTop && hasSmoothExit && !topSmooth) {
        float4 fT4 = EvalLayeredTopInterfaceSpectral4(&sctx, woLocal, wSmoothExit);
        float4 trOut = LayeredTransmittance4(sig4, topMat.layerThickness, fabsf(wSmoothExit.z),
                                             sw.secondaryTerminated);
        fDirect = Add4(fDirect, Mul4(Mul4(fT4, trOut), smoothExitTrans));
    } else if (!enterTop && exitTop && hasSmoothExit && !botSmoothGlass) {
        float4 fB4 = EvalLayeredBottomSpectral4(&sctx, woLocal, wSmoothExit, eta2).f4;
        float4 trOut = LayeredTransmittance4(sig4, topMat.layerThickness, fabsf(wSmoothExit.z),
                                             sw.secondaryTerminated);
        fDirect = Add4(fDirect, Mul4(Mul4(fB4, trOut), smoothExitTrans));
    }

    float4 fWalk = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int sIdx = 0; sIdx < nSamplesEff; ++sIdx) {
        LayeredRng rng(call->layerSeed ^ (static_cast<uint32_t>(sIdx) * 0x9E3779B9u + 0x517CC1B7u));
        Vec3f w(0.0f);
        float4 beta4 = OnesSpectral4(sw.secondaryTerminated);
        bool atTop = false;

        if (enterTop) {
            if (topSmooth) {
                if (topMatchedIor && !topHasIrid) {
                    w = -woLocal;
                } else {
                    if (!Refract(woLocal, Normal3f(0.0f, 0.0f, 1.0f), eta1 / eta2, &w) ||
                        w.z >= -1e-6f) {
                        continue;
                    }
                    float4 fO4 = EvalLayeredTopFresnelSpectral4(woLocal.z, eta1, eta2, topMat, sw);
                    beta4 = Scale4(OneMinusSpectral4(fO4, sw.secondaryTerminated),
                                   (eta1 * eta1) / (eta2 * eta2));
                }
            } else {
                SpectralLayeredSample st =
                    SampleLayeredTopSpectral4(&sctx, woLocal, rng.Next2D(), rng.NextFloat());
                if (!st.bs.valid || !st.bs.isTransmission || st.bs.wiLocal.z >= -1e-6f) continue;
                w = st.bs.wiLocal;
                beta4 = st.w4;
            }
            atTop = false;
        } else {
            if (botSmoothGlass) {
                float bEta = fmaxf(1.0f, botMat.eta);
                GpuMaterialSpectral bMs = LookupMaterialSpectral(scene, botId);
                float4 bAlb4 = EvalRgbOrSpd4Sw(scene, botMat.albedo, bMs.albedoSpdId, sw);
                if (fabsf(bEta - eta2) <= 1e-4f && botMat.iridescence <= 1e-4f) {
                    w = -woLocal;
                    beta4 = bAlb4;
                } else {
                    if (!Refract(woLocal, Normal3f(0.0f, 0.0f, -1.0f), bEta / eta2, &w) ||
                        w.z <= 1e-6f) {
                        continue;
                    }
                    float4 fB4 =
                        EvalLayeredTopFresnelSpectral4(fabsf(woLocal.z), bEta, eta2, botMat, sw);
                    beta4 = Scale4(Mul4(bAlb4, OneMinusSpectral4(fB4, sw.secondaryTerminated)),
                                   (bEta * bEta) / (eta2 * eta2));
                }
            } else {
                SpectralLayeredSample sb = SampleLayeredBottomSpectral4(
                    &sctx, woLocal, rng.Next2D(), rng.NextFloat(), eta2);
                if (!sb.bs.valid || !sb.bs.isTransmission || sb.bs.wiLocal.z <= 1e-6f) continue;
                w = sb.bs.wiLocal;
                beta4 = sb.w4;
            }
            atTop = true;
        }

        if (MaxComponent4(beta4) <= 1e-7f) continue;

        for (int bounce = 0; bounce < maxDepthEff; ++bounce) {
            beta4 = Mul4(beta4, LayeredTransmittance4(sig4, topMat.layerThickness, fabsf(w.z),
                                                      sw.secondaryTerminated));
            if (MaxComponent4(beta4) <= 1e-7f) break;

            float prevBotPdf = 0.0f;
            bool prevBotDelta = false;
            if (!atTop) {
                Vec3f wBotO = -w;
                if (exitTop && hasSmoothExit) {
                    float4 fB4 = EvalLayeredBottomSpectral4(&sctx, wBotO, wSmoothExit, eta2).f4;
                    float4 trOut = LayeredTransmittance4(
                        sig4, topMat.layerThickness, fabsf(wSmoothExit.z), sw.secondaryTerminated);
                    fWalk = Add4(fWalk, Mul4(Mul4(Mul4(beta4, fB4), trOut), smoothExitTrans));
                } else if (exitTop && !topSmooth && !botDelta) {
                    SpectralLayeredSample stExit =
                        SampleLayeredTopSpectral4(&sctx, wiLocal, rng.Next2D(), rng.NextFloat());
                    if (stExit.bs.valid && stExit.bs.isTransmission &&
                        stExit.bs.wiLocal.z < -1e-6f && stExit.bs.pdf > 1e-7f) {
                        Vec3f wUpExit = -stExit.bs.wiLocal;
                        SpectralBsdfEval eb =
                            EvalLayeredBottomSpectral4(&sctx, wBotO, wUpExit, eta2);
                        if (MaxComponent4(eb.f4) > 0.0f) {
                            float4 trOut =
                                LayeredTransmittance4(sig4, topMat.layerThickness, fabsf(wUpExit.z),
                                                      sw.secondaryTerminated);
                            float misA = PowerHeuristic(1, stExit.bs.pdf, 1, eb.pdf);
                            float4 exitW4 =
                                Scale4(stExit.w4, ((eta2 * eta2) / (eta1 * eta1)) * misA);
                            fWalk = Add4(fWalk, Mul4(Mul4(Mul4(beta4, eb.f4), trOut), exitW4));
                        }
                    }
                } else if (!exitTop && !hasSmoothExit) {
                    float4 fB4 = EvalLayeredBottomSpectral4(&sctx, wBotO, wiLocal, eta2).f4;
                    if (bType == MaterialType::kTranslucent) {
                        fB4 = Scale4(fB4, (eta2 * eta2) / (eta1 * eta1));
                    }
                    fWalk = Add4(fWalk, Mul4(beta4, fB4));
                }

                SpectralLayeredSample sb =
                    SampleLayeredBottomSpectral4(&sctx, wBotO, rng.Next2D(), rng.NextFloat(), eta2);
                if (!sb.bs.valid || sb.bs.isTransmission || sb.bs.wiLocal.z <= 1e-6f) break;
                w = sb.bs.wiLocal;
                prevBotPdf = sb.bs.pdf;
                prevBotDelta = sb.bs.isDelta;
                beta4 = Mul4(beta4, sb.w4);
                if (MaxComponent4(beta4) <= 1e-7f) break;
                beta4 = Mul4(beta4, LayeredTransmittance4(sig4, topMat.layerThickness, fabsf(w.z),
                                                          sw.secondaryTerminated));
                if (MaxComponent4(beta4) <= 1e-7f) break;
                atTop = true;
            }

            Vec3f wTopO = -w;
            if (exitTop && !topSmooth) {
                float4 fT4 = EvalLayeredTopInterfaceSpectral4(&sctx, wTopO, wiLocal);
                if (MaxComponent4(fT4) > 0.0f) {
                    float misB = 1.0f;
                    if (prevBotPdf > 0.0f && !prevBotDelta && !botDelta) {
                        float pTopFromWi = EvalLayeredTopInterfacePacked(
                                               &topMat, eta1, eta2, wiLocal, wTopO,
                                               scene.dielectricELut, scene.dielectricEAvgLut)
                                               .w;
                        misB = PowerHeuristic(1, prevBotPdf, 1, pTopFromWi);
                    }
                    fWalk = Add4(fWalk, Scale4(Mul4(beta4, fT4), misB));
                }
            } else if (!exitTop && hasSmoothExit && !topSmooth) {
                float4 fT4 = EvalLayeredTopInterfaceSpectral4(&sctx, wTopO, wSmoothExit);
                float4 trOut = LayeredTransmittance4(sig4, topMat.layerThickness,
                                                     fabsf(wSmoothExit.z), sw.secondaryTerminated);
                fWalk = Add4(fWalk, Mul4(Mul4(Mul4(beta4, fT4), trOut), smoothExitTrans));
            }

            if (topSmooth) {
                if (topMatchedIor && !topHasIrid) break;
                float4 fInt4 =
                    EvalLayeredTopFresnelSpectral4(fabsf(wTopO.z), eta2, eta1, topMat, sw);
                if (MaxComponent4(fInt4) <= 1e-7f) break;
                w = Vec3f(-wTopO.x, -wTopO.y, wTopO.z);
                beta4 = Mul4(beta4, fInt4);
            } else {
                SpectralLayeredSample st =
                    SampleLayeredTopSpectral4(&sctx, wTopO, rng.Next2D(), rng.NextFloat());
                if (!st.bs.valid || st.bs.isTransmission || st.bs.wiLocal.z >= -1e-6f) break;
                w = st.bs.wiLocal;
                beta4 = Mul4(beta4, st.w4);
            }

            if (MaxComponent4(beta4) <= 1e-7f) break;

            if (bounce >= 3) {
                float q = Clamp(MaxComponent4(beta4), 0.1f, 0.95f);
                if (rng.NextFloat() >= q) break;
                beta4 = Scale4(beta4, 1.0f / q);
            }
            atTop = false;
        }
    }

    float4 fTotal = Add4(fDirect, Scale4(fWalk, 1.0f / static_cast<float>(nSamplesEff)));
    res.f4 = sw.secondaryTerminated ? TerminateSecondary4(fTotal) : fTotal;
    return res;
}

PBRT_HD_NOINLINE SpectralLayeredSample SampleLayeredBsdfSpectral4Impl(const LayeredSpecCall* call,
                                                                      Vec3f woLocal, Vec2f u,
                                                                      float uChoice) {
    SpectralLayeredSample out{};
    out.w4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (fabsf(woLocal.z) <= 1e-6f || call->botMatOverride == nullptr) return out;

    const DeviceSceneView& scene = *call->scene;
    const GpuMaterial& topMat = *call->topMat;
    const GpuMaterial& botMat = *call->botMatOverride;
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(call->encodedHeroLambda, &sw);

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
            : fmaxf(1.0f, ResolveIncidentEtaSpectralDev(scene, call->topMedMatId, sw.lambda[0]));
    float eta2 = fmaxf(1.0f, topMat.eta);

    LayeredSpecCtx sctx{
        &scene, &topMat, &botMat, botExt, &sw, botId, eta1, eta2, call->encodedHeroLambda};

    if (LayeredShouldCollapse(topMat, eta1)) {
        return SampleLayeredBottomSpectral4(&sctx, woLocal, u, uChoice, eta1);
    }

    bool enterTop = (woLocal.z > 0.0f);
    if (!enterTop && !IsLeafBottomTransmissive(botMat, botExt)) return out;

    float4 sig4 = LiftLayeredSigmaA4(scene, Max(topMat.attenuationSigma, Vec3f(0.0f)), sw);
    int maxDepthEff = (call->maxDepth > 0) ? call->maxDepth : 1;
    auto bType = static_cast<MaterialType>(botMat.type);
    LayeredRng rng(call->layerSeed ^ 0xA511E9B3u);

    auto finalizeExit = [&](const Vec3f& wiExit, float4 betaExit, bool allDelta) {
        if (fabsf(wiExit.z) <= 1e-6f || !IsFinite4(betaExit) || MaxComponent4(betaExit) <= 0.0f) {
            return;
        }
        out.bs.wiLocal = wiExit;
        out.bs.isTransmission = !SameHemisphere(woLocal, wiExit);
        out.bs.isDelta = allDelta;
        out.w4 = sw.secondaryTerminated ? TerminateSecondary4(betaExit) : betaExit;
        if (allDelta) {
            out.bs.pdf = 1.0f;
            out.bs.f = Vec3f(out.w4.x / fmaxf(1e-6f, fabsf(wiExit.z)));
            out.bs.valid = IsFinite4(out.w4);
        } else {
            out.bs.pdf = PdfLayeredSpecHelper(&sctx, woLocal, wiExit);
            if (out.bs.pdf > 1e-6f) {
                out.bs.f = Vec3f(out.w4.x * (out.bs.pdf / fmaxf(1e-6f, fabsf(wiExit.z))));
                out.bs.valid = IsFinite4(out.w4);
            }
        }
    };

    float4 beta4 = OnesSpectral4(sw.secondaryTerminated);
    Vec3f w(0.0f);
    bool allDelta = true;
    bool atTop = false;

    if (enterTop) {
        SpectralLayeredSample st = SampleLayeredTopSpectral4(&sctx, woLocal, u, uChoice);
        if (!st.bs.valid) return out;
        allDelta = allDelta && st.bs.isDelta;
        beta4 = Mul4(beta4, st.w4);
        if (!st.bs.isTransmission) {
            finalizeExit(st.bs.wiLocal, beta4, allDelta);
            return out;
        }
        w = st.bs.wiLocal;
        atTop = false;
    } else {
        SpectralLayeredSample sb = SampleLayeredBottomSpectral4(&sctx, woLocal, u, uChoice, eta2);
        if (!sb.bs.valid) return out;
        allDelta = allDelta && sb.bs.isDelta;
        beta4 = Mul4(beta4, sb.w4);
        if (!sb.bs.isTransmission) {
            finalizeExit(sb.bs.wiLocal, beta4, allDelta);
            return out;
        }
        w = sb.bs.wiLocal;
        atTop = true;
    }

    for (int bounce = 0; bounce < maxDepthEff; ++bounce) {
        beta4 = Mul4(beta4, LayeredTransmittance4(sig4, topMat.layerThickness, fabsf(w.z),
                                                  sw.secondaryTerminated));
        if (MaxComponent4(beta4) <= 1e-7f) return out;

        if (!atTop) {
            SpectralLayeredSample sb =
                SampleLayeredBottomSpectral4(&sctx, -w, rng.Next2D(), rng.NextFloat(), eta2);
            if (!sb.bs.valid) return out;
            allDelta = allDelta && sb.bs.isDelta;
            beta4 = Mul4(beta4, sb.w4);
            if (sb.bs.isTransmission) {
                if (bType == MaterialType::kTranslucent) {
                    beta4 = Scale4(beta4, (eta2 * eta2) / (eta1 * eta1));
                }
                finalizeExit(sb.bs.wiLocal, beta4, allDelta);
                return out;
            }
            w = sb.bs.wiLocal;
            beta4 = Mul4(beta4, LayeredTransmittance4(sig4, topMat.layerThickness, fabsf(w.z),
                                                      sw.secondaryTerminated));
            if (MaxComponent4(beta4) <= 1e-7f) return out;
            atTop = true;
        }

        SpectralLayeredSample st =
            SampleLayeredTopSpectral4(&sctx, -w, rng.Next2D(), rng.NextFloat());
        if (!st.bs.valid) return out;
        allDelta = allDelta && st.bs.isDelta;
        beta4 = Mul4(beta4, st.w4);
        if (st.bs.isTransmission) {
            finalizeExit(st.bs.wiLocal, beta4, allDelta);
            return out;
        }
        w = st.bs.wiLocal;
        if (MaxComponent4(beta4) <= 1e-7f) return out;

        if (bounce >= 3) {
            float q = Clamp(MaxComponent4(beta4), 0.1f, 0.95f);
            if (rng.NextFloat() >= q) return out;
            beta4 = Scale4(beta4, 1.0f / q);
        }
        atTop = false;
    }

    return out;
}

PBRT_HD float4 EvalLayeredBsdfSpectral4(
    const DeviceSceneView& scene, const GpuMaterial& topMat, uint32_t topMatId,
    const Vec3f& woLocal, const Vec3f& wiLocal, const SampledWavelengths& sw, uint32_t layerSeed,
    float* outPdf = nullptr, uint64_t packedMedIds = kAirSpectralMediumIds,
    const GpuMaterial* botMatOverride = nullptr, uint32_t botIdOverride = 0xFFFFFFFFu,
    const GpuMaterialExt* botExtOverride = nullptr, int nSamples = kDefaultLayeredSamples,
    int maxDepth = kDefaultLayeredMaxDepth) {
    float encLam = sw.secondaryTerminated ? -sw.lambda[0] : sw.lambda[0];
    uint32_t botId = (botIdOverride != 0xFFFFFFFFu)
                         ? botIdOverride
                         : ((scene.materials != nullptr && topMat.layerBottomMatId != 0xFFFFFFFFu)
                                ? topMat.layerBottomMatId
                                : topMatId);
    GpuMaterial botFallback{};
    const GpuMaterial* botPtr = botMatOverride;
    if (botPtr == nullptr) {
        if (scene.materials != nullptr && topMat.layerBottomMatId != 0xFFFFFFFFu) {
            botPtr = &scene.materials[botId];
        } else {
            botFallback = MakeMatteMaterial(topMat.albedo);
            botPtr = &botFallback;
        }
    }
    if (static_cast<MaterialType>(botPtr->type) == MaterialType::kLayered) {
        botPtr = ResolveLayeredInnerBottomPtr(*botPtr, scene.materials, &botFallback);
    }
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
    uint32_t botId = (botIdOverride != 0xFFFFFFFFu)
                         ? botIdOverride
                         : ((scene.materials != nullptr && topMat.layerBottomMatId != 0xFFFFFFFFu)
                                ? topMat.layerBottomMatId
                                : topMatId);
    GpuMaterial botFallback{};
    const GpuMaterial* botPtr = botMatOverride;
    if (botPtr == nullptr) {
        if (scene.materials != nullptr && topMat.layerBottomMatId != 0xFFFFFFFFu) {
            botPtr = &scene.materials[botId];
        } else {
            botFallback = MakeMatteMaterial(topMat.albedo);
            botPtr = &botFallback;
        }
    }
    if (static_cast<MaterialType>(botPtr->type) == MaterialType::kLayered) {
        botPtr = ResolveLayeredInnerBottomPtr(*botPtr, scene.materials, &botFallback);
    }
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

template <int kCategoryMode, bool kIncludeLayered = true>
PBRT_HD float4 EvalSampledBsdfWeight4(const DeviceSceneView& scene, const GpuMaterial& mat,
                                      uint32_t matId, const Vec3f& woLocal, const BSDFSample& bs,
                                      uint64_t packedMedIds, bool entering, bool isDispersive,
                                      float etaI0, float etaT0, float encodedHeroLambda,
                                      uint32_t layerSeed, bool* outTerminateSecondary,
                                      const GpuMaterialExt* matExtOverride = nullptr,
                                      float hairH = 0.0f) {
    if (outTerminateSecondary != nullptr) *outTerminateSecondary = false;
    bool secTerm = (encodedHeroLambda < 0.0f);

    if constexpr (kCategoryMode < 0) {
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
            return EvalSampledBsdfWeight4<2, kIncludeLayered>(
                scene, mat, matId, woLocal, bs, packedMedIds, entering, isDispersive, etaI0, etaT0,
                encodedHeroLambda, layerSeed, outTerminateSecondary, matExtOverride, hairH);
        }
        if (bs.isDelta && type == MaterialType::kMetal) {
            return EvalSampledBsdfWeight4<1, kIncludeLayered>(
                scene, mat, matId, woLocal, bs, packedMedIds, entering, isDispersive, etaI0, etaT0,
                encodedHeroLambda, layerSeed, outTerminateSecondary, matExtOverride, hairH);
        }
        if (bs.isDelta && (type == MaterialType::kPrincipled || type == MaterialType::kGlass)) {
            return EvalSampledBsdfWeight4<2, kIncludeLayered>(
                scene, mat, matId, woLocal, bs, packedMedIds, entering, isDispersive, etaI0, etaT0,
                encodedHeroLambda, layerSeed, outTerminateSecondary, matExtOverride, hairH);
        }
        float4 f4 = EvalMaterialBsdfSpectral4<-1, kIncludeLayered>(
            scene, mat, matId, woLocal, bs.wiLocal, encodedHeroLambda, layerSeed, etaI0, etaT0,
            packedMedIds, entering, nullptr, matExtOverride, hairH);
        float fac = fabsf(bs.wiLocal.z) / fmaxf(1e-7f, bs.pdf);
        float4 w4 = Scale4(f4, fac);
        return secTerm ? TerminateSecondary4(w4) : w4;
    } else if (!bs.isDelta) {
        bool termHere = false;
        if constexpr (kCategoryMode == 2) {
            termHere = (isDispersive && bs.isTransmission);
        }
        if (termHere && outTerminateSecondary != nullptr) *outTerminateSecondary = true;
        float4 f4 = EvalMaterialBsdfSpectral4<kCategoryMode>(
            scene, mat, matId, woLocal, bs.wiLocal, encodedHeroLambda, layerSeed, etaI0, etaT0,
            packedMedIds, entering, nullptr, matExtOverride, hairH);
        float fac = fabsf(bs.wiLocal.z) / fmaxf(1e-7f, bs.pdf);
        float4 w4 = Scale4(f4, fac);
        return (termHere || secTerm) ? TerminateSecondary4(w4) : w4;
    } else if constexpr (kCategoryMode == 2) {
        (void)hairH;
        DeltaWeightResult r =
            EvalDeltaGlassWeight4Impl(scene, mat, matId, woLocal, bs.isTransmission, packedMedIds,
                                      entering, isDispersive, etaI0, etaT0, encodedHeroLambda);
        if (r.termSec && outTerminateSecondary != nullptr) *outTerminateSecondary = true;
        return r.w4;
    } else if constexpr (kCategoryMode == 1) {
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
