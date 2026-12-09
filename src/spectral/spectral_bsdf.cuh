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

#if defined(__CUDACC__)
#define PBRT_SPEC_BSDF_NOINLINE __host__ __device__ __noinline__ inline
#elif defined(_MSC_VER)
#define PBRT_SPEC_BSDF_NOINLINE __declspec(noinline) inline
#else
#define PBRT_SPEC_BSDF_NOINLINE inline
#endif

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

PBRT_HD float4 EvalMatteBsdfSpectral4(const DeviceSceneView& scene, const GpuMaterial& mat,
                                      uint32_t matId, const Vec3f& woLocal, const Vec3f& wiLocal,
                                      const SampledWavelengths& sw, float* outPdf) {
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
        float cosO = woLocal.z;
        float rMean = 0.5f * (mat.roughness + mat.roughnessV);
        float f0 = (mat.eta - 1.0f) / fmaxf(1e-4f, mat.eta + 1.0f);
        f0 *= f0;
        float fAvg = f0 + (1.0f - f0) * (1.0f / 21.0f);
        float fO = FresnelDielectric(cosO, 1.0f, mat.eta);
        float4 spec4 = EvalRgbOrSpd4Sw(scene, mat.specular, -1, sw);
        Vec3f s012(spec4.x, spec4.y, spec4.z);
        if (wiLocal.z > 0.0f) {
            float cosI = wiLocal.z;
            float fI = FresnelDielectric(cosI, 1.0f, mat.eta);
            Vec3f wh = woLocal + wiLocal;
            float whLen2 = LengthSquared(wh);
            float specPdf = 0.0f;
            float specScalar = 0.0f;
            if (whLen2 > 1e-12f) {
                wh = wh / sqrtf(whLen2);
                float woDotWh = Dot(woLocal, wh);
                float ax = RoughnessToAlpha(mat.roughness);
                float ay = RoughnessToAlpha(mat.roughnessV);
                float F = FresnelDielectric(woDotWh, 1.0f, mat.eta);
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
            float fI = FresnelDielectric(absCosI, 1.0f, mat.eta);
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

PBRT_HD float4 EvalGlossyBsdfSpectral4(const DeviceSceneView& scene, const GpuMaterial& mat,
                                       uint32_t matId, const Vec3f& woLocal, const Vec3f& wiLocal,
                                       const SampledWavelengths& sw, float* outPdf,
                                       const GpuMaterialExt* matExtOverride = nullptr,
                                       float diffSplitScale = 1.0f) {
    if (outPdf != nullptr) *outPdf = 0.0f;
    if (!SameHemisphere(woLocal, wiLocal) || woLocal.z <= 0.0f || wiLocal.z <= 0.0f) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    GpuMaterialSpectral ms = LookupMaterialSpectral(scene, matId);
    auto type = static_cast<MaterialType>(mat.type);
    if (type == MaterialType::kMetal && mat.roughness < 0.005f && mat.roughnessV < 0.005f) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    Vec3f wh = woLocal + wiLocal;
    float whLen2 = LengthSquared(wh);
    if (whLen2 <= 1e-12f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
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

    if (type == MaterialType::kMetal) {
        float msProb = (rMean > 0.02f) ? Clamp(1.0f - LookupGgxE(cosO, rMean), 0.0f, 0.45f) : 0.0f;
        if (outPdf != nullptr) *outPdf = Lerp(msProb, specPdf, CosineHemispherePdf(cosI));
        float4 eta4 = EvalRgbOrSpd4Sw(scene, mat.specular, ms.etaSpdId, sw);
        float4 k4 = EvalRgbOrSpd4Sw(scene, mat.k, ms.kSpdId, sw);

        Vec3f eta012(eta4.x, eta4.y, eta4.z);
        Vec3f k012(k4.x, k4.y, k4.z);
        Vec3f F012 = FresnelConductor(woDotWh, Vec3f(1.0f), eta012, k012);
        Vec3f fAvg012 = ComputeConductorFAvg(eta012, k012);
        Vec3f fMs012 = EvalKullaContyMultiScatter(fAvg012, cosO, cosI, rMean);
        Vec3f out012 = F012 * specGeom + fMs012;

        float out3 = 0.0f;
        if (!sw.secondaryTerminated) {
            Vec3f eta3(eta4.w), kk3(k4.w);
            float F3 = FresnelConductor(woDotWh, Vec3f(1.0f), eta3, kk3).x;
            float fAvg3 = ComputeConductorFAvg(eta3, kk3).x;
            float fMs3 = EvalKullaContyMultiScatter(Vec3f(fAvg3), cosO, cosI, rMean).x;
            out3 = F3 * specGeom + fMs3;
        }
        return make_float4(out012.x, out012.y, out012.z, out3);
    }

    float4 alb4 = EvalRgbOrSpd4Sw(scene, mat.albedo, ms.albedoSpdId, sw);
    float4 spec4 = EvalRgbOrSpd4Sw(scene, mat.specular, -1, sw);

    if (type == MaterialType::kPlastic) {
        float F = FresnelDielectric(woDotWh, 1.0f, mat.eta);
        float f0 = (mat.eta - 1.0f) / (mat.eta + 1.0f);
        f0 *= f0;
        float fAvg = f0 + (1.0f - f0) * (1.0f / 21.0f);
        float fO = FresnelDielectric(cosO, 1.0f, mat.eta);
        float fI = FresnelDielectric(cosI, 1.0f, mat.eta);
        float msScalar = EvalKullaContyMultiScatter(Vec3f(fAvg), cosO, cosI, rMean).x;
        float specProb = GlossySpecProb(mat);
        if (outPdf != nullptr) {
            *outPdf = Lerp(specProb, CosineHemispherePdf(cosI), specPdf);
        }

        Vec3f s012(spec4.x, spec4.y, spec4.z);
        Vec3f a012(alb4.x, alb4.y, alb4.z);
        Vec3f kD012 =
            ComputeReciprocalDiffAtten(cosO, cosI, rMean, s012 * fO, s012 * fI, s012 * fAvg);
        Vec3f out012 = Vec3f(EvalEonDiffuseScalar(a012.x, mat.roughness, woLocal, wiLocal),
                             EvalEonDiffuseScalar(a012.y, mat.roughness, woLocal, wiLocal),
                             EvalEonDiffuseScalar(a012.z, mat.roughness, woLocal, wiLocal)) *
                           kD012 +
                       s012 * (F * specGeom + msScalar);
        float out3 = 0.0f;
        if (!sw.secondaryTerminated) {
            float kD3 = ComputeReciprocalDiffAtten(cosO, cosI, rMean, Vec3f(spec4.w * fO),
                                                   Vec3f(spec4.w * fI), Vec3f(spec4.w * fAvg))
                            .x;
            out3 = EvalEonDiffuseScalar(alb4.w, mat.roughness, woLocal, wiLocal) * kD3 +
                   spec4.w * (F * specGeom + msScalar);
        }
        return make_float4(out012.x, out012.y, out012.z, out3);
    }

    if (type == MaterialType::kSubstrate) {
        float specProb = GlossySpecProb(mat);
        if (outPdf != nullptr) {
            *outPdf = Lerp(specProb, CosineHemispherePdf(cosI), specPdf);
        }
        float diffG = (28.0f / (23.0f * kPi)) * (1.0f - SchlickPow5(0.5f * cosI)) *
                      (1.0f - SchlickPow5(0.5f * cosO));
        float schWh = SchlickPow5(woDotWh);
        auto evalSub = [&](float a, float s) -> float {
            float fAvgS = s + (1.0f - s) * (1.0f / 21.0f);
            float fMsS = EvalKullaContyMultiScatter(Vec3f(fAvgS), cosO, cosI, rMean).x;
            return a * (1.0f - s) * diffG + (s + (1.0f - s) * schWh) * specGeom + fMsS;
        };
        float o3 = sw.secondaryTerminated ? 0.0f : evalSub(alb4.w, spec4.w);
        return make_float4(evalSub(alb4.x, spec4.x), evalSub(alb4.y, spec4.y),
                           evalSub(alb4.z, spec4.z), o3);
    }

    // kPrincipled: EON + F82 + LTC sheen + extended clearcoat
    const GpuMaterialExt* matExt =
        (matExtOverride != nullptr)
            ? matExtOverride
            : ((scene.materialExt != nullptr && (mat.flags & kMatFlagHasExt) != 0u)
                   ? &scene.materialExt[matId]
                   : nullptr);
    float m = Clamp(mat.metallic, 0.0f, 1.0f);
    float f0Base = (mat.eta - 1.0f) / (mat.eta + 1.0f);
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

    Vec3f a012(alb4.x, alb4.y, alb4.z);
    Vec3f s012(spec4.x, spec4.y, spec4.z);
    Vec3f dF0_012 = Min(Vec3f(f0Base) * s012, Vec3f(1.0f)) * specFac;
    Vec3f f82Tint012 = Lerp(tintFac, Vec3f(1.0f), ClampVec(s012, 0.0f, 1.0f));
    Vec3f F_diel012 = dF0_012 + (Vec3f(specFac) - dF0_012) * schWh;
    Vec3f F_met012 = FresnelF82(woDotWh, a012, f82Tint012);
    Vec3f F012 = Lerp(m, F_diel012, F_met012);
    if (mat.iridescence > 1e-4f) {
        Vec3f f0_012 = Lerp(m, dF0_012, a012);
        Vec3f fIrid = EvalIridescenceFresnel(woDotWh, mat.iridescenceIor,
                                             mat.iridescenceThicknessNm, f0_012, mat.eta);
        F012 = Lerp(Clamp(mat.iridescence, 0.0f, 1.0f), F012, fIrid);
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
            float f0_3 = Lerp(m, dF0_3, alb4.w);
            float fIrid3 = EvalIridescenceFresnel(woDotWh, mat.iridescenceIor,
                                                  mat.iridescenceThicknessNm, Vec3f(f0_3), mat.eta)
                               .x;
            F3 = Lerp(Clamp(mat.iridescence, 0.0f, 1.0f), F3, fIrid3);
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
        if (outPdf != nullptr) *outPdf = Lerp(ccProb, basePdf, ccPdf);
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
        return out4;
    }

    if (outPdf != nullptr) *outPdf = basePdf;
    return out4;
}

PBRT_HD float4 EvalGlassMirrorBsdfSpectral4(const DeviceSceneView& scene, const GpuMaterial& mat,
                                            uint32_t matId, const Vec3f& woLocal,
                                            const Vec3f& wiLocal, const SampledWavelengths& sw,
                                            float etaI0, float etaT0, uint64_t mediumStack,
                                            bool entering, float* outPdf) {
    if (outPdf != nullptr) *outPdf = 0.0f;
    if (static_cast<MaterialType>(mat.type) == MaterialType::kMirror ||
        (mat.roughness < 0.005f && mat.roughnessV < 0.005f)) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    bool reflect = SameHemisphere(woLocal, wiLocal);
    uint16_t gmId = static_cast<uint16_t>(matId & 0xFFFFu);
    bool isDisp =
        IsMaterialDispersive(mat, scene.materialSpectral, scene.materialSpectralCount, gmId);

    float eta0 =
        isDisp ? EvalDielectricEtaAtLambda(mat, scene.spectralCurves, scene.spectralCurveCount,
                                           scene.spdSamples, scene.materialSpectral,
                                           scene.materialSpectralCount, gmId, sw.lambda[0])
               : mat.eta;
    float g0 =
        EvalGlassMirrorGeom(mat.roughness, mat.roughnessV, eta0, mat.flags, woLocal, wiLocal,
                            outPdf, etaI0, etaT0, scene.dielectricELut, scene.dielectricEAvgLut);
    if (!isDisp && (g0 <= 0.0f && (outPdf == nullptr || *outPdf <= 0.0f))) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    GpuMaterialSpectral ms = LookupMaterialSpectral(scene, matId);
    float4 col4 = reflect ? EvalRgbOrSpd4Sw(scene, mat.specular, -1, sw)
                          : EvalRgbOrSpd4Sw(scene, mat.albedo, ms.albedoSpdId, sw);

    if (!isDisp || sw.secondaryTerminated) {
        return sw.secondaryTerminated ? make_float4(col4.x * g0, 0.0f, 0.0f, 0.0f)
                                      : Scale4(col4, g0);
    }

    float g[4] = {g0, 0.0f, 0.0f, 0.0f};
    for (int k = 1; k < 4; ++k) {
        DielectricInterfaceInfo di = ResolveDielectricInterfaceSpectral(
            mediumStack, matId, entering, scene.materials, scene.spectralCurves,
            scene.spectralCurveCount, scene.spdSamples, scene.materialSpectral,
            scene.materialSpectralCount, sw.lambda[k]);
        float ek = EvalDielectricEtaAtLambda(mat, scene.spectralCurves, scene.spectralCurveCount,
                                             scene.spdSamples, scene.materialSpectral,
                                             scene.materialSpectralCount, gmId, sw.lambda[k]);
        g[k] = EvalGlassMirrorGeom(mat.roughness, mat.roughnessV, ek, mat.flags, woLocal, wiLocal,
                                   nullptr, di.etaI, di.etaT, scene.dielectricELut,
                                   scene.dielectricEAvgLut);
    }
    return make_float4(col4.x * g[0], col4.y * g[1], col4.z * g[2], col4.w * g[3]);
}

PBRT_HD float4 EvalSpecialBsdfSpectral4(const DeviceSceneView& scene, const GpuMaterial& mat,
                                        uint32_t matId, const Vec3f& woLocal, const Vec3f& wiLocal,
                                        const SampledWavelengths& sw, uint32_t layerSeed,
                                        float* outPdf) {
    auto type = static_cast<MaterialType>(mat.type);
    if (type == MaterialType::kHair) {
        float pdf = 0.0f;
        Vec3f sigmaA0 = HairSigmaAFromMelanin(mat.hairMelanin, mat.hairMelaninRedness);
        EvalHairBSDFWithSigmaA(mat, sigmaA0, woLocal, wiLocal, &pdf);
        if (outPdf != nullptr) *outPdf = pdf;
        if (pdf <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        float4 sig4 = EvalRgbSpectrum4(scene.rgb2specLut, sigmaA0, sw.lambda);
        Vec3f f012 =
            EvalHairBSDFWithSigmaA(mat, Vec3f(sig4.x, sig4.y, sig4.z), woLocal, wiLocal, nullptr);
        if (sw.secondaryTerminated) {
            return make_float4(f012.x, 0.0f, 0.0f, 0.0f);
        }
        float f3 = EvalHairBSDFWithSigmaA(mat, Vec3f(sig4.w), woLocal, wiLocal, nullptr).x;
        return make_float4(f012.x, f012.y, f012.z, f3);
    }

    if (type == MaterialType::kLayered) {
        if (outPdf != nullptr) *outPdf = 0.0f;
        if (woLocal.z <= 1e-5f || wiLocal.z <= 1e-5f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        uint32_t botId = (scene.materials != nullptr && mat.layerBottomMatId != 0xFFFFFFFFu)
                             ? mat.layerBottomMatId
                             : matId;
        GpuMaterial botMat = (scene.materials != nullptr && mat.layerBottomMatId != 0xFFFFFFFFu)
                                 ? scene.materials[botId]
                                 : MakeMatteMaterial(mat.albedo);

        float ax = RoughnessToAlpha(mat.roughness);
        float ay = RoughnessToAlpha(mat.roughnessV);
        Vec3f wh = Normalize(woLocal + wiLocal);
        float woDotWh = fmaxf(1e-5f, Dot(woLocal, wh));
        float Ftop = FresnelDielectric(woDotWh, 1.0f, mat.eta);
        float D = GGX_D(wh, ax, ay);
        float G = GGX_G(woLocal, wiLocal, ax, ay);
        float topPdf = PdfGGXVNDF(woLocal, wh, ax, ay) / fmaxf(1e-6f, 4.0f * woDotWh);
        float fTop = Ftop * D * G / (4.0f * woLocal.z * wiLocal.z);

        float etaT = fmaxf(1.01f, mat.eta);
        float fO = FresnelDielectric(woLocal.z, 1.0f, etaT);
        float fI = FresnelDielectric(wiLocal.z, 1.0f, etaT);
        float thickness = fmaxf(0.0f, mat.layerThickness);
        float pathLen =
            thickness * (1.0f / fmaxf(0.15f, woLocal.z) + 1.0f / fmaxf(0.15f, wiLocal.z));
        float4 sigma4 = EvalRgbOrSpd4Sw(scene, mat.attenuationSigma, -1, sw);

        float botPdf = 0.0f;
        float4 fBot4 =
            (static_cast<MaterialCategory>(botMat.category) == MaterialCategory::kMatte)
                ? EvalMatteBsdfSpectral4(scene, botMat, botId, woLocal, wiLocal, sw, &botPdf)
                : EvalGlossyBsdfSpectral4(scene, botMat, botId, woLocal, wiLocal, sw, &botPdf);
        GpuMaterialSpectral bMs = LookupMaterialSpectral(scene, botId);
        float4 botAlb4 = EvalRgbOrSpd4Sw(scene, botMat.albedo, bMs.albedoSpdId, sw);

        auto combineLane = [&](float fB, float sA, float bAlb) -> float {
            float att = expf(-fmaxf(0.0f, sA) * pathLen);
            float rInt = 0.4f * Clamp(bAlb, 0.0f, 0.9f);
            float recycle = 1.0f / fmaxf(0.1f, 1.0f - rInt);
            return fTop + (1.0f - fO) * (1.0f - fI) * att * fB * recycle;
        };
        (void)layerSeed;
        if (outPdf != nullptr) {
            float pTop = Clamp(fO, 0.1f, 0.9f);
            *outPdf = Lerp(pTop, botPdf, topPdf);
        }
        float o3 = sw.secondaryTerminated ? 0.0f : combineLane(fBot4.w, sigma4.w, botAlb4.w);
        return make_float4(combineLane(fBot4.x, sigma4.x, botAlb4.x),
                           combineLane(fBot4.y, sigma4.y, botAlb4.y),
                           combineLane(fBot4.z, sigma4.z, botAlb4.z), o3);
    }

    return EvalMatteBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, outPdf);
}

PBRT_SPEC_BSDF_NOINLINE float4 EvalPrincipledSssTransSpectral4(const GpuMaterial& mat,
                                                               const Vec3f& woLocal,
                                                               const Vec3f& wiLocal, float4 alb4,
                                                               float4 spec4,
                                                               bool secondaryTerminated) {
    float cosO = woLocal.z;
    float absCosI = -wiLocal.z;
    float rMean = 0.5f * (mat.roughness + mat.roughnessV);
    float f0Base = (mat.eta - 1.0f) / fmaxf(1e-4f, mat.eta + 1.0f);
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

PBRT_SPEC_BSDF_NOINLINE float4 EvalPrincipledUberBsdfSpectral4(
    const DeviceSceneView& scene, const GpuMaterial& mat, const GpuMaterialExt& ext, uint32_t matId,
    const Vec3f& woLocal, const Vec3f& wiLocal, const SampledWavelengths& sw, float etaI0,
    float etaT0, float* outPdf) {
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
        float g =
            EvalGlassMirrorGeom(mat.roughness, mat.roughnessV, mat.eta, mat.flags, woLocal, wiLocal,
                                &gPdf, etaI0, etaT0, scene.dielectricELut, scene.dielectricEAvgLut);
        if (outPdf != nullptr) *outPdf = gPdf;
        float4 col4 = SameHemisphere(woLocal, wiLocal) ? spec4 : alb4;
        float w = g * glassWeight;
        return sw.secondaryTerminated ? make_float4(col4.x * w, 0.0f, 0.0f, 0.0f) : Scale4(col4, w);
    }

    if (wiLocal.z > 0.0f) {
        float4 fOpaque = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float opPdf = 0.0f;
        if (remWeight > 1e-5f) {
            GpuMaterial opMat = mat;
            opMat.metallic = mEff;
            fOpaque = EvalGlossyBsdfSpectral4(scene, opMat, matId, woLocal, wiLocal, sw, &opPdf,
                                              &ext, 1.0f - 0.5f * sssW);
        }
        float4 fGlass = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float gPdf = 0.0f;
        if (glassWeight > 1e-5f) {
            float g = EvalGlassMirrorGeom(mat.roughness, mat.roughnessV, mat.eta, mat.flags,
                                          woLocal, wiLocal, &gPdf, etaI0, etaT0,
                                          scene.dielectricELut, scene.dielectricEAvgLut);
            fGlass = Scale4(spec4, g * glassWeight);
        }
        if (outPdf != nullptr) *outPdf = glassWeight * gPdf + opaqueProb * opPdf;
        float4 out4 = Add4(Scale4(fOpaque, remWeight), fGlass);
        return sw.secondaryTerminated ? TerminateSecondary4(out4) : out4;
    }

    float4 fTotal = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float pdfTotal = 0.0f;
    if (glassWeight > 1e-5f) {
        float gPdf = 0.0f;
        float g =
            EvalGlassMirrorGeom(mat.roughness, mat.roughnessV, mat.eta, mat.flags, woLocal, wiLocal,
                                &gPdf, etaI0, etaT0, scene.dielectricELut, scene.dielectricEAvgLut);
        fTotal = Add4(fTotal, Scale4(alb4, g * glassWeight));
        pdfTotal += glassWeight * gPdf;
    }
    if (sssTransProb > 1e-5f) {
        float4 fDiffT = EvalPrincipledSssTransSpectral4(mat, woLocal, wiLocal, alb4, spec4,
                                                        sw.secondaryTerminated);
        fTotal = Add4(fTotal, Scale4(fDiffT, sssTransProb));
        pdfTotal += sssTransProb * CosineHemispherePdf(-wiLocal.z);
    }
    if (outPdf != nullptr) *outPdf = pdfTotal;
    return sw.secondaryTerminated ? TerminateSecondary4(fTotal) : fTotal;
}

template <int kCategoryMode>
PBRT_HD float4 EvalMaterialBsdfSpectral4(const DeviceSceneView& scene, const GpuMaterial& mat,
                                         uint32_t matId, const Vec3f& woLocal, const Vec3f& wiLocal,
                                         float encodedHeroLambda, uint32_t layerSeed, float etaI0,
                                         float etaT0, uint64_t mediumStack, bool entering,
                                         float* outPdf,
                                         const GpuMaterialExt* matExtOverride = nullptr) {
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(encodedHeroLambda, &sw);
    if constexpr (kCategoryMode == 0) {
        (void)layerSeed;
        (void)etaI0;
        (void)etaT0;
        (void)mediumStack;
        (void)entering;
        (void)matExtOverride;
        return EvalMatteBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, outPdf);
    } else if constexpr (kCategoryMode == 1) {
        (void)layerSeed;
        (void)etaI0;
        (void)etaT0;
        (void)mediumStack;
        (void)entering;
        return EvalGlossyBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, outPdf,
                                       matExtOverride);
    } else if constexpr (kCategoryMode == 2) {
        (void)layerSeed;
        (void)matExtOverride;
        return EvalGlassMirrorBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, etaI0, etaT0,
                                            mediumStack, entering, outPdf);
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
            return EvalPrincipledUberBsdfSpectral4(scene, mat, *extPtr, matId, woLocal, wiLocal, sw,
                                                   etaI0, etaT0, outPdf);
        }
        return EvalSpecialBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, layerSeed, outPdf);
    } else if constexpr (kCategoryMode == 4) {
        (void)layerSeed;
        (void)etaI0;
        (void)etaT0;
        (void)mediumStack;
        (void)entering;
        if (static_cast<MaterialCategory>(mat.category) == MaterialCategory::kMatte) {
            return EvalMatteBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, outPdf);
        }
        return EvalGlossyBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, outPdf,
                                       matExtOverride);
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
            return EvalPrincipledUberBsdfSpectral4(scene, mat, *extPtr, matId, woLocal, wiLocal, sw,
                                                   etaI0, etaT0, outPdf);
        }
        if (cat == MaterialCategory::kGlassMirror) {
            return EvalGlassMirrorBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, etaI0,
                                                etaT0, mediumStack, entering, outPdf);
        }
        if (type == MaterialType::kHair || type == MaterialType::kLayered) {
            return EvalSpecialBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, layerSeed,
                                            outPdf);
        }
        if (cat == MaterialCategory::kGlossy || type == MaterialType::kPrincipled) {
            return EvalGlossyBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, outPdf, extPtr);
        }
        return EvalMatteBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, outPdf);
    }
}

template <int kCategoryMode>
PBRT_HD float4 EvalSampledBsdfWeight4(const DeviceSceneView& scene, const GpuMaterial& mat,
                                      uint32_t matId, const Vec3f& woLocal, const BSDFSample& bs,
                                      uint64_t mediumStack, bool entering, bool isDispersive,
                                      float etaI0, float etaT0, float encodedHeroLambda,
                                      uint32_t layerSeed, bool* outTerminateSecondary,
                                      const GpuMaterialExt* matExtOverride = nullptr) {
    if (outTerminateSecondary != nullptr) *outTerminateSecondary = false;
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(encodedHeroLambda, &sw);

    if constexpr (kCategoryMode < 0) {
        auto type = static_cast<MaterialType>(mat.type);
        auto cat = static_cast<MaterialCategory>(mat.category);
        if (type == MaterialType::kInterface) {
            return sw.secondaryTerminated ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                                          : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        }
        if (cat == MaterialCategory::kGlassMirror || (bs.isDelta && bs.isTransmission)) {
            return EvalSampledBsdfWeight4<2>(scene, mat, matId, woLocal, bs, mediumStack, entering,
                                             isDispersive, etaI0, etaT0, encodedHeroLambda,
                                             layerSeed, outTerminateSecondary, matExtOverride);
        }
        if (bs.isDelta && type == MaterialType::kMetal) {
            return EvalSampledBsdfWeight4<1>(scene, mat, matId, woLocal, bs, mediumStack, entering,
                                             isDispersive, etaI0, etaT0, encodedHeroLambda,
                                             layerSeed, outTerminateSecondary, matExtOverride);
        }
        if (bs.isDelta && (type == MaterialType::kPrincipled || type == MaterialType::kGlass)) {
            return EvalSampledBsdfWeight4<2>(scene, mat, matId, woLocal, bs, mediumStack, entering,
                                             isDispersive, etaI0, etaT0, encodedHeroLambda,
                                             layerSeed, outTerminateSecondary, matExtOverride);
        }
        float4 f4 = EvalMaterialBsdfSpectral4<-1>(scene, mat, matId, woLocal, bs.wiLocal,
                                                  encodedHeroLambda, layerSeed, etaI0, etaT0,
                                                  mediumStack, entering, nullptr, matExtOverride);
        float fac = fabsf(bs.wiLocal.z) / fmaxf(1e-7f, bs.pdf);
        float4 w4 = Scale4(f4, fac);
        return sw.secondaryTerminated ? TerminateSecondary4(w4) : w4;
    } else if (!bs.isDelta) {
        bool termHere = false;
        if constexpr (kCategoryMode == 2) {
            termHere = (isDispersive && bs.isTransmission);
        }
        if (termHere && outTerminateSecondary != nullptr) *outTerminateSecondary = true;
        float4 f4 = EvalMaterialBsdfSpectral4<kCategoryMode>(
            scene, mat, matId, woLocal, bs.wiLocal, encodedHeroLambda, layerSeed, etaI0, etaT0,
            mediumStack, entering, nullptr, matExtOverride);
        float fac = fabsf(bs.wiLocal.z) / fmaxf(1e-7f, bs.pdf);
        float4 w4 = Scale4(f4, fac);
        return (termHere || sw.secondaryTerminated) ? TerminateSecondary4(w4) : w4;
    } else if constexpr (kCategoryMode == 2) {
        auto type = static_cast<MaterialType>(mat.type);
        if (type == MaterialType::kMirror) {
            return EvalRgbOrSpd4Sw(scene, mat.specular, -1, sw);
        }

        if (bs.isTransmission) {
            if (isDispersive && outTerminateSecondary != nullptr) *outTerminateSecondary = true;
            GpuMaterialSpectral ms = LookupMaterialSpectral(scene, matId);
            float etaRatio = ((mat.flags & kMatFlagThinWalled) != 0u)
                                 ? 1.0f
                                 : ((etaI0 * etaI0) / fmaxf(1e-6f, etaT0 * etaT0));
            float4 alb4 = EvalRgbOrSpd4Sw(scene, mat.albedo, ms.albedoSpdId, sw);
            float4 w4 = Scale4(alb4, etaRatio);
            return (isDispersive || sw.secondaryTerminated) ? TerminateSecondary4(w4) : w4;
        }

        float4 spec4 = EvalRgbOrSpd4Sw(scene, mat.specular, -1, sw);
        if (!isDispersive || sw.secondaryTerminated) {
            return sw.secondaryTerminated ? TerminateSecondary4(spec4) : spec4;
        }
        float cosO = fabsf(woLocal.z);
        bool thinWalled = (mat.flags & kMatFlagThinWalled) != 0u;
        float f0 = FresnelDielectric(cosO, etaI0, etaT0);
        if (thinWalled && f0 < 1.0f) f0 = (2.0f * f0) / (1.0f + f0);
        f0 = fmaxf(1e-6f, f0);
        float wOut[4] = {spec4.x, spec4.y, spec4.z, spec4.w};
        for (int k = 1; k < 4; ++k) {
            DielectricInterfaceInfo di = ResolveDielectricInterfaceSpectral(
                mediumStack, matId, entering, scene.materials, scene.spectralCurves,
                scene.spectralCurveCount, scene.spdSamples, scene.materialSpectral,
                scene.materialSpectralCount, sw.lambda[k]);
            float fk = FresnelDielectric(cosO, di.etaI, di.etaT);
            if (thinWalled && fk < 1.0f) fk = (2.0f * fk) / (1.0f + fk);
            wOut[k] *= Clamp(fk / f0, 0.0f, 4.0f);
        }
        return make_float4(wOut[0], wOut[1], wOut[2], wOut[3]);
    } else if constexpr (kCategoryMode == 1) {
        (void)mediumStack;
        (void)entering;
        (void)isDispersive;
        (void)etaI0;
        (void)etaT0;
        if (static_cast<MaterialType>(mat.type) == MaterialType::kMetal) {
            GpuMaterialSpectral ms = LookupMaterialSpectral(scene, matId);
            float4 eta4 = EvalRgbOrSpd4Sw(scene, mat.specular, ms.etaSpdId, sw);
            float4 k4 = EvalRgbOrSpd4Sw(scene, mat.k, ms.kSpdId, sw);
            float cosO = fmaxf(1e-6f, fabsf(woLocal.z));
            Vec3f f012 = FresnelConductor(cosO, Vec3f(1.0f), Vec3f(eta4.x, eta4.y, eta4.z),
                                          Vec3f(k4.x, k4.y, k4.z));
            float f3 = sw.secondaryTerminated
                           ? 0.0f
                           : FresnelConductor(cosO, Vec3f(1.0f), Vec3f(eta4.w), Vec3f(k4.w)).x;
            return make_float4(f012.x, f012.y, f012.z, f3);
        }
        float fac = fabsf(bs.wiLocal.z) / fmaxf(1e-7f, bs.pdf);
        float4 w4 = Scale4(EvalRgbOrSpd4Sw(scene, bs.f, -1, sw), fac);
        return sw.secondaryTerminated ? TerminateSecondary4(w4) : w4;
    } else {
        (void)mediumStack;
        (void)entering;
        (void)isDispersive;
        (void)etaI0;
        (void)etaT0;
        if (static_cast<MaterialType>(mat.type) == MaterialType::kInterface) {
            return sw.secondaryTerminated ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                                          : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        }
        float fac = fabsf(bs.wiLocal.z) / fmaxf(1e-7f, bs.pdf);
        float4 w4 = Scale4(EvalRgbOrSpd4Sw(scene, bs.f, -1, sw), fac);
        return sw.secondaryTerminated ? TerminateSecondary4(w4) : w4;
    }
}

#undef PBRT_SPEC_BSDF_NOINLINE

} // namespace pbrt
