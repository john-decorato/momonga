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

PBRT_HD float4 EvalMatteBsdfSpectral4(const DeviceSceneView& scene, const GpuMaterial& mat,
                                      uint32_t matId, const Vec3f& woLocal, const Vec3f& wiLocal,
                                      const SampledWavelengths& sw, float* outPdf) {
    if (outPdf != nullptr) *outPdf = 0.0f;
    if (woLocal.z <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (static_cast<MaterialType>(mat.type) == MaterialType::kTranslucent) {
        float pRefl = TranslucentReflectProb(mat);
        if (wiLocal.z > 0.0f) {
            if (outPdf != nullptr) *outPdf = pRefl * CosineHemispherePdf(wiLocal.z);
            GpuMaterialSpectral ms = LookupMaterialSpectral(scene, matId);
            return Scale4(EvalRgbOrSpd4Sw(scene, mat.albedo, ms.albedoSpdId, sw), kInvPi);
        }
        if (wiLocal.z < 0.0f) {
            if (outPdf != nullptr) *outPdf = (1.0f - pRefl) * CosineHemispherePdf(-wiLocal.z);
            return Scale4(EvalRgbOrSpd4Sw(scene, mat.k, -1, sw), kInvPi);
        }
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    if (!SameHemisphere(woLocal, wiLocal) || wiLocal.z <= 0.0f) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (outPdf != nullptr) *outPdf = CosineHemispherePdf(wiLocal.z);
    float orenScalar = EvalOrenNayar(Vec3f(1.0f), mat.roughness, woLocal, wiLocal).x;
    GpuMaterialSpectral ms = LookupMaterialSpectral(scene, matId);
    return Scale4(EvalRgbOrSpd4Sw(scene, mat.albedo, ms.albedoSpdId, sw), orenScalar);
}

PBRT_HD float4 EvalGlossyBsdfSpectral4(const DeviceSceneView& scene, const GpuMaterial& mat,
                                       uint32_t matId, const Vec3f& woLocal, const Vec3f& wiLocal,
                                       const SampledWavelengths& sw, float* outPdf) {
    if (outPdf != nullptr) *outPdf = 0.0f;
    if (!SameHemisphere(woLocal, wiLocal) || woLocal.z <= 0.0f || wiLocal.z <= 0.0f) {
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

    GpuMaterialSpectral ms = LookupMaterialSpectral(scene, matId);
    auto type = static_cast<MaterialType>(mat.type);

    if (type == MaterialType::kMetal) {
        if (outPdf != nullptr) *outPdf = specPdf;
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
        Vec3f out012 = a012 * kD012 * kInvPi + s012 * (F * specGeom + msScalar);
        float out3 = 0.0f;
        if (!sw.secondaryTerminated) {
            float kD3 = ComputeReciprocalDiffAtten(cosO, cosI, rMean, Vec3f(spec4.w * fO),
                                                   Vec3f(spec4.w * fI), Vec3f(spec4.w * fAvg))
                            .x;
            out3 = alb4.w * kD3 * kInvPi + spec4.w * (F * specGeom + msScalar);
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
        float specG = D / (4.0f * fmaxf(1e-6f, fabsf(woDotWh) * fmaxf(cosI, cosO)));
        auto evalSub = [&](float a, float s) -> float {
            return a * (1.0f - s) * diffG + (s + (1.0f - s) * schWh) * specG;
        };
        float o3 = sw.secondaryTerminated ? 0.0f : evalSub(alb4.w, spec4.w);
        return make_float4(evalSub(alb4.x, spec4.x), evalSub(alb4.y, spec4.y),
                           evalSub(alb4.z, spec4.z), o3);
    }

    // kPrincipled
    float m = Clamp(mat.metallic, 0.0f, 1.0f);
    float f0Base = (mat.eta - 1.0f) / (mat.eta + 1.0f);
    f0Base *= f0Base;
    float specFac = Clamp(mat.specularFactor, 0.0f, 1.0f);
    float schWh = SchlickPow5(woDotWh);
    float schO = SchlickPow5(cosO);
    float schI = SchlickPow5(cosI);

    Vec3f a012(alb4.x, alb4.y, alb4.z);
    Vec3f s012(spec4.x, spec4.y, spec4.z);
    Vec3f dF0_012 = Min(Vec3f(f0Base) * s012, Vec3f(1.0f)) * specFac;
    Vec3f f0_012 = Lerp(m, dF0_012, a012);
    Vec3f f90(specFac + m * (1.0f - specFac));
    Vec3f F012 = f0_012 + (f90 - f0_012) * schWh;
    if (mat.iridescence > 1e-4f) {
        Vec3f fIrid = EvalIridescenceFresnel(woDotWh, mat.iridescenceIor,
                                             mat.iridescenceThicknessNm, f0_012, mat.eta);
        F012 = Lerp(Clamp(mat.iridescence, 0.0f, 1.0f), F012, fIrid);
    }
    Vec3f fAvg012 = f0_012 + (f90 - f0_012) * (1.0f / 21.0f);
    Vec3f fMs012 = EvalKullaContyMultiScatter(fAvg012, cosO, cosI, rMean);
    Vec3f fMO = f0_012 + (f90 - f0_012) * schO;
    Vec3f fMI = f0_012 + (f90 - f0_012) * schI;
    if (mat.iridescence > 1e-4f) {
        fMO = Max(fMO, F012);
        fMI = Max(fMI, F012);
    }
    Vec3f kD012 = ComputeReciprocalDiffAtten(cosO, cosI, rMean, fMO, fMI, fAvg012);
    Vec3f base012 = a012 * kD012 * ((1.0f - m) * kInvPi) + F012 * specGeom + fMs012;

    float base3 = 0.0f;
    if (!sw.secondaryTerminated) {
        float dF0_3 = fminf(f0Base * spec4.w, 1.0f) * specFac;
        float f0_3 = Lerp(m, dF0_3, alb4.w);
        float F3 = f0_3 + (f90.x - f0_3) * schWh;
        if (mat.iridescence > 1e-4f) {
            float fIrid3 = EvalIridescenceFresnel(woDotWh, mat.iridescenceIor,
                                                  mat.iridescenceThicknessNm, Vec3f(f0_3), mat.eta)
                               .x;
            F3 = Lerp(Clamp(mat.iridescence, 0.0f, 1.0f), F3, fIrid3);
        }
        float fAvg3 = f0_3 + (f90.x - f0_3) * (1.0f / 21.0f);
        float fMs3 = EvalKullaContyMultiScatter(Vec3f(fAvg3), cosO, cosI, rMean).x;
        float fMO3 = f0_3 + (f90.x - f0_3) * schO;
        float fMI3 = f0_3 + (f90.x - f0_3) * schI;
        if (mat.iridescence > 1e-4f) {
            fMO3 = fmaxf(fMO3, F3);
            fMI3 = fmaxf(fMI3, F3);
        }
        float kD3 =
            ComputeReciprocalDiffAtten(cosO, cosI, rMean, Vec3f(fMO3), Vec3f(fMI3), Vec3f(fAvg3)).x;
        base3 = alb4.w * kD3 * ((1.0f - m) * kInvPi) + F3 * specGeom + fMs3;
    }

    float4 out4 = make_float4(base012.x, base012.y, base012.z, base3);
    if (Luminance(mat.sheenColor) > 1e-4f) {
        float4 sh4 = EvalRgbOrSpd4Sw(scene, mat.sheenColor, -1, sw);
        float shGeom = EvalCharlieSheen(Vec3f(1.0f), mat.sheenRoughness, woLocal, wiLocal).x;
        float shAtten = 1.0f - MaxComponent(mat.sheenColor) *
                                   fmaxf(SheenDirectionalAlbedo(cosO, mat.sheenRoughness),
                                         SheenDirectionalAlbedo(cosI, mat.sheenRoughness));
        float att = Clamp(shAtten, 0.0f, 1.0f);
        out4 = Add4(Scale4(out4, att), Scale4(sh4, shGeom));
    }

    float specProb = GlossySpecProb(mat);
    float basePdf = Lerp(specProb, CosineHemispherePdf(cosI), specPdf);
    float ccProb = ClearcoatProb(mat);
    if (ccProb > 0.0f) {
        float cc = Clamp(mat.clearcoat, 0.0f, 1.0f);
        float aCC = RoughnessToAlpha(mat.clearcoatRoughness);
        float Dc = GGX_D(wh, aCC, aCC);
        float Gc = GGX_G(woLocal, wiLocal, aCC, aCC);
        float Fc = 0.04f + 0.96f * schWh;
        float fCC = cc * Fc * Dc * Gc / (4.0f * cosO * cosI);
        float coatAttenO = cc * (0.04f + 0.96f * schO);
        float coatAttenI = cc * (0.04f + 0.96f * schI);
        float baseAtten = 1.0f - fmaxf(coatAttenO, coatAttenI);
        float ccPdf = PdfGGXVNDF(woLocal, wh, aCC, aCC) / fmaxf(1e-6f, 4.0f * woDotWh);
        if (outPdf != nullptr) *outPdf = Lerp(ccProb, basePdf, ccPdf);
        out4 = Scale4(out4, baseAtten);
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
    float g0 = EvalGlassMirrorGeom(mat.roughness, mat.roughnessV, eta0, mat.flags, woLocal, wiLocal,
                                   outPdf, etaI0, etaT0);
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
                                   nullptr, di.etaI, di.etaT);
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

template <int kCategoryMode>
PBRT_HD float4 EvalMaterialBsdfSpectral4(const DeviceSceneView& scene, const GpuMaterial& mat,
                                         uint32_t matId, const Vec3f& woLocal, const Vec3f& wiLocal,
                                         float encodedHeroLambda, uint32_t layerSeed, float etaI0,
                                         float etaT0, uint64_t mediumStack, bool entering,
                                         float* outPdf) {
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(encodedHeroLambda, &sw);
    if constexpr (kCategoryMode == 0) {
        (void)layerSeed;
        (void)etaI0;
        (void)etaT0;
        (void)mediumStack;
        (void)entering;
        return EvalMatteBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, outPdf);
    } else if constexpr (kCategoryMode == 1) {
        (void)layerSeed;
        (void)etaI0;
        (void)etaT0;
        (void)mediumStack;
        (void)entering;
        return EvalGlossyBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, outPdf);
    } else if constexpr (kCategoryMode == 2) {
        (void)layerSeed;
        return EvalGlassMirrorBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, etaI0, etaT0,
                                            mediumStack, entering, outPdf);
    } else if constexpr (kCategoryMode == 3) {
        (void)etaI0;
        (void)etaT0;
        (void)mediumStack;
        (void)entering;
        return EvalSpecialBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, layerSeed, outPdf);
    } else {
        (void)layerSeed;
        (void)etaI0;
        (void)etaT0;
        (void)mediumStack;
        (void)entering;
        if (static_cast<MaterialCategory>(mat.category) == MaterialCategory::kMatte) {
            return EvalMatteBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, outPdf);
        }
        return EvalGlossyBsdfSpectral4(scene, mat, matId, woLocal, wiLocal, sw, outPdf);
    }
}

template <int kCategoryMode>
PBRT_HD float4 EvalSampledBsdfWeight4(const DeviceSceneView& scene, const GpuMaterial& mat,
                                      uint32_t matId, const Vec3f& woLocal, const BSDFSample& bs,
                                      uint64_t mediumStack, bool entering, bool isDispersive,
                                      float etaI0, float etaT0, float encodedHeroLambda,
                                      uint32_t layerSeed, bool* outTerminateSecondary) {
    if (outTerminateSecondary != nullptr) *outTerminateSecondary = false;
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(encodedHeroLambda, &sw);

    if (!bs.isDelta) {
        bool termHere = false;
        if constexpr (kCategoryMode == 2) {
            termHere = (isDispersive && bs.isTransmission);
        }
        if (termHere && outTerminateSecondary != nullptr) *outTerminateSecondary = true;
        float4 f4 = EvalMaterialBsdfSpectral4<kCategoryMode>(scene, mat, matId, woLocal, bs.wiLocal,
                                                             encodedHeroLambda, layerSeed, etaI0,
                                                             etaT0, mediumStack, entering, nullptr);
        float fac = fabsf(bs.wiLocal.z) / fmaxf(1e-7f, bs.pdf);
        float4 w4 = Scale4(f4, fac);
        return (termHere || sw.secondaryTerminated) ? TerminateSecondary4(w4) : w4;
    }

    if constexpr (kCategoryMode == 2) {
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
        float f0 = fmaxf(1e-6f, FresnelDielectric(cosO, etaI0, etaT0));
        float wOut[4] = {spec4.x, spec4.y, spec4.z, spec4.w};
        for (int k = 1; k < 4; ++k) {
            DielectricInterfaceInfo di = ResolveDielectricInterfaceSpectral(
                mediumStack, matId, entering, scene.materials, scene.spectralCurves,
                scene.spectralCurveCount, scene.spdSamples, scene.materialSpectral,
                scene.materialSpectralCount, sw.lambda[k]);
            float fk = FresnelDielectric(cosO, di.etaI, di.etaT);
            wOut[k] *= Clamp(fk / f0, 0.0f, 4.0f);
        }
        return make_float4(wOut[0], wOut[1], wOut[2], wOut[3]);
    } else {
        (void)mediumStack;
        (void)entering;
        (void)isDispersive;
        (void)etaI0;
        (void)etaT0;
        float fac = fabsf(bs.wiLocal.z) / fmaxf(1e-7f, bs.pdf);
        float4 w4 = Scale4(EvalRgbOrSpd4Sw(scene, bs.f, -1, sw), fac);
        return sw.secondaryTerminated ? TerminateSecondary4(w4) : w4;
    }
}

} // namespace pbrt
