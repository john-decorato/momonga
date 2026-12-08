#pragma once

#include "core/math.cuh"
#include "materials/hair_bsdf.cuh"
#include "materials/material.cuh"
#include "materials/microfacet.cuh"
#include "materials/multiscatter_lut.cuh"
#include "materials/thin_film.cuh"
#include "sampling/distributions.cuh"

namespace pbrt {

PBRT_HD Vec3f EvalOrenNayar(const Vec3f& kd, float roughness, const Vec3f& wo, const Vec3f& wi) {
    if (roughness <= 0.0f) {
        return kd * kInvPi;
    }
    float sigma = roughness * kPiOver2;
    float sigma2 = sigma * sigma;
    float A = 1.0f - (sigma2 / (2.0f * (sigma2 + 0.33f)));
    float B = 0.45f * sigma2 / (sigma2 + 0.09f);

    float sinThetaI = SinTheta(wi);
    float sinThetaO = SinTheta(wo);
    float maxCos = 0.0f;
    if (sinThetaI > 1e-4f && sinThetaO > 1e-4f) {
        float dCos = CosPhi(wi) * CosPhi(wo) + SinPhi(wi) * SinPhi(wo);
        maxCos = fmaxf(0.0f, dCos);
    }
    float sinAlpha = 0.0f;
    float tanBeta = 0.0f;
    if (AbsCosTheta(wi) > AbsCosTheta(wo)) {
        sinAlpha = sinThetaO;
        tanBeta = sinThetaI / fmaxf(1e-6f, AbsCosTheta(wi));
    } else {
        sinAlpha = sinThetaI;
        tanBeta = sinThetaO / fmaxf(1e-6f, AbsCosTheta(wo));
    }
    return kd * kInvPi * (A + B * maxCos * sinAlpha * tanBeta);
}

PBRT_HD float SchlickPow5(float cosTheta) {
    float u = Clamp(1.0f - cosTheta, 0.0f, 1.0f);
    float u2 = u * u;
    return u2 * u2 * u;
}

PBRT_HD Vec3f ComputeConductorFAvg(const Vec3f& eta, const Vec3f& k) {
    // 4-point midpoint rule for 2 * integral_0^1 F(mu) * mu dmu
    const float mus[4] = {0.125f, 0.375f, 0.625f, 0.875f};
    Vec3f sum(0.0f);
    for (int i = 0; i < 4; ++i) {
        sum += FresnelConductor(mus[i], Vec3f(1.0f), eta, k) * (0.5f * mus[i]);
    }
    return ClampVec(sum, 0.0f, 1.0f);
}

PBRT_HD Vec3f EvalKullaContyMultiScatter(const Vec3f& fAvg, float cosO, float cosI, float rough) {
    if (rough <= 0.02f) return Vec3f(0.0f);
    float eo = LookupGgxE(cosO, rough);
    float ei = LookupGgxE(cosI, rough);
    float eAvg = LookupGgxEAvg(rough);
    float oneMinusEAvg = fmaxf(1e-4f, 1.0f - eAvg);
    Vec3f fMs = (fAvg * fAvg * eAvg) / Max(Vec3f(1e-4f), Vec3f(1.0f) - fAvg * (1.0f - eAvg));
    float geom = (1.0f - eo) * (1.0f - ei) / (kPi * oneMinusEAvg);
    return fMs * geom;
}

PBRT_HD float TranslucentReflectProb(const GpuMaterial& mat) {
    float lumR = Luminance(mat.albedo);
    float lumT = Luminance(mat.k);
    if (lumR + lumT <= 1e-8f) return 0.5f;
    if (lumT <= 1e-8f) return 1.0f;
    if (lumR <= 1e-8f) return 0.0f;
    return Clamp(lumR / (lumR + lumT), 0.05f, 0.95f);
}

PBRT_HD float ClearcoatProb(const GpuMaterial& mat) {
    if (static_cast<MaterialType>(mat.type) != MaterialType::kPrincipled) return 0.0f;
    float cc = Clamp(mat.clearcoat, 0.0f, 1.0f);
    return (cc > 1e-4f) ? (cc * 0.25f) : 0.0f;
}

PBRT_HD float GlossySpecProb(const GpuMaterial& mat) {
    auto type = static_cast<MaterialType>(mat.type);
    if (type == MaterialType::kPlastic || type == MaterialType::kSubstrate) {
        float lumD = Luminance(mat.albedo);
        float lumS = Luminance(mat.specular);
        if (lumS <= 1e-8f) return 0.0f;
        if (lumD <= 1e-8f) return 1.0f;
        return Clamp(lumS / (lumD + lumS), 0.1f, 0.9f);
    }
    float m = Clamp(mat.metallic, 0.0f, 1.0f);
    return Clamp(0.5f + 0.4f * m, 0.15f, 0.95f);
}

// ---------------------------------------------------------------------------
// Category 0: Matte (Lambertian / Oren-Nayar / Translucent)
// ---------------------------------------------------------------------------
PBRT_HD Vec3f EvalMatteBSDF(const GpuMaterial& mat, const Vec3f& wo, const Vec3f& wi,
                            float* pdfOut = nullptr) {
    if (pdfOut != nullptr) *pdfOut = 0.0f;
    if (wo.z <= 0.0f) {
        return Vec3f(0.0f);
    }
    if (static_cast<MaterialType>(mat.type) == MaterialType::kTranslucent) {
        float pRefl = TranslucentReflectProb(mat);
        if (wi.z > 0.0f) {
            if (pdfOut != nullptr) *pdfOut = pRefl * CosineHemispherePdf(wi.z);
            return mat.albedo * kInvPi;
        }
        if (wi.z < 0.0f) {
            if (pdfOut != nullptr) *pdfOut = (1.0f - pRefl) * CosineHemispherePdf(-wi.z);
            return mat.k * kInvPi;
        }
        return Vec3f(0.0f);
    }
    if (!SameHemisphere(wo, wi) || wi.z <= 0.0f) {
        return Vec3f(0.0f);
    }
    if (pdfOut != nullptr) *pdfOut = CosineHemispherePdf(wi.z);
    return EvalOrenNayar(mat.albedo, mat.roughness, wo, wi);
}

PBRT_HD BSDFSample SampleMatteBSDF(const GpuMaterial& mat, const Vec3f& wo, const Vec2f& u,
                                   float uChoice = 0.5f) {
    BSDFSample s;
    if (wo.z <= 0.0f) return s;
    if (static_cast<MaterialType>(mat.type) == MaterialType::kTranslucent) {
        float pRefl = TranslucentReflectProb(mat);
        s.wiLocal = SampleCosineHemisphere(u);
        if (uChoice >= pRefl) {
            s.wiLocal.z = -s.wiLocal.z;
            s.isTransmission = true;
        }
        s.f = EvalMatteBSDF(mat, wo, s.wiLocal, &s.pdf);
        s.valid = (s.pdf > 1e-6f);
        return s;
    }
    s.wiLocal = SampleCosineHemisphere(u);
    s.f = EvalOrenNayar(mat.albedo, mat.roughness, wo, s.wiLocal);
    s.pdf = CosineHemispherePdf(s.wiLocal.z);
    s.valid = (s.pdf > 1e-6f);
    return s;
}

// ---------------------------------------------------------------------------
// Category 1: Glossy (Metal / Plastic / Substrate / Principled)
// ---------------------------------------------------------------------------
PBRT_HD Vec3f ComputeReciprocalDiffAtten(float cosO, float cosI, float rMean, const Vec3f& fMacroO,
                                         const Vec3f& fMacroI, const Vec3f& fAvg) {
    float eO = LookupGgxE(cosO, rMean);
    float eI = LookupGgxE(cosI, rMean);
    Vec3f specEO = Min(Vec3f(1.0f), fMacroO * eO + fAvg * (1.0f - eO));
    Vec3f specEI = Min(Vec3f(1.0f), fMacroI * eI + fAvg * (1.0f - eI));
    return Max(Vec3f(0.0f), Vec3f(1.0f) - Max(specEO, specEI));
}

PBRT_HD Vec3f EvalGlossyBSDF(const GpuMaterial& mat, const Vec3f& wo, const Vec3f& wi,
                             float* pdfOut = nullptr) {
    if (pdfOut != nullptr) *pdfOut = 0.0f;
    if (!SameHemisphere(wo, wi) || wo.z <= 0.0f || wi.z <= 0.0f) {
        return Vec3f(0.0f);
    }

    Vec3f wh = wo + wi;
    float whLen2 = LengthSquared(wh);
    if (whLen2 <= 1e-12f) return Vec3f(0.0f);
    wh = wh / sqrtf(whLen2);

    float ax = RoughnessToAlpha(mat.roughness);
    float ay = RoughnessToAlpha(mat.roughnessV);
    float D = GGX_D(wh, ax, ay);
    float G = GGX_G(wo, wi, ax, ay);
    float cosO = wo.z;
    float cosI = wi.z;
    float woDotWh = Dot(wo, wh);
    float vndfPdf = PdfGGXVNDF(wo, wh, ax, ay);
    float specPdf = vndfPdf / fmaxf(1e-6f, 4.0f * woDotWh);

    auto type = static_cast<MaterialType>(mat.type);
    float rMean = 0.5f * (mat.roughness + mat.roughnessV);
    if (type == MaterialType::kMetal) {
        Vec3f F = FresnelConductor(woDotWh, Vec3f(1.0f), mat.specular, mat.k);
        Vec3f fAvg = ComputeConductorFAvg(mat.specular, mat.k);
        Vec3f fMs = EvalKullaContyMultiScatter(fAvg, cosO, cosI, rMean);
        if (pdfOut != nullptr) *pdfOut = specPdf;
        return F * (D * G / (4.0f * cosO * cosI)) + fMs;
    }

    if (type == MaterialType::kPlastic) {
        float F = FresnelDielectric(woDotWh, 1.0f, mat.eta);
        float f0 = (mat.eta - 1.0f) / (mat.eta + 1.0f);
        f0 *= f0;
        float fAvg = f0 + (1.0f - f0) * (1.0f / 21.0f);
        Vec3f fMs = mat.specular * EvalKullaContyMultiScatter(Vec3f(fAvg), cosO, cosI, rMean);
        Vec3f kD = ComputeReciprocalDiffAtten(
            cosO, cosI, rMean, mat.specular * FresnelDielectric(cosO, 1.0f, mat.eta),
            mat.specular * FresnelDielectric(cosI, 1.0f, mat.eta), mat.specular * fAvg);
        Vec3f diff = mat.albedo * kD * kInvPi;
        Vec3f spec = mat.specular * (F * D * G / (4.0f * cosO * cosI)) + fMs;
        float specProb = GlossySpecProb(mat);
        if (pdfOut != nullptr) {
            *pdfOut = Lerp(specProb, CosineHemispherePdf(cosI), specPdf);
        }
        return diff + spec;
    }

    if (type == MaterialType::kSubstrate) {
        Vec3f diff = (28.0f / (23.0f * kPi)) * mat.albedo * (Vec3f(1.0f) - mat.specular) *
                     (1.0f - SchlickPow5(0.5f * cosI)) * (1.0f - SchlickPow5(0.5f * cosO));
        Vec3f F = mat.specular + (Vec3f(1.0f) - mat.specular) * SchlickPow5(woDotWh);
        Vec3f spec = F * (D / (4.0f * fmaxf(1e-6f, fabsf(woDotWh) * fmaxf(cosI, cosO))));
        float specProb = GlossySpecProb(mat);
        if (pdfOut != nullptr) {
            *pdfOut = Lerp(specProb, CosineHemispherePdf(cosI), specPdf);
        }
        return diff + spec;
    }

    // kPrincipled: metallic-roughness PBRT/Disney blend + KHR_materials_specular + clearcoat +
    // sheen + iridescence
    float m = Clamp(mat.metallic, 0.0f, 1.0f);
    float f0Base = ((mat.eta - 1.0f) / (mat.eta + 1.0f));
    f0Base *= f0Base;
    float specFac = Clamp(mat.specularFactor, 0.0f, 1.0f);
    Vec3f dielectricF0 = Min(Vec3f(f0Base) * mat.specular, Vec3f(1.0f)) * specFac;
    Vec3f f0 = Lerp(m, dielectricF0, mat.albedo);
    Vec3f f90 = Lerp(m, Vec3f(specFac), Vec3f(1.0f));
    Vec3f F = f0 + (f90 - f0) * SchlickPow5(woDotWh);
    if (mat.iridescence > 1e-4f) {
        Vec3f fIrid = EvalIridescenceFresnel(woDotWh, mat.iridescenceIor,
                                             mat.iridescenceThicknessNm, f0, mat.eta);
        F = Lerp(Clamp(mat.iridescence, 0.0f, 1.0f), F, fIrid);
    }
    Vec3f fAvg = f0 + (f90 - f0) * (1.0f / 21.0f);
    Vec3f fMs = EvalKullaContyMultiScatter(fAvg, cosO, cosI, rMean);

    Vec3f fMacroO = f0 + (f90 - f0) * SchlickPow5(cosO);
    Vec3f fMacroI = f0 + (f90 - f0) * SchlickPow5(cosI);
    if (mat.iridescence > 1e-4f) {
        fMacroO = Max(fMacroO, F);
        fMacroI = Max(fMacroI, F);
    }
    Vec3f kD = ComputeReciprocalDiffAtten(cosO, cosI, rMean, fMacroO, fMacroI, fAvg);
    Vec3f diff = mat.albedo * kD * ((1.0f - m) * kInvPi);
    Vec3f spec = F * (D * G / (4.0f * cosO * cosI)) + fMs;
    Vec3f baseBrdf = diff + spec;
    if (Luminance(mat.sheenColor) > 1e-4f) {
        Vec3f fSheen = EvalCharlieSheen(mat.sheenColor, mat.sheenRoughness, wo, wi);
        float sheenAtten = 1.0f - MaxComponent(mat.sheenColor) *
                                      fmaxf(SheenDirectionalAlbedo(cosO, mat.sheenRoughness),
                                            SheenDirectionalAlbedo(cosI, mat.sheenRoughness));
        baseBrdf = baseBrdf * Clamp(sheenAtten, 0.0f, 1.0f) + fSheen;
    }

    float specProb = GlossySpecProb(mat);
    float basePdf = Lerp(specProb, CosineHemispherePdf(cosI), specPdf);

    float ccProb = ClearcoatProb(mat);
    if (ccProb > 0.0f) {
        float cc = Clamp(mat.clearcoat, 0.0f, 1.0f);
        float aCC = RoughnessToAlpha(mat.clearcoatRoughness);
        float Dc = GGX_D(wh, aCC, aCC);
        float Gc = GGX_G(wo, wi, aCC, aCC);
        float Fc = 0.04f + 0.96f * SchlickPow5(woDotWh);
        float fCC = cc * Fc * Dc * Gc / (4.0f * cosO * cosI);
        float coatAttenO = cc * (0.04f + 0.96f * SchlickPow5(cosO));
        float coatAttenI = cc * (0.04f + 0.96f * SchlickPow5(cosI));
        float baseAtten = 1.0f - fmaxf(coatAttenO, coatAttenI);

        float ccPdf = PdfGGXVNDF(wo, wh, aCC, aCC) / fmaxf(1e-6f, 4.0f * woDotWh);
        if (pdfOut != nullptr) {
            *pdfOut = Lerp(ccProb, basePdf, ccPdf);
        }
        return baseBrdf * baseAtten + Vec3f(fCC);
    }

    if (pdfOut != nullptr) {
        *pdfOut = basePdf;
    }
    return baseBrdf;
}

PBRT_HD BSDFSample SampleGlossyBSDF(const GpuMaterial& mat, const Vec3f& wo, const Vec2f& u,
                                    float uChoice) {
    BSDFSample s;
    if (wo.z <= 0.0f) return s;

    float ax = RoughnessToAlpha(mat.roughness);
    float ay = RoughnessToAlpha(mat.roughnessV);
    auto type = static_cast<MaterialType>(mat.type);
    if (type == MaterialType::kMetal) {
        Vec3f wh = SampleGGXVNDF(wo, ax, ay, u);
        s.wiLocal = Reflect(wo, wh);
        if (s.wiLocal.z <= 0.0f) return s;
        s.f = EvalGlossyBSDF(mat, wo, s.wiLocal, &s.pdf);
        s.valid = (s.pdf > 1e-6f);
        return s;
    }

    float ccProb = ClearcoatProb(mat);
    if (ccProb > 0.0f && uChoice < ccProb) {
        float aCC = RoughnessToAlpha(mat.clearcoatRoughness);
        Vec3f wh = SampleGGXVNDF(wo, aCC, aCC, u);
        s.wiLocal = Reflect(wo, wh);
        if (s.wiLocal.z <= 0.0f) return s;
    } else {
        float uRem = (ccProb > 0.0f) ? ((uChoice - ccProb) / fmaxf(1e-6f, 1.0f - ccProb)) : uChoice;
        float specProb = GlossySpecProb(mat);
        if (uRem < specProb) {
            Vec3f wh = SampleGGXVNDF(wo, ax, ay, u);
            s.wiLocal = Reflect(wo, wh);
            if (s.wiLocal.z <= 0.0f) return s;
        } else {
            s.wiLocal = SampleCosineHemisphere(u);
        }
    }

    s.f = EvalGlossyBSDF(mat, wo, s.wiLocal, &s.pdf);
    s.valid = (s.pdf > 1e-6f);
    return s;
}

// ---------------------------------------------------------------------------
// Category 2: Glass & Mirror (Delta Mirror / Smooth & Rough Dielectric)
// ---------------------------------------------------------------------------
PBRT_HD float EvalGlassMirrorGeom(float roughness, float roughnessV, float etaMat, uint32_t flags,
                                  const Vec3f& wo, const Vec3f& wi, float* pdfOut = nullptr,
                                  float etaIOverride = -1.0f, float etaTOverride = -1.0f) {
    if (pdfOut != nullptr) *pdfOut = 0.0f;
    if (roughness < 0.005f && roughnessV < 0.005f) {
        return 0.0f;
    }

    float ax = RoughnessToAlpha(roughness);
    float ay = RoughnessToAlpha(roughnessV);
    float cosO = CosTheta(wo);
    float cosI = CosTheta(wi);
    if (fabsf(cosO) < 1e-6f || fabsf(cosI) < 1e-6f) return 0.0f;

    bool reflect = SameHemisphere(wo, wi);
    bool entering = (cosO > 0.0f);
    bool thinWalled = (flags & kMatFlagThinWalled) != 0u;
    float etaI =
        (etaIOverride > 0.0f) ? etaIOverride : (thinWalled ? 1.0f : (entering ? 1.0f : etaMat));
    float etaT =
        (etaTOverride > 0.0f) ? etaTOverride : (thinWalled ? etaMat : (entering ? etaMat : 1.0f));
    Vec3f woPos = entering ? wo : -wo;
    Vec3f wiPos = (cosI > 0.0f) ? wi : -wi;

    if (!reflect && thinWalled) {
        Vec3f wiMirroredPos = entering ? Vec3f(wi.x, wi.y, -wi.z) : Vec3f(-wi.x, -wi.y, wi.z);
        Vec3f whThin = woPos + wiMirroredPos;
        float whThinLen2 = LengthSquared(whThin);
        if (whThinLen2 <= 1e-12f) return 0.0f;
        whThin = whThin / sqrtf(whThinLen2);
        if (whThin.z <= 0.0f) whThin = -whThin;
        float woDotWhThin = Dot(woPos, whThin);
        if (woDotWhThin <= 1e-6f) return 0.0f;
        float Fthin = FresnelDielectric(woDotWhThin, 1.0f, etaMat);
        float D = GGX_D(whThin, ax, ay);
        float G = GGX_G(woPos, wiMirroredPos, ax, ay);
        float thinPdf = PdfGGXVNDF(woPos, whThin, ax, ay);
        float rMeanThin = 0.5f * (roughness + roughnessV);
        float msThin = 0.0f;
        if (rMeanThin > 0.02f) {
            float eo = LookupGgxE(fabsf(cosO), rMeanThin);
            float ei = LookupGgxE(fabsf(cosI), rMeanThin);
            float eAvg = LookupGgxEAvg(rMeanThin);
            float f0 = (etaMat - 1.0f) / fmaxf(1e-4f, etaMat + 1.0f);
            float fAvg = f0 * f0 + (1.0f - f0 * f0) * (1.0f / 21.0f);
            msThin = (1.0f - fAvg) * (1.0f - eo) * (1.0f - ei) / (kPi * fmaxf(1e-4f, 1.0f - eAvg));
        }
        if (pdfOut != nullptr) {
            *pdfOut = (1.0f - Fthin) * thinPdf / fmaxf(1e-6f, 4.0f * woDotWhThin);
        }
        return (1.0f - Fthin) * D * G / (4.0f * fabsf(cosO) * fabsf(cosI)) + msThin;
    }

    Vec3f whRaw = reflect ? (wo + wi) : (wo * etaI + wi * etaT);
    float whLen2 = LengthSquared(whRaw);
    if (whLen2 <= 1e-12f) return 0.0f;
    Vec3f wh = whRaw / sqrtf(whLen2);
    if (wh.z < 0.0f) wh = -wh;

    Vec3f whVis = entering ? wh : -wh;
    float woDotWhVis = Dot(wo, whVis);
    float wiDotWhVis = Dot(wi, whVis);
    if (woDotWhVis <= 1e-6f) return 0.0f;

    float F = FresnelDielectric(woDotWhVis, etaI, etaT);
    float vndfPdf = PdfGGXVNDF(woPos, wh, ax, ay);
    float rMeanGlass = 0.5f * (roughness + roughnessV);
    float f0Glass = (etaT - etaI) / fmaxf(1e-4f, etaT + etaI);
    f0Glass *= f0Glass;
    float fAvgGlass = f0Glass + (1.0f - f0Glass) * (1.0f / 21.0f);
    float msGeomGlass = 0.0f;
    if (rMeanGlass > 0.02f) {
        float eoGlass = LookupGgxE(fabsf(cosO), rMeanGlass);
        float eiGlass = LookupGgxE(fabsf(cosI), rMeanGlass);
        float eAvgGlass = LookupGgxEAvg(rMeanGlass);
        msGeomGlass = (1.0f - eoGlass) * (1.0f - eiGlass) / (kPi * fmaxf(1e-4f, 1.0f - eAvgGlass));
    }

    if (reflect) {
        if (wiDotWhVis <= 1e-6f) return 0.0f;
        float D = GGX_D(wh, ax, ay);
        float G = GGX_G(woPos, wiPos, ax, ay);
        float fr = F * D * G / (4.0f * fabsf(cosO) * fabsf(cosI)) + fAvgGlass * msGeomGlass;
        if (pdfOut != nullptr) {
            *pdfOut = F * vndfPdf / fmaxf(1e-6f, 4.0f * woDotWhVis);
        }
        return fr;
    }

    if (wiDotWhVis >= -1e-6f) return 0.0f;
    float denom = woDotWhVis * etaI + wiDotWhVis * etaT;
    if (fabsf(denom) < 1e-6f) return 0.0f;
    float D = GGX_D(wh, ax, ay);
    float G = GGX_G(woPos, wiPos, ax, ay);
    float dwhDwi = (etaT * etaT * fabsf(wiDotWhVis)) / (denom * denom);
    float radScale = (etaI * etaI) / (etaT * etaT);
    float ft = (1.0f - F) * D * G * fabsf(woDotWhVis) * fabsf(wiDotWhVis) * (etaI * etaI) /
                   (fabsf(cosO) * fabsf(cosI) * denom * denom) +
               (1.0f - fAvgGlass) * msGeomGlass * radScale;
    if (pdfOut != nullptr) {
        *pdfOut = (1.0f - F) * vndfPdf * dwhDwi;
    }
    return ft;
}

PBRT_HD Vec3f EvalGlassMirrorBSDF(const GpuMaterial& mat, const Vec3f& wo, const Vec3f& wi,
                                  float* pdfOut = nullptr, float etaIOverride = -1.0f,
                                  float etaTOverride = -1.0f) {
    if (pdfOut != nullptr) *pdfOut = 0.0f;
    auto type = static_cast<MaterialType>(mat.type);
    if (type == MaterialType::kMirror) {
        return Vec3f(0.0f);
    }
    float g = EvalGlassMirrorGeom(mat.roughness, mat.roughnessV, mat.eta, mat.flags, wo, wi, pdfOut,
                                  etaIOverride, etaTOverride);
    return (SameHemisphere(wo, wi) ? mat.specular : mat.albedo) * g;
}

PBRT_HD BSDFSample SampleGlassMirrorBSDF(const GpuMaterial& mat, const Vec3f& wo, const Vec2f& u,
                                         float uChoice, float etaIOverride = -1.0f,
                                         float etaTOverride = -1.0f) {
    BSDFSample s;
    auto type = static_cast<MaterialType>(mat.type);

    if (type == MaterialType::kMirror) {
        if (wo.z <= 0.0f) return s;
        s.wiLocal = Vec3f(-wo.x, -wo.y, wo.z);
        s.f = mat.specular / AbsCosTheta(s.wiLocal);
        s.pdf = 1.0f;
        s.isDelta = true;
        s.valid = true;
        return s;
    }

    float cosO = CosTheta(wo);
    if (fabsf(cosO) < 1e-6f) return s;

    bool thinWalled = (mat.flags & kMatFlagThinWalled) != 0u;
    bool entering = cosO > 0.0f;
    float etaI =
        (etaIOverride > 0.0f) ? etaIOverride : (thinWalled ? 1.0f : (entering ? 1.0f : mat.eta));
    float etaT =
        (etaTOverride > 0.0f) ? etaTOverride : (thinWalled ? mat.eta : (entering ? mat.eta : 1.0f));

    if (mat.roughness < 0.005f && mat.roughnessV < 0.005f) {
        float F = FresnelDielectric(fabsf(cosO), etaI, etaT);
        if (uChoice < F) {
            s.wiLocal = Vec3f(-wo.x, -wo.y, wo.z);
            s.f = mat.specular * (F / fabsf(s.wiLocal.z));
            s.pdf = F;
            s.isDelta = true;
            s.valid = true;
            return s;
        }
        if (thinWalled) {
            s.wiLocal = -wo;
            s.f = mat.albedo * ((1.0f - F) / fmaxf(1e-6f, fabsf(s.wiLocal.z)));
            s.pdf = 1.0f - F;
            s.isDelta = true;
            s.isTransmission = true;
            s.valid = true;
            return s;
        }
        Normal3f n = entering ? Normal3f(0.0f, 0.0f, 1.0f) : Normal3f(0.0f, 0.0f, -1.0f);
        Vec3f wi;
        if (!Refract(wo, n, etaI / etaT, &wi)) {
            return s;
        }
        float factor = (etaI * etaI) / (etaT * etaT);
        s.wiLocal = wi;
        s.f = mat.albedo * ((1.0f - F) * factor / fmaxf(1e-6f, fabsf(wi.z)));
        s.pdf = 1.0f - F;
        s.isDelta = true;
        s.isTransmission = true;
        s.valid = true;
        return s;
    }

    float ax = RoughnessToAlpha(mat.roughness);
    float ay = RoughnessToAlpha(mat.roughnessV);
    Vec3f woPos = entering ? wo : -wo;
    Vec3f wh = SampleGGXVNDF(woPos, ax, ay, u);
    Vec3f whVis = entering ? wh : -wh;

    float woDotWhVis = Dot(wo, whVis);
    if (woDotWhVis <= 1e-6f) return s;

    float F = FresnelDielectric(woDotWhVis, etaI, etaT);
    if (uChoice < F) {
        s.wiLocal = Reflect(wo, whVis);
        if (!SameHemisphere(wo, s.wiLocal)) return s;
        s.f = EvalGlassMirrorBSDF(mat, wo, s.wiLocal, &s.pdf, etaI, etaT);
        s.valid = (s.pdf > 1e-6f);
        return s;
    }

    if (thinWalled) {
        Vec3f wiRefl = Reflect(wo, whVis);
        if (!SameHemisphere(wo, wiRefl)) return s;
        s.wiLocal = Vec3f(wiRefl.x, wiRefl.y, -wiRefl.z);
        s.isTransmission = true;
        s.f = EvalGlassMirrorBSDF(mat, wo, s.wiLocal, &s.pdf, etaI, etaT);
        s.valid = (s.pdf > 1e-6f);
        return s;
    }

    if (!Refract(wo, whVis, etaI / etaT, &s.wiLocal)) {
        return s;
    }
    if (SameHemisphere(wo, s.wiLocal)) return s;
    s.isTransmission = true;
    s.f = EvalGlassMirrorBSDF(mat, wo, s.wiLocal, &s.pdf, etaI, etaT);
    s.valid = (s.pdf > 1e-6f);
    return s;
}

// ---------------------------------------------------------------------------
// Generic Dispatchers (used by host/unit tests)
// ---------------------------------------------------------------------------
PBRT_HD Vec3f EvalBSDF(const GpuMaterial& mat, const Vec3f& wo, const Vec3f& wi,
                       float* pdfOut = nullptr) {
    auto cat = static_cast<MaterialCategory>(mat.category);
    if (cat == MaterialCategory::kMatte) {
        return EvalMatteBSDF(mat, wo, wi, pdfOut);
    }
    if (cat == MaterialCategory::kGlossy) {
        return EvalGlossyBSDF(mat, wo, wi, pdfOut);
    }
    if (cat == MaterialCategory::kSpecial) {
        auto type = static_cast<MaterialType>(mat.type);
        if (type == MaterialType::kHair) return EvalHairBSDF(mat, wo, wi, pdfOut);
        if (type == MaterialType::kLayered) return EvalGlossyBSDF(mat, wo, wi, pdfOut);
        return EvalMatteBSDF(mat, wo, wi, pdfOut);
    }
    return EvalGlassMirrorBSDF(mat, wo, wi, pdfOut);
}

PBRT_HD BSDFSample SampleBSDF(const GpuMaterial& mat, const Vec3f& wo, const Vec2f& u,
                              float uChoice) {
    auto cat = static_cast<MaterialCategory>(mat.category);
    if (cat == MaterialCategory::kMatte) {
        return SampleMatteBSDF(mat, wo, u, uChoice);
    }
    if (cat == MaterialCategory::kGlossy) {
        return SampleGlossyBSDF(mat, wo, u, uChoice);
    }
    if (cat == MaterialCategory::kSpecial) {
        auto type = static_cast<MaterialType>(mat.type);
        if (type == MaterialType::kHair) return SampleHairBSDF(mat, wo, u, uChoice);
        if (type == MaterialType::kLayered) return SampleGlossyBSDF(mat, wo, u, uChoice);
        return SampleMatteBSDF(mat, wo, u, uChoice);
    }
    return SampleGlassMirrorBSDF(mat, wo, u, uChoice);
}

} // namespace pbrt
