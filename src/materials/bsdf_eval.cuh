#pragma once

#include "core/math.cuh"
#include "materials/hair_bsdf.cuh"
#include "materials/material.cuh"
#include "materials/microfacet.cuh"
#include "materials/multiscatter_lut.cuh"
#include "materials/p2_luts.cuh"
#include "materials/thin_film.cuh"
#include "sampling/distributions.cuh"

namespace pbrt {

#if defined(__CUDACC__)
#define PBRT_BSDF_NOINLINE __host__ __device__ __noinline__ inline
#elif defined(_MSC_VER)
#define PBRT_BSDF_NOINLINE __declspec(noinline) inline
#else
#define PBRT_BSDF_NOINLINE inline
#endif

enum class TransportMode : uint8_t {
    kRadiance = 0,
    kImportance = 1,
};

PBRT_HD float AdjointShadingNormalFactor(const Normal3f& ng, const Normal3f& ns,
                                         const Vec3f& woWorld, const Vec3f& wiWorld,
                                         TransportMode mode) {
    if (mode == TransportMode::kRadiance) return 1.0f;
    float denom = fabsf(Dot(wiWorld, ng)) * fabsf(Dot(woWorld, ns));
    if (denom <= 1e-8f) return 0.0f;
    return (fabsf(Dot(woWorld, ng)) * fabsf(Dot(wiWorld, ns))) / denom;
}

// Energy-Preserving Oren-Nayar (EON, Portanier / Hermes 2024, OpenPBR Diffuse)
PBRT_HD float EonDirectionalAlbedo(float mu, float r) {
    float c1 = 0.5f - 2.0f / (3.0f * kPi);
    float af = 1.0f / (1.0f + c1 * r);
    float g = 0.289203f + mu * (-0.325200f + mu * (-0.096477f + mu * (0.083425f + mu * 0.050200f)));
    return Clamp(af * (1.0f + r * g), 0.01f, 1.0f);
}

PBRT_HD Vec3f EvalEonDiffuse(const Vec3f& kd, float roughness, const Vec3f& wo, const Vec3f& wi) {
    float r = Clamp(roughness, 0.0f, 1.0f);
    if (r <= 0.0f) {
        return kd * kInvPi;
    }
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
    Vec3f kdC = ClampVec(kd, 0.0f, 1.0f);
    Vec3f rhoMs = (kdC * kdC * eAvg) / Max(Vec3f(1e-5f), Vec3f(1.0f) - kdC * (1.0f - eAvg));
    Vec3f fMs = rhoMs * ((1.0f - eO) * (1.0f - eI) / (kPi * fmaxf(1e-5f, 1.0f - eAvg)));
    return Max(Vec3f(0.0f), kd * fSs + fMs);
}

PBRT_HD Vec3f EvalOrenNayar(const Vec3f& kd, float roughness, const Vec3f& wo, const Vec3f& wi) {
    return EvalEonDiffuse(kd, roughness, wo, wi);
}

PBRT_HD float SchlickPow5(float cosTheta) {
    float u = Clamp(1.0f - cosTheta, 0.0f, 1.0f);
    float u2 = u * u;
    return u2 * u2 * u;
}

// OpenPBR F82-tint conductor Fresnel (f82Tint == 1,1,1 reduces identically to Schlick)
PBRT_HD Vec3f FresnelF82(float cosTheta, const Vec3f& f0, const Vec3f& f82Tint) {
    float c = Clamp(cosTheta, 0.0f, 1.0f);
    Vec3f fSchlick = f0 + (Vec3f(1.0f) - f0) * SchlickPow5(c);
    Vec3f fSchlick82 = f0 + (Vec3f(1.0f) - f0) * 0.46266437f;
    Vec3f b = (fSchlick82 - f82Tint * fSchlick82) * 17.651385f;
    float om = 1.0f - c;
    float om2 = om * om;
    float weight = c * om2 * om2 * om2;
    return ClampVec(fSchlick - b * weight, 0.0f, 1.0f);
}

PBRT_HD Vec3f ComputeConductorFAvg(const Vec3f& eta, const Vec3f& k, float eta1 = 1.0f) {
    // 4-point midpoint rule for 2 * integral_0^1 F(mu) * mu dmu
    const float mus[4] = {0.125f, 0.375f, 0.625f, 0.875f};
    Vec3f sum(0.0f);
    for (int i = 0; i < 4; ++i) {
        sum += FresnelConductor(mus[i], Vec3f(eta1), eta, k) * (0.5f * mus[i]);
    }
    return ClampVec(sum, 0.0f, 1.0f);
}

PBRT_HD Vec3f KullaContyFmsFactor(const Vec3f& fAvg, float eAvg) {
    return (fAvg * fAvg * eAvg) / Max(Vec3f(1e-4f), Vec3f(1.0f) - fAvg * (1.0f - eAvg));
}

PBRT_HD Vec3f EvalKullaContyMultiScatter(const Vec3f& fAvg, float cosO, float cosI, float rough) {
    if (rough <= 0.02f) return Vec3f(0.0f);
    float eo = LookupGgxE(cosO, rough);
    float ei = LookupGgxE(cosI, rough);
    float eAvg = LookupGgxEAvg(rough);
    float oneMinusEAvg = fmaxf(1e-4f, 1.0f - eAvg);
    Vec3f fMs = KullaContyFmsFactor(fAvg, eAvg);
    float geom = (1.0f - eo) * (1.0f - ei) / (kPi * oneMinusEAvg);
    return fMs * geom;
}

PBRT_HD float TranslucentSpecProb(const GpuMaterial& mat) {
    float lumS = Luminance(mat.specular);
    if (lumS <= 1e-5f) return 0.0f;
    float lumD = Luminance(mat.albedo) + Luminance(mat.k);
    if (lumD <= 1e-8f) return 1.0f;
    return Clamp(lumS / (lumD + lumS), 0.1f, 0.9f);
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
    return (cc > 1e-4f) ? Clamp(cc * 0.25f, 0.0f, 0.4f) : 0.0f;
}

PBRT_HD float SheenProb(const GpuMaterial& mat) {
    if (static_cast<MaterialType>(mat.type) != MaterialType::kPrincipled) return 0.0f;
    if (Luminance(mat.sheenColor) <= 1e-4f) return 0.0f;
    return Clamp(0.25f * MaxComponent(mat.sheenColor), 0.05f, 0.35f);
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

PBRT_HD Vec3f ComputeReciprocalDiffAtten(float cosO, float cosI, float rMean, const Vec3f& fMacroO,
                                         const Vec3f& fMacroI, const Vec3f& fAvg) {
    float eO = LookupGgxE(cosO, rMean);
    float eI = LookupGgxE(cosI, rMean);
    Vec3f specEO = Min(Vec3f(0.9999f), fMacroO * eO + fAvg * (1.0f - eO));
    Vec3f specEI = Min(Vec3f(0.9999f), fMacroI * eI + fAvg * (1.0f - eI));
    Vec3f specEAvg = Min(Vec3f(0.9999f), fAvg);
    return Max(Vec3f(0.0f), (Vec3f(1.0f) - specEO) * (Vec3f(1.0f) - specEI) /
                                Max(Vec3f(1e-4f), Vec3f(1.0f) - specEAvg));
}

// ---------------------------------------------------------------------------
// Category 0: Matte (Lambertian / Oren-Nayar / Translucent)
// ---------------------------------------------------------------------------
PBRT_HD Vec3f EvalMatteBSDF(const GpuMaterial& mat, const Vec3f& wo, const Vec3f& wi,
                            float* pdfOut = nullptr, float eta1 = 1.0f) {
    if (pdfOut != nullptr) *pdfOut = 0.0f;
    if (wo.z <= 0.0f) {
        return Vec3f(0.0f);
    }
    if (static_cast<MaterialType>(mat.type) == MaterialType::kTranslucent) {
        float pRefl = TranslucentReflectProb(mat);
        float specProb = TranslucentSpecProb(mat);
        if (specProb <= 0.0f) {
            if (wi.z > 0.0f) {
                if (pdfOut != nullptr) *pdfOut = pRefl * CosineHemispherePdf(wi.z);
                return EvalEonDiffuse(mat.albedo, mat.roughness, wo, wi);
            }
            if (wi.z < 0.0f) {
                if (pdfOut != nullptr) *pdfOut = (1.0f - pRefl) * CosineHemispherePdf(-wi.z);
                return EvalEonDiffuse(mat.k, mat.roughness, wo, Vec3f(wi.x, wi.y, -wi.z));
            }
            return Vec3f(0.0f);
        }
        float etaI = fmaxf(1e-4f, eta1);
        float cosO = wo.z;
        float rMean = 0.5f * (mat.roughness + mat.roughnessV);
        float f0 = (mat.eta - etaI) / fmaxf(1e-4f, mat.eta + etaI);
        f0 *= f0;
        float fAvg = f0 + (1.0f - f0) * (1.0f / 21.0f);
        Vec3f specO = mat.specular * FresnelDielectric(cosO, etaI, mat.eta);
        if (wi.z > 0.0f) {
            float cosI = wi.z;
            Vec3f wh = wo + wi;
            float whLen2 = LengthSquared(wh);
            float ax = RoughnessToAlpha(mat.roughness);
            float ay = RoughnessToAlpha(mat.roughnessV);
            float specPdf = 0.0f;
            Vec3f specVal(0.0f);
            if (whLen2 > 1e-12f) {
                wh = wh / sqrtf(whLen2);
                float woDotWh = Dot(wo, wh);
                float F = FresnelDielectric(woDotWh, etaI, mat.eta);
                float D = GGX_D(wh, ax, ay);
                float G = GGX_G(wo, wi, ax, ay);
                specPdf = PdfGGXVNDF(wo, wh, ax, ay) / fmaxf(1e-6f, 4.0f * woDotWh);
                specVal =
                    mat.specular * (F * D * G / (4.0f * cosO * cosI) +
                                    EvalKullaContyMultiScatter(Vec3f(fAvg), cosO, cosI, rMean).x);
            }
            Vec3f kD = ComputeReciprocalDiffAtten(
                cosO, cosI, rMean, specO, mat.specular * FresnelDielectric(cosI, etaI, mat.eta),
                mat.specular * fAvg);
            Vec3f diff = EvalEonDiffuse(mat.albedo, mat.roughness, wo, wi) * kD;
            if (pdfOut != nullptr) {
                *pdfOut = Lerp(specProb, pRefl * CosineHemispherePdf(cosI), specPdf);
            }
            return diff + specVal;
        }
        if (wi.z < 0.0f) {
            float absCosI = -wi.z;
            Vec3f wiMir(wi.x, wi.y, absCosI);
            Vec3f kDT = ComputeReciprocalDiffAtten(
                cosO, absCosI, rMean, specO,
                mat.specular * FresnelDielectric(absCosI, etaI, mat.eta), mat.specular * fAvg);
            if (pdfOut != nullptr) {
                *pdfOut = (1.0f - specProb) * (1.0f - pRefl) * CosineHemispherePdf(absCosI);
            }
            return EvalEonDiffuse(mat.k, mat.roughness, wo, wiMir) * kDT;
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
                                   float uChoice = 0.5f, float eta1 = 1.0f) {
    BSDFSample s;
    if (wo.z <= 0.0f) return s;
    if (static_cast<MaterialType>(mat.type) == MaterialType::kTranslucent) {
        float pRefl = TranslucentReflectProb(mat);
        float specProb = TranslucentSpecProb(mat);
        if (specProb > 0.0f && uChoice < specProb) {
            float ax = RoughnessToAlpha(mat.roughness);
            float ay = RoughnessToAlpha(mat.roughnessV);
            Vec3f wh = SampleGGXVNDF(wo, ax, ay, u);
            s.wiLocal = Reflect(wo, wh);
            if (s.wiLocal.z <= 0.0f) return s;
        } else {
            float uDiff = (specProb > 0.0f) ? ((uChoice - specProb) / fmaxf(1e-6f, 1.0f - specProb))
                                            : uChoice;
            s.wiLocal = SampleCosineHemisphere(u);
            if (uDiff >= pRefl) {
                s.wiLocal.z = -s.wiLocal.z;
                s.isTransmission = true;
            } else {
                s.isDiffuse = true;
            }
        }
        s.f = EvalMatteBSDF(mat, wo, s.wiLocal, &s.pdf, eta1);
        s.valid = (s.pdf > 1e-6f);
        return s;
    }
    s.wiLocal = SampleCosineHemisphere(u);
    s.f = EvalOrenNayar(mat.albedo, mat.roughness, wo, s.wiLocal);
    s.pdf = CosineHemispherePdf(s.wiLocal.z);
    s.isDiffuse = true;
    s.valid = (s.pdf > 1e-6f);
    return s;
}

// ---------------------------------------------------------------------------
// Category 1: Glossy (Metal / Plastic / Substrate / Principled)
// ---------------------------------------------------------------------------

PBRT_BSDF_NOINLINE float4 ApplyPrincipledSheenAndCoat(float coatAlbLum, Vec3f sheenColor,
                                                      float sheenRoughness, float clearcoat,
                                                      float clearcoatRoughness,
                                                      const GpuMaterialExt* matExt,
                                                      const float* sheenLtcLut, Vec3f baseBrdfIn,
                                                      float basePdfIn, Vec3f wo, Vec3f wi) {
    Vec3f wh = Normalize(wo + wi);
    float woDotWh = fmaxf(1e-6f, Dot(wo, wh));
    Vec3f baseBrdf = baseBrdfIn;
    float cosO = wo.z;
    float cosI = wi.z;
    float shProb = (Luminance(sheenColor) > 1e-4f)
                       ? Clamp(0.25f * MaxComponent(sheenColor), 0.05f, 0.35f)
                       : 0.0f;
    float basePdf = basePdfIn;
    if (shProb > 0.0f) {
        float sheenPdf = 0.0f;
        Vec3f fSheen = EvalLtcSheen(sheenLtcLut, sheenColor, sheenRoughness, wo, wi, &sheenPdf);
        float sheenAtten =
            1.0f - MaxComponent(sheenColor) *
                       fmaxf(SheenDirectionalAlbedoLtc(sheenLtcLut, cosO, sheenRoughness),
                             SheenDirectionalAlbedoLtc(sheenLtcLut, cosI, sheenRoughness));
        baseBrdf = baseBrdf * Clamp(sheenAtten, 0.0f, 1.0f) + fSheen;
        basePdf = Lerp(shProb, basePdf, sheenPdf);
    }

    float cc = Clamp(clearcoat, 0.0f, 1.0f);
    float ccProb = (cc > 1e-4f) ? Clamp(cc * 0.25f, 0.0f, 0.4f) : 0.0f;
    if (ccProb > 0.0f) {
        float aCC = RoughnessToAlpha(clearcoatRoughness);
        float coatAniso = (matExt != nullptr) ? Clamp(matExt->coatAnisotropy, -0.95f, 0.95f) : 0.0f;
        float aspect = sqrtf(1.0f - 0.9f * fabsf(coatAniso));
        float axC = fmaxf(1e-4f, (coatAniso >= 0.0f) ? (aCC / aspect) : (aCC * aspect));
        float ayC = fmaxf(1e-4f, (coatAniso >= 0.0f) ? (aCC * aspect) : (aCC / aspect));
        float Dc = GGX_D(wh, axC, ayC);
        float Gc = GGX_G(wo, wi, axC, ayC);
        float coatIor = (matExt != nullptr) ? fmaxf(1.01f, matExt->coatIor) : 1.5f;
        float f0Coat = (coatIor - 1.0f) / (coatIor + 1.0f);
        f0Coat *= f0Coat;
        float Fc = f0Coat + (1.0f - f0Coat) * SchlickPow5(woDotWh);
        float fCC = cc * Fc * Dc * Gc / (4.0f * cosO * cosI);
        float coatAttenO = cc * (f0Coat + (1.0f - f0Coat) * SchlickPow5(cosO));
        float coatAttenI = cc * (f0Coat + (1.0f - f0Coat) * SchlickPow5(cosI));
        float baseAtten = 1.0f - fmaxf(coatAttenO, coatAttenI);

        Vec3f coatMod(baseAtten);
        if (matExt != nullptr) {
            coatMod = coatMod * Lerp(cc, Vec3f(1.0f), ClampVec(matExt->coatColor, 0.0f, 1.0f));
            float coatDarken = Clamp(matExt->coatDarkening, 0.0f, 1.0f);
            if (coatDarken > 0.0f) {
                float fAvgCoat = f0Coat + (1.0f - f0Coat) * (1.0f / 21.0f);
                float kr = Clamp(1.0f - (1.0f - fAvgCoat) / (coatIor * coatIor), 0.0f, 0.95f);
                float baseAlb = Clamp(coatAlbLum, 0.0f, 1.0f);
                float darkenS = baseAlb / fmaxf(1e-4f, 1.0f - kr * (1.0f - baseAlb));
                coatMod = coatMod * Lerp(cc * coatDarken, 1.0f, Clamp(darkenS, 0.0f, 1.0f));
            }
        }

        float ccPdf = PdfGGXVNDF(wo, wh, axC, ayC) / fmaxf(1e-6f, 4.0f * woDotWh);
        Vec3f out = baseBrdf * coatMod + Vec3f(fCC);
        return make_float4(out.x, out.y, out.z, Lerp(ccProb, basePdf, ccPdf));
    }

    return make_float4(baseBrdf.x, baseBrdf.y, baseBrdf.z, basePdf);
}

PBRT_BSDF_NOINLINE float4 EvalGlossyBSDFImpl(const GpuMaterial& mat, Vec3f wo, Vec3f wi,
                                             const GpuMaterialExt* matExt, const float* sheenLtcLut,
                                             float diffSplitScale, float eta1) {
    if (!SameHemisphere(wo, wi) || wo.z <= 0.0f || wi.z <= 0.0f) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    auto type = static_cast<MaterialType>(mat.type);
    if (type == MaterialType::kMetal && mat.roughness < 0.005f && mat.roughnessV < 0.005f) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    Vec3f wh = wo + wi;
    float whLen2 = LengthSquared(wh);
    if (whLen2 <= 1e-12f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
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

    float rMean = 0.5f * (mat.roughness + mat.roughnessV);
    float etaI = fmaxf(1e-4f, eta1);
    if (type == MaterialType::kMetal) {
        float msProb = (rMean > 0.02f) ? Clamp(1.0f - LookupGgxE(cosO, rMean), 0.0f, 0.45f) : 0.0f;
        Vec3f F = FresnelConductor(woDotWh, Vec3f(etaI), mat.specular, mat.k);
        Vec3f fAvg = ComputeConductorFAvg(mat.specular, mat.k, etaI);
        if (mat.iridescence > 1e-4f) {
            float irid = Clamp(mat.iridescence, 0.0f, 1.0f);
            Vec3f fIrid = EvalThinFilmConductorRGB(woDotWh, etaI, mat.iridescenceIor, mat.specular,
                                                   mat.k, mat.iridescenceThicknessNm);
            F = Lerp(irid, F, fIrid);
            Vec3f fIridAvg = EvalThinFilmConductorRGB(
                0.667f, etaI, mat.iridescenceIor, mat.specular, mat.k, mat.iridescenceThicknessNm);
            fAvg = Lerp(irid, fAvg, fIridAvg);
        }
        Vec3f fMs = EvalKullaContyMultiScatter(fAvg, cosO, cosI, rMean);
        Vec3f out = F * (D * G / (4.0f * cosO * cosI)) + fMs;
        return make_float4(out.x, out.y, out.z, Lerp(msProb, specPdf, CosineHemispherePdf(cosI)));
    }

    if (type == MaterialType::kPlastic) {
        float Fbase = FresnelDielectric(woDotWh, etaI, mat.eta);
        float f0 = (mat.eta - etaI) / fmaxf(1e-4f, mat.eta + etaI);
        f0 *= f0;
        float fAvg = f0 + (1.0f - f0) * (1.0f / 21.0f);
        Vec3f F(Fbase);
        Vec3f fMacroO(FresnelDielectric(cosO, etaI, mat.eta));
        Vec3f fMacroI(FresnelDielectric(cosI, etaI, mat.eta));
        if (mat.iridescence > 1e-4f) {
            float irid = Clamp(mat.iridescence, 0.0f, 1.0f);
            Vec3f fIrid = EvalThinFilmDielectricRGB(woDotWh, etaI, mat.iridescenceIor, mat.eta,
                                                    mat.iridescenceThicknessNm);
            F = Lerp(irid, F, fIrid);
            fMacroO = Max(fMacroO, F);
            fMacroI = Max(fMacroI, F);
        }
        Vec3f fMs = mat.specular * EvalKullaContyMultiScatter(Vec3f(fAvg), cosO, cosI, rMean);
        Vec3f kD = ComputeReciprocalDiffAtten(cosO, cosI, rMean, mat.specular * fMacroO,
                                              mat.specular * fMacroI, mat.specular * fAvg);
        Vec3f diff = EvalEonDiffuse(mat.albedo, mat.roughness, wo, wi) * kD;
        Vec3f spec = mat.specular * F * (D * G / (4.0f * cosO * cosI)) + fMs;
        float specProb = GlossySpecProb(mat);
        Vec3f out = diff + spec;
        return make_float4(out.x, out.y, out.z, Lerp(specProb, CosineHemispherePdf(cosI), specPdf));
    }

    if (type == MaterialType::kSubstrate) {
        Vec3f diff = (28.0f / (23.0f * kPi)) * mat.albedo * (Vec3f(1.0f) - mat.specular) *
                     (1.0f - SchlickPow5(0.5f * cosI)) * (1.0f - SchlickPow5(0.5f * cosO));
        Vec3f F = mat.specular + (Vec3f(1.0f) - mat.specular) * SchlickPow5(woDotWh);
        Vec3f fAvgSub = mat.specular + (Vec3f(1.0f) - mat.specular) * (1.0f / 21.0f);
        Vec3f spec = F * (D * G / (4.0f * cosO * cosI)) +
                     EvalKullaContyMultiScatter(fAvgSub, cosO, cosI, rMean);
        float specProb = GlossySpecProb(mat);
        Vec3f out = diff + spec;
        return make_float4(out.x, out.y, out.z, Lerp(specProb, CosineHemispherePdf(cosI), specPdf));
    }

    // kPrincipled: EON diffuse + F82 metallic-roughness + KHR_materials_specular + clearcoat +
    // Zeltner LTC sheen + iridescence
    float m = Clamp(mat.metallic, 0.0f, 1.0f);
    float f0Base = (mat.eta - etaI) / fmaxf(1e-4f, mat.eta + etaI);
    f0Base *= f0Base;
    float specFac = Clamp(mat.specularFactor, 0.0f, 1.0f);
    float tintFac = (matExt != nullptr) ? Clamp(matExt->specularTintFactor, 0.0f, 1.0f) : 1.0f;
    Vec3f dielectricF0 = Min(Vec3f(f0Base) * mat.specular, Vec3f(1.0f)) * specFac;
    Vec3f f82Tint = Lerp(tintFac, Vec3f(1.0f), ClampVec(mat.specular, 0.0f, 1.0f));
    Vec3f F_diel = dielectricF0 + (Vec3f(specFac) - dielectricF0) * SchlickPow5(woDotWh);
    Vec3f F_met = FresnelF82(woDotWh, mat.albedo, f82Tint);
    Vec3f F = Lerp(m, F_diel, F_met);
    if (mat.iridescence > 1e-4f) {
        Vec3f fIrid = EvalIridescenceFresnel(
            woDotWh, mat.iridescenceIor, mat.iridescenceThicknessNm, mat.albedo, mat.eta, etaI, m);
        F = Lerp(Clamp(mat.iridescence, 0.0f, 1.0f), F, fIrid);
    }
    Vec3f fAvgDiel = dielectricF0 + (Vec3f(specFac) - dielectricF0) * (1.0f / 21.0f);
    Vec3f fAvgMet = mat.albedo + (Vec3f(1.0f) - mat.albedo) * (1.0f / 21.0f);
    float eO = LookupGgxE(cosO, rMean);
    float eI = LookupGgxE(cosI, rMean);
    Vec3f fMs(0.0f);
    if (rMean > 0.02f) {
        float eAvg = LookupGgxEAvg(rMean);
        float msGeom = (1.0f - eO) * (1.0f - eI) / (kPi * fmaxf(1e-4f, 1.0f - eAvg));
        fMs = Lerp(m, KullaContyFmsFactor(fAvgDiel, eAvg), KullaContyFmsFactor(fAvgMet, eAvg)) *
              msGeom;
    }

    Vec3f fMacroO = dielectricF0 + (Vec3f(specFac) - dielectricF0) * SchlickPow5(cosO);
    Vec3f fMacroI = dielectricF0 + (Vec3f(specFac) - dielectricF0) * SchlickPow5(cosI);
    if (mat.iridescence > 1e-4f) {
        fMacroO = Max(fMacroO, F);
        fMacroI = Max(fMacroI, F);
    }
    Vec3f specEO = Min(Vec3f(0.9999f), fMacroO * eO + fAvgDiel * (1.0f - eO));
    Vec3f specEI = Min(Vec3f(0.9999f), fMacroI * eI + fAvgDiel * (1.0f - eI));
    Vec3f kD = Max(Vec3f(0.0f), (Vec3f(1.0f) - specEO) * (Vec3f(1.0f) - specEI) /
                                    Max(Vec3f(1e-4f), Vec3f(1.0f) - Min(Vec3f(0.9999f), fAvgDiel)));
    Vec3f diff = EvalEonDiffuse(mat.albedo, mat.roughness, wo, wi) * kD *
                 ((1.0f - m) * Clamp(diffSplitScale, 0.0f, 1.0f));
    Vec3f spec = F * (D * G / (4.0f * cosO * cosI)) + fMs;
    Vec3f baseBrdf = diff + spec;

    float specProb = GlossySpecProb(mat);
    float basePdf = Lerp(specProb, CosineHemispherePdf(cosI), specPdf);
    if (SheenProb(mat) > 0.0f || ClearcoatProb(mat) > 0.0f || matExt != nullptr) {
        return ApplyPrincipledSheenAndCoat(
            Luminance(mat.albedo), mat.sheenColor, mat.sheenRoughness, mat.clearcoat,
            mat.clearcoatRoughness, matExt, sheenLtcLut, baseBrdf, basePdf, wo, wi);
    }
    return make_float4(baseBrdf.x, baseBrdf.y, baseBrdf.z, basePdf);
}

PBRT_HD Vec3f EvalGlossyBSDF(const GpuMaterial& mat, const Vec3f& wo, const Vec3f& wi,
                             float* pdfOut = nullptr, const GpuMaterialExt* matExt = nullptr,
                             const float* sheenLtcLut = nullptr, float diffSplitScale = 1.0f,
                             float eta1 = 1.0f) {
    float4 r = EvalGlossyBSDFImpl(mat, wo, wi, matExt, sheenLtcLut, diffSplitScale, eta1);
    if (pdfOut != nullptr) *pdfOut = r.w;
    return Vec3f(r.x, r.y, r.z);
}

PBRT_BSDF_NOINLINE Vec3f SamplePrincipledExtendedDir(float ccProb, float ccRough, float shProb,
                                                     float shRough, float specProb, float roughU,
                                                     float roughV, const GpuMaterialExt* matExt,
                                                     const float* sheenLtcLut, Vec3f wo, Vec2f u,
                                                     float uChoice) {
    if (ccProb > 0.0f && uChoice < ccProb) {
        float aCC = RoughnessToAlpha(ccRough);
        float coatAniso = (matExt != nullptr) ? Clamp(matExt->coatAnisotropy, -0.95f, 0.95f) : 0.0f;
        float aspect = sqrtf(1.0f - 0.9f * fabsf(coatAniso));
        float axC = fmaxf(1e-4f, (coatAniso >= 0.0f) ? (aCC / aspect) : (aCC * aspect));
        float ayC = fmaxf(1e-4f, (coatAniso >= 0.0f) ? (aCC * aspect) : (aCC / aspect));
        Vec3f wh = SampleGGXVNDF(wo, axC, ayC, u);
        return Reflect(wo, wh);
    }
    float uRem = (ccProb > 0.0f) ? ((uChoice - ccProb) / fmaxf(1e-6f, 1.0f - ccProb)) : uChoice;
    if (shProb > 0.0f && uRem < shProb) {
        return SampleLtcSheen(sheenLtcLut, shRough, wo, u, nullptr);
    }
    float uBase = (shProb > 0.0f) ? ((uRem - shProb) / fmaxf(1e-6f, 1.0f - shProb)) : uRem;
    if (uBase < specProb) {
        float ax = RoughnessToAlpha(roughU);
        float ay = RoughnessToAlpha(roughV);
        Vec3f wh = SampleGGXVNDF(wo, ax, ay, u);
        return Reflect(wo, wh);
    }
    return SampleCosineHemisphere(u);
}

PBRT_HD BSDFSample SampleGlossyBSDF(const GpuMaterial& mat, const Vec3f& wo, const Vec2f& u,
                                    float uChoice, const GpuMaterialExt* matExt = nullptr,
                                    const float* sheenLtcLut = nullptr, float eta1 = 1.0f) {
    BSDFSample s;
    if (wo.z <= 0.0f) return s;

    float etaI = fmaxf(1e-4f, eta1);
    auto type = static_cast<MaterialType>(mat.type);
    if (type == MaterialType::kMetal && mat.roughness < 0.005f && mat.roughnessV < 0.005f) {
        s.wiLocal = Vec3f(-wo.x, -wo.y, wo.z);
        Vec3f F = FresnelConductor(wo.z, Vec3f(etaI), mat.specular, mat.k);
        if (mat.iridescence > 1e-4f) {
            Vec3f fIrid = EvalThinFilmConductorRGB(wo.z, etaI, mat.iridescenceIor, mat.specular,
                                                   mat.k, mat.iridescenceThicknessNm);
            F = Lerp(Clamp(mat.iridescence, 0.0f, 1.0f), F, fIrid);
        }
        s.f = F / fmaxf(1e-6f, AbsCosTheta(s.wiLocal));
        s.pdf = 1.0f;
        s.isDelta = true;
        s.valid = true;
        return s;
    }

    bool useExtended = false;
    float ccProb = 0.0f;
    float shProb = 0.0f;
    if (type != MaterialType::kMetal) {
        ccProb = ClearcoatProb(mat);
        shProb = SheenProb(mat);
        useExtended = (ccProb > 0.0f || shProb > 0.0f || matExt != nullptr);
    }
    if (useExtended) {
        float specProb = GlossySpecProb(mat);
        s.wiLocal = SamplePrincipledExtendedDir(
            ccProb, mat.clearcoatRoughness, shProb, mat.sheenRoughness, specProb, mat.roughness,
            mat.roughnessV, matExt, sheenLtcLut, wo, u, uChoice);
        if (s.wiLocal.z <= 0.0f) return s;
        float uRem = (ccProb > 0.0f) ? ((uChoice - ccProb) / fmaxf(1e-6f, 1.0f - ccProb)) : uChoice;
        float uBase = (shProb > 0.0f) ? ((uRem - shProb) / fmaxf(1e-6f, 1.0f - shProb)) : uRem;
        s.isDiffuse = (uChoice >= ccProb) && (uRem >= shProb) && (uBase >= specProb);
    } else {
        float specProb = 0.0f;
        if (type == MaterialType::kMetal) {
            float rMean = 0.5f * (mat.roughness + mat.roughnessV);
            float msProb =
                (rMean > 0.02f) ? Clamp(1.0f - LookupGgxE(wo.z, rMean), 0.0f, 0.45f) : 0.0f;
            specProb = 1.0f - msProb;
        } else {
            specProb = GlossySpecProb(mat);
        }
        if (uChoice < specProb) {
            float ax = RoughnessToAlpha(mat.roughness);
            float ay = RoughnessToAlpha(mat.roughnessV);
            Vec3f wh = SampleGGXVNDF(wo, ax, ay, u);
            s.wiLocal = Reflect(wo, wh);
            if (s.wiLocal.z <= 0.0f) return s;
        } else {
            s.wiLocal = SampleCosineHemisphere(u);
            s.isDiffuse = (type != MaterialType::kMetal);
        }
    }

    s.f = EvalGlossyBSDF(mat, wo, s.wiLocal, &s.pdf, matExt, sheenLtcLut, 1.0f, etaI);
    s.valid = (s.pdf > 1e-6f);
    return s;
}

// ---------------------------------------------------------------------------
// Category 2: Glass & Mirror (Delta Mirror / Smooth & Rough Dielectric)
// ---------------------------------------------------------------------------
PBRT_HD float ThinDielectricRoughness(float r, float eta) {
    if (r < 0.005f) return r;
    return Clamp((0.65f * fmaxf(1.0f, eta) - 0.35f) * r, 0.005f, 1.0f);
}

PBRT_HD float EvalGlassMirrorGeom(float roughness, float roughnessV, float etaMat, uint32_t flags,
                                  const Vec3f& wo, const Vec3f& wi, float* pdfOut = nullptr,
                                  float etaIOverride = -1.0f, float etaTOverride = -1.0f,
                                  const float* dielectricELut = nullptr,
                                  const float* dielectricEAvgLut = nullptr, float fOverride = -1.0f,
                                  float pFOverride = -1.0f) {
    if (pdfOut != nullptr) *pdfOut = 0.0f;
    if (roughness < 0.005f && roughnessV < 0.005f) {
        return 0.0f;
    }

    bool thinWalled = (flags & kMatFlagThinWalled) != 0u;
    float rEffU = thinWalled ? ThinDielectricRoughness(roughness, etaMat) : roughness;
    float rEffV = thinWalled ? ThinDielectricRoughness(roughnessV, etaMat) : roughnessV;
    float ax = RoughnessToAlpha(rEffU);
    float ay = RoughnessToAlpha(rEffV);
    float cosO = CosTheta(wo);
    float cosI = CosTheta(wi);
    if (fabsf(cosO) < 1e-6f || fabsf(cosI) < 1e-6f) return 0.0f;

    bool reflect = SameHemisphere(wo, wi);
    bool entering = (cosO > 0.0f);
    float etaI =
        (etaIOverride > 0.0f) ? etaIOverride : (thinWalled ? 1.0f : (entering ? 1.0f : etaMat));
    float etaT =
        (etaTOverride > 0.0f) ? etaTOverride : (thinWalled ? etaMat : (entering ? etaMat : 1.0f));
    Vec3f woPos = entering ? wo : -wo;
    Vec3f wiPos = (cosI > 0.0f) ? wi : -wi;

    float rMeanGlass = 0.5f * (rEffU + rEffV);
    float etaRel = thinWalled ? etaMat : (etaT / fmaxf(1e-4f, etaI));
    float etaBig = (etaRel >= 1.0f) ? etaRel : (1.0f / fmaxf(1e-4f, etaRel));
    float f0B = (etaBig - 1.0f) / fmaxf(1e-4f, etaBig + 1.0f);
    f0B *= f0B;
    float fAvgEnter = f0B + (1.0f - f0B) * (1.0f / 21.0f);
    float fAvgSlab = (2.0f * fAvgEnter) / (1.0f + fAvgEnter);
    float ratioR = thinWalled
                       ? fAvgSlab
                       : ((etaRel >= 1.0f)
                              ? fAvgEnter
                              : Clamp(1.0f - (1.0f - fAvgEnter) / (etaBig * etaBig), 0.0f, 0.99f));

    float eO = 1.0f;
    if (rMeanGlass > 0.02f) {
        eO = thinWalled ? LookupGgxE(fabsf(cosO), rMeanGlass)
                        : LookupDielectricE(dielectricELut, fabsf(cosO), rMeanGlass, etaRel);
    }
    float msProb = (rMeanGlass > 0.02f) ? Clamp(1.0f - eO, 0.0f, 0.5f) : 0.0f;

    if (thinWalled && !reflect) {
        Vec3f wiMirroredPos = entering ? Vec3f(wi.x, wi.y, -wi.z) : Vec3f(-wi.x, -wi.y, wi.z);
        float ssTerm = 0.0f;
        float ssPdf = 0.0f;
        Vec3f whThin = woPos + wiMirroredPos;
        float whThinLen2 = LengthSquared(whThin);
        if (whThinLen2 > 1e-12f) {
            whThin = whThin / sqrtf(whThinLen2);
            if (whThin.z <= 0.0f) whThin = -whThin;
            float woDotWhThin = Dot(woPos, whThin);
            if (woDotWhThin > 1e-6f) {
                float Fthin =
                    (fOverride >= 0.0f) ? fOverride : FresnelDielectric(woDotWhThin, etaI, etaT);
                if (fOverride < 0.0f && Fthin < 1.0f) Fthin = (2.0f * Fthin) / (1.0f + Fthin);
                float pFthin = (pFOverride >= 0.0f) ? pFOverride : Fthin;
                float D = GGX_D(whThin, ax, ay);
                float G = GGX_G(woPos, wiMirroredPos, ax, ay);
                float thinPdf = PdfGGXVNDF(woPos, whThin, ax, ay);
                ssTerm = (1.0f - Fthin) * D * G / (4.0f * fabsf(cosO) * fabsf(cosI));
                ssPdf = (1.0f - pFthin) * thinPdf / fmaxf(1e-6f, 4.0f * woDotWhThin);
            }
        }
        float msThin = 0.0f;
        if (rMeanGlass > 0.02f) {
            float eI = LookupGgxE(fabsf(cosI), rMeanGlass);
            float eAvg = LookupGgxEAvg(rMeanGlass);
            msThin =
                (1.0f - ratioR) * (1.0f - eO) * (1.0f - eI) / (kPi * fmaxf(1e-4f, 1.0f - eAvg));
        }
        if (pdfOut != nullptr) {
            *pdfOut = Lerp(msProb, ssPdf, (1.0f - ratioR) * CosineHemispherePdf(fabsf(cosI)));
        }
        return ssTerm + msThin;
    }

    float ssTerm = 0.0f;
    float ssPdf = 0.0f;
    Vec3f whRaw = reflect ? (wo + wi) : (wo * etaI + wi * etaT);
    float whLen2 = LengthSquared(whRaw);
    if (whLen2 > 1e-12f) {
        Vec3f wh = whRaw / sqrtf(whLen2);
        if (wh.z < 0.0f) wh = -wh;
        Vec3f whVis = entering ? wh : -wh;
        float woDotWhVis = Dot(wo, whVis);
        float wiDotWhVis = Dot(wi, whVis);
        if (woDotWhVis > 1e-6f) {
            float F = (fOverride >= 0.0f) ? fOverride : FresnelDielectric(woDotWhVis, etaI, etaT);
            if (fOverride < 0.0f && thinWalled && F < 1.0f) F = (2.0f * F) / (1.0f + F);
            float pF = (pFOverride >= 0.0f) ? pFOverride : F;
            float vndfPdf = PdfGGXVNDF(woPos, wh, ax, ay);
            if (reflect) {
                if (wiDotWhVis > 1e-6f) {
                    float D = GGX_D(wh, ax, ay);
                    float G = GGX_G(woPos, wiPos, ax, ay);
                    ssTerm = F * D * G / (4.0f * fabsf(cosO) * fabsf(cosI));
                    ssPdf = pF * vndfPdf / fmaxf(1e-6f, 4.0f * woDotWhVis);
                }
            } else if (wiDotWhVis < -1e-6f) {
                float denom = woDotWhVis * etaI + wiDotWhVis * etaT;
                if (fabsf(denom) >= 1e-6f) {
                    float D = GGX_D(wh, ax, ay);
                    float G = GGX_G(woPos, wiPos, ax, ay);
                    float dwhDwi = (etaT * etaT * fabsf(wiDotWhVis)) / (denom * denom);
                    ssTerm = (1.0f - F) * D * G * fabsf(woDotWhVis) * fabsf(wiDotWhVis) *
                             (etaI * etaI) / (fabsf(cosO) * fabsf(cosI) * denom * denom);
                    ssPdf = (1.0f - pF) * vndfPdf * dwhDwi;
                }
            }
        }
    }

    float msTerm = 0.0f;
    float msBranchProb = reflect ? ratioR : (1.0f - ratioR);
    if (rMeanGlass > 0.02f) {
        float etaRelI = (thinWalled || reflect) ? etaRel : (etaI / fmaxf(1e-4f, etaT));
        float eI = thinWalled ? LookupGgxE(fabsf(cosI), rMeanGlass)
                              : LookupDielectricE(dielectricELut, fabsf(cosI), rMeanGlass, etaRelI);
        float eAvg = thinWalled ? LookupGgxEAvg(rMeanGlass)
                                : LookupDielectricEAvg(dielectricEAvgLut, rMeanGlass, etaRelI);
        float radScale = reflect ? 1.0f : ((etaI * etaI) / (etaT * etaT));
        msTerm =
            msBranchProb * (1.0f - eO) * (1.0f - eI) * radScale / (kPi * fmaxf(1e-4f, 1.0f - eAvg));
    }
    if (pdfOut != nullptr) {
        *pdfOut = Lerp(msProb, ssPdf, msBranchProb * CosineHemispherePdf(fabsf(cosI)));
    }
    return ssTerm + msTerm;
}

PBRT_HD float ComputeGlassHalfAngleCos(Vec3f wo, Vec3f wi, float etaI, float etaT,
                                       bool thinWalled) {
    bool reflect = SameHemisphere(wo, wi);
    bool entering = (wo.z > 0.0f);
    if (thinWalled && !reflect) {
        Vec3f woPos = entering ? wo : -wo;
        Vec3f wiMir = entering ? Vec3f(wi.x, wi.y, -wi.z) : Vec3f(-wi.x, -wi.y, wi.z);
        Vec3f wh = woPos + wiMir;
        float len2 = LengthSquared(wh);
        if (len2 <= 1e-12f) return -1.0f;
        wh = wh / sqrtf(len2);
        if (wh.z <= 0.0f) wh = -wh;
        return Dot(woPos, wh);
    }
    Vec3f whRaw = reflect ? (wo + wi) : (wo * etaI + wi * etaT);
    float len2 = LengthSquared(whRaw);
    if (len2 <= 1e-12f) return -1.0f;
    Vec3f wh = whRaw / sqrtf(len2);
    if (wh.z < 0.0f) wh = -wh;
    Vec3f whVis = entering ? wh : -wh;
    return Dot(wo, whVis);
}

PBRT_HD Vec3f EvalGlassThinFilmFresnel(float cosTheta, float etaI, float etaT, bool thinWalled,
                                       float iridescence, float iridIor, float iridThicknessNm) {
    float fDiel = FresnelDielectric(cosTheta, etaI, etaT);
    if (thinWalled && fDiel < 1.0f) {
        fDiel = (2.0f * fDiel) / (1.0f + fDiel);
    }
    if (iridescence <= 1e-4f) {
        return Vec3f(fDiel);
    }
    Vec3f fIrid = EvalThinFilmDielectricRGB(cosTheta, etaI, iridIor, etaT, iridThicknessNm);
    return ClampVec(Lerp(Clamp(iridescence, 0.0f, 1.0f), Vec3f(fDiel), fIrid), 0.0f, 1.0f);
}

PBRT_HD float GlassThinFilmSampleProb(const Vec3f& Fv) {
    float p = Clamp(Luminance(Fv), 0.0f, 1.0f);
    float minC = fminf(fminf(Fv.x, Fv.y), Fv.z);
    if (MaxComponent(Fv) > 0.0f && p < 1e-4f) p = 1e-4f;
    if (minC < 1.0f && p > 1.0f - 1e-4f) p = 1.0f - 1e-4f;
    return p;
}

PBRT_BSDF_NOINLINE float4 EvalGlassMirrorThinFilmBSDF(const GpuMaterial& mat, Vec3f wo, Vec3f wi,
                                                      float etaIOverride, float etaTOverride,
                                                      const float* dielectricELut,
                                                      const float* dielectricEAvgLut) {
    if (mat.roughness < 0.005f && mat.roughnessV < 0.005f) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    bool thinWalled = (mat.flags & kMatFlagThinWalled) != 0u;
    float rEffU = thinWalled ? ThinDielectricRoughness(mat.roughness, mat.eta) : mat.roughness;
    float rEffV = thinWalled ? ThinDielectricRoughness(mat.roughnessV, mat.eta) : mat.roughnessV;
    float ax = RoughnessToAlpha(rEffU);
    float ay = RoughnessToAlpha(rEffV);
    float cosO = CosTheta(wo);
    float cosI = CosTheta(wi);
    if (fabsf(cosO) < 1e-6f || fabsf(cosI) < 1e-6f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    bool reflect = SameHemisphere(wo, wi);
    bool entering = (cosO > 0.0f);
    float etaI =
        (etaIOverride > 0.0f) ? etaIOverride : (thinWalled ? 1.0f : (entering ? 1.0f : mat.eta));
    float etaT =
        (etaTOverride > 0.0f) ? etaTOverride : (thinWalled ? mat.eta : (entering ? mat.eta : 1.0f));
    Vec3f woPos = entering ? wo : -wo;
    Vec3f wiPos = (cosI > 0.0f) ? wi : -wi;

    float rMeanGlass = 0.5f * (rEffU + rEffV);
    float etaRel = thinWalled ? mat.eta : (etaT / fmaxf(1e-4f, etaI));
    float etaBig = (etaRel >= 1.0f) ? etaRel : (1.0f / fmaxf(1e-4f, etaRel));
    float f0B = (etaBig - 1.0f) / fmaxf(1e-4f, etaBig + 1.0f);
    f0B *= f0B;
    float fAvgEnter = f0B + (1.0f - f0B) * (1.0f / 21.0f);
    float fAvgSlab = (2.0f * fAvgEnter) / (1.0f + fAvgEnter);
    float ratioR = thinWalled
                       ? fAvgSlab
                       : ((etaRel >= 1.0f)
                              ? fAvgEnter
                              : Clamp(1.0f - (1.0f - fAvgEnter) / (etaBig * etaBig), 0.0f, 0.99f));

    float eO = 1.0f;
    if (rMeanGlass > 0.02f) {
        eO = thinWalled ? LookupGgxE(fabsf(cosO), rMeanGlass)
                        : LookupDielectricE(dielectricELut, fabsf(cosO), rMeanGlass, etaRel);
    }
    float msProb = (rMeanGlass > 0.02f) ? Clamp(1.0f - eO, 0.0f, 0.5f) : 0.0f;
    Vec3f tint = reflect ? mat.specular : mat.albedo;

    if (thinWalled && !reflect) {
        Vec3f wiMirroredPos = entering ? Vec3f(wi.x, wi.y, -wi.z) : Vec3f(-wi.x, -wi.y, wi.z);
        Vec3f ssTerm(0.0f);
        float ssPdf = 0.0f;
        Vec3f whThin = woPos + wiMirroredPos;
        float whThinLen2 = LengthSquared(whThin);
        if (whThinLen2 > 1e-12f) {
            whThin = whThin / sqrtf(whThinLen2);
            if (whThin.z <= 0.0f) whThin = -whThin;
            float woDotWhThin = Dot(woPos, whThin);
            if (woDotWhThin > 1e-6f) {
                Vec3f Fv = EvalGlassThinFilmFresnel(woDotWhThin, etaI, etaT, true, mat.iridescence,
                                                    mat.iridescenceIor, mat.iridescenceThicknessNm);
                float pF = GlassThinFilmSampleProb(Fv);
                float D = GGX_D(whThin, ax, ay);
                float G = GGX_G(woPos, wiMirroredPos, ax, ay);
                float thinPdf = PdfGGXVNDF(woPos, whThin, ax, ay);
                ssTerm = (Vec3f(1.0f) - Fv) * (D * G / (4.0f * fabsf(cosO) * fabsf(cosI)));
                ssPdf = (1.0f - pF) * thinPdf / fmaxf(1e-6f, 4.0f * woDotWhThin);
            }
        }
        float msThin = 0.0f;
        if (rMeanGlass > 0.02f) {
            float eI = LookupGgxE(fabsf(cosI), rMeanGlass);
            float eAvg = LookupGgxEAvg(rMeanGlass);
            msThin =
                (1.0f - ratioR) * (1.0f - eO) * (1.0f - eI) / (kPi * fmaxf(1e-4f, 1.0f - eAvg));
        }
        Vec3f out = tint * (ssTerm + Vec3f(msThin));
        return make_float4(out.x, out.y, out.z,
                           Lerp(msProb, ssPdf, (1.0f - ratioR) * CosineHemispherePdf(fabsf(cosI))));
    }

    Vec3f ssTerm(0.0f);
    float ssPdf = 0.0f;
    Vec3f whRaw = reflect ? (wo + wi) : (wo * etaI + wi * etaT);
    float whLen2 = LengthSquared(whRaw);
    if (whLen2 > 1e-12f) {
        Vec3f wh = whRaw / sqrtf(whLen2);
        if (wh.z < 0.0f) wh = -wh;
        Vec3f whVis = entering ? wh : -wh;
        float woDotWhVis = Dot(wo, whVis);
        float wiDotWhVis = Dot(wi, whVis);
        if (woDotWhVis > 1e-6f) {
            Vec3f Fv = EvalGlassThinFilmFresnel(woDotWhVis, etaI, etaT, thinWalled, mat.iridescence,
                                                mat.iridescenceIor, mat.iridescenceThicknessNm);
            float pF = GlassThinFilmSampleProb(Fv);
            float vndfPdf = PdfGGXVNDF(woPos, wh, ax, ay);
            if (reflect) {
                if (wiDotWhVis > 1e-6f) {
                    float D = GGX_D(wh, ax, ay);
                    float G = GGX_G(woPos, wiPos, ax, ay);
                    ssTerm = Fv * (D * G / (4.0f * fabsf(cosO) * fabsf(cosI)));
                    ssPdf = pF * vndfPdf / fmaxf(1e-6f, 4.0f * woDotWhVis);
                }
            } else if (wiDotWhVis < -1e-6f) {
                float denom = woDotWhVis * etaI + wiDotWhVis * etaT;
                if (fabsf(denom) >= 1e-6f) {
                    float D = GGX_D(wh, ax, ay);
                    float G = GGX_G(woPos, wiPos, ax, ay);
                    float dwhDwi = (etaT * etaT * fabsf(wiDotWhVis)) / (denom * denom);
                    ssTerm = (Vec3f(1.0f) - Fv) *
                             (D * G * fabsf(woDotWhVis) * fabsf(wiDotWhVis) * (etaI * etaI) /
                              (fabsf(cosO) * fabsf(cosI) * denom * denom));
                    ssPdf = (1.0f - pF) * vndfPdf * dwhDwi;
                }
            }
        }
    }

    float msTerm = 0.0f;
    float msBranchProb = reflect ? ratioR : (1.0f - ratioR);
    if (rMeanGlass > 0.02f) {
        float etaRelI = (thinWalled || reflect) ? etaRel : (etaI / fmaxf(1e-4f, etaT));
        float eI = thinWalled ? LookupGgxE(fabsf(cosI), rMeanGlass)
                              : LookupDielectricE(dielectricELut, fabsf(cosI), rMeanGlass, etaRelI);
        float eAvg = thinWalled ? LookupGgxEAvg(rMeanGlass)
                                : LookupDielectricEAvg(dielectricEAvgLut, rMeanGlass, etaRelI);
        float radScale = reflect ? 1.0f : ((etaI * etaI) / (etaT * etaT));
        msTerm =
            msBranchProb * (1.0f - eO) * (1.0f - eI) * radScale / (kPi * fmaxf(1e-4f, 1.0f - eAvg));
    }
    Vec3f out = tint * (ssTerm + Vec3f(msTerm));
    return make_float4(out.x, out.y, out.z,
                       Lerp(msProb, ssPdf, msBranchProb * CosineHemispherePdf(fabsf(cosI))));
}

PBRT_BSDF_NOINLINE float4 EvalGlassMirrorBSDFImpl(const GpuMaterial& mat, Vec3f wo, Vec3f wi,
                                                  float etaIOverride, float etaTOverride,
                                                  const float* dielectricELut,
                                                  const float* dielectricEAvgLut) {
    auto type = static_cast<MaterialType>(mat.type);
    if (type == MaterialType::kMirror) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (mat.iridescence > 1e-4f) {
        return EvalGlassMirrorThinFilmBSDF(mat, wo, wi, etaIOverride, etaTOverride, dielectricELut,
                                           dielectricEAvgLut);
    }
    float pdf = 0.0f;
    float g = EvalGlassMirrorGeom(mat.roughness, mat.roughnessV, mat.eta, mat.flags, wo, wi, &pdf,
                                  etaIOverride, etaTOverride, dielectricELut, dielectricEAvgLut);
    Vec3f out = (SameHemisphere(wo, wi) ? mat.specular : mat.albedo) * g;
    return make_float4(out.x, out.y, out.z, pdf);
}

PBRT_HD Vec3f EvalGlassMirrorBSDF(const GpuMaterial& mat, const Vec3f& wo, const Vec3f& wi,
                                  float* pdfOut = nullptr, float etaIOverride = -1.0f,
                                  float etaTOverride = -1.0f, const float* dielectricELut = nullptr,
                                  const float* dielectricEAvgLut = nullptr) {
    float4 r = EvalGlassMirrorBSDFImpl(mat, wo, wi, etaIOverride, etaTOverride, dielectricELut,
                                       dielectricEAvgLut);
    if (pdfOut != nullptr) *pdfOut = r.w;
    return Vec3f(r.x, r.y, r.z);
}

PBRT_HD BSDFSample SampleGlassMirrorBSDF(const GpuMaterial& mat, const Vec3f& wo, const Vec2f& u,
                                         float uChoice, float etaIOverride = -1.0f,
                                         float etaTOverride = -1.0f,
                                         const float* dielectricELut = nullptr,
                                         const float* dielectricEAvgLut = nullptr) {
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
        Vec3f Fv = EvalGlassThinFilmFresnel(fabsf(cosO), etaI, etaT, thinWalled, mat.iridescence,
                                            mat.iridescenceIor, mat.iridescenceThicknessNm);
        float pRefl = (mat.iridescence > 1e-4f) ? GlassThinFilmSampleProb(Fv) : Fv.x;
        if (uChoice < pRefl || pRefl >= 0.999999f) {
            s.wiLocal = Vec3f(-wo.x, -wo.y, wo.z);
            s.f = mat.specular * Fv / fabsf(s.wiLocal.z);
            s.pdf = pRefl;
            s.isDelta = true;
            s.valid = true;
            return s;
        }
        if (thinWalled) {
            s.wiLocal = -wo;
            s.f = mat.albedo * (Vec3f(1.0f) - Fv) / fmaxf(1e-6f, fabsf(s.wiLocal.z));
            s.pdf = 1.0f - pRefl;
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
        s.f = mat.albedo * (Vec3f(1.0f) - Fv) * (factor / fmaxf(1e-6f, fabsf(wi.z)));
        s.pdf = 1.0f - pRefl;
        s.isDelta = true;
        s.isTransmission = true;
        s.valid = true;
        return s;
    }

    float rEffU = thinWalled ? ThinDielectricRoughness(mat.roughness, mat.eta) : mat.roughness;
    float rEffV = thinWalled ? ThinDielectricRoughness(mat.roughnessV, mat.eta) : mat.roughnessV;
    float rMeanGlass = 0.5f * (rEffU + rEffV);
    float etaRel = thinWalled ? mat.eta : (etaT / fmaxf(1e-4f, etaI));
    float etaBig = (etaRel >= 1.0f) ? etaRel : (1.0f / fmaxf(1e-4f, etaRel));
    float f0B = (etaBig - 1.0f) / fmaxf(1e-4f, etaBig + 1.0f);
    f0B *= f0B;
    float fAvgEnter = f0B + (1.0f - f0B) * (1.0f / 21.0f);
    float fAvgSlab = (2.0f * fAvgEnter) / (1.0f + fAvgEnter);
    float ratioR = thinWalled
                       ? fAvgSlab
                       : ((etaRel >= 1.0f)
                              ? fAvgEnter
                              : Clamp(1.0f - (1.0f - fAvgEnter) / (etaBig * etaBig), 0.0f, 0.99f));
    float eO = 1.0f;
    if (rMeanGlass > 0.02f) {
        eO = thinWalled ? LookupGgxE(fabsf(cosO), rMeanGlass)
                        : LookupDielectricE(dielectricELut, fabsf(cosO), rMeanGlass, etaRel);
    }
    float msProb = (rMeanGlass > 0.02f) ? Clamp(1.0f - eO, 0.0f, 0.5f) : 0.0f;

    if (msProb > 0.0f && uChoice < msProb) {
        float uBranch = uChoice / msProb;
        Vec3f wiCos = SampleCosineHemisphere(u);
        bool chooseReflect = (uBranch < ratioR);
        s.wiLocal = chooseReflect ? (entering ? wiCos : -wiCos) : (entering ? -wiCos : wiCos);
        s.isTransmission = !chooseReflect;
    } else {
        float uRem = (msProb > 0.0f) ? ((uChoice - msProb) / fmaxf(1e-6f, 1.0f - msProb)) : uChoice;
        float ax = RoughnessToAlpha(rEffU);
        float ay = RoughnessToAlpha(rEffV);
        Vec3f woPos = entering ? wo : -wo;
        Vec3f wh = SampleGGXVNDF(woPos, ax, ay, u);
        Vec3f whVis = entering ? wh : -wh;

        float woDotWhVis = Dot(wo, whVis);
        if (woDotWhVis <= 1e-6f) return s;

        float F = FresnelDielectric(woDotWhVis, etaI, etaT);
        if (thinWalled && F < 1.0f) {
            F = (2.0f * F) / (1.0f + F);
        }
        float pF = (mat.iridescence > 1e-4f)
                       ? GlassThinFilmSampleProb(EvalGlassThinFilmFresnel(
                             woDotWhVis, etaI, etaT, thinWalled, mat.iridescence,
                             mat.iridescenceIor, mat.iridescenceThicknessNm))
                       : F;
        if (uRem < pF) {
            s.wiLocal = Reflect(wo, whVis);
            if (!SameHemisphere(wo, s.wiLocal)) return s;
        } else if (thinWalled) {
            Vec3f wiRefl = Reflect(wo, whVis);
            if (!SameHemisphere(wo, wiRefl)) return s;
            s.wiLocal = Vec3f(wiRefl.x, wiRefl.y, -wiRefl.z);
            s.isTransmission = true;
        } else {
            if (!Refract(wo, whVis, etaI / etaT, &s.wiLocal)) {
                return s;
            }
            if (SameHemisphere(wo, s.wiLocal)) return s;
            s.isTransmission = true;
        }
    }
    s.f = EvalGlassMirrorBSDF(mat, wo, s.wiLocal, &s.pdf, etaI, etaT, dielectricELut,
                              dielectricEAvgLut);
    s.valid = (s.pdf > 1e-6f);
    return s;
}

// ---------------------------------------------------------------------------
// Category 3: Special / Uber-Principled / Interface / Mix helpers
// ---------------------------------------------------------------------------
PBRT_HD Vec3f EvalInterfaceBSDF(float* pdfOut = nullptr) {
    if (pdfOut != nullptr) *pdfOut = 0.0f;
    return Vec3f(0.0f);
}

PBRT_HD BSDFSample SampleInterfaceBSDF(const Vec3f& wo) {
    BSDFSample s;
    if (fabsf(wo.z) < 1e-6f) return s;
    s.wiLocal = -wo;
    s.f = Vec3f(1.0f / fmaxf(1e-6f, fabsf(s.wiLocal.z)));
    s.pdf = 1.0f;
    s.isDelta = true;
    s.isTransmission = true;
    s.valid = true;
    return s;
}

PBRT_BSDF_NOINLINE Vec3f EvalPrincipledUberBSDF(
    const GpuMaterial& mat, const GpuMaterialExt& ext, const Vec3f& wo, const Vec3f& wi,
    float* pdfOut = nullptr, float etaIOverride = -1.0f, float etaTOverride = -1.0f,
    const float* dielectricELut = nullptr, const float* dielectricEAvgLut = nullptr,
    const float* sheenLtcLut = nullptr, float eta1 = 1.0f) {
    if (pdfOut != nullptr) *pdfOut = 0.0f;
    if (fabsf(wo.z) < 1e-6f || fabsf(wi.z) < 1e-6f) return Vec3f(0.0f);

    float transW = Clamp(ext.transmissionWeight, 0.0f, 1.0f);
    float sssW = Clamp(ext.subsurfaceWeight, 0.0f, 1.0f);
    float m = Clamp(mat.metallic, 0.0f, 1.0f);
    float glassWeight = (1.0f - m) * transW;
    float remWeight = 1.0f - glassWeight;
    float sssTransProb = (1.0f - m) * (1.0f - transW) * sssW * 0.5f;
    float opaqueProb = fmaxf(0.0f, remWeight - sssTransProb);
    float mEff = (remWeight > 1e-6f) ? Clamp(m / remWeight, 0.0f, 1.0f) : 1.0f;
    float eta1Eff = (etaIOverride > 0.0f) ? etaIOverride : eta1;

    if (wo.z <= 0.0f) {
        // Exiting dielectric back-face only uses the transmissive dielectric portion
        if (glassWeight <= 1e-5f) return Vec3f(0.0f);
        float gPdf = 0.0f;
        Vec3f fg = EvalGlassMirrorBSDF(mat, wo, wi, &gPdf, etaIOverride, etaTOverride,
                                       dielectricELut, dielectricEAvgLut);
        if (pdfOut != nullptr) *pdfOut = gPdf;
        return fg * glassWeight;
    }

    // Entering front-face
    if (wi.z > 0.0f) {
        Vec3f fOpaque(0.0f);
        float opPdf = 0.0f;
        if (remWeight > 1e-5f) {
            GpuMaterial opMat = mat;
            opMat.metallic = mEff;
            fOpaque = EvalGlossyBSDF(opMat, wo, wi, &opPdf, &ext, sheenLtcLut, 1.0f - 0.5f * sssW,
                                     eta1Eff);
        }
        Vec3f fGlassRefl(0.0f);
        float gPdf = 0.0f;
        if (glassWeight > 1e-5f) {
            fGlassRefl = EvalGlassMirrorBSDF(mat, wo, wi, &gPdf, etaIOverride, etaTOverride,
                                             dielectricELut, dielectricEAvgLut);
        }
        if (pdfOut != nullptr) {
            *pdfOut = glassWeight * gPdf + opaqueProb * opPdf;
        }
        return fOpaque * remWeight + fGlassRefl * glassWeight;
    }

    // Transmission (wi.z < 0)
    Vec3f fTotal(0.0f);
    float pdfTotal = 0.0f;
    if (glassWeight > 1e-5f) {
        float gPdf = 0.0f;
        Vec3f fGlassT = EvalGlassMirrorBSDF(mat, wo, wi, &gPdf, etaIOverride, etaTOverride,
                                            dielectricELut, dielectricEAvgLut);
        fTotal += fGlassT * glassWeight;
        pdfTotal += glassWeight * gPdf;
    }
    if (sssTransProb > 1e-5f) {
        float cosO = wo.z;
        float absCosI = -wi.z;
        float rMean = 0.5f * (mat.roughness + mat.roughnessV);
        float f0Base = (mat.eta - eta1Eff) / fmaxf(1e-4f, mat.eta + eta1Eff);
        f0Base *= f0Base;
        float specFac = Clamp(mat.specularFactor, 0.0f, 1.0f);
        Vec3f dielF0 = Min(Vec3f(f0Base) * mat.specular, Vec3f(1.0f)) * specFac;
        Vec3f fAvg = dielF0 + (Vec3f(specFac) - dielF0) * (1.0f / 21.0f);
        Vec3f fMO = dielF0 + (Vec3f(specFac) - dielF0) * SchlickPow5(cosO);
        Vec3f fMI = dielF0 + (Vec3f(specFac) - dielF0) * SchlickPow5(absCosI);
        Vec3f kDT = ComputeReciprocalDiffAtten(cosO, absCosI, rMean, fMO, fMI, fAvg);
        Vec3f fDiffT =
            EvalEonDiffuse(mat.albedo, mat.roughness, wo, Vec3f(wi.x, wi.y, absCosI)) * kDT;
        fTotal += fDiffT * sssTransProb;
        pdfTotal += sssTransProb * CosineHemispherePdf(absCosI);
    }
    if (pdfOut != nullptr) *pdfOut = pdfTotal;
    return fTotal;
}

PBRT_BSDF_NOINLINE BSDFSample SamplePrincipledUberBSDF(
    const GpuMaterial& mat, const GpuMaterialExt& ext, const Vec3f& wo, const Vec2f& u,
    float uChoice, float etaIOverride = -1.0f, float etaTOverride = -1.0f,
    const float* dielectricELut = nullptr, const float* dielectricEAvgLut = nullptr,
    const float* sheenLtcLut = nullptr, float eta1 = 1.0f) {
    BSDFSample s;
    if (fabsf(wo.z) < 1e-6f) return s;

    float transW = Clamp(ext.transmissionWeight, 0.0f, 1.0f);
    float sssW = Clamp(ext.subsurfaceWeight, 0.0f, 1.0f);
    float m = Clamp(mat.metallic, 0.0f, 1.0f);
    float glassWeight = (1.0f - m) * transW;
    float remWeight = 1.0f - glassWeight;
    float sssTransProb = (1.0f - m) * (1.0f - transW) * sssW * 0.5f;
    float opaqueProb = fmaxf(0.0f, remWeight - sssTransProb);
    float mEff = (remWeight > 1e-6f) ? Clamp(m / remWeight, 0.0f, 1.0f) : 1.0f;
    float eta1Eff = (etaIOverride > 0.0f) ? etaIOverride : eta1;

    if (wo.z <= 0.0f) {
        if (glassWeight <= 1e-5f) return s;
        s = SampleGlassMirrorBSDF(mat, wo, u, uChoice, etaIOverride, etaTOverride, dielectricELut,
                                  dielectricEAvgLut);
        if (s.valid) s.f = s.f * glassWeight;
        return s;
    }

    if (uChoice < glassWeight) {
        float uG = uChoice / fmaxf(1e-6f, glassWeight);
        s = SampleGlassMirrorBSDF(mat, wo, u, uG, etaIOverride, etaTOverride, dielectricELut,
                                  dielectricEAvgLut);
        if (!s.valid) return s;
        if (s.isDelta) {
            s.f = s.f * glassWeight;
            s.pdf *= glassWeight;
            return s;
        }
        s.f = EvalPrincipledUberBSDF(mat, ext, wo, s.wiLocal, &s.pdf, etaIOverride, etaTOverride,
                                     dielectricELut, dielectricEAvgLut, sheenLtcLut, eta1Eff);
        s.valid = (s.pdf > 1e-6f);
        return s;
    }

    if (uChoice < glassWeight + sssTransProb) {
        Vec3f wiCos = SampleCosineHemisphere(u);
        s.wiLocal = Vec3f(wiCos.x, wiCos.y, -wiCos.z);
        s.isTransmission = true;
    } else if (opaqueProb > 1e-6f) {
        float uG = (uChoice - glassWeight - sssTransProb) / opaqueProb;
        GpuMaterial opMat = mat;
        opMat.metallic = mEff;
        BSDFSample sg = SampleGlossyBSDF(opMat, wo, u, uG, &ext, sheenLtcLut, eta1Eff);
        if (!sg.valid) return s;
        s.wiLocal = sg.wiLocal;
        s.isDelta = sg.isDelta;
        if (s.isDelta) {
            s.f = sg.f * remWeight;
            s.pdf = sg.pdf * opaqueProb;
            s.valid = true;
            return s;
        }
    } else {
        return s;
    }
    s.f = EvalPrincipledUberBSDF(mat, ext, wo, s.wiLocal, &s.pdf, etaIOverride, etaTOverride,
                                 dielectricELut, dielectricEAvgLut, sheenLtcLut, eta1Eff);
    s.valid = (s.pdf > 1e-6f);
    return s;
}

// ---------------------------------------------------------------------------
// Generic Dispatchers (used by host/unit tests)
// ---------------------------------------------------------------------------
PBRT_HD Vec3f EvalBSDF(const GpuMaterial& mat, const Vec3f& wo, const Vec3f& wi,
                       float* pdfOut = nullptr, const GpuMaterialExt* matExt = nullptr,
                       const float* dielectricELut = nullptr,
                       const float* dielectricEAvgLut = nullptr, const float* sheenLtcLut = nullptr,
                       float eta1 = 1.0f) {
    auto cat = static_cast<MaterialCategory>(mat.category);
    if (cat == MaterialCategory::kMatte) {
        return EvalMatteBSDF(mat, wo, wi, pdfOut, eta1);
    }
    if (cat == MaterialCategory::kGlossy) {
        return EvalGlossyBSDF(mat, wo, wi, pdfOut, matExt, sheenLtcLut, 1.0f, eta1);
    }
    if (cat == MaterialCategory::kSpecial) {
        auto type = static_cast<MaterialType>(mat.type);
        if (type == MaterialType::kHair) return EvalHairBSDF(mat, wo, wi, pdfOut, 0.0f, matExt);
        if (type == MaterialType::kInterface) return EvalInterfaceBSDF(pdfOut);
        if (type == MaterialType::kPrincipled && matExt != nullptr) {
            return EvalPrincipledUberBSDF(mat, *matExt, wo, wi, pdfOut, -1.0f, -1.0f,
                                          dielectricELut, dielectricEAvgLut, sheenLtcLut, eta1);
        }
        if (type == MaterialType::kLayered || type == MaterialType::kPrincipled) {
            return EvalGlossyBSDF(mat, wo, wi, pdfOut, matExt, sheenLtcLut, 1.0f, eta1);
        }
        return EvalMatteBSDF(mat, wo, wi, pdfOut, eta1);
    }
    return EvalGlassMirrorBSDF(mat, wo, wi, pdfOut, -1.0f, -1.0f, dielectricELut,
                               dielectricEAvgLut);
}

PBRT_HD BSDFSample SampleBSDF(const GpuMaterial& mat, const Vec3f& wo, const Vec2f& u,
                              float uChoice, const GpuMaterialExt* matExt = nullptr,
                              const float* dielectricELut = nullptr,
                              const float* dielectricEAvgLut = nullptr,
                              const float* sheenLtcLut = nullptr, float eta1 = 1.0f) {
    auto cat = static_cast<MaterialCategory>(mat.category);
    if (cat == MaterialCategory::kMatte) {
        return SampleMatteBSDF(mat, wo, u, uChoice, eta1);
    }
    if (cat == MaterialCategory::kGlossy) {
        return SampleGlossyBSDF(mat, wo, u, uChoice, matExt, sheenLtcLut, eta1);
    }
    if (cat == MaterialCategory::kSpecial) {
        auto type = static_cast<MaterialType>(mat.type);
        if (type == MaterialType::kHair) return SampleHairBSDF(mat, wo, u, uChoice, 0.0f, matExt);
        if (type == MaterialType::kInterface) return SampleInterfaceBSDF(wo);
        if (type == MaterialType::kPrincipled && matExt != nullptr) {
            return SamplePrincipledUberBSDF(mat, *matExt, wo, u, uChoice, -1.0f, -1.0f,
                                            dielectricELut, dielectricEAvgLut, sheenLtcLut, eta1);
        }
        if (type == MaterialType::kLayered || type == MaterialType::kPrincipled) {
            return SampleGlossyBSDF(mat, wo, u, uChoice, matExt, sheenLtcLut, eta1);
        }
        return SampleMatteBSDF(mat, wo, u, uChoice, eta1);
    }
    return SampleGlassMirrorBSDF(mat, wo, u, uChoice, -1.0f, -1.0f, dielectricELut,
                                 dielectricEAvgLut);
}

#undef PBRT_BSDF_NOINLINE

} // namespace pbrt
