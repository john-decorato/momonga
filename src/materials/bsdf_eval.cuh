#pragma once

#include "core/math.cuh"
#include "materials/hair_bsdf.cuh"
#include "materials/material.cuh"
#include "materials/microfacet.cuh"
#include "materials/multiscatter_lut.cuh"
#include "materials/p2_luts.cuh"
#include "materials/thin_film.cuh"
#include "sampling/distributions.cuh"

#include <type_traits>

namespace pbrt {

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

template <typename T> struct BsdfColorTraits;

template <> struct BsdfColorTraits<float> {
    static PBRT_HD float Zero() { return 0.0f; }
    static PBRT_HD float One() { return 1.0f; }
    static PBRT_HD float Splat(float v) { return v; }
    static PBRT_HD float Add(float a, float b) { return a + b; }
    static PBRT_HD float Sub(float a, float b) { return a - b; }
    static PBRT_HD float Mul(float a, float b) { return a * b; }
    static PBRT_HD float Div(float a, float b) { return a / b; }
    static PBRT_HD float Scale(float a, float s) { return a * s; }
    static PBRT_HD float LerpVal(float t, float a, float b) { return Lerp(t, a, b); }
    static PBRT_HD float MinVal(float a, float b) { return fminf(a, b); }
    static PBRT_HD float MaxVal(float a, float b) { return fmaxf(a, b); }
    static PBRT_HD float ClampVal(float v, float lo, float hi) { return Clamp(v, lo, hi); }
    static PBRT_HD float MaxComp(float v) { return v; }
    static PBRT_HD bool IsFiniteVal(float v) { return isfinite(v); }
    static PBRT_HD float OneMinus(float v) { return 1.0f - v; }
    static PBRT_HD float FresnelCond(float cosTheta, float etaI, float eta, float k) {
        return FresnelConductor(cosTheta, Vec3f(etaI), Vec3f(eta), Vec3f(k)).x;
    }
};

template <> struct BsdfColorTraits<Vec3f> {
    static PBRT_HD Vec3f Zero() { return Vec3f(0.0f); }
    static PBRT_HD Vec3f One() { return Vec3f(1.0f); }
    static PBRT_HD Vec3f Splat(float v) { return Vec3f(v); }
    static PBRT_HD Vec3f Add(const Vec3f& a, const Vec3f& b) { return a + b; }
    static PBRT_HD Vec3f Sub(const Vec3f& a, const Vec3f& b) { return a - b; }
    static PBRT_HD Vec3f Mul(const Vec3f& a, const Vec3f& b) { return a * b; }
    static PBRT_HD Vec3f Div(const Vec3f& a, const Vec3f& b) { return a / b; }
    static PBRT_HD Vec3f Scale(const Vec3f& a, float s) { return a * s; }
    static PBRT_HD Vec3f LerpVal(float t, const Vec3f& a, const Vec3f& b) { return Lerp(t, a, b); }
    static PBRT_HD Vec3f MinVal(const Vec3f& a, const Vec3f& b) { return Min(a, b); }
    static PBRT_HD Vec3f MaxVal(const Vec3f& a, const Vec3f& b) { return Max(a, b); }
    static PBRT_HD Vec3f ClampVal(const Vec3f& v, float lo, float hi) {
        return ClampVec(v, lo, hi);
    }
    static PBRT_HD float MaxComp(const Vec3f& v) { return MaxComponent(v); }
    static PBRT_HD bool IsFiniteVal(const Vec3f& v) { return IsFinite(v); }
    static PBRT_HD Vec3f OneMinus(const Vec3f& v) { return Vec3f(1.0f) - v; }
    static PBRT_HD Vec3f FresnelCond(float cosTheta, float etaI, const Vec3f& eta, const Vec3f& k) {
        return FresnelConductor(cosTheta, Vec3f(etaI), eta, k);
    }
};

template <> struct BsdfColorTraits<float4> {
    static PBRT_HD float4 Zero() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }
    static PBRT_HD float4 One() { return make_float4(1.0f, 1.0f, 1.0f, 1.0f); }
    static PBRT_HD float4 Splat(float v) { return make_float4(v, v, v, v); }
    static PBRT_HD float4 Add(float4 a, float4 b) {
        return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    static PBRT_HD float4 Sub(float4 a, float4 b) {
        return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
    }
    static PBRT_HD float4 Mul(float4 a, float4 b) {
        return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
    }
    static PBRT_HD float4 Div(float4 a, float4 b) {
        return make_float4(a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w);
    }
    static PBRT_HD float4 Scale(float4 a, float s) {
        return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
    }
    static PBRT_HD float4 LerpVal(float t, float4 a, float4 b) {
        return make_float4(Lerp(t, a.x, b.x), Lerp(t, a.y, b.y), Lerp(t, a.z, b.z),
                           Lerp(t, a.w, b.w));
    }
    static PBRT_HD float4 MinVal(float4 a, float4 b) {
        return make_float4(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z), fminf(a.w, b.w));
    }
    static PBRT_HD float4 MaxVal(float4 a, float4 b) {
        return make_float4(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w));
    }
    static PBRT_HD float4 ClampVal(float4 v, float lo, float hi) {
        return make_float4(Clamp(v.x, lo, hi), Clamp(v.y, lo, hi), Clamp(v.z, lo, hi),
                           Clamp(v.w, lo, hi));
    }
    static PBRT_HD float MaxComp(float4 v) { return fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)); }
    static PBRT_HD bool IsFiniteVal(float4 v) {
        return isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w);
    }
    static PBRT_HD float4 OneMinus(float4 v) {
        return make_float4(1.0f - v.x, 1.0f - v.y, 1.0f - v.z, 1.0f - v.w);
    }
    static PBRT_HD float4 FresnelCond(float cosTheta, float etaI, float4 eta, float4 k) {
        Vec3f f012 = FresnelConductor(cosTheta, Vec3f(etaI), Vec3f(eta.x, eta.y, eta.z),
                                      Vec3f(k.x, k.y, k.z));
        float f3 = FresnelConductor(cosTheta, Vec3f(etaI), Vec3f(eta.w), Vec3f(k.w)).x;
        return make_float4(f012.x, f012.y, f012.z, f3);
    }
};

// Energy-Preserving Oren-Nayar (EON, Portanier / Hermes 2024, OpenPBR Diffuse)
PBRT_HD float EonDirectionalAlbedo(float mu, float r) {
    float c1 = 0.5f - 2.0f / (3.0f * kPi);
    float af = 1.0f / (1.0f + c1 * r);
    float g = 0.289203f + mu * (-0.325200f + mu * (-0.096477f + mu * (0.083425f + mu * 0.050200f)));
    return Clamp(af * (1.0f + r * g), 0.01f, 1.0f);
}

template <typename ColorT>
PBRT_HD ColorT EvalEonDiffuseT(const ColorT& kd, float roughness, const Vec3f& wo,
                               const Vec3f& wi) {
    using CT = BsdfColorTraits<ColorT>;
    float r = Clamp(roughness, 0.0f, 1.0f);
    if (r <= 0.0f) {
        return CT::Scale(kd, kInvPi);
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
    ColorT kdC = CT::ClampVal(kd, 0.0f, 1.0f);
    ColorT denom = CT::MaxVal(CT::Splat(1e-5f), CT::Sub(CT::One(), CT::Scale(kdC, 1.0f - eAvg)));
    ColorT rhoMs = CT::Div(CT::Scale(CT::Mul(kdC, kdC), eAvg), denom);
    ColorT fMs = CT::Scale(rhoMs, (1.0f - eO) * (1.0f - eI) / (kPi * fmaxf(1e-5f, 1.0f - eAvg)));
    return CT::MaxVal(CT::Zero(), CT::Add(CT::Scale(kd, fSs), fMs));
}

PBRT_HD Vec3f EvalEonDiffuse(const Vec3f& kd, float roughness, const Vec3f& wo, const Vec3f& wi) {
    return EvalEonDiffuseT<Vec3f>(kd, roughness, wo, wi);
}

PBRT_HD float EvalEonDiffuseScalar(float kd, float roughness, const Vec3f& wo, const Vec3f& wi) {
    return EvalEonDiffuseT<float>(kd, roughness, wo, wi);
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
template <typename ColorT>
PBRT_HD ColorT FresnelF82T(float cosTheta, const ColorT& f0, const ColorT& f82Tint) {
    using CT = BsdfColorTraits<ColorT>;
    float c = Clamp(cosTheta, 0.0f, 1.0f);
    ColorT oneMinusF0 = CT::Sub(CT::One(), f0);
    ColorT fSchlick = CT::Add(f0, CT::Scale(oneMinusF0, SchlickPow5(c)));
    ColorT fSchlick82 = CT::Add(f0, CT::Scale(oneMinusF0, 0.46266437f));
    ColorT b = CT::Scale(CT::Sub(fSchlick82, CT::Mul(f82Tint, fSchlick82)), 17.651385f);
    float om = 1.0f - c;
    float om2 = om * om;
    float weight = c * om2 * om2 * om2;
    return CT::ClampVal(CT::Sub(fSchlick, CT::Scale(b, weight)), 0.0f, 1.0f);
}

PBRT_HD Vec3f FresnelF82(float cosTheta, const Vec3f& f0, const Vec3f& f82Tint) {
    return FresnelF82T<Vec3f>(cosTheta, f0, f82Tint);
}

PBRT_HD float FresnelF82Scalar(float cosTheta, float f0, float f82Tint) {
    return FresnelF82T<float>(cosTheta, f0, f82Tint);
}

template <typename ColorT>
PBRT_HD ColorT ComputeConductorFAvgT(const ColorT& eta, const ColorT& k, float eta1 = 1.0f) {
    using CT = BsdfColorTraits<ColorT>;
    // 4-point midpoint rule for 2 * integral_0^1 F(mu) * mu dmu
    const float mus[4] = {0.125f, 0.375f, 0.625f, 0.875f};
    ColorT sum = CT::Zero();
    for (int i = 0; i < 4; ++i) {
        sum = CT::Add(sum, CT::Scale(CT::FresnelCond(mus[i], eta1, eta, k), 0.5f * mus[i]));
    }
    return CT::ClampVal(sum, 0.0f, 1.0f);
}

PBRT_HD Vec3f ComputeConductorFAvg(const Vec3f& eta, const Vec3f& k, float eta1 = 1.0f) {
    return ComputeConductorFAvgT<Vec3f>(eta, k, eta1);
}

template <typename ColorT> PBRT_HD ColorT KullaContyFmsFactorT(const ColorT& fAvg, float eAvg) {
    using CT = BsdfColorTraits<ColorT>;
    ColorT denom = CT::MaxVal(CT::Splat(1e-4f), CT::Sub(CT::One(), CT::Scale(fAvg, 1.0f - eAvg)));
    return CT::Div(CT::Scale(CT::Mul(fAvg, fAvg), eAvg), denom);
}

PBRT_HD Vec3f KullaContyFmsFactor(const Vec3f& fAvg, float eAvg) {
    return KullaContyFmsFactorT<Vec3f>(fAvg, eAvg);
}

template <typename ColorT>
PBRT_HD ColorT EvalKullaContyMultiScatterT(const ColorT& fAvg, float cosO, float cosI,
                                           float rough) {
    using CT = BsdfColorTraits<ColorT>;
    if (rough <= 0.02f) return CT::Zero();
    float eo = LookupGgxE(cosO, rough);
    float ei = LookupGgxE(cosI, rough);
    float eAvg = LookupGgxEAvg(rough);
    float oneMinusEAvg = fmaxf(1e-4f, 1.0f - eAvg);
    ColorT fMs = KullaContyFmsFactorT<ColorT>(fAvg, eAvg);
    float geom = (1.0f - eo) * (1.0f - ei) / (kPi * oneMinusEAvg);
    return CT::Scale(fMs, geom);
}

PBRT_HD Vec3f EvalKullaContyMultiScatter(const Vec3f& fAvg, float cosO, float cosI, float rough) {
    return EvalKullaContyMultiScatterT<Vec3f>(fAvg, cosO, cosI, rough);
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

template <typename ColorT>
PBRT_HD ColorT ComputeReciprocalDiffAttenT(float cosO, float cosI, float rMean,
                                           const ColorT& fMacroO, const ColorT& fMacroI,
                                           const ColorT& fAvg) {
    using CT = BsdfColorTraits<ColorT>;
    float eO = LookupGgxE(cosO, rMean);
    float eI = LookupGgxE(cosI, rMean);
    ColorT c9999 = CT::Splat(0.9999f);
    ColorT specEO = CT::MinVal(c9999, CT::Add(CT::Scale(fMacroO, eO), CT::Scale(fAvg, 1.0f - eO)));
    ColorT specEI = CT::MinVal(c9999, CT::Add(CT::Scale(fMacroI, eI), CT::Scale(fAvg, 1.0f - eI)));
    ColorT specEAvg = CT::MinVal(c9999, fAvg);
    ColorT num = CT::Mul(CT::Sub(CT::One(), specEO), CT::Sub(CT::One(), specEI));
    ColorT den = CT::MaxVal(CT::Splat(1e-4f), CT::Sub(CT::One(), specEAvg));
    return CT::MaxVal(CT::Zero(), CT::Div(num, den));
}

PBRT_HD Vec3f ComputeReciprocalDiffAtten(float cosO, float cosI, float rMean, const Vec3f& fMacroO,
                                         const Vec3f& fMacroI, const Vec3f& fAvg) {
    return ComputeReciprocalDiffAttenT<Vec3f>(cosO, cosI, rMean, fMacroO, fMacroI, fAvg);
}

template <typename ColorT>
PBRT_HD ColorT EvalPrincipledSssTransCore(const GpuMaterial& mat, const Vec3f& wo, const Vec3f& wi,
                                          const ColorT& albedo, const ColorT& specular,
                                          float eta1Eff) {
    using CT = BsdfColorTraits<ColorT>;
    float cosO = wo.z;
    float absCosI = -wi.z;
    float rMean = 0.5f * (mat.roughness + mat.roughnessV);
    float f0Base = (mat.eta - eta1Eff) / fmaxf(1e-4f, mat.eta + eta1Eff);
    f0Base *= f0Base;
    float specFac = Clamp(mat.specularFactor, 0.0f, 1.0f);
    ColorT dielF0 = CT::Scale(CT::MinVal(CT::Scale(specular, f0Base), CT::One()), specFac);
    ColorT specDiff = CT::Sub(CT::Splat(specFac), dielF0);
    ColorT fAvg = CT::Add(dielF0, CT::Scale(specDiff, 1.0f / 21.0f));
    ColorT fMO = CT::Add(dielF0, CT::Scale(specDiff, SchlickPow5(cosO)));
    ColorT fMI = CT::Add(dielF0, CT::Scale(specDiff, SchlickPow5(absCosI)));
    ColorT kDT = ComputeReciprocalDiffAttenT<ColorT>(cosO, absCosI, rMean, fMO, fMI, fAvg);
    return CT::Mul(EvalEonDiffuseT<ColorT>(albedo, mat.roughness, wo, Vec3f(wi.x, wi.y, absCosI)),
                   kDT);
}

// ---------------------------------------------------------------------------
// Category 0: Matte (Lambertian / Oren-Nayar / Translucent)
// ---------------------------------------------------------------------------
template <typename Policy>
PBRT_HD typename Policy::Color EvalMatteBSDFCore(const GpuMaterial& mat, const Vec3f& wo,
                                                 const Vec3f& wi, const Policy& policy,
                                                 float* pdfOut) {
    using ColorT = typename Policy::Color;
    using CT = BsdfColorTraits<ColorT>;
    if (pdfOut != nullptr) *pdfOut = 0.0f;
    if (wo.z <= 0.0f) {
        return CT::Zero();
    }
    if (static_cast<MaterialType>(mat.type) == MaterialType::kTranslucent) {
        float pRefl = TranslucentReflectProb(mat);
        float specProb = TranslucentSpecProb(mat);
        if (specProb <= 0.0f) {
            if (wi.z > 0.0f) {
                if (pdfOut != nullptr) *pdfOut = pRefl * CosineHemispherePdf(wi.z);
                return policy.Finalize(
                    EvalEonDiffuseT<ColorT>(policy.Albedo(), mat.roughness, wo, wi));
            }
            if (wi.z < 0.0f) {
                if (pdfOut != nullptr) *pdfOut = (1.0f - pRefl) * CosineHemispherePdf(-wi.z);
                return policy.Finalize(EvalEonDiffuseT<ColorT>(
                    policy.TransmittanceK(), mat.roughness, wo, Vec3f(wi.x, wi.y, -wi.z)));
            }
            return CT::Zero();
        }
        float etaI = fmaxf(1e-4f, policy.Eta1());
        float cosO = wo.z;
        float rMean = 0.5f * (mat.roughness + mat.roughnessV);
        float f0 = (mat.eta - etaI) / fmaxf(1e-4f, mat.eta + etaI);
        f0 *= f0;
        float fAvg = f0 + (1.0f - f0) * (1.0f / 21.0f);
        ColorT specCol = policy.Specular();
        ColorT specO = CT::Scale(specCol, FresnelDielectric(cosO, etaI, mat.eta));
        if (wi.z > 0.0f) {
            float cosI = wi.z;
            Vec3f wh = wo + wi;
            float whLen2 = LengthSquared(wh);
            float specPdf = 0.0f;
            float specScalar = 0.0f;
            if (whLen2 > 1e-12f) {
                wh = wh / sqrtf(whLen2);
                float woDotWh = Dot(wo, wh);
                float ax = RoughnessToAlpha(mat.roughness);
                float ay = RoughnessToAlpha(mat.roughnessV);
                float F = FresnelDielectric(woDotWh, etaI, mat.eta);
                float D = GGX_D(wh, ax, ay);
                float G = GGX_G(wo, wi, ax, ay);
                specPdf = PdfGGXVNDF(wo, wh, ax, ay) / fmaxf(1e-6f, 4.0f * woDotWh);
                specScalar = F * D * G / (4.0f * cosO * cosI) +
                             EvalKullaContyMultiScatterT<float>(fAvg, cosO, cosI, rMean);
            }
            ColorT kD = ComputeReciprocalDiffAttenT<ColorT>(
                cosO, cosI, rMean, specO,
                CT::Scale(specCol, FresnelDielectric(cosI, etaI, mat.eta)),
                CT::Scale(specCol, fAvg));
            ColorT diff =
                CT::Mul(EvalEonDiffuseT<ColorT>(policy.Albedo(), mat.roughness, wo, wi), kD);
            if (pdfOut != nullptr) {
                *pdfOut = Lerp(specProb, pRefl * CosineHemispherePdf(cosI), specPdf);
            }
            return policy.Finalize(CT::Add(diff, CT::Scale(specCol, specScalar)));
        }
        if (wi.z < 0.0f) {
            float absCosI = -wi.z;
            Vec3f wiMir(wi.x, wi.y, absCosI);
            ColorT kDT = ComputeReciprocalDiffAttenT<ColorT>(
                cosO, absCosI, rMean, specO,
                CT::Scale(specCol, FresnelDielectric(absCosI, etaI, mat.eta)),
                CT::Scale(specCol, fAvg));
            if (pdfOut != nullptr) {
                *pdfOut = (1.0f - specProb) * (1.0f - pRefl) * CosineHemispherePdf(absCosI);
            }
            return policy.Finalize(CT::Mul(
                EvalEonDiffuseT<ColorT>(policy.TransmittanceK(), mat.roughness, wo, wiMir), kDT));
        }
        return CT::Zero();
    }
    if (!SameHemisphere(wo, wi) || wi.z <= 0.0f) {
        return CT::Zero();
    }
    if (pdfOut != nullptr) *pdfOut = CosineHemispherePdf(wi.z);
    return policy.Finalize(EvalEonDiffuseT<ColorT>(policy.Albedo(), mat.roughness, wo, wi));
}

struct RgbMattePolicy {
    using Color = Vec3f;
    const GpuMaterial& mat;
    float eta1;

    PBRT_HD Vec3f Albedo() const { return mat.albedo; }
    PBRT_HD Vec3f TransmittanceK() const { return mat.k; }
    PBRT_HD Vec3f Specular() const { return mat.specular; }
    PBRT_HD float Eta1() const { return eta1; }
    PBRT_HD Vec3f Finalize(const Vec3f& c) const { return c; }
    PBRT_HD bool SecondaryTerminated() const { return false; }
};

PBRT_HD Vec3f EvalMatteBSDF(const GpuMaterial& mat, const Vec3f& wo, const Vec3f& wi,
                            float* pdfOut = nullptr, float eta1 = 1.0f) {
    RgbMattePolicy policy{mat, eta1};
    return EvalMatteBSDFCore(mat, wo, wi, policy, pdfOut);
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
template <typename Policy>
PBRT_HD typename Policy::Color
ApplyPrincipledSheenAndCoatCore(float coatAlbLum, const Vec3f& sheenColorRgb, float sheenRoughness,
                                float clearcoat, float clearcoatRoughness,
                                const GpuMaterialExt* matExt, const float* sheenLtcLut,
                                typename Policy::Color baseBrdfIn, float basePdfIn, const Vec3f& wo,
                                const Vec3f& wi, const Policy& policy, float* pdfOut) {
    using ColorT = typename Policy::Color;
    using CT = BsdfColorTraits<ColorT>;
    Vec3f wh = Normalize(wo + wi);
    float woDotWh = fmaxf(1e-6f, Dot(wo, wh));
    ColorT baseBrdf = baseBrdfIn;
    float cosO = wo.z;
    float cosI = wi.z;
    float shProb = (Luminance(sheenColorRgb) > 1e-4f)
                       ? Clamp(0.25f * MaxComponent(sheenColorRgb), 0.05f, 0.35f)
                       : 0.0f;
    float basePdf = basePdfIn;
    if (shProb > 0.0f) {
        float sheenPdf = 0.0f;
        float shGeom = EvalLtcSheen(sheenLtcLut, Vec3f(1.0f), sheenRoughness, wo, wi, &sheenPdf).x;
        ColorT fSheen = CT::Scale(policy.SheenColor(sheenColorRgb), shGeom);
        float sheenAtten =
            1.0f - MaxComponent(sheenColorRgb) *
                       fmaxf(SheenDirectionalAlbedoLtc(sheenLtcLut, cosO, sheenRoughness),
                             SheenDirectionalAlbedoLtc(sheenLtcLut, cosI, sheenRoughness));
        baseBrdf = CT::Add(CT::Scale(baseBrdf, Clamp(sheenAtten, 0.0f, 1.0f)), fSheen);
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

        ColorT coatMod = CT::Splat(baseAtten);
        if (matExt != nullptr) {
            Vec3f cCol = Lerp(cc, Vec3f(1.0f), ClampVec(matExt->coatColor, 0.0f, 1.0f));
            coatMod = CT::Mul(coatMod, policy.CoatColor(cCol));
            float coatDarken = Clamp(matExt->coatDarkening, 0.0f, 1.0f);
            if (coatDarken > 0.0f) {
                float fAvgCoat = f0Coat + (1.0f - f0Coat) * (1.0f / 21.0f);
                float kr = Clamp(1.0f - (1.0f - fAvgCoat) / (coatIor * coatIor), 0.0f, 0.95f);
                float baseAlb = Clamp(coatAlbLum, 0.0f, 1.0f);
                float darkenS = baseAlb / fmaxf(1e-4f, 1.0f - kr * (1.0f - baseAlb));
                coatMod =
                    CT::Scale(coatMod, Lerp(cc * coatDarken, 1.0f, Clamp(darkenS, 0.0f, 1.0f)));
            }
        }

        float ccPdf = PdfGGXVNDF(wo, wh, axC, ayC) / fmaxf(1e-6f, 4.0f * woDotWh);
        *pdfOut = Lerp(ccProb, basePdf, ccPdf);
        return policy.Finalize(CT::Add(CT::Mul(baseBrdf, coatMod), CT::Splat(fCC)));
    }

    *pdfOut = basePdf;
    return policy.Finalize(baseBrdf);
}

struct RgbSheenCoatPolicy {
    using Color = Vec3f;
    PBRT_HD Vec3f SheenColor(const Vec3f& c) const { return c; }
    PBRT_HD Vec3f CoatColor(const Vec3f& c) const { return c; }
    PBRT_HD Vec3f Finalize(const Vec3f& c) const { return c; }
    PBRT_HD bool SecondaryTerminated() const { return false; }
};

PBRT_HD_NOINLINE float4 ApplyPrincipledSheenAndCoat(float coatAlbLum, Vec3f sheenColor,
                                                    float sheenRoughness, float clearcoat,
                                                    float clearcoatRoughness,
                                                    const GpuMaterialExt* matExt,
                                                    const float* sheenLtcLut, Vec3f baseBrdfIn,
                                                    float basePdfIn, Vec3f wo, Vec3f wi) {
    RgbSheenCoatPolicy policy{};
    float pdf = 0.0f;
    Vec3f out = ApplyPrincipledSheenAndCoatCore(coatAlbLum, sheenColor, sheenRoughness, clearcoat,
                                                clearcoatRoughness, matExt, sheenLtcLut, baseBrdfIn,
                                                basePdfIn, wo, wi, policy, &pdf);
    return make_float4(out.x, out.y, out.z, pdf);
}

template <typename ColorT>
PBRT_HD ColorT EvalConductorLanesCore(const ColorT& etaC, const ColorT& kC, const ColorT& fIrid,
                                      const ColorT& fIridAvg, bool hasIrid, float irid, float etaI,
                                      float woDotWh, float cosO, float cosI, float specGeom,
                                      float rMean) {
    using CT = BsdfColorTraits<ColorT>;
    ColorT F = CT::FresnelCond(woDotWh, etaI, etaC, kC);
    ColorT fAvg = ComputeConductorFAvgT<ColorT>(etaC, kC, etaI);
    if (hasIrid) {
        F = CT::LerpVal(irid, F, fIrid);
        fAvg = CT::LerpVal(irid, fAvg, fIridAvg);
    }
    ColorT fMs = EvalKullaContyMultiScatterT<ColorT>(fAvg, cosO, cosI, rMean);
    return CT::Add(CT::Scale(F, specGeom), fMs);
}

template <typename Policy>
PBRT_HD typename Policy::Color
EvalConductorBSDFCore(const GpuMaterial& mat, float cosO, float cosI, float woDotWh, float specGeom,
                      float specPdf, float rMean, float etaI, const Policy& policy, float* pdfOut) {
    using ColorT = typename Policy::Color;
    using CT = BsdfColorTraits<ColorT>;
    float msProb = (rMean > 0.02f) ? Clamp(1.0f - LookupGgxE(cosO, rMean), 0.0f, 0.45f) : 0.0f;
    *pdfOut = Lerp(msProb, specPdf, CosineHemispherePdf(cosI));
    ColorT etaC = policy.ConductorEta();
    ColorT kC = policy.ConductorK();
    bool hasIrid = (mat.iridescence > 1e-4f);
    float irid = hasIrid ? Clamp(mat.iridescence, 0.0f, 1.0f) : 0.0f;
    ColorT fIrid = hasIrid ? policy.MetalThinFilm(woDotWh, etaI, etaC, kC) : CT::Zero();
    ColorT fIridAvg = hasIrid ? policy.MetalThinFilm(0.667f, etaI, etaC, kC) : CT::Zero();
    if constexpr (std::is_same_v<ColorT, float4>) {
        Vec3f out012 = EvalConductorLanesCore<Vec3f>(
            Vec3f(etaC.x, etaC.y, etaC.z), Vec3f(kC.x, kC.y, kC.z),
            Vec3f(fIrid.x, fIrid.y, fIrid.z), Vec3f(fIridAvg.x, fIridAvg.y, fIridAvg.z), hasIrid,
            irid, etaI, woDotWh, cosO, cosI, specGeom, rMean);
        float out3 =
            policy.SecondaryTerminated()
                ? 0.0f
                : EvalConductorLanesCore<float>(etaC.w, kC.w, fIrid.w, fIridAvg.w, hasIrid, irid,
                                                etaI, woDotWh, cosO, cosI, specGeom, rMean);
        return policy.Finalize(make_float4(out012.x, out012.y, out012.z, out3));
    } else {
        return policy.Finalize(EvalConductorLanesCore<ColorT>(
            etaC, kC, fIrid, fIridAvg, hasIrid, irid, etaI, woDotWh, cosO, cosI, specGeom, rMean));
    }
}

template <typename ColorT>
PBRT_HD ColorT EvalPrincipledBaseCore(const ColorT& alb, const ColorT& specCol, const ColorT& fIrid,
                                      bool hasIrid, float irid, float m, float f0Base,
                                      float specFac, float tintFac, float schWh, float schO,
                                      float schI, float woDotWh, float specGeom, float eO, float eI,
                                      float eAvgMs, float msGeom, float rMean, float roughness,
                                      const Vec3f& wo, const Vec3f& wi, float diffScale) {
    using CT = BsdfColorTraits<ColorT>;
    ColorT dielectricF0 = CT::Scale(CT::MinVal(CT::Scale(specCol, f0Base), CT::One()), specFac);
    ColorT F_diel =
        CT::Add(dielectricF0, CT::Scale(CT::Sub(CT::Splat(specFac), dielectricF0), schWh));
    ColorT F_met = FresnelF82T<ColorT>(
        woDotWh, alb, CT::LerpVal(tintFac, CT::One(), CT::ClampVal(specCol, 0.0f, 1.0f)));
    ColorT F = CT::LerpVal(m, F_diel, F_met);
    if (hasIrid) {
        F = CT::LerpVal(irid, F, fIrid);
    }
    ColorT fAvgDiel =
        CT::Add(dielectricF0, CT::Scale(CT::Sub(CT::Splat(specFac), dielectricF0), 1.0f / 21.0f));
    ColorT fMs = CT::Zero();
    if (rMean > 0.02f) {
        ColorT fAvgMet = CT::Add(alb, CT::Scale(CT::Sub(CT::One(), alb), 1.0f / 21.0f));
        fMs = CT::Scale(CT::LerpVal(m, KullaContyFmsFactorT<ColorT>(fAvgDiel, eAvgMs),
                                    KullaContyFmsFactorT<ColorT>(fAvgMet, eAvgMs)),
                        msGeom);
    }
    ColorT fMacroO =
        CT::Add(dielectricF0, CT::Scale(CT::Sub(CT::Splat(specFac), dielectricF0), schO));
    ColorT fMacroI =
        CT::Add(dielectricF0, CT::Scale(CT::Sub(CT::Splat(specFac), dielectricF0), schI));
    if (hasIrid) {
        fMacroO = CT::MaxVal(fMacroO, F);
        fMacroI = CT::MaxVal(fMacroI, F);
    }
    ColorT spec = CT::Add(CT::Scale(F, specGeom), fMs);
    ColorT c9999 = CT::Splat(0.9999f);
    ColorT specEO =
        CT::MinVal(c9999, CT::Add(CT::Scale(fMacroO, eO), CT::Scale(fAvgDiel, 1.0f - eO)));
    ColorT specEI =
        CT::MinVal(c9999, CT::Add(CT::Scale(fMacroI, eI), CT::Scale(fAvgDiel, 1.0f - eI)));
    ColorT kD = CT::MaxVal(
        CT::Zero(),
        CT::Div(CT::Mul(CT::Sub(CT::One(), specEO), CT::Sub(CT::One(), specEI)),
                CT::MaxVal(CT::Splat(1e-4f), CT::Sub(CT::One(), CT::MinVal(c9999, fAvgDiel)))));
    ColorT diff =
        CT::Scale(CT::Mul(EvalEonDiffuseT<ColorT>(alb, roughness, wo, wi), kD), diffScale);
    return CT::Add(diff, spec);
}

template <typename Policy>
PBRT_HD typename Policy::Color EvalGlossyBSDFCore(const GpuMaterial& mat, const Vec3f& wo,
                                                  const Vec3f& wi, const GpuMaterialExt* matExt,
                                                  const float* sheenLtcLut, float diffSplitScale,
                                                  const Policy& policy, float* pdfOut) {
    using ColorT = typename Policy::Color;
    using CT = BsdfColorTraits<ColorT>;
    *pdfOut = 0.0f;
    if (!SameHemisphere(wo, wi) || wo.z <= 0.0f || wi.z <= 0.0f) {
        return CT::Zero();
    }

    auto type = static_cast<MaterialType>(mat.type);
    if (type == MaterialType::kMetal && mat.roughness < 0.005f && mat.roughnessV < 0.005f) {
        return CT::Zero();
    }

    Vec3f wh = wo + wi;
    float whLen2 = LengthSquared(wh);
    if (whLen2 <= 1e-12f) return CT::Zero();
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
    float specGeom = D * G / (4.0f * cosO * cosI);
    float etaI = fmaxf(1e-4f, policy.Eta1());

    if (type == MaterialType::kMetal) {
        return EvalConductorBSDFCore(mat, cosO, cosI, woDotWh, specGeom, specPdf, rMean, etaI,
                                     policy, pdfOut);
    }

    if (type == MaterialType::kPlastic) {
        float Fbase = FresnelDielectric(woDotWh, etaI, mat.eta);
        float f0 = (mat.eta - etaI) / fmaxf(1e-4f, mat.eta + etaI);
        f0 *= f0;
        float fAvg = f0 + (1.0f - f0) * (1.0f / 21.0f);
        ColorT F = CT::Splat(Fbase);
        ColorT fMacroO = CT::Splat(FresnelDielectric(cosO, etaI, mat.eta));
        ColorT fMacroI = CT::Splat(FresnelDielectric(cosI, etaI, mat.eta));
        if (mat.iridescence > 1e-4f) {
            float irid = Clamp(mat.iridescence, 0.0f, 1.0f);
            ColorT fIrid = policy.DielectricThinFilm(woDotWh, etaI);
            F = CT::LerpVal(irid, F, fIrid);
            fMacroO = CT::MaxVal(fMacroO, F);
            fMacroI = CT::MaxVal(fMacroI, F);
        }
        ColorT specCol = policy.Specular();
        float msScalar = EvalKullaContyMultiScatterT<float>(fAvg, cosO, cosI, rMean);
        ColorT kD = ComputeReciprocalDiffAttenT<ColorT>(
            cosO, cosI, rMean, CT::Mul(specCol, fMacroO), CT::Mul(specCol, fMacroI),
            CT::Scale(specCol, fAvg));
        ColorT diff = CT::Mul(EvalEonDiffuseT<ColorT>(policy.Albedo(), mat.roughness, wo, wi), kD);
        ColorT spec = CT::Mul(specCol, CT::Add(CT::Scale(F, specGeom), CT::Splat(msScalar)));
        float specProb = GlossySpecProb(mat);
        *pdfOut = Lerp(specProb, CosineHemispherePdf(cosI), specPdf);
        return policy.Finalize(CT::Add(diff, spec));
    }

    if (type == MaterialType::kSubstrate) {
        ColorT alb = policy.Albedo();
        ColorT specCol = policy.Specular();
        float diffG = (28.0f / (23.0f * kPi)) * (1.0f - SchlickPow5(0.5f * cosI)) *
                      (1.0f - SchlickPow5(0.5f * cosO));
        ColorT oneMinusSpec = CT::Sub(CT::One(), specCol);
        ColorT diff = CT::Scale(CT::Mul(alb, oneMinusSpec), diffG);
        ColorT F = CT::Add(specCol, CT::Scale(oneMinusSpec, SchlickPow5(woDotWh)));
        ColorT fAvgSub = CT::Add(specCol, CT::Scale(oneMinusSpec, 1.0f / 21.0f));
        ColorT spec = CT::Add(CT::Scale(F, specGeom),
                              EvalKullaContyMultiScatterT<ColorT>(fAvgSub, cosO, cosI, rMean));
        float specProb = GlossySpecProb(mat);
        *pdfOut = Lerp(specProb, CosineHemispherePdf(cosI), specPdf);
        return policy.Finalize(CT::Add(diff, spec));
    }

    // kPrincipled: EON diffuse + F82 metallic-roughness + KHR_materials_specular + clearcoat +
    // Zeltner LTC sheen + iridescence
    ColorT alb = policy.Albedo();
    ColorT specCol = policy.Specular();
    float m = Clamp(mat.metallic, 0.0f, 1.0f);
    float f0Base = (mat.eta - etaI) / fmaxf(1e-4f, mat.eta + etaI);
    f0Base *= f0Base;
    float specFac = Clamp(mat.specularFactor, 0.0f, 1.0f);
    float tintFac = (matExt != nullptr) ? Clamp(matExt->specularTintFactor, 0.0f, 1.0f) : 1.0f;
    float schWh = SchlickPow5(woDotWh);
    float schO = SchlickPow5(cosO);
    float schI = SchlickPow5(cosI);
    float eO = LookupGgxE(cosO, rMean);
    float eI = LookupGgxE(cosI, rMean);
    float eAvgMs = 1.0f;
    float msGeom = 0.0f;
    if (rMean > 0.02f) {
        eAvgMs = LookupGgxEAvg(rMean);
        msGeom = (1.0f - eO) * (1.0f - eI) / (kPi * fmaxf(1e-4f, 1.0f - eAvgMs));
    }
    bool hasIrid = (mat.iridescence > 1e-4f);
    float irid = hasIrid ? Clamp(mat.iridescence, 0.0f, 1.0f) : 0.0f;
    ColorT fIrid = hasIrid ? policy.PrincipledThinFilm(woDotWh, etaI, m, alb) : CT::Zero();
    float diffScale = (1.0f - m) * Clamp(diffSplitScale, 0.0f, 1.0f);

    ColorT baseBrdf = CT::Zero();
    if constexpr (std::is_same_v<ColorT, float4>) {
        Vec3f base012 = EvalPrincipledBaseCore<Vec3f>(
            Vec3f(alb.x, alb.y, alb.z), Vec3f(specCol.x, specCol.y, specCol.z),
            Vec3f(fIrid.x, fIrid.y, fIrid.z), hasIrid, irid, m, f0Base, specFac, tintFac, schWh,
            schO, schI, woDotWh, specGeom, eO, eI, eAvgMs, msGeom, rMean, mat.roughness, wo, wi,
            diffScale);
        float base3 = policy.SecondaryTerminated()
                          ? 0.0f
                          : EvalPrincipledBaseCore<float>(
                                alb.w, specCol.w, fIrid.w, hasIrid, irid, m, f0Base, specFac,
                                tintFac, schWh, schO, schI, woDotWh, specGeom, eO, eI, eAvgMs,
                                msGeom, rMean, mat.roughness, wo, wi, diffScale);
        baseBrdf = make_float4(base012.x, base012.y, base012.z, base3);
    } else {
        baseBrdf = EvalPrincipledBaseCore<ColorT>(
            alb, specCol, fIrid, hasIrid, irid, m, f0Base, specFac, tintFac, schWh, schO, schI,
            woDotWh, specGeom, eO, eI, eAvgMs, msGeom, rMean, mat.roughness, wo, wi, diffScale);
    }

    float specProb = GlossySpecProb(mat);
    float basePdf = Lerp(specProb, CosineHemispherePdf(cosI), specPdf);
    if (SheenProb(mat) > 0.0f || ClearcoatProb(mat) > 0.0f || matExt != nullptr) {
        return policy.ApplySheenAndCoat(mat, matExt, sheenLtcLut, baseBrdf, basePdf, wo, wi,
                                        pdfOut);
    }
    *pdfOut = basePdf;
    return policy.Finalize(baseBrdf);
}

struct RgbGlossyPolicy {
    using Color = Vec3f;
    const GpuMaterial& mat;
    float eta1;

    PBRT_HD float Eta1() const { return eta1; }
    PBRT_HD Vec3f Albedo() const { return mat.albedo; }
    PBRT_HD Vec3f Specular() const { return mat.specular; }
    PBRT_HD Vec3f ConductorEta() const { return mat.specular; }
    PBRT_HD Vec3f ConductorK() const { return mat.k; }
    PBRT_HD Vec3f MetalThinFilm(float cosTheta, float etaI, const Vec3f& etaC,
                                const Vec3f& kC) const {
        return EvalThinFilmConductorRGB(cosTheta, etaI, mat.iridescenceIor, etaC, kC,
                                        mat.iridescenceThicknessNm);
    }
    PBRT_HD Vec3f DielectricThinFilm(float cosTheta, float etaI) const {
        return EvalThinFilmDielectricRGB(cosTheta, etaI, mat.iridescenceIor, mat.eta,
                                         mat.iridescenceThicknessNm);
    }
    PBRT_HD Vec3f PrincipledThinFilm(float cosTheta, float etaI, float m, const Vec3f& alb) const {
        return EvalIridescenceFresnel(cosTheta, mat.iridescenceIor, mat.iridescenceThicknessNm, alb,
                                      mat.eta, etaI, m);
    }
    PBRT_HD Vec3f ApplySheenAndCoat(const GpuMaterial& m, const GpuMaterialExt* matExt,
                                    const float* sheenLtcLut, const Vec3f& baseBrdf, float basePdf,
                                    const Vec3f& wo, const Vec3f& wi, float* pdfOut) const {
        float4 r = ApplyPrincipledSheenAndCoat(Luminance(m.albedo), m.sheenColor, m.sheenRoughness,
                                               m.clearcoat, m.clearcoatRoughness, matExt,
                                               sheenLtcLut, baseBrdf, basePdf, wo, wi);
        *pdfOut = r.w;
        return Vec3f(r.x, r.y, r.z);
    }
    PBRT_HD Vec3f Finalize(const Vec3f& c) const { return c; }
    PBRT_HD bool SecondaryTerminated() const { return false; }
};

PBRT_HD_NOINLINE float4 EvalGlossyBSDFImpl(const GpuMaterial& mat, Vec3f wo, Vec3f wi,
                                           const GpuMaterialExt* matExt, const float* sheenLtcLut,
                                           float diffSplitScale, float eta1) {
    RgbGlossyPolicy policy{mat, eta1};
    float pdf = 0.0f;
    Vec3f out = EvalGlossyBSDFCore(mat, wo, wi, matExt, sheenLtcLut, diffSplitScale, policy, &pdf);
    return make_float4(out.x, out.y, out.z, pdf);
}

PBRT_HD Vec3f EvalGlossyBSDF(const GpuMaterial& mat, const Vec3f& wo, const Vec3f& wi,
                             float* pdfOut = nullptr, const GpuMaterialExt* matExt = nullptr,
                             const float* sheenLtcLut = nullptr, float diffSplitScale = 1.0f,
                             float eta1 = 1.0f) {
    float4 r = EvalGlossyBSDFImpl(mat, wo, wi, matExt, sheenLtcLut, diffSplitScale, eta1);
    if (pdfOut != nullptr) *pdfOut = r.w;
    return Vec3f(r.x, r.y, r.z);
}

PBRT_HD_NOINLINE bool IsGlossyNeeDiffuseDominant(const GpuMaterial& mat, Vec3f wo, Vec3f wi) {
    if (!SameHemisphere(wo, wi) || wo.z <= 1e-6f || wi.z <= 1e-6f) return false;
    auto type = static_cast<MaterialType>(mat.type);
    if (type == MaterialType::kMetal) return false;
    float m = (type == MaterialType::kPrincipled) ? Clamp(mat.metallic, 0.0f, 1.0f) : 0.0f;
    if (m >= 0.99f) return false;
    Vec3f wh = wo + wi;
    float whLen2 = LengthSquared(wh);
    if (whLen2 <= 1e-12f) return false;
    wh = wh / sqrtf(whLen2);
    float woDotWh = fmaxf(0.0f, Dot(wo, wh));
    float ax = RoughnessToAlpha(mat.roughness);
    float ay = RoughnessToAlpha(mat.roughnessV);
    float specGeom = GGX_D(wh, ax, ay) * GGX_G(wo, wi, ax, ay) / (4.0f * wo.z * wi.z);

    float diffLum = 0.0f;
    float specLum = 0.0f;
    if (type == MaterialType::kPlastic) {
        float F = FresnelDielectric(woDotWh, 1.0f, mat.eta);
        diffLum = Luminance(mat.albedo) * kInvPi * fmaxf(0.0f, 1.0f - F);
        specLum = Luminance(mat.specular) * F * specGeom;
    } else if (type == MaterialType::kSubstrate) {
        Vec3f oneMinusSpec = Vec3f(1.0f) - mat.specular;
        Vec3f F = mat.specular + oneMinusSpec * SchlickPow5(woDotWh);
        diffLum = Luminance(mat.albedo * oneMinusSpec) * kInvPi;
        specLum = Luminance(F) * specGeom;
    } else {
        float f0Base = (mat.eta - 1.0f) / fmaxf(1e-4f, mat.eta + 1.0f);
        f0Base *= f0Base;
        float f0Diel =
            fminf(1.0f, f0Base * Clamp(mat.specularFactor, 0.0f, 1.0f)) * Luminance(mat.specular);
        float f0 = Lerp(m, f0Diel, Luminance(mat.albedo));
        float F = f0 + (1.0f - f0) * SchlickPow5(woDotWh);
        diffLum = (1.0f - m) * Luminance(mat.albedo) * kInvPi * fmaxf(0.0f, 1.0f - F);
        specLum = F * specGeom;
        if (mat.clearcoat > 1e-4f) {
            float ccA = RoughnessToAlpha(mat.clearcoatRoughness);
            float ccGeom = GGX_D(wh, ccA, ccA) * GGX_G(wo, wi, ccA, ccA) / (4.0f * wo.z * wi.z);
            float ccF = 0.04f + 0.96f * SchlickPow5(woDotWh);
            specLum += mat.clearcoat * ccF * ccGeom;
            diffLum *= fmaxf(0.0f, 1.0f - 0.25f * mat.clearcoat * ccF);
        }
    }
    return (diffLum > 0.0f && diffLum >= specLum);
}

PBRT_HD_NOINLINE Vec3f SamplePrincipledExtendedDir(float ccProb, float ccRough, float shProb,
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

template <typename FresnelT, typename FresnelFn>
PBRT_HD FresnelT EvalGlassMirrorRoughCore(float roughness, float roughnessV, float etaMat,
                                          uint32_t flags, const Vec3f& wo, const Vec3f& wi,
                                          float* pdfOut, float etaIOverride, float etaTOverride,
                                          const float* dielectricELut,
                                          const float* dielectricEAvgLut, FresnelFn&& evalFresnel) {
    using CT = BsdfColorTraits<FresnelT>;
    if (pdfOut != nullptr) *pdfOut = 0.0f;
    if (roughness < 0.005f && roughnessV < 0.005f) {
        return CT::Zero();
    }

    bool thinWalled = (flags & kMatFlagThinWalled) != 0u;
    float rEffU = thinWalled ? ThinDielectricRoughness(roughness, etaMat) : roughness;
    float rEffV = thinWalled ? ThinDielectricRoughness(roughnessV, etaMat) : roughnessV;
    float ax = RoughnessToAlpha(rEffU);
    float ay = RoughnessToAlpha(rEffV);
    float cosO = CosTheta(wo);
    float cosI = CosTheta(wi);
    if (fabsf(cosO) < 1e-6f || fabsf(cosI) < 1e-6f) return CT::Zero();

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
        FresnelT ssTerm = CT::Zero();
        float ssPdf = 0.0f;
        Vec3f whThin = woPos + wiMirroredPos;
        float whThinLen2 = LengthSquared(whThin);
        if (whThinLen2 > 1e-12f) {
            whThin = whThin / sqrtf(whThinLen2);
            if (whThin.z <= 0.0f) whThin = -whThin;
            float woDotWhThin = Dot(woPos, whThin);
            if (woDotWhThin > 1e-6f) {
                float pFthin = 0.0f;
                FresnelT Fthin = evalFresnel(woDotWhThin, etaI, etaT, true, &pFthin);
                float D = GGX_D(whThin, ax, ay);
                float G = GGX_G(woPos, wiMirroredPos, ax, ay);
                float thinPdf = PdfGGXVNDF(woPos, whThin, ax, ay);
                ssTerm = CT::Scale(CT::OneMinus(Fthin), D * G / (4.0f * fabsf(cosO) * fabsf(cosI)));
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
        return CT::Add(ssTerm, CT::Splat(msThin));
    }

    FresnelT ssTerm = CT::Zero();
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
            float pF = 0.0f;
            FresnelT F = evalFresnel(woDotWhVis, etaI, etaT, thinWalled, &pF);
            float vndfPdf = PdfGGXVNDF(woPos, wh, ax, ay);
            if (reflect) {
                if (wiDotWhVis > 1e-6f) {
                    float D = GGX_D(wh, ax, ay);
                    float G = GGX_G(woPos, wiPos, ax, ay);
                    ssTerm = CT::Scale(F, D * G / (4.0f * fabsf(cosO) * fabsf(cosI)));
                    ssPdf = pF * vndfPdf / fmaxf(1e-6f, 4.0f * woDotWhVis);
                }
            } else if (wiDotWhVis < -1e-6f) {
                float denom = woDotWhVis * etaI + wiDotWhVis * etaT;
                if (fabsf(denom) >= 1e-6f) {
                    float D = GGX_D(wh, ax, ay);
                    float G = GGX_G(woPos, wiPos, ax, ay);
                    float dwhDwi = (etaT * etaT * fabsf(wiDotWhVis)) / (denom * denom);
                    ssTerm =
                        CT::Scale(CT::OneMinus(F), D * G * fabsf(woDotWhVis) * fabsf(wiDotWhVis) *
                                                       (etaI * etaI) /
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
    if (pdfOut != nullptr) {
        *pdfOut = Lerp(msProb, ssPdf, msBranchProb * CosineHemispherePdf(fabsf(cosI)));
    }
    return CT::Add(ssTerm, CT::Splat(msTerm));
}

PBRT_HD float EvalGlassMirrorGeom(float roughness, float roughnessV, float etaMat, uint32_t flags,
                                  const Vec3f& wo, const Vec3f& wi, float* pdfOut = nullptr,
                                  float etaIOverride = -1.0f, float etaTOverride = -1.0f,
                                  const float* dielectricELut = nullptr,
                                  const float* dielectricEAvgLut = nullptr, float fOverride = -1.0f,
                                  float pFOverride = -1.0f) {
    return EvalGlassMirrorRoughCore<float>(
        roughness, roughnessV, etaMat, flags, wo, wi, pdfOut, etaIOverride, etaTOverride,
        dielectricELut, dielectricEAvgLut,
        [&](float cosH, float etaI, float etaT, bool thinWalled, float* pFOut) -> float {
            float F = (fOverride >= 0.0f) ? fOverride : FresnelDielectric(cosH, etaI, etaT);
            if (fOverride < 0.0f && thinWalled && F < 1.0f) F = (2.0f * F) / (1.0f + F);
            *pFOut = (pFOverride >= 0.0f) ? pFOverride : F;
            return F;
        });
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

PBRT_HD_NOINLINE float4 EvalGlassMirrorThinFilmBSDF(const GpuMaterial& mat, Vec3f wo, Vec3f wi,
                                                    float etaIOverride, float etaTOverride,
                                                    const float* dielectricELut,
                                                    const float* dielectricEAvgLut) {
    float pdf = 0.0f;
    Vec3f g = EvalGlassMirrorRoughCore<Vec3f>(
        mat.roughness, mat.roughnessV, mat.eta, mat.flags, wo, wi, &pdf, etaIOverride, etaTOverride,
        dielectricELut, dielectricEAvgLut,
        [&](float cosH, float etaI, float etaT, bool thinWalled, float* pFOut) -> Vec3f {
            Vec3f Fv = EvalGlassThinFilmFresnel(cosH, etaI, etaT, thinWalled, mat.iridescence,
                                                mat.iridescenceIor, mat.iridescenceThicknessNm);
            *pFOut = GlassThinFilmSampleProb(Fv);
            return Fv;
        });
    Vec3f out = (SameHemisphere(wo, wi) ? mat.specular : mat.albedo) * g;
    return make_float4(out.x, out.y, out.z, pdf);
}

PBRT_HD_NOINLINE float4 EvalRoughMirrorBSDFImpl(const GpuMaterial& mat, Vec3f wo, Vec3f wi) {
    if (!SameHemisphere(wo, wi) || wo.z <= 1e-6f || wi.z <= 1e-6f) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    Vec3f wh = wo + wi;
    float len2 = LengthSquared(wh);
    if (len2 < 1e-12f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    wh = wh * (1.0f / sqrtf(len2));
    float ax = RoughnessToAlpha(mat.roughness);
    float ay = RoughnessToAlpha(mat.roughnessV);
    float D = GGX_D(wh, ax, ay);
    float G = GGX_G(wo, wi, ax, ay);
    float specScalar = (D * G) / fmaxf(1e-7f, 4.0f * wo.z * wi.z);
    float woDotWh = Dot(wo, wh);
    float pdf = (woDotWh > 1e-6f) ? (PdfGGXVNDF(wo, wh, ax, ay) / (4.0f * woDotWh)) : 0.0f;
    Vec3f out = mat.specular * specScalar;
    return make_float4(out.x, out.y, out.z, pdf);
}

PBRT_HD_NOINLINE BSDFSample SampleRoughMirrorBSDFImpl(const GpuMaterial& mat, Vec3f wo, Vec2f u) {
    BSDFSample s;
    float ax = RoughnessToAlpha(mat.roughness);
    float ay = RoughnessToAlpha(mat.roughnessV);
    Vec3f wh = SampleGGXVNDF(wo, ax, ay, u);
    s.wiLocal = Reflect(wo, wh);
    if (!SameHemisphere(wo, s.wiLocal) || s.wiLocal.z <= 1e-6f) return s;
    float4 r = EvalRoughMirrorBSDFImpl(mat, wo, s.wiLocal);
    s.f = Vec3f(r.x, r.y, r.z);
    s.pdf = r.w;
    s.isDelta = false;
    s.valid = (s.pdf > 1e-6f);
    return s;
}

PBRT_HD_NOINLINE float4 EvalGlassMirrorBSDFImpl(const GpuMaterial& mat, Vec3f wo, Vec3f wi,
                                                float etaIOverride, float etaTOverride,
                                                const float* dielectricELut,
                                                const float* dielectricEAvgLut) {
    auto type = static_cast<MaterialType>(mat.type);
    if (type == MaterialType::kMirror) {
        if (mat.roughness < 0.005f && mat.roughnessV < 0.005f) {
            return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return EvalRoughMirrorBSDFImpl(mat, wo, wi);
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
        if (mat.roughness < 0.005f && mat.roughnessV < 0.005f) {
            s.wiLocal = Vec3f(-wo.x, -wo.y, wo.z);
            s.f = mat.specular / AbsCosTheta(s.wiLocal);
            s.pdf = 1.0f;
            s.isDelta = true;
            s.valid = true;
            return s;
        }
        return SampleRoughMirrorBSDFImpl(mat, wo, u);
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

template <typename Policy>
PBRT_HD typename Policy::Color
EvalPrincipledUberCore(const GpuMaterial& mat, const GpuMaterialExt& ext, const Vec3f& wo,
                       const Vec3f& wi, const Policy& policy, float* pdfOut) {
    using ColorT = typename Policy::Color;
    using CT = BsdfColorTraits<ColorT>;
    if (pdfOut != nullptr) *pdfOut = 0.0f;
    if (fabsf(wo.z) < 1e-6f || fabsf(wi.z) < 1e-6f) return CT::Zero();

    float transW = Clamp(ext.transmissionWeight, 0.0f, 1.0f);
    float sssW = Clamp(ext.subsurfaceWeight, 0.0f, 1.0f);
    float dtW = Clamp(ext.diffuseTransmissionWeight, 0.0f, 1.0f);
    float m = Clamp(mat.metallic, 0.0f, 1.0f);
    float glassWeight = (1.0f - m) * transW;
    float remWeight = 1.0f - glassWeight;
    float nonGlassDiel = (1.0f - m) * (1.0f - transW);
    float sssTransProb = nonGlassDiel * sssW * 0.5f;
    float dtTransWeight = nonGlassDiel * dtW * (1.0f - 0.5f * sssW);
    float diffTransProb = fminf(sssTransProb + dtTransWeight, 0.8f * remWeight);
    float opaqueProb = fmaxf(0.0f, remWeight - diffTransProb);
    float mEff = (remWeight > 1e-6f) ? Clamp(m / remWeight, 0.0f, 1.0f) : 1.0f;

    if (wo.z <= 0.0f) {
        // Exiting dielectric back-face only uses the transmissive dielectric portion
        if (glassWeight <= 1e-5f) return CT::Zero();
        float gPdf = 0.0f;
        ColorT fg = policy.EvalGlass(mat, wo, wi, &gPdf);
        if (pdfOut != nullptr) *pdfOut = gPdf;
        return policy.Finalize(CT::Scale(fg, glassWeight));
    }

    // Entering front-face
    if (wi.z > 0.0f) {
        ColorT fOpaque = CT::Zero();
        float opPdf = 0.0f;
        if (remWeight > 1e-5f) {
            GpuMaterial opMat = mat;
            opMat.metallic = mEff;
            float diffSplitScale = (1.0f - dtW) * (1.0f - 0.5f * sssW);
            fOpaque = policy.EvalOpaque(opMat, ext, wo, wi, diffSplitScale, &opPdf);
        }
        ColorT fGlassRefl = CT::Zero();
        float gPdf = 0.0f;
        if (glassWeight > 1e-5f) {
            fGlassRefl = policy.EvalGlass(mat, wo, wi, &gPdf);
        }
        if (pdfOut != nullptr) {
            *pdfOut = glassWeight * gPdf + opaqueProb * opPdf;
        }
        return policy.Finalize(
            CT::Add(CT::Scale(fOpaque, remWeight), CT::Scale(fGlassRefl, glassWeight)));
    }

    // Transmission (wi.z < 0)
    ColorT fTotal = CT::Zero();
    float pdfTotal = 0.0f;
    if (glassWeight > 1e-5f) {
        float gPdf = 0.0f;
        ColorT fGlassT = policy.EvalGlass(mat, wo, wi, &gPdf);
        fTotal = CT::Add(fTotal, CT::Scale(fGlassT, glassWeight));
        pdfTotal += glassWeight * gPdf;
    }
    if (sssTransProb > 1e-5f) {
        ColorT fDiffT = policy.EvalSssTrans(mat, wo, wi);
        fTotal = CT::Add(fTotal, CT::Scale(fDiffT, sssTransProb));
    }
    if (dtTransWeight > 1e-5f) {
        ColorT fDt = policy.EvalDiffuseTrans(mat, ext, wo, wi);
        fTotal = CT::Add(fTotal, CT::Scale(fDt, dtTransWeight));
    }
    if (diffTransProb > 1e-5f) {
        pdfTotal += diffTransProb * CosineHemispherePdf(-wi.z);
    }
    if (pdfOut != nullptr) *pdfOut = pdfTotal;
    return policy.Finalize(fTotal);
}

struct RgbPrincipledUberPolicy {
    using Color = Vec3f;
    float etaIOverride;
    float etaTOverride;
    const float* dielectricELut;
    const float* dielectricEAvgLut;
    const float* sheenLtcLut;
    float eta1Eff;

    PBRT_HD Vec3f EvalGlass(const GpuMaterial& mat, const Vec3f& wo, const Vec3f& wi,
                            float* pdfOut) const {
        return EvalGlassMirrorBSDF(mat, wo, wi, pdfOut, etaIOverride, etaTOverride, dielectricELut,
                                   dielectricEAvgLut);
    }
    PBRT_HD Vec3f EvalOpaque(const GpuMaterial& opMat, const GpuMaterialExt& ext, const Vec3f& wo,
                             const Vec3f& wi, float diffSplitScale, float* pdfOut) const {
        return EvalGlossyBSDF(opMat, wo, wi, pdfOut, &ext, sheenLtcLut, diffSplitScale, eta1Eff);
    }
    PBRT_HD Vec3f EvalSssTrans(const GpuMaterial& mat, const Vec3f& wo, const Vec3f& wi) const {
        return EvalPrincipledSssTransCore<Vec3f>(mat, wo, wi, mat.albedo, mat.specular, eta1Eff);
    }
    PBRT_HD Vec3f EvalDiffuseTrans(const GpuMaterial& mat, const GpuMaterialExt& ext,
                                   const Vec3f& wo, const Vec3f& wi) const {
        return EvalPrincipledSssTransCore<Vec3f>(mat, wo, wi, ext.diffuseTransmissionColor,
                                                 mat.specular, eta1Eff);
    }
    PBRT_HD Vec3f Finalize(const Vec3f& c) const { return c; }
    PBRT_HD bool SecondaryTerminated() const { return false; }
};

PBRT_HD_NOINLINE Vec3f EvalPrincipledUberBSDF(
    const GpuMaterial& mat, const GpuMaterialExt& ext, const Vec3f& wo, const Vec3f& wi,
    float* pdfOut = nullptr, float etaIOverride = -1.0f, float etaTOverride = -1.0f,
    const float* dielectricELut = nullptr, const float* dielectricEAvgLut = nullptr,
    const float* sheenLtcLut = nullptr, float eta1 = 1.0f) {
    float eta1Eff = (etaIOverride > 0.0f) ? etaIOverride : eta1;
    RgbPrincipledUberPolicy policy{etaIOverride,      etaTOverride, dielectricELut,
                                   dielectricEAvgLut, sheenLtcLut,  eta1Eff};
    return EvalPrincipledUberCore(mat, ext, wo, wi, policy, pdfOut);
}

PBRT_HD_NOINLINE BSDFSample SamplePrincipledUberBSDF(
    const GpuMaterial& mat, const GpuMaterialExt& ext, const Vec3f& wo, const Vec2f& u,
    float uChoice, float etaIOverride = -1.0f, float etaTOverride = -1.0f,
    const float* dielectricELut = nullptr, const float* dielectricEAvgLut = nullptr,
    const float* sheenLtcLut = nullptr, float eta1 = 1.0f) {
    BSDFSample s;
    if (fabsf(wo.z) < 1e-6f) return s;

    float transW = Clamp(ext.transmissionWeight, 0.0f, 1.0f);
    float sssW = Clamp(ext.subsurfaceWeight, 0.0f, 1.0f);
    float dtW = Clamp(ext.diffuseTransmissionWeight, 0.0f, 1.0f);
    float m = Clamp(mat.metallic, 0.0f, 1.0f);
    float glassWeight = (1.0f - m) * transW;
    float remWeight = 1.0f - glassWeight;
    float nonGlassDiel = (1.0f - m) * (1.0f - transW);
    float sssTransProb = nonGlassDiel * sssW * 0.5f;
    float dtTransWeight = nonGlassDiel * dtW * (1.0f - 0.5f * sssW);
    float diffTransProb = fminf(sssTransProb + dtTransWeight, 0.8f * remWeight);
    float opaqueProb = fmaxf(0.0f, remWeight - diffTransProb);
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

    if (uChoice < glassWeight + diffTransProb) {
        Vec3f wiCos = SampleCosineHemisphere(u);
        s.wiLocal = Vec3f(wiCos.x, wiCos.y, -wiCos.z);
        s.isTransmission = true;
    } else if (opaqueProb > 1e-6f) {
        float uG = (uChoice - glassWeight - diffTransProb) / opaqueProb;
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

} // namespace pbrt
