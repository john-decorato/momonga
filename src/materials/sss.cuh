#pragma once

#include "core/math.cuh"
#include "materials/material.cuh"
#include "materials/microfacet.cuh"
#include "sampling/distributions.cuh"

namespace pbrt {

inline constexpr uint32_t kSssModeRandomWalkDwivedi = 0u;
inline constexpr uint32_t kSssModeRandomWalkStandard = 1u;
inline constexpr uint32_t kSssModeBurleyDiffusion = 2u;

// ---------------------------------------------------------------------------
// Henyey-Greenstein phase function (PBRT v3 convention: wo = -ray.d, cosTheta = Dot(wo, wi))
// Forward scattering (wi = -wo) corresponds to cosTheta = -1.
// ---------------------------------------------------------------------------
PBRT_HD Vec3f SampleHenyeyGreenstein(const Vec3f& wo, float g, const Vec2f& u, float* pdfOut) {
    float cosTheta = 0.0f;
    float gClamped = Clamp(g, -0.99f, 0.99f);
    if (fabsf(gClamped) < 1e-3f) {
        cosTheta = 1.0f - 2.0f * u.x;
    } else {
        float sqrTerm = (1.0f - gClamped * gClamped) / (1.0f + gClamped - 2.0f * gClamped * u.x);
        cosTheta = -(1.0f + gClamped * gClamped - sqrTerm * sqrTerm) / (2.0f * gClamped);
    }
    cosTheta = Clamp(cosTheta, -1.0f, 1.0f);
    float sinTheta = sqrtf(fmaxf(0.0f, 1.0f - cosTheta * cosTheta));
    float phi = 2.0f * kPi * u.y;
    Frame f = Frame::FromZ(wo);
    Vec3f wi = Normalize(f.ToWorld(Vec3f(sinTheta * cosf(phi), sinTheta * sinf(phi), cosTheta)));
    if (pdfOut != nullptr) {
        float denom = 1.0f + gClamped * gClamped + 2.0f * gClamped * cosTheta;
        *pdfOut = (1.0f - gClamped * gClamped) / (4.0f * kPi * denom * sqrtf(fmaxf(1e-6f, denom)));
    }
    return wi;
}

PBRT_HD float EvalHenyeyGreenstein(float cosTheta, float g) {
    float gClamped = Clamp(g, -0.99f, 0.99f);
    float denom = 1.0f + gClamped * gClamped + 2.0f * gClamped * cosTheta;
    return (1.0f - gClamped * gClamped) / (4.0f * kPi * denom * sqrtf(fmaxf(1e-6f, denom)));
}

// ---------------------------------------------------------------------------
// Chiang et al. (2016) multi-scatter surface albedo -> single-scatter albedo inversion
// Normalized so A = 1.0 maps cleanly to alpha = 1.0 for lossless white-furnace transport.
// ---------------------------------------------------------------------------
PBRT_HD float InvertSssAlbedoChiang(float a) {
    float c = Clamp(a, 0.0f, 1.0f);
    if (c <= 0.0f) return 0.0f;
    if (c >= 0.9999f) return 1.0f;
    constexpr float kNorm = 1.0011148f; // 1 / (1 - exp(-5.09406 + 2.61188 - 4.31805))
    float raw = 1.0f - expf(-5.09406f * c + 2.61188f * c * c - 4.31805f * c * c * c);
    return Clamp(raw * kNorm, 0.0f, 1.0f);
}

PBRT_HD float4 InvertSssAlbedoChiang4(float4 a4, bool heroOnly) {
    return make_float4(InvertSssAlbedoChiang(a4.x), heroOnly ? 0.0f : InvertSssAlbedoChiang(a4.y),
                       heroOnly ? 0.0f : InvertSssAlbedoChiang(a4.z),
                       heroOnly ? 0.0f : InvertSssAlbedoChiang(a4.w));
}

// ---------------------------------------------------------------------------
// Dwivedi Guiding (Meng et al. 2016 / Krivanek & d'Eon 2014)
// Asymptotic diffusion eigenvalue nu0 > 1 solving 0.5 * alpha * nu0 * ln((nu0+1)/(nu0-1)) = 1
// ---------------------------------------------------------------------------
PBRT_HD float ComputeDwivediNu0(float alpha) {
    float a = Clamp(alpha, 0.15f, 0.9995f);
    float nu = 0.0f;
    if (a > 0.55f) {
        float oneMinusA = 1.0f - a;
        float kappa = sqrtf(fmaxf(1e-8f, 3.0f * oneMinusA * (1.0f - 0.8f * oneMinusA)));
        nu = 1.0f / fmaxf(1e-4f, kappa);
    } else {
        float e = expf(-2.0f / a);
        nu = 1.0f + 2.0f * e / fmaxf(1e-6f, 1.0f - e);
    }
    nu = Clamp(nu, 1.0005f, 100.0f);

    for (int iter = 0; iter < 4; ++iter) {
        float lnTerm = logf((nu + 1.0f) / (nu - 1.0f));
        float f = 0.5f * a * nu * lnTerm - 1.0f;
        float df = 0.5f * a * (lnTerm - (2.0f * nu) / (nu * nu - 1.0f));
        if (fabsf(df) < 1e-8f) break;
        nu = Clamp(nu - f / df, 1.0005f, 100.0f);
    }
    return nu;
}

PBRT_HD float EvalDwivediPhasePdf(float cosTheta, float nu0) {
    float nu = fmaxf(1.0005f, nu0);
    float mu = Clamp(cosTheta, -1.0f, 1.0f);
    float lnTerm = logf((nu + 1.0f) / (nu - 1.0f));
    return 1.0f / (2.0f * kPi * fmaxf(1e-6f, lnTerm) * fmaxf(1e-5f, nu - mu));
}

PBRT_HD Vec3f SampleDwivediDirection(const Vec3f& guideAxis, float nu0, const Vec2f& u,
                                     float* pdfOut) {
    float nu = fmaxf(1.0005f, nu0);
    float ratio = (nu - 1.0f) / (nu + 1.0f);
    float cosTheta = Clamp(nu - (nu + 1.0f) * powf(ratio, Clamp(u.x, 0.0f, 1.0f)), -1.0f, 1.0f);
    float sinTheta = sqrtf(fmaxf(0.0f, 1.0f - cosTheta * cosTheta));
    float phi = 2.0f * kPi * u.y;
    Frame f = Frame::FromZ(guideAxis);
    Vec3f wi = Normalize(f.ToWorld(Vec3f(sinTheta * cosf(phi), sinTheta * sinf(phi), cosTheta)));
    if (pdfOut != nullptr) {
        *pdfOut = EvalDwivediPhasePdf(cosTheta, nu);
    }
    return wi;
}

PBRT_HD float EvalDwivediGuidedSigma(float sigmaT, float cosToEntry, float nu0) {
    float nu = fmaxf(1.02f, nu0);
    float mu = Clamp(cosToEntry, -1.0f, 1.0f);
    float factor = Clamp(1.0f - mu / nu, 0.05f, 1.95f);
    return fmaxf(1e-5f, sigmaT * factor);
}

// One-sample unbiased MIS between Dwivedi-guided exponential and classical exponential
// across K active channels (K=3 for RGB, K=4 for HWSS, K=1 for hero-only).
struct SssDistanceSample {
    float t = 0.0f;
    bool scattered = false;
    Vec4f weight4{0.0f, 0.0f, 0.0f, 0.0f};
    PBRT_HD float4 Weight4() const {
        return make_float4(weight4.x, weight4.y, weight4.z, weight4.w);
    }
};

PBRT_HD SssDistanceSample SampleSssDistanceMIS(const float4& sigmaT4, const float4& sigmaS4,
                                               const float4& chProb4, float hitT, float cosToEntry,
                                               float nu0, float dwivediWeight, int activeChannels,
                                               float uStrat, float uChan, float uDist) {
    SssDistanceSample out{};
    float wD = Clamp(dwivediWeight, 0.0f, 1.0f);
    if (nu0 <= 1.2f) wD = 0.0f;

    float p0 = fmaxf(0.0f, chProb4.x);
    float p1 = (activeChannels > 1) ? fmaxf(0.0f, chProb4.y) : 0.0f;
    float p2 = (activeChannels > 2) ? fmaxf(0.0f, chProb4.z) : 0.0f;
    float p3 = (activeChannels > 3) ? fmaxf(0.0f, chProb4.w) : 0.0f;
    float pSum = p0 + p1 + p2 + p3;
    if (pSum > 1e-12f) {
        float invSum = 1.0f / pSum;
        p0 *= invSum;
        p1 *= invSum;
        p2 *= invSum;
        p3 *= invSum;
    } else {
        float invK = 1.0f / static_cast<float>(activeChannels);
        p0 = invK;
        p1 = (activeChannels > 1) ? invK : 0.0f;
        p2 = (activeChannels > 2) ? invK : 0.0f;
        p3 = (activeChannels > 3) ? invK : 0.0f;
    }

    float4 sigG4 = make_float4(
        EvalDwivediGuidedSigma(sigmaT4.x, cosToEntry, nu0),
        (activeChannels > 1) ? EvalDwivediGuidedSigma(sigmaT4.y, cosToEntry, nu0) : 0.0f,
        (activeChannels > 2) ? EvalDwivediGuidedSigma(sigmaT4.z, cosToEntry, nu0) : 0.0f,
        (activeChannels > 3) ? EvalDwivediGuidedSigma(sigmaT4.w, cosToEntry, nu0) : 0.0f);

    bool useGuided = (wD > 0.0f && uStrat < wD);
    int ch = 0;
    if (activeChannels > 1) {
        if (uChan < p0) {
            ch = 0;
        } else if (activeChannels == 2 || uChan < p0 + p1) {
            ch = 1;
        } else if (activeChannels == 3 || uChan < p0 + p1 + p2) {
            ch = 2;
        } else {
            ch = 3;
        }
    }

    auto pickComp = [](const float4& v, int c) -> float {
        return (c == 0) ? v.x : ((c == 1) ? v.y : ((c == 2) ? v.z : v.w));
    };

    float sigSamp = useGuided ? pickComp(sigG4, ch) : pickComp(sigmaT4, ch);
    float ts = -logf(fmaxf(1e-7f, 1.0f - Clamp(uDist, 0.0f, 0.999999f))) / fmaxf(1e-5f, sigSamp);

    if (ts < hitT) {
        out.t = ts;
        out.scattered = true;

        float tr0 = expf(-sigmaT4.x * ts);
        float tr1 = (activeChannels > 1) ? expf(-sigmaT4.y * ts) : 0.0f;
        float tr2 = (activeChannels > 2) ? expf(-sigmaT4.z * ts) : 0.0f;
        float tr3 = (activeChannels > 3) ? expf(-sigmaT4.w * ts) : 0.0f;

        float pStd = p0 * sigmaT4.x * tr0 + p1 * sigmaT4.y * tr1 + p2 * sigmaT4.z * tr2 +
                     p3 * sigmaT4.w * tr3;

        float pMix = pStd;
        if (wD > 0.0f) {
            float g0 = expf(-sigG4.x * ts);
            float g1 = (activeChannels > 1) ? expf(-sigG4.y * ts) : 0.0f;
            float g2 = (activeChannels > 2) ? expf(-sigG4.z * ts) : 0.0f;
            float g3 = (activeChannels > 3) ? expf(-sigG4.w * ts) : 0.0f;
            float pDw =
                p0 * sigG4.x * g0 + p1 * sigG4.y * g1 + p2 * sigG4.z * g2 + p3 * sigG4.w * g3;
            pMix = wD * pDw + (1.0f - wD) * pStd;
        }
        float invPdf = (pMix > 1e-18f) ? (1.0f / pMix) : 0.0f;
        out.weight4 = Vec4f(sigmaS4.x * tr0 * invPdf,
                            (activeChannels > 1) ? (sigmaS4.y * tr1 * invPdf) : 0.0f,
                            (activeChannels > 2) ? (sigmaS4.z * tr2 * invPdf) : 0.0f,
                            (activeChannels > 3) ? (sigmaS4.w * tr3 * invPdf) : 0.0f);
    } else {
        out.t = hitT;
        out.scattered = false;

        float tr0 = expf(-sigmaT4.x * hitT);
        float tr1 = (activeChannels > 1) ? expf(-sigmaT4.y * hitT) : 0.0f;
        float tr2 = (activeChannels > 2) ? expf(-sigmaT4.z * hitT) : 0.0f;
        float tr3 = (activeChannels > 3) ? expf(-sigmaT4.w * hitT) : 0.0f;

        float sStd = p0 * tr0 + p1 * tr1 + p2 * tr2 + p3 * tr3;
        float sMix = sStd;
        if (wD > 0.0f) {
            float g0 = expf(-sigG4.x * hitT);
            float g1 = (activeChannels > 1) ? expf(-sigG4.y * hitT) : 0.0f;
            float g2 = (activeChannels > 2) ? expf(-sigG4.z * hitT) : 0.0f;
            float g3 = (activeChannels > 3) ? expf(-sigG4.w * hitT) : 0.0f;
            float sDw = p0 * g0 + p1 * g1 + p2 * g2 + p3 * g3;
            sMix = wD * sDw + (1.0f - wD) * sStd;
        }
        float invSurv = (sMix > 1e-18f) ? (1.0f / sMix) : 0.0f;
        out.weight4 = Vec4f(tr0 * invSurv, (activeChannels > 1) ? (tr1 * invSurv) : 0.0f,
                            (activeChannels > 2) ? (tr2 * invSurv) : 0.0f,
                            (activeChannels > 3) ? (tr3 * invSurv) : 0.0f);
    }
    return out;
}

// One-sample unbiased MIS between Dwivedi phase direction (along guideAxis) and HG phase
PBRT_HD Vec3f SampleSssDirectionMIS(const Vec3f& wo, float g, const Vec3f& guideAxis, float nu0,
                                    float dwivediWeight, float uStrat, const Vec2f& uDir,
                                    float* weightOut) {
    float wD = Clamp(dwivediWeight, 0.0f, 1.0f);
    if (nu0 <= 1.0005f || LengthSquared(guideAxis) < 1e-6f) wD = 0.0f;

    if (wD <= 0.0f) {
        if (weightOut != nullptr) *weightOut = 1.0f;
        return SampleHenyeyGreenstein(wo, g, uDir, nullptr);
    }

    Vec3f wi;
    float pHg = 0.0f;
    float pDw = 0.0f;
    if (uStrat < wD) {
        wi = SampleDwivediDirection(guideAxis, nu0, uDir, &pDw);
        pHg = EvalHenyeyGreenstein(Dot(wo, wi), g);
    } else {
        wi = SampleHenyeyGreenstein(wo, g, uDir, &pHg);
        pDw = EvalDwivediPhasePdf(Dot(wi, guideAxis), nu0);
    }
    float pMix = wD * pDw + (1.0f - wD) * pHg;
    if (weightOut != nullptr) {
        *weightOut = (pMix > 1e-8f) ? (pHg / pMix) : 0.0f;
    }
    return wi;
}

// ---------------------------------------------------------------------------
// Burley Normalized Diffusion (Christensen & Burley 2015)
// ---------------------------------------------------------------------------
PBRT_HD float BurleyScalingFactor(float a) {
    float c = Clamp(a, 0.0f, 1.0f);
    float d = c - 0.8f;
    return 1.9f - c + 3.5f * d * d;
}

PBRT_HD float EvalBurleyDiffusionProfile(float r, float d) {
    float dSafe = fmaxf(1e-5f, d);
    float rSafe = fmaxf(1e-6f * dSafe, r);
    float invD = 1.0f / dSafe;
    return (expf(-rSafe * invD) + expf(-rSafe * (invD * (1.0f / 3.0f)))) /
           (8.0f * kPi * dSafe * rSafe);
}

// Exact inverse CDF for 1 - 0.25*exp(-x) - 0.75*exp(-x/3) = u via Halley iterations
PBRT_HD float SampleBurleyDiffusionRadius(float d, float u) {
    float dSafe = fmaxf(1e-5f, d);
    float uc = Clamp(u, 1e-7f, 0.999999f);
    float x = (uc < 0.25f) ? (2.0f * uc)
                           : fmaxf(0.45f, -3.0f * logf(fmaxf(1e-7f, (1.0f - uc) * (4.0f / 3.0f))));
    for (int iter = 0; iter < 4; ++iter) {
        float e1 = expf(-x);
        float e3 = expf(-x * (1.0f / 3.0f));
        float g = 1.0f - 0.25f * e1 - 0.75f * e3 - uc;
        float gp = 0.25f * (e1 + e3);
        float gpp = -0.25f * e1 - (1.0f / 12.0f) * e3;
        float denom = gp * gp - 0.5f * g * gpp;
        if (fabsf(denom) < 1e-12f) break;
        x = fmaxf(0.0f, x - (g * gp) / denom);
    }
    return x * dSafe;
}

// Exact PBRT v3 / Donner & Jensen first Fresnel moment Fbar_1(eta) = int_0^1 Fr(mu, eta, 1) mu dmu
// For external air->medium IOR eta > 1, diffuse transmission norm is c = 1 - 2 *
// BurleyFresnelMoment1(1/eta).
PBRT_HD float BurleyFresnelMoment1(float eta) {
    if (fabsf(eta - 1.0f) < 1e-5f) return 0.0f;
    float eta2 = eta * eta;
    float eta3 = eta2 * eta;
    float eta4 = eta3 * eta;
    float eta5 = eta4 * eta;
    if (eta < 1.0f) {
        return Clamp(0.45966f - 1.73965f * eta + 3.37668f * eta2 - 3.904945f * eta3 +
                         2.49277f * eta4 - 0.68441f * eta5,
                     0.0f, 0.5f);
    }
    return Clamp(-4.61686f + 11.1136f * eta - 10.4646f * eta2 + 5.11455f * eta3 - 1.27198f * eta4 +
                     0.12746f * eta5,
                 0.0f, 0.5f);
}

// Fresnel-coupled single-scatter albedo inversion so Random Walk with internal Fresnel
// trapping at IOR eta > 1 matches target diffuse reflectance A (and Burley diffusion).
PBRT_HD float InvertSssAlbedoChiangEta(float a, float eta) {
    float c = Clamp(a, 0.0f, 1.0f);
    if (eta > 1.001f && c > 0.0f && c < 0.9999f) {
        float fInternal = Clamp(2.0f * BurleyFresnelMoment1(eta), 0.0f, 0.95f);
        c = Clamp(c / fmaxf(1e-4f, 1.0f - fInternal * (1.0f - c)), 0.0f, 1.0f);
    }
    return InvertSssAlbedoChiang(c);
}

PBRT_HD float4 InvertSssAlbedoChiangEta4(float4 a4, float eta, bool heroOnly) {
    return make_float4(InvertSssAlbedoChiangEta(a4.x, eta),
                       heroOnly ? 0.0f : InvertSssAlbedoChiangEta(a4.y, eta),
                       heroOnly ? 0.0f : InvertSssAlbedoChiangEta(a4.z, eta),
                       heroOnly ? 0.0f : InvertSssAlbedoChiangEta(a4.w, eta));
}

// ---------------------------------------------------------------------------
// Rough & Smooth Dielectric SSS Boundary with exact (etaI / etaT)^2 radiance scaling
// Local frame has +z pointing into the incident hemisphere (woLocal.z > 0).
// ---------------------------------------------------------------------------
struct SssBoundarySample {
    Vec3f wiLocal{0.0f, 0.0f, 1.0f};
    float weight =
        0.0f; // Throughput multiplier = f * |cosI| / pdf (includes (etaI/etaT)^2 on refr)
    float pdf = 0.0f;
    bool isTransmission = false;
    bool isDelta = false;
    bool valid = false;
};

PBRT_HD SssBoundarySample SampleSssBoundary(const Vec3f& woLocal, float roughU, float roughV,
                                            float etaI, float etaT, const Vec2f& uMicro,
                                            float uChoice) {
    SssBoundarySample s{};
    if (woLocal.z <= 1e-6f) return s;

    bool isSmooth = (roughU < 0.005f && roughV < 0.005f);
    if (isSmooth) {
        float F = FresnelDielectric(woLocal.z, etaI, etaT);
        if (uChoice < F) {
            s.wiLocal = Vec3f(-woLocal.x, -woLocal.y, woLocal.z);
            s.weight = 1.0f;
            s.pdf = 1.0f;
            s.isTransmission = false;
            s.isDelta = true;
            s.valid = true;
            return s;
        }
        Vec3f wt;
        if (!Refract(woLocal, Normal3f(0.0f, 0.0f, 1.0f), etaI / etaT, &wt)) {
            s.wiLocal = Vec3f(-woLocal.x, -woLocal.y, woLocal.z);
            s.weight = 1.0f;
            s.pdf = 1.0f;
            s.isTransmission = false;
            s.isDelta = true;
            s.valid = true;
            return s;
        }
        s.wiLocal = Normalize(wt);
        s.weight = (etaI * etaI) / fmaxf(1e-6f, etaT * etaT);
        s.pdf = 1.0f;
        s.isTransmission = true;
        s.isDelta = true;
        s.valid = true;
        return s;
    }

    float ax = RoughnessToAlpha(roughU);
    float ay = RoughnessToAlpha(roughV);
    Vec3f wh = SampleGGXVNDF(woLocal, ax, ay, uMicro);
    float woDotWh = Dot(woLocal, wh);
    if (woDotWh <= 1e-6f) return s;

    float F = FresnelDielectric(woDotWh, etaI, etaT);
    float vndfPdf = PdfGGXVNDF(woLocal, wh, ax, ay);
    float invG1O = 1.0f / fmaxf(1e-6f, GGX_G1(woLocal, ax, ay));

    if (uChoice < F) {
        Vec3f wi = Normalize(Reflect(woLocal, wh));
        if (wi.z <= 1e-6f) return s;
        s.wiLocal = wi;
        s.weight = GGX_G(woLocal, wi, ax, ay) * invG1O;
        s.pdf = F * vndfPdf / fmaxf(1e-6f, 4.0f * woDotWh);
        s.isTransmission = false;
        s.isDelta = false;
        s.valid = (s.pdf > 1e-8f);
        return s;
    }

    Vec3f wt;
    if (!Refract(woLocal, wh, etaI / etaT, &wt)) return s;
    wt = Normalize(wt);
    if (wt.z >= -1e-6f) return s;
    float wiDotWh = Dot(wt, wh);
    if (wiDotWh >= -1e-6f) return s;
    float denom = woDotWh * etaI + wiDotWh * etaT;
    if (fabsf(denom) < 1e-6f) return s;

    float dwhDwi = (etaT * etaT * fabsf(wiDotWh)) / (denom * denom);
    s.wiLocal = wt;
    s.weight = (GGX_G(woLocal, wt, ax, ay) * invG1O) * ((etaI * etaI) / fmaxf(1e-6f, etaT * etaT));
    s.pdf = (1.0f - F) * vndfPdf * dwhDwi;
    s.isTransmission = true;
    s.isDelta = false;
    s.valid = (s.pdf > 1e-8f);
    return s;
}

PBRT_HD float EvalSssBoundary(const Vec3f& woLocal, const Vec3f& wiLocal, float roughU,
                              float roughV, float etaI, float etaT, float* pdfOut) {
    if (pdfOut != nullptr) *pdfOut = 0.0f;
    if (woLocal.z <= 1e-6f || fabsf(wiLocal.z) <= 1e-6f) return 0.0f;
    if (roughU < 0.005f && roughV < 0.005f) return 0.0f;

    float ax = RoughnessToAlpha(roughU);
    float ay = RoughnessToAlpha(roughV);
    bool reflect = (wiLocal.z > 0.0f);
    Vec3f whRaw = reflect ? (woLocal + wiLocal) : (woLocal * etaI + wiLocal * etaT);
    float whLen2 = LengthSquared(whRaw);
    if (whLen2 <= 1e-12f) return 0.0f;
    Vec3f wh = whRaw / sqrtf(whLen2);
    if (wh.z < 0.0f) wh = -wh;

    float woDotWh = Dot(woLocal, wh);
    if (woDotWh <= 1e-6f) return 0.0f;
    float F = FresnelDielectric(woDotWh, etaI, etaT);
    float D = GGX_D(wh, ax, ay);
    float G = GGX_G(woLocal, wiLocal, ax, ay);
    float vndfPdf = PdfGGXVNDF(woLocal, wh, ax, ay);

    if (reflect) {
        if (Dot(wiLocal, wh) <= 1e-6f) return 0.0f;
        if (pdfOut != nullptr) {
            *pdfOut = F * vndfPdf / fmaxf(1e-6f, 4.0f * woDotWh);
        }
        return F * D * G / (4.0f * woLocal.z * wiLocal.z);
    }

    float wiDotWh = Dot(wiLocal, wh);
    if (wiDotWh >= -1e-6f) return 0.0f;
    float denom = woDotWh * etaI + wiDotWh * etaT;
    if (fabsf(denom) < 1e-6f) return 0.0f;
    float dwhDwi = (etaT * etaT * fabsf(wiDotWh)) / (denom * denom);
    if (pdfOut != nullptr) {
        *pdfOut = (1.0f - F) * vndfPdf * dwhDwi;
    }
    return (1.0f - F) * D * G * fabsf(woDotWh) * fabsf(wiDotWh) * (etaI * etaI) /
           (woLocal.z * fabsf(wiLocal.z) * denom * denom);
}

} // namespace pbrt
