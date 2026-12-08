#pragma once

#include "core/math.cuh"
#include "materials/material.cuh"
#include "materials/microfacet.cuh"

namespace pbrt {

// Chiang et al. (2016) "A Practical and Controllable Hair and Fur Model for Production Path
// Tracing"
PBRT_HD float HairBesselI0(float x) {
    float val = 0.0f;
    float x2i = 1.0f;
    float ifact = 1.0f;
    float i4 = 1.0f;
    for (int i = 0; i < 10; ++i) {
        if (i > 1) ifact *= static_cast<float>(i);
        val += x2i / (ifact * ifact * i4);
        x2i *= x * x;
        i4 *= 4.0f;
    }
    return val;
}

PBRT_HD float HairLogBesselI0(float x) {
    return (x > 12.0f) ? (x + 0.5f * (-logf(2.0f * kPi) + logf(1.0f / x) + 1.0f / (8.0f * x)))
                       : logf(fmaxf(1e-10f, HairBesselI0(x)));
}

PBRT_HD float HairMp(float cosThetaI, float cosThetaO, float sinThetaI, float sinThetaO, float v) {
    float a = cosThetaI * cosThetaO / fmaxf(1e-5f, v);
    float b = sinThetaI * sinThetaO / fmaxf(1e-5f, v);
    return (v <= 0.1f)
               ? (expf(HairLogBesselI0(a) - b - 1.0f / v + 0.6931f + logf(1.0f / (2.0f * v))))
               : (expf(-b) * HairBesselI0(a)) / (sinhf(1.0f / v) * 2.0f * v);
}

PBRT_HD float HairLogistic(float x, float s) {
    x = fabsf(x);
    float e = expf(-x / s);
    return e / (s * (1.0f + e) * (1.0f + e));
}

PBRT_HD float HairLogisticCDF(float x, float s) {
    return 1.0f / (1.0f + expf(-x / s));
}

PBRT_HD float HairTrimmedLogistic(float x, float s, float a, float b) {
    float denom = fmaxf(1e-5f, HairLogisticCDF(b, s) - HairLogisticCDF(a, s));
    return HairLogistic(x, s) / denom;
}

PBRT_HD float SampleHairTrimmedLogistic(float u, float s, float a, float b) {
    float k = HairLogisticCDF(b, s) - HairLogisticCDF(a, s);
    float x = -s * logf(fmaxf(1e-6f, 1.0f / (u * k + HairLogisticCDF(a, s)) - 1.0f));
    return Clamp(x, a, b);
}

PBRT_HD float HairPhi(int p, float gammaO, float gammaT) {
    return 2.0f * static_cast<float>(p) * gammaT - 2.0f * gammaO + static_cast<float>(p) * kPi;
}

PBRT_HD Vec3f HairSigmaAFromMelanin(float melanin, float redness) {
    float eumelanin = melanin * (1.0f - redness) * 2.0f;
    float pheomelanin = melanin * redness * 2.0f;
    Vec3f eu(0.419f, 0.697f, 1.37f);
    Vec3f ph(0.187f, 0.400f, 1.05f);
    return eumelanin * eu + pheomelanin * ph;
}

PBRT_HD float HairWrapAnglePi(float a) {
    while (a > kPi)
        a -= 2.0f * kPi;
    while (a < -kPi)
        a += 2.0f * kPi;
    return a;
}

PBRT_HD void ComputeHairLobeWeights(const Vec3f& ap0, const Vec3f& ap1, const Vec3f& ap2,
                                    const Vec3f& ap3, float wOut[4]) {
    wOut[0] = fmaxf(0.0f, Luminance(ap0));
    wOut[1] = fmaxf(0.0f, Luminance(ap1));
    wOut[2] = fmaxf(0.0f, Luminance(ap2));
    wOut[3] = fmaxf(0.0f, Luminance(ap3));
    float sum = wOut[0] + wOut[1] + wOut[2] + wOut[3];
    if (sum > 1e-8f) {
        float invSum = 1.0f / sum;
        for (int p = 0; p < 4; ++p)
            wOut[p] *= invSum;
    } else {
        wOut[0] = 0.25f;
        wOut[1] = 0.25f;
        wOut[2] = 0.25f;
        wOut[3] = 0.25f;
    }
}

PBRT_HD void ComputeHairTermsWithSigmaA(const GpuMaterial& mat, float cosThetaO,
                                        const Vec3f& sigmaA, Vec3f* ap0Out, Vec3f* ap1Out,
                                        Vec3f* ap2Out, Vec3f* ap3Out, float* v0Out, float* v1Out,
                                        float* v2Out, float* sOut) {
    float betaM = Clamp(mat.hairLongRough, 0.05f, 1.0f);
    float betaN = Clamp(mat.hairAziRough, 0.05f, 1.0f);
    float bm2 = betaM * betaM;
    float v0 = (0.726f * betaM + 0.812f * bm2 + 3.7f * powf(betaM, 20.0f));
    v0 *= v0;
    *v0Out = v0;
    *v1Out = 0.25f * v0;
    *v2Out = 4.0f * v0;
    *sOut = 0.626657f * (0.265f * betaN + 1.194f * betaN * betaN + 5.372f * powf(betaN, 22.0f));

    // Average cylinder offset h = 0 approximation for ribbon curve + full azimuthal lobes
    float eta = fmaxf(1.01f, mat.eta);
    Vec3f T(expf(-sigmaA.x * 2.0f), expf(-sigmaA.y * 2.0f), expf(-sigmaA.z * 2.0f));

    float f0 = FresnelDielectric(cosThetaO, 1.0f, eta);
    Vec3f ap0(f0);
    Vec3f ap1 = (1.0f - f0) * (1.0f - f0) * T;
    Vec3f ap2 = ap1 * (T * f0);
    Vec3f ap3 = ap2 * (T * f0) / Max(Vec3f(1e-4f), Vec3f(1.0f) - T * f0);
    *ap0Out = ap0;
    *ap1Out = ap1;
    *ap2Out = ap2;
    *ap3Out = ap3;
}

PBRT_HD void ComputeHairTerms(const GpuMaterial& mat, float cosThetaO, Vec3f* ap0Out, Vec3f* ap1Out,
                              Vec3f* ap2Out, Vec3f* ap3Out, float* v0Out, float* v1Out,
                              float* v2Out, float* sOut) {
    Vec3f sigmaA = HairSigmaAFromMelanin(mat.hairMelanin, mat.hairMelaninRedness);
    ComputeHairTermsWithSigmaA(mat, cosThetaO, sigmaA, ap0Out, ap1Out, ap2Out, ap3Out, v0Out, v1Out,
                               v2Out, sOut);
}

PBRT_HD_NOINLINE Vec3f EvalHairBSDFWithSigmaA(const GpuMaterial& mat, const Vec3f& sigmaA,
                                              const Vec3f& wo, const Vec3f& wi,
                                              float* pdfOut = nullptr) {
    // Tangent along local X, normal/azimuth in Y-Z plane (for ribbon/fiber shading frame)
    float sinThetaO = Clamp(wo.x, -0.9999f, 0.9999f);
    float cosThetaO = sqrtf(fmaxf(1e-6f, 1.0f - sinThetaO * sinThetaO));
    float sinThetaI = Clamp(wi.x, -0.9999f, 0.9999f);
    float cosThetaI = sqrtf(fmaxf(1e-6f, 1.0f - sinThetaI * sinThetaI));

    float phiO = atan2f(wo.z, wo.y);
    float phiI = atan2f(wi.z, wi.y);
    float phi = HairWrapAnglePi(phiI - phiO);

    Vec3f ap0, ap1, ap2, ap3;
    float v0, v1, v2, s;
    ComputeHairTermsWithSigmaA(mat, cosThetaO, sigmaA, &ap0, &ap1, &ap2, &ap3, &v0, &v1, &v2, &s);

    float mp0 = HairMp(cosThetaI, cosThetaO, sinThetaI, sinThetaO, v0);
    float mp1 = HairMp(cosThetaI, cosThetaO, sinThetaI, sinThetaO, v1);
    float mp2 = HairMp(cosThetaI, cosThetaO, sinThetaI, sinThetaO, v2);

    float np0 = HairTrimmedLogistic(phi, s, -kPi, kPi);
    float np1 = HairTrimmedLogistic(HairWrapAnglePi(phi - kPi), s, -kPi, kPi);
    float np2 = HairTrimmedLogistic(phi, s, -kPi, kPi);
    float np3 = 1.0f / (2.0f * kPi);

    Vec3f fSum = ap0 * (mp0 * np0) + ap1 * (mp1 * np1) + ap2 * (mp2 * np2) + ap3 * (mp2 * np3);
    float absCosI = fmaxf(1e-4f, fabsf(wi.z));
    if (pdfOut != nullptr) {
        float w[4];
        ComputeHairLobeWeights(ap0, ap1, ap2, ap3, w);
        *pdfOut = w[0] * mp0 * np0 + w[1] * mp1 * np1 + w[2] * mp2 * np2 + w[3] * mp2 * np3;
    }
    return fSum / absCosI;
}

PBRT_HD_NOINLINE Vec3f EvalHairBSDF(const GpuMaterial& mat, const Vec3f& wo, const Vec3f& wi,
                                    float* pdfOut = nullptr) {
    Vec3f sigmaA = HairSigmaAFromMelanin(mat.hairMelanin, mat.hairMelaninRedness);
    return EvalHairBSDFWithSigmaA(mat, sigmaA, wo, wi, pdfOut);
}

PBRT_HD_NOINLINE BSDFSample SampleHairBSDF(const GpuMaterial& mat, const Vec3f& wo, const Vec2f& u,
                                           float uChoice) {
    BSDFSample s;
    float sinThetaO = Clamp(wo.x, -0.9999f, 0.9999f);
    float cosThetaO = sqrtf(fmaxf(1e-6f, 1.0f - sinThetaO * sinThetaO));

    Vec3f ap0, ap1, ap2, ap3;
    float v0, v1, v2, sAz;
    ComputeHairTerms(mat, cosThetaO, &ap0, &ap1, &ap2, &ap3, &v0, &v1, &v2, &sAz);

    float w[4];
    ComputeHairLobeWeights(ap0, ap1, ap2, ap3, w);
    float uc = Clamp(uChoice, 0.0f, 0.999999f);
    int lobe = 3;
    float cdfPrev = 0.0f;
    float lobeProb = w[3];
    if (uc < w[0]) {
        lobe = 0;
        lobeProb = w[0];
    } else if (uc < w[0] + w[1]) {
        lobe = 1;
        cdfPrev = w[0];
        lobeProb = w[1];
    } else if (uc < w[0] + w[1] + w[2]) {
        lobe = 2;
        cdfPrev = w[0] + w[1];
        lobeProb = w[2];
    } else {
        lobe = 3;
        cdfPrev = w[0] + w[1] + w[2];
        lobeProb = w[3];
    }
    float uCone = Clamp((uc - cdfPrev) / fmaxf(1e-6f, lobeProb), 0.0f, 0.999999f);
    float v = (lobe == 0) ? v0 : ((lobe == 1) ? v1 : v2);

    float cosTheta = 1.0f + v * logf(fmaxf(1e-6f, u.x + (1.0f - u.x) * expf(-2.0f / v)));
    cosTheta = Clamp(cosTheta, -1.0f, 1.0f);
    float sinTheta = sqrtf(fmaxf(0.0f, 1.0f - cosTheta * cosTheta));
    float cosPhi = cosf(2.0f * kPi * uCone);
    float sinThetaI = Clamp(-cosTheta * sinThetaO + sinTheta * cosPhi * cosThetaO, -0.999f, 0.999f);
    float cosThetaI = sqrtf(fmaxf(1e-6f, 1.0f - sinThetaI * sinThetaI));

    float dPhi =
        (lobe == 3) ? ((2.0f * u.y - 1.0f) * kPi) : SampleHairTrimmedLogistic(u.y, sAz, -kPi, kPi);
    if (lobe == 1) dPhi = HairWrapAnglePi(dPhi + kPi);
    float phiO = atan2f(wo.z, wo.y);
    float phiI = phiO + dPhi;

    s.wiLocal = Normalize(Vec3f(sinThetaI, cosThetaI * cosf(phiI), cosThetaI * sinf(phiI)));
    s.f = EvalHairBSDF(mat, wo, s.wiLocal, &s.pdf);
    s.valid = (s.pdf > 1e-6f && IsFinite(s.f));
    return s;
}

} // namespace pbrt
