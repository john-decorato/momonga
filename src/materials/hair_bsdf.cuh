#pragma once

#include "core/math.cuh"
#include "materials/material.cuh"
#include "materials/microfacet.cuh"

namespace pbrt {

// Chiang et al. (2016) / Marschner (2003) Hair & Fur BSDF with cross-sectional offset h,
// cuticle tilt alpha, 4 absorption modes, medulla core scattering, and Dual Scattering.
PBRT_HD float HairBesselI0(float x) {
    float ax = fabsf(x);
    float val = 1.0f;
    float term = 1.0f;
    float q = 0.25f * ax * ax;
    for (int i = 1; i < 18; ++i) {
        float fi = static_cast<float>(i);
        term *= q / (fi * fi);
        val += term;
    }
    return val;
}

PBRT_HD float HairLogBesselI0(float x) {
    float ax = fabsf(x);
    if (ax > 12.0f) {
        float invX = 1.0f / ax;
        float invX2 = invX * invX;
        return ax - 0.5f * logf(2.0f * kPi * ax) + 0.125f * invX + 0.0625f * invX2 +
               (25.0f / 384.0f) * invX2 * invX;
    }
    return logf(fmaxf(1e-10f, HairBesselI0(ax)));
}

PBRT_HD float HairMp(float cosThetaI, float cosThetaO, float sinThetaI, float sinThetaO, float v) {
    float vc = fmaxf(1e-5f, v);
    float invV = 1.0f / vc;
    float a = cosThetaI * cosThetaO * invV;
    float b = sinThetaI * sinThetaO * invV;
    float oneMinusExp = fmaxf(1e-7f, -expm1f(-2.0f * invV));
    return expf(HairLogBesselI0(a) - b - invV - logf(vc) - logf(oneMinusExp));
}

PBRT_HD float HairLogistic(float x, float s) {
    float sc = fmaxf(1e-5f, s);
    float ax = fabsf(x);
    float e = expf(-ax / sc);
    return e / (sc * (1.0f + e) * (1.0f + e));
}

PBRT_HD float HairLogisticCDF(float x, float s) {
    float sc = fmaxf(1e-5f, s);
    return 1.0f / (1.0f + expf(-x / sc));
}

PBRT_HD float HairTrimmedLogistic(float x, float s, float a, float b) {
    float denom = fmaxf(1e-6f, HairLogisticCDF(b, s) - HairLogisticCDF(a, s));
    return HairLogistic(x, s) / denom;
}

PBRT_HD float SampleHairTrimmedLogistic(float u, float s, float a, float b) {
    float sc = fmaxf(1e-5f, s);
    float cdfA = HairLogisticCDF(a, sc);
    float k = HairLogisticCDF(b, sc) - cdfA;
    float p = Clamp(u * k + cdfA, 1e-6f, 1.0f - 1e-6f);
    float x = -sc * logf(fmaxf(1e-6f, 1.0f / p - 1.0f));
    return Clamp(x, a, b);
}

PBRT_HD float HairPhi(int p, float gammaO, float gammaT) {
    return 2.0f * static_cast<float>(p) * gammaT - 2.0f * gammaO + static_cast<float>(p) * kPi;
}

PBRT_HD float HairWrapAnglePi(float a) {
    while (a > kPi)
        a -= 2.0f * kPi;
    while (a < -kPi)
        a += 2.0f * kPi;
    return a;
}

PBRT_HD Vec3f HairSigmaAFromMelanin(float melanin, float redness) {
    float m = Clamp(melanin, 0.0f, 0.9999f);
    float r = Clamp(redness, 0.0f, 1.0f);
    float conc = -logf(fmaxf(1e-4f, 1.0f - m));
    float eumelanin = conc * (1.0f - r);
    float pheomelanin = conc * r;
    const Vec3f kEu(0.419f, 0.697f, 1.37f);
    const Vec3f kPh(0.187f, 0.400f, 1.05f);
    return eumelanin * kEu + pheomelanin * kPh;
}

PBRT_HD Vec3f ResolveHairSigmaA(const GpuMaterial& mat, const GpuMaterialExt* matExt) {
    uint32_t mode = (matExt != nullptr) ? matExt->hairColorMode : 0u;
    const Vec3f kEu(0.419f, 0.697f, 1.37f);
    const Vec3f kPh(0.187f, 0.400f, 1.05f);
    if (mode == 1u) {
        return Max(matExt->hairSigmaA, Vec3f(0.0f));
    }
    if (mode == 2u) {
        float bn = Clamp(mat.hairAziRough, 0.05f, 1.0f);
        float bn2 = bn * bn;
        float bn3 = bn2 * bn;
        float bn4 = bn2 * bn2;
        float bn5 = bn4 * bn;
        float denom =
            5.969f - 0.215f * bn + 2.532f * bn2 - 10.73f * bn3 + 5.574f * bn4 + 0.245f * bn5;
        float invDenom = 1.0f / fmaxf(0.1f, denom);
        Vec3f col = matExt->hairSigmaA;
        float tx = logf(Clamp(col.x, 1e-4f, 0.9999f)) * invDenom;
        float ty = logf(Clamp(col.y, 1e-4f, 0.9999f)) * invDenom;
        float tz = logf(Clamp(col.z, 1e-4f, 0.9999f)) * invDenom;
        return Vec3f(tx * tx, ty * ty, tz * tz);
    }
    if (mode == 3u) {
        float eu = fmaxf(0.0f, mat.hairMelanin);
        float ph = fmaxf(0.0f, mat.hairMelaninRedness);
        return eu * kEu + ph * kPh;
    }
    return HairSigmaAFromMelanin(mat.hairMelanin, mat.hairMelaninRedness);
}

PBRT_HD void ComputeHairCuticleSinCos(float alphaDeg, float sin2k[3], float cos2k[3]) {
    float alpha = Clamp(alphaDeg, -15.0f, 15.0f) * (kPi / 180.0f);
    sin2k[0] = sinf(alpha);
    cos2k[0] = cosf(alpha);
    sin2k[1] = 2.0f * cos2k[0] * sin2k[0];
    cos2k[1] = cos2k[0] * cos2k[0] - sin2k[0] * sin2k[0];
    sin2k[2] = 2.0f * cos2k[1] * sin2k[1];
    cos2k[2] = cos2k[1] * cos2k[1] - sin2k[1] * sin2k[1];
}

PBRT_HD void TiltHairThetaO(int p, float sinThetaO, float cosThetaO, const float sin2k[3],
                            const float cos2k[3], float* sinOpOut, float* cosOpOut) {
    float sOp = sinThetaO;
    float cOp = cosThetaO;
    if (p == 0) {
        sOp = sinThetaO * cos2k[1] - cosThetaO * sin2k[1];
        cOp = cosThetaO * cos2k[1] + sinThetaO * sin2k[1];
    } else if (p == 1) {
        sOp = sinThetaO * cos2k[0] + cosThetaO * sin2k[0];
        cOp = cosThetaO * cos2k[0] - sinThetaO * sin2k[0];
    } else if (p == 2) {
        sOp = sinThetaO * cos2k[2] + cosThetaO * sin2k[2];
        cOp = cosThetaO * cos2k[2] - sinThetaO * sin2k[2];
    }
    *sinOpOut = sOp;
    *cosOpOut = fabsf(cOp);
}

struct HairScatteringSetup {
    float v[3];
    float sAz;
    float gammaO;
    float gammaT;
    float pathLen;
    float f;
    float medW;
    float dsBlend;
    float dsFwd;
    float sin2k[3];
    float cos2k[3];
};

PBRT_HD void ComputeHairScatteringSetup(const GpuMaterial& mat, const GpuMaterialExt* matExt,
                                        float sinThetaO, float cosThetaO, float hIn,
                                        HairScatteringSetup* out) {
    float betaM = Clamp(mat.hairLongRough, 0.05f, 1.0f);
    float betaN = Clamp(mat.hairAziRough, 0.05f, 1.0f);
    float bm2 = betaM * betaM;
    float v0 = 0.726f * betaM + 0.812f * bm2 + 3.7f * powf(betaM, 20.0f);
    v0 *= v0;
    float v1 = 0.25f * v0;
    float v2 = 4.0f * v0;
    float sAz = 0.626657f * (0.265f * betaN + 1.194f * betaN * betaN + 5.372f * powf(betaN, 22.0f));

    float dsW = (matExt != nullptr) ? Clamp(matExt->hairDualScatter, 0.0f, 1.0f) : 0.0f;
    if (dsW > 0.0f) {
        v0 *= (1.0f + 0.35f * dsW);
        v1 *= (1.0f + 0.50f * dsW);
        v2 *= (1.0f + 0.65f * dsW);
        sAz *= (1.0f + 0.40f * dsW);
    }

    float h = Clamp(hIn, -0.9999f, 0.9999f);
    float eta = fmaxf(1.01f, mat.eta);
    float gammaO = asinf(h);
    float cosGammaO = sqrtf(fmaxf(0.0f, 1.0f - h * h));
    float etaP = sqrtf(fmaxf(1e-6f, eta * eta - sinThetaO * sinThetaO)) / fmaxf(1e-4f, cosThetaO);
    float sinGammaT = Clamp(h / fmaxf(1e-4f, etaP), -0.9999f, 0.9999f);
    float cosGammaT = sqrtf(fmaxf(0.0f, 1.0f - sinGammaT * sinGammaT));
    float gammaT = asinf(sinGammaT);
    float sinThetaT = Clamp(sinThetaO / eta, -0.9999f, 0.9999f);
    float cosThetaT = sqrtf(fmaxf(1e-6f, 1.0f - sinThetaT * sinThetaT));

    float medW = 0.0f;
    if (matExt != nullptr && matExt->hairMedullaWeight > 0.0f) {
        float medR = Clamp(matExt->hairMedullaRadius, 0.05f, 0.95f);
        if (fabsf(sinGammaT) < medR) {
            medW = Clamp(matExt->hairMedullaWeight, 0.0f, 1.0f);
        }
    }

    float alphaDeg = (matExt != nullptr) ? matExt->hairCuticleAngle : 2.0f;
    ComputeHairCuticleSinCos(alphaDeg, out->sin2k, out->cos2k);

    out->v[0] = v0;
    out->v[1] = v1;
    out->v[2] = v2;
    out->sAz = sAz;
    out->gammaO = gammaO;
    out->gammaT = gammaT;
    out->pathLen = 2.0f * cosGammaT / cosThetaT;
    out->f = FresnelDielectric(cosThetaO * cosGammaO, 1.0f, eta);
    out->medW = medW;
    out->dsBlend = 0.25f * dsW;
    out->dsFwd = 0.50f * dsW;
}

PBRT_HD void ComputeHairApScalar(const HairScatteringSetup& st, float sig, float ap[4]) {
    float T = expf(-fmaxf(0.0f, sig) * st.pathLen);
    float f = st.f;
    float ap0 = f;
    float ap1 = (1.0f - f) * (1.0f - f) * T;
    float ap2 = ap1 * (T * f);
    float ap3 = ap2 * (T * f) / fmaxf(1e-5f, 1.0f - T * f);
    if (st.medW > 0.0f) {
        float keep = 1.0f - st.medW;
        ap1 *= keep;
        ap2 *= keep;
        ap3 = ap3 * keep + st.medW * (1.0f - f) * sqrtf(T);
    }
    if (st.dsBlend > 0.0f) {
        ap3 += st.dsBlend * (ap1 + ap2);
        float keep = 1.0f - st.dsBlend;
        ap1 *= keep;
        ap2 *= keep;
    }
    ap[0] = ap0;
    ap[1] = ap1;
    ap[2] = ap2;
    ap[3] = ap3;
}

PBRT_HD void ComputeHairApRGB(const HairScatteringSetup& st, const Vec3f& sigmaA, Vec3f ap[4]) {
    float apR[4];
    float apG[4];
    float apB[4];
    ComputeHairApScalar(st, sigmaA.x, apR);
    ComputeHairApScalar(st, sigmaA.y, apG);
    ComputeHairApScalar(st, sigmaA.z, apB);
    for (int p = 0; p < 4; ++p) {
        ap[p] = Vec3f(apR[p], apG[p], apB[p]);
    }
}

PBRT_HD void ComputeHairLobeWeights(const Vec3f ap[4], float wOut[4]) {
    for (int p = 0; p < 4; ++p) {
        wOut[p] = fmaxf(0.0f, Luminance(ap[p]));
    }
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

PBRT_HD void ComputeHairMpNp(const HairScatteringSetup& st, float sinThetaO, float cosThetaO,
                             float sinThetaI, float cosThetaI, float phi, float mp[4],
                             float np[4]) {
    for (int p = 0; p < 4; ++p) {
        float sOp = 0.0f;
        float cOp = 0.0f;
        TiltHairThetaO(p, sinThetaO, cosThetaO, st.sin2k, st.cos2k, &sOp, &cOp);
        float vp = (p < 3) ? st.v[p] : st.v[2];
        mp[p] = HairMp(cosThetaI, cOp, sinThetaI, sOp, vp);
    }
    for (int p = 0; p < 3; ++p) {
        float dPhi = HairWrapAnglePi(phi - HairPhi(p, st.gammaO, st.gammaT));
        np[p] = HairTrimmedLogistic(dPhi, st.sAz, -kPi, kPi);
    }
    float np3Iso = 1.0f / (2.0f * kPi);
    if (st.dsFwd > 0.0f) {
        float np3Fwd = HairTrimmedLogistic(HairWrapAnglePi(phi - kPi), 0.85f, -kPi, kPi);
        np[3] = (1.0f - st.dsFwd) * np3Iso + st.dsFwd * np3Fwd;
    } else {
        np[3] = np3Iso;
    }
}

struct HairEvalTerms {
    float mn[4];
    float invAbsCosI;
};

PBRT_HD HairEvalTerms ComputeHairEvalTerms(const HairScatteringSetup& st, float sinThetaO,
                                           float cosThetaO, float phiO, const Vec3f& wi) {
    float sinThetaI = Clamp(wi.x, -0.9999f, 0.9999f);
    float cosThetaI = sqrtf(fmaxf(1e-6f, 1.0f - sinThetaI * sinThetaI));
    float phi = HairWrapAnglePi(atan2f(wi.y, wi.z) - phiO);
    float mp[4];
    float np[4];
    ComputeHairMpNp(st, sinThetaO, cosThetaO, sinThetaI, cosThetaI, phi, mp, np);
    HairEvalTerms out{};
    for (int p = 0; p < 4; ++p) {
        out.mn[p] = mp[p] * np[p];
    }
    out.invAbsCosI = 1.0f / fmaxf(1e-5f, fabsf(wi.z));
    return out;
}

PBRT_HD float DotHairTermsScalar(const float a[4], const float mn[4]) {
    return a[0] * mn[0] + a[1] * mn[1] + a[2] * mn[2] + a[3] * mn[3];
}

PBRT_HD Vec3f DotHairTermsRGB(const Vec3f ap[4], const float mn[4]) {
    return ap[0] * mn[0] + ap[1] * mn[1] + ap[2] * mn[2] + ap[3] * mn[3];
}

PBRT_HD_NOINLINE Vec3f EvalHairBSDFWithSigmaA(const GpuMaterial& mat, const Vec3f& sigmaA,
                                              const Vec3f& wo, const Vec3f& wi,
                                              float* pdfOut = nullptr, float h = 0.0f,
                                              const GpuMaterialExt* matExt = nullptr) {
    float sinThetaO = Clamp(wo.x, -0.9999f, 0.9999f);
    float cosThetaO = sqrtf(fmaxf(1e-6f, 1.0f - sinThetaO * sinThetaO));
    float phiO = atan2f(wo.y, wo.z);

    HairScatteringSetup st{};
    ComputeHairScatteringSetup(mat, matExt, sinThetaO, cosThetaO, h, &st);

    Vec3f ap[4];
    ComputeHairApRGB(st, sigmaA, ap);

    HairEvalTerms terms = ComputeHairEvalTerms(st, sinThetaO, cosThetaO, phiO, wi);
    if (pdfOut != nullptr) {
        float w[4];
        ComputeHairLobeWeights(ap, w);
        *pdfOut = DotHairTermsScalar(w, terms.mn);
    }
    return DotHairTermsRGB(ap, terms.mn) * terms.invAbsCosI;
}

PBRT_HD_NOINLINE Vec3f EvalHairBSDF(const GpuMaterial& mat, const Vec3f& wo, const Vec3f& wi,
                                    float* pdfOut = nullptr, float h = 0.0f,
                                    const GpuMaterialExt* matExt = nullptr) {
    Vec3f sigmaA = ResolveHairSigmaA(mat, matExt);
    return EvalHairBSDFWithSigmaA(mat, sigmaA, wo, wi, pdfOut, h, matExt);
}

PBRT_HD_NOINLINE BSDFSample SampleHairBSDF(const GpuMaterial& mat, const Vec3f& wo, const Vec2f& u,
                                           float uChoice, float h = 0.0f,
                                           const GpuMaterialExt* matExt = nullptr) {
    BSDFSample s;
    float sinThetaO = Clamp(wo.x, -0.9999f, 0.9999f);
    float cosThetaO = sqrtf(fmaxf(1e-6f, 1.0f - sinThetaO * sinThetaO));

    HairScatteringSetup st{};
    ComputeHairScatteringSetup(mat, matExt, sinThetaO, cosThetaO, h, &st);

    Vec3f sigmaA = ResolveHairSigmaA(mat, matExt);
    Vec3f ap[4];
    ComputeHairApRGB(st, sigmaA, ap);

    float w[4];
    ComputeHairLobeWeights(ap, w);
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

    float sinThetaOp = 0.0f;
    float cosThetaOp = 0.0f;
    TiltHairThetaO(lobe, sinThetaO, cosThetaO, st.sin2k, st.cos2k, &sinThetaOp, &cosThetaOp);
    float v = (lobe < 3) ? st.v[lobe] : st.v[2];

    float u1 = fmaxf(u.x, 1e-6f);
    float cosTheta = 1.0f + v * logf(fmaxf(1e-7f, u1 + (1.0f - u1) * expf(-2.0f / v)));
    cosTheta = Clamp(cosTheta, -1.0f, 1.0f);
    float sinTheta = sqrtf(fmaxf(0.0f, 1.0f - cosTheta * cosTheta));
    float cosPhi = cosf(2.0f * kPi * uCone);
    float sinThetaI =
        Clamp(-cosTheta * sinThetaOp + sinTheta * cosPhi * cosThetaOp, -0.9999f, 0.9999f);
    float cosThetaI = sqrtf(fmaxf(1e-6f, 1.0f - sinThetaI * sinThetaI));

    float dPhi = 0.0f;
    if (lobe < 3) {
        float delta = SampleHairTrimmedLogistic(u.y, st.sAz, -kPi, kPi);
        dPhi = HairWrapAnglePi(HairPhi(lobe, st.gammaO, st.gammaT) + delta);
    } else if (st.dsFwd > 0.0f) {
        if (u.y < st.dsFwd) {
            float uySub = Clamp(u.y / st.dsFwd, 0.0f, 1.0f);
            dPhi = HairWrapAnglePi(kPi + SampleHairTrimmedLogistic(uySub, 0.85f, -kPi, kPi));
        } else {
            float uySub = Clamp((u.y - st.dsFwd) / fmaxf(1e-6f, 1.0f - st.dsFwd), 0.0f, 1.0f);
            dPhi = (2.0f * uySub - 1.0f) * kPi;
        }
    } else {
        dPhi = (2.0f * u.y - 1.0f) * kPi;
    }

    float phiO = atan2f(wo.y, wo.z);
    float phiI = phiO + dPhi;
    s.wiLocal = Normalize(Vec3f(sinThetaI, cosThetaI * sinf(phiI), cosThetaI * cosf(phiI)));

    HairEvalTerms terms = ComputeHairEvalTerms(st, sinThetaO, cosThetaO, phiO, s.wiLocal);
    s.pdf = DotHairTermsScalar(w, terms.mn);
    s.f = DotHairTermsRGB(ap, terms.mn) * terms.invAbsCosI;
    s.valid = (s.pdf > 1e-6f && IsFinite(s.f));
    return s;
}

} // namespace pbrt
