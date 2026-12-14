#pragma once

#include "core/math.cuh"

namespace pbrt {

// Exact PBRT v3 Dielectric Fresnel
PBRT_HD float FresnelDielectric(float cosThetaI, float etaI, float etaT) {
    cosThetaI = Clamp(cosThetaI, -1.0f, 1.0f);
    if (cosThetaI < 0.0f) {
        float tmp = etaI;
        etaI = etaT;
        etaT = tmp;
        cosThetaI = -cosThetaI;
    }

    float sinThetaI = sqrtf(fmaxf(0.0f, 1.0f - cosThetaI * cosThetaI));
    float sinThetaT = (etaI / etaT) * sinThetaI;
    if (sinThetaT >= 1.0f) {
        return 1.0f;
    }

    float cosThetaT = sqrtf(fmaxf(0.0f, 1.0f - sinThetaT * sinThetaT));
    float rParl =
        ((etaT * cosThetaI) - (etaI * cosThetaT)) / ((etaT * cosThetaI) + (etaI * cosThetaT));
    float rPerp =
        ((etaI * cosThetaI) - (etaT * cosThetaT)) / ((etaI * cosThetaI) + (etaT * cosThetaT));
    return 0.5f * (rParl * rParl + rPerp * rPerp);
}

// Exact PBRT v3 Conductor Fresnel (scalar)
PBRT_HD float FresnelConductorScalar(float cosThetaI, float etaI, float etaT, float k) {
    cosThetaI = Clamp(fabsf(cosThetaI), 0.0f, 1.0f);
    float eta = etaT / etaI;
    float etak = k / etaI;

    float cosThetaI2 = cosThetaI * cosThetaI;
    float sinThetaI2 = 1.0f - cosThetaI2;
    float eta2 = eta * eta;
    float etak2 = etak * etak;

    float t0 = eta2 - etak2 - sinThetaI2;
    float a2PlusB2 = sqrtf(fmaxf(0.0f, t0 * t0 + 4.0f * eta2 * etak2));
    float t1 = a2PlusB2 + cosThetaI2;
    float a = sqrtf(fmaxf(0.0f, 0.5f * (a2PlusB2 + t0)));
    float t2 = 2.0f * cosThetaI * a;
    float rs = (t1 - t2) / (t1 + t2);

    float t3 = cosThetaI2 * a2PlusB2 + sinThetaI2 * sinThetaI2;
    float t4 = t2 * sinThetaI2;
    float rp = rs * (t3 - t4) / (t3 + t4);

    return 0.5f * (rp + rs);
}

// Exact PBRT v3 Conductor Fresnel (RGB)
PBRT_HD Vec3f FresnelConductor(float cosThetaI, const Vec3f& etaI, const Vec3f& etaT,
                               const Vec3f& k) {
    return Vec3f(FresnelConductorScalar(cosThetaI, etaI.x, etaT.x, k.x),
                 FresnelConductorScalar(cosThetaI, etaI.y, etaT.y, k.y),
                 FresnelConductorScalar(cosThetaI, etaI.z, etaT.z, k.z));
}

PBRT_HD float RoughnessToAlpha(float roughness) {
    float r = fmaxf(roughness, 0.001f);
    return r * r;
}

// Exact PBRT v3 TrowbridgeReitzDistribution::RoughnessToAlpha log-polynomial
PBRT_HD float PbrtRoughnessToAlpha(float roughness) {
    float r = fmaxf(roughness, 1e-3f);
    float x = logf(r);
    return 1.62142f + 0.819955f * x + 0.1734f * x * x + 0.0171201f * x * x * x +
           0.000640711f * x * x * x * x;
}

PBRT_HD float GGX_D(const Vec3f& wh, float ax, float ay) {
    float cosTheta2 = Cos2Theta(wh);
    if (cosTheta2 <= 0.0f) return 0.0f;
    float ax2 = ax * ax;
    float ay2 = ay * ay;
    float e = (wh.x * wh.x) / ax2 + (wh.y * wh.y) / ay2 + cosTheta2;
    return 1.0f / (kPi * ax * ay * e * e);
}

PBRT_HD float GGX_D(const Vec3f& wh, float alpha) {
    return GGX_D(wh, alpha, alpha);
}

PBRT_HD float GGX_Lambda(const Vec3f& w, float ax, float ay) {
    float absCos = AbsCosTheta(w);
    float alpha2Sin2 = ax * ax * w.x * w.x + ay * ay * w.y * w.y;
    if (alpha2Sin2 <= 0.0f) return 0.0f;
    if (absCos <= 1e-18f) return kInfinity;
    float root = sqrtf(absCos * absCos + alpha2Sin2);
    return alpha2Sin2 / (2.0f * absCos * (root + absCos));
}

PBRT_HD float GGX_Lambda(const Vec3f& w, float alpha) {
    return GGX_Lambda(w, alpha, alpha);
}

PBRT_HD float GGX_G1(const Vec3f& w, float ax, float ay) {
    return 1.0f / (1.0f + GGX_Lambda(w, ax, ay));
}

PBRT_HD float GGX_G1(const Vec3f& w, float alpha) {
    return GGX_G1(w, alpha, alpha);
}

PBRT_HD float GGX_G(const Vec3f& wo, const Vec3f& wi, float ax, float ay) {
    return 1.0f / (1.0f + GGX_Lambda(wo, ax, ay) + GGX_Lambda(wi, ax, ay));
}

PBRT_HD float GGX_G(const Vec3f& wo, const Vec3f& wi, float alpha) {
    return GGX_G(wo, wi, alpha, alpha);
}

// Dupuy & Benyoub (2023) Spherical-Cap GGX VNDF importance sampling (anisotropic)
PBRT_HD Vec3f SampleGGXVNDF(const Vec3f& wo, float ax, float ay, const Vec2f& u) {
    Vec3f v = Normalize(Vec3f(ax * wo.x, ay * wo.y, wo.z));
    float phi = 2.0f * kPi * u.x;
    float z = fmaf(1.0f - u.y, 1.0f + v.z, -v.z);
    float sinTheta = sqrtf(Clamp(1.0f - z * z, 0.0f, 1.0f));
    Vec3f c(sinTheta * cosf(phi), sinTheta * sinf(phi), z);
    Vec3f h = c + v;
    return Normalize(Vec3f(ax * h.x, ay * h.y, fmaxf(1e-6f, h.z)));
}

PBRT_HD Vec3f SampleGGXVNDF(const Vec3f& wo, float alpha, const Vec2f& u) {
    return SampleGGXVNDF(wo, alpha, alpha, u);
}

PBRT_HD float PdfGGXVNDF(const Vec3f& wo, const Vec3f& wh, float ax, float ay) {
    float absCosO = AbsCosTheta(wo);
    float denom =
        absCosO + sqrtf(absCosO * absCosO + ax * ax * wo.x * wo.x + ay * ay * wo.y * wo.y);
    if (denom <= 1e-12f) return 0.0f;
    return (2.0f * GGX_D(wh, ax, ay) * fmaxf(0.0f, Dot(wo, wh))) / denom;
}

PBRT_HD float PdfGGXVNDF(const Vec3f& wo, const Vec3f& wh, float alpha) {
    return PdfGGXVNDF(wo, wh, alpha, alpha);
}

} // namespace pbrt
