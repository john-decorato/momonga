#pragma once

#include "core/math.cuh"

#include <cmath>

namespace pbrt {

// Kulla & Fajardo (2012) Equiangular Sampling along a ray segment [t0, t1] toward a point light.
// Supports both finite segments and unbounded semi-infinite segments (t1 == +inf via thetaB =
// pi/2).
PBRT_HD bool SampleEquiangular(const Point3f& o, const Vec3f& d, float t0, float t1,
                               const Point3f& lightPos, float u, float* tOut, float* pdfOut) {
    if (tOut != nullptr) *tOut = t0;
    if (pdfOut != nullptr) *pdfOut = 0.0f;
    if (!isfinite(t0) || isnan(t1) || t1 <= t0 + 1e-5f) {
        return false;
    }

    float delta = Dot(lightPos - o, d);
    Point3f closest = o + delta * d;
    float d2 = LengthSquared(lightPos - closest);
    if (!isfinite(d2) || d2 < 1e-10f) {
        return false;
    }
    float distPerp = sqrtf(d2);
    if (distPerp < 1e-5f) {
        return false;
    }

    float thetaA = atan2f(t0 - delta, distPerp);
    bool isInfUpper = !isfinite(t1) || (t1 >= 1e15f);
    float thetaB = isInfUpper ? (0.5f * kPi) : atan2f(t1 - delta, distPerp);
    float dTheta = thetaB - thetaA;
    if (!isfinite(dTheta) || dTheta <= 1e-6f) {
        return false;
    }

    float uMax = isInfUpper ? 0.9999f : 0.999999f;
    float uc = Clamp(u, 1e-6f, uMax);
    float theta = thetaA + uc * dTheta;
    float t = delta + distPerp * tanf(theta);
    if (!isfinite(t)) {
        return false;
    }
    if (!isInfUpper) {
        t = Clamp(t, t0, t1);
    } else if (t < t0) {
        t = t0;
    }

    float off = t - delta;
    float pdf = distPerp / (dTheta * (d2 + off * off));
    if (!isfinite(pdf) || pdf <= 1e-12f) {
        return false;
    }

    if (tOut != nullptr) *tOut = t;
    if (pdfOut != nullptr) *pdfOut = pdf;
    return true;
}

PBRT_HD float PdfEquiangular(const Point3f& o, const Vec3f& d, float t0, float t1,
                             const Point3f& lightPos, float t) {
    if (!isfinite(t0) || !isfinite(t) || isnan(t1) || t1 <= t0 + 1e-5f) {
        return 0.0f;
    }
    if (t < t0 - 1e-5f || (isfinite(t1) && t > t1 + 1e-5f)) {
        return 0.0f;
    }

    float delta = Dot(lightPos - o, d);
    Point3f closest = o + delta * d;
    float d2 = LengthSquared(lightPos - closest);
    if (!isfinite(d2) || d2 < 1e-10f) {
        return 0.0f;
    }
    float distPerp = sqrtf(d2);
    if (distPerp < 1e-5f) {
        return 0.0f;
    }

    float thetaA = atan2f(t0 - delta, distPerp);
    bool isInfUpper = !isfinite(t1) || (t1 >= 1e15f);
    float thetaB = isInfUpper ? (0.5f * kPi) : atan2f(t1 - delta, distPerp);
    float dTheta = thetaB - thetaA;
    if (!isfinite(dTheta) || dTheta <= 1e-6f) {
        return 0.0f;
    }

    float off = t - delta;
    float pdf = distPerp / (dTheta * (d2 + off * off));
    return (isfinite(pdf) && pdf > 0.0f) ? pdf : 0.0f;
}

} // namespace pbrt
