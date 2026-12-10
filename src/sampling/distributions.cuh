#pragma once

#include "core/math.cuh"

namespace pbrt {

PBRT_HD Vec2f SampleConcentricDisk(const Vec2f& u) {
    Vec2f uOffset = Vec2f(2.0f * u.x - 1.0f, 2.0f * u.y - 1.0f);
    if (uOffset.x == 0.0f && uOffset.y == 0.0f) {
        return {0.0f, 0.0f};
    }
    float theta = 0.0f;
    float r = 0.0f;
    if (fabsf(uOffset.x) > fabsf(uOffset.y)) {
        r = uOffset.x;
        theta = kPiOver4 * (uOffset.y / uOffset.x);
    } else {
        r = uOffset.y;
        theta = kPiOver2 - kPiOver4 * (uOffset.x / uOffset.y);
    }
    return {r * cosf(theta), r * sinf(theta)};
}

PBRT_HD Vec3f SampleCosineHemisphere(const Vec2f& u) {
    Vec2f d = SampleConcentricDisk(u);
    float z = sqrtf(fmaxf(0.0f, 1.0f - d.x * d.x - d.y * d.y));
    return {d.x, d.y, z};
}

PBRT_HD float CosineHemispherePdf(float cosTheta) {
    return fmaxf(0.0f, cosTheta) * kInvPi;
}

PBRT_HD Vec3f SampleUniformSphere(const Vec2f& u) {
    float z = 1.0f - 2.0f * u.x;
    float r = sqrtf(fmaxf(0.0f, 1.0f - z * z));
    float phi = 2.0f * kPi * u.y;
    return {r * cosf(phi), r * sinf(phi), z};
}

PBRT_HD Vec2f SampleUniformTriangle(const Vec2f& u) {
    float su0 = sqrtf(u.x);
    return {1.0f - su0, u.y * su0};
}

PBRT_HD Vec2f InvertUniformTriangle(float b0, float b1) {
    float su0 = Clamp(1.0f - b0, 0.0f, 1.0f);
    float ux = su0 * su0;
    float uy = (su0 > 1e-7f) ? Clamp(b1 / su0, 0.0f, 1.0f) : 0.0f;
    return {ux, uy};
}

PBRT_HD float PowerHeuristic(int nf, float fPdf, int ng, float gPdf) {
    float f = static_cast<float>(nf) * fPdf;
    float g = static_cast<float>(ng) * gPdf;
    float f2 = f * f;
    float g2 = g * g;
    float denom = f2 + g2;
    return denom > 0.0f ? (f2 / denom) : 0.0f;
}

} // namespace pbrt
