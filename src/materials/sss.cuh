#pragma once

#include "core/math.cuh"
#include "materials/material.cuh"
#include "sampling/distributions.cuh"

namespace pbrt {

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

} // namespace pbrt
