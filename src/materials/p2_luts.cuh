#pragma once

#include "core/math.cuh"

#include <cstdint>

namespace pbrt {

inline constexpr uint32_t kDielectricLutCos = 16u;
inline constexpr uint32_t kDielectricLutRough = 16u;
inline constexpr uint32_t kDielectricLutEta = 8u;
inline constexpr uint32_t kDielectricSliceFloats = 2048u;
inline constexpr uint32_t kDielectricLutFloats = 4096u;
inline constexpr uint32_t kDielectricAvgSliceFloats = 128u;
inline constexpr uint32_t kDielectricAvgFloats = 256u;

inline constexpr uint32_t kSheenLtcRes = 32u;
inline constexpr uint32_t kSheenLtcFloats = 4096u;

extern const float kDielectricELutHost[kDielectricLutFloats];
extern const float kDielectricEAvgHost[kDielectricAvgFloats];
extern const float kSheenLtcLutHost[kSheenLtcFloats];

PBRT_HD float ReadP2LutFloat(const float* ptr, uint32_t idx) {
#if defined(__CUDA_ARCH__)
    return __ldg(&ptr[idx]);
#else
    return ptr[idx];
#endif
}

PBRT_HD float LookupDielectricE(const float* lut, float cosTheta, float roughness, float etaRel) {
    const float* src = lut;
#if !defined(__CUDA_ARCH__)
    if (src == nullptr) src = kDielectricELutHost;
#endif
    if (src == nullptr) return 1.0f;

    uint32_t sliceOffset = 0u;
    float uEta = 0.0f;
    if (etaRel >= 1.0f) {
        uEta = Clamp((etaRel - 1.05f) * (1.0f / 1.45f), 0.0f, 1.0f);
    } else {
        sliceOffset = kDielectricSliceFloats;
        uEta = Clamp((etaRel - 0.40f) * (1.0f / 0.55f), 0.0f, 1.0f);
    }
    float uc = Clamp(cosTheta, 0.0f, 1.0f) * static_cast<float>(kDielectricLutCos - 1u);
    float ur = Clamp(roughness, 0.0f, 1.0f) * static_cast<float>(kDielectricLutRough - 1u);
    float ue = uEta * static_cast<float>(kDielectricLutEta - 1u);

    uint32_t c0 = static_cast<uint32_t>(uc);
    uint32_t r0 = static_cast<uint32_t>(ur);
    uint32_t e0 = static_cast<uint32_t>(ue);
    uint32_t c1 = (c0 + 1u < kDielectricLutCos) ? (c0 + 1u) : c0;
    uint32_t r1 = (r0 + 1u < kDielectricLutRough) ? (r0 + 1u) : r0;
    uint32_t e1 = (e0 + 1u < kDielectricLutEta) ? (e0 + 1u) : e0;
    float fc = uc - static_cast<float>(c0);
    float fr = ur - static_cast<float>(r0);
    float fe = ue - static_cast<float>(e0);

    auto at = [&](uint32_t e, uint32_t r, uint32_t c) -> float {
        return ReadP2LutFloat(src,
                              sliceOffset + (e * kDielectricLutRough + r) * kDielectricLutCos + c);
    };
    float v00 = Lerp(fc, at(e0, r0, c0), at(e0, r0, c1));
    float v01 = Lerp(fc, at(e0, r1, c0), at(e0, r1, c1));
    float v10 = Lerp(fc, at(e1, r0, c0), at(e1, r0, c1));
    float v11 = Lerp(fc, at(e1, r1, c0), at(e1, r1, c1));
    return Clamp(Lerp(fe, Lerp(fr, v00, v01), Lerp(fr, v10, v11)), 0.02f, 1.0f);
}

PBRT_HD float LookupDielectricEAvg(const float* lut, float roughness, float etaRel) {
    const float* src = lut;
#if !defined(__CUDA_ARCH__)
    if (src == nullptr) src = kDielectricEAvgHost;
#endif
    if (src == nullptr) return 1.0f;

    uint32_t sliceOffset = 0u;
    float uEta = 0.0f;
    if (etaRel >= 1.0f) {
        uEta = Clamp((etaRel - 1.05f) * (1.0f / 1.45f), 0.0f, 1.0f);
    } else {
        sliceOffset = kDielectricAvgSliceFloats;
        uEta = Clamp((etaRel - 0.40f) * (1.0f / 0.55f), 0.0f, 1.0f);
    }
    float ur = Clamp(roughness, 0.0f, 1.0f) * static_cast<float>(kDielectricLutRough - 1u);
    float ue = uEta * static_cast<float>(kDielectricLutEta - 1u);
    uint32_t r0 = static_cast<uint32_t>(ur);
    uint32_t e0 = static_cast<uint32_t>(ue);
    uint32_t r1 = (r0 + 1u < kDielectricLutRough) ? (r0 + 1u) : r0;
    uint32_t e1 = (e0 + 1u < kDielectricLutEta) ? (e0 + 1u) : e0;
    float fr = ur - static_cast<float>(r0);
    float fe = ue - static_cast<float>(e0);

    auto at = [&](uint32_t e, uint32_t r) -> float {
        return ReadP2LutFloat(src, sliceOffset + e * kDielectricLutRough + r);
    };
    float v0 = Lerp(fr, at(e0, r0), at(e0, r1));
    float v1 = Lerp(fr, at(e1, r0), at(e1, r1));
    return Clamp(Lerp(fe, v0, v1), 0.02f, 1.0f);
}

PBRT_HD Vec3f LookupSheenLtc(const float* lut, float cosTheta, float roughness) {
    const float* src = lut;
#if !defined(__CUDA_ARCH__)
    if (src == nullptr) src = kSheenLtcLutHost;
#endif
    if (src == nullptr) return Vec3f(1.0f, 0.0f, 0.25f);

    float uc = Clamp(cosTheta, 0.0f, 1.0f) * static_cast<float>(kSheenLtcRes - 1u);
    float ur = Clamp((roughness - 0.01f) * (1.0f / 0.99f), 0.0f, 1.0f) *
               static_cast<float>(kSheenLtcRes - 1u);
    uint32_t c0 = static_cast<uint32_t>(uc);
    uint32_t r0 = static_cast<uint32_t>(ur);
    uint32_t c1 = (c0 + 1u < kSheenLtcRes) ? (c0 + 1u) : c0;
    uint32_t r1 = (r0 + 1u < kSheenLtcRes) ? (r0 + 1u) : r0;
    float fc = uc - static_cast<float>(c0);
    float fr = ur - static_cast<float>(r0);

    auto at = [&](uint32_t r, uint32_t c) -> Vec3f {
        uint32_t b = (r * kSheenLtcRes + c) * 4u;
        return Vec3f(ReadP2LutFloat(src, b + 0u), ReadP2LutFloat(src, b + 1u),
                     ReadP2LutFloat(src, b + 2u));
    };
    Vec3f v0 = Lerp(fc, at(r0, c0), at(r0, c1));
    Vec3f v1 = Lerp(fc, at(r1, c0), at(r1, c1));
    return Lerp(fr, v0, v1);
}

} // namespace pbrt
