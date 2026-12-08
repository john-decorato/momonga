#pragma once

#include "core/math.cuh"

#include <cstdint>

namespace pbrt {

enum class PixelFilterType : uint8_t {
    kBox = 0,
    kGaussian = 1,
    kMitchell = 2,
    kBlackmanHarris = 3,
};

#define PBRT_MITCHELL_ICDF_INIT                                                                    \
    {                                                                                              \
        -1.000000f, -0.433838f, -0.389404f, -0.357666f, -0.332275f, -0.309814f, -0.290283f,        \
        -0.272705f, -0.256592f, -0.240967f, -0.226807f, -0.213135f, -0.199951f, -0.187256f,        \
        -0.175537f, -0.163818f, -0.152588f, -0.141357f, -0.130615f, -0.120361f, -0.110107f,        \
        -0.099854f, -0.089600f, -0.079834f, -0.070068f, -0.060791f, -0.051025f, -0.041748f,        \
        -0.032471f, -0.023193f, -0.013916f, -0.004639f, 0.004639f,  0.013916f,  0.023193f,         \
        0.032471f,  0.041748f,  0.051025f,  0.060791f,  0.070068f,  0.079834f,  0.089600f,         \
        0.099854f,  0.110107f,  0.120361f,  0.130615f,  0.141357f,  0.152588f,  0.163818f,         \
        0.175537f,  0.187256f,  0.199951f,  0.213135f,  0.226807f,  0.240967f,  0.256592f,         \
        0.272705f,  0.290283f,  0.309814f,  0.332275f,  0.357666f,  0.389404f,  0.433838f,         \
        1.000000f}

#define PBRT_BH_ICDF_INIT                                                                          \
    {                                                                                              \
        -1.000000f, -0.584229f, -0.511475f, -0.463135f, -0.426025f, -0.394775f, -0.367920f,        \
        -0.343994f, -0.322021f, -0.302002f, -0.282959f, -0.265381f, -0.248779f, -0.232666f,        \
        -0.217529f, -0.202881f, -0.188721f, -0.175049f, -0.161377f, -0.148193f, -0.135498f,        \
        -0.123291f, -0.110596f, -0.098389f, -0.086670f, -0.074951f, -0.063232f, -0.051514f,        \
        -0.039795f, -0.028564f, -0.017334f, -0.005615f, 0.005615f,  0.017334f,  0.028564f,         \
        0.039795f,  0.051514f,  0.063232f,  0.074951f,  0.086670f,  0.098389f,  0.110596f,         \
        0.123291f,  0.135498f,  0.148193f,  0.161377f,  0.175049f,  0.188721f,  0.202881f,         \
        0.217529f,  0.232666f,  0.248779f,  0.265381f,  0.282959f,  0.302002f,  0.322021f,         \
        0.343994f,  0.367920f,  0.394775f,  0.426025f,  0.463135f,  0.511475f,  0.584229f,         \
        1.000000f}

#if defined(__CUDACC__)
static __device__ __constant__ float kMitchellIcdfDevice[64] = PBRT_MITCHELL_ICDF_INIT;
static __device__ __constant__ float kBlackmanHarrisIcdfDevice[64] = PBRT_BH_ICDF_INIT;
#endif
inline constexpr float kMitchellIcdfHost[64] = PBRT_MITCHELL_ICDF_INIT;
inline constexpr float kBlackmanHarrisIcdfHost[64] = PBRT_BH_ICDF_INIT;

#undef PBRT_MITCHELL_ICDF_INIT
#undef PBRT_BH_ICDF_INIT

PBRT_HD float LookupFilterIcdf(const float* table, float u) {
    float fu = Clamp(u, 0.0f, 1.0f) * 63.0f;
    int i0 = static_cast<int>(floorf(fu));
    int i1 = (i0 < 63) ? (i0 + 1) : 63;
    float t = fu - static_cast<float>(i0);
    return table[i0] + (table[i1] - table[i0]) * t;
}

PBRT_HD Vec2f SamplePixelFilter(PixelFilterType type, float radius, const Vec2f& u) {
    if (type == PixelFilterType::kBox || radius <= 0.0f) {
        return {u.x - 0.5f, u.y - 0.5f};
    }
    if (type == PixelFilterType::kGaussian) {
        // Importance sample truncated Gaussian via Box-Muller clamped to [-radius, radius]
        float sigma = fmaxf(0.25f, radius * 0.45f);
        float expMax = expf(-0.5f * (radius * radius) / (sigma * sigma));
        float r2 = -2.0f * sigma * sigma * logf(fmaxf(1e-6f, 1.0f - u.x * (1.0f - expMax)));
        float r = fminf(radius, sqrtf(fmaxf(0.0f, r2)));
        float phi = 2.0f * kPi * u.y;
        return {r * cosf(phi), r * sinf(phi)};
    }
#if defined(__CUDA_ARCH__)
    const float* tbl =
        (type == PixelFilterType::kMitchell) ? kMitchellIcdfDevice : kBlackmanHarrisIcdfDevice;
#else
    const float* tbl =
        (type == PixelFilterType::kMitchell) ? kMitchellIcdfHost : kBlackmanHarrisIcdfHost;
#endif
    return {radius * LookupFilterIcdf(tbl, u.x), radius * LookupFilterIcdf(tbl, u.y)};
}

} // namespace pbrt
