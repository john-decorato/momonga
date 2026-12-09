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

struct FilterSample {
    Vec2f offset;
    float weight;
};

#define PBRT_MITCHELL_ICDF_INIT                                                                    \
    {                                                                                              \
        -1.000000f, -0.602802f, -0.433587f, -0.388042f, -0.355722f, -0.329606f, -0.307209f,        \
        -0.287328f, -0.269277f, -0.252625f, -0.237080f, -0.222433f, -0.208529f, -0.195252f,        \
        -0.182508f, -0.170223f, -0.158335f, -0.146794f, -0.135556f, -0.124585f, -0.113849f,        \
        -0.103319f, -0.092971f, -0.082782f, -0.072731f, -0.062799f, -0.052968f, -0.043223f,        \
        -0.033547f, -0.023923f, -0.014339f, -0.004777f, 0.004777f,  0.014339f,  0.023923f,         \
        0.033547f,  0.043223f,  0.052968f,  0.062799f,  0.072731f,  0.082782f,  0.092971f,         \
        0.103319f,  0.113849f,  0.124585f,  0.135556f,  0.146794f,  0.158335f,  0.170223f,         \
        0.182508f,  0.195252f,  0.208529f,  0.222433f,  0.237080f,  0.252625f,  0.269277f,         \
        0.287328f,  0.307209f,  0.329606f,  0.355722f,  0.388042f,  0.433587f,  0.602802f,         \
        1.000000f}

#define PBRT_BH_ICDF_INIT                                                                          \
    {                                                                                              \
        -1.000000f, -0.583993f, -0.511504f, -0.463320f, -0.425966f, -0.394875f, -0.367905f,        \
        -0.343867f, -0.322024f, -0.301891f, -0.283124f, -0.265474f, -0.248752f, -0.232813f,        \
        -0.217539f, -0.202838f, -0.188631f, -0.174853f, -0.161451f, -0.148376f, -0.135588f,        \
        -0.123051f, -0.110733f, -0.098605f, -0.086642f, -0.074819f, -0.063115f, -0.051509f,        \
        -0.039983f, -0.028516f, -0.017093f, -0.005695f, 0.005695f,  0.017093f,  0.028516f,         \
        0.039983f,  0.051509f,  0.063115f,  0.074819f,  0.086642f,  0.098605f,  0.110733f,         \
        0.123051f,  0.135588f,  0.148376f,  0.161451f,  0.174853f,  0.188631f,  0.202838f,         \
        0.217539f,  0.232813f,  0.248752f,  0.265474f,  0.283124f,  0.301891f,  0.322024f,         \
        0.343867f,  0.367905f,  0.394875f,  0.425966f,  0.463320f,  0.511504f,  0.583993f,         \
        1.000000f}

#if defined(__CUDACC__)
static __device__ __constant__ float kMitchellIcdfDevice[64] = PBRT_MITCHELL_ICDF_INIT;
static __device__ __constant__ float kBlackmanHarrisIcdfDevice[64] = PBRT_BH_ICDF_INIT;
#endif
inline constexpr float kMitchellIcdfHost[64] = PBRT_MITCHELL_ICDF_INIT;
inline constexpr float kBlackmanHarrisIcdfHost[64] = PBRT_BH_ICDF_INIT;

#undef PBRT_MITCHELL_ICDF_INIT
#undef PBRT_BH_ICDF_INIT

// Giles (2010) single-precision erfinvf for host-side Gaussian filter sampling
PBRT_HD float EvalErfInvf(float x) {
#if defined(__CUDA_ARCH__)
    return erfinvf(Clamp(x, -0.999999f, 0.999999f));
#else
    float cx = Clamp(x, -0.999999f, 0.999999f);
    float w = -logf((1.0f - cx) * (1.0f + cx));
    float p = 0.0f;
    if (w < 5.0f) {
        w = w - 2.5f;
        p = 2.81022636e-08f;
        p = 3.43273939e-07f + p * w;
        p = -3.5233877e-06f + p * w;
        p = -4.39150654e-06f + p * w;
        p = 0.00021858087f + p * w;
        p = -0.00125372503f + p * w;
        p = -0.00417768164f + p * w;
        p = 0.246640727f + p * w;
        p = 1.50140941f + p * w;
    } else {
        w = sqrtf(w) - 3.0f;
        p = -0.000200214257f;
        p = 0.000100950558f + p * w;
        p = 0.00134934322f + p * w;
        p = -0.00367342844f + p * w;
        p = 0.00573950773f + p * w;
        p = -0.0076224613f + p * w;
        p = 0.00943887047f + p * w;
        p = 1.00167406f + p * w;
        p = 2.83297682f + p * w;
    }
    return p * cx;
#endif
}

PBRT_HD float EvalMitchell1D(float x, float radius, float B = 1.0f / 3.0f, float C = 1.0f / 3.0f) {
    if (radius <= 0.0f) return 0.0f;
    float ax = fabsf(2.0f * x / radius);
    if (ax >= 2.0f) return 0.0f;
    float k = 0.0f;
    if (ax < 1.0f) {
        k = ((12.0f - 9.0f * B - 6.0f * C) * ax * ax * ax +
             (-18.0f + 12.0f * B + 6.0f * C) * ax * ax + (6.0f - 2.0f * B)) *
            (1.0f / 6.0f);
    } else {
        k = ((-B - 6.0f * C) * ax * ax * ax + (6.0f * B + 30.0f * C) * ax * ax +
             (-12.0f * B - 48.0f * C) * ax + (8.0f * B + 24.0f * C)) *
            (1.0f / 6.0f);
    }
    // Mitchell-Netravali kernel integrates to 1 over [-2, 2], so integral_{-r}^{r} = 1
    return k * (2.0f / radius);
}

PBRT_HD float EvalBlackmanHarris1D(float x, float radius) {
    if (radius <= 0.0f || fabsf(x) >= radius) return 0.0f;
    float t = 0.5f * (x / radius + 1.0f);
    float w = 0.35875f - 0.48829f * cosf(2.0f * kPi * t) + 0.14128f * cosf(4.0f * kPi * t) -
              0.01168f * cosf(6.0f * kPi * t);
    return fmaxf(0.0f, w) / (2.0f * radius * 0.35875f);
}

PBRT_HD float EvalGaussian1D(float x, float radius, float sigma = 0.5f) {
    if (radius <= 0.0f || fabsf(x) >= radius) return 0.0f;
    float s = (sigma > 1e-4f) ? sigma : 0.5f;
    float inv2s2 = 0.5f / (s * s);
    float expR = expf(-radius * radius * inv2s2);
    float num = fmaxf(0.0f, expf(-x * x * inv2s2) - expR);
    constexpr float kSqrt2 = 1.41421356f;
    constexpr float kSqrt2Pi = 2.50662827f;
    float erfMax = erff(radius / (kSqrt2 * s));
    float norm = fmaxf(1e-20f, kSqrt2Pi * s * erfMax - 2.0f * radius * expR);
    return num / norm;
}

PBRT_HD float EvalPixelFilter(PixelFilterType type, const Vec2f& offset, float radius,
                              float sigma = 0.5f, float B = 1.0f / 3.0f, float C = 1.0f / 3.0f) {
    float effR = (radius > 0.0f) ? radius : 0.5f;
    if (type == PixelFilterType::kBox) {
        return (fabsf(offset.x) <= effR && fabsf(offset.y) <= effR) ? (1.0f / (4.0f * effR * effR))
                                                                    : 0.0f;
    }
    if (type == PixelFilterType::kGaussian) {
        return EvalGaussian1D(offset.x, effR, sigma) * EvalGaussian1D(offset.y, effR, sigma);
    }
    if (type == PixelFilterType::kMitchell) {
        return EvalMitchell1D(offset.x, effR, B, C) * EvalMitchell1D(offset.y, effR, B, C);
    }
    return EvalBlackmanHarris1D(offset.x, effR) * EvalBlackmanHarris1D(offset.y, effR);
}

PBRT_HD float LookupFilterIcdf(const float* table, float u) {
    float fu = Clamp(u, 0.0f, 1.0f) * 63.0f;
    int i0 = static_cast<int>(floorf(fu));
    if (i0 >= 63) i0 = 62;
    int i1 = i0 + 1;
    float t = fu - static_cast<float>(i0);
    return table[i0] + (table[i1] - table[i0]) * t;
}

PBRT_HD float LookupFilterIcdfWithPdf(const float* table, float radius, float u, float* outPdf) {
    float fu = Clamp(u, 0.0f, 1.0f) * 63.0f;
    int i0 = static_cast<int>(floorf(fu));
    if (i0 >= 63) i0 = 62;
    int i1 = i0 + 1;
    float t = fu - static_cast<float>(i0);
    float dx = fmaxf(1e-6f, table[i1] - table[i0]);
    if (outPdf != nullptr) {
        *outPdf = 1.0f / (63.0f * radius * dx);
    }
    return radius * (table[i0] + dx * t);
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    FilterSample
    SamplePixelFilterWeighted(PixelFilterType type, float radius, float sigma, float B, float C,
                              const Vec2f& u) {
    if (type == PixelFilterType::kBox) {
        float effR = (radius > 0.0f) ? radius : 0.5f;
        return {{(2.0f * u.x - 1.0f) * effR, (2.0f * u.y - 1.0f) * effR}, 1.0f};
    }
    float effR = (radius > 0.0f) ? radius : 1.5f;
    if (type == PixelFilterType::kGaussian) {
        // Separable truncated Gaussian importance sampling + exact edge-zeroed filter weight
        float s = (sigma > 1e-4f) ? sigma : 0.5f;
        constexpr float kSqrt2 = 1.41421356f;
        constexpr float kSqrt2Pi = 2.50662827f;
        float erfMax = erff(effR / (kSqrt2 * s));
        float sx = Clamp((2.0f * u.x - 1.0f) * erfMax, -0.999999f, 0.999999f);
        float sy = Clamp((2.0f * u.y - 1.0f) * erfMax, -0.999999f, 0.999999f);
        float ox = Clamp(kSqrt2 * s * EvalErfInvf(sx), -effR, effR);
        float oy = Clamp(kSqrt2 * s * EvalErfInvf(sy), -effR, effR);
        float inv2s2 = 0.5f / (s * s);
        float expR = expf(-effR * effR * inv2s2);
        float gaussInt = kSqrt2Pi * s * erfMax;
        float norm = fmaxf(1e-20f, gaussInt - 2.0f * effR * expR);
        float expX = expf(-ox * ox * inv2s2);
        float expY = expf(-oy * oy * inv2s2);
        float wx =
            (expX > expR && expX > 1e-30f) ? ((gaussInt / norm) * (1.0f - expR / expX)) : 0.0f;
        float wy =
            (expY > expR && expY > 1e-30f) ? ((gaussInt / norm) * (1.0f - expR / expY)) : 0.0f;
        return {{ox, oy}, wx * wy};
    }
#if defined(__CUDA_ARCH__)
    const float* tbl =
        (type == PixelFilterType::kMitchell) ? kMitchellIcdfDevice : kBlackmanHarrisIcdfDevice;
#else
    const float* tbl =
        (type == PixelFilterType::kMitchell) ? kMitchellIcdfHost : kBlackmanHarrisIcdfHost;
#endif
    float pdfX = 1.0f;
    float pdfY = 1.0f;
    float ox = LookupFilterIcdfWithPdf(tbl, effR, u.x, &pdfX);
    float oy = LookupFilterIcdfWithPdf(tbl, effR, u.y, &pdfY);
    if (type == PixelFilterType::kMitchell) {
        float wx = EvalMitchell1D(ox, effR, B, C) / fmaxf(1e-6f, pdfX);
        float wy = EvalMitchell1D(oy, effR, B, C) / fmaxf(1e-6f, pdfY);
        return {{ox, oy}, wx * wy};
    }
    float wx = EvalBlackmanHarris1D(ox, effR) / fmaxf(1e-6f, pdfX);
    float wy = EvalBlackmanHarris1D(oy, effR) / fmaxf(1e-6f, pdfY);
    return {{ox, oy}, wx * wy};
}

PBRT_HD Vec2f SamplePixelFilter(PixelFilterType type, float radius, const Vec2f& u) {
    return SamplePixelFilterWeighted(type, radius, 0.5f, 1.0f / 3.0f, 1.0f / 3.0f, u).offset;
}

} // namespace pbrt
