#pragma once

#include "core/math.cuh"

#include <cstdint>

namespace pbrt {

inline constexpr float kLambdaMin = 380.0f;
inline constexpr float kLambdaMax = 720.0f;
inline constexpr float kLambdaSpan = 340.0f;

// Wyman, Sloan, Shirley (2013) CIE 1931 illuminant-E integrals over [380, 720] nm
// scaled to D65 white point (0.95047, 1.00000, 1.08883) so flat white 1.0 -> linear RGB (1, 1, 1)
inline constexpr float kCieNormX = kLambdaSpan / 112.27017f;
inline constexpr float kCieNormY = kLambdaSpan / 106.93597f;
inline constexpr float kCieNormZ = kLambdaSpan / 98.09272f;

struct SampledWavelengths {
    float lambda[4];
    float pdf[4];
};

PBRT_HD float EvalWymanGaussian(float x, float mu, float sigma1, float sigma2) {
    float t = (x - mu) * ((x < mu) ? sigma1 : sigma2);
    return expf(-0.5f * t * t);
}

// Wyman et al. (2013) Simple Analytic Approximations to the CIE XYZ Color Matching Functions
PBRT_HD Vec3f EvalCieXYZ(float lambdaNm) {
    float x = 1.056f * EvalWymanGaussian(lambdaNm, 599.8f, 0.0264f, 0.0323f) +
              0.362f * EvalWymanGaussian(lambdaNm, 442.0f, 0.0624f, 0.0374f) -
              0.065f * EvalWymanGaussian(lambdaNm, 501.1f, 0.0490f, 0.0382f);
    float y = 0.821f * EvalWymanGaussian(lambdaNm, 568.8f, 0.0213f, 0.0247f) +
              0.286f * EvalWymanGaussian(lambdaNm, 530.9f, 0.0613f, 0.0322f);
    float z = 1.217f * EvalWymanGaussian(lambdaNm, 437.0f, 0.0845f, 0.0278f) +
              0.681f * EvalWymanGaussian(lambdaNm, 459.0f, 0.0385f, 0.0725f);
    return Vec3f(fmaxf(0.0f, x), fmaxf(0.0f, y), fmaxf(0.0f, z));
}

PBRT_HD Vec3f XYZToLinearRGB(const Vec3f& xyz) {
    return Vec3f(3.240479f * xyz.x - 1.537150f * xyz.y - 0.498535f * xyz.z,
                 -0.969256f * xyz.x + 1.875991f * xyz.y + 0.041556f * xyz.z,
                 0.055648f * xyz.x - 0.204043f * xyz.y + 1.057311f * xyz.z);
}

PBRT_HD SampledWavelengths SampleHeroWavelengths(float u) {
    SampledWavelengths sw{};
    float uc = Clamp(u, 0.0f, 0.999999f);
    for (int i = 0; i < 4; ++i) {
        float ui = uc + static_cast<float>(i) * 0.25f;
        if (ui >= 1.0f) ui -= 1.0f;
        sw.lambda[i] = kLambdaMin + ui * kLambdaSpan;
        sw.pdf[i] = 1.0f / kLambdaSpan;
    }
    return sw;
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    float
    EvalRgbSpectrum(const Vec3f& rgb, float lambdaNm) {
    float lr = (lambdaNm - 622.0f) * (1.0f / 38.0f);
    float lg = (lambdaNm - 533.0f) * (1.0f / 46.0f);
    float lb = (lambdaNm - 446.0f) * (1.0f / 36.0f);
    float rW = expf(-0.5f * lr * lr);
    float gW = expf(-0.5f * lg * lg);
    float bW = expf(-0.5f * lb * lb);
    float invSum = 1.0f / fmaxf(1e-8f, rW + gW + bW);
    return (fmaxf(0.0f, rgb.x) * rW + fmaxf(0.0f, rgb.y) * gW + fmaxf(0.0f, rgb.z) * bW) * invSum;
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    Vec3f
    SpectralSampleToLinearRGB(float val, float lambdaNm) {
    if (val <= 0.0f || lambdaNm < kLambdaMin || lambdaNm > kLambdaMax) return Vec3f(0.0f);
    Vec3f cie = EvalCieXYZ(lambdaNm);
    Vec3f xyz(cie.x * (kCieNormX * val), cie.y * (kCieNormY * val), cie.z * (kCieNormZ * val));
    return XYZToLinearRGB(xyz);
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    Vec3f
    SpectralToLinearRGB(const float L[4], const float lambda[4], const float pdf[4]) {
    Vec3f xyz(0.0f);
    for (int i = 0; i < 4; ++i) {
        if (pdf[i] <= 0.0f || lambda[i] < kLambdaMin || lambda[i] > kLambdaMax) continue;
        Vec3f cie = EvalCieXYZ(lambda[i]);
        float w = L[i] / (pdf[i] * kLambdaSpan);
        xyz.x += cie.x * (kCieNormX * w);
        xyz.y += cie.y * (kCieNormY * w);
        xyz.z += cie.z * (kCieNormZ * w);
    }
    xyz *= 0.25f;
    return XYZToLinearRGB(xyz);
}

// Fraunhofer lines calibrated in micrometers:
// lambda_d = 0.58756 um, lambda_F = 0.48613 um, lambda_C = 0.65627 um
// -> (1/lambda_F^2 - 1/lambda_C^2) = 1.909641f
PBRT_HD float CauchyIOR(float etaD, float abbeVd, float lambdaNm) {
    if (abbeVd <= 0.0f || etaD <= 1.0f) return etaD;
    float lamUm = Clamp(lambdaNm * 0.001f, 0.35f, 0.78f);
    float b = (etaD - 1.0f) / (abbeVd * 1.909641f);
    constexpr float kInvLamD2 = 1.0f / (0.58756f * 0.58756f);
    float eta = etaD + b * (1.0f / (lamUm * lamUm) - kInvLamD2);
    return fmaxf(1.01f, eta);
}

// Single-wavelength Airy thin-film reflectance modulation at lambdaNm
#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    float
    EvalThinFilmSpectral(float cosThetaI, float eta1, float eta2, float eta3, float thicknessNm,
                         float lambdaNm) {
    if (thicknessNm <= 1.0f) return 1.0f;
    float sin2I = fmaxf(0.0f, 1.0f - cosThetaI * cosThetaI);
    float sin2T = (eta1 * eta1 / fmaxf(1e-4f, eta2 * eta2)) * sin2I;
    if (sin2T >= 1.0f) return 1.0f;
    float cosTheta2 = sqrtf(1.0f - sin2T);

    float opd = 2.0f * eta2 * thicknessNm * cosTheta2;
    float dphi = 2.0f * kPi * opd / fmaxf(300.0f, lambdaNm);
    if (eta2 > eta1) dphi += kPi;
    if (eta3 < eta2) dphi += kPi;

    float r12 = fabsf((eta1 - eta2) / fmaxf(1e-4f, eta1 + eta2));
    float r23 = fabsf((eta2 - eta3) / fmaxf(1e-4f, eta2 + eta3));
    float R12 = r12 * r12;
    float R23 = r23 * r23;
    float num = R12 + R23 + 2.0f * r12 * r23 * cosf(dphi);
    float den = 1.0f + R12 * R23 + 2.0f * r12 * r23 * cosf(dphi);
    float refl = Clamp(num / fmaxf(1e-6f, den), 0.0f, 1.0f);
    return 0.35f + 1.30f * refl;
}

} // namespace pbrt
