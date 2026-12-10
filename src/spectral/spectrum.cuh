#pragma once

#include "core/math.cuh"
#include "spectral/rgb2spec_lut.cuh"

#include <cuda_runtime.h>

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

// Normalized sech^2(0.0072 * (lambda - 538)) visible-wavelength importance sampling on [380, 720]
inline constexpr float kVisIsoK = 0.0072f;
inline constexpr float kVisIsoMu = 538.0f;

enum class SpectralCurveType : uint32_t {
    kTabulated = 0u,
    kBlackbody = 1u,
    kSellmeier = 2u,
};

struct alignas(16) GpuSpectralCurve {
    uint32_t type = 0u;
    uint32_t offset = 0u;
    uint32_t count = 0u;
    float param0 = 0.0f;
};
static_assert(sizeof(GpuSpectralCurve) == 16, "GpuSpectralCurve must be 16 bytes");
static_assert(alignof(GpuSpectralCurve) == 16, "GpuSpectralCurve must be 16-byte aligned");

struct alignas(16) GpuMaterialSpectral {
    int32_t albedoSpdId = -1;
    int32_t etaSpdId = -1;
    int32_t kSpdId = -1;
    int32_t sellmeierSpdId = -1;
};
static_assert(sizeof(GpuMaterialSpectral) == 16, "GpuMaterialSpectral must be 16 bytes");
static_assert(alignof(GpuMaterialSpectral) == 16, "GpuMaterialSpectral must be 16-byte aligned");

struct SampledWavelengths {
    float lambda[4];
    float pdf[4];
    bool secondaryTerminated = false;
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

PBRT_HD void VisibleWavelengthBounds(float* tanhMinOut, float* spanOut) {
    // tanhf(-0.0072f * 158.0f) = tanhf(-1.1376f) = -0.8136094f
    // tanhf(+0.0072f * 182.0f) = tanhf(+1.3104f) = +0.8643771f
    constexpr float kTanhMin = -0.8136094f;
    constexpr float kTanhMax = 0.8643771f;
    *tanhMinOut = kTanhMin;
    *spanOut = kTanhMax - kTanhMin;
}

PBRT_HD float SampleVisibleWavelength(float u) {
    float tanhMin = 0.0f;
    float span = 1.0f;
    VisibleWavelengthBounds(&tanhMin, &span);
    float uc = Clamp(u, 1e-6f, 0.999999f);
    float t = Clamp(tanhMin + uc * span, -0.9999f, 0.9999f);
    float lam = kVisIsoMu + atanhf(t) * (1.0f / kVisIsoK);
    return Clamp(lam, kLambdaMin, kLambdaMax);
}

PBRT_HD float VisibleWavelengthPdf(float lambdaNm) {
    if (lambdaNm < kLambdaMin || lambdaNm > kLambdaMax) return 0.0f;
    float tanhMin = 0.0f;
    float span = 1.0f;
    VisibleWavelengthBounds(&tanhMin, &span);
    float ch = coshf(kVisIsoK * (lambdaNm - kVisIsoMu));
    return (kVisIsoK / span) / (ch * ch);
}

PBRT_HD float VisibleWavelengthCdf(float lambdaNm) {
    float tanhMin = 0.0f;
    float span = 1.0f;
    VisibleWavelengthBounds(&tanhMin, &span);
    float lc = Clamp(lambdaNm, kLambdaMin, kLambdaMax);
    float th = tanhf(kVisIsoK * (lc - kVisIsoMu));
    return Clamp((th - tanhMin) / span, 0.0f, 0.999999f);
}

PBRT_HD SampledWavelengths SampleHeroWavelengths(float u) {
    SampledWavelengths sw{};
    float uc = Clamp(u, 0.0f, 0.999999f);
    for (int i = 0; i < 4; ++i) {
        float ui = uc + static_cast<float>(i) * 0.25f;
        if (ui >= 1.0f) ui -= 1.0f;
        sw.lambda[i] = SampleVisibleWavelength(ui);
        sw.pdf[i] = VisibleWavelengthPdf(sw.lambda[i]);
    }
    sw.secondaryTerminated = false;
    return sw;
}

PBRT_HD void ReconstructHeroWavelengths(float encodedHeroLambda, SampledWavelengths* swOut) {
    SampledWavelengths sw{};
    bool terminated = (encodedHeroLambda < 0.0f);
    float lam0 = Clamp(fabsf(encodedHeroLambda), kLambdaMin, kLambdaMax);
    float u0 = VisibleWavelengthCdf(lam0);
    sw = SampleHeroWavelengths(u0);
    sw.lambda[0] = lam0;
    sw.pdf[0] = VisibleWavelengthPdf(lam0);
    if (terminated) {
        sw.secondaryTerminated = true;
        sw.pdf[0] *= 0.25f;
        sw.pdf[1] = 0.0f;
        sw.pdf[2] = 0.0f;
        sw.pdf[3] = 0.0f;
    }
    *swOut = sw;
}

PBRT_HD SampledWavelengths ReconstructHeroWavelengths(float encodedHeroLambda) {
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(encodedHeroLambda, &sw);
    return sw;
}

PBRT_HD float EvalSigmoidPoly(const Vec3f& c, float lambdaNm) {
    float u = Clamp((lambdaNm - kLambdaMin) * (1.0f / kLambdaSpan), 0.0f, 1.0f);
    float x = fmaf(fmaf(c.x, u, c.y), u, c.z);
    return 0.5f + 0.5f * x / sqrtf(x * x + 1.0f);
}

PBRT_HD float EvalFallbackGaussianRgbSpectrum(const Vec3f& rgb, float lambdaNm) {
    float lr = (lambdaNm - 622.0f) * (1.0f / 38.0f);
    float lg = (lambdaNm - 533.0f) * (1.0f / 46.0f);
    float lb = (lambdaNm - 446.0f) * (1.0f / 36.0f);
    float rW = expf(-0.5f * lr * lr);
    float gW = expf(-0.5f * lg * lg);
    float bW = expf(-0.5f * lb * lb);
    float invSum = 1.0f / fmaxf(1e-8f, rW + gW + bW);
    return (fmaxf(0.0f, rgb.x) * rW + fmaxf(0.0f, rgb.y) * gW + fmaxf(0.0f, rgb.z) * bW) * invSum;
}

PBRT_HD float ReadRgb2SpecFloat(const float* src, uint32_t idx) {
#if defined(__CUDA_ARCH__)
    return __ldg(&src[idx]);
#else
    return src[idx];
#endif
}

PBRT_HD bool LookupRgb2SpecCoeffs(const float* lut, const Vec3f& rgbIn, Vec3f* outCoeffs,
                                  float* outScale) {
    Vec3f rgb(fmaxf(0.0f, rgbIn.x), fmaxf(0.0f, rgbIn.y), fmaxf(0.0f, rgbIn.z));
    float b = fmaxf(rgb.x, fmaxf(rgb.y, rgb.z));
    if (b <= 0.0f) {
        *outCoeffs = Vec3f(0.0f);
        *outScale = 0.0f;
        return true;
    }
    if (fabsf(rgb.x - rgb.y) <= 1e-6f * b && fabsf(rgb.y - rgb.z) <= 1e-6f * b) {
        // Exact flat neutral SPD preserves energy conservation for grays and unity white
        *outCoeffs = Vec3f(0.0f, 0.0f, 0.0f);
        *outScale = 2.0f * b;
        return true;
    }

    const float* src = lut;
#if !defined(__CUDA_ARCH__)
    if (src == nullptr) src = kRgb2SpecLutHost;
#endif
    if (src == nullptr) {
        *outCoeffs = Vec3f(0.0f);
        *outScale = 0.0f;
        return false;
    }

    uint32_t maxCh = 0u;
    if (rgb.y > rgb.x && rgb.y >= rgb.z) maxCh = 1u;
    if (rgb.z > rgb.x && rgb.z > rgb.y) maxCh = 2u;

    const float vals[3] = {rgb.x, rgb.y, rgb.z};
    float rx = vals[(maxCh + 1u) % 3u] / b;
    float ry = vals[(maxCh + 2u) % 3u] / b;
    float tB = Clamp((b - kRgb2SpecBMin) / (kRgb2SpecBMax - kRgb2SpecBMin), 0.0f, 1.0f);
    float z =
        Clamp(0.5f - sinf(asinf(Clamp(1.0f - 2.0f * tB, -1.0f, 1.0f)) * (1.0f / 3.0f)), 0.0f, 1.0f);
    *outScale = (b > kRgb2SpecBMax) ? (b / kRgb2SpecBMax)
                                    : ((b < kRgb2SpecBMin) ? (b / kRgb2SpecBMin) : 1.0f);

    float fxIdx = Clamp(rx, 0.0f, 1.0f) * static_cast<float>(kRgb2SpecRes - 1u);
    float fyIdx = Clamp(ry, 0.0f, 1.0f) * static_cast<float>(kRgb2SpecRes - 1u);
    float fzIdx = Clamp(z, 0.0f, 1.0f) * static_cast<float>(kRgb2SpecRes - 1u);

    uint32_t ix0 = static_cast<uint32_t>(floorf(fxIdx));
    uint32_t iy0 = static_cast<uint32_t>(floorf(fyIdx));
    uint32_t iz0 = static_cast<uint32_t>(floorf(fzIdx));
    if (ix0 >= kRgb2SpecRes - 1u) ix0 = kRgb2SpecRes - 2u;
    if (iy0 >= kRgb2SpecRes - 1u) iy0 = kRgb2SpecRes - 2u;
    if (iz0 >= kRgb2SpecRes - 1u) iz0 = kRgb2SpecRes - 2u;
    float fx = fxIdx - static_cast<float>(ix0);
    float fy = fyIdx - static_cast<float>(iy0);
    float fz = fzIdx - static_cast<float>(iz0);

    Vec3f cSum(0.0f);
    for (uint32_t dx = 0u; dx < 2u; ++dx) {
        float wx = (dx != 0u) ? fx : (1.0f - fx);
        uint32_t ix = ix0 + dx;
        for (uint32_t dy = 0u; dy < 2u; ++dy) {
            float wy = (dy != 0u) ? fy : (1.0f - fy);
            uint32_t iy = iy0 + dy;
            for (uint32_t dz = 0u; dz < 2u; ++dz) {
                float wz = (dz != 0u) ? fz : (1.0f - fz);
                float w = wx * wy * wz;
                uint32_t iz = iz0 + dz;
                uint32_t base =
                    ((((maxCh * kRgb2SpecRes + ix) * kRgb2SpecRes + iy) * kRgb2SpecRes + iz) * 3u);
                cSum.x += w * ReadRgb2SpecFloat(src, base + 0u);
                cSum.y += w * ReadRgb2SpecFloat(src, base + 1u);
                cSum.z += w * ReadRgb2SpecFloat(src, base + 2u);
            }
        }
    }
    *outCoeffs = cSum;
    return true;
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    float
    EvalRgbSpectrum(const Vec3f& rgb, float lambdaNm, const float* lut = nullptr) {
    Vec3f coeffs(0.0f);
    float scale = 0.0f;
    if (LookupRgb2SpecCoeffs(lut, rgb, &coeffs, &scale)) {
        if (scale <= 0.0f) return 0.0f;
        return EvalSigmoidPoly(coeffs, lambdaNm) * scale;
    }
    return EvalFallbackGaussianRgbSpectrum(rgb, lambdaNm);
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    float4
    EvalRgbSpectrum4(const float* lut, const Vec3f& rgb, const float lambda[4]) {
    Vec3f coeffs(0.0f);
    float scale = 0.0f;
    if (LookupRgb2SpecCoeffs(lut, rgb, &coeffs, &scale)) {
        if (scale <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return make_float4(
            EvalSigmoidPoly(coeffs, lambda[0]) * scale, EvalSigmoidPoly(coeffs, lambda[1]) * scale,
            EvalSigmoidPoly(coeffs, lambda[2]) * scale, EvalSigmoidPoly(coeffs, lambda[3]) * scale);
    }
    return make_float4(EvalFallbackGaussianRgbSpectrum(rgb, lambda[0]),
                       EvalFallbackGaussianRgbSpectrum(rgb, lambda[1]),
                       EvalFallbackGaussianRgbSpectrum(rgb, lambda[2]),
                       EvalFallbackGaussianRgbSpectrum(rgb, lambda[3]));
}

// Wien-peak-normalized Planckian blackbody SPD at lambdaNm (returns 1.0 at peak wavelength)
PBRT_HD float EvalBlackbodyNormalized(float tempK, float lambdaNm) {
    if (tempK <= 1.0f || lambdaNm <= 10.0f) return 0.0f;
    // c2 = h*c/k_B = 1.438777e7 nm*K, Wien peak = 2.897772e6 nm*K / T
    constexpr float kC2 = 1.438777e7f;
    float lamPeak = 2.897772e6f / tempK;
    float x = Clamp(kC2 / (lambdaNm * tempK), 0.02f, 50.0f);
    float xPeak = Clamp(kC2 / (lamPeak * tempK), 0.02f, 50.0f);
    float ratioLam = lamPeak / lambdaNm;
    float r5 = ratioLam * ratioLam * ratioLam * ratioLam * ratioLam;
    return fmaxf(0.0f, r5 * ((expf(xPeak) - 1.0f) / fmaxf(1e-20f, expf(x) - 1.0f)));
}

PBRT_HD float SellmeierIOR(float B0, float C0, float B1, float C1, float B2, float C2,
                           float lambdaNm) {
    float lamUm = Clamp(lambdaNm * 0.001f, 0.35f, 0.78f);
    float l2 = lamUm * lamUm;
    auto sellmeierTerm = [&](float B, float C) -> float {
        float d = l2 - C;
        if (fabsf(d) < 1e-4f) {
            d = (d < 0.0f) ? -1e-4f : 1e-4f;
        }
        return (l2 * B) / d;
    };
    float sum = sellmeierTerm(B0, C0) + sellmeierTerm(B1, C1) + sellmeierTerm(B2, C2);
    return sqrtf(fmaxf(1.02f, 1.0f + sum));
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    float
    EvalSpectralCurve(const GpuSpectralCurve* curves, uint32_t curveCount, const float2* samples,
                      int32_t curveId, float lambdaNm) {
    if (curves == nullptr || curveId < 0 || static_cast<uint32_t>(curveId) >= curveCount) {
        return 0.0f;
    }
    const GpuSpectralCurve curve = curves[curveId];
    auto cType = static_cast<SpectralCurveType>(curve.type);
    if (cType == SpectralCurveType::kBlackbody) {
        return EvalBlackbodyNormalized(curve.param0, lambdaNm) *
               ((curve.count > 0u && samples != nullptr) ? samples[curve.offset].x : 1.0f);
    }
    if (cType == SpectralCurveType::kSellmeier) {
        if (samples == nullptr || curve.count < 3u) return 1.5f;
        float2 s0 = samples[curve.offset + 0u];
        float2 s1 = samples[curve.offset + 1u];
        float2 s2 = samples[curve.offset + 2u];
        return SellmeierIOR(s0.x, s0.y, s1.x, s1.y, s2.x, s2.y, lambdaNm);
    }
    if (samples == nullptr || curve.count == 0u) return 0.0f;
    uint32_t n = curve.count;
    uint32_t off = curve.offset;
    if (n == 1u || lambdaNm <= samples[off].x) return samples[off].y;
    if (lambdaNm >= samples[off + n - 1u].x) return samples[off + n - 1u].y;
    uint32_t lo = 0u;
    uint32_t hi = n - 1u;
    while (lo + 1u < hi) {
        uint32_t mid = (lo + hi) >> 1u;
        if (samples[off + mid].x <= lambdaNm) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    float2 p0 = samples[off + lo];
    float2 p1 = samples[off + hi];
    float denom = p1.x - p0.x;
    float t = (denom > 1e-6f) ? ((lambdaNm - p0.x) / denom) : 0.0f;
    return Lerp(t, p0.y, p1.y);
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

PBRT_HD Vec3f SpectralToLinearRGB(const float L[4], const float lambda[4], const float pdf[4]) {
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

PBRT_HD Vec3f SpectralToLinearRGB4(float4 L, float encodedHeroLambda) {
    if (encodedHeroLambda == 0.0f) {
        return Vec3f(L.x, L.y, L.z);
    }
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(encodedHeroLambda, &sw);
    const float vals[4] = {L.x, L.y, L.z, L.w};
    return SpectralToLinearRGB(vals, sw.lambda, sw.pdf);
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

// Exact polarized Airy thin-film interface amplitudes for dielectric film (eta2) between
// incident dielectric medium (eta1) and arbitrary dielectric or complex conductor base (eta3 +
// i*k3).
struct ThinFilmInterfaceAmps {
    float r12s = 0.0f;
    float r12p = 0.0f;
    float r23sRe = 0.0f;
    float r23sIm = 0.0f;
    float r23pRe = 0.0f;
    float r23pIm = 0.0f;
    float opdNm = 0.0f;
    float uncoatedR = 0.0f;
    bool directReturn = false;
};

PBRT_HD ThinFilmInterfaceAmps ComputeThinFilmInterface(float cosTheta1, float eta1, float eta2,
                                                       float eta3, float k3, float thicknessNm) {
    ThinFilmInterfaceAmps out{};
    float c1 = Clamp(fabsf(cosTheta1), 0.0f, 1.0f);
    eta1 = fmaxf(1e-4f, eta1);
    eta2 = fmaxf(1e-4f, eta2);
    eta3 = fmaxf(0.0f, eta3);
    k3 = fmaxf(0.0f, k3);

    float sin2Theta1 = fmaxf(0.0f, 1.0f - c1 * c1);
    float s1Sq = eta1 * eta1 * sin2Theta1;
    float eta3SqMinusK3Sq = eta3 * eta3 - k3 * k3;
    float twoEta3K3 = 2.0f * eta3 * k3;
    float A = eta3SqMinusK3Sq - s1Sq;
    float B = twoEta3K3;
    float M = sqrtf(fmaxf(0.0f, A * A + B * B));
    float a = sqrtf(fmaxf(0.0f, 0.5f * (M + A)));
    float b = sqrtf(fmaxf(0.0f, 0.5f * (M - A)));

    // Zero-thickness limit reduces exactly to uncoated interface 1->3
    if (thicknessNm <= 1e-3f) {
        out.directReturn = true;
        if (fabsf(eta1 - eta3) < 1e-6f && k3 < 1e-6f) {
            out.uncoatedR = 0.0f;
            return out;
        }
        float e1c1 = eta1 * c1;
        float rsNum = (e1c1 - a) * (e1c1 - a) + b * b;
        float rsDen = (e1c1 + a) * (e1c1 + a) + b * b;
        float Rs = (rsDen > 1e-12f) ? (rsNum / rsDen) : 1.0f;

        float rpNumRe = eta3SqMinusK3Sq * c1 - eta1 * a;
        float rpNumIm = twoEta3K3 * c1 - eta1 * b;
        float rpDenRe = eta3SqMinusK3Sq * c1 + eta1 * a;
        float rpDenIm = twoEta3K3 * c1 + eta1 * b;
        float rpDen = rpDenRe * rpDenRe + rpDenIm * rpDenIm;
        float Rp = (rpDen > 1e-12f) ? ((rpNumRe * rpNumRe + rpNumIm * rpNumIm) / rpDen) : 1.0f;
        out.uncoatedR = Clamp(0.5f * (Rs + Rp), 0.0f, 1.0f);
        return out;
    }

    // Interface 1->2 (dielectric eta1 -> dielectric eta2)
    float sin2Theta2 = s1Sq / (eta2 * eta2);
    if (sin2Theta2 >= 1.0f) {
        out.directReturn = true;
        out.uncoatedR = 1.0f;
        return out;
    }
    float c2 = sqrtf(fmaxf(0.0f, 1.0f - sin2Theta2));

    float e1c1 = eta1 * c1;
    float e2c2 = eta2 * c2;
    float e2c1 = eta2 * c1;
    float e1c2 = eta1 * c2;
    out.r12s = (e1c1 + e2c2 > 1e-12f) ? ((e1c1 - e2c2) / (e1c1 + e2c2)) : 0.0f;
    out.r12p = (e2c1 + e1c2 > 1e-12f) ? ((e2c1 - e1c2) / (e2c1 + e1c2)) : 0.0f;

    // Interface 2->3 (dielectric eta2 -> complex eta3 + i*k3)
    float sNumRe = e2c2 - a;
    float sNumIm = -b;
    float sDenRe = e2c2 + a;
    float sDenIm = b;
    float sDenSq = sDenRe * sDenRe + sDenIm * sDenIm;
    if (sDenSq > 1e-12f) {
        float invSDen = 1.0f / sDenSq;
        out.r23sRe = (sNumRe * sDenRe + sNumIm * sDenIm) * invSDen;
        out.r23sIm = (sNumIm * sDenRe - sNumRe * sDenIm) * invSDen;
    }

    float pNumRe = eta3SqMinusK3Sq * c2 - eta2 * a;
    float pNumIm = twoEta3K3 * c2 - eta2 * b;
    float pDenRe = eta3SqMinusK3Sq * c2 + eta2 * a;
    float pDenIm = twoEta3K3 * c2 + eta2 * b;
    float pDenSq = pDenRe * pDenRe + pDenIm * pDenIm;
    if (pDenSq > 1e-12f) {
        float invPDen = 1.0f / pDenSq;
        out.r23pRe = (pNumRe * pDenRe + pNumIm * pDenIm) * invPDen;
        out.r23pIm = (pNumIm * pDenRe - pNumRe * pDenIm) * invPDen;
    }

    out.opdNm = 2.0f * eta2 * thicknessNm * c2;
    out.directReturn = false;
    return out;
}

// Exact monochromatic polarized Airy thin-film reflectance at lambdaNm (inline core)
PBRT_HD float EvalThinFilmAirySpectralImpl(float cosTheta1, float eta1, float eta2, float eta3,
                                           float k3, float thicknessNm, float lambdaNm) {
    ThinFilmInterfaceAmps iface =
        ComputeThinFilmInterface(cosTheta1, eta1, eta2, eta3, k3, thicknessNm);
    if (iface.directReturn) {
        return iface.uncoatedR;
    }

    float delta = 2.0f * kPi * iface.opdNm / fmaxf(1.0f, lambdaNm);
    float cosD = cosf(delta);
    float sinD = sinf(delta);

    auto evalPol = [&](float r12, float r23Re, float r23Im) -> float {
        float zRe = r23Re * cosD - r23Im * sinD;
        float zIm = r23Re * sinD + r23Im * cosD;
        float nRe = r12 + zRe;
        float nIm = zIm;
        float dRe = 1.0f + r12 * zRe;
        float dIm = r12 * zIm;
        float denSq = dRe * dRe + dIm * dIm;
        return (denSq > 1e-12f) ? ((nRe * nRe + nIm * nIm) / denSq) : 1.0f;
    };

    float Rs = evalPol(iface.r12s, iface.r23sRe, iface.r23sIm);
    float Rp = evalPol(iface.r12p, iface.r23pRe, iface.r23pIm);
    return Clamp(0.5f * (Rs + Rp), 0.0f, 1.0f);
}

// Exact monochromatic polarized Airy thin-film reflectance at lambdaNm (noinline boundary)
#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    float
    EvalThinFilmAirySpectral(float cosTheta1, float eta1, float eta2, float eta3, float k3,
                             float thicknessNm, float lambdaNm) {
    return EvalThinFilmAirySpectralImpl(cosTheta1, eta1, eta2, eta3, k3, thicknessNm, lambdaNm);
}

// Single-wavelength dielectric Airy thin-film reflectance at lambdaNm
PBRT_HD float EvalThinFilmSpectral(float cosThetaI, float eta1, float eta2, float eta3,
                                   float thicknessNm, float lambdaNm) {
    return EvalThinFilmAirySpectral(cosThetaI, eta1, eta2, eta3, 0.0f, thicknessNm, lambdaNm);
}

} // namespace pbrt
