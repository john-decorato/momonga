#pragma once

#include "core/math.cuh"
#include "materials/material.cuh"
#include "materials/medium_stack.cuh"
#include "media/medium.cuh"
#include "scene/scene.hpp"
#include "spectral/spectrum.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace pbrt {

PBRT_HD float4 MakeBeta4(const Vec3f& rgb, float w) {
    return make_float4(rgb.x, rgb.y, rgb.z, w);
}

PBRT_HD Vec3f BetaVec3(float4 v) {
    return Vec3f(v.x, v.y, v.z);
}

PBRT_HD float4 Mul4(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

PBRT_HD float4 Add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

PBRT_HD float4 Scale4(float4 a, float s) {
    return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}

PBRT_HD float4 TerminateSecondary4(float4 v) {
    return make_float4(v.x, 0.0f, 0.0f, 0.0f);
}

PBRT_HD float MaxComponent4(float4 v) {
    return fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
}

PBRT_HD bool IsFinite4(float4 v) {
    return isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w);
}

PBRT_HD float MeanActive4(float4 v, float encodedHeroLambda) {
    if (encodedHeroLambda == 0.0f) {
        return fmaxf(0.0f, Luminance(Vec3f(v.x, v.y, v.z)));
    }
    if (encodedHeroLambda < 0.0f) {
        return fmaxf(0.0f, v.x);
    }
    return 0.25f * (fmaxf(0.0f, v.x) + fmaxf(0.0f, v.y) + fmaxf(0.0f, v.z) + fmaxf(0.0f, v.w));
}

PBRT_HD float4 EvalRgbOrSpd4Sw(const DeviceSceneView& scene, const Vec3f& rgb, int32_t spdId,
                               const SampledWavelengths& sw) {
    if (spdId >= 0 && scene.spectralCurves != nullptr &&
        static_cast<uint32_t>(spdId) < scene.spectralCurveCount) {
        float c0 = fmaxf(0.0f, EvalSpectralCurve(scene.spectralCurves, scene.spectralCurveCount,
                                                 scene.spdSamples, spdId, sw.lambda[0]));
        if (sw.secondaryTerminated) {
            return make_float4(c0, 0.0f, 0.0f, 0.0f);
        }
        float c1 = fmaxf(0.0f, EvalSpectralCurve(scene.spectralCurves, scene.spectralCurveCount,
                                                 scene.spdSamples, spdId, sw.lambda[1]));
        float c2 = fmaxf(0.0f, EvalSpectralCurve(scene.spectralCurves, scene.spectralCurveCount,
                                                 scene.spdSamples, spdId, sw.lambda[2]));
        float c3 = fmaxf(0.0f, EvalSpectralCurve(scene.spectralCurves, scene.spectralCurveCount,
                                                 scene.spdSamples, spdId, sw.lambda[3]));
        return make_float4(c0, c1, c2, c3);
    }
    float4 out = EvalRgbSpectrum4(scene.rgb2specLut, rgb, sw.lambda);
    return sw.secondaryTerminated ? TerminateSecondary4(out) : out;
}

PBRT_HD float4 EvalRgbOrSpd4(const DeviceSceneView& scene, const Vec3f& rgb, int32_t spdId,
                             float encodedHeroLambda) {
    if (encodedHeroLambda == 0.0f) {
        return make_float4(rgb.x, rgb.y, rgb.z, 0.0f);
    }
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(encodedHeroLambda, &sw);
    return EvalRgbOrSpd4Sw(scene, rgb, spdId, sw);
}

PBRT_HD float4 EvalBeerLambertSpectral4(const DeviceSceneView& scene, uint16_t topMatId, float dist,
                                        float encodedHeroLambda) {
    const Vec3f sigma = scene.materials[topMatId].attenuationSigma;
    if (sigma.x <= 0.0f && sigma.y <= 0.0f && sigma.z <= 0.0f) {
        if (encodedHeroLambda == 0.0f) return make_float4(1.0f, 1.0f, 1.0f, 0.0f);
        return (encodedHeroLambda < 0.0f) ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                                          : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    }
    if (encodedHeroLambda == 0.0f) {
        return make_float4(expf(-sigma.x * dist), expf(-sigma.y * dist), expf(-sigma.z * dist),
                           0.0f);
    }
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(encodedHeroLambda, &sw);
    float4 s4 = EvalRgbSpectrum4(scene.rgb2specLut, sigma, sw.lambda);
    float t0 = expf(-fmaxf(0.0f, s4.x) * dist);
    if (sw.secondaryTerminated) {
        return make_float4(t0, 0.0f, 0.0f, 0.0f);
    }
    return make_float4(t0, expf(-fmaxf(0.0f, s4.y) * dist), expf(-fmaxf(0.0f, s4.z) * dist),
                       expf(-fmaxf(0.0f, s4.w) * dist));
}

PBRT_D_NOINLINE float4 EvalBlackbody4(float tempK, float encodedHeroLambda) {
    if (tempK < 600.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (encodedHeroLambda == 0.0f) {
        Vec3f bb = BlackbodyRGB(tempK);
        return make_float4(bb.x, bb.y, bb.z, 0.0f);
    }
    float T = Clamp(tempK, 600.0f, 12000.0f);
    float tNorm = T * (1.0f / 2800.0f);
    float radScale = tNorm * tNorm * tNorm * tNorm;
    float cieLum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        float lam = 422.5f + 85.0f * static_cast<float>(i);
        cieLum += EvalBlackbodyNormalized(T, lam) * EvalCieXYZ(lam).y;
    }
    float norm = radScale / fmaxf(1e-6f, 0.25f * kCieNormY * cieLum);

    SampledWavelengths sw = ReconstructHeroWavelengths(encodedHeroLambda);
    float e0 = EvalBlackbodyNormalized(T, sw.lambda[0]) * norm;
    if (sw.secondaryTerminated) {
        return make_float4(e0, 0.0f, 0.0f, 0.0f);
    }
    return make_float4(e0, EvalBlackbodyNormalized(T, sw.lambda[1]) * norm,
                       EvalBlackbodyNormalized(T, sw.lambda[2]) * norm,
                       EvalBlackbodyNormalized(T, sw.lambda[3]) * norm);
}

PBRT_D_NOINLINE void EvalMediumSpectralParams4(const DeviceSceneView& scene, const GpuMedium& med,
                                               float encodedHeroLambda, float4* outSigmaA4,
                                               float4* outSigmaS4, float4* outSigmaT4) {
    if (encodedHeroLambda == 0.0f) {
        *outSigmaA4 = make_float4(med.sigmaA.x, med.sigmaA.y, med.sigmaA.z, 0.0f);
        *outSigmaS4 = make_float4(med.sigmaS.x, med.sigmaS.y, med.sigmaS.z, 0.0f);
        *outSigmaT4 = Add4(*outSigmaA4, *outSigmaS4);
        return;
    }
    SampledWavelengths sw = ReconstructHeroWavelengths(encodedHeroLambda);
    *outSigmaA4 = EvalRgbOrSpd4Sw(scene, med.sigmaA, med.sigmaASpdId, sw);
    *outSigmaS4 = EvalRgbOrSpd4Sw(scene, med.sigmaS, -1, sw);
    *outSigmaT4 = Add4(*outSigmaA4, *outSigmaS4);
}

PBRT_D_NOINLINE float4 EvaluateMediaTransmittance4(const DeviceSceneView& scene,
                                                   const Ray& shadowRay, uint32_t seed,
                                                   float encodedHeroLambda) {
    if (encodedHeroLambda == 0.0f) {
        Vec3f tr = EvaluateMediaTransmittance(scene.media, scene.mediumCount, scene.volumeTextures,
                                              scene.volumeMajorants, shadowRay, seed);
        return make_float4(tr.x, tr.y, tr.z, 0.0f);
    }
    if (scene.media == nullptr || scene.mediumCount == 0u) {
        return (encodedHeroLambda < 0.0f) ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                                          : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    }

    SampledWavelengths sw = ReconstructHeroWavelengths(encodedHeroLambda);
    float4 tr = sw.secondaryTerminated ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                                       : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    uint32_t rng = seed ^ 0xA511E9B3u;

    for (uint32_t m = 0u; m < scene.mediumCount; ++m) {
        const GpuMedium& med = scene.media[m];
        float t0 = 0.0f;
        float t1 = 0.0f;
        if (!IntersectMediumAABB(shadowRay.o, shadowRay.d, shadowRay.tMax, med, &t0, &t1)) {
            continue;
        }
        float4 sA4 = EvalRgbOrSpd4Sw(scene, med.sigmaA, med.sigmaASpdId, sw);
        float4 sS4 = EvalRgbOrSpd4Sw(scene, med.sigmaS, -1, sw);
        float4 baseSigmaT4 = Add4(sA4, sS4);

        if (static_cast<MediumType>(med.type) == MediumType::kHomogeneous) {
            float dist = t1 - t0;
            tr.x *= expf(-fmaxf(0.0f, baseSigmaT4.x) * dist);
            if (!sw.secondaryTerminated) {
                tr.y *= expf(-fmaxf(0.0f, baseSigmaT4.y) * dist);
                tr.z *= expf(-fmaxf(0.0f, baseSigmaT4.z) * dist);
                tr.w *= expf(-fmaxf(0.0f, baseSigmaT4.w) * dist);
            }
        } else {
            float rgbMaxSig = fmaxf(1e-6f, MaxComponent(med.sigmaA + med.sigmaS));
            float ratioScale = fmaxf(1.0f, MaxComponent4(baseSigmaT4) / rgbMaxSig);
            float t = t0;
            uint32_t steps = 0u;
            while (t < t1 - 1e-5f && steps < 128u) {
                ++steps;
                float muCell = 0.0f;
                float tCellEnd = t1;
                LookupMacroCellDDA(shadowRay.o, shadowRay.d, t, t1, med, scene.volumeMajorants,
                                   &muCell, &tCellEnd);
                muCell *= ratioScale;
                if (muCell <= 1e-6f) {
                    t = tCellEnd;
                    continue;
                }
                float dt = -logf(fmaxf(1e-7f, 1.0f - MediumRand01(rng))) / muCell;
                if (t + dt >= tCellEnd) {
                    t = tCellEnd;
                    continue;
                }
                t += dt;
                Vec3f uvw = WorldToVolumeUVW(shadowRay.o + t * shadowRay.d, med);
                float rho =
                    SampleVolTex3D(scene.volumeTextures, med.densityTexId, uvw) * med.densityScale;
                float invMu = 1.0f / muCell;
                tr.x *= fmaxf(0.0f, 1.0f - baseSigmaT4.x * rho * invMu);
                if (!sw.secondaryTerminated) {
                    tr.y *= fmaxf(0.0f, 1.0f - baseSigmaT4.y * rho * invMu);
                    tr.z *= fmaxf(0.0f, 1.0f - baseSigmaT4.z * rho * invMu);
                    tr.w *= fmaxf(0.0f, 1.0f - baseSigmaT4.w * rho * invMu);
                }
                if (MaxComponent4(tr) < 1e-4f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (MaxComponent4(tr) < 1e-4f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    return tr;
}

} // namespace pbrt
