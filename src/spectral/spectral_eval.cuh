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

PBRT_HD float4 EvalBeerLambertSpectral4(const DeviceSceneView& scene, uint32_t topMatId, float dist,
                                        float encodedHeroLambda) {
    if (topMatId == kAirMediumEntry || scene.materials == nullptr) {
        if (encodedHeroLambda == 0.0f) return make_float4(1.0f, 1.0f, 1.0f, 0.0f);
        return (encodedHeroLambda < 0.0f) ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                                          : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    }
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
        Vec3f bb = BlackbodyPlanckRGB(tempK);
        return make_float4(bb.x, bb.y, bb.z, 0.0f);
    }
    SampledWavelengths sw = ReconstructHeroWavelengths(encodedHeroLambda);
    float e0 = BlackbodyPlanckSpectral(sw.lambda[0], tempK);
    if (sw.secondaryTerminated) {
        return make_float4(e0, 0.0f, 0.0f, 0.0f);
    }
    return make_float4(e0, BlackbodyPlanckSpectral(sw.lambda[1], tempK),
                       BlackbodyPlanckSpectral(sw.lambda[2], tempK),
                       BlackbodyPlanckSpectral(sw.lambda[3], tempK));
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
                                                   float encodedHeroLambda, float rayTime = 0.0f) {
    if (encodedHeroLambda == 0.0f) {
        Vec3f tr = EvaluateMediaTransmittance(scene.media, scene.mediumCount, scene.volumeRes,
                                              shadowRay, seed, rayTime);
        return make_float4(tr.x, tr.y, tr.z, 0.0f);
    }
    if (scene.media == nullptr || scene.mediumCount == 0u) {
        return (encodedHeroLambda < 0.0f) ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                                          : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    }

    const GpuVolumeResources* vr = scene.volumeRes;
    const bool secTerm = (encodedHeroLambda < 0.0f);
    float4 tr = secTerm ? make_float4(1.0f, 0.0f, 0.0f, 0.0f) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    uint32_t rng = seed ^ 0xA511E9B3u;

    for (uint32_t m = 0u; m < scene.mediumCount; ++m) {
        const GpuMedium& med = scene.media[m];
        if (med.isMeshBounded != 0u) continue;
        float t0 = 0.0f;
        float t1 = 0.0f;
        const GpuMediumTransform* transforms =
            (vr != nullptr && vr->transformCount > 0u) ? vr->transforms : nullptr;
        if (!IntersectMediumAABB(shadowRay.o, shadowRay.d, shadowRay.tMax, med, &t0, &t1,
                                 transforms)) {
            continue;
        }
        float4 sA4, sS4, baseSigmaT4;
        EvalMediumSpectralParams4(scene, med, encodedHeroLambda, &sA4, &sS4, &baseSigmaT4);

        if (static_cast<MediumType>(med.type) == MediumType::kHomogeneous) {
            float dist = t1 - t0;
            tr.x *= SafeMediumExp(fmaxf(0.0f, baseSigmaT4.x), dist);
            if (!secTerm) {
                tr.y *= SafeMediumExp(fmaxf(0.0f, baseSigmaT4.y), dist);
                tr.z *= SafeMediumExp(fmaxf(0.0f, baseSigmaT4.z), dist);
                tr.w *= SafeMediumExp(fmaxf(0.0f, baseSigmaT4.w), dist);
            }
        } else if (vr != nullptr && med.volumeIdx >= 0) {
            float rgbMaxSig = fmaxf(1e-6f, MaxComponent(med.sigmaA + med.sigmaS));
            float ratioScale = fmaxf(1.0f, MaxComponent4(baseSigmaT4) / rgbMaxSig);
            float t = t0;
            uint32_t steps = 0u;
            while (t < t1 - 1e-5f && steps < 16384u) {
                ++steps;
                float2 dda = LookupMacroCellDDA(shadowRay.o, shadowRay.d, t, t1, med, vr);
                float muCell = dda.x * ratioScale;
                float tCellEnd = dda.y;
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
                float4 s =
                    SampleSparseDensityAlbedo(vr, med, shadowRay.o + t * shadowRay.d, rayTime);
                float4 localS = sS4;
                if (s.x != 1.0f || s.y != 1.0f || s.z != 1.0f) {
                    localS = Mul4(
                        sS4, EvalRgbOrSpd4(scene, Vec3f(s.x, s.y, s.z), -1, encodedHeroLambda));
                }
                float invMu = s.w / muCell;
                tr.x *= fmaxf(0.0f, 1.0f - (sA4.x + localS.x) * invMu);
                if (!secTerm) {
                    tr.y *= fmaxf(0.0f, 1.0f - (sA4.y + localS.y) * invMu);
                    tr.z *= fmaxf(0.0f, 1.0f - (sA4.z + localS.z) * invMu);
                    tr.w *= fmaxf(0.0f, 1.0f - (sA4.w + localS.w) * invMu);
                }
                float maxTr = MaxComponent4(tr);
                if (maxTr <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (maxTr < 0.05f) {
                    float q = Clamp(maxTr, 0.05f, 0.95f);
                    if (MediumRand01(rng) >= q) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    tr = Scale4(tr, 1.0f / q);
                }
            }
        }
        if (MaxComponent4(tr) <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    return tr;
}

PBRT_D_NOINLINE float4 EvaluateSingleMediumTransmittance4(const DeviceSceneView& scene,
                                                          uint32_t medIdx, const Ray& segRay,
                                                          uint32_t seed, float encodedHeroLambda,
                                                          float rayTime = 0.0f) {
    const bool secTerm = (encodedHeroLambda < 0.0f);
    float4 one4 = (encodedHeroLambda == 0.0f) ? make_float4(1.0f, 1.0f, 1.0f, 0.0f)
                                              : (secTerm ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                                                         : make_float4(1.0f, 1.0f, 1.0f, 1.0f));
    if (scene.media == nullptr || medIdx >= scene.mediumCount) return one4;
    const GpuMedium& med = scene.media[medIdx];
    const GpuVolumeResources* vr = scene.volumeRes;
    const GpuMediumTransform* transforms =
        (vr != nullptr && vr->transformCount > 0u) ? vr->transforms : nullptr;
    float t0 = 0.0f;
    float t1 = 0.0f;
    if (!IntersectActiveMediumInterval(segRay.o, segRay.d, segRay.tMax, med, true, &t0, &t1,
                                       transforms)) {
        return one4;
    }
    float4 sA4, sS4, baseSigmaT4;
    EvalMediumSpectralParams4(scene, med, encodedHeroLambda, &sA4, &sS4, &baseSigmaT4);
    float4 tr = one4;
    if (static_cast<MediumType>(med.type) == MediumType::kHomogeneous) {
        float dist = t1 - t0;
        tr.x = SafeMediumExp(fmaxf(0.0f, baseSigmaT4.x), dist);
        if (!secTerm) {
            tr.y = SafeMediumExp(fmaxf(0.0f, baseSigmaT4.y), dist);
            tr.z = SafeMediumExp(fmaxf(0.0f, baseSigmaT4.z), dist);
            if (encodedHeroLambda > 0.0f) {
                tr.w = SafeMediumExp(fmaxf(0.0f, baseSigmaT4.w), dist);
            }
        }
        return tr;
    }
    if (vr != nullptr && med.volumeIdx >= 0) {
        uint32_t rng = seed ^ 0xA511E9B3u;
        float rgbMaxSig = fmaxf(1e-6f, MaxComponent(med.sigmaA + med.sigmaS));
        float ratioScale = (encodedHeroLambda != 0.0f)
                               ? fmaxf(1.0f, MaxComponent4(baseSigmaT4) / rgbMaxSig)
                               : 1.0f;
        float t = t0;
        uint32_t steps = 0u;
        while (t < t1 - 1e-5f && steps < 16384u) {
            ++steps;
            float2 dda = LookupMacroCellDDA(segRay.o, segRay.d, t, t1, med, vr);
            float muCell = dda.x * ratioScale;
            float tCellEnd = dda.y;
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
            float4 s = SampleSparseDensityAlbedo(vr, med, segRay.o + t * segRay.d, rayTime);
            float4 localS = sS4;
            if (s.x != 1.0f || s.y != 1.0f || s.z != 1.0f) {
                localS =
                    Mul4(sS4, EvalRgbOrSpd4(scene, Vec3f(s.x, s.y, s.z), -1, encodedHeroLambda));
            }
            float invMu = s.w / muCell;
            tr.x *= fmaxf(0.0f, 1.0f - (sA4.x + localS.x) * invMu);
            if (!secTerm) {
                tr.y *= fmaxf(0.0f, 1.0f - (sA4.y + localS.y) * invMu);
                tr.z *= fmaxf(0.0f, 1.0f - (sA4.z + localS.z) * invMu);
                if (encodedHeroLambda > 0.0f) {
                    tr.w *= fmaxf(0.0f, 1.0f - (sA4.w + localS.w) * invMu);
                }
            }
            float maxTr = MaxComponent4(tr);
            if (maxTr <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (maxTr < 0.05f) {
                float q = Clamp(maxTr, 0.05f, 0.95f);
                if (MediumRand01(rng) >= q) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                tr = Scale4(tr, 1.0f / q);
            }
        }
    }
    return tr;
}

PBRT_D float4 EvalShadowSegmentTransmittance4(const DeviceSceneView& scene, const Ray& segRay,
                                              const MediumStack& curStack, uint32_t seed,
                                              float heroLambda, float rayTime = 0.0f) {
    float4 tr4 = (heroLambda == 0.0f) ? make_float4(1.0f, 1.0f, 1.0f, 0.0f)
                                      : ((heroLambda < 0.0f) ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                                                             : make_float4(1.0f, 1.0f, 1.0f, 1.0f));
    if (scene.mediumCount > 0u) {
        tr4 = Mul4(tr4, EvaluateMediaTransmittance4(scene, segRay, seed, heroLambda, rayTime));
        int32_t stackMedId = ResolveTopMediumId(curStack, scene.materials, scene.materialExt);
        if (stackMedId >= 0 && static_cast<uint32_t>(stackMedId) < scene.mediumCount &&
            scene.media[stackMedId].isMeshBounded != 0u) {
            tr4 = Mul4(tr4, EvaluateSingleMediumTransmittance4(
                                scene, static_cast<uint32_t>(stackMedId), segRay,
                                seed ^ 0x517CC1B7u, heroLambda, rayTime));
        }
    }
    uint32_t topDielId = ResolveTopDielectricMatId(curStack, scene.materials);
    if (topDielId != kAirMediumEntry && segRay.tMax < 1e20f) {
        tr4 = Mul4(tr4, EvalBeerLambertSpectral4(scene, topDielId, segRay.tMax, heroLambda));
    }
    return tr4;
}

} // namespace pbrt
