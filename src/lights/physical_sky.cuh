#pragma once

#include "core/math.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace pbrt {

inline constexpr float kSkyEarthRadiusMeters = 6360000.0f;
inline constexpr float kSkyAtmoRadiusMeters = 6420000.0f;
inline constexpr float kSkyAtmoHeightMeters = 60000.0f;
inline constexpr float kSkyHrMeters = 8000.0f;
inline constexpr float kSkyHmMeters = 1200.0f;
inline constexpr uint32_t kSkyTransLutW = 256u;
inline constexpr uint32_t kSkyTransLutH = 64u;
inline constexpr uint32_t kSkyMsLutRes = 32u;

struct alignas(16) GpuSunDisk {
    Vec3f sunDir{0.0f, 1.0f, 0.0f};
    float cosRadius = 1.0f;
    Vec3f sunRadiance{0.0f};
    float solidAngle = 0.0f;
    float power = 0.0f; // gpu-lint: allow-host-only
    uint32_t pad0 = 0u;
    uint32_t enabled = 0u;
    uint32_t pad = 0u;
};
static_assert(sizeof(GpuSunDisk) == 48, "GpuSunDisk must be 48 bytes");
static_assert(alignof(GpuSunDisk) == 16, "GpuSunDisk must be 16-byte aligned");

struct alignas(16) GpuAerialPerspective {
    const float4* transmittanceLut = nullptr;
    const float4* multiScatterLut = nullptr;
    Vec3f betaR{5.802e-6f, 1.3558e-5f, 3.31e-5f};
    float ozoneScale = 1.0f;
    Vec3f betaM{3.996e-6f, 3.996e-6f, 3.996e-6f};
    float mieScale = 1.6f;
    Vec3f betaMExt{4.40e-6f, 4.40e-6f, 4.40e-6f};
    float mieG = 0.80f;
    Vec3f betaOzone{0.650e-6f, 1.881e-6f, 0.085e-6f};
    float observerAltMeters = 0.0f;
    Vec3f sunDir{0.0f, 1.0f, 0.0f};
    float metersPerUnit = 1.0f;
    Vec3f sunColor{22.0f, 21.0f, 19.5f};
    float skyIntensity = 1.0f;
    uint32_t transW = kSkyTransLutW;
    uint32_t transH = kSkyTransLutH;
    uint32_t msRes = kSkyMsLutRes;
    uint32_t enabled = 0u;
};
static_assert(sizeof(GpuAerialPerspective) == 128, "GpuAerialPerspective must be 128 bytes");
static_assert(alignof(GpuAerialPerspective) == 16, "GpuAerialPerspective must be 16-byte aligned");

PBRT_HD float SunDiskPdf(const GpuSunDisk& disk, const Vec3f& dir) {
    if (disk.enabled == 0u || dir.y < 0.0f || Dot(dir, disk.sunDir) < disk.cosRadius) {
        return 0.0f;
    }
    return 1.0f / fmaxf(disk.solidAngle, 1e-8f);
}

PBRT_HD Vec3f EvalSunDiskRadiance(const GpuSunDisk& disk, const Vec3f& dir) {
    if (disk.enabled == 0u || dir.y < 0.0f) return Vec3f(0.0f);
    float cosAngle = Dot(dir, disk.sunDir);
    if (cosAngle < disk.cosRadius) return Vec3f(0.0f);
    float sin2Max = fmaxf(1e-8f, 1.0f - disk.cosRadius * disk.cosRadius);
    float sin2Angle = fmaxf(0.0f, 1.0f - cosAngle * cosAngle);
    float muDisk = sqrtf(fmaxf(0.0f, 1.0f - sin2Angle / sin2Max));
    float limb = 0.4f + 0.6f * muDisk;
    return disk.sunRadiance * limb;
}

PBRT_HD Vec3f SampleSunDisk(const GpuSunDisk& disk, const Vec2f& u2, float* outPdf) {
    if (disk.enabled == 0u) {
        if (outPdf != nullptr) *outPdf = 0.0f;
        return Vec3f(0.0f, 1.0f, 0.0f);
    }
    float cosTheta = (1.0f - u2.x) + u2.x * disk.cosRadius;
    float sinTheta = sqrtf(fmaxf(0.0f, 1.0f - cosTheta * cosTheta));
    float phi = 2.0f * kPi * u2.y;
    Frame f = Frame::FromZ(disk.sunDir);
    Vec3f wi = Normalize(f.ToWorld(Vec3f(sinTheta * cosf(phi), sinTheta * sinf(phi), cosTheta)));
    if (outPdf != nullptr) {
        *outPdf = (wi.y >= 0.0f) ? (1.0f / fmaxf(disk.solidAngle, 1e-8f)) : 0.0f;
    }
    return wi;
}

PBRT_HD Vec3f BilinearLutRGB(const float4* __restrict__ lut, uint32_t w, uint32_t h, float u,
                             float v) {
    if (lut == nullptr || w < 2u || h < 2u) return Vec3f(0.0f);
    float fx = Clamp(u, 0.0f, 1.0f) * static_cast<float>(w - 1u);
    float fy = Clamp(v, 0.0f, 1.0f) * static_cast<float>(h - 1u);
    uint32_t x0 = static_cast<uint32_t>(fx);
    uint32_t y0 = static_cast<uint32_t>(fy);
    if (x0 >= w - 1u) x0 = w - 2u;
    if (y0 >= h - 1u) y0 = h - 2u;
    float tx = fx - static_cast<float>(x0);
    float ty = fy - static_cast<float>(y0);
    const float4 c00 = lut[y0 * w + x0];
    const float4 c10 = lut[y0 * w + x0 + 1u];
    const float4 c01 = lut[(y0 + 1u) * w + x0];
    const float4 c11 = lut[(y0 + 1u) * w + x0 + 1u];
    float w00 = (1.0f - tx) * (1.0f - ty);
    float w10 = tx * (1.0f - ty);
    float w01 = (1.0f - tx) * ty;
    float w11 = tx * ty;
    return {c00.x * w00 + c10.x * w10 + c01.x * w01 + c11.x * w11,
            c00.y * w00 + c10.y * w10 + c01.y * w01 + c11.y * w11,
            c00.z * w00 + c10.z * w10 + c01.z * w01 + c11.z * w11};
}

PBRT_HD Vec3f SampleTransmittanceLutPtr(const GpuAerialPerspective* __restrict__ apPtr,
                                        float altitudeMeters, float cosZenith) {
    if (apPtr == nullptr || apPtr->transmittanceLut == nullptr || apPtr->transW < 2u ||
        apPtr->transH < 2u) {
        return Vec3f(1.0f);
    }
    float h = Clamp(altitudeMeters, 0.0f, kSkyAtmoHeightMeters);
    float r = kSkyEarthRadiusMeters + h;
    float mu = Clamp(cosZenith, -1.0f, 1.0f);
    float H = sqrtf(fmaxf(0.0f, kSkyAtmoRadiusMeters * kSkyAtmoRadiusMeters -
                                    kSkyEarthRadiusMeters * kSkyEarthRadiusMeters));
    float rho = sqrtf(fmaxf(0.0f, r * r - kSkyEarthRadiusMeters * kSkyEarthRadiusMeters));
    float disc =
        fmaxf(0.0f, r * r * (mu * mu - 1.0f) + kSkyAtmoRadiusMeters * kSkyAtmoRadiusMeters);
    float d = fmaxf(0.0f, -r * mu + sqrtf(disc));
    float dMin = kSkyAtmoRadiusMeters - r;
    float dMax = rho + H;
    float xMu = Clamp((d - dMin) / fmaxf(1e-4f, dMax - dMin), 0.0f, 1.0f);
    float xR = Clamp(rho / fmaxf(1e-4f, H), 0.0f, 1.0f);
    return ClampVec(BilinearLutRGB(apPtr->transmittanceLut, apPtr->transW, apPtr->transH, xMu, xR),
                    0.0f, 1.0f);
}

PBRT_HD Vec3f SampleTransmittanceLut(const GpuAerialPerspective& ap, float altitudeMeters,
                                     float cosZenith) {
    return SampleTransmittanceLutPtr(&ap, altitudeMeters, cosZenith);
}

PBRT_HD Vec3f SampleMultiScatterLutPtr(const GpuAerialPerspective* __restrict__ apPtr,
                                       float altitudeMeters, float cosSunZenith) {
    if (apPtr == nullptr || apPtr->multiScatterLut == nullptr || apPtr->msRes < 2u) {
        return Vec3f(0.0f);
    }
    float u = Clamp(0.5f + 0.5f * cosSunZenith, 0.0f, 1.0f);
    float v = Clamp(altitudeMeters / kSkyAtmoHeightMeters, 0.0f, 1.0f);
    return Max(Vec3f(0.0f),
               BilinearLutRGB(apPtr->multiScatterLut, apPtr->msRes, apPtr->msRes, u, v));
}

PBRT_HD Vec3f SampleMultiScatterLut(const GpuAerialPerspective& ap, float altitudeMeters,
                                    float cosSunZenith) {
    return SampleMultiScatterLutPtr(&ap, altitudeMeters, cosSunZenith);
}

PBRT_HD float SkyRayleighPhase(float mu) {
    return (3.0f / (16.0f * kPi)) * (1.0f + mu * mu);
}

PBRT_HD float SkyMiePhase(float mu, float g) {
    float g2 = g * g;
    float denomM = fmaxf(1e-4f, 1.0f + g2 - 2.0f * g * mu);
    return (3.0f / (8.0f * kPi)) * ((1.0f - g2) * (1.0f + mu * mu)) /
           ((2.0f + g2) * denomM * sqrtf(denomM));
}

PBRT_HD void EvalSkyAltitudeDensities(float altitudeMeters, float* outRayleigh, float* outMie,
                                      float* outOzone) {
    float h = fmaxf(0.0f, altitudeMeters);
    *outRayleigh = expf(-h / kSkyHrMeters);
    *outMie = expf(-h / kSkyHmMeters);
    *outOzone = fmaxf(0.0f, 1.0f - fabsf(h - 25000.0f) / 15000.0f);
}

PBRT_HD Vec3f EvalSkyExtinctionAtAlt(float altitudeMeters, const GpuAerialPerspective& ap) {
    float dR = 0.0f;
    float dM = 0.0f;
    float dO = 0.0f;
    EvalSkyAltitudeDensities(altitudeMeters, &dR, &dM, &dO);
    return ap.betaR * dR + ap.betaMExt * (dM * ap.mieScale) + ap.betaOzone * (dO * ap.ozoneScale);
}

PBRT_HD Vec3f EvalSkyScatteringAtAlt(float altitudeMeters, const GpuAerialPerspective& ap,
                                     Vec3f* outSigmaSR, Vec3f* outSigmaSM) {
    float dR = 0.0f;
    float dM = 0.0f;
    float dO = 0.0f;
    EvalSkyAltitudeDensities(altitudeMeters, &dR, &dM, &dO);
    *outSigmaSR = ap.betaR * dR;
    *outSigmaSM = ap.betaM * (dM * ap.mieScale);
    return *outSigmaSR + *outSigmaSM;
}

PBRT_HD bool IsSkySunOccludedByEarth(float bSun, float r) {
    float cEarth = r * r - kSkyEarthRadiusMeters * kSkyEarthRadiusMeters;
    return bSun < 0.0f && (bSun * bSun - cEarth) > 0.0f;
}

PBRT_HD Vec3f SkyStepTransmittance(const Vec3f& sigmaT, float dt) {
    return {expf(-sigmaT.x * dt), expf(-sigmaT.y * dt), expf(-sigmaT.z * dt)};
}

PBRT_HD Vec3f IntegrateSkyStep(const Vec3f& sVal, const Vec3f& sigmaT, const Vec3f& stepTrans,
                               float dt) {
    return {(sigmaT.x > 1e-8f) ? (sVal.x * (1.0f - stepTrans.x) / sigmaT.x) : (sVal.x * dt),
            (sigmaT.y > 1e-8f) ? (sVal.y * (1.0f - stepTrans.y) / sigmaT.y) : (sVal.y * dt),
            (sigmaT.z > 1e-8f) ? (sVal.z * (1.0f - stepTrans.z) / sigmaT.z) : (sVal.z * dt)};
}

enum class SkyMarchMode {
    kTransmittanceOnly,
    kSingleAndMultiScatter,
    kMultiScatterLut,
};

struct SkyMarchResult {
    Vec3f transmittance{1.0f};
    Vec3f inscatter{0.0f};
    Vec3f multiScatterFactor{0.0f};
};

template <SkyMarchMode kMode>
PBRT_HD SkyMarchResult RaymarchHillaireAtmosphere(const GpuAerialPerspective* __restrict__ apPtr,
                                                  const Vec3f& p0, const Vec3f& rayD, float tStart,
                                                  float tEnd, int steps, const Vec3f& sunDir) {
    SkyMarchResult res;
    if (apPtr == nullptr || steps <= 0 || tEnd <= tStart) return res;

    const float dt = (tEnd - tStart) / static_cast<float>(steps);
    const Vec3f betaR = apPtr->betaR;
    const Vec3f betaMExt = apPtr->betaMExt * apPtr->mieScale;
    const Vec3f betaOzone = apPtr->betaOzone * apPtr->ozoneScale;
    Vec3f betaM(0.0f);
    Vec3f sunColor(0.0f);
    float phaseR = 0.0f;
    float phaseM = 0.0f;
    if constexpr (kMode != SkyMarchMode::kTransmittanceOnly) {
        betaM = apPtr->betaM * apPtr->mieScale;
    }
    if constexpr (kMode == SkyMarchMode::kSingleAndMultiScatter) {
        float mu = Clamp(Dot(rayD, sunDir), -1.0f, 1.0f);
        phaseR = SkyRayleighPhase(mu);
        phaseM = SkyMiePhase(mu, apPtr->mieG);
        sunColor = apPtr->sunColor;
    }

    Vec3f od(0.0f);
    Vec3f trans(1.0f);
    for (int i = 0; i < steps; ++i) {
        float t = tStart + (static_cast<float>(i) + 0.5f) * dt;
        Vec3f p = p0 + rayD * t;
        float r = Length(p);
        float h = fmaxf(0.0f, r - kSkyEarthRadiusMeters);
        float dR = 0.0f;
        float dM = 0.0f;
        float dO = 0.0f;
        EvalSkyAltitudeDensities(h, &dR, &dM, &dO);

        Vec3f sigmaSR = betaR * dR;
        Vec3f sigmaT = sigmaSR + betaMExt * dM + betaOzone * dO;

        if constexpr (kMode == SkyMarchMode::kTransmittanceOnly) {
            od += sigmaT * dt;
        } else {
            Vec3f sigmaSM = betaM * dM;
            float bSun = Dot(p, sunDir);
            float cosSunZ = bSun / fmaxf(r, 1.0f);
            Vec3f tSun = IsSkySunOccludedByEarth(bSun, r)
                             ? Vec3f(0.0f)
                             : SampleTransmittanceLutPtr(apPtr, h, cosSunZ);
            Vec3f stepTrans = SkyStepTransmittance(sigmaT, dt);
            if constexpr (kMode == SkyMarchMode::kSingleAndMultiScatter) {
                Vec3f psiMs = SampleMultiScatterLutPtr(apPtr, h, cosSunZ);
                Vec3f sVal = sunColor * ((sigmaSR * phaseR + sigmaSM * phaseM) * tSun +
                                         (sigmaSR + sigmaSM) * psiMs);
                res.inscatter += trans * IntegrateSkyStep(sVal, sigmaT, stepTrans, dt);
            } else {
                Vec3f fStep = IntegrateSkyStep(sigmaSR + sigmaSM, sigmaT, stepTrans, dt);
                res.inscatter += trans * fStep * tSun * kInv4Pi;
                res.multiScatterFactor += trans * fStep;
            }
            trans *= stepTrans;
        }
    }

    if constexpr (kMode == SkyMarchMode::kTransmittanceOnly) {
        res.transmittance = Vec3f(expf(-od.x), expf(-od.y), expf(-od.z));
    } else {
        res.transmittance = trans;
    }
    return res;
}

template <bool kComputeInscatter>
PBRT_HD void EvalAerialPerspectiveImpl(const GpuAerialPerspective* __restrict__ apPtr, Point3f rayO,
                                       Vec3f rayD, float hitDist, Vec3f* outTrans,
                                       Vec3f* outInscatter) {
    *outTrans = Vec3f(1.0f);
    if constexpr (kComputeInscatter) {
        *outInscatter = Vec3f(0.0f);
    }
    if (apPtr == nullptr || apPtr->enabled == 0u || hitDist <= 1e-4f || hitDist >= 1e20f) {
        return;
    }
    float metersPerUnit = apPtr->metersPerUnit;
    float dMaxM = hitDist * metersPerUnit;
    if (dMaxM <= 1e-4f) return;

    Vec3f p0(rayO.x * metersPerUnit,
             kSkyEarthRadiusMeters + fmaxf(0.0f, apPtr->observerAltMeters + rayO.y * metersPerUnit),
             rayO.z * metersPerUnit);

    float r0sq = LengthSquared(p0);
    float bAtm = Dot(p0, rayD);
    float cAtm = r0sq - kSkyAtmoRadiusMeters * kSkyAtmoRadiusMeters;
    float discAtm = bAtm * bAtm - cAtm;
    if (discAtm <= 0.0f) return;
    float sAtm = sqrtf(discAtm);
    float tExit = -bAtm + sAtm;
    if (tExit <= 0.0f) return;
    float tStart = fmaxf(0.0f, -bAtm - sAtm);
    float tEnd = fminf(dMaxM, tExit);
    if (tEnd <= tStart + 1e-4f) return;

    constexpr int kSteps = 8;
    constexpr SkyMarchMode kMode =
        kComputeInscatter ? SkyMarchMode::kSingleAndMultiScatter : SkyMarchMode::kTransmittanceOnly;
    SkyMarchResult march =
        RaymarchHillaireAtmosphere<kMode>(apPtr, p0, rayD, tStart, tEnd, kSteps, apPtr->sunDir);
    *outTrans = ClampVec(march.transmittance, 0.0f, 1.0f);
    if constexpr (kComputeInscatter) {
        *outInscatter = Max(Vec3f(0.0f), march.inscatter * apPtr->skyIntensity);
    }
}

PBRT_HD_NOINLINE Vec3f EvalAerialPerspectiveTransPtr(const GpuAerialPerspective* __restrict__ apPtr,
                                                     Point3f rayO, Vec3f rayD, float hitDist) {
    Vec3f trans(1.0f);
    EvalAerialPerspectiveImpl<false>(apPtr, rayO, rayD, hitDist, &trans, nullptr);
    return trans;
}

PBRT_HD_NOINLINE void EvalAerialPerspectivePtr(const GpuAerialPerspective* __restrict__ apPtr,
                                               Point3f rayO, Vec3f rayD, float hitDist,
                                               Vec3f* outTrans, Vec3f* outInscatter) {
    EvalAerialPerspectiveImpl<true>(apPtr, rayO, rayD, hitDist, outTrans, outInscatter);
}

PBRT_HD void EvalAerialPerspective(const GpuAerialPerspective& ap, const Point3f& rayO,
                                   const Vec3f& rayD, float hitDist, Vec3f* outTrans,
                                   Vec3f* outInscatter) {
    EvalAerialPerspectivePtr(&ap, rayO, rayD, hitDist, outTrans, outInscatter);
}

} // namespace pbrt
