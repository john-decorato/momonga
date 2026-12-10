#include "lights/physical_sky.hpp"

#include <algorithm>
#include <cmath>

namespace pbrt {

namespace {

bool IntersectSphereExit(float r0, const Vec3f& dir, float sphereR, float* tHit) {
    float b = r0 * dir.y;
    float c = r0 * r0 - sphereR * sphereR;
    float disc = b * b - c;
    if (disc < 0.0f) return false;
    float s = std::sqrt(disc);
    float t1 = -b + s;
    if (t1 <= 0.0f) return false;
    *tHit = t1;
    return true;
}

bool IntersectPlanetHit(float r0, const Vec3f& dir, float* tHit) {
    if (dir.y >= 0.0f) return false;
    float b = r0 * dir.y;
    float c = r0 * r0 - kSkyEarthRadiusMeters * kSkyEarthRadiusMeters;
    float disc = b * b - c;
    if (disc < 0.0f) return false;
    float t0 = -b - std::sqrt(disc);
    if (t0 <= 0.0f) return false;
    if (tHit != nullptr) *tHit = t0;
    return true;
}

Vec3f ComputeExtinctionAtAlt(float h, const GpuAerialPerspective& ap) {
    float dR = std::exp(-h / kSkyHrMeters);
    float dM = std::exp(-h / kSkyHmMeters) * ap.mieScale;
    float dO = std::max(0.0f, 1.0f - std::abs(h - 25000.0f) / 15000.0f) * ap.ozoneScale;
    return ap.betaR * dR + ap.betaMExt * dM + ap.betaOzone * dO;
}

Vec3f ComputeScatteringAtAlt(float h, const GpuAerialPerspective& ap, Vec3f* outSigmaSR,
                             Vec3f* outSigmaSM) {
    float dR = std::exp(-h / kSkyHrMeters);
    float dM = std::exp(-h / kSkyHmMeters) * ap.mieScale;
    *outSigmaSR = ap.betaR * dR;
    *outSigmaSM = ap.betaM * dM;
    return *outSigmaSR + *outSigmaSM;
}

std::vector<float4> BuildTransmittanceLut(const GpuAerialPerspective& ap) {
    const uint32_t w = ap.transW;
    const uint32_t h = ap.transH;
    std::vector<float4> lut(static_cast<size_t>(w) * h);
    const float H = std::sqrt(kSkyAtmoRadiusMeters * kSkyAtmoRadiusMeters -
                              kSkyEarthRadiusMeters * kSkyEarthRadiusMeters);
    constexpr int kSteps = 40;

    for (uint32_t iy = 0u; iy < h; ++iy) {
        float xR = static_cast<float>(iy) / static_cast<float>(h - 1u);
        float rho = H * xR;
        float r = std::sqrt(rho * rho + kSkyEarthRadiusMeters * kSkyEarthRadiusMeters);
        float dMin = kSkyAtmoRadiusMeters - r;
        float dMax = rho + H;

        for (uint32_t ix = 0u; ix < w; ++ix) {
            float xMu = static_cast<float>(ix) / static_cast<float>(w - 1u);
            float d = dMin + xMu * (dMax - dMin);
            float mu = (d > 1e-4f)
                           ? Clamp((H * H - rho * rho - d * d) / (2.0f * r * d), -1.0f, 1.0f)
                           : 1.0f;
            float sinT = std::sqrt(std::max(0.0f, 1.0f - mu * mu));
            Vec3f dir(sinT, mu, 0.0f);

            float dt = d / static_cast<float>(kSteps);
            Vec3f od(0.0f);
            for (int s = 0; s < kSteps; ++s) {
                float t = (static_cast<float>(s) + 0.5f) * dt;
                Vec3f p(dir.x * t, r + dir.y * t, 0.0f);
                float alt = std::max(0.0f, Length(p) - kSkyEarthRadiusMeters);
                od += ComputeExtinctionAtAlt(alt, ap) * dt;
            }
            lut[static_cast<size_t>(iy) * w + ix] =
                make_float4(std::exp(-od.x), std::exp(-od.y), std::exp(-od.z), 1.0f);
        }
    }
    return lut;
}

std::vector<float4> BuildMultiScatterLut(const GpuAerialPerspective& ap,
                                         const Vec3f& groundAlbedo) {
    const uint32_t res = ap.msRes;
    std::vector<float4> lut(static_cast<size_t>(res) * res);
    constexpr uint32_t kDirs = 64u;
    constexpr int kSteps = 20;
    constexpr float kGoldenAngle = 2.39996323f;

    std::vector<Vec3f> dirs(kDirs);
    for (uint32_t d = 0u; d < kDirs; ++d) {
        float z = 1.0f - 2.0f * (static_cast<float>(d) + 0.5f) / static_cast<float>(kDirs);
        float rXY = std::sqrt(std::max(0.0f, 1.0f - z * z));
        float phi = static_cast<float>(d) * kGoldenAngle;
        dirs[d] = Vec3f(rXY * std::cos(phi), z, rXY * std::sin(phi));
    }

    for (uint32_t iy = 0u; iy < res; ++iy) {
        float v = static_cast<float>(iy) / static_cast<float>(res - 1u);
        float alt = v * kSkyAtmoHeightMeters;
        float r0 = kSkyEarthRadiusMeters + std::max(1.0f, alt);

        for (uint32_t ix = 0u; ix < res; ++ix) {
            float u = static_cast<float>(ix) / static_cast<float>(res - 1u);
            float muSun = Clamp(2.0f * u - 1.0f, -1.0f, 1.0f);
            Vec3f sunDir(std::sqrt(std::max(0.0f, 1.0f - muSun * muSun)), muSun, 0.0f);

            Vec3f l2ndSum(0.0f);
            Vec3f fMsSum(0.0f);

            for (uint32_t di = 0u; di < kDirs; ++di) {
                const Vec3f& dir = dirs[di];
                float tPlanet = 0.0f;
                bool hitPlanet = IntersectPlanetHit(r0, dir, &tPlanet);
                float tAtm = 0.0f;
                if (!IntersectSphereExit(r0, dir, kSkyAtmoRadiusMeters, &tAtm)) {
                    continue;
                }
                float tMax = hitPlanet ? std::min(tPlanet, tAtm) : tAtm;
                float dt = tMax / static_cast<float>(kSteps);

                Vec3f throughput(1.0f);
                Vec3f lRay(0.0f);
                Vec3f fRay(0.0f);
                for (int s = 0; s < kSteps; ++s) {
                    float t = (static_cast<float>(s) + 0.5f) * dt;
                    Vec3f p(dir.x * t, r0 + dir.y * t, dir.z * t);
                    float r = Length(p);
                    float hSample = std::max(0.0f, r - kSkyEarthRadiusMeters);

                    Vec3f sigmaSR(0.0f);
                    Vec3f sigmaSM(0.0f);
                    Vec3f sigmaS = ComputeScatteringAtAlt(hSample, ap, &sigmaSR, &sigmaSM);
                    Vec3f sigmaT = ComputeExtinctionAtAlt(hSample, ap);

                    float bSun = Dot(p, sunDir);
                    float cEarth = r * r - kSkyEarthRadiusMeters * kSkyEarthRadiusMeters;
                    bool sunOccluded = (bSun < 0.0f && (bSun * bSun - cEarth) > 0.0f);
                    Vec3f tSun =
                        sunOccluded ? Vec3f(0.0f)
                                    : SampleTransmittanceLut(ap, hSample, bSun / std::max(r, 1.0f));

                    Vec3f stepTrans(std::exp(-sigmaT.x * dt), std::exp(-sigmaT.y * dt),
                                    std::exp(-sigmaT.z * dt));
                    Vec3f fStep((sigmaT.x > 1e-8f) ? (sigmaS.x * (1.0f - stepTrans.x) / sigmaT.x)
                                                   : (sigmaS.x * dt),
                                (sigmaT.y > 1e-8f) ? (sigmaS.y * (1.0f - stepTrans.y) / sigmaT.y)
                                                   : (sigmaS.y * dt),
                                (sigmaT.z > 1e-8f) ? (sigmaS.z * (1.0f - stepTrans.z) / sigmaT.z)
                                                   : (sigmaS.z * dt));

                    lRay += throughput * fStep * tSun * kInv4Pi;
                    fRay += throughput * fStep;
                    throughput *= stepTrans;
                }

                if (hitPlanet) {
                    Vec3f pG(dir.x * tPlanet, r0 + dir.y * tPlanet, dir.z * tPlanet);
                    Vec3f nG = Normalize(pG);
                    float nDotL = std::max(0.0f, Dot(nG, sunDir));
                    if (nDotL > 0.0f) {
                        Vec3f tSunG = SampleTransmittanceLut(ap, 0.0f, nDotL);
                        lRay += throughput * (groundAlbedo * kInvPi) * tSunG * nDotL;
                    }
                }

                l2ndSum += lRay;
                fMsSum += fRay;
            }

            const float invDirs = 1.0f / static_cast<float>(kDirs);
            Vec3f l2nd = l2ndSum * invDirs;
            Vec3f fMs = ClampVec(fMsSum * invDirs, 0.0f, 0.99f);
            Vec3f psiMs = l2nd / Max(Vec3f(1.0f) - fMs, Vec3f(1e-4f));
            lut[static_cast<size_t>(iy) * res + ix] = make_float4(psiMs.x, psiMs.y, psiMs.z, 1.0f);
        }
    }
    return lut;
}

} // namespace

Vec3f PhysicalSkySunDirection(const PhysicalSkyParams& params) {
    float elevRad = Radians(Clamp(params.sunElevationDeg, -15.0f, 90.0f));
    float azimRad = Radians(params.sunAzimuthDeg);
    float cosEl = std::cos(elevRad);
    return Normalize(
        Vec3f(cosEl * std::cos(azimRad), std::sin(elevRad), cosEl * std::sin(azimRad)));
}

void GenerateHillaireSkyData(const PhysicalSkyParams& params, HillaireSkyData* outData) {
    if (outData == nullptr) return;

    const Vec3f sunDir = PhysicalSkySunDirection(params);
    const float turbidity = Clamp(params.turbidity, 1.0f, 10.0f);
    const float aerosolScale = Clamp(params.aerosolScale, 0.0f, 20.0f);
    const float mieScale = (0.4f + 0.6f * turbidity) * aerosolScale;
    const float ozoneScale = Clamp(params.ozoneScale, 0.0f, 10.0f);
    const float mieG = Clamp(params.mieG, -0.95f, 0.95f);
    const float alt = Clamp(params.altitudeMeters, 0.0f, 40000.0f);
    const float r0 = kSkyEarthRadiusMeters + std::max(1.0f, alt);
    const Vec3f groundAlbedo = ClampVec(params.groundAlbedo, 0.0f, 1.0f);
    const Vec3f sunTint(std::max(0.0f, params.sunTint.x), std::max(0.0f, params.sunTint.y),
                        std::max(0.0f, params.sunTint.z));
    const Vec3f sunColor = Vec3f(22.0f, 21.0f, 19.5f) * sunTint;

    GpuAerialPerspective ap{};
    ap.betaR = Vec3f(5.802e-6f, 1.3558e-5f, 3.31e-5f);
    ap.ozoneScale = ozoneScale;
    ap.betaM = Vec3f(3.996e-6f, 3.996e-6f, 3.996e-6f);
    ap.mieScale = mieScale;
    ap.betaMExt = Vec3f(4.40e-6f, 4.40e-6f, 4.40e-6f);
    ap.mieG = mieG;
    ap.betaOzone = Vec3f(0.650e-6f, 1.881e-6f, 0.085e-6f);
    ap.observerAltMeters = alt;
    ap.sunDir = sunDir;
    ap.metersPerUnit = std::max(0.0f, params.aerialPerspectiveScale);
    ap.sunColor = sunColor;
    ap.skyIntensity = std::max(0.0f, params.skyIntensity);
    ap.transW = kSkyTransLutW;
    ap.transH = kSkyTransLutH;
    ap.msRes = kSkyMsLutRes;
    ap.enabled = (params.enableAerialPerspective && ap.metersPerUnit > 0.0f) ? 1u : 0u;

    outData->transLut = BuildTransmittanceLut(ap);
    ap.transmittanceLut = outData->transLut.data();
    outData->multiScatterLut = BuildMultiScatterLut(ap, groundAlbedo);
    ap.multiScatterLut = outData->multiScatterLut.data();
    outData->aerialPerspective = ap;

    // Analytic sun disk (pre-transmitted radiance, limb darkening evaluated analytically at
    // shading)
    const float sunRadiusDeg = Clamp(params.sunAngularRadiusDeg, 0.05f, 10.0f);
    const float sunCosRadius = std::cos(Radians(sunRadiusDeg));
    const float sunSolidAngle = 2.0f * kPi * std::max(1e-7f, 1.0f - sunCosRadius);
    GpuSunDisk disk{};
    disk.sunDir = sunDir;
    disk.cosRadius = sunCosRadius;
    disk.solidAngle = sunSolidAngle;
    if (params.sunIntensity > 0.0f && sunDir.y >= 0.0f &&
        !IntersectPlanetHit(r0, sunDir, nullptr)) {
        Vec3f transDirect = SampleTransmittanceLut(ap, alt, sunDir.y);
        float sunDiskScale = params.sunIntensity * (6.794e-5f / sunSolidAngle);
        disk.sunRadiance = sunColor * transDirect * (sunDiskScale * 80.0f);
        disk.power = Luminance(disk.sunRadiance) * sunSolidAngle * 0.8f;
        disk.enabled = (Luminance(disk.sunRadiance) > 0.0f) ? 1u : 0u;
    }
    outData->sunDisk = disk;

    // Bake smooth Hillaire single + multi-scattering sky dome WITHOUT the sharp sun disk
    const uint32_t w = std::max(64u, params.width);
    const uint32_t h = std::max(32u, params.height);
    outData->skyEnv.width = w;
    outData->skyEnv.height = h;
    outData->skyEnv.rgbaFloat.assign(static_cast<size_t>(w) * h * 4u, 0.0f);

    const float g2 = mieG * mieG;
    const Vec3f psiGround = SampleMultiScatterLut(ap, 0.0f, sunDir.y);
    const Vec3f skyGroundAmbient =
        sunColor * (psiGround * kPi + Vec3f(0.10f, 0.12f, 0.15f) * std::max(0.05f, sunDir.y));

    for (uint32_t y = 0u; y < h; ++y) {
        float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
        float theta = v * kPi;
        float sinTheta = std::sin(theta);
        float cosTheta = std::cos(theta);

        for (uint32_t x = 0u; x < w; ++x) {
            float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
            float phi = u * 2.0f * kPi;
            Vec3f dir =
                Normalize(Vec3f(sinTheta * std::cos(phi), cosTheta, sinTheta * std::sin(phi)));

            float tPlanet = 0.0f;
            bool hitPlanet = IntersectPlanetHit(r0, dir, &tPlanet);
            float tAtm = 0.0f;
            Vec3f radiance(0.0f);

            if (IntersectSphereExit(r0, dir, kSkyAtmoRadiusMeters, &tAtm)) {
                float tMax = hitPlanet ? std::min(tPlanet, tAtm) : tAtm;
                const int kSteps = hitPlanet ? 12 : 24;
                float dt = tMax / static_cast<float>(kSteps);

                float mu = Clamp(Dot(dir, sunDir), -1.0f, 1.0f);
                float phaseR = (3.0f / (16.0f * kPi)) * (1.0f + mu * mu);
                float denomM = std::max(1e-4f, 1.0f + g2 - 2.0f * mieG * mu);
                float phaseM = (3.0f / (8.0f * kPi)) * ((1.0f - g2) * (1.0f + mu * mu)) /
                               ((2.0f + g2) * denomM * std::sqrt(denomM));

                Vec3f trans(1.0f);
                Vec3f inscatter(0.0f);
                for (int s = 0; s < kSteps; ++s) {
                    float t = (static_cast<float>(s) + 0.5f) * dt;
                    Vec3f p(dir.x * t, r0 + dir.y * t, dir.z * t);
                    float r = Length(p);
                    float hSample = std::max(0.0f, r - kSkyEarthRadiusMeters);

                    Vec3f sigmaSR(0.0f);
                    Vec3f sigmaSM(0.0f);
                    Vec3f sigmaS = ComputeScatteringAtAlt(hSample, ap, &sigmaSR, &sigmaSM);
                    Vec3f sigmaT = ComputeExtinctionAtAlt(hSample, ap);

                    float bSun = Dot(p, sunDir);
                    float cEarth = r * r - kSkyEarthRadiusMeters * kSkyEarthRadiusMeters;
                    bool sunOccluded = (bSun < 0.0f && (bSun * bSun - cEarth) > 0.0f);
                    float cosSunZ = bSun / std::max(r, 1.0f);
                    Vec3f tSun =
                        sunOccluded ? Vec3f(0.0f) : SampleTransmittanceLut(ap, hSample, cosSunZ);
                    Vec3f psiMs = SampleMultiScatterLut(ap, hSample, cosSunZ);
                    Vec3f sVal =
                        sunColor * ((sigmaSR * phaseR + sigmaSM * phaseM) * tSun + sigmaS * psiMs);

                    Vec3f stepTrans(std::exp(-sigmaT.x * dt), std::exp(-sigmaT.y * dt),
                                    std::exp(-sigmaT.z * dt));
                    Vec3f sInt((sigmaT.x > 1e-8f) ? (sVal.x * (1.0f - stepTrans.x) / sigmaT.x)
                                                  : (sVal.x * dt),
                               (sigmaT.y > 1e-8f) ? (sVal.y * (1.0f - stepTrans.y) / sigmaT.y)
                                                  : (sVal.y * dt),
                               (sigmaT.z > 1e-8f) ? (sVal.z * (1.0f - stepTrans.z) / sigmaT.z)
                                                  : (sVal.z * dt));
                    inscatter += trans * sInt;
                    trans *= stepTrans;
                }

                if (hitPlanet) {
                    Vec3f pG(dir.x * tPlanet, r0 + dir.y * tPlanet, dir.z * tPlanet);
                    Vec3f nG = Normalize(pG);
                    float nDotL = std::max(0.0f, Dot(nG, sunDir));
                    Vec3f tSunG =
                        (nDotL > 0.0f) ? SampleTransmittanceLut(ap, 0.0f, nDotL) : Vec3f(0.0f);
                    Vec3f eGround = sunColor * tSunG * nDotL + skyGroundAmbient;
                    Vec3f lGround = (groundAlbedo * kInvPi) * eGround;
                    radiance = (inscatter + trans * lGround) * params.skyIntensity;
                } else {
                    radiance = inscatter * params.skyIntensity;
                }
            }

            if (!IsFinite(radiance)) radiance = Vec3f(0.0f);
            radiance = Max(radiance, Vec3f(0.0f));
            size_t idx = (static_cast<size_t>(y) * w + x) * 4u;
            outData->skyEnv.rgbaFloat[idx + 0u] = radiance.x;
            outData->skyEnv.rgbaFloat[idx + 1u] = radiance.y;
            outData->skyEnv.rgbaFloat[idx + 2u] = radiance.z;
            outData->skyEnv.rgbaFloat[idx + 3u] = 1.0f;
        }
    }
}

HostEnvMap GenerateNishitaSkyEnvMap(const PhysicalSkyParams& params) {
    HillaireSkyData data;
    GenerateHillaireSkyData(params, &data);
    return std::move(data.skyEnv);
}

} // namespace pbrt
