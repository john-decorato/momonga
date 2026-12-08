#include "lights/physical_sky.hpp"

#include <algorithm>
#include <cmath>

namespace pbrt {

namespace {

constexpr float kEarthRadius = 6360000.0f;
constexpr float kAtmoRadius = 6420000.0f;
constexpr float kHr = 7994.0f;
constexpr float kHm = 1200.0f;

// Ray-sphere intersection from origin (0, r0, 0) along unit dir; returns positive exit t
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

bool HitsPlanet(float r0, const Vec3f& dir) {
    if (dir.y >= 0.0f) return false;
    float b = r0 * dir.y;
    float c = r0 * r0 - kEarthRadius * kEarthRadius;
    float disc = b * b - c;
    if (disc < 0.0f) return false;
    float t0 = -b - std::sqrt(disc);
    return t0 > 0.0f;
}

Vec3f ComputeSunOpticalDepth(const Vec3f& pos, const Vec3f& sunDir, float mieScale,
                             const Vec3f& betaR, const Vec3f& betaM, const Vec3f& betaOzone) {
    float r = Length(pos);
    // Check planet occlusion along sun ray
    float b = Dot(pos, sunDir);
    float c = r * r - kEarthRadius * kEarthRadius;
    float discPlanet = b * b - c;
    if (b < 0.0f && discPlanet > 0.0f) {
        return Vec3f(1e6f);
    }

    float cAtm = r * r - kAtmoRadius * kAtmoRadius;
    float discAtm = std::max(0.0f, b * b - cAtm);
    float tMax = std::max(0.0f, -b + std::sqrt(discAtm));

    constexpr int kSunSteps = 6;
    float dt = tMax / static_cast<float>(kSunSteps);
    float odR = 0.0f;
    float odM = 0.0f;
    float odO = 0.0f;
    for (int i = 0; i < kSunSteps; ++i) {
        float t = (static_cast<float>(i) + 0.5f) * dt;
        Vec3f sp = pos + sunDir * t;
        float h = std::max(0.0f, Length(sp) - kEarthRadius);
        odR += std::exp(-h / kHr) * dt;
        odM += std::exp(-h / kHm) * dt;
        // Ozone peaks around 25 km with ~15 km width
        float oDensity = std::max(0.0f, 1.0f - std::abs(h - 25000.0f) / 15000.0f);
        odO += oDensity * dt;
    }
    return betaR * odR + betaM * (odM * mieScale) + betaOzone * odO;
}

} // namespace

Vec3f PhysicalSkySunDirection(const PhysicalSkyParams& params) {
    float elevRad = Radians(Clamp(params.sunElevationDeg, -15.0f, 90.0f));
    float azimRad = Radians(params.sunAzimuthDeg);
    float cosEl = std::cos(elevRad);
    return Normalize(
        Vec3f(cosEl * std::cos(azimRad), std::sin(elevRad), cosEl * std::sin(azimRad)));
}

HostEnvMap GenerateNishitaSkyEnvMap(const PhysicalSkyParams& params) {
    HostEnvMap out;
    uint32_t w = std::max(64u, params.width);
    uint32_t h = std::max(32u, params.height);
    out.width = w;
    out.height = h;
    out.rgbaFloat.resize(static_cast<size_t>(w) * h * 4u, 0.0f);

    Vec3f sunDir = PhysicalSkySunDirection(params);
    float turbidity = Clamp(params.turbidity, 1.0f, 10.0f);
    float mieScale = 0.4f + 0.6f * turbidity;
    float alt = Clamp(params.altitudeMeters, 0.0f, 40000.0f);
    float r0 = kEarthRadius + std::max(1.0f, alt);

    // Physical scattering coefficients (m^-1) in linear sRGB
    const Vec3f betaR(5.802e-6f, 1.3558e-5f, 3.31e-5f);
    const Vec3f betaM(3.996e-6f, 3.996e-6f, 3.996e-6f);
    const Vec3f betaMExt = betaM * 1.11f;
    const Vec3f betaOzone(0.65e-6f, 1.881e-6f, 0.085e-6f);

    const float g = 0.76f;
    const float g2 = g * g;
    const float sunCosRadius = std::cos(Radians(std::max(0.05f, params.sunAngularRadiusDeg)));
    const float sunSolidAngle = 2.0f * kPi * std::max(1e-7f, 1.0f - sunCosRadius);
    const Vec3f sunColor(22.0f, 21.0f, 19.5f);
    const float sunDiskScale =
        params.sunIntensity * (6.794e-5f / sunSolidAngle); // Preserve integrated solar irradiance

    constexpr int kViewSteps = 16;

    for (uint32_t y = 0; y < h; ++y) {
        float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
        float theta = v * kPi;
        float sinTheta = std::sin(theta);
        float cosTheta = std::cos(theta);

        for (uint32_t x = 0; x < w; ++x) {
            float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
            float phi = u * 2.0f * kPi;
            Vec3f dir =
                Normalize(Vec3f(sinTheta * std::cos(phi), cosTheta, sinTheta * std::sin(phi)));

            Vec3f radiance(0.0f);
            if (dir.y >= -0.05f) {
                // Clamp slightly below horizon smoothly so ground hemisphere stays dark/warm
                Vec3f evalDir = dir;
                float horizonFade = 1.0f;
                if (evalDir.y < 0.0f) {
                    horizonFade = Clamp(1.0f + evalDir.y / 0.05f, 0.0f, 1.0f);
                    evalDir = Normalize(Vec3f(evalDir.x, 0.001f, evalDir.z));
                }

                float tMax = 0.0f;
                if (IntersectSphereExit(r0, evalDir, kAtmoRadius, &tMax)) {
                    float dt = tMax / static_cast<float>(kViewSteps);
                    float mu = Clamp(Dot(evalDir, sunDir), -1.0f, 1.0f);
                    float phaseR = (3.0f / (16.0f * kPi)) * (1.0f + mu * mu);
                    float denomM = std::max(1e-4f, 1.0f + g2 - 2.0f * g * mu);
                    float phaseM = (3.0f / (8.0f * kPi)) * ((1.0f - g2) * (1.0f + mu * mu)) /
                                   ((2.0f + g2) * denomM * std::sqrt(denomM));

                    float odViewR = 0.0f;
                    float odViewM = 0.0f;
                    float odViewO = 0.0f;
                    Vec3f inScatterR(0.0f);
                    Vec3f inScatterM(0.0f);

                    for (int i = 0; i < kViewSteps; ++i) {
                        float t = (static_cast<float>(i) + 0.5f) * dt;
                        Vec3f samplePos(evalDir.x * t, r0 + evalDir.y * t, evalDir.z * t);
                        float hSample = std::max(0.0f, Length(samplePos) - kEarthRadius);
                        float dR = std::exp(-hSample / kHr) * dt;
                        float dM = std::exp(-hSample / kHm) * dt;
                        float dO =
                            std::max(0.0f, 1.0f - std::abs(hSample - 25000.0f) / 15000.0f) * dt;
                        odViewR += dR;
                        odViewM += dM;
                        odViewO += dO;

                        Vec3f tauSun = ComputeSunOpticalDepth(samplePos, sunDir, mieScale, betaR,
                                                              betaMExt, betaOzone);
                        if (tauSun.x < 1e4f) {
                            Vec3f tauView = betaR * odViewR + betaMExt * (odViewM * mieScale) +
                                            betaOzone * odViewO;
                            Vec3f tau = tauView + tauSun;
                            Vec3f att(std::exp(-tau.x), std::exp(-tau.y), std::exp(-tau.z));
                            inScatterR += att * dR;
                            inScatterM += att * (dM * mieScale);
                        }
                    }

                    Vec3f sky =
                        sunColor * (inScatterR * betaR * phaseR + inScatterM * betaM * phaseM);
                    radiance = sky * (params.skyIntensity * horizonFade);

                    // Add finite-radius limb-darkened sun disk above horizon
                    if (dir.y >= 0.0f && params.sunIntensity > 0.0f && !HitsPlanet(r0, dir)) {
                        float cosAngle = Dot(dir, sunDir);
                        if (cosAngle >= sunCosRadius) {
                            float sinRatio =
                                std::sqrt(std::max(0.0f, 1.0f - cosAngle * cosAngle)) /
                                std::sqrt(std::max(1e-8f, 1.0f - sunCosRadius * sunCosRadius));
                            float muDisk = std::sqrt(std::max(0.0f, 1.0f - sinRatio * sinRatio));
                            float limb = 0.4f + 0.6f * muDisk;
                            Vec3f tauDirect = ComputeSunOpticalDepth(
                                Vec3f(0.0f, r0, 0.0f), dir, mieScale, betaR, betaMExt, betaOzone);
                            if (tauDirect.x < 1e4f) {
                                Vec3f trans(std::exp(-tauDirect.x), std::exp(-tauDirect.y),
                                            std::exp(-tauDirect.z));
                                radiance += sunColor * trans * (sunDiskScale * limb * 80.0f);
                            }
                        }
                    }
                }
            } else {
                // Ground bounce ambient approximation
                float gFade = Clamp(1.0f + dir.y, 0.25f, 1.0f);
                float sunElev = Clamp(sunDir.y, 0.05f, 1.0f);
                radiance = Vec3f(0.08f, 0.07f, 0.06f) * (sunElev * gFade * params.skyIntensity);
            }

            if (!IsFinite(radiance)) radiance = Vec3f(0.0f);
            radiance = Max(radiance, Vec3f(0.0f));
            size_t idx = (static_cast<size_t>(y) * w + x) * 4u;
            out.rgbaFloat[idx + 0u] = radiance.x;
            out.rgbaFloat[idx + 1u] = radiance.y;
            out.rgbaFloat[idx + 2u] = radiance.z;
            out.rgbaFloat[idx + 3u] = 1.0f;
        }
    }

    return out;
}

} // namespace pbrt
