#pragma once

#include "lights/env_map.hpp"
#include "lights/physical_sky.cuh"

#include <cstdint>
#include <vector>

namespace pbrt {

struct PhysicalSkyParams {
    float sunElevationDeg = 25.0f;
    float sunAzimuthDeg = 45.0f;
    float turbidity = 2.0f;
    float altitudeMeters = 0.0f;
    float sunAngularRadiusDeg = 0.265f;
    float sunIntensity = 1.0f;
    float skyIntensity = 1.0f;
    uint32_t width = 512u;
    uint32_t height = 256u;
    Vec3f groundAlbedo{0.3f, 0.3f, 0.3f};
    float ozoneScale = 1.0f;
    float aerosolScale = 1.0f;
    float mieG = 0.80f;
    Vec3f sunTint{1.0f, 1.0f, 1.0f};
    bool enableAerialPerspective = false;
    float aerialPerspectiveScale = 1.0f;
    float envIntensity = 1.0f;
    float envRotDeg = 0.0f;
    Vec3f envTint{1.0f, 1.0f, 1.0f};
    Vec3f envRotEulerDeg{0.0f, 0.0f, 0.0f};
};

struct HillaireSkyData {
    HostEnvMap skyEnv;
    std::vector<float4> transLut;
    std::vector<float4> multiScatterLut;
    GpuSunDisk sunDisk;
    GpuAerialPerspective aerialPerspective;
};

void GenerateHillaireSkyData(const PhysicalSkyParams& params, HillaireSkyData* outData);
Vec3f PhysicalSkySunDirection(const PhysicalSkyParams& params);

} // namespace pbrt
