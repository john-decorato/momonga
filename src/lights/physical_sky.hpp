#pragma once

#include "lights/env_map.hpp"

#include <cstdint>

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
};

HostEnvMap GenerateNishitaSkyEnvMap(const PhysicalSkyParams& params);
Vec3f PhysicalSkySunDirection(const PhysicalSkyParams& params);

} // namespace pbrt
