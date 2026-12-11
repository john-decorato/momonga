#pragma once

#include "accel/embree_bvh_builder.hpp"
#include "accel/extra_primitives.cuh"
#include "lights/light_bvh_builder.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace pbrt {

struct SceneAccelBuildInputs {
    AccelBuildDesc accel{};
    const std::vector<GpuAreaLight>* areaLights = nullptr;
    const std::vector<GpuPunctualLight>* punctualLights = nullptr;
    const std::vector<std::vector<Normal3f>>* triKeyNormals = nullptr;
};

uint64_t ComputeSceneAccelFingerprint(const SceneAccelBuildInputs& inputs);

bool SaveBVHCache(const std::string& path, uint64_t fingerprint, const CWBVHBackend& accel,
                  const LightBVHResource& lightBvh);

bool LoadBVHCache(const std::string& path, uint64_t expectedFingerprint, CWBVHBackend* accelOut,
                  LightBVHResource* lightBvhOut);

} // namespace pbrt
