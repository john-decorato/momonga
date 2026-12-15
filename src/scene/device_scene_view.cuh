#pragma once

#include "accel/bvh_common.cuh"
#include "accel/extra_primitives.cuh"
#include "core/math.cuh"
#include "gpu/pass_resources.cuh"
#include "lights/env_map.cuh"
#include "lights/light_bvh.cuh"
#include "lights/physical_sky.cuh"
#include "materials/material.cuh"
#include "media/medium.cuh"
#include "sampling/alias_table.cuh"
#include "scene/procedural_shader.cuh"
#include "scene/texture_types.cuh"
#include "spectral/spectrum.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace pbrt {

struct DeviceSceneView {
    const CWBVHNode* bvhNodes = nullptr;
    const CWBVHNode* tlasNodes = nullptr;
    const GpuInstance* instances = nullptr;
    const GpuInstanceExtResources* instExtRes = nullptr;
    uint32_t instanceCount = 0;
    const TriGeom* triGeom = nullptr;
    const TriShading* triShading = nullptr;
    const TriVertexExtra* triVertexExtra = nullptr;
    const GpuMaterial* materials = nullptr;
    const GpuMaterialExt* materialExt = nullptr;
    const cudaTextureObject_t* textures = nullptr;
    const float* textureDims = nullptr;
    const GpuTextureExtResources* texExtRes = nullptr;
    uint32_t textureCount = 0;
    const LightBVHNode* lightNodes = nullptr;
    const GpuAreaLight* lights = nullptr;
    uint32_t lightNodeCount = 0;
    uint32_t lightCount = 0;
    const GpuPunctualLight* punctualLights = nullptr;
    uint32_t punctualLightCount = 0;
    const uint32_t* instanceLightOffsets = nullptr;
    const AliasEntry* lightAliasEntries = nullptr;
    const AliasTable2DDesc* lightAliasDescs = nullptr;
    uint32_t lightAliasDescCount = 0u;
    const uint32_t* directionalIndices = nullptr;
    const float* directionalCdf = nullptr;
    const float* directionalPmf = nullptr;
    uint32_t directionalCount = 0u;
    float probLightBvh = 0.0f;
    float probDirectional = 0.0f;
    float probEnv = 0.0f;
    float probSunDisk = 0.0f;
    uint32_t hasAnalyticLights = 0u;
    const GpuInfiniteLight* infiniteLights = nullptr;
    uint32_t infiniteLightCount = 0u;
    const GpuPortalLight* portals = nullptr;
    uint32_t portalCount = 0u;
    const GpuSunDisk* sunDisk = nullptr;
    const GpuAerialPerspective* aerialPerspective = nullptr;
    Point3f worldBoundsMin{0.0f, 0.0f, 0.0f};
    Vec3f worldBoundsInvDiag{1.0f, 1.0f, 1.0f};
    const GpuMedium* media = nullptr;
    uint32_t mediumCount = 0u;
    const GpuVolumeResources* volumeRes = nullptr;
    const GpuCurve* curves = nullptr;
    uint32_t curveCount = 0u;
    const GpuSpherePrim* spherePrims = nullptr;
    uint32_t spherePrimCount = 0u;
    const GpuExtraPrimResources* extraPrimRes = nullptr;
    const TriGeomMotion* triMotion = nullptr;
    const GpuMotionResources* motionRes = nullptr;
    uint32_t hasGeomMotionBlur = 0u;
    const GpuSpecularPrim* specularPrims = nullptr;
    uint32_t specularPrimCount = 0u;
    const GpuProceduralResources* procRes = nullptr;
    const float* rgb2specLut = nullptr;
    const float* dielectricELut = nullptr;
    const float* dielectricEAvgLut = nullptr;
    const float* sheenLtcLut = nullptr;
    const GpuSpectralCurve* spectralCurves = nullptr;
    uint32_t spectralCurveCount = 0u;
    const float2* spdSamples = nullptr;
    const GpuMaterialSpectral* materialSpectral = nullptr;
    uint32_t materialSpectralCount = 0u;
    const GpuPassResources* passRes = nullptr;

    bool operator==(const DeviceSceneView&) const = default;
};

PBRT_D bool SceneHasInfiniteOrSunLight(const DeviceSceneView& scene) {
    return (scene.infiniteLightCount > 0u && scene.infiniteLights != nullptr) ||
           (scene.sunDisk != nullptr && scene.sunDisk->enabled != 0u);
}

PBRT_D float ComputeEmissiveVolProb(const DeviceSceneView& scene) {
    if (scene.volumeRes == nullptr || scene.volumeRes->emissiveCellCount == 0u ||
        scene.volumeRes->emissiveTotalPower <= 0.0f) {
        return 0.0f;
    }
    return fmaxf(0.0f, 1.0f - (scene.probEnv + scene.probSunDisk + scene.probLightBvh +
                               scene.probDirectional));
}

PBRT_D bool SceneHasAnyLight(const DeviceSceneView& scene) {
    return (scene.lightNodeCount > 0u && scene.lightNodes != nullptr) ||
           (scene.directionalCount > 0u && scene.directionalIndices != nullptr) ||
           (scene.volumeRes != nullptr && scene.volumeRes->emissiveCellCount > 0u) ||
           SceneHasInfiniteOrSunLight(scene);
}

} // namespace pbrt
