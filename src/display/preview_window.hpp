#pragma once

#include "accel/intersect_backend.hpp"
#include "core/math.cuh"
#include "denoise/oidn_denoiser.hpp"
#include "gpu/wavefront_integrator.hpp"
#include "scene/builtin_scenes.hpp"
#include "scene/scene_loader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace pbrt {

struct LaunchOptions {
    BuiltinSceneId initialScene = BuiltinSceneId::kCornell;
    std::vector<std::string> sceneFiles;
    SceneLightingCliOverrides lighting;
    uint32_t width = 1280;
    uint32_t height = 720;
    uint32_t maxTexRes = 0;
    int cameraIdx = -1;
    bool hasCamPos = false;
    Vec3f camPos{0.0f};
    bool hasCamLookAt = false;
    Vec3f camLookAt{0.0f};
    bool hasCamUp = false;
    Vec3f camUp{0.0f, 1.0f, 0.0f};
    bool hasCamFov = false;
    float camFov = 42.0f;
    float exposure = 0.0f;
    int maxDepth = 8;
    int volumeMaxDepth = 8;
    bool enableEquiangular = true;
    bool enableDenoise = false;
    bool enableRestir = true;
    float adaptiveThreshold = 0.0f;
    uint32_t adaptiveMinSpp = 8u;
    SamplerType samplerType = SamplerType::kZSobol;
    DenoiserBackendPref denoiserPref = DenoiserBackendPref::kAuto;
    bool hasLensRadius = false;
    float lensRadius = 0.0f;
    bool hasFocalDistance = false;
    float focalDistance = 3.5f;
    bool sortRays = true;
    RayTraceBackend backend = RayTraceBackend::kAuto;
    std::string bvhCachePath;
    PixelFilterType pixelFilter = PixelFilterType::kGaussian;
    float filterRadius = 1.5f;
    float filterSigma = 0.5f;
    float filterB = 1.0f / 3.0f;
    float filterC = 1.0f / 3.0f;
    float indirectClamp = 0.0f;
    TonemapMode tonemap = TonemapMode::kACES;
    float animTime = 0.0f;
    float shutterTime = 0.0f;
    bool enableRestirGI = false;
    bool enablePathGuiding = false;
    bool enableSmsCaustics = false;
    bool enableSpectral = false;
    float bloomStrength = 0.0f;
    float bloomThreshold = 1.0f;
    int apertureBlades = 0;
    float vignetteStrength = 0.0f;
    uint32_t lensPresetId = 0u;
};

int RunInteractivePreview(const LaunchOptions& opts);

} // namespace pbrt
