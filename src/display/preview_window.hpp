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
    CameraCliOverrides camera;
    SceneGeometryCliOverrides geometryOverrides;
    uint32_t width = 1280;
    uint32_t height = 720;
    bool widthSpecified = false;
    bool heightSpecified = false;
    uint32_t maxTexRes = 0;
    bool enableDenoise = false;
    DenoiserBackendPref denoiserPref = DenoiserBackendPref::kAuto;
    RayTraceBackend backend = RayTraceBackend::kAuto;
    std::string bvhCachePath;
    float animTime = 0.0f;
    RenderSettings render;
};

int RunInteractivePreview(const LaunchOptions& opts);

} // namespace pbrt
