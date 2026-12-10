#pragma once

#include "scene/scene.hpp"

#include <string>
#include <vector>

namespace pbrt {

struct SceneLightingCliOverrides {
    std::string envMapPath;
    float envIntensity = 1.0f;
    bool hasEnvIntensity = false;
    float envRotDeg = 0.0f;
    bool hasEnvRot = false;
    bool hasEnvTint = false;
    Vec3f envTint{1.0f, 1.0f, 1.0f};
    bool hasEnvRot3D = false;
    Vec3f envRotEulerDeg{0.0f, 0.0f, 0.0f};
    std::vector<GpuPortalLight> portals;
    bool hasSkyIntensity = false;
    float skyIntensity = 1.0f;
    bool hasSun = false;
    bool hasSunDir = false;
    bool hasSunColor = false;
    bool hasSunIntensity = false;
    Vec3f sunDir{0.25f, 0.95f, 0.20f};
    Vec3f sunColor{1.0f, 0.94f, 0.84f};
    float sunIntensity = 12.0f;
    std::string iesFile;
    Vec3f iesPos{0.0f, 1.8f, 0.0f};
    Vec3f iesDir{0.0f, -1.0f, 0.0f};
    float iesIntensity = 10.0f;
    Vec3f iesColor{1.0f, 1.0f, 1.0f};
    float iesTiltDeg = 0.0f;
    std::string goboFile;
    Vec3f goboPos{0.0f, 1.8f, 0.0f};
    Vec3f goboDir{0.0f, -1.0f, 0.0f};
    float goboFovDeg = 45.0f;
    float goboAspect = 1.0f;
    bool hasGoboAspect = false;
    float goboRollDeg = 0.0f;
    float goboIntensity = 10.0f;
    Vec3f goboColor{1.0f, 1.0f, 1.0f};
    bool physicalSky = false;
    bool hasSunElevation = false;
    float sunElevationDeg = 25.0f;
    bool hasSunAzimuth = false;
    float sunAzimuthDeg = 45.0f;
    bool hasSkyTurbidity = false;
    float skyTurbidity = 2.0f;
    bool hasSkyGroundAlbedo = false;
    Vec3f skyGroundAlbedo{0.3f, 0.3f, 0.3f};
    bool hasSkyOzone = false;
    float skyOzone = 1.0f;
    bool hasSkyAerosol = false;
    float skyAerosol = 1.0f;
    bool hasSkyAltitude = false;
    float skyAltitude = 0.0f;
    bool hasSkySunRadius = false;
    float skySunRadius = 0.265f;
    bool hasSkySunIntensity = false;
    float skySunIntensity = 1.0f;
    bool hasSkyAerial = false;
    bool skyAerial = false;
    bool hasSkyAerialScale = false;
    float skyAerialScale = 1.0f;
    float fogDensity = 0.0f;
    float fogG = 0.3f;
    std::string fogPhase = "hg";
    std::string volumePath;
    float volumeDensityScale = 1.0f;
    float volumeG = 0.0f;
    std::string volumePhase = "hg";
    float volumePhaseG2 = -0.3f;
    float volumePhaseBlend = 0.5f;
    float volumePhaseAlpha = 10.0f;
    Vec3f volumePos{0.0f, 0.0f, 0.0f};
    Vec3f volumeScale{1.0f, 1.0f, 1.0f};
    Vec3f volumeRotDeg{0.0f, 0.0f, 0.0f};
    float volumeTempScale = 2800.0f;
    float volumeBlackbodyIntensity = 0.0f;
};

void FinalizeLoadedScene(SceneData* outScene);
bool ApplyLightingOverrides(const SceneLightingCliOverrides& opt, SceneData* sceneData);
bool LoadSceneFromFile(const std::string& path, SceneData* outScene);
bool AppendSceneFromFile(const std::string& path, SceneData* targetScene);
bool LoadScenesFromFiles(const std::vector<std::string>& paths, SceneData* outScene);

} // namespace pbrt
