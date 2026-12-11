#pragma once

#include "scene/builtin_scenes.hpp"
#include "scene/scene.hpp"
#include "scene/subdiv_displace.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace pbrt {

struct CameraCliOverrides {
    int cameraIdx = -1;
    bool hasCamPos = false;
    Vec3f camPos{0.0f};
    bool hasCamLookAt = false;
    Vec3f camLookAt{0.0f};
    bool hasCamUp = false;
    Vec3f camUp{0.0f, 1.0f, 0.0f};
    bool hasCamFov = false;
    float camFov = 42.0f;
    bool hasLensRadius = false;
    float lensRadius = 0.0f;
    bool hasFocalDistance = false;
    float focalDistance = 1e6f;
    float shutterTime = 0.0f;
    float shutterOpen = 0.0f;
    float shutterClose = 0.0f;
    bool hasShutterOpen = false;
    bool hasShutterClose = false;
    uint32_t motionSteps = 2u;
    int apertureBlades = 0;
    float vignetteStrength = 0.0f;
    uint32_t lensPresetId = 0u;
    bool hasCameraType = false;
    CameraType cameraType = CameraType::kPerspective;
    std::string lensFile;
    bool hasSensorWidthMm = false;
    float sensorWidthMm = 36.0f;
    std::string apertureMapPath;
    float shiftX = 0.0f;
    float shiftY = 0.0f;
    float tiltXDeg = 0.0f;
    float tiltYDeg = 0.0f;
    float radialK1 = 0.0f;
    float radialK2 = 0.0f;
    float catsEyeStrength = 0.0f;
    bool hasFisheyeFov = false;
    float fisheyeFovDeg = 180.0f;
    bool hasIpd = false;
    float interocularDist = 0.065f;
};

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

struct SceneGeometryCliOverrides {
    uint32_t subdivLevels = 0u;
    std::string subdivScheme = "catmullclark";
    bool adaptiveSubdiv = false;
    float adaptiveTargetPx = 4.0f;
    std::string displacementMap;
    float displacementScale = 0.1f;
    float displacementMidlevel = 0.5f;
    bool displacementVector = false;
    std::string animClip;
    std::string skinningMode = "lbs";
    std::string bvhBuilder = "embree";
};

struct SceneSessionLoadParams {
    BuiltinSceneId builtinScene = BuiltinSceneId::kCornell;
    std::vector<std::string> sceneFiles;
    SceneLightingCliOverrides lighting;
    CameraCliOverrides camera;
    SceneGeometryCliOverrides geometry;
    float animTime = 0.0f;
    uint32_t width = 1280u;
    uint32_t height = 720u;
    bool widthSpecified = false;
    bool heightSpecified = false;
    std::string bvhCachePath;
    bool fallbackToBuiltinOnError = false;
};

struct PreparedSceneSession {
    SceneData scene;
    CameraParams camera;
    int activeCameraIdx = 0;
    uint32_t renderWidth = 1280u;
    uint32_t renderHeight = 720u;
    std::string resolvedBvhCachePath;
    bool useGpuLbvh = false;
};

SubdivScheme ParseSubdivScheme(const std::string& name);
SkinningMode ParseSkinningMode(const std::string& name);
bool LoadAndPrepareScene(const SceneSessionLoadParams& params, PreparedSceneSession* out,
                         SceneData* outPreSubdivSnapshot = nullptr);

bool AttachIESProfileToLight(SceneData* scene, GpuPunctualLight* pl, const std::string& iesPath,
                             const std::string& baseDir = "", float tiltDeg = 0.0f,
                             bool normalizeFlux = false);
bool AttachGoboTextureToLight(SceneData* scene, GpuPunctualLight* pl, const std::string& goboPath,
                              bool hasCustomAspect = false, float customAspect = 1.0f,
                              float rollDeg = 0.0f, bool ensureSpotCone = true,
                              float defaultFovDeg = 45.0f);

void FinalizeLoadedScene(SceneData* outScene);
void ApplyCameraCliOverrides(const CameraCliOverrides& opt, CameraParams* cam);
bool ApplyLightingOverrides(const SceneLightingCliOverrides& opt, SceneData* sceneData);
void ApplySceneAnimationOverrides(SceneData* scene, const SceneGeometryCliOverrides& ov);
bool ApplySceneGeometryOverrides(SceneData* scene, const SceneGeometryCliOverrides& ov,
                                 uint32_t viewportHeight = 720u);
bool LoadSceneFromFile(const std::string& path, SceneData* outScene);
bool AppendSceneFromFile(const std::string& path, SceneData* targetScene);
bool LoadScenesFromFiles(const std::vector<std::string>& paths, SceneData* outScene);

} // namespace pbrt
