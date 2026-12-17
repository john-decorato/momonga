#pragma once

#include "core/enum_descriptors.hpp"
#include "gpu/wavefront_integrator.hpp"
#include "scene/builtin_scenes.hpp"
#include "scene/scene.hpp"
#include "scene/subdiv_displace.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace pbrt {

inline constexpr std::array<EnumDescriptor<IntegratorType, 2>, 2> kIntegratorTypeDescriptors = {{
    {IntegratorType::kPath, "path", "Path Tracer", {"pt", "pathtracer"}},
    {IntegratorType::kSppm, "sppm", "SPPM (Photon Mapping)", {"photon", "photons"}},
}};

inline constexpr std::array<EnumDescriptor<SubdivScheme, 3>, 3> kSubdivSchemeDescriptors = {{
    {SubdivScheme::kCatmullClark,
     "catmullclark",
     "Catmull-Clark",
     {"catmull-clark", "catmull_clark", "cc"}},
    {SubdivScheme::kLoop, "loop", "Loop", {}},
    {SubdivScheme::kNone, "none", "None", {}},
}};

inline constexpr std::array<EnumDescriptor<SkinningMode, 4>, 2> kSkinningModeDescriptors = {{
    {SkinningMode::kLinearBlend,
     "lbs",
     "Linear Blend (LBS)",
     {"linear-blend", "linear_blend", "linear"}},
    {SkinningMode::kDualQuaternion,
     "dqs",
     "Dual Quaternion (DQS)",
     {"dual-quat", "dual_quat", "dualquat", "dq"}},
}};

inline constexpr std::array<EnumDescriptor<CameraType, 3>, 6> kCameraTypeDescriptors = {{
    {CameraType::kPerspective, "perspective", "Perspective", {"persp"}},
    {CameraType::kOrthographic, "orthographic", "Orthographic", {"ortho"}},
    {CameraType::kEnvironment, "environment", "Environment", {"env"}},
    {CameraType::kRealistic, "realistic", "Realistic", {}},
    {CameraType::kFisheye, "fisheye", "Fisheye", {}},
    {CameraType::kSphericalStereo,
     "spherical-stereo",
     "Spherical Stereo (ODS)",
     {"ods", "spherical", "sphericalstereo"}},
}};

inline constexpr std::array<EnumDescriptor<PhaseFunctionType, 3>, 5> kPhaseFunctionTypeDescriptors =
    {{
        {PhaseFunctionType::kHenyeyGreenstein,
         "hg",
         "Henyey-Greenstein",
         {"henyey-greenstein", "henyey_greenstein"}},
        {PhaseFunctionType::kDualHenyeyGreenstein,
         "dual-hg",
         "Dual Henyey-Greenstein",
         {"dual_hg", "dualhg"}},
        {PhaseFunctionType::kRayleigh, "rayleigh", "Rayleigh", {}},
        {PhaseFunctionType::kMie, "mie", "Mie", {}},
        {PhaseFunctionType::kHgDraine, "hg-draine", "HG-Draine", {"hg_draine", "draine"}},
    }};

struct CameraCliOverrides {
    std::optional<int> cameraIdx;
    std::optional<Vec3f> camPos;
    std::optional<Vec3f> camLookAt;
    std::optional<Vec3f> camUp;
    std::optional<float> camFov;
    std::optional<float> lensRadius;
    std::optional<float> focalDistance;
    float shutterTime = 0.0f;
    std::optional<float> shutterOpen;
    std::optional<float> shutterClose;
    uint32_t motionSteps = 2u;
    int apertureBlades = 0;
    std::optional<float> apertureRotationDeg;
    float vignetteStrength = 0.0f;
    uint32_t lensPresetId = 0u;
    std::optional<CameraType> cameraType;
    std::string lensFile;
    std::optional<float> focalLengthMm;
    std::optional<float> sensorWidthMm;
    std::string apertureMapPath;
    float shiftX = 0.0f;
    float shiftY = 0.0f;
    float tiltXDeg = 0.0f;
    float tiltYDeg = 0.0f;
    float radialK1 = 0.0f;
    float radialK2 = 0.0f;
    float catsEyeStrength = 0.0f;
    std::optional<float> fisheyeFovDeg;
    std::optional<float> interocularDist;
};

struct SceneLightingCliOverrides {
    std::string envMapPath;
    std::optional<float> envIntensity;
    std::optional<float> envRotDeg;
    std::optional<Vec3f> envTint;
    std::optional<Vec3f> envRotEulerDeg;
    std::vector<GpuPortalLight> portals;
    std::optional<float> skyIntensity;
    std::optional<Vec3f> sunDir;
    std::optional<Vec3f> sunColor;
    std::optional<float> sunIntensity;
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
    std::optional<float> goboAspect;
    float goboRollDeg = 0.0f;
    float goboIntensity = 10.0f;
    Vec3f goboColor{1.0f, 1.0f, 1.0f};
    bool physicalSky = false;
    std::optional<float> sunElevationDeg;
    std::optional<float> sunAzimuthDeg;
    std::optional<float> skyTurbidity;
    std::optional<Vec3f> skyGroundAlbedo;
    std::optional<float> skyOzone;
    std::optional<float> skyAerosol;
    std::optional<float> skyAltitude;
    std::optional<float> skySunRadius;
    std::optional<float> skySunIntensity;
    std::optional<bool> skyAerial;
    std::optional<float> skyAerialScale;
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
    bool hideEnvCamera = false;
    std::vector<uint32_t> holdoutMaterials;
    std::vector<uint32_t> shadowCatcherMaterials;

    bool HasSunOverride() const {
        return sunDir.has_value() || sunColor.has_value() || sunIntensity.has_value();
    }
};

struct SceneGeometryCliOverrides {
    uint32_t subdivLevels = 0u;
    SubdivScheme subdivScheme = SubdivScheme::kCatmullClark;
    bool adaptiveSubdiv = false;
    float adaptiveTargetPx = 4.0f;
    std::string displacementMap;
    float displacementScale = 0.1f;
    float displacementMidlevel = 0.5f;
    bool displacementVector = false;
    std::string animClip;
    SkinningMode skinningMode = SkinningMode::kLinearBlend;
    std::string bvhBuilder = "embree";
};

struct SceneLoaderOptions {
    std::optional<int> gltfSceneIndex;
    std::string gltfVariant;
    bool plySmoothNormals = false;
    float pointRadius = 0.01f;
};

struct SceneSessionLoadParams {
    BuiltinSceneId builtinScene = BuiltinSceneId::kCornell;
    std::vector<std::string> sceneFiles;
    SceneLightingCliOverrides lighting;
    CameraCliOverrides camera;
    SceneGeometryCliOverrides geometry;
    SceneLoaderOptions loader;
    float animTime = 0.0f;
    std::optional<uint32_t> width;
    std::optional<uint32_t> height;
    std::string bvhCachePath;
    std::string assetsDir;
    std::string cacheDir;
    bool fallbackToBuiltinOnError = false;
};

struct PreparedSceneSession {
    SceneData scene;
    uint32_t renderWidth = 1280u;
    uint32_t renderHeight = 720u;
    std::string resolvedBvhCachePath;
    bool useGpuLbvh = false;
};

bool LoadAndPrepareScene(const SceneSessionLoadParams& params, PreparedSceneSession* out,
                         SceneData* outPreSubdivSnapshot = nullptr);

bool AttachIESProfileToLight(SceneData* scene, GpuPunctualLight* pl, const std::string& iesPath,
                             const std::string& baseDir = "", float tiltDeg = 0.0f,
                             bool normalizeFlux = false);
bool AttachGoboTextureToLight(SceneData* scene, GpuPunctualLight* pl, const std::string& goboPath,
                              std::optional<float> customAspect = std::nullopt,
                              float rollDeg = 0.0f, bool ensureSpotCone = true,
                              float defaultFovDeg = 45.0f);

void FinalizeLoadedScene(SceneData* outScene);
void ApplyCameraCliOverrides(const CameraCliOverrides& opt, CameraParams* cam,
                             uint32_t renderWidth = 0u, uint32_t renderHeight = 0u);
bool ApplyLightingOverrides(const SceneLightingCliOverrides& opt, SceneData* sceneData);
void ApplySceneAnimationOverrides(SceneData* scene, const SceneGeometryCliOverrides& ov);
bool ApplySceneGeometryOverrides(SceneData* scene, const SceneGeometryCliOverrides& ov,
                                 uint32_t viewportHeight = 720u);
bool LoadSceneFromFile(const std::string& path, SceneData* outScene,
                       const SceneLoaderOptions& opts = {});
bool AppendSceneFromFile(const std::string& path, SceneData* targetScene,
                         const SceneLoaderOptions& opts = {});
bool LoadScenesFromFiles(const std::vector<std::string>& paths, SceneData* outScene,
                         const SceneLoaderOptions& opts = {});

} // namespace pbrt
