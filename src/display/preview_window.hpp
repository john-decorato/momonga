#pragma once

#include "accel/intersect_backend.hpp"
#include "core/enum_descriptors.hpp"
#include "core/math.cuh"
#include "denoise/denoiser.hpp"
#include "display/image_io.hpp"
#include "display/introspection.hpp"
#include "gpu/wavefront_integrator.hpp"
#include "lights/light_bvh.cuh"
#include "scene/builtin_scenes.hpp"
#include "scene/scene_loader.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace pbrt {

inline constexpr std::array<EnumDescriptor<SamplerType, 2>, 3> kSamplerTypeDescriptors = {{
    {SamplerType::kZSobol, "zsobol", "ZSobol (Blue Noise)", {"z-sobol", "z_sobol"}},
    {SamplerType::kOwenSobol, "owen-sobol", "Owen Sobol", {"sobol", "owen_sobol"}},
    {SamplerType::kIndependent, "independent", "Independent", {"indep"}},
}};

inline constexpr std::array<EnumDescriptor<PixelFilterType, 2>, 4> kPixelFilterTypeDescriptors = {{
    {PixelFilterType::kBox, "box", "Box", {}},
    {PixelFilterType::kGaussian, "gaussian", "Gaussian", {}},
    {PixelFilterType::kMitchell, "mitchell", "Mitchell", {}},
    {PixelFilterType::kBlackmanHarris,
     "blackman-harris",
     "Blackman-Harris",
     {"bh", "blackman_harris"}},
}};

inline constexpr std::array<EnumDescriptor<TonemapMode, 2>, 5> kTonemapModeDescriptors = {{
    {TonemapMode::kACES, "aces", "ACES Filmic", {}},
    {TonemapMode::kReinhard, "reinhard", "Reinhard", {}},
    {TonemapMode::kLinearClamp, "linear", "Linear Clamp", {"linear-clamp", "linear_clamp"}},
    {TonemapMode::kAgX, "agx", "AgX", {}},
    {TonemapMode::kPBRNeutral, "pbr-neutral", "PBR Neutral", {"neutral", "pbr_neutral"}},
}};

inline constexpr std::array<EnumDescriptor<AOVViewMode, 2>, 18> kAovViewModeDescriptors = {{
    {AOVViewMode::kBeauty, "beauty", "Beauty", {}},
    {AOVViewMode::kDenoised, "denoised", "Denoised", {}},
    {AOVViewMode::kAlbedo, "albedo", "Albedo AOV", {}},
    {AOVViewMode::kNormal, "normal", "Normal AOV", {}},
    {AOVViewMode::kDepth, "depth", "Depth Z", {}},
    {AOVViewMode::kWorldPos, "world-pos", "World Pos", {"worldpos", "pos"}},
    {AOVViewMode::kRoughness, "roughness", "Roughness", {}},
    {AOVViewMode::kMetallic, "metallic", "Metallic", {}},
    {AOVViewMode::kObjectId, "object-id", "Object ID", {"objectid", "object_id"}},
    {AOVViewMode::kDirect, "direct", "Direct", {}},
    {AOVViewMode::kIndirect, "indirect", "Indirect", {}},
    {AOVViewMode::kMotionVec, "motion", "Motion Vec", {"motion-vec", "motion_vec"}},
    {AOVViewMode::kSampleCount, "samples", "Sample Count", {"sample-count", "sample_count"}},
    {AOVViewMode::kAdaptiveError, "error", "Adaptive Error", {"adaptive-error", "adaptive_error"}},
    {AOVViewMode::kVolume, "volume", "Volume", {}},
    {AOVViewMode::kVolumeScatter,
     "volume-scatter",
     "Volume Scatter",
     {"volumescatter", "volume_scatter"}},
    {AOVViewMode::kAlpha, "alpha", "Alpha", {}},
    {AOVViewMode::kShadowCatcher,
     "shadow-catcher",
     "Shadow Catcher",
     {"shadowcatcher", "shadow_catcher"}},
}};

struct RenderDirectiveOverrides {
    bool maxDepth = false;
    bool sampler = false;
    bool filter = false;
    bool filterRadius = false;
    bool filterSigma = false;
    bool filterB = false;
    bool filterC = false;
    bool exposure = false;
    bool restir = false;
    bool cropWindow = false;
    bool regularize = false;
    bool integrator = false;
};

struct LaunchOptions {
    BuiltinSceneId initialScene = BuiltinSceneId::kCornell;
    std::vector<std::string> sceneFiles;
    SceneLightingCliOverrides lighting;
    CameraCliOverrides camera;
    SceneGeometryCliOverrides geometryOverrides;
    SceneLoaderOptions loader;
    std::optional<uint32_t> width;
    std::optional<uint32_t> height;
    uint32_t maxTexRes = 0;
    bool enableDenoise = false;
    bool aovExplicit = false;
    DenoiserBackendPref denoiserPref = DenoiserBackendPref::kAuto;
    RayTraceBackend backend = RayTraceBackend::kAuto;
    std::string bvhCachePath;
    std::string assetsDir;
    std::string cacheDir;
    float animTime = 0.0f;
    RenderSettings render;
    RenderDirectiveOverrides directiveOverrides;
    ExrWriteOptions exrOptions{};
    bool png16 = false;
    int jpegQuality = 92;
    IntrospectionOptions introspection{};
};

struct MaterialInspectorEntry {
    uint32_t id = 0u;
    std::string name;
    MaterialType type = MaterialType::kMatte;
    Vec3f albedo{0.8f, 0.8f, 0.8f};
    float roughness = 0.0f;
    float metallic = 0.0f;
    float ior = 1.5f;
    float clearcoat = 0.0f;
    Vec3f emissionColor{0.0f, 0.0f, 0.0f};
    float emissionScale = 1.0f;
    float transmissionWeight = 0.0f;
    float subsurfaceWeight = 0.0f;
};

struct PunctualLightInspectorEntry {
    uint32_t index = 0u;
    PunctualLightType type = PunctualLightType::kPoint;
    Point3f position{0.0f, 0.0f, 0.0f};
    Vec3f direction{0.0f, -1.0f, 0.0f};
    Vec3f color{1.0f, 1.0f, 1.0f};
    float intensity = 1.0f;
    float radius = 0.0f;
    float spotCosOuter = 0.0f;
    float spotCosInner = 0.0f;
};

enum class RenderCommandType : uint8_t {
    kLoadBuiltin,
    kLoadFile,
    kAppendFile,
    kLoadEnv,
    kSwitchBackend,
    kSwitchDenoiser,
    kSetAnimTime,
    kApplySubdivDisplace,
    kUpdatePhysicalSky,
    kUpdateFog,
    kUpdateMaterial,
    kUpdateLight,
    kSavePng,
    kSaveExr,
    kSaveMultiLayerExr,
};

struct RenderCommand {
    RenderCommandType type = RenderCommandType::kLoadBuiltin;
    BuiltinSceneId builtinId = BuiltinSceneId::kCornell;
    RayTraceBackend backend = RayTraceBackend::kAuto;
    DenoiserBackendPref denoiserPref = DenoiserBackendPref::kAuto;
    std::string path;
    std::string envPath;
    uint32_t maxTexRes = 0u;
    bool useBvhCache = false;
    float animTime = 0.0f;
    uint64_t animFrameGen = 0u;
    int animClipIdx = -1;
    int skinningMode = -1;
    SceneGeometryCliOverrides geometryOverrides{};
    bool usePhysicalSky = false;
    PhysicalSkyParams physicalSky{};
    float fogDensity = 0.0f;
    float fogG = 0.3f;
    PhaseFunctionType fogPhase = PhaseFunctionType::kHenyeyGreenstein;
    uint32_t materialId = 0u;
    MaterialInspectorEntry materialEdit{};
    bool materialEmissionChanged = false;
    uint32_t lightIndex = 0u;
    PunctualLightInspectorEntry lightEdit{};
    bool addNewLight = false;
};

inline void PushCoalescedCommand(std::deque<RenderCommand>* queue, RenderCommand cmd) {
    if (queue == nullptr) return;
    auto isSameCoalescable = [&](const RenderCommand& existing) -> bool {
        if (existing.type != cmd.type) return false;
        switch (cmd.type) {
        case RenderCommandType::kSetAnimTime:
        case RenderCommandType::kUpdatePhysicalSky:
        case RenderCommandType::kUpdateFog:
            return true;
        case RenderCommandType::kUpdateMaterial:
            return existing.materialId == cmd.materialId;
        case RenderCommandType::kUpdateLight:
            return !cmd.addNewLight && !existing.addNewLight &&
                   existing.lightIndex == cmd.lightIndex;
        default:
            return false;
        }
    };
    auto isSceneBarrier = [](RenderCommandType t) {
        return t == RenderCommandType::kLoadBuiltin || t == RenderCommandType::kLoadFile ||
               t == RenderCommandType::kAppendFile;
    };
    for (auto it = queue->rbegin(); it != queue->rend(); ++it) {
        if (isSameCoalescable(*it)) {
            if (cmd.type == RenderCommandType::kUpdateMaterial) {
                cmd.materialEmissionChanged =
                    cmd.materialEmissionChanged || it->materialEmissionChanged;
            }
            *it = std::move(cmd);
            return;
        }
        if (isSceneBarrier(it->type)) {
            break;
        }
    }
    queue->push_back(std::move(cmd));
}

struct SceneInfo {
    uint64_t sceneRevision = 0;
    bool resetCameraOnRevision = true;
    uint32_t initialRenderWidth = 0;
    uint32_t initialRenderHeight = 0;
    RenderSettings initialSettings{};
    bool hasInitialSettings = false;
    std::string sceneName = "Loading...";
    BVHStats bvhStats{};
    bool isTwoLevel = false;
    uint32_t instanceCount = 0;
    uint32_t uniqueTriCount = 0;
    uint32_t lightCount = 0;
    uint32_t punctualLightCount = 0;
    uint32_t areaLightCount = 0;
    uint32_t textureCount = 0;
    size_t textureVramBytes = 0;
    bool hasEnvMap = false;
    bool enableSky = false;
    bool usePhysicalSky = false;
    PhysicalSkyParams physicalSky{};
    float fogDensity = 0.0f;
    float fogG = 0.3f;
    PhaseFunctionType fogPhase = PhaseFunctionType::kHenyeyGreenstein;
    float nativeAspectRatio = 16.0f / 9.0f;
    std::vector<NamedCamera> cameras;
    int preferredCamIdx = 0;
    bool loadedFromCache = false;
    bool usingOptix = false;
    bool hasAnimation = false;
    float animDuration = 2.0f;
    std::vector<std::string> animClipNames;
    int activeAnimClip = 0;
    int skinningMode = 0;
    std::string backendName = "CWBVH8";
    float envIntensity = 1.0f;
    float envRotDeg = 0.0f;
    std::string envMapPath;
    std::vector<std::string> objectNames;
    std::vector<MaterialInspectorEntry> materialEntries;
    std::vector<PunctualLightInspectorEntry> punctualLights;

    const CameraParams& ActiveCamera() const {
        if (!cameras.empty()) {
            const size_t idx =
                (preferredCamIdx >= 0 && static_cast<size_t>(preferredCamIdx) < cameras.size())
                    ? static_cast<size_t>(preferredCamIdx)
                    : 0u;
            return cameras[idx].params;
        }
        static const CameraParams kFallbackCamera{};
        return kFallbackCamera;
    }
};

struct TelemetryData {
    uint32_t completedSpp = 0;
    uint32_t activeWidth = 0;
    uint32_t activeHeight = 0;
    uint32_t activeTileIdx = 0;
    uint32_t activeTileCount = 1;
    int activeBounce = 0;
    int maxBounce = 0;
    std::string modeLabel = "Loading";
    float lastSliceMs = 0.0f;
    float estFullResMs = 0.0f;
    float mraysPerSec = 0.0f;
    std::string denoiseBackend = "None";
    float denoiseMs = 0.0f;
    bool hasDenoised = false;
    bool isBusyLoading = true;
    uint32_t convergedPixels = 0u;
    uint32_t totalPixels = 0u;
    bool allConverged = false;
    float elapsedPassSec = 0.0f;
    uint64_t completedAnimFrameGen = 0u;
    std::string exportMsg;
    uint64_t exportMsgGen = 0;
};

struct CoarseTileStepResult {
    bool tileFinished = false;
    bool sampleFinished = false;
    uint32_t reportedTileIdx = 0u;
    uint32_t reportedTileCount = 0u;
    float finishedSampleMs = 0.0f;
    float sampleMrays = 0.0f;
};

struct ProgressiveRenderSession {
    using Clock = std::chrono::steady_clock;

    static constexpr float kScaleLadder[7] = {1.0f, 0.75f, 0.5f, 0.375f, 0.25f, 0.1875f, 0.125f};
    static constexpr int kNumScales = 7;
    static constexpr auto kSettleDelay = std::chrono::milliseconds(150);
    static constexpr auto kDenoiseSettleDelay = std::chrono::milliseconds(250);
    static constexpr auto kPublishInterval = std::chrono::milliseconds(33);

    uint32_t fullWidth = 0u;
    uint32_t fullHeight = 0u;
    uint32_t activeWidth = 0u;
    uint32_t activeHeight = 0u;

    int scaleIdx = 2;
    int fastInteractiveStreak = 0;
    float emaFullResMs = 0.0f;
    bool hasFullResTiming = false;
    float emaBounceMs = 0.0f;
    bool hasBounceTiming = false;
    float emaInterMs = 0.0f;
    bool hasInterTiming = false;

    bool inInteractiveMode = false;
    uint32_t completedSpp = 0u;
    bool hasDenoised = false;
    bool hasTemporalDenoise = false;
    uint32_t lastDenoisedSpp = 0u;
    Clock::time_point lastDenoiseTime = Clock::now();
    Clock::time_point lastPublishTime = Clock::now() - std::chrono::seconds(1);
    double activePassSec = 0.0;
    Clock::time_point activeRunStart = Clock::now();
    bool timingActive = false;
    bool filmDirtyForResolve = false;
    bool hasPendingTilePublish = false;

    int currentDepth = 0;
    float sampleGpuMsAccum = 0.0f;
    uint64_t sampleRaysAccum = 0ull;

    std::vector<RenderTile> tilePlan;
    uint32_t currentTileIdx = 0u;
    int tileDepth = 0;
    std::vector<RenderTile> interactiveTiles;
    uint32_t interactiveTileIdx = 0u;

    uint32_t convergedPixels = 0u;
    uint32_t totalPixels = 0u;
    bool allConverged = false;

    static std::vector<RenderTile> BuildCenterOutTiles(uint32_t width, uint32_t height,
                                                       uint32_t tileW, uint32_t tileH) {
        std::vector<RenderTile> tiles;
        if (width == 0u || height == 0u || tileW == 0u || tileH == 0u) return tiles;

        for (uint32_t y = 0u; y < height; y += tileH) {
            uint32_t h = std::min(tileH, height - y);
            for (uint32_t x = 0u; x < width; x += tileW) {
                uint32_t w = std::min(tileW, width - x);
                tiles.push_back(RenderTile{x, y, w, h});
            }
        }

        float cxImg = static_cast<float>(width) * 0.5f;
        float cyImg = static_cast<float>(height) * 0.5f;
        std::sort(tiles.begin(), tiles.end(),
                  [cxImg, cyImg](const RenderTile& a, const RenderTile& b) {
                      float ax = static_cast<float>(a.x) + static_cast<float>(a.w) * 0.5f - cxImg;
                      float ay = static_cast<float>(a.y) + static_cast<float>(a.h) * 0.5f - cyImg;
                      float bx = static_cast<float>(b.x) + static_cast<float>(b.w) * 0.5f - cxImg;
                      float by = static_cast<float>(b.y) + static_cast<float>(b.h) * 0.5f - cyImg;
                      return (ax * ax + ay * ay) < (bx * bx + by * by);
                  });
        return tiles;
    }

    static uint32_t AlignEvenClamp(uint32_t v, uint32_t minVal, uint32_t maxVal) {
        uint32_t clamped = std::clamp(v, minVal, maxVal);
        if (clamped > 2u && (clamped & 1u) != 0u && clamped - 1u >= minVal) {
            clamped -= 1u;
        }
        return clamped;
    }

    void ConfigureFullResolution(uint32_t w, uint32_t h) {
        fullWidth = w;
        fullHeight = h;
        activeWidth = w;
        activeHeight = h;
        totalPixels = w * h;
    }

    void ResetTimings(bool resetInteractive) {
        hasFullResTiming = false;
        emaFullResMs = 0.0f;
        hasBounceTiming = false;
        emaBounceMs = 0.0f;
        if (resetInteractive) {
            hasInterTiming = false;
            emaInterMs = 0.0f;
        }
    }

    void ResetProgress(bool resetTemporal = true, bool clearInteractiveTiles = true) {
        completedSpp = 0u;
        hasDenoised = false;
        if (resetTemporal) {
            hasTemporalDenoise = false;
        }
        lastDenoisedSpp = 0u;
        filmDirtyForResolve = false;
        hasPendingTilePublish = false;
        currentDepth = 0;
        sampleGpuMsAccum = 0.0f;
        sampleRaysAccum = 0ull;
        tilePlan.clear();
        currentTileIdx = 0u;
        tileDepth = 0;
        convergedPixels = 0u;
        allConverged = false;
        interactiveTileIdx = 0u;
        if (clearInteractiveTiles) {
            interactiveTiles.clear();
            inInteractiveMode = false;
        }
        ResetPassTimer(Clock::now(), true);
    }

    void ResetForSceneChange(bool resetTimings) {
        if (resetTimings) {
            ResetTimings(true);
        }
        ResetProgress(true, true);
        activeWidth = fullWidth;
        activeHeight = fullHeight;
        totalPixels = fullWidth * fullHeight;
        ResetPassTimer(Clock::now(), true);
    }

    void ResetPassTimer(Clock::time_point now = Clock::now(), bool startActive = true) {
        activePassSec = 0.0;
        activeRunStart = now;
        timingActive = startActive;
    }

    void PausePassTimer(Clock::time_point now = Clock::now()) {
        if (!timingActive) return;
        activePassSec += std::max(0.0, std::chrono::duration<double>(now - activeRunStart).count());
        timingActive = false;
    }

    void ResumePassTimer(Clock::time_point now = Clock::now()) {
        if (timingActive) return;
        activeRunStart = now;
        timingActive = true;
    }

    void ResetDenoiserState() {
        hasDenoised = false;
        hasTemporalDenoise = false;
        lastDenoisedSpp = 0u;
    }

    bool AtSampleBoundary() const { return currentDepth == 0 && tilePlan.empty(); }

    bool HasReachedTargetSpp(uint32_t targetSpp) const {
        return targetSpp > 0u && completedSpp >= targetSpp;
    }

    float ElapsedPassSec(Clock::time_point now) const {
        double total = activePassSec;
        if (timingActive) {
            total += std::max(0.0, std::chrono::duration<double>(now - activeRunStart).count());
        }
        return static_cast<float>(std::max(0.0, total));
    }

    bool HasReachedTimeLimit(float maxTimeSec, Clock::time_point now) const {
        return maxTimeSec > 0.0f && std::isfinite(maxTimeSec) && ElapsedPassSec(now) >= maxTimeSec;
    }

    bool NeedsFullResPromotionForExport() const {
        return inInteractiveMode || activeWidth != fullWidth || activeHeight != fullHeight ||
               completedSpp == 0u;
    }

    int MaxScaleIdxFor(float minInteractiveScale) const {
        int maxIdx = kNumScales - 1;
        for (int i = 0; i < kNumScales; ++i) {
            if (kScaleLadder[i] + 1e-4f >= minInteractiveScale) {
                maxIdx = i;
            }
        }
        return maxIdx;
    }

    void ComputeInteractiveResolution(float minInteractiveScale, uint32_t* outW, uint32_t* outH) {
        int maxScaleIdx = MaxScaleIdxFor(minInteractiveScale);
        scaleIdx = std::clamp(scaleIdx, 0, maxScaleIdx);
        float scale = kScaleLadder[scaleIdx];
        uint32_t minW = std::min(fullWidth, 160u);
        uint32_t minH = std::min(fullHeight, 90u);
        *outW = AlignEvenClamp(static_cast<uint32_t>(static_cast<float>(fullWidth) * scale), minW,
                               fullWidth);
        *outH = AlignEvenClamp(static_cast<uint32_t>(static_cast<float>(fullHeight) * scale), minH,
                               fullHeight);
    }

    void BeginInteractivePass(uint32_t iw, uint32_t ih, float targetSliceMs) {
        inInteractiveMode = true;
        activeWidth = iw;
        activeHeight = ih;
        ResetProgress(false, false);

        float targetInterMs = std::min(targetSliceMs, 10.0f);
        if (hasInterTiming && emaInterMs > targetInterMs * 1.5f) {
            uint32_t tCount = std::clamp(
                static_cast<uint32_t>(std::ceil(emaInterMs / std::max(1.0f, targetInterMs))), 2u,
                16u);
            float aspect =
                static_cast<float>(activeWidth) / static_cast<float>(std::max(1u, activeHeight));
            uint32_t ty = std::max(1u, static_cast<uint32_t>(std::round(std::sqrt(
                                           static_cast<float>(tCount) / std::max(0.1f, aspect)))));
            uint32_t tx = std::max(1u, (tCount + ty - 1u) / ty);
            uint32_t tw = std::max(32u, ((activeWidth + tx - 1u) / tx + 15u) & ~15u);
            uint32_t th = std::max(32u, ((activeHeight + ty - 1u) / ty + 15u) & ~15u);
            interactiveTiles = BuildCenterOutTiles(activeWidth, activeHeight, tw, th);
        } else {
            interactiveTiles = {RenderTile{0u, 0u, activeWidth, activeHeight}};
        }
        interactiveTileIdx = 0u;
    }

    bool RecordInteractiveTileSample(const RenderTile& tile, float gpuTimeMs, float targetSliceMs,
                                     float minInteractiveScale) {
        float frac = static_cast<float>(tile.w * tile.h) /
                     static_cast<float>(std::max(1u, activeWidth * activeHeight));
        float fullInterMs = (frac > 1e-6f) ? (gpuTimeMs / frac) : gpuTimeMs;
        emaInterMs = hasInterTiming ? (0.6f * emaInterMs + 0.4f * fullInterMs) : fullInterMs;
        hasInterTiming = true;

        int maxScaleIdx = MaxScaleIdxFor(minInteractiveScale);
        float targetInterMs = std::min(targetSliceMs, 10.0f);
        if (fullInterMs > targetInterMs * 1.35f && scaleIdx < maxScaleIdx) {
            ++scaleIdx;
            fastInteractiveStreak = 0;
        } else if (fullInterMs < targetInterMs * 0.55f && scaleIdx > 0) {
            if (++fastInteractiveStreak >= 3) {
                --scaleIdx;
                fastInteractiveStreak = 0;
            }
        } else {
            fastInteractiveStreak = 0;
        }

        ++interactiveTileIdx;
        if (interactiveTileIdx >= interactiveTiles.size()) {
            ++completedSpp;
            return true;
        }
        return false;
    }

    static constexpr uint32_t kMaxInteractiveRefineSpp = 4u;

    bool TryStartInteractiveRefinement() {
        if (completedSpp < kMaxInteractiveRefineSpp && interactiveTiles.size() == 1u) {
            interactiveTileIdx = 0u;
            return true;
        }
        return false;
    }

    void BeginFullResPass() {
        inInteractiveMode = false;
        activeWidth = fullWidth;
        activeHeight = fullHeight;
        totalPixels = fullWidth * fullHeight;
        ResetProgress(false, true);
        ResetPassTimer(Clock::now(), true);
    }

    bool ShouldDenoiseNow(bool enableDenoise, bool denoiserReady, bool usingOptix,
                          bool denoiseToggledOn, Clock::time_point now,
                          Clock::time_point lastInteractTime) const {
        if (!enableDenoise || !denoiserReady || !AtSampleBoundary() || completedSpp < 1u) {
            return false;
        }
        auto activeDenoiseDelay = usingOptix ? std::chrono::milliseconds(0) : kDenoiseSettleDelay;
        if ((now - lastInteractTime) < activeDenoiseDelay) {
            return false;
        }
        bool atMilestone =
            usingOptix ? ((completedSpp == 1u) || (completedSpp == 2u) || (completedSpp == 4u) ||
                          (completedSpp == 8u) || (completedSpp == 16u) ||
                          (completedSpp - lastDenoisedSpp >= 4u &&
                           (now - lastDenoiseTime) >= std::chrono::milliseconds(200)))
                       : ((completedSpp == 1u) || (completedSpp == 4u) || (completedSpp == 8u) ||
                          (completedSpp == 16u) ||
                          (completedSpp - lastDenoisedSpp >= 16u &&
                           (now - lastDenoiseTime) >= std::chrono::milliseconds(1000)));
        return !hasDenoised || denoiseToggledOn || (completedSpp > lastDenoisedSpp && atMilestone);
    }

    void RecordDenoiseSuccess(Clock::time_point now) {
        hasDenoised = true;
        hasTemporalDenoise = true;
        lastDenoisedSpp = completedSpp;
        lastDenoiseTime = now;
        lastPublishTime = now;
        hasPendingTilePublish = false;
    }

    bool ShouldPublishFullFrame(Clock::time_point now, bool force = false) const {
        return force || completedSpp <= 2u || (now - lastPublishTime) >= kPublishInterval;
    }

    void MarkPublished(Clock::time_point now) {
        lastPublishTime = now;
        filmDirtyForResolve = false;
        hasPendingTilePublish = false;
    }

    bool ShouldRunColdStart() const { return !hasFullResTiming && AtSampleBoundary(); }

    bool ShouldUseTier1FullFrame(float targetSliceMs) const {
        return hasFullResTiming && AtSampleBoundary() && emaFullResMs <= targetSliceMs;
    }

    bool ShouldUseTier2BounceSlice(float targetSliceMs) const {
        return tilePlan.empty() && (currentDepth > 0 || emaBounceMs <= targetSliceMs * 1.5f ||
                                    fullWidth * fullHeight <= 262144u);
    }

    uint32_t ChooseFullFrameBatch(float targetSliceMs) const {
        if (completedSpp == 0u) return 1u;
        return std::clamp(
            static_cast<uint32_t>(std::round(targetSliceMs / std::max(0.25f, emaFullResMs))), 1u,
            16u);
    }

    int ChooseBouncesPerSlice(float targetSliceMs, int maxDepth) const {
        return std::clamp(static_cast<int>(std::floor(targetSliceMs / std::max(0.5f, emaBounceMs))),
                          1, maxDepth);
    }

    bool RecordColdStartBounce(const SampleStats& st, int maxDepth) {
        emaBounceMs = st.gpuTimeMs;
        hasBounceTiming = true;
        sampleGpuMsAccum = st.gpuTimeMs;
        sampleRaysAccum = st.raysTraced;
        currentDepth = 1;

        if (currentDepth >= maxDepth) {
            ++completedSpp;
            emaFullResMs = sampleGpuMsAccum;
            hasFullResTiming = true;
            emaBounceMs = emaFullResMs / static_cast<float>(std::max(1, maxDepth));
            currentDepth = 0;
            sampleGpuMsAccum = 0.0f;
            sampleRaysAccum = 0ull;
            return true;
        }
        emaFullResMs = st.gpuTimeMs * static_cast<float>(maxDepth);
        return false;
    }

    uint32_t RecordFullFrameBatch(const SampleStats& st, int maxDepth) {
        completedSpp += st.completedSamples;
        uint32_t effBatch = std::max(1u, st.completedSamples);
        float perSampleMs = st.gpuTimeMs / static_cast<float>(effBatch);
        emaFullResMs = hasFullResTiming ? (0.7f * emaFullResMs + 0.3f * perSampleMs) : perSampleMs;
        hasFullResTiming = true;
        emaBounceMs = emaFullResMs / static_cast<float>(std::max(1, maxDepth));
        convergedPixels = st.convergedPixels;
        totalPixels = st.totalPixels;
        allConverged = st.allConverged;
        return effBatch;
    }

    bool RecordBounceSlice(const SampleStats& st, int prevDepth, int endDepth, int maxDepth,
                           float* outFinishedSampleMs, float* outSampleMrays) {
        sampleGpuMsAccum += st.gpuTimeMs;
        sampleRaysAccum += st.raysTraced;
        currentDepth = endDepth;

        float slicePerBounce = st.gpuTimeMs / static_cast<float>(std::max(1, endDepth - prevDepth));
        emaBounceMs =
            hasBounceTiming ? (0.7f * emaBounceMs + 0.3f * slicePerBounce) : slicePerBounce;
        hasBounceTiming = true;

        if (currentDepth >= maxDepth) {
            ++completedSpp;
            float sampleMrays =
                (sampleGpuMsAccum > 0.0f)
                    ? (static_cast<float>(sampleRaysAccum) / (sampleGpuMsAccum * 1000.0f))
                    : st.mraysPerSec;
            emaFullResMs = hasFullResTiming ? (0.7f * emaFullResMs + 0.3f * sampleGpuMsAccum)
                                            : sampleGpuMsAccum;
            hasFullResTiming = true;
            emaBounceMs = emaFullResMs / static_cast<float>(std::max(1, maxDepth));
            convergedPixels = st.convergedPixels;
            totalPixels = st.totalPixels;
            allConverged = st.allConverged;

            if (outFinishedSampleMs != nullptr) *outFinishedSampleMs = sampleGpuMsAccum;
            if (outSampleMrays != nullptr) *outSampleMrays = sampleMrays;

            currentDepth = 0;
            sampleGpuMsAccum = 0.0f;
            sampleRaysAccum = 0ull;
            return true;
        }
        return false;
    }

    void EnsureCoarseTilePlan(float targetSliceMs, const RenderTile& bounds) {
        if (!tilePlan.empty()) return;
        const uint32_t bw = (bounds.w > 0u) ? bounds.w : fullWidth;
        const uint32_t bh = (bounds.h > 0u) ? bounds.h : fullHeight;
        constexpr uint32_t kMinTilePixels = 262144u;
        uint32_t maxTilesByFloor = std::max(2u, (bw * bh) / kMinTilePixels);
        uint32_t desiredTiles = std::clamp(
            static_cast<uint32_t>(std::ceil(emaBounceMs / std::max(1.0f, targetSliceMs))), 2u,
            maxTilesByFloor);
        float aspect = static_cast<float>(bw) / static_cast<float>(std::max(1u, bh));
        uint32_t tilesY =
            std::max(1u, static_cast<uint32_t>(std::round(std::sqrt(
                             static_cast<float>(desiredTiles) / std::max(0.1f, aspect)))));
        uint32_t tilesX = std::max(1u, (desiredTiles + tilesY - 1u) / tilesY);
        uint32_t tw = std::max(64u, ((bw + tilesX - 1u) / tilesX + 15u) & ~15u);
        uint32_t th = std::max(64u, ((bh + tilesY - 1u) / tilesY + 15u) & ~15u);
        tilePlan = BuildCenterOutTiles(bw, bh, tw, th);
        for (RenderTile& t : tilePlan) {
            t.x += bounds.x;
            t.y += bounds.y;
        }
        currentTileIdx = 0u;
        tileDepth = 0;
        sampleGpuMsAccum = 0.0f;
        sampleRaysAccum = 0ull;
    }

    int ChooseTileBounces(const RenderTile& tile, float targetSliceMs, int maxDepth,
                          uint32_t boundsPixels = 0u) const {
        const uint32_t denom = (boundsPixels > 0u) ? boundsPixels : (fullWidth * fullHeight);
        float tileFrac =
            static_cast<float>(tile.w * tile.h) / static_cast<float>(std::max(1u, denom));
        float estTileBounceMs = std::max(0.5f, emaBounceMs * tileFrac);
        return std::clamp(static_cast<int>(std::floor(targetSliceMs / estTileBounceMs)), 1,
                          maxDepth);
    }

    CoarseTileStepResult RecordCoarseTileSlice(const SampleStats& st, int endDepth, int maxDepth) {
        CoarseTileStepResult res;
        sampleGpuMsAccum += st.gpuTimeMs;
        sampleRaysAccum += st.raysTraced;
        tileDepth = endDepth;

        res.reportedTileIdx = currentTileIdx + 1u;
        res.reportedTileCount = static_cast<uint32_t>(tilePlan.size());

        if (tileDepth >= maxDepth) {
            res.tileFinished = true;
            ++currentTileIdx;
            tileDepth = 0;

            if (currentTileIdx >= tilePlan.size()) {
                res.sampleFinished = true;
                ++completedSpp;
                res.sampleMrays =
                    (sampleGpuMsAccum > 0.0f)
                        ? (static_cast<float>(sampleRaysAccum) / (sampleGpuMsAccum * 1000.0f))
                        : st.mraysPerSec;
                emaFullResMs = 0.7f * emaFullResMs + 0.3f * sampleGpuMsAccum;
                emaBounceMs = emaFullResMs / static_cast<float>(std::max(1, maxDepth));
                res.finishedSampleMs = sampleGpuMsAccum;
                convergedPixels = st.convergedPixels;
                totalPixels = st.totalPixels;
                allConverged = st.allConverged;

                currentTileIdx = 0u;
                tilePlan.clear();
                sampleGpuMsAccum = 0.0f;
                sampleRaysAccum = 0ull;
            }
        }
        return res;
    }
};

namespace detail {

inline std::optional<SamplerType> MapDirectiveSampler(const std::string& raw) {
    if (auto parsed = TryParseEnumDescriptor(kSamplerTypeDescriptors, raw)) {
        return parsed;
    }
    const std::string s = ToLowerAscii(raw);
    if (s == "halton" || s == "pmj02bn" || s == "stratified") return SamplerType::kZSobol;
    if (s == "random") return SamplerType::kIndependent;
    return std::nullopt;
}

inline std::optional<PixelFilterType> MapDirectiveFilter(const std::string& raw) {
    if (auto parsed = TryParseEnumDescriptor(kPixelFilterTypeDescriptors, raw)) {
        return parsed;
    }
    const std::string s = ToLowerAscii(raw);
    if (s == "triangle") return PixelFilterType::kBox;
    if (s == "sinc" || s == "lanczos") return PixelFilterType::kBlackmanHarris;
    return std::nullopt;
}

} // namespace detail

inline SceneSessionLoadParams ToSceneSessionLoadParams(const LaunchOptions& opts,
                                                       bool fallbackToBuiltinOnError) {
    SceneSessionLoadParams params;
    params.builtinScene = opts.initialScene;
    params.sceneFiles = opts.sceneFiles;
    params.lighting = opts.lighting;
    params.camera = opts.camera;
    params.geometry = opts.geometryOverrides;
    params.loader = opts.loader;
    params.animTime = opts.animTime;
    params.width = opts.width;
    params.height = opts.height;
    params.bvhCachePath = opts.bvhCachePath;
    params.assetsDir = opts.assetsDir;
    params.cacheDir = opts.cacheDir;
    params.fallbackToBuiltinOnError = fallbackToBuiltinOnError;
    return params;
}

inline void ApplySceneRenderDirectives(const SceneRenderDirectives& dir,
                                       const RenderDirectiveOverrides& overrides,
                                       RenderSettings* settings) {
    if (settings == nullptr) return;
    if (!overrides.maxDepth && dir.maxDepth.has_value() && *dir.maxDepth > 0) {
        settings->maxDepth = *dir.maxDepth;
    }
    if (!overrides.sampler && dir.samplerName.has_value()) {
        if (auto mapped = detail::MapDirectiveSampler(*dir.samplerName)) {
            settings->samplerType = *mapped;
        }
    }
    if (!overrides.filter && dir.pixelFilterName.has_value()) {
        if (auto mapped = detail::MapDirectiveFilter(*dir.pixelFilterName)) {
            settings->pixelFilter = *mapped;
            if (!overrides.filterRadius && !dir.filterRadius.has_value()) {
                settings->filterRadius = DefaultFilterRadius(settings->pixelFilter);
            }
        }
    }
    if (!overrides.filterRadius && dir.filterRadius.has_value() && *dir.filterRadius > 0.0f) {
        settings->filterRadius = std::max(0.1f, *dir.filterRadius);
    }
    if (!overrides.filterSigma && dir.filterSigma.has_value() && *dir.filterSigma > 0.0f) {
        settings->filterSigma = std::max(0.05f, *dir.filterSigma);
    }
    if (!overrides.filterB && dir.filterB.has_value()) {
        settings->filterB = *dir.filterB;
    }
    if (!overrides.filterC && dir.filterC.has_value()) {
        settings->filterC = *dir.filterC;
    }
    if (dir.integratorName.has_value()) {
        const std::string iname = ToLowerAscii(*dir.integratorName);
        if (iname == "restir" && !overrides.restir) {
            settings->enableRestirDI = true;
        }
        if (!overrides.integrator) {
            if (auto mapped = TryParseEnumDescriptor(kIntegratorTypeDescriptors, iname)) {
                settings->integrator = *mapped;
            }
        }
    }
    if (!overrides.exposure && dir.filmScale.has_value() && *dir.filmScale > 0.0f) {
        settings->exposure += std::log2(*dir.filmScale);
    }
    if (!overrides.cropWindow && dir.cropWindow.has_value()) {
        const auto& cw = *dir.cropWindow;
        RenderCropWindow rcw{cw[0], cw[1], cw[2], cw[3]};
        if (rcw.xMax > rcw.xMin && rcw.yMax > rcw.yMin) {
            settings->cropWindow = rcw;
        }
    }
    if (!overrides.regularize && dir.regularize.has_value()) {
        settings->enablePathRegularization = *dir.regularize;
    }
}

inline RenderSettings
ResolveInitialRenderSettings(const LaunchOptions& opts,
                             const SceneRenderDirectives* directives = nullptr) {
    RenderSettings settings = opts.render;
    if (directives != nullptr) {
        ApplySceneRenderDirectives(*directives, opts.directiveOverrides, &settings);
    }
    settings.maxDepth = std::clamp(settings.maxDepth, 1, 64);
    settings.volumeMaxDepth = std::clamp(settings.volumeMaxDepth, 0, 64);
    settings.sssMaxSteps = std::max(0, settings.sssMaxSteps);
    if (!opts.aovExplicit) {
        settings.aovMode = opts.enableDenoise ? AOVViewMode::kDenoised : AOVViewMode::kBeauty;
    }
    return settings;
}

inline ExrWriteOptions ResolveFilmExrOptions(const ExrWriteOptions& base,
                                             const RenderSettings& settings, bool multilayer,
                                             bool filmHasAlpha) {
    ExrWriteOptions opts = base;
    opts.multilayer = multilayer;
    opts.bakeBloom = settings.bloomBakeExr;
    opts.includeAlpha = settings.transparentBackground || filmHasAlpha;
    opts.colorSpace = settings.colorMgmt.outputColorSpace;
    return opts;
}

inline ExrMetadata BuildFilmExrMetadata(const CameraParams& cam, uint32_t width, uint32_t height,
                                        const std::string& sceneName, const std::string& backend,
                                        const std::string& denoiser, const RenderSettings& settings,
                                        uint32_t spp, float renderTimeMs, bool bakeBloom) {
    return BuildExrMetadata(
        cam, width, height, sceneName, EnumCliName(kIntegratorTypeDescriptors, settings.integrator),
        backend, denoiser, EnumCliName(kTonemapModeDescriptors, settings.tonemap),
        settings.colorMgmt.outputColorSpace, spp, settings.maxDepth, renderTimeMs,
        settings.exposure, settings.bloomStrength, bakeBloom && settings.bloomStrength > 0.0f);
}

int RunInteractivePreview(const LaunchOptions& opts);

} // namespace pbrt
