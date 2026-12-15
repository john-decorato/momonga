#pragma once

#include "camera/gpu_camera.cuh"
#include "camera/lens_system.hpp"
#include "color/color_management.hpp"
#include "core/device_buffer.cuh"
#include "gpu/caustics_sms.cuh"
#include "gpu/lpe.hpp"
#include "gpu/pass_resources.cuh"
#include "gpu/path_guiding.cuh"
#include "gpu/pixel_probe.cuh"
#include "gpu/restir_di.cuh"
#include "gpu/restir_gi.cuh"
#include "gpu/sppm.cuh"
#include "gpu/wavefront_closure.cuh"
#include "gpu/wavefront_queues.cuh"
#include "sampling/pixel_filter.cuh"
#include "sampling/sampler.cuh"
#include "scene/scene.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace pbrt {

struct OptixLaunchParams;

enum class IntegratorType : uint32_t {
    kPath = 0u,
    kSppm = 1u,
};

enum class TonemapMode : int {
    kACES = 0,
    kReinhard = 1,
    kLinearClamp = 2,
    kAgX = 3,
    kPBRNeutral = 4,
};

enum class AOVViewMode : int {
    kBeauty = 0,
    kDenoised = 1,
    kAlbedo = 2,
    kNormal = 3,
    kDepth = 4,
    kWorldPos = 5,
    kRoughness = 6,
    kMetallic = 7,
    kObjectId = 8,
    kDirect = 9,
    kIndirect = 10,
    kMotionVec = 11,
    kSampleCount = 12,
    kAdaptiveError = 13,
    kVolume = 14,
    kVolumeScatter = 15,
    kAlpha = 16,
    kShadowCatcher = 17,
};

inline constexpr uint32_t kMaxBloomMips = 8u;

struct BloomMipLevel {
    float* data = nullptr;
    uint32_t width = 0u;
    uint32_t height = 0u;
};

struct GpuColorLut3D {
    cudaTextureObject_t texObj = 0;
    uint32_t size = 0u;
    float domainMin = 0.0f;
    float domainMax = 1.0f;
    LutShaperMode shaperMode = LutShaperMode::kLinear;
    LutStage stage = LutStage::kNone;
    float intensity = 1.0f;
};

struct GpuPostProcessParams {
    TonemapMode tonemap = TonemapMode::kACES;
    AOVViewMode aovMode = AOVViewMode::kBeauty;
    ColorSpace outputColorSpace = ColorSpace::kLinearSRGB;
    AgXLook agxLook = AgXLook::kNone;
    float exposure = 0.0f;
    float bloomStrength = 0.0f;
    bool hasDenoised = false;
    bool preserveEmptyPixels = false;
    bool transparentBackground = false;
    bool hasColorGrade = false;
    bool applyWhiteBalance = false;
    Mat3f whiteBalanceMat = IdentityMat3f();
    Mat3f srgbToOutputMat = IdentityMat3f();
    float contrast = 1.0f;
    float saturation = 1.0f;
    Vec3f lift{0.0f, 0.0f, 0.0f};
    Vec3f gamma{1.0f, 1.0f, 1.0f};
    Vec3f gain{1.0f, 1.0f, 1.0f};
    float hueShiftDeg = 0.0f;
    GpuColorLut3D lut{};
};

constexpr float DefaultFilterRadius(PixelFilterType type) {
    switch (type) {
    case PixelFilterType::kBox:
        return 0.5f;
    case PixelFilterType::kMitchell:
        return 2.0f;
    case PixelFilterType::kGaussian:
    case PixelFilterType::kBlackmanHarris:
    default:
        return 1.5f;
    }
}

struct RenderSettings {
    int maxDepth = 8;
    int maxDiffuseDepth = -1;
    int maxGlossyDepth = -1;
    int maxTransmissionDepth = -1;
    int maxSssDepth = -1;
    int volumeMaxDepth = 8;
    int rrStartDepth = 3;
    int sssMaxSteps = 128;
    bool enablePathRegularization = false;
    RenderCropWindow cropWindow{};
    bool enableEquiangular = true;
    TonemapMode tonemap = TonemapMode::kACES;
    AOVViewMode aovMode = AOVViewMode::kBeauty;
    float exposure = 0.0f;
    bool sortRays = true;
    bool enableRestirDI = false;
    bool enableRestirGI = false;
    bool enablePathGuiding = false;
    bool enableSmsCaustics = false;
    uint32_t restirCandidates = 8u;
    uint32_t restirSpatialSamples = 3u;
    uint32_t restirSpatialPasses = 1u;
    float adaptiveThreshold = 0.0f;
    uint32_t adaptiveMinSpp = 8u;
    SamplerType samplerType = SamplerType::kZSobol;
    uint32_t targetSpp = 0u;
    float maxRenderTimeSec = 0.0f;
    PixelFilterType pixelFilter = PixelFilterType::kGaussian;
    float filterRadius = 1.5f;
    float filterSigma = 0.5f;
    float filterB = 1.0f / 3.0f;
    float filterC = 1.0f / 3.0f;
    float indirectClamp = 0.0f;
    bool enableSpectral = false;
    float bloomStrength = 0.0f;
    float bloomThreshold = 1.0f;
    float bloomKnee = 0.5f;
    float bloomRadius = 1.0f;
    float bloomScatter = 0.7f;
    bool bloomBakeExr = false;
    ColorManagementConfig colorMgmt{};
    bool transparentBackground = false;
    bool enableLightGroups = false;
    bool enableCryptomatte = false;
    std::vector<LpeSpec> lpeExpressions;
    IntegratorType integrator = IntegratorType::kPath;
    uint32_t sppmPhotonsPerIter = 0u;
    float sppmInitialRadius = 0.0f;
    float sppmAlpha = 2.0f / 3.0f;
    float sppmGlossyThreshold = 0.30f;
};

struct SampleStats {
    uint64_t raysTraced = 0;
    float gpuTimeMs = 0.0f;
    float mraysPerSec = 0.0f;
    uint32_t completedSamples = 0;
    uint32_t convergedPixels = 0;
    uint32_t totalPixels = 0;
    bool allConverged = false;
};

struct PixelProbeResult {
    bool valid = false;
    bool hasHit = false;
    uint32_t x = 0u;
    uint32_t y = 0u;
    Vec3f linearRgb{0.0f, 0.0f, 0.0f};
    Vec3f denoisedRgb{0.0f, 0.0f, 0.0f};
    bool hasDenoised = false;
    float luminance = 0.0f;
    float depth = 0.0f;
    Point3f worldPos{0.0f, 0.0f, 0.0f};
    Vec3f albedo{0.0f, 0.0f, 0.0f};
    Vec3f normal{0.0f, 0.0f, 0.0f};
    float roughness = 0.0f;
    float metallic = 0.0f;
    uint32_t objectId = 0u;
    uint32_t sampleCount = 0u;
    uint32_t hitCount = 0u;
    bool hasNonFinite = false;
};

struct CameraHistoryState {
    GpuCamera prevRestirCam{};
    GpuCamera prevGiCam{};
    GpuCamera prevFrameCam{};
    GpuCamera lastFrameCam{};
    bool hasPrevRestir = false;
    bool hasPrevGi = false;
    bool hasPrevFrame = false;
    bool hasLastFrame = false;

    void RecordCurrentFrame(const GpuCamera& cam) {
        lastFrameCam = cam;
        hasLastFrame = true;
    }

    void AdvanceMotionFrame() {
        if (hasLastFrame) {
            prevFrameCam = lastFrameCam;
            hasPrevFrame = true;
        }
    }

    void InvalidateTemporal() {
        hasPrevRestir = false;
        hasPrevGi = false;
    }

    void ClearAll() {
        InvalidateTemporal();
        hasPrevFrame = false;
        hasLastFrame = false;
    }

    bool HasMotionPair() const { return hasPrevFrame && hasLastFrame; }
};

class WavefrontIntegrator {
public:
    WavefrontIntegrator() = default;
    ~WavefrontIntegrator();

    WavefrontIntegrator(const WavefrontIntegrator&) = delete;
    WavefrontIntegrator& operator=(const WavefrontIntegrator&) = delete;

    void Initialize(uint32_t width, uint32_t height);
    void Resize(uint32_t width, uint32_t height);
    void ResetFilm();
    void ResetFilmAsync();
    void ClearRestirHistoryAsync() {
        camHistory_.ClearAll();
        restirGiSampleActive_ = false;
        restirGbWrittenThisSample_ = false;
        film_.linearMotion.ZeroAsync(stream_);
        guidingGrid_.ResetAsync(stream_);
    }
    void ClearRestirHistory() {
        ClearRestirHistoryAsync();
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    void SyncMotionCamera() { camHistory_.AdvanceMotionFrame(); }

    void SetStream(cudaStream_t stream) { stream_ = stream; }
    cudaStream_t Stream() const { return stream_; }
    void SetActiveResolution(uint32_t width, uint32_t height);
    void SetCompletedSampleCount(uint32_t count) { film_.sampleCount = count; }

    SampleStats RenderSample(const SceneResource& scene, const CameraParams& cam,
                             const RenderSettings& settings);
    SampleStats RenderSamples(const SceneResource& scene, const CameraParams& cam,
                              const RenderSettings& settings, uint32_t numSamples);
    SampleStats RenderTileSamples(const SceneResource& scene, const CameraParams& cam,
                                  const RenderSettings& settings, const RenderTile& tile,
                                  uint32_t startSampleIdx, uint32_t numSamples);
    SampleStats RenderTileBounceRange(const SceneResource& scene, const CameraParams& cam,
                                      const RenderSettings& settings, const RenderTile& tile,
                                      uint32_t sampleIdx, int startDepth, int endDepth);

    void ResolveAOVs();
    void ResolveAOVsAsync();
    void ResolveAOVsTileAsync(const RenderTile& tile);
    const float* ComputeBloomAsync(const RenderSettings& settings, bool hasDenoised);
    void BakeBloomToLinearAsync(DeviceBuffer<float>& outLinearRgb, const RenderSettings& settings,
                                bool hasDenoised);
    void TonemapToRGBA8(uchar4* deviceOutRgba8, const RenderSettings& settings, bool hasDenoised);
    void TonemapToRGBA8Async(uchar4* deviceOutRgba8, uint32_t outWidth, uint32_t outHeight,
                             const RenderSettings& settings, bool hasDenoised,
                             bool preserveEmptyPixels = false);
    void TonemapToRGBA16Async(ushort4* deviceOutRgba16, uint32_t outWidth, uint32_t outHeight,
                              const RenderSettings& settings, bool hasDenoised);
    void TonemapTileToRGBA8Async(uchar4* deviceOutRgba8, const RenderTile& tile,
                                 const RenderSettings& settings, bool hasDenoised);
    bool ProbeFilmPixel(uint32_t px, uint32_t py, bool hasDenoised, PixelProbeResult* out) const;
    bool ProbePixelPath(const SceneResource& scene, const CameraParams& cam,
                        const RenderSettings& settings, uint32_t px, uint32_t py,
                        PixelPathTraceResult* out);

    FilmBuffer& Film() { return film_; }
    const FilmBuffer& Film() const { return film_; }
    uint32_t SampleCount() const { return film_.sampleCount; }
    const SppmPixelStateBuffer& SppmState() const { return sppmState_; }

private:
    SampleStats RenderTileWork(const SceneResource& scene, const CameraParams& cam,
                               const RenderSettings& settings, const RenderTile& tile,
                               uint32_t startSampleIdx, uint32_t numSamples, int startDepth,
                               int endDepth, bool allowAdaptiveEarlyOut);
    bool EvaluateSurfaceClosures(const SceneResource& scene, const DeviceSceneView& sceneView,
                                 uint32_t depth, uint32_t sampleIdx, uint32_t width,
                                 const FilmBuffer::View& filmView, uint32_t tileGrid);
    void EnqueueTileBounceRange(const SceneResource& scene, const CameraParams& cam,
                                const RenderSettings& settings, const RenderTile& tile,
                                uint32_t sampleIdx, int startDepth, int endDepth);
    void EnsureSppmAllocated(uint32_t framePixels, uint32_t photonsPerIter, bool spectral);
    void EnqueueSppmIteration(const SceneResource& scene, const CameraParams& cam,
                              const RenderSettings& settings, const RenderTile& tile,
                              uint32_t iterIdx);

    template <typename Fn> void ForEachActiveMaterialQueue(const SceneResource& scene, Fn&& fn) {
        if (scene.HasMatte()) fn(matteQueue_);
        if (scene.HasGlossy()) fn(glossyQueue_);
        if (scene.HasGlassMirror()) fn(glassMirrorQueue_);
        if (scene.HasSpecial()) fn(specialMatQueue_);
    }
    void SetupCommonSidecars(const SceneResource& scene, const RenderSettings& settings,
                             uint32_t filmPixels, DeviceSceneView* sceneView);
    void LaunchCameraRaysForTile(const CameraParams& cam, const GpuCamera& gpuCam,
                                 const RenderTile& tile, uint32_t sampleIdx,
                                 const RenderSettings& settings, const DeviceSceneView& sceneView,
                                 const FilmBuffer::View& filmView, bool adaptiveActive);
    OptixLaunchParams BuildBaseOptixParams(const SceneResource& scene,
                                           const DeviceSceneView& sceneView, uint32_t sampleIdx,
                                           const FilmBuffer::View& filmView);
    void LaunchPrimaryTraceAndLights(const SceneResource& scene, const DeviceSceneView& sceneView,
                                     const OptixLaunchParams& baseOptixParams, uint32_t depth,
                                     uint32_t sampleIdx, int cur, int next, uint32_t tilePixels,
                                     uint32_t tileGrid, const uint32_t* sortedIdxPtr, bool hasMedia,
                                     bool hasSss, const FilmBuffer::View& filmView,
                                     const RenderSettings& settings,
                                     OptixLaunchParams* outOptixParams = nullptr,
                                     unsigned long long* totalRaysPtr = nullptr);
    void RunSssWalkLoop(const SceneResource& scene, const DeviceSceneView& sceneView,
                        OptixLaunchParams* optixParams, uint32_t depth, uint32_t sampleIdx,
                        int next, uint32_t tilePixels, uint32_t tileGrid,
                        const FilmBuffer::View& filmView, const RenderSettings& settings,
                        unsigned long long* totalRaysPtr);
    void TraceShadowRaysAsync(const SceneResource& scene, const DeviceSceneView& sceneView,
                              const OptixLaunchParams& baseOptixParams, uint32_t launchW,
                              uint32_t cwbvhGrid, uint32_t sampleIdx,
                              const FilmBuffer::View& filmView, uint8_t* restirOccPtr);
    void ResolvePassAovsTileAsync(const FilmBuffer::View& fv, const RenderTile& tile);
    const float* RunBloomPyramidAsync(const float* srcCol, const RenderSettings& settings);

    RayQueue rayQueues_[2];
    MissQueue missQueue_;
    HitAreaLightQueue hitLightQueue_;
    MaterialEvalQueue matteQueue_;
    MaterialEvalQueue glossyQueue_;
    MaterialEvalQueue glassMirrorQueue_;
    MaterialEvalQueue specialMatQueue_;
    ClosureQueues closureQueues_;
    SssRayQueue sssRayQueues_[2];
    SubsurfaceWalkQueue sssWalkQueue_;
    MediumRayQueue mediumRayQueue_;
    VolumeScatterQueue volumeScatterQueue_;
    ShadowRayQueue shadowQueue_;
    FilmBuffer film_;

    DeviceBuffer<unsigned long long> dTotalRaysTraced_;
    DeviceBuffer<uint32_t> dRayCursor_;
    DeviceBuffer<uint32_t> dBvhOverflowBase_;
    DeviceBuffer<uint32_t> dBvhOverflowMask_;
    DeviceBuffer<uint32_t> dBvhOverflowCount_;
    DeviceBuffer<uint32_t> dRayBuckets_;
    DeviceBuffer<uint32_t> dSortedRayIdx_;
    DeviceBuffer<uint32_t> dBucketCounts_;
    DeviceBuffer<uint32_t> dBucketOffsets_;
    uint32_t fixedGrid_ = 544;

    // ReSTIR DI state
    void EnsureRestirAllocated(uint32_t pixelCount, uint32_t visSlotsPerPixel = 6u);
    void EnsureRestirScratchAllocated(uint32_t pixelCount, uint32_t visSlotsPerPixel);
    PrimaryGBuffer restirGb_[2];
    DiReservoirBuffer restirRes_[4];
    DeviceBuffer<uint8_t> dRestirOccluded_;
    DeviceBuffer<uint32_t> dRestirNeighborPix_;
    DeviceBuffer<uint32_t> dRestirVisMask_;
    CameraHistoryState camHistory_{};
    uint32_t curRestirGb_ = 0u;
    uint32_t prevRestirRes_ = 3u;
    uint32_t lastRestirW_ = 0u;
    uint32_t lastRestirH_ = 0u;
    uint32_t restirAllocatedPixels_ = 0u;
    uint32_t restirAllocatedVisSlots_ = 0u;

    // Phase 5: ReSTIR GI, Online vMF Path Guiding & SMS Caustics state
    void EnsureRestirGiAllocated(uint32_t pixelCount, uint32_t visSlotsPerPixel = 6u);
    void EnsureGuidingAllocated(uint32_t tilePixels);
    void EnsureSmsAllocated(uint32_t tilePixels);
    GiReservoirBuffer restirGiRes_[2];
    GiReservoirBuffer giCurCapture_;
    GiSnapshotBuffer giSnap_;
    uint32_t restirGiAllocatedPixels_ = 0u;
    bool restirGiSampleActive_ = false;
    bool restirGbWrittenThisSample_ = false;
    RenderTile restirGiActiveTile_{};
    GuidingGridBuffer guidingGrid_;
    GuidingPathBuffer guidingPathBuf_;
    SmsCausticBuffer smsBuf_;
    DeviceBuffer<uint8_t> dSmsOccluded_;
    uint32_t smsAllocatedPixels_ = 0u;

    SppmVisiblePointBuffer sppmVp_;
    SppmPixelStateBuffer sppmState_;
    SppmHashGridBuffer sppmGrid_;
    SppmPhotonQueue sppmPhotons_[2];
    DeviceBuffer<SppmPhotonHit> sppmPhotonHits_;
    bool sppmStateInitialized_ = false;

    // Phase 6: Spectral sidecar allocation + GPU Bloom ping-pong buffers
    void EnsureSssAllocated(uint32_t capacity, bool spectral);
    void EnsureMediumStackAllocated(bool includeShadows);
    void EnsureSpectralAllocated();
    void EnsurePathStateAllocated();
    void EnsureLightLinkSidecarsAllocated();
    void EnsureShadowLinkSidecarsAllocated();
    void EnsureRayDiffAllocated(const SceneResource& scene);
    void EnsureProceduralAllocated(const SceneResource& scene, DeviceSceneView* sceneView);
    void EnsureBloomAllocated(uint32_t width, uint32_t height);
    GpuColorLut3D EnsureColorLutUploaded(const ColorManagementConfig& cfg);
    void DestroyColorLut();
    GpuPostProcessParams BuildPostProcessParams(const RenderSettings& settings, bool hasDenoised,
                                                bool preserveEmptyPixels);
    DeviceBuffer<float4> dProcScratch_;
    DeviceBuffer<GpuProceduralResources> dProcResOverride_;
    DeviceBuffer<GpuProcRawHit> dProcRawHits_;
    DeviceBuffer<GpuProcShadowIfcState> dProcShadowIfc_;
    std::unique_ptr<GpuProceduralResources> hostProcResOverride_;
    const GpuProceduralResources* cachedBaseProcRes_ = nullptr;
    uint32_t cachedProcScratchStride_ = 0u;
    uint32_t cachedProcScratchSlots_ = 0u;
    DeviceBuffer<float> bloomPyramidBuf_;
    std::array<BloomMipLevel, kMaxBloomMips> bloomMips_{};
    uint32_t bloomMipCount_ = 0u;
    uint32_t bloomWidth_ = 0u;
    uint32_t bloomHeight_ = 0u;
    cudaArray_t colorLutArray_ = nullptr;
    cudaTextureObject_t colorLutTex_ = 0;
    std::string cachedColorLutKey_;
    BakedColorLut3D cachedColorLutMeta_{};

    const GpuCameraResources* EnsureCameraResources(const CameraParams& cam,
                                                    const GpuCamera& gpuCam);
    DeviceBuffer<GpuLensElement> dLensElements_;
    DeviceBuffer<GpuExitPupilBound> dExitPupils_;
    DeviceBuffer<AliasEntry> dBokehAlias_;
    DeviceBuffer<float> dBokehMask_;
    DeviceBuffer<GpuCameraKeyframe> dCamKeys_;
    DeviceBuffer<GpuCameraResources> dCameraResources_;
    std::unique_ptr<GpuCameraResources> hostCameraResources_;
    bool camLensCached_ = false;
    std::string cachedLensFile_;
    uint32_t cachedLensPresetId_ = 0u;
    float cachedLensFocalDist_ = -1.0f;
    float cachedLensRadius_ = -1.0f;
    float cachedSensorWidthMm_ = -1.0f;
    float cachedHalfDiagMm_ = -1.0f;
    bool camBokehCached_ = false;
    std::string cachedAperturePath_;
    uint64_t cachedApertureHash_ = 0ull;
    uint64_t cachedCamKeysHash_ = 0ull;
    uint32_t cachedCamKeysCount_ = 0u;

    cudaEvent_t evStart_ = nullptr;
    cudaEvent_t evStop_ = nullptr;
    bool eventsCreated_ = false;
    cudaStream_t stream_ = nullptr;
    PinnedBuffer<unsigned long long> hPinnedRays_;
    PinnedBuffer<uint32_t> hPinnedConverged_;
    PinnedBuffer<uint32_t> hPinnedSssCount_;
    DeviceBuffer<kernels::StandardShadeViews> dStdShadeViews_;
    kernels::StandardShadeViews cachedStdShadeViews_[2]{};
    bool stdShadeViewsUploaded_ = false;

    // Lazy pixel-probe device buffers (allocated only when ProbePixelPath is called)
    DeviceBuffer<GpuPixelProbeBounce> dProbeBounces_;
    DeviceBuffer<SppmPhotonHit> dProbeRawHit_;
    DeviceBuffer<GpuProbeScratch> dProbeScratch_;
    DeviceBuffer<GpuProbeSavedFilmPixel> dProbeSavedFilm_;
    DeviceBuffer<uint32_t> dProbeContinue_;
    DeviceBuffer<unsigned long long> dProbeRaysTraced_;
    DeviceBuffer<kernels::StandardShadeViews> dProbeStdShadeViews_;
};

} // namespace pbrt
