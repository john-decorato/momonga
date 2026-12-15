#pragma once

#include "camera/camera_resources.cuh"
#include "camera/gpu_camera.cuh"
#include "gpu/caustics_sms.cuh"
#include "gpu/pass_resources.cuh"
#include "gpu/path_guiding.cuh"
#include "gpu/pixel_probe.cuh"
#include "gpu/postprocess_types.cuh"
#include "gpu/restir_di.cuh"
#include "gpu/restir_gi.cuh"
#include "gpu/sppm.cuh"
#include "gpu/wavefront_closure.cuh"
#include "gpu/wavefront_queues.cuh"
#include "media/medium.cuh"
#include "sampling/pixel_filter.cuh"
#include "scene/device_scene_view.cuh"

#include <cstdint>

namespace pbrt {
namespace kernels {

inline constexpr uint32_t kBlockSize = 128u;
inline constexpr uint32_t kRaySortBuckets = 1024u;

// ---------------------------------------------------------------------------
// Trace / Queue / Medium / Miss / Area Light Launchers (wavefront_trace.cu)
// ---------------------------------------------------------------------------
void ConfigureTraceKernels();
uint32_t CWBVHSharedStackDepth();
uint32_t CWBVHOverflowDepth();

void LaunchResetBounceQueues(const BounceQueueCounters& counters, cudaStream_t stream);

void LaunchResetSssStep(uint32_t* sssWalkCount, uint32_t* nextSssRayCount, uint32_t* sssRayCursor,
                        cudaStream_t stream);

void LaunchGenerateCameraRays(const GpuCamera& cam, RenderTile tile, uint32_t sampleIdx,
                              PixelFilterType pixelFilter, float filterRadius, float filterSigma,
                              float filterB, float filterC, const GpuVolumeResources* volumeRes,
                              const GpuCameraResources* camRes, RayQueue::View outRays,
                              FilmBuffer::View film, bool adaptiveActive, bool compactCameraRays,
                              bool enableSpectral, cudaStream_t stream);

void LaunchSortRays(uint32_t sortGrid, RayQueue::View rays, Point3f bMin, Vec3f invDiag,
                    uint32_t* rayBuckets, uint32_t* bucketCounts, uint32_t* bucketOffsets,
                    uint32_t* sortedRayIdx, cudaStream_t stream);

void LaunchTraceClosestHit(bool twoLevel, uint32_t grid, DeviceSceneView scene, RayQueue::View rays,
                           const uint32_t* sortedRayIdx, uint32_t depth, uint32_t sampleIdx,
                           MissQueue::View missQ, HitAreaLightQueue::View lightQ,
                           MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
                           MaterialEvalQueue::View glassMirrorQ,
                           MaterialEvalQueue::View specialMatQ, MediumRayQueue::View mediumQ,
                           FilmBuffer::View film, unsigned long long* totalRays,
                           uint32_t* rayCursor, uint32_t* gOverflowBase,
                           uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount,
                           cudaStream_t stream, bool useProcPref = false,
                           bool useProcOpacity = false, GpuProcRawHit* procRawHits = nullptr);

void LaunchTraceSssRays(bool twoLevel, uint32_t grid, DeviceSceneView scene,
                        SssRayQueue::View sssRays, uint32_t sampleIdx,
                        SubsurfaceWalkQueue::View sssWalkQ, unsigned long long* totalRays,
                        uint32_t* rayCursor, uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin,
                        uint32_t* gOverflowCount, cudaStream_t stream, bool useProcOpacity = false);

void LaunchHandleMissRays(uint32_t grid, DeviceSceneView scene, MissQueue::View missQ,
                          uint32_t depth, float indirectClamp, FilmBuffer::View film,
                          cudaStream_t stream, bool suppressPrimaryEnv = false);

void LaunchHandleAreaLightHits(uint32_t grid, DeviceSceneView scene, HitAreaLightQueue::View lightQ,
                               uint32_t depth, float indirectClamp, FilmBuffer::View film,
                               cudaStream_t stream);

void LaunchTraceShadowRays(bool twoLevel, bool useInterfaceShadow, uint32_t grid,
                           DeviceSceneView scene, ShadowRayQueue::View shadowQ, uint32_t sampleIdx,
                           FilmBuffer::View film, unsigned long long* totalRays,
                           uint32_t* rayCursor, uint32_t* gOverflowBase,
                           uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount,
                           uint8_t* restirOccluded, cudaStream_t stream,
                           bool useProcOpacity = false, GpuProcRawHit* procRawHits = nullptr,
                           GpuProcShadowIfcState* procShadowIfc = nullptr);

void LaunchSampleMedium(bool twoLevel, uint32_t grid, DeviceSceneView scene,
                        MediumRayQueue::View mediumQ, uint32_t depth, uint32_t sampleIdx,
                        float indirectClamp, bool enableEquiangular, MissQueue::View missQ,
                        HitAreaLightQueue::View lightQ, MaterialEvalQueue::View matteQ,
                        MaterialEvalQueue::View glossyQ, MaterialEvalQueue::View glassMirrorQ,
                        MaterialEvalQueue::View specialMatQ, VolumeScatterQueue::View volScatterQ,
                        ShadowRayQueue::View shadowQ, FilmBuffer::View film, cudaStream_t stream);

void LaunchShadeVolumeScatter(uint32_t grid, DeviceSceneView scene,
                              VolumeScatterQueue::View volScatterQ, uint32_t depth,
                              uint32_t sampleIdx, int volumeMaxDepth, int rrStartDepth,
                              float indirectClamp, bool enableEquiangular, RayQueue::View nextRays,
                              ShadowRayQueue::View shadowQ, FilmBuffer::View film,
                              cudaStream_t stream);

// ---------------------------------------------------------------------------
// Closure Shading, Procedural, Shadow Catcher & SMS Launchers (wavefront_shade.cu)
// ---------------------------------------------------------------------------
void LaunchEvalShadowCatcherClosure(uint32_t grid, DeviceSceneView scene, ClosureQueue::View q,
                                    uint32_t depth, uint32_t sampleIdx,
                                    ShadowRayQueue::View shadowQ, FilmBuffer::View film,
                                    cudaStream_t stream);

void LaunchEvalProceduralShaders(uint32_t grid, DeviceSceneView scene, MaterialEvalQueue::View q,
                                 cudaStream_t stream);

void LaunchShadeStandardClosures(
    bool spectral, bool restirMode, uint32_t grid, const StandardShadeViews* dViews, uint32_t depth,
    uint32_t sampleIdx, int maxDepth, int rrStartDepth, float indirectClamp, uint32_t activeWidth,
    uint32_t samplerCfg, uint32_t bounceCtrl, const GpuPassFilmView* passFilm,
    PrimaryGBuffer::View restirGb, RestirBounceFlags restirFlags,
    GiSnapshotBuffer::CaptureView giCap, const GuidingCell* guidingCells,
    GuidingPathBuffer::View guidingPaths, bool enableSmsCaustics, cudaStream_t stream);

void LaunchEvalSmsCausticsClosure(bool spectral, uint32_t grid, DeviceSceneView scene,
                                  ClosureQueue::View q, uint32_t depth, uint32_t sampleIdx,
                                  float indirectClamp, ShadowRayQueue::View shadowQ,
                                  SmsCausticBuffer::View smsBuf, cudaStream_t stream);

void LaunchApplySmsCaustics(uint32_t grid, DeviceSceneView scene, SmsCausticBuffer::View smsBuf,
                            ShadowRayQueue::View shadowQ, const uint8_t* smsOccluded,
                            uint32_t sampleIdx, FilmBuffer::View film, cudaStream_t stream);

// ---------------------------------------------------------------------------
// Special Closure Tier, Mix & Subsurface Launchers (wavefront_special.cu)
// ---------------------------------------------------------------------------
void LaunchResolveMixMaterials(uint32_t grid, DeviceSceneView scene, MaterialEvalQueue::View q,
                               uint32_t depth, uint32_t sampleIdx, uint32_t filmWidth,
                               uint32_t samplerCfg, cudaStream_t stream);

void LaunchEvalSpecialClosuresNee(bool spectral, uint32_t grid, DeviceSceneView scene,
                                  ClosureQueues::View queues, uint32_t depth, uint32_t sampleIdx,
                                  float indirectClamp, ShadowRayQueue::View shadowQ,
                                  FilmBuffer::View film, cudaStream_t stream);

void LaunchSampleSpecialClosuresBounce(bool spectral, uint32_t grid, DeviceSceneView scene,
                                       ClosureQueues::View queues, uint32_t depth,
                                       uint32_t sampleIdx, int maxDepth, int rrStartDepth,
                                       RayQueue::View nextRays, SssRayQueue::View sssRaysOut,
                                       FilmBuffer::View film, cudaStream_t stream);

void LaunchStepSubsurface(uint32_t grid, DeviceSceneView scene, SubsurfaceWalkQueue::View walkQ,
                          uint32_t depth, uint32_t sssStep, uint32_t sampleIdx, int rrStartDepth,
                          float indirectClamp, SssRayQueue::View nextSssRays,
                          RayQueue::View nextRays, ShadowRayQueue::View shadowQ, uint32_t filmWidth,
                          uint32_t samplerCfg, uint32_t bounceCtrl, const GpuPassFilmView* passFilm,
                          cudaStream_t stream);

// ---------------------------------------------------------------------------
// ReSTIR DI/GI, Path Guiding & Adaptive Launchers (wavefront_restir.cu)
// ---------------------------------------------------------------------------
void LaunchPrepareRestirGBuffer(RenderTile tile, uint32_t width, bool preserveConverged,
                                const uint8_t* pixelConverged, PrimaryGBuffer::View curGb,
                                PrimaryGBuffer::View prevGb, DiReservoirBuffer::View prevRes,
                                DiReservoirBuffer::View curRes, GiReservoirBuffer::View curGiCap,
                                bool clearDi, bool clearGi, cudaStream_t stream);

void LaunchCopyGBufferTile(RenderTile tile, uint32_t width, PrimaryGBuffer::View srcGb,
                           PrimaryGBuffer::View dstGb, cudaStream_t stream);

void LaunchCopyGiReservoirTile(RenderTile tile, uint32_t width, GiReservoirBuffer::View src,
                               GiReservoirBuffer::View dst, cudaStream_t stream);

void LaunchReSTIRInitialCandidates(uint32_t grid, DeviceSceneView scene,
                                   PrimaryGBuffer::View restirGb, uint32_t pixelCount,
                                   uint32_t sampleIdx, uint32_t numCandidates,
                                   DiReservoirBuffer::View resOut, ShadowRayQueue::View shadowQ,
                                   cudaStream_t stream);

void LaunchReSTIRApplyInitialVis(uint32_t grid, PrimaryGBuffer::View restirGb,
                                 DiReservoirBuffer::View res, uint32_t pixelCount,
                                 const uint8_t* occluded, uint32_t* shadowCount,
                                 uint32_t* shadowCursor, cudaStream_t stream);

void LaunchReSTIRTemporalPrep(uint32_t grid, DeviceSceneView scene, const GpuCamera& curCam,
                              const GpuCamera& prevCam, uint32_t width, uint32_t height,
                              PrimaryGBuffer::View curGb, PrimaryGBuffer::View prevGb,
                              const float* linearMotion, const float* motionX, const float* motionY,
                              const uint32_t* hitSamples, DiReservoirBuffer::View curRes,
                              DiReservoirBuffer::View prevRes, uint32_t* neighborPixOut,
                              uint32_t* visMaskOut, ShadowRayQueue::View shadowQ,
                              cudaStream_t stream);

void LaunchReSTIRTemporalCombine(uint32_t grid, DeviceSceneView scene, uint32_t pixelCount,
                                 uint32_t sampleIdx, PrimaryGBuffer::View curGb,
                                 PrimaryGBuffer::View prevGb, DiReservoirBuffer::View curRes,
                                 DiReservoirBuffer::View prevRes, DiReservoirBuffer::View outRes,
                                 const uint32_t* neighborPix, const uint32_t* visMask,
                                 const uint8_t* occluded, uint32_t* shadowCount,
                                 uint32_t* shadowCursor, cudaStream_t stream);

void LaunchReSTIRSpatialPrep(uint32_t grid, DeviceSceneView scene, const GpuCamera& curCam,
                             uint32_t width, uint32_t height, uint32_t sampleIdx, uint32_t passIdx,
                             uint32_t spatialK, PrimaryGBuffer::View gb,
                             DiReservoirBuffer::View inRes, uint32_t* neighborPixOut,
                             uint32_t* visMaskOut, ShadowRayQueue::View shadowQ,
                             cudaStream_t stream);

void LaunchReSTIRSpatialCombine(uint32_t grid, DeviceSceneView scene, uint32_t pixelCount,
                                uint32_t sampleIdx, uint32_t passIdx, uint32_t spatialK,
                                PrimaryGBuffer::View gb, DiReservoirBuffer::View inRes,
                                DiReservoirBuffer::View outRes, const uint32_t* neighborPix,
                                const uint32_t* visMask, const uint8_t* occluded,
                                uint32_t* shadowCount, uint32_t* shadowCursor, cudaStream_t stream);

void LaunchReSTIRSpatialResolveAndShade(uint32_t grid, DeviceSceneView scene, uint32_t pixelCount,
                                        uint32_t sampleIdx, PrimaryGBuffer::View gb,
                                        DiReservoirBuffer::View finalRes, FilmBuffer::View film,
                                        cudaStream_t stream);

void LaunchUpdateAdaptiveVariance(FilmBuffer::View film, RenderTile tile, uint32_t minSpp,
                                  float threshold, cudaStream_t stream);

void LaunchSnapshotFilmForGi(FilmBuffer::View film, GiSnapshotBuffer::View snap, RenderTile tile,
                             uint32_t frameWidth, cudaStream_t stream);

void LaunchCaptureRestirGiSecondary(uint32_t grid, DeviceSceneView scene,
                                    MaterialEvalQueue::View matQ, GiReservoirBuffer::View giCur,
                                    bool hasMedia, bool specularRoughCheck, cudaStream_t stream);

void LaunchHarvestRestirGiSample(DeviceSceneView scene, RenderTile tile, uint32_t frameWidth,
                                 FilmBuffer::View film, PrimaryGBuffer::View curGb,
                                 GiSnapshotBuffer::View snap, GiReservoirBuffer::View giCur,
                                 cudaStream_t stream);

void LaunchRestirGiTemporalPrep(DeviceSceneView scene, RenderTile tile, uint32_t frameWidth,
                                uint32_t frameHeight, const GpuCamera& curCam,
                                const GpuCamera& prevCam, PrimaryGBuffer::View curGb,
                                PrimaryGBuffer::View prevGb, const float* linearMotion,
                                const float* motionX, const float* motionY,
                                const uint32_t* hitSamples, GiReservoirBuffer::View curRes,
                                GiReservoirBuffer::View prevRes, uint32_t* neighborPixOut,
                                uint32_t* visMaskOut, ShadowRayQueue::View shadowQ,
                                cudaStream_t stream);

void LaunchRestirGiTemporalCombine(DeviceSceneView scene, RenderTile tile, uint32_t frameWidth,
                                   uint32_t sampleIdx, PrimaryGBuffer::View curGb,
                                   PrimaryGBuffer::View prevGb, GiReservoirBuffer::View curRes,
                                   GiReservoirBuffer::View prevRes, GiReservoirBuffer::View outRes,
                                   const uint32_t* neighborPix, const uint32_t* visMask,
                                   const uint8_t* occluded, uint32_t* shadowCount,
                                   uint32_t* shadowCursor, cudaStream_t stream);

void LaunchRestirGiSpatialPrep(DeviceSceneView scene, RenderTile tile, uint32_t frameWidth,
                               uint32_t frameHeight, uint32_t sampleIdx, uint32_t passIdx,
                               uint32_t spatialK, PrimaryGBuffer::View gb,
                               GiReservoirBuffer::View inRes, uint32_t* neighborPixOut,
                               uint32_t* visMaskOut, ShadowRayQueue::View shadowQ,
                               cudaStream_t stream);

void LaunchRestirGiSpatialCombine(DeviceSceneView scene, RenderTile tile, uint32_t frameWidth,
                                  uint32_t sampleIdx, uint32_t passIdx, uint32_t spatialK,
                                  PrimaryGBuffer::View gb, GiReservoirBuffer::View inRes,
                                  GiReservoirBuffer::View outRes, const uint32_t* neighborPix,
                                  const uint32_t* visMask, const uint8_t* occluded,
                                  uint32_t* shadowCount, uint32_t* shadowCursor,
                                  cudaStream_t stream);

void LaunchRestirGiApply(DeviceSceneView scene, RenderTile tile, uint32_t frameWidth,
                         uint32_t sampleIdx, float indirectClamp, PrimaryGBuffer::View gb,
                         GiReservoirBuffer::View finalRes, FilmBuffer::View film,
                         cudaStream_t stream);

void LaunchInitGuidingPathBuffer(uint32_t sortGrid, FilmBuffer::View film,
                                 GuidingPathBuffer::View paths, uint32_t tilePixels,
                                 cudaStream_t stream);

void LaunchSnapshotGuidingDepthLum(uint32_t sortGrid, FilmBuffer::View film,
                                   GuidingPathBuffer::View paths, uint32_t depth,
                                   uint32_t tilePixels, cudaStream_t stream);

void LaunchCommitGuidingPaths(uint32_t grid, GuidingCell* cells, GuidingPathBuffer::View paths,
                              uint32_t tilePixels, cudaStream_t stream);

void LaunchFinalizeGuidingGrid(GuidingCell* cells, uint32_t cellCount, cudaStream_t stream);

void LaunchInitSppmPixelState(SppmPixelStateBuffer::View state, uint32_t pixelCount,
                              float initRadius, cudaStream_t stream);

void LaunchPrepareSppmIteration(SppmVisiblePointBuffer::View vp, SppmPixelStateBuffer::View state,
                                RenderTile tile, uint32_t frameWidth, cudaStream_t stream);

void LaunchEvalSppmStandardEyePass(bool spectral, uint32_t grid, DeviceSceneView scene,
                                   ClosureQueue::View q, uint32_t depth, uint32_t iterIdx,
                                   int maxDepth, float glossyThreshold, RayQueue::View nextRays,
                                   ShadowRayQueue::View shadowQ, FilmBuffer::View eyeFilm,
                                   SppmVisiblePointBuffer::View vp, cudaStream_t stream);

void LaunchEvalSppmSpecialEyePass(bool spectral, uint32_t grid, DeviceSceneView scene,
                                  ClosureQueues::View queues, uint32_t depth, uint32_t iterIdx,
                                  int maxDepth, RayQueue::View nextRays,
                                  ShadowRayQueue::View shadowQ, FilmBuffer::View eyeFilm,
                                  SppmVisiblePointBuffer::View vp, cudaStream_t stream);

void LaunchBuildSppmHashGrid(SppmVisiblePointBuffer::View vp, SppmPixelStateBuffer::View state,
                             SppmHashGridBuffer::View grid, RenderTile tile, uint32_t frameWidth,
                             float minCellSize, cudaStream_t stream);

void LaunchEmitSppmPhotons(uint32_t grid, DeviceSceneView scene, uint32_t photonsPerIter,
                           uint32_t iterIdx, Point3f worldCenter, float worldRadius,
                           float shutterOpen, float shutterClose, bool enableSpectral,
                           SppmPhotonQueue::View photonsOut, cudaStream_t stream);

void LaunchTraceSppmPhotonsCWBVH(bool twoLevel, uint32_t grid, DeviceSceneView scene,
                                 SppmPhotonQueue::View photons, uint32_t bounce, uint32_t iterIdx,
                                 SppmPhotonHit* hitsOut, unsigned long long* totalRays,
                                 uint32_t* rayCursor, uint32_t* gOverflowBase,
                                 uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount,
                                 cudaStream_t stream);

void LaunchShadeSppmPhotonsAndSplat(bool twoLevel, uint32_t grid, DeviceSceneView scene,
                                    SppmPhotonQueue::View photonsIn, const SppmPhotonHit* hits,
                                    SppmVisiblePointBuffer::View vp,
                                    SppmPixelStateBuffer::View state,
                                    SppmHashGridBuffer::View gridBuf, uint32_t bounce,
                                    uint32_t iterIdx, int maxDepth, int rrStartDepth,
                                    float glossyThreshold, float indirectClamp, bool enableSpectral,
                                    SppmPhotonQueue::View photonsOut, cudaStream_t stream);

void LaunchUpdateSppmPixels(SppmVisiblePointBuffer::View vp, SppmPixelStateBuffer::View state,
                            FilmBuffer::View film, RenderTile tile, uint32_t frameWidth,
                            float alpha, uint64_t totalPhotonsEmitted, cudaStream_t stream);

// ---------------------------------------------------------------------------
// AOV Resolve, Bloom & Tonemap Launchers (wavefront_post.cu)
// ---------------------------------------------------------------------------
void LaunchResolveAOVs(FilmBuffer::View film, const GpuCamera& curCam, const GpuCamera& prevCam,
                       bool hasPrevCam, cudaStream_t stream);

void LaunchResolveAOVsTile(FilmBuffer::View film, RenderTile tile, const GpuCamera& curCam,
                           const GpuCamera& prevCam, bool hasPrevCam, cudaStream_t stream);

void LaunchResolveLightGroupsAndLpe(FilmBuffer::View film, RenderTile tile, cudaStream_t stream);

void LaunchResolveCryptomatte(FilmBuffer::View film, RenderTile tile, cudaStream_t stream);

void LaunchBloomPyramid(const float* srcCol, const BloomMipLevel* mips, uint32_t mipCount,
                        float exposureScale, float threshold, float knee, float radius,
                        float scatter, cudaStream_t stream);

void LaunchBakeBloomToLinear(const float* srcLinear, const float* bloomMip0, float* outBakedLinear,
                             uint32_t pixelCount, float bloomStrength, float invExposureScale,
                             cudaStream_t stream);

void LaunchTonemap(FilmBuffer::View film, uchar4* outRgba, uint32_t outW, uint32_t outH,
                   const GpuPostProcessParams& pp, const float* bloomRgb, cudaStream_t stream);

void LaunchTonemapRGBA16(FilmBuffer::View film, ushort4* outRgba16, uint32_t outW, uint32_t outH,
                         const GpuPostProcessParams& pp, const float* bloomRgb,
                         cudaStream_t stream);

void LaunchTonemapTile(FilmBuffer::View film, uchar4* outRgba, RenderTile tile,
                       const GpuPostProcessParams& pp, const float* bloomRgb, cudaStream_t stream);

// ---------------------------------------------------------------------------
// Headless Single-Pixel Path Probe Launchers (wavefront_trace.cu / wavefront_closure.cu)
// ---------------------------------------------------------------------------
void LaunchSaveRestoreProbeFilmPixel(FilmBuffer::View film, uint32_t pix,
                                     GpuProbeSavedFilmPixel* saved, bool save, cudaStream_t stream);

void LaunchProbeSingleRayHitCWBVH(bool twoLevel, bool useProcOpacity, DeviceSceneView scene,
                                  RayQueue::View rays, uint32_t depth, uint32_t sampleIdx,
                                  uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin,
                                  uint32_t* gOverflowCount, SppmPhotonHit* outHit,
                                  cudaStream_t stream);

void LaunchCaptureProbePreTrace(RayQueue::View rays, FilmBuffer::View film, uint32_t pix,
                                uint32_t bounce, GpuPixelProbeBounce* outBounce,
                                GpuProbeScratch* scratch, cudaStream_t stream);

void LaunchCaptureProbePostHit(bool twoLevel, DeviceSceneView scene, const SppmPhotonHit* rawHit,
                               MissQueue::View missQ, HitAreaLightQueue::View lightQ,
                               MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
                               MaterialEvalQueue::View glassMirrorQ,
                               MaterialEvalQueue::View specialMatQ,
                               VolumeScatterQueue::View volScatterQ, GpuPixelProbeBounce* outBounce,
                               const GpuProbeScratch* scratch, cudaStream_t stream);

void LaunchCaptureProbePostClosure(DeviceSceneView scene, ClosureQueues::View closures,
                                   GpuPixelProbeBounce* outBounce, const GpuProbeScratch* scratch,
                                   cudaStream_t stream);

void LaunchCaptureProbePostShade(RayQueue::View nextRays, FilmBuffer::View film, uint32_t pix,
                                 int maxDepth, int volumeMaxDepth, uint32_t bounce,
                                 uint32_t maxRecordBounces, GpuPixelProbeBounce* outBounce,
                                 const GpuProbeScratch* scratch, uint32_t* outContinueFlag,
                                 cudaStream_t stream);

} // namespace kernels
} // namespace pbrt
