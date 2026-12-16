#include "gpu/wavefront_integrator.hpp"
#include "accel/optix_launch_params.cuh"
#include "core/cuda_check.cuh"
#include "core/math.cuh"
#include "gpu/wavefront_launchers.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace pbrt {

namespace {

void ComputeCameraBasis(const Point3f& pos, const Point3f& lookAt, const Vec3f& upIn, Vec3f* outFwd,
                        Vec3f* outRightUnflipped, Vec3f* outUp) {
    Vec3f fwd = lookAt - pos;
    *outFwd = (LengthSquared(fwd) > 1e-12f) ? Normalize(fwd) : Vec3f(0.0f, 0.0f, -1.0f);
    Vec3f upRef = (LengthSquared(upIn) > 1e-12f) ? Normalize(upIn) : Vec3f(0.0f, 1.0f, 0.0f);
    Vec3f r = Cross(*outFwd, upRef);
    if (LengthSquared(r) < 1e-8f) {
        Vec3f fallback =
            (std::fabs(outFwd->y) > 0.9f) ? Vec3f(0.0f, 0.0f, -1.0f) : Vec3f(0.0f, 1.0f, 0.0f);
        r = Cross(*outFwd, fallback);
    }
    *outRightUnflipped = Normalize(r);
    *outUp = Normalize(Cross(*outRightUnflipped, *outFwd));
}

Quaternion ComputeCameraPoseQuat(const Point3f& pos, const Point3f& lookAt, const Vec3f& upIn) {
    Vec3f fwd, rightU, up;
    ComputeCameraBasis(pos, lookAt, upIn, &fwd, &rightU, &up);
    return CameraBasisToQuaternion(rightU, up, fwd);
}

GpuCamera BuildGpuCamera(const CameraParams& cam, uint32_t width, uint32_t height) {
    GpuCamera g{};
    const bool hasKeyframes = (cam.motionKeyframes.size() >= 2u);
    Point3f startPos = hasKeyframes ? cam.motionKeyframes.front().position : cam.position;
    Point3f startLookAt = hasKeyframes ? cam.motionKeyframes.front().lookAt : cam.lookAt;
    Vec3f startUpIn = hasKeyframes ? cam.motionKeyframes.front().up : cam.up;

    g.pos = startPos;
    Vec3f rightUnflipped(1.0f, 0.0f, 0.0f);
    ComputeCameraBasis(startPos, startLookAt, startUpIn, &g.forward, &rightUnflipped, &g.up);
    g.startQuat = CameraBasisToQuaternion(rightUnflipped, g.up, g.forward);
    g.flipX = cam.flipX ? 1u : 0u;
    g.right = cam.flipX ? -rightUnflipped : rightUnflipped;

    float aspect = static_cast<float>(width) / static_cast<float>(std::max(1u, height));
    if (cam.hasScreenWindow) {
        g.screenMinX = cam.screenWindow[0];
        g.screenMaxX = cam.screenWindow[1];
        g.screenMinY = cam.screenWindow[2];
        g.screenMaxY = cam.screenWindow[3];
    } else if (cam.fovShorterAxis && aspect < 1.0f) {
        g.screenMinX = -1.0f;
        g.screenMaxX = 1.0f;
        g.screenMinY = -1.0f / aspect;
        g.screenMaxY = 1.0f / aspect;
    } else {
        g.screenMinX = -aspect;
        g.screenMaxX = aspect;
        g.screenMinY = -1.0f;
        g.screenMaxY = 1.0f;
    }

    g.tanHalfFov = std::tan(0.5f * Radians(Clamp(cam.vfovDeg, 1.0f, 179.0f)));
    g.lensRadius = std::fmax(0.0f, cam.lensRadius);
    g.focalDistance = std::fmax(1e-4f, cam.focalDistance);
    g.width = width;
    g.height = height;
    g.type = static_cast<uint32_t>(cam.type);
    g.shutterOpen = cam.shutterOpen;
    g.shutterClose = cam.shutterClose;
    g.hasMotion = hasKeyframes ? 1u : 0u;
    if (hasKeyframes) {
        const CameraKeyframe& lastK = cam.motionKeyframes.back();
        g.endPos = lastK.position;
        g.endQuat = ComputeCameraPoseQuat(lastK.position, lastK.lookAt, lastK.up);
    } else {
        g.endPos = g.pos;
        g.endQuat = g.startQuat;
    }
    g.apertureBlades = cam.apertureBlades;
    g.apertureRotation = cam.apertureRotation;
    g.vignetteStrength = cam.vignetteStrength;
    g.lensPresetId = cam.lensPresetId;
    g.focalLengthMm = cam.focalLengthMm;
    g.sensorWidthMm = std::fmax(1.0f, cam.sensorWidthMm);
    float normHalfX = (cam.fovShorterAxis && aspect < 1.0f) ? 1.0f : aspect;
    g.filmScaleMm = (0.5f * g.sensorWidthMm) / std::fmax(1e-4f, normHalfX);
    g.shiftX = cam.shiftX;
    g.shiftY = cam.shiftY;
    g.tiltXRad = Radians(Clamp(cam.tiltXDeg, -85.0f, 85.0f));
    g.tiltYRad = Radians(Clamp(cam.tiltYDeg, -85.0f, 85.0f));
    g.radialK1 = cam.radialK1;
    g.radialK2 = cam.radialK2;
    g.catsEyeStrength = std::fmax(0.0f, cam.catsEyeStrength);
    g.interocularDist = std::fmax(0.0f, cam.interocularDist);
    g.fisheyeFovRad = Radians(Clamp(cam.fisheyeFovDeg, 1.0f, 360.0f));
    g.clipNear = std::fmax(0.0f, cam.clipNear);
    g.clipFar = std::fmax(0.0f, cam.clipFar);
    return g;
}

struct Fnv1a64 {
    uint64_t h = 14695981039346656037ull;

    void MixU64(uint64_t v) {
        h ^= v;
        h *= 1099511628211ull;
    }
    void MixFloat(float f) { MixU64(FloatToBits(f)); }
    void MixStr(const std::string& s) {
        for (char c : s) {
            MixU64(static_cast<uint8_t>(c));
        }
        MixU64(0xFFull);
    }
};

uint64_t HashHostTexture(const HostTexture& tex) {
    if (!tex.Valid()) return 0ull;
    Fnv1a64 fnv;
    fnv.MixU64(tex.width);
    fnv.MixU64(tex.height);
    fnv.MixU64(tex.isSRGB ? 1ull : 0ull);
    fnv.MixU64(tex.rgba8.size());
    fnv.MixU64(tex.rgbaLinear.size());
    fnv.MixU64(tex.rLinear.size());
    auto mixBytes = [&](const uint8_t* ptr, size_t n) {
        if (n == 0u || ptr == nullptr) return;
        size_t step = std::max<size_t>(1u, n / 64u);
        for (size_t i = 0u; i < n; i += step) {
            fnv.MixU64(ptr[i]);
        }
        fnv.MixU64(ptr[n - 1u]);
    };
    if (!tex.rgba8.empty()) mixBytes(tex.rgba8.data(), tex.rgba8.size());
    if (!tex.rgbaLinear.empty()) {
        mixBytes(reinterpret_cast<const uint8_t*>(tex.rgbaLinear.data()),
                 tex.rgbaLinear.size() * sizeof(float));
    }
    if (!tex.rLinear.empty()) {
        mixBytes(reinterpret_cast<const uint8_t*>(tex.rLinear.data()),
                 tex.rLinear.size() * sizeof(float));
    }
    return fnv.h;
}

RenderTile ClampTile(const RenderTile& tile, uint32_t maxW, uint32_t maxH) {
    if (maxW == 0u || maxH == 0u || tile.x >= maxW || tile.y >= maxH || tile.w == 0u ||
        tile.h == 0u) {
        return RenderTile{0u, 0u, 0u, 0u};
    }
    RenderTile out = tile;
    out.w = std::min(tile.w, maxW - tile.x);
    out.h = std::min(tile.h, maxH - tile.y);
    return out;
}

template <typename Fn, typename... Queues> void ForEachQueue(Fn&& fn, Queues&... queues) {
    (fn(queues), ...);
}

FilmBuffer::View CacheableFilmView(FilmBuffer::View fv) {
    fv.sampleCount = 0u;
    return fv;
}

} // namespace

WavefrontIntegrator::~WavefrontIntegrator() {
    DestroyColorLut();
    if (eventsCreated_) {
        CUDA_CHECK(cudaEventDestroy(evStart_));
        CUDA_CHECK(cudaEventDestroy(evStop_));
    }
}

void WavefrontIntegrator::Initialize(uint32_t width, uint32_t height) {
    if (!eventsCreated_) {
        CUDA_CHECK(cudaEventCreate(&evStart_));
        CUDA_CHECK(cudaEventCreateWithFlags(&evStop_, cudaEventBlockingSync));
        hPinnedRays_.Resize(1);
        hPinnedRays_.Zero();
        hPinnedConverged_.Resize(1);
        hPinnedConverged_.Zero();
        hPinnedSssCount_.Resize(1);
        hPinnedSssCount_.Zero();
        eventsCreated_ = true;

        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        fixedGrid_ = static_cast<uint32_t>(std::max(1, prop.multiProcessorCount)) * 8u;
        dTotalRaysTraced_.Resize(1);
        dTotalRaysTraced_.Zero();
        dRayCursor_.Resize(3);
        dRayCursor_.Zero();
        dBvhOverflowCount_.Resize(1);
        dBvhOverflowCount_.Zero();

        kernels::ConfigureTraceKernels();
        dBucketCounts_.Resize(kernels::kRaySortBuckets);
        dBucketOffsets_.Resize(kernels::kRaySortBuckets);
        dBucketCounts_.Zero();
    }
    Resize(width, height);
}

void WavefrontIntegrator::Resize(uint32_t width, uint32_t height) {
    uint32_t pixelCount = width * height;
    ForEachQueue([pixelCount](auto& q) { q.Resize(pixelCount); }, rayQueues_[0], rayQueues_[1],
                 missQueue_, hitLightQueue_, matteQueue_, glossyQueue_, glassMirrorQueue_,
                 specialMatQueue_, shadowQueue_);
    closureQueues_.Resize(pixelCount, false);
    dRayBuckets_.Resize(pixelCount);
    dSortedRayIdx_.Resize(pixelCount);
    specialMatQueue_.objectId.Allocate(specialMatQueue_.capacity);
    film_.Resize(width, height);
    ClearRestirHistory();
    lastRestirW_ = 0u;
    lastRestirH_ = 0u;
    sppmStateInitialized_ = false;
}

void WavefrontIntegrator::EnsureRestirScratchAllocated(uint32_t pixelCount,
                                                       uint32_t visSlotsPerPixel) {
    uint32_t needVis = std::max(restirAllocatedVisSlots_, std::max(2u, visSlotsPerPixel));
    uint32_t curCapPix = std::max(restirAllocatedPixels_, restirGiAllocatedPixels_);
    uint32_t needPix = std::max(curCapPix, pixelCount);
    size_t visElems = static_cast<size_t>(needPix) * needVis;
    if (dRestirOccluded_.Size() < visElems) dRestirOccluded_.Resize(visElems);
    if (dRestirNeighborPix_.Size() < visElems) dRestirNeighborPix_.Resize(visElems);
    if (dRestirVisMask_.Size() < needPix) dRestirVisMask_.Resize(needPix);
    if (shadowQueue_.capacity < visElems) shadowQueue_.Resize(static_cast<uint32_t>(visElems));
    restirAllocatedVisSlots_ = needVis;
}

void WavefrontIntegrator::EnsureRestirAllocated(uint32_t pixelCount, uint32_t visSlotsPerPixel) {
    EnsureRestirScratchAllocated(pixelCount, visSlotsPerPixel);
    if (pixelCount <= restirAllocatedPixels_) return;
    restirAllocatedPixels_ = pixelCount;
    restirGb_[0].Resize(pixelCount);
    restirGb_[1].Resize(pixelCount);
    for (auto& res : restirRes_) {
        res.Resize(pixelCount);
    }
}

void WavefrontIntegrator::EnsureRestirGiAllocated(uint32_t pixelCount, uint32_t visSlotsPerPixel) {
    EnsureRestirScratchAllocated(pixelCount, visSlotsPerPixel);
    if (pixelCount <= restirGiAllocatedPixels_) return;
    restirGiAllocatedPixels_ = pixelCount;
    restirGb_[0].Resize(pixelCount);
    restirGb_[1].Resize(pixelCount);
    restirGiRes_[0].Resize(pixelCount);
    restirGiRes_[1].Resize(pixelCount);
    giCurCapture_.Resize(pixelCount);
    giSnap_.Resize(pixelCount);
}

void WavefrontIntegrator::EnsureGuidingAllocated(uint32_t tilePixels) {
    guidingGrid_.EnsureAllocated();
    guidingPathBuf_.Resize(tilePixels);
}

void WavefrontIntegrator::EnsureSmsAllocated(uint32_t tilePixels) {
    smsBuf_.Resize(tilePixels);
    uint32_t occNeed = tilePixels * 2u;
    if (dSmsOccluded_.Size() < occNeed) dSmsOccluded_.Resize(occNeed);
    if (shadowQueue_.capacity < occNeed) shadowQueue_.Resize(occNeed);
    smsAllocatedPixels_ = tilePixels;
}

void WavefrontIntegrator::EnsureSppmAllocated(uint32_t framePixels, uint32_t photonsPerIter,
                                              bool spectral) {
    sppmVp_.Resize(framePixels);
    if (sppmState_.capacity < framePixels) {
        sppmState_.Resize(framePixels);
        sppmStateInitialized_ = false;
    }
    sppmGrid_.Resize(framePixels);
    sppmPhotons_[0].Resize(photonsPerIter, spectral);
    sppmPhotons_[1].Resize(photonsPerIter, spectral);
    if (sppmPhotonHits_.Size() < photonsPerIter) {
        sppmPhotonHits_.Resize(photonsPerIter);
    }
}

void WavefrontIntegrator::EnsureSssAllocated(uint32_t capacity, bool spectral) {
    ForEachQueue([capacity](auto& q) { q.Resize(capacity); }, sssRayQueues_[0], sssRayQueues_[1],
                 sssWalkQueue_);
    uint32_t shadowNeed = capacity * 2u;
    if (shadowQueue_.capacity < shadowNeed) {
        shadowQueue_.Resize(shadowNeed);
    }
    if (spectral) {
        ForEachQueue([](auto& q) { q.spectral.Allocate(q.capacity); }, sssRayQueues_[0],
                     sssRayQueues_[1], sssWalkQueue_, shadowQueue_);
    }
}

void WavefrontIntegrator::EnsureMediumStackAllocated(bool includeShadows) {
    ForEachQueue([](auto& q) { q.mediumStack.Allocate(q.capacity); }, rayQueues_[0], rayQueues_[1],
                 matteQueue_, glossyQueue_, glassMirrorQueue_, specialMatQueue_, sssRayQueues_[0],
                 sssRayQueues_[1], sssWalkQueue_, mediumRayQueue_, volumeScatterQueue_);
    closureQueues_.EnsureMediumStackAllocated();
    if (includeShadows) {
        shadowQueue_.mediumStack.Allocate(shadowQueue_.capacity);
    }
}

void WavefrontIntegrator::EnsureSpectralAllocated() {
    ForEachQueue([](auto& q) { q.spectral.Allocate(q.capacity); }, rayQueues_[0], rayQueues_[1],
                 missQueue_, hitLightQueue_, matteQueue_, glossyQueue_, glassMirrorQueue_,
                 specialMatQueue_, sssRayQueues_[0], sssRayQueues_[1], sssWalkQueue_,
                 mediumRayQueue_, volumeScatterQueue_, shadowQueue_);
    closureQueues_.EnsureSpectralAllocated();
    restirGb_[0].EnsureSpectral(restirGb_[0].capacity);
    restirGb_[1].EnsureSpectral(restirGb_[1].capacity);
}

void WavefrontIntegrator::EnsurePathStateAllocated() {
    ForEachQueue([](auto& q) { q.pathState.Allocate(q.capacity); }, rayQueues_[0], rayQueues_[1],
                 missQueue_, hitLightQueue_, matteQueue_, glossyQueue_, glassMirrorQueue_,
                 specialMatQueue_, sssRayQueues_[0], sssRayQueues_[1], sssWalkQueue_,
                 mediumRayQueue_, volumeScatterQueue_, shadowQueue_);
    closureQueues_.EnsurePathStateAllocated();
}

void WavefrontIntegrator::EnsureLightLinkSidecarsAllocated() {
    ForEachQueue([](auto& q) { q.objectId.Allocate(q.capacity); }, matteQueue_, glossyQueue_,
                 glassMirrorQueue_, specialMatQueue_);
    closureQueues_.EnsureObjectIdAllocated();
    ForEachQueue([](auto& q) { q.prevObjectId.Allocate(q.capacity); }, rayQueues_[0], rayQueues_[1],
                 missQueue_, hitLightQueue_, mediumRayQueue_);
}

void WavefrontIntegrator::EnsureShadowLinkSidecarsAllocated() {
    shadowQueue_.shadowLinkMask.Allocate(shadowQueue_.capacity);
}

void WavefrontIntegrator::EnsureRayDiffAllocated(const SceneResource& scene) {
    if (scene.TextureCount() == 0u && !scene.HasProceduralShaders()) return;
    ForEachQueue([](auto& q) { q.rayDiff.Allocate(q.capacity); }, rayQueues_[0], rayQueues_[1],
                 matteQueue_, glossyQueue_, glassMirrorQueue_, specialMatQueue_, mediumRayQueue_);
    closureQueues_.EnsureRayDiffAllocated();
}

void WavefrontIntegrator::EnsureProceduralAllocated(const SceneResource& scene,
                                                    DeviceSceneView* sceneView) {
    if (sceneView == nullptr) return;
    if (!scene.HasProceduralShaders()) {
        ForEachQueue(
            [](auto& q) {
                if (q.prefPos.IsAllocated()) q.prefPos.Free();
                if (q.procResolved.IsAllocated()) q.procResolved.Free();
            },
            matteQueue_, glossyQueue_, glassMirrorQueue_, specialMatQueue_);
        dProcRawHits_.Free();
        dProcShadowIfc_.Free();
        return;
    }
    ForEachQueue(
        [](auto& q) {
            q.prefPos.Allocate(q.capacity);
            q.procResolved.Allocate(q.capacity);
        },
        matteQueue_, glossyQueue_, glassMirrorQueue_, specialMatQueue_);

    if (!scene.UsingOptix() && scene.HasProceduralOpacity()) {
        const size_t needRawHits = std::max<size_t>(rayQueues_[0].capacity, shadowQueue_.capacity);
        if (dProcRawHits_.Size() < needRawHits) {
            dProcRawHits_.Resize(needRawHits);
        }
        if (scene.HasInterfaceMaterials() || scene.HasMeshBoundedMedia()) {
            if (dProcShadowIfc_.Size() < shadowQueue_.capacity) {
                dProcShadowIfc_.Resize(shadowQueue_.capacity);
            }
        } else {
            dProcShadowIfc_.Free();
        }
    } else {
        dProcRawHits_.Free();
        dProcShadowIfc_.Free();
    }

    const uint32_t maxLive = scene.MaxProceduralLiveRegs();
    if (maxLive <= 8u) {
        cachedBaseProcRes_ = sceneView->procRes;
        return;
    }
    const uint32_t maxOptixLaunch =
        std::max({1u, rayQueues_[0].capacity, shadowQueue_.capacity, sssRayQueues_[0].capacity});
    const uint32_t minOpacitySlots =
        (scene.UsingOptix() && scene.HasProceduralOpacity()) ? maxOptixLaunch : 0u;
    const uint32_t slotCount = std::max(fixedGrid_ * kernels::kBlockSize, minOpacitySlots);
    const size_t needElems = static_cast<size_t>(slotCount) * maxLive;
    bool scratchDirty = false;
    if (dProcScratch_.Size() < needElems) {
        dProcScratch_.Resize(needElems);
        scratchDirty = true;
    }
    if (scratchDirty || cachedBaseProcRes_ != sceneView->procRes ||
        cachedProcScratchStride_ != maxLive || cachedProcScratchSlots_ != slotCount ||
        dProcResOverride_.Size() == 0u) {
        if (!hostProcResOverride_) {
            hostProcResOverride_ = std::make_unique<GpuProceduralResources>();
        }
        *hostProcResOverride_ = scene.HostProceduralResources();
        hostProcResOverride_->scratchSlots = dProcScratch_.Data();
        hostProcResOverride_->scratchStride = maxLive;
        hostProcResOverride_->scratchSlotCount = slotCount;
        if (dProcResOverride_.Size() < 1u) {
            dProcResOverride_.Resize(1u);
        }
        CUDA_CHECK(cudaMemcpyAsync(dProcResOverride_.Data(), hostProcResOverride_.get(),
                                   sizeof(GpuProceduralResources), cudaMemcpyHostToDevice,
                                   stream_));
        cachedBaseProcRes_ = sceneView->procRes;
        cachedProcScratchStride_ = maxLive;
        cachedProcScratchSlots_ = slotCount;
    }
    sceneView->procRes = dProcResOverride_.Data();
}

void WavefrontIntegrator::EnsureBloomAllocated(uint32_t width, uint32_t height) {
    if (width == 0u || height == 0u) return;
    if (width == bloomWidth_ && height == bloomHeight_ && bloomMipCount_ > 0u) return;

    uint32_t numMips = 0u;
    size_t totalFloats = 0u;
    uint32_t mw = width;
    uint32_t mh = height;
    std::array<size_t, kMaxBloomMips> offsets{};
    while (numMips < kMaxBloomMips) {
        offsets[numMips] = totalFloats;
        bloomMips_[numMips] = {nullptr, mw, mh};
        totalFloats += static_cast<size_t>(mw) * mh * 3u;
        ++numMips;
        uint32_t nextW = std::max(1u, mw / 2u);
        uint32_t nextH = std::max(1u, mh / 2u);
        if (std::min(nextW, nextH) < 4u || (nextW == mw && nextH == mh)) {
            break;
        }
        mw = nextW;
        mh = nextH;
    }

    if (bloomPyramidBuf_.Size() < totalFloats) {
        bloomPyramidBuf_.Resize(totalFloats);
    }
    float* basePtr = bloomPyramidBuf_.Data();
    for (uint32_t i = 0u; i < numMips; ++i) {
        bloomMips_[i].data = basePtr + offsets[i];
    }
    for (uint32_t i = numMips; i < kMaxBloomMips; ++i) {
        bloomMips_[i] = {nullptr, 0u, 0u};
    }
    bloomMipCount_ = numMips;
    bloomWidth_ = width;
    bloomHeight_ = height;
}

void WavefrontIntegrator::DestroyColorLut() {
    if (colorLutTex_ != 0) {
        CUDA_CHECK(cudaDestroyTextureObject(colorLutTex_));
        colorLutTex_ = 0;
    }
    if (colorLutArray_ != nullptr) {
        CUDA_CHECK(cudaFreeArray(colorLutArray_));
        colorLutArray_ = nullptr;
    }
    cachedColorLutKey_.clear();
    cachedColorLutMeta_ = BakedColorLut3D{};
}

GpuColorLut3D WavefrontIntegrator::EnsureColorLutUploaded(const ColorManagementConfig& cfg) {
    if (!cfg.HasOcio() && !cfg.HasLut()) {
        return GpuColorLut3D{};
    }

    const std::string key = cfg.CacheKey();
    if (key != cachedColorLutKey_) {
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        DestroyColorLut();
        cachedColorLutKey_ = key;

        constexpr uint32_t kGpuColorLutSize = 65u;
        BakedColorLut3D baked{};
        std::string err;
        if (!BakeColorTransformToLut3D(cfg, kGpuColorLutSize, &baked, &err)) {
            std::fprintf(stderr, "[ColorMgmt] Failed to bake 3D LUT (%s): %s\n", key.c_str(),
                         err.c_str());
            return GpuColorLut3D{};
        }

        const cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<float4>();
        const cudaExtent extent = make_cudaExtent(baked.size, baked.size, baked.size);
        CUDA_CHECK(cudaMalloc3DArray(&colorLutArray_, &channelDesc, extent));

        cudaMemcpy3DParms copyParams{};
        copyParams.srcPtr = make_cudaPitchedPtr(static_cast<void*>(baked.rgbaData.data()),
                                                static_cast<size_t>(baked.size) * sizeof(float4),
                                                baked.size, baked.size);
        copyParams.dstArray = colorLutArray_;
        copyParams.extent = extent;
        copyParams.kind = cudaMemcpyHostToDevice;
        CUDA_CHECK(cudaMemcpy3D(&copyParams));

        cudaResourceDesc resDesc{};
        resDesc.resType = cudaResourceTypeArray;
        resDesc.res.array.array = colorLutArray_;

        cudaTextureDesc texDesc{};
        texDesc.addressMode[0] = cudaAddressModeClamp;
        texDesc.addressMode[1] = cudaAddressModeClamp;
        texDesc.addressMode[2] = cudaAddressModeClamp;
        texDesc.filterMode = cudaFilterModeLinear;
        texDesc.readMode = cudaReadModeElementType;
        texDesc.normalizedCoords = 1;

        CUDA_CHECK(cudaCreateTextureObject(&colorLutTex_, &resDesc, &texDesc, nullptr));
        cachedColorLutMeta_.size = baked.size;
        cachedColorLutMeta_.domainMin = baked.domainMin;
        cachedColorLutMeta_.domainMax = baked.domainMax;
        cachedColorLutMeta_.shaperMode = baked.shaperMode;
        cachedColorLutMeta_.stage = baked.stage;
    }

    if (colorLutTex_ == 0 || cachedColorLutMeta_.size < 2u ||
        cachedColorLutMeta_.stage == LutStage::kNone) {
        return GpuColorLut3D{};
    }

    GpuColorLut3D out{};
    out.texObj = colorLutTex_;
    out.size = cachedColorLutMeta_.size;
    out.domainMin = cachedColorLutMeta_.domainMin;
    out.domainMax = cachedColorLutMeta_.domainMax;
    out.shaperMode = cachedColorLutMeta_.shaperMode;
    out.stage = cachedColorLutMeta_.stage;
    out.intensity = Clamp(cfg.lutIntensity, 0.0f, 1.0f);
    return out;
}

GpuPostProcessParams WavefrontIntegrator::BuildPostProcessParams(const RenderSettings& settings,
                                                                 bool hasDenoised,
                                                                 bool preserveEmptyPixels) {
    GpuPostProcessParams pp{};
    pp.tonemap = settings.tonemap;
    pp.aovMode = settings.aovMode;
    pp.outputColorSpace = settings.colorMgmt.outputColorSpace;
    pp.agxLook = settings.colorMgmt.agxLook;
    pp.exposure = settings.exposure;
    pp.bloomStrength = fmaxf(0.0f, settings.bloomStrength);
    pp.hasDenoised = hasDenoised;
    pp.preserveEmptyPixels = preserveEmptyPixels;
    pp.transparentBackground = settings.transparentBackground;
    pp.hasColorGrade = settings.colorMgmt.HasColorGrade();
    pp.applyWhiteBalance = (fabsf(settings.colorMgmt.whiteBalanceTempK - 6500.0f) > 1e-3f) ||
                           (fabsf(settings.colorMgmt.whiteBalanceTint) > 1e-5f);
    pp.whiteBalanceMat = pp.applyWhiteBalance
                             ? BuildWhiteBalanceMatrix(settings.colorMgmt.whiteBalanceTempK,
                                                       settings.colorMgmt.whiteBalanceTint)
                             : IdentityMat3f();
    pp.srgbToOutputMat = GetLinearSRGBToSpaceMatrix(settings.colorMgmt.outputColorSpace);
    pp.contrast = settings.colorMgmt.contrast;
    pp.saturation = settings.colorMgmt.saturation;
    pp.lift = settings.colorMgmt.lift;
    pp.gamma = settings.colorMgmt.gamma;
    pp.gain = settings.colorMgmt.gain;
    pp.hueShiftDeg = settings.colorMgmt.hueShiftDeg;
    pp.lut = EnsureColorLutUploaded(settings.colorMgmt);
    return pp;
}

const GpuCameraResources* WavefrontIntegrator::EnsureCameraResources(const CameraParams& cam,
                                                                     const GpuCamera& gpuCam) {
    const bool needLens = (cam.type == CameraType::kRealistic || cam.lensPresetId > 0u);
    const bool needBokeh = (!cam.apertureMapPath.empty() || cam.apertureMap.Valid());
    const bool needCamKeys = (cam.motionKeyframes.size() >= 2u);
    if (!needLens && !needBokeh && !needCamKeys) {
        return nullptr;
    }

    if (!hostCameraResources_) {
        hostCameraResources_ = std::make_unique<GpuCameraResources>();
    }
    GpuCameraResources& hostRes = *hostCameraResources_;
    bool dirty = false;
    bool syncedStream = false;
    auto syncBeforeRealloc = [&]() {
        if (!syncedStream && stream_ != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            syncedStream = true;
        }
    };

    if (needLens) {
        float aspect =
            static_cast<float>(gpuCam.width) / static_cast<float>(std::max(1u, gpuCam.height));
        float sensorW = gpuCam.sensorWidthMm;
        float maxSX = std::fmax(std::fabs(gpuCam.screenMinX + gpuCam.shiftX),
                                std::fabs(gpuCam.screenMaxX + gpuCam.shiftX));
        float maxSY = std::fmax(std::fabs(gpuCam.screenMinY + gpuCam.shiftY),
                                std::fabs(gpuCam.screenMaxY + gpuCam.shiftY));
        float halfDiagMm = std::hypot(maxSX * gpuCam.filmScaleMm, maxSY * gpuCam.filmScaleMm);

        bool lensChanged = !camLensCached_ || (cachedLensFile_ != cam.lensFile) ||
                           (cachedLensPresetId_ != cam.lensPresetId) ||
                           (std::fabs(cachedLensFocalDist_ - cam.focalDistance) > 1e-4f) ||
                           (std::fabs(cachedLensRadius_ - cam.lensRadius) > 1e-6f) ||
                           (std::fabs(cachedSensorWidthMm_ - sensorW) > 1e-4f) ||
                           (std::fabs(cachedHalfDiagMm_ - halfDiagMm) > 1e-3f);
        if (lensChanged) {
            std::vector<LensElement> rawElems;
            int explicitStop = -1;
            CompiledLensSystem compiled{};
            if (LoadLensElementsAuto(cam.lensFile, cam.lensPresetId, &rawElems, &explicitStop) &&
                CompileLensSystem(rawElems, cam.focalDistance, cam.lensRadius, sensorW, aspect,
                                  &compiled, explicitStop, halfDiagMm)) {
                syncBeforeRealloc();
                dLensElements_.Upload(compiled.elements);
                dExitPupils_.Upload(compiled.exitPupils);
                hostRes.lensElements = dLensElements_.Data();
                hostRes.exitPupils = dExitPupils_.Data();
                hostRes.lensElementCount = static_cast<uint32_t>(compiled.elements.size());
                hostRes.exitPupilZones = static_cast<uint32_t>(compiled.exitPupils.size());
                hostRes.lensFilmZMm = compiled.filmZMm;
                hostRes.lensTotalLenMm = compiled.totalLenMm;
                hostRes.lensStopSemiDiamMm = compiled.effectiveStopSemiDiamMm;
                hostRes.lensEffFocalMm =
                    compiled.cardinal.valid ? compiled.cardinal.effFocalLengthMm : 50.0f;
                hostRes.exitPupilDiagMm = compiled.halfDiagMm;
                hostRes.exitPupilArea0 = compiled.exitPupilArea0;
            } else {
                hostRes.lensElements = nullptr;
                hostRes.exitPupils = nullptr;
                hostRes.lensElementCount = 0u;
                hostRes.exitPupilZones = 0u;
            }
            camLensCached_ = true;
            cachedLensFile_ = cam.lensFile;
            cachedLensPresetId_ = cam.lensPresetId;
            cachedLensFocalDist_ = cam.focalDistance;
            cachedLensRadius_ = cam.lensRadius;
            cachedSensorWidthMm_ = sensorW;
            cachedHalfDiagMm_ = halfDiagMm;
            dirty = true;
        }
    } else if (hostRes.lensElements != nullptr) {
        hostRes.lensElements = nullptr;
        hostRes.exitPupils = nullptr;
        hostRes.lensElementCount = 0u;
        hostRes.exitPupilZones = 0u;
        camLensCached_ = false;
        dirty = true;
    }

    if (needBokeh) {
        uint64_t apHash = HashHostTexture(cam.apertureMap);
        bool bokehChanged = !camBokehCached_ || (cachedAperturePath_ != cam.apertureMapPath) ||
                            (cachedApertureHash_ != apHash);
        if (bokehChanged) {
            HostTexture loadedTex;
            const HostTexture* texPtr = nullptr;
            if (cam.apertureMap.Valid()) {
                texPtr = &cam.apertureMap;
            } else if (!cam.apertureMapPath.empty() &&
                       LoadTextureFromFile(cam.apertureMapPath, false, &loadedTex)) {
                texPtr = &loadedTex;
            }
            std::vector<AliasEntry> aliasEntries;
            std::vector<float> maskFloats;
            uint32_t bw = 0u;
            uint32_t bh = 0u;
            if (texPtr != nullptr &&
                BuildBokehApertureData(*texPtr, &aliasEntries, &maskFloats, &bw, &bh)) {
                syncBeforeRealloc();
                dBokehAlias_.Upload(aliasEntries);
                dBokehMask_.Upload(maskFloats);
                hostRes.bokehAlias = dBokehAlias_.Data();
                hostRes.bokehMask = dBokehMask_.Data();
                hostRes.bokehW = bw;
                hostRes.bokehH = bh;
            } else {
                hostRes.bokehAlias = nullptr;
                hostRes.bokehMask = nullptr;
                hostRes.bokehW = 0u;
                hostRes.bokehH = 0u;
            }
            camBokehCached_ = true;
            cachedAperturePath_ = cam.apertureMapPath;
            cachedApertureHash_ = apHash;
            dirty = true;
        }
    } else if (hostRes.bokehAlias != nullptr || hostRes.bokehMask != nullptr) {
        hostRes.bokehAlias = nullptr;
        hostRes.bokehMask = nullptr;
        hostRes.bokehW = 0u;
        hostRes.bokehH = 0u;
        camBokehCached_ = false;
        dirty = true;
    }

    if (needCamKeys) {
        Fnv1a64 fnv;
        for (const CameraKeyframe& ck : cam.motionKeyframes) {
            fnv.MixFloat(ck.time);
            fnv.MixFloat(ck.position.x);
            fnv.MixFloat(ck.position.y);
            fnv.MixFloat(ck.position.z);
            fnv.MixFloat(ck.lookAt.x);
            fnv.MixFloat(ck.lookAt.y);
            fnv.MixFloat(ck.lookAt.z);
            fnv.MixFloat(ck.up.x);
            fnv.MixFloat(ck.up.y);
            fnv.MixFloat(ck.up.z);
        }
        uint64_t kh = fnv.h;
        uint32_t kCount = static_cast<uint32_t>(cam.motionKeyframes.size());
        if (kCount != cachedCamKeysCount_ || kh != cachedCamKeysHash_ ||
            hostRes.camKeys == nullptr) {
            std::vector<CameraKeyframe> sorted = cam.motionKeyframes;
            std::stable_sort(
                sorted.begin(), sorted.end(),
                [](const CameraKeyframe& a, const CameraKeyframe& b) { return a.time < b.time; });
            std::vector<GpuCameraKeyframe> gpuKeys(sorted.size());
            Quaternion prevQ = Quaternion::Identity();
            for (size_t i = 0; i < sorted.size(); ++i) {
                Quaternion q =
                    ComputeCameraPoseQuat(sorted[i].position, sorted[i].lookAt, sorted[i].up);
                if (i > 0u && Quaternion::Dot(prevQ, q) < 0.0f) {
                    q = {-q.x, -q.y, -q.z, -q.w};
                }
                prevQ = q;
                gpuKeys[i] = {sorted[i].position.x,
                              sorted[i].position.y,
                              sorted[i].position.z,
                              sorted[i].time,
                              q.x,
                              q.y,
                              q.z,
                              q.w};
            }
            syncBeforeRealloc();
            dCamKeys_.Upload(gpuKeys);
            hostRes.camKeys = dCamKeys_.Data();
            hostRes.camKeyCount = static_cast<uint32_t>(gpuKeys.size());
            cachedCamKeysHash_ = kh;
            cachedCamKeysCount_ = kCount;
            dirty = true;
        }
    } else if (hostRes.camKeys != nullptr) {
        hostRes.camKeys = nullptr;
        hostRes.camKeyCount = 0u;
        cachedCamKeysCount_ = 0u;
        cachedCamKeysHash_ = 0ull;
        dirty = true;
    }

    if (dirty || dCameraResources_.Size() == 0u) {
        syncBeforeRealloc();
        if (dCameraResources_.Size() < 1u) {
            dCameraResources_.Resize(1u);
        }
        dCameraResources_.Upload(&hostRes, 1u);
    }
    return dCameraResources_.Data();
}

void WavefrontIntegrator::SetActiveResolution(uint32_t width, uint32_t height) {
    if (film_.activeWidth != width || film_.activeHeight != height) {
        camHistory_.InvalidateTemporal();
        sppmStateInitialized_ = false;
    }
    film_.SetActiveResolution(width, height);
}

void WavefrontIntegrator::ResetFilm() {
    camHistory_.AdvanceMotionFrame();
    film_.Reset();
    camHistory_.InvalidateTemporal();
    restirGiSampleActive_ = false;
    restirGbWrittenThisSample_ = false;
    guidingGrid_.Reset();
    if (sppmState_.IsAllocated()) {
        sppmState_.ResetAsync(stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    sppmStateInitialized_ = false;
}

void WavefrontIntegrator::ResetFilmAsync() {
    camHistory_.AdvanceMotionFrame();
    film_.ResetAsync(stream_);
    restirGiSampleActive_ = false;
    restirGbWrittenThisSample_ = false;
    guidingGrid_.ResetAsync(stream_);
    if (sppmState_.IsAllocated()) {
        sppmState_.ResetAsync(stream_);
    }
    sppmStateInitialized_ = false;
}

void WavefrontIntegrator::SetupCommonSidecars(const SceneResource& scene,
                                              const RenderSettings& settings, uint32_t filmPixels,
                                              DeviceSceneView* sceneView) {
    uint32_t effLog2 =
        (settings.targetSpp > 0u) ? CeilLog2U32(settings.targetSpp) : film_.zSobolLog2Spp;
    film_.samplerCfg = PackSamplerConfig(settings.samplerType, effLog2);
    film_.bounceCtrl = PackBounceControl(settings.maxDiffuseDepth, settings.maxGlossyDepth,
                                         settings.maxTransmissionDepth, settings.maxSssDepth,
                                         settings.enablePathRegularization);
    if (settings.enableCryptomatte) {
        film_.passBuffers.EnsureCryptomatte(
            filmPixels, scene.DeviceObjectCryptoHashes(), scene.ObjectCryptoHashCount(),
            scene.DeviceMaterialCryptoHashes(), scene.MaterialCryptoHashCount(),
            scene.BuildCryptomatteManifestJson(false), scene.BuildCryptomatteManifestJson(true),
            stream_);
    } else {
        film_.passBuffers.DisableCryptomatte(stream_);
    }
    if (settings.enableSpectral) {
        EnsureSpectralAllocated();
    }
    if (scene.HasLightLinks()) {
        EnsureLightLinkSidecarsAllocated();
    }
    if (scene.HasShadowLinks()) {
        EnsureShadowLinkSidecarsAllocated();
    }
    EnsureRayDiffAllocated(scene);
    *sceneView = scene.View();
    EnsureProceduralAllocated(scene, sceneView);
    if (scene.HasMediumStackUsers()) {
        EnsureMediumStackAllocated(scene.HasShadowMediumStack());
    }
    if (sceneView->portalCount > 0u) {
        missQueue_.portal.Allocate(missQueue_.capacity);
    }
    EnsureDeviceSceneView(*sceneView);
}

const DeviceSceneView*
WavefrontIntegrator::EnsureDeviceSceneView(const DeviceSceneView& sceneView) {
    return EnsureCachedView1(dSceneView_, cachedSceneView_, sceneViewUploaded_, sceneView);
}

const kernels::ClosestHitViews*
WavefrontIntegrator::EnsureClosestHitViews(const DeviceSceneView& sceneView, bool hasMedia,
                                           const FilmBuffer::View& filmView) {
    kernels::ClosestHitViews host[2]{};
    MissQueue::View mq = missQueue_.GetView();
    HitAreaLightQueue::View lq = hitLightQueue_.GetView();
    MaterialEvalQueue::View matteQ = matteQueue_.GetView();
    MaterialEvalQueue::View glossyQ = glossyQueue_.GetView();
    MaterialEvalQueue::View gmQ = glassMirrorQueue_.GetView();
    MaterialEvalQueue::View spQ = specialMatQueue_.GetView();
    MediumRayQueue::View medQ = hasMedia ? mediumRayQueue_.GetView() : MediumRayQueue::View{};
    FilmBuffer::View cacheFilm = CacheableFilmView(filmView);
    for (int b = 0; b < 2; ++b) {
        host[b].scene = sceneView;
        host[b].rays = rayQueues_[b].GetView();
        host[b].missQ = mq;
        host[b].lightQ = lq;
        host[b].matteQ = matteQ;
        host[b].glossyQ = glossyQ;
        host[b].glassMirrorQ = gmQ;
        host[b].specialMatQ = spQ;
        host[b].mediumQ = medQ;
        host[b].film = cacheFilm;
    }
    return EnsureCachedView2(dClosestHitViews_, cachedClosestHitViews_, closestHitViewsUploaded_,
                             host);
}

const kernels::ShadowTraceViews*
WavefrontIntegrator::EnsureShadowTraceViews(const DeviceSceneView& sceneView,
                                            const FilmBuffer::View& filmView) {
    kernels::ShadowTraceViews host{};
    host.scene = sceneView;
    host.shadowQ = shadowQueue_.GetView();
    host.film = CacheableFilmView(filmView);
    return EnsureCachedView1(dShadowTraceViews_, cachedShadowTraceViews_, shadowTraceViewsUploaded_,
                             host);
}

const kernels::SssTraceViews*
WavefrontIntegrator::EnsureSssTraceViews(const DeviceSceneView& sceneView) {
    kernels::SssTraceViews host[2]{};
    SubsurfaceWalkQueue::View swq = sssWalkQueue_.GetView();
    for (int b = 0; b < 2; ++b) {
        host[b].scene = sceneView;
        host[b].sssRays = sssRayQueues_[b].GetView();
        host[b].sssWalkQ = swq;
    }
    return EnsureCachedView2(dSssTraceViews_, cachedSssTraceViews_, sssTraceViewsUploaded_, host);
}

const kernels::VolumeScatterViews*
WavefrontIntegrator::EnsureVolumeScatterViews(const DeviceSceneView& sceneView,
                                              const FilmBuffer::View& filmView) {
    kernels::VolumeScatterViews host[2]{};
    VolumeScatterQueue::View vq = volumeScatterQueue_.GetView();
    ShadowRayQueue::View sq = shadowQueue_.GetView();
    FilmBuffer::View cacheFilm = CacheableFilmView(filmView);
    for (int b = 0; b < 2; ++b) {
        host[b].scene = sceneView;
        host[b].volScatterQ = vq;
        host[b].nextRays = rayQueues_[b].GetView();
        host[b].shadowQ = sq;
        host[b].film = cacheFilm;
    }
    return EnsureCachedView2(dVolScatterViews_, cachedVolScatterViews_, volScatterViewsUploaded_,
                             host);
}

const kernels::SpecialClosureViews*
WavefrontIntegrator::EnsureSpecialClosureViews(const DeviceSceneView& sceneView,
                                               const FilmBuffer::View& filmView) {
    kernels::SpecialClosureViews host[2]{};
    ClosureQueues::View cq = closureQueues_.GetView();
    ShadowRayQueue::View sq = shadowQueue_.GetView();
    FilmBuffer::View cacheFilm = CacheableFilmView(filmView);
    for (int b = 0; b < 2; ++b) {
        host[b].scene = sceneView;
        host[b].queues = cq;
        host[b].nextRays = rayQueues_[b].GetView();
        host[b].shadowQ = sq;
        host[b].film = cacheFilm;
    }
    return EnsureCachedView2(dSpecialClosureViews_, cachedSpecialClosureViews_,
                             specialClosureViewsUploaded_, host);
}

const kernels::SppmEyePassViews*
WavefrontIntegrator::EnsureSppmEyePassViews(const DeviceSceneView& sceneView,
                                            const FilmBuffer::View& eyeFilmView) {
    kernels::SppmEyePassViews host[2]{};
    ClosureQueues::View cq = closureQueues_.GetView();
    ShadowRayQueue::View sq = shadowQueue_.GetView();
    SppmVisiblePointBuffer::View vp = sppmVp_.GetView();
    FilmBuffer::View cacheFilm = CacheableFilmView(eyeFilmView);
    for (int b = 0; b < 2; ++b) {
        host[b].scene = sceneView;
        host[b].queues = cq;
        host[b].nextRays = rayQueues_[b].GetView();
        host[b].shadowQ = sq;
        host[b].eyeFilm = cacheFilm;
        host[b].vp = vp;
    }
    return EnsureCachedView2(dSppmEyeViews_, cachedSppmEyeViews_, sppmEyeViewsUploaded_, host);
}

bool WavefrontIntegrator::EvaluateSurfaceClosures(const SceneResource& scene,
                                                  const DeviceSceneView& sceneView, uint32_t depth,
                                                  uint32_t sampleIdx, uint32_t width,
                                                  const FilmBuffer::View& filmView,
                                                  uint32_t tileGrid) {
    if (scene.HasProceduralShaders()) {
        if (scene.HasSpecial()) {
            kernels::LaunchResolveMixMaterials(tileGrid, sceneView, specialMatQueue_.GetView(),
                                               depth, sampleIdx, filmView.activeWidth,
                                               filmView.samplerCfg, stream_);
        }
        ForEachActiveMaterialQueue(scene, [&](MaterialEvalQueue& q) {
            kernels::LaunchEvalProceduralShaders(tileGrid, sceneView, q.GetView(), stream_);
        });
    }

    const bool hasSurfaceQueues =
        scene.HasMatte() || scene.HasGlossy() || scene.HasGlassMirror() || scene.HasSpecial();
    if (!hasSurfaceQueues) return false;

    ClosureQueues::View closureView = closureQueues_.GetView();
    MaterialEvalQueue::View matteV =
        scene.HasMatte() ? matteQueue_.GetView() : MaterialEvalQueue::View{};
    MaterialEvalQueue::View glossyV =
        scene.HasGlossy() ? glossyQueue_.GetView() : MaterialEvalQueue::View{};
    MaterialEvalQueue::View glassMirrorV =
        scene.HasGlassMirror() ? glassMirrorQueue_.GetView() : MaterialEvalQueue::View{};
    kernels::LaunchEvalStandardClosuresBatch(
        tileGrid, sceneView, matteV, glossyV, glassMirrorV, closureView.standard,
        scene.HasSpecial() ? closureView.special.count : nullptr, depth, filmView.bounceCtrl,
        stream_);
    if (scene.HasSpecial()) {
        kernels::LaunchEvalSurfaceClosure(true, tileGrid, sceneView, specialMatQueue_.GetView(),
                                          closureView, depth, sampleIdx, width, filmView.samplerCfg,
                                          filmView.bounceCtrl, stream_);
    }
    return true;
}

void WavefrontIntegrator::LaunchCameraRaysForTile(const CameraParams& cam, const GpuCamera& gpuCam,
                                                  const RenderTile& tile, uint32_t sampleIdx,
                                                  const RenderSettings& settings,
                                                  const DeviceSceneView& sceneView,
                                                  const FilmBuffer::View& filmView,
                                                  bool adaptiveActive) {
    camHistory_.RecordCurrentFrame(gpuCam);
    const GpuCameraResources* camResPtr = EnsureCameraResources(cam, gpuCam);
    const bool compactCameraRays = adaptiveActive || (cam.type == CameraType::kRealistic) ||
                                   (cam.lensPresetId > 0u) || (cam.type == CameraType::kFisheye) ||
                                   (cam.catsEyeStrength > 0.0f) || (cam.radialK1 != 0.0f) ||
                                   (cam.radialK2 != 0.0f);
    if (compactCameraRays) {
        rayQueues_[0].count.ZeroAsync(stream_);
    }
    kernels::LaunchGenerateCameraRays(
        gpuCam, tile, sampleIdx, settings.pixelFilter, settings.filterRadius, settings.filterSigma,
        settings.filterB, settings.filterC, sceneView.volumeRes, camResPtr, rayQueues_[0].GetView(),
        filmView, adaptiveActive, compactCameraRays, settings.enableSpectral, stream_);
}

OptixLaunchParams WavefrontIntegrator::BuildBaseOptixParams(const SceneResource& scene,
                                                            const DeviceSceneView& sceneView,
                                                            uint32_t sampleIdx,
                                                            const FilmBuffer::View& filmView) {
    OptixLaunchParams base{};
    if (scene.UsingOptix()) {
#if defined(PBRT_HAS_OPTIX)
        base.traversable = scene.Optix().TraversableHandle();
        base.scene = sceneView;
        base.sampleIdx = sampleIdx;
        base.twoLevel = scene.IsTwoLevel() ? 1u : 0u;
        base.hasHwExtraPrims = scene.Optix().HasHwExtraPrims() ? 1u : 0u;
        base.film = filmView;
        base.totalRays = dTotalRaysTraced_.Data();
#endif
    }
    return base;
}

void WavefrontIntegrator::TraceShadowRaysAsync(const SceneResource& scene,
                                               const DeviceSceneView& sceneView,
                                               const OptixLaunchParams& baseOptixParams,
                                               uint32_t launchW, uint32_t cwbvhGrid,
                                               uint32_t sampleIdx, const FilmBuffer::View& filmView,
                                               uint8_t* restirOccPtr) {
    if (scene.UsingOptix()) {
#if defined(PBRT_HAS_OPTIX)
        OptixLaunchParams shadowParams = baseOptixParams;
        shadowParams.shadowQ = shadowQueue_.GetView();
        shadowParams.restirOccluded = restirOccPtr;
        scene.Optix().LaunchShadowRays(shadowParams, launchW, stream_);
#endif
    } else {
        const bool useInterfaceShadow =
            scene.HasInterfaceMaterials() || scene.HasMeshBoundedMedia();
        const kernels::ShadowTraceViews* dShViews = EnsureShadowTraceViews(sceneView, filmView);
        kernels::LaunchTraceShadowRays(
            scene.IsTwoLevel(), useInterfaceShadow, cwbvhGrid, sceneView, dShViews,
            shadowQueue_.GetView(), sampleIdx, dTotalRaysTraced_.Data(), dRayCursor_.Data() + 1,
            dBvhOverflowBase_.Data(), dBvhOverflowMask_.Data(), dBvhOverflowCount_.Data(),
            restirOccPtr, stream_, scene.HasProceduralOpacity(), dProcRawHits_.Data(),
            dProcShadowIfc_.Data());
    }
}

void WavefrontIntegrator::LaunchPrimaryTraceAndLights(
    const SceneResource& scene, const DeviceSceneView& sceneView,
    const OptixLaunchParams& baseOptixParams, uint32_t depth, uint32_t sampleIdx, int cur, int next,
    uint32_t tilePixels, uint32_t tileGrid, const uint32_t* sortedIdxPtr, bool hasMedia,
    bool hasSss, const FilmBuffer::View& filmView, const RenderSettings& settings,
    OptixLaunchParams* outOptixParams, unsigned long long* totalRaysPtr) {
    unsigned long long* raysCounter =
        (totalRaysPtr != nullptr) ? totalRaysPtr : dTotalRaysTraced_.Data();
    BounceQueueCounters bounceCounters{};
    bounceCounters.missCount = missQueue_.count.Data();
    bounceCounters.hitLightCount = hitLightQueue_.count.Data();
    bounceCounters.matteCount = matteQueue_.count.Data();
    bounceCounters.glossyCount = glossyQueue_.count.Data();
    bounceCounters.glassMirrorCount = glassMirrorQueue_.count.Data();
    bounceCounters.specialMatCount = specialMatQueue_.count.Data();
    bounceCounters.sssRay0Count = hasSss ? sssRayQueues_[0].count.Data() : nullptr;
    bounceCounters.mediumRayCount = hasMedia ? mediumRayQueue_.count.Data() : nullptr;
    bounceCounters.volScatterCount = hasMedia ? volumeScatterQueue_.count.Data() : nullptr;
    bounceCounters.shadowCount = shadowQueue_.count.Data();
    bounceCounters.nextRayCount = rayQueues_[next].count.Data();
    bounceCounters.rayCursors = dRayCursor_.Data();
    bounceCounters.closureStdCount = closureQueues_.standard.count.Data();
    kernels::LaunchResetBounceQueues(bounceCounters, stream_);

    const bool twoLevel = scene.IsTwoLevel();
    OptixLaunchParams optixParams = baseOptixParams;
    const bool needHitViews = !scene.UsingOptix() || hasMedia ||
                              SceneHasInfiniteOrSunLight(sceneView) || sceneView.lightCount > 0u ||
                              sceneView.hasAnalyticLights != 0u;
    const kernels::ClosestHitViews* dHitViews =
        needHitViews ? EnsureClosestHitViews(sceneView, hasMedia, filmView) : nullptr;
    if (scene.UsingOptix()) {
#if defined(PBRT_HAS_OPTIX)
        optixParams.rays = rayQueues_[cur].GetView();
        optixParams.sortedRayIdx = sortedIdxPtr;
        optixParams.depth = depth;
        optixParams.missQ = missQueue_.GetView();
        optixParams.lightQ = hitLightQueue_.GetView();
        optixParams.matteQ = matteQueue_.GetView();
        optixParams.glossyQ = glossyQueue_.GetView();
        optixParams.glassMirrorQ = glassMirrorQueue_.GetView();
        optixParams.specialMatQ = specialMatQueue_.GetView();
        optixParams.sssWalkQ = hasSss ? sssWalkQueue_.GetView() : SubsurfaceWalkQueue::View{};
        optixParams.mediumQ = hasMedia ? mediumRayQueue_.GetView() : MediumRayQueue::View{};
        optixParams.shadowQ = shadowQueue_.GetView();
        optixParams.restirOccluded = nullptr;
        optixParams.totalRays = raysCounter;
        scene.Optix().LaunchClosestHit(optixParams, tilePixels, stream_);
#endif
    } else {
        kernels::LaunchTraceClosestHit(
            twoLevel, tileGrid, sceneView, dHitViews + cur, rayQueues_[cur].GetView(), sortedIdxPtr,
            depth, sampleIdx, raysCounter, dRayCursor_.Data() + 0, dBvhOverflowBase_.Data(),
            dBvhOverflowMask_.Data(), dBvhOverflowCount_.Data(), stream_,
            scene.HasProceduralShaders(), scene.HasProceduralOpacity(), dProcRawHits_.Data());
    }
    if (outOptixParams != nullptr) *outOptixParams = optixParams;

    if (hasMedia) {
        const kernels::VolumeScatterViews* dVolViews =
            EnsureVolumeScatterViews(sceneView, filmView);
        kernels::LaunchSampleMedium(twoLevel, tileGrid, sceneView, dHitViews + cur, depth,
                                    sampleIdx, settings.indirectClamp, settings.enableEquiangular,
                                    volumeScatterQueue_.GetView(), shadowQueue_.GetView(), stream_);
        kernels::LaunchShadeVolumeScatter(
            tileGrid, dVolViews + next, depth, sampleIdx, settings.volumeMaxDepth,
            settings.rrStartDepth, settings.indirectClamp, settings.enableEquiangular, stream_);
    }

    if (SceneHasInfiniteOrSunLight(sceneView)) {
        kernels::LaunchHandleMissRays(tileGrid, dHitViews + cur, depth, settings.indirectClamp,
                                      stream_, settings.transparentBackground);
    }
    if (sceneView.lightCount > 0u || sceneView.hasAnalyticLights != 0u) {
        kernels::LaunchHandleAreaLightHits(tileGrid, dHitViews + cur, depth, settings.indirectClamp,
                                           stream_);
    }
}

void WavefrontIntegrator::RunSssWalkLoop(const SceneResource& scene,
                                         const DeviceSceneView& sceneView,
                                         OptixLaunchParams* optixParams, uint32_t depth,
                                         uint32_t sampleIdx, int next, uint32_t tilePixels,
                                         uint32_t tileGrid, const FilmBuffer::View& filmView,
                                         const RenderSettings& settings,
                                         unsigned long long* totalRaysPtr) {
    unsigned long long* raysCounter =
        (totalRaysPtr != nullptr) ? totalRaysPtr : dTotalRaysTraced_.Data();
    const bool useOptix = scene.UsingOptix();
    const bool twoLevel = scene.IsTwoLevel();
    const kernels::SssTraceViews* dSssViews = useOptix ? nullptr : EnsureSssTraceViews(sceneView);
    int curSss = 0;
    uint32_t activeBound = tilePixels;
    for (int sssStep = 0; sssStep < settings.sssMaxSteps; ++sssStep) {
        if (sssStep == 0 || sssStep == 1 || (sssStep & 3) == 0) {
            const uint32_t* cntPtr = sssRayQueues_[curSss].count.Data();
            CUDA_CHECK(cudaMemcpyAsync(hPinnedSssCount_.Data(), cntPtr, 4u, cudaMemcpyDeviceToHost,
                                       stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            activeBound = std::min(tilePixels, hPinnedSssCount_[0]);
            if (activeBound == 0u) break;
        }
        int nextSss = 1 - curSss;
        kernels::LaunchResetSssStep(sssWalkQueue_.count.Data(), sssRayQueues_[nextSss].count.Data(),
                                    dRayCursor_.Data() + 2, stream_);

        uint32_t sssGrid = std::max(
            1u, std::min(tileGrid, (activeBound + kernels::kBlockSize - 1u) / kernels::kBlockSize));
        if (useOptix) {
#if defined(PBRT_HAS_OPTIX)
            optixParams->sssRays = sssRayQueues_[curSss].GetView();
            optixParams->sssWalkQ = sssWalkQueue_.GetView();
            optixParams->totalRays = raysCounter;
            scene.Optix().LaunchSssRays(*optixParams, activeBound, stream_);
#else
            (void)optixParams;
#endif
        } else {
            kernels::LaunchTraceSssRays(twoLevel, sssGrid, sceneView, dSssViews + curSss,
                                        sssRayQueues_[curSss].GetView(), sampleIdx, raysCounter,
                                        dRayCursor_.Data() + 2, dBvhOverflowBase_.Data(),
                                        dBvhOverflowMask_.Data(), dBvhOverflowCount_.Data(),
                                        stream_, scene.HasProceduralOpacity());
        }

        kernels::LaunchStepSubsurface(
            sssGrid, EnsureDeviceSceneView(sceneView), sssWalkQueue_.GetView(), depth,
            static_cast<uint32_t>(sssStep), sampleIdx, settings.rrStartDepth,
            settings.indirectClamp, sssRayQueues_[nextSss].GetView(), rayQueues_[next].GetView(),
            shadowQueue_.GetView(), filmView.activeWidth, filmView.samplerCfg, filmView.bounceCtrl,
            filmView.passFilm, stream_);
        curSss = nextSss;
    }
}

void WavefrontIntegrator::ConfigureTileBouncePassBuffers(const SceneResource& scene,
                                                         const RenderSettings& settings,
                                                         uint32_t filmPixels,
                                                         bool* outWantLightGroups,
                                                         bool* outWantLpe) {
    if (scene.HasShadowCatcherMaterials() || settings.aovMode == AOVViewMode::kShadowCatcher) {
        film_.EnsureShadowCatcherAllocated(stream_);
    } else if (scene.HasHoldoutMaterials() || settings.aovMode == AOVViewMode::kAlpha) {
        film_.EnsureAlphaAllocated(stream_);
    }
    const bool wantLightGroups = settings.enableLightGroups;
    if (wantLightGroups) {
        film_.passBuffers.EnsureLightGroups(filmPixels, scene.LightGroupNames(), stream_);
    } else {
        film_.passBuffers.DisableLightGroups(stream_);
    }
    bool wantLpe = !settings.lpeExpressions.empty();
    if (wantLpe) {
        Fnv1a64 lpeFnv;
        for (const LpeSpec& sp : settings.lpeExpressions) {
            lpeFnv.MixStr(sp.name);
            lpeFnv.MixStr(sp.expression);
        }
        for (const std::string& gn : scene.LightGroupNames()) {
            lpeFnv.MixStr(gn);
        }
        const uint64_t lpeHash = lpeFnv.h;
        if (film_.passBuffers.lpeSpecHash != lpeHash || !film_.passBuffers.HasLpe() ||
            film_.passBuffers.dLpeDfa.Size() < 1u) {
            GpuLpeDfa dfa{};
            std::string lpeErr;
            if (CompileLpeSet(settings.lpeExpressions, scene.LightGroupNames(), &dfa, &lpeErr) &&
                dfa.aovCount > 0u) {
                std::vector<std::string> lpeNames;
                lpeNames.reserve(settings.lpeExpressions.size());
                for (const LpeSpec& sp : settings.lpeExpressions) {
                    lpeNames.push_back(sp.name);
                }
                film_.passBuffers.EnsureLpe(filmPixels, lpeNames, dfa, lpeHash, stream_);
            } else {
                std::fprintf(stderr, "LPE compile error: %s\n", lpeErr.c_str());
                film_.passBuffers.DisableLpe(stream_);
                wantLpe = false;
            }
        }
    } else {
        film_.passBuffers.DisableLpe(stream_);
    }
    *outWantLightGroups = wantLightGroups;
    *outWantLpe = wantLpe;
}

bool WavefrontIntegrator::PrepareTileBouncePlan(const SceneResource& scene,
                                                const RenderSettings& settings,
                                                const RenderTile& tile, int startDepth,
                                                int endDepth, TileBouncePlan* outPlan,
                                                DeviceSceneView* outSceneView,
                                                FilmBuffer::View* outFilmView) {
    TileBouncePlan plan{};
    plan.width = film_.activeWidth;
    plan.height = film_.activeHeight;
    plan.clampedStart = std::max(0, startDepth);
    plan.clampedEnd = std::min(endDepth, settings.maxDepth);
    if (plan.width == 0u || plan.height == 0u || tile.w == 0u || tile.h == 0u ||
        plan.clampedStart >= plan.clampedEnd) {
        return false;
    }
    const uint32_t filmPixels = film_.width * film_.height;
    bool wantLightGroups = false;
    bool wantLpe = false;
    ConfigureTileBouncePassBuffers(scene, settings, filmPixels, &wantLightGroups, &wantLpe);

    DeviceSceneView sceneView = scene.View();
    plan.framePixels = plan.width * plan.height;
    plan.tilePixels = tile.w * tile.h;
    plan.isFullFrame =
        (tile.x == 0u && tile.y == 0u && tile.w == plan.width && tile.h == plan.height);
    plan.adaptiveActive = (settings.adaptiveThreshold > 0.0f);
    const bool passBlocksSpecializedSamplers =
        wantLightGroups || wantLpe || scene.HasLightLinks() || scene.HasShadowLinks();
    plan.restirActive = settings.enableRestirDI && plan.isFullFrame && scene.HasAnyLight() &&
                        !passBlocksSpecializedSamplers;
    plan.hasMedia = scene.HasMedia();
    plan.hasSss = scene.HasSubsurface();
    plan.guidingActive = settings.enablePathGuiding;
    plan.spatialK = std::min(settings.restirSpatialSamples, kRestirMaxSpatialK);
    plan.spatialPasses =
        (plan.spatialK > 0u) ? std::max(1u, std::min(settings.restirSpatialPasses, 4u)) : 0u;
    const uint32_t visSlotsPerPixel = std::max(2u, plan.spatialK * 2u);

    if (!settings.enableRestirDI || passBlocksSpecializedSamplers) {
        camHistory_.hasPrevRestir = false;
    }
    if (!settings.enableRestirGI || passBlocksSpecializedSamplers) {
        camHistory_.hasPrevGi = false;
    }
    if (lastRestirW_ != plan.width || lastRestirH_ != plan.height) {
        camHistory_.InvalidateTemporal();
        lastRestirW_ = plan.width;
        lastRestirH_ = plan.height;
    }

    if (plan.clampedStart == 0) {
        restirGiSampleActive_ =
            settings.enableRestirGI && (settings.maxDepth > 1) && !passBlocksSpecializedSamplers;
        restirGbWrittenThisSample_ = plan.restirActive || restirGiSampleActive_;
        if (restirGiSampleActive_) restirGiActiveTile_ = tile;
    }
    plan.restirGiActive = restirGiSampleActive_;
    plan.smsActive = settings.enableSmsCaustics && !passBlocksSpecializedSamplers &&
                     (sceneView.specularPrimCount > 0u) &&
                     (sceneView.lightNodeCount > 0u || sceneView.directionalCount > 0u);

    if (plan.restirActive) EnsureRestirAllocated(plan.framePixels, visSlotsPerPixel);
    if (plan.restirGiActive) EnsureRestirGiAllocated(plan.framePixels, visSlotsPerPixel);
    if (plan.smsActive) EnsureSmsAllocated(plan.tilePixels);
    if (plan.hasMedia) {
        mediumRayQueue_.Resize(plan.tilePixels);
        volumeScatterQueue_.Resize(plan.tilePixels);
        if (shadowQueue_.capacity < plan.tilePixels * 3u) {
            shadowQueue_.Resize(plan.tilePixels * 3u);
        }
    }
    if (plan.hasSss) EnsureSssAllocated(plan.tilePixels, settings.enableSpectral);
    if (plan.guidingActive) EnsureGuidingAllocated(plan.tilePixels);
    SetupCommonSidecars(scene, settings, filmPixels, &sceneView);
    if (NeedsPathStateTracking(film_.bounceCtrl) || wantLpe) EnsurePathStateAllocated();
    if (scene.HasSpecial()) {
        closureQueues_.EnsureSpecialAllocated(closureQueues_.standard.capacity);
        closureQueues_.EnsureLayeredBottomAllocated(closureQueues_.standard.capacity);
    }
    if (plan.hasSss || scene.HasLightLinks()) closureQueues_.EnsureObjectIdAllocated();
    if (wantLightGroups || wantLpe) {
        shadowQueue_.shadowPassTag.Allocate(shadowQueue_.capacity);
    } else if (shadowQueue_.shadowPassTag.IsAllocated()) {
        shadowQueue_.shadowPassTag.Free();
    }

    const FilmBuffer::View filmView = film_.GetView();
    plan.activeGbView = (plan.restirActive || plan.restirGiActive)
                            ? restirGb_[curRestirGb_].GetView()
                            : PrimaryGBuffer::View{};
    plan.giCapView =
        plan.restirGiActive
            ? GiSnapshotBuffer::CaptureView{giSnap_.bounceBetaPdf.Data(),
                                            giCurCapture_.valid.Data(), giSnap_.capacity}
            : GiSnapshotBuffer::CaptureView{};
    plan.tileGrid = std::max(1u, std::min(fixedGrid_, (plan.tilePixels + kernels::kBlockSize - 1u) /
                                                          kernels::kBlockSize));
    plan.sortGrid = std::max(1u, std::min(fixedGrid_, (plan.tilePixels + 255u) / 256u));
    plan.guidingCellsPtr = plan.guidingActive ? guidingGrid_.Data() : nullptr;
    plan.guidingPathView = plan.guidingActive
                               ? guidingPathBuf_.GetView(tile.x, tile.y, tile.w, plan.width)
                               : GuidingPathBuffer::View{};
    plan.hasPassThrough = scene.HasPassThroughPotential();
    int extraBounces = plan.hasPassThrough ? static_cast<int>(kMaxInterfacePassThrough) : 0;
    if (plan.hasMedia && settings.volumeMaxDepth > 0) extraBounces += settings.volumeMaxDepth;
    plan.loopEnd = (extraBounces > 0 && plan.clampedEnd >= settings.maxDepth)
                       ? (plan.clampedEnd + extraBounces)
                       : plan.clampedEnd;

    kernels::StandardShadeViews hostStdViews[2]{};
    const ClosureQueue::View stdClosureV = closureQueues_.standard.GetView();
    const ShadowRayQueue::View shadowV = shadowQueue_.GetView();
    const FilmBuffer::View cacheFilm = CacheableFilmView(filmView);
    for (int b = 0; b < 2; ++b) {
        hostStdViews[b].scene = sceneView;
        hostStdViews[b].closures = stdClosureV;
        hostStdViews[b].nextRays = rayQueues_[b].GetView();
        hostStdViews[b].shadowQ = shadowV;
        hostStdViews[b].film = cacheFilm;
    }
    (void)EnsureCachedView2(dStdShadeViews_, cachedStdShadeViews_, stdShadeViewsUploaded_,
                            hostStdViews);

    *outPlan = plan;
    *outSceneView = sceneView;
    *outFilmView = filmView;
    return true;
}

void WavefrontIntegrator::TraceRestirVisAsync(const SceneResource& scene,
                                              const DeviceSceneView& sceneView,
                                              const OptixLaunchParams& baseOptixParams,
                                              uint32_t visRays, uint32_t cwbvhGrid,
                                              uint32_t sampleIdx,
                                              const FilmBuffer::View& filmView) {
    uint8_t* occ = dRestirOccluded_.Data();
    CUDA_CHECK(cudaMemsetAsync(occ, 0, static_cast<size_t>(visRays), stream_));
    TraceShadowRaysAsync(scene, sceneView, baseOptixParams, visRays, cwbvhGrid, sampleIdx, filmView,
                         occ);
}

void WavefrontIntegrator::ShadeSurfaceClosuresBounce(
    const SceneResource& scene, const DeviceSceneView& sceneView, const RenderSettings& settings,
    const TileBouncePlan& plan, const FilmBuffer::View& filmView, OptixLaunchParams* optixParams,
    uint32_t depth, uint32_t sampleIdx, int next, bool restirGbThisBounce,
    RestirBounceFlags restirBounceFlags) {
    const ClosureQueues::View closureView = closureQueues_.GetView();
    kernels::LaunchShadeStandardClosures(
        settings.enableSpectral, restirGbThisBounce, plan.tileGrid, dStdShadeViews_.Data() + next,
        depth, sampleIdx, settings.maxDepth, settings.rrStartDepth, settings.indirectClamp,
        filmView.activeWidth, filmView.samplerCfg, filmView.bounceCtrl, filmView.passFilm,
        plan.activeGbView, restirBounceFlags, plan.giCapView, plan.guidingCellsPtr,
        plan.guidingPathView, plan.smsActive, stream_);

    if (scene.HasSpecial()) {
        const kernels::SpecialClosureViews* dSpecViews =
            EnsureSpecialClosureViews(sceneView, filmView);
        const SssRayQueue::View sssRay0View =
            plan.hasSss ? sssRayQueues_[0].GetView() : SssRayQueue::View{};
        kernels::LaunchEvalSpecialClosuresNee(settings.enableSpectral, plan.tileGrid, sceneView,
                                              closureView.special, dSpecViews + next, depth,
                                              sampleIdx, settings.indirectClamp, stream_);
        if (plan.hasPassThrough || static_cast<int>(depth) + 1 < settings.maxDepth) {
            kernels::LaunchSampleSpecialClosuresBounce(
                settings.enableSpectral, plan.tileGrid, sceneView, closureView.special,
                dSpecViews + next, depth, sampleIdx, settings.maxDepth, settings.rrStartDepth,
                sssRay0View, stream_);
        }
        if (plan.hasSss &&
            (plan.hasPassThrough || static_cast<int>(depth) + 1 < settings.maxDepth) &&
            settings.sssMaxSteps > 0) {
            RunSssWalkLoop(scene, sceneView, optixParams, depth, sampleIdx, next, plan.tilePixels,
                           plan.tileGrid, filmView, settings, dTotalRaysTraced_.Data());
        }
    }

    if (scene.HasShadowCatcherMaterials() && (depth == 0u || plan.hasPassThrough)) {
        const DeviceSceneView* dScene = EnsureDeviceSceneView(sceneView);
        kernels::LaunchEvalShadowCatcherClosure(plan.tileGrid, dScene, closureView.standard, depth,
                                                sampleIdx, shadowQueue_.GetView(), filmView,
                                                stream_);
        if (scene.HasSpecial()) {
            kernels::LaunchEvalShadowCatcherClosure(plan.tileGrid, dScene, closureView.special,
                                                    depth, sampleIdx, shadowQueue_.GetView(),
                                                    filmView, stream_);
        }
    }
}

void WavefrontIntegrator::RunSmsCausticsPass(const SceneResource& scene,
                                             const DeviceSceneView& sceneView,
                                             const OptixLaunchParams& baseOptixParams,
                                             const RenderSettings& settings,
                                             const TileBouncePlan& plan,
                                             const FilmBuffer::View& filmView, uint32_t depth,
                                             uint32_t sampleIdx) {
    shadowQueue_.count.ZeroAsync(stream_);
    uint32_t* shadowCurPtr = dRayCursor_.Data() + 1;
    CUDA_CHECK(cudaMemsetAsync(shadowCurPtr, 0, sizeof(uint32_t), stream_));
    smsBuf_.count.ZeroAsync(stream_);
    CUDA_CHECK(cudaMemsetAsync(dSmsOccluded_.Data(), 0, static_cast<size_t>(plan.tilePixels) * 2u,
                               stream_));

    kernels::LaunchEvalSmsCausticsClosure(settings.enableSpectral, plan.tileGrid,
                                          dSceneView_.Data(), closureQueues_.standard.GetView(),
                                          depth, sampleIdx, settings.indirectClamp,
                                          shadowQueue_.GetView(), smsBuf_.GetView(), stream_);

    TraceShadowRaysAsync(scene, sceneView, baseOptixParams, plan.tilePixels * 2u, plan.tileGrid,
                         sampleIdx, filmView, dSmsOccluded_.Data());

    kernels::LaunchApplySmsCaustics(plan.tileGrid, dSceneView_.Data(), smsBuf_.GetView(),
                                    shadowQueue_.GetView(), dSmsOccluded_.Data(), sampleIdx,
                                    filmView, stream_);
}

void WavefrontIntegrator::RunRestirDiPass(const SceneResource& scene,
                                          const DeviceSceneView& sceneView,
                                          const OptixLaunchParams& baseOptixParams,
                                          const RenderSettings& settings, const GpuCamera& gpuCam,
                                          const TileBouncePlan& plan,
                                          const FilmBuffer::View& filmView, uint32_t sampleIdx) {
    shadowQueue_.count.ZeroAsync(stream_);
    uint32_t* shadowCurPtr = dRayCursor_.Data() + 1;
    CUDA_CHECK(cudaMemsetAsync(shadowCurPtr, 0, sizeof(uint32_t), stream_));

    const DeviceSceneView* dScene = dSceneView_.Data();
    const uint32_t restirGrid = (plan.framePixels + kernels::kBlockSize - 1u) / kernels::kBlockSize;
    const uint32_t prevGbIdx = 1u - curRestirGb_;
    const uint32_t prevResIdx = prevRestirRes_;
    const uint32_t outResIdx = (prevResIdx == 2u) ? 3u : 2u;

    kernels::LaunchReSTIRInitialCandidates(
        restirGrid, dScene, plan.activeGbView, plan.framePixels, sampleIdx,
        settings.restirCandidates, restirRes_[0].GetView(), shadowQueue_.GetView(), stream_);
    TraceRestirVisAsync(scene, sceneView, baseOptixParams, plan.framePixels, plan.tileGrid,
                        sampleIdx, filmView);
    kernels::LaunchReSTIRApplyInitialVis(restirGrid, plan.activeGbView, restirRes_[0].GetView(),
                                         plan.framePixels, dRestirOccluded_.Data(),
                                         shadowQueue_.count.Data(), shadowCurPtr, stream_);

    auto* finalDiBuf = RunRestirReusePasses(
        scene, sceneView, baseOptixParams, sampleIdx, filmView, camHistory_.hasPrevRestir,
        plan.framePixels, plan.tileGrid, plan.spatialK, plan.spatialPasses, &restirRes_[0],
        &restirRes_[1], &restirRes_[outResIdx],
        [&](DiReservoirBuffer* curIn) {
            kernels::LaunchReSTIRTemporalPrep(
                restirGrid, dScene, gpuCam, camHistory_.prevRestirCam, plan.width, plan.height,
                plan.activeGbView, restirGb_[prevGbIdx].GetView(), filmView.linearMotion,
                filmView.motionX, filmView.motionY, filmView.hitSamples, curIn->GetView(),
                restirRes_[prevResIdx].GetView(), dRestirNeighborPix_.Data(),
                dRestirVisMask_.Data(), shadowQueue_.GetView(), stream_);
        },
        [&](DiReservoirBuffer* curIn, DiReservoirBuffer* outBuf) {
            kernels::LaunchReSTIRTemporalCombine(
                restirGrid, dScene, plan.framePixels, sampleIdx, plan.activeGbView,
                restirGb_[prevGbIdx].GetView(), curIn->GetView(), restirRes_[prevResIdx].GetView(),
                outBuf->GetView(), dRestirNeighborPix_.Data(), dRestirVisMask_.Data(),
                dRestirOccluded_.Data(), shadowQueue_.count.Data(), shadowCurPtr, stream_);
        },
        [&](uint32_t passIdx, DiReservoirBuffer* curIn) {
            kernels::LaunchReSTIRSpatialPrep(
                restirGrid, dScene, gpuCam, plan.width, plan.height, sampleIdx, passIdx,
                plan.spatialK, plan.activeGbView, curIn->GetView(), dRestirNeighborPix_.Data(),
                dRestirVisMask_.Data(), shadowQueue_.GetView(), stream_);
        },
        [&](uint32_t passIdx, DiReservoirBuffer* curIn, DiReservoirBuffer* outBuf) {
            kernels::LaunchReSTIRSpatialCombine(
                restirGrid, dScene, plan.framePixels, sampleIdx, passIdx, plan.spatialK,
                plan.activeGbView, curIn->GetView(), outBuf->GetView(), dRestirNeighborPix_.Data(),
                dRestirVisMask_.Data(), dRestirOccluded_.Data(), shadowQueue_.count.Data(),
                shadowCurPtr, stream_);
        });
    const uint32_t curSpatialIn = static_cast<uint32_t>(finalDiBuf - restirRes_);

    kernels::LaunchReSTIRSpatialResolveAndShade(restirGrid, dScene, plan.framePixels, sampleIdx,
                                                plan.activeGbView, finalDiBuf->GetView(), filmView,
                                                stream_);

    camHistory_.prevRestirCam = gpuCam;
    prevRestirRes_ = curSpatialIn;
    camHistory_.hasPrevRestir = true;
}

void WavefrontIntegrator::RunRestirGiPass(const SceneResource& scene,
                                          const DeviceSceneView& sceneView,
                                          const OptixLaunchParams& baseOptixParams,
                                          const RenderSettings& settings, const GpuCamera& gpuCam,
                                          const TileBouncePlan& plan,
                                          const FilmBuffer::View& filmView, uint32_t sampleIdx) {
    const RenderTile giTile = restirGiActiveTile_;
    const uint32_t giTilePixels = giTile.w * giTile.h;
    const uint32_t giGrid1D = std::max(
        1u, std::min(fixedGrid_, (giTilePixels + kernels::kBlockSize - 1u) / kernels::kBlockSize));
    uint32_t* shadowCurPtr = dRayCursor_.Data() + 1;
    shadowQueue_.count.ZeroAsync(stream_);
    CUDA_CHECK(cudaMemsetAsync(shadowCurPtr, 0, sizeof(uint32_t), stream_));

    const DeviceSceneView* dScene = dSceneView_.Data();
    kernels::LaunchHarvestRestirGiSample(dScene, giTile, plan.width, filmView, plan.activeGbView,
                                         giSnap_.GetView(), giCurCapture_.GetView(), stream_);

    const uint32_t prevGbIdx = 1u - curRestirGb_;
    auto* spatialInBuf = RunRestirReusePasses(
        scene, sceneView, baseOptixParams, sampleIdx, filmView, camHistory_.hasPrevGi, giTilePixels,
        giGrid1D, plan.spatialK, plan.spatialPasses, &giCurCapture_, &restirGiRes_[1],
        &restirGiRes_[0],
        [&](GiReservoirBuffer* curIn) {
            kernels::LaunchRestirGiTemporalPrep(
                dScene, giTile, plan.width, plan.height, gpuCam, camHistory_.prevGiCam,
                plan.activeGbView, restirGb_[prevGbIdx].GetView(), filmView.linearMotion,
                filmView.motionX, filmView.motionY, filmView.hitSamples, curIn->GetView(),
                restirGiRes_[0].GetView(), dRestirNeighborPix_.Data(), dRestirVisMask_.Data(),
                shadowQueue_.GetView(), stream_);
        },
        [&](GiReservoirBuffer* curIn, GiReservoirBuffer* outBuf) {
            kernels::LaunchRestirGiTemporalCombine(
                dScene, giTile, plan.width, sampleIdx, plan.activeGbView,
                restirGb_[prevGbIdx].GetView(), curIn->GetView(), restirGiRes_[0].GetView(),
                outBuf->GetView(), dRestirNeighborPix_.Data(), dRestirVisMask_.Data(),
                dRestirOccluded_.Data(), shadowQueue_.count.Data(), shadowCurPtr, stream_);
        },
        [&](uint32_t passIdx, GiReservoirBuffer* curIn) {
            kernels::LaunchRestirGiSpatialPrep(
                dScene, giTile, plan.width, plan.height, sampleIdx, passIdx, plan.spatialK,
                plan.activeGbView, curIn->GetView(), dRestirNeighborPix_.Data(),
                dRestirVisMask_.Data(), shadowQueue_.GetView(), stream_);
        },
        [&](uint32_t passIdx, GiReservoirBuffer* curIn, GiReservoirBuffer* outBuf) {
            kernels::LaunchRestirGiSpatialCombine(
                dScene, giTile, plan.width, sampleIdx, passIdx, plan.spatialK, plan.activeGbView,
                curIn->GetView(), outBuf->GetView(), dRestirNeighborPix_.Data(),
                dRestirVisMask_.Data(), dRestirOccluded_.Data(), shadowQueue_.count.Data(),
                shadowCurPtr, stream_);
        });
    if (plan.spatialPasses == 0u) {
        kernels::LaunchCopyGiReservoirTile(giTile, plan.width, spatialInBuf->GetView(),
                                           restirGiRes_[0].GetView(), stream_);
    }

    kernels::LaunchRestirGiApply(dScene, giTile, plan.width, sampleIdx, settings.indirectClamp,
                                 plan.activeGbView, restirGiRes_[0].GetView(), filmView, stream_);

    camHistory_.prevGiCam = gpuCam;
    camHistory_.hasPrevGi = true;
}

void WavefrontIntegrator::EnqueueTileBounceRange(const SceneResource& scene,
                                                 const CameraParams& cam,
                                                 const RenderSettings& settings,
                                                 const RenderTile& tile, uint32_t sampleIdx,
                                                 int startDepth, int endDepth) {
    TileBouncePlan plan{};
    DeviceSceneView sceneView{};
    FilmBuffer::View filmView{};
    if (!PrepareTileBouncePlan(scene, settings, tile, startDepth, endDepth, &plan, &sceneView,
                               &filmView)) {
        return;
    }

    if (plan.clampedStart == 0 && (plan.restirActive || plan.restirGiActive)) {
        const uint32_t prevGbIdx = 1u - curRestirGb_;
        kernels::LaunchPrepareRestirGBuffer(
            tile, plan.width,
            plan.adaptiveActive && (camHistory_.hasPrevRestir || camHistory_.hasPrevGi),
            filmView.pixelConverged, plan.activeGbView, restirGb_[prevGbIdx].GetView(),
            restirRes_[prevRestirRes_].GetView(), restirRes_[0].GetView(), giCurCapture_.GetView(),
            plan.restirActive, plan.restirGiActive, stream_);
    }

    const GpuCamera gpuCam = BuildGpuCamera(cam, plan.width, plan.height);
    if (plan.clampedStart == 0) {
        LaunchCameraRaysForTile(cam, gpuCam, tile, sampleIdx, settings, sceneView, filmView,
                                plan.adaptiveActive);
        if (plan.guidingActive) {
            kernels::LaunchInitGuidingPathBuffer(plan.sortGrid, filmView, plan.guidingPathView,
                                                 plan.tilePixels, stream_);
        }
    }

    const bool useOptix = scene.UsingOptix();
    const bool twoLevel = scene.IsTwoLevel();
    const OptixLaunchParams baseOptixParams =
        BuildBaseOptixParams(scene, sceneView, sampleIdx, filmView);

    for (int depth = plan.clampedStart; depth < plan.loopEnd; ++depth) {
        const int cur = depth & 1;
        const int next = 1 - cur;
        if (depth >= plan.clampedEnd) {
            const uint32_t* cntPtr = rayQueues_[cur].count.Data();
            CUDA_CHECK(cudaMemcpyAsync(hPinnedSssCount_.Data(), cntPtr, sizeof(uint32_t),
                                       cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            if (hPinnedSssCount_[0] == 0u) break;
        }
        const bool restirDiThisBounce = plan.restirActive && (depth == 0);
        const bool restirGbThisBounce = (plan.restirActive || plan.restirGiActive) && (depth == 0);
        RestirBounceFlags restirBounceFlags = RestirBounceFlags::kNone;
        if (restirDiThisBounce) restirBounceFlags = restirBounceFlags | RestirBounceFlags::kDi;
        if (plan.restirGiActive && depth == 0)
            restirBounceFlags = restirBounceFlags | RestirBounceFlags::kGi;

        const uint32_t* sortedIdxPtr = nullptr;
        if (depth > 0 && settings.sortRays && plan.tilePixels > 4096u &&
            (!useOptix || (!twoLevel && sceneView.textureCount > 8u))) {
            kernels::LaunchSortRays(plan.sortGrid, rayQueues_[cur].GetView(),
                                    sceneView.worldBoundsMin, sceneView.worldBoundsInvDiag,
                                    dRayBuckets_.Data(), dBucketCounts_.Data(),
                                    dBucketOffsets_.Data(), dSortedRayIdx_.Data(), stream_);
            sortedIdxPtr = dSortedRayIdx_.Data();
        }

        OptixLaunchParams optixParams{};
        LaunchPrimaryTraceAndLights(scene, sceneView, baseOptixParams, static_cast<uint32_t>(depth),
                                    sampleIdx, cur, next, plan.tilePixels, plan.tileGrid,
                                    sortedIdxPtr, plan.hasMedia, plan.hasSss, filmView, settings,
                                    &optixParams);

        if (plan.restirGiActive && depth == 1) {
            const DeviceSceneView* dScene = dSceneView_.Data();
            kernels::LaunchCaptureRestirGiSecondary(plan.tileGrid, dScene, matteQueue_.GetView(),
                                                    giCurCapture_.GetView(), plan.hasMedia, false,
                                                    stream_);
            kernels::LaunchCaptureRestirGiSecondary(plan.tileGrid, dScene, glossyQueue_.GetView(),
                                                    giCurCapture_.GetView(), plan.hasMedia, true,
                                                    stream_);
            kernels::LaunchCaptureRestirGiSecondary(
                plan.tileGrid, dScene, glassMirrorQueue_.GetView(), giCurCapture_.GetView(),
                plan.hasMedia, true, stream_);
            kernels::LaunchCaptureRestirGiSecondary(
                plan.tileGrid, dScene, specialMatQueue_.GetView(), giCurCapture_.GetView(),
                plan.hasMedia, false, stream_);
        }

        const bool hasSurfaceQueues =
            EvaluateSurfaceClosures(scene, sceneView, static_cast<uint32_t>(depth), sampleIdx,
                                    plan.width, filmView, plan.tileGrid);
        if (hasSurfaceQueues) {
            ShadeSurfaceClosuresBounce(scene, sceneView, settings, plan, filmView, &optixParams,
                                       static_cast<uint32_t>(depth), sampleIdx, next,
                                       restirGbThisBounce, restirBounceFlags);
        }

        uint32_t shadowLaunch = plan.tilePixels;
        if (plan.hasSss) shadowLaunch = std::max(shadowLaunch, plan.tilePixels * 2u);
        if (plan.hasMedia) shadowLaunch = std::max(shadowLaunch, plan.tilePixels * 3u);
        TraceShadowRaysAsync(scene, sceneView, baseOptixParams, shadowLaunch, plan.tileGrid,
                             sampleIdx, filmView, nullptr);

        if (plan.smsActive && hasSurfaceQueues) {
            RunSmsCausticsPass(scene, sceneView, baseOptixParams, settings, plan, filmView,
                               static_cast<uint32_t>(depth), sampleIdx);
        }
        if (restirDiThisBounce) {
            RunRestirDiPass(scene, sceneView, baseOptixParams, settings, gpuCam, plan, filmView,
                            sampleIdx);
        }
        if (plan.guidingActive) {
            kernels::LaunchSnapshotGuidingDepthLum(plan.sortGrid, filmView, plan.guidingPathView,
                                                   static_cast<uint32_t>(depth), plan.tilePixels,
                                                   stream_);
        }
        if (plan.restirGiActive && depth == 0) {
            kernels::LaunchSnapshotFilmForGi(filmView, giSnap_.GetView(), tile, plan.width,
                                             stream_);
        }
    }

    if (plan.guidingActive && plan.clampedEnd >= settings.maxDepth) {
        const uint32_t cGrid = std::max(1u, std::min(fixedGrid_, (plan.tilePixels + 127u) / 128u));
        kernels::LaunchCommitGuidingPaths(cGrid, guidingGrid_.Data(), plan.guidingPathView,
                                          plan.tilePixels, stream_);
        kernels::LaunchFinalizeGuidingGrid(guidingGrid_.Data(), kGuidingGridCells, stream_);
    }
    if (plan.restirGiActive && plan.clampedEnd >= settings.maxDepth) {
        RunRestirGiPass(scene, sceneView, baseOptixParams, settings, gpuCam, plan, filmView,
                        sampleIdx);
    }
    if (plan.clampedEnd >= settings.maxDepth) {
        if (restirGbWrittenThisSample_) {
            if (plan.isFullFrame) {
                curRestirGb_ = 1u - curRestirGb_;
            } else {
                const uint32_t prevGbIdx = 1u - curRestirGb_;
                kernels::LaunchCopyGBufferTile(tile, plan.width, plan.activeGbView,
                                               restirGb_[prevGbIdx].GetView(), stream_);
            }
            restirGbWrittenThisSample_ = false;
        }
        restirGiSampleActive_ = false;
    }
    if (plan.adaptiveActive && plan.clampedEnd >= settings.maxDepth) {
        kernels::LaunchUpdateAdaptiveVariance(filmView, tile, settings.adaptiveMinSpp,
                                              settings.adaptiveThreshold, stream_);
    }
}

void WavefrontIntegrator::EnqueueSppmIteration(const SceneResource& scene, const CameraParams& cam,
                                               const RenderSettings& settings,
                                               const RenderTile& tile, uint32_t iterIdx) {
    const uint32_t width = film_.activeWidth;
    const uint32_t height = film_.activeHeight;
    if (width == 0u || height == 0u || tile.w == 0u || tile.h == 0u) return;

    const uint32_t framePixels = width * height;
    const uint32_t tilePixels = tile.w * tile.h;
    const uint32_t photonsPerIter = (settings.sppmPhotonsPerIter > 0u)
                                        ? settings.sppmPhotonsPerIter
                                        : std::max(262144u, tilePixels);

    const Bounds3f worldBounds = scene.WorldBounds();
    const float sceneDiag = std::max(1e-3f, Length(worldBounds.Diagonal()));
    const float autoRadius = std::clamp(0.015f * sceneDiag, 1e-4f, 1.0f);
    const float initRadius =
        (settings.sppmInitialRadius > 0.0f) ? settings.sppmInitialRadius : autoRadius;
    const float minCellSize = std::max(1e-5f, sceneDiag * 1e-4f);

    if (scene.HasHoldoutMaterials() || settings.aovMode == AOVViewMode::kAlpha) {
        film_.EnsureAlphaAllocated(stream_);
    }
    const uint32_t filmPixels = film_.width * film_.height;
    film_.passBuffers.DisableLightGroups(stream_);
    film_.passBuffers.DisableLpe(stream_);
    film_.passBuffers.DisableShadowCatcher(stream_);

    EnsureSppmAllocated(framePixels, photonsPerIter, settings.enableSpectral);
    DeviceSceneView sceneView{};
    SetupCommonSidecars(scene, settings, filmPixels, &sceneView);
    if (scene.HasSpecial()) {
        closureQueues_.EnsureSpecialAllocated(closureQueues_.standard.capacity);
        closureQueues_.EnsureLayeredBottomAllocated(closureQueues_.standard.capacity);
    }
    if (shadowQueue_.shadowPassTag.IsAllocated()) {
        shadowQueue_.shadowPassTag.Free();
    }

    if (!sppmStateInitialized_) {
        sppmState_.ResetAsync(stream_);
        kernels::LaunchInitSppmPixelState(sppmState_.GetView(), framePixels, initRadius, stream_);
        sppmStateInitialized_ = true;
    }

    FilmBuffer::View filmView = film_.GetView();
    FilmBuffer::View eyeFilmView = filmView;
    eyeFilmView.accumR = sppmState_.directR.Data();
    eyeFilmView.accumG = sppmState_.directG.Data();
    eyeFilmView.accumB = sppmState_.directB.Data();
    eyeFilmView.directR = nullptr;
    eyeFilmView.directG = nullptr;
    eyeFilmView.directB = nullptr;

    kernels::LaunchPrepareSppmIteration(sppmVp_.GetView(), sppmState_.GetView(), tile, width,
                                        stream_);

    GpuCamera gpuCam = BuildGpuCamera(cam, width, height);
    LaunchCameraRaysForTile(cam, gpuCam, tile, iterIdx, settings, sceneView, eyeFilmView, false);

    const uint32_t tileGrid = std::max(
        1u, std::min(fixedGrid_, (tilePixels + kernels::kBlockSize - 1u) / kernels::kBlockSize));
    const bool useOptix = scene.UsingOptix();
    const bool twoLevel = scene.IsTwoLevel();
    OptixLaunchParams baseOptixParams =
        BuildBaseOptixParams(scene, sceneView, iterIdx, eyeFilmView);

    const int extraBounces =
        scene.HasPassThroughPotential() ? static_cast<int>(kMaxInterfacePassThrough) : 0;
    const int eyeLoopEnd = std::max(1, settings.maxDepth) + extraBounces;

    for (int depth = 0; depth < eyeLoopEnd; ++depth) {
        int cur = depth & 1;
        int next = 1 - cur;
        if (depth >= settings.maxDepth) {
            const uint32_t* cntPtr = rayQueues_[cur].count.Data();
            CUDA_CHECK(cudaMemcpyAsync(hPinnedSssCount_.Data(), cntPtr, sizeof(uint32_t),
                                       cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            if (hPinnedSssCount_[0] == 0u) break;
        }

        LaunchPrimaryTraceAndLights(scene, sceneView, baseOptixParams, static_cast<uint32_t>(depth),
                                    iterIdx, cur, next, tilePixels, tileGrid, nullptr, false, false,
                                    eyeFilmView, settings);

        if (EvaluateSurfaceClosures(scene, sceneView, static_cast<uint32_t>(depth), iterIdx, width,
                                    eyeFilmView, tileGrid)) {
            const kernels::SppmEyePassViews* dSppmViews =
                EnsureSppmEyePassViews(sceneView, eyeFilmView);
            kernels::LaunchEvalSppmStandardEyePass(
                settings.enableSpectral, tileGrid, dSppmViews + next, static_cast<uint32_t>(depth),
                iterIdx, settings.maxDepth, settings.sppmGlossyThreshold, stream_);
            if (scene.HasSpecial()) {
                kernels::LaunchEvalSppmSpecialEyePass(
                    settings.enableSpectral, tileGrid, dSppmViews + next,
                    static_cast<uint32_t>(depth), iterIdx, settings.maxDepth, stream_);
            }
        }

        TraceShadowRaysAsync(scene, sceneView, baseOptixParams, tilePixels, tileGrid, iterIdx,
                             eyeFilmView, nullptr);
    }

    kernels::LaunchBuildSppmHashGrid(sppmVp_.GetView(), sppmState_.GetView(), sppmGrid_.GetView(),
                                     tile, width, minCellSize, stream_);

    const uint32_t photonGrid =
        std::max(1u, std::min(fixedGrid_,
                              (photonsPerIter + kernels::kBlockSize - 1u) / kernels::kBlockSize));
    const Point3f worldCenter = worldBounds.Centroid();
    const float worldRadius = std::max(1e-3f, 0.5f * sceneDiag);

    sppmPhotons_[0].count.ZeroAsync(stream_);
    kernels::LaunchEmitSppmPhotons(photonGrid, sceneView, photonsPerIter, iterIdx, worldCenter,
                                   worldRadius, cam.shutterOpen, cam.shutterClose,
                                   settings.enableSpectral, sppmPhotons_[0].GetView(), stream_);

    const int photonBounces = std::max(1, settings.maxDepth);
    for (int bounce = 0; bounce < photonBounces; ++bounce) {
        int curP = bounce & 1;
        int nextP = 1 - curP;
        sppmPhotons_[nextP].count.ZeroAsync(stream_);
        CUDA_CHECK(cudaMemsetAsync(dRayCursor_.Data(), 0, sizeof(uint32_t), stream_));

        if (useOptix) {
#if defined(PBRT_HAS_OPTIX)
            OptixLaunchParams photonParams = baseOptixParams;
            photonParams.depth = static_cast<uint32_t>(bounce);
            photonParams.sppmPhotons = sppmPhotons_[curP].GetView();
            photonParams.sppmPhotonHits = sppmPhotonHits_.Data();
            scene.Optix().LaunchPhotonRays(photonParams, photonsPerIter, stream_);
#endif
        } else {
            kernels::LaunchTraceSppmPhotonsCWBVH(
                twoLevel, photonGrid, sceneView, sppmPhotons_[curP].GetView(),
                static_cast<uint32_t>(bounce), iterIdx, sppmPhotonHits_.Data(),
                dTotalRaysTraced_.Data(), dRayCursor_.Data(), dBvhOverflowBase_.Data(),
                dBvhOverflowMask_.Data(), dBvhOverflowCount_.Data(), stream_);
        }

        kernels::LaunchShadeSppmPhotonsAndSplat(
            twoLevel, photonGrid, EnsureDeviceSceneView(sceneView), sppmPhotons_[curP].GetView(),
            sppmPhotonHits_.Data(), sppmVp_.GetView(), sppmState_.GetView(), sppmGrid_.GetView(),
            static_cast<uint32_t>(bounce), iterIdx, settings.maxDepth, settings.rrStartDepth,
            settings.sppmGlossyThreshold, settings.indirectClamp, settings.enableSpectral,
            sppmPhotons_[nextP].GetView(), stream_);
    }

    sppmState_.totalPhotonsEmitted += static_cast<uint64_t>(photonsPerIter);
    sppmState_.iterationCount += 1u;
    kernels::LaunchUpdateSppmPixels(sppmVp_.GetView(), sppmState_.GetView(), filmView, tile, width,
                                    settings.sppmAlpha, sppmState_.totalPhotonsEmitted, stream_);
}

SampleStats WavefrontIntegrator::RenderSample(const SceneResource& scene, const CameraParams& cam,
                                              const RenderSettings& settings) {
    return RenderSamples(scene, cam, settings, 1u);
}

SampleStats WavefrontIntegrator::RenderSamples(const SceneResource& scene, const CameraParams& cam,
                                               const RenderSettings& settings,
                                               uint32_t numSamples) {
    if (film_.sampleCount == 0u) {
        film_.zSobolLog2Spp = (settings.targetSpp > 0u) ? CeilLog2U32(settings.targetSpp) : 8u;
    }
    RenderTile renderTile =
        settings.cropWindow.IsFullFrame()
            ? RenderTile{0u, 0u, film_.activeWidth, film_.activeHeight}
            : settings.cropWindow.ToPixelTile(film_.activeWidth, film_.activeHeight);
    SampleStats stats =
        RenderTileSamples(scene, cam, settings, renderTile, film_.sampleCount, numSamples);
    film_.sampleCount += stats.completedSamples;
    return stats;
}

SampleStats WavefrontIntegrator::RenderTileWork(const SceneResource& scene, const CameraParams& cam,
                                                const RenderSettings& settings,
                                                const RenderTile& tile, uint32_t startSampleIdx,
                                                uint32_t numSamples, int startDepth, int endDepth,
                                                bool allowAdaptiveEarlyOut) {
    SampleStats stats{};
    RenderTile clamped = ClampTile(tile, film_.activeWidth, film_.activeHeight);
    int clampedStart = std::max(0, startDepth);
    int clampedEnd = std::min(endDepth, settings.maxDepth);
    if (clamped.w == 0u || clamped.h == 0u || numSamples == 0u || clampedStart >= clampedEnd) {
        return stats;
    }

    if (scene.MaxTraversalDepth() > kernels::CWBVHSharedStackDepth()) {
        size_t overflowCount =
            static_cast<size_t>(fixedGrid_) * kernels::kBlockSize * kernels::CWBVHOverflowDepth();
        if (dBvhOverflowBase_.Size() < overflowCount) {
            dBvhOverflowBase_.Resize(overflowCount);
            dBvhOverflowMask_.Resize(overflowCount);
        }
    }

    const uint32_t framePixels = film_.activeWidth * film_.activeHeight;
    const uint32_t tilePixels = clamped.w * clamped.h;
    const bool isFullFrame = (clamped.x == 0u && clamped.y == 0u &&
                              clamped.w == film_.activeWidth && clamped.h == film_.activeHeight);
    const bool adaptiveActive = (settings.adaptiveThreshold > 0.0f);
    const bool completesSample = (clampedEnd >= settings.maxDepth);
    const uint32_t targetPixels = isFullFrame ? framePixels : tilePixels;

    dTotalRaysTraced_.ZeroAsync(stream_);

    uint32_t completedSpp = 0u;
    CUDA_CHECK(cudaEventRecord(evStart_, stream_));
    for (uint32_t s = 0; s < numSamples; ++s) {
        uint32_t curSampleIdx = startSampleIdx + s;
        if (allowAdaptiveEarlyOut && adaptiveActive && curSampleIdx >= settings.adaptiveMinSpp &&
            (s == 0u || (s % 4u) == 0u)) {
            film_.dConvergedCount.DownloadAsync(hPinnedConverged_.Data(), 1, stream_);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            if (hPinnedConverged_[0] >= targetPixels) {
                break;
            }
        }
        if (settings.integrator == IntegratorType::kSppm) {
            if (clampedStart == 0) {
                EnqueueSppmIteration(scene, cam, settings, clamped, curSampleIdx);
            }
        } else {
            EnqueueTileBounceRange(scene, cam, settings, clamped, curSampleIdx, clampedStart,
                                   clampedEnd);
        }
        if (completesSample) {
            ++completedSpp;
        }
    }
    if (adaptiveActive && completesSample) {
        film_.dConvergedCount.DownloadAsync(hPinnedConverged_.Data(), 1, stream_);
    } else if (!adaptiveActive) {
        hPinnedConverged_[0] = 0u;
    }
    dTotalRaysTraced_.DownloadAsync(hPinnedRays_.Data(), 1, stream_);
    CUDA_CHECK(cudaEventRecord(evStop_, stream_));
    CUDA_CHECK(cudaEventSynchronize(evStop_));
    CUDA_CHECK(cudaEventElapsedTime(&stats.gpuTimeMs, evStart_, evStop_));

    stats.raysTraced = static_cast<uint64_t>(hPinnedRays_[0]);
    if (stats.gpuTimeMs > 0.0f) {
        stats.mraysPerSec = static_cast<float>(stats.raysTraced) / (stats.gpuTimeMs * 1000.0f);
    }
    stats.completedSamples = completedSpp;
    const uint32_t reportPixels = allowAdaptiveEarlyOut ? targetPixels : framePixels;
    stats.totalPixels = reportPixels;
    stats.convergedPixels = adaptiveActive ? std::min(hPinnedConverged_[0], reportPixels) : 0u;
    stats.allConverged =
        (adaptiveActive && reportPixels > 0u && stats.convergedPixels >= reportPixels);
    return stats;
}

SampleStats WavefrontIntegrator::RenderTileSamples(const SceneResource& scene,
                                                   const CameraParams& cam,
                                                   const RenderSettings& settings,
                                                   const RenderTile& tile, uint32_t startSampleIdx,
                                                   uint32_t numSamples) {
    return RenderTileWork(scene, cam, settings, tile, startSampleIdx, numSamples, 0,
                          settings.maxDepth, true);
}

SampleStats WavefrontIntegrator::RenderTileBounceRange(const SceneResource& scene,
                                                       const CameraParams& cam,
                                                       const RenderSettings& settings,
                                                       const RenderTile& tile, uint32_t sampleIdx,
                                                       int startDepth, int endDepth) {
    return RenderTileWork(scene, cam, settings, tile, sampleIdx, 1u, startDepth, endDepth, false);
}

void WavefrontIntegrator::ResolvePassAovsTileAsync(const FilmBuffer::View& fv,
                                                   const RenderTile& tile) {
    if (film_.passBuffers.HasLightGroups() || film_.passBuffers.HasLpe()) {
        kernels::LaunchResolveLightGroupsAndLpe(fv, tile, stream_);
    }
    if (film_.passBuffers.HasCryptomatte()) {
        kernels::LaunchResolveCryptomatte(fv, tile, stream_);
    }
}

void WavefrontIntegrator::ResolveAOVsAsync() {
    uint32_t total = film_.activeWidth * film_.activeHeight;
    if (total == 0u) return;
    FilmBuffer::View fv = film_.GetView();
    kernels::LaunchResolveAOVs(fv, camHistory_.lastFrameCam, camHistory_.prevFrameCam,
                               camHistory_.HasMotionPair(), stream_);
    ResolvePassAovsTileAsync(fv, RenderTile{0u, 0u, film_.activeWidth, film_.activeHeight});
}

void WavefrontIntegrator::ResolveAOVs() {
    ResolveAOVsAsync();
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void WavefrontIntegrator::ResolveAOVsTileAsync(const RenderTile& tile) {
    RenderTile clamped = ClampTile(tile, film_.activeWidth, film_.activeHeight);
    if (clamped.w == 0u || clamped.h == 0u) return;
    FilmBuffer::View fv = film_.GetView();
    kernels::LaunchResolveAOVsTile(fv, clamped, camHistory_.lastFrameCam, camHistory_.prevFrameCam,
                                   camHistory_.HasMotionPair(), stream_);
    ResolvePassAovsTileAsync(fv, clamped);
}

const float* WavefrontIntegrator::RunBloomPyramidAsync(const float* srcCol,
                                                       const RenderSettings& settings) {
    if (settings.bloomStrength <= 0.0f || film_.activeWidth == 0u || film_.activeHeight == 0u) {
        return nullptr;
    }
    EnsureBloomAllocated(film_.activeWidth, film_.activeHeight);
    if (bloomMipCount_ == 0u || bloomMips_[0].data == nullptr) {
        return nullptr;
    }
    const float exposureScale = exp2f(settings.exposure);
    kernels::LaunchBloomPyramid(srcCol, bloomMips_.data(), bloomMipCount_, exposureScale,
                                settings.bloomThreshold, settings.bloomKnee, settings.bloomRadius,
                                settings.bloomScatter, stream_);
    return bloomMips_[0].data;
}

const float* WavefrontIntegrator::ComputeBloomAsync(const RenderSettings& settings,
                                                    bool hasDenoised) {
    if (settings.aovMode != AOVViewMode::kBeauty && settings.aovMode != AOVViewMode::kDenoised) {
        return nullptr;
    }
    const float* srcCol = (settings.aovMode == AOVViewMode::kDenoised && hasDenoised)
                              ? film_.denoisedColor.Data()
                              : film_.linearColor.Data();
    return RunBloomPyramidAsync(srcCol, settings);
}

void WavefrontIntegrator::BakeBloomToLinearAsync(DeviceBuffer<float>& outLinearRgb,
                                                 const RenderSettings& settings, bool hasDenoised) {
    const uint32_t activePix = film_.activeWidth * film_.activeHeight;
    if (activePix == 0u) return;
    if (outLinearRgb.Size() < static_cast<size_t>(activePix) * 3u) {
        outLinearRgb.Resize(static_cast<size_t>(activePix) * 3u);
    }
    const float* srcCol = (settings.aovMode == AOVViewMode::kDenoised && hasDenoised)
                              ? film_.denoisedColor.Data()
                              : film_.linearColor.Data();
    const float* bloomPtr = RunBloomPyramidAsync(srcCol, settings);
    const float invExposureScale = exp2f(-settings.exposure);
    kernels::LaunchBakeBloomToLinear(srcCol, bloomPtr, outLinearRgb.Data(), activePix,
                                     fmaxf(0.0f, settings.bloomStrength), invExposureScale,
                                     stream_);
}

void WavefrontIntegrator::TonemapToRGBA8Async(uchar4* deviceOutRgba8, uint32_t outWidth,
                                              uint32_t outHeight, const RenderSettings& settings,
                                              bool hasDenoised, bool preserveEmptyPixels) {
    uint32_t total = outWidth * outHeight;
    if (total == 0u || deviceOutRgba8 == nullptr || film_.activeWidth == 0u ||
        film_.activeHeight == 0u) {
        return;
    }
    const float* bloomPtr = ComputeBloomAsync(settings, hasDenoised);
    const GpuPostProcessParams pp =
        BuildPostProcessParams(settings, hasDenoised, preserveEmptyPixels);
    kernels::LaunchTonemap(film_.GetView(), deviceOutRgba8, outWidth, outHeight, pp, bloomPtr,
                           stream_);
}

void WavefrontIntegrator::TonemapToRGBA8(uchar4* deviceOutRgba8, const RenderSettings& settings,
                                         bool hasDenoised) {
    TonemapToRGBA8Async(deviceOutRgba8, film_.width, film_.height, settings, hasDenoised, false);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void WavefrontIntegrator::TonemapToRGBA16Async(ushort4* deviceOutRgba16, uint32_t outWidth,
                                               uint32_t outHeight, const RenderSettings& settings,
                                               bool hasDenoised) {
    uint32_t total = outWidth * outHeight;
    if (total == 0u || deviceOutRgba16 == nullptr || film_.activeWidth == 0u ||
        film_.activeHeight == 0u) {
        return;
    }
    const float* bloomPtr = ComputeBloomAsync(settings, hasDenoised);
    const GpuPostProcessParams pp = BuildPostProcessParams(settings, hasDenoised, false);
    kernels::LaunchTonemapRGBA16(film_.GetView(), deviceOutRgba16, outWidth, outHeight, pp,
                                 bloomPtr, stream_);
}

void WavefrontIntegrator::TonemapTileToRGBA8Async(uchar4* deviceOutRgba8, const RenderTile& tile,
                                                  const RenderSettings& settings,
                                                  bool hasDenoised) {
    if (deviceOutRgba8 == nullptr) return;
    RenderTile clamped = ClampTile(tile, film_.activeWidth, film_.activeHeight);
    if (clamped.w == 0u || clamped.h == 0u) return;
    const float* bloomPtr = ComputeBloomAsync(settings, hasDenoised);
    const GpuPostProcessParams pp = BuildPostProcessParams(settings, hasDenoised, false);
    kernels::LaunchTonemapTile(film_.GetView(), deviceOutRgba8, clamped, pp, bloomPtr, stream_);
}

bool WavefrontIntegrator::ProbeFilmPixel(uint32_t px, uint32_t py, bool hasDenoised,
                                         PixelProbeResult* out) const {
    if (out == nullptr) return false;
    *out = PixelProbeResult{};
    if (film_.activeWidth == 0u || film_.activeHeight == 0u || px >= film_.activeWidth ||
        py >= film_.activeHeight) {
        return false;
    }
    const size_t pix = static_cast<size_t>(py) * film_.activeWidth + px;
    const size_t vec3Off = pix * 3u;
    if (film_.linearColor.Size() < vec3Off + 3u || film_.linearDepth.Size() <= pix ||
        film_.linearPos.Size() < vec3Off + 3u || film_.linearAlbedo.Size() < vec3Off + 3u ||
        film_.linearNormal.Size() < vec3Off + 3u || film_.linearRoughness.Size() <= pix ||
        film_.linearMetallic.Size() <= pix || film_.linearObjectId.Size() <= pix ||
        film_.pixelSamples.Size() <= pix || film_.hitSamples.Size() <= pix ||
        film_.accumR.Size() <= pix || film_.accumG.Size() <= pix || film_.accumB.Size() <= pix) {
        return false;
    }

    float rgb[3] = {0.0f, 0.0f, 0.0f};
    float denRgb[3] = {0.0f, 0.0f, 0.0f};
    float depth = 0.0f;
    float pos[3] = {0.0f, 0.0f, 0.0f};
    float alb[3] = {0.0f, 0.0f, 0.0f};
    float nrm[3] = {0.0f, 0.0f, 0.0f};
    float roughness = 0.0f;
    float metallic = 0.0f;
    float objIdF = 0.0f;
    float rawAccumR = 0.0f;
    float rawAccumG = 0.0f;
    float rawAccumB = 0.0f;
    uint32_t sampleCount = 0u;
    uint32_t hitCount = 0u;

    const bool readDenoised = hasDenoised && film_.denoisedColor.Size() >= vec3Off + 3u &&
                              film_.denoisedColor.Data() != nullptr;

    CUDA_CHECK(cudaMemcpyAsync(rgb, film_.linearColor.Data() + vec3Off, sizeof(rgb),
                               cudaMemcpyDeviceToHost, stream_));
    if (readDenoised) {
        CUDA_CHECK(cudaMemcpyAsync(denRgb, film_.denoisedColor.Data() + vec3Off, sizeof(denRgb),
                                   cudaMemcpyDeviceToHost, stream_));
    }
    CUDA_CHECK(cudaMemcpyAsync(&depth, film_.linearDepth.Data() + pix, sizeof(depth),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(pos, film_.linearPos.Data() + vec3Off, sizeof(pos),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(alb, film_.linearAlbedo.Data() + vec3Off, sizeof(alb),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(nrm, film_.linearNormal.Data() + vec3Off, sizeof(nrm),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(&roughness, film_.linearRoughness.Data() + pix, sizeof(roughness),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(&metallic, film_.linearMetallic.Data() + pix, sizeof(metallic),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(&objIdF, film_.linearObjectId.Data() + pix, sizeof(objIdF),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(&rawAccumR, film_.accumR.Data() + pix, sizeof(rawAccumR),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(&rawAccumG, film_.accumG.Data() + pix, sizeof(rawAccumG),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(&rawAccumB, film_.accumB.Data() + pix, sizeof(rawAccumB),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(&sampleCount, film_.pixelSamples.Data() + pix, sizeof(sampleCount),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(&hitCount, film_.hitSamples.Data() + pix, sizeof(hitCount),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    const bool allFinite =
        std::isfinite(rgb[0]) && std::isfinite(rgb[1]) && std::isfinite(rgb[2]) &&
        (!readDenoised ||
         (std::isfinite(denRgb[0]) && std::isfinite(denRgb[1]) && std::isfinite(denRgb[2]))) &&
        std::isfinite(depth) && std::isfinite(pos[0]) && std::isfinite(pos[1]) &&
        std::isfinite(pos[2]) && std::isfinite(alb[0]) && std::isfinite(alb[1]) &&
        std::isfinite(alb[2]) && std::isfinite(nrm[0]) && std::isfinite(nrm[1]) &&
        std::isfinite(nrm[2]) && std::isfinite(roughness) && std::isfinite(metallic) &&
        std::isfinite(objIdF) && std::isfinite(rawAccumR) && std::isfinite(rawAccumG) &&
        std::isfinite(rawAccumB);

    out->valid = true;
    out->hasHit = (hitCount > 0u && depth > 0.0f && std::isfinite(depth));
    out->x = px;
    out->y = py;
    out->linearRgb = Vec3f(rgb[0], rgb[1], rgb[2]);
    out->hasDenoised = readDenoised;
    out->denoisedRgb = readDenoised ? Vec3f(denRgb[0], denRgb[1], denRgb[2]) : Vec3f(0.0f);
    out->luminance = Luminance(out->linearRgb);
    out->depth = depth;
    out->worldPos = Point3f(pos[0], pos[1], pos[2]);
    out->albedo = Vec3f(alb[0], alb[1], alb[2]);
    out->normal = Vec3f(nrm[0], nrm[1], nrm[2]);
    out->roughness = roughness;
    out->metallic = metallic;
    out->objectId = (hitCount > 0u && std::isfinite(objIdF))
                        ? static_cast<uint32_t>(std::lround(std::max(0.0f, objIdF)))
                        : 0u;
    out->sampleCount = sampleCount;
    out->hitCount = hitCount;
    out->hasNonFinite = !allFinite;
    return true;
}

bool WavefrontIntegrator::ProbePixelPath(const SceneResource& scene, const CameraParams& cam,
                                         const RenderSettings& settings, uint32_t px, uint32_t py,
                                         PixelPathTraceResult* out) {
    if (out == nullptr) return false;
    *out = PixelPathTraceResult{};
    const uint32_t width = film_.activeWidth;
    const uint32_t height = film_.activeHeight;
    if (width == 0u || height == 0u || px >= width || py >= height) {
        return false;
    }

    const int effMaxDepth = std::max(1, settings.maxDepth);
    out->x = px;
    out->y = py;
    out->sampleIndex = 0u;
    out->maxDepth = static_cast<uint32_t>(effMaxDepth);
    out->maxRecordedBounces = kMaxProbeBounces;

    if (dProbeBounces_.Size() < kMaxProbeBounces) {
        dProbeBounces_.Resize(kMaxProbeBounces);
    }
    if (dProbeRawHit_.Size() < 1u) dProbeRawHit_.Resize(1u);
    if (dProbeScratch_.Size() < 1u) dProbeScratch_.Resize(1u);
    if (dProbeSavedFilm_.Size() < 1u) dProbeSavedFilm_.Resize(1u);
    if (dProbeContinue_.Size() < 1u) dProbeContinue_.Resize(1u);
    if (dProbeRaysTraced_.Size() < 1u) dProbeRaysTraced_.Resize(1u);
    if (dProbeStdShadeViews_.Size() < 2u) dProbeStdShadeViews_.Resize(2u);
    ZeroBuffersAsync(stream_, dProbeBounces_, dProbeRawHit_, dProbeScratch_, dProbeSavedFilm_,
                     dProbeContinue_, dProbeRaysTraced_);

    const uint32_t filmPixels = film_.width * film_.height;
    const bool hasMedia = scene.HasMedia();
    const bool hasSss = scene.HasSubsurface();
    if (hasMedia) {
        mediumRayQueue_.Resize(1u);
        volumeScatterQueue_.Resize(1u);
        if (shadowQueue_.capacity < 3u) {
            shadowQueue_.Resize(3u);
        }
    }
    if (hasSss) {
        EnsureSssAllocated(1u, settings.enableSpectral);
    }
    DeviceSceneView sceneView = scene.View();
    SetupCommonSidecars(scene, settings, filmPixels, &sceneView);
    if (NeedsPathStateTracking(film_.bounceCtrl) || !settings.lpeExpressions.empty()) {
        EnsurePathStateAllocated();
    }
    if (scene.HasSpecial()) {
        closureQueues_.EnsureSpecialAllocated(closureQueues_.standard.capacity);
        closureQueues_.EnsureLayeredBottomAllocated(closureQueues_.standard.capacity);
    }
    if (hasSss || scene.HasLightLinks()) {
        closureQueues_.EnsureObjectIdAllocated();
    }

    FilmBuffer::View probeFilmView = film_.GetView();
    probeFilmView.passFilm = nullptr;
    probeFilmView.pixelConverged = nullptr;

    {
        kernels::StandardShadeViews hostProbeViews[2]{};
        ClosureQueue::View stdClosureV = closureQueues_.standard.GetView();
        ShadowRayQueue::View shadowV = shadowQueue_.GetView();
        for (int b = 0; b < 2; ++b) {
            hostProbeViews[b].scene = sceneView;
            hostProbeViews[b].closures = stdClosureV;
            hostProbeViews[b].nextRays = rayQueues_[b].GetView();
            hostProbeViews[b].shadowQ = shadowV;
            hostProbeViews[b].film = probeFilmView;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        dProbeStdShadeViews_.Upload(hostProbeViews, 2u);
    }

    const uint32_t pix = py * width + px;
    const RenderTile tile{px, py, 1u, 1u};
    const GpuCamera gpuCam = BuildGpuCamera(cam, width, height);
    const GpuCameraResources* camResPtr = EnsureCameraResources(cam, gpuCam);

    kernels::LaunchSaveRestoreProbeFilmPixel(probeFilmView, pix, dProbeSavedFilm_.Data(), true,
                                             stream_);

    rayQueues_[0].count.ZeroAsync(stream_);
    kernels::LaunchGenerateCameraRays(gpuCam, tile, 0u, settings.pixelFilter, settings.filterRadius,
                                      settings.filterSigma, settings.filterB, settings.filterC,
                                      sceneView.volumeRes, camResPtr, rayQueues_[0].GetView(),
                                      probeFilmView, false, true, settings.enableSpectral, stream_);

    OptixLaunchParams probeBaseOptix = BuildBaseOptixParams(scene, sceneView, 0u, probeFilmView);
    probeBaseOptix.totalRays = dProbeRaysTraced_.Data();
    probeBaseOptix.sppmPhotonHits = dProbeRawHit_.Data();

    const bool useOptix = scene.UsingOptix();
    const bool twoLevel = scene.IsTwoLevel();
    const bool hasPassThrough = scene.HasPassThroughPotential();
    int extraBounces = hasPassThrough ? static_cast<int>(kMaxInterfacePassThrough) : 0;
    if (hasMedia && settings.volumeMaxDepth > 0) {
        extraBounces += settings.volumeMaxDepth;
    }
    const uint32_t maxTraceSteps =
        std::min(kMaxProbeBounces, static_cast<uint32_t>(effMaxDepth + extraBounces));

    uint32_t recordedCount = 0u;
    for (uint32_t bounce = 0u; bounce < maxTraceSteps; ++bounce) {
        const int cur = static_cast<int>(bounce & 1u);
        const int next = 1 - cur;
        GpuPixelProbeBounce* curRec = dProbeBounces_.Data() + bounce;

        kernels::LaunchCaptureProbePreTrace(rayQueues_[cur].GetView(), probeFilmView, pix, bounce,
                                            curRec, dProbeScratch_.Data(), stream_);

        if (!useOptix) {
            kernels::LaunchProbeSingleRayHitCWBVH(
                twoLevel, scene.HasProceduralOpacity(), sceneView, rayQueues_[cur].GetView(),
                bounce, 0u, dBvhOverflowBase_.Data(), dBvhOverflowMask_.Data(),
                dBvhOverflowCount_.Data(), dProbeRawHit_.Data(), stream_);
        }

        OptixLaunchParams optixParams{};
        LaunchPrimaryTraceAndLights(scene, sceneView, probeBaseOptix, bounce, 0u, cur, next, 1u, 1u,
                                    nullptr, hasMedia, hasSss, probeFilmView, settings,
                                    &optixParams, dProbeRaysTraced_.Data());

        kernels::LaunchCaptureProbePostHit(
            twoLevel, sceneView, dProbeRawHit_.Data(), missQueue_.GetView(),
            hitLightQueue_.GetView(), matteQueue_.GetView(), glossyQueue_.GetView(),
            glassMirrorQueue_.GetView(), specialMatQueue_.GetView(), volumeScatterQueue_.GetView(),
            curRec, dProbeScratch_.Data(), stream_);

        const bool hasSurfaceQueues =
            EvaluateSurfaceClosures(scene, sceneView, bounce, 0u, width, probeFilmView, 1u);
        if (hasSurfaceQueues) {
            ClosureQueues::View closureView = closureQueues_.GetView();
            kernels::LaunchCaptureProbePostClosure(sceneView, closureView, curRec,
                                                   dProbeScratch_.Data(), stream_);
            kernels::LaunchShadeStandardClosures(
                settings.enableSpectral, false, 1u, dProbeStdShadeViews_.Data() + next, bounce, 0u,
                effMaxDepth, settings.rrStartDepth, settings.indirectClamp,
                probeFilmView.activeWidth, probeFilmView.samplerCfg, probeFilmView.bounceCtrl,
                nullptr, PrimaryGBuffer::View{}, RestirBounceFlags::kNone,
                GiSnapshotBuffer::CaptureView{}, nullptr, GuidingPathBuffer::View{}, false,
                stream_);
            if (scene.HasSpecial()) {
                const kernels::SpecialClosureViews* dSpecViews =
                    EnsureSpecialClosureViews(sceneView, probeFilmView);
                SssRayQueue::View sssRay0View =
                    hasSss ? sssRayQueues_[0].GetView() : SssRayQueue::View{};
                kernels::LaunchEvalSpecialClosuresNee(settings.enableSpectral, 1u, sceneView,
                                                      closureView.special, dSpecViews + next,
                                                      bounce, 0u, settings.indirectClamp, stream_);
                if (hasPassThrough || static_cast<int>(bounce) + 1 < effMaxDepth) {
                    kernels::LaunchSampleSpecialClosuresBounce(
                        settings.enableSpectral, 1u, sceneView, closureView.special,
                        dSpecViews + next, bounce, 0u, effMaxDepth, settings.rrStartDepth,
                        sssRay0View, stream_);
                }
                if (hasSss && (hasPassThrough || static_cast<int>(bounce) + 1 < effMaxDepth) &&
                    settings.sssMaxSteps > 0) {
                    RunSssWalkLoop(scene, sceneView, &optixParams, bounce, 0u, next, 1u, 1u,
                                   probeFilmView, settings, dProbeRaysTraced_.Data());
                }
            }
        }

        kernels::LaunchCaptureProbePostShade(
            rayQueues_[next].GetView(), probeFilmView, pix, effMaxDepth, settings.volumeMaxDepth,
            bounce, maxTraceSteps, curRec, dProbeScratch_.Data(), dProbeContinue_.Data(), stream_);

        CUDA_CHECK(cudaMemcpyAsync(hPinnedSssCount_.Data(), dProbeContinue_.Data(),
                                   sizeof(uint32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        recordedCount = bounce + 1u;
        if (hPinnedSssCount_[0] == 0u) {
            break;
        }
    }

    kernels::LaunchSaveRestoreProbeFilmPixel(probeFilmView, pix, dProbeSavedFilm_.Data(), false,
                                             stream_);

    std::vector<GpuPixelProbeBounce> hostBounces(recordedCount);
    if (recordedCount > 0u) {
        CUDA_CHECK(cudaMemcpyAsync(hostBounces.data(), dProbeBounces_.Data(),
                                   static_cast<size_t>(recordedCount) * sizeof(GpuPixelProbeBounce),
                                   cudaMemcpyDeviceToHost, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    out->bounces.reserve(recordedCount);
    for (uint32_t i = 0u; i < recordedCount; ++i) {
        const GpuPixelProbeBounce& g = hostBounces[i];
        PixelBounceTrace b{};
        b.bounce = g.recBounce;
        b.rayOrigin = Point3f(g.rayOriginX, g.rayOriginY, g.rayOriginZ);
        b.rayDir = Vec3f(g.rayDirX, g.rayDirY, g.rayDirZ);
        b.hit = (g.recHit != 0u);
        b.tHit = g.tHit;
        b.primId = g.recPrimId;
        b.instanceId = g.recInstanceId;
        b.materialId = g.recMaterialId;
        b.materialCategory = static_cast<ProbeMaterialCategory>(g.recMaterialCategory);
        b.shadingNormal = Vec3f(g.shadingNormalX, g.shadingNormalY, g.shadingNormalZ);
        b.geoNormal = Vec3f(g.geoNormalX, g.geoNormalY, g.geoNormalZ);
        b.throughputRGB = Vec3f(g.throughputR, g.throughputG, g.throughputB);
        b.emissionRGB = Vec3f(g.emissionR, g.emissionG, g.emissionB);
        b.bsdfPdf = g.bsdfPdf;
        b.nextDir = Vec3f(g.nextDirX, g.nextDirY, g.nextDirZ);
        b.terminatedReason = static_cast<ProbeTerminatedReason>(g.recTerminatedReason);
        b.hasNonFinite = (g.recHasNonFinite != 0u);
        if (b.hasNonFinite) out->hasNonFinite = true;
        if (b.terminatedReason == ProbeTerminatedReason::kTraceCap) out->truncated = true;
        out->bounces.push_back(b);
    }
    out->valid = true;
    return true;
}

} // namespace pbrt
