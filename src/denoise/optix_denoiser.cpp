#include "denoise/optix_denoiser.hpp"

#include "accel/optix_backend.hpp"
#include "core/cuda_check.cuh"
#include "core/device_buffer.cuh"

#include <cuda.h>
#include <optix.h>
#include <optix_denoiser_tiling.h>
#include <optix_stubs.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <utility>

namespace pbrt {

namespace {

constexpr uint32_t kMaxDenoiserTileSize = 1024u;

bool CheckOptixDn(OptixResult res, const char* expr) {
    if (res != OPTIX_SUCCESS) {
        std::fprintf(stderr, "OptiX denoiser error (%s): %s (%s)\n", expr, optixGetErrorName(res),
                     optixGetErrorString(res));
        return false;
    }
    return true;
}

#define OPTIX_DN_OK(call) CheckOptixDn((call), #call)

OptixImage2D MakeImage2D(void* ptr, uint32_t w, uint32_t h, uint32_t pixelBytes,
                         OptixPixelFormat fmt) {
    OptixImage2D img{};
    img.data = reinterpret_cast<CUdeviceptr>(ptr);
    img.width = w;
    img.height = h;
    img.pixelStrideInBytes = pixelBytes;
    img.rowStrideInBytes = w * pixelBytes;
    img.format = fmt;
    return img;
}

OptixImage2D MakeFloat3Image(float* ptr, uint32_t w, uint32_t h) {
    return MakeImage2D(ptr, w, h, 3u * static_cast<uint32_t>(sizeof(float)),
                       OPTIX_PIXEL_FORMAT_FLOAT3);
}

OptixImage2D MakeFloat2Image(float* ptr, uint32_t w, uint32_t h) {
    return MakeImage2D(ptr, w, h, 2u * static_cast<uint32_t>(sizeof(float)),
                       OPTIX_PIXEL_FORMAT_FLOAT2);
}

} // namespace

struct OptixDenoiserWrapper::Impl {
    SharedOptixContext context;
    OptixDenoiser spatialDenoiser = nullptr;
    OptixDenoiser temporalDenoiser = nullptr;
    size_t stateSize = 0;
    size_t scratchSize = 0;
    uint32_t overlapPixels = 0u;
    uint32_t tileW = 0u;
    uint32_t tileH = 0u;
    bool tiled = false;
    size_t internalGuidePixelBytes = 0u;
    DeviceBuffer<uint8_t> dState;
    DeviceBuffer<uint8_t> dScratch;
    DeviceBuffer<float> dAvgColor;
    DeviceBuffer<float> dPrevDenoised;
    DeviceBuffer<uint8_t> dInternalGuide[2];
    uint32_t guideIdx = 0u;
    bool hasTemporalHistory = false;
};

OptixDenoiserWrapper::~OptixDenoiserWrapper() {
    Shutdown();
}

void OptixDenoiserWrapper::Shutdown() {
    if (impl_ != nullptr) {
        if (impl_->spatialDenoiser != nullptr) {
            optixDenoiserDestroy(impl_->spatialDenoiser);
            impl_->spatialDenoiser = nullptr;
        }
        if (impl_->temporalDenoiser != nullptr) {
            optixDenoiserDestroy(impl_->temporalDenoiser);
            impl_->temporalDenoiser = nullptr;
        }
        impl_->dState.Free();
        impl_->dScratch.Free();
        impl_->dAvgColor.Free();
        impl_->dPrevDenoised.Free();
        for (auto& guide : impl_->dInternalGuide) {
            guide.Free();
        }
        impl_->context.reset();
        delete impl_;
        impl_ = nullptr;
    }
    initialized_ = false;
    cachedWidth_ = 0u;
    cachedHeight_ = 0u;
    cachedTemporal_ = false;
}

SharedOptixContext OptixDenoiserWrapper::SharedContext() const {
    return (impl_ != nullptr) ? impl_->context : SharedOptixContext{};
}

void OptixDenoiserWrapper::ResetTemporalHistory() {
    if (impl_ != nullptr) {
        impl_->hasTemporalHistory = false;
        impl_->guideIdx = 0u;
    }
}

bool OptixDenoiserWrapper::Initialize(SharedOptixContext sharedContext) {
    if (initialized_) return true;
    if (!sharedContext) {
        sharedContext = OptixBackend::AcquireSharedOptixContext();
    }
    if (!sharedContext) {
        return false;
    }

    impl_ = new Impl();
    impl_->context = std::move(sharedContext);

    OptixDenoiserOptions opts{};
    opts.guideAlbedo = 1u;
    opts.guideNormal = 1u;
    opts.denoiseAlpha = OPTIX_DENOISER_ALPHA_MODE_COPY;
    if (!OPTIX_DN_OK(optixDenoiserCreate(impl_->context.get(), OPTIX_DENOISER_MODEL_KIND_AOV, &opts,
                                         &impl_->spatialDenoiser))) {
        Shutdown();
        return false;
    }

    impl_->dAvgColor.Resize(3u);
    initialized_ = true;
    return true;
}

bool OptixDenoiserWrapper::EnsureTemporalCreated() {
    if (impl_ == nullptr || !impl_->context) return false;
    if (impl_->temporalDenoiser != nullptr) return true;

    OptixDenoiserOptions opts{};
    opts.guideAlbedo = 1u;
    opts.guideNormal = 1u;
    opts.denoiseAlpha = OPTIX_DENOISER_ALPHA_MODE_COPY;
    if (!OPTIX_DN_OK(optixDenoiserCreate(impl_->context.get(),
                                         OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV, &opts,
                                         &impl_->temporalDenoiser))) {
        return false;
    }
    return true;
}

bool OptixDenoiserWrapper::EnsureSize(uint32_t width, uint32_t height, bool temporal,
                                      cudaStream_t stream) {
    if (width == cachedWidth_ && height == cachedHeight_ && temporal == cachedTemporal_) {
        return true;
    }
    if (temporal && !EnsureTemporalCreated()) {
        return false;
    }

    OptixDenoiser active = temporal ? impl_->temporalDenoiser : impl_->spatialDenoiser;
    const bool tiled = (width > kMaxDenoiserTileSize || height > kMaxDenoiserTileSize);
    const uint32_t tileW = std::min(width, kMaxDenoiserTileSize);
    const uint32_t tileH = std::min(height, kMaxDenoiserTileSize);

    OptixDenoiserSizes sizes{};
    if (!OPTIX_DN_OK(optixDenoiserComputeMemoryResources(active, tileW, tileH, &sizes))) {
        return false;
    }

    impl_->tiled = tiled;
    impl_->tileW = tileW;
    impl_->tileH = tileH;
    impl_->overlapPixels = sizes.overlapWindowSizeInPixels;
    impl_->internalGuidePixelBytes = sizes.internalGuideLayerPixelSizeInBytes;
    impl_->stateSize = sizes.stateSizeInBytes;
    const size_t baseScratch =
        tiled ? sizes.withOverlapScratchSizeInBytes : sizes.withoutOverlapScratchSizeInBytes;
    impl_->scratchSize = std::max(baseScratch, sizes.computeAverageColorSizeInBytes);

    if (impl_->dState.Size() < impl_->stateSize) {
        impl_->dState.Resize(std::max<size_t>(1u, impl_->stateSize));
    }
    if (impl_->dScratch.Size() < impl_->scratchSize) {
        impl_->dScratch.Resize(std::max<size_t>(1u, impl_->scratchSize));
    }

    const uint32_t setupW = tiled ? (tileW + 2u * impl_->overlapPixels) : width;
    const uint32_t setupH = tiled ? (tileH + 2u * impl_->overlapPixels) : height;
    if (!OPTIX_DN_OK(optixDenoiserSetup(
            active, stream, setupW, setupH, reinterpret_cast<CUdeviceptr>(impl_->dState.Data()),
            impl_->stateSize, reinterpret_cast<CUdeviceptr>(impl_->dScratch.Data()),
            impl_->scratchSize))) {
        return false;
    }

    if (temporal) {
        size_t rgbFloats = static_cast<size_t>(width) * height * 3u;
        impl_->dPrevDenoised.Resize(std::max<size_t>(1u, rgbFloats));
        impl_->dPrevDenoised.ZeroAsync(stream);
        size_t guideBytes = static_cast<size_t>(width) * height *
                            std::max<size_t>(1u, impl_->internalGuidePixelBytes);
        for (auto& guide : impl_->dInternalGuide) {
            guide.Resize(guideBytes);
            guide.ZeroAsync(stream);
        }
        impl_->guideIdx = 0u;
        impl_->hasTemporalHistory = false;
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    cachedWidth_ = width;
    cachedHeight_ = height;
    cachedTemporal_ = temporal;
    return true;
}

bool OptixDenoiserWrapper::Denoise(uint32_t width, uint32_t height, float* dColor, float* dAlbedo,
                                   float* dNormal, float* dOutDenoised, cudaStream_t stream,
                                   float* dMotion, bool resetTemporal, float blendFactor,
                                   bool async) {
    if (!initialized_ || width == 0u || height == 0u || dColor == nullptr ||
        dOutDenoised == nullptr) {
        return false;
    }
    const bool useTemporal = (dMotion != nullptr);
    if (!EnsureSize(width, height, useTemporal, stream)) {
        return false;
    }
    if (resetTemporal) {
        ResetTemporalHistory();
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    OptixDenoiser active = useTemporal ? impl_->temporalDenoiser : impl_->spatialDenoiser;

    OptixImage2D colorImg = MakeFloat3Image(dColor, width, height);
    OptixImage2D outImg = MakeFloat3Image(dOutDenoised, width, height);
    if (!OPTIX_DN_OK(optixDenoiserComputeAverageColor(
            active, stream, &colorImg, reinterpret_cast<CUdeviceptr>(impl_->dAvgColor.Data()),
            reinterpret_cast<CUdeviceptr>(impl_->dScratch.Data()), impl_->scratchSize))) {
        return false;
    }

    OptixDenoiserParams params{};
    params.hdrAverageColor = reinterpret_cast<CUdeviceptr>(impl_->dAvgColor.Data());
    params.blendFactor = std::clamp(blendFactor, 0.0f, 1.0f);
    params.temporalModeUsePreviousLayers = (useTemporal && impl_->hasTemporalHistory) ? 1u : 0u;

    OptixDenoiserGuideLayer guide{};
    if (dAlbedo != nullptr) {
        guide.albedo = MakeFloat3Image(dAlbedo, width, height);
    }
    if (dNormal != nullptr) {
        guide.normal = MakeFloat3Image(dNormal, width, height);
    }

    OptixDenoiserLayer layer{};
    layer.input = colorImg;
    layer.output = outImg;
    layer.type = OPTIX_DENOISER_AOV_TYPE_BEAUTY;

    uint32_t prevGuideIdx = impl_->guideIdx;
    uint32_t nextGuideIdx = 1u - prevGuideIdx;
    if (useTemporal) {
        guide.flow = MakeFloat2Image(dMotion, width, height);
        const uint32_t gStride = static_cast<uint32_t>(impl_->internalGuidePixelBytes);
        guide.previousOutputInternalGuideLayer =
            MakeImage2D(impl_->dInternalGuide[prevGuideIdx].Data(), width, height, gStride,
                        OPTIX_PIXEL_FORMAT_INTERNAL_GUIDE_LAYER);
        guide.outputInternalGuideLayer =
            MakeImage2D(impl_->dInternalGuide[nextGuideIdx].Data(), width, height, gStride,
                        OPTIX_PIXEL_FORMAT_INTERNAL_GUIDE_LAYER);
        layer.previousOutput = MakeFloat3Image(impl_->dPrevDenoised.Data(), width, height);
    }

    OptixResult invRes = OPTIX_SUCCESS;
    if (impl_->tiled) {
        invRes = optixUtilDenoiserInvokeTiled(
            active, stream, &params, reinterpret_cast<CUdeviceptr>(impl_->dState.Data()),
            impl_->stateSize, &guide, &layer, 1u,
            reinterpret_cast<CUdeviceptr>(impl_->dScratch.Data()), impl_->scratchSize,
            impl_->overlapPixels, impl_->tileW, impl_->tileH);
    } else {
        invRes = optixDenoiserInvoke(
            active, stream, &params, reinterpret_cast<CUdeviceptr>(impl_->dState.Data()),
            impl_->stateSize, &guide, &layer, 1u, 0u, 0u,
            reinterpret_cast<CUdeviceptr>(impl_->dScratch.Data()), impl_->scratchSize);
    }
    if (!OPTIX_DN_OK(invRes)) {
        return false;
    }

    if (useTemporal) {
        const size_t rgbBytes = static_cast<size_t>(width) * height * 3u * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(impl_->dPrevDenoised.Data(), dOutDenoised, rgbBytes,
                                   cudaMemcpyDeviceToDevice, stream));
        impl_->guideIdx = nextGuideIdx;
        impl_->hasTemporalHistory = true;
    }

    if (!async) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t1 = std::chrono::high_resolution_clock::now();
        lastDenoiseMs_ = std::chrono::duration<float, std::milli>(t1 - t0).count();
    } else {
        auto t1 = std::chrono::high_resolution_clock::now();
        lastDenoiseMs_ = std::chrono::duration<float, std::milli>(t1 - t0).count();
    }
    return true;
}

} // namespace pbrt
