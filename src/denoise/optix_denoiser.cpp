#include "denoise/optix_denoiser.hpp"

#include "accel/optix_backend.hpp"
#include "core/cuda_check.cuh"
#include "core/device_buffer.cuh"

#include <cuda.h>
#include <optix.h>
#include <optix_stubs.h>

#include <algorithm>
#include <chrono>
#include <cstdio>

namespace pbrt {

namespace {

void OptixDenoiserLogCb(unsigned int level, const char* tag, const char* msg, void*) {
    if (level <= 2u) {
        std::fprintf(stderr, "[OptiX-Denoiser][%u][%s] %s\n", level, tag ? tag : "",
                     msg ? msg : "");
    }
}

bool CheckOptixDn(OptixResult res, const char* expr) {
    if (res != OPTIX_SUCCESS) {
        std::fprintf(stderr, "OptiX denoiser error (%s): %s (%s)\n", expr, optixGetErrorName(res),
                     optixGetErrorString(res));
        return false;
    }
    return true;
}

#define OPTIX_DN_OK(call) CheckOptixDn((call), #call)

OptixImage2D MakeFloat3Image(float* ptr, uint32_t w, uint32_t h) {
    OptixImage2D img{};
    img.data = reinterpret_cast<CUdeviceptr>(ptr);
    img.width = w;
    img.height = h;
    img.rowStrideInBytes = w * 3u * static_cast<uint32_t>(sizeof(float));
    img.pixelStrideInBytes = 3u * static_cast<uint32_t>(sizeof(float));
    img.format = OPTIX_PIXEL_FORMAT_FLOAT3;
    return img;
}

} // namespace

struct OptixDenoiserWrapper::Impl {
    OptixDeviceContext context = nullptr;
    OptixDenoiser denoiser = nullptr;
    size_t stateSize = 0;
    size_t scratchSize = 0;
    DeviceBuffer<uint8_t> dState;
    DeviceBuffer<uint8_t> dScratch;
    DeviceBuffer<float> dIntensity;
};

OptixDenoiserWrapper::~OptixDenoiserWrapper() {
    Shutdown();
}

void OptixDenoiserWrapper::Shutdown() {
    if (impl_ != nullptr) {
        if (impl_->denoiser != nullptr) {
            optixDenoiserDestroy(impl_->denoiser);
            impl_->denoiser = nullptr;
        }
        if (impl_->context != nullptr) {
            optixDeviceContextDestroy(impl_->context);
            impl_->context = nullptr;
        }
        delete impl_;
        impl_ = nullptr;
    }
    initialized_ = false;
    cachedWidth_ = 0u;
    cachedHeight_ = 0u;
}

bool OptixDenoiserWrapper::Initialize() {
    if (initialized_) return true;
    if (!OptixBackend::IsAvailable()) return false;

    CUDA_CHECK(cudaFree(nullptr));
    if (!OPTIX_DN_OK(optixInit())) {
        return false;
    }

    CUcontext cuCtx = nullptr;
    if (cuCtxGetCurrent(&cuCtx) != CUDA_SUCCESS || cuCtx == nullptr) {
        std::fprintf(stderr, "[OptiX-Denoiser] No active CUDA context.\n");
        return false;
    }

    impl_ = new Impl();
    OptixDeviceContextOptions ctxOpts{};
    ctxOpts.logCallbackFunction = &OptixDenoiserLogCb;
    ctxOpts.logCallbackLevel = 2u;
    if (!OPTIX_DN_OK(optixDeviceContextCreate(cuCtx, &ctxOpts, &impl_->context))) {
        Shutdown();
        return false;
    }

    OptixDenoiserOptions opts{};
    opts.guideAlbedo = 1u;
    opts.guideNormal = 1u;
    opts.denoiseAlpha = OPTIX_DENOISER_ALPHA_MODE_COPY;
    if (!OPTIX_DN_OK(optixDenoiserCreate(impl_->context, OPTIX_DENOISER_MODEL_KIND_HDR, &opts,
                                         &impl_->denoiser))) {
        Shutdown();
        return false;
    }

    impl_->dIntensity.Resize(1u);
    initialized_ = true;
    return true;
}

bool OptixDenoiserWrapper::EnsureSize(uint32_t width, uint32_t height, cudaStream_t stream) {
    if (width == cachedWidth_ && height == cachedHeight_) return true;

    OptixDenoiserSizes sizes{};
    if (!OPTIX_DN_OK(optixDenoiserComputeMemoryResources(impl_->denoiser, width, height, &sizes))) {
        return false;
    }

    impl_->stateSize = sizes.stateSizeInBytes;
    impl_->scratchSize =
        std::max(sizes.withoutOverlapScratchSizeInBytes, sizes.computeIntensitySizeInBytes);
    if (impl_->dState.Size() < impl_->stateSize) {
        impl_->dState.Resize(std::max<size_t>(1u, impl_->stateSize));
    }
    if (impl_->dScratch.Size() < impl_->scratchSize) {
        impl_->dScratch.Resize(std::max<size_t>(1u, impl_->scratchSize));
    }

    if (!OPTIX_DN_OK(optixDenoiserSetup(
            impl_->denoiser, stream, width, height,
            reinterpret_cast<CUdeviceptr>(impl_->dState.Data()), impl_->stateSize,
            reinterpret_cast<CUdeviceptr>(impl_->dScratch.Data()), impl_->scratchSize))) {
        return false;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cachedWidth_ = width;
    cachedHeight_ = height;
    return true;
}

bool OptixDenoiserWrapper::Denoise(uint32_t width, uint32_t height, float* dColor, float* dAlbedo,
                                   float* dNormal, float* dOutDenoised, cudaStream_t stream) {
    if (!initialized_ || width == 0u || height == 0u || dColor == nullptr ||
        dOutDenoised == nullptr) {
        return false;
    }
    if (!EnsureSize(width, height, stream)) {
        return false;
    }

    auto t0 = std::chrono::high_resolution_clock::now();

    OptixImage2D colorImg = MakeFloat3Image(dColor, width, height);
    OptixImage2D outImg = MakeFloat3Image(dOutDenoised, width, height);
    if (!OPTIX_DN_OK(optixDenoiserComputeIntensity(
            impl_->denoiser, stream, &colorImg,
            reinterpret_cast<CUdeviceptr>(impl_->dIntensity.Data()),
            reinterpret_cast<CUdeviceptr>(impl_->dScratch.Data()), impl_->scratchSize))) {
        return false;
    }

    OptixDenoiserParams params{};
    params.hdrIntensity = reinterpret_cast<CUdeviceptr>(impl_->dIntensity.Data());
    params.blendFactor = 0.0f;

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

    if (!OPTIX_DN_OK(optixDenoiserInvoke(
            impl_->denoiser, stream, &params, reinterpret_cast<CUdeviceptr>(impl_->dState.Data()),
            impl_->stateSize, &guide, &layer, 1u, 0u, 0u,
            reinterpret_cast<CUdeviceptr>(impl_->dScratch.Data()), impl_->scratchSize))) {
        return false;
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto t1 = std::chrono::high_resolution_clock::now();
    lastDenoiseMs_ = std::chrono::duration<float, std::milli>(t1 - t0).count();
    return true;
}

} // namespace pbrt
