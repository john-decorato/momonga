#include "denoise/oidn_denoiser.hpp"

#include "core/cuda_check.cuh"
#if defined(PBRT_HAS_OPTIX)
#include "denoise/optix_denoiser.hpp"
#endif

#include <OpenImageDenoise/oidn.hpp>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>

namespace pbrt {

struct OidnDenoiser::Impl {
#if defined(PBRT_HAS_OPTIX)
    OptixDenoiserWrapper optixDenoiser;
#endif
    oidn::DeviceRef device;
    oidn::FilterRef filter;
    oidn::BufferRef colorBuf;
    oidn::BufferRef albedoBuf;
    oidn::BufferRef normalBuf;
    oidn::BufferRef outBuf;
    float* lastColorPtr = nullptr;
    float* lastAlbedoPtr = nullptr;
    float* lastNormalPtr = nullptr;
    float* lastOutPtr = nullptr;
    uint32_t lastCudaW = 0u;
    uint32_t lastCudaH = 0u;
    bool filterCommitted = false;
};

OidnDenoiser::OidnDenoiser(DenoiserBackendPref pref) : impl_(new Impl()), pref_(pref) {
    EnsureInitialized();
}

OidnDenoiser::~OidnDenoiser() {
    delete impl_;
    impl_ = nullptr;
}

void OidnDenoiser::SetPreference(DenoiserBackendPref pref) {
    if (pref_ == pref && initialized_) return;
    pref_ = pref;
    if (impl_ != nullptr) {
#if defined(PBRT_HAS_OPTIX)
        impl_->optixDenoiser.Shutdown();
#endif
        impl_->filter.release();
        impl_->colorBuf.release();
        impl_->albedoBuf.release();
        impl_->normalBuf.release();
        impl_->outBuf.release();
        impl_->device.release();
        impl_->lastColorPtr = nullptr;
        impl_->lastAlbedoPtr = nullptr;
        impl_->lastNormalPtr = nullptr;
        impl_->lastOutPtr = nullptr;
        impl_->lastCudaW = 0u;
        impl_->lastCudaH = 0u;
        impl_->filterCommitted = false;
    }
    initialized_ = false;
    usingCuda_ = false;
    usingOptix_ = false;
    backendName_ = "None";
    cachedWidth_ = 0;
    cachedHeight_ = 0;
    EnsureInitialized();
}

void OidnDenoiser::ResetTemporalHistory() {
#if defined(PBRT_HAS_OPTIX)
    if (impl_ != nullptr) {
        impl_->optixDenoiser.ResetTemporalHistory();
    }
#endif
}

void OidnDenoiser::EnsureInitialized() {
    if (initialized_) return;

#if defined(PBRT_HAS_OPTIX)
    if (pref_ != DenoiserBackendPref::kOIDN) {
        if (impl_->optixDenoiser.Initialize()) {
            usingOptix_ = true;
            usingCuda_ = true;
            backendName_ = "OptiX AI (GPU)";
            initialized_ = true;
            return;
        }
        if (pref_ == DenoiserBackendPref::kOptiX) {
            std::fprintf(stderr, "[Denoiser] OptiX AI GPU denoiser requested but unavailable.\n");
            backendName_ = "OptiX AI (unavailable)";
            return;
        }
    }
#else
    if (pref_ == DenoiserBackendPref::kOptiX) {
        std::fprintf(stderr, "[Denoiser] OptiX support not compiled into this binary.\n");
        backendName_ = "OptiX AI (unavailable)";
        return;
    }
#endif

    if (oidn::isCUDADeviceSupported(0)) {
        impl_->device = oidn::newDevice(oidn::DeviceType::CUDA);
        if (impl_->device) {
            impl_->device.commit();
            const char* err = nullptr;
            if (impl_->device.getError(err) == oidn::Error::None) {
                usingCuda_ = true;
                backendName_ = "OIDN CUDA";
            } else {
                std::fprintf(stderr, "[OIDN] CUDA device error (%s); falling back to CPU.\n",
                             err ? err : "unknown");
                impl_->device.release();
            }
        }
    }

    if (!usingCuda_) {
        impl_->device = oidn::newDevice(oidn::DeviceType::CPU);
        if (impl_->device) {
            impl_->device.commit();
            const char* err = nullptr;
            if (impl_->device.getError(err) == oidn::Error::None) {
                backendName_ = "OIDN CPU";
            } else {
                std::fprintf(stderr, "[OIDN] CPU device error: %s\n", err ? err : "unknown");
                return;
            }
        }
    }

    impl_->filter = impl_->device.newFilter("RT");
    if (!impl_->filter) {
        std::fprintf(stderr, "[OIDN] Failed to create RT filter.\n");
        return;
    }
    impl_->filter.set("hdr", true);
    impl_->filter.set("cleanAux", false);
    initialized_ = true;
}

void OidnDenoiser::EnsureBuffers(uint32_t width, uint32_t height) {
    if (width == cachedWidth_ && height == cachedHeight_) return;
    cachedWidth_ = width;
    cachedHeight_ = height;
    if (impl_ != nullptr) {
        impl_->filterCommitted = false;
    }

    size_t floatCount = static_cast<size_t>(width) * height * 3;
    if (!usingCuda_) {
        hostColor_.resize(floatCount);
        hostAlbedo_.resize(floatCount);
        hostNormal_.resize(floatCount);
        hostOut_.resize(floatCount);
        size_t byteSize = floatCount * sizeof(float);
        impl_->colorBuf = impl_->device.newBuffer(byteSize);
        impl_->albedoBuf = impl_->device.newBuffer(byteSize);
        impl_->normalBuf = impl_->device.newBuffer(byteSize);
        impl_->outBuf = impl_->device.newBuffer(byteSize);
    }
}

bool OidnDenoiser::Denoise(uint32_t width, uint32_t height, float* dColor, float* dAlbedo,
                           float* dNormal, float* dOutDenoised, cudaStream_t stream, float* dMotion,
                           bool resetTemporal, float blendFactor, bool async) {
    if (!initialized_ || width == 0 || height == 0) return false;

#if defined(PBRT_HAS_OPTIX)
    if (usingOptix_) {
        bool ok =
            impl_->optixDenoiser.Denoise(width, height, dColor, dAlbedo, dNormal, dOutDenoised,
                                         stream, dMotion, resetTemporal, blendFactor, async);
        lastDenoiseMs_ = impl_->optixDenoiser.LastDenoiseMs();
        return ok;
    }
#else
    (void)dMotion;
    (void)resetTemporal;
    (void)blendFactor;
    (void)async;
#endif
    (void)dMotion;
    (void)resetTemporal;
    (void)blendFactor;
    (void)async;

    EnsureBuffers(width, height);
    if (stream != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    size_t floatCount = static_cast<size_t>(width) * height * 3;
    size_t byteSize = floatCount * sizeof(float);

    if (usingCuda_) {
        const bool needRebind =
            !impl_->filterCommitted || impl_->lastCudaW != width || impl_->lastCudaH != height ||
            impl_->lastColorPtr != dColor || impl_->lastAlbedoPtr != dAlbedo ||
            impl_->lastNormalPtr != dNormal || impl_->lastOutPtr != dOutDenoised;
        if (needRebind) {
            impl_->colorBuf = impl_->device.newBuffer(dColor, byteSize);
            impl_->albedoBuf = impl_->device.newBuffer(dAlbedo, byteSize);
            impl_->normalBuf = impl_->device.newBuffer(dNormal, byteSize);
            impl_->outBuf = impl_->device.newBuffer(dOutDenoised, byteSize);

            impl_->filter.setImage("color", impl_->colorBuf, oidn::Format::Float3, width, height);
            impl_->filter.setImage("albedo", impl_->albedoBuf, oidn::Format::Float3, width, height);
            impl_->filter.setImage("normal", impl_->normalBuf, oidn::Format::Float3, width, height);
            impl_->filter.setImage("output", impl_->outBuf, oidn::Format::Float3, width, height);
            impl_->filter.commit();
            impl_->lastColorPtr = dColor;
            impl_->lastAlbedoPtr = dAlbedo;
            impl_->lastNormalPtr = dNormal;
            impl_->lastOutPtr = dOutDenoised;
            impl_->lastCudaW = width;
            impl_->lastCudaH = height;
            impl_->filterCommitted = true;
        }
        impl_->filter.execute();
        impl_->device.sync();
    } else {
        CUDA_CHECK(cudaMemcpy(hostColor_.data(), dColor, byteSize, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hostAlbedo_.data(), dAlbedo, byteSize, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hostNormal_.data(), dNormal, byteSize, cudaMemcpyDeviceToHost));

        impl_->colorBuf.write(0, byteSize, hostColor_.data());
        impl_->albedoBuf.write(0, byteSize, hostAlbedo_.data());
        impl_->normalBuf.write(0, byteSize, hostNormal_.data());

        if (!impl_->filterCommitted) {
            impl_->filter.setImage("color", impl_->colorBuf, oidn::Format::Float3, width, height);
            impl_->filter.setImage("albedo", impl_->albedoBuf, oidn::Format::Float3, width, height);
            impl_->filter.setImage("normal", impl_->normalBuf, oidn::Format::Float3, width, height);
            impl_->filter.setImage("output", impl_->outBuf, oidn::Format::Float3, width, height);
            impl_->filter.commit();
            impl_->filterCommitted = true;
        }
        impl_->filter.execute();

        impl_->outBuf.read(0, byteSize, hostOut_.data());
        CUDA_CHECK(cudaMemcpy(dOutDenoised, hostOut_.data(), byteSize, cudaMemcpyHostToDevice));
    }

    const char* err = nullptr;
    if (impl_->device.getError(err) != oidn::Error::None) {
        std::fprintf(stderr, "[OIDN] Filter error: %s\n", err ? err : "unknown");
        return false;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    lastDenoiseMs_ = std::chrono::duration<float, std::milli>(t1 - t0).count();
    return true;
}

} // namespace pbrt
