#include "denoise/oidn_denoiser.hpp"

#include "core/cuda_check.cuh"

#include <OpenImageDenoise/oidn.hpp>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>

namespace pbrt {

struct OidnDenoiser::Impl {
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
    bool lastCpuHasAlbedo = false;
    bool lastCpuHasNormal = false;
    bool filterCommitted = false;
};

OidnDenoiser::~OidnDenoiser() {
    Shutdown();
}

void OidnDenoiser::Shutdown() {
    if (impl_ != nullptr) {
        impl_->filter.release();
        impl_->colorBuf.release();
        impl_->albedoBuf.release();
        impl_->normalBuf.release();
        impl_->outBuf.release();
        impl_->device.release();
        delete impl_;
        impl_ = nullptr;
    }
    initialized_ = false;
    usingCuda_ = false;
    backendName_.clear();
    cachedWidth_ = 0u;
    cachedHeight_ = 0u;
    hostColor_.clear();
    hostAlbedo_.clear();
    hostNormal_.clear();
    hostOut_.clear();
}

bool OidnDenoiser::Initialize() {
    if (initialized_) return true;

    impl_ = new Impl();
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
        if (!impl_->device) {
            std::fprintf(stderr, "[OIDN] Failed to create CPU device.\n");
            Shutdown();
            return false;
        }
        impl_->device.commit();
        const char* err = nullptr;
        if (impl_->device.getError(err) == oidn::Error::None) {
            backendName_ = "OIDN CPU";
        } else {
            std::fprintf(stderr, "[OIDN] CPU device error: %s\n", err ? err : "unknown");
            Shutdown();
            return false;
        }
    }

    impl_->filter = impl_->device.newFilter("RT");
    if (!impl_->filter) {
        std::fprintf(stderr, "[OIDN] Failed to create RT filter.\n");
        Shutdown();
        return false;
    }
    impl_->filter.set("hdr", true);
    impl_->filter.set("cleanAux", false);
    initialized_ = true;
    return true;
}

void OidnDenoiser::EnsureBuffers(uint32_t width, uint32_t height) {
    if (width == cachedWidth_ && height == cachedHeight_) return;
    cachedWidth_ = width;
    cachedHeight_ = height;
    if (impl_ != nullptr) {
        impl_->filterCommitted = false;
    }

    const size_t floatCount = static_cast<size_t>(width) * height * 3u;
    if (!usingCuda_) {
        hostColor_.resize(floatCount);
        hostAlbedo_.resize(floatCount);
        hostNormal_.resize(floatCount);
        hostOut_.resize(floatCount);
        const size_t byteSize = floatCount * sizeof(float);
        impl_->colorBuf = impl_->device.newBuffer(byteSize);
        impl_->albedoBuf = impl_->device.newBuffer(byteSize);
        impl_->normalBuf = impl_->device.newBuffer(byteSize);
        impl_->outBuf = impl_->device.newBuffer(byteSize);
    }
}

bool OidnDenoiser::Denoise(uint32_t width, uint32_t height, float* dColor, float* dAlbedo,
                           float* dNormal, float* dOutDenoised, cudaStream_t stream) {
    if (!initialized_ || width == 0u || height == 0u || dColor == nullptr ||
        dOutDenoised == nullptr) {
        return false;
    }

    EnsureBuffers(width, height);
    if (stream != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    const auto t0 = std::chrono::high_resolution_clock::now();
    const size_t floatCount = static_cast<size_t>(width) * height * 3u;
    const size_t byteSize = floatCount * sizeof(float);

    if (usingCuda_) {
        const bool needRebind =
            !impl_->filterCommitted || impl_->lastCudaW != width || impl_->lastCudaH != height ||
            impl_->lastColorPtr != dColor || impl_->lastAlbedoPtr != dAlbedo ||
            impl_->lastNormalPtr != dNormal || impl_->lastOutPtr != dOutDenoised;
        if (needRebind) {
            impl_->colorBuf = impl_->device.newBuffer(dColor, byteSize);
            impl_->outBuf = impl_->device.newBuffer(dOutDenoised, byteSize);
            impl_->filter.setImage("color", impl_->colorBuf, oidn::Format::Float3, width, height);
            if (dAlbedo != nullptr) {
                impl_->albedoBuf = impl_->device.newBuffer(dAlbedo, byteSize);
                impl_->filter.setImage("albedo", impl_->albedoBuf, oidn::Format::Float3, width,
                                       height);
            } else {
                impl_->filter.unsetImage("albedo");
                impl_->albedoBuf.release();
            }
            if (dNormal != nullptr) {
                impl_->normalBuf = impl_->device.newBuffer(dNormal, byteSize);
                impl_->filter.setImage("normal", impl_->normalBuf, oidn::Format::Float3, width,
                                       height);
            } else {
                impl_->filter.unsetImage("normal");
                impl_->normalBuf.release();
            }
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
        const bool hasAlbedo = (dAlbedo != nullptr);
        const bool hasNormal = (dNormal != nullptr);
        CUDA_CHECK(cudaMemcpy(hostColor_.data(), dColor, byteSize, cudaMemcpyDeviceToHost));
        impl_->colorBuf.write(0, byteSize, hostColor_.data());
        if (hasAlbedo) {
            CUDA_CHECK(cudaMemcpy(hostAlbedo_.data(), dAlbedo, byteSize, cudaMemcpyDeviceToHost));
            impl_->albedoBuf.write(0, byteSize, hostAlbedo_.data());
        }
        if (hasNormal) {
            CUDA_CHECK(cudaMemcpy(hostNormal_.data(), dNormal, byteSize, cudaMemcpyDeviceToHost));
            impl_->normalBuf.write(0, byteSize, hostNormal_.data());
        }

        if (!impl_->filterCommitted || impl_->lastCpuHasAlbedo != hasAlbedo ||
            impl_->lastCpuHasNormal != hasNormal) {
            impl_->filter.setImage("color", impl_->colorBuf, oidn::Format::Float3, width, height);
            if (hasAlbedo) {
                impl_->filter.setImage("albedo", impl_->albedoBuf, oidn::Format::Float3, width,
                                       height);
            } else {
                impl_->filter.unsetImage("albedo");
            }
            if (hasNormal) {
                impl_->filter.setImage("normal", impl_->normalBuf, oidn::Format::Float3, width,
                                       height);
            } else {
                impl_->filter.unsetImage("normal");
            }
            impl_->filter.setImage("output", impl_->outBuf, oidn::Format::Float3, width, height);
            impl_->filter.commit();
            impl_->lastCpuHasAlbedo = hasAlbedo;
            impl_->lastCpuHasNormal = hasNormal;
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

    const auto t1 = std::chrono::high_resolution_clock::now();
    lastDenoiseMs_ = std::chrono::duration<float, std::milli>(t1 - t0).count();
    return true;
}

} // namespace pbrt
