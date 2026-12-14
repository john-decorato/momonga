#include "denoise/oidn_denoiser.hpp"

#include "core/cuda_check.cuh"

#include <OpenImageDenoise/oidn.hpp>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>

namespace pbrt {

namespace {

bool TryCommitOidnDevice(oidn::DeviceRef& device, oidn::DeviceType type, const char* label,
                         bool fallBackNote) {
    device = oidn::newDevice(type);
    if (!device) {
        if (!fallBackNote) {
            std::fprintf(stderr, "[OIDN] Failed to create %s device.\n", label);
        }
        return false;
    }
    device.commit();
    const char* err = nullptr;
    if (device.getError(err) == oidn::Error::None) {
        return true;
    }
    std::fprintf(stderr, "[OIDN] %s device error (%s)%s\n", label, err ? err : "unknown",
                 fallBackNote ? "; falling back to CPU." : ".");
    device.release();
    return false;
}

void BindOptionalOidnGuide(oidn::DeviceRef& device, oidn::FilterRef& filter, oidn::BufferRef& buf,
                           const char* name, float* devPtr, bool useCuda, size_t byteSize,
                           uint32_t width, uint32_t height) {
    if (devPtr != nullptr) {
        if (useCuda) {
            buf = device.newBuffer(devPtr, byteSize);
        }
        filter.setImage(name, buf, oidn::Format::Float3, width, height);
    } else {
        filter.unsetImage(name);
        if (useCuda) {
            buf.release();
        }
    }
}

void UploadHostOidnImage(float* devPtr, std::vector<float>& hostBuf, oidn::BufferRef& oidnBuf,
                         size_t byteSize) {
    CUDA_CHECK(cudaMemcpy(hostBuf.data(), devPtr, byteSize, cudaMemcpyDeviceToHost));
    oidnBuf.write(0, byteSize, hostBuf.data());
}

} // namespace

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
    if (oidn::isCUDADeviceSupported(0) &&
        TryCommitOidnDevice(impl_->device, oidn::DeviceType::CUDA, "CUDA", true)) {
        usingCuda_ = true;
        backendName_ = "OIDN CUDA";
    } else if (TryCommitOidnDevice(impl_->device, oidn::DeviceType::CPU, "CPU", false)) {
        backendName_ = "OIDN CPU";
    } else {
        Shutdown();
        return false;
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

    auto commitFilterBindings = [&]() {
        if (usingCuda_) {
            impl_->colorBuf = impl_->device.newBuffer(dColor, byteSize);
            impl_->outBuf = impl_->device.newBuffer(dOutDenoised, byteSize);
        }
        impl_->filter.setImage("color", impl_->colorBuf, oidn::Format::Float3, width, height);
        BindOptionalOidnGuide(impl_->device, impl_->filter, impl_->albedoBuf, "albedo", dAlbedo,
                              usingCuda_, byteSize, width, height);
        BindOptionalOidnGuide(impl_->device, impl_->filter, impl_->normalBuf, "normal", dNormal,
                              usingCuda_, byteSize, width, height);
        impl_->filter.setImage("output", impl_->outBuf, oidn::Format::Float3, width, height);
        impl_->filter.commit();
        impl_->filterCommitted = true;
    };

    if (usingCuda_) {
        const bool needRebind =
            !impl_->filterCommitted || impl_->lastCudaW != width || impl_->lastCudaH != height ||
            impl_->lastColorPtr != dColor || impl_->lastAlbedoPtr != dAlbedo ||
            impl_->lastNormalPtr != dNormal || impl_->lastOutPtr != dOutDenoised;
        if (needRebind) {
            commitFilterBindings();
            impl_->lastColorPtr = dColor;
            impl_->lastAlbedoPtr = dAlbedo;
            impl_->lastNormalPtr = dNormal;
            impl_->lastOutPtr = dOutDenoised;
            impl_->lastCudaW = width;
            impl_->lastCudaH = height;
        }
        impl_->filter.execute();
        impl_->device.sync();
    } else {
        const bool hasAlbedo = (dAlbedo != nullptr);
        const bool hasNormal = (dNormal != nullptr);
        UploadHostOidnImage(dColor, hostColor_, impl_->colorBuf, byteSize);
        if (hasAlbedo) UploadHostOidnImage(dAlbedo, hostAlbedo_, impl_->albedoBuf, byteSize);
        if (hasNormal) UploadHostOidnImage(dNormal, hostNormal_, impl_->normalBuf, byteSize);

        if (!impl_->filterCommitted || impl_->lastCpuHasAlbedo != hasAlbedo ||
            impl_->lastCpuHasNormal != hasNormal) {
            commitFilterBindings();
            impl_->lastCpuHasAlbedo = hasAlbedo;
            impl_->lastCpuHasNormal = hasNormal;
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
