#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace pbrt {

class OptixDenoiserWrapper {
public:
    OptixDenoiserWrapper() = default;
    ~OptixDenoiserWrapper();

    OptixDenoiserWrapper(const OptixDenoiserWrapper&) = delete;
    OptixDenoiserWrapper& operator=(const OptixDenoiserWrapper&) = delete;

    bool Initialize();
    void Shutdown();

    bool IsReady() const { return initialized_; }
    float LastDenoiseMs() const { return lastDenoiseMs_; }

    // Denoises device linear float3 buffers (size = width * height * 3 floats each).
    bool Denoise(uint32_t width, uint32_t height, float* dColor, float* dAlbedo, float* dNormal,
                 float* dOutDenoised, cudaStream_t stream = nullptr);

private:
    bool EnsureSize(uint32_t width, uint32_t height, cudaStream_t stream);

    struct Impl;
    Impl* impl_ = nullptr;
    bool initialized_ = false;
    uint32_t cachedWidth_ = 0u;
    uint32_t cachedHeight_ = 0u;
    float lastDenoiseMs_ = 0.0f;
};

} // namespace pbrt
