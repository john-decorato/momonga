#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace pbrt {

class OidnDenoiser {
public:
    OidnDenoiser() = default;
    ~OidnDenoiser();

    OidnDenoiser(const OidnDenoiser&) = delete;
    OidnDenoiser& operator=(const OidnDenoiser&) = delete;

    bool Initialize();
    void Shutdown();

    bool IsReady() const { return initialized_; }
    bool UsingCUDA() const { return usingCuda_; }
    const std::string& BackendName() const { return backendName_; }
    float LastDenoiseMs() const { return lastDenoiseMs_; }

    // Denoises device linear float3 buffers (size = width * height * 3 floats each).
    bool Denoise(uint32_t width, uint32_t height, float* dColor, float* dAlbedo, float* dNormal,
                 float* dOutDenoised, cudaStream_t stream = nullptr);

private:
    void EnsureBuffers(uint32_t width, uint32_t height);

    struct Impl;
    Impl* impl_ = nullptr;
    bool initialized_ = false;
    bool usingCuda_ = false;
    std::string backendName_ = "None";
    float lastDenoiseMs_ = 0.0f;
    uint32_t cachedWidth_ = 0u;
    uint32_t cachedHeight_ = 0u;
    std::vector<float> hostColor_;
    std::vector<float> hostAlbedo_;
    std::vector<float> hostNormal_;
    std::vector<float> hostOut_;
};

} // namespace pbrt
