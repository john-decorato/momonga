#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace pbrt {

enum class DenoiserBackendPref : uint8_t {
    kAuto = 0,
    kOptiX = 1,
    kOIDN = 2,
};

class OidnDenoiser {
public:
    explicit OidnDenoiser(DenoiserBackendPref pref = DenoiserBackendPref::kAuto);
    ~OidnDenoiser();

    OidnDenoiser(const OidnDenoiser&) = delete;
    OidnDenoiser& operator=(const OidnDenoiser&) = delete;

    void SetPreference(DenoiserBackendPref pref);
    DenoiserBackendPref Preference() const { return pref_; }

    bool IsReady() const { return initialized_; }
    bool UsingCUDA() const { return usingCuda_; }
    bool UsingOptiX() const { return usingOptix_; }
    const std::string& BackendName() const { return backendName_; }
    float LastDenoiseMs() const { return lastDenoiseMs_; }
    void ResetTemporalHistory();

    // Denoises device linear float3 buffers (size = width * height * 3 floats each).
    bool Denoise(uint32_t width, uint32_t height, float* dColor, float* dAlbedo, float* dNormal,
                 float* dOutDenoised, cudaStream_t stream = nullptr, float* dMotion = nullptr,
                 bool resetTemporal = true, float blendFactor = 0.0f, bool async = false);

private:
    void EnsureInitialized();
    void EnsureBuffers(uint32_t width, uint32_t height);

    struct Impl;
    Impl* impl_ = nullptr;
    DenoiserBackendPref pref_ = DenoiserBackendPref::kAuto;
    bool initialized_ = false;
    bool usingCuda_ = false;
    bool usingOptix_ = false;
    std::string backendName_ = "None";
    float lastDenoiseMs_ = 0.0f;
    uint32_t cachedWidth_ = 0;
    uint32_t cachedHeight_ = 0;
    std::vector<float> hostColor_;
    std::vector<float> hostAlbedo_;
    std::vector<float> hostNormal_;
    std::vector<float> hostOut_;
};

} // namespace pbrt
