#pragma once

#include "accel/optix_backend.hpp"
#include "core/enum_descriptors.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace pbrt {

class OidnDenoiser;
class OptixDenoiserWrapper;

enum class DenoiserBackendPref : uint8_t {
    kAuto = 0,
    kOptiX = 1,
    kOIDN = 2,
};

inline constexpr std::array<EnumDescriptor<DenoiserBackendPref, 1>, 3>
    kDenoiserBackendPrefDescriptors = {{
        {DenoiserBackendPref::kAuto, "auto", "Auto (OptiX AI)", {}},
        {DenoiserBackendPref::kOptiX, "optix", "OptiX AI (GPU)", {}},
        {DenoiserBackendPref::kOIDN, "oidn", "OIDN", {}},
    }};

class Denoiser {
public:
    explicit Denoiser(DenoiserBackendPref pref = DenoiserBackendPref::kAuto,
                      SharedOptixContext optixContext = {});
    ~Denoiser();

    Denoiser(const Denoiser&) = delete;
    Denoiser& operator=(const Denoiser&) = delete;

    void SetPreference(DenoiserBackendPref pref);
    DenoiserBackendPref Preference() const { return pref_; }

    bool IsReady() const { return initialized_; }
    bool UsingCUDA() const { return usingCuda_; }
    bool UsingOptiX() const { return usingOptix_; }
    const std::string& BackendName() const { return backendName_; }
    float LastDenoiseMs() const { return lastDenoiseMs_; }
    SharedOptixContext SharedOptixCtx() const;
    void ResetTemporalHistory();

    // Denoises device linear float3 buffers (size = width * height * 3 floats each).
    bool Denoise(uint32_t width, uint32_t height, float* dColor, float* dAlbedo, float* dNormal,
                 float* dOutDenoised, cudaStream_t stream = nullptr, float* dMotion = nullptr,
                 bool resetTemporal = true, float blendFactor = 0.0f, bool async = false);

private:
    void InitializeActiveBackend();
    void ShutdownActiveBackend();

    std::unique_ptr<OidnDenoiser> oidn_;
#if defined(PBRT_HAS_OPTIX)
    std::unique_ptr<OptixDenoiserWrapper> optix_;
#endif
    SharedOptixContext optixContext_;
    DenoiserBackendPref pref_ = DenoiserBackendPref::kAuto;
    bool initialized_ = false;
    bool usingCuda_ = false;
    bool usingOptix_ = false;
    std::string backendName_ = "None";
    float lastDenoiseMs_ = 0.0f;
};

} // namespace pbrt
