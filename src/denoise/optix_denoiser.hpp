#pragma once

#include "accel/optix_backend.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace pbrt {

class OptixDenoiserWrapper {
public:
    OptixDenoiserWrapper() = default;
    ~OptixDenoiserWrapper();

    OptixDenoiserWrapper(const OptixDenoiserWrapper&) = delete;
    OptixDenoiserWrapper& operator=(const OptixDenoiserWrapper&) = delete;

    bool Initialize(SharedOptixContext sharedContext = {});
    void Shutdown();

    bool IsReady() const { return initialized_; }
    SharedOptixContext SharedContext() const;
    float LastDenoiseMs() const { return lastDenoiseMs_; }
    void ResetTemporalHistory();

    // Denoises device linear float3 buffers (size = width * height * 3 floats each).
    // When dMotion != nullptr (2 floats/pixel screen flow), uses
    // OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV.
    bool Denoise(uint32_t width, uint32_t height, float* dColor, float* dAlbedo, float* dNormal,
                 float* dOutDenoised, cudaStream_t stream = nullptr, float* dMotion = nullptr,
                 bool resetTemporal = true, float blendFactor = 0.0f, bool async = false);

private:
    bool EnsureTemporalCreated();
    bool EnsureSize(uint32_t width, uint32_t height, bool temporal, cudaStream_t stream);

    struct Impl;
    Impl* impl_ = nullptr;
    bool initialized_ = false;
    uint32_t cachedWidth_ = 0u;
    uint32_t cachedHeight_ = 0u;
    bool cachedTemporal_ = false;
    float lastDenoiseMs_ = 0.0f;
};

} // namespace pbrt
