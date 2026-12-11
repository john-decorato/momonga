#include "denoise/denoiser.hpp"

#include "denoise/oidn_denoiser.hpp"
#if defined(PBRT_HAS_OPTIX)
#include "denoise/optix_denoiser.hpp"
#endif

#include <cstdio>
#include <utility>

namespace pbrt {

Denoiser::Denoiser(DenoiserBackendPref pref, SharedOptixContext optixContext)
    : optixContext_(std::move(optixContext)), pref_(pref) {
    InitializeActiveBackend();
}

Denoiser::~Denoiser() {
    ShutdownActiveBackend();
}

void Denoiser::SetPreference(DenoiserBackendPref pref) {
    if (pref_ == pref && initialized_) return;
    pref_ = pref;
    ShutdownActiveBackend();
    InitializeActiveBackend();
}

SharedOptixContext Denoiser::SharedOptixCtx() const {
#if defined(PBRT_HAS_OPTIX)
    if (optix_) {
        return optix_->SharedContext();
    }
#endif
    return optixContext_;
}

void Denoiser::ResetTemporalHistory() {
#if defined(PBRT_HAS_OPTIX)
    if (optix_) {
        optix_->ResetTemporalHistory();
    }
#endif
}

void Denoiser::ShutdownActiveBackend() {
#if defined(PBRT_HAS_OPTIX)
    if (optix_) {
        optix_->Shutdown();
        optix_.reset();
    }
#endif
    if (oidn_) {
        oidn_->Shutdown();
        oidn_.reset();
    }
    initialized_ = false;
    usingCuda_ = false;
    usingOptix_ = false;
    backendName_.clear();
}

void Denoiser::InitializeActiveBackend() {
    if (initialized_) return;

#if defined(PBRT_HAS_OPTIX)
    if (pref_ != DenoiserBackendPref::kOIDN) {
        auto candidate = std::make_unique<OptixDenoiserWrapper>();
        if (candidate->Initialize(optixContext_)) {
            optix_ = std::move(candidate);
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

    auto candidate = std::make_unique<OidnDenoiser>();
    if (candidate->Initialize()) {
        usingCuda_ = candidate->UsingCUDA();
        backendName_ = candidate->BackendName();
        oidn_ = std::move(candidate);
        initialized_ = true;
    } else {
        backendName_ = "None";
    }
}

bool Denoiser::Denoise(uint32_t width, uint32_t height, float* dColor, float* dAlbedo,
                       float* dNormal, float* dOutDenoised, cudaStream_t stream, float* dMotion,
                       bool resetTemporal, float blendFactor, bool async) {
    if (!initialized_ || width == 0u || height == 0u) return false;

#if defined(PBRT_HAS_OPTIX)
    if (usingOptix_ && optix_) {
        const bool ok = optix_->Denoise(width, height, dColor, dAlbedo, dNormal, dOutDenoised,
                                        stream, dMotion, resetTemporal, blendFactor, async);
        lastDenoiseMs_ = optix_->LastDenoiseMs();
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

    if (!oidn_) return false;
    const bool ok = oidn_->Denoise(width, height, dColor, dAlbedo, dNormal, dOutDenoised, stream);
    lastDenoiseMs_ = oidn_->LastDenoiseMs();
    return ok;
}

} // namespace pbrt
