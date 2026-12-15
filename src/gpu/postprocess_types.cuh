#pragma once

#include "color/color_spaces.cuh"
#include "core/math.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace pbrt {

enum class TonemapMode : int {
    kACES = 0,
    kReinhard = 1,
    kLinearClamp = 2,
    kAgX = 3,
    kPBRNeutral = 4,
};

enum class AOVViewMode : int {
    kBeauty = 0,
    kDenoised = 1,
    kAlbedo = 2,
    kNormal = 3,
    kDepth = 4,
    kWorldPos = 5,
    kRoughness = 6,
    kMetallic = 7,
    kObjectId = 8,
    kDirect = 9,
    kIndirect = 10,
    kMotionVec = 11,
    kSampleCount = 12,
    kAdaptiveError = 13,
    kVolume = 14,
    kVolumeScatter = 15,
    kAlpha = 16,
    kShadowCatcher = 17,
};

inline constexpr uint32_t kMaxBloomMips = 8u;

struct BloomMipLevel {
    float* data = nullptr;
    uint32_t width = 0u;
    uint32_t height = 0u;
};

struct GpuColorLut3D {
    cudaTextureObject_t texObj = 0;
    uint32_t size = 0u;
    float domainMin = 0.0f;
    float domainMax = 1.0f;
    LutShaperMode shaperMode = LutShaperMode::kLinear;
    LutStage stage = LutStage::kNone;
    float intensity = 1.0f;
};

struct GpuPostProcessParams {
    TonemapMode tonemap = TonemapMode::kACES;
    AOVViewMode aovMode = AOVViewMode::kBeauty;
    ColorSpace outputColorSpace = ColorSpace::kLinearSRGB;
    AgXLook agxLook = AgXLook::kNone;
    float exposure = 0.0f;
    float bloomStrength = 0.0f;
    bool hasDenoised = false;
    bool preserveEmptyPixels = false;
    bool transparentBackground = false;
    bool hasColorGrade = false;
    bool applyWhiteBalance = false;
    Mat3f whiteBalanceMat = IdentityMat3f();
    Mat3f srgbToOutputMat = IdentityMat3f();
    float contrast = 1.0f;
    float saturation = 1.0f;
    Vec3f lift{0.0f, 0.0f, 0.0f};
    Vec3f gamma{1.0f, 1.0f, 1.0f};
    Vec3f gain{1.0f, 1.0f, 1.0f};
    float hueShiftDeg = 0.0f;
    GpuColorLut3D lut{};
};

} // namespace pbrt
