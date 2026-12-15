#pragma once

#include "core/math.cuh"
#include "sampling/alias_table.cuh"

#include <cstdint>

namespace pbrt {

inline constexpr uint32_t kExitPupilZones = 64u;
inline constexpr uint32_t kLensElemFlagStop = 1u << 0u;
inline constexpr uint32_t kLensElemFlagFlat = 1u << 1u;

struct alignas(16) GpuLensElement {
    float curvatureRadiusMm;
    float thicknessMm;
    float ior;
    float semiDiameterMm;
    float abbeVd;
    uint32_t flags;
    float pad0 = 0.0f;
    float pad1 = 0.0f;

    PBRT_HD bool IsFlat() const {
        return (flags & kLensElemFlagFlat) != 0u || fabsf(curvatureRadiusMm) < 1e-4f;
    }
};
static_assert(sizeof(GpuLensElement) == 32, "GpuLensElement must be 32 bytes");
static_assert(alignof(GpuLensElement) == 16, "GpuLensElement must be 16-byte aligned");

struct alignas(16) GpuExitPupilBound {
    float minX;
    float minY;
    float maxX;
    float maxY;
};
static_assert(sizeof(GpuExitPupilBound) == 16, "GpuExitPupilBound must be 16 bytes");
static_assert(alignof(GpuExitPupilBound) == 16, "GpuExitPupilBound must be 16-byte aligned");

struct alignas(16) GpuCameraKeyframe {
    float px;
    float py;
    float pz;
    float time;
    float qx;
    float qy;
    float qz;
    float qw;
};
static_assert(sizeof(GpuCameraKeyframe) == 32, "GpuCameraKeyframe must be 32 bytes");
static_assert(alignof(GpuCameraKeyframe) == 16, "GpuCameraKeyframe must be 16-byte aligned");

struct alignas(16) GpuCameraResources {
    const GpuLensElement* lensElements = nullptr;
    const GpuExitPupilBound* exitPupils = nullptr;
    const AliasEntry* bokehAlias = nullptr;
    const float* bokehMask = nullptr;
    const GpuCameraKeyframe* camKeys = nullptr;
    uint32_t lensElementCount = 0u;
    uint32_t exitPupilZones = 0u;
    uint32_t bokehW = 0u;
    uint32_t bokehH = 0u;
    uint32_t camKeyCount = 0u;
    float lensFilmZMm = 0.0f;
    float lensTotalLenMm = 0.0f;
    float lensStopSemiDiamMm = 0.0f;
    float lensEffFocalMm = 0.0f;
    float exitPupilDiagMm = 0.0f;
    float exitPupilArea0 = 0.0f;
    float pad0 = 0.0f;
    float pad1 = 0.0f;
    float pad2 = 0.0f;
};
static_assert(sizeof(GpuCameraResources) == 96, "GpuCameraResources must be 96 bytes");
static_assert(alignof(GpuCameraResources) == 16, "GpuCameraResources must be 16-byte aligned");

} // namespace pbrt
