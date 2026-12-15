#pragma once

#include "core/math.cuh"
#include "materials/material.cuh"

#include <cstdint>
#include <type_traits>
#include <vector>

namespace pbrt {

inline constexpr uint32_t kMaxProbeBounces = 16u;

enum class ProbeMaterialCategory : uint32_t {
    kNone = 0u,
    kMatte = 1u,
    kGlossy = 2u,
    kGlassMirror = 3u,
    kSpecial = 4u,
    kAreaLight = 5u,
    kAnalyticLight = 6u,
    kVolume = 7u,
};

enum class ProbeTerminatedReason : uint32_t {
    kNone = 0u,
    kMiss = 1u,
    kAreaLight = 2u,
    kAnalyticLight = 3u,
    kUnlit = 4u,
    kHoldout = 5u,
    kShadowCatcher = 6u,
    kBackfaceCulled = 7u,
    kMaxDepth = 8u,
    kRrOrBsdfTerminated = 9u,
    kVolumeTerminated = 10u,
    kInvalidRay = 11u,
    kTraceCap = 12u,
};

enum ProbeStageFlags : uint32_t {
    kProbeStageNone = 0u,
    kProbeStageMiss = 1u << 0u,
    kProbeStageAreaLight = 1u << 1u,
    kProbeStageAnalyticLight = 1u << 2u,
    kProbeStageVolumeScatter = 1u << 3u,
    kProbeStageSurfaceQueue = 1u << 4u,
    kProbeStageUnlit = 1u << 5u,
    kProbeStageHoldout = 1u << 6u,
    kProbeStageShadowCatcher = 1u << 7u,
    kProbeStageBackfaceCulled = 1u << 8u,
    kProbeStageSubsurface = 1u << 9u,
    kProbeStageInterface = 1u << 10u,
    kProbeStageInvalidRay = 1u << 11u,
};

inline constexpr const char* ProbeMaterialCategoryName(ProbeMaterialCategory c) {
    switch (c) {
    case ProbeMaterialCategory::kMatte:
        return "matte";
    case ProbeMaterialCategory::kGlossy:
        return "glossy";
    case ProbeMaterialCategory::kGlassMirror:
        return "glass_mirror";
    case ProbeMaterialCategory::kSpecial:
        return "special";
    case ProbeMaterialCategory::kAreaLight:
        return "area_light";
    case ProbeMaterialCategory::kAnalyticLight:
        return "analytic_light";
    case ProbeMaterialCategory::kVolume:
        return "volume";
    case ProbeMaterialCategory::kNone:
    default:
        return "none";
    }
}

PBRT_HD ProbeMaterialCategory ProbeCategoryFromMaterial(uint32_t matCategory) {
    switch (static_cast<MaterialCategory>(matCategory)) {
    case MaterialCategory::kMatte:
        return ProbeMaterialCategory::kMatte;
    case MaterialCategory::kGlossy:
        return ProbeMaterialCategory::kGlossy;
    case MaterialCategory::kGlassMirror:
        return ProbeMaterialCategory::kGlassMirror;
    case MaterialCategory::kSpecial:
        return ProbeMaterialCategory::kSpecial;
    default:
        return ProbeMaterialCategory::kNone;
    }
}

inline constexpr const char* ProbeTerminatedReasonName(ProbeTerminatedReason r) {
    switch (r) {
    case ProbeTerminatedReason::kMiss:
        return "miss";
    case ProbeTerminatedReason::kAreaLight:
        return "area_light";
    case ProbeTerminatedReason::kAnalyticLight:
        return "analytic_light";
    case ProbeTerminatedReason::kUnlit:
        return "unlit";
    case ProbeTerminatedReason::kHoldout:
        return "holdout";
    case ProbeTerminatedReason::kShadowCatcher:
        return "shadow_catcher";
    case ProbeTerminatedReason::kBackfaceCulled:
        return "backface_culled";
    case ProbeTerminatedReason::kMaxDepth:
        return "max_depth";
    case ProbeTerminatedReason::kRrOrBsdfTerminated:
        return "rr_or_bsdf_terminated";
    case ProbeTerminatedReason::kVolumeTerminated:
        return "volume_terminated";
    case ProbeTerminatedReason::kInvalidRay:
        return "invalid_ray";
    case ProbeTerminatedReason::kTraceCap:
        return "trace_cap";
    case ProbeTerminatedReason::kNone:
    default:
        return "none";
    }
}

struct alignas(16) GpuPixelProbeBounce {
    float rayOriginX = 0.0f;
    float rayOriginY = 0.0f;
    float rayOriginZ = 0.0f;
    float tHit = 0.0f;

    float rayDirX = 0.0f;
    float rayDirY = 0.0f;
    float rayDirZ = 0.0f;
    float bsdfPdf = 0.0f;

    float shadingNormalX = 0.0f;
    float shadingNormalY = 0.0f;
    float shadingNormalZ = 0.0f;
    int32_t recPrimId = -1;

    float geoNormalX = 0.0f;
    float geoNormalY = 0.0f;
    float geoNormalZ = 0.0f;
    int32_t recInstanceId = -1;

    float throughputR = 0.0f;
    float throughputG = 0.0f;
    float throughputB = 0.0f;
    int32_t recMaterialId = -1;

    float emissionR = 0.0f;
    float emissionG = 0.0f;
    float emissionB = 0.0f;
    uint32_t recBounce = 0u;

    float nextDirX = 0.0f;
    float nextDirY = 0.0f;
    float nextDirZ = 0.0f;
    uint32_t stageFlags = kProbeStageNone;

    uint32_t recMaterialCategory = static_cast<uint32_t>(ProbeMaterialCategory::kNone);
    uint32_t recTerminatedReason = static_cast<uint32_t>(ProbeTerminatedReason::kNone);
    uint32_t recHit = 0u;
    uint32_t recHasNonFinite = 0u;
};
static_assert(sizeof(GpuPixelProbeBounce) == 128u && alignof(GpuPixelProbeBounce) == 16u,
              "GpuPixelProbeBounce must be 128 bytes and 16-byte aligned");
static_assert(std::is_trivially_copyable_v<GpuPixelProbeBounce> &&
                  std::is_standard_layout_v<GpuPixelProbeBounce>,
              "GpuPixelProbeBounce must be trivially copyable and standard layout");

struct alignas(16) GpuProbeScratch {
    float prevAccumR = 0.0f;
    float prevAccumG = 0.0f;
    float prevAccumB = 0.0f;
    float filterWeight = 1.0f;

    uint32_t hasRay = 0u;
    uint32_t surfDepth = 0u;
    uint32_t volDepth = 0u;
    uint32_t pad0 = 0u;
};
static_assert(sizeof(GpuProbeScratch) == 32u && alignof(GpuProbeScratch) == 16u,
              "GpuProbeScratch must be 32 bytes and 16-byte aligned");
static_assert(std::is_trivially_copyable_v<GpuProbeScratch> &&
                  std::is_standard_layout_v<GpuProbeScratch>,
              "GpuProbeScratch must be trivially copyable and standard layout");

struct alignas(16) GpuProbeSavedFilmPixel {
    float accumR = 0.0f;
    float accumG = 0.0f;
    float accumB = 0.0f;
    float directR = 0.0f;

    float directG = 0.0f;
    float directB = 0.0f;
    float volumeR = 0.0f;
    float volumeG = 0.0f;

    float volumeB = 0.0f;
    float volumeScatterR = 0.0f;
    float volumeScatterG = 0.0f;
    float volumeScatterB = 0.0f;

    float albedoR = 0.0f;
    float albedoG = 0.0f;
    float albedoB = 0.0f;
    float normalX = 0.0f;

    float normalY = 0.0f;
    float normalZ = 0.0f;
    float posX = 0.0f;
    float posY = 0.0f;

    float posZ = 0.0f;
    float depthAccum = 0.0f;
    float roughAccum = 0.0f;
    float metalAccum = 0.0f;

    uint32_t objectId = 0u;
    float motionX = 0.0f;
    float motionY = 0.0f;
    uint32_t pixelSamples = 0u;

    uint32_t hitSamples = 0u;
    float filterWeightSum = 0.0f;
    float curFilterWeight = 0.0f;
    float prevAccumR = 0.0f;

    float prevAccumG = 0.0f;
    float prevAccumB = 0.0f;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
};
static_assert(sizeof(GpuProbeSavedFilmPixel) == 144u && alignof(GpuProbeSavedFilmPixel) == 16u,
              "GpuProbeSavedFilmPixel must be 144 bytes and 16-byte aligned");
static_assert(std::is_trivially_copyable_v<GpuProbeSavedFilmPixel> &&
                  std::is_standard_layout_v<GpuProbeSavedFilmPixel>,
              "GpuProbeSavedFilmPixel must be trivially copyable and standard layout");

struct PixelBounceTrace {
    uint32_t bounce = 0u;
    Point3f rayOrigin{0.0f, 0.0f, 0.0f};
    Vec3f rayDir{0.0f, 0.0f, 0.0f};
    bool hit = false;
    float tHit = 0.0f;
    int32_t primId = -1;
    int32_t instanceId = -1;
    int32_t materialId = -1;
    ProbeMaterialCategory materialCategory = ProbeMaterialCategory::kNone;
    Vec3f shadingNormal{0.0f, 0.0f, 0.0f};
    Vec3f geoNormal{0.0f, 0.0f, 0.0f};
    Vec3f throughputRGB{0.0f, 0.0f, 0.0f};
    Vec3f emissionRGB{0.0f, 0.0f, 0.0f};
    float bsdfPdf = 0.0f;
    Vec3f nextDir{0.0f, 0.0f, 0.0f};
    ProbeTerminatedReason terminatedReason = ProbeTerminatedReason::kNone;
    bool hasNonFinite = false;
};

struct PixelPathTraceResult {
    bool valid = false;
    uint32_t x = 0u;
    uint32_t y = 0u;
    uint32_t sampleIndex = 0u;
    uint32_t maxDepth = 0u;
    uint32_t maxRecordedBounces = kMaxProbeBounces;
    bool truncated = false;
    bool hasNonFinite = false;
    std::vector<PixelBounceTrace> bounces;
};

} // namespace pbrt
