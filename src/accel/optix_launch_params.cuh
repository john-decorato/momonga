#pragma once

#include "gpu/sppm.cuh"
#include "gpu/wavefront_queues.cuh"
#include "scene/device_scene_view.cuh"

#include <cstdint>

namespace pbrt {

inline constexpr uint32_t kOptixHitSphereInst = kHitInstSphere;
inline constexpr uint32_t kOptixHitCurveInst = kHitInstCurve;
inline constexpr uint32_t kOptixHitCurveCustomInst = kHitInstCurveCustom;
inline constexpr uint32_t kOptixHitAnalyticInst = kHitInstAnalytic;

enum OptixRayType : uint32_t {
    kOptixRayClosest = 0u,
    kOptixRayShadow = 1u,
    kOptixRaySss = 2u,
    kOptixRayTypeCount = 3u,
};

enum OptixMissIndex : uint32_t {
    kOptixMissClosest = 0u,
    kOptixMissShadow = 1u,
    kOptixMissCount = 2u,
};

enum OptixHitgroupSbtOffset : uint8_t {
    kSbtTriOpaque = 0u,
    kSbtTriAlpha = 3u,
    kSbtTriAlphaForced = 6u,
    kSbtSphere = 9u,
    kSbtCurveBuiltin = 12u,
    kSbtCurveCustom = 15u,
    kSbtAnalytic = 18u,
    kSbtHitgroupCount = 21u,
};
static_assert(static_cast<uint32_t>(kSbtTriAlpha) + static_cast<uint32_t>(kOptixRayTypeCount) ==
                  static_cast<uint32_t>(kSbtTriAlphaForced),
              "Forced-alpha per-triangle sbtIndexOffset=1 must land on kSbtTriAlphaForced");

struct OptixLaunchParams {
    unsigned long long traversable = 0ull;
    DeviceSceneView scene{};
    RayQueue::View rays{};
    SssRayQueue::View sssRays{};
    const uint32_t* sortedRayIdx = nullptr;
    uint32_t depth = 0u;
    uint32_t sampleIdx = 0u;
    uint32_t twoLevel = 0u;
    uint32_t hasHwExtraPrims = 0u;
    MissQueue::View missQ{};
    HitAreaLightQueue::View lightQ{};
    MaterialEvalQueue::View matteQ{};
    MaterialEvalQueue::View glossyQ{};
    MaterialEvalQueue::View glassMirrorQ{};
    MaterialEvalQueue::View specialMatQ{};
    SubsurfaceWalkQueue::View sssWalkQ{};
    MediumRayQueue::View mediumQ{};
    ShadowRayQueue::View shadowQ{};
    FilmBuffer::View film{};
    unsigned long long* totalRays = nullptr;
    uint8_t* restirOccluded = nullptr;
    SppmPhotonQueue::View sppmPhotons{};
    SppmPhotonHit* sppmPhotonHits = nullptr;
};

} // namespace pbrt
