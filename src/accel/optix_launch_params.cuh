#pragma once

#include "gpu/wavefront_queues.cuh"
#include "scene/scene.hpp"

#include <cstdint>

namespace pbrt {

inline constexpr uint32_t kOptixHitSphereInst = 0xFFFFFFFEu;
inline constexpr uint32_t kOptixHitCurveInst = 0xFFFFFFFDu;
inline constexpr uint32_t kOptixHitCurveCustomInst = 0xFFFFFFFAu;
inline constexpr uint32_t kOptixHitAnalyticInst = 0xFFFFFFF9u;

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
};

} // namespace pbrt
