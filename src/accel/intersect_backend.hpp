#pragma once

#include "accel/bvh_common.cuh"

#include <cstdint>
#include <string>

namespace pbrt {

enum class RayTraceBackend : int {
    kAuto = 0,
    kOptiX = 1,
    kCWBVH8 = 2,
};

inline RayTraceBackend ParseBackendName(const std::string& name) {
    if (name == "optix" || name == "OptiX") return RayTraceBackend::kOptiX;
    if (name == "cwbvh" || name == "cwbvh8" || name == "CWBVH8") return RayTraceBackend::kCWBVH8;
    return RayTraceBackend::kAuto;
}

inline const char* BackendToName(RayTraceBackend b) {
    switch (b) {
    case RayTraceBackend::kOptiX:
        return "OptiX";
    case RayTraceBackend::kCWBVH8:
        return "CWBVH8";
    default:
        return "Auto";
    }
}

struct BVHStats {
    uint32_t nodeCount = 0;
    uint32_t triCount = 0;
    uint32_t leafCount = 0;
    uint32_t maxDepth = 0;
    double buildTimeMs = 0.0;
};

// Abstract host interface for ray-intersection backends (CWBVH8, future OptiX/Embree-CPU)
class IntersectBackend {
public:
    virtual ~IntersectBackend() = default;
    virtual const char* Name() const = 0;
    virtual const CWBVHNode* DeviceNodes() const = 0;
    virtual const TriGeom* DeviceTriGeom() const = 0;
    virtual const TriShading* DeviceTriShading() const = 0;
    virtual BVHStats Stats() const = 0;
};

} // namespace pbrt
