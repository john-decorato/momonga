#pragma once

#include "accel/bvh_common.cuh"
#include "accel/intersect_backend.hpp"
#include "core/device_buffer.cuh"
#include "core/math.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace pbrt {

struct HostTriangleMesh;
struct HostInstanceDesc;
struct OptixLaunchParams;

class OptixBackend {
public:
    OptixBackend() = default;
    ~OptixBackend();

    OptixBackend(const OptixBackend&) = delete;
    OptixBackend& operator=(const OptixBackend&) = delete;

    static bool IsAvailable();
    static void* AcquireSharedOptixContext();

    bool Initialize();
    void Shutdown();
    void ClearSceneAccel();

    bool BuildFlat(const HostTriangleMesh& mesh);
    bool BuildTwoLevel(const HostTriangleMesh& staticMesh,
                       const std::vector<HostTriangleMesh>& blasMeshes,
                       const std::vector<HostInstanceDesc>& instances);
    bool RefitTLAS(const std::vector<HostInstanceDesc>& instances);

    void LaunchClosestHit(const OptixLaunchParams& params, uint32_t launchWidth,
                          cudaStream_t stream) const;
    void LaunchShadowRays(const OptixLaunchParams& params, uint32_t launchWidth,
                          cudaStream_t stream) const;

    bool IsInitialized() const { return initialized_; }
    bool IsReady() const { return initialized_ && traversable_ != 0ull; }
    bool IsTwoLevel() const { return isTwoLevel_; }
    uint32_t InstanceCount() const { return instanceCount_; }
    uint32_t UniqueTriCount() const { return uniqueTriCount_; }
    uint64_t TraversableHandle() const { return traversable_; }
    Bounds3f WorldBounds() const { return worldBounds_; }
    BVHStats Stats() const { return stats_; }

    const TriGeom* DeviceTriGeom() const { return dTriGeom_.Data(); }
    const TriShading* DeviceTriShading() const { return dTriShading_.Data(); }
    const GpuInstance* DeviceInstances() const { return dInstances_.Data(); }

private:
    struct Impl;
    Impl* impl_ = nullptr;
    bool initialized_ = false;
    bool isTwoLevel_ = false;
    uint32_t instanceCount_ = 0;
    uint32_t uniqueTriCount_ = 0;
    uint64_t traversable_ = 0ull;
    Bounds3f worldBounds_;
    BVHStats stats_{};

    DeviceBuffer<TriGeom> dTriGeom_;
    DeviceBuffer<TriShading> dTriShading_;
    DeviceBuffer<GpuInstance> dInstances_;
    mutable uint32_t ringIdx_ = 0u;
};

} // namespace pbrt
