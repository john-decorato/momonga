#pragma once

#include "accel/bvh_common.cuh"
#include "accel/device_geometry_store.hpp"
#include "accel/intersect_backend.hpp"
#include "core/device_buffer.cuh"
#include "core/math.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <vector>

struct OptixDeviceContext_t;

namespace pbrt {

using SharedOptixContext = std::shared_ptr<OptixDeviceContext_t>;

struct OptixLaunchParams;

class OptixBackend {
public:
    OptixBackend() = default;
    ~OptixBackend();

    OptixBackend(const OptixBackend&) = delete;
    OptixBackend& operator=(const OptixBackend&) = delete;

    static bool IsAvailable();
    static SharedOptixContext AcquireSharedOptixContext();
    SharedOptixContext SharedContext() const;

    bool Initialize();
    void Shutdown();
    void ClearSceneAccel();

    bool Build(const AccelBuildDesc& desc);
    bool RefitFlat(const HostTriangleMesh& mesh, cudaStream_t stream = nullptr);
    bool RefitFlatDevice(const TriGeom* dTriGeom, uint32_t triCount, cudaStream_t stream = nullptr);
    bool RefitTLAS(const std::vector<HostInstanceDesc>& instances, cudaStream_t stream = nullptr);
    bool SyncTriShading(const HostTriangleMesh& staticMesh,
                        const std::vector<HostTriangleMesh>& blasMeshes);
    bool UploadTriShadingDirect(const std::vector<TriShading>& shading);

    void LaunchClosestHit(const OptixLaunchParams& params, uint32_t launchWidth,
                          cudaStream_t stream) const;
    void LaunchShadowRays(const OptixLaunchParams& params, uint32_t launchWidth,
                          cudaStream_t stream) const;
    void LaunchSssRays(const OptixLaunchParams& params, uint32_t launchWidth,
                       cudaStream_t stream) const;
    void LaunchPhotonRays(const OptixLaunchParams& params, uint32_t launchWidth,
                          cudaStream_t stream) const;

    bool IsInitialized() const { return initialized_; }
    bool IsReady() const { return initialized_ && traversable_ != 0ull; }
    bool IsTwoLevel() const { return isTwoLevel_; }
    bool HasHwExtraPrims() const { return hasHwExtraPrims_; }
    uint32_t InstanceCount() const { return instanceCount_; }
    uint32_t UniqueTriCount() const { return uniqueTriCount_; }
    uint64_t TraversableHandle() const { return traversable_; }
    Bounds3f WorldBounds() const { return worldBounds_; }
    void SetWorldBounds(const Bounds3f& wb) { worldBounds_ = wb; }
    BVHStats Stats() const { return stats_; }

    const DeviceGeometryStore& Geometry() const { return geomStore_; }
    const TriGeom* DeviceTriGeom() const { return geomStore_.TriGeomData(); }
    TriGeom* DeviceTriGeomMut() { return geomStore_.TriGeomMut(); }
    const TriShading* DeviceTriShading() const { return geomStore_.TriShadingData(); }
    TriShading* DeviceTriShadingMut() { return geomStore_.TriShadingMut(); }
    const TriVertexExtra* DeviceTriVertexExtra() const { return geomStore_.TriVertexExtraData(); }
    TriVertexExtra* DeviceTriVertexExtraMut() { return geomStore_.TriVertexExtraMut(); }
    const GpuInstance* DeviceInstances() const { return geomStore_.InstancesData(); }
    const TriGeomMotion* DeviceTriMotion() const { return geomStore_.TriMotionData(); }
    const TriNormalMotion* DeviceTriNormalMotion() const {
        return geomStore_.TriNormalMotionData();
    }
    bool HasBlasTriMotion() const { return isTwoLevel_ && hasBlasTriMotion_; }

private:
    bool BuildFlat(const AccelBuildDesc& desc);
    bool BuildTwoLevel(const AccelBuildDesc& desc);

    struct Impl;
    Impl* impl_ = nullptr;
    bool initialized_ = false;
    bool isTwoLevel_ = false;
    bool hasHwExtraPrims_ = false;
    bool hasBlasTriMotion_ = false;
    uint32_t instanceCount_ = 0;
    uint32_t uniqueTriCount_ = 0;
    uint64_t traversable_ = 0ull;
    Bounds3f worldBounds_;
    BVHStats stats_{};

    DeviceGeometryStore geomStore_;
    mutable uint32_t ringIdx_ = 0u;
};

} // namespace pbrt
