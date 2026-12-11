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
struct FlatMotionBuildDesc;
struct TwoLevelMotionBuildDesc;
struct OptixLaunchParams;
struct GpuCurve;
struct GpuCurveExt;
struct GpuCurveMotion;
struct GpuSpherePrim;
struct GpuAnalyticPrim;
struct GpuExtraPrimTransform;
struct GpuExtraPrimMotion;
struct Mat4f;

struct OptixExtraPrimBuildDesc {
    const std::vector<GpuCurve>* curves = nullptr;
    const std::vector<GpuCurveExt>* curveExts = nullptr;
    const std::vector<GpuCurveMotion>* curveMotion = nullptr;
    const std::vector<GpuSpherePrim>* spheres = nullptr;
    const std::vector<GpuAnalyticPrim>* analyticPrims = nullptr;
    const std::vector<GpuExtraPrimTransform>* transforms = nullptr;
    const std::vector<GpuExtraPrimMotion>* motionTransforms = nullptr;
};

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

    bool BuildFlat(const HostTriangleMesh& mesh,
                   const std::vector<TriGeomMotion>* triMotion = nullptr,
                   const std::vector<GpuCurve>* curves = nullptr,
                   const std::vector<GpuSpherePrim>* spheres = nullptr,
                   cudaStream_t stream = nullptr);
    bool BuildFlatMotion(const HostTriangleMesh& mesh, const FlatMotionBuildDesc& motionDesc,
                         const std::vector<GpuCurve>* curves = nullptr,
                         const std::vector<GpuSpherePrim>* spheres = nullptr,
                         cudaStream_t stream = nullptr,
                         const OptixExtraPrimBuildDesc* extraDesc = nullptr);
    bool BuildTwoLevel(const HostTriangleMesh& staticMesh,
                       const std::vector<HostTriangleMesh>& blasMeshes,
                       const std::vector<HostInstanceDesc>& instances,
                       const std::vector<Mat4f>* instanceEndTransforms = nullptr,
                       const std::vector<GpuCurve>* curves = nullptr,
                       const std::vector<GpuSpherePrim>* spheres = nullptr,
                       cudaStream_t stream = nullptr);
    bool BuildTwoLevelMotion(const HostTriangleMesh& staticMesh,
                             const std::vector<HostTriangleMesh>& blasMeshes,
                             const std::vector<HostInstanceDesc>& instances,
                             const TwoLevelMotionBuildDesc& motionDesc,
                             const std::vector<GpuCurve>* curves = nullptr,
                             const std::vector<GpuSpherePrim>* spheres = nullptr,
                             cudaStream_t stream = nullptr,
                             const OptixExtraPrimBuildDesc* extraDesc = nullptr);
    bool RefitFlat(const HostTriangleMesh& mesh, cudaStream_t stream = nullptr);
    bool RefitFlatDevice(const TriGeom* dTriGeom, uint32_t triCount, cudaStream_t stream = nullptr);
    bool RefitTLAS(const std::vector<HostInstanceDesc>& instances, cudaStream_t stream = nullptr);

    void LaunchClosestHit(const OptixLaunchParams& params, uint32_t launchWidth,
                          cudaStream_t stream) const;
    void LaunchShadowRays(const OptixLaunchParams& params, uint32_t launchWidth,
                          cudaStream_t stream) const;
    void LaunchSssRays(const OptixLaunchParams& params, uint32_t launchWidth,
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

    const TriGeom* DeviceTriGeom() const { return dTriGeom_.Data(); }
    TriGeom* DeviceTriGeomMut() { return dTriGeom_.Data(); }
    const TriShading* DeviceTriShading() const { return dTriShading_.Data(); }
    TriShading* DeviceTriShadingMut() { return dTriShading_.Data(); }
    const TriVertexExtra* DeviceTriVertexExtra() const { return dTriVertexExtra_.Data(); }
    TriVertexExtra* DeviceTriVertexExtraMut() { return dTriVertexExtra_.Data(); }
    const GpuInstance* DeviceInstances() const { return dInstances_.Data(); }
    const TriGeomMotion* DeviceTriMotion() const { return dTriMotion_.Data(); }
    const TriNormalMotion* DeviceTriNormalMotion() const { return dTriNormalMotion_.Data(); }
    bool HasBlasTriMotion() const { return isTwoLevel_ && hasBlasTriMotion_; }

private:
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

    DeviceBuffer<TriGeom> dTriGeom_;
    DeviceBuffer<TriShading> dTriShading_;
    DeviceBuffer<TriVertexExtra> dTriVertexExtra_;
    DeviceBuffer<GpuInstance> dInstances_;
    DeviceBuffer<TriGeomMotion> dTriMotion_;
    DeviceBuffer<TriNormalMotion> dTriNormalMotion_;
    mutable uint32_t ringIdx_ = 0u;
};

} // namespace pbrt
