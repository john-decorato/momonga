#pragma once

#include "accel/bvh_common.cuh"
#include "accel/intersect_backend.hpp"
#include "core/device_buffer.cuh"
#include "core/transform.hpp"

#include <vector>

namespace pbrt {

struct HostTriangleMesh {
    std::vector<TriGeom> geom;
    std::vector<TriShading> shading;
    std::vector<TriVertexExtra> vertexExtra;
};

struct HostInstanceDesc {
    uint32_t blasIdx = 0u;
    Mat4f objToWorld = Mat4f::Identity();
    uint32_t materialOverride = kNoMaterialOverride;
    uint8_t visibilityMask = kVisAll;
    uint32_t objectIdOverride = 0xFFFFFFFFu;
    bool forceAlphaTest = false;
};

struct FlatMotionBuildDesc {
    const std::vector<TriGeomMotion>* triMotion = nullptr;
    const std::vector<TriNormalMotion>* triNormalMotion = nullptr;
    const std::vector<std::vector<Vec3f>>* triKeyVerts = nullptr;
    float timeStart = 0.0f;
    float timeEnd = 1.0f;
    bool allowTemporalSplits = true;
};

struct TwoLevelMotionBuildDesc {
    const std::vector<Mat4f>* instanceEndTransforms = nullptr;
    const InstanceKeyframesByTime* instanceKeyTransforms = nullptr;
    const std::vector<std::vector<TriGeomMotion>>* blasTriMotion = nullptr;
    const std::vector<std::vector<TriNormalMotion>>* blasTriNormalMotion = nullptr;
    float timeStart = 0.0f;
    float timeEnd = 1.0f;
    bool allowTemporalSplits = true;
};

struct CWBVHData {
    std::vector<CWBVHNode> nodes;
    std::vector<TriGeom> triGeom;
    std::vector<TriShading> triShading;
    std::vector<TriVertexExtra> triVertexExtra;
    std::vector<TriGeomMotion> triMotion;
    std::vector<TriNormalMotion> triNormalMotion;
    uint32_t origTriCount = 0u;
    uint32_t temporalBinCount = 1u;
    uint32_t temporalRootNodes[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    float timeStart = 0.0f;
    float timeEnd = 1.0f;
    BVHStats stats;
    Bounds3f worldBounds;
};

struct TwoLevelCWBVHData {
    std::vector<CWBVHNode> tlasNodes;
    std::vector<GpuInstance> instances;
    std::vector<CWBVHNode> blasNodes;
    std::vector<TriGeom> triGeom;
    std::vector<TriShading> triShading;
    std::vector<TriVertexExtra> triVertexExtra;
    std::vector<TriGeomMotion> triMotion;
    std::vector<TriNormalMotion> triNormalMotion;
    std::vector<Bounds3f> blasLocalBounds;
    std::vector<uint32_t> blasNodeOffsets;
    std::vector<uint32_t> blasTriOffsets;
    std::vector<uint32_t> blasSourceTriCounts;
    bool hasStaticMesh = false;
    bool hasBlasTriMotion = false;
    uint32_t userBlasCount = 0;
    uint32_t temporalBinCount = 1u;
    uint32_t temporalRootNodes[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    float timeStart = 0.0f;
    float timeEnd = 1.0f;
    BVHStats stats;
    uint32_t tlasMaxDepth = 0;
    uint32_t blasMaxDepth = 0;
    uint32_t uniqueTriCount = 0;
    uint32_t instanceCount = 0;
    Bounds3f worldBounds;
};

// Build a binary SAH BVH using Intel Embree 4 and collapse it to 8-wide quantized CWBVH8.
CWBVHData BuildCWBVH8FromEmbree(const HostTriangleMesh& mesh,
                                const std::vector<TriGeomMotion>* triMotion = nullptr);
CWBVHData BuildCWBVH8FromEmbreeMotion(const HostTriangleMesh& mesh,
                                      const FlatMotionBuildDesc& motionDesc);

// Build per-mesh BLAS CWBVH8 trees + top-level instance TLAS CWBVH8 tree.
TwoLevelCWBVHData
BuildTwoLevelCWBVH8FromEmbree(const HostTriangleMesh& staticMesh,
                              const std::vector<HostTriangleMesh>& blasMeshes,
                              const std::vector<HostInstanceDesc>& instances,
                              const std::vector<Mat4f>* instanceEndTransforms = nullptr);
TwoLevelCWBVHData BuildTwoLevelCWBVH8FromEmbreeMotion(
    const HostTriangleMesh& staticMesh, const std::vector<HostTriangleMesh>& blasMeshes,
    const std::vector<HostInstanceDesc>& instances, const TwoLevelMotionBuildDesc& motionDesc);

class CWBVHBackend final {
public:
    void BuildAndUpload(const HostTriangleMesh& mesh);
    void BuildAndUploadWithMotion(const HostTriangleMesh& mesh,
                                  const std::vector<TriGeomMotion>& triMotion);
    void BuildAndUploadWithMotionDesc(const HostTriangleMesh& mesh,
                                      const FlatMotionBuildDesc& motionDesc);
    void BuildAndUploadTwoLevel(const HostTriangleMesh& staticMesh,
                                const std::vector<HostTriangleMesh>& blasMeshes,
                                const std::vector<HostInstanceDesc>& instances);
    void BuildAndUploadTwoLevelWithMotion(const HostTriangleMesh& staticMesh,
                                          const std::vector<HostTriangleMesh>& blasMeshes,
                                          const std::vector<HostInstanceDesc>& instances,
                                          const std::vector<Mat4f>& endTransforms);
    void BuildAndUploadTwoLevelWithMotionDesc(const HostTriangleMesh& staticMesh,
                                              const std::vector<HostTriangleMesh>& blasMeshes,
                                              const std::vector<HostInstanceDesc>& instances,
                                              const TwoLevelMotionBuildDesc& motionDesc);
    void RefitFlat(const HostTriangleMesh& mesh);
    void RefitFlatDevice(cudaStream_t stream = nullptr);
    void RefitFlatGPU(const HostTriangleMesh& mesh, cudaStream_t stream = nullptr);
    void BuildFlatLBVHDevice(const TriGeom* dSrcGeom, const TriShading* dSrcShading,
                             const TriVertexExtra* dSrcExtra, uint32_t triCount,
                             cudaStream_t stream = nullptr);
    void BuildFlatLBVHGPU(const HostTriangleMesh& mesh, cudaStream_t stream = nullptr);
    void RefitTLAS(const std::vector<HostInstanceDesc>& instances);
    void UploadPrebuilt(CWBVHData&& data);
    void UploadPrebuiltTwoLevel(TwoLevelCWBVHData&& data);
    void Clear() {
        isTwoLevel_ = false;
        hostData_ = CWBVHData{};
        twoLevelHostData_ = TwoLevelCWBVHData{};
        dTlasNodes_.Free();
        dInstances_.Free();
        dNodes_.Free();
        dTriGeom_.Free();
        dTriShading_.Free();
        dTriVertexExtra_.Free();
        dTriMotion_.Free();
        dTriNormalMotion_.Free();
        dRefitParentNodes_.Free();
        dRefitChildCounts_.Free();
        dRefitArrival_.Free();
        dRefitNodeBMin_.Free();
        dRefitNodeBMax_.Free();
        dRefitSlotBMin_.Free();
        dRefitSlotBMax_.Free();
        refitLinksValid_ = false;
        stats_ = BVHStats{};
        tlasMaxDepth_ = 0;
        blasMaxDepth_ = 0;
        uniqueTriCount_ = 0;
        instanceCount_ = 0;
        worldBounds_ = Bounds3f();
        extraPrimBounds_ = Bounds3f();
        hasExtraPrimBounds_ = false;
    }

    const char* Name() const {
        return isTwoLevel_ ? "Embree-SAH 2-Level TLAS+CWBVH8 (CUDA)" : "Embree-SAH + CWBVH8 (CUDA)";
    }
    const CWBVHNode* DeviceNodes() const { return dNodes_.Data(); }
    const TriGeom* DeviceTriGeom() const { return dTriGeom_.Data(); }
    TriGeom* DeviceTriGeomMut() { return dTriGeom_.Data(); }
    const TriShading* DeviceTriShading() const { return dTriShading_.Data(); }
    TriShading* DeviceTriShadingMut() { return dTriShading_.Data(); }
    const TriVertexExtra* DeviceTriVertexExtra() const { return dTriVertexExtra_.Data(); }
    TriVertexExtra* DeviceTriVertexExtraMut() { return dTriVertexExtra_.Data(); }
    uint32_t DeviceNodeCount() const { return static_cast<uint32_t>(dNodes_.Size()); }
    uint32_t DeviceTriCount() const { return static_cast<uint32_t>(dTriGeom_.Size()); }
    BVHStats Stats() const { return stats_; }

    bool IsTwoLevel() const { return isTwoLevel_; }
    const CWBVHNode* DeviceTLASNodes() const { return dTlasNodes_.Data(); }
    const GpuInstance* DeviceInstances() const { return dInstances_.Data(); }
    const TriGeomMotion* DeviceTriMotion() const { return dTriMotion_.Data(); }
    const TriNormalMotion* DeviceTriNormalMotion() const { return dTriNormalMotion_.Data(); }
    uint32_t TemporalBinCount() const {
        return isTwoLevel_ ? twoLevelHostData_.temporalBinCount : hostData_.temporalBinCount;
    }
    const uint32_t* TemporalRootNodes() const {
        return isTwoLevel_ ? twoLevelHostData_.temporalRootNodes : hostData_.temporalRootNodes;
    }
    bool HasBlasTriMotion() const { return isTwoLevel_ && twoLevelHostData_.hasBlasTriMotion; }
    uint32_t InstanceCount() const { return instanceCount_; }
    uint32_t UniqueTriCount() const { return uniqueTriCount_; }
    uint32_t TlasMaxDepth() const { return tlasMaxDepth_; }
    uint32_t BlasMaxDepth() const { return blasMaxDepth_; }
    uint32_t MaxTraversalDepth() const {
        return isTwoLevel_ ? (tlasMaxDepth_ + blasMaxDepth_) : stats_.maxDepth;
    }
    void SetExtraPrimitiveBounds(const Bounds3f& extraBounds) {
        extraPrimBounds_ = extraBounds;
        hasExtraPrimBounds_ =
            (extraBounds.pMin.x <= extraBounds.pMax.x && extraBounds.pMin.y <= extraBounds.pMax.y &&
             extraBounds.pMin.z <= extraBounds.pMax.z);
    }
    Bounds3f WorldBounds() const {
        Bounds3f wb = worldBounds_;
        if (hasExtraPrimBounds_) {
            wb.Expand(extraPrimBounds_);
        }
        return wb;
    }

    const std::vector<TriGeom>& HostReorderedGeom() const {
        return isTwoLevel_ ? twoLevelHostData_.triGeom : hostData_.triGeom;
    }
    const std::vector<TriShading>& HostReorderedShading() const {
        return isTwoLevel_ ? twoLevelHostData_.triShading : hostData_.triShading;
    }
    const std::vector<CWBVHNode>& HostNodes() const {
        return isTwoLevel_ ? twoLevelHostData_.blasNodes : hostData_.nodes;
    }
    const CWBVHData& HostData() const { return hostData_; }
    const TwoLevelCWBVHData& TwoLevelHostData() const { return twoLevelHostData_; }

private:
    bool isTwoLevel_ = false;
    CWBVHData hostData_;
    TwoLevelCWBVHData twoLevelHostData_;
    DeviceBuffer<CWBVHNode> dTlasNodes_;
    DeviceBuffer<GpuInstance> dInstances_;
    DeviceBuffer<CWBVHNode> dNodes_;
    DeviceBuffer<TriGeom> dTriGeom_;
    DeviceBuffer<TriShading> dTriShading_;
    DeviceBuffer<TriVertexExtra> dTriVertexExtra_;
    DeviceBuffer<TriGeomMotion> dTriMotion_;
    DeviceBuffer<TriNormalMotion> dTriNormalMotion_;
    DeviceBuffer<uint32_t> dRefitParentNodes_;
    DeviceBuffer<uint32_t> dRefitChildCounts_;
    DeviceBuffer<uint32_t> dRefitArrival_;
    DeviceBuffer<float4> dRefitNodeBMin_;
    DeviceBuffer<float4> dRefitNodeBMax_;
    DeviceBuffer<float4> dRefitSlotBMin_;
    DeviceBuffer<float4> dRefitSlotBMax_;
    bool refitLinksValid_ = false;
    BVHStats stats_;
    uint32_t tlasMaxDepth_ = 0;
    uint32_t blasMaxDepth_ = 0;
    uint32_t uniqueTriCount_ = 0;
    uint32_t instanceCount_ = 0;
    Bounds3f worldBounds_;
    Bounds3f extraPrimBounds_;
    bool hasExtraPrimBounds_ = false;
};

} // namespace pbrt
