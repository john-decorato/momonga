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
    uint32_t blasIdx = 0;
    Mat4f objToWorld = Mat4f::Identity();
};

struct CWBVHData {
    std::vector<CWBVHNode> nodes;
    std::vector<TriGeom> triGeom;
    std::vector<TriShading> triShading;
    std::vector<TriVertexExtra> triVertexExtra;
    std::vector<TriGeomMotion> triMotion;
    BVHStats stats;
    Bounds3f worldBounds;
};

struct TwoLevelCWBVHData {
    std::vector<CWBVHNode> tlasNodes;
    std::vector<GpuInstance> instances;
    std::vector<GpuInstanceMotion> instanceMotion;
    std::vector<CWBVHNode> blasNodes;
    std::vector<TriGeom> triGeom;
    std::vector<TriShading> triShading;
    std::vector<TriVertexExtra> triVertexExtra;
    std::vector<Bounds3f> blasLocalBounds;
    std::vector<uint32_t> blasNodeOffsets;
    std::vector<uint32_t> blasTriOffsets;
    std::vector<uint32_t> blasSourceTriCounts;
    bool hasStaticMesh = false;
    uint32_t userBlasCount = 0;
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

// Build per-mesh BLAS CWBVH8 trees + top-level instance TLAS CWBVH8 tree.
TwoLevelCWBVHData
BuildTwoLevelCWBVH8FromEmbree(const HostTriangleMesh& staticMesh,
                              const std::vector<HostTriangleMesh>& blasMeshes,
                              const std::vector<HostInstanceDesc>& instances,
                              const std::vector<Mat4f>* instanceEndTransforms = nullptr);

class CWBVHBackend final {
public:
    void BuildAndUpload(const HostTriangleMesh& mesh);
    void BuildAndUploadWithMotion(const HostTriangleMesh& mesh,
                                  const std::vector<TriGeomMotion>& triMotion);
    void BuildAndUploadTwoLevel(const HostTriangleMesh& staticMesh,
                                const std::vector<HostTriangleMesh>& blasMeshes,
                                const std::vector<HostInstanceDesc>& instances);
    void BuildAndUploadTwoLevelWithMotion(const HostTriangleMesh& staticMesh,
                                          const std::vector<HostTriangleMesh>& blasMeshes,
                                          const std::vector<HostInstanceDesc>& instances,
                                          const std::vector<Mat4f>& endTransforms);
    void RefitFlat(const HostTriangleMesh& mesh);
    void RefitTLAS(const std::vector<HostInstanceDesc>& instances);
    void UploadPrebuilt(CWBVHData&& data);
    void UploadPrebuiltTwoLevel(TwoLevelCWBVHData&& data);
    void Clear() {
        isTwoLevel_ = false;
        hostData_ = CWBVHData{};
        twoLevelHostData_ = TwoLevelCWBVHData{};
        dTlasNodes_.Free();
        dInstances_.Free();
        dInstanceMotion_.Free();
        dNodes_.Free();
        dTriGeom_.Free();
        dTriShading_.Free();
        dTriVertexExtra_.Free();
        dTriMotion_.Free();
        stats_ = BVHStats{};
        tlasMaxDepth_ = 0;
        blasMaxDepth_ = 0;
        uniqueTriCount_ = 0;
        instanceCount_ = 0;
        worldBounds_ = Bounds3f();
    }

    const char* Name() const {
        return isTwoLevel_ ? "Embree-SAH 2-Level TLAS+CWBVH8 (CUDA)" : "Embree-SAH + CWBVH8 (CUDA)";
    }
    const CWBVHNode* DeviceNodes() const { return dNodes_.Data(); }
    const TriGeom* DeviceTriGeom() const { return dTriGeom_.Data(); }
    const TriShading* DeviceTriShading() const { return dTriShading_.Data(); }
    const TriVertexExtra* DeviceTriVertexExtra() const { return dTriVertexExtra_.Data(); }
    BVHStats Stats() const { return stats_; }

    bool IsTwoLevel() const { return isTwoLevel_; }
    const CWBVHNode* DeviceTLASNodes() const { return dTlasNodes_.Data(); }
    const GpuInstance* DeviceInstances() const { return dInstances_.Data(); }
    const GpuInstanceMotion* DeviceInstanceMotion() const { return dInstanceMotion_.Data(); }
    const TriGeomMotion* DeviceTriMotion() const { return dTriMotion_.Data(); }
    uint32_t InstanceCount() const { return instanceCount_; }
    uint32_t UniqueTriCount() const { return uniqueTriCount_; }
    uint32_t TlasMaxDepth() const { return tlasMaxDepth_; }
    uint32_t BlasMaxDepth() const { return blasMaxDepth_; }
    uint32_t MaxTraversalDepth() const {
        return isTwoLevel_ ? (tlasMaxDepth_ + blasMaxDepth_) : stats_.maxDepth;
    }
    Bounds3f WorldBounds() const { return worldBounds_; }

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
    DeviceBuffer<GpuInstanceMotion> dInstanceMotion_;
    DeviceBuffer<CWBVHNode> dNodes_;
    DeviceBuffer<TriGeom> dTriGeom_;
    DeviceBuffer<TriShading> dTriShading_;
    DeviceBuffer<TriVertexExtra> dTriVertexExtra_;
    DeviceBuffer<TriGeomMotion> dTriMotion_;
    BVHStats stats_;
    uint32_t tlasMaxDepth_ = 0;
    uint32_t blasMaxDepth_ = 0;
    uint32_t uniqueTriCount_ = 0;
    uint32_t instanceCount_ = 0;
    Bounds3f worldBounds_;
};

} // namespace pbrt
