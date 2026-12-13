#pragma once

#include "accel/bvh_common.cuh"
#include "accel/device_geometry_store.hpp"
#include "accel/intersect_backend.hpp"
#include "core/device_buffer.cuh"
#include "core/transform.hpp"

#include <vector>

namespace pbrt {

enum class HostMirrorState : uint8_t {
    kSynced = 0,
    kStale = 1,
    kDeviceOnly = 2,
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
CWBVHData BuildCWBVH8FromEmbreeMotion(const HostTriangleMesh& mesh,
                                      const FlatMotionBuildDesc& motionDesc = {});

// Build per-mesh BLAS CWBVH8 trees + top-level instance TLAS CWBVH8 tree.
TwoLevelCWBVHData BuildTwoLevelCWBVH8FromEmbreeMotion(
    const HostTriangleMesh& staticMesh, const std::vector<HostTriangleMesh>& blasMeshes,
    const std::vector<HostInstanceDesc>& instances, const TwoLevelMotionBuildDesc& motionDesc = {});

class CWBVHBackend final {
public:
    bool Build(const AccelBuildDesc& desc);
    bool RefitFlat(const HostTriangleMesh& mesh);
    bool RefitFlatDevice(cudaStream_t stream = nullptr);
    bool RefitFlatGPU(const HostTriangleMesh& mesh, cudaStream_t stream = nullptr);
    bool BuildFlatLBVHDevice(const TriGeom* dSrcGeom, const TriShading* dSrcShading,
                             const TriVertexExtra* dSrcExtra, uint32_t triCount,
                             cudaStream_t stream = nullptr);
    bool BuildFlatLBVHGPU(const HostTriangleMesh& mesh, cudaStream_t stream = nullptr);
    bool RefitTLAS(const std::vector<HostInstanceDesc>& instances);
    bool SyncTriShading(const HostTriangleMesh& staticMesh,
                        const std::vector<HostTriangleMesh>& blasMeshes);
    bool SyncHostMirrorsFromDevice(cudaStream_t stream = nullptr);
    void UploadPrebuilt(CWBVHData&& data);
    void UploadPrebuiltTwoLevel(TwoLevelCWBVHData&& data);
    void Clear() {
        isTwoLevel_ = false;
        hostMirrorState_ = HostMirrorState::kSynced;
        hostData_ = CWBVHData{};
        twoLevelHostData_ = TwoLevelCWBVHData{};
        dTlasNodes_.Free();
        dNodes_.Free();
        geomStore_.Clear();
        dRefitParentNodes_.Free();
        dRefitChildCounts_.Free();
        dRefitArrival_.Free();
        dRefitNodeBMin_.Free();
        dRefitNodeBMax_.Free();
        dRefitSlotBMin_.Free();
        dRefitSlotBMax_.Free();
        refitLinksValid_ = false;
        stats_ = BVHStats{};
        temporalBinCount_ = 1u;
        for (uint32_t& r : temporalRootNodes_) {
            r = 0u;
        }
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
    HostMirrorState MirrorState() const { return hostMirrorState_; }
    bool HasValidHostMirror() const { return hostMirrorState_ == HostMirrorState::kSynced; }
    const DeviceGeometryStore& Geometry() const { return geomStore_; }
    const CWBVHNode* DeviceNodes() const { return dNodes_.Data(); }
    const TriGeom* DeviceTriGeom() const { return geomStore_.TriGeomData(); }
    TriGeom* DeviceTriGeomMut() {
        MarkHostMirrorStale();
        return geomStore_.TriGeomMut();
    }
    const TriShading* DeviceTriShading() const { return geomStore_.TriShadingData(); }
    TriShading* DeviceTriShadingMut() {
        MarkHostMirrorStale();
        return geomStore_.TriShadingMut();
    }
    const TriVertexExtra* DeviceTriVertexExtra() const { return geomStore_.TriVertexExtraData(); }
    TriVertexExtra* DeviceTriVertexExtraMut() {
        MarkHostMirrorStale();
        return geomStore_.TriVertexExtraMut();
    }
    uint32_t DeviceNodeCount() const { return static_cast<uint32_t>(dNodes_.Size()); }
    uint32_t DeviceTriCount() const { return geomStore_.TriCount(); }
    BVHStats Stats() const { return stats_; }

    bool IsTwoLevel() const { return isTwoLevel_; }
    const CWBVHNode* DeviceTLASNodes() const { return dTlasNodes_.Data(); }
    const GpuInstance* DeviceInstances() const { return geomStore_.InstancesData(); }
    const TriGeomMotion* DeviceTriMotion() const { return geomStore_.TriMotionData(); }
    const TriNormalMotion* DeviceTriNormalMotion() const {
        return geomStore_.TriNormalMotionData();
    }
    uint32_t TemporalBinCount() const { return temporalBinCount_; }
    const uint32_t* TemporalRootNodes() const { return temporalRootNodes_; }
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

    const CWBVHData* TryHostData() const {
        return (!isTwoLevel_ && HasValidHostMirror()) ? &hostData_ : nullptr;
    }
    const TwoLevelCWBVHData* TryTwoLevelHostData() const {
        return (isTwoLevel_ && HasValidHostMirror()) ? &twoLevelHostData_ : nullptr;
    }
    const std::vector<TriGeom>& HostReorderedGeom() const {
        static const std::vector<TriGeom> kEmpty;
        if (!HasValidHostMirror()) return kEmpty;
        return isTwoLevel_ ? twoLevelHostData_.triGeom : hostData_.triGeom;
    }
    const std::vector<TriShading>& HostReorderedShading() const {
        static const std::vector<TriShading> kEmpty;
        if (!HasValidHostMirror()) return kEmpty;
        return isTwoLevel_ ? twoLevelHostData_.triShading : hostData_.triShading;
    }
    const std::vector<CWBVHNode>& HostNodes() const {
        static const std::vector<CWBVHNode> kEmpty;
        if (!HasValidHostMirror()) return kEmpty;
        return isTwoLevel_ ? twoLevelHostData_.blasNodes : hostData_.nodes;
    }
    const CWBVHData& HostData() const {
        static const CWBVHData kEmpty{};
        if (isTwoLevel_ || !HasValidHostMirror()) return kEmpty;
        return hostData_;
    }
    const TwoLevelCWBVHData& TwoLevelHostData() const {
        static const TwoLevelCWBVHData kEmpty{};
        if (!isTwoLevel_ || !HasValidHostMirror()) return kEmpty;
        return twoLevelHostData_;
    }

private:
    bool BuildEmbree(const AccelBuildDesc& desc);
    void MarkHostMirrorStale() {
        if (hostMirrorState_ == HostMirrorState::kSynced) {
            hostMirrorState_ = HostMirrorState::kStale;
        }
    }

    bool isTwoLevel_ = false;
    HostMirrorState hostMirrorState_ = HostMirrorState::kSynced;
    CWBVHData hostData_;
    TwoLevelCWBVHData twoLevelHostData_;
    DeviceBuffer<CWBVHNode> dTlasNodes_;
    DeviceBuffer<CWBVHNode> dNodes_;
    DeviceGeometryStore geomStore_;
    DeviceBuffer<uint32_t> dRefitParentNodes_;
    DeviceBuffer<uint32_t> dRefitChildCounts_;
    DeviceBuffer<uint32_t> dRefitArrival_;
    DeviceBuffer<float4> dRefitNodeBMin_;
    DeviceBuffer<float4> dRefitNodeBMax_;
    DeviceBuffer<float4> dRefitSlotBMin_;
    DeviceBuffer<float4> dRefitSlotBMax_;
    bool refitLinksValid_ = false;
    BVHStats stats_;
    uint32_t temporalBinCount_ = 1u;
    uint32_t temporalRootNodes_[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint32_t tlasMaxDepth_ = 0;
    uint32_t blasMaxDepth_ = 0;
    uint32_t uniqueTriCount_ = 0;
    uint32_t instanceCount_ = 0;
    Bounds3f worldBounds_;
    Bounds3f extraPrimBounds_;
    bool hasExtraPrimBounds_ = false;
};

} // namespace pbrt
