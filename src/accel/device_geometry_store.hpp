#pragma once

#include "accel/bvh_common.cuh"
#include "core/device_buffer.cuh"
#include "core/transform.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace pbrt {

struct GpuCurve;
struct GpuCurveExt;
struct GpuCurveMotion;
struct GpuSpherePrim;
struct GpuAnalyticPrim;
struct GpuExtraPrimTransform;
struct GpuExtraPrimMotion;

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
    bool isStaticMesh = false;
};

struct FlatMotionBuildDesc {
    const std::vector<TriGeomMotion>* triMotion = nullptr;
    const std::vector<TriNormalMotion>* triNormalMotion = nullptr;
    const std::vector<std::vector<Point3f>>* triKeyVerts = nullptr;
    float timeStart = 0.0f;
    float timeEnd = 1.0f;
    bool allowTemporalSplits = true;
};

struct TwoLevelMotionBuildDesc {
    const InstanceKeyframesByTime* instanceKeyTransforms = nullptr;
    const std::vector<std::vector<TriGeomMotion>>* blasTriMotion = nullptr;
    const std::vector<std::vector<TriNormalMotion>>* blasTriNormalMotion = nullptr;
    float timeStart = 0.0f;
    float timeEnd = 1.0f;
    bool allowTemporalSplits = true;
};

struct ExtraPrimBuildDesc {
    const std::vector<GpuCurve>* curves = nullptr;
    const std::vector<GpuCurveExt>* curveExts = nullptr;
    const std::vector<GpuCurveMotion>* curveMotion = nullptr;
    const std::vector<GpuSpherePrim>* spheres = nullptr;
    const std::vector<GpuAnalyticPrim>* analyticPrims = nullptr;
    const std::vector<GpuExtraPrimTransform>* transforms = nullptr;
    const std::vector<GpuExtraPrimMotion>* motionTransforms = nullptr;
};

struct AccelBuildDesc {
    const HostTriangleMesh* staticMesh = nullptr;
    const std::vector<HostTriangleMesh>* blasMeshes = nullptr;
    const std::vector<HostInstanceDesc>* instances = nullptr;
    FlatMotionBuildDesc flatMotion{};
    TwoLevelMotionBuildDesc twoLevelMotion{};
    ExtraPrimBuildDesc extraPrims{};
    bool useGpuLbvh = false;
    cudaStream_t stream = nullptr;

    bool IsTwoLevel() const { return instances != nullptr && !instances->empty(); }
};

class DeviceGeometryStore {
public:
    void Clear();
    void ClearMotion();
    void ClearInstances();

    void UploadTriangles(const std::vector<TriGeom>& geom, const std::vector<TriShading>& shading,
                         const std::vector<TriVertexExtra>& vertexExtra);
    bool UploadTriShading(const std::vector<TriShading>& shading);
    void UploadMotion(const std::vector<TriGeomMotion>& triMotion,
                      const std::vector<TriNormalMotion>& triNormalMotion);
    void UploadInstances(const std::vector<GpuInstance>& instances);

    void ResizeForDeviceBuild(uint32_t triCount, bool hasShading, bool hasVertexExtra);

    void DownloadTriangles(std::vector<TriGeom>* outGeom, std::vector<TriShading>* outShading,
                           std::vector<TriVertexExtra>* outVertexExtra) const;

    const TriGeom* TriGeomData() const { return dTriGeom_.Data(); }
    TriGeom* TriGeomMut() { return dTriGeom_.Data(); }
    const TriShading* TriShadingData() const { return dTriShading_.Data(); }
    TriShading* TriShadingMut() { return dTriShading_.Data(); }
    const TriVertexExtra* TriVertexExtraData() const { return dTriVertexExtra_.Data(); }
    TriVertexExtra* TriVertexExtraMut() { return dTriVertexExtra_.Data(); }
    const GpuInstance* InstancesData() const { return dInstances_.Data(); }
    const TriGeomMotion* TriMotionData() const { return dTriMotion_.Data(); }
    const TriNormalMotion* TriNormalMotionData() const { return dTriNormalMotion_.Data(); }

    uint32_t TriCount() const { return static_cast<uint32_t>(dTriGeom_.Size()); }
    uint32_t ShadingCount() const { return static_cast<uint32_t>(dTriShading_.Size()); }
    uint32_t VertexExtraCount() const { return static_cast<uint32_t>(dTriVertexExtra_.Size()); }
    uint32_t InstanceCount() const { return static_cast<uint32_t>(dInstances_.Size()); }

private:
    DeviceBuffer<TriGeom> dTriGeom_;
    DeviceBuffer<TriShading> dTriShading_;
    DeviceBuffer<TriVertexExtra> dTriVertexExtra_;
    DeviceBuffer<GpuInstance> dInstances_;
    DeviceBuffer<TriGeomMotion> dTriMotion_;
    DeviceBuffer<TriNormalMotion> dTriNormalMotion_;
};

struct TwoLevelBlasSummary {
    uint32_t userBlasCount = 0u;
    uint32_t totalBlasSlots = 0u;
    bool hasStaticMesh = false;
    bool anyVertexExtra = false;
    bool anyBlasTriMotion = false;
    bool anyBlasNormalMotion = false;
    size_t totalUniqueTris = 0u;
    std::vector<uint8_t> blasHasTriMotion;
    std::vector<uint8_t> blasHasNormalMotion;
};

struct PackedTwoLevelMesh {
    std::vector<TriGeom> triGeom;
    std::vector<TriShading> triShading;
    std::vector<TriVertexExtra> triVertexExtra;
    std::vector<TriGeomMotion> triMotion;
    std::vector<TriNormalMotion> triNormalMotion;
    std::vector<uint8_t> sbtOffsets;
    std::vector<uint32_t> blasTriOffsets;
    std::vector<uint32_t> blasTriCounts;
    std::vector<Bounds3f> blasLocalBounds;
    std::vector<uint8_t> blasHasTriMotion;
    uint32_t userBlasCount = 0u;
    uint32_t totalBlasSlots = 0u;
    bool hasStaticMesh = false;
    bool anyVertexExtra = false;
    bool anyBlasTriMotion = false;
    bool anyBlasNormalMotion = false;
};

void NormalizeMotionTimeRange(float timeStart, float timeEnd, float* outStart, float* outEnd);
TriVertexExtra DefaultTriVertexExtra();
void CopyRowMajor3x4(const Mat4f& m, float dst[12]);
uint32_t PackGpuInstanceFlags(const HostInstanceDesc& desc);
GpuInstance BuildGpuInstance(const HostInstanceDesc& desc, uint32_t blasNodeOffset,
                             uint32_t blasTriOffset, uint32_t canonicalInstanceId);
std::vector<HostInstanceDesc>
CollectAllTwoLevelInstances(const std::vector<HostInstanceDesc>& instances, bool hasStaticMesh,
                            uint32_t userBlasCount);
AnimatedTransform BuildInstanceAnimatedTransform(const HostInstanceDesc& desc, size_t instIndex,
                                                 size_t userInstCount,
                                                 const TwoLevelMotionBuildDesc& motionDesc,
                                                 float tStart, float tEnd);
TwoLevelBlasSummary AnalyzeTwoLevelBlasInputs(const HostTriangleMesh& staticMesh,
                                              const std::vector<HostTriangleMesh>& blasMeshes,
                                              const TwoLevelMotionBuildDesc* motionDesc = nullptr);
void AppendBlasOptionalStreams(bool anyVertexExtra, bool anyTriMotion, bool anyNormalMotion,
                               size_t triCount, const std::vector<TriVertexExtra>& srcExtra,
                               const std::vector<TriGeomMotion>& srcTriMotion,
                               const std::vector<TriNormalMotion>& srcNormalMotion,
                               std::vector<TriVertexExtra>* dstExtra,
                               std::vector<TriGeomMotion>* dstTriMotion,
                               std::vector<TriNormalMotion>* dstNormalMotion);
PackedTwoLevelMesh PackTwoLevelMeshes(const HostTriangleMesh& staticMesh,
                                      const std::vector<HostTriangleMesh>& blasMeshes,
                                      const TwoLevelMotionBuildDesc* motionDesc = nullptr);
std::vector<TriShading> PackTwoLevelTriShading(const HostTriangleMesh& staticMesh,
                                               const std::vector<HostTriangleMesh>& blasMeshes);

} // namespace pbrt
