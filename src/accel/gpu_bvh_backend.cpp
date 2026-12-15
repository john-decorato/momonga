#include "accel/embree_bvh_builder.hpp"

#include "accel/gpu_bvh.cuh"
#include "core/cuda_check.cuh"
#include "core/device_buffer.cuh"

#include <algorithm>
#include <chrono>
#include <cstdint>

namespace pbrt {

bool CWBVHBackend::Build(const AccelBuildDesc& desc) {
    if (!desc.IsTwoLevel() && desc.useGpuLbvh && desc.staticMesh != nullptr &&
        !desc.staticMesh->geom.empty()) {
        const bool hasFlatMotion =
            (desc.flatMotion.triMotion != nullptr && !desc.flatMotion.triMotion->empty()) ||
            (desc.flatMotion.triNormalMotion != nullptr &&
             !desc.flatMotion.triNormalMotion->empty()) ||
            (desc.flatMotion.triKeyVerts != nullptr && desc.flatMotion.triKeyVerts->size() >= 2u);
        if (!hasFlatMotion) {
            return BuildFlatLBVHGPU(*desc.staticMesh, desc.stream);
        }
    }
    return BuildEmbree(desc);
}

bool CWBVHBackend::RefitFlatDevice(cudaStream_t stream) {
    const uint32_t nodeCount = static_cast<uint32_t>(dNodes_.Size());
    if (isTwoLevel_ || nodeCount == 0u || geomStore_.TriCount() == 0u) return false;

    if (!refitLinksValid_ || dRefitParentNodes_.Size() < nodeCount) {
        dRefitParentNodes_.Resize(nodeCount);
        dRefitChildCounts_.Resize(nodeCount);
        dRefitArrival_.Resize(nodeCount);
        dRefitNodeBMin_.Resize(nodeCount);
        dRefitNodeBMax_.Resize(nodeCount);
        dRefitSlotBMin_.Resize(static_cast<size_t>(nodeCount) * 8u);
        dRefitSlotBMax_.Resize(static_cast<size_t>(nodeCount) * 8u);
        BuildCWBVHParentLinksGPU(dNodes_.Data(), nodeCount, dRefitParentNodes_.Data(),
                                 dRefitChildCounts_.Data(), stream);
        refitLinksValid_ = true;
    }

    Bounds3f wb;
    RefitCWBVHFlatDeviceGPU(dNodes_.Data(), nodeCount, geomStore_.TriGeomData(),
                            dRefitParentNodes_.Data(), dRefitChildCounts_.Data(),
                            dRefitArrival_.Data(), dRefitNodeBMin_.Data(), dRefitNodeBMax_.Data(),
                            dRefitSlotBMin_.Data(), dRefitSlotBMax_.Data(), &wb, stream);
    worldBounds_ = wb;
    temporalBinCount_ = 1u;
    for (uint32_t& r : temporalRootNodes_) {
        r = 0u;
    }
    hostData_.triMotion.clear();
    hostData_.triNormalMotion.clear();
    geomStore_.ClearMotion();
    MarkHostMirrorStale();
    return true;
}

bool CWBVHBackend::RefitFlatGPU(const HostTriangleMesh& mesh, cudaStream_t stream) {
    const uint32_t nodeCount = static_cast<uint32_t>(dNodes_.Size());
    const uint32_t dstTriCount = geomStore_.TriCount();
    if (isTwoLevel_ || nodeCount == 0u || dstTriCount == 0u || mesh.geom.empty()) return false;
    if (uniqueTriCount_ > 0u && mesh.geom.size() != uniqueTriCount_) return false;

    DeviceBuffer<TriGeom> dSrcGeom;
    DeviceBuffer<TriShading> dSrcShading;
    DeviceBuffer<TriVertexExtra> dSrcExtra;
    dSrcGeom.Upload(mesh.geom);
    if (mesh.shading.size() == mesh.geom.size()) {
        dSrcShading.Upload(mesh.shading);
    }
    const bool hasExtra = (geomStore_.VertexExtraCount() == dstTriCount &&
                           mesh.vertexExtra.size() == mesh.geom.size());
    if (hasExtra) {
        dSrcExtra.Upload(mesh.vertexExtra);
    }

    ScatterReorderedTrianglesGPU(
        dSrcGeom.Data(), dSrcShading.Data(), hasExtra ? dSrcExtra.Data() : nullptr,
        static_cast<uint32_t>(mesh.geom.size()), geomStore_.TriGeomMut(),
        geomStore_.TriShadingMut(), hasExtra ? geomStore_.TriVertexExtraMut() : nullptr,
        dstTriCount, stream);

    return RefitFlatDevice(stream);
}

bool CWBVHBackend::BuildFlatLBVHDevice(const TriGeom* dSrcGeom, const TriShading* dSrcShading,
                                       const TriVertexExtra* dSrcExtra, uint32_t triCount,
                                       cudaStream_t stream) {
    Clear();
    if (dSrcGeom == nullptr || triCount == 0u) return false;

    auto t0 = std::chrono::high_resolution_clock::now();
    const uint32_t maxNodes = std::max<uint32_t>(1u, triCount);
    DeviceBuffer<CWBVHNode> dScratchNodes(maxNodes);
    geomStore_.ResizeForDeviceBuild(triCount, dSrcShading != nullptr, dSrcExtra != nullptr);

    GpuCWBVHBuildResult res = BuildCWBVH8LBVHDeviceGPU(
        dSrcGeom, dSrcShading, dSrcExtra, triCount, dScratchNodes.Data(), geomStore_.TriGeomMut(),
        dSrcShading != nullptr ? geomStore_.TriShadingMut() : nullptr,
        dSrcExtra != nullptr ? geomStore_.TriVertexExtraMut() : nullptr, stream);
    dNodes_.Resize(res.nodeCount);
    if (res.nodeCount > 0u) {
        const size_t nodeBytes = static_cast<size_t>(res.nodeCount) * sizeof(CWBVHNode);
        CUDA_CHECK(cudaMemcpyAsync(dNodes_.Data(), dScratchNodes.Data(), nodeBytes,
                                   cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    isTwoLevel_ = false;
    hostMirrorState_ = HostMirrorState::kDeviceOnly;
    refitLinksValid_ = false;
    stats_.nodeCount = res.nodeCount;
    stats_.triCount = res.triCount;
    stats_.leafCount = res.leafCount;
    stats_.maxDepth = res.maxDepth;
    stats_.buildTimeMs = std::chrono::duration<float, std::milli>(t1 - t0).count();
    temporalBinCount_ = 1u;
    for (uint32_t& r : temporalRootNodes_) {
        r = 0u;
    }
    tlasMaxDepth_ = 0u;
    blasMaxDepth_ = res.maxDepth;
    uniqueTriCount_ = triCount;
    instanceCount_ = 0u;
    worldBounds_ = res.worldBounds;
    return res.nodeCount > 0u && res.triCount == triCount;
}

bool CWBVHBackend::BuildFlatLBVHGPU(const HostTriangleMesh& mesh, cudaStream_t stream) {
    if (mesh.geom.empty()) {
        Clear();
        return false;
    }
    DeviceBuffer<TriGeom> dSrcGeom;
    DeviceBuffer<TriShading> dSrcShading;
    DeviceBuffer<TriVertexExtra> dSrcExtra;
    dSrcGeom.Upload(mesh.geom);
    const bool hasShading = (mesh.shading.size() == mesh.geom.size());
    if (hasShading) {
        dSrcShading.Upload(mesh.shading);
    }
    const bool hasExtra =
        (!mesh.vertexExtra.empty() && mesh.vertexExtra.size() == mesh.geom.size());
    if (hasExtra) {
        dSrcExtra.Upload(mesh.vertexExtra);
    }
    return BuildFlatLBVHDevice(dSrcGeom.Data(), hasShading ? dSrcShading.Data() : nullptr,
                               hasExtra ? dSrcExtra.Data() : nullptr,
                               static_cast<uint32_t>(mesh.geom.size()), stream);
}

} // namespace pbrt
