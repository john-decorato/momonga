#include "accel/device_geometry_store.hpp"

#include <algorithm>

namespace pbrt {

void DeviceGeometryStore::Clear() {
    dTriGeom_.Free();
    dTriShading_.Free();
    dTriVertexExtra_.Free();
    dInstances_.Free();
    dTriMotion_.Free();
    dTriNormalMotion_.Free();
}

void DeviceGeometryStore::ClearMotion() {
    dTriMotion_.Free();
    dTriNormalMotion_.Free();
}

void DeviceGeometryStore::ClearInstances() {
    dInstances_.Free();
}

void DeviceGeometryStore::UploadTriangles(const std::vector<TriGeom>& geom,
                                          const std::vector<TriShading>& shading,
                                          const std::vector<TriVertexExtra>& vertexExtra) {
    if (!geom.empty()) {
        dTriGeom_.Upload(geom);
    } else {
        dTriGeom_.Free();
    }
    if (!shading.empty()) {
        dTriShading_.Upload(shading);
    } else {
        dTriShading_.Free();
    }
    if (!vertexExtra.empty() && vertexExtra.size() == geom.size()) {
        dTriVertexExtra_.Upload(vertexExtra);
    } else {
        dTriVertexExtra_.Free();
    }
}

bool DeviceGeometryStore::UploadTriShading(const std::vector<TriShading>& shading) {
    if (shading.empty() || shading.size() != dTriShading_.Size()) {
        return false;
    }
    dTriShading_.Upload(shading);
    return true;
}

void DeviceGeometryStore::UploadMotion(const std::vector<TriGeomMotion>& triMotion,
                                       const std::vector<TriNormalMotion>& triNormalMotion) {
    if (!triMotion.empty()) {
        dTriMotion_.Upload(triMotion);
    } else {
        dTriMotion_.Free();
    }
    if (!triNormalMotion.empty()) {
        dTriNormalMotion_.Upload(triNormalMotion);
    } else {
        dTriNormalMotion_.Free();
    }
}

void DeviceGeometryStore::UploadInstances(const std::vector<GpuInstance>& instances) {
    if (!instances.empty()) {
        dInstances_.Upload(instances);
    } else {
        dInstances_.Free();
    }
}

void DeviceGeometryStore::ResizeForDeviceBuild(uint32_t triCount, bool hasShading,
                                               bool hasVertexExtra) {
    dInstances_.Free();
    dTriMotion_.Free();
    dTriNormalMotion_.Free();
    if (triCount == 0u) {
        dTriGeom_.Free();
        dTriShading_.Free();
        dTriVertexExtra_.Free();
        return;
    }
    dTriGeom_.Resize(triCount);
    if (hasShading) {
        dTriShading_.Resize(triCount);
    } else {
        dTriShading_.Free();
    }
    if (hasVertexExtra) {
        dTriVertexExtra_.Resize(triCount);
    } else {
        dTriVertexExtra_.Free();
    }
}

void DeviceGeometryStore::DownloadTriangles(std::vector<TriGeom>* outGeom,
                                            std::vector<TriShading>* outShading,
                                            std::vector<TriVertexExtra>* outVertexExtra) const {
    if (outGeom != nullptr) {
        outGeom->resize(dTriGeom_.Size());
        if (!outGeom->empty()) {
            dTriGeom_.Download(outGeom->data(), outGeom->size());
        }
    }
    if (outShading != nullptr) {
        outShading->resize(dTriShading_.Size());
        if (!outShading->empty()) {
            dTriShading_.Download(outShading->data(), outShading->size());
        }
    }
    if (outVertexExtra != nullptr) {
        outVertexExtra->resize(dTriVertexExtra_.Size());
        if (!outVertexExtra->empty()) {
            dTriVertexExtra_.Download(outVertexExtra->data(), outVertexExtra->size());
        }
    }
}

void NormalizeMotionTimeRange(float timeStart, float timeEnd, float* outStart, float* outEnd) {
    if (timeEnd <= timeStart) {
        *outStart = 0.0f;
        *outEnd = 1.0f;
    } else {
        *outStart = timeStart;
        *outEnd = timeEnd;
    }
}

TriVertexExtra DefaultTriVertexExtra() {
    TriVertexExtra def{};
    def.vcol0 = 0xFFFFFFFFu;
    def.vcol1 = 0xFFFFFFFFu;
    def.vcol2 = 0xFFFFFFFFu;
    return def;
}

void CopyRowMajor3x4(const Mat4f& m, float dst[12]) {
    Affine3x4::FromMat4f(m).CopyTo(dst);
}

uint32_t PackGpuInstanceFlags(const HostInstanceDesc& desc) {
    uint32_t flags =
        (desc.objToWorld.Determinant3x3() < 0.0f) ? kInstFlagFlipWinding : kInstFlagNone;
    if (desc.materialOverride != kNoMaterialOverride) {
        flags |= kInstFlagHasMatOverride;
    }
    if (desc.forceAlphaTest) {
        flags |= kInstFlagForceAlphaTest;
    }
    if (desc.visibilityMask != kVisAll) {
        flags |= PackInstanceVisMask(desc.visibilityMask);
    }
    if (desc.isStaticMesh) {
        flags |= kInstFlagStaticMesh;
    }
    return flags;
}

GpuInstance BuildGpuInstance(const HostInstanceDesc& desc, uint32_t blasNodeOffset,
                             uint32_t blasTriOffset, uint32_t canonicalInstanceId) {
    GpuInstance gi{};
    Mat4f inv = desc.objToWorld.Inverse();
    CopyRowMajor3x4(inv, gi.worldToObj);
    CopyRowMajor3x4(desc.objToWorld, gi.objToWorld);
    gi.blasNodeOffset = blasNodeOffset;
    gi.blasTriOffset = blasTriOffset;
    gi.flags = PackGpuInstanceFlags(desc);
    gi.instanceId = canonicalInstanceId;
    return gi;
}

std::vector<HostInstanceDesc>
CollectAllTwoLevelInstances(const std::vector<HostInstanceDesc>& instances, bool hasStaticMesh,
                            uint32_t userBlasCount) {
    std::vector<HostInstanceDesc> allInstances = instances;
    if (hasStaticMesh) {
        HostInstanceDesc staticInst{userBlasCount, Mat4f::Identity()};
        staticInst.isStaticMesh = true;
        allInstances.push_back(staticInst);
    }
    return allInstances;
}

AnimatedTransform BuildInstanceAnimatedTransform(const HostInstanceDesc& desc, size_t instIndex,
                                                 size_t userInstCount,
                                                 const TwoLevelMotionBuildDesc& motionDesc,
                                                 float tStart, float tEnd) {
    const bool hasKeyInstMotion =
        (motionDesc.instanceKeyTransforms != nullptr &&
         motionDesc.instanceKeyTransforms->size() >= 2u && userInstCount > 0u &&
         (*motionDesc.instanceKeyTransforms)[0].size() == userInstCount);

    if (hasKeyInstMotion && instIndex < userInstCount) {
        const auto& keyList = *motionDesc.instanceKeyTransforms;
        std::vector<Mat4f> mats(keyList.size());
        for (size_t k = 0; k < keyList.size(); ++k) {
            mats[k] = (instIndex < keyList[k].size()) ? keyList[k][instIndex] : desc.objToWorld;
        }
        return AnimatedTransform::FromMatrices(mats, tStart, tEnd);
    }
    std::vector<Mat4f> mats = {desc.objToWorld};
    return AnimatedTransform::FromMatrices(mats, tStart, tEnd);
}

TwoLevelBlasSummary AnalyzeTwoLevelBlasInputs(const HostTriangleMesh& staticMesh,
                                              const std::vector<HostTriangleMesh>& blasMeshes,
                                              const TwoLevelMotionBuildDesc* motionDesc) {
    TwoLevelBlasSummary s{};
    s.userBlasCount = static_cast<uint32_t>(blasMeshes.size());
    s.hasStaticMesh = !staticMesh.geom.empty();
    s.totalBlasSlots = s.userBlasCount + (s.hasStaticMesh ? 1u : 0u);
    s.anyVertexExtra = !staticMesh.vertexExtra.empty();
    s.totalUniqueTris = s.hasStaticMesh ? staticMesh.geom.size() : 0u;
    s.blasHasTriMotion.assign(s.totalBlasSlots, 0u);
    s.blasHasNormalMotion.assign(s.totalBlasSlots, 0u);

    for (uint32_t bi = 0u; bi < s.userBlasCount; ++bi) {
        const HostTriangleMesh& bm = blasMeshes[bi];
        s.totalUniqueTris += bm.geom.size();
        if (!bm.vertexExtra.empty()) {
            s.anyVertexExtra = true;
        }
        if (motionDesc != nullptr && !bm.geom.empty()) {
            if (motionDesc->blasTriMotion != nullptr && bi < motionDesc->blasTriMotion->size() &&
                (*motionDesc->blasTriMotion)[bi].size() == bm.geom.size()) {
                s.anyBlasTriMotion = true;
                s.blasHasTriMotion[bi] = 1u;
            }
            if (motionDesc->blasTriNormalMotion != nullptr &&
                bi < motionDesc->blasTriNormalMotion->size() &&
                (*motionDesc->blasTriNormalMotion)[bi].size() == bm.geom.size()) {
                s.anyBlasNormalMotion = true;
                s.blasHasNormalMotion[bi] = 1u;
            }
        }
    }
    return s;
}

void AppendBlasOptionalStreams(bool anyVertexExtra, bool anyTriMotion, bool anyNormalMotion,
                               size_t triCount, const std::vector<TriVertexExtra>& srcExtra,
                               const std::vector<TriGeomMotion>& srcTriMotion,
                               const std::vector<TriNormalMotion>& srcNormalMotion,
                               std::vector<TriVertexExtra>* dstExtra,
                               std::vector<TriGeomMotion>* dstTriMotion,
                               std::vector<TriNormalMotion>* dstNormalMotion) {
    if (anyVertexExtra && dstExtra != nullptr) {
        if (srcExtra.size() == triCount) {
            dstExtra->insert(dstExtra->end(), srcExtra.begin(), srcExtra.end());
        } else {
            dstExtra->insert(dstExtra->end(), triCount, DefaultTriVertexExtra());
        }
    }
    if (anyTriMotion && dstTriMotion != nullptr) {
        if (srcTriMotion.size() == triCount) {
            dstTriMotion->insert(dstTriMotion->end(), srcTriMotion.begin(), srcTriMotion.end());
        } else {
            dstTriMotion->insert(dstTriMotion->end(), triCount, TriGeomMotion{});
        }
    }
    if (anyNormalMotion && dstNormalMotion != nullptr) {
        if (srcNormalMotion.size() == triCount) {
            dstNormalMotion->insert(dstNormalMotion->end(), srcNormalMotion.begin(),
                                    srcNormalMotion.end());
        } else {
            dstNormalMotion->insert(dstNormalMotion->end(), triCount, TriNormalMotion{});
        }
    }
}

PackedTwoLevelMesh PackTwoLevelMeshes(const HostTriangleMesh& staticMesh,
                                      const std::vector<HostTriangleMesh>& blasMeshes,
                                      const TwoLevelMotionBuildDesc* motionDesc) {
    const TwoLevelBlasSummary summary =
        AnalyzeTwoLevelBlasInputs(staticMesh, blasMeshes, motionDesc);

    PackedTwoLevelMesh out{};
    out.userBlasCount = summary.userBlasCount;
    out.totalBlasSlots = summary.totalBlasSlots;
    out.hasStaticMesh = summary.hasStaticMesh;
    out.anyVertexExtra = summary.anyVertexExtra;
    out.anyBlasTriMotion = summary.anyBlasTriMotion;
    out.anyBlasNormalMotion = summary.anyBlasNormalMotion;
    out.blasHasTriMotion = summary.blasHasTriMotion;
    out.blasTriOffsets.assign(summary.totalBlasSlots, 0u);
    out.blasTriCounts.assign(summary.totalBlasSlots, 0u);
    out.blasLocalBounds.resize(summary.totalBlasSlots);

    out.triGeom.reserve(summary.totalUniqueTris);
    out.triShading.reserve(summary.totalUniqueTris);
    if (summary.anyVertexExtra) out.triVertexExtra.reserve(summary.totalUniqueTris);
    if (summary.anyBlasTriMotion) out.triMotion.reserve(summary.totalUniqueTris);
    if (summary.anyBlasNormalMotion) out.triNormalMotion.reserve(summary.totalUniqueTris);
    out.sbtOffsets.reserve(summary.totalUniqueTris);

    static const std::vector<TriGeomMotion> kEmptyTriMotion;
    static const std::vector<TriNormalMotion> kEmptyNormalMotion;

    for (uint32_t bi = 0u; bi < summary.totalBlasSlots; ++bi) {
        const HostTriangleMesh& mesh = (bi < summary.userBlasCount) ? blasMeshes[bi] : staticMesh;
        if (mesh.geom.empty()) continue;

        out.blasTriOffsets[bi] = static_cast<uint32_t>(out.triGeom.size());
        out.blasTriCounts[bi] = static_cast<uint32_t>(mesh.geom.size());
        Bounds3f lb;
        const bool hasTriMot = (summary.blasHasTriMotion[bi] != 0u);
        for (uint32_t li = 0u; li < static_cast<uint32_t>(mesh.geom.size()); ++li) {
            TriGeom tg = mesh.geom[li];
            tg.origTriIdx = li;
            lb.Expand(tg.v0);
            lb.Expand(tg.v1);
            lb.Expand(tg.v2);
            if (hasTriMot) {
                const TriGeomMotion& tm = (*motionDesc->blasTriMotion)[bi][li];
                lb.Expand(tg.v0 + tm.dv0);
                lb.Expand(tg.v1 + tm.dv1);
                lb.Expand(tg.v2 + tm.dv2);
            }
            out.sbtOffsets.push_back(((tg.flags & kTriFlagAlphaMask) != 0u) ? 1u : 0u);
            out.triGeom.push_back(tg);
        }
        out.blasLocalBounds[bi] = lb;
        out.triShading.insert(out.triShading.end(), mesh.shading.begin(), mesh.shading.end());

        const std::vector<TriGeomMotion>& srcMot =
            hasTriMot ? (*motionDesc->blasTriMotion)[bi] : kEmptyTriMotion;
        const std::vector<TriNormalMotion>& srcNormMot =
            (summary.blasHasNormalMotion[bi] != 0u) ? (*motionDesc->blasTriNormalMotion)[bi]
                                                    : kEmptyNormalMotion;
        AppendBlasOptionalStreams(summary.anyVertexExtra, summary.anyBlasTriMotion,
                                  summary.anyBlasNormalMotion, mesh.geom.size(), mesh.vertexExtra,
                                  srcMot, srcNormMot, &out.triVertexExtra, &out.triMotion,
                                  &out.triNormalMotion);
    }

    return out;
}

std::vector<TriShading> PackTwoLevelTriShading(const HostTriangleMesh& staticMesh,
                                               const std::vector<HostTriangleMesh>& blasMeshes) {
    const TwoLevelBlasSummary summary = AnalyzeTwoLevelBlasInputs(staticMesh, blasMeshes, nullptr);
    std::vector<TriShading> out;
    out.reserve(summary.totalUniqueTris);
    for (uint32_t bi = 0u; bi < summary.totalBlasSlots; ++bi) {
        const HostTriangleMesh& mesh = (bi < summary.userBlasCount) ? blasMeshes[bi] : staticMesh;
        if (mesh.geom.empty()) continue;
        out.insert(out.end(), mesh.shading.begin(), mesh.shading.end());
    }
    return out;
}

} // namespace pbrt
