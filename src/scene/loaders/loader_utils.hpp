#pragma once

#include "core/transform.hpp"
#include "media/volume_grid.hpp"
#include "scene/loaders/mtlx_loader.hpp"
#include "scene/scene.hpp"
#include "scene/scene_geometry.hpp"
#include "scene/subdiv_displace.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>

namespace pbrt {

inline std::string ResolveRelativeAssetPath(const std::string& rawPath,
                                            const std::filesystem::path& baseDir) {
    if (rawPath.empty()) return "";
    std::filesystem::path p(rawPath);
    if (p.is_relative() && !baseDir.empty()) {
        return (baseDir / p).string();
    }
    return p.string();
}

inline bool LoadTextureRelativeOrRaw(const std::string& rawPath,
                                     const std::filesystem::path& baseDir, bool isSRGB,
                                     HostTexture* outTex) {
    if (rawPath.empty() || outTex == nullptr) return false;
    std::filesystem::path p(rawPath);
    if (p.is_relative() && !baseDir.empty()) {
        if (LoadTextureFromFile((baseDir / p).string(), isSRGB, outTex)) {
            return true;
        }
    }
    return LoadTextureFromFile(rawPath, isSRGB, outTex);
}

inline bool LoadVolumeGridRelativeOrRaw(const std::string& rawPath,
                                        const std::filesystem::path& baseDir,
                                        HostVolumeGrid* outVol) {
    if (rawPath.empty() || outVol == nullptr) return false;
    std::filesystem::path p(rawPath);
    if (p.is_relative() && !baseDir.empty()) {
        if (LoadVolumeFile((baseDir / p).string(), outVol)) {
            return true;
        }
    }
    return LoadVolumeFile(rawPath, outVol);
}

inline DisplacementOptions ToDisplacementOptions(const MaterialDisplacementDesc& disp,
                                                 bool recomputeNormals = true) {
    DisplacementOptions opts;
    opts.scale = disp.scale;
    opts.midlevel = disp.midlevel;
    opts.isVector = disp.isVector;
    opts.vectorObjectSpace = disp.vectorObjectSpace;
    opts.recomputeNormals = recomputeNormals;
    return opts;
}

inline bool ApplyDisplacementBinding(HostTriangleMesh* mesh, const MaterialDisplacementDesc& disp,
                                     const std::filesystem::path& baseDir,
                                     bool recomputeNormals = true) {
    if (mesh == nullptr || disp.mapPath.empty()) return false;
    HostTexture dispTex;
    if (!LoadTextureRelativeOrRaw(disp.mapPath, baseDir, false, &dispTex)) {
        return false;
    }
    DisplaceMesh(mesh, dispTex, ToDisplacementOptions(disp, recomputeNormals));
    return true;
}

inline void DisplaceSceneMeshSlice(SceneData* scene, size_t startTri, const HostTexture& dispTex,
                                   const DisplacementOptions& opts) {
    if (scene == nullptr || startTri >= scene->mesh.geom.size() ||
        scene->mesh.geom.size() != scene->mesh.shading.size()) {
        return;
    }
    const size_t sliceN = scene->mesh.geom.size() - startTri;
    HostTriangleMesh slice;
    slice.geom.assign(scene->mesh.geom.begin() + static_cast<std::ptrdiff_t>(startTri),
                      scene->mesh.geom.end());
    slice.shading.assign(scene->mesh.shading.begin() + static_cast<std::ptrdiff_t>(startTri),
                         scene->mesh.shading.end());
    DisplaceMesh(&slice, dispTex, opts);
    for (size_t k = 0u; k < sliceN; ++k) {
        scene->mesh.geom[startTri + k] = slice.geom[k];
        scene->mesh.shading[startTri + k] = slice.shading[k];
        const int32_t lid = slice.shading[k].lightId;
        if (lid >= 0 && static_cast<size_t>(lid) < scene->areaLights.size()) {
            GpuAreaLight& al = scene->areaLights[static_cast<size_t>(lid)];
            al.v0 = slice.geom[k].v0;
            al.v1 = slice.geom[k].v1;
            al.v2 = slice.geom[k].v2;
            Vec3f gn;
            float a2 = 0.0f;
            if (ComputeTriangleGeomNormal(al.v0, al.v1, al.v2, &gn, &a2)) {
                al.normal = gn;
                al.area = 0.5f * a2;
                al.power =
                    (al.IsDoubleSided() ? 2.0f : 1.0f) * kPi * al.area * Luminance(al.radiance);
            }
        }
    }
}

inline void AppendMeshTriangle(HostTriangleMesh* mesh, const Point3f& v0, const Point3f& v1,
                               const Point3f& v2, const Normal3f& n0, const Normal3f& n1,
                               const Normal3f& n2, const Vec2f& uv0, const Vec2f& uv1,
                               const Vec2f& uv2, uint32_t matId, int32_t lightId, bool alphaTested,
                               const Normal3f& geomNormal) {
    if (mesh == nullptr) return;
    TriGeom tg{};
    tg.v0 = v0;
    tg.origTriIdx = static_cast<uint32_t>(mesh->geom.size());
    tg.v1 = v1;
    tg.flags = alphaTested ? kTriFlagAlphaMask : kTriFlagNone;
    tg.v2 = v2;
    mesh->geom.push_back(tg);

    TriShading ts{};
    ts.n0 = Normalize(n0);
    ts.n1 = Normalize(n1);
    ts.n2 = Normalize(n2);
    ts.matId = matId;
    ts.lightId = lightId;
    ts.geomNormal = geomNormal;
    ts.uv0 = uv0;
    ts.uv1 = uv1;
    ts.uv2 = uv2;
    mesh->shading.push_back(ts);
}

inline void AppendTriangleTangents(HostTriangleMesh* mesh, bool writeTangents, const Vec4f& t0,
                                   const Vec4f& t1, const Vec4f& t2) {
    if (mesh == nullptr || (!writeTangents && mesh->vertexExtra.empty())) return;
    TriVertexExtra defVe{};
    defVe.vcol0 = 0xFFFFFFFFu;
    defVe.vcol1 = 0xFFFFFFFFu;
    defVe.vcol2 = 0xFFFFFFFFu;
    if (mesh->vertexExtra.size() + 1u < mesh->geom.size()) {
        mesh->vertexExtra.resize(mesh->geom.size() - 1u, defVe);
    }
    TriVertexExtra ve = defVe;
    if (writeTangents) {
        ve.tangent0 = t0;
        ve.tangent1 = t1;
        ve.tangent2 = t2;
        ve.extraFlags |= kTriExtraTangents;
    }
    mesh->vertexExtra.push_back(ve);
}

inline void TransformTriangleMeshInPlace(HostTriangleMesh* mesh, const Mat4f& xform,
                                         bool reverseNormals = false) {
    if (mesh == nullptr) return;
    const Mat4f invXform = xform.Inverse();
    const size_t n = std::min(mesh->geom.size(), mesh->shading.size());
    for (size_t k = 0u; k < n; ++k) {
        TriGeom& tg = mesh->geom[k];
        TriShading& ts = mesh->shading[k];
        tg.v0 = xform.TransformPoint(tg.v0);
        tg.v1 = xform.TransformPoint(tg.v1);
        tg.v2 = xform.TransformPoint(tg.v2);
        ts.n0 = xform.TransformNormal(ts.n0, invXform);
        ts.n1 = xform.TransformNormal(ts.n1, invXform);
        ts.n2 = xform.TransformNormal(ts.n2, invXform);
        if (reverseNormals) {
            ts.n0 = -ts.n0;
            ts.n1 = -ts.n1;
            ts.n2 = -ts.n2;
        }
        ComputeTriangleGeomNormal(tg.v0, tg.v1, tg.v2, &ts.geomNormal);
    }
}

inline void AttachMediumTransformIfNonIdentity(SceneData* scene, GpuMedium* med,
                                               const Mat4f& localToWorld) {
    if (scene == nullptr || med == nullptr) return;
    if (IsIdentityAffine3x4(localToWorld.m.data())) return;
    med->transformIdx = static_cast<int32_t>(scene->mediumTransforms.size());
    scene->mediumTransforms.push_back(
        MakeGpuMediumTransformFrom3x4(Affine3x4::FromMat4f(localToWorld)));
}

inline uint32_t RegisterHeterogeneousVolumeMedium(SceneData* scene, HostVolumeGrid&& vol,
                                                  GpuMedium med, const Mat4f& localToWorld) {
    if (scene == nullptr) return 0u;
    med.type = static_cast<uint32_t>(MediumType::kHeterogeneousGrid);
    med.bMin = vol.bMin;
    med.bMax = vol.bMax;
    med.isBounded = 1u;
    med.volumeIdx = static_cast<int32_t>(scene->volumes.size());
    AttachMediumTransformIfNonIdentity(scene, &med, localToWorld);
    scene->volumes.push_back(std::move(vol));
    const uint32_t medIdx = static_cast<uint32_t>(scene->media.size());
    scene->media.push_back(med);
    return medIdx;
}

} // namespace pbrt
