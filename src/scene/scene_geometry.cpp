#include "scene/scene.hpp"

#include "scene/scene_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace pbrt {

namespace {

bool MaterialNeedsAlphaTest(const SceneData& scene, uint32_t matId) {
    if (matId >= scene.materials.size()) return false;
    return (scene.materials[matId].flags & (kMatFlagAlphaMask | kMatFlagAlphaBlend)) != 0u;
}

std::vector<Mat4f> ResampleTransformKeys(const std::vector<Mat4f>& keys, size_t dstCount) {
    std::vector<Mat4f> out;
    if (dstCount == 0u) return out;
    if (keys.empty()) {
        out.assign(dstCount, Mat4f::Identity());
        return out;
    }
    if (keys.size() == 1u || dstCount == 1u) {
        out.assign(dstCount, keys.front());
        return out;
    }
    if (keys.size() == dstCount) {
        return keys;
    }
    out.resize(dstCount);
    AnimatedTransform anim = AnimatedTransform::FromMatrices(keys, 0.0f, 1.0f);
    for (size_t k = 0u; k < dstCount; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(dstCount - 1u);
        out[k] = anim.Evaluate(u);
    }
    return out;
}

} // namespace

void FlattenInstanceHierarchies(const SceneData& scene, std::vector<HostInstanceDesc>* outInstances,
                                InstanceKeyframesByTime* outKeyTransforms) {
    if (outInstances == nullptr) return;
    outInstances->clear();
    if (outKeyTransforms != nullptr) outKeyTransforms->clear();

    const bool hasDirectKeys =
        (!scene.instances.empty() && scene.instanceKeyTransforms.size() >= 2u &&
         scene.instanceKeyTransforms[0].size() == scene.instances.size());

    size_t maxGroupKeys = 0u;
    for (const HostGroupInstance& gi : scene.groupInstances) {
        if (gi.keyTransforms.size() >= 2u) {
            maxGroupKeys = std::max(maxGroupKeys, gi.keyTransforms.size());
        }
    }

    const size_t numKeys =
        std::max(hasDirectKeys ? scene.instanceKeyTransforms.size() : 0u, maxGroupKeys);
    const bool emitKeys = (outKeyTransforms != nullptr && numKeys >= 2u);

    if (emitKeys) {
        outKeyTransforms->assign(numKeys, {});
    }

    outInstances->reserve(scene.instances.size());
    std::vector<Mat4f> srcKeys;
    if (emitKeys && hasDirectKeys && scene.instanceKeyTransforms.size() != numKeys) {
        srcKeys.resize(scene.instanceKeyTransforms.size());
    }
    for (size_t ii = 0u; ii < scene.instances.size(); ++ii) {
        HostInstanceDesc desc = scene.instances[ii];
        if (desc.materialOverride != kNoMaterialOverride) {
            desc.forceAlphaTest =
                desc.forceAlphaTest || MaterialNeedsAlphaTest(scene, desc.materialOverride);
        }
        outInstances->push_back(desc);

        if (emitKeys) {
            if (hasDirectKeys) {
                if (scene.instanceKeyTransforms.size() == numKeys) {
                    for (size_t k = 0u; k < numKeys; ++k) {
                        const Mat4f m = (ii < scene.instanceKeyTransforms[k].size())
                                            ? scene.instanceKeyTransforms[k][ii]
                                            : desc.objToWorld;
                        (*outKeyTransforms)[k].push_back(m);
                    }
                } else {
                    for (size_t k = 0u; k < scene.instanceKeyTransforms.size(); ++k) {
                        srcKeys[k] = (ii < scene.instanceKeyTransforms[k].size())
                                         ? scene.instanceKeyTransforms[k][ii]
                                         : desc.objToWorld;
                    }
                    AnimatedTransform anim = AnimatedTransform::FromMatrices(srcKeys, 0.0f, 1.0f);
                    for (size_t k = 0u; k < numKeys; ++k) {
                        const float u = static_cast<float>(k) / static_cast<float>(numKeys - 1u);
                        (*outKeyTransforms)[k].push_back(anim.Evaluate(u));
                    }
                }
            } else {
                for (size_t k = 0u; k < numKeys; ++k) {
                    (*outKeyTransforms)[k].push_back(desc.objToWorld);
                }
            }
        }
    }

    if (scene.groupInstances.empty() || scene.instanceGroups.empty()) {
        return;
    }

    constexpr uint32_t kMaxHierarchyDepth = 64u;
    std::vector<uint8_t> visiting(scene.instanceGroups.size(), 0u);

    auto expandGroup = [&](auto& self, uint32_t groupIdx, const Mat4f& groupToWorld,
                           uint32_t parentMatOv, uint8_t parentVisMask, uint32_t parentObjIdOv,
                           uint32_t depth, const std::vector<Mat4f>* rootKeysAtNumKeys,
                           const Mat4f& localToRoot) -> void {
        if (groupIdx >= scene.instanceGroups.size() || depth >= kMaxHierarchyDepth ||
            visiting[groupIdx] != 0u) {
            return;
        }
        visiting[groupIdx] = 1u;
        const HostInstanceGroup& grp = scene.instanceGroups[groupIdx];

        for (const HostInstanceDesc& leaf : grp.leafInstances) {
            HostInstanceDesc resolved{};
            resolved.blasIdx = leaf.blasIdx;
            resolved.objToWorld = groupToWorld * leaf.objToWorld;
            resolved.materialOverride =
                (parentMatOv != kNoMaterialOverride) ? parentMatOv : leaf.materialOverride;
            resolved.visibilityMask = static_cast<uint8_t>(parentVisMask & leaf.visibilityMask);
            resolved.objectIdOverride =
                (parentObjIdOv != 0xFFFFFFFFu) ? parentObjIdOv : leaf.objectIdOverride;
            if (resolved.materialOverride != kNoMaterialOverride) {
                resolved.forceAlphaTest = MaterialNeedsAlphaTest(scene, resolved.materialOverride);
            } else {
                resolved.forceAlphaTest = leaf.forceAlphaTest;
            }
            outInstances->push_back(resolved);

            if (emitKeys) {
                if (rootKeysAtNumKeys != nullptr) {
                    const Mat4f leafToRoot = localToRoot * leaf.objToWorld;
                    for (size_t k = 0u; k < numKeys; ++k) {
                        (*outKeyTransforms)[k].push_back((*rootKeysAtNumKeys)[k] * leafToRoot);
                    }
                } else {
                    for (size_t k = 0u; k < numKeys; ++k) {
                        (*outKeyTransforms)[k].push_back(resolved.objToWorld);
                    }
                }
            }
        }

        for (const HostChildGroupRef& child : grp.childGroups) {
            Mat4f childToWorld = groupToWorld * child.localToParent;
            Mat4f childToRoot = localToRoot * child.localToParent;
            uint32_t childMatOv =
                (parentMatOv != kNoMaterialOverride) ? parentMatOv : child.materialOverride;
            uint8_t childVisMask = static_cast<uint8_t>(parentVisMask & child.visibilityMask);
            uint32_t childObjIdOv =
                (parentObjIdOv != 0xFFFFFFFFu) ? parentObjIdOv : child.objectIdOverride;
            self(self, child.groupIdx, childToWorld, childMatOv, childVisMask, childObjIdOv,
                 depth + 1u, rootKeysAtNumKeys, childToRoot);
        }

        visiting[groupIdx] = 0u;
    };

    for (const HostGroupInstance& gi : scene.groupInstances) {
        const bool hasGroupKeys = (gi.keyTransforms.size() >= 2u);
        const Mat4f rootWorld = hasGroupKeys ? gi.keyTransforms.front() : gi.objToWorld;
        std::vector<Mat4f> resampledRootKeys;
        const std::vector<Mat4f>* rootKeysAtNumKeys = nullptr;
        if (emitKeys && hasGroupKeys) {
            if (gi.keyTransforms.size() == numKeys) {
                rootKeysAtNumKeys = &gi.keyTransforms;
            } else {
                resampledRootKeys = ResampleTransformKeys(gi.keyTransforms, numKeys);
                rootKeysAtNumKeys = &resampledRootKeys;
            }
        }
        expandGroup(expandGroup, gi.groupIdx, rootWorld, gi.materialOverride, gi.visibilityMask,
                    gi.objectIdOverride, 0u, rootKeysAtNumKeys, Mat4f::Identity());
    }
}

CameraParams AutoFrameCamera(const SceneData& scene) {
    CameraParams cam;
    std::vector<HostInstanceDesc> flatInstances;
    FlattenInstanceHierarchies(scene, &flatInstances);
    if (scene.mesh.geom.empty() && flatInstances.empty() && scene.curves.empty() &&
        scene.spherePrims.empty() && scene.analyticPrims.empty() && scene.media.empty()) {
        return cam;
    }

    Bounds3f bounds;
    for (const TriGeom& tg : scene.mesh.geom) {
        bounds.Expand(tg.v0);
        bounds.Expand(tg.v1);
        bounds.Expand(tg.v2);
    }
    if (!flatInstances.empty() && !scene.blasMeshes.empty()) {
        std::vector<Bounds3f> blasBounds(scene.blasMeshes.size());
        for (size_t b = 0; b < scene.blasMeshes.size(); ++b) {
            for (const TriGeom& tg : scene.blasMeshes[b].geom) {
                blasBounds[b].Expand(tg.v0);
                blasBounds[b].Expand(tg.v1);
                blasBounds[b].Expand(tg.v2);
            }
        }
        for (const HostInstanceDesc& inst : flatInstances) {
            if (inst.blasIdx >= blasBounds.size() || scene.blasMeshes[inst.blasIdx].geom.empty()) {
                continue;
            }
            const Bounds3f& lb = blasBounds[inst.blasIdx];
            for (int mask = 0; mask < 8; ++mask) {
                Point3f corner((mask & 1) ? lb.pMax.x : lb.pMin.x,
                               (mask & 2) ? lb.pMax.y : lb.pMin.y,
                               (mask & 4) ? lb.pMax.z : lb.pMin.z);
                bounds.Expand(inst.objToWorld.TransformPoint(corner));
            }
        }
    }
    ExpandExtraPrimitiveBounds(scene.curves, scene.curveExts, scene.curveMotion, scene.spherePrims,
                               scene.analyticPrims, scene.extraPrimTransforms,
                               scene.extraPrimMotion, &bounds);
    if (bounds.pMin.x > bounds.pMax.x) {
        for (const GpuMedium& med : scene.media) {
            Point3f bMin = med.bMin;
            Point3f bMax = med.bMax;
            const HostVolumeGrid* vol =
                (med.volumeIdx >= 0 && static_cast<size_t>(med.volumeIdx) < scene.volumes.size())
                    ? &scene.volumes[static_cast<size_t>(med.volumeIdx)]
                    : nullptr;
            if (vol != nullptr) {
                bMin = vol->bMin;
                bMax = vol->bMax;
            } else if (med.isBounded == 0u) {
                continue;
            }
            for (int mask = 0; mask < 8; ++mask) {
                Point3f corner((mask & 1) ? bMax.x : bMin.x, (mask & 2) ? bMax.y : bMin.y,
                               (mask & 4) ? bMax.z : bMin.z);
                if (vol != nullptr && vol->HasNonIdentityTransform()) {
                    corner = vol->worldFromVolume.TransformPoint(corner);
                }
                if (med.transformIdx >= 0 &&
                    static_cast<size_t>(med.transformIdx) < scene.mediumTransforms.size()) {
                    corner = TransformPoint3x4(
                        scene.mediumTransforms[static_cast<size_t>(med.transformIdx)].localToWorld,
                        corner);
                }
                bounds.Expand(corner);
            }
        }
    }
    if (bounds.pMin.x > bounds.pMax.x) return cam;
    Point3f center = bounds.Centroid();
    Vec3f diag = bounds.Diagonal();
    float radius = std::max(0.25f, 0.5f * Length(diag));
    float fovRad = Radians(42.0f);
    float dist = radius / tanf(0.5f * fovRad) * 1.45f;

    Vec3f viewDir = Normalize(Vec3f(0.45f, 0.32f, 1.0f));
    cam.lookAt = center;
    cam.position = center + viewDir * dist;
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 42.0f;
    return cam;
}

void AddTriangle(SceneData& scene, const Point3f& v0, const Point3f& v1, const Point3f& v2,
                 const Normal3f& n0, const Normal3f& n1, const Normal3f& n2, const Vec2f& uv0,
                 const Vec2f& uv1, const Vec2f& uv2, uint32_t matId, const Vec3f& emission,
                 float emissionFluxScale) {
    Normal3f geomN;
    float area2 = 0.0f;
    if (!ComputeTriangleGeomNormal(v0, v1, v2, &geomN, &area2)) return;
    float area = 0.5f * area2;

    const GpuMaterial* mat = (matId < scene.materials.size()) ? &scene.materials[matId] : nullptr;
    uint32_t triIdx = static_cast<uint32_t>(scene.mesh.geom.size());
    TriGeom tg{};
    tg.v0 = v0;
    tg.origTriIdx = triIdx;
    tg.v1 = v1;
    tg.flags = (mat != nullptr && (mat->flags & (kMatFlagAlphaMask | kMatFlagAlphaBlend)) != 0u)
                   ? kTriFlagAlphaMask
                   : kTriFlagNone;
    tg.v2 = v2;
    scene.mesh.geom.push_back(tg);

    int32_t lightId = -1;
    if (Luminance(emission) > 0.0f && emissionFluxScale > 0.0f) {
        lightId = static_cast<int32_t>(scene.areaLights.size());
        const int32_t emTex = (mat != nullptr) ? mat->emissiveTexId : -1;
        const bool ds = (mat != nullptr && (mat->flags & kMatFlagDoubleSided) != 0u);
        scene.areaLights.push_back(MakeTriangleAreaLight(
            v0, v1, v2, geomN, area, uv0, uv1, uv2, emission, emTex, ds, -1, emissionFluxScale));
    }

    TriShading ts{};
    ts.n0 = Normalize(n0);
    ts.n1 = Normalize(n1);
    ts.n2 = Normalize(n2);
    ts.matId = matId;
    ts.lightId = lightId;
    ts.geomNormal = geomN;
    ts.uv0 = uv0;
    ts.uv1 = uv1;
    ts.uv2 = uv2;
    scene.mesh.shading.push_back(ts);
}

void AddTriangle(SceneData& scene, const Point3f& v0, const Point3f& v1, const Point3f& v2,
                 const Normal3f& n0, const Normal3f& n1, const Normal3f& n2, uint32_t matId,
                 const Vec3f& emission) {
    AddTriangle(scene, v0, v1, v2, n0, n1, n2, Vec2f(0.0f), Vec2f(0.0f), Vec2f(0.0f), matId,
                emission);
}

void AddQuad(SceneData& scene, const Point3f& v0, const Point3f& v1, const Point3f& v2,
             const Point3f& v3, uint32_t matId, const Vec3f& emission) {
    Normal3f n(0.0f, 1.0f, 0.0f);
    if (!ComputeTriangleGeomNormal(v0, v1, v2, &n)) {
        ComputeTriangleGeomNormal(v0, v2, v3, &n);
    }
    AddTriangle(scene, v0, v1, v2, n, n, n, {0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, matId,
                emission);
    AddTriangle(scene, v0, v2, v3, n, n, n, {0.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}, matId,
                emission);
}

void AddBox(SceneData& scene, const Point3f& pMin, const Point3f& pMax, const Point3f& pivot,
            float rotYDeg, uint32_t matId, const Vec3f& emission) {
    float rad = Radians(rotYDeg);
    float c = cosf(rad);
    float s = sinf(rad);

    auto xform = [&](const Point3f& p) -> Point3f {
        Vec3f d = p - pivot;
        return {pivot.x + c * d.x + s * d.z, p.y, pivot.z - s * d.x + c * d.z};
    };

    Point3f p000 = xform({pMin.x, pMin.y, pMin.z});
    Point3f p100 = xform({pMax.x, pMin.y, pMin.z});
    Point3f p110 = xform({pMax.x, pMax.y, pMin.z});
    Point3f p010 = xform({pMin.x, pMax.y, pMin.z});

    Point3f p001 = xform({pMin.x, pMin.y, pMax.z});
    Point3f p101 = xform({pMax.x, pMin.y, pMax.z});
    Point3f p111 = xform({pMax.x, pMax.y, pMax.z});
    Point3f p011 = xform({pMin.x, pMax.y, pMax.z});

    AddQuad(scene, p001, p101, p111, p011, matId, emission);
    AddQuad(scene, p100, p000, p010, p110, matId, emission);
    AddQuad(scene, p101, p100, p110, p111, matId, emission);
    AddQuad(scene, p000, p001, p011, p010, matId, emission);
    AddQuad(scene, p011, p111, p110, p010, matId, emission);
    AddQuad(scene, p000, p100, p101, p001, matId, emission);
}

void AddSphere(SceneData& scene, const Point3f& center, float radius, uint32_t matId, int segU,
               int segV, const Vec3f& emission) {
    auto evalPos = [&](int iu, int iv) -> Point3f {
        float u = static_cast<float>(iu) / static_cast<float>(segU);
        float v = static_cast<float>(iv) / static_cast<float>(segV);
        float phi = 2.0f * kPi * u;
        float theta = kPi * v;
        float sinT = sinf(theta);
        Vec3f dir(sinT * cosf(phi), cosf(theta), sinT * sinf(phi));
        return center + radius * dir;
    };

    for (int iv = 0; iv < segV; ++iv) {
        float v0 = static_cast<float>(iv) / static_cast<float>(segV);
        float v1 = static_cast<float>(iv + 1) / static_cast<float>(segV);
        for (int iu = 0; iu < segU; ++iu) {
            float u0 = static_cast<float>(iu) / static_cast<float>(segU);
            float u1 = static_cast<float>(iu + 1) / static_cast<float>(segU);

            Point3f p00 = evalPos(iu, iv);
            Point3f p10 = evalPos(iu + 1, iv);
            Point3f p11 = evalPos(iu + 1, iv + 1);
            Point3f p01 = evalPos(iu, iv + 1);

            Normal3f n00 = Normal3f(Normalize(p00 - center));
            Normal3f n10 = Normal3f(Normalize(p10 - center));
            Normal3f n11 = Normal3f(Normalize(p11 - center));
            Normal3f n01 = Normal3f(Normalize(p01 - center));

            Vec2f t00(u0, v0);
            Vec2f t10(u1, v0);
            Vec2f t11(u1, v1);
            Vec2f t01(u0, v1);

            auto addOutward = [&](const Point3f& a, const Point3f& b, const Point3f& c,
                                  const Normal3f& na, const Normal3f& nb, const Normal3f& nc,
                                  const Vec2f& ta, const Vec2f& tb, const Vec2f& tc) {
                Normal3f gn;
                if (!ComputeTriangleGeomNormal(a, b, c, &gn)) return;
                if (Dot(gn, na + nb + nc) < 0.0f) {
                    AddTriangle(scene, a, c, b, na, nc, nb, ta, tc, tb, matId, emission);
                } else {
                    AddTriangle(scene, a, b, c, na, nb, nc, ta, tb, tc, matId, emission);
                }
            };

            if (iv > 0) {
                addOutward(p00, p11, p10, n00, n11, n10, t00, t11, t10);
            }
            if (iv < segV - 1) {
                addOutward(p00, p01, p11, n00, n01, n11, t00, t01, t11);
            }
        }
    }
}

bool ResolveMaterialEmission(const SceneData& scene, uint32_t matId, Vec3f* outRad,
                             int32_t* outEmTex, bool* outDoubleSided) {
    Vec3f rad(0.0f);
    int32_t emTex = -1;
    bool ds = false;
    if (matId < scene.materials.size()) {
        const GpuMaterial& mat = scene.materials[matId];
        emTex = mat.emissiveTexId;
        ds = (mat.flags & kMatFlagDoubleSided) != 0u;
    }
    if (matId < scene.materialExt.size()) {
        const GpuMaterialExt& ext = scene.materialExt[matId];
        rad = ext.emissionColor * ext.emissionScale;
    }
    bool emissive = (Luminance(rad) > 0.0f);
    if (!emissive && emTex >= 0) {
        rad = Vec3f(1.0f);
        emissive = true;
    }
    if (outRad != nullptr) *outRad = rad;
    if (outEmTex != nullptr) *outEmTex = emTex;
    if (outDoubleSided != nullptr) *outDoubleSided = ds;
    return emissive;
}

GpuAreaLight MakeTriangleAreaLight(const Point3f& v0, const Point3f& v1, const Point3f& v2,
                                   const Normal3f& geomNormal, float area, const Vec2f& uv0,
                                   const Vec2f& uv1, const Vec2f& uv2, const Vec3f& radiance,
                                   int32_t emissiveTexId, bool doubleSided, int32_t spdId,
                                   float emissionFluxScale) {
    GpuAreaLight light{};
    light.v0 = v0;
    light.v1 = v1;
    light.v2 = v2;
    light.normal = geomNormal;
    light.area = area;
    light.radiance = radiance;
    light.uv0 = uv0;
    light.uv1 = uv1;
    light.uv2 = uv2;
    light.emissiveTexId = emissiveTexId;
    light.spdId = spdId;
    light.SetDoubleSided(doubleSided);
    float lum = Luminance(radiance);
    if (lum <= 0.0f && emissiveTexId >= 0) lum = 1.0f;
    light.power = (doubleSided ? 2.0f : 1.0f) * kPi * area * lum * emissionFluxScale;
    return light;
}

void ClearMaterialAreaLights(SceneData* scene, uint32_t materialId) {
    if (scene == nullptr) return;
    for (TriShading& ts : scene->mesh.shading) {
        if (ts.matId == materialId) {
            ts.lightId = -1;
        }
    }
    for (HostTriangleMesh& bm : scene->blasMeshes) {
        for (TriShading& ts : bm.shading) {
            if (ts.matId == materialId) {
                ts.lightId = -1;
            }
        }
    }
}

void RefreshSceneAreaLights(SceneData* scene) {
    if (scene == nullptr) return;
    std::vector<GpuAreaLight> oldLights = std::move(scene->areaLights);
    scene->areaLights.clear();

    const size_t nTris = std::min(scene->mesh.geom.size(), scene->mesh.shading.size());
    for (size_t i = 0u; i < nTris; ++i) {
        const TriGeom& tg = scene->mesh.geom[i];
        TriShading& ts = scene->mesh.shading[i];

        Vec3f rad(0.0f);
        int32_t emTex = -1;
        int32_t spdId = -1;
        bool ds = false;
        bool isEmissive = ResolveMaterialEmission(*scene, ts.matId, &rad, &emTex, &ds);
        if (!isEmissive && ts.lightId >= 0 && static_cast<size_t>(ts.lightId) < oldLights.size()) {
            const GpuAreaLight& prev = oldLights[static_cast<size_t>(ts.lightId)];
            rad = prev.radiance;
            emTex = prev.emissiveTexId;
            spdId = prev.spdId;
            ds = ds || prev.IsDoubleSided();
            isEmissive = (Luminance(rad) > 0.0f) || (emTex >= 0);
        }

        if (!isEmissive) {
            ts.lightId = -1;
            continue;
        }

        Normal3f geomN;
        float area2 = 0.0f;
        if (!ComputeTriangleGeomNormal(tg.v0, tg.v1, tg.v2, &geomN, &area2)) {
            ts.lightId = -1;
            continue;
        }
        float area = 0.5f * area2;

        ts.lightId = static_cast<int32_t>(scene->areaLights.size());
        scene->areaLights.push_back(MakeTriangleAreaLight(tg.v0, tg.v1, tg.v2, geomN, area, ts.uv0,
                                                          ts.uv1, ts.uv2, rad, emTex, ds, spdId));
    }

    for (HostTriangleMesh& bm : scene->blasMeshes) {
        int32_t nextLocalId = 0;
        const size_t nBmTris = std::min(bm.geom.size(), bm.shading.size());
        for (size_t i = 0u; i < nBmTris; ++i) {
            TriShading& ts = bm.shading[i];
            if (ResolveMaterialEmission(*scene, ts.matId, nullptr, nullptr, nullptr)) {
                ts.lightId = nextLocalId++;
            } else {
                ts.lightId = -1;
            }
        }
    }
}

void ApplyGlobalFogEdit(SceneData* scene, float fogDensity, float fogG,
                        PhaseFunctionType fogPhase) {
    if (scene == nullptr) return;
    int fogIdx = -1;
    for (size_t i = 0u; i < scene->media.size(); ++i) {
        if (IsGlobalHomogeneousFogMedium(scene->media[i])) {
            fogIdx = static_cast<int>(i);
            break;
        }
    }
    if (fogDensity <= 0.0f) {
        if (fogIdx >= 0) {
            scene->media.erase(scene->media.begin() + fogIdx);
            if (scene->cameraMediumId == fogIdx) {
                scene->cameraMediumId = -1;
            } else if (scene->cameraMediumId > fogIdx) {
                --scene->cameraMediumId;
            }
            for (GpuMaterialExt& ext : scene->materialExt) {
                if (ext.insideMediumId == fogIdx) {
                    ext.insideMediumId = -1;
                } else if (ext.insideMediumId > fogIdx) {
                    --ext.insideMediumId;
                }
                if (ext.outsideMediumId == fogIdx) {
                    ext.outsideMediumId = -1;
                } else if (ext.outsideMediumId > fogIdx) {
                    --ext.outsideMediumId;
                }
            }
        }
        return;
    }

    const Vec3f sigmaS(fogDensity * 0.9f);
    const Vec3f sigmaA(fogDensity * 0.1f);
    GpuMedium fogMed = MakeHomogeneousMedium(sigmaA, sigmaS, fogG, kInfinity);
    fogMed.phaseType = static_cast<uint32_t>(fogPhase);
    if (fogIdx >= 0) {
        scene->media[static_cast<size_t>(fogIdx)] = fogMed;
    } else {
        scene->media.push_back(fogMed);
    }
}

} // namespace pbrt
