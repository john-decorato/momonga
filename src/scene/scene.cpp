#include "scene/scene.hpp"

#include "accel/bvh_cache.hpp"
#include "accel/extra_prim_bvh.hpp"
#include "accel/gpu_skinning.cuh"
#include "materials/p2_luts.cuh"
#include "scene/procedural_graph.hpp"
#include "scene/scene_geometry.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <set>
#include <unordered_set>

namespace pbrt {

namespace {

GpuJointMatrix PackGpuJointMatrix(const Mat4f& m) {
    GpuJointMatrix gm{};
    for (int i = 0; i < 12; ++i) {
        gm.m[i] = m.m[static_cast<size_t>(i)];
    }
    return gm;
}

} // namespace

SceneResource::SceneResource() = default;
SceneResource::~SceneResource() = default;

void SceneResource::SetWorldBounds(const Bounds3f& bounds) {
    worldBounds_ = bounds;
    worldBoundsMin_ = bounds.pMin;
    Vec3f diag = bounds.Diagonal();
    worldBoundsInvDiag_ =
        Vec3f(diag.x > 1e-6f ? (1.0f / diag.x) : 0.0f, diag.y > 1e-6f ? (1.0f / diag.y) : 0.0f,
              diag.z > 1e-6f ? (1.0f / diag.z) : 0.0f);
}

void SceneResource::ClearMotionResources() {
    hasGeomMotionBlur_ = false;
    dMotionInstKeys_.Free();
    dMotionInstKeyRanges_.Free();
    dMotionTriKeyVerts_.Free();
    dMotionTriKeyNormals_.Free();
    dMotionResources_.Free();
}

void SceneResource::SyncLightBvh(const SceneData& scene,
                                 const std::vector<HostInstanceDesc>& flatInstances) {
    std::vector<GpuAreaLight> expandedArea;
    ExpandSceneAreaLights(scene, flatInstances, &expandedArea);
    if (expandedArea.size() != lightBvh_.LightCount() ||
        scene.punctualLights.size() != lightBvh_.PunctualLightCount()) {
        const std::vector<HostTexture>* texPtr = scene.textures.empty() ? nullptr : &scene.textures;
        lightBvh_.BuildAndUpload(std::move(expandedArea), scene.punctualLights, texPtr);
    } else {
        lightBvh_.Refit(expandedArea, scene.punctualLights);
    }
}

void SceneResource::UploadMotionResources(const SceneData& scene,
                                          const std::vector<HostInstanceDesc>& flatInstances,
                                          const InstanceKeyframesByTime& flatKeyTransforms) {
    dMotionInstKeys_.Free();
    dMotionInstKeyRanges_.Free();
    dMotionTriKeyVerts_.Free();
    dMotionTriKeyNormals_.Free();
    dMotionResources_.Free();

    if (!hasGeomMotionBlur_) {
        return;
    }

    float tStart = scene.motionTimeStart;
    float tEnd = scene.motionTimeEnd;
    if (tEnd <= tStart) {
        tStart = 0.0f;
        tEnd = 1.0f;
    }

    GpuMotionResources desc{};
    desc.timeStart = tStart;
    desc.timeEnd = tEnd;
    desc.temporalBinCount = 1u;
    for (uint32_t& r : desc.temporalRootNodes) {
        r = 0u;
    }

    const bool hasKeyInst = (!flatInstances.empty() && flatKeyTransforms.size() >= 2u &&
                             flatKeyTransforms[0].size() == flatInstances.size());
    if (hasKeyInst) {
        const size_t canonicalCount = flatInstances.size() + (scene.mesh.geom.empty() ? 0u : 1u);
        std::vector<GpuDecomposedTransform> flatKeys;
        std::vector<GpuMotionKeyRange> ranges(canonicalCount, GpuMotionKeyRange{0u, 0u});
        std::vector<Mat4f> mats(flatKeyTransforms.size());
        for (size_t ii = 0; ii < flatInstances.size(); ++ii) {
            for (size_t k = 0; k < flatKeyTransforms.size(); ++k) {
                mats[k] = (ii < flatKeyTransforms[k].size()) ? flatKeyTransforms[k][ii]
                                                             : flatInstances[ii].objToWorld;
            }
            AnimatedTransform anim = AnimatedTransform::FromMatrices(mats, tStart, tEnd);
            if (anim.HasMotion()) {
                uint32_t off = static_cast<uint32_t>(flatKeys.size());
                uint32_t cnt = static_cast<uint32_t>(anim.keys.size());
                flatKeys.insert(flatKeys.end(), anim.keys.begin(), anim.keys.end());
                ranges[ii] = GpuMotionKeyRange{off, cnt};
            }
        }
        if (!flatKeys.empty()) {
            dMotionInstKeys_.Upload(flatKeys);
            dMotionInstKeyRanges_.Upload(ranges);
            desc.instKeys = dMotionInstKeys_.Data();
            desc.instKeyRanges = dMotionInstKeyRanges_.Data();
            desc.instCount = static_cast<uint32_t>(canonicalCount);
        }
    }

    const uint32_t origTriCount = static_cast<uint32_t>(scene.mesh.geom.size());
    const bool hasFlatKeyVerts =
        (flatInstances.empty() && origTriCount > 0u && scene.triKeyVerts.size() >= 2u &&
         scene.triKeyVerts[0].size() == static_cast<size_t>(origTriCount) * 3u);
    const bool hasFlatTriMotion2 = (flatInstances.empty() && origTriCount > 0u &&
                                    (scene.triMotion.size() == scene.mesh.geom.size() ||
                                     scene.triNormalMotion.size() == scene.mesh.geom.size()));

    if (hasFlatKeyVerts) {
        const uint32_t numKeys = static_cast<uint32_t>(scene.triKeyVerts.size());
        const size_t vertsPerKey = static_cast<size_t>(origTriCount) * 3u;
        std::vector<Point3f> packedVerts(static_cast<size_t>(numKeys) * vertsPerKey);
        for (uint32_t k = 0u; k < numKeys; ++k) {
            std::copy(scene.triKeyVerts[k].begin(), scene.triKeyVerts[k].end(),
                      packedVerts.begin() +
                          static_cast<ptrdiff_t>(static_cast<size_t>(k) * vertsPerKey));
        }
        dMotionTriKeyVerts_.Upload(packedVerts);
        desc.triKeyVerts = dMotionTriKeyVerts_.Data();
        desc.triCount = origTriCount;
        desc.triKeyCount = numKeys;

        if (scene.triKeyNormals.size() == numKeys && scene.triKeyNormals[0].size() == vertsPerKey) {
            std::vector<Normal3f> packedNorms(static_cast<size_t>(numKeys) * vertsPerKey);
            for (uint32_t k = 0u; k < numKeys; ++k) {
                std::copy(scene.triKeyNormals[k].begin(), scene.triKeyNormals[k].end(),
                          packedNorms.begin() +
                              static_cast<ptrdiff_t>(static_cast<size_t>(k) * vertsPerKey));
            }
            dMotionTriKeyNormals_.Upload(packedNorms);
            desc.triKeyNormals = dMotionTriKeyNormals_.Data();
        }
    } else if (hasFlatTriMotion2) {
        desc.triCount = origTriCount;
        desc.triKeyCount = 2u;
    }

    desc.triNormalMotion =
        usingOptix_ ? optix_.DeviceTriNormalMotion() : accel_.DeviceTriNormalMotion();
    desc.hasBlasTriMotion =
        (usingOptix_ ? optix_.HasBlasTriMotion() : accel_.HasBlasTriMotion()) ? 1u : 0u;

    if (!usingOptix_) {
        desc.temporalBinCount = std::max(1u, std::min(8u, accel_.TemporalBinCount()));
        const uint32_t* roots = accel_.TemporalRootNodes();
        for (uint32_t b = 0u; b < 8u; ++b) {
            desc.temporalRootNodes[b] = roots[b];
        }
    }

    dMotionResources_.Upload(&desc, 1u);
}

void SceneResource::UploadExtraPrimResources(const SceneData& scene, Bounds3f* outExtraBounds) {
    auto bakeExtraVis = [&](uint32_t& flags, uint32_t oid) {
        if (oid < scene.objectVisMasks.size() && scene.objectVisMasks[oid] != kVisAll) {
            uint32_t merged =
                GetExtraVisMask(flags) & static_cast<uint32_t>(scene.objectVisMasks[oid]);
            flags = (flags & ~(kExtraFlagHasVisMask | (kExtraVisMaskBits << kExtraVisMaskShift))) |
                    PackExtraVisMask(merged);
        }
    };
    const bool hasObjVisTable = !scene.objectVisMasks.empty();

    curveCount_ = static_cast<uint32_t>(scene.curves.size());
    if (curveCount_ > 0u) {
        if (hasObjVisTable) {
            std::vector<GpuCurve> curves = scene.curves;
            for (size_t i = 0u; i < curves.size(); ++i) {
                uint32_t extOid = (i < scene.curveExts.size()) ? scene.curveExts[i].objectId : 0u;
                uint32_t oid = (extOid != 0u) ? extOid : (curves[i].matId + 1u);
                bakeExtraVis(curves[i].flags, oid);
            }
            dCurves_.Upload(curves);
        } else {
            dCurves_.Upload(scene.curves);
        }
    } else {
        dCurves_.Free();
    }
    if (!scene.curveExts.empty()) {
        dCurveExts_.Upload(scene.curveExts);
    } else {
        dCurveExts_.Free();
    }
    if (!scene.curveMotion.empty()) {
        dCurveMotion_.Upload(scene.curveMotion);
    } else {
        dCurveMotion_.Free();
    }
    spherePrimCount_ = static_cast<uint32_t>(scene.spherePrims.size());
    if (spherePrimCount_ > 0u) {
        if (hasObjVisTable) {
            std::vector<GpuSpherePrim> spheres = scene.spherePrims;
            for (GpuSpherePrim& sp : spheres) {
                bakeExtraVis(sp.flags, sp.matId + 1u);
            }
            dSpherePrims_.Upload(spheres);
        } else {
            dSpherePrims_.Upload(scene.spherePrims);
        }
    } else {
        dSpherePrims_.Free();
    }
    analyticPrimCount_ = static_cast<uint32_t>(scene.analyticPrims.size());
    if (analyticPrimCount_ > 0u) {
        if (hasObjVisTable) {
            std::vector<GpuAnalyticPrim> analytics = scene.analyticPrims;
            for (GpuAnalyticPrim& ap : analytics) {
                uint32_t oid = (ap.objectId != 0u) ? ap.objectId : (ap.matId + 1u);
                bakeExtraVis(ap.flags, oid);
            }
            dAnalyticPrims_.Upload(analytics);
        } else {
            dAnalyticPrims_.Upload(scene.analyticPrims);
        }
    } else {
        dAnalyticPrims_.Free();
    }
    if (!scene.extraPrimTransforms.empty()) {
        dExtraPrimTransforms_.Upload(scene.extraPrimTransforms);
    } else {
        dExtraPrimTransforms_.Free();
    }
    if (!scene.extraPrimMotion.empty()) {
        dExtraPrimMotion_.Upload(scene.extraPrimMotion);
    } else {
        dExtraPrimMotion_.Free();
    }

    const bool anyExtra = (curveCount_ > 0u || spherePrimCount_ > 0u || analyticPrimCount_ > 0u);
    if (!anyExtra) {
        dExtraPrimBvhNodes_.Free();
        dExtraPrimBvhRefs_.Free();
        dExtraPrimResources_.Free();
        hasExtraPrimResources_ = false;
        return;
    }

    std::vector<GpuExtraPrimBvhNode> bvhNodes;
    std::vector<uint32_t> bvhRefs;
    BuildExtraPrimBVH(scene, &bvhNodes, &bvhRefs, outExtraBounds);
    if (!bvhNodes.empty() && !bvhRefs.empty()) {
        dExtraPrimBvhNodes_.Upload(bvhNodes);
        dExtraPrimBvhRefs_.Upload(bvhRefs);
    } else {
        dExtraPrimBvhNodes_.Free();
        dExtraPrimBvhRefs_.Free();
    }

    float tStart = scene.motionTimeStart;
    float tEnd = scene.motionTimeEnd;
    if (tEnd <= tStart) {
        tStart = 0.0f;
        tEnd = 1.0f;
    }

    GpuExtraPrimResources desc{};
    desc.bvhNodes = dExtraPrimBvhNodes_.Data();
    desc.bvhPrimRefs = dExtraPrimBvhRefs_.Data();
    desc.curves = dCurves_.Data();
    desc.spheres = dSpherePrims_.Data();
    desc.curveExts = dCurveExts_.Data();
    desc.curveMotion = dCurveMotion_.Data();
    desc.analyticPrims = dAnalyticPrims_.Data();
    desc.transforms = dExtraPrimTransforms_.Data();
    desc.motionTransforms = dExtraPrimMotion_.Data();
    desc.bvhNodeCount = static_cast<uint32_t>(bvhNodes.size());
    desc.curveCount = curveCount_;
    desc.sphereCount = spherePrimCount_;
    desc.curveExtCount = static_cast<uint32_t>(scene.curveExts.size());
    desc.curveMotionCount = static_cast<uint32_t>(scene.curveMotion.size());
    desc.analyticPrimCount = analyticPrimCount_;
    desc.transformCount = static_cast<uint32_t>(scene.extraPrimTransforms.size());
    desc.motionTransformCount = static_cast<uint32_t>(scene.extraPrimMotion.size());
    desc.motionTimeStart = tStart;
    desc.motionTimeEnd = tEnd;
    dExtraPrimResources_.Upload(&desc, 1u);
    hasExtraPrimResources_ = true;
}

void SceneResource::UploadInstanceExtResources(const std::vector<HostInstanceDesc>& flatInstances,
                                               bool hasStaticMesh) {
    bool anyMatOverride = false;
    bool anyObjIdOverride = false;
    for (const HostInstanceDesc& inst : flatInstances) {
        if (inst.materialOverride != kNoMaterialOverride) anyMatOverride = true;
        if (inst.objectIdOverride != 0xFFFFFFFFu) anyObjIdOverride = true;
    }
    if (!anyMatOverride && !anyObjIdOverride) {
        dInstanceMatOverrides_.Free();
        dInstanceObjectIdOverrides_.Free();
        dInstanceExtRes_.Free();
        hasInstanceExtRes_ = false;
        return;
    }
    const size_t totalCanonical = flatInstances.size() + (hasStaticMesh ? 1u : 0u);
    if (anyMatOverride) {
        std::vector<uint32_t> matOv(totalCanonical, kNoMaterialOverride);
        for (size_t i = 0u; i < flatInstances.size(); ++i) {
            matOv[i] = flatInstances[i].materialOverride;
        }
        dInstanceMatOverrides_.Upload(matOv);
    } else {
        dInstanceMatOverrides_.Free();
    }
    if (anyObjIdOverride) {
        std::vector<uint32_t> objOv(totalCanonical, 0xFFFFFFFFu);
        for (size_t i = 0u; i < flatInstances.size(); ++i) {
            objOv[i] = flatInstances[i].objectIdOverride;
        }
        dInstanceObjectIdOverrides_.Upload(objOv);
    } else {
        dInstanceObjectIdOverrides_.Free();
    }
    GpuInstanceExtResources desc{};
    desc.matOverrides = anyMatOverride ? dInstanceMatOverrides_.Data() : nullptr;
    desc.objectIdOverrides = anyObjIdOverride ? dInstanceObjectIdOverrides_.Data() : nullptr;
    desc.count = static_cast<uint32_t>(totalCanonical);
    dInstanceExtRes_.Upload(&desc, 1u);
    hasInstanceExtRes_ = true;
}

void SceneResource::RebuildAccel(const SceneData& scene, const std::string& bvhCachePath,
                                 RayTraceBackend requestedBackend, bool useGpuLbvh,
                                 bool finalizeDerived) {
    if (skinningState_) {
        skinningState_->Clear();
    }
    loadedFromCache_ = false;
    usingOptix_ = false;
    std::vector<HostInstanceDesc> flatInstances;
    InstanceKeyframesByTime flatKeyTransforms;
    FlattenInstanceHierarchies(scene, &flatInstances, &flatKeyTransforms);

    const bool hasFlatKeyVerts =
        (flatInstances.empty() && !scene.mesh.geom.empty() && scene.triKeyVerts.size() >= 2u &&
         scene.triKeyVerts[0].size() == scene.mesh.geom.size() * 3u);
    const bool hasTriMotion =
        (!scene.triMotion.empty() && scene.triMotion.size() == scene.mesh.geom.size());
    const bool hasTriNormalMotion =
        (!scene.triNormalMotion.empty() && scene.triNormalMotion.size() == scene.mesh.geom.size());
    const bool hasInstMotion = (!flatInstances.empty() && flatKeyTransforms.size() >= 2u &&
                                flatKeyTransforms[0].size() == flatInstances.size());
    bool hasBlasMotion = false;
    for (size_t bi = 0; bi < scene.blasMeshes.size(); ++bi) {
        if (!scene.blasMeshes[bi].geom.empty()) {
            if (bi < scene.blasTriMotion.size() &&
                scene.blasTriMotion[bi].size() == scene.blasMeshes[bi].geom.size()) {
                hasBlasMotion = true;
            }
            if (bi < scene.blasTriNormalMotion.size() &&
                scene.blasTriNormalMotion[bi].size() == scene.blasMeshes[bi].geom.size()) {
                hasBlasMotion = true;
            }
        }
    }
    hasGeomMotionBlur_ =
        hasFlatKeyVerts || hasTriMotion || hasTriNormalMotion || hasInstMotion || hasBlasMotion;

    auto hasNonDefaultU64 = [](const std::vector<uint64_t>& v, uint64_t defVal) {
        for (uint64_t m : v) {
            if (m != defVal) return true;
        }
        return false;
    };
    const bool hasShadowLinksAccel =
        hasNonDefaultU64(scene.objectShadowLinkBits, kDefaultLinkBit) ||
        hasNonDefaultU64(scene.areaShadowLinkMasks, kDefaultLinkMask) ||
        hasNonDefaultU64(scene.punctualShadowLinkMasks, kDefaultLinkMask) ||
        hasNonDefaultU64(scene.infiniteShadowLinkMasks, kDefaultLinkMask);

    HostTriangleMesh patchedStaticMesh;
    std::vector<HostTriangleMesh> patchedBlasMeshes;
    const HostTriangleMesh* staticMeshPtr = &scene.mesh;
    const std::vector<HostTriangleMesh>* blasMeshesPtr = &scene.blasMeshes;
    if (scene.HasProceduralOpacity() || !scene.objectVisMasks.empty() || hasShadowLinksAccel) {
        std::vector<bool> procOpacityMat(scene.materials.size(), false);
        if (scene.HasProceduralOpacity()) {
            for (const HostProceduralMaterialBinding& b : scene.proceduralBindings) {
                if (b.matId < procOpacityMat.size() &&
                    b.channelNode[static_cast<size_t>(ProceduralChannel::kOpacity)] >= 0) {
                    procOpacityMat[b.matId] = true;
                }
            }
        }
        auto patchMesh = [&](const HostTriangleMesh& src, HostTriangleMesh* dst, bool* outPatched,
                             bool checkObjectVis, bool forceAllForShadowLinks) {
            for (size_t ti = 0; ti < src.geom.size(); ++ti) {
                if ((src.geom[ti].flags & kTriFlagAlphaMask) != 0u) continue;
                uint32_t mid = (ti < src.shading.size()) ? src.shading[ti].matId : 0u;
                bool needAlpha =
                    forceAllForShadowLinks || (mid < procOpacityMat.size() && procOpacityMat[mid]);
                if (!needAlpha && checkObjectVis && !scene.objectVisMasks.empty() &&
                    ti < src.shading.size()) {
                    const TriShading& ts = src.shading[ti];
                    uint32_t objId = (ts.objectId != 0u) ? ts.objectId : (ts.matId + 1u);
                    if (objId < scene.objectVisMasks.size() &&
                        scene.objectVisMasks[objId] != kVisAll) {
                        needAlpha = true;
                    }
                }
                if (needAlpha) {
                    if (!*outPatched) {
                        *dst = src;
                        *outPatched = true;
                    }
                    dst->geom[ti].flags |= kTriFlagAlphaMask;
                }
            }
        };
        bool patchedStatic = false;
        patchMesh(scene.mesh, &patchedStaticMesh, &patchedStatic, true, hasShadowLinksAccel);
        if (patchedStatic) staticMeshPtr = &patchedStaticMesh;

        bool anyPatchedBlas = false;
        for (size_t bi = 0; bi < scene.blasMeshes.size(); ++bi) {
            HostTriangleMesh dummy;
            bool pBlas = false;
            patchMesh(scene.blasMeshes[bi], &dummy, &pBlas, false, false);
            if (pBlas) {
                if (!anyPatchedBlas) {
                    patchedBlasMeshes = scene.blasMeshes;
                    anyPatchedBlas = true;
                }
                patchedBlasMeshes[bi] = std::move(dummy);
            }
        }
        if (anyPatchedBlas) blasMeshesPtr = &patchedBlasMeshes;

        for (size_t ii = 0; ii < flatInstances.size(); ++ii) {
            HostInstanceDesc& inst = flatInstances[ii];
            if (hasShadowLinksAccel || (inst.materialOverride != kNoMaterialOverride &&
                                        inst.materialOverride < procOpacityMat.size() &&
                                        procOpacityMat[inst.materialOverride])) {
                inst.forceAlphaTest = true;
            }
            if (!scene.objectVisMasks.empty()) {
                uint32_t instObjId = (inst.objectIdOverride != 0xFFFFFFFFu)
                                         ? inst.objectIdOverride
                                         : (static_cast<uint32_t>(ii) + 1u);
                if (instObjId < scene.objectVisMasks.size()) {
                    inst.visibilityMask =
                        static_cast<uint8_t>(inst.visibilityMask & scene.objectVisMasks[instObjId]);
                }
            }
        }
    }

    AccelBuildDesc buildDesc{};
    buildDesc.staticMesh = staticMeshPtr;
    buildDesc.blasMeshes = blasMeshesPtr;
    buildDesc.instances = &flatInstances;
    buildDesc.flatMotion.triMotion = hasTriMotion ? &scene.triMotion : nullptr;
    buildDesc.flatMotion.triNormalMotion = hasTriNormalMotion ? &scene.triNormalMotion : nullptr;
    buildDesc.flatMotion.triKeyVerts = hasFlatKeyVerts ? &scene.triKeyVerts : nullptr;
    buildDesc.flatMotion.timeStart = scene.motionTimeStart;
    buildDesc.flatMotion.timeEnd = scene.motionTimeEnd;
    buildDesc.twoLevelMotion.instanceKeyTransforms = hasInstMotion ? &flatKeyTransforms : nullptr;
    buildDesc.twoLevelMotion.blasTriMotion =
        scene.blasTriMotion.empty() ? nullptr : &scene.blasTriMotion;
    buildDesc.twoLevelMotion.blasTriNormalMotion =
        scene.blasTriNormalMotion.empty() ? nullptr : &scene.blasTriNormalMotion;
    buildDesc.twoLevelMotion.timeStart = scene.motionTimeStart;
    buildDesc.twoLevelMotion.timeEnd = scene.motionTimeEnd;
    buildDesc.extraPrims.curves = scene.curves.empty() ? nullptr : &scene.curves;
    buildDesc.extraPrims.curveExts = scene.curveExts.empty() ? nullptr : &scene.curveExts;
    buildDesc.extraPrims.curveMotion = scene.curveMotion.empty() ? nullptr : &scene.curveMotion;
    buildDesc.extraPrims.spheres = scene.spherePrims.empty() ? nullptr : &scene.spherePrims;
    buildDesc.extraPrims.analyticPrims =
        scene.analyticPrims.empty() ? nullptr : &scene.analyticPrims;
    buildDesc.extraPrims.transforms =
        scene.extraPrimTransforms.empty() ? nullptr : &scene.extraPrimTransforms;
    buildDesc.extraPrims.motionTransforms =
        scene.extraPrimMotion.empty() ? nullptr : &scene.extraPrimMotion;
    buildDesc.useGpuLbvh = useGpuLbvh;

    const bool hasExtraPrims =
        (!scene.curves.empty() || !scene.spherePrims.empty() || !scene.analyticPrims.empty());
    Bounds3f extraBounds;
    UploadExtraPrimResources(scene, &extraBounds);
    UploadInstanceExtResources(flatInstances, !scene.mesh.geom.empty());

    bool tryOptix = false;
#if defined(PBRT_HAS_OPTIX)
    if (!(scene.mesh.geom.empty() && flatInstances.empty() && !hasExtraPrims) &&
        (requestedBackend == RayTraceBackend::kAuto ||
         requestedBackend == RayTraceBackend::kOptiX)) {
        tryOptix = OptixBackend::IsAvailable();
    }
#else
    (void)requestedBackend;
#endif

    std::vector<GpuAreaLight> expandedAreaLights;
    ExpandSceneAreaLights(scene, flatInstances, &expandedAreaLights);
    const std::vector<HostTexture>* texPtr = scene.textures.empty() ? nullptr : &scene.textures;

    if (tryOptix) {
        accel_.Clear();
        if (optix_.Build(buildDesc)) {
            lightBvh_.BuildAndUpload(std::move(expandedAreaLights), scene.punctualLights, texPtr);
            usingOptix_ = true;
            UploadMotionResources(scene, flatInstances, flatKeyTransforms);
            UpdateInstanceLightOffsets(scene, flatInstances);
            SetWorldBounds(optix_.WorldBounds());
            if (hasProcRes_) {
                hostProcRes_.triVertexExtra = optix_.Geometry().TriVertexExtraData();
                std::vector<GpuProceduralResources> resVec(1u, hostProcRes_);
                dProcRes_.Upload(resVec);
            }
            if (finalizeDerived) {
                BuildSpecularPrims(scene, flatInstances);
                UpdateLightCategoryProbs();
                UploadPassResources(scene);
            }
            return;
        }
    }

    optix_.ClearSceneAccel();
    SceneAccelBuildInputs fpInputs{};
    fpInputs.accel = buildDesc;
    fpInputs.areaLights = &expandedAreaLights;
    fpInputs.punctualLights = &scene.punctualLights;
    fpInputs.triKeyNormals = scene.triKeyNormals.empty() ? nullptr : &scene.triKeyNormals;
    const uint64_t fp = ComputeSceneAccelFingerprint(fpInputs);
    if (!bvhCachePath.empty() && !useGpuLbvh) {
        auto t0 = std::chrono::high_resolution_clock::now();
        if (LoadBVHCache(bvhCachePath, fp, &accel_, &lightBvh_)) {
            auto t1 = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::printf("[BVHCache] Loaded %s in %.2f ms\n", bvhCachePath.c_str(), ms);
            loadedFromCache_ = true;
        }
    }

    if (!loadedFromCache_) {
        accel_.Build(buildDesc);
        lightBvh_.BuildAndUpload(std::move(expandedAreaLights), scene.punctualLights, texPtr);
        if (!bvhCachePath.empty() && accel_.HasValidHostMirror()) {
            if (SaveBVHCache(bvhCachePath, fp, accel_, lightBvh_)) {
                std::printf("[BVHCache] Saved %s\n", bvhCachePath.c_str());
            }
        }
    }

    UploadMotionResources(scene, flatInstances, flatKeyTransforms);
    UpdateInstanceLightOffsets(scene, flatInstances);
    accel_.SetExtraPrimitiveBounds(extraBounds);
    SetWorldBounds(accel_.WorldBounds());
    if (hasProcRes_) {
        hostProcRes_.triVertexExtra = accel_.Geometry().TriVertexExtraData();
        std::vector<GpuProceduralResources> resVec(1u, hostProcRes_);
        dProcRes_.Upload(resVec);
    }
    if (finalizeDerived) {
        BuildSpecularPrims(scene, flatInstances);
        UpdateLightCategoryProbs();
        UploadPassResources(scene);
    }
}

void SceneResource::RefitInstances(const SceneData& scene) {
    std::vector<HostInstanceDesc> flatInstances;
    FlattenInstanceHierarchies(scene, &flatInstances);
    if (flatInstances.empty()) return;
    ClearMotionResources();
    UploadInstanceExtResources(flatInstances, !scene.mesh.geom.empty());
    Bounds3f wb;
    if (usingOptix_) {
        if (!optix_.RefitTLAS(flatInstances)) {
            RebuildAccel(scene, "", RayTraceBackend::kOptiX);
            return;
        }
        wb = optix_.WorldBounds();
    } else {
        if (!accel_.RefitTLAS(flatInstances)) {
            RebuildAccel(scene, "", RayTraceBackend::kCWBVH8);
            return;
        }
        Bounds3f extraBounds;
        ExpandExtraPrimitiveBounds(scene.curves, scene.curveExts, scene.curveMotion,
                                   scene.spherePrims, scene.analyticPrims,
                                   scene.extraPrimTransforms, scene.extraPrimMotion, &extraBounds);
        accel_.SetExtraPrimitiveBounds(extraBounds);
        wb = accel_.WorldBounds();
    }
    SetWorldBounds(wb);
    SyncLightBvh(scene, flatInstances);
    UpdateInstanceLightOffsets(scene, flatInstances);
    BuildSpecularPrims(scene, flatInstances);
    UpdateLightCategoryProbs();
    UploadPassResources(scene);
}

void SceneResource::RefitFlatMesh(const SceneData& scene) {
    if (scene.mesh.geom.empty()) return;
    ClearMotionResources();
    if (usingOptix_) {
        if (!optix_.RefitFlat(scene.mesh)) {
            RebuildAccel(scene, "", RayTraceBackend::kOptiX);
            return;
        }
        SetWorldBounds(optix_.WorldBounds());
    } else {
        if (!accel_.RefitFlat(scene.mesh)) {
            RebuildAccel(scene, "", RayTraceBackend::kCWBVH8);
            return;
        }
        Bounds3f extraBounds;
        ExpandExtraPrimitiveBounds(scene.curves, scene.curveExts, scene.curveMotion,
                                   scene.spherePrims, scene.analyticPrims,
                                   scene.extraPrimTransforms, scene.extraPrimMotion, &extraBounds);
        accel_.SetExtraPrimitiveBounds(extraBounds);
        SetWorldBounds(accel_.WorldBounds());
    }
    std::vector<HostInstanceDesc> emptyInsts;
    SyncLightBvh(scene, emptyInsts);
    BuildSpecularPrims(scene, emptyInsts);
    UpdateLightCategoryProbs();
    UploadPassResources(scene);
}

void SceneResource::RefitFlatMeshGPU(const SceneData& scene, cudaStream_t stream) {
    if (scene.mesh.geom.empty() || usingOptix_) return;
    ClearMotionResources();
    if (!accel_.RefitFlatGPU(scene.mesh, stream)) {
        RebuildAccel(scene, "", RayTraceBackend::kCWBVH8, true);
        return;
    }
    Bounds3f extraBounds;
    ExpandExtraPrimitiveBounds(scene.curves, scene.curveExts, scene.curveMotion, scene.spherePrims,
                               scene.analyticPrims, scene.extraPrimTransforms,
                               scene.extraPrimMotion, &extraBounds);
    accel_.SetExtraPrimitiveBounds(extraBounds);
    SetWorldBounds(accel_.WorldBounds());
    std::vector<HostInstanceDesc> emptyInsts;
    SyncLightBvh(scene, emptyInsts);
    BuildSpecularPrims(scene, emptyInsts);
    UpdateLightCategoryProbs();
    UploadPassResources(scene);
}

void SceneResource::BuildFlatLBVHGPU(const SceneData& scene, cudaStream_t stream) {
    if (scene.mesh.geom.empty()) return;
    if (skinningState_) {
        skinningState_->Clear();
    }
    optix_.ClearSceneAccel();
    usingOptix_ = false;
    loadedFromCache_ = false;
    ClearMotionResources();
    dInstanceMatOverrides_.Free();
    dInstanceObjectIdOverrides_.Free();
    dInstanceExtRes_.Free();
    hasInstanceExtRes_ = false;

    accel_.BuildFlatLBVHGPU(scene.mesh, stream);
    Bounds3f extraBounds;
    UploadExtraPrimResources(scene, &extraBounds);
    accel_.SetExtraPrimitiveBounds(extraBounds);
    SetWorldBounds(accel_.WorldBounds());
    std::vector<HostInstanceDesc> emptyInsts;
    std::vector<GpuAreaLight> expandedArea;
    ExpandSceneAreaLights(scene, emptyInsts, &expandedArea);
    const std::vector<HostTexture>* texPtr = scene.textures.empty() ? nullptr : &scene.textures;
    lightBvh_.BuildAndUpload(std::move(expandedArea), scene.punctualLights, texPtr);
    BuildSpecularPrims(scene, emptyInsts);
    UpdateLightCategoryProbs();
    UploadPassResources(scene);
}

void SceneResource::SyncTriShading(const SceneData& scene) {
    if (usingOptix_) {
        if (!IsTwoLevel() && skinningState_ && skinningState_->valid &&
            optix_.Geometry().ShadingCount() == scene.mesh.shading.size() &&
            !scene.mesh.shading.empty()) {
            std::vector<TriShading> devShading;
            optix_.Geometry().DownloadTriangles(nullptr, &devShading, nullptr);
            if (devShading.size() == scene.mesh.shading.size()) {
                for (size_t i = 0u; i < devShading.size(); ++i) {
                    devShading[i].lightId = scene.mesh.shading[i].lightId;
                }
                optix_.UploadTriShadingDirect(devShading);
                return;
            }
        }
        optix_.SyncTriShading(scene.mesh, scene.blasMeshes);
        return;
    }
    accel_.SyncTriShading(scene.mesh, scene.blasMeshes);
}

void SceneResource::UpdateLights(const SceneData& scene) {
    SyncTriShading(scene);
    std::vector<HostInstanceDesc> flatInstances;
    FlattenInstanceHierarchies(scene, &flatInstances);
    SyncLightBvh(scene, flatInstances);
    UpdateInstanceLightOffsets(scene, flatInstances);
    UpdateLightCategoryProbs();
    UploadPassResources(scene);
}

AnimEvalDirtyFlags SceneResource::SkinAndRefitMeshGPU(SceneData& scene, float timeSec,
                                                      cudaStream_t stream) {
    EvaluatedAnimFrame eval = EvaluateSceneAnimationNodesAndUniforms(&scene, timeSec);
    if (eval.dirty.materialsDirty) {
        UpdateMaterials(scene);
    }
    if (eval.dirty.instancesDirty && (!scene.instances.empty() || !scene.groupInstances.empty())) {
        RefitInstances(scene);
    }

    const uint32_t totalTris = static_cast<uint32_t>(scene.mesh.geom.size());
    const bool hasDeform = (!scene.animation.deformBindings.empty() && totalTris > 0u);
    if (hasDeform) {
        const bool canRunFlatGpu =
            !IsTwoLevel() &&
            (usingOptix_
                 ? (optix_.IsReady() && optix_.UniqueTriCount() == totalTris)
                 : (accel_.DeviceTriCount() == totalTris && accel_.TemporalBinCount() <= 1u));

        bool anyDeformAreaLights = false;
        if (canRunFlatGpu && !scene.areaLights.empty()) {
            for (const DeformableMeshBinding& dm : scene.animation.deformBindings) {
                const uint32_t endTri = std::min(dm.triStart + dm.triCount,
                                                 static_cast<uint32_t>(scene.mesh.shading.size()));
                for (uint32_t gTri = dm.triStart; gTri < endTri; ++gTri) {
                    if (scene.mesh.shading[gTri].lightId >= 0) {
                        anyDeformAreaLights = true;
                        break;
                    }
                }
                if (anyDeformAreaLights) break;
            }
        }

        if (!canRunFlatGpu || anyDeformAreaLights) {
            AnimEvalDirtyFlags cpuDirty = EvaluateSceneAnimation(&scene, timeSec);
            eval.dirty.lightsDirty = eval.dirty.lightsDirty || cpuDirty.lightsDirty;
            if (!IsTwoLevel()) {
                RefitFlatMesh(scene);
            } else {
                RebuildAccel(scene, "",
                             usingOptix_ ? RayTraceBackend::kOptiX : RayTraceBackend::kCWBVH8);
            }
            if (eval.dirty.lightsDirty) {
                UpdateLights(scene);
            }
            return eval.dirty;
        }

        if (!skinningState_) {
            skinningState_ = std::make_unique<GpuSkinningState>();
        }
        GpuSkinningState& st = *skinningState_;
        const size_t numBindings = scene.animation.deformBindings.size();
        if (!st.valid || st.forOptix != usingOptix_ || st.cachedTriCount != totalTris ||
            st.bindings.size() != numBindings) {
            st.Clear();
            st.valid = true;
            st.forOptix = usingOptix_;
            st.cachedTriCount = totalTris;
            if (!usingOptix_) {
                st.dOrigToPerm.Resize(totalTris);
                BuildOrigToPermGPU(accel_.DeviceTriGeom(), totalTris, st.dOrigToPerm.Data(),
                                   stream);
            }
            st.bindings.resize(numBindings);
            for (size_t bi = 0; bi < numBindings; ++bi) {
                const DeformableMeshBinding& dm = scene.animation.deformBindings[bi];
                GpuSkinningBindingCache& bc = st.bindings[bi];
                bc.vertexCount = static_cast<uint32_t>(dm.restVerts.size());
                bc.triCount = dm.triCount;
                bc.triStart = dm.triStart;
                bc.morphTargetCount = static_cast<uint32_t>(dm.morphTargets.size());
                if (bc.vertexCount == 0u || bc.triCount == 0u) continue;

                std::vector<GpuSkinVertex> hVerts(bc.vertexCount);
                for (uint32_t vi = 0u; vi < bc.vertexCount; ++vi) {
                    const DeformableVertex& rv = dm.restVerts[vi];
                    GpuSkinVertex gv{};
                    gv.basePos = rv.basePos;
                    gv.j01 = static_cast<uint32_t>(rv.joints[0]) |
                             (static_cast<uint32_t>(rv.joints[1]) << 16u);
                    gv.baseNormal = rv.baseNormal;
                    gv.j23 = static_cast<uint32_t>(rv.joints[2]) |
                             (static_cast<uint32_t>(rv.joints[3]) << 16u);
                    gv.baseTangent = rv.baseTangent;
                    gv.j45 = static_cast<uint32_t>(rv.joints[4]) |
                             (static_cast<uint32_t>(rv.joints[5]) << 16u);
                    gv.j67 = static_cast<uint32_t>(rv.joints[6]) |
                             (static_cast<uint32_t>(rv.joints[7]) << 16u);
                    gv.w0 = rv.weights[0];
                    gv.w1 = rv.weights[1];
                    gv.w2 = rv.weights[2];
                    gv.w3 = rv.weights[3];
                    gv.w4 = rv.weights[4];
                    gv.w5 = rv.weights[5];
                    gv.w6 = rv.weights[6];
                    gv.w7 = rv.weights[7];
                    hVerts[vi] = gv;
                }
                bc.dRestVerts.Upload(hVerts);
                bc.dTriVertIndices.Upload(dm.triVertIndices);
                bc.dOutPos.Resize(bc.vertexCount);
                bc.dOutNorm.Resize(bc.vertexCount);
                bc.dOutTan.Resize(bc.vertexCount);

                if (bc.morphTargetCount > 0u) {
                    std::vector<GpuMorphDelta> hDeltas(static_cast<size_t>(bc.morphTargetCount) *
                                                       bc.vertexCount);
                    for (uint32_t mt = 0u; mt < bc.morphTargetCount; ++mt) {
                        const MorphTargetData& mtd = dm.morphTargets[mt];
                        const size_t base = static_cast<size_t>(mt) * bc.vertexCount;
                        for (uint32_t vi = 0u; vi < bc.vertexCount; ++vi) {
                            GpuMorphDelta md{};
                            if (vi < mtd.posDeltas.size()) md.dp = mtd.posDeltas[vi];
                            if (vi < mtd.normalDeltas.size()) md.dn = mtd.normalDeltas[vi];
                            if (vi < mtd.tangentDeltas.size()) md.dt = mtd.tangentDeltas[vi];
                            hDeltas[base + vi] = md;
                        }
                    }
                    bc.dMorphDeltas.Upload(hDeltas);
                }
            }
        }

        ClearMotionResources();

        TriGeom* dGeom = usingOptix_ ? optix_.DeviceTriGeomMut() : accel_.DeviceTriGeomMut();
        TriShading* dShading =
            usingOptix_ ? optix_.DeviceTriShadingMut() : accel_.DeviceTriShadingMut();
        TriVertexExtra* dExtra =
            usingOptix_ ? optix_.DeviceTriVertexExtraMut() : accel_.DeviceTriVertexExtraMut();
        const uint32_t* dOrigToPerm = usingOptix_ ? nullptr : st.dOrigToPerm.Data();
        const bool useDqs = (scene.animation.skinningMode == SkinningMode::kDualQuaternion);

        for (size_t bi = 0; bi < numBindings; ++bi) {
            GpuSkinningBindingCache& bc = st.bindings[bi];
            if (bc.vertexCount == 0u || bc.triCount == 0u) continue;
            const EvaluatedDeformBinding& eb = eval.deformBindings[bi];

            uint32_t activeMorphs =
                std::min(bc.morphTargetCount, static_cast<uint32_t>(eb.morphWeights.size()));
            if (activeMorphs > 0u) {
                bc.hMorphWeights.assign(eb.morphWeights.begin(),
                                        eb.morphWeights.begin() +
                                            static_cast<ptrdiff_t>(activeMorphs));
                if (bc.dMorphWeights.Size() < activeMorphs) {
                    bc.dMorphWeights.Resize(activeMorphs);
                }
                const size_t mwBytes = static_cast<size_t>(activeMorphs) * sizeof(float);
                CUDA_CHECK(cudaMemcpyAsync(bc.dMorphWeights.Data(), bc.hMorphWeights.data(),
                                           mwBytes, cudaMemcpyHostToDevice, stream));
            }

            const GpuJointMatrix nodeW = PackGpuJointMatrix(eb.nodeWorld);
            const GpuJointMatrix nodeWInv = PackGpuJointMatrix(eb.nodeWorldInv);
            const uint32_t jointCount = static_cast<uint32_t>(eb.jointMats.size());

            if (useDqs) {
                if (jointCount > 0u) {
                    bc.hJointDqs.resize(jointCount);
                    for (uint32_t j = 0u; j < jointCount; ++j) {
                        bc.hJointDqs[j] = PackGpuJointDualQuatFrom3x4(eb.jointMats[j].Data());
                    }
                    if (bc.dJointDqs.Size() < jointCount) {
                        bc.dJointDqs.Resize(jointCount);
                    }
                    const size_t dqBytes =
                        static_cast<size_t>(jointCount) * sizeof(GpuJointDualQuat);
                    CUDA_CHECK(cudaMemcpyAsync(bc.dJointDqs.Data(), bc.hJointDqs.data(), dqBytes,
                                               cudaMemcpyHostToDevice, stream));
                }
                SkinVerticesDqsGPU(bc.dRestVerts.Data(), bc.vertexCount,
                                   activeMorphs > 0u ? bc.dMorphDeltas.Data() : nullptr,
                                   activeMorphs > 0u ? bc.dMorphWeights.Data() : nullptr,
                                   activeMorphs, jointCount > 0u ? bc.dJointDqs.Data() : nullptr,
                                   jointCount, nodeW, nodeWInv, bc.dOutPos.Data(),
                                   bc.dOutNorm.Data(), bc.dOutTan.Data(), stream);
            } else {
                if (jointCount > 0u) {
                    bc.hJointMats.resize(jointCount);
                    for (uint32_t j = 0u; j < jointCount; ++j) {
                        bc.hJointMats[j] = PackGpuJointMatrix(eb.jointMats[j]);
                    }
                    if (bc.dJointMats.Size() < jointCount) {
                        bc.dJointMats.Resize(jointCount);
                    }
                    const size_t jmBytes = static_cast<size_t>(jointCount) * sizeof(GpuJointMatrix);
                    CUDA_CHECK(cudaMemcpyAsync(bc.dJointMats.Data(), bc.hJointMats.data(), jmBytes,
                                               cudaMemcpyHostToDevice, stream));
                }
                SkinVerticesLbsGPU(bc.dRestVerts.Data(), bc.vertexCount,
                                   activeMorphs > 0u ? bc.dMorphDeltas.Data() : nullptr,
                                   activeMorphs > 0u ? bc.dMorphWeights.Data() : nullptr,
                                   activeMorphs, jointCount > 0u ? bc.dJointMats.Data() : nullptr,
                                   jointCount, nodeW, nodeWInv, bc.dOutPos.Data(),
                                   bc.dOutNorm.Data(), bc.dOutTan.Data(), stream);
            }

            ScatterSkinnedTrianglesGPU(bc.dOutPos.Data(), bc.dOutNorm.Data(), bc.dOutTan.Data(),
                                       bc.vertexCount, bc.dTriVertIndices.Data(), bc.triStart,
                                       bc.triCount, dOrigToPerm, totalTris, dGeom, dShading, dExtra,
                                       stream);
        }

        Bounds3f wb;
        if (usingOptix_) {
            if (!optix_.RefitFlatDevice(dGeom, totalTris, stream)) {
                EvaluateSceneAnimation(&scene, timeSec);
                RebuildAccel(scene, "", RayTraceBackend::kOptiX);
                if (eval.dirty.lightsDirty) {
                    UpdateLights(scene);
                }
                return eval.dirty;
            }
            wb = ComputeTriGeomBoundsGPU(dGeom, totalTris, st.dBoundsScratchMin,
                                         st.dBoundsScratchMax, st.dBoundsOut, stream);
            Bounds3f extraBounds;
            ExpandExtraPrimitiveBounds(scene.curves, scene.curveExts, scene.curveMotion,
                                       scene.spherePrims, scene.analyticPrims,
                                       scene.extraPrimTransforms, scene.extraPrimMotion,
                                       &extraBounds);
            if (extraBounds.pMin.x <= extraBounds.pMax.x) {
                wb.Expand(extraBounds);
            }
            optix_.SetWorldBounds(wb);
        } else {
            if (!accel_.RefitFlatDevice(stream)) {
                EvaluateSceneAnimation(&scene, timeSec);
                RebuildAccel(scene, "", RayTraceBackend::kCWBVH8);
                if (eval.dirty.lightsDirty) {
                    UpdateLights(scene);
                }
                return eval.dirty;
            }
            Bounds3f extraBounds;
            ExpandExtraPrimitiveBounds(scene.curves, scene.curveExts, scene.curveMotion,
                                       scene.spherePrims, scene.analyticPrims,
                                       scene.extraPrimTransforms, scene.extraPrimMotion,
                                       &extraBounds);
            accel_.SetExtraPrimitiveBounds(extraBounds);
            wb = accel_.WorldBounds();
        }
        SetWorldBounds(wb);
        UpdateLightCategoryProbs();
        UploadPassResources(scene);
    }

    if (eval.dirty.lightsDirty) {
        UpdateLights(scene);
    }
    return eval.dirty;
}

void SceneResource::ExpandSceneAreaLights(const SceneData& scene,
                                          const std::vector<HostInstanceDesc>& flatInstances,
                                          std::vector<GpuAreaLight>* outAreaLights) {
    *outAreaLights = scene.areaLights;
    expandedAreaLightSrcIds_.resize(scene.areaLights.size());
    for (size_t i = 0u; i < scene.areaLights.size(); ++i) {
        expandedAreaLightSrcIds_[i] = static_cast<int32_t>(i);
    }
    expandedAreaLightInstVis_.assign(scene.areaLights.size(), kVisAll);
    allInstLightOffsets_.assign(flatInstances.size() + 1u, 0u);
    if (flatInstances.empty() || scene.blasMeshes.empty()) {
        return;
    }

    std::vector<std::vector<uint32_t>> blasLightTris(scene.blasMeshes.size());
    for (size_t bi = 0; bi < scene.blasMeshes.size(); ++bi) {
        const HostTriangleMesh& bm = scene.blasMeshes[bi];
        int32_t maxLid = -1;
        const size_t nTris = std::min(bm.geom.size(), bm.shading.size());
        for (size_t ti = 0; ti < nTris; ++ti) {
            if (bm.shading[ti].lightId > maxLid) {
                maxLid = bm.shading[ti].lightId;
            }
        }
        if (maxLid < 0) continue;
        blasLightTris[bi].assign(static_cast<size_t>(maxLid) + 1u, 0xFFFFFFFFu);
        for (size_t ti = 0; ti < nTris; ++ti) {
            int32_t lid = bm.shading[ti].lightId;
            if (lid >= 0) {
                blasLightTris[bi][static_cast<size_t>(lid)] = static_cast<uint32_t>(ti);
            }
        }
    }

    auto pushInstTriLight = [&](const TriGeom& tg, const TriShading& ts, const Mat4f& xf,
                                const Mat4f& inv, bool flipDet, uint32_t effMatId) {
        Point3f wv0 = xf.TransformPoint(tg.v0);
        Point3f wv1 = xf.TransformPoint(tg.v1);
        Point3f wv2 = xf.TransformPoint(tg.v2);
        Normal3f geomN;
        float area2 = 0.0f;
        const bool validGeom = ComputeTriangleGeomNormal(wv0, wv1, wv2, &geomN, &area2);
        float area = validGeom ? (0.5f * area2) : 0.0f;
        Normal3f wNorm =
            validGeom ? geomN : Normalize(TransformNormalInvT3x4(inv.Data(), ts.geomNormal));
        if (flipDet && validGeom) {
            wNorm = -wNorm;
        }

        Vec3f emission(0.0f);
        int32_t emissiveTexId = -1;
        bool doubleSided = false;
        ResolveMaterialEmission(scene, effMatId, &emission, &emissiveTexId, &doubleSided);
        outAreaLights->push_back(MakeTriangleAreaLight(wv0, wv1, wv2, wNorm, area, ts.uv0, ts.uv1,
                                                       ts.uv2, emission, emissiveTexId,
                                                       doubleSided));
    };

    for (size_t ii = 0; ii < flatInstances.size(); ++ii) {
        const HostInstanceDesc& inst = flatInstances[ii];
        if (inst.blasIdx >= scene.blasMeshes.size()) {
            continue;
        }
        const HostTriangleMesh& bm = scene.blasMeshes[inst.blasIdx];
        const size_t nTris = std::min(bm.geom.size(), bm.shading.size());
        if (nTris == 0u) continue;

        if (inst.materialOverride != kNoMaterialOverride) {
            if (!ResolveMaterialEmission(scene, inst.materialOverride, nullptr, nullptr, nullptr)) {
                allInstLightOffsets_[ii] = kInstLightSuppressed;
                continue;
            }
            allInstLightOffsets_[ii] =
                static_cast<uint32_t>(outAreaLights->size()) | kInstLightAllTrisFlag;
            const Mat4f& xf = inst.objToWorld;
            const Mat4f inv = xf.Inverse();
            const bool flipDet = (xf.Determinant3x3() < 0.0f);
            for (size_t li = 0u; li < nTris; ++li) {
                pushInstTriLight(bm.geom[li], bm.shading[li], xf, inv, flipDet,
                                 inst.materialOverride);
                expandedAreaLightSrcIds_.push_back(bm.shading[li].lightId);
                expandedAreaLightInstVis_.push_back(inst.visibilityMask);
            }
            continue;
        }

        if (blasLightTris[inst.blasIdx].empty()) {
            continue;
        }
        allInstLightOffsets_[ii] = static_cast<uint32_t>(outAreaLights->size());
        const Mat4f& xf = inst.objToWorld;
        const Mat4f inv = xf.Inverse();
        const bool flipDet = (xf.Determinant3x3() < 0.0f);

        for (uint32_t triIdx : blasLightTris[inst.blasIdx]) {
            if (triIdx == 0xFFFFFFFFu || triIdx >= bm.geom.size() || triIdx >= bm.shading.size()) {
                outAreaLights->push_back(GpuAreaLight{});
                expandedAreaLightSrcIds_.push_back(-1);
                expandedAreaLightInstVis_.push_back(inst.visibilityMask);
                continue;
            }
            pushInstTriLight(bm.geom[triIdx], bm.shading[triIdx], xf, inv, flipDet,
                             bm.shading[triIdx].matId);
            expandedAreaLightSrcIds_.push_back(bm.shading[triIdx].lightId);
            expandedAreaLightInstVis_.push_back(inst.visibilityMask);
        }
    }
}

void SceneResource::UpdateInstanceLightOffsets(const SceneData& scene,
                                               const std::vector<HostInstanceDesc>& flatInstances) {
    std::vector<uint32_t> gpuOffsets;
    if (usingOptix_) {
        if (!flatInstances.empty()) {
            const uint32_t userBlasCount = static_cast<uint32_t>(scene.blasMeshes.size());
            for (size_t ii = 0; ii < flatInstances.size(); ++ii) {
                uint32_t bi = flatInstances[ii].blasIdx;
                if (bi >= userBlasCount || scene.blasMeshes[bi].geom.empty()) continue;
                uint32_t off = (ii < allInstLightOffsets_.size()) ? allInstLightOffsets_[ii] : 0u;
                gpuOffsets.push_back(off);
            }
            if (!scene.mesh.geom.empty()) {
                gpuOffsets.push_back(0u);
            }
        }
    } else if (const TwoLevelCWBVHData* tl = accel_.TryTwoLevelHostData()) {
        const auto& tlInsts = tl->instances;
        gpuOffsets.reserve(tlInsts.size());
        for (const GpuInstance& gi : tlInsts) {
            uint32_t off = (gi.instanceId < allInstLightOffsets_.size())
                               ? allInstLightOffsets_[gi.instanceId]
                               : 0u;
            gpuOffsets.push_back(off);
        }
    }

    if (gpuOffsets.empty()) {
        dInstanceLightOffsets_.Free();
    } else {
        dInstanceLightOffsets_.Upload(gpuOffsets);
    }
}

void SceneResource::UpdatePhysicalSkyOrientationAndScale() {
    if (!usePhysicalSky_ || infiniteLightRes_.empty() || !infiniteLightRes_[0]) return;
    const Vec3f effTint = infiniteLightRes_[0]->EffectiveTint();
    const Vec3f worldSunDir = Normalize(
        EnvTransformLightToWorld(infiniteLightRes_[0]->WorldToLight(), basePhysicalSunDir_));
    if (hasSunDisk_) {
        sunDisk_.sunDir = worldSunDir;
        sunDisk_.sunRadiance = baseSunRadiance_ * effTint;
        sunDisk_.power = Luminance(sunDisk_.sunRadiance) * sunDisk_.solidAngle * 0.8f;
        sunDisk_.enabled =
            (Luminance(sunDisk_.sunRadiance) > 0.0f && worldSunDir.y >= 0.0f) ? 1u : 0u;
    }
    if (hasAerialPerspective_) {
        aerialPerspective_.sunDir = worldSunDir;
        aerialPerspective_.sunColor = baseApSunColor_ * effTint;
        dAerialPerspective_.Upload(&aerialPerspective_, 1u);
    }
}

void SceneResource::UpdateLightCategoryProbs() {
    float rScene = 0.5f * Length(worldBounds_.Diagonal());
    if (!std::isfinite(rScene) || rScene < 1e-3f) rScene = 1.0f;

    hostInfiniteLights_.clear();
    for (size_t i = 0u; i < infiniteLightRes_.size(); ++i) {
        const std::unique_ptr<EnvMapResource>& ilRes = infiniteLightRes_[i];
        if (ilRes && ilRes->Valid()) {
            const uint32_t flags =
                (i == 0u && usePhysicalSky_) ? kInfLightPhysicalSky : kInfLightTexEnv;
            hostInfiniteLights_.push_back(ilRes->ToGpuInfiniteLight(0.0f, rScene, flags));
        }
    }
    if (hostInfiniteLights_.empty() && enableSky_ && skyIntensity_ > 0.0f) {
        GpuInfiniteLight skyIl{};
        skyIl.flags = kInfLightProceduralSky;
        skyIl.skyIntensity = skyIntensity_;
        skyIl.tint = Vec3f(1.0f);
        skyIl.power =
            kPi * rScene * rScene * (4.0f * kPi * ProceduralSkyIntegral() * skyIntensity_);
        hostInfiniteLights_.push_back(skyIl);
    }

    double sumInfPower = 0.0;
    for (const GpuInfiniteLight& il : hostInfiniteLights_) {
        sumInfPower += std::max(0.0, static_cast<double>(il.power));
    }
    if (!hostInfiniteLights_.empty()) {
        if (sumInfPower > 0.0) {
            for (GpuInfiniteLight& il : hostInfiniteLights_) {
                il.selectionPmf =
                    static_cast<float>(std::max(0.0, static_cast<double>(il.power)) / sumInfPower);
            }
        } else {
            float uni = 1.0f / static_cast<float>(hostInfiniteLights_.size());
            for (GpuInfiniteLight& il : hostInfiniteLights_) {
                il.selectionPmf = uni;
            }
        }
        dInfiniteLights_.Upload(hostInfiniteLights_);
    } else {
        dInfiniteLights_.Free();
    }

    const bool hasBvh = (lightBvh_.NodeCount() > 0u);
    const bool hasDir = (lightBvh_.DirectionalCount() > 0u);
    const bool hasEnv = !hostInfiniteLights_.empty();
    const bool hasSun = hasSunDisk_ && (sunDisk_.enabled != 0u);
    if (!hasBvh && !hasDir && !hasEnv && !hasSun) {
        probLightBvh_ = 0.0f;
        probDirectional_ = 0.0f;
        probEnv_ = 0.0f;
        probSunDisk_ = 0.0f;
        return;
    }

    const bool hasEmissiveVol =
        (volumes_.EmissiveCellCount() > 0u && volumes_.EmissiveTotalPower() > 0.0f);
    float phiBvh = hasBvh ? std::max(lightBvh_.TotalPower(), 1e-6f) : 0.0f;
    float phiDir = hasDir ? std::max(lightBvh_.ComputeDirectionalPower(rScene), 1e-6f) : 0.0f;
    float phiEnv = hasEnv ? std::max(static_cast<float>(sumInfPower), 1e-6f) : 0.0f;
    float phiSun = hasSun ? std::max(kPi * rScene * rScene * sunDisk_.power, 1e-6f) : 0.0f;
    float phiVol = hasEmissiveVol ? std::max(volumes_.EmissiveTotalPower(), 1e-6f) : 0.0f;
    float totalPhi = phiBvh + phiDir + phiEnv + phiSun + phiVol;
    if (totalPhi <= 0.0f) {
        probLightBvh_ = 0.0f;
        probDirectional_ = 0.0f;
        probEnv_ = 0.0f;
        probSunDisk_ = 0.0f;
        return;
    }

    float pB = hasBvh ? std::max(phiBvh / totalPhi, 1e-4f) : 0.0f;
    float pD = hasDir ? std::max(phiDir / totalPhi, 1e-4f) : 0.0f;
    float pE = hasEnv ? std::max(phiEnv / totalPhi, 1e-4f) : 0.0f;
    float pS = hasSun ? std::max(phiSun / totalPhi, 1e-4f) : 0.0f;
    float pV = hasEmissiveVol ? std::max(phiVol / totalPhi, 1e-4f) : 0.0f;
    float sum = pB + pD + pE + pS + pV;
    probLightBvh_ = hasBvh ? (pB / sum) : 0.0f;
    probDirectional_ = hasDir ? (pD / sum) : 0.0f;
    probEnv_ = hasEnv ? (pE / sum) : 0.0f;
    probSunDisk_ = hasSun ? (pS / sum) : 0.0f;

    if (hasSunDisk_) {
        dSunDisk_.Upload(&sunDisk_, 1u);
    }
}

void SceneResource::BuildSpecularPrims(const SceneData& scene,
                                       const std::vector<HostInstanceDesc>& flatInstances) {
    auto isSmoothSpec = [&](uint32_t mid) -> bool {
        if (mid >= scene.materials.size()) return false;
        const GpuMaterial& mat = scene.materials[mid];
        return (static_cast<MaterialCategory>(mat.category) == MaterialCategory::kGlassMirror &&
                mat.roughness < 0.05f);
    };

    std::vector<GpuSpecularPrim> prims;
    std::vector<double> areas;
    auto pushTri = [&](uint32_t primIdx, uint32_t instIdx, const Point3f& a, const Point3f& b,
                       const Point3f& c) {
        double ax = static_cast<double>(b.x) - static_cast<double>(a.x);
        double ay = static_cast<double>(b.y) - static_cast<double>(a.y);
        double az = static_cast<double>(b.z) - static_cast<double>(a.z);
        double bx = static_cast<double>(c.x) - static_cast<double>(a.x);
        double by = static_cast<double>(c.y) - static_cast<double>(a.y);
        double bz = static_cast<double>(c.z) - static_cast<double>(a.z);
        double cx = ay * bz - az * by;
        double cy = az * bx - ax * bz;
        double cz = ax * by - ay * bx;
        double area = 0.5 * std::sqrt(cx * cx + cy * cy + cz * cz);
        if (area > 0.5 * kMinTriangleArea2) {
            prims.push_back(GpuSpecularPrim{primIdx, instIdx, 0.0f, 0.0f});
            areas.push_back(area);
        }
    };

    if (IsTwoLevel()) {
        if (usingOptix_) {
            const uint32_t userBlasCount = static_cast<uint32_t>(scene.blasMeshes.size());
            const bool hasStatic = !scene.mesh.geom.empty();
            const uint32_t totalBlasSlots = userBlasCount + (hasStatic ? 1u : 0u);
            std::vector<uint32_t> blasTriOffsets(totalBlasSlots, 0u);
            std::vector<uint32_t> blasTriCounts(totalBlasSlots, 0u);
            uint32_t packedSize = 0u;
            for (uint32_t bi = 0u; bi < totalBlasSlots; ++bi) {
                const HostTriangleMesh& mesh =
                    (bi < userBlasCount) ? scene.blasMeshes[bi] : scene.mesh;
                if (mesh.geom.empty()) continue;
                blasTriOffsets[bi] = packedSize;
                blasTriCounts[bi] = static_cast<uint32_t>(mesh.geom.size());
                packedSize += static_cast<uint32_t>(mesh.geom.size());
            }

            std::vector<HostInstanceDesc> allInstances = flatInstances;
            if (hasStatic) {
                allInstances.push_back(HostInstanceDesc{userBlasCount, Mat4f::Identity()});
            }
            uint32_t instId = 0u;
            for (const HostInstanceDesc& desc : allInstances) {
                if (desc.blasIdx >= totalBlasSlots || blasTriCounts[desc.blasIdx] == 0u) {
                    continue;
                }
                const HostTriangleMesh& mesh =
                    (desc.blasIdx < userBlasCount) ? scene.blasMeshes[desc.blasIdx] : scene.mesh;
                uint32_t off = blasTriOffsets[desc.blasIdx];
                for (uint32_t li = 0u; li < static_cast<uint32_t>(mesh.shading.size()); ++li) {
                    uint32_t effMat = (desc.materialOverride != kNoMaterialOverride)
                                          ? desc.materialOverride
                                          : mesh.shading[li].matId;
                    if (!isSmoothSpec(effMat)) continue;
                    const TriGeom& tg = mesh.geom[li];
                    Point3f v0 = desc.objToWorld.TransformPoint(tg.v0);
                    Point3f v1 = desc.objToWorld.TransformPoint(tg.v1);
                    Point3f v2 = desc.objToWorld.TransformPoint(tg.v2);
                    pushTri(off + li, instId, v0, v1, v2);
                }
                ++instId;
            }
        } else if (const TwoLevelCWBVHData* tlPtr = accel_.TryTwoLevelHostData()) {
            const TwoLevelCWBVHData& tl = *tlPtr;
            std::vector<uint32_t> sortedStarts = tl.blasTriOffsets;
            for (const GpuInstance& inst : tl.instances) {
                sortedStarts.push_back(inst.blasTriOffset);
            }
            sortedStarts.push_back(static_cast<uint32_t>(tl.triShading.size()));
            std::sort(sortedStarts.begin(), sortedStarts.end());
            sortedStarts.erase(std::unique(sortedStarts.begin(), sortedStarts.end()),
                               sortedStarts.end());

            std::vector<uint8_t> seenInst;
            for (uint32_t instIdx = 0u; instIdx < static_cast<uint32_t>(tl.instances.size());
                 ++instIdx) {
                const GpuInstance& inst = tl.instances[instIdx];
                if (inst.instanceId >= seenInst.size()) {
                    seenInst.resize(static_cast<size_t>(inst.instanceId) + 1u, 0u);
                }
                if (seenInst[inst.instanceId] != 0u) continue;
                seenInst[inst.instanceId] = 1u;
                uint32_t ovMat = (inst.instanceId < flatInstances.size())
                                     ? flatInstances[inst.instanceId].materialOverride
                                     : kNoMaterialOverride;
                uint32_t triStart = inst.blasTriOffset;
                auto it = std::upper_bound(sortedStarts.begin(), sortedStarts.end(), triStart);
                uint32_t triEnd =
                    (it != sortedStarts.end()) ? *it : static_cast<uint32_t>(tl.triShading.size());
                triEnd = std::min(triEnd, static_cast<uint32_t>(tl.triShading.size()));
                for (uint32_t t = triStart; t < triEnd; ++t) {
                    uint32_t effMat =
                        (ovMat != kNoMaterialOverride) ? ovMat : tl.triShading[t].matId;
                    if (!isSmoothSpec(effMat)) continue;
                    const TriGeom& tg = tl.triGeom[t];
                    Point3f v0 = TransformPoint3x4(inst.objToWorld, tg.v0);
                    Point3f v1 = TransformPoint3x4(inst.objToWorld, tg.v1);
                    Point3f v2 = TransformPoint3x4(inst.objToWorld, tg.v2);
                    pushTri(t, instIdx, v0, v1, v2);
                }
            }
        }
    } else {
        std::vector<TriGeom> deviceGeom;
        std::vector<TriShading> deviceShading;
        const std::vector<TriGeom>* geomPtr = nullptr;
        const std::vector<TriShading>* shadingPtr = nullptr;
        if (usingOptix_) {
            geomPtr = &scene.mesh.geom;
            shadingPtr = &scene.mesh.shading;
        } else if (accel_.HasValidHostMirror()) {
            geomPtr = &accel_.HostReorderedGeom();
            shadingPtr = &accel_.HostReorderedShading();
        } else {
            bool anySmoothSpecMat = false;
            for (uint32_t mid = 0u; mid < static_cast<uint32_t>(scene.materials.size()); ++mid) {
                if (isSmoothSpec(mid)) {
                    anySmoothSpecMat = true;
                    break;
                }
            }
            if (anySmoothSpecMat) {
                accel_.Geometry().DownloadTriangles(&deviceGeom, &deviceShading, nullptr);
                geomPtr = &deviceGeom;
                shadingPtr = &deviceShading;
            }
        }
        if (geomPtr != nullptr && shadingPtr != nullptr) {
            const auto& geomVec = *geomPtr;
            const auto& shadingVec = *shadingPtr;
            const size_t nTris = std::min(geomVec.size(), shadingVec.size());
            const bool dedupBins = (!usingOptix_ && accel_.TemporalBinCount() > 1u);
            std::vector<uint8_t> seenOrig;
            for (size_t i = 0; i < nTris; ++i) {
                if (!isSmoothSpec(shadingVec[i].matId)) continue;
                const TriGeom& tg = geomVec[i];
                if (dedupBins) {
                    if (tg.origTriIdx >= seenOrig.size()) {
                        seenOrig.resize(static_cast<size_t>(tg.origTriIdx) + 1u, 0u);
                    }
                    if (seenOrig[tg.origTriIdx] != 0u) continue;
                    seenOrig[tg.origTriIdx] = 1u;
                }
                pushTri(static_cast<uint32_t>(i), 0xFFFFFFFFu, tg.v0, tg.v1, tg.v2);
            }
        }
    }

    for (uint32_t si = 0u; si < static_cast<uint32_t>(scene.spherePrims.size()); ++si) {
        const GpuSpherePrim& sp = scene.spherePrims[si];
        if (!isSmoothSpec(sp.matId) || sp.radius <= 1e-5f) continue;
        double r = static_cast<double>(sp.radius);
        double area = 4.0 * 3.14159265358979323846 * r * r;
        if (area > 1e-10) {
            prims.push_back(GpuSpecularPrim{si | kSpecPrimSphereFlag, 0xFFFFFFFFu, 0.0f, 0.0f});
            areas.push_back(area);
        }
    }

    specularPrimCount_ = static_cast<uint32_t>(prims.size());
    if (specularPrimCount_ > 0u) {
        double totalArea = 0.0;
        for (double a : areas)
            totalArea += a;
        if (totalArea > 0.0) {
            double running = 0.0;
            for (size_t i = 0; i < prims.size(); ++i) {
                running += areas[i];
                prims[i].pmf = static_cast<float>(areas[i] / totalArea);
                prims[i].areaCdf = static_cast<float>(running / totalArea);
            }
            prims.back().areaCdf = 1.0f;
            dSpecularPrims_.Upload(prims);
        } else {
            specularPrimCount_ = 0u;
            dSpecularPrims_.Free();
        }
    } else {
        dSpecularPrims_.Free();
    }
}

void SceneResource::UpdateMaterials(const SceneData& scene) {
    std::vector<GpuMaterial> mats = scene.materials;
    for (const HostProceduralMaterialBinding& b : scene.proceduralBindings) {
        if (b.matId < mats.size()) {
            mats[b.matId].flags |= kMatFlagProcedural;
            if (b.channelNode[static_cast<size_t>(ProceduralChannel::kOpacity)] >= 0 &&
                (mats[b.matId].flags & (kMatFlagAlphaMask | kMatFlagAlphaBlend)) == 0u) {
                mats[b.matId].flags |= kMatFlagAlphaMask;
            }
        }
    }
    if (!scene.materialExt.empty()) {
        std::vector<GpuMaterialExt> exts = scene.materialExt;
        GpuMaterialExt defExt{};
        InitDefaultMaterialExt(&defExt);
        if (exts.size() < mats.size()) {
            exts.resize(mats.size(), defExt);
        }
        for (size_t i = 0; i < mats.size(); ++i) {
            if (MaterialExtHasNonDefault(exts[i])) {
                mats[i].flags |= kMatFlagHasExt;
            }
            if (mats[i].type == static_cast<uint32_t>(MaterialType::kPrincipled)) {
                const bool hasTrans = (exts[i].transmissionWeight > 0.0f) ||
                                      (exts[i].subsurfaceWeight > 0.0f) ||
                                      (exts[i].diffuseTransmissionWeight > 0.0f) ||
                                      (exts[i].diffuseTransmissionTexId >= 0) ||
                                      (ResolveTransmissionTexId(mats[i], &exts[i]) >= 0);
                if (hasTrans) {
                    mats[i].category = static_cast<uint32_t>(MaterialCategory::kSpecial);
                }
            }
        }
        dMaterialExt_.Upload(exts);
    } else {
        dMaterialExt_.Free();
    }
    for (GpuMaterial& m : mats) {
        if (m.type == static_cast<uint32_t>(MaterialType::kMix) ||
            m.type == static_cast<uint32_t>(MaterialType::kInterface)) {
            m.category = static_cast<uint32_t>(MaterialCategory::kSpecial);
        }
    }
    dMaterials_.Upload(mats);
    hasMatte_ = false;
    hasGlossy_ = false;
    hasGlassMirror_ = false;
    hasSpecial_ = false;
    hasSubsurface_ = false;
    hasHoldoutMaterials_ = false;
    hasShadowCatcherMaterials_ = false;
    hasInterfaceMaterials_ = false;
    hasAbsorbingDielectrics_ = false;
    hasMultiPriorityDielectrics_ = false;
    bool seenDielectricPrio = false;
    uint32_t firstDielectricPrio = 0u;
    for (const GpuMaterial& m : mats) {
        auto cat = static_cast<MaterialCategory>(m.category);
        if (cat == MaterialCategory::kMatte) {
            hasMatte_ = true;
        } else if (cat == MaterialCategory::kGlossy) {
            hasGlossy_ = true;
        } else if (cat == MaterialCategory::kGlassMirror) {
            hasGlassMirror_ = true;
        } else {
            hasSpecial_ = true;
        }
        if (m.type == static_cast<uint32_t>(MaterialType::kSubsurface)) {
            hasSubsurface_ = true;
        }
        if ((m.flags & kMatFlagHoldout) != 0u) {
            hasHoldoutMaterials_ = true;
        }
        if ((m.flags & kMatFlagShadowCatcher) != 0u) {
            hasShadowCatcherMaterials_ = true;
        }
        if (m.type == static_cast<uint32_t>(MaterialType::kInterface)) {
            hasInterfaceMaterials_ = true;
        }
        if (MaxComponent(m.attenuationSigma) > 0.0f) {
            hasAbsorbingDielectrics_ = true;
        }
        const bool isTransmissiveDielectric =
            (m.type == static_cast<uint32_t>(MaterialType::kGlass)) ||
            (m.type == static_cast<uint32_t>(MaterialType::kSubsurface)) ||
            (m.type == static_cast<uint32_t>(MaterialType::kLayered)) ||
            (m.type == static_cast<uint32_t>(MaterialType::kMix)) ||
            (m.type == static_cast<uint32_t>(MaterialType::kPrincipled) &&
             cat == MaterialCategory::kSpecial);
        if (isTransmissiveDielectric) {
            if (!seenDielectricPrio) {
                seenDielectricPrio = true;
                firstDielectricPrio = m.dielectricPriority;
            } else if (m.dielectricPriority != firstDielectricPrio) {
                hasMultiPriorityDielectrics_ = true;
            }
        }
    }
}

void SceneResource::UpdateEnvironmentAndSky(const SceneData& scene, bool finalizeDerived) {
    infiniteLightRes_.clear();
    usePhysicalSky_ = false;
    hasSunDisk_ = false;
    hasAerialPerspective_ = false;
    sunDisk_ = GpuSunDisk{};
    aerialPerspective_ = GpuAerialPerspective{};
    dSunDisk_.Free();
    dAerialPerspective_.Free();
    dTransLut_.Free();
    dMultiScatterLut_.Free();

    if (scene.usePhysicalSky) {
        HillaireSkyData skyData;
        GenerateHillaireSkyData(scene.physicalSky, &skyData);
        const Mat4f skyL2W = Mat4f::FromEulerZYX(scene.physicalSky.envRotEulerDeg);
        auto skyRes = std::make_unique<EnvMapResource>();
        skyRes->BuildAndUpload(skyData.skyEnv, scene.physicalSky.envIntensity,
                               scene.physicalSky.envRotDeg, scene.physicalSky.envTint, &skyL2W);
        if (skyRes->Valid()) {
            usePhysicalSky_ = true;
            infiniteLightRes_.push_back(std::move(skyRes));
            dTransLut_.Upload(skyData.transLut);
            dMultiScatterLut_.Upload(skyData.multiScatterLut);
            basePhysicalSunDir_ = skyData.sunDisk.sunDir;
            baseSunRadiance_ = skyData.sunDisk.sunRadiance;
            sunDisk_ = skyData.sunDisk;
            hasSunDisk_ = (sunDisk_.enabled != 0u);
            aerialPerspective_ = skyData.aerialPerspective;
            aerialPerspective_.transmittanceLut = dTransLut_.Data();
            aerialPerspective_.multiScatterLut = dMultiScatterLut_.Data();
            baseApSunColor_ = aerialPerspective_.sunColor;
            hasAerialPerspective_ = (aerialPerspective_.enabled != 0u);
            UpdatePhysicalSkyOrientationAndScale();
        }
    }

    for (const HostInfiniteLight& il : scene.infiniteLights) {
        if (il.envMap.width == 0u || il.envMap.height == 0u) continue;
        auto res = std::make_unique<EnvMapResource>();
        const Mat4f euler = Mat4f::FromEulerZYX(il.rotEulerDeg);
        const Mat4f l2w = il.hasMatrix ? (il.lightToWorld * euler) : euler;
        res->BuildAndUpload(il.envMap, il.intensity, il.rotDeg, il.tint, &l2w);
        if (res->Valid()) {
            infiniteLightRes_.push_back(std::move(res));
        }
    }

    portalCount_ = static_cast<uint32_t>(scene.portals.size());
    if (portalCount_ > 0u) {
        dPortals_.Upload(scene.portals);
    } else {
        dPortals_.Free();
    }

    enableSky_ = scene.enableSky;
    skyIntensity_ = scene.skyIntensity;

    if (finalizeDerived) {
        UpdateLightCategoryProbs();
        UploadPassResources(scene);
    }
}

void SceneResource::UpdateMedia(const SceneData& scene, bool finalizeDerived) {
    mediumCount_ = static_cast<uint32_t>(scene.media.size());
    cameraMediumId_ =
        (scene.cameraMediumId >= 0 && static_cast<uint32_t>(scene.cameraMediumId) < mediumCount_)
            ? scene.cameraMediumId
            : -1;
    hasMeshBoundedMedia_ = false;
    for (const GpuMedium& med : scene.media) {
        if (med.isMeshBounded != 0u) {
            hasMeshBoundedMedia_ = true;
            break;
        }
    }
    if (!hasMeshBoundedMedia_) {
        for (const GpuMaterialExt& ext : scene.materialExt) {
            if (ext.insideMediumId >= 0 || ext.outsideMediumId >= 0) {
                hasMeshBoundedMedia_ = true;
                break;
            }
        }
    }
    if (mediumCount_ > 0u || hasInterfaceMaterials_ || hasMeshBoundedMedia_ ||
        cameraMediumId_ >= 0) {
        std::vector<GpuMedium> resolvedMedia;
        volumes_.BuildAndUpload(scene.volumes, scene.media, scene.mediumTransforms, &resolvedMedia,
                                cameraMediumId_, hasInterfaceMaterials_, hasMeshBoundedMedia_);
        if (!resolvedMedia.empty()) {
            dMedia_.Upload(resolvedMedia);
        } else {
            dMedia_.Free();
        }
    } else {
        volumes_.Clear();
        dMedia_.Free();
    }

    if (finalizeDerived) {
        UpdateLightCategoryProbs();
    }
}

void SceneResource::Build(const SceneData& scene, uint32_t maxTextureDim,
                          const std::string& bvhCachePath, RayTraceBackend requestedBackend,
                          bool useGpuLbvh) {
    RebuildAccel(scene, bvhCachePath, requestedBackend, useGpuLbvh, false);
    UpdateMaterials(scene);
    textures_.BuildAndUpload(scene.textures, maxTextureDim);
    UpdateEnvironmentAndSky(scene, false);
    UpdateMedia(scene, false);

    UpdateLightCategoryProbs();
    UploadPassResources(scene);

    std::vector<HostInstanceDesc> flatInstances;
    FlattenInstanceHierarchies(scene, &flatInstances);
    BuildSpecularPrims(scene, flatInstances);

    CompiledProceduralGraphs compiledProc;
    std::string procErr;
    hasProcRes_ = false;
    maxProcLiveRegs_ = 0u;
    hasProcOpacity_ = false;
    hostProcRes_ = GpuProceduralResources{};
    if (!CompileProceduralSceneGraphs(scene, &compiledProc, &procErr, false)) {
        std::fprintf(stderr, "Failed to compile procedural shader graph: %s\n", procErr.c_str());
        compiledProc = CompiledProceduralGraphs{};
    }
    if (compiledProc.hasAnyProcedural) {
        if (!compiledProc.ops.empty()) {
            dProcOps_.Upload(compiledProc.ops);
        } else {
            dProcOps_.Free();
        }
        if (!compiledProc.rampStops.empty()) {
            dProcRampStops_.Upload(compiledProc.rampStops);
        } else {
            dProcRampStops_.Free();
        }
        dProcGraphs_.Upload(compiledProc.graphs);
        dProcMatToGraph_.Upload(compiledProc.matToGraph);

        std::vector<uint32_t> packedTriAo;
        std::vector<uint32_t> instAoOffsets;
        if (compiledProc.hasAo &&
            BakeSceneTriangleAoEmbree(scene, EstimateProceduralAoRadius(scene), &packedTriAo,
                                      !flatInstances.empty() ? &instAoOffsets : nullptr) &&
            !packedTriAo.empty()) {
            dProcTriAo_.Upload(packedTriAo);
            if (!instAoOffsets.empty()) {
                dProcInstAoOffsets_.Upload(instAoOffsets);
            } else {
                dProcInstAoOffsets_.Free();
            }
        } else {
            dProcTriAo_.Free();
            dProcInstAoOffsets_.Free();
        }

        hostProcRes_.ops = dProcOps_.Data();
        hostProcRes_.rampStops = dProcRampStops_.Data();
        hostProcRes_.graphs = dProcGraphs_.Data();
        hostProcRes_.matToGraph = dProcMatToGraph_.Data();
        hostProcRes_.triCornerAo = dProcTriAo_.Data();
        hostProcRes_.instAoOffsets = dProcInstAoOffsets_.Data();
        hostProcRes_.scratchSlots = nullptr;
        hostProcRes_.triVertexExtra =
            (usingOptix_ ? optix_.Geometry() : accel_.Geometry()).TriVertexExtraData();
        hostProcRes_.padProcPtr0 = 0u;
        hostProcRes_.opCount = static_cast<uint32_t>(compiledProc.ops.size());
        hostProcRes_.rampStopCount = static_cast<uint32_t>(compiledProc.rampStops.size());
        hostProcRes_.graphCount = static_cast<uint32_t>(compiledProc.graphs.size());
        hostProcRes_.matToGraphCount = static_cast<uint32_t>(compiledProc.matToGraph.size());
        hostProcRes_.triCornerAoCount = static_cast<uint32_t>(packedTriAo.size());
        hostProcRes_.instAoOffsetCount = static_cast<uint32_t>(instAoOffsets.size());
        hostProcRes_.maxLiveRegs = compiledProc.maxLiveRegs;
        hostProcRes_.scratchStride = compiledProc.maxLiveRegs;
        hostProcRes_.hasAo = (!packedTriAo.empty()) ? 1u : 0u;
        hostProcRes_.scratchSlotCount = 0u;

        std::vector<GpuProceduralResources> resVec(1u, hostProcRes_);
        dProcRes_.Upload(resVec);
        hasProcRes_ = true;
        maxProcLiveRegs_ = compiledProc.maxLiveRegs;
        hasProcOpacity_ = compiledProc.hasOpacity;
    } else {
        dProcOps_.Free();
        dProcRampStops_.Free();
        dProcGraphs_.Free();
        dProcMatToGraph_.Free();
        dProcTriAo_.Free();
        dProcInstAoOffsets_.Free();
        dProcRes_.Free();
    }

    dRgb2SpecLut_.Upload(kRgb2SpecLutHost, kRgb2SpecLutFloats);
    dDielectricELut_.Upload(kDielectricELutHost, kDielectricLutFloats);
    dDielectricEAvgLut_.Upload(kDielectricEAvgHost, kDielectricAvgFloats);
    dSheenLtcLut_.Upload(kSheenLtcLutHost, kSheenLtcFloats);

    spectralCurveCount_ = static_cast<uint32_t>(scene.spectralCurves.size());
    if (spectralCurveCount_ > 0u) {
        dSpectralCurves_.Upload(scene.spectralCurves);
    } else {
        dSpectralCurves_.Free();
    }
    if (!scene.spdSamples.empty()) {
        dSpdSamples_.Upload(scene.spdSamples);
    } else {
        dSpdSamples_.Free();
    }
    materialSpectralCount_ = static_cast<uint32_t>(scene.materialSpectral.size());
    if (materialSpectralCount_ > 0u) {
        dMaterialSpectral_.Upload(scene.materialSpectral);
    } else {
        dMaterialSpectral_.Free();
    }
}

void SceneResource::UploadPassResources(const SceneData& scene) {
    {
        std::vector<HostInstanceDesc> flatInstances;
        FlattenInstanceHierarchies(scene, &flatInstances);
        std::set<uint32_t> presentObjIds;
        for (const TriShading& ts : scene.mesh.shading) {
            uint32_t oid = (ts.objectId != 0u) ? ts.objectId : (ts.matId + 1u);
            presentObjIds.insert(oid);
        }
        for (size_t i = 0u; i < flatInstances.size(); ++i) {
            uint32_t oid = (flatInstances[i].objectIdOverride != 0xFFFFFFFFu)
                               ? flatInstances[i].objectIdOverride
                               : static_cast<uint32_t>(i + 1u);
            presentObjIds.insert(oid);
        }
        for (const GpuSpherePrim& sp : scene.spherePrims) {
            presentObjIds.insert(sp.matId + 1u);
        }
        for (const GpuAnalyticPrim& ap : scene.analyticPrims) {
            uint32_t oid = (ap.objectId != 0u) ? ap.objectId : (ap.matId + 1u);
            presentObjIds.insert(oid);
        }
        for (size_t i = 0u; i < scene.curves.size(); ++i) {
            uint32_t extOid = (i < scene.curveExts.size()) ? scene.curveExts[i].objectId : 0u;
            uint32_t oid = (extOid != 0u) ? extOid : (scene.curves[i].matId + 1u);
            presentObjIds.insert(oid);
        }
        for (size_t i = 0u; i < scene.objectNames.size(); ++i) {
            if (!scene.objectNames[i].empty()) {
                presentObjIds.insert(static_cast<uint32_t>(i));
            }
        }
        uint32_t maxDenseObj = 0u;
        for (uint32_t oid : presentObjIds) {
            if (oid < 65536u && oid + 1u > maxDenseObj) {
                maxDenseObj = oid + 1u;
            }
        }
        std::vector<uint32_t> objHashes(maxDenseObj, 0u);
        for (uint32_t oid = 0u; oid < maxDenseObj; ++oid) {
            std::string nm = (oid < scene.objectNames.size() && !scene.objectNames[oid].empty())
                                 ? scene.objectNames[oid]
                                 : ("object_" + std::to_string(oid));
            objHashes[oid] = CryptoHashToFloatBits(
                CryptoMurmurHash3_32(nm.data(), static_cast<uint32_t>(nm.size()), 0u));
        }
        if (!objHashes.empty()) {
            dObjectCryptoHashes_.Upload(objHashes);
        } else {
            dObjectCryptoHashes_.Free();
        }
        cryptoObjEntries_.clear();
        std::unordered_set<std::string> seenObjNames;
        for (uint32_t oid : presentObjIds) {
            std::string nm = (oid < scene.objectNames.size() && !scene.objectNames[oid].empty())
                                 ? scene.objectNames[oid]
                                 : ("object_" + std::to_string(oid));
            if (!seenObjNames.insert(nm).second) continue;
            uint32_t h = (oid < objHashes.size())
                             ? objHashes[oid]
                             : CryptoHashToFloatBits(CryptoMurmurHash3_32(
                                   nm.data(), static_cast<uint32_t>(nm.size()), 0u));
            cryptoObjEntries_.emplace_back(std::move(nm), h);
        }
        for (size_t i = 0u; i < scene.punctualLights.size(); ++i) {
            auto pType = static_cast<PunctualLightType>(scene.punctualLights[i].type);
            if (pType != PunctualLightType::kSphere && pType != PunctualLightType::kDisk &&
                pType != PunctualLightType::kQuad) {
                continue;
            }
            std::string nm = "light_" + std::to_string(i);
            if (!seenObjNames.insert(nm).second) continue;
            uint32_t h = CryptoHashToFloatBits(
                CryptoMurmurHash3_32(nm.data(), static_cast<uint32_t>(nm.size()), 0u));
            cryptoObjEntries_.emplace_back(std::move(nm), h);
        }

        const uint32_t matCount =
            static_cast<uint32_t>(std::max(scene.materials.size(), scene.materialNames.size()));
        std::vector<uint32_t> matHashes(matCount, 0u);
        cryptoMatEntries_.clear();
        std::unordered_set<std::string> seenMatNames;
        for (uint32_t mid = 0u; mid < matCount; ++mid) {
            std::string nm = (mid < scene.materialNames.size() && !scene.materialNames[mid].empty())
                                 ? scene.materialNames[mid]
                                 : ("material_" + std::to_string(mid));
            uint32_t h = CryptoHashToFloatBits(
                CryptoMurmurHash3_32(nm.data(), static_cast<uint32_t>(nm.size()), 0u));
            matHashes[mid] = h;
            if (seenMatNames.insert(nm).second) {
                cryptoMatEntries_.emplace_back(std::move(nm), h);
            }
        }
        if (!matHashes.empty()) {
            dMaterialCryptoHashes_.Upload(matHashes);
        } else {
            dMaterialCryptoHashes_.Free();
        }
    }

    auto hasNonDefault = [](const auto& v, auto defVal) {
        for (const auto& m : v) {
            if (m != defVal) return true;
        }
        return false;
    };

    auto remapInfiniteTable = [&](const auto& src, auto defVal) {
        using ElemT = typename std::decay_t<decltype(src)>::value_type;
        std::vector<ElemT> out;
        if (!hasNonDefault(src, defVal) || hostInfiniteLights_.empty()) {
            return out;
        }
        out.assign(hostInfiniteLights_.size(), defVal);
        if (usePhysicalSky_) {
            if (!src.empty()) out[0] = src[0];
            size_t dstSlot = 1u;
            for (size_t k = 0u; k < scene.infiniteLights.size() && dstSlot < out.size(); ++k) {
                if (scene.infiniteLights[k].envMap.width == 0u ||
                    scene.infiniteLights[k].envMap.height == 0u) {
                    continue;
                }
                const size_t srcIdx = k + 1u;
                if (srcIdx < src.size()) out[dstSlot] = src[srcIdx];
                ++dstSlot;
            }
        } else if (!scene.infiniteLights.empty()) {
            size_t dstSlot = 0u;
            for (size_t k = 0u; k < scene.infiniteLights.size() && dstSlot < out.size(); ++k) {
                if (scene.infiniteLights[k].envMap.width == 0u ||
                    scene.infiniteLights[k].envMap.height == 0u) {
                    continue;
                }
                if (k < src.size()) out[dstSlot] = src[k];
                ++dstSlot;
            }
        } else if (!src.empty()) {
            out[0] = src[0];
        }
        return out;
    };

    lightGroupNames_.clear();
    for (size_t i = 0u; i < scene.lightGroupNames.size() && i < kMaxLightGroups; ++i) {
        lightGroupNames_.push_back(scene.lightGroupNames[i].empty() ? ("group_" + std::to_string(i))
                                                                    : scene.lightGroupNames[i]);
    }
    if (lightGroupNames_.empty()) {
        lightGroupNames_.emplace_back("default");
    }
    uint32_t maxGrp = 0u;
    auto scanMaxGrp = [&](const std::vector<uint8_t>& v) {
        for (uint8_t g : v) {
            if (g<kMaxLightGroups&& static_cast<uint32_t>(g)> maxGrp) {
                maxGrp = g;
            }
        }
    };
    scanMaxGrp(scene.areaLightGroups);
    scanMaxGrp(scene.punctualLightGroups);
    scanMaxGrp(scene.infiniteLightGroups);
    while (lightGroupNames_.size() <= maxGrp && lightGroupNames_.size() < kMaxLightGroups) {
        lightGroupNames_.push_back("group_" + std::to_string(lightGroupNames_.size()));
    }

    auto expandAreaTable = [&](const auto& src, auto defVal) {
        using ElemT = typename std::decay_t<decltype(src)>::value_type;
        if (!hasNonDefault(src, defVal)) {
            return std::vector<ElemT>{};
        }
        if (expandedAreaLightSrcIds_.empty()) {
            return src;
        }
        const size_t total = std::max(src.size(), expandedAreaLightSrcIds_.size());
        std::vector<ElemT> out(total, defVal);
        for (size_t i = 0u; i < total; ++i) {
            if (i < src.size()) {
                out[i] = src[i];
            } else if (i < expandedAreaLightSrcIds_.size()) {
                int32_t srcId = expandedAreaLightSrcIds_[i];
                if (srcId >= 0 && static_cast<size_t>(srcId) < src.size()) {
                    out[i] = src[static_cast<size_t>(srcId)];
                }
            }
        }
        return out;
    };

    std::vector<uint8_t> gpuAreaGroups = expandAreaTable(scene.areaLightGroups, uint8_t{0u});
    const bool hasAreaGroups = hasNonDefault(gpuAreaGroups, uint8_t{0u});
    const bool hasPunctGroups = hasNonDefault(scene.punctualLightGroups, uint8_t{0u});
    std::vector<uint8_t> gpuInfGroups = remapInfiniteTable(scene.infiniteLightGroups, uint8_t{0u});
    const bool hasInfGroups = hasNonDefault(gpuInfGroups, uint8_t{0u});
    hasLightGroups_ =
        hasAreaGroups || hasPunctGroups || hasInfGroups || (lightGroupNames_.size() > 1u);

    std::vector<uint8_t> gpuAreaVisMasks = expandAreaTable(scene.areaLightVisMasks, kVisAll);
    if (hasNonDefault(expandedAreaLightInstVis_, kVisAll)) {
        if (gpuAreaVisMasks.size() < expandedAreaLightInstVis_.size()) {
            gpuAreaVisMasks.resize(expandedAreaLightInstVis_.size(), kVisAll);
        }
        for (size_t i = 0u; i < expandedAreaLightInstVis_.size(); ++i) {
            gpuAreaVisMasks[i] =
                static_cast<uint8_t>(gpuAreaVisMasks[i] & expandedAreaLightInstVis_[i]);
        }
    }
    const bool hasObjVis = hasNonDefault(scene.objectVisMasks, kVisAll);
    const bool hasAreaVis = hasNonDefault(gpuAreaVisMasks, kVisAll);
    const bool hasPunctVis = hasNonDefault(scene.punctualLightVisMasks, kVisAll);
    std::vector<uint8_t> gpuInfVisMasks = remapInfiniteTable(scene.infiniteLightVisMasks, kVisAll);
    const bool hasInfVis = hasNonDefault(gpuInfVisMasks, kVisAll);

    std::vector<uint64_t> gpuAreaLightLinks =
        expandAreaTable(scene.areaLightLinkMasks, kDefaultLinkMask);
    const bool hasObjLightLinks = hasNonDefault(scene.objectLightLinkBits, kDefaultLinkBit);
    const bool hasAreaLightLinks = hasNonDefault(gpuAreaLightLinks, kDefaultLinkMask);
    const bool hasPunctLightLinks = hasNonDefault(scene.punctualLightLinkMasks, kDefaultLinkMask);
    std::vector<uint64_t> gpuInfLightLinks =
        remapInfiniteTable(scene.infiniteLightLinkMasks, kDefaultLinkMask);
    const bool hasInfLightLinks = hasNonDefault(gpuInfLightLinks, kDefaultLinkMask);
    hasLightLinks_ =
        hasObjLightLinks || hasAreaLightLinks || hasPunctLightLinks || hasInfLightLinks;

    std::vector<uint64_t> gpuAreaShadowLinks =
        expandAreaTable(scene.areaShadowLinkMasks, kDefaultLinkMask);
    const bool hasObjShadowLinks = hasNonDefault(scene.objectShadowLinkBits, kDefaultLinkBit);
    const bool hasAreaShadowLinks = hasNonDefault(gpuAreaShadowLinks, kDefaultLinkMask);
    const bool hasPunctShadowLinks = hasNonDefault(scene.punctualShadowLinkMasks, kDefaultLinkMask);
    std::vector<uint64_t> gpuInfShadowLinks =
        remapInfiniteTable(scene.infiniteShadowLinkMasks, kDefaultLinkMask);
    const bool hasInfShadowLinks = hasNonDefault(gpuInfShadowLinks, kDefaultLinkMask);
    hasShadowLinks_ =
        hasObjShadowLinks || hasAreaShadowLinks || hasPunctShadowLinks || hasInfShadowLinks;

    if (!hasObjVis && !hasAreaVis && !hasPunctVis && !hasInfVis && !hasLightLinks_ &&
        !hasShadowLinks_ && !hasLightGroups_) {
        dObjectVisMasks_.Free();
        dAreaLightVisMasks_.Free();
        dPunctualLightVisMasks_.Free();
        dInfiniteLightVisMasks_.Free();
        dObjectLightLinkBits_.Free();
        dObjectShadowLinkBits_.Free();
        dAreaLightLinkMasks_.Free();
        dAreaShadowLinkMasks_.Free();
        dPunctualLightLinkMasks_.Free();
        dPunctualShadowLinkMasks_.Free();
        dInfiniteLightLinkMasks_.Free();
        dInfiniteShadowLinkMasks_.Free();
        dAreaLightGroups_.Free();
        dPunctualLightGroups_.Free();
        dInfiniteLightGroups_.Free();
        dPassRes_.Free();
        hasPassRes_ = false;
        return;
    }

    GpuPassResources desc{};
    if (hasObjVis) {
        dObjectVisMasks_.Upload(scene.objectVisMasks);
        desc.objectVisMasks = dObjectVisMasks_.Data();
        desc.objectVisMaskCount = static_cast<uint32_t>(scene.objectVisMasks.size());
        desc.passFlags |= kPassFlagHasObjectVis;
    } else {
        dObjectVisMasks_.Free();
    }
    if (hasAreaVis) {
        dAreaLightVisMasks_.Upload(gpuAreaVisMasks);
        desc.areaLightVisMasks = dAreaLightVisMasks_.Data();
        desc.areaLightVisMaskCount = static_cast<uint32_t>(gpuAreaVisMasks.size());
        desc.passFlags |= kPassFlagHasLightVis;
    } else {
        dAreaLightVisMasks_.Free();
    }
    if (hasPunctVis) {
        dPunctualLightVisMasks_.Upload(scene.punctualLightVisMasks);
        desc.punctualLightVisMasks = dPunctualLightVisMasks_.Data();
        desc.punctualLightVisMaskCount = static_cast<uint32_t>(scene.punctualLightVisMasks.size());
        desc.passFlags |= kPassFlagHasLightVis;
    } else {
        dPunctualLightVisMasks_.Free();
    }
    if (hasInfVis) {
        dInfiniteLightVisMasks_.Upload(gpuInfVisMasks);
        desc.infiniteLightVisMasks = dInfiniteLightVisMasks_.Data();
        desc.infiniteLightVisMaskCount = static_cast<uint32_t>(gpuInfVisMasks.size());
        desc.passFlags |= kPassFlagHasLightVis;
    } else {
        dInfiniteLightVisMasks_.Free();
    }

    if (hasObjLightLinks) {
        dObjectLightLinkBits_.Upload(scene.objectLightLinkBits);
        desc.objectLightLinkBits = dObjectLightLinkBits_.Data();
        desc.objectLightLinkCount = static_cast<uint32_t>(scene.objectLightLinkBits.size());
    } else {
        dObjectLightLinkBits_.Free();
    }
    if (hasAreaLightLinks) {
        dAreaLightLinkMasks_.Upload(gpuAreaLightLinks);
        desc.areaLightLinkMasks = dAreaLightLinkMasks_.Data();
        desc.areaLightLinkCount = static_cast<uint32_t>(gpuAreaLightLinks.size());
    } else {
        dAreaLightLinkMasks_.Free();
    }
    if (hasPunctLightLinks) {
        dPunctualLightLinkMasks_.Upload(scene.punctualLightLinkMasks);
        desc.punctualLightLinkMasks = dPunctualLightLinkMasks_.Data();
        desc.punctualLightLinkCount = static_cast<uint32_t>(scene.punctualLightLinkMasks.size());
    } else {
        dPunctualLightLinkMasks_.Free();
    }
    if (hasInfLightLinks) {
        dInfiniteLightLinkMasks_.Upload(gpuInfLightLinks);
        desc.infiniteLightLinkMasks = dInfiniteLightLinkMasks_.Data();
        desc.infiniteLightLinkCount = static_cast<uint32_t>(gpuInfLightLinks.size());
    } else {
        dInfiniteLightLinkMasks_.Free();
    }
    if (hasLightLinks_) {
        desc.passFlags |= kPassFlagHasLightLinks;
    }

    if (hasObjShadowLinks) {
        dObjectShadowLinkBits_.Upload(scene.objectShadowLinkBits);
        desc.objectShadowLinkBits = dObjectShadowLinkBits_.Data();
        desc.objectShadowLinkCount = static_cast<uint32_t>(scene.objectShadowLinkBits.size());
    } else {
        dObjectShadowLinkBits_.Free();
    }
    if (hasAreaShadowLinks) {
        dAreaShadowLinkMasks_.Upload(gpuAreaShadowLinks);
        desc.areaShadowLinkMasks = dAreaShadowLinkMasks_.Data();
        desc.areaShadowLinkCount = static_cast<uint32_t>(gpuAreaShadowLinks.size());
    } else {
        dAreaShadowLinkMasks_.Free();
    }
    if (hasPunctShadowLinks) {
        dPunctualShadowLinkMasks_.Upload(scene.punctualShadowLinkMasks);
        desc.punctualShadowLinkMasks = dPunctualShadowLinkMasks_.Data();
        desc.punctualShadowLinkCount = static_cast<uint32_t>(scene.punctualShadowLinkMasks.size());
    } else {
        dPunctualShadowLinkMasks_.Free();
    }
    if (hasInfShadowLinks) {
        dInfiniteShadowLinkMasks_.Upload(gpuInfShadowLinks);
        desc.infiniteShadowLinkMasks = dInfiniteShadowLinkMasks_.Data();
        desc.infiniteShadowLinkCount = static_cast<uint32_t>(gpuInfShadowLinks.size());
    } else {
        dInfiniteShadowLinkMasks_.Free();
    }
    if (hasShadowLinks_) {
        desc.passFlags |= kPassFlagHasShadowLinks;
    }

    if (hasAreaGroups) {
        dAreaLightGroups_.Upload(gpuAreaGroups);
        desc.areaLightGroups = dAreaLightGroups_.Data();
        desc.areaLightGroupCount = static_cast<uint32_t>(gpuAreaGroups.size());
    } else {
        dAreaLightGroups_.Free();
    }
    if (hasPunctGroups) {
        dPunctualLightGroups_.Upload(scene.punctualLightGroups);
        desc.punctualLightGroups = dPunctualLightGroups_.Data();
        desc.punctualLightGroupCount = static_cast<uint32_t>(scene.punctualLightGroups.size());
    } else {
        dPunctualLightGroups_.Free();
    }
    if (hasInfGroups) {
        dInfiniteLightGroups_.Upload(gpuInfGroups);
        desc.infiniteLightGroups = dInfiniteLightGroups_.Data();
        desc.infiniteLightGroupCount = static_cast<uint32_t>(gpuInfGroups.size());
    } else {
        dInfiniteLightGroups_.Free();
    }
    if (hasLightGroups_) {
        desc.lightGroupCount = static_cast<uint32_t>(lightGroupNames_.size());
        desc.passFlags |= kPassFlagHasLightGroups;
    }

    dPassRes_.Upload(&desc, 1u);
    hasPassRes_ = true;
}

std::string SceneResource::BuildCryptomatteManifestJson(bool isMaterial) const {
    const auto& entries = isMaterial ? cryptoMatEntries_ : cryptoObjEntries_;
    std::string json = "{";
    for (size_t i = 0u; i < entries.size(); ++i) {
        if (i > 0u) json += ",";
        json += "\"";
        for (char ch : entries[i].first) {
            if (ch == '"' || ch == '\\') json += '\\';
            json += ch;
        }
        char hexBuf[16];
        std::snprintf(hexBuf, sizeof(hexBuf), "\":\"%08x\"", entries[i].second);
        json += hexBuf;
    }
    json += "}";
    return json;
}

void SceneResource::SetEnvMap(const HostEnvMap& env, float intensity, float rotDeg) {
    usePhysicalSky_ = false;
    hasSunDisk_ = false;
    hasAerialPerspective_ = false;
    dSunDisk_.Free();
    dAerialPerspective_.Free();
    dTransLut_.Free();
    dMultiScatterLut_.Free();
    if (env.width > 0 && env.height > 0) {
        auto res = std::make_unique<EnvMapResource>();
        res->BuildAndUpload(env, intensity, rotDeg);
        if (res->Valid()) {
            if (infiniteLightRes_.empty()) {
                infiniteLightRes_.push_back(std::move(res));
            } else {
                infiniteLightRes_[0] = std::move(res);
            }
        }
    } else if (!infiniteLightRes_.empty()) {
        infiniteLightRes_.erase(infiniteLightRes_.begin());
    }
    UpdateLightCategoryProbs();
}

void SceneResource::SetEnvIntensity(float intensity) {
    if (infiniteLightRes_.empty() || !infiniteLightRes_[0]) return;
    infiniteLightRes_[0]->SetIntensity(intensity);
    UpdatePhysicalSkyOrientationAndScale();
    UpdateLightCategoryProbs();
}

void SceneResource::SetEnvRotationDeg(float rotDeg) {
    if (infiniteLightRes_.empty() || !infiniteLightRes_[0]) return;
    infiniteLightRes_[0]->SetRotationDeg(rotDeg);
    UpdatePhysicalSkyOrientationAndScale();
    UpdateLightCategoryProbs();
}

size_t SceneResource::EnvVramBytes() const {
    size_t total = 0u;
    for (const std::unique_ptr<EnvMapResource>& ilRes : infiniteLightRes_) {
        if (ilRes) total += ilRes->VramBytes();
    }
    return total;
}

DeviceSceneView SceneResource::View() const {
    DeviceSceneView v;
    const DeviceGeometryStore& geom = usingOptix_ ? optix_.Geometry() : accel_.Geometry();
    v.bvhNodes = usingOptix_ ? nullptr : accel_.DeviceNodes();
    v.tlasNodes = usingOptix_ ? nullptr : accel_.DeviceTLASNodes();
    v.instances = geom.InstancesData();
    v.instExtRes = hasInstanceExtRes_ ? dInstanceExtRes_.Data() : nullptr;
    v.instanceCount = usingOptix_ ? optix_.InstanceCount() : accel_.InstanceCount();
    v.triGeom = geom.TriGeomData();
    v.triShading = geom.TriShadingData();
    v.triVertexExtra = geom.TriVertexExtraData();
    v.materials = dMaterials_.Data();
    v.materialExt = dMaterialExt_.Data();
    v.textures = textures_.DeviceTextures();
    v.textureDims = textures_.DeviceTextureDims();
    v.texExtRes = textures_.DeviceTexExtResources();
    v.textureCount = textures_.Count();
    v.lightNodes = lightBvh_.DeviceNodes();
    v.lights = lightBvh_.DeviceLights();
    v.lightNodeCount = lightBvh_.NodeCount();
    v.lightCount = lightBvh_.LightCount();
    v.punctualLights = lightBvh_.DevicePunctualLights();
    v.punctualLightCount = lightBvh_.PunctualLightCount();
    v.instanceLightOffsets = dInstanceLightOffsets_.Data();
    v.lightAliasEntries = lightBvh_.DeviceAliasEntries();
    v.lightAliasDescs = lightBvh_.DeviceAliasDescs();
    v.lightAliasDescCount = lightBvh_.AliasDescCount();
    v.directionalIndices = lightBvh_.DeviceDirectionalIndices();
    v.directionalCdf = lightBvh_.DeviceDirectionalCdf();
    v.directionalPmf = lightBvh_.DeviceDirectionalPmf();
    v.directionalCount = lightBvh_.DirectionalCount();
    v.probLightBvh = probLightBvh_;
    v.probDirectional = probDirectional_;
    v.probEnv = probEnv_;
    v.probSunDisk = probSunDisk_;
    v.hasAnalyticLights = lightBvh_.HasAnalyticLights() ? 1u : 0u;
    v.infiniteLights = dInfiniteLights_.Data();
    v.infiniteLightCount = static_cast<uint32_t>(hostInfiniteLights_.size());
    v.portals = dPortals_.Data();
    v.portalCount = portalCount_;
    v.sunDisk = (hasSunDisk_ && sunDisk_.enabled != 0u) ? dSunDisk_.Data() : nullptr;
    v.aerialPerspective = (hasAerialPerspective_ && aerialPerspective_.enabled != 0u)
                              ? dAerialPerspective_.Data()
                              : nullptr;
    v.worldBoundsMin = worldBoundsMin_;
    v.worldBoundsInvDiag = worldBoundsInvDiag_;
    v.media = dMedia_.Data();
    v.mediumCount = mediumCount_;
    v.volumeRes = volumes_.DeviceVolumeResources();
    v.curves = dCurves_.Data();
    v.curveCount = curveCount_;
    v.spherePrims = dSpherePrims_.Data();
    v.spherePrimCount = spherePrimCount_;
    v.extraPrimRes = hasExtraPrimResources_ ? dExtraPrimResources_.Data() : nullptr;
    v.triMotion = geom.TriMotionData();
    v.motionRes = hasGeomMotionBlur_ ? dMotionResources_.Data() : nullptr;
    v.hasGeomMotionBlur = hasGeomMotionBlur_ ? 1u : 0u;
    v.specularPrims = dSpecularPrims_.Data();
    v.specularPrimCount = specularPrimCount_;
    v.procRes = hasProcRes_ ? dProcRes_.Data() : nullptr;
    v.rgb2specLut = dRgb2SpecLut_.Data();
    v.dielectricELut = dDielectricELut_.Data();
    v.dielectricEAvgLut = dDielectricEAvgLut_.Data();
    v.sheenLtcLut = dSheenLtcLut_.Data();
    v.spectralCurves = dSpectralCurves_.Data();
    v.spectralCurveCount = spectralCurveCount_;
    v.spdSamples = dSpdSamples_.Data();
    v.materialSpectral = dMaterialSpectral_.Data();
    v.materialSpectralCount = materialSpectralCount_;
    v.passRes = hasPassRes_ ? dPassRes_.Data() : nullptr;
    return v;
}

} // namespace pbrt
