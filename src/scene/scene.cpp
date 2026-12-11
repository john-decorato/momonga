#include "scene/scene.hpp"

#include "accel/bvh_cache.hpp"
#include "materials/p2_luts.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

namespace pbrt {

namespace {

Mat4f MakeEulerLightToWorld(const Vec3f& eulerDeg) {
    return Mat4f::Rotate(eulerDeg.z, Vec3f(0.0f, 0.0f, 1.0f)) *
           Mat4f::Rotate(eulerDeg.y, Vec3f(0.0f, 1.0f, 0.0f)) *
           Mat4f::Rotate(eulerDeg.x, Vec3f(1.0f, 0.0f, 0.0f));
}

} // namespace

void SceneResource::UploadMotionResources(const SceneData& scene) {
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

    const bool hasKeyInst = (!scene.instances.empty() && scene.instanceKeyTransforms.size() >= 2u &&
                             scene.instanceKeyTransforms[0].size() == scene.instances.size());
    const bool hasEndInst = (!hasKeyInst && !scene.instances.empty() &&
                             scene.instanceEndTransforms.size() == scene.instances.size());
    if (hasKeyInst || hasEndInst) {
        const size_t canonicalCount = scene.instances.size() + (scene.mesh.geom.empty() ? 0u : 1u);
        std::vector<GpuDecomposedTransform> flatKeys;
        std::vector<GpuMotionKeyRange> ranges(canonicalCount, GpuMotionKeyRange{0u, 0u});
        for (size_t ii = 0; ii < scene.instances.size(); ++ii) {
            AnimatedTransform anim;
            if (hasKeyInst) {
                std::vector<Mat4f> mats(scene.instanceKeyTransforms.size());
                for (size_t k = 0; k < scene.instanceKeyTransforms.size(); ++k) {
                    mats[k] = (ii < scene.instanceKeyTransforms[k].size())
                                  ? scene.instanceKeyTransforms[k][ii]
                                  : scene.instances[ii].objToWorld;
                }
                anim = AnimatedTransform::FromMatrices(mats, tStart, tEnd);
            } else {
                std::vector<Mat4f> mats = {scene.instances[ii].objToWorld,
                                           scene.instanceEndTransforms[ii]};
                anim = AnimatedTransform::FromMatrices(mats, tStart, tEnd);
            }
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
        (scene.instances.empty() && origTriCount > 0u && scene.triKeyVerts.size() >= 2u &&
         scene.triKeyVerts[0].size() == static_cast<size_t>(origTriCount) * 3u);
    const bool hasFlatTriMotion2 = (scene.instances.empty() && origTriCount > 0u &&
                                    (scene.triMotion.size() == scene.mesh.geom.size() ||
                                     scene.triNormalMotion.size() == scene.mesh.geom.size()));

    if (hasFlatKeyVerts) {
        const uint32_t numKeys = static_cast<uint32_t>(scene.triKeyVerts.size());
        const size_t vertsPerKey = static_cast<size_t>(origTriCount) * 3u;
        std::vector<Vec3f> packedVerts(static_cast<size_t>(numKeys) * vertsPerKey);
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

void SceneResource::RebuildAccel(const SceneData& scene, const std::string& bvhCachePath,
                                 RayTraceBackend requestedBackend) {
    loadedFromCache_ = false;
    usingOptix_ = false;
    const bool hasFlatKeyVerts =
        (scene.instances.empty() && !scene.mesh.geom.empty() && scene.triKeyVerts.size() >= 2u &&
         scene.triKeyVerts[0].size() == scene.mesh.geom.size() * 3u);
    const bool hasTriMotion =
        (!scene.triMotion.empty() && scene.triMotion.size() == scene.mesh.geom.size());
    const bool hasTriNormalMotion =
        (!scene.triNormalMotion.empty() && scene.triNormalMotion.size() == scene.mesh.geom.size());
    const bool hasKeyInstMotion =
        (!scene.instances.empty() && scene.instanceKeyTransforms.size() >= 2u &&
         scene.instanceKeyTransforms[0].size() == scene.instances.size());
    const bool hasEndInstMotion =
        (!scene.instanceEndTransforms.empty() &&
         scene.instanceEndTransforms.size() == scene.instances.size() && !scene.instances.empty());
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
    const bool hasInstMotion = hasKeyInstMotion || hasEndInstMotion;
    hasGeomMotionBlur_ =
        hasFlatKeyVerts || hasTriMotion || hasTriNormalMotion || hasInstMotion || hasBlasMotion;

    FlatMotionBuildDesc flatMotionDesc{};
    flatMotionDesc.triMotion = hasTriMotion ? &scene.triMotion : nullptr;
    flatMotionDesc.triNormalMotion = hasTriNormalMotion ? &scene.triNormalMotion : nullptr;
    flatMotionDesc.triKeyVerts = hasFlatKeyVerts ? &scene.triKeyVerts : nullptr;
    flatMotionDesc.timeStart = scene.motionTimeStart;
    flatMotionDesc.timeEnd = scene.motionTimeEnd;

    TwoLevelMotionBuildDesc tlMotionDesc{};
    tlMotionDesc.instanceEndTransforms = hasEndInstMotion ? &scene.instanceEndTransforms : nullptr;
    tlMotionDesc.instanceKeyTransforms = hasKeyInstMotion ? &scene.instanceKeyTransforms : nullptr;
    tlMotionDesc.blasTriMotion = scene.blasTriMotion.empty() ? nullptr : &scene.blasTriMotion;
    tlMotionDesc.blasTriNormalMotion =
        scene.blasTriNormalMotion.empty() ? nullptr : &scene.blasTriNormalMotion;
    tlMotionDesc.timeStart = scene.motionTimeStart;
    tlMotionDesc.timeEnd = scene.motionTimeEnd;

    const bool hasExtraPrims = (!scene.curves.empty() || !scene.spherePrims.empty());
    bool tryOptix = false;
#if defined(PBRT_HAS_OPTIX)
    if (!(scene.mesh.geom.empty() && scene.instances.empty() && !hasExtraPrims) &&
        (requestedBackend == RayTraceBackend::kAuto ||
         requestedBackend == RayTraceBackend::kOptiX)) {
        tryOptix = OptixBackend::IsAvailable();
    }
#else
    (void)requestedBackend;
#endif

    const std::vector<GpuCurve>* curvesPtr = scene.curves.empty() ? nullptr : &scene.curves;
    const std::vector<GpuSpherePrim>* spheresPtr =
        scene.spherePrims.empty() ? nullptr : &scene.spherePrims;

    std::vector<GpuAreaLight> expandedAreaLights;
    ExpandSceneAreaLights(scene, &expandedAreaLights);
    const std::vector<HostTexture>* texPtr = scene.textures.empty() ? nullptr : &scene.textures;

    if (tryOptix) {
        accel_.Clear();
        bool ok = false;
        if (!scene.instances.empty()) {
            ok = optix_.BuildTwoLevelMotion(scene.mesh, scene.blasMeshes, scene.instances,
                                            tlMotionDesc, curvesPtr, spheresPtr);
        } else {
            ok = optix_.BuildFlatMotion(scene.mesh, flatMotionDesc, curvesPtr, spheresPtr);
        }
        if (ok) {
            lightBvh_.BuildAndUpload(std::move(expandedAreaLights), scene.punctualLights, texPtr);
            usingOptix_ = true;
            UploadMotionResources(scene);
            UpdateInstanceLightOffsets(scene);
            Bounds3f wb = optix_.WorldBounds();
            worldBounds_ = wb;
            worldBoundsMin_ = wb.pMin;
            Vec3f diag = wb.Diagonal();
            worldBoundsInvDiag_ = Vec3f(diag.x > 1e-6f ? (1.0f / diag.x) : 0.0f,
                                        diag.y > 1e-6f ? (1.0f / diag.y) : 0.0f,
                                        diag.z > 1e-6f ? (1.0f / diag.z) : 0.0f);
            BuildSpecularPrims(scene);
            UpdateLightCategoryProbs();
            return;
        }
    }

    optix_.ClearSceneAccel();
    const uint64_t fp = ComputeSceneAccelFingerprint(
        scene.mesh, scene.blasMeshes, scene.instances, expandedAreaLights,
        hasTriMotion ? &scene.triMotion : nullptr,
        hasEndInstMotion ? &scene.instanceEndTransforms : nullptr, &scene.punctualLights,
        scene.motionTimeStart, scene.motionTimeEnd,
        hasTriNormalMotion ? &scene.triNormalMotion : nullptr,
        hasFlatKeyVerts ? &scene.triKeyVerts : nullptr,
        scene.triKeyNormals.empty() ? nullptr : &scene.triKeyNormals,
        hasKeyInstMotion ? &scene.instanceKeyTransforms : nullptr,
        scene.blasTriMotion.empty() ? nullptr : &scene.blasTriMotion,
        scene.blasTriNormalMotion.empty() ? nullptr : &scene.blasTriNormalMotion);
    if (!bvhCachePath.empty()) {
        auto t0 = std::chrono::high_resolution_clock::now();
        if (LoadBVHCache(bvhCachePath, fp, &accel_, &lightBvh_)) {
            auto t1 = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::printf("[BVHCache] Loaded %s in %.2f ms\n", bvhCachePath.c_str(), ms);
            loadedFromCache_ = true;
        }
    }

    if (!loadedFromCache_) {
        if (!scene.instances.empty()) {
            if (hasInstMotion || hasBlasMotion) {
                accel_.BuildAndUploadTwoLevelWithMotionDesc(scene.mesh, scene.blasMeshes,
                                                            scene.instances, tlMotionDesc);
            } else {
                accel_.BuildAndUploadTwoLevel(scene.mesh, scene.blasMeshes, scene.instances);
            }
        } else {
            if (hasFlatKeyVerts || hasTriMotion || hasTriNormalMotion) {
                accel_.BuildAndUploadWithMotionDesc(scene.mesh, flatMotionDesc);
            } else {
                accel_.BuildAndUpload(scene.mesh);
            }
        }
        lightBvh_.BuildAndUpload(std::move(expandedAreaLights), scene.punctualLights, texPtr);
        if (!bvhCachePath.empty()) {
            if (SaveBVHCache(bvhCachePath, fp, accel_, lightBvh_)) {
                std::printf("[BVHCache] Saved %s\n", bvhCachePath.c_str());
            }
        }
    }

    UploadMotionResources(scene);
    UpdateInstanceLightOffsets(scene);
    Bounds3f wb = accel_.WorldBounds();
    worldBounds_ = wb;
    worldBoundsMin_ = wb.pMin;
    Vec3f diag = wb.Diagonal();
    worldBoundsInvDiag_ =
        Vec3f(diag.x > 1e-6f ? (1.0f / diag.x) : 0.0f, diag.y > 1e-6f ? (1.0f / diag.y) : 0.0f,
              diag.z > 1e-6f ? (1.0f / diag.z) : 0.0f);
    BuildSpecularPrims(scene);
    UpdateLightCategoryProbs();
}

void SceneResource::RefitInstances(const SceneData& scene) {
    if (scene.instances.empty()) return;
    hasGeomMotionBlur_ = false;
    dMotionInstKeys_.Free();
    dMotionInstKeyRanges_.Free();
    dMotionTriKeyVerts_.Free();
    dMotionTriKeyNormals_.Free();
    dMotionResources_.Free();
    Bounds3f wb;
    if (usingOptix_) {
        if (!optix_.RefitTLAS(scene.instances)) {
            RebuildAccel(scene, "", RayTraceBackend::kOptiX);
            return;
        }
        wb = optix_.WorldBounds();
    } else {
        accel_.RefitTLAS(scene.instances);
        wb = accel_.WorldBounds();
    }
    worldBounds_ = wb;
    worldBoundsMin_ = wb.pMin;
    Vec3f diag = wb.Diagonal();
    worldBoundsInvDiag_ =
        Vec3f(diag.x > 1e-6f ? (1.0f / diag.x) : 0.0f, diag.y > 1e-6f ? (1.0f / diag.y) : 0.0f,
              diag.z > 1e-6f ? (1.0f / diag.z) : 0.0f);
    std::vector<GpuAreaLight> expandedArea;
    ExpandSceneAreaLights(scene, &expandedArea);
    if (expandedArea.size() != lightBvh_.LightCount() ||
        scene.punctualLights.size() != lightBvh_.PunctualLightCount()) {
        const std::vector<HostTexture>* texPtr = scene.textures.empty() ? nullptr : &scene.textures;
        lightBvh_.BuildAndUpload(std::move(expandedArea), scene.punctualLights, texPtr);
    } else {
        lightBvh_.Refit(expandedArea, scene.punctualLights);
    }
    UpdateInstanceLightOffsets(scene);
    BuildSpecularPrims(scene);
    UpdateLightCategoryProbs();
}

void SceneResource::RefitFlatMesh(const SceneData& scene) {
    if (scene.mesh.geom.empty()) return;
    hasGeomMotionBlur_ = false;
    dMotionInstKeys_.Free();
    dMotionInstKeyRanges_.Free();
    dMotionTriKeyVerts_.Free();
    dMotionTriKeyNormals_.Free();
    dMotionResources_.Free();
    if (usingOptix_) {
        if (!optix_.RefitFlat(scene.mesh)) {
            RebuildAccel(scene, "", RayTraceBackend::kOptiX);
            return;
        }
        Bounds3f wb = optix_.WorldBounds();
        worldBounds_ = wb;
        worldBoundsMin_ = wb.pMin;
        Vec3f diag = wb.Diagonal();
        worldBoundsInvDiag_ =
            Vec3f(diag.x > 1e-6f ? (1.0f / diag.x) : 0.0f, diag.y > 1e-6f ? (1.0f / diag.y) : 0.0f,
                  diag.z > 1e-6f ? (1.0f / diag.z) : 0.0f);
    } else {
        accel_.RefitFlat(scene.mesh);
        Bounds3f wb = accel_.WorldBounds();
        worldBounds_ = wb;
        worldBoundsMin_ = wb.pMin;
        Vec3f diag = wb.Diagonal();
        worldBoundsInvDiag_ =
            Vec3f(diag.x > 1e-6f ? (1.0f / diag.x) : 0.0f, diag.y > 1e-6f ? (1.0f / diag.y) : 0.0f,
                  diag.z > 1e-6f ? (1.0f / diag.z) : 0.0f);
    }
    std::vector<GpuAreaLight> expandedArea;
    ExpandSceneAreaLights(scene, &expandedArea);
    if (expandedArea.size() != lightBvh_.LightCount() ||
        scene.punctualLights.size() != lightBvh_.PunctualLightCount()) {
        const std::vector<HostTexture>* texPtr = scene.textures.empty() ? nullptr : &scene.textures;
        lightBvh_.BuildAndUpload(std::move(expandedArea), scene.punctualLights, texPtr);
    } else {
        lightBvh_.Refit(expandedArea, scene.punctualLights);
    }
    BuildSpecularPrims(scene);
    UpdateLightCategoryProbs();
}

void SceneResource::ExpandSceneAreaLights(const SceneData& scene,
                                          std::vector<GpuAreaLight>* outAreaLights) {
    *outAreaLights = scene.areaLights;
    allInstLightOffsets_.assign(scene.instances.size() + 1u, 0u);
    if (scene.instances.empty() || scene.blasMeshes.empty()) {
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

    for (size_t ii = 0; ii < scene.instances.size(); ++ii) {
        const HostInstanceDesc& inst = scene.instances[ii];
        if (inst.blasIdx >= blasLightTris.size() || blasLightTris[inst.blasIdx].empty()) {
            continue;
        }
        allInstLightOffsets_[ii] = static_cast<uint32_t>(outAreaLights->size());
        const HostTriangleMesh& bm = scene.blasMeshes[inst.blasIdx];
        const Mat4f& xf = inst.objToWorld;
        const Mat4f inv = xf.Inverse();
        const bool flipDet = (xf.Determinant3x3() < 0.0f);

        for (uint32_t triIdx : blasLightTris[inst.blasIdx]) {
            if (triIdx == 0xFFFFFFFFu || triIdx >= bm.geom.size() || triIdx >= bm.shading.size()) {
                outAreaLights->push_back(GpuAreaLight{});
                continue;
            }
            const TriGeom& tg = bm.geom[triIdx];
            const TriShading& ts = bm.shading[triIdx];
            Point3f wv0 = xf.TransformPoint(tg.v0);
            Point3f wv1 = xf.TransformPoint(tg.v1);
            Point3f wv2 = xf.TransformPoint(tg.v2);
            Vec3f crossVec = Cross(wv1 - wv0, wv2 - wv0);
            float area = 0.5f * Length(crossVec);
            Normal3f wNorm = (area > 1e-10f)
                                 ? (crossVec / (2.0f * area))
                                 : Normalize(TransformNormalInvT3x4(inv.m.data(), ts.geomNormal));
            if (flipDet && area > 1e-10f) {
                wNorm = -wNorm;
            }

            Vec3f emission(0.0f);
            int32_t emissiveTexId = -1;
            bool doubleSided = false;
            int32_t spdId = -1;
            if (ts.matId < scene.materials.size()) {
                const GpuMaterial& mat = scene.materials[ts.matId];
                doubleSided = (mat.flags & kMatFlagDoubleSided) != 0u;
                emissiveTexId = mat.emissiveTexId;
            }
            if (ts.matId < scene.materialExt.size()) {
                const GpuMaterialExt& ext = scene.materialExt[ts.matId];
                emission = ext.emissionColor * ext.emissionScale;
            }

            GpuAreaLight light{};
            light.v0 = wv0;
            light.v1 = wv1;
            light.v2 = wv2;
            light.normal = wNorm;
            light.area = area;
            light.radiance = emission;
            light.uv0 = ts.uv0;
            light.uv1 = ts.uv1;
            light.uv2 = ts.uv2;
            light.emissiveTexId = emissiveTexId;
            light.spdId = spdId;
            light.SetDoubleSided(doubleSided);
            light.power = (doubleSided ? 2.0f : 1.0f) * kPi * area * Luminance(emission);
            outAreaLights->push_back(light);
        }
    }
}

void SceneResource::UpdateInstanceLightOffsets(const SceneData& scene) {
    std::vector<uint32_t> gpuOffsets;
    if (usingOptix_) {
        if (!scene.instances.empty()) {
            const uint32_t userBlasCount = static_cast<uint32_t>(scene.blasMeshes.size());
            for (size_t ii = 0; ii < scene.instances.size(); ++ii) {
                uint32_t bi = scene.instances[ii].blasIdx;
                if (bi >= userBlasCount || scene.blasMeshes[bi].geom.empty()) continue;
                uint32_t off = (ii < allInstLightOffsets_.size()) ? allInstLightOffsets_[ii] : 0u;
                gpuOffsets.push_back(off);
            }
            if (!scene.mesh.geom.empty()) {
                gpuOffsets.push_back(0u);
            }
        }
    } else if (accel_.IsTwoLevel()) {
        const auto& tlInsts = accel_.TwoLevelHostData().instances;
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
    if (!usePhysicalSky_) return;
    const Vec3f effTint = envMap_.EffectiveTint();
    const Vec3f worldSunDir =
        Normalize(EnvTransformLightToWorld(envMap_.WorldToLight(), basePhysicalSunDir_));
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
    if (envMap_.Valid()) {
        uint32_t flags = usePhysicalSky_ ? kInfLightPhysicalSky : kInfLightTexEnv;
        hostInfiniteLights_.push_back(envMap_.ToGpuInfiniteLight(0.0f, rScene, flags));
    }
    for (const std::unique_ptr<EnvMapResource>& ilRes : infiniteLightRes_) {
        if (ilRes && ilRes->Valid()) {
            hostInfiniteLights_.push_back(ilRes->ToGpuInfiniteLight(0.0f, rScene, kInfLightTexEnv));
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

void SceneResource::BuildSpecularPrims(const SceneData& scene) {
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
        if (area > 1e-10) {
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

            std::vector<HostInstanceDesc> allInstances = scene.instances;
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
                    if (!isSmoothSpec(mesh.shading[li].matId)) continue;
                    const TriGeom& tg = mesh.geom[li];
                    Point3f v0 = desc.objToWorld.TransformPoint(tg.v0);
                    Point3f v1 = desc.objToWorld.TransformPoint(tg.v1);
                    Point3f v2 = desc.objToWorld.TransformPoint(tg.v2);
                    pushTri(off + li, instId, v0, v1, v2);
                }
                ++instId;
            }
        } else {
            const TwoLevelCWBVHData& tl = accel_.TwoLevelHostData();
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
                uint32_t triStart = inst.blasTriOffset;
                auto it = std::upper_bound(sortedStarts.begin(), sortedStarts.end(), triStart);
                uint32_t triEnd =
                    (it != sortedStarts.end()) ? *it : static_cast<uint32_t>(tl.triShading.size());
                triEnd = std::min(triEnd, static_cast<uint32_t>(tl.triShading.size()));
                for (uint32_t t = triStart; t < triEnd; ++t) {
                    if (!isSmoothSpec(tl.triShading[t].matId)) continue;
                    const TriGeom& tg = tl.triGeom[t];
                    Point3f v0 = TransformPoint3x4(inst.objToWorld, tg.v0);
                    Point3f v1 = TransformPoint3x4(inst.objToWorld, tg.v1);
                    Point3f v2 = TransformPoint3x4(inst.objToWorld, tg.v2);
                    pushTri(t, instIdx, v0, v1, v2);
                }
            }
        }
    } else {
        const auto& geomVec = usingOptix_ ? scene.mesh.geom : accel_.HostReorderedGeom();
        const auto& shadingVec = usingOptix_ ? scene.mesh.shading : accel_.HostReorderedShading();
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

void SceneResource::Build(const SceneData& scene, uint32_t maxTextureDim,
                          const std::string& bvhCachePath, RayTraceBackend requestedBackend) {
    RebuildAccel(scene, bvhCachePath, requestedBackend);

    std::vector<GpuMaterial> mats = scene.materials;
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
                const bool hasTrans =
                    (exts[i].transmissionWeight > 0.0f) || (exts[i].subsurfaceWeight > 0.0f) ||
                    (exts[i].transmissionTexId >= 0) ||
                    ((mats[i].flags & kMatFlagTransmissionTex) != 0u && mats[i].extraTexId >= 0);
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
    textures_.BuildAndUpload(scene.textures, maxTextureDim);
    infiniteLightRes_.clear();
    usePhysicalSky_ = false;
    hasSunDisk_ = false;
    hasAerialPerspective_ = false;
    dSunDisk_.Free();
    dAerialPerspective_.Free();
    dTransLut_.Free();
    dMultiScatterLut_.Free();

    const Mat4f primaryL2W =
        scene.hasEnvLightToWorld
            ? (scene.envLightToWorld * MakeEulerLightToWorld(scene.envRotEulerDeg))
            : MakeEulerLightToWorld(scene.envRotEulerDeg);
    if (scene.envMap.width > 0 && scene.envMap.height > 0) {
        envMap_.BuildAndUpload(scene.envMap, scene.envIntensity, scene.envRotationDeg,
                               scene.envTint, &primaryL2W);
    } else if (scene.usePhysicalSky) {
        HillaireSkyData skyData;
        GenerateHillaireSkyData(scene.physicalSky, &skyData);
        usePhysicalSky_ = true;
        envMap_.BuildAndUpload(skyData.skyEnv, scene.envIntensity, scene.envRotationDeg,
                               scene.envTint, &primaryL2W);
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
    } else {
        envMap_.Clear();
    }

    for (const HostInfiniteLight& il : scene.infiniteLights) {
        if (il.envMap.width == 0u || il.envMap.height == 0u) continue;
        auto res = std::make_unique<EnvMapResource>();
        Mat4f l2w = il.hasMatrix ? il.lightToWorld : MakeEulerLightToWorld(il.rotEulerDeg);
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

    UpdateLightCategoryProbs();

    curveCount_ = static_cast<uint32_t>(scene.curves.size());
    if (curveCount_ > 0u) {
        dCurves_.Upload(scene.curves);
    } else {
        dCurves_.Free();
    }
    spherePrimCount_ = static_cast<uint32_t>(scene.spherePrims.size());
    if (spherePrimCount_ > 0u) {
        dSpherePrims_.Upload(scene.spherePrims);
    } else {
        dSpherePrims_.Free();
    }

    BuildSpecularPrims(scene);

    proceduralNodeCount_ = static_cast<uint32_t>(scene.proceduralNodes.size());
    if (proceduralNodeCount_ > 0u) {
        dProceduralNodes_.Upload(scene.proceduralNodes);
    } else {
        dProceduralNodes_.Free();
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

void SceneResource::SetEnvMap(const HostEnvMap& env, float intensity, float rotDeg) {
    usePhysicalSky_ = false;
    hasSunDisk_ = false;
    hasAerialPerspective_ = false;
    dSunDisk_.Free();
    dAerialPerspective_.Free();
    dTransLut_.Free();
    dMultiScatterLut_.Free();
    if (env.width > 0 && env.height > 0) {
        envMap_.BuildAndUpload(env, intensity, rotDeg);
    } else {
        envMap_.Clear();
    }
    UpdateLightCategoryProbs();
}

void SceneResource::SetEnvIntensity(float intensity) {
    envMap_.SetIntensity(intensity);
    UpdatePhysicalSkyOrientationAndScale();
    UpdateLightCategoryProbs();
}

void SceneResource::SetEnvRotationDeg(float rotDeg) {
    envMap_.SetRotationDeg(rotDeg);
    UpdatePhysicalSkyOrientationAndScale();
    UpdateLightCategoryProbs();
}

size_t SceneResource::EnvVramBytes() const {
    size_t total = envMap_.VramBytes();
    for (const std::unique_ptr<EnvMapResource>& ilRes : infiniteLightRes_) {
        if (ilRes) total += ilRes->VramBytes();
    }
    return total;
}

DeviceSceneView SceneResource::View() const {
    DeviceSceneView v;
    if (usingOptix_) {
        v.bvhNodes = nullptr;
        v.tlasNodes = nullptr;
        v.instances = optix_.DeviceInstances();
        v.instanceCount = optix_.InstanceCount();
        v.triGeom = optix_.DeviceTriGeom();
        v.triShading = optix_.DeviceTriShading();
        v.triVertexExtra = optix_.DeviceTriVertexExtra();
    } else {
        v.bvhNodes = accel_.DeviceNodes();
        v.tlasNodes = accel_.DeviceTLASNodes();
        v.instances = accel_.DeviceInstances();
        v.instanceCount = accel_.InstanceCount();
        v.triGeom = accel_.DeviceTriGeom();
        v.triShading = accel_.DeviceTriShading();
        v.triVertexExtra = accel_.DeviceTriVertexExtra();
    }
    v.materials = dMaterials_.Data();
    v.materialExt = dMaterialExt_.Data();
    v.textures = textures_.DeviceTextures();
    v.textureDims = textures_.DeviceTextureDims();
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
    v.enableSky = enableSky_;
    v.skyIntensity = skyIntensity_;
    v.worldBoundsMin = worldBoundsMin_;
    v.worldBoundsInvDiag = worldBoundsInvDiag_;
    v.media = dMedia_.Data();
    v.mediumCount = mediumCount_;
    v.volumeRes = volumes_.DeviceVolumeResources();
    v.curves = dCurves_.Data();
    v.curveCount = curveCount_;
    v.spherePrims = dSpherePrims_.Data();
    v.spherePrimCount = spherePrimCount_;
    v.triMotion = usingOptix_ ? optix_.DeviceTriMotion() : accel_.DeviceTriMotion();
    v.motionRes = hasGeomMotionBlur_ ? dMotionResources_.Data() : nullptr;
    v.hasGeomMotionBlur = hasGeomMotionBlur_ ? 1u : 0u;
    v.specularPrims = dSpecularPrims_.Data();
    v.specularPrimCount = specularPrimCount_;
    v.proceduralNodes = dProceduralNodes_.Data();
    v.proceduralNodeCount = proceduralNodeCount_;
    v.rgb2specLut = dRgb2SpecLut_.Data();
    v.dielectricELut = dDielectricELut_.Data();
    v.dielectricEAvgLut = dDielectricEAvgLut_.Data();
    v.sheenLtcLut = dSheenLtcLut_.Data();
    v.spectralCurves = dSpectralCurves_.Data();
    v.spectralCurveCount = spectralCurveCount_;
    v.spdSamples = dSpdSamples_.Data();
    v.materialSpectral = dMaterialSpectral_.Data();
    v.materialSpectralCount = materialSpectralCount_;
    return v;
}

} // namespace pbrt
