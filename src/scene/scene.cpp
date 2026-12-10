#include "scene/scene.hpp"

#include "accel/bvh_cache.hpp"
#include "materials/p2_luts.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

namespace pbrt {

void SceneResource::RebuildAccel(const SceneData& scene, const std::string& bvhCachePath,
                                 RayTraceBackend requestedBackend) {
    loadedFromCache_ = false;
    usingOptix_ = false;
    const bool hasTriMotion =
        (!scene.triMotion.empty() && scene.triMotion.size() == scene.mesh.geom.size());
    const bool hasInstMotion =
        (!scene.instanceEndTransforms.empty() &&
         scene.instanceEndTransforms.size() == scene.instances.size() && !scene.instances.empty());
    hasGeomMotionBlur_ = hasTriMotion || hasInstMotion;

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

    if (tryOptix) {
        accel_.Clear();
        bool ok = false;
        if (!scene.instances.empty()) {
            ok = optix_.BuildTwoLevel(scene.mesh, scene.blasMeshes, scene.instances,
                                      hasInstMotion ? &scene.instanceEndTransforms : nullptr,
                                      curvesPtr, spheresPtr);
        } else {
            ok = optix_.BuildFlat(scene.mesh, hasTriMotion ? &scene.triMotion : nullptr, curvesPtr,
                                  spheresPtr);
        }
        if (ok) {
            lightBvh_.BuildAndUpload(scene.areaLights);
            usingOptix_ = true;
            Bounds3f wb = optix_.WorldBounds();
            worldBoundsMin_ = wb.pMin;
            Vec3f diag = wb.Diagonal();
            worldBoundsInvDiag_ = Vec3f(diag.x > 1e-6f ? (1.0f / diag.x) : 0.0f,
                                        diag.y > 1e-6f ? (1.0f / diag.y) : 0.0f,
                                        diag.z > 1e-6f ? (1.0f / diag.z) : 0.0f);
            BuildSpecularPrims(scene);
            return;
        }
    }

    optix_.ClearSceneAccel();
    const uint64_t fp =
        ComputeSceneAccelFingerprint(scene.mesh, scene.blasMeshes, scene.instances,
                                     scene.areaLights, hasTriMotion ? &scene.triMotion : nullptr,
                                     hasInstMotion ? &scene.instanceEndTransforms : nullptr);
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
            if (hasInstMotion) {
                accel_.BuildAndUploadTwoLevelWithMotion(
                    scene.mesh, scene.blasMeshes, scene.instances, scene.instanceEndTransforms);
            } else {
                accel_.BuildAndUploadTwoLevel(scene.mesh, scene.blasMeshes, scene.instances);
            }
        } else {
            if (hasTriMotion) {
                accel_.BuildAndUploadWithMotion(scene.mesh, scene.triMotion);
            } else {
                accel_.BuildAndUpload(scene.mesh);
            }
        }
        lightBvh_.BuildAndUpload(scene.areaLights);
        if (!bvhCachePath.empty()) {
            if (SaveBVHCache(bvhCachePath, fp, accel_, lightBvh_)) {
                std::printf("[BVHCache] Saved %s\n", bvhCachePath.c_str());
            }
        }
    }

    Bounds3f wb = accel_.WorldBounds();
    worldBoundsMin_ = wb.pMin;
    Vec3f diag = wb.Diagonal();
    worldBoundsInvDiag_ =
        Vec3f(diag.x > 1e-6f ? (1.0f / diag.x) : 0.0f, diag.y > 1e-6f ? (1.0f / diag.y) : 0.0f,
              diag.z > 1e-6f ? (1.0f / diag.z) : 0.0f);
    BuildSpecularPrims(scene);
}

void SceneResource::RefitInstances(const SceneData& scene) {
    if (scene.instances.empty()) return;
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
    worldBoundsMin_ = wb.pMin;
    Vec3f diag = wb.Diagonal();
    worldBoundsInvDiag_ =
        Vec3f(diag.x > 1e-6f ? (1.0f / diag.x) : 0.0f, diag.y > 1e-6f ? (1.0f / diag.y) : 0.0f,
              diag.z > 1e-6f ? (1.0f / diag.z) : 0.0f);
    BuildSpecularPrims(scene);
}

void SceneResource::RefitFlatMesh(const SceneData& scene) {
    if (scene.mesh.geom.empty()) return;
    if (usingOptix_) {
        if (!optix_.RefitFlat(scene.mesh)) {
            RebuildAccel(scene, "", RayTraceBackend::kOptiX);
            return;
        }
        Bounds3f wb = optix_.WorldBounds();
        worldBoundsMin_ = wb.pMin;
        Vec3f diag = wb.Diagonal();
        worldBoundsInvDiag_ =
            Vec3f(diag.x > 1e-6f ? (1.0f / diag.x) : 0.0f, diag.y > 1e-6f ? (1.0f / diag.y) : 0.0f,
                  diag.z > 1e-6f ? (1.0f / diag.z) : 0.0f);
    } else {
        accel_.RefitFlat(scene.mesh);
        Bounds3f wb = accel_.WorldBounds();
        worldBoundsMin_ = wb.pMin;
        Vec3f diag = wb.Diagonal();
        worldBoundsInvDiag_ =
            Vec3f(diag.x > 1e-6f ? (1.0f / diag.x) : 0.0f, diag.y > 1e-6f ? (1.0f / diag.y) : 0.0f,
                  diag.z > 1e-6f ? (1.0f / diag.z) : 0.0f);
    }
    BuildSpecularPrims(scene);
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

            for (uint32_t instIdx = 0u; instIdx < static_cast<uint32_t>(tl.instances.size());
                 ++instIdx) {
                const GpuInstance& inst = tl.instances[instIdx];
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
        for (size_t i = 0; i < nTris; ++i) {
            if (!isSmoothSpec(shadingVec[i].matId)) continue;
            const TriGeom& tg = geomVec[i];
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

    punctualLightCount_ = static_cast<uint32_t>(scene.punctualLights.size());
    if (punctualLightCount_ > 0u) {
        dPunctualLights_.Upload(scene.punctualLights);
    } else {
        dPunctualLights_.Free();
    }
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
    }
    textures_.BuildAndUpload(scene.textures, maxTextureDim);
    if (scene.envMap.width > 0 && scene.envMap.height > 0) {
        envMap_.BuildAndUpload(scene.envMap, scene.envIntensity, scene.envRotationDeg);
    } else if (scene.usePhysicalSky) {
        HostEnvMap skyEnv = GenerateNishitaSkyEnvMap(scene.physicalSky);
        envMap_.BuildAndUpload(skyEnv, scene.envIntensity, scene.envRotationDeg);
    } else {
        envMap_.Clear();
    }
    enableSky_ = scene.enableSky;
    skyIntensity_ = scene.skyIntensity;

    mediumCount_ = static_cast<uint32_t>(scene.media.size());
    if (mediumCount_ > 0u) {
        std::vector<GpuMedium> resolvedMedia;
        volumes_.BuildAndUpload(scene.volumes, scene.media, &resolvedMedia);
        dMedia_.Upload(resolvedMedia);
    } else {
        volumes_.Clear();
        dMedia_.Free();
    }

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
    if (env.width > 0 && env.height > 0) {
        envMap_.BuildAndUpload(env, intensity, rotDeg);
    } else {
        envMap_.Clear();
    }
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
    v.punctualLights = dPunctualLights_.Data();
    v.punctualLightCount = punctualLightCount_;
    v.envMap = envMap_.View();
    v.enableSky = enableSky_;
    v.skyIntensity = skyIntensity_;
    v.worldBoundsMin = worldBoundsMin_;
    v.worldBoundsInvDiag = worldBoundsInvDiag_;
    v.media = dMedia_.Data();
    v.mediumCount = mediumCount_;
    v.volumeTextures = volumes_.DeviceTextures();
    v.volumeMajorants = volumes_.DeviceMajorants();
    v.curves = dCurves_.Data();
    v.curveCount = curveCount_;
    v.spherePrims = dSpherePrims_.Data();
    v.spherePrimCount = spherePrimCount_;
    v.triMotion = usingOptix_ ? optix_.DeviceTriMotion() : accel_.DeviceTriMotion();
    v.instanceMotion = usingOptix_ ? optix_.DeviceInstanceMotion() : accel_.DeviceInstanceMotion();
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
