#include "scene/scene_loader.hpp"
#include "core/io_utils.hpp"

#include "camera/lens_presets.hpp"
#include "core/transform.hpp"
#include "lights/env_map.hpp"
#include "lights/ies_loader.hpp"
#include "media/medium.cuh"
#include "scene/loaders/fbx_loader.hpp"
#include "scene/loaders/gltf_loader.hpp"
#include "scene/loaders/loader_utils.hpp"
#include "scene/loaders/mtlx_loader.hpp"
#include "scene/loaders/obj_loader.hpp"
#include "scene/loaders/pbrt_loader.hpp"
#include "scene/loaders/ply_loader.hpp"
#include "scene/loaders/stl_loader.hpp"
#include "scene/loaders/usd_loader.hpp"
#include "scene/subdiv_displace.hpp"
#include "scene/texture.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iterator>
#include <unordered_map>

namespace pbrt {

namespace {

void MergeRenderDirectives(const SceneRenderDirectives& src, SceneRenderDirectives* dst) {
    if (dst == nullptr) return;
    if (!dst->samplerName.has_value() && src.samplerName.has_value())
        dst->samplerName = src.samplerName;
    if (!dst->spp.has_value() && src.spp.has_value()) dst->spp = src.spp;
    if (!dst->integratorName.has_value() && src.integratorName.has_value()) {
        dst->integratorName = src.integratorName;
    }
    if (!dst->maxDepth.has_value() && src.maxDepth.has_value()) dst->maxDepth = src.maxDepth;
    if (!dst->pixelFilterName.has_value() && src.pixelFilterName.has_value()) {
        dst->pixelFilterName = src.pixelFilterName;
    }
    if (!dst->filterRadius.has_value() && src.filterRadius.has_value()) {
        dst->filterRadius = src.filterRadius;
    }
    if (!dst->filterSigma.has_value() && src.filterSigma.has_value()) {
        dst->filterSigma = src.filterSigma;
    }
    if (!dst->filterB.has_value() && src.filterB.has_value()) dst->filterB = src.filterB;
    if (!dst->filterC.has_value() && src.filterC.has_value()) dst->filterC = src.filterC;
    if (!dst->filmFilename.has_value() && src.filmFilename.has_value()) {
        dst->filmFilename = src.filmFilename;
    }
    if (!dst->cropWindow.has_value() && src.cropWindow.has_value())
        dst->cropWindow = src.cropWindow;
    if (!dst->filmScale.has_value() && src.filmScale.has_value()) dst->filmScale = src.filmScale;
    if (!dst->regularize.has_value() && src.regularize.has_value())
        dst->regularize = src.regularize;
}

bool LoadStandaloneMaterialXScene(const std::string& path, SceneData* outScene) {
    if (outScene == nullptr) return false;
    std::vector<MaterialXLibraryEntry> entries;
    if (!LoadMaterialXLibrary(path, &entries) || entries.empty()) return false;

    const size_t count = entries.size();
    constexpr float kSphereRadius = 0.9f;
    constexpr float kSpacing = 2.2f;
    const int segU = (count <= 4u) ? 64 : 32;
    const int segV = (count <= 4u) ? 32 : 16;

    for (size_t i = 0u; i < count; ++i) {
        const uint32_t previewMatId = AppendMaterialXResult(outScene, entries[i].result);
        const float cx = (static_cast<float>(i) - 0.5f * static_cast<float>(count - 1u)) * kSpacing;
        AddSphere(*outScene, Point3f(cx, kSphereRadius, 0.0f), kSphereRadius, previewMatId, segU,
                  segV);
    }

    const float halfSpan = 0.5f * static_cast<float>(count - 1u) * kSpacing + kSphereRadius;
    const float floorHalf = std::max(4.0f, halfSpan + 3.1f);
    uint32_t floorMat = outScene->AddMaterial(MakeMatteMaterial(Vec3f(0.45f, 0.45f, 0.45f)));
    AddQuad(*outScene, Point3f(-floorHalf, 0.0f, floorHalf), Point3f(floorHalf, 0.0f, floorHalf),
            Point3f(floorHalf, 0.0f, -floorHalf), Point3f(-floorHalf, 0.0f, -floorHalf), floorMat);

    const float lightHalfX = std::max(1.5f, halfSpan * 0.9f);
    const float lightY = (count == 1u) ? 3.8f : std::max(3.8f, 2.6f + 0.55f * halfSpan);
    uint32_t lightMat = outScene->AddMaterial(MakeMatteMaterial(Vec3f(1.0f)));
    AddQuad(*outScene, Point3f(-lightHalfX, lightY, -1.5f), Point3f(lightHalfX, lightY, -1.5f),
            Point3f(lightHalfX, lightY, 1.5f), Point3f(-lightHalfX, lightY, 1.5f), lightMat,
            Vec3f(14.0f, 13.5f, 12.5f));
    outScene->enableSky = true;
    outScene->skyIntensity = 0.25f;
    CameraParams cam{};
    const float camZ =
        (count == 1u)
            ? 3.2f
            : std::max(3.2f, (halfSpan + 0.45f) / std::tan(Radians(20.0f)) + kSphereRadius);
    const float camY = (count == 1u) ? 1.25f : 1.25f + 0.12f * (camZ - 3.2f);
    cam.position = Point3f(0.0f, camY, camZ);
    cam.lookAt = Point3f(0.0f, 0.85f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 40.0f;
    outScene->cameras.push_back({"mtlx_preview", cam});
    outScene->activeCameraIndex = 0u;
    return true;
}

bool LoadRawSceneFromFile(const std::string& path, SceneData* outScene,
                          const SceneLoaderOptions& opts = {}) {
    if (outScene == nullptr) return false;
    *outScene = SceneData{};
    std::filesystem::path fsPath(path);
    outScene->name = fsPath.stem().string();

    std::string ext = fsPath.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    bool ok = false;
    if (ext == ".pbrt") {
        ok = LoadPbrtScene(path, outScene);
    } else if (ext == ".obj") {
        ok = LoadObjScene(path, outScene);
    } else if (ext == ".gltf" || ext == ".glb") {
        ok = LoadGltfScene(path, outScene, opts);
    } else if (ext == ".usda" || ext == ".usd" || ext == ".usdc" || ext == ".usdz") {
        ok = LoadUsdScene(path, outScene);
    } else if (ext == ".mtlx") {
        ok = LoadStandaloneMaterialXScene(path, outScene);
    } else if (ext == ".fbx") {
        ok = LoadFbxScene(path, outScene);
    } else if (ext == ".stl") {
        ok = LoadStlScene(path, outScene);
    } else if (ext == ".ply") {
        uint32_t matId =
            outScene->AddMaterial(MakePrincipledMaterial(Vec3f(0.75f, 0.72f, 0.68f), 0.1f, 0.35f));
        ok = LoadPlyMesh(path, Mat4f::Identity(), matId, Vec3f(0.0f), outScene, false, false,
                         opts.plySmoothNormals, opts.pointRadius);
    } else {
        std::fprintf(stderr, "[SceneLoader] Unsupported file extension: %s\n", ext.c_str());
        return false;
    }

    if (!ok || !outScene->HasRenderableContent()) {
        std::fprintf(stderr, "[SceneLoader] Failed to load geometry from %s\n", path.c_str());
        return false;
    }
    return true;
}

bool MaterialIsEmissiveHost(const SceneData& scene, uint32_t matId) {
    return ResolveMaterialEmission(scene, matId, nullptr, nullptr, nullptr);
}

bool HasInstancedAreaLights(const SceneData& scene) {
    std::vector<HostInstanceDesc> flatInstances;
    FlattenInstanceHierarchies(scene, &flatInstances);
    if (flatInstances.empty() || scene.blasMeshes.empty()) return false;
    std::vector<uint8_t> blasHasEmissive(scene.blasMeshes.size(), 0u);
    for (size_t bi = 0u; bi < scene.blasMeshes.size(); ++bi) {
        for (const TriShading& ts : scene.blasMeshes[bi].shading) {
            if (ts.lightId >= 0) {
                blasHasEmissive[bi] = 1u;
                break;
            }
        }
    }
    for (const HostInstanceDesc& inst : flatInstances) {
        if (inst.blasIdx >= scene.blasMeshes.size() ||
            scene.blasMeshes[inst.blasIdx].geom.empty()) {
            continue;
        }
        if (inst.materialOverride != kNoMaterialOverride) {
            if (MaterialIsEmissiveHost(scene, inst.materialOverride)) {
                return true;
            }
            continue;
        }
        if (blasHasEmissive[inst.blasIdx] != 0u) {
            return true;
        }
    }
    return false;
}

void RemapTexId(int32_t* texId, int32_t texOffset) {
    if (*texId >= 0) {
        *texId += texOffset;
    }
}

uint32_t ParsePhaseFunctionName(const std::string& name) {
    return static_cast<uint32_t>(ParseEnumDescriptor(kPhaseFunctionTypeDescriptors, name,
                                                     PhaseFunctionType::kHenyeyGreenstein));
}

void PromoteTriangleAreaLightEmissionsToMaterials(SceneData* scene) {
    if (scene == nullptr || scene->areaLights.empty() || scene->mesh.shading.empty()) return;

    std::vector<uint8_t> matHasNonEmissive(scene->materials.size(), 0u);
    for (const TriShading& ts : scene->mesh.shading) {
        if (ts.matId < scene->materials.size() && ts.lightId < 0) {
            matHasNonEmissive[ts.matId] = 1u;
        }
    }
    std::unordered_map<uint64_t, uint32_t> clonedEmissiveMat;

    for (TriShading& ts : scene->mesh.shading) {
        if (ts.lightId < 0 || static_cast<size_t>(ts.lightId) >= scene->areaLights.size()) {
            continue;
        }
        if (MaterialIsEmissiveHost(*scene, ts.matId)) continue;
        const GpuAreaLight& al = scene->areaLights[static_cast<size_t>(ts.lightId)];
        if (Luminance(al.radiance) <= 0.0f) continue;

        if (ts.matId < scene->materials.size() && matHasNonEmissive[ts.matId] == 0u) {
            GpuMaterialExt& ext = scene->EnsureMaterialExt(ts.matId);
            ext.emissionColor = al.radiance;
            ext.emissionScale = 1.0f;
        } else if (ts.matId < scene->materials.size()) {
            uint64_t key = (static_cast<uint64_t>(ts.matId) << 32u) ^
                           static_cast<uint64_t>(std::llround(Luminance(al.radiance) * 1000.0));
            auto cit = clonedEmissiveMat.find(key);
            if (cit != clonedEmissiveMat.end()) {
                ts.matId = cit->second;
            } else {
                const uint32_t newMatId = scene->CloneMaterial(ts.matId);
                GpuMaterialExt& ex = scene->EnsureMaterialExt(newMatId);
                ex.emissionColor = al.radiance;
                ex.emissionScale = 1.0f;
                clonedEmissiveMat[key] = newMatId;
                ts.matId = newMatId;
            }
        }
    }
}

template <typename T, typename ResampleFn, typename SynthTargetFn, typename SynthPartFn>
void MergeKeyframedTrack(std::vector<std::vector<T>>* targetTrack,
                         const std::vector<std::vector<T>>& partTrack, size_t prevCount,
                         size_t partCount, size_t forcedNumKeys, ResampleFn&& resampleFn,
                         SynthTargetFn&& synthTargetFn, SynthPartFn&& synthPartFn) {
    if (targetTrack->empty() && partTrack.empty()) return;
    size_t numKeys = std::max(targetTrack->size(), partTrack.size());
    if (forcedNumKeys >= 2u) {
        numKeys = forcedNumKeys;
    }
    if (numKeys < 2u) return;

    const bool tgtValid = (targetTrack->size() >= 2u && (*targetTrack)[0].size() == prevCount);
    if (!tgtValid) {
        targetTrack->assign(numKeys, std::vector<T>());
        for (size_t k = 0; k < numKeys; ++k) {
            (*targetTrack)[k].reserve(prevCount + partCount);
        }
        synthTargetFn(numKeys, targetTrack);
    } else if (targetTrack->size() != numKeys) {
        *targetTrack = resampleFn(*targetTrack, numKeys);
    }

    const bool partValid = (partTrack.size() >= 2u && partTrack[0].size() == partCount);
    std::vector<std::vector<T>> partResampled;
    const std::vector<std::vector<T>>* partSrc = nullptr;
    if (partValid) {
        if (partTrack.size() == numKeys) {
            partSrc = &partTrack;
        } else {
            partResampled = resampleFn(partTrack, numKeys);
            partSrc = &partResampled;
        }
    }

    if (partSrc != nullptr) {
        for (size_t k = 0; k < numKeys; ++k) {
            auto& dst = (*targetTrack)[k];
            dst.insert(dst.end(), (*partSrc)[k].begin(), (*partSrc)[k].end());
        }
    } else {
        for (size_t k = 0; k < numKeys; ++k) {
            (*targetTrack)[k].reserve(prevCount + partCount);
        }
        synthPartFn(numKeys, targetTrack);
    }
}

} // namespace

bool AttachIESProfileToLight(SceneData* scene, GpuPunctualLight* pl, const std::string& iesPath,
                             const std::string& baseDir, float tiltDeg, bool normalizeFlux) {
    if (scene == nullptr || pl == nullptr || iesPath.empty()) return false;
    HostTexture iesTex;
    IESProfileInfo info{};
    if (!LoadIESProfileFromFile(iesPath, &iesTex, nullptr, &info, tiltDeg, baseDir)) {
        return false;
    }
    const int32_t texId = static_cast<int32_t>(scene->textures.size());
    scene->textures.push_back(std::move(iesTex));
    pl->SetProfileTexId(texId);
    pl->flags |= kPunctualFlagScalarProfile;
    if (normalizeFlux) {
        pl->colorIntensity = pl->colorIntensity * (1.0f / std::max(1e-6f, info.fluxScale));
    } else {
        pl->colorIntensity *= info.tiltMultiplier;
    }
    return true;
}

bool AttachGoboTextureToLight(SceneData* scene, GpuPunctualLight* pl, const std::string& goboPath,
                              std::optional<float> customAspect, float rollDeg, bool ensureSpotCone,
                              float defaultFovDeg) {
    if (scene == nullptr || pl == nullptr || goboPath.empty()) return false;
    HostTexture goboTex;
    if (!LoadTextureFromFile(goboPath, true, &goboTex)) {
        return false;
    }
    goboTex.wrap = TextureWrap::kBlack;
    goboTex.wrapV = TextureWrap::kBlack;
    const float texAspect =
        (goboTex.height > 0u)
            ? (static_cast<float>(goboTex.width) / static_cast<float>(goboTex.height))
            : 1.0f;
    const int32_t texId = static_cast<int32_t>(scene->textures.size());
    scene->textures.push_back(std::move(goboTex));
    pl->SetProfileTexId(texId);
    pl->type = static_cast<uint32_t>(PunctualLightType::kSpot);
    pl->flags |= kPunctualFlagGobo;
    pl->goboAspect = customAspect.has_value() ? std::max(1e-4f, *customAspect) : texAspect;
    pl->goboRollRad = Radians(rollDeg);
    if (ensureSpotCone) {
        const float fovDeg = std::clamp(defaultFovDeg, 0.1f, 179.0f);
        pl->cosOuter = std::cos(Radians(0.5f * fovDeg));
        pl->cosInner = pl->cosOuter;
    }
    return true;
}

void FinalizeLoadedScene(SceneData* outScene) {
    if (outScene == nullptr) return;
    if (outScene->HasProceduralOpacity()) {
        std::vector<bool> procOpacityMat(outScene->materials.size(), false);
        for (const HostProceduralMaterialBinding& b : outScene->proceduralBindings) {
            if (b.matId < outScene->materials.size()) {
                outScene->materials[b.matId].flags |= kMatFlagProcedural;
                if (b.channelNode[static_cast<size_t>(ProceduralChannel::kOpacity)] >= 0) {
                    procOpacityMat[b.matId] = true;
                    if ((outScene->materials[b.matId].flags &
                         (kMatFlagAlphaMask | kMatFlagAlphaBlend)) == 0u) {
                        outScene->materials[b.matId].flags |= kMatFlagAlphaMask;
                    }
                }
            }
        }
        auto syncTriAlpha = [&](HostTriangleMesh* m) {
            for (size_t i = 0; i < m->geom.size() && i < m->shading.size(); ++i) {
                const uint32_t mid = m->shading[i].matId;
                if (mid < procOpacityMat.size() && procOpacityMat[mid]) {
                    m->geom[i].flags |= kTriFlagAlphaMask;
                }
            }
        };
        syncTriAlpha(&outScene->mesh);
        for (HostTriangleMesh& bm : outScene->blasMeshes) {
            syncTriAlpha(&bm);
        }
    }
    if (!outScene->HasCamera()) {
        outScene->ActiveCamera() = AutoFrameCamera(*outScene);
    }
    if (outScene->areaLights.empty() && !HasInstancedAreaLights(*outScene) &&
        outScene->punctualLights.empty() && !outScene->HasEnvMap() && !outScene->usePhysicalSky &&
        !outScene->enableSky) {
        outScene->enableSky = true;
        outScene->skyIntensity = 1.0f;
    }
}

void ApplyCameraCliOverrides(const CameraCliOverrides& opt, CameraParams* cam, uint32_t renderWidth,
                             uint32_t renderHeight) {
    if (cam == nullptr) return;
    if (opt.camPos.has_value()) {
        cam->position = Point3f(opt.camPos->x, opt.camPos->y, opt.camPos->z);
    }
    if (opt.camLookAt.has_value()) {
        cam->lookAt = Point3f(opt.camLookAt->x, opt.camLookAt->y, opt.camLookAt->z);
    }
    if (opt.camUp.has_value()) {
        cam->up = *opt.camUp;
    }
    if (opt.camFov.has_value()) {
        cam->vfovDeg = *opt.camFov;
    }
    if (opt.lensRadius.has_value()) {
        cam->lensRadius = *opt.lensRadius;
    }
    if (opt.focalDistance.has_value()) {
        cam->focalDistance = *opt.focalDistance;
    }
    if (opt.shutterOpen.has_value() || opt.shutterClose.has_value()) {
        if (opt.shutterOpen.has_value()) cam->shutterOpen = *opt.shutterOpen;
        if (opt.shutterClose.has_value()) cam->shutterClose = *opt.shutterClose;
    } else if (opt.shutterTime > 0.0f) {
        cam->shutterOpen = 0.0f;
        cam->shutterClose = opt.shutterTime;
    }
    if (opt.apertureBlades > 0) {
        cam->apertureBlades = opt.apertureBlades;
    }
    if (opt.apertureRotationDeg.has_value()) {
        cam->apertureRotation = Radians(*opt.apertureRotationDeg);
    }
    if (opt.vignetteStrength > 0.0f) {
        cam->vignetteStrength = opt.vignetteStrength;
    }
    if (opt.cameraType.has_value()) {
        cam->type = *opt.cameraType;
    }
    if (!opt.lensFile.empty()) {
        cam->lensFile = opt.lensFile;
        cam->lensPresetId = ParseLensPresetName(opt.lensFile);
        cam->type = CameraType::kRealistic;
    }
    if (opt.lensPresetId > 0u) {
        cam->lensFile.clear();
        cam->lensPresetId = opt.lensPresetId;
        cam->type = CameraType::kRealistic;
    }
    if (opt.sensorWidthMm.has_value()) {
        cam->sensorWidthMm = *opt.sensorWidthMm;
    }
    if (opt.focalLengthMm.has_value()) {
        cam->focalLengthMm = std::max(1.0f, *opt.focalLengthMm);
        if (!opt.camFov.has_value()) {
            const float aspect =
                (renderWidth > 0u && renderHeight > 0u)
                    ? (static_cast<float>(renderWidth) / static_cast<float>(renderHeight))
                    : 1.5f;
            const float sensorH = std::max(1.0f, cam->sensorWidthMm) / std::max(0.1f, aspect);
            cam->vfovDeg =
                Clamp(2.0f * std::atan((0.5f * sensorH) / cam->focalLengthMm) * (180.0f / kPi),
                      1.0f, 179.0f);
        }
    }
    if (!opt.apertureMapPath.empty()) {
        cam->apertureMapPath = opt.apertureMapPath;
    }
    if (opt.shiftX != 0.0f) cam->shiftX = opt.shiftX;
    if (opt.shiftY != 0.0f) cam->shiftY = opt.shiftY;
    if (opt.tiltXDeg != 0.0f) cam->tiltXDeg = opt.tiltXDeg;
    if (opt.tiltYDeg != 0.0f) cam->tiltYDeg = opt.tiltYDeg;
    if (opt.radialK1 != 0.0f) cam->radialK1 = opt.radialK1;
    if (opt.radialK2 != 0.0f) cam->radialK2 = opt.radialK2;
    if (opt.catsEyeStrength > 0.0f) cam->catsEyeStrength = opt.catsEyeStrength;
    if (opt.fisheyeFovDeg.has_value()) cam->fisheyeFovDeg = *opt.fisheyeFovDeg;
    if (opt.interocularDist.has_value()) cam->interocularDist = *opt.interocularDist;
}

bool ApplyLightingOverrides(const SceneLightingCliOverrides& opt, SceneData* sceneData) {
    if (sceneData == nullptr) return false;
    if (!opt.envMapPath.empty()) {
        HostEnvMap loadedEnv;
        if (!LoadEnvMapFromFile(opt.envMapPath, &loadedEnv)) {
            return false;
        }
        sceneData->SetPrimaryEnvMap(std::move(loadedEnv), opt.envMapPath);
    }
    if (opt.physicalSky && !sceneData->HasEnvMap()) {
        sceneData->usePhysicalSky = true;
    }
    if (opt.envIntensity.has_value()) {
        sceneData->SetPrimaryEnvIntensity(*opt.envIntensity);
    }
    if (opt.envRotDeg.has_value()) {
        sceneData->SetPrimaryEnvRotationDeg(*opt.envRotDeg);
    }
    if (opt.envTint.has_value()) {
        sceneData->SetPrimaryEnvTint(*opt.envTint);
    }
    if (opt.envRotEulerDeg.has_value()) {
        sceneData->SetPrimaryEnvRotEulerDeg(*opt.envRotEulerDeg);
    }
    if (!opt.portals.empty()) {
        sceneData->portals.insert(sceneData->portals.end(), opt.portals.begin(), opt.portals.end());
    }
    if (opt.skyIntensity.has_value()) {
        sceneData->enableSky = true;
        sceneData->skyIntensity = *opt.skyIntensity;
    } else if (opt.envIntensity.has_value() && opt.envMapPath.empty() && sceneData->enableSky) {
        sceneData->skyIntensity = *opt.envIntensity;
    }
    if (sceneData->usePhysicalSky) {
        if (opt.sunElevationDeg.has_value()) {
            sceneData->physicalSky.sunElevationDeg = *opt.sunElevationDeg;
        }
        if (opt.sunAzimuthDeg.has_value()) {
            sceneData->physicalSky.sunAzimuthDeg = *opt.sunAzimuthDeg;
        }
        if (opt.skyTurbidity.has_value()) sceneData->physicalSky.turbidity = *opt.skyTurbidity;
        if (opt.skyGroundAlbedo.has_value()) {
            sceneData->physicalSky.groundAlbedo = *opt.skyGroundAlbedo;
        }
        if (opt.skyOzone.has_value()) sceneData->physicalSky.ozoneScale = *opt.skyOzone;
        if (opt.skyAerosol.has_value()) sceneData->physicalSky.aerosolScale = *opt.skyAerosol;
        if (opt.skyAltitude.has_value()) sceneData->physicalSky.altitudeMeters = *opt.skyAltitude;
        if (opt.skySunRadius.has_value()) {
            sceneData->physicalSky.sunAngularRadiusDeg = *opt.skySunRadius;
        }
        if (opt.skySunIntensity.has_value()) {
            sceneData->physicalSky.sunIntensity = *opt.skySunIntensity;
        }
        if (opt.skyIntensity.has_value()) sceneData->physicalSky.skyIntensity = *opt.skyIntensity;
        if (opt.skyAerial.has_value()) {
            sceneData->physicalSky.enableAerialPerspective = *opt.skyAerial;
        }
        if (opt.skyAerialScale.has_value()) {
            sceneData->physicalSky.aerialPerspectiveScale = *opt.skyAerialScale;
        }
    }
    if (opt.HasSunOverride()) {
        if (sceneData->usePhysicalSky) {
            if (opt.sunDir.has_value()) {
                const float len2 = LengthSquared(*opt.sunDir);
                const Vec3f toSun =
                    (len2 > 1e-12f) ? Normalize(*opt.sunDir) : Vec3f(0.0f, 1.0f, 0.0f);
                sceneData->physicalSky.sunElevationDeg =
                    std::asin(std::clamp(toSun.y, -1.0f, 1.0f)) * (180.0f / kPi);
                sceneData->physicalSky.sunAzimuthDeg =
                    std::atan2(toSun.z, toSun.x) * (180.0f / kPi);
            }
            if (opt.sunColor.has_value()) sceneData->physicalSky.sunTint = *opt.sunColor;
            if (opt.sunIntensity.has_value() && !opt.skySunIntensity.has_value()) {
                sceneData->physicalSky.sunIntensity = *opt.sunIntensity;
            }
        } else {
            const float sunInt = opt.sunIntensity.value_or(12.0f);
            if (sunInt > 0.0f) {
                const Vec3f sunDir = opt.sunDir.value_or(Vec3f(0.25f, 0.95f, 0.20f));
                const Vec3f sunColor = opt.sunColor.value_or(Vec3f(1.0f, 0.94f, 0.84f));
                GpuPunctualLight sun{};
                sun.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
                const float len2 = LengthSquared(sunDir);
                const Vec3f toSun = (len2 > 1e-12f) ? Normalize(sunDir) : Vec3f(0.0f, 1.0f, 0.0f);
                sun.direction = -toSun;
                sun.colorIntensity = sunColor * sunInt;
                sceneData->punctualLights.push_back(sun);
            }
        }
    }
    if (!opt.iesFile.empty()) {
        GpuPunctualLight pl{};
        pl.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        pl.position = Point3f(opt.iesPos.x, opt.iesPos.y, opt.iesPos.z);
        pl.direction =
            (LengthSquared(opt.iesDir) > 1e-12f) ? Normalize(opt.iesDir) : Vec3f(0.0f, -1.0f, 0.0f);
        Frame f = Frame::FromZ(pl.direction);
        pl.edgeU = f.x;
        pl.colorIntensity = opt.iesColor * opt.iesIntensity;
        if (!AttachIESProfileToLight(sceneData, &pl, opt.iesFile, "", opt.iesTiltDeg, false)) {
            std::fprintf(stderr, "Failed to load IES profile '%s'\n", opt.iesFile.c_str());
            return false;
        }
        sceneData->punctualLights.push_back(pl);
    }
    if (!opt.goboFile.empty()) {
        GpuPunctualLight pl{};
        pl.position = Point3f(opt.goboPos.x, opt.goboPos.y, opt.goboPos.z);
        pl.direction = (LengthSquared(opt.goboDir) > 1e-12f) ? Normalize(opt.goboDir)
                                                             : Vec3f(0.0f, -1.0f, 0.0f);
        Frame f = Frame::FromZ(pl.direction);
        pl.edgeU = f.x;
        pl.colorIntensity = opt.goboColor * opt.goboIntensity;
        if (!AttachGoboTextureToLight(sceneData, &pl, opt.goboFile, opt.goboAspect, opt.goboRollDeg,
                                      true, opt.goboFovDeg)) {
            std::fprintf(stderr, "Failed to load gobo texture '%s'\n", opt.goboFile.c_str());
            return false;
        }
        sceneData->punctualLights.push_back(pl);
    }
    if (opt.fogDensity > 0.0f) {
        Vec3f sigmaS(opt.fogDensity * 0.9f);
        Vec3f sigmaA(opt.fogDensity * 0.1f);
        GpuMedium fogMed = MakeHomogeneousMedium(sigmaA, sigmaS, opt.fogG, kInfinity);
        fogMed.phaseType = ParsePhaseFunctionName(opt.fogPhase);
        fogMed.phaseG2 = Clamp(opt.volumePhaseG2, -0.99f, 0.99f);
        fogMed.phaseBlend = Clamp(opt.volumePhaseBlend, 0.0f, 1.0f);
        fogMed.phaseAlpha = std::max(0.0f, opt.volumePhaseAlpha);
        sceneData->media.push_back(fogMed);
    }
    if (!opt.volumePath.empty()) {
        HostVolumeGrid vol;
        if (!LoadVolumeFile(opt.volumePath, &vol)) {
            std::fprintf(stderr, "Failed to load volume file '%s'\n", opt.volumePath.c_str());
            return false;
        }
        GpuMedium med{};
        med.sigmaA = Vec3f(0.05f);
        med.sigmaS = Vec3f(1.0f);
        med.g = Clamp(opt.volumeG, -0.99f, 0.99f);
        med.phaseType = ParsePhaseFunctionName(opt.volumePhase);
        med.phaseG2 = Clamp(opt.volumePhaseG2, -0.99f, 0.99f);
        med.phaseBlend = Clamp(opt.volumePhaseBlend, 0.0f, 1.0f);
        med.phaseAlpha = std::max(0.0f, opt.volumePhaseAlpha);
        med.densityScale = std::max(0.0f, opt.volumeDensityScale);
        med.blackbodyTempScale = std::max(1.0f, opt.volumeTempScale);
        med.blackbodyIntensity = std::max(0.0f, opt.volumeBlackbodyIntensity);

        Mat4f xfMat = Mat4f::Translate(opt.volumePos) * Mat4f::FromEulerZYX(opt.volumeRotDeg) *
                      Mat4f::Scale(opt.volumeScale);
        (void)RegisterHeterogeneousVolumeMedium(sceneData, std::move(vol), med, xfMat);
    }
    if (opt.hideEnvCamera) {
        size_t infCount = (sceneData->usePhysicalSky ? 1u : 0u) + sceneData->infiniteLights.size();
        if (infCount == 0u && sceneData->enableSky) {
            infCount = 1u;
        }
        for (size_t i = 0u; i < infCount; ++i) {
            uint8_t curMask = (i < sceneData->infiniteLightVisMasks.size())
                                  ? sceneData->infiniteLightVisMasks[i]
                                  : kVisAll;
            sceneData->SetInfiniteLightVisibilityMask(static_cast<uint32_t>(i),
                                                      static_cast<uint8_t>(curMask & ~kVisCamera));
        }
    }
    for (uint32_t matId : opt.holdoutMaterials) {
        if (matId < sceneData->materials.size()) {
            sceneData->materials[matId].flags |= kMatFlagHoldout;
        } else {
            std::fprintf(stderr, "Warning: --holdout-mat %u out of range (%zu materials)\n", matId,
                         sceneData->materials.size());
        }
    }
    for (uint32_t matId : opt.shadowCatcherMaterials) {
        if (matId < sceneData->materials.size()) {
            sceneData->materials[matId].flags |= kMatFlagShadowCatcher;
        } else {
            std::fprintf(stderr, "Warning: --shadow-catcher-mat %u out of range (%zu materials)\n",
                         matId, sceneData->materials.size());
        }
    }
    return true;
}

void ApplySceneAnimationOverrides(SceneData* scene, const SceneGeometryCliOverrides& ov) {
    if (scene == nullptr) return;
    scene->animation.skinningMode = ov.skinningMode;

    if (!ov.animClip.empty() && !scene->animation.clips.empty()) {
        bool matchedName = false;
        for (size_t i = 0; i < scene->animation.clips.size(); ++i) {
            if (scene->animation.clips[i].name == ov.animClip) {
                scene->animation.activeClipIdx = static_cast<uint32_t>(i);
                matchedName = true;
                break;
            }
        }
        if (!matchedName) {
            char* endPtr = nullptr;
            long parsed = std::strtol(ov.animClip.c_str(), &endPtr, 10);
            if (endPtr != ov.animClip.c_str() && *endPtr == '\0' && parsed >= 0) {
                uint32_t idx = static_cast<uint32_t>(parsed);
                scene->animation.activeClipIdx =
                    std::min(idx, static_cast<uint32_t>(scene->animation.clips.size() - 1u));
            }
        }
    }
}

bool ApplySceneGeometryOverrides(SceneData* scene, const SceneGeometryCliOverrides& ov,
                                 uint32_t viewportHeight) {
    if (scene == nullptr) return false;

    const SubdivScheme scheme = ov.subdivScheme;

    const bool doSubdiv =
        (scheme != SubdivScheme::kNone) && (ov.subdivLevels > 0u || ov.adaptiveSubdiv);
    const bool doDisp = !ov.displacementMap.empty();
    bool doProcDisp = false;
    if (!doDisp) {
        for (const HostProceduralMaterialBinding& b : scene->proceduralBindings) {
            if (b.channelNode[static_cast<size_t>(ProceduralChannel::kDisplacement)] >= 0 &&
                !b.displacementApplied) {
                doProcDisp = true;
                break;
            }
        }
    }
    if (!doSubdiv && !doDisp && !doProcDisp) return true;

    HostTexture dispTex;
    std::vector<HostTexture> udimDispTextures;
    const std::vector<HostTexture>* dispTexPool = &scene->textures;
    if (doDisp) {
        if (IsUdimTexturePattern(ov.displacementMap)) {
            const int32_t udimId =
                LoadUdimTextureFromPattern(ov.displacementMap, false, &udimDispTextures);
            if (udimId < 0 || static_cast<size_t>(udimId) >= udimDispTextures.size()) {
                std::fprintf(stderr, "[SceneLoader] Failed to load UDIM displacement map '%s'\n",
                             ov.displacementMap.c_str());
                return false;
            }
            dispTex = udimDispTextures[static_cast<size_t>(udimId)];
            dispTexPool = &udimDispTextures;
        } else if (!LoadTextureFromFile(ov.displacementMap, false, &dispTex) || !dispTex.Valid()) {
            std::fprintf(stderr, "[SceneLoader] Failed to load displacement map '%s'\n",
                         ov.displacementMap.c_str());
            return false;
        }
    }

    if (doSubdiv) {
        PromoteTriangleAreaLightEmissionsToMaterials(scene);
    }

    const CameraParams& activeCam = scene->ActiveCamera();
    SubdivOptions sOpts;
    sOpts.scheme = scheme;
    sOpts.levels = ov.subdivLevels;
    sOpts.adaptive.enabled = ov.adaptiveSubdiv;
    sOpts.adaptive.cameraPos = activeCam.position;
    sOpts.adaptive.fovYDeg = activeCam.vfovDeg;
    sOpts.adaptive.viewportHeight = std::max(1u, viewportHeight);
    sOpts.adaptive.targetEdgePixels = std::max(0.25f, ov.adaptiveTargetPx);
    sOpts.adaptive.maxLevels = (ov.subdivLevels > 0u) ? ov.subdivLevels : 4u;
    sOpts.preserveHardEdges = true;

    DisplacementOptions dOpts;
    dOpts.scale = ov.displacementScale;
    dOpts.midlevel = ov.displacementMidlevel;
    dOpts.isVector = ov.displacementVector;
    dOpts.vectorObjectSpace = false;
    dOpts.recomputeNormals = true;

    auto processMesh = [&](HostTriangleMesh* mesh) {
        if (mesh == nullptr || mesh->geom.empty()) return;
        if (doSubdiv) {
            *mesh = SubdivideMesh(*mesh, sOpts);
        }
        if (doDisp) {
            DisplaceMesh(mesh, dispTex, dOpts, dispTexPool);
        } else if (doProcDisp) {
            for (const HostProceduralMaterialBinding& b : scene->proceduralBindings) {
                if (b.channelNode[static_cast<size_t>(ProceduralChannel::kDisplacement)] >= 0 &&
                    !b.displacementApplied) {
                    DisplaceMeshProcedural(mesh, *scene, dOpts, b.matId);
                }
            }
        }
    };

    const bool subdividedMainMesh = doSubdiv && !scene->mesh.geom.empty();
    processMesh(&scene->mesh);
    bool subdividedAnyBlas = false;
    for (HostTriangleMesh& bm : scene->blasMeshes) {
        if (doSubdiv && !bm.geom.empty()) {
            subdividedAnyBlas = true;
        }
        processMesh(&bm);
    }
    scene->InvalidateMeshTopologyDerivedData(subdividedMainMesh, subdividedAnyBlas);

    RefreshSceneAreaLights(scene);
    return true;
}

uint32_t AppendMaterialXResult(SceneData* scene, const MaterialXResult& mres) {
    if (scene == nullptr) return 0u;
    const int32_t texOffset = static_cast<int32_t>(scene->textures.size());
    const uint32_t newMatId = static_cast<uint32_t>(scene->materials.size());
    const int32_t procOffset = static_cast<int32_t>(scene->proceduralNodes.size());
    const uint32_t rampOffset = static_cast<uint32_t>(scene->proceduralRampStops.size());

    for (HostTexture tex : mres.textures) {
        for (int32_t& tid : tex.udim.tileTexIds) {
            RemapTexId(&tid, texOffset);
        }
        scene->textures.push_back(std::move(tex));
    }

    GpuMaterial gm = mres.material;
    RemapMaterialTextureIds(&gm, texOffset, procOffset);
    GpuMaterialExt ext = mres.materialExt;
    RemapMaterialExtTextureIds(&ext, texOffset);
    if (MaterialExtHasNonDefault(ext)) {
        gm.flags |= kMatFlagHasExt;
    }

    std::vector<GpuMaterial> extras = mres.extraMaterials;
    std::vector<GpuMaterialExt> extraExts = mres.extraMaterialExts;
    if (!extras.empty()) {
        const uint32_t extraBase = newMatId + 1u;
        if (gm.layerBottomMatId != 0xFFFFFFFFu) {
            gm.layerBottomMatId += extraBase;
        }
        for (size_t ei = 0u; ei < extras.size(); ++ei) {
            GpuMaterial& em = extras[ei];
            RemapMaterialTextureIds(&em, texOffset, procOffset);
            if (em.layerBottomMatId != 0xFFFFFFFFu) {
                em.layerBottomMatId += extraBase;
            }
            if (ei < extraExts.size()) {
                GpuMaterialExt& ee = extraExts[ei];
                RemapMaterialExtTextureIds(&ee, texOffset);
                if (ee.mixMatId0 < 1u + extras.size() &&
                    static_cast<MaterialType>(em.type) == MaterialType::kMix) {
                    ee.mixMatId0 += newMatId;
                }
                if (ee.mixMatId1 < 1u + extras.size() &&
                    static_cast<MaterialType>(em.type) == MaterialType::kMix) {
                    ee.mixMatId1 += newMatId;
                }
                if (MaterialExtHasNonDefault(ee)) {
                    em.flags |= kMatFlagHasExt;
                }
            }
        }
    }
    if (ext.mixMatId0 < 1u + extras.size() &&
        static_cast<MaterialType>(gm.type) == MaterialType::kMix) {
        ext.mixMatId0 += newMatId;
    }
    if (ext.mixMatId1 < 1u + extras.size() &&
        static_cast<MaterialType>(gm.type) == MaterialType::kMix) {
        ext.mixMatId1 += newMatId;
    }

    const uint32_t id = scene->AddMaterial(gm, &ext);
    for (size_t ei = 0u; ei < extras.size(); ++ei) {
        const GpuMaterialExt* eePtr = (ei < extraExts.size()) ? &extraExts[ei] : nullptr;
        scene->AddMaterial(extras[ei], eePtr);
    }

    scene->proceduralRampStops.insert(scene->proceduralRampStops.end(),
                                      mres.proceduralRampStops.begin(),
                                      mres.proceduralRampStops.end());
    for (GpuProceduralNode pn : mres.proceduralNodes) {
        RemapProceduralNodeOffsets(&pn, procOffset, texOffset, rampOffset);
        scene->proceduralNodes.push_back(pn);
    }
    for (HostProceduralMaterialBinding pb : mres.proceduralBindings) {
        RemapProceduralBindingOffsets(&pb, newMatId, procOffset);
        if (pb.matId < scene->materials.size()) {
            scene->materials[pb.matId].flags |= kMatFlagProcedural;
            if (pb.channelNode[static_cast<size_t>(ProceduralChannel::kOpacity)] >= 0 &&
                (scene->materials[pb.matId].flags & (kMatFlagAlphaMask | kMatFlagAlphaBlend)) ==
                    0u) {
                scene->materials[pb.matId].flags |= kMatFlagAlphaMask;
            }
        }
        scene->proceduralBindings.push_back(pb);
    }
    return id;
}

bool LoadSceneFromFile(const std::string& path, SceneData* outScene,
                       const SceneLoaderOptions& opts) {
    if (!LoadRawSceneFromFile(path, outScene, opts)) return false;
    FinalizeLoadedScene(outScene);
    return true;
}

bool AppendSceneFromFile(const std::string& path, SceneData* targetScene,
                         const SceneLoaderOptions& opts) {
    if (targetScene == nullptr) return false;
    SceneData part;
    if (!LoadRawSceneFromFile(path, &part, opts)) return false;

    const int32_t texOffset = static_cast<int32_t>(targetScene->textures.size());
    const uint32_t matOffset = static_cast<uint32_t>(targetScene->materials.size());
    const uint32_t triOffset = static_cast<uint32_t>(targetScene->mesh.geom.size());
    const int32_t lightOffset = static_cast<int32_t>(targetScene->areaLights.size());
    const uint32_t punctualOffset = static_cast<uint32_t>(targetScene->punctualLights.size());
    const uint32_t camOffset = static_cast<uint32_t>(targetScene->cameras.size());
    const uint32_t blasOffset = static_cast<uint32_t>(targetScene->blasMeshes.size());
    const uint32_t groupOffset = static_cast<uint32_t>(targetScene->instanceGroups.size());
    const size_t instOffset = targetScene->instances.size();
    const int32_t volOffset = static_cast<int32_t>(targetScene->volumes.size());
    const int32_t medOffset = static_cast<int32_t>(targetScene->media.size());
    const int32_t medXformOffset = static_cast<int32_t>(targetScene->mediumTransforms.size());
    const int32_t procOffset = static_cast<int32_t>(targetScene->proceduralNodes.size());
    const int32_t spdOffset = static_cast<int32_t>(targetScene->spectralCurves.size());
    const uint32_t spdSampleOffset = static_cast<uint32_t>(targetScene->spdSamples.size());
    const uint32_t curveOffset = static_cast<uint32_t>(targetScene->curves.size());
    const uint32_t extraXformOffset =
        static_cast<uint32_t>(targetScene->extraPrimTransforms.size());
    const uint32_t extraMotionOffset = static_cast<uint32_t>(targetScene->extraPrimMotion.size());

    auto sceneHasMotion = [](const SceneData& s) {
        if (!s.triMotion.empty() || !s.triNormalMotion.empty() || !s.triKeyVerts.empty() ||
            !s.triKeyNormals.empty() || !s.instanceKeyTransforms.empty() ||
            !s.curveMotion.empty() || !s.extraPrimMotion.empty()) {
            return true;
        }
        for (const auto& bm : s.blasTriMotion) {
            if (!bm.empty()) return true;
        }
        for (const auto& bnm : s.blasTriNormalMotion) {
            if (!bnm.empty()) return true;
        }
        return false;
    };
    const bool targetHadMotion = sceneHasMotion(*targetScene);
    const bool partHasMotion = sceneHasMotion(part);

    for (HostTexture& tex : part.textures) {
        for (int32_t& tid : tex.udim.tileTexIds) {
            RemapTexId(&tid, texOffset);
        }
    }
    targetScene->textures.insert(targetScene->textures.end(),
                                 std::make_move_iterator(part.textures.begin()),
                                 std::make_move_iterator(part.textures.end()));

    targetScene->materials.reserve(targetScene->materials.size() + part.materials.size());
    for (GpuMaterial m : part.materials) {
        RemapMaterialTextureIds(&m, texOffset, procOffset);
        if (m.layerBottomMatId != 0xFFFFFFFFu) {
            m.layerBottomMatId += matOffset;
        }
        targetScene->materials.push_back(m);
    }
    if (!targetScene->materialExt.empty() || !part.materialExt.empty()) {
        GpuMaterialExt defExt{};
        InitDefaultMaterialExt(&defExt);
        if (targetScene->materialExt.size() < matOffset) {
            targetScene->materialExt.resize(matOffset, defExt);
        }
        for (size_t i = 0; i < part.materials.size(); ++i) {
            GpuMaterialExt ext = (i < part.materialExt.size()) ? part.materialExt[i] : defExt;
            RemapMaterialExtTextureIds(&ext, texOffset);
            RemapTexId(&ext.insideMediumId, medOffset);
            RemapTexId(&ext.outsideMediumId, medOffset);
            if (ext.mixMatId0 < part.materials.size()) ext.mixMatId0 += matOffset;
            if (ext.mixMatId1 < part.materials.size()) ext.mixMatId1 += matOffset;
            targetScene->materialExt.push_back(ext);
        }
    }
    if (!targetScene->materialNames.empty() || !part.materialNames.empty()) {
        if (targetScene->materialNames.size() < matOffset) {
            targetScene->materialNames.resize(matOffset);
        }
        for (size_t i = 0u; i < part.materials.size(); ++i) {
            targetScene->materialNames.push_back(
                (i < part.materialNames.size()) ? part.materialNames[i] : std::string{});
        }
    }

    std::vector<uint8_t> partLightGroupRemap(part.lightGroupNames.size(), 0u);
    for (size_t g = 0u; g < part.lightGroupNames.size(); ++g) {
        partLightGroupRemap[g] = targetScene->GetOrAddLightGroup(part.lightGroupNames[g]);
    }
    auto remapLightGroup = [&](uint8_t srcGrp) -> uint8_t {
        if (srcGrp < partLightGroupRemap.size()) {
            return partLightGroupRemap[srcGrp];
        }
        return (srcGrp < kMaxLightGroups) ? srcGrp : 0u;
    };

    targetScene->areaLights.reserve(targetScene->areaLights.size() + part.areaLights.size());
    for (GpuAreaLight l : part.areaLights) {
        RemapTexId(&l.emissiveTexId, texOffset);
        RemapTexId(&l.spdId, spdOffset);
        targetScene->areaLights.push_back(l);
    }
    if (!targetScene->areaLightVisMasks.empty() || !part.areaLightVisMasks.empty()) {
        if (targetScene->areaLightVisMasks.size() < static_cast<size_t>(lightOffset)) {
            targetScene->areaLightVisMasks.resize(static_cast<size_t>(lightOffset), kVisAll);
        }
        for (size_t i = 0u; i < part.areaLights.size(); ++i) {
            uint8_t m = (i < part.areaLightVisMasks.size()) ? part.areaLightVisMasks[i] : kVisAll;
            targetScene->areaLightVisMasks.push_back(m);
        }
    }
    auto appendMaskU64 = [](std::vector<uint64_t>* dst, const std::vector<uint64_t>& src,
                            size_t baseOffset, size_t partCount, uint64_t defVal) {
        if (dst->empty() && src.empty()) return;
        if (dst->size() < baseOffset) {
            dst->resize(baseOffset, defVal);
        }
        for (size_t i = 0u; i < partCount; ++i) {
            uint64_t m = (i < src.size()) ? src[i] : defVal;
            dst->push_back(m);
        }
    };
    appendMaskU64(&targetScene->areaLightLinkMasks, part.areaLightLinkMasks,
                  static_cast<size_t>(lightOffset), part.areaLights.size(), kDefaultLinkMask);
    appendMaskU64(&targetScene->areaShadowLinkMasks, part.areaShadowLinkMasks,
                  static_cast<size_t>(lightOffset), part.areaLights.size(), kDefaultLinkMask);
    if (!targetScene->areaLightGroups.empty() || !part.areaLightGroups.empty()) {
        if (targetScene->areaLightGroups.size() < static_cast<size_t>(lightOffset)) {
            targetScene->areaLightGroups.resize(static_cast<size_t>(lightOffset), 0u);
        }
        for (size_t i = 0u; i < part.areaLights.size(); ++i) {
            uint8_t g = (i < part.areaLightGroups.size()) ? part.areaLightGroups[i] : 0u;
            targetScene->areaLightGroups.push_back(remapLightGroup(g));
        }
    }

    targetScene->punctualLights.reserve(targetScene->punctualLights.size() +
                                        part.punctualLights.size());
    for (GpuPunctualLight pl : part.punctualLights) {
        int32_t pid = pl.ProfileTexId();
        if (pid >= 0) {
            pl.SetProfileTexId(pid + texOffset);
        }
        RemapTexId(&pl.spdId, spdOffset);
        targetScene->punctualLights.push_back(pl);
    }
    if (!targetScene->punctualLightVisMasks.empty() || !part.punctualLightVisMasks.empty()) {
        if (targetScene->punctualLightVisMasks.size() < punctualOffset) {
            targetScene->punctualLightVisMasks.resize(punctualOffset, kVisAll);
        }
        for (size_t i = 0u; i < part.punctualLights.size(); ++i) {
            uint8_t m =
                (i < part.punctualLightVisMasks.size()) ? part.punctualLightVisMasks[i] : kVisAll;
            targetScene->punctualLightVisMasks.push_back(m);
        }
    }
    appendMaskU64(&targetScene->punctualLightLinkMasks, part.punctualLightLinkMasks, punctualOffset,
                  part.punctualLights.size(), kDefaultLinkMask);
    appendMaskU64(&targetScene->punctualShadowLinkMasks, part.punctualShadowLinkMasks,
                  punctualOffset, part.punctualLights.size(), kDefaultLinkMask);
    if (!targetScene->punctualLightGroups.empty() || !part.punctualLightGroups.empty()) {
        if (targetScene->punctualLightGroups.size() < punctualOffset) {
            targetScene->punctualLightGroups.resize(punctualOffset, 0u);
        }
        for (size_t i = 0u; i < part.punctualLights.size(); ++i) {
            uint8_t g = (i < part.punctualLightGroups.size()) ? part.punctualLightGroups[i] : 0u;
            targetScene->punctualLightGroups.push_back(remapLightGroup(g));
        }
    }
    auto computeMaxObjId = [](const SceneData& s) -> uint32_t {
        uint32_t maxId = 0u;
        auto bump = [&](uint32_t oid) {
            if (oid != 0xFFFFFFFFu && oid > maxId) maxId = oid;
        };
        for (const TriShading& ts : s.mesh.shading) {
            bump((ts.objectId != 0u) ? ts.objectId : (ts.matId + 1u));
        }
        for (size_t i = 0u; i < s.instances.size(); ++i) {
            bump((s.instances[i].objectIdOverride != 0xFFFFFFFFu) ? s.instances[i].objectIdOverride
                                                                  : static_cast<uint32_t>(i + 1u));
        }
        for (const HostInstanceGroup& grp : s.instanceGroups) {
            for (const HostInstanceDesc& leaf : grp.leafInstances) {
                bump(leaf.objectIdOverride);
            }
            for (const HostChildGroupRef& child : grp.childGroups) {
                bump(child.objectIdOverride);
            }
        }
        for (const HostGroupInstance& gi : s.groupInstances) {
            bump(gi.objectIdOverride);
        }
        for (const GpuSpherePrim& sp : s.spherePrims) {
            bump(sp.matId + 1u);
        }
        for (const GpuAnalyticPrim& ap : s.analyticPrims) {
            bump((ap.objectId != 0u) ? ap.objectId : (ap.matId + 1u));
        }
        for (size_t i = 0u; i < s.curves.size(); ++i) {
            uint32_t extOid = (i < s.curveExts.size()) ? s.curveExts[i].objectId : 0u;
            bump((extOid != 0u) ? extOid : (s.curves[i].matId + 1u));
        }
        if (!s.objectNames.empty()) bump(static_cast<uint32_t>(s.objectNames.size() - 1u));
        if (!s.objectVisMasks.empty()) bump(static_cast<uint32_t>(s.objectVisMasks.size() - 1u));
        if (!s.objectLightLinkBits.empty()) {
            bump(static_cast<uint32_t>(s.objectLightLinkBits.size() - 1u));
        }
        if (!s.objectShadowLinkBits.empty()) {
            bump(static_cast<uint32_t>(s.objectShadowLinkBits.size() - 1u));
        }
        return maxId;
    };
    const bool partHasObjTables = !part.objectNames.empty() || !part.objectVisMasks.empty() ||
                                  !part.objectLightLinkBits.empty() ||
                                  !part.objectShadowLinkBits.empty();
    const bool targetHasObjTables =
        !targetScene->objectNames.empty() || !targetScene->objectVisMasks.empty() ||
        !targetScene->objectLightLinkBits.empty() || !targetScene->objectShadowLinkBits.empty();
    bool partHasExplicitObjIds = false;
    for (const TriShading& ts : part.mesh.shading) {
        if (ts.objectId != 0u) {
            partHasExplicitObjIds = true;
            break;
        }
    }
    if (!partHasExplicitObjIds) {
        for (const HostInstanceDesc& inst : part.instances) {
            if (inst.objectIdOverride != 0xFFFFFFFFu) {
                partHasExplicitObjIds = true;
                break;
            }
        }
    }
    if (!partHasExplicitObjIds) {
        for (const HostGroupInstance& gi : part.groupInstances) {
            if (gi.objectIdOverride != 0xFFFFFFFFu) {
                partHasExplicitObjIds = true;
                break;
            }
        }
    }
    const uint32_t targetMaxObjId = computeMaxObjId(*targetScene);
    const uint32_t objIdOffset =
        (targetMaxObjId > 0u && (partHasObjTables || targetHasObjTables || partHasExplicitObjIds))
            ? targetMaxObjId
            : 0u;

    if (!part.objectNames.empty()) {
        const size_t dstSize = static_cast<size_t>(objIdOffset) + part.objectNames.size();
        if (targetScene->objectNames.size() < dstSize) {
            targetScene->objectNames.resize(dstSize);
        }
        for (size_t i = 0u; i < part.objectNames.size(); ++i) {
            if (part.objectNames[i].empty()) continue;
            const size_t dstIdx = (i == 0u) ? 0u : (static_cast<size_t>(objIdOffset) + i);
            if (targetScene->objectNames[dstIdx].empty()) {
                targetScene->objectNames[dstIdx] = part.objectNames[i];
            }
        }
    }
    if (!part.objectVisMasks.empty()) {
        const size_t dstSize = static_cast<size_t>(objIdOffset) + part.objectVisMasks.size();
        if (targetScene->objectVisMasks.size() < dstSize) {
            targetScene->objectVisMasks.resize(dstSize, kVisAll);
        }
        for (size_t i = 0u; i < part.objectVisMasks.size(); ++i) {
            if (part.objectVisMasks[i] == kVisAll) continue;
            const size_t dstIdx = (i == 0u) ? 0u : (static_cast<size_t>(objIdOffset) + i);
            targetScene->objectVisMasks[dstIdx] =
                static_cast<uint8_t>(targetScene->objectVisMasks[dstIdx] & part.objectVisMasks[i]);
        }
    }
    auto mergeObjectBits = [&](std::vector<uint64_t>* dst, const std::vector<uint64_t>& src) {
        if (src.empty()) return;
        const size_t dstSize = static_cast<size_t>(objIdOffset) + src.size();
        if (dst->size() < dstSize) {
            dst->resize(dstSize, kDefaultLinkBit);
        }
        for (size_t i = 0u; i < src.size(); ++i) {
            if (src[i] == kDefaultLinkBit) continue;
            const size_t dstIdx = (i == 0u) ? 0u : (static_cast<size_t>(objIdOffset) + i);
            (*dst)[dstIdx] =
                ((*dst)[dstIdx] == kDefaultLinkBit) ? src[i] : ((*dst)[dstIdx] | src[i]);
        }
    };
    mergeObjectBits(&targetScene->objectLightLinkBits, part.objectLightLinkBits);
    mergeObjectBits(&targetScene->objectShadowLinkBits, part.objectShadowLinkBits);

    targetScene->mesh.geom.reserve(targetScene->mesh.geom.size() + part.mesh.geom.size());
    for (size_t i = 0; i < part.mesh.geom.size(); ++i) {
        TriGeom tg = part.mesh.geom[i];
        tg.origTriIdx = triOffset + static_cast<uint32_t>(i);
        targetScene->mesh.geom.push_back(tg);
    }

    targetScene->mesh.shading.reserve(targetScene->mesh.shading.size() + part.mesh.shading.size());
    for (TriShading ts : part.mesh.shading) {
        if (ts.objectId != 0u) {
            ts.objectId += objIdOffset;
        } else if (partHasObjTables && objIdOffset > 0u) {
            ts.objectId = (ts.matId + 1u) + objIdOffset;
        }
        ts.matId += matOffset;
        if (ts.lightId >= 0) {
            ts.lightId += lightOffset;
        }
        targetScene->mesh.shading.push_back(ts);
    }
    if (!targetScene->mesh.vertexExtra.empty() || !part.mesh.vertexExtra.empty()) {
        TriVertexExtra defVe{};
        defVe.vcol0 = 0xFFFFFFFFu;
        defVe.vcol1 = 0xFFFFFFFFu;
        defVe.vcol2 = 0xFFFFFFFFu;
        if (targetScene->mesh.vertexExtra.size() < triOffset) {
            targetScene->mesh.vertexExtra.resize(triOffset, defVe);
        }
        if (part.mesh.vertexExtra.size() == part.mesh.shading.size()) {
            targetScene->mesh.vertexExtra.insert(targetScene->mesh.vertexExtra.end(),
                                                 part.mesh.vertexExtra.begin(),
                                                 part.mesh.vertexExtra.end());
        } else {
            targetScene->mesh.vertexExtra.resize(targetScene->mesh.shading.size(), defVe);
        }
    }

    targetScene->blasMeshes.reserve(targetScene->blasMeshes.size() + part.blasMeshes.size());
    for (HostTriangleMesh& bm : part.blasMeshes) {
        for (TriShading& ts : bm.shading) {
            ts.matId += matOffset;
        }
        targetScene->blasMeshes.push_back(std::move(bm));
    }

    targetScene->instances.reserve(targetScene->instances.size() + part.instances.size());
    for (size_t i = 0u; i < part.instances.size(); ++i) {
        HostInstanceDesc inst = part.instances[i];
        inst.blasIdx += blasOffset;
        if (inst.materialOverride != kNoMaterialOverride) {
            inst.materialOverride += matOffset;
        }
        if (inst.objectIdOverride != 0xFFFFFFFFu) {
            inst.objectIdOverride += objIdOffset;
        } else if (partHasObjTables && objIdOffset > 0u) {
            inst.objectIdOverride = static_cast<uint32_t>(i + 1u) + objIdOffset;
        }
        targetScene->instances.push_back(inst);
    }

    targetScene->instanceGroups.reserve(targetScene->instanceGroups.size() +
                                        part.instanceGroups.size());
    for (HostInstanceGroup grp : part.instanceGroups) {
        for (HostInstanceDesc& leaf : grp.leafInstances) {
            leaf.blasIdx += blasOffset;
            if (leaf.materialOverride != kNoMaterialOverride) {
                leaf.materialOverride += matOffset;
            }
            if (leaf.objectIdOverride != 0xFFFFFFFFu) {
                leaf.objectIdOverride += objIdOffset;
            }
        }
        for (HostChildGroupRef& child : grp.childGroups) {
            child.groupIdx += groupOffset;
            if (child.materialOverride != kNoMaterialOverride) {
                child.materialOverride += matOffset;
            }
            if (child.objectIdOverride != 0xFFFFFFFFu) {
                child.objectIdOverride += objIdOffset;
            }
        }
        targetScene->instanceGroups.push_back(std::move(grp));
    }

    targetScene->groupInstances.reserve(targetScene->groupInstances.size() +
                                        part.groupInstances.size());
    for (HostGroupInstance gi : part.groupInstances) {
        gi.groupIdx += groupOffset;
        if (gi.materialOverride != kNoMaterialOverride) {
            gi.materialOverride += matOffset;
        }
        if (gi.objectIdOverride != 0xFFFFFFFFu) {
            gi.objectIdOverride += objIdOffset;
        }
        targetScene->groupInstances.push_back(std::move(gi));
    }

    const bool targetHadCamera = targetScene->HasCamera();
    for (const NamedCamera& cam : part.cameras) {
        targetScene->cameras.push_back(cam);
    }
    if (!targetHadCamera && part.HasCamera()) {
        targetScene->activeCameraIndex = camOffset + part.ActiveCameraIndex();
    }
    const bool targetHadPhysicalSky = targetScene->usePhysicalSky;
    const bool targetHadEnvMap = targetScene->HasEnvMap();
    const bool adoptPartSky = part.usePhysicalSky && !targetHadPhysicalSky && !targetHadEnvMap;
    const size_t targetSkySlots = targetHadPhysicalSky ? 1u : 0u;
    const size_t partSkySlots = part.usePhysicalSky ? 1u : 0u;
    const size_t infOffset = targetSkySlots + targetScene->infiniteLights.size();
    const size_t partInfCount = part.infiniteLights.size();
    for (HostInfiniteLight& il : part.infiniteLights) {
        targetScene->infiniteLights.push_back(std::move(il));
    }
    if (adoptPartSky) {
        targetScene->usePhysicalSky = true;
        targetScene->physicalSky = part.physicalSky;
    }
    if (!targetScene->infiniteLightVisMasks.empty() || !part.infiniteLightVisMasks.empty()) {
        if (targetScene->infiniteLightVisMasks.size() < infOffset) {
            targetScene->infiniteLightVisMasks.resize(infOffset, kVisAll);
        }
        if (adoptPartSky) {
            uint8_t skyM =
                !part.infiniteLightVisMasks.empty() ? part.infiniteLightVisMasks[0] : kVisAll;
            targetScene->infiniteLightVisMasks.push_back(skyM);
        }
        if (partInfCount > 0u) {
            for (size_t i = 0u; i < partInfCount; ++i) {
                size_t srcIdx = partSkySlots + i;
                uint8_t m = (srcIdx < part.infiniteLightVisMasks.size())
                                ? part.infiniteLightVisMasks[srcIdx]
                                : kVisAll;
                targetScene->infiniteLightVisMasks.push_back(m);
            }
        } else if (!adoptPartSky && targetScene->infiniteLightVisMasks.empty() &&
                   !part.infiniteLightVisMasks.empty()) {
            targetScene->infiniteLightVisMasks = part.infiniteLightVisMasks;
        }
    }
    auto mergeInfMaskU64 = [&](std::vector<uint64_t>* dst, const std::vector<uint64_t>& src) {
        if (dst->empty() && src.empty()) return;
        if (dst->size() < infOffset) {
            dst->resize(infOffset, kDefaultLinkMask);
        }
        if (adoptPartSky) {
            uint64_t skyM = !src.empty() ? src[0] : kDefaultLinkMask;
            dst->push_back(skyM);
        }
        if (partInfCount > 0u) {
            for (size_t i = 0u; i < partInfCount; ++i) {
                size_t srcIdx = partSkySlots + i;
                uint64_t m = (srcIdx < src.size()) ? src[srcIdx] : kDefaultLinkMask;
                dst->push_back(m);
            }
        } else if (!adoptPartSky && dst->empty() && !src.empty()) {
            *dst = src;
        }
    };
    mergeInfMaskU64(&targetScene->infiniteLightLinkMasks, part.infiniteLightLinkMasks);
    mergeInfMaskU64(&targetScene->infiniteShadowLinkMasks, part.infiniteShadowLinkMasks);
    if (!targetScene->infiniteLightGroups.empty() || !part.infiniteLightGroups.empty()) {
        if (targetScene->infiniteLightGroups.size() < infOffset) {
            targetScene->infiniteLightGroups.resize(infOffset, 0u);
        }
        if (adoptPartSky) {
            uint8_t skyG = !part.infiniteLightGroups.empty() ? part.infiniteLightGroups[0] : 0u;
            targetScene->infiniteLightGroups.push_back(remapLightGroup(skyG));
        }
        if (partInfCount > 0u) {
            for (size_t i = 0u; i < partInfCount; ++i) {
                size_t srcIdx = partSkySlots + i;
                uint8_t g = (srcIdx < part.infiniteLightGroups.size())
                                ? part.infiniteLightGroups[srcIdx]
                                : 0u;
                targetScene->infiniteLightGroups.push_back(remapLightGroup(g));
            }
        } else if (!adoptPartSky && targetScene->infiniteLightGroups.empty() &&
                   !part.infiniteLightGroups.empty()) {
            targetScene->infiniteLightGroups.reserve(part.infiniteLightGroups.size());
            for (uint8_t g : part.infiniteLightGroups) {
                targetScene->infiniteLightGroups.push_back(remapLightGroup(g));
            }
        }
    }
    for (const GpuPortalLight& portal : part.portals) {
        targetScene->portals.push_back(portal);
    }
    if (!targetScene->hasFilmResolution && part.hasFilmResolution) {
        targetScene->filmWidth = part.filmWidth;
        targetScene->filmHeight = part.filmHeight;
        targetScene->hasFilmResolution = true;
    }
    MergeRenderDirectives(part.renderDirectives, &targetScene->renderDirectives);
    if (part.enableSky && !targetScene->enableSky) {
        targetScene->enableSky = true;
        targetScene->skyIntensity = part.skyIntensity;
    }

    for (HostVolumeGrid& vg : part.volumes) {
        targetScene->volumes.push_back(std::move(vg));
    }
    for (const GpuMediumTransform& mxf : part.mediumTransforms) {
        targetScene->mediumTransforms.push_back(mxf);
    }
    for (GpuMedium med : part.media) {
        RemapTexId(&med.volumeIdx, volOffset);
        RemapTexId(&med.transformIdx, medXformOffset);
        RemapTexId(&med.sigmaASpdId, spdOffset);
        targetScene->media.push_back(med);
    }
    if (targetScene->cameraMediumId < 0 && part.cameraMediumId >= 0) {
        targetScene->cameraMediumId = part.cameraMediumId + medOffset;
    }
    for (const GpuExtraPrimTransform& xf : part.extraPrimTransforms) {
        targetScene->extraPrimTransforms.push_back(xf);
    }
    for (const GpuExtraPrimMotion& mot : part.extraPrimMotion) {
        targetScene->extraPrimMotion.push_back(mot);
    }
    for (GpuCurve cv : part.curves) {
        cv.matId += matOffset;
        targetScene->curves.push_back(cv);
    }
    if (!targetScene->curveExts.empty() || !part.curveExts.empty() ||
        (partHasObjTables && objIdOffset > 0u && !part.curves.empty())) {
        GpuCurveExt defExt{};
        defExt.n0 = Normal3f(0.0f, 1.0f, 0.0f);
        defExt.transformIdx = kInvalidExtraIndex;
        defExt.n1 = Normal3f(0.0f, 1.0f, 0.0f);
        defExt.motionIdx = kInvalidExtraIndex;
        defExt.objectId = 0u;
        if (targetScene->curveExts.size() < curveOffset) {
            targetScene->curveExts.resize(curveOffset, defExt);
        }
        for (size_t i = 0; i < part.curves.size(); ++i) {
            GpuCurveExt ext = (i < part.curveExts.size()) ? part.curveExts[i] : defExt;
            if (ext.transformIdx != kInvalidExtraIndex) ext.transformIdx += extraXformOffset;
            if (ext.motionIdx != kInvalidExtraIndex) ext.motionIdx += extraMotionOffset;
            if (ext.objectId != 0u) {
                ext.objectId += objIdOffset;
            } else if (partHasObjTables && objIdOffset > 0u) {
                ext.objectId = (part.curves[i].matId + 1u) + objIdOffset;
            }
            targetScene->curveExts.push_back(ext);
        }
    }
    if (!targetScene->curveMotion.empty() || !part.curveMotion.empty()) {
        if (targetScene->curveMotion.size() < curveOffset) {
            targetScene->curveMotion.resize(curveOffset, GpuCurveMotion{});
        }
        if (part.curveMotion.size() == part.curves.size()) {
            targetScene->curveMotion.insert(targetScene->curveMotion.end(),
                                            part.curveMotion.begin(), part.curveMotion.end());
        } else {
            targetScene->curveMotion.resize(targetScene->curves.size(), GpuCurveMotion{});
        }
    }
    for (GpuSpherePrim sp : part.spherePrims) {
        sp.matId += matOffset;
        targetScene->spherePrims.push_back(sp);
    }
    for (GpuAnalyticPrim ap : part.analyticPrims) {
        if (ap.objectId != 0u) {
            ap.objectId += objIdOffset;
        } else if (partHasObjTables && objIdOffset > 0u) {
            ap.objectId = (ap.matId + 1u) + objIdOffset;
        }
        ap.matId += matOffset;
        if (ap.transformIdx != kInvalidExtraIndex) ap.transformIdx += extraXformOffset;
        if (ap.motionIdx != kInvalidExtraIndex) ap.motionIdx += extraMotionOffset;
        targetScene->analyticPrims.push_back(ap);
    }
    const uint32_t rampOffset = static_cast<uint32_t>(targetScene->proceduralRampStops.size());
    targetScene->proceduralRampStops.insert(targetScene->proceduralRampStops.end(),
                                            part.proceduralRampStops.begin(),
                                            part.proceduralRampStops.end());
    for (GpuProceduralNode pn : part.proceduralNodes) {
        RemapProceduralNodeOffsets(&pn, procOffset, texOffset, rampOffset);
        targetScene->proceduralNodes.push_back(pn);
    }
    for (HostProceduralMaterialBinding pb : part.proceduralBindings) {
        RemapProceduralBindingOffsets(&pb, matOffset, procOffset);
        targetScene->proceduralBindings.push_back(pb);
    }
    if (partHasMotion && !targetHadMotion) {
        targetScene->motionTimeStart = part.motionTimeStart;
        targetScene->motionTimeEnd = part.motionTimeEnd;
    }

    const size_t newTriCount = targetScene->mesh.geom.size();
    const size_t partTriCount = part.mesh.geom.size();
    if (!targetScene->triMotion.empty() || !part.triMotion.empty()) {
        if (targetScene->triMotion.size() < triOffset) {
            targetScene->triMotion.resize(triOffset, TriGeomMotion{});
        }
        if (part.triMotion.size() == partTriCount) {
            targetScene->triMotion.insert(targetScene->triMotion.end(), part.triMotion.begin(),
                                          part.triMotion.end());
        } else {
            targetScene->triMotion.resize(newTriCount, TriGeomMotion{});
        }
    }
    if (!targetScene->triNormalMotion.empty() || !part.triNormalMotion.empty()) {
        if (targetScene->triNormalMotion.size() < triOffset) {
            targetScene->triNormalMotion.resize(triOffset, TriNormalMotion{});
        }
        if (part.triNormalMotion.size() == partTriCount) {
            targetScene->triNormalMotion.insert(targetScene->triNormalMotion.end(),
                                                part.triNormalMotion.begin(),
                                                part.triNormalMotion.end());
        } else {
            targetScene->triNormalMotion.resize(newTriCount, TriNormalMotion{});
        }
    }
    if (!targetScene->blasTriMotion.empty() || !part.blasTriMotion.empty()) {
        targetScene->blasTriMotion.resize(blasOffset);
        const size_t copyCount = std::min(part.blasTriMotion.size(), part.blasMeshes.size());
        for (size_t bi = 0; bi < copyCount; ++bi) {
            targetScene->blasTriMotion.push_back(std::move(part.blasTriMotion[bi]));
        }
        targetScene->blasTriMotion.resize(targetScene->blasMeshes.size());
    }
    if (!targetScene->blasTriNormalMotion.empty() || !part.blasTriNormalMotion.empty()) {
        targetScene->blasTriNormalMotion.resize(blasOffset);
        const size_t copyCount = std::min(part.blasTriNormalMotion.size(), part.blasMeshes.size());
        for (size_t bi = 0; bi < copyCount; ++bi) {
            targetScene->blasTriNormalMotion.push_back(std::move(part.blasTriNormalMotion[bi]));
        }
        targetScene->blasTriNormalMotion.resize(targetScene->blasMeshes.size());
    }
    auto resamplePointKeys = [](const std::vector<std::vector<Point3f>>& src, size_t dstKeys) {
        std::vector<std::vector<Point3f>> out(dstKeys);
        if (src.size() < 2u || dstKeys < 2u) return out;
        const size_t n = src[0].size();
        for (size_t k = 0; k < dstKeys; ++k) {
            out[k].resize(n);
            float pos = static_cast<float>(k) / static_cast<float>(dstKeys - 1u) *
                        static_cast<float>(src.size() - 1u);
            size_t k0 = static_cast<size_t>(pos);
            size_t k1 = std::min(k0 + 1u, src.size() - 1u);
            float f = pos - static_cast<float>(k0);
            for (size_t i = 0; i < n; ++i) {
                out[k][i] = Lerp(f, src[k0][i], src[k1][i]);
            }
        }
        return out;
    };
    auto resampleNormalKeys = [](const std::vector<std::vector<Normal3f>>& src, size_t dstKeys) {
        std::vector<std::vector<Normal3f>> out(dstKeys);
        if (src.size() < 2u || dstKeys < 2u) return out;
        const size_t n = src[0].size();
        for (size_t k = 0; k < dstKeys; ++k) {
            out[k].resize(n);
            float pos = static_cast<float>(k) / static_cast<float>(dstKeys - 1u) *
                        static_cast<float>(src.size() - 1u);
            size_t k0 = static_cast<size_t>(pos);
            size_t k1 = std::min(k0 + 1u, src.size() - 1u);
            float f = pos - static_cast<float>(k0);
            for (size_t i = 0; i < n; ++i) {
                Normal3f nBlend = Lerp(f, src[k0][i], src[k1][i]);
                float l2 = LengthSquared(nBlend);
                out[k][i] = (l2 > 1e-12f) ? (nBlend / std::sqrt(l2)) : src[k0][i];
            }
        }
        return out;
    };
    auto resampleInstKeys = [](const InstanceKeyframesByTime& src, size_t dstKeys) {
        InstanceKeyframesByTime out(dstKeys);
        if (src.size() < 2u || dstKeys < 2u) return out;
        const size_t nInst = src[0].size();
        for (size_t k = 0; k < dstKeys; ++k) {
            out[k].resize(nInst);
        }
        std::vector<Mat4f> mats(src.size());
        for (size_t ii = 0; ii < nInst; ++ii) {
            for (size_t k = 0; k < src.size(); ++k) {
                mats[k] = src[k][ii];
            }
            AnimatedTransform at = AnimatedTransform::FromMatrices(mats, 0.0f, 1.0f);
            for (size_t k = 0; k < dstKeys; ++k) {
                float u = static_cast<float>(k) / static_cast<float>(dstKeys - 1u);
                out[k][ii] = at.Evaluate(u);
            }
        }
        return out;
    };

    const size_t prevVerts = static_cast<size_t>(triOffset) * 3u;
    const size_t partVerts = partTriCount * 3u;
    MergeKeyframedTrack(
        &targetScene->triKeyVerts, part.triKeyVerts, prevVerts, partVerts, 0u, resamplePointKeys,
        [&](size_t numKeys, std::vector<std::vector<Point3f>>* dst) {
            const bool hasTgtDelta = (targetScene->triMotion.size() >= triOffset);
            for (size_t k = 0; k < numKeys; ++k) {
                const float u = static_cast<float>(k) / static_cast<float>(numKeys - 1u);
                auto& keyOut = (*dst)[k];
                for (size_t ti = 0; ti < triOffset; ++ti) {
                    const TriGeom& tg = targetScene->mesh.geom[ti];
                    keyOut.push_back(
                        tg.v0 + (hasTgtDelta ? u * targetScene->triMotion[ti].dv0 : Vec3f(0.0f)));
                    keyOut.push_back(
                        tg.v1 + (hasTgtDelta ? u * targetScene->triMotion[ti].dv1 : Vec3f(0.0f)));
                    keyOut.push_back(
                        tg.v2 + (hasTgtDelta ? u * targetScene->triMotion[ti].dv2 : Vec3f(0.0f)));
                }
            }
        },
        [&](size_t numKeys, std::vector<std::vector<Point3f>>* dst) {
            const bool partHasDelta = (part.triMotion.size() == partTriCount);
            for (size_t k = 0; k < numKeys; ++k) {
                const float u = static_cast<float>(k) / static_cast<float>(numKeys - 1u);
                auto& keyOut = (*dst)[k];
                for (size_t ti = 0; ti < partTriCount; ++ti) {
                    const TriGeom& tg = targetScene->mesh.geom[triOffset + ti];
                    keyOut.push_back(tg.v0 +
                                     (partHasDelta ? u * part.triMotion[ti].dv0 : Vec3f(0.0f)));
                    keyOut.push_back(tg.v1 +
                                     (partHasDelta ? u * part.triMotion[ti].dv1 : Vec3f(0.0f)));
                    keyOut.push_back(tg.v2 +
                                     (partHasDelta ? u * part.triMotion[ti].dv2 : Vec3f(0.0f)));
                }
            }
        });

    auto interpNormal = [](const Normal3f& n, const Normal3f& dn, float u) -> Normal3f {
        Normal3f v = n + u * dn;
        float l2 = LengthSquared(v);
        return (l2 > 1e-12f) ? (v / std::sqrt(l2)) : n;
    };
    const size_t forcedNormalKeys =
        (targetScene->triKeyVerts.size() >= 2u) ? targetScene->triKeyVerts.size() : 0u;
    MergeKeyframedTrack(
        &targetScene->triKeyNormals, part.triKeyNormals, prevVerts, partVerts, forcedNormalKeys,
        resampleNormalKeys,
        [&](size_t numKeys, std::vector<std::vector<Normal3f>>* dst) {
            const bool hasTgtNormDelta = (targetScene->triNormalMotion.size() >= triOffset);
            for (size_t k = 0; k < numKeys; ++k) {
                const float u = static_cast<float>(k) / static_cast<float>(numKeys - 1u);
                auto& keyOut = (*dst)[k];
                for (size_t ti = 0; ti < triOffset; ++ti) {
                    const TriShading& ts = targetScene->mesh.shading[ti];
                    if (hasTgtNormDelta) {
                        const TriNormalMotion& tnm = targetScene->triNormalMotion[ti];
                        keyOut.push_back(interpNormal(ts.n0, tnm.dn0, u));
                        keyOut.push_back(interpNormal(ts.n1, tnm.dn1, u));
                        keyOut.push_back(interpNormal(ts.n2, tnm.dn2, u));
                    } else {
                        keyOut.push_back(ts.n0);
                        keyOut.push_back(ts.n1);
                        keyOut.push_back(ts.n2);
                    }
                }
            }
        },
        [&](size_t numKeys, std::vector<std::vector<Normal3f>>* dst) {
            const bool partHasNormDelta = (part.triNormalMotion.size() == partTriCount);
            for (size_t k = 0; k < numKeys; ++k) {
                const float u = static_cast<float>(k) / static_cast<float>(numKeys - 1u);
                auto& keyOut = (*dst)[k];
                for (size_t ti = 0; ti < partTriCount; ++ti) {
                    const TriShading& ts = targetScene->mesh.shading[triOffset + ti];
                    if (partHasNormDelta) {
                        const TriNormalMotion& tnm = part.triNormalMotion[ti];
                        keyOut.push_back(interpNormal(ts.n0, tnm.dn0, u));
                        keyOut.push_back(interpNormal(ts.n1, tnm.dn1, u));
                        keyOut.push_back(interpNormal(ts.n2, tnm.dn2, u));
                    } else {
                        keyOut.push_back(ts.n0);
                        keyOut.push_back(ts.n1);
                        keyOut.push_back(ts.n2);
                    }
                }
            }
        });

    MergeKeyframedTrack(
        &targetScene->instanceKeyTransforms, part.instanceKeyTransforms, instOffset,
        part.instances.size(), 0u, resampleInstKeys,
        [&](size_t numKeys, InstanceKeyframesByTime* dst) {
            for (size_t k = 0; k < numKeys; ++k) {
                auto& keyOut = (*dst)[k];
                for (size_t ii = 0; ii < instOffset; ++ii) {
                    keyOut.push_back(targetScene->instances[ii].objToWorld);
                }
            }
        },
        [&](size_t numKeys, InstanceKeyframesByTime* dst) {
            for (size_t k = 0; k < numKeys; ++k) {
                auto& keyOut = (*dst)[k];
                for (const HostInstanceDesc& inst : part.instances) {
                    keyOut.push_back(inst.objToWorld);
                }
            }
        });
    if (!part.animation.Empty()) {
        AppendSceneAnimation(&targetScene->animation, part.animation,
                             static_cast<uint32_t>(instOffset), triOffset, camOffset,
                             punctualOffset, matOffset);
    }

    for (GpuSpectralCurve sc : part.spectralCurves) {
        sc.offset += spdSampleOffset;
        targetScene->spectralCurves.push_back(sc);
    }
    targetScene->spdSamples.insert(targetScene->spdSamples.end(), part.spdSamples.begin(),
                                   part.spdSamples.end());
    if (!targetScene->materialSpectral.empty() || !part.materialSpectral.empty()) {
        if (targetScene->materialSpectral.size() < matOffset) {
            targetScene->materialSpectral.resize(matOffset, GpuMaterialSpectral{});
        }
        for (size_t i = 0; i < part.materials.size(); ++i) {
            GpuMaterialSpectral ms = (i < part.materialSpectral.size()) ? part.materialSpectral[i]
                                                                        : GpuMaterialSpectral{};
            RemapTexId(&ms.albedoSpdId, spdOffset);
            RemapTexId(&ms.etaSpdId, spdOffset);
            RemapTexId(&ms.kSpdId, spdOffset);
            RemapTexId(&ms.sellmeierSpdId, spdOffset);
            targetScene->materialSpectral.push_back(ms);
        }
    }

    if (targetScene->name.empty()) {
        targetScene->name = part.name;
    } else {
        targetScene->name += "+" + part.name;
    }
    return true;
}

bool LoadScenesFromFiles(const std::vector<std::string>& paths, SceneData* outScene,
                         const SceneLoaderOptions& opts) {
    if (paths.empty() || outScene == nullptr) return false;
    *outScene = SceneData{};
    for (const std::string& p : paths) {
        if (!AppendSceneFromFile(p, outScene, opts)) {
            return false;
        }
    }
    FinalizeLoadedScene(outScene);
    return true;
}

bool LoadAndPrepareScene(const SceneSessionLoadParams& params, PreparedSceneSession* out,
                         SceneData* outPreSubdivSnapshot) {
    if (out == nullptr) return false;
    *out = PreparedSceneSession{};

    if (!params.sceneFiles.empty()) {
        if (!LoadScenesFromFiles(params.sceneFiles, &out->scene, params.loader)) {
            if (!params.fallbackToBuiltinOnError) {
                return false;
            }
            out->scene = CreateBuiltinScene(params.builtinScene);
        }
    } else {
        out->scene = CreateBuiltinScene(params.builtinScene);
    }

    if (!ApplyLightingOverrides(params.lighting, &out->scene)) {
        if (!params.fallbackToBuiltinOnError) {
            return false;
        }
    }
    ApplySceneAnimationOverrides(&out->scene, params.geometry);
    CaptureSceneAnimationMotion(&out->scene, params.animTime, params.camera.shutterTime,
                                params.camera.shutterOpen, params.camera.shutterClose,
                                params.camera.motionSteps);

    out->renderWidth = params.width.value_or(1280u);
    out->renderHeight = params.height.value_or(720u);
    if (!params.width.has_value() && !params.height.has_value() && out->scene.hasFilmResolution &&
        out->scene.filmWidth > 0u && out->scene.filmHeight > 0u) {
        out->renderWidth = out->scene.filmWidth;
        out->renderHeight = out->scene.filmHeight;
    }

    if (!out->scene.HasCamera()) {
        out->scene.ActiveCamera() = AutoFrameCamera(out->scene);
    }
    if (params.camera.cameraIdx.has_value()) {
        const int reqIdx = *params.camera.cameraIdx;
        if (reqIdx >= 0 && static_cast<size_t>(reqIdx) < out->scene.cameras.size()) {
            out->scene.activeCameraIndex = static_cast<uint32_t>(reqIdx);
        } else {
            std::fprintf(stderr, "Camera index %d out of range (%zu cameras available)\n", reqIdx,
                         out->scene.cameras.size());
            if (!params.fallbackToBuiltinOnError) {
                return false;
            }
        }
    }
    ApplyCameraCliOverrides(params.camera, &out->scene.ActiveCamera(), out->renderWidth,
                            out->renderHeight);

    if (outPreSubdivSnapshot != nullptr) {
        *outPreSubdivSnapshot = out->scene;
    }

    if (!ApplySceneGeometryOverrides(&out->scene, params.geometry, out->renderHeight)) {
        if (!params.fallbackToBuiltinOnError) {
            return false;
        }
    }

    out->resolvedBvhCachePath = params.bvhCachePath;
    if (out->resolvedBvhCachePath == "auto" && !params.sceneFiles.empty()) {
        out->resolvedBvhCachePath = params.sceneFiles.front() + ".bvhcache";
    }
    out->useGpuLbvh = (params.geometry.bvhBuilder == "lbvh");
    return true;
}

} // namespace pbrt
