#include "scene/scene_loader.hpp"

#include "core/io_utils.hpp"
#include "core/path_config.hpp"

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
    auto fillIfUnset = [](auto& dstOpt, const auto& srcOpt) {
        if (!dstOpt.has_value() && srcOpt.has_value()) dstOpt = srcOpt;
    };
    fillIfUnset(dst->samplerName, src.samplerName);
    fillIfUnset(dst->spp, src.spp);
    fillIfUnset(dst->integratorName, src.integratorName);
    fillIfUnset(dst->maxDepth, src.maxDepth);
    fillIfUnset(dst->pixelFilterName, src.pixelFilterName);
    fillIfUnset(dst->filterRadius, src.filterRadius);
    fillIfUnset(dst->filterSigma, src.filterSigma);
    fillIfUnset(dst->filterB, src.filterB);
    fillIfUnset(dst->filterC, src.filterC);
    fillIfUnset(dst->filmFilename, src.filmFilename);
    fillIfUnset(dst->cropWindow, src.cropWindow);
    fillIfUnset(dst->filmScale, src.filmScale);
    fillIfUnset(dst->regularize, src.regularize);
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

template <typename T> void AppendMoved(std::vector<T>* dst, std::vector<T>* src) {
    dst->insert(dst->end(), std::make_move_iterator(src->begin()),
                std::make_move_iterator(src->end()));
}

template <typename T, typename RemapFn>
void AppendRemapped(std::vector<T>* dst, const std::vector<T>& src, RemapFn&& remap) {
    dst->reserve(dst->size() + src.size());
    for (T elem : src) {
        remap(&elem);
        dst->push_back(std::move(elem));
    }
}

template <typename T>
void AppendPaddedSideTable(std::vector<T>* dst, const std::vector<T>& src, size_t baseCount,
                           size_t partCount, const std::type_identity_t<T>& defVal) {
    if (dst->empty() && src.empty()) return;
    if (dst->size() < baseCount) {
        dst->resize(baseCount, defVal);
    }
    dst->reserve(dst->size() + partCount);
    for (size_t i = 0u; i < partCount; ++i) {
        dst->push_back((i < src.size()) ? src[i] : defVal);
    }
}

template <typename T, typename TransformFn>
void AppendPaddedSideTable(std::vector<T>* dst, const std::vector<T>& src, size_t baseCount,
                           size_t partCount, const std::type_identity_t<T>& defVal,
                           TransformFn&& transform, bool forceCreate = false) {
    if (!forceCreate && dst->empty() && src.empty()) return;
    if (dst->size() < baseCount) {
        dst->resize(baseCount, defVal);
    }
    dst->reserve(dst->size() + partCount);
    for (size_t i = 0u; i < partCount; ++i) {
        T elem = (i < src.size()) ? src[i] : defVal;
        transform(&elem, i);
        dst->push_back(std::move(elem));
    }
}

template <typename T>
void AppendExactOrDefaultSideTable(std::vector<T>* dst, const std::vector<T>& src, size_t baseCount,
                                   size_t partCount, size_t finalCount,
                                   const std::type_identity_t<T>& defVal = T{}) {
    if (dst->empty() && src.empty()) return;
    if (dst->size() < baseCount) {
        dst->resize(baseCount, defVal);
    }
    if (src.size() == partCount) {
        dst->insert(dst->end(), src.begin(), src.end());
    } else {
        dst->resize(finalCount, defVal);
    }
}

template <typename T>
void AppendMovedPaddedTable(std::vector<T>* dst, std::vector<T>* src, size_t baseCount,
                            size_t partLimit, size_t finalCount) {
    if (dst->empty() && src->empty()) return;
    dst->resize(baseCount);
    const size_t copyCount = std::min(src->size(), partLimit);
    for (size_t i = 0u; i < copyCount; ++i) {
        dst->push_back(std::move((*src)[i]));
    }
    dst->resize(finalCount);
}

template <typename T, typename TransformFn>
void MergeInfiniteLightSideTable(std::vector<T>* dst, const std::vector<T>& src, size_t infOffset,
                                 bool adoptPartSky, size_t partSkySlots, size_t partInfCount,
                                 const std::type_identity_t<T>& defVal, TransformFn&& transform) {
    if (dst->empty() && src.empty()) return;
    if (dst->size() < infOffset) {
        dst->resize(infOffset, defVal);
    }
    if (adoptPartSky) {
        dst->push_back(transform(!src.empty() ? src[0] : defVal));
    }
    if (partInfCount > 0u) {
        for (size_t i = 0u; i < partInfCount; ++i) {
            const size_t srcIdx = partSkySlots + i;
            dst->push_back(transform((srcIdx < src.size()) ? src[srcIdx] : defVal));
        }
    } else if (!adoptPartSky && dst->empty() && !src.empty()) {
        dst->reserve(src.size());
        for (const T& v : src) {
            dst->push_back(transform(v));
        }
    }
}

template <typename T>
void MergeInfiniteLightSideTable(std::vector<T>* dst, const std::vector<T>& src, size_t infOffset,
                                 bool adoptPartSky, size_t partSkySlots, size_t partInfCount,
                                 const std::type_identity_t<T>& defVal) {
    MergeInfiniteLightSideTable(dst, src, infOffset, adoptPartSky, partSkySlots, partInfCount,
                                defVal, [](const T& v) { return v; });
}

template <typename T, typename IsDefaultFn, typename MergeFn>
void MergeObjectIdTable(std::vector<T>* dst, const std::vector<T>& src, uint32_t objIdOffset,
                        const std::type_identity_t<T>& defVal, IsDefaultFn&& isDefault,
                        MergeFn&& mergeElem) {
    if (src.empty()) return;
    const size_t dstSize = static_cast<size_t>(objIdOffset) + src.size();
    if (dst->size() < dstSize) {
        dst->resize(dstSize, defVal);
    }
    for (size_t i = 0u; i < src.size(); ++i) {
        if (isDefault(src[i])) continue;
        const size_t dstIdx = (i == 0u) ? 0u : (static_cast<size_t>(objIdOffset) + i);
        mergeElem(&(*dst)[dstIdx], src[i]);
    }
}

template <typename T, typename BlendFn>
std::vector<std::vector<T>> ResampleLinearKeys(const std::vector<std::vector<T>>& src,
                                               size_t dstKeys, BlendFn&& blend) {
    std::vector<std::vector<T>> out(dstKeys);
    if (src.size() < 2u || dstKeys < 2u) return out;
    const size_t n = src[0].size();
    for (size_t k = 0; k < dstKeys; ++k) {
        out[k].resize(n);
        const float pos = static_cast<float>(k) / static_cast<float>(dstKeys - 1u) *
                          static_cast<float>(src.size() - 1u);
        const size_t k0 = static_cast<size_t>(pos);
        const size_t k1 = std::min(k0 + 1u, src.size() - 1u);
        const float f = pos - static_cast<float>(k0);
        for (size_t i = 0; i < n; ++i) {
            out[k][i] = blend(f, src[k0][i], src[k1][i]);
        }
    }
    return out;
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

namespace {

bool SceneHasMotionData(const SceneData& s) {
    if (!s.triMotion.empty() || !s.triNormalMotion.empty() || !s.triKeyVerts.empty() ||
        !s.triKeyNormals.empty() || !s.instanceKeyTransforms.empty() || !s.curveMotion.empty() ||
        !s.extraPrimMotion.empty()) {
        return true;
    }
    for (const auto& bm : s.blasTriMotion) {
        if (!bm.empty()) return true;
    }
    for (const auto& bnm : s.blasTriNormalMotion) {
        if (!bnm.empty()) return true;
    }
    return false;
}

uint32_t ComputeMaxSceneObjId(const SceneData& s) {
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
}

bool SceneHasExplicitObjIds(const SceneData& part) {
    for (const TriShading& ts : part.mesh.shading) {
        if (ts.objectId != 0u) return true;
    }
    for (const HostInstanceDesc& inst : part.instances) {
        if (inst.objectIdOverride != 0xFFFFFFFFu) return true;
    }
    for (const HostGroupInstance& gi : part.groupInstances) {
        if (gi.objectIdOverride != 0xFFFFFFFFu) return true;
    }
    return false;
}

void RemapObjectIdValue(uint32_t* objId, uint32_t fallbackMatId, uint32_t objIdOffset,
                        bool partHasObjTables) {
    if (*objId != 0u) {
        *objId += objIdOffset;
    } else if (partHasObjTables && objIdOffset > 0u) {
        *objId = (fallbackMatId + 1u) + objIdOffset;
    }
}

void RemapMatAndObjOverrides(uint32_t* matOv, uint32_t* objOv, uint32_t matOffset,
                             uint32_t objIdOffset) {
    if (*matOv != kNoMaterialOverride) *matOv += matOffset;
    if (*objOv != 0xFFFFFFFFu) *objOv += objIdOffset;
}

void RemapAndAppendBlasAndInstances(
    std::vector<HostTriangleMesh>* dstBlas, std::vector<HostTriangleMesh>* srcBlas,
    std::vector<HostInstanceDesc>* dstInsts, const std::vector<HostInstanceDesc>& srcInsts,
    std::vector<HostInstanceGroup>* dstGroups, std::vector<HostInstanceGroup>* srcGroups,
    std::vector<HostGroupInstance>* dstGroupInsts, std::vector<HostGroupInstance>* srcGroupInsts,
    uint32_t blasOffset, uint32_t groupOffset, uint32_t matOffset, uint32_t objIdOffset,
    bool partHasObjTables) {
    dstBlas->reserve(dstBlas->size() + srcBlas->size());
    for (HostTriangleMesh& bm : *srcBlas) {
        for (TriShading& ts : bm.shading) {
            ts.matId += matOffset;
        }
        dstBlas->push_back(std::move(bm));
    }

    dstInsts->reserve(dstInsts->size() + srcInsts.size());
    for (size_t i = 0u; i < srcInsts.size(); ++i) {
        HostInstanceDesc inst = srcInsts[i];
        inst.blasIdx += blasOffset;
        if (inst.materialOverride != kNoMaterialOverride) {
            inst.materialOverride += matOffset;
        }
        if (inst.objectIdOverride != 0xFFFFFFFFu) {
            inst.objectIdOverride += objIdOffset;
        } else if (partHasObjTables && objIdOffset > 0u) {
            inst.objectIdOverride = static_cast<uint32_t>(i + 1u) + objIdOffset;
        }
        dstInsts->push_back(inst);
    }

    dstGroups->reserve(dstGroups->size() + srcGroups->size());
    for (HostInstanceGroup& grp : *srcGroups) {
        for (HostInstanceDesc& leaf : grp.leafInstances) {
            leaf.blasIdx += blasOffset;
            RemapMatAndObjOverrides(&leaf.materialOverride, &leaf.objectIdOverride, matOffset,
                                    objIdOffset);
        }
        for (HostChildGroupRef& child : grp.childGroups) {
            child.groupIdx += groupOffset;
            RemapMatAndObjOverrides(&child.materialOverride, &child.objectIdOverride, matOffset,
                                    objIdOffset);
        }
        dstGroups->push_back(std::move(grp));
    }

    dstGroupInsts->reserve(dstGroupInsts->size() + srcGroupInsts->size());
    for (HostGroupInstance& gi : *srcGroupInsts) {
        gi.groupIdx += groupOffset;
        RemapMatAndObjOverrides(&gi.materialOverride, &gi.objectIdOverride, matOffset, objIdOffset);
        dstGroupInsts->push_back(std::move(gi));
    }
}

std::vector<std::vector<Point3f>> ResamplePointKeyTrack(const std::vector<std::vector<Point3f>>& s,
                                                        size_t dstKeys) {
    return ResampleLinearKeys(
        s, dstKeys, [](float f, const Point3f& a, const Point3f& b) { return Lerp(f, a, b); });
}

std::vector<std::vector<Normal3f>>
ResampleNormalKeyTrack(const std::vector<std::vector<Normal3f>>& s, size_t dstKeys) {
    return ResampleLinearKeys(s, dstKeys, [](float f, const Normal3f& a, const Normal3f& b) {
        Normal3f nBlend = Lerp(f, a, b);
        float l2 = LengthSquared(nBlend);
        return (l2 > 1e-12f) ? (nBlend / std::sqrt(l2)) : a;
    });
}

InstanceKeyframesByTime ResampleInstanceKeyTrack(const InstanceKeyframesByTime& src,
                                                 size_t dstKeys) {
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
}

void SynthTriVertKeyRange(size_t numKeys, std::vector<std::vector<Point3f>>* dst,
                          const std::vector<TriGeom>& geom, size_t startTri, size_t count,
                          const std::vector<TriGeomMotion>& motion, bool hasDelta) {
    for (size_t k = 0; k < numKeys; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(numKeys - 1u);
        auto& keyOut = (*dst)[k];
        for (size_t ti = 0; ti < count; ++ti) {
            const TriGeom& tg = geom[startTri + ti];
            keyOut.push_back(tg.v0 + (hasDelta ? u * motion[ti].dv0 : Vec3f(0.0f)));
            keyOut.push_back(tg.v1 + (hasDelta ? u * motion[ti].dv1 : Vec3f(0.0f)));
            keyOut.push_back(tg.v2 + (hasDelta ? u * motion[ti].dv2 : Vec3f(0.0f)));
        }
    }
}

void SynthTriNormalKeyRange(size_t numKeys, std::vector<std::vector<Normal3f>>* dst,
                            const std::vector<TriShading>& shading, size_t startTri, size_t count,
                            const std::vector<TriNormalMotion>& normMotion, bool hasNormDelta) {
    auto interpNormal = [](const Normal3f& n, const Normal3f& dn, float u) -> Normal3f {
        Normal3f v = n + u * dn;
        float l2 = LengthSquared(v);
        return (l2 > 1e-12f) ? (v / std::sqrt(l2)) : n;
    };
    for (size_t k = 0; k < numKeys; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(numKeys - 1u);
        auto& keyOut = (*dst)[k];
        for (size_t ti = 0; ti < count; ++ti) {
            const TriShading& ts = shading[startTri + ti];
            if (hasNormDelta) {
                const TriNormalMotion& tnm = normMotion[ti];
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
}

void SynthInstanceKeyRange(size_t numKeys, InstanceKeyframesByTime* dst,
                           const std::vector<HostInstanceDesc>& insts, size_t count) {
    for (size_t k = 0; k < numKeys; ++k) {
        auto& keyOut = (*dst)[k];
        for (size_t ii = 0; ii < count; ++ii) {
            keyOut.push_back(insts[ii].objToWorld);
        }
    }
}

void RemapAndAppendTriMesh(HostTriangleMesh* dstMesh, const HostTriangleMesh& partMesh,
                           uint32_t triOffset, uint32_t matOffset, int32_t lightOffset,
                           uint32_t objIdOffset, bool partHasObjTables) {
    dstMesh->geom.reserve(dstMesh->geom.size() + partMesh.geom.size());
    for (size_t i = 0; i < partMesh.geom.size(); ++i) {
        TriGeom tg = partMesh.geom[i];
        tg.origTriIdx = triOffset + static_cast<uint32_t>(i);
        dstMesh->geom.push_back(tg);
    }

    AppendRemapped(&dstMesh->shading, partMesh.shading, [&](TriShading* ts) {
        RemapObjectIdValue(&ts->objectId, ts->matId, objIdOffset, partHasObjTables);
        ts->matId += matOffset;
        RemapTexId(&ts->lightId, lightOffset);
    });
    TriVertexExtra defVe{};
    defVe.vcol0 = 0xFFFFFFFFu;
    defVe.vcol1 = 0xFFFFFFFFu;
    defVe.vcol2 = 0xFFFFFFFFu;
    AppendExactOrDefaultSideTable(&dstMesh->vertexExtra, partMesh.vertexExtra, triOffset,
                                  partMesh.shading.size(), dstMesh->shading.size(), defVe);
}

void MergeAllKeyframedTracks(std::vector<std::vector<Point3f>>* dstKeyVerts,
                             const std::vector<std::vector<Point3f>>& srcKeyVerts,
                             std::vector<std::vector<Normal3f>>* dstKeyNormals,
                             const std::vector<std::vector<Normal3f>>& srcKeyNormals,
                             InstanceKeyframesByTime* dstInstKeys,
                             const InstanceKeyframesByTime& srcInstKeys, const SceneData& target,
                             const SceneData& part, uint32_t triOffset, size_t instOffset) {
    const size_t partTriCount = part.mesh.geom.size();
    const size_t prevVerts = static_cast<size_t>(triOffset) * 3u;
    const size_t partVerts = partTriCount * 3u;
    MergeKeyframedTrack(
        dstKeyVerts, srcKeyVerts, prevVerts, partVerts, 0u, ResamplePointKeyTrack,
        [&](size_t numKeys, std::vector<std::vector<Point3f>>* dst) {
            SynthTriVertKeyRange(numKeys, dst, target.mesh.geom, 0u, triOffset, target.triMotion,
                                 target.triMotion.size() >= triOffset);
        },
        [&](size_t numKeys, std::vector<std::vector<Point3f>>* dst) {
            SynthTriVertKeyRange(numKeys, dst, target.mesh.geom, triOffset, partTriCount,
                                 part.triMotion, part.triMotion.size() == partTriCount);
        });

    const size_t forcedNormalKeys = (dstKeyVerts->size() >= 2u) ? dstKeyVerts->size() : 0u;
    MergeKeyframedTrack(
        dstKeyNormals, srcKeyNormals, prevVerts, partVerts, forcedNormalKeys,
        ResampleNormalKeyTrack,
        [&](size_t numKeys, std::vector<std::vector<Normal3f>>* dst) {
            SynthTriNormalKeyRange(numKeys, dst, target.mesh.shading, 0u, triOffset,
                                   target.triNormalMotion,
                                   target.triNormalMotion.size() >= triOffset);
        },
        [&](size_t numKeys, std::vector<std::vector<Normal3f>>* dst) {
            SynthTriNormalKeyRange(numKeys, dst, target.mesh.shading, triOffset, partTriCount,
                                   part.triNormalMotion,
                                   part.triNormalMotion.size() == partTriCount);
        });

    MergeKeyframedTrack(
        dstInstKeys, srcInstKeys, instOffset, part.instances.size(), 0u, ResampleInstanceKeyTrack,
        [&](size_t numKeys, InstanceKeyframesByTime* dst) {
            SynthInstanceKeyRange(numKeys, dst, target.instances, instOffset);
        },
        [&](size_t numKeys, InstanceKeyframesByTime* dst) {
            SynthInstanceKeyRange(numKeys, dst, part.instances, part.instances.size());
        });
}

void RemapAndAppendMaterialTables(
    std::vector<GpuMaterial>* dstMaterials, const std::vector<GpuMaterial>& srcMaterials,
    std::vector<GpuMaterialExt>* dstMatExt, const std::vector<GpuMaterialExt>& srcMatExt,
    std::vector<std::string>* dstMatNames, const std::vector<std::string>& srcMatNames,
    std::vector<GpuMaterialSpectral>* dstMatSpectral,
    const std::vector<GpuMaterialSpectral>& srcMatSpectral, uint32_t matOffset, int32_t texOffset,
    int32_t procOffset, int32_t medOffset, int32_t spdOffset) {
    AppendRemapped(dstMaterials, srcMaterials, [&](GpuMaterial* m) {
        RemapMaterialTextureIds(m, texOffset, procOffset);
        if (m->layerBottomMatId != 0xFFFFFFFFu) {
            m->layerBottomMatId += matOffset;
        }
    });
    GpuMaterialExt defMatExt{};
    InitDefaultMaterialExt(&defMatExt);
    AppendPaddedSideTable(dstMatExt, srcMatExt, matOffset, srcMaterials.size(), defMatExt,
                          [&](GpuMaterialExt* ext, size_t) {
                              RemapMaterialExtTextureIds(ext, texOffset);
                              RemapTexId(&ext->insideMediumId, medOffset);
                              RemapTexId(&ext->outsideMediumId, medOffset);
                              if (ext->mixMatId0 < srcMaterials.size()) {
                                  ext->mixMatId0 += matOffset;
                              }
                              if (ext->mixMatId1 < srcMaterials.size()) {
                                  ext->mixMatId1 += matOffset;
                              }
                          });
    AppendPaddedSideTable(dstMatNames, srcMatNames, matOffset, srcMaterials.size(), std::string{});
    AppendPaddedSideTable(dstMatSpectral, srcMatSpectral, matOffset, srcMaterials.size(),
                          GpuMaterialSpectral{}, [spdOffset](GpuMaterialSpectral* ms, size_t) {
                              RemapTexId(&ms->albedoSpdId, spdOffset);
                              RemapTexId(&ms->etaSpdId, spdOffset);
                              RemapTexId(&ms->kSpdId, spdOffset);
                              RemapTexId(&ms->sellmeierSpdId, spdOffset);
                          });
}

template <typename GroupRemapFn>
void RemapAndAppendLightTables(
    std::vector<GpuAreaLight>* dstArea, const std::vector<GpuAreaLight>& srcArea,
    std::vector<uint8_t>* dstAreaVis, const std::vector<uint8_t>& srcAreaVis,
    std::vector<uint64_t>* dstAreaLink, const std::vector<uint64_t>& srcAreaLink,
    std::vector<uint64_t>* dstAreaShadow, const std::vector<uint64_t>& srcAreaShadow,
    std::vector<uint8_t>* dstAreaGroups, const std::vector<uint8_t>& srcAreaGroups,
    std::vector<GpuPunctualLight>* dstPunctual, const std::vector<GpuPunctualLight>& srcPunctual,
    std::vector<uint8_t>* dstPunctualVis, const std::vector<uint8_t>& srcPunctualVis,
    std::vector<uint64_t>* dstPunctualLink, const std::vector<uint64_t>& srcPunctualLink,
    std::vector<uint64_t>* dstPunctualShadow, const std::vector<uint64_t>& srcPunctualShadow,
    std::vector<uint8_t>* dstPunctualGroups, const std::vector<uint8_t>& srcPunctualGroups,
    int32_t lightOffset, uint32_t punctualOffset, int32_t texOffset, int32_t spdOffset,
    GroupRemapFn remapLightGroupInPlace) {
    AppendRemapped(dstArea, srcArea, [&](GpuAreaLight* l) {
        RemapTexId(&l->emissiveTexId, texOffset);
        RemapTexId(&l->spdId, spdOffset);
    });
    const size_t areaBase = static_cast<size_t>(lightOffset);
    AppendPaddedSideTable(dstAreaVis, srcAreaVis, areaBase, srcArea.size(), kVisAll);
    AppendPaddedSideTable(dstAreaLink, srcAreaLink, areaBase, srcArea.size(), kDefaultLinkMask);
    AppendPaddedSideTable(dstAreaShadow, srcAreaShadow, areaBase, srcArea.size(), kDefaultLinkMask);
    AppendPaddedSideTable(dstAreaGroups, srcAreaGroups, areaBase, srcArea.size(), uint8_t{0u},
                          remapLightGroupInPlace);

    AppendRemapped(dstPunctual, srcPunctual, [&](GpuPunctualLight* pl) {
        int32_t pid = pl->ProfileTexId();
        if (pid >= 0) pl->SetProfileTexId(pid + texOffset);
        RemapTexId(&pl->spdId, spdOffset);
    });
    AppendPaddedSideTable(dstPunctualVis, srcPunctualVis, punctualOffset, srcPunctual.size(),
                          kVisAll);
    AppendPaddedSideTable(dstPunctualLink, srcPunctualLink, punctualOffset, srcPunctual.size(),
                          kDefaultLinkMask);
    AppendPaddedSideTable(dstPunctualShadow, srcPunctualShadow, punctualOffset, srcPunctual.size(),
                          kDefaultLinkMask);
    AppendPaddedSideTable(dstPunctualGroups, srcPunctualGroups, punctualOffset, srcPunctual.size(),
                          uint8_t{0u}, remapLightGroupInPlace);
}

void MergeSceneObjectTables(std::vector<std::string>* dstNames,
                            const std::vector<std::string>& srcNames, std::vector<uint8_t>* dstVis,
                            const std::vector<uint8_t>& srcVis, std::vector<uint64_t>* dstLightBits,
                            const std::vector<uint64_t>& srcLightBits,
                            std::vector<uint64_t>* dstShadowBits,
                            const std::vector<uint64_t>& srcShadowBits, uint32_t objIdOffset) {
    MergeObjectIdTable(
        dstNames, srcNames, objIdOffset, std::string{},
        [](const std::string& s) { return s.empty(); },
        [](std::string* d, const std::string& s) {
            if (d->empty()) *d = s;
        });
    MergeObjectIdTable(
        dstVis, srcVis, objIdOffset, kVisAll, [](uint8_t m) { return m == kVisAll; },
        [](uint8_t* d, uint8_t s) { *d = static_cast<uint8_t>(*d & s); });
    auto isDefaultObjBit = [](uint64_t b) { return b == kDefaultLinkBit; };
    auto mergeObjBit = [](uint64_t* d, uint64_t s) { *d = (*d == kDefaultLinkBit) ? s : (*d | s); };
    MergeObjectIdTable(dstLightBits, srcLightBits, objIdOffset, kDefaultLinkBit, isDefaultObjBit,
                       mergeObjBit);
    MergeObjectIdTable(dstShadowBits, srcShadowBits, objIdOffset, kDefaultLinkBit, isDefaultObjBit,
                       mergeObjBit);
}

void RemapAndAppendExtraPrimsAndProc(
    std::vector<GpuExtraPrimTransform>* dstExtraXform,
    const std::vector<GpuExtraPrimTransform>& srcExtraXform,
    std::vector<GpuExtraPrimMotion>* dstExtraMotion,
    const std::vector<GpuExtraPrimMotion>& srcExtraMotion, std::vector<GpuCurve>* dstCurves,
    const std::vector<GpuCurve>& srcCurves, std::vector<GpuCurveExt>* dstCurveExts,
    const std::vector<GpuCurveExt>& srcCurveExts, std::vector<GpuCurveMotion>* dstCurveMotion,
    const std::vector<GpuCurveMotion>& srcCurveMotion, std::vector<GpuSpherePrim>* dstSpheres,
    const std::vector<GpuSpherePrim>& srcSpheres, std::vector<GpuAnalyticPrim>* dstAnalytic,
    const std::vector<GpuAnalyticPrim>& srcAnalytic, std::vector<GpuColorRampStop>* dstRampStops,
    const std::vector<GpuColorRampStop>& srcRampStops, std::vector<GpuProceduralNode>* dstProcNodes,
    const std::vector<GpuProceduralNode>& srcProcNodes,
    std::vector<HostProceduralMaterialBinding>* dstProcBindings,
    const std::vector<HostProceduralMaterialBinding>& srcProcBindings, uint32_t matOffset,
    uint32_t curveOffset, uint32_t extraXformOffset, uint32_t extraMotionOffset,
    uint32_t objIdOffset, bool partHasObjTables, int32_t procOffset, int32_t texOffset) {
    dstExtraXform->insert(dstExtraXform->end(), srcExtraXform.begin(), srcExtraXform.end());
    dstExtraMotion->insert(dstExtraMotion->end(), srcExtraMotion.begin(), srcExtraMotion.end());
    AppendRemapped(dstCurves, srcCurves, [matOffset](GpuCurve* cv) { cv->matId += matOffset; });
    GpuCurveExt defCurveExt{};
    defCurveExt.n0 = Normal3f(0.0f, 1.0f, 0.0f);
    defCurveExt.transformIdx = kInvalidExtraIndex;
    defCurveExt.n1 = Normal3f(0.0f, 1.0f, 0.0f);
    defCurveExt.motionIdx = kInvalidExtraIndex;
    defCurveExt.objectId = 0u;
    AppendPaddedSideTable(
        dstCurveExts, srcCurveExts, curveOffset, srcCurves.size(), defCurveExt,
        [&](GpuCurveExt* ext, size_t i) {
            if (ext->transformIdx != kInvalidExtraIndex) ext->transformIdx += extraXformOffset;
            if (ext->motionIdx != kInvalidExtraIndex) ext->motionIdx += extraMotionOffset;
            RemapObjectIdValue(&ext->objectId, srcCurves[i].matId, objIdOffset, partHasObjTables);
        },
        partHasObjTables && objIdOffset > 0u && !srcCurves.empty());
    AppendExactOrDefaultSideTable(dstCurveMotion, srcCurveMotion, curveOffset, srcCurves.size(),
                                  dstCurves->size());
    AppendRemapped(dstSpheres, srcSpheres,
                   [matOffset](GpuSpherePrim* sp) { sp->matId += matOffset; });
    AppendRemapped(dstAnalytic, srcAnalytic, [&](GpuAnalyticPrim* ap) {
        RemapObjectIdValue(&ap->objectId, ap->matId, objIdOffset, partHasObjTables);
        ap->matId += matOffset;
        if (ap->transformIdx != kInvalidExtraIndex) ap->transformIdx += extraXformOffset;
        if (ap->motionIdx != kInvalidExtraIndex) ap->motionIdx += extraMotionOffset;
    });
    const uint32_t rampOffset = static_cast<uint32_t>(dstRampStops->size());
    dstRampStops->insert(dstRampStops->end(), srcRampStops.begin(), srcRampStops.end());
    AppendRemapped(dstProcNodes, srcProcNodes, [&](GpuProceduralNode* pn) {
        RemapProceduralNodeOffsets(pn, procOffset, texOffset, rampOffset);
    });
    AppendRemapped(dstProcBindings, srcProcBindings, [&](HostProceduralMaterialBinding* pb) {
        RemapProceduralBindingOffsets(pb, matOffset, procOffset);
    });
}

} // namespace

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

    const bool targetHadMotion = SceneHasMotionData(*targetScene);
    const bool partHasMotion = SceneHasMotionData(part);

    for (HostTexture& tex : part.textures) {
        for (int32_t& tid : tex.udim.tileTexIds) {
            RemapTexId(&tid, texOffset);
        }
    }
    AppendMoved(&targetScene->textures, &part.textures);

    RemapAndAppendMaterialTables(&targetScene->materials, part.materials, &targetScene->materialExt,
                                 part.materialExt, &targetScene->materialNames, part.materialNames,
                                 &targetScene->materialSpectral, part.materialSpectral, matOffset,
                                 texOffset, procOffset, medOffset, spdOffset);

    std::vector<uint8_t> partLightGroupRemap(part.lightGroupNames.size(), 0u);
    for (size_t g = 0u; g < part.lightGroupNames.size(); ++g) {
        partLightGroupRemap[g] = targetScene->GetOrAddLightGroup(part.lightGroupNames[g]);
    }
    auto remapLightGroup = [&](uint8_t srcGrp) -> uint8_t {
        if (srcGrp < partLightGroupRemap.size()) return partLightGroupRemap[srcGrp];
        return (srcGrp < kMaxLightGroups) ? srcGrp : 0u;
    };
    auto remapLightGroupInPlace = [&](uint8_t* g, size_t) { *g = remapLightGroup(*g); };

    RemapAndAppendLightTables(
        &targetScene->areaLights, part.areaLights, &targetScene->areaLightVisMasks,
        part.areaLightVisMasks, &targetScene->areaLightLinkMasks, part.areaLightLinkMasks,
        &targetScene->areaShadowLinkMasks, part.areaShadowLinkMasks, &targetScene->areaLightGroups,
        part.areaLightGroups, &targetScene->punctualLights, part.punctualLights,
        &targetScene->punctualLightVisMasks, part.punctualLightVisMasks,
        &targetScene->punctualLightLinkMasks, part.punctualLightLinkMasks,
        &targetScene->punctualShadowLinkMasks, part.punctualShadowLinkMasks,
        &targetScene->punctualLightGroups, part.punctualLightGroups, lightOffset, punctualOffset,
        texOffset, spdOffset, remapLightGroupInPlace);

    const bool partHasObjTables = !part.objectNames.empty() || !part.objectVisMasks.empty() ||
                                  !part.objectLightLinkBits.empty() ||
                                  !part.objectShadowLinkBits.empty();
    const bool targetHasObjTables =
        !targetScene->objectNames.empty() || !targetScene->objectVisMasks.empty() ||
        !targetScene->objectLightLinkBits.empty() || !targetScene->objectShadowLinkBits.empty();
    const uint32_t targetMaxObjId = ComputeMaxSceneObjId(*targetScene);
    const uint32_t objIdOffset = (targetMaxObjId > 0u && (partHasObjTables || targetHasObjTables ||
                                                          SceneHasExplicitObjIds(part)))
                                     ? targetMaxObjId
                                     : 0u;
    MergeSceneObjectTables(
        &targetScene->objectNames, part.objectNames, &targetScene->objectVisMasks,
        part.objectVisMasks, &targetScene->objectLightLinkBits, part.objectLightLinkBits,
        &targetScene->objectShadowLinkBits, part.objectShadowLinkBits, objIdOffset);

    RemapAndAppendTriMesh(&targetScene->mesh, part.mesh, triOffset, matOffset, lightOffset,
                          objIdOffset, partHasObjTables);
    RemapAndAppendBlasAndInstances(
        &targetScene->blasMeshes, &part.blasMeshes, &targetScene->instances, part.instances,
        &targetScene->instanceGroups, &part.instanceGroups, &targetScene->groupInstances,
        &part.groupInstances, blasOffset, groupOffset, matOffset, objIdOffset, partHasObjTables);

    const bool targetHadCamera = targetScene->HasCamera();
    targetScene->cameras.insert(targetScene->cameras.end(), part.cameras.begin(),
                                part.cameras.end());
    if (!targetHadCamera && part.HasCamera()) {
        targetScene->activeCameraIndex = camOffset + part.ActiveCameraIndex();
    }
    const bool adoptPartSky =
        part.usePhysicalSky && !targetScene->usePhysicalSky && !targetScene->HasEnvMap();
    const size_t infOffset =
        (targetScene->usePhysicalSky ? 1u : 0u) + targetScene->infiniteLights.size();
    const size_t partSkySlots = part.usePhysicalSky ? 1u : 0u;
    const size_t partInfCount = part.infiniteLights.size();
    AppendMoved(&targetScene->infiniteLights, &part.infiniteLights);
    if (adoptPartSky) {
        targetScene->usePhysicalSky = true;
        targetScene->physicalSky = part.physicalSky;
    }
    MergeInfiniteLightSideTable(&targetScene->infiniteLightVisMasks, part.infiniteLightVisMasks,
                                infOffset, adoptPartSky, partSkySlots, partInfCount, kVisAll);
    MergeInfiniteLightSideTable(&targetScene->infiniteLightLinkMasks, part.infiniteLightLinkMasks,
                                infOffset, adoptPartSky, partSkySlots, partInfCount,
                                kDefaultLinkMask);
    MergeInfiniteLightSideTable(&targetScene->infiniteShadowLinkMasks, part.infiniteShadowLinkMasks,
                                infOffset, adoptPartSky, partSkySlots, partInfCount,
                                kDefaultLinkMask);
    MergeInfiniteLightSideTable(&targetScene->infiniteLightGroups, part.infiniteLightGroups,
                                infOffset, adoptPartSky, partSkySlots, partInfCount, uint8_t{0u},
                                remapLightGroup);
    targetScene->portals.insert(targetScene->portals.end(), part.portals.begin(),
                                part.portals.end());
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

    AppendMoved(&targetScene->volumes, &part.volumes);
    targetScene->mediumTransforms.insert(targetScene->mediumTransforms.end(),
                                         part.mediumTransforms.begin(),
                                         part.mediumTransforms.end());
    AppendRemapped(&targetScene->media, part.media, [&](GpuMedium* med) {
        RemapTexId(&med->volumeIdx, volOffset);
        RemapTexId(&med->transformIdx, medXformOffset);
        RemapTexId(&med->sigmaASpdId, spdOffset);
    });
    if (targetScene->cameraMediumId < 0 && part.cameraMediumId >= 0) {
        targetScene->cameraMediumId = part.cameraMediumId + medOffset;
    }
    RemapAndAppendExtraPrimsAndProc(
        &targetScene->extraPrimTransforms, part.extraPrimTransforms, &targetScene->extraPrimMotion,
        part.extraPrimMotion, &targetScene->curves, part.curves, &targetScene->curveExts,
        part.curveExts, &targetScene->curveMotion, part.curveMotion, &targetScene->spherePrims,
        part.spherePrims, &targetScene->analyticPrims, part.analyticPrims,
        &targetScene->proceduralRampStops, part.proceduralRampStops, &targetScene->proceduralNodes,
        part.proceduralNodes, &targetScene->proceduralBindings, part.proceduralBindings, matOffset,
        curveOffset, extraXformOffset, extraMotionOffset, objIdOffset, partHasObjTables, procOffset,
        texOffset);
    if (partHasMotion && !targetHadMotion) {
        targetScene->motionTimeStart = part.motionTimeStart;
        targetScene->motionTimeEnd = part.motionTimeEnd;
    }

    const size_t newTriCount = targetScene->mesh.geom.size();
    const size_t partTriCount = part.mesh.geom.size();
    AppendExactOrDefaultSideTable(&targetScene->triMotion, part.triMotion, triOffset, partTriCount,
                                  newTriCount);
    AppendExactOrDefaultSideTable(&targetScene->triNormalMotion, part.triNormalMotion, triOffset,
                                  partTriCount, newTriCount);
    AppendMovedPaddedTable(&targetScene->blasTriMotion, &part.blasTriMotion, blasOffset,
                           part.blasMeshes.size(), targetScene->blasMeshes.size());
    AppendMovedPaddedTable(&targetScene->blasTriNormalMotion, &part.blasTriNormalMotion, blasOffset,
                           part.blasMeshes.size(), targetScene->blasMeshes.size());
    MergeAllKeyframedTracks(&targetScene->triKeyVerts, part.triKeyVerts,
                            &targetScene->triKeyNormals, part.triKeyNormals,
                            &targetScene->instanceKeyTransforms, part.instanceKeyTransforms,
                            *targetScene, part, triOffset, instOffset);
    if (!part.animation.Empty()) {
        AppendSceneAnimation(&targetScene->animation, part.animation,
                             static_cast<uint32_t>(instOffset), triOffset, camOffset,
                             punctualOffset, matOffset);
    }

    AppendRemapped(&targetScene->spectralCurves, part.spectralCurves,
                   [spdSampleOffset](GpuSpectralCurve* sc) { sc->offset += spdSampleOffset; });
    targetScene->spdSamples.insert(targetScene->spdSamples.end(), part.spdSamples.begin(),
                                   part.spdSamples.end());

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

    const PathConfig pathCfg = LoadPathConfig(PathConfig{params.assetsDir, params.cacheDir, {}});
    std::vector<std::string> resolvedSceneFiles;
    resolvedSceneFiles.reserve(params.sceneFiles.size());
    for (const std::string& f : params.sceneFiles) {
        resolvedSceneFiles.push_back(ResolveScenePath(f, pathCfg.assetsDir));
    }

    if (!resolvedSceneFiles.empty()) {
        if (!LoadScenesFromFiles(resolvedSceneFiles, &out->scene, params.loader)) {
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
    if (out->resolvedBvhCachePath == "auto" && !resolvedSceneFiles.empty()) {
        out->resolvedBvhCachePath =
            ResolveAutoBvhCachePath(resolvedSceneFiles.front(), pathCfg.cacheDir);
    }
    out->useGpuLbvh = (params.geometry.bvhBuilder == "lbvh");
    return true;
}

} // namespace pbrt
