#include "scene/scene_loader.hpp"

#include "core/transform.hpp"
#include "scene/loaders/gltf_loader.hpp"
#include "scene/loaders/obj_loader.hpp"
#include "scene/loaders/pbrt_loader.hpp"
#include "scene/loaders/ply_loader.hpp"
#include "scene/loaders/usd_loader.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <iterator>

namespace pbrt {

namespace {

bool LoadRawSceneFromFile(const std::string& path, SceneData* outScene) {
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
        ok = LoadGltfScene(path, outScene);
    } else if (ext == ".usda") {
        ok = LoadUsdScene(path, outScene);
    } else if (ext == ".ply") {
        uint32_t matId = static_cast<uint32_t>(outScene->materials.size());
        outScene->materials.push_back(
            MakePrincipledMaterial(Vec3f(0.75f, 0.72f, 0.68f), 0.1f, 0.35f));
        ok = LoadPlyMesh(path, Mat4f::Identity(), matId, Vec3f(0.0f), outScene);
    } else {
        std::fprintf(stderr, "[SceneLoader] Unsupported file extension: %s\n", ext.c_str());
        return false;
    }

    if (!ok || (outScene->mesh.geom.empty() && outScene->instances.empty() &&
                outScene->curves.empty() && outScene->spherePrims.empty())) {
        std::fprintf(stderr, "[SceneLoader] Failed to load geometry from %s\n", path.c_str());
        return false;
    }
    return true;
}

void FinalizeLoadedScene(SceneData* outScene) {
    if (!outScene->hasCamera) {
        outScene->defaultCamera = AutoFrameCamera(*outScene);
        outScene->hasCamera = true;
    }
    if (outScene->areaLights.empty() && outScene->punctualLights.empty() &&
        outScene->envMap.rgbaFloat.empty() && !outScene->enableSky) {
        outScene->enableSky = true;
        outScene->skyIntensity = 1.0f;
    }
}

void RemapTexId(int32_t* texId, int32_t texOffset) {
    if (*texId >= 0) {
        *texId += texOffset;
    }
}

} // namespace

bool LoadSceneFromFile(const std::string& path, SceneData* outScene) {
    if (!LoadRawSceneFromFile(path, outScene)) return false;
    FinalizeLoadedScene(outScene);
    return true;
}

bool AppendSceneFromFile(const std::string& path, SceneData* targetScene) {
    if (targetScene == nullptr) return false;
    SceneData part;
    if (!LoadRawSceneFromFile(path, &part)) return false;

    const int32_t texOffset = static_cast<int32_t>(targetScene->textures.size());
    const uint32_t matOffset = static_cast<uint32_t>(targetScene->materials.size());
    const uint32_t triOffset = static_cast<uint32_t>(targetScene->mesh.geom.size());
    const int32_t lightOffset = static_cast<int32_t>(targetScene->areaLights.size());
    const uint32_t blasOffset = static_cast<uint32_t>(targetScene->blasMeshes.size());
    const int32_t volOffset = static_cast<int32_t>(targetScene->volumes.size());
    const int32_t procOffset = static_cast<int32_t>(targetScene->proceduralNodes.size());

    targetScene->textures.insert(targetScene->textures.end(),
                                 std::make_move_iterator(part.textures.begin()),
                                 std::make_move_iterator(part.textures.end()));

    targetScene->materials.reserve(targetScene->materials.size() + part.materials.size());
    for (GpuMaterial m : part.materials) {
        RemapTexId(&m.albedoTexId, texOffset);
        RemapTexId(&m.roughMetalTexId, texOffset);
        RemapTexId(&m.specularTexId, texOffset);
        RemapTexId(&m.bumpTexId, texOffset);
        RemapTexId(&m.normalTexId, texOffset);
        RemapTexId(&m.emissiveTexId, texOffset);
        RemapTexId(&m.extraTexId, texOffset);
        RemapTexId(&m.proceduralNodeIdx, procOffset);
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
            RemapTexId(&ext.coatTexId, texOffset);
            RemapTexId(&ext.coatRoughTexId, texOffset);
            RemapTexId(&ext.coatNormalTexId, texOffset);
            RemapTexId(&ext.transmissionTexId, texOffset);
            RemapTexId(&ext.sheenColorTexId, texOffset);
            RemapTexId(&ext.sheenRoughTexId, texOffset);
            RemapTexId(&ext.thicknessTexId, texOffset);
            RemapTexId(&ext.iridescenceTexId, texOffset);
            RemapTexId(&ext.iridescenceThickTexId, texOffset);
            RemapTexId(&ext.anisotropyTexId, texOffset);
            RemapTexId(&ext.roughnessUTexId, texOffset);
            RemapTexId(&ext.roughnessVTexId, texOffset);
            RemapTexId(&ext.mixAmountTexId, texOffset);
            RemapTexId(&ext.sssMfpTexId, texOffset);
            if (ext.mixMatId0 < part.materials.size()) ext.mixMatId0 += matOffset;
            if (ext.mixMatId1 < part.materials.size()) ext.mixMatId1 += matOffset;
            targetScene->materialExt.push_back(ext);
        }
    }

    targetScene->areaLights.reserve(targetScene->areaLights.size() + part.areaLights.size());
    for (GpuAreaLight l : part.areaLights) {
        RemapTexId(&l.emissiveTexId, texOffset);
        targetScene->areaLights.push_back(l);
    }

    targetScene->punctualLights.insert(targetScene->punctualLights.end(),
                                       part.punctualLights.begin(), part.punctualLights.end());

    targetScene->mesh.geom.reserve(targetScene->mesh.geom.size() + part.mesh.geom.size());
    for (size_t i = 0; i < part.mesh.geom.size(); ++i) {
        TriGeom tg = part.mesh.geom[i];
        tg.origTriIdx = triOffset + static_cast<uint32_t>(i);
        targetScene->mesh.geom.push_back(tg);
    }

    targetScene->mesh.shading.reserve(targetScene->mesh.shading.size() + part.mesh.shading.size());
    for (TriShading ts : part.mesh.shading) {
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
            if (ts.lightId >= 0) {
                ts.lightId += lightOffset;
            }
        }
        targetScene->blasMeshes.push_back(std::move(bm));
    }

    targetScene->instances.reserve(targetScene->instances.size() + part.instances.size());
    for (HostInstanceDesc inst : part.instances) {
        inst.blasIdx += blasOffset;
        targetScene->instances.push_back(inst);
    }

    for (const NamedCamera& cam : part.cameras) {
        targetScene->cameras.push_back(cam);
    }
    if (!targetScene->hasCamera && part.hasCamera) {
        targetScene->defaultCamera = part.defaultCamera;
        targetScene->hasCamera = true;
    }
    if (targetScene->envMap.rgbaFloat.empty() && !part.envMap.rgbaFloat.empty()) {
        targetScene->envMap = std::move(part.envMap);
        targetScene->envMapPath = part.envMapPath;
        targetScene->envIntensity = part.envIntensity;
        targetScene->envRotationDeg = part.envRotationDeg;
    }
    if (!targetScene->hasFilmResolution && part.hasFilmResolution) {
        targetScene->filmWidth = part.filmWidth;
        targetScene->filmHeight = part.filmHeight;
        targetScene->hasFilmResolution = true;
    }
    if (part.enableSky && !targetScene->enableSky) {
        targetScene->enableSky = true;
        targetScene->skyIntensity = part.skyIntensity;
    }

    for (HostVolumeGrid& vg : part.volumes) {
        targetScene->volumes.push_back(std::move(vg));
    }
    for (GpuMedium med : part.media) {
        RemapTexId(&med.densityTexId, volOffset);
        RemapTexId(&med.temperatureTexId, volOffset);
        targetScene->media.push_back(med);
    }
    for (GpuCurve cv : part.curves) {
        cv.matId += matOffset;
        targetScene->curves.push_back(cv);
    }
    for (GpuSpherePrim sp : part.spherePrims) {
        sp.matId += matOffset;
        targetScene->spherePrims.push_back(sp);
    }
    for (GpuProceduralNode pn : part.proceduralNodes) {
        RemapTexId(&pn.inputA, procOffset);
        RemapTexId(&pn.inputB, procOffset);
        RemapTexId(&pn.texId, texOffset);
        targetScene->proceduralNodes.push_back(pn);
    }
    targetScene->triMotion.insert(targetScene->triMotion.end(), part.triMotion.begin(),
                                  part.triMotion.end());
    targetScene->instanceEndTransforms.insert(targetScene->instanceEndTransforms.end(),
                                              part.instanceEndTransforms.begin(),
                                              part.instanceEndTransforms.end());
    if (targetScene->animation.Empty() && !part.animation.Empty()) {
        targetScene->animation = std::move(part.animation);
    }

    if (targetScene->name.empty()) {
        targetScene->name = part.name;
    } else {
        targetScene->name += "+" + part.name;
    }
    return true;
}

bool LoadScenesFromFiles(const std::vector<std::string>& paths, SceneData* outScene) {
    if (paths.empty() || outScene == nullptr) return false;
    *outScene = SceneData{};
    for (const std::string& p : paths) {
        if (!AppendSceneFromFile(p, outScene)) {
            return false;
        }
    }
    FinalizeLoadedScene(outScene);
    return true;
}

} // namespace pbrt
