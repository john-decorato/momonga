#include "scene/scene_loader.hpp"
#include "core/io_utils.hpp"

#include "camera/lens_presets.hpp"
#include "core/transform.hpp"
#include "lights/env_map.hpp"
#include "lights/ies_loader.hpp"
#include "media/medium.cuh"
#include "scene/loaders/gltf_loader.hpp"
#include "scene/loaders/obj_loader.hpp"
#include "scene/loaders/pbrt_loader.hpp"
#include "scene/loaders/ply_loader.hpp"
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
        uint32_t matId =
            outScene->AddMaterial(MakePrincipledMaterial(Vec3f(0.75f, 0.72f, 0.68f), 0.1f, 0.35f));
        ok = LoadPlyMesh(path, Mat4f::Identity(), matId, Vec3f(0.0f), outScene);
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
    std::string low = name;
    std::transform(low.begin(), low.end(), low.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (low == "dual-hg" || low == "dual_hg" || low == "dualhg") {
        return static_cast<uint32_t>(PhaseFunctionType::kDualHenyeyGreenstein);
    }
    if (low == "rayleigh") {
        return static_cast<uint32_t>(PhaseFunctionType::kRayleigh);
    }
    if (low == "mie") {
        return static_cast<uint32_t>(PhaseFunctionType::kMie);
    }
    if (low == "hg-draine" || low == "hg_draine" || low == "draine") {
        return static_cast<uint32_t>(PhaseFunctionType::kHgDraine);
    }
    return static_cast<uint32_t>(PhaseFunctionType::kHenyeyGreenstein);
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
                              bool hasCustomAspect, float customAspect, float rollDeg,
                              bool ensureSpotCone, float defaultFovDeg) {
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
    pl->goboAspect = hasCustomAspect ? std::max(1e-4f, customAspect) : texAspect;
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
    if (!outScene->hasCamera) {
        outScene->defaultCamera = AutoFrameCamera(*outScene);
        outScene->hasCamera = true;
    }
    if (outScene->areaLights.empty() && !HasInstancedAreaLights(*outScene) &&
        outScene->punctualLights.empty() && outScene->envMap.rgbaFloat.empty() &&
        outScene->infiniteLights.empty() && !outScene->usePhysicalSky && !outScene->enableSky) {
        outScene->enableSky = true;
        outScene->skyIntensity = 1.0f;
    }
}

void ApplyCameraCliOverrides(const CameraCliOverrides& opt, CameraParams* cam) {
    if (cam == nullptr) return;
    if (opt.hasCamPos) {
        cam->position = Point3f(opt.camPos.x, opt.camPos.y, opt.camPos.z);
    }
    if (opt.hasCamLookAt) {
        cam->lookAt = Point3f(opt.camLookAt.x, opt.camLookAt.y, opt.camLookAt.z);
    }
    if (opt.hasCamUp) {
        cam->up = opt.camUp;
    }
    if (opt.hasCamFov) {
        cam->vfovDeg = opt.camFov;
    }
    if (opt.hasLensRadius) {
        cam->lensRadius = opt.lensRadius;
    }
    if (opt.hasFocalDistance) {
        cam->focalDistance = opt.focalDistance;
    }
    if (opt.hasShutterOpen || opt.hasShutterClose) {
        if (opt.hasShutterOpen) cam->shutterOpen = opt.shutterOpen;
        if (opt.hasShutterClose) cam->shutterClose = opt.shutterClose;
    } else if (opt.shutterTime > 0.0f) {
        cam->shutterOpen = 0.0f;
        cam->shutterClose = opt.shutterTime;
    }
    if (opt.apertureBlades > 0) {
        cam->apertureBlades = opt.apertureBlades;
    }
    if (opt.vignetteStrength > 0.0f) {
        cam->vignetteStrength = opt.vignetteStrength;
    }
    if (opt.hasCameraType) {
        cam->type = opt.cameraType;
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
    if (opt.hasSensorWidthMm) {
        cam->sensorWidthMm = opt.sensorWidthMm;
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
    if (opt.hasFisheyeFov) cam->fisheyeFovDeg = opt.fisheyeFovDeg;
    if (opt.hasIpd) cam->interocularDist = opt.interocularDist;
}

bool ApplyLightingOverrides(const SceneLightingCliOverrides& opt, SceneData* sceneData) {
    if (sceneData == nullptr) return false;
    if (!opt.envMapPath.empty()) {
        if (!LoadEnvMapFromFile(opt.envMapPath, &sceneData->envMap)) {
            return false;
        }
        sceneData->envMapPath = opt.envMapPath;
    }
    if (opt.hasEnvIntensity) {
        sceneData->envIntensity = opt.envIntensity;
    }
    if (opt.hasEnvRot) {
        sceneData->envRotationDeg = opt.envRotDeg;
    }
    if (opt.hasEnvTint) {
        sceneData->envTint = opt.envTint;
    }
    if (opt.hasEnvRot3D) {
        sceneData->envRotEulerDeg = opt.envRotEulerDeg;
    }
    if (!opt.portals.empty()) {
        sceneData->portals.insert(sceneData->portals.end(), opt.portals.begin(), opt.portals.end());
    }
    if (opt.hasSkyIntensity) {
        sceneData->enableSky = true;
        sceneData->skyIntensity = opt.skyIntensity;
    } else if (opt.hasEnvIntensity && opt.envMapPath.empty() && sceneData->enableSky) {
        sceneData->skyIntensity = opt.envIntensity;
    }
    if (opt.physicalSky) {
        sceneData->usePhysicalSky = true;
    }
    if (sceneData->usePhysicalSky) {
        if (opt.hasSunElevation) sceneData->physicalSky.sunElevationDeg = opt.sunElevationDeg;
        if (opt.hasSunAzimuth) sceneData->physicalSky.sunAzimuthDeg = opt.sunAzimuthDeg;
        if (opt.hasSkyTurbidity) sceneData->physicalSky.turbidity = opt.skyTurbidity;
        if (opt.hasSkyGroundAlbedo) sceneData->physicalSky.groundAlbedo = opt.skyGroundAlbedo;
        if (opt.hasSkyOzone) sceneData->physicalSky.ozoneScale = opt.skyOzone;
        if (opt.hasSkyAerosol) sceneData->physicalSky.aerosolScale = opt.skyAerosol;
        if (opt.hasSkyAltitude) sceneData->physicalSky.altitudeMeters = opt.skyAltitude;
        if (opt.hasSkySunRadius) sceneData->physicalSky.sunAngularRadiusDeg = opt.skySunRadius;
        if (opt.hasSkySunIntensity) sceneData->physicalSky.sunIntensity = opt.skySunIntensity;
        if (opt.hasSkyIntensity) sceneData->physicalSky.skyIntensity = opt.skyIntensity;
        if (opt.hasSkyAerial) sceneData->physicalSky.enableAerialPerspective = opt.skyAerial;
        if (opt.hasSkyAerialScale) {
            sceneData->physicalSky.aerialPerspectiveScale = opt.skyAerialScale;
        }
    }
    if (opt.hasSun) {
        if (sceneData->usePhysicalSky) {
            if (opt.hasSunDir) {
                float len2 = LengthSquared(opt.sunDir);
                Vec3f toSun = (len2 > 1e-12f) ? Normalize(opt.sunDir) : Vec3f(0.0f, 1.0f, 0.0f);
                sceneData->physicalSky.sunElevationDeg =
                    std::asin(std::clamp(toSun.y, -1.0f, 1.0f)) * (180.0f / kPi);
                sceneData->physicalSky.sunAzimuthDeg =
                    std::atan2(toSun.z, toSun.x) * (180.0f / kPi);
            }
            if (opt.hasSunColor) sceneData->physicalSky.sunTint = opt.sunColor;
            if (opt.hasSunIntensity && !opt.hasSkySunIntensity) {
                sceneData->physicalSky.sunIntensity = opt.sunIntensity;
            }
        } else if (opt.sunIntensity > 0.0f) {
            GpuPunctualLight sun{};
            sun.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
            float len2 = LengthSquared(opt.sunDir);
            Vec3f toSun = (len2 > 1e-12f) ? Normalize(opt.sunDir) : Vec3f(0.0f, 1.0f, 0.0f);
            sun.direction = -toSun;
            sun.colorIntensity = opt.sunColor * opt.sunIntensity;
            sceneData->punctualLights.push_back(sun);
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
        if (!AttachGoboTextureToLight(sceneData, &pl, opt.goboFile, opt.hasGoboAspect,
                                      opt.goboAspect, opt.goboRollDeg, true, opt.goboFovDeg)) {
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
        med.type = static_cast<uint32_t>(MediumType::kHeterogeneousGrid);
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
        med.bMin = vol.bMin;
        med.bMax = vol.bMax;
        med.isBounded = 1u;
        med.volumeIdx = static_cast<int32_t>(sceneData->volumes.size());

        const bool hasXform = LengthSquared(opt.volumePos) > 1e-12f ||
                              LengthSquared(opt.volumeRotDeg) > 1e-12f ||
                              std::fabs(opt.volumeScale.x - 1.0f) > 1e-6f ||
                              std::fabs(opt.volumeScale.y - 1.0f) > 1e-6f ||
                              std::fabs(opt.volumeScale.z - 1.0f) > 1e-6f;
        if (hasXform) {
            Mat4f xfMat = Mat4f::Translate(opt.volumePos) * Mat4f::FromEulerZYX(opt.volumeRotDeg) *
                          Mat4f::Scale(opt.volumeScale);
            float m3x4[12];
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 4; ++c) {
                    m3x4[r * 4 + c] = xfMat(r, c);
                }
            }
            med.transformIdx = static_cast<int32_t>(sceneData->mediumTransforms.size());
            sceneData->mediumTransforms.push_back(MakeGpuMediumTransformFrom3x4(m3x4));
        }

        sceneData->volumes.push_back(std::move(vol));
        sceneData->media.push_back(med);
    }
    return true;
}

SkinningMode ParseSkinningMode(const std::string& name) {
    const std::string modeLow = ToLowerAscii(name);
    if (modeLow == "dqs" || modeLow == "dual-quat" || modeLow == "dual_quat" ||
        modeLow == "dualquat" || modeLow == "dq") {
        return SkinningMode::kDualQuaternion;
    }
    return SkinningMode::kLinearBlend;
}

SubdivScheme ParseSubdivScheme(const std::string& name) {
    const std::string lowScheme = ToLowerAscii(name);
    if (lowScheme == "loop") {
        return SubdivScheme::kLoop;
    }
    if (lowScheme == "none") {
        return SubdivScheme::kNone;
    }
    return SubdivScheme::kCatmullClark;
}

void ApplySceneAnimationOverrides(SceneData* scene, const SceneGeometryCliOverrides& ov) {
    if (scene == nullptr) return;
    scene->animation.skinningMode = ParseSkinningMode(ov.skinningMode);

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

    const SubdivScheme scheme = ParseSubdivScheme(ov.subdivScheme);

    const bool doSubdiv =
        (scheme != SubdivScheme::kNone) && (ov.subdivLevels > 0u || ov.adaptiveSubdiv);
    const bool doDisp = !ov.displacementMap.empty();
    if (!doSubdiv && !doDisp) return true;

    HostTexture dispTex;
    if (doDisp) {
        if (!LoadTextureFromFile(ov.displacementMap, false, &dispTex) || !dispTex.Valid()) {
            std::fprintf(stderr, "[SceneLoader] Failed to load displacement map '%s'\n",
                         ov.displacementMap.c_str());
            return false;
        }
    }

    if (doSubdiv) {
        PromoteTriangleAreaLightEmissionsToMaterials(scene);
    }

    SubdivOptions sOpts;
    sOpts.scheme = scheme;
    sOpts.levels = ov.subdivLevels;
    sOpts.adaptive.enabled = ov.adaptiveSubdiv;
    sOpts.adaptive.cameraPos = scene->defaultCamera.position;
    sOpts.adaptive.fovYDeg = scene->defaultCamera.vfovDeg;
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
            DisplaceMesh(mesh, dispTex, dOpts);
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
            !s.triKeyNormals.empty() || !s.instanceEndTransforms.empty() ||
            !s.instanceKeyTransforms.empty() || !s.curveMotion.empty() ||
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
    };
    const bool targetHadMotion = sceneHasMotion(*targetScene);
    const bool partHasMotion = sceneHasMotion(part);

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
            RemapTexId(&ext.insideMediumId, medOffset);
            RemapTexId(&ext.outsideMediumId, medOffset);
            if (ext.mixMatId0 < part.materials.size()) ext.mixMatId0 += matOffset;
            if (ext.mixMatId1 < part.materials.size()) ext.mixMatId1 += matOffset;
            targetScene->materialExt.push_back(ext);
        }
    }

    targetScene->areaLights.reserve(targetScene->areaLights.size() + part.areaLights.size());
    for (GpuAreaLight l : part.areaLights) {
        RemapTexId(&l.emissiveTexId, texOffset);
        RemapTexId(&l.spdId, spdOffset);
        targetScene->areaLights.push_back(l);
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
        }
        targetScene->blasMeshes.push_back(std::move(bm));
    }

    targetScene->instances.reserve(targetScene->instances.size() + part.instances.size());
    for (HostInstanceDesc inst : part.instances) {
        inst.blasIdx += blasOffset;
        if (inst.materialOverride != kNoMaterialOverride) {
            inst.materialOverride += matOffset;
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
        }
        for (HostChildGroupRef& child : grp.childGroups) {
            child.groupIdx += groupOffset;
            if (child.materialOverride != kNoMaterialOverride) {
                child.materialOverride += matOffset;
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
        targetScene->groupInstances.push_back(std::move(gi));
    }

    for (const NamedCamera& cam : part.cameras) {
        targetScene->cameras.push_back(cam);
    }
    if (!targetScene->hasCamera && part.hasCamera) {
        targetScene->defaultCamera = part.defaultCamera;
        targetScene->hasCamera = true;
    }
    if (!part.envMap.rgbaFloat.empty()) {
        if (targetScene->envMap.rgbaFloat.empty() && !targetScene->usePhysicalSky) {
            targetScene->envMap = std::move(part.envMap);
            targetScene->envMapPath = part.envMapPath;
            targetScene->envIntensity = part.envIntensity;
            targetScene->envRotationDeg = part.envRotationDeg;
            targetScene->envTint = part.envTint;
            targetScene->envRotEulerDeg = part.envRotEulerDeg;
            targetScene->envLightToWorld = part.envLightToWorld;
            targetScene->hasEnvLightToWorld = part.hasEnvLightToWorld;
        } else {
            HostInfiniteLight il;
            il.envMap = std::move(part.envMap);
            il.envMapPath = part.envMapPath;
            il.intensity = part.envIntensity;
            il.rotDeg = part.envRotationDeg;
            il.tint = part.envTint;
            il.rotEulerDeg = part.envRotEulerDeg;
            il.lightToWorld = part.envLightToWorld;
            il.hasMatrix = part.hasEnvLightToWorld;
            targetScene->infiniteLights.push_back(std::move(il));
        }
    }
    for (HostInfiniteLight& il : part.infiniteLights) {
        targetScene->infiniteLights.push_back(std::move(il));
    }
    for (const GpuPortalLight& portal : part.portals) {
        targetScene->portals.push_back(portal);
    }
    if (!targetScene->hasFilmResolution && part.hasFilmResolution) {
        targetScene->filmWidth = part.filmWidth;
        targetScene->filmHeight = part.filmHeight;
        targetScene->hasFilmResolution = true;
    }
    if (part.usePhysicalSky && !targetScene->usePhysicalSky &&
        targetScene->envMap.rgbaFloat.empty()) {
        targetScene->usePhysicalSky = true;
        targetScene->physicalSky = part.physicalSky;
    }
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
    if (!targetScene->curveExts.empty() || !part.curveExts.empty()) {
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
        ap.matId += matOffset;
        if (ap.transformIdx != kInvalidExtraIndex) ap.transformIdx += extraXformOffset;
        if (ap.motionIdx != kInvalidExtraIndex) ap.motionIdx += extraMotionOffset;
        targetScene->analyticPrims.push_back(ap);
    }
    for (GpuProceduralNode pn : part.proceduralNodes) {
        RemapTexId(&pn.inputA, procOffset);
        RemapTexId(&pn.inputB, procOffset);
        RemapTexId(&pn.texId, texOffset);
        targetScene->proceduralNodes.push_back(pn);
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
    if (!targetScene->instanceEndTransforms.empty() || !part.instanceEndTransforms.empty()) {
        if (targetScene->instanceEndTransforms.size() < instOffset) {
            for (size_t ii = targetScene->instanceEndTransforms.size(); ii < instOffset; ++ii) {
                targetScene->instanceEndTransforms.push_back(targetScene->instances[ii].objToWorld);
            }
        }
        if (part.instanceEndTransforms.size() == part.instances.size()) {
            targetScene->instanceEndTransforms.insert(targetScene->instanceEndTransforms.end(),
                                                      part.instanceEndTransforms.begin(),
                                                      part.instanceEndTransforms.end());
        } else {
            for (const HostInstanceDesc& inst : part.instances) {
                targetScene->instanceEndTransforms.push_back(inst.objToWorld);
            }
        }
    }

    auto resampleVec3Keys = [](const std::vector<std::vector<Vec3f>>& src, size_t dstKeys) {
        std::vector<std::vector<Vec3f>> out(dstKeys);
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

    if (!targetScene->triKeyVerts.empty() || !part.triKeyVerts.empty()) {
        const size_t numKeys = std::max(targetScene->triKeyVerts.size(), part.triKeyVerts.size());
        if (numKeys >= 2u) {
            const size_t prevVerts = static_cast<size_t>(triOffset) * 3u;
            const bool tgtValid = (targetScene->triKeyVerts.size() >= 2u &&
                                   targetScene->triKeyVerts[0].size() == prevVerts);
            if (!tgtValid) {
                targetScene->triKeyVerts.assign(numKeys, std::vector<Vec3f>(prevVerts));
                const bool hasTgtDelta = (targetScene->triMotion.size() >= triOffset);
                for (size_t k = 0; k < numKeys; ++k) {
                    const float u = static_cast<float>(k) / static_cast<float>(numKeys - 1u);
                    for (size_t ti = 0; ti < triOffset; ++ti) {
                        const TriGeom& tg = targetScene->mesh.geom[ti];
                        const Vec3f dv0 =
                            hasTgtDelta ? (u * targetScene->triMotion[ti].dv0) : Vec3f(0.0f);
                        const Vec3f dv1 =
                            hasTgtDelta ? (u * targetScene->triMotion[ti].dv1) : Vec3f(0.0f);
                        const Vec3f dv2 =
                            hasTgtDelta ? (u * targetScene->triMotion[ti].dv2) : Vec3f(0.0f);
                        targetScene->triKeyVerts[k][ti * 3u + 0u] = tg.v0 + dv0;
                        targetScene->triKeyVerts[k][ti * 3u + 1u] = tg.v1 + dv1;
                        targetScene->triKeyVerts[k][ti * 3u + 2u] = tg.v2 + dv2;
                    }
                }
            } else if (targetScene->triKeyVerts.size() != numKeys) {
                targetScene->triKeyVerts = resampleVec3Keys(targetScene->triKeyVerts, numKeys);
            }
            const bool partValid =
                (part.triKeyVerts.size() >= 2u && part.triKeyVerts[0].size() == partTriCount * 3u);
            std::vector<std::vector<Vec3f>> partResampled;
            const std::vector<std::vector<Vec3f>>* partSrc = nullptr;
            if (partValid) {
                if (part.triKeyVerts.size() == numKeys) {
                    partSrc = &part.triKeyVerts;
                } else {
                    partResampled = resampleVec3Keys(part.triKeyVerts, numKeys);
                    partSrc = &partResampled;
                }
            }
            const bool partHasDelta = (part.triMotion.size() == partTriCount);
            for (size_t k = 0; k < numKeys; ++k) {
                auto& dst = targetScene->triKeyVerts[k];
                if (partSrc != nullptr) {
                    dst.insert(dst.end(), (*partSrc)[k].begin(), (*partSrc)[k].end());
                } else {
                    const float u = static_cast<float>(k) / static_cast<float>(numKeys - 1u);
                    dst.reserve(newTriCount * 3u);
                    for (size_t ti = 0; ti < partTriCount; ++ti) {
                        const TriGeom& tg = targetScene->mesh.geom[triOffset + ti];
                        const Vec3f dv0 = partHasDelta ? (u * part.triMotion[ti].dv0) : Vec3f(0.0f);
                        const Vec3f dv1 = partHasDelta ? (u * part.triMotion[ti].dv1) : Vec3f(0.0f);
                        const Vec3f dv2 = partHasDelta ? (u * part.triMotion[ti].dv2) : Vec3f(0.0f);
                        dst.push_back(tg.v0 + dv0);
                        dst.push_back(tg.v1 + dv1);
                        dst.push_back(tg.v2 + dv2);
                    }
                }
            }
        }
    }
    if (!targetScene->triKeyNormals.empty() || !part.triKeyNormals.empty()) {
        size_t numKeys = std::max(targetScene->triKeyNormals.size(), part.triKeyNormals.size());
        if (targetScene->triKeyVerts.size() >= 2u) {
            numKeys = targetScene->triKeyVerts.size();
        }
        if (numKeys >= 2u) {
            auto interpNormal = [](const Normal3f& n, const Normal3f& dn, float u) -> Normal3f {
                Vec3f v = n + u * dn;
                float l2 = LengthSquared(v);
                return (l2 > 1e-12f) ? (v / std::sqrt(l2)) : n;
            };
            const size_t prevVerts = static_cast<size_t>(triOffset) * 3u;
            const bool tgtValid = (targetScene->triKeyNormals.size() >= 2u &&
                                   targetScene->triKeyNormals[0].size() == prevVerts);
            if (!tgtValid) {
                targetScene->triKeyNormals.assign(numKeys, std::vector<Normal3f>(prevVerts));
                const bool hasTgtNormDelta = (targetScene->triNormalMotion.size() >= triOffset);
                for (size_t k = 0; k < numKeys; ++k) {
                    const float u = static_cast<float>(k) / static_cast<float>(numKeys - 1u);
                    for (size_t ti = 0; ti < triOffset; ++ti) {
                        const TriShading& ts = targetScene->mesh.shading[ti];
                        if (hasTgtNormDelta) {
                            const TriNormalMotion& tnm = targetScene->triNormalMotion[ti];
                            targetScene->triKeyNormals[k][ti * 3u + 0u] =
                                interpNormal(ts.n0, tnm.dn0, u);
                            targetScene->triKeyNormals[k][ti * 3u + 1u] =
                                interpNormal(ts.n1, tnm.dn1, u);
                            targetScene->triKeyNormals[k][ti * 3u + 2u] =
                                interpNormal(ts.n2, tnm.dn2, u);
                        } else {
                            targetScene->triKeyNormals[k][ti * 3u + 0u] = ts.n0;
                            targetScene->triKeyNormals[k][ti * 3u + 1u] = ts.n1;
                            targetScene->triKeyNormals[k][ti * 3u + 2u] = ts.n2;
                        }
                    }
                }
            } else if (targetScene->triKeyNormals.size() != numKeys) {
                targetScene->triKeyNormals =
                    resampleNormalKeys(targetScene->triKeyNormals, numKeys);
            }
            const bool partValid = (part.triKeyNormals.size() >= 2u &&
                                    part.triKeyNormals[0].size() == partTriCount * 3u);
            std::vector<std::vector<Normal3f>> partResampled;
            const std::vector<std::vector<Normal3f>>* partSrc = nullptr;
            if (partValid) {
                if (part.triKeyNormals.size() == numKeys) {
                    partSrc = &part.triKeyNormals;
                } else {
                    partResampled = resampleNormalKeys(part.triKeyNormals, numKeys);
                    partSrc = &partResampled;
                }
            }
            const bool partHasNormDelta = (part.triNormalMotion.size() == partTriCount);
            for (size_t k = 0; k < numKeys; ++k) {
                auto& dst = targetScene->triKeyNormals[k];
                if (partSrc != nullptr) {
                    dst.insert(dst.end(), (*partSrc)[k].begin(), (*partSrc)[k].end());
                } else {
                    const float u = static_cast<float>(k) / static_cast<float>(numKeys - 1u);
                    dst.reserve(newTriCount * 3u);
                    for (size_t ti = 0; ti < partTriCount; ++ti) {
                        const TriShading& ts = targetScene->mesh.shading[triOffset + ti];
                        if (partHasNormDelta) {
                            const TriNormalMotion& tnm = part.triNormalMotion[ti];
                            dst.push_back(interpNormal(ts.n0, tnm.dn0, u));
                            dst.push_back(interpNormal(ts.n1, tnm.dn1, u));
                            dst.push_back(interpNormal(ts.n2, tnm.dn2, u));
                        } else {
                            dst.push_back(ts.n0);
                            dst.push_back(ts.n1);
                            dst.push_back(ts.n2);
                        }
                    }
                }
            }
        }
    }
    if (!targetScene->instanceKeyTransforms.empty() || !part.instanceKeyTransforms.empty()) {
        const size_t numKeys =
            std::max(targetScene->instanceKeyTransforms.size(), part.instanceKeyTransforms.size());
        if (numKeys >= 2u) {
            const bool tgtValid = (targetScene->instanceKeyTransforms.size() >= 2u &&
                                   targetScene->instanceKeyTransforms[0].size() == instOffset);
            if (!tgtValid) {
                targetScene->instanceKeyTransforms.assign(numKeys,
                                                          InstanceTransformsAtKey(instOffset));
                const bool hasTgtEnd = (targetScene->instanceEndTransforms.size() >= instOffset);
                for (size_t ii = 0; ii < instOffset; ++ii) {
                    if (hasTgtEnd) {
                        AnimatedTransform at = AnimatedTransform::FromMatrices(
                            {targetScene->instances[ii].objToWorld,
                             targetScene->instanceEndTransforms[ii]},
                            0.0f, 1.0f);
                        for (size_t k = 0; k < numKeys; ++k) {
                            const float u =
                                static_cast<float>(k) / static_cast<float>(numKeys - 1u);
                            targetScene->instanceKeyTransforms[k][ii] = at.Evaluate(u);
                        }
                    } else {
                        for (size_t k = 0; k < numKeys; ++k) {
                            targetScene->instanceKeyTransforms[k][ii] =
                                targetScene->instances[ii].objToWorld;
                        }
                    }
                }
            } else if (targetScene->instanceKeyTransforms.size() != numKeys) {
                targetScene->instanceKeyTransforms =
                    resampleInstKeys(targetScene->instanceKeyTransforms, numKeys);
            }
            const bool partValid = (part.instanceKeyTransforms.size() >= 2u &&
                                    part.instanceKeyTransforms[0].size() == part.instances.size());
            InstanceKeyframesByTime partResampled;
            const InstanceKeyframesByTime* partSrc = nullptr;
            if (partValid) {
                if (part.instanceKeyTransforms.size() == numKeys) {
                    partSrc = &part.instanceKeyTransforms;
                } else {
                    partResampled = resampleInstKeys(part.instanceKeyTransforms, numKeys);
                    partSrc = &partResampled;
                }
            }
            if (partSrc != nullptr) {
                for (size_t k = 0; k < numKeys; ++k) {
                    auto& dst = targetScene->instanceKeyTransforms[k];
                    dst.insert(dst.end(), (*partSrc)[k].begin(), (*partSrc)[k].end());
                }
            } else {
                const bool partHasEnd =
                    (part.instanceEndTransforms.size() == part.instances.size());
                for (size_t k = 0; k < numKeys; ++k) {
                    targetScene->instanceKeyTransforms[k].reserve(targetScene->instances.size());
                }
                for (size_t ii = 0; ii < part.instances.size(); ++ii) {
                    if (partHasEnd) {
                        AnimatedTransform at = AnimatedTransform::FromMatrices(
                            {part.instances[ii].objToWorld, part.instanceEndTransforms[ii]}, 0.0f,
                            1.0f);
                        for (size_t k = 0; k < numKeys; ++k) {
                            const float u =
                                static_cast<float>(k) / static_cast<float>(numKeys - 1u);
                            targetScene->instanceKeyTransforms[k].push_back(at.Evaluate(u));
                        }
                    } else {
                        for (size_t k = 0; k < numKeys; ++k) {
                            targetScene->instanceKeyTransforms[k].push_back(
                                part.instances[ii].objToWorld);
                        }
                    }
                }
            }
        }
    }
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

bool LoadAndPrepareScene(const SceneSessionLoadParams& params, PreparedSceneSession* out,
                         SceneData* outPreSubdivSnapshot) {
    if (out == nullptr) return false;
    *out = PreparedSceneSession{};

    if (!params.sceneFiles.empty()) {
        if (!LoadScenesFromFiles(params.sceneFiles, &out->scene)) {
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
                                params.camera.hasShutterOpen, params.camera.hasShutterClose,
                                params.camera.motionSteps);

    out->renderWidth = params.width;
    out->renderHeight = params.height;
    if (!params.widthSpecified && !params.heightSpecified && out->scene.hasFilmResolution &&
        out->scene.filmWidth > 0u && out->scene.filmHeight > 0u) {
        out->renderWidth = out->scene.filmWidth;
        out->renderHeight = out->scene.filmHeight;
    }

    out->activeCameraIdx = 0;
    out->camera = out->scene.defaultCamera;
    if (params.camera.cameraIdx >= 0) {
        if (static_cast<size_t>(params.camera.cameraIdx) < out->scene.cameras.size()) {
            out->activeCameraIdx = params.camera.cameraIdx;
            out->camera = out->scene.cameras[static_cast<size_t>(params.camera.cameraIdx)].params;
        } else {
            std::fprintf(stderr, "Camera index %d out of range (%zu cameras available)\n",
                         params.camera.cameraIdx, out->scene.cameras.size());
            if (!params.fallbackToBuiltinOnError) {
                return false;
            }
        }
    }
    ApplyCameraCliOverrides(params.camera, &out->camera);
    out->scene.defaultCamera = out->camera;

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
