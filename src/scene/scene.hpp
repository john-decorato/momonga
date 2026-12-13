#pragma once

#include "accel/embree_bvh_builder.hpp"
#include "accel/extra_primitives.cuh"
#include "accel/intersect_backend.hpp"
#include "accel/optix_backend.hpp"
#include "camera/gpu_camera.cuh"
#include "core/device_buffer.cuh"
#include "core/math.cuh"
#include "gpu/pass_resources.cuh"
#include "lights/env_map.hpp"
#include "lights/light_bvh_builder.hpp"
#include "lights/physical_sky.cuh"
#include "lights/physical_sky.hpp"
#include "materials/material.cuh"
#include "media/medium.cuh"
#include "media/volume_grid.hpp"
#include "scene/animation.hpp"
#include "scene/procedural_shader.cuh"
#include "scene/texture.hpp"
#include "spectral/spectrum.cuh"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace pbrt {

struct GpuSkinningState;

struct CameraKeyframe {
    float time = 0.0f;
    Point3f position{0.0f, 1.0f, 3.6f};
    Point3f lookAt{0.0f, 1.0f, 0.0f};
    Vec3f up{0.0f, 1.0f, 0.0f};
};

struct CameraParams {
    Point3f position{0.0f, 1.0f, 3.6f};
    Point3f lookAt{0.0f, 1.0f, 0.0f};
    Vec3f up{0.0f, 1.0f, 0.0f};
    float vfovDeg = 42.0f;
    CameraType type = CameraType::kPerspective;
    float lensRadius = 0.0f;
    float focalDistance = 1e6f;
    float screenWindow[4] = {-1.0f, 1.0f, -1.0f, 1.0f};
    bool hasScreenWindow = false;
    bool fovShorterAxis = false;
    bool flipX = false;
    float shutterOpen = 0.0f;
    float shutterClose = 0.0f;
    std::vector<CameraKeyframe> motionKeyframes;
    int apertureBlades = 0;
    float apertureRotation = 0.0f;
    float vignetteStrength = 0.0f;
    uint32_t lensPresetId = 0u;
    float focalLengthMm = 50.0f;
    std::string lensFile;
    float sensorWidthMm = 36.0f;
    float shiftX = 0.0f;
    float shiftY = 0.0f;
    float tiltXDeg = 0.0f;
    float tiltYDeg = 0.0f;
    float radialK1 = 0.0f;
    float radialK2 = 0.0f;
    float catsEyeStrength = 0.0f;
    float interocularDist = 0.065f;
    float fisheyeFovDeg = 180.0f;
    float clipNear = 0.0f;
    float clipFar = 0.0f;
    std::string apertureMapPath;
    HostTexture apertureMap;
};

struct SceneRenderDirectives {
    std::optional<std::string> samplerName;
    std::optional<uint32_t> spp;
    std::optional<std::string> integratorName;
    std::optional<int> maxDepth;
    std::optional<std::string> pixelFilterName;
    std::optional<float> filterRadius;
    std::optional<float> filterSigma;
    std::optional<float> filterB;
    std::optional<float> filterC;
    std::optional<std::string> filmFilename;
    std::optional<std::array<float, 4>> cropWindow;
    std::optional<float> filmScale;
    std::optional<bool> regularize;
};

struct NamedCamera {
    std::string name;
    CameraParams params;
};

struct HostChildGroupRef {
    uint32_t groupIdx = 0u;
    Mat4f localToParent = Mat4f::Identity();
    uint32_t materialOverride = kNoMaterialOverride;
    uint8_t visibilityMask = kVisAll;
    uint32_t objectIdOverride = 0xFFFFFFFFu;
};

struct HostInstanceGroup {
    std::vector<HostInstanceDesc> leafInstances;
    std::vector<HostChildGroupRef> childGroups;
};

struct HostGroupInstance {
    uint32_t groupIdx = 0u;
    Mat4f objToWorld = Mat4f::Identity();
    uint32_t materialOverride = kNoMaterialOverride;
    uint8_t visibilityMask = kVisAll;
    uint32_t objectIdOverride = 0xFFFFFFFFu;
    std::vector<Mat4f> keyTransforms;
};

struct SceneData {
    std::string name;
    HostTriangleMesh mesh;
    std::vector<HostTriangleMesh> blasMeshes;
    std::vector<HostInstanceDesc> instances;
    std::vector<HostInstanceGroup> instanceGroups;
    std::vector<HostGroupInstance> groupInstances;
    std::vector<GpuMaterial> materials;
    std::vector<GpuMaterialExt> materialExt;
    std::vector<GpuAreaLight> areaLights;
    std::vector<GpuPunctualLight> punctualLights;
    std::vector<HostTexture> textures;
    std::vector<HostInfiniteLight> infiniteLights;
    std::vector<GpuPortalLight> portals;
    std::vector<NamedCamera> cameras;
    uint32_t activeCameraIndex = 0u;
    uint32_t filmWidth = 0;
    uint32_t filmHeight = 0;
    bool hasFilmResolution = false;
    SceneRenderDirectives renderDirectives;
    bool enableSky = false;
    float skyIntensity = 1.0f;
    bool usePhysicalSky = false;
    PhysicalSkyParams physicalSky;
    std::vector<GpuMedium> media;
    std::vector<HostVolumeGrid> volumes;
    std::vector<GpuMediumTransform> mediumTransforms;
    int32_t cameraMediumId = -1;
    std::vector<GpuCurve> curves;
    std::vector<GpuCurveExt> curveExts;
    std::vector<GpuCurveMotion> curveMotion;
    std::vector<GpuSpherePrim> spherePrims;
    std::vector<GpuAnalyticPrim> analyticPrims;
    std::vector<GpuExtraPrimTransform> extraPrimTransforms;
    std::vector<GpuExtraPrimMotion> extraPrimMotion;
    float motionTimeStart = 0.0f;
    float motionTimeEnd = 1.0f;
    std::vector<TriGeomMotion> triMotion;
    std::vector<TriNormalMotion> triNormalMotion;
    std::vector<std::vector<Point3f>> triKeyVerts;
    std::vector<std::vector<Normal3f>> triKeyNormals;
    InstanceKeyframesByTime instanceKeyTransforms;
    std::vector<std::vector<TriGeomMotion>> blasTriMotion;
    std::vector<std::vector<TriNormalMotion>> blasTriNormalMotion;
    SceneAnimationData animation;
    std::vector<GpuProceduralNode> proceduralNodes;
    std::vector<GpuColorRampStop> proceduralRampStops;
    std::vector<HostProceduralMaterialBinding> proceduralBindings;
    std::vector<GpuSpectralCurve> spectralCurves;
    std::vector<float2> spdSamples;
    std::vector<GpuMaterialSpectral> materialSpectral;
    std::vector<uint8_t> objectVisMasks;
    std::vector<uint8_t> areaLightVisMasks;
    std::vector<uint8_t> punctualLightVisMasks;
    std::vector<uint8_t> infiniteLightVisMasks;
    std::vector<uint64_t> objectLightLinkBits;
    std::vector<uint64_t> objectShadowLinkBits;
    std::vector<uint64_t> areaLightLinkMasks;
    std::vector<uint64_t> areaShadowLinkMasks;
    std::vector<uint64_t> punctualLightLinkMasks;
    std::vector<uint64_t> punctualShadowLinkMasks;
    std::vector<uint64_t> infiniteLightLinkMasks;
    std::vector<uint64_t> infiniteShadowLinkMasks;
    std::vector<std::string> lightGroupNames;
    std::vector<uint8_t> areaLightGroups;
    std::vector<uint8_t> punctualLightGroups;
    std::vector<uint8_t> infiniteLightGroups;
    std::vector<std::string> objectNames;
    std::vector<std::string> materialNames;

    void SetObjectVisibilityMask(uint32_t objId, uint8_t mask) {
        if (objectVisMasks.size() <= objId) {
            objectVisMasks.resize(static_cast<size_t>(objId) + 1u, kVisAll);
        }
        objectVisMasks[objId] = mask;
    }

    void SetAreaLightVisibilityMask(uint32_t lightIdx, uint8_t mask) {
        if (areaLightVisMasks.size() <= lightIdx) {
            areaLightVisMasks.resize(static_cast<size_t>(lightIdx) + 1u, kVisAll);
        }
        areaLightVisMasks[lightIdx] = mask;
    }

    void SetPunctualLightVisibilityMask(uint32_t punctualIdx, uint8_t mask) {
        if (punctualLightVisMasks.size() <= punctualIdx) {
            punctualLightVisMasks.resize(static_cast<size_t>(punctualIdx) + 1u, kVisAll);
        }
        punctualLightVisMasks[punctualIdx] = mask;
    }

    void SetInfiniteLightVisibilityMask(uint32_t infIdx, uint8_t mask) {
        if (infiniteLightVisMasks.size() <= infIdx) {
            infiniteLightVisMasks.resize(static_cast<size_t>(infIdx) + 1u, kVisAll);
        }
        infiniteLightVisMasks[infIdx] = mask;
    }

    void SetObjectLightLinkBits(uint32_t objId, uint64_t bits) {
        if (objectLightLinkBits.size() <= objId) {
            objectLightLinkBits.resize(static_cast<size_t>(objId) + 1u, kDefaultLinkBit);
        }
        objectLightLinkBits[objId] = bits;
    }

    void SetObjectShadowLinkBits(uint32_t objId, uint64_t bits) {
        if (objectShadowLinkBits.size() <= objId) {
            objectShadowLinkBits.resize(static_cast<size_t>(objId) + 1u, kDefaultLinkBit);
        }
        objectShadowLinkBits[objId] = bits;
    }

    void SetAreaLightLinkMask(uint32_t lightIdx, uint64_t mask) {
        if (areaLightLinkMasks.size() <= lightIdx) {
            areaLightLinkMasks.resize(static_cast<size_t>(lightIdx) + 1u, kDefaultLinkMask);
        }
        areaLightLinkMasks[lightIdx] = mask;
    }

    void SetAreaLightShadowMask(uint32_t lightIdx, uint64_t mask) {
        if (areaShadowLinkMasks.size() <= lightIdx) {
            areaShadowLinkMasks.resize(static_cast<size_t>(lightIdx) + 1u, kDefaultLinkMask);
        }
        areaShadowLinkMasks[lightIdx] = mask;
    }

    void SetPunctualLightLinkMask(uint32_t punctualIdx, uint64_t mask) {
        if (punctualLightLinkMasks.size() <= punctualIdx) {
            punctualLightLinkMasks.resize(static_cast<size_t>(punctualIdx) + 1u, kDefaultLinkMask);
        }
        punctualLightLinkMasks[punctualIdx] = mask;
    }

    void SetPunctualLightShadowMask(uint32_t punctualIdx, uint64_t mask) {
        if (punctualShadowLinkMasks.size() <= punctualIdx) {
            punctualShadowLinkMasks.resize(static_cast<size_t>(punctualIdx) + 1u, kDefaultLinkMask);
        }
        punctualShadowLinkMasks[punctualIdx] = mask;
    }

    void SetInfiniteLightLinkMask(uint32_t infIdx, uint64_t mask) {
        if (infiniteLightLinkMasks.size() <= infIdx) {
            infiniteLightLinkMasks.resize(static_cast<size_t>(infIdx) + 1u, kDefaultLinkMask);
        }
        infiniteLightLinkMasks[infIdx] = mask;
    }

    void SetInfiniteLightShadowMask(uint32_t infIdx, uint64_t mask) {
        if (infiniteShadowLinkMasks.size() <= infIdx) {
            infiniteShadowLinkMasks.resize(static_cast<size_t>(infIdx) + 1u, kDefaultLinkMask);
        }
        infiniteShadowLinkMasks[infIdx] = mask;
    }

    uint8_t GetOrAddLightGroup(const std::string& groupName) {
        if (lightGroupNames.empty()) {
            lightGroupNames.emplace_back("default");
        }
        for (size_t i = 0u; i < lightGroupNames.size() && i < kMaxLightGroups; ++i) {
            if (lightGroupNames[i] == groupName) {
                return static_cast<uint8_t>(i);
            }
        }
        if (lightGroupNames.size() >= kMaxLightGroups) {
            return 0u;
        }
        lightGroupNames.push_back(groupName);
        return static_cast<uint8_t>(lightGroupNames.size() - 1u);
    }

    void SetAreaLightGroup(uint32_t idx, uint8_t grp) {
        if (areaLightGroups.size() <= idx) {
            areaLightGroups.resize(static_cast<size_t>(idx) + 1u, 0u);
        }
        areaLightGroups[idx] = (grp < kMaxLightGroups) ? grp : 0u;
    }

    void SetPunctualLightGroup(uint32_t idx, uint8_t grp) {
        if (punctualLightGroups.size() <= idx) {
            punctualLightGroups.resize(static_cast<size_t>(idx) + 1u, 0u);
        }
        punctualLightGroups[idx] = (grp < kMaxLightGroups) ? grp : 0u;
    }

    void SetInfiniteLightGroup(uint32_t idx, uint8_t grp) {
        if (infiniteLightGroups.size() <= idx) {
            infiniteLightGroups.resize(static_cast<size_t>(idx) + 1u, 0u);
        }
        infiniteLightGroups[idx] = (grp < kMaxLightGroups) ? grp : 0u;
    }

    void SetObjectName(uint32_t objId, const std::string& objName) {
        if (objectNames.size() <= objId) {
            objectNames.resize(static_cast<size_t>(objId) + 1u);
        }
        objectNames[objId] = objName;
    }

    void SetMaterialName(uint32_t matId, const std::string& matName) {
        if (materialNames.size() <= matId) {
            materialNames.resize(static_cast<size_t>(matId) + 1u);
        }
        materialNames[matId] = matName;
    }

    uint32_t AddMaterial(const GpuMaterial& mat, const GpuMaterialExt* ext = nullptr,
                         const GpuMaterialSpectral* spectral = nullptr) {
        const uint32_t id = static_cast<uint32_t>(materials.size());
        materials.push_back(mat);
        if (ext != nullptr || !materialExt.empty()) {
            GpuMaterialExt defExt{};
            InitDefaultMaterialExt(&defExt);
            if (materialExt.size() < id) {
                materialExt.resize(id, defExt);
            }
            materialExt.push_back(ext != nullptr ? *ext : defExt);
        }
        if (spectral != nullptr || !materialSpectral.empty()) {
            if (materialSpectral.size() < id) {
                materialSpectral.resize(id, GpuMaterialSpectral{});
            }
            materialSpectral.push_back(spectral != nullptr ? *spectral : GpuMaterialSpectral{});
        }
        return id;
    }

    GpuMaterialExt& EnsureMaterialExt(uint32_t matId) {
        GpuMaterialExt defExt{};
        InitDefaultMaterialExt(&defExt);
        const size_t targetSize = std::max(materials.size(), static_cast<size_t>(matId) + 1u);
        if (materialExt.size() < targetSize) {
            materialExt.resize(targetSize, defExt);
        }
        if (matId < materials.size()) {
            materials[matId].flags |= kMatFlagHasExt;
        }
        return materialExt[matId];
    }

    uint32_t CloneMaterial(uint32_t srcId) {
        const GpuMaterial mat = (srcId < materials.size()) ? materials[srcId] : GpuMaterial{};
        const GpuMaterialExt* extPtr = (srcId < materialExt.size()) ? &materialExt[srcId] : nullptr;
        const GpuMaterialSpectral* specPtr =
            (srcId < materialSpectral.size()) ? &materialSpectral[srcId] : nullptr;
        return AddMaterial(mat, extPtr, specPtr);
    }

    uint32_t AddCurve(const GpuCurve& curve, const GpuCurveExt* ext = nullptr) {
        const uint32_t id = static_cast<uint32_t>(curves.size());
        curves.push_back(curve);
        if (ext != nullptr || !curveExts.empty()) {
            GpuCurveExt defExt{};
            defExt.n0 = Normal3f(0.0f, 1.0f, 0.0f);
            defExt.n1 = Normal3f(0.0f, 1.0f, 0.0f);
            if (curveExts.size() < id) {
                curveExts.resize(id, defExt);
            }
            curveExts.push_back(ext != nullptr ? *ext : defExt);
        }
        return id;
    }

    bool HasCamera() const { return !cameras.empty(); }

    uint32_t ActiveCameraIndex() const {
        return (!cameras.empty() && activeCameraIndex < cameras.size()) ? activeCameraIndex : 0u;
    }

    CameraParams& ActiveCamera() {
        if (cameras.empty()) {
            cameras.emplace_back(NamedCamera{"Default", CameraParams{}});
            activeCameraIndex = 0u;
        } else if (activeCameraIndex >= cameras.size()) {
            activeCameraIndex = 0u;
        }
        return cameras[activeCameraIndex].params;
    }

    const CameraParams& ActiveCamera() const {
        if (!cameras.empty()) {
            return cameras[ActiveCameraIndex()].params;
        }
        static const CameraParams kDefaultCamera{};
        return kDefaultCamera;
    }

    CameraParams& DefaultCamera() { return ActiveCamera(); }

    const CameraParams& DefaultCamera() const { return ActiveCamera(); }

    bool HasEnvMap() const {
        for (const HostInfiniteLight& il : infiniteLights) {
            if (il.envMap.width > 0u && il.envMap.height > 0u && !il.envMap.rgbaFloat.empty()) {
                return true;
            }
        }
        return false;
    }

    const HostInfiniteLight* PrimaryEnvLight() const {
        return infiniteLights.empty() ? nullptr : &infiniteLights.front();
    }

    HostInfiniteLight* PrimaryEnvLight() {
        return infiniteLights.empty() ? nullptr : &infiniteLights.front();
    }

    HostInfiniteLight& SetPrimaryEnvMap(HostEnvMap env, const std::string& path = "",
                                        float intensity = 1.0f, float rotDeg = 0.0f) {
        HostInfiniteLight il;
        il.envMap = std::move(env);
        il.envMapPath = path;
        il.intensity = intensity;
        il.rotDeg = rotDeg;
        if (usePhysicalSky || infiniteLights.empty()) {
            usePhysicalSky = false;
            return *infiniteLights.insert(infiniteLights.begin(), std::move(il));
        }
        infiniteLights.front() = std::move(il);
        return infiniteLights.front();
    }

    float PrimaryEnvIntensity() const {
        if (usePhysicalSky) return physicalSky.envIntensity;
        if (!infiniteLights.empty()) return infiniteLights.front().intensity;
        return 1.0f;
    }

    float PrimaryEnvRotationDeg() const {
        if (usePhysicalSky) return physicalSky.envRotDeg;
        if (!infiniteLights.empty()) return infiniteLights.front().rotDeg;
        return 0.0f;
    }

    std::string PrimaryEnvMapPath() const {
        if (usePhysicalSky || infiniteLights.empty()) return {};
        return infiniteLights.front().envMapPath;
    }

    void SetPrimaryEnvIntensity(float intensity) {
        if (usePhysicalSky) {
            physicalSky.envIntensity = intensity;
        } else if (!infiniteLights.empty()) {
            infiniteLights.front().intensity = intensity;
        }
    }

    void SetPrimaryEnvRotationDeg(float rotDeg) {
        if (usePhysicalSky) {
            physicalSky.envRotDeg = rotDeg;
        } else if (!infiniteLights.empty()) {
            infiniteLights.front().rotDeg = rotDeg;
        }
    }

    void SetPrimaryEnvTint(const Vec3f& tint) {
        if (usePhysicalSky) {
            physicalSky.envTint = tint;
        } else if (!infiniteLights.empty()) {
            infiniteLights.front().tint = tint;
        }
    }

    void SetPrimaryEnvRotEulerDeg(const Vec3f& eulerDeg) {
        if (usePhysicalSky) {
            physicalSky.envRotEulerDeg = eulerDeg;
        } else if (!infiniteLights.empty()) {
            infiniteLights.front().rotEulerDeg = eulerDeg;
        }
    }

    bool HasProceduralShaders() const {
        if (!proceduralBindings.empty()) return true;
        for (const GpuMaterial& m : materials) {
            if ((m.flags & kMatFlagProcedural) != 0u && m.proceduralNodeIdx >= 0) return true;
        }
        return false;
    }

    bool HasProceduralDisplacement() const {
        for (const HostProceduralMaterialBinding& b : proceduralBindings) {
            if (b.channelNode[static_cast<size_t>(ProceduralChannel::kDisplacement)] >= 0) {
                return true;
            }
        }
        return false;
    }

    bool HasProceduralOpacity() const {
        for (const HostProceduralMaterialBinding& b : proceduralBindings) {
            if (b.channelNode[static_cast<size_t>(ProceduralChannel::kOpacity)] >= 0) {
                return true;
            }
        }
        return false;
    }

    bool HasRenderableContent() const {
        return !mesh.geom.empty() || !instances.empty() || !groupInstances.empty() ||
               !curves.empty() || !spherePrims.empty() || !analyticPrims.empty() || !media.empty();
    }

    void InvalidateMeshTopologyDerivedData(bool invalidateFlatMesh, bool invalidateBlasMeshes) {
        if (invalidateFlatMesh) {
            animation.deformBindings.clear();
            triMotion.clear();
            triNormalMotion.clear();
            triKeyVerts.clear();
            triKeyNormals.clear();
        }
        if (invalidateBlasMeshes) {
            blasTriMotion.clear();
            blasTriNormalMotion.clear();
        }
    }
};

struct DeviceSceneView {
    const CWBVHNode* bvhNodes = nullptr;
    const CWBVHNode* tlasNodes = nullptr;
    const GpuInstance* instances = nullptr;
    const GpuInstanceExtResources* instExtRes = nullptr;
    uint32_t instanceCount = 0;
    const TriGeom* triGeom = nullptr;
    const TriShading* triShading = nullptr;
    const TriVertexExtra* triVertexExtra = nullptr;
    const GpuMaterial* materials = nullptr;
    const GpuMaterialExt* materialExt = nullptr;
    const cudaTextureObject_t* textures = nullptr;
    const float* textureDims = nullptr;
    const GpuTextureExtResources* texExtRes = nullptr;
    uint32_t textureCount = 0;
    const LightBVHNode* lightNodes = nullptr;
    const GpuAreaLight* lights = nullptr;
    uint32_t lightNodeCount = 0;
    uint32_t lightCount = 0;
    const GpuPunctualLight* punctualLights = nullptr;
    uint32_t punctualLightCount = 0;
    const uint32_t* instanceLightOffsets = nullptr;
    const AliasEntry* lightAliasEntries = nullptr;
    const AliasTable2DDesc* lightAliasDescs = nullptr;
    uint32_t lightAliasDescCount = 0u;
    const uint32_t* directionalIndices = nullptr;
    const float* directionalCdf = nullptr;
    const float* directionalPmf = nullptr;
    uint32_t directionalCount = 0u;
    float probLightBvh = 0.0f;
    float probDirectional = 0.0f;
    float probEnv = 0.0f;
    float probSunDisk = 0.0f;
    uint32_t hasAnalyticLights = 0u;
    const GpuInfiniteLight* infiniteLights = nullptr;
    uint32_t infiniteLightCount = 0u;
    const GpuPortalLight* portals = nullptr;
    uint32_t portalCount = 0u;
    const GpuSunDisk* sunDisk = nullptr;
    const GpuAerialPerspective* aerialPerspective = nullptr;
    Point3f worldBoundsMin{0.0f, 0.0f, 0.0f};
    Vec3f worldBoundsInvDiag{1.0f, 1.0f, 1.0f};
    const GpuMedium* media = nullptr;
    uint32_t mediumCount = 0u;
    const GpuVolumeResources* volumeRes = nullptr;
    const GpuCurve* curves = nullptr;
    uint32_t curveCount = 0u;
    const GpuSpherePrim* spherePrims = nullptr;
    uint32_t spherePrimCount = 0u;
    const GpuExtraPrimResources* extraPrimRes = nullptr;
    const TriGeomMotion* triMotion = nullptr;
    const GpuMotionResources* motionRes = nullptr;
    uint32_t hasGeomMotionBlur = 0u;
    const GpuSpecularPrim* specularPrims = nullptr;
    uint32_t specularPrimCount = 0u;
    const GpuProceduralResources* procRes = nullptr;
    const float* rgb2specLut = nullptr;
    const float* dielectricELut = nullptr;
    const float* dielectricEAvgLut = nullptr;
    const float* sheenLtcLut = nullptr;
    const GpuSpectralCurve* spectralCurves = nullptr;
    uint32_t spectralCurveCount = 0u;
    const float2* spdSamples = nullptr;
    const GpuMaterialSpectral* materialSpectral = nullptr;
    uint32_t materialSpectralCount = 0u;
    const GpuPassResources* passRes = nullptr;
};

class SceneResource {
public:
    SceneResource();
    ~SceneResource();
    SceneResource(const SceneResource&) = delete;
    SceneResource& operator=(const SceneResource&) = delete;

    void Build(const SceneData& scene, uint32_t maxTextureDim = 0,
               const std::string& bvhCachePath = "",
               RayTraceBackend requestedBackend = RayTraceBackend::kCWBVH8,
               bool useGpuLbvh = false);
    void RebuildAccel(const SceneData& scene, const std::string& bvhCachePath,
                      RayTraceBackend requestedBackend, bool useGpuLbvh = false,
                      bool finalizeDerived = true);
    void RefitInstances(const SceneData& scene);
    void RefitFlatMesh(const SceneData& scene);
    void RefitFlatMeshGPU(const SceneData& scene, cudaStream_t stream = nullptr);
    AnimEvalDirtyFlags SkinAndRefitMeshGPU(SceneData& scene, float timeSec,
                                           cudaStream_t stream = nullptr);
    void UpdateMaterials(const SceneData& scene);
    void SyncTriShading(const SceneData& scene);
    void UpdateLights(const SceneData& scene);
    void UpdateEnvironmentAndSky(const SceneData& scene, bool finalizeDerived = true);
    void UpdateMedia(const SceneData& scene, bool finalizeDerived = true);
    void BuildFlatLBVHGPU(const SceneData& scene, cudaStream_t stream = nullptr);
    CWBVHBackend& AccelMut() { return accel_; }
    void SetEnvMap(const HostEnvMap& env, float intensity, float rotDeg);
    void SetEnvIntensity(float intensity);
    void SetEnvRotationDeg(float rotDeg);

    DeviceSceneView View() const;
    bool UsingOptix() const { return usingOptix_; }
    const char* BackendName() const { return usingOptix_ ? "OptiX" : "CWBVH8"; }
    const OptixBackend& Optix() const { return optix_; }
    BVHStats GetBVHStats() const { return usingOptix_ ? optix_.Stats() : accel_.Stats(); }
    bool IsTwoLevel() const { return usingOptix_ ? optix_.IsTwoLevel() : accel_.IsTwoLevel(); }
    uint32_t InstanceCount() const {
        return usingOptix_ ? optix_.InstanceCount() : accel_.InstanceCount();
    }
    uint32_t UniqueTriCount() const {
        return usingOptix_ ? optix_.UniqueTriCount() : accel_.UniqueTriCount();
    }
    uint32_t MaxTraversalDepth() const { return usingOptix_ ? 0u : accel_.MaxTraversalDepth(); }
    bool LoadedFromCache() const { return loadedFromCache_; }
    uint32_t LightCount() const { return lightBvh_.LightCount(); }
    uint32_t LightNodeCount() const { return lightBvh_.NodeCount(); }
    uint32_t PunctualLightCount() const { return lightBvh_.PunctualLightCount(); }
    bool HasAnalyticLights() const { return lightBvh_.HasAnalyticLights(); }
    uint32_t TextureCount() const { return textures_.Count(); }
    size_t TextureVramBytes() const { return textures_.TotalVramBytes(); }
    bool HasEnvMap() const { return !infiniteLightRes_.empty(); }
    uint32_t InfiniteLightCount() const {
        return static_cast<uint32_t>(hostInfiniteLights_.size());
    }
    uint32_t PortalCount() const { return portalCount_; }
    bool HasSunDisk() const { return hasSunDisk_ && sunDisk_.enabled != 0u; }
    size_t EnvVramBytes() const;
    bool HasMatte() const { return hasMatte_; }
    bool HasGlossy() const { return hasGlossy_; }
    bool HasGlassMirror() const { return hasGlassMirror_; }
    bool HasSpecial() const { return hasSpecial_; }
    bool HasSubsurface() const { return hasSubsurface_; }
    bool HasHoldoutMaterials() const { return hasHoldoutMaterials_; }
    bool HasShadowCatcherMaterials() const { return hasShadowCatcherMaterials_; }
    bool HasLightLinks() const { return hasLightLinks_; }
    bool HasShadowLinks() const { return hasShadowLinks_; }
    bool HasLightGroups() const { return hasLightGroups_; }
    const std::vector<std::string>& LightGroupNames() const { return lightGroupNames_; }
    uint32_t LightGroupCount() const {
        return lightGroupNames_.empty() ? 1u : static_cast<uint32_t>(lightGroupNames_.size());
    }
    const uint32_t* DeviceObjectCryptoHashes() const { return dObjectCryptoHashes_.Data(); }
    uint32_t ObjectCryptoHashCount() const {
        return static_cast<uint32_t>(dObjectCryptoHashes_.Size());
    }
    const uint32_t* DeviceMaterialCryptoHashes() const { return dMaterialCryptoHashes_.Data(); }
    uint32_t MaterialCryptoHashCount() const {
        return static_cast<uint32_t>(dMaterialCryptoHashes_.Size());
    }
    std::string BuildCryptomatteManifestJson(bool isMaterial) const;
    bool HasMedia() const {
        return mediumCount_ > 0u || hasMeshBoundedMedia_ || cameraMediumId_ >= 0;
    }
    bool HasAnyLight() const {
        return LightNodeCount() > 0u || lightBvh_.DirectionalCount() > 0u ||
               !hostInfiniteLights_.empty() || hasSunDisk_ || volumes_.EmissiveCellCount() > 0u;
    }
    bool HasInterfaceMaterials() const { return hasInterfaceMaterials_; }
    bool HasMeshBoundedMedia() const { return hasMeshBoundedMedia_; }
    bool HasPassThroughPotential() const {
        return hasInterfaceMaterials_ || hasMultiPriorityDielectrics_;
    }
    bool HasShadowMediumStack() const {
        return HasMedia() || hasInterfaceMaterials_ || hasAbsorbingDielectrics_;
    }
    int32_t CameraMediumId() const { return cameraMediumId_; }
    bool HasMediumStackUsers() const {
        return HasMedia() || hasGlassMirror_ || hasSpecial_ || hasInterfaceMaterials_;
    }
    uint32_t MediumCount() const { return mediumCount_; }
    const GpuVolumeSet& Volumes() const { return volumes_; }
    bool HasExtraPrims() const {
        return curveCount_ > 0u || spherePrimCount_ > 0u || analyticPrimCount_ > 0u;
    }
    bool HasGeomMotionBlur() const { return hasGeomMotionBlur_; }
    uint32_t SpecularPrimCount() const { return specularPrimCount_; }
    bool HasProceduralShaders() const { return hasProcRes_; }
    uint32_t MaxProceduralLiveRegs() const { return maxProcLiveRegs_; }
    bool HasProceduralOpacity() const { return hasProcOpacity_; }
    const GpuProceduralResources& HostProceduralResources() const { return hostProcRes_; }
    const CWBVHBackend& Accel() const { return accel_; }
    Bounds3f WorldBounds() const { return worldBounds_; }
    const LightBVHResource& LightBVH() const { return lightBvh_; }

private:
    GpuSunDisk sunDisk_{};
    GpuAerialPerspective aerialPerspective_{};
    CWBVHBackend accel_;
    OptixBackend optix_;
    bool usingOptix_ = false;
    LightBVHResource lightBvh_;
    DeviceBuffer<uint32_t> dInstanceLightOffsets_;
    std::vector<uint32_t> allInstLightOffsets_;
    float probLightBvh_ = 0.0f;
    float probDirectional_ = 0.0f;
    float probEnv_ = 0.0f;
    float probSunDisk_ = 0.0f;
    Bounds3f worldBounds_;
    void SetWorldBounds(const Bounds3f& bounds);
    void ClearMotionResources();
    void SyncLightBvh(const SceneData& scene, const std::vector<HostInstanceDesc>& flatInstances);
    void ExpandSceneAreaLights(const SceneData& scene,
                               const std::vector<HostInstanceDesc>& flatInstances,
                               std::vector<GpuAreaLight>* outAreaLights);
    void UpdateInstanceLightOffsets(const SceneData& scene,
                                    const std::vector<HostInstanceDesc>& flatInstances);
    void UploadInstanceExtResources(const std::vector<HostInstanceDesc>& flatInstances,
                                    bool hasStaticMesh);
    void UploadPassResources(const SceneData& scene);
    void UpdateLightCategoryProbs();
    void UpdatePhysicalSkyOrientationAndScale();
    DeviceBuffer<uint32_t> dInstanceMatOverrides_;
    DeviceBuffer<uint32_t> dInstanceObjectIdOverrides_;
    DeviceBuffer<GpuInstanceExtResources> dInstanceExtRes_;
    bool hasInstanceExtRes_ = false;
    DeviceBuffer<GpuMaterial> dMaterials_;
    DeviceBuffer<GpuMaterialExt> dMaterialExt_;
    GpuTextureSet textures_;
    std::vector<std::unique_ptr<EnvMapResource>> infiniteLightRes_;
    std::vector<GpuInfiniteLight> hostInfiniteLights_;
    DeviceBuffer<GpuInfiniteLight> dInfiniteLights_;
    DeviceBuffer<GpuPortalLight> dPortals_;
    uint32_t portalCount_ = 0u;
    DeviceBuffer<float4> dTransLut_;
    DeviceBuffer<float4> dMultiScatterLut_;
    DeviceBuffer<GpuSunDisk> dSunDisk_;
    bool hasSunDisk_ = false;
    DeviceBuffer<GpuAerialPerspective> dAerialPerspective_;
    bool hasAerialPerspective_ = false;
    bool usePhysicalSky_ = false;
    Vec3f basePhysicalSunDir_{0.0f, 1.0f, 0.0f};
    Vec3f baseSunRadiance_{0.0f};
    Vec3f baseApSunColor_{0.0f};
    bool enableSky_ = false;
    float skyIntensity_ = 1.0f;
    bool hasMatte_ = false;
    bool hasGlossy_ = false;
    bool hasGlassMirror_ = false;
    bool hasSpecial_ = false;
    bool hasSubsurface_ = false;
    bool hasHoldoutMaterials_ = false;
    bool hasShadowCatcherMaterials_ = false;
    bool hasInterfaceMaterials_ = false;
    bool hasMeshBoundedMedia_ = false;
    bool hasAbsorbingDielectrics_ = false;
    bool hasMultiPriorityDielectrics_ = false;
    int32_t cameraMediumId_ = -1;
    bool loadedFromCache_ = false;
    Point3f worldBoundsMin_{0.0f, 0.0f, 0.0f};
    Vec3f worldBoundsInvDiag_{1.0f, 1.0f, 1.0f};
    DeviceBuffer<GpuMedium> dMedia_;
    GpuVolumeSet volumes_;
    uint32_t mediumCount_ = 0u;
    DeviceBuffer<GpuCurve> dCurves_;
    DeviceBuffer<GpuCurveExt> dCurveExts_;
    DeviceBuffer<GpuCurveMotion> dCurveMotion_;
    DeviceBuffer<GpuSpherePrim> dSpherePrims_;
    DeviceBuffer<GpuAnalyticPrim> dAnalyticPrims_;
    DeviceBuffer<GpuExtraPrimTransform> dExtraPrimTransforms_;
    DeviceBuffer<GpuExtraPrimMotion> dExtraPrimMotion_;
    DeviceBuffer<GpuExtraPrimBvhNode> dExtraPrimBvhNodes_;
    DeviceBuffer<uint32_t> dExtraPrimBvhRefs_;
    DeviceBuffer<GpuExtraPrimResources> dExtraPrimResources_;
    uint32_t curveCount_ = 0u;
    uint32_t spherePrimCount_ = 0u;
    uint32_t analyticPrimCount_ = 0u;
    bool hasExtraPrimResources_ = false;
    void UploadExtraPrimResources(const SceneData& scene, Bounds3f* outExtraBounds = nullptr);
    bool hasGeomMotionBlur_ = false;
    DeviceBuffer<GpuDecomposedTransform> dMotionInstKeys_;
    DeviceBuffer<GpuMotionKeyRange> dMotionInstKeyRanges_;
    DeviceBuffer<Point3f> dMotionTriKeyVerts_;
    DeviceBuffer<Normal3f> dMotionTriKeyNormals_;
    DeviceBuffer<GpuMotionResources> dMotionResources_;
    void UploadMotionResources(const SceneData& scene,
                               const std::vector<HostInstanceDesc>& flatInstances,
                               const InstanceKeyframesByTime& flatKeyTransforms);
    void BuildSpecularPrims(const SceneData& scene,
                            const std::vector<HostInstanceDesc>& flatInstances);
    DeviceBuffer<GpuSpecularPrim> dSpecularPrims_;
    uint32_t specularPrimCount_ = 0u;
    DeviceBuffer<GpuProceduralOp> dProcOps_;
    DeviceBuffer<GpuColorRampStop> dProcRampStops_;
    DeviceBuffer<GpuProceduralGraphDesc> dProcGraphs_;
    DeviceBuffer<int32_t> dProcMatToGraph_;
    DeviceBuffer<uint32_t> dProcTriAo_;
    DeviceBuffer<uint32_t> dProcInstAoOffsets_;
    DeviceBuffer<GpuProceduralResources> dProcRes_;
    GpuProceduralResources hostProcRes_{};
    bool hasProcRes_ = false;
    uint32_t maxProcLiveRegs_ = 0u;
    bool hasProcOpacity_ = false;
    DeviceBuffer<float> dRgb2SpecLut_;
    DeviceBuffer<float> dDielectricELut_;
    DeviceBuffer<float> dDielectricEAvgLut_;
    DeviceBuffer<float> dSheenLtcLut_;
    DeviceBuffer<GpuSpectralCurve> dSpectralCurves_;
    DeviceBuffer<float2> dSpdSamples_;
    DeviceBuffer<GpuMaterialSpectral> dMaterialSpectral_;
    uint32_t spectralCurveCount_ = 0u;
    uint32_t materialSpectralCount_ = 0u;
    DeviceBuffer<uint8_t> dObjectVisMasks_;
    DeviceBuffer<uint8_t> dAreaLightVisMasks_;
    DeviceBuffer<uint8_t> dPunctualLightVisMasks_;
    DeviceBuffer<uint8_t> dInfiniteLightVisMasks_;
    DeviceBuffer<uint64_t> dObjectLightLinkBits_;
    DeviceBuffer<uint64_t> dObjectShadowLinkBits_;
    DeviceBuffer<uint64_t> dAreaLightLinkMasks_;
    DeviceBuffer<uint64_t> dAreaShadowLinkMasks_;
    DeviceBuffer<uint64_t> dPunctualLightLinkMasks_;
    DeviceBuffer<uint64_t> dPunctualShadowLinkMasks_;
    DeviceBuffer<uint64_t> dInfiniteLightLinkMasks_;
    DeviceBuffer<uint64_t> dInfiniteShadowLinkMasks_;
    DeviceBuffer<uint8_t> dAreaLightGroups_;
    DeviceBuffer<uint8_t> dPunctualLightGroups_;
    DeviceBuffer<uint8_t> dInfiniteLightGroups_;
    DeviceBuffer<uint32_t> dObjectCryptoHashes_;
    DeviceBuffer<uint32_t> dMaterialCryptoHashes_;
    std::vector<std::string> lightGroupNames_;
    std::vector<std::pair<std::string, uint32_t>> cryptoObjEntries_;
    std::vector<std::pair<std::string, uint32_t>> cryptoMatEntries_;
    std::vector<int32_t> expandedAreaLightSrcIds_;
    std::vector<uint8_t> expandedAreaLightInstVis_;
    DeviceBuffer<GpuPassResources> dPassRes_;
    bool hasPassRes_ = false;
    bool hasLightLinks_ = false;
    bool hasShadowLinks_ = false;
    bool hasLightGroups_ = false;
    std::unique_ptr<GpuSkinningState> skinningState_;
};

void FlattenInstanceHierarchies(const SceneData& scene, std::vector<HostInstanceDesc>* outInstances,
                                InstanceKeyframesByTime* outKeyTransforms = nullptr);

// Compute bounding-box camera framing for scenes without an explicit camera
CameraParams AutoFrameCamera(const SceneData& scene);

PBRT_D bool SceneHasInfiniteOrSunLight(const DeviceSceneView& scene) {
    return (scene.infiniteLightCount > 0u && scene.infiniteLights != nullptr) ||
           (scene.sunDisk != nullptr && scene.sunDisk->enabled != 0u);
}

PBRT_D float ComputeEmissiveVolProb(const DeviceSceneView& scene) {
    if (scene.volumeRes == nullptr || scene.volumeRes->emissiveCellCount == 0u ||
        scene.volumeRes->emissiveTotalPower <= 0.0f) {
        return 0.0f;
    }
    return fmaxf(0.0f, 1.0f - (scene.probEnv + scene.probSunDisk + scene.probLightBvh +
                               scene.probDirectional));
}

PBRT_D bool SceneHasAnyLight(const DeviceSceneView& scene) {
    return (scene.lightNodeCount > 0u && scene.lightNodes != nullptr) ||
           (scene.directionalCount > 0u && scene.directionalIndices != nullptr) ||
           (scene.volumeRes != nullptr && scene.volumeRes->emissiveCellCount > 0u) ||
           SceneHasInfiniteOrSunLight(scene);
}

// Mesh construction helpers
void AddTriangle(SceneData& scene, const Point3f& v0, const Point3f& v1, const Point3f& v2,
                 const Normal3f& n0, const Normal3f& n1, const Normal3f& n2, const Vec2f& uv0,
                 const Vec2f& uv1, const Vec2f& uv2, uint32_t matId,
                 const Vec3f& emission = Vec3f(0.0f), float emissionFluxScale = 1.0f);

void AddTriangle(SceneData& scene, const Point3f& v0, const Point3f& v1, const Point3f& v2,
                 const Normal3f& n0, const Normal3f& n1, const Normal3f& n2, uint32_t matId,
                 const Vec3f& emission = Vec3f(0.0f));

void AddQuad(SceneData& scene, const Point3f& v0, const Point3f& v1, const Point3f& v2,
             const Point3f& v3, uint32_t matId, const Vec3f& emission = Vec3f(0.0f));

void AddBox(SceneData& scene, const Point3f& pMin, const Point3f& pMax, const Point3f& pivot,
            float rotYDeg, uint32_t matId, const Vec3f& emission = Vec3f(0.0f));

void AddSphere(SceneData& scene, const Point3f& center, float radius, uint32_t matId, int segU = 48,
               int segV = 24, const Vec3f& emission = Vec3f(0.0f));

bool ResolveMaterialEmission(const SceneData& scene, uint32_t matId, Vec3f* outRad,
                             int32_t* outEmTex = nullptr, bool* outDoubleSided = nullptr);

GpuAreaLight MakeTriangleAreaLight(const Point3f& v0, const Point3f& v1, const Point3f& v2,
                                   const Normal3f& geomNormal, float area, const Vec2f& uv0,
                                   const Vec2f& uv1, const Vec2f& uv2, const Vec3f& radiance,
                                   int32_t emissiveTexId, bool doubleSided, int32_t spdId = -1,
                                   float emissionFluxScale = 1.0f);

void ClearMaterialAreaLights(SceneData* scene, uint32_t materialId);
void RefreshSceneAreaLights(SceneData* scene);

inline bool IsGlobalHomogeneousFogMedium(const GpuMedium& med) {
    return med.isBounded == 0u && med.isMeshBounded == 0u && med.volumeIdx < 0 &&
           static_cast<MediumType>(med.type) == MediumType::kHomogeneous;
}

void ApplyGlobalFogEdit(SceneData* scene, float fogDensity, float fogG, PhaseFunctionType fogPhase);

} // namespace pbrt
