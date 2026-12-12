#pragma once

#include "accel/bvh_common.cuh"
#include "core/math.cuh"
#include "core/transform.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace pbrt {

struct SceneData;

enum class AnimPathType : uint8_t {
    kTranslation = 0,
    kRotation = 1,
    kScale = 2,
    kWeights = 3,
};

enum class AnimInterpType : uint8_t {
    kLinear = 0,
    kStep = 1,
    kCubicSpline = 2,
};

enum class SkinningMode : uint8_t {
    kLinearBlend = 0,
    kDualQuaternion = 1,
};

enum class AnimWrapMode : uint8_t {
    kLoop = 0,
    kClamp = 1,
};

enum class AnimPropertyTarget : uint8_t {
    kNone = 0,
    kLightIntensity,
    kLightColor,
    kLightRange,
    kLightSpotInnerCone,
    kLightSpotOuterCone,
    kCameraFovY,
    kCameraFocalDistance,
    kCameraApertureRadius,
    kCameraAspect,
    kMaterialBaseColor,
    kMaterialRoughness,
    kMaterialMetallic,
    kMaterialEmissive,
    kMaterialOpacity,
    kMaterialIor,
};

struct AnimSampler {
    std::vector<float> times;
    std::vector<float> values;
    uint32_t components = 3u;
    AnimInterpType interp = AnimInterpType::kLinear;
};

struct AnimChannel {
    int32_t nodeIdx = -1;
    AnimPathType path = AnimPathType::kTranslation;
    uint32_t samplerIdx = 0u;
};

struct AnimPropertyChannel {
    AnimPropertyTarget target = AnimPropertyTarget::kNone;
    uint32_t targetIndex = 0u;
    uint32_t samplerIdx = 0u;
};

struct AnimClip {
    std::string name;
    float duration = 0.0f;
    std::vector<AnimSampler> samplers;
    std::vector<AnimChannel> channels;
    std::vector<AnimPropertyChannel> propertyChannels;
};

struct AnimClipBlendLayer {
    uint32_t clipIdx = 0u;
    float weight = 1.0f;
    float timeOffset = 0.0f;
    float speed = 1.0f;
    bool additive = false;
};

struct AnimEvalDirtyFlags {
    bool instancesDirty = false;
    bool deformDirty = false;
    bool lightsDirty = false;
    bool materialsDirty = false;
    bool cameraDirty = false;
};

struct AnimNode {
    int32_t parentIdx = -1;
    Vec3f baseT{0.0f, 0.0f, 0.0f};
    float baseR[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    Vec3f baseS{1.0f, 1.0f, 1.0f};
    bool hasBaseMatrix = false;
    Affine3x4 baseMatrix = Affine3x4::Identity();
    std::vector<int32_t> instanceIndices;
    std::vector<int32_t> cameraIndices;
    std::vector<int32_t> punctualLightIndices;
    int32_t skinIdx = -1;
    std::vector<float> baseMorphWeights;
};

struct AnimSkin {
    std::vector<int32_t> jointNodes;
    std::vector<Mat4f> inverseBindMatrices;
};

struct DeformableVertex {
    Point3f basePos{0.0f, 0.0f, 0.0f};
    Normal3f baseNormal{0.0f, 1.0f, 0.0f};
    Vec4f baseTangent{1.0f, 0.0f, 0.0f, 1.0f};
    uint16_t joints[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    float weights[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
};

struct MorphTargetData {
    std::vector<Vec3f> posDeltas;
    std::vector<Vec3f> normalDeltas;
    std::vector<Vec3f> tangentDeltas;
};

struct DeformableMeshBinding {
    int32_t nodeIdx = -1;
    uint32_t triStart = 0u;
    uint32_t triCount = 0u;
    std::vector<DeformableVertex> restVerts;
    std::vector<uint32_t> triVertIndices; // 3 * triCount
    std::vector<MorphTargetData> morphTargets;
};

struct AnimLightBase {
    Vec3f color{1.0f, 1.0f, 1.0f};
    float intensity = 1.0f;
    bool valid = false;
};

struct SceneAnimationData {
    std::vector<AnimNode> nodes;
    std::vector<AnimSkin> skins;
    std::vector<AnimClip> clips;
    std::vector<DeformableMeshBinding> deformBindings;
    std::vector<AnimLightBase> lightBases;
    SkinningMode skinningMode = SkinningMode::kLinearBlend;
    AnimWrapMode wrapMode = AnimWrapMode::kLoop;
    uint32_t activeClipIdx = 0u;
    std::vector<AnimClipBlendLayer> blendLayers;

    bool Empty() const { return clips.empty() && deformBindings.empty(); }
};

struct EvaluatedDeformBinding {
    Mat4f nodeWorld = Mat4f::Identity();
    Mat4f nodeWorldInv = Mat4f::Identity();
    std::vector<Mat4f> jointMats;
    std::vector<float> morphWeights;
};

struct EvaluatedAnimFrame {
    AnimEvalDirtyFlags dirty;
    std::vector<EvaluatedDeformBinding> deformBindings;
};

void AppendSceneAnimation(SceneAnimationData* dst, const SceneAnimationData& src,
                          uint32_t instOffset, uint32_t triOffset, uint32_t camOffset = 0u,
                          uint32_t punctualOffset = 0u, uint32_t matOffset = 0u);
EvaluatedAnimFrame EvaluateSceneAnimationNodesAndUniforms(SceneData* scene, float timeSec);
AnimEvalDirtyFlags EvaluateSceneAnimation(SceneData* scene, float timeSec);
void CaptureSceneAnimationMotion(SceneData* scene, float animTime, float shutterTime,
                                 std::optional<float> shutterOpen,
                                 std::optional<float> shutterClose, uint32_t motionSteps);

} // namespace pbrt
