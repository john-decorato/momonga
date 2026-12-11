#pragma once

#include "accel/bvh_common.cuh"
#include "core/math.cuh"
#include "core/transform.hpp"

#include <cstdint>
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

struct AnimClip {
    float duration = 0.0f;
    std::vector<AnimSampler> samplers;
    std::vector<AnimChannel> channels;
};

struct AnimNode {
    int32_t parentIdx = -1;
    Vec3f baseT{0.0f, 0.0f, 0.0f};
    float baseR[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    Vec3f baseS{1.0f, 1.0f, 1.0f};
    std::vector<int32_t> instanceIndices;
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
    uint16_t joints[4] = {0u, 0u, 0u, 0u};
    float weights[4] = {1.0f, 0.0f, 0.0f, 0.0f};
};

struct MorphTargetData {
    std::vector<Vec3f> posDeltas;
};

struct DeformableMeshBinding {
    int32_t nodeIdx = -1;
    uint32_t triStart = 0u;
    uint32_t triCount = 0u;
    std::vector<DeformableVertex> restVerts;
    std::vector<uint32_t> triVertIndices; // 3 * triCount
    std::vector<MorphTargetData> morphTargets;
};

struct SceneAnimationData {
    std::vector<AnimNode> nodes;
    std::vector<AnimSkin> skins;
    std::vector<AnimClip> clips;
    std::vector<DeformableMeshBinding> deformBindings;

    bool Empty() const { return clips.empty() && deformBindings.empty(); }
};

void EvaluateSceneAnimation(SceneData* scene, float timeSec);
void CaptureSceneAnimationMotion(SceneData* scene, float animTime, float shutterTime,
                                 float shutterOpen, float shutterClose, bool hasShutterOpen,
                                 bool hasShutterClose, uint32_t motionSteps);

} // namespace pbrt
