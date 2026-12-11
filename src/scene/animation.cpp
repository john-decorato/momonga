#include "scene/animation.hpp"

#include "scene/scene.hpp"
#include "scene/scene_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace pbrt {

namespace {

void NormalizeQuat(float q[4]) {
    float l2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if (l2 > 1e-12f) {
        float inv = 1.0f / std::sqrt(l2);
        q[0] *= inv;
        q[1] *= inv;
        q[2] *= inv;
        q[3] *= inv;
    } else {
        q[0] = 0.0f;
        q[1] = 0.0f;
        q[2] = 0.0f;
        q[3] = 1.0f;
    }
}

void MulQuat(const float a[4], const float b[4], float out[4]) {
    float x = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1];
    float y = a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0];
    float z = a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3];
    float w = a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2];
    out[0] = x;
    out[1] = y;
    out[2] = z;
    out[3] = w;
}

void SlerpQuat(const float a[4], const float bIn[4], float t, float out[4]) {
    float b[4] = {bIn[0], bIn[1], bIn[2], bIn[3]};
    float dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if (dot < 0.0f) {
        dot = -dot;
        b[0] = -b[0];
        b[1] = -b[1];
        b[2] = -b[2];
        b[3] = -b[3];
    }
    if (dot > 0.9995f) {
        for (int i = 0; i < 4; ++i)
            out[i] = Lerp(t, a[i], b[i]);
        NormalizeQuat(out);
        return;
    }
    float theta0 = std::acos(Clamp(dot, -1.0f, 1.0f));
    float theta = theta0 * t;
    float sinTheta = std::sin(theta);
    float sinTheta0 = std::sin(theta0);
    float s0 = std::cos(theta) - dot * sinTheta / sinTheta0;
    float s1 = sinTheta / sinTheta0;
    for (int i = 0; i < 4; ++i)
        out[i] = s0 * a[i] + s1 * b[i];
    NormalizeQuat(out);
}

float WrapAnimTime(float timeSec, float duration, AnimWrapMode mode) {
    if (!std::isfinite(timeSec) || !(duration > 1e-6f)) {
        return 0.0f;
    }
    if (mode == AnimWrapMode::kClamp) {
        return Clamp(timeSec, 0.0f, duration);
    }
    float t = std::fmod(timeSec, duration);
    if (t < 0.0f) {
        t += duration;
    }
    if (t >= duration) {
        t = 0.0f;
    }
    return t;
}

void SampleAnimSampler(const AnimSampler& s, float timeSec, float* outVals, uint32_t maxOut) {
    if (outVals == nullptr || maxOut == 0u || s.times.empty() || s.values.empty() ||
        s.components == 0u) {
        return;
    }
    const uint32_t comp = std::min(s.components, maxOut);
    const size_t nKeys = s.times.size();
    const size_t valCount = s.values.size();
    if (nKeys == 1u || timeSec <= s.times.front()) {
        const size_t off = (s.interp == AnimInterpType::kCubicSpline) ? s.components : 0u;
        for (uint32_t c = 0u; c < comp; ++c) {
            if (off + c < valCount) outVals[c] = s.values[off + c];
        }
        return;
    }
    if (timeSec >= s.times.back()) {
        const size_t kIdx = nKeys - 1u;
        const size_t off = (s.interp == AnimInterpType::kCubicSpline)
                               ? (kIdx * 3u + 1u) * static_cast<size_t>(s.components)
                               : kIdx * static_cast<size_t>(s.components);
        for (uint32_t c = 0u; c < comp; ++c) {
            if (off + c < valCount) outVals[c] = s.values[off + c];
        }
        return;
    }

    auto it = std::upper_bound(s.times.begin(), s.times.end(), timeSec);
    size_t i1 = static_cast<size_t>(std::distance(s.times.begin(), it));
    if (i1 >= nKeys) i1 = nKeys - 1u;
    const size_t i0 = (i1 > 0u) ? (i1 - 1u) : 0u;
    const float dt = std::max(1e-6f, s.times[i1] - s.times[i0]);
    const float u = Clamp((timeSec - s.times[i0]) / dt, 0.0f, 1.0f);

    if (s.interp == AnimInterpType::kStep) {
        const size_t off = i0 * static_cast<size_t>(s.components);
        for (uint32_t c = 0u; c < comp; ++c) {
            if (off + c < valCount) outVals[c] = s.values[off + c];
        }
        return;
    }
    if (s.interp == AnimInterpType::kCubicSpline) {
        const size_t stride = static_cast<size_t>(3u) * static_cast<size_t>(s.components);
        const size_t off0 = i0 * stride;
        const size_t off1 = i1 * stride;
        if (off1 + static_cast<size_t>(2u) * s.components <= valCount) {
            const float u2 = u * u;
            const float u3 = u2 * u;
            const float h00 = 2.0f * u3 - 3.0f * u2 + 1.0f;
            const float h10 = u3 - 2.0f * u2 + u;
            const float h01 = -2.0f * u3 + 3.0f * u2;
            const float h11 = u3 - u2;
            for (uint32_t c = 0u; c < comp; ++c) {
                float p0 = s.values[off0 + s.components + c];
                float b0 = s.values[off0 + static_cast<size_t>(2u) * s.components + c] * dt;
                float a1 = s.values[off1 + c] * dt;
                float p1 = s.values[off1 + s.components + c];
                outVals[c] = h00 * p0 + h10 * b0 + h01 * p1 + h11 * a1;
            }
            return;
        }
    }
    const size_t off0 = i0 * static_cast<size_t>(s.components);
    const size_t off1 = i1 * static_cast<size_t>(s.components);
    for (uint32_t c = 0u; c < comp; ++c) {
        if (off0 + c < valCount && off1 + c < valCount) {
            outVals[c] = Lerp(u, s.values[off0 + c], s.values[off1 + c]);
        } else if (off0 + c < valCount) {
            outVals[c] = s.values[off0 + c];
        }
    }
}

void SampleAnimRotation(const AnimSampler& sp, float tSample, float outR[4]) {
    if (sp.times.empty() || sp.values.size() < 4u) return;
    if (sp.times.size() >= 2u && sp.interp == AnimInterpType::kLinear && sp.components >= 4u) {
        auto it = std::upper_bound(sp.times.begin(), sp.times.end(), tSample);
        const size_t i1 = static_cast<size_t>(std::distance(sp.times.begin(), it));
        if (i1 == 0u) {
            std::memcpy(outR, &sp.values[0], 16u);
            NormalizeQuat(outR);
            return;
        }
        if (i1 >= sp.times.size()) {
            const size_t lastKey = sp.times.size() - 1u;
            const size_t off = lastKey * static_cast<size_t>(sp.components);
            if (off + 3u < sp.values.size()) {
                std::memcpy(outR, &sp.values[off], 16u);
                NormalizeQuat(outR);
            }
            return;
        }
        const size_t i0 = i1 - 1u;
        const size_t off0 = i0 * static_cast<size_t>(sp.components);
        const size_t off1 = i1 * static_cast<size_t>(sp.components);
        if (off1 + 3u < sp.values.size()) {
            const float dt = std::max(1e-6f, sp.times[i1] - sp.times[i0]);
            const float u = Clamp((tSample - sp.times[i0]) / dt, 0.0f, 1.0f);
            SlerpQuat(&sp.values[off0], &sp.values[off1], u, outR);
            return;
        }
        if (off0 + 3u < sp.values.size()) {
            std::memcpy(outR, &sp.values[off0], 16u);
            NormalizeQuat(outR);
        }
        return;
    }
    SampleAnimSampler(sp, tSample, outR, 4u);
    NormalizeQuat(outR);
}

struct NodePose {
    Vec3f t{0.0f, 0.0f, 0.0f};
    float r[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    Vec3f s{1.0f, 1.0f, 1.0f};
    std::vector<float> weights;
};

void SampleClipIntoPoses(const AnimClip& clip, float tSample, std::vector<NodePose>* poses,
                         std::vector<uint8_t>* touchedMask = nullptr) {
    const size_t nodeCount = poses->size();
    for (const AnimChannel& ch : clip.channels) {
        if (ch.nodeIdx < 0 || static_cast<size_t>(ch.nodeIdx) >= nodeCount ||
            ch.samplerIdx >= clip.samplers.size()) {
            continue;
        }
        const AnimSampler& sp = clip.samplers[ch.samplerIdx];
        NodePose& np = (*poses)[static_cast<size_t>(ch.nodeIdx)];
        if (ch.path == AnimPathType::kTranslation) {
            float v[3] = {np.t.x, np.t.y, np.t.z};
            SampleAnimSampler(sp, tSample, v, 3u);
            np.t = Vec3f(v[0], v[1], v[2]);
            if (touchedMask != nullptr) (*touchedMask)[static_cast<size_t>(ch.nodeIdx)] |= 1u;
        } else if (ch.path == AnimPathType::kScale) {
            float v[3] = {np.s.x, np.s.y, np.s.z};
            SampleAnimSampler(sp, tSample, v, 3u);
            np.s = Vec3f(v[0], v[1], v[2]);
            if (touchedMask != nullptr) (*touchedMask)[static_cast<size_t>(ch.nodeIdx)] |= 4u;
        } else if (ch.path == AnimPathType::kRotation) {
            SampleAnimRotation(sp, tSample, np.r);
            if (touchedMask != nullptr) (*touchedMask)[static_cast<size_t>(ch.nodeIdx)] |= 2u;
        } else if (ch.path == AnimPathType::kWeights && !np.weights.empty()) {
            SampleAnimSampler(sp, tSample, np.weights.data(),
                              static_cast<uint32_t>(np.weights.size()));
            if (touchedMask != nullptr) (*touchedMask)[static_cast<size_t>(ch.nodeIdx)] |= 8u;
        }
    }
}

uint32_t ExpectedPropComponents(AnimPropertyTarget target) {
    switch (target) {
    case AnimPropertyTarget::kLightColor:
    case AnimPropertyTarget::kMaterialEmissive:
        return 3u;
    case AnimPropertyTarget::kMaterialBaseColor:
        return 4u;
    case AnimPropertyTarget::kNone:
        return 0u;
    default:
        return 1u;
    }
}

uint64_t MakePropKey(AnimPropertyTarget target, uint32_t targetIndex) {
    return (static_cast<uint64_t>(static_cast<uint8_t>(target)) << 32u) |
           static_cast<uint64_t>(targetIndex);
}

struct PropBlendAccum {
    AnimPropertyTarget target = AnimPropertyTarget::kNone;
    uint32_t targetIndex = 0u;
    uint32_t comps = 0u;
    float baseVals[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    float baseWeightSum = 0.0f;
    float addVals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool hasBase = false;
    bool hasAdd = false;
};

void RemapPropertyChannel(AnimPropertyChannel* pc, uint32_t camOffset, uint32_t punctualOffset,
                          uint32_t matOffset) {
    switch (pc->target) {
    case AnimPropertyTarget::kLightIntensity:
    case AnimPropertyTarget::kLightColor:
    case AnimPropertyTarget::kLightRange:
    case AnimPropertyTarget::kLightSpotInnerCone:
    case AnimPropertyTarget::kLightSpotOuterCone:
        pc->targetIndex += punctualOffset;
        break;
    case AnimPropertyTarget::kCameraFovY:
    case AnimPropertyTarget::kCameraFocalDistance:
    case AnimPropertyTarget::kCameraApertureRadius:
    case AnimPropertyTarget::kCameraAspect:
        pc->targetIndex += camOffset;
        break;
    case AnimPropertyTarget::kMaterialBaseColor:
    case AnimPropertyTarget::kMaterialRoughness:
    case AnimPropertyTarget::kMaterialMetallic:
    case AnimPropertyTarget::kMaterialEmissive:
    case AnimPropertyTarget::kMaterialOpacity:
    case AnimPropertyTarget::kMaterialIor:
        pc->targetIndex += matOffset;
        break;
    case AnimPropertyTarget::kNone:
    default:
        break;
    }
}

Normal3f TransformNormalCofactor3x4(const float m[12], const Normal3f& n) {
    const float c00 = m[5] * m[10] - m[6] * m[9];
    const float c01 = m[6] * m[8] - m[4] * m[10];
    const float c02 = m[4] * m[9] - m[5] * m[8];

    const float c10 = m[2] * m[9] - m[1] * m[10];
    const float c11 = m[0] * m[10] - m[2] * m[8];
    const float c12 = m[1] * m[8] - m[0] * m[9];

    const float c20 = m[1] * m[6] - m[2] * m[5];
    const float c21 = m[2] * m[4] - m[0] * m[6];
    const float c22 = m[0] * m[5] - m[1] * m[4];

    const float det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    const float sign = (det < 0.0f) ? -1.0f : 1.0f;

    Vec3f res((c00 * n.x + c01 * n.y + c02 * n.z) * sign,
              (c10 * n.x + c11 * n.y + c12 * n.z) * sign,
              (c20 * n.x + c21 * n.y + c22 * n.z) * sign);
    const float l2 = LengthSquared(res);
    if (l2 > 1e-18f) {
        return res / std::sqrt(l2);
    }
    return n;
}

Vec4f OrthogonalizeTangent(const Vec3f& tIn, const Normal3f& nUnit, float wSign) {
    Vec3f tProj = tIn - Vec3f(nUnit.x, nUnit.y, nUnit.z) * Dot(nUnit, tIn);
    float l2 = LengthSquared(tProj);
    if (l2 > 1e-12f) {
        tProj = tProj / std::sqrt(l2);
    } else {
        Vec3f fallback =
            (std::fabs(nUnit.x) < 0.9f) ? Vec3f(1.0f, 0.0f, 0.0f) : Vec3f(0.0f, 1.0f, 0.0f);
        tProj = Normalize(Cross(fallback, Vec3f(nUnit.x, nUnit.y, nUnit.z)));
    }
    return Vec4f(tProj.x, tProj.y, tProj.z, (wSign < 0.0f) ? -1.0f : 1.0f);
}

struct CpuJointDualQuat {
    float qr[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    float qd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    Vec3f scale{1.0f, 1.0f, 1.0f};
    bool hasScale = false;
};

CpuJointDualQuat BuildJointDualQuat(const Mat4f& jm) {
    GpuDecomposedTransform d = DecomposeAffine3x4ToSRT(jm.m.data(), 0.0f);
    CpuJointDualQuat dq{};
    dq.qr[0] = d.qx;
    dq.qr[1] = d.qy;
    dq.qr[2] = d.qz;
    dq.qr[3] = d.qw;
    NormalizeQuat(dq.qr);

    const float tx = d.tx;
    const float ty = d.ty;
    const float tz = d.tz;
    const float rx = dq.qr[0];
    const float ry = dq.qr[1];
    const float rz = dq.qr[2];
    const float rw = dq.qr[3];

    dq.qd[0] = 0.5f * (tx * rw + ty * rz - tz * ry);
    dq.qd[1] = 0.5f * (-tx * rz + ty * rw + tz * rx);
    dq.qd[2] = 0.5f * (tx * ry - ty * rx + tz * rw);
    dq.qd[3] = 0.5f * (-tx * rx - ty * ry - tz * rz);

    dq.scale = Vec3f(d.sx, d.sy, d.sz);
    dq.hasScale = (std::fabs(d.sx - 1.0f) > 1e-4f || std::fabs(d.sy - 1.0f) > 1e-4f ||
                   std::fabs(d.sz - 1.0f) > 1e-4f);
    return dq;
}

} // namespace

void AppendSceneAnimation(SceneAnimationData* dst, const SceneAnimationData& src,
                          uint32_t instOffset, uint32_t triOffset, uint32_t camOffset,
                          uint32_t punctualOffset, uint32_t matOffset) {
    if (dst == nullptr || src.Empty()) return;

    const int32_t nodeOffset = static_cast<int32_t>(dst->nodes.size());
    const int32_t skinOffset = static_cast<int32_t>(dst->skins.size());
    const int32_t instOffSigned = static_cast<int32_t>(instOffset);
    const int32_t camOffSigned = static_cast<int32_t>(camOffset);
    const int32_t punctOffSigned = static_cast<int32_t>(punctualOffset);

    dst->nodes.reserve(dst->nodes.size() + src.nodes.size());
    for (AnimNode node : src.nodes) {
        if (node.parentIdx >= 0) {
            node.parentIdx += nodeOffset;
        }
        if (node.skinIdx >= 0) {
            node.skinIdx += skinOffset;
        }
        for (int32_t& idx : node.instanceIndices) {
            if (idx >= 0) idx += instOffSigned;
        }
        for (int32_t& idx : node.cameraIndices) {
            if (idx >= 0) idx += camOffSigned;
        }
        for (int32_t& idx : node.punctualLightIndices) {
            if (idx >= 0) idx += punctOffSigned;
        }
        dst->nodes.push_back(std::move(node));
    }

    dst->skins.reserve(dst->skins.size() + src.skins.size());
    for (AnimSkin skin : src.skins) {
        for (int32_t& j : skin.jointNodes) {
            if (j >= 0) j += nodeOffset;
        }
        dst->skins.push_back(std::move(skin));
    }

    dst->deformBindings.reserve(dst->deformBindings.size() + src.deformBindings.size());
    for (DeformableMeshBinding dm : src.deformBindings) {
        if (dm.nodeIdx >= 0) {
            dm.nodeIdx += nodeOffset;
        }
        dm.triStart += triOffset;
        dst->deformBindings.push_back(std::move(dm));
    }

    if (!src.lightBases.empty()) {
        if (dst->lightBases.size() < punctualOffset) {
            dst->lightBases.resize(punctualOffset);
        }
        dst->lightBases.insert(dst->lightBases.end(), src.lightBases.begin(), src.lightBases.end());
    }

    const bool dstHadClips = !dst->clips.empty();
    const uint32_t prevDstClipCount = static_cast<uint32_t>(dst->clips.size());
    if (!src.clips.empty()) {
        auto copyClipWithOffsets = [&](const AnimClip& inClip) {
            AnimClip outClip = inClip;
            for (AnimChannel& ch : outClip.channels) {
                if (ch.nodeIdx >= 0) {
                    ch.nodeIdx += nodeOffset;
                }
            }
            for (AnimPropertyChannel& pc : outClip.propertyChannels) {
                RemapPropertyChannel(&pc, camOffset, punctualOffset, matOffset);
            }
            return outClip;
        };

        if (dst->clips.empty()) {
            dst->clips.reserve(src.clips.size());
            for (const AnimClip& c : src.clips) {
                dst->clips.push_back(copyClipWithOffsets(c));
            }
        } else {
            AnimClip& dstClip0 = dst->clips[0];
            const AnimClip& srcClip0 = src.clips[0];
            const uint32_t samplerOffset = static_cast<uint32_t>(dstClip0.samplers.size());
            dstClip0.duration = std::max(dstClip0.duration, srcClip0.duration);
            dstClip0.samplers.insert(dstClip0.samplers.end(), srcClip0.samplers.begin(),
                                     srcClip0.samplers.end());
            dstClip0.channels.reserve(dstClip0.channels.size() + srcClip0.channels.size());
            for (AnimChannel ch : srcClip0.channels) {
                if (ch.nodeIdx >= 0) {
                    ch.nodeIdx += nodeOffset;
                }
                ch.samplerIdx += samplerOffset;
                dstClip0.channels.push_back(ch);
            }
            dstClip0.propertyChannels.reserve(dstClip0.propertyChannels.size() +
                                              srcClip0.propertyChannels.size());
            for (AnimPropertyChannel pc : srcClip0.propertyChannels) {
                RemapPropertyChannel(&pc, camOffset, punctualOffset, matOffset);
                pc.samplerIdx += samplerOffset;
                dstClip0.propertyChannels.push_back(pc);
            }
            for (size_t ci = 1u; ci < src.clips.size(); ++ci) {
                dst->clips.push_back(copyClipWithOffsets(src.clips[ci]));
            }
        }
    }

    if (!src.blendLayers.empty()) {
        dst->blendLayers.reserve(dst->blendLayers.size() + src.blendLayers.size());
        for (AnimClipBlendLayer bl : src.blendLayers) {
            if (dstHadClips && bl.clipIdx > 0u) {
                bl.clipIdx = prevDstClipCount + (bl.clipIdx - 1u);
            }
            dst->blendLayers.push_back(bl);
        }
    }
}

EvaluatedAnimFrame EvaluateSceneAnimationNodesAndUniforms(SceneData* scene, float timeSec) {
    EvaluatedAnimFrame frame;
    if (scene == nullptr || scene->animation.Empty()) return frame;
    SceneAnimationData& anim = scene->animation;
    const size_t nodeCount = anim.nodes.size();

    std::vector<AnimClipBlendLayer> baseLayers;
    std::vector<AnimClipBlendLayer> addLayers;
    if (!anim.blendLayers.empty()) {
        for (const AnimClipBlendLayer& layer : anim.blendLayers) {
            if (layer.clipIdx >= anim.clips.size()) continue;
            if (layer.additive) {
                if (std::fabs(layer.weight) > 1e-6f) addLayers.push_back(layer);
            } else {
                if (layer.weight > 1e-6f) baseLayers.push_back(layer);
            }
        }
    } else if (!anim.clips.empty()) {
        uint32_t idx = std::min(anim.activeClipIdx, static_cast<uint32_t>(anim.clips.size() - 1u));
        AnimClipBlendLayer single{};
        single.clipIdx = idx;
        single.weight = 1.0f;
        single.timeOffset = 0.0f;
        single.speed = 1.0f;
        single.additive = false;
        baseLayers.push_back(single);
    }

    std::vector<NodePose> restPoses(nodeCount);
    for (size_t i = 0; i < nodeCount; ++i) {
        restPoses[i].t = anim.nodes[i].baseT;
        std::memcpy(restPoses[i].r, anim.nodes[i].baseR, sizeof(restPoses[i].r));
        NormalizeQuat(restPoses[i].r);
        restPoses[i].s = anim.nodes[i].baseS;
        restPoses[i].weights = anim.nodes[i].baseMorphWeights;
    }

    std::vector<NodePose> poses = restPoses;
    if (nodeCount > 0u) {
        if (baseLayers.size() == 1u) {
            const AnimClipBlendLayer& l = baseLayers[0];
            const AnimClip& clip = anim.clips[l.clipIdx];
            const float tSample =
                WrapAnimTime(timeSec * l.speed + l.timeOffset, clip.duration, anim.wrapMode);
            SampleClipIntoPoses(clip, tSample, &poses);
        } else if (baseLayers.size() > 1u) {
            float weightSum = 0.0f;
            for (const AnimClipBlendLayer& l : baseLayers) {
                weightSum += l.weight;
            }
            const float invW = (weightSum > 1e-6f) ? (1.0f / weightSum) : 1.0f;

            std::vector<std::vector<NodePose>> layerPoses(baseLayers.size(), restPoses);
            for (size_t li = 0; li < baseLayers.size(); ++li) {
                const AnimClipBlendLayer& l = baseLayers[li];
                const AnimClip& clip = anim.clips[l.clipIdx];
                const float tSample =
                    WrapAnimTime(timeSec * l.speed + l.timeOffset, clip.duration, anim.wrapMode);
                SampleClipIntoPoses(clip, tSample, &layerPoses[li]);
            }

            for (size_t ni = 0; ni < nodeCount; ++ni) {
                Vec3f tAcc(0.0f);
                Vec3f sAcc(0.0f);
                float rAcc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                std::vector<float> wAcc(restPoses[ni].weights.size(), 0.0f);

                if (baseLayers.size() == 2u) {
                    const float w0 = baseLayers[0].weight * invW;
                    const float w1 = baseLayers[1].weight * invW;
                    tAcc = layerPoses[0][ni].t * w0 + layerPoses[1][ni].t * w1;
                    sAcc = layerPoses[0][ni].s * w0 + layerPoses[1][ni].s * w1;
                    SlerpQuat(layerPoses[0][ni].r, layerPoses[1][ni].r, w1, rAcc);
                    for (size_t mi = 0; mi < wAcc.size(); ++mi) {
                        wAcc[mi] =
                            layerPoses[0][ni].weights[mi] * w0 + layerPoses[1][ni].weights[mi] * w1;
                    }
                } else {
                    const float* qRef = layerPoses[0][ni].r;
                    for (size_t li = 0; li < baseLayers.size(); ++li) {
                        const float wn = baseLayers[li].weight * invW;
                        const NodePose& lp = layerPoses[li][ni];
                        tAcc += lp.t * wn;
                        sAcc += lp.s * wn;
                        float dot = qRef[0] * lp.r[0] + qRef[1] * lp.r[1] + qRef[2] * lp.r[2] +
                                    qRef[3] * lp.r[3];
                        float sgn = (dot < 0.0f) ? -1.0f : 1.0f;
                        for (int k = 0; k < 4; ++k) {
                            rAcc[k] += (wn * sgn) * lp.r[k];
                        }
                        for (size_t mi = 0; mi < wAcc.size(); ++mi) {
                            wAcc[mi] += lp.weights[mi] * wn;
                        }
                    }
                    NormalizeQuat(rAcc);
                }
                poses[ni].t = tAcc;
                poses[ni].s = sAcc;
                std::memcpy(poses[ni].r, rAcc, sizeof(rAcc));
                poses[ni].weights = std::move(wAcc);
            }
        }

        for (const AnimClipBlendLayer& al : addLayers) {
            const AnimClip& clip = anim.clips[al.clipIdx];
            const float tSample =
                WrapAnimTime(timeSec * al.speed + al.timeOffset, clip.duration, anim.wrapMode);
            std::vector<NodePose> aPoses = restPoses;
            std::vector<uint8_t> touched(nodeCount, 0u);
            SampleClipIntoPoses(clip, tSample, &aPoses, &touched);
            for (size_t ni = 0; ni < nodeCount; ++ni) {
                if (touched[ni] == 0u) continue;
                if ((touched[ni] & 1u) != 0u) {
                    poses[ni].t += (aPoses[ni].t - restPoses[ni].t) * al.weight;
                }
                if ((touched[ni] & 4u) != 0u) {
                    poses[ni].s += (aPoses[ni].s - restPoses[ni].s) * al.weight;
                }
                if ((touched[ni] & 2u) != 0u) {
                    float restConj[4] = {-restPoses[ni].r[0], -restPoses[ni].r[1],
                                         -restPoses[ni].r[2], restPoses[ni].r[3]};
                    float qDelta[4];
                    MulQuat(aPoses[ni].r, restConj, qDelta);
                    NormalizeQuat(qDelta);
                    float qIdent[4] = {0.0f, 0.0f, 0.0f, 1.0f};
                    float qScaled[4];
                    SlerpQuat(qIdent, qDelta, Clamp(al.weight, 0.0f, 1.0f), qScaled);
                    float qOut[4];
                    MulQuat(qScaled, poses[ni].r, qOut);
                    NormalizeQuat(qOut);
                    std::memcpy(poses[ni].r, qOut, sizeof(qOut));
                }
                if ((touched[ni] & 8u) != 0u) {
                    for (size_t mi = 0; mi < poses[ni].weights.size(); ++mi) {
                        poses[ni].weights[mi] +=
                            (aPoses[ni].weights[mi] - restPoses[ni].weights[mi]) * al.weight;
                    }
                }
            }
        }
    }

    enum class VisitState : uint8_t { kUnvisited = 0u, kVisiting = 1u, kDone = 2u };
    std::vector<Mat4f> localMats(nodeCount);
    std::vector<Mat4f> worldMats(nodeCount, Mat4f::Identity());
    std::vector<VisitState> visitState(nodeCount, VisitState::kUnvisited);
    for (size_t i = 0; i < nodeCount; ++i) {
        localMats[i] = Mat4f::FromTRS(poses[i].t, poses[i].r, poses[i].s);
    }
    auto computeWorld = [&](auto& self, size_t idx) -> Mat4f {
        if (idx >= nodeCount) return Mat4f::Identity();
        if (visitState[idx] == VisitState::kDone) return worldMats[idx];
        if (visitState[idx] == VisitState::kVisiting) {
            return Mat4f::Identity();
        }
        visitState[idx] = VisitState::kVisiting;
        const int32_t p = anim.nodes[idx].parentIdx;
        if (p >= 0 && static_cast<size_t>(p) < nodeCount && static_cast<size_t>(p) != idx) {
            worldMats[idx] = self(self, static_cast<size_t>(p)) * localMats[idx];
        } else {
            worldMats[idx] = localMats[idx];
        }
        visitState[idx] = VisitState::kDone;
        return worldMats[idx];
    };
    for (size_t i = 0; i < nodeCount; ++i) {
        computeWorld(computeWorld, i);
    }

    for (size_t i = 0; i < nodeCount; ++i) {
        const AnimNode& node = anim.nodes[i];
        for (int32_t instIdx : node.instanceIndices) {
            if (instIdx >= 0 && static_cast<size_t>(instIdx) < scene->instances.size()) {
                scene->instances[static_cast<size_t>(instIdx)].objToWorld = worldMats[i];
                frame.dirty.instancesDirty = true;
            }
        }
        for (int32_t camIdx : node.cameraIndices) {
            if (camIdx >= 0 && static_cast<size_t>(camIdx) < scene->cameras.size()) {
                Point3f pos = worldMats[i].TransformPoint(Point3f(0.0f, 0.0f, 0.0f));
                Vec3f fwdRaw = worldMats[i].TransformVector(Vec3f(0.0f, 0.0f, -1.0f));
                Vec3f upRaw = worldMats[i].TransformVector(Vec3f(0.0f, 1.0f, 0.0f));
                Vec3f fwd =
                    (LengthSquared(fwdRaw) > 1e-12f) ? Normalize(fwdRaw) : Vec3f(0.0f, 0.0f, -1.0f);
                Vec3f up =
                    (LengthSquared(upRaw) > 1e-12f) ? Normalize(upRaw) : Vec3f(0.0f, 1.0f, 0.0f);
                CameraParams& cp = scene->cameras[static_cast<size_t>(camIdx)].params;
                cp.position = pos;
                cp.lookAt = pos + fwd;
                cp.up = up;
                if (camIdx == 0) {
                    scene->defaultCamera.position = pos;
                    scene->defaultCamera.lookAt = pos + fwd;
                    scene->defaultCamera.up = up;
                }
                frame.dirty.cameraDirty = true;
            }
        }
        for (int32_t lightIdx : node.punctualLightIndices) {
            if (lightIdx >= 0 && static_cast<size_t>(lightIdx) < scene->punctualLights.size()) {
                GpuPunctualLight& pl = scene->punctualLights[static_cast<size_t>(lightIdx)];
                pl.position = worldMats[i].TransformPoint(Point3f(0.0f, 0.0f, 0.0f));
                Vec3f dirRaw = worldMats[i].TransformVector(Vec3f(0.0f, 0.0f, -1.0f));
                pl.direction =
                    (LengthSquared(dirRaw) > 1e-12f) ? Normalize(dirRaw) : Vec3f(0.0f, -1.0f, 0.0f);
                Vec3f euRaw = worldMats[i].TransformVector(Vec3f(1.0f, 0.0f, 0.0f));
                pl.edgeU =
                    (LengthSquared(euRaw) > 1e-12f) ? Normalize(euRaw) : Vec3f(1.0f, 0.0f, 0.0f);
                frame.dirty.lightsDirty = true;
            }
        }
    }

    std::unordered_map<uint64_t, PropBlendAccum> propMap;
    auto accumulatePropChannels = [&](const AnimClipBlendLayer& layer, bool isAdd) {
        const AnimClip& clip = anim.clips[layer.clipIdx];
        if (clip.propertyChannels.empty()) return;
        const float tSample =
            WrapAnimTime(timeSec * layer.speed + layer.timeOffset, clip.duration, anim.wrapMode);
        for (const AnimPropertyChannel& pc : clip.propertyChannels) {
            if (pc.target == AnimPropertyTarget::kNone || pc.samplerIdx >= clip.samplers.size()) {
                continue;
            }
            const AnimSampler& sp = clip.samplers[pc.samplerIdx];
            const uint32_t maxC = ExpectedPropComponents(pc.target);
            if (maxC == 0u || sp.components == 0u) continue;
            const uint32_t c = std::min(maxC, sp.components);
            float vals[4] = {0.0f, 0.0f, 0.0f, 1.0f};
            SampleAnimSampler(sp, tSample, vals, c);
            uint64_t key = MakePropKey(pc.target, pc.targetIndex);
            PropBlendAccum& acc = propMap[key];
            acc.target = pc.target;
            acc.targetIndex = pc.targetIndex;
            acc.comps = std::max(acc.comps, c);
            if (!isAdd) {
                for (uint32_t k = 0u; k < c; ++k) {
                    acc.baseVals[k] += vals[k] * layer.weight;
                }
                acc.baseWeightSum += layer.weight;
                acc.hasBase = true;
            } else {
                for (uint32_t k = 0u; k < c; ++k) {
                    acc.addVals[k] += vals[k] * layer.weight;
                }
                acc.hasAdd = true;
            }
        }
    };
    for (const AnimClipBlendLayer& l : baseLayers) {
        accumulatePropChannels(l, false);
    }
    for (const AnimClipBlendLayer& l : addLayers) {
        accumulatePropChannels(l, true);
    }

    if (!propMap.empty()) {
        struct LightColorIntEdit {
            bool hasColor = false;
            bool hasIntensity = false;
            Vec3f color{1.0f};
            float intensity = 1.0f;
        };
        std::unordered_map<uint32_t, LightColorIntEdit> lightEdits;

        auto ensureLightBase = [&](uint32_t li) -> const AnimLightBase& {
            if (anim.lightBases.size() <= li) {
                anim.lightBases.resize(static_cast<size_t>(li) + 1u);
            }
            if (!anim.lightBases[li].valid && li < scene->punctualLights.size()) {
                Vec3f ci = scene->punctualLights[li].colorIntensity;
                float mc = MaxComponent(ci);
                if (mc > 1e-6f) {
                    anim.lightBases[li].color = ci / mc;
                    anim.lightBases[li].intensity = mc;
                } else {
                    anim.lightBases[li].color = Vec3f(1.0f, 1.0f, 1.0f);
                    anim.lightBases[li].intensity = 0.0f;
                }
                anim.lightBases[li].valid = true;
            }
            return anim.lightBases[li];
        };

        auto applyCameraEdit = [&](uint32_t ci, auto fn) {
            if (ci < scene->cameras.size()) {
                fn(&scene->cameras[ci].params);
                if (ci == 0u) {
                    fn(&scene->defaultCamera);
                }
                frame.dirty.cameraDirty = true;
            } else if (ci == 0u && scene->cameras.empty()) {
                fn(&scene->defaultCamera);
                frame.dirty.cameraDirty = true;
            }
        };

        for (const auto& kv : propMap) {
            const PropBlendAccum& acc = kv.second;
            float val[4] = {0.0f, 0.0f, 0.0f, 1.0f};
            if (acc.hasBase && acc.baseWeightSum > 1e-6f) {
                const float invW = 1.0f / acc.baseWeightSum;
                for (uint32_t k = 0u; k < acc.comps; ++k) {
                    val[k] = acc.baseVals[k] * invW;
                }
            }
            if (acc.hasAdd) {
                for (uint32_t k = 0u; k < acc.comps; ++k) {
                    val[k] += acc.addVals[k];
                }
            }

            const uint32_t idx = acc.targetIndex;
            switch (acc.target) {
            case AnimPropertyTarget::kLightIntensity:
                if (idx < scene->punctualLights.size()) {
                    ensureLightBase(idx);
                    lightEdits[idx].hasIntensity = true;
                    lightEdits[idx].intensity = std::max(0.0f, val[0]);
                    frame.dirty.lightsDirty = true;
                }
                break;
            case AnimPropertyTarget::kLightColor:
                if (idx < scene->punctualLights.size()) {
                    ensureLightBase(idx);
                    lightEdits[idx].hasColor = true;
                    lightEdits[idx].color = Vec3f(std::max(0.0f, val[0]), std::max(0.0f, val[1]),
                                                  std::max(0.0f, val[2]));
                    frame.dirty.lightsDirty = true;
                }
                break;
            case AnimPropertyTarget::kLightRange:
                if (idx < scene->punctualLights.size()) {
                    scene->punctualLights[idx].range = std::max(0.0f, val[0]);
                    frame.dirty.lightsDirty = true;
                }
                break;
            case AnimPropertyTarget::kLightSpotInnerCone:
                if (idx < scene->punctualLights.size()) {
                    GpuPunctualLight& pl = scene->punctualLights[idx];
                    float cosIn = std::cos(Clamp(val[0], 0.0f, 0.5f * kPi));
                    pl.cosInner = std::max(cosIn, pl.cosOuter + 1e-4f);
                    frame.dirty.lightsDirty = true;
                }
                break;
            case AnimPropertyTarget::kLightSpotOuterCone:
                if (idx < scene->punctualLights.size()) {
                    GpuPunctualLight& pl = scene->punctualLights[idx];
                    pl.cosOuter = std::cos(Clamp(val[0], 0.0f, 0.5f * kPi));
                    if (pl.cosInner < pl.cosOuter + 1e-4f) {
                        pl.cosInner = pl.cosOuter + 1e-4f;
                    }
                    frame.dirty.lightsDirty = true;
                }
                break;
            case AnimPropertyTarget::kCameraFovY: {
                const float deg = Clamp(val[0] * (180.0f / kPi), 0.5f, 179.0f);
                applyCameraEdit(idx, [deg](CameraParams* cp) { cp->vfovDeg = deg; });
                break;
            }
            case AnimPropertyTarget::kCameraFocalDistance: {
                const float fd = std::max(1e-4f, val[0]);
                applyCameraEdit(idx, [fd](CameraParams* cp) { cp->focalDistance = fd; });
                break;
            }
            case AnimPropertyTarget::kCameraApertureRadius: {
                const float lr = std::max(0.0f, val[0]);
                applyCameraEdit(idx, [lr](CameraParams* cp) { cp->lensRadius = lr; });
                break;
            }
            case AnimPropertyTarget::kCameraAspect: {
                const float asp = std::max(1e-3f, val[0]);
                applyCameraEdit(idx, [asp](CameraParams* cp) {
                    cp->screenWindow[0] = -asp;
                    cp->screenWindow[1] = asp;
                    cp->screenWindow[2] = -1.0f;
                    cp->screenWindow[3] = 1.0f;
                    cp->hasScreenWindow = true;
                });
                break;
            }
            case AnimPropertyTarget::kMaterialBaseColor:
                if (idx < scene->materials.size()) {
                    scene->materials[idx].albedo = Vec3f(
                        std::max(0.0f, val[0]), std::max(0.0f, val[1]), std::max(0.0f, val[2]));
                    if (acc.comps >= 4u) {
                        scene->materials[idx].opacity = Clamp(val[3], 0.0f, 1.0f);
                    }
                    frame.dirty.materialsDirty = true;
                }
                break;
            case AnimPropertyTarget::kMaterialRoughness:
                if (idx < scene->materials.size()) {
                    float r = Clamp(val[0], 0.02f, 1.0f);
                    scene->materials[idx].roughness = r;
                    scene->materials[idx].roughnessV = r;
                    frame.dirty.materialsDirty = true;
                }
                break;
            case AnimPropertyTarget::kMaterialMetallic:
                if (idx < scene->materials.size()) {
                    scene->materials[idx].metallic = Clamp(val[0], 0.0f, 1.0f);
                    frame.dirty.materialsDirty = true;
                }
                break;
            case AnimPropertyTarget::kMaterialEmissive:
                if (idx < scene->materials.size()) {
                    GpuMaterialExt defExt{};
                    InitDefaultMaterialExt(&defExt);
                    if (scene->materialExt.size() < scene->materials.size()) {
                        scene->materialExt.resize(scene->materials.size(), defExt);
                    }
                    const float prevLum = Luminance(scene->materialExt[idx].emissionColor *
                                                    scene->materialExt[idx].emissionScale);
                    Vec3f em(std::max(0.0f, val[0]), std::max(0.0f, val[1]),
                             std::max(0.0f, val[2]));
                    scene->materialExt[idx].emissionColor = em;
                    scene->materials[idx].flags |= kMatFlagHasExt;
                    const Vec3f scaledEm = em * scene->materialExt[idx].emissionScale;
                    const float emLum = Luminance(scaledEm);
                    bool needAreaLightRefresh = false;
                    for (size_t ti = 0; ti < scene->mesh.shading.size(); ++ti) {
                        const TriShading& ts = scene->mesh.shading[ti];
                        if (ts.matId != idx) continue;
                        if (ts.lightId >= 0 &&
                            static_cast<size_t>(ts.lightId) < scene->areaLights.size()) {
                            GpuAreaLight& al = scene->areaLights[static_cast<size_t>(ts.lightId)];
                            al.radiance = scaledEm;
                            al.power = (al.IsDoubleSided() ? 2.0f : 1.0f) * kPi * al.area * emLum;
                        } else if (prevLum <= 1e-6f && emLum > 0.0f) {
                            needAreaLightRefresh = true;
                        }
                    }
                    if (needAreaLightRefresh) {
                        RefreshSceneAreaLights(scene);
                    }
                    frame.dirty.materialsDirty = true;
                    frame.dirty.lightsDirty = true;
                }
                break;
            case AnimPropertyTarget::kMaterialOpacity:
                if (idx < scene->materials.size()) {
                    scene->materials[idx].opacity = Clamp(val[0], 0.0f, 1.0f);
                    frame.dirty.materialsDirty = true;
                }
                break;
            case AnimPropertyTarget::kMaterialIor:
                if (idx < scene->materials.size()) {
                    scene->materials[idx].eta = std::max(1.0f, val[0]);
                    frame.dirty.materialsDirty = true;
                }
                break;
            case AnimPropertyTarget::kNone:
            default:
                break;
            }
        }

        for (const auto& kv : lightEdits) {
            const uint32_t li = kv.first;
            const LightColorIntEdit& edit = kv.second;
            const AnimLightBase& base = ensureLightBase(li);
            Vec3f c = edit.hasColor ? edit.color : base.color;
            float inten = edit.hasIntensity ? edit.intensity : base.intensity;
            scene->punctualLights[li].colorIntensity = c * inten;
        }
    }

    if (!anim.deformBindings.empty()) {
        frame.dirty.deformDirty = true;
        frame.deformBindings.resize(anim.deformBindings.size());
        for (size_t bi = 0; bi < anim.deformBindings.size(); ++bi) {
            const DeformableMeshBinding& dm = anim.deformBindings[bi];
            EvaluatedDeformBinding& eval = frame.deformBindings[bi];
            eval.nodeWorld = (dm.nodeIdx >= 0 && static_cast<size_t>(dm.nodeIdx) < nodeCount)
                                 ? worldMats[static_cast<size_t>(dm.nodeIdx)]
                                 : Mat4f::Identity();
            eval.nodeWorldInv = eval.nodeWorld.Inverse();

            const int32_t skinIdx = (dm.nodeIdx >= 0 && static_cast<size_t>(dm.nodeIdx) < nodeCount)
                                        ? anim.nodes[static_cast<size_t>(dm.nodeIdx)].skinIdx
                                        : -1;
            if (skinIdx >= 0 && static_cast<size_t>(skinIdx) < anim.skins.size()) {
                const AnimSkin& sk = anim.skins[static_cast<size_t>(skinIdx)];
                eval.jointMats.resize(sk.jointNodes.size(), Mat4f::Identity());
                for (size_t j = 0; j < sk.jointNodes.size(); ++j) {
                    const int32_t jn = sk.jointNodes[j];
                    const Mat4f jWorld = (jn >= 0 && static_cast<size_t>(jn) < nodeCount)
                                             ? worldMats[static_cast<size_t>(jn)]
                                             : Mat4f::Identity();
                    const Mat4f ibm = (j < sk.inverseBindMatrices.size())
                                          ? sk.inverseBindMatrices[j]
                                          : Mat4f::Identity();
                    eval.jointMats[j] = jWorld * ibm;
                }
            }
            if (dm.nodeIdx >= 0 && static_cast<size_t>(dm.nodeIdx) < nodeCount) {
                eval.morphWeights = poses[static_cast<size_t>(dm.nodeIdx)].weights;
            }
        }
    }

    return frame;
}

AnimEvalDirtyFlags EvaluateSceneAnimation(SceneData* scene, float timeSec) {
    EvaluatedAnimFrame frame = EvaluateSceneAnimationNodesAndUniforms(scene, timeSec);
    if (scene == nullptr || scene->animation.deformBindings.empty()) {
        return frame.dirty;
    }

    const SceneAnimationData& anim = scene->animation;
    const bool useDqs = (anim.skinningMode == SkinningMode::kDualQuaternion);

    for (size_t bi = 0; bi < anim.deformBindings.size(); ++bi) {
        const DeformableMeshBinding& dm = anim.deformBindings[bi];
        const EvaluatedDeformBinding& eval = frame.deformBindings[bi];
        if (dm.triCount == 0u || dm.restVerts.empty() ||
            dm.triStart + dm.triCount > static_cast<uint32_t>(scene->mesh.geom.size()) ||
            dm.triStart + dm.triCount > static_cast<uint32_t>(scene->mesh.shading.size()) ||
            dm.triVertIndices.size() < static_cast<size_t>(dm.triCount) * 3u) {
            continue;
        }

        const Mat4f& nodeWorld = eval.nodeWorld;
        const Mat4f& nodeWorldInv = eval.nodeWorldInv;
        const std::vector<Mat4f>& jointMats = eval.jointMats;
        const std::vector<float>& mWeights = eval.morphWeights;

        std::vector<CpuJointDualQuat> jointDqs;
        if (useDqs && !jointMats.empty()) {
            jointDqs.resize(jointMats.size());
            for (size_t j = 0; j < jointMats.size(); ++j) {
                jointDqs[j] = BuildJointDualQuat(jointMats[j]);
            }
        }

        const size_t vertCount = dm.restVerts.size();
        std::vector<Point3f> outPos(vertCount);
        std::vector<Normal3f> outNorm(vertCount);
        std::vector<Vec4f> outTan(vertCount);

        for (size_t vi = 0; vi < vertCount; ++vi) {
            const DeformableVertex& rv = dm.restVerts[vi];
            Point3f p = rv.basePos;
            Vec3f nVec(rv.baseNormal.x, rv.baseNormal.y, rv.baseNormal.z);
            Vec3f tVec(rv.baseTangent.x, rv.baseTangent.y, rv.baseTangent.z);
            const float tSign = (rv.baseTangent.w < 0.0f) ? -1.0f : 1.0f;

            for (size_t mt = 0; mt < dm.morphTargets.size() && mt < mWeights.size(); ++mt) {
                const float mw = mWeights[mt];
                if (std::fabs(mw) > 1e-6f) {
                    const MorphTargetData& mtd = dm.morphTargets[mt];
                    if (vi < mtd.posDeltas.size()) p += mtd.posDeltas[vi] * mw;
                    if (vi < mtd.normalDeltas.size()) nVec += mtd.normalDeltas[vi] * mw;
                    if (vi < mtd.tangentDeltas.size()) tVec += mtd.tangentDeltas[vi] * mw;
                }
            }
            const float nl2 = LengthSquared(nVec);
            Normal3f n = (nl2 > 1e-12f) ? (nVec / std::sqrt(nl2)) : rv.baseNormal;

            Point3f pOut;
            Normal3f nOut;
            Vec4f tOut;

            if (!jointMats.empty()) {
                if (useDqs) {
                    int domK = -1;
                    float domW = 0.0f;
                    for (int k = 0; k < 8; ++k) {
                        if (rv.weights[k] > domW && rv.joints[k] < jointDqs.size()) {
                            domW = rv.weights[k];
                            domK = k;
                        }
                    }
                    if (domK >= 0 && domW > 1e-6f) {
                        const float* qRef = jointDqs[rv.joints[domK]].qr;
                        float bR[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        float bD[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        Vec3f bS(0.0f);
                        float wSum = 0.0f;
                        bool anyScale = false;
                        for (int k = 0; k < 8; ++k) {
                            const float w = rv.weights[k];
                            if (w <= 0.0f || rv.joints[k] >= jointDqs.size()) continue;
                            const CpuJointDualQuat& jdq = jointDqs[rv.joints[k]];
                            const float dot = qRef[0] * jdq.qr[0] + qRef[1] * jdq.qr[1] +
                                              qRef[2] * jdq.qr[2] + qRef[3] * jdq.qr[3];
                            const float sgn = (dot < 0.0f) ? -1.0f : 1.0f;
                            const float sw = w * sgn;
                            for (int c = 0; c < 4; ++c) {
                                bR[c] += sw * jdq.qr[c];
                                bD[c] += sw * jdq.qd[c];
                            }
                            bS += jdq.scale * w;
                            if (jdq.hasScale) anyScale = true;
                            wSum += w;
                        }
                        if (wSum > 1e-6f) {
                            const float normR = std::sqrt(bR[0] * bR[0] + bR[1] * bR[1] +
                                                          bR[2] * bR[2] + bR[3] * bR[3]);
                            float invR = (normR > 1e-12f) ? (1.0f / normR) : 1.0f;
                            Quaternion qR{bR[0] * invR, bR[1] * invR, bR[2] * invR, bR[3] * invR};
                            if (normR <= 1e-12f) qR = Quaternion::Identity();
                            float qD[4] = {bD[0] * invR, bD[1] * invR, bD[2] * invR, bD[3] * invR};
                            const float dotRD =
                                qR.x * qD[0] + qR.y * qD[1] + qR.z * qD[2] + qR.w * qD[3];
                            qD[0] -= qR.x * dotRD;
                            qD[1] -= qR.y * dotRD;
                            qD[2] -= qR.z * dotRD;
                            qD[3] -= qR.w * dotRD;

                            const Vec3f sc = bS / wSum;
                            const Vec3f pScaled = anyScale
                                                      ? Vec3f(p.x * sc.x, p.y * sc.y, p.z * sc.z)
                                                      : Vec3f(p.x, p.y, p.z);
                            const Vec3f tr(
                                2.0f * (-qD[3] * qR.x + qD[0] * qR.w - qD[1] * qR.z + qD[2] * qR.y),
                                2.0f * (-qD[3] * qR.y + qD[0] * qR.z + qD[1] * qR.w - qD[2] * qR.x),
                                2.0f *
                                    (-qD[3] * qR.z - qD[0] * qR.y + qD[1] * qR.x + qD[2] * qR.w));
                            const Vec3f pRot = qR.Rotate(pScaled) + tr;
                            pOut = Point3f(pRot.x, pRot.y, pRot.z);

                            Vec3f nScaled(n.x, n.y, n.z);
                            if (anyScale) {
                                float ix = (std::fabs(sc.x) > 1e-6f) ? (1.0f / sc.x) : 1.0f;
                                float iy = (std::fabs(sc.y) > 1e-6f) ? (1.0f / sc.y) : 1.0f;
                                float iz = (std::fabs(sc.z) > 1e-6f) ? (1.0f / sc.z) : 1.0f;
                                nScaled = Vec3f(n.x * ix, n.y * iy, n.z * iz);
                            }
                            Vec3f nRot = qR.Rotate(nScaled);
                            float nrl2 = LengthSquared(nRot);
                            nOut = (nrl2 > 1e-12f) ? (nRot / std::sqrt(nrl2)) : n;

                            const Vec3f tScaled =
                                anyScale ? Vec3f(tVec.x * sc.x, tVec.y * sc.y, tVec.z * sc.z)
                                         : tVec;
                            tOut = OrthogonalizeTangent(qR.Rotate(tScaled), nOut, tSign);
                        } else {
                            pOut = nodeWorld.TransformPoint(p);
                            nOut = nodeWorld.TransformNormal(n, nodeWorldInv);
                            tOut =
                                OrthogonalizeTangent(nodeWorld.TransformVector(tVec), nOut, tSign);
                        }
                    } else {
                        pOut = nodeWorld.TransformPoint(p);
                        nOut = nodeWorld.TransformNormal(n, nodeWorldInv);
                        tOut = OrthogonalizeTangent(nodeWorld.TransformVector(tVec), nOut, tSign);
                    }
                } else {
                    float mBlend[12]{};
                    float wSum = 0.0f;
                    for (int k = 0; k < 8; ++k) {
                        const float w = rv.weights[k];
                        if (w <= 0.0f || rv.joints[k] >= jointMats.size()) continue;
                        const Mat4f& jm = jointMats[rv.joints[k]];
                        for (int c = 0; c < 12; ++c) {
                            mBlend[c] += jm.m[static_cast<size_t>(c)] * w;
                        }
                        wSum += w;
                    }
                    if (wSum > 1e-6f) {
                        const float invW = 1.0f / wSum;
                        for (float& c : mBlend) {
                            c *= invW;
                        }
                        pOut = TransformPoint3x4(mBlend, p);
                        nOut = TransformNormalCofactor3x4(mBlend, n);
                        Vec3f tSkinned = TransformVector3x4(mBlend, tVec);
                        tOut = OrthogonalizeTangent(tSkinned, nOut, tSign);
                    } else {
                        pOut = nodeWorld.TransformPoint(p);
                        nOut = nodeWorld.TransformNormal(n, nodeWorldInv);
                        tOut = OrthogonalizeTangent(nodeWorld.TransformVector(tVec), nOut, tSign);
                    }
                }
            } else {
                pOut = nodeWorld.TransformPoint(p);
                nOut = nodeWorld.TransformNormal(n, nodeWorldInv);
                tOut = OrthogonalizeTangent(nodeWorld.TransformVector(tVec), nOut, tSign);
            }

            outPos[vi] = pOut;
            outNorm[vi] = nOut;
            outTan[vi] = tOut;
        }

        const bool hasVertexExtra =
            (dm.triStart + dm.triCount <= static_cast<uint32_t>(scene->mesh.vertexExtra.size()));

        for (uint32_t ti = 0u; ti < dm.triCount; ++ti) {
            const uint32_t gTri = dm.triStart + ti;
            const uint32_t i0 = dm.triVertIndices[static_cast<size_t>(ti) * 3u + 0u];
            const uint32_t i1 = dm.triVertIndices[static_cast<size_t>(ti) * 3u + 1u];
            const uint32_t i2 = dm.triVertIndices[static_cast<size_t>(ti) * 3u + 2u];
            if (i0 >= vertCount || i1 >= vertCount || i2 >= vertCount) continue;

            scene->mesh.geom[gTri].v0 = outPos[i0];
            scene->mesh.geom[gTri].v1 = outPos[i1];
            scene->mesh.geom[gTri].v2 = outPos[i2];
            scene->mesh.shading[gTri].n0 = outNorm[i0];
            scene->mesh.shading[gTri].n1 = outNorm[i1];
            scene->mesh.shading[gTri].n2 = outNorm[i2];
            if (hasVertexExtra) {
                TriVertexExtra& ve = scene->mesh.vertexExtra[gTri];
                ve.tangent0 = outTan[i0];
                ve.tangent1 = outTan[i1];
                ve.tangent2 = outTan[i2];
                ve.extraFlags |= kTriExtraTangents;
            }
            Normal3f nrm;
            float gl = 0.0f;
            if (ComputeTriangleGeomNormal(outPos[i0], outPos[i1], outPos[i2], &nrm, &gl)) {
                scene->mesh.shading[gTri].geomNormal = nrm;
                int32_t lid = scene->mesh.shading[gTri].lightId;
                if (lid >= 0 && static_cast<size_t>(lid) < scene->areaLights.size()) {
                    GpuAreaLight& al = scene->areaLights[static_cast<size_t>(lid)];
                    float oldArea = al.area;
                    float newArea = 0.5f * gl;
                    al.v0 = outPos[i0];
                    al.v1 = outPos[i1];
                    al.v2 = outPos[i2];
                    al.normal = nrm;
                    al.area = newArea;
                    if (oldArea > 1e-15f) {
                        al.power *= (newArea / oldArea);
                    }
                    frame.dirty.lightsDirty = true;
                }
            }
        }
    }

    return frame.dirty;
}

void CaptureSceneAnimationMotion(SceneData* scene, float animTime, float shutterTime,
                                 float shutterOpen, float shutterClose, bool hasShutterOpen,
                                 bool hasShutterClose, uint32_t motionSteps) {
    if (scene == nullptr || scene->animation.Empty()) return;

    float effShutterOpen = hasShutterOpen ? shutterOpen : 0.0f;
    float effShutterClose =
        hasShutterClose ? shutterClose : (shutterTime > 0.0f ? shutterTime : effShutterOpen);
    if (effShutterClose > effShutterOpen) {
        scene->motionTimeStart = effShutterOpen;
        scene->motionTimeEnd = effShutterClose;
        const uint32_t steps = std::max(2u, motionSteps);
        if (steps > 2u) {
            scene->triMotion.clear();
            scene->triNormalMotion.clear();
            scene->instanceEndTransforms.clear();
            const size_t nTris = scene->mesh.geom.size();
            const size_t nInst = scene->instances.size();
            if (nTris > 0u) {
                scene->triKeyVerts.assign(steps, std::vector<Vec3f>(nTris * 3u));
                scene->triKeyNormals.assign(steps, std::vector<Normal3f>(nTris * 3u));
            }
            if (nInst > 0u) {
                scene->instanceKeyTransforms.assign(steps, InstanceTransformsAtKey(nInst));
            }
            for (uint32_t k = 0u; k < steps; ++k) {
                float u = static_cast<float>(k) / static_cast<float>(steps - 1u);
                float sampleT = animTime + Lerp(u, effShutterOpen, effShutterClose);
                EvaluateSceneAnimation(scene, sampleT);
                if (nTris > 0u && scene->mesh.geom.size() == nTris) {
                    for (size_t ti = 0; ti < nTris; ++ti) {
                        scene->triKeyVerts[k][ti * 3u + 0u] = scene->mesh.geom[ti].v0;
                        scene->triKeyVerts[k][ti * 3u + 1u] = scene->mesh.geom[ti].v1;
                        scene->triKeyVerts[k][ti * 3u + 2u] = scene->mesh.geom[ti].v2;
                        if (ti < scene->mesh.shading.size()) {
                            scene->triKeyNormals[k][ti * 3u + 0u] = scene->mesh.shading[ti].n0;
                            scene->triKeyNormals[k][ti * 3u + 1u] = scene->mesh.shading[ti].n1;
                            scene->triKeyNormals[k][ti * 3u + 2u] = scene->mesh.shading[ti].n2;
                        }
                    }
                }
                if (nInst > 0u && scene->instances.size() == nInst) {
                    for (size_t ii = 0; ii < nInst; ++ii) {
                        scene->instanceKeyTransforms[k][ii] = scene->instances[ii].objToWorld;
                    }
                }
            }
            EvaluateSceneAnimation(scene, animTime + effShutterOpen);
        } else {
            scene->triKeyVerts.clear();
            scene->triKeyNormals.clear();
            scene->instanceKeyTransforms.clear();
            EvaluateSceneAnimation(scene, animTime + effShutterClose);
            std::vector<TriGeom> endGeom = scene->mesh.geom;
            std::vector<TriShading> endShading = scene->mesh.shading;
            std::vector<Mat4f> endInst;
            endInst.reserve(scene->instances.size());
            for (const auto& inst : scene->instances) {
                endInst.push_back(inst.objToWorld);
            }

            EvaluateSceneAnimation(scene, animTime + effShutterOpen);
            if (!endGeom.empty() && endGeom.size() == scene->mesh.geom.size()) {
                scene->triMotion.resize(scene->mesh.geom.size());
                scene->triNormalMotion.resize(scene->mesh.geom.size());
                for (size_t ti = 0; ti < scene->mesh.geom.size(); ++ti) {
                    scene->triMotion[ti].dv0 = endGeom[ti].v0 - scene->mesh.geom[ti].v0;
                    scene->triMotion[ti].dv1 = endGeom[ti].v1 - scene->mesh.geom[ti].v1;
                    scene->triMotion[ti].dv2 = endGeom[ti].v2 - scene->mesh.geom[ti].v2;
                    if (ti < endShading.size() && ti < scene->mesh.shading.size()) {
                        scene->triNormalMotion[ti].dn0 =
                            endShading[ti].n0 - scene->mesh.shading[ti].n0;
                        scene->triNormalMotion[ti].dn1 =
                            endShading[ti].n1 - scene->mesh.shading[ti].n1;
                        scene->triNormalMotion[ti].dn2 =
                            endShading[ti].n2 - scene->mesh.shading[ti].n2;
                    }
                }
            }
            scene->instanceEndTransforms = std::move(endInst);
        }
    } else if (animTime != 0.0f || scene->animation.activeClipIdx > 0u ||
               !scene->animation.blendLayers.empty()) {
        EvaluateSceneAnimation(scene, animTime);
    }
}

} // namespace pbrt
