#include "scene/animation.hpp"

#include "scene/scene.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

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

void SampleAnimSampler(const AnimSampler& s, float timeSec, float* outVals, uint32_t maxOut) {
    if (s.times.empty() || s.values.empty() || s.components == 0u) return;
    uint32_t comp = std::min(s.components, maxOut);
    size_t nKeys = s.times.size();
    if (nKeys == 1u || timeSec <= s.times.front()) {
        size_t off = (s.interp == AnimInterpType::kCubicSpline) ? s.components : 0u;
        for (uint32_t c = 0u; c < comp; ++c) {
            if (off + c < s.values.size()) outVals[c] = s.values[off + c];
        }
        return;
    }
    if (timeSec >= s.times.back()) {
        size_t kIdx = nKeys - 1u;
        size_t off = (s.interp == AnimInterpType::kCubicSpline) ? (kIdx * 3u + 1u) * s.components
                                                                : kIdx * s.components;
        for (uint32_t c = 0u; c < comp; ++c) {
            if (off + c < s.values.size()) outVals[c] = s.values[off + c];
        }
        return;
    }

    auto it = std::upper_bound(s.times.begin(), s.times.end(), timeSec);
    size_t i1 = static_cast<size_t>(std::distance(s.times.begin(), it));
    size_t i0 = (i1 > 0u) ? (i1 - 1u) : 0u;
    float dt = std::max(1e-6f, s.times[i1] - s.times[i0]);
    float u = Clamp((timeSec - s.times[i0]) / dt, 0.0f, 1.0f);

    if (s.interp == AnimInterpType::kStep) {
        size_t off = i0 * s.components;
        for (uint32_t c = 0u; c < comp; ++c) {
            outVals[c] = s.values[off + c];
        }
        return;
    }
    if (s.interp == AnimInterpType::kCubicSpline && s.values.size() >= nKeys * 3u * s.components) {
        size_t off0 = i0 * 3u * s.components;
        size_t off1 = i1 * 3u * s.components;
        float u2 = u * u;
        float u3 = u2 * u;
        float h00 = 2.0f * u3 - 3.0f * u2 + 1.0f;
        float h10 = u3 - 2.0f * u2 + u;
        float h01 = -2.0f * u3 + 3.0f * u2;
        float h11 = u3 - u2;
        for (uint32_t c = 0u; c < comp; ++c) {
            float p0 = s.values[off0 + s.components + c];
            float b0 = s.values[off0 + static_cast<size_t>(2u) * s.components + c] * dt;
            float a1 = s.values[off1 + c] * dt;
            float p1 = s.values[off1 + s.components + c];
            outVals[c] = h00 * p0 + h10 * b0 + h01 * p1 + h11 * a1;
        }
        return;
    }
    size_t off0 = i0 * s.components;
    size_t off1 = i1 * s.components;
    for (uint32_t c = 0u; c < comp; ++c) {
        outVals[c] = Lerp(u, s.values[off0 + c], s.values[off1 + c]);
    }
}

} // namespace

void EvaluateSceneAnimation(SceneData* scene, float timeSec) {
    if (scene == nullptr || scene->animation.Empty()) return;
    SceneAnimationData& anim = scene->animation;
    size_t nodeCount = anim.nodes.size();
    if (nodeCount == 0u) return;

    struct NodePose {
        Vec3f t{0.0f, 0.0f, 0.0f};
        float r[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        Vec3f s{1.0f, 1.0f, 1.0f};
        std::vector<float> weights;
    };
    std::vector<NodePose> poses(nodeCount);
    for (size_t i = 0; i < nodeCount; ++i) {
        poses[i].t = anim.nodes[i].baseT;
        std::memcpy(poses[i].r, anim.nodes[i].baseR, sizeof(poses[i].r));
        poses[i].s = anim.nodes[i].baseS;
        poses[i].weights = anim.nodes[i].baseMorphWeights;
    }

    if (!anim.clips.empty()) {
        const AnimClip& clip = anim.clips[0];
        float tLoop =
            (clip.duration > 1e-5f) ? std::fmod(std::max(0.0f, timeSec), clip.duration) : 0.0f;
        for (const AnimChannel& ch : clip.channels) {
            if (ch.nodeIdx < 0 || static_cast<size_t>(ch.nodeIdx) >= nodeCount ||
                ch.samplerIdx >= clip.samplers.size()) {
                continue;
            }
            const AnimSampler& sp = clip.samplers[ch.samplerIdx];
            NodePose& np = poses[ch.nodeIdx];
            if (ch.path == AnimPathType::kTranslation) {
                float v[3] = {np.t.x, np.t.y, np.t.z};
                SampleAnimSampler(sp, tLoop, v, 3u);
                np.t = Vec3f(v[0], v[1], v[2]);
            } else if (ch.path == AnimPathType::kScale) {
                float v[3] = {np.s.x, np.s.y, np.s.z};
                SampleAnimSampler(sp, tLoop, v, 3u);
                np.s = Vec3f(v[0], v[1], v[2]);
            } else if (ch.path == AnimPathType::kRotation) {
                if (sp.times.size() >= 2u && sp.interp == AnimInterpType::kLinear) {
                    auto it = std::upper_bound(sp.times.begin(), sp.times.end(), tLoop);
                    size_t i1 = static_cast<size_t>(std::distance(sp.times.begin(), it));
                    if (i1 == 0u) {
                        std::memcpy(np.r, &sp.values[0], 16u);
                    } else if (i1 >= sp.times.size()) {
                        size_t off = (sp.times.size() - 1u) * 4u;
                        std::memcpy(np.r, &sp.values[off], 16u);
                    } else {
                        size_t i0 = i1 - 1u;
                        float dt = std::max(1e-6f, sp.times[i1] - sp.times[i0]);
                        float u = Clamp((tLoop - sp.times[i0]) / dt, 0.0f, 1.0f);
                        SlerpQuat(&sp.values[i0 * 4u], &sp.values[i1 * 4u], u, np.r);
                    }
                } else {
                    SampleAnimSampler(sp, tLoop, np.r, 4u);
                    NormalizeQuat(np.r);
                }
            } else if (ch.path == AnimPathType::kWeights && !np.weights.empty()) {
                SampleAnimSampler(sp, tLoop, np.weights.data(),
                                  static_cast<uint32_t>(np.weights.size()));
            }
        }
    }

    std::vector<Mat4f> localMats(nodeCount);
    std::vector<Mat4f> worldMats(nodeCount, Mat4f::Identity());
    std::vector<uint8_t> computed(nodeCount, 0u);
    for (size_t i = 0; i < nodeCount; ++i) {
        localMats[i] = Mat4f::FromTRS(poses[i].t, poses[i].r, poses[i].s);
    }
    auto computeWorld = [&](auto& self, size_t idx) -> Mat4f {
        if (computed[idx]) return worldMats[idx];
        int32_t p = anim.nodes[idx].parentIdx;
        if (p >= 0 && static_cast<size_t>(p) < nodeCount) {
            worldMats[idx] = self(self, static_cast<size_t>(p)) * localMats[idx];
        } else {
            worldMats[idx] = localMats[idx];
        }
        computed[idx] = 1u;
        return worldMats[idx];
    };
    for (size_t i = 0; i < nodeCount; ++i) {
        computeWorld(computeWorld, i);
    }

    // Update rigid instance transforms
    for (size_t i = 0; i < nodeCount; ++i) {
        for (int32_t instIdx : anim.nodes[i].instanceIndices) {
            if (instIdx >= 0 && static_cast<size_t>(instIdx) < scene->instances.size()) {
                scene->instances[instIdx].objToWorld = worldMats[i];
            }
        }
    }

    // Apply morph targets & linear-blend skinning to deformable flat meshes
    for (const DeformableMeshBinding& dm : anim.deformBindings) {
        if (dm.triCount == 0u ||
            dm.triStart + dm.triCount > static_cast<uint32_t>(scene->mesh.geom.size())) {
            continue;
        }
        const Mat4f nodeWorld = (dm.nodeIdx >= 0 && static_cast<size_t>(dm.nodeIdx) < nodeCount)
                                    ? worldMats[dm.nodeIdx]
                                    : Mat4f::Identity();
        int32_t skinIdx = (dm.nodeIdx >= 0 && static_cast<size_t>(dm.nodeIdx) < nodeCount)
                              ? anim.nodes[dm.nodeIdx].skinIdx
                              : -1;
        std::vector<Mat4f> jointMats;
        if (skinIdx >= 0 && static_cast<size_t>(skinIdx) < anim.skins.size()) {
            const AnimSkin& sk = anim.skins[skinIdx];
            jointMats.resize(sk.jointNodes.size(), Mat4f::Identity());
            for (size_t j = 0; j < sk.jointNodes.size(); ++j) {
                int32_t jn = sk.jointNodes[j];
                Mat4f jWorld = (jn >= 0 && static_cast<size_t>(jn) < nodeCount) ? worldMats[jn]
                                                                                : Mat4f::Identity();
                Mat4f ibm = (j < sk.inverseBindMatrices.size()) ? sk.inverseBindMatrices[j]
                                                                : Mat4f::Identity();
                jointMats[j] = jWorld * ibm;
            }
        }

        const std::vector<float>* mWeights =
            (dm.nodeIdx >= 0 && static_cast<size_t>(dm.nodeIdx) < nodeCount)
                ? &poses[dm.nodeIdx].weights
                : nullptr;

        std::vector<Point3f> outPos(dm.restVerts.size());
        std::vector<Normal3f> outNorm(dm.restVerts.size());
        for (size_t vi = 0; vi < dm.restVerts.size(); ++vi) {
            const DeformableVertex& rv = dm.restVerts[vi];
            Point3f p = rv.basePos;
            Normal3f n = rv.baseNormal;
            if (mWeights != nullptr) {
                for (size_t mt = 0; mt < dm.morphTargets.size() && mt < mWeights->size(); ++mt) {
                    float w = (*mWeights)[mt];
                    if (fabsf(w) > 1e-6f && vi < dm.morphTargets[mt].posDeltas.size()) {
                        p += dm.morphTargets[mt].posDeltas[vi] * w;
                    }
                }
            }
            if (!jointMats.empty()) {
                Point3f sp(0.0f, 0.0f, 0.0f);
                Vec3f sn(0.0f);
                float wSum = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    float w = rv.weights[k];
                    if (w <= 0.0f || rv.joints[k] >= jointMats.size()) continue;
                    const Mat4f& jm = jointMats[rv.joints[k]];
                    sp += jm.TransformPoint(p) * w;
                    sn += jm.TransformVector(Vec3f(n.x, n.y, n.z)) * w;
                    wSum += w;
                }
                if (wSum > 1e-6f) {
                    p = sp / wSum;
                    float l2 = LengthSquared(sn);
                    if (l2 > 1e-12f) n = sn / std::sqrt(l2);
                } else {
                    p = nodeWorld.TransformPoint(p);
                }
            } else {
                p = nodeWorld.TransformPoint(p);
                n = nodeWorld.TransformNormal(n, nodeWorld.Inverse());
            }
            outPos[vi] = p;
            outNorm[vi] = n;
        }

        for (uint32_t ti = 0u; ti < dm.triCount; ++ti) {
            uint32_t gTri = dm.triStart + ti;
            uint32_t i0 = dm.triVertIndices[ti * 3u + 0u];
            uint32_t i1 = dm.triVertIndices[ti * 3u + 1u];
            uint32_t i2 = dm.triVertIndices[ti * 3u + 2u];
            scene->mesh.geom[gTri].v0 = outPos[i0];
            scene->mesh.geom[gTri].v1 = outPos[i1];
            scene->mesh.geom[gTri].v2 = outPos[i2];
            scene->mesh.shading[gTri].n0 = outNorm[i0];
            scene->mesh.shading[gTri].n1 = outNorm[i1];
            scene->mesh.shading[gTri].n2 = outNorm[i2];
            Vec3f gn = Cross(outPos[i1] - outPos[i0], outPos[i2] - outPos[i0]);
            float gl = Length(gn);
            if (gl > 1e-10f) {
                Vec3f nrm = gn / gl;
                scene->mesh.shading[gTri].geomNormal = nrm;
                int32_t lid = scene->mesh.shading[gTri].lightId;
                if (lid >= 0 && static_cast<size_t>(lid) < scene->areaLights.size()) {
                    GpuAreaLight& al = scene->areaLights[lid];
                    float oldArea = al.area;
                    float newArea = 0.5f * gl;
                    al.v0 = outPos[i0];
                    al.v1 = outPos[i1];
                    al.v2 = outPos[i2];
                    al.normal = nrm;
                    al.area = newArea;
                    if (oldArea > 1e-12f) {
                        al.power *= (newArea / oldArea);
                    }
                }
            }
        }
    }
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
    } else if (animTime > 0.0f) {
        EvaluateSceneAnimation(scene, animTime);
    }
}

} // namespace pbrt
