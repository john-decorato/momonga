#include "scene/scene.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace pbrt {

CameraParams AutoFrameCamera(const SceneData& scene) {
    CameraParams cam;
    if (scene.mesh.geom.empty() && scene.instances.empty() && scene.media.empty()) return cam;

    Bounds3f bounds;
    for (const TriGeom& tg : scene.mesh.geom) {
        bounds.Expand(tg.v0);
        bounds.Expand(tg.v1);
        bounds.Expand(tg.v2);
    }
    if (!scene.instances.empty() && !scene.blasMeshes.empty()) {
        std::vector<Bounds3f> blasBounds(scene.blasMeshes.size());
        for (size_t b = 0; b < scene.blasMeshes.size(); ++b) {
            for (const TriGeom& tg : scene.blasMeshes[b].geom) {
                blasBounds[b].Expand(tg.v0);
                blasBounds[b].Expand(tg.v1);
                blasBounds[b].Expand(tg.v2);
            }
        }
        for (const HostInstanceDesc& inst : scene.instances) {
            if (inst.blasIdx >= blasBounds.size() || scene.blasMeshes[inst.blasIdx].geom.empty()) {
                continue;
            }
            const Bounds3f& lb = blasBounds[inst.blasIdx];
            for (int mask = 0; mask < 8; ++mask) {
                Point3f corner((mask & 1) ? lb.pMax.x : lb.pMin.x,
                               (mask & 2) ? lb.pMax.y : lb.pMin.y,
                               (mask & 4) ? lb.pMax.z : lb.pMin.z);
                bounds.Expand(inst.objToWorld.TransformPoint(corner));
            }
        }
    }
    if (bounds.pMin.x > bounds.pMax.x) {
        for (const GpuMedium& med : scene.media) {
            Point3f bMin = med.bMin;
            Point3f bMax = med.bMax;
            const HostVolumeGrid* vol =
                (med.volumeIdx >= 0 && static_cast<size_t>(med.volumeIdx) < scene.volumes.size())
                    ? &scene.volumes[static_cast<size_t>(med.volumeIdx)]
                    : nullptr;
            if (vol != nullptr) {
                bMin = vol->bMin;
                bMax = vol->bMax;
            } else if (med.isBounded == 0u) {
                continue;
            }
            for (int mask = 0; mask < 8; ++mask) {
                Point3f corner((mask & 1) ? bMax.x : bMin.x, (mask & 2) ? bMax.y : bMin.y,
                               (mask & 4) ? bMax.z : bMin.z);
                if (vol != nullptr && vol->HasNonIdentityTransform()) {
                    corner = TransformPoint3x4(vol->worldFromVolume, corner);
                }
                if (med.transformIdx >= 0 &&
                    static_cast<size_t>(med.transformIdx) < scene.mediumTransforms.size()) {
                    corner = TransformPoint3x4(
                        scene.mediumTransforms[static_cast<size_t>(med.transformIdx)].localToWorld,
                        corner);
                }
                bounds.Expand(corner);
            }
        }
    }
    if (bounds.pMin.x > bounds.pMax.x) return cam;
    Point3f center = bounds.Centroid();
    Vec3f diag = bounds.Diagonal();
    float radius = std::max(0.25f, 0.5f * Length(diag));
    float fovRad = Radians(42.0f);
    float dist = radius / tanf(0.5f * fovRad) * 1.45f;

    Vec3f viewDir = Normalize(Vec3f(0.45f, 0.32f, 1.0f));
    cam.lookAt = center;
    cam.position = center + viewDir * dist;
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 42.0f;
    return cam;
}

void AddTriangle(SceneData& scene, const Point3f& v0, const Point3f& v1, const Point3f& v2,
                 const Normal3f& n0, const Normal3f& n1, const Normal3f& n2, const Vec2f& uv0,
                 const Vec2f& uv1, const Vec2f& uv2, uint32_t matId, const Vec3f& emission,
                 float emissionFluxScale) {
    Vec3f crossN = Cross(v1 - v0, v2 - v0);
    float area2 = Length(crossN);
    if (area2 < 1e-10f) return;
    Vec3f geomN = crossN / area2;
    float area = 0.5f * area2;

    const GpuMaterial* mat = (matId < scene.materials.size()) ? &scene.materials[matId] : nullptr;
    uint32_t triIdx = static_cast<uint32_t>(scene.mesh.geom.size());
    TriGeom tg{};
    tg.v0 = v0;
    tg.origTriIdx = triIdx;
    tg.v1 = v1;
    tg.flags = (mat != nullptr && (mat->flags & (kMatFlagAlphaMask | kMatFlagAlphaBlend)) != 0u)
                   ? kTriFlagAlphaMask
                   : kTriFlagNone;
    tg.v2 = v2;
    scene.mesh.geom.push_back(tg);

    int32_t lightId = -1;
    if (Luminance(emission) > 0.0f && emissionFluxScale > 0.0f) {
        lightId = static_cast<int32_t>(scene.areaLights.size());
        GpuAreaLight light{};
        light.v0 = v0;
        light.v1 = v1;
        light.v2 = v2;
        light.normal = geomN;
        light.area = area;
        light.radiance = emission;
        light.uv0 = uv0;
        light.uv1 = uv1;
        light.uv2 = uv2;
        light.emissiveTexId = (mat != nullptr) ? mat->emissiveTexId : -1;
        bool ds = (mat != nullptr && (mat->flags & kMatFlagDoubleSided) != 0u);
        light.SetDoubleSided(ds);
        light.power = (ds ? 2.0f : 1.0f) * kPi * area * Luminance(emission) * emissionFluxScale;
        scene.areaLights.push_back(light);
    }

    TriShading ts{};
    ts.n0 = Normalize(n0);
    ts.n1 = Normalize(n1);
    ts.n2 = Normalize(n2);
    ts.matId = matId;
    ts.lightId = lightId;
    ts.geomNormal = geomN;
    ts.uv0 = uv0;
    ts.uv1 = uv1;
    ts.uv2 = uv2;
    scene.mesh.shading.push_back(ts);
}

void AddTriangle(SceneData& scene, const Point3f& v0, const Point3f& v1, const Point3f& v2,
                 const Normal3f& n0, const Normal3f& n1, const Normal3f& n2, uint32_t matId,
                 const Vec3f& emission) {
    AddTriangle(scene, v0, v1, v2, n0, n1, n2, Vec2f(0.0f), Vec2f(0.0f), Vec2f(0.0f), matId,
                emission);
}

void AddQuad(SceneData& scene, const Point3f& v0, const Point3f& v1, const Point3f& v2,
             const Point3f& v3, uint32_t matId, const Vec3f& emission) {
    Vec3f n = Normalize(Cross(v1 - v0, v2 - v0));
    AddTriangle(scene, v0, v1, v2, n, n, n, {0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, matId,
                emission);
    AddTriangle(scene, v0, v2, v3, n, n, n, {0.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}, matId,
                emission);
}

void AddBox(SceneData& scene, const Point3f& pMin, const Point3f& pMax, const Point3f& pivot,
            float rotYDeg, uint32_t matId, const Vec3f& emission) {
    float rad = Radians(rotYDeg);
    float c = cosf(rad);
    float s = sinf(rad);

    auto xform = [&](const Point3f& p) -> Point3f {
        Vec3f d = p - pivot;
        return {pivot.x + c * d.x + s * d.z, p.y, pivot.z - s * d.x + c * d.z};
    };

    Point3f p000 = xform({pMin.x, pMin.y, pMin.z});
    Point3f p100 = xform({pMax.x, pMin.y, pMin.z});
    Point3f p110 = xform({pMax.x, pMax.y, pMin.z});
    Point3f p010 = xform({pMin.x, pMax.y, pMin.z});

    Point3f p001 = xform({pMin.x, pMin.y, pMax.z});
    Point3f p101 = xform({pMax.x, pMin.y, pMax.z});
    Point3f p111 = xform({pMax.x, pMax.y, pMax.z});
    Point3f p011 = xform({pMin.x, pMax.y, pMax.z});

    AddQuad(scene, p001, p101, p111, p011, matId, emission);
    AddQuad(scene, p100, p000, p010, p110, matId, emission);
    AddQuad(scene, p101, p100, p110, p111, matId, emission);
    AddQuad(scene, p000, p001, p011, p010, matId, emission);
    AddQuad(scene, p011, p111, p110, p010, matId, emission);
    AddQuad(scene, p000, p100, p101, p001, matId, emission);
}

void AddSphere(SceneData& scene, const Point3f& center, float radius, uint32_t matId, int segU,
               int segV, const Vec3f& emission) {
    auto evalPos = [&](int iu, int iv) -> Point3f {
        float u = static_cast<float>(iu) / static_cast<float>(segU);
        float v = static_cast<float>(iv) / static_cast<float>(segV);
        float phi = 2.0f * kPi * u;
        float theta = kPi * v;
        float sinT = sinf(theta);
        Vec3f dir(sinT * cosf(phi), cosf(theta), sinT * sinf(phi));
        return center + radius * dir;
    };

    for (int iv = 0; iv < segV; ++iv) {
        float v0 = static_cast<float>(iv) / static_cast<float>(segV);
        float v1 = static_cast<float>(iv + 1) / static_cast<float>(segV);
        for (int iu = 0; iu < segU; ++iu) {
            float u0 = static_cast<float>(iu) / static_cast<float>(segU);
            float u1 = static_cast<float>(iu + 1) / static_cast<float>(segU);

            Point3f p00 = evalPos(iu, iv);
            Point3f p10 = evalPos(iu + 1, iv);
            Point3f p11 = evalPos(iu + 1, iv + 1);
            Point3f p01 = evalPos(iu, iv + 1);

            Normal3f n00 = Normalize(p00 - center);
            Normal3f n10 = Normalize(p10 - center);
            Normal3f n11 = Normalize(p11 - center);
            Normal3f n01 = Normalize(p01 - center);

            Vec2f t00(u0, v0);
            Vec2f t10(u1, v0);
            Vec2f t11(u1, v1);
            Vec2f t01(u0, v1);

            auto addOutward = [&](const Point3f& a, const Point3f& b, const Point3f& c,
                                  const Normal3f& na, const Normal3f& nb, const Normal3f& nc,
                                  const Vec2f& ta, const Vec2f& tb, const Vec2f& tc) {
                Vec3f gn = Cross(b - a, c - a);
                if (LengthSquared(gn) < 1e-16f) return;
                if (Dot(gn, na + nb + nc) < 0.0f) {
                    AddTriangle(scene, a, c, b, na, nc, nb, ta, tc, tb, matId, emission);
                } else {
                    AddTriangle(scene, a, b, c, na, nb, nc, ta, tb, tc, matId, emission);
                }
            };

            if (iv > 0) {
                addOutward(p00, p11, p10, n00, n11, n10, t00, t11, t10);
            }
            if (iv < segV - 1) {
                addOutward(p00, p01, p11, n00, n01, n11, t00, t01, t11);
            }
        }
    }
}

} // namespace pbrt
