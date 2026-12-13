#pragma once

#include "core/math.cuh"
#include "gpu/pass_resources.cuh"
#include "lights/env_map.cuh"
#include "lights/light_bvh.cuh"
#include "sampling/alias_table.cuh"
#include "sampling/distributions.cuh"

namespace pbrt {

// Trig-free clamped angle subtraction helpers (Conty Estevez & Kulla 2018)
PBRT_HD float CosSubClamped(float cosA, float sinA, float cosB, float sinB) {
    return (cosA >= cosB) ? 1.0f : (cosA * cosB + sinA * sinB);
}

PBRT_HD float SinSubClamped(float cosA, float sinA, float cosB, float sinB) {
    return (cosA >= cosB) ? 0.0f : fmaxf(0.0f, sinA * cosB - cosA * sinB);
}

// Conty Estevez & Kulla (2018) Light BVH importance metric at shading point (p, n)
PBRT_HD float LightClusterImportance(const LightBVHNode& node, const Point3f& p, const Normal3f& n,
                                     bool hasNormal) {
    if (node.phi <= 0.0f) return 0.0f;

    Point3f center = node.bounds.Centroid();
    Vec3f halfDiag = 0.5f * node.bounds.Diagonal();
    float rBound = Length(halfDiag);

    Vec3f pc = center - p;
    float d2 = LengthSquared(pc);
    float d = sqrtf(d2);
    float dMin = fmaxf(d - rBound, 0.5f * rBound);
    dMin = fmaxf(dMin, 1e-3f);

    float cosFactor = 1.0f;
    float emitFactor = 1.0f;
    if (d > rBound + 1e-5f) {
        float sinThetaU = Clamp(rBound / d, 0.0f, 1.0f);
        float cosThetaU = sqrtf(fmaxf(0.0f, 1.0f - sinThetaU * sinThetaU));

        if (hasNormal) {
            Vec3f dir = pc / d;
            float cosThetaI = Clamp(Dot(n, dir), -1.0f, 1.0f);
            float sinThetaI = sqrtf(fmaxf(0.0f, 1.0f - cosThetaI * cosThetaI));
            cosFactor = fmaxf(0.0f, CosSubClamped(cosThetaI, sinThetaI, cosThetaU, sinThetaU));
        }

        if (node.cosThetaO > -0.99f || node.cosThetaE > -0.99f) {
            Vec3f toP = -pc / d;
            float cosTheta = Clamp(Dot(node.axis, toP), -1.0f, 1.0f);
            float sinTheta = sqrtf(fmaxf(0.0f, 1.0f - cosTheta * cosTheta));
            float cosThetaO = Clamp(node.cosThetaO, -1.0f, 1.0f);
            float sinThetaO = sqrtf(fmaxf(0.0f, 1.0f - cosThetaO * cosThetaO));

            float cosSubO = CosSubClamped(cosTheta, sinTheta, cosThetaO, sinThetaO);
            float sinSubO = SinSubClamped(cosTheta, sinTheta, cosThetaO, sinThetaO);
            float cosSub = CosSubClamped(cosSubO, sinSubO, cosThetaU, sinThetaU);
            if (node.cosThetaE > -0.99f && cosSub <= node.cosThetaE) {
                emitFactor = 0.0f;
            } else {
                emitFactor = (node.cosThetaE < 0.0f) ? fmaxf(0.1f, cosSub) : fmaxf(0.0f, cosSub);
            }
        }
    }

    if (cosFactor <= 0.0f || emitFactor <= 0.0f) return 0.0f;
    float imp = node.phi * cosFactor * emitFactor / (dMin * dMin);
    return fmaxf(imp, 1e-8f * node.phi);
}

PBRT_HD float LightBVHPmfByNode(const LightBVHNode* __restrict__ nodes, uint32_t nodeCount,
                                const Point3f& p, const Normal3f& n, bool hasNormal,
                                uint32_t leafNodeIdx) {
    if (nodes == nullptr || nodeCount == 0u || leafNodeIdx >= nodeCount) return 0.0f;
    if (nodes[leafNodeIdx].isLeaf == 0u) return 0.0f;

    uint32_t cur = leafNodeIdx;
    float pmf = 1.0f;
    uint32_t steps = 0u;
    while (cur != 0u && steps < nodeCount) {
        uint32_t parent = nodes[cur].parentIdx;
        if (parent >= nodeCount || nodes[parent].isLeaf != 0u) return 0.0f;
        uint32_t leftIdx = parent + 1u;
        uint32_t rightIdx = nodes[parent].leftOrLight;
        float wL = LightClusterImportance(nodes[leftIdx], p, n, hasNormal);
        float wR = LightClusterImportance(nodes[rightIdx], p, n, hasNormal);
        float sum = wL + wR;
        float pL = (sum > 0.0f) ? (wL / sum) : 0.5f;
        pmf *= (cur == leftIdx) ? pL : (1.0f - pL);
        cur = parent;
        ++steps;
    }
    return pmf;
}

PBRT_HD float LightBVHPmf(const LightBVHNode* __restrict__ nodes,
                          const GpuAreaLight* __restrict__ lights, uint32_t nodeCount,
                          const Point3f& p, const Normal3f& n, bool hasNormal, uint32_t lightIdx) {
    if (lights == nullptr) return 0.0f;
    return LightBVHPmfByNode(nodes, nodeCount, p, n, hasNormal, lights[lightIdx].leafNodeIdx);
}

PBRT_HD float LightBVHPmfPunctual(const LightBVHNode* __restrict__ nodes,
                                  const GpuPunctualLight* __restrict__ punctualLights,
                                  uint32_t nodeCount, const Point3f& p, const Normal3f& n,
                                  bool hasNormal, uint32_t punctualIdx) {
    if (punctualLights == nullptr) return 0.0f;
    return LightBVHPmfByNode(nodes, nodeCount, p, n, hasNormal,
                             punctualLights[punctualIdx].leafNodeIdx);
}

struct LightSampleResult {
    uint32_t lightIdx = 0u;
    float pmf = 0.0f;
    Point3f lightPoint{0.0f};
    Normal3f lightNormal{0.0f, 1.0f, 0.0f};
    Vec3f radiance{0.0f};
    Vec3f texScale{1.0f};
    Vec2f uv{0.0f, 0.0f};
    float b0 = 0.0f;
    float b1 = 0.0f;
    float texPdf = 1.0f;
    int32_t emissiveTexId = -1;
    int32_t spdId = -1;
    float areaPdf = 0.0f; // solid-angle PDF at shading point p (1.0 for delta)
    float tMax = kInfinity;
    Point3f shadowOrig{0.0f};
    Vec3f wi{0.0f};
    bool isPunctual = false;
    bool isDelta = false;
    bool valid = false;
};

struct PunctualSampleResult {
    Vec3f wi{0.0f};
    Vec3f radiance{0.0f};
    Vec3f profileScale{1.0f};
    Point3f hitPoint{0.0f};
    float tMax = kInfinity;
    float pdf = 1.0f;
    Point3f shadowOrig{0.0f};
    bool isDelta = true;
    bool valid = false;
};

struct AnalyticLightHit {
    float t = kInfinity;
    Normal3f normal{0.0f, 1.0f, 0.0f};
    Vec2f uv{0.0f, 0.0f};
    uint32_t punctualIdx = 0xFFFFFFFFu;
    bool hit = false;
};

PBRT_HD bool ComputeQuadLocalUV(const Point3f& origin, const Vec3f& edgeU, const Vec3f& edgeV,
                                const Point3f& hitP, Vec2f* outUv) {
    Vec3f q = hitP - origin;
    float euu = Dot(edgeU, edgeU);
    float euv = Dot(edgeU, edgeV);
    float evv = Dot(edgeV, edgeV);
    float det = euu * evv - euv * euv;
    if (det <= 1e-16f) return false;
    float invDet = 1.0f / det;
    float du = Dot(q, edgeU);
    float dv = Dot(q, edgeV);
    *outUv = Vec2f((du * evv - dv * euv) * invDet, (dv * euu - du * euv) * invDet);
    return true;
}

PBRT_HD Frame BuildPunctualLightFrame(const GpuPunctualLight& light) {
    Vec3f fwd = (LengthSquared(light.direction) > 1e-8f) ? Normalize(light.direction)
                                                         : Vec3f(0.0f, -1.0f, 0.0f);
    return (LengthSquared(light.edgeU) > 1e-6f) ? Frame::FromZAndTangent(fwd, light.edgeU)
                                                : Frame::FromZ(fwd);
}

PBRT_HD float EvalPunctualRangeFalloff(float dist, float range) {
    if (range <= 0.0f) return 1.0f;
    float r = dist / range;
    float r2 = r * r;
    float w = Clamp(1.0f - r2 * r2, 0.0f, 1.0f);
    return w * w;
}

PBRT_HD float EvalSpotConeFalloff(const GpuPunctualLight& light, const Vec3f& dirFromLight) {
    if (static_cast<PunctualLightType>(light.type) != PunctualLightType::kSpot ||
        (light.flags & kPunctualFlagGobo) != 0u) {
        return 1.0f;
    }
    float cosAngle = Dot(light.direction, dirFromLight);
    float angleScale = 1.0f / fmaxf(0.001f, light.cosInner - light.cosOuter);
    float spot = Clamp((cosAngle - light.cosOuter) * angleScale, 0.0f, 1.0f);
    return spot * spot;
}

PBRT_HD bool IntersectAnalyticLight(const Ray& ray, const GpuPunctualLight& pl,
                                    AnalyticLightHit* outHit) {
    auto type = static_cast<PunctualLightType>(pl.type);
    if (type == PunctualLightType::kSphere) {
        float r = pl.radius;
        if (r <= 1e-5f) return false;
        Vec3f oc = ray.o - pl.position;
        float proj = Dot(oc, ray.d);
        Vec3f perp = oc - proj * ray.d;
        float disc = r * r - LengthSquared(perp);
        if (disc < 0.0f) return false;
        float h = sqrtf(disc);
        float t0 = -proj - h;
        float t1 = -proj + h;
        float t = (t0 > 1e-4f && t0 < ray.tMax) ? t0 : ((t1 > 1e-4f && t1 < ray.tMax) ? t1 : -1.0f);
        if (t <= 1e-4f || t >= ray.tMax) return false;
        Point3f pHit = ray.o + t * ray.d;
        Normal3f n = Normal3f(Normalize(pHit - pl.position));
        float phi = atan2f(n.z, n.x);
        if (phi < 0.0f) phi += 2.0f * kPi;
        float theta = acosf(Clamp(n.y, -1.0f, 1.0f));
        if (outHit != nullptr) {
            outHit->t = t;
            outHit->normal = n;
            outHit->uv = Vec2f(phi * kInv2Pi, theta * kInvPi);
            outHit->hit = true;
        }
        return true;
    }

    if (type == PunctualLightType::kDisk) {
        float r = pl.radius;
        if (r <= 1e-5f) return false;
        Normal3f n = (LengthSquared(pl.direction) > 1e-12f) ? Normal3f(Normalize(pl.direction))
                                                            : Normal3f(0.0f, 1.0f, 0.0f);
        float denom = Dot(ray.d, n);
        if (fabsf(denom) <= 1e-7f) return false;
        float t = Dot(pl.position - ray.o, n) / denom;
        if (t <= 1e-4f || t >= ray.tMax) return false;
        Point3f pHit = ray.o + t * ray.d;
        Vec3f off = pHit - pl.position;
        off -= Vec3f(n) * Dot(off, n);
        if (LengthSquared(off) > r * r) return false;
        Frame f = Frame::FromZ(n);
        if (outHit != nullptr) {
            outHit->t = t;
            outHit->normal = n;
            outHit->uv = Vec2f(0.5f + 0.5f * Dot(off, f.x) / r, 0.5f + 0.5f * Dot(off, f.y) / r);
            outHit->hit = true;
        }
        return true;
    }

    if (type == PunctualLightType::kQuad) {
        if (LengthSquared(pl.edgeU) <= 1e-10f || LengthSquared(pl.edgeV) <= 1e-10f) return false;
        Normal3f n = QuadLightNormal(pl);
        float denom = Dot(ray.d, n);
        if (fabsf(denom) <= 1e-7f) return false;
        float t = Dot(pl.position - ray.o, n) / denom;
        if (t <= 1e-4f || t >= ray.tMax) return false;
        Point3f pHit = ray.o + t * ray.d;
        Vec2f quadUv(0.0f, 0.0f);
        if (!ComputeQuadLocalUV(pl.position, pl.edgeU, pl.edgeV, pHit, &quadUv)) return false;
        if (quadUv.x < 0.0f || quadUv.x > 1.0f || quadUv.y < 0.0f || quadUv.y > 1.0f) return false;
        if (outHit != nullptr) {
            outHit->t = t;
            outHit->normal = n;
            outHit->uv = quadUv;
            outHit->hit = true;
        }
        return true;
    }

    return false;
}

PBRT_HD bool IntersectLightNodeAABB(const Bounds3f& b, const Point3f& o, const Vec3f& invD,
                                    float tMax) {
    float t0x = (b.pMin.x - o.x) * invD.x;
    float t1x = (b.pMax.x - o.x) * invD.x;
    float tmin = fminf(t0x, t1x);
    float tmax = fmaxf(t0x, t1x);

    float t0y = (b.pMin.y - o.y) * invD.y;
    float t1y = (b.pMax.y - o.y) * invD.y;
    tmin = fmaxf(tmin, fminf(t0y, t1y));
    tmax = fminf(tmax, fmaxf(t0y, t1y));

    float t0z = (b.pMin.z - o.z) * invD.z;
    float t1z = (b.pMax.z - o.z) * invD.z;
    tmin = fmaxf(tmin, fminf(t0z, t1z));
    tmax = fminf(tmax, fmaxf(t0z, t1z));

    return tmax >= fmaxf(0.0f, tmin) && tmin <= tMax;
}

PBRT_HD Vec3f SafeInvDir(const Vec3f& d) {
    return {1.0f / ((fabsf(d.x) > 1e-20f) ? d.x : ((d.x >= 0.0f) ? 1e-20f : -1e-20f)),
            1.0f / ((fabsf(d.y) > 1e-20f) ? d.y : ((d.y >= 0.0f) ? 1e-20f : -1e-20f)),
            1.0f / ((fabsf(d.z) > 1e-20f) ? d.z : ((d.z >= 0.0f) ? 1e-20f : -1e-20f))};
}

PBRT_HD_NOINLINE bool IntersectAnalyticLightsBVHImpl(const LightBVHNode* __restrict__ nodes,
                                                     uint32_t nodeCount,
                                                     const GpuPunctualLight* __restrict__ lights,
                                                     uint32_t punctualCount, const Ray& ray,
                                                     AnalyticLightHit* outHit,
                                                     const GpuPassResources* passRes = nullptr,
                                                     uint8_t rayVisMask = kVisAll) {
    if (nodes == nullptr || nodeCount == 0u || lights == nullptr || punctualCount == 0u) {
        return false;
    }
    if ((nodes[0].flags & kLightNodeHasAnalytic) == 0u) return false;

    Vec3f invD = SafeInvDir(ray.d);
    Ray curRay = ray;
    AnalyticLightHit best{};
    uint32_t stack[64];
    int sp = 0;
    stack[sp++] = 0u;

    while (sp > 0) {
        uint32_t nodeIdx = stack[--sp];
        const LightBVHNode node = nodes[nodeIdx];
        if ((node.flags & kLightNodeHasAnalytic) == 0u) continue;
        if (!IntersectLightNodeAABB(node.bounds, curRay.o, invD, curRay.tMax)) continue;

        if (node.isLeaf == 2u) {
            uint32_t pIdx = node.leftOrLight;
            if (pIdx < punctualCount && IsPunctualLightVisible(passRes, pIdx, rayVisMask)) {
                AnalyticLightHit cand{};
                if (IntersectAnalyticLight(curRay, lights[pIdx], &cand) && cand.t < curRay.tMax) {
                    curRay.tMax = cand.t;
                    best = cand;
                    best.punctualIdx = pIdx;
                }
            }
        } else if (node.isLeaf == 0u) {
            uint32_t leftIdx = nodeIdx + 1u;
            uint32_t rightIdx = node.leftOrLight;
            if ((nodes[leftIdx].flags & kLightNodeHasAnalytic) != 0u && sp < 64) {
                stack[sp++] = leftIdx;
            }
            if ((nodes[rightIdx].flags & kLightNodeHasAnalytic) != 0u && sp < 64) {
                stack[sp++] = rightIdx;
            }
        }
    }

    if (best.hit && outHit != nullptr) {
        *outHit = best;
    }
    return best.hit;
}

PBRT_HD_NOINLINE bool OccludedAnalyticLightsBVHImpl(const LightBVHNode* __restrict__ nodes,
                                                    uint32_t nodeCount,
                                                    const GpuPunctualLight* __restrict__ lights,
                                                    uint32_t punctualCount, const Ray& ray,
                                                    const GpuPassResources* passRes = nullptr,
                                                    uint8_t rayVisMask = kVisShadow) {
    if (nodes == nullptr || nodeCount == 0u || lights == nullptr || punctualCount == 0u) {
        return false;
    }
    if ((nodes[0].flags & kLightNodeHasAnalytic) == 0u) return false;

    Vec3f invD = SafeInvDir(ray.d);
    uint32_t stack[64];
    int sp = 0;
    stack[sp++] = 0u;

    while (sp > 0) {
        uint32_t nodeIdx = stack[--sp];
        const LightBVHNode node = nodes[nodeIdx];
        if ((node.flags & kLightNodeHasAnalytic) == 0u) continue;
        if (!IntersectLightNodeAABB(node.bounds, ray.o, invD, ray.tMax)) continue;

        if (node.isLeaf == 2u) {
            uint32_t pIdx = node.leftOrLight;
            if (pIdx < punctualCount && IsPunctualLightVisible(passRes, pIdx, rayVisMask) &&
                IntersectAnalyticLight(ray, lights[pIdx], nullptr)) {
                return true;
            }
        } else if (node.isLeaf == 0u) {
            uint32_t leftIdx = nodeIdx + 1u;
            uint32_t rightIdx = node.leftOrLight;
            if ((nodes[leftIdx].flags & kLightNodeHasAnalytic) != 0u && sp < 64) {
                stack[sp++] = leftIdx;
            }
            if ((nodes[rightIdx].flags & kLightNodeHasAnalytic) != 0u && sp < 64) {
                stack[sp++] = rightIdx;
            }
        }
    }
    return false;
}

template <typename SceneT>
PBRT_HD bool IntersectAnalyticLightsBVH(const SceneT& scene, const Ray& ray,
                                        AnalyticLightHit* outHit, uint8_t rayVisMask = kVisAll) {
    if (scene.hasAnalyticLights == 0u) return false;
    return IntersectAnalyticLightsBVHImpl(scene.lightNodes, scene.lightNodeCount,
                                          scene.punctualLights, scene.punctualLightCount, ray,
                                          outHit, scene.passRes, rayVisMask);
}

template <typename SceneT>
PBRT_HD bool OccludedAnalyticLightsBVH(const SceneT& scene, const Ray& ray,
                                       uint8_t rayVisMask = kVisShadow) {
    if (scene.hasAnalyticLights == 0u) return false;
    return OccludedAnalyticLightsBVHImpl(scene.lightNodes, scene.lightNodeCount,
                                         scene.punctualLights, scene.punctualLightCount, ray,
                                         scene.passRes, rayVisMask);
}

struct DiskConeParams {
    Vec3f uCone{1.0f, 0.0f, 0.0f};
    Vec3f vCone{0.0f, 0.0f, 1.0f};
    Vec3f wAxis{0.0f, -1.0f, 0.0f};
    Vec3f nLight{0.0f, 1.0f, 0.0f};
    float z = 0.0f;
    float a = 0.0f;
    float b = 0.0f;
    bool valid = false;
};

PBRT_HD DiskConeParams ComputeDiskConeParams(const GpuPunctualLight& light, const Point3f& p) {
    DiskConeParams dc;
    float r = light.radius;
    if (r <= 1e-5f) return dc;

    Vec3f nLight = (LengthSquared(light.direction) > 1e-12f) ? Normalize(light.direction)
                                                             : Vec3f(0.0f, 1.0f, 0.0f);
    Vec3f d = p - light.position;
    float z = Dot(d, nLight);
    if (fabsf(z) <= 1e-5f) return dc;
    if (z < 0.0f) {
        if ((light.flags & kPunctualFlagDoubleSided) == 0u) return dc;
        nLight = -nLight;
        z = -z;
    }

    Vec3f pPerp = d - z * nLight;
    float rho2 = LengthSquared(pPerp);
    float rho = sqrtf(rho2);
    Vec3f e1(1.0f, 0.0f, 0.0f);
    if (rho > 1e-6f * z) {
        e1 = pPerp / rho;
    } else {
        Frame tf = Frame::FromZ(nLight);
        e1 = tf.x;
        rho = 0.0f;
        rho2 = 0.0f;
    }
    Vec3f e2 = Normalize(Cross(nLight, e1));

    float z2 = z * z;
    float r2 = r * r;
    float diff = z2 - rho2 + r2;
    float delta = sqrtf(diff * diff + 4.0f * rho2 * z2);
    float lambdaPlus = 0.5f * ((z2 + rho2 - r2) + delta);
    if (lambdaPlus <= 1e-18f) return dc;
    float lambdaMinus = -(r2 * z2) / lambdaPlus;

    float a = (r * z) / lambdaPlus;
    float b = r / sqrtf(lambdaPlus);
    if (a <= 1e-12f || b <= 1e-12f) return dc;

    float vx = -rho * z;
    float vz = z2 - lambdaMinus;
    float vLen = sqrtf(vx * vx + vz * vz);
    if (vLen <= 1e-18f) return dc;
    float cx = vx / vLen;
    float cz = vz / vLen;

    dc.wAxis = Normalize(cx * e1 + cz * (-nLight));
    dc.uCone = Normalize(cz * e1 - cx * (-nLight));
    dc.vCone = e2;
    dc.nLight = nLight;
    dc.z = z;
    dc.a = a;
    dc.b = b;
    dc.valid = true;
    return dc;
}

PBRT_HD float SphericalTriangleSolidAngle(const Point3f& p, const Point3f& v0, const Point3f& v1,
                                          const Point3f& v2) {
    Vec3f a = Normalize(v0 - p);
    Vec3f b = Normalize(v1 - p);
    Vec3f c = Normalize(v2 - p);
    Vec3f ab = Cross(a, b);
    Vec3f bc = Cross(b, c);
    Vec3f ca = Cross(c, a);
    float lAb = LengthSquared(ab);
    float lBc = LengthSquared(bc);
    float lCa = LengthSquared(ca);
    if (lAb <= 1e-16f || lBc <= 1e-16f || lCa <= 1e-16f) return 0.0f;
    ab = ab / sqrtf(lAb);
    bc = bc / sqrtf(lBc);
    ca = ca / sqrtf(lCa);

    float alpha = acosf(Clamp(-Dot(ab, ca), -1.0f, 1.0f));
    float beta = acosf(Clamp(-Dot(bc, ab), -1.0f, 1.0f));
    float gamma = acosf(Clamp(-Dot(ca, bc), -1.0f, 1.0f));
    return fmaxf(0.0f, alpha + beta + gamma - kPi);
}

PBRT_HD bool SampleSphericalTriangle(const Point3f& p, const Point3f& v0, const Point3f& v1,
                                     const Point3f& v2, const Vec2f& u, Vec3f* outWi,
                                     float* outOmega) {
    Vec3f a = Normalize(v0 - p);
    Vec3f b = Normalize(v1 - p);
    Vec3f c = Normalize(v2 - p);
    Vec3f ab = Cross(a, b);
    Vec3f bc = Cross(b, c);
    Vec3f ca = Cross(c, a);
    float lAb = LengthSquared(ab);
    float lBc = LengthSquared(bc);
    float lCa = LengthSquared(ca);
    if (lAb <= 1e-16f || lBc <= 1e-16f || lCa <= 1e-16f) return false;
    ab = ab / sqrtf(lAb);
    bc = bc / sqrtf(lBc);
    ca = ca / sqrtf(lCa);

    float alpha = acosf(Clamp(-Dot(ab, ca), -1.0f, 1.0f));
    float beta = acosf(Clamp(-Dot(bc, ab), -1.0f, 1.0f));
    float gamma = acosf(Clamp(-Dot(ca, bc), -1.0f, 1.0f));
    float omega = alpha + beta + gamma - kPi;
    if (omega <= 1e-7f) return false;

    float hatA = Clamp(u.x, 0.0f, 1.0f) * omega;
    float phi = hatA - alpha;
    float sinPhi = sinf(phi);
    float cosPhi = cosf(phi);
    float sinAlpha = sinf(alpha);
    float cosAlpha = cosf(alpha);
    float cosC = Clamp(Dot(a, b), -1.0f, 1.0f);

    float uVal = cosPhi - cosAlpha;
    float vVal = sinPhi + sinAlpha * cosC;
    float denom = vVal * sinPhi + uVal * cosPhi;
    float cosBPrime = (fabsf(denom) > 1e-12f)
                          ? Clamp((-vVal * sinAlpha + uVal * cosAlpha * cosC) / denom, -1.0f, 1.0f)
                          : 1.0f;
    float sinBPrime = sqrtf(fmaxf(0.0f, 1.0f - cosBPrime * cosBPrime));

    Vec3f cPerp = c - Dot(c, a) * a;
    float cPerp2 = LengthSquared(cPerp);
    Vec3f cPerpDir = (cPerp2 > 1e-14f) ? (cPerp / sqrtf(cPerp2)) : Vec3f(0.0f);
    Vec3f cPrime = Normalize(cosBPrime * a + sinBPrime * cPerpDir);

    float dotCB = Clamp(Dot(cPrime, b), -1.0f, 1.0f);
    float cosThetaB = 1.0f - Clamp(u.y, 0.0f, 1.0f) * (1.0f - dotCB);
    float sinThetaB = sqrtf(fmaxf(0.0f, 1.0f - cosThetaB * cosThetaB));
    Vec3f pPerp = cPrime - dotCB * b;
    float pPerp2 = LengthSquared(pPerp);
    Vec3f pPerpDir = (pPerp2 > 1e-14f) ? (pPerp / sqrtf(pPerp2)) : Vec3f(0.0f);

    *outWi = Normalize(cosThetaB * b + sinThetaB * pPerpDir);
    *outOmega = omega;
    return true;
}

struct RectQuadSolidAngleSetup {
    Vec3f ax{1.0f, 0.0f, 0.0f};
    Vec3f ay{0.0f, 1.0f, 0.0f};
    Vec3f az{0.0f, 0.0f, 1.0f};
    float x0 = 0.0f;
    float y0 = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;
    float z = 0.0f;
    float b0 = 0.0f;
    float b1 = 0.0f;
    float g2 = 0.0f;
    float g3 = 0.0f;
    float solidAngle = 0.0f;
    bool valid = false;
};

PBRT_HD RectQuadSolidAngleSetup SetupRectQuadSolidAngle(const GpuPunctualLight& light,
                                                        const Point3f& p) {
    RectQuadSolidAngleSetup s;
    float exLen = Length(light.edgeU);
    float eyLen = Length(light.edgeV);
    if (exLen <= 1e-5f || eyLen <= 1e-5f) return s;

    Point3f origin = light.position;
    Vec3f eU = light.edgeU;
    Vec3f eV = light.edgeV;
    Vec3f az = Vec3f(QuadLightNormal(light));
    float z0Signed = Dot(origin - p, az);
    if (fabsf(z0Signed) <= 1e-5f) return s;
    if (z0Signed > 0.0f) {
        if ((light.flags & kPunctualFlagDoubleSided) == 0u) return s;
        az = -az;
    }
    if (Dot(Cross(eU, eV), az) < 0.0f) {
        origin = origin + eU;
        eU = -eU;
    }

    Vec3f ax = eU / exLen;
    Vec3f ay = Normalize(Cross(az, ax));
    Vec3f d = origin - p;
    float x0 = Dot(d, ax);
    float y0 = Dot(d, ay);
    float z = Dot(d, az);
    if (z >= -1e-5f) return s;

    float x1 = x0 + exLen;
    float y1 = y0 + eyLen;
    Vec3f v00(x0, y0, z);
    Vec3f v10(x1, y0, z);
    Vec3f v11(x1, y1, z);
    Vec3f v01(x0, y1, z);
    Vec3f n0 = Normalize(Cross(v00, v10));
    Vec3f n1 = Normalize(Cross(v10, v11));
    Vec3f n2 = Normalize(Cross(v11, v01));
    Vec3f n3 = Normalize(Cross(v01, v00));

    float g0 = acosf(Clamp(-Dot(n0, n1), -1.0f, 1.0f));
    float g1 = acosf(Clamp(-Dot(n1, n2), -1.0f, 1.0f));
    float g2 = acosf(Clamp(-Dot(n2, n3), -1.0f, 1.0f));
    float g3 = acosf(Clamp(-Dot(n3, n0), -1.0f, 1.0f));
    float omega = g0 + g1 + g2 + g3 - 2.0f * kPi;
    if (omega <= 1e-7f) return s;

    s.ax = ax;
    s.ay = ay;
    s.az = az;
    s.x0 = x0;
    s.y0 = y0;
    s.x1 = x1;
    s.y1 = y1;
    s.z = z;
    s.b0 = n0.z;
    s.b1 = n2.z;
    s.g2 = g2;
    s.g3 = g3;
    s.solidAngle = omega;
    s.valid = true;
    return s;
}

PBRT_HD float AnalyticLightSolidAnglePdf(const GpuPunctualLight& light, const Point3f& p,
                                         const Vec3f& wi) {
    auto type = static_cast<PunctualLightType>(light.type);
    if (type == PunctualLightType::kSphere) {
        float r = light.radius;
        if (r <= 1e-5f) return 0.0f;
        Vec3f toCenter = light.position - p;
        float d2 = LengthSquared(toCenter);
        float r2 = r * r;
        if (d2 <= r2 + 1e-6f) return 0.0f;
        AnalyticLightHit hit{};
        if (!IntersectAnalyticLight(Ray(p, wi, kInfinity), light, &hit)) return 0.0f;
        float sinThetaMax2 = Clamp(r2 / d2, 0.0f, 1.0f);
        float cosThetaMax = sqrtf(fmaxf(0.0f, 1.0f - sinThetaMax2));
        float solidAngle = 2.0f * kPi * fmaxf(1e-7f, 1.0f - cosThetaMax);
        return 1.0f / solidAngle;
    }

    if (type == PunctualLightType::kDisk) {
        DiskConeParams dc = ComputeDiskConeParams(light, p);
        if (!dc.valid) return 0.0f;
        float denom = -Dot(wi, dc.nLight);
        if (denom <= 1e-7f) return 0.0f;
        float hitT = dc.z / denom;
        Point3f lp = p + hitT * wi;
        Vec3f off = lp - light.position;
        off -= dc.nLight * Dot(off, dc.nLight);
        if (LengthSquared(off) > light.radius * light.radius * 1.0005f) return 0.0f;

        float xc = Dot(wi, dc.uCone);
        float yc = Dot(wi, dc.vCone);
        float xy2 = xc * xc + yc * yc;
        float denomR2 = (xc * xc) / (dc.a * dc.a) + (yc * yc) / (dc.b * dc.b);
        float rSq = (denomR2 > 1e-24f) ? (xy2 / denomR2) : (0.5f * (dc.a * dc.a + dc.b * dc.b));
        float s = sqrtf(1.0f + rSq);
        return (s * (1.0f + s)) / (2.0f * kPi * dc.a * dc.b);
    }

    if (type == PunctualLightType::kQuad) {
        float exLen = Length(light.edgeU);
        float eyLen = Length(light.edgeV);
        if (exLen <= 1e-5f || eyLen <= 1e-5f) return 0.0f;

        Vec3f az = Vec3f(QuadLightNormal(light));
        float z0Signed = Dot(light.position - p, az);
        if (fabsf(z0Signed) <= 1e-5f) return 0.0f;
        if (z0Signed > 0.0f && (light.flags & kPunctualFlagDoubleSided) == 0u) return 0.0f;

        AnalyticLightHit hit{};
        if (!IntersectAnalyticLight(Ray(p, wi, kInfinity), light, &hit)) return 0.0f;

        Vec3f axRaw = light.edgeU / exLen;
        Vec3f ayRaw = light.edgeV / eyLen;
        if (fabsf(Dot(axRaw, ayRaw)) < 1e-4f) {
            RectQuadSolidAngleSetup sq = SetupRectQuadSolidAngle(light, p);
            return sq.valid ? (1.0f / sq.solidAngle) : 0.0f;
        }
        Point3f v0 = light.position;
        Point3f v1 = v0 + light.edgeU;
        Point3f v2 = v1 + light.edgeV;
        Point3f v3 = v0 + light.edgeV;
        float omega =
            SphericalTriangleSolidAngle(p, v0, v1, v2) + SphericalTriangleSolidAngle(p, v0, v2, v3);
        return (omega > 1e-7f) ? (1.0f / omega) : 0.0f;
    }

    return 0.0f;
}

PBRT_HD bool EvalPhotometricUV(const GpuPunctualLight& light, const Vec3f& dirFromLight,
                               Vec2f* outUv) {
    Frame f = BuildPunctualLightFrame(light);
    Vec3f local = f.ToLocal(dirFromLight);
    if ((light.flags & kPunctualFlagGobo) != 0u) {
        if (local.z <= 1e-5f) return false;
        float cosO = Clamp(light.cosOuter, 0.01f, 0.9999f);
        float tanO = sqrtf(fmaxf(1e-6f, 1.0f - cosO * cosO)) / cosO;
        float c = cosf(light.goboRollRad);
        float s = sinf(light.goboRollRad);
        float rx = c * local.x + s * local.y;
        float ry = -s * local.x + c * local.y;
        float aspect = (light.goboAspect > 1e-4f) ? light.goboAspect : 1.0f;
        float u = 0.5f + 0.5f * (rx / (local.z * tanO * aspect));
        float v = 0.5f + 0.5f * (ry / (local.z * tanO));
        if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f) return false;
        if (outUv != nullptr) *outUv = Vec2f(u, v);
        return true;
    }
    float theta = acosf(Clamp(local.z, -1.0f, 1.0f));
    float phi = atan2f(local.y, local.x);
    if (phi < 0.0f) phi += 2.0f * kPi;
    if (outUv != nullptr) *outUv = Vec2f(phi * kInv2Pi, theta * kInvPi);
    return true;
}

PBRT_HD Vec3f SampleIESDirection(const GpuPunctualLight& light, const AliasEntry* aliasEntries,
                                 const AliasTable2DDesc* aliasDescs, const Vec2f& u2,
                                 float* outPdf) {
    Frame f = BuildPunctualLightFrame(light);
    if (light.profileDistId < 0 || aliasEntries == nullptr || aliasDescs == nullptr) {
        if (outPdf != nullptr) *outPdf = kInv4Pi;
        return Normalize(f.ToWorld(SampleUniformSphere(u2)));
    }
    float pdf2D = 0.0f;
    Vec2f uv = SampleAliasTable2D(aliasEntries, aliasDescs[light.profileDistId], u2, &pdf2D);
    float phi = uv.x * 2.0f * kPi;
    float theta = uv.y * kPi;
    float sinTheta = sinf(theta);
    float cosTheta = cosf(theta);
    Vec3f local(sinTheta * cosf(phi), sinTheta * sinf(phi), cosTheta);
    if (outPdf != nullptr) {
        *outPdf = pdf2D / (2.0f * kPi * kPi * fmaxf(sinTheta, 1e-6f));
    }
    return Normalize(f.ToWorld(local));
}

PBRT_HD float IESDirectionPdf(const GpuPunctualLight& light, const AliasEntry* aliasEntries,
                              const AliasTable2DDesc* aliasDescs, const Vec3f& dirFromLight) {
    if (light.profileDistId < 0 || aliasEntries == nullptr || aliasDescs == nullptr) {
        return kInv4Pi;
    }
    Frame f = BuildPunctualLightFrame(light);
    Vec3f local = f.ToLocal(Normalize(dirFromLight));
    float theta = acosf(Clamp(local.z, -1.0f, 1.0f));
    float phi = atan2f(local.y, local.x);
    if (phi < 0.0f) phi += 2.0f * kPi;
    float pdf2D = AliasTable2DPdf(aliasEntries, aliasDescs[light.profileDistId],
                                  Vec2f(phi * kInv2Pi, theta * kInvPi));
    float sinTheta = sinf(theta);
    return pdf2D / (2.0f * kPi * kPi * fmaxf(sinTheta, 1e-6f));
}

PBRT_HD_NOINLINE Vec3f EvalPhotometricProfile(const GpuPunctualLight& light,
                                              const Vec3f& dirFromLight,
                                              const cudaTextureObject_t* textures,
                                              uint32_t textureCount) {
    Vec2f uv(0.0f, 0.0f);
    if ((light.flags & kPunctualFlagGobo) != 0u) {
        if (!EvalPhotometricUV(light, dirFromLight, &uv)) {
            return Vec3f(0.0f);
        }
    }
#if defined(__CUDA_ARCH__)
    int32_t texId = light.ProfileTexId();
    if (texId < 0 || textures == nullptr || static_cast<uint32_t>(texId) >= textureCount) {
        return Vec3f(1.0f);
    }
    if ((light.flags & kPunctualFlagGobo) == 0u && !EvalPhotometricUV(light, dirFromLight, &uv)) {
        return Vec3f(0.0f);
    }
    if ((light.flags & kPunctualFlagScalarProfile) != 0u) {
        float s = tex2D<float>(textures[texId], uv.x, uv.y);
        return Vec3f(s);
    }
    float4 c = tex2D<float4>(textures[texId], uv.x, uv.y);
    return Vec3f(c.x, c.y, c.z);
#else
    (void)textures;
    (void)textureCount;
    return Vec3f(1.0f);
#endif
}

PBRT_HD_NOINLINE Vec3f EvalQuadProfileTex(const GpuPunctualLight& light, const Point3f& lp,
                                          const cudaTextureObject_t* textures,
                                          uint32_t textureCount) {
#if defined(__CUDA_ARCH__)
    int32_t texId = light.ProfileTexId();
    if (texId < 0 || textures == nullptr || static_cast<uint32_t>(texId) >= textureCount) {
        return Vec3f(1.0f);
    }
    Vec2f quadUv(0.0f, 0.0f);
    if (!ComputeQuadLocalUV(light.position, light.edgeU, light.edgeV, lp, &quadUv)) {
        return Vec3f(1.0f);
    }
    float u = Clamp(quadUv.x, 0.0f, 1.0f);
    float v = Clamp(quadUv.y, 0.0f, 1.0f);
    if ((light.flags & kPunctualFlagScalarProfile) != 0u) {
        return Vec3f(tex2D<float>(textures[texId], u, v));
    }
    float4 c = tex2D<float4>(textures[texId], u, v);
    return Vec3f(c.x, c.y, c.z);
#else
    (void)light;
    (void)lp;
    (void)textures;
    (void)textureCount;
    return Vec3f(1.0f);
#endif
}

PBRT_HD_NOINLINE PunctualSampleResult SampleAnalyticAreaLightDist(
    const GpuPunctualLight& light, const Point3f& p, float errDist, const Normal3f& ng,
    const Vec2f& uShape, const cudaTextureObject_t* textures = nullptr,
    uint32_t textureCount = 0u) {
    PunctualSampleResult res;
    auto type = static_cast<PunctualLightType>(light.type);
    if (type == PunctualLightType::kSphere) {
        float r = light.radius;
        if (r > 1e-5f) {
            Vec3f toCenter = light.position - p;
            float d2 = LengthSquared(toCenter);
            float r2 = r * r;
            if (d2 <= r2 + 1e-6f) return res;
            float d = sqrtf(d2);
            Vec3f wc = toCenter / d;
            float sinThetaMax2 = Clamp(r2 / d2, 0.0f, 1.0f);
            float cosThetaMax = sqrtf(fmaxf(0.0f, 1.0f - sinThetaMax2));
            float solidAngle = 2.0f * kPi * fmaxf(1e-7f, 1.0f - cosThetaMax);
            float cosTheta = (1.0f - uShape.x) + uShape.x * cosThetaMax;
            float sinTheta = sqrtf(fmaxf(0.0f, 1.0f - cosTheta * cosTheta));
            float phi = 2.0f * kPi * uShape.y;
            Frame f = Frame::FromZ(wc);
            Vec3f wi =
                Normalize(f.ToWorld(Vec3f(sinTheta * cosf(phi), sinTheta * sinf(phi), cosTheta)));
            float disc = fmaxf(0.0f, r2 - d2 * sinTheta * sinTheta);
            float hitDist = fmaxf(1e-4f, d * cosTheta - sqrtf(disc));
            Point3f lp = p + wi * hitDist;
            Point3f sOrig = (errDist > 0.0f) ? OffsetRayOriginDist(p, errDist, ng, wi) : p;
            float segLen = Length(lp - sOrig);
            if (segLen <= 1e-4f) return res;
            res.wi = Normalize(lp - sOrig);
            Vec3f profile = (light.ProfileTexId() >= 0)
                                ? EvalPhotometricProfile(light, -res.wi, textures, textureCount)
                                : Vec3f(1.0f);
            res.profileScale = profile;
            res.radiance = light.colorIntensity * profile;
            res.hitPoint = lp;
            res.tMax = segLen * 0.999f;
            res.pdf = 1.0f / solidAngle;
            res.shadowOrig = sOrig;
            res.isDelta = false;
            res.valid =
                (Luminance(res.radiance) > 0.0f || (light.spdId >= 0 && Luminance(profile) > 0.0f));
            return res;
        }
    }

    if (type == PunctualLightType::kDisk) {
        DiskConeParams dc = ComputeDiskConeParams(light, p);
        if (!dc.valid) return res;

        float alpha = 2.0f * kPi * uShape.x;
        float cosA = cosf(alpha);
        float sinA = sinf(alpha);
        float ax = dc.a * cosA;
        float by = dc.b * sinA;
        float rSq = ax * ax + by * by;
        float rLen = sqrtf(fmaxf(1e-24f, rSq));
        float cosPhi = ax / rLen;
        float sinPhi = by / rLen;

        float s = sqrtf(1.0f + rSq);
        float deltaZ = rSq / (s * (1.0f + s));
        float zc = 1.0f - uShape.y * deltaZ;
        float sinTheta = sqrtf(fmaxf(0.0f, uShape.y * deltaZ * (2.0f - uShape.y * deltaZ)));
        Vec3f wiCone = Normalize((sinTheta * cosPhi) * dc.uCone + (sinTheta * sinPhi) * dc.vCone +
                                 zc * dc.wAxis);

        float denom = -Dot(wiCone, dc.nLight);
        if (denom <= 1e-7f) return res;
        float hitT = dc.z / denom;
        Point3f lp = p + hitT * wiCone;
        Vec3f off = lp - light.position;
        off -= dc.nLight * Dot(off, dc.nLight);
        float offLen2 = LengthSquared(off);
        if (offLen2 > light.radius * light.radius) {
            lp = light.position + off * (light.radius / sqrtf(offLen2));
        }

        Point3f sOrig = (errDist > 0.0f) ? OffsetRayOriginDist(p, errDist, ng, wiCone) : p;
        Vec3f seg = lp - sOrig;
        float segLen = Length(seg);
        if (segLen <= 1e-4f) return res;

        float pdf = (s * (1.0f + s)) / (2.0f * kPi * dc.a * dc.b);
        res.wi = seg / segLen;
        Vec3f profile = (light.ProfileTexId() >= 0)
                            ? EvalPhotometricProfile(light, -res.wi, textures, textureCount)
                            : Vec3f(1.0f);
        res.profileScale = profile;
        res.radiance = light.colorIntensity * profile;
        res.hitPoint = lp;
        res.tMax = segLen * 0.999f;
        res.pdf = pdf;
        res.shadowOrig = sOrig;
        res.isDelta = false;
        res.valid = (pdf > 1e-8f && (Luminance(res.radiance) > 0.0f ||
                                     (light.spdId >= 0 && Luminance(profile) > 0.0f)));
        return res;
    }

    if (type == PunctualLightType::kQuad) {
        float exLen = Length(light.edgeU);
        float eyLen = Length(light.edgeV);
        if (exLen <= 1e-5f || eyLen <= 1e-5f) return res;

        Vec3f axRaw = light.edgeU / exLen;
        Vec3f ayRaw = light.edgeV / eyLen;
        if (fabsf(Dot(axRaw, ayRaw)) < 1e-4f) {
            RectQuadSolidAngleSetup sq = SetupRectQuadSolidAngle(light, p);
            if (!sq.valid) return res;

            float b0sq = sq.b0 * sq.b0;
            float k = 2.0f * kPi - sq.g2 - sq.g3;
            float au = uShape.x * sq.solidAngle + k;
            float sinAu = sinf(au);
            if (fabsf(sinAu) <= 1e-6f) sinAu = (sinAu >= 0.0f) ? 1e-6f : -1e-6f;
            float fu = (cosf(au) * sq.b0 - sq.b1) / sinAu;
            float cu = Clamp((fu >= 0.0f ? 1.0f : -1.0f) / sqrtf(fu * fu + b0sq), -1.0f, 1.0f);
            float xu = Clamp(-(cu * sq.z) / sqrtf(fmaxf(1e-12f, 1.0f - cu * cu)), sq.x0, sq.x1);
            float dVal = sqrtf(xu * xu + sq.z * sq.z);
            float h0 = sq.y0 / sqrtf(dVal * dVal + sq.y0 * sq.y0);
            float h1 = sq.y1 / sqrtf(dVal * dVal + sq.y1 * sq.y1);
            float hv = h0 + uShape.y * (h1 - h0);
            float hv2 = hv * hv;
            float yv = (hv2 < 1.0f - 1e-12f) ? (hv * dVal) / sqrtf(1.0f - hv2) : sq.y1;
            yv = Clamp(yv, sq.y0, sq.y1);

            Point3f lp = p + sq.ax * xu + sq.ay * yv + sq.az * sq.z;
            Vec3f dirEst = Normalize(lp - p);
            Point3f sOrig = (errDist > 0.0f) ? OffsetRayOriginDist(p, errDist, ng, dirEst) : p;
            Vec3f seg = lp - sOrig;
            float segLen = Length(seg);
            if (segLen <= 1e-4f) return res;

            Vec3f profile = (light.ProfileTexId() >= 0)
                                ? EvalQuadProfileTex(light, lp, textures, textureCount)
                                : Vec3f(1.0f);
            res.wi = seg / segLen;
            res.profileScale = profile;
            res.radiance = light.colorIntensity * profile;
            res.hitPoint = lp;
            res.tMax = segLen * 0.999f;
            res.pdf = 1.0f / sq.solidAngle;
            res.shadowOrig = sOrig;
            res.isDelta = false;
            res.valid =
                (Luminance(res.radiance) > 0.0f || (light.spdId >= 0 && Luminance(profile) > 0.0f));
            return res;
        }

        // Sheared parallelogram: exact 2-triangle Arvo spherical-triangle solid-angle sampling
        Vec3f az = Vec3f(QuadLightNormal(light));
        float z0Signed = Dot(light.position - p, az);
        if (fabsf(z0Signed) <= 1e-5f) return res;
        if (z0Signed > 0.0f) {
            if ((light.flags & kPunctualFlagDoubleSided) == 0u) return res;
            az = -az;
        }

        Point3f v0 = light.position;
        Point3f v1 = v0 + light.edgeU;
        Point3f v2 = v1 + light.edgeV;
        Point3f v3 = v0 + light.edgeV;
        float om0 = SphericalTriangleSolidAngle(p, v0, v1, v2);
        float om1 = SphericalTriangleSolidAngle(p, v0, v2, v3);
        float omega = om0 + om1;
        if (omega <= 1e-7f) return res;

        float p0 = om0 / omega;
        Vec3f wi(0.0f);
        float unusedOm = 0.0f;
        bool ok = false;
        if (uShape.x < p0) {
            float u1 = Clamp(uShape.x / fmaxf(p0, 1e-7f), 0.0f, 1.0f);
            ok = SampleSphericalTriangle(p, v0, v1, v2, {u1, uShape.y}, &wi, &unusedOm);
        } else {
            float u1 = Clamp((uShape.x - p0) / fmaxf(1.0f - p0, 1e-7f), 0.0f, 1.0f);
            ok = SampleSphericalTriangle(p, v0, v2, v3, {u1, uShape.y}, &wi, &unusedOm);
        }
        if (!ok) return res;

        float denom = Dot(wi, az);
        if (fabsf(denom) <= 1e-7f) return res;
        float hitT = Dot(v0 - p, az) / denom;
        if (hitT <= 1e-4f) return res;
        Point3f lp = p + hitT * wi;

        Point3f sOrig = (errDist > 0.0f) ? OffsetRayOriginDist(p, errDist, ng, wi) : p;
        Vec3f seg = lp - sOrig;
        float segLen = Length(seg);
        if (segLen <= 1e-4f) return res;

        Vec3f profile = (light.ProfileTexId() >= 0)
                            ? EvalQuadProfileTex(light, lp, textures, textureCount)
                            : Vec3f(1.0f);
        res.wi = seg / segLen;
        res.profileScale = profile;
        res.radiance = light.colorIntensity * profile;
        res.hitPoint = lp;
        res.tMax = segLen * 0.999f;
        res.pdf = 1.0f / omega;
        res.shadowOrig = sOrig;
        res.isDelta = false;
        res.valid =
            (Luminance(res.radiance) > 0.0f || (light.spdId >= 0 && Luminance(profile) > 0.0f));
        return res;
    }
    return res;
}

PBRT_HD uint32_t SampleDirectionalIndex(const float* directionalCdf, uint32_t count, float u) {
    if (directionalCdf == nullptr || count <= 1u) return 0u;
    uint32_t lo = 0u;
    uint32_t hi = count - 1u;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1u;
        if (u < directionalCdf[mid + 1u]) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    return lo;
}

PBRT_HD PunctualSampleResult SamplePunctualLightDist(const GpuPunctualLight& light,
                                                     const Point3f& p, float errDist,
                                                     const Normal3f& ng, const Vec2f& uShape,
                                                     const cudaTextureObject_t* textures,
                                                     uint32_t textureCount) {
    PunctualSampleResult res;
    auto type = static_cast<PunctualLightType>(light.type);
    if (type == PunctualLightType::kDirectional) {
        res.wi = -light.direction;
        res.radiance = light.colorIntensity;
        res.tMax = kInfinity;
        res.pdf = 1.0f;
        res.isDelta = true;
        res.shadowOrig = (errDist > 0.0f) ? OffsetRayOriginDist(p, errDist, ng, res.wi) : p;
        res.valid = (Luminance(res.radiance) > 0.0f || light.spdId >= 0);
        return res;
    }

    if (type == PunctualLightType::kSphere || type == PunctualLightType::kDisk ||
        type == PunctualLightType::kQuad) {
        return SampleAnalyticAreaLightDist(light, p, errDist, ng, uShape, textures, textureCount);
    }

    Vec3f toLight = light.position - p;
    float dist = Length(toLight);
    if (dist <= 1e-4f) return res;
    Vec3f dirEst = toLight / dist;
    Point3f shadowOrig = (errDist > 0.0f) ? OffsetRayOriginDist(p, errDist, ng, dirEst) : p;
    Vec3f seg = light.position - shadowOrig;
    float segLen = Length(seg);
    if (segLen <= 1e-4f) return res;

    Vec3f wi = seg / segLen;
    float att = (1.0f / (segLen * segLen)) * EvalPunctualRangeFalloff(segLen, light.range) *
                EvalSpotConeFalloff(light, -wi);

    Vec3f profile = EvalPhotometricProfile(light, -wi, textures, textureCount);
    res.wi = wi;
    res.profileScale = profile * att;
    res.radiance = light.colorIntensity * res.profileScale;
    res.hitPoint = light.position;
    res.tMax = segLen * 0.999f;
    res.pdf = 1.0f;
    res.shadowOrig = shadowOrig;
    res.isDelta = true;
    res.valid = (att > 0.0f && (Luminance(res.radiance) > 0.0f ||
                                (light.spdId >= 0 && Luminance(profile) > 0.0f)));
    return res;
}

PBRT_HD PunctualSampleResult SamplePunctualLightDist(const GpuPunctualLight& light,
                                                     const Point3f& p, float errDist,
                                                     const Normal3f& ng) {
    return SamplePunctualLightDist(light, p, errDist, ng, Vec2f(0.5f, 0.5f), nullptr, 0u);
}

PBRT_HD PunctualSampleResult SamplePunctualLight(const GpuPunctualLight& light, const Point3f& p,
                                                 const Vec3f& pErr, const Normal3f& ng) {
    return SamplePunctualLightDist(light, p, Dot(Abs(ng), pErr), ng);
}

PBRT_HD LightSampleResult SampleLightBVH(
    const LightBVHNode* __restrict__ nodes, const GpuAreaLight* __restrict__ lights,
    const GpuPunctualLight* __restrict__ punctualLights,
    const AliasEntry* __restrict__ aliasEntries, const AliasTable2DDesc* __restrict__ aliasDescs,
    const cudaTextureObject_t* __restrict__ textures, uint32_t textureCount, uint32_t nodeCount,
    const Point3f& p, float errDist, const Normal3f& ng, const Normal3f& n, bool hasNormal,
    float uSelect, const Vec2f& uPos) {
    LightSampleResult res;
    if (nodes == nullptr || nodeCount == 0u) return res;

    Point3f bvhOrig = (errDist > 0.0f) ? OffsetRayOriginDist(p, errDist, ng, Vec3f(n)) : p;
    uint32_t nodeIdx = 0u;
    float pmf = 1.0f;
    float u = Clamp(uSelect, 0.0f, 0.999999f);

    while (nodes[nodeIdx].isLeaf == 0u) {
        uint32_t leftIdx = nodeIdx + 1u;
        uint32_t rightIdx = nodes[nodeIdx].leftOrLight;
        float wL = LightClusterImportance(nodes[leftIdx], bvhOrig, n, hasNormal);
        float wR = LightClusterImportance(nodes[rightIdx], bvhOrig, n, hasNormal);
        float sum = wL + wR;
        float pL = (sum > 0.0f) ? (wL / sum) : 0.5f;

        if (pL >= 1.0f || (pL > 0.0f && u < pL)) {
            u = Clamp(u / fmaxf(pL, 1e-6f), 0.0f, 0.999999f);
            pmf *= pL;
            nodeIdx = leftIdx;
        } else {
            float pR = 1.0f - pL;
            u = Clamp((u - pL) / fmaxf(pR, 1e-6f), 0.0f, 0.999999f);
            pmf *= pR;
            nodeIdx = rightIdx;
        }
    }

    const LightBVHNode leaf = nodes[nodeIdx];
    if (leaf.isLeaf == 2u) {
        if (punctualLights == nullptr) return res;
        uint32_t pIdx = leaf.leftOrLight;
        const GpuPunctualLight pl = punctualLights[pIdx];
        PunctualSampleResult ps =
            SamplePunctualLightDist(pl, p, errDist, ng, uPos, textures, textureCount);
        if (!ps.valid) return res;
        res.lightIdx = pIdx;
        res.pmf = pmf;
        res.lightPoint = ps.hitPoint;
        res.lightNormal = (static_cast<PunctualLightType>(pl.type) == PunctualLightType::kQuad)
                              ? QuadLightNormal(pl)
                              : Normal3f(Normalize(pl.direction));
        res.radiance = ps.radiance;
        res.texScale = ps.profileScale;
        res.spdId = pl.spdId;
        res.areaPdf = ps.isDelta ? pmf : (pmf * ps.pdf);
        res.tMax = ps.tMax;
        res.shadowOrig = ps.shadowOrig;
        res.wi = ps.wi;
        res.isPunctual = true;
        res.isDelta = ps.isDelta;
        res.valid = (res.areaPdf > 1e-10f);
        return res;
    }

    if (lights == nullptr) return res;
    uint32_t lightIdx = leaf.leftOrLight;
    const GpuAreaLight light = lights[lightIdx];
    Vec2f uTri = uPos;
    float texPdf = 1.0f;
    if (light.distId >= 0 && aliasEntries != nullptr && aliasDescs != nullptr) {
        uTri = SampleAliasTable2D(aliasEntries, aliasDescs[light.distId], uPos, &texPdf);
    }
    Vec2f bary = SampleUniformTriangle(uTri);
    float b0 = bary.x;
    float b1 = bary.y;
    float b2 = 1.0f - b0 - b1;

    Point3f lp = b0 * light.v0 + b1 * light.v1 + b2 * light.v2;
    Vec3f toLight = lp - p;
    float dist2 = LengthSquared(toLight);
    if (dist2 <= 1e-10f) return res;
    float dist = sqrtf(dist2);
    Vec3f wiEst = toLight / dist;
    Point3f shadowOrig = (errDist > 0.0f) ? OffsetRayOriginDist(p, errDist, ng, wiEst) : p;
    Vec3f seg = lp - shadowOrig;
    float seg2 = LengthSquared(seg);
    if (seg2 <= 1e-10f) return res;
    float segLen = sqrtf(seg2);
    Vec3f wi = seg / segLen;

    float dotLight = Dot(light.normal, -wi);
    float cosLight = light.IsDoubleSided() ? fabsf(dotLight) : dotLight;
    if (cosLight <= 0.0f) return res;

    float areaPdf = texPdf / fmaxf(light.area, 1e-10f);
    float solidAnglePdf = pmf * areaPdf * seg2 / cosLight;
    if (solidAnglePdf <= 1e-10f) return res;

    res.lightIdx = lightIdx;
    res.pmf = pmf;
    res.lightPoint = lp;
    res.lightNormal = (light.IsDoubleSided() && dotLight < 0.0f) ? -light.normal : light.normal;
    res.radiance = light.radiance;
    res.uv = b0 * light.uv0 + b1 * light.uv1 + b2 * light.uv2;
    res.b0 = b0;
    res.b1 = b1;
    res.texPdf = texPdf;
    res.emissiveTexId = light.emissiveTexId;
    res.spdId = light.spdId;
    res.areaPdf = solidAnglePdf;
    res.tMax = segLen * 0.999f;
    res.shadowOrig = shadowOrig;
    res.wi = wi;
    res.isPunctual = false;
    res.isDelta = false;
    res.valid = true;
    return res;
}

PBRT_HD LightSampleResult SampleLightBVH(const LightBVHNode* __restrict__ nodes,
                                         const GpuAreaLight* __restrict__ lights,
                                         uint32_t nodeCount, const Point3f& p, const Normal3f& n,
                                         bool hasNormal, float uSelect, const Vec2f& uPos) {
    return SampleLightBVH(nodes, lights, nullptr, nullptr, nullptr, nullptr, 0u, nodeCount, p, 0.0f,
                          n, n, hasNormal, uSelect, uPos);
}

PBRT_HD bool PortalVisibleFrom(const GpuPortalLight& portal, const Point3f& p, const Normal3f& n,
                               bool hasNormal) {
    if (portal.area <= 1e-8f) return false;
    if (fabsf(Dot(p - portal.p0, portal.normal)) <= 1e-5f) return false;
    if (hasNormal) {
        Point3f p1 = portal.p0 + portal.edgeU;
        Point3f p2 = p1 + portal.edgeV;
        Point3f p3 = portal.p0 + portal.edgeV;
        if (Dot(portal.p0 - p, n) <= 0.0f && Dot(p1 - p, n) <= 0.0f && Dot(p2 - p, n) <= 0.0f &&
            Dot(p3 - p, n) <= 0.0f) {
            return false;
        }
    }
    return true;
}

PBRT_HD float PortalSolidAngle(const GpuPortalLight& portal, const Point3f& p) {
    Point3f v0 = portal.p0;
    Point3f v1 = v0 + portal.edgeU;
    Point3f v2 = v1 + portal.edgeV;
    Point3f v3 = v0 + portal.edgeV;
    return SphericalTriangleSolidAngle(p, v0, v1, v2) + SphericalTriangleSolidAngle(p, v0, v2, v3);
}

PBRT_HD bool RayHitsPortal(const GpuPortalLight& portal, const Point3f& p, const Vec3f& wi) {
    float denom = Dot(wi, portal.normal);
    if (fabsf(denom) <= 1e-7f) return false;
    float t = Dot(portal.p0 - p, portal.normal) / denom;
    if (t <= 1e-4f) return false;
    Point3f hitP = p + t * wi;
    Vec2f quadUv(0.0f, 0.0f);
    if (!ComputeQuadLocalUV(portal.p0, portal.edgeU, portal.edgeV, hitP, &quadUv)) return false;
    return (quadUv.x >= -1e-5f && quadUv.x <= 1.00001f && quadUv.y >= -1e-5f &&
            quadUv.y <= 1.00001f);
}

PBRT_HD float PortalSolidAnglePdfList(const GpuPortalLight* __restrict__ portals,
                                      uint32_t portalCount, const Point3f& p, const Normal3f& n,
                                      bool hasNormal, const Vec3f& wi,
                                      float* outOmegaSum = nullptr) {
    if (portals == nullptr || portalCount == 0u) {
        if (outOmegaSum != nullptr) *outOmegaSum = 0.0f;
        return 0.0f;
    }
    float omegaSum = 0.0f;
    uint32_t hitCount = 0u;
    for (uint32_t k = 0u; k < portalCount; ++k) {
        const GpuPortalLight portal = portals[k];
        if (!PortalVisibleFrom(portal, p, n, hasNormal)) continue;
        float om = PortalSolidAngle(portal, p);
        if (om <= 1e-7f) continue;
        omegaSum += om;
        if (RayHitsPortal(portal, p, wi)) {
            ++hitCount;
        }
    }
    if (outOmegaSum != nullptr) *outOmegaSum = omegaSum;
    if (omegaSum <= 1e-5f || hitCount == 0u) return 0.0f;
    return static_cast<float>(hitCount) / omegaSum;
}

PBRT_HD float InfiniteLightsPdfWithPortalsList(const GpuInfiniteLight* __restrict__ infLights,
                                               uint32_t infCount,
                                               const GpuPortalLight* __restrict__ portals,
                                               uint32_t portalCount, const Point3f& p,
                                               const Normal3f& n, bool hasNormal, const Vec3f& wi) {
    float envPdf = InfiniteLightsPdfList(infLights, infCount, wi);
    if (portals == nullptr || portalCount == 0u) return envPdf;
    float omegaSum = 0.0f;
    float portalPdf = PortalSolidAnglePdfList(portals, portalCount, p, n, hasNormal, wi, &omegaSum);
    if (omegaSum <= 1e-5f) return envPdf;
    constexpr float kWPortal = 0.85f;
    constexpr float kWEnv = 0.15f;
    return kWPortal * portalPdf + kWEnv * envPdf;
}

PBRT_HD bool SampleInfiniteLightsWithPortalsList(const GpuInfiniteLight* __restrict__ infLights,
                                                 uint32_t infCount,
                                                 const GpuPortalLight* __restrict__ portals,
                                                 uint32_t portalCount, const Point3f& p,
                                                 const Normal3f& n, bool hasNormal, float uPick,
                                                 const Vec2f& u2, Vec3f* outWi, Vec3f* outRad,
                                                 float* outPdf) {
    if (infLights == nullptr || infCount == 0u) return false;
    if (portals != nullptr && portalCount > 0u) {
        float omegaSum = 0.0f;
        uint32_t lastVisible = 0xFFFFFFFFu;
        for (uint32_t k = 0u; k < portalCount; ++k) {
            const GpuPortalLight portal = portals[k];
            if (!PortalVisibleFrom(portal, p, n, hasNormal)) continue;
            float om = PortalSolidAngle(portal, p);
            if (om <= 1e-7f) continue;
            omegaSum += om;
            lastVisible = k;
        }
        if (omegaSum > 1e-5f && lastVisible != 0xFFFFFFFFu) {
            constexpr float kWPortal = 0.85f;
            constexpr float kWEnv = 0.15f;
            if (uPick < kWPortal) {
                float uPort = Clamp(uPick / kWPortal, 0.0f, 0.999999f);
                float target = uPort * omegaSum;
                float acc = 0.0f;
                uint32_t chosen = lastVisible;
                float chosenOm = 0.0f;
                float chosenStart = 0.0f;
                for (uint32_t k = 0u; k < portalCount; ++k) {
                    const GpuPortalLight portal = portals[k];
                    if (!PortalVisibleFrom(portal, p, n, hasNormal)) continue;
                    float om = PortalSolidAngle(portal, p);
                    if (om <= 1e-7f) continue;
                    if (acc + om >= target || k == lastVisible) {
                        chosen = k;
                        chosenOm = om;
                        chosenStart = acc;
                        break;
                    }
                    acc += om;
                }
                const GpuPortalLight portal = portals[chosen];
                Point3f v0 = portal.p0;
                Point3f v1 = v0 + portal.edgeU;
                Point3f v2 = v1 + portal.edgeV;
                Point3f v3 = v0 + portal.edgeV;
                float om0 = SphericalTriangleSolidAngle(p, v0, v1, v2);
                float om1 = SphericalTriangleSolidAngle(p, v0, v2, v3);
                float omTot = fmaxf(1e-7f, om0 + om1);
                float uTri =
                    Clamp((target - chosenStart) / fmaxf(chosenOm, 1e-7f), 0.0f, 0.999999f);
                float pTri0 = om0 / omTot;
                Vec3f wi(0.0f);
                float unusedOm = 0.0f;
                bool ok = false;
                if (uTri < pTri0 || om1 <= 1e-7f) {
                    ok = SampleSphericalTriangle(p, v0, v1, v2, u2, &wi, &unusedOm);
                } else {
                    ok = SampleSphericalTriangle(p, v0, v2, v3, u2, &wi, &unusedOm);
                }
                if (!ok) return false;

                float portalPdf = (portalCount == 1u)
                                      ? (1.0f / omegaSum)
                                      : PortalSolidAnglePdfList(portals, portalCount, p, n,
                                                                hasNormal, wi, nullptr);
                float envPdf = InfiniteLightsPdfList(infLights, infCount, wi);
                float totalPdf = kWPortal * portalPdf + kWEnv * envPdf;
                if (totalPdf <= 1e-10f) return false;
                *outWi = wi;
                *outPdf = totalPdf;
                if (outRad != nullptr) {
                    *outRad = EvalAllInfiniteLightsList(infLights, infCount, wi);
                }
                return true;
            }
            float uInf = Clamp((uPick - kWPortal) / kWEnv, 0.0f, 0.999999f);
            Vec3f wi(0.0f);
            float envPdf = 0.0f;
            if (!SampleInfiniteLightsList(infLights, infCount, uInf, u2, &wi, outRad, &envPdf)) {
                return false;
            }
            float portalPdf =
                PortalSolidAnglePdfList(portals, portalCount, p, n, hasNormal, wi, nullptr);
            float totalPdf = kWPortal * portalPdf + kWEnv * envPdf;
            if (totalPdf <= 1e-10f) return false;
            *outWi = wi;
            *outPdf = totalPdf;
            return true;
        }
    }
    return SampleInfiniteLightsList(infLights, infCount, uPick, u2, outWi, outRad, outPdf);
}

template <typename SceneT>
PBRT_HD float PortalSolidAnglePdf(const SceneT& scene, const Point3f& p, const Normal3f& n,
                                  bool hasNormal, const Vec3f& wi) {
    return PortalSolidAnglePdfList(scene.portals, scene.portalCount, p, n, hasNormal, wi, nullptr);
}

template <typename SceneT>
PBRT_HD float InfiniteLightsPdfWithPortals(const SceneT& scene, const Point3f& p, const Normal3f& n,
                                           bool hasNormal, const Vec3f& wi) {
    return InfiniteLightsPdfWithPortalsList(scene.infiniteLights, scene.infiniteLightCount,
                                            scene.portals, scene.portalCount, p, n, hasNormal, wi);
}

template <typename SceneT>
PBRT_HD EnvMapSample SampleInfiniteLightsWithPortals(const SceneT& scene, const Point3f& p,
                                                     const Normal3f& n, bool hasNormal, float uPick,
                                                     const Vec2f& u2) {
    EnvMapSample res;
    res.valid = SampleInfiniteLightsWithPortalsList(
        scene.infiniteLights, scene.infiniteLightCount, scene.portals, scene.portalCount, p, n,
        hasNormal, uPick, u2, &res.wi, &res.radiance, &res.pdf);
    return res;
}

} // namespace pbrt
