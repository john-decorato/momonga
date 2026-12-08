#pragma once

#include "accel/bvh_common.cuh"
#include "core/math.cuh"

#include <cstdint>

namespace pbrt {

struct alignas(16) GpuCurve {
    Point3f p0;
    float w0;
    Point3f p1;
    float w1;
    Point3f p2;
    uint32_t matId;
    Point3f p3;
    uint32_t flags;
};
static_assert(sizeof(GpuCurve) == 64, "GpuCurve must be 64 bytes");
static_assert(alignof(GpuCurve) == 16, "GpuCurve must be 16-byte aligned");

struct alignas(16) GpuSpherePrim {
    Point3f center;
    float radius;
    uint32_t matId;
    uint32_t flags;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(GpuSpherePrim) == 32, "GpuSpherePrim must be 32 bytes");
static_assert(alignof(GpuSpherePrim) == 16, "GpuSpherePrim must be 16-byte aligned");

struct ExtraPrimHit {
    bool hit = false;
    float t = kInfinity;
    uint32_t primType = 0u; // 1 = sphere, 2 = curve
    uint32_t primIdx = 0u;
    uint32_t matId = 0u;
    Point3f p{0.0f, 0.0f, 0.0f};
    Vec3f pError{0.0f, 0.0f, 0.0f};
    Normal3f ng{0.0f, 1.0f, 0.0f};
    Normal3f ns{0.0f, 1.0f, 0.0f};
    Vec3f dpdu{1.0f, 0.0f, 0.0f};
    Vec2f uv{0.0f, 0.0f};
};

PBRT_HD Vec3f EvalCubicBezierPos(const GpuCurve& c, float u) {
    float v = 1.0f - u;
    float v2 = v * v;
    float u2 = u * u;
    return (v2 * v) * c.p0 + (3.0f * v2 * u) * c.p1 + (3.0f * v * u2) * c.p2 + (u2 * u) * c.p3;
}

PBRT_HD Vec3f EvalCubicBezierDeriv(const GpuCurve& c, float u) {
    float v = 1.0f - u;
    return 3.0f * (v * v * (c.p1 - c.p0) + 2.0f * v * u * (c.p2 - c.p1) + u * u * (c.p3 - c.p2));
}

PBRT_HD bool IntersectSpherePrim(const Ray& ray, const GpuSpherePrim& sp, uint32_t spIdx,
                                 ExtraPrimHit* outHit) {
    float r = fmaxf(1e-6f, sp.radius);
    Vec3f oc = ray.o - sp.center;
    float proj = Dot(oc, ray.d);
    // Shift origin projection per Majercik (2018) to avoid catastrophic cancellation
    Vec3f perp = oc - proj * ray.d;
    float disc = r * r - LengthSquared(perp);
    if (disc < 0.0f) return false;

    float h = sqrtf(disc);
    float t0 = -proj - h;
    float t1 = -proj + h;
    float t = (t0 > 1e-4f) ? t0 : ((t1 > 1e-4f) ? t1 : -1.0f);
    if (t <= 1e-4f || t >= ray.tMax) return false;

    if (outHit != nullptr) {
        Point3f pRaw = ray.o + t * ray.d;
        Vec3f n = Normalize(pRaw - sp.center);
        Point3f pRefined = sp.center + n * r;
        float phi = atan2f(n.z, n.x);
        if (phi < 0.0f) phi += 2.0f * kPi;
        float theta = acosf(Clamp(n.y, -1.0f, 1.0f));
        Vec3f dpdu(-n.z, 0.0f, n.x);
        if (LengthSquared(dpdu) < 1e-8f) dpdu = Vec3f(1.0f, 0.0f, 0.0f);

        outHit->hit = true;
        outHit->t = t;
        outHit->primType = 1u;
        outHit->primIdx = spIdx;
        outHit->matId = sp.matId;
        outHit->p = pRefined;
        outHit->pError = Gamma(5) * Abs(pRefined);
        outHit->ng = n;
        outHit->ns = n;
        outHit->dpdu = Normalize(dpdu);
        outHit->uv = Vec2f(phi * (0.5f * kInvPi), theta * kInvPi);
    }
    return true;
}

PBRT_HD bool IntersectCubicBezierCurve(const Ray& ray, const GpuCurve& c, uint32_t curveIdx,
                                       ExtraPrimHit* outHit) {
    float maxR = 0.5f * fmaxf(c.w0, c.w1) * 1.15f;
    Point3f bMin = Min(Min(c.p0, c.p1), Min(c.p2, c.p3)) - Vec3f(maxR);
    Point3f bMax = Max(Max(c.p0, c.p1), Max(c.p2, c.p3)) + Vec3f(maxR);

    float tMinBox = 0.0f;
    float tMaxBox = ray.tMax;
    const float org[3] = {ray.o.x, ray.o.y, ray.o.z};
    const float dir[3] = {ray.d.x, ray.d.y, ray.d.z};
    const float mn[3] = {bMin.x, bMin.y, bMin.z};
    const float mx[3] = {bMax.x, bMax.y, bMax.z};
    for (int k = 0; k < 3; ++k) {
        if (fabsf(dir[k]) < 1e-8f) {
            if (org[k] < mn[k] || org[k] > mx[k]) return false;
        } else {
            float invD = 1.0f / dir[k];
            float t0 = (mn[k] - org[k]) * invD;
            float t1 = (mx[k] - org[k]) * invD;
            if (t0 > t1) {
                float tmp = t0;
                t0 = t1;
                t1 = tmp;
            }
            tMinBox = fmaxf(tMinBox, t0);
            tMaxBox = fminf(tMaxBox, t1);
            if (tMinBox > tMaxBox) return false;
        }
    }

    constexpr int kSegments = 8;
    float bestT = ray.tMax;
    float bestU = 0.0f;
    bool found = false;
    Point3f prevPt = c.p0;
    for (int s = 0; s < kSegments; ++s) {
        float u0 = static_cast<float>(s) * (1.0f / static_cast<float>(kSegments));
        float u1 = static_cast<float>(s + 1) * (1.0f / static_cast<float>(kSegments));
        Point3f nextPt = EvalCubicBezierPos(c, u1);
        Vec3f seg = nextPt - prevPt;
        Vec3f w = ray.o - prevPt;
        float a = 1.0f; // Dot(ray.d, ray.d) assumed unit
        float b = Dot(ray.d, seg);
        float cLen = Dot(seg, seg);
        float dDot = Dot(ray.d, w);
        float eDot = Dot(seg, w);
        float denom = a * cLen - b * b;

        float sc = 0.0f;
        float tc = 0.0f;
        if (denom > 1e-10f) {
            sc = (b * eDot - cLen * dDot) / denom;
            tc = (a * eDot - b * dDot) / denom;
        } else {
            sc = -dDot;
            tc = 0.0f;
        }
        tc = Clamp(tc, 0.0f, 1.0f);
        sc = Dot(ray.d, (prevPt + tc * seg) - ray.o);
        if (sc > 1e-4f && sc < bestT) {
            Point3f pRay = ray.o + sc * ray.d;
            Point3f pSeg = prevPt + tc * seg;
            float uMid = Lerp(tc, u0, u1);
            float rSeg = 0.5f * fmaxf(1e-5f, Lerp(uMid, c.w0, c.w1));
            float dist2 = LengthSquared(pRay - pSeg);
            if (dist2 <= rSeg * rSeg) {
                float sinAlpha = sqrtf(fmaxf(0.05f, 1.0f - (b * b) / fmaxf(1e-10f, cLen)));
                float backT = sqrtf(fmaxf(0.0f, rSeg * rSeg - dist2)) / sinAlpha;
                float tHit = sc - backT;
                if (tHit > 1e-4f && tHit < bestT) {
                    bestT = tHit;
                    bestU = uMid;
                    found = true;
                }
            }
        }
        prevPt = nextPt;
    }

    if (!found) return false;
    if (outHit != nullptr) {
        Point3f pHit = ray.o + bestT * ray.d;
        Point3f pCenter = EvalCubicBezierPos(c, bestU);
        Vec3f tang = EvalCubicBezierDeriv(c, bestU);
        Vec3f dpdu = (LengthSquared(tang) > 1e-10f) ? Normalize(tang) : Vec3f(0.0f, 1.0f, 0.0f);
        Vec3f radial = pHit - (pCenter + Dot(pHit - pCenter, dpdu) * dpdu);
        Normal3f n = (LengthSquared(radial) > 1e-12f) ? Normalize(radial) : Normalize(-ray.d);
        float rMid = 0.5f * Lerp(bestU, c.w0, c.w1);

        outHit->hit = true;
        outHit->t = bestT;
        outHit->primType = 2u;
        outHit->primIdx = curveIdx;
        outHit->matId = c.matId;
        outHit->p = pHit;
        outHit->pError = Vec3f(Gamma(5) * fmaxf(rMid, 1e-4f));
        outHit->ng = n;
        outHit->ns = n;
        outHit->dpdu = dpdu;
        outHit->uv = Vec2f(bestU, 0.5f);
    }
    return true;
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    ExtraPrimHit
    IntersectExtraPrimitives(const Ray& ray, const GpuCurve* curves, uint32_t curveCount,
                             const GpuSpherePrim* spheres, uint32_t sphereCount) {
    ExtraPrimHit best;
    best.t = ray.tMax;
    Ray activeRay = ray;

    for (uint32_t i = 0u; i < sphereCount; ++i) {
        ExtraPrimHit cand;
        if (IntersectSpherePrim(activeRay, spheres[i], i, &cand)) {
            best = cand;
            activeRay.tMax = cand.t;
        }
    }
    for (uint32_t i = 0u; i < curveCount; ++i) {
        ExtraPrimHit cand;
        if (IntersectCubicBezierCurve(activeRay, curves[i], i, &cand)) {
            best = cand;
            activeRay.tMax = cand.t;
        }
    }
    return best;
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    bool
    OccludedExtraPrimitives(const Ray& ray, const GpuCurve* curves, uint32_t curveCount,
                            const GpuSpherePrim* spheres, uint32_t sphereCount) {
    for (uint32_t i = 0u; i < sphereCount; ++i) {
        if (IntersectSpherePrim(ray, spheres[i], i, nullptr)) return true;
    }
    for (uint32_t i = 0u; i < curveCount; ++i) {
        if (IntersectCubicBezierCurve(ray, curves[i], i, nullptr)) return true;
    }
    return false;
}

} // namespace pbrt
