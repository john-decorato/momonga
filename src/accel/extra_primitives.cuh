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
    uint32_t matId = 0u;
    float errDist = 0.0f;
    Point3f p{0.0f, 0.0f, 0.0f};
    Normal3f ng{0.0f, 1.0f, 0.0f};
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
    (void)spIdx;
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
    float t = (t0 > 0.0f) ? t0 : ((t1 > 0.0f) ? t1 : -1.0f);
    if (t <= 0.0f || t >= ray.tMax) return false;

    if (outHit != nullptr) {
        Point3f pRaw = ray.o + t * ray.d;
        Vec3f n = Normalize(pRaw - sp.center);
        Point3f pRefined = sp.center + n * r;
        float phi = atan2f(n.z, n.x);
        if (phi < 0.0f) phi += 2.0f * kPi;
        float theta = acosf(Clamp(n.y, -1.0f, 1.0f));
        Vec3f dpdu(-n.z, 0.0f, n.x);
        if (LengthSquared(dpdu) < 1e-8f) dpdu = Vec3f(1.0f, 0.0f, 0.0f);

        Vec3f pErr = Gamma(5) * Max(Abs(pRefined), Vec3f(r));
        outHit->hit = true;
        outHit->t = t;
        outHit->matId = sp.matId;
        outHit->errDist = Dot(Abs(n), pErr);
        outHit->p = pRefined;
        outHit->ng = n;
        outHit->dpdu = Normalize(dpdu);
        outHit->uv = Vec2f(phi * (0.5f * kInvPi), theta * kInvPi);
    }
    return true;
}

PBRT_HD bool IntersectCubicBezierCurve(const Ray& ray, const GpuCurve& c, uint32_t curveIdx,
                                       ExtraPrimHit* outHit) {
    (void)curveIdx;
    float r0 = 0.5f * fmaxf(1e-5f, c.w0);
    float r1 = 0.5f * fmaxf(1e-5f, c.w1);
    float maxR = fmaxf(r0, r1);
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

    Frame rayFrame = Frame::FromZ(ray.d);
    Vec3f q0 = rayFrame.ToLocal(c.p0 - ray.o);
    Vec3f q1 = rayFrame.ToLocal(c.p1 - ray.o);
    Vec3f q2 = rayFrame.ToLocal(c.p2 - ray.o);
    Vec3f q3 = rayFrame.ToLocal(c.p3 - ray.o);

    Vec3f qMin = Min(Min(q0, q1), Min(q2, q3)) - Vec3f(maxR);
    Vec3f qMax = Max(Max(q0, q1), Max(q2, q3)) + Vec3f(maxR);
    if (qMax.x < 0.0f || qMin.x > 0.0f || qMax.y < 0.0f || qMin.y > 0.0f || qMax.z <= 0.0f ||
        qMin.z >= ray.tMax) {
        return false;
    }

    // Power-basis coefficients for Q(u) = ((pb3 * u + pb2) * u + pb1) * u + pb0
    Vec3f pb0 = q0;
    Vec3f pb1 = 3.0f * (q1 - q0);
    Vec3f pb2 = 3.0f * (q2 - 2.0f * q1 + q0);
    Vec3f pb3 = q3 - 3.0f * q2 + 3.0f * q1 - q0;
    auto evalQ = [&](float u) -> Vec3f { return ((pb3 * u + pb2) * u + pb1) * u + pb0; };
    auto evalDQ = [&](float u) -> Vec3f { return ((3.0f * pb3) * u + 2.0f * pb2) * u + pb1; };

    float dr = r1 - r0;
    constexpr int kIntervals = 8;
    float bestT = ray.tMax;
    float bestU = 0.0f;
    bool found = false;

    for (int iv = 0; iv < kIntervals; ++iv) {
        float u0 = static_cast<float>(iv) * (1.0f / static_cast<float>(kIntervals));
        float u1 = static_cast<float>(iv + 1) * (1.0f / static_cast<float>(kIntervals));
        Vec3f pA = evalQ(u0);
        Vec3f pB = evalQ(u1);
        Vec3f seg = pB - pA;
        float len2XY = seg.x * seg.x + seg.y * seg.y;
        float tc =
            (len2XY > 1e-12f) ? Clamp(-(pA.x * seg.x + pA.y * seg.y) / len2XY, 0.0f, 1.0f) : 0.5f;
        float cx = pA.x + tc * seg.x;
        float cy = pA.y + tc * seg.y;
        float bound = maxR + 0.5f * sqrtf(len2XY);
        if (cx * cx + cy * cy > bound * bound) {
            continue;
        }

        float u = Lerp(tc, u0, u1);
        for (int iter = 0; iter < 8; ++iter) {
            if (u < -0.25f || u > 1.25f) break;
            Vec3f q = evalQ(u);
            Vec3f dq = evalDQ(u);
            float r = fmaxf(1e-6f, r0 + dr * u);
            float D = Dot(dq, dq) - dr * dr;
            if (D <= 1e-10f) break;

            float c0 = r * dr - q.x * dq.x - q.y * dq.y;
            float k2 = dq.x * dq.x + dq.y * dq.y - dr * dr;
            float k1 = -dq.z * c0;
            float k0 = D * (q.x * q.x + q.y * q.y - r * r) - c0 * c0;
            float disc = k1 * k1 - k2 * k0;

            float s = 0.0f;
            if (disc >= 0.0f) {
                if (fabsf(k2) > 1e-10f) {
                    float sq = sqrtf(disc);
                    float sA = (-k1 - sq) / k2;
                    float sB = (-k1 + sq) / k2;
                    s = fminf(sA, sB);
                } else if (fabsf(k1) > 1e-10f) {
                    s = -0.5f * k0 / k1;
                } else {
                    break;
                }
            } else if (k2 > 1e-10f) {
                s = -k1 / k2;
            } else {
                break;
            }

            float du = (s * dq.z + c0) / D;
            u += du;
            if (disc >= 0.0f && fabsf(du) < 1e-5f) break;
        }

        if (u < 0.0f || u > 1.0f) continue;
        Vec3f q = evalQ(u);
        Vec3f dq = evalDQ(u);
        float r = fmaxf(1e-6f, r0 + dr * u);
        float rho2 = q.x * q.x + q.y * q.y;
        float r2 = r * r;
        if (rho2 > r2 * (1.0f + 1e-5f)) continue;

        float s = -sqrtf(fmaxf(0.0f, r2 - rho2));
        float tHit = q.z + s;
        float D = Dot(dq, dq) - dr * dr;
        float g = s * dq.z + r * dr - q.x * dq.x - q.y * dq.y;
        if (D > 1e-10f && fabsf(g) <= 1e-4f * D && tHit > 0.0f && tHit < bestT) {
            bestT = tHit;
            bestU = u;
            found = true;
        }
    }

    if (!found) return false;
    if (outHit != nullptr) {
        Point3f pHit = ray.o + bestT * ray.d;
        Point3f pCenter = EvalCubicBezierPos(c, bestU);
        Vec3f tang = EvalCubicBezierDeriv(c, bestU);
        Vec3f dpdu = (LengthSquared(tang) > 1e-10f) ? Normalize(tang) : Vec3f(0.0f, 1.0f, 0.0f);
        Vec3f diff = pHit - pCenter;
        Normal3f n = (LengthSquared(diff) > 1e-12f) ? Normalize(diff) : Normalize(-ray.d);
        float rMid = 0.5f * Lerp(bestU, c.w0, c.w1);
        float surfResidual = fabsf(Length(diff) - rMid);
        float curveScale = fmaxf(MaxComponent(Abs(pHit)), fmaxf(rMid, 1e-4f));

        Vec3f woDir = -ray.d;
        Vec3f side = Cross(dpdu, woDir);
        float h = 0.0f;
        if (LengthSquared(side) > 1e-10f) {
            h = Clamp(Dot(n, Normalize(side)), -1.0f, 1.0f);
        }

        Vec3f pErr = Gamma(7) * Max(Abs(pHit), Vec3f(curveScale)) + Vec3f(surfResidual);
        outHit->hit = true;
        outHit->t = bestT;
        outHit->matId = c.matId;
        outHit->errDist = Dot(Abs(n), pErr);
        outHit->p = pHit;
        outHit->ng = n;
        outHit->dpdu = dpdu;
        outHit->uv = Vec2f(bestU, 0.5f + 0.5f * h);
    }
    return true;
}

PBRT_D_NOINLINE ExtraPrimHit IntersectExtraPrimitives(const Ray& ray, const GpuCurve* curves,
                                                      uint32_t curveCount,
                                                      const GpuSpherePrim* spheres,
                                                      uint32_t sphereCount) {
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
