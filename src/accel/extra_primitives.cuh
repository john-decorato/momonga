#pragma once

#include "accel/bvh_common.cuh"
#include "core/math.cuh"
#include "core/quaternion.cuh"

#include <cstdint>

namespace pbrt {

enum class CurveBasis : uint32_t {
    kBezier = 0u,
    kBSpline = 1u,
    kCatmullRom = 2u,
};

enum class CurveType : uint32_t {
    kCylinder = 0u,
    kFlat = 1u,
    kRibbon = 2u,
};

inline constexpr uint32_t kCurveBasisMask = 0x3u;
inline constexpr uint32_t kCurveTypeShift = 2u;
inline constexpr uint32_t kCurveTypeMask = 0x3u;
inline constexpr uint32_t kCurveFlagHasMotion = 1u << 4u;
inline constexpr uint32_t kCurveFlagHasTransform = 1u << 5u;
inline constexpr uint32_t kExtraFlagHasVisMask = 1u << 6u;
inline constexpr uint32_t kExtraVisMaskShift = 8u;
inline constexpr uint32_t kExtraVisMaskBits = 0xFFu;
inline constexpr uint32_t kAnalyticFlagReverseOrientation = 1u << 0u;
inline constexpr uint32_t kExtraBvhLeafBit = 0x80000000u;
inline constexpr uint32_t kInvalidExtraIndex = 0xFFFFFFFFu;

PBRT_HD CurveBasis GetCurveBasis(uint32_t flags) {
    uint32_t b = flags & kCurveBasisMask;
    return (b <= 2u) ? static_cast<CurveBasis>(b) : CurveBasis::kBezier;
}

PBRT_HD CurveType GetCurveType(uint32_t flags) {
    uint32_t t = (flags >> kCurveTypeShift) & kCurveTypeMask;
    return (t <= 2u) ? static_cast<CurveType>(t) : CurveType::kCylinder;
}

PBRT_HD uint32_t GetExtraVisMask(uint32_t flags) {
    return ((flags & kExtraFlagHasVisMask) != 0u)
               ? ((flags >> kExtraVisMaskShift) & kExtraVisMaskBits)
               : 0xFFu;
}

PBRT_HD bool IsExtraPrimVisible(uint32_t flags, uint32_t rayVisMask) {
    return (GetExtraVisMask(flags) & rayVisMask) != 0u;
}

PBRT_HD uint32_t PackExtraVisMask(uint32_t visMask) {
    uint32_t vm = visMask & kExtraVisMaskBits;
    return kExtraFlagHasVisMask | (vm << kExtraVisMaskShift);
}

PBRT_HD uint32_t PackCurveFlags(CurveBasis basis, CurveType type, bool hasMotion = false,
                                bool hasTransform = false, uint32_t visMask = 0xFFu) {
    uint32_t f = (static_cast<uint32_t>(basis) & kCurveBasisMask) |
                 ((static_cast<uint32_t>(type) & kCurveTypeMask) << kCurveTypeShift);
    if (hasMotion) f |= kCurveFlagHasMotion;
    if (hasTransform) f |= kCurveFlagHasTransform;
    uint32_t vm = visMask & kExtraVisMaskBits;
    if (vm != 0xFFu) {
        f |= PackExtraVisMask(vm);
    }
    return f;
}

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

struct alignas(16) GpuCurveExt {
    Normal3f n0;
    uint32_t transformIdx = kInvalidExtraIndex;
    Normal3f n1;
    uint32_t motionIdx = kInvalidExtraIndex;
    uint32_t objectId = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
    uint32_t pad2 = 0u;
};
static_assert(sizeof(GpuCurveExt) == 48, "GpuCurveExt must be 48 bytes");
static_assert(alignof(GpuCurveExt) == 16, "GpuCurveExt must be 16-byte aligned");

struct alignas(16) GpuCurveMotion {
    Point3f dp0;
    float dw0;
    Point3f dp1;
    float dw1;
    Point3f dp2;
    float pad0 = 0.0f;
    Point3f dp3;
    float pad1 = 0.0f;
};
static_assert(sizeof(GpuCurveMotion) == 64, "GpuCurveMotion must be 64 bytes");
static_assert(alignof(GpuCurveMotion) == 16, "GpuCurveMotion must be 16-byte aligned");

struct alignas(16) GpuSpherePrim {
    Point3f center;
    float radius;
    uint32_t matId;
    uint32_t flags;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
};
static_assert(sizeof(GpuSpherePrim) == 32, "GpuSpherePrim must be 32 bytes");
static_assert(alignof(GpuSpherePrim) == 16, "GpuSpherePrim must be 16-byte aligned");

enum class AnalyticPrimType : uint32_t {
    kPartialSphere = 0u,
    kCylinder = 1u,
    kCone = 2u,
    kDisk = 3u,
    kParaboloid = 4u,
    kPoint = 5u,
};

struct alignas(16) GpuAnalyticPrim {
    uint32_t type;
    uint32_t matId;
    uint32_t flags;
    uint32_t objectId;
    float p0;
    float p1;
    float p2;
    float p3;
    float q0;
    float q1;
    float q2;
    uint32_t transformIdx = kInvalidExtraIndex;
    uint32_t motionIdx = kInvalidExtraIndex;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
    uint32_t pad2 = 0u;
};
static_assert(sizeof(GpuAnalyticPrim) == 64, "GpuAnalyticPrim must be 64 bytes");
static_assert(alignof(GpuAnalyticPrim) == 16, "GpuAnalyticPrim must be 16-byte aligned");

struct alignas(16) GpuExtraPrimTransform {
    float worldToObj[12];
    float objToWorld[12];
};
static_assert(sizeof(GpuExtraPrimTransform) == 96, "GpuExtraPrimTransform must be 96 bytes");
static_assert(alignof(GpuExtraPrimTransform) == 16,
              "GpuExtraPrimTransform must be 16-byte aligned");

struct alignas(16) GpuExtraPrimMotion {
    GpuDecomposedTransform startSrt;
    GpuDecomposedTransform endSrt;
};
static_assert(sizeof(GpuExtraPrimMotion) == 128, "GpuExtraPrimMotion must be 128 bytes");
static_assert(alignof(GpuExtraPrimMotion) == 16, "GpuExtraPrimMotion must be 16-byte aligned");

enum ExtraPrimKind : uint32_t {
    kExtraKindSphere = 0u,
    kExtraKindCurve = 1u,
    kExtraKindAnalytic = 2u,
};

PBRT_HD uint32_t PackExtraPrimRef(uint32_t kind, uint32_t idx) {
    return ((kind & 0xFu) << 28u) | (idx & 0x0FFFFFFFu);
}

PBRT_HD uint32_t UnpackExtraPrimKind(uint32_t ref) {
    return (ref >> 28u) & 0xFu;
}

PBRT_HD uint32_t UnpackExtraPrimIdx(uint32_t ref) {
    return ref & 0x0FFFFFFFu;
}

PBRT_HD bool IsClosedAnalyticPrimType(uint32_t type) {
    auto t = static_cast<AnalyticPrimType>(type);
    return t == AnalyticPrimType::kPartialSphere || t == AnalyticPrimType::kCylinder ||
           t == AnalyticPrimType::kCone || t == AnalyticPrimType::kParaboloid;
}

struct alignas(16) GpuExtraPrimBvhNode {
    float bMin[3];
    uint32_t leftOrStart;
    float bMax[3];
    uint32_t rightOrCount;

    PBRT_HD bool IsLeaf() const { return (rightOrCount & kExtraBvhLeafBit) != 0u; }
    PBRT_HD uint32_t PrimCount() const { return rightOrCount & ~kExtraBvhLeafBit; }
    PBRT_HD uint32_t RightChild() const { return rightOrCount; }
    PBRT_HD static uint32_t MakeLeaf(uint32_t count) { return kExtraBvhLeafBit | count; }
};
static_assert(sizeof(GpuExtraPrimBvhNode) == 32, "GpuExtraPrimBvhNode must be 32 bytes");
static_assert(alignof(GpuExtraPrimBvhNode) == 16, "GpuExtraPrimBvhNode must be 16-byte aligned");

struct alignas(16) GpuExtraPrimResources {
    const GpuExtraPrimBvhNode* bvhNodes;
    const uint32_t* bvhPrimRefs;
    const GpuCurve* curves;
    const GpuSpherePrim* spheres;
    const GpuCurveExt* curveExts;
    const GpuCurveMotion* curveMotion;
    const GpuAnalyticPrim* analyticPrims;
    const GpuExtraPrimTransform* transforms;
    const GpuExtraPrimMotion* motionTransforms;
    uint32_t bvhNodeCount;
    uint32_t curveCount;
    uint32_t sphereCount;
    uint32_t curveExtCount;
    uint32_t curveMotionCount;
    uint32_t analyticPrimCount;
    uint32_t transformCount;
    uint32_t motionTransformCount;
    float motionTimeStart;
    float motionTimeEnd;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
    uint32_t pad2 = 0u;
    uint32_t pad3 = 0u;
};
static_assert(sizeof(GpuExtraPrimResources) == 128, "GpuExtraPrimResources must be 128 bytes");
static_assert(alignof(GpuExtraPrimResources) == 16,
              "GpuExtraPrimResources must be 16-byte aligned");

struct ExtraPrimHit {
    bool hit = false;
    float t = kInfinity;
    uint32_t matId = 0u;
    float errDist = 0.0f;
    Point3f p{0.0f, 0.0f, 0.0f};
    Vec3f pError{0.0f, 0.0f, 0.0f};
    Normal3f ng{0.0f, 1.0f, 0.0f};
    Vec3f dpdu{1.0f, 0.0f, 0.0f};
    Vec2f uv{0.0f, 0.0f};
    uint32_t primRef = 0xFFFFFFFFu;
    uint32_t objectId = 0u;
};

PBRT_HD Vec3f EvalCubicBezierPoints(const Point3f& p0, const Point3f& p1, const Point3f& p2,
                                    const Point3f& p3, float u) {
    float v = 1.0f - u;
    float v2 = v * v;
    float u2 = u * u;
    return (v2 * v) * p0 + (3.0f * v2 * u) * p1 + (3.0f * v * u2) * p2 + (u2 * u) * p3;
}

PBRT_HD Vec3f EvalCubicBezierDerivPoints(const Point3f& p0, const Point3f& p1, const Point3f& p2,
                                         const Point3f& p3, float u) {
    float v = 1.0f - u;
    return 3.0f * (v * v * (p1 - p0) + 2.0f * v * u * (p2 - p1) + u * u * (p3 - p2));
}

PBRT_HD Vec3f EvalCubicBezierPos(const GpuCurve& c, float u) {
    return EvalCubicBezierPoints(c.p0, c.p1, c.p2, c.p3, u);
}

PBRT_HD Vec3f EvalCubicBezierDeriv(const GpuCurve& c, float u) {
    return EvalCubicBezierDerivPoints(c.p0, c.p1, c.p2, c.p3, u);
}

PBRT_HD void BSplineToBezier(const Point3f& p0, const Point3f& p1, const Point3f& p2,
                             const Point3f& p3, Point3f outCp[4]) {
    constexpr float kInv6 = 1.0f / 6.0f;
    outCp[0] = (p0 + 4.0f * p1 + p2) * kInv6;
    outCp[1] = (4.0f * p1 + 2.0f * p2) * kInv6;
    outCp[2] = (2.0f * p1 + 4.0f * p2) * kInv6;
    outCp[3] = (p1 + 4.0f * p2 + p3) * kInv6;
}

PBRT_HD void CatmullRomToBezier(const Point3f& p0, const Point3f& p1, const Point3f& p2,
                                const Point3f& p3, Point3f outCp[4]) {
    constexpr float kInv6 = 1.0f / 6.0f;
    outCp[0] = p1;
    outCp[1] = p1 + (p2 - p0) * kInv6;
    outCp[2] = p2 - (p3 - p1) * kInv6;
    outCp[3] = p2;
}

PBRT_HD void CurveToCubicBezier(const Point3f& p0, const Point3f& p1, const Point3f& p2,
                                const Point3f& p3, CurveBasis basis, Point3f outCp[4]) {
    if (basis == CurveBasis::kBSpline) {
        BSplineToBezier(p0, p1, p2, p3, outCp);
    } else if (basis == CurveBasis::kCatmullRom) {
        CatmullRomToBezier(p0, p1, p2, p3, outCp);
    } else {
        outCp[0] = p0;
        outCp[1] = p1;
        outCp[2] = p2;
        outCp[3] = p3;
    }
}

PBRT_HD Vec3f BlossomBezier(const Vec3f& p0, const Vec3f& p1, const Vec3f& p2, const Vec3f& p3,
                            float u0, float u1, float u2) {
    Vec3f a0 = Lerp(u0, p0, p1);
    Vec3f a1 = Lerp(u0, p1, p2);
    Vec3f a2 = Lerp(u0, p2, p3);
    Vec3f b0 = Lerp(u1, a0, a1);
    Vec3f b1 = Lerp(u1, a1, a2);
    return Lerp(u2, b0, b1);
}

PBRT_HD bool EvalExtraPrimMotionTransform(const GpuExtraPrimMotion& m, float rayTime, float o2w[12],
                                          float w2o[12]) {
    float dt = m.endSrt.time - m.startSrt.time;
    float u = (dt > 1e-8f) ? Clamp((rayTime - m.startSrt.time) / dt, 0.0f, 1.0f) : 0.0f;
    InterpolateSRT(m.startSrt, m.endSrt, u, o2w);
    InvertAffine3x4(o2w, w2o);
    return true;
}

PBRT_HD bool ResolveExtraPrimTransform(uint32_t transformIdx, uint32_t motionIdx,
                                       const GpuExtraPrimResources* res, float rayTime,
                                       float o2w[12], float w2o[12]) {
    if (res == nullptr) return false;
    if (motionIdx != kInvalidExtraIndex && res->motionTransforms != nullptr &&
        motionIdx < res->motionTransformCount) {
        return EvalExtraPrimMotionTransform(res->motionTransforms[motionIdx], rayTime, o2w, w2o);
    }
    if (transformIdx != kInvalidExtraIndex && res->transforms != nullptr &&
        transformIdx < res->transformCount) {
        const GpuExtraPrimTransform& xf = res->transforms[transformIdx];
        for (int k = 0; k < 12; ++k) {
            o2w[k] = xf.objToWorld[k];
            w2o[k] = xf.worldToObj[k];
        }
        return true;
    }
    return false;
}

PBRT_HD bool ResolveExtraPrimWorldToObj(uint32_t transformIdx, uint32_t motionIdx,
                                        const GpuExtraPrimResources* res, float rayTime,
                                        float w2o[12]) {
    if (res == nullptr) return false;
    if (motionIdx != kInvalidExtraIndex && res->motionTransforms != nullptr &&
        motionIdx < res->motionTransformCount) {
        float o2w[12];
        return EvalExtraPrimMotionTransform(res->motionTransforms[motionIdx], rayTime, o2w, w2o);
    }
    if (transformIdx != kInvalidExtraIndex && res->transforms != nullptr &&
        transformIdx < res->transformCount) {
        const GpuExtraPrimTransform& xf = res->transforms[transformIdx];
        for (int k = 0; k < 12; ++k) {
            w2o[k] = xf.worldToObj[k];
        }
        return true;
    }
    return false;
}

enum class ExtraPrimEvalMode : uint32_t {
    kFull = 0u,
    kClosestT = 1u,
    kAnyHit = 2u,
};

PBRT_HD bool IntersectSpherePrimTOnly(const Ray& ray, const GpuSpherePrim& sp, float* outT,
                                      uint32_t visMask = 0xFFu) {
    if (!IsExtraPrimVisible(sp.flags, visMask)) return false;
    float r = fmaxf(1e-6f, sp.radius);
    Vec3f oc = ray.o - sp.center;
    float proj = Dot(oc, ray.d);
    Vec3f perp = oc - proj * ray.d;
    float disc = r * r - LengthSquared(perp);
    if (disc < 0.0f) return false;

    float h = sqrtf(disc);
    float t0 = -proj - h;
    float t1 = -proj + h;
    float t = (t0 > 0.0f) ? t0 : ((t1 > 0.0f) ? t1 : -1.0f);
    if (t <= 0.0f || t >= ray.tMax) return false;
    if (outT != nullptr) *outT = t;
    return true;
}

PBRT_HD bool IntersectSpherePrim(const Ray& ray, const GpuSpherePrim& sp, uint32_t spIdx,
                                 ExtraPrimHit* outHit, uint32_t visMask = 0xFFu) {
    if (!IsExtraPrimVisible(sp.flags, visMask)) return false;
    float r = fmaxf(1e-6f, sp.radius);
    Vec3f oc = ray.o - sp.center;
    float proj = Dot(oc, ray.d);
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
        outHit->pError = pErr;
        outHit->ng = n;
        outHit->dpdu = Normalize(dpdu);
        outHit->uv = Vec2f(phi * (0.5f * kInvPi), theta * kInvPi);
        outHit->primRef = PackExtraPrimRef(kExtraKindSphere, spIdx);
        outHit->objectId = sp.matId + 1u;
    }
    return true;
}

PBRT_HD bool SolveQuadraticRobust(float a, float b, float c, float* t0Out, float* t1Out) {
    if (fabsf(a) < 1e-10f) {
        if (fabsf(b) < 1e-10f) return false;
        float t = -c / b;
        *t0Out = t;
        *t1Out = t;
        return true;
    }
    float disc = b * b - 4.0f * a * c;
    if (disc < 0.0f) return false;
    float rootDisc = sqrtf(disc);
    float q = (b < 0.0f) ? (-0.5f * (b - rootDisc)) : (-0.5f * (b + rootDisc));
    float t0 = (fabsf(a) > 1e-12f) ? (q / a) : 0.0f;
    float t1 = (fabsf(q) > 1e-12f) ? (c / q) : t0;
    if (t0 > t1) {
        float tmp = t0;
        t0 = t1;
        t1 = tmp;
    }
    *t0Out = t0;
    *t1Out = t1;
    return true;
}

PBRT_HD_NOINLINE void TransformExtraPrimHitToWorld(uint32_t transformIdx, uint32_t motionIdx,
                                                   const GpuExtraPrimResources* res, float rayTime,
                                                   float dLen, ExtraPrimHit* outHit) {
    float o2w[12];
    float w2o[12];
    if (!ResolveExtraPrimTransform(transformIdx, motionIdx, res, rayTime, o2w, w2o)) return;
    Vec3f pErrWorld = TransformPointError3x4(o2w, outHit->p, outHit->pError);
    Point3f pWorld = TransformPoint3x4(o2w, outHit->p);
    Normal3f ngWorld = TransformNormalInvT3x4(w2o, outHit->ng);
    Vec3f dpduWorld = TransformVector3x4(o2w, outHit->dpdu);
    dpduWorld =
        (LengthSquared(dpduWorld) > 1e-12f) ? Normalize(dpduWorld) : Vec3f(1.0f, 0.0f, 0.0f);
    outHit->t = outHit->t / dLen;
    outHit->p = pWorld;
    outHit->pError = pErrWorld;
    outHit->errDist = Dot(Abs(ngWorld), pErrWorld);
    outHit->ng = ngWorld;
    outHit->dpdu = dpduWorld;
}

PBRT_HD uint32_t PackCurveSubdivEntry(uint32_t level, uint32_t segIdx) {
    return (level << 16u) | (segIdx & 0xFFFFu);
}

PBRT_HD uint32_t CurveSubdivLevel(uint32_t e) {
    return e >> 16u;
}

PBRT_HD uint32_t CurveSubdivSeg(uint32_t e) {
    return e & 0xFFFFu;
}

template <ExtraPrimEvalMode kMode>
PBRT_HD bool IntersectCurveRecursiveObj(const Ray& ray, const Point3f cp[4], float w0, float w1,
                                        CurveType type, const Normal3f& n0, const Normal3f& n1,
                                        uint32_t matId, uint32_t curveIdx, uint32_t objectId,
                                        ExtraPrimHit* outHit, float* outT) {
    float maxW = fmaxf(fmaxf(1e-5f, w0), fmaxf(1e-5f, w1));
    float maxR = 0.5f * maxW;

    Vec3f axisHint = cp[3] - cp[0];
    Vec3f dx = Cross(ray.d, axisHint);
    Frame rayFrame;
    if (LengthSquared(dx) > 1e-10f) {
        rayFrame.z = ray.d;
        rayFrame.x = Normalize(dx);
        rayFrame.y = Cross(rayFrame.z, rayFrame.x);
    } else {
        rayFrame = Frame::FromZ(ray.d);
    }

    Vec3f q0 = rayFrame.ToLocal(cp[0] - ray.o);
    Vec3f q1 = rayFrame.ToLocal(cp[1] - ray.o);
    Vec3f q2 = rayFrame.ToLocal(cp[2] - ray.o);
    Vec3f q3 = rayFrame.ToLocal(cp[3] - ray.o);

    Vec3f qMin = Min(Min(q0, q1), Min(q2, q3)) - Vec3f(maxR);
    Vec3f qMax = Max(Max(q0, q1), Max(q2, q3)) + Vec3f(maxR);
    if (qMax.x < 0.0f || qMin.x > 0.0f || qMax.y < 0.0f || qMin.y > 0.0f || qMax.z <= 0.0f ||
        qMin.z >= ray.tMax) {
        return false;
    }

    float l0 = 0.0f;
    Vec3f dd0 = q0 - 2.0f * q1 + q2;
    Vec3f dd1 = q1 - 2.0f * q2 + q3;
    l0 = fmaxf(MaxComponent(Abs(dd0)), MaxComponent(Abs(dd1)));
    float eps = maxW * 0.05f;
    int maxDepth = 0;
    if (l0 > 0.0f && eps > 0.0f) {
        float r0 = log2f(1.41421356f * 6.0f * l0 / (8.0f * eps));
        int d = static_cast<int>(ceilf(0.5f * r0));
        if (d < 0) d = 0;
        if (d > 10) d = 10;
        maxDepth = d;
    }
    if (maxDepth < 2 && l0 > 1e-4f * maxW) {
        maxDepth = 2;
    }

    uint32_t stack[24];
    int sp = 0;
    stack[sp++] = PackCurveSubdivEntry(0u, 0u);

    bool found = false;
    float bestT = ray.tMax;
    float bestU = 0.0f;
    float bestV = 0.5f;
    Normal3f bestNg(0.0f, 1.0f, 0.0f);
    Vec3f bestDpdu(0.0f, 1.0f, 0.0f);
    float bestResidual = 0.0f;

    while (sp > 0) {
        uint32_t entry = stack[--sp];
        int level = static_cast<int>(CurveSubdivLevel(entry));
        uint32_t segIdx = CurveSubdivSeg(entry);
        float invCount = 1.0f / static_cast<float>(1u << level);
        float u0 = static_cast<float>(segIdx) * invCount;
        float u1 = static_cast<float>(segIdx + 1u) * invCount;

        Vec3f s0 = (level == 0) ? q0 : BlossomBezier(q0, q1, q2, q3, u0, u0, u0);
        Vec3f s1 = (level == 0) ? q1 : BlossomBezier(q0, q1, q2, q3, u0, u0, u1);
        Vec3f s2 = (level == 0) ? q2 : BlossomBezier(q0, q1, q2, q3, u0, u1, u1);
        Vec3f s3 = (level == 0) ? q3 : BlossomBezier(q0, q1, q2, q3, u1, u1, u1);

        float segMaxW = fmaxf(fmaxf(1e-5f, Lerp(u0, w0, w1)), fmaxf(1e-5f, Lerp(u1, w0, w1)));
        float segMaxR = 0.5f * segMaxW;
        Vec3f sMin = Min(Min(s0, s1), Min(s2, s3)) - Vec3f(segMaxR);
        Vec3f sMax = Max(Max(s0, s1), Max(s2, s3)) + Vec3f(segMaxR);
        if (sMax.x < 0.0f || sMin.x > 0.0f || sMax.y < 0.0f || sMin.y > 0.0f || sMax.z <= 0.0f ||
            sMin.z >= bestT) {
            continue;
        }

        if (level < maxDepth) {
            uint32_t childLevel = static_cast<uint32_t>(level + 1);
            uint32_t leftEntry = PackCurveSubdivEntry(childLevel, segIdx << 1u);
            uint32_t rightEntry = PackCurveSubdivEntry(childLevel, (segIdx << 1u) + 1u);
            float zLeft = s0.z + s1.z;
            float zRight = s2.z + s3.z;
            if (sp + 2 <= 24) {
                if (zLeft <= zRight) {
                    stack[sp++] = rightEntry;
                    stack[sp++] = leftEntry;
                } else {
                    stack[sp++] = leftEntry;
                    stack[sp++] = rightEntry;
                }
            }
            continue;
        }

        float edge0 = (s1.y - s0.y) * (-s0.y) + s0.x * (s0.x - s1.x);
        if (edge0 < 0.0f) continue;
        float edge1 = (s2.y - s3.y) * (-s3.y) + s3.x * (s3.x - s2.x);
        if (edge1 < 0.0f) continue;

        Vec2f segDir(s3.x - s0.x, s3.y - s0.y);
        float denomXY = segDir.x * segDir.x + segDir.y * segDir.y;
        float w = (denomXY > 1e-12f)
                      ? Clamp(-(s0.x * segDir.x + s0.y * segDir.y) / denomXY, 0.0f, 1.0f)
                      : 0.5f;

        Vec3f pc = EvalCubicBezierPoints(s0, s1, s2, s3, w);
        Vec3f dpcdw = EvalCubicBezierDerivPoints(s0, s1, s2, s3, w);
        float uHit = Lerp(w, u0, u1);
        float hitWidth = fmaxf(1e-5f, Lerp(uHit, w0, w1));
        float r = 0.5f * hitWidth;
        Vec3f tRay = (LengthSquared(dpcdw) > 1e-10f) ? Normalize(dpcdw) : Vec3f(1.0f, 0.0f, 0.0f);

        float tHit = -1.0f;
        float vHit = 0.5f;
        Normal3f ngHit(0.0f, 1.0f, 0.0f);
        Vec3f dpduObj(0.0f, 1.0f, 0.0f);
        float residual = 0.0f;

        if (type == CurveType::kRibbon) {
            Vec3f tangObj = EvalCubicBezierDerivPoints(cp[0], cp[1], cp[2], cp[3], uHit);
            dpduObj =
                (LengthSquared(tangObj) > 1e-10f) ? Normalize(tangObj) : Vec3f(0.0f, 1.0f, 0.0f);
            Vec3f nLerp = Lerp(uHit, n0, n1);
            Normal3f nRib = (LengthSquared(nLerp) > 1e-10f) ? Normalize(nLerp) : Normalize(-ray.d);
            nRib = nRib - Dot(nRib, dpduObj) * dpduObj;
            nRib = (LengthSquared(nRib) > 1e-10f) ? Normalize(nRib) : Normalize(-ray.d);
            Vec3f nRibRay = rayFrame.ToLocal(nRib);
            if (fabsf(nRibRay.z) < 1e-6f) continue;
            tHit = Dot(pc, nRibRay) / nRibRay.z;
            if (tHit <= 0.0f || tHit >= bestT) continue;
            Vec3f delta = Vec3f(0.0f, 0.0f, tHit) - pc;
            Vec3f bRay = Cross(nRibRay, tRay);
            float bLen2 = LengthSquared(bRay);
            if (bLen2 <= 1e-10f) continue;
            bRay = bRay / sqrtf(bLen2);
            float s = Dot(delta, bRay);
            if (fabsf(s) > r) continue;
            if constexpr (kMode == ExtraPrimEvalMode::kFull) {
                vHit = Clamp(0.5f + s / hitWidth, 0.0f, 1.0f);
                ngHit = FaceForward(nRib, -ray.d);
                residual = 1e-4f * r;
            }
        } else if (type == CurveType::kFlat) {
            float d2 = pc.x * pc.x + pc.y * pc.y;
            if (d2 > r * r) continue;
            tHit = pc.z;
            if (tHit <= 0.0f || tHit >= bestT) continue;
            if constexpr (kMode == ExtraPrimEvalMode::kFull) {
                Vec3f tangObj = EvalCubicBezierDerivPoints(cp[0], cp[1], cp[2], cp[3], uHit);
                dpduObj = (LengthSquared(tangObj) > 1e-10f) ? Normalize(tangObj)
                                                            : Vec3f(0.0f, 1.0f, 0.0f);
                float sideEdge = pc.x * dpcdw.y - pc.y * dpcdw.x;
                float d = sqrtf(d2);
                vHit = Clamp((sideEdge < 0.0f) ? (0.5f - d / hitWidth) : (0.5f + d / hitWidth),
                             0.0f, 1.0f);
                Vec3f nFlat = Cross(Cross(-ray.d, dpduObj), dpduObj);
                ngHit = (LengthSquared(nFlat) > 1e-10f) ? Normalize(nFlat) : Normalize(-ray.d);
                residual = 1e-4f * r;
            }
        } else {
            Vec3f c0 = Cross(Vec3f(-pc.x, -pc.y, 0.0f), tRay);
            Vec3f c1(-tRay.y, tRay.x, 0.0f);
            float aCyl = c1.x * c1.x + c1.y * c1.y;
            float dt = 0.0f;
            if (aCyl > 1e-6f) {
                float bHalf = Dot(c0, c1);
                float cCyl = LengthSquared(c0) - r * r;
                float disc = bHalf * bHalf - aCyl * cCyl;
                if (disc < 0.0f) continue;
                dt = (-bHalf - sqrtf(disc)) / aCyl;
            } else {
                float d2 = pc.x * pc.x + pc.y * pc.y;
                if (d2 > r * r) continue;
                dt = -sqrtf(fmaxf(0.0f, r * r - d2));
            }
            tHit = pc.z + dt;
            if (tHit <= 0.0f || tHit >= bestT) continue;

            if constexpr (kMode == ExtraPrimEvalMode::kFull) {
                Vec3f tangObj = EvalCubicBezierDerivPoints(cp[0], cp[1], cp[2], cp[3], uHit);
                dpduObj = (LengthSquared(tangObj) > 1e-10f) ? Normalize(tangObj)
                                                            : Vec3f(0.0f, 1.0f, 0.0f);
                Point3f pHitObj = ray.o + tHit * ray.d;
                Point3f pCenterObj = EvalCubicBezierPoints(cp[0], cp[1], cp[2], cp[3], uHit);
                Vec3f diff = pHitObj - pCenterObj;
                Vec3f diffPerp = diff - Dot(diff, dpduObj) * dpduObj;
                ngHit =
                    (LengthSquared(diffPerp) > 1e-12f) ? Normalize(diffPerp) : Normalize(-ray.d);
                if (Dot(ngHit, -ray.d) < 0.0f) {
                    ngHit = -ngHit;
                }
                Vec3f side = Cross(dpduObj, -ray.d);
                float h = 0.0f;
                if (LengthSquared(side) > 1e-10f) {
                    h = Clamp(Dot(ngHit, Normalize(side)), -1.0f, 1.0f);
                }
                vHit = 0.5f + 0.5f * h;
                residual = fabsf(Length(diffPerp) - r) + 1e-3f * r;
            }
        }

        if constexpr (kMode == ExtraPrimEvalMode::kAnyHit) {
            return true;
        } else {
            bestT = tHit;
            found = true;
            if constexpr (kMode == ExtraPrimEvalMode::kFull) {
                bestU = uHit;
                bestV = vHit;
                bestNg = ngHit;
                bestDpdu = dpduObj;
                bestResidual = residual;
            }
        }
    }

    if (!found) return false;
    if constexpr (kMode == ExtraPrimEvalMode::kClosestT) {
        if (outT != nullptr) *outT = bestT;
    } else if constexpr (kMode == ExtraPrimEvalMode::kFull) {
        if (outT != nullptr) *outT = bestT;
        if (outHit != nullptr) {
            Point3f pHit = ray.o + bestT * ray.d;
            float rMid = 0.5f * Lerp(bestU, w0, w1);
            float curveScale = fmaxf(MaxComponent(Abs(pHit)), fmaxf(rMid, 1e-4f));
            Vec3f pErr = Gamma(5) * Max(Abs(pHit), Vec3f(curveScale)) + Vec3f(bestResidual);
            outHit->hit = true;
            outHit->t = bestT;
            outHit->matId = matId;
            outHit->errDist = Dot(Abs(bestNg), pErr);
            outHit->p = pHit;
            outHit->pError = pErr;
            outHit->ng = bestNg;
            outHit->dpdu = bestDpdu;
            outHit->uv = Vec2f(bestU, bestV);
            outHit->primRef = PackExtraPrimRef(kExtraKindCurve, curveIdx);
            outHit->objectId = (objectId != 0u) ? objectId : (matId + 1u);
        }
    } else {
        (void)matId;
        (void)curveIdx;
        (void)objectId;
        (void)outHit;
        (void)outT;
    }
    return true;
}

PBRT_HD_NOINLINE bool IntersectCurveRecursiveObjFull(const Ray& ray, const Point3f cp[4], float w0,
                                                     float w1, CurveType type, const Normal3f& n0,
                                                     const Normal3f& n1, uint32_t matId,
                                                     uint32_t curveIdx, uint32_t objectId,
                                                     ExtraPrimHit* outHit, float* outT) {
    return IntersectCurveRecursiveObj<ExtraPrimEvalMode::kFull>(
        ray, cp, w0, w1, type, n0, n1, matId, curveIdx, objectId, outHit, outT);
}

template <ExtraPrimEvalMode kMode>
PBRT_HD_NOINLINE bool IntersectCurvePrimImpl(const Ray& ray, float rayTime, const GpuCurve& c,
                                             uint32_t curveIdx, const GpuExtraPrimResources* res,
                                             ExtraPrimHit* outHit, float* outT,
                                             uint32_t visMask = 0xFFu) {
    if (!IsExtraPrimVisible(c.flags, visMask)) return false;

    Point3f p0 = c.p0;
    Point3f p1 = c.p1;
    Point3f p2 = c.p2;
    Point3f p3 = c.p3;
    float w0 = c.w0;
    float w1 = c.w1;

    if ((c.flags & kCurveFlagHasMotion) != 0u && res != nullptr && res->curveMotion != nullptr &&
        curveIdx < res->curveMotionCount) {
        float span = res->motionTimeEnd - res->motionTimeStart;
        float uTime = (span > 1e-8f) ? Clamp((rayTime - res->motionTimeStart) / span, 0.0f, 1.0f)
                                     : Clamp(rayTime, 0.0f, 1.0f);
        const GpuCurveMotion& dm = res->curveMotion[curveIdx];
        p0 += uTime * dm.dp0;
        p1 += uTime * dm.dp1;
        p2 += uTime * dm.dp2;
        p3 += uTime * dm.dp3;
        w0 += uTime * dm.dw0;
        w1 += uTime * dm.dw1;
    }

    Point3f bezCp[4];
    CurveToCubicBezier(p0, p1, p2, p3, GetCurveBasis(c.flags), bezCp);

    Normal3f n0(0.0f, 1.0f, 0.0f);
    Normal3f n1(0.0f, 1.0f, 0.0f);
    uint32_t transformIdx = kInvalidExtraIndex;
    uint32_t motionIdx = kInvalidExtraIndex;
    uint32_t objectId = 0u;
    if (res != nullptr && res->curveExts != nullptr && curveIdx < res->curveExtCount) {
        const GpuCurveExt& ext = res->curveExts[curveIdx];
        n0 = ext.n0;
        n1 = ext.n1;
        transformIdx = ext.transformIdx;
        motionIdx = ext.motionIdx;
        objectId = ext.objectId;
    }

    Ray workRay = ray;
    float dLen = 1.0f;
    bool hasXform = false;
    {
        float w2o[12];
        hasXform = ResolveExtraPrimWorldToObj(transformIdx, motionIdx, res, rayTime, w2o);
        if (hasXform) {
            Point3f oObj = TransformPoint3x4(w2o, ray.o);
            Vec3f dObjRaw = TransformVector3x4(w2o, ray.d);
            dLen = Length(dObjRaw);
            if (dLen <= 1e-12f) return false;
            Vec3f dObj = dObjRaw / dLen;
            float tMaxObj = (ray.tMax < 1e20f) ? (ray.tMax * dLen) : kInfinity;
            workRay = Ray(oObj, dObj, tMaxObj);
        }
    }

    float tObj = workRay.tMax;
    if constexpr (kMode == ExtraPrimEvalMode::kFull) {
        if (!IntersectCurveRecursiveObjFull(workRay, bezCp, w0, w1, GetCurveType(c.flags), n0, n1,
                                            c.matId, curveIdx, objectId, outHit, &tObj)) {
            return false;
        }
        if (hasXform) {
            float tWorld = tObj / dLen;
            if (tWorld <= 0.0f || tWorld >= ray.tMax) return false;
            if (outT != nullptr) *outT = tWorld;
            if (outHit != nullptr) {
                TransformExtraPrimHitToWorld(transformIdx, motionIdx, res, rayTime, dLen, outHit);
            }
        } else if (outT != nullptr) {
            *outT = tObj;
        }
        return true;
    } else {
        if (!IntersectCurveRecursiveObj<kMode>(workRay, bezCp, w0, w1, GetCurveType(c.flags), n0,
                                               n1, c.matId, curveIdx, objectId, nullptr, &tObj)) {
            return false;
        }
        if constexpr (kMode == ExtraPrimEvalMode::kClosestT) {
            float tWorld = hasXform ? (tObj / dLen) : tObj;
            if (tWorld <= 0.0f || tWorld >= ray.tMax) return false;
            if (outT != nullptr) *outT = tWorld;
        }
        return true;
    }
}

PBRT_HD_NOINLINE float IntersectCurvePrimClosestT(const Ray& ray, float rayTime, const GpuCurve& c,
                                                  uint32_t curveIdx,
                                                  const GpuExtraPrimResources* res) {
    Point3f p0 = c.p0;
    Point3f p1 = c.p1;
    Point3f p2 = c.p2;
    Point3f p3 = c.p3;
    float w0 = c.w0;
    float w1 = c.w1;

    if ((c.flags & kCurveFlagHasMotion) != 0u && res != nullptr && res->curveMotion != nullptr &&
        curveIdx < res->curveMotionCount) {
        float span = res->motionTimeEnd - res->motionTimeStart;
        float uTime = (span > 1e-8f) ? Clamp((rayTime - res->motionTimeStart) / span, 0.0f, 1.0f)
                                     : Clamp(rayTime, 0.0f, 1.0f);
        const GpuCurveMotion& dm = res->curveMotion[curveIdx];
        p0 += uTime * dm.dp0;
        p1 += uTime * dm.dp1;
        p2 += uTime * dm.dp2;
        p3 += uTime * dm.dp3;
        w0 += uTime * dm.dw0;
        w1 += uTime * dm.dw1;
    }

    Point3f bezCp[4];
    CurveToCubicBezier(p0, p1, p2, p3, GetCurveBasis(c.flags), bezCp);

    Normal3f n0(0.0f, 1.0f, 0.0f);
    Normal3f n1(0.0f, 1.0f, 0.0f);
    uint32_t transformIdx = kInvalidExtraIndex;
    uint32_t motionIdx = kInvalidExtraIndex;
    if (res != nullptr && res->curveExts != nullptr && curveIdx < res->curveExtCount) {
        const GpuCurveExt& ext = res->curveExts[curveIdx];
        n0 = ext.n0;
        n1 = ext.n1;
        transformIdx = ext.transformIdx;
        motionIdx = ext.motionIdx;
    }

    Ray workRay = ray;
    float dLen = 1.0f;
    bool hasXform = false;
    {
        float w2o[12];
        hasXform = ResolveExtraPrimWorldToObj(transformIdx, motionIdx, res, rayTime, w2o);
        if (hasXform) {
            Point3f oObj = TransformPoint3x4(w2o, ray.o);
            Vec3f dObjRaw = TransformVector3x4(w2o, ray.d);
            dLen = Length(dObjRaw);
            if (dLen <= 1e-12f) return -1.0f;
            Vec3f dObj = dObjRaw / dLen;
            float tMaxObj = (ray.tMax < 1e20f) ? (ray.tMax * dLen) : kInfinity;
            workRay = Ray(oObj, dObj, tMaxObj);
        }
    }

    float tObj = workRay.tMax;
    if (!IntersectCurveRecursiveObj<ExtraPrimEvalMode::kClosestT>(
            workRay, bezCp, w0, w1, GetCurveType(c.flags), n0, n1, c.matId, curveIdx, 0u, nullptr,
            &tObj)) {
        return -1.0f;
    }
    float tWorld = hasXform ? (tObj / dLen) : tObj;
    return (tWorld > 0.0f && tWorld < ray.tMax) ? tWorld : -1.0f;
}

PBRT_HD bool IntersectCurvePrim(const Ray& ray, float rayTime, const GpuCurve& c, uint32_t curveIdx,
                                const GpuExtraPrimResources* res, ExtraPrimHit* outHit,
                                uint32_t visMask = 0xFFu) {
    if (outHit == nullptr) {
        return IntersectCurvePrimImpl<ExtraPrimEvalMode::kAnyHit>(ray, rayTime, c, curveIdx, res,
                                                                  nullptr, nullptr, visMask);
    }
    return IntersectCurvePrimImpl<ExtraPrimEvalMode::kFull>(ray, rayTime, c, curveIdx, res, outHit,
                                                            nullptr, visMask);
}

PBRT_HD bool IntersectCubicBezierCurve(const Ray& ray, const GpuCurve& c, uint32_t curveIdx,
                                       ExtraPrimHit* outHit) {
    return IntersectCurvePrim(ray, 0.0f, c, curveIdx, nullptr, outHit);
}

template <ExtraPrimEvalMode kMode>
PBRT_HD bool IntersectAnalyticPrimObj(const Ray& ray, const GpuAnalyticPrim& ap, uint32_t primIdx,
                                      ExtraPrimHit* outHit, float* outT) {
    auto type = static_cast<AnalyticPrimType>(ap.type);
    bool reverseN = (ap.flags & kAnalyticFlagReverseOrientation) != 0u;
    uint32_t resolvedObjId = (ap.objectId != 0u) ? ap.objectId : (ap.matId + 1u);

    if (type == AnalyticPrimType::kPartialSphere) {
        float r = fmaxf(1e-6f, ap.p0);
        float zMin = Clamp(ap.p1, -r, r);
        float zMax = Clamp(ap.p2, zMin, r);
        float phiMax = Clamp(ap.p3, 1e-5f, 2.0f * kPi);

        float b = Dot(ray.o, ray.d);
        Vec3f perp = ray.o - b * ray.d;
        float disc = r * r - LengthSquared(perp);
        if (disc < 0.0f) return false;
        float h = sqrtf(disc);
        float roots[2] = {-b - h, -b + h};

        float tHit = -1.0f;
        Point3f pHit(0.0f);
        float phi = 0.0f;
        for (int k = 0; k < 2; ++k) {
            float tc = roots[k];
            if (tc <= 0.0f || tc >= ray.tMax) continue;
            Point3f pr = ray.o + tc * ray.d;
            float prLen = Length(pr);
            Point3f pRef = (prLen > 1e-12f) ? (pr * (r / prLen)) : Point3f(0.0f, 0.0f, r);
            if (pRef.x == 0.0f && pRef.y == 0.0f) pRef.x = 1e-5f * r;
            if ((zMin > -r && pRef.z < zMin) || (zMax < r && pRef.z > zMax)) continue;
            if constexpr (kMode == ExtraPrimEvalMode::kFull) {
                float pPhi = atan2f(pRef.y, pRef.x);
                if (pPhi < 0.0f) pPhi += 2.0f * kPi;
                if (pPhi > phiMax) continue;
                phi = pPhi;
            } else if (phiMax < 2.0f * kPi - 1e-4f) {
                float pPhi = atan2f(pRef.y, pRef.x);
                if (pPhi < 0.0f) pPhi += 2.0f * kPi;
                if (pPhi > phiMax) continue;
            }
            tHit = tc;
            pHit = pRef;
            break;
        }
        if (tHit <= 0.0f) return false;
        if (outT != nullptr) *outT = tHit;
        if constexpr (kMode == ExtraPrimEvalMode::kFull) {
            if (outHit != nullptr) {
                float thetaMin = acosf(Clamp(zMax / r, -1.0f, 1.0f));
                float thetaMax = acosf(Clamp(zMin / r, -1.0f, 1.0f));
                float theta = acosf(Clamp(pHit.z / r, -1.0f, 1.0f));
                float u = phi / phiMax;
                float v = (thetaMax > thetaMin + 1e-6f)
                              ? ((theta - thetaMin) / (thetaMax - thetaMin))
                              : 0.5f;
                Vec3f dpdu(-pHit.y, pHit.x, 0.0f);
                dpdu = (LengthSquared(dpdu) > 1e-12f) ? Normalize(dpdu) : Vec3f(1.0f, 0.0f, 0.0f);
                Normal3f ng = Normalize(pHit);
                if (reverseN) ng = -ng;
                Vec3f pErr = Gamma(5) * Max(Abs(pHit), Vec3f(r));
                outHit->hit = true;
                outHit->t = tHit;
                outHit->matId = ap.matId;
                outHit->p = pHit;
                outHit->pError = pErr;
                outHit->errDist = Dot(Abs(ng), pErr);
                outHit->ng = ng;
                outHit->dpdu = dpdu;
                outHit->uv = Vec2f(u, v);
                outHit->primRef = PackExtraPrimRef(kExtraKindAnalytic, primIdx);
                outHit->objectId = resolvedObjId;
            }
        }
        return true;
    }

    if (type == AnalyticPrimType::kCylinder) {
        float r = fmaxf(1e-6f, ap.p0);
        float zMin = fminf(ap.p1, ap.p2);
        float zMax = fmaxf(ap.p1, ap.p2);
        float phiMax = Clamp(ap.p3, 1e-5f, 2.0f * kPi);

        float a = ray.d.x * ray.d.x + ray.d.y * ray.d.y;
        if (a < 1e-12f) return false;
        float bHalf = ray.o.x * ray.d.x + ray.o.y * ray.d.y;
        float tMid = -bHalf / a;
        float px = ray.o.x + tMid * ray.d.x;
        float py = ray.o.y + tMid * ray.d.y;
        float disc = a * (r * r - (px * px + py * py));
        if (disc < 0.0f) return false;
        float q = sqrtf(disc);
        float roots[2] = {(-bHalf - q) / a, (-bHalf + q) / a};

        float tHit = -1.0f;
        Point3f pHit(0.0f);
        float phi = 0.0f;
        for (int k = 0; k < 2; ++k) {
            float tc = roots[k];
            if (tc <= 0.0f || tc >= ray.tMax) continue;
            Point3f pr = ray.o + tc * ray.d;
            float hitRad = sqrtf(pr.x * pr.x + pr.y * pr.y);
            if (hitRad > 1e-12f) {
                pr.x *= r / hitRad;
                pr.y *= r / hitRad;
            }
            if (pr.z < zMin || pr.z > zMax) continue;
            if constexpr (kMode == ExtraPrimEvalMode::kFull) {
                float pPhi = atan2f(pr.y, pr.x);
                if (pPhi < 0.0f) pPhi += 2.0f * kPi;
                if (pPhi > phiMax) continue;
                phi = pPhi;
            } else if (phiMax < 2.0f * kPi - 1e-4f) {
                float pPhi = atan2f(pr.y, pr.x);
                if (pPhi < 0.0f) pPhi += 2.0f * kPi;
                if (pPhi > phiMax) continue;
            }
            tHit = tc;
            pHit = pr;
            break;
        }
        if (tHit <= 0.0f) return false;
        if (outT != nullptr) *outT = tHit;
        if constexpr (kMode == ExtraPrimEvalMode::kFull) {
            if (outHit != nullptr) {
                float u = phi / phiMax;
                float v = (zMax > zMin + 1e-6f) ? ((pHit.z - zMin) / (zMax - zMin)) : 0.5f;
                Vec3f dpdu(-pHit.y, pHit.x, 0.0f);
                dpdu = (LengthSquared(dpdu) > 1e-12f) ? Normalize(dpdu) : Vec3f(1.0f, 0.0f, 0.0f);
                Normal3f ng = Normalize(Vec3f(pHit.x, pHit.y, 0.0f));
                if (reverseN) ng = -ng;
                Vec3f pErr = Gamma(5) * Max(Abs(pHit), Vec3f(r));
                outHit->hit = true;
                outHit->t = tHit;
                outHit->matId = ap.matId;
                outHit->p = pHit;
                outHit->pError = pErr;
                outHit->errDist = Dot(Abs(ng), pErr);
                outHit->ng = ng;
                outHit->dpdu = dpdu;
                outHit->uv = Vec2f(u, v);
                outHit->primRef = PackExtraPrimRef(kExtraKindAnalytic, primIdx);
                outHit->objectId = resolvedObjId;
            }
        }
        return true;
    }

    if (type == AnalyticPrimType::kCone) {
        float r = fmaxf(1e-6f, ap.p0);
        float h = fmaxf(1e-6f, ap.p1);
        float phiMax = Clamp(ap.p2, 1e-5f, 2.0f * kPi);
        float k = (r / h) * (r / h);
        float oz = ray.o.z - h;

        float a = ray.d.x * ray.d.x + ray.d.y * ray.d.y - k * ray.d.z * ray.d.z;
        float b = 2.0f * (ray.d.x * ray.o.x + ray.d.y * ray.o.y - k * ray.d.z * oz);
        float c = ray.o.x * ray.o.x + ray.o.y * ray.o.y - k * oz * oz;

        float t0 = 0.0f;
        float t1 = 0.0f;
        if (!SolveQuadraticRobust(a, b, c, &t0, &t1)) return false;
        float roots[2] = {t0, t1};

        float tHit = -1.0f;
        Point3f pHit(0.0f);
        float phi = 0.0f;
        for (int idx = 0; idx < 2; ++idx) {
            float tc = roots[idx];
            if (tc <= 0.0f || tc >= ray.tMax) continue;
            Point3f pr = ray.o + tc * ray.d;
            if (pr.z < 0.0f || pr.z > h) continue;
            if (pr.x == 0.0f && pr.y == 0.0f) pr.x = 1e-5f * r;
            if constexpr (kMode == ExtraPrimEvalMode::kFull) {
                float pPhi = atan2f(pr.y, pr.x);
                if (pPhi < 0.0f) pPhi += 2.0f * kPi;
                if (pPhi > phiMax) continue;
                phi = pPhi;
            } else if (phiMax < 2.0f * kPi - 1e-4f) {
                float pPhi = atan2f(pr.y, pr.x);
                if (pPhi < 0.0f) pPhi += 2.0f * kPi;
                if (pPhi > phiMax) continue;
            }
            tHit = tc;
            pHit = pr;
            break;
        }
        if (tHit <= 0.0f) return false;
        if (outT != nullptr) *outT = tHit;
        if constexpr (kMode == ExtraPrimEvalMode::kFull) {
            if (outHit != nullptr) {
                float u = phi / phiMax;
                float v = Clamp(pHit.z / h, 0.0f, 1.0f);
                Vec3f dpdu(-pHit.y, pHit.x, 0.0f);
                dpdu = (LengthSquared(dpdu) > 1e-12f) ? Normalize(dpdu) : Vec3f(1.0f, 0.0f, 0.0f);
                float radLen = sqrtf(pHit.x * pHit.x + pHit.y * pHit.y);
                Normal3f ng = (radLen > 1e-8f)
                                  ? Normalize(Vec3f(pHit.x * h, pHit.y * h, radLen * r))
                                  : Normal3f(0.0f, 0.0f, 1.0f);
                if (reverseN) ng = -ng;
                Vec3f pErr = Gamma(5) * Max(Abs(pHit), Vec3f(fmaxf(r, h)));
                outHit->hit = true;
                outHit->t = tHit;
                outHit->matId = ap.matId;
                outHit->p = pHit;
                outHit->pError = pErr;
                outHit->errDist = Dot(Abs(ng), pErr);
                outHit->ng = ng;
                outHit->dpdu = dpdu;
                outHit->uv = Vec2f(u, v);
                outHit->primRef = PackExtraPrimRef(kExtraKindAnalytic, primIdx);
                outHit->objectId = resolvedObjId;
            }
        }
        return true;
    }

    if (type == AnalyticPrimType::kDisk) {
        float height = ap.p0;
        float r = fmaxf(1e-6f, ap.p1);
        float rIn = Clamp(ap.p2, 0.0f, r);
        float phiMax = Clamp(ap.p3, 1e-5f, 2.0f * kPi);

        if (fabsf(ray.d.z) < 1e-10f) return false;
        float tHit = (height - ray.o.z) / ray.d.z;
        if (tHit <= 0.0f || tHit >= ray.tMax) return false;

        Point3f pHit = ray.o + tHit * ray.d;
        pHit.z = height;
        float dist2 = pHit.x * pHit.x + pHit.y * pHit.y;
        if (dist2 > r * r || dist2 < rIn * rIn) return false;
        float phi = 0.0f;
        if constexpr (kMode == ExtraPrimEvalMode::kFull) {
            phi = atan2f(pHit.y, pHit.x);
            if (phi < 0.0f) phi += 2.0f * kPi;
            if (phi > phiMax) return false;
        } else if (phiMax < 2.0f * kPi - 1e-4f) {
            phi = atan2f(pHit.y, pHit.x);
            if (phi < 0.0f) phi += 2.0f * kPi;
            if (phi > phiMax) return false;
        }

        if (outT != nullptr) *outT = tHit;
        if constexpr (kMode == ExtraPrimEvalMode::kFull) {
            if (outHit != nullptr) {
                float u = phi / phiMax;
                float v =
                    (r > rIn + 1e-6f) ? Clamp((r - sqrtf(dist2)) / (r - rIn), 0.0f, 1.0f) : 0.0f;
                Vec3f dpdu = (dist2 > 1e-12f) ? Normalize(Vec3f(-pHit.y, pHit.x, 0.0f))
                                              : Vec3f(1.0f, 0.0f, 0.0f);
                Normal3f ng = reverseN ? Normal3f(0.0f, 0.0f, -1.0f) : Normal3f(0.0f, 0.0f, 1.0f);
                Vec3f pErr = Gamma(5) * Max(Abs(pHit), Vec3f(r));
                outHit->hit = true;
                outHit->t = tHit;
                outHit->matId = ap.matId;
                outHit->p = pHit;
                outHit->pError = pErr;
                outHit->errDist = Dot(Abs(ng), pErr);
                outHit->ng = ng;
                outHit->dpdu = dpdu;
                outHit->uv = Vec2f(u, v);
                outHit->primRef = PackExtraPrimRef(kExtraKindAnalytic, primIdx);
                outHit->objectId = resolvedObjId;
            }
        }
        return true;
    }

    if (type == AnalyticPrimType::kParaboloid) {
        float r = fmaxf(1e-6f, ap.p0);
        float zMin = fmaxf(0.0f, fminf(ap.p1, ap.p2));
        float zMax = fmaxf(zMin + 1e-6f, fmaxf(ap.p1, ap.p2));
        float phiMax = Clamp(ap.p3, 1e-5f, 2.0f * kPi);
        float k = zMax / (r * r);

        float a = k * (ray.d.x * ray.d.x + ray.d.y * ray.d.y);
        float b = 2.0f * k * (ray.d.x * ray.o.x + ray.d.y * ray.o.y) - ray.d.z;
        float c = k * (ray.o.x * ray.o.x + ray.o.y * ray.o.y) - ray.o.z;

        float t0 = 0.0f;
        float t1 = 0.0f;
        if (!SolveQuadraticRobust(a, b, c, &t0, &t1)) return false;
        float roots[2] = {t0, t1};

        float tHit = -1.0f;
        Point3f pHit(0.0f);
        float phi = 0.0f;
        for (int idx = 0; idx < 2; ++idx) {
            float tc = roots[idx];
            if (tc <= 0.0f || tc >= ray.tMax) continue;
            Point3f pr = ray.o + tc * ray.d;
            if (pr.z < zMin || pr.z > zMax) continue;
            if (pr.x == 0.0f && pr.y == 0.0f) pr.x = 1e-5f * r;
            if constexpr (kMode == ExtraPrimEvalMode::kFull) {
                float pPhi = atan2f(pr.y, pr.x);
                if (pPhi < 0.0f) pPhi += 2.0f * kPi;
                if (pPhi > phiMax) continue;
                phi = pPhi;
            } else if (phiMax < 2.0f * kPi - 1e-4f) {
                float pPhi = atan2f(pr.y, pr.x);
                if (pPhi < 0.0f) pPhi += 2.0f * kPi;
                if (pPhi > phiMax) continue;
            }
            tHit = tc;
            pHit = pr;
            break;
        }
        if (tHit <= 0.0f) return false;
        if (outT != nullptr) *outT = tHit;
        if constexpr (kMode == ExtraPrimEvalMode::kFull) {
            if (outHit != nullptr) {
                float u = phi / phiMax;
                float v = Clamp((pHit.z - zMin) / (zMax - zMin), 0.0f, 1.0f);
                float xy2 = pHit.x * pHit.x + pHit.y * pHit.y;
                Vec3f dpdu = (xy2 > 1e-12f) ? Normalize(Vec3f(-pHit.y, pHit.x, 0.0f))
                                            : Vec3f(1.0f, 0.0f, 0.0f);
                Normal3f ng = Normalize(Vec3f(2.0f * k * pHit.x, 2.0f * k * pHit.y, -1.0f));
                if (reverseN) ng = -ng;
                Vec3f pErr = Gamma(5) * Max(Abs(pHit), Vec3f(fmaxf(r, zMax)));
                outHit->hit = true;
                outHit->t = tHit;
                outHit->matId = ap.matId;
                outHit->p = pHit;
                outHit->pError = pErr;
                outHit->errDist = Dot(Abs(ng), pErr);
                outHit->ng = ng;
                outHit->dpdu = dpdu;
                outHit->uv = Vec2f(u, v);
                outHit->primRef = PackExtraPrimRef(kExtraKindAnalytic, primIdx);
                outHit->objectId = resolvedObjId;
            }
        }
        return true;
    }

    if (type == AnalyticPrimType::kPoint) {
        Point3f center(ap.p0, ap.p1, ap.p2);
        float r = fmaxf(1e-6f, ap.p3);
        Vec3f qNorm(ap.q0, ap.q1, ap.q2);
        float qLen2 = LengthSquared(qNorm);
        if (qLen2 > 1e-8f) {
            Normal3f n = qNorm / sqrtf(qLen2);
            if (reverseN) n = -n;
            float denom = Dot(n, ray.d);
            if (fabsf(denom) < 1e-8f) return false;
            float tHit = Dot(center - ray.o, n) / denom;
            if (tHit <= 0.0f || tHit >= ray.tMax) return false;
            Point3f pHit = ray.o + tHit * ray.d;
            Vec3f rel = pHit - center;
            if (LengthSquared(rel) > r * r) return false;
            if (outT != nullptr) *outT = tHit;
            if constexpr (kMode == ExtraPrimEvalMode::kFull) {
                if (outHit != nullptr) {
                    Frame f = Frame::FromZ(n);
                    Vec3f pErr = Gamma(5) * Max(Abs(pHit), Vec3f(r));
                    outHit->hit = true;
                    outHit->t = tHit;
                    outHit->matId = ap.matId;
                    outHit->p = pHit;
                    outHit->pError = pErr;
                    outHit->errDist = Dot(Abs(n), pErr);
                    outHit->ng = n;
                    outHit->dpdu = f.x;
                    outHit->uv =
                        Vec2f(0.5f + 0.5f * Dot(rel, f.x) / r, 0.5f + 0.5f * Dot(rel, f.y) / r);
                    outHit->primRef = PackExtraPrimRef(kExtraKindAnalytic, primIdx);
                    outHit->objectId = resolvedObjId;
                }
            }
            return true;
        }

        Vec3f oc = ray.o - center;
        float proj = Dot(oc, ray.d);
        Vec3f perp = oc - proj * ray.d;
        float disc = r * r - LengthSquared(perp);
        if (disc < 0.0f) return false;
        float h = sqrtf(disc);
        float t0 = -proj - h;
        float t1 = -proj + h;
        float tHit = (t0 > 0.0f) ? t0 : ((t1 > 0.0f) ? t1 : -1.0f);
        if (tHit <= 0.0f || tHit >= ray.tMax) return false;
        if (outT != nullptr) *outT = tHit;
        if constexpr (kMode == ExtraPrimEvalMode::kFull) {
            if (outHit != nullptr) {
                Point3f pRaw = ray.o + tHit * ray.d;
                Normal3f n = Normalize(pRaw - center);
                Point3f pRef = center + n * r;
                if (reverseN) n = -n;
                float phi = atan2f(n.z, n.x);
                if (phi < 0.0f) phi += 2.0f * kPi;
                float theta = acosf(Clamp(n.y, -1.0f, 1.0f));
                Vec3f dpdu(-n.z, 0.0f, n.x);
                if (LengthSquared(dpdu) < 1e-8f) dpdu = Vec3f(1.0f, 0.0f, 0.0f);
                Vec3f pErr = Gamma(5) * Max(Abs(pRef), Vec3f(r));
                outHit->hit = true;
                outHit->t = tHit;
                outHit->matId = ap.matId;
                outHit->p = pRef;
                outHit->pError = pErr;
                outHit->errDist = Dot(Abs(n), pErr);
                outHit->ng = n;
                outHit->dpdu = Normalize(dpdu);
                outHit->uv = Vec2f(phi * (0.5f * kInvPi), theta * kInvPi);
                outHit->primRef = PackExtraPrimRef(kExtraKindAnalytic, primIdx);
                outHit->objectId = resolvedObjId;
            }
        }
        return true;
    }

    (void)primIdx;
    (void)outHit;
    (void)outT;
    return false;
}

PBRT_HD_NOINLINE bool IntersectAnalyticPrimObjFull(const Ray& ray, const GpuAnalyticPrim& ap,
                                                   uint32_t primIdx, ExtraPrimHit* outHit,
                                                   float* outT) {
    return IntersectAnalyticPrimObj<ExtraPrimEvalMode::kFull>(ray, ap, primIdx, outHit, outT);
}

template <ExtraPrimEvalMode kMode>
PBRT_HD_NOINLINE bool
IntersectAnalyticPrimImpl(const Ray& ray, float rayTime, const GpuAnalyticPrim& ap,
                          uint32_t primIdx, const GpuExtraPrimResources* res, ExtraPrimHit* outHit,
                          float* outT, uint32_t visMask = 0xFFu) {
    if (!IsExtraPrimVisible(ap.flags, visMask)) return false;

    Ray workRay = ray;
    float dLen = 1.0f;
    bool hasXform = false;
    {
        float w2o[12];
        hasXform = ResolveExtraPrimWorldToObj(ap.transformIdx, ap.motionIdx, res, rayTime, w2o);
        if (hasXform) {
            Point3f oObj = TransformPoint3x4(w2o, ray.o);
            Vec3f dObjRaw = TransformVector3x4(w2o, ray.d);
            dLen = Length(dObjRaw);
            if (dLen <= 1e-12f) return false;
            Vec3f dObj = dObjRaw / dLen;
            float tMaxObj = (ray.tMax < 1e20f) ? (ray.tMax * dLen) : kInfinity;
            workRay = Ray(oObj, dObj, tMaxObj);
        }
    }

    float tObj = workRay.tMax;
    if constexpr (kMode == ExtraPrimEvalMode::kFull) {
        if (!IntersectAnalyticPrimObjFull(workRay, ap, primIdx, outHit, &tObj)) {
            return false;
        }
        if (hasXform) {
            float tWorld = tObj / dLen;
            if (tWorld <= 0.0f || tWorld >= ray.tMax) return false;
            if (outT != nullptr) *outT = tWorld;
            if (outHit != nullptr) {
                TransformExtraPrimHitToWorld(ap.transformIdx, ap.motionIdx, res, rayTime, dLen,
                                             outHit);
            }
        } else if (outT != nullptr) {
            *outT = tObj;
        }
        return true;
    } else {
        if (!IntersectAnalyticPrimObj<kMode>(workRay, ap, primIdx, nullptr, &tObj)) {
            return false;
        }
        if constexpr (kMode == ExtraPrimEvalMode::kClosestT) {
            float tWorld = hasXform ? (tObj / dLen) : tObj;
            if (tWorld <= 0.0f || tWorld >= ray.tMax) return false;
            if (outT != nullptr) *outT = tWorld;
        }
        return true;
    }
}

PBRT_HD_NOINLINE float IntersectAnalyticPrimClosestT(const Ray& ray, float rayTime,
                                                     const GpuAnalyticPrim& ap,
                                                     const GpuExtraPrimResources* res) {
    Ray workRay = ray;
    float dLen = 1.0f;
    bool hasXform = false;
    {
        float w2o[12];
        hasXform = ResolveExtraPrimWorldToObj(ap.transformIdx, ap.motionIdx, res, rayTime, w2o);
        if (hasXform) {
            Point3f oObj = TransformPoint3x4(w2o, ray.o);
            Vec3f dObjRaw = TransformVector3x4(w2o, ray.d);
            dLen = Length(dObjRaw);
            if (dLen <= 1e-12f) return -1.0f;
            Vec3f dObj = dObjRaw / dLen;
            float tMaxObj = (ray.tMax < 1e20f) ? (ray.tMax * dLen) : kInfinity;
            workRay = Ray(oObj, dObj, tMaxObj);
        }
    }

    float tObj = workRay.tMax;
    if (!IntersectAnalyticPrimObj<ExtraPrimEvalMode::kClosestT>(workRay, ap, 0u, nullptr, &tObj)) {
        return -1.0f;
    }
    float tWorld = hasXform ? (tObj / dLen) : tObj;
    return (tWorld > 0.0f && tWorld < ray.tMax) ? tWorld : -1.0f;
}

PBRT_HD bool IntersectAnalyticPrim(const Ray& ray, float rayTime, const GpuAnalyticPrim& ap,
                                   uint32_t primIdx, const GpuExtraPrimResources* res,
                                   ExtraPrimHit* outHit, uint32_t visMask = 0xFFu) {
    if (outHit == nullptr) {
        return IntersectAnalyticPrimImpl<ExtraPrimEvalMode::kAnyHit>(ray, rayTime, ap, primIdx, res,
                                                                     nullptr, nullptr, visMask);
    }
    return IntersectAnalyticPrimImpl<ExtraPrimEvalMode::kFull>(ray, rayTime, ap, primIdx, res,
                                                               outHit, nullptr, visMask);
}

template <ExtraPrimEvalMode kMode>
PBRT_HD bool IntersectExtraPrimRefMode(const Ray& ray, float rayTime, uint32_t primRef,
                                       const GpuExtraPrimResources* res, ExtraPrimHit* outHit,
                                       float* outT, uint32_t visMask = 0xFFu) {
    if (res == nullptr) return false;
    uint32_t kind = UnpackExtraPrimKind(primRef);
    uint32_t idx = UnpackExtraPrimIdx(primRef);
    if (kind == kExtraKindSphere) {
        if (res->spheres == nullptr || idx >= res->sphereCount) return false;
        if constexpr (kMode == ExtraPrimEvalMode::kFull) {
            bool h = IntersectSpherePrim(ray, res->spheres[idx], idx, outHit, visMask);
            if (h && outT != nullptr && outHit != nullptr) *outT = outHit->t;
            return h;
        } else {
            return IntersectSpherePrimTOnly(ray, res->spheres[idx], outT, visMask);
        }
    }
    if (kind == kExtraKindCurve) {
        if (res->curves == nullptr || idx >= res->curveCount) return false;
        return IntersectCurvePrimImpl<kMode>(ray, rayTime, res->curves[idx], idx, res, outHit, outT,
                                             visMask);
    }
    if (kind == kExtraKindAnalytic) {
        if (res->analyticPrims == nullptr || idx >= res->analyticPrimCount) return false;
        return IntersectAnalyticPrimImpl<kMode>(ray, rayTime, res->analyticPrims[idx], idx, res,
                                                outHit, outT, visMask);
    }
    return false;
}

PBRT_HD bool IntersectExtraBvhNodeBox(const GpuExtraPrimBvhNode& node, const Point3f& orig,
                                      const Vec3f& invD, float tMax, float* outTNear) {
    float tx0 = (node.bMin[0] - orig.x) * invD.x;
    float tx1 = (node.bMax[0] - orig.x) * invD.x;
    float tMin = fminf(tx0, tx1);
    float tFar = fmaxf(tx0, tx1);

    float ty0 = (node.bMin[1] - orig.y) * invD.y;
    float ty1 = (node.bMax[1] - orig.y) * invD.y;
    tMin = fmaxf(tMin, fminf(ty0, ty1));
    tFar = fminf(tFar, fmaxf(ty0, ty1));

    float tz0 = (node.bMin[2] - orig.z) * invD.z;
    float tz1 = (node.bMax[2] - orig.z) * invD.z;
    tMin = fmaxf(tMin, fminf(tz0, tz1));
    tFar = fminf(tFar, fmaxf(tz0, tz1));

    tMin = fmaxf(tMin, 0.0f);
    if (tMin <= tFar && tMin < tMax) {
        if (outTNear != nullptr) *outTNear = tMin;
        return true;
    }
    return false;
}

PBRT_HD Vec3f ExtraSafeInvDir(const Vec3f& d) {
    auto inv = [](float v) -> float {
        return (fabsf(v) > 1e-12f) ? (1.0f / v) : ((v >= 0.0f) ? 1e12f : -1e12f);
    };
    return Vec3f(inv(d.x), inv(d.y), inv(d.z));
}

struct ExtraPrimClosestResult {
    float t;
    uint32_t primRef;
};

PBRT_HD_NOINLINE ExtraPrimClosestResult IntersectExtraPrimitivesClosestBVH(
    const Ray& ray, float rayTime, const GpuExtraPrimResources* res, uint32_t visMask = 0xFFu) {
    ExtraPrimClosestResult out{ray.tMax, 0xFFFFFFFFu};
    if (res == nullptr) return out;
    Ray activeRay = ray;

    if (res->bvhNodes != nullptr && res->bvhPrimRefs != nullptr && res->bvhNodeCount > 0u) {
        Vec3f invD = ExtraSafeInvDir(activeRay.d);
        if (!IntersectExtraBvhNodeBox(res->bvhNodes[0], activeRay.o, invD, activeRay.tMax,
                                      nullptr)) {
            return out;
        }
        uint32_t stackIdx[32];
        int sp = 0;
        stackIdx[sp++] = 0u;

        while (sp > 0) {
            uint32_t nodeIdx = stackIdx[--sp];
            const GpuExtraPrimBvhNode node = res->bvhNodes[nodeIdx];
            if (!IntersectExtraBvhNodeBox(node, activeRay.o, invD, activeRay.tMax, nullptr)) {
                continue;
            }

            if (node.IsLeaf()) {
                uint32_t count = node.PrimCount();
                uint32_t start = node.leftOrStart;
                for (uint32_t i = 0u; i < count; ++i) {
                    uint32_t ref = res->bvhPrimRefs[start + i];
                    uint32_t kind = UnpackExtraPrimKind(ref);
                    uint32_t idx = UnpackExtraPrimIdx(ref);
                    float candT = -1.0f;
                    if (kind == kExtraKindSphere) {
                        if (res->spheres != nullptr && idx < res->sphereCount &&
                            IsExtraPrimVisible(res->spheres[idx].flags, visMask)) {
                            float spT = activeRay.tMax;
                            if (IntersectSpherePrimTOnly(activeRay, res->spheres[idx], &spT,
                                                         visMask)) {
                                candT = spT;
                            }
                        }
                    } else if (kind == kExtraKindCurve) {
                        if (res->curves != nullptr && idx < res->curveCount &&
                            IsExtraPrimVisible(res->curves[idx].flags, visMask)) {
                            candT = IntersectCurvePrimClosestT(activeRay, rayTime, res->curves[idx],
                                                               idx, res);
                        }
                    } else if (kind == kExtraKindAnalytic) {
                        if (res->analyticPrims != nullptr && idx < res->analyticPrimCount &&
                            IsExtraPrimVisible(res->analyticPrims[idx].flags, visMask)) {
                            candT = IntersectAnalyticPrimClosestT(activeRay, rayTime,
                                                                  res->analyticPrims[idx], res);
                        }
                    }
                    if (candT > 0.0f && candT < activeRay.tMax) {
                        activeRay.tMax = candT;
                        out.t = candT;
                        out.primRef = ref;
                    }
                }
            } else {
                uint32_t leftIdx = node.leftOrStart;
                uint32_t rightIdx = node.RightChild();
                float tL = kInfinity;
                float tR = kInfinity;
                bool hitL = IntersectExtraBvhNodeBox(res->bvhNodes[leftIdx], activeRay.o, invD,
                                                     activeRay.tMax, &tL);
                bool hitR = IntersectExtraBvhNodeBox(res->bvhNodes[rightIdx], activeRay.o, invD,
                                                     activeRay.tMax, &tR);
                if (hitL && hitR) {
                    if (tL <= tR) {
                        if (sp < 32) stackIdx[sp++] = rightIdx;
                        if (sp < 32) stackIdx[sp++] = leftIdx;
                    } else {
                        if (sp < 32) stackIdx[sp++] = leftIdx;
                        if (sp < 32) stackIdx[sp++] = rightIdx;
                    }
                } else if (hitL) {
                    if (sp < 32) stackIdx[sp++] = leftIdx;
                } else if (hitR) {
                    if (sp < 32) stackIdx[sp++] = rightIdx;
                }
            }
        }
        return out;
    }

#if !defined(__CUDA_ARCH__)
    if (res->spheres != nullptr) {
        for (uint32_t i = 0u; i < res->sphereCount; ++i) {
            if (!IsExtraPrimVisible(res->spheres[i].flags, visMask)) continue;
            float candT = activeRay.tMax;
            if (IntersectSpherePrimTOnly(activeRay, res->spheres[i], &candT, visMask)) {
                activeRay.tMax = candT;
                out.t = candT;
                out.primRef = PackExtraPrimRef(kExtraKindSphere, i);
            }
        }
    }
    if (res->curves != nullptr) {
        for (uint32_t i = 0u; i < res->curveCount; ++i) {
            if (!IsExtraPrimVisible(res->curves[i].flags, visMask)) continue;
            float candT = IntersectCurvePrimClosestT(activeRay, rayTime, res->curves[i], i, res);
            if (candT > 0.0f && candT < activeRay.tMax) {
                activeRay.tMax = candT;
                out.t = candT;
                out.primRef = PackExtraPrimRef(kExtraKindCurve, i);
            }
        }
    }
    if (res->analyticPrims != nullptr) {
        for (uint32_t i = 0u; i < res->analyticPrimCount; ++i) {
            if (!IsExtraPrimVisible(res->analyticPrims[i].flags, visMask)) continue;
            float candT =
                IntersectAnalyticPrimClosestT(activeRay, rayTime, res->analyticPrims[i], res);
            if (candT > 0.0f && candT < activeRay.tMax) {
                activeRay.tMax = candT;
                out.t = candT;
                out.primRef = PackExtraPrimRef(kExtraKindAnalytic, i);
            }
        }
    }
#endif
    return out;
}

#if !defined(__CUDA_ARCH__)
inline bool IntersectExtraPrimitivesClosestBVHHost(const Ray& ray, float rayTime,
                                                   const GpuExtraPrimResources* res, float* outT,
                                                   uint32_t* outPrimRef, uint32_t visMask,
                                                   uint32_t* outVisitedNodes) {
    if (res == nullptr) return false;
    bool found = false;
    uint32_t bestRef = 0xFFFFFFFFu;
    Ray activeRay = ray;

    if (res->bvhNodes != nullptr && res->bvhPrimRefs != nullptr && res->bvhNodeCount > 0u) {
        Vec3f invD = ExtraSafeInvDir(activeRay.d);
        if (!IntersectExtraBvhNodeBox(res->bvhNodes[0], activeRay.o, invD, activeRay.tMax,
                                      nullptr)) {
            return false;
        }
        uint32_t stackIdx[32];
        int sp = 0;
        stackIdx[sp++] = 0u;
        while (sp > 0) {
            uint32_t nodeIdx = stackIdx[--sp];
            const GpuExtraPrimBvhNode node = res->bvhNodes[nodeIdx];
            if (!IntersectExtraBvhNodeBox(node, activeRay.o, invD, activeRay.tMax, nullptr)) {
                continue;
            }
            if (outVisitedNodes != nullptr) ++(*outVisitedNodes);
            if (node.IsLeaf()) {
                uint32_t count = node.PrimCount();
                uint32_t start = node.leftOrStart;
                for (uint32_t i = 0u; i < count; ++i) {
                    uint32_t ref = res->bvhPrimRefs[start + i];
                    float candT = activeRay.tMax;
                    if (IntersectExtraPrimRefMode<ExtraPrimEvalMode::kClosestT>(
                            activeRay, rayTime, ref, res, nullptr, &candT, visMask)) {
                        activeRay.tMax = candT;
                        bestRef = ref;
                        found = true;
                    }
                }
            } else {
                uint32_t leftIdx = node.leftOrStart;
                uint32_t rightIdx = node.RightChild();
                float tL = kInfinity;
                float tR = kInfinity;
                bool hitL = IntersectExtraBvhNodeBox(res->bvhNodes[leftIdx], activeRay.o, invD,
                                                     activeRay.tMax, &tL);
                bool hitR = IntersectExtraBvhNodeBox(res->bvhNodes[rightIdx], activeRay.o, invD,
                                                     activeRay.tMax, &tR);
                if (hitL && hitR) {
                    if (tL <= tR) {
                        if (sp < 32) stackIdx[sp++] = rightIdx;
                        if (sp < 32) stackIdx[sp++] = leftIdx;
                    } else {
                        if (sp < 32) stackIdx[sp++] = leftIdx;
                        if (sp < 32) stackIdx[sp++] = rightIdx;
                    }
                } else if (hitL) {
                    if (sp < 32) stackIdx[sp++] = leftIdx;
                } else if (hitR) {
                    if (sp < 32) stackIdx[sp++] = rightIdx;
                }
            }
        }
        if (found) {
            if (outT != nullptr) *outT = activeRay.tMax;
            if (outPrimRef != nullptr) *outPrimRef = bestRef;
        }
        return found;
    }

    ExtraPrimClosestResult resLin = IntersectExtraPrimitivesClosestBVH(ray, rayTime, res, visMask);
    if (resLin.primRef != 0xFFFFFFFFu) {
        if (outT != nullptr) *outT = resLin.t;
        if (outPrimRef != nullptr) *outPrimRef = resLin.primRef;
        return true;
    }
    return false;
}
#endif

PBRT_HD_NOINLINE bool OccludedExtraPrimitivesBVH(const Ray& ray, float rayTime,
                                                 const GpuExtraPrimResources* res,
                                                 uint32_t visMask = 0xFFu) {
    if (res == nullptr) return false;
    if (res->bvhNodes != nullptr && res->bvhPrimRefs != nullptr && res->bvhNodeCount > 0u) {
        Vec3f invD = ExtraSafeInvDir(ray.d);
        if (!IntersectExtraBvhNodeBox(res->bvhNodes[0], ray.o, invD, ray.tMax, nullptr)) {
            return false;
        }
        uint32_t stackIdx[32];
        int sp = 0;
        stackIdx[sp++] = 0u;
        while (sp > 0) {
            uint32_t nodeIdx = stackIdx[--sp];
            const GpuExtraPrimBvhNode node = res->bvhNodes[nodeIdx];
            if (node.IsLeaf()) {
                uint32_t count = node.PrimCount();
                uint32_t start = node.leftOrStart;
                for (uint32_t i = 0u; i < count; ++i) {
                    if (IntersectExtraPrimRefMode<ExtraPrimEvalMode::kAnyHit>(
                            ray, rayTime, res->bvhPrimRefs[start + i], res, nullptr, nullptr,
                            visMask)) {
                        return true;
                    }
                }
            } else {
                uint32_t leftIdx = node.leftOrStart;
                uint32_t rightIdx = node.RightChild();
                if (IntersectExtraBvhNodeBox(res->bvhNodes[leftIdx], ray.o, invD, ray.tMax,
                                             nullptr) &&
                    sp < 32) {
                    stackIdx[sp++] = leftIdx;
                }
                if (IntersectExtraBvhNodeBox(res->bvhNodes[rightIdx], ray.o, invD, ray.tMax,
                                             nullptr) &&
                    sp < 32) {
                    stackIdx[sp++] = rightIdx;
                }
            }
        }
        return false;
    }

#if !defined(__CUDA_ARCH__)
    if (res->spheres != nullptr) {
        for (uint32_t i = 0u; i < res->sphereCount; ++i) {
            if (IntersectSpherePrimTOnly(ray, res->spheres[i], nullptr, visMask)) return true;
        }
    }
    if (res->curves != nullptr) {
        for (uint32_t i = 0u; i < res->curveCount; ++i) {
            if (IntersectCurvePrimImpl<ExtraPrimEvalMode::kAnyHit>(
                    ray, rayTime, res->curves[i], i, res, nullptr, nullptr, visMask)) {
                return true;
            }
        }
    }
    if (res->analyticPrims != nullptr) {
        for (uint32_t i = 0u; i < res->analyticPrimCount; ++i) {
            if (IntersectAnalyticPrimImpl<ExtraPrimEvalMode::kAnyHit>(
                    ray, rayTime, res->analyticPrims[i], i, res, nullptr, nullptr, visMask)) {
                return true;
            }
        }
    }
#endif
    return false;
}

PBRT_HD_NOINLINE bool IntersectExtraPrimitivesSssBVH(const Ray& ray, float rayTime,
                                                     uint32_t targetObjId,
                                                     const GpuExtraPrimResources* res,
                                                     ExtraPrimHit* outHit) {
    if (res == nullptr || outHit == nullptr) return false;
    bool found = false;
    Ray activeRay = ray;

    auto testRef = [&](uint32_t primRef) {
        uint32_t kind = UnpackExtraPrimKind(primRef);
        uint32_t idx = UnpackExtraPrimIdx(primRef);
        if (kind == kExtraKindSphere) {
            if (res->spheres == nullptr || idx >= res->sphereCount) return;
            if (!IsExtraPrimVisible(res->spheres[idx].flags, kVisSss)) return;
            if ((res->spheres[idx].matId + 1u) != targetObjId) return;
            if (IntersectSpherePrim(activeRay, res->spheres[idx], idx, outHit)) {
                activeRay.tMax = outHit->t;
                found = true;
            }
        } else if (kind == kExtraKindAnalytic) {
            if (res->analyticPrims == nullptr || idx >= res->analyticPrimCount) return;
            const GpuAnalyticPrim& ap = res->analyticPrims[idx];
            if (!IsExtraPrimVisible(ap.flags, kVisSss)) return;
            if (!IsClosedAnalyticPrimType(ap.type)) return;
            uint32_t objId = (ap.objectId != 0u) ? ap.objectId : (ap.matId + 1u);
            if (objId != targetObjId) return;
            if (IntersectAnalyticPrimImpl<ExtraPrimEvalMode::kFull>(activeRay, rayTime, ap, idx,
                                                                    res, outHit, nullptr)) {
                activeRay.tMax = outHit->t;
                found = true;
            }
        }
    };

    if (res->bvhNodes != nullptr && res->bvhPrimRefs != nullptr && res->bvhNodeCount > 0u) {
        Vec3f invD = ExtraSafeInvDir(activeRay.d);
        if (!IntersectExtraBvhNodeBox(res->bvhNodes[0], activeRay.o, invD, activeRay.tMax,
                                      nullptr)) {
            return false;
        }
        uint32_t stackIdx[32];
        int sp = 0;
        stackIdx[sp++] = 0u;
        while (sp > 0) {
            uint32_t nodeIdx = stackIdx[--sp];
            const GpuExtraPrimBvhNode node = res->bvhNodes[nodeIdx];
            if (!IntersectExtraBvhNodeBox(node, activeRay.o, invD, activeRay.tMax, nullptr)) {
                continue;
            }
            if (node.IsLeaf()) {
                uint32_t count = node.PrimCount();
                uint32_t start = node.leftOrStart;
                for (uint32_t i = 0u; i < count; ++i) {
                    testRef(res->bvhPrimRefs[start + i]);
                }
            } else {
                uint32_t leftIdx = node.leftOrStart;
                uint32_t rightIdx = node.RightChild();
                if (IntersectExtraBvhNodeBox(res->bvhNodes[leftIdx], activeRay.o, invD,
                                             activeRay.tMax, nullptr) &&
                    sp < 32) {
                    stackIdx[sp++] = leftIdx;
                }
                if (IntersectExtraBvhNodeBox(res->bvhNodes[rightIdx], activeRay.o, invD,
                                             activeRay.tMax, nullptr) &&
                    sp < 32) {
                    stackIdx[sp++] = rightIdx;
                }
            }
        }
        return found;
    }

#if !defined(__CUDA_ARCH__)
    for (uint32_t s = 0u; s < res->sphereCount; ++s) {
        testRef(PackExtraPrimRef(kExtraKindSphere, s));
    }
    for (uint32_t a = 0u; a < res->analyticPrimCount; ++a) {
        testRef(PackExtraPrimRef(kExtraKindAnalytic, a));
    }
#endif
    return found;
}

PBRT_HD_NOINLINE bool ResolveExtraPrimHitByRef(const GpuExtraPrimResources* res, uint32_t primRef,
                                               const Ray& ray, float rayTime, float hitT,
                                               ExtraPrimHit* outHit, float fallbackU = -1.0f) {
    if (res == nullptr || outHit == nullptr) return false;
    float tLimit = (hitT < 1e20f) ? (hitT + fmaxf(1e-3f, 2e-3f * hitT)) : kInfinity;
    Ray r(ray.o, ray.d, tLimit);
    if (IntersectExtraPrimRefMode<ExtraPrimEvalMode::kFull>(r, rayTime, primRef, res, outHit,
                                                            nullptr)) {
        return true;
    }
    if (fallbackU >= 0.0f && UnpackExtraPrimKind(primRef) == kExtraKindCurve) {
        uint32_t idx = UnpackExtraPrimIdx(primRef);
        if (res->curves != nullptr && idx < res->curveCount) {
            const GpuCurve c = res->curves[idx];
            float u = Clamp(fallbackU, 0.0f, 1.0f);
            Point3f pHit = ray.o + hitT * ray.d;
            Point3f pCenter = EvalCubicBezierPos(c, u);
            Vec3f tang = EvalCubicBezierDeriv(c, u);
            Vec3f dpdu = (LengthSquared(tang) > 1e-10f) ? Normalize(tang) : Vec3f(0.0f, 1.0f, 0.0f);
            Vec3f diff = pHit - pCenter;
            Normal3f n = (LengthSquared(diff) > 1e-12f) ? Normalize(diff) : Normalize(-ray.d);
            float rMid = 0.5f * Lerp(u, c.w0, c.w1);
            float curveScale = fmaxf(MaxComponent(Abs(pHit)), fmaxf(rMid, 1e-4f));
            Vec3f side = Cross(dpdu, -ray.d);
            float h =
                (LengthSquared(side) > 1e-10f) ? Clamp(Dot(n, Normalize(side)), -1.0f, 1.0f) : 0.0f;
            Vec3f pErr = Gamma(7) * Max(Abs(pHit), Vec3f(curveScale));
            outHit->hit = true;
            outHit->t = hitT;
            outHit->matId = c.matId;
            outHit->p = pHit;
            outHit->pError = pErr;
            outHit->errDist = Dot(Abs(n), pErr);
            outHit->ng = n;
            outHit->dpdu = dpdu;
            outHit->uv = Vec2f(u, 0.5f + 0.5f * h);
            outHit->primRef = primRef;
            outHit->objectId = c.matId + 1u;
            return true;
        }
    }
    return false;
}

PBRT_HD bool IntersectExtraPrimitivesBVH(const Ray& ray, float rayTime,
                                         const GpuExtraPrimResources* res, ExtraPrimHit* outHit,
                                         uint32_t visMask = 0xFFu,
                                         uint32_t* outVisitedNodes = nullptr) {
    float bestT = ray.tMax;
    uint32_t bestRef = 0xFFFFFFFFu;
#if defined(__CUDA_ARCH__)
    (void)outVisitedNodes;
    ExtraPrimClosestResult cr = IntersectExtraPrimitivesClosestBVH(ray, rayTime, res, visMask);
    if (cr.primRef == 0xFFFFFFFFu) {
        return false;
    }
    bestT = cr.t;
    bestRef = cr.primRef;
#else
    if (!IntersectExtraPrimitivesClosestBVHHost(ray, rayTime, res, &bestT, &bestRef, visMask,
                                                outVisitedNodes)) {
        return false;
    }
#endif
    if (outHit != nullptr) {
        return ResolveExtraPrimHitByRef(res, bestRef, ray, rayTime, bestT, outHit);
    }
    return true;
}

} // namespace pbrt
