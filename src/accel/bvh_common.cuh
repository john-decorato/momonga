#pragma once

#include "core/math.cuh"
#include "core/quaternion.cuh"

#include <cstdint>

namespace pbrt {

// Compressed Wide BVH8 node (80 bytes = 5 x uint4, Ylitie et al. 2017)
struct alignas(16) CWBVHNode {
    float pMin[3];
    uint8_t e[3];
    uint8_t imask;
    uint32_t childBaseIdx;
    uint32_t triBaseIdx;
    uint8_t meta[8];
    uint8_t qloX[8];
    uint8_t qloY[8];
    uint8_t qloZ[8];
    uint8_t qhiX[8];
    uint8_t qhiY[8];
    uint8_t qhiZ[8];
};
static_assert(sizeof(CWBVHNode) == 80, "CWBVHNode must be 80 bytes");
static_assert(alignof(CWBVHNode) == 16, "CWBVHNode must be 16-byte aligned");

PBRT_HD float DecodeCWBVHQuantScale(uint8_t biasedExp) {
    uint32_t bits = static_cast<uint32_t>(biasedExp) << 23u;
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    return BitsToFloat(bits);
#endif
}

PBRT_HD uint8_t ComputeAxisQuantExponent(float pMin, float pMax) {
    float extent = pMax - pMin;
    if (!(extent > 0.0f)) return 0u;
    if (!isfinite(extent)) return 254u;
    int exp = static_cast<int>(ceilf(log2f(extent * (1.0f / 255.0f))));
    if (exp < -126) exp = -126;
    if (exp > 127) exp = 127;
    while (exp < 127) {
        float scale = DecodeCWBVHQuantScale(static_cast<uint8_t>(exp + 127));
        if (pMin + 255.0f * scale >= pMax) break;
        ++exp;
    }
    return static_cast<uint8_t>(exp + 127);
}

PBRT_HD void QuantizeChildBounds(float parentMin, uint8_t biasedExp, float childMin, float childMax,
                                 uint8_t& qloOut, uint8_t& qhiOut) {
    if (biasedExp == 0u) {
        qloOut = 0u;
        qhiOut = 0u;
        return;
    }
    float scale = DecodeCWBVHQuantScale(biasedExp);
    float invScale = 1.0f / scale;
    int qlo = static_cast<int>(Clamp(floorf((childMin - parentMin) * invScale), 0.0f, 255.0f));
    int qhi = static_cast<int>(Clamp(ceilf((childMax - parentMin) * invScale), 0.0f, 255.0f));
    while (qlo > 0 && parentMin + static_cast<float>(qlo) * scale > childMin) {
        --qlo;
    }
    while (qhi < 255 && parentMin + static_cast<float>(qhi) * scale < childMax) {
        ++qhi;
    }
    qloOut = static_cast<uint8_t>(qlo);
    qhiOut = static_cast<uint8_t>(qhi);
}

PBRT_HD void SetCWBVHNodeHeaderBounds(CWBVHNode& node, const Point3f& pMin, const Point3f& pMax) {
    node.pMin[0] = pMin.x;
    node.pMin[1] = pMin.y;
    node.pMin[2] = pMin.z;
    node.e[0] = ComputeAxisQuantExponent(pMin.x, pMax.x);
    node.e[1] = ComputeAxisQuantExponent(pMin.y, pMax.y);
    node.e[2] = ComputeAxisQuantExponent(pMin.z, pMax.z);
}

PBRT_HD void SetCWBVHNodeHeaderBounds(CWBVHNode& node, const Bounds3f& bounds) {
    SetCWBVHNodeHeaderBounds(node, bounds.pMin, bounds.pMax);
}

PBRT_HD void QuantizeCWBVHSlotBounds(CWBVHNode& node, int s, const Point3f& cMin,
                                     const Point3f& cMax) {
    QuantizeChildBounds(node.pMin[0], node.e[0], cMin.x, cMax.x, node.qloX[s], node.qhiX[s]);
    QuantizeChildBounds(node.pMin[1], node.e[1], cMin.y, cMax.y, node.qloY[s], node.qhiY[s]);
    QuantizeChildBounds(node.pMin[2], node.e[2], cMin.z, cMax.z, node.qloZ[s], node.qhiZ[s]);
}

PBRT_HD void QuantizeCWBVHSlotBounds(CWBVHNode& node, int s, const Bounds3f& cb) {
    QuantizeCWBVHSlotBounds(node, s, cb.pMin, cb.pMax);
}

enum TriGeomFlags : uint32_t {
    kTriFlagNone = 0u,
    kTriFlagAlphaMask = 1u << 0,
};

// Hot intersection triangle geometry (48 bytes = 3 x float4)
struct alignas(16) TriGeom {
    Point3f v0;
    uint32_t origTriIdx;
    Point3f v1;
    uint32_t flags; // TriGeomFlags
    Point3f v2;
    uint32_t pad2 = 0u;
};
static_assert(sizeof(TriGeom) == 48, "TriGeom must be 48 bytes");
static_assert(alignof(TriGeom) == 16, "TriGeom must be 16-byte aligned");

// Cold triangle shading data loaded only on hit (96 bytes = 6 x float4)
struct alignas(16) TriShading {
    Normal3f n0;
    uint32_t matId;
    Normal3f n1;
    int32_t lightId; // -1 if not emissive
    Normal3f n2;
    uint32_t objectId;
    Normal3f geomNormal;
    uint32_t pad1 = 0u;
    Vec2f uv0;
    Vec2f uv1;
    Vec2f uv2;
    Vec2f uvPad = Vec2f(0.0f, 0.0f);
};
static_assert(sizeof(TriShading) == 96, "TriShading must be 96 bytes");
static_assert(alignof(TriShading) == 16, "TriShading must be 16-byte aligned");

// Optional per-triangle extended vertex attributes (96 bytes = 6 x float4)
// Allocated and uploaded only when a scene uses MikkTSpace tangents, UV1, or vertex colors.
enum TriExtraFlags : uint32_t {
    kTriExtraNone = 0u,
    kTriExtraTangents = 1u << 0,
    kTriExtraUv1 = 1u << 1,
    kTriExtraVcol = 1u << 2,
};

struct alignas(16) TriVertexExtra {
    Vec4f tangent0; // xyz = tangent, w = bitangent sign (+1 / -1)
    Vec4f tangent1;
    Vec4f tangent2;
    Vec2f uv1_0;
    Vec2f uv1_1;
    Vec2f uv1_2;
    uint32_t vcol0; // RGBA8 packed vertex color (default 0xFFFFFFFFu = white)
    uint32_t vcol1;
    uint32_t vcol2;
    uint32_t extraFlags; // TriExtraFlags
    Vec2f extraPad = Vec2f(0.0f, 0.0f);
};
static_assert(sizeof(TriVertexExtra) == 96, "TriVertexExtra must be 96 bytes");
static_assert(alignof(TriVertexExtra) == 16, "TriVertexExtra must be 16-byte aligned");

enum RayVisibilityMask : uint8_t {
    kVisCamera = 1u << 0u,
    kVisDiffuse = 1u << 1u,
    kVisGlossy = 1u << 2u,
    kVisTransmission = 1u << 3u,
    kVisShadow = 1u << 4u,
    kVisVolume = 1u << 5u,
    kVisSss = 1u << 6u,
    kVisAll = 0xFFu,
};

enum InstanceFlags : uint32_t {
    kInstFlagNone = 0u,
    kInstFlagFlipWinding = 1u << 0u,
    kInstFlagHasMatOverride = 1u << 1u,
    kInstFlagForceAlphaTest = 1u << 2u,
    kInstFlagHasVisMask = 1u << 3u,
    kInstFlagStaticMesh = 1u << 4u,
};

inline constexpr uint32_t kInstVisMaskShift = 8u;
inline constexpr uint32_t kInvalidIndex = 0xFFFFFFFFu;
inline constexpr uint32_t kNoMaterialOverride = kInvalidIndex;
inline constexpr uint32_t kInstLightSuppressed = kInvalidIndex;
inline constexpr uint32_t kInstLightAllTrisFlag = 0x80000000u;

// Canonical registry of special sentinel instIdx values shared by OptiX and CWBVH8
inline constexpr uint32_t kHitInstSphere = 0xFFFFFFFEu;
inline constexpr uint32_t kHitInstCurve = 0xFFFFFFFDu;
inline constexpr uint32_t kHitInstMediumAnalytic = 0xFFFFFFFCu;
inline constexpr uint32_t kHitInstMediumExtraPrim = 0xFFFFFFFBu;
inline constexpr uint32_t kHitInstCurveCustom = 0xFFFFFFFAu;
inline constexpr uint32_t kHitInstAnalytic = 0xFFFFFFF9u;
static_assert(kHitInstAnalytic < kHitInstCurveCustom &&
                  kHitInstCurveCustom < kHitInstMediumExtraPrim &&
                  kHitInstMediumExtraPrim < kHitInstMediumAnalytic &&
                  kHitInstMediumAnalytic < kHitInstCurve && kHitInstCurve < kHitInstSphere &&
                  kHitInstSphere < kInvalidIndex,
              "Sentinel instIdx values must be strictly ordered and non-overlapping");

PBRT_HD uint8_t GetInstanceVisMask(uint32_t flags) {
    return ((flags & kInstFlagHasVisMask) != 0u)
               ? static_cast<uint8_t>((flags >> kInstVisMaskShift) & 0xFFu)
               : static_cast<uint8_t>(kVisAll);
}

PBRT_HD uint32_t PackInstanceVisMask(uint8_t mask) {
    return kInstFlagHasVisMask | (static_cast<uint32_t>(mask) << kInstVisMaskShift);
}

struct alignas(16) GpuInstanceExtResources {
    const uint32_t* matOverrides;
    const uint32_t* objectIdOverrides;
    uint32_t count;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
    uint32_t pad2 = 0u;
};
static_assert(sizeof(GpuInstanceExtResources) == 32, "GpuInstanceExtResources must be 32 bytes");
static_assert(alignof(GpuInstanceExtResources) == 16,
              "GpuInstanceExtResources must be 16-byte aligned");

PBRT_HD uint32_t ResolveInstanceMatId(uint32_t baseMatId, uint32_t canonicalInstId,
                                      const GpuInstanceExtResources* instExtRes) {
    if (instExtRes != nullptr && instExtRes->matOverrides != nullptr &&
        canonicalInstId < instExtRes->count) {
        uint32_t ov = instExtRes->matOverrides[canonicalInstId];
        if (ov != kNoMaterialOverride) return ov;
    }
    return baseMatId;
}

PBRT_HD uint32_t ResolveInstanceObjectId(const TriShading& ts, uint32_t canonicalInstId,
                                         const GpuInstanceExtResources* instExtRes) {
    if (canonicalInstId != 0xFFFFFFFFu) {
        if (instExtRes != nullptr && instExtRes->objectIdOverrides != nullptr &&
            canonicalInstId < instExtRes->count) {
            uint32_t ov = instExtRes->objectIdOverrides[canonicalInstId];
            if (ov != 0xFFFFFFFFu) return ov;
        }
        return canonicalInstId + 1u;
    }
    return (ts.objectId != 0u) ? ts.objectId : (ts.matId + 1u);
}

// Two-level TLAS instance record (112 bytes = 7 x float4)
struct alignas(16) GpuInstance {
    float worldToObj[12]; // Row-major 3x4 affine inverse transform
    float objToWorld[12]; // Row-major 3x4 affine forward transform
    uint32_t blasNodeOffset;
    uint32_t blasTriOffset;
    uint32_t flags;
    uint32_t instanceId;
};
static_assert(sizeof(GpuInstance) == 112, "GpuInstance must be 112 bytes");
static_assert(alignof(GpuInstance) == 16, "GpuInstance must be 16-byte aligned");

struct alignas(16) TriGeomMotion {
    Vec3f dv0;
    uint32_t pad0 = 0u;
    Vec3f dv1;
    uint32_t pad1 = 0u;
    Vec3f dv2;
    uint32_t pad2 = 0u;
};
static_assert(sizeof(TriGeomMotion) == 48, "TriGeomMotion must be 48 bytes");
static_assert(alignof(TriGeomMotion) == 16, "TriGeomMotion must be 16-byte aligned");

struct alignas(16) TriNormalMotion {
    Normal3f dn0;
    uint32_t pad0 = 0u;
    Normal3f dn1;
    uint32_t pad1 = 0u;
    Normal3f dn2;
    uint32_t pad2 = 0u;
};
static_assert(sizeof(TriNormalMotion) == 48, "TriNormalMotion must be 48 bytes");
static_assert(alignof(TriNormalMotion) == 16, "TriNormalMotion must be 16-byte aligned");

struct alignas(8) GpuMotionKeyRange {
    uint32_t offset;
    uint32_t count;
};
static_assert(sizeof(GpuMotionKeyRange) == 8, "GpuMotionKeyRange must be 8 bytes");
static_assert(alignof(GpuMotionKeyRange) == 8, "GpuMotionKeyRange must be 8-byte aligned");

enum class TriMotionMode : uint32_t {
    kNone = 0u,
    kTwoKeyDelta = 1u,
    kMultiKeyTable = 2u,
};

struct alignas(16) GpuMotionResources {
    const GpuDecomposedTransform* instKeys;
    const GpuMotionKeyRange* instKeyRanges;
    const Point3f* triKeyVerts;
    const Normal3f* triKeyNormals;
    const TriNormalMotion* triNormalMotion;
    uint32_t instCount;
    uint32_t triCount;
    uint32_t triKeyCount;
    float timeStart;
    float timeEnd;
    uint32_t temporalBinCount;
    uint32_t temporalRootNodes[8];
    uint32_t hasBlasTriMotion;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
    uint32_t pad2 = 0u;

    PBRT_HD TriMotionMode GetTriMotionMode() const {
        if (triKeyCount > 2u && triKeyVerts != nullptr) return TriMotionMode::kMultiKeyTable;
        if (triKeyCount == 2u) return TriMotionMode::kTwoKeyDelta;
        return TriMotionMode::kNone;
    }

    PBRT_HD size_t TriKeyCornerIndex(uint32_t keyIdx, uint32_t origTriIdx, uint32_t corner) const {
        return (static_cast<size_t>(keyIdx) * static_cast<size_t>(triCount) +
                static_cast<size_t>(origTriIdx)) *
                   3u +
               static_cast<size_t>(corner);
    }
};
static_assert(sizeof(GpuMotionResources) == 112, "GpuMotionResources must be 112 bytes");
static_assert(alignof(GpuMotionResources) == 16, "GpuMotionResources must be 16-byte aligned");

PBRT_HD void MultiplyAffine3x4(const float a[12], const float b[12], float out[12]) {
    for (int r = 0; r < 3; ++r) {
        const int rOff = r * 4;
        for (int c = 0; c < 3; ++c) {
            out[rOff + c] =
                a[rOff + 0] * b[0 + c] + a[rOff + 1] * b[4 + c] + a[rOff + 2] * b[8 + c];
        }
        out[rOff + 3] = a[rOff + 0] * b[3] + a[rOff + 1] * b[7] + a[rOff + 2] * b[11] + a[rOff + 3];
    }
}

PBRT_HD bool IsIdentityAffine3x4(const float m[12], float eps = 1e-6f) {
    for (int i = 0; i < 12; ++i) {
        float expected = (i == 0 || i == 5 || i == 10) ? 1.0f : 0.0f;
        if (fabsf(m[i] - expected) > eps) {
            return false;
        }
    }
    return true;
}

PBRT_HD float Determinant3x3Affine3x4(const float m[12]) {
    return m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) +
           m[2] * (m[4] * m[9] - m[5] * m[8]);
}

PBRT_HD_NOINLINE void InvertAffine3x4(const float m[12], float inv[12]) {
    float c00 = m[5] * m[10] - m[6] * m[9];
    float c01 = m[6] * m[8] - m[4] * m[10];
    float c02 = m[4] * m[9] - m[5] * m[8];
    float det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if (fabsf(det) < 1e-18f) {
        for (int i = 0; i < 12; ++i) {
            inv[i] = (i == 0 || i == 5 || i == 10) ? 1.0f : 0.0f;
        }
        return;
    }
    float invDet = 1.0f / det;
    inv[0] = c00 * invDet;
    inv[1] = (m[2] * m[9] - m[1] * m[10]) * invDet;
    inv[2] = (m[1] * m[6] - m[2] * m[5]) * invDet;
    inv[4] = c01 * invDet;
    inv[5] = (m[0] * m[10] - m[2] * m[8]) * invDet;
    inv[6] = (m[2] * m[4] - m[0] * m[6]) * invDet;
    inv[8] = c02 * invDet;
    inv[9] = (m[1] * m[8] - m[0] * m[9]) * invDet;
    inv[10] = (m[0] * m[5] - m[1] * m[4]) * invDet;

    inv[3] = -(inv[0] * m[3] + inv[1] * m[7] + inv[2] * m[11]);
    inv[7] = -(inv[4] * m[3] + inv[5] * m[7] + inv[6] * m[11]);
    inv[11] = -(inv[8] * m[3] + inv[9] * m[7] + inv[10] * m[11]);
}

PBRT_HD Point3f TransformPoint3x4(const float m[12], const Point3f& p) {
    return {m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3],
            m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
            m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]};
}

PBRT_HD Vec3f TransformVector3x4(const float m[12], const Vec3f& v) {
    return {m[0] * v.x + m[1] * v.y + m[2] * v.z, //
            m[4] * v.x + m[5] * v.y + m[6] * v.z, //
            m[8] * v.x + m[9] * v.y + m[10] * v.z};
}

PBRT_HD Normal3f TransformNormalInvT3x4(const float invM[12], const Normal3f& n) {
    Normal3f r(invM[0] * n.x + invM[4] * n.y + invM[8] * n.z,
               invM[1] * n.x + invM[5] * n.y + invM[9] * n.z,
               invM[2] * n.x + invM[6] * n.y + invM[10] * n.z);
    float len2 = LengthSquared(r);
    return (len2 > 1e-18f) ? (r / sqrtf(len2)) : n;
}

PBRT_HD Vec3f TransformPointError3x4(const float m[12], const Point3f& pObj, const Vec3f& pErrObj) {
    float g3 = Gamma(3);
    float g3p1 = g3 + 1.0f;
    float xAbsSum =
        fabsf(m[0] * pObj.x) + fabsf(m[1] * pObj.y) + fabsf(m[2] * pObj.z) + fabsf(m[3]);
    float yAbsSum =
        fabsf(m[4] * pObj.x) + fabsf(m[5] * pObj.y) + fabsf(m[6] * pObj.z) + fabsf(m[7]);
    float zAbsSum =
        fabsf(m[8] * pObj.x) + fabsf(m[9] * pObj.y) + fabsf(m[10] * pObj.z) + fabsf(m[11]);
    float ex =
        g3p1 * (fabsf(m[0]) * pErrObj.x + fabsf(m[1]) * pErrObj.y + fabsf(m[2]) * pErrObj.z) +
        g3 * xAbsSum;
    float ey =
        g3p1 * (fabsf(m[4]) * pErrObj.x + fabsf(m[5]) * pErrObj.y + fabsf(m[6]) * pErrObj.z) +
        g3 * yAbsSum;
    float ez =
        g3p1 * (fabsf(m[8]) * pErrObj.x + fabsf(m[9]) * pErrObj.y + fabsf(m[10]) * pErrObj.z) +
        g3 * zAbsSum;
    return {ex, ey, ez};
}

PBRT_HD uint32_t SelectTemporalRoot(const GpuMotionResources* motionRes, float rayTime) {
    if (motionRes == nullptr || motionRes->temporalBinCount <= 1u) return 0u;
    float span = fmaxf(1e-8f, motionRes->timeEnd - motionRes->timeStart);
    float u = Clamp((rayTime - motionRes->timeStart) / span, 0.0f, 1.0f);
    uint32_t bin = static_cast<uint32_t>(u * static_cast<float>(motionRes->temporalBinCount));
    if (bin >= motionRes->temporalBinCount) bin = motionRes->temporalBinCount - 1u;
    return motionRes->temporalRootNodes[bin];
}

struct TriVerts {
    Point3f v0;
    Point3f v1;
    Point3f v2;
};

struct TriNormals {
    Normal3f n0;
    Normal3f n1;
    Normal3f n2;
    Normal3f ng;
};

struct TransformedRayPair {
    Point3f o;
    Vec3f d;
};

struct MotionTriHit {
    TriVerts verts;
    Normal3f ns;
    Normal3f ng;
};

struct MotionTriGeomNormals {
    TriVerts verts;
    TriNormals normals;
};

struct TriMotionKeyLerp {
    float uNorm = 0.0f;
    uint32_t k0 = 0u;
    uint32_t k1 = 0u;
    float frac = 0.0f;
    bool hasKeyTable = false;
};

PBRT_HD bool TriMotionHasVertexDeform(const GpuMotionResources* motionRes) {
    return motionRes != nullptr && (motionRes->GetTriMotionMode() != TriMotionMode::kNone ||
                                    motionRes->hasBlasTriMotion != 0u);
}

PBRT_HD TriMotionKeyLerp ComputeTriMotionKeyLerp(const GpuMotionResources* __restrict__ motionRes,
                                                 float rayTime) {
    TriMotionKeyLerp kl{};
    float span = fmaxf(1e-8f, motionRes->timeEnd - motionRes->timeStart);
    kl.uNorm = Clamp((rayTime - motionRes->timeStart) / span, 0.0f, 1.0f);
    if (motionRes->GetTriMotionMode() != TriMotionMode::kNone && motionRes->triKeyCount >= 2u) {
        float uScaled = kl.uNorm * static_cast<float>(motionRes->triKeyCount - 1u);
        uint32_t k0 = static_cast<uint32_t>(uScaled);
        if (k0 >= motionRes->triKeyCount - 1u) k0 = motionRes->triKeyCount - 2u;
        kl.k0 = k0;
        kl.k1 = k0 + 1u;
        kl.frac = Clamp(uScaled - static_cast<float>(k0), 0.0f, 1.0f);
        kl.hasKeyTable = true;
    }
    return kl;
}

PBRT_HD TriVerts EvalMotionTriVertsWithKeyInline(const TriGeom& tg,
                                                 const TriGeomMotion* __restrict__ triMotion,
                                                 const GpuMotionResources* __restrict__ motionRes,
                                                 uint32_t tIdx, const TriMotionKeyLerp& kl) {
    TriVerts out{tg.v0, tg.v1, tg.v2};
    if (kl.hasKeyTable && motionRes->triKeyVerts != nullptr &&
        tg.origTriIdx < motionRes->triCount) {
        out.v0 = Lerp(
            kl.frac, motionRes->triKeyVerts[motionRes->TriKeyCornerIndex(kl.k0, tg.origTriIdx, 0u)],
            motionRes->triKeyVerts[motionRes->TriKeyCornerIndex(kl.k1, tg.origTriIdx, 0u)]);
        out.v1 = Lerp(
            kl.frac, motionRes->triKeyVerts[motionRes->TriKeyCornerIndex(kl.k0, tg.origTriIdx, 1u)],
            motionRes->triKeyVerts[motionRes->TriKeyCornerIndex(kl.k1, tg.origTriIdx, 1u)]);
        out.v2 = Lerp(
            kl.frac, motionRes->triKeyVerts[motionRes->TriKeyCornerIndex(kl.k0, tg.origTriIdx, 2u)],
            motionRes->triKeyVerts[motionRes->TriKeyCornerIndex(kl.k1, tg.origTriIdx, 2u)]);
    } else if (triMotion != nullptr && kl.uNorm > 0.0f) {
        const TriGeomMotion& tm = triMotion[tIdx];
        out.v0 += tm.dv0 * kl.uNorm;
        out.v1 += tm.dv1 * kl.uNorm;
        out.v2 += tm.dv2 * kl.uNorm;
    }
    return out;
}

PBRT_HD TriVerts EvalMotionTriVertsInline(const TriGeom* __restrict__ triGeom,
                                          const TriGeomMotion* __restrict__ triMotion,
                                          const GpuMotionResources* __restrict__ motionRes,
                                          uint32_t tIdx, float rayTime) {
    const TriGeom tg = triGeom[tIdx];
    if (motionRes == nullptr) return TriVerts{tg.v0, tg.v1, tg.v2};
    TriMotionKeyLerp kl = ComputeTriMotionKeyLerp(motionRes, rayTime);
    return EvalMotionTriVertsWithKeyInline(tg, triMotion, motionRes, tIdx, kl);
}

PBRT_HD_NOINLINE TriVerts EvalMotionTriVerts(const TriGeom* __restrict__ triGeom,
                                             const TriGeomMotion* __restrict__ triMotion,
                                             const GpuMotionResources* __restrict__ motionRes,
                                             uint32_t tIdx, float rayTime) {
    return EvalMotionTriVertsInline(triGeom, triMotion, motionRes, tIdx, rayTime);
}

PBRT_HD TriNormals EvalMotionTriNormalsWithVertsInline(
    const TriGeom& tg0, const TriShading& ts, const GpuMotionResources* __restrict__ motionRes,
    uint32_t tIdx, const TriMotionKeyLerp& kl, const TriVerts& def) {
    TriNormals out{ts.n0, ts.n1, ts.n2, ts.geomNormal};
    if (kl.hasKeyTable && motionRes->triKeyNormals != nullptr &&
        tg0.origTriIdx < motionRes->triCount) {
        Normal3f a0 =
            Lerp(kl.frac,
                 motionRes->triKeyNormals[motionRes->TriKeyCornerIndex(kl.k0, tg0.origTriIdx, 0u)],
                 motionRes->triKeyNormals[motionRes->TriKeyCornerIndex(kl.k1, tg0.origTriIdx, 0u)]);
        Normal3f a1 =
            Lerp(kl.frac,
                 motionRes->triKeyNormals[motionRes->TriKeyCornerIndex(kl.k0, tg0.origTriIdx, 1u)],
                 motionRes->triKeyNormals[motionRes->TriKeyCornerIndex(kl.k1, tg0.origTriIdx, 1u)]);
        Normal3f a2 =
            Lerp(kl.frac,
                 motionRes->triKeyNormals[motionRes->TriKeyCornerIndex(kl.k0, tg0.origTriIdx, 2u)],
                 motionRes->triKeyNormals[motionRes->TriKeyCornerIndex(kl.k1, tg0.origTriIdx, 2u)]);
        if (LengthSquared(a0) > 1e-12f) out.n0 = Normalize(a0);
        if (LengthSquared(a1) > 1e-12f) out.n1 = Normalize(a1);
        if (LengthSquared(a2) > 1e-12f) out.n2 = Normalize(a2);
    } else if (motionRes->triNormalMotion != nullptr && kl.uNorm > 0.0f) {
        const TriNormalMotion& tnm = motionRes->triNormalMotion[tIdx];
        Normal3f a0 = ts.n0 + tnm.dn0 * kl.uNorm;
        Normal3f a1 = ts.n1 + tnm.dn1 * kl.uNorm;
        Normal3f a2 = ts.n2 + tnm.dn2 * kl.uNorm;
        if (LengthSquared(a0) > 1e-12f) out.n0 = Normalize(a0);
        if (LengthSquared(a1) > 1e-12f) out.n1 = Normalize(a1);
        if (LengthSquared(a2) > 1e-12f) out.n2 = Normalize(a2);
    }
    Vec3f d0 = def.v0 - tg0.v0;
    Vec3f d1 = def.v1 - tg0.v1;
    Vec3f d2 = def.v2 - tg0.v2;
    if (LengthSquared(d0) + LengthSquared(d1) + LengthSquared(d2) > 1e-12f) {
        Vec3f gnDef = Cross(def.v1 - def.v0, def.v2 - def.v0);
        float gnLen2 = LengthSquared(gnDef);
        if (gnLen2 > 1e-14f) {
            Vec3f gnOrig = Cross(tg0.v1 - tg0.v0, tg0.v2 - tg0.v0);
            float flipSign = (Dot(gnOrig, ts.geomNormal) < 0.0f) ? -1.0f : 1.0f;
            out.ng = Normal3f((gnDef / sqrtf(gnLen2)) * flipSign);
        }
    }
    return out;
}

PBRT_HD_NOINLINE MotionTriHit EvalMotionTriHit(const TriGeom* __restrict__ triGeom,
                                               const TriShading* __restrict__ triShading,
                                               const TriGeomMotion* __restrict__ triMotion,
                                               const GpuMotionResources* __restrict__ motionRes,
                                               uint32_t tIdx, float b1, float b2, float rayTime) {
    const TriGeom tg0 = triGeom[tIdx];
    const TriShading ts = triShading[tIdx];
    float b0 = 1.0f - b1 - b2;
    if (motionRes == nullptr) {
        return {{tg0.v0, tg0.v1, tg0.v2},
                Normalize(b0 * ts.n0 + b1 * ts.n1 + b2 * ts.n2),
                ts.geomNormal};
    }
    TriMotionKeyLerp kl = ComputeTriMotionKeyLerp(motionRes, rayTime);
    TriVerts def = EvalMotionTriVertsWithKeyInline(tg0, triMotion, motionRes, tIdx, kl);
    TriNormals mn = EvalMotionTriNormalsWithVertsInline(tg0, ts, motionRes, tIdx, kl, def);
    return {def, Normalize(b0 * mn.n0 + b1 * mn.n1 + b2 * mn.n2), mn.ng};
}

PBRT_HD_NOINLINE MotionTriGeomNormals EvalMotionTriGeomNormals(
    const TriGeom* __restrict__ triGeom, const TriShading* __restrict__ triShading,
    const TriGeomMotion* __restrict__ triMotion, const GpuMotionResources* __restrict__ motionRes,
    uint32_t tIdx, float rayTime) {
    const TriGeom tg0 = triGeom[tIdx];
    const TriShading ts = triShading[tIdx];
    if (motionRes == nullptr) {
        return {{tg0.v0, tg0.v1, tg0.v2}, {ts.n0, ts.n1, ts.n2, ts.geomNormal}};
    }
    TriMotionKeyLerp kl = ComputeTriMotionKeyLerp(motionRes, rayTime);
    TriVerts def = EvalMotionTriVertsWithKeyInline(tg0, triMotion, motionRes, tIdx, kl);
    TriNormals mn = EvalMotionTriNormalsWithVertsInline(tg0, ts, motionRes, tIdx, kl, def);
    return {def, mn};
}

PBRT_HD bool InstanceHasMotionKeys(const GpuMotionResources* motionRes, uint32_t canonicalInstId) {
    return motionRes != nullptr && motionRes->instKeys != nullptr &&
           motionRes->instKeyRanges != nullptr && canonicalInstId < motionRes->instCount &&
           motionRes->instKeyRanges[canonicalInstId].count >= 2u;
}

PBRT_HD_NOINLINE TransformedRayPair TransformRayToMotionInstanceObj(
    const GpuMotionResources* __restrict__ motionRes, uint32_t canonicalInstId, float rayTime,
    Point3f worldO, Vec3f worldD) {
    GpuMotionKeyRange range = motionRes->instKeyRanges[canonicalInstId];
    float o2w[12];
    float w2o[12];
    EvaluateTransformKeysAtTime(motionRes->instKeys + range.offset, range.count, rayTime, o2w);
    InvertAffine3x4(o2w, w2o);
    return {TransformPoint3x4(w2o, worldO), TransformVector3x4(w2o, worldD)};
}

PBRT_HD_NOINLINE void EvalInstanceMotionMats(const GpuMotionResources* __restrict__ motionRes,
                                             uint32_t canonicalInstId, float rayTime, float o2w[12],
                                             float w2o[12]) {
    GpuMotionKeyRange range = motionRes->instKeyRanges[canonicalInstId];
    EvaluateTransformKeysAtTime(motionRes->instKeys + range.offset, range.count, rayTime, o2w);
    InvertAffine3x4(o2w, w2o);
}

PBRT_HD uint32_t CanonicalInstanceId(const GpuInstance& inst) {
    return ((inst.flags & kInstFlagStaticMesh) != 0u) ? kInvalidIndex : inst.instanceId;
}

PBRT_HD bool LoadInstanceMats(const GpuInstance& inst, const GpuMotionResources* motionRes,
                              float rayTime, float o2w[12], float w2o[12],
                              uint32_t* outCanonicalInstId = nullptr) {
    const uint32_t cid = CanonicalInstanceId(inst);
    if (outCanonicalInstId != nullptr) *outCanonicalInstId = cid;
    if (InstanceHasMotionKeys(motionRes, cid)) {
        EvalInstanceMotionMats(motionRes, cid, rayTime, o2w, w2o);
        return true;
    }
    for (int k = 0; k < 12; ++k) {
        o2w[k] = inst.objToWorld[k];
        w2o[k] = inst.worldToObj[k];
    }
    return false;
}

struct RayHit {
    float t = kInfinity;
    float u = 0.0f;
    float v = 0.0f;
    uint32_t triIdx = 0xFFFFFFFFu;
    uint32_t instIdx = 0xFFFFFFFFu;
    Vec3f pError;
    bool hit = false;
};

inline constexpr uint32_t kSpecPrimSphereFlag = 1u << 31u;
inline constexpr uint32_t kSpecPrimIdxMask = 0x7FFFFFFFu;

// Area-importance-sampled specular primitive descriptor for SMS caustics (16 bytes)
struct alignas(16) GpuSpecularPrim {
    uint32_t primIdx; // Bit 31: analytic sphere flag; bits 0..30: triangle or sphere index
    uint32_t instIdx; // 0xFFFFFFFFu if flat/world space, else TLAS instance index
    float areaCdf;
    float pmf;
};
static_assert(sizeof(GpuSpecularPrim) == 16, "GpuSpecularPrim must be 16 bytes");
static_assert(alignof(GpuSpecularPrim) == 16, "GpuSpecularPrim must be 16-byte aligned");

} // namespace pbrt
