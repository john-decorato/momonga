#pragma once

#include "core/math.cuh"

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

enum TriGeomFlags : uint32_t {
    kTriFlagNone = 0u,
    kTriFlagAlphaMask = 1u << 0,
};

// Hot intersection triangle geometry (48 bytes = 3 x float4)
struct alignas(16) TriGeom {
    Vec3f v0;
    uint32_t origTriIdx; // gpu-lint: allow-host-only
    Vec3f v1;
    uint32_t flags; // TriGeomFlags
    Vec3f v2;
    uint32_t pad2;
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
    Vec3f geomNormal;
    uint32_t pad1;
    Vec2f uv0;
    Vec2f uv1;
    Vec2f uv2;
    Vec2f uvPad;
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
    Vec2f extraPad;
};
static_assert(sizeof(TriVertexExtra) == 96, "TriVertexExtra must be 96 bytes");
static_assert(alignof(TriVertexExtra) == 16, "TriVertexExtra must be 16-byte aligned");

enum InstanceFlags : uint32_t {
    kInstFlagNone = 0u,
    kInstFlagFlipWinding = 1u << 0,
};

// Two-level TLAS instance record (112 bytes = 7 x float4)
struct alignas(16) GpuInstance {
    float worldToObj[12]; // Row-major 3x4 affine inverse transform
    float objToWorld[12]; // Row-major 3x4 affine forward transform
    uint32_t blasNodeOffset;
    uint32_t blasTriOffset;
    uint32_t flags;
    uint32_t instanceId; // gpu-lint: allow-host-only
};
static_assert(sizeof(GpuInstance) == 112, "GpuInstance must be 112 bytes");
static_assert(alignof(GpuInstance) == 16, "GpuInstance must be 16-byte aligned");

struct alignas(16) GpuInstanceMotion {
    float worldToObjEnd[12];
    float objToWorldEnd[12];
};
static_assert(sizeof(GpuInstanceMotion) == 96, "GpuInstanceMotion must be 96 bytes");
static_assert(alignof(GpuInstanceMotion) == 16, "GpuInstanceMotion must be 16-byte aligned");

struct alignas(16) TriGeomMotion {
    Vec3f dv0;
    uint32_t pad0;
    Vec3f dv1;
    uint32_t pad1;
    Vec3f dv2;
    uint32_t pad2;
};
static_assert(sizeof(TriGeomMotion) == 48, "TriGeomMotion must be 48 bytes");
static_assert(alignof(TriGeomMotion) == 16, "TriGeomMotion must be 16-byte aligned");

PBRT_HD void LerpMatrix3x4(const float a[12], const float b[12], float t, float out[12]) {
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int i = 0; i < 12; ++i) {
        out[i] = a[i] + (b[i] - a[i]) * t;
    }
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
    Vec3f r(invM[0] * n.x + invM[4] * n.y + invM[8] * n.z,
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
