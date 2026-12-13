#pragma once

#include "core/math.cuh"

#include <cstdint>

namespace pbrt {

inline constexpr uint32_t kLightNodeHasAnalytic = 1u << 0u;
inline constexpr uint32_t kHitLightAnalyticFlag = 0x80000000u;

// Conty Estevez & Kulla (2018) Light BVH Node (64 bytes = 4 x float4)
struct alignas(16) LightBVHNode {
    Bounds3f bounds;           // 24B
    Vec3f axis;                // 12B (mean emission normal)
    float cosThetaO = 1.0f;    // 4B  (bounding cone half-angle cosine)
    float cosThetaE = 0.0f;    // 4B  (emission cone half-angle cosine)
    float phi = 0.0f;          // 4B  (total radiant flux)
    uint32_t leftOrLight = 0u; // 4B  (right child index if internal; light index if leaf)
    uint32_t isLeaf = 0u; // 4B  (0 = internal, 1 = GpuAreaLight leaf, 2 = finite GpuPunctualLight)
    uint32_t parentIdx = 0xFFFFFFFFu; // 4B  (0xFFFFFFFFu for root)
    uint32_t flags = 0u;              // 4B  (kLightNodeHasAnalytic) -> total 64B
};
static_assert(sizeof(LightBVHNode) == 64, "LightBVHNode must be 64 bytes");
static_assert(alignof(LightBVHNode) == 16, "LightBVHNode must be 16-byte aligned");

inline constexpr uint32_t kLightFlagDoubleSided = 0x80000000u;

struct alignas(16) GpuAreaLight {
    Point3f v0;
    float area = 0.0f;
    Point3f v1;
    float power = 0.0f; // gpu-lint: allow-host-only
    Point3f v2;
    uint32_t trailLen = 0u; // bit 31 = kLightFlagDoubleSided, bits [0..30] = tree depth
    Normal3f normal;
    uint32_t leafNodeIdx = 0xFFFFFFFFu;
    Vec3f radiance;
    int32_t distId = -1; // 2D textured area-light alias distribution index, -1 = uniform
    Vec2f uv0;
    Vec2f uv1;
    Vec2f uv2;
    int32_t emissiveTexId = -1;
    int32_t spdId = -1; // -1 = RGB only, >= 0 = index into DeviceSceneView::spectralCurves

    PBRT_HD uint32_t TrailLen() const { return trailLen & 0x7FFFFFFFu; }
    PBRT_HD bool IsDoubleSided() const { return (trailLen & kLightFlagDoubleSided) != 0u; }
    PBRT_HD void SetTrailLen(uint32_t len) {
        trailLen = (trailLen & kLightFlagDoubleSided) | (len & 0x7FFFFFFFu);
    }
    PBRT_HD void SetDoubleSided(bool ds) {
        if (ds) {
            trailLen |= kLightFlagDoubleSided;
        } else {
            trailLen &= ~kLightFlagDoubleSided;
        }
    }
};
static_assert(sizeof(GpuAreaLight) == 112, "GpuAreaLight must be 112 bytes");
static_assert(alignof(GpuAreaLight) == 16, "GpuAreaLight must be 16-byte aligned");

enum class PunctualLightType : uint32_t {
    kDirectional = 0u,
    kPoint = 1u,
    kSpot = 2u,
    kSphere = 3u,
    kDisk = 4u,
    kQuad = 5u,
};

inline constexpr uint32_t kPunctualFlagGobo = 1u << 0u;
inline constexpr uint32_t kPunctualFlagDoubleSided = 1u << 1u;
inline constexpr uint32_t kPunctualFlagScalarProfile = 1u << 2u;

struct alignas(16) GpuPunctualLight {
    Point3f position;                   // 12B (world pos for point/spot/sphere/disk/quad corner)
    uint32_t type = 0u;                 // 4B  (PunctualLightType)
    Vec3f direction;                    // 12B (unit world emission direction, local -Z or normal)
    float range = 0.0f;                 // 4B  (0 = infinite)
    Vec3f colorIntensity;               // 12B (linear color * intensity or radiance)
    float cosOuter = 0.0f;              // 4B  (spot outer cone cos)
    float cosInner = 0.0f;              // 4B  (spot inner cone cos)
    uint32_t profileTexIdPlusOne = 0u;  // 4B  (0 = none, else texId + 1 for IES or gobo)
    float radius = 0.0f;                // 4B  (sphere/disk radius)
    uint32_t flags = 0u;                // 4B  (kPunctualFlag*)
    Vec3f edgeU;                        // 12B (quad U edge vector)
    int32_t spdId = -1;                 // 4B  (-1 = RGB only, >= 0 = index into spectralCurves)
    Vec3f edgeV;                        // 12B (quad V edge vector)
    uint32_t leafNodeIdx = 0xFFFFFFFFu; // 4B
    int32_t profileDistId = -1;         // 4B
    float goboAspect = 1.0f;            // 4B
    float goboRollRad = 0.0f;           // 4B
    float power = 0.0f;                 // gpu-lint: allow-host-only (4B -> total 112B)

    PBRT_HD int32_t ProfileTexId() const {
        return (profileTexIdPlusOne > 0u) ? static_cast<int32_t>(profileTexIdPlusOne - 1u) : -1;
    }
    PBRT_HD void SetProfileTexId(int32_t id) {
        profileTexIdPlusOne = (id >= 0) ? static_cast<uint32_t>(id + 1) : 0u;
    }
};
static_assert(sizeof(GpuPunctualLight) == 112, "GpuPunctualLight must be 112 bytes");
static_assert(alignof(GpuPunctualLight) == 16, "GpuPunctualLight must be 16-byte aligned");

// Emission normal of an analytic quad light: uses Cross(edgeU, edgeV), aligned with
// light.direction when direction is explicitly provided (e.g. USD RectLight -Z).
PBRT_HD Normal3f QuadLightNormal(const GpuPunctualLight& light) {
    Vec3f c = Cross(light.edgeU, light.edgeV);
    float len2 = LengthSquared(c);
    if (len2 <= 1e-12f) {
        return (LengthSquared(light.direction) > 1e-12f) ? Normal3f(Normalize(light.direction))
                                                         : Normal3f(0.0f, 1.0f, 0.0f);
    }
    Normal3f n = Normal3f(c / sqrtf(len2));
    if (LengthSquared(light.direction) > 1e-12f && Dot(n, light.direction) < 0.0f) {
        n = -n;
    }
    return n;
}

} // namespace pbrt
