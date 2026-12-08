#pragma once

#include "core/math.cuh"

#include <cstdint>

namespace pbrt {

// Conty Estevez & Kulla (2018) Light BVH Node (64 bytes = 4 x float4)
struct alignas(16) LightBVHNode {
    Bounds3f bounds;      // 24B
    Vec3f axis;           // 12B (mean emission normal)
    float cosThetaO;      // 4B  (bounding cone half-angle cosine)
    float cosThetaE;      // 4B  (emission cone half-angle cosine, 0 for one-sided lambertian)
    float phi;            // 4B  (total radiant flux)
    uint32_t leftOrLight; // 4B  (right child index if internal; light index if leaf)
    uint32_t isLeaf;      // 4B  (0 = internal, 1 = leaf)
    uint32_t pad[2];      // 8B  -> total 64B
};
static_assert(sizeof(LightBVHNode) == 64, "LightBVHNode must be 64 bytes");
static_assert(alignof(LightBVHNode) == 16, "LightBVHNode must be 16-byte aligned");

inline constexpr uint32_t kLightFlagDoubleSided = 0x80000000u;

struct alignas(16) GpuAreaLight {
    Point3f v0;
    float area;
    Point3f v1;
    float power;
    Point3f v2;
    uint32_t trailLen; // bit 31 = kLightFlagDoubleSided, bits [0..30] = tree depth
    Vec3f normal;
    uint32_t bitTrailLo; // Bit path from root, bits [0..31] (LSB = root: 0=left, 1=right)
    Vec3f radiance;
    uint32_t bitTrailHi; // Bit path from root, bits [32..63]
    Vec2f uv0;
    Vec2f uv1;
    Vec2f uv2;
    int32_t emissiveTexId;
    int32_t spdId = -1; // -1 = RGB only, >= 0 = index into DeviceSceneView::spectralCurves

    PBRT_HD uint64_t BitTrail() const {
        return static_cast<uint64_t>(bitTrailLo) | (static_cast<uint64_t>(bitTrailHi) << 32u);
    }
    PBRT_HD void SetBitTrail(uint64_t trail) {
        bitTrailLo = static_cast<uint32_t>(trail & 0xFFFFFFFFull);
        bitTrailHi = static_cast<uint32_t>(trail >> 32u);
    }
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

struct alignas(16) GpuPunctualLight {
    Point3f position;             // 12B (world pos for point/spot/sphere/disk/quad corner)
    uint32_t type;                // 4B (PunctualLightType)
    Vec3f direction;              // 12B (unit world emission direction, local -Z or normal)
    float range;                  // 4B (0 = infinite)
    Vec3f colorIntensity;         // 12B (linear color * intensity or radiance)
    float cosOuter;               // 4B (spot outer cone cos)
    float cosInner;               // 4B (spot inner cone cos)
    uint32_t profileTexIdPlusOne; // 4B (0 = none, else texId + 1 for IES or gobo)
    float radius;                 // 4B (sphere/disk radius)
    uint32_t flags;               // 4B (kPunctualFlag*)
    Vec3f edgeU;                  // 12B (quad U edge vector)
    int32_t spdId = -1;           // 4B (-1 = RGB only, >= 0 = index into spectralCurves)
    Vec3f edgeV;                  // 12B (quad V edge vector)
    float pad1;                   // 4B -> total 96B

    PBRT_HD int32_t ProfileTexId() const {
        return (profileTexIdPlusOne > 0u) ? static_cast<int32_t>(profileTexIdPlusOne - 1u) : -1;
    }
    PBRT_HD void SetProfileTexId(int32_t id) {
        profileTexIdPlusOne = (id >= 0) ? static_cast<uint32_t>(id + 1) : 0u;
    }
};
static_assert(sizeof(GpuPunctualLight) == 96, "GpuPunctualLight must be 96 bytes");
static_assert(alignof(GpuPunctualLight) == 16, "GpuPunctualLight must be 16-byte aligned");

} // namespace pbrt
