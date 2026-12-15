#pragma once

#include "core/math.cuh"

#include <cstddef>
#include <cstdint>

namespace pbrt {

inline constexpr uint32_t kTexMetaFlagToksvig = 1u << 0u;
inline constexpr uint32_t kTexMetaFlagSignedNormal = 1u << 1u;

struct alignas(16) GpuTexMeta {
    int32_t udimSetIdx = -1;
    uint32_t flags = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
};
static_assert(sizeof(GpuTexMeta) == 16u && alignof(GpuTexMeta) == 16u,
              "GpuTexMeta must be 16 bytes and 16-byte aligned");

struct alignas(16) GpuUdimSet {
    int32_t uMin = 0;
    int32_t vMin = 0;
    uint32_t uCount = 0u;
    uint32_t vCount = 0u;
    uint32_t tileOffset = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
    uint32_t pad2 = 0u;
};
static_assert(sizeof(GpuUdimSet) == 32u && alignof(GpuUdimSet) == 16u,
              "GpuUdimSet must be 32 bytes and 16-byte aligned");

struct alignas(16) GpuTextureExtResources {
    const GpuTexMeta* texMeta = nullptr;
    const GpuUdimSet* udimSets = nullptr;
    const int32_t* udimTileTexIds = nullptr;
    uint32_t texMetaCount = 0u;
    uint32_t udimSetCount = 0u;
    uint32_t udimTileCount = 0u;
    uint32_t hasUdim = 0u;
    uint32_t hasToksvig = 0u;
    uint32_t pad0 = 0u;
};
static_assert(sizeof(GpuTextureExtResources) == 48u && alignof(GpuTextureExtResources) == 16u,
              "GpuTextureExtResources must be 48 bytes and 16-byte aligned");

PBRT_HD bool ResolveUdimGridCoords(int32_t uMin, int32_t vMin, uint32_t uCount, uint32_t vCount,
                                   float u, float v, uint32_t* outLocalIdx, float* outLocalU,
                                   float* outLocalV) {
    if (!isfinite(u) || !isfinite(v) || uCount == 0u || vCount == 0u) {
        return false;
    }
    int32_t uTile = static_cast<int32_t>(floorf(u));
    int32_t vTile = static_cast<int32_t>(floorf(v));
    if (uTile == uMin + static_cast<int32_t>(uCount) && u == static_cast<float>(uTile)) {
        --uTile;
    }
    if (vTile == vMin + static_cast<int32_t>(vCount) && v == static_cast<float>(vTile)) {
        --vTile;
    }
    const int32_t du = uTile - uMin;
    const int32_t dv = vTile - vMin;
    if (du < 0 || dv < 0 || static_cast<uint32_t>(du) >= uCount ||
        static_cast<uint32_t>(dv) >= vCount) {
        return false;
    }
    *outLocalIdx = static_cast<uint32_t>(dv) * uCount + static_cast<uint32_t>(du);
    *outLocalU = u - static_cast<float>(uTile);
    *outLocalV = v - static_cast<float>(vTile);
    return true;
}

#if !defined(__CUDA_ARCH__)
struct HostTexture;

Vec4f SampleHostTextureForProc2D(const HostTexture* hostTextures, size_t hostTextureCount,
                                 int32_t texId, Vec2f uv, const Vec4f& fallback,
                                 bool* outSignedNormal = nullptr);
#endif

} // namespace pbrt
