#pragma once

#include "accel/bvh_common.cuh"
#include "core/cuda_check.cuh"
#include "core/math.cuh"
#include "materials/material.cuh"
#include "materials/microfacet.cuh"
#include "scene/texture.hpp"

#include <cstdint>
#if !defined(__CUDA_ARCH__)
#include <vector>
#endif

namespace pbrt {

#if defined(__CUDA_ARCH__)
struct UdimSampleCoord {
    int32_t texId = -1;
    float u = 0.0f;
    float v = 0.0f;
};

PBRT_D UdimSampleCoord ResolveUdimTexIdDev(const GpuTextureExtResources* texExtRes, int32_t texId,
                                           float u, float v) {
    if (texExtRes == nullptr || texExtRes->texMeta == nullptr || texExtRes->udimSets == nullptr ||
        texExtRes->udimTileTexIds == nullptr || texId < 0 ||
        static_cast<uint32_t>(texId) >= texExtRes->texMetaCount) {
        return UdimSampleCoord{texId, u, v};
    }
    int32_t setIdx = texExtRes->texMeta[texId].udimSetIdx;
    if (setIdx < 0 || static_cast<uint32_t>(setIdx) >= texExtRes->udimSetCount) {
        return UdimSampleCoord{texId, u, v};
    }
    const GpuUdimSet us = texExtRes->udimSets[setIdx];
    if (!isfinite(u) || !isfinite(v)) {
        return UdimSampleCoord{-1, u, v};
    }
    int32_t uTile = static_cast<int32_t>(floorf(u));
    int32_t vTile = static_cast<int32_t>(floorf(v));
    if (uTile == us.uMin + static_cast<int32_t>(us.uCount) && u == static_cast<float>(uTile)) {
        --uTile;
    }
    if (vTile == us.vMin + static_cast<int32_t>(us.vCount) && v == static_cast<float>(vTile)) {
        --vTile;
    }
    int32_t du = uTile - us.uMin;
    int32_t dv = vTile - us.vMin;
    if (du < 0 || dv < 0 || static_cast<uint32_t>(du) >= us.uCount ||
        static_cast<uint32_t>(dv) >= us.vCount) {
        return UdimSampleCoord{-1, u, v};
    }
    uint32_t localIdx = static_cast<uint32_t>(dv) * us.uCount + static_cast<uint32_t>(du);
    uint32_t flatIdx = us.tileOffset + localIdx;
    if (flatIdx >= texExtRes->udimTileCount) {
        return UdimSampleCoord{-1, u, v};
    }
    int32_t resolved = texExtRes->udimTileTexIds[flatIdx];
    if (resolved < 0) {
        return UdimSampleCoord{-1, u, v};
    }
    return UdimSampleCoord{resolved, u - static_cast<float>(uTile), v - static_cast<float>(vTile)};
}
#endif

enum class ProceduralNodeType : uint32_t {
    kChecker3D = 0u,
    kPerlin3D = 1u,
    kFbm3D = 2u,
    kVoronoi3D = 3u,
    kTriplanar = 4u,
    kColorRamp = 5u,
    kMix = 6u,
    kMath = 7u,
    kSimplex3D = 8u,
    kValue3D = 9u,
    kGabor3D = 10u,
    kDomainWarp = 11u,
    kImage = 12u,
    kUvTransform = 13u,
    kHsv = 14u,
    kFresnel = 15u,
    kCurvature = 16u,
    kAmbientOcclusion = 17u,
    kConstant = 18u,
    kCoord = 19u,
};

enum class ProceduralChannel : uint8_t {
    kAlbedo = 0u,
    kRoughness = 1u,
    kMetallic = 2u,
    kBump = 3u,
    kNormal = 4u,
    kDisplacement = 5u,
    kOpacity = 6u,
    kEmission = 7u,
    kClearcoat = 8u,
    kClearcoatRough = 9u,
    kSheen = 10u,
    kSheenRough = 11u,
    kIridescence = 12u,
    kIridescenceThick = 13u,
    kSss = 14u,
};
inline constexpr uint32_t kProceduralChannelCount = 15u;

enum class ProceduralCoordSpace : uint32_t {
    kObjectPref = 0u,
    kWorld = 1u,
    kUv = 2u,
    kUv1 = 3u,
};

enum ProceduralGraphFlags : uint32_t {
    kProcGraphFlagAlbedoReplace = 1u << 0u,
    kProcGraphFlagNormalWorldSpace = 1u << 1u,
    kProcGraphFlagHasBump = 1u << 2u,
    kProcGraphFlagHasOpacity = 1u << 3u,
    kProcGraphFlagOpacityAlphaW = 1u << 4u,
};

struct GpuProceduralNode {
    uint32_t type = 0u;
    int32_t inputA = -1;
    int32_t inputB = -1;
    uint32_t octaves = 4u;

    Vec3f colorA{0.1f, 0.1f, 0.1f};
    float scale = 1.0f;

    Vec3f colorB{0.9f, 0.9f, 0.9f};
    float lacunarity = 2.0f;

    Vec3f offset{0.0f, 0.0f, 0.0f};
    float gain = 0.5f;

    float param0 = 0.0f;
    float param1 = 1.0f;
    int32_t texId = -1;
    uint32_t mode = 0u;

    int32_t inputC = -1;
    uint32_t coordSpace = static_cast<uint32_t>(ProceduralCoordSpace::kObjectPref);
    uint32_t rampStart = 0u;
    uint32_t rampCount = 0u;
};

struct alignas(16) GpuColorRampStop {
    float pos = 0.0f;
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
};
static_assert(sizeof(GpuColorRampStop) == 16u, "GpuColorRampStop must be 16 bytes");
static_assert(alignof(GpuColorRampStop) == 16u, "GpuColorRampStop must be 16-byte aligned");

struct alignas(16) GpuProceduralOp {
    uint32_t type = 0u;
    uint32_t octaves = 4u;
    uint32_t regPack = 0xFFFFFFFFu;
    uint32_t mode = 0u;

    Vec3f colorA{0.1f, 0.1f, 0.1f};
    float scale = 1.0f;

    Vec3f colorB{0.9f, 0.9f, 0.9f};
    float lacunarity = 2.0f;

    Vec3f offset{0.0f, 0.0f, 0.0f};
    float gain = 0.5f;

    float param0 = 0.0f;
    float param1 = 1.0f;
    int32_t texId = -1;
    uint32_t coordSpace = static_cast<uint32_t>(ProceduralCoordSpace::kObjectPref);

    uint32_t rampStart = 0u;
    uint32_t rampCount = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
};
static_assert(sizeof(GpuProceduralOp) == 96u, "GpuProceduralOp must be 96 bytes");
static_assert(alignof(GpuProceduralOp) == 16u, "GpuProceduralOp must be 16-byte aligned");

struct HostProceduralMaterialBinding {
    uint32_t matId = 0u;
    int32_t channelNode[kProceduralChannelCount] = {-1, -1, -1, -1, -1, -1, -1, -1,
                                                    -1, -1, -1, -1, -1, -1, -1};
    float bumpStrength = 1.0f;
    bool albedoReplace = false;
    bool normalIsWorldSpace = false;
    bool displacementApplied = false;
};

struct alignas(16) GpuProceduralGraphDesc {
    uint32_t opStart = 0u;
    uint32_t opCount = 0u;
    uint32_t liveRegCount = 0u;
    uint32_t flags = 0u;

    float bumpStrength = 1.0f;
    uint32_t bumpOpStart = 0u;
    uint32_t bumpOpCount = 0u;
    int32_t bumpOutReg = -1;

    uint32_t opacityOpStart = 0u;
    uint32_t opacityOpCount = 0u;
    int32_t opacityOutReg = -1;
    uint32_t pad0 = 0u;

    int16_t channelReg[kProceduralChannelCount] = {-1, -1, -1, -1, -1, -1, -1, -1,
                                                   -1, -1, -1, -1, -1, -1, -1};
    uint16_t padReg = 0u;
};
static_assert(sizeof(GpuProceduralGraphDesc) == 80u, "GpuProceduralGraphDesc must be 80 bytes");
static_assert(alignof(GpuProceduralGraphDesc) == 16u,
              "GpuProceduralGraphDesc must be 16-byte aligned");

struct alignas(16) GpuProceduralResources {
    const GpuProceduralOp* ops = nullptr;
    const GpuColorRampStop* rampStops = nullptr;
    const GpuProceduralGraphDesc* graphs = nullptr;
    const int32_t* matToGraph = nullptr;
    const uint32_t* triCornerAo = nullptr;
    const uint32_t* instAoOffsets = nullptr;
    float4* scratchSlots = nullptr;
    const TriVertexExtra* triVertexExtra = nullptr;
    uint64_t padProcPtr0 = 0u;
    uint32_t opCount = 0u;
    uint32_t rampStopCount = 0u;
    uint32_t graphCount = 0u;
    uint32_t matToGraphCount = 0u;
    uint32_t triCornerAoCount = 0u;
    uint32_t instAoOffsetCount = 0u;
    uint32_t maxLiveRegs = 0u;
    uint32_t scratchStride = 0u;
    uint32_t hasAo = 0u;
    uint32_t scratchSlotCount = 0u;
};
static_assert(sizeof(GpuProceduralResources) == 112u, "GpuProceduralResources must be 112 bytes");
static_assert(alignof(GpuProceduralResources) == 16u,
              "GpuProceduralResources must be 16-byte aligned");

struct alignas(16) GpuResolvedProcMat {
    Vec3f albedo{1.0f, 1.0f, 1.0f};
    float roughness = 0.5f;
    Vec3f sheenColor{0.0f, 0.0f, 0.0f};
    float metallic = 0.0f;
    Vec3f sssMeanFreePath{0.01f, 0.01f, 0.01f};
    float opacity = 1.0f;
    float clearcoat = 0.0f;
    float clearcoatRoughness = 0.0f;
    float sheenRoughness = 0.0f;
    float iridescence = 0.0f;
    Vec3f procEmit{-1.0f, -1.0f, -1.0f};
    float iridescenceThicknessNm = 0.0f;
    uint32_t channelMask = 0u;
    uint32_t albedoReplace = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
};
static_assert(sizeof(GpuResolvedProcMat) == 96u, "GpuResolvedProcMat must be 96 bytes");
static_assert(alignof(GpuResolvedProcMat) == 16u, "GpuResolvedProcMat must be 16-byte aligned");

PBRT_HD void ApplyResolvedProcMatDev(const GpuResolvedProcMat& rp, GpuMaterial* mat,
                                     Vec3f* outEmit) {
    if (mat == nullptr || rp.channelMask == 0u) return;
    if ((rp.channelMask & (1u << 0u)) != 0u) {
        mat->albedo = (rp.albedoReplace != 0u) ? rp.albedo : (mat->albedo * rp.albedo);
    }
    if ((rp.channelMask & (1u << 1u)) != 0u) {
        mat->roughness = rp.roughness;
        mat->roughnessV = rp.roughness;
    }
    if ((rp.channelMask & (1u << 2u)) != 0u) {
        mat->metallic = rp.metallic;
    }
    if ((rp.channelMask & (1u << 6u)) != 0u) {
        mat->opacity = rp.opacity;
    }
    if (outEmit != nullptr && (rp.channelMask & (1u << 7u)) != 0u) {
        *outEmit = rp.procEmit;
    }
    if ((rp.channelMask & (1u << 8u)) != 0u) {
        mat->clearcoat = rp.clearcoat;
    }
    if ((rp.channelMask & (1u << 9u)) != 0u) {
        mat->clearcoatRoughness = rp.clearcoatRoughness;
    }
    if ((rp.channelMask & (1u << 10u)) != 0u) {
        mat->sheenColor = rp.sheenColor;
    }
    if ((rp.channelMask & (1u << 11u)) != 0u) {
        mat->sheenRoughness = rp.sheenRoughness;
    }
    if ((rp.channelMask & (1u << 12u)) != 0u) {
        mat->iridescence = rp.iridescence;
    }
    if ((rp.channelMask & (1u << 13u)) != 0u) {
        mat->iridescenceThicknessNm = rp.iridescenceThicknessNm;
    }
    if ((rp.channelMask & (1u << 14u)) != 0u) {
        mat->sssMeanFreePath = rp.sssMeanFreePath;
    }
}

PBRT_HD uint32_t PackProcRegs(uint8_t dst, uint8_t a, uint8_t b, uint8_t c) {
    return static_cast<uint32_t>(dst) | (static_cast<uint32_t>(a) << 8u) |
           (static_cast<uint32_t>(b) << 16u) | (static_cast<uint32_t>(c) << 24u);
}

PBRT_HD uint32_t UnpackDstReg(uint32_t pack) {
    return pack & 0xFFu;
}
PBRT_HD uint32_t UnpackSrcRegA(uint32_t pack) {
    return (pack >> 8u) & 0xFFu;
}
PBRT_HD uint32_t UnpackSrcRegB(uint32_t pack) {
    return (pack >> 16u) & 0xFFu;
}
PBRT_HD uint32_t UnpackSrcRegC(uint32_t pack) {
    return (pack >> 24u) & 0xFFu;
}

PBRT_HD float PackTwoHalvesToFloat(float a, float b) {
    uint32_t lo = static_cast<uint32_t>(FloatToHalf(Clamp(a, -65000.0f, 65000.0f)));
    uint32_t hi = static_cast<uint32_t>(FloatToHalf(Clamp(b, -65000.0f, 65000.0f)));
    return BitsToFloat(lo | (hi << 16u));
}

PBRT_HD void UnpackTwoHalvesFromFloat(float packed, float* outA, float* outB) {
    uint32_t u = FloatToBits(packed);
    *outA = HalfToFloat(static_cast<uint16_t>(u & 0xFFFFu));
    *outB = HalfToFloat(static_cast<uint16_t>((u >> 16u) & 0xFFFFu));
}

PBRT_HD uint32_t PackTriCornerAo(float a0, float a1, float a2) {
    auto q10 = [](float v) -> uint32_t {
        float c = Clamp(v, 0.0f, 1.0f);
        return static_cast<uint32_t>(c * 1023.0f + 0.5f) & 0x3FFu;
    };
    return q10(a0) | (q10(a1) << 10u) | (q10(a2) << 20u);
}

PBRT_HD float UnpackAndInterpolateTriCornerAo(uint32_t packed, float b1, float b2) {
    float a0 = static_cast<float>(packed & 0x3FFu) * (1.0f / 1023.0f);
    float a1 = static_cast<float>((packed >> 10u) & 0x3FFu) * (1.0f / 1023.0f);
    float a2 = static_cast<float>((packed >> 20u) & 0x3FFu) * (1.0f / 1023.0f);
    float b0 = 1.0f - b1 - b2;
    return Clamp(b0 * a0 + b1 * a1 + b2 * a2, 0.0f, 1.0f);
}

PBRT_HD uint32_t HashGrid3(int ix, int iy, int iz) {
    uint32_t h = static_cast<uint32_t>(ix) * 73856093u ^ static_cast<uint32_t>(iy) * 19349663u ^
                 static_cast<uint32_t>(iz) * 83492791u;
    return HashU32(h);
}

PBRT_HD float GradDot3(uint32_t hash, float x, float y, float z) {
    uint32_t h = hash & 15u;
    float u = (h < 8u) ? x : y;
    float v = (h < 4u) ? y : ((h == 12u || h == 14u) ? x : z);
    return (((h & 1u) == 0u) ? u : -u) + (((h & 2u) == 0u) ? v : -v);
}

PBRT_HD float FadeCurve(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

PBRT_HD float ProcSmoothStep(float edge0, float edge1, float x) {
    float d = edge1 - edge0;
    float t =
        (fabsf(d) > 1e-6f) ? Clamp((x - edge0) / d, 0.0f, 1.0f) : ((x >= edge0) ? 1.0f : 0.0f);
    return t * t * (3.0f - 2.0f * t);
}

PBRT_HD float BandLimitFade(float footprint, float freq) {
    if (footprint <= 0.0f) return 1.0f;
    float prod = footprint * fabsf(freq);
    return 1.0f - ProcSmoothStep(0.25f, 1.0f, prod);
}

PBRT_HD float PerlinNoise3D(const Point3f& p) {
    float fx = floorf(p.x);
    float fy = floorf(p.y);
    float fz = floorf(p.z);
    int X = static_cast<int>(fx);
    int Y = static_cast<int>(fy);
    int Z = static_cast<int>(fz);
    float x = p.x - fx;
    float y = p.y - fy;
    float z = p.z - fz;
    float u = FadeCurve(x);
    float v = FadeCurve(y);
    float w = FadeCurve(z);

    float n000 = GradDot3(HashGrid3(X, Y, Z), x, y, z);
    float n100 = GradDot3(HashGrid3(X + 1, Y, Z), x - 1.0f, y, z);
    float n010 = GradDot3(HashGrid3(X, Y + 1, Z), x, y - 1.0f, z);
    float n110 = GradDot3(HashGrid3(X + 1, Y + 1, Z), x - 1.0f, y - 1.0f, z);
    float n001 = GradDot3(HashGrid3(X, Y, Z + 1), x, y, z - 1.0f);
    float n101 = GradDot3(HashGrid3(X + 1, Y, Z + 1), x - 1.0f, y, z - 1.0f);
    float n011 = GradDot3(HashGrid3(X, Y + 1, Z + 1), x, y - 1.0f, z - 1.0f);
    float n111 = GradDot3(HashGrid3(X + 1, Y + 1, Z + 1), x - 1.0f, y - 1.0f, z - 1.0f);

    float nx00 = Lerp(u, n000, n100);
    float nx10 = Lerp(u, n010, n110);
    float nx01 = Lerp(u, n001, n101);
    float nx11 = Lerp(u, n011, n111);
    float nxy0 = Lerp(v, nx00, nx10);
    float nxy1 = Lerp(v, nx01, nx11);
    return Clamp(0.5f + 0.5f * Lerp(w, nxy0, nxy1), 0.0f, 1.0f);
}

PBRT_HD float EvalValueNoise3D(Point3f p, float freq, float footprint) {
    float fx = floorf(p.x);
    float fy = floorf(p.y);
    float fz = floorf(p.z);
    int X = static_cast<int>(fx);
    int Y = static_cast<int>(fy);
    int Z = static_cast<int>(fz);
    float u = FadeCurve(p.x - fx);
    float v = FadeCurve(p.y - fy);
    float w = FadeCurve(p.z - fz);

    auto h01 = [](int ix, int iy, int iz) -> float {
        return static_cast<float>(HashGrid3(ix, iy, iz) & 0xFFFFu) * (1.0f / 65535.0f);
    };
    float n000 = h01(X, Y, Z);
    float n100 = h01(X + 1, Y, Z);
    float n010 = h01(X, Y + 1, Z);
    float n110 = h01(X + 1, Y + 1, Z);
    float n001 = h01(X, Y, Z + 1);
    float n101 = h01(X + 1, Y, Z + 1);
    float n011 = h01(X, Y + 1, Z + 1);
    float n111 = h01(X + 1, Y + 1, Z + 1);

    float nx00 = Lerp(u, n000, n100);
    float nx10 = Lerp(u, n010, n110);
    float nx01 = Lerp(u, n001, n101);
    float nx11 = Lerp(u, n011, n111);
    float val = Lerp(w, Lerp(v, nx00, nx10), Lerp(v, nx01, nx11));
    float fade = BandLimitFade(footprint, freq);
    return Clamp(Lerp(fade, 0.5f, val), 0.0f, 1.0f);
}

PBRT_HD float EvalSimplexNoise3D(Point3f p, float freq, float footprint) {
    constexpr float kF3 = 1.0f / 3.0f;
    constexpr float kG3 = 1.0f / 6.0f;
    float s = (p.x + p.y + p.z) * kF3;
    int i = static_cast<int>(floorf(p.x + s));
    int j = static_cast<int>(floorf(p.y + s));
    int k = static_cast<int>(floorf(p.z + s));
    float t = static_cast<float>(i + j + k) * kG3;
    float x0 = p.x - (static_cast<float>(i) - t);
    float y0 = p.y - (static_cast<float>(j) - t);
    float z0 = p.z - (static_cast<float>(k) - t);

    int i1 = 0;
    int j1 = 0;
    int k1 = 0;
    int i2 = 0;
    int j2 = 0;
    int k2 = 0;
    if (x0 >= y0) {
        if (y0 >= z0) {
            i1 = 1;
            j1 = 0;
            k1 = 0;
            i2 = 1;
            j2 = 1;
            k2 = 0;
        } else if (x0 >= z0) {
            i1 = 1;
            j1 = 0;
            k1 = 0;
            i2 = 1;
            j2 = 0;
            k2 = 1;
        } else {
            i1 = 0;
            j1 = 0;
            k1 = 1;
            i2 = 1;
            j2 = 0;
            k2 = 1;
        }
    } else {
        if (y0 < z0) {
            i1 = 0;
            j1 = 0;
            k1 = 1;
            i2 = 0;
            j2 = 1;
            k2 = 1;
        } else if (x0 < z0) {
            i1 = 0;
            j1 = 1;
            k1 = 0;
            i2 = 0;
            j2 = 1;
            k2 = 1;
        } else {
            i1 = 0;
            j1 = 1;
            k1 = 0;
            i2 = 1;
            j2 = 1;
            k2 = 0;
        }
    }

    auto contrib = [&](int gx, int gy, int gz, float dx, float dy, float dz) -> float {
        float tc = 0.6f - dx * dx - dy * dy - dz * dz;
        if (tc <= 0.0f) return 0.0f;
        tc *= tc;
        return tc * tc * GradDot3(HashGrid3(gx, gy, gz), dx, dy, dz);
    };

    float x1 = x0 - static_cast<float>(i1) + kG3;
    float y1 = y0 - static_cast<float>(j1) + kG3;
    float z1 = z0 - static_cast<float>(k1) + kG3;
    float x2 = x0 - static_cast<float>(i2) + 2.0f * kG3;
    float y2 = y0 - static_cast<float>(j2) + 2.0f * kG3;
    float z2 = z0 - static_cast<float>(k2) + 2.0f * kG3;
    float x3 = x0 - 1.0f + 3.0f * kG3;
    float y3 = y0 - 1.0f + 3.0f * kG3;
    float z3 = z0 - 1.0f + 3.0f * kG3;

    float sum = contrib(i, j, k, x0, y0, z0) + contrib(i + i1, j + j1, k + k1, x1, y1, z1) +
                contrib(i + i2, j + j2, k + k2, x2, y2, z2) +
                contrib(i + 1, j + 1, k + 1, x3, y3, z3);
    float raw01 = Clamp(0.5f + 0.5f * (32.0f * sum), 0.0f, 1.0f);
    float fade = BandLimitFade(footprint, freq);
    return Clamp(Lerp(fade, 0.5f, raw01), 0.0f, 1.0f);
}

PBRT_HD float FbmNoise3D(const Point3f& p, uint32_t octaves, float lacunarity, float gain) {
    uint32_t oct = (octaves < 1u) ? 1u : ((octaves > 8u) ? 8u : octaves);
    float amp = 0.5f;
    float sum = 0.0f;
    float norm = 0.0f;
    Point3f q = p;
    for (uint32_t o = 0u; o < oct; ++o) {
        sum += amp * PerlinNoise3D(q);
        norm += amp;
        q = Point3f(q.x * lacunarity, q.y * lacunarity, q.z * lacunarity);
        amp *= gain;
    }
    return Clamp(sum / fmaxf(1e-6f, norm), 0.0f, 1.0f);
}

PBRT_HD float EvalFbmMode3D(Point3f q, float baseFreq, uint32_t octaves, float lacunarity,
                            float gain, uint32_t mode, float footprint) {
    uint32_t oct = (octaves < 1u) ? 1u : ((octaves > 8u) ? 8u : octaves);
    float amp = 0.5f;
    float sum = 0.0f;
    float norm = 0.0f;
    float freq = fabsf(baseFreq);
    Point3f p = q;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (uint32_t o = 0u; o < oct; ++o) {
        float fade = BandLimitFade(footprint, freq);
        float n = PerlinNoise3D(p);
        float val = 0.5f;
        if (mode == 2u) {
            float t = fabsf(2.0f * n - 1.0f);
            val = Lerp(fade, 0.5f, t);
        } else if (mode == 3u) {
            float r = 1.0f - fabsf(2.0f * n - 1.0f);
            val = Lerp(fade, 0.5f, r * r);
        } else {
            val = Lerp(fade, 0.5f, n);
        }
        sum += amp * val;
        norm += amp;
        p = Point3f(p.x * lacunarity, p.y * lacunarity, p.z * lacunarity);
        freq *= lacunarity;
        amp *= gain;
    }
    float res = Clamp(sum / fmaxf(1e-6f, norm), 0.0f, 1.0f);
    if (mode == 1u) {
        float mFade = BandLimitFade(footprint, fabsf(baseFreq));
        float marble = 0.5f + 0.5f * sinf(q.x * 2.5f + 5.0f * res);
        res = Lerp(mFade, 0.5f, marble);
    }
    return Clamp(res, 0.0f, 1.0f);
}

PBRT_HD float EvalGaborNoise3D(Point3f q, Vec3f orientDir, float freq, float aniso, float scale,
                               float footprint) {
    Vec3f dir = (LengthSquared(orientDir) > 1e-6f) ? Normalize(orientDir) : Vec3f(1.0f, 0.0f, 0.0f);
    float f0 = (freq > 0.0f) ? freq : 2.0f;
    float a = Clamp((aniso > 0.0f) ? aniso : 1.0f, 0.25f, 4.0f);
    float fx = floorf(q.x);
    float fy = floorf(q.y);
    float fz = floorf(q.z);
    int ix = static_cast<int>(fx);
    int iy = static_cast<int>(fy);
    int iz = static_cast<int>(fz);
    float lx = q.x - fx;
    float ly = q.y - fy;
    float lz = q.z - fz;

    float sum = 0.0f;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (int dz = -1; dz <= 1; ++dz) {
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
        for (int dy = -1; dy <= 1; ++dy) {
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
            for (int dx = -1; dx <= 1; ++dx) {
                uint32_t cellSeed = HashGrid3(ix + dx, iy + dy, iz + dz);
                for (uint32_t k = 0u; k < 4u; ++k) {
                    uint32_t h0 = HashU32(cellSeed ^ (k * 0x9E3779B9u + 17u));
                    uint32_t h1 = HashU32(h0 ^ 0x85EBCA6Bu);
                    float px =
                        static_cast<float>(dx) + static_cast<float>(h0 & 0x3FFu) * (1.0f / 1023.0f);
                    float py = static_cast<float>(dy) +
                               static_cast<float>((h0 >> 10u) & 0x3FFu) * (1.0f / 1023.0f);
                    float pz = static_cast<float>(dz) +
                               static_cast<float>((h0 >> 20u) & 0x3FFu) * (1.0f / 1023.0f);
                    float weight =
                        (static_cast<float>(h1 & 0x3FFu) * (1.0f / 1023.0f)) * 2.0f - 1.0f;
                    float phase = (static_cast<float>((h1 >> 10u) & 0x3FFu) * (1.0f / 1023.0f)) *
                                  (2.0f * kPi);
                    Vec3f d(lx - px, ly - py, lz - pz);
                    float d2 = LengthSquared(d);
                    if (d2 < 1.5f) {
                        float env = expf(-kPi * a * a * d2);
                        float osc = cosf(2.0f * kPi * f0 * Dot(d, dir) + phase);
                        sum += weight * env * osc;
                    }
                }
            }
        }
    }
    float raw01 = Clamp(0.5f + 0.35f * sum, 0.0f, 1.0f);
    float fade = BandLimitFade(footprint, fabsf(scale) * f0);
    return Clamp(Lerp(fade, 0.5f, raw01), 0.0f, 1.0f);
}

PBRT_HD float Voronoi3D(const Point3f& p) {
    float fx = floorf(p.x);
    float fy = floorf(p.y);
    float fz = floorf(p.z);
    int ix = static_cast<int>(fx);
    int iy = static_cast<int>(fy);
    int iz = static_cast<int>(fz);
    float fxLocal = p.x - fx;
    float fyLocal = p.y - fy;
    float fzLocal = p.z - fz;

    float minD2 = 10.0f;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                uint32_t h = HashGrid3(ix + dx, iy + dy, iz + dz);
                float jx = static_cast<float>(h & 0xFFu) * (1.0f / 255.0f);
                float jy = static_cast<float>((h >> 8u) & 0xFFu) * (1.0f / 255.0f);
                float jz = static_cast<float>((h >> 16u) & 0xFFu) * (1.0f / 255.0f);
                float rx = static_cast<float>(dx) + jx - fxLocal;
                float ry = static_cast<float>(dy) + jy - fyLocal;
                float rz = static_cast<float>(dz) + jz - fzLocal;
                minD2 = fminf(minD2, rx * rx + ry * ry + rz * rz);
            }
        }
    }
    return Clamp(sqrtf(minD2), 0.0f, 1.0f);
}

PBRT_HD Vec4f EvalVoronoiNode3D(Point3f p, uint32_t mode, float param0, float param1, Vec3f colorA,
                                Vec3f colorB) {
    float fx = floorf(p.x);
    float fy = floorf(p.y);
    float fz = floorf(p.z);
    int ix = static_cast<int>(fx);
    int iy = static_cast<int>(fy);
    int iz = static_cast<int>(fz);
    float fxLocal = p.x - fx;
    float fyLocal = p.y - fy;
    float fzLocal = p.z - fz;
    float jitter = Clamp(param1, 0.0f, 1.0f);

    float d1 = 10.0f;
    float d2 = 10.0f;
    uint32_t bestHash = 0u;
    float smoothK = 1.0f / fmaxf(0.02f, (param0 > 0.0f) ? param0 : 0.25f);
    float smoothSum = 0.0f;

#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (int dz = -1; dz <= 1; ++dz) {
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
        for (int dy = -1; dy <= 1; ++dy) {
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
            for (int dx = -1; dx <= 1; ++dx) {
                uint32_t h = HashGrid3(ix + dx, iy + dy, iz + dz);
                float jx = 0.5f + jitter * (static_cast<float>(h & 0xFFu) * (1.0f / 255.0f) - 0.5f);
                float jy =
                    0.5f +
                    jitter * (static_cast<float>((h >> 8u) & 0xFFu) * (1.0f / 255.0f) - 0.5f);
                float jz =
                    0.5f +
                    jitter * (static_cast<float>((h >> 16u) & 0xFFu) * (1.0f / 255.0f) - 0.5f);
                float rx = static_cast<float>(dx) + jx - fxLocal;
                float ry = static_cast<float>(dy) + jy - fyLocal;
                float rz = static_cast<float>(dz) + jz - fzLocal;
                float dist2 = rx * rx + ry * ry + rz * rz;
                if (mode == 4u) {
                    smoothSum += expf(-smoothK * sqrtf(fmaxf(0.0f, dist2)));
                }
                if (dist2 < d1) {
                    d2 = d1;
                    d1 = dist2;
                    bestHash = h;
                } else if (dist2 < d2) {
                    d2 = dist2;
                }
            }
        }
    }
    float f1 = Clamp(sqrtf(fmaxf(0.0f, d1)), 0.0f, 1.0f);
    float f2 = Clamp(sqrtf(fmaxf(0.0f, d2)), 0.0f, 1.0f);
    if (mode == 3u) {
        float cr = static_cast<float>(bestHash & 0xFFu) * (1.0f / 255.0f);
        float cg = static_cast<float>((bestHash >> 8u) & 0xFFu) * (1.0f / 255.0f);
        float cb = static_cast<float>((bestHash >> 16u) & 0xFFu) * (1.0f / 255.0f);
        return Vec4f(cr, cg, cb, f1);
    }
    float t = f1;
    if (mode == 1u) {
        t = f2;
    } else if (mode == 2u) {
        t = Clamp(f2 - f1, 0.0f, 1.0f);
    } else if (mode == 4u) {
        t = Clamp(-logf(fmaxf(1e-20f, smoothSum)) / smoothK, 0.0f, 1.0f);
    }
    Vec3f c = Lerp(t, colorA, colorB);
    return Vec4f(c.x, c.y, c.z, t);
}

PBRT_HD float Checker3D(const Point3f& p) {
    int ix = static_cast<int>(floorf(p.x + 1e-4f));
    int iy = static_cast<int>(floorf(p.y + 1e-4f));
    int iz = static_cast<int>(floorf(p.z + 1e-4f));
    return (((ix + iy + iz) & 1) == 0) ? 1.0f : 0.0f;
}

PBRT_HD float EvalCheckerAnalyticAA(const Point3f& q, uint32_t mode, float footprint, float scale) {
    float fp = fmaxf(0.0f, footprint * fabsf(scale));
    if (fp <= 1e-6f) {
        int ix = static_cast<int>(floorf(q.x + 1e-4f));
        int iy = static_cast<int>(floorf(q.y + 1e-4f));
        int iz = (mode == 1u) ? 0 : static_cast<int>(floorf(q.z + 1e-4f));
        return (((ix + iy + iz) & 1) == 0) ? 1.0f : 0.0f;
    }
    float w = fminf(fp, 2.0f);
    auto bumpInt = [](float x) -> float {
        float h = floorf(x * 0.5f);
        return h + 2.0f * fmaxf(x * 0.5f - h - 0.5f, 0.0f);
    };
    auto oddFrac = [&](float c) -> float {
        float a = c - 0.5f * w;
        float b = c + 0.5f * w;
        return Clamp((bumpInt(b) - bumpInt(a)) / fmaxf(1e-6f, w), 0.0f, 1.0f);
    };
    float ox = oddFrac(q.x + 1e-4f);
    float oy = oddFrac(q.y + 1e-4f);
    float fxy = ox + oy - 2.0f * ox * oy;
    float oddProb = fxy;
    if (mode != 1u) {
        float oz = oddFrac(q.z + 1e-4f);
        oddProb = fxy + oz - 2.0f * fxy * oz;
    }
    if (fp > 1.0f) {
        oddProb = Lerp(Clamp(fp - 1.0f, 0.0f, 1.0f), oddProb, 0.5f);
    }
    return 1.0f - oddProb;
}

PBRT_HD Vec4f SampleProcTexture2D(int32_t texId, Vec2f uv, float4 uvGrad, const Vec4f& fallback,
                                  const cudaTextureObject_t* gpuTextures, uint32_t gpuTextureCount,
                                  const GpuTextureExtResources* gpuTexExtRes,
                                  bool* outSignedNormal = nullptr
#if !defined(__CUDA_ARCH__)
                                  ,
                                  const std::vector<HostTexture>* hostTextures = nullptr
#endif
) {
    if (outSignedNormal != nullptr) *outSignedNormal = false;
    if (texId < 0) return fallback;
#if defined(__CUDA_ARCH__)
    if (gpuTextures == nullptr || gpuTextureCount == 0u) return fallback;
    UdimSampleCoord uc{texId, uv.x, uv.y};
    if (gpuTexExtRes != nullptr && gpuTexExtRes->hasUdim != 0u) {
        uc = ResolveUdimTexIdDev(gpuTexExtRes, texId, uv.x, uv.y);
    }
    if (uc.texId < 0 || static_cast<uint32_t>(uc.texId) >= gpuTextureCount) {
        return Vec4f();
    }
    if (outSignedNormal != nullptr && gpuTexExtRes != nullptr && gpuTexExtRes->texMeta != nullptr &&
        static_cast<uint32_t>(uc.texId) < gpuTexExtRes->texMetaCount) {
        *outSignedNormal = (gpuTexExtRes->texMeta[uc.texId].flags & kTexMetaFlagSignedNormal) != 0u;
    }
    float4 s = tex2DGrad<float4>(gpuTextures[uc.texId], uc.u, uc.v, make_float2(uvGrad.x, uvGrad.y),
                                 make_float2(uvGrad.z, uvGrad.w));
    return Vec4f(s.x, s.y, s.z, s.w);
#else
    (void)uvGrad;
    (void)gpuTextures;
    (void)gpuTextureCount;
    (void)gpuTexExtRes;
    if (hostTextures == nullptr || static_cast<size_t>(texId) >= hostTextures->size()) {
        return fallback;
    }
    const HostTexture& baseTex = (*hostTextures)[static_cast<size_t>(texId)];
    if (baseTex.udim.Active()) {
        Vec2f localUv = uv;
        const int32_t tileId = ResolveUdimTile(baseTex.udim, &localUv);
        if (tileId < 0 || static_cast<size_t>(tileId) >= hostTextures->size()) {
            return Vec4f();
        }
        const HostTexture& tileTex = (*hostTextures)[static_cast<size_t>(tileId)];
        if (outSignedNormal != nullptr) {
            *outSignedNormal =
                tileTex.HasCompressed() && tileTex.bcFormat == CompressedTexFormat::kBC5S;
        }
        return tileTex.SampleBilinear(localUv, fallback);
    }
    if (outSignedNormal != nullptr) {
        *outSignedNormal =
            baseTex.HasCompressed() && baseTex.bcFormat == CompressedTexFormat::kBC5S;
    }
    return baseTex.SampleBilinear(uv, fallback);
#endif
}

PBRT_HD Vec3f DecodeTangentNormalVec(const Vec4f& t, bool signedNormal = false) {
    return DecodeTangentNormalTexel(make_float4(t.x, t.y, t.z, t.w), false, signedNormal, 1.0f);
}

PBRT_HD Vec3f RnmBlendLocal(const Vec3f& n1, const Vec3f& n2) {
    Vec3f t(n1.x, n1.y, n1.z + 1.0f);
    Vec3f u(-n2.x, -n2.y, n2.z);
    return t * (Dot(t, u) / fmaxf(1e-4f, t.z)) - u;
}

PBRT_HD Vec4f EvalTriplanarOp(Point3f q, Normal3f ng, float sharpnessParam, uint32_t mode,
                              int32_t texId, float scale, float footprint, Vec3f colorA,
                              Vec3f colorB, const cudaTextureObject_t* gpuTextures,
                              uint32_t gpuTextureCount, const GpuTextureExtResources* gpuTexExtRes
#if !defined(__CUDA_ARCH__)
                              ,
                              const std::vector<HostTexture>* hostTextures
#endif
) {
    Vec3f nDir =
        (LengthSquared(Vec3f(ng)) > 1e-8f) ? Normalize(Vec3f(ng)) : Vec3f(0.0f, 1.0f, 0.0f);
    float sharp = fmaxf(1.0f, sharpnessParam);
    Vec3f w(powf(fabsf(nDir.x), sharp), powf(fabsf(nDir.y), sharp), powf(fabsf(nDir.z), sharp));
    float wSum = fmaxf(1e-6f, w.x + w.y + w.z);
    w = w * (1.0f / wSum);

    bool hasTex = (texId >= 0);
#if defined(__CUDA_ARCH__)
    hasTex = hasTex && (gpuTextures != nullptr && gpuTextureCount > 0u);
#else
    hasTex = hasTex && (hostTextures != nullptr && !hostTextures->empty());
#endif
    if (hasTex) {
        float duv = fmaxf(0.0f, footprint * fabsf(scale));
        float4 grad = make_float4(duv, 0.0f, 0.0f, duv);
        Vec4f fb(colorA.x, colorA.y, colorA.z, 1.0f);
        bool signedX = false;
        bool signedY = false;
        bool signedZ = false;
        Vec4f sx = SampleProcTexture2D(texId, Vec2f(q.y, q.z), grad, fb, gpuTextures,
                                       gpuTextureCount, gpuTexExtRes, &signedX
#if !defined(__CUDA_ARCH__)
                                       ,
                                       hostTextures
#endif
        );
        Vec4f sy = SampleProcTexture2D(texId, Vec2f(q.x, q.z), grad, fb, gpuTextures,
                                       gpuTextureCount, gpuTexExtRes, &signedY
#if !defined(__CUDA_ARCH__)
                                       ,
                                       hostTextures
#endif
        );
        Vec4f sz = SampleProcTexture2D(texId, Vec2f(q.x, q.y), grad, fb, gpuTextures,
                                       gpuTextureCount, gpuTexExtRes, &signedZ
#if !defined(__CUDA_ARCH__)
                                       ,
                                       hostTextures
#endif
        );
        if (mode == 1u) {
            Vec3f tX = DecodeTangentNormalVec(sx, signedX);
            Vec3f tY = DecodeTangentNormalVec(sy, signedY);
            Vec3f tZ = DecodeTangentNormalVec(sz, signedZ);
            Vec3f udn = nDir + Vec3f(0.0f, tX.x, tX.y) * w.x + Vec3f(tY.x, 0.0f, tY.y) * w.y +
                        Vec3f(tZ.x, tZ.y, 0.0f) * w.z;
            Vec3f res = (LengthSquared(udn) > 1e-8f) ? Normalize(udn) : nDir;
            return Vec4f(res.x, res.y, res.z, 1.0f);
        }
        if (mode == 2u) {
            Vec3f tX = DecodeTangentNormalVec(sx, signedX);
            Vec3f tY = DecodeTangentNormalVec(sy, signedY);
            Vec3f tZ = DecodeTangentNormalVec(sz, signedZ);
            float sgnX = (nDir.x >= 0.0f) ? 1.0f : -1.0f;
            float sgnY = (nDir.y >= 0.0f) ? 1.0f : -1.0f;
            float sgnZ = (nDir.z >= 0.0f) ? 1.0f : -1.0f;
            Vec3f rX = RnmBlendLocal(Vec3f(nDir.y, nDir.z, fabsf(nDir.x)), tX);
            Vec3f rY = RnmBlendLocal(Vec3f(nDir.x, nDir.z, fabsf(nDir.y)), tY);
            Vec3f rZ = RnmBlendLocal(Vec3f(nDir.x, nDir.y, fabsf(nDir.z)), tZ);
            Vec3f wX(rX.z * sgnX, rX.x, rX.y);
            Vec3f wY(rY.x, rY.z * sgnY, rY.y);
            Vec3f wZ(rZ.x, rZ.y, rZ.z * sgnZ);
            Vec3f rnm = wX * w.x + wY * w.y + wZ * w.z;
            Vec3f res = (LengthSquared(rnm) > 1e-8f) ? Normalize(rnm) : nDir;
            return Vec4f(res.x, res.y, res.z, 1.0f);
        }
        return Vec4f(sx.x * w.x + sy.x * w.y + sz.x * w.z, sx.y * w.x + sy.y * w.y + sz.y * w.z,
                     sx.z * w.x + sy.z * w.y + sz.z * w.z, sx.w * w.x + sy.w * w.y + sz.w * w.z);
    }
    if (mode == 1u || mode == 2u) {
        return Vec4f(nDir.x, nDir.y, nDir.z, 1.0f);
    }
    float f = EvalCheckerAnalyticAA(q, 0u, footprint, scale) * w.y +
              Lerp(BandLimitFade(footprint, fabsf(scale)), 0.5f, PerlinNoise3D(q)) * (w.x + w.z);
    Vec3f c = Lerp(Clamp(f, 0.0f, 1.0f), colorA, colorB);
    return Vec4f(c.x, c.y, c.z, 1.0f);
}

PBRT_HD Vec4f EvalColorRampOp(const GpuColorRampStop* stops, uint32_t totalStopCount,
                              uint32_t rampStart, uint32_t rampCount, float rawT, float param0,
                              float param1, uint32_t mode, Vec3f colorA, Vec3f colorB) {
    float u = Clamp((rawT - param0) / fmaxf(1e-5f, param1 - param0), 0.0f, 1.0f);
    if (stops == nullptr || rampCount == 0u || rampStart + rampCount > totalStopCount) {
        float m = u;
        if (mode == 1u) {
            m = (u < 1.0f) ? 0.0f : 1.0f;
        } else if (mode == 3u) {
            m = u * u * (3.0f - 2.0f * u);
        }
        Vec3f c = Lerp(m, colorA, colorB);
        return Vec4f(c.x, c.y, c.z, 1.0f);
    }
    const GpuColorRampStop sFirst = stops[rampStart];
    if (u <= sFirst.pos || rampCount == 1u) {
        return Vec4f(sFirst.r, sFirst.g, sFirst.b, 1.0f);
    }
    const GpuColorRampStop sLast = stops[rampStart + rampCount - 1u];
    if (u >= sLast.pos) {
        return Vec4f(sLast.r, sLast.g, sLast.b, 1.0f);
    }
    uint32_t idx = 0u;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (uint32_t k = 0u; k + 1u < rampCount; ++k) {
        if (u <= stops[rampStart + k + 1u].pos) {
            idx = k;
            break;
        }
    }
    const GpuColorRampStop s0 = stops[rampStart + idx];
    const GpuColorRampStop s1 = stops[rampStart + idx + 1u];
    Vec3f c0(s0.r, s0.g, s0.b);
    Vec3f c1(s1.r, s1.g, s1.b);
    if (mode == 1u) {
        return Vec4f(c0.x, c0.y, c0.z, 1.0f);
    }
    float f = Clamp((u - s0.pos) / fmaxf(1e-6f, s1.pos - s0.pos), 0.0f, 1.0f);
    if (mode == 3u) {
        float fs = f * f * (3.0f - 2.0f * f);
        Vec3f c = Lerp(fs, c0, c1);
        return Vec4f(c.x, c.y, c.z, 1.0f);
    }
    if (mode == 2u) {
        uint32_t im1 = (idx > 0u) ? (idx - 1u) : 0u;
        uint32_t ip2 = (idx + 2u < rampCount) ? (idx + 2u) : (rampCount - 1u);
        const GpuColorRampStop sm1 = stops[rampStart + im1];
        const GpuColorRampStop sp2 = stops[rampStart + ip2];
        Vec3f cm1(sm1.r, sm1.g, sm1.b);
        Vec3f cp2(sp2.r, sp2.g, sp2.b);
        float f2 = f * f;
        float f3 = f2 * f;
        Vec3f cat = (c0 * 2.0f + (c1 - cm1) * f + (cm1 * 2.0f - c0 * 5.0f + c1 * 4.0f - cp2) * f2 +
                     (c0 * 3.0f - cm1 - c1 * 3.0f + cp2) * f3) *
                    0.5f;
        Vec3f c = Max(cat, Vec3f(0.0f));
        return Vec4f(c.x, c.y, c.z, 1.0f);
    }
    Vec3f c = Lerp(f, c0, c1);
    return Vec4f(c.x, c.y, c.z, 1.0f);
}

PBRT_HD Vec4f EvalMixOp(const Vec4f& a, const Vec4f& b, float fac, uint32_t mode) {
    float f = Clamp(fac, 0.0f, 1.0f);
    auto blend4 = [&](const Vec4f& dst) -> Vec4f {
        return Vec4f(a.x * (1.0f - f) + dst.x * f, a.y * (1.0f - f) + dst.y * f,
                     a.z * (1.0f - f) + dst.z * f, a.w * (1.0f - f) + dst.w * f);
    };
    Vec4f res = b;
    if (mode == 1u) {
        res = Vec4f(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    } else if (mode == 2u) {
        res = Vec4f(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
    } else if (mode == 3u) {
        res = Vec4f(1.0f - (1.0f - a.x) * (1.0f - b.x), 1.0f - (1.0f - a.y) * (1.0f - b.y),
                    1.0f - (1.0f - a.z) * (1.0f - b.z), 1.0f - (1.0f - a.w) * (1.0f - b.w));
    } else if (mode == 4u) {
        auto ov = [](float ca, float cb) -> float {
            return (ca < 0.5f) ? (2.0f * ca * cb) : (1.0f - 2.0f * (1.0f - ca) * (1.0f - cb));
        };
        res = Vec4f(ov(a.x, b.x), ov(a.y, b.y), ov(a.z, b.z), a.w);
    } else if (mode == 5u) {
        res = Vec4f(fmaxf(0.0f, a.x - b.x), fmaxf(0.0f, a.y - b.y), fmaxf(0.0f, a.z - b.z), a.w);
    } else if (mode == 6u) {
        res = Vec4f(a.x / fmaxf(1e-5f, b.x), a.y / fmaxf(1e-5f, b.y), a.z / fmaxf(1e-5f, b.z), a.w);
    } else if (mode == 7u) {
        res = Vec4f(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z), fminf(a.w, b.w));
    } else if (mode == 8u) {
        res = Vec4f(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w));
    }
    return blend4(res);
}

PBRT_HD Vec4f EvalMathOp(Vec4f a, Vec4f b, Vec4f c, uint32_t mode, float param0, float param1,
                         Vec3f offset, bool hasB, bool hasC) {
    auto safeDiv = [](float x, float y) -> float { return (fabsf(y) > 1e-6f) ? (x / y) : 0.0f; };
    switch (mode) {
    case 0u:
        return Vec4f(a.x + b.x, a.y + b.y, a.z + b.z, a.w);
    case 1u:
        return Vec4f(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
    case 2u:
        return Vec4f(a.x - b.x, a.y - b.y, a.z - b.z, a.w);
    case 3u:
        return Vec4f(safeDiv(a.x, b.x), safeDiv(a.y, b.y), safeDiv(a.z, b.z), a.w);
    case 4u:
        return Vec4f(powf(fmaxf(0.0f, a.x), b.x), powf(fmaxf(0.0f, a.y), b.y),
                     powf(fmaxf(0.0f, a.z), b.z), 1.0f);
    case 5u:
        return Vec4f(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z), fminf(a.w, b.w));
    case 6u:
        return Vec4f(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w));
    case 7u: {
        float lo = hasB ? b.x : param0;
        float hi = hasC ? c.x : param1;
        return Vec4f(Clamp(a.x, lo, hi), Clamp(a.y, lo, hi), Clamp(a.z, lo, hi),
                     Clamp(a.w, lo, hi));
    }
    case 8u:
        return Vec4f(fabsf(a.x), fabsf(a.y), fabsf(a.z), fabsf(a.w));
    case 9u:
        return Vec4f(sinf(a.x), sinf(a.y), sinf(a.z), 1.0f);
    case 10u:
        return Vec4f(cosf(a.x), cosf(a.y), cosf(a.z), 1.0f);
    case 11u: {
        float e0 = hasB ? b.x : param0;
        float e1 = hasC ? c.x : param1;
        return Vec4f(ProcSmoothStep(e0, e1, a.x), ProcSmoothStep(e0, e1, a.y),
                     ProcSmoothStep(e0, e1, a.z), 1.0f);
    }
    case 12u: {
        float d = (fabsf(param1 - param0) > 1e-6f) ? (param1 - param0) : 1.0f;
        float outMin = offset.x;
        float outMax = (offset.y != 0.0f || offset.x != 0.0f) ? offset.y : 1.0f;
        float span = outMax - outMin;
        return Vec4f(outMin + ((a.x - param0) / d) * span, outMin + ((a.y - param0) / d) * span,
                     outMin + ((a.z - param0) / d) * span, 1.0f);
    }
    case 13u: {
        float d = a.x * b.x + a.y * b.y + a.z * b.z;
        return Vec4f(d, d, d, d);
    }
    case 14u: {
        Vec3f cr = Cross(Vec3f(a.x, a.y, a.z), Vec3f(b.x, b.y, b.z));
        return Vec4f(cr.x, cr.y, cr.z, 1.0f);
    }
    case 15u: {
        Vec3f v(a.x, a.y, a.z);
        Vec3f n = (LengthSquared(v) > 1e-12f) ? Normalize(v) : Vec3f(0.0f);
        return Vec4f(n.x, n.y, n.z, 1.0f);
    }
    case 16u: {
        float l = sqrtf(a.x * a.x + a.y * a.y + a.z * a.z);
        return Vec4f(l, l, l, l);
    }
    case 17u: {
        float lum = 0.2126f * a.x + 0.7152f * a.y + 0.0722f * a.z;
        return Vec4f(lum, lum, lum, lum);
    }
    case 18u:
        return Vec4f(1.0f - a.x, 1.0f - a.y, 1.0f - a.z, a.w);
    case 19u:
        return Vec4f(floorf(a.x), floorf(a.y), floorf(a.z), 1.0f);
    case 20u:
        return Vec4f(a.x - floorf(a.x), a.y - floorf(a.y), a.z - floorf(a.z), 1.0f);
    case 21u:
        return Vec4f(sqrtf(fmaxf(0.0f, a.x)), sqrtf(fmaxf(0.0f, a.y)), sqrtf(fmaxf(0.0f, a.z)),
                     1.0f);
    case 22u:
        return Vec4f(expf(fminf(a.x, 20.0f)), expf(fminf(a.y, 20.0f)), expf(fminf(a.z, 20.0f)),
                     1.0f);
    default:
        return a;
    }
}

PBRT_HD Vec3f ApplyHsvAdjust(const Vec3f& rgb, float hueShift, float satMult, float valMult,
                             float fac) {
    float maxC = fmaxf(rgb.x, fmaxf(rgb.y, rgb.z));
    float minC = fminf(rgb.x, fminf(rgb.y, rgb.z));
    float delta = maxC - minC;
    float h = 0.0f;
    if (delta > 1e-6f) {
        if (maxC == rgb.x) {
            h = (rgb.y - rgb.z) / delta + ((rgb.y < rgb.z) ? 6.0f : 0.0f);
        } else if (maxC == rgb.y) {
            h = (rgb.z - rgb.x) / delta + 2.0f;
        } else {
            h = (rgb.x - rgb.y) / delta + 4.0f;
        }
        h *= (1.0f / 6.0f);
    }
    float s = (maxC > 1e-6f) ? (delta / maxC) : 0.0f;
    float v = maxC;

    float hNew = h + hueShift;
    hNew = hNew - floorf(hNew);
    float sNew = Clamp(s * satMult, 0.0f, 1.0f);
    float vNew = fmaxf(0.0f, v * valMult);

    float h6 = hNew * 6.0f;
    int i = static_cast<int>(floorf(h6));
    float f = h6 - static_cast<float>(i);
    float p = vNew * (1.0f - sNew);
    float q = vNew * (1.0f - sNew * f);
    float t = vNew * (1.0f - sNew * (1.0f - f));
    Vec3f out(vNew);
    switch (i % 6) {
    case 0:
        out = Vec3f(vNew, t, p);
        break;
    case 1:
        out = Vec3f(q, vNew, p);
        break;
    case 2:
        out = Vec3f(p, vNew, t);
        break;
    case 3:
        out = Vec3f(p, q, vNew);
        break;
    case 4:
        out = Vec3f(t, p, vNew);
        break;
    default:
        out = Vec3f(vNew, p, q);
        break;
    }
    return Lerp(Clamp(fac, 0.0f, 1.0f), rgb, out);
}

struct ProcRegBank8 {
    Vec4f r0{0.0f, 0.0f, 0.0f, 0.0f};
    Vec4f r1{0.0f, 0.0f, 0.0f, 0.0f};
    Vec4f r2{0.0f, 0.0f, 0.0f, 0.0f};
    Vec4f r3{0.0f, 0.0f, 0.0f, 0.0f};
    Vec4f r4{0.0f, 0.0f, 0.0f, 0.0f};
    Vec4f r5{0.0f, 0.0f, 0.0f, 0.0f};
    Vec4f r6{0.0f, 0.0f, 0.0f, 0.0f};
    Vec4f r7{0.0f, 0.0f, 0.0f, 0.0f};
};

PBRT_HD Vec4f ReadProcReg8(const ProcRegBank8& b, uint32_t reg) {
    switch (reg & 7u) {
    case 0u:
        return b.r0;
    case 1u:
        return b.r1;
    case 2u:
        return b.r2;
    case 3u:
        return b.r3;
    case 4u:
        return b.r4;
    case 5u:
        return b.r5;
    case 6u:
        return b.r6;
    default:
        return b.r7;
    }
}

PBRT_HD void WriteProcReg8(ProcRegBank8* b, uint32_t reg, const Vec4f& v) {
    switch (reg & 7u) {
    case 0u:
        b->r0 = v;
        break;
    case 1u:
        b->r1 = v;
        break;
    case 2u:
        b->r2 = v;
        break;
    case 3u:
        b->r3 = v;
        break;
    case 4u:
        b->r4 = v;
        break;
    case 5u:
        b->r5 = v;
        break;
    case 6u:
        b->r6 = v;
        break;
    default:
        b->r7 = v;
        break;
    }
}

PBRT_HD Point3f SelectCoordSpace(ProceduralCoordSpace coordSpace, const Point3f& pref,
                                 const Point3f& worldPos, const Vec2f& uv, const Vec2f& uv1) {
    if (coordSpace == ProceduralCoordSpace::kWorld) return worldPos;
    if (coordSpace == ProceduralCoordSpace::kUv) return Point3f(uv.x, uv.y, 0.0f);
    if (coordSpace == ProceduralCoordSpace::kUv1) return Point3f(uv1.x, uv1.y, 0.0f);
    return pref;
}

PBRT_HD Vec4f EvalProcNoiseClusterInline(const GpuProceduralOp& op, Point3f q, Point3f origC,
                                         bool hasA, const Vec4f& srcA, float worldFootprint) {
    auto type = static_cast<ProceduralNodeType>(op.type);
    switch (type) {
    case ProceduralNodeType::kPerlin3D: {
        float fade = BandLimitFade(worldFootprint, fabsf(op.scale));
        float t = Clamp(Lerp(fade, 0.5f, PerlinNoise3D(q)), 0.0f, 1.0f);
        Vec3f rgb = Lerp(t, op.colorA, op.colorB);
        return Vec4f(rgb.x, rgb.y, rgb.z, t);
    }
    case ProceduralNodeType::kFbm3D: {
        float t =
            EvalFbmMode3D(q, op.scale, op.octaves, op.lacunarity, op.gain, op.mode, worldFootprint);
        Vec3f rgb = Lerp(t, op.colorA, op.colorB);
        return Vec4f(rgb.x, rgb.y, rgb.z, t);
    }
    case ProceduralNodeType::kSimplex3D: {
        float t = EvalSimplexNoise3D(q, fabsf(op.scale), worldFootprint);
        Vec3f rgb = Lerp(t, op.colorA, op.colorB);
        return Vec4f(rgb.x, rgb.y, rgb.z, t);
    }
    case ProceduralNodeType::kValue3D: {
        float t = EvalValueNoise3D(q, fabsf(op.scale), worldFootprint);
        Vec3f rgb = Lerp(t, op.colorA, op.colorB);
        return Vec4f(rgb.x, rgb.y, rgb.z, t);
    }
    case ProceduralNodeType::kDomainWarp: {
        float strength = (op.param0 != 0.0f) ? op.param0 : 1.0f;
        Vec3f wv(0.0f);
        if (hasA) {
            wv = Vec3f(srcA.x, srcA.y, srcA.z);
        } else {
            Point3f wp = origC * op.scale + op.offset;
            float wx = (PerlinNoise3D(wp) - 0.5f) * 2.0f;
            float wy = (PerlinNoise3D(wp + Vec3f(31.4f, 17.2f, 5.1f)) - 0.5f) * 2.0f;
            float wz = (PerlinNoise3D(wp + Vec3f(11.7f, 43.8f, 29.3f)) - 0.5f) * 2.0f;
            wv = Vec3f(wx, wy, wz);
        }
        Point3f warped = origC + wv * strength;
        if (op.mode == 1u) {
            float t = EvalFbmMode3D(warped * op.scale + op.offset, op.scale, op.octaves,
                                    op.lacunarity, op.gain, 0u, worldFootprint);
            Vec3f rgb = Lerp(t, op.colorA, op.colorB);
            return Vec4f(rgb.x, rgb.y, rgb.z, t);
        }
        return Vec4f(warped.x, warped.y, warped.z, 1.0f);
    }
    default:
        return Vec4f(op.colorA.x, op.colorA.y, op.colorA.z, 1.0f);
    }
}

PBRT_HD Vec4f EvalProcVoronoiGaborInline(const GpuProceduralOp& op, Point3f q, Point3f baseCoord,
                                         float worldFootprint) {
    if (static_cast<ProceduralNodeType>(op.type) == ProceduralNodeType::kVoronoi3D) {
        return EvalVoronoiNode3D(q, op.mode, op.param0, op.param1, op.colorA, op.colorB);
    }
    Point3f gq = baseCoord * op.scale;
    float t = EvalGaborNoise3D(gq, op.offset, op.param0, op.param1, op.scale, worldFootprint);
    Vec3f rgb = Lerp(t, op.colorA, op.colorB);
    return Vec4f(rgb.x, rgb.y, rgb.z, t);
}

PBRT_HD Vec4f EvalProcImageAndUvTransformInline(const GpuProceduralOp& op, bool hasA,
                                                const Vec4f& srcA, Vec2f uv, float4 uvGrad,
                                                const cudaTextureObject_t* gpuTextures,
                                                uint32_t gpuTextureCount,
                                                const GpuTextureExtResources* gpuTexExtRes
#if !defined(__CUDA_ARCH__)
                                                ,
                                                const std::vector<HostTexture>* hostTextures
#endif
) {
    if (static_cast<ProceduralNodeType>(op.type) == ProceduralNodeType::kUvTransform) {
        Vec2f inUv = hasA ? Vec2f(srcA.x, srcA.y) : uv;
        float sx = (op.colorA.x != 0.0f || op.colorA.y != 0.0f) ? op.colorA.x : 1.0f;
        float sy = (op.colorA.x != 0.0f || op.colorA.y != 0.0f) ? op.colorA.y : 1.0f;
        sx *= op.scale;
        sy *= op.scale;
        float px = op.colorB.x;
        float py = op.colorB.y;
        float dx = (inUv.x - px) * sx;
        float dy = (inUv.y - py) * sy;
        float c = cosf(op.param0);
        float s = sinf(op.param0);
        float rx = dx * c - dy * s + px + op.offset.x;
        float ry = dx * s + dy * c + py + op.offset.y;
        return Vec4f(rx, ry, 0.0f, 1.0f);
    }
    Vec2f iUv = hasA ? Vec2f(srcA.x, srcA.y) : uv;
    iUv = Vec2f(iUv.x * op.scale + op.offset.x, iUv.y * op.scale + op.offset.y);
    float4 sGrad = make_float4(uvGrad.x * op.scale, uvGrad.y * op.scale, uvGrad.z * op.scale,
                               uvGrad.w * op.scale);
    Vec4f fb(op.colorA.x, op.colorA.y, op.colorA.z, op.param0);
    bool signedNorm = false;
    Vec4f s = SampleProcTexture2D(op.texId, iUv, sGrad, fb, gpuTextures, gpuTextureCount,
                                  gpuTexExtRes, &signedNorm
#if !defined(__CUDA_ARCH__)
                                  ,
                                  hostTextures
#endif
    );
    if (op.mode == 1u) return Vec4f(s.x, s.x, s.x, s.x);
    if (op.mode == 2u) return Vec4f(s.y, s.y, s.y, s.y);
    if (op.mode == 3u) return Vec4f(s.z, s.z, s.z, s.z);
    if (op.mode == 4u) return Vec4f(s.w, s.w, s.w, s.w);
    if (op.mode == 5u) {
        Vec3f tn = DecodeTangentNormalVec(s, signedNorm);
        return Vec4f(tn.x, tn.y, tn.z, s.w);
    }
    return s;
}

PBRT_HD Vec4f EvalProcColorMathInline(const GpuProceduralOp& op,
                                      const GpuProceduralResources* procRes, Point3f q, bool hasA,
                                      const Vec4f& srcA, bool hasB, const Vec4f& srcB, bool hasC,
                                      const Vec4f& srcC, Normal3f ns, Vec3f wo) {
    switch (static_cast<ProceduralNodeType>(op.type)) {
    case ProceduralNodeType::kColorRamp: {
        Vec3f inV = hasA ? Vec3f(srcA.x, srcA.y, srcA.z) : Vec3f(PerlinNoise3D(q));
        float rawT = Luminance(inV);
        return EvalColorRampOp(procRes != nullptr ? procRes->rampStops : nullptr,
                               procRes != nullptr ? procRes->rampStopCount : 0u, op.rampStart,
                               op.rampCount, rawT, op.param0, op.param1, op.mode, op.colorA,
                               op.colorB);
    }
    case ProceduralNodeType::kMix: {
        Vec4f a = hasA ? srcA : Vec4f(op.colorA.x, op.colorA.y, op.colorA.z, 1.0f);
        Vec4f b = hasB ? srcB : Vec4f(op.colorB.x, op.colorB.y, op.colorB.z, 1.0f);
        float fac = hasC ? srcC.x : op.param0;
        return EvalMixOp(a, b, fac, op.mode);
    }
    case ProceduralNodeType::kMath: {
        Vec4f a = hasA ? srcA : Vec4f(op.colorA.x, op.colorA.y, op.colorA.z, op.param0);
        Vec4f b = hasB ? srcB : Vec4f(op.colorB.x, op.colorB.y, op.colorB.z, op.param1);
        Vec4f c = hasC ? srcC : Vec4f(op.offset.x, op.offset.y, op.offset.z, 1.0f);
        return EvalMathOp(a, b, c, op.mode, op.param0, op.param1, op.offset, hasB, hasC);
    }
    case ProceduralNodeType::kHsv: {
        Vec3f inCol = hasA ? Vec3f(srcA.x, srcA.y, srcA.z) : op.colorA;
        float fac = hasB ? srcB.x : op.param0;
        Vec3f rgb = ApplyHsvAdjust(inCol, op.offset.x, op.offset.y, op.offset.z, fac);
        return Vec4f(rgb.x, rgb.y, rgb.z, hasA ? srcA.w : 1.0f);
    }
    case ProceduralNodeType::kFresnel: {
        Vec3f nVec =
            (LengthSquared(Vec3f(ns)) > 1e-8f) ? Normalize(Vec3f(ns)) : Vec3f(0.0f, 1.0f, 0.0f);
        Vec3f vVec = (LengthSquared(wo) > 1e-8f) ? Normalize(wo) : nVec;
        float cosTheta = fabsf(Dot(nVec, vVec));
        float f = (op.mode == 1u)
                      ? powf(Clamp(1.0f - cosTheta, 0.0f, 1.0f), fmaxf(0.01f, op.param0))
                      : FresnelDielectric(cosTheta, 1.0f, fmaxf(1.001f, op.param0));
        return Vec4f(f, f, f, f);
    }
    default:
        return Vec4f(op.colorA.x, op.colorA.y, op.colorA.z, 1.0f);
    }
}

#if defined(__CUDA_ARCH__)
PBRT_D_NOINLINE Vec4f EvalProcNoiseClusterDev(const GpuProceduralOp& op, Point3f q, Point3f origC,
                                              bool hasA, Vec4f srcA, float worldFootprint) {
    return EvalProcNoiseClusterInline(op, q, origC, hasA, srcA, worldFootprint);
}
PBRT_D_NOINLINE Vec4f EvalProcVoronoiGaborDev(const GpuProceduralOp& op, Point3f q,
                                              Point3f baseCoord, float worldFootprint) {
    return EvalProcVoronoiGaborInline(op, q, baseCoord, worldFootprint);
}
PBRT_D_NOINLINE Vec4f EvalProcTriplanarDev(const GpuProceduralOp& op, Point3f q, Normal3f ng,
                                           float worldFootprint,
                                           const cudaTextureObject_t* gpuTextures,
                                           uint32_t gpuTextureCount,
                                           const GpuTextureExtResources* gpuTexExtRes) {
    return EvalTriplanarOp(q, ng, op.param0, op.mode, op.texId, op.scale, worldFootprint, op.colorA,
                           op.colorB, gpuTextures, gpuTextureCount, gpuTexExtRes);
}
PBRT_D_NOINLINE Vec4f EvalProcColorMathDev(const GpuProceduralOp& op,
                                           const GpuProceduralResources* procRes, Point3f q,
                                           bool hasA, Vec4f srcA, bool hasB, Vec4f srcB, bool hasC,
                                           Vec4f srcC, Normal3f ns, Vec3f wo) {
    return EvalProcColorMathInline(op, procRes, q, hasA, srcA, hasB, srcB, hasC, srcC, ns, wo);
}

PBRT_D_NOINLINE Vec4f EvalProcImageUvDev(const GpuProceduralOp& op, bool hasA, Vec4f srcA, Vec2f uv,
                                         float4 uvGrad, const cudaTextureObject_t* gpuTextures,
                                         uint32_t gpuTextureCount,
                                         const GpuTextureExtResources* gpuTexExtRes) {
    return EvalProcImageAndUvTransformInline(op, hasA, srcA, uv, uvGrad, gpuTextures,
                                             gpuTextureCount, gpuTexExtRes);
}
#endif

PBRT_HD Vec4f EvalProceduralOpSingle(
    const GpuProceduralOp& op, bool hasA, const Vec4f& srcA, bool hasB, const Vec4f& srcB,
    bool hasC, const Vec4f& srcC, const GpuProceduralResources* procRes, Point3f pref,
    Point3f worldPos, Normal3f ng, Normal3f objNg, const float* instW2o, Normal3f ns, Vec3f wo,
    Vec2f uv, Vec2f uv1, float4 uvGrad, float worldFootprint, float curvature, float ao,
    const cudaTextureObject_t* gpuTextures, uint32_t gpuTextureCount,
    const GpuTextureExtResources* gpuTexExtRes
#if !defined(__CUDA_ARCH__)
    ,
    const std::vector<HostTexture>* hostTextures
#endif
) {
    auto type = static_cast<ProceduralNodeType>(op.type);
    const auto nodeSpace = static_cast<ProceduralCoordSpace>(op.coordSpace);
    const ProceduralCoordSpace effSpace =
        (type == ProceduralNodeType::kChecker3D && op.mode == 1u &&
         nodeSpace == ProceduralCoordSpace::kObjectPref)
            ? ProceduralCoordSpace::kUv
            : nodeSpace;
    Point3f origC = SelectCoordSpace(effSpace, pref, worldPos, uv, uv1);
    Point3f baseCoord = hasA ? Point3f(srcA.x, srcA.y, srcA.z) : origC;
    Point3f q(baseCoord.x * op.scale + op.offset.x, baseCoord.y * op.scale + op.offset.y,
              baseCoord.z * op.scale + op.offset.z);

    switch (type) {
    case ProceduralNodeType::kChecker3D: {
        float c = EvalCheckerAnalyticAA(q, op.mode, worldFootprint, op.scale);
        Vec3f rgb = Lerp(c, op.colorA, op.colorB);
        return Vec4f(rgb.x, rgb.y, rgb.z, c);
    }
    case ProceduralNodeType::kPerlin3D:
    case ProceduralNodeType::kFbm3D:
    case ProceduralNodeType::kSimplex3D:
    case ProceduralNodeType::kValue3D:
    case ProceduralNodeType::kDomainWarp:
#if defined(__CUDA_ARCH__)
        return EvalProcNoiseClusterDev(op, q, origC, hasA, srcA, worldFootprint);
#else
        return EvalProcNoiseClusterInline(op, q, origC, hasA, srcA, worldFootprint);
#endif
    case ProceduralNodeType::kVoronoi3D:
    case ProceduralNodeType::kGabor3D:
#if defined(__CUDA_ARCH__)
        return EvalProcVoronoiGaborDev(op, q, baseCoord, worldFootprint);
#else
        return EvalProcVoronoiGaborInline(op, q, baseCoord, worldFootprint);
#endif
    case ProceduralNodeType::kTriplanar: {
        Normal3f triNg = (nodeSpace == ProceduralCoordSpace::kObjectPref) ? objNg : ng;
#if defined(__CUDA_ARCH__)
        Vec4f res = EvalProcTriplanarDev(op, q, triNg, worldFootprint, gpuTextures, gpuTextureCount,
                                         gpuTexExtRes);
#else
        Vec4f res = EvalTriplanarOp(q, triNg, op.param0, op.mode, op.texId, op.scale,
                                    worldFootprint, op.colorA, op.colorB, gpuTextures,
                                    gpuTextureCount, gpuTexExtRes, hostTextures);
#endif
        if (nodeSpace == ProceduralCoordSpace::kObjectPref && instW2o != nullptr &&
            (op.mode == 1u || op.mode == 2u)) {
            Normal3f wn = TransformNormalInvT3x4(instW2o, Normal3f(res.x, res.y, res.z));
            res = Vec4f(wn.x, wn.y, wn.z, res.w);
        }
        return res;
    }
    case ProceduralNodeType::kImage:
    case ProceduralNodeType::kUvTransform:
#if defined(__CUDA_ARCH__)
        return EvalProcImageUvDev(op, hasA, srcA,
                                  (effSpace == ProceduralCoordSpace::kUv1) ? uv1 : uv, uvGrad,
                                  gpuTextures, gpuTextureCount, gpuTexExtRes);
#else
        return EvalProcImageAndUvTransformInline(
            op, hasA, srcA, (effSpace == ProceduralCoordSpace::kUv1) ? uv1 : uv, uvGrad,
            gpuTextures, gpuTextureCount, gpuTexExtRes, hostTextures);
#endif
    case ProceduralNodeType::kColorRamp:
    case ProceduralNodeType::kMix:
    case ProceduralNodeType::kMath:
    case ProceduralNodeType::kHsv:
    case ProceduralNodeType::kFresnel:
#if defined(__CUDA_ARCH__)
        return EvalProcColorMathDev(op, procRes, q, hasA, srcA, hasB, srcB, hasC, srcC, ns, wo);
#else
        return EvalProcColorMathInline(op, procRes, q, hasA, srcA, hasB, srcB, hasC, srcC, ns, wo);
#endif
    case ProceduralNodeType::kCurvature: {
        float val = 0.0f;
        if (op.mode == 1u) {
            val = Clamp(fmaxf(0.0f, curvature) * op.scale + op.param0, 0.0f, 1.0f);
        } else if (op.mode == 2u) {
            val = Clamp(fmaxf(0.0f, -curvature) * op.scale + op.param0, 0.0f, 1.0f);
        } else {
            val = Clamp(0.5f + curvature * op.scale + op.param0, 0.0f, 1.0f);
        }
        return Vec4f(val, val, val, curvature);
    }
    case ProceduralNodeType::kAmbientOcclusion: {
        float aoFactor = powf(Clamp(ao, 0.0f, 1.0f), fmaxf(0.01f, op.param1));
        Vec3f c = Lerp(aoFactor, op.colorA, op.colorB);
        return Vec4f(c.x, c.y, c.z, aoFactor);
    }
    case ProceduralNodeType::kConstant:
        return Vec4f(op.colorA.x, op.colorA.y, op.colorA.z, op.param0);
    case ProceduralNodeType::kCoord: {
        if (op.mode == 1u) return Vec4f(worldPos.x, worldPos.y, worldPos.z, 1.0f);
        if (op.mode == 2u) return Vec4f(uv.x, uv.y, 0.0f, 1.0f);
        if (op.mode == 3u) return Vec4f(ns.x, ns.y, ns.z, 1.0f);
        if (op.mode == 4u) return Vec4f(ng.x, ng.y, ng.z, 1.0f);
        if (op.mode == 5u) return Vec4f(wo.x, wo.y, wo.z, 1.0f);
        if (op.mode == 6u || nodeSpace == ProceduralCoordSpace::kUv1) {
            return Vec4f(uv1.x, uv1.y, 0.0f, 1.0f);
        }
        return Vec4f(pref.x, pref.y, pref.z, 1.0f);
    }
    default:
        return Vec4f(op.colorA.x, op.colorA.y, op.colorA.z, 1.0f);
    }
}

PBRT_HD Vec4f EvalProceduralSubgraphRange(
    const GpuProceduralResources* procRes, uint32_t opStart, uint32_t opCount,
    uint32_t liveRegCount, int32_t outReg, uint32_t threadSlot, Point3f pref, Point3f worldPos,
    Normal3f ng, Normal3f objNg, const float* instW2o, Normal3f ns, Vec3f wo, Vec2f uv, Vec2f uv1,
    float4 uvGrad, float worldFootprint, float curvature, float ao,
    const cudaTextureObject_t* gpuTextures, uint32_t gpuTextureCount,
    const GpuTextureExtResources* gpuTexExtRes, ProcRegBank8* outSmallBank
#if !defined(__CUDA_ARCH__)
    ,
    const std::vector<HostTexture>* hostTextures, Vec4f* hostScratch
#endif
) {
    if (procRes == nullptr || procRes->ops == nullptr || opCount == 0u ||
        opStart + opCount > procRes->opCount) {
        return Vec4f(1.0f, 1.0f, 1.0f, 1.0f);
    }

    const bool useScratch = (liveRegCount > 8u);
#if defined(__CUDA_ARCH__)
    float4* slotPtr = nullptr;
    uint32_t stride = procRes->scratchStride;
    if (useScratch && procRes->scratchSlots != nullptr && procRes->maxLiveRegs > 0u &&
        stride > 0u && procRes->scratchSlotCount > 0u) {
        uint32_t clampedSlot = (threadSlot < procRes->scratchSlotCount)
                                   ? threadSlot
                                   : (threadSlot % procRes->scratchSlotCount);
        slotPtr = procRes->scratchSlots + static_cast<size_t>(clampedSlot) * stride;
    }
    auto readReg = [&](uint32_t r) -> Vec4f {
        if (!useScratch) return ReadProcReg8(*outSmallBank, r);
        if (slotPtr != nullptr && r < procRes->maxLiveRegs && r < stride) {
            float4 f = slotPtr[r];
            return Vec4f(f.x, f.y, f.z, f.w);
        }
        return Vec4f();
    };
    auto writeReg = [&](uint32_t r, const Vec4f& v) {
        if (!useScratch) {
            WriteProcReg8(outSmallBank, r, v);
            return;
        }
        if (slotPtr != nullptr && r < procRes->maxLiveRegs && r < stride) {
            slotPtr[r] = make_float4(v.x, v.y, v.z, v.w);
        }
    };
#else
    auto readReg = [&](uint32_t r) -> Vec4f {
        if (!useScratch) return ReadProcReg8(*outSmallBank, r);
        return (hostScratch != nullptr && r < liveRegCount) ? hostScratch[r] : Vec4f();
    };
    auto writeReg = [&](uint32_t r, const Vec4f& v) {
        if (!useScratch) {
            WriteProcReg8(outSmallBank, r, v);
            return;
        }
        if (hostScratch != nullptr && r < liveRegCount) {
            hostScratch[r] = v;
        }
    };
    (void)threadSlot;
#endif

    for (uint32_t oi = 0u; oi < opCount; ++oi) {
        const GpuProceduralOp& op = procRes->ops[opStart + oi];
        uint32_t dst = UnpackDstReg(op.regPack);
        uint32_t rA = UnpackSrcRegA(op.regPack);
        uint32_t rB = UnpackSrcRegB(op.regPack);
        uint32_t rC = UnpackSrcRegC(op.regPack);
        bool hasA = (rA != 0xFFu);
        bool hasB = (rB != 0xFFu);
        bool hasC = (rC != 0xFFu);
        Vec4f vA = hasA ? readReg(rA) : Vec4f();
        Vec4f vB = hasB ? readReg(rB) : Vec4f();
        Vec4f vC = hasC ? readReg(rC) : Vec4f();

        Vec4f res =
            EvalProceduralOpSingle(op, hasA, vA, hasB, vB, hasC, vC, procRes, pref, worldPos, ng,
                                   objNg, instW2o, ns, wo, uv, uv1, uvGrad, worldFootprint,
                                   curvature, ao, gpuTextures, gpuTextureCount, gpuTexExtRes
#if !defined(__CUDA_ARCH__)
                                   ,
                                   hostTextures
#endif
            );
        if (dst != 0xFFu) {
            writeReg(dst, res);
        }
    }

    if (outReg < 0) return Vec4f(1.0f, 1.0f, 1.0f, 1.0f);
    return readReg(static_cast<uint32_t>(outReg));
}

PBRT_HD bool ReadGraphRegChecked(const GpuProceduralResources* procRes, uint32_t liveRegCount,
                                 uint32_t threadSlot, const ProcRegBank8& bank,
#if !defined(__CUDA_ARCH__)
                                 const Vec4f* hostScratch,
#endif
                                 int16_t reg, Vec4f* outVal) {
    if (reg < 0) return false;
    uint32_t r = static_cast<uint32_t>(reg);
    if (liveRegCount <= 8u) {
        *outVal = ReadProcReg8(bank, r);
        return true;
    }
#if defined(__CUDA_ARCH__)
    if (procRes != nullptr && procRes->scratchSlots != nullptr && r < procRes->maxLiveRegs &&
        r < procRes->scratchStride && procRes->scratchSlotCount > 0u) {
        uint32_t clampedSlot = (threadSlot < procRes->scratchSlotCount)
                                   ? threadSlot
                                   : (threadSlot % procRes->scratchSlotCount);
        float4 f =
            procRes->scratchSlots[static_cast<size_t>(clampedSlot) * procRes->scratchStride + r];
        *outVal = Vec4f(f.x, f.y, f.z, f.w);
        return true;
    }
    return false;
#else
    (void)procRes;
    (void)threadSlot;
    if (hostScratch != nullptr && r < liveRegCount) {
        *outVal = hostScratch[r];
        return true;
    }
    return false;
#endif
}

PBRT_D float LookupProceduralTriAoDev(const GpuProceduralResources* procRes, uint32_t origTriIdx,
                                      uint32_t canonicalInstId, bool isTwoLevel, float b1,
                                      float b2) {
    if (procRes == nullptr || procRes->hasAo == 0u || procRes->triCornerAo == nullptr ||
        procRes->triCornerAoCount == 0u) {
        return 1.0f;
    }
    uint32_t baseOffset = 0u;
    if (isTwoLevel && procRes->instAoOffsets != nullptr &&
        canonicalInstId < procRes->instAoOffsetCount) {
        baseOffset = procRes->instAoOffsets[canonicalInstId];
    }
    uint32_t aoIdx = baseOffset + origTriIdx;
    if (aoIdx >= procRes->triCornerAoCount) return 1.0f;
    return UnpackAndInterpolateTriCornerAo(procRes->triCornerAo[aoIdx], b1, b2);
}

PBRT_D float EvalProceduralOpacityDev(const GpuProceduralResources* procRes, uint32_t matId,
                                      Point3f pref, Point3f worldPos, Normal3f ng, Normal3f objNg,
                                      const float* instW2o, Vec2f uv, Vec2f uv1,
                                      const cudaTextureObject_t* gpuTextures,
                                      uint32_t gpuTextureCount,
                                      const GpuTextureExtResources* gpuTexExtRes,
                                      uint32_t threadSlot, float fallbackOpacity) {
#if defined(__CUDA_ARCH__)
    if (procRes == nullptr || procRes->graphs == nullptr || procRes->matToGraph == nullptr ||
        matId >= procRes->matToGraphCount) {
        return fallbackOpacity;
    }
    int32_t gIdx = procRes->matToGraph[matId];
    if (gIdx < 0 || static_cast<uint32_t>(gIdx) >= procRes->graphCount) {
        return fallbackOpacity;
    }
    const GpuProceduralGraphDesc& desc = procRes->graphs[gIdx];
    if ((desc.flags & kProcGraphFlagHasOpacity) == 0u || desc.opacityOpCount == 0u ||
        desc.opacityOutReg < 0) {
        return fallbackOpacity;
    }
    ProcRegBank8 bank;
    Vec4f v = EvalProceduralSubgraphRange(procRes, desc.opacityOpStart, desc.opacityOpCount,
                                          desc.liveRegCount, desc.opacityOutReg, threadSlot, pref,
                                          worldPos, ng, objNg, instW2o, ng, Vec3f(ng), uv, uv1,
                                          make_float4(0.0f, 0.0f, 0.0f, 0.0f), 0.0f, 0.0f, 1.0f,
                                          gpuTextures, gpuTextureCount, gpuTexExtRes, &bank);
    float alpha = ((desc.flags & kProcGraphFlagOpacityAlphaW) != 0u) ? v.w : v.x;
    return Clamp(alpha, 0.0f, 1.0f);
#else
    (void)procRes;
    (void)matId;
    (void)pref;
    (void)worldPos;
    (void)ng;
    (void)objNg;
    (void)instW2o;
    (void)uv;
    (void)uv1;
    (void)gpuTextures;
    (void)gpuTextureCount;
    (void)gpuTexExtRes;
    (void)threadSlot;
    return fallbackOpacity;
#endif
}

struct ProcShaderHitCtx {
    Point3f p;
    Point3f pref;
    Normal3f ng;
    Normal3f objNg;
    Normal3f ns;
    Vec3f wo;
    Vec2f uv;
    float4 uvGrad;
    float worldFootprint;
    float curv;
    float ao;
    float matNormalScale;
    float bitangentSign;
    uint32_t dpduOct;
    uint32_t matId;
    uint32_t threadSlot;
    Vec2f uv1;
    Vec3f e1World;
    Vec3f e2World;
    Vec2f duv1;
    Vec2f duv2;
    float w2o[12];
    uint8_t hasTangent;
    uint8_t hasInst;
    uint16_t padCtx0 = 0u;
    uint32_t padCtx1 = 0u;
    uint32_t padCtx2 = 0u;
    uint32_t padCtx3 = 0u;
};

PBRT_D_NOINLINE void EvalProceduralMaterialToResolvedDev(const GpuProceduralResources* procRes,
                                                         const cudaTextureObject_t* gpuTextures,
                                                         uint32_t gpuTextureCount,
                                                         const GpuTextureExtResources* gpuTexExtRes,
                                                         ProcShaderHitCtx* ctx,
                                                         GpuResolvedProcMat* outResolved) {
#if defined(__CUDA_ARCH__)
    if (outResolved == nullptr || ctx == nullptr || procRes == nullptr ||
        procRes->graphs == nullptr || procRes->matToGraph == nullptr ||
        ctx->matId >= procRes->matToGraphCount) {
        return;
    }
    int32_t gIdx = procRes->matToGraph[ctx->matId];
    if (gIdx < 0 || static_cast<uint32_t>(gIdx) >= procRes->graphCount) {
        return;
    }
    const GpuProceduralGraphDesc& desc = procRes->graphs[gIdx];
    if (desc.opCount == 0u || desc.opStart + desc.opCount > procRes->opCount) {
        return;
    }

    const Point3f p = ctx->p;
    const Point3f pref = ctx->pref;
    const Normal3f ng = ctx->ng;
    const Normal3f objNg = ctx->objNg;
    const Vec3f wo = ctx->wo;
    const Vec2f uv = ctx->uv;
    const Vec2f uv1 = ctx->uv1;
    const float4 uvGrad = ctx->uvGrad;
    const float worldFootprint = ctx->worldFootprint;
    const float curv = ctx->curv;
    const float ao = ctx->ao;
    const float matNormalScale = ctx->matNormalScale;
    const float bitangentSign = ctx->bitangentSign;
    const uint32_t threadSlot = ctx->threadSlot;
    const bool hasInst = (ctx->hasInst != 0u);
    const float* w2oPtr = hasInst ? ctx->w2o : nullptr;

    outResolved->albedoReplace = ((desc.flags & kProcGraphFlagAlbedoReplace) != 0u) ? 1u : 0u;
    const bool hasBump = ((desc.flags & kProcGraphFlagHasBump) != 0u && desc.bumpOpCount > 0u &&
                          desc.bumpOutReg >= 0);
    const int passCount = hasBump ? 4 : 1;

    Normal3f ns = ctx->ns;
    Vec3f dpdu = (ctx->hasTangent != 0u) ? DecodeOctUnit(ctx->dpduOct) : Vec3f(0.0f);
    Vec3f T(0.0f);
    Vec3f B(0.0f);
    Vec3f objT(0.0f);
    Vec3f objB(0.0f);
    Vec2f duvT(1.0f, 0.0f);
    Vec2f duvB(0.0f, 1.0f);
    float eps = 0.0f;
    float h0 = 0.0f;
    float hT = 0.0f;
    float hB = 0.0f;

    ProcRegBank8 bank;
    for (int pass = 0; pass < passCount; ++pass) {
        Point3f evalPref = pref;
        Point3f evalP = p;
        Vec2f evalUv = uv;
        uint32_t opStart = desc.opStart;
        uint32_t opCount = desc.opCount;
        int32_t outReg = -1;

        if (pass > 0) {
            opStart = desc.bumpOpStart;
            opCount = desc.bumpOpCount;
            outReg = desc.bumpOutReg;
            if (pass == 2) {
                evalPref = pref + objT * eps;
                evalP = p + T * eps;
                evalUv = uv + duvT * eps;
            } else if (pass == 3) {
                evalPref = pref + objB * eps;
                evalP = p + B * eps;
                evalUv = uv + duvB * eps;
            }
        }

        Vec4f res = EvalProceduralSubgraphRange(
            procRes, opStart, opCount, desc.liveRegCount, outReg, threadSlot, evalPref, evalP, ng,
            objNg, w2oPtr, ns, wo, evalUv, uv1, uvGrad, worldFootprint, curv, ao, gpuTextures,
            gpuTextureCount, gpuTexExtRes, &bank);

        if (pass == 0) {
            Vec4f v{};
            if (ReadGraphRegChecked(procRes, desc.liveRegCount, threadSlot, bank,
                                    desc.channelReg[0], &v)) {
                outResolved->albedo = Max(Vec3f(v.x, v.y, v.z), Vec3f(0.0f));
                outResolved->channelMask |= (1u << 0u);
            }
            if (ReadGraphRegChecked(procRes, desc.liveRegCount, threadSlot, bank,
                                    desc.channelReg[1], &v)) {
                outResolved->roughness = Clamp(v.x, 0.02f, 1.0f);
                outResolved->channelMask |= (1u << 1u);
            }
            if (ReadGraphRegChecked(procRes, desc.liveRegCount, threadSlot, bank,
                                    desc.channelReg[2], &v)) {
                outResolved->metallic = Clamp(v.x, 0.0f, 1.0f);
                outResolved->channelMask |= (1u << 2u);
            }
            if (ReadGraphRegChecked(procRes, desc.liveRegCount, threadSlot, bank,
                                    desc.channelReg[6], &v)) {
                float alpha = ((desc.flags & kProcGraphFlagOpacityAlphaW) != 0u) ? v.w : v.x;
                outResolved->opacity = Clamp(alpha, 0.0f, 1.0f);
                outResolved->channelMask |= (1u << 6u);
            }
            if (ReadGraphRegChecked(procRes, desc.liveRegCount, threadSlot, bank,
                                    desc.channelReg[7], &v)) {
                outResolved->procEmit = Max(Vec3f(v.x, v.y, v.z), Vec3f(0.0f));
                outResolved->channelMask |= (1u << 7u);
            }
            if (ReadGraphRegChecked(procRes, desc.liveRegCount, threadSlot, bank,
                                    desc.channelReg[8], &v)) {
                outResolved->clearcoat = Clamp(v.x, 0.0f, 1.0f);
                outResolved->channelMask |= (1u << 8u);
            }
            if (ReadGraphRegChecked(procRes, desc.liveRegCount, threadSlot, bank,
                                    desc.channelReg[9], &v)) {
                outResolved->clearcoatRoughness = Clamp(v.x, 0.02f, 1.0f);
                outResolved->channelMask |= (1u << 9u);
            }
            if (ReadGraphRegChecked(procRes, desc.liveRegCount, threadSlot, bank,
                                    desc.channelReg[10], &v)) {
                outResolved->sheenColor = Max(Vec3f(v.x, v.y, v.z), Vec3f(0.0f));
                outResolved->channelMask |= (1u << 10u);
            }
            if (ReadGraphRegChecked(procRes, desc.liveRegCount, threadSlot, bank,
                                    desc.channelReg[11], &v)) {
                outResolved->sheenRoughness = Clamp(v.x, 0.02f, 1.0f);
                outResolved->channelMask |= (1u << 11u);
            }
            if (ReadGraphRegChecked(procRes, desc.liveRegCount, threadSlot, bank,
                                    desc.channelReg[12], &v)) {
                outResolved->iridescence = Clamp(v.x, 0.0f, 1.0f);
                outResolved->channelMask |= (1u << 12u);
            }
            if (ReadGraphRegChecked(procRes, desc.liveRegCount, threadSlot, bank,
                                    desc.channelReg[13], &v)) {
                outResolved->iridescenceThicknessNm = fmaxf(0.0f, v.x);
                outResolved->channelMask |= (1u << 13u);
            }
            if (ReadGraphRegChecked(procRes, desc.liveRegCount, threadSlot, bank,
                                    desc.channelReg[14], &v)) {
                outResolved->sssMeanFreePath = Max(Vec3f(v.x, v.y, v.z), Vec3f(1e-4f));
                outResolved->channelMask |= (1u << 14u);
            }
            float nScale = (matNormalScale > 0.0f) ? matNormalScale : 1.0f;
            if (ReadGraphRegChecked(procRes, desc.liveRegCount, threadSlot, bank,
                                    desc.channelReg[4], &v)) {
                if ((desc.flags & kProcGraphFlagNormalWorldSpace) != 0u) {
                    Normal3f nw(v.x, v.y, v.z);
                    if (LengthSquared(nw) > 1e-8f) {
                        Normal3f nsWorld = Normalize(nw);
                        if (nScale < 1.0f) {
                            nsWorld = Normalize(Lerp(nScale, ns, nsWorld));
                        }
                        if (Dot(nsWorld, ng) * Dot(ns, ng) > 0.0f) {
                            ns = nsWorld;
                        }
                    }
                } else {
                    Vec3f nTS(v.x * nScale, v.y * nScale, v.z);
                    if (LengthSquared(nTS) > 1e-8f) {
                        nTS = Normalize(nTS);
                        Frame nf = Frame::FromZAndTangent(ns, dpdu);
                        Normal3f nsMap = Normal3f(Normalize(
                            nf.x * nTS.x + (nf.y * bitangentSign) * nTS.y + nf.z * nTS.z));
                        if (Dot(nsMap, ng) * Dot(ns, ng) > 0.0f) {
                            ns = nsMap;
                        }
                    }
                }
            }
            if (hasBump) {
                Frame bf = Frame::FromZAndTangent(ns, dpdu);
                T = bf.x;
                B = bf.y * bitangentSign;
                objT = hasInst ? TransformVector3x4(w2oPtr, T) : T;
                objB = hasInst ? TransformVector3x4(w2oPtr, B) : B;
                Vec3f nPlane = Cross(ctx->e1World, ctx->e2World);
                float n2 = Dot(nPlane, nPlane);
                if (n2 > 1e-16f) {
                    float invN2 = 1.0f / n2;
                    Vec3f dAlphaDp = Cross(ctx->e2World, nPlane) * invN2;
                    Vec3f dBetaDp = Cross(nPlane, ctx->e1World) * invN2;
                    Vec3f gradU = dAlphaDp * ctx->duv1.x + dBetaDp * ctx->duv2.x;
                    Vec3f gradV = dAlphaDp * ctx->duv1.y + dBetaDp * ctx->duv2.y;
                    if (LengthSquared(gradU) > 1e-16f || LengthSquared(gradV) > 1e-16f) {
                        duvT = Vec2f(Dot(gradU, T), Dot(gradV, T));
                        duvB = Vec2f(Dot(gradU, B), Dot(gradV, B));
                    }
                }
                eps = Clamp(0.25f * fmaxf(worldFootprint, 4e-3f), 5e-4f, 0.02f);
            }
        } else if (pass == 1) {
            h0 = res.x;
        } else if (pass == 2) {
            hT = res.x;
        } else {
            hB = res.x;
        }
    }

    if (hasBump) {
        float dhT = (hT - h0) / eps;
        float dhB = (hB - h0) / eps;
        Normal3f nsBump = Normalize(ns - Normal3f(desc.bumpStrength * (dhT * T + dhB * B)));
        if (Dot(nsBump, ng) * Dot(ns, ng) > 0.0f) {
            ns = nsBump;
        }
    }

    ctx->ns = ns;
#else
    (void)procRes;
    (void)gpuTextures;
    (void)gpuTextureCount;
    (void)gpuTexExtRes;
    (void)ctx;
    (void)outResolved;
#endif
}

} // namespace pbrt
