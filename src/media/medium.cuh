#pragma once

#include "accel/bvh_common.cuh"
#include "core/math.cuh"
#include "materials/sss.cuh"
#include "media/phase.cuh"
#include "sampling/alias_table.cuh"
#include "spectral/spectrum.cuh"

#if defined(__CUDA_ARCH__)
#include <cuda_fp16.h>
#endif

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

namespace pbrt {

enum class MediumType : uint32_t {
    kHomogeneous = 0u,
    kHeterogeneousGrid = 1u,
};

inline constexpr uint32_t kMajorantCoarseDim = 4u;
inline constexpr uint32_t kMajorantCoarseVoxels =
    kMajorantCoarseDim * kMajorantCoarseDim * kMajorantCoarseDim;
inline constexpr uint32_t kMajorantGridDim = 16u;
inline constexpr uint32_t kMajorantGridVoxels =
    kMajorantGridDim * kMajorantGridDim * kMajorantGridDim;
inline constexpr uint32_t kVolumeBrickDim = 8u;
inline constexpr uint32_t kVolumeBrickPaddedDim = 9u;
inline constexpr uint32_t kVolumeBrickStride =
    kVolumeBrickPaddedDim * kVolumeBrickPaddedDim * kVolumeBrickPaddedDim;

struct alignas(16) GpuMedium {
    Vec3f sigmaA{0.0f};
    float g = 0.0f;
    Vec3f sigmaS{0.0f};
    float densityScale = 1.0f;
    Vec3f emission{0.0f};
    uint32_t type = 0u;
    Point3f bMin{-1e6f, -1e6f, -1e6f};
    uint32_t isBounded = 0u;
    Point3f bMax{1e6f, 1e6f, 1e6f};
    float maxDist = kInfinity;
    int32_t volumeIdx = -1;
    int32_t transformIdx = -1;
    float velocityScale = 0.0f;
    float majorantSigmaT = 0.0f;
    float blackbodyTempScale = 2800.0f;
    float blackbodyIntensity = 0.0f;
    uint32_t gridDim = kMajorantGridDim;
    int32_t sigmaASpdId = -1;
    uint32_t isMeshBounded = 0u; // 0 = global/AABB medium, 1 = mesh-bounded (via MediumStack)
    uint32_t priority = 10u;     // Nested medium/dielectric priority (higher wins)
    uint32_t phaseType = 0u;     // PhaseFunctionType
    float phaseG2 = -0.3f;       // Secondary HG g or Draine g_D
    float phaseBlend = 0.5f;     // Dual-HG / HG-Draine blend weight
    float phaseAlpha = 10.0f;    // Draine alpha or Mie droplet diameter (microns)
    uint32_t padMed0 = 0u;
    uint32_t padMed1 = 0u;
};
static_assert(sizeof(GpuMedium) == 144, "GpuMedium must be 144 bytes");
static_assert(alignof(GpuMedium) == 16, "GpuMedium must be 16-byte aligned");

PBRT_HD PhaseParams BuildPhaseParams(const GpuMedium& med, float gLocal) {
    PhaseParams p{};
    p.type = med.phaseType;
    p.g = gLocal;
    p.g2 = med.phaseG2;
    p.blend = med.phaseBlend;
    p.alpha = med.phaseAlpha;
    return p;
}

struct alignas(16) GpuEmissiveVolCell {
    uint32_t mediumIdx = 0u;
    uint32_t cellIdx = 0u; // (cz * 16 + cy) * 16 + cx
    float worldVolume = 0.0f;
    float power = 0.0f;
};
static_assert(sizeof(GpuEmissiveVolCell) == 16, "GpuEmissiveVolCell must be 16 bytes");
static_assert(alignof(GpuEmissiveVolCell) == 16, "GpuEmissiveVolCell must be 16-byte aligned");

struct alignas(16) GpuMediumTransform {
    float worldToLocal[12];
    float localToWorld[12];
};
static_assert(sizeof(GpuMediumTransform) == 96, "GpuMediumTransform must be 96 bytes");
static_assert(alignof(GpuMediumTransform) == 16, "GpuMediumTransform must be 16-byte aligned");

struct alignas(16) GpuSparseVolumeDesc {
    uint32_t nx = 0u;
    uint32_t ny = 0u;
    uint32_t nz = 0u;
    uint32_t bx = 0u;
    uint32_t by = 0u;
    uint32_t bz = 0u;
    int32_t densityTableOffset = -1;
    int32_t tempTableOffset = -1;
    int32_t albedoTableOffset = -1;
    int32_t velocityTableOffset = -1;
    int32_t gTableOffset = -1;
    float densityValScale = 1.0f;
    float tempValScale = 1.0f;
    float albedoValScale = 1.0f;
    float velocityValScale = 1.0f;
    float gValScale = 1.0f;
    uint32_t majorantCoarseOffset = 0u;
    uint32_t majorantFineOffset = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
};
static_assert(sizeof(GpuSparseVolumeDesc) == 80, "GpuSparseVolumeDesc must be 80 bytes");
static_assert(alignof(GpuSparseVolumeDesc) == 16, "GpuSparseVolumeDesc must be 16-byte aligned");

struct alignas(16) GpuVolumeResources {
    const GpuSparseVolumeDesc* sparseVolumes = nullptr;
    const int32_t* brickTables = nullptr;
    const uint16_t* brickPool = nullptr;
    const GpuMediumTransform* transforms = nullptr;
    const float* majorants = nullptr;
    const GpuEmissiveVolCell* emissiveCells = nullptr;
    const AliasEntry* emissiveAlias = nullptr;
    uint32_t sparseVolumeCount = 0u;
    uint32_t transformCount = 0u;
    int32_t cameraMediumId = -1;
    uint32_t hasInterfaceMaterials = 0u;
    uint32_t hasMeshBoundedMedia = 0u;
    uint32_t emissiveCellCount = 0u;
    float emissiveTotalPower = 0.0f;
    uint32_t padVolRes0 = 0u;
    uint32_t padVolRes1 = 0u;
    uint32_t padVolRes2 = 0u;
};
static_assert(sizeof(GpuVolumeResources) == 96, "GpuVolumeResources must be 96 bytes");
static_assert(alignof(GpuVolumeResources) == 16, "GpuVolumeResources must be 16-byte aligned");

PBRT_HD float SafeMediumExp(float sigma, float dist) {
    if (sigma <= 0.0f) return 1.0f;
    if (!isfinite(dist) || dist >= 1e15f) return 0.0f;
    return expf(-sigma * dist);
}

PBRT_HD GpuMedium MakeHomogeneousMedium(const Vec3f& sigmaA, const Vec3f& sigmaS, float g,
                                        float maxDist = kInfinity,
                                        const Vec3f& emission = Vec3f(0.0f)) {
    GpuMedium m{};
    m.sigmaA = sigmaA;
    m.sigmaS = sigmaS;
    m.g = Clamp(g, -0.99f, 0.99f);
    m.emission = emission;
    m.type = static_cast<uint32_t>(MediumType::kHomogeneous);
    m.isBounded = 0u;
    m.maxDist = isfinite(maxDist) ? fmaxf(0.01f, maxDist) : kInfinity;
    m.densityScale = 1.0f;
    return m;
}

PBRT_HD GpuMedium MakeBoundedHomogeneousMedium(const Point3f& bMin, const Point3f& bMax,
                                               const Vec3f& sigmaA, const Vec3f& sigmaS, float g,
                                               const Vec3f& emission = Vec3f(0.0f)) {
    GpuMedium m = MakeHomogeneousMedium(sigmaA, sigmaS, g, kInfinity, emission);
    m.bMin = bMin;
    m.bMax = bMax;
    m.isBounded = 1u;
    return m;
}

PBRT_HD GpuMedium MakeMeshBoundedHomogeneousMedium(const Vec3f& sigmaA, const Vec3f& sigmaS,
                                                   float g, const Vec3f& emission = Vec3f(0.0f),
                                                   uint32_t priority = 10u) {
    GpuMedium m = MakeHomogeneousMedium(sigmaA, sigmaS, g, 1e4f, emission);
    m.isBounded = 0u;
    m.isMeshBounded = 1u;
    m.priority = priority;
    return m;
}

PBRT_HD GpuMediumTransform MakeIdentityMediumTransform() {
    GpuMediumTransform xf{};
    for (int i = 0; i < 12; ++i) {
        float v = (i == 0 || i == 5 || i == 10) ? 1.0f : 0.0f;
        xf.worldToLocal[i] = v;
        xf.localToWorld[i] = v;
    }
    return xf;
}

PBRT_HD Point3f MediumLocalToWorldPoint(const GpuMediumTransform& xf, const Point3f& pLocal) {
    return TransformPoint3x4(xf.localToWorld, pLocal);
}

PBRT_HD float VolumeHalfToFloat(uint16_t h) {
#if defined(__CUDA_ARCH__)
    return __half2float(__ushort_as_half(h));
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t fBits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            fBits = sign;
        } else {
            exp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1u;
                --exp;
            }
            mant &= 0x03FFu;
            fBits = sign | (exp << 23u) | (mant << 13u);
        }
    } else if (exp == 31u) {
        fBits = sign | 0x7F800000u | (mant << 13u);
    } else {
        fBits = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &fBits, sizeof(float));
    return out;
#endif
}

PBRT_HD uint16_t VolumeFloatToHalf(float f) {
#if defined(__CUDA_ARCH__)
    return __half_as_ushort(__float2half_rn(f));
#else
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(float));
    uint32_t sign = (bits >> 16u) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t roundBit = 1u << (shift - 1u);
        uint32_t hMant = (mant + roundBit + ((mant >> shift) & 1u) - 1u) >> shift;
        return static_cast<uint16_t>(sign | hMant);
    }
    if (exp >= 31) {
        if (exp == 128 + 15 && mant != 0u) {
            return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13u));
        }
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    uint32_t round = mant + 0x00000FFFu + ((mant >> 13u) & 1u);
    if ((round & 0x00800000u) != 0u) {
        round = 0u;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | (round >> 13u));
#endif
}

PBRT_HD float SampleSparseBrickTrilinear(const uint16_t* brickPool, int32_t brickIdx, uint32_t lx,
                                         uint32_t ly, uint32_t lz, float fx, float fy, float fz) {
    const uint16_t* b = brickPool + static_cast<size_t>(brickIdx) * kVolumeBrickStride;
    const uint32_t base = (lz * kVolumeBrickPaddedDim + ly) * kVolumeBrickPaddedDim + lx;
    float c000 = VolumeHalfToFloat(b[base]);
    float c100 = VolumeHalfToFloat(b[base + 1u]);
    float c010 = VolumeHalfToFloat(b[base + 9u]);
    float c110 = VolumeHalfToFloat(b[base + 10u]);
    float c001 = VolumeHalfToFloat(b[base + 81u]);
    float c101 = VolumeHalfToFloat(b[base + 82u]);
    float c011 = VolumeHalfToFloat(b[base + 90u]);
    float c111 = VolumeHalfToFloat(b[base + 91u]);
    float x00 = c000 + fx * (c100 - c000);
    float x10 = c010 + fx * (c110 - c010);
    float x01 = c001 + fx * (c101 - c001);
    float x11 = c011 + fx * (c111 - c011);
    float y0 = x00 + fy * (x10 - x00);
    float y1 = x01 + fy * (x11 - x01);
    return y0 + fz * (y1 - y0);
}

PBRT_HD float SampleSparseVolumeScalar(const GpuSparseVolumeDesc& desc, const int32_t* brickTables,
                                       const uint16_t* brickPool, int32_t tableOffset,
                                       float valScale, const Vec3f& uvw) {
    if (tableOffset < 0 || brickTables == nullptr || brickPool == nullptr || desc.nx == 0u ||
        desc.ny == 0u || desc.nz == 0u || desc.bx == 0u || desc.by == 0u || desc.bz == 0u) {
        return 0.0f;
    }
    float gx =
        Clamp(uvw.x * static_cast<float>(desc.nx) - 0.5f, 0.0f, static_cast<float>(desc.nx - 1u));
    float gy =
        Clamp(uvw.y * static_cast<float>(desc.ny) - 0.5f, 0.0f, static_cast<float>(desc.ny - 1u));
    float gz =
        Clamp(uvw.z * static_cast<float>(desc.nz) - 0.5f, 0.0f, static_cast<float>(desc.nz - 1u));
    uint32_t ix = static_cast<uint32_t>(floorf(gx));
    uint32_t iy = static_cast<uint32_t>(floorf(gy));
    uint32_t iz = static_cast<uint32_t>(floorf(gz));
    float fx = gx - static_cast<float>(ix);
    float fy = gy - static_cast<float>(iy);
    float fz = gz - static_cast<float>(iz);
    uint32_t bcz = iz >> 3u;
    if (bcz >= desc.bz) bcz = desc.bz - 1u;
    uint32_t bIdx = (bcz * desc.by + (iy >> 3u)) * desc.bx + (ix >> 3u);
    int32_t brick = brickTables[static_cast<size_t>(tableOffset) + bIdx];
    if (brick < 0) return 0.0f;
    return SampleSparseBrickTrilinear(brickPool, brick, ix & 7u, iy & 7u, iz & 7u, fx, fy, fz) *
           valScale;
}

PBRT_HD Vec3f SampleSparseVolumeVec3(const GpuSparseVolumeDesc& desc, const int32_t* brickTables,
                                     const uint16_t* brickPool, int32_t tableOffset, float valScale,
                                     const Vec3f& uvw) {
    if (tableOffset < 0 || brickTables == nullptr || brickPool == nullptr || desc.nx == 0u ||
        desc.ny == 0u || desc.nz == 0u || desc.bx == 0u || desc.by == 0u || desc.bz == 0u) {
        return Vec3f(0.0f);
    }
    float gx =
        Clamp(uvw.x * static_cast<float>(desc.nx) - 0.5f, 0.0f, static_cast<float>(desc.nx - 1u));
    float gy =
        Clamp(uvw.y * static_cast<float>(desc.ny) - 0.5f, 0.0f, static_cast<float>(desc.ny - 1u));
    float gz =
        Clamp(uvw.z * static_cast<float>(desc.nz) - 0.5f, 0.0f, static_cast<float>(desc.nz - 1u));
    uint32_t ix = static_cast<uint32_t>(floorf(gx));
    uint32_t iy = static_cast<uint32_t>(floorf(gy));
    uint32_t iz = static_cast<uint32_t>(floorf(gz));
    float fx = gx - static_cast<float>(ix);
    float fy = gy - static_cast<float>(iy);
    float fz = gz - static_cast<float>(iz);
    uint32_t bcz = iz >> 3u;
    if (bcz >= desc.bz) bcz = desc.bz - 1u;
    uint32_t bIdx = (bcz * desc.by + (iy >> 3u)) * desc.bx + (ix >> 3u);
    int32_t brick = brickTables[static_cast<size_t>(tableOffset) + bIdx];
    if (brick < 0) return Vec3f(0.0f);
    uint32_t lx = ix & 7u;
    uint32_t ly = iy & 7u;
    uint32_t lz = iz & 7u;
    return Vec3f(
        SampleSparseBrickTrilinear(brickPool, brick + 0, lx, ly, lz, fx, fy, fz) * valScale,
        SampleSparseBrickTrilinear(brickPool, brick + 1, lx, ly, lz, fx, fy, fz) * valScale,
        SampleSparseBrickTrilinear(brickPool, brick + 2, lx, ly, lz, fx, fy, fz) * valScale);
}

PBRT_HD Vec3f AdvectVolumeUVW(const GpuSparseVolumeDesc& desc, const int32_t* brickTables,
                              const uint16_t* brickPool, const GpuMedium& med, const Vec3f& uvw,
                              float rayTime) {
    if (desc.velocityTableOffset < 0 || med.velocityScale == 0.0f || rayTime == 0.0f) {
        return uvw;
    }
    Vec3f vel = SampleSparseVolumeVec3(desc, brickTables, brickPool, desc.velocityTableOffset,
                                       desc.velocityValScale, uvw);
    Vec3f diag = Max(Vec3f(1e-6f), med.bMax - med.bMin);
    float dt = med.velocityScale * rayTime;
    return Vec3f(Clamp(uvw.x - (vel.x / diag.x) * dt, 0.0f, 1.0f),
                 Clamp(uvw.y - (vel.y / diag.y) * dt, 0.0f, 1.0f),
                 Clamp(uvw.z - (vel.z / diag.z) * dt, 0.0f, 1.0f));
}

PBRT_HD bool IntersectMediumAABB(const Point3f& o, const Vec3f& d, float tMax, const GpuMedium& med,
                                 float* tEnter, float* tExit,
                                 const GpuMediumTransform* transforms = nullptr) {
    if (med.isBounded == 0u) {
        float t1 = (med.maxDist > 0.0f && med.maxDist < 1e20f) ? fminf(tMax, med.maxDist) : tMax;
        if (t1 <= 1e-5f) return false;
        *tEnter = 0.0f;
        *tExit = t1;
        return true;
    }

    Point3f oLocal = o;
    Vec3f dLocal = d;
    if (med.transformIdx >= 0 && transforms != nullptr) {
        const GpuMediumTransform& xf = transforms[med.transformIdx];
        oLocal = TransformPoint3x4(xf.worldToLocal, o);
        dLocal = TransformVector3x4(xf.worldToLocal, d);
    }

    float tMin = 0.0f;
    float tMaxLocal = tMax;
    const float org[3] = {oLocal.x, oLocal.y, oLocal.z};
    const float dir[3] = {dLocal.x, dLocal.y, dLocal.z};
    const float bmin[3] = {med.bMin.x, med.bMin.y, med.bMin.z};
    const float bmax[3] = {med.bMax.x, med.bMax.y, med.bMax.z};
    for (int i = 0; i < 3; ++i) {
        if (fabsf(dir[i]) < 1e-8f) {
            if (org[i] < bmin[i] || org[i] > bmax[i]) return false;
        } else {
            float invD = 1.0f / dir[i];
            float t0 = (bmin[i] - org[i]) * invD;
            float t1 = (bmax[i] - org[i]) * invD;
            if (t0 > t1) {
                float tmp = t0;
                t0 = t1;
                t1 = tmp;
            }
            tMin = fmaxf(tMin, t0);
            tMaxLocal = fminf(tMaxLocal, t1);
            if (tMin >= tMaxLocal) return false;
        }
    }
    if (tMaxLocal <= tMin + 1e-5f) return false;
    *tEnter = tMin;
    *tExit = tMaxLocal;
    return true;
}

PBRT_HD bool IntersectActiveMediumInterval(const Point3f& o, const Vec3f& d, float tMax,
                                           const GpuMedium& med, bool isFromStack, float* tEnter,
                                           float* tExit,
                                           const GpuMediumTransform* transforms = nullptr) {
    if (isFromStack && static_cast<MediumType>(med.type) == MediumType::kHomogeneous) {
        float t1 = tMax;
        if (!(tMax < 1e20f) && med.maxDist > 0.0f && med.maxDist < 1e20f) {
            t1 = med.maxDist;
        }
        if (t1 <= 1e-6f) return false;
        *tEnter = 0.0f;
        *tExit = t1;
        return true;
    }
    return IntersectMediumAABB(o, d, tMax, med, tEnter, tExit, transforms);
}

PBRT_HD Vec3f WorldToVolumeUVW(const Point3f& p, const GpuMedium& med,
                               const GpuMediumTransform* transforms = nullptr) {
    Point3f pLocal = p;
    if (med.transformIdx >= 0 && transforms != nullptr) {
        pLocal = TransformPoint3x4(transforms[med.transformIdx].worldToLocal, p);
    }
    Vec3f diag = Max(Vec3f(1e-6f), med.bMax - med.bMin);
    return Vec3f(Clamp((pLocal.x - med.bMin.x) / diag.x, 0.0f, 1.0f),
                 Clamp((pLocal.y - med.bMin.y) / diag.y, 0.0f, 1.0f),
                 Clamp((pLocal.z - med.bMin.z) / diag.z, 0.0f, 1.0f));
}

// True physical Planck spectral radiance B_lambda(T) in FP32-safe units (10^-5 W/(sr*m^2*um))
PBRT_HD float BlackbodyPlanckSpectral(float lambdaNm, float tempK) {
    if (tempK < 600.0f || lambdaNm < 100.0f) return 0.0f;
    float T = Clamp(tempK, 600.0f, 25000.0f);
    float lamUm = lambdaNm * 1e-3f;
    float l2 = lamUm * lamUm;
    float l5 = l2 * l2 * lamUm;
    constexpr float kC1 = 1.19104297e8f; // 2*h*c^2 in W*um^4/(sr*m^2)
    constexpr float kC2 = 14387.7688f;   // h*c/k_B in um*K
    float x = kC2 / (lamUm * T);
    if (x > 80.0f) return 0.0f;
    float denom = l5 * (expf(x) - 1.0f);
    return (denom > 1e-20f) ? ((kC1 / denom) * 1e-5f) : 0.0f;
}

// 16-point CIE 1931 quadrature of physical Planck law over [380, 720] nm, matching HWSS spectral
PBRT_HD Vec3f BlackbodyPlanckRGB(float tempK) {
    if (tempK < 600.0f) return Vec3f(0.0f);
    static constexpr float kCie16X[16] = {0.0004020f, 0.0117080f, 0.0587412f, 0.0607897f,
                                          0.0263555f, 0.0012811f, 0.0107839f, 0.0518643f,
                                          0.1161597f, 0.1785975f, 0.1987194f, 0.1458609f,
                                          0.0668381f, 0.0191209f, 0.0034150f, 0.0003808f};
    static constexpr float kCie16Y[16] = {0.0001216f, 0.0006117f, 0.0025067f, 0.0083701f,
                                          0.0229488f, 0.0569134f, 0.1329398f, 0.1888095f,
                                          0.1966394f, 0.1696331f, 0.1176943f, 0.0642052f,
                                          0.0270190f, 0.0086795f, 0.0021199f, 0.0003932f};
    static constexpr float kCie16Z[16] = {0.0047363f, 0.0561348f, 0.3397002f, 0.3798175f,
                                          0.2194816f, 0.0693748f, 0.0207425f, 0.0045936f,
                                          0.0007181f, 0.0000792f, 0.0000062f, 0.0000003f,
                                          0.0000000f, 0.0000000f, 0.0000000f, 0.0000000f};
    constexpr int kSamples = 16;
    constexpr float kStep = kLambdaSpan / static_cast<float>(kSamples);
    Vec3f xyz(0.0f);
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (int i = 0; i < kSamples; ++i) {
        float lam = kLambdaMin + (static_cast<float>(i) + 0.5f) * kStep;
        float b = BlackbodyPlanckSpectral(lam, tempK);
        xyz.x += b * kCie16X[i];
        xyz.y += b * kCie16Y[i];
        xyz.z += b * kCie16Z[i];
    }
    return Max(XYZToLinearRGB(xyz), Vec3f(0.0f));
}

PBRT_HD Vec3f BlackbodyRGB(float tempK) {
    return BlackbodyPlanckRGB(tempK);
}

PBRT_HD uint32_t MediumNextLcg(uint32_t& state) {
    state = state * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

PBRT_HD float MediumRand01(uint32_t& state) {
    return static_cast<float>(MediumNextLcg(state) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

PBRT_HD_NOINLINE float4 SampleSparseDensityAlbedo(const GpuVolumeResources* vr,
                                                  const GpuMedium& med, Point3f pWorld,
                                                  float rayTime) {
    if (vr == nullptr || vr->sparseVolumes == nullptr || med.volumeIdx < 0 ||
        static_cast<uint32_t>(med.volumeIdx) >= vr->sparseVolumeCount) {
        return make_float4(1.0f, 1.0f, 1.0f, 0.0f);
    }
    const GpuMediumTransform* transforms = (vr->transformCount > 0u) ? vr->transforms : nullptr;
    const GpuSparseVolumeDesc& desc = vr->sparseVolumes[med.volumeIdx];
    Vec3f uvw = WorldToVolumeUVW(pWorld, med, transforms);
    uvw = AdvectVolumeUVW(desc, vr->brickTables, vr->brickPool, med, uvw, rayTime);
    float rho =
        fmaxf(0.0f, SampleSparseVolumeScalar(desc, vr->brickTables, vr->brickPool,
                                             desc.densityTableOffset, desc.densityValScale, uvw)) *
        med.densityScale;
    Vec3f alb(1.0f);
    if (desc.albedoTableOffset >= 0) {
        alb = Max(Vec3f(0.0f),
                  SampleSparseVolumeVec3(desc, vr->brickTables, vr->brickPool,
                                         desc.albedoTableOffset, desc.albedoValScale, uvw));
    }
    return make_float4(alb.x, alb.y, alb.z, rho);
}

PBRT_HD_NOINLINE float2 SampleSparseTempAndG(const GpuVolumeResources* vr, const GpuMedium& med,
                                             Point3f pWorld, float rayTime) {
    if (vr == nullptr || vr->sparseVolumes == nullptr || med.volumeIdx < 0 ||
        static_cast<uint32_t>(med.volumeIdx) >= vr->sparseVolumeCount) {
        return make_float2(0.0f, med.g);
    }
    const GpuMediumTransform* transforms = (vr->transformCount > 0u) ? vr->transforms : nullptr;
    const GpuSparseVolumeDesc& desc = vr->sparseVolumes[med.volumeIdx];
    if (desc.tempTableOffset < 0 && desc.gTableOffset < 0) {
        return make_float2(0.0f, med.g);
    }
    Vec3f uvw = WorldToVolumeUVW(pWorld, med, transforms);
    uvw = AdvectVolumeUVW(desc, vr->brickTables, vr->brickPool, med, uvw, rayTime);
    float temp = 0.0f;
    if (desc.tempTableOffset >= 0 && med.blackbodyIntensity > 0.0f) {
        temp = fmaxf(0.0f, SampleSparseVolumeScalar(desc, vr->brickTables, vr->brickPool,
                                                    desc.tempTableOffset, desc.tempValScale, uvw));
    }
    float gVal = med.g;
    if (desc.gTableOffset >= 0) {
        gVal = Clamp(SampleSparseVolumeScalar(desc, vr->brickTables, vr->brickPool,
                                              desc.gTableOffset, desc.gValScale, uvw),
                     -0.99f, 0.99f);
    }
    return make_float2(temp, gVal);
}

// Two-level hierarchical HDDA (4^3 coarse empty-skip -> 16^3 fine) in volume-local space.
// Returns (majNorm, tCellEnd), where majNorm is the normalized cell majorant in [0, inf).
PBRT_HD_NOINLINE float2 LookupMacroCellHDDA(Point3f o, Vec3f d, float t, float tExit,
                                            const GpuMedium& med, const GpuVolumeResources* vr) {
    Point3f oLocal = o;
    Vec3f dLocal = d;
    if (med.transformIdx >= 0 && vr != nullptr && vr->transforms != nullptr &&
        static_cast<uint32_t>(med.transformIdx) < vr->transformCount) {
        const GpuMediumTransform& xf = vr->transforms[med.transformIdx];
        oLocal = TransformPoint3x4(xf.worldToLocal, o);
        dLocal = TransformVector3x4(xf.worldToLocal, d);
    }

    Vec3f diag = Max(Vec3f(1e-6f), med.bMax - med.bMin);
    Point3f pLocal = oLocal + t * dLocal;
    Vec3f uvw(Clamp((pLocal.x - med.bMin.x) / diag.x, 0.0f, 1.0f),
              Clamp((pLocal.y - med.bMin.y) / diag.y, 0.0f, 1.0f),
              Clamp((pLocal.z - med.bMin.z) / diag.z, 0.0f, 1.0f));

    uint32_t N = (med.gridDim > 0u) ? med.gridDim : kMajorantGridDim;
    float majNorm = 1.0f;
    if (vr != nullptr && vr->majorants != nullptr && vr->sparseVolumes != nullptr &&
        med.volumeIdx >= 0 && static_cast<uint32_t>(med.volumeIdx) < vr->sparseVolumeCount) {
        const GpuSparseVolumeDesc& desc = vr->sparseVolumes[med.volumeIdx];
        constexpr float kCoarseF = static_cast<float>(kMajorantCoarseDim);
        uint32_t cix =
            static_cast<uint32_t>(Clamp(floorf(uvw.x * kCoarseF), 0.0f, kCoarseF - 1.0f));
        uint32_t ciy =
            static_cast<uint32_t>(Clamp(floorf(uvw.y * kCoarseF), 0.0f, kCoarseF - 1.0f));
        uint32_t ciz =
            static_cast<uint32_t>(Clamp(floorf(uvw.z * kCoarseF), 0.0f, kCoarseF - 1.0f));
        uint32_t coarseIdx = (ciz * kMajorantCoarseDim + ciy) * kMajorantCoarseDim + cix;
        if (vr->majorants[desc.majorantCoarseOffset + coarseIdx] <= 1e-6f) {
            N = kMajorantCoarseDim;
            majNorm = 0.0f;
        } else {
            float nf = static_cast<float>(N);
            uint32_t ix = static_cast<uint32_t>(Clamp(floorf(uvw.x * nf), 0.0f, nf - 1.0f));
            uint32_t iy = static_cast<uint32_t>(Clamp(floorf(uvw.y * nf), 0.0f, nf - 1.0f));
            uint32_t iz = static_cast<uint32_t>(Clamp(floorf(uvw.z * nf), 0.0f, nf - 1.0f));
            majNorm = vr->majorants[desc.majorantFineOffset + (iz * N + iy) * N + ix];
        }
    }

    float nf = static_cast<float>(N);
    int ix = static_cast<int>(Clamp(floorf(uvw.x * nf), 0.0f, nf - 1.0f));
    int iy = static_cast<int>(Clamp(floorf(uvw.y * nf), 0.0f, nf - 1.0f));
    int iz = static_cast<int>(Clamp(floorf(uvw.z * nf), 0.0f, nf - 1.0f));

    float invNf = 1.0f / nf;
    float tx =
        (fabsf(dLocal.x) > 1e-8f)
            ? ((med.bMin.x + static_cast<float>(dLocal.x > 0.0f ? ix + 1 : ix) * (diag.x * invNf) -
                oLocal.x) /
               dLocal.x)
            : kInfinity;
    float ty =
        (fabsf(dLocal.y) > 1e-8f)
            ? ((med.bMin.y + static_cast<float>(dLocal.y > 0.0f ? iy + 1 : iy) * (diag.y * invNf) -
                oLocal.y) /
               dLocal.y)
            : kInfinity;
    float tz =
        (fabsf(dLocal.z) > 1e-8f)
            ? ((med.bMin.z + static_cast<float>(dLocal.z > 0.0f ? iz + 1 : iz) * (diag.z * invNf) -
                oLocal.z) /
               dLocal.z)
            : kInfinity;
    float tCell = fminf(tExit, fminf(tx, fminf(ty, tz)));
    return make_float2(majNorm, fminf(tExit, fmaxf(t + 1e-4f, tCell)));
}

PBRT_HD float2 LookupMacroCellDDA(Point3f o, Vec3f d, float t, float tExit, const GpuMedium& med,
                                  const GpuVolumeResources* vr) {
    float2 h = LookupMacroCellHDDA(o, d, t, tExit, med, vr);
    return make_float2(h.x * med.majorantSigmaT, h.y);
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    Vec3f
    EvaluateMediaTransmittance(const GpuMedium* media, uint32_t mediumCount,
                               const GpuVolumeResources* volRes, const Ray& shadowRay,
                               uint32_t seed, float rayTime = 0.0f) {
    if (media == nullptr || mediumCount == 0u) return Vec3f(1.0f);

    const GpuMediumTransform* transforms =
        (volRes != nullptr && volRes->transformCount > 0u) ? volRes->transforms : nullptr;
    Vec3f tr(1.0f);
    uint32_t rng = seed ^ 0xA511E9B3u;
    for (uint32_t m = 0u; m < mediumCount; ++m) {
        const GpuMedium& med = media[m];
        if (med.isMeshBounded != 0u) continue;
        float t0 = 0.0f;
        float t1 = 0.0f;
        if (!IntersectMediumAABB(shadowRay.o, shadowRay.d, shadowRay.tMax, med, &t0, &t1,
                                 transforms)) {
            continue;
        }
        if (static_cast<MediumType>(med.type) == MediumType::kHomogeneous) {
            Vec3f sigmaT = med.sigmaA + med.sigmaS;
            float dist = t1 - t0;
            tr *= Vec3f(SafeMediumExp(sigmaT.x, dist), SafeMediumExp(sigmaT.y, dist),
                        SafeMediumExp(sigmaT.z, dist));
        } else if (volRes != nullptr && med.volumeIdx >= 0) {
            float t = t0;
            uint32_t steps = 0u;
            while (t < t1 - 1e-5f && steps < 16384u) {
                ++steps;
                float2 dda = LookupMacroCellDDA(shadowRay.o, shadowRay.d, t, t1, med, volRes);
                float muCell = dda.x;
                float tCellEnd = dda.y;
                if (muCell <= 1e-6f) {
                    t = tCellEnd;
                    continue;
                }
                float dt = -logf(fmaxf(1e-7f, 1.0f - MediumRand01(rng))) / muCell;
                if (t + dt >= tCellEnd) {
                    t = tCellEnd;
                    continue;
                }
                t += dt;
                float4 s =
                    SampleSparseDensityAlbedo(volRes, med, shadowRay.o + t * shadowRay.d, rayTime);
                Vec3f localSigmaS = med.sigmaS * Vec3f(s.x, s.y, s.z);
                Vec3f sigmaT = (med.sigmaA + localSigmaS) * s.w;
                tr *= Max(Vec3f(0.0f), Vec3f(1.0f) - sigmaT * (1.0f / muCell));
                float maxTr = MaxComponent(tr);
                if (maxTr <= 0.0f) return Vec3f(0.0f);
                if (maxTr < 0.05f) {
                    float q = Clamp(maxTr, 0.05f, 0.95f);
                    if (MediumRand01(rng) >= q) return Vec3f(0.0f);
                    tr *= (1.0f / q);
                }
            }
        }
        if (MaxComponent(tr) <= 0.0f) return Vec3f(0.0f);
    }
    return tr;
}

} // namespace pbrt
