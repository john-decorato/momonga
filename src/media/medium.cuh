#pragma once

#include "core/math.cuh"
#include "materials/sss.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace pbrt {

enum class MediumType : uint32_t {
    kHomogeneous = 0u,
    kHeterogeneousGrid = 1u,
};

inline constexpr uint32_t kMajorantGridDim = 16u;
inline constexpr uint32_t kMajorantGridVoxels =
    kMajorantGridDim * kMajorantGridDim * kMajorantGridDim;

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
    float maxDist = 80.0f;
    int32_t densityTexId = -1;
    int32_t temperatureTexId = -1;
    uint32_t majorantOffset = 0u;
    float majorantSigmaT = 0.0f;
    float blackbodyTempScale = 2800.0f;
    float blackbodyIntensity = 0.0f;
    uint32_t gridDim = kMajorantGridDim;
    int32_t sigmaASpdId = -1;
};
static_assert(sizeof(GpuMedium) == 112, "GpuMedium must be 112 bytes");
static_assert(alignof(GpuMedium) == 16, "GpuMedium must be 16-byte aligned");

PBRT_HD GpuMedium MakeHomogeneousMedium(const Vec3f& sigmaA, const Vec3f& sigmaS, float g,
                                        float maxDist = 80.0f,
                                        const Vec3f& emission = Vec3f(0.0f)) {
    GpuMedium m{};
    m.sigmaA = sigmaA;
    m.sigmaS = sigmaS;
    m.g = Clamp(g, -0.99f, 0.99f);
    m.emission = emission;
    m.type = static_cast<uint32_t>(MediumType::kHomogeneous);
    m.isBounded = 0u;
    m.maxDist = fmaxf(0.01f, maxDist);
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

PBRT_HD bool IntersectMediumAABB(const Point3f& o, const Vec3f& d, float tMax, const GpuMedium& med,
                                 float* tEnter, float* tExit) {
    if (med.isBounded == 0u) {
        float t1 = fminf(tMax, med.maxDist);
        if (t1 <= 1e-5f) return false;
        *tEnter = 0.0f;
        *tExit = t1;
        return true;
    }

    float tMin = 0.0f;
    float tMaxLocal = tMax;
    const float org[3] = {o.x, o.y, o.z};
    const float dir[3] = {d.x, d.y, d.z};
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

PBRT_HD Vec3f WorldToVolumeUVW(const Point3f& p, const GpuMedium& med) {
    Vec3f diag = Max(Vec3f(1e-6f), med.bMax - med.bMin);
    return Vec3f(Clamp((p.x - med.bMin.x) / diag.x, 0.0f, 1.0f),
                 Clamp((p.y - med.bMin.y) / diag.y, 0.0f, 1.0f),
                 Clamp((p.z - med.bMin.z) / diag.z, 0.0f, 1.0f));
}

PBRT_HD float SampleVolTex3D(const cudaTextureObject_t* volTextures, int32_t texId,
                             const Vec3f& uvw) {
#if defined(__CUDA_ARCH__)
    if (texId < 0 || volTextures == nullptr) return 0.0f;
    return fmaxf(0.0f, tex3D<float>(volTextures[texId], uvw.x, uvw.y, uvw.z));
#else
    (void)volTextures;
    (void)texId;
    (void)uvw;
    return 0.0f;
#endif
}

// Analytical Planckian blackbody -> normalized linear sRGB (5-band CIE 1931 approximation)
PBRT_HD Vec3f BlackbodyRGB(float tempK) {
    if (tempK < 600.0f) return Vec3f(0.0f);
    float T = Clamp(tempK, 600.0f, 12000.0f);
    const float lambdasNm[5] = {450.0f, 510.0f, 555.0f, 600.0f, 650.0f};
    const float cieX[5] = {0.3362f, 0.0093f, 0.4334f, 1.0622f, 0.2835f};
    const float cieY[5] = {0.0380f, 0.5030f, 0.9950f, 0.6310f, 0.1070f};
    const float cieZ[5] = {1.7721f, 0.1582f, 0.0057f, 0.0008f, 0.0000f};

    // hc / kB = 0.01438777f m*K = 14387770.0f nm*K
    constexpr float kC2 = 1.438777e7f;
    // Wein peak wavelength for normalization so low-temp glow still preserves rich hues
    float lamPeak = 2.89777e6f / T;
    float refScale = powf(lamPeak, 5.0f) * (expf(Clamp(kC2 / (lamPeak * T), 0.1f, 40.0f)) - 1.0f);

    Vec3f xyz(0.0f);
    for (int k = 0; k < 5; ++k) {
        float l = lambdasNm[k];
        float x = Clamp(kC2 / (l * T), 0.1f, 50.0f);
        float denom = powf(l, 5.0f) * (expf(x) - 1.0f);
        float s = refScale / fmaxf(1e-20f, denom);
        xyz.x += s * cieX[k];
        xyz.y += s * cieY[k];
        xyz.z += s * cieZ[k];
    }

    // Normalized luminous intensity scaled mildly with (T / 2800)^4
    float lum = fmaxf(1e-6f, xyz.y);
    xyz = xyz * (1.0f / lum);
    float tNorm = T * (1.0f / 2800.0f);
    float radScale = tNorm * tNorm * tNorm * tNorm;
    Vec3f rgb(3.2404542f * xyz.x - 1.5371385f * xyz.y - 0.4985314f * xyz.z,
              -0.9692660f * xyz.x + 1.8760108f * xyz.y + 0.0415560f * xyz.z,
              0.0556434f * xyz.x - 0.2040259f * xyz.y + 1.0572252f * xyz.z);
    return Max(rgb, Vec3f(0.0f)) * radScale;
}

PBRT_HD uint32_t MediumNextLcg(uint32_t& state) {
    state = state * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

PBRT_HD float MediumRand01(uint32_t& state) {
    return static_cast<float>(MediumNextLcg(state) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

// Compute current macro-cell upper bound and end t along [t, tExit] for 3D DDA traversal
PBRT_HD void LookupMacroCellDDA(const Point3f& o, const Vec3f& d, float t, float tExit,
                                const GpuMedium& med, const float* volMajorants, float* muOut,
                                float* tCellEndOut) {
    Vec3f diag = Max(Vec3f(1e-6f), med.bMax - med.bMin);
    uint32_t N = (med.gridDim > 0u) ? med.gridDim : kMajorantGridDim;
    float nf = static_cast<float>(N);
    Point3f p = o + t * d;
    Vec3f uvw = WorldToVolumeUVW(p, med);

    int ix = static_cast<int>(Clamp(floorf(uvw.x * nf), 0.0f, nf - 1.0f));
    int iy = static_cast<int>(Clamp(floorf(uvw.y * nf), 0.0f, nf - 1.0f));
    int iz = static_cast<int>(Clamp(floorf(uvw.z * nf), 0.0f, nf - 1.0f));

    uint32_t cellIdx =
        (static_cast<uint32_t>(iz) * N + static_cast<uint32_t>(iy)) * N + static_cast<uint32_t>(ix);
    float majNorm = (volMajorants != nullptr) ? volMajorants[med.majorantOffset + cellIdx] : 1.0f;
    *muOut = majNorm * med.majorantSigmaT;

    float cellSizeX = diag.x / nf;
    float cellSizeY = diag.y / nf;
    float cellSizeZ = diag.z / nf;
    float tx =
        (fabsf(d.x) > 1e-8f)
            ? ((med.bMin.x + static_cast<float>(d.x > 0.0f ? ix + 1 : ix) * cellSizeX - o.x) / d.x)
            : kInfinity;
    float ty =
        (fabsf(d.y) > 1e-8f)
            ? ((med.bMin.y + static_cast<float>(d.y > 0.0f ? iy + 1 : iy) * cellSizeY - o.y) / d.y)
            : kInfinity;
    float tz =
        (fabsf(d.z) > 1e-8f)
            ? ((med.bMin.z + static_cast<float>(d.z > 0.0f ? iz + 1 : iz) * cellSizeZ - o.z) / d.z)
            : kInfinity;
    float tCell = fminf(tExit, fminf(tx, fminf(ty, tz)));
    *tCellEndOut = fminf(tExit, fmaxf(t + 1e-4f, tCell));
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    Vec3f
    EvaluateMediaTransmittance(const GpuMedium* media, uint32_t mediumCount,
                               const cudaTextureObject_t* volTextures, const float* volMajorants,
                               const Ray& shadowRay, uint32_t seed) {
    if (media == nullptr || mediumCount == 0u) return Vec3f(1.0f);

    Vec3f tr(1.0f);
    uint32_t rng = seed ^ 0xA511E9B3u;
    for (uint32_t m = 0u; m < mediumCount; ++m) {
        const GpuMedium& med = media[m];
        float t0 = 0.0f;
        float t1 = 0.0f;
        if (!IntersectMediumAABB(shadowRay.o, shadowRay.d, shadowRay.tMax, med, &t0, &t1)) {
            continue;
        }
        if (static_cast<MediumType>(med.type) == MediumType::kHomogeneous) {
            Vec3f sigmaT = med.sigmaA + med.sigmaS;
            float dist = t1 - t0;
            tr *= Vec3f(expf(-sigmaT.x * dist), expf(-sigmaT.y * dist), expf(-sigmaT.z * dist));
        } else {
            // Ratio Tracking through 16^3 macro-cell majorants (Novak et al. 2014)
            Vec3f baseSigmaT = med.sigmaA + med.sigmaS;
            float t = t0;
            uint32_t steps = 0u;
            while (t < t1 - 1e-5f && steps < 128u) {
                ++steps;
                float muCell = 0.0f;
                float tCellEnd = t1;
                LookupMacroCellDDA(shadowRay.o, shadowRay.d, t, t1, med, volMajorants, &muCell,
                                   &tCellEnd);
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
                Vec3f uvw = WorldToVolumeUVW(shadowRay.o + t * shadowRay.d, med);
                float rho = SampleVolTex3D(volTextures, med.densityTexId, uvw) * med.densityScale;
                Vec3f sigmaT = baseSigmaT * rho;
                tr *= Max(Vec3f(0.0f), Vec3f(1.0f) - sigmaT * (1.0f / muCell));
                if (MaxComponent(tr) < 1e-4f) return Vec3f(0.0f);
            }
        }
        if (MaxComponent(tr) < 1e-4f) return Vec3f(0.0f);
    }
    return tr;
}

} // namespace pbrt
