#pragma once

#include "core/cuda_check.cuh"
#include "core/device_buffer.cuh"
#include "core/math.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace pbrt {

inline constexpr uint32_t kSppmHashSize = 1u << 20u;

PBRT_HD uint32_t SppmFloatToOrderedUint(float f) {
    uint32_t u = FloatToBits(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

PBRT_HD float SppmOrderedUintToFloat(uint32_t u) {
    uint32_t mask = (u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return BitsToFloat(u ^ mask);
}

PBRT_HD uint32_t SppmHashCell(int32_t ix, int32_t iy, int32_t iz) {
    uint32_t ux = static_cast<uint32_t>(ix);
    uint32_t uy = static_cast<uint32_t>(iy);
    uint32_t uz = static_cast<uint32_t>(iz);
    return ((ux * 73856093u) ^ (uy * 19349663u) ^ (uz * 83492791u)) & (kSppmHashSize - 1u);
}

PBRT_HD uint32_t SppmPhotonAlphaHash(uint32_t photonId, uint32_t iterIdx, uint32_t bounce) {
    return HashCombine(photonId, HashCombine(iterIdx, bounce * 0x9E3779B9u + 7u));
}

PBRT_HD uint32_t SppmPhotonBounceRng(uint32_t photonId, uint32_t iterIdx, uint32_t bounce) {
    uint32_t rng = HashCombine(photonId + 1u, HashCombine(iterIdx * 0x9E3779B9u + 17u,
                                                          bounce * 0x85EBCA6Bu + 0xC2B2AE35u));
    return (rng == 0u) ? 0x87654321u : rng;
}

struct SppmCellCoord {
    int32_t x = 0;
    int32_t y = 0;
    int32_t z = 0;
};

struct SppmCellRange {
    int32_t minX = 0;
    int32_t minY = 0;
    int32_t minZ = 0;
    int32_t maxX = 0;
    int32_t maxY = 0;
    int32_t maxZ = 0;

    PBRT_HD uint32_t CellCount() const {
        if (maxX < minX || maxY < minY || maxZ < minZ) return 0u;
        return static_cast<uint32_t>(maxX - minX + 1) * static_cast<uint32_t>(maxY - minY + 1) *
               static_cast<uint32_t>(maxZ - minZ + 1);
    }
};

PBRT_HD float SppmComputeCellSize(float maxRadius, float minCellSize) {
    return fmaxf(2.001f * fmaxf(0.0f, maxRadius), fmaxf(1e-5f, minCellSize));
}

PBRT_HD SppmCellCoord SppmPointToCell(const Point3f& p, const Point3f& gridMin, float invCellSize) {
    return {
        static_cast<int32_t>(floorf((p.x - gridMin.x) * invCellSize)),
        static_cast<int32_t>(floorf((p.y - gridMin.y) * invCellSize)),
        static_cast<int32_t>(floorf((p.z - gridMin.z) * invCellSize)),
    };
}

PBRT_HD SppmCellRange SppmComputeVisiblePointCellRange(const Point3f& p, float radius,
                                                       const Point3f& gridMin, float invCellSize) {
    float r = fmaxf(0.0f, radius);
    SppmCellCoord lo = SppmPointToCell(Point3f(p.x - r, p.y - r, p.z - r), gridMin, invCellSize);
    SppmCellCoord hi = SppmPointToCell(Point3f(p.x + r, p.y + r, p.z + r), gridMin, invCellSize);
    if (hi.x > lo.x + 1) hi.x = lo.x + 1;
    if (hi.y > lo.y + 1) hi.y = lo.y + 1;
    if (hi.z > lo.z + 1) hi.z = lo.z + 1;
    if (hi.x < lo.x) hi.x = lo.x;
    if (hi.y < lo.y) hi.y = lo.y;
    if (hi.z < lo.z) hi.z = lo.z;
    return {lo.x, lo.y, lo.z, hi.x, hi.y, hi.z};
}

PBRT_HD void SppmProgressiveUpdate(float radius, float N, const Vec3f& tau, uint32_t M,
                                   const Vec3f& phi, float alpha, float* outRadius, float* outN,
                                   Vec3f* outTau) {
    if (M == 0u) {
        *outRadius = radius;
        *outN = N;
        *outTau = tau;
        return;
    }
    float mf = static_cast<float>(M);
    float nNew = N + alpha * mf;
    float denom = fmaxf(1e-6f, N + mf);
    float rRatio2 = nNew / denom;
    float rNew = fmaxf(1e-5f, radius * sqrtf(fmaxf(0.0f, rRatio2)));
    Vec3f tauNew = (tau + phi) * rRatio2;
    *outRadius = rNew;
    *outN = nNew;
    *outTau = tauNew;
}

PBRT_HD Vec3f SppmEvalIndirectRadiance(const Vec3f& tau, float radius,
                                       uint64_t totalPhotonsEmitted) {
    if (totalPhotonsEmitted == 0ull || radius <= 0.0f) return Vec3f(0.0f);
    float denom = static_cast<float>(totalPhotonsEmitted) * kPi * radius * radius;
    if (denom <= 1e-20f || !isfinite(denom)) return Vec3f(0.0f);
    Vec3f res = tau * (1.0f / denom);
    return IsFinite(res) ? res : Vec3f(0.0f);
}

struct alignas(16) SppmPhotonHit {
    float hitT = kInfinity;
    uint32_t triIdx = 0xFFFFFFFFu;
    uint32_t instIdx = 0xFFFFFFFFu;
    float b1 = 0.0f;
    float b2 = 0.0f;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
    uint32_t pad2 = 0u;
};
static_assert(sizeof(SppmPhotonHit) == 32u, "SppmPhotonHit must be 32 bytes");
static_assert(alignof(SppmPhotonHit) == 16u, "SppmPhotonHit must be 16-byte aligned");

struct SppmVisiblePointBuffer {
    DeviceBuffer<float> px, py, pz;
    DeviceBuffer<uint32_t> woOct, ngOct, nsOct, dpduOct;
    DeviceBuffer<float> uvX, uvY;
    DeviceBuffer<uint32_t> matIdFlags, vcolPacked;
    DeviceBuffer<float> betaR, betaG, betaB;
    DeviceBuffer<float> albedoR, albedoG, albedoB;
    DeviceBuffer<float> specR, specG, specB;
    DeviceBuffer<float> roughU, roughV, metallic, eta;
    DeviceBuffer<uint8_t> valid;
    uint32_t capacity = 0u;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        ResizeBuffers(cap, px, py, pz, woOct, ngOct, nsOct, dpduOct, uvX, uvY, matIdFlags,
                      vcolPacked, betaR, betaG, betaB, albedoR, albedoG, albedoB, specR, specG,
                      specB, roughU, roughV, metallic, eta, valid);
    }

    struct View {
        float* px;
        float* py;
        float* pz;
        uint32_t* woOct;
        uint32_t* ngOct;
        uint32_t* nsOct;
        uint32_t* dpduOct;
        float* uvX;
        float* uvY;
        uint32_t* matIdFlags;
        uint32_t* vcolPacked;
        float* betaR;
        float* betaG;
        float* betaB;
        float* albedoR;
        float* albedoG;
        float* albedoB;
        float* specR;
        float* specG;
        float* specB;
        float* roughU;
        float* roughV;
        float* metallic;
        float* eta;
        uint8_t* valid;
        uint32_t capacity;
    };

    View GetView() {
        return {px.Data(),         py.Data(),      pz.Data(),       woOct.Data(), ngOct.Data(),
                nsOct.Data(),      dpduOct.Data(), uvX.Data(),      uvY.Data(),   matIdFlags.Data(),
                vcolPacked.Data(), betaR.Data(),   betaG.Data(),    betaB.Data(), albedoR.Data(),
                albedoG.Data(),    albedoB.Data(), specR.Data(),    specG.Data(), specB.Data(),
                roughU.Data(),     roughV.Data(),  metallic.Data(), eta.Data(),   valid.Data(),
                capacity};
    }
};

struct SppmPixelStateBuffer {
    DeviceBuffer<float> radius;
    DeviceBuffer<float> N;
    DeviceBuffer<float> tauR, tauG, tauB;
    DeviceBuffer<float> phiR, phiG, phiB;
    DeviceBuffer<uint32_t> M;
    DeviceBuffer<float> directR, directG, directB;
    uint64_t totalPhotonsEmitted = 0ull;
    uint32_t iterationCount = 0u;
    uint32_t capacity = 0u;

    bool IsAllocated() const { return capacity > 0u; }

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        ResizeBuffers(cap, radius, N, tauR, tauG, tauB, phiR, phiG, phiB, M, directR, directG,
                      directB);
        totalPhotonsEmitted = 0ull;
        iterationCount = 0u;
    }

    void ResetAsync(cudaStream_t stream = nullptr) {
        totalPhotonsEmitted = 0ull;
        iterationCount = 0u;
        if (capacity == 0u) return;
        ZeroBuffersAsync(stream, radius, N, tauR, tauG, tauB, phiR, phiG, phiB, M, directR, directG,
                         directB);
    }

    struct View {
        float* radius;
        float* N;
        float* tauR;
        float* tauG;
        float* tauB;
        float* phiR;
        float* phiG;
        float* phiB;
        uint32_t* M;
        float* directR;
        float* directG;
        float* directB;
        uint32_t capacity;
    };

    View GetView() {
        return {radius.Data(),  N.Data(),       tauR.Data(), tauG.Data(), tauB.Data(),
                phiR.Data(),    phiG.Data(),    phiB.Data(), M.Data(),    directR.Data(),
                directG.Data(), directB.Data(), capacity};
    }
};

struct SppmHashGridBuffer {
    DeviceBuffer<uint32_t> head;
    DeviceBuffer<uint32_t> nodeNext;
    DeviceBuffer<uint32_t> nodePixel;
    DeviceBuffer<uint32_t> nodeCount;
    DeviceBuffer<float4> gridParams;
    DeviceBuffer<uint32_t> boundsAtomic;
    uint32_t nodeCapacity = 0u;

    void Resize(uint32_t framePixels) {
        EnsureBufferElems(head, kSppmHashSize, nullptr, false);
        uint32_t needNodes = std::max(1u, framePixels * 8u);
        if (nodeCapacity < needNodes) {
            nodeCapacity = needNodes;
            ResizeBuffers(needNodes, nodeNext, nodePixel);
        }
        EnsureBufferElems(nodeCount, 1u, nullptr, false);
        EnsureBufferElems(gridParams, 2u, nullptr, false);
        EnsureBufferElems(boundsAtomic, 7u, nullptr, false);
    }

    struct View {
        uint32_t* head;
        uint32_t* nodeNext;
        uint32_t* nodePixel;
        uint32_t* nodeCount;
        float4* gridParams;
        uint32_t* boundsAtomic;
        uint32_t nodeCapacity;
    };

    View GetView() {
        return {head.Data(),       nodeNext.Data(),     nodePixel.Data(), nodeCount.Data(),
                gridParams.Data(), boundsAtomic.Data(), nodeCapacity};
    }
};

struct SppmPhotonQueue {
    DeviceBuffer<float> ox, oy, oz;
    DeviceBuffer<float> dx, dy, dz;
    DeviceBuffer<float> fluxR, fluxG, fluxB;
    DeviceBuffer<float> rayTime;
    DeviceBuffer<uint32_t> photonId;
    DeviceBuffer<float> heroLambda;
    DeviceBuffer<uint32_t> count;
    uint32_t capacity = 0u;

    void Resize(uint32_t cap, bool spectral) {
        if (cap > capacity) {
            capacity = cap;
            ResizeBuffers(cap, ox, oy, oz, dx, dy, dz, fluxR, fluxG, fluxB, rayTime, photonId);
            if (heroLambda.Size() > 0u) heroLambda.Resize(cap);
            count.Resize(1u);
        }
        if (spectral) EnsureBufferElems(heroLambda, capacity, nullptr, false);
    }

    struct View {
        float* ox;
        float* oy;
        float* oz;
        float* dx;
        float* dy;
        float* dz;
        float* fluxR;
        float* fluxG;
        float* fluxB;
        float* rayTime;
        uint32_t* photonId;
        float* heroLambda;
        uint32_t* count;
        uint32_t capacity;
    };

    View GetView() {
        return {ox.Data(),       oy.Data(),         oz.Data(),    dx.Data(),    dy.Data(),
                dz.Data(),       fluxR.Data(),      fluxG.Data(), fluxB.Data(), rayTime.Data(),
                photonId.Data(), heroLambda.Data(), count.Data(), capacity};
    }
};

} // namespace pbrt
