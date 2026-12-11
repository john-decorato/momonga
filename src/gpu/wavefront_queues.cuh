#pragma once

#include "core/cuda_check.cuh"
#include "core/device_buffer.cuh"
#include "core/math.cuh"
#include "core/ray_differential.cuh"
#include "materials/medium_stack.cuh"

#include <cstdint>

namespace pbrt {

inline constexpr uint32_t kPixelIdxMask = 0x03FFFFFFu;
inline constexpr uint32_t kPixelFlagTwoSided = 1u << 26u;
inline constexpr uint32_t kPixelFlagPrimaryAov = 1u << 27u;
inline constexpr uint32_t kPixelFlagMediumScatter = 1u << 28u;
inline constexpr uint32_t kPixelFlagSubsurface = 1u << 29u;
inline constexpr uint32_t kPixelFlagSpecular = 1u << 30u;
inline constexpr uint32_t kPixelFlagRestirHandled = 1u << 31u;
inline constexpr uint32_t kShadowFlagPrimaryVolScatter = 1u << 28u;
inline constexpr uint32_t kShadowFlagVolume = 1u << 29u;
inline constexpr uint32_t kShadowFlagDirect = 1u << 30u;

inline constexpr uint32_t kMatIdMask = 0x07FFFFFFu;
inline constexpr uint32_t kMatFlagFromAreaLight = 1u << 27u;
inline constexpr uint32_t kMatFlagPrimaryAov = 1u << 28u;
inline constexpr uint32_t kMatFlagFromNonSms = 1u << 29u;
inline constexpr uint32_t kMatFlagBitangentSignNeg = 1u << 30u;
inline constexpr uint32_t kMatFlagHasTangent = 1u << 31u;

inline constexpr uint32_t kSssFlagBurleyProbe = 1u << 0u;
inline constexpr uint32_t kSssFlagBurleyAxisShift = 1u;
inline constexpr uint32_t kSssFlagBurleyAxisMask = 3u << kSssFlagBurleyAxisShift;

inline constexpr uint32_t kMaxInterfacePassThrough = 16u;

PBRT_HD uint32_t PackRayPixelFlags(uint32_t pix, uint32_t flags) {
    return (pix & kPixelIdxMask) | (flags & ~kPixelIdxMask);
}
PBRT_HD uint32_t UnpackRayPixel(uint32_t packed) {
    return packed & kPixelIdxMask;
}
PBRT_HD uint32_t UnpackRayFlags(uint32_t packed) {
    return packed & ~kPixelIdxMask;
}
PBRT_HD uint32_t PackRayDepthState(uint32_t surfaceDepth, uint32_t passThroughCount,
                                   uint32_t volDepth = 0u, uint8_t rayVisMask = 0xFFu) {
    return (surfaceDepth & 0xFFu) | ((passThroughCount & 0xFFu) << 8u) |
           ((volDepth & 0xFFu) << 16u) | (static_cast<uint32_t>(rayVisMask) << 24u);
}
PBRT_HD uint32_t MakeRayDepthState(uint32_t surfaceDepth, uint32_t passThroughCount,
                                   uint32_t volDepth = 0u, uint8_t rayVisMask = 0xFFu) {
    return PackRayDepthState(surfaceDepth, passThroughCount, volDepth, rayVisMask);
}
PBRT_HD uint8_t GetRayVisMask(uint32_t depthState) {
    uint32_t m = (depthState >> 24u) & 0xFFu;
    return (m == 0u) ? 0xFFu : static_cast<uint8_t>(m);
}
PBRT_HD uint32_t WithRayVisMask(uint32_t depthState, uint8_t rayVisMask) {
    return (depthState & 0x00FFFFFFu) | (static_cast<uint32_t>(rayVisMask) << 24u);
}
PBRT_HD uint32_t UnpackSurfaceDepth(uint32_t depthState) {
    return depthState & 0xFFu;
}
PBRT_HD uint32_t UnpackPassThroughCount(uint32_t depthState) {
    return (depthState >> 8u) & 0xFFu;
}
PBRT_HD uint32_t UnpackVolDepth(uint32_t depthState) {
    return (depthState >> 16u) & 0xFFu;
}
PBRT_HD uint32_t PackHitFlagsWithDepth(uint32_t rayFlags, uint32_t surfaceDepth,
                                       uint32_t volDepth = 0u) {
    return (rayFlags & ~kPixelIdxMask) | (surfaceDepth & 0xFFu) | ((volDepth & 0xFFu) << 8u);
}
PBRT_HD uint32_t UnpackHitSurfaceDepth(uint32_t hitFlags) {
    return hitFlags & 0xFFu;
}
PBRT_HD uint32_t UnpackHitVolDepth(uint32_t hitFlags) {
    return (hitFlags >> 8u) & 0xFFu;
}

struct RayQueue {
    DeviceBuffer<float> ox, oy, oz;
    DeviceBuffer<float> dx, dy, dz;
    DeviceBuffer<float> betaR, betaG, betaB;
    DeviceBuffer<uint32_t> prevNOct;
    DeviceBuffer<float> prevPdf;
    DeviceBuffer<uint32_t> pixelIdx; // bits 0..25: pixelIdx, 26..31: flags
    DeviceBuffer<uint32_t> medStackIds;
    DeviceBuffer<uint64_t> medStackMeta;
    DeviceBuffer<uint32_t> rayDepthState;
    DeviceBuffer<float> coneWidth;
    DeviceBuffer<float> coneSpread;
    DeviceBuffer<float> rayTime;
    DeviceBuffer<float> heroLambda;
    DeviceBuffer<float> betaW;
    DeviceBuffer<GpuRayDiff> rayDiff;
    DeviceBuffer<uint32_t> count;
    uint32_t capacity = 0;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        ox.Resize(cap);
        oy.Resize(cap);
        oz.Resize(cap);
        dx.Resize(cap);
        dy.Resize(cap);
        dz.Resize(cap);
        betaR.Resize(cap);
        betaG.Resize(cap);
        betaB.Resize(cap);
        prevNOct.Resize(cap);
        prevPdf.Resize(cap);
        pixelIdx.Resize(cap);
        rayDepthState.Resize(cap);
        if (medStackMeta.Size() > 0u) {
            medStackMeta.Resize(cap);
            medStackIds.Resize(static_cast<size_t>(cap) * kMaxMediumStackDepth);
        }
        coneWidth.Resize(cap);
        coneSpread.Resize(cap);
        rayTime.Resize(cap);
        if (heroLambda.Size() > 0u) heroLambda.Resize(cap);
        if (betaW.Size() > 0u) betaW.Resize(cap);
        if (rayDiff.Size() > 0u) rayDiff.Resize(cap);
        count.Resize(1);
    }

    void EnsureMediumStackAllocated() {
        if (capacity > 0u && medStackMeta.Size() < capacity) medStackMeta.Resize(capacity);
        size_t needIds = static_cast<size_t>(capacity) * kMaxMediumStackDepth;
        if (needIds > 0u && medStackIds.Size() < needIds) medStackIds.Resize(needIds);
    }

    void EnsureSpectral() {
        if (capacity > 0u && heroLambda.Size() < capacity) heroLambda.Resize(capacity);
        if (capacity > 0u && betaW.Size() < capacity) betaW.Resize(capacity);
    }

    void EnsureRayDiff() {
        if (capacity > 0u && rayDiff.Size() < capacity) rayDiff.Resize(capacity);
    }

    struct View {
        float* ox;
        float* oy;
        float* oz;
        float* dx;
        float* dy;
        float* dz;
        float* betaR;
        float* betaG;
        float* betaB;
        uint32_t* prevNOct;
        float* prevPdf;
        uint32_t* pixelIdx;
        uint32_t* medStackIds;
        uint64_t* medStackMeta;
        uint32_t* rayDepthState;
        float* coneWidth;
        float* coneSpread;
        float* rayTime;
        float* heroLambda;
        float* betaW;
        GpuRayDiff* rayDiff;
        uint32_t* count;
        uint32_t capacity;
    };

    View GetView() {
        return {ox.Data(),
                oy.Data(),
                oz.Data(),
                dx.Data(),
                dy.Data(),
                dz.Data(),
                betaR.Data(),
                betaG.Data(),
                betaB.Data(),
                prevNOct.Data(),
                prevPdf.Data(),
                pixelIdx.Data(),
                medStackIds.Data(),
                medStackMeta.Data(),
                rayDepthState.Data(),
                coneWidth.Data(),
                coneSpread.Data(),
                rayTime.Data(),
                heroLambda.Data(),
                betaW.Data(),
                rayDiff.Data(),
                count.Data(),
                capacity};
    }
};

struct MissQueue {
    DeviceBuffer<float> dx, dy, dz;
    DeviceBuffer<float> betaR, betaG, betaB;
    DeviceBuffer<float> prevPdf;
    DeviceBuffer<uint32_t> flags;
    DeviceBuffer<uint32_t> pixelIdx;
    DeviceBuffer<float> heroLambda;
    DeviceBuffer<float> betaW;
    DeviceBuffer<float> prevOx, prevOy, prevOz;
    DeviceBuffer<uint32_t> prevNOct;
    DeviceBuffer<uint32_t> count;
    uint32_t capacity = 0;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        dx.Resize(cap);
        dy.Resize(cap);
        dz.Resize(cap);
        betaR.Resize(cap);
        betaG.Resize(cap);
        betaB.Resize(cap);
        prevPdf.Resize(cap);
        flags.Resize(cap);
        pixelIdx.Resize(cap);
        if (heroLambda.Size() > 0u) heroLambda.Resize(cap);
        if (betaW.Size() > 0u) betaW.Resize(cap);
        if (prevOx.Size() > 0u) {
            prevOx.Resize(cap);
            prevOy.Resize(cap);
            prevOz.Resize(cap);
            prevNOct.Resize(cap);
        }
        count.Resize(1);
    }

    void EnsureSpectral() {
        if (capacity > 0u && heroLambda.Size() < capacity) heroLambda.Resize(capacity);
        if (capacity > 0u && betaW.Size() < capacity) betaW.Resize(capacity);
    }

    void EnsurePortal() {
        if (capacity > 0u && prevOx.Size() < capacity) {
            prevOx.Resize(capacity);
            prevOy.Resize(capacity);
            prevOz.Resize(capacity);
            prevNOct.Resize(capacity);
        }
    }

    struct View {
        float* dx;
        float* dy;
        float* dz;
        float* betaR;
        float* betaG;
        float* betaB;
        float* prevPdf;
        uint32_t* flags;
        uint32_t* pixelIdx;
        float* heroLambda;
        float* betaW;
        float* prevOx;
        float* prevOy;
        float* prevOz;
        uint32_t* prevNOct;
        uint32_t* count;
        uint32_t capacity;
    };

    View GetView() {
        return {dx.Data(),    dy.Data(),      dz.Data(),     betaR.Data(),    betaG.Data(),
                betaB.Data(), prevPdf.Data(), flags.Data(),  pixelIdx.Data(), heroLambda.Data(),
                betaW.Data(), prevOx.Data(),  prevOy.Data(), prevOz.Data(),   prevNOct.Data(),
                count.Data(), capacity};
    }
};

struct HitAreaLightQueue {
    DeviceBuffer<float> prevOx, prevOy, prevOz;
    DeviceBuffer<float> prevNx, prevNy, prevNz;
    DeviceBuffer<float> dirX, dirY, dirZ;
    DeviceBuffer<float> betaR, betaG, betaB;
    DeviceBuffer<float> hitDist;
    DeviceBuffer<float> prevPdf;
    DeviceBuffer<float> uvX, uvY;
    DeviceBuffer<uint32_t> lightId;
    DeviceBuffer<uint32_t> pixelIdx;
    DeviceBuffer<uint32_t> flags;
    DeviceBuffer<float> heroLambda;
    DeviceBuffer<float> betaW;
    DeviceBuffer<uint32_t> count;
    uint32_t capacity = 0;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        prevOx.Resize(cap);
        prevOy.Resize(cap);
        prevOz.Resize(cap);
        prevNx.Resize(cap);
        prevNy.Resize(cap);
        prevNz.Resize(cap);
        dirX.Resize(cap);
        dirY.Resize(cap);
        dirZ.Resize(cap);
        betaR.Resize(cap);
        betaG.Resize(cap);
        betaB.Resize(cap);
        hitDist.Resize(cap);
        prevPdf.Resize(cap);
        uvX.Resize(cap);
        uvY.Resize(cap);
        lightId.Resize(cap);
        pixelIdx.Resize(cap);
        flags.Resize(cap);
        if (heroLambda.Size() > 0u) heroLambda.Resize(cap);
        if (betaW.Size() > 0u) betaW.Resize(cap);
        count.Resize(1);
    }

    void EnsureSpectral() {
        if (capacity > 0u && heroLambda.Size() < capacity) heroLambda.Resize(capacity);
        if (capacity > 0u && betaW.Size() < capacity) betaW.Resize(capacity);
    }

    struct View {
        float* prevOx;
        float* prevOy;
        float* prevOz;
        float* prevNx;
        float* prevNy;
        float* prevNz;
        float* dirX;
        float* dirY;
        float* dirZ;
        float* betaR;
        float* betaG;
        float* betaB;
        float* hitDist;
        float* prevPdf;
        float* uvX;
        float* uvY;
        uint32_t* lightId;
        uint32_t* pixelIdx;
        uint32_t* flags;
        float* heroLambda;
        float* betaW;
        uint32_t* count;
        uint32_t capacity;
    };

    View GetView() {
        return {prevOx.Data(), prevOy.Data(),  prevOz.Data(),   prevNx.Data(),  prevNy.Data(),
                prevNz.Data(), dirX.Data(),    dirY.Data(),     dirZ.Data(),    betaR.Data(),
                betaG.Data(),  betaB.Data(),   hitDist.Data(),  prevPdf.Data(), uvX.Data(),
                uvY.Data(),    lightId.Data(), pixelIdx.Data(), flags.Data(),   heroLambda.Data(),
                betaW.Data(),  count.Data(),   capacity};
    }
};

struct MaterialEvalQueue {
    DeviceBuffer<float> px, py, pz;
    DeviceBuffer<float> errDist;
    DeviceBuffer<uint32_t> woOct;
    DeviceBuffer<uint32_t> ngOct;
    DeviceBuffer<uint32_t> nsOct;
    DeviceBuffer<uint32_t> dpduOct;
    DeviceBuffer<uint32_t> vcolPacked;
    DeviceBuffer<float> betaR, betaG, betaB;
    DeviceBuffer<float> uvX, uvY;
    DeviceBuffer<uint32_t> matIdFlags; // bits 0..28: matId, 29: fromNonSms, 30: bitanNeg, 31: tan
    DeviceBuffer<uint32_t> pixelIdx;
    DeviceBuffer<uint32_t> medStackIds;
    DeviceBuffer<uint64_t> medStackMeta;
    DeviceBuffer<uint32_t> rayDepthState;
    DeviceBuffer<float> coneWidth;
    DeviceBuffer<float> coneSpread;
    DeviceBuffer<float> coneFootprint;
    DeviceBuffer<float> rayTime;
    DeviceBuffer<float> heroLambda;
    DeviceBuffer<float> betaW;
    DeviceBuffer<uint32_t> objectId;
    DeviceBuffer<GpuRayDiff> rayDiff;
    DeviceBuffer<float4> uvGrad;
    DeviceBuffer<uint32_t> count;
    uint32_t capacity = 0;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        px.Resize(cap);
        py.Resize(cap);
        pz.Resize(cap);
        errDist.Resize(cap);
        woOct.Resize(cap);
        ngOct.Resize(cap);
        nsOct.Resize(cap);
        dpduOct.Resize(cap);
        vcolPacked.Resize(cap);
        betaR.Resize(cap);
        betaG.Resize(cap);
        betaB.Resize(cap);
        uvX.Resize(cap);
        uvY.Resize(cap);
        matIdFlags.Resize(cap);
        pixelIdx.Resize(cap);
        rayDepthState.Resize(cap);
        if (medStackMeta.Size() > 0u) {
            medStackMeta.Resize(cap);
            medStackIds.Resize(static_cast<size_t>(cap) * kMaxMediumStackDepth);
        }
        coneWidth.Resize(cap);
        coneSpread.Resize(cap);
        coneFootprint.Resize(cap);
        rayTime.Resize(cap);
        if (heroLambda.Size() > 0u) heroLambda.Resize(cap);
        if (betaW.Size() > 0u) betaW.Resize(cap);
        if (objectId.Size() > 0u) objectId.Resize(cap);
        if (rayDiff.Size() > 0u) rayDiff.Resize(cap);
        if (uvGrad.Size() > 0u) uvGrad.Resize(cap);
        count.Resize(1);
    }

    void EnsureMediumStackAllocated() {
        if (capacity > 0u && medStackMeta.Size() < capacity) medStackMeta.Resize(capacity);
        size_t needIds = static_cast<size_t>(capacity) * kMaxMediumStackDepth;
        if (needIds > 0u && medStackIds.Size() < needIds) medStackIds.Resize(needIds);
    }

    void EnsureSpectral() {
        if (capacity > 0u && heroLambda.Size() < capacity) heroLambda.Resize(capacity);
        if (capacity > 0u && betaW.Size() < capacity) betaW.Resize(capacity);
    }

    void EnsureObjectId() {
        if (capacity > 0u && objectId.Size() < capacity) objectId.Resize(capacity);
    }

    void EnsureRayDiff() {
        if (capacity > 0u && rayDiff.Size() < capacity) rayDiff.Resize(capacity);
        if (capacity > 0u && uvGrad.Size() < capacity) uvGrad.Resize(capacity);
    }

    struct View {
        float* px;
        float* py;
        float* pz;
        float* errDist;
        uint32_t* woOct;
        uint32_t* ngOct;
        uint32_t* nsOct;
        uint32_t* dpduOct;
        uint32_t* vcolPacked;
        float* betaR;
        float* betaG;
        float* betaB;
        float* uvX;
        float* uvY;
        uint32_t* matIdFlags;
        uint32_t* pixelIdx;
        uint32_t* medStackIds;
        uint64_t* medStackMeta;
        uint32_t* rayDepthState;
        float* coneWidth;
        float* coneSpread;
        float* coneFootprint;
        float* rayTime;
        float* heroLambda;
        float* betaW;
        uint32_t* objectId;
        GpuRayDiff* rayDiff;
        float4* uvGrad;
        uint32_t* count;
        uint32_t capacity;
    };

    View GetView() {
        return {px.Data(),
                py.Data(),
                pz.Data(),
                errDist.Data(),
                woOct.Data(),
                ngOct.Data(),
                nsOct.Data(),
                dpduOct.Data(),
                vcolPacked.Data(),
                betaR.Data(),
                betaG.Data(),
                betaB.Data(),
                uvX.Data(),
                uvY.Data(),
                matIdFlags.Data(),
                pixelIdx.Data(),
                medStackIds.Data(),
                medStackMeta.Data(),
                rayDepthState.Data(),
                coneWidth.Data(),
                coneSpread.Data(),
                coneFootprint.Data(),
                rayTime.Data(),
                heroLambda.Data(),
                betaW.Data(),
                objectId.Data(),
                rayDiff.Data(),
                uvGrad.Data(),
                count.Data(),
                capacity};
    }
};

struct SssRayQueue {
    DeviceBuffer<float> ox, oy, oz;
    DeviceBuffer<float> dx, dy, dz;
    DeviceBuffer<float> tMax;
    DeviceBuffer<float> entryPx, entryPy, entryPz;
    DeviceBuffer<uint32_t> entryNOct;
    DeviceBuffer<float> albR, albG, albB;
    DeviceBuffer<float> mfpR, mfpG, mfpB;
    DeviceBuffer<float> betaR, betaG, betaB;
    DeviceBuffer<uint32_t> sssObjId;
    DeviceBuffer<uint32_t> sssMatId;
    DeviceBuffer<uint32_t> sssFlags;
    DeviceBuffer<uint32_t> pixelIdx;
    DeviceBuffer<uint32_t> medStackIds;
    DeviceBuffer<uint64_t> medStackMeta;
    DeviceBuffer<uint32_t> rayDepthState;
    DeviceBuffer<float> coneWidth;
    DeviceBuffer<float> coneSpread;
    DeviceBuffer<float> rayTime;
    DeviceBuffer<float> heroLambda;
    DeviceBuffer<float> betaW;
    DeviceBuffer<uint32_t> count;
    uint32_t capacity = 0;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        ox.Resize(cap);
        oy.Resize(cap);
        oz.Resize(cap);
        dx.Resize(cap);
        dy.Resize(cap);
        dz.Resize(cap);
        tMax.Resize(cap);
        entryPx.Resize(cap);
        entryPy.Resize(cap);
        entryPz.Resize(cap);
        entryNOct.Resize(cap);
        albR.Resize(cap);
        albG.Resize(cap);
        albB.Resize(cap);
        mfpR.Resize(cap);
        mfpG.Resize(cap);
        mfpB.Resize(cap);
        betaR.Resize(cap);
        betaG.Resize(cap);
        betaB.Resize(cap);
        sssObjId.Resize(cap);
        sssMatId.Resize(cap);
        sssFlags.Resize(cap);
        pixelIdx.Resize(cap);
        rayDepthState.Resize(cap);
        if (medStackMeta.Size() > 0u) {
            medStackMeta.Resize(cap);
            medStackIds.Resize(static_cast<size_t>(cap) * kMaxMediumStackDepth);
        }
        coneWidth.Resize(cap);
        coneSpread.Resize(cap);
        rayTime.Resize(cap);
        if (heroLambda.Size() > 0u) heroLambda.Resize(cap);
        if (betaW.Size() > 0u) betaW.Resize(cap);
        count.Resize(1);
    }

    void EnsureMediumStackAllocated() {
        if (capacity > 0u && medStackMeta.Size() < capacity) medStackMeta.Resize(capacity);
        size_t needIds = static_cast<size_t>(capacity) * kMaxMediumStackDepth;
        if (needIds > 0u && medStackIds.Size() < needIds) medStackIds.Resize(needIds);
    }

    void EnsureSpectral() {
        if (capacity > 0u && heroLambda.Size() < capacity) heroLambda.Resize(capacity);
        if (capacity > 0u && betaW.Size() < capacity) betaW.Resize(capacity);
    }

    struct View {
        float* ox;
        float* oy;
        float* oz;
        float* dx;
        float* dy;
        float* dz;
        float* tMax;
        float* entryPx;
        float* entryPy;
        float* entryPz;
        uint32_t* entryNOct;
        float* albR;
        float* albG;
        float* albB;
        float* mfpR;
        float* mfpG;
        float* mfpB;
        float* betaR;
        float* betaG;
        float* betaB;
        uint32_t* sssObjId;
        uint32_t* sssMatId;
        uint32_t* sssFlags;
        uint32_t* pixelIdx;
        uint32_t* medStackIds;
        uint64_t* medStackMeta;
        uint32_t* rayDepthState;
        float* coneWidth;
        float* coneSpread;
        float* rayTime;
        float* heroLambda;
        float* betaW;
        uint32_t* count;
        uint32_t capacity;
    };

    View GetView() {
        return {ox.Data(),
                oy.Data(),
                oz.Data(),
                dx.Data(),
                dy.Data(),
                dz.Data(),
                tMax.Data(),
                entryPx.Data(),
                entryPy.Data(),
                entryPz.Data(),
                entryNOct.Data(),
                albR.Data(),
                albG.Data(),
                albB.Data(),
                mfpR.Data(),
                mfpG.Data(),
                mfpB.Data(),
                betaR.Data(),
                betaG.Data(),
                betaB.Data(),
                sssObjId.Data(),
                sssMatId.Data(),
                sssFlags.Data(),
                pixelIdx.Data(),
                medStackIds.Data(),
                medStackMeta.Data(),
                rayDepthState.Data(),
                coneWidth.Data(),
                coneSpread.Data(),
                rayTime.Data(),
                heroLambda.Data(),
                betaW.Data(),
                count.Data(),
                capacity};
    }
};

struct SubsurfaceWalkQueue {
    DeviceBuffer<float> px, py, pz;
    DeviceBuffer<float> hitDist;
    DeviceBuffer<float> errDist;
    DeviceBuffer<uint32_t> woOct;
    DeviceBuffer<uint32_t> ngOct;
    DeviceBuffer<uint32_t> nsOct;
    DeviceBuffer<float> entryPx, entryPy, entryPz;
    DeviceBuffer<uint32_t> sssEntryNOct;
    DeviceBuffer<float> sssAlbR, sssAlbG, sssAlbB;
    DeviceBuffer<float> sssMfpR, sssMfpG, sssMfpB;
    DeviceBuffer<float> sssExitUvX, sssExitUvY;
    DeviceBuffer<float> sssConeFootprint;
    DeviceBuffer<float> betaR, betaG, betaB;
    DeviceBuffer<uint32_t> sssObjId;
    DeviceBuffer<uint32_t> sssMatId;
    DeviceBuffer<uint32_t> sssFlags;
    DeviceBuffer<uint32_t> pixelIdx;
    DeviceBuffer<uint32_t> medStackIds;
    DeviceBuffer<uint64_t> medStackMeta;
    DeviceBuffer<uint32_t> rayDepthState;
    DeviceBuffer<float> coneWidth;
    DeviceBuffer<float> coneSpread;
    DeviceBuffer<float> rayTime;
    DeviceBuffer<float> heroLambda;
    DeviceBuffer<float> betaW;
    DeviceBuffer<uint32_t> count;
    uint32_t capacity = 0;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        px.Resize(cap);
        py.Resize(cap);
        pz.Resize(cap);
        hitDist.Resize(cap);
        errDist.Resize(cap);
        woOct.Resize(cap);
        ngOct.Resize(cap);
        nsOct.Resize(cap);
        entryPx.Resize(cap);
        entryPy.Resize(cap);
        entryPz.Resize(cap);
        sssEntryNOct.Resize(cap);
        sssAlbR.Resize(cap);
        sssAlbG.Resize(cap);
        sssAlbB.Resize(cap);
        sssMfpR.Resize(cap);
        sssMfpG.Resize(cap);
        sssMfpB.Resize(cap);
        sssExitUvX.Resize(cap);
        sssExitUvY.Resize(cap);
        sssConeFootprint.Resize(cap);
        betaR.Resize(cap);
        betaG.Resize(cap);
        betaB.Resize(cap);
        sssObjId.Resize(cap);
        sssMatId.Resize(cap);
        sssFlags.Resize(cap);
        pixelIdx.Resize(cap);
        rayDepthState.Resize(cap);
        if (medStackMeta.Size() > 0u) {
            medStackMeta.Resize(cap);
            medStackIds.Resize(static_cast<size_t>(cap) * kMaxMediumStackDepth);
        }
        coneWidth.Resize(cap);
        coneSpread.Resize(cap);
        rayTime.Resize(cap);
        if (heroLambda.Size() > 0u) heroLambda.Resize(cap);
        if (betaW.Size() > 0u) betaW.Resize(cap);
        count.Resize(1);
    }

    void EnsureMediumStackAllocated() {
        if (capacity > 0u && medStackMeta.Size() < capacity) medStackMeta.Resize(capacity);
        size_t needIds = static_cast<size_t>(capacity) * kMaxMediumStackDepth;
        if (needIds > 0u && medStackIds.Size() < needIds) medStackIds.Resize(needIds);
    }

    void EnsureSpectral() {
        if (capacity > 0u && heroLambda.Size() < capacity) heroLambda.Resize(capacity);
        if (capacity > 0u && betaW.Size() < capacity) betaW.Resize(capacity);
    }

    struct View {
        float* px;
        float* py;
        float* pz;
        float* hitDist;
        float* errDist;
        uint32_t* woOct;
        uint32_t* ngOct;
        uint32_t* nsOct;
        float* entryPx;
        float* entryPy;
        float* entryPz;
        uint32_t* sssEntryNOct;
        float* sssAlbR;
        float* sssAlbG;
        float* sssAlbB;
        float* sssMfpR;
        float* sssMfpG;
        float* sssMfpB;
        float* sssExitUvX;
        float* sssExitUvY;
        float* sssConeFootprint;
        float* betaR;
        float* betaG;
        float* betaB;
        uint32_t* sssObjId;
        uint32_t* sssMatId;
        uint32_t* sssFlags;
        uint32_t* pixelIdx;
        uint32_t* medStackIds;
        uint64_t* medStackMeta;
        uint32_t* rayDepthState;
        float* coneWidth;
        float* coneSpread;
        float* rayTime;
        float* heroLambda;
        float* betaW;
        uint32_t* count;
        uint32_t capacity;
    };

    View GetView() {
        return {px.Data(),
                py.Data(),
                pz.Data(),
                hitDist.Data(),
                errDist.Data(),
                woOct.Data(),
                ngOct.Data(),
                nsOct.Data(),
                entryPx.Data(),
                entryPy.Data(),
                entryPz.Data(),
                sssEntryNOct.Data(),
                sssAlbR.Data(),
                sssAlbG.Data(),
                sssAlbB.Data(),
                sssMfpR.Data(),
                sssMfpG.Data(),
                sssMfpB.Data(),
                sssExitUvX.Data(),
                sssExitUvY.Data(),
                sssConeFootprint.Data(),
                betaR.Data(),
                betaG.Data(),
                betaB.Data(),
                sssObjId.Data(),
                sssMatId.Data(),
                sssFlags.Data(),
                pixelIdx.Data(),
                medStackIds.Data(),
                medStackMeta.Data(),
                rayDepthState.Data(),
                coneWidth.Data(),
                coneSpread.Data(),
                rayTime.Data(),
                heroLambda.Data(),
                betaW.Data(),
                count.Data(),
                capacity};
    }
};

struct MediumRayQueue {
    DeviceBuffer<float> ox, oy, oz;
    DeviceBuffer<float> dx, dy, dz;
    DeviceBuffer<float> betaR, betaG, betaB;
    DeviceBuffer<uint32_t> prevNOct;
    DeviceBuffer<float> prevPdf;
    DeviceBuffer<uint32_t> pixelIdx;
    DeviceBuffer<uint32_t> medStackIds;
    DeviceBuffer<uint64_t> medStackMeta;
    DeviceBuffer<uint32_t> rayDepthState;
    DeviceBuffer<float> coneWidth;
    DeviceBuffer<float> coneSpread;
    DeviceBuffer<float> hitT;
    DeviceBuffer<uint32_t> triIdx;
    DeviceBuffer<uint32_t> instIdx;
    DeviceBuffer<float> b1, b2;
    DeviceBuffer<float> errX, errY, errZ;
    DeviceBuffer<float> rayTime;
    DeviceBuffer<float> heroLambda;
    DeviceBuffer<float> betaW;
    DeviceBuffer<GpuRayDiff> rayDiff;
    DeviceBuffer<uint32_t> count;
    uint32_t capacity = 0;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        ox.Resize(cap);
        oy.Resize(cap);
        oz.Resize(cap);
        dx.Resize(cap);
        dy.Resize(cap);
        dz.Resize(cap);
        betaR.Resize(cap);
        betaG.Resize(cap);
        betaB.Resize(cap);
        prevNOct.Resize(cap);
        prevPdf.Resize(cap);
        pixelIdx.Resize(cap);
        rayDepthState.Resize(cap);
        if (medStackMeta.Size() > 0u) {
            medStackMeta.Resize(cap);
            medStackIds.Resize(static_cast<size_t>(cap) * kMaxMediumStackDepth);
        }
        coneWidth.Resize(cap);
        coneSpread.Resize(cap);
        hitT.Resize(cap);
        triIdx.Resize(cap);
        instIdx.Resize(cap);
        b1.Resize(cap);
        b2.Resize(cap);
        errX.Resize(cap);
        errY.Resize(cap);
        errZ.Resize(cap);
        rayTime.Resize(cap);
        if (heroLambda.Size() > 0u) heroLambda.Resize(cap);
        if (betaW.Size() > 0u) betaW.Resize(cap);
        if (rayDiff.Size() > 0u) rayDiff.Resize(cap);
        count.Resize(1);
    }

    void EnsureMediumStackAllocated() {
        if (capacity > 0u && medStackMeta.Size() < capacity) medStackMeta.Resize(capacity);
        size_t needIds = static_cast<size_t>(capacity) * kMaxMediumStackDepth;
        if (needIds > 0u && medStackIds.Size() < needIds) medStackIds.Resize(needIds);
    }

    void EnsureSpectral() {
        if (capacity > 0u && heroLambda.Size() < capacity) heroLambda.Resize(capacity);
        if (capacity > 0u && betaW.Size() < capacity) betaW.Resize(capacity);
    }

    void EnsureRayDiff() {
        if (capacity > 0u && rayDiff.Size() < capacity) rayDiff.Resize(capacity);
    }

    struct View {
        float* ox;
        float* oy;
        float* oz;
        float* dx;
        float* dy;
        float* dz;
        float* betaR;
        float* betaG;
        float* betaB;
        uint32_t* prevNOct;
        float* prevPdf;
        uint32_t* pixelIdx;
        uint32_t* medStackIds;
        uint64_t* medStackMeta;
        uint32_t* rayDepthState;
        float* coneWidth;
        float* coneSpread;
        float* hitT;
        uint32_t* triIdx;
        uint32_t* instIdx;
        float* b1;
        float* b2;
        float* errX;
        float* errY;
        float* errZ;
        float* rayTime;
        float* heroLambda;
        float* betaW;
        GpuRayDiff* rayDiff;
        uint32_t* count;
        uint32_t capacity;
    };

    View GetView() {
        return {ox.Data(),
                oy.Data(),
                oz.Data(),
                dx.Data(),
                dy.Data(),
                dz.Data(),
                betaR.Data(),
                betaG.Data(),
                betaB.Data(),
                prevNOct.Data(),
                prevPdf.Data(),
                pixelIdx.Data(),
                medStackIds.Data(),
                medStackMeta.Data(),
                rayDepthState.Data(),
                coneWidth.Data(),
                coneSpread.Data(),
                hitT.Data(),
                triIdx.Data(),
                instIdx.Data(),
                b1.Data(),
                b2.Data(),
                errX.Data(),
                errY.Data(),
                errZ.Data(),
                rayTime.Data(),
                heroLambda.Data(),
                betaW.Data(),
                rayDiff.Data(),
                count.Data(),
                capacity};
    }
};

struct VolumeScatterQueue {
    DeviceBuffer<float> px, py, pz;
    DeviceBuffer<float> wox, woy, woz;
    DeviceBuffer<float> betaR, betaG, betaB;
    DeviceBuffer<float> betaW;
    DeviceBuffer<uint32_t> pixelIdx;
    DeviceBuffer<uint32_t> rayDepthState;
    DeviceBuffer<uint32_t> mediumIdx;
    DeviceBuffer<float> gLocal;
    DeviceBuffer<float> rayTime;
    DeviceBuffer<float> heroLambda;
    DeviceBuffer<float> coneWidth;
    DeviceBuffer<float> coneSpread;
    DeviceBuffer<float> segOx, segOy, segOz;
    DeviceBuffer<float> segT0, segT1, scatterT;
    DeviceBuffer<float> pdfTrans;
    DeviceBuffer<uint32_t> medStackIds;
    DeviceBuffer<uint64_t> medStackMeta;
    DeviceBuffer<uint32_t> count;
    uint32_t capacity = 0;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        px.Resize(cap);
        py.Resize(cap);
        pz.Resize(cap);
        wox.Resize(cap);
        woy.Resize(cap);
        woz.Resize(cap);
        betaR.Resize(cap);
        betaG.Resize(cap);
        betaB.Resize(cap);
        if (betaW.Size() > 0u) betaW.Resize(cap);
        pixelIdx.Resize(cap);
        rayDepthState.Resize(cap);
        mediumIdx.Resize(cap);
        gLocal.Resize(cap);
        rayTime.Resize(cap);
        if (heroLambda.Size() > 0u) heroLambda.Resize(cap);
        coneWidth.Resize(cap);
        coneSpread.Resize(cap);
        segOx.Resize(cap);
        segOy.Resize(cap);
        segOz.Resize(cap);
        segT0.Resize(cap);
        segT1.Resize(cap);
        scatterT.Resize(cap);
        pdfTrans.Resize(cap);
        if (medStackMeta.Size() > 0u) {
            medStackMeta.Resize(cap);
            medStackIds.Resize(static_cast<size_t>(cap) * kMaxMediumStackDepth);
        }
        count.Resize(1);
    }

    void EnsureMediumStackAllocated() {
        if (capacity > 0u && medStackMeta.Size() < capacity) medStackMeta.Resize(capacity);
        size_t needIds = static_cast<size_t>(capacity) * kMaxMediumStackDepth;
        if (needIds > 0u && medStackIds.Size() < needIds) medStackIds.Resize(needIds);
    }

    void EnsureSpectral() {
        if (capacity > 0u && heroLambda.Size() < capacity) heroLambda.Resize(capacity);
        if (capacity > 0u && betaW.Size() < capacity) betaW.Resize(capacity);
    }

    struct View {
        float* px;
        float* py;
        float* pz;
        float* wox;
        float* woy;
        float* woz;
        float* betaR;
        float* betaG;
        float* betaB;
        float* betaW;
        uint32_t* pixelIdx;
        uint32_t* rayDepthState;
        uint32_t* mediumIdx;
        float* gLocal;
        float* rayTime;
        float* heroLambda;
        float* coneWidth;
        float* coneSpread;
        float* segOx;
        float* segOy;
        float* segOz;
        float* segT0;
        float* segT1;
        float* scatterT;
        float* pdfTrans;
        uint32_t* medStackIds;
        uint64_t* medStackMeta;
        uint32_t* count;
        uint32_t capacity;
    };

    View GetView() {
        return {px.Data(),        py.Data(),          pz.Data(),           wox.Data(),
                woy.Data(),       woz.Data(),         betaR.Data(),        betaG.Data(),
                betaB.Data(),     betaW.Data(),       pixelIdx.Data(),     rayDepthState.Data(),
                mediumIdx.Data(), gLocal.Data(),      rayTime.Data(),      heroLambda.Data(),
                coneWidth.Data(), coneSpread.Data(),  segOx.Data(),        segOy.Data(),
                segOz.Data(),     segT0.Data(),       segT1.Data(),        scatterT.Data(),
                pdfTrans.Data(),  medStackIds.Data(), medStackMeta.Data(), count.Data(),
                capacity};
    }
};

struct ShadowRayQueue {
    DeviceBuffer<float> ox, oy, oz;
    DeviceBuffer<float> dx, dy, dz;
    DeviceBuffer<float> tMax;
    DeviceBuffer<float> ldR, ldG, ldB;
    DeviceBuffer<float> rayTime;
    DeviceBuffer<float> heroLambda;
    DeviceBuffer<float> ldW;
    DeviceBuffer<uint32_t> pixelIdx;
    DeviceBuffer<uint32_t> medStackIds;
    DeviceBuffer<uint64_t> medStackMeta;
    DeviceBuffer<uint32_t> count;
    uint32_t capacity = 0;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        ox.Resize(cap);
        oy.Resize(cap);
        oz.Resize(cap);
        dx.Resize(cap);
        dy.Resize(cap);
        dz.Resize(cap);
        tMax.Resize(cap);
        ldR.Resize(cap);
        ldG.Resize(cap);
        ldB.Resize(cap);
        rayTime.Resize(cap);
        if (heroLambda.Size() > 0u) heroLambda.Resize(cap);
        if (ldW.Size() > 0u) ldW.Resize(cap);
        pixelIdx.Resize(cap);
        if (medStackMeta.Size() > 0u) {
            medStackMeta.Resize(cap);
            medStackIds.Resize(static_cast<size_t>(cap) * kMaxMediumStackDepth);
        }
        count.Resize(1);
    }

    void EnsureMediumStackAllocated() {
        if (capacity > 0u && medStackMeta.Size() < capacity) medStackMeta.Resize(capacity);
        size_t needIds = static_cast<size_t>(capacity) * kMaxMediumStackDepth;
        if (needIds > 0u && medStackIds.Size() < needIds) medStackIds.Resize(needIds);
    }

    void EnsureSpectral() {
        if (capacity > 0u && heroLambda.Size() < capacity) heroLambda.Resize(capacity);
        if (capacity > 0u && ldW.Size() < capacity) ldW.Resize(capacity);
    }

    struct View {
        float* ox;
        float* oy;
        float* oz;
        float* dx;
        float* dy;
        float* dz;
        float* tMax;
        float* ldR;
        float* ldG;
        float* ldB;
        float* rayTime;
        float* heroLambda;
        float* ldW;
        uint32_t* pixelIdx;
        uint32_t* medStackIds;
        uint64_t* medStackMeta;
        uint32_t* count;
        uint32_t capacity;
    };

    View GetView() {
        return {ox.Data(),    oy.Data(),       oz.Data(),          dx.Data(),
                dy.Data(),    dz.Data(),       tMax.Data(),        ldR.Data(),
                ldG.Data(),   ldB.Data(),      rayTime.Data(),     heroLambda.Data(),
                ldW.Data(),   pixelIdx.Data(), medStackIds.Data(), medStackMeta.Data(),
                count.Data(), capacity};
    }
};

struct FilmBuffer {
    DeviceBuffer<float> accumR, accumG, accumB;
    DeviceBuffer<float> directR, directG, directB;
    DeviceBuffer<float> volumeR, volumeG, volumeB;
    DeviceBuffer<float> volumeScatterR, volumeScatterG, volumeScatterB;
    DeviceBuffer<float> albedoR, albedoG, albedoB;
    DeviceBuffer<float> normalX, normalY, normalZ;
    DeviceBuffer<float> posX, posY, posZ;
    DeviceBuffer<float> depthAccum;
    DeviceBuffer<float> roughAccum;
    DeviceBuffer<float> metalAccum;
    DeviceBuffer<uint32_t> objectId;
    DeviceBuffer<float> motionX, motionY;
    // Resolved interleaved buffers for OIDN / EXR / AOVs
    DeviceBuffer<float> linearColor;
    DeviceBuffer<float> linearDirect;
    DeviceBuffer<float> linearIndirect;
    DeviceBuffer<float> linearVolume;
    DeviceBuffer<float> linearVolumeScatter;
    DeviceBuffer<float> linearAlbedo;
    DeviceBuffer<float> linearNormal;
    DeviceBuffer<float> linearPos;
    DeviceBuffer<float> linearDepth;
    DeviceBuffer<float> linearRoughness;
    DeviceBuffer<float> linearMetallic;
    DeviceBuffer<float> linearObjectId;
    DeviceBuffer<float> linearMotion;
    DeviceBuffer<float> denoisedColor;
    DeviceBuffer<uint32_t> pixelSamples;
    DeviceBuffer<uint32_t> hitSamples;
    DeviceBuffer<float> filterWeightSum;
    DeviceBuffer<float> curFilterWeight;
    DeviceBuffer<float> prevAccumR, prevAccumG, prevAccumB;
    DeviceBuffer<float> rgbMeanR, rgbMeanG, rgbMeanB;
    DeviceBuffer<float> rgbM2R, rgbM2G, rgbM2B;
    DeviceBuffer<float> linearError;
    DeviceBuffer<uint8_t> pixelConverged;
    DeviceBuffer<uint32_t> dConvergedCount;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t activeWidth = 0;
    uint32_t activeHeight = 0;
    uint32_t sampleCount = 0;
    uint32_t samplerCfg = 0u;
    uint32_t zSobolLog2Spp = 8u;

    void Resize(uint32_t w, uint32_t h) {
        if (w == width && h == height) return;
        width = w;
        height = h;
        activeWidth = w;
        activeHeight = h;
        uint32_t n = w * h;
        accumR.Resize(n);
        accumG.Resize(n);
        accumB.Resize(n);
        directR.Resize(n);
        directG.Resize(n);
        directB.Resize(n);
        volumeR.Resize(n);
        volumeG.Resize(n);
        volumeB.Resize(n);
        volumeScatterR.Resize(n);
        volumeScatterG.Resize(n);
        volumeScatterB.Resize(n);
        albedoR.Resize(n);
        albedoG.Resize(n);
        albedoB.Resize(n);
        normalX.Resize(n);
        normalY.Resize(n);
        normalZ.Resize(n);
        posX.Resize(n);
        posY.Resize(n);
        posZ.Resize(n);
        depthAccum.Resize(n);
        roughAccum.Resize(n);
        metalAccum.Resize(n);
        objectId.Resize(n);
        motionX.Resize(n);
        motionY.Resize(n);
        linearColor.Resize(static_cast<size_t>(n) * 3);
        linearDirect.Resize(static_cast<size_t>(n) * 3);
        linearIndirect.Resize(static_cast<size_t>(n) * 3);
        linearVolume.Resize(static_cast<size_t>(n) * 3);
        linearVolumeScatter.Resize(static_cast<size_t>(n) * 3);
        linearAlbedo.Resize(static_cast<size_t>(n) * 3);
        linearNormal.Resize(static_cast<size_t>(n) * 3);
        linearPos.Resize(static_cast<size_t>(n) * 3);
        linearDepth.Resize(n);
        linearRoughness.Resize(n);
        linearMetallic.Resize(n);
        linearObjectId.Resize(n);
        linearMotion.Resize(static_cast<size_t>(n) * 2);
        denoisedColor.Resize(static_cast<size_t>(n) * 3);
        pixelSamples.Resize(n);
        hitSamples.Resize(n);
        filterWeightSum.Resize(n);
        curFilterWeight.Resize(n);
        prevAccumR.Resize(n);
        prevAccumG.Resize(n);
        prevAccumB.Resize(n);
        rgbMeanR.Resize(n);
        rgbMeanG.Resize(n);
        rgbMeanB.Resize(n);
        rgbM2R.Resize(n);
        rgbM2G.Resize(n);
        rgbM2B.Resize(n);
        linearError.Resize(n);
        pixelConverged.Resize(n);
        dConvergedCount.Resize(1u);
        Reset();
    }

    void SetActiveResolution(uint32_t aw, uint32_t ah) {
        if (width == 0 || height == 0) {
            activeWidth = 0;
            activeHeight = 0;
            return;
        }
        activeWidth = (aw < 1u) ? 1u : ((aw > width) ? width : aw);
        activeHeight = (ah < 1u) ? 1u : ((ah > height) ? height : ah);
    }

    void Reset() {
        accumR.Zero();
        accumG.Zero();
        accumB.Zero();
        directR.Zero();
        directG.Zero();
        directB.Zero();
        volumeR.Zero();
        volumeG.Zero();
        volumeB.Zero();
        volumeScatterR.Zero();
        volumeScatterG.Zero();
        volumeScatterB.Zero();
        albedoR.Zero();
        albedoG.Zero();
        albedoB.Zero();
        normalX.Zero();
        normalY.Zero();
        normalZ.Zero();
        posX.Zero();
        posY.Zero();
        posZ.Zero();
        depthAccum.Zero();
        roughAccum.Zero();
        metalAccum.Zero();
        objectId.Zero();
        motionX.Zero();
        motionY.Zero();
        denoisedColor.Zero();
        pixelSamples.Zero();
        hitSamples.Zero();
        filterWeightSum.Zero();
        curFilterWeight.Zero();
        prevAccumR.Zero();
        prevAccumG.Zero();
        prevAccumB.Zero();
        rgbMeanR.Zero();
        rgbMeanG.Zero();
        rgbMeanB.Zero();
        rgbM2R.Zero();
        rgbM2G.Zero();
        rgbM2B.Zero();
        linearError.Zero();
        pixelConverged.Zero();
        dConvergedCount.Zero();
        sampleCount = 0;
        zSobolLog2Spp = 8u;
    }

    void ResetAsync(cudaStream_t stream) {
        accumR.ZeroAsync(stream);
        accumG.ZeroAsync(stream);
        accumB.ZeroAsync(stream);
        directR.ZeroAsync(stream);
        directG.ZeroAsync(stream);
        directB.ZeroAsync(stream);
        volumeR.ZeroAsync(stream);
        volumeG.ZeroAsync(stream);
        volumeB.ZeroAsync(stream);
        volumeScatterR.ZeroAsync(stream);
        volumeScatterG.ZeroAsync(stream);
        volumeScatterB.ZeroAsync(stream);
        albedoR.ZeroAsync(stream);
        albedoG.ZeroAsync(stream);
        albedoB.ZeroAsync(stream);
        normalX.ZeroAsync(stream);
        normalY.ZeroAsync(stream);
        normalZ.ZeroAsync(stream);
        posX.ZeroAsync(stream);
        posY.ZeroAsync(stream);
        posZ.ZeroAsync(stream);
        depthAccum.ZeroAsync(stream);
        roughAccum.ZeroAsync(stream);
        metalAccum.ZeroAsync(stream);
        objectId.ZeroAsync(stream);
        motionX.ZeroAsync(stream);
        motionY.ZeroAsync(stream);
        denoisedColor.ZeroAsync(stream);
        pixelSamples.ZeroAsync(stream);
        hitSamples.ZeroAsync(stream);
        filterWeightSum.ZeroAsync(stream);
        curFilterWeight.ZeroAsync(stream);
        prevAccumR.ZeroAsync(stream);
        prevAccumG.ZeroAsync(stream);
        prevAccumB.ZeroAsync(stream);
        rgbMeanR.ZeroAsync(stream);
        rgbMeanG.ZeroAsync(stream);
        rgbMeanB.ZeroAsync(stream);
        rgbM2R.ZeroAsync(stream);
        rgbM2G.ZeroAsync(stream);
        rgbM2B.ZeroAsync(stream);
        linearError.ZeroAsync(stream);
        pixelConverged.ZeroAsync(stream);
        dConvergedCount.ZeroAsync(stream);
        sampleCount = 0;
        zSobolLog2Spp = 8u;
    }

    struct View {
        float* accumR;
        float* accumG;
        float* accumB;
        float* directR;
        float* directG;
        float* directB;
        float* volumeR;
        float* volumeG;
        float* volumeB;
        float* volumeScatterR;
        float* volumeScatterG;
        float* volumeScatterB;
        float* albedoR;
        float* albedoG;
        float* albedoB;
        float* normalX;
        float* normalY;
        float* normalZ;
        float* posX;
        float* posY;
        float* posZ;
        float* depthAccum;
        float* roughAccum;
        float* metalAccum;
        uint32_t* objectId;
        float* motionX;
        float* motionY;
        float* linearColor;
        float* linearDirect;
        float* linearIndirect;
        float* linearVolume;
        float* linearVolumeScatter;
        float* linearAlbedo;
        float* linearNormal;
        float* linearPos;
        float* linearDepth;
        float* linearRoughness;
        float* linearMetallic;
        float* linearObjectId;
        float* linearMotion;
        float* denoisedColor;
        uint32_t* pixelSamples;
        uint32_t* hitSamples;
        float* filterWeightSum;
        float* curFilterWeight;
        float* prevAccumR;
        float* prevAccumG;
        float* prevAccumB;
        float* rgbMeanR;
        float* rgbMeanG;
        float* rgbMeanB;
        float* rgbM2R;
        float* rgbM2G;
        float* rgbM2B;
        float* linearError;
        uint8_t* pixelConverged;
        uint32_t* convergedCount;
        uint32_t width;
        uint32_t height;
        uint32_t activeWidth;
        uint32_t activeHeight;
        uint32_t sampleCount;
        uint32_t samplerCfg;
    };

    View GetView() {
        return {accumR.Data(),
                accumG.Data(),
                accumB.Data(),
                directR.Data(),
                directG.Data(),
                directB.Data(),
                volumeR.Data(),
                volumeG.Data(),
                volumeB.Data(),
                volumeScatterR.Data(),
                volumeScatterG.Data(),
                volumeScatterB.Data(),
                albedoR.Data(),
                albedoG.Data(),
                albedoB.Data(),
                normalX.Data(),
                normalY.Data(),
                normalZ.Data(),
                posX.Data(),
                posY.Data(),
                posZ.Data(),
                depthAccum.Data(),
                roughAccum.Data(),
                metalAccum.Data(),
                objectId.Data(),
                motionX.Data(),
                motionY.Data(),
                linearColor.Data(),
                linearDirect.Data(),
                linearIndirect.Data(),
                linearVolume.Data(),
                linearVolumeScatter.Data(),
                linearAlbedo.Data(),
                linearNormal.Data(),
                linearPos.Data(),
                linearDepth.Data(),
                linearRoughness.Data(),
                linearMetallic.Data(),
                linearObjectId.Data(),
                linearMotion.Data(),
                denoisedColor.Data(),
                pixelSamples.Data(),
                hitSamples.Data(),
                filterWeightSum.Data(),
                curFilterWeight.Data(),
                prevAccumR.Data(),
                prevAccumG.Data(),
                prevAccumB.Data(),
                rgbMeanR.Data(),
                rgbMeanG.Data(),
                rgbMeanB.Data(),
                rgbM2R.Data(),
                rgbM2G.Data(),
                rgbM2B.Data(),
                linearError.Data(),
                pixelConverged.Data(),
                dConvergedCount.Data(),
                width,
                height,
                activeWidth,
                activeHeight,
                sampleCount,
                samplerCfg};
    }
};

} // namespace pbrt
