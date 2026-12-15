#pragma once

#include "core/cuda_check.cuh"
#include "core/device_buffer.cuh"
#include "core/math.cuh"
#include "core/ray_differential.cuh"
#include "gpu/pass_resources.cuh"
#include "materials/medium_stack.cuh"
#include "scene/procedural_shader.cuh"

#include <cstdint>
#include <string>
#include <vector>

namespace pbrt {

inline constexpr uint32_t kPixelIdxMask = 0x03FFFFFFu;
inline constexpr uint32_t kPixelFlagTwoSided = 1u << 26u;
inline constexpr uint32_t kPixelFlagPrimaryAov = 1u << 27u;
inline constexpr uint32_t kPixelFlagMediumScatter = 1u << 28u;
inline constexpr uint32_t kPixelFlagSubsurface = 1u << 29u;
inline constexpr uint32_t kPixelFlagSpecular = 1u << 30u;
inline constexpr uint32_t kPixelFlagRestirHandled = 1u << 31u;
inline constexpr uint32_t kShadowFlagShadowCatcher = 1u << 27u;
inline constexpr uint32_t kShadowFlagPrimaryVolScatter = 1u << 28u;
inline constexpr uint32_t kShadowFlagVolume = 1u << 29u;
inline constexpr uint32_t kShadowFlagDirect = 1u << 30u;

inline constexpr uint32_t kMatIdMask = 0x03FFFFFFu;
inline constexpr uint32_t kMatFlagDeferredAlpha = 1u << 26u;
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
PBRT_HD uint32_t IncrementSurfaceDepth(uint32_t depthState) {
    return depthState + 1u;
}
PBRT_HD uint32_t IncrementPassThroughCount(uint32_t depthState) {
    return depthState + 0x100u;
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
                                       uint32_t volDepth = 0u, uint8_t rayVisMask = 0xFFu) {
    return (rayFlags & ~kPixelIdxMask) | (surfaceDepth & 0xFFu) | ((volDepth & 0xFFu) << 8u) |
           (static_cast<uint32_t>(rayVisMask) << 16u);
}
PBRT_HD uint32_t UnpackHitSurfaceDepth(uint32_t hitFlags) {
    return hitFlags & 0xFFu;
}
PBRT_HD uint32_t UnpackHitVolDepth(uint32_t hitFlags) {
    return (hitFlags >> 8u) & 0xFFu;
}
PBRT_HD uint8_t UnpackHitRayVisMask(uint32_t hitFlags) {
    uint32_t m = (hitFlags >> 16u) & 0xFFu;
    return (m == 0u) ? 0xFFu : static_cast<uint8_t>(m);
}

struct alignas(16) GpuProcRawHit {
    float t = kInfinity;
    uint32_t triIdx = 0xFFFFFFFFu;
    uint32_t instIdx = 0xFFFFFFFFu;
    float u = 0.0f;
    float v = 0.0f;
    float errX = 0.0f;
    float errY = 0.0f;
    float errZ = 0.0f;
};
static_assert(sizeof(GpuProcRawHit) == 32u, "GpuProcRawHit must be 32 bytes");
static_assert(alignof(GpuProcRawHit) == 16u, "GpuProcRawHit must be 16-byte aligned");

struct alignas(16) GpuProcShadowIfcState {
    float curOx = 0.0f;
    float curOy = 0.0f;
    float curOz = 0.0f;
    float remT = 0.0f;
    float4 totalTr4{1.0f, 1.0f, 1.0f, 0.0f};
    MediumStack curStack{};
    uint32_t active = 0u;
    uint32_t pad0 = 0u;
};
static_assert(sizeof(GpuProcShadowIfcState) == 80u, "GpuProcShadowIfcState must be 80 bytes");
static_assert(alignof(GpuProcShadowIfcState) == 16u,
              "GpuProcShadowIfcState must be 16-byte aligned");

template <typename T> struct OptionalSidecarBuffer {
    DeviceBuffer<T> data;

    bool IsAllocated() const { return data.Size() > 0u; }

    void Allocate(uint32_t cap) {
        if (cap > 0u && data.Size() < cap) data.Resize(cap);
    }

    void ResizeIfAllocated(uint32_t cap) {
        if (IsAllocated()) Allocate(cap);
    }

    void Free() { data.Free(); }

    void Reset(cudaStream_t stream = nullptr) { data.ZeroAsync(stream); }

    T* Data() { return data.Data(); }
    const T* Data() const { return data.Data(); }
};

struct SpectralSidecar {
    DeviceBuffer<float> heroLambda;
    DeviceBuffer<float> weightW;

    bool IsAllocated() const { return heroLambda.Size() > 0u || weightW.Size() > 0u; }

    void Allocate(uint32_t cap) {
        if (cap == 0u) return;
        EnsureBuffersElems(cap, nullptr, false, heroLambda, weightW);
    }

    void ResizeIfAllocated(uint32_t cap) {
        if (IsAllocated()) Allocate(cap);
    }

    void Free() { FreeBuffers(heroLambda, weightW); }

    void Reset(cudaStream_t stream = nullptr) { ZeroBuffersAsync(stream, heroLambda, weightW); }
};

struct MediumStackSidecar {
    DeviceBuffer<uint32_t> ids;
    DeviceBuffer<uint64_t> meta;

    bool IsAllocated() const { return meta.Size() > 0u; }

    void Allocate(uint32_t cap) {
        if (cap == 0u) return;
        EnsureBufferElems(meta, cap, nullptr, false);
        EnsureBufferElems(ids, static_cast<size_t>(cap) * kMaxMediumStackDepth, nullptr, false);
    }

    void ResizeIfAllocated(uint32_t cap) {
        if (IsAllocated()) Allocate(cap);
    }

    void Free() { FreeBuffers(ids, meta); }

    void Reset(cudaStream_t stream = nullptr) { ZeroBuffersAsync(stream, ids, meta); }
};

using RayDiffSidecar = OptionalSidecarBuffer<GpuRayDiff>;
using ObjectIdSidecar = OptionalSidecarBuffer<uint32_t>;
using PathStateSidecar = OptionalSidecarBuffer<uint32_t>;
using ShadowLinkMaskSidecar = OptionalSidecarBuffer<uint64_t>;

struct MaterialRayDiffSidecar {
    OptionalSidecarBuffer<GpuRayDiff> diff;
    OptionalSidecarBuffer<float4> uvGrad;

    bool IsAllocated() const { return diff.IsAllocated() || uvGrad.IsAllocated(); }

    void Allocate(uint32_t cap) {
        diff.Allocate(cap);
        uvGrad.Allocate(cap);
    }

    void ResizeIfAllocated(uint32_t cap) {
        if (IsAllocated()) Allocate(cap);
    }

    void Free() { FreeBuffers(diff, uvGrad); }

    void Reset(cudaStream_t stream = nullptr) {
        diff.Reset(stream);
        uvGrad.Reset(stream);
    }
};

struct PortalSidecar {
    DeviceBuffer<float> prevOx, prevOy, prevOz;
    DeviceBuffer<uint32_t> prevNOct;

    bool IsAllocated() const { return prevOx.Size() > 0u; }

    void Allocate(uint32_t cap) {
        if (cap == 0u || prevOx.Size() >= cap) return;
        ResizeBuffers(cap, prevOx, prevOy, prevOz, prevNOct);
    }

    void ResizeIfAllocated(uint32_t cap) {
        if (IsAllocated()) Allocate(cap);
    }

    void Free() { FreeBuffers(prevOx, prevOy, prevOz, prevNOct); }

    void Reset(cudaStream_t stream = nullptr) {
        ZeroBuffersAsync(stream, prevOx, prevOy, prevOz, prevNOct);
    }
};

struct RayQueue {
    DeviceBuffer<float> ox, oy, oz;
    DeviceBuffer<float> dx, dy, dz;
    DeviceBuffer<float> betaR, betaG, betaB;
    DeviceBuffer<uint32_t> prevNOct;
    DeviceBuffer<float> prevPdf;
    DeviceBuffer<uint32_t> pixelIdx; // bits 0..25: pixelIdx, 26..31: flags
    MediumStackSidecar mediumStack;
    DeviceBuffer<uint32_t> rayDepthState;
    DeviceBuffer<float> coneWidth;
    DeviceBuffer<float> coneSpread;
    DeviceBuffer<float> rayTime;
    SpectralSidecar spectral;
    RayDiffSidecar rayDiff;
    PathStateSidecar pathState;
    ObjectIdSidecar prevObjectId;
    DeviceBuffer<uint32_t> count;
    uint32_t capacity = 0;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        ResizeBuffers(cap, ox, oy, oz, dx, dy, dz, betaR, betaG, betaB, prevNOct, prevPdf, pixelIdx,
                      rayDepthState, coneWidth, coneSpread, rayTime);
        ResizeIfAllocatedAll(cap, mediumStack, spectral, rayDiff, pathState, prevObjectId);
        count.Resize(1);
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
        uint32_t* pathState;
        uint32_t* prevObjectId;
        uint32_t* count;
        uint32_t capacity;

        bool operator==(const View&) const = default;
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
                mediumStack.ids.Data(),
                mediumStack.meta.Data(),
                rayDepthState.Data(),
                coneWidth.Data(),
                coneSpread.Data(),
                rayTime.Data(),
                spectral.heroLambda.Data(),
                spectral.weightW.Data(),
                rayDiff.Data(),
                pathState.Data(),
                prevObjectId.Data(),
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
    SpectralSidecar spectral;
    PortalSidecar portal;
    PathStateSidecar pathState;
    ObjectIdSidecar prevObjectId;
    DeviceBuffer<uint32_t> count;
    uint32_t capacity = 0;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        ResizeBuffers(cap, dx, dy, dz, betaR, betaG, betaB, prevPdf, flags, pixelIdx);
        ResizeIfAllocatedAll(cap, spectral, portal, pathState, prevObjectId);
        count.Resize(1);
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
        uint32_t* pathState;
        uint32_t* prevObjectId;
        uint32_t* count;
        uint32_t capacity;

        bool operator==(const View&) const = default;
    };

    View GetView() {
        return {dx.Data(),
                dy.Data(),
                dz.Data(),
                betaR.Data(),
                betaG.Data(),
                betaB.Data(),
                prevPdf.Data(),
                flags.Data(),
                pixelIdx.Data(),
                spectral.heroLambda.Data(),
                spectral.weightW.Data(),
                portal.prevOx.Data(),
                portal.prevOy.Data(),
                portal.prevOz.Data(),
                portal.prevNOct.Data(),
                pathState.Data(),
                prevObjectId.Data(),
                count.Data(),
                capacity};
    }
};

struct HitAreaLightQueue {
    DeviceBuffer<float> prevOx, prevOy, prevOz;
    DeviceBuffer<uint32_t> prevNOct;
    DeviceBuffer<float> dirX, dirY, dirZ;
    DeviceBuffer<float> betaR, betaG, betaB;
    DeviceBuffer<float> hitDist;
    DeviceBuffer<float> prevPdf;
    DeviceBuffer<float> uvX, uvY;
    DeviceBuffer<uint32_t> lightId;
    DeviceBuffer<uint32_t> pixelIdx;
    DeviceBuffer<uint32_t> flags;
    SpectralSidecar spectral;
    PathStateSidecar pathState;
    ObjectIdSidecar prevObjectId;
    DeviceBuffer<uint32_t> count;
    uint32_t capacity = 0;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        ResizeBuffers(cap, prevOx, prevOy, prevOz, prevNOct, dirX, dirY, dirZ, betaR, betaG, betaB,
                      hitDist, prevPdf, uvX, uvY, lightId, pixelIdx, flags);
        ResizeIfAllocatedAll(cap, spectral, pathState, prevObjectId);
        count.Resize(1);
    }

    struct View {
        float* prevOx;
        float* prevOy;
        float* prevOz;
        uint32_t* prevNOct;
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
        uint32_t* pathState;
        uint32_t* prevObjectId;
        uint32_t* count;
        uint32_t capacity;

        bool operator==(const View&) const = default;
    };

    View GetView() {
        return {prevOx.Data(),
                prevOy.Data(),
                prevOz.Data(),
                prevNOct.Data(),
                dirX.Data(),
                dirY.Data(),
                dirZ.Data(),
                betaR.Data(),
                betaG.Data(),
                betaB.Data(),
                hitDist.Data(),
                prevPdf.Data(),
                uvX.Data(),
                uvY.Data(),
                lightId.Data(),
                pixelIdx.Data(),
                flags.Data(),
                spectral.heroLambda.Data(),
                spectral.weightW.Data(),
                pathState.Data(),
                prevObjectId.Data(),
                count.Data(),
                capacity};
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
    DeviceBuffer<uint32_t> matIdFlags; // bits 0..26: matId, 27: areaLight, 28: primaryAov, 29:
                                       // nonSms, 30: bitanNeg, 31: tan
    DeviceBuffer<uint32_t> pixelIdx;
    MediumStackSidecar mediumStack;
    DeviceBuffer<uint32_t> rayDepthState;
    DeviceBuffer<float> coneWidth;
    DeviceBuffer<float> coneSpread;
    DeviceBuffer<float> coneFootprint;
    DeviceBuffer<float> rayTime;
    SpectralSidecar spectral;
    ObjectIdSidecar objectId;
    MaterialRayDiffSidecar rayDiff;
    OptionalSidecarBuffer<float4> prefPos;
    OptionalSidecarBuffer<GpuResolvedProcMat> procResolved;
    PathStateSidecar pathState;
    DeviceBuffer<uint32_t> count;
    uint32_t capacity = 0;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        ResizeBuffers(cap, px, py, pz, errDist, woOct, ngOct, nsOct, dpduOct, vcolPacked, betaR,
                      betaG, betaB, uvX, uvY, matIdFlags, pixelIdx, rayDepthState, coneWidth,
                      coneSpread, coneFootprint, rayTime);
        ResizeIfAllocatedAll(cap, mediumStack, spectral, objectId, rayDiff, prefPos, procResolved,
                             pathState);
        count.Resize(1);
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
        float4* prefPos;
        GpuResolvedProcMat* procResolved;
        uint32_t* pathState;
        uint32_t* count;
        uint32_t capacity;

        bool operator==(const View&) const = default;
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
                mediumStack.ids.Data(),
                mediumStack.meta.Data(),
                rayDepthState.Data(),
                coneWidth.Data(),
                coneSpread.Data(),
                coneFootprint.Data(),
                rayTime.Data(),
                spectral.heroLambda.Data(),
                spectral.weightW.Data(),
                objectId.Data(),
                rayDiff.diff.Data(),
                rayDiff.uvGrad.Data(),
                prefPos.Data(),
                procResolved.Data(),
                pathState.Data(),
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
    MediumStackSidecar mediumStack;
    DeviceBuffer<uint32_t> rayDepthState;
    DeviceBuffer<float> coneWidth;
    DeviceBuffer<float> coneSpread;
    DeviceBuffer<float> rayTime;
    SpectralSidecar spectral;
    PathStateSidecar pathState;
    DeviceBuffer<uint32_t> count;
    uint32_t capacity = 0;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        ResizeBuffers(cap, ox, oy, oz, dx, dy, dz, tMax, entryPx, entryPy, entryPz, entryNOct, albR,
                      albG, albB, mfpR, mfpG, mfpB, betaR, betaG, betaB, sssObjId, sssMatId,
                      sssFlags, pixelIdx, rayDepthState, coneWidth, coneSpread, rayTime);
        ResizeIfAllocatedAll(cap, mediumStack, spectral, pathState);
        count.Resize(1);
    }

    struct View {
        bool operator==(const View&) const = default;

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
        uint32_t* pathState;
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
                mediumStack.ids.Data(),
                mediumStack.meta.Data(),
                rayDepthState.Data(),
                coneWidth.Data(),
                coneSpread.Data(),
                rayTime.Data(),
                spectral.heroLambda.Data(),
                spectral.weightW.Data(),
                pathState.Data(),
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
    MediumStackSidecar mediumStack;
    DeviceBuffer<uint32_t> rayDepthState;
    DeviceBuffer<float> coneWidth;
    DeviceBuffer<float> coneSpread;
    DeviceBuffer<float> rayTime;
    SpectralSidecar spectral;
    PathStateSidecar pathState;
    DeviceBuffer<uint32_t> count;
    uint32_t capacity = 0;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        ResizeBuffers(cap, px, py, pz, hitDist, errDist, woOct, ngOct, nsOct, entryPx, entryPy,
                      entryPz, sssEntryNOct, sssAlbR, sssAlbG, sssAlbB, sssMfpR, sssMfpG, sssMfpB,
                      sssExitUvX, sssExitUvY, sssConeFootprint, betaR, betaG, betaB, sssObjId,
                      sssMatId, sssFlags, pixelIdx, rayDepthState, coneWidth, coneSpread, rayTime);
        ResizeIfAllocatedAll(cap, mediumStack, spectral, pathState);
        count.Resize(1);
    }

    struct View {
        bool operator==(const View&) const = default;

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
        uint32_t* pathState;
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
                mediumStack.ids.Data(),
                mediumStack.meta.Data(),
                rayDepthState.Data(),
                coneWidth.Data(),
                coneSpread.Data(),
                rayTime.Data(),
                spectral.heroLambda.Data(),
                spectral.weightW.Data(),
                pathState.Data(),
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
    MediumStackSidecar mediumStack;
    DeviceBuffer<uint32_t> rayDepthState;
    DeviceBuffer<float> coneWidth;
    DeviceBuffer<float> coneSpread;
    DeviceBuffer<float> hitT;
    DeviceBuffer<uint32_t> triIdx;
    DeviceBuffer<uint32_t> instIdx;
    DeviceBuffer<float> b1, b2;
    DeviceBuffer<float> errX, errY, errZ;
    DeviceBuffer<float> rayTime;
    SpectralSidecar spectral;
    RayDiffSidecar rayDiff;
    PathStateSidecar pathState;
    ObjectIdSidecar prevObjectId;
    DeviceBuffer<uint32_t> count;
    uint32_t capacity = 0;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        ResizeBuffers(cap, ox, oy, oz, dx, dy, dz, betaR, betaG, betaB, prevNOct, prevPdf, pixelIdx,
                      rayDepthState, coneWidth, coneSpread, hitT, triIdx, instIdx, b1, b2, errX,
                      errY, errZ, rayTime);
        ResizeIfAllocatedAll(cap, mediumStack, spectral, rayDiff, pathState, prevObjectId);
        count.Resize(1);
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
        uint32_t* pathState;
        uint32_t* prevObjectId;
        uint32_t* count;
        uint32_t capacity;

        bool operator==(const View&) const = default;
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
                mediumStack.ids.Data(),
                mediumStack.meta.Data(),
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
                spectral.heroLambda.Data(),
                spectral.weightW.Data(),
                rayDiff.Data(),
                pathState.Data(),
                prevObjectId.Data(),
                count.Data(),
                capacity};
    }
};

struct VolumeScatterQueue {
    DeviceBuffer<float> px, py, pz;
    DeviceBuffer<float> wox, woy, woz;
    DeviceBuffer<float> betaR, betaG, betaB;
    DeviceBuffer<uint32_t> pixelIdx;
    DeviceBuffer<uint32_t> rayDepthState;
    DeviceBuffer<uint32_t> mediumIdx;
    DeviceBuffer<float> gLocal;
    DeviceBuffer<float> rayTime;
    SpectralSidecar spectral;
    DeviceBuffer<float> coneWidth;
    DeviceBuffer<float> coneSpread;
    DeviceBuffer<float> segOx, segOy, segOz;
    DeviceBuffer<float> segT0, segT1, scatterT;
    DeviceBuffer<float> pdfTrans;
    MediumStackSidecar mediumStack;
    PathStateSidecar pathState;
    DeviceBuffer<uint32_t> count;
    uint32_t capacity = 0;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        ResizeBuffers(cap, px, py, pz, wox, woy, woz, betaR, betaG, betaB, pixelIdx, rayDepthState,
                      mediumIdx, gLocal, rayTime, coneWidth, coneSpread, segOx, segOy, segOz, segT0,
                      segT1, scatterT, pdfTrans);
        ResizeIfAllocatedAll(cap, spectral, mediumStack, pathState);
        count.Resize(1);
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
        uint32_t* pathState;
        uint32_t* count;
        uint32_t capacity;

        bool operator==(const View&) const = default;
    };

    View GetView() {
        return {px.Data(),
                py.Data(),
                pz.Data(),
                wox.Data(),
                woy.Data(),
                woz.Data(),
                betaR.Data(),
                betaG.Data(),
                betaB.Data(),
                spectral.weightW.Data(),
                pixelIdx.Data(),
                rayDepthState.Data(),
                mediumIdx.Data(),
                gLocal.Data(),
                rayTime.Data(),
                spectral.heroLambda.Data(),
                coneWidth.Data(),
                coneSpread.Data(),
                segOx.Data(),
                segOy.Data(),
                segOz.Data(),
                segT0.Data(),
                segT1.Data(),
                scatterT.Data(),
                pdfTrans.Data(),
                mediumStack.ids.Data(),
                mediumStack.meta.Data(),
                pathState.Data(),
                count.Data(),
                capacity};
    }
};

struct ShadowRayQueue {
    DeviceBuffer<float> ox, oy, oz;
    DeviceBuffer<float> dx, dy, dz;
    DeviceBuffer<float> tMax;
    DeviceBuffer<float> ldR, ldG, ldB;
    DeviceBuffer<float> rayTime;
    SpectralSidecar spectral;
    DeviceBuffer<uint32_t> pixelIdx;
    MediumStackSidecar mediumStack;
    PathStateSidecar pathState;
    ShadowLinkMaskSidecar shadowLinkMask;
    OptionalSidecarBuffer<uint32_t> shadowPassTag;
    DeviceBuffer<uint32_t> count;
    uint32_t capacity = 0;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        ResizeBuffers(cap, ox, oy, oz, dx, dy, dz, tMax, ldR, ldG, ldB, rayTime, pixelIdx);
        ResizeIfAllocatedAll(cap, spectral, mediumStack, pathState, shadowLinkMask, shadowPassTag);
        count.Resize(1);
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
        uint32_t* pathState;
        uint64_t* shadowLinkMask;
        uint32_t* shadowPassTag;
        uint32_t* count;
        uint32_t capacity;

        bool operator==(const View&) const = default;
    };

    View GetView() {
        return {ox.Data(),
                oy.Data(),
                oz.Data(),
                dx.Data(),
                dy.Data(),
                dz.Data(),
                tMax.Data(),
                ldR.Data(),
                ldG.Data(),
                ldB.Data(),
                rayTime.Data(),
                spectral.heroLambda.Data(),
                spectral.weightW.Data(),
                pixelIdx.Data(),
                mediumStack.ids.Data(),
                mediumStack.meta.Data(),
                pathState.Data(),
                shadowLinkMask.Data(),
                shadowPassTag.Data(),
                count.Data(),
                capacity};
    }
};

struct PassFilmBuffers {
    GpuPassFilmView hostView{};
    DeviceBuffer<float> alphaAccum;
    DeviceBuffer<float> linearAlpha;
    DeviceBuffer<float> scLitR, scLitG, scLitB;
    DeviceBuffer<float> scUnoccR, scUnoccG, scUnoccB;
    DeviceBuffer<float> scBgR, scBgG, scBgB;
    DeviceBuffer<uint32_t> scSamples;
    DeviceBuffer<float> linearShadowCatcher;
    DeviceBuffer<float> lightGroupAccum;
    DeviceBuffer<float> linearLightGroups;
    DeviceBuffer<float> lpeAccum;
    DeviceBuffer<float> linearLpe;
    DeviceBuffer<GpuLpeDfa> dLpeDfa;
    DeviceBuffer<uint2> cryptoObjSlots;
    DeviceBuffer<uint2> cryptoMatSlots;
    DeviceBuffer<float> linearCryptoObj;
    DeviceBuffer<float> linearCryptoMat;
    DeviceBuffer<GpuPassFilmView> dView;
    std::vector<std::string> lightGroupNames;
    std::vector<std::string> lpeNames;
    std::string cryptoObjManifest;
    std::string cryptoMatManifest;
    const uint32_t* objectCryptoHashesPtr = nullptr;
    const uint32_t* materialCryptoHashesPtr = nullptr;
    uint64_t lpeSpecHash = 0ull;
    uint32_t objectCryptoHashCount = 0u;
    uint32_t materialCryptoHashCount = 0u;
    uint32_t lightGroupCount = 0u;
    uint32_t lpeCount = 0u;
    uint32_t passAovFlags = kPassAovNone;
    uint32_t capacity = 0u;

    bool HasAlpha() const { return (passAovFlags & kPassAovAlpha) != 0u; }
    bool HasShadowCatcher() const { return (passAovFlags & kPassAovShadowCatcher) != 0u; }
    bool HasLightGroups() const { return (passAovFlags & kPassAovLightGroups) != 0u; }
    bool HasLpe() const { return (passAovFlags & kPassAovLpe) != 0u; }
    bool HasCryptomatte() const { return (passAovFlags & kPassAovCryptomatte) != 0u; }

    void SyncView(cudaStream_t stream = nullptr) {
        if (passAovFlags == kPassAovNone) return;
        hostView = GpuPassFilmView{};
        hostView.alphaAccum = alphaAccum.Data();
        hostView.linearAlpha = linearAlpha.Data();
        hostView.scLitR = scLitR.Data();
        hostView.scLitG = scLitG.Data();
        hostView.scLitB = scLitB.Data();
        hostView.scUnoccR = scUnoccR.Data();
        hostView.scUnoccG = scUnoccG.Data();
        hostView.scUnoccB = scUnoccB.Data();
        hostView.scBgR = scBgR.Data();
        hostView.scBgG = scBgG.Data();
        hostView.scBgB = scBgB.Data();
        hostView.scSamples = scSamples.Data();
        hostView.linearShadowCatcher = linearShadowCatcher.Data();
        hostView.lightGroupAccum = HasLightGroups() ? lightGroupAccum.Data() : nullptr;
        hostView.linearLightGroups = HasLightGroups() ? linearLightGroups.Data() : nullptr;
        hostView.lpeAccum = HasLpe() ? lpeAccum.Data() : nullptr;
        hostView.linearLpe = HasLpe() ? linearLpe.Data() : nullptr;
        hostView.lpeDfa = (HasLpe() && dLpeDfa.Size() > 0u) ? dLpeDfa.Data() : nullptr;
        hostView.cryptoObjSlots = HasCryptomatte() ? cryptoObjSlots.Data() : nullptr;
        hostView.cryptoMatSlots = HasCryptomatte() ? cryptoMatSlots.Data() : nullptr;
        hostView.linearCryptoObj = HasCryptomatte() ? linearCryptoObj.Data() : nullptr;
        hostView.linearCryptoMat = HasCryptomatte() ? linearCryptoMat.Data() : nullptr;
        hostView.objectCryptoHashes = HasCryptomatte() ? objectCryptoHashesPtr : nullptr;
        hostView.materialCryptoHashes = HasCryptomatte() ? materialCryptoHashesPtr : nullptr;
        hostView.passAovFlags = passAovFlags;
        hostView.objectCryptoHashCount = HasCryptomatte() ? objectCryptoHashCount : 0u;
        hostView.materialCryptoHashCount = HasCryptomatte() ? materialCryptoHashCount : 0u;
        hostView.lightGroupCount = HasLightGroups() ? lightGroupCount : 0u;
        hostView.lpeCount = HasLpe() ? lpeCount : 0u;
        hostView.filmPixelCount = capacity;
        if (dView.Size() < 1u) dView.Resize(1u);
        CUDA_CHECK(cudaMemcpyAsync(dView.Data(), &hostView, sizeof(GpuPassFilmView),
                                   cudaMemcpyHostToDevice, stream));
    }

    void DisablePassAov(uint32_t flag, cudaStream_t stream = nullptr) {
        if ((passAovFlags & flag) == 0u) return;
        passAovFlags &= ~flag;
        if (passAovFlags != kPassAovNone) SyncView(stream);
    }

    void EnsureAlpha(uint32_t pixelCount, cudaStream_t stream = nullptr) {
        if (pixelCount == 0u) return;
        bool needUpload = !HasAlpha() || (dView.Size() < 1u) || (capacity != pixelCount);
        passAovFlags |= kPassAovAlpha;
        if (pixelCount > capacity) capacity = pixelCount;
        if (EnsureBuffersElems(pixelCount, stream, true, alphaAccum, linearAlpha)) {
            needUpload = true;
        }
        if (needUpload) SyncView(stream);
    }

    void EnsureShadowCatcher(uint32_t pixelCount, cudaStream_t stream = nullptr) {
        if (pixelCount == 0u) return;
        EnsureAlpha(pixelCount, stream);
        bool needUpload = !HasShadowCatcher() || (dView.Size() < 1u) || (capacity != pixelCount);
        passAovFlags |= kPassAovShadowCatcher;
        if (pixelCount > capacity) capacity = pixelCount;
        if (EnsureBuffersElems(pixelCount, stream, true, scLitR, scLitG, scLitB, scUnoccR, scUnoccG,
                               scUnoccB, scBgR, scBgG, scBgB, scSamples)) {
            needUpload = true;
        }
        if (EnsureBufferElems(linearShadowCatcher, static_cast<size_t>(pixelCount) * 3u, stream,
                              true)) {
            needUpload = true;
        }
        if (needUpload) SyncView(stream);
    }

    void DisableShadowCatcher(cudaStream_t stream = nullptr) {
        DisablePassAov(kPassAovShadowCatcher, stream);
    }

    void EnsureLightGroups(uint32_t pixelCount, const std::vector<std::string>& names,
                           cudaStream_t stream = nullptr) {
        if (pixelCount == 0u) return;
        uint32_t grpCount = names.empty() ? 1u : static_cast<uint32_t>(names.size());
        if (grpCount > kMaxLightGroups) grpCount = kMaxLightGroups;
        const size_t needElems = static_cast<size_t>(grpCount) * pixelCount * 3u;
        bool needUpload = !HasLightGroups() || (lightGroupCount != grpCount) ||
                          (capacity != pixelCount) || (dView.Size() < 1u);
        passAovFlags |= kPassAovLightGroups;
        if (pixelCount > capacity) capacity = pixelCount;
        lightGroupCount = grpCount;
        lightGroupNames = names.empty() ? std::vector<std::string>{"default"} : names;
        if (lightGroupNames.size() > kMaxLightGroups) {
            lightGroupNames.resize(kMaxLightGroups);
        }
        if (EnsureBuffersElems(needElems, stream, true, lightGroupAccum, linearLightGroups)) {
            needUpload = true;
        }
        if (needUpload) SyncView(stream);
    }

    void DisableLightGroups(cudaStream_t stream = nullptr) {
        DisablePassAov(kPassAovLightGroups, stream);
    }

    void EnsureLpe(uint32_t pixelCount, const std::vector<std::string>& names, const GpuLpeDfa& dfa,
                   uint64_t specHash, cudaStream_t stream = nullptr) {
        if (pixelCount == 0u || dfa.aovCount == 0u) return;
        uint32_t nAov = (dfa.aovCount > kMaxLpeAovs) ? kMaxLpeAovs : dfa.aovCount;
        const size_t needElems = static_cast<size_t>(nAov) * pixelCount * 3u;
        bool dfaChanged = (lpeSpecHash != specHash) || (dLpeDfa.Size() < 1u);
        bool needUpload = !HasLpe() || (lpeCount != nAov) || (capacity != pixelCount) ||
                          dfaChanged || (dView.Size() < 1u);
        passAovFlags |= kPassAovLpe;
        if (pixelCount > capacity) capacity = pixelCount;
        lpeCount = nAov;
        lpeNames = names;
        if (lpeNames.size() > nAov) lpeNames.resize(nAov);
        if (dfaChanged) {
            EnsureBufferElems(dLpeDfa, 1u, stream, false);
            CUDA_CHECK(cudaMemcpyAsync(dLpeDfa.Data(), &dfa, sizeof(GpuLpeDfa),
                                       cudaMemcpyHostToDevice, stream));
            lpeSpecHash = specHash;
        }
        if (EnsureBuffersElems(needElems, stream, true, lpeAccum, linearLpe)) {
            needUpload = true;
        }
        if (needUpload) SyncView(stream);
    }

    void DisableLpe(cudaStream_t stream = nullptr) { DisablePassAov(kPassAovLpe, stream); }

    void EnsureCryptomatte(uint32_t pixelCount, const uint32_t* objHashes, uint32_t objHashCount,
                           const uint32_t* matHashes, uint32_t matHashCount,
                           std::string objManifest, std::string matManifest,
                           cudaStream_t stream = nullptr) {
        if (pixelCount == 0u) return;
        const size_t slotElems = static_cast<size_t>(pixelCount) * kCryptoMaxSlots;
        const size_t layerElems = static_cast<size_t>(kCryptoLayerCount) * pixelCount * 4u;
        bool ptrChanged =
            (objectCryptoHashesPtr != objHashes) || (objectCryptoHashCount != objHashCount) ||
            (materialCryptoHashesPtr != matHashes) || (materialCryptoHashCount != matHashCount);
        bool needUpload =
            !HasCryptomatte() || (capacity != pixelCount) || ptrChanged || (dView.Size() < 1u);
        passAovFlags |= kPassAovCryptomatte;
        if (pixelCount > capacity) capacity = pixelCount;
        objectCryptoHashesPtr = objHashes;
        objectCryptoHashCount = objHashCount;
        materialCryptoHashesPtr = matHashes;
        materialCryptoHashCount = matHashCount;
        cryptoObjManifest = std::move(objManifest);
        cryptoMatManifest = std::move(matManifest);
        if (EnsureBuffersElems(slotElems, stream, true, cryptoObjSlots, cryptoMatSlots)) {
            needUpload = true;
        }
        if (EnsureBuffersElems(layerElems, stream, true, linearCryptoObj, linearCryptoMat)) {
            needUpload = true;
        }
        if (needUpload) SyncView(stream);
    }

    void DisableCryptomatte(cudaStream_t stream = nullptr) {
        DisablePassAov(kPassAovCryptomatte, stream);
    }

    void ResizeIfAllocated(uint32_t pixelCount, cudaStream_t stream = nullptr) {
        if (passAovFlags == kPassAovNone || pixelCount == 0u) return;
        bool changed = (capacity != pixelCount);
        capacity = pixelCount;
        if (HasAlpha() && EnsureBuffersElems(pixelCount, stream, false, alphaAccum, linearAlpha)) {
            changed = true;
        }
        if (HasShadowCatcher()) {
            if (EnsureBuffersElems(pixelCount, stream, false, scLitR, scLitG, scLitB, scUnoccR,
                                   scUnoccG, scUnoccB, scBgR, scBgG, scBgB, scSamples)) {
                changed = true;
            }
            if (EnsureBufferElems(linearShadowCatcher, static_cast<size_t>(pixelCount) * 3u, stream,
                                  false)) {
                changed = true;
            }
        }
        if (HasLightGroups() && lightGroupCount > 0u) {
            size_t need = static_cast<size_t>(lightGroupCount) * pixelCount * 3u;
            if (EnsureBuffersElems(need, stream, false, lightGroupAccum, linearLightGroups)) {
                changed = true;
            }
        }
        if (HasLpe() && lpeCount > 0u) {
            size_t need = static_cast<size_t>(lpeCount) * pixelCount * 3u;
            if (EnsureBuffersElems(need, stream, false, lpeAccum, linearLpe)) {
                changed = true;
            }
        }
        if (HasCryptomatte()) {
            size_t slotElems = static_cast<size_t>(pixelCount) * kCryptoMaxSlots;
            size_t layerElems = static_cast<size_t>(kCryptoLayerCount) * pixelCount * 4u;
            if (EnsureBuffersElems(slotElems, stream, false, cryptoObjSlots, cryptoMatSlots)) {
                changed = true;
            }
            if (EnsureBuffersElems(layerElems, stream, false, linearCryptoObj, linearCryptoMat)) {
                changed = true;
            }
        }
        if (changed) SyncView(stream);
    }

    void ResetShadowCatcherAsync(cudaStream_t stream) {
        if (!HasShadowCatcher()) return;
        ZeroBuffersAsync(stream, scLitR, scLitG, scLitB, scUnoccR, scUnoccG, scUnoccB, scBgR, scBgG,
                         scBgB, scSamples, linearShadowCatcher);
    }

    void ResetAsync(cudaStream_t stream) {
        if (HasAlpha()) ZeroBuffersAsync(stream, alphaAccum, linearAlpha);
        ResetShadowCatcherAsync(stream);
        ZeroBuffersAsync(stream, lightGroupAccum, linearLightGroups, lpeAccum, linearLpe,
                         cryptoObjSlots, cryptoMatSlots, linearCryptoObj, linearCryptoMat);
    }

    const GpuPassFilmView* DeviceView() const {
        return (passAovFlags != kPassAovNone && dView.Size() > 0u) ? dView.Data() : nullptr;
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
    PassFilmBuffers passBuffers;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t activeWidth = 0;
    uint32_t activeHeight = 0;
    uint32_t sampleCount = 0;
    uint32_t samplerCfg = 0u;
    uint32_t zSobolLog2Spp = 8u;
    uint32_t bounceCtrl = kBounceCtrlDefault;

    void Resize(uint32_t w, uint32_t h) {
        if (w == width && h == height) return;
        width = w;
        height = h;
        activeWidth = w;
        activeHeight = h;
        uint32_t n = w * h;
        ResizeBuffers(n, accumR, accumG, accumB, directR, directG, directB, volumeR, volumeG,
                      volumeB, volumeScatterR, volumeScatterG, volumeScatterB, albedoR, albedoG,
                      albedoB, normalX, normalY, normalZ, posX, posY, posZ, depthAccum, roughAccum,
                      metalAccum, objectId, motionX, motionY, linearDepth, linearRoughness,
                      linearMetallic, linearObjectId, pixelSamples, hitSamples, filterWeightSum,
                      curFilterWeight, prevAccumR, prevAccumG, prevAccumB, rgbMeanR, rgbMeanG,
                      rgbMeanB, rgbM2R, rgbM2G, rgbM2B, linearError, pixelConverged);
        ResizeBuffers(static_cast<size_t>(n) * 3, linearColor, linearDirect, linearIndirect,
                      linearVolume, linearVolumeScatter, linearAlbedo, linearNormal, linearPos,
                      denoisedColor);
        linearMotion.Resize(static_cast<size_t>(n) * 2);
        dConvergedCount.Resize(1u);
        passBuffers.ResizeIfAllocated(n);
        Reset();
    }

    void EnsureAlphaAllocated(cudaStream_t stream = nullptr) {
        passBuffers.EnsureAlpha(width * height, stream);
    }

    void EnsureShadowCatcherAllocated(cudaStream_t stream = nullptr) {
        passBuffers.EnsureShadowCatcher(width * height, stream);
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
        ResetAsync(nullptr);
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }

    void ResetAsync(cudaStream_t stream) {
        ZeroBuffersAsync(stream, accumR, accumG, accumB, directR, directG, directB, volumeR,
                         volumeG, volumeB, volumeScatterR, volumeScatterG, volumeScatterB, albedoR,
                         albedoG, albedoB, normalX, normalY, normalZ, posX, posY, posZ, depthAccum,
                         roughAccum, metalAccum, objectId, motionX, motionY, linearColor,
                         linearDirect, linearIndirect, linearVolume, linearVolumeScatter,
                         linearAlbedo, linearNormal, linearPos, linearDepth, linearRoughness,
                         linearMetallic, linearObjectId, linearMotion, denoisedColor, pixelSamples,
                         hitSamples, filterWeightSum, curFilterWeight, prevAccumR, prevAccumG,
                         prevAccumB, rgbMeanR, rgbMeanG, rgbMeanB, rgbM2R, rgbM2G, rgbM2B,
                         linearError, pixelConverged, dConvergedCount);
        passBuffers.ResetAsync(stream);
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
        uint32_t bounceCtrl;
        const GpuPassFilmView* passFilm;

        bool operator==(const View&) const = default;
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
                samplerCfg,
                bounceCtrl,
                passBuffers.DeviceView()};
    }
};

enum ClosureQueueCounterIdx : uint32_t {
    kClosureCounterTotal = 0u,
    kClosureCounterBucketMask = 1u,
    kClosureCounterMatteEnd = 2u,
    kClosureCounterGlossyEnd = 3u,
    kClosureCounterCount = 4u,
};

struct BounceQueueCounters {
    uint32_t* missCount = nullptr;
    uint32_t* hitLightCount = nullptr;
    uint32_t* matteCount = nullptr;
    uint32_t* glossyCount = nullptr;
    uint32_t* glassMirrorCount = nullptr;
    uint32_t* specialMatCount = nullptr;
    uint32_t* sssRay0Count = nullptr;
    uint32_t* mediumRayCount = nullptr;
    uint32_t* volScatterCount = nullptr;
    uint32_t* shadowCount = nullptr;
    uint32_t* nextRayCount = nullptr;
    uint32_t* rayCursors = nullptr;
    uint32_t* closureStdCount = nullptr;
};

} // namespace pbrt
