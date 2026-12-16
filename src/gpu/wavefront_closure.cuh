#pragma once

#include "core/device_buffer.cuh"
#include "gpu/wavefront_queues.cuh"
#include "materials/closure.cuh"
#include "materials/material.cuh"
#include "scene/device_scene_view.cuh"

#include <cstdint>
#include <vector>

namespace pbrt {

enum ClosureHitFlags : uint32_t {
    kClosureHitFlagNone = 0u,
    kClosureHitFlagPrimaryAov = 1u << 0u,
    kClosureHitFlagFromAreaLight = 1u << 1u,
    kClosureHitFlagFromNonSms = 1u << 2u,
    kClosureHitFlagHasTangent = 1u << 3u,
    kClosureHitFlagDeferredAlpha = 1u << 4u,
    kClosureHitFlagHasLayeredBotExt = 1u << 5u,
    kClosureHitFlagBounceDead = 1u << 6u,
    kClosureHitFlagHasGlass = 1u << 7u,
    kClosureHitFlagEnteringGlass = 1u << 8u,
    kClosureHitFlagRestirDi = 1u << 9u,
    kClosureHitFlagRestirGi = 1u << 10u,
};

enum ClosureBucketFlags : uint32_t {
    kClosureBucketNone = 0u,
    kClosureBucketDiffuse = 1u << 0u,
    kClosureBucketGlossy = 1u << 1u,
    kClosureBucketGlass = 1u << 2u,
    kClosureBucketGeneral = 1u << 3u,
    kClosureBucketUnpartitioned = 1u << 4u,
    kClosureBucketAll =
        kClosureBucketDiffuse | kClosureBucketGlossy | kClosureBucketGlass | kClosureBucketGeneral,
};

struct LayeredBottomSidecar {
    DeviceBuffer<GpuMaterial> botMat;
    DeviceBuffer<GpuMaterialExt> botExt;

    bool IsAllocated() const { return botMat.Size() > 0u || botExt.Size() > 0u; }

    void Allocate(uint32_t cap) {
        if (cap == 0u) return;
        EnsureBuffersElems(cap, nullptr, true, botMat, botExt);
    }

    void ResizeIfAllocated(uint32_t cap) {
        if (IsAllocated()) Allocate(cap);
    }

    void Free() { FreeBuffers(botMat, botExt); }

    void Reset(cudaStream_t stream = nullptr) { ZeroBuffersAsync(stream, botMat, botExt); }
};

struct ClosureQueue {
    DeviceBuffer<float> px, py, pz;
    DeviceBuffer<float> errDist;
    DeviceBuffer<uint32_t> woOct;
    DeviceBuffer<uint32_t> ngOct;
    DeviceBuffer<uint32_t> nsOct;
    DeviceBuffer<uint32_t> dpduOct;
    DeviceBuffer<float> betaR, betaG, betaB;
    DeviceBuffer<uint32_t> pixelIdx;
    DeviceBuffer<uint32_t> hitFlags;
    DeviceBuffer<uint32_t> rayDepthState;
    DeviceBuffer<float> coneWidth;
    DeviceBuffer<float> coneSpread;
    DeviceBuffer<float> rayTime;
    DeviceBuffer<uint4> closureVecs;
    MediumStackSidecar mediumStack;
    SpectralSidecar spectral;
    DeviceBuffer<uint2> spectralGlassMeta;
    ObjectIdSidecar objectId;
    RayDiffSidecar rayDiff;
    PathStateSidecar pathState;
    DeviceBuffer<uint32_t> count;
    uint32_t capacity = 0u;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        ResizeBuffers(cap, px, py, pz, errDist, woOct, ngOct, nsOct, dpduOct, betaR, betaG, betaB,
                      pixelIdx, hitFlags, rayDepthState, coneWidth, coneSpread, rayTime);
        closureVecs.Resize(static_cast<size_t>(kClosureUint4Count) * cap);
        closureVecs.ZeroAsync(nullptr);
        ResizeIfAllocatedAll(cap, mediumStack, spectral, objectId, rayDiff, pathState);
        if (spectral.IsAllocated()) EnsureBuffersElems(cap, nullptr, true, spectralGlassMeta);
        count.Resize(kClosureCounterCount);
        count.ZeroAsync(nullptr);
    }

    void DownloadClosures(std::vector<SurfaceClosure>* out, uint32_t nCount) const {
        out->assign(nCount, SurfaceClosure{});
        if (nCount == 0u || capacity == 0u || closureVecs.Empty()) return;
        uint32_t n = (nCount < capacity) ? nCount : capacity;
        std::vector<uint4> plane(n);
        for (uint32_t v = 0u; v < kClosureUint4Count; ++v) {
            CUDA_CHECK(cudaMemcpy(plane.data(),
                                  closureVecs.Data() + static_cast<size_t>(v) * capacity,
                                  static_cast<size_t>(n) * sizeof(uint4), cudaMemcpyDeviceToHost));
            for (uint32_t s = 0u; s < n; ++s) {
                reinterpret_cast<uint4*>(&(*out)[s])[v] = plane[s];
            }
        }
    }

    struct View {
        float* px = nullptr;
        float* py = nullptr;
        float* pz = nullptr;
        float* errDist = nullptr;
        uint32_t* woOct = nullptr;
        uint32_t* ngOct = nullptr;
        uint32_t* nsOct = nullptr;
        uint32_t* dpduOct = nullptr;
        float* betaR = nullptr;
        float* betaG = nullptr;
        float* betaB = nullptr;
        uint32_t* pixelIdx = nullptr;
        uint32_t* hitFlags = nullptr;
        uint32_t* rayDepthState = nullptr;
        float* coneWidth = nullptr;
        float* coneSpread = nullptr;
        float* rayTime = nullptr;
        uint4* closureVecs = nullptr;
        uint32_t* medStackIds = nullptr;
        uint64_t* medStackMeta = nullptr;
        float* heroLambda = nullptr;
        float* betaW = nullptr;
        uint2* spectralGlassMeta = nullptr;
        uint32_t* objectId = nullptr;
        GpuRayDiff* rayDiff = nullptr;
        uint32_t* pathState = nullptr;
        uint32_t* count = nullptr;
        uint32_t capacity = 0u;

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
                betaR.Data(),
                betaG.Data(),
                betaB.Data(),
                pixelIdx.Data(),
                hitFlags.Data(),
                rayDepthState.Data(),
                coneWidth.Data(),
                coneSpread.Data(),
                rayTime.Data(),
                closureVecs.Data(),
                mediumStack.ids.Data(),
                mediumStack.meta.Data(),
                spectral.heroLambda.Data(),
                spectral.weightW.Data(),
                spectralGlassMeta.Data(),
                objectId.Data(),
                rayDiff.Data(),
                pathState.Data(),
                count.Data(),
                capacity};
    }
};

PBRT_D uint4 LoadClosureVecSoADev(const ClosureQueue::View& q, uint32_t slot, uint32_t vecIdx) {
    return q.closureVecs[static_cast<size_t>(vecIdx) * q.capacity + slot];
}

PBRT_D void StoreClosureVecSoADev(const ClosureQueue::View& q, uint32_t slot, uint32_t vecIdx,
                                  uint4 v) {
    q.closureVecs[static_cast<size_t>(vecIdx) * q.capacity + slot] = v;
}

PBRT_D uint4 LoadClosureHeader0(const ClosureQueue::View& q, uint32_t slot) {
    return LoadClosureVecSoADev(q, slot, 0u);
}

PBRT_D uint4 LoadClosureHeader1(const ClosureQueue::View& q, uint32_t slot) {
    return LoadClosureVecSoADev(q, slot, 1u);
}

PBRT_D uint4 LoadClosureHeader2(const ClosureQueue::View& q, uint32_t slot) {
    return LoadClosureVecSoADev(q, slot, 2u);
}

PBRT_D uint4 LoadClosureHeader6(const ClosureQueue::View& q, uint32_t slot) {
    return LoadClosureVecSoADev(q, slot, 6u);
}

PBRT_D uint4 LoadClosureHeader7(const ClosureQueue::View& q, uint32_t slot) {
    return LoadClosureVecSoADev(q, slot, 7u);
}

PBRT_D uint4 LoadClosureHeader8(const ClosureQueue::View& q, uint32_t slot) {
    return LoadClosureVecSoADev(q, slot, 8u);
}

PBRT_D uint4 LoadClosureLobeVec(const ClosureQueue::View& q, uint32_t slot, uint32_t lobeIdx,
                                uint32_t subVec) {
    return LoadClosureVecSoADev(
        q, slot, kClosureHeaderUint4Count + lobeIdx * kClosureLobeUint4Count + subVec);
}

PBRT_HD uint8_t UnpackClosureLobeCount(uint4 h7) {
    return static_cast<uint8_t>((h7.w >> 8u) & 0xFFu);
}

PBRT_D Vec3f UnpackVec3FromUint4(uint4 v) {
#if defined(__CUDA_ARCH__)
    return Vec3f(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z));
#else
    (void)v;
    return Vec3f(0.0f);
#endif
}

PBRT_D void StoreClosureEtaOverridesSoA(const ClosureQueue::View& q, uint32_t slot, float etaI,
                                        float etaT) {
#if defined(__CUDA_ARCH__)
    uint4 h1 = LoadClosureHeader1(q, slot);
    h1.x = __float_as_uint(etaI);
    h1.y = __float_as_uint(etaT);
    StoreClosureVecSoADev(q, slot, 1u, h1);
#else
    (void)q;
    (void)slot;
    (void)etaI;
    (void)etaT;
#endif
}

PBRT_D void StoreClosureSpectralGlassMetaSoA(const ClosureQueue::View& q, uint32_t slot,
                                             uint32_t etaIMatId, uint32_t etaTMatId) {
    if (q.spectralGlassMeta != nullptr) {
        q.spectralGlassMeta[slot] = make_uint2(etaIMatId, etaTMatId);
    }
}

PBRT_D void LoadClosureSpectralGlassMetaSoA(const ClosureQueue::View& q, uint32_t slot,
                                            uint32_t* etaIMatIdOut, uint32_t* etaTMatIdOut) {
    if (q.spectralGlassMeta != nullptr) {
        uint2 m = q.spectralGlassMeta[slot];
        *etaIMatIdOut = m.x;
        *etaTMatIdOut = m.y;
    }
}

PBRT_D_NOINLINE void StoreClosureSoARawDev(uint4* __restrict__ closureVecs, uint32_t capacity,
                                           uint32_t slot, const SurfaceClosure* __restrict__ src) {
    const uint4* srcVec = reinterpret_cast<const uint4*>(src);
    uint4* __restrict__ base = closureVecs + slot;
    const size_t stride = capacity;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (uint32_t k = 0u; k < kClosureHeaderUint4Count; ++k) {
        base[static_cast<size_t>(k) * stride] = srcVec[k];
    }
    uint32_t nLobes = (src->lobeCount < kMaxClosureLobes) ? static_cast<uint32_t>(src->lobeCount)
                                                          : kMaxClosureLobes;
    uint32_t lobeVecs = nLobes * kClosureLobeUint4Count;
    for (uint32_t k = 0u; k < lobeVecs; ++k) {
        base[static_cast<size_t>(kClosureHeaderUint4Count + k) * stride] =
            srcVec[kClosureHeaderUint4Count + k];
    }
}

PBRT_D void StoreClosureSoADev(const ClosureQueue::View& q, uint32_t slot,
                               const SurfaceClosure& src) {
    StoreClosureSoARawDev(q.closureVecs, q.capacity, slot, &src);
}

PBRT_D_NOINLINE void LoadClosureSoARawDev(const uint4* __restrict__ closureVecs, uint32_t capacity,
                                          uint32_t slot, SurfaceClosure* __restrict__ dst) {
    uint4* dstVec = reinterpret_cast<uint4*>(dst);
    const uint4* __restrict__ base = closureVecs + slot;
    const size_t stride = capacity;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (uint32_t k = 0u; k < kClosureHeaderUint4Count; ++k) {
        dstVec[k] = base[static_cast<size_t>(k) * stride];
    }
    uint32_t nLobes = (dst->lobeCount < kMaxClosureLobes) ? static_cast<uint32_t>(dst->lobeCount)
                                                          : kMaxClosureLobes;
    uint32_t lobeVecs = nLobes * kClosureLobeUint4Count;
    for (uint32_t k = 0u; k < lobeVecs; ++k) {
        dstVec[kClosureHeaderUint4Count + k] =
            base[static_cast<size_t>(kClosureHeaderUint4Count + k) * stride];
    }
}

PBRT_D void LoadClosureSoADev(const ClosureQueue::View& q, uint32_t slot,
                              SurfaceClosure* __restrict__ dst) {
    LoadClosureSoARawDev(q.closureVecs, q.capacity, slot, dst);
}

PBRT_D uint4 LoadClosureHeader0RawDev(const uint4* __restrict__ closureVecs, uint32_t capacity,
                                      uint32_t slot) {
    (void)capacity;
    return closureVecs[slot];
}

PBRT_D_NOINLINE void CopyClosureSoASlotRawDev(const uint4* __restrict__ srcVecs, uint32_t srcCap,
                                              uint32_t srcSlot, uint4* __restrict__ dstVecs,
                                              uint32_t dstCap, uint32_t dstSlot) {
    const uint4* __restrict__ srcBase = srcVecs + srcSlot;
    uint4* __restrict__ dstBase = dstVecs + dstSlot;
    const size_t srcStride = srcCap;
    const size_t dstStride = dstCap;
    uint4 h7{};
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (uint32_t k = 0u; k < kClosureHeaderUint4Count; ++k) {
        uint4 v = srcBase[static_cast<size_t>(k) * srcStride];
        dstBase[static_cast<size_t>(k) * dstStride] = v;
        if (k == 7u) {
            h7 = v;
        }
    }
    uint32_t rawLobes = static_cast<uint32_t>(UnpackClosureLobeCount(h7));
    uint32_t nLobes = (rawLobes < kMaxClosureLobes) ? rawLobes : kMaxClosureLobes;
    uint32_t lobeVecs = nLobes * kClosureLobeUint4Count;
    for (uint32_t k = 0u; k < lobeVecs; ++k) {
        size_t plane = static_cast<size_t>(kClosureHeaderUint4Count + k);
        dstBase[plane * dstStride] = srcBase[plane * srcStride];
    }
}

PBRT_D bool ClosureIsInterfaceSoADev(const ClosureQueue::View& q, uint32_t slot, uint32_t cFlags,
                                     uint8_t cLobeCount) {
    if ((cFlags & kClosureFlagInterface) == 0u || cLobeCount != 1u) return false;
    uint4 l0v3 = LoadClosureLobeVec(q, slot, 0u, 3u);
    return static_cast<ClosureLobeKind>(l0v3.z & 0xFFu) == ClosureLobeKind::kInterface;
}

PBRT_D uint8_t ClosureFindGlassLobeSoADev(const ClosureQueue::View& q, uint32_t slot,
                                          uint8_t cLobeCount, uint16_t* lobeFlagsOut = nullptr,
                                          float* lobeEtaOut = nullptr) {
#if defined(__CUDA_ARCH__)
    uint8_t n =
        (cLobeCount < kMaxClosureLobes) ? cLobeCount : static_cast<uint8_t>(kMaxClosureLobes);
    for (uint8_t j = 0u; j < n; ++j) {
        uint4 lv3 = LoadClosureLobeVec(q, slot, j, 3u);
        auto kind = static_cast<ClosureLobeKind>(lv3.z & 0xFFu);
        if (kind == ClosureLobeKind::kDeltaGlass || kind == ClosureLobeKind::kMicrofacetGlass) {
            float w = __uint_as_float(LoadClosureLobeVec(q, slot, j, 0u).w);
            float sw = __uint_as_float(LoadClosureLobeVec(q, slot, j, 1u).w);
            if (w > 0.0f || sw > 0.0f) {
                if (lobeFlagsOut != nullptr) *lobeFlagsOut = static_cast<uint16_t>(lv3.w & 0xFFFFu);
                if (lobeEtaOut != nullptr) {
                    *lobeEtaOut = __uint_as_float(LoadClosureLobeVec(q, slot, j, 2u).z);
                }
                return j;
            }
        }
    }
#else
    (void)q;
    (void)slot;
    (void)cLobeCount;
    (void)lobeFlagsOut;
    (void)lobeEtaOut;
#endif
    return 0xFFu;
}

PBRT_D bool ClosureIsAnisotropicSoADev(const ClosureQueue::View& q, uint32_t slot, uint32_t cFlags,
                                       uint8_t cLobeCount) {
#if defined(__CUDA_ARCH__)
    if ((cFlags & kClosureFlagHair) != 0u) return true;
    uint8_t n =
        (cLobeCount < kMaxClosureLobes) ? cLobeCount : static_cast<uint8_t>(kMaxClosureLobes);
    for (uint8_t j = 0u; j < n; ++j) {
        uint4 lv3 = LoadClosureLobeVec(q, slot, j, 3u);
        auto kind = static_cast<ClosureLobeKind>(lv3.z & 0xFFu);
        if (kind == ClosureLobeKind::kNone || kind == ClosureLobeKind::kDiffuseEon ||
            kind == ClosureLobeKind::kDiffuseTransmission ||
            kind == ClosureLobeKind::kSubstrateDiffuse || kind == ClosureLobeKind::kDeltaReflect ||
            kind == ClosureLobeKind::kDeltaGlass || kind == ClosureLobeKind::kInterface ||
            kind == ClosureLobeKind::kSheenLtc) {
            continue;
        }
        if (kind == ClosureLobeKind::kHair) return true;
        uint4 lv2 = LoadClosureLobeVec(q, slot, j, 2u);
        if (fabsf(__uint_as_float(lv2.x) - __uint_as_float(lv2.y)) > 1e-4f) return true;
    }
#else
    (void)q;
    (void)slot;
    (void)cFlags;
    (void)cLobeCount;
#endif
    return false;
}

PBRT_D bool ClosureIsSmsSpecularLobeSoADev(const ClosureQueue::View& q, uint32_t slot,
                                           uint8_t cLobeCount, const ClosureSample& cs) {
    if (!cs.isDelta) return false;
    if (cs.lobeKind == ClosureLobeKind::kDeltaGlass) return true;
    if (cs.lobeKind == ClosureLobeKind::kDeltaReflect && cs.lobeIdx < cLobeCount &&
        cs.lobeIdx < kMaxClosureLobes) {
        uint4 lv3 = LoadClosureLobeVec(q, slot, cs.lobeIdx, 3u);
        return static_cast<LobeFresnelKind>((lv3.z >> 8u) & 0xFFu) == LobeFresnelKind::kPerfect;
    }
    return false;
}

namespace kernels {

void LaunchResetClosureQueues(uint32_t* standardCount, uint32_t* specialCount, cudaStream_t stream);

}

struct ClosureQueues {
    ClosureQueue standard;
    ClosureQueue special;
    LayeredBottomSidecar layeredBottom;

    void Resize(uint32_t cap, bool allocSpecial = false) {
        standard.Resize(cap);
        if (allocSpecial || special.capacity > 0u) {
            EnsureSpecialAllocated(cap);
        }
        if (layeredBottom.IsAllocated()) {
            layeredBottom.ResizeIfAllocated(special.capacity);
        }
    }

    void EnsureSpecialAllocated(uint32_t cap) {
        if (cap == 0u) return;
        special.Resize(cap);
        if (standard.mediumStack.IsAllocated()) special.mediumStack.Allocate(special.capacity);
        if (standard.spectral.IsAllocated()) {
            special.spectral.Allocate(special.capacity);
            EnsureBuffersElems(special.capacity, nullptr, true, special.spectralGlassMeta);
        }
        if (standard.objectId.IsAllocated()) special.objectId.Allocate(special.capacity);
        if (standard.rayDiff.IsAllocated()) special.rayDiff.Allocate(special.capacity);
        if (standard.pathState.IsAllocated()) special.pathState.Allocate(special.capacity);
        layeredBottom.ResizeIfAllocated(special.capacity);
    }

    void EnsureLayeredBottomAllocated(uint32_t cap) {
        if (cap == 0u) return;
        EnsureSpecialAllocated(cap);
        layeredBottom.Allocate(special.capacity);
    }

    void EnsureMediumStackAllocated() {
        if (standard.capacity > 0u) standard.mediumStack.Allocate(standard.capacity);
        if (special.capacity > 0u) special.mediumStack.Allocate(special.capacity);
    }

    void EnsureSpectralAllocated() {
        if (standard.capacity > 0u) {
            standard.spectral.Allocate(standard.capacity);
            EnsureBuffersElems(standard.capacity, nullptr, true, standard.spectralGlassMeta);
        }
        if (special.capacity > 0u) {
            special.spectral.Allocate(special.capacity);
            EnsureBuffersElems(special.capacity, nullptr, true, special.spectralGlassMeta);
        }
    }

    void EnsureObjectIdAllocated() {
        if (standard.capacity > 0u) standard.objectId.Allocate(standard.capacity);
        if (special.capacity > 0u) special.objectId.Allocate(special.capacity);
    }

    void EnsureRayDiffAllocated() {
        if (standard.capacity > 0u) standard.rayDiff.Allocate(standard.capacity);
        if (special.capacity > 0u) special.rayDiff.Allocate(special.capacity);
    }

    void EnsurePathStateAllocated() {
        if (standard.capacity > 0u) standard.pathState.Allocate(standard.capacity);
        if (special.capacity > 0u) special.pathState.Allocate(special.capacity);
    }

    void ResetCountsAsync(cudaStream_t stream) {
        kernels::LaunchResetClosureQueues(standard.count.Data(), special.count.Data(), stream);
    }

    struct View {
        ClosureQueue::View standard{};
        ClosureQueue::View special{};
        GpuMaterial* layeredBotMat = nullptr;
        GpuMaterialExt* layeredBotExt = nullptr;

        bool operator==(const View&) const = default;
    };

    View GetView() {
        return {standard.GetView(), special.GetView(), layeredBottom.botMat.Data(),
                layeredBottom.botExt.Data()};
    }
};

namespace kernels {

struct StandardShadeViews {
    DeviceSceneView scene;
    ClosureQueue::View closures;
    RayQueue::View nextRays;
    ShadowRayQueue::View shadowQ;
    FilmBuffer::View film;

    bool operator==(const StandardShadeViews&) const = default;
};

struct ClosestHitViews {
    DeviceSceneView scene;
    RayQueue::View rays;
    MissQueue::View missQ;
    HitAreaLightQueue::View lightQ;
    MaterialEvalQueue::View matteQ;
    MaterialEvalQueue::View glossyQ;
    MaterialEvalQueue::View glassMirrorQ;
    MaterialEvalQueue::View specialMatQ;
    MediumRayQueue::View mediumQ;
    FilmBuffer::View film;

    bool operator==(const ClosestHitViews&) const = default;
};

struct ShadowTraceViews {
    DeviceSceneView scene;
    ShadowRayQueue::View shadowQ;
    FilmBuffer::View film;

    bool operator==(const ShadowTraceViews&) const = default;
};

struct SssTraceViews {
    DeviceSceneView scene;
    SssRayQueue::View sssRays;
    SubsurfaceWalkQueue::View sssWalkQ;

    bool operator==(const SssTraceViews&) const = default;
};

struct VolumeScatterViews {
    DeviceSceneView scene;
    VolumeScatterQueue::View volScatterQ;
    RayQueue::View nextRays;
    ShadowRayQueue::View shadowQ;
    FilmBuffer::View film;

    bool operator==(const VolumeScatterViews&) const = default;
};

struct SpecialClosureViews {
    DeviceSceneView scene;
    ClosureQueues::View queues;
    RayQueue::View nextRays;
    ShadowRayQueue::View shadowQ;
    FilmBuffer::View film;

    bool operator==(const SpecialClosureViews&) const = default;
};

void LaunchEvalSurfaceClosure(bool allowSpecial, uint32_t grid, DeviceSceneView scene,
                              MaterialEvalQueue::View q, ClosureQueues::View out, uint32_t depth,
                              uint32_t sampleIdx, uint32_t activeWidth, uint32_t samplerCfg,
                              uint32_t bounceCtrl, cudaStream_t stream);

void LaunchEvalStandardClosuresBatch(uint32_t grid, DeviceSceneView scene,
                                     MaterialEvalQueue::View matteQ,
                                     MaterialEvalQueue::View glossyQ,
                                     MaterialEvalQueue::View glassMirrorQ,
                                     ClosureQueue::View outStandard, uint32_t* outSpecialCount,
                                     uint32_t depth, uint32_t bounceCtrl, cudaStream_t stream);

} // namespace kernels
} // namespace pbrt
