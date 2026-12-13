#pragma once

#include "accel/bvh_common.cuh"
#include "accel/extra_primitives.cuh"
#include "core/cuda_check.cuh"
#include "core/math.cuh"
#include "core/ray_differential.cuh"
#include "gpu/wavefront_queues.cuh"
#include "lights/light_eval.cuh"
#include "materials/material.cuh"
#include "materials/medium_stack.cuh"
#include "media/medium.cuh"
#include "scene/scene.hpp"
#include "spectral/spectral_eval.cuh"

namespace pbrt {

inline constexpr uint32_t kMediumHitAnalyticInst = kHitInstMediumAnalytic;
inline constexpr uint32_t kMediumHitExtraPrimInst = kHitInstMediumExtraPrim;

PBRT_D uint32_t WarpAtomicInc(uint32_t* counter) {
#if defined(__CUDA_ARCH__)
    uint32_t mask = __activemask();
    uint32_t laneId = 0u;
    asm("mov.u32 %0, %%laneid;" : "=r"(laneId));
    uint32_t activeCount = static_cast<uint32_t>(__popc(mask));
    uint32_t leader = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
    uint32_t base = 0u;
    if (laneId == leader) {
        base = atomicAdd(counter, activeCount);
    }
    base = __shfl_sync(mask, base, static_cast<int>(leader));
    uint32_t prefix = static_cast<uint32_t>(__popc(mask & ((1u << laneId) - 1u)));
    return base + prefix;
#else
    (void)counter;
    return 0u;
#endif
}

PBRT_D void AtomicAddRgbChannel(float* __restrict__ dstR, float* __restrict__ dstG,
                                float* __restrict__ dstB, uint32_t pix, const Vec3f& wc) {
#if defined(__CUDA_ARCH__)
    if (wc.x != 0.0f && dstR != nullptr) atomicAdd(&dstR[pix], wc.x);
    if (wc.y != 0.0f && dstG != nullptr) atomicAdd(&dstG[pix], wc.y);
    if (wc.z != 0.0f && dstB != nullptr) atomicAdd(&dstB[pix], wc.z);
#else
    (void)dstR;
    (void)dstG;
    (void)dstB;
    (void)pix;
    (void)wc;
#endif
}

PBRT_D void AddFilmRadiancePtrs(float filterW, float* __restrict__ accumR,
                                float* __restrict__ accumG, float* __restrict__ accumB,
                                float* __restrict__ directR, float* __restrict__ directG,
                                float* __restrict__ directB, uint32_t pix, const Vec3f& c,
                                bool isDirect) {
    if (!IsFinite(c)) return;
    Vec3f wc = c * filterW;
    AtomicAddRgbChannel(accumR, accumG, accumB, pix, wc);
    if (isDirect) {
        AtomicAddRgbChannel(directR, directG, directB, pix, wc);
    }
}

PBRT_D void AddFilmRadiance(FilmBuffer::View film, uint32_t pix, const Vec3f& c,
                            bool isDirect = false) {
    float fw = (film.curFilterWeight != nullptr) ? film.curFilterWeight[pix] : 1.0f;
    AddFilmRadiancePtrs(fw, film.accumR, film.accumG, film.accumB, film.directR, film.directG,
                        film.directB, pix, c, isDirect);
}

PBRT_D void AddFilmVolumeRadiance(FilmBuffer::View film, uint32_t pix, const Vec3f& c,
                                  bool isPrimaryScatter = false) {
    float fw = (film.curFilterWeight != nullptr) ? film.curFilterWeight[pix] : 1.0f;
    AddFilmRadiancePtrs(fw, film.volumeR, film.volumeG, film.volumeB, film.volumeScatterR,
                        film.volumeScatterG, film.volumeScatterB, pix, c, isPrimaryScatter);
}

PBRT_D void AddFilmPrimaryAlpha(const FilmBuffer::View& film, uint32_t pix, float alphaVal) {
#if defined(__CUDA_ARCH__)
    if (film.passFilm != nullptr && (film.passFilm->passAovFlags & kPassAovAlpha) != 0u &&
        film.passFilm->alphaAccum != nullptr) {
        atomicAdd(&film.passFilm->alphaAccum[pix], alphaVal);
    }
#else
    (void)film;
    (void)pix;
    (void)alphaVal;
#endif
}

PBRT_D_NOINLINE void DepositPassRadianceDev(const GpuPassFilmView* pf, float filterW, uint32_t pix,
                                            Vec3f c, uint32_t passTag) {
#if defined(__CUDA_ARCH__)
    if (pf == nullptr || !IsFinite(c) || pix >= pf->filmPixelCount) return;
    Vec3f wc = c * filterW;
    if (wc.x == 0.0f && wc.y == 0.0f && wc.z == 0.0f) return;
    if ((pf->passAovFlags & kPassAovLightGroups) != 0u && pf->lightGroupAccum != nullptr &&
        pf->lightGroupCount > 0u) {
        uint32_t g = UnpackPassTagGroup(passTag);
        if (g >= pf->lightGroupCount) g = 0u;
        size_t base = (static_cast<size_t>(g) * pf->filmPixelCount + pix) * 3u;
        if (wc.x != 0.0f) atomicAdd(&pf->lightGroupAccum[base + 0u], wc.x);
        if (wc.y != 0.0f) atomicAdd(&pf->lightGroupAccum[base + 1u], wc.y);
        if (wc.z != 0.0f) atomicAdd(&pf->lightGroupAccum[base + 2u], wc.z);
    }
    if ((pf->passAovFlags & kPassAovLpe) != 0u && pf->lpeAccum != nullptr && pf->lpeCount > 0u) {
        uint16_t mask = UnpackPassTagLpeMask(passTag);
        if (mask != 0u) {
            uint32_t nLpe = (pf->lpeCount < kMaxLpeAovs) ? pf->lpeCount : kMaxLpeAovs;
            for (uint32_t k = 0u; k < nLpe; ++k) {
                if ((mask & (1u << k)) == 0u) continue;
                size_t base = (static_cast<size_t>(k) * pf->filmPixelCount + pix) * 3u;
                if (wc.x != 0.0f) atomicAdd(&pf->lpeAccum[base + 0u], wc.x);
                if (wc.y != 0.0f) atomicAdd(&pf->lpeAccum[base + 1u], wc.y);
                if (wc.z != 0.0f) atomicAdd(&pf->lpeAccum[base + 2u], wc.z);
            }
        }
    }
#else
    (void)pf;
    (void)filterW;
    (void)pix;
    (void)c;
    (void)passTag;
#endif
}

PBRT_D_NOINLINE void DepositPassRadianceFromPathDev(const GpuPassFilmView* pf, float filterW,
                                                    uint32_t pix, Vec3f c, uint8_t curLpeState,
                                                    uint8_t lightSym, uint32_t lightGroupId) {
    if (pf == nullptr) return;
    uint16_t lpeMask = 0u;
    if ((pf->passAovFlags & kPassAovLpe) != 0u && pf->lpeDfa != nullptr) {
        lpeMask = EvalLpeAcceptMask(pf->lpeDfa, curLpeState, lightSym, lightGroupId);
    }
    DepositPassRadianceDev(pf, filterW, pix, c, PackPassTag(lightGroupId, lpeMask));
}

PBRT_D_NOINLINE uint32_t CryptoHashFallbackIdDev(bool isMaterial, uint32_t id) {
    return CryptoHashFallbackId(isMaterial, id);
}

PBRT_D void InsertCryptoSlotDev(uint2* slots, uint32_t pix, uint32_t hashBits) {
    if (slots == nullptr || hashBits == 0u) return;
    uint2* row = slots + static_cast<size_t>(pix) * kCryptoMaxSlots;
    for (uint32_t s = 0u; s < kCryptoMaxSlots; ++s) {
        uint2 cur = row[s];
        if (cur.x == hashBits) {
            row[s].y = cur.y + 1u;
            return;
        }
        if (cur.x == 0u) {
            row[s] = make_uint2(hashBits, 1u);
            return;
        }
    }
}

PBRT_D_NOINLINE void RecordCryptomatteHitDev(const GpuPassFilmView* pf, uint32_t pix,
                                             uint32_t objId, uint32_t matId) {
    if (pf == nullptr || (pf->passAovFlags & kPassAovCryptomatte) == 0u ||
        pix >= pf->filmPixelCount) {
        return;
    }
    if (objId != kInvalidIndex) {
        uint32_t objHash = (pf->objectCryptoHashes != nullptr && objId < pf->objectCryptoHashCount)
                               ? pf->objectCryptoHashes[objId]
                               : CryptoHashFallbackIdDev(false, objId);
        InsertCryptoSlotDev(pf->cryptoObjSlots, pix, objHash);
    }
    if (matId != kInvalidIndex) {
        uint32_t matHash =
            (pf->materialCryptoHashes != nullptr && matId < pf->materialCryptoHashCount)
                ? pf->materialCryptoHashes[matId]
                : CryptoHashFallbackIdDev(true, matId);
        InsertCryptoSlotDev(pf->cryptoMatSlots, pix, matHash);
    }
}

PBRT_D_NOINLINE void RecordPrimaryPassHitDev(const GpuPassFilmView* pf, uint32_t pix,
                                             uint32_t objId, uint32_t matId, bool addAlpha) {
    if (pf == nullptr) return;
#if defined(__CUDA_ARCH__)
    if (addAlpha && (pf->passAovFlags & kPassAovAlpha) != 0u && pf->alphaAccum != nullptr) {
        atomicAdd(&pf->alphaAccum[pix], 1.0f);
    }
#else
    (void)addAlpha;
#endif
    if ((pf->passAovFlags & kPassAovCryptomatte) != 0u) {
        RecordCryptomatteHitDev(pf, pix, objId, matId);
    }
}

PBRT_HD uint32_t ComputeHitObjectId(const TriShading& ts, uint32_t instIdx) {
    return (instIdx != 0xFFFFFFFFu) ? (instIdx + 1u)
                                    : ((ts.objectId != 0u) ? ts.objectId : (ts.matId + 1u));
}

PBRT_D uint32_t PackVcol888(const Vec3f& c) {
    uint32_t r = static_cast<uint32_t>(Clamp(c.x, 0.0f, 1.0f) * 255.0f + 0.5f);
    uint32_t g = static_cast<uint32_t>(Clamp(c.y, 0.0f, 1.0f) * 255.0f + 0.5f);
    uint32_t b = static_cast<uint32_t>(Clamp(c.z, 0.0f, 1.0f) * 255.0f + 0.5f);
    return r | (g << 8u) | (b << 16u) | 0xFF000000u;
}

struct MediumStackRef {
    const uint32_t* ids = nullptr;
    const uint64_t* meta = nullptr;
    uint32_t cap = 0u;
    uint32_t slot = 0u;
};

PBRT_HD uint32_t LoadTopDielectricMatIdRef(const MediumStackRef& ref,
                                           const GpuMaterial* materials = nullptr) {
    return LoadTopDielectricMatId(ref.ids, ref.meta, ref.cap, ref.slot, materials);
}

PBRT_HD int32_t LoadTopMediumIdRef(const MediumStackRef& ref, const GpuMaterial* materials,
                                   const GpuMaterialExt* matExt) {
    return LoadTopMediumId(ref.ids, ref.meta, ref.slot, materials, matExt);
}

PBRT_HD void CopyMediumStackRef(uint32_t* dstIds, uint64_t* dstMeta, uint32_t dstCap,
                                uint32_t dstSlot, const MediumStackRef& src) {
    CopyMediumStackSlot(dstIds, dstMeta, dstCap, dstSlot, src.ids, src.meta, src.cap, src.slot);
}

PBRT_HD void WriteQueueMediumStack(uint32_t* dstIds, uint64_t* dstMeta, uint32_t dstCap,
                                   uint32_t dstSlot, const MediumStackRef& src) {
    CopyMediumStackRef(dstIds, dstMeta, dstCap, dstSlot, src);
}

PBRT_HD void WriteQueueMediumStack(uint32_t* dstIds, uint64_t* dstMeta, uint32_t dstCap,
                                   uint32_t dstSlot, const MediumStack& src) {
    StoreMediumStack(dstIds, dstMeta, dstCap, dstSlot, src);
}

PBRT_D float4* PushMaterialHit(
    MaterialEvalQueue::View q, const Point3f& p, float errDist, const Vec3f& wo, const Normal3f& ng,
    const Normal3f& ns, uint32_t dpduOct, bool writeDpdu, const Vec3f& beta, const Vec2f& uv,
    uint32_t matIdFlags, uint32_t pix, const MediumStackRef& medRef, uint32_t depthState,
    float coneWidth, float coneSpread, float coneFootprint, float rayTime = 0.0f,
    float heroLambda = 0.0f, float betaW = 0.0f, uint32_t vcolPacked = 0xFFFFFFFFu,
    uint32_t objectId = 0u, const GpuRayDiff* inRayDiffs = nullptr, uint32_t inRaySlot = 0u,
    float4 uvGrad = make_float4(0.0f, 0.0f, 0.0f, 0.0f), uint32_t pathState = 0u) {
    uint32_t idx = WarpAtomicInc(q.count);
    if (idx >= q.capacity) return nullptr;
    q.px[idx] = p.x;
    q.py[idx] = p.y;
    q.pz[idx] = p.z;
    q.errDist[idx] = errDist;
    q.woOct[idx] = EncodeOctUnit(wo);
    q.ngOct[idx] = EncodeOctUnit(ng);
    q.nsOct[idx] = EncodeOctUnit(ns);
    if (writeDpdu) {
        q.dpduOct[idx] = dpduOct;
    }
    if (q.vcolPacked != nullptr) q.vcolPacked[idx] = vcolPacked;
    q.betaR[idx] = beta.x;
    q.betaG[idx] = beta.y;
    q.betaB[idx] = beta.z;
    q.uvX[idx] = uv.x;
    q.uvY[idx] = uv.y;
    q.matIdFlags[idx] = matIdFlags;
    q.pixelIdx[idx] = pix;
    CopyMediumStackRef(q.medStackIds, q.medStackMeta, q.capacity, idx, medRef);
    if (q.rayDepthState != nullptr) q.rayDepthState[idx] = depthState;
    if (q.coneWidth != nullptr) q.coneWidth[idx] = coneWidth;
    if (q.coneSpread != nullptr) q.coneSpread[idx] = coneSpread;
    if (q.coneFootprint != nullptr) q.coneFootprint[idx] = coneFootprint;
    if (q.rayTime != nullptr) q.rayTime[idx] = rayTime;
    if (q.heroLambda != nullptr) q.heroLambda[idx] = heroLambda;
    if (q.betaW != nullptr) q.betaW[idx] = betaW;
    if (q.objectId != nullptr) q.objectId[idx] = objectId;
    if (q.uvGrad != nullptr) q.uvGrad[idx] = uvGrad;
    if (q.rayDiff != nullptr) {
        q.rayDiff[idx] = (inRayDiffs != nullptr) ? inRayDiffs[inRaySlot] : GpuRayDiff::Invalid();
    }
    if (q.pathState != nullptr) q.pathState[idx] = pathState;
    return (q.prefPos != nullptr) ? &q.prefPos[idx] : nullptr;
}

template <typename MedArg = MediumStackRef>
PBRT_D void PushSssRay(SssRayQueue::View q, const Ray& ray, const Point3f& entryP,
                       uint32_t entryNOct, const Vec3f& alb, const Vec3f& mfp, const Vec3f& beta,
                       uint32_t sssObjId, uint32_t sssMatId, uint32_t sssFlags, uint32_t pix,
                       const MedArg& medArg, uint32_t depthState, float coneWidth, float coneSpread,
                       float rayTime = 0.0f, float heroLambda = 0.0f, float betaW = 0.0f,
                       uint32_t pathState = 0u) {
    if (q.ox == nullptr) return;
    uint32_t idx = WarpAtomicInc(q.count);
    if (idx >= q.capacity) return;
    q.ox[idx] = ray.o.x;
    q.oy[idx] = ray.o.y;
    q.oz[idx] = ray.o.z;
    q.dx[idx] = ray.d.x;
    q.dy[idx] = ray.d.y;
    q.dz[idx] = ray.d.z;
    q.tMax[idx] = ray.tMax;
    q.entryPx[idx] = entryP.x;
    q.entryPy[idx] = entryP.y;
    q.entryPz[idx] = entryP.z;
    q.entryNOct[idx] = entryNOct;
    q.albR[idx] = alb.x;
    q.albG[idx] = alb.y;
    q.albB[idx] = alb.z;
    q.mfpR[idx] = mfp.x;
    q.mfpG[idx] = mfp.y;
    q.mfpB[idx] = mfp.z;
    q.betaR[idx] = beta.x;
    q.betaG[idx] = beta.y;
    q.betaB[idx] = beta.z;
    q.sssObjId[idx] = sssObjId;
    q.sssMatId[idx] = sssMatId;
    q.sssFlags[idx] = sssFlags;
    q.pixelIdx[idx] = pix;
    WriteQueueMediumStack(q.medStackIds, q.medStackMeta, q.capacity, idx, medArg);
    if (q.rayDepthState != nullptr) q.rayDepthState[idx] = depthState;
    q.coneWidth[idx] = coneWidth;
    q.coneSpread[idx] = coneSpread;
    if (q.rayTime != nullptr) q.rayTime[idx] = rayTime;
    if (q.heroLambda != nullptr) q.heroLambda[idx] = heroLambda;
    if (q.betaW != nullptr) q.betaW[idx] = betaW;
    if (q.pathState != nullptr) q.pathState[idx] = pathState;
}

PBRT_D void PushSssWalkHit(SubsurfaceWalkQueue::View q, const Point3f& p, float hitT, float errDist,
                           const Vec3f& wo, const Normal3f& ng, const Normal3f& ns,
                           const Point3f& entryP, uint32_t entryNOct, const Vec3f& alb,
                           const Vec3f& mfp, const Vec2f& exitUv, float coneFootprint,
                           const Vec3f& beta, uint32_t sssObjId, uint32_t sssMatId,
                           uint32_t sssFlags, uint32_t pix, const MediumStackRef& medRef,
                           uint32_t depthState, float coneWidth, float coneSpread,
                           float rayTime = 0.0f, float heroLambda = 0.0f, float betaW = 0.0f,
                           uint32_t pathState = 0u) {
    uint32_t idx = WarpAtomicInc(q.count);
    if (idx >= q.capacity) return;
    q.px[idx] = p.x;
    q.py[idx] = p.y;
    q.pz[idx] = p.z;
    q.hitDist[idx] = hitT;
    q.errDist[idx] = errDist;
    q.woOct[idx] = EncodeOctUnit(wo);
    q.ngOct[idx] = EncodeOctUnit(ng);
    q.nsOct[idx] = EncodeOctUnit(ns);
    q.entryPx[idx] = entryP.x;
    q.entryPy[idx] = entryP.y;
    q.entryPz[idx] = entryP.z;
    q.sssEntryNOct[idx] = entryNOct;
    q.sssAlbR[idx] = alb.x;
    q.sssAlbG[idx] = alb.y;
    q.sssAlbB[idx] = alb.z;
    q.sssMfpR[idx] = mfp.x;
    q.sssMfpG[idx] = mfp.y;
    q.sssMfpB[idx] = mfp.z;
    q.sssExitUvX[idx] = exitUv.x;
    q.sssExitUvY[idx] = exitUv.y;
    q.sssConeFootprint[idx] = coneFootprint;
    q.betaR[idx] = beta.x;
    q.betaG[idx] = beta.y;
    q.betaB[idx] = beta.z;
    q.sssObjId[idx] = sssObjId;
    q.sssMatId[idx] = sssMatId;
    q.sssFlags[idx] = sssFlags;
    q.pixelIdx[idx] = pix;
    CopyMediumStackRef(q.medStackIds, q.medStackMeta, q.capacity, idx, medRef);
    if (q.rayDepthState != nullptr) q.rayDepthState[idx] = depthState;
    q.coneWidth[idx] = coneWidth;
    q.coneSpread[idx] = coneSpread;
    if (q.rayTime != nullptr) q.rayTime[idx] = rayTime;
    if (q.heroLambda != nullptr) q.heroLambda[idx] = heroLambda;
    if (q.betaW != nullptr) q.betaW[idx] = betaW;
    if (q.pathState != nullptr) q.pathState[idx] = pathState;
}

PBRT_D void PushMissItem(MissQueue::View missQ, const Vec3f& dir, const Vec3f& beta, float prevPdf,
                         uint32_t rayFlags, uint32_t pix, uint32_t surfDepth = 0u,
                         float heroLambda = 0.0f, float betaW = 0.0f,
                         const Point3f& prevO = Point3f(0.0f), uint32_t prevNOct = 0u,
                         uint32_t volDepth = 0u, uint8_t rayVisMask = kVisAll,
                         uint32_t pathState = 0u, uint32_t prevObjId = kNoLightLinkObjId) {
    uint32_t mIdx = WarpAtomicInc(missQ.count);
    if (mIdx < missQ.capacity) {
        missQ.dx[mIdx] = dir.x;
        missQ.dy[mIdx] = dir.y;
        missQ.dz[mIdx] = dir.z;
        missQ.betaR[mIdx] = beta.x;
        missQ.betaG[mIdx] = beta.y;
        missQ.betaB[mIdx] = beta.z;
        missQ.prevPdf[mIdx] = prevPdf;
        missQ.flags[mIdx] = PackHitFlagsWithDepth(rayFlags, surfDepth, volDepth, rayVisMask);
        missQ.pixelIdx[mIdx] = pix;
        if (missQ.heroLambda != nullptr) missQ.heroLambda[mIdx] = heroLambda;
        if (missQ.betaW != nullptr) missQ.betaW[mIdx] = betaW;
        if (missQ.prevOx != nullptr) {
            missQ.prevOx[mIdx] = prevO.x;
            missQ.prevOy[mIdx] = prevO.y;
            missQ.prevOz[mIdx] = prevO.z;
            missQ.prevNOct[mIdx] = prevNOct;
        }
        if (missQ.pathState != nullptr) missQ.pathState[mIdx] = pathState;
        if (missQ.prevObjectId != nullptr) missQ.prevObjectId[mIdx] = prevObjId;
    }
}

PBRT_D void PushHitAreaLight(HitAreaLightQueue::View lightQ, const Ray& ray, uint32_t prevNOct,
                             const Vec3f& beta, float hitDist, float prevPdf, float uvX, float uvY,
                             uint32_t lightId, uint32_t pix, uint32_t rayFlags, uint32_t surfDepth,
                             uint32_t volDepth, float heroLambda = 0.0f, float betaW = 0.0f,
                             uint8_t rayVisMask = kVisAll, uint32_t pathState = 0u,
                             uint32_t prevObjId = kNoLightLinkObjId) {
    uint32_t lIdx = WarpAtomicInc(lightQ.count);
    if (lIdx >= lightQ.capacity) return;
    lightQ.prevOx[lIdx] = ray.o.x;
    lightQ.prevOy[lIdx] = ray.o.y;
    lightQ.prevOz[lIdx] = ray.o.z;
    lightQ.prevNOct[lIdx] = prevNOct;
    lightQ.dirX[lIdx] = ray.d.x;
    lightQ.dirY[lIdx] = ray.d.y;
    lightQ.dirZ[lIdx] = ray.d.z;
    lightQ.betaR[lIdx] = beta.x;
    lightQ.betaG[lIdx] = beta.y;
    lightQ.betaB[lIdx] = beta.z;
    lightQ.hitDist[lIdx] = hitDist;
    lightQ.prevPdf[lIdx] = prevPdf;
    lightQ.uvX[lIdx] = uvX;
    lightQ.uvY[lIdx] = uvY;
    lightQ.lightId[lIdx] = lightId;
    lightQ.pixelIdx[lIdx] = pix;
    lightQ.flags[lIdx] = PackHitFlagsWithDepth(rayFlags, surfDepth, volDepth, rayVisMask);
    if (lightQ.heroLambda != nullptr) lightQ.heroLambda[lIdx] = heroLambda;
    if (lightQ.betaW != nullptr) lightQ.betaW[lIdx] = betaW;
    if (lightQ.pathState != nullptr) lightQ.pathState[lIdx] = pathState;
    if (lightQ.prevObjectId != nullptr) lightQ.prevObjectId[lIdx] = prevObjId;
}

PBRT_D_NOINLINE float4 ApplyAerialPerspectiveHit(
    const GpuAerialPerspective* __restrict__ apPtr, const float* __restrict__ rgb2specLut,
    Point3f rayO, Vec3f rayD, float hitDist, float heroLambda, bool isDirect, uint32_t pix,
    float filterW, float* __restrict__ accumR, float* __restrict__ accumG,
    float* __restrict__ accumB, float* __restrict__ directR, float* __restrict__ directG,
    float* __restrict__ directB, const GpuPassFilmView* passFilm, const GpuPassResources* passRes,
    uint32_t pathState, float4 b4) {
    Vec3f trans(1.0f);
    Vec3f inscatter(0.0f);
    EvalAerialPerspectivePtr(apPtr, rayO, rayD, hitDist, &trans, &inscatter);
    if (heroLambda != 0.0f) {
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(heroLambda, &sw);
        if (MaxComponent(inscatter) > 0.0f) {
            float4 in4 = EvalRgbSpectrum4(rgb2specLut, inscatter, sw.lambda);
            if (sw.secondaryTerminated) in4 = TerminateSecondary4(in4);
            float4 contrib4 = Mul4(b4, in4);
            Vec3f inscRgb = SpectralToLinearRGB4(contrib4, heroLambda);
            AddFilmRadiancePtrs(filterW, accumR, accumG, accumB, directR, directG, directB, pix,
                                inscRgb, isDirect);
            if (passFilm != nullptr) {
                DepositPassRadianceFromPathDev(passFilm, filterW, pix, inscRgb,
                                               UnpackLpeState(pathState), kLpeLightEnv,
                                               GetInfiniteLightGroup(passRes, 0u));
            }
        }
        float4 tr4 = EvalRgbSpectrum4(rgb2specLut, trans, sw.lambda);
        if (sw.secondaryTerminated) tr4 = TerminateSecondary4(tr4);
        return Mul4(b4, tr4);
    }
    if (MaxComponent(inscatter) > 0.0f) {
        Vec3f inscRgb = BetaVec3(b4) * inscatter;
        AddFilmRadiancePtrs(filterW, accumR, accumG, accumB, directR, directG, directB, pix,
                            inscRgb, isDirect);
        if (passFilm != nullptr) {
            DepositPassRadianceFromPathDev(passFilm, filterW, pix, inscRgb,
                                           UnpackLpeState(pathState), kLpeLightEnv,
                                           GetInfiniteLightGroup(passRes, 0u));
        }
    }
    return make_float4(b4.x * trans.x, b4.y * trans.y, b4.z * trans.z, b4.w);
}

PBRT_D_NOINLINE float4 ApplyAerialPerspectiveShadow(const GpuAerialPerspective* __restrict__ apPtr,
                                                    const float* __restrict__ rgb2specLut,
                                                    Point3f rayO, Vec3f rayD, float hitDist,
                                                    float heroLambda, float4 ld4) {
    if (hitDist >= 1e20f) return ld4;
    Vec3f trans = EvalAerialPerspectiveTransPtr(apPtr, rayO, rayD, hitDist);
    if (heroLambda != 0.0f) {
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(heroLambda, &sw);
        float4 tr4 = EvalRgbSpectrum4(rgb2specLut, trans, sw.lambda);
        if (sw.secondaryTerminated) tr4 = TerminateSecondary4(tr4);
        return Mul4(ld4, tr4);
    }
    return make_float4(ld4.x * trans.x, ld4.y * trans.y, ld4.z * trans.z, ld4.w);
}

PBRT_D bool RayOverlapsAnyMedium(const DeviceSceneView& scene, const Ray& ray, float hitT,
                                 int32_t stackMedId = -1) {
    if (scene.media == nullptr || scene.mediumCount == 0u) return false;
    const GpuMediumTransform* transforms =
        (scene.volumeRes != nullptr && scene.volumeRes->transformCount > 0u)
            ? scene.volumeRes->transforms
            : nullptr;
    if (stackMedId >= 0 && static_cast<uint32_t>(stackMedId) < scene.mediumCount) {
        float t0 = 0.0f;
        float t1 = 0.0f;
        if (IntersectActiveMediumInterval(ray.o, ray.d, hitT, scene.media[stackMedId], true, &t0,
                                          &t1, transforms)) {
            return true;
        }
    }
    for (uint32_t m = 0u; m < scene.mediumCount; ++m) {
        if (scene.media[m].isMeshBounded != 0u) continue;
        float t0 = 0.0f;
        float t1 = 0.0f;
        if (IntersectMediumAABB(ray.o, ray.d, hitT, scene.media[m], &t0, &t1, transforms)) {
            return true;
        }
    }
    return false;
}

PBRT_D void PushMediumRayItem(MediumRayQueue::View mq, const Ray& ray, uint32_t prevNOct,
                              float prevPdf, uint32_t packedPix, const MediumStackRef& medRef,
                              uint32_t depthState, float coneWidth, float coneSpread,
                              const Vec3f& beta, float hitT, uint32_t triIdx, uint32_t instIdx,
                              float b1, float b2, const Vec3f& objPError, float rayTime = 0.0f,
                              float heroLambda = 0.0f, float betaW = 0.0f,
                              const GpuRayDiff* inRayDiffs = nullptr, uint32_t inRaySlot = 0u,
                              uint32_t pathState = 0u, uint32_t prevObjId = kNoLightLinkObjId) {
    uint32_t idx = WarpAtomicInc(mq.count);
    if (idx >= mq.capacity) return;
    mq.ox[idx] = ray.o.x;
    mq.oy[idx] = ray.o.y;
    mq.oz[idx] = ray.o.z;
    mq.dx[idx] = ray.d.x;
    mq.dy[idx] = ray.d.y;
    mq.dz[idx] = ray.d.z;
    mq.betaR[idx] = beta.x;
    mq.betaG[idx] = beta.y;
    mq.betaB[idx] = beta.z;
    mq.prevNOct[idx] = prevNOct;
    mq.prevPdf[idx] = prevPdf;
    mq.pixelIdx[idx] = packedPix;
    CopyMediumStackRef(mq.medStackIds, mq.medStackMeta, mq.capacity, idx, medRef);
    if (mq.rayDepthState != nullptr) mq.rayDepthState[idx] = depthState;
    mq.coneWidth[idx] = coneWidth;
    mq.coneSpread[idx] = coneSpread;
    mq.hitT[idx] = hitT;
    mq.triIdx[idx] = triIdx;
    mq.instIdx[idx] = instIdx;
    mq.b1[idx] = b1;
    mq.b2[idx] = b2;
    mq.errX[idx] = objPError.x;
    mq.errY[idx] = objPError.y;
    mq.errZ[idx] = objPError.z;
    if (mq.rayTime != nullptr) mq.rayTime[idx] = rayTime;
    if (mq.heroLambda != nullptr) mq.heroLambda[idx] = heroLambda;
    if (mq.betaW != nullptr) mq.betaW[idx] = betaW;
    if (mq.rayDiff != nullptr) {
        mq.rayDiff[idx] = (inRayDiffs != nullptr) ? inRayDiffs[inRaySlot] : GpuRayDiff::Invalid();
    }
    if (mq.pathState != nullptr) mq.pathState[idx] = pathState;
    if (mq.prevObjectId != nullptr) mq.prevObjectId[idx] = prevObjId;
}

PBRT_D void PushVolumeScatterItem(VolumeScatterQueue::View vq, const Point3f& pScatter,
                                  const Vec3f& wo, const Vec3f& beta, float betaW,
                                  uint32_t packedPix, uint32_t depthState, uint32_t mediumIdx,
                                  float gLocal, float rayTime, float heroLambda, float coneWidth,
                                  float coneSpread, const Point3f& segO, float segT0, float segT1,
                                  float scatterT, float pdfTrans, const MediumStackRef& medRef,
                                  uint32_t pathState = 0u) {
    if (vq.px == nullptr) return;
    uint32_t idx = WarpAtomicInc(vq.count);
    if (idx >= vq.capacity) return;
    vq.px[idx] = pScatter.x;
    vq.py[idx] = pScatter.y;
    vq.pz[idx] = pScatter.z;
    vq.wox[idx] = wo.x;
    vq.woy[idx] = wo.y;
    vq.woz[idx] = wo.z;
    vq.betaR[idx] = beta.x;
    vq.betaG[idx] = beta.y;
    vq.betaB[idx] = beta.z;
    if (vq.betaW != nullptr) vq.betaW[idx] = betaW;
    vq.pixelIdx[idx] = packedPix;
    vq.rayDepthState[idx] = depthState;
    vq.mediumIdx[idx] = mediumIdx;
    vq.gLocal[idx] = gLocal;
    vq.rayTime[idx] = rayTime;
    if (vq.heroLambda != nullptr) vq.heroLambda[idx] = heroLambda;
    vq.coneWidth[idx] = coneWidth;
    vq.coneSpread[idx] = coneSpread;
    vq.segOx[idx] = segO.x;
    vq.segOy[idx] = segO.y;
    vq.segOz[idx] = segO.z;
    vq.segT0[idx] = segT0;
    vq.segT1[idx] = segT1;
    vq.scatterT[idx] = scatterT;
    vq.pdfTrans[idx] = pdfTrans;
    CopyMediumStackRef(vq.medStackIds, vq.medStackMeta, vq.capacity, idx, medRef);
    if (vq.pathState != nullptr) vq.pathState[idx] = pathState;
}

PBRT_D_NOINLINE float4 ComputeExtraHitUvGradDev(const GpuRayDiff* __restrict__ inRayDiffs,
                                                uint32_t inRaySlot, Point3f p, Normal3f ng,
                                                Vec3f dpdu, float fallbackFootprint) {
    if (inRayDiffs == nullptr) {
        return MakeIsoUvGrad(fallbackFootprint);
    }
    Vec3f dpdv = Cross(ng, dpdu);
    return ComputeSurfaceUvGrad(p, ng, dpdu, dpdv, inRayDiffs[inRaySlot], fallbackFootprint);
}

template <bool kTwoLevel>
PBRT_D_NOINLINE float4 ComputeTriHitUvGradDev(const DeviceSceneView& scene, uint32_t triIdx,
                                              uint32_t instIdx, float rayTime, Point3f p,
                                              Normal3f ng,
                                              const GpuRayDiff* __restrict__ inRayDiffs,
                                              uint32_t inRaySlot, float fallbackFootprint) {
    if (inRayDiffs == nullptr) {
        return MakeIsoUvGrad(fallbackFootprint);
    }
    const TriShading ts = scene.triShading[triIdx];
    TriGeom tg = scene.triGeom[triIdx];
    if (TriMotionHasVertexDeform(scene.motionRes)) {
        TriVerts mv =
            EvalMotionTriVerts(scene.triGeom, scene.triMotion, scene.motionRes, triIdx, rayTime);
        tg.v0 = mv.v0;
        tg.v1 = mv.v1;
        tg.v2 = mv.v2;
    }
    Vec2f uv0 = ts.uv0;
    Vec2f uv1 = ts.uv1;
    Vec2f uv2 = ts.uv2;
    uint32_t effMatId = ts.matId;
    if constexpr (kTwoLevel) {
        if (instIdx != 0xFFFFFFFFu && scene.instances != nullptr) {
            effMatId = ResolveInstanceMatId(ts.matId, scene.instances[instIdx].instanceId,
                                            scene.instExtRes);
        }
    }
    if (scene.triVertexExtra != nullptr && scene.materialExt != nullptr) {
        const TriVertexExtra& ve = scene.triVertexExtra[triIdx];
        if ((ve.extraFlags & kTriExtraUv1) != 0u &&
            (scene.materials[effMatId].flags & kMatFlagHasExt) != 0u &&
            (scene.materialExt[effMatId].uvSetMask & 1u) != 0u) {
            uv0 = ve.uv1_0;
            uv1 = ve.uv1_1;
            uv2 = ve.uv1_2;
        }
    }
    Vec3f surfDpdu(0.0f);
    Vec3f surfDpdv(0.0f);
    if (!ComputeTriangleSurfacePartials(tg.v0, tg.v1, tg.v2, uv0, uv1, uv2, &surfDpdu, &surfDpdv)) {
        return MakeIsoUvGrad(fallbackFootprint);
    }
    if constexpr (kTwoLevel) {
        if (instIdx != 0xFFFFFFFFu && scene.instances != nullptr) {
            const GpuInstance inst = scene.instances[instIdx];
            if (InstanceHasMotionKeys(scene.motionRes, inst.instanceId)) {
                float o2w[12];
                float w2o[12];
                EvalInstanceMotionMats(scene.motionRes, inst.instanceId, rayTime, o2w, w2o);
                surfDpdu = TransformVector3x4(o2w, surfDpdu);
                surfDpdv = TransformVector3x4(o2w, surfDpdv);
            } else {
                surfDpdu = TransformVector3x4(inst.objToWorld, surfDpdu);
                surfDpdv = TransformVector3x4(inst.objToWorld, surfDpdv);
            }
        }
    }
    return ComputeSurfaceUvGrad(p, ng, surfDpdu, surfDpdv, inRayDiffs[inRaySlot],
                                fallbackFootprint);
}

PBRT_D float4* PushMaterialByCategory(
    const GpuMaterial& mat, MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
    MaterialEvalQueue::View glassMirrorQ, MaterialEvalQueue::View specialMatQ, const Point3f& p,
    float errDist, const Vec3f& wo, const Normal3f& ng, const Normal3f& ns, uint32_t dpduOct,
    bool writeDpdu, const Vec3f& beta, const Vec2f& uv, uint32_t matIdFlags, uint32_t pix,
    const MediumStackRef& medRef, uint32_t depthState, float coneWidth, float coneSpread,
    float coneFootprint, float rayTime = 0.0f, float heroLambda = 0.0f, float betaW = 0.0f,
    uint32_t vcolPacked = 0xFFFFFFFFu, uint32_t objectId = 0u,
    const GpuRayDiff* inRayDiffs = nullptr, uint32_t inRaySlot = 0u,
    float4 uvGrad = make_float4(0.0f, 0.0f, 0.0f, 0.0f), uint32_t pathState = 0u) {
    auto cat = static_cast<MaterialCategory>(mat.category);
    if (cat == MaterialCategory::kMatte) {
        return PushMaterialHit(matteQ, p, errDist, wo, ng, ns, dpduOct, writeDpdu, beta, uv,
                               matIdFlags, pix, medRef, depthState, coneWidth, coneSpread,
                               coneFootprint, rayTime, heroLambda, betaW, vcolPacked, objectId,
                               inRayDiffs, inRaySlot, uvGrad, pathState);
    } else if (cat == MaterialCategory::kGlossy) {
        return PushMaterialHit(glossyQ, p, errDist, wo, ng, ns, dpduOct, writeDpdu, beta, uv,
                               matIdFlags, pix, medRef, depthState, coneWidth, coneSpread,
                               coneFootprint, rayTime, heroLambda, betaW, vcolPacked, objectId,
                               inRayDiffs, inRaySlot, uvGrad, pathState);
    } else if (cat == MaterialCategory::kGlassMirror) {
        return PushMaterialHit(glassMirrorQ, p, errDist, wo, ng, ns, dpduOct, writeDpdu, beta, uv,
                               matIdFlags, pix, medRef, depthState, coneWidth, coneSpread,
                               coneFootprint, rayTime, heroLambda, betaW, vcolPacked, objectId,
                               inRayDiffs, inRaySlot, uvGrad, pathState);
    } else if (specialMatQ.px != nullptr) {
        return PushMaterialHit(specialMatQ, p, errDist, wo, ng, ns, dpduOct, writeDpdu, beta, uv,
                               matIdFlags, pix, medRef, depthState, coneWidth, coneSpread,
                               coneFootprint, rayTime, heroLambda, betaW, vcolPacked, objectId,
                               inRayDiffs, inRaySlot, uvGrad, pathState);
    }
    return nullptr;
}

PBRT_HD float4 ApplyDielectricBeerLambert4(const DeviceSceneView& scene,
                                           const MediumStackRef& medRef, float dist,
                                           float heroLambda, float4 b4) {
    uint32_t topDielId = LoadTopDielectricMatIdRef(medRef, scene.materials);
    if (topDielId != kAirMediumEntry) {
        b4 = Mul4(b4, EvalBeerLambertSpectral4(scene, topDielId, dist, heroLambda));
    }
    return b4;
}

PBRT_HD void ApplyDielectricBeerLambert(const DeviceSceneView& scene, const MediumStackRef& medRef,
                                        float dist, float heroLambda, Vec3f& beta, float& betaW) {
    float4 b4 =
        ApplyDielectricBeerLambert4(scene, medRef, dist, heroLambda, MakeBeta4(beta, betaW));
    beta = BetaVec3(b4);
    betaW = b4.w;
}

PBRT_D void ProcessExtraPrimitiveHit(
    const DeviceSceneView& scene, const Ray& ray, Vec3f beta, uint32_t pix, uint32_t depthState,
    uint32_t rayFlags, const ExtraPrimHit& eh, const MediumStackRef& medRef, float coneWidth,
    float coneSpread, MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
    MaterialEvalQueue::View glassMirrorQ, MaterialEvalQueue::View specialMatQ,
    FilmBuffer::View film, float rayTime = 0.0f, float heroLambda = 0.0f, float betaW = 0.0f,
    const GpuRayDiff* inRayDiffs = nullptr, uint32_t inRaySlot = 0u, uint32_t pathState = 0u) {
    Vec3f wo = -ray.d;
    float hitConeWidth = coneWidth + eh.t * coneSpread;
    float errDist = eh.errDist;
    uint32_t surfDepth = UnpackSurfaceDepth(depthState);
    uint32_t volDepth = UnpackVolDepth(depthState);

    const GpuMaterial mat = scene.materials[eh.matId];
    bool isInterfaceMat = (static_cast<MaterialType>(mat.type) == MaterialType::kInterface);
    bool isPrimaryAov =
        (surfDepth == 0u && volDepth == 0u) || ((rayFlags & kPixelFlagPrimaryAov) != 0u);
    if (isPrimaryAov && (mat.flags & kMatFlagHoldout) != 0u) {
        return;
    }
    ApplyDielectricBeerLambert(scene, medRef, eh.t, heroLambda, beta, betaW);
    if (scene.aerialPerspective != nullptr) {
        float fw = (film.curFilterWeight != nullptr) ? film.curFilterWeight[pix] : 1.0f;
        float4 b4 = ApplyAerialPerspectiveHit(scene.aerialPerspective, scene.rgb2specLut, ray.o,
                                              ray.d, eh.t, heroLambda, surfDepth == 0u, pix, fw,
                                              film.accumR, film.accumG, film.accumB, film.directR,
                                              film.directG, film.directB, film.passFilm,
                                              scene.passRes, pathState, MakeBeta4(beta, betaW));
        beta = BetaVec3(b4);
        betaW = b4.w;
    }
    const bool isMixMat = (static_cast<MaterialType>(mat.type) == MaterialType::kMix);
    uint32_t objId = (eh.objectId != 0u) ? eh.objectId : (eh.matId + 1u);
    if (isPrimaryAov && !isInterfaceMat) {
        if (film.hitSamples != nullptr) film.hitSamples[pix] += 1u;
        if (film.depthAccum != nullptr) film.depthAccum[pix] += eh.t;
        if (film.posX != nullptr) {
            film.posX[pix] += eh.p.x;
            film.posY[pix] += eh.p.y;
            film.posZ[pix] += eh.p.z;
        }
        if (film.objectId != nullptr) {
            film.objectId[pix] = objId;
        }
        if (film.passFilm != nullptr) {
            RecordPrimaryPassHitDev(film.passFilm, pix, objId, eh.matId,
                                    !isMixMat && (mat.flags & kMatFlagShadowCatcher) == 0u);
        }
    }

    uint32_t matIdFlags = (eh.matId & kMatIdMask) | kMatFlagHasTangent;
    if (isPrimaryAov) {
        matIdFlags |= kMatFlagPrimaryAov;
        if (isMixMat) matIdFlags |= kMatFlagDeferredAlpha;
    }
    if ((rayFlags & (kPixelFlagSpecular | kPixelFlagMediumScatter | kPixelFlagSubsurface)) != 0u) {
        matIdFlags |= kMatFlagFromNonSms;
    }
    Frame tFrame = Frame::FromZAndTangent(eh.ng, eh.dpdu);
    uint32_t dpduOct = EncodeOctUnit(tFrame.x);
    float4 uvGrad = (inRayDiffs != nullptr) ? ComputeExtraHitUvGradDev(inRayDiffs, inRaySlot, eh.p,
                                                                       eh.ng, eh.dpdu, hitConeWidth)
                                            : MakeIsoUvGrad(hitConeWidth);
    float4* dstPrefPtr = PushMaterialByCategory(
        mat, matteQ, glossyQ, glassMirrorQ, specialMatQ, eh.p, errDist, wo, eh.ng, eh.ng, dpduOct,
        true, beta, eh.uv, matIdFlags, pix, medRef, depthState, hitConeWidth, coneSpread,
        hitConeWidth, rayTime, heroLambda, betaW, 0xFFFFFFFFu, objId, inRayDiffs, inRaySlot, uvGrad,
        pathState);
    if (dstPrefPtr != nullptr && ((mat.flags & kMatFlagProcedural) != 0u ||
                                  static_cast<MaterialType>(mat.type) == MaterialType::kMix)) {
        *dstPrefPtr = make_float4(__uint_as_float(0xFFFFFFFFu),
                                  __uint_as_float(kMediumHitExtraPrimInst), 0.0f, 0.0f);
    }
}

struct TriExtraEval {
    Vec2f uv1;
    Vec3f vcolMul;
    Vec3f dpdu;
    uint32_t mask; // kTriExtra* bits + bit 4 = negative MikkTSpace bitangent sign
};

PBRT_D_NOINLINE TriExtraEval EvalTriVertexExtra(const TriVertexExtra* extraArr,
                                                const GpuMaterialExt* extArr, uint32_t triIdx,
                                                uint32_t matId, uint32_t matFlags, float b1,
                                                float b2) {
    TriExtraEval out{};
    out.vcolMul = Vec3f(1.0f);
    const TriVertexExtra ve = extraArr[triIdx];
    uint32_t flags = ve.extraFlags;
    if (flags == kTriExtraNone) return out;
    float b0 = 1.0f - b1 - b2;
    if ((flags & kTriExtraUv1) != 0u && extArr != nullptr && (matFlags & kMatFlagHasExt) != 0u &&
        (extArr[matId].uvSetMask & 1u) != 0u) {
        out.uv1 = b0 * ve.uv1_0 + b1 * ve.uv1_1 + b2 * ve.uv1_2;
        out.mask |= kTriExtraUv1;
    }
    if ((flags & kTriExtraVcol) != 0u) {
        auto unpackVcol = [](uint32_t c) -> Vec3f {
            return Vec3f(static_cast<float>(c & 0xFFu) * (1.0f / 255.0f),
                         static_cast<float>((c >> 8) & 0xFFu) * (1.0f / 255.0f),
                         static_cast<float>((c >> 16) & 0xFFu) * (1.0f / 255.0f));
        };
        out.vcolMul =
            b0 * unpackVcol(ve.vcol0) + b1 * unpackVcol(ve.vcol1) + b2 * unpackVcol(ve.vcol2);
        out.mask |= kTriExtraVcol;
    }
    if ((flags & kTriExtraTangents) != 0u) {
        Vec3f tInterp = b0 * Vec3f(ve.tangent0.x, ve.tangent0.y, ve.tangent0.z) +
                        b1 * Vec3f(ve.tangent1.x, ve.tangent1.y, ve.tangent1.z) +
                        b2 * Vec3f(ve.tangent2.x, ve.tangent2.y, ve.tangent2.z);
        if (LengthSquared(tInterp) > 1e-8f) {
            out.dpdu = Normalize(tInterp);
            out.mask |= kTriExtraTangents;
            if (ve.tangent0.w < 0.0f) out.mask |= (1u << 4);
        }
    }
    return out;
}

template <bool kTwoLevel, bool kProceduralPref = true>
PBRT_D void ProcessClosestHitSurface(
    const DeviceSceneView& scene, const Ray& ray, uint32_t prevNOct, float prevPdf,
    uint32_t rayFlags, Vec3f beta, uint32_t pix, uint32_t depthState, uint32_t triIdx,
    uint32_t instIdx, float hitT, float b1, float b2, const Vec3f& objPError,
    const MediumStackRef& medRef, float coneWidth, float coneSpread, HitAreaLightQueue::View lightQ,
    MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
    MaterialEvalQueue::View glassMirrorQ, MaterialEvalQueue::View specialMatQ,
    FilmBuffer::View film, float rayTime = 0.0f, float heroLambda = 0.0f, float betaW = 0.0f,
    const GpuRayDiff* inRayDiffs = nullptr, uint32_t inRaySlot = 0u, uint32_t pathState = 0u,
    uint32_t prevObjId = kNoLightLinkObjId) {
    Vec3f wo = -ray.d;
    Point3f p(0.0f);
    Normal3f ns(0.0f, 1.0f, 0.0f);
    Normal3f ng(0.0f, 1.0f, 0.0f);
    Vec2f uv(0.0f);
    Vec3f dpdu(1.0f, 0.0f, 0.0f);
    Vec3f dpdv(0.0f, 1.0f, 0.0f);
    float errDist = 0.0f;
    float hitConeWidth = coneWidth + hitT * coneSpread;
    float coneFootprint = 0.0f;
    uint32_t matId = 0u;
    uint32_t hitObjId = 0u;
    uint32_t vcolPacked = 0xFFFFFFFFu;
    int32_t worldLightId = -1;
    bool needTangent = false;
    bool usedMikkTangent = false;
    float mikkSign = 1.0f;
    bool hasAnyTex = false;
    bool isExtraPrim = (instIdx == kMediumHitExtraPrimInst);
    GpuMaterial mat{};
    uint32_t prefPackedInst = kMediumHitExtraPrimInst;

    if (isExtraPrim) {
        ExtraPrimHit eh{};
        if (!ResolveExtraPrimHitByRef(scene.extraPrimRes, triIdx, ray, rayTime, hitT, &eh, b1)) {
            return;
        }
        p = eh.p;
        ng = eh.ng;
        ns = eh.ng;
        uv = eh.uv;
        dpdu = eh.dpdu;
        dpdv = Cross(eh.ng, eh.dpdu);
        errDist = eh.errDist;
        hitT = eh.t;
        hitConeWidth = coneWidth + hitT * coneSpread;
        coneFootprint = hitConeWidth;
        matId = eh.matId;
        mat = scene.materials[matId];
        hitObjId = (eh.objectId != 0u) ? eh.objectId : (matId + 1u);
        needTangent = true;
    } else {
        const TriShading ts = scene.triShading[triIdx];
        TriGeom tg = scene.triGeom[triIdx];
        float b0 = 1.0f - b1 - b2;
        if (TriMotionHasVertexDeform(scene.motionRes)) {
            MotionTriHit mh = EvalMotionTriHit(scene.triGeom, scene.triShading, scene.triMotion,
                                               scene.motionRes, triIdx, b1, b2, rayTime);
            tg.v0 = mh.verts.v0;
            tg.v1 = mh.verts.v1;
            tg.v2 = mh.verts.v2;
            ns = mh.ns;
            ng = mh.ng;
        } else {
            ns = Normalize(b0 * ts.n0 + b1 * ts.n1 + b2 * ts.n2);
            ng = ts.geomNormal;
        }
        p = b0 * tg.v0 + b1 * tg.v1 + b2 * tg.v2;
        float triScale =
            fmaxf(MaxComponent(Vec3f(Abs(tg.v0))),
                  fmaxf(MaxComponent(Vec3f(Abs(tg.v1))), MaxComponent(Vec3f(Abs(tg.v2)))));
        float minErr = Gamma(7) * triScale;
        Vec3f pErr(fmaxf(objPError.x, minErr), fmaxf(objPError.y, minErr),
                   fmaxf(objPError.z, minErr));
        uv = b0 * ts.uv0 + b1 * ts.uv1 + b2 * ts.uv2;

        float o2w[12];
        float w2o[12];
        bool hasInst = false;
        uint32_t canonicalInstId = 0xFFFFFFFFu;
        if constexpr (kTwoLevel) {
            if (instIdx != 0xFFFFFFFFu) {
                hasInst = true;
                const GpuInstance inst = scene.instances[instIdx];
                canonicalInstId =
                    ((inst.flags & kInstFlagStaticMesh) != 0u) ? 0xFFFFFFFFu : inst.instanceId;
                if (InstanceHasMotionKeys(scene.motionRes, canonicalInstId)) {
                    EvalInstanceMotionMats(scene.motionRes, canonicalInstId, rayTime, o2w, w2o);
                } else {
                    for (int k = 0; k < 12; ++k) {
                        o2w[k] = inst.objToWorld[k];
                        w2o[k] = inst.worldToObj[k];
                    }
                }
            }
        }

        prefPackedInst = (kTwoLevel && hasInst) ? instIdx : 0xFFFFFFFFu;
        matId = ResolveInstanceMatId(ts.matId, canonicalInstId, scene.instExtRes);
        mat = scene.materials[matId];
        dpdu = Vec3f(0.0f);
        dpdv = Vec3f(0.0f);
        if (scene.triVertexExtra != nullptr) {
            TriExtraEval te = EvalTriVertexExtra(scene.triVertexExtra, scene.materialExt, triIdx,
                                                 matId, mat.flags, b1, b2);
            if ((te.mask & kTriExtraUv1) != 0u) uv = te.uv1;
            if ((te.mask & kTriExtraVcol) != 0u) vcolPacked = PackVcol888(te.vcolMul);
            if ((te.mask & kTriExtraTangents) != 0u) {
                dpdu = te.dpdu;
                mikkSign = ((te.mask & (1u << 4)) != 0u) ? -1.0f : 1.0f;
                dpdv = Cross(ns, dpdu) * mikkSign;
                usedMikkTangent = true;
            }
        }
        needTangent =
            (mat.normalTexId >= 0) || (mat.bumpTexId >= 0) ||
            (fabsf(mat.roughness - mat.roughnessV) > 1e-4f) ||
            ((mat.flags & (kMatFlagAnisoRoughTex | kMatFlagHasExt | kMatFlagProcedural)) != 0u) ||
            (static_cast<MaterialType>(mat.type) == MaterialType::kHair);
        hasAnyTex = MaterialHasAnySurfaceTexture(mat);

        if (needTangent && !usedMikkTangent) {
            Vec2f duv02 = ts.uv0 - ts.uv2;
            Vec2f duv12 = ts.uv1 - ts.uv2;
            float det = duv02.x * duv12.y - duv02.y * duv12.x;
            if (fabsf(det) > 1e-8f) {
                float invDet = 1.0f / det;
                Vec3f dp02 = tg.v0 - tg.v2;
                Vec3f dp12 = tg.v1 - tg.v2;
                dpdu = (duv12.y * dp02 - duv02.y * dp12) * invDet;
                dpdv = (-duv12.x * dp02 + duv02.x * dp12) * invDet;
            }
        }

        float uvScale = 0.0f;
        if (hasAnyTex) {
            Vec3f e0 = tg.v1 - tg.v0;
            Vec3f e1 = tg.v2 - tg.v0;
            if constexpr (kTwoLevel) {
                if (hasInst) {
                    e0 = TransformVector3x4(o2w, e0);
                    e1 = TransformVector3x4(o2w, e1);
                }
            }
            float uvArea = fabsf((ts.uv1.x - ts.uv0.x) * (ts.uv2.y - ts.uv0.y) -
                                 (ts.uv1.y - ts.uv0.y) * (ts.uv2.x - ts.uv0.x));
            float worldArea = Length(Cross(e0, e1));
            uvScale = sqrtf(fmaxf(1e-12f, uvArea) / fmaxf(1e-12f, worldArea));
        }

        if constexpr (kTwoLevel) {
            if (hasInst) {
                pErr = TransformPointError3x4(o2w, p, pErr);
                p = TransformPoint3x4(o2w, p);
                ns = TransformNormalInvT3x4(w2o, ns);
                ng = TransformNormalInvT3x4(w2o, ng);
                if (needTangent) {
                    dpdu = TransformVector3x4(o2w, dpdu);
                    dpdv = TransformVector3x4(o2w, dpdv);
                }
            }
        }

        errDist = Dot(Abs(ng), pErr);
        hitObjId = ResolveInstanceObjectId(ts, canonicalInstId, scene.instExtRes);
        worldLightId = ts.lightId;
        if constexpr (kTwoLevel) {
            if (instIdx != 0xFFFFFFFFu && scene.instanceLightOffsets != nullptr) {
                uint32_t instLightOff = scene.instanceLightOffsets[instIdx];
                if (instLightOff == kInstLightSuppressed) {
                    worldLightId = -1;
                } else if ((instLightOff & kInstLightAllTrisFlag) != 0u) {
                    worldLightId = static_cast<int32_t>((instLightOff & ~kInstLightAllTrisFlag) +
                                                        tg.origTriIdx);
                } else if (worldLightId >= 0) {
                    worldLightId += static_cast<int32_t>(instLightOff);
                }
            }
        }
        coneFootprint =
            hasAnyTex ? (hitConeWidth * uvScale / fmaxf(0.15f, fabsf(Dot(ns, wo)))) : 0.0f;
    }

    uint32_t surfDepth = UnpackSurfaceDepth(depthState);
    uint32_t volDepth = UnpackVolDepth(depthState);
    bool isInterfaceMat = (static_cast<MaterialType>(mat.type) == MaterialType::kInterface);
    bool isPrimaryAov =
        (surfDepth == 0u && volDepth == 0u) || ((rayFlags & kPixelFlagPrimaryAov) != 0u);
    if (isPrimaryAov && (mat.flags & kMatFlagHoldout) != 0u) {
        return;
    }

    ApplyDielectricBeerLambert(scene, medRef, hitT, heroLambda, beta, betaW);
    if (scene.aerialPerspective != nullptr) {
        float fw = (film.curFilterWeight != nullptr) ? film.curFilterWeight[pix] : 1.0f;
        float4 b4 = ApplyAerialPerspectiveHit(scene.aerialPerspective, scene.rgb2specLut, ray.o,
                                              ray.d, hitT, heroLambda, surfDepth == 0u, pix, fw,
                                              film.accumR, film.accumG, film.accumB, film.directR,
                                              film.directG, film.directB, film.passFilm,
                                              scene.passRes, pathState, MakeBeta4(beta, betaW));
        beta = BetaVec3(b4);
        betaW = b4.w;
    }
    const bool isMixMat = (static_cast<MaterialType>(mat.type) == MaterialType::kMix);
    if (isPrimaryAov && !isInterfaceMat) {
        if (film.hitSamples != nullptr) film.hitSamples[pix] += 1u;
        if (film.depthAccum != nullptr) film.depthAccum[pix] += hitT;
        if (film.posX != nullptr) {
            film.posX[pix] += p.x;
            film.posY[pix] += p.y;
            film.posZ[pix] += p.z;
        }
        if (film.objectId != nullptr) {
            film.objectId[pix] = hitObjId;
        }
        if (film.passFilm != nullptr) {
            RecordPrimaryPassHitDev(film.passFilm, pix, hitObjId, matId,
                                    !isMixMat && (mat.flags & kMatFlagShadowCatcher) == 0u);
        }
    }
    if (worldLightId >= 0) {
        uint8_t hitVisMask = GetRayVisMask(depthState);
        if (IsAreaLightVisible(scene.passRes, static_cast<uint32_t>(worldLightId), hitVisMask)) {
            PushHitAreaLight(lightQ, ray, prevNOct, beta, hitT, prevPdf, b1, b2,
                             static_cast<uint32_t>(worldLightId), pix, rayFlags, surfDepth,
                             volDepth, heroLambda, betaW, hitVisMask, pathState, prevObjId);
        }
        if (mat.emissiveTexId < 0) {
            if (isPrimaryAov) {
                film.albedoR[pix] += 1.0f;
                film.albedoG[pix] += 1.0f;
                film.albedoB[pix] += 1.0f;
                Normal3f nVis = FaceForward(ns, wo);
                film.normalX[pix] += nVis.x;
                film.normalY[pix] += nVis.y;
                film.normalZ[pix] += nVis.z;
            }
            return;
        }
    }

    uint32_t matIdFlags = matId & kMatIdMask;
    if (isPrimaryAov) {
        matIdFlags |= kMatFlagPrimaryAov;
        if (isMixMat) matIdFlags |= kMatFlagDeferredAlpha;
    }
    if (worldLightId >= 0) matIdFlags |= kMatFlagFromAreaLight;
    if ((rayFlags & (kPixelFlagSpecular | kPixelFlagMediumScatter | kPixelFlagSubsurface)) != 0u) {
        matIdFlags |= kMatFlagFromNonSms;
    }
    uint32_t dpduOct = 0u;
    if (needTangent) {
        Frame tFrame = Frame::FromZAndTangent(ns, dpdu);
        dpduOct = EncodeOctUnit(tFrame.x);
        matIdFlags |= kMatFlagHasTangent;
        if (!isExtraPrim) {
            if (usedMikkTangent) {
                if (mikkSign < 0.0f) matIdFlags |= kMatFlagBitangentSignNeg;
            } else if (Dot(tFrame.y, dpdv) > 0.0f) {
                matIdFlags |= kMatFlagBitangentSignNeg;
            }
        }
    }

    float4 uvGrad = MakeIsoUvGrad(coneFootprint);
    if (inRayDiffs != nullptr) {
        if (isExtraPrim) {
            uvGrad = ComputeExtraHitUvGradDev(inRayDiffs, inRaySlot, p, ng, dpdu, hitConeWidth);
        } else if (hasAnyTex) {
            uvGrad = ComputeTriHitUvGradDev<kTwoLevel>(scene, triIdx, instIdx, rayTime, p, ng,
                                                       inRayDiffs, inRaySlot, coneFootprint);
        }
    }

    float4* dstPrefPtr = PushMaterialByCategory(
        mat, matteQ, glossyQ, glassMirrorQ, specialMatQ, p, errDist, wo, ng, ns, dpduOct,
        needTangent, beta, uv, matIdFlags, pix, medRef, depthState, hitConeWidth, coneSpread,
        coneFootprint, rayTime, heroLambda, betaW, vcolPacked, hitObjId, inRayDiffs, inRaySlot,
        uvGrad, pathState);
    if constexpr (kProceduralPref) {
        if (dstPrefPtr != nullptr && ((mat.flags & kMatFlagProcedural) != 0u ||
                                      static_cast<MaterialType>(mat.type) == MaterialType::kMix)) {
            uint32_t packedTri = isExtraPrim ? 0xFFFFFFFFu : triIdx;
            *dstPrefPtr =
                make_float4(__uint_as_float(packedTri), __uint_as_float(prefPackedInst), b1, b2);
        }
    }
}

PBRT_D void ProcessAnalyticLightHit(const DeviceSceneView& scene, const Ray& ray, uint32_t prevNOct,
                                    float prevPdf, uint32_t rayFlags, Vec3f beta, uint32_t pix,
                                    uint32_t depthState, const AnalyticLightHit& ah,
                                    const MediumStackRef& medRef, HitAreaLightQueue::View lightQ,
                                    FilmBuffer::View film, float heroLambda = 0.0f,
                                    float betaW = 0.0f, uint32_t pathState = 0u,
                                    uint32_t prevObjId = kNoLightLinkObjId) {
    uint32_t surfDepth = UnpackSurfaceDepth(depthState);
    uint32_t volDepth = UnpackVolDepth(depthState);
    ApplyDielectricBeerLambert(scene, medRef, ah.t, heroLambda, beta, betaW);
    if (scene.aerialPerspective != nullptr) {
        float fw = (film.curFilterWeight != nullptr) ? film.curFilterWeight[pix] : 1.0f;
        float4 b4 = ApplyAerialPerspectiveHit(scene.aerialPerspective, scene.rgb2specLut, ray.o,
                                              ray.d, ah.t, heroLambda, surfDepth == 0u, pix, fw,
                                              film.accumR, film.accumG, film.accumB, film.directR,
                                              film.directG, film.directB, film.passFilm,
                                              scene.passRes, pathState, MakeBeta4(beta, betaW));
        beta = BetaVec3(b4);
        betaW = b4.w;
    }

    bool isPrimaryAov =
        (surfDepth == 0u && volDepth == 0u) || ((rayFlags & kPixelFlagPrimaryAov) != 0u);
    if (isPrimaryAov) {
        Point3f p = ray.o + ah.t * ray.d;
        if (film.hitSamples != nullptr) film.hitSamples[pix] += 1u;
        if (film.depthAccum != nullptr) film.depthAccum[pix] += ah.t;
        if (film.posX != nullptr) {
            film.posX[pix] += p.x;
            film.posY[pix] += p.y;
            film.posZ[pix] += p.z;
        }
        if (film.objectId != nullptr) {
            film.objectId[pix] = 0x40000000u | (ah.punctualIdx + 1u);
        }
        film.albedoR[pix] += 1.0f;
        film.albedoG[pix] += 1.0f;
        film.albedoB[pix] += 1.0f;
        Normal3f nVis = FaceForward(ah.normal, -ray.d);
        film.normalX[pix] += nVis.x;
        film.normalY[pix] += nVis.y;
        film.normalZ[pix] += nVis.z;
        if (film.passFilm != nullptr) {
            RecordPrimaryPassHitDev(film.passFilm, pix, 0x40000000u | (ah.punctualIdx + 1u),
                                    kInvalidIndex, true);
        }
    }

    PushHitAreaLight(lightQ, ray, prevNOct, beta, ah.t, prevPdf, ah.uv.x, ah.uv.y,
                     ah.punctualIdx | kHitLightAnalyticFlag, pix, rayFlags, surfDepth, volDepth,
                     heroLambda, betaW, GetRayVisMask(depthState), pathState, prevObjId);
}

enum class ShadowCrossingResult : uint8_t {
    kOccluded = 0u,
    kContinue = 1u,
    kReachedLight = 2u,
};

PBRT_D void AddShadowCatcherLitDev(const GpuPassFilmView* pf, uint32_t pix, Vec3f rgb) {
    if (pf != nullptr && (pf->passAovFlags & kPassAovShadowCatcher) != 0u && IsFinite(rgb)) {
        AtomicAddRgbChannel(pf->scLitR, pf->scLitG, pf->scLitB, pix, rgb);
    }
}

template <bool kPrecomputedTr>
PBRT_D void FinalizeShadowVisibility(const DeviceSceneView& scene,
                                     const ShadowRayQueue::View& shadowQ, uint32_t idx,
                                     const FilmBuffer::View& film, uint8_t* restirOccluded,
                                     bool occluded, const Ray& ray, uint32_t alphaHash = 0u,
                                     float rayTime = 0.0f, float heroLambdaIn = 0.0f,
                                     float4 totalTr4 = make_float4(1.0f, 1.0f, 1.0f, 1.0f)) {
    if (restirOccluded != nullptr) {
        restirOccluded[shadowQ.pixelIdx[idx]] = occluded ? 1u : 0u;
        return;
    }
    if (occluded) return;

    float heroLambda = 0.0f;
    float4 tr4 = totalTr4;
    if constexpr (kPrecomputedTr) {
        (void)alphaHash;
        (void)rayTime;
        heroLambda = heroLambdaIn;
    } else {
        (void)heroLambdaIn;
        heroLambda = (shadowQ.heroLambda != nullptr) ? shadowQ.heroLambda[idx] : 0.0f;
        tr4 = (scene.mediumCount > 0u)
                  ? EvaluateMediaTransmittance4(scene, ray, alphaHash, heroLambda, rayTime)
                  : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        if (shadowQ.medStackMeta != nullptr && ray.tMax < 1e20f) {
            MediumStackRef shMedRef{shadowQ.medStackIds, shadowQ.medStackMeta, shadowQ.capacity,
                                    idx};
            tr4 = ApplyDielectricBeerLambert4(scene, shMedRef, ray.tMax, heroLambda, tr4);
        }
    }

    float4 ld4 = Mul4(make_float4(shadowQ.ldR[idx], shadowQ.ldG[idx], shadowQ.ldB[idx],
                                  (shadowQ.ldW != nullptr) ? shadowQ.ldW[idx] : 0.0f),
                      tr4);
    if constexpr (kPrecomputedTr) {
        float tMax0 = shadowQ.tMax[idx];
        if (scene.aerialPerspective != nullptr && tMax0 < 1e20f) {
            Point3f orig0(shadowQ.ox[idx], shadowQ.oy[idx], shadowQ.oz[idx]);
            ld4 = ApplyAerialPerspectiveShadow(scene.aerialPerspective, scene.rgb2specLut, orig0,
                                               ray.d, tMax0, heroLambda, ld4);
        }
    } else {
        if (scene.aerialPerspective != nullptr && ray.tMax < 1e20f) {
            ld4 = ApplyAerialPerspectiveShadow(scene.aerialPerspective, scene.rgb2specLut, ray.o,
                                               ray.d, ray.tMax, heroLambda, ld4);
        }
    }

    if (MeanActive4(ld4, heroLambda) > 0.0f) {
        uint32_t rawPix = shadowQ.pixelIdx[idx];
        uint32_t pix = UnpackRayPixel(rawPix);
        Vec3f rgb = (heroLambda != 0.0f) ? SpectralToLinearRGB4(ld4, heroLambda) : BetaVec3(ld4);
        if ((rawPix & kShadowFlagShadowCatcher) != 0u) {
            AddShadowCatcherLitDev(film.passFilm, pix, rgb);
            return;
        }
        bool isDirect = (rawPix & kShadowFlagDirect) != 0u;
        AddFilmRadiance(film, pix, rgb, isDirect);
        if (film.passFilm != nullptr && shadowQ.shadowPassTag != nullptr &&
            (film.passFilm->passAovFlags & (kPassAovLightGroups | kPassAovLpe)) != 0u) {
            float fw = (film.curFilterWeight != nullptr) ? film.curFilterWeight[pix] : 1.0f;
            DepositPassRadianceDev(film.passFilm, fw, pix, rgb, shadowQ.shadowPassTag[idx]);
        }
        if ((rawPix & kShadowFlagVolume) != 0u) {
            AddFilmVolumeRadiance(film, pix, rgb, (rawPix & kShadowFlagPrimaryVolScatter) != 0u);
        }
    }
}

template <bool kTwoLevel>
PBRT_D_NOINLINE float4 ComputeInterfaceTriCrossing(const DeviceSceneView& scene, uint32_t triIdx,
                                                   uint32_t instIdx, float b1, float b2,
                                                   Point3f curO, Vec3f dir, float hitT,
                                                   float rayTime) {
    const TriShading ts = scene.triShading[triIdx];
    uint32_t effMatId = ts.matId;
    if constexpr (kTwoLevel) {
        if (instIdx != 0xFFFFFFFFu && scene.instances != nullptr) {
            effMatId = ResolveInstanceMatId(ts.matId, scene.instances[instIdx].instanceId,
                                            scene.instExtRes);
        }
    }
    if (static_cast<MaterialType>(scene.materials[effMatId].type) != MaterialType::kInterface) {
        return make_float4(0.0f, 0.0f, 0.0f, __uint_as_float(0xFFFFFFFFu));
    }
    TriGeom tg = scene.triGeom[triIdx];
    Normal3f ng = ts.geomNormal;
    if (TriMotionHasVertexDeform(scene.motionRes)) {
        MotionTriHit mh = EvalMotionTriHit(scene.triGeom, scene.triShading, scene.triMotion,
                                           scene.motionRes, triIdx, b1, b2, rayTime);
        tg.v0 = mh.verts.v0;
        tg.v1 = mh.verts.v1;
        tg.v2 = mh.verts.v2;
        ng = mh.ng;
    }
    float b0 = 1.0f - b1 - b2;
    Point3f p = b0 * tg.v0 + b1 * tg.v1 + b2 * tg.v2;
    float triScale = fmaxf(MaxComponent(Vec3f(Abs(tg.v0))),
                           fmaxf(MaxComponent(Vec3f(Abs(tg.v1))), MaxComponent(Vec3f(Abs(tg.v2)))));
    Vec3f objPError =
        Gamma(7) * (Vec3f(Abs(b0 * tg.v0)) + Vec3f(Abs(b1 * tg.v1)) + Vec3f(Abs(b2 * tg.v2)));
    float minErr = Gamma(7) * triScale;
    Vec3f pErr(fmaxf(objPError.x, minErr), fmaxf(objPError.y, minErr), fmaxf(objPError.z, minErr));
    if constexpr (kTwoLevel) {
        if (instIdx != 0xFFFFFFFFu && scene.instances != nullptr) {
            const GpuInstance inst = scene.instances[instIdx];
            float o2w[12];
            float w2o[12];
            const bool instHasMotion = InstanceHasMotionKeys(scene.motionRes, inst.instanceId);
            if (instHasMotion) {
                EvalInstanceMotionMats(scene.motionRes, inst.instanceId, rayTime, o2w, w2o);
            } else {
                for (int k = 0; k < 12; ++k) {
                    o2w[k] = inst.objToWorld[k];
                    w2o[k] = inst.worldToObj[k];
                }
            }
            pErr = TransformPointError3x4(o2w, p, pErr);
            p = TransformPoint3x4(o2w, p);
            if (instHasMotion) {
                Point3f pRay = curO + hitT * dir;
                pErr += Abs(p - pRay) + Gamma(7) * Vec3f(Abs(pRay));
            }
            ng = TransformNormalInvT3x4(w2o, ng);
        }
    } else {
        (void)instIdx;
        (void)curO;
        (void)hitT;
    }
    float errDist = Dot(Abs(ng), pErr);
    Point3f nextO = OffsetRayOriginDist(p, errDist, ng, dir);
    uint32_t packed = (effMatId & 0x7FFFFFFFu) | ((Dot(ng, -dir) > 0.0f) ? 0x80000000u : 0u);
    return make_float4(nextO.x, nextO.y, nextO.z, __uint_as_float(packed));
}

PBRT_D_NOINLINE float4 ComputeInterfaceExtraCrossing(const DeviceSceneView& scene, uint32_t primRef,
                                                     Point3f orig, Vec3f dir, float hitT,
                                                     float rayTime) {
    const GpuExtraPrimResources* res = scene.extraPrimRes;
    if (res == nullptr) return make_float4(0.0f, 0.0f, 0.0f, __uint_as_float(0xFFFFFFFFu));
    uint32_t kind = UnpackExtraPrimKind(primRef);
    uint32_t idx = UnpackExtraPrimIdx(primRef);
    float tLimit = (hitT < 1e20f) ? (hitT + fmaxf(1e-3f, 2e-3f * hitT)) : kInfinity;
    Ray r(orig, dir, tLimit);
    ExtraPrimHit eh{};
    if (kind == kExtraKindSphere) {
        if (res->spheres == nullptr || idx >= res->sphereCount) {
            return make_float4(0.0f, 0.0f, 0.0f, __uint_as_float(0xFFFFFFFFu));
        }
        const GpuSpherePrim& sp = res->spheres[idx];
        if (static_cast<MaterialType>(scene.materials[sp.matId].type) != MaterialType::kInterface) {
            return make_float4(0.0f, 0.0f, 0.0f, __uint_as_float(0xFFFFFFFFu));
        }
        if (!IntersectSpherePrim(r, sp, idx, &eh)) {
            return make_float4(0.0f, 0.0f, 0.0f, __uint_as_float(0xFFFFFFFFu));
        }
    } else if (kind == kExtraKindAnalytic) {
        if (res->analyticPrims == nullptr || idx >= res->analyticPrimCount) {
            return make_float4(0.0f, 0.0f, 0.0f, __uint_as_float(0xFFFFFFFFu));
        }
        const GpuAnalyticPrim& ap = res->analyticPrims[idx];
        if (static_cast<MaterialType>(scene.materials[ap.matId].type) != MaterialType::kInterface) {
            return make_float4(0.0f, 0.0f, 0.0f, __uint_as_float(0xFFFFFFFFu));
        }
        if (!IntersectAnalyticPrimImpl<ExtraPrimEvalMode::kFull>(r, rayTime, ap, idx, res, &eh,
                                                                 nullptr)) {
            return make_float4(0.0f, 0.0f, 0.0f, __uint_as_float(0xFFFFFFFFu));
        }
    } else {
        return make_float4(0.0f, 0.0f, 0.0f, __uint_as_float(0xFFFFFFFFu));
    }
    Point3f nextO = OffsetRayOriginDist(eh.p, eh.errDist, eh.ng, dir);
    uint32_t packed = (eh.matId & 0x7FFFFFFFu) | ((Dot(eh.ng, -dir) > 0.0f) ? 0x80000000u : 0u);
    return make_float4(nextO.x, nextO.y, nextO.z, __uint_as_float(packed));
}

template <bool kTwoLevel>
PBRT_D ShadowCrossingResult AdvanceShadowInterfaceCrossing(const DeviceSceneView& scene,
                                                           uint32_t triIdx, uint32_t instIdx,
                                                           float b1, float b2, const Vec3f& dir,
                                                           float hitT, float rayTime, Point3f& curO,
                                                           float& remT, MediumStack& curStack) {
    float4 crossRes = (instIdx == kMediumHitExtraPrimInst)
                          ? ComputeInterfaceExtraCrossing(scene, triIdx, curO, dir, hitT, rayTime)
                          : ComputeInterfaceTriCrossing<kTwoLevel>(scene, triIdx, instIdx, b1, b2,
                                                                   curO, dir, hitT, rayTime);
    uint32_t packedCross = __float_as_uint(crossRes.w);
    if (packedCross == 0xFFFFFFFFu) {
        return ShadowCrossingResult::kOccluded;
    }
    Point3f nextO(crossRes.x, crossRes.y, crossRes.z);
    uint32_t hitMatId = packedCross & 0x7FFFFFFFu;
    bool entering = (packedCross & 0x80000000u) != 0u;

    curStack = ResolveMediumInterfaceTransition(curStack, hitMatId, entering, scene.materials,
                                                scene.materialExt, 0xFFFFFFFFu, scene.media);
    if (remT < 1e20f) {
        float adv = fmaxf(hitT, Dot(nextO - curO, dir));
        remT -= adv;
        if (remT <= 1e-5f) {
            return ShadowCrossingResult::kReachedLight;
        }
    }
    curO = nextO;
    return ShadowCrossingResult::kContinue;
}

struct SssTriangleHitResolved {
    Point3f p;
    Normal3f ng;
    Normal3f ns;
    Vec2f uv;
    float errDist;
    float hitConeWidth;
    float coneFootprint;
};

template <bool kTwoLevel>
PBRT_D void ResolveSssTriangleHitGeomBase(const DeviceSceneView& scene, uint32_t triIdx,
                                          uint32_t instIdx, float b1, float b2, float rayTime,
                                          SssTriangleHitResolved* out) {
    const TriShading ts = scene.triShading[triIdx];
    TriGeom tg = scene.triGeom[triIdx];
    float b0 = 1.0f - b1 - b2;
    Normal3f ns;
    Normal3f ng;
    if (TriMotionHasVertexDeform(scene.motionRes)) {
        MotionTriHit mh = EvalMotionTriHit(scene.triGeom, scene.triShading, scene.triMotion,
                                           scene.motionRes, triIdx, b1, b2, rayTime);
        tg.v0 = mh.verts.v0;
        tg.v1 = mh.verts.v1;
        tg.v2 = mh.verts.v2;
        ns = mh.ns;
        ng = mh.ng;
    } else {
        ns = Normalize(b0 * ts.n0 + b1 * ts.n1 + b2 * ts.n2);
        ng = ts.geomNormal;
    }
    Point3f p = b0 * tg.v0 + b1 * tg.v1 + b2 * tg.v2;
    float triScale = fmaxf(MaxComponent(Vec3f(Abs(tg.v0))),
                           fmaxf(MaxComponent(Vec3f(Abs(tg.v1))), MaxComponent(Vec3f(Abs(tg.v2)))));
    Vec3f objPError =
        Gamma(7) * (Vec3f(Abs(b0 * tg.v0)) + Vec3f(Abs(b1 * tg.v1)) + Vec3f(Abs(b2 * tg.v2)));
    float minErr = Gamma(7) * triScale;
    Vec3f pErr(fmaxf(objPError.x, minErr), fmaxf(objPError.y, minErr), fmaxf(objPError.z, minErr));
    Vec2f uv = b0 * ts.uv0 + b1 * ts.uv1 + b2 * ts.uv2;
    Vec3f e0 = tg.v1 - tg.v0;
    Vec3f e1 = tg.v2 - tg.v0;

    if constexpr (kTwoLevel) {
        if (instIdx != 0xFFFFFFFFu && scene.instances != nullptr) {
            uint32_t cid = scene.instances[instIdx].instanceId;
            float o2w[12];
            float w2o[12];
            if (InstanceHasMotionKeys(scene.motionRes, cid)) {
                EvalInstanceMotionMats(scene.motionRes, cid, rayTime, o2w, w2o);
            } else {
                for (int k = 0; k < 12; ++k) {
                    o2w[k] = scene.instances[instIdx].objToWorld[k];
                    w2o[k] = scene.instances[instIdx].worldToObj[k];
                }
            }
            pErr = TransformPointError3x4(o2w, p, pErr);
            p = TransformPoint3x4(o2w, p);
            ns = TransformNormalInvT3x4(w2o, ns);
            ng = TransformNormalInvT3x4(w2o, ng);
            e0 = TransformVector3x4(o2w, e0);
            e1 = TransformVector3x4(o2w, e1);
        }
    } else {
        (void)instIdx;
    }
    if (Dot(ns, ng) < 0.0f) ns = -ns;

    float errDist = Dot(Abs(ng), pErr);
    float uvArea = fabsf((ts.uv1.x - ts.uv0.x) * (ts.uv2.y - ts.uv0.y) -
                         (ts.uv1.y - ts.uv0.y) * (ts.uv2.x - ts.uv0.x));
    float worldArea = Length(Cross(e0, e1));
    float uvScale = sqrtf(fmaxf(1e-12f, uvArea) / fmaxf(1e-12f, worldArea));

    out->p = p;
    out->ng = ng;
    out->ns = ns;
    out->uv = uv;
    out->errDist = errDist;
    out->hitConeWidth = 0.0f;
    out->coneFootprint = uvScale;
}

template <bool kTwoLevel>
PBRT_D_NOINLINE void ResolveSssTriangleHitGeomDev(const DeviceSceneView& scene, uint32_t triIdx,
                                                  uint32_t instIdx, float b1, float b2,
                                                  float rayTime, SssTriangleHitResolved* out) {
    ResolveSssTriangleHitGeomBase<kTwoLevel>(scene, triIdx, instIdx, b1, b2, rayTime, out);
}

template <bool kTwoLevel>
PBRT_D SssTriangleHitResolved ResolveSssTriangleHit(const DeviceSceneView& scene, uint32_t triIdx,
                                                    uint32_t instIdx, float hitT, float b1,
                                                    float b2, const Vec3f& wo, float coneWidth,
                                                    float coneSpread, float rayTime) {
    SssTriangleHitResolved out{};
    ResolveSssTriangleHitGeomBase<kTwoLevel>(scene, triIdx, instIdx, b1, b2, rayTime, &out);
    float hitConeWidth = coneWidth + hitT * coneSpread;
    out.hitConeWidth = hitConeWidth;
    out.coneFootprint = hitConeWidth * out.coneFootprint / fmaxf(0.15f, fabsf(Dot(out.ns, wo)));
    return out;
}

} // namespace pbrt
