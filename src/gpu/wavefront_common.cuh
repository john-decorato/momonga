#pragma once

#include "accel/cwbvh_traversal.cuh"
#include "core/cuda_check.cuh"
#include "core/math.cuh"
#include "gpu/wavefront_closure.cuh"
#include "gpu/wavefront_hit_shade.cuh"
#include "gpu/wavefront_launchers.hpp"
#include "gpu/wavefront_queues.cuh"
#include "lights/env_map.cuh"
#include "lights/light_eval.cuh"
#include "lights/physical_sky.cuh"
#include "materials/material.cuh"
#include "materials/medium_stack.cuh"
#include "sampling/sampler.cuh"
#include "scene/device_scene_view.cuh"
#include "spectral/spectral_eval.cuh"
#include "spectral/spectrum.cuh"

#include <cstdint>
#include <type_traits>

namespace pbrt {
namespace kernels {

template <typename Fn> inline void DispatchBool(bool flag, Fn&& fn) {
    if (flag) {
        fn(std::true_type{});
    } else {
        fn(std::false_type{});
    }
}

template <typename Fn>
__device__ __forceinline__ void ForEachPersistentRay(const uint32_t* countPtr, uint32_t capacity,
                                                     unsigned long long* totalRays,
                                                     uint32_t* rayCursor, Fn&& fn) {
    uint32_t rawCount = *countPtr;
    uint32_t rayCount = (rawCount < capacity) ? rawCount : capacity;
    if (blockIdx.x == 0u && threadIdx.x == 0u && rayCount > 0u) {
        atomicAdd(totalRays, static_cast<unsigned long long>(rayCount));
    }
    if (rayCount == 0u) return;

    uint32_t globalTid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t laneId = 0u;
    asm("mov.u32 %0, %%laneid;" : "=r"(laneId));

    while (true) {
        uint32_t warpBase = 0u;
        if (laneId == 0u) {
            warpBase = atomicAdd(rayCursor, 32u);
        }
        warpBase = __shfl_sync(0xFFFFFFFFu, warpBase, 0);
        if (warpBase >= rayCount) break;

        uint32_t i = warpBase + laneId;
        if (i < rayCount) {
            fn(i, globalTid, stride);
        }
    }
}

template <typename MedArg = MediumStackRef>
PBRT_D uint32_t PushNextRay(RayQueue::View q, const Ray& ray, const Vec3f& beta,
                            const Normal3f& prevN, float prevPdf, uint32_t pix, uint32_t flags,
                            const MedArg& medArg, uint32_t depthState, float coneWidth = 0.0f,
                            float coneSpread = 0.0f, float rayTime = 0.0f, float heroLambda = 0.0f,
                            float betaW = 0.0f, uint32_t pathState = 0u,
                            uint32_t prevObjId = kNoLightLinkObjId) {
    uint32_t idx = WarpAtomicInc(q.count);
    if (idx >= q.capacity) return 0xFFFFFFFFu;
    q.ox[idx] = ray.o.x;
    q.oy[idx] = ray.o.y;
    q.oz[idx] = ray.o.z;
    q.dx[idx] = ray.d.x;
    q.dy[idx] = ray.d.y;
    q.dz[idx] = ray.d.z;
    q.betaR[idx] = beta.x;
    q.betaG[idx] = beta.y;
    q.betaB[idx] = beta.z;
    q.prevNOct[idx] = EncodeOctUnit(prevN);
    q.prevPdf[idx] = prevPdf;
    q.pixelIdx[idx] = PackRayPixelFlags(pix, flags);
    WriteQueueMediumStack(q.medStackIds, q.medStackMeta, q.capacity, idx, medArg);
    if (q.rayDepthState != nullptr) q.rayDepthState[idx] = depthState;
    if (q.coneWidth != nullptr) q.coneWidth[idx] = coneWidth;
    if (q.coneSpread != nullptr) q.coneSpread[idx] = coneSpread;
    if (q.rayTime != nullptr) q.rayTime[idx] = rayTime;
    if (q.heroLambda != nullptr) q.heroLambda[idx] = heroLambda;
    if (q.betaW != nullptr) q.betaW[idx] = betaW;
    if (q.pathState != nullptr) q.pathState[idx] = pathState;
    if (q.prevObjectId != nullptr) q.prevObjectId[idx] = prevObjId;
    return idx;
}

inline constexpr uint32_t kRayDiffFlagDelta = 1u << 0u;
inline constexpr uint32_t kRayDiffFlagTransmission = 1u << 1u;
inline constexpr uint32_t kRayDiffFlagPassThrough = 1u << 2u;

PBRT_D_NOINLINE void CopyRayDiffSlotDev(GpuRayDiff* __restrict__ outRayDiffs, uint32_t dstIdx,
                                        const GpuRayDiff* __restrict__ srcRayDiffs,
                                        uint32_t srcIdx) {
    if (outRayDiffs == nullptr || dstIdx == 0xFFFFFFFFu) return;
    outRayDiffs[dstIdx] = (srcRayDiffs != nullptr) ? srcRayDiffs[srcIdx] : GpuRayDiff::Invalid();
}

PBRT_D_NOINLINE void StoreBounceRayDiffDev(GpuRayDiff* __restrict__ outRayDiffs, uint32_t dstIdx,
                                           const GpuRayDiff* __restrict__ srcRayDiffs,
                                           uint32_t srcIdx, Point3f p, uint32_t ngOct,
                                           uint32_t woOct, Vec3f wi, float etaIncOverTrans,
                                           uint32_t diffFlags, float coneWidth, float coneSpread) {
    if (outRayDiffs == nullptr || dstIdx == 0xFFFFFFFFu) return;
    if ((diffFlags & kRayDiffFlagPassThrough) != 0u) {
        outRayDiffs[dstIdx] =
            (srcRayDiffs != nullptr) ? srcRayDiffs[srcIdx] : GpuRayDiff::Invalid();
        return;
    }
    if ((diffFlags & kRayDiffFlagDelta) != 0u && srcRayDiffs != nullptr) {
        Normal3f ng = DecodeOctNormal(ngOct);
        Vec3f wo = DecodeOctUnit(woOct);
        bool isTransmission = (diffFlags & kRayDiffFlagTransmission) != 0u;
        outRayDiffs[dstIdx] =
            TransferSpecularRayDiff(p, ng, wo, wi, etaIncOverTrans, isTransmission,
                                    srcRayDiffs[srcIdx], coneWidth, coneSpread);
        return;
    }
    outRayDiffs[dstIdx] = MakeConeRayDiff(p, wi, coneWidth, coneSpread);
}

PBRT_D_NOINLINE void StoreConeRayDiffDev(GpuRayDiff* __restrict__ outRayDiffs, uint32_t dstIdx,
                                         Point3f p, Vec3f wi, float coneWidth, float coneSpread) {
    if (outRayDiffs == nullptr || dstIdx == 0xFFFFFFFFu) return;
    outRayDiffs[dstIdx] = MakeConeRayDiff(p, wi, coneWidth, coneSpread);
}

inline constexpr uint32_t kShadowLightKindNone = 0u;
inline constexpr uint32_t kShadowLightKindArea = 1u;
inline constexpr uint32_t kShadowLightKindPunctual = 2u;
inline constexpr uint32_t kShadowLightKindInfinite = 3u;
inline constexpr uint32_t kShadowLightIdxMask = 0x3FFFFFFFu;

PBRT_HD uint32_t PackShadowLinkLight(uint32_t kind, uint32_t idx) {
    return ((kind & 3u) << 30u) | (idx & kShadowLightIdxMask);
}

PBRT_D_NOINLINE void StoreShadowLinkMaskDev(uint64_t* shadowLinkMask, uint32_t idx,
                                            const GpuPassResources* passRes,
                                            uint32_t infiniteLightCount,
                                            uint32_t packedShadowLight) {
    uint64_t mask = kDefaultLinkMask;
    if (passRes != nullptr && (passRes->passFlags & kPassFlagHasShadowLinks) != 0u) {
        uint32_t kind = packedShadowLight >> 30u;
        uint32_t lIdx = packedShadowLight & kShadowLightIdxMask;
        if (kind == kShadowLightKindArea) {
            mask = GetAreaLightShadowMask(passRes, lIdx);
        } else if (kind == kShadowLightKindPunctual) {
            mask = GetPunctualLightShadowMask(passRes, lIdx);
        } else if (kind == kShadowLightKindInfinite) {
            if (lIdx == kShadowLightIdxMask) {
                uint64_t acc = 0ull;
                for (uint32_t k = 0u; k < infiniteLightCount; ++k) {
                    acc |= GetInfiniteLightShadowMask(passRes, k);
                }
                mask = (infiniteLightCount > 0u) ? acc : kDefaultLinkMask;
            } else {
                mask = GetInfiniteLightShadowMask(passRes, lIdx);
            }
        }
    }
    shadowLinkMask[idx] = mask;
}

template <typename MedArg = MediumStackRef>
PBRT_D uint32_t PushShadowRaySlot(ShadowRayQueue::View q, const Ray& ray, const Vec3f& ld,
                                  uint32_t pix, float rayTime = 0.0f, float heroLambda = 0.0f,
                                  float ldW = 0.0f, const MedArg& medArg = MediumStackRef{},
                                  uint32_t pathState = 0u) {
    uint32_t idx = WarpAtomicInc(q.count);
    if (idx >= q.capacity) return 0xFFFFFFFFu;
    q.ox[idx] = ray.o.x;
    q.oy[idx] = ray.o.y;
    q.oz[idx] = ray.o.z;
    q.dx[idx] = ray.d.x;
    q.dy[idx] = ray.d.y;
    q.dz[idx] = ray.d.z;
    q.tMax[idx] = ray.tMax;
    q.ldR[idx] = ld.x;
    q.ldG[idx] = ld.y;
    q.ldB[idx] = ld.z;
    if (q.rayTime != nullptr) q.rayTime[idx] = rayTime;
    if (q.heroLambda != nullptr) q.heroLambda[idx] = heroLambda;
    if (q.ldW != nullptr) q.ldW[idx] = ldW;
    q.pixelIdx[idx] = pix;
    WriteQueueMediumStack(q.medStackIds, q.medStackMeta, q.capacity, idx, medArg);
    if (q.pathState != nullptr) q.pathState[idx] = pathState;
    return idx;
}

__device__ __forceinline__ void StoreShadowPassTagInline(uint32_t* shadowPassTag, uint32_t idx,
                                                         const GpuPassFilmView* pf,
                                                         uint32_t curPathState, uint8_t scatterSym,
                                                         const GpuPassResources* passRes,
                                                         uint32_t packedShadowLight) {
    uint32_t kind = packedShadowLight >> 30u;
    uint32_t lIdx = packedShadowLight & kShadowLightIdxMask;
    uint32_t lightGroupId = 0u;
    uint8_t lightSym = kLpeLightArea;
    if (kind == kShadowLightKindArea) {
        lightGroupId = GetAreaLightGroup(passRes, lIdx);
        lightSym = kLpeLightArea;
    } else if (kind == kShadowLightKindPunctual) {
        lightGroupId = GetPunctualLightGroup(passRes, lIdx);
        lightSym = kLpeLightPunctual;
    } else if (kind == kShadowLightKindInfinite) {
        uint32_t infIdx = (lIdx == kShadowLightIdxMask) ? 0u : lIdx;
        lightGroupId = GetInfiniteLightGroup(passRes, infIdx);
        lightSym = kLpeLightEnv;
    }
    uint16_t lpeMask = 0u;
    if (pf != nullptr && (pf->passAovFlags & kPassAovLpe) != 0u && pf->lpeDfa != nullptr) {
        uint8_t midState = StepLpeDfa(pf->lpeDfa, UnpackLpeState(curPathState), scatterSym);
        lpeMask = EvalLpeAcceptMask(pf->lpeDfa, midState, lightSym, lightGroupId);
    }
    shadowPassTag[idx] = PackPassTag(lightGroupId, lpeMask);
}

PBRT_D_NOINLINE void StoreShadowPassTagScalarDev(uint32_t* shadowPassTag, uint32_t idx,
                                                 const GpuPassFilmView* pf, uint32_t curPathState,
                                                 uint8_t scatterSym,
                                                 const GpuPassResources* passRes,
                                                 uint32_t packedShadowLight) {
    StoreShadowPassTagInline(shadowPassTag, idx, pf, curPathState, scatterSym, passRes,
                             packedShadowLight);
}

PBRT_D_NOINLINE void
StoreShadowPassSidecarsDev(uint64_t* shadowLinkMask, uint32_t* shadowPassTag, uint32_t idx,
                           const GpuPassResources* passRes, uint32_t infiniteLightCount,
                           uint32_t packedShadowLight, const GpuPassFilmView* pf,
                           const uint32_t* pathStateArr, uint32_t srcSlot, uint8_t scatterSym) {
    if (shadowLinkMask != nullptr) {
        StoreShadowLinkMaskDev(shadowLinkMask, idx, passRes, infiniteLightCount, packedShadowLight);
    }
    if (shadowPassTag != nullptr) {
        uint32_t curPs = (pathStateArr != nullptr) ? pathStateArr[srcSlot] : 0u;
        StoreShadowPassTagInline(shadowPassTag, idx, pf, curPs, scatterSym, passRes,
                                 packedShadowLight);
    }
}

template <typename MedArg = MediumStackRef>
PBRT_D void PushShadowRay(ShadowRayQueue::View q, const Ray& ray, const Vec3f& ld, uint32_t pix,
                          float rayTime = 0.0f, float heroLambda = 0.0f, float ldW = 0.0f,
                          const MedArg& medArg = MediumStackRef{}, uint32_t pathState = 0u,
                          const GpuPassResources* passRes = nullptr,
                          uint32_t infiniteLightCount = 0u, uint32_t packedShadowLight = 0u,
                          const GpuPassFilmView* passFilm = nullptr,
                          uint8_t scatterSym = kLpeReflectDiffuse) {
    uint32_t idx = PushShadowRaySlot(q, ray, ld, pix, rayTime, heroLambda, ldW, medArg, pathState);
    if (idx != 0xFFFFFFFFu) {
        if (q.shadowLinkMask != nullptr) {
            StoreShadowLinkMaskDev(q.shadowLinkMask, idx, passRes, infiniteLightCount,
                                   packedShadowLight);
        }
        if (q.shadowPassTag != nullptr) {
            StoreShadowPassTagScalarDev(q.shadowPassTag, idx, passFilm, pathState, scatterSym,
                                        passRes, packedShadowLight);
        }
    }
}

inline constexpr int32_t kNeeSpdDirectSpectral = -2;

struct UnifiedNeeSample {
    Vec3f wi{0.0f};
    Vec3f radiance{0.0f};
    float radianceW = 0.0f;
    Point3f shadowOrig{0.0f};
    float tMax = kInfinity;
    float pdf = 0.0f;
    uint32_t packedShadowLight = 0u;
    int32_t spdId = -1;
    bool hasTexScale = false;
    bool isDelta = false;
    bool valid = false;
};

PBRT_D float4 ResolveNeeRadiance4(const DeviceSceneView& scene, const Vec3f& rad, float radW,
                                  int32_t spdId, bool hasTexScale, float heroLambda) {
    if (spdId == kNeeSpdDirectSpectral) {
        return MakeBeta4(rad, radW);
    }
    float4 rad4 = EvalRgbOrSpd4(scene, rad, spdId, heroLambda);
    if (hasTexScale) {
        rad4 = Mul4(rad4, EvalRgbOrSpd4(scene, rad, -1, heroLambda));
    }
    return rad4;
}

PBRT_D_NOINLINE void SampleEmissiveVolumeNEE(const DeviceSceneView& scene, const Point3f& p,
                                             float errDist, const Normal3f& ng, float uLightPick,
                                             float baseVol, float probVol, const Vec2f& uLightPos,
                                             float rayTime, float heroLambda,
                                             UnifiedNeeSample* outRes) {
    const GpuVolumeResources* vr = scene.volumeRes;
    if (vr == nullptr || scene.media == nullptr || vr->emissiveCells == nullptr ||
        vr->emissiveAlias == nullptr || vr->emissiveCellCount == 0u ||
        vr->emissiveTotalPower <= 0.0f || vr->sparseVolumes == nullptr ||
        vr->brickTables == nullptr || vr->brickPool == nullptr) {
        return;
    }
    float uVol = Clamp((uLightPick - baseVol) / fmaxf(probVol, 1e-6f), 0.0f, 0.999999f);
    float remappedU = 0.0f;
    float aliasPmf = 0.0f;
    uint32_t entryIdx =
        SampleAliasTable1D(vr->emissiveAlias, vr->emissiveCellCount, uVol, &remappedU, &aliasPmf);
    const GpuEmissiveVolCell cell = vr->emissiveCells[entryIdx];
    if (cell.mediumIdx >= scene.mediumCount || cell.worldVolume <= 1e-12f || cell.power <= 0.0f) {
        return;
    }
    const GpuMedium& med = scene.media[cell.mediumIdx];
    if (med.volumeIdx < 0 || static_cast<uint32_t>(med.volumeIdx) >= vr->sparseVolumeCount) {
        return;
    }
    constexpr float kInvDim = 1.0f / static_cast<float>(kMajorantGridDim);
    Vec3f uvw(
        (static_cast<float>(cell.cellIdx & 15u) + Clamp(remappedU, 0.0f, 0.99999f)) * kInvDim,
        (static_cast<float>((cell.cellIdx >> 4u) & 15u) + Clamp(uLightPos.x, 0.0f, 0.99999f)) *
            kInvDim,
        (static_cast<float>((cell.cellIdx >> 8u) & 15u) + Clamp(uLightPos.y, 0.0f, 0.99999f)) *
            kInvDim);
    const GpuSparseVolumeDesc& desc = vr->sparseVolumes[med.volumeIdx];
    Vec3f sampleUvw = AdvectVolumeUVW(desc, vr->brickTables, vr->brickPool, med, uvw, rayTime);
    float rho = 0.0f;
    float tempK = 0.0f;
    if (desc.nx > 0u && desc.ny > 0u && desc.nz > 0u && desc.bx > 0u && desc.by > 0u &&
        desc.bz > 0u) {
        if (desc.densityTableOffset >= 0) {
            rho = fmaxf(0.0f, SampleSparseVolumeScalar(desc, vr->brickTables, vr->brickPool,
                                                       desc.densityTableOffset,
                                                       desc.densityValScale, sampleUvw)) *
                  med.densityScale;
        }
        if (rho > 0.0f && desc.tempTableOffset >= 0 && med.blackbodyIntensity > 0.0f) {
            tempK = fmaxf(0.0f, SampleSparseVolumeScalar(desc, vr->brickTables, vr->brickPool,
                                                         desc.tempTableOffset, desc.tempValScale,
                                                         sampleUvw)) *
                    med.blackbodyTempScale;
        }
    }
    if (rho <= 0.0f) return;

    float4 leVol4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    bool directSpectral = (heroLambda != 0.0f);
    if (directSpectral) {
        float4 sA4, sS4, sT4;
        EvalMediumSpectralParams4(scene, med, heroLambda, &sA4, &sS4, &sT4);
        if (tempK >= 600.0f && med.blackbodyIntensity > 0.0f) {
            float4 bb4 = EvalBlackbody4(tempK, heroLambda);
            leVol4 = Add4(leVol4, Scale4(Mul4(Scale4(sA4, rho), bb4), med.blackbodyIntensity));
        }
        if (Luminance(med.emission) > 0.0f) {
            leVol4 = Add4(leVol4, Scale4(EvalRgbOrSpd4(scene, med.emission, -1, heroLambda), rho));
        }
        if (MeanActive4(leVol4, heroLambda) <= 0.0f) return;
    } else {
        Vec3f leVol(0.0f);
        if (tempK >= 600.0f && med.blackbodyIntensity > 0.0f) {
            leVol += (med.sigmaA * rho) * BlackbodyPlanckRGB(tempK) * med.blackbodyIntensity;
        }
        if (Luminance(med.emission) > 0.0f) {
            leVol += med.emission * rho;
        }
        if (Luminance(leVol) <= 0.0f) return;
        leVol4 = make_float4(leVol.x, leVol.y, leVol.z, 0.0f);
    }

    Point3f pWorld = med.bMin + uvw * (med.bMax - med.bMin);
    if (med.transformIdx >= 0 && vr->transforms != nullptr &&
        static_cast<uint32_t>(med.transformIdx) < vr->transformCount) {
        pWorld = TransformPoint3x4(vr->transforms[med.transformIdx].localToWorld, pWorld);
    }
    Vec3f toVol = pWorld - p;
    float dist2 = LengthSquared(toVol);
    if (dist2 <= 1e-8f) return;
    Point3f shadowOrig =
        (errDist > 0.0f) ? OffsetRayOriginDist(p, errDist, ng, toVol / sqrtf(dist2)) : p;
    Vec3f seg = pWorld - shadowOrig;
    float seg2 = LengthSquared(seg);
    if (seg2 <= 1e-8f) return;
    float segLen = sqrtf(seg2);
    float cellLen = cbrtf(cell.worldVolume);
    float dirPdf =
        (probVol * (cell.power / vr->emissiveTotalPower) / cell.worldVolume) * seg2 * cellLen;
    if (dirPdf <= 1e-12f || !isfinite(dirPdf)) return;

    float4 scaled4 = Scale4(leVol4, cellLen);
    outRes->wi = seg / segLen;
    outRes->radiance = BetaVec3(scaled4);
    outRes->radianceW = scaled4.w;
    outRes->shadowOrig = shadowOrig;
    outRes->tMax = segLen;
    outRes->pdf = dirPdf;
    outRes->spdId = directSpectral ? kNeeSpdDirectSpectral : -1;
    outRes->hasTexScale = false;
    outRes->isDelta = false;
    outRes->valid = true;
}

__device__ inline float4 SampleTexDev(const DeviceSceneView& scene, int32_t texId, float u,
                                      float v) {
#if defined(__CUDA_ARCH__)
    if (scene.texExtRes != nullptr && scene.texExtRes->hasUdim != 0u) {
        UdimSampleCoord uc = ResolveUdimTexIdDev(scene.texExtRes, texId, u, v);
        texId = uc.texId;
        u = uc.u;
        v = uc.v;
        if (texId < 0 || static_cast<uint32_t>(texId) >= scene.textureCount) {
            return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    return tex2D<float4>(scene.textures[texId], u, v);
#else
    (void)scene;
    (void)texId;
    (void)u;
    (void)v;
    return make_float4(1.0f, 1.0f, 1.0f, 1.0f);
#endif
}

struct TexLookupView {
    const cudaTextureObject_t* textures = nullptr;
    const float* textureDims = nullptr;
    const GpuTextureExtResources* texExtRes = nullptr;
    uint32_t textureCount = 0u;
};

__device__ inline TexLookupView MakeTexLookupView(const DeviceSceneView& scene) {
    return TexLookupView{scene.textures, scene.textureDims, scene.texExtRes, scene.textureCount};
}

__device__ inline float4 SampleTexGradViewDev(TexLookupView tv, int32_t texId, float u, float v,
                                              float4 uvGrad) {
#if defined(__CUDA_ARCH__)
    if (tv.texExtRes != nullptr && tv.texExtRes->hasUdim != 0u) {
        UdimSampleCoord uc = ResolveUdimTexIdDev(tv.texExtRes, texId, u, v);
        texId = uc.texId;
        u = uc.u;
        v = uc.v;
        if (texId < 0 || static_cast<uint32_t>(texId) >= tv.textureCount) {
            return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    return tex2DGrad<float4>(tv.textures[texId], u, v, make_float2(uvGrad.x, uvGrad.y),
                             make_float2(uvGrad.z, uvGrad.w));
#else
    (void)tv;
    (void)texId;
    (void)u;
    (void)v;
    (void)uvGrad;
    return make_float4(1.0f, 1.0f, 1.0f, 1.0f);
#endif
}

__device__ inline uint32_t LookupTexMetaFlagsViewDev(TexLookupView tv, int32_t texId) {
    if (tv.texExtRes == nullptr || tv.texExtRes->texMeta == nullptr || texId < 0 ||
        static_cast<uint32_t>(texId) >= tv.texExtRes->texMetaCount) {
        return 0u;
    }
    return tv.texExtRes->texMeta[texId].flags;
}

__device__ inline float4 SampleTexGradDev(const DeviceSceneView& scene, int32_t texId, float u,
                                          float v, float4 uvGrad) {
    return SampleTexGradViewDev(MakeTexLookupView(scene), texId, u, v, uvGrad);
}

PBRT_D void PackLightBvhNeeSample(const DeviceSceneView& scene, const LightSampleResult& ls,
                                  bool spectralMode, UnifiedNeeSample* outRes,
                                  uint8_t neeVisMask = kVisAll,
                                  uint32_t objId = kNoLightLinkObjId) {
    float lightPdf = ls.areaPdf * scene.probLightBvh;
    if (!ls.valid || lightPdf <= 1e-9f) return;
    if (scene.passRes != nullptr) {
        if ((scene.passRes->passFlags & kPassFlagHasLightVis) != 0u) {
            bool vis = ls.isPunctual
                           ? IsPunctualLightVisible(scene.passRes, ls.lightIdx, neeVisMask)
                           : IsAreaLightVisible(scene.passRes, ls.lightIdx, neeVisMask);
            if (!vis) return;
        }
        if ((scene.passRes->passFlags & kPassFlagHasLightLinks) != 0u) {
            bool linked = ls.isPunctual ? IsPunctualLightLinked(scene.passRes, objId, ls.lightIdx)
                                        : IsAreaLightLinked(scene.passRes, objId, ls.lightIdx);
            if (!linked) return;
        }
    }
    Vec3f rad = ls.radiance;
    bool hasTex = false;
    Vec3f texCol(1.0f);
    if (ls.isPunctual) {
        if (ls.texScale.x != 1.0f || ls.texScale.y != 1.0f || ls.texScale.z != 1.0f) {
            texCol = ls.texScale;
            hasTex = true;
        }
    } else if (ls.emissiveTexId >= 0 &&
               static_cast<uint32_t>(ls.emissiveTexId) < scene.textureCount) {
        float4 emTex = SampleTexDev(scene, ls.emissiveTexId, ls.uv.x, ls.uv.y);
        texCol = Vec3f(emTex.x, emTex.y, emTex.z);
        hasTex = true;
        rad *= texCol;
    }
    if (Luminance(rad) > 0.0f || ls.spdId >= 0) {
        bool useSpd = (spectralMode && ls.spdId >= 0 && scene.spectralCurves != nullptr &&
                       static_cast<uint32_t>(ls.spdId) < scene.spectralCurveCount);
        outRes->wi = ls.wi;
        outRes->radiance = (useSpd && hasTex) ? texCol : rad;
        outRes->hasTexScale = (useSpd && hasTex);
        outRes->shadowOrig = ls.shadowOrig;
        outRes->tMax = ls.tMax;
        outRes->pdf = lightPdf;
        outRes->packedShadowLight = PackShadowLinkLight(
            ls.isPunctual ? kShadowLightKindPunctual : kShadowLightKindArea, ls.lightIdx);
        outRes->spdId = ls.spdId;
        outRes->isDelta = ls.isDelta;
        outRes->valid = true;
    }
}

PBRT_D void SampleNonBvhLightNEECore(const DeviceSceneView& scene, const Point3f& p, float errDist,
                                     const Normal3f& ng, const Normal3f& nRef, bool hasNormal,
                                     float uLightPick, const Vec2f& uLightPos, bool spectralMode,
                                     float rayTime, float heroLambda, UnifiedNeeSample* outRes,
                                     uint8_t neeVisMask = kVisAll,
                                     uint32_t objId = kNoLightLinkObjId) {
    UnifiedNeeSample res{};
    bool hasEnv =
        (scene.infiniteLightCount > 0u && scene.infiniteLights != nullptr && scene.probEnv > 0.0f);
    bool hasSun =
        (scene.sunDisk != nullptr && scene.sunDisk->enabled != 0u && scene.probSunDisk > 0.0f);
    bool hasDir = (scene.directionalCount > 0u && scene.directionalIndices != nullptr &&
                   scene.directionalCdf != nullptr && scene.directionalPmf != nullptr &&
                   scene.probDirectional > 0.0f);

    if (hasEnv && uLightPick < scene.probEnv) {
        float uEnvPick = Clamp(uLightPick / fmaxf(scene.probEnv, 1e-6f), 0.0f, 0.999999f);
        Vec3f wi(0.0f);
        Vec3f rad(0.0f);
        float envPdf = 0.0f;
        bool ok = false;
        if (scene.portalCount == 0u && scene.infiniteLightCount == 1u) {
            EnvMapSample es = SampleSingleInfiniteLight(scene.infiniteLights[0], uLightPos);
            ok = es.valid;
            wi = es.wi;
            rad = es.radiance;
            envPdf = es.pdf;
        } else {
            ok = SampleInfiniteLightsWithPortalsList(
                scene.infiniteLights, scene.infiniteLightCount, scene.portals, scene.portalCount, p,
                nRef, hasNormal, uEnvPick, uLightPos, &wi, &rad, &envPdf);
        }
        uint32_t envPackedLight = PackShadowLinkLight(
            kShadowLightKindInfinite, (scene.infiniteLightCount == 1u) ? 0u : kShadowLightIdxMask);
        uint32_t envGroupId = GetInfiniteLightGroup(scene.passRes, 0u);
        if (ok && scene.passRes != nullptr &&
            (scene.passRes->passFlags &
             (kPassFlagHasLightVis | kPassFlagHasLightLinks | kPassFlagHasLightGroups)) != 0u) {
            bool multiInfGroups = false;
            if ((scene.passRes->passFlags & kPassFlagHasLightGroups) != 0u &&
                scene.infiniteLightCount > 1u) {
                for (uint32_t k = 1u; k < scene.infiniteLightCount; ++k) {
                    if (GetInfiniteLightGroup(scene.passRes, k) != envGroupId) {
                        multiInfGroups = true;
                        break;
                    }
                }
            }
            if (multiInfGroups) {
                float lumSum = 0.0f;
                for (uint32_t k = 0u; k < scene.infiniteLightCount; ++k) {
                    if (IsInfiniteLightVisible(scene.passRes, k, neeVisMask) &&
                        IsInfiniteLightLinked(scene.passRes, objId, k)) {
                        lumSum += fmaxf(
                            0.0f, Luminance(EvalSingleInfiniteLight(scene.infiniteLights[k], wi)));
                    }
                }
                if (lumSum > 0.0f) {
                    float uGrp = fmodf(uEnvPick * 7.31f + uLightPos.x * 13.17f, 1.0f);
                    float target = uGrp * lumSum;
                    float acc = 0.0f;
                    uint32_t chosenInf = 0u;
                    Vec3f chosenRad(0.0f);
                    float chosenLum = 0.0f;
                    for (uint32_t k = 0u; k < scene.infiniteLightCount; ++k) {
                        if (!IsInfiniteLightVisible(scene.passRes, k, neeVisMask) ||
                            !IsInfiniteLightLinked(scene.passRes, objId, k)) {
                            continue;
                        }
                        Vec3f rk = EvalSingleInfiniteLight(scene.infiniteLights[k], wi);
                        float lk = fmaxf(0.0f, Luminance(rk));
                        if (lk <= 0.0f) continue;
                        chosenInf = k;
                        chosenRad = rk;
                        chosenLum = lk;
                        acc += lk;
                        if (acc >= target) break;
                    }
                    rad = chosenRad * (lumSum / fmaxf(1e-12f, chosenLum));
                    envGroupId = GetInfiniteLightGroup(scene.passRes, chosenInf);
                    envPackedLight = PackShadowLinkLight(kShadowLightKindInfinite, chosenInf);
                    ok = (Luminance(rad) > 0.0f);
                } else {
                    ok = false;
                }
            } else if ((scene.passRes->passFlags &
                        (kPassFlagHasLightVis | kPassFlagHasLightLinks)) != 0u) {
                Vec3f visRad(0.0f);
                uint32_t firstLinked = kShadowLightIdxMask;
                uint32_t linkedCount = 0u;
                for (uint32_t k = 0u; k < scene.infiniteLightCount; ++k) {
                    if (IsInfiniteLightVisible(scene.passRes, k, neeVisMask) &&
                        IsInfiniteLightLinked(scene.passRes, objId, k)) {
                        visRad += EvalSingleInfiniteLight(scene.infiniteLights[k], wi);
                        if (linkedCount == 0u) firstLinked = k;
                        ++linkedCount;
                    }
                }
                rad = visRad;
                ok = (Luminance(rad) > 0.0f);
                if (linkedCount == 1u) {
                    envPackedLight = PackShadowLinkLight(kShadowLightKindInfinite, firstLinked);
                    envGroupId = GetInfiniteLightGroup(scene.passRes, firstLinked);
                }
            }
        }
        if (ok) {
            float lightPdf = envPdf * scene.probEnv;
            if (lightPdf > 1e-10f) {
                res.wi = wi;
                res.radiance = rad;
                res.shadowOrig = (errDist > 0.0f) ? OffsetRayOriginDist(p, errDist, ng, wi) : p;
                res.tMax = kInfinity;
                res.pdf = lightPdf;
                res.packedShadowLight = envPackedLight;
                res.isDelta = false;
                res.valid = true;
            }
        }
        *outRes = res;
        return;
    }

    if (hasSun && uLightPick < (scene.probEnv + scene.probSunDisk)) {
        if (!IsInfiniteLightVisible(scene.passRes, 0u, neeVisMask) ||
            !IsInfiniteLightLinked(scene.passRes, objId, 0u)) {
            *outRes = res;
            return;
        }
        float sunPdf = 0.0f;
        const GpuSunDisk disk = *scene.sunDisk;
        Vec3f wi = SampleSunDisk(disk, uLightPos, &sunPdf);
        float lightPdf = sunPdf * scene.probSunDisk;
        if (lightPdf > 1e-10f) {
            Vec3f rad = EvalSunDiskRadiance(disk, wi);
            if (Luminance(rad) > 0.0f) {
                res.wi = wi;
                res.radiance = rad;
                res.shadowOrig = (errDist > 0.0f) ? OffsetRayOriginDist(p, errDist, ng, wi) : p;
                res.tMax = kInfinity;
                res.pdf = lightPdf;
                res.packedShadowLight = PackShadowLinkLight(kShadowLightKindInfinite, 0u);
                res.isDelta = false;
                res.valid = true;
            }
        }
        *outRes = res;
        return;
    }

    float baseDir = scene.probEnv + scene.probSunDisk + scene.probLightBvh;
    float probVol = ComputeEmissiveVolProb(scene);
    bool hasVol = (probVol > 1e-6f);
    if (hasDir && (!hasVol || uLightPick < (baseDir + scene.probDirectional))) {
        float uDir =
            Clamp((uLightPick - baseDir) / fmaxf(scene.probDirectional, 1e-6f), 0.0f, 0.999999f);
        uint32_t dirSlot =
            SampleDirectionalIndex(scene.directionalCdf, scene.directionalCount, uDir);
        uint32_t pIdx = scene.directionalIndices[dirSlot];
        float dirPmf = scene.directionalPmf[dirSlot];
        if (pIdx < scene.punctualLightCount && scene.punctualLights != nullptr &&
            IsPunctualLightVisible(scene.passRes, pIdx, neeVisMask) &&
            IsPunctualLightLinked(scene.passRes, objId, pIdx)) {
            const GpuPunctualLight pl = scene.punctualLights[pIdx];
            float lightPdf = scene.probDirectional * dirPmf;
            if ((Luminance(pl.colorIntensity) > 0.0f || pl.spdId >= 0) && lightPdf > 1e-10f) {
                Vec3f dirWi = -Normalize(pl.direction);
                res.wi = dirWi;
                res.radiance = pl.colorIntensity;
                res.shadowOrig = (errDist > 0.0f) ? OffsetRayOriginDist(p, errDist, ng, dirWi) : p;
                res.tMax = kInfinity;
                res.pdf = lightPdf;
                res.packedShadowLight = PackShadowLinkLight(kShadowLightKindPunctual, pIdx);
                res.spdId = pl.spdId;
                res.isDelta = true;
                res.valid = true;
            }
        }
        *outRes = res;
        return;
    }

    if (hasVol) {
        SampleEmissiveVolumeNEE(scene, p, errDist, ng, uLightPick, baseDir + scene.probDirectional,
                                probVol, uLightPos, rayTime, spectralMode ? heroLambda : 0.0f,
                                &res);
    }
    *outRes = res;
}

PBRT_D_NOINLINE void
SampleUnifiedLightNEEOut(const DeviceSceneView& scene, const Point3f& p, float errDist,
                         const Normal3f& ng, const Normal3f& nRef, bool hasNormal, float uLightPick,
                         const Vec2f& uLightPos, bool spectralMode, float rayTime, float heroLambda,
                         UnifiedNeeSample* outRes, uint8_t neeVisMask = kVisAll,
                         uint32_t objId = kNoLightLinkObjId) {
    bool hasBvh =
        (scene.lightNodeCount > 0u && scene.lightNodes != nullptr && scene.probLightBvh > 0.0f);
    float bvhStart = scene.probEnv + scene.probSunDisk;
    if (hasBvh && uLightPick >= bvhStart && uLightPick < (bvhStart + scene.probLightBvh)) {
        UnifiedNeeSample res{};
        float uBvh =
            Clamp((uLightPick - bvhStart) / fmaxf(scene.probLightBvh, 1e-6f), 0.0f, 0.999999f);
        LightSampleResult ls = SampleLightBVH(
            scene.lightNodes, scene.lights, scene.punctualLights, scene.lightAliasEntries,
            scene.lightAliasDescs, scene.textures, scene.textureCount, scene.lightNodeCount, p,
            errDist, ng, nRef, hasNormal, uBvh, uLightPos);
        PackLightBvhNeeSample(scene, ls, spectralMode, &res, neeVisMask, objId);
        *outRes = res;
        return;
    }
    SampleNonBvhLightNEECore(scene, p, errDist, ng, nRef, hasNormal, uLightPick, uLightPos,
                             spectralMode, rayTime, heroLambda, outRes, neeVisMask, objId);
}

PBRT_D UnifiedNeeSample SampleUnifiedLightNEE(const DeviceSceneView& scene, const Point3f& p,
                                              float errDist, const Normal3f& ng,
                                              const Normal3f& nRef, bool hasNormal,
                                              float uLightPick, const Vec2f& uLightPos,
                                              bool spectralMode, float rayTime = 0.0f,
                                              float heroLambda = 0.0f, uint8_t neeVisMask = kVisAll,
                                              uint32_t objId = kNoLightLinkObjId) {
    UnifiedNeeSample res{};
    SampleUnifiedLightNEEOut(scene, p, errDist, ng, nRef, hasNormal, uLightPick, uLightPos,
                             spectralMode, rayTime, heroLambda, &res, neeVisMask, objId);
    return res;
}

PBRT_D Vec3f ClampRadiance(const Vec3f& c, float maxLum) {
    if (maxLum <= 0.0f) return c;
    float lum = Luminance(c);
    if (lum > maxLum) {
        return c * (maxLum / lum);
    }
    return c;
}

PBRT_D float4 ClampRadiance4(float4 c, float maxComp) {
    if (maxComp <= 0.0f) return c;
    float m = MaxComponent4(c);
    if (m > maxComp) {
        return Scale4(c, maxComp / m);
    }
    return c;
}

PBRT_D uint32_t PushNeeShadowSpectral4Slot(const DeviceSceneView& scene,
                                           const ShadowRayQueue::View& shadowQ,
                                           const UnifiedNeeSample& nee, float4 beta4, float4 f4,
                                           float bsdfPdf, float geomFactor, uint32_t surfDepth,
                                           float indirectClamp, uint32_t pix, float rayTime,
                                           float heroLambda, const MediumStackRef& medRef) {
    if ((!nee.isDelta && bsdfPdf <= 1e-6f) || MaxComponent4(f4) <= 0.0f) return 0xFFFFFFFFu;
    float misW = nee.isDelta ? 1.0f : PowerHeuristic(1, nee.pdf, 1, bsdfPdf);
    float4 rad4 = ResolveNeeRadiance4(scene, nee.radiance, nee.radianceW, nee.spdId,
                                      nee.hasTexScale, heroLambda);
    float4 ld4 = Scale4(Mul4(Mul4(beta4, f4), rad4), geomFactor * misW / nee.pdf);
    if (surfDepth > 0u) ld4 = ClampRadiance4(ld4, indirectClamp);
    if (IsFinite4(ld4) && MeanActive4(ld4, heroLambda) > 0.0f) {
        uint32_t shadowPix = (surfDepth == 0u) ? (pix | kShadowFlagDirect) : pix;
        return PushShadowRaySlot(shadowQ, Ray(nee.shadowOrig, nee.wi, nee.tMax), BetaVec3(ld4),
                                 shadowPix, rayTime, heroLambda, ld4.w, medRef);
    }
    return 0xFFFFFFFFu;
}

PBRT_D void PushNeeShadowSpectral4(const DeviceSceneView& scene,
                                   const ShadowRayQueue::View& shadowQ, const UnifiedNeeSample& nee,
                                   float4 beta4, float4 f4, float bsdfPdf, float geomFactor,
                                   uint32_t surfDepth, float indirectClamp, uint32_t pix,
                                   float rayTime, float heroLambda, const MediumStackRef& medRef,
                                   const GpuPassFilmView* passFilm = nullptr,
                                   const uint32_t* pathStateArr = nullptr, uint32_t srcSlot = 0u,
                                   uint8_t scatterSym = kLpeReflectDiffuse) {
    uint32_t slot =
        PushNeeShadowSpectral4Slot(scene, shadowQ, nee, beta4, f4, bsdfPdf, geomFactor, surfDepth,
                                   indirectClamp, pix, rayTime, heroLambda, medRef);
    if (slot != 0xFFFFFFFFu &&
        (shadowQ.shadowLinkMask != nullptr || shadowQ.shadowPassTag != nullptr)) {
        StoreShadowPassSidecarsDev(shadowQ.shadowLinkMask, shadowQ.shadowPassTag, slot,
                                   scene.passRes, scene.infiniteLightCount, nee.packedShadowLight,
                                   passFilm, pathStateArr, srcSlot, scatterSym);
    }
}

PBRT_D uint32_t PushNeeShadowRgbSlot(const ShadowRayQueue::View& shadowQ,
                                     const UnifiedNeeSample& nee, const Vec3f& beta, const Vec3f& f,
                                     float bsdfPdf, float geomFactor, uint32_t surfDepth,
                                     float indirectClamp, uint32_t pix, float rayTime,
                                     float heroLambda, const MediumStackRef& medRef) {
    if ((!nee.isDelta && bsdfPdf <= 1e-6f) || Luminance(f) <= 0.0f) return 0xFFFFFFFFu;
    float misW = nee.isDelta ? 1.0f : PowerHeuristic(1, nee.pdf, 1, bsdfPdf);
    Vec3f ld = beta * f * nee.radiance * (geomFactor * misW / nee.pdf);
    if (surfDepth > 0u) ld = ClampRadiance(ld, indirectClamp);
    if (IsFinite(ld) && Luminance(ld) > 0.0f) {
        uint32_t shadowPix = (surfDepth == 0u) ? (pix | kShadowFlagDirect) : pix;
        return PushShadowRaySlot(shadowQ, Ray(nee.shadowOrig, nee.wi, nee.tMax), ld, shadowPix,
                                 rayTime, heroLambda, 0.0f, medRef);
    }
    return 0xFFFFFFFFu;
}

PBRT_D void PushNeeShadowRgb(const DeviceSceneView& scene, const ShadowRayQueue::View& shadowQ,
                             const UnifiedNeeSample& nee, const Vec3f& beta, const Vec3f& f,
                             float bsdfPdf, float geomFactor, uint32_t surfDepth,
                             float indirectClamp, uint32_t pix, float rayTime, float heroLambda,
                             const MediumStackRef& medRef,
                             const GpuPassFilmView* passFilm = nullptr,
                             const uint32_t* pathStateArr = nullptr, uint32_t srcSlot = 0u,
                             uint8_t scatterSym = kLpeReflectDiffuse) {
    uint32_t slot = PushNeeShadowRgbSlot(shadowQ, nee, beta, f, bsdfPdf, geomFactor, surfDepth,
                                         indirectClamp, pix, rayTime, heroLambda, medRef);
    if (slot != 0xFFFFFFFFu &&
        (shadowQ.shadowLinkMask != nullptr || shadowQ.shadowPassTag != nullptr)) {
        StoreShadowPassSidecarsDev(shadowQ.shadowLinkMask, shadowQ.shadowPassTag, slot,
                                   scene.passRes, scene.infiniteLightCount, nee.packedShadowLight,
                                   passFilm, pathStateArr, srcSlot, scatterSym);
    }
}

PBRT_D bool EvalScalarNeeShadowLd4(const DeviceSceneView& scene, const Vec3f& rad, float radW,
                                   int32_t spdId, bool hasTexScale, float4 beta4, float scalarW,
                                   bool applyClamp, float indirectClamp, float heroLambda,
                                   float4* outLd4) {
    if (heroLambda != 0.0f) {
        float4 rad4 = ResolveNeeRadiance4(scene, rad, radW, spdId, hasTexScale, heroLambda);
        float4 ld4 = Scale4(Mul4(beta4, rad4), scalarW);
        if (applyClamp) ld4 = ClampRadiance4(ld4, indirectClamp);
        if (!IsFinite4(ld4) || MeanActive4(ld4, heroLambda) <= 0.0f) return false;
        *outLd4 = ld4;
        return true;
    }
    Vec3f ld = BetaVec3(beta4) * rad * scalarW;
    if (applyClamp) ld = ClampRadiance(ld, indirectClamp);
    if (!IsFinite(ld) || Luminance(ld) <= 0.0f) return false;
    *outLd4 = make_float4(ld.x, ld.y, ld.z, 0.0f);
    return true;
}

PBRT_D void PushScalarNeeShadow(const DeviceSceneView& scene, const ShadowRayQueue::View& shadowQ,
                                const Ray& shadowRay, const Vec3f& rad, float radW, int32_t spdId,
                                bool hasTexScale, float4 beta4, float scalarW, bool applyClamp,
                                float indirectClamp, uint32_t shadowPix, float rayTime,
                                float heroLambda, const MediumStackRef& medRef,
                                uint32_t packedShadowLight = 0u,
                                const GpuPassFilmView* passFilm = nullptr,
                                uint32_t curPathState = 0u, uint8_t scatterSym = kLpeVolume) {
    float4 ld4{};
    if (EvalScalarNeeShadowLd4(scene, rad, radW, spdId, hasTexScale, beta4, scalarW, applyClamp,
                               indirectClamp, heroLambda, &ld4)) {
        PushShadowRay(shadowQ, shadowRay, BetaVec3(ld4), shadowPix, rayTime, heroLambda, ld4.w,
                      medRef, curPathState, scene.passRes, scene.infiniteLightCount,
                      packedShadowLight, passFilm, scatterSym);
    }
}

__device__ inline float ShadowTerminatorTerm(const Normal3f& ng, const Normal3f& ns,
                                             const Vec3f& wiWorld) {
    float cosD = Dot(ng, ns);
    if (cosD >= 0.9999f || cosD <= 1e-4f) return 1.0f;
    float cosI_ns = Dot(wiWorld, ns);
    if (cosI_ns <= 1e-5f) return 1.0f;
    float cosI_ng = Dot(wiWorld, ng);
    if (cosI_ng <= 0.0f) return 0.0f;
    float g = fminf(1.0f, cosI_ng / fmaxf(1e-6f, cosI_ns * cosD));
    if (g >= 1.0f) return 1.0f;
    return -g * g + 2.0f * g;
}

__device__ inline float4 LoadMaterialUvGrad(const MaterialEvalQueue::View& q, uint32_t i) {
    if (q.uvGrad != nullptr) return q.uvGrad[i];
    float fp = (q.coneFootprint != nullptr) ? q.coneFootprint[i] : 0.0f;
    return MakeIsoUvGrad(fp);
}

__device__ inline float ApplyToksvigVarianceToRoughness(float r, float toksvigVar) {
    float a2 = r * r;
    float a2New = fminf(1.0f, a2 * a2 + toksvigVar);
    return Clamp(sqrtf(sqrtf(a2New)), r, 1.0f);
}

__device__ inline void ApplyToksvigRoughness(float toksvigVar, GpuMaterial* mat) {
    if (toksvigVar <= 0.0f || mat == nullptr) return;
    mat->roughness = ApplyToksvigVarianceToRoughness(mat->roughness, toksvigVar);
    mat->roughnessV = ApplyToksvigVarianceToRoughness(mat->roughnessV, toksvigVar);
}

PBRT_HD uint32_t PackBounceAdvanceMeta(uint8_t nextVisMask, uint8_t lpeBounceSym,
                                       bool isNonSpecBounce) {
    return static_cast<uint32_t>(nextVisMask) | (static_cast<uint32_t>(lpeBounceSym) << 8u) |
           (isNonSpecBounce ? (1u << 16u) : 0u);
}

PBRT_D_NOINLINE bool AdvancePathBounceStateDev(uint32_t bounceCtrl, const uint32_t* pathStateArr,
                                               uint32_t i, uint32_t bounceMeta,
                                               const GpuPassFilmView* passFilm,
                                               uint32_t* nextPathStateOut) {
    uint8_t nextVisMask = static_cast<uint8_t>(bounceMeta & 0xFFu);
    uint8_t lpeBounceSym = static_cast<uint8_t>((bounceMeta >> 8u) & 0xFFu);
    bool isNonSpecBounce = (bounceMeta & (1u << 16u)) != 0u;
    uint32_t curPs = (pathStateArr != nullptr) ? pathStateArr[i] : 0u;
    uint32_t nextPs = curPs;
    if (!TryAdvancePathBounceState(bounceCtrl, curPs, nextVisMask, isNonSpecBounce, &nextPs)) {
        return false;
    }
    if (passFilm != nullptr && (passFilm->passAovFlags & kPassAovLpe) != 0u &&
        passFilm->lpeDfa != nullptr) {
        uint8_t nextLpe = StepLpeDfa(passFilm->lpeDfa, UnpackLpeState(curPs), lpeBounceSym);
        nextPs = WithLpeState(nextPs, nextLpe);
    }
    if (nextPathStateOut != nullptr) {
        *nextPathStateOut = nextPs;
    }
    return true;
}

__device__ inline void ApplyPathRegularization(GpuMaterial* mat, uint32_t bounceCtrl,
                                               uint32_t curPathState) {
    if (mat == nullptr) return;
    ApplyPathRegularizationRoughness(&mat->roughness, &mat->roughnessV, &mat->clearcoatRoughness,
                                     mat->clearcoat, bounceCtrl, curPathState);
}

PBRT_D_NOINLINE float ApplySurfaceNormalAndBumpView(TexLookupView tv, const GpuMaterial& mat,
                                                    const GpuMaterialExt* matExt,
                                                    uint32_t matIdFlags, const Vec2f& uv,
                                                    float4 uvGrad, const Normal3f& ng,
                                                    uint32_t dpduOct, Normal3f* nsOut) {
    if (tv.textureCount == 0u) return 0.0f;
    float toksvigVar = 0.0f;
    Normal3f ns = *nsOut;
    Vec3f dpdu = ((matIdFlags & kMatFlagHasTangent) != 0u) ? DecodeOctUnit(dpduOct) : Vec3f(0.0f);
    float bitangentSign = ((matIdFlags & kMatFlagBitangentSignNeg) != 0u) ? -1.0f : 1.0f;
    if (mat.normalTexId >= 0 && static_cast<uint32_t>(mat.normalTexId) < tv.textureCount) {
        Frame nFrame = Frame::FromZAndTangent(ns, dpdu);
        float4 nTex = SampleTexGradViewDev(tv, mat.normalTexId, uv.x, uv.y, uvGrad);
        uint32_t texMetaFlags = LookupTexMetaFlagsViewDev(tv, mat.normalTexId);
        bool signedNorm = (texMetaFlags & kTexMetaFlagSignedNormal) != 0u;
        Vec3f nTS = DecodeTangentNormalTexel(nTex, (mat.flags & kMatFlagNormalTwoChannel) != 0u,
                                             signedNorm, mat.normalScale);
        Normal3f nsMapped = Normal3f(
            Normalize(nFrame.x * nTS.x + (nFrame.y * bitangentSign) * nTS.y + nFrame.z * nTS.z));
        if (Dot(nsMapped, ng) * Dot(ns, ng) > 0.0f) {
            ns = nsMapped;
        }
        if (tv.texExtRes != nullptr && tv.texExtRes->hasToksvig != 0u &&
            (texMetaFlags & kTexMetaFlagToksvig) != 0u) {
            float avgLen = Clamp(nTex.w, 0.05f, 1.0f);
            if (avgLen < 0.9999f) {
                toksvigVar = fminf(2.0f, 2.0f * (1.0f - avgLen) / fmaxf(avgLen, 0.05f));
            }
        }
    }
    if (matExt != nullptr && mat.clearcoat > 0.0f && matExt->coatNormalTexId >= 0 &&
        static_cast<uint32_t>(matExt->coatNormalTexId) < tv.textureCount) {
        Frame nFrame = Frame::FromZAndTangent(ns, dpdu);
        float4 cTex = SampleTexGradViewDev(tv, matExt->coatNormalTexId, uv.x, uv.y, uvGrad);
        uint32_t coatMetaFlags = LookupTexMetaFlagsViewDev(tv, matExt->coatNormalTexId);
        bool signedCoat = (coatMetaFlags & kTexMetaFlagSignedNormal) != 0u;
        Vec3f nTS = DecodeTangentNormalTexel(cTex, (mat.flags & kMatFlagNormalTwoChannel) != 0u,
                                             signedCoat, matExt->coatNormalScale);
        Normal3f nsCoat = Normal3f(
            Normalize(nFrame.x * nTS.x + (nFrame.y * bitangentSign) * nTS.y + nFrame.z * nTS.z));
        if (Dot(nsCoat, ng) * Dot(ns, ng) > 0.0f) {
            ns = Normalize(Lerp(Clamp(mat.clearcoat, 0.0f, 1.0f) * 0.5f, ns, nsCoat));
        }
    }
    if (mat.bumpTexId >= 0 && static_cast<uint32_t>(mat.bumpTexId) < tv.textureCount) {
        Frame bumpFrame = Frame::FromZAndTangent(ns, dpdu);
        float texDim =
            (tv.textureDims != nullptr) ? fmaxf(1.0f, tv.textureDims[mat.bumpTexId]) : 512.0f;
        float bumpEps = 1.0f / texDim;
        float scale = (mat.normalScale > 0.0f) ? mat.normalScale : 1.0f;
        float h0 = SampleTexGradViewDev(tv, mat.bumpTexId, uv.x, uv.y, uvGrad).x;
        float hU = SampleTexGradViewDev(tv, mat.bumpTexId, uv.x + bumpEps, uv.y, uvGrad).x;
        float hV = SampleTexGradViewDev(tv, mat.bumpTexId, uv.x, uv.y + bumpEps, uvGrad).x;
        float dHdU = Clamp((hU - h0) * scale / bumpEps, -8.0f, 8.0f);
        float dHdV = Clamp((hV - h0) * scale / bumpEps, -8.0f, 8.0f);
        Normal3f nsBumped =
            Normalize(ns - Normal3f(dHdU * bumpFrame.x + (dHdV * bitangentSign) * bumpFrame.y));
        if (Dot(nsBumped, ng) * Dot(ns, ng) > 0.0f) {
            ns = nsBumped;
        }
    }
    *nsOut = ns;
    return toksvigVar;
}

__device__ __forceinline__ float
ApplySurfaceNormalAndBump(const DeviceSceneView& scene, const GpuMaterial& mat,
                          const GpuMaterialExt* matExt, uint32_t matIdFlags, const Vec2f& uv,
                          float4 uvGrad, const Normal3f& ng, uint32_t dpduOct, Normal3f* nsOut) {
    return ApplySurfaceNormalAndBumpView(MakeTexLookupView(scene), mat, matExt, matIdFlags, uv,
                                         uvGrad, ng, dpduOct, nsOut);
}

PBRT_D void ApplyRoughMetalTextureView(TexLookupView tv, const Vec2f& uv, float4 uvGrad,
                                       GpuMaterial* mat, bool isMatteCategory = false,
                                       bool applyMetallic = true) {
    if (mat->roughMetalTexId < 0 ||
        static_cast<uint32_t>(mat->roughMetalTexId) >= tv.textureCount) {
        return;
    }
    float4 rm = SampleTexGradViewDev(tv, mat->roughMetalTexId, uv.x, uv.y, uvGrad);
    if (isMatteCategory) {
        mat->roughness = Clamp(mat->roughness * rm.y, 0.0f, 1.0f);
        mat->roughnessV = mat->roughness;
    } else if ((mat->flags & kMatFlagAnisoRoughTex) != 0u) {
        mat->roughness = fmaxf(0.02f, mat->roughness * rm.y);
        mat->roughnessV = fmaxf(0.02f, mat->roughnessV * rm.x);
    } else {
        mat->roughness = fmaxf(0.02f, mat->roughness * rm.y);
        mat->roughnessV = fmaxf(0.02f, mat->roughnessV * rm.y);
        if (applyMetallic) {
            mat->metallic = Clamp(mat->metallic * rm.z, 0.0f, 1.0f);
        }
    }
}

PBRT_D_NOINLINE void ApplyMaterialExtTexturesView(TexLookupView tv, const GpuMaterialExt* matExt,
                                                  const Vec2f& uv, float4 uvGrad,
                                                  const Normal3f& ns, GpuMaterial* matOut,
                                                  uint32_t* dpduOctOut,
                                                  GpuMaterialExt* extOut = nullptr) {
    if (tv.textureCount == 0u || matExt == nullptr) return;
    if (matExt->coatTexId >= 0 && static_cast<uint32_t>(matExt->coatTexId) < tv.textureCount) {
        float4 t = SampleTexGradViewDev(tv, matExt->coatTexId, uv.x, uv.y, uvGrad);
        matOut->clearcoat = Clamp(matOut->clearcoat * t.x, 0.0f, 1.0f);
    }
    if (matExt->sheenColorTexId >= 0 &&
        static_cast<uint32_t>(matExt->sheenColorTexId) < tv.textureCount) {
        float4 t = SampleTexGradViewDev(tv, matExt->sheenColorTexId, uv.x, uv.y, uvGrad);
        matOut->sheenColor *= Vec3f(t.x, t.y, t.z);
    }
    if (matExt->iridescenceTexId >= 0 &&
        static_cast<uint32_t>(matExt->iridescenceTexId) < tv.textureCount) {
        float4 t = SampleTexGradViewDev(tv, matExt->iridescenceTexId, uv.x, uv.y, uvGrad);
        matOut->iridescence = Clamp(matOut->iridescence * t.x, 0.0f, 1.0f);
    }
    if (matExt->transmissionTexId >= 0 &&
        static_cast<uint32_t>(matExt->transmissionTexId) < tv.textureCount) {
        float trTex = SampleTexGradViewDev(tv, matExt->transmissionTexId, uv.x, uv.y, uvGrad).x;
        if (static_cast<MaterialType>(matOut->type) == MaterialType::kPrincipled) {
            if (extOut != nullptr) {
                extOut->transmissionWeight = Clamp(extOut->transmissionWeight * trTex, 0.0f, 1.0f);
            }
        } else {
            matOut->albedo *= trTex;
        }
    }
    if (matExt->coatRoughTexId >= 0 &&
        static_cast<uint32_t>(matExt->coatRoughTexId) < tv.textureCount) {
        float4 t = SampleTexGradViewDev(tv, matExt->coatRoughTexId, uv.x, uv.y, uvGrad);
        matOut->clearcoatRoughness = Clamp(matOut->clearcoatRoughness * t.y, 0.01f, 1.0f);
    }
    if (matExt->sheenRoughTexId >= 0 &&
        static_cast<uint32_t>(matExt->sheenRoughTexId) < tv.textureCount) {
        float4 t = SampleTexGradViewDev(tv, matExt->sheenRoughTexId, uv.x, uv.y, uvGrad);
        matOut->sheenRoughness = Clamp(matOut->sheenRoughness * t.w, 0.01f, 1.0f);
    }
    if (matExt->thicknessTexId >= 0 &&
        static_cast<uint32_t>(matExt->thicknessTexId) < tv.textureCount) {
        float4 t = SampleTexGradViewDev(tv, matExt->thicknessTexId, uv.x, uv.y, uvGrad);
        float thickScale = fmaxf(0.0f, t.y);
        matOut->layerThickness *= thickScale;
        matOut->attenuationSigma *= thickScale;
    }
    if (matExt->iridescenceThickTexId >= 0 &&
        static_cast<uint32_t>(matExt->iridescenceThickTexId) < tv.textureCount) {
        float4 t = SampleTexGradViewDev(tv, matExt->iridescenceThickTexId, uv.x, uv.y, uvGrad);
        matOut->iridescenceThicknessNm =
            fmaxf(0.0f, Lerp(Clamp(t.y, 0.0f, 1.0f), matExt->iridescenceThicknessMinNm,
                             matOut->iridescenceThicknessNm));
    }
    if (matExt->roughnessUTexId >= 0 &&
        static_cast<uint32_t>(matExt->roughnessUTexId) < tv.textureCount) {
        float4 t = SampleTexGradViewDev(tv, matExt->roughnessUTexId, uv.x, uv.y, uvGrad);
        matOut->roughness = fmaxf(0.02f, matOut->roughness * t.y);
    }
    if (matExt->roughnessVTexId >= 0 &&
        static_cast<uint32_t>(matExt->roughnessVTexId) < tv.textureCount) {
        float4 t = SampleTexGradViewDev(tv, matExt->roughnessVTexId, uv.x, uv.y, uvGrad);
        matOut->roughnessV = fmaxf(0.02f, matOut->roughnessV * t.y);
    }
    bool hasAnisoTex = (matExt->anisotropyTexId >= 0 &&
                        static_cast<uint32_t>(matExt->anisotropyTexId) < tv.textureCount);
    if (hasAnisoTex || (matExt->anisotropyRotation != 0.0f && dpduOctOut != nullptr)) {
        Vec2f dir(1.0f, 0.0f);
        bool hasDir = (matExt->anisotropyRotation != 0.0f);
        if (hasAnisoTex) {
            float4 t = SampleTexGradViewDev(tv, matExt->anisotropyTexId, uv.x, uv.y, uvGrad);
            Vec2f tDir(t.x * 2.0f - 1.0f, t.y * 2.0f - 1.0f);
            float len = sqrtf(tDir.x * tDir.x + tDir.y * tDir.y);
            if (len > 1e-5f) {
                dir = Vec2f(tDir.x / len, tDir.y / len);
                hasDir = true;
            }
            float b = Clamp(t.z, 0.0f, 1.0f);
            float rU2 = matOut->roughness * matOut->roughness;
            float rV2 = matOut->roughnessV * matOut->roughnessV;
            matOut->roughness = Clamp(sqrtf(fmaxf(0.0f, Lerp(b * b, rV2, rU2))), 0.02f, 1.0f);
        }
        if (hasDir && dpduOctOut != nullptr) {
            if (matExt->anisotropyRotation != 0.0f) {
                float c = cosf(matExt->anisotropyRotation);
                float s = sinf(matExt->anisotropyRotation);
                dir = Vec2f(dir.x * c - dir.y * s, dir.x * s + dir.y * c);
            }
            Frame tf = Frame::FromZAndTangent(ns, DecodeOctUnit(*dpduOctOut));
            *dpduOctOut = EncodeOctUnit(Normalize(dir.x * tf.x + dir.y * tf.y));
        }
    }
    if (matExt->sssMfpTexId >= 0 && static_cast<uint32_t>(matExt->sssMfpTexId) < tv.textureCount) {
        float4 t = SampleTexGradViewDev(tv, matExt->sssMfpTexId, uv.x, uv.y, uvGrad);
        matOut->sssMeanFreePath *= Vec3f(fmaxf(1e-3f, t.x), fmaxf(1e-3f, t.y), fmaxf(1e-3f, t.z));
    }
    if (matExt->occlusionTexId >= 0 &&
        static_cast<uint32_t>(matExt->occlusionTexId) < tv.textureCount) {
        float4 t = SampleTexGradViewDev(tv, matExt->occlusionTexId, uv.x, uv.y, uvGrad);
        matOut->albedo *=
            Lerp(Clamp(matExt->occlusionStrength, 0.0f, 1.0f), 1.0f, Clamp(t.x, 0.0f, 1.0f));
    }
    if (matExt->specularFactorTexId >= 0 &&
        static_cast<uint32_t>(matExt->specularFactorTexId) < tv.textureCount) {
        float4 t = SampleTexGradViewDev(tv, matExt->specularFactorTexId, uv.x, uv.y, uvGrad);
        matOut->specularFactor = Clamp(matOut->specularFactor * t.w, 0.0f, 1.0f);
    }
    if (extOut != nullptr) {
        if (matExt->diffuseTransmissionTexId >= 0 &&
            static_cast<uint32_t>(matExt->diffuseTransmissionTexId) < tv.textureCount) {
            float4 t =
                SampleTexGradViewDev(tv, matExt->diffuseTransmissionTexId, uv.x, uv.y, uvGrad);
            extOut->diffuseTransmissionWeight =
                Clamp(extOut->diffuseTransmissionWeight * t.w, 0.0f, 1.0f);
        }
        if (matExt->diffuseTransmissionColorTexId >= 0 &&
            static_cast<uint32_t>(matExt->diffuseTransmissionColorTexId) < tv.textureCount) {
            float4 t =
                SampleTexGradViewDev(tv, matExt->diffuseTransmissionColorTexId, uv.x, uv.y, uvGrad);
            extOut->diffuseTransmissionColor *= Vec3f(t.x, t.y, t.z);
        }
    }
}

__device__ __forceinline__ void
ApplyMaterialExtTextures(const DeviceSceneView& scene, const GpuMaterialExt* matExt,
                         const Vec2f& uv, float4 uvGrad, const Normal3f& ns, GpuMaterial* matOut,
                         uint32_t* dpduOctOut, GpuMaterialExt* extOut = nullptr) {
    ApplyMaterialExtTexturesView(MakeTexLookupView(scene), matExt, uv, uvGrad, ns, matOut,
                                 dpduOctOut, extOut);
}

PBRT_D void AccumulatePrimaryMaterialAov(const FilmBuffer::View& film, uint32_t pix,
                                         const Vec3f& rawAlbedo, const Normal3f& ns,
                                         const Vec3f& wo, float roughness, float metallic) {
    Vec3f alb = ClampVec(rawAlbedo, 0.0f, 1.0f);
    Normal3f nVis = FaceForward(ns, wo);
    film.albedoR[pix] += alb.x;
    film.albedoG[pix] += alb.y;
    film.albedoB[pix] += alb.z;
    film.normalX[pix] += nVis.x;
    film.normalY[pix] += nVis.y;
    film.normalZ[pix] += nVis.z;
    if (film.roughAccum != nullptr) film.roughAccum[pix] += roughness;
    if (film.metalAccum != nullptr) film.metalAccum[pix] += metallic;
}

__device__ inline void ApplyVertexColorModulation(const uint32_t* vcolPacked, uint32_t i,
                                                  GpuMaterial* mat, bool isTranslucent) {
    if (vcolPacked == nullptr) return;
    uint32_t vp = vcolPacked[i];
    if (vp == 0xFFFFFFFFu) return;
    Vec3f vc(static_cast<float>(vp & 0xFFu) * (1.0f / 255.0f),
             static_cast<float>((vp >> 8u) & 0xFFu) * (1.0f / 255.0f),
             static_cast<float>((vp >> 16u) & 0xFFu) * (1.0f / 255.0f));
    mat->albedo *= vc;
    if (isTranslucent) mat->k *= vc;
}

template <BsdfCategoryMode kMode, bool kApplyExtAndToksvig = true>
__device__ __forceinline__ void
ApplySurfaceTexturesDev(const DeviceSceneView& scene, uint32_t matIdFlags, const Vec2f& uv,
                        float4 uvGrad, const Normal3f& ng, const GpuMaterialExt* matExtPtr,
                        GpuMaterial* mat, Normal3f* ns, uint32_t* dpduOct,
                        GpuMaterialExt* extOut = nullptr) {
    if (scene.textureCount == 0u) return;
    float toksvigVar = 0.0f;
    bool hasBump = (mat->normalTexId >= 0 || mat->bumpTexId >= 0);
    if constexpr (kApplyExtAndToksvig) {
        hasBump = hasBump || (matExtPtr != nullptr && matExtPtr->coatNormalTexId >= 0);
    }
    if (hasBump) {
        toksvigVar = ApplySurfaceNormalAndBump(scene, *mat, matExtPtr, matIdFlags, uv, uvGrad, ng,
                                               (dpduOct != nullptr) ? *dpduOct : 0u, ns);
    }

    if (mat->albedoTexId >= 0 && static_cast<uint32_t>(mat->albedoTexId) < scene.textureCount) {
        float4 texel = SampleTexGradDev(scene, mat->albedoTexId, uv.x, uv.y, uvGrad);
        Vec3f texCol(texel.x, texel.y, texel.z);
        mat->albedo *= texCol;
        if constexpr (kMode == BsdfCategoryMode::kMatte || kMode == BsdfCategoryMode::kSpecial ||
                      kMode == BsdfCategoryMode::kDynamic) {
            if (static_cast<MaterialType>(mat->type) == MaterialType::kTranslucent) {
                mat->k *= texCol;
            }
        }
    }

    bool isMatteRough = false;
    if constexpr (kMode == BsdfCategoryMode::kMatte) {
        isMatteRough = true;
    } else if constexpr (kMode == BsdfCategoryMode::kDynamic) {
        isMatteRough = (static_cast<MaterialCategory>(mat->category) == MaterialCategory::kMatte);
    }
    ApplyRoughMetalTextureView(MakeTexLookupView(scene), uv, uvGrad, mat, isMatteRough);

    if constexpr (kMode != BsdfCategoryMode::kMatte) {
        if (mat->specularTexId >= 0 &&
            static_cast<uint32_t>(mat->specularTexId) < scene.textureCount) {
            float4 texel = SampleTexGradDev(scene, mat->specularTexId, uv.x, uv.y, uvGrad);
            Vec3f specCol(texel.x, texel.y, texel.z);
            mat->specular *= specCol;
            if constexpr (kMode == BsdfCategoryMode::kGlassMirror ||
                          kMode == BsdfCategoryMode::kDynamic) {
                if (static_cast<MaterialType>(mat->type) == MaterialType::kMirror) {
                    mat->albedo *= specCol;
                }
            }
        }
    }

    if constexpr (kApplyExtAndToksvig) {
        if (matExtPtr != nullptr) {
            bool hasTangent = (matIdFlags & kMatFlagHasTangent) != 0u;
            ApplyMaterialExtTextures(scene, matExtPtr, uv, uvGrad, *ns, mat,
                                     hasTangent ? dpduOct : nullptr, extOut);
        }
        if (toksvigVar > 0.0f) {
            ApplyToksvigRoughness(toksvigVar, mat);
        }
    }
}

template <BsdfCategoryMode kMode>
__device__ __forceinline__ Vec3f EvalMaterialTexturesAndProc(
    const DeviceSceneView& scene, const MaterialEvalQueue::View& q, uint32_t i, uint32_t matId,
    uint32_t matIdFlags, const Vec2f& uv, const Normal3f& ng, GpuMaterial* mat, Normal3f* ns,
    uint32_t* dpduOct, GpuMaterialExt* extOut = nullptr) {
    if (scene.textureCount > 0u) {
        const GpuMaterialExt* matExtPtr =
            LookupMaterialExtPtr(scene.materialExt, mat->flags, matId);
        ApplySurfaceTexturesDev<kMode>(scene, matIdFlags, uv, LoadMaterialUvGrad(q, i), ng,
                                       matExtPtr, mat, ns, dpduOct, extOut);
    }
    Vec3f procEmit(-1.0f, -1.0f, -1.0f);
    if (q.procResolved != nullptr && (mat->flags & kMatFlagProcedural) != 0u) {
        const GpuResolvedProcMat rp = q.procResolved[i];
        ApplyResolvedProcMatDev(rp, mat, &procEmit);
        if constexpr (kMode == BsdfCategoryMode::kGlassMirror ||
                      kMode == BsdfCategoryMode::kSpecial || kMode == BsdfCategoryMode::kDynamic) {
            if (static_cast<MaterialType>(mat->type) == MaterialType::kMirror &&
                (rp.channelMask & (1u << 0u)) != 0u) {
                mat->specular = (rp.albedoReplace != 0u) ? rp.albedo : (mat->specular * rp.albedo);
            }
        }
    }
    bool isTranslucent = false;
    if constexpr (kMode == BsdfCategoryMode::kMatte || kMode == BsdfCategoryMode::kSpecial ||
                  kMode == BsdfCategoryMode::kDynamic) {
        isTranslucent = (static_cast<MaterialType>(mat->type) == MaterialType::kTranslucent);
    }
    ApplyVertexColorModulation(q.vcolPacked, i, mat, isTranslucent);
    return procEmit;
}

template <typename LoadGradFn, typename NextU01Fn>
__device__ __forceinline__ uint32_t ResolveMixMaterialIdDev(const DeviceSceneView& scene,
                                                            uint32_t matId, const Vec2f& uv,
                                                            LoadGradFn&& loadGrad,
                                                            NextU01Fn&& nextU01) {
    for (int mixDepth = 0; mixDepth < 4 && static_cast<MaterialType>(scene.materials[matId].type) ==
                                               MaterialType::kMix;
         ++mixDepth) {
        if (scene.materialExt == nullptr) break;
        const GpuMaterialExt& mixExt = scene.materialExt[matId];
        float wMix = Clamp(mixExt.mixAmount, 0.0f, 1.0f);
        if (mixExt.mixAmountTexId >= 0 &&
            static_cast<uint32_t>(mixExt.mixAmountTexId) < scene.textureCount) {
            float4 mixGrad = loadGrad();
            wMix =
                Clamp(wMix * SampleTexGradDev(scene, mixExt.mixAmountTexId, uv.x, uv.y, mixGrad).x,
                      0.0f, 1.0f);
        }
        matId =
            (nextU01(static_cast<uint32_t>(mixDepth)) < wMix) ? mixExt.mixMatId1 : mixExt.mixMatId0;
    }
    return matId;
}

__device__ __forceinline__ uint32_t ResolveMixMaterialIdQmcDev(
    const DeviceSceneView& scene, const MaterialEvalQueue::View& q, uint32_t i, uint32_t matId,
    uint32_t sampleKey, QmcBounceDims qmc, uint32_t seed, uint32_t samplerCfg) {
    return ResolveMixMaterialIdDev(
        scene, matId, Vec2f(q.uvX[i], q.uvY[i]), [&]() { return LoadMaterialUvGrad(q, i); },
        [&](uint32_t mixDepth) {
            return SampleQmc1D(sampleKey, qmc.MixChoice(mixDepth), seed, samplerCfg);
        });
}

PBRT_D_NOINLINE void ResolveLayeredBottomMaterialView(
    TexLookupView tv, const GpuMaterial* materials, const GpuMaterialExt* materialExt,
    const GpuMaterial* topMat, Vec2f uv, float4 uvGrad, Normal3f ns, uint32_t* botIdOut,
    GpuMaterial* botMatOut, GpuMaterialExt* botExtOut, bool* botHasExtOut) {
    uint32_t botId = (materials != nullptr && topMat->layerBottomMatId != 0xFFFFFFFFu)
                         ? topMat->layerBottomMatId
                         : 0xFFFFFFFFu;
    *botMatOut = (botId != 0xFFFFFFFFu) ? materials[botId] : MakeMatteMaterial(topMat->albedo);
    const GpuMaterialExt* bExtPtr = (botId != 0xFFFFFFFFu)
                                        ? LookupMaterialExtPtr(materialExt, botMatOut->flags, botId)
                                        : nullptr;
    if (bExtPtr != nullptr) {
        *botExtOut = *bExtPtr;
    }
    if (tv.textureCount > 0u) {
        if (botMatOut->albedoTexId >= 0 &&
            static_cast<uint32_t>(botMatOut->albedoTexId) < tv.textureCount) {
            float4 t = SampleTexGradViewDev(tv, botMatOut->albedoTexId, uv.x, uv.y, uvGrad);
            botMatOut->albedo *= Vec3f(t.x, t.y, t.z);
            if (static_cast<MaterialType>(botMatOut->type) == MaterialType::kTranslucent) {
                botMatOut->k *= Vec3f(t.x, t.y, t.z);
            }
        }
        if (botMatOut->specularTexId >= 0 &&
            static_cast<uint32_t>(botMatOut->specularTexId) < tv.textureCount) {
            float4 t = SampleTexGradViewDev(tv, botMatOut->specularTexId, uv.x, uv.y, uvGrad);
            botMatOut->specular *= Vec3f(t.x, t.y, t.z);
        }
        ApplyRoughMetalTextureView(tv, uv, uvGrad, botMatOut);
        if (bExtPtr != nullptr) {
            ApplyMaterialExtTexturesView(tv, bExtPtr, uv, uvGrad, ns, botMatOut, nullptr,
                                         botExtOut);
        }
    }
    *botIdOut = botId;
    *botHasExtOut = (bExtPtr != nullptr);
}

PBRT_D_NOINLINE void ResolveLayeredTopTexturesView(TexLookupView tv, const GpuMaterial* materials,
                                                   const GpuMaterialExt* materialExt,
                                                   uint32_t matId, uint32_t matIdFlags, Vec2f uv,
                                                   float4 uvGrad, Normal3f ng, GpuMaterial* matOut,
                                                   Normal3f* nsInOut, uint32_t* dpduOctInOut) {
    *matOut = materials[matId];
    const GpuMaterialExt* matExtPtr = LookupMaterialExtPtr(materialExt, matOut->flags, matId);
    bool hasTangent = (matIdFlags & kMatFlagHasTangent) != 0u;
    if (tv.textureCount > 0u) {
        float toksvigVar = 0.0f;
        if (matOut->normalTexId >= 0 || matOut->bumpTexId >= 0 ||
            (matExtPtr != nullptr && matExtPtr->coatNormalTexId >= 0)) {
            toksvigVar = ApplySurfaceNormalAndBumpView(tv, *matOut, matExtPtr, matIdFlags, uv,
                                                       uvGrad, ng, *dpduOctInOut, nsInOut);
        }
        ApplyRoughMetalTextureView(tv, uv, uvGrad, matOut, false, false);
        if (matExtPtr != nullptr) {
            ApplyMaterialExtTexturesView(tv, matExtPtr, uv, uvGrad, *nsInOut, matOut,
                                         hasTangent ? dpduOctInOut : nullptr, nullptr);
        }
        if (toksvigVar > 0.0f) {
            ApplyToksvigRoughness(toksvigVar, matOut);
        }
    }
}

struct FilmEmitView {
    float* accumR = nullptr;
    float* accumG = nullptr;
    float* accumB = nullptr;
    float* directR = nullptr;
    float* directG = nullptr;
    float* directB = nullptr;
    const float* curFilterWeight = nullptr;
    const GpuPassFilmView* passFilm = nullptr;
    uint8_t curLpeState = 0u;
};

PBRT_D_NOINLINE void EmitEvaluatedColorRadiance(const DeviceSceneView& scene, const Vec3f& emitCol,
                                                Vec3f beta, float betaW, float heroLambda,
                                                uint32_t depth, uint32_t pix, FilmEmitView film) {
    if (Luminance(emitCol) <= 0.0f) return;
    Vec3f c(0.0f);
    if (heroLambda != 0.0f) {
        float4 le4 = EvalRgbOrSpd4(scene, emitCol, -1, heroLambda);
        float4 contrib4 = Mul4(MakeBeta4(beta, betaW), le4);
        c = SpectralToLinearRGB4(contrib4, heroLambda);
    } else {
        c = beta * emitCol;
    }
    float fw = (film.curFilterWeight != nullptr) ? film.curFilterWeight[pix] : 1.0f;
    AddFilmRadiancePtrs(fw, film.accumR, film.accumG, film.accumB, film.directR, film.directG,
                        film.directB, pix, c, depth == 0u);
    if (film.passFilm != nullptr &&
        (film.passFilm->passAovFlags & (kPassAovLightGroups | kPassAovLpe)) != 0u) {
        DepositPassRadianceFromPathDev(film.passFilm, fw, pix, c, film.curLpeState, kLpeLightArea,
                                       0u);
    }
}

__device__ inline FilmEmitView MakeFilmEmitView(const FilmBuffer::View& film,
                                                uint32_t curPathState) {
    return FilmEmitView{film.accumR,          film.accumG,   film.accumB,
                        film.directR,         film.directG,  film.directB,
                        film.curFilterWeight, film.passFilm, UnpackLpeState(curPathState)};
}

PBRT_D Vec3f ComputeSurfaceEmissionColorViewDev(TexLookupView tv, const GpuMaterial& mat,
                                                const GpuMaterialExt* matExtPtr,
                                                const Vec3f& procEmit, const Vec2f& uv,
                                                float4 uvGrad) {
    Vec3f emitCol(0.0f);
    if (procEmit.x >= 0.0f) {
        if (matExtPtr != nullptr) {
            float sc = matExtPtr->emissionScale;
            emitCol = (Luminance(matExtPtr->emissionColor) > 0.0f)
                          ? (matExtPtr->emissionColor * procEmit * sc)
                          : (procEmit * sc);
        } else {
            emitCol = procEmit;
        }
    } else if (matExtPtr != nullptr) {
        emitCol = matExtPtr->emissionColor * matExtPtr->emissionScale;
    }
    if (mat.emissiveTexId >= 0 && static_cast<uint32_t>(mat.emissiveTexId) < tv.textureCount) {
        float4 t = SampleTexGradViewDev(tv, mat.emissiveTexId, uv.x, uv.y, uvGrad);
        emitCol *= Vec3f(t.x, t.y, t.z);
    }
    return emitCol;
}

PBRT_D Vec3f ComputeSurfaceEmissionColorDev(const DeviceSceneView& scene, const GpuMaterial& mat,
                                            const GpuMaterialExt* matExtPtr, const Vec3f& procEmit,
                                            const Vec2f& uv, float4 uvGrad) {
    return ComputeSurfaceEmissionColorViewDev(MakeTexLookupView(scene), mat, matExtPtr, procEmit,
                                              uv, uvGrad);
}

__device__ inline void EmitEvaluatedColorRadiance(const DeviceSceneView& scene,
                                                  const Vec3f& emitCol, Vec3f beta, float betaW,
                                                  float heroLambda, uint32_t depth, uint32_t pix,
                                                  const FilmBuffer::View& film,
                                                  uint32_t curPathState = 0u) {
    EmitEvaluatedColorRadiance(scene, emitCol, beta, betaW, heroLambda, depth, pix,
                               MakeFilmEmitView(film, curPathState));
}

__device__ inline float ResolveIncidentEtaFast(uint32_t topDielectricMatId,
                                               const GpuMaterial* materials) {
    return ResolveIncidentEtaFromTopMatId(topDielectricMatId, materials);
}

PBRT_D void PushPassThroughClosureRay(const RayQueue::View& nextRays, const ClosureQueue::View& q,
                                      uint32_t i, const Point3f& p, float errDist,
                                      const Normal3f& ng, const Normal3f& ns, const Vec3f& wo,
                                      const Vec3f& beta, float betaW, float heroLambda,
                                      uint32_t pix, uint32_t hitFlags, uint32_t depthState,
                                      uint32_t passThrough, uint32_t surfDepth, int maxDepth,
                                      const MediumStack& nextStack) {
    if (passThrough >= kMaxInterfacePassThrough || static_cast<int>(surfDepth) >= maxDepth) {
        return;
    }
    Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, -wo);
    uint32_t ifaceFlags =
        kPixelFlagSpecular |
        (((hitFlags & kClosureHitFlagPrimaryAov) != 0u) ? kPixelFlagPrimaryAov : 0u);
    float coneW = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
    float coneS = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
    float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
    uint32_t curPathState = (q.pathState != nullptr) ? q.pathState[i] : 0u;
    uint32_t prevObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
    uint32_t dstIdx =
        PushNextRay(nextRays, Ray(nextOrig, -wo, kInfinity), beta, ns, 1.0f, pix, ifaceFlags,
                    nextStack, IncrementPassThroughCount(depthState), coneW, coneS, rayTime,
                    heroLambda, betaW, curPathState, prevObjId);
    if (nextRays.rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
        CopyRayDiffSlotDev(nextRays.rayDiff, dstIdx, q.rayDiff, i);
    }
}

PBRT_D bool ResolveClosureDielectricInterface(
    const DeviceSceneView& scene, const ClosureQueue::View& q, uint32_t i,
    const RayQueue::View& nextRays, uint32_t sourceMatId, uint32_t cFlags, uint16_t glassLobeFlags,
    float glassLobeEta, uint32_t hitFlags, uint32_t pix, const Point3f& p, float errDist,
    const Normal3f& ng, Normal3f* nsInOut, const Vec3f& wo, const Vec3f& beta, float betaW,
    float heroLambda, uint32_t depthState, uint32_t passThrough, uint32_t surfDepth, int maxDepth,
    uint32_t topMedMatId, bool* enteringGlassOut, float* etaIOverOut, float* etaTOverOut,
    uint32_t* etaIMatIdOut, uint32_t* etaTMatIdOut) {
    if (Dot(ng, *nsInOut) < 0.0f) *nsInOut = -*nsInOut;
    bool entering = (Dot(ng, wo) > 0.0f);
    *enteringGlassOut = entering;
    uint32_t matId = sourceMatId;
    bool thinWalled =
        ((cFlags & kClosureFlagThinWalled) != 0u) || ((glassLobeFlags & kLobeFlagThinWalled) != 0u);
    *etaIMatIdOut = topMedMatId;
    *etaTMatIdOut = matId;
    if (!thinWalled) {
        MediumStack curSt = LoadMediumStack(q.medStackIds, q.medStackMeta, q.capacity, i);
        bool dummyDispersive = false;
        DielectricInterfaceInfo di =
            (heroLambda != 0.0f)
                ? ResolveDielectricInterfaceSpectral(
                      curSt, matId, entering, scene.materials, scene.spectralCurves,
                      scene.spectralCurveCount, scene.spdSamples, scene.materialSpectral,
                      scene.materialSpectralCount, fabsf(heroLambda), &dummyDispersive, scene.media)
                : ResolveDielectricInterface(curSt, matId, entering, scene.materials, scene.media);
        if (di.isFalseInterface) {
            PushPassThroughClosureRay(nextRays, q, i, p, errDist, ng, *nsInOut, wo, beta, betaW,
                                      heroLambda, pix, hitFlags, depthState, passThrough, surfDepth,
                                      maxDepth, di.transmittedStack);
            return false;
        }
        *etaIOverOut = di.etaI;
        *etaTOverOut = di.etaT;
        *etaIMatIdOut = di.etaIMatId;
        *etaTMatIdOut = di.etaTMatId;
    } else if (heroLambda != 0.0f) {
        const GpuMaterial& matRef = scene.materials[matId];
        float eLam = EvalDielectricEtaAtLambda(
            matRef, scene.spectralCurves, scene.spectralCurveCount, scene.spdSamples,
            scene.materialSpectral, scene.materialSpectralCount, matId, fabsf(heroLambda));
        *etaIOverOut = ResolveIncidentEtaSpectralFromTopMatId(
            topMedMatId, scene.materials, scene.spectralCurves, scene.spectralCurveCount,
            scene.spdSamples, scene.materialSpectral, scene.materialSpectralCount,
            fabsf(heroLambda));
        *etaTOverOut = eLam;
    } else if (topMedMatId != kAirMediumEntry) {
        *etaIOverOut = ResolveIncidentEtaFast(topMedMatId, scene.materials);
        *etaTOverOut = glassLobeEta;
    }
    return true;
}

PBRT_D_NOINLINE void HandleClosureInterfaceSoADev(const DeviceSceneView* __restrict__ scene,
                                                  const ClosureQueue::View* __restrict__ qPtr,
                                                  const RayQueue::View* __restrict__ nextRays,
                                                  uint32_t i, uint32_t sourceMatId, uint32_t depth,
                                                  int maxDepth) {
    const ClosureQueue::View& q = *qPtr;
    uint32_t depthState =
        (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
    uint32_t surfDepth = UnpackSurfaceDepth(depthState);
    uint32_t passThrough = UnpackPassThroughCount(depthState);
    if (passThrough >= kMaxInterfacePassThrough || static_cast<int>(surfDepth) >= maxDepth) {
        return;
    }
    Point3f p(q.px[i], q.py[i], q.pz[i]);
    float errDist = q.errDist[i];
    Vec3f wo = DecodeOctUnit(q.woOct[i]);
    Normal3f ng = DecodeOctNormal(q.ngOct[i]);
    Normal3f ns = DecodeOctNormal(q.nsOct[i]);
    Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
    float betaW = (q.betaW != nullptr) ? q.betaW[i] : 0.0f;
    float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;
    uint32_t pix = q.pixelIdx[i];
    uint32_t hitFlags = q.hitFlags[i];

    bool enteringIface = (Dot(ng, wo) > 0.0f);
    MediumStack curSt = LoadMediumStack(q.medStackIds, q.medStackMeta, q.capacity, i);
    MediumStack nextSt =
        ResolveMediumInterfaceTransition(curSt, sourceMatId, enteringIface, scene->materials,
                                         scene->materialExt, 0xFFFFFFFFu, scene->media);
    PushPassThroughClosureRay(*nextRays, q, i, p, errDist, ng, ns, wo, beta, betaW, heroLambda, pix,
                              hitFlags, depthState, passThrough, surfDepth, maxDepth, nextSt);
}

template <bool kSpectral>
PBRT_D_NOINLINE bool ResolveClosureDielectricInterfaceSoADev(
    const DeviceSceneView* __restrict__ scene, const ClosureQueue::View* __restrict__ qPtr,
    const RayQueue::View* __restrict__ nextRays, uint32_t i, uint32_t cFlags, uint32_t sourceMatId,
    uint8_t cLobeCount, uint32_t depth, int maxDepth, Normal3f* __restrict__ nsInOut,
    bool* __restrict__ enteringGlassOut, uint8_t* __restrict__ glassIdxOut,
    uint32_t* __restrict__ etaIMatIdOut, uint32_t* __restrict__ etaTMatIdOut) {
    const ClosureQueue::View& q = *qPtr;
    uint16_t glassFlags = 0u;
    float glassEta = 1.5f;
    uint8_t glassIdx = ClosureFindGlassLobeSoADev(q, i, cLobeCount, &glassFlags, &glassEta);
    *glassIdxOut = glassIdx;
    if (glassIdx == 0xFFu) return true;

    Point3f p(q.px[i], q.py[i], q.pz[i]);
    float errDist = q.errDist[i];
    Vec3f wo = DecodeOctUnit(q.woOct[i]);
    Normal3f ng = DecodeOctNormal(q.ngOct[i]);
    Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
    float betaW = kSpectral ? ((q.betaW != nullptr) ? q.betaW[i] : 0.0f) : 0.0f;
    float heroLambda = kSpectral ? ((q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f) : 0.0f;
    uint32_t pix = q.pixelIdx[i];
    uint32_t hitFlags = q.hitFlags[i];
    uint32_t depthState =
        (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
    uint32_t surfDepth = UnpackSurfaceDepth(depthState);
    uint32_t passThrough = UnpackPassThroughCount(depthState);

    MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
    uint32_t topMedMatId = LoadTopDielectricMatIdRef(medRef, scene->materials);
    float etaIOver = -1.0f;
    float etaTOver = -1.0f;
    uint32_t etaIMatId = topMedMatId;
    uint32_t etaTMatId = kAirMediumEntry;
    if (!ResolveClosureDielectricInterface(*scene, q, i, *nextRays, sourceMatId, cFlags, glassFlags,
                                           glassEta, hitFlags, pix, p, errDist, ng, nsInOut, wo,
                                           beta, betaW, heroLambda, depthState, passThrough,
                                           surfDepth, maxDepth, topMedMatId, enteringGlassOut,
                                           &etaIOver, &etaTOver, &etaIMatId, &etaTMatId)) {
        return false;
    }
    if (etaIOver > 0.0f && etaTOver > 0.0f) {
        StoreClosureEtaOverridesSoA(q, i, etaIOver, etaTOver);
    }
    if constexpr (kSpectral) {
        StoreClosureSpectralGlassMetaSoA(q, i, etaIMatId, etaTMatId);
    }
    if (etaIMatIdOut != nullptr) *etaIMatIdOut = etaIMatId;
    if (etaTMatIdOut != nullptr) *etaTMatIdOut = etaTMatId;
    return true;
}

PBRT_D ClosureSpectralContext MakeSpecialStage2ContextFromFlagsDev(
    const DeviceSceneView& scene, const ClosureQueues::View& queues, uint32_t i, uint32_t cFlags,
    uint32_t layerSeed) {
    const ClosureQueue::View& q = queues.special;
    uint32_t topMedMatId =
        LoadTopDielectricMatId(q.medStackIds, q.medStackMeta, q.capacity, i, scene.materials);
    ClosureSpectralContext sctx =
        MakeClosureSpectralContext(scene, topMedMatId, kAirMediumEntry, layerSeed);
    if ((cFlags & kClosureFlagLayered) != 0u && queues.layeredBotMat != nullptr) {
        sctx.layeredBotMat = &queues.layeredBotMat[i];
        if ((q.hitFlags[i] & kClosureHitFlagHasLayeredBotExt) != 0u &&
            queues.layeredBotExt != nullptr) {
            sctx.layeredBotExt = &queues.layeredBotExt[i];
        }
    }
    return sctx;
}

PBRT_D ClosureSpectralContext MakeSpecialStage2ContextDev(const DeviceSceneView& scene,
                                                          const ClosureQueues::View& queues,
                                                          uint32_t i, const SurfaceClosure& c,
                                                          uint32_t layerSeed) {
    return MakeSpecialStage2ContextFromFlagsDev(scene, queues, i, c.flags, layerSeed);
}

PBRT_D_NOINLINE void
ReconstructLayeredTopFromSoARawDev(const uint4* __restrict__ closureVecs, uint32_t capacity,
                                   uint32_t i, GpuMaterial* topMatOut, uint32_t* sourceMatIdOut,
                                   uint32_t* specialSubMatIdOut, uint16_t* lobeFlagsOut,
                                   float* lobeEffRoughOut, float* fallbackEta1Out) {
    const size_t stride = static_cast<size_t>(capacity);
    uint4 h0 = closureVecs[0u * stride + i];
    uint4 h1 = closureVecs[1u * stride + i];
    uint4 h2 = closureVecs[2u * stride + i];
    uint4 l0v0 = closureVecs[9u * stride + i];
    uint4 l0v1 = closureVecs[10u * stride + i];
    uint4 l0v2 = closureVecs[11u * stride + i];
    uint4 l0v3 = closureVecs[12u * stride + i];

    *topMatOut = MakeBaseMaterial(MaterialType::kLayered);
    topMatOut->albedo = UnpackVec3FromUint4(l0v0);
    topMatOut->eta = __uint_as_float(l0v2.z);
    topMatOut->roughness = __uint_as_float(l0v2.x);
    topMatOut->roughnessV = __uint_as_float(l0v2.y);
    topMatOut->layerBottomMatId = h0.w;
    topMatOut->layerThickness = __uint_as_float(l0v2.w);
    topMatOut->attenuationSigma = UnpackVec3FromUint4(l0v1);
    topMatOut->iridescence = __uint_as_float(h2.x);
    topMatOut->iridescenceIor = __uint_as_float(h2.y);
    topMatOut->iridescenceThicknessNm = __uint_as_float(h2.z);
    if (sourceMatIdOut != nullptr) *sourceMatIdOut = h0.y;
    if (specialSubMatIdOut != nullptr) *specialSubMatIdOut = h0.w;
    uint16_t lFlags = static_cast<uint16_t>(l0v3.w & 0xFFFFu);
    if (lobeFlagsOut != nullptr) *lobeFlagsOut = lFlags;
    if (lobeEffRoughOut != nullptr) {
        *lobeEffRoughOut =
            ((lFlags & kLobeFlagDelta) != 0u)
                ? 0.0f
                : (((lFlags & kLobeFlagDiffuse) != 0u)
                       ? 1.0f
                       : Clamp(0.5f * (topMatOut->roughness + topMatOut->roughnessV), 0.0f, 1.0f));
    }
    if (fallbackEta1Out != nullptr) {
        float etaIOver = __uint_as_float(h1.x);
        float medEta1 = __uint_as_float(h1.z);
        *fallbackEta1Out = (etaIOver > 0.0f) ? fmaxf(1.0f, etaIOver) : fmaxf(1.0f, medEta1);
    }
}

PBRT_D void ReconstructLayeredTopFromSoADev(const ClosureQueue::View& q, uint32_t i,
                                            GpuMaterial* topMatOut, uint32_t* sourceMatIdOut,
                                            uint32_t* specialSubMatIdOut, uint16_t* lobeFlagsOut,
                                            float* lobeEffRoughOut, float* fallbackEta1Out) {
    ReconstructLayeredTopFromSoARawDev(q.closureVecs, q.capacity, i, topMatOut, sourceMatIdOut,
                                       specialSubMatIdOut, lobeFlagsOut, lobeEffRoughOut,
                                       fallbackEta1Out);
}

PBRT_D const GpuMaterial*
ResolveSpectralLayeredBottomSoADev(const ClosureSpectralContext& sctx, uint32_t sourceMatId,
                                   uint32_t specialSubMatId, const Vec3f& topAlbedo,
                                   uint32_t* outBotId, GpuMaterial* fallbackStorage,
                                   const GpuMaterialExt** outBotExt) {
    *outBotExt = nullptr;
    uint32_t botId =
        (specialSubMatId != closure_detail::kAirMatSentinel) ? specialSubMatId : sourceMatId;
    *outBotId = botId;
    const GpuMaterial* botPtr = sctx.layeredBotMat;
    if (botPtr != nullptr) {
        *outBotExt = sctx.layeredBotExt;
        if (*outBotExt == nullptr && specialSubMatId != closure_detail::kAirMatSentinel) {
            *outBotExt = closure_detail::LookupMaterialExtSafe(sctx.materials, sctx.materialExt,
                                                               sctx.materialCount, specialSubMatId);
        }
    } else {
        botPtr =
            closure_detail::LookupMaterialSafe(sctx.materials, sctx.materialCount, specialSubMatId);
        if (botPtr != nullptr) {
            *outBotExt = closure_detail::LookupMaterialExtSafe(sctx.materials, sctx.materialExt,
                                                               sctx.materialCount, specialSubMatId);
        } else {
            *fallbackStorage = MakeMatteMaterial(topAlbedo);
            botPtr = fallbackStorage;
        }
    }
    if (static_cast<MaterialType>(botPtr->type) == MaterialType::kLayered) {
        if (botPtr->layerBottomMatId != closure_detail::kAirMatSentinel &&
            closure_detail::LookupMaterialSafe(sctx.materials, sctx.materialCount,
                                               botPtr->layerBottomMatId) != nullptr) {
            *outBotId = botPtr->layerBottomMatId;
        }
        botPtr = ResolveLayeredInnerBottomPtr(*botPtr, sctx.materials, fallbackStorage);
        *outBotExt = closure_detail::LookupMaterialExtSafe(sctx.materials, sctx.materialExt,
                                                           sctx.materialCount, *outBotId);
    }
    return botPtr;
}

PBRT_D Vec3f EvalInfiniteLightsForShadowCatcher(const DeviceSceneView& scene, const Vec3f& dir) {
    Vec3f bg(0.0f);
    if (scene.infiniteLights != nullptr && scene.infiniteLightCount > 0u) {
        if (scene.passRes != nullptr && (scene.passRes->passFlags & kPassFlagHasLightVis) != 0u) {
            for (uint32_t k = 0u; k < scene.infiniteLightCount; ++k) {
                if (IsInfiniteLightVisible(scene.passRes, k, kVisCamera)) {
                    bg += EvalSingleInfiniteLight(scene.infiniteLights[k], dir);
                }
            }
        } else {
            bg = EvalAllInfiniteLightsList(scene.infiniteLights, scene.infiniteLightCount, dir);
        }
    }
    if (scene.sunDisk != nullptr && scene.sunDisk->enabled != 0u &&
        IsInfiniteLightVisible(scene.passRes, 0u, kVisCamera)) {
        bg += EvalSunDiskRadiance(*scene.sunDisk, dir);
    }
    return bg;
}

PBRT_D void ShadePrimaryShadowCatcherClosureDev(const DeviceSceneView& scene,
                                                const ClosureQueue::View& q, uint32_t i,
                                                uint32_t depth, uint32_t sampleIdx,
                                                const ShadowRayQueue::View& shadowQ,
                                                const FilmBuffer::View& film) {
    uint4 h6 = LoadClosureHeader6(q, i);
    uint4 h7 = LoadClosureHeader7(q, i);
    Vec3f aovAlbedo = UnpackVec3FromUint4(h7);
#if defined(__CUDA_ARCH__)
    float aovRough = __uint_as_float(h6.z);
    float aovMetal = __uint_as_float(h6.w);
#else
    float aovRough = 0.0f;
    float aovMetal = 0.0f;
#endif
    uint32_t pix = q.pixelIdx[i];
    Point3f p(q.px[i], q.py[i], q.pz[i]);
    float errDist = q.errDist[i];
    Vec3f wo = DecodeOctUnit(q.woOct[i]);
    Normal3f ng = DecodeOctNormal(q.ngOct[i]);
    Normal3f ns = DecodeOctNormal(q.nsOct[i]);
    if (Dot(ng, wo) < 0.0f) ng = -ng;
    if (Dot(ns, wo) < 0.0f) ns = -ns;

    FilmBuffer::View filmCopy = film;
    AccumulatePrimaryMaterialAov(filmCopy, pix, aovAlbedo, ns, wo, aovRough, aovMetal);

    const GpuPassFilmView* pf = film.passFilm;
    if (pf == nullptr || (pf->passAovFlags & kPassAovShadowCatcher) == 0u ||
        pf->scSamples == nullptr) {
        return;
    }
#if defined(__CUDA_ARCH__)
    atomicAdd(&pf->scSamples[pix], 1u);
#endif

    Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
    float betaW = (q.betaW != nullptr) ? q.betaW[i] : 0.0f;
    float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;
    float4 beta4 = MakeBeta4(beta, betaW);

    Vec3f bgRaw = EvalInfiniteLightsForShadowCatcher(scene, -wo);
    if (MaxComponent(bgRaw) > 0.0f) {
        Vec3f bgRgb(0.0f);
        if (heroLambda != 0.0f) {
            float4 bg4 = EvalRgbOrSpd4(scene, bgRaw, -1, heroLambda);
            bgRgb = SpectralToLinearRGB4(Mul4(beta4, bg4), heroLambda);
        } else {
            bgRgb = beta * bgRaw;
        }
        if (IsFinite(bgRgb)) {
            AtomicAddRgbChannel(pf->scBgR, pf->scBgG, pf->scBgB, pix, bgRgb);
        }
    }

    if (!SceneHasAnyLight(scene)) return;

    QmcBounceDims qmc = QmcBounce(depth);
    uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
    uint32_t sampleKey = ComputeSampleKey(pix, film.activeWidth, sampleIdx, film.samplerCfg);
    Vec2f uLightPos = SampleQmc2D(sampleKey, qmc.LightPos(), seed, film.samplerCfg);
    float uLightPick = SampleQmc1D(sampleKey, qmc.LightPick(), seed, film.samplerCfg);
    float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
    uint32_t objId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;

    UnifiedNeeSample nee =
        SampleUnifiedLightNEE(scene, p, errDist, ng, ns, true, uLightPick, uLightPos,
                              heroLambda != 0.0f, rayTime, heroLambda, kVisDiffuse, objId);
    if (!nee.valid) return;

    float cosSurf = Dot(ns, nee.wi);
    if (cosSurf <= 0.0f) return;
    float stTerm = ShadowTerminatorTerm(ng, ns, nee.wi);
    float geomW = cosSurf * stTerm * kInvPi / fmaxf(1e-10f, nee.pdf);
    MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};

    if (heroLambda != 0.0f) {
        float4 rad4 = ResolveNeeRadiance4(scene, nee.radiance, nee.radianceW, nee.spdId,
                                          nee.hasTexScale, heroLambda);
        float4 ld4 = Scale4(Mul4(beta4, rad4), geomW);
        if (IsFinite4(ld4) && MeanActive4(ld4, heroLambda) > 0.0f) {
            Vec3f unoccRgb = SpectralToLinearRGB4(ld4, heroLambda);
            if (IsFinite(unoccRgb)) {
                AtomicAddRgbChannel(pf->scUnoccR, pf->scUnoccG, pf->scUnoccB, pix, unoccRgb);
            }
            PushShadowRay(shadowQ, Ray(nee.shadowOrig, nee.wi, nee.tMax), BetaVec3(ld4),
                          pix | kShadowFlagShadowCatcher, rayTime, heroLambda, ld4.w, medRef, 0u,
                          scene.passRes, scene.infiniteLightCount, nee.packedShadowLight);
        }
    } else {
        Vec3f ld = beta * nee.radiance * geomW;
        if (IsFinite(ld) && Luminance(ld) > 0.0f) {
            AtomicAddRgbChannel(pf->scUnoccR, pf->scUnoccG, pf->scUnoccB, pix, ld);
            PushShadowRay(shadowQ, Ray(nee.shadowOrig, nee.wi, nee.tMax), ld,
                          pix | kShadowFlagShadowCatcher, rayTime, heroLambda, 0.0f, medRef, 0u,
                          scene.passRes, scene.infiniteLightCount, nee.packedShadowLight);
        }
    }
}

PBRT_D uint32_t PushDielectricBounceRay(
    const DeviceSceneView& scene, const RayQueue::View& nextRays, const MediumStackRef& medRef,
    const Ray& nextRay, const Vec3f& outBeta, float outBetaW, const Normal3f& ns, float outPrevPdf,
    uint32_t pix, uint32_t nextFlags, uint32_t nextDepthState, float coneWidth, float outSpread,
    float rayTime, float heroLambda, bool isTransDielectric, bool isTransmission, bool isDelta,
    uint32_t transMatId, uint32_t transMatFlags, float transMatEta, bool enteringGlass,
    float etaIOver, float etaTOver, float* diffEtaOut, uint32_t* diffFlagsOut,
    uint32_t nextPathState = 0u, uint32_t prevObjId = kNoLightLinkObjId) {
    float diffEta = 1.0f;
    uint32_t diffFlags = isDelta ? kRayDiffFlagDelta : 0u;
    uint32_t dstIdx = 0xFFFFFFFFu;
    if (isTransDielectric && isTransmission && transMatId != 0xFFFFFFFFu &&
        (transMatFlags & kMatFlagThinWalled) == 0u) {
        MediumStack curSt = LoadMediumStack(medRef.ids, medRef.meta, medRef.cap, medRef.slot);
        MediumStack outStack =
            TransitionDielectricMediumStack(curSt, transMatId, enteringGlass, scene.materials,
                                            scene.materialExt, 0xFFFFFFFFu, scene.media);
        if (isDelta) {
            float eI = (etaIOver > 0.0f) ? etaIOver : (enteringGlass ? 1.0f : transMatEta);
            float eT = (etaTOver > 0.0f) ? etaTOver : (enteringGlass ? transMatEta : 1.0f);
            diffEta = eI / fmaxf(1e-4f, eT);
            diffFlags = kRayDiffFlagDelta | kRayDiffFlagTransmission;
        }
        dstIdx = PushNextRay(nextRays, nextRay, outBeta, ns, outPrevPdf, pix, nextFlags, outStack,
                             nextDepthState, coneWidth, outSpread, rayTime, heroLambda, outBetaW,
                             nextPathState, prevObjId);
    } else {
        if (isTransDielectric && isDelta && isTransmission &&
            (transMatFlags & kMatFlagThinWalled) != 0u) {
            diffFlags = kRayDiffFlagPassThrough;
        }
        dstIdx = PushNextRay(nextRays, nextRay, outBeta, ns, outPrevPdf, pix, nextFlags, medRef,
                             nextDepthState, coneWidth, outSpread, rayTime, heroLambda, outBetaW,
                             nextPathState, prevObjId);
    }
    if (diffEtaOut != nullptr) *diffEtaOut = diffEta;
    if (diffFlagsOut != nullptr) *diffFlagsOut = diffFlags;
    return dstIdx;
}

PBRT_D Vec3f ComputeSppmVpBetaRgbDev(bool isSpectral, Vec3f beta, float betaW, float heroLambda,
                                     float denom) {
    Vec3f vpBeta = beta;
    if (isSpectral && heroLambda != 0.0f) {
        float4 b4 = MakeBeta4(beta, betaW);
        if (heroLambda > 0.0f && fabsf(b4.x - b4.y) < 1e-4f && fabsf(b4.x - b4.z) < 1e-4f &&
            fabsf(b4.x - b4.w) < 1e-4f) {
            vpBeta = Vec3f(b4.x);
        } else {
            vpBeta = Max(Vec3f(0.0f), SpectralToLinearRGB4(b4, heroLambda));
        }
    }
    return vpBeta * (1.0f / fmaxf(1e-6f, denom));
}

template <bool kTwoLevel>
PBRT_D_NOINLINE bool
EvalClosestHitSurfaceGeomFromPtr(const DeviceSceneView* __restrict__ scenePtr, Ray ray,
                                 uint32_t triIdx, uint32_t instIdx, float hitT, float b1, float b2,
                                 Vec3f objPError, float coneWidth, float coneSpread, float rayTime,
                                 ClosestHitSurfaceGeom* __restrict__ out) {
    return EvalClosestHitSurfaceGeomImpl<kTwoLevel>(*scenePtr, ray, triIdx, instIdx, hitT, b1, b2,
                                                    objPError, coneWidth, coneSpread, rayTime, out);
}

template <bool kPrecomputedTr>
PBRT_D_NOINLINE void
FinalizeShadowVisibilityFromViews(const ShadowTraceViews* __restrict__ views, uint32_t idx,
                                  const Ray& ray, uint32_t alphaHash = 0u, float rayTime = 0.0f,
                                  float heroLambdaIn = 0.0f,
                                  float4 totalTr4 = make_float4(1.0f, 1.0f, 1.0f, 1.0f)) {
    FinalizeShadowVisibility<kPrecomputedTr>(views->scene, views->shadowQ, idx, views->film,
                                             nullptr, false, ray, alphaHash, rayTime, heroLambdaIn,
                                             totalTr4);
}

} // namespace kernels
} // namespace pbrt
