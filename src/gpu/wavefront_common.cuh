#pragma once

#include "core/cuda_check.cuh"
#include "core/math.cuh"
#include "gpu/wavefront_hit_shade.cuh"
#include "gpu/wavefront_launchers.hpp"
#include "gpu/wavefront_queues.cuh"
#include "lights/env_map.cuh"
#include "lights/light_eval.cuh"
#include "lights/physical_sky.cuh"
#include "materials/material.cuh"
#include "materials/medium_stack.cuh"
#include "scene/scene.hpp"
#include "spectral/spectral_eval.cuh"
#include "spectral/spectrum.cuh"

#include <cstdint>

namespace pbrt {
namespace kernels {

PBRT_D uint32_t PushNextRay(RayQueue::View q, const Ray& ray, const Vec3f& beta,
                            const Normal3f& prevN, float prevPdf, uint32_t pix, uint32_t flags,
                            const MediumStackRef& medRef, uint32_t depthState,
                            float coneWidth = 0.0f, float coneSpread = 0.0f, float rayTime = 0.0f,
                            float heroLambda = 0.0f, float betaW = 0.0f) {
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
    CopyMediumStackRef(q.medStackIds, q.medStackMeta, q.capacity, idx, medRef);
    if (q.rayDepthState != nullptr) q.rayDepthState[idx] = depthState;
    if (q.coneWidth != nullptr) q.coneWidth[idx] = coneWidth;
    if (q.coneSpread != nullptr) q.coneSpread[idx] = coneSpread;
    if (q.rayTime != nullptr) q.rayTime[idx] = rayTime;
    if (q.heroLambda != nullptr) q.heroLambda[idx] = heroLambda;
    if (q.betaW != nullptr) q.betaW[idx] = betaW;
    return idx;
}

PBRT_D uint32_t PushNextRayStack(RayQueue::View q, const Ray& ray, const Vec3f& beta,
                                 const Normal3f& prevN, float prevPdf, uint32_t pix, uint32_t flags,
                                 const MediumStack& medStack, uint32_t depthState,
                                 float coneWidth = 0.0f, float coneSpread = 0.0f,
                                 float rayTime = 0.0f, float heroLambda = 0.0f,
                                 float betaW = 0.0f) {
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
    StoreMediumStack(q.medStackIds, q.medStackMeta, q.capacity, idx, medStack);
    if (q.rayDepthState != nullptr) q.rayDepthState[idx] = depthState;
    if (q.coneWidth != nullptr) q.coneWidth[idx] = coneWidth;
    if (q.coneSpread != nullptr) q.coneSpread[idx] = coneSpread;
    if (q.rayTime != nullptr) q.rayTime[idx] = rayTime;
    if (q.heroLambda != nullptr) q.heroLambda[idx] = heroLambda;
    if (q.betaW != nullptr) q.betaW[idx] = betaW;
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
        Normal3f ng = DecodeOctUnit(ngOct);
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

PBRT_D uint32_t PushShadowRaySlot(ShadowRayQueue::View q, const Ray& ray, const Vec3f& ld,
                                  uint32_t pix, float rayTime = 0.0f, float heroLambda = 0.0f,
                                  float ldW = 0.0f,
                                  const MediumStackRef& medRef = MediumStackRef{}) {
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
    CopyMediumStackRef(q.medStackIds, q.medStackMeta, q.capacity, idx, medRef);
    return idx;
}

PBRT_D void PushShadowRay(ShadowRayQueue::View q, const Ray& ray, const Vec3f& ld, uint32_t pix,
                          float rayTime = 0.0f, float heroLambda = 0.0f, float ldW = 0.0f,
                          const MediumStackRef& medRef = MediumStackRef{}) {
    PushShadowRaySlot(q, ray, ld, pix, rayTime, heroLambda, ldW, medRef);
}

PBRT_D void PushShadowRayStack(ShadowRayQueue::View q, const Ray& ray, const Vec3f& ld,
                               uint32_t pix, const MediumStack& medStack, float rayTime = 0.0f,
                               float heroLambda = 0.0f, float ldW = 0.0f) {
    uint32_t idx = WarpAtomicInc(q.count);
    if (idx >= q.capacity) return;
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
    StoreMediumStack(q.medStackIds, q.medStackMeta, q.capacity, idx, medStack);
}

inline constexpr int32_t kNeeSpdDirectSpectral = -2;

struct UnifiedNeeSample {
    Vec3f wi{0.0f};
    Vec3f radiance{0.0f};
    float radianceW = 0.0f;
    Point3f shadowOrig{0.0f};
    float tMax = kInfinity;
    float pdf = 0.0f;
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

PBRT_D_NOINLINE void SampleUnifiedLightNEEOut(const DeviceSceneView& scene, const Point3f& p,
                                              float errDist, const Normal3f& ng,
                                              const Normal3f& nRef, bool hasNormal,
                                              float uLightPick, const Vec2f& uLightPos,
                                              bool spectralMode, float rayTime, float heroLambda,
                                              UnifiedNeeSample* outRes) {
    UnifiedNeeSample res{};
    bool hasEnv =
        (scene.infiniteLightCount > 0u && scene.infiniteLights != nullptr && scene.probEnv > 0.0f);
    bool hasSun =
        (scene.sunDisk != nullptr && scene.sunDisk->enabled != 0u && scene.probSunDisk > 0.0f);
    bool hasBvh =
        (scene.lightNodeCount > 0u && scene.lightNodes != nullptr && scene.probLightBvh > 0.0f);
    bool hasDir = (scene.directionalCount > 0u && scene.directionalIndices != nullptr &&
                   scene.directionalCdf != nullptr && scene.directionalPmf != nullptr &&
                   scene.probDirectional > 0.0f);
    if (!hasEnv && !hasSun && !hasBvh && !hasDir &&
        (scene.volumeRes == nullptr || scene.volumeRes->emissiveCellCount == 0u)) {
        *outRes = res;
        return;
    }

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
        if (ok) {
            float lightPdf = envPdf * scene.probEnv;
            if (lightPdf > 1e-10f) {
                res.wi = wi;
                res.radiance = rad;
                res.shadowOrig = (errDist > 0.0f) ? OffsetRayOriginDist(p, errDist, ng, wi) : p;
                res.tMax = kInfinity;
                res.pdf = lightPdf;
                res.isDelta = false;
                res.valid = true;
            }
        }
        *outRes = res;
        return;
    }

    if (hasSun && uLightPick < (scene.probEnv + scene.probSunDisk)) {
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
                res.isDelta = false;
                res.valid = true;
            }
        }
        *outRes = res;
        return;
    }

    if (hasBvh && uLightPick < (scene.probEnv + scene.probSunDisk + scene.probLightBvh)) {
        float uBvh = Clamp((uLightPick - scene.probEnv - scene.probSunDisk) /
                               fmaxf(scene.probLightBvh, 1e-6f),
                           0.0f, 0.999999f);
        LightSampleResult ls = SampleLightBVH(
            scene.lightNodes, scene.lights, scene.punctualLights, scene.lightAliasEntries,
            scene.lightAliasDescs, scene.textures, scene.textureCount, scene.lightNodeCount, p,
            errDist, ng, nRef, hasNormal, uBvh, uLightPos);
        float lightPdf = ls.areaPdf * scene.probLightBvh;
        if (ls.valid && lightPdf > 1e-9f) {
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
                float4 emTex = tex2D<float4>(scene.textures[ls.emissiveTexId], ls.uv.x, ls.uv.y);
                texCol = Vec3f(emTex.x, emTex.y, emTex.z);
                hasTex = true;
                rad *= texCol;
            }
            if (Luminance(rad) > 0.0f || ls.spdId >= 0) {
                bool useSpd = (spectralMode && ls.spdId >= 0 && scene.spectralCurves != nullptr &&
                               static_cast<uint32_t>(ls.spdId) < scene.spectralCurveCount);
                res.wi = ls.wi;
                res.radiance = (useSpd && hasTex) ? texCol : rad;
                res.hasTexScale = (useSpd && hasTex);
                res.shadowOrig = ls.shadowOrig;
                res.tMax = ls.tMax;
                res.pdf = lightPdf;
                res.spdId = ls.spdId;
                res.isDelta = ls.isDelta;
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
        if (pIdx < scene.punctualLightCount && scene.punctualLights != nullptr) {
            const GpuPunctualLight pl = scene.punctualLights[pIdx];
            float lightPdf = scene.probDirectional * dirPmf;
            if ((Luminance(pl.colorIntensity) > 0.0f || pl.spdId >= 0) && lightPdf > 1e-10f) {
                Vec3f dirWi = -Normalize(pl.direction);
                res.wi = dirWi;
                res.radiance = pl.colorIntensity;
                res.shadowOrig = (errDist > 0.0f) ? OffsetRayOriginDist(p, errDist, ng, dirWi) : p;
                res.tMax = kInfinity;
                res.pdf = lightPdf;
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

PBRT_D UnifiedNeeSample SampleUnifiedLightNEE(const DeviceSceneView& scene, const Point3f& p,
                                              float errDist, const Normal3f& ng,
                                              const Normal3f& nRef, bool hasNormal,
                                              float uLightPick, const Vec2f& uLightPos,
                                              bool spectralMode, float rayTime = 0.0f,
                                              float heroLambda = 0.0f) {
    UnifiedNeeSample res{};
    SampleUnifiedLightNEEOut(scene, p, errDist, ng, nRef, hasNormal, uLightPick, uLightPos,
                             spectralMode, rayTime, heroLambda, &res);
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

__device__ inline float4 SampleTexGradDev(const DeviceSceneView& scene, int32_t texId, float u,
                                          float v, float4 uvGrad) {
    return tex2DGrad<float4>(scene.textures[texId], u, v, make_float2(uvGrad.x, uvGrad.y),
                             make_float2(uvGrad.z, uvGrad.w));
}

PBRT_D_NOINLINE void ApplySurfaceNormalAndBump(const DeviceSceneView& scene, const GpuMaterial& mat,
                                               const GpuMaterialExt* matExt, uint32_t matIdFlags,
                                               const Vec2f& uv, float4 uvGrad, const Normal3f& ng,
                                               uint32_t dpduOct, Normal3f* nsOut) {
    if (scene.textureCount == 0u) return;
    Normal3f ns = *nsOut;
    Vec3f dpdu = ((matIdFlags & kMatFlagHasTangent) != 0u) ? DecodeOctUnit(dpduOct) : Vec3f(0.0f);
    float bitangentSign = ((matIdFlags & kMatFlagBitangentSignNeg) != 0u) ? -1.0f : 1.0f;
    if (mat.normalTexId >= 0 && static_cast<uint32_t>(mat.normalTexId) < scene.textureCount) {
        Frame nFrame = Frame::FromZAndTangent(ns, dpdu);
        float4 nTex = SampleTexGradDev(scene, mat.normalTexId, uv.x, uv.y, uvGrad);
        float nx = nTex.x * 2.0f - 1.0f;
        float ny = nTex.y * 2.0f - 1.0f;
        float nz = (((mat.flags & kMatFlagNormalTwoChannel) != 0u) || (nTex.z == 0.0f))
                       ? sqrtf(fmaxf(0.0f, 1.0f - nx * nx - ny * ny))
                       : (nTex.z * 2.0f - 1.0f);
        Vec3f nTS(nx * mat.normalScale, ny * mat.normalScale, nz);
        if (LengthSquared(nTS) > 1e-8f) {
            nTS = Normalize(nTS);
            Normal3f nsMapped =
                Normalize(nFrame.x * nTS.x + (nFrame.y * bitangentSign) * nTS.y + nFrame.z * nTS.z);
            if (Dot(nsMapped, ng) * Dot(ns, ng) > 0.0f) {
                ns = nsMapped;
            }
        }
    }
    if (matExt != nullptr && mat.clearcoat > 0.0f && matExt->coatNormalTexId >= 0 &&
        static_cast<uint32_t>(matExt->coatNormalTexId) < scene.textureCount) {
        Frame nFrame = Frame::FromZAndTangent(ns, dpdu);
        float4 cTex = SampleTexGradDev(scene, matExt->coatNormalTexId, uv.x, uv.y, uvGrad);
        float nx = cTex.x * 2.0f - 1.0f;
        float ny = cTex.y * 2.0f - 1.0f;
        float nz = (((mat.flags & kMatFlagNormalTwoChannel) != 0u) || (cTex.z == 0.0f))
                       ? sqrtf(fmaxf(0.0f, 1.0f - nx * nx - ny * ny))
                       : (cTex.z * 2.0f - 1.0f);
        Vec3f nTS(nx * matExt->coatNormalScale, ny * matExt->coatNormalScale, nz);
        if (LengthSquared(nTS) > 1e-8f) {
            nTS = Normalize(nTS);
            Normal3f nsCoat =
                Normalize(nFrame.x * nTS.x + (nFrame.y * bitangentSign) * nTS.y + nFrame.z * nTS.z);
            if (Dot(nsCoat, ng) * Dot(ns, ng) > 0.0f) {
                ns = Normalize(Lerp(Clamp(mat.clearcoat, 0.0f, 1.0f) * 0.5f, ns, nsCoat));
            }
        }
    }
    if (mat.bumpTexId >= 0 && static_cast<uint32_t>(mat.bumpTexId) < scene.textureCount) {
        Frame bumpFrame = Frame::FromZAndTangent(ns, dpdu);
        float texDim =
            (scene.textureDims != nullptr) ? fmaxf(1.0f, scene.textureDims[mat.bumpTexId]) : 512.0f;
        float bumpEps = 1.0f / texDim;
        float scale = (mat.normalScale > 0.0f) ? mat.normalScale : 1.0f;
        float h0 = SampleTexGradDev(scene, mat.bumpTexId, uv.x, uv.y, uvGrad).x;
        float hU = SampleTexGradDev(scene, mat.bumpTexId, uv.x + bumpEps, uv.y, uvGrad).x;
        float hV = SampleTexGradDev(scene, mat.bumpTexId, uv.x, uv.y + bumpEps, uvGrad).x;
        float dHdU = Clamp((hU - h0) * scale / bumpEps, -8.0f, 8.0f);
        float dHdV = Clamp((hV - h0) * scale / bumpEps, -8.0f, 8.0f);
        Normal3f nsBumped =
            Normalize(ns - dHdU * bumpFrame.x - (dHdV * bitangentSign) * bumpFrame.y);
        if (Dot(nsBumped, ng) * Dot(ns, ng) > 0.0f) {
            ns = nsBumped;
        }
    }
    *nsOut = ns;
}

PBRT_D_NOINLINE void ApplyMaterialExtTextures(const DeviceSceneView& scene,
                                              const GpuMaterialExt* matExt, const Vec2f& uv,
                                              float4 uvGrad, const Normal3f& ns,
                                              GpuMaterial* matOut, uint32_t* dpduOctOut,
                                              GpuMaterialExt* extOut = nullptr) {
    if (matExt == nullptr || scene.textureCount == 0u) return;
    if (matExt->coatTexId >= 0 && static_cast<uint32_t>(matExt->coatTexId) < scene.textureCount) {
        float4 t = SampleTexGradDev(scene, matExt->coatTexId, uv.x, uv.y, uvGrad);
        matOut->clearcoat = Clamp(matOut->clearcoat * t.x, 0.0f, 1.0f);
    }
    if (matExt->coatRoughTexId >= 0 &&
        static_cast<uint32_t>(matExt->coatRoughTexId) < scene.textureCount) {
        float4 t = SampleTexGradDev(scene, matExt->coatRoughTexId, uv.x, uv.y, uvGrad);
        matOut->clearcoatRoughness = Clamp(matOut->clearcoatRoughness * t.y, 0.01f, 1.0f);
    }
    if (matExt->sheenColorTexId >= 0 &&
        static_cast<uint32_t>(matExt->sheenColorTexId) < scene.textureCount) {
        float4 t = SampleTexGradDev(scene, matExt->sheenColorTexId, uv.x, uv.y, uvGrad);
        matOut->sheenColor *= Vec3f(t.x, t.y, t.z);
    }
    if (matExt->sheenRoughTexId >= 0 &&
        static_cast<uint32_t>(matExt->sheenRoughTexId) < scene.textureCount) {
        float4 t = SampleTexGradDev(scene, matExt->sheenRoughTexId, uv.x, uv.y, uvGrad);
        matOut->sheenRoughness = Clamp(matOut->sheenRoughness * t.w, 0.01f, 1.0f);
    }
    if (matExt->thicknessTexId >= 0 &&
        static_cast<uint32_t>(matExt->thicknessTexId) < scene.textureCount) {
        float4 t = SampleTexGradDev(scene, matExt->thicknessTexId, uv.x, uv.y, uvGrad);
        float thickScale = fmaxf(0.0f, t.y);
        matOut->layerThickness *= thickScale;
        matOut->attenuationSigma *= thickScale;
    }
    if (matExt->iridescenceTexId >= 0 &&
        static_cast<uint32_t>(matExt->iridescenceTexId) < scene.textureCount) {
        float4 t = SampleTexGradDev(scene, matExt->iridescenceTexId, uv.x, uv.y, uvGrad);
        matOut->iridescence = Clamp(matOut->iridescence * t.x, 0.0f, 1.0f);
    }
    if (matExt->iridescenceThickTexId >= 0 &&
        static_cast<uint32_t>(matExt->iridescenceThickTexId) < scene.textureCount) {
        float4 t = SampleTexGradDev(scene, matExt->iridescenceThickTexId, uv.x, uv.y, uvGrad);
        matOut->iridescenceThicknessNm = fmaxf(0.0f, matOut->iridescenceThicknessNm * t.y);
    }
    if (matExt->roughnessUTexId >= 0 &&
        static_cast<uint32_t>(matExt->roughnessUTexId) < scene.textureCount) {
        float4 t = SampleTexGradDev(scene, matExt->roughnessUTexId, uv.x, uv.y, uvGrad);
        matOut->roughness = fmaxf(0.02f, matOut->roughness * t.y);
    }
    if (matExt->roughnessVTexId >= 0 &&
        static_cast<uint32_t>(matExt->roughnessVTexId) < scene.textureCount) {
        float4 t = SampleTexGradDev(scene, matExt->roughnessVTexId, uv.x, uv.y, uvGrad);
        matOut->roughnessV = fmaxf(0.02f, matOut->roughnessV * t.y);
    }
    if (matExt->anisotropyTexId >= 0 &&
        static_cast<uint32_t>(matExt->anisotropyTexId) < scene.textureCount &&
        dpduOctOut != nullptr) {
        float4 t = SampleTexGradDev(scene, matExt->anisotropyTexId, uv.x, uv.y, uvGrad);
        Vec2f dir(t.x * 2.0f - 1.0f, t.y * 2.0f - 1.0f);
        float len = sqrtf(dir.x * dir.x + dir.y * dir.y);
        if (len > 1e-5f) {
            dir.x /= len;
            dir.y /= len;
            Frame tf = Frame::FromZAndTangent(ns, DecodeOctUnit(*dpduOctOut));
            *dpduOctOut = EncodeOctUnit(Normalize(dir.x * tf.x + dir.y * tf.y));
        }
    } else if (matExt->anisotropyRotation != 0.0f && dpduOctOut != nullptr) {
        Frame tf = Frame::FromZAndTangent(ns, DecodeOctUnit(*dpduOctOut));
        float c = cosf(matExt->anisotropyRotation);
        float s = sinf(matExt->anisotropyRotation);
        *dpduOctOut = EncodeOctUnit(Normalize(c * tf.x + s * tf.y));
    }
    if (extOut != nullptr && matExt->transmissionTexId >= 0 &&
        static_cast<uint32_t>(matExt->transmissionTexId) < scene.textureCount) {
        float4 t = SampleTexGradDev(scene, matExt->transmissionTexId, uv.x, uv.y, uvGrad);
        extOut->transmissionWeight = Clamp(extOut->transmissionWeight * t.x, 0.0f, 1.0f);
    }
    if (matExt->sssMfpTexId >= 0 &&
        static_cast<uint32_t>(matExt->sssMfpTexId) < scene.textureCount) {
        float4 t = SampleTexGradDev(scene, matExt->sssMfpTexId, uv.x, uv.y, uvGrad);
        matOut->sssMeanFreePath *= Vec3f(fmaxf(1e-3f, t.x), fmaxf(1e-3f, t.y), fmaxf(1e-3f, t.z));
    }
}

__device__ inline void ApplyVertexColorModulation(const MaterialEvalQueue::View& q, uint32_t i,
                                                  GpuMaterial* mat, bool isTranslucent) {
    if (q.vcolPacked == nullptr) return;
    uint32_t vp = q.vcolPacked[i];
    if (vp == 0xFFFFFFFFu) return;
    Vec3f vc(static_cast<float>(vp & 0xFFu) * (1.0f / 255.0f),
             static_cast<float>((vp >> 8u) & 0xFFu) * (1.0f / 255.0f),
             static_cast<float>((vp >> 16u) & 0xFFu) * (1.0f / 255.0f));
    mat->albedo *= vc;
    if (isTranslucent) mat->k *= vc;
}

struct FilmEmitView {
    float* accumR = nullptr;
    float* accumG = nullptr;
    float* accumB = nullptr;
    float* directR = nullptr;
    float* directG = nullptr;
    float* directB = nullptr;
    const float* curFilterWeight = nullptr;
};

PBRT_D_NOINLINE void EmitMaterialSurfaceRadianceImpl(const DeviceSceneView& scene,
                                                     const GpuMaterial& mat,
                                                     const GpuMaterialExt* matExtPtr, Vec2f uv,
                                                     float4 uvGrad, Vec3f beta, float betaW,
                                                     float heroLambda, uint32_t depth, uint32_t pix,
                                                     FilmEmitView film) {
    Vec3f emitCol = matExtPtr->emissionColor * matExtPtr->emissionScale;
    if (mat.emissiveTexId >= 0 && static_cast<uint32_t>(mat.emissiveTexId) < scene.textureCount) {
        float4 t = SampleTexGradDev(scene, mat.emissiveTexId, uv.x, uv.y, uvGrad);
        emitCol *= Vec3f(t.x, t.y, t.z);
    }
    if (Luminance(emitCol) <= 0.0f) return;
    Vec3f c(0.0f);
    if (heroLambda != 0.0f) {
        float4 le4 = EvalRgbOrSpd4(scene, emitCol, -1, heroLambda);
        float4 contrib4 = Mul4(MakeBeta4(beta, betaW), le4);
        c = SpectralToLinearRGB4(contrib4, heroLambda);
    } else {
        c = beta * emitCol;
    }
    if (!IsFinite(c)) return;
#if defined(__CUDA_ARCH__)
    float fw = (film.curFilterWeight != nullptr) ? film.curFilterWeight[pix] : 1.0f;
    Vec3f wc = c * fw;
    if (wc.x != 0.0f) atomicAdd(&film.accumR[pix], wc.x);
    if (wc.y != 0.0f) atomicAdd(&film.accumG[pix], wc.y);
    if (wc.z != 0.0f) atomicAdd(&film.accumB[pix], wc.z);
    if (depth == 0u) {
        if (wc.x != 0.0f && film.directR != nullptr) atomicAdd(&film.directR[pix], wc.x);
        if (wc.y != 0.0f && film.directG != nullptr) atomicAdd(&film.directG[pix], wc.y);
        if (wc.z != 0.0f && film.directB != nullptr) atomicAdd(&film.directB[pix], wc.z);
    }
#else
    (void)film;
    (void)pix;
    (void)depth;
#endif
}

__device__ inline void EmitMaterialSurfaceRadiance(const DeviceSceneView& scene,
                                                   const GpuMaterial& mat,
                                                   const GpuMaterialExt* matExtPtr, Vec2f uv,
                                                   float4 uvGrad, Vec3f beta, float betaW,
                                                   float heroLambda, uint32_t depth, uint32_t pix,
                                                   const FilmBuffer::View& film) {
    FilmEmitView ev{film.accumR,  film.accumG,  film.accumB,         film.directR,
                    film.directG, film.directB, film.curFilterWeight};
    EmitMaterialSurfaceRadianceImpl(scene, mat, matExtPtr, uv, uvGrad, beta, betaW, heroLambda,
                                    depth, pix, ev);
}

__device__ inline float ResolveIncidentEtaFast(uint32_t topDielectricMatId,
                                               const GpuMaterial* materials) {
    return ResolveIncidentEtaFromTopMatId(topDielectricMatId, materials);
}

} // namespace kernels
} // namespace pbrt
