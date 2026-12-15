#include "accel/cwbvh_traversal.cuh"
#include "gpu/pixel_probe.cuh"
#include "gpu/wavefront_common.cuh"
#include "gpu/wavefront_hit_shade.cuh"
#include "lights/env_map.cuh"
#include "lights/light_eval.cuh"
#include "media/medium.cuh"
#include "sampling/sampler.cuh"

namespace pbrt {
namespace kernels {

template <bool kTwoLevel, bool kProceduralPref = false>
__device__ __forceinline__ void
ResolveClosestHitItemImpl(DeviceSceneView scene, RayQueue::View rays, uint32_t rIdx, uint32_t depth,
                          Ray ray, RayHit hit, uint32_t packedPix, uint32_t pix, float rayTime,
                          MissQueue::View missQ, HitAreaLightQueue::View lightQ,
                          MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
                          MaterialEvalQueue::View glassMirrorQ, MaterialEvalQueue::View specialMatQ,
                          MediumRayQueue::View mediumQ, FilmBuffer::View film) {
    if (!hit.hit) {
        hit.t = kInfinity;
        hit.triIdx = 0xFFFFFFFFu;
        hit.instIdx = 0xFFFFFFFFu;
    }
    if (scene.extraPrimRes != nullptr) {
        uint32_t extraVisMask = (rays.rayDepthState != nullptr)
                                    ? static_cast<uint32_t>(GetRayVisMask(rays.rayDepthState[rIdx]))
                                    : static_cast<uint32_t>(kVisAll);
        ExtraPrimClosestResult ex = IntersectExtraPrimitivesClosestBVH(
            Ray(ray.o, ray.d, hit.t), rayTime, scene.extraPrimRes, extraVisMask);
        if (ex.primRef != 0xFFFFFFFFu) {
            hit.hit = true;
            hit.t = ex.t;
            hit.triIdx = ex.primRef;
            hit.instIdx = kMediumHitExtraPrimInst;
            hit.u = -1.0f;
            hit.v = 0.0f;
            hit.pError = Vec3f(0.0f);
        }
    }

    Vec3f beta(rays.betaR[rIdx], rays.betaG[rIdx], rays.betaB[rIdx]);
    float betaW = (rays.betaW != nullptr) ? rays.betaW[rIdx] : 0.0f;
    uint32_t rayFlags = UnpackRayFlags(packedPix);
    float prevPdf = rays.prevPdf[rIdx];
    uint32_t prevNOct = rays.prevNOct[rIdx];
    MediumStackRef medRef{rays.medStackIds, rays.medStackMeta, rays.capacity, rIdx};
    uint32_t depthState =
        (rays.rayDepthState != nullptr) ? rays.rayDepthState[rIdx] : PackRayDepthState(depth, 0u);
    uint32_t surfDepth = UnpackSurfaceDepth(depthState);
    uint32_t volDepth = UnpackVolDepth(depthState);
    uint8_t rayVisMask = GetRayVisMask(depthState);
    int32_t stackMedId = LoadTopMediumIdRef(medRef, scene.materials, scene.materialExt);
    float coneWidth = (rays.coneWidth != nullptr) ? rays.coneWidth[rIdx] : 0.0f;
    float coneSpread = (rays.coneSpread != nullptr) ? rays.coneSpread[rIdx] : 0.0f;
    float heroLambda = (rays.heroLambda != nullptr) ? rays.heroLambda[rIdx] : 0.0f;
    uint32_t pathState = (rays.pathState != nullptr) ? rays.pathState[rIdx] : 0u;
    uint32_t prevObjId =
        (rays.prevObjectId != nullptr) ? rays.prevObjectId[rIdx] : kNoLightLinkObjId;

    if (scene.hasAnalyticLights != 0u) {
        AnalyticLightHit ah{};
        if (IntersectAnalyticLightsBVH(scene, Ray(ray.o, ray.d, hit.t), &ah, rayVisMask)) {
            if (scene.mediumCount > 0u && mediumQ.ox != nullptr &&
                RayOverlapsAnyMedium(scene, ray, ah.t, stackMedId)) {
                PushMediumRayItem(mediumQ, ray, prevNOct, prevPdf, packedPix, medRef, depthState,
                                  coneWidth, coneSpread, beta, ah.t, ah.punctualIdx,
                                  kMediumHitAnalyticInst, ah.uv.x, ah.uv.y,
                                  Vec3f(ah.normal.x, ah.normal.y, ah.normal.z), rayTime, heroLambda,
                                  betaW, rays.rayDiff, rIdx, pathState, prevObjId);
            } else {
                ProcessAnalyticLightHit(scene, ray, prevNOct, prevPdf, rayFlags, beta, pix,
                                        depthState, ah, medRef, lightQ, film, heroLambda, betaW,
                                        pathState, prevObjId);
            }
            return;
        }
    }
    if (scene.mediumCount > 0u && mediumQ.ox != nullptr &&
        RayOverlapsAnyMedium(scene, ray, hit.t, stackMedId)) {
        PushMediumRayItem(mediumQ, ray, prevNOct, prevPdf, packedPix, medRef, depthState, coneWidth,
                          coneSpread, beta, hit.t, hit.triIdx, hit.instIdx, hit.u, hit.v,
                          hit.pError, rayTime, heroLambda, betaW, rays.rayDiff, rIdx, pathState,
                          prevObjId);
    } else if (hit.triIdx == 0xFFFFFFFFu) {
        PushMissItem(missQ, ray.d, beta, prevPdf, rayFlags, pix, surfDepth, heroLambda, betaW,
                     ray.o, prevNOct, volDepth, rayVisMask, pathState, prevObjId);
    } else {
        ProcessClosestHitSurface<kTwoLevel, kProceduralPref>(
            scene, ray, prevNOct, prevPdf, rayFlags, beta, pix, depthState, hit.triIdx, hit.instIdx,
            hit.t, hit.u, hit.v, hit.pError, medRef, coneWidth, coneSpread, lightQ, matteQ, glossyQ,
            glassMirrorQ, specialMatQ, film, rayTime, heroLambda, betaW, rays.rayDiff, rIdx,
            pathState, prevObjId);
    }
}

template <bool kTwoLevel, bool kProceduralPref, int kMinBlocks>
__global__ __launch_bounds__(128, kMinBlocks) void TraceClosestHitKernel(
    DeviceSceneView scene, RayQueue::View rays, const uint32_t* sortedRayIdx, uint32_t depth,
    uint32_t sampleIdx, MissQueue::View missQ, HitAreaLightQueue::View lightQ,
    MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
    MaterialEvalQueue::View glassMirrorQ, MaterialEvalQueue::View specialMatQ,
    MediumRayQueue::View mediumQ, FilmBuffer::View film, unsigned long long* totalRays,
    uint32_t* rayCursor, uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin,
    uint32_t* gOverflowCount) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackTMin[kCWBVHSharedStackDepth * kBlockSize];

    ForEachPersistentRay(
        rays.count, rays.capacity, totalRays, rayCursor,
        [&](uint32_t i, uint32_t globalTid, uint32_t stride) {
            uint32_t rIdx = (sortedRayIdx != nullptr) ? sortedRayIdx[i] : i;
            Ray ray(Point3f(rays.ox[rIdx], rays.oy[rIdx], rays.oz[rIdx]),
                    Vec3f(rays.dx[rIdx], rays.dy[rIdx], rays.dz[rIdx]), kInfinity);
            uint32_t packedPix = rays.pixelIdx[rIdx];
            uint32_t pix = UnpackRayPixel(packedPix);
            float rayTime = (rays.rayTime != nullptr) ? rays.rayTime[rIdx] : 0.0f;
            uint32_t alphaHash = HashCombine(pix, HashCombine(sampleIdx, depth * 0x9E3779B9u + 1u));

            RayHit hit;
            AlphaTestData alphaTest{scene.triShading, scene.materials,
                                    scene.textures,   scene.textureCount,
                                    scene.instExtRes, scene.texExtRes,
                                    scene.procRes,    kTwoLevel ? nullptr : scene.passRes};
            uint32_t rayVisMask =
                (rays.rayDepthState != nullptr)
                    ? static_cast<uint32_t>(GetRayVisMask(rays.rayDepthState[rIdx]))
                    : static_cast<uint32_t>(kVisAll);
            if constexpr (kTwoLevel) {
                hit = IntersectTLASShared<false, false>(
                    scene.tlasNodes, scene.instances, scene.bvhNodes, scene.triGeom, ray,
                    sStackBase, sStackMask, kBlockSize, gOverflowBase, gOverflowMaskTMin, globalTid,
                    stride, alphaTest, alphaHash, sStackTMin, scene.triMotion, scene.motionRes,
                    rayTime, gOverflowCount, 0u, rayVisMask);
            } else {
                hit = IntersectCWBVHShared<false, false>(
                    scene.bvhNodes, scene.triGeom, ray, sStackBase, sStackMask, kBlockSize,
                    gOverflowBase, gOverflowMaskTMin, globalTid, stride, alphaTest, alphaHash,
                    sStackTMin, scene.triMotion, rayTime, gOverflowCount, 0u, scene.motionRes,
                    rayVisMask);
            }
            ResolveClosestHitItemImpl<kTwoLevel, kProceduralPref>(
                scene, rays, rIdx, depth, ray, hit, packedPix, pix, rayTime, missQ, lightQ, matteQ,
                glossyQ, glassMirrorQ, specialMatQ, mediumQ, film);
        });
}

template <bool kTwoLevel>
__global__ __launch_bounds__(128, 2) void TraceClosestHitAlphaBvhKernel(
    DeviceSceneView scene, RayQueue::View rays, const uint32_t* sortedRayIdx, uint32_t depth,
    uint32_t sampleIdx, GpuProcRawHit* procRawHits, unsigned long long* totalRays,
    uint32_t* rayCursor, uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin,
    uint32_t* gOverflowCount) {
    if (procRawHits == nullptr) return;
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackTMin[kCWBVHSharedStackDepth * kBlockSize];

    ForEachPersistentRay(
        rays.count, rays.capacity, totalRays, rayCursor,
        [&](uint32_t i, uint32_t globalTid, uint32_t stride) {
            uint32_t rIdx = (sortedRayIdx != nullptr) ? sortedRayIdx[i] : i;
            Ray ray(Point3f(rays.ox[rIdx], rays.oy[rIdx], rays.oz[rIdx]),
                    Vec3f(rays.dx[rIdx], rays.dy[rIdx], rays.dz[rIdx]), kInfinity);
            uint32_t pix = UnpackRayPixel(rays.pixelIdx[rIdx]);
            float rayTime = (rays.rayTime != nullptr) ? rays.rayTime[rIdx] : 0.0f;
            uint32_t alphaHash = HashCombine(pix, HashCombine(sampleIdx, depth * 0x9E3779B9u + 1u));
            AlphaTestData alphaTest{scene.triShading, scene.materials,
                                    scene.textures,   scene.textureCount,
                                    scene.instExtRes, scene.texExtRes,
                                    scene.procRes,    kTwoLevel ? nullptr : scene.passRes};
            uint32_t rayVisMask =
                (rays.rayDepthState != nullptr)
                    ? static_cast<uint32_t>(GetRayVisMask(rays.rayDepthState[rIdx]))
                    : static_cast<uint32_t>(kVisAll);
            RayHit hit;
            if constexpr (kTwoLevel) {
                hit = IntersectTLASShared<false, true>(
                    scene.tlasNodes, scene.instances, scene.bvhNodes, scene.triGeom, ray,
                    sStackBase, sStackMask, kBlockSize, gOverflowBase, gOverflowMaskTMin, globalTid,
                    stride, alphaTest, alphaHash, sStackTMin, scene.triMotion, scene.motionRes,
                    rayTime, gOverflowCount, 0u, rayVisMask);
            } else {
                hit = IntersectCWBVHShared<false, true>(
                    scene.bvhNodes, scene.triGeom, ray, sStackBase, sStackMask, kBlockSize,
                    gOverflowBase, gOverflowMaskTMin, globalTid, stride, alphaTest, alphaHash,
                    sStackTMin, scene.triMotion, rayTime, gOverflowCount, 0u, scene.motionRes,
                    rayVisMask);
            }
            GpuProcRawHit out{};
            out.t = hit.hit ? hit.t : kInfinity;
            out.triIdx = hit.hit ? hit.triIdx : 0xFFFFFFFFu;
            out.instIdx = hit.hit ? hit.instIdx : 0xFFFFFFFFu;
            out.u = hit.u;
            out.v = hit.v;
            out.errX = hit.pError.x;
            out.errY = hit.pError.y;
            out.errZ = hit.pError.z;
            procRawHits[i] = out;
        });
}

template <bool kTwoLevel>
__global__ __launch_bounds__(128, 3) void ResolveClosestHitAlphaKernel(
    DeviceSceneView scene, RayQueue::View rays, const uint32_t* sortedRayIdx, uint32_t depth,
    const GpuProcRawHit* procRawHits, MissQueue::View missQ, HitAreaLightQueue::View lightQ,
    MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
    MaterialEvalQueue::View glassMirrorQ, MaterialEvalQueue::View specialMatQ,
    MediumRayQueue::View mediumQ, FilmBuffer::View film) {
    uint32_t rawCount = *rays.count;
    uint32_t rayCount = (rawCount < rays.capacity) ? rawCount : rays.capacity;
    if (rayCount == 0u || procRawHits == nullptr) return;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < rayCount; i += stride) {
        uint32_t rIdx = (sortedRayIdx != nullptr) ? sortedRayIdx[i] : i;
        Ray ray(Point3f(rays.ox[rIdx], rays.oy[rIdx], rays.oz[rIdx]),
                Vec3f(rays.dx[rIdx], rays.dy[rIdx], rays.dz[rIdx]), kInfinity);
        uint32_t packedPix = rays.pixelIdx[rIdx];
        uint32_t pix = UnpackRayPixel(packedPix);
        float rayTime = (rays.rayTime != nullptr) ? rays.rayTime[rIdx] : 0.0f;
        const GpuProcRawHit rh = procRawHits[i];
        RayHit hit{};
        hit.hit = (rh.triIdx != 0xFFFFFFFFu);
        hit.t = rh.t;
        hit.triIdx = rh.triIdx;
        hit.instIdx = rh.instIdx;
        hit.u = rh.u;
        hit.v = rh.v;
        hit.pError = Vec3f(rh.errX, rh.errY, rh.errZ);
        ResolveClosestHitItemImpl<kTwoLevel, true>(scene, rays, rIdx, depth, ray, hit, packedPix,
                                                   pix, rayTime, missQ, lightQ, matteQ, glossyQ,
                                                   glassMirrorQ, specialMatQ, mediumQ, film);
    }
}

template <bool kTwoLevel, bool kProceduralOpacity, int kMinBlocks>
__global__ __launch_bounds__(128, kMinBlocks) void TraceSssRaysKernel(
    DeviceSceneView scene, SssRayQueue::View sssRays, uint32_t sampleIdx,
    SubsurfaceWalkQueue::View sssWalkQ, unsigned long long* totalRays, uint32_t* rayCursor,
    uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackTMin[kCWBVHSharedStackDepth * kBlockSize];

    ForEachPersistentRay(
        sssRays.count, sssRays.capacity, totalRays, rayCursor,
        [&](uint32_t i, uint32_t globalTid, uint32_t stride) {
            Ray ray(Point3f(sssRays.ox[i], sssRays.oy[i], sssRays.oz[i]),
                    Vec3f(sssRays.dx[i], sssRays.dy[i], sssRays.dz[i]), sssRays.tMax[i]);
            uint32_t targetObjId = sssRays.sssObjId[i];
            float rayTime = (sssRays.rayTime != nullptr) ? sssRays.rayTime[i] : 0.0f;
            uint32_t alphaHash =
                HashCombine(sssRays.pixelIdx[i], HashCombine(sampleIdx, 0x517CC1B7u));
            AlphaTestData alphaTest{scene.triShading, scene.materials,
                                    scene.textures,   scene.textureCount,
                                    scene.instExtRes, scene.texExtRes,
                                    scene.procRes,    kTwoLevel ? nullptr : scene.passRes};

            RayHit hit;
            if constexpr (kTwoLevel) {
                hit = IntersectTLASShared<true, kProceduralOpacity>(
                    scene.tlasNodes, scene.instances, scene.bvhNodes, scene.triGeom, ray,
                    sStackBase, sStackMask, kBlockSize, gOverflowBase, gOverflowMaskTMin, globalTid,
                    stride, alphaTest, alphaHash, sStackTMin, scene.triMotion, scene.motionRes,
                    rayTime, gOverflowCount, targetObjId, kVisSss);
            } else {
                hit = IntersectCWBVHShared<true, kProceduralOpacity>(
                    scene.bvhNodes, scene.triGeom, ray, sStackBase, sStackMask, kBlockSize,
                    gOverflowBase, gOverflowMaskTMin, globalTid, stride, alphaTest, alphaHash,
                    sStackTMin, scene.triMotion, rayTime, gOverflowCount, targetObjId,
                    scene.motionRes, kVisSss);
            }

            auto pushSssWalkFromRay = [&](const Point3f& p, float t, float errDist,
                                          const Normal3f& ng, const Normal3f& ns,
                                          const Vec2f& exitUv, float coneFootprint,
                                          float hitConeWidth, float coneSpread) {
                Point3f entryP(sssRays.entryPx[i], sssRays.entryPy[i], sssRays.entryPz[i]);
                uint32_t entryNOct = sssRays.entryNOct[i];
                Vec3f alb(sssRays.albR[i], sssRays.albG[i], sssRays.albB[i]);
                Vec3f mfp(sssRays.mfpR[i], sssRays.mfpG[i], sssRays.mfpB[i]);
                Vec3f beta(sssRays.betaR[i], sssRays.betaG[i], sssRays.betaB[i]);
                MediumStackRef medRef{sssRays.medStackIds, sssRays.medStackMeta, sssRays.capacity,
                                      i};
                uint32_t depthState = (sssRays.rayDepthState != nullptr)
                                          ? sssRays.rayDepthState[i]
                                          : PackRayDepthState(0u, 0u);
                float heroLambda = (sssRays.heroLambda != nullptr) ? sssRays.heroLambda[i] : 0.0f;
                float betaW = (sssRays.betaW != nullptr) ? sssRays.betaW[i] : 0.0f;
                uint32_t pathState = (sssRays.pathState != nullptr) ? sssRays.pathState[i] : 0u;
                PushSssWalkHit(sssWalkQ, p, t, errDist, -ray.d, ng, ns, entryP, entryNOct, alb, mfp,
                               exitUv, coneFootprint, beta, targetObjId, sssRays.sssMatId[i],
                               sssRays.sssFlags[i], sssRays.pixelIdx[i], medRef, depthState,
                               hitConeWidth, coneSpread, rayTime, heroLambda, betaW, pathState);
            };

            if (scene.extraPrimRes != nullptr) {
                float hitT = hit.hit ? hit.t : ray.tMax;
                Ray spRay(ray.o, ray.d, hitT);
                ExtraPrimHit bestSp{};
                if (IntersectExtraPrimitivesSssBVH(spRay, rayTime, targetObjId, scene.extraPrimRes,
                                                   &bestSp)) {
                    float coneSpread = sssRays.coneSpread[i];
                    float hitConeWidth = sssRays.coneWidth[i] + bestSp.t * coneSpread;
                    pushSssWalkFromRay(bestSp.p, bestSp.t, bestSp.errDist, bestSp.ng, bestSp.ng,
                                       bestSp.uv, hitConeWidth, hitConeWidth, coneSpread);
                    return;
                }
            }

            if (!hit.hit) return;

            float coneSpread = sssRays.coneSpread[i];
            if constexpr (kTwoLevel) {
                SssTriangleHitResolved sssHit{};
                ResolveSssTriangleHitGeomDev<true>(scene, hit.triIdx, hit.instIdx, hit.u, hit.v,
                                                   rayTime, &sssHit);
                float hitConeWidth = sssRays.coneWidth[i] + hit.t * coneSpread;
                float coneFootprint = hitConeWidth * sssHit.coneFootprint /
                                      fmaxf(0.15f, fabsf(Dot(sssHit.ns, -ray.d)));
                pushSssWalkFromRay(sssHit.p, hit.t, sssHit.errDist, sssHit.ng, sssHit.ns, sssHit.uv,
                                   coneFootprint, hitConeWidth, coneSpread);
            } else {
                SssTriangleHitResolved sssHit = ResolveSssTriangleHit<false>(
                    scene, hit.triIdx, hit.instIdx, hit.t, hit.u, hit.v, -ray.d,
                    sssRays.coneWidth[i], coneSpread, rayTime);
                pushSssWalkFromRay(sssHit.p, hit.t, sssHit.errDist, sssHit.ng, sssHit.ns, sssHit.uv,
                                   sssHit.coneFootprint, sssHit.hitConeWidth, coneSpread);
            }
        });
}

PBRT_D Vec3f ComputeMissRgb(const float* __restrict__ rgb2specLut, const Vec3f& le, float weight,
                            float4 beta4, float heroLambda, bool isBounce, float indirectClamp) {
    if (heroLambda != 0.0f) {
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(heroLambda, &sw);
        float4 le4 = EvalRgbSpectrum4(rgb2specLut, le, sw.lambda);
        if (sw.secondaryTerminated) le4 = TerminateSecondary4(le4);
        float4 rad4 = Scale4(Mul4(beta4, le4), weight);
        if (isBounce) rad4 = ClampRadiance4(rad4, indirectClamp);
        return SpectralToLinearRGB4(rad4, heroLambda);
    }
    Vec3f rad = BetaVec3(beta4) * le * weight;
    if (isBounce) rad = ClampRadiance(rad, indirectClamp);
    return rad;
}

PBRT_D void AccumulateMissEmission(const float* __restrict__ rgb2specLut, const Vec3f& le,
                                   float weight, float4 beta4, float heroLambda, bool isBounce,
                                   float indirectClamp, uint32_t pix, bool isDirect, bool isFromVol,
                                   bool isPrimaryVolScatter, FilmBuffer::View film,
                                   uint32_t pathState = 0u, uint32_t lightGroupId = 0u,
                                   bool depositPass = true) {
    Vec3f rgb = ComputeMissRgb(rgb2specLut, le, weight, beta4, heroLambda, isBounce, indirectClamp);
    AddFilmRadiance(film, pix, rgb, isDirect);
    if (depositPass && film.passFilm != nullptr &&
        (film.passFilm->passAovFlags & (kPassAovLightGroups | kPassAovLpe)) != 0u) {
        float fw = (film.curFilterWeight != nullptr) ? film.curFilterWeight[pix] : 1.0f;
        DepositPassRadianceFromPathDev(film.passFilm, fw, pix, rgb, UnpackLpeState(pathState),
                                       kLpeLightEnv, lightGroupId);
    }
    if (isFromVol) {
        AddFilmVolumeRadiance(film, pix, rgb, isPrimaryVolScatter);
    }
}

PBRT_D_NOINLINE void EvalMissInfiniteAndSun(
    const GpuInfiniteLight* __restrict__ infiniteLights, uint32_t infiniteLightCount,
    const GpuPortalLight* __restrict__ portals, uint32_t portalCount,
    const GpuSunDisk* __restrict__ sunDisk, const float* __restrict__ rgb2specLut, float probEnv,
    float probSunDisk, const Vec3f& dir, const Point3f& prevO, const Normal3f& prevN,
    bool hasPrevNormal, bool applyMis, float prevPdf, float4 beta4, float heroLambda, bool isBounce,
    float indirectClamp, uint32_t pix, bool isDirect, bool isFromVol, bool isPrimaryVolScatter,
    FilmBuffer::View film, const GpuPassResources* passRes, uint8_t rayVisMask,
    uint32_t prevObjId = kNoLightLinkObjId, uint32_t pathState = 0u) {
    const bool wantPassDeposit =
        (film.passFilm != nullptr) &&
        ((film.passFilm->passAovFlags & (kPassAovLightGroups | kPassAovLpe)) != 0u);
    if (infiniteLights != nullptr && infiniteLightCount > 0u) {
        Vec3f le(0.0f);
        if (passRes != nullptr &&
            (passRes->passFlags & (kPassFlagHasLightVis | kPassFlagHasLightLinks)) != 0u) {
            for (uint32_t k = 0u; k < infiniteLightCount; ++k) {
                if (IsInfiniteLightVisible(passRes, k, rayVisMask) &&
                    IsInfiniteLightLinked(passRes, prevObjId, k)) {
                    le += EvalSingleInfiniteLight(infiniteLights[k], dir);
                }
            }
        } else {
            le = EvalAllInfiniteLightsList(infiniteLights, infiniteLightCount, dir);
        }
        if (MaxComponent(le) > 0.0f) {
            float weight = 1.0f;
            if (applyMis && probEnv > 0.0f) {
                float envPdf = (portalCount > 0u && portals != nullptr)
                                   ? InfiniteLightsPdfWithPortalsList(
                                         infiniteLights, infiniteLightCount, portals, portalCount,
                                         prevO, prevN, hasPrevNormal, dir)
                                   : InfiniteLightsPdfList(infiniteLights, infiniteLightCount, dir);
                weight = PowerHeuristic(1, prevPdf, 1, envPdf * probEnv);
            }
            if (!wantPassDeposit || infiniteLightCount == 1u) {
                uint32_t envGrp = GetInfiniteLightGroup(passRes, 0u);
                AccumulateMissEmission(rgb2specLut, le, weight, beta4, heroLambda, isBounce,
                                       indirectClamp, pix, isDirect, isFromVol, isPrimaryVolScatter,
                                       film, pathState, envGrp, wantPassDeposit);
            } else {
                AccumulateMissEmission(rgb2specLut, le, weight, beta4, heroLambda, isBounce,
                                       indirectClamp, pix, isDirect, isFromVol, isPrimaryVolScatter,
                                       film, pathState, 0u, false);
                float clampScale = 1.0f;
                if (isBounce && indirectClamp > 0.0f) {
                    Vec3f unclampedTot =
                        ComputeMissRgb(rgb2specLut, le, weight, beta4, heroLambda, false, 0.0f);
                    Vec3f clampedTot = ComputeMissRgb(rgb2specLut, le, weight, beta4, heroLambda,
                                                      true, indirectClamp);
                    float uLum = Luminance(unclampedTot);
                    float cLum = Luminance(clampedTot);
                    if (uLum > 1e-12f && cLum < uLum) {
                        clampScale = cLum / uLum;
                    }
                }
                float fw = (film.curFilterWeight != nullptr) ? film.curFilterWeight[pix] : 1.0f;
                uint8_t lpeS = UnpackLpeState(pathState);
                for (uint32_t k = 0u; k < infiniteLightCount; ++k) {
                    if (!IsInfiniteLightVisible(passRes, k, rayVisMask) ||
                        !IsInfiniteLightLinked(passRes, prevObjId, k)) {
                        continue;
                    }
                    Vec3f lek = EvalSingleInfiniteLight(infiniteLights[k], dir);
                    if (MaxComponent(lek) <= 0.0f) continue;
                    Vec3f rgbK =
                        ComputeMissRgb(rgb2specLut, lek, weight, beta4, heroLambda, false, 0.0f) *
                        clampScale;
                    DepositPassRadianceFromPathDev(film.passFilm, fw, pix, rgbK, lpeS, kLpeLightEnv,
                                                   GetInfiniteLightGroup(passRes, k));
                }
            }
        }
    }
    if (sunDisk != nullptr && sunDisk->enabled != 0u &&
        IsInfiniteLightVisible(passRes, 0u, rayVisMask) &&
        IsInfiniteLightLinked(passRes, prevObjId, 0u)) {
        Vec3f sunLe = EvalSunDiskRadiance(*sunDisk, dir);
        if (MaxComponent(sunLe) > 0.0f) {
            float weight = 1.0f;
            if (applyMis && probSunDisk > 0.0f) {
                float sunPdf = SunDiskPdf(*sunDisk, dir) * probSunDisk;
                weight = PowerHeuristic(1, prevPdf, 1, sunPdf);
            }
            AccumulateMissEmission(rgb2specLut, sunLe, weight, beta4, heroLambda, isBounce,
                                   indirectClamp, pix, isDirect, isFromVol, isPrimaryVolScatter,
                                   film, pathState, GetInfiniteLightGroup(passRes, 0u),
                                   wantPassDeposit);
        }
    }
}

__global__ __launch_bounds__(128, 6) void HandleMissRaysKernel(DeviceSceneView scene,
                                                               MissQueue::View missQ,
                                                               uint32_t depth, float indirectClamp,
                                                               FilmBuffer::View film,
                                                               bool suppressPrimaryEnv) {
    if (!SceneHasInfiniteOrSunLight(scene)) return;
    uint32_t rawCount = *missQ.count;
    uint32_t count = (rawCount < missQ.capacity) ? rawCount : missQ.capacity;
    if (count == 0u) return;

    (void)depth;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t flags = missQ.flags[i];
        uint32_t surfDepth = UnpackHitSurfaceDepth(flags);
        uint32_t volDepth = UnpackHitVolDepth(flags);
        uint8_t rayVisMask = UnpackHitRayVisMask(flags);
        bool isFromVol = ((flags & kPixelFlagMediumScatter) != 0u) || (volDepth > 0u);
        bool isBounce = (surfDepth > 0u) || isFromVol;
        if (suppressPrimaryEnv && !isBounce) continue;
        bool isDirect = (surfDepth == 0u && volDepth <= 1u) || (surfDepth == 1u && volDepth == 0u);
        bool isPrimaryVolScatter = (surfDepth == 0u && volDepth == 1u);
        if (surfDepth > 0u && (flags & kPixelFlagRestirHandled) != 0u) continue;
        Vec3f dir(missQ.dx[i], missQ.dy[i], missQ.dz[i]);
        Vec3f beta(missQ.betaR[i], missQ.betaG[i], missQ.betaB[i]);
        float betaW = (missQ.betaW != nullptr) ? missQ.betaW[i] : 0.0f;
        float heroLambda = (missQ.heroLambda != nullptr) ? missQ.heroLambda[i] : 0.0f;
        float4 beta4 = MakeBeta4(beta, betaW);
        bool isSpec = (flags & kPixelFlagSpecular) != 0u;
        bool applyMis = isBounce && !isSpec;
        Point3f prevO(0.0f);
        Normal3f prevN(0.0f, 1.0f, 0.0f);
        bool hasPrevNormal = false;
        if (missQ.prevOx != nullptr) {
            prevO = Point3f(missQ.prevOx[i], missQ.prevOy[i], missQ.prevOz[i]);
            hasPrevNormal = (flags & (kPixelFlagMediumScatter | kPixelFlagTwoSided)) == 0u;
            if (hasPrevNormal) {
                prevN = DecodeOctNormal(missQ.prevNOct[i]);
            }
        }
        uint32_t linkObjId = (surfDepth > 0u && missQ.prevObjectId != nullptr)
                                 ? missQ.prevObjectId[i]
                                 : kNoLightLinkObjId;
        uint32_t missPathState = (missQ.pathState != nullptr) ? missQ.pathState[i] : 0u;
        EvalMissInfiniteAndSun(scene.infiniteLights, scene.infiniteLightCount, scene.portals,
                               scene.portalCount, scene.sunDisk, scene.rgb2specLut, scene.probEnv,
                               scene.probSunDisk, dir, prevO, prevN, hasPrevNormal, applyMis,
                               missQ.prevPdf[i], beta4, heroLambda, isBounce, indirectClamp,
                               missQ.pixelIdx[i], isDirect, isFromVol, isPrimaryVolScatter, film,
                               scene.passRes, rayVisMask, linkObjId, missPathState);
    }
}

PBRT_D_NOINLINE void DepositAreaLightPassRadianceDev(const GpuPassFilmView* pf,
                                                     const float* curFilterWeight,
                                                     const GpuPassResources* passRes,
                                                     const uint32_t* pathStateArr, uint32_t idx,
                                                     uint32_t lid, uint32_t pix, Vec3f outRgb) {
    if (pf == nullptr) return;
    bool isAnalytic = (lid & kHitLightAnalyticFlag) != 0u;
    uint32_t groupId = isAnalytic ? GetPunctualLightGroup(passRes, lid & ~kHitLightAnalyticFlag)
                                  : GetAreaLightGroup(passRes, lid);
    uint8_t lightSym = isAnalytic ? kLpeLightPunctual : kLpeLightArea;
    uint8_t curLpeState = (pathStateArr != nullptr) ? UnpackLpeState(pathStateArr[idx]) : 0u;
    float fw = (curFilterWeight != nullptr) ? curFilterWeight[pix] : 1.0f;
    DepositPassRadianceFromPathDev(pf, fw, pix, outRgb, curLpeState, lightSym, groupId);
}

__global__ __launch_bounds__(128, 6) void HandleAreaLightHitsKernel(DeviceSceneView scene,
                                                                    HitAreaLightQueue::View lightQ,
                                                                    uint32_t depth,
                                                                    float indirectClamp,
                                                                    FilmBuffer::View film) {
    uint32_t rawCount = *lightQ.count;
    uint32_t count = (rawCount < lightQ.capacity) ? rawCount : lightQ.capacity;
    if (count == 0u) return;

    (void)depth;
    float pArea = scene.probLightBvh;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t flags = lightQ.flags[i];
        uint32_t surfDepth = UnpackHitSurfaceDepth(flags);
        uint32_t volDepth = UnpackHitVolDepth(flags);
        uint8_t rayVisMask = UnpackHitRayVisMask(flags);
        bool isFromVol = ((flags & kPixelFlagMediumScatter) != 0u) || (volDepth > 0u);
        bool isBounce = (surfDepth > 0u) || isFromVol;
        bool isDirect = (surfDepth == 0u && volDepth <= 1u) || (surfDepth == 1u && volDepth == 0u);
        bool isPrimaryVolScatter = (surfDepth == 0u && volDepth == 1u);
        if (surfDepth > 0u && (flags & kPixelFlagRestirHandled) != 0u) continue;
        if (surfDepth >= 2u && (flags & kPixelFlagSpecular) != 0u && lightQ.prevPdf[i] < 0.0f) {
            continue;
        }
        uint32_t lid = lightQ.lightId[i];
        uint32_t linkObjId = (surfDepth > 0u && lightQ.prevObjectId != nullptr)
                                 ? lightQ.prevObjectId[i]
                                 : kNoLightLinkObjId;

        Vec3f rad(0.0f);
        Vec3f texCol(1.0f);
        bool hasTexCol = false;
        bool isScalarTex = false;
        int32_t lightSpdId = -1;
        float weight = 1.0f;

        if ((lid & kHitLightAnalyticFlag) != 0u) {
            uint32_t pIdx = lid & ~kHitLightAnalyticFlag;
            if (pIdx >= scene.punctualLightCount || scene.punctualLights == nullptr) continue;
            if (!IsPunctualLightVisible(scene.passRes, pIdx, rayVisMask)) continue;
            if (!IsPunctualLightLinked(scene.passRes, linkObjId, pIdx)) continue;
            const GpuPunctualLight pl = scene.punctualLights[pIdx];
            auto type = static_cast<PunctualLightType>(pl.type);
            Vec3f wi(lightQ.dirX[i], lightQ.dirY[i], lightQ.dirZ[i]);
            if (type == PunctualLightType::kDisk || type == PunctualLightType::kQuad) {
                Normal3f ln = (type == PunctualLightType::kQuad)
                                  ? QuadLightNormal(pl)
                                  : Normal3f(Normalize(pl.direction));
                bool doubleSided = (pl.flags & kPunctualFlagDoubleSided) != 0u;
                float dotL = Dot(ln, -wi);
                if (!doubleSided && dotL <= 0.0f) continue;
            }
            if (pl.ProfileTexId() >= 0 &&
                static_cast<uint32_t>(pl.ProfileTexId()) < scene.textureCount) {
                if (type == PunctualLightType::kSphere || type == PunctualLightType::kDisk) {
                    texCol = EvalPhotometricProfile(pl, -wi, scene.textures, scene.textureCount);
                    hasTexCol = true;
                    isScalarTex = ((pl.flags & kPunctualFlagScalarProfile) != 0u);
                } else if (type == PunctualLightType::kQuad) {
                    int32_t tid = pl.ProfileTexId();
                    if ((pl.flags & kPunctualFlagScalarProfile) != 0u) {
                        texCol =
                            Vec3f(tex2D<float>(scene.textures[tid], lightQ.uvX[i], lightQ.uvY[i]));
                        isScalarTex = true;
                    } else {
                        float4 c = tex2D<float4>(scene.textures[tid], lightQ.uvX[i], lightQ.uvY[i]);
                        texCol = Vec3f(c.x, c.y, c.z);
                    }
                    hasTexCol = true;
                }
            }
            rad = pl.colorIntensity * texCol;
            lightSpdId = pl.spdId;
            if (Luminance(rad) <= 0.0f && (lightSpdId < 0 || Luminance(texCol) <= 0.0f)) continue;

            if (isBounce && (flags & kPixelFlagSpecular) == 0u && scene.lightNodeCount > 0u) {
                Point3f prevO(lightQ.prevOx[i], lightQ.prevOy[i], lightQ.prevOz[i]);
                Normal3f prevN = DecodeOctNormal(lightQ.prevNOct[i]);
                bool hasPrevNormal = (flags & (kPixelFlagMediumScatter | kPixelFlagTwoSided)) == 0u;
                float pmf =
                    LightBVHPmfPunctual(scene.lightNodes, scene.punctualLights,
                                        scene.lightNodeCount, prevO, prevN, hasPrevNormal, pIdx);
                float solidPdf = AnalyticLightSolidAnglePdf(pl, prevO, wi);
                float lightPdf = pmf * pArea * solidPdf;
                weight = PowerHeuristic(1, lightQ.prevPdf[i], 1, lightPdf);
            }
        } else {
            if (lid >= scene.lightCount || scene.lights == nullptr) continue;
            if (!IsAreaLightVisible(scene.passRes, lid, rayVisMask)) continue;
            if (!IsAreaLightLinked(scene.passRes, linkObjId, lid)) continue;
            const GpuAreaLight light = scene.lights[lid];
            Vec3f wi(lightQ.dirX[i], lightQ.dirY[i], lightQ.dirZ[i]);
            float dotLight = Dot(light.normal, -wi);
            float cosLight = light.IsDoubleSided() ? fabsf(dotLight) : dotLight;
            if (cosLight <= 0.0f) continue;

            float b1 = lightQ.uvX[i];
            float b2 = lightQ.uvY[i];
            float b0 = 1.0f - b1 - b2;
            Vec2f triUv = b0 * light.uv0 + b1 * light.uv1 + b2 * light.uv2;

            rad = light.radiance;
            lightSpdId = light.spdId;
            if (light.emissiveTexId >= 0 &&
                static_cast<uint32_t>(light.emissiveTexId) < scene.textureCount) {
                float4 emTex = SampleTexDev(scene, light.emissiveTexId, triUv.x, triUv.y);
                texCol = Vec3f(emTex.x, emTex.y, emTex.z);
                hasTexCol = true;
                rad *= texCol;
            }
            if (Luminance(rad) <= 0.0f && lightSpdId < 0) continue;

            if (isBounce && (flags & kPixelFlagSpecular) == 0u && scene.lightNodeCount > 0u) {
                Point3f prevO(lightQ.prevOx[i], lightQ.prevOy[i], lightQ.prevOz[i]);
                Normal3f prevN = DecodeOctNormal(lightQ.prevNOct[i]);
                bool hasPrevNormal = (flags & (kPixelFlagMediumScatter | kPixelFlagTwoSided)) == 0u;
                float pmf = LightBVHPmf(scene.lightNodes, scene.lights, scene.lightNodeCount, prevO,
                                        prevN, hasPrevNormal, lid);
                float texPdf = 1.0f;
                if (light.distId >= 0 && scene.lightAliasEntries != nullptr &&
                    scene.lightAliasDescs != nullptr &&
                    static_cast<uint32_t>(light.distId) < scene.lightAliasDescCount) {
                    Vec2f uSquare = InvertUniformTriangle(b0, b1);
                    texPdf = AliasTable2DPdf(scene.lightAliasEntries,
                                             scene.lightAliasDescs[light.distId], uSquare);
                }
                float dist = lightQ.hitDist[i];
                float lightPdf =
                    pmf * pArea * (texPdf * dist * dist) / (fmaxf(light.area, 1e-10f) * cosLight);
                weight = PowerHeuristic(1, lightQ.prevPdf[i], 1, lightPdf);
            }
        }

        Vec3f beta(lightQ.betaR[i], lightQ.betaG[i], lightQ.betaB[i]);
        float betaW = (lightQ.betaW != nullptr) ? lightQ.betaW[i] : 0.0f;
        float heroLambda = (lightQ.heroLambda != nullptr) ? lightQ.heroLambda[i] : 0.0f;
        Vec3f outRgb(0.0f);
        if (heroLambda != 0.0f) {
            float4 le4 = EvalRgbOrSpd4(scene, rad, lightSpdId, heroLambda);
            if (lightSpdId >= 0 && hasTexCol) {
                le4 = isScalarTex ? Scale4(le4, texCol.x)
                                  : Mul4(le4, EvalRgbOrSpd4(scene, texCol, -1, heroLambda));
            }
            float4 contrib4 = Scale4(Mul4(MakeBeta4(beta, betaW), le4), weight);
            if (isBounce) contrib4 = ClampRadiance4(contrib4, indirectClamp);
            outRgb = SpectralToLinearRGB4(contrib4, heroLambda);
        } else {
            Vec3f contrib = beta * rad * weight;
            if (isBounce) contrib = ClampRadiance(contrib, indirectClamp);
            outRgb = contrib;
        }
        AddFilmRadiance(film, lightQ.pixelIdx[i], outRgb, isDirect);
        if (film.passFilm != nullptr &&
            (film.passFilm->passAovFlags & (kPassAovLightGroups | kPassAovLpe)) != 0u) {
            DepositAreaLightPassRadianceDev(film.passFilm, film.curFilterWeight, scene.passRes,
                                            lightQ.pathState, i, lid, lightQ.pixelIdx[i], outRgb);
        }
        if (isFromVol) {
            AddFilmVolumeRadiance(film, lightQ.pixelIdx[i], outRgb, isPrimaryVolScatter);
        }
    }
}

template <bool kTwoLevel, bool kProceduralOpacity, bool kShadowLink>
__device__ __forceinline__ void
TraceShadowRaysImpl(DeviceSceneView scene, ShadowRayQueue::View shadowQ, uint32_t sampleIdx,
                    FilmBuffer::View film, unsigned long long* totalRays, uint32_t* rayCursor,
                    uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount,
                    uint32_t* sStackBase, uint16_t* sStackMask, uint8_t* restirOccluded) {
    ForEachPersistentRay(
        shadowQ.count, shadowQ.capacity, totalRays, rayCursor,
        [&](uint32_t i, uint32_t globalTid, uint32_t stride) {
            Ray ray(Point3f(shadowQ.ox[i], shadowQ.oy[i], shadowQ.oz[i]),
                    Vec3f(shadowQ.dx[i], shadowQ.dy[i], shadowQ.dz[i]), shadowQ.tMax[i]);
            float rayTime = (shadowQ.rayTime != nullptr) ? shadowQ.rayTime[i] : 0.0f;
            uint32_t alphaHash =
                HashCombine(shadowQ.pixelIdx[i], HashCombine(sampleIdx, 0x9E3779B9u));
            AlphaTestData alphaTest{scene.triShading,   scene.materials,  scene.textures,
                                    scene.textureCount, scene.instExtRes, scene.texExtRes,
                                    scene.procRes,      scene.passRes};
            uint64_t shMask = kDefaultLinkMask;
            if constexpr (kShadowLink) {
                shMask = (shadowQ.shadowLinkMask != nullptr) ? shadowQ.shadowLinkMask[i]
                                                             : kDefaultLinkMask;
            }
            bool occ = false;
            if constexpr (kTwoLevel) {
                occ = OccludedTLASShared<kProceduralOpacity, kShadowLink>(
                    scene.tlasNodes, scene.instances, scene.bvhNodes, scene.triGeom, ray,
                    sStackBase, sStackMask, kBlockSize, gOverflowBase, gOverflowMaskTMin, globalTid,
                    stride, alphaTest, alphaHash, scene.triMotion, scene.motionRes, rayTime,
                    gOverflowCount, kVisShadow, shMask);
            } else {
                occ = OccludedCWBVHShared<kProceduralOpacity, kShadowLink>(
                    scene.bvhNodes, scene.triGeom, ray, sStackBase, sStackMask, kBlockSize,
                    gOverflowBase, gOverflowMaskTMin, globalTid, stride, alphaTest, alphaHash,
                    scene.triMotion, rayTime, gOverflowCount, scene.motionRes, kVisShadow, shMask);
            }
            if (!occ && scene.extraPrimRes != nullptr) {
                if constexpr (kShadowLink) {
                    occ = OccludedExtraPrimitivesShadowLinkBVH(ray, rayTime, scene.extraPrimRes,
                                                               kVisShadow, scene.passRes, shMask);
                } else {
                    occ = OccludedExtraPrimitivesBVH(ray, rayTime, scene.extraPrimRes, kVisShadow);
                }
            }
            if (!occ && scene.hasAnalyticLights != 0u) {
                occ = OccludedAnalyticLightsBVH(scene, ray);
            }
            FinalizeShadowVisibility<false>(scene, shadowQ, i, film, restirOccluded, occ, ray,
                                            alphaHash, rayTime);
        });
}

template <bool kTwoLevel, bool kProceduralOpacity, bool kShadowLink, int kMinBlocks>
__global__ __launch_bounds__(128, kMinBlocks) void TraceShadowRaysKernel(
    DeviceSceneView scene, ShadowRayQueue::View shadowQ, uint32_t sampleIdx, FilmBuffer::View film,
    unsigned long long* totalRays, uint32_t* rayCursor, uint32_t* gOverflowBase,
    uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount, uint8_t* restirOccluded) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    TraceShadowRaysImpl<kTwoLevel, kProceduralOpacity, kShadowLink>(
        scene, shadowQ, sampleIdx, film, totalRays, rayCursor, gOverflowBase, gOverflowMaskTMin,
        gOverflowCount, sStackBase, sStackMask, restirOccluded);
}

template <bool kTwoLevel, bool kShadowLink = false>
__device__ __forceinline__ ShadowCrossingResult StepShadowInterfaceCrossingImpl(
    const DeviceSceneView& scene, const Ray& segRay, RayHit hit, uint32_t alphaHash,
    uint32_t crossing, float rayTime, float heroLambda, const uint8_t* restirOccluded,
    float4& totalTr4, Point3f& curO, float& remT, MediumStack& curStack,
    uint64_t shadowLinkMask = kDefaultLinkMask) {
    if (!hit.hit) {
        hit.t = remT;
    }
    if (scene.extraPrimRes != nullptr) {
        ExtraPrimClosestResult ex{};
        if constexpr (kShadowLink) {
            ex = IntersectExtraPrimitivesClosestShadowLinkBVH(Ray(curO, segRay.d, hit.t), rayTime,
                                                              scene.extraPrimRes, kVisShadow,
                                                              scene.passRes, shadowLinkMask);
        } else {
            (void)shadowLinkMask;
            ex = IntersectExtraPrimitivesClosestBVH(Ray(curO, segRay.d, hit.t), rayTime,
                                                    scene.extraPrimRes, kVisShadow);
        }
        if (ex.primRef != 0xFFFFFFFFu) {
            hit.hit = true;
            hit.t = ex.t;
            hit.triIdx = ex.primRef;
            hit.instIdx = kMediumHitExtraPrimInst;
        }
    }
    if (scene.hasAnalyticLights != 0u &&
        OccludedAnalyticLightsBVH(scene, Ray(curO, segRay.d, hit.t))) {
        return ShadowCrossingResult::kOccluded;
    }
    if (restirOccluded == nullptr) {
        uint32_t segSeed = alphaHash ^ (crossing * 0x9E3779B9u);
        totalTr4 =
            Mul4(totalTr4, EvalShadowSegmentTransmittance4(scene, Ray(curO, segRay.d, hit.t),
                                                           curStack, segSeed, heroLambda, rayTime));
        if (MaxComponent4(totalTr4) < 1e-5f) {
            return ShadowCrossingResult::kOccluded;
        }
    }
    if (!hit.hit) {
        return ShadowCrossingResult::kReachedLight;
    }
    return AdvanceShadowInterfaceCrossing<kTwoLevel>(scene, hit.triIdx, hit.instIdx, hit.u, hit.v,
                                                     segRay.d, hit.t, rayTime, curO, remT,
                                                     curStack);
}

template <bool kTwoLevel, bool kShadowLink, int kMinBlocks>
__global__ __launch_bounds__(128, kMinBlocks) void TraceShadowRaysInterfaceKernel(
    DeviceSceneView scene, ShadowRayQueue::View shadowQ, uint32_t sampleIdx, FilmBuffer::View film,
    unsigned long long* totalRays, uint32_t* rayCursor, uint32_t* gOverflowBase,
    uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount, uint8_t* restirOccluded) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackTMin[kCWBVHSharedStackDepth * kBlockSize];

    ForEachPersistentRay(
        shadowQ.count, shadowQ.capacity, totalRays, rayCursor,
        [&](uint32_t i, uint32_t globalTid, uint32_t stride) {
            Point3f curO(shadowQ.ox[i], shadowQ.oy[i], shadowQ.oz[i]);
            Vec3f dir(shadowQ.dx[i], shadowQ.dy[i], shadowQ.dz[i]);
            float remT = shadowQ.tMax[i];
            float rayTime = (shadowQ.rayTime != nullptr) ? shadowQ.rayTime[i] : 0.0f;
            float heroLambda = (shadowQ.heroLambda != nullptr) ? shadowQ.heroLambda[i] : 0.0f;
            uint32_t alphaHash =
                HashCombine(shadowQ.pixelIdx[i], HashCombine(sampleIdx, 0x9E3779B9u));

            MediumStack curStack =
                LoadMediumStack(shadowQ.medStackIds, shadowQ.medStackMeta, shadowQ.capacity, i);
            float4 totalTr4 = (heroLambda == 0.0f)
                                  ? make_float4(1.0f, 1.0f, 1.0f, 0.0f)
                                  : ((heroLambda < 0.0f) ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                                                         : make_float4(1.0f, 1.0f, 1.0f, 1.0f));
            bool occ = true;
            uint64_t shMask = kDefaultLinkMask;
            if constexpr (kShadowLink) {
                shMask = (shadowQ.shadowLinkMask != nullptr) ? shadowQ.shadowLinkMask[i]
                                                             : kDefaultLinkMask;
            }

            for (uint32_t crossing = 0u; crossing < kMaxInterfacePassThrough; ++crossing) {
                Ray segRay(curO, dir, remT);
                RayHit hit;
                AlphaTestData alphaTest{scene.triShading,   scene.materials,  scene.textures,
                                        scene.textureCount, scene.instExtRes, scene.texExtRes,
                                        scene.procRes,      scene.passRes};
                if constexpr (kTwoLevel) {
                    hit = IntersectTLASShared<false, false, kShadowLink>(
                        scene.tlasNodes, scene.instances, scene.bvhNodes, scene.triGeom, segRay,
                        sStackBase, sStackMask, kBlockSize, gOverflowBase, gOverflowMaskTMin,
                        globalTid, stride, alphaTest, alphaHash, sStackTMin, scene.triMotion,
                        scene.motionRes, rayTime, gOverflowCount, 0u, kVisShadow, shMask);
                } else {
                    hit = IntersectCWBVHShared<false, false, kShadowLink>(
                        scene.bvhNodes, scene.triGeom, segRay, sStackBase, sStackMask, kBlockSize,
                        gOverflowBase, gOverflowMaskTMin, globalTid, stride, alphaTest, alphaHash,
                        sStackTMin, scene.triMotion, rayTime, gOverflowCount, 0u, scene.motionRes,
                        kVisShadow, shMask);
                }
                ShadowCrossingResult cr = StepShadowInterfaceCrossingImpl<kTwoLevel, kShadowLink>(
                    scene, segRay, hit, alphaHash, crossing, rayTime, heroLambda, restirOccluded,
                    totalTr4, curO, remT, curStack, shMask);
                if (cr != ShadowCrossingResult::kContinue) {
                    occ = (cr != ShadowCrossingResult::kReachedLight);
                    break;
                }
            }

            FinalizeShadowVisibility<true>(scene, shadowQ, i, film, restirOccluded, occ,
                                           Ray(curO, dir, remT), alphaHash, rayTime, heroLambda,
                                           totalTr4);
        });
}

__global__ __launch_bounds__(128,
                             4) void InitShadowIfcAlphaKernel(ShadowRayQueue::View shadowQ,
                                                              GpuProcShadowIfcState* procShadowIfc,
                                                              unsigned long long* totalRays) {
    uint32_t rawCount = *shadowQ.count;
    uint32_t count = (rawCount < shadowQ.capacity) ? rawCount : shadowQ.capacity;
    if (blockIdx.x == 0u && threadIdx.x == 0u && count > 0u) {
        atomicAdd(totalRays, static_cast<unsigned long long>(count));
    }
    if (count == 0u || procShadowIfc == nullptr) return;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        float heroLambda = (shadowQ.heroLambda != nullptr) ? shadowQ.heroLambda[i] : 0.0f;
        GpuProcShadowIfcState st{};
        st.curOx = shadowQ.ox[i];
        st.curOy = shadowQ.oy[i];
        st.curOz = shadowQ.oz[i];
        st.remT = shadowQ.tMax[i];
        st.totalTr4 = (heroLambda == 0.0f)
                          ? make_float4(1.0f, 1.0f, 1.0f, 0.0f)
                          : ((heroLambda < 0.0f) ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                                                 : make_float4(1.0f, 1.0f, 1.0f, 1.0f));
        st.curStack =
            LoadMediumStack(shadowQ.medStackIds, shadowQ.medStackMeta, shadowQ.capacity, i);
        st.active = 1u;
        procShadowIfc[i] = st;
    }
}

template <bool kTwoLevel>
__global__ __launch_bounds__(128, 2) void TraceShadowIfcAlphaBvhKernel(
    DeviceSceneView scene, ShadowRayQueue::View shadowQ, const GpuProcShadowIfcState* procShadowIfc,
    GpuProcRawHit* procRawHits, uint32_t sampleIdx, uint32_t* gOverflowBase,
    uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackTMin[kCWBVHSharedStackDepth * kBlockSize];

    uint32_t rawCount = *shadowQ.count;
    uint32_t count = (rawCount < shadowQ.capacity) ? rawCount : shadowQ.capacity;
    if (count == 0u || procShadowIfc == nullptr || procRawHits == nullptr) return;
    uint32_t globalTid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = globalTid; i < count; i += stride) {
        const GpuProcShadowIfcState st = procShadowIfc[i];
        if (st.active == 0u) continue;
        Ray segRay(Point3f(st.curOx, st.curOy, st.curOz),
                   Vec3f(shadowQ.dx[i], shadowQ.dy[i], shadowQ.dz[i]), st.remT);
        float rayTime = (shadowQ.rayTime != nullptr) ? shadowQ.rayTime[i] : 0.0f;
        uint32_t alphaHash = HashCombine(shadowQ.pixelIdx[i], HashCombine(sampleIdx, 0x9E3779B9u));
        AlphaTestData alphaTest{scene.triShading,   scene.materials,  scene.textures,
                                scene.textureCount, scene.instExtRes, scene.texExtRes,
                                scene.procRes,      scene.passRes};
        uint64_t shMask =
            (shadowQ.shadowLinkMask != nullptr) ? shadowQ.shadowLinkMask[i] : kDefaultLinkMask;
        RayHit hit;
        if constexpr (kTwoLevel) {
            hit = IntersectTLASShared<false, true, true>(
                scene.tlasNodes, scene.instances, scene.bvhNodes, scene.triGeom, segRay, sStackBase,
                sStackMask, kBlockSize, gOverflowBase, gOverflowMaskTMin, globalTid, stride,
                alphaTest, alphaHash, sStackTMin, scene.triMotion, scene.motionRes, rayTime,
                gOverflowCount, 0u, kVisShadow, shMask);
        } else {
            hit = IntersectCWBVHShared<false, true, true>(
                scene.bvhNodes, scene.triGeom, segRay, sStackBase, sStackMask, kBlockSize,
                gOverflowBase, gOverflowMaskTMin, globalTid, stride, alphaTest, alphaHash,
                sStackTMin, scene.triMotion, rayTime, gOverflowCount, 0u, scene.motionRes,
                kVisShadow, shMask);
        }
        GpuProcRawHit out{};
        out.t = hit.hit ? hit.t : kInfinity;
        out.triIdx = hit.hit ? hit.triIdx : 0xFFFFFFFFu;
        out.instIdx = hit.hit ? hit.instIdx : 0xFFFFFFFFu;
        out.u = hit.u;
        out.v = hit.v;
        procRawHits[i] = out;
    }
}

template <bool kTwoLevel>
__global__ __launch_bounds__(128, 3) void AdvanceShadowIfcAlphaKernel(
    DeviceSceneView scene, ShadowRayQueue::View shadowQ, GpuProcShadowIfcState* procShadowIfc,
    const GpuProcRawHit* procRawHits, uint32_t sampleIdx, uint32_t crossing, bool isLastCrossing,
    FilmBuffer::View film, uint8_t* restirOccluded) {
    uint32_t rawCount = *shadowQ.count;
    uint32_t count = (rawCount < shadowQ.capacity) ? rawCount : shadowQ.capacity;
    if (count == 0u || procShadowIfc == nullptr || procRawHits == nullptr) return;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        GpuProcShadowIfcState st = procShadowIfc[i];
        if (st.active == 0u) continue;
        Point3f curO(st.curOx, st.curOy, st.curOz);
        Vec3f dir(shadowQ.dx[i], shadowQ.dy[i], shadowQ.dz[i]);
        float remT = st.remT;
        float rayTime = (shadowQ.rayTime != nullptr) ? shadowQ.rayTime[i] : 0.0f;
        float heroLambda = (shadowQ.heroLambda != nullptr) ? shadowQ.heroLambda[i] : 0.0f;
        uint32_t alphaHash = HashCombine(shadowQ.pixelIdx[i], HashCombine(sampleIdx, 0x9E3779B9u));
        const GpuProcRawHit rh = procRawHits[i];
        RayHit hit{};
        hit.hit = (rh.triIdx != 0xFFFFFFFFu);
        hit.t = rh.t;
        hit.triIdx = rh.triIdx;
        hit.instIdx = rh.instIdx;
        hit.u = rh.u;
        hit.v = rh.v;
        uint64_t shMask =
            (shadowQ.shadowLinkMask != nullptr) ? shadowQ.shadowLinkMask[i] : kDefaultLinkMask;
        ShadowCrossingResult cr = StepShadowInterfaceCrossingImpl<kTwoLevel, true>(
            scene, Ray(curO, dir, remT), hit, alphaHash, crossing, rayTime, heroLambda,
            restirOccluded, st.totalTr4, curO, remT, st.curStack, shMask);
        if (cr != ShadowCrossingResult::kContinue || isLastCrossing) {
            bool occ = (cr != ShadowCrossingResult::kReachedLight);
            FinalizeShadowVisibility<true>(scene, shadowQ, i, film, restirOccluded, occ,
                                           Ray(curO, dir, remT), alphaHash, rayTime, heroLambda,
                                           st.totalTr4);
            st.active = 0u;
        } else {
            st.curOx = curO.x;
            st.curOy = curO.y;
            st.curOz = curO.z;
            st.remT = remT;
        }
        procShadowIfc[i] = st;
    }
}

void ConfigureTraceKernels() {
    const void* kTraceKernels[] = {
        reinterpret_cast<const void*>(&TraceClosestHitKernel<false, false, 3>),
        reinterpret_cast<const void*>(&TraceClosestHitKernel<true, false, 3>),
        reinterpret_cast<const void*>(&TraceSssRaysKernel<false, false, 3>),
        reinterpret_cast<const void*>(&TraceSssRaysKernel<true, false, 3>),
        reinterpret_cast<const void*>(&TraceShadowRaysKernel<false, false, false, 4>),
        reinterpret_cast<const void*>(&TraceShadowRaysKernel<true, false, false, 4>),
        reinterpret_cast<const void*>(&TraceShadowRaysKernel<false, false, true, 3>),
        reinterpret_cast<const void*>(&TraceShadowRaysKernel<true, false, true, 3>),
        reinterpret_cast<const void*>(&TraceShadowRaysInterfaceKernel<false, false, 3>),
        reinterpret_cast<const void*>(&TraceShadowRaysInterfaceKernel<true, false, 3>),
        reinterpret_cast<const void*>(&TraceShadowRaysInterfaceKernel<false, true, 2>),
        reinterpret_cast<const void*>(&TraceShadowRaysInterfaceKernel<true, true, 2>),
        reinterpret_cast<const void*>(&TraceClosestHitKernel<false, true, 2>),
        reinterpret_cast<const void*>(&TraceClosestHitKernel<true, true, 2>),
        reinterpret_cast<const void*>(&TraceClosestHitAlphaBvhKernel<false>),
        reinterpret_cast<const void*>(&TraceClosestHitAlphaBvhKernel<true>),
        reinterpret_cast<const void*>(&TraceSssRaysKernel<false, true, 2>),
        reinterpret_cast<const void*>(&TraceSssRaysKernel<true, true, 2>),
        reinterpret_cast<const void*>(&TraceShadowRaysKernel<false, true, true, 2>),
        reinterpret_cast<const void*>(&TraceShadowRaysKernel<true, true, true, 2>),
        reinterpret_cast<const void*>(&TraceShadowIfcAlphaBvhKernel<false>),
        reinterpret_cast<const void*>(&TraceShadowIfcAlphaBvhKernel<true>),
    };
    for (const void* fn : kTraceKernels) {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
    }
}

uint32_t CWBVHSharedStackDepth() {
    return static_cast<uint32_t>(kCWBVHSharedStackDepth);
}

uint32_t CWBVHOverflowDepth() {
    return static_cast<uint32_t>(kCWBVHOverflowDepth);
}

void LaunchTraceClosestHit(bool twoLevel, uint32_t grid, DeviceSceneView scene, RayQueue::View rays,
                           const uint32_t* sortedRayIdx, uint32_t depth, uint32_t sampleIdx,
                           MissQueue::View missQ, HitAreaLightQueue::View lightQ,
                           MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
                           MaterialEvalQueue::View glassMirrorQ,
                           MaterialEvalQueue::View specialMatQ, MediumRayQueue::View mediumQ,
                           FilmBuffer::View film, unsigned long long* totalRays,
                           uint32_t* rayCursor, uint32_t* gOverflowBase,
                           uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount,
                           cudaStream_t stream, bool useProcPref, bool useProcOpacity,
                           GpuProcRawHit* procRawHits) {
    DispatchBool(twoLevel, [&](auto twoLevelTag) {
        constexpr bool kTwoLevel = decltype(twoLevelTag)::value;
        if (useProcOpacity && procRawHits != nullptr) {
            TraceClosestHitAlphaBvhKernel<kTwoLevel><<<grid, kBlockSize, 0, stream>>>(
                scene, rays, sortedRayIdx, depth, sampleIdx, procRawHits, totalRays, rayCursor,
                gOverflowBase, gOverflowMaskTMin, gOverflowCount);
            CUDA_CHECK_LAST();
            ResolveClosestHitAlphaKernel<kTwoLevel><<<grid, kBlockSize, 0, stream>>>(
                scene, rays, sortedRayIdx, depth, procRawHits, missQ, lightQ, matteQ, glossyQ,
                glassMirrorQ, specialMatQ, mediumQ, film);
            CUDA_CHECK_LAST();
        } else if (useProcPref) {
            TraceClosestHitKernel<kTwoLevel, true, 2><<<grid, kBlockSize, 0, stream>>>(
                scene, rays, sortedRayIdx, depth, sampleIdx, missQ, lightQ, matteQ, glossyQ,
                glassMirrorQ, specialMatQ, mediumQ, film, totalRays, rayCursor, gOverflowBase,
                gOverflowMaskTMin, gOverflowCount);
            CUDA_CHECK_LAST();
        } else {
            TraceClosestHitKernel<kTwoLevel, false, 3><<<grid, kBlockSize, 0, stream>>>(
                scene, rays, sortedRayIdx, depth, sampleIdx, missQ, lightQ, matteQ, glossyQ,
                glassMirrorQ, specialMatQ, mediumQ, film, totalRays, rayCursor, gOverflowBase,
                gOverflowMaskTMin, gOverflowCount);
            CUDA_CHECK_LAST();
        }
    });
}

void LaunchTraceSssRays(bool twoLevel, uint32_t grid, DeviceSceneView scene,
                        SssRayQueue::View sssRays, uint32_t sampleIdx,
                        SubsurfaceWalkQueue::View sssWalkQ, unsigned long long* totalRays,
                        uint32_t* rayCursor, uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin,
                        uint32_t* gOverflowCount, cudaStream_t stream, bool useProcOpacity) {
    DispatchBool(twoLevel, [&](auto twoLevelTag) {
        constexpr bool kTwoLevel = decltype(twoLevelTag)::value;
        if (useProcOpacity) {
            TraceSssRaysKernel<kTwoLevel, true, 2><<<grid, kBlockSize, 0, stream>>>(
                scene, sssRays, sampleIdx, sssWalkQ, totalRays, rayCursor, gOverflowBase,
                gOverflowMaskTMin, gOverflowCount);
            CUDA_CHECK_LAST();
        } else {
            TraceSssRaysKernel<kTwoLevel, false, 3><<<grid, kBlockSize, 0, stream>>>(
                scene, sssRays, sampleIdx, sssWalkQ, totalRays, rayCursor, gOverflowBase,
                gOverflowMaskTMin, gOverflowCount);
            CUDA_CHECK_LAST();
        }
    });
}

void LaunchHandleMissRays(uint32_t grid, DeviceSceneView scene, MissQueue::View missQ,
                          uint32_t depth, float indirectClamp, FilmBuffer::View film,
                          cudaStream_t stream, bool suppressPrimaryEnv) {
    HandleMissRaysKernel<<<grid, kBlockSize, 0, stream>>>(scene, missQ, depth, indirectClamp, film,
                                                          suppressPrimaryEnv);
    CUDA_CHECK_LAST();
}

void LaunchHandleAreaLightHits(uint32_t grid, DeviceSceneView scene, HitAreaLightQueue::View lightQ,
                               uint32_t depth, float indirectClamp, FilmBuffer::View film,
                               cudaStream_t stream) {
    HandleAreaLightHitsKernel<<<grid, kBlockSize, 0, stream>>>(scene, lightQ, depth, indirectClamp,
                                                               film);
    CUDA_CHECK_LAST();
}

void LaunchTraceShadowRays(bool twoLevel, bool useInterfaceShadow, uint32_t grid,
                           DeviceSceneView scene, ShadowRayQueue::View shadowQ, uint32_t sampleIdx,
                           FilmBuffer::View film, unsigned long long* totalRays,
                           uint32_t* rayCursor, uint32_t* gOverflowBase,
                           uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount,
                           uint8_t* restirOccluded, cudaStream_t stream, bool useProcOpacity,
                           GpuProcRawHit* procRawHits, GpuProcShadowIfcState* procShadowIfc) {
    DispatchBool(twoLevel, [&](auto twoLevelTag) {
        constexpr bool kTwoLevel = decltype(twoLevelTag)::value;
        if (useProcOpacity) {
            if (useInterfaceShadow && procRawHits != nullptr && procShadowIfc != nullptr) {
                InitShadowIfcAlphaKernel<<<grid, kBlockSize, 0, stream>>>(shadowQ, procShadowIfc,
                                                                          totalRays);
                CUDA_CHECK_LAST();
                for (uint32_t crossing = 0u; crossing < kMaxInterfacePassThrough; ++crossing) {
                    bool isLast = (crossing + 1u == kMaxInterfacePassThrough);
                    TraceShadowIfcAlphaBvhKernel<kTwoLevel><<<grid, kBlockSize, 0, stream>>>(
                        scene, shadowQ, procShadowIfc, procRawHits, sampleIdx, gOverflowBase,
                        gOverflowMaskTMin, gOverflowCount);
                    CUDA_CHECK_LAST();
                    AdvanceShadowIfcAlphaKernel<kTwoLevel><<<grid, kBlockSize, 0, stream>>>(
                        scene, shadowQ, procShadowIfc, procRawHits, sampleIdx, crossing, isLast,
                        film, restirOccluded);
                    CUDA_CHECK_LAST();
                }
            } else {
                TraceShadowRaysKernel<kTwoLevel, true, true, 2><<<grid, kBlockSize, 0, stream>>>(
                    scene, shadowQ, sampleIdx, film, totalRays, rayCursor, gOverflowBase,
                    gOverflowMaskTMin, gOverflowCount, restirOccluded);
                CUDA_CHECK_LAST();
            }
        } else if (useInterfaceShadow) {
            if (shadowQ.shadowLinkMask != nullptr) {
                TraceShadowRaysInterfaceKernel<kTwoLevel, true, 2><<<grid, kBlockSize, 0, stream>>>(
                    scene, shadowQ, sampleIdx, film, totalRays, rayCursor, gOverflowBase,
                    gOverflowMaskTMin, gOverflowCount, restirOccluded);
                CUDA_CHECK_LAST();
            } else {
                TraceShadowRaysInterfaceKernel<kTwoLevel, false, 3>
                    <<<grid, kBlockSize, 0, stream>>>(scene, shadowQ, sampleIdx, film, totalRays,
                                                      rayCursor, gOverflowBase, gOverflowMaskTMin,
                                                      gOverflowCount, restirOccluded);
                CUDA_CHECK_LAST();
            }
        } else if (shadowQ.shadowLinkMask != nullptr) {
            TraceShadowRaysKernel<kTwoLevel, false, true, 3><<<grid, kBlockSize, 0, stream>>>(
                scene, shadowQ, sampleIdx, film, totalRays, rayCursor, gOverflowBase,
                gOverflowMaskTMin, gOverflowCount, restirOccluded);
            CUDA_CHECK_LAST();
        } else {
            TraceShadowRaysKernel<kTwoLevel, false, false, 4><<<grid, kBlockSize, 0, stream>>>(
                scene, shadowQ, sampleIdx, film, totalRays, rayCursor, gOverflowBase,
                gOverflowMaskTMin, gOverflowCount, restirOccluded);
            CUDA_CHECK_LAST();
        }
    });
}

// ---------------------------------------------------------------------------
// Headless Single-Pixel Path Probe Kernels (cold <<<1, 1>>>; zero spill)
// ---------------------------------------------------------------------------

template <typename T> PBRT_D void SaveOrRestoreFilmSlot(T* buf, uint32_t pix, T* saved, bool save) {
    if (buf == nullptr) return;
    if (save) {
        *saved = buf[pix];
    } else {
        buf[pix] = *saved;
    }
}

PBRT_D void ZeroFilmSlotIfPresent(float* buf, uint32_t pix) {
    if (buf != nullptr) buf[pix] = 0.0f;
}

__global__ __launch_bounds__(1, 1) void SaveRestoreProbeFilmPixelKernel(
    FilmBuffer::View film, uint32_t pix, GpuProbeSavedFilmPixel* saved, bool save) {
    if (saved == nullptr) return;
    SaveOrRestoreFilmSlot(film.accumR, pix, &saved->accumR, save);
    SaveOrRestoreFilmSlot(film.accumG, pix, &saved->accumG, save);
    SaveOrRestoreFilmSlot(film.accumB, pix, &saved->accumB, save);
    SaveOrRestoreFilmSlot(film.directR, pix, &saved->directR, save);
    SaveOrRestoreFilmSlot(film.directG, pix, &saved->directG, save);
    SaveOrRestoreFilmSlot(film.directB, pix, &saved->directB, save);
    SaveOrRestoreFilmSlot(film.volumeR, pix, &saved->volumeR, save);
    SaveOrRestoreFilmSlot(film.volumeG, pix, &saved->volumeG, save);
    SaveOrRestoreFilmSlot(film.volumeB, pix, &saved->volumeB, save);
    SaveOrRestoreFilmSlot(film.volumeScatterR, pix, &saved->volumeScatterR, save);
    SaveOrRestoreFilmSlot(film.volumeScatterG, pix, &saved->volumeScatterG, save);
    SaveOrRestoreFilmSlot(film.volumeScatterB, pix, &saved->volumeScatterB, save);
    SaveOrRestoreFilmSlot(film.albedoR, pix, &saved->albedoR, save);
    SaveOrRestoreFilmSlot(film.albedoG, pix, &saved->albedoG, save);
    SaveOrRestoreFilmSlot(film.albedoB, pix, &saved->albedoB, save);
    SaveOrRestoreFilmSlot(film.normalX, pix, &saved->normalX, save);
    SaveOrRestoreFilmSlot(film.normalY, pix, &saved->normalY, save);
    SaveOrRestoreFilmSlot(film.normalZ, pix, &saved->normalZ, save);
    SaveOrRestoreFilmSlot(film.posX, pix, &saved->posX, save);
    SaveOrRestoreFilmSlot(film.posY, pix, &saved->posY, save);
    SaveOrRestoreFilmSlot(film.posZ, pix, &saved->posZ, save);
    SaveOrRestoreFilmSlot(film.depthAccum, pix, &saved->depthAccum, save);
    SaveOrRestoreFilmSlot(film.roughAccum, pix, &saved->roughAccum, save);
    SaveOrRestoreFilmSlot(film.metalAccum, pix, &saved->metalAccum, save);
    SaveOrRestoreFilmSlot(film.objectId, pix, &saved->objectId, save);
    SaveOrRestoreFilmSlot(film.motionX, pix, &saved->motionX, save);
    SaveOrRestoreFilmSlot(film.motionY, pix, &saved->motionY, save);
    SaveOrRestoreFilmSlot(film.pixelSamples, pix, &saved->pixelSamples, save);
    SaveOrRestoreFilmSlot(film.hitSamples, pix, &saved->hitSamples, save);
    SaveOrRestoreFilmSlot(film.filterWeightSum, pix, &saved->filterWeightSum, save);
    SaveOrRestoreFilmSlot(film.curFilterWeight, pix, &saved->curFilterWeight, save);
    SaveOrRestoreFilmSlot(film.prevAccumR, pix, &saved->prevAccumR, save);
    SaveOrRestoreFilmSlot(film.prevAccumG, pix, &saved->prevAccumG, save);
    SaveOrRestoreFilmSlot(film.prevAccumB, pix, &saved->prevAccumB, save);

    if (save) {
        ZeroFilmSlotIfPresent(film.accumR, pix);
        ZeroFilmSlotIfPresent(film.accumG, pix);
        ZeroFilmSlotIfPresent(film.accumB, pix);
        ZeroFilmSlotIfPresent(film.directR, pix);
        ZeroFilmSlotIfPresent(film.directG, pix);
        ZeroFilmSlotIfPresent(film.directB, pix);
        ZeroFilmSlotIfPresent(film.volumeR, pix);
        ZeroFilmSlotIfPresent(film.volumeG, pix);
        ZeroFilmSlotIfPresent(film.volumeB, pix);
        ZeroFilmSlotIfPresent(film.volumeScatterR, pix);
        ZeroFilmSlotIfPresent(film.volumeScatterG, pix);
        ZeroFilmSlotIfPresent(film.volumeScatterB, pix);
        ZeroFilmSlotIfPresent(film.prevAccumR, pix);
        ZeroFilmSlotIfPresent(film.prevAccumG, pix);
        ZeroFilmSlotIfPresent(film.prevAccumB, pix);
    }
}

template <bool kTwoLevel, bool kProceduralOpacity>
__global__ __launch_bounds__(1, 1) void ProbeSingleRayHitCWBVHKernel(
    DeviceSceneView scene, RayQueue::View rays, uint32_t depth, uint32_t sampleIdx,
    uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount,
    SppmPhotonHit* outHit) {
    if (outHit == nullptr) return;
    SppmPhotonHit res{};
    res.hitT = kInfinity;
    res.triIdx = 0xFFFFFFFFu;
    res.instIdx = 0xFFFFFFFFu;
    if (rays.count == nullptr || *rays.count == 0u) {
        outHit[0] = res;
        return;
    }

    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth];
    __shared__ uint16_t sStackTMin[kCWBVHSharedStackDepth];

    Ray ray(Point3f(rays.ox[0], rays.oy[0], rays.oz[0]), Vec3f(rays.dx[0], rays.dy[0], rays.dz[0]),
            kInfinity);
    uint32_t pix = UnpackRayPixel(rays.pixelIdx[0]);
    float rayTime = (rays.rayTime != nullptr) ? rays.rayTime[0] : 0.0f;
    uint32_t alphaHash = HashCombine(pix, HashCombine(sampleIdx, depth * 0x9E3779B9u + 1u));
    uint32_t rayVisMask = (rays.rayDepthState != nullptr)
                              ? static_cast<uint32_t>(GetRayVisMask(rays.rayDepthState[0]))
                              : static_cast<uint32_t>(kVisAll);

    AlphaTestData alphaTest{
        scene.triShading, scene.materials, scene.textures, scene.textureCount,
        scene.instExtRes, scene.texExtRes, scene.procRes,  kTwoLevel ? nullptr : scene.passRes};
    RayHit hit{};
    if constexpr (kTwoLevel) {
        hit = IntersectTLASShared<false, kProceduralOpacity>(
            scene.tlasNodes, scene.instances, scene.bvhNodes, scene.triGeom, ray, sStackBase,
            sStackMask, 1u, gOverflowBase, gOverflowMaskTMin, 0u, 1u, alphaTest, alphaHash,
            sStackTMin, scene.triMotion, scene.motionRes, rayTime, gOverflowCount, 0u, rayVisMask);
    } else {
        hit = IntersectCWBVHShared<false, kProceduralOpacity>(
            scene.bvhNodes, scene.triGeom, ray, sStackBase, sStackMask, 1u, gOverflowBase,
            gOverflowMaskTMin, 0u, 1u, alphaTest, alphaHash, sStackTMin, scene.triMotion, rayTime,
            gOverflowCount, 0u, scene.motionRes, rayVisMask);
    }
    if (!hit.hit) {
        hit.t = kInfinity;
        hit.triIdx = 0xFFFFFFFFu;
        hit.instIdx = 0xFFFFFFFFu;
    }

    if (scene.extraPrimRes != nullptr) {
        ExtraPrimClosestResult ex = IntersectExtraPrimitivesClosestBVH(
            Ray(ray.o, ray.d, hit.t), rayTime, scene.extraPrimRes, rayVisMask);
        if (ex.primRef != 0xFFFFFFFFu) {
            hit.hit = true;
            hit.t = ex.t;
            hit.triIdx = ex.primRef;
            hit.instIdx = kMediumHitExtraPrimInst;
            hit.u = -1.0f;
            hit.v = 0.0f;
        }
    }

    if (scene.hasAnalyticLights != 0u) {
        AnalyticLightHit ah{};
        if (IntersectAnalyticLightsBVH(scene, Ray(ray.o, ray.d, hit.t), &ah,
                                       static_cast<uint8_t>(rayVisMask))) {
            hit.hit = true;
            hit.t = ah.t;
            hit.triIdx = ah.punctualIdx;
            hit.instIdx = kMediumHitAnalyticInst;
            hit.u = ah.uv.x;
            hit.v = ah.uv.y;
        }
    }

    res.hitT = hit.t;
    res.triIdx = hit.triIdx;
    res.instIdx = hit.instIdx;
    res.b1 = hit.u;
    res.b2 = hit.v;
    outHit[0] = res;
}

__global__ __launch_bounds__(1, 1) void CaptureProbePreTraceKernel(RayQueue::View rays,
                                                                   FilmBuffer::View film,
                                                                   uint32_t pix, uint32_t bounce,
                                                                   GpuPixelProbeBounce* outBounce,
                                                                   GpuProbeScratch* scratch) {
    if (outBounce == nullptr || scratch == nullptr) return;
    GpuPixelProbeBounce rec{};
    rec.recBounce = bounce;

    GpuProbeScratch sc{};
    sc.prevAccumR = (film.accumR != nullptr) ? film.accumR[pix] : 0.0f;
    sc.prevAccumG = (film.accumG != nullptr) ? film.accumG[pix] : 0.0f;
    sc.prevAccumB = (film.accumB != nullptr) ? film.accumB[pix] : 0.0f;
    sc.filterWeight = (film.curFilterWeight != nullptr) ? film.curFilterWeight[pix] : 1.0f;

    uint32_t cnt = (rays.count != nullptr) ? *rays.count : 0u;
    if (cnt == 0u) {
        sc.hasRay = 0u;
        rec.stageFlags = kProbeStageInvalidRay;
        rec.recTerminatedReason = static_cast<uint32_t>(ProbeTerminatedReason::kInvalidRay);
        *scratch = sc;
        *outBounce = rec;
        return;
    }

    rec.rayOriginX = rays.ox[0];
    rec.rayOriginY = rays.oy[0];
    rec.rayOriginZ = rays.oz[0];
    rec.rayDirX = rays.dx[0];
    rec.rayDirY = rays.dy[0];
    rec.rayDirZ = rays.dz[0];

    Vec3f beta(rays.betaR[0], rays.betaG[0], rays.betaB[0]);
    float heroLambda = (rays.heroLambda != nullptr) ? rays.heroLambda[0] : 0.0f;
    float betaW = (rays.betaW != nullptr) ? rays.betaW[0] : 0.0f;
    if (heroLambda != 0.0f) {
        beta = SpectralToLinearRGB4(MakeBeta4(beta, betaW), heroLambda);
    }
    rec.throughputR = beta.x;
    rec.throughputG = beta.y;
    rec.throughputB = beta.z;

    uint32_t depthState =
        (rays.rayDepthState != nullptr) ? rays.rayDepthState[0] : PackRayDepthState(bounce, 0u);
    sc.surfDepth = UnpackSurfaceDepth(depthState);
    sc.volDepth = UnpackVolDepth(depthState);
    sc.hasRay = 1u;

    *scratch = sc;
    *outBounce = rec;
}

PBRT_D void ResolveProbeRawHitIds(bool twoLevel, const DeviceSceneView& scene,
                                  const SppmPhotonHit* rawHit, int32_t* outPrimId,
                                  int32_t* outInstId) {
    *outPrimId = -1;
    *outInstId = -1;
    if (rawHit == nullptr || rawHit->triIdx == 0xFFFFFFFFu) return;
    if (rawHit->instIdx == kMediumHitAnalyticInst) {
        *outPrimId = static_cast<int32_t>(rawHit->triIdx);
        return;
    }
    if (rawHit->instIdx == kMediumHitExtraPrimInst) {
        *outPrimId = static_cast<int32_t>(UnpackExtraPrimIdx(rawHit->triIdx));
        return;
    }
    *outPrimId = (scene.triGeom != nullptr)
                     ? static_cast<int32_t>(scene.triGeom[rawHit->triIdx].origTriIdx)
                     : static_cast<int32_t>(rawHit->triIdx);
    if (twoLevel && rawHit->instIdx != 0xFFFFFFFFu && scene.instances != nullptr) {
        *outInstId = static_cast<int32_t>(CanonicalInstanceId(scene.instances[rawHit->instIdx]));
    }
}

PBRT_D uint32_t ResolveProbeTriMatId(bool twoLevel, const DeviceSceneView& scene,
                                     const SppmPhotonHit* rawHit) {
    uint32_t matId = scene.triShading[rawHit->triIdx].matId;
    if (twoLevel && rawHit->instIdx != 0xFFFFFFFFu && scene.instances != nullptr) {
        uint32_t canonicalInstId = CanonicalInstanceId(scene.instances[rawHit->instIdx]);
        matId = ResolveInstanceMatId(matId, canonicalInstId, scene.instExtRes);
    }
    return matId;
}

PBRT_D Normal3f ResolveProbeTriGeoNormal(bool twoLevel, const DeviceSceneView& scene,
                                         const SppmPhotonHit* rawHit) {
    Normal3f ng = scene.triShading[rawHit->triIdx].geomNormal;
    if (twoLevel && rawHit->instIdx != 0xFFFFFFFFu && scene.instances != nullptr) {
        float o2w[12];
        float w2o[12];
        LoadInstanceMats(scene.instances[rawHit->instIdx], scene.motionRes, 0.0f, o2w, w2o);
        ng = TransformNormalInvT3x4(w2o, ng);
    }
    return ng;
}

PBRT_D bool CaptureSurfaceQueueHit(bool twoLevel, const DeviceSceneView& scene,
                                   const SppmPhotonHit* rawHit, MaterialEvalQueue::View q,
                                   ProbeMaterialCategory cat, GpuPixelProbeBounce* outBounce) {
    if (q.count == nullptr || *q.count == 0u) return false;
    outBounce->recHit = 1u;
    if (rawHit != nullptr && isfinite(rawHit->hitT) && rawHit->hitT < kInfinity) {
        outBounce->tHit = rawHit->hitT;
    } else {
        Vec3f dp(q.px[0] - outBounce->rayOriginX, q.py[0] - outBounce->rayOriginY,
                 q.pz[0] - outBounce->rayOriginZ);
        outBounce->tHit = Length(dp);
    }
    ResolveProbeRawHitIds(twoLevel, scene, rawHit, &outBounce->recPrimId,
                          &outBounce->recInstanceId);
    outBounce->recMaterialId = static_cast<int32_t>(q.matIdFlags[0] & kMatIdMask);
    outBounce->recMaterialCategory = static_cast<uint32_t>(cat);
    Normal3f ng = DecodeOctNormal(q.ngOct[0]);
    Normal3f ns = DecodeOctNormal(q.nsOct[0]);
    outBounce->geoNormalX = ng.x;
    outBounce->geoNormalY = ng.y;
    outBounce->geoNormalZ = ng.z;
    outBounce->shadingNormalX = ns.x;
    outBounce->shadingNormalY = ns.y;
    outBounce->shadingNormalZ = ns.z;
    outBounce->stageFlags |= kProbeStageSurfaceQueue;
    return true;
}

__global__ __launch_bounds__(1, 1) void CaptureProbePostHitKernel(
    bool twoLevel, DeviceSceneView scene, const SppmPhotonHit* rawHit, MissQueue::View missQ,
    HitAreaLightQueue::View lightQ, MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
    MaterialEvalQueue::View glassMirrorQ, MaterialEvalQueue::View specialMatQ,
    VolumeScatterQueue::View volScatterQ, GpuPixelProbeBounce* outBounce,
    const GpuProbeScratch* scratch) {
    if (outBounce == nullptr || scratch == nullptr || scratch->hasRay == 0u) return;

    if (volScatterQ.count != nullptr && *volScatterQ.count > 0u) {
        outBounce->recHit = 1u;
        Vec3f dp(volScatterQ.px[0] - outBounce->rayOriginX,
                 volScatterQ.py[0] - outBounce->rayOriginY,
                 volScatterQ.pz[0] - outBounce->rayOriginZ);
        outBounce->tHit = Length(dp);
        outBounce->recPrimId = -1;
        outBounce->recInstanceId = -1;
        outBounce->recMaterialId = -1;
        outBounce->recMaterialCategory = static_cast<uint32_t>(ProbeMaterialCategory::kVolume);
        outBounce->stageFlags |= kProbeStageVolumeScatter;
        return;
    }

    if (CaptureSurfaceQueueHit(twoLevel, scene, rawHit, matteQ, ProbeMaterialCategory::kMatte,
                               outBounce) ||
        CaptureSurfaceQueueHit(twoLevel, scene, rawHit, glossyQ, ProbeMaterialCategory::kGlossy,
                               outBounce) ||
        CaptureSurfaceQueueHit(twoLevel, scene, rawHit, glassMirrorQ,
                               ProbeMaterialCategory::kGlassMirror, outBounce) ||
        CaptureSurfaceQueueHit(twoLevel, scene, rawHit, specialMatQ,
                               ProbeMaterialCategory::kSpecial, outBounce)) {
        return;
    }

    if (lightQ.count != nullptr && *lightQ.count > 0u) {
        outBounce->recHit = 1u;
        outBounce->tHit = lightQ.hitDist[0];
        ResolveProbeRawHitIds(twoLevel, scene, rawHit, &outBounce->recPrimId,
                              &outBounce->recInstanceId);
        const bool isAnalytic = (rawHit != nullptr && rawHit->instIdx == kMediumHitAnalyticInst) ||
                                ((lightQ.lightId[0] & kHitLightAnalyticFlag) != 0u);
        if (isAnalytic) {
            outBounce->recMaterialId = -1;
            outBounce->recMaterialCategory =
                static_cast<uint32_t>(ProbeMaterialCategory::kAnalyticLight);
            outBounce->stageFlags |= kProbeStageAnalyticLight;
            uint32_t plIdx = lightQ.lightId[0] & ~kHitLightAnalyticFlag;
            if (scene.punctualLights != nullptr && plIdx < scene.punctualLightCount) {
                const GpuPunctualLight pl = scene.punctualLights[plIdx];
                Normal3f ln(0.0f, 0.0f, 0.0f);
                auto pType = static_cast<PunctualLightType>(pl.type);
                if (pType == PunctualLightType::kQuad) {
                    ln = QuadLightNormal(pl);
                } else if (pType == PunctualLightType::kSphere) {
                    Point3f hp(outBounce->rayOriginX + outBounce->tHit * outBounce->rayDirX,
                               outBounce->rayOriginY + outBounce->tHit * outBounce->rayDirY,
                               outBounce->rayOriginZ + outBounce->tHit * outBounce->rayDirZ);
                    Vec3f rad = hp - pl.position;
                    ln = (LengthSquared(rad) > 1e-12f) ? Normal3f(Normalize(rad))
                                                       : Normal3f(0.0f, 1.0f, 0.0f);
                } else if (LengthSquared(pl.direction) > 1e-12f) {
                    ln = Normal3f(Normalize(pl.direction));
                }
                outBounce->geoNormalX = ln.x;
                outBounce->geoNormalY = ln.y;
                outBounce->geoNormalZ = ln.z;
                outBounce->shadingNormalX = ln.x;
                outBounce->shadingNormalY = ln.y;
                outBounce->shadingNormalZ = ln.z;
            }
            return;
        }
        outBounce->recMaterialCategory = static_cast<uint32_t>(ProbeMaterialCategory::kAreaLight);
        outBounce->stageFlags |= kProbeStageAreaLight;
        if (rawHit != nullptr && rawHit->triIdx != 0xFFFFFFFFu &&
            rawHit->instIdx != kMediumHitExtraPrimInst && scene.triShading != nullptr) {
            outBounce->recMaterialId =
                static_cast<int32_t>(ResolveProbeTriMatId(twoLevel, scene, rawHit));
        }
        uint32_t lid = lightQ.lightId[0];
        if (scene.lights != nullptr && lid < scene.lightCount) {
            Normal3f ln = scene.lights[lid].normal;
            outBounce->geoNormalX = ln.x;
            outBounce->geoNormalY = ln.y;
            outBounce->geoNormalZ = ln.z;
            outBounce->shadingNormalX = ln.x;
            outBounce->shadingNormalY = ln.y;
            outBounce->shadingNormalZ = ln.z;
        }
        return;
    }

    if (missQ.count != nullptr && *missQ.count > 0u) {
        outBounce->recHit = 0u;
        outBounce->tHit = 0.0f;
        outBounce->recPrimId = -1;
        outBounce->recInstanceId = -1;
        outBounce->recMaterialId = -1;
        outBounce->recMaterialCategory = static_cast<uint32_t>(ProbeMaterialCategory::kNone);
        outBounce->stageFlags |= kProbeStageMiss;
        return;
    }

    if (rawHit != nullptr && rawHit->triIdx != 0xFFFFFFFFu) {
        outBounce->recHit = 1u;
        outBounce->tHit =
            (isfinite(rawHit->hitT) && rawHit->hitT < kInfinity) ? rawHit->hitT : 0.0f;
        ResolveProbeRawHitIds(twoLevel, scene, rawHit, &outBounce->recPrimId,
                              &outBounce->recInstanceId);
        if (rawHit->instIdx == kMediumHitAnalyticInst) {
            outBounce->recMaterialCategory =
                static_cast<uint32_t>(ProbeMaterialCategory::kAnalyticLight);
            outBounce->stageFlags |= kProbeStageAnalyticLight;
        } else if (rawHit->instIdx != kMediumHitExtraPrimInst && scene.triShading != nullptr &&
                   scene.materials != nullptr) {
            uint32_t matId = ResolveProbeTriMatId(twoLevel, scene, rawHit);
            outBounce->recMaterialId = static_cast<int32_t>(matId);
            outBounce->recMaterialCategory =
                static_cast<uint32_t>(ProbeCategoryFromMaterial(scene.materials[matId].category));
            if ((scene.materials[matId].flags & kMatFlagHoldout) != 0u) {
                outBounce->stageFlags |= kProbeStageHoldout;
            }
            Normal3f ng = ResolveProbeTriGeoNormal(twoLevel, scene, rawHit);
            outBounce->geoNormalX = ng.x;
            outBounce->geoNormalY = ng.y;
            outBounce->geoNormalZ = ng.z;
            outBounce->shadingNormalX = ng.x;
            outBounce->shadingNormalY = ng.y;
            outBounce->shadingNormalZ = ng.z;
        }
        return;
    }

    outBounce->recHit = 0u;
    outBounce->stageFlags |= kProbeStageMiss;
}

__global__ __launch_bounds__(1, 1) void CaptureProbePostShadeKernel(
    RayQueue::View nextRays, FilmBuffer::View film, uint32_t pix, int maxDepth, int volumeMaxDepth,
    uint32_t bounce, uint32_t maxRecordBounces, GpuPixelProbeBounce* outBounce,
    const GpuProbeScratch* scratch, uint32_t* outContinueFlag) {
    if (outContinueFlag != nullptr) *outContinueFlag = 0u;
    if (outBounce == nullptr || scratch == nullptr) return;
    if (scratch->hasRay == 0u) return;

    float fw = scratch->filterWeight;
    float invW = (isfinite(fw) && fabsf(fw) > 1e-12f) ? (1.0f / fw) : 1.0f;
    float curR = (film.accumR != nullptr) ? film.accumR[pix] : scratch->prevAccumR;
    float curG = (film.accumG != nullptr) ? film.accumG[pix] : scratch->prevAccumG;
    float curB = (film.accumB != nullptr) ? film.accumB[pix] : scratch->prevAccumB;
    outBounce->emissionR = (curR - scratch->prevAccumR) * invW;
    outBounce->emissionG = (curG - scratch->prevAccumG) * invW;
    outBounce->emissionB = (curB - scratch->prevAccumB) * invW;

    uint32_t nextCnt = (nextRays.count != nullptr) ? *nextRays.count : 0u;
    if (nextCnt > 0u) {
        outBounce->nextDirX = nextRays.dx[0];
        outBounce->nextDirY = nextRays.dy[0];
        outBounce->nextDirZ = nextRays.dz[0];
        outBounce->bsdfPdf = nextRays.prevPdf[0];
        if (bounce + 1u < maxRecordBounces) {
            outBounce->recTerminatedReason = static_cast<uint32_t>(ProbeTerminatedReason::kNone);
            if (outContinueFlag != nullptr) *outContinueFlag = 1u;
        } else {
            outBounce->recTerminatedReason =
                static_cast<uint32_t>(ProbeTerminatedReason::kTraceCap);
        }
    } else {
        uint32_t sf = outBounce->stageFlags;
        ProbeTerminatedReason reason = ProbeTerminatedReason::kRrOrBsdfTerminated;
        if ((sf & kProbeStageInvalidRay) != 0u) {
            reason = ProbeTerminatedReason::kInvalidRay;
        } else if ((sf & kProbeStageMiss) != 0u) {
            reason = ProbeTerminatedReason::kMiss;
        } else if ((sf & kProbeStageAnalyticLight) != 0u) {
            reason = ProbeTerminatedReason::kAnalyticLight;
        } else if ((sf & kProbeStageAreaLight) != 0u) {
            reason = ProbeTerminatedReason::kAreaLight;
        } else if ((sf & kProbeStageHoldout) != 0u) {
            reason = ProbeTerminatedReason::kHoldout;
        } else if ((sf & kProbeStageShadowCatcher) != 0u) {
            reason = ProbeTerminatedReason::kShadowCatcher;
        } else if ((sf & kProbeStageUnlit) != 0u) {
            reason = ProbeTerminatedReason::kUnlit;
        } else if ((sf & kProbeStageBackfaceCulled) != 0u) {
            reason = ProbeTerminatedReason::kBackfaceCulled;
        } else if ((sf & kProbeStageVolumeScatter) != 0u) {
            reason = (static_cast<int>(scratch->volDepth) + 1 >= volumeMaxDepth)
                         ? ProbeTerminatedReason::kMaxDepth
                         : ProbeTerminatedReason::kVolumeTerminated;
        } else if ((sf & kProbeStageInterface) == 0u &&
                   static_cast<int>(scratch->surfDepth) + 1 >= maxDepth) {
            reason = ProbeTerminatedReason::kMaxDepth;
        }
        outBounce->recTerminatedReason = static_cast<uint32_t>(reason);
    }

    bool allFinite = isfinite(outBounce->rayOriginX) && isfinite(outBounce->rayOriginY) &&
                     isfinite(outBounce->rayOriginZ) && isfinite(outBounce->tHit) &&
                     isfinite(outBounce->rayDirX) && isfinite(outBounce->rayDirY) &&
                     isfinite(outBounce->rayDirZ) && isfinite(outBounce->bsdfPdf) &&
                     isfinite(outBounce->shadingNormalX) && isfinite(outBounce->shadingNormalY) &&
                     isfinite(outBounce->shadingNormalZ) && isfinite(outBounce->geoNormalX) &&
                     isfinite(outBounce->geoNormalY) && isfinite(outBounce->geoNormalZ) &&
                     isfinite(outBounce->throughputR) && isfinite(outBounce->throughputG) &&
                     isfinite(outBounce->throughputB) && isfinite(outBounce->emissionR) &&
                     isfinite(outBounce->emissionG) && isfinite(outBounce->emissionB) &&
                     isfinite(outBounce->nextDirX) && isfinite(outBounce->nextDirY) &&
                     isfinite(outBounce->nextDirZ);
    outBounce->recHasNonFinite = allFinite ? 0u : 1u;
}

void LaunchSaveRestoreProbeFilmPixel(FilmBuffer::View film, uint32_t pix,
                                     GpuProbeSavedFilmPixel* saved, bool save,
                                     cudaStream_t stream) {
    if (saved == nullptr) return;
    SaveRestoreProbeFilmPixelKernel<<<1, 1, 0, stream>>>(film, pix, saved, save);
    CUDA_CHECK_LAST();
}

void LaunchProbeSingleRayHitCWBVH(bool twoLevel, bool useProcOpacity, DeviceSceneView scene,
                                  RayQueue::View rays, uint32_t depth, uint32_t sampleIdx,
                                  uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin,
                                  uint32_t* gOverflowCount, SppmPhotonHit* outHit,
                                  cudaStream_t stream) {
    if (outHit == nullptr) return;
    DispatchBool(twoLevel, [&](auto twoLevelTag) {
        constexpr bool kTwoLevel = decltype(twoLevelTag)::value;
        if (useProcOpacity) {
            ProbeSingleRayHitCWBVHKernel<kTwoLevel, true>
                <<<1, 1, 0, stream>>>(scene, rays, depth, sampleIdx, gOverflowBase,
                                      gOverflowMaskTMin, gOverflowCount, outHit);
            CUDA_CHECK_LAST();
        } else {
            ProbeSingleRayHitCWBVHKernel<kTwoLevel, false>
                <<<1, 1, 0, stream>>>(scene, rays, depth, sampleIdx, gOverflowBase,
                                      gOverflowMaskTMin, gOverflowCount, outHit);
            CUDA_CHECK_LAST();
        }
    });
}

void LaunchCaptureProbePreTrace(RayQueue::View rays, FilmBuffer::View film, uint32_t pix,
                                uint32_t bounce, GpuPixelProbeBounce* outBounce,
                                GpuProbeScratch* scratch, cudaStream_t stream) {
    if (outBounce == nullptr || scratch == nullptr) return;
    CaptureProbePreTraceKernel<<<1, 1, 0, stream>>>(rays, film, pix, bounce, outBounce, scratch);
    CUDA_CHECK_LAST();
}

void LaunchCaptureProbePostHit(bool twoLevel, DeviceSceneView scene, const SppmPhotonHit* rawHit,
                               MissQueue::View missQ, HitAreaLightQueue::View lightQ,
                               MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
                               MaterialEvalQueue::View glassMirrorQ,
                               MaterialEvalQueue::View specialMatQ,
                               VolumeScatterQueue::View volScatterQ, GpuPixelProbeBounce* outBounce,
                               const GpuProbeScratch* scratch, cudaStream_t stream) {
    if (outBounce == nullptr || scratch == nullptr) return;
    CaptureProbePostHitKernel<<<1, 1, 0, stream>>>(twoLevel, scene, rawHit, missQ, lightQ, matteQ,
                                                   glossyQ, glassMirrorQ, specialMatQ, volScatterQ,
                                                   outBounce, scratch);
    CUDA_CHECK_LAST();
}

void LaunchCaptureProbePostShade(RayQueue::View nextRays, FilmBuffer::View film, uint32_t pix,
                                 int maxDepth, int volumeMaxDepth, uint32_t bounce,
                                 uint32_t maxRecordBounces, GpuPixelProbeBounce* outBounce,
                                 const GpuProbeScratch* scratch, uint32_t* outContinueFlag,
                                 cudaStream_t stream) {
    if (outBounce == nullptr || scratch == nullptr) return;
    CaptureProbePostShadeKernel<<<1, 1, 0, stream>>>(nextRays, film, pix, maxDepth, volumeMaxDepth,
                                                     bounce, maxRecordBounces, outBounce, scratch,
                                                     outContinueFlag);
    CUDA_CHECK_LAST();
}

} // namespace kernels
} // namespace pbrt
