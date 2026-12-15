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

PBRT_D_NOINLINE void PushMediumRayClosestHitDev(const ClosestHitViews* __restrict__ views,
                                                uint32_t rIdx, uint32_t depth, float hitT,
                                                uint32_t triIdx, uint32_t instIdx, float u, float v,
                                                Vec3f pError) {
    const RayQueue::View& rays = views->rays;
    Ray ray(Point3f(rays.ox[rIdx], rays.oy[rIdx], rays.oz[rIdx]),
            Vec3f(rays.dx[rIdx], rays.dy[rIdx], rays.dz[rIdx]), kInfinity);
    uint32_t packedPix = rays.pixelIdx[rIdx];
    Vec3f beta(rays.betaR[rIdx], rays.betaG[rIdx], rays.betaB[rIdx]);
    float betaW = (rays.betaW != nullptr) ? rays.betaW[rIdx] : 0.0f;
    MediumStackRef medRef{rays.medStackIds, rays.medStackMeta, rays.capacity, rIdx};
    uint32_t depthState =
        (rays.rayDepthState != nullptr) ? rays.rayDepthState[rIdx] : PackRayDepthState(depth, 0u);
    float coneWidth = (rays.coneWidth != nullptr) ? rays.coneWidth[rIdx] : 0.0f;
    float coneSpread = (rays.coneSpread != nullptr) ? rays.coneSpread[rIdx] : 0.0f;
    float rayTime = (rays.rayTime != nullptr) ? rays.rayTime[rIdx] : 0.0f;
    float heroLambda = (rays.heroLambda != nullptr) ? rays.heroLambda[rIdx] : 0.0f;
    uint32_t pathState = (rays.pathState != nullptr) ? rays.pathState[rIdx] : 0u;
    uint32_t prevObjId =
        (rays.prevObjectId != nullptr) ? rays.prevObjectId[rIdx] : kNoLightLinkObjId;
    PushMediumRayItem(views->mediumQ, ray, rays.prevNOct[rIdx], rays.prevPdf[rIdx], packedPix,
                      medRef, depthState, coneWidth, coneSpread, beta, hitT, triIdx, instIdx, u, v,
                      pError, rayTime, heroLambda, betaW, rays.rayDiff, rIdx, pathState, prevObjId);
}

PBRT_D_NOINLINE void HandleAnalyticLightClosestHitDev(const ClosestHitViews* __restrict__ views,
                                                      uint32_t rIdx, uint32_t depth,
                                                      AnalyticLightHit ah) {
    const DeviceSceneView& scene = views->scene;
    const RayQueue::View& rays = views->rays;
    Ray ray(Point3f(rays.ox[rIdx], rays.oy[rIdx], rays.oz[rIdx]),
            Vec3f(rays.dx[rIdx], rays.dy[rIdx], rays.dz[rIdx]), kInfinity);
    MediumStackRef medRef{rays.medStackIds, rays.medStackMeta, rays.capacity, rIdx};
    if (scene.mediumCount > 0u && views->mediumQ.ox != nullptr) {
        int32_t stackMedId = LoadTopMediumIdRef(medRef, scene.materials, scene.materialExt);
        if (RayOverlapsAnyMedium(scene, ray, ah.t, stackMedId)) {
            PushMediumRayClosestHitDev(views, rIdx, depth, ah.t, ah.punctualIdx,
                                       kMediumHitAnalyticInst, ah.uv.x, ah.uv.y,
                                       Vec3f(ah.normal.x, ah.normal.y, ah.normal.z));
            return;
        }
    }
    uint32_t packedPix = rays.pixelIdx[rIdx];
    Vec3f beta(rays.betaR[rIdx], rays.betaG[rIdx], rays.betaB[rIdx]);
    float betaW = (rays.betaW != nullptr) ? rays.betaW[rIdx] : 0.0f;
    uint32_t depthState =
        (rays.rayDepthState != nullptr) ? rays.rayDepthState[rIdx] : PackRayDepthState(depth, 0u);
    float heroLambda = (rays.heroLambda != nullptr) ? rays.heroLambda[rIdx] : 0.0f;
    uint32_t pathState = (rays.pathState != nullptr) ? rays.pathState[rIdx] : 0u;
    uint32_t prevObjId =
        (rays.prevObjectId != nullptr) ? rays.prevObjectId[rIdx] : kNoLightLinkObjId;
    ProcessAnalyticLightHit(scene, ray, rays.prevNOct[rIdx], rays.prevPdf[rIdx],
                            UnpackRayFlags(packedPix), beta, UnpackRayPixel(packedPix), depthState,
                            ah, medRef, views->lightQ, views->film, heroLambda, betaW, pathState,
                            prevObjId);
}

PBRT_D_NOINLINE bool TryHandleSpecialClosestHitDev(const ClosestHitViews* __restrict__ views,
                                                   uint32_t rIdx, uint32_t depth,
                                                   RayHit* __restrict__ hit) {
    const DeviceSceneView& scene = views->scene;
    const RayQueue::View& rays = views->rays;
    Ray ray(Point3f(rays.ox[rIdx], rays.oy[rIdx], rays.oz[rIdx]),
            Vec3f(rays.dx[rIdx], rays.dy[rIdx], rays.dz[rIdx]), kInfinity);
    uint32_t depthState =
        (rays.rayDepthState != nullptr) ? rays.rayDepthState[rIdx] : PackRayDepthState(depth, 0u);
    uint8_t rayVisMask = GetRayVisMask(depthState);
    if (scene.extraPrimRes != nullptr) {
        float rayTime = (rays.rayTime != nullptr) ? rays.rayTime[rIdx] : 0.0f;
        ExtraPrimClosestResult ex = IntersectExtraPrimitivesClosestBVH(
            Ray(ray.o, ray.d, hit->t), rayTime, scene.extraPrimRes,
            static_cast<uint32_t>(rayVisMask));
        if (ex.primRef != 0xFFFFFFFFu) {
            hit->hit = true;
            hit->t = ex.t;
            hit->triIdx = ex.primRef;
            hit->instIdx = kMediumHitExtraPrimInst;
            hit->u = -1.0f;
            hit->v = 0.0f;
            hit->pError = Vec3f(0.0f);
        }
    }
    if (scene.hasAnalyticLights != 0u) {
        AnalyticLightHit ah{};
        if (IntersectAnalyticLightsBVH(scene, Ray(ray.o, ray.d, hit->t), &ah, rayVisMask)) {
            HandleAnalyticLightClosestHitDev(views, rIdx, depth, ah);
            return true;
        }
    }
    if (scene.mediumCount > 0u && views->mediumQ.ox != nullptr) {
        MediumStackRef medRef{rays.medStackIds, rays.medStackMeta, rays.capacity, rIdx};
        int32_t stackMedId = LoadTopMediumIdRef(medRef, scene.materials, scene.materialExt);
        if (RayOverlapsAnyMedium(scene, ray, hit->t, stackMedId)) {
            PushMediumRayClosestHitDev(views, rIdx, depth, hit->t, hit->triIdx, hit->instIdx,
                                       hit->u, hit->v, hit->pError);
            return true;
        }
    }
    return false;
}

PBRT_D_NOINLINE void PushMissClosestHitDev(const ClosestHitViews* __restrict__ views, uint32_t rIdx,
                                           uint32_t depth) {
    const RayQueue::View& rays = views->rays;
    Point3f orig(rays.ox[rIdx], rays.oy[rIdx], rays.oz[rIdx]);
    Vec3f dir(rays.dx[rIdx], rays.dy[rIdx], rays.dz[rIdx]);
    uint32_t packedPix = rays.pixelIdx[rIdx];
    Vec3f beta(rays.betaR[rIdx], rays.betaG[rIdx], rays.betaB[rIdx]);
    float betaW = (rays.betaW != nullptr) ? rays.betaW[rIdx] : 0.0f;
    uint32_t depthState =
        (rays.rayDepthState != nullptr) ? rays.rayDepthState[rIdx] : PackRayDepthState(depth, 0u);
    float heroLambda = (rays.heroLambda != nullptr) ? rays.heroLambda[rIdx] : 0.0f;
    uint32_t pathState = (rays.pathState != nullptr) ? rays.pathState[rIdx] : 0u;
    uint32_t prevObjId =
        (rays.prevObjectId != nullptr) ? rays.prevObjectId[rIdx] : kNoLightLinkObjId;
    PushMissItem(views->missQ, dir, beta, rays.prevPdf[rIdx], UnpackRayFlags(packedPix),
                 UnpackRayPixel(packedPix), UnpackSurfaceDepth(depthState), heroLambda, betaW, orig,
                 rays.prevNOct[rIdx], UnpackVolDepth(depthState), GetRayVisMask(depthState),
                 pathState, prevObjId);
}

template <bool kTwoLevel, bool kProceduralPref>
PBRT_D_NOINLINE void FinalizeClosestHitSurfaceFromViewsDev(
    const ClosestHitViews* __restrict__ views, const ClosestHitSurfaceGeom* __restrict__ g,
    uint32_t rIdx, uint32_t depth, uint32_t triIdx, uint32_t instIdx, float b1, float b2) {
    const RayQueue::View& rays = views->rays;
    Ray ray(Point3f(rays.ox[rIdx], rays.oy[rIdx], rays.oz[rIdx]),
            Vec3f(rays.dx[rIdx], rays.dy[rIdx], rays.dz[rIdx]), kInfinity);
    uint32_t packedPix = rays.pixelIdx[rIdx];
    Vec3f beta(rays.betaR[rIdx], rays.betaG[rIdx], rays.betaB[rIdx]);
    float betaW = (rays.betaW != nullptr) ? rays.betaW[rIdx] : 0.0f;
    MediumStackRef medRef{rays.medStackIds, rays.medStackMeta, rays.capacity, rIdx};
    uint32_t depthState =
        (rays.rayDepthState != nullptr) ? rays.rayDepthState[rIdx] : PackRayDepthState(depth, 0u);
    float coneSpread = (rays.coneSpread != nullptr) ? rays.coneSpread[rIdx] : 0.0f;
    float rayTime = (rays.rayTime != nullptr) ? rays.rayTime[rIdx] : 0.0f;
    float heroLambda = (rays.heroLambda != nullptr) ? rays.heroLambda[rIdx] : 0.0f;
    uint32_t pathState = (rays.pathState != nullptr) ? rays.pathState[rIdx] : 0u;
    uint32_t prevObjId =
        (rays.prevObjectId != nullptr) ? rays.prevObjectId[rIdx] : kNoLightLinkObjId;

    FinalizeClosestHitSurfaceGeom<kTwoLevel, kProceduralPref>(
        views->scene, *g, ray, rays.prevNOct[rIdx], rays.prevPdf[rIdx], UnpackRayFlags(packedPix),
        beta, UnpackRayPixel(packedPix), depthState, triIdx, instIdx, b1, b2, medRef, coneSpread,
        views->lightQ, views->matteQ, views->glossyQ, views->glassMirrorQ, views->specialMatQ,
        views->film, rayTime, heroLambda, betaW, rays.rayDiff, rIdx, pathState, prevObjId);
}

template <bool kTwoLevel, bool kProceduralPref = false>
__device__ __forceinline__ void
ResolveClosestHitItemImpl(const DeviceSceneView& scene, const ClosestHitViews* __restrict__ views,
                          const RayQueue::View& rays, uint32_t rIdx, uint32_t depth, RayHit hit) {
    if (!hit.hit) {
        hit.t = kInfinity;
        hit.triIdx = 0xFFFFFFFFu;
        hit.instIdx = 0xFFFFFFFFu;
    }
    if (scene.extraPrimRes != nullptr || scene.hasAnalyticLights != 0u ||
        (scene.mediumCount > 0u && views->mediumQ.ox != nullptr)) {
        if (TryHandleSpecialClosestHitDev(views, rIdx, depth, &hit)) {
            return;
        }
    }
    if (hit.triIdx == 0xFFFFFFFFu) {
        PushMissClosestHitDev(views, rIdx, depth);
    } else {
        Ray ray(Point3f(rays.ox[rIdx], rays.oy[rIdx], rays.oz[rIdx]),
                Vec3f(rays.dx[rIdx], rays.dy[rIdx], rays.dz[rIdx]), kInfinity);
        float coneWidth = (rays.coneWidth != nullptr) ? rays.coneWidth[rIdx] : 0.0f;
        float coneSpread = (rays.coneSpread != nullptr) ? rays.coneSpread[rIdx] : 0.0f;
        float rayTime = (rays.rayTime != nullptr) ? rays.rayTime[rIdx] : 0.0f;
        ClosestHitSurfaceGeom g{};
        if (EvalClosestHitSurfaceGeomFromPtr<kTwoLevel>(&views->scene, ray, hit.triIdx, hit.instIdx,
                                                        hit.t, hit.u, hit.v, hit.pError, coneWidth,
                                                        coneSpread, rayTime, &g)) {
            FinalizeClosestHitSurfaceFromViewsDev<kTwoLevel, kProceduralPref>(
                views, &g, rIdx, depth, hit.triIdx, hit.instIdx, hit.u, hit.v);
        }
    }
}

template <bool kTwoLevel, bool kProceduralPref, int kMinBlocks>
__global__ __launch_bounds__(128, kMinBlocks) void TraceClosestHitKernel(
    DeviceSceneView scene, const ClosestHitViews* __restrict__ views, RayQueue::View rays,
    const uint32_t* sortedRayIdx, uint32_t depth, uint32_t sampleIdx, unsigned long long* totalRays,
    uint32_t* rayCursor, uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin,
    uint32_t* gOverflowCount) {
    if (views == nullptr) return;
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
            ResolveClosestHitItemImpl<kTwoLevel, kProceduralPref>(scene, views, rays, rIdx, depth,
                                                                  hit);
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
    DeviceSceneView scene, const ClosestHitViews* __restrict__ views, RayQueue::View rays,
    const uint32_t* sortedRayIdx, uint32_t depth, const GpuProcRawHit* procRawHits) {
    if (views == nullptr) return;
    uint32_t rawCount = *rays.count;
    uint32_t rayCount = (rawCount < rays.capacity) ? rawCount : rays.capacity;
    if (rayCount == 0u || procRawHits == nullptr) return;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < rayCount; i += stride) {
        uint32_t rIdx = (sortedRayIdx != nullptr) ? sortedRayIdx[i] : i;
        const GpuProcRawHit rh = procRawHits[i];
        RayHit hit{};
        hit.hit = (rh.triIdx != 0xFFFFFFFFu);
        hit.t = rh.t;
        hit.triIdx = rh.triIdx;
        hit.instIdx = rh.instIdx;
        hit.u = rh.u;
        hit.v = rh.v;
        hit.pError = Vec3f(rh.errX, rh.errY, rh.errZ);
        ResolveClosestHitItemImpl<kTwoLevel, true>(scene, views, rays, rIdx, depth, hit);
    }
}

template <bool kTwoLevel>
PBRT_D_NOINLINE void FinalizeSssHitDev(const SssTraceViews* __restrict__ views, uint32_t i,
                                       bool hasHit, float rawHitT, uint32_t triIdx,
                                       uint32_t instIdx, float u, float v) {
    const DeviceSceneView& scene = views->scene;
    const SssRayQueue::View& sssRays = views->sssRays;
    Ray ray(Point3f(sssRays.ox[i], sssRays.oy[i], sssRays.oz[i]),
            Vec3f(sssRays.dx[i], sssRays.dy[i], sssRays.dz[i]), sssRays.tMax[i]);
    uint32_t targetObjId = sssRays.sssObjId[i];
    float rayTime = (sssRays.rayTime != nullptr) ? sssRays.rayTime[i] : 0.0f;
    SssTriangleHitResolved sssHit{};
    float hitT = 0.0f;
    float coneSpread = sssRays.coneSpread[i];
    bool gotHit = false;
    if (scene.extraPrimRes != nullptr) {
        Ray spRay(ray.o, ray.d, hasHit ? rawHitT : ray.tMax);
        ExtraPrimHit bestSp{};
        if (IntersectExtraPrimitivesSssBVH(spRay, rayTime, targetObjId, scene.extraPrimRes,
                                           &bestSp)) {
            sssHit.p = bestSp.p;
            sssHit.errDist = bestSp.errDist;
            sssHit.ng = bestSp.ng;
            sssHit.ns = bestSp.ng;
            sssHit.uv = bestSp.uv;
            sssHit.hitConeWidth = sssRays.coneWidth[i] + bestSp.t * coneSpread;
            sssHit.coneFootprint = sssHit.hitConeWidth;
            hitT = bestSp.t;
            gotHit = true;
        }
    }
    if (!gotHit) {
        if (!hasHit) return;
        hitT = rawHitT;
        if constexpr (kTwoLevel) {
            ResolveSssTriangleHitGeomDev<true>(scene, triIdx, instIdx, u, v, rayTime, &sssHit);
            sssHit.hitConeWidth = sssRays.coneWidth[i] + rawHitT * coneSpread;
            sssHit.coneFootprint = sssHit.hitConeWidth * sssHit.coneFootprint /
                                   fmaxf(0.15f, fabsf(Dot(sssHit.ns, -ray.d)));
        } else {
            sssHit = ResolveSssTriangleHit<false>(scene, triIdx, instIdx, rawHitT, u, v, -ray.d,
                                                  sssRays.coneWidth[i], coneSpread, rayTime);
        }
    }

    Point3f entryP(sssRays.entryPx[i], sssRays.entryPy[i], sssRays.entryPz[i]);
    Vec3f alb(sssRays.albR[i], sssRays.albG[i], sssRays.albB[i]);
    Vec3f mfp(sssRays.mfpR[i], sssRays.mfpG[i], sssRays.mfpB[i]);
    Vec3f beta(sssRays.betaR[i], sssRays.betaG[i], sssRays.betaB[i]);
    MediumStackRef medRef{sssRays.medStackIds, sssRays.medStackMeta, sssRays.capacity, i};
    uint32_t depthState =
        (sssRays.rayDepthState != nullptr) ? sssRays.rayDepthState[i] : PackRayDepthState(0u, 0u);
    float heroLambda = (sssRays.heroLambda != nullptr) ? sssRays.heroLambda[i] : 0.0f;
    float betaW = (sssRays.betaW != nullptr) ? sssRays.betaW[i] : 0.0f;
    uint32_t pathState = (sssRays.pathState != nullptr) ? sssRays.pathState[i] : 0u;
    PushSssWalkHit(views->sssWalkQ, sssHit.p, hitT, sssHit.errDist, -ray.d, sssHit.ng, sssHit.ns,
                   entryP, sssRays.entryNOct[i], alb, mfp, sssHit.uv, sssHit.coneFootprint, beta,
                   targetObjId, sssRays.sssMatId[i], sssRays.sssFlags[i], sssRays.pixelIdx[i],
                   medRef, depthState, sssHit.hitConeWidth, coneSpread, rayTime, heroLambda, betaW,
                   pathState);
}

template <bool kTwoLevel, bool kProceduralOpacity>
__device__ __forceinline__ void
TraceSssRaysImpl(const DeviceSceneView& scene, const SssTraceViews* __restrict__ views,
                 SssRayQueue::View sssRays, uint32_t sampleIdx, unsigned long long* totalRays,
                 uint32_t* rayCursor, uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin,
                 uint32_t* gOverflowCount, uint32_t* sStackBase, uint16_t* sStackMask,
                 uint16_t* sStackTMin) {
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

            if (hit.hit || scene.extraPrimRes != nullptr) {
                FinalizeSssHitDev<kTwoLevel>(views, i, hit.hit, hit.t, hit.triIdx, hit.instIdx,
                                             hit.u, hit.v);
            }
        });
}

template <bool kTwoLevel>
__global__ __launch_bounds__(128, 3) void TraceSssRaysKernel(
    DeviceSceneView scene, const SssTraceViews* __restrict__ views, SssRayQueue::View sssRays,
    uint32_t sampleIdx, unsigned long long* totalRays, uint32_t* rayCursor, uint32_t* gOverflowBase,
    uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount) {
    if (views == nullptr) return;
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackTMin[kCWBVHSharedStackDepth * kBlockSize];
    TraceSssRaysImpl<kTwoLevel, false>(scene, views, sssRays, sampleIdx, totalRays, rayCursor,
                                       gOverflowBase, gOverflowMaskTMin, gOverflowCount, sStackBase,
                                       sStackMask, sStackTMin);
}

template <bool kTwoLevel>
__global__ __launch_bounds__(128, 2) void TraceSssRaysProcKernel(
    DeviceSceneView scene, const SssTraceViews* __restrict__ views, SssRayQueue::View sssRays,
    uint32_t sampleIdx, unsigned long long* totalRays, uint32_t* rayCursor, uint32_t* gOverflowBase,
    uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount) {
    if (views == nullptr) return;
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackTMin[kCWBVHSharedStackDepth * kBlockSize];
    TraceSssRaysImpl<kTwoLevel, true>(scene, views, sssRays, sampleIdx, totalRays, rayCursor,
                                      gOverflowBase, gOverflowMaskTMin, gOverflowCount, sStackBase,
                                      sStackMask, sStackTMin);
}

PBRT_D_NOINLINE Vec3f ComputeMissSpectralRgbDev(const float* __restrict__ rgb2specLut, Vec3f le,
                                                float weight, float4 beta4, float heroLambda,
                                                bool isBounce, float indirectClamp) {
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(heroLambda, &sw);
    float4 le4 = EvalRgbSpectrum4(rgb2specLut, le, sw.lambda);
    if (sw.secondaryTerminated) le4 = TerminateSecondary4(le4);
    float4 rad4 = Scale4(Mul4(beta4, le4), weight);
    if (isBounce) rad4 = ClampRadiance4(rad4, indirectClamp);
    return SpectralToLinearRGB4(rad4, heroLambda);
}

PBRT_D Vec3f ComputeMissRgb(const float* __restrict__ rgb2specLut, const Vec3f& le, float weight,
                            float4 beta4, float heroLambda, bool isBounce, float indirectClamp) {
    if (heroLambda != 0.0f) {
        return ComputeMissSpectralRgbDev(rgb2specLut, le, weight, beta4, heroLambda, isBounce,
                                         indirectClamp);
    }
    Vec3f rad = BetaVec3(beta4) * le * weight;
    if (isBounce) rad = ClampRadiance(rad, indirectClamp);
    return rad;
}

PBRT_D_NOINLINE void DepositMultiMissPassDev(const ClosestHitViews* __restrict__ views, uint32_t i,
                                             uint32_t flags, Vec3f dir, Vec3f le, Vec3f envRgb,
                                             float weight, float indirectClamp) {
    const DeviceSceneView* scene = &views->scene;
    const MissQueue::View& missQ = views->missQ;
    uint32_t surfDepth = UnpackHitSurfaceDepth(flags);
    uint32_t volDepth = UnpackHitVolDepth(flags);
    bool isBounce =
        (surfDepth > 0u) || ((flags & kPixelFlagMediumScatter) != 0u) || (volDepth > 0u);
    float4 beta4 = MakeBeta4(Vec3f(missQ.betaR[i], missQ.betaG[i], missQ.betaB[i]),
                             (missQ.betaW != nullptr) ? missQ.betaW[i] : 0.0f);
    float heroLambda = (missQ.heroLambda != nullptr) ? missQ.heroLambda[i] : 0.0f;
    float clampScale = 1.0f;
    if (isBounce && indirectClamp > 0.0f) {
        Vec3f unclampedTot =
            ComputeMissRgb(scene->rgb2specLut, le, weight, beta4, heroLambda, false, 0.0f);
        float uLum = Luminance(unclampedTot);
        float cLum = Luminance(envRgb);
        if (uLum > 1e-12f && cLum < uLum) {
            clampScale = cLum / uLum;
        }
    }
    uint32_t pix = missQ.pixelIdx[i];
    float filterWeight =
        (views->film.curFilterWeight != nullptr) ? views->film.curFilterWeight[pix] : 1.0f;
    uint32_t pathState = (missQ.pathState != nullptr) ? missQ.pathState[i] : 0u;
    uint32_t prevObjId = (surfDepth > 0u && missQ.prevObjectId != nullptr) ? missQ.prevObjectId[i]
                                                                           : kNoLightLinkObjId;
    uint8_t rayVisMask = UnpackHitRayVisMask(flags);
    uint8_t lpeS = UnpackLpeState(pathState);
    for (uint32_t k = 0u; k < scene->infiniteLightCount; ++k) {
        if (!IsInfiniteLightVisible(scene->passRes, k, rayVisMask) ||
            !IsInfiniteLightLinked(scene->passRes, prevObjId, k)) {
            continue;
        }
        Vec3f lek = EvalSingleInfiniteLight(scene->infiniteLights[k], dir);
        if (MaxComponent(lek) <= 0.0f) continue;
        Vec3f rgbK =
            ComputeMissRgb(scene->rgb2specLut, lek, weight, beta4, heroLambda, false, 0.0f) *
            clampScale;
        DepositPassRadianceFromPathDev(views->film.passFilm, filterWeight, pix, rgbK, lpeS,
                                       kLpeLightEnv, GetInfiniteLightGroup(scene->passRes, k));
    }
}

PBRT_D_NOINLINE void DepositHitRadianceToFilmDev(const ClosestHitViews* __restrict__ views,
                                                 uint32_t idx, uint32_t lid, uint32_t flags,
                                                 Vec3f outRgb) {
    uint32_t pix = (lid == 0xFFFFFFFFu) ? views->missQ.pixelIdx[idx] : views->lightQ.pixelIdx[idx];
    uint32_t surfDepth = UnpackHitSurfaceDepth(flags);
    uint32_t volDepth = UnpackHitVolDepth(flags);
    bool isDirect = (surfDepth == 0u && volDepth <= 1u) || (surfDepth == 1u && volDepth == 0u);
    AddFilmRadiance(views->film, pix, outRgb, isDirect);
    if (lid != 0xFFFFFFFFu && views->film.passFilm != nullptr &&
        (views->film.passFilm->passAovFlags & (kPassAovLightGroups | kPassAovLpe)) != 0u) {
        bool isAnalytic = (lid & kHitLightAnalyticFlag) != 0u;
        uint32_t groupId =
            isAnalytic ? GetPunctualLightGroup(views->scene.passRes, lid & ~kHitLightAnalyticFlag)
                       : GetAreaLightGroup(views->scene.passRes, lid);
        uint8_t lightSym = isAnalytic ? kLpeLightPunctual : kLpeLightArea;
        const uint32_t* pathStateArr = views->lightQ.pathState;
        uint8_t curLpeState = (pathStateArr != nullptr) ? UnpackLpeState(pathStateArr[idx]) : 0u;
        float fw =
            (views->film.curFilterWeight != nullptr) ? views->film.curFilterWeight[pix] : 1.0f;
        DepositPassRadianceFromPathDev(views->film.passFilm, fw, pix, outRgb, curLpeState, lightSym,
                                       groupId);
    }
    if (((flags & kPixelFlagMediumScatter) != 0u) || (volDepth > 0u)) {
        AddFilmVolumeRadiance(views->film, pix, outRgb, (surfDepth == 0u && volDepth == 1u));
    }
}

PBRT_D_NOINLINE void EvalMissInfiniteLightsDev(const ClosestHitViews* __restrict__ views,
                                               uint32_t i, uint32_t flags, float indirectClamp) {
    const DeviceSceneView* scene = &views->scene;
    const MissQueue::View& missQ = views->missQ;
    Vec3f dir(missQ.dx[i], missQ.dy[i], missQ.dz[i]);
    uint32_t surfDepth = UnpackHitSurfaceDepth(flags);
    uint32_t volDepth = UnpackHitVolDepth(flags);
    uint32_t prevObjId = (surfDepth > 0u && missQ.prevObjectId != nullptr) ? missQ.prevObjectId[i]
                                                                           : kNoLightLinkObjId;
    uint8_t rayVisMask = UnpackHitRayVisMask(flags);
    Vec3f le(0.0f);
    if (scene->passRes != nullptr &&
        (scene->passRes->passFlags & (kPassFlagHasLightVis | kPassFlagHasLightLinks)) != 0u) {
        for (uint32_t k = 0u; k < scene->infiniteLightCount; ++k) {
            if (IsInfiniteLightVisible(scene->passRes, k, rayVisMask) &&
                IsInfiniteLightLinked(scene->passRes, prevObjId, k)) {
                le += EvalSingleInfiniteLight(scene->infiniteLights[k], dir);
            }
        }
    } else {
        le = EvalAllInfiniteLightsList(scene->infiniteLights, scene->infiniteLightCount, dir);
    }
    if (MaxComponent(le) <= 0.0f) return;

    bool isBounce =
        (surfDepth > 0u) || ((flags & kPixelFlagMediumScatter) != 0u) || (volDepth > 0u);
    float weight = 1.0f;
    if (isBounce && (flags & kPixelFlagSpecular) == 0u && scene->probEnv > 0.0f) {
        float envPdf = 0.0f;
        if (scene->portalCount > 0u && scene->portals != nullptr) {
            bool hasPrevO = (missQ.prevOx != nullptr);
            Point3f prevO = hasPrevO ? Point3f(missQ.prevOx[i], missQ.prevOy[i], missQ.prevOz[i])
                                     : Point3f(0.0f);
            bool hasPrevNormal =
                hasPrevO && ((flags & (kPixelFlagMediumScatter | kPixelFlagTwoSided)) == 0u);
            Normal3f prevN =
                hasPrevNormal ? DecodeOctNormal(missQ.prevNOct[i]) : Normal3f(0.0f, 1.0f, 0.0f);
            envPdf = InfiniteLightsPdfWithPortalsList(
                scene->infiniteLights, scene->infiniteLightCount, scene->portals,
                scene->portalCount, prevO, prevN, hasPrevNormal, dir);
        } else {
            envPdf = InfiniteLightsPdfList(scene->infiniteLights, scene->infiniteLightCount, dir);
        }
        weight = PowerHeuristic(1, missQ.prevPdf[i], 1, envPdf * scene->probEnv);
    }
    float4 beta4 = MakeBeta4(Vec3f(missQ.betaR[i], missQ.betaG[i], missQ.betaB[i]),
                             (missQ.betaW != nullptr) ? missQ.betaW[i] : 0.0f);
    float heroLambda = (missQ.heroLambda != nullptr) ? missQ.heroLambda[i] : 0.0f;
    Vec3f envRgb =
        ComputeMissRgb(scene->rgb2specLut, le, weight, beta4, heroLambda, isBounce, indirectClamp);
    if (!IsFinite(envRgb)) return;
    const GpuPassFilmView* passFilm = views->film.passFilm;
    if (passFilm != nullptr &&
        (passFilm->passAovFlags & (kPassAovLightGroups | kPassAovLpe)) != 0u) {
        uint32_t pix = missQ.pixelIdx[i];
        float filterWeight =
            (views->film.curFilterWeight != nullptr) ? views->film.curFilterWeight[pix] : 1.0f;
        uint32_t pathState = (missQ.pathState != nullptr) ? missQ.pathState[i] : 0u;
        if (scene->infiniteLightCount == 1u) {
            DepositPassRadianceFromPathDev(passFilm, filterWeight, pix, envRgb,
                                           UnpackLpeState(pathState), kLpeLightEnv,
                                           GetInfiniteLightGroup(scene->passRes, 0u));
        } else {
            DepositMultiMissPassDev(views, i, flags, dir, le, envRgb, weight, indirectClamp);
        }
    }
    if (envRgb.x != 0.0f || envRgb.y != 0.0f || envRgb.z != 0.0f) {
        DepositHitRadianceToFilmDev(views, i, 0xFFFFFFFFu, flags, envRgb);
    }
}

PBRT_D_NOINLINE void EvalMissSunDiskDev(const ClosestHitViews* __restrict__ views, uint32_t i,
                                        uint32_t flags, float indirectClamp) {
    const DeviceSceneView* scene = &views->scene;
    const MissQueue::View& missQ = views->missQ;
    uint32_t surfDepth = UnpackHitSurfaceDepth(flags);
    uint32_t prevObjId = (surfDepth > 0u && missQ.prevObjectId != nullptr) ? missQ.prevObjectId[i]
                                                                           : kNoLightLinkObjId;
    uint8_t rayVisMask = UnpackHitRayVisMask(flags);
    if (!IsInfiniteLightVisible(scene->passRes, 0u, rayVisMask) ||
        !IsInfiniteLightLinked(scene->passRes, prevObjId, 0u)) {
        return;
    }
    Vec3f dir(missQ.dx[i], missQ.dy[i], missQ.dz[i]);
    Vec3f sunLe = EvalSunDiskRadiance(*scene->sunDisk, dir);
    if (MaxComponent(sunLe) <= 0.0f) return;
    uint32_t volDepth = UnpackHitVolDepth(flags);
    bool isBounce =
        (surfDepth > 0u) || ((flags & kPixelFlagMediumScatter) != 0u) || (volDepth > 0u);
    float weight = 1.0f;
    if (isBounce && (flags & kPixelFlagSpecular) == 0u && scene->probSunDisk > 0.0f) {
        float sunPdf = SunDiskPdf(*scene->sunDisk, dir) * scene->probSunDisk;
        weight = PowerHeuristic(1, missQ.prevPdf[i], 1, sunPdf);
    }
    float4 beta4 = MakeBeta4(Vec3f(missQ.betaR[i], missQ.betaG[i], missQ.betaB[i]),
                             (missQ.betaW != nullptr) ? missQ.betaW[i] : 0.0f);
    float heroLambda = (missQ.heroLambda != nullptr) ? missQ.heroLambda[i] : 0.0f;
    Vec3f sunRgb = ComputeMissRgb(scene->rgb2specLut, sunLe, weight, beta4, heroLambda, isBounce,
                                  indirectClamp);
    if (!IsFinite(sunRgb)) return;
    const GpuPassFilmView* passFilm = views->film.passFilm;
    if (passFilm != nullptr &&
        (passFilm->passAovFlags & (kPassAovLightGroups | kPassAovLpe)) != 0u) {
        uint32_t pix = missQ.pixelIdx[i];
        float filterWeight =
            (views->film.curFilterWeight != nullptr) ? views->film.curFilterWeight[pix] : 1.0f;
        uint32_t pathState = (missQ.pathState != nullptr) ? missQ.pathState[i] : 0u;
        DepositPassRadianceFromPathDev(passFilm, filterWeight, pix, sunRgb,
                                       UnpackLpeState(pathState), kLpeLightEnv,
                                       GetInfiniteLightGroup(scene->passRes, 0u));
    }
    if (sunRgb.x != 0.0f || sunRgb.y != 0.0f || sunRgb.z != 0.0f) {
        DepositHitRadianceToFilmDev(views, i, 0xFFFFFFFFu, flags, sunRgb);
    }
}

__global__ __launch_bounds__(128,
                             5) void HandleMissRaysKernel(const ClosestHitViews* __restrict__ views,
                                                          uint32_t depth, float indirectClamp,
                                                          bool suppressPrimaryEnv) {
    if (views == nullptr || !SceneHasInfiniteOrSunLight(views->scene)) return;
    const MissQueue::View& missQ = views->missQ;
    uint32_t rawCount = *missQ.count;
    uint32_t count = (rawCount < missQ.capacity) ? rawCount : missQ.capacity;
    if (count == 0u) return;

    (void)depth;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t flags = missQ.flags[i];
        uint32_t surfDepth = UnpackHitSurfaceDepth(flags);
        uint32_t volDepth = UnpackHitVolDepth(flags);
        bool isBounce =
            (surfDepth > 0u) || ((flags & kPixelFlagMediumScatter) != 0u) || (volDepth > 0u);
        if (suppressPrimaryEnv && !isBounce) continue;
        if (surfDepth > 0u && (flags & kPixelFlagRestirHandled) != 0u) continue;
        if (views->scene.infiniteLights != nullptr && views->scene.infiniteLightCount > 0u) {
            EvalMissInfiniteLightsDev(views, i, flags, indirectClamp);
        }
        if (views->scene.sunDisk != nullptr && views->scene.sunDisk->enabled != 0u) {
            EvalMissSunDiskDev(views, i, flags, indirectClamp);
        }
    }
}

PBRT_D_NOINLINE Vec3f EvalAreaLightSpectralContribDev(const DeviceSceneView* __restrict__ scene,
                                                      Vec3f rad, Vec3f texCol, int32_t lightSpdId,
                                                      uint32_t texFlags, float4 beta4, float weight,
                                                      float heroLambda, bool isBounce,
                                                      float indirectClamp) {
    SampledWavelengths sw = ReconstructHeroWavelengths(heroLambda);
    float4 le4 = EvalRgbOrSpd4Sw(*scene, rad, lightSpdId, sw);
    if (lightSpdId >= 0 && (texFlags & 1u) != 0u) {
        if ((texFlags & 2u) != 0u) {
            le4 = Scale4(le4, texCol.x);
        } else {
            le4 = Mul4(le4, EvalRgbOrSpd4Sw(*scene, texCol, -1, sw));
        }
    }
    float4 contrib4 = Scale4(Mul4(beta4, le4), weight);
    if (isBounce) contrib4 = ClampRadiance4(contrib4, indirectClamp);
    return SpectralToLinearRGB4(contrib4, heroLambda);
}

PBRT_D Vec3f FinalizeAreaLightHitRgbDev(const DeviceSceneView* __restrict__ scene,
                                        const HitAreaLightQueue::View& lightQ, uint32_t i,
                                        Vec3f rad, Vec3f texCol, int32_t lightSpdId,
                                        uint32_t texFlags, float weight, bool isBounce,
                                        float indirectClamp) {
    Vec3f beta(lightQ.betaR[i], lightQ.betaG[i], lightQ.betaB[i]);
    float heroLambda = (lightQ.heroLambda != nullptr) ? lightQ.heroLambda[i] : 0.0f;
    if (heroLambda != 0.0f) {
        float betaW = (lightQ.betaW != nullptr) ? lightQ.betaW[i] : 0.0f;
        return EvalAreaLightSpectralContribDev(scene, rad, texCol, lightSpdId, texFlags,
                                               MakeBeta4(beta, betaW), weight, heroLambda, isBounce,
                                               indirectClamp);
    }
    Vec3f contrib = beta * rad * weight;
    if (isBounce) contrib = ClampRadiance(contrib, indirectClamp);
    return contrib;
}

PBRT_D_NOINLINE void EvalAnalyticLightHitDev(const ClosestHitViews* __restrict__ views, uint32_t i,
                                             uint32_t lid, uint32_t flags, float indirectClamp) {
    const DeviceSceneView* scene = &views->scene;
    const HitAreaLightQueue::View& lightQ = views->lightQ;
    uint32_t pIdx = lid & ~kHitLightAnalyticFlag;
    if (pIdx >= scene->punctualLightCount || scene->punctualLights == nullptr) return;
    uint32_t surfDepth = UnpackHitSurfaceDepth(flags);
    uint32_t volDepth = UnpackHitVolDepth(flags);
    bool isBounce =
        (surfDepth > 0u) || ((flags & kPixelFlagMediumScatter) != 0u) || (volDepth > 0u);
    uint32_t linkObjId = (surfDepth > 0u && lightQ.prevObjectId != nullptr) ? lightQ.prevObjectId[i]
                                                                            : kNoLightLinkObjId;
    uint8_t rayVisMask = UnpackHitRayVisMask(flags);
    if (!IsPunctualLightVisible(scene->passRes, pIdx, rayVisMask)) return;
    if (!IsPunctualLightLinked(scene->passRes, linkObjId, pIdx)) return;
    Vec3f wi(lightQ.dirX[i], lightQ.dirY[i], lightQ.dirZ[i]);
    const GpuPunctualLight& pl = scene->punctualLights[pIdx];
    auto type = static_cast<PunctualLightType>(pl.type);
    if (type == PunctualLightType::kDisk || type == PunctualLightType::kQuad) {
        Normal3f ln = (type == PunctualLightType::kQuad) ? QuadLightNormal(pl)
                                                         : Normal3f(Normalize(pl.direction));
        bool doubleSided = (pl.flags & kPunctualFlagDoubleSided) != 0u;
        float dotL = Dot(ln, -wi);
        if (!doubleSided && dotL <= 0.0f) return;
    }
    Vec3f texCol(1.0f);
    uint32_t texFlags = 0u;
    if (pl.ProfileTexId() >= 0 && static_cast<uint32_t>(pl.ProfileTexId()) < scene->textureCount) {
        if (type == PunctualLightType::kSphere || type == PunctualLightType::kDisk) {
            texCol = EvalPhotometricProfile(pl, -wi, scene->textures, scene->textureCount);
            texFlags = 1u | (((pl.flags & kPunctualFlagScalarProfile) != 0u) ? 2u : 0u);
        } else if (type == PunctualLightType::kQuad) {
            int32_t tid = pl.ProfileTexId();
            if ((pl.flags & kPunctualFlagScalarProfile) != 0u) {
                texCol = Vec3f(tex2D<float>(scene->textures[tid], lightQ.uvX[i], lightQ.uvY[i]));
                texFlags = 3u;
            } else {
                float4 c = tex2D<float4>(scene->textures[tid], lightQ.uvX[i], lightQ.uvY[i]);
                texCol = Vec3f(c.x, c.y, c.z);
                texFlags = 1u;
            }
        }
    }
    Vec3f rad = pl.colorIntensity * texCol;
    int32_t lightSpdId = pl.spdId;
    if (Luminance(rad) <= 0.0f && (lightSpdId < 0 || Luminance(texCol) <= 0.0f)) return;

    float weight = 1.0f;
    if (isBounce && (flags & kPixelFlagSpecular) == 0u && scene->lightNodeCount > 0u) {
        Point3f prevO(lightQ.prevOx[i], lightQ.prevOy[i], lightQ.prevOz[i]);
        Normal3f prevN = DecodeOctNormal(lightQ.prevNOct[i]);
        bool hasPrevNormal = (flags & (kPixelFlagMediumScatter | kPixelFlagTwoSided)) == 0u;
        float pmf = LightBVHPmfPunctual(scene->lightNodes, scene->punctualLights,
                                        scene->lightNodeCount, prevO, prevN, hasPrevNormal, pIdx);
        float solidPdf = AnalyticLightSolidAnglePdf(pl, prevO, wi);
        float lightPdf = pmf * scene->probLightBvh * solidPdf;
        weight = PowerHeuristic(1, lightQ.prevPdf[i], 1, lightPdf);
    }
    Vec3f outRgb = FinalizeAreaLightHitRgbDev(scene, lightQ, i, rad, texCol, lightSpdId, texFlags,
                                              weight, isBounce, indirectClamp);
    DepositHitRadianceToFilmDev(views, i, lid, flags, outRgb);
}

PBRT_D_NOINLINE void EvalAreaTriLightHitDev(const ClosestHitViews* __restrict__ views, uint32_t i,
                                            uint32_t lid, uint32_t flags, float indirectClamp) {
    const DeviceSceneView* scene = &views->scene;
    const HitAreaLightQueue::View& lightQ = views->lightQ;
    if (lid >= scene->lightCount || scene->lights == nullptr) return;
    uint32_t surfDepth = UnpackHitSurfaceDepth(flags);
    uint32_t volDepth = UnpackHitVolDepth(flags);
    bool isBounce =
        (surfDepth > 0u) || ((flags & kPixelFlagMediumScatter) != 0u) || (volDepth > 0u);
    uint32_t linkObjId = (surfDepth > 0u && lightQ.prevObjectId != nullptr) ? lightQ.prevObjectId[i]
                                                                            : kNoLightLinkObjId;
    uint8_t rayVisMask = UnpackHitRayVisMask(flags);
    if (!IsAreaLightVisible(scene->passRes, lid, rayVisMask)) return;
    if (!IsAreaLightLinked(scene->passRes, linkObjId, lid)) return;
    Vec3f wi(lightQ.dirX[i], lightQ.dirY[i], lightQ.dirZ[i]);
    const GpuAreaLight& light = scene->lights[lid];
    float dotLight = Dot(light.normal, -wi);
    float cosLight = light.IsDoubleSided() ? fabsf(dotLight) : dotLight;
    if (cosLight <= 0.0f) return;

    float b1 = lightQ.uvX[i];
    float b2 = lightQ.uvY[i];
    float b0 = 1.0f - b1 - b2;
    Vec2f triUv = b0 * light.uv0 + b1 * light.uv1 + b2 * light.uv2;

    Vec3f rad = light.radiance;
    Vec3f texCol(1.0f);
    uint32_t texFlags = 0u;
    int32_t lightSpdId = light.spdId;
    if (light.emissiveTexId >= 0 &&
        static_cast<uint32_t>(light.emissiveTexId) < scene->textureCount) {
        float4 emTex = SampleTexDev(*scene, light.emissiveTexId, triUv.x, triUv.y);
        texCol = Vec3f(emTex.x, emTex.y, emTex.z);
        texFlags = 1u;
        rad *= texCol;
    }
    if (Luminance(rad) <= 0.0f && lightSpdId < 0) return;

    float weight = 1.0f;
    if (isBounce && (flags & kPixelFlagSpecular) == 0u && scene->lightNodeCount > 0u) {
        Point3f prevO(lightQ.prevOx[i], lightQ.prevOy[i], lightQ.prevOz[i]);
        Normal3f prevN = DecodeOctNormal(lightQ.prevNOct[i]);
        bool hasPrevNormal = (flags & (kPixelFlagMediumScatter | kPixelFlagTwoSided)) == 0u;
        float pmf = LightBVHPmf(scene->lightNodes, scene->lights, scene->lightNodeCount, prevO,
                                prevN, hasPrevNormal, lid);
        float texPdf = 1.0f;
        if (light.distId >= 0 && scene->lightAliasEntries != nullptr &&
            scene->lightAliasDescs != nullptr &&
            static_cast<uint32_t>(light.distId) < scene->lightAliasDescCount) {
            Vec2f uSquare = InvertUniformTriangle(b0, b1);
            texPdf = AliasTable2DPdf(scene->lightAliasEntries, scene->lightAliasDescs[light.distId],
                                     uSquare);
        }
        float hitDist = lightQ.hitDist[i];
        float lightPdf = pmf * scene->probLightBvh * (texPdf * hitDist * hitDist) /
                         (fmaxf(light.area, 1e-10f) * cosLight);
        weight = PowerHeuristic(1, lightQ.prevPdf[i], 1, lightPdf);
    }
    Vec3f outRgb = FinalizeAreaLightHitRgbDev(scene, lightQ, i, rad, texCol, lightSpdId, texFlags,
                                              weight, isBounce, indirectClamp);
    DepositHitRadianceToFilmDev(views, i, lid, flags, outRgb);
}

__global__
__launch_bounds__(128, 5) void HandleAreaLightHitsKernel(const ClosestHitViews* __restrict__ views,
                                                         uint32_t depth, float indirectClamp) {
    if (views == nullptr) return;
    const HitAreaLightQueue::View& lightQ = views->lightQ;
    uint32_t rawCount = *lightQ.count;
    uint32_t count = (rawCount < lightQ.capacity) ? rawCount : lightQ.capacity;
    if (count == 0u) return;

    (void)depth;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t flags = lightQ.flags[i];
        uint32_t surfDepth = UnpackHitSurfaceDepth(flags);
        if (surfDepth > 0u && (flags & kPixelFlagRestirHandled) != 0u) continue;
        if (surfDepth >= 2u && (flags & kPixelFlagSpecular) != 0u && lightQ.prevPdf[i] < 0.0f) {
            continue;
        }
        uint32_t lid = lightQ.lightId[i];
        if ((lid & kHitLightAnalyticFlag) != 0u) {
            EvalAnalyticLightHitDev(views, i, lid, flags, indirectClamp);
        } else {
            EvalAreaTriLightHitDev(views, i, lid, flags, indirectClamp);
        }
    }
}

template <bool kTwoLevel, bool kProceduralOpacity, bool kShadowLink>
__device__ __forceinline__ void
TraceShadowRaysImpl(const DeviceSceneView& scene, const ShadowTraceViews* __restrict__ views,
                    const ShadowRayQueue::View& shadowQ, uint32_t sampleIdx,
                    unsigned long long* totalRays, uint32_t* rayCursor, uint32_t* gOverflowBase,
                    uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount, uint32_t* sStackBase,
                    uint16_t* sStackMask, uint8_t* restirOccluded) {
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
            if (restirOccluded != nullptr) {
                restirOccluded[shadowQ.pixelIdx[i]] = occ ? 1u : 0u;
                return;
            }
            if (!occ) {
                FinalizeShadowVisibilityFromViews<false>(views, i, ray, alphaHash, rayTime);
            }
        });
}

template <bool kTwoLevel, bool kShadowLink, int kMinBlocks>
__global__ __launch_bounds__(128, kMinBlocks) void TraceShadowRaysKernel(
    DeviceSceneView scene, const ShadowTraceViews* __restrict__ views, ShadowRayQueue::View shadowQ,
    uint32_t sampleIdx, unsigned long long* totalRays, uint32_t* rayCursor, uint32_t* gOverflowBase,
    uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount, uint8_t* restirOccluded) {
    if (views == nullptr) return;
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    TraceShadowRaysImpl<kTwoLevel, false, kShadowLink>(
        scene, views, shadowQ, sampleIdx, totalRays, rayCursor, gOverflowBase, gOverflowMaskTMin,
        gOverflowCount, sStackBase, sStackMask, restirOccluded);
}

template <bool kTwoLevel>
__global__ __launch_bounds__(128, 2) void TraceShadowRaysProcKernel(
    DeviceSceneView scene, const ShadowTraceViews* __restrict__ views, ShadowRayQueue::View shadowQ,
    uint32_t sampleIdx, unsigned long long* totalRays, uint32_t* rayCursor, uint32_t* gOverflowBase,
    uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount, uint8_t* restirOccluded) {
    if (views == nullptr) return;
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    TraceShadowRaysImpl<kTwoLevel, true, true>(
        scene, views, shadowQ, sampleIdx, totalRays, rayCursor, gOverflowBase, gOverflowMaskTMin,
        gOverflowCount, sStackBase, sStackMask, restirOccluded);
}

template <bool kTwoLevel, bool kShadowLink = false>
PBRT_D_NOINLINE ShadowCrossingResult StepShadowInterfaceCrossingImpl(
    const DeviceSceneView* __restrict__ scenePtr, const Ray& segRay, RayHit hit, uint32_t alphaHash,
    uint32_t crossing, float rayTime, float heroLambda, const uint8_t* restirOccluded,
    float4& totalTr4, Point3f& curO, float& remT, MediumStack& curStack,
    uint64_t shadowLinkMask = kDefaultLinkMask) {
    const DeviceSceneView& scene = *scenePtr;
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
    DeviceSceneView scene, const ShadowTraceViews* __restrict__ views, ShadowRayQueue::View shadowQ,
    uint32_t sampleIdx, unsigned long long* totalRays, uint32_t* rayCursor, uint32_t* gOverflowBase,
    uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount, uint8_t* restirOccluded) {
    if (views == nullptr) return;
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
                    &views->scene, segRay, hit, alphaHash, crossing, rayTime, heroLambda,
                    restirOccluded, totalTr4, curO, remT, curStack, shMask);
                if (cr != ShadowCrossingResult::kContinue) {
                    occ = (cr != ShadowCrossingResult::kReachedLight);
                    break;
                }
            }

            if (restirOccluded != nullptr) {
                restirOccluded[shadowQ.pixelIdx[i]] = occ ? 1u : 0u;
                return;
            }
            if (!occ) {
                FinalizeShadowVisibilityFromViews<true>(views, i, Ray(curO, dir, remT), alphaHash,
                                                        rayTime, heroLambda, totalTr4);
            }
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
    const ShadowTraceViews* __restrict__ views, ShadowRayQueue::View shadowQ,
    GpuProcShadowIfcState* procShadowIfc, const GpuProcRawHit* procRawHits, uint32_t sampleIdx,
    uint32_t crossing, bool isLastCrossing, uint8_t* restirOccluded) {
    if (views == nullptr) return;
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
            &views->scene, Ray(curO, dir, remT), hit, alphaHash, crossing, rayTime, heroLambda,
            restirOccluded, st.totalTr4, curO, remT, st.curStack, shMask);
        if (cr != ShadowCrossingResult::kContinue || isLastCrossing) {
            bool occ = (cr != ShadowCrossingResult::kReachedLight);
            if (restirOccluded != nullptr) {
                restirOccluded[shadowQ.pixelIdx[i]] = occ ? 1u : 0u;
            } else if (!occ) {
                FinalizeShadowVisibilityFromViews<true>(views, i, Ray(curO, dir, remT), alphaHash,
                                                        rayTime, heroLambda, st.totalTr4);
            }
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
        reinterpret_cast<const void*>(&TraceSssRaysKernel<false>),
        reinterpret_cast<const void*>(&TraceSssRaysKernel<true>),
        reinterpret_cast<const void*>(&TraceShadowRaysKernel<false, false, 4>),
        reinterpret_cast<const void*>(&TraceShadowRaysKernel<true, false, 4>),
        reinterpret_cast<const void*>(&TraceShadowRaysKernel<false, true, 3>),
        reinterpret_cast<const void*>(&TraceShadowRaysKernel<true, true, 3>),
        reinterpret_cast<const void*>(&TraceShadowRaysInterfaceKernel<false, false, 3>),
        reinterpret_cast<const void*>(&TraceShadowRaysInterfaceKernel<true, false, 3>),
        reinterpret_cast<const void*>(&TraceShadowRaysInterfaceKernel<false, true, 2>),
        reinterpret_cast<const void*>(&TraceShadowRaysInterfaceKernel<true, true, 2>),
        reinterpret_cast<const void*>(&TraceClosestHitKernel<false, true, 2>),
        reinterpret_cast<const void*>(&TraceClosestHitKernel<true, true, 2>),
        reinterpret_cast<const void*>(&TraceClosestHitAlphaBvhKernel<false>),
        reinterpret_cast<const void*>(&TraceClosestHitAlphaBvhKernel<true>),
        reinterpret_cast<const void*>(&TraceSssRaysProcKernel<false>),
        reinterpret_cast<const void*>(&TraceSssRaysProcKernel<true>),
        reinterpret_cast<const void*>(&TraceShadowRaysProcKernel<false>),
        reinterpret_cast<const void*>(&TraceShadowRaysProcKernel<true>),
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

void LaunchTraceClosestHit(bool twoLevel, uint32_t grid, const DeviceSceneView& scene,
                           const ClosestHitViews* dViews, RayQueue::View rays,
                           const uint32_t* sortedRayIdx, uint32_t depth, uint32_t sampleIdx,
                           unsigned long long* totalRays, uint32_t* rayCursor,
                           uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin,
                           uint32_t* gOverflowCount, cudaStream_t stream, bool useProcPref,
                           bool useProcOpacity, GpuProcRawHit* procRawHits) {
    DispatchBool(twoLevel, [&](auto twoLevelTag) {
        constexpr bool kTwoLevel = decltype(twoLevelTag)::value;
        if (useProcOpacity && procRawHits != nullptr) {
            TraceClosestHitAlphaBvhKernel<kTwoLevel><<<grid, kBlockSize, 0, stream>>>(
                scene, rays, sortedRayIdx, depth, sampleIdx, procRawHits, totalRays, rayCursor,
                gOverflowBase, gOverflowMaskTMin, gOverflowCount);
            CUDA_CHECK_LAST();
            ResolveClosestHitAlphaKernel<kTwoLevel><<<grid, kBlockSize, 0, stream>>>(
                scene, dViews, rays, sortedRayIdx, depth, procRawHits);
            CUDA_CHECK_LAST();
        } else if (useProcPref) {
            TraceClosestHitKernel<kTwoLevel, true, 2><<<grid, kBlockSize, 0, stream>>>(
                scene, dViews, rays, sortedRayIdx, depth, sampleIdx, totalRays, rayCursor,
                gOverflowBase, gOverflowMaskTMin, gOverflowCount);
            CUDA_CHECK_LAST();
        } else {
            TraceClosestHitKernel<kTwoLevel, false, 3><<<grid, kBlockSize, 0, stream>>>(
                scene, dViews, rays, sortedRayIdx, depth, sampleIdx, totalRays, rayCursor,
                gOverflowBase, gOverflowMaskTMin, gOverflowCount);
            CUDA_CHECK_LAST();
        }
    });
}

void LaunchTraceSssRays(bool twoLevel, uint32_t grid, const DeviceSceneView& scene,
                        const SssTraceViews* dViews, SssRayQueue::View sssRays, uint32_t sampleIdx,
                        unsigned long long* totalRays, uint32_t* rayCursor, uint32_t* gOverflowBase,
                        uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount, cudaStream_t stream,
                        bool useProcOpacity) {
    DispatchBool(twoLevel, [&](auto twoLevelTag) {
        constexpr bool kTwoLevel = decltype(twoLevelTag)::value;
        if (useProcOpacity) {
            TraceSssRaysProcKernel<kTwoLevel><<<grid, kBlockSize, 0, stream>>>(
                scene, dViews, sssRays, sampleIdx, totalRays, rayCursor, gOverflowBase,
                gOverflowMaskTMin, gOverflowCount);
            CUDA_CHECK_LAST();
        } else {
            TraceSssRaysKernel<kTwoLevel><<<grid, kBlockSize, 0, stream>>>(
                scene, dViews, sssRays, sampleIdx, totalRays, rayCursor, gOverflowBase,
                gOverflowMaskTMin, gOverflowCount);
            CUDA_CHECK_LAST();
        }
    });
}

void LaunchHandleMissRays(uint32_t grid, const ClosestHitViews* dViews, uint32_t depth,
                          float indirectClamp, cudaStream_t stream, bool suppressPrimaryEnv) {
    HandleMissRaysKernel<<<grid, kBlockSize, 0, stream>>>(dViews, depth, indirectClamp,
                                                          suppressPrimaryEnv);
    CUDA_CHECK_LAST();
}

void LaunchHandleAreaLightHits(uint32_t grid, const ClosestHitViews* dViews, uint32_t depth,
                               float indirectClamp, cudaStream_t stream) {
    HandleAreaLightHitsKernel<<<grid, kBlockSize, 0, stream>>>(dViews, depth, indirectClamp);
    CUDA_CHECK_LAST();
}

void LaunchTraceShadowRays(bool twoLevel, bool useInterfaceShadow, uint32_t grid,
                           const DeviceSceneView& scene, const ShadowTraceViews* dViews,
                           ShadowRayQueue::View shadowQ, uint32_t sampleIdx,
                           unsigned long long* totalRays, uint32_t* rayCursor,
                           uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin,
                           uint32_t* gOverflowCount, uint8_t* restirOccluded, cudaStream_t stream,
                           bool useProcOpacity, GpuProcRawHit* procRawHits,
                           GpuProcShadowIfcState* procShadowIfc) {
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
                        dViews, shadowQ, procShadowIfc, procRawHits, sampleIdx, crossing, isLast,
                        restirOccluded);
                    CUDA_CHECK_LAST();
                }
            } else {
                TraceShadowRaysProcKernel<kTwoLevel><<<grid, kBlockSize, 0, stream>>>(
                    scene, dViews, shadowQ, sampleIdx, totalRays, rayCursor, gOverflowBase,
                    gOverflowMaskTMin, gOverflowCount, restirOccluded);
                CUDA_CHECK_LAST();
            }
        } else if (useInterfaceShadow) {
            if (shadowQ.shadowLinkMask != nullptr) {
                TraceShadowRaysInterfaceKernel<kTwoLevel, true, 2><<<grid, kBlockSize, 0, stream>>>(
                    scene, dViews, shadowQ, sampleIdx, totalRays, rayCursor, gOverflowBase,
                    gOverflowMaskTMin, gOverflowCount, restirOccluded);
                CUDA_CHECK_LAST();
            } else {
                TraceShadowRaysInterfaceKernel<kTwoLevel, false, 3>
                    <<<grid, kBlockSize, 0, stream>>>(scene, dViews, shadowQ, sampleIdx, totalRays,
                                                      rayCursor, gOverflowBase, gOverflowMaskTMin,
                                                      gOverflowCount, restirOccluded);
                CUDA_CHECK_LAST();
            }
        } else if (shadowQ.shadowLinkMask != nullptr) {
            TraceShadowRaysKernel<kTwoLevel, true, 3><<<grid, kBlockSize, 0, stream>>>(
                scene, dViews, shadowQ, sampleIdx, totalRays, rayCursor, gOverflowBase,
                gOverflowMaskTMin, gOverflowCount, restirOccluded);
            CUDA_CHECK_LAST();
        } else {
            TraceShadowRaysKernel<kTwoLevel, false, 4><<<grid, kBlockSize, 0, stream>>>(
                scene, dViews, shadowQ, sampleIdx, totalRays, rayCursor, gOverflowBase,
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
