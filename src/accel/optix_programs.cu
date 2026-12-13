#include <optix.h>

#include "accel/cwbvh_traversal.cuh"
#include "accel/optix_launch_params.cuh"
#include "gpu/wavefront_hit_shade.cuh"
#include "sampling/sampler.cuh"
#include "spectral/spectral_eval.cuh"
#include "spectral/spectrum.cuh"

extern "C" {
__constant__ pbrt::OptixLaunchParams params;
}

namespace {

using namespace pbrt;

PBRT_D uint32_t ResolveOptixGlobalTriIdx() {
    uint32_t primIdx = optixGetPrimitiveIndex();
    if (params.twoLevel != 0u) {
        uint32_t instId = optixGetInstanceId();
        return params.scene.instances[instId].blasTriOffset + primIdx;
    }
    return primIdx;
}

PBRT_D bool PassesOptixShadowLink(uint32_t hitObjId, uint32_t rayVisMask) {
    if (rayVisMask != static_cast<uint32_t>(kVisShadow) ||
        params.shadowQ.shadowLinkMask == nullptr || params.scene.passRes == nullptr ||
        (params.scene.passRes->passFlags & kPassFlagHasShadowLinks) == 0u) {
        return true;
    }
    uint64_t shadowMask = params.shadowQ.shadowLinkMask[optixGetLaunchIndex().x];
    return IsObjectShadowLinked(params.scene.passRes, hitObjId, shadowMask);
}

} // namespace

extern "C" __global__ void __raygen__closest_hit() {
    uint32_t idx = optixGetLaunchIndex().x;
    uint32_t rawCount = *params.rays.count;
    uint32_t rayCount = (rawCount < params.rays.capacity) ? rawCount : params.rays.capacity;
    if (idx == 0u && rayCount > 0u) {
        atomicAdd(params.totalRays, static_cast<unsigned long long>(rayCount));
    }
    if (idx >= rayCount) return;

    uint32_t rIdx = (params.sortedRayIdx != nullptr) ? params.sortedRayIdx[idx] : idx;
    Ray ray(Point3f(params.rays.ox[rIdx], params.rays.oy[rIdx], params.rays.oz[rIdx]),
            Vec3f(params.rays.dx[rIdx], params.rays.dy[rIdx], params.rays.dz[rIdx]), kInfinity);
    Vec3f beta(params.rays.betaR[rIdx], params.rays.betaG[rIdx], params.rays.betaB[rIdx]);
    float betaW = (params.rays.betaW != nullptr) ? params.rays.betaW[rIdx] : 0.0f;
    uint32_t packedPix = params.rays.pixelIdx[rIdx];
    uint32_t pix = UnpackRayPixel(packedPix);
    uint32_t rayFlags = UnpackRayFlags(packedPix);
    uint32_t alphaHash =
        HashCombine(pix, HashCombine(params.sampleIdx, params.depth * 0x9E3779B9u + 1u));

    float coneWidth = (params.rays.coneWidth != nullptr) ? params.rays.coneWidth[rIdx] : 0.0f;
    float coneSpread = (params.rays.coneSpread != nullptr) ? params.rays.coneSpread[rIdx] : 0.0f;
    float rayTime = (params.rays.rayTime != nullptr) ? params.rays.rayTime[rIdx] : 0.0f;
    float heroLambda = (params.rays.heroLambda != nullptr) ? params.rays.heroLambda[rIdx] : 0.0f;

    uint32_t depthState = (params.rays.rayDepthState != nullptr)
                              ? params.rays.rayDepthState[rIdx]
                              : PackRayDepthState(params.depth, 0u);
    uint8_t rayVisMask = GetRayVisMask(depthState);

    uint32_t triIdx = 0xFFFFFFFFu;
    uint32_t instIdx = 0xFFFFFFFFu;
    uint32_t tBits = 0u;
    uint32_t uBits = 0u;
    uint32_t vBits = 0u;
    uint32_t visMaskPayload = static_cast<uint32_t>(rayVisMask);

    optixTrace(static_cast<OptixTraversableHandle>(params.traversable),
               make_float3(ray.o.x, ray.o.y, ray.o.z), make_float3(ray.d.x, ray.d.y, ray.d.z), 0.0f,
               kInfinity, rayTime, OptixVisibilityMask(rayVisMask), OPTIX_RAY_FLAG_NONE,
               kOptixRayClosest, kOptixRayTypeCount, kOptixMissClosest, triIdx, instIdx, tBits,
               uBits, vBits, alphaHash, visMaskPayload);

    float prevPdf = params.rays.prevPdf[rIdx];
    uint32_t prevNOct = params.rays.prevNOct[rIdx];
    uint32_t pathState = (params.rays.pathState != nullptr) ? params.rays.pathState[rIdx] : 0u;
    uint32_t prevObjId =
        (params.rays.prevObjectId != nullptr) ? params.rays.prevObjectId[rIdx] : kNoLightLinkObjId;
    MediumStackRef medRef{params.rays.medStackIds, params.rays.medStackMeta, params.rays.capacity,
                          rIdx};
    uint32_t surfDepth = UnpackSurfaceDepth(depthState);
    uint32_t volDepth = UnpackVolDepth(depthState);
    int32_t stackMedId =
        LoadTopMediumIdRef(medRef, params.scene.materials, params.scene.materialExt);
    float hitT = (triIdx == 0xFFFFFFFFu) ? kInfinity : __uint_as_float(tBits);
    ExtraPrimHit swEh{};
    if (params.hasHwExtraPrims == 0u && params.scene.extraPrimRes != nullptr) {
        Ray extRay(ray.o, ray.d, hitT);
        IntersectExtraPrimitivesBVH(extRay, rayTime, params.scene.extraPrimRes, &swEh, rayVisMask);
    }
    float bestT = swEh.hit ? swEh.t : hitT;
    if (params.scene.hasAnalyticLights != 0u) {
        AnalyticLightHit ah{};
        if (IntersectAnalyticLightsBVH(params.scene, Ray(ray.o, ray.d, bestT), &ah, rayVisMask)) {
            if (params.scene.mediumCount > 0u && params.mediumQ.ox != nullptr &&
                RayOverlapsAnyMedium(params.scene, ray, ah.t, stackMedId)) {
                PushMediumRayItem(params.mediumQ, ray, prevNOct, prevPdf, packedPix, medRef,
                                  depthState, coneWidth, coneSpread, beta, ah.t, ah.punctualIdx,
                                  kMediumHitAnalyticInst, ah.uv.x, ah.uv.y,
                                  Vec3f(ah.normal.x, ah.normal.y, ah.normal.z), rayTime, heroLambda,
                                  betaW, params.rays.rayDiff, rIdx, pathState, prevObjId);
            } else {
                ProcessAnalyticLightHit(params.scene, ray, prevNOct, prevPdf, rayFlags, beta, pix,
                                        depthState, ah, medRef, params.lightQ, params.film,
                                        heroLambda, betaW, pathState, prevObjId);
            }
            return;
        }
    }

    if (swEh.hit) {
        if (params.scene.mediumCount > 0u && params.mediumQ.ox != nullptr &&
            RayOverlapsAnyMedium(params.scene, ray, swEh.t, stackMedId)) {
            PushMediumRayItem(params.mediumQ, ray, prevNOct, prevPdf, packedPix, medRef, depthState,
                              coneWidth, coneSpread, beta, swEh.t, swEh.primRef,
                              kMediumHitExtraPrimInst, swEh.uv.x, swEh.uv.y, swEh.pError, rayTime,
                              heroLambda, betaW, params.rays.rayDiff, rIdx, pathState, prevObjId);
            return;
        }
        ProcessExtraPrimitiveHit(params.scene, ray, beta, pix, depthState, rayFlags, swEh, medRef,
                                 coneWidth, coneSpread, params.matteQ, params.glossyQ,
                                 params.glassMirrorQ, params.specialMatQ, params.film, rayTime,
                                 heroLambda, betaW, params.rays.rayDiff, rIdx, pathState);
        return;
    }

    if (instIdx == kOptixHitSphereInst || instIdx == kOptixHitCurveInst ||
        instIdx == kOptixHitCurveCustomInst || instIdx == kOptixHitAnalyticInst) {
        ExtraPrimHit eh{};
        if (instIdx == kOptixHitSphereInst) {
            const GpuSpherePrim sp = params.scene.spherePrims[triIdx];
            eh = BuildSphereExtraPrimHit(ray, hitT, sp.center, sp.radius, sp.matId,
                                         PackExtraPrimRef(kExtraKindSphere, triIdx), sp.matId + 1u);
        } else if (instIdx == kOptixHitCurveInst) {
            eh = BuildCurveBezierExtraPrimHit(ray, hitT, params.scene.curves[triIdx], triIdx,
                                              __uint_as_float(uBits), true);
        } else {
            uint32_t kind =
                (instIdx == kOptixHitAnalyticInst) ? kExtraKindAnalytic : kExtraKindCurve;
            uint32_t primRef = PackExtraPrimRef(kind, triIdx);
            if (!ResolveExtraPrimHitByRef(params.scene.extraPrimRes, primRef, ray, rayTime, hitT,
                                          &eh)) {
                return;
            }
        }
        if (params.scene.mediumCount > 0u && params.mediumQ.ox != nullptr &&
            RayOverlapsAnyMedium(params.scene, ray, eh.t, stackMedId)) {
            PushMediumRayItem(params.mediumQ, ray, prevNOct, prevPdf, packedPix, medRef, depthState,
                              coneWidth, coneSpread, beta, eh.t, eh.primRef,
                              kMediumHitExtraPrimInst, eh.uv.x, eh.uv.y, eh.pError, rayTime,
                              heroLambda, betaW, params.rays.rayDiff, rIdx, pathState, prevObjId);
            return;
        }
        ProcessExtraPrimitiveHit(params.scene, ray, beta, pix, depthState, rayFlags, eh, medRef,
                                 coneWidth, coneSpread, params.matteQ, params.glossyQ,
                                 params.glassMirrorQ, params.specialMatQ, params.film, rayTime,
                                 heroLambda, betaW, params.rays.rayDiff, rIdx, pathState);
        return;
    }

    float b1 = (triIdx == 0xFFFFFFFFu) ? 0.0f : __uint_as_float(uBits);
    float b2 = (triIdx == 0xFFFFFFFFu) ? 0.0f : __uint_as_float(vBits);
    Vec3f objPError(0.0f);
    if (triIdx != 0xFFFFFFFFu) {
        float b0 = 1.0f - b1 - b2;
        TriGeom tg = params.scene.triGeom[triIdx];
        if (params.scene.motionRes != nullptr &&
            (params.scene.motionRes->GetTriMotionMode() != TriMotionMode::kNone ||
             params.scene.motionRes->hasBlasTriMotion != 0u)) {
            TriVerts mv = EvalMotionTriVerts(params.scene.triGeom, params.scene.triMotion,
                                             params.scene.motionRes, triIdx, rayTime);
            tg.v0 = mv.v0;
            tg.v1 = mv.v1;
            tg.v2 = mv.v2;
        }
        objPError =
            Gamma(7) * (Vec3f(Abs(b0 * tg.v0)) + Vec3f(Abs(b1 * tg.v1)) + Vec3f(Abs(b2 * tg.v2)));
        if (params.twoLevel != 0u && instIdx != 0xFFFFFFFFu && params.scene.instances != nullptr) {
            uint32_t canonicalInstId = params.scene.instances[instIdx].instanceId;
            if (InstanceHasMotionKeys(params.scene.motionRes, canonicalInstId)) {
                float o2w[12];
                float w2o[12];
                EvalInstanceMotionMats(params.scene.motionRes, canonicalInstId, rayTime, o2w, w2o);
                Point3f pObj = b0 * tg.v0 + b1 * tg.v1 + b2 * tg.v2;
                Point3f pRay = ray.o + hitT * ray.d;
                Point3f pRayObj = TransformPoint3x4(w2o, pRay);
                objPError += Abs(pRayObj - pObj) + Gamma(7) * Vec3f(Abs(pRayObj));
            }
        }
    }

    if (params.scene.mediumCount > 0u && params.mediumQ.ox != nullptr &&
        RayOverlapsAnyMedium(params.scene, ray, hitT, stackMedId)) {
        PushMediumRayItem(params.mediumQ, ray, prevNOct, prevPdf, packedPix, medRef, depthState,
                          coneWidth, coneSpread, beta, hitT, triIdx, instIdx, b1, b2, objPError,
                          rayTime, heroLambda, betaW, params.rays.rayDiff, rIdx, pathState,
                          prevObjId);
        return;
    }

    if (triIdx == 0xFFFFFFFFu) {
        PushMissItem(params.missQ, ray.d, beta, prevPdf, rayFlags, pix, surfDepth, heroLambda,
                     betaW, ray.o, prevNOct, volDepth, rayVisMask, pathState, prevObjId);
        return;
    }

    if (params.twoLevel != 0u) {
        ProcessClosestHitSurface<true>(
            params.scene, ray, prevNOct, prevPdf, rayFlags, beta, pix, depthState, triIdx, instIdx,
            hitT, b1, b2, objPError, medRef, coneWidth, coneSpread, params.lightQ, params.matteQ,
            params.glossyQ, params.glassMirrorQ, params.specialMatQ, params.film, rayTime,
            heroLambda, betaW, params.rays.rayDiff, rIdx, pathState, prevObjId);
    } else {
        ProcessClosestHitSurface<false>(
            params.scene, ray, prevNOct, prevPdf, rayFlags, beta, pix, depthState, triIdx,
            0xFFFFFFFFu, hitT, b1, b2, objPError, medRef, coneWidth, coneSpread, params.lightQ,
            params.matteQ, params.glossyQ, params.glassMirrorQ, params.specialMatQ, params.film,
            rayTime, heroLambda, betaW, params.rays.rayDiff, rIdx, pathState, prevObjId);
    }
}

extern "C" __global__ void __closesthit__closest() {
    uint32_t triIdx = ResolveOptixGlobalTriIdx();
    uint32_t instIdx = (params.twoLevel != 0u) ? optixGetInstanceId() : 0xFFFFFFFFu;
    float2 bary = optixGetTriangleBarycentrics();
    float hitT = optixGetRayTmax();

    optixSetPayload_0(triIdx);
    optixSetPayload_1(instIdx);
    optixSetPayload_2(__float_as_uint(hitT));
    optixSetPayload_3(__float_as_uint(bary.x));
    optixSetPayload_4(__float_as_uint(bary.y));
}

extern "C" __global__ void __intersection__sphere() {
    uint32_t primIdx = optixGetPrimitiveIndex();
    const GpuSpherePrim sp = params.scene.spherePrims[primIdx];
    const uint32_t rayVisMask = optixGetPayload_6();
    if (!IsExtraPrimVisible(sp.flags, rayVisMask)) return;
    if (!PassesOptixShadowLink(sp.matId + 1u, rayVisMask)) return;
    float3 orig = optixGetWorldRayOrigin();
    float3 dir = optixGetWorldRayDirection();
    float hitT = 0.0f;
    uint32_t hitKind = 0u;
    if (IntersectSphereT(Point3f(orig.x, orig.y, orig.z), Vec3f(dir.x, dir.y, dir.z),
                         optixGetRayTmin(), optixGetRayTmax(), sp.center, sp.radius, &hitT,
                         &hitKind)) {
        optixReportIntersection(hitT, hitKind);
    }
}

extern "C" __global__ void __closesthit__sphere() {
    uint32_t primIdx = optixGetPrimitiveIndex();
    float hitT = optixGetRayTmax();

    optixSetPayload_0(primIdx);
    optixSetPayload_1(kOptixHitSphereInst);
    optixSetPayload_2(__float_as_uint(hitT));
    optixSetPayload_3(0u);
    optixSetPayload_4(0u);
}

extern "C" __global__ void __closesthit__curve() {
    uint32_t primIdx = optixGetPrimitiveIndex();
    float hitT = optixGetRayTmax();
    float curveU = optixGetCurveParameter();

    optixSetPayload_0(primIdx);
    optixSetPayload_1(kOptixHitCurveInst);
    optixSetPayload_2(__float_as_uint(hitT));
    optixSetPayload_3(__float_as_uint(curveU));
    optixSetPayload_4(0u);
}

extern "C" __global__ void __intersection__curve_custom() {
    uint32_t primIdx = optixGetPrimitiveIndex();
    if (params.scene.curves == nullptr || primIdx >= params.scene.curveCount) return;
    const uint32_t rayVisMask = optixGetPayload_6();
    if (!IsExtraPrimVisible(params.scene.curves[primIdx].flags, rayVisMask)) return;
    if (!PassesOptixShadowLink(
            GetExtraPrimObjectId(params.scene.extraPrimRes, kExtraKindCurve, primIdx),
            rayVisMask)) {
        return;
    }
    float3 orig = optixGetWorldRayOrigin();
    float3 dir = optixGetWorldRayDirection();
    float tMin = optixGetRayTmin();
    float tMax = optixGetRayTmax();
    float rayTime = optixGetRayTime();

    Ray ray(Point3f(orig.x, orig.y, orig.z), Vec3f(dir.x, dir.y, dir.z), tMax);
    ExtraPrimHit eh{};
    if (IntersectCurvePrim(ray, rayTime, params.scene.curves[primIdx], primIdx,
                           params.scene.extraPrimRes, &eh) &&
        eh.t > tMin && eh.t < tMax) {
        optixReportIntersection(eh.t, 0u, __float_as_uint(eh.uv.x), __float_as_uint(eh.uv.y));
    }
}

extern "C" __global__ void __closesthit__curve_custom() {
    uint32_t primIdx = optixGetPrimitiveIndex();
    float hitT = optixGetRayTmax();

    optixSetPayload_0(primIdx);
    optixSetPayload_1(kOptixHitCurveCustomInst);
    optixSetPayload_2(__float_as_uint(hitT));
    optixSetPayload_3(optixGetAttribute_0());
    optixSetPayload_4(optixGetAttribute_1());
}

extern "C" __global__ void __intersection__analytic() {
    uint32_t primIdx = optixGetPrimitiveIndex();
    const GpuExtraPrimResources* res = params.scene.extraPrimRes;
    if (res == nullptr || res->analyticPrims == nullptr || primIdx >= res->analyticPrimCount) {
        return;
    }
    const uint32_t rayVisMask = optixGetPayload_6();
    if (!IsExtraPrimVisible(res->analyticPrims[primIdx].flags, rayVisMask)) return;
    if (!PassesOptixShadowLink(GetExtraPrimObjectId(res, kExtraKindAnalytic, primIdx),
                               rayVisMask)) {
        return;
    }
    float3 orig = optixGetWorldRayOrigin();
    float3 dir = optixGetWorldRayDirection();
    float tMin = optixGetRayTmin();
    float tMax = optixGetRayTmax();
    float rayTime = optixGetRayTime();

    Ray ray(Point3f(orig.x, orig.y, orig.z), Vec3f(dir.x, dir.y, dir.z), tMax);
    ExtraPrimHit eh{};
    if (IntersectAnalyticPrim(ray, rayTime, res->analyticPrims[primIdx], primIdx, res, &eh) &&
        eh.t > tMin && eh.t < tMax) {
        optixReportIntersection(eh.t, 0u, __float_as_uint(eh.uv.x), __float_as_uint(eh.uv.y));
    }
}

extern "C" __global__ void __closesthit__analytic() {
    uint32_t primIdx = optixGetPrimitiveIndex();
    float hitT = optixGetRayTmax();

    optixSetPayload_0(primIdx);
    optixSetPayload_1(kOptixHitAnalyticInst);
    optixSetPayload_2(__float_as_uint(hitT));
    optixSetPayload_3(optixGetAttribute_0());
    optixSetPayload_4(optixGetAttribute_1());
}

extern "C" __global__ void __miss__closest() {
    optixSetPayload_0(0xFFFFFFFFu);
}

extern "C" __global__ void __anyhit__curve_closest() {
    if (optixIsBackFaceHit()) {
        optixIgnoreIntersection();
        return;
    }
    uint32_t primIdx = optixGetPrimitiveIndex();
    uint8_t rayVisMask = static_cast<uint8_t>(optixGetPayload_6());
    if (!IsExtraPrimVisible(params.scene.curves[primIdx].flags, rayVisMask)) {
        optixIgnoreIntersection();
        return;
    }
    if (rayVisMask == kVisShadow &&
        !PassesOptixShadowLink(
            GetExtraPrimObjectId(params.scene.extraPrimRes, kExtraKindCurve, primIdx),
            kVisShadow)) {
        optixIgnoreIntersection();
    }
}

extern "C" __global__ void __anyhit__alpha_closest() {
    uint32_t triIdx = ResolveOptixGlobalTriIdx();
    uint32_t instIdx = (params.twoLevel != 0u) ? optixGetInstanceId() : 0xFFFFFFFFu;
    uint32_t canonicalInstId = 0xFFFFFFFFu;
    if (instIdx != 0xFFFFFFFFu) {
        const GpuInstance& inst = params.scene.instances[instIdx];
        if ((inst.flags & kInstFlagStaticMesh) == 0u) {
            canonicalInstId = inst.instanceId;
        }
    }
    float2 bary = optixGetTriangleBarycentrics();
    uint32_t alphaHash = optixGetPayload_5();
    uint8_t rayVisMask = static_cast<uint8_t>(optixGetPayload_6());
    if (rayVisMask == kVisShadow) {
        uint32_t hitObjId = ResolveInstanceObjectId(params.scene.triShading[triIdx],
                                                    canonicalInstId, params.scene.instExtRes);
        if (!PassesOptixShadowLink(hitObjId, kVisShadow)) {
            optixIgnoreIntersection();
            return;
        }
    }
    AlphaTestData alphaTest{params.scene.triShading, params.scene.materials,
                            params.scene.textures,   params.scene.textureCount,
                            params.scene.instExtRes, params.scene.texExtRes,
                            params.scene.procRes,    params.scene.passRes};
    if (!PassesAlphaMaskTest(triIdx, bary.x, bary.y, alphaTest, alphaHash, canonicalInstId,
                             params.scene.triGeom, instIdx, params.scene.instances,
                             params.scene.motionRes, optixGetRayTime(), rayVisMask)) {
        optixIgnoreIntersection();
    }
}

extern "C" __global__ void __raygen__shadow() {
    uint32_t idx = optixGetLaunchIndex().x;
    uint32_t rawCount = *params.shadowQ.count;
    uint32_t count = (rawCount < params.shadowQ.capacity) ? rawCount : params.shadowQ.capacity;
    if (idx == 0u && count > 0u) {
        atomicAdd(params.totalRays, static_cast<unsigned long long>(count));
    }
    if (idx >= count) return;

    float3 orig =
        make_float3(params.shadowQ.ox[idx], params.shadowQ.oy[idx], params.shadowQ.oz[idx]);
    float3 dir =
        make_float3(params.shadowQ.dx[idx], params.shadowQ.dy[idx], params.shadowQ.dz[idx]);
    float tMax = params.shadowQ.tMax[idx];
    float rayTime = (params.shadowQ.rayTime != nullptr) ? params.shadowQ.rayTime[idx] : 0.0f;
    uint32_t pix = params.shadowQ.pixelIdx[idx];
    uint32_t alphaHash = HashCombine(pix, HashCombine(params.sampleIdx, 0x9E3779B9u));

    bool useInterfaceLoop = (params.scene.volumeRes != nullptr &&
                             (params.scene.volumeRes->hasInterfaceMaterials != 0u ||
                              params.scene.volumeRes->hasMeshBoundedMedia != 0u));

    if (!useInterfaceLoop) {
        uint32_t occluded = 1u;
        uint32_t p2 = 0u;
        uint32_t p3 = 0u;
        uint32_t p4 = 0u;
        uint32_t p5 = 0u;
        uint32_t visMaskPayload = static_cast<uint32_t>(kVisShadow);
        optixTrace(static_cast<OptixTraversableHandle>(params.traversable), orig, dir, 0.0f, tMax,
                   rayTime, OptixVisibilityMask(kVisShadow),
                   OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
                   kOptixRayShadow, kOptixRayTypeCount, kOptixMissShadow, occluded, alphaHash, p2,
                   p3, p4, p5, visMaskPayload);
        Ray sRay(Point3f(orig.x, orig.y, orig.z), Vec3f(dir.x, dir.y, dir.z), tMax);
        if (occluded == 0u) {
            if (params.hasHwExtraPrims == 0u && params.scene.extraPrimRes != nullptr) {
                uint64_t shMask = (params.shadowQ.shadowLinkMask != nullptr)
                                      ? params.shadowQ.shadowLinkMask[idx]
                                      : kDefaultLinkMask;
                if (OccludedExtraPrimitivesShadowLinkBVH(sRay, rayTime, params.scene.extraPrimRes,
                                                         kVisShadow, params.scene.passRes,
                                                         shMask)) {
                    occluded = 1u;
                }
            }
            if (occluded == 0u && params.scene.hasAnalyticLights != 0u &&
                OccludedAnalyticLightsBVH(params.scene, sRay)) {
                occluded = 1u;
            }
        }
        FinalizeShadowVisibility<false>(params.scene, params.shadowQ, idx, params.film,
                                        params.restirOccluded, occluded != 0u, sRay, alphaHash,
                                        rayTime);
        return;
    }

    // Bounded 16-crossing kInterface + mesh-bounded medium shadow traversal
    Point3f curO(orig.x, orig.y, orig.z);
    Vec3f dirV(dir.x, dir.y, dir.z);
    float remT = tMax;
    float heroLambda =
        (params.shadowQ.heroLambda != nullptr) ? params.shadowQ.heroLambda[idx] : 0.0f;
    MediumStack curStack = LoadMediumStack(params.shadowQ.medStackIds, params.shadowQ.medStackMeta,
                                           params.shadowQ.capacity, idx);
    float4 totalTr4 = (heroLambda == 0.0f)
                          ? make_float4(1.0f, 1.0f, 1.0f, 0.0f)
                          : ((heroLambda < 0.0f) ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                                                 : make_float4(1.0f, 1.0f, 1.0f, 1.0f));
    bool occ = true;

    for (uint32_t crossing = 0u; crossing < kMaxInterfacePassThrough; ++crossing) {
        uint32_t triIdx = 0xFFFFFFFFu;
        uint32_t instIdx = 0xFFFFFFFFu;
        uint32_t tBits = 0u;
        uint32_t uBits = 0u;
        uint32_t vBits = 0u;
        uint32_t visMaskPayload = static_cast<uint32_t>(kVisShadow);
        optixTrace(static_cast<OptixTraversableHandle>(params.traversable),
                   make_float3(curO.x, curO.y, curO.z), dir, 0.0f, remT, rayTime,
                   OptixVisibilityMask(kVisShadow), OPTIX_RAY_FLAG_NONE, kOptixRayClosest,
                   kOptixRayTypeCount, kOptixMissClosest, triIdx, instIdx, tBits, uBits, vBits,
                   alphaHash, visMaskPayload);

        bool hasHit = (triIdx != 0xFFFFFFFFu);
        float hitT = hasHit ? __uint_as_float(tBits) : remT;
        if (params.hasHwExtraPrims == 0u && params.scene.extraPrimRes != nullptr) {
            uint64_t shMask = (params.shadowQ.shadowLinkMask != nullptr)
                                  ? params.shadowQ.shadowLinkMask[idx]
                                  : kDefaultLinkMask;
            ExtraPrimClosestResult ex = IntersectExtraPrimitivesClosestShadowLinkBVH(
                Ray(curO, dirV, hitT), rayTime, params.scene.extraPrimRes, kVisShadow,
                params.scene.passRes, shMask);
            if (ex.primRef != 0xFFFFFFFFu) {
                hasHit = true;
                hitT = ex.t;
                triIdx = ex.primRef;
                instIdx = kMediumHitExtraPrimInst;
            }
        }
        if (params.scene.hasAnalyticLights != 0u &&
            OccludedAnalyticLightsBVH(params.scene, Ray(curO, dirV, hitT))) {
            break;
        }

        if (params.restirOccluded == nullptr) {
            uint32_t segSeed = alphaHash ^ (crossing * 0x9E3779B9u);
            totalTr4 = Mul4(
                totalTr4, EvalShadowSegmentTransmittance4(params.scene, Ray(curO, dirV, hitT),
                                                          curStack, segSeed, heroLambda, rayTime));
            if (MaxComponent4(totalTr4) < 1e-5f) {
                break;
            }
        }
        if (!hasHit) {
            occ = false;
            break;
        }

        if (instIdx == kOptixHitSphereInst) {
            triIdx = PackExtraPrimRef(kExtraKindSphere, triIdx);
            instIdx = kMediumHitExtraPrimInst;
        } else if (instIdx == kOptixHitAnalyticInst) {
            triIdx = PackExtraPrimRef(kExtraKindAnalytic, triIdx);
            instIdx = kMediumHitExtraPrimInst;
        } else if (instIdx == kOptixHitCurveInst || instIdx == kOptixHitCurveCustomInst) {
            break;
        }

        float b1 = __uint_as_float(uBits);
        float b2 = __uint_as_float(vBits);
        ShadowCrossingResult cr =
            (params.twoLevel != 0u)
                ? AdvanceShadowInterfaceCrossing<true>(params.scene, triIdx, instIdx, b1, b2, dirV,
                                                       hitT, rayTime, curO, remT, curStack)
                : AdvanceShadowInterfaceCrossing<false>(params.scene, triIdx, instIdx, b1, b2, dirV,
                                                        hitT, rayTime, curO, remT, curStack);
        if (cr != ShadowCrossingResult::kContinue) {
            if (cr == ShadowCrossingResult::kReachedLight) {
                occ = false;
            }
            break;
        }
    }

    FinalizeShadowVisibility<true>(params.scene, params.shadowQ, idx, params.film,
                                   params.restirOccluded, occ, Ray(curO, dirV, remT), alphaHash,
                                   rayTime, heroLambda, totalTr4);
}

extern "C" __global__ void __miss__shadow() {
    optixSetPayload_0(0u);
}

extern "C" __global__ void __anyhit__alpha_shadow() {
    uint32_t triIdx = ResolveOptixGlobalTriIdx();
    uint32_t instIdx = (params.twoLevel != 0u) ? optixGetInstanceId() : 0xFFFFFFFFu;
    uint32_t canonicalInstId = 0xFFFFFFFFu;
    if (instIdx != 0xFFFFFFFFu) {
        const GpuInstance& inst = params.scene.instances[instIdx];
        if ((inst.flags & kInstFlagStaticMesh) == 0u) {
            canonicalInstId = inst.instanceId;
        }
    }
    uint32_t hitObjId = ResolveInstanceObjectId(params.scene.triShading[triIdx], canonicalInstId,
                                                params.scene.instExtRes);
    if (!PassesOptixShadowLink(hitObjId, kVisShadow)) {
        optixIgnoreIntersection();
        return;
    }
    float2 bary = optixGetTriangleBarycentrics();
    uint32_t alphaHash = optixGetPayload_1();
    AlphaTestData alphaTest{params.scene.triShading, params.scene.materials,
                            params.scene.textures,   params.scene.textureCount,
                            params.scene.instExtRes, params.scene.texExtRes,
                            params.scene.procRes,    params.scene.passRes};
    if (!PassesAlphaMaskTest(triIdx, bary.x, bary.y, alphaTest, alphaHash, canonicalInstId,
                             params.scene.triGeom, instIdx, params.scene.instances,
                             params.scene.motionRes, optixGetRayTime(), kVisShadow)) {
        optixIgnoreIntersection();
    } else {
        optixTerminateRay();
    }
}

extern "C" __global__ void __anyhit__curve_shadow() {
    uint32_t primIdx = optixGetPrimitiveIndex();
    if (optixIsBackFaceHit() ||
        !IsExtraPrimVisible(params.scene.curves[primIdx].flags, kVisShadow) ||
        !PassesOptixShadowLink(
            GetExtraPrimObjectId(params.scene.extraPrimRes, kExtraKindCurve, primIdx),
            kVisShadow)) {
        optixIgnoreIntersection();
    } else {
        optixTerminateRay();
    }
}

extern "C" __global__ void __anyhit__sss_local() {
    uint32_t triIdx = ResolveOptixGlobalTriIdx();
    uint32_t instIdx = (params.twoLevel != 0u) ? optixGetInstanceId() : 0xFFFFFFFFu;
    uint32_t canonicalInstId = 0xFFFFFFFFu;
    if (instIdx != 0xFFFFFFFFu) {
        const GpuInstance& inst = params.scene.instances[instIdx];
        if ((inst.flags & kInstFlagStaticMesh) == 0u) {
            canonicalInstId = inst.instanceId;
        }
    }
    uint32_t targetObjId = optixGetPayload_5();
    uint32_t hitObjId = ResolveInstanceObjectId(params.scene.triShading[triIdx], canonicalInstId,
                                                params.scene.instExtRes);
    if (hitObjId != targetObjId || (canonicalInstId == 0xFFFFFFFFu &&
                                    !IsObjectVisible(params.scene.passRes, hitObjId, kVisSss))) {
        optixIgnoreIntersection();
    }
}

extern "C" __global__ void __anyhit__sss_sphere() {
    uint32_t primIdx = optixGetPrimitiveIndex();
    const GpuSpherePrim& sp = params.scene.spherePrims[primIdx];
    if (!IsExtraPrimVisible(sp.flags, kVisSss)) {
        optixIgnoreIntersection();
        return;
    }
    uint32_t targetObjId = optixGetPayload_5();
    uint32_t hitObjId = sp.matId + 1u;
    if (hitObjId != targetObjId) {
        optixIgnoreIntersection();
    }
}

extern "C" __global__ void __anyhit__sss_analytic() {
    uint32_t primIdx = optixGetPrimitiveIndex();
    const GpuExtraPrimResources* res = params.scene.extraPrimRes;
    if (res == nullptr || res->analyticPrims == nullptr || primIdx >= res->analyticPrimCount) {
        optixIgnoreIntersection();
        return;
    }
    const GpuAnalyticPrim& ap = res->analyticPrims[primIdx];
    if (!IsExtraPrimVisible(ap.flags, kVisSss) || !IsClosedAnalyticPrimType(ap.type)) {
        optixIgnoreIntersection();
        return;
    }
    uint32_t targetObjId = optixGetPayload_5();
    uint32_t hitObjId = (ap.objectId != 0u) ? ap.objectId : (ap.matId + 1u);
    if (hitObjId != targetObjId) {
        optixIgnoreIntersection();
    }
}

extern "C" __global__ void __anyhit__sss_ignore() {
    optixIgnoreIntersection();
}

extern "C" __global__ void __raygen__sss() {
    uint32_t idx = optixGetLaunchIndex().x;
    uint32_t rawCount = *params.sssRays.count;
    uint32_t rayCount = (rawCount < params.sssRays.capacity) ? rawCount : params.sssRays.capacity;
    if (idx == 0u && rayCount > 0u) {
        atomicAdd(params.totalRays, static_cast<unsigned long long>(rayCount));
    }
    if (idx >= rayCount) return;

    Ray ray(Point3f(params.sssRays.ox[idx], params.sssRays.oy[idx], params.sssRays.oz[idx]),
            Vec3f(params.sssRays.dx[idx], params.sssRays.dy[idx], params.sssRays.dz[idx]),
            params.sssRays.tMax[idx]);
    float rayTime = (params.sssRays.rayTime != nullptr) ? params.sssRays.rayTime[idx] : 0.0f;
    uint32_t targetObjId = params.sssRays.sssObjId[idx];

    uint32_t triIdx = 0xFFFFFFFFu;
    uint32_t instIdx = 0xFFFFFFFFu;
    uint32_t tBits = 0u;
    uint32_t uBits = 0u;
    uint32_t vBits = 0u;
    uint32_t visMaskPayload = static_cast<uint32_t>(kVisSss);

    optixTrace(static_cast<OptixTraversableHandle>(params.traversable),
               make_float3(ray.o.x, ray.o.y, ray.o.z), make_float3(ray.d.x, ray.d.y, ray.d.z), 0.0f,
               ray.tMax, rayTime, OptixVisibilityMask(kVisSss), OPTIX_RAY_FLAG_ENFORCE_ANYHIT,
               kOptixRaySss, kOptixRayTypeCount, kOptixMissClosest, triIdx, instIdx, tBits, uBits,
               vBits, targetObjId, visMaskPayload);

    float hitT = (triIdx == 0xFFFFFFFFu) ? ray.tMax : __uint_as_float(tBits);
    float coneWidth = params.sssRays.coneWidth[idx];
    float coneSpread = params.sssRays.coneSpread[idx];
    Point3f entryP(params.sssRays.entryPx[idx], params.sssRays.entryPy[idx],
                   params.sssRays.entryPz[idx]);
    uint32_t entryNOct = params.sssRays.entryNOct[idx];
    Vec3f alb(params.sssRays.albR[idx], params.sssRays.albG[idx], params.sssRays.albB[idx]);
    Vec3f mfp(params.sssRays.mfpR[idx], params.sssRays.mfpG[idx], params.sssRays.mfpB[idx]);
    Vec3f beta(params.sssRays.betaR[idx], params.sssRays.betaG[idx], params.sssRays.betaB[idx]);
    uint32_t sssMatId = params.sssRays.sssMatId[idx];
    uint32_t sssFlags = params.sssRays.sssFlags[idx];
    uint32_t pix = params.sssRays.pixelIdx[idx];
    MediumStackRef medRef{params.sssRays.medStackIds, params.sssRays.medStackMeta,
                          params.sssRays.capacity, idx};
    uint32_t depthState = (params.sssRays.rayDepthState != nullptr)
                              ? params.sssRays.rayDepthState[idx]
                              : PackRayDepthState(0u, 0u);
    float heroLambda =
        (params.sssRays.heroLambda != nullptr) ? params.sssRays.heroLambda[idx] : 0.0f;
    float betaW = (params.sssRays.betaW != nullptr) ? params.sssRays.betaW[idx] : 0.0f;
    uint32_t pathState = (params.sssRays.pathState != nullptr) ? params.sssRays.pathState[idx] : 0u;

    if (instIdx == kOptixHitSphereInst) {
        const GpuSpherePrim sp = params.scene.spherePrims[triIdx];
        ExtraPrimHit eh =
            BuildSphereExtraPrimHit(ray, hitT, sp.center, sp.radius, sp.matId,
                                    PackExtraPrimRef(kExtraKindSphere, triIdx), sp.matId + 1u);
        float hitConeWidth = coneWidth + eh.t * coneSpread;
        PushSssWalkHit(params.sssWalkQ, eh.p, eh.t, eh.errDist, -ray.d, eh.ng, eh.ng, entryP,
                       entryNOct, alb, mfp, eh.uv, hitConeWidth, beta, targetObjId, sssMatId,
                       sssFlags, pix, medRef, depthState, hitConeWidth, coneSpread, rayTime,
                       heroLambda, betaW, pathState);
        return;
    }

    if (instIdx == kOptixHitAnalyticInst) {
        uint32_t primRef = PackExtraPrimRef(kExtraKindAnalytic, triIdx);
        ExtraPrimHit eh{};
        if (ResolveExtraPrimHitByRef(params.scene.extraPrimRes, primRef, ray, rayTime, hitT, &eh)) {
            float hitConeWidth = coneWidth + eh.t * coneSpread;
            PushSssWalkHit(params.sssWalkQ, eh.p, eh.t, eh.errDist, -ray.d, eh.ng, eh.ng, entryP,
                           entryNOct, alb, mfp, eh.uv, hitConeWidth, beta, targetObjId, sssMatId,
                           sssFlags, pix, medRef, depthState, hitConeWidth, coneSpread, rayTime,
                           heroLambda, betaW, pathState);
        }
        return;
    }

    if (params.hasHwExtraPrims == 0u && params.scene.extraPrimRes != nullptr) {
        Ray extRay(ray.o, ray.d, hitT);
        ExtraPrimHit bestSp{};
        if (IntersectExtraPrimitivesSssBVH(extRay, rayTime, targetObjId, params.scene.extraPrimRes,
                                           &bestSp)) {
            float hitConeWidth = coneWidth + bestSp.t * coneSpread;
            PushSssWalkHit(params.sssWalkQ, bestSp.p, bestSp.t, bestSp.errDist, -ray.d, bestSp.ng,
                           bestSp.ng, entryP, entryNOct, alb, mfp, bestSp.uv, hitConeWidth, beta,
                           targetObjId, sssMatId, sssFlags, pix, medRef, depthState, hitConeWidth,
                           coneSpread, rayTime, heroLambda, betaW, pathState);
            return;
        }
    }

    if (triIdx == 0xFFFFFFFFu) return;

    float b1 = __uint_as_float(uBits);
    float b2 = __uint_as_float(vBits);
    SssTriangleHitResolved sssHit =
        (params.twoLevel != 0u)
            ? ResolveSssTriangleHit<true>(params.scene, triIdx, instIdx, hitT, b1, b2, -ray.d,
                                          coneWidth, coneSpread, rayTime)
            : ResolveSssTriangleHit<false>(params.scene, triIdx, 0xFFFFFFFFu, hitT, b1, b2, -ray.d,
                                           coneWidth, coneSpread, rayTime);
    PushSssWalkHit(params.sssWalkQ, sssHit.p, hitT, sssHit.errDist, -ray.d, sssHit.ng, sssHit.ns,
                   entryP, entryNOct, alb, mfp, sssHit.uv, sssHit.coneFootprint, beta, targetObjId,
                   sssMatId, sssFlags, pix, medRef, depthState, sssHit.hitConeWidth, coneSpread,
                   rayTime, heroLambda, betaW, pathState);
}

extern "C" __global__ void __raygen__photon() {
    uint32_t idx = optixGetLaunchIndex().x;
    uint32_t rawCount = *params.sppmPhotons.count;
    uint32_t rayCount =
        (rawCount < params.sppmPhotons.capacity) ? rawCount : params.sppmPhotons.capacity;
    if (idx == 0u && rayCount > 0u) {
        atomicAdd(params.totalRays, static_cast<unsigned long long>(rayCount));
    }
    if (idx >= rayCount) return;

    Ray ray(
        Point3f(params.sppmPhotons.ox[idx], params.sppmPhotons.oy[idx], params.sppmPhotons.oz[idx]),
        Vec3f(params.sppmPhotons.dx[idx], params.sppmPhotons.dy[idx], params.sppmPhotons.dz[idx]),
        kInfinity);
    float rayTime =
        (params.sppmPhotons.rayTime != nullptr) ? params.sppmPhotons.rayTime[idx] : 0.0f;
    uint32_t alphaHash =
        HashCombine(idx, HashCombine(params.sampleIdx, params.depth * 0x9E3779B9u + 7u));

    uint32_t triIdx = 0xFFFFFFFFu;
    uint32_t instIdx = 0xFFFFFFFFu;
    uint32_t tBits = 0u;
    uint32_t uBits = 0u;
    uint32_t vBits = 0u;
    uint32_t visMaskPayload = static_cast<uint32_t>(kVisAll);

    optixTrace(static_cast<OptixTraversableHandle>(params.traversable),
               make_float3(ray.o.x, ray.o.y, ray.o.z), make_float3(ray.d.x, ray.d.y, ray.d.z), 0.0f,
               kInfinity, rayTime, OptixVisibilityMask(kVisAll), OPTIX_RAY_FLAG_NONE,
               kOptixRayClosest, kOptixRayTypeCount, kOptixMissClosest, triIdx, instIdx, tBits,
               uBits, vBits, alphaHash, visMaskPayload);

    float hitT = (triIdx == 0xFFFFFFFFu) ? kInfinity : __uint_as_float(tBits);
    float b1 = (triIdx == 0xFFFFFFFFu) ? 0.0f : __uint_as_float(uBits);
    float b2 = (triIdx == 0xFFFFFFFFu) ? 0.0f : __uint_as_float(vBits);

    if (params.hasHwExtraPrims == 0u && params.scene.extraPrimRes != nullptr) {
        ExtraPrimHit swEh{};
        Ray extRay(ray.o, ray.d, hitT);
        if (IntersectExtraPrimitivesBVH(extRay, rayTime, params.scene.extraPrimRes, &swEh,
                                        kVisAll)) {
            uint32_t kind = UnpackExtraPrimKind(swEh.primRef);
            triIdx = UnpackExtraPrimIdx(swEh.primRef);
            instIdx = (kind == kExtraKindSphere)
                          ? kOptixHitSphereInst
                          : ((kind == kExtraKindAnalytic) ? kOptixHitAnalyticInst
                                                          : kOptixHitCurveCustomInst);
            hitT = swEh.t;
            b1 = swEh.uv.x;
            b2 = swEh.uv.y;
        }
    }

    SppmPhotonHit out{};
    out.hitT = hitT;
    out.triIdx = triIdx;
    out.instIdx = instIdx;
    out.b1 = b1;
    out.b2 = b2;
    params.sppmPhotonHits[idx] = out;
}
