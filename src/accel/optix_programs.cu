#include "accel/cwbvh_traversal.cuh"
#include "accel/optix_launch_params.cuh"
#include "gpu/wavefront_hit_shade.cuh"
#include "sampling/sampler.cuh"
#include "spectral/spectral_eval.cuh"
#include "spectral/spectrum.cuh"

#include <optix.h>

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
        if (IntersectAnalyticLightsBVH(params.scene, Ray(ray.o, ray.d, bestT), &ah)) {
            if (params.scene.mediumCount > 0u && params.mediumQ.ox != nullptr &&
                RayOverlapsAnyMedium(params.scene, ray, ah.t, stackMedId)) {
                PushMediumRayItem(params.mediumQ, ray, prevNOct, prevPdf, packedPix, medRef,
                                  depthState, coneWidth, coneSpread, beta, ah.t, ah.punctualIdx,
                                  kMediumHitAnalyticInst, ah.uv.x, ah.uv.y,
                                  Vec3f(ah.normal.x, ah.normal.y, ah.normal.z), rayTime, heroLambda,
                                  betaW, params.rays.rayDiff, rIdx);
            } else {
                ProcessAnalyticLightHit(params.scene, ray, prevNOct, prevPdf, rayFlags, beta, pix,
                                        depthState, ah, medRef, params.lightQ, params.film,
                                        heroLambda, betaW);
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
                              heroLambda, betaW, params.rays.rayDiff, rIdx);
            return;
        }
        ProcessExtraPrimitiveHit(params.scene, ray, beta, pix, depthState, rayFlags, swEh, medRef,
                                 coneWidth, coneSpread, params.matteQ, params.glossyQ,
                                 params.glassMirrorQ, params.specialMatQ, params.film, rayTime,
                                 heroLambda, betaW, params.rays.rayDiff, rIdx);
        return;
    }

    if (instIdx == kOptixHitSphereInst || instIdx == kOptixHitCurveInst ||
        instIdx == kOptixHitCurveCustomInst || instIdx == kOptixHitAnalyticInst) {
        ExtraPrimHit eh{};
        eh.hit = true;
        eh.t = hitT;
        if (instIdx == kOptixHitSphereInst) {
            const GpuSpherePrim sp = params.scene.spherePrims[triIdx];
            float r = fmaxf(1e-6f, sp.radius);
            Point3f pRaw = ray.o + hitT * ray.d;
            Vec3f n = Normalize(pRaw - sp.center);
            Point3f pRefined = sp.center + n * r;
            float phi = atan2f(n.z, n.x);
            if (phi < 0.0f) phi += 2.0f * kPi;
            float theta = acosf(Clamp(n.y, -1.0f, 1.0f));
            Vec3f dpdu(-n.z, 0.0f, n.x);
            if (LengthSquared(dpdu) < 1e-8f) dpdu = Vec3f(1.0f, 0.0f, 0.0f);

            Vec3f pErr = Gamma(5) * Max(Abs(pRefined), Vec3f(r));
            eh.matId = sp.matId;
            eh.errDist = Dot(Abs(n), pErr);
            eh.p = pRefined;
            eh.pError = pErr;
            eh.ng = n;
            eh.dpdu = Normalize(dpdu);
            eh.uv = Vec2f(phi * (0.5f * kInvPi), theta * kInvPi);
            eh.primRef = PackExtraPrimRef(kExtraKindSphere, triIdx);
            eh.objectId = sp.matId + 1u;
        } else if (instIdx == kOptixHitCurveInst) {
            const GpuCurve c = params.scene.curves[triIdx];
            float u = Clamp(__uint_as_float(uBits), 0.0f, 1.0f);
            Point3f pHit = ray.o + hitT * ray.d;
            Point3f pCenter = EvalCubicBezierPos(c, u);
            Vec3f tang = EvalCubicBezierDeriv(c, u);
            Vec3f dpdu = (LengthSquared(tang) > 1e-10f) ? Normalize(tang) : Vec3f(0.0f, 1.0f, 0.0f);
            Vec3f diff = pHit - pCenter;
            Normal3f n = (LengthSquared(diff) > 1e-12f) ? Normalize(diff) : Normalize(-ray.d);
            float rMid = 0.5f * Lerp(u, c.w0, c.w1);
            float surfResidual = fabsf(Length(diff) - rMid);
            float curveScale = fmaxf(MaxComponent(Abs(pHit)), fmaxf(rMid, 1e-4f));

            Vec3f woDir = -ray.d;
            Vec3f side = Cross(dpdu, woDir);
            float h = 0.0f;
            if (LengthSquared(side) > 1e-10f) {
                h = Clamp(Dot(n, Normalize(side)), -1.0f, 1.0f);
            }

            Vec3f pErr = Gamma(7) * Max(Abs(pHit), Vec3f(curveScale)) + Vec3f(surfResidual);
            eh.matId = c.matId;
            eh.errDist = Dot(Abs(n), pErr);
            eh.p = pHit;
            eh.pError = pErr;
            eh.ng = n;
            eh.dpdu = dpdu;
            eh.uv = Vec2f(u, 0.5f + 0.5f * h);
            eh.primRef = PackExtraPrimRef(kExtraKindCurve, triIdx);
            eh.objectId = c.matId + 1u;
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
                              heroLambda, betaW, params.rays.rayDiff, rIdx);
            return;
        }
        ProcessExtraPrimitiveHit(params.scene, ray, beta, pix, depthState, rayFlags, eh, medRef,
                                 coneWidth, coneSpread, params.matteQ, params.glossyQ,
                                 params.glassMirrorQ, params.specialMatQ, params.film, rayTime,
                                 heroLambda, betaW, params.rays.rayDiff, rIdx);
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
        objPError = Gamma(7) * (Abs(b0 * tg.v0) + Abs(b1 * tg.v1) + Abs(b2 * tg.v2));
        if (params.twoLevel != 0u && instIdx != 0xFFFFFFFFu && params.scene.instances != nullptr) {
            uint32_t canonicalInstId = params.scene.instances[instIdx].instanceId;
            if (InstanceHasMotionKeys(params.scene.motionRes, canonicalInstId)) {
                float o2w[12];
                float w2o[12];
                EvalInstanceMotionMats(params.scene.motionRes, canonicalInstId, rayTime, o2w, w2o);
                Point3f pObj = b0 * tg.v0 + b1 * tg.v1 + b2 * tg.v2;
                Point3f pRay = ray.o + hitT * ray.d;
                Point3f pRayObj = TransformPoint3x4(w2o, pRay);
                objPError += Abs(pRayObj - pObj) + Gamma(7) * Abs(pRayObj);
            }
        }
    }

    if (params.scene.mediumCount > 0u && params.mediumQ.ox != nullptr &&
        RayOverlapsAnyMedium(params.scene, ray, hitT, stackMedId)) {
        PushMediumRayItem(params.mediumQ, ray, prevNOct, prevPdf, packedPix, medRef, depthState,
                          coneWidth, coneSpread, beta, hitT, triIdx, instIdx, b1, b2, objPError,
                          rayTime, heroLambda, betaW, params.rays.rayDiff, rIdx);
        return;
    }

    if (triIdx == 0xFFFFFFFFu) {
        PushMissItem(params.missQ, ray.d, beta, prevPdf, rayFlags, pix, surfDepth, heroLambda,
                     betaW, ray.o, prevNOct, volDepth);
        return;
    }

    if (params.twoLevel != 0u) {
        ProcessClosestHitSurface<true>(
            params.scene, ray, prevNOct, prevPdf, rayFlags, beta, pix, depthState, triIdx, instIdx,
            hitT, b1, b2, objPError, medRef, coneWidth, coneSpread, params.lightQ, params.matteQ,
            params.glossyQ, params.glassMirrorQ, params.specialMatQ, params.film, rayTime,
            heroLambda, betaW, params.rays.rayDiff, rIdx);
    } else {
        ProcessClosestHitSurface<false>(
            params.scene, ray, prevNOct, prevPdf, rayFlags, beta, pix, depthState, triIdx,
            0xFFFFFFFFu, hitT, b1, b2, objPError, medRef, coneWidth, coneSpread, params.lightQ,
            params.matteQ, params.glossyQ, params.glassMirrorQ, params.specialMatQ, params.film,
            rayTime, heroLambda, betaW, params.rays.rayDiff, rIdx);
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
    float3 orig = optixGetWorldRayOrigin();
    float3 dir = optixGetWorldRayDirection();
    float tMin = optixGetRayTmin();
    float tMax = optixGetRayTmax();

    float r = fmaxf(1e-6f, sp.radius);
    Vec3f oc(orig.x - sp.center.x, orig.y - sp.center.y, orig.z - sp.center.z);
    Vec3f d(dir.x, dir.y, dir.z);
    float proj = Dot(oc, d);
    Vec3f perp = oc - proj * d;
    float disc = r * r - LengthSquared(perp);
    if (disc < 0.0f) return;

    float h = sqrtf(disc);
    float t0 = -proj - h;
    float t1 = -proj + h;
    if (t0 > tMin && t0 < tMax) {
        optixReportIntersection(t0, 0u);
    } else if (t1 > tMin && t1 < tMax) {
        optixReportIntersection(t1, 1u);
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
    }
}

extern "C" __global__ void __anyhit__alpha_closest() {
    uint32_t triIdx = ResolveOptixGlobalTriIdx();
    uint32_t canonicalInstId = (params.twoLevel != 0u)
                                   ? params.scene.instances[optixGetInstanceId()].instanceId
                                   : 0xFFFFFFFFu;
    float2 bary = optixGetTriangleBarycentrics();
    uint32_t alphaHash = optixGetPayload_5();
    AlphaTestData alphaTest{params.scene.triShading, params.scene.materials, params.scene.textures,
                            params.scene.textureCount, params.scene.instExtRes};
    if (!PassesAlphaMaskTest(triIdx, bary.x, bary.y, alphaTest, alphaHash, canonicalInstId)) {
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
        if (occluded == 0u) {
            Ray sRay(Point3f(orig.x, orig.y, orig.z), Vec3f(dir.x, dir.y, dir.z), tMax);
            if (params.hasHwExtraPrims == 0u && params.scene.extraPrimRes != nullptr &&
                OccludedExtraPrimitivesBVH(sRay, rayTime, params.scene.extraPrimRes, kVisShadow)) {
                occluded = 1u;
            }
            if (occluded == 0u && params.scene.hasAnalyticLights != 0u &&
                OccludedAnalyticLightsBVH(params.scene, sRay)) {
                occluded = 1u;
            }
        }

        if (params.restirOccluded != nullptr) {
            params.restirOccluded[pix] = static_cast<uint8_t>(occluded);
        } else if (occluded == 0u) {
            uint32_t dstPix = UnpackRayPixel(pix);
            bool isDirect = (pix & kShadowFlagDirect) != 0u;
            Vec3f ld(params.shadowQ.ldR[idx], params.shadowQ.ldG[idx], params.shadowQ.ldB[idx]);
            float heroLambda =
                (params.shadowQ.heroLambda != nullptr) ? params.shadowQ.heroLambda[idx] : 0.0f;
            float ldW = (params.shadowQ.ldW != nullptr) ? params.shadowQ.ldW[idx] : 0.0f;
            float4 ld4 = MakeBeta4(ld, ldW);
            if (params.scene.mediumCount > 0u) {
                Ray sRay(Point3f(orig.x, orig.y, orig.z), Vec3f(dir.x, dir.y, dir.z), tMax);
                ld4 = Mul4(ld4, EvaluateMediaTransmittance4(params.scene, sRay, alphaHash,
                                                            heroLambda, rayTime));
                if (MeanActive4(ld4, heroLambda) <= 0.0f) return;
            }
            if (params.shadowQ.medStackMeta != nullptr && tMax < 1e20f) {
                uint32_t topDielId =
                    LoadTopDielectricMatId(params.shadowQ.medStackIds, params.shadowQ.medStackMeta,
                                           params.shadowQ.capacity, idx, params.scene.materials);
                if (topDielId != kAirMediumEntry) {
                    ld4 = Mul4(ld4,
                               EvalBeerLambertSpectral4(params.scene, topDielId, tMax, heroLambda));
                    if (MeanActive4(ld4, heroLambda) <= 0.0f) return;
                }
            }
            if (params.scene.aerialPerspective != nullptr && tMax < 1e20f) {
                ld4 = ApplyAerialPerspectiveShadow(
                    params.scene.aerialPerspective, params.scene.rgb2specLut,
                    Point3f(orig.x, orig.y, orig.z), Vec3f(dir.x, dir.y, dir.z), tMax, heroLambda,
                    ld4);
                if (MeanActive4(ld4, heroLambda) <= 0.0f) return;
            }
            if (heroLambda != 0.0f) {
                ld = SpectralToLinearRGB4(ld4, heroLambda);
            } else {
                ld = BetaVec3(ld4);
            }
            AddFilmRadiance(params.film, dstPix, ld, isDirect);
            if ((pix & kShadowFlagVolume) != 0u) {
                AddFilmVolumeRadiance(params.film, dstPix, ld,
                                      (pix & kShadowFlagPrimaryVolScatter) != 0u);
            }
        }
        return;
    }

    // Bounded 16-crossing kInterface + mesh-bounded medium shadow traversal
    Point3f orig0(orig.x, orig.y, orig.z);
    Vec3f dirV(dir.x, dir.y, dir.z);
    Point3f curO = orig0;
    float remT = tMax;
    float heroLambda =
        (params.shadowQ.heroLambda != nullptr) ? params.shadowQ.heroLambda[idx] : 0.0f;
    MediumStack curStack = LoadMediumStack(params.shadowQ.medStackIds, params.shadowQ.medStackMeta,
                                           params.shadowQ.capacity, idx);
    float4 totalTr4 = (heroLambda == 0.0f)
                          ? make_float4(1.0f, 1.0f, 1.0f, 0.0f)
                          : ((heroLambda < 0.0f) ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                                                 : make_float4(1.0f, 1.0f, 1.0f, 1.0f));
    uint32_t occluded = 0u;
    bool finished = false;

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

        bool optixHit = (triIdx != 0xFFFFFFFFu);
        float hitT = optixHit ? __uint_as_float(tBits) : remT;
        ExtraPrimHit swEh{};
        if (params.hasHwExtraPrims == 0u && params.scene.extraPrimRes != nullptr) {
            IntersectExtraPrimitivesBVH(Ray(curO, dirV, hitT), rayTime, params.scene.extraPrimRes,
                                        &swEh, kVisShadow);
        }
        float bestT = swEh.hit ? swEh.t : hitT;
        if (params.scene.hasAnalyticLights != 0u &&
            OccludedAnalyticLightsBVH(params.scene, Ray(curO, dirV, bestT))) {
            occluded = 1u;
            finished = true;
            break;
        }

        bool hasHit = swEh.hit || optixHit;
        float segT = hasHit ? bestT : remT;
        if (params.restirOccluded == nullptr) {
            uint32_t segSeed = alphaHash ^ (crossing * 0x9E3779B9u);
            totalTr4 = Mul4(
                totalTr4, EvalShadowSegmentTransmittance4(params.scene, Ray(curO, dirV, segT),
                                                          curStack, segSeed, heroLambda, rayTime));
            if (MaxComponent4(totalTr4) < 1e-5f) {
                occluded = 1u;
                finished = true;
                break;
            }
        }
        if (!hasHit) {
            finished = true;
            break;
        }

        if (swEh.hit) {
            if (static_cast<MaterialType>(params.scene.materials[swEh.matId].type) !=
                MaterialType::kInterface) {
                occluded = 1u;
                finished = true;
                break;
            }
            bool entering = (Dot(swEh.ng, -dirV) > 0.0f);
            curStack = ResolveMediumInterfaceTransition(
                curStack, swEh.matId, entering, params.scene.materials, params.scene.materialExt,
                0xFFFFFFFFu, params.scene.media);
            Point3f nextO = OffsetRayOriginDist(swEh.p, swEh.errDist, swEh.ng, dirV);
            if (remT < 1e20f) {
                float adv = fmaxf(swEh.t, Dot(nextO - curO, dirV));
                remT -= adv;
                if (remT <= 1e-5f) {
                    finished = true;
                    break;
                }
            }
            curO = nextO;
            continue;
        }

        if (instIdx == kOptixHitSphereInst) {
            const GpuSpherePrim sp = params.scene.spherePrims[triIdx];
            if (static_cast<MaterialType>(params.scene.materials[sp.matId].type) !=
                MaterialType::kInterface) {
                occluded = 1u;
                finished = true;
                break;
            }
            float r = fmaxf(1e-6f, sp.radius);
            Point3f pRaw = curO + hitT * dirV;
            Normal3f n = Normalize(pRaw - sp.center);
            Point3f pRef = sp.center + n * r;
            Vec3f pErr = Gamma(5) * Max(Abs(pRef), Vec3f(r));
            float errDist = Dot(Abs(n), pErr);
            bool entering = (Dot(n, -dirV) > 0.0f);
            curStack = ResolveMediumInterfaceTransition(
                curStack, sp.matId, entering, params.scene.materials, params.scene.materialExt,
                0xFFFFFFFFu, params.scene.media);
            Point3f nextO = OffsetRayOriginDist(pRef, errDist, n, dirV);
            if (remT < 1e20f) {
                float adv = fmaxf(hitT, Dot(nextO - curO, dirV));
                remT -= adv;
                if (remT <= 1e-5f) {
                    finished = true;
                    break;
                }
            }
            curO = nextO;
            continue;
        }

        if (instIdx == kOptixHitCurveInst || instIdx == kOptixHitCurveCustomInst) {
            occluded = 1u;
            finished = true;
            break;
        }

        if (instIdx == kOptixHitAnalyticInst) {
            uint32_t primRef = PackExtraPrimRef(kExtraKindAnalytic, triIdx);
            ExtraPrimHit aeh{};
            if (!ResolveExtraPrimHitByRef(params.scene.extraPrimRes, primRef, Ray(curO, dirV, remT),
                                          rayTime, hitT, &aeh) ||
                static_cast<MaterialType>(params.scene.materials[aeh.matId].type) !=
                    MaterialType::kInterface) {
                occluded = 1u;
                finished = true;
                break;
            }
            bool entering = (Dot(aeh.ng, -dirV) > 0.0f);
            curStack = ResolveMediumInterfaceTransition(
                curStack, aeh.matId, entering, params.scene.materials, params.scene.materialExt,
                0xFFFFFFFFu, params.scene.media);
            Point3f nextO = OffsetRayOriginDist(aeh.p, aeh.errDist, aeh.ng, dirV);
            if (remT < 1e20f) {
                float adv = fmaxf(aeh.t, Dot(nextO - curO, dirV));
                remT -= adv;
                if (remT <= 1e-5f) {
                    finished = true;
                    break;
                }
            }
            curO = nextO;
            continue;
        }

        const TriShading ts = params.scene.triShading[triIdx];
        uint32_t effMatId = ts.matId;
        if (params.twoLevel != 0u && instIdx != 0xFFFFFFFFu && params.scene.instances != nullptr) {
            effMatId = ResolveInstanceMatId(ts.matId, params.scene.instances[instIdx].instanceId,
                                            params.scene.instExtRes);
        }
        if (static_cast<MaterialType>(params.scene.materials[effMatId].type) !=
            MaterialType::kInterface) {
            occluded = 1u;
            finished = true;
            break;
        }
        float b1 = __uint_as_float(uBits);
        float b2 = __uint_as_float(vBits);
        float b0 = 1.0f - b1 - b2;
        TriGeom tg = params.scene.triGeom[triIdx];
        Normal3f ng = ts.geomNormal;
        if (params.scene.motionRes != nullptr &&
            (params.scene.motionRes->GetTriMotionMode() != TriMotionMode::kNone ||
             params.scene.motionRes->hasBlasTriMotion != 0u)) {
            TriVerts mv = EvalMotionTriVerts(params.scene.triGeom, params.scene.triMotion,
                                             params.scene.motionRes, triIdx, rayTime);
            tg.v0 = mv.v0;
            tg.v1 = mv.v1;
            tg.v2 = mv.v2;
            MotionNormalPair mnp = EvalMotionNormalPair(
                params.scene.triGeom, params.scene.triShading, params.scene.triMotion,
                params.scene.motionRes, triIdx, b1, b2, rayTime);
            ng = mnp.ng;
        }
        Point3f p = b0 * tg.v0 + b1 * tg.v1 + b2 * tg.v2;
        float triScale = fmaxf(MaxComponent(Abs(tg.v0)),
                               fmaxf(MaxComponent(Abs(tg.v1)), MaxComponent(Abs(tg.v2))));
        Vec3f objPError = Gamma(7) * (Abs(b0 * tg.v0) + Abs(b1 * tg.v1) + Abs(b2 * tg.v2));
        float minErr = Gamma(7) * triScale;
        Vec3f pErr(fmaxf(objPError.x, minErr), fmaxf(objPError.y, minErr),
                   fmaxf(objPError.z, minErr));
        if (params.twoLevel != 0u && instIdx != 0xFFFFFFFFu) {
            const GpuInstance inst = params.scene.instances[instIdx];
            float o2w[12];
            float w2o[12];
            bool instHasMotion = InstanceHasMotionKeys(params.scene.motionRes, inst.instanceId);
            if (instHasMotion) {
                EvalInstanceMotionMats(params.scene.motionRes, inst.instanceId, rayTime, o2w, w2o);
            } else {
                for (int k = 0; k < 12; ++k) {
                    o2w[k] = inst.objToWorld[k];
                    w2o[k] = inst.worldToObj[k];
                }
            }
            pErr = TransformPointError3x4(o2w, p, pErr);
            p = TransformPoint3x4(o2w, p);
            if (instHasMotion) {
                Point3f pRay = curO + hitT * dirV;
                pErr += Abs(p - pRay) + Gamma(7) * Abs(pRay);
            }
            ng = TransformNormalInvT3x4(w2o, ng);
        }
        float errDist = Dot(Abs(ng), pErr);
        bool entering = (Dot(ng, -dirV) > 0.0f);
        curStack = ResolveMediumInterfaceTransition(
            curStack, effMatId, entering, params.scene.materials, params.scene.materialExt,
            0xFFFFFFFFu, params.scene.media);
        Point3f nextO = OffsetRayOriginDist(p, errDist, ng, dirV);
        if (remT < 1e20f) {
            float adv = fmaxf(hitT, Dot(nextO - curO, dirV));
            remT -= adv;
            if (remT <= 1e-5f) {
                finished = true;
                break;
            }
        }
        curO = nextO;
    }
    if (!finished) occluded = 1u;

    if (params.restirOccluded != nullptr) {
        params.restirOccluded[pix] = static_cast<uint8_t>(occluded);
    } else if (occluded == 0u) {
        uint32_t dstPix = UnpackRayPixel(pix);
        bool isDirect = (pix & kShadowFlagDirect) != 0u;
        Vec3f ld(params.shadowQ.ldR[idx], params.shadowQ.ldG[idx], params.shadowQ.ldB[idx]);
        float ldW = (params.shadowQ.ldW != nullptr) ? params.shadowQ.ldW[idx] : 0.0f;
        float4 ld4 = Mul4(MakeBeta4(ld, ldW), totalTr4);
        if (params.scene.aerialPerspective != nullptr && tMax < 1e20f) {
            ld4 = ApplyAerialPerspectiveShadow(params.scene.aerialPerspective,
                                               params.scene.rgb2specLut, orig0, dirV, tMax,
                                               heroLambda, ld4);
        }
        if (MeanActive4(ld4, heroLambda) <= 0.0f) return;
        if (heroLambda != 0.0f) {
            ld = SpectralToLinearRGB4(ld4, heroLambda);
        } else {
            ld = BetaVec3(ld4);
        }
        AddFilmRadiance(params.film, dstPix, ld, isDirect);
        if ((pix & kShadowFlagVolume) != 0u) {
            AddFilmVolumeRadiance(params.film, dstPix, ld,
                                  (pix & kShadowFlagPrimaryVolScatter) != 0u);
        }
    }
}

extern "C" __global__ void __miss__shadow() {
    optixSetPayload_0(0u);
}

extern "C" __global__ void __anyhit__alpha_shadow() {
    uint32_t triIdx = ResolveOptixGlobalTriIdx();
    uint32_t canonicalInstId = (params.twoLevel != 0u)
                                   ? params.scene.instances[optixGetInstanceId()].instanceId
                                   : 0xFFFFFFFFu;
    float2 bary = optixGetTriangleBarycentrics();
    uint32_t alphaHash = optixGetPayload_1();
    AlphaTestData alphaTest{params.scene.triShading, params.scene.materials, params.scene.textures,
                            params.scene.textureCount, params.scene.instExtRes};
    if (!PassesAlphaMaskTest(triIdx, bary.x, bary.y, alphaTest, alphaHash, canonicalInstId)) {
        optixIgnoreIntersection();
    } else {
        optixTerminateRay();
    }
}

extern "C" __global__ void __anyhit__curve_shadow() {
    if (optixIsBackFaceHit()) {
        optixIgnoreIntersection();
    } else {
        optixTerminateRay();
    }
}

extern "C" __global__ void __anyhit__sss_local() {
    uint32_t triIdx = ResolveOptixGlobalTriIdx();
    uint32_t instIdx = (params.twoLevel != 0u) ? optixGetInstanceId() : 0xFFFFFFFFu;
    uint32_t canonicalInstId =
        (instIdx != 0xFFFFFFFFu) ? params.scene.instances[instIdx].instanceId : 0xFFFFFFFFu;
    uint32_t targetObjId = optixGetPayload_5();
    uint32_t hitObjId = ResolveInstanceObjectId(params.scene.triShading[triIdx], canonicalInstId,
                                                params.scene.instExtRes);
    if (hitObjId != targetObjId) {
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

    if (instIdx == kOptixHitSphereInst) {
        const GpuSpherePrim sp = params.scene.spherePrims[triIdx];
        float r = fmaxf(1e-6f, sp.radius);
        Point3f pRaw = ray.o + hitT * ray.d;
        Vec3f n = Normalize(pRaw - sp.center);
        Point3f pRefined = sp.center + n * r;
        float phi = atan2f(n.z, n.x);
        if (phi < 0.0f) phi += 2.0f * kPi;
        float theta = acosf(Clamp(n.y, -1.0f, 1.0f));
        Vec3f pErr = Gamma(5) * Max(Abs(pRefined), Vec3f(r));
        float errDist = Dot(Abs(n), pErr);
        float hitConeWidth = coneWidth + hitT * coneSpread;
        PushSssWalkHit(params.sssWalkQ, pRefined, hitT, errDist, -ray.d, n, n, entryP, entryNOct,
                       alb, mfp, Vec2f(phi * (0.5f * kInvPi), theta * kInvPi), hitConeWidth, beta,
                       targetObjId, sssMatId, sssFlags, pix, medRef, depthState, hitConeWidth,
                       coneSpread, rayTime, heroLambda, betaW);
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
                           heroLambda, betaW);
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
                           coneSpread, rayTime, heroLambda, betaW);
            return;
        }
    }

    if (triIdx == 0xFFFFFFFFu) return;

    float b1 = __uint_as_float(uBits);
    float b2 = __uint_as_float(vBits);
    float b0 = 1.0f - b1 - b2;
    const TriShading ts = params.scene.triShading[triIdx];
    TriGeom tg = params.scene.triGeom[triIdx];
    Normal3f ns;
    Normal3f ng;
    if (params.scene.motionRes != nullptr &&
        (params.scene.motionRes->GetTriMotionMode() != TriMotionMode::kNone ||
         params.scene.motionRes->hasBlasTriMotion != 0u)) {
        TriVerts mv = EvalMotionTriVerts(params.scene.triGeom, params.scene.triMotion,
                                         params.scene.motionRes, triIdx, rayTime);
        tg.v0 = mv.v0;
        tg.v1 = mv.v1;
        tg.v2 = mv.v2;
        MotionNormalPair mnp = EvalMotionNormalPair(params.scene.triGeom, params.scene.triShading,
                                                    params.scene.triMotion, params.scene.motionRes,
                                                    triIdx, b1, b2, rayTime);
        ns = mnp.ns;
        ng = mnp.ng;
    } else {
        ns = Normalize(b0 * ts.n0 + b1 * ts.n1 + b2 * ts.n2);
        ng = ts.geomNormal;
    }
    Point3f p = b0 * tg.v0 + b1 * tg.v1 + b2 * tg.v2;
    float triScale =
        fmaxf(MaxComponent(Abs(tg.v0)), fmaxf(MaxComponent(Abs(tg.v1)), MaxComponent(Abs(tg.v2))));
    Vec3f objPError = Gamma(7) * (Abs(b0 * tg.v0) + Abs(b1 * tg.v1) + Abs(b2 * tg.v2));
    float minErr = Gamma(7) * triScale;
    Vec3f pErr(fmaxf(objPError.x, minErr), fmaxf(objPError.y, minErr), fmaxf(objPError.z, minErr));
    Vec2f uv = b0 * ts.uv0 + b1 * ts.uv1 + b2 * ts.uv2;

    Vec3f e0 = tg.v1 - tg.v0;
    Vec3f e1 = tg.v2 - tg.v0;
    if (params.twoLevel != 0u && instIdx != 0xFFFFFFFFu) {
        const GpuInstance inst = params.scene.instances[instIdx];
        float o2w[12];
        float w2o[12];
        if (InstanceHasMotionKeys(params.scene.motionRes, inst.instanceId)) {
            EvalInstanceMotionMats(params.scene.motionRes, inst.instanceId, rayTime, o2w, w2o);
        } else {
            for (int k = 0; k < 12; ++k) {
                o2w[k] = inst.objToWorld[k];
                w2o[k] = inst.worldToObj[k];
            }
        }
        pErr = TransformPointError3x4(o2w, p, pErr);
        p = TransformPoint3x4(o2w, p);
        ns = TransformNormalInvT3x4(w2o, ns);
        ng = TransformNormalInvT3x4(w2o, ng);
        e0 = TransformVector3x4(o2w, e0);
        e1 = TransformVector3x4(o2w, e1);
    }
    if (Dot(ns, ng) < 0.0f) ns = -ns;

    float hitConeWidth = coneWidth + hitT * coneSpread;
    float errDist = Dot(Abs(ng), pErr);
    float uvArea = fabsf((ts.uv1.x - ts.uv0.x) * (ts.uv2.y - ts.uv0.y) -
                         (ts.uv1.y - ts.uv0.y) * (ts.uv2.x - ts.uv0.x));
    float worldArea = Length(Cross(e0, e1));
    float uvScale = sqrtf(fmaxf(1e-12f, uvArea) / fmaxf(1e-12f, worldArea));
    float coneFootprint = hitConeWidth * uvScale / fmaxf(0.15f, fabsf(Dot(ns, -ray.d)));

    PushSssWalkHit(params.sssWalkQ, p, hitT, errDist, -ray.d, ng, ns, entryP, entryNOct, alb, mfp,
                   uv, coneFootprint, beta, targetObjId, sssMatId, sssFlags, pix, medRef,
                   depthState, hitConeWidth, coneSpread, rayTime, heroLambda, betaW);
}
