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

    uint32_t triIdx = 0xFFFFFFFFu;
    uint32_t instIdx = 0xFFFFFFFFu;
    uint32_t tBits = 0u;
    uint32_t uBits = 0u;
    uint32_t vBits = 0u;

    optixTrace(static_cast<OptixTraversableHandle>(params.traversable),
               make_float3(ray.o.x, ray.o.y, ray.o.z), make_float3(ray.d.x, ray.d.y, ray.d.z), 0.0f,
               kInfinity, rayTime, OptixVisibilityMask(255), OPTIX_RAY_FLAG_NONE, 0u, 3u, 0u,
               triIdx, instIdx, tBits, uBits, vBits, alphaHash);

    float prevPdf = params.rays.prevPdf[rIdx];
    uint32_t prevNOct = params.rays.prevNOct[rIdx];
    uint64_t mediumStack =
        (params.rays.mediumStack != nullptr) ? params.rays.mediumStack[rIdx] : kEmptyMediumStack;
    float hitT = (triIdx == 0xFFFFFFFFu) ? kInfinity : __uint_as_float(tBits);
    ExtraPrimHit swEh{};
    if (params.hasHwExtraPrims == 0u &&
        (params.scene.curveCount > 0u || params.scene.spherePrimCount > 0u)) {
        Ray extRay(ray.o, ray.d, hitT);
        swEh = IntersectExtraPrimitives(extRay, params.scene.curves, params.scene.curveCount,
                                        params.scene.spherePrims, params.scene.spherePrimCount);
    }
    float bestT = swEh.hit ? swEh.t : hitT;
    if (params.scene.hasAnalyticLights != 0u) {
        AnalyticLightHit ah{};
        if (IntersectAnalyticLightsBVH(params.scene, Ray(ray.o, ray.d, bestT), &ah)) {
            if (params.scene.mediumCount > 0u && params.mediumQ.ox != nullptr &&
                RayOverlapsAnyMedium(params.scene, ray, ah.t)) {
                PushMediumRayItem(params.mediumQ, ray, prevNOct, prevPdf, packedPix, mediumStack,
                                  coneWidth, coneSpread, beta, ah.t, ah.punctualIdx,
                                  kMediumHitAnalyticInst, ah.uv.x, ah.uv.y,
                                  Vec3f(ah.normal.x, ah.normal.y, ah.normal.z), rayTime, heroLambda,
                                  betaW);
            } else {
                ProcessAnalyticLightHit(params.scene, ray, prevNOct, prevPdf, rayFlags, beta, pix,
                                        params.depth, ah, mediumStack, params.lightQ, params.film,
                                        heroLambda, betaW);
            }
            return;
        }
    }

    if (swEh.hit) {
        if (params.scene.mediumCount > 0u) {
            float4 b4 = MakeBeta4(beta, betaW);
            float4 tr4 = EvaluateMediaTransmittance4(params.scene, Ray(ray.o, ray.d, swEh.t),
                                                     alphaHash, heroLambda);
            b4 = Mul4(b4, tr4);
            beta = BetaVec3(b4);
            betaW = b4.w;
        }
        if (MaxComponent4(MakeBeta4(beta, betaW)) > 1e-6f) {
            ProcessExtraPrimitiveHit(params.scene, ray, beta, pix, params.depth, rayFlags, swEh,
                                     mediumStack, coneWidth, coneSpread, params.matteQ,
                                     params.glossyQ, params.glassMirrorQ, params.specialMatQ,
                                     params.film, rayTime, heroLambda, betaW);
        }
        return;
    }

    if (instIdx == kOptixHitSphereInst || instIdx == kOptixHitCurveInst) {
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
            eh.ng = n;
            eh.dpdu = Normalize(dpdu);
            eh.uv = Vec2f(phi * (0.5f * kInvPi), theta * kInvPi);
        } else {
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
            eh.ng = n;
            eh.dpdu = dpdu;
            eh.uv = Vec2f(u, 0.5f + 0.5f * h);
        }
        if (params.scene.mediumCount > 0u) {
            float4 b4 = MakeBeta4(beta, betaW);
            float4 tr4 = EvaluateMediaTransmittance4(params.scene, Ray(ray.o, ray.d, eh.t),
                                                     alphaHash, heroLambda);
            b4 = Mul4(b4, tr4);
            beta = BetaVec3(b4);
            betaW = b4.w;
        }
        if (MaxComponent4(MakeBeta4(beta, betaW)) > 1e-6f) {
            ProcessExtraPrimitiveHit(params.scene, ray, beta, pix, params.depth, rayFlags, eh,
                                     mediumStack, coneWidth, coneSpread, params.matteQ,
                                     params.glossyQ, params.glassMirrorQ, params.specialMatQ,
                                     params.film, rayTime, heroLambda, betaW);
        }
        return;
    }

    float b1 = (triIdx == 0xFFFFFFFFu) ? 0.0f : __uint_as_float(uBits);
    float b2 = (triIdx == 0xFFFFFFFFu) ? 0.0f : __uint_as_float(vBits);
    Vec3f objPError(0.0f);
    if (triIdx != 0xFFFFFFFFu) {
        float b0 = 1.0f - b1 - b2;
        TriGeom tg = params.scene.triGeom[triIdx];
        if (params.scene.triMotion != nullptr && rayTime > 0.0f) {
            const TriGeomMotion& tm = params.scene.triMotion[triIdx];
            tg.v0 += tm.dv0 * rayTime;
            tg.v1 += tm.dv1 * rayTime;
            tg.v2 += tm.dv2 * rayTime;
        }
        objPError = Gamma(7) * (Abs(b0 * tg.v0) + Abs(b1 * tg.v1) + Abs(b2 * tg.v2));
    }

    if (params.scene.mediumCount > 0u && params.mediumQ.ox != nullptr &&
        RayOverlapsAnyMedium(params.scene, ray, hitT)) {
        PushMediumRayItem(params.mediumQ, ray, prevNOct, prevPdf, packedPix, mediumStack, coneWidth,
                          coneSpread, beta, hitT, triIdx, instIdx, b1, b2, objPError, rayTime,
                          heroLambda, betaW);
        return;
    }

    if (triIdx == 0xFFFFFFFFu) {
        PushMissItem(params.missQ, ray.d, beta, prevPdf, rayFlags, pix, heroLambda, betaW, ray.o,
                     prevNOct);
        return;
    }

    if (params.twoLevel != 0u) {
        ProcessClosestHitSurface<true>(params.scene, ray, prevNOct, prevPdf, rayFlags, beta, pix,
                                       params.depth, triIdx, instIdx, hitT, b1, b2, objPError,
                                       mediumStack, coneWidth, coneSpread, params.lightQ,
                                       params.matteQ, params.glossyQ, params.glassMirrorQ,
                                       params.specialMatQ, params.film, rayTime, heroLambda, betaW);
    } else {
        ProcessClosestHitSurface<false>(
            params.scene, ray, prevNOct, prevPdf, rayFlags, beta, pix, params.depth, triIdx,
            0xFFFFFFFFu, hitT, b1, b2, objPError, mediumStack, coneWidth, coneSpread, params.lightQ,
            params.matteQ, params.glossyQ, params.glassMirrorQ, params.specialMatQ, params.film,
            rayTime, heroLambda, betaW);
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
    float2 bary = optixGetTriangleBarycentrics();
    uint32_t alphaHash = optixGetPayload_5();
    AlphaTestData alphaTest{params.scene.triShading, params.scene.materials, params.scene.textures,
                            params.scene.textureCount};
    if (!PassesAlphaMaskTest(triIdx, bary.x, bary.y, alphaTest, alphaHash)) {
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

    uint32_t occluded = 1u;
    optixTrace(static_cast<OptixTraversableHandle>(params.traversable), orig, dir, 0.0f, tMax,
               rayTime, OptixVisibilityMask(255),
               OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 1u, 3u,
               1u, occluded, alphaHash);
    if (occluded == 0u) {
        Ray sRay(Point3f(orig.x, orig.y, orig.z), Vec3f(dir.x, dir.y, dir.z), tMax);
        if (params.hasHwExtraPrims == 0u &&
            (params.scene.curveCount > 0u || params.scene.spherePrimCount > 0u) &&
            OccludedExtraPrimitives(sRay, params.scene.curves, params.scene.curveCount,
                                    params.scene.spherePrims, params.scene.spherePrimCount)) {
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
            ld4 = Mul4(ld4, EvaluateMediaTransmittance4(params.scene, sRay, alphaHash, heroLambda));
            if (MeanActive4(ld4, heroLambda) <= 0.0f) return;
        }
        if (params.scene.aerialPerspective != nullptr && tMax < 1e20f) {
            ld4 = ApplyAerialPerspectiveShadow(
                params.scene.aerialPerspective, params.scene.rgb2specLut,
                Point3f(orig.x, orig.y, orig.z), Vec3f(dir.x, dir.y, dir.z), tMax, heroLambda, ld4);
            if (MeanActive4(ld4, heroLambda) <= 0.0f) return;
        }
        if (heroLambda != 0.0f) {
            ld = SpectralToLinearRGB4(ld4, heroLambda);
        } else {
            ld = BetaVec3(ld4);
        }
        AddFilmRadiance(params.film, dstPix, ld, isDirect);
    }
}

extern "C" __global__ void __miss__shadow() {
    optixSetPayload_0(0u);
}

extern "C" __global__ void __anyhit__alpha_shadow() {
    uint32_t triIdx = ResolveOptixGlobalTriIdx();
    float2 bary = optixGetTriangleBarycentrics();
    uint32_t alphaHash = optixGetPayload_1();
    AlphaTestData alphaTest{params.scene.triShading, params.scene.materials, params.scene.textures,
                            params.scene.textureCount};
    if (!PassesAlphaMaskTest(triIdx, bary.x, bary.y, alphaTest, alphaHash)) {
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
    uint32_t targetObjId = optixGetPayload_5();
    uint32_t hitObjId = ComputeHitObjectId(params.scene.triShading[triIdx], instIdx);
    if (hitObjId != targetObjId) {
        optixIgnoreIntersection();
    }
}

extern "C" __global__ void __anyhit__sss_sphere() {
    uint32_t primIdx = optixGetPrimitiveIndex();
    uint32_t targetObjId = optixGetPayload_5();
    uint32_t hitObjId = params.scene.spherePrims[primIdx].matId + 1u;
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

    optixTrace(static_cast<OptixTraversableHandle>(params.traversable),
               make_float3(ray.o.x, ray.o.y, ray.o.z), make_float3(ray.d.x, ray.d.y, ray.d.z), 0.0f,
               ray.tMax, rayTime, OptixVisibilityMask(255), OPTIX_RAY_FLAG_ENFORCE_ANYHIT, 2u, 3u,
               0u, triIdx, instIdx, tBits, uBits, vBits, targetObjId);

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
    uint64_t mediumStack = params.sssRays.mediumStack[idx];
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
                       targetObjId, sssMatId, sssFlags, pix, mediumStack, hitConeWidth, coneSpread,
                       rayTime, heroLambda, betaW);
        return;
    }

    if (params.hasHwExtraPrims == 0u && params.scene.spherePrimCount > 0u) {
        Ray extRay(ray.o, ray.d, hitT);
        ExtraPrimHit bestSp{};
        bestSp.t = hitT;
        for (uint32_t s = 0u; s < params.scene.spherePrimCount; ++s) {
            if ((params.scene.spherePrims[s].matId + 1u) != targetObjId) continue;
            ExtraPrimHit cand{};
            if (IntersectSpherePrim(extRay, params.scene.spherePrims[s], s, &cand)) {
                bestSp = cand;
                extRay.tMax = cand.t;
            }
        }
        if (bestSp.hit) {
            float hitConeWidth = coneWidth + bestSp.t * coneSpread;
            PushSssWalkHit(params.sssWalkQ, bestSp.p, bestSp.t, bestSp.errDist, -ray.d, bestSp.ng,
                           bestSp.ng, entryP, entryNOct, alb, mfp, bestSp.uv, hitConeWidth, beta,
                           targetObjId, sssMatId, sssFlags, pix, mediumStack, hitConeWidth,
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
    if (params.scene.triMotion != nullptr && rayTime > 0.0f) {
        const TriGeomMotion& tm = params.scene.triMotion[triIdx];
        tg.v0 += tm.dv0 * rayTime;
        tg.v1 += tm.dv1 * rayTime;
        tg.v2 += tm.dv2 * rayTime;
    }
    Point3f p = b0 * tg.v0 + b1 * tg.v1 + b2 * tg.v2;
    float triScale =
        fmaxf(MaxComponent(Abs(tg.v0)), fmaxf(MaxComponent(Abs(tg.v1)), MaxComponent(Abs(tg.v2))));
    Vec3f objPError = Gamma(7) * (Abs(b0 * tg.v0) + Abs(b1 * tg.v1) + Abs(b2 * tg.v2));
    float minErr = Gamma(7) * triScale;
    Vec3f pErr(fmaxf(objPError.x, minErr), fmaxf(objPError.y, minErr), fmaxf(objPError.z, minErr));
    Normal3f ns = Normalize(b0 * ts.n0 + b1 * ts.n1 + b2 * ts.n2);
    Normal3f ng = ts.geomNormal;
    Vec2f uv = b0 * ts.uv0 + b1 * ts.uv1 + b2 * ts.uv2;

    Vec3f e0 = tg.v1 - tg.v0;
    Vec3f e1 = tg.v2 - tg.v0;
    if (params.twoLevel != 0u && instIdx != 0xFFFFFFFFu) {
        const GpuInstance inst = params.scene.instances[instIdx];
        float o2w[12];
        float w2o[12];
        if (params.scene.instanceMotion != nullptr && rayTime > 0.0f) {
            LerpMatrix3x4(inst.objToWorld, params.scene.instanceMotion[instIdx].objToWorldEnd,
                          rayTime, o2w);
            InvertAffine3x4(o2w, w2o);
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
                   uv, coneFootprint, beta, targetObjId, sssMatId, sssFlags, pix, mediumStack,
                   hitConeWidth, coneSpread, rayTime, heroLambda, betaW);
}
