#include "accel/cwbvh_traversal.cuh"
#include "accel/extra_primitives.cuh"
#include "gpu/sppm.cuh"
#include "gpu/wavefront_closure.cuh"
#include "gpu/wavefront_common.cuh"
#include "gpu/wavefront_hit_shade.cuh"
#include "gpu/wavefront_launchers.hpp"
#include "lights/env_map.cuh"
#include "lights/light_eval.cuh"
#include "lights/physical_sky.cuh"
#include "materials/closure.cuh"
#include "sampling/distributions.cuh"
#include "sampling/sampler.cuh"
#include "spectral/spectral_eval.cuh"
#include "spectral/spectrum.cuh"

#include <algorithm>
#include <cstdint>

namespace pbrt {
namespace kernels {

namespace {

inline constexpr uint32_t kSppmBlockSize = 128u;
inline constexpr uint32_t kSppmUpdateBlockSize = 256u;

PBRT_D uint32_t SppmNextRng(uint32_t& state) {
    state ^= state << 13u;
    state ^= state >> 17u;
    state ^= state << 5u;
    return state;
}

PBRT_D float SppmRand01(uint32_t& state) {
    return static_cast<float>(SppmNextRng(state) >> 8u) * (1.0f / 16777216.0f);
}

PBRT_D float EvalRgbOrSpdSingleDev(const DeviceSceneView& scene, const Vec3f& rgb, int32_t spdId,
                                   float lambdaNm) {
    if (spdId >= 0 && scene.spectralCurves != nullptr &&
        static_cast<uint32_t>(spdId) < scene.spectralCurveCount) {
        return fmaxf(0.0f, EvalSpectralCurve(scene.spectralCurves, scene.spectralCurveCount,
                                             scene.spdSamples, spdId, lambdaNm));
    }
    return fmaxf(0.0f, EvalRgbSpectrum(rgb, lambdaNm, scene.rgb2specLut));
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

PBRT_D_NOINLINE void PushSppmPhotonDev(SppmPhotonQueue::View q, Point3f orig, Vec3f dir, Vec3f flux,
                                       float rayTime, float heroLambda, uint32_t photonId) {
    uint32_t slot = WarpAtomicInc(q.count);
    if (slot >= q.capacity) return;
    q.ox[slot] = orig.x;
    q.oy[slot] = orig.y;
    q.oz[slot] = orig.z;
    q.dx[slot] = dir.x;
    q.dy[slot] = dir.y;
    q.dz[slot] = dir.z;
    q.fluxR[slot] = flux.x;
    q.fluxG[slot] = flux.y;
    q.fluxB[slot] = flux.z;
    q.photonId[slot] = photonId;
    if (q.rayTime != nullptr) q.rayTime[slot] = rayTime;
    if (q.heroLambda != nullptr) q.heroLambda[slot] = heroLambda;
}

struct SppmResolvedHit {
    Point3f p{0.0f};
    Normal3f ng{0.0f, 1.0f, 0.0f};
    Normal3f ns{0.0f, 1.0f, 0.0f};
    Vec3f dpdu{1.0f, 0.0f, 0.0f};
    Vec2f uv{0.0f, 0.0f};
    float errDist = 0.0f;
    uint32_t matId = 0u;
    bool hasTangent = false;
    bool valid = false;
};

PBRT_D SppmResolvedHit MakeSppmHitFromExtra(const ExtraPrimHit& eh) {
    SppmResolvedHit out{};
    out.p = eh.p;
    out.ng = eh.ng;
    out.ns = eh.ng;
    out.dpdu = eh.dpdu;
    out.uv = eh.uv;
    out.errDist = eh.errDist;
    out.matId = eh.matId;
    out.hasTangent = true;
    out.valid = true;
    return out;
}

template <bool kTwoLevel>
PBRT_D_NOINLINE SppmResolvedHit ResolveSppmPhotonHitDev(const DeviceSceneView& scene, Point3f rayO,
                                                        Vec3f rayD, float rayTime,
                                                        SppmPhotonHit hit) {
    SppmResolvedHit out{};
    if (hit.triIdx == 0xFFFFFFFFu || !isfinite(hit.hitT)) return out;
    Ray ray(rayO, rayD, hit.hitT);

    if (hit.instIdx == kHitInstSphere) {
        if (scene.spherePrims == nullptr || hit.triIdx >= scene.spherePrimCount) return out;
        const GpuSpherePrim sp = scene.spherePrims[hit.triIdx];
        return MakeSppmHitFromExtra(
            BuildSphereExtraPrimHit(ray, hit.hitT, sp.center, sp.radius, sp.matId,
                                    PackExtraPrimRef(kExtraKindSphere, hit.triIdx), sp.matId + 1u));
    }
    if (hit.instIdx == kHitInstCurve) {
        if (scene.curves == nullptr || hit.triIdx >= scene.curveCount) return out;
        return MakeSppmHitFromExtra(BuildCurveBezierExtraPrimHit(
            ray, hit.hitT, scene.curves[hit.triIdx], hit.triIdx, hit.b1, true));
    }
    if (hit.instIdx == kHitInstCurveCustom || hit.instIdx == kHitInstAnalytic) {
        uint32_t kind = (hit.instIdx == kHitInstAnalytic) ? kExtraKindAnalytic : kExtraKindCurve;
        uint32_t primRef = PackExtraPrimRef(kind, hit.triIdx);
        ExtraPrimHit eh{};
        if (!ResolveExtraPrimHitByRef(scene.extraPrimRes, primRef, ray, rayTime, hit.hitT, &eh,
                                      hit.b1)) {
            return out;
        }
        return MakeSppmHitFromExtra(eh);
    }

    TriHitGeomBase g = ResolveTriHitGeomBase<kTwoLevel, false, true>(scene, hit.triIdx, hit.instIdx,
                                                                     hit.b1, hit.b2, rayTime);
    out.p = g.p;
    out.ng = g.ng;
    out.ns = g.ns;
    out.uv = g.uv;
    out.errDist = Dot(Abs(g.ng), g.pErr);
    out.matId = ResolveInstanceMatId(g.baseMatId, g.canonicalInstId, scene.instExtRes);
    out.hasTangent = false;
    out.valid = true;
    return out;
}

PBRT_D_NOINLINE void
PartitionSppmStandardClosureFromSoADev(const ClosureQueue::View* __restrict__ qPtr, uint32_t i,
                                       uint32_t hitFlags, Normal3f ns, Vec3f wo,
                                       float glossyThreshold, bool* __restrict__ hasTanAnisoOut,
                                       ClosureRoughnessSplit* __restrict__ splitOut) {
    SurfaceClosure c{};
    LoadClosureSoADev(*qPtr, i, &c);
    bool hasTanAniso = ((hitFlags & kClosureHitFlagHasTangent) != 0u) && ClosureIsAnisotropic(c);
    *hasTanAnisoOut = hasTanAniso;
    Frame frame = hasTanAniso ? Frame::FromZAndTangent(ns, DecodeOctUnit(qPtr->dpduOct[i]))
                              : Frame::FromZ(ns);
    Vec3f woLocal = frame.ToLocal(wo);
    *splitOut = PartitionClosureByRoughness(c, woLocal, glossyThreshold);
}

template <bool kSpectral>
PBRT_D_NOINLINE void EvalSppmStandardNeeFromSoADev(
    const DeviceSceneView* __restrict__ scene, const ClosureQueue::View* __restrict__ qPtr,
    uint32_t i, ClosureRoughnessSplit split, float pSharpEff, Vec3f woLocal, Vec3f wiLocal,
    bool isDeltaLight, float neePdf, float heroLambda, uint32_t etaIMatId, uint32_t etaTMatId,
    float4* __restrict__ fEffOut) {
    SurfaceClosure c{};
    LoadClosureSoADev(*qPtr, i, &c);
    if constexpr (kSpectral) {
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(heroLambda, &sw);
        ClosureSpectralContext sctx = MakeClosureSpectralContext(*scene, etaIMatId, etaTMatId);
        if (pSharpEff <= 0.0f || isDeltaLight || !split.hasNonDeltaSharp) {
            ClosureSpectralEvalResult ev =
                EvalClosureStandardSpectral4Fwd(c, woLocal, wiLocal, sw, sctx);
            *fEffOut = ev.f4;
        } else if (split.roughMask == 0u && pSharpEff >= 1.0f) {
            ClosureSpectralEvalResult ev =
                EvalClosureStandardSpectral4Fwd(c, woLocal, wiLocal, sw, sctx);
            float misW = (ev.pdfFwd > 1e-6f) ? PowerHeuristic(1, neePdf, 1, ev.pdfFwd) : 0.0f;
            *fEffOut = Scale4(ev.f4, misW);
        } else {
            ClosureSpectralEvalResult evR = EvalClosureStandardSpectral4IdxMaskFwd(
                c, woLocal, wiLocal, sw, sctx, split.roughMask);
            ClosureSpectralEvalResult evS = EvalClosureStandardSpectral4IdxMaskFwd(
                c, woLocal, wiLocal, sw, sctx, split.sharpMask);
            float jointPdfS = pSharpEff * evS.pdfFwd;
            float misW_S = (jointPdfS > 1e-6f) ? PowerHeuristic(1, neePdf, 1, jointPdfS) : 0.0f;
            *fEffOut = Add4(evR.f4, Scale4(evS.f4, misW_S));
        }
    } else {
        ClosureEvalContext ctx{};
        ctx.dielectricELut = scene->dielectricELut;
        ctx.dielectricEAvgLut = scene->dielectricEAvgLut;
        ctx.sheenLtcLut = scene->sheenLtcLut;
        Vec3f fEff(0.0f);
        if (pSharpEff <= 0.0f || isDeltaLight || !split.hasNonDeltaSharp) {
            ClosureEvalResult ev = EvalClosureStandardFwd(c, woLocal, wiLocal, ctx);
            fEff = ev.f;
        } else if (split.roughMask == 0u && pSharpEff >= 1.0f) {
            ClosureEvalResult ev = EvalClosureStandardFwd(c, woLocal, wiLocal, ctx);
            float misW = (ev.pdfFwd > 1e-6f) ? PowerHeuristic(1, neePdf, 1, ev.pdfFwd) : 0.0f;
            fEff = ev.f * misW;
        } else {
            ClosureEvalResult evR =
                EvalClosureStandardIdxMaskFwd(c, woLocal, wiLocal, ctx, split.roughMask);
            ClosureEvalResult evS =
                EvalClosureStandardIdxMaskFwd(c, woLocal, wiLocal, ctx, split.sharpMask);
            float jointPdfS = pSharpEff * evS.pdfFwd;
            float misW_S = (jointPdfS > 1e-6f) ? PowerHeuristic(1, neePdf, 1, jointPdfS) : 0.0f;
            fEff = evR.f + evS.f * misW_S;
        }
        *fEffOut = make_float4(fEff.x, fEff.y, fEff.z, 0.0f);
    }
}

template <bool kSpectral>
PBRT_D_NOINLINE void SampleSppmStandardSharpBounceFromSoADev(
    const DeviceSceneView* __restrict__ scene, const ClosureQueue::View* __restrict__ qPtr,
    const RayQueue::View* __restrict__ nextRaysPtr, uint32_t i, ClosureRoughnessSplit split,
    float pSharpEff, bool hasTanAniso, bool enteringGlass, uint32_t etaIMatId, uint32_t etaTMatId,
    Normal3f ng, Normal3f ns, Vec2f uBsdf, float uChoice, uint32_t depthState) {
    const ClosureQueue::View& q = *qPtr;
    SurfaceClosure c{};
    LoadClosureSoADev(q, i, &c);
    if (split.roughMask != 0u) {
        FilterClosureLobesInPlace(&c, split.sharpMask);
    }
    if (c.lobeCount == 0u) return;

    Vec3f wo = DecodeOctUnit(q.woOct[i]);
    Frame frame =
        hasTanAniso ? Frame::FromZAndTangent(ns, DecodeOctUnit(q.dpduOct[i])) : Frame::FromZ(ns);
    Vec3f woLocal = frame.ToLocal(wo);
    Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
    float betaW = kSpectral ? ((q.betaW != nullptr) ? q.betaW[i] : 0.0f) : 0.0f;
    float heroLambda = kSpectral ? ((q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f) : 0.0f;

    ClosureSample cs{};
    float4 nextBeta4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float outHeroLambda = kSpectral ? heroLambda : 0.0f;
    Vec3f wiWorld(0.0f);
    float invP = 1.0f / fmaxf(1e-6f, pSharpEff);

    if constexpr (kSpectral) {
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(heroLambda, &sw);
        ClosureSpectralContext sctx = MakeClosureSpectralContext(*scene, etaIMatId, etaTMatId);
        ClosureSpectralSample ssp =
            SampleClosureStandardSpectral4Fwd(c, woLocal, uBsdf, uChoice, sw, sctx);
        cs = ssp.sample;
        if (!cs.valid || cs.pdfFwd <= 1e-6f) return;
        wiWorld = Normalize(frame.ToWorld(cs.wiLocal));
        nextBeta4 = Scale4(Mul4(MakeBeta4(beta, betaW), ssp.w4), invP);
        if (ssp.terminateSecondary && outHeroLambda > 0.0f) {
            outHeroLambda = -outHeroLambda;
            nextBeta4 = TerminateSecondary4(nextBeta4);
        }
        if (!IsFinite4(nextBeta4) || MaxComponent4(nextBeta4) <= 1e-6f) return;
    } else {
        ClosureEvalContext evalCtx{};
        evalCtx.dielectricELut = scene->dielectricELut;
        evalCtx.dielectricEAvgLut = scene->dielectricEAvgLut;
        evalCtx.sheenLtcLut = scene->sheenLtcLut;
        cs = SampleClosureStandardFwd(c, woLocal, uBsdf, uChoice, evalCtx);
        if (!cs.valid || cs.pdfFwd <= 1e-6f) return;
        wiWorld = Normalize(frame.ToWorld(cs.wiLocal));
        float cosTerm = cs.isDelta ? fabsf(cs.wiLocal.z) : fabsf(Dot(ns, wiWorld));
        Vec3f nb = beta * cs.f * (cosTerm * invP / cs.pdfFwd);
        if (!IsFinite(nb) || MaxComponent(nb) <= 1e-6f) return;
        nextBeta4 = make_float4(nb.x, nb.y, nb.z, 0.0f);
    }

    uint8_t curGlassIdx = ClosureFindGlassLobe(c);
    bool hasGlass = (curGlassIdx != 0xFFu);
    uint32_t glassMatFlags = kMatFlagNone;
    float glassEta = 1.5f;
    if (hasGlass) {
        const ClosureLobe& gl = c.lobes[curGlassIdx];
        bool isThinGlass =
            ((c.flags & kClosureFlagThinWalled) != 0u) || ((gl.flags & kLobeFlagThinWalled) != 0u);
        glassMatFlags = isThinGlass ? kMatFlagThinWalled : kMatFlagNone;
        glassEta = gl.eta;
    }

    Point3f p(q.px[i], q.py[i], q.pz[i]);
    float errDist = q.errDist[i];
    Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
    bool twoSidedCull = (c.flags & kClosureFlagHasTransmission) == 0u;
    bool isDiffuseLobe = cs.isDiffuse || ((cs.lobeFlags & kLobeFlagDiffuse) != 0u);
    uint32_t nextFlags =
        (cs.isDelta ? kPixelFlagSpecular : 0u) | (twoSidedCull ? 0u : kPixelFlagTwoSided);
    uint8_t nextVisMask =
        cs.isTransmission ? kVisTransmission : (isDiffuseLobe ? kVisDiffuse : kVisGlossy);
    uint32_t nextDepthState = WithRayVisMask(IncrementSurfaceDepth(depthState), nextVisMask);
    float coneW = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
    float coneS = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
    float outSpread = coneS + (cs.isDelta ? 0.0f : (c.aovRoughness * 0.25f));
    float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
    uint32_t prevObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
    uint32_t pix = q.pixelIdx[i];
    float outPrevPdf = cs.isDelta ? cs.pdfFwd : (pSharpEff * cs.pdfFwd);
    bool glassTransBounce = hasGlass && cs.isTransmission && !isDiffuseLobe;

    float diffEta = 1.0f;
    uint32_t diffFlags = 0u;
    uint32_t dstIdx = PushDielectricBounceRay(
        *scene, *nextRaysPtr, MediumStackRef{q.medStackIds, q.medStackMeta, q.capacity, i},
        Ray(nextOrig, wiWorld, kInfinity), BetaVec3(nextBeta4), kSpectral ? nextBeta4.w : 0.0f, ns,
        outPrevPdf, pix, nextFlags, nextDepthState, coneW, outSpread, rayTime, outHeroLambda,
        hasGlass, glassTransBounce, cs.isDelta, c.sourceMatId, glassMatFlags, glassEta,
        enteringGlass, c.etaIOverride, c.etaTOverride, &diffEta, &diffFlags, 0u, prevObjId);
    if (nextRaysPtr->rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
        StoreBounceRayDiffDev(nextRaysPtr->rayDiff, dstIdx, q.rayDiff, i, p, q.ngOct[i], q.woOct[i],
                              wiWorld, diffEta, diffFlags, coneW, outSpread);
    }
}

template <bool kSpectral>
PBRT_D_NOINLINE void StoreSppmStandardVpFromSoADev(const ClosureQueue::View* __restrict__ qPtr,
                                                   SppmVisiblePointBuffer::View* __restrict__ vpPtr,
                                                   uint32_t i, ClosureRoughnessSplit split,
                                                   float pSharpEff, Normal3f ng, Normal3f ns) {
    const ClosureQueue::View& q = *qPtr;
    SppmVisiblePointBuffer::View& vp = *vpPtr;
    uint32_t pix = q.pixelIdx[i];
    if (split.roughMask == 0u || pix >= vp.capacity) return;

    Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
    float betaW = kSpectral ? ((q.betaW != nullptr) ? q.betaW[i] : 0.0f) : 0.0f;
    float heroLambda = kSpectral ? ((q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f) : 0.0f;
    Vec3f vpBeta = ComputeSppmVpBetaRgbDev(kSpectral, beta, betaW, heroLambda, 1.0f - pSharpEff);
    if (!IsFinite(vpBeta) || MaxComponent(vpBeta) <= 0.0f) return;

    SurfaceClosure c{};
    LoadClosureSoADev(q, i, &c);
    if (split.sharpMask != 0u) {
        FilterClosureLobesInPlace(&c, split.roughMask);
    }
    if (c.lobeCount == 0u) return;

    uint32_t hitFlags = q.hitFlags[i];
    bool hasTan = (hitFlags & kClosureHitFlagHasTangent) != 0u;
    bool vpAniso = hasTan && ClosureIsAnisotropic(c);
    uint8_t flags = vpAniso ? kSppmVpFlagHasTangent : kSppmVpFlagNone;
    for (uint8_t j = 0u; j < c.lobeCount && j < kMaxClosureLobes; ++j) {
        if ((c.lobes[j].flags & kLobeFlagTransmission) != 0u && c.lobes[j].weight > 0.0f) {
            flags |= kSppmVpFlagHasTransmission;
            break;
        }
    }

    vp.px[pix] = q.px[i];
    vp.py[pix] = q.py[i];
    vp.pz[pix] = q.pz[i];
    vp.woOct[pix] = q.woOct[i];
    vp.ngOct[pix] = EncodeOctUnit(ng);
    vp.nsOct[pix] = EncodeOctUnit(ns);
    vp.dpduOct[pix] = vpAniso ? q.dpduOct[i] : 0u;
    vp.betaR[pix] = vpBeta.x;
    vp.betaG[pix] = vpBeta.y;
    vp.betaB[pix] = vpBeta.z;
    StoreClosureSoARawDev(vp.closureVecs, vp.capacity, pix, &c);
    vp.vpFlags[pix] = flags;
    vp.valid[pix] = 1u;
}

template <bool kSpectral>
PBRT_D_NOINLINE void HandleSppmSssVpFromSoADev(const DeviceSceneView* __restrict__ scene,
                                               const ClosureQueue::View* __restrict__ qPtr,
                                               const ShadowRayQueue::View* __restrict__ shadowQ,
                                               SppmVisiblePointBuffer::View* __restrict__ vpPtr,
                                               uint32_t i, uint32_t cFlags, uint32_t sourceMatId,
                                               Normal3f ng, Normal3f ns, uint32_t depth,
                                               uint32_t iterIdx, uint32_t activeWidth,
                                               uint32_t samplerCfg) {
    const ClosureQueue::View& q = *qPtr;
    uint4 h6 = LoadClosureHeader6(q, i);
    uint4 l0v0 = LoadClosureLobeVec(q, i, 0u, 0u);
    uint4 l0v2 = LoadClosureLobeVec(q, i, 0u, 2u);

    SurfaceClosure vpC{};
    vpC.flags = kClosureFlagHasDiffuse | kClosureFlagHasReflection;
    vpC.sourceMatId = sourceMatId;
    vpC.aovRoughness = __uint_as_float(h6.z);
    vpC.aovAlbedo = ClampVec(UnpackVec3FromUint4(l0v0), 0.0f, 1.0f);
    vpC.tier = ClosureTier::kStandard;
    vpC.lobeCount = 1u;
    vpC.lobes[0].kind = static_cast<uint8_t>(ClosureLobeKind::kDiffuseEon);
    vpC.lobes[0].colorA = UnpackVec3FromUint4(l0v0);
    vpC.lobes[0].weight = 1.0f;
    vpC.lobes[0].sampleWeight = 1.0f;
    vpC.lobes[0].roughnessU = __uint_as_float(l0v2.x);
    vpC.lobes[0].roughnessV = __uint_as_float(l0v2.y);
    vpC.lobes[0].spdSlot = static_cast<uint8_t>(LobeSpdSlot::kAlbedo);
    vpC.lobes[0].flags = kLobeFlagReflection | kLobeFlagDiffuse;

    uint32_t pix = q.pixelIdx[i];
    Point3f p(q.px[i], q.py[i], q.pz[i]);
    float errDist = q.errDist[i];
    Vec3f wo = DecodeOctUnit(q.woOct[i]);
    Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
    float betaW = kSpectral ? ((q.betaW != nullptr) ? q.betaW[i] : 0.0f) : 0.0f;
    float heroLambda = kSpectral ? ((q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f) : 0.0f;
    float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
    MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};

    if (SceneHasAnyLight(*scene)) {
        QmcBounceDims qmc = QmcBounce(depth);
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, activeWidth, iterIdx, samplerCfg);
        Vec2f uLightPos = SampleQmc2D(sampleKey, qmc.LightPos(), seed, samplerCfg);
        float uLightPick = SampleQmc1D(sampleKey, qmc.LightPick(), seed, samplerCfg);
        uint8_t neeVisMask = ClosureNeeVisMaskFromFlags(cFlags);
        uint32_t neeObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
        UnifiedNeeSample nee =
            SampleUnifiedLightNEE(*scene, p, errDist, ng, ns, true, uLightPick, uLightPos,
                                  kSpectral, rayTime, heroLambda, neeVisMask, neeObjId);
        if (nee.valid && nee.pdf > 1e-10f) {
            float cosSurf = fabsf(Dot(ns, nee.wi));
            if (cosSurf > 0.0f) {
                float stTerm =
                    (Dot(ns, nee.wi) > 0.0f) ? ShadowTerminatorTerm(ng, ns, nee.wi) : 1.0f;
                Frame frame = Frame::FromZ(ns);
                Vec3f woLocal = frame.ToLocal(wo);
                Vec3f wiLocal = frame.ToLocal(nee.wi);
                if constexpr (kSpectral) {
                    SampledWavelengths sw{};
                    ReconstructHeroWavelengths(heroLambda, &sw);
                    ClosureSpectralContext sctx = MakeClosureSpectralContext(*scene);
                    ClosureSpectralEvalResult ev =
                        EvalClosureStandardSpectral4Fwd(vpC, woLocal, wiLocal, sw, sctx);
                    if (MaxComponent4(ev.f4) > 0.0f) {
                        float4 rad4 = ResolveNeeRadiance4(*scene, nee.radiance, nee.radianceW,
                                                          nee.spdId, nee.hasTexScale, heroLambda);
                        float4 ld4 = Scale4(Mul4(Mul4(MakeBeta4(beta, betaW), ev.f4), rad4),
                                            cosSurf * stTerm / nee.pdf);
                        if (IsFinite4(ld4) && MeanActive4(ld4, heroLambda) > 0.0f) {
                            PushShadowRay(*shadowQ, Ray(nee.shadowOrig, nee.wi, nee.tMax),
                                          BetaVec3(ld4), pix | kShadowFlagDirect, rayTime,
                                          heroLambda, ld4.w, medRef, 0u, scene->passRes,
                                          scene->infiniteLightCount, nee.packedShadowLight);
                        }
                    }
                } else {
                    ClosureEvalContext ctx{};
                    ctx.dielectricELut = scene->dielectricELut;
                    ctx.dielectricEAvgLut = scene->dielectricEAvgLut;
                    ctx.sheenLtcLut = scene->sheenLtcLut;
                    ClosureEvalResult ev = EvalClosureStandardFwd(vpC, woLocal, wiLocal, ctx);
                    if (Luminance(ev.f) > 0.0f) {
                        Vec3f ld = beta * ev.f * nee.radiance * (cosSurf * stTerm / nee.pdf);
                        if (IsFinite(ld) && Luminance(ld) > 0.0f) {
                            PushShadowRay(*shadowQ, Ray(nee.shadowOrig, nee.wi, nee.tMax), ld,
                                          pix | kShadowFlagDirect, rayTime, 0.0f, 0.0f, medRef, 0u,
                                          scene->passRes, scene->infiniteLightCount,
                                          nee.packedShadowLight);
                        }
                    }
                }
            }
        }
    }

    SppmVisiblePointBuffer::View& vp = *vpPtr;
    if (pix < vp.capacity) {
        Vec3f vpBeta = ComputeSppmVpBetaRgbDev(kSpectral, beta, betaW, heroLambda, 1.0f);
        if (IsFinite(vpBeta) && MaxComponent(vpBeta) > 0.0f) {
            vp.px[pix] = p.x;
            vp.py[pix] = p.y;
            vp.pz[pix] = p.z;
            vp.woOct[pix] = q.woOct[i];
            vp.ngOct[pix] = EncodeOctUnit(ng);
            vp.nsOct[pix] = EncodeOctUnit(ns);
            vp.dpduOct[pix] = 0u;
            vp.betaR[pix] = vpBeta.x;
            vp.betaG[pix] = vpBeta.y;
            vp.betaB[pix] = vpBeta.z;
            StoreClosureSoARawDev(vp.closureVecs, vp.capacity, pix, &vpC);
            vp.vpFlags[pix] = kSppmVpFlagNone;
            vp.valid[pix] = 1u;
        }
    }
}

template <bool kSpectral>
PBRT_D_NOINLINE void
EvalSppmHairNeeFromSoADev(const DeviceSceneView* __restrict__ scene,
                          const ClosureQueues::View* __restrict__ queues, uint32_t i, Vec3f woLocal,
                          Vec3f wiLocal, float heroLambda, uint32_t hairSeed,
                          float4* __restrict__ fOut, float* __restrict__ pdfOut) {
    SurfaceClosure c{};
    LoadClosureSoADev(queues->special, i, &c);
    if (c.lobeCount == 0u) {
        *fOut = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *pdfOut = 0.0f;
        return;
    }
    if constexpr (kSpectral) {
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(heroLambda, &sw);
        ClosureSpectralContext sctx =
            MakeClosureSpectralContext(*scene, kAirMediumEntry, kAirMediumEntry, hairSeed);
        ClosureSpectralEvalResult ev =
            closure_detail::EvalClosureHairSpectral4T<false>(c, woLocal, wiLocal, sw, sctx);
        *fOut = ev.f4;
        *pdfOut = ev.pdfFwd;
    } else {
        const ClosureLobe& lobe = c.lobes[0];
        GpuMaterial hMat{};
        GpuMaterialExt hExt{};
        closure_detail::ReconstructHairMaterial(c, lobe, &hMat, &hExt);
        float bsdfPdf = 0.0f;
        Vec3f f =
            EvalHairBSDFWithSigmaA(hMat, lobe.colorA, woLocal, wiLocal, &bsdfPdf, c.hairH, &hExt);
        *fOut = make_float4(f.x, f.y, f.z, 0.0f);
        *pdfOut = bsdfPdf;
    }
}

template <bool kSpectral>
PBRT_D_NOINLINE void SampleSppmHairBounceFromSoADev(const DeviceSceneView* __restrict__ scene,
                                                    const ClosureQueues::View* __restrict__ queues,
                                                    const RayQueue::View* __restrict__ nextRaysPtr,
                                                    uint32_t i, uint32_t cFlags, Normal3f ng,
                                                    Normal3f ns, uint32_t depthState, Vec2f uBsdf,
                                                    float uChoice, uint32_t hairSeed) {
    const ClosureQueue::View& q = queues->special;
    SurfaceClosure c{};
    LoadClosureSoADev(q, i, &c);
    if (c.lobeCount == 0u) return;

    Vec3f wo = DecodeOctUnit(q.woOct[i]);
    uint32_t hitFlags = q.hitFlags[i];
    bool hasTan = (hitFlags & kClosureHitFlagHasTangent) != 0u;
    Frame frame =
        hasTan ? Frame::FromZAndTangent(ns, DecodeOctUnit(q.dpduOct[i])) : Frame::FromZ(ns);
    Vec3f woLocal = frame.ToLocal(wo);
    Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
    float betaW = kSpectral ? ((q.betaW != nullptr) ? q.betaW[i] : 0.0f) : 0.0f;
    float heroLambda = kSpectral ? ((q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f) : 0.0f;

    ClosureSample cs{};
    float4 nextBeta4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    Vec3f wiWorld(0.0f);

    if constexpr (kSpectral) {
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(heroLambda, &sw);
        ClosureSpectralContext sctx =
            MakeClosureSpectralContext(*scene, kAirMediumEntry, kAirMediumEntry, hairSeed);
        ClosureSpectralSample ssp =
            SampleClosureHairSpectral4T<false>(c, woLocal, uBsdf, uChoice, sw, sctx);
        cs = ssp.sample;
        if (!cs.valid || cs.pdfFwd <= 1e-6f) return;
        wiWorld = Normalize(frame.ToWorld(cs.wiLocal));
        nextBeta4 = Mul4(MakeBeta4(beta, betaW), ssp.w4);
        if (!IsFinite4(nextBeta4) || MaxComponent4(nextBeta4) <= 1e-6f) return;
    } else {
        cs = SampleClosureHairRgbT<false>(c, woLocal, uBsdf, uChoice);
        if (!cs.valid || cs.pdfFwd <= 1e-6f) return;
        wiWorld = Normalize(frame.ToWorld(cs.wiLocal));
        float cosTerm = fabsf(Dot(ns, wiWorld));
        Vec3f nb = beta * cs.f * (cosTerm / cs.pdfFwd);
        if (!IsFinite(nb) || MaxComponent(nb) <= 1e-6f) return;
        nextBeta4 = make_float4(nb.x, nb.y, nb.z, 0.0f);
    }

    Point3f p(q.px[i], q.py[i], q.pz[i]);
    float errDist = q.errDist[i];
    Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
    bool twoSidedBounce = (cFlags & kClosureFlagHasTransmission) != 0u;
    uint32_t nextFlags =
        (cs.isDelta ? kPixelFlagSpecular : 0u) | (twoSidedBounce ? kPixelFlagTwoSided : 0u);
    uint8_t nextVisMask = cs.isTransmission ? kVisTransmission : kVisGlossy;
    uint32_t nextDepthState = WithRayVisMask(IncrementSurfaceDepth(depthState), nextVisMask);
    float cw = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
    float cs0 = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
    float outSpread = cs0 + (cs.isDelta ? 0.0f : c.aovRoughness * 0.25f);
    float rayT = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
    uint32_t pix = q.pixelIdx[i];
    uint32_t bounceObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
    MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
    uint32_t dstIdx =
        PushNextRay(*nextRaysPtr, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(nextBeta4), ns,
                    cs.pdfFwd, pix, nextFlags, medRef, nextDepthState, cw, outSpread, rayT,
                    heroLambda, kSpectral ? nextBeta4.w : 0.0f, 0u, bounceObjId);
    if (nextRaysPtr->rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
        StoreConeRayDiffDev(nextRaysPtr->rayDiff, dstIdx, p, wiWorld, cw, outSpread);
    }
}

PBRT_D_NOINLINE bool SampleSppmSpecialNeeLightDev(
    const DeviceSceneView& scene, const Point3f& p, float errDist, const Vec3f& wo,
    const Normal3f& ng, const Normal3f& ns, bool layeredTransGlass, bool twoSidedCull,
    uint32_t sampleKey, QmcBounceDims qmc, uint32_t seed, uint32_t samplerCfg, bool spectralMode,
    float rayTime, float heroLambda, UnifiedNeeSample* out, uint8_t neeVisMask = kVisAll,
    uint32_t objId = kNoLightLinkObjId) {
    if (!SceneHasAnyLight(scene)) return false;

    Vec2f uLightPos = SampleQmc2D(sampleKey, qmc.LightPos(), seed, samplerCfg);
    float uLightPick = SampleQmc1D(sampleKey, qmc.LightPick(), seed, samplerCfg);
    Normal3f nRef = layeredTransGlass ? FaceForward(ns, wo) : ns;
    SampleUnifiedLightNEEOut(scene, p, errDist, ng, nRef, twoSidedCull, uLightPick, uLightPos,
                             spectralMode, rayTime, heroLambda, out, neeVisMask, objId);
    return out->valid;
}

template <bool kSpectral>
PBRT_D void EvalSppmLayeredNeeInlineDev(const DeviceSceneView& scene,
                                        const ClosureQueues::View& queues, uint32_t i,
                                        Vec3f woLocal, Vec3f wiLocal, float heroLambda,
                                        uint32_t layerSeed, float4* __restrict__ fOut,
                                        float* __restrict__ pdfOut) {
    const ClosureQueue::View& q = queues.special;
    GpuMaterial topMat{};
    uint32_t sourceMatId = 0u;
    uint32_t specialSubMatId = closure_detail::kAirMatSentinel;
    uint16_t lobeFlags = 0u;
    float fallbackEta1 = 1.0f;
    ReconstructLayeredTopFromSoADev(q, i, &topMat, &sourceMatId, &specialSubMatId, &lobeFlags,
                                    nullptr, &fallbackEta1);
    if constexpr (kSpectral) {
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(heroLambda, &sw);
        ClosureSpectralContext sctx =
            MakeSpecialStage2ContextFromFlagsDev(scene, queues, i, kClosureFlagLayered, layerSeed);
        uint32_t botId = 0xFFFFFFFFu;
        GpuMaterial botFallback{};
        const GpuMaterialExt* botExt = nullptr;
        const GpuMaterial* botMat = ResolveSpectralLayeredBottomSoADev(
            sctx, sourceMatId, specialSubMatId, topMat.albedo, &botId, &botFallback, &botExt);
        ClosureSpectralEvalResult ev = EvalLayeredMaterialSpectral4T<false>(
            topMat, botMat, botExt, botId, lobeFlags, fallbackEta1, woLocal, wiLocal, sw, sctx);
        *fOut = ev.f4;
        *pdfOut = ev.pdfFwd;
    } else {
        GpuMaterial botFallback{};
        const GpuMaterial* botMat =
            (queues.layeredBotMat != nullptr)
                ? &queues.layeredBotMat[i]
                : (botFallback = MakeMatteMaterial(topMat.albedo), &botFallback);
        const GpuMaterialExt* botExt = ((q.hitFlags[i] & kClosureHitFlagHasLayeredBotExt) != 0u &&
                                        queues.layeredBotExt != nullptr)
                                           ? &queues.layeredBotExt[i]
                                           : nullptr;
        MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
        uint32_t topMedMatId = LoadTopDielectricMatIdRef(medRef, scene.materials);
        float eta1 = ResolveIncidentEtaFast(topMedMatId, scene.materials);
        LayeredEvalCtx lctx{
            &topMat,           botMat,  botExt, scene.dielectricELut,   scene.dielectricEAvgLut,
            scene.sheenLtcLut, nullptr, eta1,   kDefaultLayeredSamples, kDefaultLayeredMaxDepth};
        float4 lr = EvalLayeredLevel0(&lctx, woLocal, wiLocal, layerSeed);
        *fOut = make_float4(lr.x, lr.y, lr.z, 0.0f);
        *pdfOut = lr.w;
    }
}

template <bool kSpectral>
PBRT_D_NOINLINE void PushSppmLayeredNeeShadowSoADev(
    const DeviceSceneView* __restrict__ scene, const ClosureQueue::View* __restrict__ qPtr,
    const ShadowRayQueue::View* __restrict__ shadowQ, const UnifiedNeeSample* __restrict__ nee,
    uint32_t i, uint32_t depth, int maxDepth, float4 fVal, float bsdfPdf, float cosSt) {
    const ClosureQueue::View& q = *qPtr;
    uint32_t pix = q.pixelIdx[i];
    float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
    Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
    MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
    uint32_t depthState =
        (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
    uint32_t surfDepth = UnpackSurfaceDepth(depthState);
    bool canBounce = (static_cast<int>(surfDepth) + 1 < maxDepth);
    float misW = (canBounce && !nee->isDelta)
                     ? ((bsdfPdf > 1e-6f) ? PowerHeuristic(1, nee->pdf, 1, bsdfPdf) : 0.0f)
                     : 1.0f;
    if (misW <= 0.0f || nee->pdf <= 1e-10f) return;

    if constexpr (kSpectral) {
        if (MaxComponent4(fVal) <= 0.0f) return;
        float betaW = (q.betaW != nullptr) ? q.betaW[i] : 0.0f;
        float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;
        float4 rad4 = ResolveNeeRadiance4(*scene, nee->radiance, nee->radianceW, nee->spdId,
                                          nee->hasTexScale, heroLambda);
        float4 ld4 =
            Scale4(Mul4(Mul4(MakeBeta4(beta, betaW), fVal), rad4), cosSt * misW / nee->pdf);
        if (IsFinite4(ld4) && MeanActive4(ld4, heroLambda) > 0.0f) {
            PushShadowRay(*shadowQ, Ray(nee->shadowOrig, nee->wi, nee->tMax), BetaVec3(ld4),
                          pix | kShadowFlagDirect, rayTime, heroLambda, ld4.w, medRef, 0u,
                          scene->passRes, scene->infiniteLightCount, nee->packedShadowLight);
        }
    } else {
        Vec3f fRgb(fVal.x, fVal.y, fVal.z);
        if (Luminance(fRgb) <= 0.0f) return;
        Vec3f ld = beta * fRgb * nee->radiance * (cosSt * misW / nee->pdf);
        if (IsFinite(ld) && Luminance(ld) > 0.0f) {
            PushShadowRay(*shadowQ, Ray(nee->shadowOrig, nee->wi, nee->tMax), ld,
                          pix | kShadowFlagDirect, rayTime, 0.0f, 0.0f, medRef, 0u, scene->passRes,
                          scene->infiniteLightCount, nee->packedShadowLight);
        }
    }
}

template <bool kSpectral>
PBRT_D void SampleSppmLayeredBounceInlineDev(const DeviceSceneView& scene,
                                             const ClosureQueues::View& queues, uint32_t i,
                                             Vec3f woLocal, Vec2f uBsdf, float uChoice,
                                             float heroLambda, uint32_t layerSeed,
                                             ClosureSample* __restrict__ cs,
                                             float4* __restrict__ w4, bool* __restrict__ termSec) {
    const ClosureQueue::View& q = queues.special;
    GpuMaterial topMat{};
    uint32_t sourceMatId = 0u;
    uint32_t specialSubMatId = closure_detail::kAirMatSentinel;
    uint16_t lobeFlags = 0u;
    float lobeEffRough = 0.0f;
    float fallbackEta1 = 1.0f;
    ReconstructLayeredTopFromSoADev(q, i, &topMat, &sourceMatId, &specialSubMatId, &lobeFlags,
                                    &lobeEffRough, &fallbackEta1);
    ClosureSpectralContext sctx =
        MakeSpecialStage2ContextFromFlagsDev(scene, queues, i, kClosureFlagLayered, layerSeed);
    if constexpr (kSpectral) {
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(heroLambda, &sw);
        uint32_t botId = 0xFFFFFFFFu;
        GpuMaterial botFallback{};
        const GpuMaterialExt* botExt = nullptr;
        const GpuMaterial* botMat = ResolveSpectralLayeredBottomSoADev(
            sctx, sourceMatId, specialSubMatId, topMat.albedo, &botId, &botFallback, &botExt);
        ClosureSpectralSample ssp = SampleLayeredMaterialSpectral4T<false>(
            topMat, botMat, botExt, botId, lobeFlags, lobeEffRough, fallbackEta1, woLocal, uBsdf,
            uChoice, sw, sctx);
        *cs = ssp.sample;
        *w4 = ssp.w4;
        *termSec = ssp.terminateSecondary;
    } else {
        GpuMaterial botFallback{};
        const GpuMaterialExt* botExt = nullptr;
        const GpuMaterial* botMat = sctx.layeredBotMat;
        if (botMat != nullptr) {
            botExt = sctx.layeredBotExt;
            if (botExt == nullptr && specialSubMatId != closure_detail::kAirMatSentinel) {
                botExt = closure_detail::LookupMaterialExtSafe(sctx.materials, sctx.materialExt,
                                                               sctx.materialCount, specialSubMatId);
            }
        } else {
            botMat = closure_detail::LookupMaterialSafe(sctx.materials, sctx.materialCount,
                                                        specialSubMatId);
            if (botMat != nullptr) {
                botExt = closure_detail::LookupMaterialExtSafe(sctx.materials, sctx.materialExt,
                                                               sctx.materialCount, specialSubMatId);
            } else {
                botFallback = MakeMatteMaterial(topMat.albedo);
                botMat = &botFallback;
            }
        }
        BSDFSample bs = SampleLayeredBSDFWithBottom(
            topMat, *botMat, woLocal, uBsdf, uChoice, layerSeed, fallbackEta1, botExt,
            scene.dielectricELut, scene.dielectricEAvgLut, scene.sheenLtcLut, scene.materials);
        ClosureSample out{};
        if (bs.valid) {
            out.wiLocal = bs.wiLocal;
            out.f = bs.f;
            out.pdfFwd = bs.pdf;
            out.sampledRoughness = bs.isDelta ? 0.0f : lobeEffRough;
            out.lobeFlags = lobeFlags;
            out.lobeKind = ClosureLobeKind::kLayered;
            out.lobeIdx = 0u;
            out.isDelta = bs.isDelta;
            out.isTransmission = bs.isTransmission;
            out.isDiffuse = bs.isDiffuse;
            out.valid = true;
        }
        *cs = out;
        *w4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *termSec = false;
    }
}

template <bool kSpectral>
PBRT_D_NOINLINE void FinishSppmLayeredBounceSoADev(const DeviceSceneView* __restrict__ scene,
                                                   const ClosureQueues::View* __restrict__ queues,
                                                   const RayQueue::View* __restrict__ nextRaysPtr,
                                                   uint32_t i, uint32_t depth,
                                                   const ClosureSample* __restrict__ csPtr,
                                                   float4 w4, bool termSec) {
    const ClosureQueue::View& q = queues->special;
    const ClosureSample& cs = *csPtr;
    if (!cs.valid || cs.pdfFwd <= 1e-6f) return;

    uint4 h0 = LoadClosureHeader0(q, i);
    uint32_t cFlags = h0.x;
    uint32_t hitFlags = q.hitFlags[i];
    uint32_t depthState =
        (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
    uint32_t pix = q.pixelIdx[i];
    Point3f p(q.px[i], q.py[i], q.pz[i]);
    float errDist = q.errDist[i];
    Vec3f wo = DecodeOctUnit(q.woOct[i]);
    Normal3f ng = DecodeOctNormal(q.ngOct[i]);
    Normal3f ns = DecodeOctNormal(q.nsOct[i]);
    bool layeredTransGlass =
        (queues->layeredBotMat != nullptr) &&
        (static_cast<MaterialType>(queues->layeredBotMat[i].type) == MaterialType::kGlass);
    if (!layeredTransGlass) {
        if (Dot(ng, wo) < 0.0f) ng = -ng;
        if (Dot(ns, wo) < 0.0f) ns = -ns;
    } else if (Dot(ng, ns) < 0.0f) {
        ns = -ns;
    }
    bool enteringGlass = !layeredTransGlass || (Dot(ng, wo) > 0.0f);
    bool hasTan = (hitFlags & kClosureHitFlagHasTangent) != 0u;
    Frame frame =
        hasTan ? Frame::FromZAndTangent(ns, DecodeOctUnit(q.dpduOct[i])) : Frame::FromZ(ns);
    Vec3f wiWorld = Normalize(frame.ToWorld(cs.wiLocal));

    Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
    float heroLambda = kSpectral ? ((q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f) : 0.0f;
    float4 newBeta4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (kSpectral) {
        float betaW = (q.betaW != nullptr) ? q.betaW[i] : 0.0f;
        newBeta4 = Mul4(MakeBeta4(beta, betaW), w4);
        if (termSec && heroLambda > 0.0f) {
            heroLambda = -heroLambda;
            newBeta4 = TerminateSecondary4(newBeta4);
        }
    } else {
        float cosTerm = cs.isDelta ? fabsf(cs.wiLocal.z) : fabsf(Dot(ns, wiWorld));
        Vec3f nb = beta * cs.f * (cosTerm / cs.pdfFwd);
        newBeta4 = make_float4(nb.x, nb.y, nb.z, 0.0f);
    }
    if (!IsFinite4(newBeta4) || MaxComponent4(newBeta4) <= 1e-6f) return;

    Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
    bool twoSidedBounce = (cFlags & kClosureFlagHasTransmission) != 0u;
    uint32_t nextFlags =
        (cs.isDelta ? kPixelFlagSpecular : 0u) | (twoSidedBounce ? kPixelFlagTwoSided : 0u);
    bool isDiffuseLobe = cs.isDiffuse || ((cs.lobeFlags & kLobeFlagDiffuse) != 0u);
    uint8_t nextVisMask =
        cs.isTransmission ? kVisTransmission : (isDiffuseLobe ? kVisDiffuse : kVisGlossy);
    uint32_t nextDepthState = WithRayVisMask(IncrementSurfaceDepth(depthState), nextVisMask);
    float cw = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
    float cs0 = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
    float aovRough = __uint_as_float(LoadClosureHeader6(q, i).z);
    float outSpread = cs0 + (cs.isDelta ? 0.0f : aovRough * 0.25f);
    float rayT = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
    uint32_t bounceObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
    MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
    uint32_t dstIdx = 0xFFFFFFFFu;
    float diffEta = 1.0f;
    uint32_t diffFlags = 0u;
    if (layeredTransGlass && queues->layeredBotMat != nullptr) {
        const GpuMaterial& botMat = queues->layeredBotMat[i];
        dstIdx = PushDielectricBounceRay(
            *scene, *nextRaysPtr, medRef, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(newBeta4),
            kSpectral ? newBeta4.w : 0.0f, ns, cs.pdfFwd, pix, nextFlags, nextDepthState, cw,
            outSpread, rayT, heroLambda, true, cs.isTransmission, cs.isDelta, h0.w, botMat.flags,
            botMat.eta, enteringGlass, -1.0f, -1.0f, &diffEta, &diffFlags, 0u, bounceObjId);
    } else {
        dstIdx = PushNextRay(*nextRaysPtr, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(newBeta4),
                             ns, cs.pdfFwd, pix, nextFlags, medRef, nextDepthState, cw, outSpread,
                             rayT, heroLambda, kSpectral ? newBeta4.w : 0.0f, 0u, bounceObjId);
    }
    if (nextRaysPtr->rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
        if (diffFlags != 0u) {
            StoreBounceRayDiffDev(nextRaysPtr->rayDiff, dstIdx, q.rayDiff, i, p, q.ngOct[i],
                                  q.woOct[i], wiWorld, diffEta, diffFlags, cw, outSpread);
        } else {
            StoreConeRayDiffDev(nextRaysPtr->rayDiff, dstIdx, p, wiWorld, cw, outSpread);
        }
    }
}

template <bool kSpectral>
PBRT_D_NOINLINE void
SplatPhotonToGridDev(const DeviceSceneView& scene, SppmVisiblePointBuffer::View vp,
                     SppmPixelStateBuffer::View state, SppmHashGridBuffer::View gridBuf, Point3f p,
                     Normal3f ng, Vec3f woPhoton, Vec3f photonFlux, float heroLambda) {
    if constexpr (kSpectral) {
        if (heroLambda <= 0.0f) return;
    }
    float4 gp0 = gridBuf.gridParams[0];
    float4 gp1 = gridBuf.gridParams[1];
    float invCellSize = gp1.w;
    if (invCellSize <= 0.0f) return;
    if (p.x < gp0.x || p.y < gp0.y || p.z < gp0.z || p.x > gp1.x || p.y > gp1.y || p.z > gp1.z) {
        return;
    }

    SppmCellCoord cell = SppmPointToCell(p, Point3f(gp0.x, gp0.y, gp0.z), invCellSize);
    uint32_t bucket = SppmHashCell(cell.x, cell.y, cell.z);
    uint32_t nodeIdx = gridBuf.head[bucket];
    uint32_t steps = 0u;

    while (nodeIdx != 0xFFFFFFFFu && steps < vp.capacity) {
        uint32_t vpPix = gridBuf.nodePixel[nodeIdx];
        nodeIdx = gridBuf.nodeNext[nodeIdx];
        ++steps;

        if (vpPix >= vp.capacity || vp.valid[vpPix] == 0u) continue;
        float r = state.radius[vpPix];
        Point3f vpP(vp.px[vpPix], vp.py[vpPix], vp.pz[vpPix]);
        Vec3f diff = p - vpP;
        if (LengthSquared(diff) > r * r) continue;

        uint8_t vpFlag = vp.vpFlags[vpPix];
        bool isTransVp = (vpFlag & kSppmVpFlagHasTransmission) != 0u;
        Normal3f vpNg = DecodeOctNormal(vp.ngOct[vpPix]);
        if (isTransVp) {
            if (fabsf(Dot(vpNg, ng)) <= 0.1f) continue;
        } else {
            if (Dot(vpNg, woPhoton) <= 0.0f || Dot(vpNg, ng) <= 0.1f) continue;
        }

        Normal3f vpNs = DecodeOctNormal(vp.nsOct[vpPix]);
        Vec3f vpWo = DecodeOctUnit(vp.woOct[vpPix]);
        bool hasTan = (vpFlag & kSppmVpFlagHasTangent) != 0u;
        Frame vpFrame = hasTan ? Frame::FromZAndTangent(vpNs, DecodeOctUnit(vp.dpduOct[vpPix]))
                               : Frame::FromZ(vpNs);
        Vec3f woLocal = vpFrame.ToLocal(vpWo);
        Vec3f wiLocal = vpFrame.ToLocal(woPhoton);

        SurfaceClosure vpClosure{};
        LoadClosureSoARawDev(vp.closureVecs, vp.capacity, vpPix, &vpClosure);

        Vec3f contrib(0.0f);
        if constexpr (kSpectral) {
            SampledWavelengths sw{};
            ReconstructHeroWavelengths(heroLambda, &sw);
            sw.secondaryTerminated = true;
            ClosureSpectralContext sctx = MakeClosureSpectralContext(scene);
            ClosureSpectralEvalResult ev =
                EvalClosureStandardSpectral4Fwd(vpClosure, woLocal, wiLocal, sw, sctx);
            float fLam = ev.f4.x;
            if (fLam <= 0.0f || !isfinite(fLam)) continue;
            Vec3f photonRgb = SpectralSampleToLinearRGB(photonFlux.x * fLam, heroLambda);
            Vec3f vpBeta(vp.betaR[vpPix], vp.betaG[vpPix], vp.betaB[vpPix]);
            contrib = vpBeta * photonRgb;
        } else {
            ClosureEvalContext evalCtx{};
            evalCtx.dielectricELut = scene.dielectricELut;
            evalCtx.dielectricEAvgLut = scene.dielectricEAvgLut;
            evalCtx.sheenLtcLut = scene.sheenLtcLut;
            ClosureEvalResult ev = EvalClosureStandardFwd(vpClosure, woLocal, wiLocal, evalCtx);
            if (MaxComponent(ev.f) <= 0.0f) continue;
            Vec3f vpBeta(vp.betaR[vpPix], vp.betaG[vpPix], vp.betaB[vpPix]);
            contrib = vpBeta * photonFlux * ev.f;
        }
        if (!IsFinite(contrib)) continue;

        atomicAdd(&state.M[vpPix], 1u);
        if (contrib.x != 0.0f) atomicAdd(&state.phiR[vpPix], contrib.x);
        if (contrib.y != 0.0f) atomicAdd(&state.phiG[vpPix], contrib.y);
        if (contrib.z != 0.0f) atomicAdd(&state.phiB[vpPix], contrib.z);
    }
}

PBRT_D GpuMaterial ConvertSpecialPhotonMatToMatte(const GpuMaterial& mat,
                                                  const GpuMaterialExt* matExt) {
    auto mType = static_cast<MaterialType>(mat.type);
    if (mType == MaterialType::kSubsurface) {
        return MakeMatteMaterial(mat.albedo, mat.roughness);
    }
    if (mType == MaterialType::kHair) {
        Vec3f sig = ResolveHairSigmaA(mat, matExt);
        Vec3f hairAlb(expf(-fmaxf(0.0f, sig.x) * 0.5f), expf(-fmaxf(0.0f, sig.y) * 0.5f),
                      expf(-fmaxf(0.0f, sig.z) * 0.5f));
        return MakeMatteMaterial(hairAlb, 0.5f);
    }
    return mat;
}

PBRT_D_NOINLINE void BuildSppmPhotonClosureDev(const DeviceSceneView& scene,
                                               const SppmResolvedHit& rh, uint32_t* rng,
                                               Normal3f* nsInOut, uint32_t* dpduOctOut,
                                               SurfaceClosure* outClosure) {
    uint32_t matId = ResolveMixMaterialIdDev(
        scene, rh.matId, rh.uv, []() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); },
        [&](uint32_t) { return SppmRand01(*rng); });

    GpuMaterial mat = scene.materials[matId];
    auto mType = static_cast<MaterialType>(mat.type);
    uint32_t dpduOct = rh.hasTangent ? EncodeOctUnit(rh.dpdu) : 0u;
    uint32_t texFlags = rh.hasTangent ? kMatFlagHasTangent : 0u;
    Normal3f ns = *nsInOut;

    ClosureBuildParams bp{};
    bp.mediumEta1 = 1.0f;
    bp.matId = matId;
    bp.materials = scene.materials;
    bp.materialExt = scene.materialExt;
    bp.materialCount = 0xFFFFFFFFu;

    if (mType == MaterialType::kLayered) {
        GpuMaterial topMat{};
        ResolveLayeredTopTextures(scene, matId, texFlags, rh.uv,
                                  make_float4(0.0f, 0.0f, 0.0f, 0.0f), rh.ng, &topMat, &ns,
                                  &dpduOct);
        uint32_t botId = 0xFFFFFFFFu;
        GpuMaterial botMat{};
        GpuMaterialExt botExt{};
        bool botHasExt = false;
        ResolveLayeredBottomMaterial(scene, topMat, rh.uv, make_float4(0.0f, 0.0f, 0.0f, 0.0f), ns,
                                     &botId, &botMat, &botExt, &botHasExt);
        if (static_cast<MaterialType>(botMat.type) == MaterialType::kLayered) {
            uint32_t innerId = botMat.layerBottomMatId;
            GpuMaterial innerFallback{};
            const GpuMaterial* innerPtr =
                ResolveLayeredInnerBottomPtr(botMat, scene.materials, &innerFallback);
            botId = (innerId != 0xFFFFFFFFu) ? innerId : botId;
            botMat = *innerPtr;
            const GpuMaterialExt* innerExt =
                (botId != 0xFFFFFFFFu)
                    ? LookupMaterialExtPtr(scene.materialExt, botMat.flags, botId)
                    : nullptr;
            botHasExt = (innerExt != nullptr);
            if (botHasExt) botExt = *innerExt;
        }
        auto botType = static_cast<MaterialType>(botMat.type);
        if (botType == MaterialType::kSubsurface || botType == MaterialType::kHair) {
            botMat = ConvertSpecialPhotonMatToMatte(botMat, botHasExt ? &botExt : nullptr);
            botHasExt = false;
        }
        bp.matId = (botId != 0xFFFFFFFFu) ? botId : matId;
        closure_detail::BuildClosureIntoSink<false>(closure_detail::ClosureLocalSink{outClosure},
                                                    botMat, botHasExt ? &botExt : nullptr, bp);
        if (!LayeredShouldCollapse(topMat, 1.0f) && outClosure->lobeCount < kMaxClosureLobes) {
            for (uint8_t j = 0u; j < outClosure->lobeCount; ++j) {
                outClosure->lobes[j].flags |= kLobeFlagUnderCoat;
            }
            float topEta = fmaxf(1.01f, topMat.eta);
            Vec3f topTrans = LayeredTransmittance(Max(topMat.attenuationSigma, Vec3f(0.0f)),
                                                  topMat.layerThickness, 1.0f);
            outClosure->coatWeight = 1.0f;
            outClosure->coatIor = topEta;
            outClosure->coatColor = ClampVec(outClosure->coatColor * topTrans, 0.0f, 1.0f);
            outClosure->coatDarkening = 0.0f;
            outClosure->flags |= kClosureFlagHasCoat;

            ClosureLobe lcc{};
            lcc.kind = static_cast<uint8_t>(ClosureLobeKind::kClearcoat);
            lcc.fresnelKind = static_cast<uint8_t>(LobeFresnelKind::kDielectric);
            lcc.colorA = Vec3f(1.0f);
            lcc.weight = 1.0f;
            lcc.sampleWeight = 0.25f;
            lcc.roughnessU = Clamp(topMat.roughness, 0.01f, 1.0f);
            lcc.roughnessV = Clamp(topMat.roughnessV, 0.01f, 1.0f);
            lcc.eta = topEta;
            lcc.param0 = 1.0f;
            lcc.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kNone);
            lcc.flags = kLobeFlagReflection | kLobeFlagGlossy | kLobeFlagCoat;
            outClosure->lobes[outClosure->lobeCount++] = lcc;
            closure_detail::RefreshClosureFlags(outClosure);
        }
        *nsInOut = ns;
        *dpduOctOut = dpduOct;
        return;
    }

    const GpuMaterialExt* matExtPtr = LookupMaterialExtPtr(scene.materialExt, mat.flags, matId);
    GpuMaterialExt matExtLoc{};
    GpuMaterialExt* matExtMut = nullptr;
    if (matExtPtr != nullptr) {
        matExtLoc = *matExtPtr;
        matExtMut = &matExtLoc;
    }
    if (scene.textureCount > 0u) {
        ApplySurfaceTexturesDev<BsdfCategoryMode::kDynamic>(
            scene, texFlags, rh.uv, make_float4(0.0f, 0.0f, 0.0f, 0.0f), rh.ng, matExtPtr, &mat,
            &ns, &dpduOct, matExtMut);
    }
    if (mType == MaterialType::kSubsurface || mType == MaterialType::kHair) {
        mat = ConvertSpecialPhotonMatToMatte(mat, matExtMut);
        matExtMut = nullptr;
    }
    closure_detail::BuildClosureIntoSink<false>(closure_detail::ClosureLocalSink{outClosure}, mat,
                                                matExtMut, bp);
    *nsInOut = ns;
    *dpduOctOut = dpduOct;
}

template <bool kSpectral>
PBRT_D_NOINLINE bool SampleSppmPhotonBounceDev(
    const DeviceSceneView& scene, SurfaceClosure* c, Point3f p, float errDist, Normal3f ng,
    Normal3f ns, uint32_t dpduOct, bool hasTangent, Vec3f wo, Vec3f flux, float heroLambda,
    uint8_t glassIdx, bool hasGlass, bool thinWalled, bool entering, Vec2f uBsdf, float uChoice,
    Vec3f* outWiWorld, Point3f* outNextOrig, Vec3f* outNextFlux, float* outSurviveMetric) {
    if (hasGlass) {
        const ClosureLobe& gl = c->lobes[glassIdx];
        float matEta = gl.eta;
        if constexpr (kSpectral) {
            ClosureSpectralContext etaCtx = MakeClosureSpectralContext(scene);
            matEta = closure_detail::EvalClosureEtaAtLambda(*c, gl, etaCtx, heroLambda);
        }
        c->etaIOverride = thinWalled ? 1.0f : (entering ? 1.0f : matEta);
        c->etaTOverride = thinWalled ? matEta : (entering ? matEta : 1.0f);
    }

    Frame frame = (hasTangent && ClosureIsAnisotropic(*c))
                      ? Frame::FromZAndTangent(ns, DecodeOctUnit(dpduOct))
                      : Frame::FromZ(ns);
    Vec3f woLocal = frame.ToLocal(wo);

    ClosureSample cs{};
    float4 w4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (kSpectral) {
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(heroLambda, &sw);
        sw.secondaryTerminated = true;
        ClosureSpectralContext sctx = MakeClosureSpectralContext(scene);
        sctx.mode = TransportMode::kImportance;
        ClosureSpectralSample ssp =
            SampleClosureStandardSpectral4Fwd(*c, woLocal, uBsdf, uChoice, sw, sctx);
        cs = ssp.sample;
        w4 = ssp.w4;
    } else {
        ClosureEvalContext evalCtx{};
        evalCtx.dielectricELut = scene.dielectricELut;
        evalCtx.dielectricEAvgLut = scene.dielectricEAvgLut;
        evalCtx.sheenLtcLut = scene.sheenLtcLut;
        evalCtx.mode = TransportMode::kImportance;
        cs = SampleClosureStandardFwd(*c, woLocal, uBsdf, uChoice, evalCtx);
    }
    if (!cs.valid || cs.pdfFwd <= 1e-6f) return false;

    Vec3f wiWorld = Normalize(frame.ToWorld(cs.wiLocal));
    bool hasTransmission = ClosureHasFlag(*c, kClosureFlagHasTransmission);
    if (cs.isTransmission) {
        if (hasGlass && !thinWalled && Dot(wiWorld, ng) * Dot(wo, ng) >= 0.0f) return false;
    } else if (!hasGlass && !hasTransmission && Dot(wiWorld, ng) <= 0.0f) {
        return false;
    }

    float cosNs = fabsf(Dot(wiWorld, ns));
    float adjointCorr = 1.0f;
    if (!cs.isDelta) {
        float num = fabsf(Dot(wo, ns)) * fabsf(Dot(wiWorld, ng));
        float den = fmaxf(1e-6f, fabsf(Dot(wo, ng)) * cosNs);
        adjointCorr = Clamp(num / den, 0.25f, 4.0f);
    }

    Vec3f nextFlux(0.0f);
    float surviveMetric = 0.0f;
    if constexpr (kSpectral) {
        float tLam = w4.x * adjointCorr;
        float fNext = flux.x * tLam;
        if (!isfinite(fNext) || fNext <= 1e-12f) return false;
        surviveMetric = Clamp(tLam, 0.0f, 1.0f);
        nextFlux = Vec3f(fNext, 0.0f, 0.0f);
    } else {
        Vec3f throughputRgb = cs.f * (cosNs * adjointCorr / cs.pdfFwd);
        nextFlux = flux * throughputRgb;
        if (!IsFinite(nextFlux) || MaxComponent(nextFlux) <= 1e-12f) return false;
        surviveMetric = Clamp(MaxComponent(throughputRgb), 0.0f, 1.0f);
    }

    *outWiWorld = wiWorld;
    *outNextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
    *outNextFlux = nextFlux;
    *outSurviveMetric = surviveMetric;
    return true;
}

PBRT_D_NOINLINE void EmitSppmLightPhotonDev(const DeviceSceneView& scene, uint32_t photonIdx,
                                            uint32_t iterIdx, Point3f worldCenter,
                                            float worldRadius, float shutterOpen,
                                            float shutterClose, bool enableSpectral,
                                            SppmPhotonQueue::View photonsOut) {
    uint32_t rng = HashCombine(photonIdx + 1u, HashCombine(iterIdx + 1u, 0x9E3779B9u));
    if (rng == 0u) rng = 0x12345678u;

    float rayTime = shutterOpen;
    if (shutterClose > shutterOpen) {
        rayTime = Lerp(SppmRand01(rng), shutterOpen, shutterClose);
    }

    float heroLambda = 0.0f;
    float invLambdaPdfSpan = 1.0f;
    if (enableSpectral) {
        float uLam = SppmRand01(rng);
        heroLambda = SampleVisibleWavelength(uLam);
        float lamPdf = VisibleWavelengthPdf(heroLambda);
        if (lamPdf <= 1e-8f) return;
        invLambdaPdfSpan = 1.0f / (lamPdf * kLambdaSpan);
    }

    const bool hasEnv =
        (scene.infiniteLightCount > 0u && scene.infiniteLights != nullptr && scene.probEnv > 0.0f);
    const bool hasSun =
        (scene.sunDisk != nullptr && scene.sunDisk->enabled != 0u && scene.probSunDisk > 0.0f);
    const bool hasBvh =
        (scene.lightNodeCount > 0u && scene.lightNodes != nullptr && scene.probLightBvh > 0.0f);
    const bool hasDir = (scene.directionalCount > 0u && scene.directionalIndices != nullptr &&
                         scene.directionalCdf != nullptr && scene.directionalPmf != nullptr &&
                         scene.probDirectional > 0.0f);

    float wEnv = hasEnv ? scene.probEnv : 0.0f;
    float wSun = hasSun ? scene.probSunDisk : 0.0f;
    float wBvh = hasBvh ? scene.probLightBvh : 0.0f;
    float wDir = hasDir ? scene.probDirectional : 0.0f;
    float wSum = wEnv + wSun + wBvh + wDir;
    if (wSum <= 1e-8f) return;
    float invSum = 1.0f / wSum;
    float pEnv = wEnv * invSum;
    float pSun = wSun * invSum;
    float pBvh = wBvh * invSum;
    float pDir = wDir * invSum;

    float uCat = SppmRand01(rng);
    float uPosX = SppmRand01(rng);
    float uPosY = SppmRand01(rng);
    Vec2f uPos(uPosX, uPosY);
    float uDirX = SppmRand01(rng);
    float uDirY = SppmRand01(rng);
    Vec2f uDir(uDirX, uDirY);

    Point3f orig(0.0f);
    Vec3f dir(0.0f, -1.0f, 0.0f);
    Vec3f baseColor(0.0f);
    Vec3f texScale(1.0f);
    int32_t spdId = -1;
    float fluxGeomScale = 0.0f;
    constexpr uint8_t kSppmPhotonVis =
        static_cast<uint8_t>(kVisDiffuse | kVisGlossy | kVisTransmission);

    if (hasBvh && uCat < pBvh) {
        float uTree = Clamp(uCat / fmaxf(pBvh, 1e-6f), 0.0f, 0.999999f);
        uint32_t nodeIdx = 0u;
        float pmf = pBvh;
        while (scene.lightNodes[nodeIdx].isLeaf == 0u) {
            uint32_t leftIdx = nodeIdx + 1u;
            uint32_t rightIdx = scene.lightNodes[nodeIdx].leftOrLight;
            float wL = fmaxf(0.0f, scene.lightNodes[leftIdx].phi);
            float wR = fmaxf(0.0f, scene.lightNodes[rightIdx].phi);
            float s = wL + wR;
            float pL = (s > 0.0f) ? (wL / s) : 0.5f;
            if (pL >= 1.0f || (pL > 0.0f && uTree < pL)) {
                uTree = Clamp(uTree / fmaxf(pL, 1e-6f), 0.0f, 0.999999f);
                pmf *= pL;
                nodeIdx = leftIdx;
            } else {
                float pR = 1.0f - pL;
                uTree = Clamp((uTree - pL) / fmaxf(pR, 1e-6f), 0.0f, 0.999999f);
                pmf *= pR;
                nodeIdx = rightIdx;
            }
        }
        if (pmf <= 1e-12f) return;

        const LightBVHNode leaf = scene.lightNodes[nodeIdx];
        if (leaf.isLeaf == 1u) {
            uint32_t lid = leaf.leftOrLight;
            if (scene.lights == nullptr || lid >= scene.lightCount) return;
            if (!IsAreaLightVisible(scene.passRes, lid, kSppmPhotonVis)) return;
            const GpuAreaLight light = scene.lights[lid];
            if (light.area <= 1e-10f) return;

            Vec2f uTri = uPos;
            float texPdf = 1.0f;
            if (light.distId >= 0 && scene.lightAliasEntries != nullptr &&
                scene.lightAliasDescs != nullptr) {
                uTri = SampleAliasTable2D(scene.lightAliasEntries,
                                          scene.lightAliasDescs[light.distId], uPos, &texPdf);
            }
            Vec2f bary = SampleUniformTriangle(uTri);
            float b0 = bary.x;
            float b1 = bary.y;
            float b2 = 1.0f - b0 - b1;
            Point3f lp = b0 * light.v0 + b1 * light.v1 + b2 * light.v2;
            Vec3f pErr = Gamma(7) * (Vec3f(Abs(b0 * light.v0)) + Vec3f(Abs(b1 * light.v1)) +
                                     Vec3f(Abs(b2 * light.v2)));

            Normal3f nEmit = (LengthSquared(light.normal) > 1e-12f) ? Normalize(light.normal)
                                                                    : Normal3f(0.0f, -1.0f, 0.0f);
            float sideScale = 1.0f;
            if (light.IsDoubleSided()) {
                sideScale = 2.0f;
                if (SppmRand01(rng) < 0.5f) nEmit = -nEmit;
            }
            Frame f = Frame::FromZ(nEmit);
            Vec3f localDir = SampleCosineHemisphere(uDir);
            dir = Normalize(f.ToWorld(localDir));
            orig = OffsetRayOrigin(lp, pErr, nEmit, dir);

            if (light.emissiveTexId >= 0 &&
                static_cast<uint32_t>(light.emissiveTexId) < scene.textureCount) {
                Vec2f uv = b0 * light.uv0 + b1 * light.uv1 + b2 * light.uv2;
                float4 tc = SampleTexDev(scene, light.emissiveTexId, uv.x, uv.y);
                texScale = Vec3f(tc.x, tc.y, tc.z);
            }
            baseColor = light.radiance;
            spdId = light.spdId;
            fluxGeomScale = (sideScale * kPi * light.area) / (pmf * fmaxf(1e-8f, texPdf));
        } else if (leaf.isLeaf == 2u) {
            uint32_t pIdx = leaf.leftOrLight;
            if (scene.punctualLights == nullptr || pIdx >= scene.punctualLightCount) return;
            if (!IsPunctualLightVisible(scene.passRes, pIdx, kSppmPhotonVis)) return;
            const GpuPunctualLight pl = scene.punctualLights[pIdx];
            auto pType = static_cast<PunctualLightType>(pl.type);
            baseColor = pl.colorIntensity;
            spdId = pl.spdId;

            if (pType == PunctualLightType::kPoint) {
                float dirPdf = kInv4Pi;
                if (pl.profileDistId >= 0 && scene.lightAliasEntries != nullptr &&
                    scene.lightAliasDescs != nullptr) {
                    dir = SampleIESDirection(pl, scene.lightAliasEntries, scene.lightAliasDescs,
                                             uDir, &dirPdf);
                } else {
                    dir = SampleUniformSphere(uDir);
                }
                orig = pl.position;
                texScale = EvalPhotometricProfile(pl, dir, scene.textures, scene.textureCount);
                fluxGeomScale = 1.0f / (pmf * fmaxf(1e-8f, dirPdf));
            } else if (pType == PunctualLightType::kSpot) {
                Frame f = BuildPunctualLightFrame(pl);
                float cosO = Clamp(pl.cosOuter, -0.9999f, 0.9999f);
                if ((pl.flags & kPunctualFlagGobo) != 0u) {
                    float cosC = Clamp(pl.cosOuter, 0.01f, 0.9999f);
                    float tanO = sqrtf(fmaxf(1e-6f, 1.0f - cosC * cosC)) / cosC;
                    float aspect = (pl.goboAspect > 1e-4f) ? pl.goboAspect : 1.0f;
                    float a = aspect * tanO;
                    float b = tanO;
                    cosO = Clamp(1.0f / sqrtf(1.0f + a * a + b * b) - 1e-3f, -0.9999f, 0.9999f);
                }
                float cosTheta = Lerp(uDir.x, cosO, 1.0f);
                float sinTheta = sqrtf(fmaxf(0.0f, 1.0f - cosTheta * cosTheta));
                float phi = 2.0f * kPi * uDir.y;
                Vec3f localD(sinTheta * cosf(phi), sinTheta * sinf(phi), cosTheta);
                dir = Normalize(f.ToWorld(localD));
                orig = pl.position;
                float dirPdf = 1.0f / (2.0f * kPi * fmaxf(1e-6f, 1.0f - cosO));
                float falloff = EvalSpotConeFalloff(pl, dir);
                Vec3f prof = EvalPhotometricProfile(pl, dir, scene.textures, scene.textureCount);
                texScale = prof * falloff;
                fluxGeomScale = 1.0f / (pmf * fmaxf(1e-8f, dirPdf));
            } else if (pType == PunctualLightType::kSphere) {
                float r = pl.radius;
                if (r <= 1e-5f) return;
                Normal3f nEmit = Normal3f(SampleUniformSphere(uPos));
                Frame f = Frame::FromZ(nEmit);
                dir = Normalize(f.ToWorld(SampleCosineHemisphere(uDir)));
                orig = pl.position + Vec3f(nEmit) * (r * (1.0f + 1e-4f));
                if (pl.ProfileTexId() >= 0) {
                    texScale = EvalPhotometricProfile(pl, dir, scene.textures, scene.textureCount);
                }
                fluxGeomScale = (4.0f * kPi * kPi * r * r) / pmf;
            } else if (pType == PunctualLightType::kDisk) {
                float r = pl.radius;
                if (r <= 1e-5f) return;
                Normal3f nEmit = (LengthSquared(pl.direction) > 1e-12f)
                                     ? Normal3f(Normalize(pl.direction))
                                     : Normal3f(0.0f, -1.0f, 0.0f);
                float sideScale = 1.0f;
                if ((pl.flags & kPunctualFlagDoubleSided) != 0u) {
                    sideScale = 2.0f;
                    if (SppmRand01(rng) < 0.5f) nEmit = -nEmit;
                }
                Frame f = Frame::FromZ(nEmit);
                Vec2f diskP = SampleConcentricDisk(uPos) * r;
                Point3f lp = pl.position + f.x * diskP.x + f.y * diskP.y;
                dir = Normalize(f.ToWorld(SampleCosineHemisphere(uDir)));
                orig = lp + Vec3f(nEmit) * fmaxf(1e-4f, r * 1e-4f);
                if (pl.ProfileTexId() >= 0) {
                    texScale = EvalPhotometricProfile(pl, dir, scene.textures, scene.textureCount);
                }
                fluxGeomScale = (sideScale * kPi * kPi * r * r) / pmf;
            } else if (pType == PunctualLightType::kQuad) {
                float area = Length(Cross(pl.edgeU, pl.edgeV));
                if (area <= 1e-10f) return;
                Normal3f nEmit = QuadLightNormal(pl);
                float sideScale = 1.0f;
                if ((pl.flags & kPunctualFlagDoubleSided) != 0u) {
                    sideScale = 2.0f;
                    if (SppmRand01(rng) < 0.5f) nEmit = -nEmit;
                }
                Point3f lp = pl.position + uPos.x * pl.edgeU + uPos.y * pl.edgeV;
                Frame f = Frame::FromZ(nEmit);
                dir = Normalize(f.ToWorld(SampleCosineHemisphere(uDir)));
                orig = lp + Vec3f(nEmit) * fmaxf(1e-4f, sqrtf(area) * 1e-4f);
                if (pl.ProfileTexId() >= 0) {
                    texScale = EvalQuadProfileTex(pl, lp, scene.textures, scene.textureCount);
                }
                fluxGeomScale = (sideScale * kPi * area) / pmf;
            } else {
                return;
            }
        }
    } else if (hasDir && uCat < (pBvh + pDir)) {
        float uD = Clamp((uCat - pBvh) / fmaxf(pDir, 1e-6f), 0.0f, 0.999999f);
        uint32_t slot = SampleDirectionalIndex(scene.directionalCdf, scene.directionalCount, uD);
        uint32_t pIdx = scene.directionalIndices[slot];
        float pmf = pDir * scene.directionalPmf[slot];
        if (pmf <= 1e-12f || pIdx >= scene.punctualLightCount || scene.punctualLights == nullptr) {
            return;
        }
        if (!IsPunctualLightVisible(scene.passRes, pIdx, kSppmPhotonVis)) return;
        const GpuPunctualLight pl = scene.punctualLights[pIdx];
        dir = Normalize(pl.direction);
        Frame f = Frame::FromZ(dir);
        Vec2f diskP = SampleConcentricDisk(uPos) * worldRadius;
        orig = worldCenter - dir * worldRadius + f.x * diskP.x + f.y * diskP.y;
        baseColor = pl.colorIntensity;
        spdId = pl.spdId;
        fluxGeomScale = (kPi * worldRadius * worldRadius) / pmf;
    } else if (hasSun && uCat < (pBvh + pDir + pSun)) {
        if (!IsInfiniteLightVisible(scene.passRes, 0u, kSppmPhotonVis)) return;
        float sunPdf = 0.0f;
        const GpuSunDisk disk = *scene.sunDisk;
        Vec3f wiToSun = SampleSunDisk(disk, uDir, &sunPdf);
        float totalPdf = pSun * sunPdf;
        if (totalPdf <= 1e-10f) return;
        dir = -wiToSun;
        Frame f = Frame::FromZ(dir);
        Vec2f diskP = SampleConcentricDisk(uPos) * worldRadius;
        orig = worldCenter - dir * worldRadius + f.x * diskP.x + f.y * diskP.y;
        baseColor = EvalSunDiskRadiance(disk, wiToSun);
        fluxGeomScale = (kPi * worldRadius * worldRadius) / totalPdf;
    } else if (hasEnv) {
        float uE = Clamp((uCat - (pBvh + pDir + pSun)) / fmaxf(pEnv, 1e-6f), 0.0f, 0.999999f);
        Vec3f wiToEnv(0.0f);
        Vec3f envRad(0.0f);
        float envPdf = 0.0f;
        if (!SampleInfiniteLightsList(scene.infiniteLights, scene.infiniteLightCount, uE, uDir,
                                      &wiToEnv, &envRad, &envPdf)) {
            return;
        }
        if (scene.passRes != nullptr && (scene.passRes->passFlags & kPassFlagHasLightVis) != 0u) {
            Vec3f visRad(0.0f);
            for (uint32_t k = 0u; k < scene.infiniteLightCount; ++k) {
                if (IsInfiniteLightVisible(scene.passRes, k, kSppmPhotonVis)) {
                    visRad += EvalSingleInfiniteLight(scene.infiniteLights[k], wiToEnv);
                }
            }
            envRad = visRad;
            if (MaxComponent(envRad) <= 0.0f) return;
        }
        float totalPdf = pEnv * envPdf;
        if (totalPdf <= 1e-10f) return;
        dir = -wiToEnv;
        Frame f = Frame::FromZ(dir);
        Vec2f diskP = SampleConcentricDisk(uPos) * worldRadius;
        orig = worldCenter - dir * worldRadius + f.x * diskP.x + f.y * diskP.y;
        baseColor = envRad;
        fluxGeomScale = (kPi * worldRadius * worldRadius) / totalPdf;
    } else {
        return;
    }

    if (fluxGeomScale <= 0.0f || !isfinite(fluxGeomScale)) return;

    Vec3f flux(0.0f);
    if (enableSpectral) {
        float leLam = EvalRgbOrSpdSingleDev(scene, baseColor, spdId, heroLambda);
        float texLam = (texScale.x == 1.0f && texScale.y == 1.0f && texScale.z == 1.0f)
                           ? 1.0f
                           : EvalRgbOrSpdSingleDev(scene, texScale, -1, heroLambda);
        float fluxScalar = leLam * texLam * fluxGeomScale * invLambdaPdfSpan;
        if (!isfinite(fluxScalar) || fluxScalar <= 0.0f) return;
        flux = Vec3f(fluxScalar, 0.0f, 0.0f);
    } else {
        flux = baseColor * texScale * fluxGeomScale;
        if (!IsFinite(flux) || MaxComponent(flux) <= 0.0f) return;
    }

    PushSppmPhotonDev(photonsOut, orig, dir, flux, rayTime, heroLambda, photonIdx);
}

} // namespace

__global__ __launch_bounds__(256, 4) void InitSppmPixelStateKernel(SppmPixelStateBuffer::View state,
                                                                   uint32_t pixelCount,
                                                                   float initRadius) {
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= pixelCount || pix >= state.capacity) return;
    state.radius[pix] = initRadius;
    state.N[pix] = 0.0f;
    state.tauR[pix] = 0.0f;
    state.tauG[pix] = 0.0f;
    state.tauB[pix] = 0.0f;
    state.phiR[pix] = 0.0f;
    state.phiG[pix] = 0.0f;
    state.phiB[pix] = 0.0f;
    state.M[pix] = 0u;
    state.directR[pix] = 0.0f;
    state.directG[pix] = 0.0f;
    state.directB[pix] = 0.0f;
}

__global__
__launch_bounds__(128, 6) void PrepareSppmIterationKernel(SppmVisiblePointBuffer::View vp,
                                                          SppmPixelStateBuffer::View state,
                                                          RenderTile tile, uint32_t frameWidth) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;
    uint32_t pix = (tile.y + ly) * frameWidth + (tile.x + lx);
    if (pix >= vp.capacity || pix >= state.capacity) return;
    vp.valid[pix] = 0u;
    state.phiR[pix] = 0.0f;
    state.phiG[pix] = 0.0f;
    state.phiB[pix] = 0.0f;
    state.M[pix] = 0u;
}

template <bool kSpectral>
__global__ __launch_bounds__(128, 2) void EvalSppmStandardEyePassKernel(
    DeviceSceneView scene, ClosureQueue::View q, uint32_t depth, uint32_t iterIdx, int maxDepth,
    float glossyThreshold, RayQueue::View nextRays, ShadowRayQueue::View shadowQ,
    FilmBuffer::View eyeFilm, SppmVisiblePointBuffer::View vp) {
    if (q.count == nullptr || q.closureVecs == nullptr) return;
    uint32_t rawCount = q.count[kClosureCounterTotal];
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint4 h0 = LoadClosureHeader0(q, i);
        uint4 h7 = LoadClosureHeader7(q, i);
        uint32_t cFlags = h0.x;
        uint8_t cLobeCount = UnpackClosureLobeCount(h7);
        uint32_t hitFlags = q.hitFlags[i];
        uint32_t pix = q.pixelIdx[i];
        bool isPrimaryAov = (hitFlags & kClosureHitFlagPrimaryAov) != 0u;
        bool isInterface = ClosureIsInterfaceSoADev(q, i, cFlags, cLobeCount);

        if (isPrimaryAov) {
            if ((cFlags & (kClosureFlagHoldout | kClosureFlagShadowCatcher)) != 0u) continue;
            if ((hitFlags & kClosureHitFlagDeferredAlpha) != 0u && !isInterface) {
                AddFilmPrimaryAlpha(eyeFilm, pix, 1.0f);
            }
        }

        if (isInterface) {
            HandleClosureInterfaceSoADev(&scene, &q, &nextRays, i, h0.y, depth, maxDepth);
            continue;
        }

        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctNormal(q.ngOct[i]);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
        float betaW = kSpectral ? ((q.betaW != nullptr) ? q.betaW[i] : 0.0f) : 0.0f;
        float heroLambda = kSpectral ? ((q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f) : 0.0f;
        uint32_t depthState =
            (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
        uint32_t surfDepth = UnpackSurfaceDepth(depthState);

        if ((cFlags & kClosureFlagUnlit) != 0u) {
            if (isPrimaryAov) {
                uint4 h6 = LoadClosureHeader6(q, i);
                AccumulatePrimaryMaterialAov(eyeFilm, pix, UnpackVec3FromUint4(h7), ns, wo,
                                             __uint_as_float(h6.z), __uint_as_float(h6.w));
            }
            Vec3f emitCol = UnpackVec3FromUint4(LoadClosureHeader8(q, i));
            EmitEvaluatedColorRadiance(scene, emitCol, beta, betaW, heroLambda, surfDepth, pix,
                                       eyeFilm);
            continue;
        }

        if ((hitFlags & kClosureHitFlagFromAreaLight) == 0u) {
            Vec3f emitCol = UnpackVec3FromUint4(LoadClosureHeader8(q, i));
            if (Luminance(emitCol) > 0.0f) {
                EmitEvaluatedColorRadiance(scene, emitCol, beta, betaW, heroLambda, surfDepth, pix,
                                           eyeFilm);
            }
        }

        if (isPrimaryAov) {
            uint4 h6 = LoadClosureHeader6(q, i);
            AccumulatePrimaryMaterialAov(eyeFilm, pix, UnpackVec3FromUint4(h7), ns, wo,
                                         __uint_as_float(h6.z), __uint_as_float(h6.w));
        }

        MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
        uint32_t etaIMatId = kAirMediumEntry;
        uint32_t etaTMatId = kAirMediumEntry;
        uint8_t glassIdx = 0xFFu;
        bool enteringGlass = true;
        if ((cFlags & kClosureFlagHasTransmission) != 0u) {
            if (!ResolveClosureDielectricInterfaceSoADev<kSpectral>(
                    &scene, &q, &nextRays, i, cFlags, h0.y, cLobeCount, depth, maxDepth, &ns,
                    &enteringGlass, &glassIdx, &etaIMatId, &etaTMatId)) {
                continue;
            }
        }
        bool hasGlass = (glassIdx != 0xFFu);
        if (!hasGlass) {
            etaIMatId = LoadTopDielectricMatIdRef(medRef, scene.materials);
            if ((cFlags & kClosureFlagSingleSided) != 0u &&
                (cFlags & kClosureFlagHasTransmission) == 0u && Dot(ng, wo) < 0.0f) {
                continue;
            }
            if (Dot(ng, wo) < 0.0f) ng = -ng;
            if (Dot(ns, wo) < 0.0f) ns = -ns;
        }

        bool hasTanAniso = false;
        ClosureRoughnessSplit split{};
        PartitionSppmStandardClosureFromSoADev(&q, i, hitFlags, ns, wo, glossyThreshold,
                                               &hasTanAniso, &split);

        bool canBounce = (static_cast<int>(surfDepth) + 1 < maxDepth);
        float pSharpEff = canBounce ? split.pSharp : 0.0f;

        QmcBounceDims qmc = QmcBounce(depth);
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey =
            ComputeSampleKey(pix, eyeFilm.activeWidth, iterIdx, eyeFilm.samplerCfg);

        if ((split.hasNonDeltaRough || split.hasNonDeltaSharp) && SceneHasAnyLight(scene)) {
            Vec2f uLightPos = SampleQmc2D(sampleKey, qmc.LightPos(), seed, eyeFilm.samplerCfg);
            float uLightPick = SampleQmc1D(sampleKey, qmc.LightPick(), seed, eyeFilm.samplerCfg);
            bool twoSidedCull = (cFlags & kClosureFlagHasTransmission) == 0u;
            Normal3f nRef = hasGlass ? FaceForward(ns, wo) : ns;
            uint8_t neeVisMask = ClosureNeeVisMaskFromFlags(cFlags);
            uint32_t neeObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
            float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;

            UnifiedNeeSample nee = SampleUnifiedLightNEE(scene, p, errDist, ng, nRef, twoSidedCull,
                                                         uLightPick, uLightPos, kSpectral, rayTime,
                                                         heroLambda, neeVisMask, neeObjId);
            if (nee.valid && nee.pdf > 1e-10f) {
                float cosSurf = fabsf(Dot(ns, nee.wi));
                if (cosSurf > 0.0f) {
                    Frame frame = hasTanAniso
                                      ? Frame::FromZAndTangent(ns, DecodeOctUnit(q.dpduOct[i]))
                                      : Frame::FromZ(ns);
                    Vec3f woLocal = frame.ToLocal(wo);
                    Vec3f wiLocal = frame.ToLocal(nee.wi);
                    float stTerm = (twoSidedCull && Dot(ns, nee.wi) > 0.0f)
                                       ? ShadowTerminatorTerm(ng, ns, nee.wi)
                                       : 1.0f;
                    float4 fEff4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    EvalSppmStandardNeeFromSoADev<kSpectral>(
                        &scene, &q, i, split, pSharpEff, woLocal, wiLocal, nee.isDelta, nee.pdf,
                        heroLambda, etaIMatId, etaTMatId, &fEff4);

                    if constexpr (kSpectral) {
                        if (MaxComponent4(fEff4) > 0.0f) {
                            float4 rad4 =
                                ResolveNeeRadiance4(scene, nee.radiance, nee.radianceW, nee.spdId,
                                                    nee.hasTexScale, heroLambda);
                            float4 ld4 = Scale4(Mul4(Mul4(MakeBeta4(beta, betaW), fEff4), rad4),
                                                cosSurf * stTerm / nee.pdf);
                            if (IsFinite4(ld4) && MeanActive4(ld4, heroLambda) > 0.0f) {
                                PushShadowRay(shadowQ, Ray(nee.shadowOrig, nee.wi, nee.tMax),
                                              BetaVec3(ld4), pix | kShadowFlagDirect, rayTime,
                                              heroLambda, ld4.w, medRef, 0u, scene.passRes,
                                              scene.infiniteLightCount, nee.packedShadowLight);
                            }
                        }
                    } else {
                        Vec3f fEff(fEff4.x, fEff4.y, fEff4.z);
                        if (Luminance(fEff) > 0.0f) {
                            Vec3f ld = beta * fEff * nee.radiance * (cosSurf * stTerm / nee.pdf);
                            if (IsFinite(ld) && Luminance(ld) > 0.0f) {
                                PushShadowRay(shadowQ, Ray(nee.shadowOrig, nee.wi, nee.tMax), ld,
                                              pix | kShadowFlagDirect, rayTime, 0.0f, 0.0f, medRef,
                                              0u, scene.passRes, scene.infiniteLightCount,
                                              nee.packedShadowLight);
                            }
                        }
                    }
                }
            }
        }

        bool takeSharp =
            (pSharpEff >= 1.0f)
                ? true
                : ((pSharpEff <= 0.0f) ? false
                                       : (SampleQmc1D(sampleKey, qmc.SppmLobeSplit(), seed,
                                                      eyeFilm.samplerCfg) < pSharpEff));
        if (takeSharp) {
            Vec2f uBsdf = SampleQmc2D(sampleKey, qmc.Bsdf(), seed, eyeFilm.samplerCfg);
            float uChoice = SampleQmc1D(sampleKey, qmc.Choice(), HashCombine(seed, 0x27D4EB2Du),
                                        eyeFilm.samplerCfg);
            SampleSppmStandardSharpBounceFromSoADev<kSpectral>(
                &scene, &q, &nextRays, i, split, pSharpEff, hasTanAniso, enteringGlass, etaIMatId,
                etaTMatId, ng, ns, uBsdf, uChoice, depthState);
        } else {
            StoreSppmStandardVpFromSoADev<kSpectral>(&q, &vp, i, split, pSharpEff, ng, ns);
        }
    }
}

template <bool kSpectral>
__global__ __launch_bounds__(128, 2) void EvalSppmSpecialHairSssEyePassKernel(
    DeviceSceneView scene, ClosureQueues::View queues, uint32_t depth, uint32_t iterIdx,
    int maxDepth, RayQueue::View nextRays, ShadowRayQueue::View shadowQ, FilmBuffer::View eyeFilm,
    SppmVisiblePointBuffer::View vp) {
    const ClosureQueue::View& q = queues.special;
    if (q.count == nullptr || q.closureVecs == nullptr) return;
    uint32_t rawCount = q.count[kClosureCounterTotal];
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint4 h0 = LoadClosureHeader0(q, i);
        uint32_t cFlags = h0.x;
        bool isHair = (cFlags & kClosureFlagHair) != 0u;
        bool isSss = (cFlags & kClosureFlagSubsurface) != 0u;
        if (!isHair && !isSss) continue;

        uint4 h7 = LoadClosureHeader7(q, i);
        uint8_t cLobeCount = UnpackClosureLobeCount(h7);
        uint32_t hitFlags = q.hitFlags[i];
        uint32_t pix = q.pixelIdx[i];
        bool isPrimaryAov = (hitFlags & kClosureHitFlagPrimaryAov) != 0u;

        if (isPrimaryAov) {
            if ((cFlags & (kClosureFlagHoldout | kClosureFlagShadowCatcher)) != 0u) continue;
            if ((hitFlags & kClosureHitFlagDeferredAlpha) != 0u &&
                !ClosureIsInterfaceSoADev(q, i, cFlags, cLobeCount)) {
                AddFilmPrimaryAlpha(eyeFilm, pix, 1.0f);
            }
        }

        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctNormal(q.ngOct[i]);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
        float betaW = kSpectral ? ((q.betaW != nullptr) ? q.betaW[i] : 0.0f) : 0.0f;
        float heroLambda = kSpectral ? ((q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f) : 0.0f;
        uint32_t depthState =
            (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
        uint32_t surfDepth = UnpackSurfaceDepth(depthState);

        if ((cFlags & kClosureFlagUnlit) != 0u) {
            if (isPrimaryAov) {
                uint4 h6 = LoadClosureHeader6(q, i);
                AccumulatePrimaryMaterialAov(eyeFilm, pix, UnpackVec3FromUint4(h7), ns, wo,
                                             __uint_as_float(h6.z), __uint_as_float(h6.w));
            }
            Vec3f emitCol = UnpackVec3FromUint4(LoadClosureHeader8(q, i));
            EmitEvaluatedColorRadiance(scene, emitCol, beta, betaW, heroLambda, surfDepth, pix,
                                       eyeFilm);
            continue;
        }
        if ((hitFlags & kClosureHitFlagFromAreaLight) == 0u) {
            Vec3f emitCol = UnpackVec3FromUint4(LoadClosureHeader8(q, i));
            if (Luminance(emitCol) > 0.0f) {
                EmitEvaluatedColorRadiance(scene, emitCol, beta, betaW, heroLambda, surfDepth, pix,
                                           eyeFilm);
            }
        }

        if ((cFlags & kClosureFlagSingleSided) != 0u &&
            (cFlags & kClosureFlagHasTransmission) == 0u && !isSss && Dot(ng, wo) < 0.0f) {
            continue;
        }
        if (Dot(ng, wo) < 0.0f) ng = -ng;
        if (Dot(ns, wo) < 0.0f) ns = -ns;

        if (isPrimaryAov) {
            uint4 h6 = LoadClosureHeader6(q, i);
            AccumulatePrimaryMaterialAov(eyeFilm, pix, UnpackVec3FromUint4(h7), ns, wo,
                                         __uint_as_float(h6.z), __uint_as_float(h6.w));
        }

        if (cLobeCount == 0u) continue;

        if (isSss) {
            HandleSppmSssVpFromSoADev<kSpectral>(&scene, &q, &shadowQ, &vp, i, cFlags, h0.y, ng, ns,
                                                 depth, iterIdx, eyeFilm.activeWidth,
                                                 eyeFilm.samplerCfg);
            continue;
        }

        bool canBounce = (static_cast<int>(surfDepth) + 1 < maxDepth);
        QmcBounceDims qmc = QmcBounce(depth);
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey =
            ComputeSampleKey(pix, eyeFilm.activeWidth, iterIdx, eyeFilm.samplerCfg);
        uint32_t hairSeed = HashCombine(seed, iterIdx * 0x9E3779B9u + 0x517CC1B7u);

        if (SceneHasAnyLight(scene)) {
            Vec2f uLightPos = SampleQmc2D(sampleKey, qmc.LightPos(), seed, eyeFilm.samplerCfg);
            float uLightPick = SampleQmc1D(sampleKey, qmc.LightPick(), seed, eyeFilm.samplerCfg);
            bool twoSidedCull = (cFlags & kClosureFlagHasTransmission) == 0u;
            uint8_t neeVisMask = ClosureNeeVisMaskFromFlags(cFlags);
            uint32_t neeObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
            float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
            UnifiedNeeSample nee = SampleUnifiedLightNEE(scene, p, errDist, ng, ns, twoSidedCull,
                                                         uLightPick, uLightPos, kSpectral, rayTime,
                                                         heroLambda, neeVisMask, neeObjId);
            if (nee.valid && nee.pdf > 1e-10f) {
                float cosSurf = fabsf(Dot(ns, nee.wi));
                if (cosSurf > 0.0f) {
                    bool hasTan = (hitFlags & kClosureHitFlagHasTangent) != 0u;
                    Frame frame = hasTan ? Frame::FromZAndTangent(ns, DecodeOctUnit(q.dpduOct[i]))
                                         : Frame::FromZ(ns);
                    Vec3f woLocal = frame.ToLocal(wo);
                    Vec3f wiLocal = frame.ToLocal(nee.wi);
                    float4 fVal = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float bsdfPdf = 0.0f;
                    EvalSppmHairNeeFromSoADev<kSpectral>(&scene, &queues, i, woLocal, wiLocal,
                                                         heroLambda, hairSeed, &fVal, &bsdfPdf);
                    float misW =
                        (canBounce && !nee.isDelta)
                            ? ((bsdfPdf > 1e-6f) ? PowerHeuristic(1, nee.pdf, 1, bsdfPdf) : 0.0f)
                            : 1.0f;
                    float stTerm = (twoSidedCull && Dot(ns, nee.wi) > 0.0f)
                                       ? ShadowTerminatorTerm(ng, ns, nee.wi)
                                       : 1.0f;
                    MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
                    if constexpr (kSpectral) {
                        if (misW > 0.0f && MaxComponent4(fVal) > 0.0f) {
                            float4 rad4 =
                                ResolveNeeRadiance4(scene, nee.radiance, nee.radianceW, nee.spdId,
                                                    nee.hasTexScale, heroLambda);
                            float4 ld4 = Scale4(Mul4(Mul4(MakeBeta4(beta, betaW), fVal), rad4),
                                                cosSurf * stTerm * misW / nee.pdf);
                            if (IsFinite4(ld4) && MeanActive4(ld4, heroLambda) > 0.0f) {
                                PushShadowRay(shadowQ, Ray(nee.shadowOrig, nee.wi, nee.tMax),
                                              BetaVec3(ld4), pix | kShadowFlagDirect, rayTime,
                                              heroLambda, ld4.w, medRef, 0u, scene.passRes,
                                              scene.infiniteLightCount, nee.packedShadowLight);
                            }
                        }
                    } else {
                        Vec3f fRgb(fVal.x, fVal.y, fVal.z);
                        if (misW > 0.0f && Luminance(fRgb) > 0.0f) {
                            Vec3f ld =
                                beta * fRgb * nee.radiance * (cosSurf * stTerm * misW / nee.pdf);
                            if (IsFinite(ld) && Luminance(ld) > 0.0f) {
                                PushShadowRay(shadowQ, Ray(nee.shadowOrig, nee.wi, nee.tMax), ld,
                                              pix | kShadowFlagDirect, rayTime, 0.0f, 0.0f, medRef,
                                              0u, scene.passRes, scene.infiniteLightCount,
                                              nee.packedShadowLight);
                            }
                        }
                    }
                }
            }
        }

        if (canBounce) {
            Vec2f uBsdf = SampleQmc2D(sampleKey, qmc.Bsdf(), seed, eyeFilm.samplerCfg);
            float uChoice = SampleQmc1D(sampleKey, qmc.Choice(), HashCombine(seed, 0x27D4EB2Du),
                                        eyeFilm.samplerCfg);
            SampleSppmHairBounceFromSoADev<kSpectral>(&scene, &queues, &nextRays, i, cFlags, ng, ns,
                                                      depthState, uBsdf, uChoice, hairSeed);
        }
    }
}

__global__ __launch_bounds__(128, 4) void EmitSppmLayeredAovAndUnlitKernel(
    DeviceSceneView scene, ClosureQueues::View queues, uint32_t depth, FilmBuffer::View eyeFilm) {
    const ClosureQueue::View& q = queues.special;
    if (q.count == nullptr || q.closureVecs == nullptr) return;
    uint32_t rawCount = q.count[kClosureCounterTotal];
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint4 h0 = LoadClosureHeader0(q, i);
        uint32_t cFlags = h0.x;
        if ((cFlags & kClosureFlagLayered) == 0u) continue;

        uint4 h7 = LoadClosureHeader7(q, i);
        uint8_t cLobeCount = UnpackClosureLobeCount(h7);
        uint32_t hitFlags = q.hitFlags[i];
        uint32_t pix = q.pixelIdx[i];
        bool isPrimaryAov = (hitFlags & kClosureHitFlagPrimaryAov) != 0u;

        if (isPrimaryAov) {
            if ((cFlags & (kClosureFlagHoldout | kClosureFlagShadowCatcher)) != 0u) continue;
            if ((hitFlags & kClosureHitFlagDeferredAlpha) != 0u &&
                !ClosureIsInterfaceSoADev(q, i, cFlags, cLobeCount)) {
                AddFilmPrimaryAlpha(eyeFilm, pix, 1.0f);
            }
        }

        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctNormal(q.ngOct[i]);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
        float betaW = (q.betaW != nullptr) ? q.betaW[i] : 0.0f;
        float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;
        uint32_t depthState =
            (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
        uint32_t surfDepth = UnpackSurfaceDepth(depthState);

        if ((cFlags & kClosureFlagUnlit) != 0u) {
            if (isPrimaryAov) {
                uint4 h6 = LoadClosureHeader6(q, i);
                AccumulatePrimaryMaterialAov(eyeFilm, pix, UnpackVec3FromUint4(h7), ns, wo,
                                             __uint_as_float(h6.z), __uint_as_float(h6.w));
            }
            Vec3f emitCol = UnpackVec3FromUint4(LoadClosureHeader8(q, i));
            EmitEvaluatedColorRadiance(scene, emitCol, beta, betaW, heroLambda, surfDepth, pix,
                                       eyeFilm);
            continue;
        }
        if ((hitFlags & kClosureHitFlagFromAreaLight) == 0u) {
            Vec3f emitCol = UnpackVec3FromUint4(LoadClosureHeader8(q, i));
            if (Luminance(emitCol) > 0.0f) {
                EmitEvaluatedColorRadiance(scene, emitCol, beta, betaW, heroLambda, surfDepth, pix,
                                           eyeFilm);
            }
        }

        bool layeredTransGlass =
            (queues.layeredBotMat != nullptr) &&
            (static_cast<MaterialType>(queues.layeredBotMat[i].type) == MaterialType::kGlass);
        if (!layeredTransGlass) {
            if ((cFlags & kClosureFlagSingleSided) != 0u &&
                (cFlags & kClosureFlagHasTransmission) == 0u && Dot(ng, wo) < 0.0f) {
                continue;
            }
            if (Dot(ns, wo) < 0.0f) ns = -ns;
        } else if (Dot(ng, ns) < 0.0f) {
            ns = -ns;
        }

        if (isPrimaryAov) {
            uint4 h6 = LoadClosureHeader6(q, i);
            AccumulatePrimaryMaterialAov(eyeFilm, pix, UnpackVec3FromUint4(h7), ns, wo,
                                         __uint_as_float(h6.z), __uint_as_float(h6.w));
        }
    }
}

template <bool kSpectral>
__global__ __launch_bounds__(128, 2) void EvalSppmLayeredNeeKernel(
    DeviceSceneView scene, ClosureQueues::View queues, uint32_t depth, uint32_t iterIdx,
    int maxDepth, ShadowRayQueue::View shadowQ, uint32_t activeWidth, uint32_t samplerCfg) {
    const ClosureQueue::View& q = queues.special;
    if (q.count == nullptr || q.closureVecs == nullptr) return;
    uint32_t rawCount = q.count[kClosureCounterTotal];
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint4 h0 = LoadClosureHeader0(q, i);
        uint32_t cFlags = h0.x;
        if ((cFlags & kClosureFlagLayered) == 0u) continue;

        uint32_t hitFlags = q.hitFlags[i];
        if ((hitFlags & kClosureHitFlagPrimaryAov) != 0u &&
            (cFlags & (kClosureFlagHoldout | kClosureFlagShadowCatcher)) != 0u) {
            continue;
        }
        uint8_t cLobeCount = UnpackClosureLobeCount(LoadClosureHeader7(q, i));
        if ((cFlags & kClosureFlagUnlit) != 0u || cLobeCount == 0u) continue;
        if constexpr (!kSpectral) {
            if (queues.layeredBotMat != nullptr &&
                static_cast<MaterialType>(queues.layeredBotMat[i].type) == MaterialType::kLayered) {
                continue;
            }
        }

        uint32_t pix = q.pixelIdx[i];
        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctNormal(q.ngOct[i]);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);

        bool layeredTransGlass =
            (queues.layeredBotMat != nullptr) &&
            (static_cast<MaterialType>(queues.layeredBotMat[i].type) == MaterialType::kGlass);
        if (!layeredTransGlass) {
            if ((cFlags & kClosureFlagSingleSided) != 0u &&
                (cFlags & kClosureFlagHasTransmission) == 0u && Dot(ng, wo) < 0.0f) {
                continue;
            }
            if (Dot(ng, wo) < 0.0f) ng = -ng;
            if (Dot(ns, wo) < 0.0f) ns = -ns;
        } else if (Dot(ng, ns) < 0.0f) {
            ns = -ns;
        }

        QmcBounceDims qmc = QmcBounce(depth);
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, activeWidth, iterIdx, samplerCfg);
        float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
        float heroLambda = kSpectral ? ((q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f) : 0.0f;
        bool twoSidedCull = (cFlags & kClosureFlagHasTransmission) == 0u;
        uint8_t neeVisMask = ClosureNeeVisMaskFromFlags(cFlags);
        uint32_t neeObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;

        UnifiedNeeSample nee{};
        if (!SampleSppmSpecialNeeLightDev(scene, p, errDist, wo, ng, ns, layeredTransGlass,
                                          twoSidedCull, sampleKey, qmc, seed, samplerCfg, kSpectral,
                                          rayTime, heroLambda, &nee, neeVisMask, neeObjId)) {
            continue;
        }

        float cosSurf = fabsf(Dot(ns, nee.wi));
        if (cosSurf <= 0.0f) continue;

        float cosSt = cosSurf * ((twoSidedCull && Dot(ns, nee.wi) > 0.0f)
                                     ? ShadowTerminatorTerm(ng, ns, nee.wi)
                                     : 1.0f);
        bool hasTan = (hitFlags & kClosureHitFlagHasTangent) != 0u;
        Frame frame =
            hasTan ? Frame::FromZAndTangent(ns, DecodeOctUnit(q.dpduOct[i])) : Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);
        Vec3f wiLocal = frame.ToLocal(nee.wi);

        uint32_t layerSeed = HashCombine(seed, iterIdx * 0x9E3779B9u + 0x7F4A7C15u);
        float4 fVal = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float bsdfPdf = 0.0f;
        EvalSppmLayeredNeeInlineDev<kSpectral>(scene, queues, i, woLocal, wiLocal, heroLambda,
                                               layerSeed, &fVal, &bsdfPdf);
        PushSppmLayeredNeeShadowSoADev<kSpectral>(&scene, &q, &shadowQ, &nee, i, depth, maxDepth,
                                                  fVal, bsdfPdf, cosSt);
    }
}

__global__ __launch_bounds__(128, 2) void EvalSppmLayeredStackedNeeKernel(
    DeviceSceneView scene, ClosureQueues::View queues, uint32_t depth, uint32_t iterIdx,
    int maxDepth, ShadowRayQueue::View shadowQ, uint32_t activeWidth, uint32_t samplerCfg) {
    const ClosureQueue::View& q = queues.special;
    if (q.count == nullptr || q.closureVecs == nullptr || queues.layeredBotMat == nullptr) return;
    uint32_t rawCount = q.count[kClosureCounterTotal];
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint4 h0 = LoadClosureHeader0(q, i);
        uint32_t cFlags = h0.x;
        if ((cFlags & kClosureFlagLayered) == 0u) continue;
        uint32_t hitFlags = q.hitFlags[i];
        if ((hitFlags & kClosureHitFlagPrimaryAov) != 0u &&
            (cFlags & (kClosureFlagHoldout | kClosureFlagShadowCatcher)) != 0u) {
            continue;
        }
        uint8_t cLobeCount = UnpackClosureLobeCount(LoadClosureHeader7(q, i));
        if ((cFlags & kClosureFlagUnlit) != 0u || cLobeCount == 0u) continue;
        if (static_cast<MaterialType>(queues.layeredBotMat[i].type) != MaterialType::kLayered) {
            continue;
        }

        uint32_t pix = q.pixelIdx[i];
        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctNormal(q.ngOct[i]);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        if ((cFlags & kClosureFlagSingleSided) != 0u &&
            (cFlags & kClosureFlagHasTransmission) == 0u && Dot(ng, wo) < 0.0f) {
            continue;
        }
        if (Dot(ng, wo) < 0.0f) ng = -ng;
        if (Dot(ns, wo) < 0.0f) ns = -ns;

        QmcBounceDims qmc = QmcBounce(depth);
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, activeWidth, iterIdx, samplerCfg);
        float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
        uint32_t neeObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
        uint8_t neeVisMask = ClosureNeeVisMaskFromFlags(cFlags);

        UnifiedNeeSample nee{};
        if (!SampleSppmSpecialNeeLightDev(scene, p, errDist, wo, ng, ns, false, true, sampleKey,
                                          qmc, seed, samplerCfg, false, rayTime, 0.0f, &nee,
                                          neeVisMask, neeObjId)) {
            continue;
        }

        float cosSurf = fabsf(Dot(ns, nee.wi));
        if (cosSurf <= 0.0f) continue;

        float cosSt =
            cosSurf * ((Dot(ns, nee.wi) > 0.0f) ? ShadowTerminatorTerm(ng, ns, nee.wi) : 1.0f);
        Frame frame = Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);
        Vec3f wiLocal = frame.ToLocal(nee.wi);

        const GpuMaterial& botRef = queues.layeredBotMat[i];
        MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
        uint32_t topMedMatId = LoadTopDielectricMatIdRef(medRef, scene.materials);
        float eta1 = ResolveIncidentEtaFast(topMedMatId, scene.materials);
        GpuMaterial topMat{};
        ReconstructLayeredTopFromSoADev(q, i, &topMat, nullptr, nullptr, nullptr, nullptr, nullptr);
        GpuMaterial innerFallback{};
        const GpuMaterial* innerPtr =
            ResolveLayeredInnerBottomPtr(botRef, scene.materials, &innerFallback);
        LayeredEvalCtx lctx{
            &topMat,           &botRef,  nullptr, scene.dielectricELut,   scene.dielectricEAvgLut,
            scene.sheenLtcLut, innerPtr, eta1,    kDefaultLayeredSamples, kDefaultLayeredMaxDepth};
        uint32_t layerSeed = HashCombine(seed, iterIdx * 0x9E3779B9u + 0x7F4A7C15u);
        float4 lr = EvalLayeredLevel1(&lctx, woLocal, wiLocal, layerSeed);
        PushSppmLayeredNeeShadowSoADev<false>(&scene, &q, &shadowQ, &nee, i, depth, maxDepth,
                                              make_float4(lr.x, lr.y, lr.z, 0.0f), lr.w, cosSt);
    }
}

template <bool kSpectral>
__global__ __launch_bounds__(128, 2) void SampleSppmLayeredBounceKernel(
    DeviceSceneView scene, ClosureQueues::View queues, uint32_t depth, uint32_t iterIdx,
    int maxDepth, RayQueue::View nextRays, uint32_t activeWidth, uint32_t samplerCfg) {
    const ClosureQueue::View& q = queues.special;
    if (q.count == nullptr || q.closureVecs == nullptr) return;
    uint32_t rawCount = q.count[kClosureCounterTotal];
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint4 h0 = LoadClosureHeader0(q, i);
        uint32_t cFlags = h0.x;
        if ((cFlags & kClosureFlagLayered) == 0u) continue;

        uint32_t depthState =
            (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
        uint32_t surfDepth = UnpackSurfaceDepth(depthState);
        if (static_cast<int>(surfDepth) + 1 >= maxDepth) continue;

        uint32_t hitFlags = q.hitFlags[i];
        if ((hitFlags & kClosureHitFlagPrimaryAov) != 0u &&
            (cFlags & (kClosureFlagHoldout | kClosureFlagShadowCatcher)) != 0u) {
            continue;
        }
        uint8_t cLobeCount = UnpackClosureLobeCount(LoadClosureHeader7(q, i));
        if ((cFlags & kClosureFlagUnlit) != 0u ||
            ClosureIsInterfaceSoADev(q, i, cFlags, cLobeCount) || cLobeCount == 0u) {
            continue;
        }

        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctNormal(q.ngOct[i]);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);

        bool layeredTransGlass =
            (queues.layeredBotMat != nullptr) &&
            (static_cast<MaterialType>(queues.layeredBotMat[i].type) == MaterialType::kGlass);
        if (!layeredTransGlass) {
            if ((cFlags & kClosureFlagSingleSided) != 0u &&
                (cFlags & kClosureFlagHasTransmission) == 0u && Dot(ng, wo) < 0.0f) {
                continue;
            }
            if (Dot(ns, wo) < 0.0f) ns = -ns;
        } else if (Dot(ng, ns) < 0.0f) {
            ns = -ns;
        }

        float heroLambda = kSpectral ? ((q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f) : 0.0f;
        bool hasTan = (hitFlags & kClosureHitFlagHasTangent) != 0u;
        Frame frame =
            hasTan ? Frame::FromZAndTangent(ns, DecodeOctUnit(q.dpduOct[i])) : Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);

        uint32_t pix = q.pixelIdx[i];
        QmcBounceDims qmc = QmcBounce(depth);
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, activeWidth, iterIdx, samplerCfg);
        Vec2f uBsdf = SampleQmc2D(sampleKey, qmc.Bsdf(), seed, samplerCfg);
        float uChoice =
            SampleQmc1D(sampleKey, qmc.Choice(), HashCombine(seed, 0x27D4EB2Du), samplerCfg);
        uint32_t layerSeed = HashCombine(seed, iterIdx * 0x9E3779B9u + 0x517CC1B7u);

        ClosureSample cs{};
        float4 w4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        bool termSec = false;
        SampleSppmLayeredBounceInlineDev<kSpectral>(scene, queues, i, woLocal, uBsdf, uChoice,
                                                    heroLambda, layerSeed, &cs, &w4, &termSec);
        FinishSppmLayeredBounceSoADev<kSpectral>(&scene, &queues, &nextRays, i, depth, &cs, w4,
                                                 termSec);
    }
}

__global__ __launch_bounds__(256, 4) void ClearSppmHashGridKernel(SppmHashGridBuffer::View grid) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kSppmHashSize) {
        grid.head[i] = 0xFFFFFFFFu;
    }
    if (i == 0u) {
        *grid.nodeCount = 0u;
        uint32_t posInf = SppmFloatToOrderedUint(1e30f);
        uint32_t negInf = SppmFloatToOrderedUint(-1e30f);
        uint32_t zeroOrd = SppmFloatToOrderedUint(0.0f);
        grid.boundsAtomic[0] = posInf;
        grid.boundsAtomic[1] = posInf;
        grid.boundsAtomic[2] = posInf;
        grid.boundsAtomic[3] = negInf;
        grid.boundsAtomic[4] = negInf;
        grid.boundsAtomic[5] = negInf;
        grid.boundsAtomic[6] = zeroOrd;
    }
}

__global__ __launch_bounds__(128, 6) void ComputeSppmGridBoundsKernel(
    SppmVisiblePointBuffer::View vp, SppmPixelStateBuffer::View state,
    SppmHashGridBuffer::View grid, RenderTile tile, uint32_t frameWidth) {
    __shared__ float sMinX[128];
    __shared__ float sMinY[128];
    __shared__ float sMinZ[128];
    __shared__ float sMaxX[128];
    __shared__ float sMaxY[128];
    __shared__ float sMaxZ[128];
    __shared__ float sMaxR[128];

    uint32_t tid = threadIdx.x;
    uint32_t idx = blockIdx.x * blockDim.x + tid;
    uint32_t tilePixels = tile.w * tile.h;

    float minX = 1e30f;
    float minY = 1e30f;
    float minZ = 1e30f;
    float maxX = -1e30f;
    float maxY = -1e30f;
    float maxZ = -1e30f;
    float maxR = 0.0f;

    if (idx < tilePixels) {
        uint32_t lx = idx % tile.w;
        uint32_t ly = idx / tile.w;
        uint32_t pix = (tile.y + ly) * frameWidth + (tile.x + lx);
        if (pix < vp.capacity && pix < state.capacity && vp.valid[pix] != 0u) {
            float r = fmaxf(1e-5f, state.radius[pix]);
            float px = vp.px[pix];
            float py = vp.py[pix];
            float pz = vp.pz[pix];
            minX = px - r;
            minY = py - r;
            minZ = pz - r;
            maxX = px + r;
            maxY = py + r;
            maxZ = pz + r;
            maxR = r;
        }
    }

    sMinX[tid] = minX;
    sMinY[tid] = minY;
    sMinZ[tid] = minZ;
    sMaxX[tid] = maxX;
    sMaxY[tid] = maxY;
    sMaxZ[tid] = maxZ;
    sMaxR[tid] = maxR;
    __syncthreads();

    for (uint32_t off = 64u; off > 0u; off >>= 1u) {
        if (tid < off) {
            sMinX[tid] = fminf(sMinX[tid], sMinX[tid + off]);
            sMinY[tid] = fminf(sMinY[tid], sMinY[tid + off]);
            sMinZ[tid] = fminf(sMinZ[tid], sMinZ[tid + off]);
            sMaxX[tid] = fmaxf(sMaxX[tid], sMaxX[tid + off]);
            sMaxY[tid] = fmaxf(sMaxY[tid], sMaxY[tid + off]);
            sMaxZ[tid] = fmaxf(sMaxZ[tid], sMaxZ[tid + off]);
            sMaxR[tid] = fmaxf(sMaxR[tid], sMaxR[tid + off]);
        }
        __syncthreads();
    }

    if (tid == 0u && sMaxR[0] > 0.0f) {
        atomicMin(&grid.boundsAtomic[0], SppmFloatToOrderedUint(sMinX[0]));
        atomicMin(&grid.boundsAtomic[1], SppmFloatToOrderedUint(sMinY[0]));
        atomicMin(&grid.boundsAtomic[2], SppmFloatToOrderedUint(sMinZ[0]));
        atomicMax(&grid.boundsAtomic[3], SppmFloatToOrderedUint(sMaxX[0]));
        atomicMax(&grid.boundsAtomic[4], SppmFloatToOrderedUint(sMaxY[0]));
        atomicMax(&grid.boundsAtomic[5], SppmFloatToOrderedUint(sMaxZ[0]));
        atomicMax(&grid.boundsAtomic[6], SppmFloatToOrderedUint(sMaxR[0]));
    }
}

__global__ __launch_bounds__(1, 1) void FinalizeSppmGridParamsKernel(SppmHashGridBuffer::View grid,
                                                                     float minCellSize) {
    float maxR = SppmOrderedUintToFloat(grid.boundsAtomic[6]);
    if (maxR <= 0.0f) {
        grid.gridParams[0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        grid.gridParams[1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    float minX = SppmOrderedUintToFloat(grid.boundsAtomic[0]);
    float minY = SppmOrderedUintToFloat(grid.boundsAtomic[1]);
    float minZ = SppmOrderedUintToFloat(grid.boundsAtomic[2]);
    float maxX = SppmOrderedUintToFloat(grid.boundsAtomic[3]);
    float maxY = SppmOrderedUintToFloat(grid.boundsAtomic[4]);
    float maxZ = SppmOrderedUintToFloat(grid.boundsAtomic[5]);
    float cellSize = SppmComputeCellSize(maxR, minCellSize);
    float pad = cellSize * 0.01f;
    grid.gridParams[0] = make_float4(minX - pad, minY - pad, minZ - pad, maxR);
    grid.gridParams[1] = make_float4(maxX + pad, maxY + pad, maxZ + pad, 1.0f / cellSize);
}

__global__ __launch_bounds__(128, 6) void InsertSppmVisiblePointsKernel(
    SppmVisiblePointBuffer::View vp, SppmPixelStateBuffer::View state,
    SppmHashGridBuffer::View grid, RenderTile tile, uint32_t frameWidth) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tilePixels = tile.w * tile.h;
    if (idx >= tilePixels) return;

    uint32_t lx = idx % tile.w;
    uint32_t ly = idx / tile.w;
    uint32_t pix = (tile.y + ly) * frameWidth + (tile.x + lx);
    if (pix >= vp.capacity || pix >= state.capacity || vp.valid[pix] == 0u) return;

    float4 gp0 = grid.gridParams[0];
    float4 gp1 = grid.gridParams[1];
    float invCellSize = gp1.w;
    if (invCellSize <= 0.0f) return;

    Point3f p(vp.px[pix], vp.py[pix], vp.pz[pix]);
    float r = fmaxf(1e-5f, state.radius[pix]);
    SppmCellRange cr =
        SppmComputeVisiblePointCellRange(p, r, Point3f(gp0.x, gp0.y, gp0.z), invCellSize);

    for (int32_t iz = cr.minZ; iz <= cr.maxZ; ++iz) {
        for (int32_t iy = cr.minY; iy <= cr.maxY; ++iy) {
            for (int32_t ix = cr.minX; ix <= cr.maxX; ++ix) {
                uint32_t nodeIdx = atomicAdd(grid.nodeCount, 1u);
                if (nodeIdx >= grid.nodeCapacity) return;
                uint32_t bucket = SppmHashCell(ix, iy, iz);
                uint32_t prevHead = atomicExch(&grid.head[bucket], nodeIdx);
                grid.nodeNext[nodeIdx] = prevHead;
                grid.nodePixel[nodeIdx] = pix;
            }
        }
    }
}

__global__ __launch_bounds__(128, 3) void EmitSppmPhotonsKernel(
    DeviceSceneView scene, uint32_t photonsPerIter, uint32_t iterIdx, Point3f worldCenter,
    float worldRadius, float shutterOpen, float shutterClose, bool enableSpectral,
    SppmPhotonQueue::View photonsOut) {
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < photonsPerIter;
         idx += stride) {
        EmitSppmLightPhotonDev(scene, idx, iterIdx, worldCenter, worldRadius, shutterOpen,
                               shutterClose, enableSpectral, photonsOut);
    }
}

template <bool kTwoLevel>
__global__ __launch_bounds__(128, 3) void TraceSppmPhotonsCWBVHKernel(
    DeviceSceneView scene, SppmPhotonQueue::View photons, uint32_t bounce, uint32_t iterIdx,
    SppmPhotonHit* hitsOut, unsigned long long* totalRays, uint32_t* rayCursor,
    uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kSppmBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kSppmBlockSize];
    __shared__ uint16_t sStackTMin[kCWBVHSharedStackDepth * kSppmBlockSize];

    ForEachPersistentRay(
        photons.count, photons.capacity, totalRays, rayCursor,
        [&](uint32_t i, uint32_t globalTid, uint32_t stride) {
            Ray ray(Point3f(photons.ox[i], photons.oy[i], photons.oz[i]),
                    Vec3f(photons.dx[i], photons.dy[i], photons.dz[i]), kInfinity);
            float rayTime = (photons.rayTime != nullptr) ? photons.rayTime[i] : 0.0f;
            uint32_t photonId = photons.photonId[i];
            uint32_t alphaHash = SppmPhotonAlphaHash(photonId, iterIdx, bounce);
            AlphaTestData alphaTest{scene.triShading, scene.materials,
                                    scene.textures,   scene.textureCount,
                                    scene.instExtRes, scene.texExtRes,
                                    scene.procRes,    kTwoLevel ? nullptr : scene.passRes};

            RayHit hit{};
            if constexpr (kTwoLevel) {
                hit = IntersectTLASShared<false, false>(
                    scene.tlasNodes, scene.instances, scene.bvhNodes, scene.triGeom, ray,
                    sStackBase, sStackMask, kSppmBlockSize, gOverflowBase, gOverflowMaskTMin,
                    globalTid, stride, alphaTest, alphaHash, sStackTMin, scene.triMotion,
                    scene.motionRes, rayTime, gOverflowCount, 0u, static_cast<uint32_t>(kVisAll));
            } else {
                hit = IntersectCWBVHShared<false, false>(
                    scene.bvhNodes, scene.triGeom, ray, sStackBase, sStackMask, kSppmBlockSize,
                    gOverflowBase, gOverflowMaskTMin, globalTid, stride, alphaTest, alphaHash,
                    sStackTMin, scene.triMotion, rayTime, gOverflowCount, 0u, scene.motionRes,
                    static_cast<uint32_t>(kVisAll));
            }

            SppmPhotonHit out{};
            out.hitT = hit.hit ? hit.t : kInfinity;
            out.triIdx = hit.hit ? hit.triIdx : 0xFFFFFFFFu;
            out.instIdx = hit.hit ? hit.instIdx : 0xFFFFFFFFu;
            out.b1 = hit.u;
            out.b2 = hit.v;

            if (scene.extraPrimRes != nullptr) {
                ExtraPrimHit eh{};
                if (IntersectExtraPrimitivesBVH(Ray(ray.o, ray.d, out.hitT), rayTime,
                                                scene.extraPrimRes, &eh, kVisAll)) {
                    out.hitT = eh.t;
                    out.triIdx = UnpackExtraPrimIdx(eh.primRef);
                    out.instIdx = ExtraPrimKindToHitInst(UnpackExtraPrimKind(eh.primRef));
                    out.b1 = eh.uv.x;
                    out.b2 = eh.uv.y;
                }
            }
            hitsOut[i] = out;
        });
}

template <bool kTwoLevel, bool kSpectral>
__global__ __launch_bounds__(128, 2) void ShadeSppmPhotonsAndSplatKernel(
    DeviceSceneView scene, SppmPhotonQueue::View photonsIn, const SppmPhotonHit* hits,
    SppmVisiblePointBuffer::View vp, SppmPixelStateBuffer::View state,
    SppmHashGridBuffer::View gridBuf, uint32_t bounce, uint32_t iterIdx, int maxDepth,
    int rrStartDepth, float glossyThreshold, float indirectClamp,
    SppmPhotonQueue::View photonsOut) {
    uint32_t rawCount = *photonsIn.count;
    uint32_t count = (rawCount < photonsIn.capacity) ? rawCount : photonsIn.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        const SppmPhotonHit hit = hits[i];
        if (hit.triIdx == 0xFFFFFFFFu) continue;

        Point3f rayO(photonsIn.ox[i], photonsIn.oy[i], photonsIn.oz[i]);
        Vec3f rayD(photonsIn.dx[i], photonsIn.dy[i], photonsIn.dz[i]);
        float rayTime = (photonsIn.rayTime != nullptr) ? photonsIn.rayTime[i] : 0.0f;
        float heroLambda =
            (kSpectral && photonsIn.heroLambda != nullptr) ? photonsIn.heroLambda[i] : 0.0f;
        if constexpr (kSpectral) {
            if (heroLambda <= 0.0f) continue;
        }
        Vec3f flux(photonsIn.fluxR[i], photonsIn.fluxG[i], photonsIn.fluxB[i]);
        if (!IsFinite(flux) || MaxComponent(flux) <= 0.0f) continue;

        SppmResolvedHit rh = ResolveSppmPhotonHitDev<kTwoLevel>(scene, rayO, rayD, rayTime, hit);
        if (!rh.valid || scene.materials == nullptr) continue;

        uint32_t photonId = photonsIn.photonId[i];
        uint32_t rng = SppmPhotonBounceRng(photonId, iterIdx, bounce);

        Normal3f ns = rh.ns;
        uint32_t dpduOct = 0u;
        SurfaceClosure c{};
        BuildSppmPhotonClosureDev(scene, rh, &rng, &ns, &dpduOct, &c);

        if (ClosureIsInterface(c)) {
            if (static_cast<int>(bounce) + 1 < maxDepth) {
                Point3f nextO = OffsetRayOriginDist(rh.p, rh.errDist, rh.ng, rayD);
                PushSppmPhotonDev(photonsOut, nextO, rayD, flux, rayTime, heroLambda, photonId);
            }
            continue;
        }

        Vec3f wo = -rayD;
        uint8_t glassIdx = ClosureFindGlassLobe(c);
        bool hasGlass = (glassIdx != 0xFFu);
        bool thinWalled = false;
        Normal3f ng = rh.ng;
        bool entering = true;
        if (hasGlass) {
            thinWalled = ClosureHasFlag(c, kClosureFlagThinWalled) ||
                         ((c.lobes[glassIdx].flags & kLobeFlagThinWalled) != 0u);
            if (Dot(ng, ns) < 0.0f) ns = -ns;
            entering = (Dot(ng, wo) > 0.0f);
        } else {
            if (Dot(ng, wo) < 0.0f) ng = -ng;
            if (Dot(ns, wo) < 0.0f) ns = -ns;
        }

        if (bounce >= 1u && ClosureHasRoughReceiverLobe(c, glossyThreshold)) {
            Vec3f splatFlux = flux;
            if constexpr (!kSpectral) {
                if (indirectClamp > 0.0f) {
                    splatFlux = ClampRadiance(splatFlux, indirectClamp * 100.0f);
                }
            }
            SplatPhotonToGridDev<kSpectral>(scene, vp, state, gridBuf, rh.p, ng, wo, splatFlux,
                                            heroLambda);
        }

        if (static_cast<int>(bounce) + 1 >= maxDepth) continue;
        if (ClosureHasFlag(c, kClosureFlagUnlit | kClosureFlagHoldout)) continue;

        float uBsdfX = SppmRand01(rng);
        float uBsdfY = SppmRand01(rng);
        Vec2f uBsdf(uBsdfX, uBsdfY);
        float uChoice = SppmRand01(rng);

        Vec3f wiWorld(0.0f);
        Point3f nextO(0.0f);
        Vec3f nextFlux(0.0f);
        float surviveMetric = 0.0f;
        if (!SampleSppmPhotonBounceDev<kSpectral>(scene, &c, rh.p, rh.errDist, ng, ns, dpduOct,
                                                  rh.hasTangent, wo, flux, heroLambda, glassIdx,
                                                  hasGlass, thinWalled, entering, uBsdf, uChoice,
                                                  &wiWorld, &nextO, &nextFlux, &surviveMetric)) {
            continue;
        }

        if (static_cast<int>(bounce) >= rrStartDepth) {
            float qSurvive = fminf(0.95f, fmaxf(0.05f, surviveMetric));
            if (SppmRand01(rng) >= qSurvive) continue;
            nextFlux = nextFlux * (1.0f / qSurvive);
        }

        PushSppmPhotonDev(photonsOut, nextO, wiWorld, nextFlux, rayTime, heroLambda, photonId);
    }
}

__global__ __launch_bounds__(128, 6) void UpdateSppmPixelsKernel(
    SppmVisiblePointBuffer::View vp, SppmPixelStateBuffer::View state, FilmBuffer::View film,
    RenderTile tile, uint32_t frameWidth, float alpha, uint64_t totalPhotonsEmitted) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;

    uint32_t pix = (tile.y + ly) * frameWidth + (tile.x + lx);
    if (pix >= vp.capacity || pix >= state.capacity) return;

    float r = state.radius[pix];
    float N = state.N[pix];
    Vec3f tau(state.tauR[pix], state.tauG[pix], state.tauB[pix]);

    if (vp.valid[pix] != 0u) {
        uint32_t M = state.M[pix];
        if (M > 0u) {
            Vec3f phi(state.phiR[pix], state.phiG[pix], state.phiB[pix]);
            float rNew = r;
            float nNew = N;
            Vec3f tauNew = tau;
            SppmProgressiveUpdate(r, N, tau, M, phi, alpha, &rNew, &nNew, &tauNew);
            state.radius[pix] = rNew;
            state.N[pix] = nNew;
            state.tauR[pix] = tauNew.x;
            state.tauG[pix] = tauNew.y;
            state.tauB[pix] = tauNew.z;
            r = rNew;
            tau = tauNew;
        }
    }

    Vec3f lIndirect = SppmEvalIndirectRadiance(tau, r, totalPhotonsEmitted);
    float wSum = (film.filterWeightSum != nullptr) ? film.filterWeightSum[pix] : 0.0f;
    uint32_t spp = (film.pixelSamples != nullptr) ? film.pixelSamples[pix] : 1u;
    float normW = (fabsf(wSum) > 1e-4f) ? wSum : static_cast<float>(spp);

    float dR = state.directR[pix];
    float dG = state.directG[pix];
    float dB = state.directB[pix];
    if (film.directR != nullptr) {
        film.directR[pix] = dR;
        film.directG[pix] = dG;
        film.directB[pix] = dB;
    }
    film.accumR[pix] = dR + lIndirect.x * normW;
    film.accumG[pix] = dG + lIndirect.y * normW;
    film.accumB[pix] = dB + lIndirect.z * normW;
}

void LaunchInitSppmPixelState(SppmPixelStateBuffer::View state, uint32_t pixelCount,
                              float initRadius, cudaStream_t stream) {
    if (pixelCount == 0u) return;
    uint32_t grid = (pixelCount + kSppmUpdateBlockSize - 1u) / kSppmUpdateBlockSize;
    InitSppmPixelStateKernel<<<grid, kSppmUpdateBlockSize, 0, stream>>>(state, pixelCount,
                                                                        initRadius);
    CUDA_CHECK_LAST();
}

void LaunchPrepareSppmIteration(SppmVisiblePointBuffer::View vp, SppmPixelStateBuffer::View state,
                                RenderTile tile, uint32_t frameWidth, cudaStream_t stream) {
    if (tile.w == 0u || tile.h == 0u) return;
    dim3 block(16u, 8u);
    dim3 grid((tile.w + block.x - 1u) / block.x, (tile.h + block.y - 1u) / block.y);
    PrepareSppmIterationKernel<<<grid, block, 0, stream>>>(vp, state, tile, frameWidth);
    CUDA_CHECK_LAST();
}

void LaunchEvalSppmStandardEyePass(bool spectral, uint32_t grid, DeviceSceneView scene,
                                   ClosureQueue::View q, uint32_t depth, uint32_t iterIdx,
                                   int maxDepth, float glossyThreshold, RayQueue::View nextRays,
                                   ShadowRayQueue::View shadowQ, FilmBuffer::View eyeFilm,
                                   SppmVisiblePointBuffer::View vp, cudaStream_t stream) {
    if (grid == 0u) return;
    DispatchBool(spectral, [&](auto spectralTag) {
        constexpr bool kSpectral = decltype(spectralTag)::value;
        EvalSppmStandardEyePassKernel<kSpectral><<<grid, kSppmBlockSize, 0, stream>>>(
            scene, q, depth, iterIdx, maxDepth, glossyThreshold, nextRays, shadowQ, eyeFilm, vp);
        CUDA_CHECK_LAST();
    });
}

void LaunchEvalSppmSpecialEyePass(bool spectral, uint32_t grid, DeviceSceneView scene,
                                  ClosureQueues::View queues, uint32_t depth, uint32_t iterIdx,
                                  int maxDepth, float glossyThreshold, RayQueue::View nextRays,
                                  ShadowRayQueue::View shadowQ, FilmBuffer::View eyeFilm,
                                  SppmVisiblePointBuffer::View vp, cudaStream_t stream) {
    (void)glossyThreshold;
    if (grid == 0u) return;
    DispatchBool(spectral, [&](auto spectralTag) {
        constexpr bool kSpectral = decltype(spectralTag)::value;
        EvalSppmSpecialHairSssEyePassKernel<kSpectral><<<grid, kSppmBlockSize, 0, stream>>>(
            scene, queues, depth, iterIdx, maxDepth, nextRays, shadowQ, eyeFilm, vp);
        CUDA_CHECK_LAST();
        EmitSppmLayeredAovAndUnlitKernel<<<grid, kSppmBlockSize, 0, stream>>>(scene, queues, depth,
                                                                              eyeFilm);
        CUDA_CHECK_LAST();
        EvalSppmLayeredNeeKernel<kSpectral>
            <<<grid, kSppmBlockSize, 0, stream>>>(scene, queues, depth, iterIdx, maxDepth, shadowQ,
                                                  eyeFilm.activeWidth, eyeFilm.samplerCfg);
        CUDA_CHECK_LAST();
        if constexpr (!kSpectral) {
            EvalSppmLayeredStackedNeeKernel<<<grid, kSppmBlockSize, 0, stream>>>(
                scene, queues, depth, iterIdx, maxDepth, shadowQ, eyeFilm.activeWidth,
                eyeFilm.samplerCfg);
            CUDA_CHECK_LAST();
        }
        if (maxDepth > 1) {
            SampleSppmLayeredBounceKernel<kSpectral><<<grid, kSppmBlockSize, 0, stream>>>(
                scene, queues, depth, iterIdx, maxDepth, nextRays, eyeFilm.activeWidth,
                eyeFilm.samplerCfg);
            CUDA_CHECK_LAST();
        }
    });
}

void LaunchBuildSppmHashGrid(SppmVisiblePointBuffer::View vp, SppmPixelStateBuffer::View state,
                             SppmHashGridBuffer::View grid, RenderTile tile, uint32_t frameWidth,
                             float minCellSize, cudaStream_t stream) {
    uint32_t tilePixels = tile.w * tile.h;
    if (tilePixels == 0u) return;

    uint32_t clearGrid = (kSppmHashSize + kSppmUpdateBlockSize - 1u) / kSppmUpdateBlockSize;
    ClearSppmHashGridKernel<<<clearGrid, kSppmUpdateBlockSize, 0, stream>>>(grid);
    CUDA_CHECK_LAST();

    uint32_t vpGrid = (tilePixels + kSppmBlockSize - 1u) / kSppmBlockSize;
    ComputeSppmGridBoundsKernel<<<vpGrid, kSppmBlockSize, 0, stream>>>(vp, state, grid, tile,
                                                                       frameWidth);
    CUDA_CHECK_LAST();

    FinalizeSppmGridParamsKernel<<<1, 1, 0, stream>>>(grid, minCellSize);
    CUDA_CHECK_LAST();

    InsertSppmVisiblePointsKernel<<<vpGrid, kSppmBlockSize, 0, stream>>>(vp, state, grid, tile,
                                                                         frameWidth);
    CUDA_CHECK_LAST();
}

void LaunchEmitSppmPhotons(uint32_t grid, DeviceSceneView scene, uint32_t photonsPerIter,
                           uint32_t iterIdx, Point3f worldCenter, float worldRadius,
                           float shutterOpen, float shutterClose, bool enableSpectral,
                           SppmPhotonQueue::View photonsOut, cudaStream_t stream) {
    if (grid == 0u || photonsPerIter == 0u) return;
    EmitSppmPhotonsKernel<<<grid, kSppmBlockSize, 0, stream>>>(
        scene, photonsPerIter, iterIdx, worldCenter, worldRadius, shutterOpen, shutterClose,
        enableSpectral, photonsOut);
    CUDA_CHECK_LAST();
}

void LaunchTraceSppmPhotonsCWBVH(bool twoLevel, uint32_t grid, DeviceSceneView scene,
                                 SppmPhotonQueue::View photons, uint32_t bounce, uint32_t iterIdx,
                                 SppmPhotonHit* hitsOut, unsigned long long* totalRays,
                                 uint32_t* rayCursor, uint32_t* gOverflowBase,
                                 uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount,
                                 cudaStream_t stream) {
    if (grid == 0u) return;
    DispatchBool(twoLevel, [&](auto twoLevelTag) {
        constexpr bool kTwoLevel = decltype(twoLevelTag)::value;
        TraceSppmPhotonsCWBVHKernel<kTwoLevel><<<grid, kSppmBlockSize, 0, stream>>>(
            scene, photons, bounce, iterIdx, hitsOut, totalRays, rayCursor, gOverflowBase,
            gOverflowMaskTMin, gOverflowCount);
        CUDA_CHECK_LAST();
    });
}

void LaunchShadeSppmPhotonsAndSplat(bool twoLevel, uint32_t grid, DeviceSceneView scene,
                                    SppmPhotonQueue::View photonsIn, const SppmPhotonHit* hits,
                                    SppmVisiblePointBuffer::View vp,
                                    SppmPixelStateBuffer::View state,
                                    SppmHashGridBuffer::View gridBuf, uint32_t bounce,
                                    uint32_t iterIdx, int maxDepth, int rrStartDepth,
                                    float glossyThreshold, float indirectClamp, bool enableSpectral,
                                    SppmPhotonQueue::View photonsOut, cudaStream_t stream) {
    if (grid == 0u) return;
    DispatchBool(twoLevel, [&](auto twoLevelTag) {
        DispatchBool(enableSpectral, [&](auto spectralTag) {
            constexpr bool kTwoLevel = decltype(twoLevelTag)::value;
            constexpr bool kSpectral = decltype(spectralTag)::value;
            ShadeSppmPhotonsAndSplatKernel<kTwoLevel, kSpectral>
                <<<grid, kSppmBlockSize, 0, stream>>>(scene, photonsIn, hits, vp, state, gridBuf,
                                                      bounce, iterIdx, maxDepth, rrStartDepth,
                                                      glossyThreshold, indirectClamp, photonsOut);
            CUDA_CHECK_LAST();
        });
    });
}

void LaunchUpdateSppmPixels(SppmVisiblePointBuffer::View vp, SppmPixelStateBuffer::View state,
                            FilmBuffer::View film, RenderTile tile, uint32_t frameWidth,
                            float alpha, uint64_t totalPhotonsEmitted, cudaStream_t stream) {
    if (tile.w == 0u || tile.h == 0u) return;
    dim3 block(16u, 8u);
    dim3 grid((tile.w + block.x - 1u) / block.x, (tile.h + block.y - 1u) / block.y);
    UpdateSppmPixelsKernel<<<grid, block, 0, stream>>>(vp, state, film, tile, frameWidth, alpha,
                                                       totalPhotonsEmitted);
    CUDA_CHECK_LAST();
}

} // namespace kernels
} // namespace pbrt
