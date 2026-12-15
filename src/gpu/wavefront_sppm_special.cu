#include "gpu/sppm.cuh"
#include "gpu/wavefront_closure.cuh"
#include "gpu/wavefront_common.cuh"
#include "gpu/wavefront_hit_shade.cuh"
#include "gpu/wavefront_launchers.hpp"
#include "lights/light_eval.cuh"
#include "materials/closure.cuh"
#include "materials/hair_bsdf.cuh"
#include "materials/layered_bsdf.cuh"
#include "sampling/sampler.cuh"
#include "spectral/spectral_eval.cuh"
#include "spectral/spectrum.cuh"

#include <cstdint>

namespace pbrt {
namespace kernels {

namespace {

inline constexpr uint32_t kSppmBlockSize = 128u;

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
} // namespace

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
            if ((hitFlags & kClosureHitFlagDeferredAlpha) != 0u) {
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
        uint32_t hitFlags = q.hitFlags[i];
        uint32_t pix = q.pixelIdx[i];
        bool isPrimaryAov = (hitFlags & kClosureHitFlagPrimaryAov) != 0u;

        if (isPrimaryAov) {
            if ((cFlags & (kClosureFlagHoldout | kClosureFlagShadowCatcher)) != 0u) continue;
            if ((hitFlags & kClosureHitFlagDeferredAlpha) != 0u) {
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
        if ((cFlags & kClosureFlagUnlit) != 0u || cLobeCount == 0u) {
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

void LaunchEvalSppmSpecialEyePass(bool spectral, uint32_t grid, DeviceSceneView scene,
                                  ClosureQueues::View queues, uint32_t depth, uint32_t iterIdx,
                                  int maxDepth, RayQueue::View nextRays,
                                  ShadowRayQueue::View shadowQ, FilmBuffer::View eyeFilm,
                                  SppmVisiblePointBuffer::View vp, cudaStream_t stream) {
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

} // namespace kernels
} // namespace pbrt
