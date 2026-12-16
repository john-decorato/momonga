#include "gpu/wavefront_common.cuh"
#include "gpu/wavefront_hit_shade.cuh"
#include "lights/env_map.cuh"
#include "lights/light_eval.cuh"
#include "materials/closure.cuh"
#include "materials/hair_bsdf.cuh"
#include "materials/layered_bsdf.cuh"
#include "materials/sss.cuh"
#include "media/medium.cuh"
#include "sampling/sampler.cuh"
#include "spectral/spectral_eval.cuh"

namespace pbrt {
namespace kernels {

__device__ __noinline__ bool
SampleSpecialNeeLight(const DeviceSceneView* __restrict__ scenePtr, const Point3f& p, float errDist,
                      const Vec3f& wo, const Normal3f& ng, const Normal3f& ns,
                      bool layeredTransGlass, bool twoSidedCull, uint32_t sampleKey,
                      QmcBounceDims qmc, uint32_t seed, uint32_t samplerCfg, bool spectralMode,
                      float rayTime, float heroLambda, UnifiedNeeSample* out,
                      uint8_t neeVisMask = kVisAll, uint32_t objId = kNoLightLinkObjId) {
    const DeviceSceneView& scene = *scenePtr;
    if (!SceneHasAnyLight(scene)) return false;

    Vec2f uLightPos = SampleQmc2D(sampleKey, qmc.LightPos(), seed, samplerCfg);
    float uLightPick = SampleQmc1D(sampleKey, qmc.LightPick(), seed, samplerCfg);
    Normal3f nRef = layeredTransGlass ? FaceForward(ns, wo) : ns;
    SampleUnifiedLightNEEOut(scene, p, errDist, ng, nRef, twoSidedCull, uLightPick, uLightPos,
                             spectralMode, rayTime, heroLambda, out, neeVisMask, objId);
    return out->valid;
}

template <bool kSpectral>
PBRT_D_NOINLINE void
EvalHairClosureNeeFromSoADev(const SpecialClosureViews* __restrict__ views, uint32_t i,
                             Vec3f woLocal, Vec3f wiLocal, float heroLambda, uint32_t layerSeed,
                             float4* __restrict__ fOut, float* __restrict__ pdfOut) {
    SurfaceClosure c{};
    LoadClosureSoADev(views->queues.special, i, &c);
    if (c.lobeCount == 0u) {
        *fOut = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *pdfOut = 0.0f;
        return;
    }
    if constexpr (kSpectral) {
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(heroLambda, &sw);
        ClosureSpectralContext sctx =
            MakeSpecialStage2ContextDev(views->scene, views->queues, i, c, layerSeed);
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
PBRT_D void EvalLayeredClosureNeeInlineDev(const DeviceSceneView& scene,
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
PBRT_D_NOINLINE void PushLayeredNeeShadowSoADev(const SpecialClosureViews* __restrict__ views,
                                                const UnifiedNeeSample* __restrict__ nee,
                                                uint32_t i, uint32_t depth, float indirectClamp,
                                                float4 fVal, float bsdfPdf, float cosSt,
                                                uint8_t neeSym) {
    const ClosureQueue::View& q = views->queues.special;
    uint32_t pix = q.pixelIdx[i];
    float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
    Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
    MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
    uint32_t depthState =
        (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
    uint32_t surfDepth = UnpackSurfaceDepth(depthState);
    if constexpr (kSpectral) {
        float betaW = (q.betaW != nullptr) ? q.betaW[i] : 0.0f;
        float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;
        PushNeeShadowSpectral4(views->scene, views->shadowQ, *nee, MakeBeta4(beta, betaW), fVal,
                               bsdfPdf, cosSt, surfDepth, indirectClamp, pix, rayTime, heroLambda,
                               medRef, views->film.passFilm, q.pathState, i, neeSym);
    } else {
        PushNeeShadowRgb(views->scene, views->shadowQ, *nee, beta, Vec3f(fVal.x, fVal.y, fVal.z),
                         bsdfPdf, cosSt, surfDepth, indirectClamp, pix, rayTime, 0.0f, medRef,
                         views->film.passFilm, q.pathState, i, neeSym);
    }
}

template <bool kSpectral>
PBRT_D_NOINLINE void
SampleClosureHairFromSoADev(const SpecialClosureViews* __restrict__ views, uint32_t i,
                            Vec3f woLocal, Vec2f uBsdf, float uChoice, float heroLambda,
                            uint32_t layerSeed, ClosureSample* __restrict__ cs,
                            float4* __restrict__ w4, bool* __restrict__ termSec) {
    SurfaceClosure c{};
    LoadClosureSoADev(views->queues.special, i, &c);
    if constexpr (kSpectral) {
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(heroLambda, &sw);
        ClosureSpectralContext sctx =
            MakeSpecialStage2ContextDev(views->scene, views->queues, i, c, layerSeed);
        ClosureSpectralSample ssp =
            SampleClosureHairSpectral4T<false>(c, woLocal, uBsdf, uChoice, sw, sctx);
        *cs = ssp.sample;
        *w4 = ssp.w4;
        *termSec = ssp.terminateSecondary;
    } else {
        *cs = SampleClosureHairRgbT<false>(c, woLocal, uBsdf, uChoice);
        *w4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *termSec = false;
    }
}

template <bool kSpectral>
PBRT_D void
SampleClosureLayeredInlineDev(const DeviceSceneView& scene, const ClosureQueues::View& queues,
                              uint32_t i, Vec3f woLocal, Vec2f uBsdf, float uChoice,
                              float heroLambda, uint32_t layerSeed, ClosureSample* __restrict__ cs,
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
PBRT_D_NOINLINE void
FinishLayeredBounceSoADev(const SpecialClosureViews* __restrict__ views, uint32_t i, uint32_t depth,
                          uint32_t sampleIdx, int rrStartDepth,
                          const ClosureSample* __restrict__ csPtr, float4 w4, bool termSec) {
    const ClosureQueue::View& q = views->queues.special;
    const ClosureSample& cs = *csPtr;
    if (!cs.valid || cs.pdfFwd <= 1e-6f) return;

    uint4 h0 = LoadClosureHeader0(q, i);
    uint32_t cFlags = h0.x;
    uint32_t hitFlags = q.hitFlags[i];
    uint32_t depthState =
        (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
    uint32_t surfDepth = UnpackSurfaceDepth(depthState);
    uint32_t pix = q.pixelIdx[i];
    Point3f p(q.px[i], q.py[i], q.pz[i]);
    float errDist = q.errDist[i];
    Vec3f wo = DecodeOctUnit(q.woOct[i]);
    Normal3f ng = DecodeOctNormal(q.ngOct[i]);
    Normal3f ns = DecodeOctNormal(q.nsOct[i]);
    bool layeredTransGlass =
        (views->queues.layeredBotMat != nullptr) &&
        (static_cast<MaterialType>(views->queues.layeredBotMat[i].type) == MaterialType::kGlass);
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
    if (!IsFinite4(newBeta4) || MaxComponent4(newBeta4) <= 0.0f) return;

    if (static_cast<int>(surfDepth) >= rrStartDepth) {
        QmcBounceDims qmc = QmcBounce(depth);
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey =
            ComputeSampleKey(pix, views->film.activeWidth, sampleIdx, views->film.samplerCfg);
        float qProb = fminf(0.95f, MaxComponent4(newBeta4));
        float uRR = SampleQmc1D(sampleKey, qmc.SpecialRr(), HashCombine(seed, 0x165667B1u),
                                views->film.samplerCfg);
        if (uRR >= qProb) return;
        newBeta4 = Scale4(newBeta4, 1.0f / fmaxf(qProb, 1e-4f));
    }

    bool twoSidedBounce = (cFlags & kClosureFlagHasTransmission) != 0u;
    uint32_t nextFlags =
        (cs.isDelta ? kPixelFlagSpecular : 0u) | (twoSidedBounce ? kPixelFlagTwoSided : 0u);
    bool isDiffuseLobe = cs.isDiffuse || ((cs.lobeFlags & kLobeFlagDiffuse) != 0u);
    uint8_t nextVisMask =
        cs.isTransmission ? kVisTransmission : (isDiffuseLobe ? kVisDiffuse : kVisGlossy);
    uint32_t nextPathState = 0u;
    if (q.pathState != nullptr || NeedsPathStateTracking(views->film.bounceCtrl)) {
        bool isNonSpec =
            isDiffuseLobe || (!cs.isDelta && cs.sampledRoughness >= kPathRegularizeMinRoughness);
        uint8_t lpeBounceSym = ClassifyBsdfLpeSymbol(cs.isDelta, isDiffuseLobe, cs.isTransmission);
        if (!AdvancePathBounceStateDev(views->film.bounceCtrl, q.pathState, i,
                                       PackBounceAdvanceMeta(nextVisMask, lpeBounceSym, isNonSpec),
                                       views->film.passFilm, &nextPathState)) {
            return;
        }
    }
    uint32_t nextDepthState = WithRayVisMask(IncrementSurfaceDepth(depthState), nextVisMask);
    MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
    Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
    float cw = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
    float cs0 = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
    float aovRough = __uint_as_float(LoadClosureHeader6(q, i).z);
    float outSpread = cs0 + (cs.isDelta ? 0.0f : aovRough * 0.25f);
    float rayT = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
    uint32_t bounceObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
    uint32_t dstIdx = 0xFFFFFFFFu;
    if (layeredTransGlass) {
        const GpuMaterial& botMat = views->queues.layeredBotMat[i];
        dstIdx = PushDielectricBounceRay(
            views->scene, views->nextRays, medRef, Ray(nextOrig, wiWorld, kInfinity),
            BetaVec3(newBeta4), newBeta4.w, ns, cs.pdfFwd, pix, nextFlags, nextDepthState, cw,
            outSpread, rayT, heroLambda, true, cs.isTransmission, cs.isDelta, h0.w, botMat.flags,
            botMat.eta, enteringGlass, -1.0f, -1.0f, nullptr, nullptr, nextPathState, bounceObjId);
    } else {
        dstIdx = PushNextRay(views->nextRays, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(newBeta4),
                             ns, cs.pdfFwd, pix, nextFlags, medRef, nextDepthState, cw, outSpread,
                             rayT, heroLambda, newBeta4.w, nextPathState, bounceObjId);
    }
    if (views->nextRays.rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
        StoreConeRayDiffDev(views->nextRays.rayDiff, dstIdx, p, wiWorld, cw, outSpread);
    }
}

template <bool kSpectral>
PBRT_D_NOINLINE void EmitSpecialClosureRadianceDev(const SpecialClosureViews* __restrict__ views,
                                                   uint32_t i, uint32_t depth, Vec3f emitCol) {
    const ClosureQueue::View& q = views->queues.special;
    Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
    float betaW = kSpectral ? ((q.betaW != nullptr) ? q.betaW[i] : 0.0f) : 0.0f;
    float heroLambda = kSpectral ? ((q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f) : 0.0f;
    uint32_t depthState =
        (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
    uint32_t emitPs = (q.pathState != nullptr) ? q.pathState[i] : 0u;
    EmitEvaluatedColorRadiance(views->scene, emitCol, beta, betaW, heroLambda,
                               UnpackSurfaceDepth(depthState), q.pixelIdx[i], views->film, emitPs);
}

template <bool kSpectral>
__global__ __launch_bounds__(128, 2) void EvalHairSssClosureNeeKernel(
    DeviceSceneView scene, ClosureQueue::View q, const SpecialClosureViews* __restrict__ views,
    uint32_t depth, uint32_t sampleIdx, float indirectClamp) {
    const ClosureQueues::View& queues = views->queues;
    const FilmBuffer::View& film = views->film;
    if (q.count == nullptr || q.closureVecs == nullptr) return;
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint4 h0 = LoadClosureHeader0(q, i);
        uint32_t cFlags = h0.x;
        bool isHair = (cFlags & kClosureFlagHair) != 0u;
        bool isSss = (cFlags & kClosureFlagSubsurface) != 0u;
        bool isLayered = (cFlags & kClosureFlagLayered) != 0u;
        if (!isHair && !isSss && !isLayered) continue;

        uint4 h7 = LoadClosureHeader7(q, i);
        uint8_t cLobeCount = UnpackClosureLobeCount(h7);
        uint32_t hitFlags = q.hitFlags[i];
        uint32_t pix = q.pixelIdx[i];
        bool isPrimaryAov = (hitFlags & kClosureHitFlagPrimaryAov) != 0u;

        if (isPrimaryAov) {
            if ((cFlags & (kClosureFlagHoldout | kClosureFlagShadowCatcher)) != 0u) continue;
            if ((hitFlags & kClosureHitFlagDeferredAlpha) != 0u &&
                !ClosureIsInterfaceSoADev(q, i, cFlags, cLobeCount)) {
                AddFilmPrimaryAlpha(film, pix, 1.0f);
            }
        }

        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctNormal(q.ngOct[i]);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        float heroLambda = kSpectral ? ((q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f) : 0.0f;

        if ((cFlags & kClosureFlagUnlit) != 0u) {
            if (isPrimaryAov) {
                uint4 h6 = LoadClosureHeader6(q, i);
                AccumulatePrimaryMaterialAov(film, pix, UnpackVec3FromUint4(h7), ns, wo,
                                             __uint_as_float(h6.z), __uint_as_float(h6.w));
            }
            EmitSpecialClosureRadianceDev<kSpectral>(views, i, depth,
                                                     UnpackVec3FromUint4(LoadClosureHeader8(q, i)));
            continue;
        }
        if ((hitFlags & kClosureHitFlagFromAreaLight) == 0u) {
            Vec3f emitCol = UnpackVec3FromUint4(LoadClosureHeader8(q, i));
            if (Luminance(emitCol) > 0.0f) {
                EmitSpecialClosureRadianceDev<kSpectral>(views, i, depth, emitCol);
            }
        }

        bool layeredTransGlass =
            isLayered && (queues.layeredBotMat != nullptr) &&
            (static_cast<MaterialType>(queues.layeredBotMat[i].type) == MaterialType::kGlass);
        if (!layeredTransGlass) {
            if ((cFlags & kClosureFlagSingleSided) != 0u &&
                (cFlags & kClosureFlagHasTransmission) == 0u && !isSss && Dot(ng, wo) < 0.0f) {
                continue;
            }
            if (Dot(ng, wo) < 0.0f) ng = -ng;
            if (Dot(ns, wo) < 0.0f) ns = -ns;
        } else if (Dot(ng, ns) < 0.0f) {
            ns = -ns;
        }

        if (isPrimaryAov) {
            uint4 h6 = LoadClosureHeader6(q, i);
            AccumulatePrimaryMaterialAov(film, pix, UnpackVec3FromUint4(h7), ns, wo,
                                         __uint_as_float(h6.z), __uint_as_float(h6.w));
        }

        if (isLayered || cLobeCount == 0u) continue;
        float sssRoughU = 0.0f;
        float sssRoughV = 0.0f;
        float sssEta = 1.5f;
        if (isSss) {
            uint4 l0v2 = LoadClosureLobeVec(q, i, 0u, 2u);
            sssRoughU = __uint_as_float(l0v2.x);
            sssRoughV = __uint_as_float(l0v2.y);
            sssEta = __uint_as_float(l0v2.z);
            if (sssRoughU < 0.005f && sssRoughV < 0.005f) continue;
        }

        QmcBounceDims qmc = QmcBounce(depth);
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, film.activeWidth, sampleIdx, film.samplerCfg);
        float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
        bool twoSidedCull = (cFlags & kClosureFlagHasTransmission) == 0u;
        uint8_t neeVisMask = ClosureNeeVisMaskFromFlags(cFlags);
        uint32_t neeObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;

        UnifiedNeeSample nee{};
        if (!SampleSpecialNeeLight(&views->scene, p, errDist, wo, ng, ns, false, twoSidedCull,
                                   sampleKey, qmc, seed, film.samplerCfg, kSpectral, rayTime,
                                   heroLambda, &nee, neeVisMask, neeObjId)) {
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

        if (isSss) {
            if (wiLocal.z > 0.0f) {
                MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
                uint32_t topMedMatId = LoadTopDielectricMatIdRef(medRef, scene.materials);
                float etaInSss = ResolveIncidentEtaFast(topMedMatId, scene.materials);
                float bsdfPdf = 0.0f;
                float fSss = EvalSssBoundary(woLocal, wiLocal, sssRoughU, sssRoughV, etaInSss,
                                             fmaxf(1.001f, sssEta), &bsdfPdf);
                float fSec = (kSpectral && heroLambda < 0.0f) ? 0.0f : fSss;
                PushLayeredNeeShadowSoADev<kSpectral>(views, &nee, i, depth, indirectClamp,
                                                      make_float4(fSss, fSec, fSec, fSec), bsdfPdf,
                                                      cosSt, kLpeReflectGlossy);
            }
            continue;
        }

        uint8_t neeSym = (wiLocal.z * woLocal.z < 0.0f) ? kLpeTransmitGlossy : kLpeReflectGlossy;
        uint32_t layerSeed = HashCombine(seed, sampleIdx * 0x9E3779B9u + 0x7F4A7C15u);
        float4 fVal{};
        float bsdfPdf = 0.0f;
        EvalHairClosureNeeFromSoADev<kSpectral>(views, i, woLocal, wiLocal, heroLambda, layerSeed,
                                                &fVal, &bsdfPdf);
        PushLayeredNeeShadowSoADev<kSpectral>(views, &nee, i, depth, indirectClamp, fVal, bsdfPdf,
                                              cosSt, neeSym);
    }
}

PBRT_D uint32_t ActiveClosureCountDev(const ClosureQueue::View& q) {
    if (q.count == nullptr || q.closureVecs == nullptr) return 0u;
    uint32_t rawCount = *q.count;
    return (rawCount < q.capacity) ? rawCount : q.capacity;
}

PBRT_D bool IsActiveLayeredNeeItemDev(const ClosureQueue::View& q, uint32_t i, uint32_t* cFlagsOut,
                                      uint32_t* hitFlagsOut) {
    uint32_t cFlags = LoadClosureHeader0(q, i).x;
    if ((cFlags & kClosureFlagLayered) == 0u) return false;
    uint32_t hitFlags = q.hitFlags[i];
    if ((hitFlags & kClosureHitFlagPrimaryAov) != 0u &&
        (cFlags & (kClosureFlagHoldout | kClosureFlagShadowCatcher)) != 0u) {
        return false;
    }
    uint8_t cLobeCount = UnpackClosureLobeCount(LoadClosureHeader7(q, i));
    if ((cFlags & kClosureFlagUnlit) != 0u || cLobeCount == 0u) return false;
    *cFlagsOut = cFlags;
    *hitFlagsOut = hitFlags;
    return true;
}

template <bool kSpectral>
__global__ __launch_bounds__(128, 2) void EvalLayeredClosureNeeKernel(
    const SpecialClosureViews* __restrict__ views, uint32_t depth, uint32_t sampleIdx,
    float indirectClamp) {
    const DeviceSceneView& scene = views->scene;
    const ClosureQueues::View& queues = views->queues;
    const ClosureQueue::View& q = queues.special;
    uint32_t activeWidth = views->film.activeWidth;
    uint32_t samplerCfg = views->film.samplerCfg;
    uint32_t count = ActiveClosureCountDev(q);
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t cFlags = 0u;
        uint32_t hitFlags = 0u;
        if (!IsActiveLayeredNeeItemDev(q, i, &cFlags, &hitFlags)) continue;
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
        uint32_t sampleKey = ComputeSampleKey(pix, activeWidth, sampleIdx, samplerCfg);
        float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
        float heroLambda = kSpectral ? ((q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f) : 0.0f;
        bool twoSidedCull = (cFlags & kClosureFlagHasTransmission) == 0u;
        uint8_t neeVisMask = ClosureNeeVisMaskFromFlags(cFlags);
        uint32_t neeObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;

        UnifiedNeeSample nee{};
        if (!SampleSpecialNeeLight(&views->scene, p, errDist, wo, ng, ns, layeredTransGlass,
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

        uint8_t neeSym = kLpeReflectGlossy;
        if (wiLocal.z * woLocal.z < 0.0f) {
            neeSym = layeredTransGlass ? kLpeTransmitGlossy : kLpeTransmitDiffuse;
        }

        uint32_t layerSeed = HashCombine(seed, sampleIdx * 0x9E3779B9u + 0x7F4A7C15u);
        float4 fVal{};
        float bsdfPdf = 0.0f;
        EvalLayeredClosureNeeInlineDev<kSpectral>(scene, queues, i, woLocal, wiLocal, heroLambda,
                                                  layerSeed, &fVal, &bsdfPdf);
        PushLayeredNeeShadowSoADev<kSpectral>(views, &nee, i, depth, indirectClamp, fVal, bsdfPdf,
                                              cosSt, neeSym);
    }
}

__global__ __launch_bounds__(128, 2) void EvalSpecialLayeredStackedNeeKernel(
    const SpecialClosureViews* __restrict__ views, uint32_t depth, uint32_t sampleIdx,
    float indirectClamp) {
    const DeviceSceneView& scene = views->scene;
    const ClosureQueues::View& queues = views->queues;
    const ClosureQueue::View& q = queues.special;
    uint32_t activeWidth = views->film.activeWidth;
    uint32_t samplerCfg = views->film.samplerCfg;
    if (queues.layeredBotMat == nullptr) return;
    uint32_t count = ActiveClosureCountDev(q);
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t cFlags = 0u;
        uint32_t hitFlags = 0u;
        if (!IsActiveLayeredNeeItemDev(q, i, &cFlags, &hitFlags)) continue;
        if (static_cast<MaterialType>(queues.layeredBotMat[i].type) != MaterialType::kLayered) {
            continue;
        }

        uint32_t pix = q.pixelIdx[i];
        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctNormal(q.ngOct[i]);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        if (Dot(ng, wo) < 0.0f) ng = -ng;
        if (Dot(ns, wo) < 0.0f) ns = -ns;

        QmcBounceDims qmc = QmcBounce(depth);
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, activeWidth, sampleIdx, samplerCfg);
        float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
        uint32_t stackedObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
        UnifiedNeeSample nee{};
        if (!SampleSpecialNeeLight(&views->scene, p, errDist, wo, ng, ns, false, true, sampleKey,
                                   qmc, seed, samplerCfg, false, rayTime, 0.0f, &nee,
                                   static_cast<uint8_t>(kVisGlossy | kVisDiffuse), stackedObjId)) {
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
        uint32_t layerSeed = HashCombine(seed, sampleIdx * 0x9E3779B9u + 0x7F4A7C15u);
        float4 lr = EvalLayeredLevel1(&lctx, woLocal, wiLocal, layerSeed);
        Vec3f f(lr.x, lr.y, lr.z);
        if ((nee.isDelta || lr.w > 1e-6f) && Luminance(f) > 0.0f) {
            PushLayeredNeeShadowSoADev<false>(views, &nee, i, depth, indirectClamp,
                                              make_float4(f.x, f.y, f.z, 0.0f), lr.w, cosSt,
                                              kLpeReflectGlossy);
        }
    }
}

template <bool kSpectral>
__global__ __launch_bounds__(128, 2) void SampleHairSssClosureBounceKernel(
    DeviceSceneView scene, ClosureQueue::View q, const SpecialClosureViews* __restrict__ views,
    uint32_t depth, uint32_t sampleIdx, int maxDepth, int rrStartDepth,
    SssRayQueue::View sssRaysOut) {
    const RayQueue::View& nextRays = views->nextRays;
    uint32_t activeWidth = views->film.activeWidth;
    uint32_t samplerCfg = views->film.samplerCfg;
    uint32_t bounceCtrl = views->film.bounceCtrl;
    const GpuPassFilmView* passFilm = views->film.passFilm;
    if (q.count == nullptr || q.closureVecs == nullptr) return;
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint4 h0 = LoadClosureHeader0(q, i);
        uint32_t cFlags = h0.x;
        bool isSss = (cFlags & kClosureFlagSubsurface) != 0u;
        bool isHair = (cFlags & kClosureFlagHair) != 0u;
        if (!isSss && !isHair) continue;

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

        uint32_t pix = q.pixelIdx[i];
        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctNormal(q.ngOct[i]);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        if (!isSss && (cFlags & kClosureFlagSingleSided) != 0u &&
            (cFlags & kClosureFlagHasTransmission) == 0u && Dot(ng, wo) < 0.0f) {
            continue;
        }
        if (Dot(ng, wo) < 0.0f) ng = -ng;
        if (Dot(ns, wo) < 0.0f) ns = -ns;

        Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
        float betaW = kSpectral ? ((q.betaW != nullptr) ? q.betaW[i] : 0.0f) : 0.0f;
        float heroLambda = kSpectral ? ((q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f) : 0.0f;
        float4 beta4 =
            kSpectral ? MakeBeta4(beta, betaW) : make_float4(beta.x, beta.y, beta.z, 0.0f);
        MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};

        bool hasTan = (hitFlags & kClosureHitFlagHasTangent) != 0u;
        Frame frame =
            hasTan ? Frame::FromZAndTangent(ns, DecodeOctUnit(q.dpduOct[i])) : Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);

        QmcBounceDims qmc = QmcBounce(depth);
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, activeWidth, sampleIdx, samplerCfg);
        Vec2f uBsdf = SampleQmc2D(sampleKey, qmc.Bsdf(), seed, samplerCfg);
        float uChoice =
            SampleQmc1D(sampleKey, qmc.Choice(), HashCombine(seed, 0x27D4EB2Du), samplerCfg);
        float cw = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
        float cs0 = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
        float rayT = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
        uint4 h6 = LoadClosureHeader6(q, i);
        float aovRough = __uint_as_float(h6.z);

        if (isSss) {
            uint4 l0v0 = LoadClosureLobeVec(q, i, 0u, 0u);
            uint4 l0v1 = LoadClosureLobeVec(q, i, 0u, 1u);
            uint4 l0v2 = LoadClosureLobeVec(q, i, 0u, 2u);
            uint32_t matId = h0.y;
            uint32_t hitObjId = (q.objectId != nullptr) ? q.objectId[i] : (matId + 1u);
            uint32_t topMedMatId = LoadTopDielectricMatIdRef(medRef, scene.materials);
            float etaInSss = ResolveIncidentEtaFast(topMedMatId, scene.materials);
            float roughU = __uint_as_float(l0v2.x);
            float roughV = __uint_as_float(l0v2.y);
            float etaSss = fmaxf(1.001f, __uint_as_float(l0v2.z));
            Vec3f sssAlb = ClampVec(UnpackVec3FromUint4(l0v0), 0.0f, 1.0f);
            Vec3f sssMfp = Max(UnpackVec3FromUint4(l0v1), Vec3f(1e-4f));

            SssBoundarySample bs =
                SampleSssBoundary(woLocal, roughU, roughV, etaInSss, etaSss, uBsdf, uChoice);
            if (!bs.valid || bs.weight <= 0.0f) continue;

            if (!bs.isTransmission) {
                Vec3f wiWorld = Normalize(frame.ToWorld(bs.wiLocal));
                float4 newBeta4 = Scale4(beta4, bs.weight);
                if (!IsFinite4(newBeta4) || MaxComponent4(newBeta4) <= 0.0f) continue;
                uint32_t nextPathState = 0u;
                if (q.pathState != nullptr || NeedsPathStateTracking(bounceCtrl)) {
                    bool isNonSpec = !bs.isDelta && IsNonSpecularRoughness(roughU, roughV);
                    uint8_t sssReflSym = bs.isDelta ? kLpeReflectSpecular : kLpeReflectGlossy;
                    if (!AdvancePathBounceStateDev(
                            bounceCtrl, q.pathState, i,
                            PackBounceAdvanceMeta(kVisGlossy, sssReflSym, isNonSpec), passFilm,
                            &nextPathState)) {
                        continue;
                    }
                }
                Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
                float outSpread = cs0 + (bs.isDelta ? 0.0f : aovRough * 0.25f);
                uint32_t sssReflObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
                uint32_t dstIdx = PushNextRay(
                    nextRays, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(newBeta4), ns, bs.pdf,
                    pix, bs.isDelta ? kPixelFlagSpecular : 0u, medRef,
                    WithRayVisMask(IncrementSurfaceDepth(depthState), kVisGlossy), cw, outSpread,
                    rayT, heroLambda, newBeta4.w, nextPathState, sssReflObjId);
                if (nextRays.rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
                    StoreBounceRayDiffDev(nextRays.rayDiff, dstIdx, q.rayDiff, i, p, q.ngOct[i],
                                          q.woOct[i], wiWorld, 1.0f,
                                          bs.isDelta ? kRayDiffFlagDelta : 0u, cw, outSpread);
                }
                continue;
            }

            uint32_t sssNextPathState = 0u;
            if (q.pathState != nullptr || NeedsPathStateTracking(bounceCtrl)) {
                uint32_t curPs = (q.pathState != nullptr) ? q.pathState[i] : 0u;
                if (!TryAdvancePathBounceState(bounceCtrl, curPs, kVisSss, true,
                                               &sssNextPathState)) {
                    continue;
                }
            }
            if (h6.y == kSssModeBurleyDiffusion) {
                float burleyEntryW =
                    bs.weight * ((etaSss * etaSss) / fmaxf(1e-6f, etaInSss * etaInSss));
                float4 b4 = Scale4(beta4, burleyEntryW);
                if (!IsFinite4(b4) || MaxComponent4(b4) <= 0.0f) continue;

                uint32_t burleySeed = HashCombine(seed, 0xB3A79C21u);
                float uAxis = SampleQmc1D(sampleKey, qmc.BurleyAxis(), burleySeed, samplerCfg);
                float uChan = SampleQmc1D(sampleKey, qmc.BurleyChan(),
                                          HashCombine(burleySeed, 0x9E3779B9u), samplerCfg);
                Vec2f uDisk = SampleQmc2D(sampleKey, qmc.BurleyDisk(),
                                          HashCombine(burleySeed, 0x517CC1B7u), samplerCfg);

                float dChan = 1e-4f;
                if constexpr (!kSpectral) {
                    Vec3f dVec(sssMfp.x / BurleyScalingFactor(sssAlb.x),
                               sssMfp.y / BurleyScalingFactor(sssAlb.y),
                               sssMfp.z / BurleyScalingFactor(sssAlb.z));
                    dChan =
                        (uChan < 0.33333334f) ? dVec.x : ((uChan < 0.66666669f) ? dVec.y : dVec.z);
                } else {
                    float4 alb4 = EvalRgbOrSpd4(scene, sssAlb, -1, heroLambda);
                    float4 mfp4 = EvalRgbOrSpd4(scene, sssMfp, -1, heroLambda);
                    if (heroLambda < 0.0f) {
                        dChan = fmaxf(1e-4f, mfp4.x) / BurleyScalingFactor(alb4.x);
                    } else {
                        float d0 = fmaxf(1e-4f, mfp4.x) / BurleyScalingFactor(alb4.x);
                        float d1 = fmaxf(1e-4f, mfp4.y) / BurleyScalingFactor(alb4.y);
                        float d2 = fmaxf(1e-4f, mfp4.z) / BurleyScalingFactor(alb4.z);
                        float d3 = fmaxf(1e-4f, mfp4.w) / BurleyScalingFactor(alb4.w);
                        dChan = (uChan < 0.25f)
                                    ? d0
                                    : ((uChan < 0.50f) ? d1 : ((uChan < 0.75f) ? d2 : d3));
                    }
                }

                float r = SampleBurleyDiffusionRadius(dChan, uDisk.x);
                float rMax = SampleBurleyDiffusionRadius(dChan, 0.999f);
                if (r >= rMax || rMax <= 1e-6f) continue;

                Frame bFrame = Frame::FromZ(ns);
                uint32_t axis = 0u;
                Vec3f vx = bFrame.x;
                Vec3f vy = bFrame.y;
                Vec3f vz = bFrame.z;
                if (uAxis >= 0.75f) {
                    axis = 2u;
                    vx = bFrame.z;
                    vy = bFrame.x;
                    vz = bFrame.y;
                } else if (uAxis >= 0.5f) {
                    axis = 1u;
                    vx = bFrame.y;
                    vy = bFrame.z;
                    vz = bFrame.x;
                }

                float l = 2.0f * sqrtf(fmaxf(0.0f, rMax * rMax - r * r));
                if (l <= 1e-6f) continue;
                float phi = 2.0f * kPi * uDisk.y;
                Point3f pStart = p + r * (cosf(phi) * vx + sinf(phi) * vy) + (0.5f * l) * vz;
                Vec3f dProbe = -vz;
                uint32_t sssFlags = kSssFlagBurleyProbe | (axis << kSssFlagBurleyAxisShift);
                PushSssRay(sssRaysOut, Ray(pStart, dProbe, l), p, EncodeOctUnit(ns), sssAlb, sssMfp,
                           BetaVec3(b4), hitObjId, matId, sssFlags, pix, medRef, depthState, cw,
                           cs0, rayT, heroLambda, b4.w, sssNextPathState);
            } else {
                Vec3f wiWorld = Normalize(frame.ToWorld(bs.wiLocal));
                float4 b4 = Scale4(beta4, bs.weight);
                if (!IsFinite4(b4) || MaxComponent4(b4) <= 0.0f) continue;
                Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
                MediumStack curSt = LoadMediumStack(q.medStackIds, q.medStackMeta, q.capacity, i);
                MediumStack nextStack =
                    PushMediumEntry(curSt, matId, false, scene.materials, scene.media);
                PushSssRay(sssRaysOut, Ray(nextOrig, wiWorld, kInfinity), p, EncodeOctUnit(ns),
                           sssAlb, sssMfp, BetaVec3(b4), hitObjId, matId, 0u, pix, nextStack,
                           depthState, cw, cs0, rayT, heroLambda, b4.w, sssNextPathState);
            }
            continue;
        }

        uint32_t hairSeed = HashCombine(seed, sampleIdx * 0x9E3779B9u + 0x517CC1B7u);
        ClosureSample cs{};
        float4 w4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        bool termSec = false;
        SampleClosureHairFromSoADev<kSpectral>(views, i, woLocal, uBsdf, uChoice, heroLambda,
                                               hairSeed, &cs, &w4, &termSec);
        if (!cs.valid || cs.pdfFwd <= 1e-6f) continue;

        Vec3f wiWorld = Normalize(frame.ToWorld(cs.wiLocal));
        float4 newBeta4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (kSpectral) {
            newBeta4 = Mul4(beta4, w4);
            if (termSec && heroLambda > 0.0f) {
                heroLambda = -heroLambda;
                newBeta4 = TerminateSecondary4(newBeta4);
            }
        } else {
            float cosTerm = cs.isDelta ? fabsf(cs.wiLocal.z) : fabsf(Dot(ns, wiWorld));
            Vec3f nb = beta * cs.f * (cosTerm / cs.pdfFwd);
            newBeta4 = make_float4(nb.x, nb.y, nb.z, 0.0f);
        }
        if (!IsFinite4(newBeta4) || MaxComponent4(newBeta4) <= 0.0f) continue;

        if (static_cast<int>(surfDepth) >= rrStartDepth) {
            float qProb = fminf(0.95f, MaxComponent4(newBeta4));
            float uRR =
                SampleQmc1D(sampleKey, qmc.SpecialRr(), HashCombine(seed, 0x165667B1u), samplerCfg);
            if (uRR >= qProb) continue;
            newBeta4 = Scale4(newBeta4, 1.0f / fmaxf(qProb, 1e-4f));
        }

        Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
        bool twoSidedBounce = (cFlags & kClosureFlagHasTransmission) != 0u;
        uint32_t nextFlags =
            (cs.isDelta ? kPixelFlagSpecular : 0u) | (twoSidedBounce ? kPixelFlagTwoSided : 0u);
        bool isDiffuseLobe = cs.isDiffuse || ((cs.lobeFlags & kLobeFlagDiffuse) != 0u);
        uint8_t nextVisMask =
            cs.isTransmission ? kVisTransmission : (isDiffuseLobe ? kVisDiffuse : kVisGlossy);
        uint32_t nextPathState = 0u;
        if (q.pathState != nullptr || NeedsPathStateTracking(bounceCtrl)) {
            bool isNonSpec = isDiffuseLobe ||
                             (!cs.isDelta && cs.sampledRoughness >= kPathRegularizeMinRoughness);
            uint8_t lpeBounceSym =
                ClassifyBsdfLpeSymbol(cs.isDelta, isDiffuseLobe, cs.isTransmission);
            if (!AdvancePathBounceStateDev(
                    bounceCtrl, q.pathState, i,
                    PackBounceAdvanceMeta(nextVisMask, lpeBounceSym, isNonSpec), passFilm,
                    &nextPathState)) {
                continue;
            }
        }
        uint32_t nextDepthState = WithRayVisMask(IncrementSurfaceDepth(depthState), nextVisMask);
        float outSpread = cs0 + (cs.isDelta ? 0.0f : aovRough * 0.25f);
        uint32_t bounceObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
        uint32_t dstIdx =
            PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(newBeta4), ns,
                        cs.pdfFwd, pix, nextFlags, medRef, nextDepthState, cw, outSpread, rayT,
                        heroLambda, newBeta4.w, nextPathState, bounceObjId);
        if (nextRays.rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
            StoreConeRayDiffDev(nextRays.rayDiff, dstIdx, p, wiWorld, cw, outSpread);
        }
    }
}

template <bool kSpectral>
__global__ __launch_bounds__(128, 2) void SampleLayeredClosureBounceKernel(
    const SpecialClosureViews* __restrict__ views, uint32_t depth, uint32_t sampleIdx, int maxDepth,
    int rrStartDepth) {
    const DeviceSceneView& scene = views->scene;
    const ClosureQueues::View& queues = views->queues;
    uint32_t activeWidth = views->film.activeWidth;
    uint32_t samplerCfg = views->film.samplerCfg;
    const ClosureQueue::View& q = queues.special;
    if (q.count == nullptr || q.closureVecs == nullptr) return;
    uint32_t rawCount = *q.count;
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

        uint32_t pix = q.pixelIdx[i];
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

        QmcBounceDims qmc = QmcBounce(depth);
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, activeWidth, sampleIdx, samplerCfg);
        Vec2f uBsdf = SampleQmc2D(sampleKey, qmc.Bsdf(), seed, samplerCfg);
        float uChoice =
            SampleQmc1D(sampleKey, qmc.Choice(), HashCombine(seed, 0x27D4EB2Du), samplerCfg);

        uint32_t layerSeed = HashCombine(seed, sampleIdx * 0x9E3779B9u + 0x517CC1B7u);
        ClosureSample cs{};
        float4 w4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        bool termSec = false;
        SampleClosureLayeredInlineDev<kSpectral>(scene, queues, i, woLocal, uBsdf, uChoice,
                                                 heroLambda, layerSeed, &cs, &w4, &termSec);
        FinishLayeredBounceSoADev<kSpectral>(views, i, depth, sampleIdx, rrStartDepth, &cs, w4,
                                             termSec);
    }
}

__global__ __launch_bounds__(128, 4) void ResolveMixMaterialsKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
    uint32_t activeWidth, uint32_t samplerCfg) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u || scene.materials == nullptr || scene.materialExt == nullptr) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t matIdFlags = q.matIdFlags[i];
        uint32_t matId = matIdFlags & kMatIdMask;
        if (static_cast<MaterialType>(scene.materials[matId].type) != MaterialType::kMix) {
            continue;
        }
        uint32_t pix = q.pixelIdx[i];
        QmcBounceDims qmc = QmcBounce(depth);
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, activeWidth, sampleIdx, samplerCfg);

        matId = ResolveMixMaterialIdQmcDev(scene, q, i, matId, sampleKey, qmc, seed, samplerCfg);
        q.matIdFlags[i] = (matIdFlags & ~kMatIdMask) | (matId & kMatIdMask);
    }
}

struct SssExitState {
    bool doExitNee = false;
    bool doBounce = false;
    bool isBurleyExit = false;
    bool exitIsDelta = false;
    bool popSssOnExit = false;
    Vec3f exitBeta{0.0f};
    float exitBetaW = 0.0f;
    Vec3f bounceBeta{0.0f};
    float bounceBetaW = 0.0f;
    Normal3f nSurf{};
    Normal3f ngSurf{};
    Frame exitFrame{};
    Vec3f rwWoLocal = Vec3f(0.0f, 0.0f, 1.0f);
    Vec3f exitWiWorld = Vec3f(0.0f, 0.0f, 1.0f);
    float exitPdf = 1.0f;
    float exitEtaIn = 1.5f;
    float exitEtaOut = 1.0f;
    float burleyCNorm = 1.0f;

    PBRT_D float4 ExitBeta4() const {
        return make_float4(exitBeta.x, exitBeta.y, exitBeta.z, exitBetaW);
    }
    PBRT_D void SetExitBeta4(float4 v) {
        exitBeta = Vec3f(v.x, v.y, v.z);
        exitBetaW = v.w;
    }
    PBRT_D void SetBounceBeta4(float4 v) {
        bounceBeta = Vec3f(v.x, v.y, v.z);
        bounceBetaW = v.w;
    }
};

PBRT_D void EvalBurleySssProbeStepDev(
    const DeviceSceneView& scene, const SubsurfaceWalkQueue::View& sq, uint32_t i,
    const GpuMaterial& mat, const Point3f& p, const Normal3f& ng, const Normal3f& ns,
    const Point3f& entryP, const Normal3f& entryN, const Vec3f& albEntry, const Vec3f& mfpEntry,
    float4 beta4, float heroLambda, int activeCh, const MediumStackRef& medRef, uint32_t sampleKey,
    QmcSssDims sssQmc, uint32_t seed, uint32_t samplerCfg, SssExitState* out) {
    Vec3f albEff = albEntry;
    if (mat.albedoTexId >= 0 && scene.textureCount > 0u &&
        static_cast<uint32_t>(mat.albedoTexId) < scene.textureCount) {
        float4 t = SampleTexGradDev(scene, mat.albedoTexId, sq.sssExitUvX[i], sq.sssExitUvY[i],
                                    MakeIsoUvGrad(sq.sssConeFootprint[i]));
        Vec3f albExit = ClampVec(mat.albedo * Vec3f(t.x, t.y, t.z), 0.0f, 1.0f);
        albEff = Vec3f(sqrtf(fmaxf(0.0f, albEntry.x * albExit.x)),
                       sqrtf(fmaxf(0.0f, albEntry.y * albExit.y)),
                       sqrtf(fmaxf(0.0f, albEntry.z * albExit.z)));
    }

    float4 d4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 albEff4 = make_float4(albEff.x, albEff.y, albEff.z, 0.0f);
    if (heroLambda == 0.0f) {
        d4 = make_float4(fmaxf(1e-4f, mfpEntry.x) / BurleyScalingFactor(albEntry.x),
                         fmaxf(1e-4f, mfpEntry.y) / BurleyScalingFactor(albEntry.y),
                         fmaxf(1e-4f, mfpEntry.z) / BurleyScalingFactor(albEntry.z), 0.0f);
    } else {
        float4 albEnt4 = EvalRgbOrSpd4(scene, albEntry, -1, heroLambda);
        float4 mfp4 = EvalRgbOrSpd4(scene, mfpEntry, -1, heroLambda);
        albEff4 = EvalRgbOrSpd4(scene, albEff, -1, heroLambda);
        d4 = make_float4(
            fmaxf(1e-4f, mfp4.x) / BurleyScalingFactor(albEnt4.x),
            (activeCh > 1) ? (fmaxf(1e-4f, mfp4.y) / BurleyScalingFactor(albEnt4.y)) : 1.0f,
            (activeCh > 2) ? (fmaxf(1e-4f, mfp4.z) / BurleyScalingFactor(albEnt4.z)) : 1.0f,
            (activeCh > 3) ? (fmaxf(1e-4f, mfp4.w) / BurleyScalingFactor(albEnt4.w)) : 1.0f);
    }

    Vec3f dp = p - entryP;
    float r2 = Dot(dp, dp);
    float r3d = sqrtf(fmaxf(0.0f, r2));
    Frame ef = Frame::FromZ(entryN);
    const Vec3f axes[3] = {ef.z, ef.x, ef.y};
    const float axisP[3] = {0.5f, 0.25f, 0.25f};
    float invK = 1.0f / static_cast<float>(activeCh);
    float pdfTotal = 0.0f;
    for (int a = 0; a < 3; ++a) {
        float proj = Dot(dp, axes[a]);
        float rProj = sqrtf(fmaxf(0.0f, r2 - proj * proj));
        float cosAxis = fabsf(Dot(ns, axes[a]));
        if (cosAxis <= 1e-6f) continue;
        float avgR = EvalBurleyDiffusionProfile(rProj, d4.x);
        if (activeCh > 1) avgR += EvalBurleyDiffusionProfile(rProj, d4.y);
        if (activeCh > 2) avgR += EvalBurleyDiffusionProfile(rProj, d4.z);
        if (activeCh > 3) avgR += EvalBurleyDiffusionProfile(rProj, d4.w);
        pdfTotal += axisP[a] * cosAxis * (avgR * invK);
    }
    if (pdfTotal <= 1e-10f) return;

    float invPdf = 1.0f / pdfTotal;
    float4 sp4 = make_float4(
        albEff4.x * EvalBurleyDiffusionProfile(r3d, d4.x) * invPdf,
        (activeCh > 1) ? (albEff4.y * EvalBurleyDiffusionProfile(r3d, d4.y) * invPdf) : 0.0f,
        (activeCh > 2) ? (albEff4.z * EvalBurleyDiffusionProfile(r3d, d4.z) * invPdf) : 0.0f,
        (activeCh > 3) ? (albEff4.w * EvalBurleyDiffusionProfile(r3d, d4.w) * invPdf) : 0.0f);
    float4 exitBeta4 = Mul4(beta4, sp4);
    if (!IsFinite4(exitBeta4) || MaxComponent4(exitBeta4) <= 0.0f) return;
    out->SetExitBeta4(exitBeta4);

    out->exitEtaOut =
        ResolveIncidentEtaFast(LoadTopDielectricMatIdRef(medRef, scene.materials), scene.materials);
    out->popSssOnExit = false;
    float etaRel = fmaxf(1.001f, mat.eta) / fmaxf(1e-4f, out->exitEtaOut);
    out->burleyCNorm = fmaxf(0.05f, 1.0f - 2.0f * BurleyFresnelMoment1(1.0f / etaRel));
    out->nSurf = ns;
    out->ngSurf = ng;
    out->exitFrame = Frame::FromZ(out->nSurf);

    Vec2f uBounce =
        SampleQmc2D(sampleKey, sssQmc.Direction(), HashCombine(seed, 0x7F4A7C15u), samplerCfg);
    Vec3f wiLocal = SampleCosineHemisphere(uBounce);
    float exitF = FresnelDielectric(wiLocal.z, 1.0f, etaRel);
    out->SetBounceBeta4(Scale4(exitBeta4, (1.0f - exitF) / out->burleyCNorm));
    out->exitWiWorld = Normalize(out->exitFrame.ToWorld(wiLocal));
    out->exitPdf = CosineHemispherePdf(wiLocal.z);
    out->exitIsDelta = false;
    out->isBurleyExit = true;
    out->doExitNee = true;
    out->doBounce = true;
}

PBRT_D bool StepRandomWalkSssDev(
    const DeviceSceneView& scene, const SubsurfaceWalkQueue::View& sq, uint32_t i,
    const GpuMaterial& mat, uint32_t sssObjId, uint32_t sssMatId, uint32_t pix, const Point3f& p,
    float hitT, const Vec3f& wo, const Point3f& entryP, uint32_t entryNOct, const Normal3f& entryN,
    const Vec3f& albEntry, const Vec3f& mfpEntry, float4 beta4, float heroLambda, int activeCh,
    uint32_t sssStep, int rrStartDepth, const MediumStackRef& medRef, uint32_t depthState,
    float rayTime, uint32_t curPathState, uint32_t sampleKey, QmcSssDims sssQmc, uint32_t seed,
    uint32_t samplerCfg, const SssRayQueue::View& nextSssRays, float4* newBeta4Out) {
    uint32_t sssMode = kSssModeRandomWalkDwivedi;
    float dwivediW = 0.5f;
    const GpuMaterialExt* me = LookupMaterialExtPtr(scene.materialExt, mat.flags, sssMatId);
    if (me != nullptr) {
        sssMode = me->sssMode;
        dwivediW = (sssMode == kSssModeRandomWalkDwivedi) ? me->sssDwivediWeight : 0.0f;
    }
    if (sssMode != kSssModeRandomWalkDwivedi) dwivediW = 0.0f;

    float4 sigmaT4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sigmaS4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float alphaMean = 0.0f;
    float etaSssInv = fmaxf(1.0f, mat.eta);
    if (heroLambda == 0.0f) {
        Vec3f mfpSafe = Max(mfpEntry, Vec3f(1e-4f));
        Vec3f sigT = Vec3f(1.0f) / mfpSafe;
        Vec3f aSss(InvertSssAlbedoChiangEta(albEntry.x, etaSssInv),
                   InvertSssAlbedoChiangEta(albEntry.y, etaSssInv),
                   InvertSssAlbedoChiangEta(albEntry.z, etaSssInv));
        Vec3f sigS = aSss * sigT;
        sigmaT4 = make_float4(sigT.x, sigT.y, sigT.z, 0.0f);
        sigmaS4 = make_float4(sigS.x, sigS.y, sigS.z, 0.0f);
        alphaMean = (aSss.x + aSss.y + aSss.z) * (1.0f / 3.0f);
    } else {
        float4 alb4 = EvalRgbOrSpd4(scene, albEntry, -1, heroLambda);
        float4 mfp4 = EvalRgbOrSpd4(scene, mfpEntry, -1, heroLambda);
        sigmaT4 = make_float4(1.0f / fmaxf(1e-4f, mfp4.x),
                              (heroLambda < 0.0f) ? 0.0f : (1.0f / fmaxf(1e-4f, mfp4.y)),
                              (heroLambda < 0.0f) ? 0.0f : (1.0f / fmaxf(1e-4f, mfp4.z)),
                              (heroLambda < 0.0f) ? 0.0f : (1.0f / fmaxf(1e-4f, mfp4.w)));
        float4 a4 = InvertSssAlbedoChiangEta4(alb4, etaSssInv, heroLambda < 0.0f);
        sigmaS4 = Mul4(a4, sigmaT4);
        alphaMean = (heroLambda < 0.0f) ? a4.x : (0.25f * (a4.x + a4.y + a4.z + a4.w));
    }

    float nu0 = 2.0f;
    if (dwivediW > 0.0f && alphaMean > 0.75f) {
        float gClamped = Clamp(mat.sssAnisotropy, -0.95f, 0.95f);
        float alphaPrime =
            Clamp(alphaMean * (1.0f - gClamped) / fmaxf(1e-4f, 1.0f - alphaMean * gClamped), 0.75f,
                  0.9995f);
        nu0 = ComputeDwivediNu0(alphaPrime);
    } else {
        dwivediW = 0.0f;
    }

    float uStratDist = SampleQmc1D(sampleKey, sssQmc.StratDist(), seed, samplerCfg);
    float uChan = SampleQmc1D(sampleKey, sssQmc.Channel(), seed, samplerCfg);
    float uDist = SampleQmc1D(sampleKey, sssQmc.Distance(), seed, samplerCfg);

    float cosToEntry = Dot(-wo, entryN);
    SssDistanceSample ds = SampleSssDistanceMIS(sigmaT4, sigmaS4, beta4, hitT, cosToEntry, nu0,
                                                dwivediW, activeCh, uStratDist, uChan, uDist);
    float4 newBeta4 = Mul4(beta4, ds.Weight4());
    if (!IsFinite4(newBeta4) || MaxComponent4(newBeta4) <= 0.0f) return false;

    if (ds.scattered) {
        Point3f pWalk = p + wo * (hitT - ds.t);
        float uStratDir =
            SampleQmc1D(sampleKey, sssQmc.StratDir(), HashCombine(seed, 0x27D4EB2Du), samplerCfg);
        Vec2f uDir =
            SampleQmc2D(sampleKey, sssQmc.Direction(), HashCombine(seed, 0x7F4A7C15u), samplerCfg);
        float dirW = 1.0f;
        Vec3f wiWorld = SampleSssDirectionMIS(wo, mat.sssAnisotropy, entryN, nu0, dwivediW,
                                              uStratDir, uDir, &dirW);
        newBeta4 = Scale4(newBeta4, dirW);
        if (!IsFinite4(newBeta4) || MaxComponent4(newBeta4) <= 0.0f) return false;

        uint32_t rrStep = (rrStartDepth > 4) ? static_cast<uint32_t>(rrStartDepth * 4) : 16u;
        if (sssStep >= rrStep) {
            float qProb = fminf(0.95f, MaxComponent4(newBeta4) * (mat.eta * mat.eta));
            float uRR =
                SampleQmc1D(sampleKey, sssQmc.Rr(), HashCombine(seed, 0x165667B1u), samplerCfg);
            if (uRR >= qProb) return false;
            newBeta4 = Scale4(newBeta4, 1.0f / fmaxf(qProb, 1e-4f));
        }

        PushSssRay(nextSssRays, Ray(pWalk, wiWorld, kInfinity), entryP, entryNOct, albEntry,
                   mfpEntry, BetaVec3(newBeta4), sssObjId, sssMatId, 0u, pix, medRef, depthState,
                   sq.coneWidth[i], sq.coneSpread[i], rayTime, heroLambda, newBeta4.w,
                   curPathState);
        return false;
    }

    *newBeta4Out = newBeta4;
    return true;
}

PBRT_D void EvalRandomWalkBoundaryExitDev(
    const DeviceSceneView& scene, const SubsurfaceWalkQueue::View& sq, uint32_t i,
    const GpuMaterial& mat, uint32_t sssObjId, uint32_t sssMatId, uint32_t pix, const Point3f& p,
    float errDist, const Vec3f& wo, const Normal3f& ng, const Normal3f& ns, const Point3f& entryP,
    uint32_t entryNOct, const Vec3f& albEntry, const Vec3f& mfpEntry, float4 newBeta4,
    float heroLambda, const MediumStackRef& medRef, uint32_t depthState, float rayTime,
    uint32_t curPathState, uint32_t sampleKey, QmcSssDims sssQmc, uint32_t seed,
    uint32_t samplerCfg, const SssRayQueue::View& nextSssRays, SssExitState* out) {
    Normal3f nIn = (Dot(ng, wo) < 0.0f) ? -ng : ng;
    Normal3f nsIn = (Dot(ns, nIn) < 0.0f) ? -ns : ns;
    {
        MediumStack curSt = LoadMediumStack(sq.medStackIds, sq.medStackMeta, sq.capacity, i);
        MediumStack popped = RemoveMediumEntry(curSt, sssMatId, false);
        out->exitEtaOut = ResolveIncidentEta(popped, scene.materials);
    }
    out->popSssOnExit = true;
    out->exitEtaIn = fmaxf(1.001f, mat.eta);
    out->exitFrame = Frame::FromZ(nsIn);
    out->rwWoLocal = out->exitFrame.ToLocal(wo);
    out->nSurf = -nsIn;
    out->ngSurf = -nIn;

    bool isRoughExit = (mat.roughness >= 0.005f || mat.roughnessV >= 0.005f);
    Vec2f uMicro =
        SampleQmc2D(sampleKey, sssQmc.Direction(), HashCombine(seed, 0x7F4A7C15u), samplerCfg);
    float uExitF =
        SampleQmc1D(sampleKey, sssQmc.ExitFresnel(), HashCombine(seed, 0x27D4EB2Du), samplerCfg);
    SssBoundarySample bs = SampleSssBoundary(out->rwWoLocal, mat.roughness, mat.roughnessV,
                                             out->exitEtaIn, out->exitEtaOut, uMicro, uExitF);

    float4 exitBeta4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (isRoughExit || (bs.valid && bs.isTransmission)) {
        exitBeta4 = newBeta4;
        if (mat.albedoTexId >= 0 && scene.textureCount > 0u &&
            static_cast<uint32_t>(mat.albedoTexId) < scene.textureCount) {
            float4 t = SampleTexGradDev(scene, mat.albedoTexId, sq.sssExitUvX[i], sq.sssExitUvY[i],
                                        MakeIsoUvGrad(sq.sssConeFootprint[i]));
            Vec3f albExit = ClampVec(mat.albedo * Vec3f(t.x, t.y, t.z), 0.0f, 1.0f);
            if (heroLambda == 0.0f) {
                Vec3f ratio(Clamp(sqrtf(albExit.x / fmaxf(0.05f, albEntry.x)), 0.0f, 2.0f),
                            Clamp(sqrtf(albExit.y / fmaxf(0.05f, albEntry.y)), 0.0f, 2.0f),
                            Clamp(sqrtf(albExit.z / fmaxf(0.05f, albEntry.z)), 0.0f, 2.0f));
                exitBeta4 = make_float4(exitBeta4.x * ratio.x, exitBeta4.y * ratio.y,
                                        exitBeta4.z * ratio.z, 0.0f);
            } else {
                float4 aEnt4 = EvalRgbOrSpd4(scene, albEntry, -1, heroLambda);
                float4 aExt4 = EvalRgbOrSpd4(scene, albExit, -1, heroLambda);
                float4 r4 = make_float4(
                    Clamp(sqrtf(fmaxf(0.0f, aExt4.x) / fmaxf(0.05f, aEnt4.x)), 0.0f, 2.0f),
                    (heroLambda < 0.0f)
                        ? 0.0f
                        : Clamp(sqrtf(fmaxf(0.0f, aExt4.y) / fmaxf(0.05f, aEnt4.y)), 0.0f, 2.0f),
                    (heroLambda < 0.0f)
                        ? 0.0f
                        : Clamp(sqrtf(fmaxf(0.0f, aExt4.z) / fmaxf(0.05f, aEnt4.z)), 0.0f, 2.0f),
                    (heroLambda < 0.0f)
                        ? 0.0f
                        : Clamp(sqrtf(fmaxf(0.0f, aExt4.w) / fmaxf(0.05f, aEnt4.w)), 0.0f, 2.0f));
                exitBeta4 = Mul4(exitBeta4, r4);
            }
        }
        out->SetExitBeta4(exitBeta4);
        if (isRoughExit && IsFinite4(exitBeta4) && MaxComponent4(exitBeta4) > 0.0f) {
            out->isBurleyExit = false;
            out->doExitNee = true;
        }
    }

    if (bs.valid && bs.weight > 0.0f) {
        if (!bs.isTransmission) {
            Vec3f wiWorld = Normalize(out->exitFrame.ToWorld(bs.wiLocal));
            float4 reflBeta4 = Scale4(newBeta4, bs.weight);
            if (IsFinite4(reflBeta4) && MaxComponent4(reflBeta4) > 0.0f) {
                Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
                PushSssRay(nextSssRays, Ray(nextOrig, wiWorld, kInfinity), entryP, entryNOct,
                           albEntry, mfpEntry, BetaVec3(reflBeta4), sssObjId, sssMatId, 0u, pix,
                           medRef, depthState, sq.coneWidth[i], sq.coneSpread[i], rayTime,
                           heroLambda, reflBeta4.w, curPathState);
            }
        } else {
            float4 bounceBeta4 = Scale4(exitBeta4, bs.weight);
            out->SetBounceBeta4(bounceBeta4);
            out->exitWiWorld = Normalize(out->exitFrame.ToWorld(bs.wiLocal));
            out->exitPdf = bs.pdf;
            out->exitIsDelta = bs.isDelta;
            if (IsFinite4(bounceBeta4) && MaxComponent4(bounceBeta4) > 0.0f) {
                out->doBounce = true;
            }
        }
    }
}

PBRT_D void EvalSssExitNeeDev(const DeviceSceneView& scene, const SubsurfaceWalkQueue::View& sq,
                              const ShadowRayQueue::View& shadowQ, const GpuPassFilmView* passFilm,
                              uint32_t i, const GpuMaterial& mat, uint32_t sssObjId,
                              uint32_t sssMatId, uint32_t pix, const Point3f& p, float errDist,
                              uint32_t surfDepth, float indirectClamp, float rayTime,
                              float heroLambda, const MediumStackRef& medRef, uint32_t curPathState,
                              uint32_t sampleKey, QmcSssDims sssQmc, uint32_t seed,
                              uint32_t samplerCfg, const SssExitState& st) {
    Vec2f uNeeDir =
        SampleQmc2D(sampleKey, sssQmc.ExitNeePos(), HashCombine(seed, 0xA24BAED4u), samplerCfg);
    float uPick =
        SampleQmc1D(sampleKey, sssQmc.ExitNeePick(), HashCombine(seed, 0x9E3779B9u), samplerCfg);
    UnifiedNeeSample nee =
        SampleUnifiedLightNEE(scene, p, errDist, st.ngSurf, st.nSurf, true, uPick, uNeeDir,
                              heroLambda != 0.0f, rayTime, heroLambda, kVisSss, sssObjId);
    if (!nee.valid) return;
    float cosSurf = fmaxf(0.0f, Dot(st.nSurf, nee.wi));
    if (cosSurf <= 0.0f) return;

    float fExit = 0.0f;
    float bsdfPdf = 0.0f;
    if (st.isBurleyExit) {
        float etaRel = fmaxf(1.001f, mat.eta) / fmaxf(1e-4f, st.exitEtaOut);
        fExit = (1.0f - FresnelDielectric(cosSurf, 1.0f, etaRel)) / (st.burleyCNorm * kPi);
        bsdfPdf = CosineHemispherePdf(cosSurf);
    } else {
        Vec3f wiLocal = st.exitFrame.ToLocal(nee.wi);
        if (wiLocal.z < -1e-6f) {
            fExit = EvalSssBoundary(st.rwWoLocal, wiLocal, mat.roughness, mat.roughnessV,
                                    st.exitEtaIn, st.exitEtaOut, &bsdfPdf);
        }
    }
    if (fExit <= 0.0f || (!nee.isDelta && bsdfPdf <= 1e-6f)) return;

    float misW = nee.isDelta ? 1.0f : PowerHeuristic(1, nee.pdf, 1, bsdfPdf);
    float scalarW = fExit * cosSurf * misW / nee.pdf;
    float4 ld4{};
    if (!EvalScalarNeeShadowLd4(scene, nee.radiance, nee.radianceW, nee.spdId, nee.hasTexScale,
                                st.ExitBeta4(), scalarW, surfDepth > 0u, indirectClamp, heroLambda,
                                &ld4)) {
        return;
    }

    uint32_t shadowPix = (surfDepth == 0u) ? (pix | kShadowFlagDirect) : pix;
    if (st.popSssOnExit) {
        MediumStack curSt = LoadMediumStack(sq.medStackIds, sq.medStackMeta, sq.capacity, i);
        MediumStack popped = RemoveMediumEntry(curSt, sssMatId, false);
        PushShadowRay(shadowQ, Ray(nee.shadowOrig, nee.wi, nee.tMax), BetaVec3(ld4), shadowPix,
                      rayTime, heroLambda, ld4.w, popped, curPathState, scene.passRes,
                      scene.infiniteLightCount, nee.packedShadowLight, passFilm,
                      kLpeTransmitDiffuse);
    } else {
        PushShadowRay(shadowQ, Ray(nee.shadowOrig, nee.wi, nee.tMax), BetaVec3(ld4), shadowPix,
                      rayTime, heroLambda, ld4.w, medRef, curPathState, scene.passRes,
                      scene.infiniteLightCount, nee.packedShadowLight, passFilm,
                      kLpeTransmitDiffuse);
    }
}

PBRT_D void PushSssExitBounceDev(const SubsurfaceWalkQueue::View& sq,
                                 const RayQueue::View& nextRays, const GpuPassFilmView* passFilm,
                                 uint32_t i, uint32_t sssObjId, uint32_t sssMatId, uint32_t pix,
                                 const Point3f& p, float errDist, uint32_t depthState,
                                 float rayTime, float heroLambda, const MediumStackRef& medRef,
                                 uint32_t curPathState, const SssExitState& st) {
    Point3f nextOrig = OffsetRayOriginDist(p, errDist, st.ngSurf, st.exitWiWorld);
    uint32_t nextDepthState = WithRayVisMask(IncrementSurfaceDepth(depthState),
                                             st.exitIsDelta ? kVisGlossy : kVisDiffuse);
    float outSpread = sq.coneSpread[i] + (st.exitIsDelta ? 0.0f : 0.15f);
    uint32_t dstIdx = 0xFFFFFFFFu;
    uint32_t exitPathState = SetPathNonSpecular(curPathState);
    if (passFilm != nullptr && (passFilm->passAovFlags & kPassAovLpe) != 0u &&
        passFilm->lpeDfa != nullptr) {
        exitPathState =
            WithLpeState(exitPathState, StepLpeDfa(passFilm->lpeDfa, UnpackLpeState(curPathState),
                                                   kLpeTransmitDiffuse));
    }
    if (st.popSssOnExit) {
        MediumStack curSt = LoadMediumStack(sq.medStackIds, sq.medStackMeta, sq.capacity, i);
        MediumStack popped = RemoveMediumEntry(curSt, sssMatId, false);
        dstIdx = PushNextRay(nextRays, Ray(nextOrig, st.exitWiWorld, kInfinity), st.bounceBeta,
                             st.nSurf, st.exitPdf, pix, st.exitIsDelta ? kPixelFlagSpecular : 0u,
                             popped, nextDepthState, sq.coneWidth[i], outSpread, rayTime,
                             heroLambda, st.bounceBetaW, exitPathState, sssObjId);
    } else {
        dstIdx = PushNextRay(nextRays, Ray(nextOrig, st.exitWiWorld, kInfinity), st.bounceBeta,
                             st.nSurf, st.exitPdf, pix, st.exitIsDelta ? kPixelFlagSpecular : 0u,
                             medRef, nextDepthState, sq.coneWidth[i], outSpread, rayTime,
                             heroLambda, st.bounceBetaW, exitPathState, sssObjId);
    }
    if (nextRays.rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
        StoreConeRayDiffDev(nextRays.rayDiff, dstIdx, p, st.exitWiWorld, sq.coneWidth[i],
                            outSpread);
    }
}

__global__ __launch_bounds__(128, 2) void StepSubsurfaceKernel(
    const DeviceSceneView* __restrict__ scenePtr, SubsurfaceWalkQueue::View sq, uint32_t depth,
    uint32_t sssStep, uint32_t sampleIdx, int rrStartDepth, float indirectClamp,
    SssRayQueue::View nextSssRays, RayQueue::View nextRays, ShadowRayQueue::View shadowQ,
    uint32_t frameWidth, uint32_t samplerCfg, uint32_t bounceCtrl,
    const GpuPassFilmView* passFilm) {
    const DeviceSceneView& scene = *scenePtr;
    (void)bounceCtrl;
    uint32_t rawCount = *sq.count;
    uint32_t count = (rawCount < sq.capacity) ? rawCount : sq.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t pix = sq.pixelIdx[i];
        Point3f p(sq.px[i], sq.py[i], sq.pz[i]);
        float hitT = sq.hitDist[i];
        float errDist = sq.errDist[i];
        Vec3f wo = DecodeOctUnit(sq.woOct[i]);
        Normal3f ng = DecodeOctNormal(sq.ngOct[i]);
        Normal3f ns = DecodeOctNormal(sq.nsOct[i]);
        Point3f entryP(sq.entryPx[i], sq.entryPy[i], sq.entryPz[i]);
        uint32_t entryNOct = sq.sssEntryNOct[i];
        Normal3f entryN = DecodeOctNormal(entryNOct);
        Vec3f albEntry(sq.sssAlbR[i], sq.sssAlbG[i], sq.sssAlbB[i]);
        Vec3f mfpEntry(sq.sssMfpR[i], sq.sssMfpG[i], sq.sssMfpB[i]);
        Vec3f beta(sq.betaR[i], sq.betaG[i], sq.betaB[i]);
        uint32_t sssObjId = sq.sssObjId[i];
        uint32_t sssMatId = sq.sssMatId[i];
        uint32_t sssFlags = sq.sssFlags[i];
        MediumStackRef medRef{sq.medStackIds, sq.medStackMeta, sq.capacity, i};
        uint32_t depthState =
            (sq.rayDepthState != nullptr) ? sq.rayDepthState[i] : PackRayDepthState(depth, 0u);
        uint32_t surfDepth = UnpackSurfaceDepth(depthState);
        float rayTime = (sq.rayTime != nullptr) ? sq.rayTime[i] : 0.0f;
        float heroLambda = (sq.heroLambda != nullptr) ? sq.heroLambda[i] : 0.0f;
        float betaW = (sq.betaW != nullptr) ? sq.betaW[i] : 0.0f;
        float4 beta4 = MakeBeta4(beta, betaW);
        uint32_t curPathState = (sq.pathState != nullptr) ? sq.pathState[i] : 0u;
        const GpuMaterial& mat = scene.materials[sssMatId];

        uint32_t seed = HashCombine(
            pix, HashCombine(depth * 0x9E3779B9u + 0x517CC1B7u, sssStep * 0x85EBCA6Bu + 1u));
        uint32_t sampleKey = ComputeSampleKey(pix, frameWidth, sampleIdx, samplerCfg);
        QmcSssDims sssQmc = QmcSss(depth, sssStep);
        int activeCh = (heroLambda == 0.0f) ? 3 : ((heroLambda < 0.0f) ? 1 : 4);

        SssExitState st{};
        st.nSurf = ns;
        st.ngSurf = ng;
        st.exitFrame = Frame::FromZ(ns);
        st.exitEtaIn = fmaxf(1.001f, mat.eta);

        if ((sssFlags & kSssFlagBurleyProbe) != 0u) {
            EvalBurleySssProbeStepDev(scene, sq, i, mat, p, ng, ns, entryP, entryN, albEntry,
                                      mfpEntry, beta4, heroLambda, activeCh, medRef, sampleKey,
                                      sssQmc, seed, samplerCfg, &st);
        } else {
            float4 newBeta4{};
            if (!StepRandomWalkSssDev(scene, sq, i, mat, sssObjId, sssMatId, pix, p, hitT, wo,
                                      entryP, entryNOct, entryN, albEntry, mfpEntry, beta4,
                                      heroLambda, activeCh, sssStep, rrStartDepth, medRef,
                                      depthState, rayTime, curPathState, sampleKey, sssQmc, seed,
                                      samplerCfg, nextSssRays, &newBeta4)) {
                continue;
            }
            EvalRandomWalkBoundaryExitDev(
                scene, sq, i, mat, sssObjId, sssMatId, pix, p, errDist, wo, ng, ns, entryP,
                entryNOct, albEntry, mfpEntry, newBeta4, heroLambda, medRef, depthState, rayTime,
                curPathState, sampleKey, sssQmc, seed, samplerCfg, nextSssRays, &st);
        }

        if (!st.doExitNee && !st.doBounce) continue;

        if (st.doExitNee && SceneHasAnyLight(scene)) {
            EvalSssExitNeeDev(scene, sq, shadowQ, passFilm, i, mat, sssObjId, sssMatId, pix, p,
                              errDist, surfDepth, indirectClamp, rayTime, heroLambda, medRef,
                              curPathState, sampleKey, sssQmc, seed, samplerCfg, st);
        }
        if (st.doBounce) {
            PushSssExitBounceDev(sq, nextRays, passFilm, i, sssObjId, sssMatId, pix, p, errDist,
                                 depthState, rayTime, heroLambda, medRef, curPathState, st);
        }
    }
}

void LaunchResolveMixMaterials(uint32_t grid, DeviceSceneView scene, MaterialEvalQueue::View q,
                               uint32_t depth, uint32_t sampleIdx, uint32_t filmWidth,
                               uint32_t samplerCfg, cudaStream_t stream) {
    ResolveMixMaterialsKernel<<<grid, kBlockSize, 0, stream>>>(scene, q, depth, sampleIdx,
                                                               filmWidth, samplerCfg);
    CUDA_CHECK_LAST();
}

void LaunchEvalSpecialClosuresNee(bool spectral, uint32_t grid, const DeviceSceneView& scene,
                                  ClosureQueue::View specialQ, const SpecialClosureViews* dViews,
                                  uint32_t depth, uint32_t sampleIdx, float indirectClamp,
                                  cudaStream_t stream) {
    if (spectral) {
        EvalHairSssClosureNeeKernel<true><<<grid, kBlockSize, 0, stream>>>(
            scene, specialQ, dViews, depth, sampleIdx, indirectClamp);
        CUDA_CHECK_LAST();
        EvalLayeredClosureNeeKernel<true>
            <<<grid, kBlockSize, 0, stream>>>(dViews, depth, sampleIdx, indirectClamp);
        CUDA_CHECK_LAST();
    } else {
        EvalHairSssClosureNeeKernel<false><<<grid, kBlockSize, 0, stream>>>(
            scene, specialQ, dViews, depth, sampleIdx, indirectClamp);
        CUDA_CHECK_LAST();
        EvalLayeredClosureNeeKernel<false>
            <<<grid, kBlockSize, 0, stream>>>(dViews, depth, sampleIdx, indirectClamp);
        CUDA_CHECK_LAST();
        EvalSpecialLayeredStackedNeeKernel<<<grid, kBlockSize, 0, stream>>>(
            dViews, depth, sampleIdx, indirectClamp);
        CUDA_CHECK_LAST();
    }
}

void LaunchSampleSpecialClosuresBounce(bool spectral, uint32_t grid, const DeviceSceneView& scene,
                                       ClosureQueue::View specialQ,
                                       const SpecialClosureViews* dViews, uint32_t depth,
                                       uint32_t sampleIdx, int maxDepth, int rrStartDepth,
                                       SssRayQueue::View sssRaysOut, cudaStream_t stream) {
    if (spectral) {
        SampleHairSssClosureBounceKernel<true><<<grid, kBlockSize, 0, stream>>>(
            scene, specialQ, dViews, depth, sampleIdx, maxDepth, rrStartDepth, sssRaysOut);
        CUDA_CHECK_LAST();
        SampleLayeredClosureBounceKernel<true>
            <<<grid, kBlockSize, 0, stream>>>(dViews, depth, sampleIdx, maxDepth, rrStartDepth);
        CUDA_CHECK_LAST();
    } else {
        SampleHairSssClosureBounceKernel<false><<<grid, kBlockSize, 0, stream>>>(
            scene, specialQ, dViews, depth, sampleIdx, maxDepth, rrStartDepth, sssRaysOut);
        CUDA_CHECK_LAST();
        SampleLayeredClosureBounceKernel<false>
            <<<grid, kBlockSize, 0, stream>>>(dViews, depth, sampleIdx, maxDepth, rrStartDepth);
        CUDA_CHECK_LAST();
    }
}

void LaunchStepSubsurface(uint32_t grid, const DeviceSceneView* dScene,
                          SubsurfaceWalkQueue::View walkQ, uint32_t depth, uint32_t sssStep,
                          uint32_t sampleIdx, int rrStartDepth, float indirectClamp,
                          SssRayQueue::View nextSssRays, RayQueue::View nextRays,
                          ShadowRayQueue::View shadowQ, uint32_t filmWidth, uint32_t samplerCfg,
                          uint32_t bounceCtrl, const GpuPassFilmView* passFilm,
                          cudaStream_t stream) {
    StepSubsurfaceKernel<<<grid, kBlockSize, 0, stream>>>(
        dScene, walkQ, depth, sssStep, sampleIdx, rrStartDepth, indirectClamp, nextSssRays,
        nextRays, shadowQ, filmWidth, samplerCfg, bounceCtrl, passFilm);
    CUDA_CHECK_LAST();
}

} // namespace kernels
} // namespace pbrt
