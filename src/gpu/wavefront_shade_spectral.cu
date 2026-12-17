#include "gpu/caustics_sms.cuh"
#include "gpu/path_guiding.cuh"
#include "gpu/restir_di.cuh"
#include "gpu/restir_gi.cuh"
#include "gpu/wavefront_common.cuh"
#include "gpu/wavefront_shade_common.cuh"
#include "lights/env_map.cuh"
#include "lights/light_eval.cuh"
#include "materials/closure.cuh"
#include "media/medium.cuh"
#include "sampling/sampler.cuh"
#include "spectral/spectral_eval.cuh"

namespace pbrt {
namespace kernels {

PBRT_D_NOINLINE void EvalStandardClosureSpectralFromSoADev(
    const DeviceSceneView* __restrict__ scene, const ClosureQueue::View* __restrict__ qPtr,
    uint32_t i, Vec3f woLocal, Vec3f wiLocal, float heroLambda, uint32_t etaIMatId,
    uint32_t etaTMatId, bool wantLpe, ClosureSpectralEvalResult* __restrict__ evOut,
    uint8_t* __restrict__ lpeSymOut) {
    SurfaceClosure c{};
    LoadClosureSoADev(*qPtr, i, &c);
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(heroLambda, &sw);
    ClosureSpectralContext sctx = MakeClosureSpectralContext(*scene, etaIMatId, etaTMatId);
    *evOut = EvalClosureStandardSpectral4Fwd(c, woLocal, wiLocal, sw, sctx);
    if (wantLpe && lpeSymOut != nullptr) {
        ClosureEvalContext ctx = ToClosureEvalContext(sctx);
        *lpeSymOut = ClassifyClosureNeeLpeSymbol(c, woLocal, wiLocal, ctx);
    }
}

PBRT_D_NOINLINE void SampleStandardClosureSpectralFromSoADev(
    const DeviceSceneView* __restrict__ scene, const ClosureQueue::View* __restrict__ qPtr,
    uint32_t i, Vec3f woLocal, Vec2f uBsdf, float uChoice, float heroLambda, uint32_t etaIMatId,
    uint32_t etaTMatId, ClosureSpectralSample* __restrict__ out) {
    SurfaceClosure c{};
    LoadClosureSoADev(*qPtr, i, &c);
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(heroLambda, &sw);
    ClosureSpectralContext sctx = MakeClosureSpectralContext(*scene, etaIMatId, etaTMatId);
    *out = SampleClosureStandardSpectral4Fwd(c, woLocal, uBsdf, uChoice, sw, sctx);
}

template <bool kRestirMode>
__global__ __launch_bounds__(128, 2) void EvalStandardClosuresNeeSpectralKernel(
    const StandardShadeViews* __restrict__ views, uint32_t depth, uint32_t sampleIdx, int maxDepth,
    float indirectClamp, PrimaryGBuffer::View restirGb, RestirBounceFlags restirFlags,
    GiSnapshotBuffer::CaptureView giCap) {
    if (views == nullptr) return;
    const ClosureQueue::View& q = views->closures;
    if (q.count == nullptr || q.closureVecs == nullptr) return;
    uint32_t rawCount = q.count[kClosureCounterTotal];
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    const DeviceSceneView& scene = views->scene;
    const RayQueue::View& nextRays = views->nextRays;
    const ShadowRayQueue::View& shadowQ = views->shadowQ;
    const FilmBuffer::View& film = views->film;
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
            if ((cFlags & (kClosureFlagHoldout | kClosureFlagShadowCatcher)) != 0u) {
                q.hitFlags[i] = hitFlags | kClosureHitFlagBounceDead;
                continue;
            }
            if ((hitFlags & kClosureHitFlagDeferredAlpha) != 0u && !isInterface) {
                AddFilmPrimaryAlpha(film, pix, 1.0f);
            }
        }

        if (isInterface) {
            HandleClosureInterfaceSoADev(&scene, &q, &nextRays, i, h0.y, depth, maxDepth);
            q.hitFlags[i] = hitFlags | kClosureHitFlagBounceDead;
            continue;
        }

        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];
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
                AccumulatePrimaryMaterialAov(film, pix, UnpackVec3FromUint4(h7), ns, wo,
                                             __uint_as_float(h6.z), __uint_as_float(h6.w));
            }
            Vec3f emitCol = UnpackVec3FromUint4(LoadClosureHeader8(q, i));
            uint32_t emitPs = (q.pathState != nullptr) ? q.pathState[i] : 0u;
            EmitEvaluatedColorRadiance(scene, emitCol, beta, betaW, heroLambda, surfDepth, pix,
                                       film, emitPs);
            q.hitFlags[i] = hitFlags | kClosureHitFlagBounceDead;
            continue;
        }

        if ((hitFlags & kClosureHitFlagFromAreaLight) == 0u) {
            Vec3f emitCol = UnpackVec3FromUint4(LoadClosureHeader8(q, i));
            if (Luminance(emitCol) > 0.0f) {
                uint32_t emitPs = (q.pathState != nullptr) ? q.pathState[i] : 0u;
                EmitEvaluatedColorRadiance(scene, emitCol, beta, betaW, heroLambda, surfDepth, pix,
                                           film, emitPs);
            }
        }

        bool hasAnyLight = SceneHasAnyLight(scene);
        uint8_t restirMask = 0u;
        uint32_t outHitFlags = hitFlags;
        if constexpr (kRestirMode) {
            restirMask = TryPopulateRestirGBufferFromSoADev(
                &scene, &q, i, restirGb, restirFlags, giCap, hasAnyLight,
                static_cast<int>(surfDepth) + 1 < maxDepth);
            if ((restirMask & 1u) != 0u) outHitFlags |= kClosureHitFlagRestirDi;
            if ((restirMask & 2u) != 0u) outHitFlags |= kClosureHitFlagRestirGi;
        }

        if (isPrimaryAov) {
            uint4 h6 = LoadClosureHeader6(q, i);
            AccumulatePrimaryMaterialAov(film, pix, UnpackVec3FromUint4(h7), ns, wo,
                                         __uint_as_float(h6.z), __uint_as_float(h6.w));
        }

        MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
        uint32_t etaIMatId = kAirMediumEntry;
        uint32_t etaTMatId = kAirMediumEntry;
        uint8_t glassIdx = 0xFFu;
        bool enteringGlass = true;
        if ((cFlags & kClosureFlagHasTransmission) != 0u) {
            if (!ResolveClosureDielectricInterfaceSoADev<true>(
                    &scene, &q, &nextRays, i, cFlags, h0.y, cLobeCount, depth, maxDepth, &ns,
                    &enteringGlass, &glassIdx, &etaIMatId, &etaTMatId)) {
                q.hitFlags[i] = outHitFlags | kClosureHitFlagBounceDead;
                continue;
            }
        }
        bool hasGlass = (glassIdx != 0xFFu);
        if (hasGlass) {
            outHitFlags |= kClosureHitFlagHasGlass;
            if (enteringGlass) outHitFlags |= kClosureHitFlagEnteringGlass;
        } else {
            etaIMatId = LoadTopDielectricMatIdRef(medRef, scene.materials);
            if ((cFlags & kClosureFlagSingleSided) != 0u &&
                (cFlags & kClosureFlagHasTransmission) == 0u && Dot(ng, wo) < 0.0f) {
                q.hitFlags[i] = outHitFlags | kClosureHitFlagBounceDead;
                continue;
            }
            if (Dot(ng, wo) < 0.0f) ng = -ng;
            if (Dot(ns, wo) < 0.0f) ns = -ns;
        }

        if (static_cast<int>(surfDepth) + 1 >= maxDepth) {
            outHitFlags |= kClosureHitFlagBounceDead;
        }
        if (outHitFlags != hitFlags) {
            q.hitFlags[i] = outHitFlags;
        }

        bool isPureDelta =
            ((cFlags & kClosureFlagHasDelta) != 0u) &&
            ((cFlags & (kClosureFlagHasDiffuse | kClosureFlagHasGlossy | kClosureFlagHasCoat |
                        kClosureFlagHasSheen | kClosureFlagSubsurface)) == 0u);
        if ((restirMask & 1u) != 0u || isPureDelta || !hasAnyLight) {
            continue;
        }

        QmcBounceDims qmc = QmcBounce(depth);
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, film.activeWidth, sampleIdx, film.samplerCfg);
        bool twoSidedCull = (cFlags & kClosureFlagHasTransmission) == 0u;
        Vec2f uLightPos = SampleQmc2D(sampleKey, qmc.LightPos(), seed, film.samplerCfg);
        float uLightPick = SampleQmc1D(sampleKey, qmc.LightPick(), seed, film.samplerCfg);
        Normal3f nRef = hasGlass ? FaceForward(ns, wo) : ns;
        uint8_t neeVisMask = ClosureNeeVisMaskFromFlags(cFlags);
        uint32_t neeObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
        float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;

        UnifiedNeeSample nee =
            SampleUnifiedLightNEE(scene, p, errDist, ng, nRef, twoSidedCull, uLightPick, uLightPos,
                                  true, rayTime, heroLambda, neeVisMask, neeObjId);
        if (!nee.valid) continue;

        float cosSurf = fabsf(Dot(ns, nee.wi));
        if (cosSurf <= 0.0f) continue;

        Frame frame = BuildClosureShadingFrameSoADev(q, i, cFlags, cLobeCount, hitFlags, false, ns);
        Vec3f woLocal = frame.ToLocal(wo);
        Vec3f wiLocal = frame.ToLocal(nee.wi);
        float stTerm =
            (twoSidedCull && Dot(ns, nee.wi) > 0.0f) ? ShadowTerminatorTerm(ng, ns, nee.wi) : 1.0f;
        bool wantLpe =
            (film.passFilm != nullptr) && ((film.passFilm->passAovFlags & kPassAovLpe) != 0u);
        ClosureSpectralEvalResult ev{};
        uint8_t neeSym = kLpeReflectGlossy;
        EvalStandardClosureSpectralFromSoADev(&scene, &q, i, woLocal, wiLocal, heroLambda,
                                              etaIMatId, etaTMatId, wantLpe, &ev, &neeSym);
        uint32_t shadowSlot = PushNeeShadowSpectral4Slot(
            scene, shadowQ, nee, MakeBeta4(beta, betaW), ev.f4, ev.pdfFwd, cosSurf * stTerm,
            surfDepth, indirectClamp, pix, rayTime, heroLambda, medRef);
        if (shadowSlot != 0xFFFFFFFFu &&
            (shadowQ.shadowLinkMask != nullptr || shadowQ.shadowPassTag != nullptr)) {
            StoreShadowPassSidecarsDev(shadowQ.shadowLinkMask, shadowQ.shadowPassTag, shadowSlot,
                                       scene.passRes, scene.infiniteLightCount,
                                       nee.packedShadowLight, film.passFilm, q.pathState, i,
                                       neeSym);
        }
    }
}

PBRT_D void ClearGiCaptureIfActive(GiSnapshotBuffer::CaptureView giCap, uint32_t pix,
                                   uint8_t restirMask) {
    if ((restirMask & 2u) != 0u) {
        giCap.bounceBetaPdf[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        giCap.giValid[pix] = GiReservoirState::kEmpty;
    }
}

PBRT_D void SampleStandardClosureSpectralBounceDir(
    const DeviceSceneView& scene, const ClosureQueue::View& q, uint32_t i, uint32_t cFlags,
    uint8_t cLobeCount, uint32_t hitFlags, const Normal3f& ns, const Vec3f& wo, bool hasGlass,
    uint32_t etaIMatId, uint32_t etaTMatId, float heroLambda, uint32_t sampleKey, QmcBounceDims qmc,
    uint32_t seed, uint32_t samplerCfg, Vec2f uBsdf, const GuidingCell* guidingCells,
    bool guideEligible, ClosureSample* outCs, Vec3f* outWiWorld, float4* outW4, bool* outTermSec) {
    uint32_t gSlot = kGuidingInvalidCell;
    float alphaGuide = 0.0f;
    bool sampledByGuiding = false;
    if (guidingCells != nullptr && guideEligible) {
        sampledByGuiding = SampleGuidedClosureBounceFromSoADev<true>(
            &scene, guidingCells, &q, i, ns, hitFlags, hasGlass, etaIMatId, etaTMatId, heroLambda,
            sampleKey, qmc, seed, samplerCfg, uBsdf, &gSlot, &alphaGuide, outCs, outWiWorld, outW4,
            outTermSec);
    }
    if (sampledByGuiding) return;

    Frame frame = BuildClosureShadingFrameSoADev(q, i, cFlags, cLobeCount, hitFlags, false, ns);
    Vec3f woLocal = frame.ToLocal(wo);
    float uChoice =
        SampleQmc1D(sampleKey, qmc.Choice(), HashCombine(seed, 0x27D4EB2Du), samplerCfg);
    ClosureSpectralSample ssp{};
    SampleStandardClosureSpectralFromSoADev(&scene, &q, i, woLocal, uBsdf, uChoice, heroLambda,
                                            etaIMatId, etaTMatId, &ssp);
    *outCs = ssp.sample;
    *outW4 = ssp.w4;
    *outTermSec = ssp.terminateSecondary;
    if (!outCs->valid) return;

    *outWiWorld = Normalize(frame.ToWorld(outCs->wiLocal));
    if (alphaGuide > 0.0f && !outCs->isDelta && outCs->pdfFwd > 1e-6f) {
        bool isTransGuide = (cFlags & kClosureFlagHasTransmission) != 0u;
        float guidePdf =
            EvalGuidingCellPdfHemisphere(guidingCells[gSlot], ns, isTransGuide, *outWiWorld);
        float bsdfPdf = outCs->pdfFwd;
        float combPdf = (1.0f - alphaGuide) * bsdfPdf + alphaGuide * guidePdf;
        if (combPdf > 1e-6f) {
            *outW4 = Scale4(*outW4, bsdfPdf / combPdf);
            outCs->pdfFwd = combPdf;
        }
    }
}

PBRT_D void PushStandardSpectralBounceRay(
    const DeviceSceneView& scene, const ClosureQueue::View& q, const RayQueue::View& nextRays,
    uint32_t i, uint32_t pix, uint32_t cFlags, uint8_t cLobeCount, uint32_t hitFlags,
    uint32_t depthState, uint32_t surfDepth, uint8_t restirMask, const Point3f& p, float errDist,
    const Normal3f& ng, const Normal3f& ns, const Vec3f& wiWorld, const ClosureSample& cs,
    float4 outBeta4, float heroLambda, bool hasGlass, uint8_t glassIdx, bool enteringGlass,
    bool isDiffuseLobe, uint8_t nextVisMask, uint32_t nextPathState, const MediumStackRef& medRef,
    bool enableSmsCaustics) {
    bool twoSidedCull = (cFlags & kClosureFlagHasTransmission) == 0u;
    Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
    uint32_t nextFlags = (cs.isDelta ? kPixelFlagSpecular : 0u) |
                         (((restirMask & 1u) != 0u) ? kPixelFlagRestirHandled : 0u) |
                         (twoSidedCull ? 0u : kPixelFlagTwoSided);
    float nextConeWidth = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
    float nextConeSpread = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
    float aovRough = __uint_as_float(LoadClosureHeader6(q, i).z);
    float outSpread = nextConeSpread + (cs.isDelta ? 0.0f : (aovRough * 0.25f));
    float outPrevPdf = cs.pdfFwd;
    if (cs.isDelta && enableSmsCaustics && scene.specularPrimCount > 0u && surfDepth >= 1u &&
        (hitFlags & kClosureHitFlagFromNonSms) == 0u &&
        ClosureIsSmsSpecularLobeSoADev(q, i, cLobeCount, cs)) {
        outPrevPdf = -1.0f;
    }
    uint32_t nextDepthState = WithRayVisMask(IncrementSurfaceDepth(depthState), nextVisMask);
    if (hasGlass) {
        PushDielectricClosureBounceSoADev<true>(
            &scene, &q, &nextRays, i, glassIdx, enteringGlass, p, nextOrig, wiWorld, outBeta4, ns,
            outPrevPdf, nextFlags, nextDepthState, outSpread, heroLambda, cs.isTransmission,
            cs.isDelta, isDiffuseLobe, nextPathState);
        return;
    }
    uint32_t bounceObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
    float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
    uint32_t dstIdx =
        PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(outBeta4), ns, outPrevPdf,
                    pix, nextFlags, medRef, nextDepthState, nextConeWidth, outSpread, rayTime,
                    heroLambda, outBeta4.w, nextPathState, bounceObjId);
    if (nextRays.rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
        if (cs.isDelta) {
            StoreBounceRayDiffDev(nextRays.rayDiff, dstIdx, q.rayDiff, i, p, q.ngOct[i], q.woOct[i],
                                  wiWorld, 1.0f, kRayDiffFlagDelta, nextConeWidth, outSpread);
        } else {
            StoreConeRayDiffDev(nextRays.rayDiff, dstIdx, p, wiWorld, nextConeWidth, outSpread);
        }
    }
}

PBRT_D_NOINLINE float4 WriteSpectralGiCapFallbackFromSoADev(
    const DeviceSceneView* __restrict__ scene, const ClosureQueue::View* __restrict__ qPtr,
    uint32_t i, GiSnapshotBuffer::CaptureView giCap, uint32_t pix, float4 beta4, Normal3f ns,
    Vec3f wiLocal, float bsPdf, float cosTerm, float rrProb, float heroLambda) {
    const ClosureQueue::View& q = *qPtr;
    SurfaceClosure c{};
    LoadClosureSoADev(q, i, &c);
    Vec3f wo = DecodeOctUnit(q.woOct[i]);
    bool hasTangent = (q.hitFlags[i] & kClosureHitFlagHasTangent) != 0u;
    Frame frame = (hasTangent && ClosureIsAnisotropic(c))
                      ? Frame::FromZAndTangent(ns, DecodeOctUnit(q.dpduOct[i]))
                      : Frame::FromZ(ns);
    ClosureEvalContext evalCtx{};
    evalCtx.sheenLtcLut = scene->sheenLtcLut;
    Vec3f fRgb = EvalClosureOpaqueReflectRgb(c, frame.ToLocal(wo), wiLocal, evalCtx);
    return WriteGiCapFallbackDev(giCap, pix, beta4, make_float4(0.0f, 0.0f, 0.0f, 0.0f), fRgb,
                                 bsPdf, cosTerm, rrProb, heroLambda);
}

template <bool kRestirMode>
__global__ __launch_bounds__(128, 2) void SampleStandardClosuresBounceSpectralKernel(
    const StandardShadeViews* __restrict__ views, uint32_t depth, uint32_t sampleIdx, int maxDepth,
    int rrStartDepth, uint32_t activeWidth, uint32_t samplerCfg, uint32_t bounceCtrl,
    const GpuPassFilmView* passFilm, GiSnapshotBuffer::CaptureView giCap,
    const GuidingCell* guidingCells, GuidingPathBuffer::View guidingPaths, bool enableSmsCaustics) {
    if (views == nullptr) return;
    const ClosureQueue::View& q = views->closures;
    if (q.count == nullptr || q.closureVecs == nullptr) return;
    uint32_t rawCount = q.count[kClosureCounterTotal];
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    const DeviceSceneView& scene = views->scene;
    const RayQueue::View& nextRays = views->nextRays;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t hitFlags = q.hitFlags[i];
        if ((hitFlags & kClosureHitFlagBounceDead) != 0u) continue;

        uint32_t depthState =
            (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
        uint32_t surfDepth = UnpackSurfaceDepth(depthState);
        if (static_cast<int>(surfDepth) + 1 >= maxDepth) continue;

        uint4 h0 = LoadClosureHeader0(q, i);
        uint4 h7 = LoadClosureHeader7(q, i);
        uint32_t cFlags = h0.x;
        uint8_t cLobeCount = UnpackClosureLobeCount(h7);

        uint32_t pix = q.pixelIdx[i];
        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctNormal(q.ngOct[i]);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
        float betaW = (q.betaW != nullptr) ? q.betaW[i] : 0.0f;
        float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;
        float4 beta4 = MakeBeta4(beta, betaW);
        MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};

        bool hasGlass = (hitFlags & kClosureHitFlagHasGlass) != 0u;
        bool enteringGlass = (hitFlags & kClosureHitFlagEnteringGlass) != 0u;
        uint32_t etaIMatId = kAirMediumEntry;
        uint32_t etaTMatId = kAirMediumEntry;
        uint8_t glassIdx = 0xFFu;
        if (hasGlass) {
            if (Dot(ng, ns) < 0.0f) ns = -ns;
            LoadClosureSpectralGlassMetaSoA(q, i, &etaIMatId, &etaTMatId);
            glassIdx = ClosureFindGlassLobeSoADev(q, i, cLobeCount);
            if (glassIdx == 0xFFu) hasGlass = false;
        } else {
            if (Dot(ng, wo) < 0.0f) ng = -ng;
            if (Dot(ns, wo) < 0.0f) ns = -ns;
            etaIMatId = LoadTopDielectricMatIdRef(medRef, scene.materials);
        }

        uint8_t restirMask = 0u;
        if constexpr (kRestirMode) {
            if ((hitFlags & kClosureHitFlagRestirDi) != 0u) restirMask |= 1u;
            if ((hitFlags & kClosureHitFlagRestirGi) != 0u) restirMask |= 2u;
        }

        QmcBounceDims qmc = QmcBounce(depth);
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, activeWidth, sampleIdx, samplerCfg);
        Vec2f uBsdf = SampleQmc2D(sampleKey, qmc.Bsdf(), seed, samplerCfg);

        ClosureSample cs{};
        float4 w4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        bool termSec = false;
        Vec3f wiWorld(0.0f);
        bool guideEligible = ((cFlags & kClosureFlagHasDelta) == 0u);
        SampleStandardClosureSpectralBounceDir(
            scene, q, i, cFlags, cLobeCount, hitFlags, ns, wo, hasGlass, etaIMatId, etaTMatId,
            heroLambda, sampleKey, qmc, seed, samplerCfg, uBsdf, guidingCells, guideEligible, &cs,
            &wiWorld, &w4, &termSec);

        if (!cs.valid || cs.pdfFwd <= 1e-6f) {
            if constexpr (kRestirMode) ClearGiCaptureIfActive(giCap, pix, restirMask);
            continue;
        }

        float cosTerm = cs.isDelta ? fabsf(cs.wiLocal.z) : fabsf(Dot(ns, wiWorld));
        float4 newBeta4 = Mul4(beta4, w4);
        if (termSec && heroLambda > 0.0f) {
            heroLambda = -heroLambda;
            newBeta4 = TerminateSecondary4(newBeta4);
        }
        if (!IsFinite4(newBeta4) || MaxComponent4(newBeta4) <= 0.0f) {
            if constexpr (kRestirMode) ClearGiCaptureIfActive(giCap, pix, restirMask);
            continue;
        }

        float rrProb = 1.0f;
        if (static_cast<int>(surfDepth) >= rrStartDepth) {
            float qProb = fminf(0.95f, MaxComponent4(newBeta4));
            float uRR = SampleQmc1D(sampleKey, qmc.StandardRr(), HashCombine(seed, 0x165667B1u),
                                    samplerCfg);
            if (uRR >= qProb) {
                if constexpr (kRestirMode) ClearGiCaptureIfActive(giCap, pix, restirMask);
                continue;
            }
            rrProb = qProb;
            newBeta4 = Scale4(newBeta4, 1.0f / fmaxf(qProb, 1e-4f));
        }

        float4 outBeta4 = newBeta4;
        if constexpr (kRestirMode) {
            if ((restirMask & 2u) != 0u && !cs.isDelta) {
                outBeta4 = WriteSpectralGiCapFallbackFromSoADev(&scene, &q, i, giCap, pix, beta4,
                                                                ns, cs.wiLocal, cs.pdfFwd, cosTerm,
                                                                rrProb, heroLambda);
            }
        }

        if (guideEligible && guidingPaths.cellKey != nullptr && depth < kGuidingMaxTrainDepth &&
            guidingPaths.frameWidth > 0u && guidingPaths.tileW > 0u) {
            float bEnterLum = MeanActive4(beta4, heroLambda);
            RecordGuidingPathVertex(guidingPaths, p, scene.worldBoundsMin, scene.worldBoundsInvDiag,
                                    wiWorld, bEnterLum, pix, depth);
        }

        bool isDiffuseLobe = cs.isDiffuse || ((cs.lobeFlags & kLobeFlagDiffuse) != 0u);
        uint8_t nextVisMask =
            cs.isTransmission ? kVisTransmission : (isDiffuseLobe ? kVisDiffuse : kVisGlossy);
        uint32_t nextPathState = 0u;
        if (q.pathState != nullptr) {
            bool isNonSpecBounce =
                isDiffuseLobe ||
                (!cs.isDelta && cs.sampledRoughness >= kPathRegularizeMinRoughness);
            uint8_t lpeBounceSym =
                ClassifyBsdfLpeSymbol(cs.isDelta, isDiffuseLobe, cs.isTransmission);
            uint32_t bounceMeta = PackBounceAdvanceMeta(nextVisMask, lpeBounceSym, isNonSpecBounce);
            if (!AdvancePathBounceStateDev(bounceCtrl, q.pathState, i, bounceMeta, passFilm,
                                           &nextPathState)) {
                if constexpr (kRestirMode) ClearGiCaptureIfActive(giCap, pix, restirMask);
                continue;
            }
        }

        PushStandardSpectralBounceRay(
            scene, q, nextRays, i, pix, cFlags, cLobeCount, hitFlags, depthState, surfDepth,
            restirMask, p, errDist, ng, ns, wiWorld, cs, outBeta4, heroLambda, hasGlass, glassIdx,
            enteringGlass, isDiffuseLobe, nextVisMask, nextPathState, medRef, enableSmsCaustics);
    }
}

PBRT_D bool ClosureHasNonDeltaSoADev(const ClosureQueue::View& q, uint32_t i, uint8_t lobeCount) {
    uint8_t n = (lobeCount < kMaxClosureLobes) ? lobeCount : static_cast<uint8_t>(kMaxClosureLobes);
    for (uint8_t k = 0u; k < n; ++k) {
        uint4 lv3 = LoadClosureLobeVec(q, i, k, 3u);
        uint16_t lFlags = static_cast<uint16_t>(lv3.w & 0xFFFFu);
        if ((lFlags & kLobeFlagDelta) == 0u) return true;
    }
    return false;
}

template <bool kSpectral>
PBRT_D_NOINLINE bool EvalSmsDiffFromSoADev(const DeviceSceneView* __restrict__ scene,
                                           const uint4* __restrict__ closureVecs, uint32_t capacity,
                                           uint32_t i, const SmsSolvedGeometry* __restrict__ geo,
                                           Normal3f nsDiff, bool hasTangent, uint32_t dpduOct,
                                           Vec3f woDiff, float heroLambda, uint32_t topMedMatId,
                                           SmsCausticResult* __restrict__ outRes) {
    SurfaceClosure cDiff{};
    LoadClosureSoARawDev(closureVecs, capacity, i, &cDiff);
    return EvalSmsCausticClosureDiff<kSpectral>(*scene, *geo, nsDiff, hasTangent, dpduOct, cDiff,
                                                woDiff, heroLambda, topMedMatId, outRes);
}

template <bool kSpectral>
__global__ __launch_bounds__(128, kSpectral ? 2 : 3) void EvalSmsCausticsClosureKernel(
    const DeviceSceneView* __restrict__ scenePtr, ClosureQueue::View q, uint32_t depth,
    uint32_t sampleIdx, float indirectClamp, ShadowRayQueue::View shadowQ,
    SmsCausticBuffer::View smsBuf) {
    if (scenePtr == nullptr || q.count == nullptr || q.closureVecs == nullptr) return;
    const DeviceSceneView& scene = *scenePtr;
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint4 h0 = LoadClosureHeader0(q, i);
        uint32_t cFlags = h0.x;
        uint32_t hitFlags = q.hitFlags[i];
        if ((hitFlags & kClosureHitFlagPrimaryAov) != 0u &&
            (cFlags & (kClosureFlagHoldout | kClosureFlagShadowCatcher)) != 0u) {
            continue;
        }
        if ((cFlags & (kClosureFlagInterface | kClosureFlagUnlit | kClosureFlagHasTransmission)) !=
            0u) {
            continue;
        }
        if ((cFlags & (kClosureFlagHasDiffuse | kClosureFlagHasGlossy | kClosureFlagHasCoat |
                       kClosureFlagHasSheen | kClosureFlagSubsurface)) == 0u) {
            continue;
        }
        uint8_t cLobeCount = UnpackClosureLobeCount(LoadClosureHeader7(q, i));
        if (ClosureIsInterfaceSoADev(q, i, cFlags, cLobeCount) ||
            !ClosureHasNonDeltaSoADev(q, i, cLobeCount)) {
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

        Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
        float betaW = kSpectral ? ((q.betaW != nullptr) ? q.betaW[i] : 0.0f) : 0.0f;
        float heroLambda = kSpectral ? ((q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f) : 0.0f;
        float4 beta4 =
            kSpectral ? MakeBeta4(beta, betaW) : make_float4(beta.x, beta.y, beta.z, 0.0f);
        if (MaxComponent4(beta4) <= 1e-6f) continue;

        uint32_t topMedMatId =
            LoadTopDielectricMatId(q.medStackIds, q.medStackMeta, q.capacity, i, scene.materials);
        uint32_t depthState =
            (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
        uint32_t surfDepth = UnpackSurfaceDepth(depthState);
        float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        bool hasTangent = (hitFlags & kClosureHitFlagHasTangent) != 0u;
        uint32_t dpduOct = hasTangent ? q.dpduOct[i] : 0u;

        SmsSolvedGeometry geo{};
        if (!SolveSmsCausticGeometry<kSpectral>(scene, p, errDist, ng, ns, sampleIdx, seed, rayTime,
                                                heroLambda, &geo)) {
            continue;
        }
        SmsCausticResult res{};
        if (!EvalSmsDiffFromSoADev<kSpectral>(scenePtr, q.closureVecs, q.capacity, i, &geo, ns,
                                              hasTangent, dpduOct, wo, heroLambda, topMedMatId,
                                              &res)) {
            continue;
        }
        float4 ld4 = Mul4(beta4, res.ld4);
        if (surfDepth > 0u) ld4 = ClampRadiance4(ld4, indirectClamp);
        if (!IsFinite4(ld4) || MeanActive4(ld4, heroLambda) <= 1e-6f) continue;

        uint32_t cIdx = WarpAtomicInc(smsBuf.count);
        if (cIdx >= smsBuf.capacity) continue;
        uint32_t s1 = PushShadowRaySlot(shadowQ, res.seg1, Vec3f(0.0f), cIdx * 2u + 0u, rayTime,
                                        heroLambda, 0.0f);
        uint32_t s2 = PushShadowRaySlot(shadowQ, res.seg2, Vec3f(0.0f), cIdx * 2u + 1u, rayTime,
                                        heroLambda, 0.0f);
        if (shadowQ.shadowLinkMask != nullptr) {
            if (s1 != 0xFFFFFFFFu) shadowQ.shadowLinkMask[s1] = kDefaultLinkMask;
            if (s2 != 0xFFFFFFFFu) shadowQ.shadowLinkMask[s2] = kDefaultLinkMask;
        }
        if (shadowQ.shadowPassTag != nullptr) {
            if (s1 != 0xFFFFFFFFu) shadowQ.shadowPassTag[s1] = 0u;
            if (s2 != 0xFFFFFFFFu) shadowQ.shadowPassTag[s2] = 0u;
        }
        smsBuf.radR[cIdx] = ld4.x;
        smsBuf.radG[cIdx] = ld4.y;
        smsBuf.radB[cIdx] = ld4.z;
        smsBuf.radW[cIdx] = ld4.w;
        smsBuf.heroLambda[cIdx] = heroLambda;
        smsBuf.rayTime[cIdx] = rayTime;
        smsBuf.pixelIdx[cIdx] = (surfDepth == 0u) ? (pix | kShadowFlagDirect) : pix;
        smsBuf.seg1Slot[cIdx] = s1;
        smsBuf.seg2Slot[cIdx] = s2;
    }
}

__global__ __launch_bounds__(128, 4) void ApplySmsCausticsKernel(
    const DeviceSceneView* __restrict__ scenePtr, SmsCausticBuffer::View smsBuf,
    ShadowRayQueue::View shadowQ, const uint8_t* smsOccluded, uint32_t sampleIdx,
    FilmBuffer::View film) {
    if (scenePtr == nullptr) return;
    const DeviceSceneView& scene = *scenePtr;
    uint32_t rawCount = *smsBuf.count;
    uint32_t count = (rawCount < smsBuf.capacity) ? rawCount : smsBuf.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t cIdx = blockIdx.x * blockDim.x + threadIdx.x; cIdx < count; cIdx += stride) {
        uint32_t s1 = smsBuf.seg1Slot[cIdx];
        uint32_t s2 = smsBuf.seg2Slot[cIdx];
        if (s1 == 0xFFFFFFFFu || s2 == 0xFFFFFFFFu) continue;
        if (smsOccluded[cIdx * 2u + 0u] != 0u || smsOccluded[cIdx * 2u + 1u] != 0u) continue;

        uint32_t rawPix = smsBuf.pixelIdx[cIdx];
        uint32_t pix = UnpackRayPixel(rawPix);
        bool isDirect = (rawPix & kShadowFlagDirect) != 0u;
        float heroLambda = smsBuf.heroLambda[cIdx];
        float4 ld4 =
            make_float4(smsBuf.radR[cIdx], smsBuf.radG[cIdx], smsBuf.radB[cIdx], smsBuf.radW[cIdx]);

        if (scene.mediumCount > 0u) {
            float rayTime = (smsBuf.rayTime != nullptr) ? smsBuf.rayTime[cIdx] : 0.0f;
            Ray r1(Point3f(shadowQ.ox[s1], shadowQ.oy[s1], shadowQ.oz[s1]),
                   Vec3f(shadowQ.dx[s1], shadowQ.dy[s1], shadowQ.dz[s1]), shadowQ.tMax[s1]);
            Ray r2(Point3f(shadowQ.ox[s2], shadowQ.oy[s2], shadowQ.oz[s2]),
                   Vec3f(shadowQ.dx[s2], shadowQ.dy[s2], shadowQ.dz[s2]), shadowQ.tMax[s2]);
            uint32_t h1 = HashCombine(rawPix, HashCombine(sampleIdx, 0x9E3779B9u));
            uint32_t h2 = HashCombine(rawPix, HashCombine(sampleIdx, 0x517CC1B7u));
            ld4 = Mul4(ld4, EvaluateMediaTransmittance4(scene, r1, h1, heroLambda, rayTime));
            ld4 = Mul4(ld4, EvaluateMediaTransmittance4(scene, r2, h2, heroLambda, rayTime));
            if (MeanActive4(ld4, heroLambda) <= 0.0f) continue;
        }

        Vec3f rgb = (heroLambda != 0.0f) ? SpectralToLinearRGB4(ld4, heroLambda) : BetaVec3(ld4);
        AddFilmRadiance(film, pix, rgb, isDirect);
    }
}

PBRT_D void FillProcHitTriGeomInline(const TriGeom* triGeom, const TriShading* triShading,
                                     const TriVertexExtra* triVertexExtra,
                                     const TriGeomMotion* triMotion, const GpuInstance* instances,
                                     const GpuMotionResources* motionRes,
                                     const GpuProceduralResources* procRes, uint32_t triIdx,
                                     uint32_t packedInst, float b1, float b2, float rayTime,
                                     ProcShaderHitCtx* ctx) {
    if (triGeom == nullptr || triShading == nullptr) return;
    const TriGeom tg = triGeom[triIdx];
    const TriShading ts = triShading[triIdx];
    float b0 = 1.0f - b1 - b2;
    ctx->pref = b0 * tg.v0 + b1 * tg.v1 + b2 * tg.v2;
    if (triVertexExtra != nullptr) {
        const TriVertexExtra& ve = triVertexExtra[triIdx];
        if ((ve.extraFlags & kTriExtraUv1) != 0u) {
            ctx->uv1 = b0 * ve.uv1_0 + b1 * ve.uv1_1 + b2 * ve.uv1_2;
        }
    }

    Vec3f e01 = tg.v1 - tg.v0;
    Vec3f e02 = tg.v2 - tg.v0;
    Vec3f dn01 = Vec3f(ts.n1 - ts.n0);
    Vec3f dn02 = Vec3f(ts.n2 - ts.n0);
    float E = Dot(e01, e01);
    float F = Dot(e01, e02);
    float G = Dot(e02, e02);
    float det = E * G - F * F;
    float meanCurv = 0.0f;
    if (det > 1e-12f) {
        float L = Dot(dn01, e01);
        float M = 0.5f * (Dot(dn01, e02) + Dot(dn02, e01));
        float N = Dot(dn02, e02);
        meanCurv = 0.5f * (L * G - 2.0f * M * F + N * E) / det;
    }
    ctx->curv = meanCurv;

    bool isTwoLevel = (packedInst != 0xFFFFFFFFu && instances != nullptr);
    uint32_t aoInstId = 0u;
    float o2w[12];
    if (isTwoLevel) {
        const GpuInstance inst = instances[packedInst];
        aoInstId = inst.instanceId;
        ctx->hasInst = 1u;
        LoadInstanceMats(inst, motionRes, rayTime, o2w, ctx->w2o);
        ctx->objNg = TransformNormalInvT3x4(o2w, ctx->ng);
    }
    ctx->ao = LookupProceduralTriAoDev(procRes, tg.origTriIdx, aoInstId, isTwoLevel, b1, b2);

    Vec3f e1 = e01;
    Vec3f e2 = e02;
    if (TriMotionHasVertexDeform(motionRes)) {
        TriVerts mv = EvalMotionTriVertsInline(triGeom, triMotion, motionRes, triIdx, rayTime);
        e1 = mv.v1 - mv.v0;
        e2 = mv.v2 - mv.v0;
    }
    if (isTwoLevel) {
        e1 = TransformVector3x4(o2w, e1);
        e2 = TransformVector3x4(o2w, e2);
    }
    ctx->e1World = e1;
    ctx->e2World = e2;
    ctx->duv1 = ts.uv1 - ts.uv0;
    ctx->duv2 = ts.uv2 - ts.uv0;
}

__global__ __launch_bounds__(128, 2) void EvalProceduralShadersKernel(DeviceSceneView scene,
                                                                      MaterialEvalQueue::View q) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u || q.procResolved == nullptr || scene.procRes == nullptr) return;

    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t threadSlot = blockIdx.x * blockDim.x + threadIdx.x;
    for (uint32_t i = threadSlot; i < count; i += stride) {
        uint32_t matIdFlags = q.matIdFlags[i];
        uint32_t matId = matIdFlags & kMatIdMask;
        const GpuMaterial& mat = scene.materials[matId];
        GpuResolvedProcMat rp{};
        if ((mat.flags & kMatFlagProcedural) != 0u) {
            ProcShaderHitCtx ctx{};
            ctx.p = Point3f(q.px[i], q.py[i], q.pz[i]);
            ctx.pref = ctx.p;
            ctx.ng = DecodeOctNormal(q.ngOct[i]);
            ctx.objNg = ctx.ng;
            ctx.ns = DecodeOctNormal(q.nsOct[i]);
            ctx.wo = DecodeOctUnit(q.woOct[i]);
            ctx.uv = Vec2f(q.uvX[i], q.uvY[i]);
            ctx.uv1 = ctx.uv;
            ctx.uvGrad = LoadMaterialUvGrad(q, i);
            float coneW = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
            ctx.worldFootprint = coneW / fmaxf(0.15f, fabsf(Dot(ctx.ns, ctx.wo)));
            ctx.curv = 0.0f;
            ctx.ao = 1.0f;
            ctx.matNormalScale = mat.normalScale;
            ctx.bitangentSign = ((matIdFlags & kMatFlagBitangentSignNeg) != 0u) ? -1.0f : 1.0f;
            ctx.hasTangent = ((matIdFlags & kMatFlagHasTangent) != 0u) ? 1u : 0u;
            ctx.dpduOct = (ctx.hasTangent != 0u) ? q.dpduOct[i] : 0u;
            ctx.matId = matId;
            ctx.threadSlot = threadSlot;
            if (q.prefPos != nullptr) {
                float4 pf = q.prefPos[i];
                uint32_t packedTri = __float_as_uint(pf.x);
                uint32_t packedInst = __float_as_uint(pf.y);
                if (packedTri != 0xFFFFFFFFu && packedInst != kHitInstMediumExtraPrim) {
                    float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
                    FillProcHitTriGeomInline(scene.triGeom, scene.triShading, scene.triVertexExtra,
                                             scene.triMotion, scene.instances, scene.motionRes,
                                             scene.procRes, packedTri, packedInst, pf.z, pf.w,
                                             rayTime, &ctx);
                }
            }
            EvalProceduralMaterialToResolvedDev(scene.procRes, scene.textures, scene.textureCount,
                                                scene.texExtRes, &ctx, &rp);
            q.nsOct[i] = EncodeOctUnit(ctx.ns);
        }
        q.procResolved[i] = rp;
    }
}

__global__ __launch_bounds__(128, 3) void EvalShadowCatcherClosureKernel(
    const DeviceSceneView* __restrict__ scenePtr, ClosureQueue::View q, uint32_t depth,
    uint32_t sampleIdx, ShadowRayQueue::View shadowQ, FilmBuffer::View film) {
    if (scenePtr == nullptr || q.count == nullptr || q.closureVecs == nullptr) return;
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        if ((q.hitFlags[i] & kClosureHitFlagPrimaryAov) == 0u) continue;
        if ((LoadClosureHeader0(q, i).x & kClosureFlagShadowCatcher) == 0u) continue;
        ShadePrimaryShadowCatcherClosureDev(*scenePtr, q, i, depth, sampleIdx, shadowQ, film);
    }
}

void LaunchEvalShadowCatcherClosure(uint32_t grid, const DeviceSceneView* dScene,
                                    ClosureQueue::View q, uint32_t depth, uint32_t sampleIdx,
                                    ShadowRayQueue::View shadowQ, FilmBuffer::View film,
                                    cudaStream_t stream) {
    EvalShadowCatcherClosureKernel<<<grid, kBlockSize, 0, stream>>>(dScene, q, depth, sampleIdx,
                                                                    shadowQ, film);
    CUDA_CHECK_LAST();
}

void LaunchEvalProceduralShaders(uint32_t grid, DeviceSceneView scene, MaterialEvalQueue::View q,
                                 cudaStream_t stream) {
    EvalProceduralShadersKernel<<<grid, kBlockSize, 0, stream>>>(scene, q);
    CUDA_CHECK_LAST();
}

void LaunchShadeStandardClosuresSpectral(
    bool restirMode, uint32_t grid, const StandardShadeViews* dViews, uint32_t depth,
    uint32_t sampleIdx, int maxDepth, int rrStartDepth, float indirectClamp, uint32_t activeWidth,
    uint32_t samplerCfg, uint32_t bounceCtrl, const GpuPassFilmView* passFilm,
    PrimaryGBuffer::View restirGb, RestirBounceFlags restirFlags,
    GiSnapshotBuffer::CaptureView giCap, const GuidingCell* guidingCells,
    GuidingPathBuffer::View guidingPaths, bool enableSmsCaustics, cudaStream_t stream) {
    DispatchBool(restirMode, [&](auto isRestirTag) {
        constexpr bool kRestir = decltype(isRestirTag)::value;
        EvalStandardClosuresNeeSpectralKernel<kRestir><<<grid, kBlockSize, 0, stream>>>(
            dViews, depth, sampleIdx, maxDepth, indirectClamp, restirGb, restirFlags, giCap);
        CUDA_CHECK_LAST();
        SampleStandardClosuresBounceSpectralKernel<kRestir><<<grid, kBlockSize, 0, stream>>>(
            dViews, depth, sampleIdx, maxDepth, rrStartDepth, activeWidth, samplerCfg, bounceCtrl,
            passFilm, giCap, guidingCells, guidingPaths, enableSmsCaustics);
        CUDA_CHECK_LAST();
    });
}

void LaunchEvalSmsCausticsClosure(bool spectral, uint32_t grid, const DeviceSceneView* dScene,
                                  ClosureQueue::View q, uint32_t depth, uint32_t sampleIdx,
                                  float indirectClamp, ShadowRayQueue::View shadowQ,
                                  SmsCausticBuffer::View smsBuf, cudaStream_t stream) {
    if (spectral) {
        EvalSmsCausticsClosureKernel<true><<<grid, kBlockSize, 0, stream>>>(
            dScene, q, depth, sampleIdx, indirectClamp, shadowQ, smsBuf);
    } else {
        EvalSmsCausticsClosureKernel<false><<<grid, kBlockSize, 0, stream>>>(
            dScene, q, depth, sampleIdx, indirectClamp, shadowQ, smsBuf);
    }
    CUDA_CHECK_LAST();
}

void LaunchApplySmsCaustics(uint32_t grid, const DeviceSceneView* dScene,
                            SmsCausticBuffer::View smsBuf, ShadowRayQueue::View shadowQ,
                            const uint8_t* smsOccluded, uint32_t sampleIdx, FilmBuffer::View film,
                            cudaStream_t stream) {
    ApplySmsCausticsKernel<<<grid, kBlockSize, 0, stream>>>(dScene, smsBuf, shadowQ, smsOccluded,
                                                            sampleIdx, film);
    CUDA_CHECK_LAST();
}

} // namespace kernels
} // namespace pbrt
