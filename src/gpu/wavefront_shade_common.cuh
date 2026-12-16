#pragma once

#include "gpu/path_guiding.cuh"
#include "gpu/restir_di.cuh"
#include "gpu/restir_gi.cuh"
#include "gpu/wavefront_common.cuh"
#include "materials/closure.cuh"
#include "sampling/sampler.cuh"
#include "spectral/spectral_eval.cuh"

namespace pbrt {
namespace kernels {

PBRT_D_NOINLINE uint8_t TryPopulateRestirGBufferFromSoADev(
    const DeviceSceneView* __restrict__ scenePtr, const ClosureQueue::View* __restrict__ qPtr,
    uint32_t i, PrimaryGBuffer::View restirGb, RestirBounceFlags restirFlags,
    GiSnapshotBuffer::CaptureView giCap, bool hasAnyLight, bool canBounceNext) {
    if (qPtr == nullptr || restirGb.closures == nullptr) return 0u;
    const ClosureQueue::View& q = *qPtr;
    SurfaceClosure c{};
    LoadClosureSoADev(q, i, &c);

    Vec3f wo = DecodeOctUnit(q.woOct[i]);
    Normal3f ng = DecodeOctNormal(q.ngOct[i]);
    if ((c.flags & kClosureFlagSingleSided) != 0u && Dot(ng, wo) < 0.0f) return 0u;

    RestirClosureClassification cls = ClassifyClosureForRestir(c);
    if (!cls.eligibleDi && !cls.eligibleGi) return 0u;

    uint32_t pix = q.pixelIdx[i];
    Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
    float betaW = (q.betaW != nullptr) ? q.betaW[i] : 0.0f;
    bool hasBeta = (fmaxf(fmaxf(beta.x, beta.y), fmaxf(beta.z, betaW)) > 0.0f);
    bool canDi = HasRestirBounceFlag(restirFlags, RestirBounceFlags::kDi) && cls.eligibleDi &&
                 hasAnyLight && hasBeta && (pix < restirGb.capacity);
    bool canGi = HasRestirBounceFlag(restirFlags, RestirBounceFlags::kGi) && cls.eligibleGi &&
                 hasBeta && canBounceNext && (pix < restirGb.capacity) && (pix < giCap.capacity);
    if (!canDi && !canGi) return 0u;

    Point3f p(q.px[i], q.py[i], q.pz[i]);
    float errDist = q.errDist[i];
    Normal3f ns = DecodeOctNormal(q.nsOct[i]);
    float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;
    float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
    bool hasTangent = (q.hitFlags[i] & kClosureHitFlagHasTangent) != 0u;

    Normal3f gbNg = (Dot(ng, wo) < 0.0f) ? -ng : ng;
    Normal3f gbNs = (Dot(ns, wo) < 0.0f) ? -ns : ns;
    bool hasAnisoTan = hasTangent && cls.isAnisotropic;
    Frame gbFrame = hasAnisoTan ? Frame::FromZAndTangent(gbNs, DecodeOctUnit(q.dpduOct[i]))
                                : Frame::FromZ(gbNs);

    restirGb.posErr[pix] = make_float4(p.x, p.y, p.z, errDist);
    restirGb.octFrames[pix] = make_uint4(EncodeOctUnit(gbNg), EncodeOctUnit(gbNs),
                                         EncodeOctUnit(wo), EncodeOctUnit(gbFrame.x));
    restirGb.betaLambda[pix] = make_float4(beta.x, beta.y, beta.z, heroLambda);
    restirGb.meta[pix] = PackPrimaryGbMeta(rayTime, cls.effRoughness, cls.metallic, c.sourceMatId);
    StoreClosureActiveContigDev(&restirGb.closures[pix], &c);
    if (restirGb.betaW != nullptr) restirGb.betaW[pix] = betaW;
    if (restirGb.topMedMatId != nullptr) {
        uint32_t topMed = closure_detail::kAirMatSentinel;
        if (scenePtr != nullptr && q.medStackIds != nullptr) {
            MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
            topMed = LoadTopDielectricMatIdRef(medRef, scenePtr->materials);
        }
        restirGb.topMedMatId[pix] = topMed;
    }
    restirGb.valid[pix] = static_cast<uint8_t>(
        (canDi ? kGbFlagDiValid : 0u) | (canGi ? kGbFlagGiValid : 0u) |
        (hasAnisoTan ? kGbFlagHasTangent : 0u) | (cls.isFastDiffuse ? kGbFlagFastDiffuse : 0u));
    return static_cast<uint8_t>((canDi ? 1u : 0u) | (canGi ? 2u : 0u));
}

PBRT_D_NOINLINE void RecordGuidingPathVertex(GuidingPathBuffer::View guidingPaths, Point3f p,
                                             Point3f worldBoundsMin, Vec3f worldBoundsInvDiag,
                                             Vec3f wiWorld, float bEnterLum, uint32_t pix,
                                             uint32_t depth) {
    uint32_t gx = pix % guidingPaths.frameWidth;
    uint32_t gy = pix / guidingPaths.frameWidth;
    if (gx < guidingPaths.tileX || gy < guidingPaths.tileY) return;
    uint32_t lx = gx - guidingPaths.tileX;
    uint32_t ly = gy - guidingPaths.tileY;
    uint32_t localPix = ly * guidingPaths.tileW + lx;
    if (lx >= guidingPaths.tileW || localPix >= guidingPaths.capacity) return;
    uint32_t gKey = 0u;
    uint32_t gSlotBase = 0u;
    HashGuidingKeyAndSlot(p, worldBoundsMin, worldBoundsInvDiag, &gKey, &gSlotBase);
    size_t vIdx = static_cast<size_t>(depth) * guidingPaths.capacity + localPix;
    guidingPaths.cellKey[vIdx] = gKey;
    guidingPaths.hashBase[vIdx] = gSlotBase;
    guidingPaths.wiOct[vIdx] = EncodeOctUnit(wiWorld);
    guidingPaths.betaNextLum[vIdx] = bEnterLum;
}

PBRT_D_NOINLINE float4 WriteGiCapFallbackDev(GiSnapshotBuffer::CaptureView giCap, uint32_t pix,
                                             float4 beta4, float4 newBeta4, Vec3f bsF, float bsPdf,
                                             float cosTerm, float rrProb, float heroLambda) {
    float effPdf = bsPdf * rrProb;
    Vec3f giFallbackBeta =
        (heroLambda != 0.0f)
            ? (Vec3f(MeanActive4(beta4, heroLambda)) * bsF * (cosTerm / fmaxf(1e-7f, effPdf)))
            : BetaVec3(newBeta4);
    giCap.bounceBetaPdf[pix] =
        make_float4(giFallbackBeta.x, giFallbackBeta.y, giFallbackBeta.z, effPdf);
    giCap.giValid[pix] = GiReservoirState::kEmpty;
    return (heroLambda < 0.0f) ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                               : ((heroLambda > 0.0f) ? make_float4(1.0f, 1.0f, 1.0f, 1.0f)
                                                      : make_float4(1.0f, 1.0f, 1.0f, 0.0f));
}

template <bool kSpectral>
PBRT_D_NOINLINE bool SampleGuidedClosureBounceFromSoADev(
    const DeviceSceneView* __restrict__ scene, const GuidingCell* __restrict__ guidingCells,
    const ClosureQueue::View* __restrict__ qPtr, uint32_t i, Normal3f ns, uint32_t hitFlags,
    bool hasGlass, uint32_t etaIMatId, uint32_t etaTMatId, float heroLambda, uint32_t sampleKey,
    QmcBounceDims qmc, uint32_t seed, uint32_t samplerCfg, Vec2f uBsdf, uint32_t* gSlotOut,
    float* alphaGuideOut, ClosureSample* csOut, Vec3f* wiWorldOut, float4* w4Out,
    bool* termSecOut) {
    const ClosureQueue::View& q = *qPtr;
    Point3f p(q.px[i], q.py[i], q.pz[i]);
    uint32_t gSlot =
        FindGuidingCell(guidingCells, p, scene->worldBoundsMin, scene->worldBoundsInvDiag);
    *gSlotOut = gSlot;
    if (gSlot == kGuidingInvalidCell) {
        *alphaGuideOut = 0.0f;
        return false;
    }
    SurfaceClosure c{};
    LoadClosureSoADev(q, i, &c);
    float alphaGuide = ComputeClosureGuidingAlpha(guidingCells[gSlot], ns, c);
    *alphaGuideOut = alphaGuide;
    if (alphaGuide <= 0.0f) return false;

    float uBranch =
        SampleQmc1D(sampleKey, qmc.GuidePick(), HashCombine(seed, 0x7F4A7C15u), samplerCfg);
    if (uBranch >= alphaGuide) return false;

    bool isTransGuide = (c.flags & kClosureFlagHasTransmission) != 0u;
    float uPick =
        SampleQmc1D(sampleKey, qmc.GuideComp(), HashCombine(seed, 0x94D049BBu), samplerCfg);
    float guidePdf = 0.0f;
    Vec3f wiWorld = SampleGuidingMixtureHemisphere(guidingCells[gSlot], ns, isTransGuide, uBsdf,
                                                   uPick, &guidePdf);
    *wiWorldOut = wiWorld;

    Vec3f wo = DecodeOctUnit(q.woOct[i]);
    Frame frame = ((hitFlags & kClosureHitFlagHasTangent) != 0u && ClosureIsAnisotropic(c))
                      ? Frame::FromZAndTangent(ns, DecodeOctUnit(q.dpduOct[i]))
                      : Frame::FromZ(ns);
    Vec3f woLocal = frame.ToLocal(wo);
    Vec3f wiLoc = frame.ToLocal(wiWorld);
    if (!(wiLoc.z > 1e-4f || (isTransGuide && fabsf(wiLoc.z) > 1e-4f))) return true;

    ClosureEvalContext evalCtx{};
    evalCtx.dielectricELut = scene->dielectricELut;
    evalCtx.dielectricEAvgLut = scene->dielectricEAvgLut;
    evalCtx.sheenLtcLut = scene->sheenLtcLut;

    if constexpr (kSpectral) {
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(heroLambda, &sw);
        ClosureSpectralContext sctx = MakeClosureSpectralContext(*scene, etaIMatId, etaTMatId);
        ClosureSpectralEvalResult ev = EvalClosureStandardSpectral4Fwd(c, woLocal, wiLoc, sw, sctx);
        float combPdf = (1.0f - alphaGuide) * ev.pdfFwd + alphaGuide * guidePdf;
        if (combPdf > 1e-6f && MaxComponent4(ev.f4) > 0.0f) {
            float cosT = fabsf(Dot(ns, wiWorld));
            float4 w4 = Scale4(ev.f4, cosT / combPdf);
            *w4Out = w4;
            csOut->valid = IsFinite4(w4);
            csOut->wiLocal = wiLoc;
            csOut->f = Vec3f(ev.f4.x, ev.f4.y, ev.f4.z);
            csOut->pdfFwd = combPdf;
            csOut->isDelta = false;
            csOut->isTransmission = !SameHemisphere(woLocal, wiLoc);
            csOut->isDiffuse = ClosureSampleIsDiffuseDominant(c, woLocal, wiLoc, evalCtx);
            csOut->sampledRoughness = csOut->isDiffuse ? 1.0f : ClosureMinNonDeltaRoughness(c);
            if (hasGlass && csOut->isTransmission &&
                closure_detail::IsClosureDispersiveCtx(c, sctx)) {
                *termSecOut = true;
            }
        }
    } else {
        ClosureEvalResult ev = EvalClosureStandardFwd(c, woLocal, wiLoc, evalCtx);
        float combPdf = (1.0f - alphaGuide) * ev.pdfFwd + alphaGuide * guidePdf;
        if (combPdf > 1e-6f && Luminance(ev.f) > 0.0f) {
            csOut->valid = true;
            csOut->wiLocal = wiLoc;
            csOut->f = ev.f;
            csOut->pdfFwd = combPdf;
            csOut->isDelta = false;
            csOut->isTransmission = !SameHemisphere(woLocal, wiLoc);
            csOut->isDiffuse = ClosureSampleIsDiffuseDominant(c, woLocal, wiLoc, evalCtx);
            csOut->sampledRoughness = csOut->isDiffuse ? 1.0f : ClosureMinNonDeltaRoughness(c);
        }
    }
    return true;
}

template <bool kSpectral>
PBRT_D_NOINLINE void PushDielectricClosureBounceSoADev(
    const DeviceSceneView* __restrict__ scene, const ClosureQueue::View* __restrict__ qPtr,
    const RayQueue::View* __restrict__ nextRaysPtr, uint32_t i, uint8_t glassIdx,
    bool enteringGlass, Point3f p, Point3f nextOrig, Vec3f wiWorld, float4 outBeta4, Normal3f ns,
    float outPrevPdf, uint32_t nextFlags, uint32_t nextDepthState, float outSpread,
    float heroLambda, bool isTrans, bool isDelta, bool isDiffuseLobe, uint32_t nextPathState) {
    const ClosureQueue::View& q = *qPtr;
    const RayQueue::View& nextRays = *nextRaysPtr;
    uint4 h0 = LoadClosureHeader0(q, i);
    uint4 h1 = LoadClosureHeader1(q, i);
    uint4 glv2 = LoadClosureLobeVec(q, i, glassIdx, 2u);
    uint4 glv3 = LoadClosureLobeVec(q, i, glassIdx, 3u);
    uint32_t cFlags = h0.x;
    uint32_t sourceMatId = h0.y;
    float etaIOver = __uint_as_float(h1.x);
    float etaTOver = __uint_as_float(h1.y);
    float glEta = __uint_as_float(glv2.z);
    uint16_t glFlags = static_cast<uint16_t>(glv3.w & 0xFFFFu);

    bool isThinGlass =
        ((cFlags & kClosureFlagThinWalled) != 0u) || ((glFlags & kLobeFlagThinWalled) != 0u);
    uint32_t glassMatFlags = isThinGlass ? kMatFlagThinWalled : kMatFlagNone;
    bool glassTransBounce = isTrans && !isDiffuseLobe;
    MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
    uint32_t pix = q.pixelIdx[i];
    float nextConeWidth = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
    float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
    uint32_t bounceObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
    float diffEta = 1.0f;
    uint32_t diffFlags = 0u;
    uint32_t dstIdx = PushDielectricBounceRay(
        *scene, nextRays, medRef, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(outBeta4),
        kSpectral ? outBeta4.w : 0.0f, ns, outPrevPdf, pix, nextFlags, nextDepthState,
        nextConeWidth, outSpread, rayTime, kSpectral ? heroLambda : 0.0f, true, glassTransBounce,
        isDelta, sourceMatId, glassMatFlags, glEta, enteringGlass, etaIOver, etaTOver, &diffEta,
        &diffFlags, nextPathState, bounceObjId);
    if (nextRays.rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
        if (diffFlags != 0u) {
            StoreBounceRayDiffDev(nextRays.rayDiff, dstIdx, q.rayDiff, i, p, q.ngOct[i], q.woOct[i],
                                  wiWorld, diffEta, diffFlags, nextConeWidth, outSpread);
        } else {
            StoreConeRayDiffDev(nextRays.rayDiff, dstIdx, p, wiWorld, nextConeWidth, outSpread);
        }
    }
}

PBRT_D Frame BuildClosureShadingFrameSoADev(const ClosureQueue::View& q, uint32_t i,
                                            uint32_t cFlags, uint8_t cLobeCount, uint32_t hitFlags,
                                            bool isFastDiffuse, const Normal3f& ns) {
    if (!isFastDiffuse && (hitFlags & kClosureHitFlagHasTangent) != 0u &&
        ClosureIsAnisotropicSoADev(q, i, cFlags, cLobeCount)) {
        return Frame::FromZAndTangent(ns, DecodeOctUnit(q.dpduOct[i]));
    }
    return Frame::FromZ(ns);
}

void LaunchShadeStandardClosuresSpectral(
    bool restirMode, uint32_t grid, const StandardShadeViews* dViews, uint32_t depth,
    uint32_t sampleIdx, int maxDepth, int rrStartDepth, float indirectClamp, uint32_t activeWidth,
    uint32_t samplerCfg, uint32_t bounceCtrl, const GpuPassFilmView* passFilm,
    PrimaryGBuffer::View restirGb, RestirBounceFlags restirFlags,
    GiSnapshotBuffer::CaptureView giCap, const GuidingCell* guidingCells,
    GuidingPathBuffer::View guidingPaths, bool enableSmsCaustics, cudaStream_t stream);

} // namespace kernels
} // namespace pbrt
