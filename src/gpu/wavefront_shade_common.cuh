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
    const ClosureQueue::View* __restrict__ qPtr, uint32_t i, PrimaryGBuffer::View restirGb,
    RestirBounceFlags restirFlags, GiSnapshotBuffer::CaptureView giCap, bool hasAnyLight,
    bool canBounceNext) {
    const ClosureQueue::View& q = *qPtr;
    SurfaceClosure c{};
    LoadClosureSoADev(q, i, &c);
    if (ClosureHasFlag(c, kClosureFlagHasTransmission | kClosureFlagHasDelta |
                              kClosureFlagInterface | kClosureFlagUnlit | kClosureFlagHoldout |
                              kClosureFlagShadowCatcher)) {
        return 0u;
    }

    uint32_t pix = q.pixelIdx[i];
    Point3f p(q.px[i], q.py[i], q.pz[i]);
    float errDist = q.errDist[i];
    Vec3f wo = DecodeOctUnit(q.woOct[i]);
    Normal3f ng = DecodeOctNormal(q.ngOct[i]);
    Normal3f ns = DecodeOctNormal(q.nsOct[i]);
    Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
    float betaW = (q.betaW != nullptr) ? q.betaW[i] : 0.0f;
    float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;
    float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
    bool hasTangent = (q.hitFlags[i] & kClosureHitFlagHasTangent) != 0u;
    uint32_t dpduOct = hasTangent ? q.dpduOct[i] : 0u;

    Vec3f albedo = c.aovAlbedo;
    Vec3f specular(1.0f);
    Vec3f kVal(0.0f);
    float roughness = c.aovRoughness;
    float roughnessV = c.aovRoughness;
    float eta = 1.5f;
    Vec3f sheenColor = c.sheenColor;
    float iridescence = c.iridescence;
    float metallic = c.aovMetallic;
    float clearcoat = c.coatWeight;
    float clearcoatRoughness = 0.0f;
    bool hasMicrofacet = false;

    for (uint8_t j = 0u; j < c.lobeCount && j < kMaxClosureLobes; ++j) {
        const ClosureLobe& l = c.lobes[j];
        auto kind = static_cast<ClosureLobeKind>(l.kind);
        if (kind == ClosureLobeKind::kNone) continue;
        if (kind == ClosureLobeKind::kDiffuseEon || kind == ClosureLobeKind::kSubstrateDiffuse) {
            albedo = l.colorA;
            if (!hasMicrofacet) {
                roughness = l.roughnessU;
                roughnessV = l.roughnessV;
            }
        } else if (kind == ClosureLobeKind::kMicrofacetReflect) {
            auto fk = static_cast<LobeFresnelKind>(l.fresnelKind);
            if (fk == LobeFresnelKind::kPerfect) return 0u;
            hasMicrofacet = true;
            roughness = l.roughnessU;
            roughnessV = l.roughnessV;
            if (fk == LobeFresnelKind::kConductor) {
                specular = l.colorA;
                kVal = l.colorB;
                metallic = 1.0f;
            } else if (fk == LobeFresnelKind::kPrincipledF82) {
                albedo = l.colorA;
                specular = l.colorB;
                eta = l.eta;
                metallic = l.param0;
            } else {
                specular = l.colorA;
                eta = l.eta;
            }
        } else if (kind == ClosureLobeKind::kClearcoat) {
            clearcoat = l.param0;
            clearcoatRoughness = 0.5f * (l.roughnessU + l.roughnessV);
        } else if (kind == ClosureLobeKind::kSheenLtc) {
            sheenColor = l.colorA;
        }
    }

    bool isPureDiffuse =
        !ClosureHasFlag(c, kClosureFlagHasGlossy | kClosureFlagHasCoat | kClosureFlagHasSheen);
    bool roughEnoughForDi =
        isPureDiffuse || (roughness >= 0.22f && roughnessV >= 0.22f && clearcoat <= 0.1f);
    bool roughEnoughForGi = isPureDiffuse || (roughness >= 0.10f || roughnessV >= 0.10f);
    bool hasBeta = (fmaxf(fmaxf(beta.x, beta.y), fmaxf(beta.z, betaW)) > 0.0f);
    bool canDi = HasRestirBounceFlag(restirFlags, RestirBounceFlags::kDi) && roughEnoughForDi &&
                 hasAnyLight && hasBeta && (pix < restirGb.capacity);
    bool canGi = HasRestirBounceFlag(restirFlags, RestirBounceFlags::kGi) && roughEnoughForGi &&
                 hasBeta && canBounceNext && (pix < restirGb.capacity) && (pix < giCap.capacity);
    if (!canDi && !canGi) return 0u;

    Normal3f gbNg = (Dot(ng, wo) < 0.0f) ? -ng : ng;
    Normal3f gbNs = (Dot(ns, wo) < 0.0f) ? -ns : ns;
    Frame gbFrame = Frame::FromZ(gbNs);
    if (!isPureDiffuse && fabsf(roughness - roughnessV) > 1e-4f) {
        Vec3f dpduAniso = hasTangent ? DecodeOctUnit(dpduOct) : Vec3f(0.0f);
        gbFrame = Frame::FromZAndTangent(gbNs, dpduAniso);
    }
    restirGb.posErr[pix] = make_float4(p.x, p.y, p.z, errDist);
    restirGb.octFrames[pix] = make_uint4(EncodeOctUnit(gbNg), EncodeOctUnit(gbNs),
                                         EncodeOctUnit(wo), EncodeOctUnit(gbFrame.x));
    restirGb.albedoRoughU[pix] = make_float4(albedo.x, albedo.y, albedo.z, roughness);
    restirGb.specRoughV[pix] = make_float4(specular.x, specular.y, specular.z, roughnessV);
    restirGb.kEta[pix] = make_float4(kVal.x, kVal.y, kVal.z, eta);
    restirGb.sheenIrid[pix] = make_float4(sheenColor.x, sheenColor.y, sheenColor.z, iridescence);
    restirGb.metalCoatTime[pix] = make_float4(metallic, clearcoat, clearcoatRoughness, rayTime);
    restirGb.betaLambda[pix] = make_float4(beta.x, beta.y, beta.z, heroLambda);
    if (restirGb.betaW != nullptr) restirGb.betaW[pix] = betaW;
    restirGb.matId[pix] = c.sourceMatId;
    restirGb.valid[pix] = (canDi ? kGbFlagDiValid : 0u) | (canGi ? kGbFlagGiValid : 0u);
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
