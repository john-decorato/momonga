#include "gpu/caustics_sms.cuh"
#include "gpu/path_guiding.cuh"
#include "gpu/restir_di.cuh"
#include "gpu/restir_gi.cuh"
#include "gpu/wavefront_common.cuh"
#include "lights/env_map.cuh"
#include "lights/light_eval.cuh"
#include "materials/closure.cuh"
#include "media/medium.cuh"
#include "sampling/sampler.cuh"
#include "spectral/spectral_eval.cuh"

namespace pbrt {
namespace kernels {

__device__ __noinline__ uint8_t TryPopulateRestirGBufferFromSoADev(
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

__device__ __noinline__ void RecordGuidingPathVertex(GuidingPathBuffer::View guidingPaths,
                                                     Point3f p, Point3f worldBoundsMin,
                                                     Vec3f worldBoundsInvDiag, Vec3f wiWorld,
                                                     float bEnterLum, uint32_t pix,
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

__device__ __noinline__ float4 WriteGiCapFallbackDev(GiSnapshotBuffer::CaptureView giCap,
                                                     uint32_t pix, float4 beta4, float4 newBeta4,
                                                     Vec3f bsF, float bsPdf, float cosTerm,
                                                     float rrProb, float heroLambda) {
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

PBRT_D_NOINLINE void HandleClosureInterfaceSoADev(const DeviceSceneView* __restrict__ scene,
                                                  const ClosureQueue::View* __restrict__ qPtr,
                                                  const RayQueue::View* __restrict__ nextRays,
                                                  uint32_t i, uint32_t sourceMatId, uint32_t depth,
                                                  int maxDepth) {
    const ClosureQueue::View& q = *qPtr;
    uint32_t depthState =
        (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
    uint32_t surfDepth = UnpackSurfaceDepth(depthState);
    uint32_t passThrough = UnpackPassThroughCount(depthState);
    if (passThrough >= kMaxInterfacePassThrough || static_cast<int>(surfDepth) >= maxDepth) {
        return;
    }
    Point3f p(q.px[i], q.py[i], q.pz[i]);
    float errDist = q.errDist[i];
    Vec3f wo = DecodeOctUnit(q.woOct[i]);
    Normal3f ng = DecodeOctNormal(q.ngOct[i]);
    Normal3f ns = DecodeOctNormal(q.nsOct[i]);
    Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
    float betaW = (q.betaW != nullptr) ? q.betaW[i] : 0.0f;
    float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;
    uint32_t pix = q.pixelIdx[i];
    uint32_t hitFlags = q.hitFlags[i];

    bool enteringIface = (Dot(ng, wo) > 0.0f);
    MediumStack curSt = LoadMediumStack(q.medStackIds, q.medStackMeta, q.capacity, i);
    MediumStack nextSt =
        ResolveMediumInterfaceTransition(curSt, sourceMatId, enteringIface, scene->materials,
                                         scene->materialExt, 0xFFFFFFFFu, scene->media);
    PushPassThroughClosureRay(*nextRays, q, i, p, errDist, ng, ns, wo, beta, betaW, heroLambda, pix,
                              hitFlags, depthState, passThrough, surfDepth, maxDepth, nextSt);
}

template <bool kSpectral>
PBRT_D_NOINLINE bool ResolveClosureDielectricInterfaceSoADev(
    const DeviceSceneView* __restrict__ scene, const ClosureQueue::View* __restrict__ qPtr,
    const RayQueue::View* __restrict__ nextRays, uint32_t i, uint32_t cFlags, uint32_t sourceMatId,
    uint8_t cLobeCount, uint32_t depth, int maxDepth, Normal3f* __restrict__ nsInOut,
    bool* __restrict__ enteringGlassOut, uint8_t* __restrict__ glassIdxOut,
    uint32_t* __restrict__ etaIMatIdOut, uint32_t* __restrict__ etaTMatIdOut) {
    const ClosureQueue::View& q = *qPtr;
    uint16_t glassFlags = 0u;
    float glassEta = 1.5f;
    uint8_t glassIdx = ClosureFindGlassLobeSoADev(q, i, cLobeCount, &glassFlags, &glassEta);
    *glassIdxOut = glassIdx;
    if (glassIdx == 0xFFu) return true;

    Point3f p(q.px[i], q.py[i], q.pz[i]);
    float errDist = q.errDist[i];
    Vec3f wo = DecodeOctUnit(q.woOct[i]);
    Normal3f ng = DecodeOctNormal(q.ngOct[i]);
    Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
    float betaW = kSpectral ? ((q.betaW != nullptr) ? q.betaW[i] : 0.0f) : 0.0f;
    float heroLambda = kSpectral ? ((q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f) : 0.0f;
    uint32_t pix = q.pixelIdx[i];
    uint32_t hitFlags = q.hitFlags[i];
    uint32_t depthState =
        (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
    uint32_t surfDepth = UnpackSurfaceDepth(depthState);
    uint32_t passThrough = UnpackPassThroughCount(depthState);

    MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
    uint32_t topMedMatId = LoadTopDielectricMatIdRef(medRef, scene->materials);
    float etaIOver = -1.0f;
    float etaTOver = -1.0f;
    uint32_t etaIMatId = topMedMatId;
    uint32_t etaTMatId = kAirMediumEntry;
    if (!ResolveClosureDielectricInterface(*scene, q, i, *nextRays, sourceMatId, cFlags, glassFlags,
                                           glassEta, hitFlags, pix, p, errDist, ng, nsInOut, wo,
                                           beta, betaW, heroLambda, depthState, passThrough,
                                           surfDepth, maxDepth, topMedMatId, enteringGlassOut,
                                           &etaIOver, &etaTOver, &etaIMatId, &etaTMatId)) {
        return false;
    }
    if (etaIOver > 0.0f && etaTOver > 0.0f) {
        StoreClosureEtaOverridesSoA(q, i, etaIOver, etaTOver);
    }
    if constexpr (kSpectral) {
        StoreClosureSpectralGlassMetaSoA(q, i, etaIMatId, etaTMatId);
    }
    if (etaIMatIdOut != nullptr) *etaIMatIdOut = etaIMatId;
    if (etaTMatIdOut != nullptr) *etaTMatIdOut = etaTMatId;
    return true;
}

PBRT_D_NOINLINE void EvalStandardClosureRgbFromSoADev(const DeviceSceneView* __restrict__ scene,
                                                      const ClosureQueue::View* __restrict__ qPtr,
                                                      uint32_t i, Vec3f woLocal, Vec3f wiLocal,
                                                      bool wantLpe,
                                                      ClosureEvalResult* __restrict__ evOut,
                                                      uint8_t* __restrict__ lpeSymOut) {
    SurfaceClosure c{};
    LoadClosureSoADev(*qPtr, i, &c);
    ClosureEvalContext ctx{};
    ctx.dielectricELut = scene->dielectricELut;
    ctx.dielectricEAvgLut = scene->dielectricEAvgLut;
    ctx.sheenLtcLut = scene->sheenLtcLut;
    *evOut = EvalClosureStandardFwd(c, woLocal, wiLocal, ctx);
    if (wantLpe && lpeSymOut != nullptr) {
        *lpeSymOut = ClassifyClosureNeeLpeSymbol(c, woLocal, wiLocal, ctx);
    }
}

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

PBRT_D_NOINLINE void SampleStandardClosureRgbFromSoADev(const DeviceSceneView* __restrict__ scene,
                                                        const ClosureQueue::View* __restrict__ qPtr,
                                                        uint32_t i, Vec3f woLocal, Vec2f uBsdf,
                                                        float uChoice,
                                                        ClosureSample* __restrict__ csOut) {
    SurfaceClosure c{};
    LoadClosureSoADev(*qPtr, i, &c);
    ClosureEvalContext ctx{};
    ctx.dielectricELut = scene->dielectricELut;
    ctx.dielectricEAvgLut = scene->dielectricEAvgLut;
    ctx.sheenLtcLut = scene->sheenLtcLut;
    *csOut = SampleClosureStandardFwd(c, woLocal, uBsdf, uChoice, ctx);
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

template <bool kSpectral>
PBRT_D_NOINLINE bool SampleGuidedClosureBounceFromSoADev(
    const DeviceSceneView* __restrict__ scene, const GuidingCell* __restrict__ guidingCells,
    const ClosureQueue::View* __restrict__ qPtr, uint32_t i, Normal3f ns, uint32_t hitFlags,
    bool hasGlass, uint32_t etaIMatId, uint32_t etaTMatId, float heroLambda, uint32_t sampleKey,
    uint32_t basePair, uint32_t seed, uint32_t samplerCfg, Vec2f uBsdf, uint32_t* gSlotOut,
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
        SampleQmc1D(sampleKey, basePair * 2u + 7u, HashCombine(seed, 0x7F4A7C15u), samplerCfg);
    if (uBranch >= alphaGuide) return false;

    bool isTransGuide = (c.flags & kClosureFlagHasTransmission) != 0u;
    float uPick =
        SampleQmc1D(sampleKey, basePair * 2u + 8u, HashCombine(seed, 0x94D049BBu), samplerCfg);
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

PBRT_D bool IsFastDiffuseClosureSoADev(const ClosureQueue::View& q, uint32_t i, uint32_t cFlags,
                                       uint8_t cLobeCount, Vec3f* albOut = nullptr,
                                       float* roughOut = nullptr) {
#if defined(__CUDA_ARCH__)
    constexpr uint32_t kDisallowed =
        kClosureFlagHasGlossy | kClosureFlagHasDelta | kClosureFlagHasTransmission |
        kClosureFlagHasCoat | kClosureFlagHasSheen | kClosureFlagIridescent |
        kClosureFlagInterface | kClosureFlagUnlit | kClosureFlagHoldout |
        kClosureFlagShadowCatcher | kClosureFlagSubsurface | kClosureFlagHair | kClosureFlagLayered;
    if (cLobeCount != 1u || (cFlags & kDisallowed) != 0u ||
        (cFlags & kClosureFlagHasDiffuse) == 0u) {
        return false;
    }
    uint4 l0v3 = LoadClosureLobeVec(q, i, 0u, 3u);
    auto lKind = static_cast<ClosureLobeKind>(l0v3.z & 0xFFu);
    auto lAtten = static_cast<LobeAttenKind>((l0v3.z >> 16u) & 0xFFu);
    if (lKind != ClosureLobeKind::kDiffuseEon || lAtten != LobeAttenKind::kNone) {
        return false;
    }
    if (albOut != nullptr) {
        uint4 l0v0 = LoadClosureLobeVec(q, i, 0u, 0u);
        float opaqueScale = __uint_as_float(LoadClosureHeader2(q, i).w);
        *albOut = UnpackVec3FromUint4(l0v0) * (__uint_as_float(l0v0.w) * opaqueScale);
    }
    if (roughOut != nullptr) {
        *roughOut = __uint_as_float(LoadClosureLobeVec(q, i, 0u, 2u).x);
    }
    return true;
#else
    (void)q;
    (void)i;
    (void)cFlags;
    (void)cLobeCount;
    (void)albOut;
    (void)roughOut;
    return false;
#endif
}

PBRT_D uint8_t ClassifyFastGlossyClosureSoADev(const ClosureQueue::View& q, uint32_t i,
                                               uint32_t cFlags, uint8_t cLobeCount) {
#if defined(__CUDA_ARCH__)
    constexpr uint32_t kDisallowed =
        kClosureFlagHasTransmission | kClosureFlagHasCoat | kClosureFlagHasSheen |
        kClosureFlagIridescent | kClosureFlagInterface | kClosureFlagUnlit | kClosureFlagHoldout |
        kClosureFlagShadowCatcher | kClosureFlagSubsurface | kClosureFlagHair | kClosureFlagLayered;
    if ((cFlags & kDisallowed) != 0u) return 0u;
    if (cLobeCount == 1u) {
        uint4 l0v3 = LoadClosureLobeVec(q, i, 0u, 3u);
        auto lKind = static_cast<ClosureLobeKind>(l0v3.z & 0xFFu);
        auto fKind = static_cast<LobeFresnelKind>((l0v3.z >> 8u) & 0xFFu);
        if ((lKind == ClosureLobeKind::kDeltaReflect ||
             lKind == ClosureLobeKind::kMicrofacetReflect) &&
            (fKind == LobeFresnelKind::kPerfect || fKind == LobeFresnelKind::kConductor)) {
            return 1u;
        }
        return 0u;
    }
    if (cLobeCount == 2u) {
        uint4 l0v3 = LoadClosureLobeVec(q, i, 0u, 3u);
        uint4 l1v3 = LoadClosureLobeVec(q, i, 1u, 3u);
        auto k0 = static_cast<ClosureLobeKind>(l0v3.z & 0xFFu);
        auto f0 = static_cast<LobeFresnelKind>((l0v3.z >> 8u) & 0xFFu);
        auto k1 = static_cast<ClosureLobeKind>(l1v3.z & 0xFFu);
        auto a1 = static_cast<LobeAttenKind>((l1v3.z >> 16u) & 0xFFu);
        if (k0 == ClosureLobeKind::kMicrofacetReflect && f0 == LobeFresnelKind::kDielectric &&
            k1 == ClosureLobeKind::kDiffuseEon && a1 == LobeAttenKind::kDielectricPlastic) {
            return 2u;
        }
    }
#else
    (void)q;
    (void)i;
    (void)cFlags;
    (void)cLobeCount;
#endif
    return 0u;
}

PBRT_D bool IsFastGlassClosureSoADev(const ClosureQueue::View& q, uint32_t i, uint32_t cFlags,
                                     uint8_t cLobeCount) {
#if defined(__CUDA_ARCH__)
    constexpr uint32_t kDisallowed =
        kClosureFlagHasCoat | kClosureFlagHasSheen | kClosureFlagIridescent |
        kClosureFlagInterface | kClosureFlagUnlit | kClosureFlagHoldout |
        kClosureFlagShadowCatcher | kClosureFlagSubsurface | kClosureFlagHair | kClosureFlagLayered;
    if (cLobeCount != 1u || (cFlags & kDisallowed) != 0u) return false;
    uint4 l0v3 = LoadClosureLobeVec(q, i, 0u, 3u);
    auto lKind = static_cast<ClosureLobeKind>(l0v3.z & 0xFFu);
    auto fKind = static_cast<LobeFresnelKind>((l0v3.z >> 8u) & 0xFFu);
    if ((lKind != ClosureLobeKind::kDeltaGlass && lKind != ClosureLobeKind::kMicrofacetGlass) ||
        fKind != LobeFresnelKind::kDielectric) {
        return false;
    }
    return __uint_as_float(LoadClosureLobeVec(q, i, 0u, 0u).w) > 0.0f;
#else
    (void)q;
    (void)i;
    (void)cFlags;
    (void)cLobeCount;
    return false;
#endif
}

PBRT_D Vec3f EvalFastMetalMirrorDev(LobeFresnelKind fKind, const Vec3f& colorA, const Vec3f& colorB,
                                    float weight, float roughU, float roughV, float eta1,
                                    const Vec3f& wo, const Vec3f& wi, float* pdfOut) {
    *pdfOut = 0.0f;
    if (wo.z <= 1e-6f || wi.z <= 1e-6f) return Vec3f(0.0f);
    Vec3f wh = wo + wi;
    float whLen2 = LengthSquared(wh);
    if (whLen2 <= 1e-12f) return Vec3f(0.0f);
    wh = wh / sqrtf(whLen2);
    float woDotWh = Dot(wo, wh);
    if (woDotWh <= 1e-6f) return Vec3f(0.0f);
    float ax = RoughnessToAlpha(roughU);
    float ay = RoughnessToAlpha(roughV);
    float D = GGX_D(wh, ax, ay);
    float G = GGX_G(wo, wi, ax, ay);
    float specGeom = D * G / (4.0f * wo.z * wi.z);
    float specPdf = PdfGGXVNDF(wo, wh, ax, ay) / fmaxf(1e-6f, 4.0f * woDotWh);
    if (fKind == LobeFresnelKind::kPerfect) {
        *pdfOut = specPdf;
        return (weight > 0.0f) ? (colorA * (specGeom * weight)) : Vec3f(0.0f);
    }
    float rMean = 0.5f * (roughU + roughV);
    float msProb = (rMean > 0.02f) ? Clamp(1.0f - LookupGgxE(wo.z, rMean), 0.0f, 0.45f) : 0.0f;
    *pdfOut = Lerp(msProb, specPdf, CosineHemispherePdf(wi.z));
    if (weight <= 0.0f) return Vec3f(0.0f);
    Vec3f zero(0.0f);
    Vec3f res = EvalConductorLanesCore<Vec3f>(colorA, colorB, zero, zero, false, 0.0f, eta1,
                                              woDotWh, wo.z, wi.z, specGeom, rMean);
    return res * weight;
}

PBRT_D void EvalFastPlasticDev(const Vec3f& specCol, float w0, float roughU0, float roughV0,
                               float eta0, const Vec3f& alb, float w1, const Vec3f& dSpecCol,
                               float roughU1, float roughV1, float eta1L, float etaI, float p0,
                               float p1, const Vec3f& wo, const Vec3f& wi, Vec3f* fSpecOut,
                               Vec3f* fDiffOut, float* pdfOut) {
    *fSpecOut = Vec3f(0.0f);
    *fDiffOut = Vec3f(0.0f);
    *pdfOut = 0.0f;
    if (wo.z <= 1e-6f || wi.z <= 1e-6f) return;

    float pdf0 = 0.0f;
    Vec3f wh = wo + wi;
    float whLen2 = LengthSquared(wh);
    if (whLen2 > 1e-12f) {
        wh = wh / sqrtf(whLen2);
        float woDotWh = Dot(wo, wh);
        if (woDotWh > 1e-6f) {
            float ax = RoughnessToAlpha(roughU0);
            float ay = RoughnessToAlpha(roughV0);
            float D = GGX_D(wh, ax, ay);
            float G = GGX_G(wo, wi, ax, ay);
            float specGeom = D * G / (4.0f * wo.z * wi.z);
            pdf0 = PdfGGXVNDF(wo, wh, ax, ay) / fmaxf(1e-6f, 4.0f * woDotWh);
            if (w0 > 0.0f) {
                float F = FresnelDielectric(woDotWh, etaI, eta0);
                float f0 = DielectricF0(eta0, etaI);
                float fAvg = f0 + (1.0f - f0) * (1.0f / 21.0f);
                float ms = EvalKullaContyMultiScatterT<float>(fAvg, wo.z, wi.z,
                                                              0.5f * (roughU0 + roughV0));
                *fSpecOut = specCol * ((F * specGeom + ms) * w0);
            }
        }
    }

    float pdf1 = CosineHemispherePdf(wi.z);
    if (w1 > 0.0f) {
        Vec3f diff = EvalEonDiffuse(alb, roughU1, wo, wi);
        float f0d = DielectricF0(eta1L, etaI);
        float fAvgd = f0d + (1.0f - f0d) * (1.0f / 21.0f);
        Vec3f kD = ComputeReciprocalDiffAttenT<Vec3f>(
            wo.z, wi.z, 0.5f * (roughU1 + roughV1), dSpecCol * FresnelDielectric(wo.z, etaI, eta1L),
            dSpecCol * FresnelDielectric(wi.z, etaI, eta1L), dSpecCol * fAvgd);
        *fDiffOut = diff * kD * w1;
    }
    float pdfSum = p0 * pdf0 + p1 * pdf1;
    *pdfOut = isfinite(pdfSum) ? fmaxf(0.0f, pdfSum) : 0.0f;
}

PBRT_D Vec3f EvalFastMicrofacetGlassDev(const Vec3f& colorA, const Vec3f& colorB, float weight,
                                        float roughU, float roughV, float lobeEta, bool thinWalled,
                                        float etaI, float etaT, const float* dielectricELut,
                                        const float* dielectricEAvgLut, const Vec3f& wo,
                                        const Vec3f& wi, float* pdfOut) {
    *pdfOut = 0.0f;
    if (fabsf(wo.z) < 1e-6f || fabsf(wi.z) < 1e-6f) return Vec3f(0.0f);
    uint32_t gFlags = thinWalled ? kMatFlagThinWalled : kMatFlagNone;
    GlassMicrofacetTerms t = EvalGlassMirrorMicrofacet(
        roughU, roughV, lobeEta, gFlags, wo, wi, etaI, etaT, dielectricELut, dielectricEAvgLut);
    float F = 0.0f;
    if (t.cosH > 1e-6f) {
        F = FresnelDielectric(t.cosH, t.etaI, t.etaT);
        if (t.thinWalled && F < 1.0f) F = (2.0f * F) / (1.0f + F);
    }
    float pdf = 0.0f;
    float gs = CombineGlassMicrofacet<float>(t, F, F, &pdf);
    *pdfOut = pdf;
    if (weight <= 0.0f) return Vec3f(0.0f);
    Vec3f col = SameHemisphere(wo, wi) ? colorA : colorB;
    return col * (gs * weight);
}

__global__ __launch_bounds__(128, 3) void ShadeStandardDiffuseRgbKernel(
    const StandardShadeViews* __restrict__ views, uint32_t depth, uint32_t sampleIdx, int maxDepth,
    int rrStartDepth, float indirectClamp) {
    if (views == nullptr) return;
    const ClosureQueue::View& q = views->closures;
    if (q.count == nullptr || q.closureVecs == nullptr) return;
    uint32_t rawCount = q.count[kClosureCounterTotal];
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;
    uint32_t bucketMask = q.count[kClosureCounterBucketMask];
    if (bucketMask == 0u) bucketMask = kClosureBucketAll | kClosureBucketUnpartitioned;
    if ((bucketMask & kClosureBucketDiffuse) == 0u) return;
    uint32_t loopEnd = ((bucketMask & kClosureBucketUnpartitioned) == 0u &&
                        q.count[kClosureCounterMatteEnd] <= count)
                           ? q.count[kClosureCounterMatteEnd]
                           : count;
    if (loopEnd == 0u) return;

    const DeviceSceneView& scene = views->scene;
    const RayQueue::View& nextRays = views->nextRays;
    const ShadowRayQueue::View& shadowQ = views->shadowQ;
    const FilmBuffer::View& film = views->film;
    bool hasAnyLight = SceneHasAnyLight(scene);
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < loopEnd; i += stride) {
        uint4 h0 = LoadClosureHeader0(q, i);
        uint4 h7 = LoadClosureHeader7(q, i);
        uint32_t cFlags = h0.x;
        uint8_t cLobeCount = UnpackClosureLobeCount(h7);
        Vec3f diffAlb(0.0f);
        float diffRough = 0.0f;
        if (!IsFastDiffuseClosureSoADev(q, i, cFlags, cLobeCount, &diffAlb, &diffRough)) continue;

        uint32_t hitFlags = q.hitFlags[i];
        uint32_t pix = q.pixelIdx[i];
        bool isPrimaryAov = (hitFlags & kClosureHitFlagPrimaryAov) != 0u;
        if (isPrimaryAov && (hitFlags & kClosureHitFlagDeferredAlpha) != 0u) {
            AddFilmPrimaryAlpha(film, pix, 1.0f);
        }

        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctNormal(q.ngOct[i]);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
        uint32_t depthState =
            (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
        uint32_t surfDepth = UnpackSurfaceDepth(depthState);

        if ((hitFlags & kClosureHitFlagFromAreaLight) == 0u) {
            Vec3f emitCol = UnpackVec3FromUint4(LoadClosureHeader8(q, i));
            if (Luminance(emitCol) > 0.0f) {
                uint32_t emitPs = (q.pathState != nullptr) ? q.pathState[i] : 0u;
                EmitEvaluatedColorRadiance(scene, emitCol, beta, 0.0f, 0.0f, surfDepth, pix, film,
                                           emitPs);
            }
        }

        if (isPrimaryAov) {
            uint4 h6 = LoadClosureHeader6(q, i);
            AccumulatePrimaryMaterialAov(film, pix, UnpackVec3FromUint4(h7), ns, wo,
                                         __uint_as_float(h6.z), __uint_as_float(h6.w));
        }

        if ((cFlags & kClosureFlagSingleSided) != 0u && Dot(ng, wo) < 0.0f) continue;
        if (Dot(ng, wo) < 0.0f) ng = -ng;
        if (Dot(ns, wo) < 0.0f) ns = -ns;

        uint32_t basePair = 4u + depth * 8u;
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, film.activeWidth, sampleIdx, film.samplerCfg);
        MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};

        if (hasAnyLight) {
            float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
            uint32_t objId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
            Vec2f uLightPos = SampleQmc2D(sampleKey, basePair, seed, film.samplerCfg);
            float uLightPick = SampleQmc1D(sampleKey, basePair * 2u + 2u, seed, film.samplerCfg);
            UnifiedNeeSample nee =
                SampleUnifiedLightNEE(scene, p, errDist, ng, ns, true, uLightPick, uLightPos, false,
                                      rayTime, 0.0f, kVisDiffuse, objId);
            if (nee.valid) {
                float cosSurf = fabsf(Dot(ns, nee.wi));
                if (cosSurf > 0.0f) {
                    Frame frame = Frame::FromZ(ns);
                    Vec3f woLocal = frame.ToLocal(wo);
                    Vec3f wiLocal = frame.ToLocal(nee.wi);
                    if (woLocal.z > 0.0f && wiLocal.z > 0.0f) {
                        float stTerm =
                            (Dot(ns, nee.wi) > 0.0f) ? ShadowTerminatorTerm(ng, ns, nee.wi) : 1.0f;
                        Vec3f evF = EvalEonDiffuse(diffAlb, diffRough, woLocal, wiLocal);
                        float evPdf = wiLocal.z * kInvPi;
                        uint32_t shadowSlot = PushNeeShadowRgbSlot(
                            shadowQ, nee, beta, evF, evPdf, cosSurf * stTerm, surfDepth,
                            indirectClamp, pix, rayTime, 0.0f, medRef);
                        if (shadowSlot != 0xFFFFFFFFu && (shadowQ.shadowLinkMask != nullptr ||
                                                          shadowQ.shadowPassTag != nullptr)) {
                            StoreShadowPassSidecarsDev(
                                shadowQ.shadowLinkMask, shadowQ.shadowPassTag, shadowSlot,
                                scene.passRes, scene.infiniteLightCount, nee.packedShadowLight,
                                film.passFilm, q.pathState, i, kLpeReflectDiffuse);
                        }
                    }
                }
            }
        }

        if (static_cast<int>(surfDepth) + 1 >= maxDepth) continue;

        Vec2f uBsdf = SampleQmc2D(sampleKey, basePair + 2u, seed, film.samplerCfg);
        Frame frame = Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);
        Vec3f wi = SampleCosineHemisphere(uBsdf);
        if (woLocal.z <= 1e-6f || wi.z <= 1e-6f) continue;
        Vec3f f = EvalEonDiffuse(diffAlb, diffRough, woLocal, wi);
        float pdfFwd = wi.z * kInvPi;
        if (pdfFwd <= 1e-6f || !IsFinite(f)) continue;

        Vec3f wiWorld = Normalize(frame.ToWorld(wi));
        float cosTerm = fabsf(Dot(ns, wiWorld));
        Vec3f newBeta = beta * f * (cosTerm / pdfFwd);
        if (!IsFinite(newBeta) || MaxComponent(newBeta) <= 0.0f) continue;

        if (static_cast<int>(surfDepth) >= rrStartDepth) {
            float qProb = fminf(0.95f, MaxComponent(newBeta));
            float uRR = SampleQmc1D(sampleKey, basePair * 2u + 9u, HashCombine(seed, 0x165667B1u),
                                    film.samplerCfg);
            if (uRR >= qProb) continue;
            newBeta *= (1.0f / fmaxf(qProb, 1e-4f));
        }

        uint32_t nextPathState = 0u;
        if (q.pathState != nullptr) {
            uint32_t bounceMeta = PackBounceAdvanceMeta(kVisDiffuse, kLpeReflectDiffuse, true);
            if (!AdvancePathBounceStateDev(film.bounceCtrl, q.pathState, i, bounceMeta,
                                           film.passFilm, &nextPathState)) {
                continue;
            }
        }

        Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
        float nextConeWidth = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
        float nextConeSpread = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
        float outSpread = nextConeSpread + Clamp(diffRough, 0.0f, 1.0f) * 0.25f;
        float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
        uint32_t objId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
        uint32_t nextDepthState = WithRayVisMask(IncrementSurfaceDepth(depthState), kVisDiffuse);
        uint32_t dstIdx = PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), newBeta, ns,
                                      pdfFwd, pix, 0u, medRef, nextDepthState, nextConeWidth,
                                      outSpread, rayTime, 0.0f, 0.0f, nextPathState, objId);
        if (nextRays.rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
            StoreConeRayDiffDev(nextRays.rayDiff, dstIdx, p, wiWorld, nextConeWidth, outSpread);
        }
    }
}

__global__ __launch_bounds__(128, 3) void ShadeStandardFastGlossyRgbKernel(
    const StandardShadeViews* __restrict__ views, uint32_t depth, uint32_t sampleIdx, int maxDepth,
    int rrStartDepth, float indirectClamp, bool enableSmsCaustics) {
    if (views == nullptr) return;
    const ClosureQueue::View& q = views->closures;
    if (q.count == nullptr || q.closureVecs == nullptr) return;
    uint32_t rawCount = q.count[kClosureCounterTotal];
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;
    uint32_t bucketMask = q.count[kClosureCounterBucketMask];
    if (bucketMask == 0u) bucketMask = kClosureBucketAll | kClosureBucketUnpartitioned;
    if ((bucketMask & kClosureBucketGlossy) == 0u) return;
    uint32_t loopStart = ((bucketMask & kClosureBucketUnpartitioned) == 0u &&
                          q.count[kClosureCounterMatteEnd] <= count)
                             ? q.count[kClosureCounterMatteEnd]
                             : 0u;
    if (loopStart >= count) return;

    const DeviceSceneView& scene = views->scene;
    const RayQueue::View& nextRays = views->nextRays;
    const ShadowRayQueue::View& shadowQ = views->shadowQ;
    const FilmBuffer::View& film = views->film;
    bool hasAnyLight = SceneHasAnyLight(scene);
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = loopStart + blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint4 h0 = LoadClosureHeader0(q, i);
        uint4 h7 = LoadClosureHeader7(q, i);
        uint32_t cFlags = h0.x;
        uint8_t cLobeCount = UnpackClosureLobeCount(h7);
        uint8_t fastKind = ClassifyFastGlossyClosureSoADev(q, i, cFlags, cLobeCount);
        if (fastKind == 0u) continue;

        uint32_t hitFlags = q.hitFlags[i];
        uint32_t pix = q.pixelIdx[i];
        bool isPrimaryAov = (hitFlags & kClosureHitFlagPrimaryAov) != 0u;
        if (isPrimaryAov && (hitFlags & kClosureHitFlagDeferredAlpha) != 0u) {
            AddFilmPrimaryAlpha(film, pix, 1.0f);
        }

        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctNormal(q.ngOct[i]);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
        uint32_t depthState =
            (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
        uint32_t surfDepth = UnpackSurfaceDepth(depthState);

        if ((hitFlags & kClosureHitFlagFromAreaLight) == 0u) {
            Vec3f emitCol = UnpackVec3FromUint4(LoadClosureHeader8(q, i));
            if (Luminance(emitCol) > 0.0f) {
                uint32_t emitPs = (q.pathState != nullptr) ? q.pathState[i] : 0u;
                EmitEvaluatedColorRadiance(scene, emitCol, beta, 0.0f, 0.0f, surfDepth, pix, film,
                                           emitPs);
            }
        }

        if (isPrimaryAov) {
            uint4 h6 = LoadClosureHeader6(q, i);
            AccumulatePrimaryMaterialAov(film, pix, UnpackVec3FromUint4(h7), ns, wo,
                                         __uint_as_float(h6.z), __uint_as_float(h6.w));
        }

        if ((cFlags & kClosureFlagSingleSided) != 0u && Dot(ng, wo) < 0.0f) continue;
        if (Dot(ng, wo) < 0.0f) ng = -ng;
        if (Dot(ns, wo) < 0.0f) ns = -ns;

        uint4 h1 = LoadClosureHeader1(q, i);
        float etaIOver = __uint_as_float(h1.x);
        float eta1 = fmaxf(1e-4f, (etaIOver > 0.0f) ? etaIOver : __uint_as_float(h1.z));

        uint4 l0v0 = LoadClosureLobeVec(q, i, 0u, 0u);
        uint4 l0v1 = LoadClosureLobeVec(q, i, 0u, 1u);
        uint4 l0v2 = LoadClosureLobeVec(q, i, 0u, 2u);
        uint4 l0v3 = LoadClosureLobeVec(q, i, 0u, 3u);
        Vec3f l0ColA = UnpackVec3FromUint4(l0v0);
        float l0W = __uint_as_float(l0v0.w);
        Vec3f l0ColB = UnpackVec3FromUint4(l0v1);
        float l0Sw = fmaxf(0.0f, __uint_as_float(l0v1.w));
        float l0RoughU = __uint_as_float(l0v2.x);
        float l0RoughV = __uint_as_float(l0v2.y);
        float l0Eta = __uint_as_float(l0v2.z);
        auto l0Kind = static_cast<ClosureLobeKind>(l0v3.z & 0xFFu);
        auto l0FKind = static_cast<LobeFresnelKind>((l0v3.z >> 8u) & 0xFFu);

        bool isAniso = (fabsf(l0RoughU - l0RoughV) > 1e-4f);
        Frame frame = ((hitFlags & kClosureHitFlagHasTangent) != 0u && isAniso)
                          ? Frame::FromZAndTangent(ns, DecodeOctUnit(q.dpduOct[i]))
                          : Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);

        uint32_t basePair = 4u + depth * 8u;
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, film.activeWidth, sampleIdx, film.samplerCfg);
        MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};

        if (fastKind == 1u) {
            bool isDeltaMir = (l0Kind == ClosureLobeKind::kDeltaReflect);
            if (!isDeltaMir && hasAnyLight) {
                float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
                uint32_t objId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
                Vec2f uLightPos = SampleQmc2D(sampleKey, basePair, seed, film.samplerCfg);
                float uLightPick =
                    SampleQmc1D(sampleKey, basePair * 2u + 2u, seed, film.samplerCfg);
                UnifiedNeeSample nee =
                    SampleUnifiedLightNEE(scene, p, errDist, ng, ns, true, uLightPick, uLightPos,
                                          false, rayTime, 0.0f, kVisGlossy, objId);
                if (nee.valid) {
                    float cosSurf = fabsf(Dot(ns, nee.wi));
                    if (cosSurf > 0.0f) {
                        Vec3f wiLocal = frame.ToLocal(nee.wi);
                        float evPdf = 0.0f;
                        Vec3f evF =
                            EvalFastMetalMirrorDev(l0FKind, l0ColA, l0ColB, l0W, l0RoughU, l0RoughV,
                                                   eta1, woLocal, wiLocal, &evPdf);
                        float stTerm =
                            (Dot(ns, nee.wi) > 0.0f) ? ShadowTerminatorTerm(ng, ns, nee.wi) : 1.0f;
                        uint32_t shadowSlot = PushNeeShadowRgbSlot(
                            shadowQ, nee, beta, evF, evPdf, cosSurf * stTerm, surfDepth,
                            indirectClamp, pix, rayTime, 0.0f, medRef);
                        if (shadowSlot != 0xFFFFFFFFu && (shadowQ.shadowLinkMask != nullptr ||
                                                          shadowQ.shadowPassTag != nullptr)) {
                            StoreShadowPassSidecarsDev(
                                shadowQ.shadowLinkMask, shadowQ.shadowPassTag, shadowSlot,
                                scene.passRes, scene.infiniteLightCount, nee.packedShadowLight,
                                film.passFilm, q.pathState, i, kLpeReflectGlossy);
                        }
                    }
                }
            }

            if (static_cast<int>(surfDepth) + 1 >= maxDepth || woLocal.z <= 1e-6f) continue;

            Vec3f wiLocal(0.0f);
            Vec3f bsF(0.0f);
            float bsPdf = 0.0f;
            if (isDeltaMir) {
                wiLocal = Vec3f(-woLocal.x, -woLocal.y, woLocal.z);
                Vec3f F = (l0FKind == LobeFresnelKind::kConductor)
                              ? FresnelConductor(woLocal.z, Vec3f(eta1), l0ColA, l0ColB)
                              : l0ColA;
                bsF = F * (l0W / fmaxf(1e-6f, AbsCosTheta(wiLocal)));
                bsPdf = 1.0f;
            } else {
                Vec2f uBsdf = SampleQmc2D(sampleKey, basePair + 2u, seed, film.samplerCfg);
                bool sampleCos = false;
                if (l0FKind == LobeFresnelKind::kConductor) {
                    float rMean = 0.5f * (l0RoughU + l0RoughV);
                    float msProb = (rMean > 0.02f)
                                       ? Clamp(1.0f - LookupGgxE(woLocal.z, rMean), 0.0f, 0.45f)
                                       : 0.0f;
                    if (msProb > 0.0f) {
                        float uChoice =
                            SampleQmc1D(sampleKey, basePair * 2u + 6u,
                                        HashCombine(seed, 0x27D4EB2Du), film.samplerCfg);
                        sampleCos = (Clamp(uChoice, 0.0f, 0.999999f) >= (1.0f - msProb));
                    }
                }
                if (sampleCos) {
                    wiLocal = SampleCosineHemisphere(uBsdf);
                } else {
                    float ax = RoughnessToAlpha(l0RoughU);
                    float ay = RoughnessToAlpha(l0RoughV);
                    Vec3f wh = SampleGGXVNDF(woLocal, ax, ay, uBsdf);
                    wiLocal = Reflect(woLocal, wh);
                }
                if (wiLocal.z <= 1e-6f) continue;
                bsF = EvalFastMetalMirrorDev(l0FKind, l0ColA, l0ColB, l0W, l0RoughU, l0RoughV, eta1,
                                             woLocal, wiLocal, &bsPdf);
            }
            if (bsPdf <= 1e-6f || !IsFinite(bsF)) continue;

            Vec3f wiWorld = Normalize(frame.ToWorld(wiLocal));
            float cosTerm = isDeltaMir ? fabsf(wiLocal.z) : fabsf(Dot(ns, wiWorld));
            Vec3f newBeta = beta * bsF * (cosTerm / bsPdf);
            if (!IsFinite(newBeta) || MaxComponent(newBeta) <= 0.0f) continue;

            if (static_cast<int>(surfDepth) >= rrStartDepth) {
                float qProb = fminf(0.95f, MaxComponent(newBeta));
                float uRR = SampleQmc1D(sampleKey, basePair * 2u + 9u,
                                        HashCombine(seed, 0x165667B1u), film.samplerCfg);
                if (uRR >= qProb) continue;
                newBeta *= (1.0f / fmaxf(qProb, 1e-4f));
            }

            uint32_t nextPathState = 0u;
            if (q.pathState != nullptr) {
                float rEff = isDeltaMir ? 0.0f : Clamp(0.5f * (l0RoughU + l0RoughV), 0.0f, 1.0f);
                bool isNonSpec = !isDeltaMir && rEff >= kPathRegularizeMinRoughness;
                uint8_t lpeSym = isDeltaMir ? kLpeReflectSpecular : kLpeReflectGlossy;
                if (!AdvancePathBounceStateDev(film.bounceCtrl, q.pathState, i,
                                               PackBounceAdvanceMeta(kVisGlossy, lpeSym, isNonSpec),
                                               film.passFilm, &nextPathState)) {
                    continue;
                }
            }

            Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
            uint32_t nextFlags = isDeltaMir ? kPixelFlagSpecular : 0u;
            float nextConeWidth = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
            float nextConeSpread = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
            float aovRough = __uint_as_float(LoadClosureHeader6(q, i).z);
            float outSpread = nextConeSpread + (isDeltaMir ? 0.0f : (aovRough * 0.25f));
            float outPrevPdf = bsPdf;
            if (isDeltaMir && l0FKind == LobeFresnelKind::kPerfect && enableSmsCaustics &&
                scene.specularPrimCount > 0u && surfDepth >= 1u &&
                (hitFlags & kClosureHitFlagFromNonSms) == 0u) {
                outPrevPdf = -1.0f;
            }
            float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
            uint32_t objId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
            uint32_t nextDepthState = WithRayVisMask(IncrementSurfaceDepth(depthState), kVisGlossy);
            uint32_t dstIdx =
                PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), newBeta, ns, outPrevPdf,
                            pix, nextFlags, medRef, nextDepthState, nextConeWidth, outSpread,
                            rayTime, 0.0f, 0.0f, nextPathState, objId);
            if (nextRays.rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
                if (isDeltaMir) {
                    StoreBounceRayDiffDev(nextRays.rayDiff, dstIdx, q.rayDiff, i, p, q.ngOct[i],
                                          q.woOct[i], wiWorld, 1.0f, kRayDiffFlagDelta,
                                          nextConeWidth, outSpread);
                } else {
                    StoreConeRayDiffDev(nextRays.rayDiff, dstIdx, p, wiWorld, nextConeWidth,
                                        outSpread);
                }
            }
            continue;
        }

        uint4 l1v0 = LoadClosureLobeVec(q, i, 1u, 0u);
        uint4 l1v1 = LoadClosureLobeVec(q, i, 1u, 1u);
        uint4 l1v2 = LoadClosureLobeVec(q, i, 1u, 2u);
        Vec3f l1Alb = UnpackVec3FromUint4(l1v0);
        float l1W = __uint_as_float(l1v0.w);
        Vec3f l1SpecCol = UnpackVec3FromUint4(l1v1);
        float l1Sw = fmaxf(0.0f, __uint_as_float(l1v1.w));
        float l1RoughU = __uint_as_float(l1v2.x);
        float l1RoughV = __uint_as_float(l1v2.y);
        float l1Eta = __uint_as_float(l1v2.z);
        float swSum = l0Sw + l1Sw;
        float p0 = (swSum > 1e-8f) ? (l0Sw / swSum) : 0.5f;
        float p1 = (swSum > 1e-8f) ? (l1Sw / swSum) : 0.5f;

        if (hasAnyLight) {
            float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
            uint32_t objId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
            Vec2f uLightPos = SampleQmc2D(sampleKey, basePair, seed, film.samplerCfg);
            float uLightPick = SampleQmc1D(sampleKey, basePair * 2u + 2u, seed, film.samplerCfg);
            UnifiedNeeSample nee = SampleUnifiedLightNEE(
                scene, p, errDist, ng, ns, true, uLightPick, uLightPos, false, rayTime, 0.0f,
                static_cast<uint8_t>(kVisDiffuse | kVisGlossy), objId);
            if (nee.valid) {
                float cosSurf = fabsf(Dot(ns, nee.wi));
                if (cosSurf > 0.0f) {
                    Vec3f wiLocal = frame.ToLocal(nee.wi);
                    Vec3f fSpec(0.0f);
                    Vec3f fDiff(0.0f);
                    float evPdf = 0.0f;
                    EvalFastPlasticDev(l0ColA, l0W, l0RoughU, l0RoughV, l0Eta, l1Alb, l1W,
                                       l1SpecCol, l1RoughU, l1RoughV, l1Eta, eta1, p0, p1, woLocal,
                                       wiLocal, &fSpec, &fDiff, &evPdf);
                    float stTerm =
                        (Dot(ns, nee.wi) > 0.0f) ? ShadowTerminatorTerm(ng, ns, nee.wi) : 1.0f;
                    uint32_t shadowSlot = PushNeeShadowRgbSlot(
                        shadowQ, nee, beta, fSpec + fDiff, evPdf, cosSurf * stTerm, surfDepth,
                        indirectClamp, pix, rayTime, 0.0f, medRef);
                    if (shadowSlot != 0xFFFFFFFFu &&
                        (shadowQ.shadowLinkMask != nullptr || shadowQ.shadowPassTag != nullptr)) {
                        float dLum = Luminance(fDiff);
                        uint8_t neeSym = (dLum > 0.0f && dLum >= Luminance(fSpec))
                                             ? kLpeReflectDiffuse
                                             : kLpeReflectGlossy;
                        StoreShadowPassSidecarsDev(shadowQ.shadowLinkMask, shadowQ.shadowPassTag,
                                                   shadowSlot, scene.passRes,
                                                   scene.infiniteLightCount, nee.packedShadowLight,
                                                   film.passFilm, q.pathState, i, neeSym);
                    }
                }
            }
        }

        if (static_cast<int>(surfDepth) + 1 >= maxDepth || woLocal.z <= 1e-6f) continue;

        Vec2f uBsdf = SampleQmc2D(sampleKey, basePair + 2u, seed, film.samplerCfg);
        float uChoice = SampleQmc1D(sampleKey, basePair * 2u + 6u, HashCombine(seed, 0x27D4EB2Du),
                                    film.samplerCfg);
        float uc = Clamp(uChoice, 0.0f, 0.999999f);
        bool pickSpec = (uc < p0 && p0 > 0.0f) || (p1 <= 0.0f);
        Vec3f wiLocal(0.0f);
        if (pickSpec) {
            float ax = RoughnessToAlpha(l0RoughU);
            float ay = RoughnessToAlpha(l0RoughV);
            Vec3f wh = SampleGGXVNDF(woLocal, ax, ay, uBsdf);
            wiLocal = Reflect(woLocal, wh);
        } else {
            wiLocal = SampleCosineHemisphere(uBsdf);
        }
        if (wiLocal.z <= 1e-6f) continue;

        Vec3f fSpec(0.0f);
        Vec3f fDiff(0.0f);
        float bsPdf = 0.0f;
        EvalFastPlasticDev(l0ColA, l0W, l0RoughU, l0RoughV, l0Eta, l1Alb, l1W, l1SpecCol, l1RoughU,
                           l1RoughV, l1Eta, eta1, p0, p1, woLocal, wiLocal, &fSpec, &fDiff, &bsPdf);
        Vec3f bsF = fSpec + fDiff;
        if (bsPdf <= 1e-6f || !IsFinite(bsF)) continue;

        Vec3f wiWorld = Normalize(frame.ToWorld(wiLocal));
        float cosTerm = fabsf(Dot(ns, wiWorld));
        Vec3f newBeta = beta * bsF * (cosTerm / bsPdf);
        if (!IsFinite(newBeta) || MaxComponent(newBeta) <= 0.0f) continue;

        if (static_cast<int>(surfDepth) >= rrStartDepth) {
            float qProb = fminf(0.95f, MaxComponent(newBeta));
            float uRR = SampleQmc1D(sampleKey, basePair * 2u + 9u, HashCombine(seed, 0x165667B1u),
                                    film.samplerCfg);
            if (uRR >= qProb) continue;
            newBeta *= (1.0f / fmaxf(qProb, 1e-4f));
        }

        bool isDiff = !pickSpec;
        uint8_t nextVisMask = isDiff ? kVisDiffuse : kVisGlossy;
        uint32_t nextPathState = 0u;
        if (q.pathState != nullptr) {
            float rEff = isDiff ? 1.0f : Clamp(0.5f * (l0RoughU + l0RoughV), 0.0f, 1.0f);
            bool isNonSpec = isDiff || (rEff >= kPathRegularizeMinRoughness);
            uint8_t lpeSym = isDiff ? kLpeReflectDiffuse : kLpeReflectGlossy;
            if (!AdvancePathBounceStateDev(film.bounceCtrl, q.pathState, i,
                                           PackBounceAdvanceMeta(nextVisMask, lpeSym, isNonSpec),
                                           film.passFilm, &nextPathState)) {
                continue;
            }
        }

        Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
        float nextConeWidth = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
        float nextConeSpread = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
        float aovRough = __uint_as_float(LoadClosureHeader6(q, i).z);
        float outSpread = nextConeSpread + aovRough * 0.25f;
        float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
        uint32_t objId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
        uint32_t nextDepthState = WithRayVisMask(IncrementSurfaceDepth(depthState), nextVisMask);
        uint32_t dstIdx = PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), newBeta, ns,
                                      bsPdf, pix, 0u, medRef, nextDepthState, nextConeWidth,
                                      outSpread, rayTime, 0.0f, 0.0f, nextPathState, objId);
        if (nextRays.rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
            StoreConeRayDiffDev(nextRays.rayDiff, dstIdx, p, wiWorld, nextConeWidth, outSpread);
        }
    }
}

__global__ __launch_bounds__(128, 3) void ShadeStandardFastGlassRgbKernel(
    const StandardShadeViews* __restrict__ views, uint32_t depth, uint32_t sampleIdx, int maxDepth,
    int rrStartDepth, float indirectClamp, bool enableSmsCaustics) {
    if (views == nullptr) return;
    const ClosureQueue::View& q = views->closures;
    if (q.count == nullptr || q.closureVecs == nullptr) return;
    uint32_t rawCount = q.count[kClosureCounterTotal];
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;
    uint32_t bucketMask = q.count[kClosureCounterBucketMask];
    if (bucketMask == 0u) bucketMask = kClosureBucketAll | kClosureBucketUnpartitioned;
    if ((bucketMask & kClosureBucketGlass) == 0u) return;
    uint32_t loopStart = ((bucketMask & kClosureBucketUnpartitioned) == 0u &&
                          q.count[kClosureCounterGlossyEnd] <= count)
                             ? q.count[kClosureCounterGlossyEnd]
                             : 0u;
    if (loopStart >= count) return;

    const DeviceSceneView& scene = views->scene;
    const RayQueue::View& nextRays = views->nextRays;
    const ShadowRayQueue::View& shadowQ = views->shadowQ;
    const FilmBuffer::View& film = views->film;
    bool hasAnyLight = SceneHasAnyLight(scene);
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = loopStart + blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint4 h0 = LoadClosureHeader0(q, i);
        uint4 h7 = LoadClosureHeader7(q, i);
        uint32_t cFlags = h0.x;
        uint8_t cLobeCount = UnpackClosureLobeCount(h7);
        if (!IsFastGlassClosureSoADev(q, i, cFlags, cLobeCount)) continue;

        uint32_t hitFlags = q.hitFlags[i];
        uint32_t pix = q.pixelIdx[i];
        bool isPrimaryAov = (hitFlags & kClosureHitFlagPrimaryAov) != 0u;
        if (isPrimaryAov && (hitFlags & kClosureHitFlagDeferredAlpha) != 0u) {
            AddFilmPrimaryAlpha(film, pix, 1.0f);
        }

        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctNormal(q.ngOct[i]);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
        uint32_t depthState =
            (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
        uint32_t surfDepth = UnpackSurfaceDepth(depthState);

        if ((hitFlags & kClosureHitFlagFromAreaLight) == 0u) {
            Vec3f emitCol = UnpackVec3FromUint4(LoadClosureHeader8(q, i));
            if (Luminance(emitCol) > 0.0f) {
                uint32_t emitPs = (q.pathState != nullptr) ? q.pathState[i] : 0u;
                EmitEvaluatedColorRadiance(scene, emitCol, beta, 0.0f, 0.0f, surfDepth, pix, film,
                                           emitPs);
            }
        }

        if (isPrimaryAov) {
            uint4 h6 = LoadClosureHeader6(q, i);
            AccumulatePrimaryMaterialAov(film, pix, UnpackVec3FromUint4(h7), ns, wo,
                                         __uint_as_float(h6.z), __uint_as_float(h6.w));
        }

        uint8_t glassIdx = 0xFFu;
        bool enteringGlass = true;
        if (!ResolveClosureDielectricInterfaceSoADev<false>(
                &scene, &q, &nextRays, i, cFlags, h0.y, cLobeCount, depth, maxDepth, &ns,
                &enteringGlass, &glassIdx, nullptr, nullptr)) {
            continue;
        }
        if (glassIdx == 0xFFu) continue;

        uint4 h1 = LoadClosureHeader1(q, i);
        float etaIOver = __uint_as_float(h1.x);
        float etaTOver = __uint_as_float(h1.y);
        float med1 = fmaxf(1e-4f, __uint_as_float(h1.z));

        uint4 l0v0 = LoadClosureLobeVec(q, i, 0u, 0u);
        uint4 l0v1 = LoadClosureLobeVec(q, i, 0u, 1u);
        uint4 l0v2 = LoadClosureLobeVec(q, i, 0u, 2u);
        uint4 l0v3 = LoadClosureLobeVec(q, i, 0u, 3u);
        Vec3f colorA = UnpackVec3FromUint4(l0v0);
        float weight = __uint_as_float(l0v0.w);
        Vec3f colorB = UnpackVec3FromUint4(l0v1);
        float roughU = __uint_as_float(l0v2.x);
        float roughV = __uint_as_float(l0v2.y);
        float lobeEta = __uint_as_float(l0v2.z);
        auto lKind = static_cast<ClosureLobeKind>(l0v3.z & 0xFFu);
        uint16_t lFlags = static_cast<uint16_t>(l0v3.w & 0xFFFFu);
        bool thinWalled = (lFlags & kLobeFlagThinWalled) != 0u;
        bool isDeltaGlass = (lKind == ClosureLobeKind::kDeltaGlass);

        bool isAniso = (!isDeltaGlass && fabsf(roughU - roughV) > 1e-4f);
        Frame frame = ((hitFlags & kClosureHitFlagHasTangent) != 0u && isAniso)
                          ? Frame::FromZAndTangent(ns, DecodeOctUnit(q.dpduOct[i]))
                          : Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);
        if (fabsf(woLocal.z) < 1e-6f) continue;

        bool entering = (woLocal.z > 0.0f);
        float etaI =
            (etaIOver > 0.0f) ? etaIOver : (thinWalled ? med1 : (entering ? med1 : lobeEta));
        float etaT =
            (etaTOver > 0.0f) ? etaTOver : (thinWalled ? lobeEta : (entering ? lobeEta : med1));

        uint32_t basePair = 4u + depth * 8u;
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, film.activeWidth, sampleIdx, film.samplerCfg);
        MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};

        if (!isDeltaGlass && hasAnyLight) {
            float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
            uint32_t objId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
            Vec2f uLightPos = SampleQmc2D(sampleKey, basePair, seed, film.samplerCfg);
            float uLightPick = SampleQmc1D(sampleKey, basePair * 2u + 2u, seed, film.samplerCfg);
            Normal3f nRef = FaceForward(ns, wo);
            UnifiedNeeSample nee = SampleUnifiedLightNEE(
                scene, p, errDist, ng, nRef, false, uLightPick, uLightPos, false, rayTime, 0.0f,
                static_cast<uint8_t>(kVisGlossy | kVisTransmission), objId);
            if (nee.valid) {
                float cosSurf = fabsf(Dot(ns, nee.wi));
                if (cosSurf > 0.0f) {
                    Vec3f wiLocal = frame.ToLocal(nee.wi);
                    float evPdf = 0.0f;
                    Vec3f evF = EvalFastMicrofacetGlassDev(
                        colorA, colorB, weight, roughU, roughV, lobeEta, thinWalled, etaI, etaT,
                        scene.dielectricELut, scene.dielectricEAvgLut, woLocal, wiLocal, &evPdf);
                    uint32_t shadowSlot =
                        PushNeeShadowRgbSlot(shadowQ, nee, beta, evF, evPdf, cosSurf, surfDepth,
                                             indirectClamp, pix, rayTime, 0.0f, medRef);
                    if (shadowSlot != 0xFFFFFFFFu &&
                        (shadowQ.shadowLinkMask != nullptr || shadowQ.shadowPassTag != nullptr)) {
                        uint8_t neeSym =
                            (wiLocal.z * woLocal.z < 0.0f) ? kLpeTransmitGlossy : kLpeReflectGlossy;
                        StoreShadowPassSidecarsDev(shadowQ.shadowLinkMask, shadowQ.shadowPassTag,
                                                   shadowSlot, scene.passRes,
                                                   scene.infiniteLightCount, nee.packedShadowLight,
                                                   film.passFilm, q.pathState, i, neeSym);
                    }
                }
            }
        }

        if (static_cast<int>(surfDepth) + 1 >= maxDepth) continue;

        Vec2f uBsdf = SampleQmc2D(sampleKey, basePair + 2u, seed, film.samplerCfg);
        float uChoice = SampleQmc1D(sampleKey, basePair * 2u + 6u, HashCombine(seed, 0x27D4EB2Du),
                                    film.samplerCfg);
        float uInner = Clamp(uChoice, 0.0f, 0.999999f);

        Vec3f wiLocal(0.0f);
        Vec3f bsF(0.0f);
        float bsPdf = 0.0f;
        bool isTrans = false;
        if (isDeltaGlass) {
            float F = FresnelDielectric(fabsf(woLocal.z), etaI, etaT);
            if (thinWalled && F < 1.0f) F = (2.0f * F) / (1.0f + F);
            if (uInner < F || F >= 0.999999f) {
                wiLocal = Vec3f(-woLocal.x, -woLocal.y, woLocal.z);
                bsF = colorA * (F * weight / fmaxf(1e-6f, fabsf(wiLocal.z)));
                bsPdf = F;
            } else if (thinWalled) {
                wiLocal = -woLocal;
                isTrans = true;
                bsF = colorB * ((1.0f - F) * weight / fmaxf(1e-6f, fabsf(wiLocal.z)));
                bsPdf = 1.0f - F;
            } else {
                Normal3f nLoc = entering ? Normal3f(0.0f, 0.0f, 1.0f) : Normal3f(0.0f, 0.0f, -1.0f);
                if (!Refract(woLocal, nLoc, etaI / etaT, &wiLocal)) continue;
                isTrans = true;
                float factor = (etaI * etaI) / (etaT * etaT);
                bsF = colorB * ((1.0f - F) * weight * factor / fmaxf(1e-6f, fabsf(wiLocal.z)));
                bsPdf = 1.0f - F;
            }
        } else {
            float etaMatEff = thinWalled ? etaT : (entering ? etaT : etaI);
            GlassMultiScatterSetup ms =
                ComputeGlassMultiScatterSetup(roughU, roughV, etaMatEff, thinWalled, etaI, etaT,
                                              fabsf(woLocal.z), scene.dielectricELut);
            if (ms.msProb > 0.0f && uInner < ms.msProb) {
                float uBranch = uInner / ms.msProb;
                Vec3f wiCos = SampleCosineHemisphere(uBsdf);
                bool chooseReflect = (uBranch < ms.ratioR);
                wiLocal = chooseReflect ? (entering ? wiCos : -wiCos) : (entering ? -wiCos : wiCos);
                isTrans = !chooseReflect;
                if (fabsf(wiLocal.z) <= 1e-6f) continue;
            } else {
                float uRem = (ms.msProb > 0.0f)
                                 ? ((uInner - ms.msProb) / fmaxf(1e-6f, 1.0f - ms.msProb))
                                 : uInner;
                float ax = RoughnessToAlpha(ms.rEffU);
                float ay = RoughnessToAlpha(ms.rEffV);
                Vec3f woPos = entering ? woLocal : -woLocal;
                Vec3f wh = SampleGGXVNDF(woPos, ax, ay, uBsdf);
                Vec3f whVis = entering ? wh : -wh;
                float woDotWhVis = Dot(woLocal, whVis);
                if (woDotWhVis <= 1e-6f) continue;
                float F = FresnelDielectric(woDotWhVis, etaI, etaT);
                if (thinWalled && F < 1.0f) F = (2.0f * F) / (1.0f + F);
                if (uRem < F) {
                    wiLocal = Reflect(woLocal, whVis);
                    if (!SameHemisphere(woLocal, wiLocal)) continue;
                } else if (thinWalled) {
                    Vec3f wiRefl = Reflect(woLocal, whVis);
                    if (!SameHemisphere(woLocal, wiRefl)) continue;
                    wiLocal = Vec3f(wiRefl.x, wiRefl.y, -wiRefl.z);
                    isTrans = true;
                } else {
                    if (!Refract(woLocal, whVis, etaI / etaT, &wiLocal)) continue;
                    if (SameHemisphere(woLocal, wiLocal)) continue;
                    isTrans = true;
                }
            }
            bsF = EvalFastMicrofacetGlassDev(colorA, colorB, weight, roughU, roughV, lobeEta,
                                             thinWalled, etaI, etaT, scene.dielectricELut,
                                             scene.dielectricEAvgLut, woLocal, wiLocal, &bsPdf);
        }
        if (bsPdf <= 1e-6f || !IsFinite(bsF)) continue;

        Vec3f wiWorld = Normalize(frame.ToWorld(wiLocal));
        float cosTerm = isDeltaGlass ? fabsf(wiLocal.z) : fabsf(Dot(ns, wiWorld));
        Vec3f newBeta = beta * bsF * (cosTerm / bsPdf);
        if (!IsFinite(newBeta) || MaxComponent(newBeta) <= 0.0f) continue;

        if (static_cast<int>(surfDepth) >= rrStartDepth) {
            float qProb = fminf(0.95f, MaxComponent(newBeta));
            float uRR = SampleQmc1D(sampleKey, basePair * 2u + 9u, HashCombine(seed, 0x165667B1u),
                                    film.samplerCfg);
            if (uRR >= qProb) continue;
            newBeta *= (1.0f / fmaxf(qProb, 1e-4f));
        }

        uint8_t nextVisMask = isTrans ? kVisTransmission : kVisGlossy;
        uint32_t nextPathState = 0u;
        if (q.pathState != nullptr) {
            float rEff = isDeltaGlass ? 0.0f : Clamp(0.5f * (roughU + roughV), 0.0f, 1.0f);
            bool isNonSpec = !isDeltaGlass && rEff >= kPathRegularizeMinRoughness;
            uint8_t lpeSym = ClassifyBsdfLpeSymbol(isDeltaGlass, false, isTrans);
            if (!AdvancePathBounceStateDev(film.bounceCtrl, q.pathState, i,
                                           PackBounceAdvanceMeta(nextVisMask, lpeSym, isNonSpec),
                                           film.passFilm, &nextPathState)) {
                continue;
            }
        }

        Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
        uint32_t nextFlags = (isDeltaGlass ? kPixelFlagSpecular : 0u) | kPixelFlagTwoSided;
        float nextConeSpread = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
        float aovRough = __uint_as_float(LoadClosureHeader6(q, i).z);
        float outSpread = nextConeSpread + (isDeltaGlass ? 0.0f : (aovRough * 0.25f));
        float outPrevPdf = bsPdf;
        if (isDeltaGlass && enableSmsCaustics && scene.specularPrimCount > 0u && surfDepth >= 1u &&
            (hitFlags & kClosureHitFlagFromNonSms) == 0u) {
            outPrevPdf = -1.0f;
        }
        uint32_t nextDepthState = WithRayVisMask(IncrementSurfaceDepth(depthState), nextVisMask);
        PushDielectricClosureBounceSoADev<false>(
            &scene, &q, &nextRays, i, glassIdx, enteringGlass, p, nextOrig, wiWorld,
            make_float4(newBeta.x, newBeta.y, newBeta.z, 0.0f), ns, outPrevPdf, nextFlags,
            nextDepthState, outSpread, 0.0f, isTrans, isDeltaGlass, false, nextPathState);
    }
}

template <bool kRestirMode>
__global__ __launch_bounds__(128, 2) void ShadeStandardGeneralRgbKernel(
    const StandardShadeViews* __restrict__ views, uint32_t depth, uint32_t sampleIdx, int maxDepth,
    int rrStartDepth, float indirectClamp, PrimaryGBuffer::View restirGb,
    RestirBounceFlags restirFlags, GiSnapshotBuffer::CaptureView giCap,
    const GuidingCell* guidingCells, GuidingPathBuffer::View guidingPaths, bool enableSmsCaustics,
    bool skipFastPaths) {
    if (views == nullptr) return;
    const ClosureQueue::View& q = views->closures;
    if (q.count == nullptr || q.closureVecs == nullptr) return;
    uint32_t rawCount = q.count[kClosureCounterTotal];
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;
    if (skipFastPaths) {
        uint32_t bucketMask = q.count[kClosureCounterBucketMask];
        if (bucketMask != 0u && (bucketMask & kClosureBucketGeneral) == 0u) return;
    }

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
        if (skipFastPaths && (IsFastDiffuseClosureSoADev(q, i, cFlags, cLobeCount) ||
                              ClassifyFastGlossyClosureSoADev(q, i, cFlags, cLobeCount) != 0u ||
                              IsFastGlassClosureSoADev(q, i, cFlags, cLobeCount))) {
            continue;
        }
        uint32_t hitFlags = q.hitFlags[i];
        uint32_t pix = q.pixelIdx[i];
        bool isPrimaryAov = (hitFlags & kClosureHitFlagPrimaryAov) != 0u;
        bool isInterface = ClosureIsInterfaceSoADev(q, i, cFlags, cLobeCount);

        if (isPrimaryAov) {
            if ((cFlags & (kClosureFlagHoldout | kClosureFlagShadowCatcher)) != 0u) continue;
            if ((hitFlags & kClosureHitFlagDeferredAlpha) != 0u && !isInterface) {
                AddFilmPrimaryAlpha(film, pix, 1.0f);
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
            EmitEvaluatedColorRadiance(scene, emitCol, beta, 0.0f, 0.0f, surfDepth, pix, film,
                                       emitPs);
            continue;
        }

        if ((hitFlags & kClosureHitFlagFromAreaLight) == 0u) {
            Vec3f emitCol = UnpackVec3FromUint4(LoadClosureHeader8(q, i));
            if (Luminance(emitCol) > 0.0f) {
                uint32_t emitPs = (q.pathState != nullptr) ? q.pathState[i] : 0u;
                EmitEvaluatedColorRadiance(scene, emitCol, beta, 0.0f, 0.0f, surfDepth, pix, film,
                                           emitPs);
            }
        }

        bool hasAnyLight = SceneHasAnyLight(scene);
        uint8_t restirMask = 0u;
        if constexpr (kRestirMode) {
            restirMask =
                TryPopulateRestirGBufferFromSoADev(&q, i, restirGb, restirFlags, giCap, hasAnyLight,
                                                   static_cast<int>(surfDepth) + 1 < maxDepth);
        }

        if (isPrimaryAov) {
            uint4 h6 = LoadClosureHeader6(q, i);
            AccumulatePrimaryMaterialAov(film, pix, UnpackVec3FromUint4(h7), ns, wo,
                                         __uint_as_float(h6.z), __uint_as_float(h6.w));
        }

        uint8_t glassIdx = 0xFFu;
        bool enteringGlass = true;
        if ((cFlags & kClosureFlagHasTransmission) != 0u) {
            if (!ResolveClosureDielectricInterfaceSoADev<false>(
                    &scene, &q, &nextRays, i, cFlags, h0.y, cLobeCount, depth, maxDepth, &ns,
                    &enteringGlass, &glassIdx, nullptr, nullptr)) {
                continue;
            }
        }
        bool hasGlass = (glassIdx != 0xFFu);
        if (!hasGlass) {
            if ((cFlags & kClosureFlagSingleSided) != 0u &&
                (cFlags & kClosureFlagHasTransmission) == 0u && Dot(ng, wo) < 0.0f) {
                continue;
            }
            if (Dot(ng, wo) < 0.0f) ng = -ng;
            if (Dot(ns, wo) < 0.0f) ns = -ns;
        }

        bool isFastDiffuse = false;
        Vec3f fastDiffAlb(0.0f);
        float fastDiffRough = 0.0f;
        if (cLobeCount == 1u &&
            (cFlags & (kClosureFlagHasGlossy | kClosureFlagHasDelta | kClosureFlagHasTransmission |
                       kClosureFlagHasCoat | kClosureFlagHasSheen | kClosureFlagIridescent |
                       kClosureFlagInterface)) == 0u) {
            uint4 l0v3 = LoadClosureLobeVec(q, i, 0u, 3u);
            auto lKind = static_cast<ClosureLobeKind>(l0v3.z & 0xFFu);
            auto lAtten = static_cast<LobeAttenKind>((l0v3.z >> 16u) & 0xFFu);
            if (lKind == ClosureLobeKind::kDiffuseEon && lAtten == LobeAttenKind::kNone) {
                uint4 l0v0 = LoadClosureLobeVec(q, i, 0u, 0u);
                uint4 l0v2 = LoadClosureLobeVec(q, i, 0u, 2u);
                float opaqueScale = __uint_as_float(LoadClosureHeader2(q, i).w);
                isFastDiffuse = true;
                fastDiffAlb = UnpackVec3FromUint4(l0v0) * (__uint_as_float(l0v0.w) * opaqueScale);
                fastDiffRough = __uint_as_float(l0v2.x);
            }
        }

        uint32_t basePair = 4u + depth * 8u;
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, film.activeWidth, sampleIdx, film.samplerCfg);
        bool twoSidedCull = (cFlags & kClosureFlagHasTransmission) == 0u;
        bool isPureDelta =
            ((cFlags & kClosureFlagHasDelta) != 0u) &&
            ((cFlags & (kClosureFlagHasDiffuse | kClosureFlagHasGlossy | kClosureFlagHasCoat |
                        kClosureFlagHasSheen | kClosureFlagSubsurface)) == 0u);
        MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};

        if ((restirMask & 1u) == 0u && !isPureDelta && hasAnyLight) {
            Vec2f uLightPos = SampleQmc2D(sampleKey, basePair, seed, film.samplerCfg);
            float uLightPick = SampleQmc1D(sampleKey, basePair * 2u + 2u, seed, film.samplerCfg);
            Normal3f nRef = hasGlass ? FaceForward(ns, wo) : ns;
            uint8_t neeVisMask = isFastDiffuse ? kVisDiffuse : ClosureNeeVisMaskFromFlags(cFlags);
            uint32_t neeObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
            float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
            UnifiedNeeSample nee =
                SampleUnifiedLightNEE(scene, p, errDist, ng, nRef, twoSidedCull, uLightPick,
                                      uLightPos, false, rayTime, 0.0f, neeVisMask, neeObjId);
            if (nee.valid) {
                float cosSurf = fabsf(Dot(ns, nee.wi));
                if (cosSurf > 0.0f) {
                    Frame frame = BuildClosureShadingFrameSoADev(q, i, cFlags, cLobeCount, hitFlags,
                                                                 isFastDiffuse, ns);
                    Vec3f woLocal = frame.ToLocal(wo);
                    Vec3f wiLocal = frame.ToLocal(nee.wi);
                    float stTerm = (twoSidedCull && Dot(ns, nee.wi) > 0.0f)
                                       ? ShadowTerminatorTerm(ng, ns, nee.wi)
                                       : 1.0f;
                    uint8_t neeSym = isFastDiffuse ? kLpeReflectDiffuse : kLpeReflectGlossy;
                    Vec3f evF(0.0f);
                    float evPdf = 0.0f;
                    if (isFastDiffuse) {
                        if (woLocal.z > 0.0f && wiLocal.z > 0.0f) {
                            evF = EvalEonDiffuse(fastDiffAlb, fastDiffRough, woLocal, wiLocal);
                            evPdf = wiLocal.z * kInvPi;
                        }
                    } else {
                        bool wantLpe = (film.passFilm != nullptr) &&
                                       ((film.passFilm->passAovFlags & kPassAovLpe) != 0u);
                        ClosureEvalResult ev{};
                        EvalStandardClosureRgbFromSoADev(&scene, &q, i, woLocal, wiLocal, wantLpe,
                                                         &ev, &neeSym);
                        evF = ev.f;
                        evPdf = ev.pdfFwd;
                    }
                    uint32_t shadowSlot =
                        PushNeeShadowRgbSlot(shadowQ, nee, beta, evF, evPdf, cosSurf * stTerm,
                                             surfDepth, indirectClamp, pix, rayTime, 0.0f, medRef);
                    if (shadowSlot != 0xFFFFFFFFu &&
                        (shadowQ.shadowLinkMask != nullptr || shadowQ.shadowPassTag != nullptr)) {
                        StoreShadowPassSidecarsDev(shadowQ.shadowLinkMask, shadowQ.shadowPassTag,
                                                   shadowSlot, scene.passRes,
                                                   scene.infiniteLightCount, nee.packedShadowLight,
                                                   film.passFilm, q.pathState, i, neeSym);
                    }
                }
            }
        }

        if (static_cast<int>(surfDepth) + 1 >= maxDepth) {
            continue;
        }

        Vec2f uBsdf = SampleQmc2D(sampleKey, basePair + 2u, seed, film.samplerCfg);
        ClosureSample cs{};
        Vec3f wiWorld(0.0f);
        bool guideEligible = ((cFlags & kClosureFlagHasDelta) == 0u);
        uint32_t gSlot = kGuidingInvalidCell;
        float alphaGuide = 0.0f;
        bool sampledByGuiding = false;
        if (guidingCells != nullptr && guideEligible) {
            float4 dummyW4{};
            bool dummyTerm = false;
            sampledByGuiding = SampleGuidedClosureBounceFromSoADev<false>(
                &scene, guidingCells, &q, i, ns, hitFlags, hasGlass, kAirMediumEntry,
                kAirMediumEntry, 0.0f, sampleKey, basePair, seed, film.samplerCfg, uBsdf, &gSlot,
                &alphaGuide, &cs, &wiWorld, &dummyW4, &dummyTerm);
        }

        if (!sampledByGuiding) {
            Frame frame = BuildClosureShadingFrameSoADev(q, i, cFlags, cLobeCount, hitFlags,
                                                         isFastDiffuse, ns);
            Vec3f woLocal = frame.ToLocal(wo);
            if (isFastDiffuse) {
                Vec3f wi = SampleCosineHemisphere(uBsdf);
                if (woLocal.z > 1e-6f && wi.z > 1e-6f) {
                    cs.wiLocal = wi;
                    cs.f = EvalEonDiffuse(fastDiffAlb, fastDiffRough, woLocal, wi);
                    cs.pdfFwd = wi.z * kInvPi;
                    cs.isDelta = false;
                    cs.isTransmission = false;
                    cs.isDiffuse = true;
                    cs.lobeFlags = kLobeFlagReflection | kLobeFlagDiffuse;
                    cs.lobeKind = ClosureLobeKind::kDiffuseEon;
                    cs.sampledRoughness = 1.0f;
                    cs.valid = IsFinite(cs.f);
                }
            } else {
                float uChoice = SampleQmc1D(sampleKey, basePair * 2u + 6u,
                                            HashCombine(seed, 0x27D4EB2Du), film.samplerCfg);
                SampleStandardClosureRgbFromSoADev(&scene, &q, i, woLocal, uBsdf, uChoice, &cs);
            }
            if (cs.valid) {
                wiWorld = Normalize(frame.ToWorld(cs.wiLocal));
                if (alphaGuide > 0.0f && !cs.isDelta && cs.pdfFwd > 1e-6f) {
                    bool isTransGuide = (cFlags & kClosureFlagHasTransmission) != 0u;
                    float guidePdf = EvalGuidingCellPdfHemisphere(guidingCells[gSlot], ns,
                                                                  isTransGuide, wiWorld);
                    cs.pdfFwd = (1.0f - alphaGuide) * cs.pdfFwd + alphaGuide * guidePdf;
                }
            }
        }

        if (!cs.valid || cs.pdfFwd <= 1e-6f) {
            if constexpr (kRestirMode) {
                if ((restirMask & 2u) != 0u) {
                    giCap.bounceBetaPdf[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    giCap.giValid[pix] = GiReservoirState::kEmpty;
                }
            }
            continue;
        }

        float cosTerm = cs.isDelta ? fabsf(cs.wiLocal.z) : fabsf(Dot(ns, wiWorld));
        Vec3f newBeta = beta * cs.f * (cosTerm / cs.pdfFwd);
        if (!IsFinite(newBeta) || MaxComponent(newBeta) <= 0.0f) {
            if constexpr (kRestirMode) {
                if ((restirMask & 2u) != 0u) {
                    giCap.bounceBetaPdf[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    giCap.giValid[pix] = GiReservoirState::kEmpty;
                }
            }
            continue;
        }

        float rrProb = 1.0f;
        if (static_cast<int>(surfDepth) >= rrStartDepth) {
            float qProb = fminf(0.95f, MaxComponent(newBeta));
            float uRR = SampleQmc1D(sampleKey, basePair * 2u + 9u, HashCombine(seed, 0x165667B1u),
                                    film.samplerCfg);
            if (uRR >= qProb) {
                if constexpr (kRestirMode) {
                    if ((restirMask & 2u) != 0u) {
                        giCap.bounceBetaPdf[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        giCap.giValid[pix] = GiReservoirState::kEmpty;
                    }
                }
                continue;
            }
            rrProb = qProb;
            newBeta *= (1.0f / fmaxf(qProb, 1e-4f));
        }

        Vec3f outBeta = newBeta;
        if constexpr (kRestirMode) {
            if ((restirMask & 2u) != 0u && !cs.isDelta) {
                float4 ob4 =
                    WriteGiCapFallbackDev(giCap, pix, make_float4(beta.x, beta.y, beta.z, 0.0f),
                                          make_float4(newBeta.x, newBeta.y, newBeta.z, 0.0f), cs.f,
                                          cs.pdfFwd, cosTerm, rrProb, 0.0f);
                outBeta = BetaVec3(ob4);
            }
        }

        if (guideEligible && guidingPaths.cellKey != nullptr && depth < kGuidingMaxTrainDepth &&
            guidingPaths.frameWidth > 0u && guidingPaths.tileW > 0u) {
            RecordGuidingPathVertex(guidingPaths, p, scene.worldBoundsMin, scene.worldBoundsInvDiag,
                                    wiWorld, Luminance(beta), pix, depth);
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
            if (!AdvancePathBounceStateDev(film.bounceCtrl, q.pathState, i, bounceMeta,
                                           film.passFilm, &nextPathState)) {
                if constexpr (kRestirMode) {
                    if ((restirMask & 2u) != 0u) {
                        giCap.bounceBetaPdf[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        giCap.giValid[pix] = GiReservoirState::kEmpty;
                    }
                }
                continue;
            }
        }

        Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
        uint32_t nextFlags = (cs.isDelta ? kPixelFlagSpecular : 0u) |
                             (((restirMask & 1u) != 0u) ? kPixelFlagRestirHandled : 0u) |
                             (twoSidedCull ? 0u : kPixelFlagTwoSided);
        float nextConeWidth = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
        float nextConeSpread = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
        float aovRough = isFastDiffuse ? Clamp(fastDiffRough, 0.0f, 1.0f)
                                       : __uint_as_float(LoadClosureHeader6(q, i).z);
        float outSpread = nextConeSpread + (cs.isDelta ? 0.0f : (aovRough * 0.25f));
        float outPrevPdf = cs.pdfFwd;
        if (cs.isDelta && enableSmsCaustics && scene.specularPrimCount > 0u && surfDepth >= 1u &&
            (hitFlags & kClosureHitFlagFromNonSms) == 0u &&
            ClosureIsSmsSpecularLobeSoADev(q, i, cLobeCount, cs)) {
            outPrevPdf = -1.0f;
        }
        uint32_t nextDepthState = WithRayVisMask(IncrementSurfaceDepth(depthState), nextVisMask);
        if (hasGlass) {
            PushDielectricClosureBounceSoADev<false>(
                &scene, &q, &nextRays, i, glassIdx, enteringGlass, p, nextOrig, wiWorld,
                make_float4(outBeta.x, outBeta.y, outBeta.z, 0.0f), ns, outPrevPdf, nextFlags,
                nextDepthState, outSpread, 0.0f, cs.isTransmission, cs.isDelta, isDiffuseLobe,
                nextPathState);
        } else {
            uint32_t bounceObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
            float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
            uint32_t dstIdx =
                PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), outBeta, ns, outPrevPdf,
                            pix, nextFlags, medRef, nextDepthState, nextConeWidth, outSpread,
                            rayTime, 0.0f, 0.0f, nextPathState, bounceObjId);
            if (nextRays.rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
                if (cs.isDelta) {
                    StoreBounceRayDiffDev(nextRays.rayDiff, dstIdx, q.rayDiff, i, p, q.ngOct[i],
                                          q.woOct[i], wiWorld, 1.0f, kRayDiffFlagDelta,
                                          nextConeWidth, outSpread);
                } else {
                    StoreConeRayDiffDev(nextRays.rayDiff, dstIdx, p, wiWorld, nextConeWidth,
                                        outSpread);
                }
            }
        }
    }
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
            restirMask =
                TryPopulateRestirGBufferFromSoADev(&q, i, restirGb, restirFlags, giCap, hasAnyLight,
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

        uint32_t basePair = 4u + depth * 8u;
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, film.activeWidth, sampleIdx, film.samplerCfg);
        bool twoSidedCull = (cFlags & kClosureFlagHasTransmission) == 0u;
        Vec2f uLightPos = SampleQmc2D(sampleKey, basePair, seed, film.samplerCfg);
        float uLightPick = SampleQmc1D(sampleKey, basePair * 2u + 2u, seed, film.samplerCfg);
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

        uint32_t basePair = 4u + depth * 8u;
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, activeWidth, sampleIdx, samplerCfg);
        Vec2f uBsdf = SampleQmc2D(sampleKey, basePair + 2u, seed, samplerCfg);

        ClosureSample cs{};
        float4 w4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        bool termSec = false;
        Vec3f wiWorld(0.0f);
        bool guideEligible = ((cFlags & kClosureFlagHasDelta) == 0u);
        uint32_t gSlot = kGuidingInvalidCell;
        float alphaGuide = 0.0f;
        bool sampledByGuiding = false;
        if (guidingCells != nullptr && guideEligible) {
            sampledByGuiding = SampleGuidedClosureBounceFromSoADev<true>(
                &scene, guidingCells, &q, i, ns, hitFlags, hasGlass, etaIMatId, etaTMatId,
                heroLambda, sampleKey, basePair, seed, samplerCfg, uBsdf, &gSlot, &alphaGuide, &cs,
                &wiWorld, &w4, &termSec);
        }

        if (!sampledByGuiding) {
            Frame frame =
                BuildClosureShadingFrameSoADev(q, i, cFlags, cLobeCount, hitFlags, false, ns);
            Vec3f woLocal = frame.ToLocal(wo);
            float uChoice = SampleQmc1D(sampleKey, basePair * 2u + 6u,
                                        HashCombine(seed, 0x27D4EB2Du), samplerCfg);
            ClosureSpectralSample ssp{};
            SampleStandardClosureSpectralFromSoADev(&scene, &q, i, woLocal, uBsdf, uChoice,
                                                    heroLambda, etaIMatId, etaTMatId, &ssp);
            cs = ssp.sample;
            w4 = ssp.w4;
            termSec = ssp.terminateSecondary;
            if (cs.valid) {
                wiWorld = Normalize(frame.ToWorld(cs.wiLocal));
                if (alphaGuide > 0.0f && !cs.isDelta && cs.pdfFwd > 1e-6f) {
                    bool isTransGuide = (cFlags & kClosureFlagHasTransmission) != 0u;
                    float guidePdf = EvalGuidingCellPdfHemisphere(guidingCells[gSlot], ns,
                                                                  isTransGuide, wiWorld);
                    float bsdfPdf = cs.pdfFwd;
                    float combPdf = (1.0f - alphaGuide) * bsdfPdf + alphaGuide * guidePdf;
                    if (combPdf > 1e-6f) {
                        w4 = Scale4(w4, bsdfPdf / combPdf);
                        cs.pdfFwd = combPdf;
                    }
                }
            }
        }

        if (!cs.valid || cs.pdfFwd <= 1e-6f) {
            if constexpr (kRestirMode) {
                if ((restirMask & 2u) != 0u) {
                    giCap.bounceBetaPdf[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    giCap.giValid[pix] = GiReservoirState::kEmpty;
                }
            }
            continue;
        }

        float cosTerm = cs.isDelta ? fabsf(cs.wiLocal.z) : fabsf(Dot(ns, wiWorld));
        float4 newBeta4 = Mul4(beta4, w4);
        if (termSec && heroLambda > 0.0f) {
            heroLambda = -heroLambda;
            newBeta4 = TerminateSecondary4(newBeta4);
        }
        if (!IsFinite4(newBeta4) || MaxComponent4(newBeta4) <= 0.0f) {
            if constexpr (kRestirMode) {
                if ((restirMask & 2u) != 0u) {
                    giCap.bounceBetaPdf[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    giCap.giValid[pix] = GiReservoirState::kEmpty;
                }
            }
            continue;
        }

        float rrProb = 1.0f;
        if (static_cast<int>(surfDepth) >= rrStartDepth) {
            float qProb = fminf(0.95f, MaxComponent4(newBeta4));
            float uRR = SampleQmc1D(sampleKey, basePair * 2u + 9u, HashCombine(seed, 0x165667B1u),
                                    samplerCfg);
            if (uRR >= qProb) {
                if constexpr (kRestirMode) {
                    if ((restirMask & 2u) != 0u) {
                        giCap.bounceBetaPdf[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        giCap.giValid[pix] = GiReservoirState::kEmpty;
                    }
                }
                continue;
            }
            rrProb = qProb;
            newBeta4 = Scale4(newBeta4, 1.0f / fmaxf(qProb, 1e-4f));
        }

        float4 outBeta4 = newBeta4;
        if constexpr (kRestirMode) {
            if ((restirMask & 2u) != 0u && !cs.isDelta) {
                outBeta4 = WriteGiCapFallbackDev(giCap, pix, beta4, newBeta4, cs.f, cs.pdfFwd,
                                                 cosTerm, rrProb, heroLambda);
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
                if constexpr (kRestirMode) {
                    if ((restirMask & 2u) != 0u) {
                        giCap.bounceBetaPdf[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        giCap.giValid[pix] = GiReservoirState::kEmpty;
                    }
                }
                continue;
            }
        }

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
                &scene, &q, &nextRays, i, glassIdx, enteringGlass, p, nextOrig, wiWorld, outBeta4,
                ns, outPrevPdf, nextFlags, nextDepthState, outSpread, heroLambda, cs.isTransmission,
                cs.isDelta, isDiffuseLobe, nextPathState);
        } else {
            uint32_t bounceObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
            float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
            uint32_t dstIdx =
                PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(outBeta4), ns,
                            outPrevPdf, pix, nextFlags, medRef, nextDepthState, nextConeWidth,
                            outSpread, rayTime, heroLambda, outBeta4.w, nextPathState, bounceObjId);
            if (nextRays.rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
                if (cs.isDelta) {
                    StoreBounceRayDiffDev(nextRays.rayDiff, dstIdx, q.rayDiff, i, p, q.ngOct[i],
                                          q.woOct[i], wiWorld, 1.0f, kRayDiffFlagDelta,
                                          nextConeWidth, outSpread);
                } else {
                    StoreConeRayDiffDev(nextRays.rayDiff, dstIdx, p, wiWorld, nextConeWidth,
                                        outSpread);
                }
            }
        }
    }
}

template <bool kSpectral>
__global__ __launch_bounds__(128, kSpectral ? 2 : 3) void EvalSmsCausticsClosureKernel(
    DeviceSceneView scene, ClosureQueue::View q, uint32_t depth, uint32_t sampleIdx,
    float indirectClamp, ShadowRayQueue::View shadowQ, SmsCausticBuffer::View smsBuf) {
    if (q.count == nullptr || q.closureVecs == nullptr) return;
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
        SurfaceClosure c{};
        LoadClosureSoADev(q, i, &c);
        if (ClosureIsInterface(c) || !ClosureHasNonDelta(c)) {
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

        SmsCausticResult res{};
        if (!TrySolveSmsCausticClosure<kSpectral>(scene, p, errDist, ng, ns, hasTangent, dpduOct, c,
                                                  wo, sampleIdx, seed, rayTime, heroLambda,
                                                  topMedMatId, &res)) {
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
    DeviceSceneView scene, SmsCausticBuffer::View smsBuf, ShadowRayQueue::View shadowQ,
    const uint8_t* smsOccluded, uint32_t sampleIdx, FilmBuffer::View film) {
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
    DeviceSceneView scene, ClosureQueue::View q, uint32_t depth, uint32_t sampleIdx,
    ShadowRayQueue::View shadowQ, FilmBuffer::View film) {
    if (q.count == nullptr || q.closureVecs == nullptr) return;
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        if ((q.hitFlags[i] & kClosureHitFlagPrimaryAov) == 0u) continue;
        if ((LoadClosureHeader0(q, i).x & kClosureFlagShadowCatcher) == 0u) continue;
        ShadePrimaryShadowCatcherClosureDev(scene, q, i, depth, sampleIdx, shadowQ, film);
    }
}

void LaunchEvalShadowCatcherClosure(uint32_t grid, DeviceSceneView scene, ClosureQueue::View q,
                                    uint32_t depth, uint32_t sampleIdx,
                                    ShadowRayQueue::View shadowQ, FilmBuffer::View film,
                                    cudaStream_t stream) {
    EvalShadowCatcherClosureKernel<<<grid, kBlockSize, 0, stream>>>(scene, q, depth, sampleIdx,
                                                                    shadowQ, film);
    CUDA_CHECK_LAST();
}

void LaunchEvalProceduralShaders(uint32_t grid, DeviceSceneView scene, MaterialEvalQueue::View q,
                                 cudaStream_t stream) {
    EvalProceduralShadersKernel<<<grid, kBlockSize, 0, stream>>>(scene, q);
    CUDA_CHECK_LAST();
}

void LaunchShadeStandardClosures(
    bool spectral, bool restirMode, uint32_t grid, const StandardShadeViews* dViews, uint32_t depth,
    uint32_t sampleIdx, int maxDepth, int rrStartDepth, float indirectClamp, uint32_t activeWidth,
    uint32_t samplerCfg, uint32_t bounceCtrl, const GpuPassFilmView* passFilm,
    PrimaryGBuffer::View restirGb, RestirBounceFlags restirFlags,
    GiSnapshotBuffer::CaptureView giCap, const GuidingCell* guidingCells,
    GuidingPathBuffer::View guidingPaths, bool enableSmsCaustics, cudaStream_t stream) {
    if (!spectral) {
        if (!restirMode && guidingCells == nullptr) {
            ShadeStandardDiffuseRgbKernel<<<grid, kBlockSize, 0, stream>>>(
                dViews, depth, sampleIdx, maxDepth, rrStartDepth, indirectClamp);
            CUDA_CHECK_LAST();
            ShadeStandardFastGlossyRgbKernel<<<grid, kBlockSize, 0, stream>>>(
                dViews, depth, sampleIdx, maxDepth, rrStartDepth, indirectClamp, enableSmsCaustics);
            CUDA_CHECK_LAST();
            ShadeStandardFastGlassRgbKernel<<<grid, kBlockSize, 0, stream>>>(
                dViews, depth, sampleIdx, maxDepth, rrStartDepth, indirectClamp, enableSmsCaustics);
            CUDA_CHECK_LAST();
            ShadeStandardGeneralRgbKernel<false><<<grid, kBlockSize, 0, stream>>>(
                dViews, depth, sampleIdx, maxDepth, rrStartDepth, indirectClamp, restirGb,
                restirFlags, giCap, guidingCells, guidingPaths, enableSmsCaustics, true);
            CUDA_CHECK_LAST();
        } else {
            DispatchBool(restirMode, [&](auto isRestirTag) {
                constexpr bool kRestir = decltype(isRestirTag)::value;
                ShadeStandardGeneralRgbKernel<kRestir><<<grid, kBlockSize, 0, stream>>>(
                    dViews, depth, sampleIdx, maxDepth, rrStartDepth, indirectClamp, restirGb,
                    restirFlags, giCap, guidingCells, guidingPaths, enableSmsCaustics, false);
                CUDA_CHECK_LAST();
            });
        }
    } else {
        DispatchBool(restirMode, [&](auto isRestirTag) {
            constexpr bool kRestir = decltype(isRestirTag)::value;
            EvalStandardClosuresNeeSpectralKernel<kRestir><<<grid, kBlockSize, 0, stream>>>(
                dViews, depth, sampleIdx, maxDepth, indirectClamp, restirGb, restirFlags, giCap);
            CUDA_CHECK_LAST();
            SampleStandardClosuresBounceSpectralKernel<kRestir><<<grid, kBlockSize, 0, stream>>>(
                dViews, depth, sampleIdx, maxDepth, rrStartDepth, activeWidth, samplerCfg,
                bounceCtrl, passFilm, giCap, guidingCells, guidingPaths, enableSmsCaustics);
            CUDA_CHECK_LAST();
        });
    }
}

void LaunchEvalSmsCausticsClosure(bool spectral, uint32_t grid, DeviceSceneView scene,
                                  ClosureQueue::View q, uint32_t depth, uint32_t sampleIdx,
                                  float indirectClamp, ShadowRayQueue::View shadowQ,
                                  SmsCausticBuffer::View smsBuf, cudaStream_t stream) {
    if (spectral) {
        EvalSmsCausticsClosureKernel<true><<<grid, kBlockSize, 0, stream>>>(
            scene, q, depth, sampleIdx, indirectClamp, shadowQ, smsBuf);
    } else {
        EvalSmsCausticsClosureKernel<false><<<grid, kBlockSize, 0, stream>>>(
            scene, q, depth, sampleIdx, indirectClamp, shadowQ, smsBuf);
    }
    CUDA_CHECK_LAST();
}

void LaunchApplySmsCaustics(uint32_t grid, DeviceSceneView scene, SmsCausticBuffer::View smsBuf,
                            ShadowRayQueue::View shadowQ, const uint8_t* smsOccluded,
                            uint32_t sampleIdx, FilmBuffer::View film, cudaStream_t stream) {
    ApplySmsCausticsKernel<<<grid, kBlockSize, 0, stream>>>(scene, smsBuf, shadowQ, smsOccluded,
                                                            sampleIdx, film);
    CUDA_CHECK_LAST();
}

} // namespace kernels
} // namespace pbrt
