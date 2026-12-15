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

namespace pbrt {
namespace kernels {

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

        QmcBounceDims qmc = QmcBounce(depth);
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, film.activeWidth, sampleIdx, film.samplerCfg);
        MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};

        if (hasAnyLight) {
            float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
            uint32_t objId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
            Vec2f uLightPos = SampleQmc2D(sampleKey, qmc.LightPos(), seed, film.samplerCfg);
            float uLightPick = SampleQmc1D(sampleKey, qmc.LightPick(), seed, film.samplerCfg);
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

        Vec2f uBsdf = SampleQmc2D(sampleKey, qmc.Bsdf(), seed, film.samplerCfg);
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
            float uRR = SampleQmc1D(sampleKey, qmc.StandardRr(), HashCombine(seed, 0x165667B1u),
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

PBRT_D Vec3f EvalFastMetalFromSoADev(const ClosureQueue::View& q, uint32_t i, float eta1,
                                     const Vec3f& wo, const Vec3f& wi, float* pdfOut) {
    uint4 l0v0 = LoadClosureLobeVec(q, i, 0u, 0u);
    uint4 l0v1 = LoadClosureLobeVec(q, i, 0u, 1u);
    uint4 l0v2 = LoadClosureLobeVec(q, i, 0u, 2u);
    uint4 l0v3 = LoadClosureLobeVec(q, i, 0u, 3u);
    auto fKind = static_cast<LobeFresnelKind>((l0v3.z >> 8u) & 0xFFu);
    return EvalFastMetalMirrorDev(fKind, UnpackVec3FromUint4(l0v0), UnpackVec3FromUint4(l0v1),
                                  __uint_as_float(l0v0.w), __uint_as_float(l0v2.x),
                                  __uint_as_float(l0v2.y), eta1, wo, wi, pdfOut);
}

PBRT_D void EvalFastPlasticFromSoADev(const ClosureQueue::View& q, uint32_t i, float eta1,
                                      const Vec3f& wo, const Vec3f& wi, Vec3f* fSpecOut,
                                      Vec3f* fDiffOut, float* pdfOut) {
    uint4 l0v0 = LoadClosureLobeVec(q, i, 0u, 0u);
    uint4 l0v1 = LoadClosureLobeVec(q, i, 0u, 1u);
    uint4 l0v2 = LoadClosureLobeVec(q, i, 0u, 2u);
    uint4 l1v0 = LoadClosureLobeVec(q, i, 1u, 0u);
    uint4 l1v1 = LoadClosureLobeVec(q, i, 1u, 1u);
    uint4 l1v2 = LoadClosureLobeVec(q, i, 1u, 2u);
    float l0Sw = fmaxf(0.0f, __uint_as_float(l0v1.w));
    float l1Sw = fmaxf(0.0f, __uint_as_float(l1v1.w));
    float swSum = l0Sw + l1Sw;
    float p0 = (swSum > 1e-8f) ? (l0Sw / swSum) : 0.5f;
    float p1 = (swSum > 1e-8f) ? (l1Sw / swSum) : 0.5f;
    EvalFastPlasticDev(UnpackVec3FromUint4(l0v0), __uint_as_float(l0v0.w), __uint_as_float(l0v2.x),
                       __uint_as_float(l0v2.y), __uint_as_float(l0v2.z), UnpackVec3FromUint4(l1v0),
                       __uint_as_float(l1v0.w), UnpackVec3FromUint4(l1v1), __uint_as_float(l1v2.x),
                       __uint_as_float(l1v2.y), __uint_as_float(l1v2.z), eta1, p0, p1, wo, wi,
                       fSpecOut, fDiffOut, pdfOut);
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

        uint4 l0v2Init = LoadClosureLobeVec(q, i, 0u, 2u);
        bool isAniso = (fabsf(__uint_as_float(l0v2Init.x) - __uint_as_float(l0v2Init.y)) > 1e-4f);
        Frame frame = ((hitFlags & kClosureHitFlagHasTangent) != 0u && isAniso)
                          ? Frame::FromZAndTangent(ns, DecodeOctUnit(q.dpduOct[i]))
                          : Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);

        QmcBounceDims qmc = QmcBounce(depth);
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, film.activeWidth, sampleIdx, film.samplerCfg);
        MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};

        if (fastKind == 1u) {
            uint32_t l0Meta = LoadClosureLobeVec(q, i, 0u, 3u).z;
            bool isDeltaMir =
                (static_cast<ClosureLobeKind>(l0Meta & 0xFFu) == ClosureLobeKind::kDeltaReflect);
            if (!isDeltaMir && hasAnyLight) {
                float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
                uint32_t objId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
                Vec2f uLightPos = SampleQmc2D(sampleKey, qmc.LightPos(), seed, film.samplerCfg);
                float uLightPick = SampleQmc1D(sampleKey, qmc.LightPick(), seed, film.samplerCfg);
                UnifiedNeeSample nee =
                    SampleUnifiedLightNEE(scene, p, errDist, ng, ns, true, uLightPick, uLightPos,
                                          false, rayTime, 0.0f, kVisGlossy, objId);
                if (nee.valid) {
                    float cosSurf = fabsf(Dot(ns, nee.wi));
                    if (cosSurf > 0.0f) {
                        Vec3f wiLocal = frame.ToLocal(nee.wi);
                        float evPdf = 0.0f;
                        Vec3f evF = EvalFastMetalFromSoADev(q, i, eta1, woLocal, wiLocal, &evPdf);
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

            uint4 l0v2 = LoadClosureLobeVec(q, i, 0u, 2u);
            float l0RoughU = __uint_as_float(l0v2.x);
            float l0RoughV = __uint_as_float(l0v2.y);
            auto l0FKind = static_cast<LobeFresnelKind>((l0Meta >> 8u) & 0xFFu);

            Vec3f wiLocal(0.0f);
            Vec3f bsF(0.0f);
            float bsPdf = 0.0f;
            if (isDeltaMir) {
                uint4 l0v0 = LoadClosureLobeVec(q, i, 0u, 0u);
                Vec3f l0ColA = UnpackVec3FromUint4(l0v0);
                float l0W = __uint_as_float(l0v0.w);
                wiLocal = Vec3f(-woLocal.x, -woLocal.y, woLocal.z);
                Vec3f F =
                    (l0FKind == LobeFresnelKind::kConductor)
                        ? FresnelConductor(woLocal.z, Vec3f(eta1), l0ColA,
                                           UnpackVec3FromUint4(LoadClosureLobeVec(q, i, 0u, 1u)))
                        : l0ColA;
                bsF = F * (l0W / fmaxf(1e-6f, AbsCosTheta(wiLocal)));
                bsPdf = 1.0f;
            } else {
                Vec2f uBsdf = SampleQmc2D(sampleKey, qmc.Bsdf(), seed, film.samplerCfg);
                bool sampleCos = false;
                if (l0FKind == LobeFresnelKind::kConductor) {
                    float rMean = 0.5f * (l0RoughU + l0RoughV);
                    float msProb = (rMean > 0.02f)
                                       ? Clamp(1.0f - LookupGgxE(woLocal.z, rMean), 0.0f, 0.45f)
                                       : 0.0f;
                    if (msProb > 0.0f) {
                        float uChoice =
                            SampleQmc1D(sampleKey, qmc.Choice(), HashCombine(seed, 0x27D4EB2Du),
                                        film.samplerCfg);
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
                bsF = EvalFastMetalFromSoADev(q, i, eta1, woLocal, wiLocal, &bsPdf);
            }
            if (bsPdf <= 1e-6f || !IsFinite(bsF)) continue;

            Vec3f wiWorld = Normalize(frame.ToWorld(wiLocal));
            float cosTerm = isDeltaMir ? fabsf(wiLocal.z) : fabsf(Dot(ns, wiWorld));
            Vec3f newBeta = beta * bsF * (cosTerm / bsPdf);
            if (!IsFinite(newBeta) || MaxComponent(newBeta) <= 0.0f) continue;

            if (static_cast<int>(surfDepth) >= rrStartDepth) {
                float qProb = fminf(0.95f, MaxComponent(newBeta));
                float uRR = SampleQmc1D(sampleKey, qmc.StandardRr(), HashCombine(seed, 0x165667B1u),
                                        film.samplerCfg);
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

        if (hasAnyLight) {
            float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
            uint32_t objId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
            Vec2f uLightPos = SampleQmc2D(sampleKey, qmc.LightPos(), seed, film.samplerCfg);
            float uLightPick = SampleQmc1D(sampleKey, qmc.LightPick(), seed, film.samplerCfg);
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
                    EvalFastPlasticFromSoADev(q, i, eta1, woLocal, wiLocal, &fSpec, &fDiff, &evPdf);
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

        float l0Sw = fmaxf(0.0f, __uint_as_float(LoadClosureLobeVec(q, i, 0u, 1u).w));
        float l1Sw = fmaxf(0.0f, __uint_as_float(LoadClosureLobeVec(q, i, 1u, 1u).w));
        float swSum = l0Sw + l1Sw;
        float p0 = (swSum > 1e-8f) ? (l0Sw / swSum) : 0.5f;
        float p1 = (swSum > 1e-8f) ? (l1Sw / swSum) : 0.5f;
        uint4 l0v2 = LoadClosureLobeVec(q, i, 0u, 2u);
        float l0RoughU = __uint_as_float(l0v2.x);
        float l0RoughV = __uint_as_float(l0v2.y);

        Vec2f uBsdf = SampleQmc2D(sampleKey, qmc.Bsdf(), seed, film.samplerCfg);
        float uChoice =
            SampleQmc1D(sampleKey, qmc.Choice(), HashCombine(seed, 0x27D4EB2Du), film.samplerCfg);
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
        EvalFastPlasticFromSoADev(q, i, eta1, woLocal, wiLocal, &fSpec, &fDiff, &bsPdf);
        Vec3f bsF = fSpec + fDiff;
        if (bsPdf <= 1e-6f || !IsFinite(bsF)) continue;

        Vec3f wiWorld = Normalize(frame.ToWorld(wiLocal));
        float cosTerm = fabsf(Dot(ns, wiWorld));
        Vec3f newBeta = beta * bsF * (cosTerm / bsPdf);
        if (!IsFinite(newBeta) || MaxComponent(newBeta) <= 0.0f) continue;

        if (static_cast<int>(surfDepth) >= rrStartDepth) {
            float qProb = fminf(0.95f, MaxComponent(newBeta));
            float uRR = SampleQmc1D(sampleKey, qmc.StandardRr(), HashCombine(seed, 0x165667B1u),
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

        QmcBounceDims qmc = QmcBounce(depth);
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, film.activeWidth, sampleIdx, film.samplerCfg);
        MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};

        if (!isDeltaGlass && hasAnyLight) {
            float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
            uint32_t objId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
            Vec2f uLightPos = SampleQmc2D(sampleKey, qmc.LightPos(), seed, film.samplerCfg);
            float uLightPick = SampleQmc1D(sampleKey, qmc.LightPick(), seed, film.samplerCfg);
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

        Vec2f uBsdf = SampleQmc2D(sampleKey, qmc.Bsdf(), seed, film.samplerCfg);
        float uChoice =
            SampleQmc1D(sampleKey, qmc.Choice(), HashCombine(seed, 0x27D4EB2Du), film.samplerCfg);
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
            float uRR = SampleQmc1D(sampleKey, qmc.StandardRr(), HashCombine(seed, 0x165667B1u),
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

        QmcBounceDims qmc = QmcBounce(depth);
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, film.activeWidth, sampleIdx, film.samplerCfg);
        bool twoSidedCull = (cFlags & kClosureFlagHasTransmission) == 0u;
        bool isPureDelta =
            ((cFlags & kClosureFlagHasDelta) != 0u) &&
            ((cFlags & (kClosureFlagHasDiffuse | kClosureFlagHasGlossy | kClosureFlagHasCoat |
                        kClosureFlagHasSheen | kClosureFlagSubsurface)) == 0u);
        MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};

        if ((restirMask & 1u) == 0u && !isPureDelta && hasAnyLight) {
            Vec2f uLightPos = SampleQmc2D(sampleKey, qmc.LightPos(), seed, film.samplerCfg);
            float uLightPick = SampleQmc1D(sampleKey, qmc.LightPick(), seed, film.samplerCfg);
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

        Vec2f uBsdf = SampleQmc2D(sampleKey, qmc.Bsdf(), seed, film.samplerCfg);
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
                kAirMediumEntry, 0.0f, sampleKey, qmc, seed, film.samplerCfg, uBsdf, &gSlot,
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
                float uChoice = SampleQmc1D(sampleKey, qmc.Choice(), HashCombine(seed, 0x27D4EB2Du),
                                            film.samplerCfg);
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
            float uRR = SampleQmc1D(sampleKey, qmc.StandardRr(), HashCombine(seed, 0x165667B1u),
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

void LaunchShadeStandardClosures(
    bool spectral, bool restirMode, uint32_t grid, const StandardShadeViews* dViews, uint32_t depth,
    uint32_t sampleIdx, int maxDepth, int rrStartDepth, float indirectClamp, uint32_t activeWidth,
    uint32_t samplerCfg, uint32_t bounceCtrl, const GpuPassFilmView* passFilm,
    PrimaryGBuffer::View restirGb, RestirBounceFlags restirFlags,
    GiSnapshotBuffer::CaptureView giCap, const GuidingCell* guidingCells,
    GuidingPathBuffer::View guidingPaths, bool enableSmsCaustics, cudaStream_t stream) {
    if (spectral) {
        LaunchShadeStandardClosuresSpectral(restirMode, grid, dViews, depth, sampleIdx, maxDepth,
                                            rrStartDepth, indirectClamp, activeWidth, samplerCfg,
                                            bounceCtrl, passFilm, restirGb, restirFlags, giCap,
                                            guidingCells, guidingPaths, enableSmsCaustics, stream);
        return;
    }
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
            dViews, depth, sampleIdx, maxDepth, rrStartDepth, indirectClamp, restirGb, restirFlags,
            giCap, guidingCells, guidingPaths, enableSmsCaustics, true);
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
}

} // namespace kernels
} // namespace pbrt
