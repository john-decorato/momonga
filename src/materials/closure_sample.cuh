#pragma once

#include "materials/closure_build.cuh"
#include "materials/closure_eval.cuh"

namespace pbrt {

namespace closure_detail {

PBRT_HD Vec3f SampleDeltaGlassLobeDirection(const SurfaceClosure& c, const ClosureLobe& lobe,
                                            const Vec3f& wo, float uInner,
                                            const ClosureEvalContext& ctx, float glassEtaIOver,
                                            float glassEtaTOver, bool* outIsDelta, bool* outIsTrans,
                                            Vec3f* outDeltaF, float* outDeltaPdfFwd,
                                            float* outDeltaPdfRev, bool* outValid) {
    float cosO = CosTheta(wo);
    if (fabsf(cosO) < 1e-6f) return Vec3f(0.0f);
    bool thinWalled = (lobe.flags & kLobeFlagThinWalled) != 0u;
    bool entering = (cosO > 0.0f);
    float etaI = glassEtaIOver;
    float etaT = glassEtaTOver;
    if (etaI <= 0.0f || etaT <= 0.0f) {
        ResolveGlassEtasRgb(c, lobe, thinWalled, entering, &etaI, &etaT);
    }
    bool hasIrid = ((lobe.flags & kLobeFlagIridescent) != 0u) && (c.iridescence > 1e-4f);
    Vec3f Fv = EvalGlassThinFilmFresnel(fabsf(cosO), etaI, etaT, thinWalled,
                                        hasIrid ? c.iridescence : 0.0f, c.iridescenceIor,
                                        c.iridescenceThicknessNm);
    float pRefl = hasIrid ? GlassThinFilmSampleProb(Fv) : Fv.x;
    *outIsDelta = true;
    if (uInner < pRefl || pRefl >= 0.999999f) {
        Vec3f wi(-wo.x, -wo.y, wo.z);
        *outDeltaF = lobe.colorA * Fv * (lobe.weight / fmaxf(1e-6f, fabsf(wi.z)));
        *outDeltaPdfFwd = pRefl;
        *outDeltaPdfRev = pRefl;
        *outValid = true;
        return wi;
    }
    if (thinWalled) {
        Vec3f wi = -wo;
        *outIsTrans = true;
        *outDeltaF = lobe.colorB * (Vec3f(1.0f) - Fv) * (lobe.weight / fmaxf(1e-6f, fabsf(wi.z)));
        *outDeltaPdfFwd = 1.0f - pRefl;
        *outDeltaPdfRev = 1.0f - pRefl;
        *outValid = true;
        return wi;
    }
    Normal3f n = entering ? Normal3f(0.0f, 0.0f, 1.0f) : Normal3f(0.0f, 0.0f, -1.0f);
    Vec3f wi;
    if (!Refract(wo, n, etaI / etaT, &wi)) return Vec3f(0.0f);
    float factor =
        (ctx.mode == TransportMode::kImportance) ? 1.0f : ((etaI * etaI) / (etaT * etaT));
    *outIsTrans = true;
    *outDeltaF =
        lobe.colorB * (Vec3f(1.0f) - Fv) * (lobe.weight * factor / fmaxf(1e-6f, fabsf(wi.z)));
    *outDeltaPdfFwd = 1.0f - pRefl;
    Vec3f FvRev =
        EvalGlassThinFilmFresnel(fabsf(wi.z), etaT, etaI, false, hasIrid ? c.iridescence : 0.0f,
                                 c.iridescenceIor, c.iridescenceThicknessNm);
    float pReflRev = hasIrid ? GlassThinFilmSampleProb(FvRev) : FvRev.x;
    *outDeltaPdfRev = 1.0f - pReflRev;
    *outValid = true;
    return wi;
}

PBRT_HD Vec3f SampleMicrofacetGlassLobeDirection(const SurfaceClosure& c, const ClosureLobe& lobe,
                                                 const Vec3f& wo, const Vec2f& u, float uInner,
                                                 const ClosureEvalContext& ctx, float glassEtaIOver,
                                                 float glassEtaTOver, bool* outIsTrans,
                                                 bool* outValid) {
    float cosO = CosTheta(wo);
    if (fabsf(cosO) < 1e-6f) return Vec3f(0.0f);
    bool thinWalled = (lobe.flags & kLobeFlagThinWalled) != 0u;
    bool entering = (cosO > 0.0f);
    float etaI = glassEtaIOver;
    float etaT = glassEtaTOver;
    if (etaI <= 0.0f || etaT <= 0.0f) {
        ResolveGlassEtasRgb(c, lobe, thinWalled, entering, &etaI, &etaT);
    }
    float etaMatEff = thinWalled ? etaT : (entering ? etaT : etaI);
    GlassMultiScatterSetup ms =
        ComputeGlassMultiScatterSetup(lobe.roughnessU, lobe.roughnessV, etaMatEff, thinWalled, etaI,
                                      etaT, fabsf(cosO), ctx.dielectricELut);
    if (ms.msProb > 0.0f && uInner < ms.msProb) {
        float uBranch = uInner / ms.msProb;
        Vec3f wiCos = SampleCosineHemisphere(u);
        bool chooseReflect = (uBranch < ms.ratioR);
        Vec3f wi = chooseReflect ? (entering ? wiCos : -wiCos) : (entering ? -wiCos : wiCos);
        *outIsTrans = !chooseReflect;
        *outValid = (fabsf(wi.z) > 1e-6f);
        return wi;
    }
    float uRem =
        (ms.msProb > 0.0f) ? ((uInner - ms.msProb) / fmaxf(1e-6f, 1.0f - ms.msProb)) : uInner;
    float ax = RoughnessToAlpha(ms.rEffU);
    float ay = RoughnessToAlpha(ms.rEffV);
    Vec3f woPos = entering ? wo : -wo;
    Vec3f wh = SampleGGXVNDF(woPos, ax, ay, u);
    Vec3f whVis = entering ? wh : -wh;
    float woDotWhVis = Dot(wo, whVis);
    if (woDotWhVis <= 1e-6f) return Vec3f(0.0f);

    float F = FresnelDielectric(woDotWhVis, etaI, etaT);
    if (thinWalled && F < 1.0f) F = (2.0f * F) / (1.0f + F);
    bool hasIrid = ((lobe.flags & kLobeFlagIridescent) != 0u) && (c.iridescence > 1e-4f);
    float pF = hasIrid ? GlassThinFilmSampleProb(EvalGlassThinFilmFresnel(
                             woDotWhVis, etaI, etaT, thinWalled, c.iridescence, c.iridescenceIor,
                             c.iridescenceThicknessNm))
                       : F;
    if (uRem < pF) {
        Vec3f wi = Reflect(wo, whVis);
        if (!SameHemisphere(wo, wi)) return Vec3f(0.0f);
        *outValid = true;
        return wi;
    }
    if (thinWalled) {
        Vec3f wiRefl = Reflect(wo, whVis);
        if (!SameHemisphere(wo, wiRefl)) return Vec3f(0.0f);
        *outIsTrans = true;
        *outValid = true;
        return Vec3f(wiRefl.x, wiRefl.y, -wiRefl.z);
    }
    Vec3f wi;
    if (!Refract(wo, whVis, etaI / etaT, &wi) || SameHemisphere(wo, wi)) return Vec3f(0.0f);
    *outIsTrans = true;
    *outValid = true;
    return wi;
}

PBRT_HD Vec3f SampleLobeDirection(const SurfaceClosure& c, const ClosureLobe& lobe, const Vec3f& wo,
                                  const Vec2f& u, float uInner, const ClosureEvalContext& ctx,
                                  float glassEtaIOver, float glassEtaTOver, bool* outIsDelta,
                                  bool* outIsTrans, Vec3f* outDeltaF, float* outDeltaPdfFwd,
                                  float* outDeltaPdfRev, bool* outValid) {
    *outIsDelta = false;
    *outIsTrans = false;
    *outDeltaF = Vec3f(0.0f);
    *outDeltaPdfFwd = 0.0f;
    *outDeltaPdfRev = 0.0f;
    *outValid = false;

    auto kind = static_cast<ClosureLobeKind>(lobe.kind);
    if (kind == ClosureLobeKind::kDiffuseEon || kind == ClosureLobeKind::kSubstrateDiffuse) {
        if (wo.z <= 1e-6f) return Vec3f(0.0f);
        Vec3f wi = SampleCosineHemisphere(u);
        *outValid = (wi.z > 1e-6f);
        return wi;
    }
    if (kind == ClosureLobeKind::kDiffuseTransmission) {
        if (wo.z <= 1e-6f) return Vec3f(0.0f);
        Vec3f wi = SampleCosineHemisphere(u);
        wi.z = -wi.z;
        *outIsTrans = true;
        *outValid = (wi.z < -1e-6f);
        return wi;
    }
    if (kind == ClosureLobeKind::kMicrofacetReflect || kind == ClosureLobeKind::kClearcoat) {
        if (wo.z <= 1e-6f) return Vec3f(0.0f);
        if (kind == ClosureLobeKind::kMicrofacetReflect &&
            static_cast<LobeFresnelKind>(lobe.fresnelKind) == LobeFresnelKind::kConductor) {
            float rMean = 0.5f * (lobe.roughnessU + lobe.roughnessV);
            float msProb =
                (rMean > 0.02f) ? Clamp(1.0f - LookupGgxE(wo.z, rMean), 0.0f, 0.45f) : 0.0f;
            if (uInner >= (1.0f - msProb)) {
                Vec3f wi = SampleCosineHemisphere(u);
                *outValid = (wi.z > 1e-6f);
                return wi;
            }
        }
        float ax = RoughnessToAlpha(lobe.roughnessU);
        float ay = RoughnessToAlpha(lobe.roughnessV);
        Vec3f wi = Reflect(wo, SampleGGXVNDF(wo, ax, ay, u));
        *outValid = (wi.z > 1e-6f);
        return wi;
    }
    if (kind == ClosureLobeKind::kSheenLtc) {
        if (wo.z <= 1e-5f) return Vec3f(0.0f);
        Vec3f wi = SampleLtcSheen(ctx.sheenLtcLut, lobe.roughnessU, wo, u, nullptr);
        *outValid = (wi.z > 1e-5f);
        return wi;
    }
    if (kind == ClosureLobeKind::kDeltaReflect) {
        if (wo.z <= 1e-6f) return Vec3f(0.0f);
        Vec3f wi(-wo.x, -wo.y, wo.z);
        Vec3f F = lobe.colorA;
        if (static_cast<LobeFresnelKind>(lobe.fresnelKind) == LobeFresnelKind::kConductor) {
            float etaI = fmaxf(1e-4f, (c.etaIOverride > 0.0f) ? c.etaIOverride : c.mediumEta1);
            F = FresnelConductor(wo.z, Vec3f(etaI), lobe.colorA, lobe.colorB);
            if ((lobe.flags & kLobeFlagIridescent) != 0u && c.iridescence > 1e-4f) {
                Vec3f fIrid = EvalThinFilmConductorRGB(wo.z, etaI, c.iridescenceIor, lobe.colorA,
                                                       lobe.colorB, c.iridescenceThicknessNm);
                F = Lerp(Clamp(c.iridescence, 0.0f, 1.0f), F, fIrid);
            }
        }
        *outIsDelta = true;
        *outDeltaF = F * (lobe.weight / fmaxf(1e-6f, AbsCosTheta(wi)));
        *outDeltaPdfFwd = 1.0f;
        *outDeltaPdfRev = 1.0f;
        *outValid = true;
        return wi;
    }
    if (kind == ClosureLobeKind::kInterface) {
        if (fabsf(wo.z) < 1e-6f) return Vec3f(0.0f);
        Vec3f wi = -wo;
        *outIsDelta = true;
        *outIsTrans = true;
        *outDeltaF = Vec3f(lobe.weight / fmaxf(1e-6f, fabsf(wi.z)));
        *outDeltaPdfFwd = 1.0f;
        *outDeltaPdfRev = 1.0f;
        *outValid = true;
        return wi;
    }
    if (kind == ClosureLobeKind::kDeltaGlass) {
        return SampleDeltaGlassLobeDirection(c, lobe, wo, uInner, ctx, glassEtaIOver, glassEtaTOver,
                                             outIsDelta, outIsTrans, outDeltaF, outDeltaPdfFwd,
                                             outDeltaPdfRev, outValid);
    }
    if (kind == ClosureLobeKind::kMicrofacetGlass) {
        return SampleMicrofacetGlassLobeDirection(c, lobe, wo, u, uInner, ctx, glassEtaIOver,
                                                  glassEtaTOver, outIsTrans, outValid);
    }
    return Vec3f(0.0f);
}

struct ClosureSpecLayeredSample {
    BSDFSample bs;
    float4 w4;
};

PBRT_HD float4 EvalLayeredTopFresnelCtx4(float cosTheta, float etaI, float etaT,
                                         const GpuMaterial& topMat, const SampledWavelengths& sw) {
    bool matched = (fabsf(etaI - etaT) <= 1e-4f);
    if (matched && topMat.iridescence <= 1e-4f) {
        return ZeroF4();
    }
    float fDiel = matched ? 0.0f : FresnelDielectric(cosTheta, etaI, etaT);
    if (topMat.iridescence <= 1e-4f) {
        return sw.secondaryTerminated ? MakeF4(fDiel, 0.0f, 0.0f, 0.0f)
                                      : MakeF4(fDiel, fDiel, fDiel, fDiel);
    }
    float irid = Clamp(topMat.iridescence, 0.0f, 1.0f);
    auto lane = [&](float lam) -> float {
        float fi = EvalThinFilmAirySpectralImpl(cosTheta, etaI, topMat.iridescenceIor, etaT, 0.0f,
                                                topMat.iridescenceThicknessNm, lam);
        return Clamp(Lerp(irid, fDiel, fi), 0.0f, 1.0f);
    };
    float f0 = lane(sw.lambda[0]);
    if (sw.secondaryTerminated) return MakeF4(f0, 0.0f, 0.0f, 0.0f);
    return MakeF4(f0, lane(sw.lambda[1]), lane(sw.lambda[2]), lane(sw.lambda[3]));
}

PBRT_HD float4 LayeredTransmittanceCtx4(float4 sig4, float thickness, float absCosTheta,
                                        bool secTerm) {
    if (thickness <= 1e-7f || MaxCompF4(sig4) <= 1e-7f) {
        return OnesF4(secTerm);
    }
    float dist = thickness / fmaxf(0.05f, absCosTheta);
    return MakeF4(expf(-sig4.x * dist), secTerm ? 0.0f : expf(-sig4.y * dist),
                  secTerm ? 0.0f : expf(-sig4.z * dist), secTerm ? 0.0f : expf(-sig4.w * dist));
}

} // namespace closure_detail

template <bool kNeedRev = true>
PBRT_HD ClosureSample SampleClosureStandardT(const SurfaceClosure& c, const Vec3f& wo,
                                             const Vec2f& u, float uChoice,
                                             const ClosureEvalContext& ctx = ClosureEvalContext{},
                                             uint16_t lobeMask = kLobeMaskAll) {
    ClosureSample s{};
    if (c.lobeCount == 0u || lobeMask == 0u || c.tier != ClosureTier::kStandard) return s;
    if (fabsf(wo.z) < 1e-6f) return s;

    uint8_t chosenIdx = 0xFFu;
    float chosenProb = 0.0f;
    float uInner = 0.0f;
    if (!closure_detail::SelectActiveClosureLobe(c, wo, lobeMask, uChoice, &chosenIdx, &chosenProb,
                                                 &uInner)) {
        return s;
    }

    const ClosureLobe& chosen = c.lobes[chosenIdx];
    bool isDelta = false;
    bool isTrans = false;
    Vec3f deltaF(0.0f);
    float deltaPdfFwd = 0.0f;
    float deltaPdfRev = 0.0f;
    bool dirValid = false;
    Vec3f wi = closure_detail::SampleLobeDirection(c, chosen, wo, u, uInner, ctx, c.etaIOverride,
                                                   c.etaTOverride, &isDelta, &isTrans, &deltaF,
                                                   &deltaPdfFwd, &deltaPdfRev, &dirValid);
    if (!dirValid) return s;
    if (!closure_detail::DirectionMatchesMask(wo, wi, lobeMask)) return s;

    s.wiLocal = wi;
    s.lobeFlags = chosen.flags;
    s.lobeKind = static_cast<ClosureLobeKind>(chosen.kind);
    s.lobeIdx = chosenIdx;
    s.isDelta = isDelta;
    s.isTransmission = !SameHemisphere(wo, wi);
    s.isDiffuse = ((chosen.flags & kLobeFlagDiffuse) != 0u) && !s.isTransmission;
    s.sampledRoughness = closure_detail::LobeEffectiveRoughness(chosen);

    if (isDelta) {
        s.f = deltaF;
        s.pdfFwd = deltaPdfFwd * chosenProb;
        if constexpr (kNeedRev) {
            uint32_t activeRevCount = 0u;
            float activeRevSum =
                closure_detail::ActiveWeightSumForWo(c, wi, lobeMask, &activeRevCount);
            float pRev = closure_detail::NormalizedLobeProb(chosen, activeRevSum, activeRevCount);
            s.pdfRev = deltaPdfRev * pRev;
        } else {
            s.pdfRev = 0.0f;
        }
        s.valid = (s.pdfFwd > 1e-6f && IsFinite(s.f));
        return s;
    }

    ClosureEvalResult ev{};
    if constexpr (kNeedRev) {
        ev = EvalClosureStandard(c, wo, wi, ctx, lobeMask);
        s.pdfRev = ev.pdfRev;
    } else {
        ev = EvalClosureStandardFwd(c, wo, wi, ctx, lobeMask);
        s.pdfRev = 0.0f;
    }
    s.f = ev.f;
    s.pdfFwd = ev.pdfFwd;
    s.valid = (s.pdfFwd > 1e-6f && IsFinite(s.f));
    return s;
}

PBRT_HD ClosureSample SampleClosureStandardFwd(const SurfaceClosure& c, const Vec3f& wo,
                                               const Vec2f& u, float uChoice,
                                               const ClosureEvalContext& ctx = ClosureEvalContext{},
                                               uint16_t lobeMask = kLobeMaskAll) {
    return SampleClosureStandardT<false>(c, wo, u, uChoice, ctx, lobeMask);
}

PBRT_HD ClosureSample SampleClosureStandard(const SurfaceClosure& c, const Vec3f& wo,
                                            const Vec2f& u, float uChoice,
                                            const ClosureEvalContext& ctx = ClosureEvalContext{},
                                            uint16_t lobeMask = kLobeMaskAll) {
    return SampleClosureStandardT<true>(c, wo, u, uChoice, ctx, lobeMask);
}

namespace closure_detail {

PBRT_HD float4 EvalDeltaReflectSpectralWeight4(const SurfaceClosure& c, const ClosureLobe& chosen,
                                               const Vec3f& wo, const SampledWavelengths& sw,
                                               const ClosureSpectralContext& sctx,
                                               const GpuMaterialSpectral& ms, float weightScale) {
    if (static_cast<LobeFresnelKind>(chosen.fresnelKind) != LobeFresnelKind::kConductor) {
        return ScaleF4(EvalRgbOrSpd4Ctx(sctx, chosen.colorA, -1, sw), weightScale);
    }
    float4 eta4 = EvalRgbOrSpd4Ctx(sctx, chosen.colorA, ms.etaSpdId, sw);
    float4 k4 = EvalRgbOrSpd4Ctx(sctx, chosen.colorB, ms.kSpdId, sw);
    float cosO = fmaxf(1e-6f, fabsf(wo.z));
    float fallbackEta1 = fmaxf(1e-4f, c.mediumEta1);
    float eta1Over =
        (sctx.topMedMatId == kAirMatSentinel && c.etaIOverride > 0.0f) ? c.etaIOverride : -1.0f;
    float eta1 = (eta1Over > 0.0f) ? eta1Over
                                   : ResolveIncidentEtaSpectralCtx(sctx, sctx.topMedMatId,
                                                                   sw.lambda[0], fallbackEta1);
    Vec3f f012 =
        FresnelConductor(cosO, Vec3f(eta1), Vec3f(eta4.x, eta4.y, eta4.z), Vec3f(k4.x, k4.y, k4.z));
    float f3 = sw.secondaryTerminated ? 0.0f : FresnelConductorScalar(cosO, eta1, eta4.w, k4.w);
    if ((chosen.flags & kLobeFlagIridescent) != 0u && c.iridescence > 1e-4f) {
        float irid = Clamp(c.iridescence, 0.0f, 1.0f);
        float4 fIrid4 =
            EvalThinFilmMetalCtx4(sctx, cosO, c.iridescenceIor, c.iridescenceThicknessNm, eta4, k4,
                                  sw, eta1Over, fallbackEta1);
        f012 = Lerp(irid, f012, Vec3f(fIrid4.x, fIrid4.y, fIrid4.z));
        if (!sw.secondaryTerminated) f3 = Lerp(irid, f3, fIrid4.w);
    }
    return ScaleF4(MakeF4(f012.x, f012.y, f012.z, f3), weightScale);
}

PBRT_HD float4 EvalDeltaGlassSpectralWeight4(const SurfaceClosure& c, const ClosureLobe& chosen,
                                             const Vec3f& wo, const SampledWavelengths& sw,
                                             const ClosureSpectralContext& sctx,
                                             const GpuMaterialSpectral& ms, float heroEtaI,
                                             float heroEtaT, float weightScale, bool isDispersive,
                                             bool isTransmission, bool* outTerminateSecondary) {
    bool thinWalled = (chosen.flags & kLobeFlagThinWalled) != 0u;
    bool entering = (wo.z > 0.0f);
    bool hasIrid = ((chosen.flags & kLobeFlagIridescent) != 0u) && (c.iridescence > 1e-4f);
    bool importanceMode = (sctx.mode == TransportMode::kImportance);
    float cosO = fabsf(wo.z);
    int32_t ktSpd =
        (static_cast<LobeSpdSlot>(chosen.spdSlot) == LobeSpdSlot::kGlassKt) ? ms.albedoSpdId : -1;

    if (hasIrid) {
        float irid = Clamp(c.iridescence, 0.0f, 1.0f);
        Vec3f FvRgb = EvalGlassThinFilmFresnel(cosO, heroEtaI, heroEtaT, thinWalled, c.iridescence,
                                               c.iridescenceIor, c.iridescenceThicknessNm);
        float pRefl = GlassThinFilmSampleProb(FvRgb);
        float sampleProb = isTransmission ? (1.0f - pRefl) : pRefl;
        float invProb = 1.0f / fmaxf(1e-6f, sampleProb);
        if (isTransmission && isDispersive) *outTerminateSecondary = true;
        bool termSec = sw.secondaryTerminated || (isTransmission && isDispersive);
        float4 col4 = isTransmission ? EvalRgbOrSpd4Ctx(sctx, chosen.colorB, ktSpd, sw)
                                     : EvalRgbOrSpd4Ctx(sctx, chosen.colorA, -1, sw);
        auto evalLane = [&](int k, float lam, float colVal) -> float {
            float eI = heroEtaI;
            float eT = heroEtaT;
            if (k > 0 && isDispersive) {
                float ek = chosen.eta;
                ResolveClosureGlassEtasSpectral(c, chosen, sctx, lam, thinWalled, entering, &ek,
                                                &eI, &eT);
            }
            float Fk = EvalThinFilmGlassLane(cosO, eI, eT, thinWalled, irid, c.iridescenceIor,
                                             c.iridescenceThicknessNm, lam);
            if (isTransmission) {
                float etaRatio =
                    (thinWalled || importanceMode) ? 1.0f : ((eI * eI) / fmaxf(1e-6f, eT * eT));
                return colVal * etaRatio * (1.0f - Fk) * invProb;
            }
            return colVal * Fk * invProb;
        };
        float w0 = evalLane(0, sw.lambda[0], col4.x);
        float4 w4 =
            termSec ? MakeF4(w0, 0.0f, 0.0f, 0.0f)
                    : MakeF4(w0, evalLane(1, sw.lambda[1], col4.y),
                             evalLane(2, sw.lambda[2], col4.z), evalLane(3, sw.lambda[3], col4.w));
        return ScaleF4(w4, weightScale);
    }

    if (isTransmission) {
        if (isDispersive) *outTerminateSecondary = true;
        float etaRatio = (thinWalled || importanceMode)
                             ? 1.0f
                             : ((heroEtaI * heroEtaI) / fmaxf(1e-6f, heroEtaT * heroEtaT));
        float4 alb4 = EvalRgbOrSpd4Ctx(sctx, chosen.colorB, ktSpd, sw);
        float4 w4 = ScaleF4(alb4, etaRatio * weightScale);
        return (isDispersive || sw.secondaryTerminated) ? TermSec4(w4) : w4;
    }

    float4 spec4 = EvalRgbOrSpd4Ctx(sctx, chosen.colorA, -1, sw);
    if (!isDispersive || sw.secondaryTerminated) {
        float4 w4 = ScaleF4(spec4, weightScale);
        return sw.secondaryTerminated ? TermSec4(w4) : w4;
    }
    float f0 = FresnelDielectric(cosO, heroEtaI, heroEtaT);
    if (thinWalled && f0 < 1.0f) f0 = (2.0f * f0) / (1.0f + f0);
    f0 = fmaxf(1e-6f, f0);
    auto scaleRefl = [&](float lam, float sVal) -> float {
        float ek = chosen.eta;
        float eI = 1.0f;
        float eT = ek;
        ResolveClosureGlassEtasSpectral(c, chosen, sctx, lam, thinWalled, entering, &ek, &eI, &eT);
        float fk = FresnelDielectric(cosO, eI, eT);
        if (thinWalled && fk < 1.0f) fk = (2.0f * fk) / (1.0f + fk);
        return sVal * Clamp(fk / f0, 0.0f, 4.0f);
    };
    float4 w4 = MakeF4(spec4.x, scaleRefl(sw.lambda[1], spec4.y), scaleRefl(sw.lambda[2], spec4.z),
                       scaleRefl(sw.lambda[3], spec4.w));
    return ScaleF4(w4, weightScale);
}

} // namespace closure_detail

template <bool kNeedRev = true>
PBRT_HD ClosureSpectralSample SampleClosureStandardSpectral4T(const SurfaceClosure& c,
                                                              const Vec3f& wo, const Vec2f& u,
                                                              float uChoice,
                                                              const SampledWavelengths& sw,
                                                              const ClosureSpectralContext& sctx,
                                                              uint16_t lobeMask = kLobeMaskAll) {
    ClosureSpectralSample out{};
    if (c.lobeCount == 0u || lobeMask == 0u || c.tier != ClosureTier::kStandard) return out;
    if (fabsf(wo.z) < 1e-6f) return out;

    uint8_t chosenIdx = 0xFFu;
    float chosenProb = 0.0f;
    float uInner = 0.0f;
    if (!closure_detail::SelectActiveClosureLobe(c, wo, lobeMask, uChoice, &chosenIdx, &chosenProb,
                                                 &uInner)) {
        return out;
    }

    const ClosureLobe& chosen = c.lobes[chosenIdx];
    auto chosenKind = static_cast<ClosureLobeKind>(chosen.kind);
    bool isDispersive = closure_detail::IsClosureDispersiveCtx(c, sctx);

    float heroEtaI = c.etaIOverride;
    float heroEtaT = c.etaTOverride;
    if ((chosenKind == ClosureLobeKind::kDeltaGlass ||
         chosenKind == ClosureLobeKind::kMicrofacetGlass) &&
        (heroEtaI <= 0.0f || heroEtaT <= 0.0f)) {
        bool thinW = (chosen.flags & kLobeFlagThinWalled) != 0u;
        float ek0 = chosen.eta;
        closure_detail::ResolveClosureGlassEtasSpectral(c, chosen, sctx, sw.lambda[0], thinW,
                                                        wo.z > 0.0f, &ek0, &heroEtaI, &heroEtaT);
    }

    ClosureEvalContext evalCtx = ToClosureEvalContext(sctx);
    bool isDelta = false;
    bool isTrans = false;
    Vec3f deltaF(0.0f);
    float deltaPdfFwd = 0.0f;
    float deltaPdfRev = 0.0f;
    bool dirValid = false;
    Vec3f wi = closure_detail::SampleLobeDirection(c, chosen, wo, u, uInner, evalCtx, heroEtaI,
                                                   heroEtaT, &isDelta, &isTrans, &deltaF,
                                                   &deltaPdfFwd, &deltaPdfRev, &dirValid);
    if (!dirValid || !closure_detail::DirectionMatchesMask(wo, wi, lobeMask)) return out;

    out.sample.wiLocal = wi;
    out.sample.lobeFlags = chosen.flags;
    out.sample.lobeKind = chosenKind;
    out.sample.lobeIdx = chosenIdx;
    out.sample.isDelta = isDelta;
    out.sample.isTransmission = !SameHemisphere(wo, wi);
    out.sample.isDiffuse = ((chosen.flags & kLobeFlagDiffuse) != 0u) && !out.sample.isTransmission;
    out.sample.sampledRoughness = closure_detail::LobeEffectiveRoughness(chosen);

    if (isDelta) {
        out.sample.pdfFwd = deltaPdfFwd * chosenProb;
        if constexpr (kNeedRev) {
            uint32_t activeRevCount = 0u;
            float activeRevSum =
                closure_detail::ActiveWeightSumForWo(c, wi, lobeMask, &activeRevCount);
            float pRev = closure_detail::NormalizedLobeProb(chosen, activeRevSum, activeRevCount);
            out.sample.pdfRev = deltaPdfRev * pRev;
        }
        if (out.sample.pdfFwd <= 1e-6f) return out;

        float weightScale = chosen.weight / fmaxf(1e-6f, chosenProb);
        GpuMaterialSpectral ms = closure_detail::LookupSpectralEntry(sctx, c.sourceMatId);

        if (chosenKind == ClosureLobeKind::kInterface) {
            out.w4 = closure_detail::ScaleF4(closure_detail::OnesF4(sw.secondaryTerminated),
                                             weightScale);
        } else if (chosenKind == ClosureLobeKind::kDeltaReflect) {
            out.w4 = closure_detail::EvalDeltaReflectSpectralWeight4(c, chosen, wo, sw, sctx, ms,
                                                                     weightScale);
        } else if (chosenKind == ClosureLobeKind::kDeltaGlass) {
            out.w4 = closure_detail::EvalDeltaGlassSpectralWeight4(
                c, chosen, wo, sw, sctx, ms, heroEtaI, heroEtaT, weightScale, isDispersive,
                out.sample.isTransmission, &out.terminateSecondary);
        }
        if (sw.secondaryTerminated) out.w4 = closure_detail::TermSec4(out.w4);
        out.sample.f = Vec3f(out.w4.x * (out.sample.pdfFwd / fmaxf(1e-6f, fabsf(wi.z))));
        out.sample.valid = closure_detail::IsFiniteF4(out.w4);
        return out;
    }

    ClosureSpectralEvalResult ev =
        kNeedRev ? EvalClosureStandardSpectral4(c, wo, wi, sw, sctx, lobeMask)
                 : EvalClosureStandardSpectral4Fwd(c, wo, wi, sw, sctx, lobeMask);
    if (ev.pdfFwd <= 1e-6f) return out;
    bool termHere = (chosenKind == ClosureLobeKind::kMicrofacetGlass && isDispersive &&
                     out.sample.isTransmission);
    if (termHere) out.terminateSecondary = true;

    float fac = fabsf(wi.z) / fmaxf(1e-7f, ev.pdfFwd);
    float4 w4 = closure_detail::ScaleF4(ev.f4, fac);
    if (termHere || sw.secondaryTerminated) {
        w4 = closure_detail::TermSec4(w4);
    }
    out.w4 = w4;
    out.sample.f = Vec3f(ev.f4.x, ev.f4.y, ev.f4.z);
    out.sample.pdfFwd = ev.pdfFwd;
    out.sample.pdfRev = kNeedRev ? ev.pdfRev : 0.0f;
    out.sample.valid = closure_detail::IsFiniteF4(out.w4);
    return out;
}

PBRT_HD ClosureSpectralSample SampleClosureStandardSpectral4Fwd(const SurfaceClosure& c,
                                                                const Vec3f& wo, const Vec2f& u,
                                                                float uChoice,
                                                                const SampledWavelengths& sw,
                                                                const ClosureSpectralContext& sctx,
                                                                uint16_t lobeMask = kLobeMaskAll) {
    return SampleClosureStandardSpectral4T<false>(c, wo, u, uChoice, sw, sctx, lobeMask);
}

PBRT_HD ClosureSpectralSample SampleClosureStandardSpectral4(const SurfaceClosure& c,
                                                             const Vec3f& wo, const Vec2f& u,
                                                             float uChoice,
                                                             const SampledWavelengths& sw,
                                                             const ClosureSpectralContext& sctx,
                                                             uint16_t lobeMask = kLobeMaskAll) {
    return SampleClosureStandardSpectral4T<true>(c, wo, u, uChoice, sw, sctx, lobeMask);
}

PBRT_HD ClosureEvalResult EvalClosure(const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi,
                                      const ClosureEvalContext& ctx = ClosureEvalContext{},
                                      uint16_t lobeMask = kLobeMaskAll);

PBRT_HD ClosureSpectralEvalResult EvalClosureSpectral4(const SurfaceClosure& c, const Vec3f& wo,
                                                       const Vec3f& wi,
                                                       const SampledWavelengths& sw,
                                                       const ClosureSpectralContext& sctx,
                                                       uint16_t lobeMask = kLobeMaskAll);

PBRT_HD ClosureSpectralSample SampleClosureSpectral4(const SurfaceClosure& c, const Vec3f& wo,
                                                     const Vec2f& u, float uChoice,
                                                     const SampledWavelengths& sw,
                                                     const ClosureSpectralContext& sctx,
                                                     uint16_t lobeMask = kLobeMaskAll);

namespace closure_detail {

template <bool kNeedRev = true>
PBRT_HD ClosureSpectralEvalResult EvalClosureHairSpectral4T(const SurfaceClosure& c,
                                                            const Vec3f& wo, const Vec3f& wi,
                                                            const SampledWavelengths& sw,
                                                            const ClosureSpectralContext& sctx,
                                                            uint16_t lobeMask = kLobeMaskAll) {
    ClosureSpectralEvalResult res{};
    if (c.lobeCount == 0u || lobeMask == 0u) return res;
    const ClosureLobe& lobe = c.lobes[0];
    if (!LobeMatchesMask(lobe.flags, lobeMask)) return res;
    if (!DirectionMatchesMask(wo, wi, lobeMask)) return res;
    GpuMaterial hMat{};
    GpuMaterialExt hExt{};
    ReconstructHairMaterial(c, lobe, &hMat, &hExt);

    float sinThetaO = Clamp(wo.x, -0.9999f, 0.9999f);
    float cosThetaO = sqrtf(fmaxf(1e-6f, 1.0f - sinThetaO * sinThetaO));
    float phiO = atan2f(wo.y, wo.z);

    HairScatteringSetup st{};
    ComputeHairScatteringSetup(hMat, &hExt, sinThetaO, cosThetaO, c.hairH, &st);
    Vec3f apRgb[4];
    ComputeHairApRGB(st, lobe.colorA, apRgb);
    HairEvalTerms terms = ComputeHairEvalTerms(st, sinThetaO, cosThetaO, phiO, wi);
    float w[4];
    ComputeHairLobeWeights(apRgb, w);
    res.pdfFwd = DotHairTermsScalar(w, terms.mn);
    if constexpr (kNeedRev) {
        (void)EvalHairBSDFWithSigmaA(hMat, lobe.colorA, wi, wo, &res.pdfRev, c.hairH, &hExt);
    }
    if (res.pdfFwd <= 0.0f) return res;

    float4 sig4 = LiftSigmaASpectralCtx4(sctx.rgb2specLut, lobe.colorA, sw);
    auto evalLane = [&](float sig) -> float {
        float ap[4];
        ComputeHairApScalar(st, sig, ap);
        return DotHairTermsScalar(ap, terms.mn) * terms.invAbsCosI;
    };
    float f0 = evalLane(sig4.x);
    res.f4 = sw.secondaryTerminated
                 ? MakeF4(f0, 0.0f, 0.0f, 0.0f)
                 : MakeF4(f0, evalLane(sig4.y), evalLane(sig4.z), evalLane(sig4.w));
    return res;
}

PBRT_HD ClosureSpectralEvalResult EvalNonLayeredClosureSpectral4(const SurfaceClosure& c,
                                                                 const Vec3f& wo, const Vec3f& wi,
                                                                 const SampledWavelengths& sw,
                                                                 const ClosureSpectralContext& sctx,
                                                                 uint16_t lobeMask) {
    ClosureSpectralEvalResult res{};
    if (c.lobeCount == 0u || lobeMask == 0u) return res;

    if (c.tier == ClosureTier::kSpecial) {
        if (c.lobeCount != 1u) return res;
        const ClosureLobe& lobe = c.lobes[0];
        if (!LobeMatchesMask(lobe.flags, lobeMask)) return res;
        auto kind = static_cast<ClosureLobeKind>(lobe.kind);
        if (kind == ClosureLobeKind::kHair) {
            return EvalClosureHairSpectral4T<true>(c, wo, wi, sw, sctx, lobeMask);
        }
        if (kind == ClosureLobeKind::kSubsurface) {
            if (!DirectionMatchesMask(wo, wi, lobeMask)) return res;
            if (wo.z <= 1e-6f || wi.z <= 1e-6f) return res;
            GpuMaterialSpectral ms = LookupSpectralEntry(sctx, c.sourceMatId);
            float4 alb4 = EvalRgbOrSpd4Ctx(sctx, lobe.colorA, ms.albedoSpdId, sw);
            float4 f4 = EvalEonDiffuseT<float4>(alb4, lobe.roughnessU, wo, wi);
            res.f4 = ScaleF4(sw.secondaryTerminated ? TermSec4(f4) : f4, lobe.weight);
            res.pdfFwd = CosineHemispherePdf(wi.z);
            res.pdfRev = CosineHemispherePdf(wo.z);
            return res;
        }
        return res;
    }

    return EvalClosureStandardSpectral4(c, wo, wi, sw, sctx, lobeMask);
}

struct ClosureSpectralLayeredOps {
    using Color = float4;
    using SampleOut = ClosureSpecLayeredSample;

    const ClosureSpectralContext* sctx;
    const GpuMaterial* topMat;
    const GpuMaterial* botMat;
    const GpuMaterialExt* botExt;
    const SampledWavelengths* sw;
    const float4* sig4;
    uint32_t botId;
    float eta1;
    float eta2;

    PBRT_HD float4 Ones() const { return OnesF4(sw->secondaryTerminated); }
    PBRT_HD float4 OneMinus(float4 v) const { return OneMinusF4(v, sw->secondaryTerminated); }
    PBRT_HD float4 Finalize(float4 v) const { return sw->secondaryTerminated ? TermSec4(v) : v; }
    PBRT_HD float4 Transmittance(float absCosTheta) const {
        return LayeredTransmittanceCtx4(*sig4, topMat->layerThickness, absCosTheta,
                                        sw->secondaryTerminated);
    }
    PBRT_HD float4 TopFresnel(float cosTheta, float etaA, float etaB) const {
        return EvalLayeredTopFresnelCtx4(cosTheta, etaA, etaB, *topMat, *sw);
    }
    PBRT_HD float4 BotGlassFresnel(float cosTheta, float bEta, float e2) const {
        return EvalLayeredTopFresnelCtx4(cosTheta, bEta, e2, *botMat, *sw);
    }
    PBRT_HD float4 BotGlassAlbedo() const {
        GpuMaterialSpectral bMs = LookupSpectralEntry(*sctx, botId);
        return EvalRgbOrSpd4Ctx(*sctx, botMat->albedo, bMs.albedoSpdId, *sw);
    }
    PBRT_HD bool IsBotTransmissive() const { return IsLeafBottomTransmissive(*botMat, botExt); }
    PBRT_HD bool IsBotPureDelta(float) const { return IsLeafBottomPureDelta(*botMat); }
    PBRT_HD_NOINLINE float PdfLayered(const Vec3f& wo, const Vec3f& wi) const {
        LayeredEvalCtx pdfCtx{topMat,
                              botMat,
                              botExt,
                              sctx->dielectricELut,
                              sctx->dielectricEAvgLut,
                              sctx->sheenLtcLut,
                              nullptr,
                              eta1,
                              1,
                              1};
        return PdfLayeredLevel0(&pdfCtx, wo, wi);
    }
    PBRT_HD_NOINLINE float4 EvalTop(const Vec3f& wo, const Vec3f& wi, float* pdfOut) const {
        *pdfOut = 0.0f;
        if (IsLayeredTopSmooth(*topMat, eta1, eta2)) return ZeroF4();
        bool entering = (wo.z > 0.0f);
        float etaI = entering ? eta1 : eta2;
        float etaT = entering ? eta2 : eta1;
        bool matched = (fabsf(etaI - etaT) <= 1e-4f);
        uint32_t gFlags = matched ? kMatFlagThinWalled : kMatFlagNone;
        GlassMicrofacetTerms t =
            EvalGlassMirrorMicrofacet(topMat->roughness, topMat->roughnessV, eta2, gFlags, wo, wi,
                                      etaI, etaT, sctx->dielectricELut, sctx->dielectricEAvgLut);
        if (topMat->iridescence <= 1e-4f) {
            float F = 0.0f;
            if (t.cosH > 1e-6f) {
                F = FresnelDielectric(t.cosH, t.etaI, t.etaT);
                if (t.thinWalled && F < 1.0f) F = (2.0f * F) / (1.0f + F);
            }
            float g = CombineGlassMicrofacet<float>(t, F, F, nullptr);
            return sw->secondaryTerminated ? MakeF4(g, 0.0f, 0.0f, 0.0f) : MakeF4(g, g, g, g);
        }
        float4 F4 = (t.cosH > 1e-6f)
                        ? EvalLayeredTopFresnelCtx4(t.cosH, t.etaI, t.etaT, *topMat, *sw)
                        : ZeroF4();
        float4 g4 = CombineGlassMicrofacet<float4>(t, F4, 0.0f, nullptr);
        return sw->secondaryTerminated ? TermSec4(g4) : g4;
    }
    PBRT_HD float PdfTop(const Vec3f& wo, const Vec3f& wi) const {
        return EvalLayeredTopInterfacePacked(topMat, eta1, eta2, wo, wi, sctx->dielectricELut,
                                             sctx->dielectricEAvgLut)
            .w;
    }
    PBRT_HD_NOINLINE LayeredSampleResult<float4> SampleTop(const Vec3f& wo, const Vec2f& u,
                                                           float uChoice) const {
        LayeredSampleResult<float4> out{};
        out.weight = ZeroF4();
        out.bs = SampleLayeredTopInterface(topMat, eta1, eta2, wo, u, uChoice, sctx->dielectricELut,
                                           sctx->dielectricEAvgLut);
        if (!out.bs.valid) return out;
        bool entering = (wo.z > 0.0f);
        float etaI = entering ? eta1 : eta2;
        float etaT = entering ? eta2 : eta1;
        bool matched = (fabsf(etaI - etaT) <= 1e-4f);
        if (matched && topMat->iridescence <= 1e-4f) {
            out.weight = Ones();
            return out;
        }
        if (topMat->iridescence <= 1e-4f) {
            float w = out.bs.f.x * (fabsf(out.bs.wiLocal.z) / fmaxf(1e-7f, out.bs.pdf));
            out.weight = sw->secondaryTerminated ? MakeF4(w, 0.0f, 0.0f, 0.0f) : MakeF4(w, w, w, w);
            return out;
        }
        if (out.bs.isDelta) {
            float cosO = fabsf(wo.z);
            float4 F4 = EvalLayeredTopFresnelCtx4(cosO, etaI, etaT, *topMat, *sw);
            Vec3f fvRgb =
                EvalGlassThinFilmFresnel(cosO, etaI, etaT, matched, topMat->iridescence,
                                         topMat->iridescenceIor, topMat->iridescenceThicknessNm);
            float pRefl = GlassThinFilmSampleProb(fvRgb);
            if (!out.bs.isTransmission) {
                out.weight = ScaleF4(F4, 1.0f / fmaxf(1e-6f, pRefl));
            } else {
                float etaRatio = matched ? 1.0f : ((etaI * etaI) / fmaxf(1e-6f, etaT * etaT));
                out.weight = ScaleF4(OneMinus(F4), etaRatio / fmaxf(1e-6f, 1.0f - pRefl));
            }
            return out;
        }
        float dummyPdf = 0.0f;
        float4 f4 = EvalTop(wo, out.bs.wiLocal, &dummyPdf);
        out.weight = ScaleF4(f4, fabsf(out.bs.wiLocal.z) / fmaxf(1e-7f, out.bs.pdf));
        return out;
    }
    PBRT_HD void BuildLeafBottomClosure(float woZ, float etaIn, SurfaceClosure* outBc,
                                        ClosureSpectralContext* outBotSctx) const {
        *outBotSctx = *sctx;
        outBotSctx->topMedMatId = kAirMatSentinel;
        outBotSctx->etaTMedMatId = kAirMatSentinel;
        outBotSctx->mode = TransportMode::kRadiance;

        ClosureBuildParams bp{};
        bp.mediumEta1 = etaIn;
        bp.matId = botId;
        bp.materials = sctx->materials;
        bp.materialExt = sctx->materialExt;
        bp.materialCount = sctx->materialCount;

        auto bType = static_cast<MaterialType>(botMat->type);
        if (bType == MaterialType::kGlass) {
            LayeredBottomGlassEtas be = ResolveLayeredBottomGlassEtas(*botMat, woZ, etaIn);
            bp.forceThinWalled = be.matched;
            bp.etaIOverride = be.etaI;
            bp.etaTOverride = be.etaT;
        } else if (bType == MaterialType::kPrincipled && botExt != nullptr &&
                   (botExt->transmissionWeight > 1e-5f || botExt->subsurfaceWeight > 1e-5f ||
                    botExt->diffuseTransmissionWeight > 1e-5f)) {
            LayeredBottomGlassEtas be = ResolveLayeredBottomGlassEtas(*botMat, woZ, etaIn);
            bp.etaIOverride = be.etaI;
            bp.etaTOverride = be.etaT;
        }
        *outBc = SurfaceClosure{};
        BuildClosureIntoSink<false>(ClosureLocalSink{outBc}, *botMat, botExt, bp);
    }
    PBRT_HD_NOINLINE float4 EvalBot(const Vec3f& wo, const Vec3f& wi, uint32_t, float etaIn,
                                    float* pdfOut) const {
        *pdfOut = 0.0f;
        auto bType = static_cast<MaterialType>(botMat->type);
        if (bType == MaterialType::kMirror || bType == MaterialType::kInterface) {
            return ZeroF4();
        }
        if (bType == MaterialType::kGlass) {
            LayeredBottomGlassEtas be = ResolveLayeredBottomGlassEtas(*botMat, wo.z, etaIn);
            if (be.matched && botMat->iridescence <= 1e-4f) return ZeroF4();
        }
        ClosureSpectralContext botSctx{};
        SurfaceClosure bc{};
        BuildLeafBottomClosure(wo.z, etaIn, &bc, &botSctx);
        ClosureSpectralEvalResult ev =
            EvalClosureStandardSpectral4Fwd(bc, wo, wi, *sw, botSctx, kLobeMaskAll);
        *pdfOut = ev.pdfFwd;
        return ev.f4;
    }
    PBRT_HD_NOINLINE LayeredSampleResult<float4>
    SampleBot(const Vec3f& wo, const Vec2f& u, float uChoice, uint32_t, float etaIn) const {
        LayeredSampleResult<float4> out{};
        out.weight = ZeroF4();
        out.bs = SampleLeafBottomBSDF(*botMat, wo, u, uChoice, etaIn, botExt, sctx->dielectricELut,
                                      sctx->dielectricEAvgLut, sctx->sheenLtcLut);
        if (!out.bs.valid) return out;

        auto bType = static_cast<MaterialType>(botMat->type);
        if (!out.bs.isDelta) {
            float dummyPdf = 0.0f;
            float4 f4 = EvalBot(wo, out.bs.wiLocal, 0u, etaIn, &dummyPdf);
            out.weight = ScaleF4(f4, fabsf(out.bs.wiLocal.z) / fmaxf(1e-7f, out.bs.pdf));
            return out;
        }
        if (bType == MaterialType::kMirror) {
            out.weight = EvalRgbOrSpd4Ctx(*sctx, botMat->specular, -1, *sw);
            return out;
        }
        if (bType == MaterialType::kInterface) {
            out.weight = Ones();
            return out;
        }
        if (bType == MaterialType::kMetal) {
            GpuMaterialSpectral bMs = LookupSpectralEntry(*sctx, botId);
            float4 eta4 = EvalRgbOrSpd4Ctx(*sctx, botMat->specular, bMs.etaSpdId, *sw);
            float4 k4 = EvalRgbOrSpd4Ctx(*sctx, botMat->k, bMs.kSpdId, *sw);
            float cosO = fmaxf(1e-6f, fabsf(wo.z));
            Vec3f f012 = FresnelConductor(cosO, Vec3f(etaIn), Vec3f(eta4.x, eta4.y, eta4.z),
                                          Vec3f(k4.x, k4.y, k4.z));
            float f3 =
                sw->secondaryTerminated ? 0.0f : FresnelConductorScalar(cosO, etaIn, eta4.w, k4.w);
            if (botMat->iridescence > 1e-4f) {
                float irid = Clamp(botMat->iridescence, 0.0f, 1.0f);
                float4 fIrid4 = EvalThinFilmMetalCtx4(*sctx, cosO, botMat->iridescenceIor,
                                                      botMat->iridescenceThicknessNm, eta4, k4, *sw,
                                                      etaIn, etaIn);
                f012 = Lerp(irid, f012, Vec3f(fIrid4.x, fIrid4.y, fIrid4.z));
                if (!sw->secondaryTerminated) f3 = Lerp(irid, f3, fIrid4.w);
            }
            out.weight = MakeF4(f012.x, f012.y, f012.z, f3);
            return out;
        }
        if (bType == MaterialType::kGlass) {
            LayeredBottomGlassEtas be = ResolveLayeredBottomGlassEtas(*botMat, wo.z, etaIn);
            GpuMaterialSpectral bMs = LookupSpectralEntry(*sctx, botId);
            if (be.matched && botMat->iridescence <= 1e-4f) {
                out.weight = EvalRgbOrSpd4Ctx(*sctx, botMat->albedo, bMs.albedoSpdId, *sw);
                return out;
            }
            bool thinW = be.matched || ((botMat->flags & kMatFlagThinWalled) != 0u);
            if (botMat->iridescence > 1e-4f) {
                float cosO = fabsf(wo.z);
                float irid = Clamp(botMat->iridescence, 0.0f, 1.0f);
                Vec3f fvRgb = EvalGlassThinFilmFresnel(cosO, be.etaI, be.etaT, thinW,
                                                       botMat->iridescence, botMat->iridescenceIor,
                                                       botMat->iridescenceThicknessNm);
                float pRefl = GlassThinFilmSampleProb(fvRgb);
                float invProb = 1.0f / fmaxf(1e-6f, out.bs.isTransmission ? (1.0f - pRefl) : pRefl);
                float4 col4 = out.bs.isTransmission
                                  ? EvalRgbOrSpd4Ctx(*sctx, botMat->albedo, bMs.albedoSpdId, *sw)
                                  : EvalRgbOrSpd4Ctx(*sctx, botMat->specular, -1, *sw);
                float etaRatio =
                    thinW ? 1.0f : ((be.etaI * be.etaI) / fmaxf(1e-6f, be.etaT * be.etaT));
                auto lane = [&](float lam, float cVal) -> float {
                    float Fk = EvalThinFilmGlassLane(cosO, be.etaI, be.etaT, thinW, irid,
                                                     botMat->iridescenceIor,
                                                     botMat->iridescenceThicknessNm, lam);
                    return out.bs.isTransmission ? (cVal * etaRatio * (1.0f - Fk) * invProb)
                                                 : (cVal * Fk * invProb);
                };
                float w0 = lane(sw->lambda[0], col4.x);
                out.weight = sw->secondaryTerminated
                                 ? MakeF4(w0, 0.0f, 0.0f, 0.0f)
                                 : MakeF4(w0, lane(sw->lambda[1], col4.y),
                                          lane(sw->lambda[2], col4.z), lane(sw->lambda[3], col4.w));
                return out;
            }
            if (out.bs.isTransmission) {
                float etaRatio =
                    thinW ? 1.0f : ((be.etaI * be.etaI) / fmaxf(1e-6f, be.etaT * be.etaT));
                float4 alb4 = EvalRgbOrSpd4Ctx(*sctx, botMat->albedo, bMs.albedoSpdId, *sw);
                out.weight = ScaleF4(alb4, etaRatio);
                return out;
            }
            out.weight = EvalRgbOrSpd4Ctx(*sctx, botMat->specular, -1, *sw);
            return out;
        }
        float fac = fabsf(out.bs.wiLocal.z) / fmaxf(1e-7f, out.bs.pdf);
        out.weight = ScaleF4(EvalRgbOrSpd4Ctx(*sctx, out.bs.f, -1, *sw), fac);
        return out;
    }
    PBRT_HD ClosureSpecLayeredSample SampleBotCollapsed(const Vec3f& wo, const Vec2f& u,
                                                        float uChoice, uint32_t seed,
                                                        float etaIn) const {
        LayeredSampleResult<float4> sb = SampleBot(wo, u, uChoice, seed, etaIn);
        return ClosureSpecLayeredSample{sb.bs, sb.weight};
    }
    PBRT_HD ClosureSpecLayeredSample EmptySample() const {
        return ClosureSpecLayeredSample{BSDFSample{}, ZeroF4()};
    }
    PBRT_HD ClosureSpecLayeredSample FinalizeSampleExit(const Vec3f& wo, const Vec3f& wiExit,
                                                        float4 betaExit, bool allDelta) const {
        ClosureSpecLayeredSample out = EmptySample();
        if (fabsf(wiExit.z) <= 1e-6f || !IsFiniteF4(betaExit) || MaxCompF4(betaExit) <= 0.0f) {
            return out;
        }
        out.bs.wiLocal = wiExit;
        out.bs.isTransmission = !SameHemisphere(wo, wiExit);
        out.bs.isDelta = allDelta;
        out.w4 = sw->secondaryTerminated ? TermSec4(betaExit) : betaExit;
        if (allDelta) {
            out.bs.pdf = 1.0f;
            out.bs.f = Vec3f(out.w4.x / fmaxf(1e-6f, fabsf(wiExit.z)));
            out.bs.valid = IsFiniteF4(out.w4);
        } else {
            out.bs.pdf = PdfLayered(wo, wiExit);
            if (out.bs.pdf > 1e-6f) {
                out.bs.f = Vec3f(out.w4.x * (out.bs.pdf / fmaxf(1e-6f, fabsf(wiExit.z))));
                out.bs.valid = IsFiniteF4(out.w4);
            }
        }
        return out;
    }
};

PBRT_HD const GpuMaterial*
ResolveSpectralLayeredBottomCtx(const SurfaceClosure& c, const ClosureLobe& lobe,
                                const ClosureSpectralContext& sctx, uint32_t* outBotId,
                                GpuMaterial* fallbackStorage, const GpuMaterialExt** outBotExt) {
    *outBotExt = nullptr;
    uint32_t botId = (c.specialSubMatId != kAirMatSentinel) ? c.specialSubMatId : c.sourceMatId;
    *outBotId = botId;
    const GpuMaterial* botPtr = sctx.layeredBotMat;
    if (botPtr != nullptr) {
        *outBotExt = sctx.layeredBotExt;
        if (*outBotExt == nullptr && c.specialSubMatId != kAirMatSentinel) {
            *outBotExt = LookupMaterialExtSafe(sctx.materials, sctx.materialExt, sctx.materialCount,
                                               c.specialSubMatId);
        }
    } else {
        botPtr = LookupMaterialSafe(sctx.materials, sctx.materialCount, c.specialSubMatId);
        if (botPtr != nullptr) {
            *outBotExt = LookupMaterialExtSafe(sctx.materials, sctx.materialExt, sctx.materialCount,
                                               c.specialSubMatId);
        } else {
            *fallbackStorage = MakeMatteMaterial(lobe.colorA);
            botPtr = fallbackStorage;
        }
    }
    if (static_cast<MaterialType>(botPtr->type) == MaterialType::kLayered) {
        if (botPtr->layerBottomMatId != kAirMatSentinel &&
            LookupMaterialSafe(sctx.materials, sctx.materialCount, botPtr->layerBottomMatId) !=
                nullptr) {
            *outBotId = botPtr->layerBottomMatId;
        }
        botPtr = ResolveLayeredInnerBottomPtr(*botPtr, sctx.materials, fallbackStorage);
        *outBotExt =
            LookupMaterialExtSafe(sctx.materials, sctx.materialExt, sctx.materialCount, *outBotId);
    }
    return botPtr;
}

} // namespace closure_detail

} // namespace pbrt
