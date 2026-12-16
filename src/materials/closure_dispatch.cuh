#pragma once

#include "materials/closure_sample.cuh"

namespace pbrt {

PBRT_HD bool ClosureHasFlag(const SurfaceClosure& c, uint32_t flag) {
    return (c.flags & flag) != 0u;
}

PBRT_HD bool ClosureIsInterface(const SurfaceClosure& c) {
    return (c.flags & kClosureFlagInterface) != 0u && c.lobeCount == 1u &&
           static_cast<ClosureLobeKind>(c.lobes[0].kind) == ClosureLobeKind::kInterface;
}

PBRT_HD bool ClosureHasNonDelta(const SurfaceClosure& c) {
    for (uint8_t i = 0u; i < c.lobeCount && i < kMaxClosureLobes; ++i) {
        const ClosureLobe& l = c.lobes[i];
        if (static_cast<ClosureLobeKind>(l.kind) == ClosureLobeKind::kNone) continue;
        if ((l.flags & kLobeFlagDelta) == 0u && (l.weight > 0.0f || l.sampleWeight > 0.0f)) {
            return true;
        }
    }
    return false;
}

PBRT_HD bool ClosureIsPureDelta(const SurfaceClosure& c) {
    return c.lobeCount > 0u && !ClosureHasNonDelta(c);
}

PBRT_HD bool ClosureHasDiffuse(const SurfaceClosure& c) {
    return (c.flags & kClosureFlagHasDiffuse) != 0u;
}

PBRT_HD bool ClosureHasRoughLobeAbove(const SurfaceClosure& c, float minRoughness) {
    for (uint8_t i = 0u; i < c.lobeCount && i < kMaxClosureLobes; ++i) {
        const ClosureLobe& l = c.lobes[i];
        if (static_cast<ClosureLobeKind>(l.kind) == ClosureLobeKind::kNone) continue;
        if ((l.flags & kLobeFlagDelta) != 0u) continue;
        if (l.weight <= 0.0f) continue;
        if (closure_detail::LobeEffectiveRoughness(l) >= minRoughness) {
            return true;
        }
    }
    return false;
}

PBRT_HD float ClosureMinNonDeltaRoughness(const SurfaceClosure& c) {
    float minR = 2.0f;
    for (uint8_t i = 0u; i < c.lobeCount && i < kMaxClosureLobes; ++i) {
        const ClosureLobe& l = c.lobes[i];
        if (static_cast<ClosureLobeKind>(l.kind) == ClosureLobeKind::kNone) continue;
        if ((l.flags & kLobeFlagDelta) != 0u) continue;
        if (l.weight <= 0.0f) continue;
        minR = fminf(minR, closure_detail::LobeEffectiveRoughness(l));
    }
    return (minR <= 1.0f) ? minR : 0.0f;
}

PBRT_HD bool ClosureLobeIsRoughReceiver(const ClosureLobe& lobe, float glossyThreshold) {
    auto kind = static_cast<ClosureLobeKind>(lobe.kind);
    if (kind == ClosureLobeKind::kNone || kind == ClosureLobeKind::kInterface) return false;
    if (lobe.weight <= 1e-6f || (lobe.flags & kLobeFlagDelta) != 0u) return false;
    if ((lobe.flags & kLobeFlagDiffuse) != 0u) return true;
    return sqrtf(fmaxf(0.0f, lobe.roughnessU * lobe.roughnessV)) > glossyThreshold;
}

PBRT_HD bool ClosureHasRoughReceiverLobe(const SurfaceClosure& c, float glossyThreshold) {
    if (ClosureHasFlag(c, kClosureFlagUnlit | kClosureFlagHoldout | kClosureFlagInterface)) {
        return false;
    }
    for (uint8_t i = 0u; i < c.lobeCount && i < kMaxClosureLobes; ++i) {
        if (ClosureLobeIsRoughReceiver(c.lobes[i], glossyThreshold)) {
            return true;
        }
    }
    return false;
}

struct ClosureRoughnessSplit {
    uint8_t roughMask = 0u;
    uint8_t sharpMask = 0u;
    float pSharp = 0.0f;
    bool hasNonDeltaRough = false;
    bool hasNonDeltaSharp = false;
};

namespace closure_detail {

PBRT_HD float EstimateLobeDirectionalEnergy(const SurfaceClosure& c, const ClosureLobe& lobe,
                                            const Vec3f& woLocal) {
    float cosO = fmaxf(1e-6f, fabsf(woLocal.z));
    float eta1 = fmaxf(1e-4f, (c.etaIOverride > 0.0f) ? c.etaIOverride : c.mediumEta1);
    auto kind = static_cast<ClosureLobeKind>(lobe.kind);
    float energy = 0.0f;

    switch (kind) {
    case ClosureLobeKind::kDiffuseEon:
    case ClosureLobeKind::kDiffuseTransmission: {
        float albLum = fmaxf(0.0f, Luminance(lobe.colorA));
        float atten = 1.0f;
        auto attenKind = static_cast<LobeAttenKind>(lobe.attenKind);
        if (attenKind == LobeAttenKind::kDielectricPlastic) {
            float fMacroO = FresnelDielectric(cosO, eta1, lobe.eta);
            float specLum = Clamp(Luminance(lobe.colorB), 0.0f, 1.0f);
            atten = fmaxf(0.0f, 1.0f - specLum * fMacroO);
        } else if (attenKind == LobeAttenKind::kPrincipledDiel) {
            float f0Base = DielectricF0(lobe.eta, eta1);
            float specFac = Clamp(lobe.param1, 0.0f, 1.0f);
            float specLum = Clamp(Luminance(lobe.colorB), 0.0f, 1.0f);
            float dF0 = Clamp(specLum * f0Base, 0.0f, 1.0f) * specFac;
            float fMacroO = dF0 + (specFac - dF0) * SchlickPow5(cosO);
            atten = fmaxf(0.0f, 1.0f - fMacroO);
        }
        energy = lobe.weight * albLum * atten;
        break;
    }
    case ClosureLobeKind::kSubstrateDiffuse: {
        float albLum = fmaxf(0.0f, Luminance(lobe.colorA));
        float specLum = Clamp(Luminance(lobe.colorB), 0.0f, 1.0f);
        float attenO = 1.0f - SchlickPow5(0.5f * cosO);
        energy = lobe.weight * albLum * fmaxf(0.0f, 1.0f - specLum) * attenO;
        break;
    }
    case ClosureLobeKind::kMicrofacetReflect:
    case ClosureLobeKind::kDeltaReflect: {
        auto fKind = static_cast<LobeFresnelKind>(lobe.fresnelKind);
        if (fKind == LobeFresnelKind::kPerfect) {
            energy = lobe.weight * fmaxf(0.0f, Luminance(lobe.colorA));
        } else if (fKind == LobeFresnelKind::kConductor) {
            Vec3f F = FresnelConductor(cosO, Vec3f(eta1), lobe.colorA, lobe.colorB);
            if ((lobe.flags & kLobeFlagIridescent) != 0u && c.iridescence > 1e-4f) {
                Vec3f fIrid = EvalThinFilmConductorRGB(cosO, eta1, c.iridescenceIor, lobe.colorA,
                                                       lobe.colorB, c.iridescenceThicknessNm);
                F = Lerp(Clamp(c.iridescence, 0.0f, 1.0f), F, fIrid);
            }
            energy = lobe.weight * fmaxf(0.0f, Luminance(F));
        } else if (fKind == LobeFresnelKind::kDielectric) {
            float F = FresnelDielectric(cosO, eta1, lobe.eta);
            float fLum = F;
            if ((lobe.flags & kLobeFlagIridescent) != 0u && c.iridescence > 1e-4f) {
                Vec3f fIrid = EvalThinFilmDielectricRGB(cosO, eta1, c.iridescenceIor, lobe.eta,
                                                        c.iridescenceThicknessNm);
                fLum = Lerp(Clamp(c.iridescence, 0.0f, 1.0f), F, fmaxf(0.0f, Luminance(fIrid)));
            }
            energy = lobe.weight * fmaxf(0.0f, Luminance(lobe.colorA)) * fLum;
        } else if (fKind == LobeFresnelKind::kSubstrateSchlick) {
            float specLum = Clamp(Luminance(lobe.colorA), 0.0f, 1.0f);
            float F = specLum + (1.0f - specLum) * SchlickPow5(cosO);
            energy = lobe.weight * F;
        } else if (fKind == LobeFresnelKind::kPrincipledF82) {
            Vec3f alb = lobe.colorA;
            Vec3f specCol = lobe.colorB;
            float m = Clamp(lobe.param0, 0.0f, 1.0f);
            float specFac = Clamp(lobe.param1, 0.0f, 1.0f);
            float tintFac = Clamp(lobe.param2, 0.0f, 1.0f);
            float f0Base = DielectricF0(lobe.eta, eta1);
            Vec3f dielF0 = Min(specCol * f0Base, Vec3f(1.0f)) * specFac;
            Vec3f fDiel = dielF0 + (Vec3f(specFac) - dielF0) * SchlickPow5(cosO);
            Vec3f f82Tint = Lerp(tintFac, Vec3f(1.0f), ClampVec(specCol, 0.0f, 1.0f));
            Vec3f fMet = FresnelF82(cosO, alb, f82Tint);
            Vec3f F = Lerp(m, fDiel, fMet);
            if ((lobe.flags & kLobeFlagIridescent) != 0u && c.iridescence > 1e-4f) {
                Vec3f fIrid = EvalIridescenceFresnel(
                    cosO, c.iridescenceIor, c.iridescenceThicknessNm, alb, lobe.eta, eta1, m);
                F = Lerp(Clamp(c.iridescence, 0.0f, 1.0f), F, fIrid);
            }
            energy = lobe.weight * fmaxf(0.0f, Luminance(F));
        }
        break;
    }
    case ClosureLobeKind::kClearcoat: {
        float f0Coat = DielectricF0(fmaxf(1.01f, lobe.eta));
        float Fc = f0Coat + (1.0f - f0Coat) * SchlickPow5(cosO);
        energy = lobe.weight * Fc;
        break;
    }
    case ClosureLobeKind::kSheenLtc: {
        float shE = SheenDirectionalAlbedo(cosO, lobe.roughnessU);
        energy = lobe.weight * fmaxf(0.0f, Luminance(lobe.colorA)) * shE;
        break;
    }
    case ClosureLobeKind::kMicrofacetGlass:
    case ClosureLobeKind::kDeltaGlass: {
        bool thinWalled = (lobe.flags & kLobeFlagThinWalled) != 0u;
        bool entering = (woLocal.z > 0.0f);
        float etaI = 1.0f;
        float etaT = lobe.eta;
        ResolveGlassEtasRgb(c, lobe, thinWalled, entering, &etaI, &etaT);
        float F = FresnelDielectric(cosO, etaI, etaT);
        if (thinWalled && F < 1.0f) {
            F = (2.0f * F) / (1.0f + F);
        }
        if ((lobe.flags & kLobeFlagIridescent) != 0u && c.iridescence > 1e-4f) {
            Vec3f fIrid = EvalGlassThinFilmFresnel(cosO, etaI, etaT, thinWalled, c.iridescence,
                                                   c.iridescenceIor, c.iridescenceThicknessNm);
            F = Clamp(Luminance(fIrid), 0.0f, 1.0f);
        }
        float reflLum = fmaxf(0.0f, Luminance(lobe.colorA));
        float transLum = fmaxf(0.0f, Luminance(lobe.colorB));
        energy = lobe.weight * (F * reflLum + (1.0f - F) * transLum);
        break;
    }
    default: {
        energy = lobe.weight * fmaxf(0.0f, Luminance(lobe.colorA));
        break;
    }
    }

    if ((lobe.flags & kLobeFlagUnderSheen) != 0u) {
        if ((c.flags & kClosureFlagHasSheen) != 0u || Luminance(c.sheenColor) > 1e-4f) {
            float shE = SheenDirectionalAlbedo(cosO, c.sheenRoughness);
            float shAtten = Clamp(1.0f - MaxComponent(c.sheenColor) * shE, 0.0f, 1.0f);
            energy *= shAtten;
        }
    }
    if ((lobe.flags & kLobeFlagUnderCoat) != 0u) {
        float cc = Clamp(c.coatWeight, 0.0f, 1.0f);
        if (cc > 1e-4f) {
            float coatIor = fmaxf(1.01f, c.coatIor);
            float f0Coat = DielectricF0(coatIor);
            float coatF = cc * (f0Coat + (1.0f - f0Coat) * SchlickPow5(cosO));
            float coatAtten = fmaxf(0.0f, 1.0f - coatF);
            Vec3f cCol = Lerp(cc, Vec3f(1.0f), ClampVec(c.coatColor, 0.0f, 1.0f));
            coatAtten *= fmaxf(0.0f, Luminance(cCol));
            float coatDarken = Clamp(c.coatDarkening, 0.0f, 1.0f);
            if (coatDarken > 0.0f) {
                float fAvgCoat = f0Coat + (1.0f - f0Coat) * (1.0f / 21.0f);
                float kr = Clamp(1.0f - (1.0f - fAvgCoat) / (coatIor * coatIor), 0.0f, 0.95f);
                float baseAlb = Clamp(c.coatBaseAlbLum, 0.0f, 1.0f);
                float darkenS = baseAlb / fmaxf(1e-4f, 1.0f - kr * (1.0f - baseAlb));
                coatAtten *= Lerp(cc * coatDarken, 1.0f, Clamp(darkenS, 0.0f, 1.0f));
            }
            energy *= coatAtten;
        }
    }

    return isfinite(energy) ? fmaxf(energy, 1e-4f * lobe.weight) : (1e-4f * lobe.weight);
}

} // namespace closure_detail

PBRT_HD ClosureRoughnessSplit PartitionClosureByRoughness(const SurfaceClosure& c,
                                                          const Vec3f& woLocal,
                                                          float glossyThreshold) {
    ClosureRoughnessSplit split{};
    float eRough = 0.0f;
    float eSharp = 0.0f;

    for (uint8_t i = 0u; i < c.lobeCount && i < kMaxClosureLobes; ++i) {
        const ClosureLobe& lobe = c.lobes[i];
        auto kind = static_cast<ClosureLobeKind>(lobe.kind);
        if (kind == ClosureLobeKind::kNone || kind == ClosureLobeKind::kInterface ||
            lobe.weight <= 1e-6f || !closure_detail::LobeActiveForWo(lobe, woLocal)) {
            continue;
        }

        float eLobe = closure_detail::EstimateLobeDirectionalEnergy(c, lobe, woLocal);
        uint8_t bit = static_cast<uint8_t>(1u << i);
        if (ClosureLobeIsRoughReceiver(lobe, glossyThreshold)) {
            split.roughMask |= bit;
            split.hasNonDeltaRough = true;
            eRough += eLobe;
        } else {
            split.sharpMask |= bit;
            if ((lobe.flags & kLobeFlagDelta) == 0u) {
                split.hasNonDeltaSharp = true;
            }
            eSharp += eLobe;
        }
    }

    if (split.sharpMask == 0u) {
        split.pSharp = 0.0f;
    } else if (split.roughMask == 0u) {
        split.pSharp = 1.0f;
    } else {
        split.pSharp = Clamp(eSharp / fmaxf(1e-6f, eRough + eSharp), 0.10f, 0.90f);
    }
    return split;
}

PBRT_HD void FilterClosureLobesInPlace(SurfaceClosure* c, uint8_t keepBitmask) {
    if (c == nullptr) return;
    uint8_t n =
        (c->lobeCount < kMaxClosureLobes) ? c->lobeCount : static_cast<uint8_t>(kMaxClosureLobes);
    uint8_t kept = 0u;
    for (uint8_t i = 0u; i < n; ++i) {
        if ((keepBitmask & static_cast<uint8_t>(1u << i)) != 0u) {
            if (kept != i) {
                c->lobes[kept] = c->lobes[i];
            }
            ++kept;
        }
    }
    for (uint8_t i = kept; i < kMaxClosureLobes; ++i) {
        c->lobes[i] = ClosureLobe{};
    }
    c->lobeCount = kept;
}

PBRT_HD void ApplyClosureRegularization(SurfaceClosure* c, float minRoughness) {
    if (c == nullptr || minRoughness <= 0.0f) return;
    float rMin = Clamp(minRoughness, 0.0f, 1.0f);
    float rDelta = fmaxf(0.005f, rMin);
    bool modifiedAny = false;

    for (uint8_t i = 0u; i < c->lobeCount && i < kMaxClosureLobes; ++i) {
        ClosureLobe& l = c->lobes[i];
        auto kind = static_cast<ClosureLobeKind>(l.kind);
        if (kind == ClosureLobeKind::kInterface || kind == ClosureLobeKind::kNone) {
            continue;
        }
        if (kind == ClosureLobeKind::kDeltaReflect) {
            l.kind = static_cast<uint8_t>(ClosureLobeKind::kMicrofacetReflect);
            l.roughnessU = fmaxf(l.roughnessU, rDelta);
            l.roughnessV = fmaxf(l.roughnessV, rDelta);
            l.flags = static_cast<uint16_t>((l.flags & ~kLobeFlagDelta) | kLobeFlagGlossy);
            modifiedAny = true;
        } else if (kind == ClosureLobeKind::kDeltaGlass) {
            l.kind = static_cast<uint8_t>(ClosureLobeKind::kMicrofacetGlass);
            l.roughnessU = fmaxf(l.roughnessU, rDelta);
            l.roughnessV = fmaxf(l.roughnessV, rDelta);
            l.flags = static_cast<uint16_t>((l.flags & ~kLobeFlagDelta) | kLobeFlagGlossy);
            modifiedAny = true;
        } else if (kind == ClosureLobeKind::kMicrofacetReflect ||
                   kind == ClosureLobeKind::kMicrofacetGlass ||
                   kind == ClosureLobeKind::kClearcoat || kind == ClosureLobeKind::kHair ||
                   kind == ClosureLobeKind::kLayered || kind == ClosureLobeKind::kSubsurface) {
            l.roughnessU = fmaxf(l.roughnessU, rMin);
            l.roughnessV = fmaxf(l.roughnessV, rMin);
            modifiedAny = true;
        } else if (kind == ClosureLobeKind::kSheenLtc) {
            l.roughnessU = fmaxf(l.roughnessU, rMin);
            l.roughnessV = fmaxf(l.roughnessV, rMin);
            c->sheenRoughness = fmaxf(c->sheenRoughness, rMin);
            modifiedAny = true;
        }
    }

    if (modifiedAny) {
        c->aovRoughness = fmaxf(c->aovRoughness, rMin);
        closure_detail::RefreshClosureFlags(c);
    }
}

PBRT_HD BSDFSample ClosureToBSDFSample(const ClosureSample& cs) {
    BSDFSample bs;
    bs.wiLocal = cs.wiLocal;
    bs.f = cs.f;
    bs.pdf = cs.pdfFwd;
    bs.isDelta = cs.isDelta;
    bs.isTransmission = cs.isTransmission;
    bs.isDiffuse = cs.isDiffuse;
    bs.valid = cs.valid;
    return bs;
}

PBRT_HD ClosureEvalResult EvalClosure(const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi,
                                      const ClosureEvalContext& ctx, uint16_t lobeMask) {
    ClosureEvalResult res{};
    if (c.lobeCount == 0u || lobeMask == 0u) return res;

    if (c.tier == ClosureTier::kSpecial) {
        if (c.lobeCount != 1u) return res;
        const ClosureLobe& lobe = c.lobes[0];
        if (!closure_detail::LobeMatchesMask(lobe.flags, lobeMask)) return res;
        auto kind = static_cast<ClosureLobeKind>(lobe.kind);
        if (kind == ClosureLobeKind::kHair) {
            if (!closure_detail::DirectionMatchesMask(wo, wi, lobeMask)) return res;
            GpuMaterial hMat{};
            GpuMaterialExt hExt{};
            closure_detail::ReconstructHairMaterial(c, lobe, &hMat, &hExt);
            res.f = EvalHairBSDFWithSigmaA(hMat, lobe.colorA, wo, wi, &res.pdfFwd, c.hairH, &hExt);
            (void)EvalHairBSDFWithSigmaA(hMat, lobe.colorA, wi, wo, &res.pdfRev, c.hairH, &hExt);
            return res;
        }
        if (kind == ClosureLobeKind::kLayered) {
            if (!closure_detail::DirectionMatchesMask(wo, wi, lobeMask)) return res;
            GpuMaterial topMat = closure_detail::ReconstructLayeredTopMaterial(c, lobe);
            GpuMaterial botFallback{};
            const GpuMaterialExt* botExt = nullptr;
            const GpuMaterial* botMat =
                closure_detail::ResolveLayeredBottomRgb(c, lobe, ctx, &botFallback, &botExt);
            float eta1 =
                (c.etaIOverride > 0.0f) ? fmaxf(1.0f, c.etaIOverride) : fmaxf(1.0f, c.mediumEta1);
            res.f = EvalLayeredBSDFWithBottom(
                topMat, *botMat, wo, wi, ctx.layerSeed, &res.pdfFwd, eta1, botExt,
                ctx.dielectricELut, ctx.dielectricEAvgLut, ctx.sheenLtcLut, ctx.materials);
            res.pdfRev =
                PdfLayeredBSDFWithBottom(topMat, *botMat, wi, wo, eta1, botExt, ctx.dielectricELut,
                                         ctx.dielectricEAvgLut, ctx.sheenLtcLut, ctx.materials);
            return res;
        }
        if (kind == ClosureLobeKind::kSubsurface) {
            if (!closure_detail::DirectionMatchesMask(wo, wi, lobeMask)) return res;
            if (wo.z <= 1e-6f || wi.z <= 1e-6f) return res;
            res.f = EvalEonDiffuse(lobe.colorA, lobe.roughnessU, wo, wi) * lobe.weight;
            res.pdfFwd = CosineHemispherePdf(wi.z);
            res.pdfRev = CosineHemispherePdf(wo.z);
            return res;
        }
        return res;
    }

    return EvalClosureStandard(c, wo, wi, ctx, lobeMask);
}

PBRT_HD Vec2f EvalClosurePdf(const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi,
                             const ClosureEvalContext& ctx = ClosureEvalContext{},
                             uint16_t lobeMask = kLobeMaskAll) {
    ClosureEvalResult r = EvalClosure(c, wo, wi, ctx, lobeMask);
    return Vec2f(r.pdfFwd, r.pdfRev);
}

template <bool kNeedRev = true>
PBRT_HD ClosureSample SampleClosureHairRgbT(const SurfaceClosure& c, const Vec3f& wo,
                                            const Vec2f& u, float uChoice,
                                            uint16_t lobeMask = kLobeMaskAll) {
    ClosureSample s{};
    if (c.lobeCount == 0u || lobeMask == 0u) return s;
    const ClosureLobe& lobe = c.lobes[0];
    if (!closure_detail::LobeMatchesMask(lobe.flags, lobeMask)) return s;
    GpuMaterial hMat{};
    GpuMaterialExt hExt{};
    closure_detail::ReconstructHairMaterial(c, lobe, &hMat, &hExt);
    BSDFSample bs = SampleHairBSDF(hMat, wo, u, uChoice, c.hairH, &hExt);
    if (!bs.valid || !closure_detail::DirectionMatchesMask(wo, bs.wiLocal, lobeMask)) {
        return s;
    }
    float pdfRev = 0.0f;
    if constexpr (kNeedRev) {
        (void)EvalHairBSDFWithSigmaA(hMat, lobe.colorA, bs.wiLocal, wo, &pdfRev, c.hairH, &hExt);
    }
    s.wiLocal = bs.wiLocal;
    s.f = bs.f;
    s.pdfFwd = bs.pdf;
    s.pdfRev = pdfRev;
    s.sampledRoughness = closure_detail::LobeEffectiveRoughness(lobe);
    s.lobeFlags = lobe.flags;
    s.lobeKind = ClosureLobeKind::kHair;
    s.lobeIdx = 0u;
    s.isDelta = false;
    s.isTransmission = !SameHemisphere(wo, bs.wiLocal);
    s.isDiffuse = false;
    s.valid = true;
    return s;
}

template <bool kNeedRev = true>
PBRT_HD ClosureSample SampleClosureLayeredRgbT(const SurfaceClosure& c, const Vec3f& wo,
                                               const Vec2f& u, float uChoice,
                                               const ClosureEvalContext& ctx,
                                               uint16_t lobeMask = kLobeMaskAll) {
    ClosureSample s{};
    if (c.lobeCount == 0u || lobeMask == 0u) return s;
    const ClosureLobe& lobe = c.lobes[0];
    if (!closure_detail::LobeMatchesMask(lobe.flags, lobeMask)) return s;
    GpuMaterial topMat = closure_detail::ReconstructLayeredTopMaterial(c, lobe);
    GpuMaterial botFallback{};
    const GpuMaterialExt* botExt = nullptr;
    const GpuMaterial* botMat =
        closure_detail::ResolveLayeredBottomRgb(c, lobe, ctx, &botFallback, &botExt);
    float eta1 = (c.etaIOverride > 0.0f) ? fmaxf(1.0f, c.etaIOverride) : fmaxf(1.0f, c.mediumEta1);
    BSDFSample bs = SampleLayeredBSDFWithBottom(
        topMat, *botMat, wo, u, uChoice, ctx.layerSeed, eta1, botExt, ctx.dielectricELut,
        ctx.dielectricEAvgLut, ctx.sheenLtcLut, ctx.materials);
    if (!bs.valid || !closure_detail::DirectionMatchesMask(wo, bs.wiLocal, lobeMask)) {
        return s;
    }
    s.wiLocal = bs.wiLocal;
    s.f = bs.f;
    s.pdfFwd = bs.pdf;
    if constexpr (kNeedRev) {
        s.pdfRev = bs.isDelta
                       ? bs.pdf
                       : PdfLayeredBSDFWithBottom(topMat, *botMat, bs.wiLocal, wo, eta1, botExt,
                                                  ctx.dielectricELut, ctx.dielectricEAvgLut,
                                                  ctx.sheenLtcLut, ctx.materials);
    }
    s.sampledRoughness = bs.isDelta ? 0.0f : closure_detail::LobeEffectiveRoughness(lobe);
    s.lobeFlags = lobe.flags;
    s.lobeKind = ClosureLobeKind::kLayered;
    s.lobeIdx = 0u;
    s.isDelta = bs.isDelta;
    s.isTransmission = bs.isTransmission;
    s.isDiffuse = bs.isDiffuse;
    s.valid = true;
    return s;
}

template <bool kNeedRev = true>
PBRT_HD ClosureSpectralEvalResult EvalLayeredMaterialSpectral4T(
    const GpuMaterial& topMat, const GpuMaterial* botMat, const GpuMaterialExt* botExt,
    uint32_t botId, uint16_t lobeFlags, float fallbackEta1, const Vec3f& wo, const Vec3f& wi,
    const SampledWavelengths& sw, const ClosureSpectralContext& sctx,
    uint16_t lobeMask = kLobeMaskAll) {
    ClosureSpectralEvalResult res{};
    if (lobeMask == 0u || !closure_detail::LobeMatchesMask(lobeFlags, lobeMask)) return res;
    if (!closure_detail::DirectionMatchesMask(wo, wi, lobeMask)) return res;
    if (fabsf(wo.z) <= 1e-6f || fabsf(wi.z) <= 1e-6f) return res;

    float eta1 = fmaxf(1.0f, closure_detail::ResolveIncidentEtaSpectralCtx(
                                 sctx, sctx.topMedMatId, sw.lambda[0], fmaxf(1.0f, fallbackEta1)));
    float eta2 = fmaxf(1.0f, topMat.eta);
    float4 sig4 = closure_detail::LiftSigmaASpectralCtx4(
        sctx.rgb2specLut, Max(topMat.attenuationSigma, Vec3f(0.0f)), sw);
    closure_detail::ClosureSpectralLayeredOps ops{&sctx, &topMat, botMat, botExt, &sw,
                                                  &sig4, botId,   eta1,   eta2};
    res.f4 = EvalLayeredWalkCore<closure_detail::ClosureSpectralLayeredOps,
                                 LayeredWalkMode::kFullBidirectional>(
        topMat, *botMat, eta1, eta2, kDefaultLayeredSamples, kDefaultLayeredMaxDepth, wo, wi,
        sctx.layerSeed, ops, &res.pdfFwd);
    if constexpr (kNeedRev) {
        res.pdfRev = ops.PdfLayered(wi, wo);
    }
    return res;
}

template <bool kNeedRev = true>
PBRT_HD ClosureSpectralEvalResult EvalClosureLayeredSpectral4T(const SurfaceClosure& c,
                                                               const Vec3f& wo, const Vec3f& wi,
                                                               const SampledWavelengths& sw,
                                                               const ClosureSpectralContext& sctx,
                                                               uint16_t lobeMask = kLobeMaskAll) {
    ClosureSpectralEvalResult res{};
    if (c.lobeCount == 0u || lobeMask == 0u) return res;
    const ClosureLobe& lobe = c.lobes[0];
    if (!closure_detail::LobeMatchesMask(lobe.flags, lobeMask)) return res;
    if (!closure_detail::DirectionMatchesMask(wo, wi, lobeMask)) return res;
    if (fabsf(wo.z) <= 1e-6f || fabsf(wi.z) <= 1e-6f) return res;
    GpuMaterial topMat = closure_detail::ReconstructLayeredTopMaterial(c, lobe);
    uint32_t botId = 0xFFFFFFFFu;
    GpuMaterial botFallback{};
    const GpuMaterialExt* botExt = nullptr;
    const GpuMaterial* botMat = closure_detail::ResolveSpectralLayeredBottomCtx(
        c, lobe, sctx, &botId, &botFallback, &botExt);
    float fallbackEta1 =
        (c.etaIOverride > 0.0f) ? fmaxf(1.0f, c.etaIOverride) : fmaxf(1.0f, c.mediumEta1);
    return EvalLayeredMaterialSpectral4T<kNeedRev>(topMat, botMat, botExt, botId, lobe.flags,
                                                   fallbackEta1, wo, wi, sw, sctx, lobeMask);
}

template <bool kNeedRev = true>
PBRT_HD ClosureSpectralSample SampleClosureHairSpectral4T(const SurfaceClosure& c, const Vec3f& wo,
                                                          const Vec2f& u, float uChoice,
                                                          const SampledWavelengths& sw,
                                                          const ClosureSpectralContext& sctx,
                                                          uint16_t lobeMask = kLobeMaskAll) {
    ClosureSpectralSample out{};
    if (c.lobeCount == 0u || lobeMask == 0u) return out;
    const ClosureLobe& lobe = c.lobes[0];
    if (!closure_detail::LobeMatchesMask(lobe.flags, lobeMask)) return out;
    GpuMaterial hMat{};
    GpuMaterialExt hExt{};
    closure_detail::ReconstructHairMaterial(c, lobe, &hMat, &hExt);
    BSDFSample bs = SampleHairBSDF(hMat, wo, u, uChoice, c.hairH, &hExt);
    if (!bs.valid || !closure_detail::DirectionMatchesMask(wo, bs.wiLocal, lobeMask)) {
        return out;
    }
    ClosureSpectralEvalResult ev =
        closure_detail::EvalClosureHairSpectral4T<kNeedRev>(c, wo, bs.wiLocal, sw, sctx, lobeMask);
    if (ev.pdfFwd <= 1e-6f) return out;
    float fac = fabsf(bs.wiLocal.z) / fmaxf(1e-7f, ev.pdfFwd);
    out.w4 = closure_detail::ScaleF4(ev.f4, fac);
    if (sw.secondaryTerminated) out.w4 = closure_detail::TermSec4(out.w4);
    out.sample.wiLocal = bs.wiLocal;
    out.sample.f = Vec3f(ev.f4.x, ev.f4.y, ev.f4.z);
    out.sample.pdfFwd = ev.pdfFwd;
    out.sample.pdfRev = ev.pdfRev;
    out.sample.sampledRoughness = closure_detail::LobeEffectiveRoughness(lobe);
    out.sample.lobeFlags = lobe.flags;
    out.sample.lobeKind = ClosureLobeKind::kHair;
    out.sample.lobeIdx = 0u;
    out.sample.isDelta = false;
    out.sample.isTransmission = !SameHemisphere(wo, bs.wiLocal);
    out.sample.isDiffuse = false;
    out.sample.valid = closure_detail::IsFiniteF4(out.w4);
    return out;
}

template <bool kNeedRev = true>
PBRT_HD ClosureSpectralSample SampleLayeredMaterialSpectral4T(
    const GpuMaterial& topMat, const GpuMaterial* botMat, const GpuMaterialExt* botExt,
    uint32_t botId, uint16_t lobeFlags, float lobeEffRough, float fallbackEta1, const Vec3f& wo,
    const Vec2f& u, float uChoice, const SampledWavelengths& sw, const ClosureSpectralContext& sctx,
    uint16_t lobeMask = kLobeMaskAll) {
    ClosureSpectralSample out{};
    if (lobeMask == 0u || fabsf(wo.z) <= 1e-6f ||
        !closure_detail::LobeMatchesMask(lobeFlags, lobeMask)) {
        return out;
    }
    float eta1 = fmaxf(1.0f, closure_detail::ResolveIncidentEtaSpectralCtx(
                                 sctx, sctx.topMedMatId, sw.lambda[0], fmaxf(1.0f, fallbackEta1)));
    float eta2 = fmaxf(1.0f, topMat.eta);
    float4 sig4 = closure_detail::LiftSigmaASpectralCtx4(
        sctx.rgb2specLut, Max(topMat.attenuationSigma, Vec3f(0.0f)), sw);
    closure_detail::ClosureSpectralLayeredOps ops{&sctx, &topMat, botMat, botExt, &sw,
                                                  &sig4, botId,   eta1,   eta2};
    closure_detail::ClosureSpecLayeredSample ls = SampleLayeredWalkCore(
        topMat, *botMat, eta1, eta2, kDefaultLayeredMaxDepth, wo, u, uChoice, sctx.layerSeed, ops);
    if (!ls.bs.valid || !closure_detail::DirectionMatchesMask(wo, ls.bs.wiLocal, lobeMask)) {
        return out;
    }
    out.w4 = ls.w4;
    out.sample.wiLocal = ls.bs.wiLocal;
    out.sample.f = ls.bs.f;
    out.sample.pdfFwd = ls.bs.pdf;
    if constexpr (kNeedRev) {
        out.sample.pdfRev = ls.bs.isDelta ? ls.bs.pdf : ops.PdfLayered(ls.bs.wiLocal, wo);
    }
    out.sample.sampledRoughness = ls.bs.isDelta ? 0.0f : lobeEffRough;
    out.sample.lobeFlags = lobeFlags;
    out.sample.lobeKind = ClosureLobeKind::kLayered;
    out.sample.lobeIdx = 0u;
    out.sample.isDelta = ls.bs.isDelta;
    out.sample.isTransmission = ls.bs.isTransmission;
    out.sample.isDiffuse = ls.bs.isDiffuse;
    out.sample.valid = closure_detail::IsFiniteF4(out.w4);
    return out;
}

template <bool kNeedRev = true>
PBRT_HD ClosureSpectralSample SampleClosureLayeredSpectral4T(const SurfaceClosure& c,
                                                             const Vec3f& wo, const Vec2f& u,
                                                             float uChoice,
                                                             const SampledWavelengths& sw,
                                                             const ClosureSpectralContext& sctx,
                                                             uint16_t lobeMask = kLobeMaskAll) {
    ClosureSpectralSample out{};
    if (c.lobeCount == 0u || lobeMask == 0u || fabsf(wo.z) <= 1e-6f) return out;
    const ClosureLobe& lobe = c.lobes[0];
    if (!closure_detail::LobeMatchesMask(lobe.flags, lobeMask)) return out;
    GpuMaterial topMat = closure_detail::ReconstructLayeredTopMaterial(c, lobe);
    uint32_t botId = 0xFFFFFFFFu;
    GpuMaterial botFallback{};
    const GpuMaterialExt* botExt = nullptr;
    const GpuMaterial* botMat = closure_detail::ResolveSpectralLayeredBottomCtx(
        c, lobe, sctx, &botId, &botFallback, &botExt);
    float fallbackEta1 =
        (c.etaIOverride > 0.0f) ? fmaxf(1.0f, c.etaIOverride) : fmaxf(1.0f, c.mediumEta1);
    return SampleLayeredMaterialSpectral4T<kNeedRev>(
        topMat, botMat, botExt, botId, lobe.flags, closure_detail::LobeEffectiveRoughness(lobe),
        fallbackEta1, wo, u, uChoice, sw, sctx, lobeMask);
}

PBRT_HD ClosureSample SampleClosure(const SurfaceClosure& c, const Vec3f& wo, const Vec2f& u,
                                    float uChoice,
                                    const ClosureEvalContext& ctx = ClosureEvalContext{},
                                    uint16_t lobeMask = kLobeMaskAll) {
    ClosureSample s{};
    if (c.lobeCount == 0u || lobeMask == 0u) return s;

    if (c.tier == ClosureTier::kSpecial) {
        if (c.lobeCount != 1u) return s;
        const ClosureLobe& lobe = c.lobes[0];
        if (!closure_detail::LobeMatchesMask(lobe.flags, lobeMask)) return s;
        auto kind = static_cast<ClosureLobeKind>(lobe.kind);
        if (kind == ClosureLobeKind::kHair) {
            return SampleClosureHairRgbT<true>(c, wo, u, uChoice, lobeMask);
        }
        if (kind == ClosureLobeKind::kLayered) {
            return SampleClosureLayeredRgbT<true>(c, wo, u, uChoice, ctx, lobeMask);
        }
        if (kind == ClosureLobeKind::kSubsurface) {
            if (wo.z <= 1e-6f) return s;
            Vec3f wi = SampleCosineHemisphere(u);
            if (wi.z <= 1e-6f || !closure_detail::DirectionMatchesMask(wo, wi, lobeMask)) {
                return s;
            }
            ClosureEvalResult ev = EvalClosure(c, wo, wi, ctx, lobeMask);
            s.wiLocal = wi;
            s.f = ev.f;
            s.pdfFwd = ev.pdfFwd;
            s.pdfRev = ev.pdfRev;
            s.sampledRoughness = closure_detail::LobeEffectiveRoughness(lobe);
            s.lobeFlags = lobe.flags;
            s.lobeKind = kind;
            s.lobeIdx = 0u;
            s.isDelta = false;
            s.isTransmission = false;
            s.isDiffuse = (lobe.flags & kLobeFlagDiffuse) != 0u;
            s.valid = (s.pdfFwd > 1e-6f && IsFinite(s.f));
            return s;
        }
        return s;
    }

    return SampleClosureStandard(c, wo, u, uChoice, ctx, lobeMask);
}

PBRT_HD ClosureSpectralEvalResult EvalClosureSpectral4(const SurfaceClosure& c, const Vec3f& wo,
                                                       const Vec3f& wi,
                                                       const SampledWavelengths& sw,
                                                       const ClosureSpectralContext& sctx,
                                                       uint16_t lobeMask) {
    ClosureSpectralEvalResult res{};
    if (c.lobeCount == 0u || lobeMask == 0u) return res;

    if (c.tier == ClosureTier::kSpecial) {
        if (c.lobeCount == 1u &&
            static_cast<ClosureLobeKind>(c.lobes[0].kind) == ClosureLobeKind::kLayered) {
            return EvalClosureLayeredSpectral4T<true>(c, wo, wi, sw, sctx, lobeMask);
        }
        return closure_detail::EvalNonLayeredClosureSpectral4(c, wo, wi, sw, sctx, lobeMask);
    }

    return EvalClosureStandardSpectral4(c, wo, wi, sw, sctx, lobeMask);
}

PBRT_HD ClosureSpectralSample SampleClosureSpectral4(const SurfaceClosure& c, const Vec3f& wo,
                                                     const Vec2f& u, float uChoice,
                                                     const SampledWavelengths& sw,
                                                     const ClosureSpectralContext& sctx,
                                                     uint16_t lobeMask) {
    ClosureSpectralSample out{};
    if (c.lobeCount == 0u || lobeMask == 0u) return out;

    if (c.tier == ClosureTier::kSpecial) {
        if (c.lobeCount != 1u) return out;
        const ClosureLobe& lobe = c.lobes[0];
        if (!closure_detail::LobeMatchesMask(lobe.flags, lobeMask)) return out;
        auto kind = static_cast<ClosureLobeKind>(lobe.kind);
        if (kind == ClosureLobeKind::kHair) {
            return SampleClosureHairSpectral4T<true>(c, wo, u, uChoice, sw, sctx, lobeMask);
        }
        if (kind == ClosureLobeKind::kLayered) {
            return SampleClosureLayeredSpectral4T<true>(c, wo, u, uChoice, sw, sctx, lobeMask);
        }
        if (kind == ClosureLobeKind::kSubsurface) {
            if (wo.z <= 1e-6f) return out;
            Vec3f wi = SampleCosineHemisphere(u);
            if (wi.z <= 1e-6f || !closure_detail::DirectionMatchesMask(wo, wi, lobeMask)) {
                return out;
            }
            ClosureSpectralEvalResult ev =
                closure_detail::EvalNonLayeredClosureSpectral4(c, wo, wi, sw, sctx, lobeMask);
            if (ev.pdfFwd <= 1e-6f) return out;
            float fac = fabsf(wi.z) / fmaxf(1e-7f, ev.pdfFwd);
            float4 w4 = closure_detail::ScaleF4(ev.f4, fac);
            if (sw.secondaryTerminated) w4 = closure_detail::TermSec4(w4);
            out.w4 = w4;
            out.sample.wiLocal = wi;
            out.sample.f = Vec3f(ev.f4.x, ev.f4.y, ev.f4.z);
            out.sample.pdfFwd = ev.pdfFwd;
            out.sample.pdfRev = ev.pdfRev;
            out.sample.sampledRoughness = closure_detail::LobeEffectiveRoughness(lobe);
            out.sample.lobeFlags = lobe.flags;
            out.sample.lobeKind = kind;
            out.sample.lobeIdx = 0u;
            out.sample.isDelta = false;
            out.sample.isTransmission = false;
            out.sample.isDiffuse = (lobe.flags & kLobeFlagDiffuse) != 0u;
            out.sample.valid = closure_detail::IsFiniteF4(out.w4);
            return out;
        }
        return out;
    }

    return SampleClosureStandardSpectral4(c, wo, u, uChoice, sw, sctx, lobeMask);
}

PBRT_HD bool ClosureSampleIsDiffuseDominant(const SurfaceClosure& c, const Vec3f& wo,
                                            const Vec3f& wi,
                                            const ClosureEvalContext& ctx = ClosureEvalContext{}) {
    if (!ClosureHasDiffuse(c)) return false;
    bool hasAnyGloss = ClosureHasFlag(c, kClosureFlagHasGlossy) ||
                       ClosureHasFlag(c, kClosureFlagHasCoat) ||
                       ClosureHasFlag(c, kClosureFlagHasSheen);
    if (!hasAnyGloss) {
        if (wo.z <= 1e-6f) return false;
        if (wi.z > 1e-6f) return true;
        return ClosureHasFlag(c, kClosureFlagHasTransmission) && wi.z < -1e-6f;
    }
    Vec3f fDiff = EvalClosureStandard(c, wo, wi, ctx, kLobeMaskDiffuse).f;
    Vec3f fGloss = EvalClosureStandard(c, wo, wi, ctx, kLobeMaskGlossy).f;
    float diffLum = Luminance(fDiff);
    float glossLum = Luminance(fGloss);
    return (diffLum > 0.0f && diffLum >= glossLum);
}

PBRT_HD uint8_t ClosureFindGlassLobe(const SurfaceClosure& c) {
    for (uint8_t i = 0u; i < c.lobeCount && i < kMaxClosureLobes; ++i) {
        const ClosureLobe& l = c.lobes[i];
        auto kind = static_cast<ClosureLobeKind>(l.kind);
        if ((kind == ClosureLobeKind::kDeltaGlass || kind == ClosureLobeKind::kMicrofacetGlass) &&
            (l.weight > 0.0f || l.sampleWeight > 0.0f)) {
            return i;
        }
    }
    return 0xFFu;
}

PBRT_HD bool ClosureHasDielectricTransmission(const SurfaceClosure& c) {
    return ClosureFindGlassLobe(c) != 0xFFu;
}

PBRT_HD bool ClosureIsAnisotropic(const SurfaceClosure& c) {
    if (ClosureHasFlag(c, kClosureFlagHair)) return true;
    for (uint8_t i = 0u; i < c.lobeCount && i < kMaxClosureLobes; ++i) {
        const ClosureLobe& l = c.lobes[i];
        auto kind = static_cast<ClosureLobeKind>(l.kind);
        if (kind == ClosureLobeKind::kNone || kind == ClosureLobeKind::kDiffuseEon ||
            kind == ClosureLobeKind::kDiffuseTransmission ||
            kind == ClosureLobeKind::kSubstrateDiffuse || kind == ClosureLobeKind::kDeltaReflect ||
            kind == ClosureLobeKind::kDeltaGlass || kind == ClosureLobeKind::kInterface ||
            kind == ClosureLobeKind::kSheenLtc) {
            continue;
        }
        if (kind == ClosureLobeKind::kHair) return true;
        if (fabsf(l.roughnessU - l.roughnessV) > 1e-4f) return true;
    }
    return false;
}

PBRT_HD_NOINLINE uint8_t ClosureNeeVisMaskFromFlags(uint32_t cFlags) {
    if ((cFlags & kClosureFlagSubsurface) != 0u) {
        return static_cast<uint8_t>(kVisGlossy | kVisSss);
    }
    uint8_t mask = 0u;
    if ((cFlags & kClosureFlagHasDiffuse) != 0u) {
        mask |= kVisDiffuse;
    }
    if ((cFlags & (kClosureFlagHasGlossy | kClosureFlagHasCoat | kClosureFlagHasSheen)) != 0u) {
        mask |= kVisGlossy;
    }
    if ((cFlags & kClosureFlagHasTransmission) != 0u) {
        mask |= kVisTransmission;
    }
    if ((cFlags & kClosureFlagLayered) != 0u && (cFlags & kClosureFlagHasTransmission) == 0u) {
        mask |= kVisDiffuse;
    }
    return (mask != 0u) ? mask : kVisAll;
}

PBRT_HD uint8_t ClosureNeeVisMask(const SurfaceClosure& c) {
    return ClosureNeeVisMaskFromFlags(c.flags);
}

PBRT_HD_NOINLINE uint8_t
ClassifyClosureNeeLpeSymbol(const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi,
                            const ClosureEvalContext& ctx = ClosureEvalContext{}) {
    if (ClosureHasFlag(c, kClosureFlagSubsurface)) {
        return kLpeReflectGlossy;
    }
    if (wi.z * wo.z < 0.0f) {
        bool hasDiffTrans = false;
        bool hasGlossTrans = false;
        for (uint8_t i = 0u; i < c.lobeCount && i < kMaxClosureLobes; ++i) {
            const ClosureLobe& l = c.lobes[i];
            if (static_cast<ClosureLobeKind>(l.kind) == ClosureLobeKind::kNone) continue;
            if (l.weight <= 0.0f || (l.flags & kLobeFlagTransmission) == 0u) continue;
            if ((l.flags & kLobeFlagDiffuse) != 0u) {
                hasDiffTrans = true;
            } else if ((l.flags & (kLobeFlagGlossy | kLobeFlagCoat | kLobeFlagSheen)) != 0u) {
                hasGlossTrans = true;
            }
        }
        if (hasDiffTrans && !hasGlossTrans) return kLpeTransmitDiffuse;
        if (!hasDiffTrans) return kLpeTransmitGlossy;
        float diffLum = Luminance(
            EvalClosureStandard(c, wo, wi, ctx, kLobeMaskDiffuse | kLobeMaskTransmission).f);
        float glossLum = Luminance(
            EvalClosureStandard(c, wo, wi, ctx, kLobeMaskGlossy | kLobeMaskTransmission).f);
        return (diffLum > 0.0f && diffLum >= glossLum) ? kLpeTransmitDiffuse : kLpeTransmitGlossy;
    }
    return ClosureSampleIsDiffuseDominant(c, wo, wi, ctx) ? kLpeReflectDiffuse : kLpeReflectGlossy;
}

PBRT_HD bool ClosureIsSmsSpecularLobe(const SurfaceClosure& c, const ClosureSample& cs) {
    if (!cs.isDelta) return false;
    if (cs.lobeKind == ClosureLobeKind::kDeltaGlass) {
        return true;
    }
    if (cs.lobeKind == ClosureLobeKind::kDeltaReflect && cs.lobeIdx < c.lobeCount &&
        cs.lobeIdx < kMaxClosureLobes) {
        return static_cast<LobeFresnelKind>(c.lobes[cs.lobeIdx].fresnelKind) ==
               LobeFresnelKind::kPerfect;
    }
    return false;
}

struct RestirClosureClassification {
    float effRoughness = 1.0f;
    float metallic = 0.0f;
    bool eligibleDi = false;
    bool eligibleGi = false;
    bool skipAsGiSecondary = false;
    bool isAnisotropic = false;
    bool isFastDiffuse = false;
};

PBRT_HD RestirClosureClassification ClassifyClosureForRestir(const SurfaceClosure& c) {
    RestirClosureClassification out{};
    out.metallic = Clamp(c.aovMetallic, 0.0f, 1.0f);
    out.isAnisotropic = ClosureIsAnisotropic(c);
    if (c.lobeCount == 0u) {
        out.skipAsGiSecondary = true;
        return out;
    }

    bool skipSecondary =
        ClosureHasFlag(c, kClosureFlagInterface | kClosureFlagHoldout | kClosureFlagHasDelta) ||
        (c.coatWeight > 0.1f);
    bool hasMicrofacet = false;
    float minRoughBoth = 1.0f;
    float maxRoughEither = 0.0f;

    for (uint8_t j = 0u; j < c.lobeCount && j < kMaxClosureLobes; ++j) {
        const ClosureLobe& l = c.lobes[j];
        auto kind = static_cast<ClosureLobeKind>(l.kind);
        if (kind == ClosureLobeKind::kNone || (l.weight <= 0.0f && l.sampleWeight <= 0.0f)) {
            continue;
        }
        if (kind == ClosureLobeKind::kMicrofacetGlass) {
            if (l.roughnessU < 0.05f && l.roughnessV < 0.05f) {
                skipSecondary = true;
            }
        } else if (kind == ClosureLobeKind::kMicrofacetReflect) {
            if (l.roughnessU < 0.20f || l.roughnessV < 0.20f) {
                skipSecondary = true;
            }
            float rMin = fminf(l.roughnessU, l.roughnessV);
            float rMax = fmaxf(l.roughnessU, l.roughnessV);
            minRoughBoth = hasMicrofacet ? fminf(minRoughBoth, rMin) : rMin;
            maxRoughEither = hasMicrofacet ? fmaxf(maxRoughEither, rMax) : rMax;
            hasMicrofacet = true;
        }
    }
    out.skipAsGiSecondary = skipSecondary;

    if (c.tier != ClosureTier::kStandard ||
        ClosureHasFlag(c, kClosureFlagHasTransmission | kClosureFlagHasDelta |
                              kClosureFlagInterface | kClosureFlagUnlit | kClosureFlagHoldout |
                              kClosureFlagShadowCatcher)) {
        return out;
    }

    bool isPureDiffuse =
        !ClosureHasFlag(c, kClosureFlagHasGlossy | kClosureFlagHasCoat | kClosureFlagHasSheen);
    if (isPureDiffuse) {
        out.eligibleDi = true;
        out.eligibleGi = true;
        out.effRoughness = 1.0f;
        out.isFastDiffuse =
            (c.lobeCount == 1u) &&
            (static_cast<ClosureLobeKind>(c.lobes[0].kind) == ClosureLobeKind::kDiffuseEon) &&
            (static_cast<LobeAttenKind>(c.lobes[0].attenKind) == LobeAttenKind::kNone);
        return out;
    }

    out.effRoughness = ClosureMinNonDeltaRoughness(c);
    if (hasMicrofacet) {
        out.eligibleDi = (minRoughBoth >= 0.22f && c.coatWeight <= 0.1f);
        out.eligibleGi = (maxRoughEither >= 0.10f);
    } else {
        out.eligibleDi = (c.coatWeight <= 0.1f);
        out.eligibleGi = true;
    }
    return out;
}

} // namespace pbrt
