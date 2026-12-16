#pragma once

#include "materials/closure_types.cuh"

namespace pbrt {

namespace closure_detail {

PBRT_HD void ReconstructHairMaterial(const SurfaceClosure& c, const ClosureLobe& lobe,
                                     GpuMaterial* outMat, GpuMaterialExt* outExt) {
    *outMat = MakeBaseMaterial(MaterialType::kHair);
    outMat->hairLongRough = lobe.roughnessU;
    outMat->hairAziRough = lobe.roughnessV;
    outMat->eta = lobe.eta;
    outMat->flags |= kMatFlagHasExt;
    InitDefaultMaterialExt(outExt);
    outExt->hairColorMode = 1u;
    outExt->hairSigmaA = Max(lobe.colorA, Vec3f(0.0f));
    outExt->hairCuticleAngle = lobe.param0;
    outExt->hairMedullaWeight = lobe.param1;
    outExt->hairMedullaRadius = lobe.param2;
    outExt->hairDualScatter = c.hairDualScatter;
}

PBRT_HD GpuMaterial ReconstructLayeredTopMaterial(const SurfaceClosure& c,
                                                  const ClosureLobe& lobe) {
    GpuMaterial topMat = MakeBaseMaterial(MaterialType::kLayered);
    topMat.albedo = lobe.colorA;
    topMat.eta = lobe.eta;
    topMat.roughness = lobe.roughnessU;
    topMat.roughnessV = lobe.roughnessV;
    topMat.layerBottomMatId = c.specialSubMatId;
    topMat.layerThickness = lobe.param0;
    topMat.attenuationSigma = lobe.colorB;
    topMat.iridescence = c.iridescence;
    topMat.iridescenceIor = c.iridescenceIor;
    topMat.iridescenceThicknessNm = c.iridescenceThicknessNm;
    return topMat;
}

PBRT_HD const GpuMaterial* ResolveLayeredBottomRgb(const SurfaceClosure& c, const ClosureLobe& lobe,
                                                   const ClosureEvalContext& ctx,
                                                   GpuMaterial* fallbackStorage,
                                                   const GpuMaterialExt** outBotExt) {
    *outBotExt = nullptr;
    if (ctx.layeredBotMat != nullptr) {
        *outBotExt = ctx.layeredBotExt;
        if (*outBotExt == nullptr && c.specialSubMatId != kAirMatSentinel) {
            *outBotExt = LookupMaterialExtSafe(ctx.materials, ctx.materialExt, ctx.materialCount,
                                               c.specialSubMatId);
        }
        return ctx.layeredBotMat;
    }
    const GpuMaterial* botPtr =
        LookupMaterialSafe(ctx.materials, ctx.materialCount, c.specialSubMatId);
    if (botPtr != nullptr) {
        *outBotExt = LookupMaterialExtSafe(ctx.materials, ctx.materialExt, ctx.materialCount,
                                           c.specialSubMatId);
        return botPtr;
    }
    *fallbackStorage = MakeMatteMaterial(lobe.colorA);
    return fallbackStorage;
}

PBRT_HD float ComputeSheenAttenScalar(const SurfaceClosure& c, const float* sheenLtcLut, float cosO,
                                      float cosI) {
    if ((c.flags & kClosureFlagHasSheen) == 0u && Luminance(c.sheenColor) <= 1e-4f) {
        return 1.0f;
    }
    float shAtten =
        1.0f - MaxComponent(c.sheenColor) *
                   fmaxf(SheenDirectionalAlbedoLtc(sheenLtcLut, cosO, c.sheenRoughness),
                         SheenDirectionalAlbedoLtc(sheenLtcLut, cosI, c.sheenRoughness));
    return Clamp(shAtten, 0.0f, 1.0f);
}

template <typename Policy>
PBRT_HD_NOINLINE typename Policy::Color ComputeCoatModT(const SurfaceClosure& c, float cosO,
                                                        float cosI, const Policy& policy) {
    using ColorT = typename Policy::Color;
    using CT = BsdfColorTraits<ColorT>;
    float cc = Clamp(c.coatWeight, 0.0f, 1.0f);
    if (cc <= 1e-4f) return CT::One();
    float coatIor = fmaxf(1.01f, c.coatIor);
    float f0Coat = DielectricF0(coatIor);
    float coatAttenO = cc * (f0Coat + (1.0f - f0Coat) * SchlickPow5(cosO));
    float coatAttenI = cc * (f0Coat + (1.0f - f0Coat) * SchlickPow5(cosI));
    float baseAtten = 1.0f - fmaxf(coatAttenO, coatAttenI);
    ColorT coatMod = CT::Splat(baseAtten);
    Vec3f cCol = Lerp(cc, Vec3f(1.0f), ClampVec(c.coatColor, 0.0f, 1.0f));
    if (fabsf(cCol.x - 1.0f) > 1e-6f || fabsf(cCol.y - 1.0f) > 1e-6f ||
        fabsf(cCol.z - 1.0f) > 1e-6f) {
        coatMod = CT::Mul(coatMod, policy.CoatColor(cCol));
    }
    float coatDarken = Clamp(c.coatDarkening, 0.0f, 1.0f);
    if (coatDarken > 0.0f) {
        float fAvgCoat = f0Coat + (1.0f - f0Coat) * (1.0f / 21.0f);
        float kr = Clamp(1.0f - (1.0f - fAvgCoat) / (coatIor * coatIor), 0.0f, 0.95f);
        float baseAlb = Clamp(c.coatBaseAlbLum, 0.0f, 1.0f);
        float darkenS = baseAlb / fmaxf(1e-4f, 1.0f - kr * (1.0f - baseAlb));
        coatMod = CT::Scale(coatMod, Lerp(cc * coatDarken, 1.0f, Clamp(darkenS, 0.0f, 1.0f)));
    }
    return coatMod;
}

template <typename ColorT>
PBRT_HD ColorT ApplyLobeCoatAndSheenT(const ClosureLobe& lobe, const ColorT& fIn, float sheenAtten,
                                      const ColorT& coatMod) {
    using CT = BsdfColorTraits<ColorT>;
    ColorT fOut = fIn;
    if ((lobe.flags & kLobeFlagUnderSheen) != 0u) {
        fOut = CT::Scale(fOut, sheenAtten);
    }
    if ((lobe.flags & kLobeFlagUnderCoat) != 0u) {
        fOut = CT::Mul(fOut, coatMod);
    }
    return fOut;
}

template <bool kUseIdxMask = false>
PBRT_HD float ActiveWeightSumForWo(const SurfaceClosure& c, const Vec3f& wo, uint16_t lobeMask,
                                   uint32_t* outActiveCount = nullptr,
                                   uint8_t lobeIdxMask = 0xFFu) {
    float sum = 0.0f;
    uint32_t count = 0u;
    for (uint8_t i = 0u; i < c.lobeCount && i < kMaxClosureLobes; ++i) {
        if constexpr (kUseIdxMask) {
            if ((lobeIdxMask & static_cast<uint8_t>(1u << i)) == 0u) continue;
        }
        const ClosureLobe& lobe = c.lobes[i];
        if (!LobeMatchesMask(lobe.flags, lobeMask)) continue;
        if (!LobeActiveForWo(lobe, wo)) continue;
        sum += fmaxf(0.0f, lobe.sampleWeight);
        ++count;
    }
    if (outActiveCount != nullptr) *outActiveCount = count;
    return sum;
}

PBRT_HD float NormalizedLobeProb(const ClosureLobe& lobe, float activeSum, uint32_t activeCount) {
    if (activeSum > 1e-8f) {
        return fmaxf(0.0f, lobe.sampleWeight) / activeSum;
    }
    return (activeCount > 0u) ? (1.0f / static_cast<float>(activeCount)) : 0.0f;
}

template <typename Policy>
PBRT_HD_NOINLINE typename Policy::Color
EvalDiffuseEonLobeT(const SurfaceClosure& c, const ClosureLobe& lobe, const Vec3f& wo,
                    const Vec3f& wi, const Policy& policy, float* pdfFwdOut, float* pdfRevOut) {
    using ColorT = typename Policy::Color;
    using CT = BsdfColorTraits<ColorT>;
    *pdfFwdOut = 0.0f;
    *pdfRevOut = 0.0f;
    if (wo.z <= 1e-6f || wi.z <= 1e-6f) return CT::Zero();

    float cosO = wo.z;
    float cosI = wi.z;
    *pdfFwdOut = CosineHemispherePdf(cosI);
    *pdfRevOut = CosineHemispherePdf(cosO);

    if (lobe.weight <= 0.0f) return CT::Zero();

    ColorT alb = policy.LobeColorA(lobe);
    ColorT diff = EvalEonDiffuseT<ColorT>(alb, lobe.roughnessU, wo, wi);

    auto attenKind = static_cast<LobeAttenKind>(lobe.attenKind);
    if (attenKind == LobeAttenKind::kDielectricPlastic) {
        float etaI = fmaxf(1e-4f, policy.Eta1());
        float rMean = 0.5f * (lobe.roughnessU + lobe.roughnessV);
        float f0 = DielectricF0(lobe.eta, etaI);
        float fAvg = f0 + (1.0f - f0) * (1.0f / 21.0f);
        ColorT fMacroO = CT::Splat(FresnelDielectric(cosO, etaI, lobe.eta));
        ColorT fMacroI = CT::Splat(FresnelDielectric(cosI, etaI, lobe.eta));
        if ((lobe.flags & kLobeFlagIridescent) != 0u && c.iridescence > 1e-4f) {
            Vec3f wh = wo + wi;
            float whLen2 = LengthSquared(wh);
            if (whLen2 > 1e-12f) {
                wh = wh / sqrtf(whLen2);
                float woDotWh = Dot(wo, wh);
                float irid = Clamp(c.iridescence, 0.0f, 1.0f);
                ColorT Fbase = CT::Splat(FresnelDielectric(woDotWh, etaI, lobe.eta));
                ColorT F = CT::LerpVal(irid, Fbase, policy.DielectricThinFilm(woDotWh, lobe.eta));
                fMacroO = CT::MaxVal(fMacroO, F);
                fMacroI = CT::MaxVal(fMacroI, F);
            }
        }
        ColorT specCol = policy.LobeColorB(lobe);
        ColorT kD = ComputeReciprocalDiffAttenT<ColorT>(
            cosO, cosI, rMean, CT::Mul(specCol, fMacroO), CT::Mul(specCol, fMacroI),
            CT::Scale(specCol, fAvg));
        diff = CT::Mul(diff, kD);
    } else if (attenKind == LobeAttenKind::kPrincipledDiel) {
        float etaI = fmaxf(1e-4f, policy.Eta1());
        float rMean = 0.5f * (lobe.roughnessU + lobe.roughnessV);
        float f0Base = DielectricF0(lobe.eta, etaI);
        float m = Clamp(lobe.param0, 0.0f, 1.0f);
        float specFac = Clamp(lobe.param1, 0.0f, 1.0f);
        float tintFac = Clamp(lobe.param2, 0.0f, 1.0f);
        ColorT specCol = policy.LobeColorB(lobe);
        ColorT dielectricF0 = CT::Scale(CT::MinVal(CT::Scale(specCol, f0Base), CT::One()), specFac);
        ColorT specDiff = CT::Sub(CT::Splat(specFac), dielectricF0);
        ColorT fAvgDiel = CT::Add(dielectricF0, CT::Scale(specDiff, 1.0f / 21.0f));
        ColorT fMacroO = CT::Add(dielectricF0, CT::Scale(specDiff, SchlickPow5(cosO)));
        ColorT fMacroI = CT::Add(dielectricF0, CT::Scale(specDiff, SchlickPow5(cosI)));
        if ((lobe.flags & kLobeFlagIridescent) != 0u && c.iridescence > 1e-4f) {
            Vec3f wh = wo + wi;
            float whLen2 = LengthSquared(wh);
            if (whLen2 > 1e-12f) {
                wh = wh / sqrtf(whLen2);
                float woDotWh = Dot(wo, wh);
                float irid = Clamp(c.iridescence, 0.0f, 1.0f);
                ColorT F_diel = CT::Add(dielectricF0, CT::Scale(specDiff, SchlickPow5(woDotWh)));
                ColorT F_met = FresnelF82T<ColorT>(
                    woDotWh, alb,
                    CT::LerpVal(tintFac, CT::One(), CT::ClampVal(specCol, 0.0f, 1.0f)));
                ColorT F = CT::LerpVal(m, F_diel, F_met);
                ColorT fIrid = policy.PrincipledThinFilm(woDotWh, lobe.eta, m, alb);
                F = CT::LerpVal(irid, F, fIrid);
                fMacroO = CT::MaxVal(fMacroO, F);
                fMacroI = CT::MaxVal(fMacroI, F);
            }
        }
        ColorT kD =
            ComputeReciprocalDiffAttenT<ColorT>(cosO, cosI, rMean, fMacroO, fMacroI, fAvgDiel);
        diff = CT::Mul(diff, kD);
    }

    return CT::Scale(diff, lobe.weight);
}

template <typename Policy>
PBRT_HD typename Policy::Color EvalDiffuseTransLobeT(const ClosureLobe& lobe, const Vec3f& wo,
                                                     const Vec3f& wi, const Policy& policy,
                                                     float* pdfFwdOut, float* pdfRevOut) {
    using ColorT = typename Policy::Color;
    using CT = BsdfColorTraits<ColorT>;
    *pdfFwdOut = 0.0f;
    *pdfRevOut = 0.0f;
    if (wo.z <= 1e-6f || wi.z >= -1e-6f) return CT::Zero();

    float cosO = wo.z;
    float absCosI = -wi.z;
    *pdfFwdOut = CosineHemispherePdf(absCosI);
    *pdfRevOut = CosineHemispherePdf(cosO);

    if (lobe.weight <= 0.0f) return CT::Zero();

    Vec3f wiMir(wi.x, wi.y, absCosI);
    ColorT col = policy.LobeColorA(lobe);
    ColorT diff = EvalEonDiffuseT<ColorT>(col, lobe.roughnessU, wo, wiMir);

    auto attenKind = static_cast<LobeAttenKind>(lobe.attenKind);
    if (attenKind == LobeAttenKind::kDielectricPlastic) {
        float etaI = fmaxf(1e-4f, policy.Eta1());
        float rMean = 0.5f * (lobe.roughnessU + lobe.roughnessV);
        float f0 = DielectricF0(lobe.eta, etaI);
        float fAvg = f0 + (1.0f - f0) * (1.0f / 21.0f);
        ColorT specCol = policy.LobeColorB(lobe);
        ColorT kDT = ComputeReciprocalDiffAttenT<ColorT>(
            cosO, absCosI, rMean, CT::Scale(specCol, FresnelDielectric(cosO, etaI, lobe.eta)),
            CT::Scale(specCol, FresnelDielectric(absCosI, etaI, lobe.eta)),
            CT::Scale(specCol, fAvg));
        diff = CT::Mul(diff, kDT);
    } else if (attenKind == LobeAttenKind::kPrincipledDiel) {
        float etaI = fmaxf(1e-4f, policy.Eta1());
        float rMean = 0.5f * (lobe.roughnessU + lobe.roughnessV);
        float f0Base = DielectricF0(lobe.eta, etaI);
        float specFac = Clamp(lobe.param1, 0.0f, 1.0f);
        ColorT specCol = policy.LobeColorB(lobe);
        ColorT dielF0 = CT::Scale(CT::MinVal(CT::Scale(specCol, f0Base), CT::One()), specFac);
        ColorT specDiff = CT::Sub(CT::Splat(specFac), dielF0);
        ColorT fAvg = CT::Add(dielF0, CT::Scale(specDiff, 1.0f / 21.0f));
        ColorT fMO = CT::Add(dielF0, CT::Scale(specDiff, SchlickPow5(cosO)));
        ColorT fMI = CT::Add(dielF0, CT::Scale(specDiff, SchlickPow5(absCosI)));
        ColorT kDT = ComputeReciprocalDiffAttenT<ColorT>(cosO, absCosI, rMean, fMO, fMI, fAvg);
        diff = CT::Mul(diff, kDT);
    }

    return CT::Scale(diff, lobe.weight);
}

template <typename Policy>
PBRT_HD typename Policy::Color EvalSubstrateDiffuseLobeT(const ClosureLobe& lobe, const Vec3f& wo,
                                                         const Vec3f& wi, const Policy& policy,
                                                         float* pdfFwdOut, float* pdfRevOut) {
    using ColorT = typename Policy::Color;
    using CT = BsdfColorTraits<ColorT>;
    *pdfFwdOut = 0.0f;
    *pdfRevOut = 0.0f;
    if (wo.z <= 1e-6f || wi.z <= 1e-6f) return CT::Zero();

    *pdfFwdOut = CosineHemispherePdf(wi.z);
    *pdfRevOut = CosineHemispherePdf(wo.z);
    if (lobe.weight <= 0.0f) return CT::Zero();

    ColorT alb = policy.LobeColorA(lobe);
    ColorT specCol = policy.LobeColorB(lobe);
    float diffG = (28.0f / (23.0f * kPi)) * (1.0f - SchlickPow5(0.5f * wi.z)) *
                  (1.0f - SchlickPow5(0.5f * wo.z));
    ColorT oneMinusSpec = CT::Sub(CT::One(), specCol);
    return CT::Scale(CT::Scale(CT::Mul(alb, oneMinusSpec), diffG), lobe.weight);
}

template <typename Policy>
PBRT_HD_NOINLINE typename Policy::Color
EvalPrincipledF82MicrofacetT(const SurfaceClosure& c, const ClosureLobe& lobe, const Policy& policy,
                             float etaI, float woDotWh, float cosO, float cosI, float specGeom,
                             float rMean) {
    using ColorT = typename Policy::Color;
    using CT = BsdfColorTraits<ColorT>;
    ColorT alb = policy.LobeColorA(lobe);
    ColorT specCol = policy.LobeColorB(lobe);
    float m = Clamp(lobe.param0, 0.0f, 1.0f);
    float specFac = Clamp(lobe.param1, 0.0f, 1.0f);
    float tintFac = Clamp(lobe.param2, 0.0f, 1.0f);
    float f0Base = DielectricF0(lobe.eta, etaI);
    float schWh = SchlickPow5(woDotWh);
    bool hasIrid = ((lobe.flags & kLobeFlagIridescent) != 0u) && (c.iridescence > 1e-4f);
    float irid = hasIrid ? Clamp(c.iridescence, 0.0f, 1.0f) : 0.0f;
    ColorT fIrid = hasIrid ? policy.PrincipledThinFilm(woDotWh, lobe.eta, m, alb) : CT::Zero();

    float eO = LookupGgxE(cosO, rMean);
    float eI = LookupGgxE(cosI, rMean);
    float eAvgMs = 1.0f;
    float msGeom = 0.0f;
    if (rMean > 0.02f) {
        eAvgMs = LookupGgxEAvg(rMean);
        msGeom = (1.0f - eO) * (1.0f - eI) / (kPi * fmaxf(1e-4f, 1.0f - eAvgMs));
    }

    ColorT dielectricF0 = CT::Scale(CT::MinVal(CT::Scale(specCol, f0Base), CT::One()), specFac);
    ColorT F_diel =
        CT::Add(dielectricF0, CT::Scale(CT::Sub(CT::Splat(specFac), dielectricF0), schWh));
    ColorT F_met = FresnelF82T<ColorT>(
        woDotWh, alb, CT::LerpVal(tintFac, CT::One(), CT::ClampVal(specCol, 0.0f, 1.0f)));
    ColorT F = CT::LerpVal(m, F_diel, F_met);
    if (hasIrid) {
        F = CT::LerpVal(irid, F, fIrid);
    }
    ColorT fMs = CT::Zero();
    if (rMean > 0.02f) {
        ColorT fAvgDiel = CT::Add(
            dielectricF0, CT::Scale(CT::Sub(CT::Splat(specFac), dielectricF0), 1.0f / 21.0f));
        ColorT fAvgMet = CT::Add(alb, CT::Scale(CT::Sub(CT::One(), alb), 1.0f / 21.0f));
        fMs = CT::Scale(CT::LerpVal(m, KullaContyFmsFactorT<ColorT>(fAvgDiel, eAvgMs),
                                    KullaContyFmsFactorT<ColorT>(fAvgMet, eAvgMs)),
                        msGeom);
    }
    return CT::Scale(CT::Add(CT::Scale(F, specGeom), fMs), lobe.weight);
}

template <typename Policy>
PBRT_HD_NOINLINE typename Policy::Color
EvalMicrofacetReflectLobeT(const SurfaceClosure& c, const ClosureLobe& lobe, const Vec3f& wo,
                           const Vec3f& wi, const Policy& policy, float* pdfFwdOut,
                           float* pdfRevOut) {
    using ColorT = typename Policy::Color;
    using CT = BsdfColorTraits<ColorT>;
    *pdfFwdOut = 0.0f;
    *pdfRevOut = 0.0f;
    if (wo.z <= 1e-6f || wi.z <= 1e-6f) return CT::Zero();

    Vec3f wh = wo + wi;
    float whLen2 = LengthSquared(wh);
    if (whLen2 <= 1e-12f) return CT::Zero();
    wh = wh / sqrtf(whLen2);

    float cosO = wo.z;
    float cosI = wi.z;
    float woDotWh = Dot(wo, wh);
    if (woDotWh <= 1e-6f) return CT::Zero();

    float ax = RoughnessToAlpha(lobe.roughnessU);
    float ay = RoughnessToAlpha(lobe.roughnessV);
    float D = GGX_D(wh, ax, ay);
    float G = GGX_G(wo, wi, ax, ay);
    float specGeom = D * G / (4.0f * cosO * cosI);
    float inv4Dot = 1.0f / fmaxf(1e-6f, 4.0f * woDotWh);
    float specPdfFwd = PdfGGXVNDF(wo, wh, ax, ay) * inv4Dot;
    float specPdfRev = PdfGGXVNDF(wi, wh, ax, ay) * inv4Dot;
    float rMean = 0.5f * (lobe.roughnessU + lobe.roughnessV);
    float etaI = fmaxf(1e-4f, policy.Eta1());

    auto fKind = static_cast<LobeFresnelKind>(lobe.fresnelKind);
    if (fKind == LobeFresnelKind::kPerfect) {
        *pdfFwdOut = specPdfFwd;
        *pdfRevOut = specPdfRev;
        if (lobe.weight <= 0.0f) return CT::Zero();
        return CT::Scale(policy.LobeColorA(lobe), specGeom * lobe.weight);
    }

    if (fKind == LobeFresnelKind::kConductor) {
        float msProbFwd =
            (rMean > 0.02f) ? Clamp(1.0f - LookupGgxE(cosO, rMean), 0.0f, 0.45f) : 0.0f;
        float msProbRev =
            (rMean > 0.02f) ? Clamp(1.0f - LookupGgxE(cosI, rMean), 0.0f, 0.45f) : 0.0f;
        *pdfFwdOut = Lerp(msProbFwd, specPdfFwd, CosineHemispherePdf(cosI));
        *pdfRevOut = Lerp(msProbRev, specPdfRev, CosineHemispherePdf(cosO));
        if (lobe.weight <= 0.0f) return CT::Zero();

        ColorT etaC = policy.LobeColorA(lobe);
        ColorT kC = policy.LobeColorB(lobe);
        bool hasIrid = ((lobe.flags & kLobeFlagIridescent) != 0u) && (c.iridescence > 1e-4f);
        float irid = hasIrid ? Clamp(c.iridescence, 0.0f, 1.0f) : 0.0f;
        ColorT fIrid = hasIrid ? policy.MetalThinFilm(woDotWh, etaC, kC) : CT::Zero();
        ColorT fIridAvg = hasIrid ? policy.MetalThinFilm(0.667f, etaC, kC) : CT::Zero();
        ColorT res = CT::Zero();
        if constexpr (std::is_same_v<ColorT, float4>) {
            Vec3f out012 = EvalConductorLanesCore<Vec3f>(
                Vec3f(etaC.x, etaC.y, etaC.z), Vec3f(kC.x, kC.y, kC.z),
                Vec3f(fIrid.x, fIrid.y, fIrid.z), Vec3f(fIridAvg.x, fIridAvg.y, fIridAvg.z),
                hasIrid, irid, etaI, woDotWh, cosO, cosI, specGeom, rMean);
            float out3 = policy.SecondaryTerminated()
                             ? 0.0f
                             : EvalConductorLanesCore<float>(etaC.w, kC.w, fIrid.w, fIridAvg.w,
                                                             hasIrid, irid, etaI, woDotWh, cosO,
                                                             cosI, specGeom, rMean);
            res = MakeF4(out012.x, out012.y, out012.z, out3);
        } else {
            res = EvalConductorLanesCore<ColorT>(etaC, kC, fIrid, fIridAvg, hasIrid, irid, etaI,
                                                 woDotWh, cosO, cosI, specGeom, rMean);
        }
        return CT::Scale(res, lobe.weight);
    }

    *pdfFwdOut = specPdfFwd;
    *pdfRevOut = specPdfRev;
    if (lobe.weight <= 0.0f) return CT::Zero();

    if (fKind == LobeFresnelKind::kDielectric) {
        float Fbase = FresnelDielectric(woDotWh, etaI, lobe.eta);
        float f0 = DielectricF0(lobe.eta, etaI);
        float fAvg = f0 + (1.0f - f0) * (1.0f / 21.0f);
        ColorT F = CT::Splat(Fbase);
        if ((lobe.flags & kLobeFlagIridescent) != 0u && c.iridescence > 1e-4f) {
            float irid = Clamp(c.iridescence, 0.0f, 1.0f);
            F = CT::LerpVal(irid, F, policy.DielectricThinFilm(woDotWh, lobe.eta));
        }
        ColorT specCol = policy.LobeColorA(lobe);
        float msScalar = EvalKullaContyMultiScatterT<float>(fAvg, cosO, cosI, rMean);
        ColorT spec = CT::Mul(specCol, CT::Add(CT::Scale(F, specGeom), CT::Splat(msScalar)));
        return CT::Scale(spec, lobe.weight);
    }

    if (fKind == LobeFresnelKind::kSubstrateSchlick) {
        ColorT specCol = policy.LobeColorA(lobe);
        ColorT oneMinusSpec = CT::Sub(CT::One(), specCol);
        ColorT F = CT::Add(specCol, CT::Scale(oneMinusSpec, SchlickPow5(woDotWh)));
        ColorT fAvgSub = CT::Add(specCol, CT::Scale(oneMinusSpec, 1.0f / 21.0f));
        ColorT spec = CT::Add(CT::Scale(F, specGeom),
                              EvalKullaContyMultiScatterT<ColorT>(fAvgSub, cosO, cosI, rMean));
        return CT::Scale(spec, lobe.weight);
    }

    if (fKind != LobeFresnelKind::kPrincipledF82) {
        return CT::Zero();
    }

    return EvalPrincipledF82MicrofacetT(c, lobe, policy, etaI, woDotWh, cosO, cosI, specGeom,
                                        rMean);
}

template <typename Policy>
PBRT_HD_NOINLINE typename Policy::Color EvalClearcoatLobeT(const ClosureLobe& lobe, const Vec3f& wo,
                                                           const Vec3f& wi, const Policy&,
                                                           float* pdfFwdOut, float* pdfRevOut) {
    using ColorT = typename Policy::Color;
    using CT = BsdfColorTraits<ColorT>;
    *pdfFwdOut = 0.0f;
    *pdfRevOut = 0.0f;
    if (wo.z <= 1e-6f || wi.z <= 1e-6f) return CT::Zero();

    Vec3f wh = wo + wi;
    float whLen2 = LengthSquared(wh);
    if (whLen2 <= 1e-12f) return CT::Zero();
    wh = wh / sqrtf(whLen2);

    float woDotWh = fmaxf(1e-6f, Dot(wo, wh));
    float axC = RoughnessToAlpha(lobe.roughnessU);
    float ayC = RoughnessToAlpha(lobe.roughnessV);
    float inv4Dot = 1.0f / fmaxf(1e-6f, 4.0f * woDotWh);
    *pdfFwdOut = PdfGGXVNDF(wo, wh, axC, ayC) * inv4Dot;
    *pdfRevOut = PdfGGXVNDF(wi, wh, axC, ayC) * inv4Dot;
    if (lobe.weight <= 0.0f) return CT::Zero();

    float Dc = GGX_D(wh, axC, ayC);
    float Gc = GGX_G(wo, wi, axC, ayC);
    float f0Coat = DielectricF0(fmaxf(1.01f, lobe.eta));
    float Fc = f0Coat + (1.0f - f0Coat) * SchlickPow5(woDotWh);
    float fCC = lobe.weight * Fc * Dc * Gc / (4.0f * wo.z * wi.z);
    return CT::Splat(fCC);
}

template <typename Policy, bool kNeedRev = true>
PBRT_HD_NOINLINE typename Policy::Color EvalSheenLtcLobeT(const ClosureLobe& lobe, const Vec3f& wo,
                                                          const Vec3f& wi, const float* sheenLtcLut,
                                                          const Policy& policy, float* pdfFwdOut,
                                                          float* pdfRevOut) {
    using ColorT = typename Policy::Color;
    using CT = BsdfColorTraits<ColorT>;
    *pdfFwdOut = 0.0f;
    if constexpr (kNeedRev) {
        *pdfRevOut = 0.0f;
    }
    if (wo.z <= 1e-5f || wi.z <= 1e-5f) return CT::Zero();

    float pdfFwd = 0.0f;
    float shGeom = EvalLtcSheen(sheenLtcLut, Vec3f(1.0f), lobe.roughnessU, wo, wi, &pdfFwd).x;
    *pdfFwdOut = pdfFwd;
    if constexpr (kNeedRev) {
        *pdfRevOut = EvalLtcSheenPdf(sheenLtcLut, lobe.roughnessU, wi, wo, nullptr, nullptr);
    }
    if (lobe.weight <= 0.0f || pdfFwd <= 0.0f) return CT::Zero();
    return CT::Scale(policy.LobeColorA(lobe), shGeom * lobe.weight);
}

PBRT_HD void ResolveGlassEtasRgb(const SurfaceClosure& c, const ClosureLobe& lobe, bool thinWalled,
                                 bool entering, float* outEtaI, float* outEtaT) {
    float med1 = fmaxf(1e-4f, c.mediumEta1);
    *outEtaI = (c.etaIOverride > 0.0f) ? c.etaIOverride
                                       : (thinWalled ? med1 : (entering ? med1 : lobe.eta));
    *outEtaT = (c.etaTOverride > 0.0f) ? c.etaTOverride
                                       : (thinWalled ? lobe.eta : (entering ? lobe.eta : med1));
}

PBRT_HD_NOINLINE Vec3f EvalMicrofacetGlassRgb(const SurfaceClosure& c, const ClosureLobe& lobe,
                                              const Vec3f& wo, const Vec3f& wi,
                                              const ClosureEvalContext& ctx, uint16_t lobeMask,
                                              float* pdfFwdOut, float* pdfRevOut) {
    *pdfFwdOut = 0.0f;
    *pdfRevOut = 0.0f;
    if (fabsf(wo.z) < 1e-6f || fabsf(wi.z) < 1e-6f) return Vec3f(0.0f);
    if (!DirectionMatchesMask(wo, wi, lobeMask)) return Vec3f(0.0f);

    bool thinWalled = (lobe.flags & kLobeFlagThinWalled) != 0u;
    bool reflect = SameHemisphere(wo, wi);
    uint32_t gFlags = thinWalled ? kMatFlagThinWalled : kMatFlagNone;
    float etaI = 1.0f;
    float etaT = lobe.eta;
    ResolveGlassEtasRgb(c, lobe, thinWalled, wo.z > 0.0f, &etaI, &etaT);

    GlassMicrofacetTerms t =
        EvalGlassMirrorMicrofacet(lobe.roughnessU, lobe.roughnessV, lobe.eta, gFlags, wo, wi, etaI,
                                  etaT, ctx.dielectricELut, ctx.dielectricEAvgLut);

    float etaIRev = (thinWalled || reflect) ? etaI : etaT;
    float etaTRev = (thinWalled || reflect) ? etaT : etaI;
    GlassMicrofacetTerms tRev =
        EvalGlassMirrorMicrofacet(lobe.roughnessU, lobe.roughnessV, lobe.eta, gFlags, wi, wo,
                                  etaIRev, etaTRev, ctx.dielectricELut, ctx.dielectricEAvgLut);

    bool hasIrid = ((lobe.flags & kLobeFlagIridescent) != 0u) && (c.iridescence > 1e-4f);
    Vec3f g(0.0f);
    float pdfFwd = 0.0f;
    float pdfRev = 0.0f;
    if (hasIrid) {
        Vec3f Fv(0.0f);
        float pF = 0.0f;
        if (t.cosH > 1e-6f) {
            Fv = EvalGlassThinFilmFresnel(t.cosH, t.etaI, t.etaT, t.thinWalled, c.iridescence,
                                          c.iridescenceIor, c.iridescenceThicknessNm);
            pF = GlassThinFilmSampleProb(Fv);
        }
        g = CombineGlassMicrofacet<Vec3f>(t, Fv, pF, &pdfFwd);

        Vec3f FvRev(0.0f);
        float pFRev = 0.0f;
        if (tRev.cosH > 1e-6f) {
            FvRev =
                EvalGlassThinFilmFresnel(tRev.cosH, tRev.etaI, tRev.etaT, tRev.thinWalled,
                                         c.iridescence, c.iridescenceIor, c.iridescenceThicknessNm);
            pFRev = GlassThinFilmSampleProb(FvRev);
        }
        (void)CombineGlassMicrofacet<Vec3f>(tRev, FvRev, pFRev, &pdfRev);
    } else {
        float F = 0.0f;
        if (t.cosH > 1e-6f) {
            F = FresnelDielectric(t.cosH, t.etaI, t.etaT);
            if (t.thinWalled && F < 1.0f) F = (2.0f * F) / (1.0f + F);
        }
        float gs = CombineGlassMicrofacet<float>(t, F, F, &pdfFwd);
        g = Vec3f(gs);

        float FRev = 0.0f;
        if (tRev.cosH > 1e-6f) {
            FRev = FresnelDielectric(tRev.cosH, tRev.etaI, tRev.etaT);
            if (tRev.thinWalled && FRev < 1.0f) FRev = (2.0f * FRev) / (1.0f + FRev);
        }
        (void)CombineGlassMicrofacet<float>(tRev, FRev, FRev, &pdfRev);
    }

    *pdfFwdOut = pdfFwd;
    *pdfRevOut = pdfRev;
    if (lobe.weight <= 0.0f) return Vec3f(0.0f);

    float adjointScale = 1.0f;
    if (ctx.mode == TransportMode::kImportance && !thinWalled && !reflect) {
        adjointScale = (t.etaT * t.etaT) / fmaxf(1e-8f, t.etaI * t.etaI);
    }
    Vec3f col = reflect ? lobe.colorA : lobe.colorB;
    return col * g * (lobe.weight * adjointScale);
}

PBRT_HD float EvalMicrofacetGlassDispTerm(const SurfaceClosure& c, const ClosureLobe& lobe,
                                          const Vec3f& wo, const Vec3f& wi,
                                          const ClosureSpectralContext& sctx, uint32_t gFlags,
                                          bool hasIrid, float irid, float ek, float eI, float eT,
                                          float lam, float* pdfOut) {
    GlassMicrofacetTerms t =
        EvalGlassMirrorMicrofacet(lobe.roughnessU, lobe.roughnessV, ek, gFlags, wo, wi, eI, eT,
                                  sctx.dielectricELut, sctx.dielectricEAvgLut);
    float fVal = 0.0f;
    float pF = 0.0f;
    if (t.cosH > 1e-6f) {
        fVal = EvalThinFilmGlassLane(t.cosH, t.etaI, t.etaT, t.thinWalled, irid, c.iridescenceIor,
                                     c.iridescenceThicknessNm, lam);
        if (pdfOut != nullptr && hasIrid) {
            Vec3f fvRgb =
                EvalGlassThinFilmFresnel(t.cosH, t.etaI, t.etaT, t.thinWalled, c.iridescence,
                                         c.iridescenceIor, c.iridescenceThicknessNm);
            pF = GlassThinFilmSampleProb(fvRgb);
        } else {
            pF = fVal;
        }
    }
    return CombineGlassMicrofacet<float>(t, fVal, pF, pdfOut);
}

PBRT_HD float4 EvalMicrofacetGlassSpectralDispersive(
    const SurfaceClosure& c, const ClosureLobe& lobe, const Vec3f& wo, const Vec3f& wi,
    const SampledWavelengths& sw, const ClosureSpectralContext& sctx, const float4& col4,
    bool thinWalled, bool reflect, bool entering, uint32_t gFlags, bool hasIrid, float irid,
    bool importanceMode, float* pdfFwdOut, float* pdfRevOut) {
    auto evalDispLane = [&](float lam, float etaIOver, float etaTOver, float* pdfOut,
                            float* pdfRevLaneOut) -> float {
        float ek = lobe.eta;
        float eI = 1.0f;
        float eT = ek;
        ResolveClosureGlassEtasSpectral(c, lobe, sctx, lam, thinWalled, entering, &ek, &eI, &eT);
        if (etaIOver > 0.0f && etaTOver > 0.0f) {
            eI = etaIOver;
            eT = etaTOver;
        }
        float g = EvalMicrofacetGlassDispTerm(c, lobe, wo, wi, sctx, gFlags, hasIrid, irid, ek, eI,
                                              eT, lam, pdfOut);
        if (pdfRevLaneOut != nullptr) {
            float eIRev = (thinWalled || reflect) ? eI : eT;
            float eTRev = (thinWalled || reflect) ? eT : eI;
            (void)EvalMicrofacetGlassDispTerm(c, lobe, wi, wo, sctx, gFlags, hasIrid, irid, ek,
                                              eIRev, eTRev, lam, pdfRevLaneOut);
        }
        if (importanceMode && !thinWalled && !reflect) {
            g *= (eT * eT) / fmaxf(1e-8f, eI * eI);
        }
        return g;
    };

    float pdf0 = 0.0f;
    float pdfRev0 = 0.0f;
    float g0 = evalDispLane(sw.lambda[0], c.etaIOverride, c.etaTOverride, &pdf0, &pdfRev0);
    *pdfFwdOut = pdf0;
    *pdfRevOut = pdfRev0;
    if (lobe.weight <= 0.0f) return ZeroF4();
    if (sw.secondaryTerminated) {
        return MakeF4(col4.x * g0 * lobe.weight, 0.0f, 0.0f, 0.0f);
    }
    float g1 = evalDispLane(sw.lambda[1], -1.0f, -1.0f, nullptr, nullptr);
    float g2 = evalDispLane(sw.lambda[2], -1.0f, -1.0f, nullptr, nullptr);
    float g3 = evalDispLane(sw.lambda[3], -1.0f, -1.0f, nullptr, nullptr);
    return ScaleF4(MakeF4(col4.x * g0, col4.y * g1, col4.z * g2, col4.w * g3), lobe.weight);
}

PBRT_HD float4 EvalMicrofacetGlassSpectralIrid(const SurfaceClosure& c, const ClosureLobe& lobe,
                                               const SampledWavelengths& sw,
                                               const ClosureSpectralContext& sctx,
                                               const float4& col4, const GlassMicrofacetTerms& t,
                                               const GlassMicrofacetTerms& tRev, float irid,
                                               float adjointScale, float* pdfFwdOut,
                                               float* pdfRevOut) {
    float4 F4 = ZeroF4();
    float pF = 0.0f;
    if (t.cosH > 1e-6f) {
        auto evalLane = [&](int k, float lam) -> float {
            float eI = t.etaI;
            float eT = t.etaT;
            if (t.thinWalled && sctx.topMedMatId != kAirMatSentinel &&
                (k > 0 || c.etaIOverride <= 0.0f)) {
                eI = ResolveIncidentEtaSpectralCtx(sctx, sctx.topMedMatId, lam,
                                                   fmaxf(1e-4f, c.mediumEta1));
                eT = lobe.eta;
            }
            if (k == 0) {
                Vec3f fvRgb = EvalGlassThinFilmFresnel(t.cosH, eI, eT, t.thinWalled, c.iridescence,
                                                       c.iridescenceIor, c.iridescenceThicknessNm);
                pF = GlassThinFilmSampleProb(fvRgb);
            }
            return EvalThinFilmGlassLane(t.cosH, eI, eT, t.thinWalled, irid, c.iridescenceIor,
                                         c.iridescenceThicknessNm, lam);
        };
        float f0 = evalLane(0, sw.lambda[0]);
        F4 = sw.secondaryTerminated ? MakeF4(f0, 0.0f, 0.0f, 0.0f)
                                    : MakeF4(f0, evalLane(1, sw.lambda[1]),
                                             evalLane(2, sw.lambda[2]), evalLane(3, sw.lambda[3]));
    }
    float pdf0 = 0.0f;
    float4 g4 = CombineGlassMicrofacet<float4>(t, F4, pF, &pdf0);

    float pFRev = 0.0f;
    if (tRev.cosH > 1e-6f) {
        Vec3f fvRev =
            EvalGlassThinFilmFresnel(tRev.cosH, tRev.etaI, tRev.etaT, tRev.thinWalled,
                                     c.iridescence, c.iridescenceIor, c.iridescenceThicknessNm);
        pFRev = GlassThinFilmSampleProb(fvRev);
    }
    float pdfRev0 = 0.0f;
    (void)CombineGlassMicrofacet<float>(tRev, pFRev, pFRev, &pdfRev0);

    *pdfFwdOut = pdf0;
    *pdfRevOut = pdfRev0;
    if (lobe.weight <= 0.0f) return ZeroF4();
    float4 res = sw.secondaryTerminated ? MakeF4(col4.x * g4.x, 0.0f, 0.0f, 0.0f) : MulF4(col4, g4);
    return ScaleF4(res, lobe.weight * adjointScale);
}

PBRT_HD_NOINLINE float4 EvalMicrofacetGlassSpectral4(const SurfaceClosure& c,
                                                     const ClosureLobe& lobe, const Vec3f& wo,
                                                     const Vec3f& wi, const SampledWavelengths& sw,
                                                     const ClosureSpectralContext& sctx,
                                                     uint16_t lobeMask, float* pdfFwdOut,
                                                     float* pdfRevOut) {
    *pdfFwdOut = 0.0f;
    *pdfRevOut = 0.0f;
    if (fabsf(wo.z) < 1e-6f || fabsf(wi.z) < 1e-6f) return ZeroF4();
    if (!DirectionMatchesMask(wo, wi, lobeMask)) return ZeroF4();

    bool thinWalled = (lobe.flags & kLobeFlagThinWalled) != 0u;
    bool reflect = SameHemisphere(wo, wi);
    bool entering = (wo.z > 0.0f);
    uint32_t gFlags = thinWalled ? kMatFlagThinWalled : kMatFlagNone;
    bool isDispersive = IsClosureDispersiveCtx(c, sctx);
    bool hasIrid = ((lobe.flags & kLobeFlagIridescent) != 0u) && (c.iridescence > 1e-4f);
    float irid = hasIrid ? Clamp(c.iridescence, 0.0f, 1.0f) : 0.0f;
    bool importanceMode = (sctx.mode == TransportMode::kImportance);

    GpuMaterialSpectral ms = LookupSpectralEntry(sctx, c.sourceMatId);
    int32_t ktSpd =
        (static_cast<LobeSpdSlot>(lobe.spdSlot) == LobeSpdSlot::kGlassKt) ? ms.albedoSpdId : -1;
    float4 col4 = reflect ? EvalRgbOrSpd4Ctx(sctx, lobe.colorA, -1, sw)
                          : EvalRgbOrSpd4Ctx(sctx, lobe.colorB, ktSpd, sw);

    if (isDispersive) {
        return EvalMicrofacetGlassSpectralDispersive(c, lobe, wo, wi, sw, sctx, col4, thinWalled,
                                                     reflect, entering, gFlags, hasIrid, irid,
                                                     importanceMode, pdfFwdOut, pdfRevOut);
    }

    float etaI0 = c.etaIOverride;
    float etaT0 = c.etaTOverride;
    if (etaI0 <= 0.0f || etaT0 <= 0.0f) {
        float med1 = ResolveIncidentEtaSpectralCtx(sctx, sctx.topMedMatId, sw.lambda[0],
                                                   fmaxf(1e-4f, c.mediumEta1));
        if (etaI0 <= 0.0f) etaI0 = thinWalled ? med1 : (entering ? med1 : lobe.eta);
        if (etaT0 <= 0.0f) etaT0 = thinWalled ? lobe.eta : (entering ? lobe.eta : med1);
    }
    GlassMicrofacetTerms t =
        EvalGlassMirrorMicrofacet(lobe.roughnessU, lobe.roughnessV, lobe.eta, gFlags, wo, wi, etaI0,
                                  etaT0, sctx.dielectricELut, sctx.dielectricEAvgLut);
    float etaIRev = (thinWalled || reflect) ? t.etaI : t.etaT;
    float etaTRev = (thinWalled || reflect) ? t.etaT : t.etaI;
    GlassMicrofacetTerms tRev =
        EvalGlassMirrorMicrofacet(lobe.roughnessU, lobe.roughnessV, lobe.eta, gFlags, wi, wo,
                                  etaIRev, etaTRev, sctx.dielectricELut, sctx.dielectricEAvgLut);

    float adjointScale = (importanceMode && !thinWalled && !reflect)
                             ? ((t.etaT * t.etaT) / fmaxf(1e-8f, t.etaI * t.etaI))
                             : 1.0f;

    if (hasIrid) {
        return EvalMicrofacetGlassSpectralIrid(c, lobe, sw, sctx, col4, t, tRev, irid, adjointScale,
                                               pdfFwdOut, pdfRevOut);
    }

    float F = 0.0f;
    if (t.cosH > 1e-6f) {
        F = FresnelDielectric(t.cosH, t.etaI, t.etaT);
        if (t.thinWalled && F < 1.0f) F = (2.0f * F) / (1.0f + F);
    }
    float pdf0 = 0.0f;
    float g0 = CombineGlassMicrofacet<float>(t, F, F, &pdf0);

    float FRev = 0.0f;
    if (tRev.cosH > 1e-6f) {
        FRev = FresnelDielectric(tRev.cosH, tRev.etaI, tRev.etaT);
        if (tRev.thinWalled && FRev < 1.0f) FRev = (2.0f * FRev) / (1.0f + FRev);
    }
    float pdfRev0 = 0.0f;
    (void)CombineGlassMicrofacet<float>(tRev, FRev, FRev, &pdfRev0);

    *pdfFwdOut = pdf0;
    *pdfRevOut = pdfRev0;
    if (lobe.weight <= 0.0f || (g0 <= 0.0f && pdf0 <= 0.0f)) return ZeroF4();
    float s = g0 * lobe.weight * adjointScale;
    return sw.secondaryTerminated ? MakeF4(col4.x * s, 0.0f, 0.0f, 0.0f) : ScaleF4(col4, s);
}

struct ClosureRgbPolicy {
    using Color = Vec3f;
    const SurfaceClosure& c;
    const ClosureEvalContext& ctx;
    float eta1;

    PBRT_HD float Eta1() const { return eta1; }
    PBRT_HD Vec3f LobeColorA(const ClosureLobe& lobe) const { return lobe.colorA; }
    PBRT_HD Vec3f LobeColorB(const ClosureLobe& lobe) const { return lobe.colorB; }
    PBRT_HD Vec3f CoatColor(const Vec3f& col) const { return col; }
    PBRT_HD Vec3f MetalThinFilm(float cosTheta, const Vec3f& etaC, const Vec3f& kC) const {
        return EvalThinFilmConductorRGB(cosTheta, eta1, c.iridescenceIor, etaC, kC,
                                        c.iridescenceThicknessNm);
    }
    PBRT_HD Vec3f DielectricThinFilm(float cosTheta, float baseEta) const {
        return EvalThinFilmDielectricRGB(cosTheta, eta1, c.iridescenceIor, baseEta,
                                         c.iridescenceThicknessNm);
    }
    PBRT_HD Vec3f PrincipledThinFilm(float cosTheta, float baseEta, float m,
                                     const Vec3f& alb) const {
        return EvalIridescenceFresnel(cosTheta, c.iridescenceIor, c.iridescenceThicknessNm, alb,
                                      baseEta, eta1, m);
    }
    PBRT_HD Vec3f EvalMicrofacetGlass(const ClosureLobe& lobe, const Vec3f& wo, const Vec3f& wi,
                                      uint16_t lobeMask, float* pdfFwdOut, float* pdfRevOut) const {
        return EvalMicrofacetGlassRgb(c, lobe, wo, wi, ctx, lobeMask, pdfFwdOut, pdfRevOut);
    }
    PBRT_HD bool SecondaryTerminated() const { return false; }
};

struct ClosureSpectralPolicy {
    using Color = float4;
    const SurfaceClosure& c;
    const ClosureSpectralContext& sctx;
    GpuMaterialSpectral ms;
    const SampledWavelengths& sw;
    float eta1;
    float eta1Override;
    float fallbackEta1;

    PBRT_HD float Eta1() const { return eta1; }
    PBRT_HD float4 LobeColorA(const ClosureLobe& lobe) const {
        auto slot = static_cast<LobeSpdSlot>(lobe.spdSlot);
        int32_t spdId = -1;
        if (slot == LobeSpdSlot::kAlbedo) {
            spdId = ms.albedoSpdId;
        } else if (slot == LobeSpdSlot::kConductorEtaK) {
            spdId = ms.etaSpdId;
        }
        return EvalRgbOrSpd4Ctx(sctx, lobe.colorA, spdId, sw);
    }
    PBRT_HD float4 LobeColorB(const ClosureLobe& lobe) const {
        auto slot = static_cast<LobeSpdSlot>(lobe.spdSlot);
        int32_t spdId = -1;
        if (slot == LobeSpdSlot::kConductorEtaK) {
            spdId = ms.kSpdId;
        } else if (slot == LobeSpdSlot::kGlassKt) {
            spdId = ms.albedoSpdId;
        }
        return EvalRgbOrSpd4Ctx(sctx, lobe.colorB, spdId, sw);
    }
    PBRT_HD float4 CoatColor(const Vec3f& col) const { return EvalRgbOrSpd4Ctx(sctx, col, -1, sw); }
    PBRT_HD float4 MetalThinFilm(float cosTheta, float4 etaC, float4 kC) const {
        return EvalThinFilmMetalCtx4(sctx, cosTheta, c.iridescenceIor, c.iridescenceThicknessNm,
                                     etaC, kC, sw, eta1Override, fallbackEta1);
    }
    PBRT_HD float4 DielectricThinFilm(float cosTheta, float baseEta) const {
        return EvalThinFilmDielectricCtx4(sctx, cosTheta, c.iridescenceIor,
                                          c.iridescenceThicknessNm, baseEta, sw, eta1Override,
                                          fallbackEta1);
    }
    PBRT_HD float4 PrincipledThinFilm(float cosTheta, float baseEta, float m, float4 alb) const {
        return EvalThinFilmPrincipledCtx4(sctx, cosTheta, c.iridescenceIor,
                                          c.iridescenceThicknessNm, baseEta, m, alb, sw,
                                          eta1Override, fallbackEta1);
    }
    PBRT_HD float4 EvalMicrofacetGlass(const ClosureLobe& lobe, const Vec3f& wo, const Vec3f& wi,
                                       uint16_t lobeMask, float* pdfFwdOut,
                                       float* pdfRevOut) const {
        return EvalMicrofacetGlassSpectral4(c, lobe, wo, wi, sw, sctx, lobeMask, pdfFwdOut,
                                            pdfRevOut);
    }
    PBRT_HD bool SecondaryTerminated() const { return sw.secondaryTerminated; }
};

template <typename Policy, bool kNeedRev = true, bool kUseIdxMask = false,
          bool kAllowTransmission = true, bool kNeedPdf = true>
PBRT_HD typename Policy::Color
EvalStandardLobesT(const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi,
                   const float* sheenLtcLut, uint16_t lobeMask, const Policy& policy,
                   float* pdfFwdOut, float* pdfRevOut, uint8_t lobeIdxMask = 0xFFu) {
    using ColorT = typename Policy::Color;
    using CT = BsdfColorTraits<ColorT>;
    if constexpr (kNeedPdf) {
        *pdfFwdOut = 0.0f;
    } else {
        (void)pdfFwdOut;
    }
    if constexpr (kNeedRev) {
        if (pdfRevOut != nullptr) *pdfRevOut = 0.0f;
    } else {
        (void)pdfRevOut;
    }
    if constexpr (!kAllowTransmission) {
        if (wo.z <= 1e-6f || wi.z <= 1e-6f) return CT::Zero();
    }

    uint32_t activeFwdCount = 0u;
    float activeFwdSum = 0.0f;
    if constexpr (kNeedPdf) {
        if constexpr (!kNeedRev && !kUseIdxMask) {
            if (c.lobeCount == 1u) {
                const ClosureLobe& l0 = c.lobes[0];
                if (LobeMatchesMask(l0.flags, lobeMask) && LobeActiveForWo(l0, wo)) {
                    activeFwdCount = 1u;
                    activeFwdSum = fmaxf(0.0f, l0.sampleWeight);
                }
            } else {
                activeFwdSum = ActiveWeightSumForWo<false>(c, wo, lobeMask, &activeFwdCount);
            }
        } else {
            activeFwdSum =
                ActiveWeightSumForWo<kUseIdxMask>(c, wo, lobeMask, &activeFwdCount, lobeIdxMask);
        }
        if (activeFwdCount == 0u) return CT::Zero();
    }

    uint32_t activeRevDirectCount = 0u;
    float activeRevDirectSum = 0.0f;
    uint32_t activeRevFlipCount = 0u;
    float activeRevFlipSum = 0.0f;
    if constexpr (kNeedRev) {
        activeRevDirectSum =
            ActiveWeightSumForWo<kUseIdxMask>(c, wi, lobeMask, &activeRevDirectCount, lobeIdxMask);
        Vec3f woFlip(wi.x, wi.y, -wi.z);
        activeRevFlipSum = ActiveWeightSumForWo<kUseIdxMask>(c, woFlip, lobeMask,
                                                             &activeRevFlipCount, lobeIdxMask);
    }

    float sheenAtten = 1.0f;
    ColorT coatMod = CT::One();
    if (wo.z > 1e-6f && wi.z > 1e-6f) {
        if ((c.flags & kClosureFlagHasSheen) != 0u) {
            sheenAtten = ComputeSheenAttenScalar(c, sheenLtcLut, wo.z, wi.z);
        }
        if ((c.flags & kClosureFlagHasCoat) != 0u) {
            coatMod = ComputeCoatModT<Policy>(c, wo.z, wi.z, policy);
        }
    }

    ColorT fSum = CT::Zero();
    float pdfFwdSum = 0.0f;
    float pdfRevSum = 0.0f;

    uint8_t nLobes = c.lobeCount;
    for (uint8_t i = 0u; i < nLobes && i < kMaxClosureLobes; ++i) {
        if constexpr (kUseIdxMask) {
            if ((lobeIdxMask & static_cast<uint8_t>(1u << i)) == 0u) continue;
        }
        const ClosureLobe& lobe = c.lobes[i];
        if constexpr (kNeedPdf && !kNeedRev && !kUseIdxMask) {
            if (nLobes > 1u) {
                if (!LobeMatchesMask(lobe.flags, lobeMask)) continue;
                if (!LobeActiveForWo(lobe, wo)) continue;
            }
        } else {
            if (!LobeMatchesMask(lobe.flags, lobeMask)) continue;
            if (!LobeActiveForWo(lobe, wo)) continue;
        }

        auto kind = static_cast<ClosureLobeKind>(lobe.kind);
        if (kind == ClosureLobeKind::kDeltaReflect || kind == ClosureLobeKind::kDeltaGlass ||
            kind == ClosureLobeKind::kInterface || kind == ClosureLobeKind::kNone) {
            continue;
        }

        float pFwd = 0.0f;
        if constexpr (kNeedPdf) {
            pFwd = (!kNeedRev && !kUseIdxMask && nLobes == 1u)
                       ? 1.0f
                       : NormalizedLobeProb(lobe, activeFwdSum, activeFwdCount);
        }
        float lobePdfFwd = 0.0f;
        float lobePdfRev = 0.0f;
        ColorT lobeF = CT::Zero();
        bool usesFlippedRev = false;

        switch (kind) {
        case ClosureLobeKind::kDiffuseEon:
            lobeF = EvalDiffuseEonLobeT(c, lobe, wo, wi, policy, &lobePdfFwd, &lobePdfRev);
            break;
        case ClosureLobeKind::kDiffuseTransmission:
            if constexpr (kAllowTransmission) {
                lobeF = EvalDiffuseTransLobeT(lobe, wo, wi, policy, &lobePdfFwd, &lobePdfRev);
                usesFlippedRev = true;
            }
            break;
        case ClosureLobeKind::kSubstrateDiffuse:
            lobeF = EvalSubstrateDiffuseLobeT(lobe, wo, wi, policy, &lobePdfFwd, &lobePdfRev);
            break;
        case ClosureLobeKind::kMicrofacetReflect:
            lobeF = EvalMicrofacetReflectLobeT(c, lobe, wo, wi, policy, &lobePdfFwd, &lobePdfRev);
            break;
        case ClosureLobeKind::kClearcoat:
            lobeF = EvalClearcoatLobeT(lobe, wo, wi, policy, &lobePdfFwd, &lobePdfRev);
            break;
        case ClosureLobeKind::kSheenLtc:
            lobeF = EvalSheenLtcLobeT<Policy, kNeedRev>(lobe, wo, wi, sheenLtcLut, policy,
                                                        &lobePdfFwd, &lobePdfRev);
            break;
        case ClosureLobeKind::kMicrofacetGlass:
            if constexpr (kAllowTransmission) {
                lobeF =
                    policy.EvalMicrofacetGlass(lobe, wo, wi, lobeMask, &lobePdfFwd, &lobePdfRev);
            }
            break;
        default:
            break;
        }

        if (wo.z > 1e-6f && wi.z > 1e-6f) {
            lobeF = ApplyLobeCoatAndSheenT(lobe, lobeF, sheenAtten, coatMod);
        }
        fSum = CT::Add(fSum, lobeF);
        if constexpr (kNeedPdf) {
            pdfFwdSum += pFwd * lobePdfFwd;
        }
        if constexpr (kNeedRev) {
            float pRev = usesFlippedRev
                             ? NormalizedLobeProb(lobe, activeRevFlipSum, activeRevFlipCount)
                             : NormalizedLobeProb(lobe, activeRevDirectSum, activeRevDirectCount);
            pdfRevSum += pRev * lobePdfRev;
        }
    }

    if constexpr (kNeedPdf) {
        *pdfFwdOut = isfinite(pdfFwdSum) ? fmaxf(0.0f, pdfFwdSum) : 0.0f;
    }
    if constexpr (kNeedRev) {
        if (pdfRevOut != nullptr) {
            *pdfRevOut = isfinite(pdfRevSum) ? fmaxf(0.0f, pdfRevSum) : 0.0f;
        }
    }
    return fSum;
}

PBRT_HD bool SelectActiveClosureLobe(const SurfaceClosure& c, const Vec3f& wo, uint16_t lobeMask,
                                     float uChoice, uint8_t* outIdx, float* outProb,
                                     float* outUInner) {
    uint32_t activeCount = 0u;
    float activeSum = ActiveWeightSumForWo(c, wo, lobeMask, &activeCount);
    if (activeCount == 0u) return false;

    float uc = Clamp(uChoice, 0.0f, 0.999999f);
    uint8_t chosenIdx = 0xFFu;
    float chosenProb = 0.0f;
    float cdfPrev = 0.0f;
    float cdf = 0.0f;
    uint8_t lastActiveIdx = 0xFFu;
    float lastActiveProb = 0.0f;
    float lastCdfPrev = 0.0f;

    for (uint8_t i = 0u; i < c.lobeCount && i < kMaxClosureLobes; ++i) {
        const ClosureLobe& lobe = c.lobes[i];
        if (!LobeMatchesMask(lobe.flags, lobeMask)) continue;
        if (!LobeActiveForWo(lobe, wo)) continue;
        float p = NormalizedLobeProb(lobe, activeSum, activeCount);
        if (p <= 0.0f) continue;
        lastActiveIdx = i;
        lastActiveProb = p;
        lastCdfPrev = cdf;
        if (uc < cdf + p && chosenIdx == 0xFFu) {
            chosenIdx = i;
            chosenProb = p;
            cdfPrev = cdf;
        }
        cdf += p;
    }
    if (chosenIdx == 0xFFu) {
        chosenIdx = lastActiveIdx;
        chosenProb = lastActiveProb;
        cdfPrev = lastCdfPrev;
    }
    if (chosenIdx == 0xFFu || chosenProb <= 0.0f) return false;

    *outIdx = chosenIdx;
    *outProb = chosenProb;
    *outUInner = Clamp((uc - cdfPrev) / fmaxf(1e-6f, chosenProb), 0.0f, 0.999999f);
    return true;
}

template <bool kUseIdxMask, bool kAllowTransmission = true, bool kNeedPdf = true>
PBRT_HD ClosureEvalResult EvalClosureStandardFwdT(const SurfaceClosure& c, const Vec3f& wo,
                                                  const Vec3f& wi, const ClosureEvalContext& ctx,
                                                  uint16_t lobeMask, uint8_t lobeIdxMask) {
    ClosureEvalResult res{};
    if constexpr (kUseIdxMask) {
        if (lobeIdxMask == 0u) return res;
    }
    if (c.lobeCount == 0u || lobeMask == 0u || c.tier != ClosureTier::kStandard) return res;
    if (fabsf(wo.z) < 1e-6f || fabsf(wi.z) < 1e-6f) return res;

    float eta1 = fmaxf(1e-4f, (c.etaIOverride > 0.0f) ? c.etaIOverride : c.mediumEta1);
    ClosureRgbPolicy policy{c, ctx, eta1};
    Vec3f fSum =
        EvalStandardLobesT<ClosureRgbPolicy, false, kUseIdxMask, kAllowTransmission, kNeedPdf>(
            c, wo, wi, ctx.sheenLtcLut, lobeMask, policy, &res.pdfFwd, nullptr, lobeIdxMask);
    res.f = IsFinite(fSum) ? Max(fSum, Vec3f(0.0f)) : Vec3f(0.0f);
    return res;
}

template <bool kUseIdxMask, bool kAllowTransmission = true, bool kNeedPdf = true>
PBRT_HD ClosureSpectralEvalResult EvalClosureStandardSpectral4FwdT(
    const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi, const SampledWavelengths& sw,
    const ClosureSpectralContext& sctx, uint16_t lobeMask, uint8_t lobeIdxMask) {
    ClosureSpectralEvalResult res{};
    if constexpr (kUseIdxMask) {
        if (lobeIdxMask == 0u) return res;
    }
    if (c.lobeCount == 0u || lobeMask == 0u || c.tier != ClosureTier::kStandard) return res;
    if (fabsf(wo.z) < 1e-6f || fabsf(wi.z) < 1e-6f) return res;

    float fallbackEta1 = fmaxf(1e-4f, c.mediumEta1);
    float eta1Over =
        (sctx.topMedMatId == kAirMatSentinel && c.etaIOverride > 0.0f) ? c.etaIOverride : -1.0f;
    float eta1 = (eta1Over > 0.0f) ? eta1Over
                                   : ResolveIncidentEtaSpectralCtx(sctx, sctx.topMedMatId,
                                                                   sw.lambda[0], fallbackEta1);
    GpuMaterialSpectral ms = LookupSpectralEntry(sctx, c.sourceMatId);
    ClosureSpectralPolicy policy{c, sctx, ms, sw, eta1, eta1Over, fallbackEta1};
    float4 fSum =
        EvalStandardLobesT<ClosureSpectralPolicy, false, kUseIdxMask, kAllowTransmission, kNeedPdf>(
            c, wo, wi, sctx.sheenLtcLut, lobeMask, policy, &res.pdfFwd, nullptr, lobeIdxMask);
    if (sw.secondaryTerminated) {
        fSum = TermSec4(fSum);
    }
    res.f4 = IsFiniteF4(fSum) ? MakeF4(fmaxf(0.0f, fSum.x), fmaxf(0.0f, fSum.y),
                                       fmaxf(0.0f, fSum.z), fmaxf(0.0f, fSum.w))
                              : ZeroF4();
    return res;
}

} // namespace closure_detail

PBRT_HD_NOINLINE ClosureEvalResult EvalClosureStandardFwd(
    const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi,
    const ClosureEvalContext& ctx = ClosureEvalContext{}, uint16_t lobeMask = kLobeMaskAll) {
    return closure_detail::EvalClosureStandardFwdT<false>(c, wo, wi, ctx, lobeMask, 0xFFu);
}

PBRT_HD_NOINLINE Vec3f
EvalClosureOpaqueReflectRgb(const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi,
                            const ClosureEvalContext& ctx = ClosureEvalContext{}) {
    return closure_detail::EvalClosureStandardFwdT<false, false, false>(c, wo, wi, ctx,
                                                                        kLobeMaskAll, 0xFFu)
        .f;
}

PBRT_HD_NOINLINE ClosureEvalResult EvalClosureStandardIdxMaskFwd(
    const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi,
    const ClosureEvalContext& ctx = ClosureEvalContext{}, uint8_t lobeIdxMask = 0xFFu) {
    return closure_detail::EvalClosureStandardFwdT<true>(c, wo, wi, ctx, kLobeMaskAll, lobeIdxMask);
}

PBRT_HD_NOINLINE ClosureEvalResult EvalClosureStandard(
    const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi,
    const ClosureEvalContext& ctx = ClosureEvalContext{}, uint16_t lobeMask = kLobeMaskAll) {
    ClosureEvalResult res{};
    if (c.lobeCount == 0u || lobeMask == 0u || c.tier != ClosureTier::kStandard) return res;
    if (fabsf(wo.z) < 1e-6f || fabsf(wi.z) < 1e-6f) return res;

    float eta1 = fmaxf(1e-4f, (c.etaIOverride > 0.0f) ? c.etaIOverride : c.mediumEta1);
    closure_detail::ClosureRgbPolicy policy{c, ctx, eta1};
    Vec3f fSum = closure_detail::EvalStandardLobesT(c, wo, wi, ctx.sheenLtcLut, lobeMask, policy,
                                                    &res.pdfFwd, &res.pdfRev);
    res.f = IsFinite(fSum) ? Max(fSum, Vec3f(0.0f)) : Vec3f(0.0f);
    return res;
}

PBRT_HD_NOINLINE ClosureSpectralEvalResult EvalClosureStandardSpectral4Fwd(
    const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi, const SampledWavelengths& sw,
    const ClosureSpectralContext& sctx, uint16_t lobeMask = kLobeMaskAll) {
    return closure_detail::EvalClosureStandardSpectral4FwdT<false>(c, wo, wi, sw, sctx, lobeMask,
                                                                   0xFFu);
}

PBRT_HD_NOINLINE float4 EvalClosureOpaqueReflectSpectral4(const SurfaceClosure& c, const Vec3f& wo,
                                                          const Vec3f& wi,
                                                          const SampledWavelengths& sw,
                                                          const ClosureSpectralContext& sctx) {
    return closure_detail::EvalClosureStandardSpectral4FwdT<false, false, false>(
               c, wo, wi, sw, sctx, kLobeMaskAll, 0xFFu)
        .f4;
}

PBRT_HD_NOINLINE ClosureSpectralEvalResult EvalClosureStandardSpectral4IdxMaskFwd(
    const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi, const SampledWavelengths& sw,
    const ClosureSpectralContext& sctx, uint8_t lobeIdxMask = 0xFFu) {
    return closure_detail::EvalClosureStandardSpectral4FwdT<true>(c, wo, wi, sw, sctx, kLobeMaskAll,
                                                                  lobeIdxMask);
}

PBRT_HD_NOINLINE ClosureSpectralEvalResult EvalClosureStandardSpectral4(
    const SurfaceClosure& c, const Vec3f& wo, const Vec3f& wi, const SampledWavelengths& sw,
    const ClosureSpectralContext& sctx, uint16_t lobeMask = kLobeMaskAll) {
    ClosureSpectralEvalResult res{};
    if (c.lobeCount == 0u || lobeMask == 0u || c.tier != ClosureTier::kStandard) return res;
    if (fabsf(wo.z) < 1e-6f || fabsf(wi.z) < 1e-6f) return res;

    float fallbackEta1 = fmaxf(1e-4f, c.mediumEta1);
    float eta1Over = (sctx.topMedMatId == closure_detail::kAirMatSentinel && c.etaIOverride > 0.0f)
                         ? c.etaIOverride
                         : -1.0f;
    float eta1 = (eta1Over > 0.0f) ? eta1Over
                                   : closure_detail::ResolveIncidentEtaSpectralCtx(
                                         sctx, sctx.topMedMatId, sw.lambda[0], fallbackEta1);
    GpuMaterialSpectral ms = closure_detail::LookupSpectralEntry(sctx, c.sourceMatId);
    closure_detail::ClosureSpectralPolicy policy{c, sctx, ms, sw, eta1, eta1Over, fallbackEta1};
    float4 fSum = closure_detail::EvalStandardLobesT(c, wo, wi, sctx.sheenLtcLut, lobeMask, policy,
                                                     &res.pdfFwd, &res.pdfRev);
    if (sw.secondaryTerminated) {
        fSum = closure_detail::TermSec4(fSum);
    }
    res.f4 = closure_detail::IsFiniteF4(fSum)
                 ? closure_detail::MakeF4(fmaxf(0.0f, fSum.x), fmaxf(0.0f, fSum.y),
                                          fmaxf(0.0f, fSum.z), fmaxf(0.0f, fSum.w))
                 : closure_detail::ZeroF4();
    return res;
}

} // namespace pbrt
