#pragma once

#include "materials/closure_types.cuh"

namespace pbrt {

namespace closure_detail {

struct ClosureSoASink {
    uint4* __restrict__ base;
    size_t stride;

    PBRT_D void StoreLobe(uint8_t idx, const ClosureLobe& lobe) const {
#if defined(__CUDA_ARCH__)
        const uint4* src = reinterpret_cast<const uint4*>(&lobe);
        size_t vecBase =
            kClosureHeaderUint4Count + static_cast<size_t>(idx) * kClosureLobeUint4Count;
        base[(vecBase + 0u) * stride] = src[0];
        base[(vecBase + 1u) * stride] = src[1];
        base[(vecBase + 2u) * stride] = src[2];
        base[(vecBase + 3u) * stride] = src[3];
#else
        (void)idx;
        (void)lobe;
#endif
    }

    PBRT_D void StoreHeader(uint32_t cFlags, uint32_t curMatId, uint32_t dielectricPriority,
                            uint32_t specialSubMatId, float etaIOverride, float etaTOverride,
                            float mediumEta1, float dispersionAbbe, float iridClamped,
                            float iridescenceIor, float iridescenceThicknessNm, float opaqueScale,
                            const Vec3f& coatColor, float coatWeight, const Vec3f& sheenColor,
                            float sheenRoughness, float coatIor, float coatDarkening,
                            float coatBaseAlbLum, float hairDualScatter, float hairH,
                            uint32_t sssMode, float aovRough, float aovMetal, const Vec3f& aovAlb,
                            ClosureTier tier, uint8_t lobeCount, const Vec3f& emission) const {
#if defined(__CUDA_ARCH__)
        base[0u * stride] = make_uint4(cFlags, curMatId, dielectricPriority, specialSubMatId);
        base[1u * stride] =
            make_uint4(__float_as_uint(etaIOverride), __float_as_uint(etaTOverride),
                       __float_as_uint(mediumEta1), __float_as_uint(dispersionAbbe));
        base[2u * stride] =
            make_uint4(__float_as_uint(iridClamped), __float_as_uint(iridescenceIor),
                       __float_as_uint(iridescenceThicknessNm), __float_as_uint(opaqueScale));
        base[3u * stride] = make_uint4(__float_as_uint(coatColor.x), __float_as_uint(coatColor.y),
                                       __float_as_uint(coatColor.z), __float_as_uint(coatWeight));
        base[4u * stride] =
            make_uint4(__float_as_uint(sheenColor.x), __float_as_uint(sheenColor.y),
                       __float_as_uint(sheenColor.z), __float_as_uint(sheenRoughness));
        base[5u * stride] =
            make_uint4(__float_as_uint(coatIor), __float_as_uint(coatDarkening),
                       __float_as_uint(coatBaseAlbLum), __float_as_uint(hairDualScatter));
        base[6u * stride] = make_uint4(__float_as_uint(hairH), sssMode, __float_as_uint(aovRough),
                                       __float_as_uint(aovMetal));
        uint32_t packedTierLobes =
            static_cast<uint32_t>(tier) | (static_cast<uint32_t>(lobeCount) << 8u);
        base[7u * stride] = make_uint4(__float_as_uint(aovAlb.x), __float_as_uint(aovAlb.y),
                                       __float_as_uint(aovAlb.z), packedTierLobes);
        base[8u * stride] = make_uint4(__float_as_uint(emission.x), __float_as_uint(emission.y),
                                       __float_as_uint(emission.z), 0u);
#else
        (void)cFlags;
        (void)curMatId;
        (void)dielectricPriority;
        (void)specialSubMatId;
        (void)etaIOverride;
        (void)etaTOverride;
        (void)mediumEta1;
        (void)dispersionAbbe;
        (void)iridClamped;
        (void)iridescenceIor;
        (void)iridescenceThicknessNm;
        (void)opaqueScale;
        (void)coatColor;
        (void)coatWeight;
        (void)sheenColor;
        (void)sheenRoughness;
        (void)coatIor;
        (void)coatDarkening;
        (void)coatBaseAlbLum;
        (void)hairDualScatter;
        (void)hairH;
        (void)sssMode;
        (void)aovRough;
        (void)aovMetal;
        (void)aovAlb;
        (void)tier;
        (void)lobeCount;
        (void)emission;
#endif
    }
};

struct ClosureLocalSink {
    SurfaceClosure* __restrict__ ptr;

    PBRT_HD void StoreLobe(uint8_t idx, const ClosureLobe& lobe) const { ptr->lobes[idx] = lobe; }

    PBRT_HD void StoreHeader(uint32_t cFlags, uint32_t curMatId, uint32_t dielectricPriority,
                             uint32_t specialSubMatId, float etaIOverride, float etaTOverride,
                             float mediumEta1, float dispersionAbbe, float iridClamped,
                             float iridescenceIor, float iridescenceThicknessNm, float opaqueScale,
                             const Vec3f& coatColor, float coatWeight, const Vec3f& sheenColor,
                             float sheenRoughness, float coatIor, float coatDarkening,
                             float coatBaseAlbLum, float hairDualScatter, float hairH,
                             uint32_t sssMode, float aovRough, float aovMetal, const Vec3f& aovAlb,
                             ClosureTier tier, uint8_t lobeCount, const Vec3f& emission) const {
        SurfaceClosure& c = *ptr;
        c.flags = cFlags;
        c.sourceMatId = curMatId;
        c.dielectricPriority = dielectricPriority;
        c.specialSubMatId = specialSubMatId;
        c.etaIOverride = etaIOverride;
        c.etaTOverride = etaTOverride;
        c.mediumEta1 = mediumEta1;
        c.dispersionAbbe = dispersionAbbe;
        c.iridescence = iridClamped;
        c.iridescenceIor = iridescenceIor;
        c.iridescenceThicknessNm = iridescenceThicknessNm;
        c.opaqueScale = opaqueScale;
        c.coatColor = coatColor;
        c.coatWeight = coatWeight;
        c.sheenColor = sheenColor;
        c.sheenRoughness = sheenRoughness;
        c.coatIor = coatIor;
        c.coatDarkening = coatDarkening;
        c.coatBaseAlbLum = coatBaseAlbLum;
        c.hairDualScatter = hairDualScatter;
        c.hairH = hairH;
        c.sssMode = sssMode;
        c.aovRoughness = aovRough;
        c.aovMetallic = aovMetal;
        c.aovAlbedo = aovAlb;
        c.tier = tier;
        c.lobeCount = lobeCount;
        c.pad0 = 0u;
        c.emission = emission;
        c.pad1 = 0u;
    }
};

template <typename Sink>
PBRT_HD bool PushLobeInto(const Sink& sink, uint8_t* lobeCount, uint32_t* cFlags,
                          const ClosureLobe& lobe) {
    uint8_t idx = *lobeCount;
    if (idx >= kMaxClosureLobes) return false;
    sink.StoreLobe(idx, lobe);
    *lobeCount = static_cast<uint8_t>(idx + 1u);
    *cFlags |= LobeDerivedClosureFlags(lobe);
    return true;
}

PBRT_HD ClosureLobe MakeGlassClosureLobe(const GpuMaterial& mat, float weight, bool isSmooth,
                                         bool isThinWalled, bool hasIrid) {
    ClosureLobe l{};
    l.kind = static_cast<uint8_t>(isSmooth ? ClosureLobeKind::kDeltaGlass
                                           : ClosureLobeKind::kMicrofacetGlass);
    l.fresnelKind = static_cast<uint8_t>(LobeFresnelKind::kDielectric);
    l.colorA = mat.specular;
    l.colorB = mat.albedo;
    l.weight = weight;
    l.sampleWeight = weight;
    l.roughnessU = mat.roughness;
    l.roughnessV = mat.roughnessV;
    l.eta = mat.eta;
    l.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kGlassKt);
    l.flags =
        static_cast<uint16_t>(kLobeFlagReflection | kLobeFlagTransmission |
                              (isSmooth ? kLobeFlagDelta : kLobeFlagGlossy) |
                              (isThinWalled ? kLobeFlagThinWalled : kLobeFlagNone) |
                              (hasIrid ? kLobeFlagIridescent : kLobeFlagNone) |
                              ((mat.dispersionAbbe > 0.0f) ? kLobeFlagDispersive : kLobeFlagNone));
    return l;
}

struct ResolvedBuildMaterial {
    const GpuMaterial* mat = nullptr;
    const GpuMaterialExt* ext = nullptr;
    uint32_t matId = 0u;
};

struct ClosureBuildHeaderState {
    uint32_t cFlags = kClosureFlagNone;
    uint8_t lobeCount = 0u;
    uint32_t specialSubMatId = kAirMatSentinel;
    float opaqueScale = 1.0f;
    Vec3f coatColor{1.0f};
    float coatWeight = 0.0f;
    Vec3f sheenColor{0.0f};
    float sheenRoughness = 0.5f;
    float coatIor = 1.5f;
    float coatDarkening = 0.0f;
    float hairDualScatter = 0.0f;
    uint32_t sssMode = 0u;
    Vec3f aovAlb{0.0f};
    float aovRough = 0.0f;
    float aovMetal = 0.0f;
    ClosureTier tier = ClosureTier::kStandard;
};

PBRT_HD ResolvedBuildMaterial ResolveMixAndLayeredCollapse(const GpuMaterial& matIn,
                                                           const GpuMaterialExt* extIn,
                                                           const ClosureBuildParams& params) {
    const GpuMaterial* curMatPtr = &matIn;
    const GpuMaterialExt* curExt = extIn;
    uint32_t curMatId = params.matId;
    const GpuMaterial* layBotOverride = params.layeredBotMat;
    const GpuMaterialExt* layBotExtOverride = params.layeredBotExt;

    constexpr int kMaxLayeredCollapsePasses = 2;
    constexpr int kMaxMixResolveDepth = 4;

    for (int resolvePass = 0; resolvePass < kMaxLayeredCollapsePasses; ++resolvePass) {
        if (static_cast<MaterialType>(curMatPtr->type) == MaterialType::kMix) {
            float uStep = Clamp(params.uMix, 0.0f, 0.999999f);
            for (int mixDepth = 0; mixDepth < kMaxMixResolveDepth &&
                                   static_cast<MaterialType>(curMatPtr->type) == MaterialType::kMix;
                 ++mixDepth) {
                const GpuMaterialExt* mixExt = curExt;
                if (mixExt == nullptr) {
                    mixExt = LookupMaterialExtSafe(params.materials, params.materialExt,
                                                   params.materialCount, curMatId, false);
                }
                if (mixExt == nullptr || params.materials == nullptr) break;
                float wMix = Clamp(mixExt->mixAmount, 0.0f, 1.0f);
                bool pick1 = (uStep < wMix);
                uint32_t nextId = pick1 ? mixExt->mixMatId1 : mixExt->mixMatId0;
                const GpuMaterial* nextMat =
                    LookupMaterialSafe(params.materials, params.materialCount, nextId);
                if (nextMat == nullptr) break;
                uStep = pick1 ? Clamp(uStep / fmaxf(1e-6f, wMix), 0.0f, 0.999999f)
                              : Clamp((uStep - wMix) / fmaxf(1e-6f, 1.0f - wMix), 0.0f, 0.999999f);
                curMatId = nextId;
                curMatPtr = nextMat;
                curExt = LookupMaterialExtSafe(
                    params.materials, params.materialExt, params.materialCount, curMatId,
                    static_cast<MaterialType>(curMatPtr->type) != MaterialType::kMix);
            }
        }

        if (static_cast<MaterialType>(curMatPtr->type) == MaterialType::kLayered &&
            LayeredShouldCollapse(*curMatPtr, fmaxf(1.0f, params.mediumEta1))) {
            const GpuMaterial* botPtr = layBotOverride;
            const GpuMaterialExt* botExt = layBotExtOverride;
            uint32_t botId = curMatPtr->layerBottomMatId;
            if (botPtr == nullptr && botId != kAirMatSentinel) {
                botPtr = LookupMaterialSafe(params.materials, params.materialCount, botId);
                if (botPtr != nullptr) {
                    botExt = LookupMaterialExtSafe(params.materials, params.materialExt,
                                                   params.materialCount, botId);
                }
            } else if (botPtr != nullptr && botExt == nullptr && botId != kAirMatSentinel) {
                botExt = LookupMaterialExtSafe(params.materials, params.materialExt,
                                               params.materialCount, botId);
            }
            if (botPtr != nullptr) {
                curMatId = (botId != kAirMatSentinel) ? botId : curMatId;
                curMatPtr = botPtr;
                curExt = botExt;
                layBotOverride = nullptr;
                layBotExtOverride = nullptr;
                continue;
            }
        }
        break;
    }
    return {curMatPtr, curExt, curMatId};
}

template <typename Sink>
PBRT_HD void EmitTranslucentLobes(const Sink& sink, const GpuMaterial& curMat,
                                  ClosureBuildHeaderState* st) {
    float pRefl = TranslucentReflectProb(curMat);
    float specProb = TranslucentSpecProb(curMat);
    if (specProb > 0.0f) {
        ClosureLobe ls{};
        ls.kind = static_cast<uint8_t>(ClosureLobeKind::kMicrofacetReflect);
        ls.fresnelKind = static_cast<uint8_t>(LobeFresnelKind::kDielectric);
        ls.colorA = curMat.specular;
        ls.weight = 1.0f;
        ls.sampleWeight = specProb;
        ls.roughnessU = curMat.roughness;
        ls.roughnessV = curMat.roughnessV;
        ls.eta = curMat.eta;
        ls.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kNone);
        ls.flags = kLobeFlagReflection | kLobeFlagGlossy;
        PushLobeInto(sink, &st->lobeCount, &st->cFlags, ls);
    }
    uint8_t atten = static_cast<uint8_t>((specProb > 0.0f) ? LobeAttenKind::kDielectricPlastic
                                                           : LobeAttenKind::kNone);
    ClosureLobe lr{};
    lr.kind = static_cast<uint8_t>(ClosureLobeKind::kDiffuseEon);
    lr.attenKind = atten;
    lr.colorA = curMat.albedo;
    lr.colorB = curMat.specular;
    lr.weight = 1.0f;
    lr.sampleWeight = (1.0f - specProb) * pRefl;
    lr.roughnessU = curMat.roughness;
    lr.roughnessV = curMat.roughnessV;
    lr.eta = curMat.eta;
    lr.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kAlbedo);
    lr.flags = kLobeFlagReflection | kLobeFlagDiffuse;
    PushLobeInto(sink, &st->lobeCount, &st->cFlags, lr);

    ClosureLobe lt{};
    lt.kind = static_cast<uint8_t>(ClosureLobeKind::kDiffuseTransmission);
    lt.attenKind = atten;
    lt.colorA = curMat.k;
    lt.colorB = curMat.specular;
    lt.weight = 1.0f;
    lt.sampleWeight = (1.0f - specProb) * (1.0f - pRefl);
    lt.roughnessU = curMat.roughness;
    lt.roughnessV = curMat.roughnessV;
    lt.eta = curMat.eta;
    lt.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kNone);
    lt.flags = kLobeFlagTransmission | kLobeFlagDiffuse;
    PushLobeInto(sink, &st->lobeCount, &st->cFlags, lt);
}

template <typename Sink>
PBRT_HD void EmitPlasticLobes(const Sink& sink, const GpuMaterial& curMat, bool hasIrid,
                              ClosureBuildHeaderState* st) {
    float specProb = GlossySpecProb(curMat);
    uint16_t iridFlag = hasIrid ? kLobeFlagIridescent : kLobeFlagNone;
    ClosureLobe ls{};
    ls.kind = static_cast<uint8_t>(ClosureLobeKind::kMicrofacetReflect);
    ls.fresnelKind = static_cast<uint8_t>(LobeFresnelKind::kDielectric);
    ls.colorA = curMat.specular;
    ls.weight = 1.0f;
    ls.sampleWeight = specProb;
    ls.roughnessU = curMat.roughness;
    ls.roughnessV = curMat.roughnessV;
    ls.eta = curMat.eta;
    ls.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kNone);
    ls.flags = static_cast<uint16_t>(kLobeFlagReflection | kLobeFlagGlossy | iridFlag);
    PushLobeInto(sink, &st->lobeCount, &st->cFlags, ls);

    ClosureLobe ld{};
    ld.kind = static_cast<uint8_t>(ClosureLobeKind::kDiffuseEon);
    ld.attenKind = static_cast<uint8_t>(LobeAttenKind::kDielectricPlastic);
    ld.colorA = curMat.albedo;
    ld.colorB = curMat.specular;
    ld.weight = 1.0f;
    ld.sampleWeight = 1.0f - specProb;
    ld.roughnessU = curMat.roughness;
    ld.roughnessV = curMat.roughnessV;
    ld.eta = curMat.eta;
    ld.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kAlbedo);
    ld.flags = static_cast<uint16_t>(kLobeFlagReflection | kLobeFlagDiffuse | iridFlag);
    PushLobeInto(sink, &st->lobeCount, &st->cFlags, ld);
}

template <typename Sink>
PBRT_HD void EmitSubstrateLobes(const Sink& sink, const GpuMaterial& curMat,
                                ClosureBuildHeaderState* st) {
    float specProb = GlossySpecProb(curMat);
    ClosureLobe ls{};
    ls.kind = static_cast<uint8_t>(ClosureLobeKind::kMicrofacetReflect);
    ls.fresnelKind = static_cast<uint8_t>(LobeFresnelKind::kSubstrateSchlick);
    ls.colorA = curMat.specular;
    ls.weight = 1.0f;
    ls.sampleWeight = specProb;
    ls.roughnessU = curMat.roughness;
    ls.roughnessV = curMat.roughnessV;
    ls.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kNone);
    ls.flags = kLobeFlagReflection | kLobeFlagGlossy;
    PushLobeInto(sink, &st->lobeCount, &st->cFlags, ls);

    ClosureLobe ld{};
    ld.kind = static_cast<uint8_t>(ClosureLobeKind::kSubstrateDiffuse);
    ld.colorA = curMat.albedo;
    ld.colorB = curMat.specular;
    ld.weight = 1.0f;
    ld.sampleWeight = 1.0f - specProb;
    ld.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kAlbedo);
    ld.flags = kLobeFlagReflection | kLobeFlagDiffuse;
    PushLobeInto(sink, &st->lobeCount, &st->cFlags, ld);
}

template <typename Sink>
PBRT_HD void EmitPrincipledOpaqueLobes(const Sink& sink, const GpuMaterial& curMat,
                                       const GpuMaterialExt* curExt,
                                       const PrincipledUberWeights& uw, bool hasIrid,
                                       ClosureBuildHeaderState* st) {
    float cc = Clamp(curMat.clearcoat, 0.0f, 1.0f);
    float ccProb = (cc > 1e-4f) ? Clamp(cc * 0.25f, 0.0f, 0.4f) : 0.0f;
    float shProb = (Luminance(curMat.sheenColor) > 1e-4f)
                       ? Clamp(0.25f * MaxComponent(curMat.sheenColor), 0.05f, 0.35f)
                       : 0.0f;
    bool hasCoat = (ccProb > 0.0f);
    bool hasSheen = (shProb > 0.0f);
    float coatIorVal = 1.5f;
    if (hasCoat) {
        coatIorVal = (curExt != nullptr) ? fmaxf(1.01f, curExt->coatIor) : 1.5f;
        st->coatWeight = cc;
        st->coatIor = coatIorVal;
        st->coatColor = (curExt != nullptr) ? ClampVec(curExt->coatColor, 0.0f, 1.0f) : Vec3f(1.0f);
        st->coatDarkening = (curExt != nullptr) ? Clamp(curExt->coatDarkening, 0.0f, 1.0f) : 0.0f;
    }
    if (hasSheen) {
        st->sheenColor = curMat.sheenColor;
        st->sheenRoughness = curMat.sheenRoughness;
    }

    float specProb = Clamp(0.5f + 0.4f * uw.mEff, 0.15f, 0.95f);
    float specFac = Clamp(curMat.specularFactor, 0.0f, 1.0f);
    float tintFac = (curExt != nullptr) ? Clamp(curExt->specularTintFactor, 0.0f, 1.0f) : 1.0f;
    float diffSplitScale = (1.0f - uw.dtW) * (1.0f - 0.5f * uw.sssW);
    float wBaseProb = uw.opaqueProb * (1.0f - ccProb) * (1.0f - shProb);
    float wSampleDiff = wBaseProb * (1.0f - specProb);
    float wSampleSpec = wBaseProb * specProb;
    uint16_t underFlags = static_cast<uint16_t>((hasSheen ? kLobeFlagUnderSheen : kLobeFlagNone) |
                                                (hasCoat ? kLobeFlagUnderCoat : kLobeFlagNone) |
                                                (hasIrid ? kLobeFlagIridescent : kLobeFlagNone));

    if (wSampleDiff > 0.0f || (uw.remWeight * (1.0f - uw.mEff) * diffSplitScale) > 0.0f) {
        ClosureLobe ld{};
        ld.kind = static_cast<uint8_t>(ClosureLobeKind::kDiffuseEon);
        ld.attenKind = static_cast<uint8_t>(LobeAttenKind::kPrincipledDiel);
        ld.colorA = curMat.albedo;
        ld.colorB = curMat.specular;
        ld.weight = uw.remWeight * (1.0f - uw.mEff) * Clamp(diffSplitScale, 0.0f, 1.0f);
        ld.sampleWeight = wSampleDiff;
        ld.roughnessU = curMat.roughness;
        ld.roughnessV = curMat.roughnessV;
        ld.eta = curMat.eta;
        ld.param0 = uw.mEff;
        ld.param1 = specFac;
        ld.param2 = tintFac;
        ld.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kAlbedo);
        ld.flags = static_cast<uint16_t>(kLobeFlagReflection | kLobeFlagDiffuse | underFlags);
        PushLobeInto(sink, &st->lobeCount, &st->cFlags, ld);
    }

    ClosureLobe ls{};
    ls.kind = static_cast<uint8_t>(ClosureLobeKind::kMicrofacetReflect);
    ls.fresnelKind = static_cast<uint8_t>(LobeFresnelKind::kPrincipledF82);
    ls.colorA = curMat.albedo;
    ls.colorB = curMat.specular;
    ls.weight = uw.remWeight;
    ls.sampleWeight = wSampleSpec;
    ls.roughnessU = curMat.roughness;
    ls.roughnessV = curMat.roughnessV;
    ls.eta = curMat.eta;
    ls.param0 = uw.mEff;
    ls.param1 = specFac;
    ls.param2 = tintFac;
    ls.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kAlbedo);
    ls.flags = static_cast<uint16_t>(kLobeFlagReflection | kLobeFlagGlossy | underFlags);
    PushLobeInto(sink, &st->lobeCount, &st->cFlags, ls);

    if (hasSheen) {
        ClosureLobe lsh{};
        lsh.kind = static_cast<uint8_t>(ClosureLobeKind::kSheenLtc);
        lsh.colorA = curMat.sheenColor;
        lsh.weight = uw.remWeight;
        lsh.sampleWeight = uw.opaqueProb * (1.0f - ccProb) * shProb;
        lsh.roughnessU = curMat.sheenRoughness;
        lsh.roughnessV = curMat.sheenRoughness;
        lsh.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kNone);
        lsh.flags = static_cast<uint16_t>(kLobeFlagReflection | kLobeFlagGlossy | kLobeFlagSheen |
                                          (hasCoat ? kLobeFlagUnderCoat : kLobeFlagNone));
        PushLobeInto(sink, &st->lobeCount, &st->cFlags, lsh);
    }

    if (hasCoat) {
        float axC = 0.0f;
        float ayC = 0.0f;
        ComputeClearcoatAlpha(curMat.clearcoatRoughness, curExt, &axC, &ayC);
        ClosureLobe lcc{};
        lcc.kind = static_cast<uint8_t>(ClosureLobeKind::kClearcoat);
        lcc.fresnelKind = static_cast<uint8_t>(LobeFresnelKind::kDielectric);
        lcc.colorA = Vec3f(1.0f);
        lcc.weight = uw.remWeight * cc;
        lcc.sampleWeight = uw.opaqueProb * ccProb;
        lcc.roughnessU = sqrtf(fmaxf(1e-6f, axC));
        lcc.roughnessV = sqrtf(fmaxf(1e-6f, ayC));
        lcc.eta = coatIorVal;
        lcc.param0 = cc;
        lcc.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kNone);
        lcc.flags = kLobeFlagReflection | kLobeFlagGlossy | kLobeFlagCoat;
        PushLobeInto(sink, &st->lobeCount, &st->cFlags, lcc);
    }
}

template <typename Sink>
PBRT_HD void EmitPrincipledLobes(const Sink& sink, const GpuMaterial& curMat,
                                 const GpuMaterialExt* curExt, bool isSmooth, bool isThinWalled,
                                 bool hasIrid, ClosureBuildHeaderState* st) {
    PrincipledUberWeights uw{};
    bool isUber = (curExt != nullptr) &&
                  (curExt->transmissionWeight > 1e-5f || curExt->subsurfaceWeight > 1e-5f ||
                   curExt->diffuseTransmissionWeight > 1e-5f);
    if (isUber) {
        uw = ComputePrincipledUberWeights(curMat, *curExt);
    } else {
        uw.remWeight = 1.0f;
        uw.opaqueProb = 1.0f;
        uw.mEff = Clamp(curMat.metallic, 0.0f, 1.0f);
    }
    st->opaqueScale = uw.remWeight;
    st->aovMetal = Clamp(curMat.metallic, 0.0f, 1.0f);

    if (uw.remWeight > 1e-5f) {
        EmitPrincipledOpaqueLobes(sink, curMat, curExt, uw, hasIrid, st);
    }
    if (uw.glassWeight > 1e-5f) {
        PushLobeInto(sink, &st->lobeCount, &st->cFlags,
                     MakeGlassClosureLobe(curMat, uw.glassWeight, isSmooth, isThinWalled, hasIrid));
    }

    float transWeightSum = ((uw.sssTransProb > 1e-5f) ? uw.sssTransProb : 0.0f) +
                           ((uw.dtTransWeight > 1e-5f) ? uw.dtTransWeight : 0.0f);
    float specFac = Clamp(curMat.specularFactor, 0.0f, 1.0f);
    auto pushDiffTrans = [&](const Vec3f& colorA, float weight, LobeSpdSlot slot) {
        ClosureLobe lt{};
        lt.kind = static_cast<uint8_t>(ClosureLobeKind::kDiffuseTransmission);
        lt.attenKind = static_cast<uint8_t>(LobeAttenKind::kPrincipledDiel);
        lt.colorA = colorA;
        lt.colorB = curMat.specular;
        lt.weight = weight;
        lt.sampleWeight = (transWeightSum > 1e-8f) ? (uw.diffTransProb * (weight / transWeightSum))
                                                   : uw.diffTransProb;
        lt.roughnessU = curMat.roughness;
        lt.roughnessV = curMat.roughnessV;
        lt.eta = curMat.eta;
        lt.param1 = specFac;
        lt.spdSlot = static_cast<uint8_t>(slot);
        lt.flags = kLobeFlagTransmission | kLobeFlagDiffuse;
        PushLobeInto(sink, &st->lobeCount, &st->cFlags, lt);
    };
    if (uw.sssTransProb > 1e-5f) {
        pushDiffTrans(curMat.albedo, uw.sssTransProb, LobeSpdSlot::kAlbedo);
    }
    if (uw.dtTransWeight > 1e-5f && curExt != nullptr) {
        pushDiffTrans(curExt->diffuseTransmissionColor, uw.dtTransWeight, LobeSpdSlot::kNone);
    }
}

template <typename Sink>
PBRT_HD void EmitSpecialMaterialLobe(const Sink& sink, MaterialType type, const GpuMaterial& curMat,
                                     const GpuMaterialExt* curExt, const ClosureBuildParams& params,
                                     bool hasIrid, ClosureBuildHeaderState* st) {
    st->tier = ClosureTier::kSpecial;
    if (type == MaterialType::kSubsurface) {
        st->sssMode = (curExt != nullptr) ? curExt->sssMode : 0u;
        float sssScale = (curExt != nullptr) ? fmaxf(0.0f, curExt->sssScale) : 1.0f;
        ClosureLobe l{};
        l.kind = static_cast<uint8_t>(ClosureLobeKind::kSubsurface);
        l.colorA = curMat.albedo;
        l.colorB = curMat.sssMeanFreePath * sssScale;
        l.weight = 1.0f;
        l.sampleWeight = 1.0f;
        l.roughnessU = curMat.roughness;
        l.roughnessV = curMat.roughnessV;
        l.eta = curMat.eta;
        l.param0 = curMat.sssAnisotropy;
        l.param1 = (curExt != nullptr) ? Clamp(curExt->sssDwivediWeight, 0.0f, 1.0f) : 0.5f;
        l.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kAlbedo);
        l.flags = kLobeFlagReflection | kLobeFlagDiffuse | kLobeFlagSubsurface;
        PushLobeInto(sink, &st->lobeCount, &st->cFlags, l);
        st->cFlags |= kClosureFlagSubsurface;
        st->aovRough = Clamp(curMat.roughness, 0.0f, 1.0f);
        return;
    }
    if (type == MaterialType::kHair) {
        st->hairDualScatter =
            (curExt != nullptr) ? Clamp(curExt->hairDualScatter, 0.0f, 1.0f) : 0.0f;
        ClosureLobe l{};
        l.kind = static_cast<uint8_t>(ClosureLobeKind::kHair);
        l.colorA = ResolveHairSigmaA(curMat, curExt);
        l.weight = 1.0f;
        l.sampleWeight = 1.0f;
        l.roughnessU = curMat.hairLongRough;
        l.roughnessV = curMat.hairAziRough;
        l.eta = curMat.eta;
        l.param0 = (curExt != nullptr) ? curExt->hairCuticleAngle : 2.0f;
        l.param1 = (curExt != nullptr) ? curExt->hairMedullaWeight : 0.0f;
        l.param2 = (curExt != nullptr) ? curExt->hairMedullaRadius : 0.5f;
        l.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kNone);
        l.flags = kLobeFlagReflection | kLobeFlagTransmission | kLobeFlagGlossy;
        PushLobeInto(sink, &st->lobeCount, &st->cFlags, l);
        st->cFlags |= kClosureFlagHair;
        st->aovRough = Clamp(0.5f * (curMat.hairLongRough + curMat.hairAziRough), 0.0f, 1.0f);
        return;
    }

    st->specialSubMatId = curMat.layerBottomMatId;
    bool botMayTransmit = true;
    const GpuMaterial* botPtr = params.layeredBotMat;
    const GpuMaterialExt* botExt = params.layeredBotExt;
    if (botPtr == nullptr && curMat.layerBottomMatId != kAirMatSentinel) {
        botPtr =
            LookupMaterialSafe(params.materials, params.materialCount, curMat.layerBottomMatId);
        if (botPtr != nullptr) {
            botExt = LookupMaterialExtSafe(params.materials, params.materialExt,
                                           params.materialCount, curMat.layerBottomMatId);
        }
    }
    if (botPtr != nullptr && static_cast<MaterialType>(botPtr->type) != MaterialType::kLayered) {
        botMayTransmit = IsLeafBottomTransmissive(*botPtr, botExt);
    }
    ClosureLobe l{};
    l.kind = static_cast<uint8_t>(ClosureLobeKind::kLayered);
    l.colorA = curMat.albedo;
    l.colorB = Max(curMat.attenuationSigma, Vec3f(0.0f));
    l.weight = 1.0f;
    l.sampleWeight = 1.0f;
    l.roughnessU = curMat.roughness;
    l.roughnessV = curMat.roughnessV;
    l.eta = curMat.eta;
    l.param0 = curMat.layerThickness;
    l.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kNone);
    l.flags = static_cast<uint16_t>(kLobeFlagReflection | kLobeFlagGlossy |
                                    (botMayTransmit ? kLobeFlagTransmission : kLobeFlagNone) |
                                    (hasIrid ? kLobeFlagIridescent : kLobeFlagNone));
    PushLobeInto(sink, &st->lobeCount, &st->cFlags, l);
    st->cFlags |= kClosureFlagLayered;
}

template <bool kAllowSpecial, typename Sink>
PBRT_HD void BuildClosureIntoSink(const Sink& sink, const GpuMaterial& matIn,
                                  const GpuMaterialExt* extIn, const ClosureBuildParams& params) {
    ResolvedBuildMaterial resolved{&matIn, extIn, params.matId};
    if constexpr (kAllowSpecial) {
        resolved = ResolveMixAndLayeredCollapse(matIn, extIn, params);
    }

    const GpuMaterial& curMat = *resolved.mat;
    const GpuMaterialExt* curExt = resolved.ext;
    auto type = static_cast<MaterialType>(curMat.type);

    ClosureBuildHeaderState st{};
    bool isThinWalled = ((curMat.flags & kMatFlagThinWalled) != 0u) || params.forceThinWalled;
    if (isThinWalled) st.cFlags |= kClosureFlagThinWalled;
    if ((curMat.flags & kMatFlagUnlit) != 0u) st.cFlags |= kClosureFlagUnlit;
    if ((curMat.flags & kMatFlagHoldout) != 0u) st.cFlags |= kClosureFlagHoldout;
    if ((curMat.flags & kMatFlagShadowCatcher) != 0u) st.cFlags |= kClosureFlagShadowCatcher;
    if ((curMat.flags & kMatFlagSingleSided) != 0u) st.cFlags |= kClosureFlagSingleSided;
    if ((curMat.flags & kMatFlagDoubleSided) != 0u) st.cFlags |= kClosureFlagDoubleSided;
    if (curMat.dispersionAbbe > 0.0f) st.cFlags |= kClosureFlagDispersive;
    if (curMat.iridescence > 1e-4f) st.cFlags |= kClosureFlagIridescent;

    st.sheenRoughness = curMat.sheenRoughness;
    st.aovAlb = ClampVec(curMat.albedo, 0.0f, 1.0f);
    st.aovRough = Clamp(0.5f * (curMat.roughness + curMat.roughnessV), 0.0f, 1.0f);

    bool hasIrid = (curMat.iridescence > 1e-4f);
    bool isSmooth = (curMat.roughness < 0.005f && curMat.roughnessV < 0.005f);

    switch (type) {
    case MaterialType::kMatte:
    case MaterialType::kMix: {
        ClosureLobe l{};
        l.kind = static_cast<uint8_t>(ClosureLobeKind::kDiffuseEon);
        l.colorA = curMat.albedo;
        l.weight = 1.0f;
        l.sampleWeight = 1.0f;
        l.roughnessU = curMat.roughness;
        l.roughnessV = curMat.roughnessV;
        l.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kAlbedo);
        l.flags = kLobeFlagReflection | kLobeFlagDiffuse;
        PushLobeInto(sink, &st.lobeCount, &st.cFlags, l);
        st.aovRough = Clamp(curMat.roughness, 0.0f, 1.0f);
        break;
    }
    case MaterialType::kTranslucent:
        EmitTranslucentLobes(sink, curMat, &st);
        break;
    case MaterialType::kMirror: {
        ClosureLobe l{};
        l.kind = static_cast<uint8_t>(isSmooth ? ClosureLobeKind::kDeltaReflect
                                               : ClosureLobeKind::kMicrofacetReflect);
        l.fresnelKind = static_cast<uint8_t>(LobeFresnelKind::kPerfect);
        l.colorA = curMat.specular;
        l.weight = 1.0f;
        l.sampleWeight = 1.0f;
        l.roughnessU = curMat.roughness;
        l.roughnessV = curMat.roughnessV;
        l.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kNone);
        l.flags = static_cast<uint16_t>(kLobeFlagReflection |
                                        (isSmooth ? kLobeFlagDelta : kLobeFlagGlossy));
        PushLobeInto(sink, &st.lobeCount, &st.cFlags, l);
        if (MaxComponent(st.aovAlb) <= 0.0f) {
            st.aovAlb = ClampVec(curMat.specular, 0.0f, 1.0f);
        }
        st.aovMetal = 1.0f;
        break;
    }
    case MaterialType::kMetal: {
        ClosureLobe l{};
        l.kind = static_cast<uint8_t>(isSmooth ? ClosureLobeKind::kDeltaReflect
                                               : ClosureLobeKind::kMicrofacetReflect);
        l.fresnelKind = static_cast<uint8_t>(LobeFresnelKind::kConductor);
        l.colorA = curMat.specular;
        l.colorB = curMat.k;
        l.weight = 1.0f;
        l.sampleWeight = 1.0f;
        l.roughnessU = curMat.roughness;
        l.roughnessV = curMat.roughnessV;
        l.spdSlot = static_cast<uint8_t>(LobeSpdSlot::kConductorEtaK);
        l.flags = static_cast<uint16_t>(kLobeFlagReflection |
                                        (isSmooth ? kLobeFlagDelta : kLobeFlagGlossy) |
                                        (hasIrid ? kLobeFlagIridescent : kLobeFlagNone));
        PushLobeInto(sink, &st.lobeCount, &st.cFlags, l);
        st.aovMetal = 1.0f;
        break;
    }
    case MaterialType::kGlass:
        PushLobeInto(sink, &st.lobeCount, &st.cFlags,
                     MakeGlassClosureLobe(curMat, 1.0f, isSmooth, isThinWalled, hasIrid));
        st.opaqueScale = 0.0f;
        break;
    case MaterialType::kPlastic:
        EmitPlasticLobes(sink, curMat, hasIrid, &st);
        break;
    case MaterialType::kSubstrate:
        EmitSubstrateLobes(sink, curMat, &st);
        break;
    case MaterialType::kPrincipled:
        EmitPrincipledLobes(sink, curMat, curExt, isSmooth, isThinWalled, hasIrid, &st);
        break;
    case MaterialType::kInterface: {
        ClosureLobe l{};
        l.kind = static_cast<uint8_t>(ClosureLobeKind::kInterface);
        l.colorA = Vec3f(1.0f);
        l.weight = 1.0f;
        l.sampleWeight = 1.0f;
        l.eta = 1.0f;
        l.flags = kLobeFlagTransmission | kLobeFlagDelta | kLobeFlagInterface;
        PushLobeInto(sink, &st.lobeCount, &st.cFlags, l);
        st.cFlags |= kClosureFlagInterface;
        st.opaqueScale = 0.0f;
        st.aovRough = 0.0f;
        break;
    }
    case MaterialType::kSubsurface:
    case MaterialType::kHair:
    case MaterialType::kLayered:
        if constexpr (kAllowSpecial) {
            EmitSpecialMaterialLobe(sink, type, curMat, curExt, params, hasIrid, &st);
        }
        break;
    }

    float mediumEta1 = fmaxf(1e-4f, params.mediumEta1);
    float iridClamped = Clamp(curMat.iridescence, 0.0f, 1.0f);
    float coatBaseAlbLum = Clamp(Luminance(curMat.albedo), 0.0f, 1.0f);
    Vec3f emission =
        ((curMat.flags & kMatFlagUnlit) != 0u)
            ? curMat.albedo
            : ((curExt != nullptr) ? (curExt->emissionColor * curExt->emissionScale) : Vec3f(0.0f));
    sink.StoreHeader(st.cFlags, resolved.matId, curMat.dielectricPriority, st.specialSubMatId,
                     params.etaIOverride, params.etaTOverride, mediumEta1, curMat.dispersionAbbe,
                     iridClamped, curMat.iridescenceIor, curMat.iridescenceThicknessNm,
                     st.opaqueScale, st.coatColor, st.coatWeight, st.sheenColor, st.sheenRoughness,
                     st.coatIor, st.coatDarkening, coatBaseAlbLum, st.hairDualScatter, params.hairH,
                     st.sssMode, st.aovRough, st.aovMetal, st.aovAlb, st.tier, st.lobeCount,
                     emission);
}

} // namespace closure_detail

template <bool kAllowSpecial = true>
PBRT_D void BuildClosureIntoSoA(uint4* __restrict__ closureVecs, uint32_t capacity, uint32_t slot,
                                const GpuMaterial& mat, const GpuMaterialExt* ext = nullptr,
                                const ClosureBuildParams& params = ClosureBuildParams{}) {
    closure_detail::ClosureSoASink sink{closureVecs + slot, static_cast<size_t>(capacity)};
    closure_detail::BuildClosureIntoSink<kAllowSpecial>(sink, mat, ext, params);
}

PBRT_HD SurfaceClosure
BuildClosureFromMaterial(const GpuMaterial& mat, const GpuMaterialExt* ext = nullptr,
                         const ClosureBuildParams& params = ClosureBuildParams{}) {
    SurfaceClosure c{};
    closure_detail::ClosureLocalSink sink{&c};
    closure_detail::BuildClosureIntoSink<true>(sink, mat, ext, params);
    return c;
}

} // namespace pbrt
