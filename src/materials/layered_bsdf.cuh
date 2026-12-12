#pragma once

#include "core/math.cuh"
#include "materials/bsdf_eval.cuh"
#include "materials/material.cuh"
#include "materials/microfacet.cuh"

namespace pbrt {

constexpr int kDefaultLayeredSamples = 1;
constexpr int kDefaultLayeredMaxDepth = 8;

struct LayeredEvalCtx {
    const GpuMaterial* topMat = nullptr;
    const GpuMaterial* botMat = nullptr;
    const GpuMaterialExt* botExt = nullptr;
    const float* dielectricELut = nullptr;
    const float* dielectricEAvgLut = nullptr;
    const float* sheenLtcLut = nullptr;
    const GpuMaterial* innerBotMat = nullptr;
    float eta1 = 1.0f;
    int nSamples = kDefaultLayeredSamples;
    int maxDepth = kDefaultLayeredMaxDepth;
};

PBRT_HD uint32_t MixLayeredSeed(uint32_t x) {
    uint32_t h = HashU32(x);
    return (h != 0u) ? h : 0x9E3779B9u;
}

struct LayeredRng {
    uint32_t state;

    PBRT_HD explicit LayeredRng(uint32_t seed) : state(MixLayeredSeed(seed)) {}

    PBRT_HD uint32_t NextU32() {
        uint32_t x = state;
        x ^= x << 13u;
        x ^= x >> 17u;
        x ^= x << 5u;
        state = x;
        return x;
    }

    PBRT_HD float NextFloat() { return static_cast<float>(NextU32() >> 8u) * (1.0f / 16777216.0f); }

    PBRT_HD Vec2f Next2D() { return Vec2f(NextFloat(), NextFloat()); }
};

PBRT_HD bool LayeredShouldCollapse(const GpuMaterial& topMat, float eta1) {
    float etaI = fmaxf(1.0f, eta1);
    float etaT = fmaxf(1.0f, topMat.eta);
    return topMat.layerThickness <= 1e-6f && fabsf(etaT - etaI) <= 1e-4f &&
           topMat.iridescence <= 1e-4f;
}

PBRT_HD bool IsLayeredTopSmooth(const GpuMaterial& topMat, float eta1, float eta2) {
    bool matchedIor = (fabsf(eta2 - eta1) <= 1e-4f);
    bool hasIrid = (topMat.iridescence > 1e-4f);
    return (matchedIor && !hasIrid) || (topMat.roughness < 0.005f && topMat.roughnessV < 0.005f);
}

PBRT_HD Vec3f LayeredTransmittance(const Vec3f& sigmaA, float thickness, float absCosTheta) {
    if (thickness <= 1e-7f || (sigmaA.x <= 1e-7f && sigmaA.y <= 1e-7f && sigmaA.z <= 1e-7f)) {
        return Vec3f(1.0f);
    }
    float dist = thickness / fmaxf(0.05f, absCosTheta);
    return Vec3f(expf(-fmaxf(0.0f, sigmaA.x) * dist), expf(-fmaxf(0.0f, sigmaA.y) * dist),
                 expf(-fmaxf(0.0f, sigmaA.z) * dist));
}

PBRT_HD GpuMaterial MakeLayeredTopDielectric(const GpuMaterial& topMat, float eta2,
                                             bool thinWalledOverride) {
    GpuMaterial g{};
    InitDefaultMaterialFields(&g);
    g.type = static_cast<uint32_t>(MaterialType::kGlass);
    g.category = static_cast<uint32_t>(MaterialCategory::kGlassMirror);
    g.albedo = Vec3f(1.0f);
    g.specular = Vec3f(1.0f);
    g.roughness = topMat.roughness;
    g.roughnessV = topMat.roughnessV;
    g.eta = eta2;
    g.iridescence = topMat.iridescence;
    g.iridescenceIor = topMat.iridescenceIor;
    g.iridescenceThicknessNm = topMat.iridescenceThicknessNm;
    if (thinWalledOverride) g.flags |= kMatFlagThinWalled;
    return g;
}

PBRT_HD Vec3f EvalLayeredTopFresnelRGB(float cosTheta, float etaI, float etaT,
                                       const GpuMaterial& topMat) {
    if (fabsf(etaI - etaT) <= 1e-4f && topMat.iridescence <= 1e-4f) {
        return Vec3f(0.0f);
    }
    float fDiel = FresnelDielectric(cosTheta, etaI, etaT);
    if (topMat.iridescence <= 1e-4f) {
        return Vec3f(fDiel);
    }
    Vec3f fIrid = EvalThinFilmDielectricRGB(cosTheta, etaI, topMat.iridescenceIor, etaT,
                                            topMat.iridescenceThicknessNm);
    return ClampVec(Lerp(Clamp(topMat.iridescence, 0.0f, 1.0f), Vec3f(fDiel), fIrid), 0.0f, 1.0f);
}

PBRT_HD_NOINLINE float4 EvalLayeredTopInterfacePacked(const GpuMaterial* topMat, float eta1,
                                                      float eta2, Vec3f wo, Vec3f wi,
                                                      const float* dielectricELut,
                                                      const float* dielectricEAvgLut) {
    if (IsLayeredTopSmooth(*topMat, eta1, eta2)) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    bool entering = (wo.z > 0.0f);
    float etaI = entering ? eta1 : eta2;
    float etaT = entering ? eta2 : eta1;
    bool matchedIor = (fabsf(etaI - etaT) <= 1e-4f);
    GpuMaterial topGlass = MakeLayeredTopDielectric(*topMat, eta2, matchedIor);
    float pdf = 0.0f;
    Vec3f f =
        EvalGlassMirrorBSDF(topGlass, wo, wi, &pdf, etaI, etaT, dielectricELut, dielectricEAvgLut);
    return make_float4(f.x, f.y, f.z, pdf);
}

PBRT_HD Vec3f EvalLayeredTopInterface(const GpuMaterial& topMat, float eta1, float eta2,
                                      const Vec3f& wo, const Vec3f& wi, float* pdfOut,
                                      const float* dielectricELut, const float* dielectricEAvgLut) {
    float4 r = EvalLayeredTopInterfacePacked(&topMat, eta1, eta2, wo, wi, dielectricELut,
                                             dielectricEAvgLut);
    if (pdfOut != nullptr) *pdfOut = r.w;
    return Vec3f(r.x, r.y, r.z);
}

PBRT_HD_NOINLINE BSDFSample SampleLayeredTopInterface(const GpuMaterial* topMat, float eta1,
                                                      float eta2, Vec3f wo, Vec2f u, float uChoice,
                                                      const float* dielectricELut,
                                                      const float* dielectricEAvgLut) {
    BSDFSample s;
    if (fabsf(wo.z) < 1e-6f) return s;
    bool entering = (wo.z > 0.0f);
    float etaI = entering ? eta1 : eta2;
    float etaT = entering ? eta2 : eta1;
    bool matchedIor = (fabsf(etaI - etaT) <= 1e-4f);
    if (matchedIor && topMat->iridescence <= 1e-4f) {
        s.wiLocal = -wo;
        s.f = Vec3f(1.0f / fmaxf(1e-6f, fabsf(s.wiLocal.z)));
        s.pdf = 1.0f;
        s.isDelta = true;
        s.isTransmission = true;
        s.valid = true;
        return s;
    }
    GpuMaterial topGlass = MakeLayeredTopDielectric(*topMat, eta2, matchedIor);
    return SampleGlassMirrorBSDF(topGlass, wo, u, uChoice, etaI, etaT, dielectricELut,
                                 dielectricEAvgLut);
}

PBRT_HD bool IsLeafBottomTransmissive(const GpuMaterial& botMat, const GpuMaterialExt* botExt) {
    auto bType = static_cast<MaterialType>(botMat.type);
    if (bType == MaterialType::kGlass || bType == MaterialType::kTranslucent ||
        bType == MaterialType::kInterface) {
        return true;
    }
    if (bType == MaterialType::kPrincipled && botExt != nullptr &&
        (botExt->transmissionWeight > 1e-5f || botExt->subsurfaceWeight > 1e-5f ||
         botExt->diffuseTransmissionWeight > 1e-5f)) {
        return true;
    }
    return false;
}

PBRT_HD bool IsLeafBottomPureDelta(const GpuMaterial& botMat) {
    auto bType = static_cast<MaterialType>(botMat.type);
    if (bType == MaterialType::kMirror || bType == MaterialType::kInterface) return true;
    if ((bType == MaterialType::kMetal || bType == MaterialType::kGlass) &&
        botMat.roughness < 0.005f && botMat.roughnessV < 0.005f) {
        return true;
    }
    return false;
}

PBRT_HD_NOINLINE float4 EvalLeafBottomBSDFPacked(const LayeredEvalCtx* ctx, Vec3f wo, Vec3f wi,
                                                 float eta2) {
    const GpuMaterial& botMat = *ctx->botMat;
    auto bType = static_cast<MaterialType>(botMat.type);
    if (bType == MaterialType::kMirror || bType == MaterialType::kInterface) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float pdf = 0.0f;
    Vec3f f(0.0f);
    if (bType == MaterialType::kGlass) {
        bool entering = (wo.z > 0.0f);
        float bEta = fmaxf(1.0f, botMat.eta);
        float bEtaI = entering ? eta2 : bEta;
        float bEtaT = entering ? bEta : eta2;
        bool matched = (fabsf(bEtaI - bEtaT) <= 1e-4f);
        if (matched && botMat.iridescence <= 1e-4f) {
            return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        GpuMaterial gMat = botMat;
        if (matched) gMat.flags |= kMatFlagThinWalled;
        f = EvalGlassMirrorBSDF(gMat, wo, wi, &pdf, bEtaI, bEtaT, ctx->dielectricELut,
                                ctx->dielectricEAvgLut);
    } else if (bType == MaterialType::kMatte || bType == MaterialType::kTranslucent) {
        f = EvalMatteBSDF(botMat, wo, wi, &pdf);
    } else if (bType == MaterialType::kPrincipled && ctx->botExt != nullptr &&
               (ctx->botExt->transmissionWeight > 1e-5f || ctx->botExt->subsurfaceWeight > 1e-5f ||
                ctx->botExt->diffuseTransmissionWeight > 1e-5f)) {
        bool entering = (wo.z > 0.0f);
        float bEta = fmaxf(1.0f, botMat.eta);
        float bEtaI = entering ? eta2 : bEta;
        float bEtaT = entering ? bEta : eta2;
        f = EvalPrincipledUberBSDF(botMat, *ctx->botExt, wo, wi, &pdf, bEtaI, bEtaT,
                                   ctx->dielectricELut, ctx->dielectricEAvgLut, ctx->sheenLtcLut,
                                   eta2);
    } else if (bType == MaterialType::kMetal || bType == MaterialType::kPlastic ||
               bType == MaterialType::kSubstrate || bType == MaterialType::kPrincipled) {
        f = EvalGlossyBSDF(botMat, wo, wi, &pdf, ctx->botExt, ctx->sheenLtcLut, 1.0f, eta2);
    } else {
        f = EvalMatteBSDF(botMat, wo, wi, &pdf);
    }
    return make_float4(f.x, f.y, f.z, pdf);
}

PBRT_HD_NOINLINE BSDFSample SampleLeafBottomBSDFCtx(const LayeredEvalCtx* ctx, Vec3f wo, Vec2f u,
                                                    float uChoice, float eta2) {
    const GpuMaterial& botMat = *ctx->botMat;
    auto bType = static_cast<MaterialType>(botMat.type);
    if (bType == MaterialType::kMirror) {
        return SampleGlassMirrorBSDF(botMat, wo, u, uChoice);
    }
    if (bType == MaterialType::kInterface) {
        return SampleInterfaceBSDF(wo);
    }
    if (bType == MaterialType::kGlass) {
        bool entering = (wo.z > 0.0f);
        float bEta = fmaxf(1.0f, botMat.eta);
        float bEtaI = entering ? eta2 : bEta;
        float bEtaT = entering ? bEta : eta2;
        bool matched = (fabsf(bEtaI - bEtaT) <= 1e-4f);
        if (matched && botMat.iridescence <= 1e-4f) {
            BSDFSample s;
            if (fabsf(wo.z) < 1e-6f) return s;
            s.wiLocal = -wo;
            s.f = botMat.albedo / fmaxf(1e-6f, fabsf(s.wiLocal.z));
            s.pdf = 1.0f;
            s.isDelta = true;
            s.isTransmission = true;
            s.valid = true;
            return s;
        }
        GpuMaterial gMat = botMat;
        if (matched) gMat.flags |= kMatFlagThinWalled;
        return SampleGlassMirrorBSDF(gMat, wo, u, uChoice, bEtaI, bEtaT, ctx->dielectricELut,
                                     ctx->dielectricEAvgLut);
    }
    if (bType == MaterialType::kMatte || bType == MaterialType::kTranslucent) {
        return SampleMatteBSDF(botMat, wo, u, uChoice);
    }
    if (bType == MaterialType::kPrincipled && ctx->botExt != nullptr &&
        (ctx->botExt->transmissionWeight > 1e-5f || ctx->botExt->subsurfaceWeight > 1e-5f ||
         ctx->botExt->diffuseTransmissionWeight > 1e-5f)) {
        bool entering = (wo.z > 0.0f);
        float bEta = fmaxf(1.0f, botMat.eta);
        float bEtaI = entering ? eta2 : bEta;
        float bEtaT = entering ? bEta : eta2;
        return SamplePrincipledUberBSDF(botMat, *ctx->botExt, wo, u, uChoice, bEtaI, bEtaT,
                                        ctx->dielectricELut, ctx->dielectricEAvgLut,
                                        ctx->sheenLtcLut, eta2);
    }
    if (bType == MaterialType::kMetal || bType == MaterialType::kPlastic ||
        bType == MaterialType::kSubstrate || bType == MaterialType::kPrincipled) {
        return SampleGlossyBSDF(botMat, wo, u, uChoice, ctx->botExt, ctx->sheenLtcLut, eta2);
    }
    return SampleMatteBSDF(botMat, wo, u, uChoice);
}

PBRT_HD BSDFSample SampleLeafBottomBSDF(const GpuMaterial& botMat, const Vec3f& wo, const Vec2f& u,
                                        float uChoice, float eta2, const GpuMaterialExt* botExt,
                                        const float* dielectricELut, const float* dielectricEAvgLut,
                                        const float* sheenLtcLut) {
    LayeredEvalCtx ctx{};
    ctx.botMat = &botMat;
    ctx.botExt = botExt;
    ctx.dielectricELut = dielectricELut;
    ctx.dielectricEAvgLut = dielectricEAvgLut;
    ctx.sheenLtcLut = sheenLtcLut;
    return SampleLeafBottomBSDFCtx(&ctx, wo, u, uChoice, eta2);
}

PBRT_HD GpuMaterial ResolveLayeredInnerBottom(const GpuMaterial& botMat,
                                              const GpuMaterial* allMaterials) {
    if (allMaterials != nullptr && botMat.layerBottomMatId != 0xFFFFFFFFu) {
        GpuMaterial inner = allMaterials[botMat.layerBottomMatId];
        if (static_cast<MaterialType>(inner.type) != MaterialType::kLayered) {
            return inner;
        }
        return MakeMatteMaterial(inner.albedo);
    }
    return MakeMatteMaterial(botMat.albedo);
}

PBRT_HD const GpuMaterial* ResolveLayeredInnerBottomPtr(const GpuMaterial& botMat,
                                                        const GpuMaterial* allMaterials,
                                                        GpuMaterial* fallbackStorage) {
    if (allMaterials != nullptr && botMat.layerBottomMatId != 0xFFFFFFFFu) {
        const GpuMaterial& inner = allMaterials[botMat.layerBottomMatId];
        if (static_cast<MaterialType>(inner.type) != MaterialType::kLayered) {
            return &inner;
        }
        *fallbackStorage = MakeMatteMaterial(inner.albedo);
        return fallbackStorage;
    }
    *fallbackStorage = MakeMatteMaterial(botMat.albedo);
    return fallbackStorage;
}

// Forward declarations for non-recursive level-0 (leaf bottom) layered core
PBRT_HD_NOINLINE float PdfLayeredLevel0(const LayeredEvalCtx* ctx, Vec3f wo, Vec3f wi);
PBRT_HD_NOINLINE float4 EvalLayeredLevel0(const LayeredEvalCtx* ctx, Vec3f wo, Vec3f wi,
                                          uint32_t seed);
PBRT_HD_NOINLINE BSDFSample SampleLayeredLevel0(const LayeredEvalCtx* ctx, Vec3f wo, Vec2f u,
                                                float uChoice, uint32_t seed);

template <int kNestLevel> PBRT_HD bool IsLayeredBottomTransmissiveCtx(const LayeredEvalCtx* ctx) {
    const GpuMaterial& botMat = *ctx->botMat;
    if constexpr (kNestLevel > 0) {
        if (static_cast<MaterialType>(botMat.type) == MaterialType::kLayered &&
            ctx->innerBotMat != nullptr) {
            return IsLeafBottomTransmissive(*ctx->innerBotMat, nullptr);
        }
    }
    return IsLeafBottomTransmissive(botMat, ctx->botExt);
}

template <int kNestLevel>
PBRT_HD bool IsLayeredBottomPureDeltaCtx(const LayeredEvalCtx* ctx, float eta2) {
    const GpuMaterial& botMat = *ctx->botMat;
    if constexpr (kNestLevel > 0) {
        if (static_cast<MaterialType>(botMat.type) == MaterialType::kLayered &&
            ctx->innerBotMat != nullptr) {
            float innerEta2 = fmaxf(1.0f, botMat.eta);
            return IsLayeredTopSmooth(botMat, eta2, innerEta2) &&
                   IsLeafBottomPureDelta(*ctx->innerBotMat);
        }
    }
    (void)eta2;
    return IsLeafBottomPureDelta(botMat);
}

template <typename ColorT> struct LayeredSampleResult {
    BSDFSample bs;
    ColorT weight;
};

enum class LayeredWalkMode : uint8_t {
    kFullBidirectional = 0,
    kCompactInnerSingleSample = 1,
};

template <typename Ops, LayeredWalkMode kMode = LayeredWalkMode::kFullBidirectional>
PBRT_HD typename Ops::Color
EvalLayeredWalkCore(const GpuMaterial& topMat, const GpuMaterial& botMat, float etaI, float eta2,
                    int nSamples, int maxDepth, const Vec3f& wo, const Vec3f& wi, uint32_t seed,
                    const Ops& ops, float* pdfOut) {
    constexpr bool kCompactInner = (kMode == LayeredWalkMode::kCompactInnerSingleSample);
    using ColorT = typename Ops::Color;
    using CT = BsdfColorTraits<ColorT>;
    *pdfOut = 0.0f;
    if (fabsf(wo.z) <= 1e-6f || fabsf(wi.z) <= 1e-6f) {
        return CT::Zero();
    }
    if (LayeredShouldCollapse(topMat, etaI)) {
        return ops.EvalBot(wo, wi, seed, etaI, pdfOut);
    }

    float pdf = 0.0f;
    if constexpr (kCompactInner) {
        pdf = CosineHemispherePdf(fabsf(wi.z));
        if (wo.z <= 0.0f || wi.z <= 0.0f) {
            *pdfOut = pdf;
            return CT::Zero();
        }
    } else {
        pdf = ops.PdfLayered(wo, wi);
    }

    const bool enterTop = kCompactInner ? true : (wo.z > 0.0f);
    const bool exitTop = kCompactInner ? true : (wi.z > 0.0f);
    if constexpr (!kCompactInner) {
        if ((!enterTop || !exitTop) && !ops.IsBotTransmissive()) {
            *pdfOut = 0.0f;
            return CT::Zero();
        }
    }

    const bool topMatchedIor = (fabsf(eta2 - etaI) <= 1e-4f);
    const bool topHasIrid = (topMat.iridescence > 1e-4f);
    const bool topSmooth = IsLayeredTopSmooth(topMat, etaI, eta2);
    const bool botDelta = ops.IsBotPureDelta(eta2);
    if (topSmooth && botDelta) {
        *pdfOut = 0.0f;
        return CT::Zero();
    }

    const int nSamplesEff = kCompactInner ? 1 : ((nSamples > 0) ? nSamples : 1);
    const int maxDepthEff = (maxDepth > 0) ? maxDepth : 1;
    const auto bType = static_cast<MaterialType>(botMat.type);
    const bool botSmoothGlass =
        (!kCompactInner) && (bType == MaterialType::kGlass) &&
        ((botMat.roughness < 0.005f && botMat.roughnessV < 0.005f) ||
         (fabsf(fmaxf(1.0f, botMat.eta) - eta2) <= 1e-4f && botMat.iridescence <= 1e-4f));

    bool hasSmoothExit = false;
    Vec3f wSmoothExit(0.0f);
    ColorT smoothExitTrans = CT::Zero();
    if constexpr (!kCompactInner) {
        if (exitTop && topSmooth) {
            if (topMatchedIor && !topHasIrid) {
                wSmoothExit = wi;
                smoothExitTrans = ops.Ones();
                hasSmoothExit = true;
            } else {
                Vec3f wDown;
                if (Refract(wi, Normal3f(0.0f, 0.0f, 1.0f), etaI / eta2, &wDown) &&
                    wDown.z < -1e-6f) {
                    wSmoothExit = -wDown;
                    smoothExitTrans = ops.OneMinus(ops.TopFresnel(wi.z, etaI, eta2));
                    hasSmoothExit = true;
                }
            }
        } else if (!exitTop && botSmoothGlass) {
            float bEta = fmaxf(1.0f, botMat.eta);
            ColorT bAlb = ops.BotGlassAlbedo();
            if (fabsf(bEta - eta2) <= 1e-4f && botMat.iridescence <= 1e-4f) {
                wSmoothExit = wi;
                smoothExitTrans = bAlb;
                hasSmoothExit = true;
            } else {
                Vec3f wUp;
                if (Refract(wi, Normal3f(0.0f, 0.0f, -1.0f), bEta / eta2, &wUp) && wUp.z > 1e-6f) {
                    wSmoothExit = -wUp;
                    ColorT fB = ops.BotGlassFresnel(fabsf(wi.z), bEta, eta2);
                    smoothExitTrans = CT::Mul(bAlb, ops.OneMinus(fB));
                    hasSmoothExit = true;
                }
            }
        }
    }

    ColorT fWalk = CT::Zero();
    for (int sIdx = 0; sIdx < nSamplesEff; ++sIdx) {
        LayeredRng rng(seed ^ (static_cast<uint32_t>(sIdx) * 0x9E3779B9u + 0x517CC1B7u));
        Vec3f w(0.0f);
        ColorT beta = ops.Ones();
        bool atTop = false;

        if (enterTop) {
            if (topSmooth) {
                if (topMatchedIor && !topHasIrid) {
                    w = -wo;
                } else {
                    if (!Refract(wo, Normal3f(0.0f, 0.0f, 1.0f), etaI / eta2, &w) ||
                        w.z >= -1e-6f) {
                        continue;
                    }
                    ColorT fO = ops.TopFresnel(wo.z, etaI, eta2);
                    beta = CT::Scale(ops.OneMinus(fO), (etaI * etaI) / (eta2 * eta2));
                }
            } else {
                LayeredSampleResult<ColorT> st = ops.SampleTop(wo, rng.Next2D(), rng.NextFloat());
                if (!st.bs.valid || !st.bs.isTransmission || st.bs.wiLocal.z >= -1e-6f) continue;
                w = st.bs.wiLocal;
                beta = st.weight;
            }
            atTop = false;
        } else if constexpr (!kCompactInner) {
            if (botSmoothGlass) {
                float bEta = fmaxf(1.0f, botMat.eta);
                ColorT bAlb = ops.BotGlassAlbedo();
                if (fabsf(bEta - eta2) <= 1e-4f && botMat.iridescence <= 1e-4f) {
                    w = -wo;
                    beta = bAlb;
                } else {
                    if (!Refract(wo, Normal3f(0.0f, 0.0f, -1.0f), bEta / eta2, &w) ||
                        w.z <= 1e-6f) {
                        continue;
                    }
                    ColorT fB = ops.BotGlassFresnel(fabsf(wo.z), bEta, eta2);
                    beta =
                        CT::Scale(CT::Mul(bAlb, ops.OneMinus(fB)), (bEta * bEta) / (eta2 * eta2));
                }
            } else {
                LayeredSampleResult<ColorT> sb =
                    ops.SampleBot(wo, rng.Next2D(), rng.NextFloat(), rng.NextU32(), eta2);
                if (!sb.bs.valid || !sb.bs.isTransmission || sb.bs.wiLocal.z <= 1e-6f) continue;
                w = sb.bs.wiLocal;
                beta = sb.weight;
            }
            atTop = true;
        }

        if (CT::MaxComp(beta) <= 1e-7f) continue;

        for (int bounce = 0; bounce < maxDepthEff; ++bounce) {
            beta = CT::Mul(beta, ops.Transmittance(fabsf(w.z)));
            if (CT::MaxComp(beta) <= 1e-7f) break;

            float prevBotPdf = 0.0f;
            bool prevBotDelta = false;
            if (kCompactInner || !atTop) {
                Vec3f wBotO = -w;
                if constexpr (kCompactInner) {
                    if (topSmooth) {
                        Vec3f wDown;
                        bool ok =
                            (topMatchedIor && !topHasIrid)
                                ? (wDown = -wi, true)
                                : (Refract(wi, Normal3f(0.0f, 0.0f, 1.0f), etaI / eta2, &wDown) &&
                                   wDown.z < -1e-6f);
                        if (ok) {
                            Vec3f wExit = -wDown;
                            float dummyPdf = 0.0f;
                            ColorT fB = ops.EvalBot(wBotO, wExit, 0u, eta2, &dummyPdf);
                            ColorT trOut = ops.Transmittance(fabsf(wExit.z));
                            ColorT tF = (topMatchedIor && !topHasIrid)
                                            ? ops.Ones()
                                            : ops.OneMinus(ops.TopFresnel(wi.z, etaI, eta2));
                            fWalk = CT::Add(fWalk, CT::Mul(CT::Mul(CT::Mul(beta, fB), trOut), tF));
                        }
                    }
                } else if (exitTop && hasSmoothExit) {
                    float dummyPdf = 0.0f;
                    ColorT fB = ops.EvalBot(wBotO, wSmoothExit, rng.NextU32(), eta2, &dummyPdf);
                    ColorT trOut = ops.Transmittance(fabsf(wSmoothExit.z));
                    fWalk =
                        CT::Add(fWalk, CT::Mul(CT::Mul(CT::Mul(beta, fB), trOut), smoothExitTrans));
                } else if (exitTop && !topSmooth && !botDelta) {
                    LayeredSampleResult<ColorT> stExit =
                        ops.SampleTop(wi, rng.Next2D(), rng.NextFloat());
                    if (stExit.bs.valid && stExit.bs.isTransmission &&
                        stExit.bs.wiLocal.z < -1e-6f && stExit.bs.pdf > 1e-7f) {
                        Vec3f wUpExit = -stExit.bs.wiLocal;
                        float botPdf = 0.0f;
                        ColorT fB = ops.EvalBot(wBotO, wUpExit, rng.NextU32(), eta2, &botPdf);
                        if (CT::MaxComp(fB) > 0.0f) {
                            ColorT trOut = ops.Transmittance(fabsf(wUpExit.z));
                            float misA = PowerHeuristic(1, stExit.bs.pdf, 1, botPdf);
                            ColorT exitW =
                                CT::Scale(stExit.weight, ((eta2 * eta2) / (etaI * etaI)) * misA);
                            fWalk =
                                CT::Add(fWalk, CT::Mul(CT::Mul(CT::Mul(beta, fB), trOut), exitW));
                        }
                    }
                } else if (!exitTop && !hasSmoothExit) {
                    float dummyPdf = 0.0f;
                    ColorT fB = ops.EvalBot(wBotO, wi, rng.NextU32(), eta2, &dummyPdf);
                    if (bType == MaterialType::kTranslucent) {
                        fB = CT::Scale(fB, (eta2 * eta2) / (etaI * etaI));
                    }
                    fWalk = CT::Add(fWalk, CT::Mul(beta, fB));
                }

                LayeredSampleResult<ColorT> sb =
                    ops.SampleBot(wBotO, rng.Next2D(), rng.NextFloat(), rng.NextU32(), eta2);
                if (!sb.bs.valid || sb.bs.isTransmission || sb.bs.wiLocal.z <= 1e-6f) break;
                w = sb.bs.wiLocal;
                prevBotPdf = sb.bs.pdf;
                prevBotDelta = sb.bs.isDelta;
                beta = CT::Mul(beta, sb.weight);
                if (CT::MaxComp(beta) <= 1e-7f) break;
                beta = CT::Mul(beta, ops.Transmittance(fabsf(w.z)));
                if (CT::MaxComp(beta) <= 1e-7f) break;
                if constexpr (!kCompactInner) atTop = true;
            }

            Vec3f wTopO = -w;
            if (exitTop && !topSmooth) {
                float dummyPdf = 0.0f;
                ColorT fT = ops.EvalTop(wTopO, wi, &dummyPdf);
                if constexpr (kCompactInner) {
                    fWalk = CT::Add(fWalk, CT::Mul(beta, fT));
                } else if (CT::MaxComp(fT) > 0.0f) {
                    float misB = 1.0f;
                    if (prevBotPdf > 0.0f && !prevBotDelta && !botDelta) {
                        float pTopFromWi = ops.PdfTop(wi, wTopO);
                        misB = PowerHeuristic(1, prevBotPdf, 1, pTopFromWi);
                    }
                    fWalk = CT::Add(fWalk, CT::Scale(CT::Mul(beta, fT), misB));
                }
            } else if constexpr (!kCompactInner) {
                if (!exitTop && hasSmoothExit && !topSmooth) {
                    float dummyPdf = 0.0f;
                    ColorT fT = ops.EvalTop(wTopO, wSmoothExit, &dummyPdf);
                    ColorT trOut = ops.Transmittance(fabsf(wSmoothExit.z));
                    fWalk =
                        CT::Add(fWalk, CT::Mul(CT::Mul(CT::Mul(beta, fT), trOut), smoothExitTrans));
                }
            }

            if (topSmooth) {
                if (topMatchedIor && !topHasIrid) break;
                ColorT fInt = ops.TopFresnel(fabsf(wTopO.z), eta2, etaI);
                if (CT::MaxComp(fInt) <= 1e-7f) break;
                w = Vec3f(-wTopO.x, -wTopO.y, wTopO.z);
                beta = CT::Mul(beta, fInt);
            } else {
                LayeredSampleResult<ColorT> st =
                    ops.SampleTop(wTopO, rng.Next2D(), rng.NextFloat());
                if (!st.bs.valid || st.bs.isTransmission || st.bs.wiLocal.z >= -1e-6f) break;
                w = st.bs.wiLocal;
                beta = CT::Mul(beta, st.weight);
            }

            if (CT::MaxComp(beta) <= 1e-7f) break;

            if (bounce >= 3) {
                float q = Clamp(CT::MaxComp(beta), 0.1f, 0.95f);
                if (rng.NextFloat() >= q) break;
                beta = CT::Scale(beta, 1.0f / q);
            }
            if constexpr (!kCompactInner) atTop = false;
        }
    }

    ColorT fTotal =
        kCompactInner ? fWalk : CT::Scale(fWalk, 1.0f / static_cast<float>(nSamplesEff));
    if (enterTop && exitTop && !topSmooth) {
        float dummyPdf = 0.0f;
        fTotal = CT::Add(fTotal, ops.EvalTop(wo, wi, &dummyPdf));
    } else if constexpr (!kCompactInner) {
        if (!enterTop && !exitTop && !botDelta) {
            float dummyPdf = 0.0f;
            fTotal = CT::Add(fTotal, ops.EvalBot(wo, wi, seed, eta2, &dummyPdf));
        }
    }
    if constexpr (!kCompactInner) {
        if (enterTop && !exitTop && hasSmoothExit && !topSmooth) {
            float dummyPdf = 0.0f;
            ColorT fT = ops.EvalTop(wo, wSmoothExit, &dummyPdf);
            ColorT trOut = ops.Transmittance(fabsf(wSmoothExit.z));
            fTotal = CT::Add(fTotal, CT::Mul(CT::Mul(fT, trOut), smoothExitTrans));
        } else if (!enterTop && exitTop && hasSmoothExit && !botSmoothGlass) {
            float dummyPdf = 0.0f;
            ColorT fB = ops.EvalBot(wo, wSmoothExit, seed, eta2, &dummyPdf);
            ColorT trOut = ops.Transmittance(fabsf(wSmoothExit.z));
            fTotal = CT::Add(fTotal, CT::Mul(CT::Mul(fB, trOut), smoothExitTrans));
        }
    }
    *pdfOut = pdf;
    return ops.Finalize(fTotal);
}

template <typename Ops>
PBRT_HD typename Ops::SampleOut
SampleLayeredWalkCore(const GpuMaterial& topMat, const GpuMaterial& botMat, float etaI, float eta2,
                      int maxDepth, const Vec3f& wo, const Vec2f& u, float uChoice, uint32_t seed,
                      const Ops& ops) {
    using ColorT = typename Ops::Color;
    using CT = BsdfColorTraits<ColorT>;
    if (fabsf(wo.z) <= 1e-6f) return ops.EmptySample();

    if (LayeredShouldCollapse(topMat, etaI)) {
        return ops.SampleBotCollapsed(wo, u, uChoice, seed, etaI);
    }

    bool enterTop = (wo.z > 0.0f);
    if (!enterTop && !ops.IsBotTransmissive()) {
        return ops.EmptySample();
    }

    int maxDepthEff = (maxDepth > 0) ? maxDepth : 1;
    auto bType = static_cast<MaterialType>(botMat.type);
    LayeredRng rng(seed ^ 0xA511E9B3u);

    ColorT beta = ops.Ones();
    Vec3f w(0.0f);
    bool allDelta = true;
    bool atTop = false;

    if (enterTop) {
        LayeredSampleResult<ColorT> st = ops.SampleTop(wo, u, uChoice);
        if (!st.bs.valid) return ops.EmptySample();
        allDelta = allDelta && st.bs.isDelta;
        beta = CT::Mul(beta, st.weight);
        if (!st.bs.isTransmission) {
            return ops.FinalizeSampleExit(wo, st.bs.wiLocal, beta, allDelta);
        }
        w = st.bs.wiLocal;
        atTop = false;
    } else {
        LayeredSampleResult<ColorT> sb = ops.SampleBot(wo, u, uChoice, rng.NextU32(), eta2);
        if (!sb.bs.valid) return ops.EmptySample();
        allDelta = allDelta && sb.bs.isDelta;
        beta = CT::Mul(beta, sb.weight);
        if (!sb.bs.isTransmission) {
            return ops.FinalizeSampleExit(wo, sb.bs.wiLocal, beta, allDelta);
        }
        w = sb.bs.wiLocal;
        atTop = true;
    }

    for (int bounce = 0; bounce < maxDepthEff; ++bounce) {
        beta = CT::Mul(beta, ops.Transmittance(fabsf(w.z)));
        if (CT::MaxComp(beta) <= 1e-7f) return ops.EmptySample();

        if (!atTop) {
            LayeredSampleResult<ColorT> sb =
                ops.SampleBot(-w, rng.Next2D(), rng.NextFloat(), rng.NextU32(), eta2);
            if (!sb.bs.valid) return ops.EmptySample();
            allDelta = allDelta && sb.bs.isDelta;
            beta = CT::Mul(beta, sb.weight);
            if (sb.bs.isTransmission) {
                if (bType == MaterialType::kTranslucent) {
                    beta = CT::Scale(beta, (eta2 * eta2) / (etaI * etaI));
                }
                return ops.FinalizeSampleExit(wo, sb.bs.wiLocal, beta, allDelta);
            }
            w = sb.bs.wiLocal;
            beta = CT::Mul(beta, ops.Transmittance(fabsf(w.z)));
            if (CT::MaxComp(beta) <= 1e-7f) return ops.EmptySample();
            atTop = true;
        }

        LayeredSampleResult<ColorT> st = ops.SampleTop(-w, rng.Next2D(), rng.NextFloat());
        if (!st.bs.valid) return ops.EmptySample();
        allDelta = allDelta && st.bs.isDelta;
        beta = CT::Mul(beta, st.weight);
        if (st.bs.isTransmission) {
            return ops.FinalizeSampleExit(wo, st.bs.wiLocal, beta, allDelta);
        }
        w = st.bs.wiLocal;
        if (CT::MaxComp(beta) <= 1e-7f) return ops.EmptySample();

        if (bounce >= 3) {
            float q = Clamp(CT::MaxComp(beta), 0.1f, 0.95f);
            if (rng.NextFloat() >= q) return ops.EmptySample();
            beta = CT::Scale(beta, 1.0f / q);
        }
        atTop = false;
    }

    return ops.EmptySample();
}

template <int kNestLevel> struct RgbLayeredOps;

PBRT_HD_NOINLINE float4 EvalLayeredInnerLevel0(const LayeredEvalCtx* ctx, Vec3f wo, Vec3f wi,
                                               uint32_t seed);

PBRT_HD_NOINLINE float4 EvalLayeredBottomLevel1Packed(const LayeredEvalCtx* ctx, Vec3f wo, Vec3f wi,
                                                      uint32_t seed, float eta2) {
    if (static_cast<MaterialType>(ctx->botMat->type) == MaterialType::kLayered &&
        ctx->innerBotMat != nullptr) {
        LayeredEvalCtx innerCtx = *ctx;
        innerCtx.topMat = ctx->botMat;
        innerCtx.botMat = ctx->innerBotMat;
        innerCtx.botExt = nullptr;
        innerCtx.innerBotMat = nullptr;
        innerCtx.eta1 = eta2;
        innerCtx.nSamples = 1;
        return EvalLayeredInnerLevel0(&innerCtx, wo, wi, seed);
    }
    return EvalLeafBottomBSDFPacked(ctx, wo, wi, eta2);
}

PBRT_HD_NOINLINE BSDFSample SampleLayeredBottomLevel1(const LayeredEvalCtx* ctx, Vec3f wo, Vec2f u,
                                                      float uChoice, uint32_t seed, float eta2) {
    if (static_cast<MaterialType>(ctx->botMat->type) == MaterialType::kLayered &&
        ctx->innerBotMat != nullptr) {
        LayeredEvalCtx innerCtx = *ctx;
        innerCtx.topMat = ctx->botMat;
        innerCtx.botMat = ctx->innerBotMat;
        innerCtx.botExt = nullptr;
        innerCtx.innerBotMat = nullptr;
        innerCtx.eta1 = eta2;
        return SampleLayeredLevel0(&innerCtx, wo, u, uChoice, seed);
    }
    return SampleLeafBottomBSDFCtx(ctx, wo, u, uChoice, eta2);
}

PBRT_HD_NOINLINE float PdfLayeredBottomLevel1(const LayeredEvalCtx* ctx, Vec3f wo, Vec3f wi,
                                              float eta2) {
    if (static_cast<MaterialType>(ctx->botMat->type) == MaterialType::kLayered &&
        ctx->innerBotMat != nullptr) {
        LayeredEvalCtx innerCtx = *ctx;
        innerCtx.topMat = ctx->botMat;
        innerCtx.botMat = ctx->innerBotMat;
        innerCtx.botExt = nullptr;
        innerCtx.innerBotMat = nullptr;
        innerCtx.eta1 = eta2;
        return PdfLayeredLevel0(&innerCtx, wo, wi);
    }
    return EvalLeafBottomBSDFPacked(ctx, wo, wi, eta2).w;
}

template <int kNestLevel>
PBRT_HD float4 EvalLayeredBottomDispatch(const LayeredEvalCtx* ctx, const Vec3f& wo,
                                         const Vec3f& wi, uint32_t seed, float eta2) {
    if constexpr (kNestLevel > 0) {
        return EvalLayeredBottomLevel1Packed(ctx, wo, wi, seed, eta2);
    } else {
        (void)seed;
        return EvalLeafBottomBSDFPacked(ctx, wo, wi, eta2);
    }
}

template <int kNestLevel>
PBRT_HD BSDFSample SampleLayeredBottomDispatch(const LayeredEvalCtx* ctx, const Vec3f& wo,
                                               const Vec2f& u, float uChoice, uint32_t seed,
                                               float eta2) {
    if constexpr (kNestLevel > 0) {
        return SampleLayeredBottomLevel1(ctx, wo, u, uChoice, seed, eta2);
    } else {
        (void)seed;
        return SampleLeafBottomBSDFCtx(ctx, wo, u, uChoice, eta2);
    }
}

template <int kNestLevel>
PBRT_HD float PdfLayeredBottomDispatch(const LayeredEvalCtx* ctx, const Vec3f& wo, const Vec3f& wi,
                                       float eta2) {
    if constexpr (kNestLevel > 0) {
        return PdfLayeredBottomLevel1(ctx, wo, wi, eta2);
    } else {
        return EvalLeafBottomBSDFPacked(ctx, wo, wi, eta2).w;
    }
}

template <int kNestLevel>
PBRT_HD float PdfLayeredCoreImpl(const LayeredEvalCtx* ctx, const Vec3f& wo, const Vec3f& wi) {
    if (fabsf(wo.z) <= 1e-6f || fabsf(wi.z) <= 1e-6f) return 0.0f;
    const GpuMaterial& topMat = *ctx->topMat;
    float etaI = fmaxf(1.0f, ctx->eta1);
    float eta2 = fmaxf(1.0f, topMat.eta);

    if (LayeredShouldCollapse(topMat, etaI)) {
        return PdfLayeredBottomDispatch<kNestLevel>(ctx, wo, wi, etaI);
    }

    bool enterTop = (wo.z > 0.0f);
    bool exitTop = (wi.z > 0.0f);
    bool botTrans = IsLayeredBottomTransmissiveCtx<kNestLevel>(ctx);
    if ((!enterTop || !exitTop) && !botTrans) return 0.0f;

    bool topSmooth = IsLayeredTopSmooth(topMat, etaI, eta2);
    bool botDelta = IsLayeredBottomPureDeltaCtx<kNestLevel>(ctx, eta2);
    if (topSmooth && botDelta) return 0.0f;

    float cosPdf = CosineHemispherePdf(fabsf(wi.z));
    if (enterTop && exitTop) {
        Vec3f FtopO = EvalLayeredTopFresnelRGB(wo.z, etaI, eta2, topMat);
        float fO = Clamp(Luminance(FtopO), 0.0f, 1.0f);
        float topPdf = 0.0f;
        if (!topSmooth) {
            topPdf = EvalLayeredTopInterfacePacked(&topMat, etaI, eta2, wo, wi, ctx->dielectricELut,
                                                   ctx->dielectricEAvgLut)
                         .w;
        }
        float botPdf = 0.0f;
        if (topSmooth) {
            Vec3f wIn;
            Vec3f wInt;
            bool ok = (fabsf(eta2 - etaI) <= 1e-4f)
                          ? (wIn = -wo, wInt = -wi, true)
                          : (Refract(wo, Normal3f(0.0f, 0.0f, 1.0f), etaI / eta2, &wIn) &&
                             Refract(wi, Normal3f(0.0f, 0.0f, 1.0f), etaI / eta2, &wInt));
            if (ok && -wIn.z > 1e-5f && -wInt.z > 1e-5f) {
                botPdf = PdfLayeredBottomDispatch<kNestLevel>(ctx, -wIn, -wInt, eta2);
                float jac = ((etaI * etaI) / (eta2 * eta2)) * (wi.z / fmaxf(1e-4f, -wInt.z));
                botPdf *= jac;
            }
            float pTrans = fmaxf(1e-4f, 1.0f - fO);
            return pTrans * Lerp(0.25f, botPdf, cosPdf);
        }

        if (!botDelta) {
            botPdf = PdfLayeredBottomDispatch<kNestLevel>(ctx, wo, wi, eta2);
        } else {
            Vec3f wh = wo + wi;
            float whLen2 = LengthSquared(wh);
            if (whLen2 > 1e-12f) {
                wh = wh / sqrtf(whLen2);
                float rEff =
                    Clamp(0.5f * (topMat.roughness + topMat.roughnessV) * 1.414f, 0.05f, 1.0f);
                float a = RoughnessToAlpha(rEff);
                botPdf = PdfGGXVNDF(wo, wh, a, a) / fmaxf(1e-6f, 4.0f * Dot(wo, wh));
            }
        }
        float pTrans = Clamp(1.0f - fO, 0.05f, 1.0f);
        return topPdf + pTrans * Lerp(0.25f, botPdf, cosPdf);
    }

    float botPdf = botDelta ? 0.0f : PdfLayeredBottomDispatch<kNestLevel>(ctx, wo, wi, eta2);
    return fmaxf(1e-5f, Lerp(0.25f, botPdf, cosPdf));
}

template <int kNestLevel> struct RgbLayeredOps {
    using Color = Vec3f;
    using SampleOut = BSDFSample;
    const LayeredEvalCtx* ctx;
    float etaI;
    float eta2;

    PBRT_HD Vec3f Ones() const { return Vec3f(1.0f); }
    PBRT_HD Vec3f OneMinus(const Vec3f& v) const { return Vec3f(1.0f) - v; }
    PBRT_HD Vec3f Finalize(const Vec3f& v) const { return v; }
    PBRT_HD Vec3f Transmittance(float absCosTheta) const {
        return LayeredTransmittance(ctx->topMat->attenuationSigma, ctx->topMat->layerThickness,
                                    absCosTheta);
    }
    PBRT_HD Vec3f TopFresnel(float cosTheta, float etaA, float etaB) const {
        return EvalLayeredTopFresnelRGB(cosTheta, etaA, etaB, *ctx->topMat);
    }
    PBRT_HD Vec3f BotGlassFresnel(float cosTheta, float bEta, float e2) const {
        const GpuMaterial& botMat = *ctx->botMat;
        return EvalGlassThinFilmFresnel(cosTheta, bEta, e2, false, botMat.iridescence,
                                        botMat.iridescenceIor, botMat.iridescenceThicknessNm);
    }
    PBRT_HD Vec3f BotGlassAlbedo() const { return ctx->botMat->albedo; }
    PBRT_HD bool IsBotTransmissive() const {
        return IsLayeredBottomTransmissiveCtx<kNestLevel>(ctx);
    }
    PBRT_HD bool IsBotPureDelta(float e2) const {
        return IsLayeredBottomPureDeltaCtx<kNestLevel>(ctx, e2);
    }
    PBRT_HD float PdfLayered(const Vec3f& wo, const Vec3f& wi) const {
        return PdfLayeredCoreImpl<kNestLevel>(ctx, wo, wi);
    }
    PBRT_HD Vec3f EvalTop(const Vec3f& wo, const Vec3f& wi, float* pdfOut) const {
        float4 r = EvalLayeredTopInterfacePacked(ctx->topMat, etaI, eta2, wo, wi,
                                                 ctx->dielectricELut, ctx->dielectricEAvgLut);
        *pdfOut = r.w;
        return Vec3f(r.x, r.y, r.z);
    }
    PBRT_HD float PdfTop(const Vec3f& wo, const Vec3f& wi) const {
        return EvalLayeredTopInterfacePacked(ctx->topMat, etaI, eta2, wo, wi, ctx->dielectricELut,
                                             ctx->dielectricEAvgLut)
            .w;
    }
    PBRT_HD LayeredSampleResult<Vec3f> SampleTop(const Vec3f& wo, const Vec2f& u,
                                                 float uChoice) const {
        LayeredSampleResult<Vec3f> out{};
        out.bs = SampleLayeredTopInterface(ctx->topMat, etaI, eta2, wo, u, uChoice,
                                           ctx->dielectricELut, ctx->dielectricEAvgLut);
        out.weight = out.bs.valid
                         ? (out.bs.f * (fabsf(out.bs.wiLocal.z) / fmaxf(1e-7f, out.bs.pdf)))
                         : Vec3f(0.0f);
        return out;
    }
    PBRT_HD Vec3f EvalBot(const Vec3f& wo, const Vec3f& wi, uint32_t seed, float etaIn,
                          float* pdfOut) const {
        float4 r = EvalLayeredBottomDispatch<kNestLevel>(ctx, wo, wi, seed, etaIn);
        *pdfOut = r.w;
        return Vec3f(r.x, r.y, r.z);
    }
    PBRT_HD LayeredSampleResult<Vec3f> SampleBot(const Vec3f& wo, const Vec2f& u, float uChoice,
                                                 uint32_t seed, float etaIn) const {
        LayeredSampleResult<Vec3f> out{};
        out.bs = SampleLayeredBottomDispatch<kNestLevel>(ctx, wo, u, uChoice, seed, etaIn);
        out.weight = out.bs.valid
                         ? (out.bs.f * (fabsf(out.bs.wiLocal.z) / fmaxf(1e-7f, out.bs.pdf)))
                         : Vec3f(0.0f);
        return out;
    }
    PBRT_HD BSDFSample SampleBotCollapsed(const Vec3f& wo, const Vec2f& u, float uChoice,
                                          uint32_t seed, float etaIn) const {
        return SampleLayeredBottomDispatch<kNestLevel>(ctx, wo, u, uChoice, seed, etaIn);
    }
    PBRT_HD BSDFSample EmptySample() const { return BSDFSample{}; }
    PBRT_HD BSDFSample FinalizeSampleExit(const Vec3f& wo, const Vec3f& wiExit,
                                          const Vec3f& betaExit, bool allDelta) const {
        BSDFSample s;
        if (fabsf(wiExit.z) <= 1e-6f || !IsFinite(betaExit) || MaxComponent(betaExit) <= 0.0f) {
            return s;
        }
        s.wiLocal = wiExit;
        s.isTransmission = !SameHemisphere(wo, wiExit);
        s.isDelta = allDelta;
        if (allDelta) {
            s.pdf = 1.0f;
            s.f = betaExit / fmaxf(1e-6f, fabsf(wiExit.z));
            s.valid = IsFinite(s.f);
        } else {
            s.pdf = PdfLayeredCoreImpl<kNestLevel>(ctx, wo, wiExit);
            if (s.pdf > 1e-6f) {
                s.f = betaExit * (s.pdf / fmaxf(1e-6f, fabsf(wiExit.z)));
                s.valid = IsFinite(s.f);
            }
        }
        return s;
    }
};

PBRT_HD_NOINLINE float4 EvalLayeredInnerLevel0(const LayeredEvalCtx* ctx, Vec3f wo, Vec3f wi,
                                               uint32_t seed) {
    float etaI = fmaxf(1.0f, ctx->eta1);
    float eta2 = fmaxf(1.0f, ctx->topMat->eta);
    RgbLayeredOps<0> ops{ctx, etaI, eta2};
    float pdf = 0.0f;
    Vec3f f = EvalLayeredWalkCore<RgbLayeredOps<0>, LayeredWalkMode::kCompactInnerSingleSample>(
        *ctx->topMat, *ctx->botMat, etaI, eta2, 1, ctx->maxDepth, wo, wi, seed, ops, &pdf);
    return make_float4(f.x, f.y, f.z, pdf);
}

template <int kNestLevel>
PBRT_HD float4 EvalLayeredCoreImpl(const LayeredEvalCtx* ctx, const Vec3f& wo, const Vec3f& wi,
                                   uint32_t seed) {
    float etaI = fmaxf(1.0f, ctx->eta1);
    float eta2 = fmaxf(1.0f, ctx->topMat->eta);
    RgbLayeredOps<kNestLevel> ops{ctx, etaI, eta2};
    float pdf = 0.0f;
    Vec3f f = EvalLayeredWalkCore<RgbLayeredOps<kNestLevel>, LayeredWalkMode::kFullBidirectional>(
        *ctx->topMat, *ctx->botMat, etaI, eta2, ctx->nSamples, ctx->maxDepth, wo, wi, seed, ops,
        &pdf);
    return make_float4(f.x, f.y, f.z, pdf);
}

template <int kNestLevel>
PBRT_HD BSDFSample SampleLayeredCoreImpl(const LayeredEvalCtx* ctx, const Vec3f& wo, const Vec2f& u,
                                         float uChoice, uint32_t seed) {
    float etaI = fmaxf(1.0f, ctx->eta1);
    float eta2 = fmaxf(1.0f, ctx->topMat->eta);
    RgbLayeredOps<kNestLevel> ops{ctx, etaI, eta2};
    return SampleLayeredWalkCore(*ctx->topMat, *ctx->botMat, etaI, eta2, ctx->maxDepth, wo, u,
                                 uChoice, seed, ops);
}

// Non-recursive __noinline__ level-0 (leaf bottom) entrypoints
PBRT_HD_NOINLINE float PdfLayeredLevel0(const LayeredEvalCtx* ctx, Vec3f wo, Vec3f wi) {
    return PdfLayeredCoreImpl<0>(ctx, wo, wi);
}

PBRT_HD_NOINLINE float4 EvalLayeredLevel0(const LayeredEvalCtx* ctx, Vec3f wo, Vec3f wi,
                                          uint32_t seed) {
    return EvalLayeredCoreImpl<0>(ctx, wo, wi, seed);
}

PBRT_HD_NOINLINE BSDFSample SampleLayeredLevel0(const LayeredEvalCtx* ctx, Vec3f wo, Vec2f u,
                                                float uChoice, uint32_t seed) {
    return SampleLayeredCoreImpl<0>(ctx, wo, u, uChoice, seed);
}

// Non-recursive __noinline__ level-1 (supports 1-level stacked kLayered bottom) entrypoints
PBRT_HD_NOINLINE float PdfLayeredLevel1(const LayeredEvalCtx* ctx, Vec3f wo, Vec3f wi) {
    return PdfLayeredCoreImpl<1>(ctx, wo, wi);
}

PBRT_HD_NOINLINE float4 EvalLayeredLevel1(const LayeredEvalCtx* ctx, Vec3f wo, Vec3f wi,
                                          uint32_t seed) {
    return EvalLayeredCoreImpl<1>(ctx, wo, wi, seed);
}

PBRT_HD_NOINLINE BSDFSample SampleLayeredLevel1(const LayeredEvalCtx* ctx, Vec3f wo, Vec2f u,
                                                float uChoice, uint32_t seed) {
    return SampleLayeredCoreImpl<1>(ctx, wo, u, uChoice, seed);
}

// ---------------------------------------------------------------------------
// Public API (Guo et al. 2018 / PBRT v4 Stochastic Random-Walk LayeredBxDF)
// ---------------------------------------------------------------------------

PBRT_HD float PdfLayeredBSDFWithBottom(const GpuMaterial& topMat, const GpuMaterial& botMat,
                                       const Vec3f& wo, const Vec3f& wi, float eta1 = 1.0f,
                                       const GpuMaterialExt* botExt = nullptr,
                                       const float* dielectricELut = nullptr,
                                       const float* dielectricEAvgLut = nullptr,
                                       const float* sheenLtcLut = nullptr,
                                       const GpuMaterial* allMaterials = nullptr) {
    if (static_cast<MaterialType>(botMat.type) == MaterialType::kLayered &&
        allMaterials != nullptr) {
        GpuMaterial fallback{};
        const GpuMaterial* innerPtr = ResolveLayeredInnerBottomPtr(botMat, allMaterials, &fallback);
        LayeredEvalCtx ctx{
            &topMat, &botMat, botExt, dielectricELut, dielectricEAvgLut, sheenLtcLut, innerPtr,
            eta1,    1,       1};
        return PdfLayeredLevel1(&ctx, wo, wi);
    }
    LayeredEvalCtx ctx{
        &topMat, &botMat, botExt, dielectricELut, dielectricEAvgLut, sheenLtcLut, nullptr,
        eta1,    1,       1};
    return PdfLayeredLevel0(&ctx, wo, wi);
}

PBRT_HD float PdfLayeredBSDF(const GpuMaterial& topMat, const GpuMaterial* allMaterials,
                             const Vec3f& wo, const Vec3f& wi, float eta1 = 1.0f,
                             const GpuMaterialExt* botExt = nullptr,
                             const float* dielectricELut = nullptr,
                             const float* dielectricEAvgLut = nullptr,
                             const float* sheenLtcLut = nullptr) {
    GpuMaterial botMat = (allMaterials != nullptr && topMat.layerBottomMatId != 0xFFFFFFFFu)
                             ? allMaterials[topMat.layerBottomMatId]
                             : MakeMatteMaterial(topMat.albedo);
    return PdfLayeredBSDFWithBottom(topMat, botMat, wo, wi, eta1, botExt, dielectricELut,
                                    dielectricEAvgLut, sheenLtcLut, allMaterials);
}

PBRT_HD Vec3f EvalLayeredBSDFWithBottom(
    const GpuMaterial& topMat, const GpuMaterial& botMat, const Vec3f& wo, const Vec3f& wi,
    uint32_t seed, float* pdfOut = nullptr, float eta1 = 1.0f,
    const GpuMaterialExt* botExt = nullptr, const float* dielectricELut = nullptr,
    const float* dielectricEAvgLut = nullptr, const float* sheenLtcLut = nullptr,
    const GpuMaterial* allMaterials = nullptr, int nSamples = kDefaultLayeredSamples,
    int maxDepth = kDefaultLayeredMaxDepth) {
    float4 r;
    if (static_cast<MaterialType>(botMat.type) == MaterialType::kLayered &&
        allMaterials != nullptr) {
        GpuMaterial fallback{};
        const GpuMaterial* innerPtr = ResolveLayeredInnerBottomPtr(botMat, allMaterials, &fallback);
        LayeredEvalCtx ctx{&topMat,     &botMat,  botExt, dielectricELut, dielectricEAvgLut,
                           sheenLtcLut, innerPtr, eta1,   nSamples,       maxDepth};
        r = EvalLayeredLevel1(&ctx, wo, wi, seed);
    } else {
        LayeredEvalCtx ctx{&topMat,     &botMat, botExt, dielectricELut, dielectricEAvgLut,
                           sheenLtcLut, nullptr, eta1,   nSamples,       maxDepth};
        r = EvalLayeredLevel0(&ctx, wo, wi, seed);
    }
    if (pdfOut != nullptr) *pdfOut = r.w;
    return Vec3f(r.x, r.y, r.z);
}

PBRT_HD Vec3f
EvalLayeredBSDF(const GpuMaterial& topMat, const GpuMaterial* allMaterials, const Vec3f& wo,
                const Vec3f& wi, uint32_t seed, float* pdfOut = nullptr, float eta1 = 1.0f,
                const GpuMaterialExt* botExt = nullptr, const float* dielectricELut = nullptr,
                const float* dielectricEAvgLut = nullptr, const float* sheenLtcLut = nullptr,
                int nSamples = kDefaultLayeredSamples, int maxDepth = kDefaultLayeredMaxDepth) {
    GpuMaterial botMat = (allMaterials != nullptr && topMat.layerBottomMatId != 0xFFFFFFFFu)
                             ? allMaterials[topMat.layerBottomMatId]
                             : MakeMatteMaterial(topMat.albedo);
    return EvalLayeredBSDFWithBottom(topMat, botMat, wo, wi, seed, pdfOut, eta1, botExt,
                                     dielectricELut, dielectricEAvgLut, sheenLtcLut, allMaterials,
                                     nSamples, maxDepth);
}

PBRT_HD BSDFSample SampleLayeredBSDFWithBottom(
    const GpuMaterial& topMat, const GpuMaterial& botMat, const Vec3f& wo, const Vec2f& u,
    float uChoice, uint32_t seed, float eta1 = 1.0f, const GpuMaterialExt* botExt = nullptr,
    const float* dielectricELut = nullptr, const float* dielectricEAvgLut = nullptr,
    const float* sheenLtcLut = nullptr, const GpuMaterial* allMaterials = nullptr,
    int maxDepth = kDefaultLayeredMaxDepth) {
    if (static_cast<MaterialType>(botMat.type) == MaterialType::kLayered &&
        allMaterials != nullptr) {
        GpuMaterial fallback{};
        const GpuMaterial* innerPtr = ResolveLayeredInnerBottomPtr(botMat, allMaterials, &fallback);
        LayeredEvalCtx ctx{
            &topMat,  &botMat, botExt, dielectricELut, dielectricEAvgLut, sheenLtcLut,
            innerPtr, eta1,    1,      maxDepth};
        return SampleLayeredLevel1(&ctx, wo, u, uChoice, seed);
    }
    LayeredEvalCtx ctx{&topMat, &botMat, botExt, dielectricELut, dielectricEAvgLut, sheenLtcLut,
                       nullptr, eta1,    1,      maxDepth};
    return SampleLayeredLevel0(&ctx, wo, u, uChoice, seed);
}

PBRT_HD BSDFSample SampleLayeredBSDF(const GpuMaterial& topMat, const GpuMaterial* allMaterials,
                                     const Vec3f& wo, const Vec2f& u, float uChoice, uint32_t seed,
                                     float eta1 = 1.0f, const GpuMaterialExt* botExt = nullptr,
                                     const float* dielectricELut = nullptr,
                                     const float* dielectricEAvgLut = nullptr,
                                     const float* sheenLtcLut = nullptr,
                                     int maxDepth = kDefaultLayeredMaxDepth) {
    GpuMaterial botMat = (allMaterials != nullptr && topMat.layerBottomMatId != 0xFFFFFFFFu)
                             ? allMaterials[topMat.layerBottomMatId]
                             : MakeMatteMaterial(topMat.albedo);
    return SampleLayeredBSDFWithBottom(topMat, botMat, wo, u, uChoice, seed, eta1, botExt,
                                       dielectricELut, dielectricEAvgLut, sheenLtcLut, allMaterials,
                                       maxDepth);
}

} // namespace pbrt
