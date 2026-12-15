#include "test_harness.hpp"

#include "accel/extra_primitives.cuh"
#include "core/math.cuh"
#include "materials/bsdf_eval.cuh"
#include "materials/hair_bsdf.cuh"
#include "materials/layered_bsdf.cuh"
#include "materials/p2_luts.cuh"
#include "materials/sss.cuh"
#include "materials/thin_film.cuh"
#include "sampling/sampler.cuh"
#include "scene/loaders/mtlx_loader.hpp"
#include "scene/scene_loader.hpp"
#include "spectral/spectral_bsdf.cuh"
#include "spectral/spectrum.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace pbrt_tests {

using namespace pbrt;

bool TestBsdfMatrixOracle() {
    constexpr uint32_t kSamples = 2048u;

    struct MatrixResult {
        float reflAcc = 0.0f;
        float transAcc = 0.0f;
        uint32_t validCount = 0u;
        bool ok = true;
    };

    auto sweepSingle = [&](const GpuMaterial& mat, const GpuMaterialExt* extPtr, const Vec3f& wo,
                           float etaI, float etaT, bool useUber, uint32_t seed,
                           bool applyRadScale) -> MatrixResult {
        MatrixResult res;
        float radScale = applyRadScale ? ((etaT * etaT) / (etaI * etaI)) : 1.0f;
        for (uint32_t s = 0u; s < kSamples; ++s) {
            Vec2f u = SobolSample2D(s, 0u, seed);
            float uChoice = SobolSample1D(s, 2u, seed);
            BSDFSample bs;
            if (useUber && extPtr != nullptr) {
                bs = SamplePrincipledUberBSDF(mat, *extPtr, wo, u, uChoice, etaI, etaT,
                                              kDielectricELutHost, kDielectricEAvgHost,
                                              kSheenLtcLutHost);
            } else if (static_cast<MaterialType>(mat.type) == MaterialType::kGlass ||
                       static_cast<MaterialType>(mat.type) == MaterialType::kMirror) {
                bs = SampleGlassMirrorBSDF(mat, wo, u, uChoice, etaI, etaT, kDielectricELutHost,
                                           kDielectricEAvgHost);
            } else {
                bs = SampleBSDF(mat, wo, u, uChoice, extPtr, kDielectricELutHost,
                                kDielectricEAvgHost, kSheenLtcLutHost);
            }
            if (!bs.valid) continue;
            ++res.validCount;
            if (!IsFinite(bs.f) || !IsFinite(bs.wiLocal) || !std::isfinite(bs.pdf) ||
                bs.pdf <= 0.0f || bs.f.x < -1e-5f || bs.f.y < -1e-5f || bs.f.z < -1e-5f) {
                res.ok = false;
                return res;
            }
            if (!bs.isDelta) {
                float ePdf = 0.0f;
                Vec3f eF(0.0f);
                if (useUber && extPtr != nullptr) {
                    eF = EvalPrincipledUberBSDF(mat, *extPtr, wo, bs.wiLocal, &ePdf, etaI, etaT,
                                                kDielectricELutHost, kDielectricEAvgHost,
                                                kSheenLtcLutHost);
                } else if (static_cast<MaterialType>(mat.type) == MaterialType::kGlass ||
                           static_cast<MaterialType>(mat.type) == MaterialType::kMirror) {
                    eF = EvalGlassMirrorBSDF(mat, wo, bs.wiLocal, &ePdf, etaI, etaT,
                                             kDielectricELutHost, kDielectricEAvgHost);
                } else {
                    eF = EvalBSDF(mat, wo, bs.wiLocal, &ePdf, extPtr, kDielectricELutHost,
                                  kDielectricEAvgHost, kSheenLtcLutHost);
                }
                if (!IsFinite(eF) || !std::isfinite(ePdf) ||
                    fabsf(ePdf - bs.pdf) > 2e-4f * fmaxf(1.0f, bs.pdf) ||
                    Length(eF - bs.f) > 2e-4f * fmaxf(1.0f, Length(bs.f))) {
                    res.ok = false;
                    return res;
                }
            }
            float w = bs.f.x * fabsf(bs.wiLocal.z) / bs.pdf;
            if (bs.isTransmission) {
                res.transAcc += w * radScale;
            } else {
                res.reflAcc += w;
            }
        }
        res.reflAcc /= static_cast<float>(kSamples);
        res.transAcc /= static_cast<float>(kSamples);
        return res;
    };

    // 1. Table-driven sweep over every MaterialType (all 13 enum values)
    Vec3f woOblique = Normalize(Vec3f(0.5f, 0.15f, 0.8529f));
    Vec3f woExit = Normalize(Vec3f(0.30f, 0.0f, -0.9539f));
    Vec3f woExitTir = Normalize(Vec3f(0.9539f, 0.0f, -0.30f));

    GpuMaterial thinRoughGlass = MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.45f);
    thinRoughGlass.flags |= kMatFlagThinWalled;

    GpuMaterial whiteHair = MakeHairMaterial(0.0f, 0.5f, 0.30f, 0.30f, 1.55f);
    GpuMaterial layeredMat = MakeLayeredMaterial(0u, 1.5f, 0.25f, 0.1f);
    layeredMat.albedo = Vec3f(1.0f);
    layeredMat.specular = Vec3f(1.0f);

    uint32_t testedTypes = 0u;
    auto runTypeCase = [&](const char* name, const GpuMaterial& mat, const Vec3f& wo, float etaI,
                           float etaT, bool applyRadScale, float minRefl, float maxRefl,
                           float minTrans, float maxTrans, float minTotal, float maxTotal) -> bool {
        ++testedTypes;
        MatrixResult r = sweepSingle(mat, nullptr, wo, etaI, etaT, false, 1009u + testedTypes * 37u,
                                     applyRadScale);
        if (!r.ok || r.validCount < kSamples / 2u) {
            std::fprintf(stderr, "FAIL: TestBsdfMatrixOracle MaterialType '%s' sample/eval error\n",
                         name);
            return false;
        }
        float total = r.reflAcc + r.transAcc;
        if (r.reflAcc < minRefl || r.reflAcc > maxRefl || r.transAcc < minTrans ||
            r.transAcc > maxTrans || total < minTotal || total > maxTotal) {
            std::fprintf(stderr,
                         "FAIL: TestBsdfMatrixOracle '%s' bounds: refl=%.4f [%.2f,%.2f], "
                         "trans=%.4f [%.2f,%.2f], total=%.4f [%.2f,%.2f]\n",
                         name, r.reflAcc, minRefl, maxRefl, r.transAcc, minTrans, maxTrans, total,
                         minTotal, maxTotal);
            return false;
        }
        return true;
    };

    if (!runTypeCase("kMatte(Lambert)", MakeMatteMaterial(Vec3f(1.0f), 0.0f), woOblique, 1.0f, 1.5f,
                     false, 0.94f, 1.06f, 0.0f, 0.001f, 0.94f, 1.06f))
        return false;
    if (!runTypeCase("kMatte(EON)", MakeMatteMaterial(Vec3f(1.0f), 0.6f), woOblique, 1.0f, 1.5f,
                     false, 0.94f, 1.06f, 0.0f, 0.001f, 0.94f, 1.06f))
        return false;
    if (!runTypeCase("kMirror", MakeMirrorMaterial(Vec3f(1.0f)), woOblique, 1.0f, 1.5f, false,
                     0.98f, 1.02f, 0.0f, 0.001f, 0.98f, 1.02f))
        return false;
    if (!runTypeCase("kGlass(enter)", MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.50f), woOblique, 1.0f,
                     1.5f, true, 0.02f, 0.35f, 0.65f, 0.99f, 0.94f, 1.06f))
        return false;
    if (!runTypeCase("kGlass(exit-normal)", MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.70f), woExit,
                     1.5f, 1.0f, true, 0.20f, 0.85f, 0.15f, 0.80f, 0.94f, 1.06f))
        return false;
    if (!runTypeCase("kGlass(exit-TIR)", MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.50f), woExitTir,
                     1.5f, 1.0f, true, 0.60f, 1.06f, 0.0f, 0.45f, 0.94f, 1.06f))
        return false;
    if (!runTypeCase("kGlass(thin)", thinRoughGlass, woOblique, 1.0f, 1.5f, false, 0.03f, 0.35f,
                     0.65f, 0.98f, 0.94f, 1.06f))
        return false;
    if (!runTypeCase("kMetal(rough)", MakeMetalMaterial(Vec3f(0.0f), Vec3f(1.0f), 0.50f), woOblique,
                     1.0f, 1.5f, false, 0.94f, 1.06f, 0.0f, 0.001f, 0.94f, 1.06f))
        return false;
    if (!runTypeCase("kMetal(smooth)", MakeMetalMaterial(Vec3f(0.0f), Vec3f(1.0f), 0.0f), woOblique,
                     1.0f, 1.5f, false, 0.98f, 1.02f, 0.0f, 0.001f, 0.98f, 1.02f))
        return false;
    if (!runTypeCase("kPlastic", MakePlasticMaterial(Vec3f(1.0f), Vec3f(1.0f), 0.35f), woOblique,
                     1.0f, 1.5f, false, 0.90f, 1.06f, 0.0f, 0.001f, 0.90f, 1.06f))
        return false;
    if (!runTypeCase("kPrincipled(diel)", MakePrincipledMaterial(Vec3f(1.0f), 0.0f, 0.40f),
                     woOblique, 1.0f, 1.5f, false, 0.94f, 1.06f, 0.0f, 0.001f, 0.94f, 1.06f))
        return false;
    if (!runTypeCase("kTranslucent", MakeTranslucentMaterial(Vec3f(0.5f), Vec3f(0.5f)), woOblique,
                     1.0f, 1.5f, false, 0.42f, 0.58f, 0.42f, 0.58f, 0.94f, 1.06f))
        return false;
    if (!runTypeCase("kSubstrate", MakeSubstrateMaterial(Vec3f(1.0f), Vec3f(1.0f), 0.35f),
                     woOblique, 1.0f, 1.5f, false, 0.90f, 1.06f, 0.0f, 0.001f, 0.90f, 1.06f))
        return false;
    if (!runTypeCase("kSubsurface", MakeSubsurfaceMaterial(Vec3f(1.0f), Vec3f(0.1f)), woOblique,
                     1.0f, 1.5f, false, 0.94f, 1.06f, 0.0f, 0.001f, 0.94f, 1.06f))
        return false;
    if (!runTypeCase("kHair", whiteHair, woOblique, 1.0f, 1.5f, false, 0.05f, 1.06f, 0.0f, 1.06f,
                     0.40f, 1.06f))
        return false;
    if (!runTypeCase("kLayered", layeredMat, woOblique, 1.0f, 1.5f, false, 0.85f, 1.06f, 0.0f,
                     0.001f, 0.85f, 1.06f))
        return false;
    if (!runTypeCase("kInterface", MakeInterfaceMaterial(), woOblique, 1.0f, 1.5f, false, 0.0f,
                     0.001f, 0.98f, 1.02f, 0.98f, 1.02f))
        return false;

    // 2. kMix stochastic mixture over kMatte, kMetal, kPlastic, kSubstrate, kGlass, kMirror,
    // kPrincipled
    uint32_t mixIdx = 0u;
    auto runMixPair = [&](const char* name, const GpuMaterial& a, const GpuMaterial& b, float wMix,
                          float minRefl, float minTrans) -> bool {
        ++mixIdx;
        GpuMaterial mixMat = MakeMixMaterial();
        GpuMaterialExt mixExt{};
        InitDefaultMaterialExt(&mixExt);
        mixExt.mixAmount = wMix;
        mixExt.mixMatId0 = 0u;
        mixExt.mixMatId1 = 1u;
        TEST_ASSERT(static_cast<MaterialType>(mixMat.type) == MaterialType::kMix,
                    "MakeMixMaterial must set MaterialType::kMix");

        float reflAcc = 0.0f;
        float transAcc = 0.0f;
        uint32_t validCount = 0u;
        for (uint32_t s = 0u; s < kSamples; ++s) {
            float uMix = SobolSample1D(s, 3u, 7001u + mixIdx * 53u);
            const GpuMaterial& child = (uMix < mixExt.mixAmount) ? b : a;
            Vec2f u = SobolSample2D(s, 0u, 7001u + mixIdx * 53u);
            float uChoice = SobolSample1D(s, 2u, 7001u + mixIdx * 53u);
            bool isGlass = (static_cast<MaterialType>(child.type) == MaterialType::kGlass);
            BSDFSample bs =
                isGlass ? SampleGlassMirrorBSDF(child, woOblique, u, uChoice, 1.0f, 1.5f,
                                                kDielectricELutHost, kDielectricEAvgHost)
                        : SampleBSDF(child, woOblique, u, uChoice, nullptr, kDielectricELutHost,
                                     kDielectricEAvgHost, kSheenLtcLutHost);
            if (!bs.valid) continue;
            ++validCount;
            TEST_ASSERT(IsFinite(bs.f) && IsFinite(bs.wiLocal) && std::isfinite(bs.pdf) &&
                            bs.pdf > 0.0f,
                        "kMix child BSDF sample non-finite");
            if (!bs.isDelta) {
                float ePdf = 0.0f;
                Vec3f eF =
                    isGlass ? EvalGlassMirrorBSDF(child, woOblique, bs.wiLocal, &ePdf, 1.0f, 1.5f,
                                                  kDielectricELutHost, kDielectricEAvgHost)
                            : EvalBSDF(child, woOblique, bs.wiLocal, &ePdf, nullptr,
                                       kDielectricELutHost, kDielectricEAvgHost, kSheenLtcLutHost);
                TEST_ASSERT(fabsf(ePdf - bs.pdf) < 2e-4f * fmaxf(1.0f, bs.pdf) &&
                                Length(eF - bs.f) < 2e-4f * fmaxf(1.0f, Length(bs.f)),
                            "kMix child Sample/Eval mismatch");
            }
            float w = bs.f.x * fabsf(bs.wiLocal.z) / bs.pdf;
            if (bs.isTransmission) {
                if (isGlass) w *= (1.5f * 1.5f);
                transAcc += w;
            } else {
                reflAcc += w;
            }
        }
        TEST_ASSERT(validCount >= kSamples / 2u, "kMix valid sample count too low");
        reflAcc /= static_cast<float>(kSamples);
        transAcc /= static_cast<float>(kSamples);
        float total = reflAcc + transAcc;
        if (reflAcc < minRefl || transAcc < minTrans || fabsf(total - 1.0f) > 0.06f) {
            std::fprintf(stderr, "FAIL: TestBsdfMatrixOracle %s: refl=%.4f trans=%.4f total=%.4f\n",
                         name, reflAcc, transAcc, total);
            return false;
        }
        return true;
    };

    if (!runMixPair("kMix(kMatte,kMetal)", MakeMatteMaterial(Vec3f(1.0f), 0.3f),
                    MakeMetalMaterial(Vec3f(0.0f), Vec3f(1.0f), 0.4f), 0.5f, 0.93f, 0.0f))
        return false;
    if (!runMixPair("kMix(kPlastic,kSubstrate)",
                    MakePlasticMaterial(Vec3f(1.0f), Vec3f(1.0f), 0.35f),
                    MakeSubstrateMaterial(Vec3f(1.0f), Vec3f(1.0f), 0.35f), 0.5f, 0.90f, 0.0f))
        return false;
    if (!runMixPair("kMix(kGlass,kMirror)", MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.45f),
                    MakeMirrorMaterial(Vec3f(1.0f)), 0.5f, 0.48f, 0.30f))
        return false;
    if (!runMixPair("kMix(kPrincipled,kMatte)", MakePrincipledMaterial(Vec3f(1.0f), 0.5f, 0.4f),
                    MakeMatteMaterial(Vec3f(1.0f), 0.5f), 0.5f, 0.93f, 0.0f))
        return false;

    // 3. Parameterized kPrincipled / EvalPrincipledUberBSDF grid over
    //    (metallic, transmissionWeight, subsurfaceWeight, roughness, thinWalled, entering/exiting)
    struct UberGridCase {
        const char* name;
        float metallic;
        float transW;
        float sssW;
        float rough;
        bool thinWalled;
        bool entering;
        float minRefl;
        float maxRefl;
        float minTrans;
        float maxTrans;
        float expectedTotal;
    };

    const UberGridCase uberGrid[] = {
        {"diel-opaque", 0.0f, 0.0f, 0.0f, 0.40f, false, true, 0.94f, 1.06f, 0.0f, 0.001f, 1.0f},
        {"metal-opaque", 1.0f, 0.0f, 0.0f, 0.40f, false, true, 0.94f, 1.06f, 0.0f, 0.001f, 1.0f},
        {"half-metal", 0.5f, 0.0f, 0.0f, 0.40f, false, true, 0.94f, 1.06f, 0.0f, 0.001f, 1.0f},
        {"solid-glass-enter", 0.0f, 1.0f, 0.0f, 0.45f, false, true, 0.02f, 0.35f, 0.65f, 0.99f,
         1.0f},
        {"solid-glass-exit", 0.0f, 1.0f, 0.0f, 0.65f, false, false, 0.15f, 0.85f, 0.15f, 0.85f,
         1.0f},
        {"thin-glass-enter", 0.0f, 1.0f, 0.0f, 0.45f, true, true, 0.03f, 0.35f, 0.65f, 0.98f, 1.0f},
        {"diel+glass-enter", 0.0f, 0.6f, 0.0f, 0.50f, false, true, 0.38f, 0.65f, 0.35f, 0.62f,
         1.0f},
        {"diel+glass-exit", 0.0f, 0.6f, 0.0f, 0.65f, false, false, 0.09f, 0.52f, 0.09f, 0.52f,
         0.6f},
        {"metal+glass-enter", 0.5f, 0.5f, 0.0f, 0.45f, false, true, 0.72f, 0.92f, 0.12f, 0.28f,
         1.0f},
        {"metal+glass-exit", 0.5f, 0.5f, 0.0f, 0.65f, false, false, 0.03f, 0.22f, 0.03f, 0.22f,
         0.25f},
        {"diel+sss", 0.0f, 0.0f, 0.8f, 0.45f, false, true, 0.52f, 0.68f, 0.32f, 0.48f, 1.0f},
        {"thin-glass+sss", 0.0f, 0.5f, 0.5f, 0.45f, true, true, 0.22f, 0.48f, 0.52f, 0.78f, 1.0f},
        {"thin-4way-mix", 0.4f, 0.5f, 0.4f, 0.45f, true, true, 0.58f, 0.78f, 0.22f, 0.42f, 1.0f},
        {"smooth-glass+diel", 0.0f, 0.8f, 0.0f, 0.001f, false, true, 0.18f, 0.32f, 0.68f, 0.82f,
         1.0f},
        {"smooth-thin+diel", 0.0f, 0.8f, 0.0f, 0.001f, true, true, 0.20f, 0.35f, 0.65f, 0.80f,
         1.0f},
    };

    uint32_t uberIdx = 0u;
    for (const auto& ug : uberGrid) {
        ++uberIdx;
        GpuMaterial um = MakePrincipledMaterial(Vec3f(1.0f), ug.metallic, ug.rough, 1.5f);
        um.specular = Vec3f(1.0f);
        if (ug.thinWalled) um.flags |= kMatFlagThinWalled;
        GpuMaterialExt uext{};
        InitDefaultMaterialExt(&uext);
        uext.transmissionWeight = ug.transW;
        uext.subsurfaceWeight = ug.sssW;

        Vec3f wo = ug.entering ? woOblique : woExit;
        float etaI = ug.entering ? 1.0f : 1.5f;
        float etaT = ug.entering ? 1.5f : 1.0f;
        bool applyRad = (!ug.thinWalled && ug.transW > 0.0f);

        MatrixResult r =
            sweepSingle(um, &uext, wo, etaI, etaT, true, 9001u + uberIdx * 41u, applyRad);
        if (!r.ok || r.validCount < kSamples / 2u) {
            std::fprintf(stderr, "FAIL: TestBsdfMatrixOracle Uber '%s' sample/eval error\n",
                         ug.name);
            return false;
        }
        float total = r.reflAcc + r.transAcc;
        if (r.reflAcc < ug.minRefl || r.reflAcc > ug.maxRefl || r.transAcc < ug.minTrans ||
            r.transAcc > ug.maxTrans || fabsf(total - ug.expectedTotal) > 0.06f) {
            std::fprintf(stderr,
                         "FAIL: TestBsdfMatrixOracle Uber '%s': refl=%.4f [%.2f,%.2f], "
                         "trans=%.4f [%.2f,%.2f], total=%.4f (exp %.2f)\n",
                         ug.name, r.reflAcc, ug.minRefl, ug.maxRefl, r.transAcc, ug.minTrans,
                         ug.maxTrans, total, ug.expectedTotal);
            return false;
        }
    }

    // Opaque back-face exiting must return 0 valid samples (no spurious transmission leak)
    {
        GpuMaterial opaqueMat = MakePrincipledMaterial(Vec3f(1.0f), 0.0f, 0.4f, 1.5f);
        GpuMaterialExt opaqueExt{};
        InitDefaultMaterialExt(&opaqueExt);
        MatrixResult rOpaqueExit =
            sweepSingle(opaqueMat, &opaqueExt, woExit, 1.5f, 1.0f, true, 12345u, false);
        TEST_ASSERT(rOpaqueExit.ok && rOpaqueExit.validCount == 0u,
                    "Opaque Principled exiting back-face must not emit valid samples");
    }

    // Grazing (cosO=0.15) diffuse+specular energy conservation (both lower and upper bounds)
    {
        Vec3f woGraze = Normalize(Vec3f(sqrtf(1.0f - 0.15f * 0.15f), 0.0f, 0.15f));
        MatrixResult rPrinc = sweepSingle(MakePrincipledMaterial(Vec3f(1.0f), 0.0f, 0.3f), nullptr,
                                          woGraze, 1.0f, 1.5f, false, 11111u, false);
        MatrixResult rPlast = sweepSingle(MakePlasticMaterial(Vec3f(1.0f), Vec3f(1.0f), 0.3f),
                                          nullptr, woGraze, 1.0f, 1.5f, false, 11112u, false);
        TEST_ASSERT(rPrinc.ok && rPrinc.reflAcc >= 0.75f && rPrinc.reflAcc <= 1.03f && rPlast.ok &&
                        rPlast.reflAcc >= 0.75f && rPlast.reflAcc <= 1.03f,
                    "Grazing diffuse+specular furnace violated [0.75, 1.03] conservation");
    }

    // Non-gray 3-channel kTranslucent integral + Clearcoat boost/PDF + specularFactor=0 suppression
    {
        GpuMaterial colTrans =
            MakeTranslucentMaterial(Vec3f(0.45f, 0.25f, 0.15f), Vec3f(0.35f, 0.55f, 0.65f));
        Vec3f sumRgb(0.0f);
        for (uint32_t i = 0u; i < kSamples; ++i) {
            BSDFSample bs = SampleBSDF(colTrans, woOblique, SobolSample2D(i, 0u, 6666u),
                                       SobolSample1D(i, 2u, 7777u));
            TEST_ASSERT(bs.valid && bs.pdf > 0.0f, "Invalid colored translucent sample");
            sumRgb += bs.f * (fabsf(bs.wiLocal.z) / bs.pdf);
        }
        TEST_ASSERT(Length(sumRgb / static_cast<float>(kSamples) - Vec3f(0.80f)) < 0.05f,
                    "Non-gray translucent 3-channel energy integral mismatch");

        Vec3f wiSpec(-woOblique.x, -woOblique.y, woOblique.z);
        GpuMaterial baseMat = MakePrincipledMaterial(Vec3f(0.2f, 0.3f, 0.7f), 0.0f, 0.45f, 1.5f);
        GpuMaterial coatMat = baseMat;
        coatMat.clearcoat = 1.0f;
        coatMat.clearcoatRoughness = 0.06f;
        float pdfBase = 0.0f, pdfCoat = 0.0f;
        Vec3f fBase = EvalGlossyBSDF(baseMat, woOblique, wiSpec, &pdfBase);
        Vec3f fCoat = EvalGlossyBSDF(coatMat, woOblique, wiSpec, &pdfCoat);
        TEST_ASSERT(Luminance(fCoat) > Luminance(fBase) * 2.0f && pdfCoat > 0.0f,
                    "Clearcoat failed to amplify specular lobe");
        for (uint32_t i = 0u; i < 256u; ++i) {
            BSDFSample s = SampleGlossyBSDF(coatMat, woOblique, SobolSample2D(i, 0u, 0x1357u),
                                            SobolSample1D(i, 2u, 0x2468u));
            if (s.valid && s.pdf > 1e-6f) {
                float ePdf = 0.0f;
                EvalGlossyBSDF(coatMat, woOblique, s.wiLocal, &ePdf);
                TEST_ASSERT(fabsf(ePdf - s.pdf) < 1e-4f, "Clearcoat Sample/Eval PDF mismatch");
            }
        }
        GpuMaterial specZeroMat =
            MakePrincipledMaterial(Vec3f(0.6f, 0.2f, 0.1f), 0.0f, 0.05f, 1.5f);
        specZeroMat.specularFactor = 0.0f;
        Vec3f fSpecZero = EvalGlossyBSDF(specZeroMat, woOblique, wiSpec);
        Vec3f expEon = EvalEonDiffuse(specZeroMat.albedo, specZeroMat.roughness, woOblique, wiSpec);
        TEST_ASSERT(Length(fSpecZero - expEon) < 1e-4f,
                    "specularFactor=0 must suppress dielectric specular lobe");
    }

    {
        GpuMaterial goldGrazing =
            MakeMetalMaterial(Vec3f(0.18f, 0.42f, 1.37f), Vec3f(3.42f, 2.35f, 1.77f), 0.12f);
        for (float cosO : {5e-7f, 1e-6f, 1e-5f}) {
            Vec3f woG = Normalize(Vec3f(sqrtf(fmaxf(0.0f, 1.0f - cosO * cosO)), 0.0f, cosO));
            for (uint32_t i = 0u; i < 64u; ++i) {
                Vec2f u = SobolSample2D(i, 0u, 0x2468u);
                float uChoice = SobolSample1D(i, 2u, 0x2468u);
                BSDFSample s = SampleGlossyBSDF(goldGrazing, woG, u, uChoice);
                if (!s.valid) continue;
                Vec3f weight = s.f * (fabsf(s.wiLocal.z) / s.pdf);
                TEST_ASSERT(IsFinite(weight) && MaxComponent(weight) <= 2.5f,
                            "Grazing GGX metal BSDF sample weight must remain bounded");
                float ePdf = 0.0f;
                Vec3f eF = EvalGlossyBSDF(goldGrazing, woG, s.wiLocal, &ePdf);
                TEST_ASSERT(fabsf(ePdf - s.pdf) <= 1e-3f * fmaxf(1.0f, s.pdf) &&
                                Length(eF - s.f) <= 1e-3f * fmaxf(1.0f, Length(s.f)),
                            "Grazing GGX metal Sample/Eval mismatch");
            }
        }
    }

    std::printf("[PASS] TestBsdfMatrixOracle (types=%u, mix=%u, uberGrid=%u)\n", testedTypes,
                mixIdx, uberIdx);
    return true;
}

bool TestP22Slice1PolarizedThinFilmOracle() {
    // -----------------------------------------------------------------------
    // (a) Direct 380..780 nm CIE numerical integration of exact polarized Airy
    //     vs EvalThinFilmAiryRGBChannel across dielectrics, conductors, angles,
    //     non-air incident media, and thicknesses.
    // -----------------------------------------------------------------------
    auto integrateAiryCieRgb = [](float cosTheta1, float eta1, float eta2, float eta3, float k3,
                                  float thicknessNm) -> Vec3f {
        constexpr int kSteps = 400; // 1 nm spacing over [380, 780] nm
        constexpr float kLamStart = 380.0f;
        constexpr float kLamEnd = 780.0f;
        constexpr float kDlam = (kLamEnd - kLamStart) / static_cast<float>(kSteps);

        Vec3f xyzNum(0.0f);
        Vec3f xyzWhite(0.0f);
        for (int i = 0; i < kSteps; ++i) {
            float lam = kLamStart + (static_cast<float>(i) + 0.5f) * kDlam;
            Vec3f cie = EvalCieXYZ(lam);
            float R = EvalThinFilmAirySpectral(cosTheta1, eta1, eta2, eta3, k3, thicknessNm, lam);
            if (!(R >= -1e-6f && R <= 1.0f + 1e-6f && std::isfinite(R))) {
                return Vec3f(-1.0f);
            }
            xyzNum += cie * (R * kDlam);
            xyzWhite += cie * kDlam;
        }
        // Normalize to D65 white point (matching Momonga's kCieNormX/Y/Z convention)
        Vec3f xyzD65((xyzNum.x / xyzWhite.x) * 0.95047f, (xyzNum.y / xyzWhite.y) * 1.00000f,
                     (xyzNum.z / xyzWhite.z) * 1.08883f);
        return ClampVec(XYZToLinearRGB(xyzD65), 0.0f, 1.0f);
    };

    // Verify EvalSensitivity(0, 0) D65 white-point calibration
    Vec3f sensZero = EvalSensitivity(0.0f, 0.0f);
    TEST_ASSERT(fabsf(sensZero.x - 1.0f) < 0.01f && fabsf(sensZero.y - 1.0f) < 0.01f &&
                    fabsf(sensZero.z - 1.0f) < 0.01f,
                "EvalSensitivity(0, 0) must map flat white to D65 linear sRGB (1,1,1)");

    struct SubstrateCase {
        const char* name;
        float eta2;
        float eta3;
        float k3;
    };
    const SubstrateCase substrates[] = {
        {"dielectric-1.5", 1.38f, 1.50f, 0.0f}, {"soap-bubble-1.0", 1.333f, 1.00f, 0.0f},
        {"dielectric-2.4", 1.45f, 2.40f, 0.0f}, {"gold", 1.45f, 0.18f, 3.00f},
        {"copper", 1.45f, 0.27f, 3.40f},        {"chrome", 1.45f, 3.18f, 3.30f},
    };
    const float cosAngles[] = {1.0f, 0.7f, 0.3f, 0.1f};
    const float incidentEtas[] = {1.0f, 1.333f};
    const float thicknesses[] = {0.0f, 50.0f, 200.0f, 400.0f, 750.0f, 1200.0f, 2000.0f};

    float maxAbsErr = 0.0f;
    float sumSqErr = 0.0f;
    uint32_t totalChecked = 0u;
    const char* worstSub = "";
    float worstEta1 = 1.0f;
    float worstCos = 1.0f;
    float worstD = 0.0f;

    for (const auto& sub : substrates) {
        for (float eta1 : incidentEtas) {
            for (float cosT : cosAngles) {
                for (float dNm : thicknesses) {
                    Vec3f refRgb = integrateAiryCieRgb(cosT, eta1, sub.eta2, sub.eta3, sub.k3, dNm);
                    Vec3f gotRgb =
                        EvalThinFilmAiryRGBChannel(cosT, eta1, sub.eta2, sub.eta3, sub.k3, dNm);
                    TEST_ASSERT(IsFinite(refRgb) && refRgb.x >= 0.0f,
                                "Spectral Airy returned out-of-range or NaN");
                    TEST_ASSERT(IsFinite(gotRgb) && gotRgb.x >= 0.0f && gotRgb.x <= 1.0f &&
                                    gotRgb.y >= 0.0f && gotRgb.y <= 1.0f && gotRgb.z >= 0.0f &&
                                    gotRgb.z <= 1.0f,
                                "RGB Airy returned out-of-range [0,1] or NaN");
                    float err =
                        fmaxf(fabsf(gotRgb.x - refRgb.x),
                              fmaxf(fabsf(gotRgb.y - refRgb.y), fabsf(gotRgb.z - refRgb.z)));
                    if (err > maxAbsErr) {
                        maxAbsErr = err;
                        worstSub = sub.name;
                        worstEta1 = eta1;
                        worstCos = cosT;
                        worstD = dNm;
                    }
                    Vec3f diff = gotRgb - refRgb;
                    sumSqErr += Dot(diff, diff) / 3.0f;
                    ++totalChecked;
                }
            }
        }
    }
    float rmsErr = sqrtf(sumSqErr / static_cast<float>(totalChecked));
    if (maxAbsErr > 0.08f || rmsErr > 0.02f) {
        std::fprintf(stderr,
                     "FAIL: CIE integral parity maxAbsErr=%.4f rmsErr=%.4f (worst=%s eta1=%.3f "
                     "cos=%.2f d=%.0fnm)\n",
                     maxAbsErr, rmsErr, worstSub, worstEta1, worstCos, worstD);
        return false;
    }

    // -----------------------------------------------------------------------
    // (b) Exact physical limits: d=0, eta2==eta1, eta2==eta3, TIR 1->2, TIR 2->3
    // -----------------------------------------------------------------------
    for (float cosT : cosAngles) {
        // d = 0 matches uncoated dielectric & conductor Fresnel
        float refDiel = FresnelDielectric(cosT, 1.0f, 1.5f);
        Vec3f rgbD0 = EvalThinFilmAiryRGBChannel(cosT, 1.0f, 1.38f, 1.5f, 0.0f, 0.0f);
        float specD0 = EvalThinFilmAirySpectral(cosT, 1.0f, 1.38f, 1.5f, 0.0f, 0.0f, 550.0f);
        TEST_ASSERT(fabsf(rgbD0.x - refDiel) < 1e-4f && fabsf(specD0 - refDiel) < 1e-4f,
                    "d=0 dielectric limit failed");

        float refCond = FresnelConductor(cosT, Vec3f(1.333f), Vec3f(0.18f), Vec3f(3.0f)).x;
        Vec3f rgbCondD0 = EvalThinFilmAiryRGBChannel(cosT, 1.333f, 1.45f, 0.18f, 3.0f, 0.0f);
        float specCondD0 = EvalThinFilmAirySpectral(cosT, 1.333f, 1.45f, 0.18f, 3.0f, 0.0f, 550.0f);
        TEST_ASSERT(fabsf(rgbCondD0.x - refCond) < 1e-4f && fabsf(specCondD0 - refCond) < 1e-4f,
                    "d=0 conductor limit (non-air eta1) failed");

        // eta2 == eta1 matches uncoated 1->3 Fresnel regardless of thickness
        Vec3f rgbMatch12 = EvalThinFilmAiryRGBChannel(cosT, 1.333f, 1.333f, 0.27f, 3.4f, 450.0f);
        float specMatch12 =
            EvalThinFilmAirySpectral(cosT, 1.333f, 1.333f, 0.27f, 3.4f, 450.0f, 520.0f);
        float ref13 = FresnelConductor(cosT, Vec3f(1.333f), Vec3f(0.27f), Vec3f(3.4f)).x;
        TEST_ASSERT(fabsf(rgbMatch12.x - ref13) < 1e-4f && fabsf(specMatch12 - ref13) < 1e-4f,
                    "eta2==eta1 limit failed");

        // eta2 == eta3 (k3 = 0) matches |r12|^2 regardless of thickness
        float ref12 = FresnelDielectric(cosT, 1.0f, 1.6f);
        Vec3f rgbMatch23 = EvalThinFilmAiryRGBChannel(cosT, 1.0f, 1.6f, 1.6f, 0.0f, 380.0f);
        float specMatch23 = EvalThinFilmAirySpectral(cosT, 1.0f, 1.6f, 1.6f, 0.0f, 380.0f, 610.0f);
        TEST_ASSERT(fabsf(rgbMatch23.x - ref12) < 1e-4f && fabsf(specMatch23 - ref12) < 1e-4f,
                    "eta2==eta3 limit failed");
    }
    // TIR at interface 1->2 (eta1=1.5 > eta2=1.0, sinTheta1=sqrt(0.75)=0.866 > 1/1.5)
    Vec3f tir12Rgb = EvalThinFilmAiryRGBChannel(0.5f, 1.5f, 1.0f, 1.5f, 0.0f, 300.0f);
    float tir12Spec = EvalThinFilmAirySpectral(0.5f, 1.5f, 1.0f, 1.5f, 0.0f, 300.0f, 550.0f);
    TEST_ASSERT(fabsf(tir12Rgb.x - 1.0f) < 1e-5f && fabsf(tir12Spec - 1.0f) < 1e-5f,
                "TIR at 1->2 must equal 1.0");
    // TIR at interface 2->3 (eta1=1.5, eta2=1.6, eta3=1.0, k3=0, cosTheta1=0.5 -> s1=1.30 > 1.0)
    Vec3f tir23Rgb = EvalThinFilmAiryRGBChannel(0.5f, 1.5f, 1.6f, 1.0f, 0.0f, 300.0f);
    float tir23Spec = EvalThinFilmAirySpectral(0.5f, 1.5f, 1.6f, 1.0f, 0.0f, 300.0f, 550.0f);
    TEST_ASSERT(fabsf(tir23Rgb.x - 1.0f) < 1e-5f && fabsf(tir23Spec - 1.0f) < 1e-5f,
                "TIR at 2->3 must equal 1.0");

    // -----------------------------------------------------------------------
    // (c) Directional-albedo energy conservation (<= 1.02) & Sample/Eval PDF parity
    //     on thin-film kPrincipled, kMetal, kGlass, kPlastic, kLayered.
    // -----------------------------------------------------------------------
    constexpr uint32_t kSamples = 4096u;
    Vec3f wo = Normalize(Vec3f(0.45f, 0.15f, 0.8803f));

    auto checkThinFilmBsdf = [&](const char* name, const GpuMaterial& mat,
                                 const GpuMaterial* allMats, bool isGlass, bool isLayered,
                                 float etaI, float etaT, bool expectTotalOne) -> bool {
        Vec3f reflSum(0.0f);
        Vec3f transSum(0.0f);
        uint32_t validCount = 0u;
        for (uint32_t s = 0u; s < kSamples; ++s) {
            Vec2f u = SobolSample2D(s, 0u, 4242u);
            float uc = SobolSample1D(s, 2u, 4242u);
            BSDFSample bs{};
            if (isLayered) {
                bs = SampleLayeredBSDF(mat, allMats, wo, u, uc, s);
            } else if (isGlass) {
                bs = SampleGlassMirrorBSDF(mat, wo, u, uc, etaI, etaT, kDielectricELutHost,
                                           kDielectricEAvgHost);
            } else {
                bs = SampleGlossyBSDF(mat, wo, u, uc, nullptr, kSheenLtcLutHost);
            }
            if (!bs.valid || bs.pdf <= 0.0f) continue;
            ++validCount;
            TEST_ASSERT(IsFinite(bs.f) && IsFinite(bs.wiLocal) && std::isfinite(bs.pdf),
                        "Thin-film BSDF sample non-finite");
            if (!bs.isDelta) {
                float ePdf = 0.0f;
                Vec3f eF(0.0f);
                if (isLayered) {
                    eF = EvalLayeredBSDF(mat, allMats, wo, bs.wiLocal, s, &ePdf);
                } else if (isGlass) {
                    eF = EvalGlassMirrorBSDF(mat, wo, bs.wiLocal, &ePdf, etaI, etaT,
                                             kDielectricELutHost, kDielectricEAvgHost);
                } else {
                    eF = EvalGlossyBSDF(mat, wo, bs.wiLocal, &ePdf, nullptr, kSheenLtcLutHost);
                }
                float pdfErr = fabsf(ePdf - bs.pdf) / fmaxf(1.0f, bs.pdf);
                float fErr = isLayered ? 0.0f : (Length(eF - bs.f) / fmaxf(1.0f, Length(bs.f)));
                if (!IsFinite(eF) || pdfErr > 2e-4f || fErr > 2e-4f) {
                    std::fprintf(stderr,
                                 "FAIL: Thin-film %s Sample/Eval mismatch pdfErr=%g fErr=%g\n",
                                 name, pdfErr, fErr);
                    return false;
                }
            }
            Vec3f w = bs.f * (fabsf(bs.wiLocal.z) / bs.pdf);
            if (bs.isTransmission) {
                bool thinWalled = (mat.flags & kMatFlagThinWalled) != 0u;
                if (isGlass && !thinWalled) {
                    w *= (etaT * etaT) / (etaI * etaI);
                }
                transSum += w;
            } else {
                reflSum += w;
            }
        }
        TEST_ASSERT(validCount >= kSamples / 2u, "Too few valid samples on thin-film BSDF");
        Vec3f reflAlb = reflSum / static_cast<float>(kSamples);
        Vec3f transAlb = transSum / static_cast<float>(kSamples);
        Vec3f totAlb = reflAlb + transAlb;
        float maxTot = MaxComponent(totAlb);
        if (maxTot > 1.02f) {
            std::fprintf(
                stderr, "FAIL: Thin-film %s exceeded energy conservation: total=(%.4f,%.4f,%.4f)\n",
                name, totAlb.x, totAlb.y, totAlb.z);
            return false;
        }
        if (expectTotalOne) {
            float minTot = fminf(fminf(totAlb.x, totAlb.y), totAlb.z);
            if (minTot < 0.94f || maxTot > 1.02f || MaxComponent(reflAlb) < 0.01f ||
                MaxComponent(transAlb) < 0.50f) {
                std::fprintf(
                    stderr,
                    "FAIL: Thin-film glass %s refl=(%.3f,%.3f,%.3f) trans=(%.3f,%.3f,%.3f) "
                    "total=(%.3f,%.3f,%.3f)\n",
                    name, reflAlb.x, reflAlb.y, reflAlb.z, transAlb.x, transAlb.y, transAlb.z,
                    totAlb.x, totAlb.y, totAlb.z);
                return false;
            }
        }
        return true;
    };

    GpuMaterial tfPrincipledDiel = MakePrincipledMaterial(Vec3f(1.0f), 0.0f, 0.35f, 1.5f);
    tfPrincipledDiel.iridescence = 1.0f;
    tfPrincipledDiel.iridescenceIor = 1.65f;
    tfPrincipledDiel.iridescenceThicknessNm = 400.0f;
    if (!checkThinFilmBsdf("kPrincipled(diel)", tfPrincipledDiel, nullptr, false, false, 1.0f, 1.5f,
                           false))
        return false;

    GpuMaterial tfPrincipledMet = MakePrincipledMaterial(Vec3f(0.95f, 0.78f, 0.45f), 1.0f, 0.30f);
    tfPrincipledMet.iridescence = 1.0f;
    tfPrincipledMet.iridescenceIor = 1.45f;
    tfPrincipledMet.iridescenceThicknessNm = 350.0f;
    if (!checkThinFilmBsdf("kPrincipled(metal)", tfPrincipledMet, nullptr, false, false, 1.0f, 1.5f,
                           false))
        return false;

    GpuMaterial tfMetalRough =
        MakeMetalMaterial(Vec3f(0.18f, 0.42f, 1.37f), Vec3f(3.42f, 2.35f, 1.77f), 0.35f);
    tfMetalRough.iridescence = 1.0f;
    tfMetalRough.iridescenceIor = 1.45f;
    tfMetalRough.iridescenceThicknessNm = 360.0f;
    if (!checkThinFilmBsdf("kMetal(rough)", tfMetalRough, nullptr, false, false, 1.0f, 1.5f, false))
        return false;

    GpuMaterial tfMetalSmooth =
        MakeMetalMaterial(Vec3f(0.18f, 0.42f, 1.37f), Vec3f(3.42f, 2.35f, 1.77f), 0.0f);
    tfMetalSmooth.iridescence = 1.0f;
    tfMetalSmooth.iridescenceIor = 1.45f;
    tfMetalSmooth.iridescenceThicknessNm = 360.0f;
    if (!checkThinFilmBsdf("kMetal(smooth)", tfMetalSmooth, nullptr, false, false, 1.0f, 1.5f,
                           false))
        return false;

    GpuMaterial tfGlassRough = MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.35f);
    tfGlassRough.iridescence = 1.0f;
    tfGlassRough.iridescenceIor = 1.80f;
    tfGlassRough.iridescenceThicknessNm = 380.0f;
    if (!checkThinFilmBsdf("kGlass(rough)", tfGlassRough, nullptr, true, false, 1.0f, 1.5f, true))
        return false;

    GpuMaterial tfGlassSmooth = MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.0f);
    tfGlassSmooth.iridescence = 1.0f;
    tfGlassSmooth.iridescenceIor = 1.80f;
    tfGlassSmooth.iridescenceThicknessNm = 380.0f;
    if (!checkThinFilmBsdf("kGlass(smooth)", tfGlassSmooth, nullptr, true, false, 1.0f, 1.5f, true))
        return false;

    GpuMaterial tfSoapBubble = MakeGlassMaterial(Vec3f(1.0f), 1.0f, 0.0f);
    tfSoapBubble.flags |= kMatFlagThinWalled;
    tfSoapBubble.iridescence = 1.0f;
    tfSoapBubble.iridescenceIor = 1.333f;
    tfSoapBubble.iridescenceThicknessNm = 420.0f;
    if (!checkThinFilmBsdf("kGlass(soap-bubble)", tfSoapBubble, nullptr, true, false, 1.0f, 1.0f,
                           true))
        return false;

    GpuMaterial tfPlastic = MakePlasticMaterial(Vec3f(1.0f), Vec3f(1.0f), 0.35f, 1.5f);
    tfPlastic.iridescence = 1.0f;
    tfPlastic.iridescenceIor = 1.75f;
    tfPlastic.iridescenceThicknessNm = 400.0f;
    if (!checkThinFilmBsdf("kPlastic", tfPlastic, nullptr, false, false, 1.0f, 1.5f, false))
        return false;

    GpuMaterial layeredMats[2];
    layeredMats[0] = MakeMatteMaterial(Vec3f(1.0f), 0.0f);
    layeredMats[1] = MakeLayeredMaterial(0u, 1.5f, 0.25f, 0.0f, Vec3f(0.0f));
    layeredMats[1].iridescence = 1.0f;
    layeredMats[1].iridescenceIor = 1.75f;
    layeredMats[1].iridescenceThicknessNm = 400.0f;
    if (!checkThinFilmBsdf("kLayered", layeredMats[1], layeredMats, false, true, 1.0f, 1.5f, false))
        return false;

    // -----------------------------------------------------------------------
    // (d) Spectral vs RGB integrated parity on thin-film kMetal, kGlass,
    //     kPlastic, kPrincipled.
    // -----------------------------------------------------------------------
    DeviceSceneView hostScene{};
    hostScene.rgb2specLut = kRgb2SpecLutHost;
    hostScene.dielectricELut = kDielectricELutHost;
    hostScene.dielectricEAvgLut = kDielectricEAvgHost;
    hostScene.sheenLtcLut = kSheenLtcLutHost;

    Vec3f wiSpec = Normalize(Vec3f(-0.35f, 0.10f, 0.9314f));
    auto evalSpectralIntegratedRgb = [&](const GpuMaterial& mat, int catMode, const Vec3f& wiDir,
                                         float etaI, float etaT) -> Vec3f {
        constexpr uint32_t kSpecSamples = 128u;
        Vec3f rgbAcc(0.0f);
        for (uint32_t i = 0u; i < kSpecSamples; ++i) {
            float u = (static_cast<float>(i) + 0.5f) / static_cast<float>(kSpecSamples);
            SampledWavelengths sw = SampleHeroWavelengths(u);
            float4 f4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (catMode == 1) {
                f4 = EvalGlossyBsdfSpectral4(hostScene, mat, 0u, wo, wiDir, sw, nullptr);
            } else {
                f4 = EvalGlassMirrorBsdfSpectral4(hostScene, mat, 0u, wo, wiDir, sw, etaI, etaT,
                                                  kAirSpectralMediumIds, true, nullptr);
            }
            const float vals[4] = {f4.x, f4.y, f4.z, f4.w};
            rgbAcc += SpectralToLinearRGB(vals, sw.lambda, sw.pdf);
        }
        return rgbAcc / static_cast<float>(kSpecSamples);
    };

    // Neutral conductor for exact RGB-vs-Spectral thin-film comparison
    GpuMaterial tfMetalNeutral = MakeMetalMaterial(Vec3f(0.18f), Vec3f(3.0f), 0.35f);
    tfMetalNeutral.iridescence = 1.0f;
    tfMetalNeutral.iridescenceIor = 1.45f;
    tfMetalNeutral.iridescenceThicknessNm = 360.0f;

    struct SpecParityCase {
        const char* name = nullptr;
        const GpuMaterial* mat = nullptr;
        int catMode = 0;
        Vec3f wi;
    };
    const SpecParityCase specCases[] = {
        {"kMetal", &tfMetalNeutral, 1, wiSpec},
        {"kGlass", &tfGlassRough, 2, wiSpec},
        {"kPlastic", &tfPlastic, 1, wiSpec},
        {"kPrincipled", &tfPrincipledDiel, 1, wiSpec},
    };
    float maxSpecParityRelErr = 0.0f;
    for (const auto& sc : specCases) {
        Vec3f rgbRef = (sc.catMode == 1)
                           ? EvalGlossyBSDF(*sc.mat, wo, sc.wi, nullptr, nullptr, kSheenLtcLutHost)
                           : EvalGlassMirrorBSDF(*sc.mat, wo, sc.wi, nullptr, 1.0f, 1.5f,
                                                 kDielectricELutHost, kDielectricEAvgHost);
        Vec3f specInt = evalSpectralIntegratedRgb(*sc.mat, sc.catMode, sc.wi, 1.0f, 1.5f);
        float relErr = Length(specInt - rgbRef) / fmaxf(1e-3f, Length(rgbRef));
        if (relErr > maxSpecParityRelErr) maxSpecParityRelErr = relErr;
        if (relErr > 0.12f) {
            std::fprintf(stderr,
                         "FAIL: Spectral vs RGB parity on thin-film %s: rgb=(%.4f,%.4f,%.4f) "
                         "spec=(%.4f,%.4f,%.4f) relErr=%.4f\n",
                         sc.name, rgbRef.x, rgbRef.y, rgbRef.z, specInt.x, specInt.y, specInt.z,
                         relErr);
            return false;
        }
    }

    {
        Vec3f wiTrans = Normalize(Vec3f(-0.20f, 0.05f, -0.9785f));
        GpuMaterial tfGlassThin = tfGlassRough;
        tfGlassThin.flags |= kMatFlagThinWalled;
        struct GlassSpecCase {
            const char* name = nullptr;
            const GpuMaterial* mat = nullptr;
            Vec3f wi;
        };
        const GlassSpecCase gCases[] = {
            {"kGlass-trans", &tfGlassRough, wiTrans},
            {"kGlass-thin-refl", &tfGlassThin, wiSpec},
            {"kGlass-thin-trans", &tfGlassThin, wiTrans},
        };
        for (const auto& gc : gCases) {
            float pdfRgb = 0.0f;
            Vec3f rgbRef = EvalGlassMirrorBSDF(*gc.mat, wo, gc.wi, &pdfRgb, 1.0f, 1.5f,
                                               kDielectricELutHost, kDielectricEAvgHost);
            Vec3f specInt = evalSpectralIntegratedRgb(*gc.mat, 2, gc.wi, 1.0f, 1.5f);
            SampledWavelengths swCheck = SampleHeroWavelengths(0.42f);
            float pdfSpec = 0.0f;
            (void)EvalGlassMirrorBsdfSpectral4(hostScene, *gc.mat, 0u, wo, gc.wi, swCheck, 1.0f,
                                               1.5f, kAirSpectralMediumIds, true, &pdfSpec);
            TEST_ASSERT(fabsf(pdfSpec - pdfRgb) < 1e-5f,
                        "Spectral thin-film kGlass PDF diverged from RGB");
            float relErr = Length(specInt - rgbRef) / fmaxf(1e-3f, Length(rgbRef));
            if (relErr > 0.12f) {
                std::fprintf(stderr,
                             "FAIL: Spectral vs RGB parity on thin-film %s: rgb=(%.4f,%.4f,%.4f) "
                             "spec=(%.4f,%.4f,%.4f) relErr=%.4f\n",
                             gc.name, rgbRef.x, rgbRef.y, rgbRef.z, specInt.x, specInt.y, specInt.z,
                             relErr);
                return false;
            }
        }

        GpuMaterial dispIridGlass = tfGlassRough;
        dispIridGlass.dispersionAbbe = 35.0f;
        GpuMaterial dispIridThin = dispIridGlass;
        dispIridThin.flags |= kMatFlagThinWalled;
        SampledWavelengths swDisp = SampleHeroWavelengths(0.37f);
        for (const GpuMaterial* dm : {&dispIridGlass, &dispIridThin}) {
            for (const Vec3f& dWi : {wiSpec, wiTrans}) {
                float pdfDisp = 0.0f;
                float4 f4Disp =
                    EvalGlassMirrorBsdfSpectral4(hostScene, *dm, 0u, wo, dWi, swDisp, -1.0f, -1.0f,
                                                 kAirSpectralMediumIds, true, &pdfDisp);
                TEST_ASSERT(
                    IsFinite4(f4Disp) && f4Disp.x > 0.0f && std::isfinite(pdfDisp) &&
                        pdfDisp > 0.0f,
                    "Dispersive iridescent glass spectral eval must be finite and positive");
            }
        }
        GpuMaterial roughMirror = MakeMirrorMaterial(Vec3f(0.85f, 0.72f, 0.60f));
        roughMirror.roughness = 0.25f;
        roughMirror.roughnessV = 0.25f;
        float pdfMirRgb = 0.0f;
        Vec3f mirRgb = EvalGlassMirrorBSDF(roughMirror, wo, wiSpec, &pdfMirRgb);
        Vec3f mirSpec = evalSpectralIntegratedRgb(roughMirror, 2, wiSpec, 1.0f, 1.0f);
        float pdfMirSpec = 0.0f;
        (void)EvalGlassMirrorBsdfSpectral4(hostScene, roughMirror, 0u, wo, wiSpec, swDisp, 1.0f,
                                           1.0f, kAirSpectralMediumIds, true, &pdfMirSpec);
        float mirRelErr = Length(mirSpec - mirRgb) / fmaxf(1e-3f, Length(mirRgb));
        TEST_ASSERT(fabsf(pdfMirSpec - pdfMirRgb) < 1e-5f && mirRelErr < 0.08f,
                    "Rough mirror spectral eval diverged from RGB");
    }

    // Delta spectral weight parity on smooth thin-film kMetal and kGlass
    {
        GpuMaterial tfMetalSmoothNeutral = MakeMetalMaterial(Vec3f(0.18f), Vec3f(3.0f), 0.0f);
        tfMetalSmoothNeutral.iridescence = 1.0f;
        tfMetalSmoothNeutral.iridescenceIor = 1.45f;
        tfMetalSmoothNeutral.iridescenceThicknessNm = 360.0f;
        BSDFSample bsMet = SampleGlossyBSDF(tfMetalSmoothNeutral, wo, Vec2f(0.5f, 0.5f), 0.5f);
        TEST_ASSERT(bsMet.valid && bsMet.isDelta, "Smooth thin-film kMetal must be delta");
        Vec3f rgbRef = bsMet.f * (fabsf(bsMet.wiLocal.z) / bsMet.pdf);
        Vec3f specAcc(0.0f);
        for (uint32_t i = 0u; i < 128u; ++i) {
            float u = (static_cast<float>(i) + 0.5f) / 128.0f;
            SampledWavelengths sw = SampleHeroWavelengths(u);
            float4 w4 = EvalSampledBsdfWeight4<BsdfCategoryMode::kGlossy>(
                hostScene, tfMetalSmoothNeutral, 0u, wo, bsMet, kAirSpectralMediumIds, true, false,
                1.0f, 1.5f, sw.lambda[0], 0u, nullptr);
            const float vals[4] = {w4.x, w4.y, w4.z, w4.w};
            specAcc += SpectralToLinearRGB(vals, sw.lambda, sw.pdf);
        }
        specAcc = specAcc / 128.0f;
        float relErr = Length(specAcc - rgbRef) / fmaxf(1e-3f, Length(rgbRef));
        TEST_ASSERT(relErr < 0.10f, "Delta thin-film kMetal spectral weight mismatch");
    }
    {
        BSDFSample bsGlassR = SampleGlassMirrorBSDF(tfGlassSmooth, wo, Vec2f(0.5f, 0.5f), 0.001f);
        BSDFSample bsGlassT = SampleGlassMirrorBSDF(tfGlassSmooth, wo, Vec2f(0.5f, 0.5f), 0.999f);
        TEST_ASSERT(bsGlassR.valid && !bsGlassR.isTransmission && bsGlassT.valid &&
                        bsGlassT.isTransmission,
                    "Delta thin-film kGlass failed to sample both reflection and transmission");
        Vec3f rgbRefl = bsGlassR.f * (fabsf(bsGlassR.wiLocal.z) / bsGlassR.pdf);
        Vec3f rgbTrans = bsGlassT.f * (fabsf(bsGlassT.wiLocal.z) / bsGlassT.pdf);
        Vec3f specRefl(0.0f);
        Vec3f specTrans(0.0f);
        for (uint32_t i = 0u; i < 128u; ++i) {
            float u = (static_cast<float>(i) + 0.5f) / 128.0f;
            SampledWavelengths sw = SampleHeroWavelengths(u);
            float4 wR = EvalSampledBsdfWeight4<BsdfCategoryMode::kGlassMirror>(
                hostScene, tfGlassSmooth, 0u, wo, bsGlassR, kAirSpectralMediumIds, true, false,
                1.0f, 1.5f, sw.lambda[0], 0u, nullptr);
            float4 wT = EvalSampledBsdfWeight4<BsdfCategoryMode::kGlassMirror>(
                hostScene, tfGlassSmooth, 0u, wo, bsGlassT, kAirSpectralMediumIds, true, false,
                1.0f, 1.5f, sw.lambda[0], 0u, nullptr);
            const float vR[4] = {wR.x, wR.y, wR.z, wR.w};
            const float vT[4] = {wT.x, wT.y, wT.z, wT.w};
            specRefl += SpectralToLinearRGB(vR, sw.lambda, sw.pdf);
            specTrans += SpectralToLinearRGB(vT, sw.lambda, sw.pdf);
        }
        specRefl = specRefl / 128.0f;
        specTrans = specTrans / 128.0f;
        float relR = Length(specRefl - rgbRefl) / fmaxf(1e-3f, Length(rgbRefl));
        float relT = Length(specTrans - rgbTrans) / fmaxf(1e-3f, Length(rgbTrans));
        TEST_ASSERT(relR < 0.10f && relT < 0.10f,
                    "Delta thin-film kGlass spectral reflection/transmission weight mismatch");
    }

    std::printf("[PASS] TestP22Slice1PolarizedThinFilmOracle (cieCases=%u maxErr=%.4f "
                "rmsErr=%.4f worst=%s@eta1=%.3f,cos=%.2f,d=%.0fnm specParityRelErr=%.4f)\n",
                totalChecked, maxAbsErr, rmsErr, worstSub, worstEta1, worstCos, worstD,
                maxSpecParityRelErr);
    return true;
}

bool TestP22Slice2HairBsdfOracle() {
    // -----------------------------------------------------------------------
    // (a) HairBesselI0 / HairLogBesselI0 continuity at x = 12.0f and HairMp
    //     normalization over sinThetaI in [-1, 1] across v in {0.005..2.0}.
    // -----------------------------------------------------------------------
    TEST_ASSERT(fabsf(HairBesselI0(0.0f) - 1.0f) < 1e-6f, "HairBesselI0(0) must be 1");
    // Azimuthal TT symmetry at h = 0 around phi = +-2.5 rad
    {
        GpuMaterial symHair = MakeHairMaterial(0.2f, 0.5f, 0.25f, 0.25f, 1.55f);
        Vec3f woSym = Normalize(Vec3f(0.25f, 0.968f, 0.0f));
        float sinThI = 0.2f;
        float cosThI = sqrtf(1.0f - sinThI * sinThI);
        Vec3f wiPos(sinThI, cosThI * cosf(2.5f), cosThI * sinf(2.5f));
        Vec3f wiNeg(sinThI, cosThI * cosf(-2.5f), cosThI * sinf(-2.5f));
        float pPos = 0.0f, pNeg = 0.0f;
        Vec3f fPos = EvalHairBSDF(symHair, woSym, wiPos, &pPos);
        Vec3f fNeg = EvalHairBSDF(symHair, woSym, wiNeg, &pNeg);
        float asym = fabsf(fPos.x - fNeg.x) / fmaxf(1e-6f, fPos.x + fNeg.x);
        TEST_ASSERT(asym < 1e-3f && fabsf(pPos - pNeg) < 1e-4f,
                    "Hair TT azimuthal symmetry broken around phi=pi");
    }
    float logLeft = HairLogBesselI0(11.9999f);
    float logRight = HairLogBesselI0(12.0001f);
    float besselJump = fabsf(logRight - logLeft);
    TEST_ASSERT(std::isfinite(logLeft) && std::isfinite(logRight) && besselJump < 5e-4f,
                "HairLogBesselI0 discontinuous at x = 12.0f");

    const float mpVs[] = {0.005f, 0.05f, 0.1f, 0.5f, 2.0f};
    const float mpSinOs[] = {-0.6f, 0.0f, 0.5f};
    float maxMpIntErr = 0.0f;
    for (float v : mpVs) {
        for (float sinO : mpSinOs) {
            float cosO = sqrtf(fmaxf(1e-6f, 1.0f - sinO * sinO));
            constexpr int kQuad = 4096;
            float ds = 2.0f / static_cast<float>(kQuad);
            float integral = 0.0f;
            for (int k = 0; k < kQuad; ++k) {
                float sinI = -1.0f + (static_cast<float>(k) + 0.5f) * ds;
                float cosI = sqrtf(fmaxf(1e-6f, 1.0f - sinI * sinI));
                float mp = HairMp(cosI, cosO, sinI, sinO, v);
                TEST_ASSERT(std::isfinite(mp) && mp >= 0.0f, "HairMp non-finite or negative");
                integral += mp * ds;
            }
            float err = fabsf(integral - 1.0f);
            if (err > maxMpIntErr) maxMpIntErr = err;
            if (err > 5e-3f) {
                std::fprintf(stderr, "FAIL: HairMp integral=%.5f (v=%.4f sinO=%.2f)\n", integral, v,
                             sinO);
                return false;
            }
        }
    }

    // -----------------------------------------------------------------------
    // (b) sigma_a = 0 white-furnace directional albedo == 1.0 across h,
    //     alpha, beta_m/beta_n, medulla, and Dual Scattering.
    // -----------------------------------------------------------------------
    auto computeFurnace = [&](const GpuMaterial& mat, const GpuMaterialExt& ext, const Vec3f& wo,
                              float h, uint32_t kN, uint32_t seed) -> Vec3f {
        Vec3f acc(0.0f);
        for (uint32_t i = 0u; i < kN; ++i) {
            Vec2f u = SobolSample2D(i, 0u, seed);
            float uc = SobolSample1D(i, 2u, seed);
            BSDFSample bs = SampleHairBSDF(mat, wo, u, uc, h, &ext);
            if (!bs.valid || bs.pdf <= 0.0f) continue;
            acc += bs.f * (fabsf(bs.wiLocal.z) / bs.pdf);
        }
        return acc / static_cast<float>(kN);
    };

    const Vec3f woFurnace = Normalize(Vec3f(0.35f, 0.25f, 0.9027f));
    const float hVals[] = {-0.85f, -0.4f, 0.0f, 0.4f, 0.85f};
    const float alphaVals[] = {0.0f, 2.0f, 5.0f};
    const float betaVals[] = {0.15f, 0.35f, 0.70f};
    float furnaceMin = 1e9f;
    float furnaceMax = -1e9f;
    uint32_t furnaceSeed = 2201u;
    for (float beta : betaVals) {
        GpuMaterial whiteMat = MakeHairMaterial(0.0f, 0.0f, beta, beta, 1.55f);
        for (float alpha : alphaVals) {
            for (float h : hVals) {
                GpuMaterialExt ext{};
                InitDefaultMaterialExt(&ext);
                ext.hairCuticleAngle = alpha;
                Vec3f alb = computeFurnace(whiteMat, ext, woFurnace, h, 1024u, furnaceSeed++);
                float l = Luminance(alb);
                if (l < furnaceMin) furnaceMin = l;
                if (l > furnaceMax) furnaceMax = l;
                if (fabsf(l - 1.0f) > 0.035f) {
                    std::fprintf(stderr,
                                 "FAIL: Hair white furnace=%.4f (beta=%.2f alpha=%.1f h=%.2f)\n", l,
                                 beta, alpha, h);
                    return false;
                }
            }
        }
    }
    // Medulla (inside & outside medulla radius) and Dual Scattering white furnace
    {
        GpuMaterial whiteMat = MakeHairMaterial(0.0f, 0.0f, 0.30f, 0.30f, 1.55f);
        GpuMaterialExt medExt{};
        InitDefaultMaterialExt(&medExt);
        medExt.hairMedullaWeight = 0.6f;
        medExt.hairMedullaRadius = 0.7f;
        for (float hMed : {0.2f, 0.85f}) {
            float l = Luminance(computeFurnace(whiteMat, medExt, woFurnace, hMed, 2048u, 9101u));
            if (l < furnaceMin) furnaceMin = l;
            if (l > furnaceMax) furnaceMax = l;
            TEST_ASSERT(fabsf(l - 1.0f) < 0.03f,
                        "Hair medulla white furnace violated energy conservation");
        }
        GpuMaterialExt dsExt{};
        InitDefaultMaterialExt(&dsExt);
        dsExt.hairDualScatter = 0.5f;
        float lDs = Luminance(computeFurnace(whiteMat, dsExt, woFurnace, 0.35f, 2048u, 9107u));
        if (lDs < furnaceMin) furnaceMin = lDs;
        if (lDs > furnaceMax) furnaceMax = lDs;
        TEST_ASSERT(fabsf(lDs - 1.0f) < 0.03f,
                    "Hair Dual Scattering white furnace violated energy conservation");
    }

    // -----------------------------------------------------------------------
    // (c) SampleHairBSDF vs EvalHairBSDF PDF parity (pointwise + chi-squared)
    // -----------------------------------------------------------------------
    float chi2PerDof = 0.0f;
    float maxPdfRelDiff = 0.0f;
    {
        GpuMaterial chiMat = MakeHairMaterial(0.35f, 0.40f, 0.28f, 0.32f, 1.55f);
        GpuMaterialExt chiExt{};
        InitDefaultMaterialExt(&chiExt);
        chiExt.hairCuticleAngle = 3.5f;
        chiExt.hairMedullaWeight = 0.4f;
        chiExt.hairMedullaRadius = 0.6f;
        chiExt.hairDualScatter = 0.4f;
        const float hChi = 0.45f;
        const Vec3f woChi = Normalize(Vec3f(0.28f, 0.18f, 0.9429f));
        const float phiOChi = atan2f(woChi.y, woChi.z);

        constexpr int kThetaBins = 8;
        constexpr int kPhiBins = 12;
        constexpr int kTotalBins = kThetaBins * kPhiBins;
        std::vector<float> observed(kTotalBins, 0.0f);
        std::vector<float> expected(kTotalBins, 0.0f);

        constexpr uint32_t kChiSamples = 16384u;
        uint32_t rng = 0x517CC1B7u;
        auto nextU = [&]() -> float {
            rng = rng * 1664525u + 1013904223u;
            return static_cast<float>(rng >> 8) * (1.0f / 16777216.0f);
        };
        for (uint32_t i = 0u; i < kChiSamples; ++i) {
            Vec2f u(nextU(), nextU());
            float uc = nextU();
            BSDFSample bs = SampleHairBSDF(chiMat, woChi, u, uc, hChi, &chiExt);
            TEST_ASSERT(bs.valid && bs.pdf > 0.0f && IsFinite(bs.f),
                        "SampleHairBSDF produced invalid sample in chi-squared test");
            float evalPdf = 0.0f;
            Vec3f evalF = EvalHairBSDF(chiMat, woChi, bs.wiLocal, &evalPdf, hChi, &chiExt);
            float pdfDiff = fabsf(bs.pdf - evalPdf) / fmaxf(1e-5f, evalPdf);
            float fDiff = Length(bs.f - evalF) / fmaxf(1e-5f, Length(evalF));
            if (pdfDiff > maxPdfRelDiff) maxPdfRelDiff = pdfDiff;
            TEST_ASSERT(pdfDiff < 1e-4f && fDiff < 1e-4f,
                        "SampleHairBSDF and EvalHairBSDF disagree on pdf or f");

            float sinI = Clamp(bs.wiLocal.x, -0.999999f, 0.999999f);
            float phiRel = HairWrapAnglePi(atan2f(bs.wiLocal.y, bs.wiLocal.z) - phiOChi);
            int tb = static_cast<int>((sinI + 1.0f) * 0.5f * static_cast<float>(kThetaBins));
            if (tb < 0) tb = 0;
            if (tb >= kThetaBins) tb = kThetaBins - 1;
            int pb = static_cast<int>((phiRel + kPi) / (2.0f * kPi) * static_cast<float>(kPhiBins));
            if (pb < 0) pb = 0;
            if (pb >= kPhiBins) pb = kPhiBins - 1;
            observed[tb * kPhiBins + pb] += 1.0f;
        }

        // Integrate EvalHairBSDF pdf over each bin via 4x4 midpoint quadrature
        float pdfIntegral = 0.0f;
        const float dSinBin = 2.0f / static_cast<float>(kThetaBins);
        const float dPhiBin = (2.0f * kPi) / static_cast<float>(kPhiBins);
        constexpr int kSub = 4;
        const float dSinSub = dSinBin / static_cast<float>(kSub);
        const float dPhiSub = dPhiBin / static_cast<float>(kSub);
        for (int tb = 0; tb < kThetaBins; ++tb) {
            for (int pb = 0; pb < kPhiBins; ++pb) {
                float binProb = 0.0f;
                for (int st = 0; st < kSub; ++st) {
                    float sinI = -1.0f + (tb + (st + 0.5f) / kSub) * dSinBin;
                    float cosI = sqrtf(fmaxf(1e-6f, 1.0f - sinI * sinI));
                    for (int sp = 0; sp < kSub; ++sp) {
                        float phiRel = -kPi + (pb + (sp + 0.5f) / kSub) * dPhiBin;
                        float phiI = phiOChi + phiRel;
                        Vec3f wi(sinI, cosI * sinf(phiI), cosI * cosf(phiI));
                        float p = 0.0f;
                        EvalHairBSDF(chiMat, woChi, wi, &p, hChi, &chiExt);
                        binProb += p * dSinSub * dPhiSub;
                    }
                }
                pdfIntegral += binProb;
                expected[tb * kPhiBins + pb] = binProb * static_cast<float>(kChiSamples);
            }
        }
        TEST_ASSERT(fabsf(pdfIntegral - 1.0f) < 0.01f,
                    "EvalHairBSDF PDF does not integrate to 1.0 over the sphere");

        float chi2 = 0.0f;
        int validBins = 0;
        for (int b = 0; b < kTotalBins; ++b) {
            if (expected[b] >= 5.0f) {
                float diff = observed[b] - expected[b];
                chi2 += (diff * diff) / expected[b];
                ++validBins;
            }
        }
        TEST_ASSERT(validBins >= 20, "Too few populated bins in Hair chi-squared test");
        chi2PerDof = chi2 / static_cast<float>(validBins - 1);
        if (chi2PerDof > 2.2f) {
            std::fprintf(stderr, "FAIL: Hair chi2/dof=%.3f (validBins=%d, pdfInt=%.4f)\n",
                         chi2PerDof, validBins, pdfIntegral);
            return false;
        }
    }

    // -----------------------------------------------------------------------
    // (d) Azimuthal TRT caustic peak shift with h != 0 and cuticle tilt
    //     alpha = 4 deg R vs TRT longitudinal peak separation.
    // -----------------------------------------------------------------------
    float trtPeakErrRad = 0.0f;
    float tiltSepDeg = 0.0f;
    {
        const float hCaustic = 0.65f;
        const float eta = 1.55f;
        GpuMaterial cMat = MakeHairMaterial(0.0f, 0.0f, 0.12f, 0.10f, eta);
        GpuMaterialExt cExt{};
        InitDefaultMaterialExt(&cExt);
        cExt.hairColorMode = 1u;
        cExt.hairSigmaA = Vec3f(0.05f);
        cExt.hairCuticleAngle = 0.0f;

        Vec3f woC = Normalize(Vec3f(0.10f, 0.0f, 0.995f));
        float sinO = woC.x;
        float cosO = sqrtf(1.0f - sinO * sinO);
        float gammaO = asinf(hCaustic);
        float etaP = sqrtf(eta * eta - sinO * sinO) / cosO;
        float gammaT = asinf(Clamp(hCaustic / etaP, -0.9999f, 0.9999f));
        float targetPhiTRT = HairWrapAnglePi(HairPhi(2, gammaO, gammaT));

        // Isolate TRT by subtracting R (evaluated with very high absorption sigma_a = 100)
        GpuMaterialExt rOnlyExt = cExt;
        rOnlyExt.hairSigmaA = Vec3f(100.0f);

        float bestPhi = 0.0f;
        float bestVal = -1.0f;
        float sinI = -sinO;
        float cosI = cosO;
        // Scan within +-0.8 rad around targetPhiTRT (away from TT near pi)
        for (int k = -80; k <= 80; ++k) {
            float phi = HairWrapAnglePi(targetPhiTRT + static_cast<float>(k) * 0.01f);
            Vec3f wi(sinI, cosI * sinf(phi), cosI * cosf(phi));
            float fAll = EvalHairBSDF(cMat, woC, wi, nullptr, hCaustic, &cExt).x * fabsf(wi.z);
            float fR = EvalHairBSDF(cMat, woC, wi, nullptr, hCaustic, &rOnlyExt).x * fabsf(wi.z);
            float fTrt = fAll - fR;
            if (fTrt > bestVal) {
                bestVal = fTrt;
                bestPhi = phi;
            }
        }
        trtPeakErrRad = fabsf(HairWrapAnglePi(bestPhi - targetPhiTRT));
        Vec3f wiOpp(sinI, cosI * sinf(-targetPhiTRT), cosI * cosf(-targetPhiTRT));
        float fOpp = (EvalHairBSDF(cMat, woC, wiOpp, nullptr, hCaustic, &cExt).x -
                      EvalHairBSDF(cMat, woC, wiOpp, nullptr, hCaustic, &rOnlyExt).x) *
                     fabsf(wiOpp.z);
        TEST_ASSERT(trtPeakErrRad < 0.06f && bestVal > 2.0f * fOpp,
                    "Hair TRT azimuthal caustic peak did not shift to HairPhi(2, gammaO, gammaT)");

        // Cuticle tilt alpha = 4 deg longitudinal peak separation between R (+2a) and TRT (-4a)
        GpuMaterial tMat = MakeHairMaterial(0.0f, 0.0f, 0.10f, 0.25f, eta);
        GpuMaterialExt tExt{};
        InitDefaultMaterialExt(&tExt);
        tExt.hairColorMode = 1u;
        tExt.hairSigmaA = Vec3f(0.02f);
        tExt.hairCuticleAngle = 4.0f;
        GpuMaterialExt tROnly = tExt;
        tROnly.hairSigmaA = Vec3f(100.0f);

        Vec3f woT = Normalize(Vec3f(0.20f, 0.0f, 0.9798f));
        float thO = asinf(woT.x);
        float bestThR = 0.0f;
        float bestValR = -1.0f;
        float bestThTRT = 0.0f;
        float bestValTRT = -1.0f;
        for (int k = -200; k <= 200; ++k) {
            float thI = -thO + static_cast<float>(k) * 0.004f;
            if (fabsf(thI) >= 1.45f) continue;
            Vec3f wi(sinf(thI), 0.0f, cosf(thI));
            float valAll = EvalHairBSDF(tMat, woT, wi, nullptr, 0.0f, &tExt).x * fabsf(wi.z);
            float valR = EvalHairBSDF(tMat, woT, wi, nullptr, 0.0f, &tROnly).x * fabsf(wi.z);
            float valTRT = valAll - valR;
            if (valR > bestValR) {
                bestValR = valR;
                bestThR = thI;
            }
            if (valTRT > bestValTRT) {
                bestValTRT = valTRT;
                bestThTRT = thI;
            }
        }
        float alphaRad = 4.0f * (kPi / 180.0f);
        float errR = fabsf((bestThR + thO) - 2.0f * alphaRad);
        float errTRT = fabsf((bestThTRT + thO) - (-4.0f * alphaRad));
        tiltSepDeg = (bestThR - bestThTRT) * (180.0f / kPi);
        TEST_ASSERT(errR < 0.04f && errTRT < 0.06f && fabsf(tiltSepDeg - 24.0f) < 3.5f,
                    "Hair cuticle tilt alpha=4deg R/TRT peak separation mismatch");
    }

    // -----------------------------------------------------------------------
    // (e) All 4 color modes: Chiang melanin, direct sigma_a, Chiang Eq. 6
    //     color inversion, and PBRT direct eumelanin/pheomelanin.
    // -----------------------------------------------------------------------
    {
        // Mode 0: Chiang melanin -ln(1 - m)
        GpuMaterial m0Light = MakeHairMaterial(0.2f, 0.0f, 0.30f, 0.30f, 1.55f);
        GpuMaterial m0Dark = MakeHairMaterial(0.8f, 0.0f, 0.30f, 0.30f, 1.55f);
        GpuMaterialExt defExt{};
        InitDefaultMaterialExt(&defExt);
        Vec3f sigLight = ResolveHairSigmaA(m0Light, &defExt);
        Vec3f sigDark = ResolveHairSigmaA(m0Dark, &defExt);
        float expectedConc = -logf(1.0f - 0.8f);
        TEST_ASSERT(fabsf(sigDark.x - expectedConc * 0.419f) < 1e-4f && sigDark.z > sigLight.z,
                    "Hair Mode 0 Chiang melanin formula mismatch");

        // Mode 1: Direct sigma_a
        GpuMaterialExt m1Ext{};
        InitDefaultMaterialExt(&m1Ext);
        m1Ext.hairColorMode = 1u;
        m1Ext.hairSigmaA = Vec3f(0.15f, 0.55f, 1.40f);
        Vec3f sigM1 = ResolveHairSigmaA(m0Light, &m1Ext);
        TEST_ASSERT(Length(sigM1 - m1Ext.hairSigmaA) < 1e-5f,
                    "Hair Mode 1 direct sigma_a mismatch");
        Vec3f albM1 = computeFurnace(m0Light, m1Ext, woFurnace, 0.0f, 1024u, 3301u);
        TEST_ASSERT(albM1.x > albM1.y && albM1.y > albM1.z,
                    "Hair Mode 1 albedo channel ordering broken");

        // Mode 2: Chiang Eq. 6 color inversion
        GpuMaterial m2Mat = MakeHairMaterial(0.0f, 0.0f, 0.30f, 0.30f, 1.55f);
        GpuMaterialExt m2Ext{};
        InitDefaultMaterialExt(&m2Ext);
        m2Ext.hairColorMode = 2u;
        m2Ext.hairSigmaA = Vec3f(0.65f, 0.35f, 0.15f);
        Vec3f sigM2 = ResolveHairSigmaA(m2Mat, &m2Ext);
        TEST_ASSERT(sigM2.z > sigM2.y && sigM2.y > sigM2.x && sigM2.x > 0.0f,
                    "Hair Mode 2 Chiang Eq. 6 inversion channel ordering broken");
        Vec3f albM2 = computeFurnace(m2Mat, m2Ext, woFurnace, 0.0f, 2048u, 3307u);
        // Verify single-fiber white-furnace albedo matches analytic f + (1-f)^2*T/(1-f*T)
        HairScatteringSetup st2{};
        float sO = Clamp(woFurnace.x, -0.9999f, 0.9999f);
        ComputeHairScatteringSetup(m2Mat, &m2Ext, sO, sqrtf(1.0f - sO * sO), 0.0f, &st2);
        Vec3f ap2[4];
        ComputeHairApRGB(st2, sigM2, ap2);
        Vec3f analyticAlb2 = ap2[0] + ap2[1] + ap2[2] + ap2[3];
        TEST_ASSERT(Length(albM2 - analyticAlb2) < 0.04f && albM2.x > albM2.y && albM2.y > albM2.z,
                    "Hair Mode 2 white-furnace albedo mismatch vs analytic");

        // Mode 3: PBRT direct eumelanin / pheomelanin (eumelanin = 1.3 dark brown/black)
        GpuMaterial m3Dark = MakeHairMaterial(1.3f, 0.0f, 0.30f, 0.30f, 1.55f);
        GpuMaterialExt m3Ext{};
        InitDefaultMaterialExt(&m3Ext);
        m3Ext.hairColorMode = 3u;
        Vec3f sigM3 = ResolveHairSigmaA(m3Dark, &m3Ext);
        TEST_ASSERT(fabsf(sigM3.x - 1.3f * 0.419f) < 1e-4f && fabsf(sigM3.z - 1.3f * 1.37f) < 1e-4f,
                    "Hair Mode 3 PBRT eumelanin concentration mismatch");
        Vec3f albM3 = computeFurnace(m3Dark, m3Ext, woFurnace, 0.0f, 1024u, 3313u);
        TEST_ASSERT(albM3.z < 0.25f && albM3.x > albM3.z && Luminance(albM3) < 0.45f,
                    "Hair Mode 3 eumelanin=1.3 should produce dark brown/black hair");
    }

    // -----------------------------------------------------------------------
    // (f) 4-wavelength HWSS spectral hair vs RGB hair integrated parity
    //     for both light and dark (sigma_a > 1) hair at h = 0.6f.
    // -----------------------------------------------------------------------
    float maxHairSpecRelErr = 0.0f;
    {
        DeviceSceneView hostScene{};
        hostScene.rgb2specLut = kRgb2SpecLutHost;
        const float hSpec = 0.6f;
        Vec3f woSp = Normalize(Vec3f(0.25f, 0.15f, 0.9565f));
        Vec3f wiSp = Normalize(Vec3f(-0.30f, -0.45f, 0.8411f));

        GpuMaterial lightHair = MakeHairMaterial(0.25f, 0.45f, 0.25f, 0.30f, 1.55f);
        GpuMaterialExt lightExt{};
        InitDefaultMaterialExt(&lightExt);
        lightExt.hairCuticleAngle = 3.0f;

        GpuMaterial darkHair = MakeHairMaterial(0.0f, 0.0f, 0.25f, 0.30f, 1.55f);
        GpuMaterialExt darkExt{};
        InitDefaultMaterialExt(&darkExt);
        darkExt.hairColorMode = 1u;
        darkExt.hairSigmaA = Vec3f(0.6f, 1.4f, 2.8f); // sigma_a > 1 on G and B
        darkExt.hairCuticleAngle = 3.0f;

        struct HairSpecCase {
            const char* name;
            const GpuMaterial* mat;
            const GpuMaterialExt* ext;
        };
        const HairSpecCase cases[] = {
            {"light", &lightHair, &lightExt},
            {"dark_sigma_gt_1", &darkHair, &darkExt},
        };
        for (const auto& hc : cases) {
            float pdfRgb = 0.0f;
            Vec3f rgbRef = EvalHairBSDF(*hc.mat, woSp, wiSp, &pdfRgb, hSpec, hc.ext);
            Vec3f specAcc(0.0f);
            constexpr uint32_t kSpecSamples = 128u;
            for (uint32_t i = 0u; i < kSpecSamples; ++i) {
                float u = (static_cast<float>(i) + 0.5f) / static_cast<float>(kSpecSamples);
                SampledWavelengths sw = SampleHeroWavelengths(u);
                float pdfSpec = 0.0f;
                float4 f4 = EvalMaterialBsdfSpectral4<BsdfCategoryMode::kSpecial>(
                    hostScene, *hc.mat, 0u, woSp, wiSp, sw.lambda[0], 0u, 1.0f, 1.55f,
                    kAirSpectralMediumIds, true, &pdfSpec, hc.ext, hSpec);
                TEST_ASSERT(fabsf(pdfSpec - pdfRgb) < 1e-5f,
                            "Spectral Hair PDF diverged from RGB Hair PDF");
                const float vals[4] = {f4.x, f4.y, f4.z, f4.w};
                specAcc += SpectralToLinearRGB(vals, sw.lambda, sw.pdf);
            }
            specAcc = specAcc / static_cast<float>(kSpecSamples);
            float relErr = Length(specAcc - rgbRef) / fmaxf(1e-3f, Length(rgbRef));
            if (relErr > maxHairSpecRelErr) maxHairSpecRelErr = relErr;
            if (relErr > 0.10f) {
                std::fprintf(stderr,
                             "FAIL: Spectral Hair '%s' parity: rgb=(%.4f,%.4f,%.4f) "
                             "spec=(%.4f,%.4f,%.4f) relErr=%.4f\n",
                             hc.name, rgbRef.x, rgbRef.y, rgbRef.z, specAcc.x, specAcc.y, specAcc.z,
                             relErr);
                return false;
            }
        }

        {
            DeviceSceneView nullLutScene{};
            nullLutScene.rgb2specLut = nullptr;
            SampledWavelengths sw = SampleHeroWavelengths(0.31f);
            float pdfNull = 0.0f;
            float4 f4Null = EvalMaterialBsdfSpectral4<BsdfCategoryMode::kSpecial>(
                nullLutScene, darkHair, 0u, woSp, wiSp, sw.lambda[0], 0u, 1.0f, 1.55f,
                kAirSpectralMediumIds, true, &pdfNull, &darkExt, hSpec);
            float lumSig = Luminance(darkExt.hairSigmaA);
            Vec3f refLum = EvalHairBSDFWithSigmaA(darkHair, Vec3f(lumSig), woSp, wiSp, nullptr,
                                                  hSpec, &darkExt);
            TEST_ASSERT(IsFinite4(f4Null) && fabsf(f4Null.x - refLum.x) < 1e-4f &&
                            fabsf(f4Null.x - f4Null.y) < 1e-5f &&
                            fabsf(f4Null.x - f4Null.z) < 1e-5f &&
                            fabsf(f4Null.x - f4Null.w) < 1e-5f,
                        "Spectral Hair null-LUT fallback must match uniform Luminance(sigmaA)");

            float4 f4Term = EvalMaterialBsdfSpectral4<BsdfCategoryMode::kSpecial>(
                nullLutScene, darkHair, 0u, woSp, wiSp, -sw.lambda[0], 0u, 1.0f, 1.55f,
                kAirSpectralMediumIds, true, nullptr, &darkExt, hSpec);
            TEST_ASSERT(fabsf(f4Term.x - f4Null.x) < 1e-5f && f4Term.y == 0.0f &&
                            f4Term.z == 0.0f && f4Term.w == 0.0f,
                        "Spectral Hair null-LUT terminated secondary lanes must be zero");
        }
    }

    // -----------------------------------------------------------------------
    // (g) IntersectCubicBezierCurve signed h verification
    // -----------------------------------------------------------------------
    float hCenter = 0.0f;
    float hPlus = 0.0f;
    float hMinus = 0.0f;
    {
        GpuCurve c{};
        c.p0 = Point3f(0.0f, -1.0f, 0.0f);
        c.p1 = Point3f(0.0f, -0.3333f, 0.0f);
        c.p2 = Point3f(0.0f, 0.3333f, 0.0f);
        c.p3 = Point3f(0.0f, 1.0f, 0.0f);
        c.w0 = 0.2f;
        c.w1 = 0.2f; // radius r = 0.1
        c.matId = 0u;
        const float r = 0.1f;

        auto traceH = [&](float xOff, float* hOut) -> bool {
            Ray ray(Point3f(xOff, 0.0f, 1.0f), Vec3f(0.0f, 0.0f, -1.0f), 10.0f);
            ExtraPrimHit hit{};
            if (!IntersectCubicBezierCurve(ray, c, 0u, &hit) || !hit.hit) return false;
            *hOut = 2.0f * hit.uv.y - 1.0f;
            return true;
        };
        TEST_ASSERT(traceH(0.0f, &hCenter) && fabsf(hCenter) < 0.05f,
                    "Curve center ray h should be near 0");
        TEST_ASSERT(traceH(0.7f * r, &hPlus) && fabsf(hPlus - 0.7f) < 0.05f,
                    "Curve +0.7r ray h should be near +0.7");
        TEST_ASSERT(traceH(-0.7f * r, &hMinus) && fabsf(hMinus + 0.7f) < 0.05f,
                    "Curve -0.7r ray h should be near -0.7");
    }

    // -----------------------------------------------------------------------
    // (h) PBRT loader hair material parsing (sigma_a, color, eumelanin/pheo)
    // -----------------------------------------------------------------------
    {
        const std::string pbrtPath =
            std::string(PBRT_SOURCE_DIR) + "/build/test_p22_slice2_hair_loader.pbrt";
        TempFileGuard guard(pbrtPath);
        {
            std::ofstream pf(pbrtPath);
            pf << "LookAt 0 0 3  0 0 0  0 1 0\n"
                  "Camera \"perspective\" \"float fov\" [40]\n"
                  "WorldBegin\n"
                  "AttributeBegin\n"
                  "Material \"hair\" \"rgb sigma_a\" [0.2 0.8 1.6] \"float alpha\" [3.5] "
                  "\"float eta\" [1.52] \"float beta_m\" [0.22] \"float beta_n\" [0.28]\n"
                  "Shape \"trianglemesh\" \"point P\" [0 0 0  1 0 0  0 1 0] \"integer indices\" "
                  "[0 1 2]\n"
                  "AttributeEnd\n"
                  "AttributeBegin\n"
                  "Material \"hair\" \"rgb color\" [0.65 0.35 0.18] \"float alpha\" [1.5] "
                  "\"float beta_m\" [0.30] \"float beta_n\" [0.35]\n"
                  "Shape \"trianglemesh\" \"point P\" [0 0 0  1 0 0  0 1 0] \"integer indices\" "
                  "[0 1 2]\n"
                  "AttributeEnd\n"
                  "AttributeBegin\n"
                  "Material \"hair\" \"float eumelanin\" [1.3] \"float pheomelanin\" [0.4] "
                  "\"float alpha\" [2.5]\n"
                  "Shape \"trianglemesh\" \"point P\" [0 0 0  1 0 0  0 1 0] \"integer indices\" "
                  "[0 1 2]\n"
                  "AttributeEnd\n"
                  "WorldEnd\n";
        }
        SceneData pbrtScene;
        TEST_ASSERT(LoadSceneFromFile(pbrtPath, &pbrtScene), "Failed to load PBRT hair test scene");
        bool foundMode1 = false;
        bool foundMode2 = false;
        bool foundMode3 = false;
        for (size_t i = 0u; i < pbrtScene.materials.size(); ++i) {
            const GpuMaterial& m = pbrtScene.materials[i];
            if (static_cast<MaterialType>(m.type) != MaterialType::kHair) continue;
            TEST_ASSERT((m.flags & kMatFlagHasExt) != 0u && i < pbrtScene.materialExt.size(),
                        "PBRT hair material missing kMatFlagHasExt / materialExt");
            const GpuMaterialExt& e = pbrtScene.materialExt[i];
            if (e.hairColorMode == 1u && Length(e.hairSigmaA - Vec3f(0.2f, 0.8f, 1.6f)) < 1e-4f &&
                fabsf(e.hairCuticleAngle - 3.5f) < 1e-4f && fabsf(m.eta - 1.52f) < 1e-4f &&
                fabsf(m.hairLongRough - 0.22f) < 1e-4f && fabsf(m.hairAziRough - 0.28f) < 1e-4f) {
                foundMode1 = true;
            } else if (e.hairColorMode == 2u &&
                       Length(e.hairSigmaA - Vec3f(0.65f, 0.35f, 0.18f)) < 1e-4f &&
                       fabsf(e.hairCuticleAngle - 1.5f) < 1e-4f) {
                foundMode2 = true;
            } else if (e.hairColorMode == 3u && fabsf(m.hairMelanin - 1.3f) < 1e-4f &&
                       fabsf(m.hairMelaninRedness - 0.4f) < 1e-4f &&
                       fabsf(e.hairCuticleAngle - 2.5f) < 1e-4f) {
                foundMode3 = true;
            }
        }
        TEST_ASSERT(foundMode1 && foundMode2 && foundMode3,
                    "PBRT hair loader failed to preserve sigma_a, color, or eumelanin/pheomelanin");
    }

    std::printf("[PASS] TestP22Slice2HairBsdfOracle (besselJump=%.2e mpIntMaxErr=%.4f "
                "furnace=[%.4f,%.4f] chi2/dof=%.3f pdfRelDiff=%.2e trtErr=%.4frad "
                "tiltSep=%.1fdeg specRelErr=%.4f curveH=[%.3f,%.3f,%.3f])\n",
                besselJump, maxMpIntErr, furnaceMin, furnaceMax, chi2PerDof, maxPdfRelDiff,
                trtPeakErrRad, tiltSepDeg, maxHairSpecRelErr, hMinus, hCenter, hPlus);
    return true;
}

bool TestP22Slice3LayeredBsdfOracle() {
    // -----------------------------------------------------------------------
    // (a) White-furnace conservation across matte, mirror, conductor, glass
    //     (entering & exiting), and stacked 2-layer kLayered bases.
    // -----------------------------------------------------------------------
    constexpr uint32_t kFurnaceSamples = 8192u;
    Vec3f woAbove = Normalize(Vec3f(0.42f, 0.16f, 0.8933f));
    Vec3f woBelow = Normalize(Vec3f(0.28f, -0.14f, -0.9498f));

    auto runFurnace = [&](const char* name, const GpuMaterial& topMat, const GpuMaterial* allMats,
                          const Vec3f& wo, float radScaleTrans, bool expectDelta, int maxDepth,
                          float* outAlb) -> bool {
        Vec3f reflSum(0.0f);
        Vec3f transSum(0.0f);
        uint32_t validCount = 0u;
        uint32_t deltaCount = 0u;
        for (uint32_t s = 0u; s < kFurnaceSamples; ++s) {
            Vec2f u = SobolSample2D(s, 0u, 9103u);
            float uc = SobolSample1D(s, 2u, 9103u);
            BSDFSample bs = SampleLayeredBSDF(topMat, allMats, wo, u, uc, s + 17u, 1.0f, nullptr,
                                              kDielectricELutHost, kDielectricEAvgHost,
                                              kSheenLtcLutHost, maxDepth);
            if (!bs.valid || bs.pdf <= 0.0f) continue;
            ++validCount;
            if (bs.isDelta) ++deltaCount;
            TEST_ASSERT(IsFinite(bs.f) && IsFinite(bs.wiLocal) && std::isfinite(bs.pdf),
                        "Layered BSDF sample produced non-finite value");
            if (!bs.isDelta) {
                float ePdf =
                    PdfLayeredBSDF(topMat, allMats, wo, bs.wiLocal, 1.0f, nullptr,
                                   kDielectricELutHost, kDielectricEAvgHost, kSheenLtcLutHost);
                float pdfErr = fabsf(ePdf - bs.pdf) / fmaxf(1.0f, bs.pdf);
                if (pdfErr > 2e-4f) {
                    std::fprintf(stderr, "FAIL: Layered '%s' PDF mismatch err=%g\n", name, pdfErr);
                    return false;
                }
            }
            Vec3f w = bs.f * (fabsf(bs.wiLocal.z) / bs.pdf);
            if (bs.isTransmission) {
                transSum += w * radScaleTrans;
            } else {
                reflSum += w;
            }
        }
        TEST_ASSERT(validCount >= kFurnaceSamples / 2u, "Too few valid layered furnace samples");
        if (expectDelta) {
            TEST_ASSERT(deltaCount == validCount,
                        "Smooth coat over delta base must mark all samples as isDelta=true");
            float evalPdf = 0.0f;
            Vec3f evalF = EvalLayeredBSDF(topMat, allMats, wo, Vec3f(-wo.x, -wo.y, wo.z), 42u,
                                          &evalPdf, 1.0f, nullptr, kDielectricELutHost,
                                          kDielectricEAvgHost, kSheenLtcLutHost);
            TEST_ASSERT(Length(evalF) < 1e-6f && evalPdf < 1e-6f,
                        "Smooth coat over delta base EvalLayeredBSDF must return 0");
        }
        Vec3f tot = (reflSum + transSum) / static_cast<float>(kFurnaceSamples);
        float meanAlb = (tot.x + tot.y + tot.z) / 3.0f;
        *outAlb = meanAlb;
        if (meanAlb < 0.97f || meanAlb > 1.03f) {
            std::fprintf(stderr,
                         "FAIL: Layered white-furnace '%s' albedo=%.4f (refl=%.4f, trans=%.4f) "
                         "outside [0.97, 1.03]\n",
                         name, meanAlb, reflSum.x / static_cast<float>(kFurnaceSamples),
                         transSum.x / static_cast<float>(kFurnaceSamples));
            return false;
        }
        return true;
    };

    float albSmoothMatte = 0.0f;
    float albRoughMatte = 0.0f;
    float albSmoothMirror = 0.0f;
    float albRoughMirror = 0.0f;
    float albRoughMetal = 0.0f;
    float albSmoothGlassAbove = 0.0f;
    float albSmoothGlassBelow = 0.0f;
    float albRoughGlass = 0.0f;
    float albStacked = 0.0f;

    {
        GpuMaterial mats[2];
        mats[0] = MakeMatteMaterial(Vec3f(1.0f), 0.0f);
        mats[1] = MakeLayeredMaterial(0u, 1.5f, 0.0f, 0.0f, Vec3f(0.0f));
        if (!runFurnace("smooth/matte", mats[1], mats, woAbove, 1.0f, false, 8, &albSmoothMatte))
            return false;

        mats[1] = MakeLayeredMaterial(0u, 1.5f, 0.2f, 0.0f, Vec3f(0.0f));
        if (!runFurnace("rough/matte", mats[1], mats, woAbove, 1.0f, false, 8, &albRoughMatte))
            return false;

        mats[0] = MakeMirrorMaterial(Vec3f(1.0f));
        mats[1] = MakeLayeredMaterial(0u, 1.5f, 0.0f, 0.0f, Vec3f(0.0f));
        if (!runFurnace("smooth/mirror", mats[1], mats, woAbove, 1.0f, true, 16, &albSmoothMirror))
            return false;

        mats[1] = MakeLayeredMaterial(0u, 1.5f, 0.2f, 0.0f, Vec3f(0.0f));
        if (!runFurnace("rough/mirror", mats[1], mats, woAbove, 1.0f, false, 8, &albRoughMirror))
            return false;

        mats[0] = MakeMetalMaterial(Vec3f(0.0f), Vec3f(1.0f), 0.15f);
        mats[1] = MakeLayeredMaterial(0u, 1.5f, 0.2f, 0.0f, Vec3f(0.0f));
        if (!runFurnace("rough/conductor", mats[1], mats, woAbove, 1.0f, false, 8, &albRoughMetal))
            return false;

        mats[0] = MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.15f);
        mats[1] = MakeLayeredMaterial(0u, 1.33f, 0.0f, 0.0f, Vec3f(0.0f));
        if (!runFurnace("smooth/glass(above)", mats[1], mats, woAbove, 1.5f * 1.5f, false, 8,
                        &albSmoothGlassAbove))
            return false;
        if (!runFurnace("smooth/glass(below)", mats[1], mats, woBelow, 1.0f / (1.5f * 1.5f), false,
                        8, &albSmoothGlassBelow))
            return false;

        mats[0] = MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.20f);
        mats[1] = MakeLayeredMaterial(0u, 1.33f, 0.2f, 0.0f, Vec3f(0.0f));
        if (!runFurnace("rough/glass", mats[1], mats, woAbove, 1.5f * 1.5f, false, 8,
                        &albRoughGlass))
            return false;
    }

    {
        GpuMaterial stackMats[3];
        stackMats[0] = MakeMatteMaterial(Vec3f(1.0f), 0.0f);
        stackMats[1] = MakeLayeredMaterial(0u, 1.5f, 0.20f, 0.0f, Vec3f(0.0f));
        stackMats[2] = MakeLayeredMaterial(1u, 1.33f, 0.15f, 0.0f, Vec3f(0.0f));
        if (!runFurnace("stacked-2layer/matte", stackMats[2], stackMats, woAbove, 1.0f, false, 12,
                        &albStacked))
            return false;
    }

    // -----------------------------------------------------------------------
    // (b) Monte Carlo Helmholtz reciprocity: E[f(wo, wi)] == E[f(wi, wo)]
    // -----------------------------------------------------------------------
    Vec3f woRecip = Normalize(Vec3f(0.55f, 0.12f, 0.8265f));
    Vec3f wiRecip = Normalize(Vec3f(-0.28f, 0.35f, 0.8939f));
    float maxRecipRelDiff = 0.0f;
    auto checkReciprocity = [&](const char* name, const GpuMaterial& topMat,
                                const GpuMaterial& botMat, float maxAllowed) -> bool {
        constexpr uint32_t kRecipSamples = 8192u;
        Vec3f fwd(0.0f);
        Vec3f rev(0.0f);
        for (uint32_t s = 0u; s < kRecipSamples; ++s) {
            fwd += EvalLayeredBSDFWithBottom(topMat, botMat, woRecip, wiRecip, s * 2u + 1u, nullptr,
                                             1.0f, nullptr, kDielectricELutHost,
                                             kDielectricEAvgHost, kSheenLtcLutHost, nullptr, 1, 12);
            rev += EvalLayeredBSDFWithBottom(topMat, botMat, wiRecip, woRecip, s * 2u + 2u, nullptr,
                                             1.0f, nullptr, kDielectricELutHost,
                                             kDielectricEAvgHost, kSheenLtcLutHost, nullptr, 1, 12);
        }
        fwd = fwd / static_cast<float>(kRecipSamples);
        rev = rev / static_cast<float>(kRecipSamples);
        float relDiff = Length(fwd - rev) / fmaxf(1e-5f, 0.5f * (Length(fwd) + Length(rev)));
        if (relDiff > maxRecipRelDiff) maxRecipRelDiff = relDiff;
        if (relDiff > maxAllowed || Length(fwd) < 1e-4f) {
            std::fprintf(stderr,
                         "FAIL: Layered reciprocity '%s' fwd=(%.5f,%.5f,%.5f) "
                         "rev=(%.5f,%.5f,%.5f) relDiff=%.4f\n",
                         name, fwd.x, fwd.y, fwd.z, rev.x, rev.y, rev.z, relDiff);
            return false;
        }
        return true;
    };

    GpuMaterial redDiffuse = MakeMatteMaterial(Vec3f(0.75f, 0.35f, 0.20f), 0.15f);
    GpuMaterial goldMetal =
        MakeMetalMaterial(Vec3f(0.18f, 0.42f, 1.37f), Vec3f(3.42f, 2.35f, 1.77f), 0.25f);
    GpuMaterial smoothCoat = MakeLayeredMaterial(0u, 1.5f, 0.0f, 0.05f, Vec3f(0.1f, 0.3f, 0.5f));
    GpuMaterial roughCoat = MakeLayeredMaterial(0u, 1.5f, 0.20f, 0.05f, Vec3f(0.1f, 0.3f, 0.5f));

    if (!checkReciprocity("smooth/diffuse", smoothCoat, redDiffuse, 0.03f)) return false;
    if (!checkReciprocity("rough/diffuse", roughCoat, redDiffuse, 0.04f)) return false;
    if (!checkReciprocity("smooth/gold", smoothCoat, goldMetal, 0.03f)) return false;
    if (!checkReciprocity("rough/gold", roughCoat, goldMetal, 0.04f)) return false;

    // -----------------------------------------------------------------------
    // (c) Zero-thickness unit-IOR collapse: exact match to uncoated botMat
    // -----------------------------------------------------------------------
    GpuMaterial nullCoat = MakeLayeredMaterial(0u, 1.0f, 0.25f, 0.0f, Vec3f(0.5f, 0.2f, 0.1f));
    float maxCollapseDiff = 0.0f;
    const GpuMaterial collapseBases[2] = {
        MakeMatteMaterial(Vec3f(0.70f, 0.30f, 0.20f), 0.40f),
        MakeMetalMaterial(Vec3f(0.18f, 0.42f, 1.37f), Vec3f(3.42f, 2.35f, 1.77f), 0.30f),
    };
    for (const auto& collapseBase : collapseBases) {
        float pdfBase = 0.0f;
        float pdfLay = 0.0f;
        Vec3f fBase = EvalBSDF(collapseBase, woRecip, wiRecip, &pdfBase, nullptr,
                               kDielectricELutHost, kDielectricEAvgHost, kSheenLtcLutHost);
        Vec3f fLay = EvalLayeredBSDFWithBottom(nullCoat, collapseBase, woRecip, wiRecip, 123u,
                                               &pdfLay, 1.0f, nullptr, kDielectricELutHost,
                                               kDielectricEAvgHost, kSheenLtcLutHost);
        float dF = Length(fLay - fBase);
        float dP = fabsf(pdfLay - pdfBase);
        maxCollapseDiff = fmaxf(maxCollapseDiff, fmaxf(dF, dP));
        TEST_ASSERT(dF < 1e-4f && dP < 1e-4f, "Zero-thickness unit-IOR layered collapse mismatch");
    }

    // -----------------------------------------------------------------------
    // (d) Beer-Lambert absorption & physical coat darkening/saturation
    // -----------------------------------------------------------------------
    {
        GpuMaterial baseCol = MakeMatteMaterial(Vec3f(0.50f, 0.25f, 0.15f), 0.0f);
        GpuMaterial clearCoat = MakeLayeredMaterial(0u, 1.5f, 0.0f, 0.40f, Vec3f(0.0f));
        GpuMaterial absorbCoat =
            MakeLayeredMaterial(0u, 1.5f, 0.0f, 0.40f, Vec3f(0.5f, 2.0f, 4.0f));
        constexpr uint32_t kAbsSamples = 2048u;
        Vec3f fClear(0.0f);
        Vec3f fAbs(0.0f);
        for (uint32_t s = 0u; s < kAbsSamples; ++s) {
            fClear += EvalLayeredBSDFWithBottom(clearCoat, baseCol, woRecip, wiRecip, s + 100u);
            fAbs += EvalLayeredBSDFWithBottom(absorbCoat, baseCol, woRecip, wiRecip, s + 100u);
        }
        fClear = fClear / static_cast<float>(kAbsSamples);
        fAbs = fAbs / static_cast<float>(kAbsSamples);
        float ratioR = fAbs.x / fmaxf(1e-6f, fClear.x);
        float ratioG = fAbs.y / fmaxf(1e-6f, fClear.y);
        float ratioB = fAbs.z / fmaxf(1e-6f, fClear.z);
        TEST_ASSERT(ratioR < 0.85f && ratioG < ratioR && ratioB < ratioG,
                    "Beer-Lambert interlayer absorption failed monotonic spectral attenuation");

        // Coat darkening/saturation vs uncoated diffuse (smooth coat excludes direct specular at
        // non-mirror wiRecip, isolating interior trapped darkening & increased R/B chroma ratio)
        Vec3f fUncoated = EvalBSDF(baseCol, woRecip, wiRecip);
        float chromaUncoated = fUncoated.x / fmaxf(1e-6f, fUncoated.z);
        float chromaCoated = fClear.x / fmaxf(1e-6f, fClear.z);
        TEST_ASSERT(Luminance(fClear) < Luminance(fUncoated) && chromaCoated > chromaUncoated,
                    "Dielectric coat failed physical coat darkening and chroma saturation");
    }

    // -----------------------------------------------------------------------
    // (e) Spectral vs RGB parity (coated diffuse, coated gold, thin-film coat)
    // -----------------------------------------------------------------------
    DeviceSceneView hostScene{};
    hostScene.rgb2specLut = kRgb2SpecLutHost;
    hostScene.dielectricELut = kDielectricELutHost;
    hostScene.dielectricEAvgLut = kDielectricEAvgHost;
    hostScene.sheenLtcLut = kSheenLtcLutHost;

    float maxSpecParityErr = 0.0f;
    auto checkSpectralParity = [&](const char* name, const GpuMaterial& topMat,
                                   const GpuMaterial& botMat, float maxAllowed) -> bool {
        GpuMaterial mats[2] = {botMat, topMat};
        mats[1].layerBottomMatId = 0u;
        hostScene.materials = mats;

        constexpr uint32_t kSpecSamples = 1024u;
        Vec3f rgbRef(0.0f);
        Vec3f specRgb(0.0f);
        for (uint32_t i = 0u; i < kSpecSamples; ++i) {
            uint32_t seed = 5501u + i * 13u;
            rgbRef += EvalLayeredBSDFWithBottom(mats[1], mats[0], woRecip, wiRecip, seed, nullptr,
                                                1.0f, nullptr, kDielectricELutHost,
                                                kDielectricEAvgHost, kSheenLtcLutHost, mats, 2, 10);

            float uLam = (static_cast<float>(i) + 0.5f) / static_cast<float>(kSpecSamples);
            SampledWavelengths sw = SampleHeroWavelengths(uLam);
            float4 f4 = EvalLayeredBsdfSpectral4(hostScene, mats[1], 1u, woRecip, wiRecip, sw, seed,
                                                 nullptr, kAirSpectralMediumIds, &mats[0], 0u,
                                                 nullptr, 2, 10);
            const float vals[4] = {f4.x, f4.y, f4.z, f4.w};
            specRgb += SpectralToLinearRGB(vals, sw.lambda, sw.pdf);
        }
        rgbRef = rgbRef / static_cast<float>(kSpecSamples);
        specRgb = specRgb / static_cast<float>(kSpecSamples);
        float relErr = Length(specRgb - rgbRef) / fmaxf(1e-4f, Length(rgbRef));
        if (relErr > maxSpecParityErr) maxSpecParityErr = relErr;
        if (relErr > maxAllowed) {
            std::fprintf(stderr,
                         "FAIL: Layered spectral parity '%s' rgb=(%.4f,%.4f,%.4f) "
                         "spec=(%.4f,%.4f,%.4f) relErr=%.4f\n",
                         name, rgbRef.x, rgbRef.y, rgbRef.z, specRgb.x, specRgb.y, specRgb.z,
                         relErr);
            return false;
        }
        return true;
    };

    GpuMaterial specCoatPlain = MakeLayeredMaterial(0u, 1.5f, 0.20f, 0.02f, Vec3f(0.0f));
    GpuMaterial specCoatIrid = MakeLayeredMaterial(0u, 1.5f, 0.20f, 0.02f, Vec3f(0.0f));
    specCoatIrid.iridescence = 1.0f;
    specCoatIrid.iridescenceIor = 1.65f;
    specCoatIrid.iridescenceThicknessNm = 380.0f;

    if (!checkSpectralParity("coated-diffuse", specCoatPlain, redDiffuse, 0.08f)) return false;
    if (!checkSpectralParity("coated-gold", specCoatPlain, goldMetal, 0.08f)) return false;
    if (!checkSpectralParity("coated-diffuse-thinfilm", specCoatIrid, redDiffuse, 0.10f))
        return false;

    {
        GpuMaterial highCoat = MakeLayeredMaterial(0u, 1.8f, 0.0f, 0.0f, Vec3f(0.0f));
        GpuMaterial darkPlastic = MakePlasticMaterial(Vec3f(0.0f), Vec3f(1.0f), 0.25f, 1.5f);
        GpuMaterial darkPrincipled = MakePrincipledMaterial(Vec3f(0.0f), 0.0f, 0.25f, 1.5f);
        if (!checkSpectralParity("coated-plastic-etaIn", highCoat, darkPlastic, 0.08f))
            return false;
        if (!checkSpectralParity("coated-principled-etaIn", highCoat, darkPrincipled, 0.08f))
            return false;

        GpuMaterial uberBot = MakePrincipledMaterial(Vec3f(0.0f), 0.0f, 0.25f, 1.5f);
        GpuMaterialExt uberExt{};
        InitDefaultMaterialExt(&uberExt);
        uberExt.transmissionWeight = 0.25f;
        GpuMaterial mats[2] = {uberBot, highCoat};
        mats[1].layerBottomMatId = 0u;
        hostScene.materials = mats;
        Vec3f rgbRef(0.0f);
        Vec3f specRgb(0.0f);
        constexpr uint32_t kUberSamples = 512u;
        for (uint32_t i = 0u; i < kUberSamples; ++i) {
            uint32_t seed = 8801u + i * 17u;
            rgbRef += EvalLayeredBSDFWithBottom(mats[1], mats[0], woRecip, wiRecip, seed, nullptr,
                                                1.0f, &uberExt, kDielectricELutHost,
                                                kDielectricEAvgHost, kSheenLtcLutHost, mats, 2, 10);
            float uLam = (static_cast<float>(i) + 0.5f) / static_cast<float>(kUberSamples);
            SampledWavelengths sw = SampleHeroWavelengths(uLam);
            float4 f4 = EvalLayeredBsdfSpectral4(hostScene, mats[1], 1u, woRecip, wiRecip, sw, seed,
                                                 nullptr, kAirSpectralMediumIds, &mats[0], 0u,
                                                 &uberExt, 2, 10);
            const float vals[4] = {f4.x, f4.y, f4.z, f4.w};
            specRgb += SpectralToLinearRGB(vals, sw.lambda, sw.pdf);
        }
        rgbRef = rgbRef / static_cast<float>(kUberSamples);
        specRgb = specRgb / static_cast<float>(kUberSamples);
        float uberRelErr = Length(specRgb - rgbRef) / fmaxf(1e-4f, Length(rgbRef));
        if (uberRelErr > 0.10f) {
            std::fprintf(stderr,
                         "FAIL: Layered spectral parity 'coated-uber-etaIn' rgb=(%.4f,%.4f,%.4f) "
                         "spec=(%.4f,%.4f,%.4f) relErr=%.4f\n",
                         rgbRef.x, rgbRef.y, rgbRef.z, specRgb.x, specRgb.y, specRgb.z, uberRelErr);
            return false;
        }

        GpuMaterial smoothIridMetal = MakeMetalMaterial(Vec3f(0.25f), Vec3f(2.6f), 0.0f);
        smoothIridMetal.iridescence = 1.0f;
        smoothIridMetal.iridescenceIor = 1.45f;
        smoothIridMetal.iridescenceThicknessNm = 360.0f;
        GpuMaterial smMats[2] = {smoothIridMetal, highCoat};
        smMats[1].layerBottomMatId = 0u;
        hostScene.materials = smMats;
        Vec3f smRgb(0.0f);
        Vec3f smSpec(0.0f);
        constexpr uint32_t kSmSamples = 512u;
        for (uint32_t i = 0u; i < kSmSamples; ++i) {
            uint32_t seed = 9401u + i * 29u;
            Vec2f u = SobolSample2D(i, 0u, seed);
            float uc = SobolSample1D(i, 2u, seed);
            BSDFSample bsRgb = SampleLayeredBSDFWithBottom(
                smMats[1], smMats[0], woRecip, u, uc, seed, 1.0f, nullptr, kDielectricELutHost,
                kDielectricEAvgHost, kSheenLtcLutHost, smMats, 10);
            if (bsRgb.valid && bsRgb.pdf > 0.0f) {
                smRgb += bsRgb.f * (fabsf(bsRgb.wiLocal.z) / bsRgb.pdf);
            }
            float uLam = (static_cast<float>(i) + 0.5f) / static_cast<float>(kSmSamples);
            SampledWavelengths sw = SampleHeroWavelengths(uLam);
            SpectralLayeredSample bsSp = SampleLayeredBsdfSpectral4(
                hostScene, smMats[1], 1u, woRecip, u, uc, sw.lambda[0], seed, kAirSpectralMediumIds,
                &smMats[0], 0u, nullptr, 10);
            if (bsSp.bs.valid && bsSp.bs.pdf > 0.0f) {
                const float vals[4] = {bsSp.w4.x, bsSp.w4.y, bsSp.w4.z, bsSp.w4.w};
                smSpec += SpectralToLinearRGB(vals, sw.lambda, sw.pdf);
            }
        }
        smRgb = smRgb / static_cast<float>(kSmSamples);
        smSpec = smSpec / static_cast<float>(kSmSamples);
        float smRelErr = Length(smSpec - smRgb) / fmaxf(1e-4f, Length(smRgb));
        if (smRelErr > 0.12f) {
            std::fprintf(stderr,
                         "FAIL: Layered spectral sample parity 'coated-smooth-irid-metal' "
                         "rgb=(%.4f,%.4f,%.4f) spec=(%.4f,%.4f,%.4f) relErr=%.4f\n",
                         smRgb.x, smRgb.y, smRgb.z, smSpec.x, smSpec.y, smSpec.z, smRelErr);
            return false;
        }
    }

    // -----------------------------------------------------------------------
    // (f) PBRT coateddiffuse / coatedconductor & MaterialX layer loader tests
    // -----------------------------------------------------------------------
    {
        const std::string pbrtPath =
            std::string(PBRT_SOURCE_DIR) + "/build/test_p22_slice3_layered.pbrt";
        TempFileGuard pbrtGuard(pbrtPath);
        {
            std::ofstream pf(pbrtPath);
            pf << "WorldBegin\n"
                  "AttributeBegin\n"
                  "Material \"coateddiffuse\" \"rgb reflectance\" [0.7 0.25 0.15] "
                  "\"float eta\" [1.6] \"float roughness\" [0.05] \"bool remaproughness\" "
                  "[false] \"float thickness\" [0.12] \"rgb sigma_a\" [0.1 0.2 0.3]\n"
                  "Shape \"trianglemesh\" \"point P\" [0 0 0  1 0 0  0 1 0] \"integer indices\" "
                  "[0 1 2]\n"
                  "AttributeEnd\n"
                  "AttributeBegin\n"
                  "Material \"coatedconductor\" \"rgb conductor.eta\" [0.18 0.42 1.37] "
                  "\"rgb conductor.k\" [3.42 2.35 1.77] \"float conductor.roughness\" [0.04] "
                  "\"float interface.eta\" [1.45] \"float interface.roughness\" [0.01] "
                  "\"bool remaproughness\" [false] \"float thickness\" [0.08]\n"
                  "Shape \"trianglemesh\" \"point P\" [0 0 0  1 0 0  0 1 0] \"integer indices\" "
                  "[0 1 2]\n"
                  "AttributeEnd\n"
                  "WorldEnd\n";
        }
        SceneData pbrtScene;
        TEST_ASSERT(LoadSceneFromFile(pbrtPath, &pbrtScene),
                    "Failed to load PBRT coateddiffuse/coatedconductor scene");
        bool foundCoatedDiffuse = false;
        bool foundCoatedConductor = false;
        for (const GpuMaterial& m : pbrtScene.materials) {
            if (static_cast<MaterialType>(m.type) != MaterialType::kLayered) continue;
            TEST_ASSERT(m.layerBottomMatId < pbrtScene.materials.size(),
                        "PBRT layered material has invalid layerBottomMatId");
            const GpuMaterial& child = pbrtScene.materials[m.layerBottomMatId];
            if (static_cast<MaterialType>(child.type) == MaterialType::kMatte &&
                fabsf(m.eta - 1.6f) < 1e-4f && fabsf(m.layerThickness - 0.12f) < 1e-4f &&
                Length(child.albedo - Vec3f(0.7f, 0.25f, 0.15f)) < 1e-4f &&
                Length(m.attenuationSigma - Vec3f(0.1f, 0.2f, 0.3f)) < 1e-4f) {
                foundCoatedDiffuse = true;
            } else if (static_cast<MaterialType>(child.type) == MaterialType::kMetal &&
                       fabsf(m.eta - 1.45f) < 1e-4f && fabsf(m.layerThickness - 0.08f) < 1e-4f &&
                       Length(child.specular - Vec3f(0.18f, 0.42f, 1.37f)) < 1e-4f &&
                       Length(child.k - Vec3f(3.42f, 2.35f, 1.77f)) < 1e-4f) {
                foundCoatedConductor = true;
            }
        }
        TEST_ASSERT(foundCoatedDiffuse && foundCoatedConductor,
                    "PBRT loader failed to route coateddiffuse/coatedconductor to kLayered");

        // MaterialX coat layering check
        const std::string mtlxCoatXml =
            "<materialx version=\"1.39\">\n"
            "  <standard_surface name=\"CarPaint\" type=\"surfaceshader\">\n"
            "    <input name=\"base_color\" type=\"color3\" value=\"0.6, 0.1, 0.1\" />\n"
            "    <input name=\"metalness\" type=\"float\" value=\"0.2\" />\n"
            "    <input name=\"coat\" type=\"float\" value=\"1.0\" />\n"
            "    <input name=\"coat_IOR\" type=\"float\" value=\"1.55\" />\n"
            "    <input name=\"coat_roughness\" type=\"float\" value=\"0.05\" />\n"
            "  </standard_surface>\n"
            "</materialx>\n";
        std::vector<GpuMaterial> mtlxMats;
        GpuMaterial mtlxTop{};
        TEST_ASSERT(LoadMaterialXString(mtlxCoatXml, &mtlxTop, &mtlxMats),
                    "MaterialX coated standard_surface parse failed");
        TEST_ASSERT(static_cast<MaterialType>(mtlxTop.type) == MaterialType::kLayered &&
                        mtlxTop.layerBottomMatId < mtlxMats.size() &&
                        fabsf(mtlxTop.eta - 1.55f) < 1e-4f,
                    "MaterialX full-coat promotion to kLayered failed");
    }

    std::printf("[PASS] TestP22Slice3LayeredBsdfOracle (furnace: smMatte=%.4f rMatte=%.4f "
                "smMir=%.4f rMir=%.4f rMet=%.4f smGlass=%.4f/%.4f rGlass=%.4f stack=%.4f "
                "recipMaxRel=%.4f collapseMax=%.2e specParityMax=%.4f)\n",
                albSmoothMatte, albRoughMatte, albSmoothMirror, albRoughMirror, albRoughMetal,
                albSmoothGlassAbove, albSmoothGlassBelow, albRoughGlass, albStacked,
                maxRecipRelDiff, maxCollapseDiff, maxSpecParityErr);
    return true;
}

bool TestP22Slice4SssOracle() {
    auto nextRng = [](uint32_t& s) -> float {
        s = s * 1664525u + 1013904223u;
        return static_cast<float>(s >> 8) * (1.0f / 16777216.0f);
    };

    // -----------------------------------------------------------------------
    // (a) High-albedo white-furnace random-walk slab oracle (smooth & rough)
    //     Verifies exact (etaI / etaT)^2 entry/exit radiance cancellation and
    //     SampleSssBoundary vs EvalSssBoundary PDF/value parity.
    // -----------------------------------------------------------------------
    auto runSlabWalk = [&](float albedo, float mfp, float slabH, float eta, float rough,
                           float dwivediW, int maxSteps, uint32_t numPaths, uint32_t seed,
                           float* meanOut, float* varOut, float* avgStepsOut) {
        const float sigmaT = 1.0f / mfp;
        const float alpha = InvertSssAlbedoChiang(albedo);
        const float sigmaS = alpha * sigmaT;
        const float4 sigT4 = make_float4(sigmaT, sigmaT, sigmaT, 0.0f);
        const float4 sigS4 = make_float4(sigmaS, sigmaS, sigmaS, 0.0f);
        const float nu0 = (dwivediW > 0.0f) ? ComputeDwivediNu0(alpha) : 2.0f;
        const Vec3f woTop = Normalize(Vec3f(0.35f, 0.20f, 0.915f));
        const Normal3f entryN(0.0f, 0.0f, 1.0f);

        uint32_t rng = seed;
        double sum = 0.0;
        double sum2 = 0.0;
        double stepSum = 0.0;
        for (uint32_t p = 0u; p < numPaths; ++p) {
            float contrib = 0.0f;
            int stepsUsed = 0;

            Vec2f uEntry(nextRng(rng), nextRng(rng));
            float ucEntry = nextRng(rng);
            SssBoundarySample bIn =
                SampleSssBoundary(woTop, rough, rough, 1.0f, eta, uEntry, ucEntry);
            if (bIn.valid && bIn.weight > 0.0f) {
                if (!bIn.isTransmission) {
                    contrib = bIn.weight;
                } else {
                    float z = 0.0f;
                    Vec3f dir = bIn.wiLocal; // dir.z < 0 moving into slab z in [-slabH, 0]
                    float beta = bIn.weight;
                    for (int st = 0; st < maxSteps; ++st) {
                        ++stepsUsed;
                        float hitT = kInfinity;
                        bool hitTop = false;
                        if (dir.z > 1e-6f) {
                            hitT = (0.0f - z) / dir.z;
                            hitTop = true;
                        } else if (dir.z < -1e-6f) {
                            hitT = (-slabH - z) / dir.z;
                            hitTop = false;
                        } else {
                            hitT = 1e6f;
                            hitTop = true;
                        }
                        hitT = fmaxf(1e-7f, hitT);

                        float uStratD = nextRng(rng);
                        float uChan = nextRng(rng);
                        float uDist = nextRng(rng);
                        SssDistanceSample ds = SampleSssDistanceMIS(
                            sigT4, sigS4, make_float4(1.0f, 1.0f, 1.0f, 0.0f), hitT,
                            Dot(dir, entryN), nu0, dwivediW, 3, uStratD, uChan, uDist);
                        beta *= ds.weight4.x;
                        if (!std::isfinite(beta) || beta <= 0.0f) break;

                        if (ds.scattered) {
                            z = Clamp(z + dir.z * ds.t, -slabH, 0.0f);
                            float uStratDir = nextRng(rng);
                            Vec2f uDir(nextRng(rng), nextRng(rng));
                            float dirW = 1.0f;
                            dir = SampleSssDirectionMIS(-dir, 0.0f, entryN, nu0, dwivediW,
                                                        uStratDir, uDir, &dirW);
                            beta *= dirW;
                            if (!std::isfinite(beta) || beta <= 0.0f) break;
                        } else {
                            z = hitTop ? 0.0f : -slabH;
                            Normal3f nIn =
                                hitTop ? Normal3f(0.0f, 0.0f, -1.0f) : Normal3f(0.0f, 0.0f, 1.0f);
                            Frame fIn = Frame::FromZ(nIn);
                            Vec3f woIn = fIn.ToLocal(-dir);
                            Vec2f uEx(nextRng(rng), nextRng(rng));
                            float ucEx = nextRng(rng);
                            SssBoundarySample bEx =
                                SampleSssBoundary(woIn, rough, rough, eta, 1.0f, uEx, ucEx);
                            if (!bEx.valid || bEx.weight <= 0.0f) break;
                            beta *= bEx.weight;
                            if (bEx.isTransmission) {
                                contrib = beta;
                                break;
                            }
                            dir = Normalize(fIn.ToWorld(bEx.wiLocal));
                        }
                    }
                }
            }
            sum += static_cast<double>(contrib);
            sum2 += static_cast<double>(contrib) * static_cast<double>(contrib);
            stepSum += static_cast<double>(stepsUsed);
        }
        double invN = 1.0 / static_cast<double>(numPaths);
        double mean = sum * invN;
        double var = std::max(0.0, sum2 * invN - mean * mean);
        if (meanOut != nullptr) *meanOut = static_cast<float>(mean);
        if (varOut != nullptr) *varOut = static_cast<float>(var);
        if (avgStepsOut != nullptr) *avgStepsOut = static_cast<float>(stepSum * invN);
    };

    // Verify SampleSssBoundary vs EvalSssBoundary pointwise parity (reflection & transmission)
    {
        uint32_t rng = 0x12345678u;
        Vec3f woTest = Normalize(Vec3f(0.4f, 0.25f, 0.881f));
        for (int k = 0; k < 256; ++k) {
            float etaI = (k & 1) ? 1.35f : 1.0f;
            float etaT = (k & 1) ? 1.0f : 1.35f;
            Vec2f u(nextRng(rng), nextRng(rng));
            float uc = nextRng(rng);
            SssBoundarySample bs = SampleSssBoundary(woTest, 0.25f, 0.25f, etaI, etaT, u, uc);
            if (!bs.valid) continue;
            float evalPdf = 0.0f;
            float evalF = EvalSssBoundary(woTest, bs.wiLocal, 0.25f, 0.25f, etaI, etaT, &evalPdf);
            float expectedW = evalF * fabsf(bs.wiLocal.z) / fmaxf(1e-8f, evalPdf);
            TEST_ASSERT(fabsf(bs.pdf - evalPdf) / fmaxf(1e-5f, evalPdf) < 1e-3f &&
                            fabsf(bs.weight - expectedW) / fmaxf(1e-5f, expectedW) < 1e-3f,
                        "SampleSssBoundary and EvalSssBoundary disagree");
        }
    }

    float wfSmooth = 0.0f;
    float wfRough = 0.0f;
    runSlabWalk(1.0f, 0.10f, 0.40f, 1.35f, 0.0f, 0.0f, 256, 8192u, 4401u, &wfSmooth, nullptr,
                nullptr);
    runSlabWalk(1.0f, 0.10f, 0.40f, 1.35f, 0.25f, 0.0f, 256, 8192u, 4409u, &wfRough, nullptr,
                nullptr);
    if (wfSmooth < 0.95f || wfSmooth > 1.03f || wfRough < 0.95f || wfRough > 1.03f) {
        std::fprintf(stderr, "FAIL: SSS white-furnace slab smooth=%.4f rough=%.4f\n", wfSmooth,
                     wfRough);
        return false;
    }

    // -----------------------------------------------------------------------
    // (b) Dwivedi guiding unbiasedness & variance/step reduction oracle
    //     Thick high-albedo slab (albedo=0.98, mfp=0.02, H=1.0, maxSteps=64)
    // -----------------------------------------------------------------------
    {
        float nuTest = ComputeDwivediNu0(0.95f);
        float lhs = 0.5f * 0.95f * nuTest * logf((nuTest + 1.0f) / (nuTest - 1.0f));
        TEST_ASSERT(fabsf(lhs - 1.0f) < 1e-4f, "ComputeDwivediNu0 dispersion equation mismatch");
        float dwPdfInt = 0.0f;
        constexpr int kQuad = 2048;
        float dMu = 2.0f / static_cast<float>(kQuad);
        for (int k = 0; k < kQuad; ++k) {
            float mu = -1.0f + (static_cast<float>(k) + 0.5f) * dMu;
            dwPdfInt += 2.0f * kPi * EvalDwivediPhasePdf(mu, nuTest) * dMu;
        }
        TEST_ASSERT(fabsf(dwPdfInt - 1.0f) < 1e-3f,
                    "EvalDwivediPhasePdf does not normalize to 1.0");
    }

    float meanStd = 0.0f, varStd = 0.0f, stepsStd = 0.0f;
    float meanDw = 0.0f, varDw = 0.0f, stepsDw = 0.0f;
    runSlabWalk(0.98f, 0.02f, 1.0f, 1.0f, 0.0f, 0.0f, 64, 16384u, 5501u, &meanStd, &varStd,
                &stepsStd);
    runSlabWalk(0.98f, 0.02f, 1.0f, 1.0f, 0.0f, 0.5f, 64, 16384u, 5507u, &meanDw, &varDw, &stepsDw);
    if (fabsf(meanDw - meanStd) >= 0.025f || varDw >= varStd || stepsDw >= stepsStd) {
        std::fprintf(stderr,
                     "FAIL: Dwivedi oracle meanDw=%.4f meanStd=%.4f varDw=%.5f varStd=%.5f "
                     "stepsDw=%.2f stepsStd=%.2f\n",
                     meanDw, meanStd, varDw, varStd, stepsDw, stepsStd);
        return false;
    }

    // -----------------------------------------------------------------------
    // (c) Burley Normalized Diffusion normalization, inverse CDF chi2, and Fdr
    // -----------------------------------------------------------------------
    float burleyInt = 0.0f;
    {
        const float d = 0.05f;
        constexpr int kSteps = 16384;
        const float rMax = 40.0f * d;
        const float dr = rMax / static_cast<float>(kSteps);
        for (int k = 0; k < kSteps; ++k) {
            float r = (static_cast<float>(k) + 0.5f) * dr;
            burleyInt += 2.0f * kPi * r * EvalBurleyDiffusionProfile(r, d) * dr;
        }
        TEST_ASSERT(fabsf(burleyInt - 1.0f) < 1e-3f,
                    "Burley diffusion profile radial integral != 1.0");
    }

    float burleyChi2Dof = 0.0f;
    {
        const float d = 0.08f;
        for (int k = 1; k < 100; ++k) {
            float u = static_cast<float>(k) * 0.01f;
            float r = SampleBurleyDiffusionRadius(d, u);
            float x = r / d;
            float cdf = 1.0f - 0.25f * expf(-x) - 0.75f * expf(-x * (1.0f / 3.0f));
            TEST_ASSERT(fabsf(cdf - u) < 1e-4f, "SampleBurleyDiffusionRadius inverse CDF mismatch");
        }

        constexpr int kBins = 16;
        constexpr uint32_t kN = 16384u;
        std::vector<float> obs(kBins, 0.0f);
        uint32_t rng = 0x77112233u;
        for (uint32_t i = 0u; i < kN; ++i) {
            float r = SampleBurleyDiffusionRadius(d, nextRng(rng));
            float x = r / d;
            float cdf =
                Clamp(1.0f - 0.25f * expf(-x) - 0.75f * expf(-x * (1.0f / 3.0f)), 0.0f, 0.999999f);
            int b = static_cast<int>(cdf * static_cast<float>(kBins));
            if (b >= kBins) b = kBins - 1;
            obs[b] += 1.0f;
        }
        float expected = static_cast<float>(kN) / static_cast<float>(kBins);
        float chi2 = 0.0f;
        for (int b = 0; b < kBins; ++b) {
            float diff = obs[b] - expected;
            chi2 += (diff * diff) / expected;
        }
        burleyChi2Dof = chi2 / static_cast<float>(kBins - 1);
        TEST_ASSERT(burleyChi2Dof < 2.2f, "Burley radial sampling chi2/dof exceeded threshold");
    }

    {
        const float etas[] = {1.0f / 1.5f, 1.0f / 1.35f, 1.35f, 1.5f};
        for (float eta : etas) {
            constexpr int kQuad = 4096;
            float dMu = 1.0f / static_cast<float>(kQuad);
            float numMom = 0.0f;
            for (int k = 0; k < kQuad; ++k) {
                float mu = (static_cast<float>(k) + 0.5f) * dMu;
                numMom += FresnelDielectric(mu, eta, 1.0f) * mu * dMu;
            }
            float polyMom = BurleyFresnelMoment1(eta);
            TEST_ASSERT(fabsf(polyMom - numMom) < 2.5e-3f,
                        "BurleyFresnelMoment1 disagrees with numerical quadrature");
        }
    }

    // -----------------------------------------------------------------------
    // (d) PBRT & MaterialX subsurface loader assertions
    // -----------------------------------------------------------------------
    {
        const std::string pbrtPath =
            std::string(PBRT_SOURCE_DIR) + "/build/test_p22_slice4_sss.pbrt";
        TempFileGuard pbrtGuard(pbrtPath);
        {
            std::ofstream pf(pbrtPath);
            pf << "WorldBegin\n"
                  "AttributeBegin\n"
                  "Material \"subsurface\" \"rgb reflectance\" [0.85 0.50 0.35] "
                  "\"rgb mfp\" [0.12 0.06 0.03] \"float scale\" [2.5] \"float eta\" [1.38] "
                  "\"float g\" [0.4] \"float roughness\" [0.15] \"bool remaproughness\" [false] "
                  "\"string mode\" [\"burley\"]\n"
                  "Shape \"trianglemesh\" \"point P\" [0 0 0  1 0 0  0 1 0] \"integer indices\" "
                  "[0 1 2]\n"
                  "AttributeEnd\n"
                  "WorldEnd\n";
        }
        SceneData pbrtScene;
        TEST_ASSERT(LoadSceneFromFile(pbrtPath, &pbrtScene), "Failed to load PBRT SSS scene");
        bool foundSss = false;
        for (size_t i = 0; i < pbrtScene.materials.size(); ++i) {
            const GpuMaterial& m = pbrtScene.materials[i];
            if (static_cast<MaterialType>(m.type) != MaterialType::kSubsurface) continue;
            TEST_ASSERT(i < pbrtScene.materialExt.size(), "Missing GpuMaterialExt for PBRT SSS");
            const GpuMaterialExt& ext = pbrtScene.materialExt[i];
            TEST_ASSERT(Length(m.albedo - Vec3f(0.85f, 0.50f, 0.35f)) < 1e-4f &&
                            Length(m.sssMeanFreePath - Vec3f(0.12f, 0.06f, 0.03f)) < 1e-4f &&
                            fabsf(m.eta - 1.38f) < 1e-4f && fabsf(m.sssAnisotropy - 0.4f) < 1e-4f &&
                            fabsf(m.roughness * m.roughness - 0.15f) < 1e-4f &&
                            fabsf(ext.sssScale - 2.5f) < 1e-4f &&
                            ext.sssMode == kSssModeBurleyDiffusion,
                        "PBRT subsurface material parameters mismatch");
            foundSss = true;
        }
        TEST_ASSERT(foundSss, "PBRT subsurface material not found in loaded scene");

        const std::string mtlxSssXml =
            "<materialx version=\"1.39\">\n"
            "  <standard_surface name=\"MarbleSSS\" type=\"surfaceshader\">\n"
            "    <input name=\"base_color\" type=\"color3\" value=\"0.9, 0.85, 0.8\" />\n"
            "    <input name=\"specular_IOR\" type=\"float\" value=\"1.45\" />\n"
            "    <input name=\"specular_roughness\" type=\"float\" value=\"0.18\" />\n"
            "    <input name=\"subsurface\" type=\"float\" value=\"1.0\" />\n"
            "    <input name=\"subsurface_radius\" type=\"color3\" value=\"0.2, 0.1, 0.05\" />\n"
            "    <input name=\"subsurface_scale\" type=\"float\" value=\"1.75\" />\n"
            "    <input name=\"subsurface_anisotropy\" type=\"float\" value=\"0.35\" />\n"
            "    <input name=\"subsurface_type\" type=\"string\" value=\"burley\" />\n"
            "  </standard_surface>\n"
            "</materialx>\n";
        GpuMaterial mtlxMat{};
        GpuMaterialExt mtlxExt{};
        TEST_ASSERT(LoadMaterialXString(mtlxSssXml, &mtlxMat, nullptr, &mtlxExt),
                    "MaterialX SSS parse failed");
        TEST_ASSERT(static_cast<MaterialType>(mtlxMat.type) == MaterialType::kSubsurface &&
                        fabsf(mtlxMat.eta - 1.45f) < 1e-4f &&
                        fabsf(mtlxMat.roughness - 0.18f) < 1e-4f &&
                        fabsf(mtlxMat.sssAnisotropy - 0.35f) < 1e-4f &&
                        Length(mtlxMat.sssMeanFreePath - Vec3f(0.2f, 0.1f, 0.05f)) < 1e-4f &&
                        fabsf(mtlxExt.sssScale - 1.75f) < 1e-4f &&
                        mtlxExt.sssMode == kSssModeBurleyDiffusion,
                    "MaterialX SSS parameters mismatch");
    }

    std::printf("[PASS] TestP22Slice4SssOracle (wfSmooth=%.4f wfRough=%.4f dwMean=%.4f "
                "stdMean=%.4f dwVar=%.5f stdVar=%.5f dwSteps=%.2f stdSteps=%.2f "
                "burleyInt=%.5f burleyChi2=%.3f)\n",
                wfSmooth, wfRough, meanDw, meanStd, varDw, varStd, stepsDw, stepsStd, burleyInt,
                burleyChi2Dof);
    return true;
}

} // namespace pbrt_tests
