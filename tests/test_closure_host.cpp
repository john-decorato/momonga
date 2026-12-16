#include "test_harness.hpp"

#include "core/math.cuh"
#include "gpu/path_guiding.cuh"
#include "gpu/wavefront_closure.cuh"
#include "materials/bsdf_eval.cuh"
#include "materials/closure.cuh"
#include "materials/hair_bsdf.cuh"
#include "materials/layered_bsdf.cuh"
#include "materials/material.cuh"
#include "materials/p2_luts.cuh"
#include "sampling/sampler.cuh"
#include "scene/scene.hpp"
#include "spectral/rgb2spec_lut.cuh"
#include "spectral/spectral_bsdf.cuh"
#include "spectral/spectrum.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace pbrt_tests {

using namespace pbrt;

namespace {

bool NearRel(float a, float b, float tol = 1e-4f) {
    if (!std::isfinite(a) || !std::isfinite(b)) return false;
    return std::fabs(a - b) <= tol * fmaxf(1.0f, fmaxf(std::fabs(a), std::fabs(b)));
}

bool NearVecRel(const Vec3f& a, const Vec3f& b, float tol = 1e-4f) {
    return NearRel(a.x, b.x, tol) && NearRel(a.y, b.y, tol) && NearRel(a.z, b.z, tol);
}

bool NearF4Rel(float4 a, float4 b, float tol = 1e-4f) {
    return NearRel(a.x, b.x, tol) && NearRel(a.y, b.y, tol) && NearRel(a.z, b.z, tol) &&
           NearRel(a.w, b.w, tol);
}

bool Vec3ExactEqual(const Vec3f& a, const Vec3f& b) {
    return a.x == b.x && a.y == b.y && a.z == b.z;
}

bool Float4ExactEqual(float4 a, float4 b) {
    return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

bool ClosureEvalExactEqual(const ClosureEvalResult& a, const ClosureEvalResult& b) {
    return Vec3ExactEqual(a.f, b.f) && a.pdfFwd == b.pdfFwd && a.pdfRev == b.pdfRev;
}

bool ClosureEvalIsZero(const ClosureEvalResult& r) {
    return Vec3ExactEqual(r.f, Vec3f(0.0f)) && r.pdfFwd == 0.0f && r.pdfRev == 0.0f;
}

bool ClosureSampleExactEqual(const ClosureSample& a, const ClosureSample& b) {
    return Vec3ExactEqual(a.wiLocal, b.wiLocal) && Vec3ExactEqual(a.f, b.f) &&
           a.pdfFwd == b.pdfFwd && a.pdfRev == b.pdfRev &&
           a.sampledRoughness == b.sampledRoughness && a.lobeFlags == b.lobeFlags &&
           a.lobeKind == b.lobeKind && a.lobeIdx == b.lobeIdx && a.isDelta == b.isDelta &&
           a.isTransmission == b.isTransmission && a.isDiffuse == b.isDiffuse && a.valid == b.valid;
}

bool ClosureSampleIsEmpty(const ClosureSample& s) {
    return !s.valid && Vec3ExactEqual(s.wiLocal, Vec3f(0.0f)) && Vec3ExactEqual(s.f, Vec3f(0.0f)) &&
           s.pdfFwd == 0.0f && s.pdfRev == 0.0f;
}

bool ClosureSpectralEvalExactEqual(const ClosureSpectralEvalResult& a,
                                   const ClosureSpectralEvalResult& b) {
    return Float4ExactEqual(a.f4, b.f4) && a.pdfFwd == b.pdfFwd && a.pdfRev == b.pdfRev;
}

bool ClosureSpectralEvalIsZero(const ClosureSpectralEvalResult& r) {
    return Float4ExactEqual(r.f4, make_float4(0.0f, 0.0f, 0.0f, 0.0f)) && r.pdfFwd == 0.0f &&
           r.pdfRev == 0.0f;
}

bool ClosureSpectralSampleExactEqual(const ClosureSpectralSample& a,
                                     const ClosureSpectralSample& b) {
    return Float4ExactEqual(a.w4, b.w4) && ClosureSampleExactEqual(a.sample, b.sample) &&
           a.terminateSecondary == b.terminateSecondary;
}

bool ClosureSpectralSampleIsEmpty(const ClosureSpectralSample& s) {
    return !s.terminateSecondary && Float4ExactEqual(s.w4, make_float4(0.0f, 0.0f, 0.0f, 0.0f)) &&
           ClosureSampleIsEmpty(s.sample);
}

ClosureEvalContext MakeHostEvalCtx(const GpuMaterial* mats = nullptr,
                                   const GpuMaterialExt* exts = nullptr, uint32_t matCount = 0u,
                                   const GpuMaterial* botMat = nullptr,
                                   const GpuMaterialExt* botExt = nullptr,
                                   uint32_t layerSeed = 0x9E3779B9u,
                                   TransportMode mode = TransportMode::kRadiance) {
    ClosureEvalContext ctx{};
    ctx.dielectricELut = kDielectricELutHost;
    ctx.dielectricEAvgLut = kDielectricEAvgHost;
    ctx.sheenLtcLut = kSheenLtcLutHost;
    ctx.materials = mats;
    ctx.materialExt = exts;
    ctx.materialCount = matCount;
    ctx.layeredBotMat = botMat;
    ctx.layeredBotExt = botExt;
    ctx.layerSeed = layerSeed;
    ctx.mode = mode;
    return ctx;
}

std::vector<Vec3f> BuildDirectionGrid() {
    std::vector<Vec3f> dirs;
    const float cosVals[5] = {0.96f, 0.72f, 0.42f, -0.45f, -0.88f};
    const float phis[4] = {0.15f, 1.15f, 2.35f, 4.10f};
    for (float cz : cosVals) {
        float s = sqrtf(fmaxf(0.0f, 1.0f - cz * cz));
        for (float ph : phis) {
            dirs.push_back(Normalize(Vec3f(s * cosf(ph), s * sinf(ph), cz)));
        }
    }
    return dirs;
}

struct HostClosureFixture {
    std::vector<GpuSpectralCurve> curves;
    std::vector<float2> spdSamples;
    std::vector<GpuMaterial> mats;
    std::vector<GpuMaterialExt> exts;
    std::vector<GpuMaterialSpectral> matSpecs;

    int32_t AddTabulatedCurve(const std::vector<float2>& pts) {
        int32_t id = static_cast<int32_t>(curves.size());
        GpuSpectralCurve c{};
        c.type = static_cast<uint32_t>(SpectralCurveType::kTabulated);
        c.offset = static_cast<uint32_t>(spdSamples.size());
        c.count = static_cast<uint32_t>(pts.size());
        curves.push_back(c);
        for (const float2& p : pts) {
            spdSamples.push_back(p);
        }
        return id;
    }

    int32_t AddSellmeierCurve(float b0, float c0, float b1, float c1, float b2, float c2) {
        int32_t id = static_cast<int32_t>(curves.size());
        GpuSpectralCurve c{};
        c.type = static_cast<uint32_t>(SpectralCurveType::kSellmeier);
        c.offset = static_cast<uint32_t>(spdSamples.size());
        c.count = 3u;
        curves.push_back(c);
        spdSamples.push_back(make_float2(b0, c0));
        spdSamples.push_back(make_float2(b1, c1));
        spdSamples.push_back(make_float2(b2, c2));
        return id;
    }

    uint32_t AddMat(const GpuMaterial& m, const GpuMaterialExt* e = nullptr,
                    const GpuMaterialSpectral* ms = nullptr) {
        uint32_t id = static_cast<uint32_t>(mats.size());
        GpuMaterial mc = m;
        GpuMaterialExt ec{};
        InitDefaultMaterialExt(&ec);
        if (e != nullptr) {
            ec = *e;
            mc.flags |= kMatFlagHasExt;
        }
        GpuMaterialSpectral msc{};
        if (ms != nullptr) msc = *ms;
        mats.push_back(mc);
        exts.push_back(ec);
        matSpecs.push_back(msc);
        return id;
    }

    DeviceSceneView MakeSceneView() const {
        DeviceSceneView scene{};
        scene.materials = mats.data();
        scene.materialExt = exts.data();
        scene.rgb2specLut = kRgb2SpecLutHost;
        scene.dielectricELut = kDielectricELutHost;
        scene.dielectricEAvgLut = kDielectricEAvgHost;
        scene.sheenLtcLut = kSheenLtcLutHost;
        scene.spectralCurves = curves.data();
        scene.spectralCurveCount = static_cast<uint32_t>(curves.size());
        scene.spdSamples = spdSamples.data();
        scene.materialSpectral = matSpecs.data();
        scene.materialSpectralCount = static_cast<uint32_t>(matSpecs.size());
        return scene;
    }

    ClosureEvalContext MakeHostCtx(uint32_t layerSeed = 0x9E3779B9u,
                                   TransportMode mode = TransportMode::kRadiance) const {
        return MakeHostEvalCtx(mats.data(), exts.data(), static_cast<uint32_t>(mats.size()),
                               nullptr, nullptr, layerSeed, mode);
    }

    const GpuMaterialExt* ExtPtr(uint32_t matId) const {
        return ((mats[matId].flags & kMatFlagHasExt) != 0u) ? &exts[matId] : nullptr;
    }

    SurfaceClosure BuildClosure(uint32_t matId, float hairH = 0.0f, float etaIOverride = -1.0f,
                                float etaTOverride = -1.0f, float uMix = 0.5f) const {
        ClosureBuildParams bp{};
        bp.matId = matId;
        bp.materials = mats.data();
        bp.materialExt = exts.data();
        bp.materialCount = static_cast<uint32_t>(mats.size());
        bp.hairH = hairH;
        bp.uMix = uMix;
        bp.etaIOverride = etaIOverride;
        bp.etaTOverride = etaTOverride;
        return BuildClosureFromMaterial(mats[matId], ExtPtr(matId), bp);
    }
};

} // namespace

bool TestSurfaceClosureParityOracle() {
    static_assert(sizeof(ClosureLobe) == 64, "ClosureLobe size check");
    static_assert(alignof(ClosureLobe) == 16, "ClosureLobe align check");
    static_assert(std::is_trivially_copyable_v<ClosureLobe> &&
                      std::is_standard_layout_v<ClosureLobe>,
                  "ClosureLobe layout check");
    static_assert(sizeof(SurfaceClosure) == 592, "SurfaceClosure size check");
    static_assert(alignof(SurfaceClosure) == 16, "SurfaceClosure align check");
    static_assert(std::is_trivially_copyable_v<SurfaceClosure> &&
                      std::is_standard_layout_v<SurfaceClosure>,
                  "SurfaceClosure layout check");

    GpuMaterial matteLambert = MakeMatteMaterial(Vec3f(0.75f, 0.35f, 0.20f), 0.0f);
    GpuMaterial matteEon = MakeMatteMaterial(Vec3f(0.65f, 0.55f, 0.45f), 0.65f);

    GpuMaterial transMatte =
        MakeTranslucentMaterial(Vec3f(0.35f, 0.45f, 0.25f), Vec3f(0.40f, 0.20f, 0.30f));
    transMatte.roughness = 0.3f;
    transMatte.roughnessV = 0.3f;

    GpuMaterial transGlossy =
        MakeTranslucentMaterial(Vec3f(0.30f, 0.40f, 0.20f), Vec3f(0.35f, 0.25f, 0.30f));
    transGlossy.specular = Vec3f(0.85f, 0.85f, 0.85f);
    transGlossy.roughness = 0.25f;
    transGlossy.roughnessV = 0.40f;
    transGlossy.eta = 1.45f;

    GpuMaterial mirrorSmooth = MakeMirrorMaterial(Vec3f(0.95f, 0.90f, 0.85f));
    GpuMaterial mirrorRough = MakeMirrorMaterial(Vec3f(0.92f, 0.86f, 0.78f));
    mirrorRough.roughness = 0.20f;
    mirrorRough.roughnessV = 0.40f;

    GpuMaterial metalSmooth =
        MakeMetalMaterial(Vec3f(0.18f, 0.42f, 1.37f), Vec3f(3.42f, 2.35f, 1.77f), 0.0f);
    GpuMaterial metalRough =
        MakeMetalMaterial(Vec3f(0.20f, 0.92f, 1.10f), Vec3f(3.91f, 2.45f, 2.14f), 0.35f, 0.50f);
    GpuMaterial metalIrid = metalRough;
    metalIrid.iridescence = 0.75f;
    metalIrid.iridescenceIor = 1.40f;
    metalIrid.iridescenceThicknessNm = 420.0f;

    GpuMaterial glassSmooth =
        MakeGlassMaterial(Vec3f(0.98f, 0.96f, 0.94f), Vec3f(0.92f, 0.97f, 0.95f), 1.52f, 0.0f);
    GpuMaterial glassRough = MakeGlassMaterial(Vec3f(0.95f, 0.93f, 0.91f),
                                               Vec3f(0.88f, 0.94f, 0.90f), 1.50f, 0.35f, 0.55f);
    GpuMaterial glassThin =
        MakeGlassMaterial(Vec3f(0.95f), Vec3f(0.90f, 0.95f, 0.92f), 1.50f, 0.40f);
    glassThin.flags |= kMatFlagThinWalled;
    GpuMaterial glassIrid = glassRough;
    glassIrid.iridescence = 0.80f;
    glassIrid.iridescenceIor = 1.38f;
    glassIrid.iridescenceThicknessNm = 380.0f;

    GpuMaterial plasticStd = MakePlasticMaterial(Vec3f(0.60f, 0.25f, 0.15f),
                                                 Vec3f(0.90f, 0.85f, 0.80f), 0.25f, 1.50f, 0.40f);
    GpuMaterial plasticIrid = plasticStd;
    plasticIrid.iridescence = 0.70f;
    plasticIrid.iridescenceIor = 1.35f;
    plasticIrid.iridescenceThicknessNm = 360.0f;

    GpuMaterial substrateStd =
        MakeSubstrateMaterial(Vec3f(0.55f, 0.30f, 0.20f), Vec3f(0.25f, 0.22f, 0.18f), 0.30f, 0.50f);

    GpuMaterial princDiel = MakePrincipledMaterial(Vec3f(0.70f, 0.28f, 0.18f), 0.0f, 0.35f, 1.50f);
    GpuMaterial princMet = MakePrincipledMaterial(Vec3f(0.90f, 0.72f, 0.35f), 1.0f, 0.28f, 1.50f);
    GpuMaterial princCoatSheen =
        MakePrincipledMaterial(Vec3f(0.65f, 0.25f, 0.20f), 0.25f, 0.40f, 1.50f, 0.55f);
    princCoatSheen.specular = Vec3f(0.90f, 0.85f, 0.80f);
    princCoatSheen.specularFactor = 0.85f;
    princCoatSheen.sheenColor = Vec3f(0.75f, 0.60f, 0.50f);
    princCoatSheen.sheenRoughness = 0.45f;
    princCoatSheen.clearcoat = 0.80f;
    princCoatSheen.clearcoatRoughness = 0.15f;
    princCoatSheen.iridescence = 0.55f;
    princCoatSheen.iridescenceIor = 1.35f;
    princCoatSheen.iridescenceThicknessNm = 410.0f;
    princCoatSheen.flags |= kMatFlagHasExt;
    GpuMaterialExt princCoatSheenExt{};
    InitDefaultMaterialExt(&princCoatSheenExt);
    princCoatSheenExt.coatColor = Vec3f(0.85f, 0.90f, 0.75f);
    princCoatSheenExt.coatIor = 1.65f;
    princCoatSheenExt.coatAnisotropy = 0.45f;
    princCoatSheenExt.coatDarkening = 0.80f;
    princCoatSheenExt.specularTintFactor = 0.70f;

    GpuMaterial princUber = princCoatSheen;
    princUber.category = static_cast<uint32_t>(MaterialCategory::kSpecial);
    GpuMaterialExt princUberExt = princCoatSheenExt;
    princUberExt.transmissionWeight = 0.35f;
    princUberExt.subsurfaceWeight = 0.30f;
    princUberExt.diffuseTransmissionWeight = 0.25f;
    princUberExt.diffuseTransmissionColor = Vec3f(0.45f, 0.75f, 0.35f);

    GpuMaterial sssMat =
        MakeSubsurfaceMaterial(Vec3f(0.80f, 0.45f, 0.35f), Vec3f(0.08f, 0.04f, 0.02f), 1.38f, 0.3f);
    sssMat.roughness = 0.30f;
    sssMat.roughnessV = 0.30f;
    sssMat.flags |= kMatFlagHasExt;
    GpuMaterialExt sssExt{};
    InitDefaultMaterialExt(&sssExt);
    sssExt.sssMode = kSssModeBurleyDiffusion;
    sssExt.sssScale = 1.5f;
    sssExt.sssDwivediWeight = 0.65f;

    GpuMaterial hairMelanin = MakeHairMaterial(0.45f, 0.60f, 0.28f, 0.35f, 1.55f);
    hairMelanin.flags |= kMatFlagHasExt;
    GpuMaterialExt hairExt1{};
    InitDefaultMaterialExt(&hairExt1);
    hairExt1.hairColorMode = 1u;
    hairExt1.hairSigmaA = Vec3f(0.35f, 0.75f, 1.25f);
    hairExt1.hairCuticleAngle = 3.5f;
    hairExt1.hairMedullaWeight = 0.25f;
    hairExt1.hairMedullaRadius = 0.55f;
    hairExt1.hairDualScatter = 0.40f;

    GpuMaterialExt hairExt2 = hairExt1;
    hairExt2.hairColorMode = 2u;
    hairExt2.hairSigmaA = Vec3f(0.65f, 0.35f, 0.18f);

    GpuMaterialExt hairExt3 = hairExt1;
    hairExt3.hairColorMode = 3u;

    GpuMaterial ifaceMat = MakeInterfaceMaterial(20u);

    GpuMaterial layeredRoughMatte =
        MakeLayeredMaterial(0u, 1.52f, 0.25f, 0.12f, Vec3f(0.20f, 0.05f, 0.10f));
    layeredRoughMatte.iridescence = 0.40f;
    layeredRoughMatte.iridescenceIor = 1.35f;
    layeredRoughMatte.iridescenceThicknessNm = 320.0f;

    GpuMaterial layeredSmoothMatte =
        MakeLayeredMaterial(0u, 1.50f, 0.0f, 0.08f, Vec3f(0.10f, 0.20f, 0.05f));
    GpuMaterial layeredOverMetal = MakeLayeredMaterial(1u, 1.50f, 0.20f, 0.05f);
    GpuMaterial layeredOverGlass = MakeLayeredMaterial(2u, 1.48f, 0.22f, 0.06f);
    GpuMaterial layeredCollapsible = MakeLayeredMaterial(3u, 1.0f, 0.0f, 0.0f);

    GpuMaterial mixTable[6]{};
    GpuMaterialExt mixExtTable[6]{};
    for (auto& extEntry : mixExtTable)
        InitDefaultMaterialExt(&extEntry);
    mixTable[0] = matteEon;
    mixTable[1] = metalRough;
    mixTable[2] = glassRough;
    mixTable[3] = plasticStd;
    mixTable[4] = MakeMixMaterial(Vec3f(0.5f));
    mixExtTable[4].mixAmount = 0.40f;
    mixExtTable[4].mixMatId0 = 0u;
    mixExtTable[4].mixMatId1 = 1u;
    mixTable[5] = MakeMixMaterial(Vec3f(0.5f));
    mixExtTable[5].mixAmount = 0.50f;
    mixExtTable[5].mixMatId0 = 4u;
    mixExtTable[5].mixMatId1 = 2u;

    SurfaceClosure uberC = BuildClosureFromMaterial(princUber, &princUberExt);
    TEST_ASSERT(uberC.lobeCount == kMaxClosureLobes,
                "Principled Uber with sheen+coat+glass+SSS+DT must emit 7 lobes");
    TEST_ASSERT(uberC.tier == ClosureTier::kStandard, "Principled Uber must be kStandard tier");
    float uberSW = 0.0f;
    for (uint8_t i = 0u; i < uberC.lobeCount; ++i)
        uberSW += uberC.lobes[i].sampleWeight;
    TEST_ASSERT(NearRel(uberSW, 1.0f, 1e-5f), "Principled Uber sampleWeight sum must be 1.0");
    SurfaceClosure uberCopy{};
    std::memcpy(&uberCopy, &uberC, sizeof(SurfaceClosure));
    const void* uberCopyBytes = &uberCopy;
    const void* uberCBytes = &uberC;
    TEST_ASSERT(std::memcmp(uberCopyBytes, uberCBytes, sizeof(SurfaceClosure)) == 0,
                "SurfaceClosure memcpy round-trip mismatch");

    SurfaceClosure metPC = BuildClosureFromMaterial(princMet);
    TEST_ASSERT(metPC.lobeCount == 2u, "Metallic=1 principled must keep base diffuse lobe for PDF");
    TEST_ASSERT(!ClosureHasDiffuse(metPC),
                "Metallic=1 principled must not advertise diffuse reflectance");

    SurfaceClosure sssC = BuildClosureFromMaterial(sssMat, &sssExt);
    TEST_ASSERT(sssC.tier == ClosureTier::kSpecial && sssC.lobeCount == 1u &&
                    static_cast<ClosureLobeKind>(sssC.lobes[0].kind) ==
                        ClosureLobeKind::kSubsurface &&
                    sssC.sssMode == kSssModeBurleyDiffusion &&
                    NearVecRel(sssC.lobes[0].colorB, sssMat.sssMeanFreePath * 1.5f, 1e-5f),
                "kSubsurface closure fields mismatch");
    SurfaceClosure hairC0 = BuildClosureFromMaterial(hairMelanin);
    TEST_ASSERT(hairC0.tier == ClosureTier::kSpecial && hairC0.lobeCount == 1u &&
                    static_cast<ClosureLobeKind>(hairC0.lobes[0].kind) == ClosureLobeKind::kHair,
                "kHair closure must be kSpecial with 1 kHair lobe");
    SurfaceClosure layC = BuildClosureFromMaterial(layeredRoughMatte);
    TEST_ASSERT(layC.tier == ClosureTier::kSpecial && layC.lobeCount == 1u &&
                    static_cast<ClosureLobeKind>(layC.lobes[0].kind) == ClosureLobeKind::kLayered &&
                    layC.specialSubMatId == 0u,
                "kLayered closure must be kSpecial with 1 kLayered lobe");

    ClosureBuildParams collapseParams{};
    collapseParams.materials = mixTable;
    collapseParams.materialExt = mixExtTable;
    collapseParams.materialCount = 6u;
    SurfaceClosure collapsedC =
        BuildClosureFromMaterial(layeredCollapsible, nullptr, collapseParams);
    TEST_ASSERT(collapsedC.tier == ClosureTier::kStandard && collapsedC.lobeCount == 2u &&
                    !ClosureHasFlag(collapsedC, kClosureFlagLayered) &&
                    collapsedC.sourceMatId == 3u,
                "Collapsible kLayered must collapse directly into bottom plastic closure");

    ClosureBuildParams mixParams{};
    mixParams.materials = mixTable;
    mixParams.materialExt = mixExtTable;
    mixParams.materialCount = 6u;
    mixParams.matId = 5u;

    mixParams.uMix = 0.10f;
    SurfaceClosure mixChild2 = BuildClosureFromMaterial(mixTable[5], &mixExtTable[5], mixParams);
    TEST_ASSERT(mixChild2.sourceMatId == 2u && mixChild2.lobeCount == 1u &&
                    static_cast<ClosureLobeKind>(mixChild2.lobes[0].kind) ==
                        ClosureLobeKind::kMicrofacetGlass,
                "Nested kMix uMix=0.10 must resolve to glassRough (id 2)");

    mixParams.uMix = 0.60f;
    SurfaceClosure mixChild1 = BuildClosureFromMaterial(mixTable[5], &mixExtTable[5], mixParams);
    TEST_ASSERT(mixChild1.sourceMatId == 1u && mixChild1.lobeCount == 1u &&
                    static_cast<LobeFresnelKind>(mixChild1.lobes[0].fresnelKind) ==
                        LobeFresnelKind::kConductor,
                "Nested kMix uMix=0.60 must resolve to metalRough (id 1)");

    mixParams.uMix = 0.85f;
    SurfaceClosure mixChild0 = BuildClosureFromMaterial(mixTable[5], &mixExtTable[5], mixParams);
    TEST_ASSERT(mixChild0.sourceMatId == 0u && mixChild0.lobeCount == 1u &&
                    static_cast<ClosureLobeKind>(mixChild0.lobes[0].kind) ==
                        ClosureLobeKind::kDiffuseEon,
                "Nested kMix uMix=0.85 must resolve to matteEon (id 0)");

    SurfaceClosure mixFallback = BuildClosureFromMaterial(mixTable[4], &mixExtTable[4]);
    TEST_ASSERT(mixFallback.lobeCount == 1u &&
                    static_cast<ClosureLobeKind>(mixFallback.lobes[0].kind) ==
                        ClosureLobeKind::kDiffuseEon &&
                    NearVecRel(mixFallback.lobes[0].colorA, mixTable[4].albedo, 1e-6f),
                "kMix with materials==nullptr must fall back to kDiffuseEon");

    const std::vector<Vec3f> dirs = BuildDirectionGrid();
    ClosureEvalContext hostCtx = MakeHostEvalCtx(mixTable, mixExtTable, 6u);

    auto checkEvalParity = [&](const char* label, const SurfaceClosure& c, const GpuMaterial& mat,
                               const GpuMaterialExt* ext, bool useUber, bool useHair, float hairH,
                               bool useLayered, const GpuMaterial* layBot,
                               const GpuMaterialExt* layBotExt, float eta1, float etaI,
                               float etaT) -> bool {
        ClosureEvalContext ctx = hostCtx;
        ctx.layeredBotMat = layBot;
        ctx.layeredBotExt = layBotExt;
        ctx.layerSeed = 0x12345678u;

        uint32_t checked = 0u;
        for (const Vec3f& wo : dirs) {
            for (const Vec3f& wi : dirs) {
                ClosureEvalResult cr = EvalClosure(c, wo, wi, ctx);
                ClosureEvalResult crStd = EvalClosureStandard(c, wo, wi, ctx);
                if (c.tier == ClosureTier::kStandard) {
                    TEST_ASSERT(ClosureEvalExactEqual(crStd, cr),
                                "EvalClosureStandard must match EvalClosure on kStandard");
                } else {
                    TEST_ASSERT(ClosureEvalIsZero(crStd),
                                "EvalClosureStandard must return zero on kSpecial");
                }
                float refPdf = 0.0f;
                Vec3f refF(0.0f);
                if (useUber && ext != nullptr) {
                    refF = EvalPrincipledUberBSDF(mat, *ext, wo, wi, &refPdf, etaI, etaT,
                                                  kDielectricELutHost, kDielectricEAvgHost,
                                                  kSheenLtcLutHost, eta1);
                } else if (useHair) {
                    refF = EvalHairBSDF(mat, wo, wi, &refPdf, hairH, ext);
                } else if (useLayered && layBot != nullptr) {
                    refF = EvalLayeredBSDFWithBottom(
                        mat, *layBot, wo, wi, ctx.layerSeed, &refPdf, eta1, layBotExt,
                        kDielectricELutHost, kDielectricEAvgHost, kSheenLtcLutHost, mixTable);
                } else {
                    refF = EvalBSDF(mat, wo, wi, &refPdf, ext, kDielectricELutHost,
                                    kDielectricEAvgHost, kSheenLtcLutHost, eta1, etaI, etaT);
                }
                ++checked;
                if (!NearVecRel(cr.f, refF, 1e-4f) || !NearRel(cr.pdfFwd, refPdf, 1e-4f)) {
                    std::fprintf(stderr,
                                 "FAIL [EvalParity %s]: wo=(%.3f,%.3f,%.3f) wi=(%.3f,%.3f,%.3f) "
                                 "got f=(%.5f,%.5f,%.5f) pdf=%.5f vs ref f=(%.5f,%.5f,%.5f) "
                                 "pdf=%.5f\n",
                                 label, wo.x, wo.y, wo.z, wi.x, wi.y, wi.z, cr.f.x, cr.f.y, cr.f.z,
                                 cr.pdfFwd, refF.x, refF.y, refF.z, refPdf);
                    return false;
                }
            }
        }
        TEST_ASSERT(checked == dirs.size() * dirs.size(), "EvalParity grid coverage check");
        return true;
    };

    auto bpDefault = [](float eta1 = 1.0f, float etaI = -1.0f, float etaT = -1.0f,
                        float hairH = 0.0f) {
        ClosureBuildParams p{};
        p.mediumEta1 = eta1;
        p.etaIOverride = etaI;
        p.etaTOverride = etaT;
        p.hairH = hairH;
        return p;
    };

    if (!checkEvalParity("kMatte(Lambert)", BuildClosureFromMaterial(matteLambert), matteLambert,
                         nullptr, false, false, 0.0f, false, nullptr, nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kMatte(EON)", BuildClosureFromMaterial(matteEon), matteEon, nullptr,
                         false, false, 0.0f, false, nullptr, nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kTranslucent(matte)", BuildClosureFromMaterial(transMatte), transMatte,
                         nullptr, false, false, 0.0f, false, nullptr, nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kTranslucent(glossy)", BuildClosureFromMaterial(transGlossy), transGlossy,
                         nullptr, false, false, 0.0f, false, nullptr, nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kMirror(smooth)", BuildClosureFromMaterial(mirrorSmooth), mirrorSmooth,
                         nullptr, false, false, 0.0f, false, nullptr, nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kMirror(rough)", BuildClosureFromMaterial(mirrorRough), mirrorRough,
                         nullptr, false, false, 0.0f, false, nullptr, nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kMetal(smooth)", BuildClosureFromMaterial(metalSmooth), metalSmooth,
                         nullptr, false, false, 0.0f, false, nullptr, nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kMetal(rough)", BuildClosureFromMaterial(metalRough), metalRough, nullptr,
                         false, false, 0.0f, false, nullptr, nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kMetal(irid)", BuildClosureFromMaterial(metalIrid), metalIrid, nullptr,
                         false, false, 0.0f, false, nullptr, nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kGlass(smooth)", BuildClosureFromMaterial(glassSmooth), glassSmooth,
                         nullptr, false, false, 0.0f, false, nullptr, nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kGlass(rough)", BuildClosureFromMaterial(glassRough), glassRough, nullptr,
                         false, false, 0.0f, false, nullptr, nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kGlass(thin)", BuildClosureFromMaterial(glassThin), glassThin, nullptr,
                         false, false, 0.0f, false, nullptr, nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kGlass(irid)", BuildClosureFromMaterial(glassIrid), glassIrid, nullptr,
                         false, false, 0.0f, false, nullptr, nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kPlastic(std)", BuildClosureFromMaterial(plasticStd), plasticStd, nullptr,
                         false, false, 0.0f, false, nullptr, nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kPlastic(irid)", BuildClosureFromMaterial(plasticIrid), plasticIrid,
                         nullptr, false, false, 0.0f, false, nullptr, nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kSubstrate", BuildClosureFromMaterial(substrateStd), substrateStd,
                         nullptr, false, false, 0.0f, false, nullptr, nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kPrincipled(diel)", BuildClosureFromMaterial(princDiel), princDiel,
                         nullptr, false, false, 0.0f, false, nullptr, nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kPrincipled(met)", BuildClosureFromMaterial(princMet), princMet, nullptr,
                         false, false, 0.0f, false, nullptr, nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kPrincipled(coat+sheen+irid)",
                         BuildClosureFromMaterial(princCoatSheen, &princCoatSheenExt),
                         princCoatSheen, &princCoatSheenExt, false, false, 0.0f, false, nullptr,
                         nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kPrincipled(uber)", uberC, princUber, &princUberExt, true, false, 0.0f,
                         false, nullptr, nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kSubsurface", sssC, sssMat, &sssExt, false, false, 0.0f, false, nullptr,
                         nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kInterface", BuildClosureFromMaterial(ifaceMat), ifaceMat, nullptr, false,
                         false, 0.0f, false, nullptr, nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity(
            "kHair(mode0)",
            BuildClosureFromMaterial(hairMelanin, nullptr, bpDefault(1.0f, -1.0f, -1.0f, 0.35f)),
            hairMelanin, nullptr, false, true, 0.35f, false, nullptr, nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity(
            "kHair(mode1)",
            BuildClosureFromMaterial(hairMelanin, &hairExt1, bpDefault(1.0f, -1.0f, -1.0f, -0.40f)),
            hairMelanin, &hairExt1, false, true, -0.40f, false, nullptr, nullptr, 1.0f, -1.0f,
            -1.0f))
        return false;
    if (!checkEvalParity(
            "kHair(mode2)",
            BuildClosureFromMaterial(hairMelanin, &hairExt2, bpDefault(1.0f, -1.0f, -1.0f, 0.20f)),
            hairMelanin, &hairExt2, false, true, 0.20f, false, nullptr, nullptr, 1.0f, -1.0f,
            -1.0f))
        return false;
    if (!checkEvalParity(
            "kHair(mode3)",
            BuildClosureFromMaterial(hairMelanin, &hairExt3, bpDefault(1.0f, -1.0f, -1.0f, 0.0f)),
            hairMelanin, &hairExt3, false, true, 0.0f, false, nullptr, nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kLayered(rough/matte)", BuildClosureFromMaterial(layeredRoughMatte),
                         layeredRoughMatte, nullptr, false, false, 0.0f, true, &mixTable[0],
                         nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kLayered(smooth/matte)", BuildClosureFromMaterial(layeredSmoothMatte),
                         layeredSmoothMatte, nullptr, false, false, 0.0f, true, &mixTable[0],
                         nullptr, 1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kLayered(coated/metal)", BuildClosureFromMaterial(layeredOverMetal),
                         layeredOverMetal, nullptr, false, false, 0.0f, true, &mixTable[1], nullptr,
                         1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kLayered(coated/glass)", BuildClosureFromMaterial(layeredOverGlass),
                         layeredOverGlass, nullptr, false, false, 0.0f, true, &mixTable[2], nullptr,
                         1.0f, -1.0f, -1.0f))
        return false;
    if (!checkEvalParity("kLayered(collapsed->plastic)", collapsedC, plasticStd, nullptr, false,
                         false, 0.0f, false, nullptr, nullptr, 1.0f, -1.0f, -1.0f))
        return false;

    constexpr uint32_t kMcSamples = 2048u;
    Vec3f woOblique = Normalize(Vec3f(0.45f, 0.20f, 0.8703f));
    Vec3f woExit = Normalize(Vec3f(0.28f, 0.05f, -0.9587f));
    Vec3f woExitTir = Normalize(Vec3f(0.9539f, 0.0f, -0.30f));

    auto runMcEnergy = [&](const char* name, const SurfaceClosure& c, const Vec3f& wo,
                           float radScaleTrans, float minRefl, float maxRefl, float minTrans,
                           float maxTrans, float minTotal, float maxTotal, uint32_t seed,
                           const GpuMaterial* layBot = nullptr) -> bool {
        ClosureEvalContext ctx = hostCtx;
        ctx.layeredBotMat = layBot;
        float reflAcc = 0.0f;
        float transAcc = 0.0f;
        uint32_t validCount = 0u;
        for (uint32_t s = 0u; s < kMcSamples; ++s) {
            ctx.layerSeed = seed ^ (s * 0x9E3779B9u + 0x517CC1B7u);
            Vec2f u = SobolSample2D(s, 0u, seed);
            float uc = SobolSample1D(s, 2u, seed);
            ClosureSample cs = SampleClosure(c, wo, u, uc, ctx);
            if (s < 64u) {
                ClosureSample csStd = SampleClosureStandard(c, wo, u, uc, ctx);
                if (c.tier == ClosureTier::kStandard) {
                    TEST_ASSERT(ClosureSampleExactEqual(csStd, cs),
                                "SampleClosureStandard must match SampleClosure on kStandard");
                } else {
                    TEST_ASSERT(ClosureSampleIsEmpty(csStd),
                                "SampleClosureStandard must return empty on kSpecial");
                }
            }
            if (!cs.valid) continue;
            ++validCount;
            TEST_ASSERT(IsFinite(cs.f) && IsFinite(cs.wiLocal) && std::isfinite(cs.pdfFwd) &&
                            cs.pdfFwd > 0.0f && cs.f.x >= -1e-5f && cs.f.y >= -1e-5f &&
                            cs.f.z >= -1e-5f,
                        "SampleClosure produced non-finite or negative value");
            if (!cs.isDelta && !ClosureHasFlag(c, kClosureFlagLayered)) {
                ClosureEvalResult ev = EvalClosure(c, wo, cs.wiLocal, ctx);
                if (!NearVecRel(ev.f, cs.f, 2e-4f) || !NearRel(ev.pdfFwd, cs.pdfFwd, 2e-4f)) {
                    std::fprintf(stderr, "FAIL [MC Sample/Eval mismatch %s]\n", name);
                    return false;
                }
            }
            float w = cs.f.x * fabsf(cs.wiLocal.z) / cs.pdfFwd;
            if (cs.isTransmission) {
                transAcc += w * radScaleTrans;
            } else {
                reflAcc += w;
            }
        }
        reflAcc /= static_cast<float>(kMcSamples);
        transAcc /= static_cast<float>(kMcSamples);
        float total = reflAcc + transAcc;
        if (validCount < kMcSamples / 2u || reflAcc < minRefl || reflAcc > maxRefl ||
            transAcc < minTrans || transAcc > maxTrans || total < minTotal || total > maxTotal) {
            std::fprintf(stderr,
                         "FAIL [MC Energy %s]: valid=%u refl=%.4f [%.2f,%.2f] trans=%.4f "
                         "[%.2f,%.2f] total=%.4f [%.2f,%.2f]\n",
                         name, validCount, reflAcc, minRefl, maxRefl, transAcc, minTrans, maxTrans,
                         total, minTotal, maxTotal);
            return false;
        }
        return true;
    };

    GpuMaterial whiteMatte = MakeMatteMaterial(Vec3f(1.0f), 0.50f);
    GpuMaterial whiteTrans = MakeTranslucentMaterial(Vec3f(0.5f), Vec3f(0.5f));
    GpuMaterial whiteTransG = MakeTranslucentMaterial(Vec3f(0.5f), Vec3f(0.5f));
    whiteTransG.specular = Vec3f(1.0f);
    whiteTransG.roughness = 0.30f;
    whiteTransG.roughnessV = 0.30f;
    GpuMaterial whiteMirror = MakeMirrorMaterial(Vec3f(1.0f));
    GpuMaterial whiteMetalR = MakeMetalMaterial(Vec3f(0.0f), Vec3f(1.0f), 0.45f);
    GpuMaterial whiteMetalS = MakeMetalMaterial(Vec3f(0.0f), Vec3f(1.0f), 0.0f);
    GpuMaterial whiteGlassR = MakeGlassMaterial(Vec3f(1.0f), 1.50f, 0.45f);
    GpuMaterial whiteGlassS = MakeGlassMaterial(Vec3f(1.0f), 1.50f, 0.0f);
    GpuMaterial whiteGlassThin = MakeGlassMaterial(Vec3f(1.0f), 1.50f, 0.40f);
    whiteGlassThin.flags |= kMatFlagThinWalled;
    GpuMaterial whiteGlassIrid = whiteGlassR;
    whiteGlassIrid.iridescence = 0.85f;
    whiteGlassIrid.iridescenceIor = 1.38f;
    whiteGlassIrid.iridescenceThicknessNm = 390.0f;
    GpuMaterial whiteGlassIridHi = whiteGlassR;
    whiteGlassIridHi.iridescence = 0.85f;
    whiteGlassIridHi.iridescenceIor = 2.00f;
    whiteGlassIridHi.iridescenceThicknessNm = 390.0f;
    GpuMaterial whitePlastic = MakePlasticMaterial(Vec3f(1.0f), Vec3f(1.0f), 0.35f);
    GpuMaterial whiteSub = MakeSubstrateMaterial(Vec3f(1.0f), Vec3f(1.0f), 0.35f);
    GpuMaterial whitePrinc = MakePrincipledMaterial(Vec3f(1.0f), 0.0f, 0.35f);
    GpuMaterial whiteUber = MakePrincipledMaterial(Vec3f(1.0f), 0.0f, 0.35f, 1.50f);
    whiteUber.flags |= kMatFlagHasExt;
    GpuMaterialExt whiteUberExt{};
    InitDefaultMaterialExt(&whiteUberExt);
    whiteUberExt.transmissionWeight = 0.40f;
    whiteUberExt.subsurfaceWeight = 0.25f;
    whiteUberExt.diffuseTransmissionWeight = 0.25f;
    whiteUberExt.diffuseTransmissionColor = Vec3f(1.0f);
    GpuMaterial whiteSss = MakeSubsurfaceMaterial(Vec3f(1.0f), Vec3f(0.1f));
    GpuMaterial whiteHair = MakeHairMaterial(0.0f, 0.5f, 0.30f, 0.30f, 1.55f);
    GpuMaterial whiteLayered = MakeLayeredMaterial(0u, 1.50f, 0.20f, 0.05f);

    if (!runMcEnergy("kMatte(EON)", BuildClosureFromMaterial(whiteMatte), woOblique, 1.0f, 0.94f,
                     1.06f, 0.0f, 0.001f, 0.94f, 1.06f, 101u))
        return false;
    if (!runMcEnergy("kTranslucent(matte)", BuildClosureFromMaterial(whiteTrans), woOblique, 1.0f,
                     0.44f, 0.56f, 0.44f, 0.56f, 0.94f, 1.06f, 102u))
        return false;
    if (!runMcEnergy("kTranslucent(glossy)", BuildClosureFromMaterial(whiteTransG), woOblique, 1.0f,
                     0.45f, 0.70f, 0.30f, 0.55f, 0.90f, 1.06f, 103u))
        return false;
    if (!runMcEnergy("kMirror(smooth)", BuildClosureFromMaterial(whiteMirror), woOblique, 1.0f,
                     0.99f, 1.01f, 0.0f, 0.001f, 0.99f, 1.01f, 104u))
        return false;
    if (!runMcEnergy("kMetal(rough)", BuildClosureFromMaterial(whiteMetalR), woOblique, 1.0f, 0.94f,
                     1.06f, 0.0f, 0.001f, 0.94f, 1.06f, 105u))
        return false;
    if (!runMcEnergy("kMetal(smooth)", BuildClosureFromMaterial(whiteMetalS), woOblique, 1.0f,
                     0.99f, 1.01f, 0.0f, 0.001f, 0.99f, 1.01f, 106u))
        return false;
    if (!runMcEnergy("kGlass(rough-enter)", BuildClosureFromMaterial(whiteGlassR), woOblique,
                     1.50f * 1.50f, 0.02f, 0.35f, 0.65f, 0.98f, 0.94f, 1.06f, 107u))
        return false;
    if (!runMcEnergy("kGlass(rough-exit)", BuildClosureFromMaterial(whiteGlassR), woExit,
                     (1.0f / 1.50f) * (1.0f / 1.50f), 0.04f, 0.40f, 0.60f, 0.96f, 0.94f, 1.06f,
                     108u))
        return false;
    if (!runMcEnergy("kGlass(rough-exit-TIR)", BuildClosureFromMaterial(whiteGlassR), woExitTir,
                     (1.0f / 1.50f) * (1.0f / 1.50f), 0.60f, 1.06f, 0.0f, 0.45f, 0.94f, 1.06f,
                     120u))
        return false;
    if (!runMcEnergy("kGlass(smooth-enter)", BuildClosureFromMaterial(whiteGlassS), woOblique,
                     1.50f * 1.50f, 0.02f, 0.25f, 0.75f, 0.98f, 0.97f, 1.03f, 109u))
        return false;
    if (!runMcEnergy("kGlass(thin)", BuildClosureFromMaterial(whiteGlassThin), woOblique, 1.0f,
                     0.03f, 0.35f, 0.65f, 0.97f, 0.94f, 1.06f, 110u))
        return false;
    if (!runMcEnergy("kGlass(irid-ar)", BuildClosureFromMaterial(whiteGlassIrid), woOblique,
                     1.50f * 1.50f, 0.005f, 0.35f, 0.65f, 0.995f, 0.94f, 1.06f, 111u))
        return false;
    if (!runMcEnergy("kGlass(irid-hi)", BuildClosureFromMaterial(whiteGlassIridHi), woOblique,
                     1.50f * 1.50f, 0.08f, 0.55f, 0.45f, 0.92f, 0.94f, 1.06f, 121u))
        return false;
    if (!runMcEnergy("kPlastic", BuildClosureFromMaterial(whitePlastic), woOblique, 1.0f, 0.90f,
                     1.06f, 0.0f, 0.001f, 0.90f, 1.06f, 112u))
        return false;
    if (!runMcEnergy("kSubstrate", BuildClosureFromMaterial(whiteSub), woOblique, 1.0f, 0.90f,
                     1.06f, 0.0f, 0.001f, 0.90f, 1.06f, 113u))
        return false;
    if (!runMcEnergy("kPrincipled(diel)", BuildClosureFromMaterial(whitePrinc), woOblique, 1.0f,
                     0.94f, 1.06f, 0.0f, 0.001f, 0.94f, 1.06f, 114u))
        return false;
    if (!runMcEnergy("kPrincipled(uber)", BuildClosureFromMaterial(whiteUber, &whiteUberExt),
                     woOblique, 1.0f, 0.30f, 0.75f, 0.18f, 0.60f, 0.60f, 1.06f, 115u))
        return false;
    if (!runMcEnergy("kSubsurface", BuildClosureFromMaterial(whiteSss), woOblique, 1.0f, 0.94f,
                     1.06f, 0.0f, 0.001f, 0.94f, 1.06f, 116u))
        return false;
    if (!runMcEnergy("kHair", BuildClosureFromMaterial(whiteHair), woOblique, 1.0f, 0.05f, 1.06f,
                     0.0f, 1.06f, 0.45f, 1.06f, 117u))
        return false;
    if (!runMcEnergy("kLayered", BuildClosureFromMaterial(whiteLayered), woOblique, 1.0f, 0.85f,
                     1.08f, 0.0f, 0.001f, 0.85f, 1.08f, 118u, &whiteMatte))
        return false;
    if (!runMcEnergy("kInterface", BuildClosureFromMaterial(ifaceMat), woOblique, 1.0f, 0.0f,
                     0.001f, 0.99f, 1.01f, 0.99f, 1.01f, 119u))
        return false;
    {
        uint32_t collapsedValid = 0u;
        for (uint32_t s = 0u; s < 64u; ++s) {
            Vec2f u = SobolSample2D(s, 0u, 202u);
            float uc = SobolSample1D(s, 2u, 202u);
            ClosureSample cs = SampleClosure(collapsedC, woOblique, u, uc, hostCtx);
            ClosureSample csStd = SampleClosureStandard(collapsedC, woOblique, u, uc, hostCtx);
            TEST_ASSERT(ClosureSampleExactEqual(csStd, cs),
                        "SampleClosureStandard must match SampleClosure on collapsed layered");
            if (cs.valid) ++collapsedValid;
        }
        TEST_ASSERT(collapsedValid >= 32u,
                    "Collapsed layered closure must produce valid standard samples");
    }

    Vec3f woA = Normalize(Vec3f(0.55f, 0.15f, 0.8216f));
    Vec3f wiRefl = Normalize(Vec3f(-0.35f, 0.45f, 0.8216f));
    Vec3f wiTrans = Normalize(Vec3f(-0.32f, -0.10f, -0.9421f));

    auto checkPdfRevDirect = [&](const char* name, const SurfaceClosure& c, const Vec3f& wo,
                                 const Vec3f& wi, const SurfaceClosure* cSwapped = nullptr,
                                 const GpuMaterial* layBot = nullptr) -> bool {
        ClosureEvalContext ctx = hostCtx;
        ctx.layeredBotMat = layBot;
        ClosureEvalResult fwd = EvalClosure(c, wo, wi, ctx);
        ClosureEvalResult rev = EvalClosure(cSwapped ? *cSwapped : c, wi, wo, ctx);
        if (fwd.pdfFwd <= 1e-6f || !NearRel(fwd.pdfRev, rev.pdfFwd, 1e-4f) ||
            !NearRel(rev.pdfRev, fwd.pdfFwd, 1e-4f)) {
            std::fprintf(stderr,
                         "FAIL [pdfRev %s]: fwd=(%.5f, rev=%.5f) vs swapped=(%.5f, rev=%.5f)\n",
                         name, fwd.pdfFwd, fwd.pdfRev, rev.pdfFwd, rev.pdfRev);
            return false;
        }
        return true;
    };

    if (!checkPdfRevDirect("kMatte(EON)", BuildClosureFromMaterial(matteEon), woA, wiRefl))
        return false;
    if (!checkPdfRevDirect("kMetal(rough)", BuildClosureFromMaterial(metalRough), woA, wiRefl))
        return false;
    if (!checkPdfRevDirect("kPlastic", BuildClosureFromMaterial(plasticStd), woA, wiRefl))
        return false;
    if (!checkPdfRevDirect("kPrincipled(coat+sheen)",
                           BuildClosureFromMaterial(princCoatSheen, &princCoatSheenExt), woA,
                           wiRefl))
        return false;
    if (!checkPdfRevDirect("kHair", BuildClosureFromMaterial(hairMelanin, &hairExt1), woA, wiTrans))
        return false;
    if (!checkPdfRevDirect("kLayered(rough/matte)", BuildClosureFromMaterial(layeredRoughMatte),
                           woA, wiRefl, nullptr, &mixTable[0]))
        return false;
    if (!checkPdfRevDirect("kGlass(thick-auto)", BuildClosureFromMaterial(glassRough), woA,
                           wiTrans))
        return false;
    if (!checkPdfRevDirect("kGlass(thin)", BuildClosureFromMaterial(glassThin), woA, wiTrans))
        return false;

    SurfaceClosure glassFwdOver =
        BuildClosureFromMaterial(glassRough, nullptr, bpDefault(1.0f, 1.33f, 1.65f));
    SurfaceClosure glassRevOver =
        BuildClosureFromMaterial(glassRough, nullptr, bpDefault(1.0f, 1.65f, 1.33f));
    if (!checkPdfRevDirect("kGlass(explicit-eta-swap)", glassFwdOver, woA, wiTrans, &glassRevOver))
        return false;

    {
        SurfaceClosure trC = BuildClosureFromMaterial(transGlossy);
        ClosureEvalResult fwd = EvalClosure(trC, woA, wiTrans, hostCtx);
        Vec3f woFlip(wiTrans.x, wiTrans.y, -wiTrans.z);
        Vec3f wiFlip(woA.x, woA.y, -woA.z);
        ClosureEvalResult revFlip = EvalClosure(trC, woFlip, wiFlip, hostCtx);
        TEST_ASSERT(fwd.pdfFwd > 1e-6f && NearRel(fwd.pdfRev, revFlip.pdfFwd, 1e-4f),
                    "kTranslucent diffuse transmission pdfRev must match normal-flipped pdfFwd");
    }

    {
        ClosureEvalContext radCtx = MakeHostEvalCtx(nullptr, nullptr, 0u, nullptr, nullptr,
                                                    0x9E3779B9u, TransportMode::kRadiance);
        ClosureEvalContext impCtx = MakeHostEvalCtx(nullptr, nullptr, 0u, nullptr, nullptr,
                                                    0x9E3779B9u, TransportMode::kImportance);
        SurfaceClosure thickG = BuildClosureFromMaterial(glassRough);
        ClosureEvalResult gRad = EvalClosure(thickG, woA, wiTrans, radCtx);
        ClosureEvalResult gImp = EvalClosure(thickG, woA, wiTrans, impCtx);
        float expectedRatio = glassRough.eta * glassRough.eta;
        TEST_ASSERT(gRad.f.x > 1e-5f && NearVecRel(gImp.f, gRad.f * expectedRatio, 1e-4f),
                    "Thick rough glass kImportance must scale by (etaT/etaI)^2");

        GpuMaterial whiteGlassSingleScatter = MakeGlassMaterial(Vec3f(1.0f), 1.50f, 0.015f);
        SurfaceClosure whiteSsG = BuildClosureFromMaterial(whiteGlassSingleScatter);
        Vec3f wiSnell{};
        TEST_ASSERT(Refract(woA, Normal3f(0.0f, 0.0f, 1.0f), 1.0f / 1.50f, &wiSnell),
                    "Snell refraction setup for Helmholtz reciprocity");
        Vec3f wiNearSnell = Normalize(wiSnell + Vec3f(0.004f, -0.003f, 0.0f));
        ClosureEvalResult wSsImpFwd = EvalClosure(whiteSsG, woA, wiNearSnell, impCtx);
        ClosureEvalResult wSsRadRev = EvalClosure(whiteSsG, wiNearSnell, woA, radCtx);
        TEST_ASSERT(wSsImpFwd.f.x > 1.0f && NearRel(wSsImpFwd.f.x, wSsRadRev.f.x, 1e-4f),
                    "Single-scatter thick glass must satisfy exact Helmholtz reciprocity");

        constexpr float kDielectricLutReciprocityTol = 5e-2f;
        SurfaceClosure whiteThickG = BuildClosureFromMaterial(whiteGlassR);
        ClosureEvalResult wImpFwd = EvalClosure(whiteThickG, woA, wiTrans, impCtx);
        ClosureEvalResult wRadRev = EvalClosure(whiteThickG, wiTrans, woA, radCtx);
        TEST_ASSERT(wImpFwd.f.x > 1e-5f &&
                        NearRel(wImpFwd.f.x, wRadRev.f.x, kDielectricLutReciprocityTol),
                    "Rough thick glass LUT multiscatter reciprocity within LUT grid tolerance");

        ClosureEvalResult gReflRad = EvalClosure(thickG, woA, wiRefl, radCtx);
        ClosureEvalResult gReflImp = EvalClosure(thickG, woA, wiRefl, impCtx);
        TEST_ASSERT(NearVecRel(gReflImp.f, gReflRad.f, 1e-5f),
                    "Thick glass reflection must be invariant to TransportMode");

        SurfaceClosure thinG = BuildClosureFromMaterial(glassThin);
        ClosureEvalResult thinRad = EvalClosure(thinG, woA, wiTrans, radCtx);
        ClosureEvalResult thinImp = EvalClosure(thinG, woA, wiTrans, impCtx);
        TEST_ASSERT(thinRad.f.x > 1e-5f && NearVecRel(thinImp.f, thinRad.f, 1e-5f),
                    "Thin-walled glass transmission must not scale by (etaT/etaI)^2");

        SurfaceClosure smoothThickG = BuildClosureFromMaterial(whiteGlassS);
        ClosureSample sRad = SampleClosure(smoothThickG, woA, Vec2f(0.5f, 0.5f), 0.90f, radCtx);
        ClosureSample sImp = SampleClosure(smoothThickG, woA, Vec2f(0.5f, 0.5f), 0.90f, impCtx);
        TEST_ASSERT(sRad.valid && sImp.valid && sRad.isTransmission && sImp.isTransmission,
                    "Smooth delta glass transmission sample must succeed");
        float wRad = sRad.f.x * fabsf(sRad.wiLocal.z) / sRad.pdfFwd;
        float wImp = sImp.f.x * fabsf(sImp.wiLocal.z) / sImp.pdfFwd;
        TEST_ASSERT(NearRel(wRad, 1.0f / (1.50f * 1.50f), 1e-4f) && NearRel(wImp, 1.0f, 1e-4f),
                    "Smooth thick delta glass kImportance throughput must be 1.0 vs 1/eta^2");
    }

    {
        SurfaceClosure plC = BuildClosureFromMaterial(plasticStd);
        SurfaceClosure prC = BuildClosureFromMaterial(princCoatSheen, &princCoatSheenExt);
        Vec3f woSpec = Normalize(Vec3f(0.50f, 0.0f, 0.8660f));
        Vec3f wiPeak = Vec3f(-woSpec.x, -woSpec.y, woSpec.z);

        ClosureEvalResult plAll = EvalClosure(plC, woSpec, wiPeak, hostCtx, kLobeMaskAll);
        ClosureEvalResult plDiff = EvalClosure(plC, woSpec, wiPeak, hostCtx, kLobeMaskDiffuse);
        ClosureEvalResult plGloss = EvalClosure(plC, woSpec, wiPeak, hostCtx, kLobeMaskGlossy);
        TEST_ASSERT(NearVecRel(plDiff.f + plGloss.f, plAll.f, 1e-5f),
                    "Plastic kLobeMaskDiffuse + kLobeMaskGlossy must equal kLobeMaskAll");
        TEST_ASSERT(Luminance(plDiff.f) < 0.25f * Luminance(plGloss.f),
                    "Plastic diffuse-only mask must remove specular highlight peak");

        ClosureEvalResult prAll = EvalClosure(prC, woSpec, wiPeak, hostCtx, kLobeMaskAll);
        ClosureEvalResult prDiff = EvalClosure(prC, woSpec, wiPeak, hostCtx, kLobeMaskDiffuse);
        ClosureEvalResult prGloss = EvalClosure(prC, woSpec, wiPeak, hostCtx, kLobeMaskGlossy);
        TEST_ASSERT(NearVecRel(prDiff.f + prGloss.f, prAll.f, 1e-5f),
                    "Principled kLobeMaskDiffuse + kLobeMaskGlossy must equal kLobeMaskAll");
        Vec3f unattenuatedDiff =
            EvalEonDiffuse(princCoatSheen.albedo, princCoatSheen.roughness, woSpec, wiPeak) *
            (1.0f - princCoatSheen.metallic);
        TEST_ASSERT(Luminance(prDiff.f) > 0.0f &&
                        Luminance(prDiff.f) < 0.95f * Luminance(unattenuatedDiff),
                    "Principled diffuse-only mask must preserve coat/sheen/dielectric attenuation");

        for (uint32_t s = 0u; s < 128u; ++s) {
            Vec2f u = SobolSample2D(s, 0u, 777u);
            float uc = SobolSample1D(s, 2u, 777u);
            ClosureSample cs = SampleClosure(prC, woSpec, u, uc, hostCtx, kLobeMaskDiffuse);
            TEST_ASSERT(cs.valid && cs.isDiffuse && (cs.lobeFlags & kLobeFlagDiffuse) != 0u,
                        "Masked diffuse sample must select diffuse lobe");
            ClosureEvalResult ev = EvalClosure(prC, woSpec, cs.wiLocal, hostCtx, kLobeMaskDiffuse);
            TEST_ASSERT(NearVecRel(cs.f, ev.f, 1e-4f) && NearRel(cs.pdfFwd, ev.pdfFwd, 1e-4f),
                        "SampleClosure(kLobeMaskDiffuse) must match EvalClosure(kLobeMaskDiffuse)");
        }

        SurfaceClosure grC = BuildClosureFromMaterial(glassRough);
        ClosureEvalResult grReflAll = EvalClosure(grC, woA, wiRefl, hostCtx, kLobeMaskAll);
        ClosureEvalResult grReflOnly = EvalClosure(grC, woA, wiRefl, hostCtx, kLobeMaskReflection);
        ClosureEvalResult grReflTrans =
            EvalClosure(grC, woA, wiRefl, hostCtx, kLobeMaskTransmission);
        TEST_ASSERT(NearVecRel(grReflOnly.f, grReflAll.f, 1e-5f) &&
                        NearVecRel(grReflTrans.f, Vec3f(0.0f), 1e-6f),
                    "Glass kLobeMaskReflection/Transmission hemisphere filter mismatch");

        ClosureEvalResult grTrAll = EvalClosure(grC, woA, wiTrans, hostCtx, kLobeMaskAll);
        ClosureEvalResult grTrOnly = EvalClosure(grC, woA, wiTrans, hostCtx, kLobeMaskTransmission);
        ClosureEvalResult grTrRefl = EvalClosure(grC, woA, wiTrans, hostCtx, kLobeMaskReflection);
        TEST_ASSERT(NearVecRel(grTrOnly.f, grTrAll.f, 1e-5f) &&
                        NearVecRel(grTrRefl.f, Vec3f(0.0f), 1e-6f),
                    "Glass transmission mask hemisphere filter mismatch");
    }

    {
        SurfaceClosure mirC = BuildClosureFromMaterial(mirrorSmooth);
        SurfaceClosure metSC = BuildClosureFromMaterial(metalSmooth);
        SurfaceClosure glSC = BuildClosureFromMaterial(glassSmooth);
        SurfaceClosure ifC = BuildClosureFromMaterial(ifaceMat);
        SurfaceClosure matC = BuildClosureFromMaterial(matteLambert);
        SurfaceClosure plC = BuildClosureFromMaterial(plasticStd);

        TEST_ASSERT(ClosureIsPureDelta(mirC) && !ClosureHasNonDelta(mirC) &&
                        !ClosureHasDiffuse(mirC) && ClosureMinNonDeltaRoughness(mirC) == 0.0f,
                    "Smooth mirror query helpers mismatch");
        TEST_ASSERT(ClosureIsPureDelta(metSC) && ClosureIsPureDelta(glSC) &&
                        ClosureIsPureDelta(ifC) && ClosureIsInterface(ifC),
                    "Pure delta & interface query helpers mismatch");
        TEST_ASSERT(!ClosureIsPureDelta(matC) && ClosureHasNonDelta(matC) &&
                        ClosureHasDiffuse(matC) && NearRel(ClosureMinNonDeltaRoughness(matC), 1.0f),
                    "Matte query helpers mismatch");
        TEST_ASSERT(ClosureHasDiffuse(plC) && ClosureHasRoughLobeAbove(plC, 0.30f) &&
                        NearRel(ClosureMinNonDeltaRoughness(plC), 0.325f, 1e-4f),
                    "Plastic roughness query helpers mismatch");

        ApplyClosureRegularization(&mirC, 0.25f);
        ApplyClosureRegularization(&metSC, 0.25f);
        ApplyClosureRegularization(&glSC, 0.25f);
        ApplyClosureRegularization(&ifC, 0.25f);

        TEST_ASSERT(!ClosureIsPureDelta(mirC) && ClosureHasNonDelta(mirC) &&
                        static_cast<ClosureLobeKind>(mirC.lobes[0].kind) ==
                            ClosureLobeKind::kMicrofacetReflect &&
                        NearRel(ClosureMinNonDeltaRoughness(mirC), 0.25f, 1e-5f),
                    "Regularized mirror must upgrade to kMicrofacetReflect at 0.25");
        TEST_ASSERT(!ClosureIsPureDelta(metSC) &&
                        static_cast<ClosureLobeKind>(metSC.lobes[0].kind) ==
                            ClosureLobeKind::kMicrofacetReflect &&
                        NearRel(ClosureMinNonDeltaRoughness(metSC), 0.25f, 1e-5f),
                    "Regularized metal must upgrade to kMicrofacetReflect at 0.25");
        TEST_ASSERT(!ClosureIsPureDelta(glSC) &&
                        static_cast<ClosureLobeKind>(glSC.lobes[0].kind) ==
                            ClosureLobeKind::kMicrofacetGlass &&
                        NearRel(ClosureMinNonDeltaRoughness(glSC), 0.25f, 1e-5f),
                    "Regularized glass must upgrade to kMicrofacetGlass at 0.25");
        TEST_ASSERT(ClosureIsPureDelta(ifC) && ClosureIsInterface(ifC) &&
                        static_cast<ClosureLobeKind>(ifC.lobes[0].kind) ==
                            ClosureLobeKind::kInterface,
                    "ApplyClosureRegularization must NEVER modify kInterface");

        Vec3f woReg = Normalize(Vec3f(0.4f, 0.0f, 0.9165f));
        Vec3f wiRegR = Normalize(Vec3f(-0.35f, 0.05f, 0.9354f));
        TEST_ASSERT(Luminance(EvalClosure(mirC, woReg, wiRegR, hostCtx).f) > 0.01f &&
                        Luminance(EvalClosure(glSC, woReg, wiTrans, hostCtx).f) > 0.01f,
                    "Regularized mirror/glass must have non-zero continuous EvalClosure");

        GpuMaterial sharpPlastic =
            MakePlasticMaterial(Vec3f(0.85f, 0.80f, 0.75f), Vec3f(1.0f), 0.08f);
        SurfaceClosure spC = BuildClosureFromMaterial(sharpPlastic);
        Vec3f woD = Normalize(Vec3f(0.50f, 0.0f, 0.8660f));
        Vec3f wiSpecPeak = Vec3f(-woD.x, -woD.y, woD.z);
        Vec3f wiFarOff = Normalize(Vec3f(0.60f, 0.45f, 0.6614f));
        TEST_ASSERT(!ClosureSampleIsDiffuseDominant(spC, woD, wiSpecPeak, hostCtx),
                    "Sharp plastic at specular reflection peak must NOT be diffuse-dominant");
        TEST_ASSERT(ClosureSampleIsDiffuseDominant(spC, woD, wiFarOff, hostCtx),
                    "High-albedo plastic far off specular peak must be diffuse-dominant");
        TEST_ASSERT(ClosureSampleIsDiffuseDominant(matC, woD, wiSpecPeak, hostCtx),
                    "Pure matte must be diffuse-dominant");
        TEST_ASSERT(!ClosureSampleIsDiffuseDominant(BuildClosureFromMaterial(metalRough), woD,
                                                    wiFarOff, hostCtx),
                    "Pure metal must NOT be diffuse-dominant");
        TEST_ASSERT(ClosureSampleIsDiffuseDominant(sssC, woD, wiFarOff, hostCtx),
                    "Subsurface upper-hemisphere reflection must be diffuse-dominant");
        TEST_ASSERT(!ClosureSampleIsDiffuseDominant(hairC0, woD, wiFarOff, hostCtx) &&
                        !ClosureSampleIsDiffuseDominant(layC, woD, wiFarOff, hostCtx),
                    "Hair and layered closures must NOT be diffuse-dominant");

        ClosureSample cs = SampleClosure(plC, woD, Vec2f(0.3f, 0.7f), 0.2f, hostCtx);
        BSDFSample bs = ClosureToBSDFSample(cs);
        TEST_ASSERT(bs.valid == cs.valid && NearVecRel(bs.wiLocal, cs.wiLocal, 1e-6f) &&
                        NearVecRel(bs.f, cs.f, 1e-6f) && NearRel(bs.pdf, cs.pdfFwd, 1e-6f) &&
                        bs.isDelta == cs.isDelta && bs.isTransmission == cs.isTransmission &&
                        bs.isDiffuse == cs.isDiffuse,
                    "ClosureToBSDFSample conversion mismatch");

        SurfaceClosure trMatC = BuildClosureFromMaterial(transMatte);
        SurfaceClosure trGlC = BuildClosureFromMaterial(transGlossy);
        SurfaceClosure glRoughC = BuildClosureFromMaterial(glassRough);
        SurfaceClosure glSmoothC = BuildClosureFromMaterial(glassSmooth);
        SurfaceClosure glThinC = BuildClosureFromMaterial(glassThin);
        SurfaceClosure mirSmoothC = BuildClosureFromMaterial(mirrorSmooth);
        SurfaceClosure mirRoughC = BuildClosureFromMaterial(mirrorRough);
        SurfaceClosure metSmoothC = BuildClosureFromMaterial(metalSmooth);
        SurfaceClosure metRoughC = BuildClosureFromMaterial(metalRough);
        SurfaceClosure prDielC = BuildClosureFromMaterial(princDiel);
        SurfaceClosure prCoatAnisoC = BuildClosureFromMaterial(princCoatSheen, &princCoatSheenExt);
        SurfaceClosure ifCleanC = BuildClosureFromMaterial(ifaceMat);
        SurfaceClosure layMatteC = BuildClosureFromMaterial(
            layeredRoughMatte, nullptr,
            ClosureBuildParams{1.0f, -1.0f, -1.0f, 0.0f, 0.5f, 0u, mixTable, mixExtTable, 6u});
        SurfaceClosure layGlassC = BuildClosureFromMaterial(
            layeredOverGlass, nullptr,
            ClosureBuildParams{1.0f, -1.0f, -1.0f, 0.0f, 0.5f, 0u, mixTable, mixExtTable, 6u});

        GpuMaterial unlitHdr = MakeMatteMaterial(Vec3f(3.5f, 1.5f, 0.25f));
        unlitHdr.flags |= kMatFlagUnlit;
        SurfaceClosure unlitC = BuildClosureFromMaterial(unlitHdr);
        TEST_ASSERT(ClosureHasFlag(unlitC, kClosureFlagUnlit) &&
                        NearVecRel(unlitC.emission, Vec3f(3.5f, 1.5f, 0.25f), 1e-6f) &&
                        NearVecRel(unlitC.aovAlbedo, Vec3f(1.0f, 1.0f, 0.25f), 1e-6f),
                    "Unlit closure must store unclamped albedo in emission and clamped aovAlbedo");

        TEST_ASSERT(ClosureFindGlassLobe(matC) == 0xFFu && !ClosureHasDielectricTransmission(matC),
                    "Matte must not report glass lobe");
        TEST_ASSERT(ClosureFindGlassLobe(trMatC) == 0xFFu &&
                        !ClosureHasDielectricTransmission(trMatC),
                    "Translucent must not report dielectric glass lobe");
        TEST_ASSERT(
            ClosureFindGlassLobe(glSmoothC) == 0u && ClosureHasDielectricTransmission(glSmoothC) &&
                ClosureFindGlassLobe(glRoughC) == 0u &&
                ClosureHasDielectricTransmission(glRoughC) && ClosureFindGlassLobe(glThinC) == 0u &&
                ClosureHasDielectricTransmission(glThinC),
            "Glass closures must report glass lobe index 0");
        TEST_ASSERT(
            ClosureFindGlassLobe(uberC) < uberC.lobeCount &&
                ClosureHasDielectricTransmission(uberC) &&
                static_cast<ClosureLobeKind>(uberC.lobes[ClosureFindGlassLobe(uberC)].kind) ==
                    ClosureLobeKind::kMicrofacetGlass,
            "Principled Uber with transmission must locate its glass lobe");
        TEST_ASSERT(ClosureFindGlassLobe(prDielC) == 0xFFu &&
                        !ClosureHasDielectricTransmission(prDielC),
                    "Opaque principled must not report glass lobe");

        TEST_ASSERT(!ClosureIsAnisotropic(matC) && !ClosureIsAnisotropic(prDielC) &&
                        !ClosureIsAnisotropic(mirSmoothC) && !ClosureIsAnisotropic(metSmoothC) &&
                        ClosureIsAnisotropic(metRoughC) && ClosureIsAnisotropic(glRoughC) &&
                        ClosureIsAnisotropic(mirRoughC) && ClosureIsAnisotropic(prCoatAnisoC) &&
                        ClosureIsAnisotropic(hairC0),
                    "ClosureIsAnisotropic classification mismatch");

        TEST_ASSERT(ClosureNeeVisMask(matC) == kVisDiffuse &&
                        ClosureNeeVisMask(trMatC) == (kVisDiffuse | kVisTransmission) &&
                        ClosureNeeVisMask(trGlC) == (kVisDiffuse | kVisGlossy | kVisTransmission) &&
                        ClosureNeeVisMask(metRoughC) == kVisGlossy &&
                        ClosureNeeVisMask(metPC) == kVisGlossy &&
                        ClosureNeeVisMask(prDielC) == (kVisDiffuse | kVisGlossy) &&
                        ClosureNeeVisMask(uberC) == (kVisDiffuse | kVisGlossy | kVisTransmission) &&
                        ClosureNeeVisMask(glRoughC) == (kVisGlossy | kVisTransmission) &&
                        ClosureNeeVisMask(mirRoughC) == kVisGlossy &&
                        ClosureNeeVisMask(sssC) == (kVisGlossy | kVisSss) &&
                        ClosureNeeVisMask(hairC0) == (kVisGlossy | kVisTransmission) &&
                        ClosureNeeVisMask(layMatteC) == (kVisGlossy | kVisDiffuse) &&
                        ClosureNeeVisMask(layGlassC) == (kVisGlossy | kVisTransmission),
                    "ClosureNeeVisMask mismatch across material categories");

        TEST_ASSERT(
            ClassifyClosureNeeLpeSymbol(matC, woD, wiFarOff, hostCtx) == kLpeReflectDiffuse &&
                ClassifyClosureNeeLpeSymbol(trMatC, woD, wiFarOff, hostCtx) == kLpeReflectDiffuse &&
                ClassifyClosureNeeLpeSymbol(trMatC, woD, wiTrans, hostCtx) == kLpeTransmitDiffuse &&
                ClassifyClosureNeeLpeSymbol(trGlC, woD, wiTrans, hostCtx) == kLpeTransmitDiffuse &&
                ClassifyClosureNeeLpeSymbol(spC, woD, wiSpecPeak, hostCtx) == kLpeReflectGlossy &&
                ClassifyClosureNeeLpeSymbol(spC, woD, wiFarOff, hostCtx) == kLpeReflectDiffuse &&
                ClassifyClosureNeeLpeSymbol(metRoughC, woD, wiFarOff, hostCtx) ==
                    kLpeReflectGlossy &&
                ClassifyClosureNeeLpeSymbol(glRoughC, woD, wiFarOff, hostCtx) ==
                    kLpeReflectGlossy &&
                ClassifyClosureNeeLpeSymbol(glRoughC, woD, wiTrans, hostCtx) ==
                    kLpeTransmitGlossy &&
                ClassifyClosureNeeLpeSymbol(sssC, woD, wiFarOff, hostCtx) == kLpeReflectGlossy &&
                ClassifyClosureNeeLpeSymbol(hairC0, woD, wiFarOff, hostCtx) == kLpeReflectGlossy &&
                ClassifyClosureNeeLpeSymbol(hairC0, woD, wiTrans, hostCtx) == kLpeTransmitGlossy,
            "ClassifyClosureNeeLpeSymbol mismatch");

        ClosureSample csMir = SampleClosure(mirSmoothC, woD, Vec2f(0.5f, 0.5f), 0.5f, hostCtx);
        ClosureSample csMetS = SampleClosure(metSmoothC, woD, Vec2f(0.5f, 0.5f), 0.5f, hostCtx);
        ClosureSample csGlSRefl = SampleClosure(glSmoothC, woD, Vec2f(0.5f, 0.5f), 0.01f, hostCtx);
        ClosureSample csGlSTrans = SampleClosure(glSmoothC, woD, Vec2f(0.5f, 0.5f), 0.90f, hostCtx);
        ClosureSample csGlR = SampleClosure(glRoughC, woD, Vec2f(0.5f, 0.5f), 0.5f, hostCtx);
        ClosureSample csIf = SampleClosure(ifCleanC, woD, Vec2f(0.5f, 0.5f), 0.5f, hostCtx);
        TEST_ASSERT(ClosureIsSmsSpecularLobe(mirSmoothC, csMir) &&
                        !ClosureIsSmsSpecularLobe(metSmoothC, csMetS) &&
                        ClosureIsSmsSpecularLobe(glSmoothC, csGlSRefl) &&
                        ClosureIsSmsSpecularLobe(glSmoothC, csGlSTrans) &&
                        !ClosureIsSmsSpecularLobe(glRoughC, csGlR) &&
                        !ClosureIsSmsSpecularLobe(ifCleanC, csIf) &&
                        !ClosureIsSmsSpecularLobe(plC, cs),
                    "ClosureIsSmsSpecularLobe must match only smooth kMirror and kDeltaGlass");

        GuidingCell gCell{};
        gCell.sampleCount = 64u;
        gCell.totalWeight = 10.0f;
        gCell.dir0 = Vec3f(0.0f, 1.0f, 0.0f);
        gCell.kappa0 = 6.0f;
        gCell.dir1 = Vec3f(0.2f, 0.9798f, 0.0f);
        gCell.kappa1 = 4.0f;
        Normal3f gNs(0.0f, 1.0f, 0.0f);
        GpuMaterial holdoutM = MakeMatteMaterial(Vec3f(0.5f));
        holdoutM.flags |= kMatFlagHoldout;
        GpuMaterial scM = MakeMatteMaterial(Vec3f(0.5f));
        scM.flags |= kMatFlagShadowCatcher;
        GpuMaterial sharpPlM = MakePlasticMaterial(Vec3f(0.8f), Vec3f(1.0f), 0.05f);
        TEST_ASSERT(
            NearRel(ComputeClosureGuidingAlpha(gCell, gNs, matC), 0.5f, 1e-5f) &&
                NearRel(ComputeClosureGuidingAlpha(gCell, gNs, trMatC), 0.5f, 1e-5f) &&
                ComputeClosureGuidingAlpha(gCell, gNs, BuildClosureFromMaterial(sharpPlM)) ==
                    0.0f &&
                ComputeClosureGuidingAlpha(gCell, gNs, plC) > 0.25f &&
                ComputeClosureGuidingAlpha(gCell, gNs, glRoughC) > 0.25f &&
                ComputeClosureGuidingAlpha(gCell, gNs, mirSmoothC) == 0.0f &&
                ComputeClosureGuidingAlpha(gCell, gNs, metSmoothC) == 0.0f &&
                ComputeClosureGuidingAlpha(gCell, gNs, glSmoothC) == 0.0f &&
                ComputeClosureGuidingAlpha(gCell, gNs, ifCleanC) == 0.0f &&
                ComputeClosureGuidingAlpha(gCell, gNs, unlitC) == 0.0f &&
                ComputeClosureGuidingAlpha(gCell, gNs, BuildClosureFromMaterial(holdoutM)) ==
                    0.0f &&
                ComputeClosureGuidingAlpha(gCell, gNs, BuildClosureFromMaterial(scM)) == 0.0f,
            "ComputeClosureGuidingAlpha mismatch");
        GuidingCell gDownCell = gCell;
        gDownCell.dir0 = Vec3f(0.0f, -1.0f, 0.0f);
        gDownCell.dir1 = Vec3f(0.0f, -1.0f, 0.0f);
        TEST_ASSERT(ComputeClosureGuidingAlpha(gDownCell, gNs, matC) == 0.0f &&
                        NearRel(ComputeClosureGuidingAlpha(gDownCell, gNs, trMatC), 0.5f, 1e-5f),
                    "ComputeClosureGuidingAlpha back-hemisphere lobe handling mismatch");
    }

    std::printf(
        "[PASS] TestSurfaceClosureParityOracle (lobe=%zuB closure=%zuB evalCases=30 mcCases=21)\n",
        sizeof(ClosureLobe), sizeof(SurfaceClosure));
    return true;
}

bool TestSurfaceClosureSpectralOracle() {
    HostClosureFixture fx;

    int32_t albedoSpdId =
        fx.AddTabulatedCurve({make_float2(380.0f, 0.15f), make_float2(500.0f, 0.55f),
                              make_float2(600.0f, 0.88f), make_float2(720.0f, 0.72f)});
    int32_t metalEtaSpdId =
        fx.AddTabulatedCurve({make_float2(380.0f, 1.45f), make_float2(500.0f, 0.85f),
                              make_float2(600.0f, 0.25f), make_float2(720.0f, 0.16f)});
    int32_t metalKSpdId =
        fx.AddTabulatedCurve({make_float2(380.0f, 1.90f), make_float2(500.0f, 2.15f),
                              make_float2(600.0f, 3.10f), make_float2(720.0f, 4.10f)});
    int32_t sellmeierSpdId = fx.AddSellmeierCurve(1.73759695f, 0.013188707f, 0.313747346f,
                                                  0.0623068142f, 1.89878101f, 155.23629f);

    GpuMaterialSpectral spAlb{albedoSpdId, -1, -1, -1};
    GpuMaterialSpectral spMetal{-1, metalEtaSpdId, metalKSpdId, -1};
    GpuMaterialSpectral spSellGlass{albedoSpdId, -1, -1, sellmeierSpdId};

    uint32_t idMatteSpd =
        fx.AddMat(MakeMatteMaterial(Vec3f(0.6f, 0.3f, 0.2f), 0.55f), nullptr, &spAlb);

    GpuMaterial transG =
        MakeTranslucentMaterial(Vec3f(0.35f, 0.40f, 0.25f), Vec3f(0.35f, 0.25f, 0.30f));
    transG.specular = Vec3f(0.85f);
    transG.roughness = 0.25f;
    transG.roughnessV = 0.35f;
    uint32_t idTransG = fx.AddMat(transG, nullptr, &spAlb);

    GpuMaterial mirRough = MakeMirrorMaterial(Vec3f(0.92f, 0.88f, 0.82f));
    mirRough.roughness = 0.25f;
    mirRough.roughnessV = 0.25f;
    uint32_t idMirRough = fx.AddMat(mirRough);

    uint32_t idMirSmooth = fx.AddMat(MakeMirrorMaterial(Vec3f(0.95f, 0.90f, 0.85f)));

    GpuMaterial metSpdR =
        MakeMetalMaterial(Vec3f(0.25f, 0.70f, 1.30f), Vec3f(3.50f, 2.40f, 1.90f), 0.30f, 0.45f);
    metSpdR.iridescence = 0.65f;
    metSpdR.iridescenceIor = 1.42f;
    metSpdR.iridescenceThicknessNm = 390.0f;
    uint32_t idMetSpdR = fx.AddMat(metSpdR, nullptr, &spMetal);

    GpuMaterial metSpdS = metSpdR;
    metSpdS.roughness = 0.0f;
    metSpdS.roughnessV = 0.0f;
    uint32_t idMetSpdS = fx.AddMat(metSpdS, nullptr, &spMetal);

    GpuMaterial glassCauchyR =
        MakeGlassMaterial(Vec3f(0.95f), Vec3f(0.90f, 0.94f, 0.92f), 1.55f, 0.35f);
    glassCauchyR.dispersionAbbe = 25.0f;
    uint32_t idGlassCauchyR = fx.AddMat(glassCauchyR, nullptr, &spAlb);

    GpuMaterial glassSellR =
        MakeGlassMaterial(Vec3f(0.96f), Vec3f(0.92f, 0.95f, 0.90f), 1.78f, 0.30f);
    glassSellR.iridescence = 0.50f;
    glassSellR.iridescenceIor = 1.38f;
    glassSellR.iridescenceThicknessNm = 340.0f;
    uint32_t idGlassSellR = fx.AddMat(glassSellR, nullptr, &spSellGlass);

    GpuMaterial glassCauchyS =
        MakeGlassMaterial(Vec3f(0.98f), Vec3f(0.92f, 0.96f, 0.94f), 1.55f, 0.0f);
    glassCauchyS.dispersionAbbe = 28.0f;
    uint32_t idGlassCauchyS = fx.AddMat(glassCauchyS, nullptr, &spAlb);

    GpuMaterial glassIridS = glassCauchyS;
    glassIridS.iridescence = 0.70f;
    glassIridS.iridescenceIor = 1.36f;
    glassIridS.iridescenceThicknessNm = 410.0f;
    uint32_t idGlassIridS = fx.AddMat(glassIridS, nullptr, &spAlb);

    GpuMaterial glassThinR = MakeGlassMaterial(Vec3f(0.95f), Vec3f(0.90f), 1.50f, 0.40f);
    glassThinR.flags |= kMatFlagThinWalled;
    glassThinR.iridescence = 0.60f;
    glassThinR.iridescenceIor = 1.35f;
    glassThinR.iridescenceThicknessNm = 370.0f;
    uint32_t idGlassThinR = fx.AddMat(glassThinR, nullptr, &spAlb);

    GpuMaterial plasticIrid =
        MakePlasticMaterial(Vec3f(0.55f, 0.25f, 0.18f), Vec3f(0.88f), 0.28f, 1.50f);
    plasticIrid.iridescence = 0.60f;
    plasticIrid.iridescenceIor = 1.35f;
    plasticIrid.iridescenceThicknessNm = 350.0f;
    uint32_t idPlasticIrid = fx.AddMat(plasticIrid, nullptr, &spAlb);

    uint32_t idSubstrate = fx.AddMat(
        MakeSubstrateMaterial(Vec3f(0.55f, 0.30f, 0.20f), Vec3f(0.25f, 0.20f, 0.18f), 0.35f),
        nullptr, &spAlb);

    GpuMaterial princUber = MakePrincipledMaterial(Vec3f(0.65f, 0.30f, 0.22f), 0.20f, 0.35f, 1.52f);
    princUber.category = static_cast<uint32_t>(MaterialCategory::kSpecial);
    princUber.specular = Vec3f(0.90f, 0.85f, 0.80f);
    princUber.specularFactor = 0.90f;
    princUber.sheenColor = Vec3f(0.70f, 0.55f, 0.45f);
    princUber.sheenRoughness = 0.40f;
    princUber.clearcoat = 0.75f;
    princUber.clearcoatRoughness = 0.18f;
    princUber.iridescence = 0.50f;
    princUber.iridescenceIor = 1.36f;
    princUber.iridescenceThicknessNm = 380.0f;
    GpuMaterialExt princUberExt{};
    InitDefaultMaterialExt(&princUberExt);
    princUberExt.coatColor = Vec3f(0.85f, 0.92f, 0.78f);
    princUberExt.coatIor = 1.60f;
    princUberExt.coatAnisotropy = 0.35f;
    princUberExt.coatDarkening = 0.75f;
    princUberExt.transmissionWeight = 0.30f;
    princUberExt.subsurfaceWeight = 0.25f;
    princUberExt.diffuseTransmissionWeight = 0.20f;
    princUberExt.diffuseTransmissionColor = Vec3f(0.50f, 0.75f, 0.40f);
    uint32_t idPrincUber = fx.AddMat(princUber, &princUberExt, &spAlb);

    GpuMaterial hairMat = MakeHairMaterial(0.40f, 0.55f, 0.28f, 0.32f, 1.55f);
    GpuMaterialExt hairExt{};
    InitDefaultMaterialExt(&hairExt);
    hairExt.hairCuticleAngle = 3.0f;
    hairExt.hairMedullaWeight = 0.20f;
    hairExt.hairDualScatter = 0.35f;
    uint32_t idHair = fx.AddMat(hairMat, &hairExt);

    GpuMaterial layOverMet =
        MakeLayeredMaterial(idMetSpdR, 1.50f, 0.22f, 0.08f, Vec3f(0.15f, 0.05f, 0.10f));
    layOverMet.iridescence = 0.45f;
    layOverMet.iridescenceIor = 1.35f;
    layOverMet.iridescenceThicknessNm = 360.0f;
    uint32_t idLayMet = fx.AddMat(layOverMet);

    uint32_t idGlassSpdR = fx.AddMat(
        MakeGlassMaterial(Vec3f(0.95f), Vec3f(0.90f, 0.94f, 0.92f), 1.62f, 0.30f), nullptr, &spAlb);
    GpuMaterial layOverGlass = MakeLayeredMaterial(idGlassSpdR, 1.48f, 0.20f, 0.05f);
    uint32_t idLayGlass = fx.AddMat(layOverGlass);
    GpuMaterial layOverDispGlass = MakeLayeredMaterial(idGlassCauchyR, 1.48f, 0.20f, 0.05f);
    uint32_t idLayDispGlass = fx.AddMat(layOverDispGlass);

    uint32_t idSss = fx.AddMat(
        MakeSubsurfaceMaterial(Vec3f(0.80f, 0.45f, 0.35f), Vec3f(0.06f, 0.03f, 0.02f), 1.35f),
        nullptr, &spAlb);
    uint32_t idIface = fx.AddMat(MakeInterfaceMaterial(15u));

    DeviceSceneView scene = fx.MakeSceneView();

    SampledWavelengths swFull = SampleHeroWavelengths(0.31f);
    SampledWavelengths swTerm = ReconstructHeroWavelengths(-swFull.lambda[0]);
    const SampledWavelengths swList[2] = {swFull, swTerm};

    Vec3f woF = Normalize(Vec3f(0.48f, 0.18f, 0.8586f));
    Vec3f woB = Normalize(Vec3f(0.25f, -0.10f, -0.9631f));
    Vec3f wiR = Normalize(Vec3f(-0.36f, 0.32f, 0.8764f));
    Vec3f wiT = Normalize(Vec3f(-0.30f, -0.12f, -0.9464f));
    const Vec3f woCases[2] = {woF, woB};
    const Vec3f wiCases[2] = {wiR, wiT};

    const uint32_t evalIds[] = {idMatteSpd,     idTransG,     idMirRough,   idMetSpdR,
                                idGlassCauchyR, idGlassSellR, idGlassThinR, idPlasticIrid,
                                idSubstrate,    idPrincUber,  idHair,       idLayMet,
                                idLayGlass,     idSss,        idIface};

    for (const SampledWavelengths& sw : swList) {
        float encLam = sw.secondaryTerminated ? -sw.lambda[0] : sw.lambda[0];
        uint32_t layerSeed = 0x55AA33CCu;
        ClosureSpectralContext sctx = MakeClosureSpectralContext(
            scene, kAirMediumEntry, kAirMediumEntry, layerSeed, TransportMode::kRadiance);

        for (uint32_t matId : evalIds) {
            const GpuMaterial& mat = fx.mats[matId];
            const GpuMaterialExt* extPtr = fx.ExtPtr(matId);
            SurfaceClosure c = fx.BuildClosure(matId, 0.25f);

            for (const Vec3f& wo : woCases) {
                for (const Vec3f& wi : wiCases) {
                    ClosureSpectralEvalResult ce = EvalClosureSpectral4(c, wo, wi, sw, sctx);
                    ClosureSpectralEvalResult ceStd =
                        EvalClosureStandardSpectral4(c, wo, wi, sw, sctx);
                    if (c.tier == ClosureTier::kStandard) {
                        TEST_ASSERT(ClosureSpectralEvalExactEqual(ceStd, ce),
                                    "EvalClosureStandardSpectral4 must match EvalClosureSpectral4 "
                                    "on kStandard");
                    } else {
                        TEST_ASSERT(ClosureSpectralEvalIsZero(ceStd),
                                    "EvalClosureStandardSpectral4 must return zero on kSpecial");
                    }
                    float refPdf = 0.0f;
                    float4 refF4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (static_cast<MaterialType>(mat.type) == MaterialType::kLayered) {
                        refF4 = EvalLayeredBsdfSpectral4(scene, mat, matId, wo, wi, sw, layerSeed,
                                                         &refPdf, kAirSpectralMediumIds);
                    } else {
                        refF4 = EvalMaterialBsdfSpectral4<BsdfCategoryMode::kDynamic>(
                            scene, mat, matId, wo, wi, encLam, layerSeed, -1.0f, -1.0f,
                            kAirSpectralMediumIds, wo.z > 0.0f, &refPdf, extPtr, 0.25f);
                    }
                    if (!NearF4Rel(ce.f4, refF4, 2e-4f) || !NearRel(ce.pdfFwd, refPdf, 2e-4f)) {
                        std::fprintf(stderr,
                                     "FAIL [SpectralEval matId=%u type=%u term=%d]: got "
                                     "f4=(%.5f,%.5f,%.5f,%.5f) pdf=%.5f vs ref "
                                     "f4=(%.5f,%.5f,%.5f,%.5f) pdf=%.5f\n",
                                     matId, mat.type, sw.secondaryTerminated ? 1 : 0, ce.f4.x,
                                     ce.f4.y, ce.f4.z, ce.f4.w, ce.pdfFwd, refF4.x, refF4.y,
                                     refF4.z, refF4.w, refPdf);
                        return false;
                    }
                    if (sw.secondaryTerminated) {
                        TEST_ASSERT(ce.f4.y == 0.0f && ce.f4.z == 0.0f && ce.f4.w == 0.0f,
                                    "Secondary lanes must be zero when secondaryTerminated");
                    }
                }
                for (uint32_t s = 0u; s < 4u; ++s) {
                    Vec2f u = SobolSample2D(s, 0u, 303u + matId);
                    float uc = SobolSample1D(s, 2u, 303u + matId);
                    ClosureSpectralSample cs = SampleClosureSpectral4(c, wo, u, uc, sw, sctx);
                    ClosureSpectralSample csStd =
                        SampleClosureStandardSpectral4(c, wo, u, uc, sw, sctx);
                    if (c.tier == ClosureTier::kStandard) {
                        TEST_ASSERT(ClosureSpectralSampleExactEqual(csStd, cs),
                                    "SampleClosureStandardSpectral4 must match "
                                    "SampleClosureSpectral4 on kStandard");
                    } else {
                        TEST_ASSERT(ClosureSpectralSampleIsEmpty(csStd),
                                    "SampleClosureStandardSpectral4 must return empty on kSpecial");
                    }
                    if (matId == idSss && wo.z > 0.0f) {
                        TEST_ASSERT(cs.sample.valid && cs.w4.x > 0.0f,
                                    "Spectral kSubsurface SampleClosureSpectral4 must succeed");
                    }
                }
            }
        }
    }

    {
        float encLam = swFull.lambda[0];
        uint32_t layerSeed = 0xCAFEBABEu;
        ClosureSpectralContext sctx = MakeClosureSpectralContext(
            scene, kAirMediumEntry, kAirMediumEntry, layerSeed, TransportMode::kRadiance);

        auto checkDeltaSample = [&](const char* label, uint32_t matId, const Vec3f& wo,
                                    float uChoice, bool expectTermSec) -> bool {
            const GpuMaterial& mat = fx.mats[matId];
            const GpuMaterialExt* extPtr = fx.ExtPtr(matId);
            bool isDisp = IsMaterialDispersive(mat, scene.materialSpectral,
                                               scene.materialSpectralCount, matId);
            float heroEtaMat = EvalDielectricEtaAtLambda(
                mat, scene.spectralCurves, scene.spectralCurveCount, scene.spdSamples,
                scene.materialSpectral, scene.materialSpectralCount, matId, swFull.lambda[0]);
            bool thinW = (mat.flags & kMatFlagThinWalled) != 0u;
            bool ent = (wo.z > 0.0f);
            float etaI0 = (static_cast<MaterialType>(mat.type) == MaterialType::kGlass)
                              ? (thinW ? 1.0f : (ent ? 1.0f : heroEtaMat))
                              : -1.0f;
            float etaT0 = (static_cast<MaterialType>(mat.type) == MaterialType::kGlass)
                              ? (thinW ? heroEtaMat : (ent ? heroEtaMat : 1.0f))
                              : -1.0f;

            SurfaceClosure c = fx.BuildClosure(matId, 0.0f, etaI0, etaT0);

            ClosureSpectralSample cs =
                SampleClosureSpectral4(c, wo, Vec2f(0.35f, 0.65f), uChoice, swFull, sctx);
            ClosureSpectralSample csStd =
                SampleClosureStandardSpectral4(c, wo, Vec2f(0.35f, 0.65f), uChoice, swFull, sctx);
            TEST_ASSERT(ClosureSpectralSampleExactEqual(csStd, cs),
                        "SampleClosureStandardSpectral4 delta sample must match "
                        "SampleClosureSpectral4");
            TEST_ASSERT(cs.sample.valid, "SampleClosureSpectral4 delta sample must be valid");
            TEST_ASSERT(cs.terminateSecondary == expectTermSec,
                        "SampleClosureSpectral4 terminateSecondary mismatch");

            BSDFSample refBs =
                (static_cast<MaterialType>(mat.type) == MaterialType::kGlass ||
                 static_cast<MaterialType>(mat.type) == MaterialType::kMirror)
                    ? SampleGlassMirrorBSDF(mat, wo, Vec2f(0.35f, 0.65f), uChoice, etaI0, etaT0,
                                            kDielectricELutHost, kDielectricEAvgHost)
                    : SampleBSDF(mat, wo, Vec2f(0.35f, 0.65f), uChoice, extPtr, kDielectricELutHost,
                                 kDielectricEAvgHost, kSheenLtcLutHost);
            bool refTerm = false;
            float4 refW4 = EvalSampledBsdfWeight4<BsdfCategoryMode::kDynamic>(
                scene, mat, matId, wo, refBs, kAirSpectralMediumIds, ent, isDisp, etaI0, etaT0,
                encLam, layerSeed, &refTerm, extPtr);
            if (!NearF4Rel(cs.w4, refW4, 2e-4f) || cs.terminateSecondary != refTerm) {
                std::fprintf(stderr,
                             "FAIL [SpectralSample %s]: got w4=(%.5f,%.5f,%.5f,%.5f) term=%d vs "
                             "ref w4=(%.5f,%.5f,%.5f,%.5f) term=%d\n",
                             label, cs.w4.x, cs.w4.y, cs.w4.z, cs.w4.w,
                             cs.terminateSecondary ? 1 : 0, refW4.x, refW4.y, refW4.z, refW4.w,
                             refTerm ? 1 : 0);
                return false;
            }
            if (expectTermSec) {
                TEST_ASSERT(cs.w4.x > 0.0f && cs.w4.y == 0.0f && cs.w4.z == 0.0f && cs.w4.w == 0.0f,
                            "Dispersive refraction must zero secondary lanes and keep hero > 0");
            }
            return true;
        };

        if (!checkDeltaSample("smooth-mirror", idMirSmooth, woF, 0.50f, false)) return false;
        if (!checkDeltaSample("smooth-metal-spd-irid", idMetSpdS, woF, 0.50f, false)) return false;
        if (!checkDeltaSample("smooth-cauchy-glass-refl", idGlassCauchyS, woF, 0.01f, false))
            return false;
        if (!checkDeltaSample("smooth-cauchy-glass-trans", idGlassCauchyS, woF, 0.90f, true))
            return false;
        if (!checkDeltaSample("smooth-irid-cauchy-glass-refl", idGlassIridS, woF, 0.01f, false))
            return false;
        if (!checkDeltaSample("smooth-irid-cauchy-glass-trans", idGlassIridS, woF, 0.95f, true))
            return false;
        if (!checkDeltaSample("interface", idIface, woF, 0.50f, false)) return false;

        {
            SurfaceClosure cSell = fx.BuildClosure(idGlassSellR);
            bool sawTrans = false;
            bool sawRefl = false;
            for (uint32_t s = 0u; s < 64u; ++s) {
                Vec2f u = SobolSample2D(s, 0u, 909u);
                float uc = SobolSample1D(s, 2u, 909u);
                ClosureSpectralSample cs = SampleClosureSpectral4(cSell, woF, u, uc, swFull, sctx);
                ClosureSpectralSample csStd =
                    SampleClosureStandardSpectral4(cSell, woF, u, uc, swFull, sctx);
                TEST_ASSERT(ClosureSpectralSampleExactEqual(csStd, cs),
                            "SampleClosureStandardSpectral4 must match SampleClosureSpectral4 "
                            "on rough Sellmeier glass");
                if (!cs.sample.valid) continue;
                if (cs.sample.isTransmission) {
                    sawTrans = true;
                    TEST_ASSERT(cs.terminateSecondary && cs.w4.x > 0.0f && cs.w4.y == 0.0f &&
                                    cs.w4.z == 0.0f && cs.w4.w == 0.0f,
                                "Rough Sellmeier dispersive glass transmission must terminate "
                                "secondary lanes");
                } else {
                    sawRefl = true;
                    TEST_ASSERT(!cs.terminateSecondary && cs.w4.y > 0.0f && cs.w4.z > 0.0f &&
                                    cs.w4.w > 0.0f,
                                "Rough Sellmeier glass reflection must keep all 4 lanes active");
                }
            }
            TEST_ASSERT(sawTrans && sawRefl,
                        "Rough Sellmeier glass must sample both reflection and transmission");
        }

        {
            SurfaceClosure cLayDisp = fx.BuildClosure(idLayDispGlass);
            ClosureSpectralEvalResult ce = EvalClosureSpectral4(cLayDisp, woF, wiR, swFull, sctx);
            float refPdf = 0.0f;
            float4 refF4 =
                EvalLayeredBsdfSpectral4(scene, fx.mats[idLayDispGlass], idLayDispGlass, woF, wiR,
                                         swFull, layerSeed, &refPdf, kAirSpectralMediumIds);
            TEST_ASSERT(NearRel(ce.f4.x, refF4.x, 2e-4f) && NearRel(ce.pdfFwd, refPdf, 2e-4f) &&
                            ce.f4.y > 0.0f && ce.f4.y < 3.0f * ce.f4.x && ce.f4.z > 0.0f &&
                            ce.f4.z < 3.0f * ce.f4.x && ce.f4.w > 0.0f && ce.f4.w < 3.0f * ce.f4.x,
                        "Layered dispersive glass must match hero lane and keep coat-matched "
                        "secondary lanes");
        }

        {
            SurfaceClosure cLay = fx.BuildClosure(idLayMet);
            ClosureSpectralSample cs =
                SampleClosureSpectral4(cLay, woF, Vec2f(0.42f, 0.73f), 0.65f, swFull, sctx);
            SpectralLayeredSample refLs = SampleLayeredBsdfSpectral4(
                scene, fx.mats[idLayMet], idLayMet, woF, Vec2f(0.42f, 0.73f), 0.65f, encLam,
                layerSeed, kAirSpectralMediumIds);
            TEST_ASSERT(cs.sample.valid == refLs.bs.valid &&
                            NearVecRel(cs.sample.wiLocal, refLs.bs.wiLocal, 1e-4f) &&
                            NearRel(cs.sample.pdfFwd, refLs.bs.pdf, 1e-4f) &&
                            NearF4Rel(cs.w4, refLs.w4, 2e-4f),
                        "Spectral kLayered SampleClosureSpectral4 must match "
                        "SampleLayeredBsdfSpectral4");
        }

        {
            ClosureSpectralContext sctxImp = MakeClosureSpectralContext(
                scene, kAirMediumEntry, kAirMediumEntry, layerSeed, TransportMode::kImportance);
            SurfaceClosure cDisp = fx.BuildClosure(idGlassCauchyR);
            ClosureSpectralEvalResult rRad = EvalClosureSpectral4(cDisp, woF, wiT, swFull, sctx);
            ClosureSpectralEvalResult rImp = EvalClosureSpectral4(cDisp, woF, wiT, swFull, sctxImp);
            float e0 = CauchyIOR(glassCauchyR.eta, glassCauchyR.dispersionAbbe, swFull.lambda[0]);
            float e1 = CauchyIOR(glassCauchyR.eta, glassCauchyR.dispersionAbbe, swFull.lambda[1]);
            float e2 = CauchyIOR(glassCauchyR.eta, glassCauchyR.dispersionAbbe, swFull.lambda[2]);
            float e3 = CauchyIOR(glassCauchyR.eta, glassCauchyR.dispersionAbbe, swFull.lambda[3]);
            float4 expected = make_float4(rRad.f4.x * e0 * e0, rRad.f4.y * e1 * e1,
                                          rRad.f4.z * e2 * e2, rRad.f4.w * e3 * e3);
            TEST_ASSERT(rRad.f4.x > 1e-5f && NearF4Rel(rImp.f4, expected, 2e-4f),
                        "Spectral dispersive thick glass kImportance must scale per-lane by "
                        "eta(lambda_k)^2");
        }
    }

    std::printf(
        "[PASS] TestSurfaceClosureSpectralOracle (evalMats=15 deltaCases=7 layered+disp)\n");
    return true;
}

bool TestWaveA5ClosureRoughnessPartitionHost() {
    constexpr float kGlossyThreshold = 0.30f;

    HostClosureFixture fx;
    int32_t albSpdId =
        fx.AddTabulatedCurve({make_float2(380.0f, 0.18f), make_float2(500.0f, 0.52f),
                              make_float2(600.0f, 0.85f), make_float2(720.0f, 0.68f)});
    GpuMaterialSpectral spAlb{albSpdId, -1, -1, -1};

    uint32_t idPlastic16 = fx.AddMat(
        MakePlasticMaterial(Vec3f(0.60f, 0.25f, 0.15f), Vec3f(0.90f, 0.85f, 0.80f), 0.16f, 1.50f),
        nullptr, &spAlb);
    uint32_t idPlastic50 = fx.AddMat(
        MakePlasticMaterial(Vec3f(0.60f, 0.25f, 0.15f), Vec3f(0.90f, 0.85f, 0.80f), 0.50f, 1.50f),
        nullptr, &spAlb);
    uint32_t idSubstrate16 = fx.AddMat(
        MakeSubstrateMaterial(Vec3f(0.55f, 0.30f, 0.20f), Vec3f(0.25f, 0.22f, 0.18f), 0.16f),
        nullptr, &spAlb);
    uint32_t idPrincMixed = fx.AddMat(
        MakePrincipledMaterial(Vec3f(0.65f, 0.30f, 0.22f), 0.0f, 0.16f, 1.50f), nullptr, &spAlb);

    GpuMaterial princCoat = MakePrincipledMaterial(Vec3f(0.65f, 0.25f, 0.20f), 0.15f, 0.65f, 1.50f);
    princCoat.specular = Vec3f(0.90f, 0.85f, 0.80f);
    princCoat.specularFactor = 0.85f;
    princCoat.sheenColor = Vec3f(0.75f, 0.55f, 0.45f);
    princCoat.sheenRoughness = 0.45f;
    princCoat.clearcoat = 0.85f;
    princCoat.clearcoatRoughness = 0.08f;
    princCoat.iridescence = 0.60f;
    princCoat.iridescenceIor = 1.38f;
    princCoat.iridescenceThicknessNm = 380.0f;
    GpuMaterialExt princCoatExt{};
    InitDefaultMaterialExt(&princCoatExt);
    princCoatExt.coatColor = Vec3f(0.85f, 0.90f, 0.78f);
    princCoatExt.coatIor = 1.60f;
    princCoatExt.coatDarkening = 0.70f;
    princCoatExt.specularTintFactor = 0.60f;
    uint32_t idPrincCoat = fx.AddMat(princCoat, &princCoatExt, &spAlb);

    GpuMaterial princNoCoat = princCoat;
    princNoCoat.clearcoat = 0.0f;
    GpuMaterialExt princNoCoatExt = princCoatExt;
    princNoCoatExt.coatDarkening = 0.0f;
    uint32_t idPrincNoCoat = fx.AddMat(princNoCoat, &princNoCoatExt, &spAlb);

    GpuMaterial princPartTrans =
        MakePrincipledMaterial(Vec3f(0.50f, 0.65f, 0.55f), 0.0f, 0.15f, 1.50f);
    princPartTrans.category = static_cast<uint32_t>(MaterialCategory::kSpecial);
    GpuMaterialExt princPartTransExt{};
    InitDefaultMaterialExt(&princPartTransExt);
    princPartTransExt.transmissionWeight = 0.45f;
    uint32_t idPrincPartTrans = fx.AddMat(princPartTrans, &princPartTransExt, &spAlb);

    GpuMaterial princDiffTrans =
        MakePrincipledMaterial(Vec3f(0.55f, 0.45f, 0.35f), 0.0f, 0.16f, 1.50f);
    princDiffTrans.category = static_cast<uint32_t>(MaterialCategory::kSpecial);
    GpuMaterialExt princDiffTransExt{};
    InitDefaultMaterialExt(&princDiffTransExt);
    princDiffTransExt.diffuseTransmissionWeight = 0.35f;
    princDiffTransExt.diffuseTransmissionColor = Vec3f(0.45f, 0.70f, 0.35f);
    uint32_t idPrincDiffTrans = fx.AddMat(princDiffTrans, &princDiffTransExt, &spAlb);

    GpuMaterial trans16 =
        MakeTranslucentMaterial(Vec3f(0.35f, 0.40f, 0.25f), Vec3f(0.40f, 0.25f, 0.30f));
    trans16.specular = Vec3f(0.85f);
    trans16.roughness = 0.16f;
    trans16.roughnessV = 0.16f;
    trans16.eta = 1.45f;
    uint32_t idTrans16 = fx.AddMat(trans16, nullptr, &spAlb);

    uint32_t idPrincMetallic14 =
        fx.AddMat(MakePrincipledMaterial(Vec3f(0.88f, 0.70f, 0.35f), 1.0f, 0.14f, 1.50f));

    GpuMaterial princDeltaGlass =
        MakePrincipledMaterial(Vec3f(0.92f, 0.96f, 0.94f), 0.0f, 0.001f, 1.52f);
    princDeltaGlass.category = static_cast<uint32_t>(MaterialCategory::kSpecial);
    GpuMaterialExt princDeltaGlassExt{};
    InitDefaultMaterialExt(&princDeltaGlassExt);
    princDeltaGlassExt.transmissionWeight = 1.0f;
    uint32_t idPrincDeltaGlass = fx.AddMat(princDeltaGlass, &princDeltaGlassExt);

    uint32_t idMetalAniso = fx.AddMat(
        MakeMetalMaterial(Vec3f(0.20f, 0.92f, 1.10f), Vec3f(3.91f, 2.45f, 2.14f), 0.02f, 0.80f));

    uint32_t idMatte = fx.AddMat(MakeMatteMaterial(Vec3f(0.75f, 0.35f, 0.20f), 0.30f));

    GpuMaterial unlitMat = MakeMatteMaterial(Vec3f(2.0f, 1.5f, 1.0f), 0.25f);
    unlitMat.flags |= kMatFlagUnlit;
    uint32_t idUnlit = fx.AddMat(unlitMat);

    GpuMaterial holdoutMat = MakeMatteMaterial(Vec3f(0.5f), 0.25f);
    holdoutMat.flags |= kMatFlagHoldout;
    uint32_t idHoldout = fx.AddMat(holdoutMat);

    uint32_t idIface = fx.AddMat(MakeInterfaceMaterial(10u));

    uint32_t idBlackDiffPlastic =
        fx.AddMat(MakePlasticMaterial(Vec3f(0.0f), Vec3f(0.95f), 0.16f, 1.50f));

    uint32_t idSss = fx.AddMat(
        MakeSubsurfaceMaterial(Vec3f(0.80f, 0.45f, 0.35f), Vec3f(0.06f, 0.03f, 0.02f), 1.35f));

    DeviceSceneView scene = fx.MakeSceneView();
    ClosureEvalContext hostCtx = fx.MakeHostCtx();
    ClosureSpectralContext sctx = MakeClosureSpectralContext(
        scene, kAirMediumEntry, kAirMediumEntry, 0x12345678u, TransportMode::kRadiance);
    SampledWavelengths swFull = SampleHeroWavelengths(0.37f);
    SampledWavelengths swTerm = ReconstructHeroWavelengths(-swFull.lambda[0]);
    const SampledWavelengths swCases[2] = {swFull, swTerm};

    const Vec3f woF = Normalize(Vec3f(0.45f, 0.15f, 0.8803f));
    const Vec3f woB = Normalize(Vec3f(0.28f, -0.12f, -0.9525f));
    const Vec3f wiRefl = Normalize(Vec3f(-0.38f, 0.25f, 0.8906f));
    const Vec3f wiSpecPeak = Vec3f(-woF.x, -woF.y, woF.z);
    const Vec3f wiTrans = Normalize(Vec3f(-0.28f, -0.10f, -0.9548f));
    const Vec3f wiList[3] = {wiRefl, wiSpecPeak, wiTrans};

    const uint32_t splitIds[] = {idPlastic16,      idSubstrate16,    idPrincMixed, idPrincCoat,
                                 idPrincPartTrans, idPrincDiffTrans, idTrans16};
    for (uint32_t matId : splitIds) {
        SurfaceClosure c = fx.BuildClosure(matId);
        const Vec3f woCases[2] = {woF, woB};
        for (int woIdx = 0; woIdx < 2; ++woIdx) {
            if (woIdx == 1 && matId != idPrincPartTrans) continue;
            const Vec3f& wo = woCases[woIdx];
            ClosureRoughnessSplit split = PartitionClosureByRoughness(c, wo, kGlossyThreshold);
            TEST_ASSERT((split.roughMask & split.sharpMask) == 0u,
                        "PartitionClosureByRoughness masks must be disjoint");

            SurfaceClosure cRough = c;
            FilterClosureLobesInPlace(&cRough, split.roughMask);
            SurfaceClosure cSharp = c;
            FilterClosureLobesInPlace(&cSharp, split.sharpMask);

            for (const Vec3f& wi : wiList) {
                ClosureEvalResult evAll = EvalClosureStandardFwd(c, wo, wi, hostCtx);
                ClosureEvalResult evRough =
                    EvalClosureStandardIdxMaskFwd(c, wo, wi, hostCtx, split.roughMask);
                ClosureEvalResult evSharp =
                    EvalClosureStandardIdxMaskFwd(c, wo, wi, hostCtx, split.sharpMask);
                TEST_ASSERT(NearVecRel(evRough.f + evSharp.f, evAll.f, 1e-5f),
                            "RGB roughMask + sharpMask eval must sum to full closure eval");

                ClosureEvalResult evRoughComp = EvalClosureStandardFwd(cRough, wo, wi, hostCtx);
                ClosureEvalResult evSharpComp = EvalClosureStandardFwd(cSharp, wo, wi, hostCtx);
                TEST_ASSERT(NearVecRel(evRoughComp.f, evRough.f, 1e-6f) &&
                                NearRel(evRoughComp.pdfFwd, evRough.pdfFwd, 1e-6f),
                            "Filtered rough closure eval must match IdxMaskFwd");
                TEST_ASSERT(NearVecRel(evSharpComp.f, evSharp.f, 1e-6f) &&
                                NearRel(evSharpComp.pdfFwd, evSharp.pdfFwd, 1e-6f),
                            "Filtered sharp closure eval must match IdxMaskFwd");

                for (const SampledWavelengths& sw : swCases) {
                    ClosureSpectralEvalResult sAll =
                        EvalClosureStandardSpectral4Fwd(c, wo, wi, sw, sctx);
                    ClosureSpectralEvalResult sRough = EvalClosureStandardSpectral4IdxMaskFwd(
                        c, wo, wi, sw, sctx, split.roughMask);
                    ClosureSpectralEvalResult sSharp = EvalClosureStandardSpectral4IdxMaskFwd(
                        c, wo, wi, sw, sctx, split.sharpMask);
                    float4 sSum = make_float4(sRough.f4.x + sSharp.f4.x, sRough.f4.y + sSharp.f4.y,
                                              sRough.f4.z + sSharp.f4.z, sRough.f4.w + sSharp.f4.w);
                    TEST_ASSERT(NearF4Rel(sSum, sAll.f4, 1e-5f),
                                "Spectral4 roughMask + sharpMask eval must sum to full eval");

                    ClosureSpectralEvalResult sRoughComp =
                        EvalClosureStandardSpectral4Fwd(cRough, wo, wi, sw, sctx);
                    ClosureSpectralEvalResult sSharpComp =
                        EvalClosureStandardSpectral4Fwd(cSharp, wo, wi, sw, sctx);
                    TEST_ASSERT(NearF4Rel(sRoughComp.f4, sRough.f4, 1e-6f) &&
                                    NearRel(sRoughComp.pdfFwd, sRough.pdfFwd, 1e-6f),
                                "Filtered rough closure Spectral4 eval must match IdxMaskFwd");
                    TEST_ASSERT(NearF4Rel(sSharpComp.f4, sSharp.f4, 1e-6f) &&
                                    NearRel(sSharpComp.pdfFwd, sSharp.pdfFwd, 1e-6f),
                                "Filtered sharp closure Spectral4 eval must match IdxMaskFwd");
                }
            }

            if (split.sharpMask != 0u) {
                uint32_t testedRgb = 0u;
                uint32_t testedSpec = 0u;
                for (uint32_t s = 0u; s < 64u; ++s) {
                    Vec2f u = SobolSample2D(s, 0u, 4242u);
                    float uc = SobolSample1D(s, 2u, 4242u);
                    ClosureSample cs = SampleClosureStandardFwd(cSharp, wo, u, uc, hostCtx);
                    if (cs.valid && !cs.isDelta) {
                        ++testedRgb;
                        ClosureEvalResult evMask = EvalClosureStandardIdxMaskFwd(
                            c, wo, cs.wiLocal, hostCtx, split.sharpMask);
                        TEST_ASSERT(NearRel(cs.pdfFwd, evMask.pdfFwd, 1e-5f) &&
                                        NearVecRel(cs.f, evMask.f, 1e-5f),
                                    "SampleClosureStandardFwd on compacted sharp closure must "
                                    "match EvalClosureStandardIdxMaskFwd pdfFwd and f");
                    }

                    ClosureSpectralSample ss =
                        SampleClosureStandardSpectral4Fwd(cSharp, wo, u, uc, swFull, sctx);
                    if (ss.sample.valid && !ss.sample.isDelta && ss.sample.pdfFwd > 1e-6f) {
                        ++testedSpec;
                        ClosureSpectralEvalResult evSpecMask =
                            EvalClosureStandardSpectral4IdxMaskFwd(c, wo, ss.sample.wiLocal, swFull,
                                                                   sctx, split.sharpMask);
                        float cosFac = fabsf(ss.sample.wiLocal.z) / fmaxf(1e-7f, evSpecMask.pdfFwd);
                        float4 expectedW4 =
                            make_float4(evSpecMask.f4.x * cosFac, evSpecMask.f4.y * cosFac,
                                        evSpecMask.f4.z * cosFac, evSpecMask.f4.w * cosFac);
                        TEST_ASSERT(NearRel(ss.sample.pdfFwd, evSpecMask.pdfFwd, 1e-5f) &&
                                        NearF4Rel(ss.w4, expectedW4, 1e-5f),
                                    "SampleClosureStandardSpectral4Fwd on compacted sharp closure "
                                    "must match EvalClosureStandardSpectral4IdxMaskFwd");
                    }
                }
                if (split.hasNonDeltaSharp) {
                    TEST_ASSERT(testedRgb > 0u && testedSpec > 0u,
                                "Expected valid non-delta sharp sample in RGB and Spectral4");
                }
            }
        }
    }

    {
        SurfaceClosure cCoat = fx.BuildClosure(idPrincCoat);
        ClosureRoughnessSplit splitCoat = PartitionClosureByRoughness(cCoat, woF, kGlossyThreshold);
        TEST_ASSERT(splitCoat.roughMask != 0u && splitCoat.sharpMask != 0u,
                    "Principled coat+sheen must split into rough base+sheen and sharp coat");
        SurfaceClosure cRoughCoat = cCoat;
        FilterClosureLobesInPlace(&cRoughCoat, splitCoat.roughMask);

        SurfaceClosure cNoCoat = fx.BuildClosure(idPrincNoCoat);
        ClosureRoughnessSplit splitNoCoat =
            PartitionClosureByRoughness(cNoCoat, woF, kGlossyThreshold);
        SurfaceClosure cRoughNoCoat = cNoCoat;
        FilterClosureLobesInPlace(&cRoughNoCoat, splitNoCoat.roughMask);

        ClosureEvalResult evWithCoat = EvalClosureStandardFwd(cRoughCoat, woF, wiRefl, hostCtx);
        ClosureEvalResult evNoCoat = EvalClosureStandardFwd(cRoughNoCoat, woF, wiRefl, hostCtx);
        ClosureEvalResult evMasked =
            EvalClosureStandardIdxMaskFwd(cCoat, woF, wiRefl, hostCtx, splitCoat.roughMask);
        TEST_ASSERT(NearVecRel(evWithCoat.f, evMasked.f, 1e-6f) &&
                        Luminance(evWithCoat.f) < Luminance(evNoCoat.f),
                    "Compacted rough closure must preserve clearcoat attenuation");
    }

    {
        SurfaceClosure cMatte = fx.BuildClosure(idMatte);
        SurfaceClosure cEmpty{};
        SurfaceClosure cSss = fx.BuildClosure(idSss);
        Vec3f woGrazing(0.999999f, 0.0f, 1e-7f);

        TEST_ASSERT(
            ClosureEvalIsZero(EvalClosureStandardIdxMaskFwd(cMatte, woF, wiRefl, hostCtx, 0u)) &&
                ClosureEvalIsZero(
                    EvalClosureStandardIdxMaskFwd(cEmpty, woF, wiRefl, hostCtx, 0xFFu)) &&
                ClosureEvalIsZero(
                    EvalClosureStandardIdxMaskFwd(cSss, woF, wiRefl, hostCtx, 0xFFu)) &&
                ClosureEvalIsZero(
                    EvalClosureStandardIdxMaskFwd(cMatte, woGrazing, wiRefl, hostCtx, 0xFFu)) &&
                ClosureEvalIsZero(
                    EvalClosureStandardIdxMaskFwd(cMatte, woF, woGrazing, hostCtx, 0xFFu)),
            "EvalClosureStandardIdxMaskFwd must return zero for empty/mask0/kSpecial/grazing");

        TEST_ASSERT(ClosureSpectralEvalIsZero(EvalClosureStandardSpectral4IdxMaskFwd(
                        cMatte, woF, wiRefl, swFull, sctx, 0u)) &&
                        ClosureSpectralEvalIsZero(EvalClosureStandardSpectral4IdxMaskFwd(
                            cEmpty, woF, wiRefl, swFull, sctx, 0xFFu)) &&
                        ClosureSpectralEvalIsZero(EvalClosureStandardSpectral4IdxMaskFwd(
                            cSss, woF, wiRefl, swFull, sctx, 0xFFu)) &&
                        ClosureSpectralEvalIsZero(EvalClosureStandardSpectral4IdxMaskFwd(
                            cMatte, woGrazing, wiRefl, swFull, sctx, 0xFFu)) &&
                        ClosureSpectralEvalIsZero(EvalClosureStandardSpectral4IdxMaskFwd(
                            cMatte, woF, woGrazing, swFull, sctx, 0xFFu)),
                    "EvalClosureStandardSpectral4IdxMaskFwd must return zero for "
                    "empty/mask0/kSpecial/grazing");

        ClosureRoughnessSplit matteSplit =
            PartitionClosureByRoughness(cMatte, woF, kGlossyThreshold);
        TEST_ASSERT(matteSplit.roughMask != 0u && matteSplit.sharpMask == 0u,
                    "Matte closure must partition into roughMask only");
        ClosureEvalResult mKeep =
            EvalClosureStandardIdxMaskFwd(cMatte, woF, wiRefl, hostCtx, matteSplit.roughMask);
        ClosureEvalResult mCompl = EvalClosureStandardIdxMaskFwd(
            cMatte, woF, wiRefl, hostCtx, static_cast<uint8_t>(~matteSplit.roughMask));
        ClosureEvalResult mAll = EvalClosureStandardFwd(cMatte, woF, wiRefl, hostCtx);
        TEST_ASSERT(ClosureEvalExactEqual(mKeep, mAll) && ClosureEvalIsZero(mCompl),
                    "Single-lobe closure must evaluate identically under roughMask and zero under "
                    "complement");
    }

    {
        Vec3f woNormal = Normalize(Vec3f(sqrtf(fmaxf(0.0f, 1.0f - 0.95f * 0.95f)), 0.0f, 0.95f));
        Vec3f woGrazing = Normalize(Vec3f(sqrtf(fmaxf(0.0f, 1.0f - 0.25f * 0.25f)), 0.0f, 0.25f));

        SurfaceClosure cPl16 = fx.BuildClosure(idPlastic16);
        ClosureRoughnessSplit spNorm =
            PartitionClosureByRoughness(cPl16, woNormal, kGlossyThreshold);
        ClosureRoughnessSplit spGraz =
            PartitionClosureByRoughness(cPl16, woGrazing, kGlossyThreshold);
        TEST_ASSERT(spNorm.roughMask != 0u && spNorm.sharpMask != 0u && spNorm.hasNonDeltaRough &&
                        spNorm.hasNonDeltaSharp && std::isfinite(spNorm.pSharp) &&
                        spNorm.pSharp > 0.0f && spNorm.pSharp < 1.0f &&
                        std::isfinite(spGraz.pSharp) && spGraz.pSharp > 0.0f &&
                        spGraz.pSharp < 1.0f && spGraz.pSharp > spNorm.pSharp,
                    "kPlastic(r=0.16) must split rough+sharp and raise pSharp at grazing cosO");

        SurfaceClosure cCoat = fx.BuildClosure(idPrincCoat);
        ClosureRoughnessSplit spCoatNorm =
            PartitionClosureByRoughness(cCoat, woNormal, kGlossyThreshold);
        ClosureRoughnessSplit spCoatGraz =
            PartitionClosureByRoughness(cCoat, woGrazing, kGlossyThreshold);
        TEST_ASSERT(spCoatNorm.roughMask != 0u && spCoatNorm.sharpMask != 0u &&
                        spCoatNorm.hasNonDeltaRough && spCoatNorm.hasNonDeltaSharp &&
                        spCoatGraz.pSharp > spCoatNorm.pSharp,
                    "Mixed diffuse+clearcoat must split and raise pSharp at grazing cosO");

        SurfaceClosure cPl50 = fx.BuildClosure(idPlastic50);
        ClosureRoughnessSplit spPl50 =
            PartitionClosureByRoughness(cPl50, woNormal, kGlossyThreshold);
        TEST_ASSERT(spPl50.sharpMask == 0u && spPl50.roughMask != 0u && spPl50.pSharp == 0.0f &&
                        spPl50.hasNonDeltaRough && !spPl50.hasNonDeltaSharp,
                    "kPlastic(r=0.50) at 0.30 threshold must classify as pure rough");

        SurfaceClosure cPrMet = fx.BuildClosure(idPrincMetallic14);
        ClosureRoughnessSplit spPrMet =
            PartitionClosureByRoughness(cPrMet, woNormal, kGlossyThreshold);
        TEST_ASSERT(spPrMet.roughMask == 0u && spPrMet.sharpMask != 0u && spPrMet.pSharp == 1.0f &&
                        !spPrMet.hasNonDeltaRough && spPrMet.hasNonDeltaSharp,
                    "kPrincipled(metallic=1, r=0.14) must classify as pure non-delta sharp");

        SurfaceClosure cPrGlass = fx.BuildClosure(idPrincDeltaGlass);
        ClosureRoughnessSplit spPrGlass =
            PartitionClosureByRoughness(cPrGlass, woNormal, kGlossyThreshold);
        TEST_ASSERT(spPrGlass.roughMask == 0u && spPrGlass.sharpMask != 0u &&
                        spPrGlass.pSharp == 1.0f && !spPrGlass.hasNonDeltaRough &&
                        !spPrGlass.hasNonDeltaSharp,
                    "kPrincipled(transmission=1, r=0.001) must classify as pure delta sharp");

        SurfaceClosure cPrPartTrans = fx.BuildClosure(idPrincPartTrans);
        ClosureRoughnessSplit spPrTransExit =
            PartitionClosureByRoughness(cPrPartTrans, woB, kGlossyThreshold);
        TEST_ASSERT(spPrTransExit.roughMask == 0u && spPrTransExit.sharpMask != 0u &&
                        spPrTransExit.pSharp == 1.0f && !spPrTransExit.hasNonDeltaRough &&
                        spPrTransExit.hasNonDeltaSharp,
                    "Exiting kPrincipled(transmission=0.45) must classify as pure sharp");

        SurfaceClosure cAniso = fx.BuildClosure(idMetalAniso);
        ClosureRoughnessSplit spAniso =
            PartitionClosureByRoughness(cAniso, woNormal, kGlossyThreshold);
        TEST_ASSERT(spAniso.roughMask == 0u && spAniso.sharpMask != 0u && spAniso.pSharp == 1.0f &&
                        !spAniso.hasNonDeltaRough && spAniso.hasNonDeltaSharp,
                    "Anisotropic brushed metal (0.02, 0.80) must classify as sharp at 0.30");

        SurfaceClosure cBlackDiff = fx.BuildClosure(idBlackDiffPlastic);
        ClosureRoughnessSplit spBlackDiff =
            PartitionClosureByRoughness(cBlackDiff, woNormal, kGlossyThreshold);
        TEST_ASSERT(spBlackDiff.roughMask != 0u && spBlackDiff.sharpMask != 0u &&
                        std::isfinite(spBlackDiff.pSharp) && spBlackDiff.pSharp > 0.0f &&
                        spBlackDiff.pSharp < 1.0f,
                    "Black-albedo plastic diffuse lobe must classify safely with interior pSharp");

        SurfaceClosure cMatte = fx.BuildClosure(idMatte);
        SurfaceClosure cUnlit = fx.BuildClosure(idUnlit);
        SurfaceClosure cHoldout = fx.BuildClosure(idHoldout);
        SurfaceClosure cIface = fx.BuildClosure(idIface);

        TEST_ASSERT(ClosureHasRoughReceiverLobe(cMatte, kGlossyThreshold) &&
                        ClosureHasRoughReceiverLobe(cPl16, kGlossyThreshold) &&
                        ClosureHasRoughReceiverLobe(cCoat, kGlossyThreshold) &&
                        !ClosureHasRoughReceiverLobe(cPrMet, kGlossyThreshold) &&
                        !ClosureHasRoughReceiverLobe(cPrGlass, kGlossyThreshold) &&
                        !ClosureHasRoughReceiverLobe(cAniso, kGlossyThreshold) &&
                        !ClosureHasRoughReceiverLobe(cUnlit, kGlossyThreshold) &&
                        !ClosureHasRoughReceiverLobe(cHoldout, kGlossyThreshold) &&
                        !ClosureHasRoughReceiverLobe(cIface, kGlossyThreshold),
                    "ClosureHasRoughReceiverLobe must reject pure-sharp, unlit, holdout, and "
                    "interface materials");
    }

    std::printf(
        "[PASS] TestWaveA5ClosureRoughnessPartitionHost (splitMats=7 classificationCases=9)\n");
    return true;
}

namespace {

bool ExpectRestirClass(const SurfaceClosure& c, bool expDi, bool expGi, bool expSkipSec,
                       bool expAniso, float expRough, float expMetal, const char* label) {
    RestirClosureClassification got = ClassifyClosureForRestir(c);
    if (got.eligibleDi != expDi || got.eligibleGi != expGi || got.skipAsGiSecondary != expSkipSec ||
        got.isAnisotropic != expAniso || !NearRel(got.effRoughness, expRough, 1e-4f) ||
        !NearRel(got.metallic, expMetal, 1e-4f)) {
        std::fprintf(stderr,
                     "FAIL RestirClosureClassification [%s]: got(di=%d gi=%d skipSec=%d aniso=%d "
                     "rough=%.4f metal=%.4f) exp(di=%d gi=%d skipSec=%d aniso=%d rough=%.4f "
                     "metal=%.4f)\n",
                     label, static_cast<int>(got.eligibleDi), static_cast<int>(got.eligibleGi),
                     static_cast<int>(got.skipAsGiSecondary), static_cast<int>(got.isAnisotropic),
                     got.effRoughness, got.metallic, static_cast<int>(expDi),
                     static_cast<int>(expGi), static_cast<int>(expSkipSec),
                     static_cast<int>(expAniso), expRough, expMetal);
        return false;
    }
    return true;
}

bool Uint4ExactEqual(uint4 a, uint4 b) {
    return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

bool VerifyClosureSoARawCopyCase(const SurfaceClosure& src, uint32_t srcCap, uint32_t srcSlot,
                                 uint32_t dstCap, uint32_t dstSlot) {
    const uint4 srcFill = make_uint4(0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u);
    const uint4 dstFill = make_uint4(0xA5A5A5A5u, 0x5A5A5A5Au, 0xC3C3C3C3u, 0x3C3C3C3Cu);
    std::vector<uint4> srcBuf(static_cast<size_t>(kClosureUint4Count) * srcCap, srcFill);
    std::vector<uint4> dstBuf(static_cast<size_t>(kClosureUint4Count) * dstCap, dstFill);

    StoreClosureSoARawDev(srcBuf.data(), srcCap, srcSlot, &src);
    uint4 srcH0 = LoadClosureHeader0RawDev(srcBuf.data(), srcCap, srcSlot);
    TEST_ASSERT(srcH0.x == src.flags && srcH0.y == src.sourceMatId &&
                    srcH0.z == src.dielectricPriority && srcH0.w == src.specialSubMatId,
                "LoadClosureHeader0RawDev must match SurfaceClosure header0 fields");

    CopyClosureSoASlotRawDev(srcBuf.data(), srcCap, srcSlot, dstBuf.data(), dstCap, dstSlot);
    uint4 dstH0 = LoadClosureHeader0RawDev(dstBuf.data(), dstCap, dstSlot);
    TEST_ASSERT(Uint4ExactEqual(srcH0, dstH0),
                "Copied destination header0 must match source header0");

    SurfaceClosure dst{};
    LoadClosureSoARawDev(dstBuf.data(), dstCap, dstSlot, &dst);
    TEST_ASSERT(std::memcmp(&src, &dst, offsetof(SurfaceClosure, lobes)) == 0,
                "Copied closure header bytes must match source");
    uint32_t nLobes = (src.lobeCount < kMaxClosureLobes) ? static_cast<uint32_t>(src.lobeCount)
                                                         : kMaxClosureLobes;
    if (nLobes > 0u) {
        TEST_ASSERT(std::memcmp(src.lobes, dst.lobes,
                                static_cast<size_t>(nLobes) * sizeof(ClosureLobe)) == 0,
                    "Copied closure active lobes must match source");
    }

    uint32_t copiedPlanes = kClosureHeaderUint4Count + nLobes * kClosureLobeUint4Count;
    for (uint32_t p = 0u; p < kClosureUint4Count; ++p) {
        for (uint32_t s = 0u; s < dstCap; ++s) {
            if (s == dstSlot && p < copiedPlanes) continue;
            TEST_ASSERT(
                Uint4ExactEqual(dstBuf[static_cast<size_t>(p) * dstCap + s], dstFill),
                "CopyClosureSoASlotRawDev must not clobber adjacent slots or unused planes");
        }
    }
    return true;
}

} // namespace

bool TestWaveA4RestirClosureClassificationHost() {
    HostClosureFixture fx;

    uint32_t idMatteLamb = fx.AddMat(MakeMatteMaterial(Vec3f(0.75f, 0.35f, 0.20f), 0.0f));
    uint32_t idMatteEon = fx.AddMat(MakeMatteMaterial(Vec3f(0.65f, 0.55f, 0.45f), 0.65f));

    uint32_t idPrincRough =
        fx.AddMat(MakePrincipledMaterial(Vec3f(0.60f, 0.40f, 0.30f), 0.0f, 0.35f));
    uint32_t idPrincMid =
        fx.AddMat(MakePrincipledMaterial(Vec3f(0.60f, 0.40f, 0.30f), 0.0f, 0.14f));
    uint32_t idPrincSharp =
        fx.AddMat(MakePrincipledMaterial(Vec3f(0.60f, 0.40f, 0.30f), 0.0f, 0.04f));

    GpuMaterial princStrongCoat = MakePrincipledMaterial(Vec3f(0.55f, 0.30f, 0.25f), 0.0f, 0.35f);
    princStrongCoat.clearcoat = 0.50f;
    princStrongCoat.clearcoatRoughness = 0.08f;
    uint32_t idPrincStrongCoat = fx.AddMat(princStrongCoat);

    GpuMaterial princFaintCoat = princStrongCoat;
    princFaintCoat.clearcoat = 0.05f;
    uint32_t idPrincFaintCoat = fx.AddMat(princFaintCoat);

    GpuMaterial princSheen = MakePrincipledMaterial(Vec3f(0.45f, 0.20f, 0.25f), 0.0f, 0.60f);
    princSheen.sheenColor = Vec3f(0.80f, 0.45f, 0.40f);
    princSheen.sheenRoughness = 0.50f;
    uint32_t idPrincSheen = fx.AddMat(princSheen);

    uint32_t idPrincMetMid =
        fx.AddMat(MakePrincipledMaterial(Vec3f(0.90f, 0.72f, 0.38f), 1.0f, 0.14f));
    uint32_t idPrincMetRough =
        fx.AddMat(MakePrincipledMaterial(Vec3f(0.90f, 0.72f, 0.38f), 1.0f, 0.30f));
    uint32_t idPrincAniso =
        fx.AddMat(MakePrincipledMaterial(Vec3f(0.65f, 0.65f, 0.65f), 0.0f, 0.05f, 1.50f, 0.40f));

    GpuMaterial princTransRough = MakePrincipledMaterial(Vec3f(0.85f, 0.92f, 0.90f), 0.0f, 0.35f);
    GpuMaterialExt princTransExt{};
    InitDefaultMaterialExt(&princTransExt);
    princTransExt.transmissionWeight = 0.50f;
    uint32_t idPrincTransRough = fx.AddMat(princTransRough, &princTransExt);

    GpuMaterial princTransSharp = MakePrincipledMaterial(Vec3f(0.85f, 0.92f, 0.90f), 0.0f, 0.03f);
    uint32_t idPrincTransSharp = fx.AddMat(princTransSharp, &princTransExt);

    GpuMaterial princDiffTrans = MakePrincipledMaterial(Vec3f(0.55f, 0.65f, 0.40f), 0.0f, 0.35f);
    GpuMaterialExt princDiffTransExt{};
    InitDefaultMaterialExt(&princDiffTransExt);
    princDiffTransExt.diffuseTransmissionWeight = 0.40f;
    princDiffTransExt.diffuseTransmissionColor = Vec3f(0.40f, 0.70f, 0.35f);
    uint32_t idPrincDiffTrans = fx.AddMat(princDiffTrans, &princDiffTransExt);

    uint32_t idMetalSmooth =
        fx.AddMat(MakeMetalMaterial(Vec3f(0.20f, 0.92f, 1.10f), Vec3f(3.91f, 2.45f, 2.14f), 0.0f));
    uint32_t idMetalRough =
        fx.AddMat(MakeMetalMaterial(Vec3f(0.20f, 0.92f, 1.10f), Vec3f(3.91f, 2.45f, 2.14f), 0.30f));

    uint32_t idMirrorSmooth = fx.AddMat(MakeMirrorMaterial(Vec3f(0.95f, 0.92f, 0.88f)));
    GpuMaterial mirrorRough = MakeMirrorMaterial(Vec3f(0.92f, 0.86f, 0.78f));
    mirrorRough.roughness = 0.30f;
    mirrorRough.roughnessV = 0.30f;
    uint32_t idMirrorRough = fx.AddMat(mirrorRough);

    uint32_t idPlasticRough =
        fx.AddMat(MakePlasticMaterial(Vec3f(0.60f, 0.25f, 0.15f), Vec3f(0.90f), 0.35f));
    uint32_t idPlasticSharp =
        fx.AddMat(MakePlasticMaterial(Vec3f(0.60f, 0.25f, 0.15f), Vec3f(0.90f), 0.05f));
    uint32_t idSubstrateRough =
        fx.AddMat(MakeSubstrateMaterial(Vec3f(0.55f, 0.30f, 0.20f), Vec3f(0.25f), 0.35f));
    uint32_t idSubstrateSharp =
        fx.AddMat(MakeSubstrateMaterial(Vec3f(0.55f, 0.30f, 0.20f), Vec3f(0.25f), 0.05f));

    uint32_t idGlassSmooth = fx.AddMat(MakeGlassMaterial(Vec3f(0.95f), 1.50f, 0.0f));
    uint32_t idGlassNearDelta = fx.AddMat(MakeGlassMaterial(Vec3f(0.95f), 1.50f, 0.03f));
    uint32_t idGlassRough = fx.AddMat(MakeGlassMaterial(Vec3f(0.95f), 1.50f, 0.25f));
    uint32_t idTransMatte =
        fx.AddMat(MakeTranslucentMaterial(Vec3f(0.35f, 0.40f, 0.25f), Vec3f(0.40f, 0.25f, 0.30f)));
    GpuMaterial transSharp =
        MakeTranslucentMaterial(Vec3f(0.35f, 0.40f, 0.25f), Vec3f(0.40f, 0.25f, 0.30f));
    transSharp.specular = Vec3f(0.85f);
    transSharp.roughness = 0.10f;
    transSharp.roughnessV = 0.10f;
    uint32_t idTransSharp = fx.AddMat(transSharp);

    uint32_t idInterface = fx.AddMat(MakeInterfaceMaterial(10u));
    GpuMaterial unlitMat = MakeMatteMaterial(Vec3f(2.0f, 1.5f, 1.0f), 0.25f);
    unlitMat.flags |= kMatFlagUnlit;
    uint32_t idUnlit = fx.AddMat(unlitMat);
    GpuMaterial holdoutMat = MakeMatteMaterial(Vec3f(0.5f), 0.25f);
    holdoutMat.flags |= kMatFlagHoldout;
    uint32_t idHoldout = fx.AddMat(holdoutMat);
    GpuMaterial catcherMat = MakeMatteMaterial(Vec3f(0.5f), 0.25f);
    catcherMat.flags |= kMatFlagShadowCatcher;
    uint32_t idCatcher = fx.AddMat(catcherMat);

    GpuMaterialExt mixExt{};
    InitDefaultMaterialExt(&mixExt);
    mixExt.mixMatId0 = idMatteLamb;
    mixExt.mixMatId1 = idMirrorSmooth;
    mixExt.mixAmount = 0.50f;
    uint32_t idMix = fx.AddMat(MakeMixMaterial(), &mixExt);

    uint32_t idHair = fx.AddMat(MakeHairMaterial(0.40f, 0.50f, 0.25f, 0.30f));
    uint32_t idSss = fx.AddMat(
        MakeSubsurfaceMaterial(Vec3f(0.80f, 0.45f, 0.35f), Vec3f(0.06f, 0.03f, 0.02f), 1.35f));
    uint32_t idLayered = fx.AddMat(MakeLayeredMaterial(idMatteLamb, 1.50f, 0.12f, 0.10f));

    if (!ExpectRestirClass(fx.BuildClosure(idMatteLamb), true, true, false, false, 1.0f, 0.0f,
                           "matte_lambert") ||
        !ExpectRestirClass(fx.BuildClosure(idMatteEon), true, true, false, false, 1.0f, 0.0f,
                           "matte_eon") ||
        !ExpectRestirClass(fx.BuildClosure(idPrincRough), true, true, false, false, 0.35f, 0.0f,
                           "principled_rough_035") ||
        !ExpectRestirClass(fx.BuildClosure(idPrincMid), false, true, true, false, 0.14f, 0.0f,
                           "principled_mid_014") ||
        !ExpectRestirClass(fx.BuildClosure(idPrincSharp), false, false, true, false, 0.04f, 0.0f,
                           "principled_sharp_004") ||
        !ExpectRestirClass(fx.BuildClosure(idPrincStrongCoat), false, true, true, false, 0.08f,
                           0.0f, "principled_strong_coat") ||
        !ExpectRestirClass(fx.BuildClosure(idPrincFaintCoat), true, true, false, false, 0.08f, 0.0f,
                           "principled_faint_coat") ||
        !ExpectRestirClass(fx.BuildClosure(idPrincSheen), true, true, false, false, 0.50f, 0.0f,
                           "principled_sheen") ||
        !ExpectRestirClass(fx.BuildClosure(idPrincMetMid), false, true, true, false, 0.14f, 1.0f,
                           "principled_metal_014") ||
        !ExpectRestirClass(fx.BuildClosure(idPrincMetRough), true, true, false, false, 0.30f, 1.0f,
                           "principled_metal_030") ||
        !ExpectRestirClass(fx.BuildClosure(idPrincAniso), false, true, true, true, 0.225f, 0.0f,
                           "principled_aniso") ||
        !ExpectRestirClass(fx.BuildClosure(idPrincTransRough), false, false, false, false, 1.0f,
                           0.0f, "principled_trans_rough") ||
        !ExpectRestirClass(fx.BuildClosure(idPrincTransSharp), false, false, true, false, 1.0f,
                           0.0f, "principled_trans_sharp") ||
        !ExpectRestirClass(fx.BuildClosure(idPrincDiffTrans), false, false, false, false, 1.0f,
                           0.0f, "principled_diff_trans") ||
        !ExpectRestirClass(fx.BuildClosure(idMetalSmooth), false, false, true, false, 1.0f, 1.0f,
                           "metal_smooth") ||
        !ExpectRestirClass(fx.BuildClosure(idMetalRough), true, true, false, false, 0.30f, 1.0f,
                           "metal_rough_030") ||
        !ExpectRestirClass(fx.BuildClosure(idMirrorSmooth), false, false, true, false, 1.0f, 1.0f,
                           "mirror_smooth") ||
        !ExpectRestirClass(fx.BuildClosure(idMirrorRough), true, true, false, false, 0.30f, 1.0f,
                           "mirror_rough_030") ||
        !ExpectRestirClass(fx.BuildClosure(idPlasticRough), true, true, false, false, 0.35f, 0.0f,
                           "plastic_rough") ||
        !ExpectRestirClass(fx.BuildClosure(idPlasticSharp), false, false, true, false, 0.05f, 0.0f,
                           "plastic_sharp") ||
        !ExpectRestirClass(fx.BuildClosure(idSubstrateRough), true, true, false, false, 0.35f, 0.0f,
                           "substrate_rough") ||
        !ExpectRestirClass(fx.BuildClosure(idSubstrateSharp), false, false, true, false, 0.05f,
                           0.0f, "substrate_sharp") ||
        !ExpectRestirClass(fx.BuildClosure(idGlassSmooth), false, false, true, false, 1.0f, 0.0f,
                           "glass_smooth") ||
        !ExpectRestirClass(fx.BuildClosure(idGlassNearDelta), false, false, true, false, 1.0f, 0.0f,
                           "glass_near_delta") ||
        !ExpectRestirClass(fx.BuildClosure(idGlassRough), false, false, false, false, 1.0f, 0.0f,
                           "glass_rough") ||
        !ExpectRestirClass(fx.BuildClosure(idTransMatte), false, false, false, false, 1.0f, 0.0f,
                           "translucent_matte") ||
        !ExpectRestirClass(fx.BuildClosure(idTransSharp), false, false, true, false, 1.0f, 0.0f,
                           "translucent_sharp") ||
        !ExpectRestirClass(fx.BuildClosure(idInterface), false, false, true, false, 1.0f, 0.0f,
                           "interface") ||
        !ExpectRestirClass(fx.BuildClosure(idUnlit), false, false, false, false, 1.0f, 0.0f,
                           "unlit") ||
        !ExpectRestirClass(fx.BuildClosure(idHoldout), false, false, true, false, 1.0f, 0.0f,
                           "holdout") ||
        !ExpectRestirClass(fx.BuildClosure(idCatcher), false, false, false, false, 1.0f, 0.0f,
                           "shadow_catcher") ||
        !ExpectRestirClass(fx.BuildClosure(idMix, 0.0f, -1.0f, -1.0f, 0.75f), true, true, false,
                           false, 1.0f, 0.0f, "mix_to_matte") ||
        !ExpectRestirClass(fx.BuildClosure(idMix, 0.0f, -1.0f, -1.0f, 0.25f), false, false, true,
                           false, 1.0f, 1.0f, "mix_to_mirror") ||
        !ExpectRestirClass(fx.BuildClosure(idHair), false, false, false, true, 1.0f, 0.0f,
                           "special_hair") ||
        !ExpectRestirClass(fx.BuildClosure(idSss), false, false, false, false, 1.0f, 0.0f,
                           "special_sss") ||
        !ExpectRestirClass(fx.BuildClosure(idLayered), false, false, false, false, 1.0f, 0.0f,
                           "special_layered") ||
        !ExpectRestirClass(SurfaceClosure{}, false, false, true, false, 1.0f, 0.0f,
                           "empty_zero_lobe")) {
        return false;
    }

    {
        SurfaceClosure diffSheen = fx.BuildClosure(idMatteLamb);
        ClosureLobe sheenLobe{};
        sheenLobe.kind = static_cast<uint8_t>(ClosureLobeKind::kSheenLtc);
        sheenLobe.colorA = Vec3f(0.75f, 0.40f, 0.35f);
        sheenLobe.weight = 1.0f;
        sheenLobe.sampleWeight = 0.25f;
        sheenLobe.roughnessU = 0.45f;
        sheenLobe.roughnessV = 0.45f;
        sheenLobe.flags = kLobeFlagReflection | kLobeFlagGlossy | kLobeFlagSheen;
        diffSheen.lobes[diffSheen.lobeCount++] = sheenLobe;
        diffSheen.sheenColor = sheenLobe.colorA;
        diffSheen.sheenRoughness = 0.45f;
        closure_detail::RefreshClosureFlags(&diffSheen);
        if (!ExpectRestirClass(diffSheen, true, true, false, false, 0.45f, 0.0f,
                               "diffuse_sheen_no_microfacet")) {
            return false;
        }
        diffSheen.coatWeight = 0.40f;
        if (!ExpectRestirClass(diffSheen, false, true, true, false, 0.45f, 0.0f,
                               "diffuse_sheen_strong_coat_no_microfacet")) {
            return false;
        }
    }

    {
        SurfaceClosure regMetal = fx.BuildClosure(idMetalSmooth);
        ApplyClosureRegularization(&regMetal, 0.30f);
        if (!ExpectRestirClass(regMetal, true, true, false, false, 0.30f, 1.0f,
                               "regularized_smooth_metal")) {
            return false;
        }

        SurfaceClosure regPrinc = fx.BuildClosure(idPrincSharp);
        ApplyClosureRegularization(&regPrinc, 0.28f);
        if (!ExpectRestirClass(regPrinc, true, true, false, false, 0.28f, 0.0f,
                               "regularized_sharp_principled")) {
            return false;
        }
    }

    {
        SurfaceClosure cMirrorRough = fx.BuildClosure(idMirrorRough);
        Vec3f wo = Normalize(Vec3f(0.35f, 0.10f, 0.9314f));
        Vec3f wi = Normalize(Vec3f(-0.30f, -0.05f, 0.9526f));
        ClosureEvalContext hostCtx = fx.MakeHostCtx();
        DeviceSceneView scene = fx.MakeSceneView();
        ClosureSpectralContext sctx = MakeClosureSpectralContext(
            scene, kAirMediumEntry, kAirMediumEntry, 0x12345678u, TransportMode::kRadiance);
        SampledWavelengths sw = SampleHeroWavelengths(0.41f);

        ClosureEvalResult rgbEv = EvalClosureStandardFwd(cMirrorRough, wo, wi, hostCtx);
        TEST_ASSERT(IsFinite(rgbEv.f) && rgbEv.f.x > 0.0f && rgbEv.f.y > 0.0f && rgbEv.f.z > 0.0f &&
                        std::isfinite(rgbEv.pdfFwd) && rgbEv.pdfFwd > 0.0f,
                    "Rough kMirror EvalClosureStandardFwd must return positive finite reflectance");

        ClosureSpectralEvalResult specEv =
            EvalClosureStandardSpectral4Fwd(cMirrorRough, wo, wi, sw, sctx);
        TEST_ASSERT(closure_detail::IsFiniteF4(specEv.f4) && specEv.f4.x > 0.0f &&
                        specEv.f4.y > 0.0f && specEv.f4.z > 0.0f && specEv.f4.w > 0.0f &&
                        std::isfinite(specEv.pdfFwd) && specEv.pdfFwd > 0.0f,
                    "Rough kMirror EvalClosureStandardSpectral4Fwd must return positive finite "
                    "reflectance");
    }

    {
        GpuMaterial multiLobeMat = MakePrincipledMaterial(Vec3f(0.60f, 0.35f, 0.25f), 0.0f, 0.35f);
        multiLobeMat.clearcoat = 0.50f;
        multiLobeMat.clearcoatRoughness = 0.08f;
        multiLobeMat.sheenColor = Vec3f(0.75f, 0.50f, 0.40f);
        multiLobeMat.sheenRoughness = 0.45f;
        uint32_t idMulti = fx.AddMat(multiLobeMat);
        SurfaceClosure cMulti = fx.BuildClosure(idMulti);
        TEST_ASSERT(cMulti.lobeCount == 4u, "Expected 4-lobe principled coat+sheen closure");
        if (!VerifyClosureSoARawCopyCase(SurfaceClosure{}, 5u, 2u, 7u, 4u) ||
            !VerifyClosureSoARawCopyCase(fx.BuildClosure(idMatteLamb), 6u, 5u, 4u, 1u) ||
            !VerifyClosureSoARawCopyCase(cMulti, 8u, 3u, 11u, 9u)) {
            return false;
        }

        const uint32_t cap = 4u;
        const uint4 fill = make_uint4(0xDEADBEEFu, 0xCAFEBABEu, 0x01020304u, 0x05060708u);
        std::vector<uint4> srcBuf(static_cast<size_t>(kClosureUint4Count) * cap, fill);
        std::vector<uint4> dstBuf(static_cast<size_t>(kClosureUint4Count) * cap, fill);
        StoreClosureSoARawDev(srcBuf.data(), cap, 1u, &cMulti);
        uint4& h7 = srcBuf[static_cast<size_t>(7u) * cap + 1u];
        h7.w = (h7.w & ~0xFF00u) | (static_cast<uint32_t>(250u) << 8u);
        CopyClosureSoASlotRawDev(srcBuf.data(), cap, 1u, dstBuf.data(), cap, 2u);
        TEST_ASSERT(Uint4ExactEqual(LoadClosureHeader0RawDev(dstBuf.data(), cap, 2u),
                                    LoadClosureHeader0RawDev(srcBuf.data(), cap, 1u)),
                    "Clamped CopyClosureSoASlotRawDev must copy header0 safely");
        TEST_ASSERT(Uint4ExactEqual(dstBuf[static_cast<size_t>(kClosureUint4Count - 1u) * cap + 0u],
                                    fill) &&
                        Uint4ExactEqual(
                            dstBuf[static_cast<size_t>(kClosureUint4Count - 1u) * cap + 3u], fill),
                    "Clamped CopyClosureSoASlotRawDev must not overwrite neighboring slots");
    }

    std::printf("[PASS] TestWaveA4RestirClosureClassificationHost (cases=41 roughMirrorEval=OK "
                "soaRawCopy=OK)\n");
    return true;
}

} // namespace pbrt_tests
