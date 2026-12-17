#include "test_gpu_helpers.hpp"
#include "test_harness.hpp"

#include "core/math.cuh"
#include "gpu/wavefront_integrator.hpp"
#include "scene/builtin_scenes.hpp"
#include "scene/scene_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace pbrt_tests {

using namespace pbrt;

bool TestWaveA3ClosurePathAndSidecarsGpuOracle() {
    auto sampleScalarWorld = [](const std::vector<float>& buf, uint32_t w, uint32_t h,
                                const CameraParams& cam, const Point3f& worldPt,
                                int radiusPx = 1) -> float {
        int cx = 0;
        int cy = 0;
        if (!ProjectWorldToPixel(cam, w, h, worldPt, &cx, &cy)) return -1.0f;
        double sum = 0.0;
        int cnt = 0;
        for (int dy = -radiusPx; dy <= radiusPx; ++dy) {
            int y = std::clamp(cy + dy, 0, static_cast<int>(h) - 1);
            for (int dx = -radiusPx; dx <= radiusPx; ++dx) {
                int x = std::clamp(cx + dx, 0, static_cast<int>(w) - 1);
                sum +=
                    static_cast<double>(buf[static_cast<size_t>(y) * w + static_cast<size_t>(x)]);
                ++cnt;
            }
        }
        return (cnt > 0) ? static_cast<float>(sum / static_cast<double>(cnt)) : -1.0f;
    };

    auto renderLinearOffset = [](const SceneResource& res, const CameraParams& cam, uint32_t w,
                                 uint32_t h, const RenderSettings& set, uint32_t startSpp,
                                 uint32_t spp, float* meanLumOut = nullptr) -> std::vector<float> {
        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        integ.RenderTileSamples(res, cam, set, RenderTile{0u, 0u, w, h}, startSpp, spp);
        integ.SetCompletedSampleCount(spp);
        integ.ResolveAOVs();
        std::vector<float> lin = integ.Film().linearColor.DownloadVector();
        if (!AllFiniteBuffer(lin)) return {};
        if (meanLumOut != nullptr) {
            *meanLumOut = MeanImageLuminance(lin);
        }
        return lin;
    };

    float oxColorRmse = 1.0f;
    float oxAovRmse = 1.0f;
    float specRelLum = 1.0f;
    float specRmse = 1.0f;
    {
        const uint32_t w = 64u;
        const uint32_t h = 32u;
        const uint32_t spp = 24u;
        const size_t pixels = static_cast<size_t>(w) * h;

        SceneData sc;
        GpuMaterial mFloorSc = MakeMatteMaterial(Vec3f(0.55f, 0.55f, 0.55f), 0.5f);
        mFloorSc.flags |= kMatFlagShadowCatcher;
        uint32_t idFloorSc = sc.AddMaterial(mFloorSc);

        uint32_t idMatte = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.78f, 0.22f, 0.18f), 0.85f));
        uint32_t idInterface = sc.AddMaterial(MakeInterfaceMaterial(10u));
        uint32_t idTranslucent = sc.AddMaterial(
            MakeTranslucentMaterial(Vec3f(0.32f, 0.52f, 0.24f), Vec3f(0.40f, 0.65f, 0.30f)));

        GpuMaterial mPrin = MakePrincipledMaterial(Vec3f(0.25f, 0.55f, 0.80f), 0.35f, 0.30f);
        mPrin.clearcoat = 0.50f;
        mPrin.clearcoatRoughness = 0.12f;
        mPrin.sheenColor = Vec3f(0.45f, 0.35f, 0.55f);
        mPrin.sheenRoughness = 0.40f;
        GpuMaterialExt extPrin{};
        InitDefaultMaterialExt(&extPrin);
        extPrin.transmissionWeight = 0.20f;
        extPrin.diffuseTransmissionWeight = 0.15f;
        extPrin.diffuseTransmissionColor = Vec3f(0.40f, 0.70f, 0.50f);
        uint32_t idPrincipled = sc.AddMaterial(mPrin, &extPrin);

        uint32_t idGlass =
            sc.AddMaterial(MakeGlassMaterial(Vec3f(0.95f, 0.98f, 0.95f), 1.5f, 0.0f));
        uint32_t idMirror = sc.AddMaterial(MakeMirrorMaterial(Vec3f(0.92f, 0.92f, 0.92f)));
        uint32_t idMetal = sc.AddMaterial(
            MakeMetalMaterial(Vec3f(0.18f, 0.42f, 1.37f), Vec3f(3.42f, 2.35f, 1.77f), 0.22f));

        uint32_t idHair = sc.AddMaterial(MakeHairMaterial(0.35f, 0.50f, 0.30f, 0.30f));
        uint32_t idLayBot = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.75f, 0.28f, 0.18f), 0.25f));
        uint32_t idLayered = sc.AddMaterial(MakeLayeredMaterial(idLayBot, 1.5f, 0.18f, 0.15f));
        uint32_t idSss = sc.AddMaterial(MakeSubsurfaceMaterial(
            Vec3f(0.82f, 0.46f, 0.34f), Vec3f(0.14f, 0.08f, 0.06f), 1.35f, 0.12f));

        GpuMaterialExt extMix{};
        InitDefaultMaterialExt(&extMix);
        extMix.mixAmount = 0.50f;
        extMix.mixMatId0 = idMatte;
        extMix.mixMatId1 = idMetal;
        uint32_t idMix = sc.AddMaterial(MakeMixMaterial(Vec3f(0.6f, 0.4f, 0.3f)), &extMix);

        GpuMaterial mUnlit = MakeMatteMaterial(Vec3f(0.88f, 0.22f, 0.78f), 0.5f);
        mUnlit.flags |= kMatFlagUnlit;
        uint32_t idUnlit = sc.AddMaterial(mUnlit);

        GpuMaterial mHoldout = MakeMatteMaterial(Vec3f(0.80f, 0.80f, 0.80f), 0.5f);
        mHoldout.flags |= kMatFlagHoldout;
        uint32_t idHoldout = sc.AddMaterial(mHoldout);

        AddQuadWithObjectId(sc, Point3f(-5.0f, 0.0f, 4.0f), Point3f(5.0f, 0.0f, 4.0f),
                            Point3f(5.0f, 0.0f, -4.0f), Point3f(-5.0f, 0.0f, -4.0f), idFloorSc, 1u);

        const Point3f pMatte(-2.5f, 1.45f, 0.0f);
        const Point3f pTrans(-1.5f, 1.45f, 0.0f);
        const Point3f pPrin(-0.5f, 1.45f, 0.0f);
        const Point3f pGlass(0.5f, 1.45f, 0.0f);
        const Point3f pMirror(1.5f, 1.45f, 0.0f);
        const Point3f pMetal(2.5f, 1.45f, 0.0f);

        AddSphereWithObjectId(sc, pMatte, 0.34f, idMatte, 2u, 20, 12);
        AddQuadWithObjectId(sc, Point3f(-2.92f, 1.03f, 0.50f), Point3f(-2.08f, 1.03f, 0.50f),
                            Point3f(-2.08f, 1.87f, 0.50f), Point3f(-2.92f, 1.87f, 0.50f),
                            idInterface, 3u);
        AddQuadWithObjectId(sc, Point3f(-1.84f, 1.11f, 0.0f), Point3f(-1.16f, 1.11f, 0.0f),
                            Point3f(-1.16f, 1.79f, 0.0f), Point3f(-1.84f, 1.79f, 0.0f),
                            idTranslucent, 4u);
        AddSphereWithObjectId(sc, pPrin, 0.34f, idPrincipled, 5u, 20, 12);
        AddSphereWithObjectId(sc, pGlass, 0.34f, idGlass, 6u, 20, 12);
        AddSphereWithObjectId(sc, pMirror, 0.34f, idMirror, 7u, 20, 12);
        AddSphereWithObjectId(sc, pMetal, 0.34f, idMetal, 8u, 20, 12);

        const Point3f pHair(-2.5f, 0.52f, 0.35f);
        const Point3f pLayered(-1.5f, 0.52f, 0.35f);
        const Point3f pSss(-0.5f, 0.52f, 0.35f);
        const Point3f pMix(0.5f, 0.52f, 0.35f);
        const Point3f pUnlit(1.5f, 0.52f, 0.35f);
        const Point3f pHoldout(2.5f, 0.52f, 0.35f);

        AddSphereWithObjectId(sc, pHair, 0.34f, idHair, 9u, 20, 12);
        AddSphereWithObjectId(sc, pLayered, 0.34f, idLayered, 10u, 20, 12);
        AddSphereWithObjectId(sc, pSss, 0.34f, idSss, 11u, 20, 12);
        AddSphereWithObjectId(sc, pMix, 0.34f, idMix, 12u, 20, 12);
        AddSphereWithObjectId(sc, pUnlit, 0.34f, idUnlit, 13u, 20, 12);
        AddSphereWithObjectId(sc, pHoldout, 0.34f, idHoldout, 14u, 20, 12);

        HostInfiniteLight env{};
        env.envMap.width = 4u;
        env.envMap.height = 2u;
        env.envMap.rgbaFloat.resize(4u * 2u * 4u);
        for (size_t k = 0u; k < 8u; ++k) {
            env.envMap.rgbaFloat[k * 4u + 0u] = 0.40f;
            env.envMap.rgbaFloat[k * 4u + 1u] = 0.48f;
            env.envMap.rgbaFloat[k * 4u + 2u] = 0.62f;
            env.envMap.rgbaFloat[k * 4u + 3u] = 1.0f;
        }
        sc.infiniteLights.push_back(env);

        GpuPunctualLight keyPt{};
        keyPt.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        keyPt.position = Point3f(0.0f, 3.2f, -0.8f);
        keyPt.colorIntensity = Vec3f(150.0f, 145.0f, 135.0f);
        sc.punctualLights.push_back(keyPt);

        CameraParams cam;
        cam.position = Point3f(0.0f, 1.80f, 5.20f);
        cam.lookAt = Point3f(0.0f, 0.85f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 42.0f;

        struct CombinedResult {
            std::vector<float> color;
            std::vector<float> albedo;
            std::vector<float> normal;
            std::vector<float> roughness;
            std::vector<float> metallic;
            std::vector<float> alpha;
            std::vector<float> shadowCatcher;
            bool valid = false;
        };

        auto runCombined = [&](const SceneResource& res, bool spectral) -> CombinedResult {
            CombinedResult out{};
            RenderSettings set{};
            set.maxDepth = 5;
            set.targetSpp = spp;
            set.enableSpectral = spectral;

            WavefrontIntegrator integ;
            integ.Initialize(w, h);
            integ.RenderSamples(res, cam, set, spp);
            integ.ResolveAOVs();

            out.color = integ.Film().linearColor.DownloadVector();
            out.albedo = integ.Film().linearAlbedo.DownloadVector();
            out.normal = integ.Film().linearNormal.DownloadVector();
            out.roughness = integ.Film().linearRoughness.DownloadVector();
            out.metallic = integ.Film().linearMetallic.DownloadVector();
            if (!integ.Film().passBuffers.HasAlpha() ||
                !integ.Film().passBuffers.HasShadowCatcher()) {
                return out;
            }
            out.alpha.resize(pixels);
            integ.Film().passBuffers.linearAlpha.Download(out.alpha.data(), pixels);
            out.shadowCatcher.resize(pixels * 3u);
            integ.Film().passBuffers.linearShadowCatcher.Download(out.shadowCatcher.data(),
                                                                  pixels * 3u);
            out.valid = AllFiniteBuffer(out.color) && AllFiniteBuffer(out.albedo) &&
                        AllFiniteBuffer(out.normal) && AllFiniteBuffer(out.roughness) &&
                        AllFiniteBuffer(out.metallic) && AllFiniteBuffer(out.alpha) &&
                        AllFiniteBuffer(out.shadowCatcher);
            return out;
        };

        SceneResource cwRes;
        cwRes.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        SceneResource oxRes;
        oxRes.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(oxRes.UsingOptix(),
                    "OptiX must be active for Wave A.3 combined closure parity oracle");

        CombinedResult cwRgb = runCombined(cwRes, false);
        CombinedResult oxRgb = runCombined(oxRes, false);
        CombinedResult cwSpec = runCombined(cwRes, true);
        TEST_ASSERT(cwRgb.valid && oxRgb.valid && cwSpec.valid,
                    "Combined 14-material closure renders produced non-finite values");

        Vec3f matteAlb = SampleProjectedWorldRgb(cwRgb.albedo, w, h, cam, pMatte, 1);
        Vec3f matteNrm = SampleProjectedWorldRgb(cwRgb.normal, w, h, cam, pMatte, 0);
        float matteRough = sampleScalarWorld(cwRgb.roughness, w, h, cam, pMatte, 1);
        float matteMetal = sampleScalarWorld(cwRgb.metallic, w, h, cam, pMatte, 1);
        float matteAlpha = sampleScalarWorld(cwRgb.alpha, w, h, cam, pMatte, 1);
        TEST_ASSERT(MaxComponent(Abs(matteAlb - Vec3f(0.78f, 0.22f, 0.18f))) < 0.05f &&
                        matteRough > 0.75f && matteMetal < 0.05f && matteAlpha > 0.99f &&
                        Length(matteNrm) > 0.90f && Length(matteNrm) < 1.10f,
                    "kMatte behind kInterface primary AOV pass-through mismatch");

        float metalVal = sampleScalarWorld(cwRgb.metallic, w, h, cam, pMetal, 1);
        float metalRough = sampleScalarWorld(cwRgb.roughness, w, h, cam, pMetal, 1);
        float prinMetal = sampleScalarWorld(cwRgb.metallic, w, h, cam, pPrin, 1);
        float prinRough = sampleScalarWorld(cwRgb.roughness, w, h, cam, pPrin, 1);
        float glassRough = sampleScalarWorld(cwRgb.roughness, w, h, cam, pGlass, 1);
        float mirrorRough = sampleScalarWorld(cwRgb.roughness, w, h, cam, pMirror, 1);
        TEST_ASSERT(metalVal > 0.95f && fabsf(metalRough - 0.22f) < 0.06f,
                    "kMetal primary metallic/roughness AOV mismatch");
        TEST_ASSERT(fabsf(prinMetal - 0.35f) < 0.06f && fabsf(prinRough - 0.30f) < 0.06f,
                    "kPrincipled uber primary metallic/roughness AOV mismatch");
        TEST_ASSERT(glassRough < 0.05f && mirrorRough < 0.05f,
                    "kGlass / kMirror primary roughness AOV must be near 0");

        Vec3f unlitRgb = SampleProjectedWorldRgb(cwRgb.color, w, h, cam, pUnlit, 0);
        float unlitAlpha = sampleScalarWorld(cwRgb.alpha, w, h, cam, pUnlit, 0);
        Vec3f holdRgb = SampleProjectedWorldRgb(cwRgb.color, w, h, cam, pHoldout, 0);
        float holdAlpha = sampleScalarWorld(cwRgb.alpha, w, h, cam, pHoldout, 0);
        TEST_ASSERT(MaxComponent(Abs(unlitRgb - Vec3f(0.88f, 0.22f, 0.78f))) < 1e-3f &&
                        unlitAlpha > 0.99f,
                    "kMatFlagUnlit beauty/alpha mismatch");
        TEST_ASSERT(MaxComponent(Abs(holdRgb)) < 1e-5f && holdAlpha < 1e-5f,
                    "kMatFlagHoldout must have exact zero beauty and alpha");

        Vec3f unlitSpecRgb = SampleProjectedWorldRgb(cwSpec.color, w, h, cam, pUnlit, 1);
        Vec3f holdSpecRgb = SampleProjectedWorldRgb(cwSpec.color, w, h, cam, pHoldout, 0);
        float holdSpecAlpha = sampleScalarWorld(cwSpec.alpha, w, h, cam, pHoldout, 0);
        if (MaxComponent(Abs(unlitSpecRgb - Vec3f(0.88f, 0.22f, 0.78f))) >= 0.08f ||
            MaxComponent(Abs(holdSpecRgb)) >= 1e-5f || holdSpecAlpha >= 1e-5f) {
            std::printf("  [DIAG 1-spec] unlitSpec=(%.4f,%.4f,%.4f) holdSpec=(%.5f,%.5f,%.5f) "
                        "holdA=%.5f\n",
                        unlitSpecRgb.x, unlitSpecRgb.y, unlitSpecRgb.z, holdSpecRgb.x,
                        holdSpecRgb.y, holdSpecRgb.z, holdSpecAlpha);
        }
        TEST_ASSERT(MaxComponent(Abs(unlitSpecRgb - Vec3f(0.88f, 0.22f, 0.78f))) < 0.08f &&
                        MaxComponent(Abs(holdSpecRgb)) < 1e-5f && holdSpecAlpha < 1e-5f,
                    "Spectral kMatFlagUnlit / kMatFlagHoldout mismatch");

        const Point3f pFloorUnocc(-1.8f, 0.0f, 1.8f);
        const Point3f pFloorShadow(0.60f, 0.0f, 0.58f);
        Vec3f scUnocc = SampleProjectedWorldRgb(cwRgb.shadowCatcher, w, h, cam, pFloorUnocc, 1);
        float aUnocc = sampleScalarWorld(cwRgb.alpha, w, h, cam, pFloorUnocc, 1);
        Vec3f scShad = SampleProjectedWorldRgb(cwRgb.shadowCatcher, w, h, cam, pFloorShadow, 0);
        float aShad = sampleScalarWorld(cwRgb.alpha, w, h, cam, pFloorShadow, 0);
        if (Luminance(scUnocc) <= 0.90f || aUnocc >= 0.10f || Luminance(scShad) >= 0.60f ||
            aShad <= 0.35f) {
            std::printf("  [DIAG 1-sc] scUnocc=%.4f aUnocc=%.4f scShad=%.4f aShad=%.4f\n",
                        Luminance(scUnocc), aUnocc, Luminance(scShad), aShad);
        }
        TEST_ASSERT(Luminance(scUnocc) > 0.90f && aUnocc < 0.10f && Luminance(scShad) < 0.60f &&
                        aShad > 0.35f,
                    "kMatFlagShadowCatcher floor unoccluded/shadowed ratio or alpha mismatch");

        float lTrans = Luminance(SampleProjectedWorldRgb(cwRgb.color, w, h, cam, pTrans, 1));
        float lHair = Luminance(SampleProjectedWorldRgb(cwRgb.color, w, h, cam, pHair, 1));
        float lLay = Luminance(SampleProjectedWorldRgb(cwRgb.color, w, h, cam, pLayered, 1));
        float lSss = Luminance(SampleProjectedWorldRgb(cwRgb.color, w, h, cam, pSss, 1));
        float lMix = Luminance(SampleProjectedWorldRgb(cwRgb.color, w, h, cam, pMix, 1));
        if (lTrans <= 0.05f || lHair <= 0.02f || lLay <= 0.05f || lSss <= 0.05f || lMix <= 0.05f) {
            std::printf("  [DIAG 1-obj] trans=%.4f hair=%.4f lay=%.4f sss=%.4f mix=%.4f\n", lTrans,
                        lHair, lLay, lSss, lMix);
        }
        TEST_ASSERT(lTrans > 0.05f && lHair > 0.02f && lLay > 0.05f && lSss > 0.05f && lMix > 0.05f,
                    "Special/mix/translucent closure objects unexpectedly dark");

        oxColorRmse = ComputeClampedRmse(cwRgb.color, oxRgb.color, 4.0f);
        oxAovRmse = std::max({ComputeImageRmse(cwRgb.albedo, oxRgb.albedo),
                              ComputeImageRmse(cwRgb.roughness, oxRgb.roughness),
                              ComputeImageRmse(cwRgb.metallic, oxRgb.metallic),
                              ComputeImageRmse(cwRgb.alpha, oxRgb.alpha)});
        if (oxColorRmse >= 0.03f || oxAovRmse >= 0.02f) {
            std::printf("  [DIAG 1-ox] colorRmse=%.5f aovRmse=%.5f\n", oxColorRmse, oxAovRmse);
        }
        TEST_ASSERT(oxColorRmse < 0.03f && oxAovRmse < 0.02f,
                    "Combined 14-material closure OptiX vs CWBVH8 parity failed");

        float lumRgb = MeanImageLuminance(cwRgb.color);
        float lumSpec = MeanImageLuminance(cwSpec.color);
        specRelLum = fabsf(lumSpec - lumRgb) / fmaxf(1e-4f, lumRgb);
        specRmse = ComputeReinhardRmse(cwRgb.color, cwSpec.color);
        if (lumRgb <= 0.10f || specRelLum >= 0.08f || specRmse >= 0.06f) {
            std::printf("  [DIAG 1-specParity] lumRgb=%.4f lumSpec=%.4f rel=%.4f rmse=%.4f\n",
                        lumRgb, lumSpec, specRelLum, specRmse);
        }
        TEST_ASSERT(lumRgb > 0.10f && specRelLum < 0.08f && specRmse < 0.06f,
                    "Combined 14-material closure RGB vs Spectral parity failed");
    }

    float lpeAllRmse = 1.0f;
    {
        const uint32_t w = 48u;
        const uint32_t h = 32u;
        const uint32_t spp = 16u;
        const size_t pixels = static_cast<size_t>(w) * h;

        SceneData sc;
        uint32_t idMatte = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.80f, 0.72f, 0.65f), 0.5f));
        uint32_t idTransDiff = sc.AddMaterial(
            MakeTranslucentMaterial(Vec3f(0.0f, 0.0f, 0.0f), Vec3f(0.85f, 0.85f, 0.85f)));
        uint32_t idGlossy = sc.AddMaterial(
            MakeMetalMaterial(Vec3f(0.25f, 0.25f, 0.25f), Vec3f(3.2f, 3.2f, 3.2f), 0.25f));
        uint32_t idGlass =
            sc.AddMaterial(MakeGlassMaterial(Vec3f(0.98f, 0.98f, 0.98f), 1.5f, 0.0f));
        uint32_t idEmit = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.0f, 0.0f, 0.0f)));

        const Point3f pRd(-1.65f, 0.80f, 0.0f);
        const Point3f pTd(-0.55f, 0.80f, 0.0f);
        const Point3f pRg(0.55f, 0.80f, 0.0f);
        const Point3f pTs(1.65f, 0.80f, 0.0f);

        AddQuad(sc, Point3f(-2.05f, 0.40f, 0.0f), Point3f(-1.25f, 0.40f, 0.0f),
                Point3f(-1.25f, 1.20f, 0.0f), Point3f(-2.05f, 1.20f, 0.0f), idMatte);
        AddQuad(sc, Point3f(-0.95f, 0.40f, 0.0f), Point3f(-0.15f, 0.40f, 0.0f),
                Point3f(-0.15f, 1.20f, 0.0f), Point3f(-0.95f, 1.20f, 0.0f), idTransDiff);
        AddQuad(sc, Point3f(0.15f, 0.40f, 0.0f), Point3f(0.95f, 0.40f, 0.0f),
                Point3f(0.95f, 1.20f, 0.0f), Point3f(0.15f, 1.20f, 0.0f), idGlossy);
        AddSphere(sc, pTs, 0.40f, idGlass, 24, 14);

        GpuPunctualLight frontPt{};
        frontPt.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        frontPt.position = Point3f(0.0f, 1.2f, 2.8f);
        frontPt.colorIntensity = Vec3f(32.0f, 32.0f, 32.0f);
        sc.punctualLights.push_back(frontPt);

        AddQuad(sc, Point3f(-1.2f, 0.0f, -1.6f), Point3f(2.4f, 0.0f, -1.6f),
                Point3f(2.4f, 1.8f, -1.6f), Point3f(-1.2f, 1.8f, -1.6f), idEmit,
                Vec3f(6.0f, 6.0f, 6.0f));

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.80f, 3.80f);
        cam.lookAt = Point3f(0.0f, 0.80f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 42.0f;

        RenderSettings lpeSet{};
        lpeSet.maxDepth = 5;
        lpeSet.targetSpp = spp;
        lpeSet.lpeExpressions = {
            {"all", "C.*L"},  {"rd", "C<RD>L"},   {"td", "C<TD>L"},
            {"rg", "C<RG>L"}, {"ts", "C<TS>.*L"},
        };

        SceneResource lpeRes;
        lpeRes.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        integ.RenderSamples(lpeRes, cam, lpeSet, spp);
        integ.ResolveAOVs();

        std::vector<float> beauty = integ.Film().linearColor.DownloadVector();
        uint32_t nLpe = integ.Film().passBuffers.lpeCount;
        TEST_ASSERT(nLpe == 5u && AllFiniteBuffer(beauty), "LPE pass count or finiteness failed");

        std::vector<float> allLpe(static_cast<size_t>(nLpe) * pixels * 3u, 0.0f);
        integ.Film().passBuffers.linearLpe.Download(allLpe.data(), allLpe.size());
        TEST_ASSERT(AllFiniteBuffer(allLpe), "LPE buffer contained non-finite values");

        std::vector<std::vector<float>> lpes(nLpe, std::vector<float>(pixels * 3u, 0.0f));
        for (uint32_t k = 0u; k < nLpe; ++k) {
            std::memcpy(lpes[k].data(), allLpe.data() + static_cast<size_t>(k) * pixels * 3u,
                        pixels * 3u * sizeof(float));
        }

        lpeAllRmse = ComputeImageRmse(lpes[0], beauty);
        TEST_ASSERT(lpeAllRmse < 1e-4f, "Closure LPE C.*L must match beauty (RMSE < 1e-4)");

        auto lpeLum = [&](uint32_t idx, const Point3f& pt) -> float {
            return Luminance(SampleProjectedWorldRgb(lpes[idx], w, h, cam, pt, 1));
        };
        TEST_ASSERT(lpeLum(1u, pRd) > 0.15f && lpeLum(2u, pRd) < 1e-4f && lpeLum(3u, pRd) < 1e-4f &&
                        lpeLum(4u, pRd) < 1e-4f,
                    "LPE C<RD>L isolation failed on matte closure");
        TEST_ASSERT(lpeLum(2u, pTd) > 0.15f && lpeLum(1u, pTd) < 1e-4f && lpeLum(3u, pTd) < 1e-4f &&
                        lpeLum(4u, pTd) < 1e-4f,
                    "LPE C<TD>L isolation failed on kTranslucent closure");
        TEST_ASSERT(lpeLum(3u, pRg) > 0.15f && lpeLum(1u, pRg) < 1e-4f && lpeLum(2u, pRg) < 1e-4f &&
                        lpeLum(4u, pRg) < 1e-4f,
                    "LPE C<RG>L isolation failed on glossy metal closure");
        TEST_ASSERT(lpeLum(4u, pTs) > 0.30f && lpeLum(1u, pTs) < 1e-4f && lpeLum(2u, pTs) < 1e-4f &&
                        lpeLum(3u, pTs) < 1e-4f,
                    "LPE C<TS>.*L isolation failed on glass closure");
    }

    float regVarUnreg = 0.0f;
    float regVarReg = 0.0f;
    {
        const uint32_t w = 48u;
        const uint32_t h = 48u;

        SceneData cornellSc = CreateBuiltinScene(BuiltinSceneId::kCornell);
        SceneResource cornellRes;
        cornellRes.Build(cornellSc, 0u, "", RayTraceBackend::kCWBVH8);
        RenderSettings setD0{};
        setD0.maxDepth = 5;
        setD0.maxDiffuseDepth = 0;
        std::vector<float> imgD0 =
            RenderResourceLinear(cornellRes, cornellSc.ActiveCamera(), setD0, w, h, 24u);
        RenderSettings setD4 = setD0;
        setD4.maxDiffuseDepth = 4;
        std::vector<float> imgD4 =
            RenderResourceLinear(cornellRes, cornellSc.ActiveCamera(), setD4, w, h, 24u);
        TEST_ASSERT(!imgD0.empty() && !imgD4.empty(), "maxDiffuseDepth closure render non-finite");
        float d0Lum = RoiMeanLuminance(imgD0, w, 6u, 12u, 42u, 42u);
        float d4Lum = RoiMeanLuminance(imgD4, w, 6u, 12u, 42u, 42u);
        TEST_ASSERT(d0Lum > 0.05f && d4Lum > d0Lum * 1.25f,
                    "maxDiffuseDepth=0 must keep direct light while dropping indirect diffuse");

        SceneData glossSc;
        uint32_t idGloss = glossSc.AddMaterial(
            MakeMetalMaterial(Vec3f(0.2f, 0.2f, 0.2f), Vec3f(3.8f, 3.8f, 3.8f), 0.12f));
        GpuMaterial mUnlitBack = MakeMatteMaterial(Vec3f(4.0f, 1.2f, 0.5f));
        mUnlitBack.flags |= kMatFlagUnlit;
        uint32_t idUnlitBack = glossSc.AddMaterial(mUnlitBack);
        AddQuad(glossSc, Point3f(-1.5f, -1.5f, 0.0f), Point3f(1.5f, -1.5f, 0.0f),
                Point3f(1.5f, 1.5f, 0.0f), Point3f(-1.5f, 1.5f, 0.0f), idGloss);
        AddQuad(glossSc, Point3f(-4.0f, -4.0f, 3.5f), Point3f(4.0f, -4.0f, 3.5f),
                Point3f(4.0f, 4.0f, 3.5f), Point3f(-4.0f, 4.0f, 3.5f), idUnlitBack);
        CameraParams camG;
        camG.position = Point3f(0.0f, 0.0f, 2.2f);
        camG.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        camG.up = Vec3f(0.0f, 1.0f, 0.0f);
        camG.vfovDeg = 45.0f;
        SceneResource glossRes;
        glossRes.Build(glossSc, 0u, "", RayTraceBackend::kCWBVH8);

        RenderSettings setG0{};
        setG0.maxDepth = 5;
        setG0.maxGlossyDepth = 0;
        std::vector<float> imgG0 = RenderResourceLinear(glossRes, camG, setG0, w, h, 16u);
        RenderSettings setG4 = setG0;
        setG4.maxGlossyDepth = 4;
        std::vector<float> imgG4 = RenderResourceLinear(glossRes, camG, setG4, w, h, 16u);
        TEST_ASSERT(!imgG0.empty() && !imgG4.empty(), "maxGlossyDepth closure render non-finite");
        float g0Lum = RoiMeanLuminance(imgG0, w, 14u, 14u, 34u, 34u);
        float g4Lum = RoiMeanLuminance(imgG4, w, 14u, 14u, 34u, 34u);
        TEST_ASSERT(g0Lum < 1e-4f && g4Lum > 0.50f,
                    "maxGlossyDepth=0 must block glossy reflection bounce while depth=4 passes it");

        SceneData transSc;
        uint32_t idGlass = transSc.AddMaterial(MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.0f));
        GpuMaterial mUnlitBg = MakeMatteMaterial(Vec3f(3.0f, 3.0f, 3.0f));
        mUnlitBg.flags |= kMatFlagUnlit;
        uint32_t idBg = transSc.AddMaterial(mUnlitBg);
        transSc.spherePrims.push_back(
            GpuSpherePrim{Point3f(0.0f, 0.0f, 0.0f), 0.7f, idGlass, 0u, 0u, 0u});
        AddQuad(transSc, Point3f(-4.0f, -4.0f, -3.0f), Point3f(4.0f, -4.0f, -3.0f),
                Point3f(4.0f, 4.0f, -3.0f), Point3f(-4.0f, 4.0f, -3.0f), idBg);
        SceneResource transRes;
        transRes.Build(transSc, 0u, "", RayTraceBackend::kCWBVH8);

        RenderSettings setT0{};
        setT0.maxDepth = 6;
        setT0.maxTransmissionDepth = 0;
        std::vector<float> imgT0 = RenderResourceLinear(transRes, camG, setT0, w, h, 16u);
        RenderSettings setT6 = setT0;
        setT6.maxTransmissionDepth = 6;
        std::vector<float> imgT6 = RenderResourceLinear(transRes, camG, setT6, w, h, 16u);
        TEST_ASSERT(!imgT0.empty() && !imgT6.empty(),
                    "maxTransmissionDepth closure render non-finite");
        float t0Lum = RoiMeanLuminance(imgT0, w, 16u, 16u, 32u, 32u);
        float t6Lum = RoiMeanLuminance(imgT6, w, 16u, 16u, 32u, 32u);
        TEST_ASSERT(t6Lum > 0.80f && t0Lum < t6Lum * 0.20f,
                    "maxTransmissionDepth=0 must block glass transmission");

        SceneData regSc;
        uint32_t idFlr = regSc.AddMaterial(MakeMatteMaterial(Vec3f(0.85f, 0.85f, 0.85f)));
        uint32_t idMir = regSc.AddMaterial(MakeMirrorMaterial(Vec3f(0.98f, 0.98f, 0.98f)));
        uint32_t idBlk = regSc.AddMaterial(MakeMatteMaterial(Vec3f(0.0f, 0.0f, 0.0f)));
        AddQuad(regSc, Point3f(-1.0f, 0.0f, 1.0f), Point3f(0.15f, 0.0f, 1.0f),
                Point3f(0.15f, 0.0f, -1.0f), Point3f(-1.0f, 0.0f, -1.0f), idFlr);
        AddQuad(regSc, Point3f(-1.0f, 0.85f, -1.0f), Point3f(1.0f, 0.85f, -1.0f),
                Point3f(1.0f, 0.85f, 1.0f), Point3f(-1.0f, 0.85f, 1.0f), idMir);
        AddQuad(regSc, Point3f(0.15f, 0.0f, -1.0f), Point3f(0.15f, 0.0f, 1.0f),
                Point3f(0.15f, 0.45f, 1.0f), Point3f(0.15f, 0.45f, -1.0f), idBlk);
        AddQuad(regSc, Point3f(0.47f, 0.20f, 0.03f), Point3f(0.53f, 0.20f, 0.03f),
                Point3f(0.53f, 0.20f, -0.03f), Point3f(0.47f, 0.20f, -0.03f), idBlk,
                Vec3f(1800.0f, 1800.0f, 1800.0f));

        CameraParams camReg;
        camReg.position = Point3f(-0.35f, 0.65f, 0.95f);
        camReg.lookAt = Point3f(-0.35f, 0.0f, 0.0f);
        camReg.up = Vec3f(0.0f, 1.0f, 0.0f);
        camReg.vfovDeg = 42.0f;

        SceneResource regRes;
        regRes.Build(regSc, 0u, "", RayTraceBackend::kCWBVH8);

        RenderSettings setUnreg{};
        setUnreg.maxDepth = 5;
        setUnreg.enablePathRegularization = false;
        std::vector<float> imgUnreg = RenderResourceLinear(regRes, camReg, setUnreg, w, h, 32u);

        RenderSettings setReg = setUnreg;
        setReg.enablePathRegularization = true;
        std::vector<float> imgReg = RenderResourceLinear(regRes, camReg, setReg, w, h, 32u);
        TEST_ASSERT(!imgUnreg.empty() && !imgReg.empty(),
                    "Path regularization variance render non-finite");

        Vec3f meanUnreg(0.0f);
        Vec3f meanReg(0.0f);
        RoiMeanAndVariance(imgUnreg, w, 14u, 14u, 34u, 34u, &meanUnreg, &regVarUnreg);
        RoiMeanAndVariance(imgReg, w, 14u, 14u, 34u, 34u, &meanReg, &regVarReg);
        if (Luminance(meanReg) <= 0.05f || regVarUnreg <= 0.05f ||
            regVarReg >= regVarUnreg * 0.35f) {
            std::printf("  [DIAG 3d-reg] meanUnreg=%.4f varUnreg=%.5f meanReg=%.4f varReg=%.5f\n",
                        Luminance(meanUnreg), regVarUnreg, Luminance(meanReg), regVarReg);
        }
        TEST_ASSERT(
            Luminance(meanReg) > 0.05f && regVarUnreg > 0.05f && regVarReg < regVarUnreg * 0.35f,
            "Closure path regularization failed to reduce diffuse->mirror caustic variance");
    }

    float guideRmseOff = 1.0f;
    float guideRmseOn = 1.0f;
    float guideRelLum = 1.0f;
    {
        const uint32_t w = 64u;
        const uint32_t h = 64u;

        SceneData gSc;
        uint32_t mWall = gSc.AddMaterial(MakeMatteMaterial(Vec3f(0.75f, 0.75f, 0.75f)));
        uint32_t mRed =
            gSc.AddMaterial(MakePrincipledMaterial(Vec3f(0.80f, 0.20f, 0.20f), 0.0f, 0.55f));
        uint32_t mGreen =
            gSc.AddMaterial(MakePrincipledMaterial(Vec3f(0.20f, 0.80f, 0.20f), 0.0f, 0.55f));
        uint32_t mBaffle =
            gSc.AddMaterial(MakePrincipledMaterial(Vec3f(0.72f, 0.70f, 0.68f), 0.0f, 0.45f));
        uint32_t mEmit = gSc.AddMaterial(MakeMatteMaterial(Vec3f(1.0f, 1.0f, 1.0f)));

        AddQuad(gSc, Point3f(-1.2f, 0.0f, 2.5f), Point3f(1.2f, 0.0f, 2.5f),
                Point3f(1.2f, 0.0f, -1.2f), Point3f(-1.2f, 0.0f, -1.2f), mWall);
        AddQuad(gSc, Point3f(-1.2f, 2.0f, -1.2f), Point3f(1.2f, 2.0f, -1.2f),
                Point3f(1.2f, 2.0f, 2.5f), Point3f(-1.2f, 2.0f, 2.5f), mWall);
        AddQuad(gSc, Point3f(-1.2f, 0.0f, -1.2f), Point3f(1.2f, 0.0f, -1.2f),
                Point3f(1.2f, 2.0f, -1.2f), Point3f(-1.2f, 2.0f, -1.2f), mWall);
        AddQuad(gSc, Point3f(-1.2f, 0.0f, 2.5f), Point3f(-1.2f, 0.0f, -1.2f),
                Point3f(-1.2f, 2.0f, -1.2f), Point3f(-1.2f, 2.0f, 2.5f), mRed);
        AddQuad(gSc, Point3f(1.2f, 0.0f, -1.2f), Point3f(1.2f, 0.0f, 2.5f),
                Point3f(1.2f, 2.0f, 2.5f), Point3f(1.2f, 2.0f, -1.2f), mGreen);
        AddQuad(gSc, Point3f(1.2f, 0.0f, 2.5f), Point3f(-1.2f, 0.0f, 2.5f),
                Point3f(-1.2f, 2.0f, 2.5f), Point3f(1.2f, 2.0f, 2.5f), mWall);
        AddBox(gSc, Point3f(-0.30f, 0.0f, -1.2f), Point3f(-0.20f, 1.68f, 2.5f), Point3f(0.0f), 0.0f,
               mBaffle);
        AddQuad(gSc, Point3f(-1.1f, 0.4f, 0.5f), Point3f(-0.4f, 0.4f, 0.5f),
                Point3f(-0.4f, 0.4f, -0.5f), Point3f(-1.1f, 0.4f, -0.5f), mEmit,
                Vec3f(75.0f, 70.0f, 60.0f));

        SceneResource gRes;
        gRes.Build(gSc, 0u, "", RayTraceBackend::kCWBVH8);

        CameraParams gCam;
        gCam.position = Point3f(0.45f, 0.75f, 1.9f);
        gCam.lookAt = Point3f(0.25f, 0.55f, -0.2f);
        gCam.up = Vec3f(0.0f, 1.0f, 0.0f);
        gCam.vfovDeg = 55.0f;

        RenderSettings gBase{};
        gBase.maxDepth = 5;
        gBase.rrStartDepth = 4;
        gBase.enablePathGuiding = false;
        RenderSettings gGuided = gBase;
        gGuided.enablePathGuiding = true;

        float lumRef = 0.0f;
        float lumOff = 0.0f;
        float lumOn = 0.0f;
        std::vector<float> imgRef = RenderResourceLinear(gRes, gCam, gBase, w, h, 512u, &lumRef);
        std::vector<float> imgOff = renderLinearOffset(gRes, gCam, w, h, gBase, 512u, 64u, &lumOff);
        std::vector<float> imgOn = renderLinearOffset(gRes, gCam, w, h, gGuided, 512u, 64u, &lumOn);

        guideRmseOff = ComputeClampedRmse(imgRef, imgOff, 8.0f);
        guideRmseOn = ComputeClampedRmse(imgRef, imgOn, 8.0f);
        guideRelLum = fabsf(lumOn - lumRef) / fmaxf(1e-4f, lumRef);
        if (lumRef <= 0.02f || guideRelLum >= 0.08f || guideRmseOn >= guideRmseOff * 0.92f) {
            std::printf("  [DIAG 4-guide] lumRef=%.4f lumOff=%.4f lumOn=%.4f rel=%.4f "
                        "rmseOff=%.4f rmseOn=%.4f\n",
                        lumRef, lumOff, lumOn, guideRelLum, guideRmseOff, guideRmseOn);
        }
        TEST_ASSERT(!imgRef.empty() && !imgOff.empty() && !imgOn.empty() && lumRef > 0.02f &&
                        guideRelLum < 0.08f && guideRmseOn < guideRmseOff * 0.92f,
                    "Closure path guiding unbiasedness or RMSE reduction failed");
    }

    float smsGainRgb = 0.0f;
    float smsGainSpec = 0.0f;
    {
        const uint32_t w = 48u;
        const uint32_t h = 48u;
        const uint32_t spp = 24u;

        SceneData sSc;
        sSc.textures.push_back(MakeCheckerTexture(64u, 64u, Vec3f(0.95f, 0.35f, 0.20f),
                                                  Vec3f(0.25f, 0.70f, 0.95f), 4.0f, 4.0f));
        GpuMaterial mGlossyRecv = MakePrincipledMaterial(Vec3f(1.0f, 1.0f, 1.0f), 0.70f, 0.30f);
        mGlossyRecv.albedoTexId = 0;
        mGlossyRecv.clearcoat = 0.30f;
        mGlossyRecv.clearcoatRoughness = 0.15f;
        uint32_t idRecv = sSc.AddMaterial(mGlossyRecv);

        uint32_t idMir = sSc.AddMaterial(MakeMirrorMaterial(Vec3f(0.95f, 0.95f, 0.95f)));
        GpuMaterial mDispGlass = MakeGlassMaterial(Vec3f(1.0f, 1.0f, 1.0f), 1.55f, 0.0f);
        mDispGlass.dispersionAbbe = 25.0f;
        uint32_t idDispGlass = sSc.AddMaterial(mDispGlass);

        AddTexturedQuad(sSc, Point3f(-2.2f, 0.0f, 2.2f), Point3f(2.2f, 0.0f, 2.2f),
                        Point3f(2.2f, 0.0f, -2.2f), Point3f(-2.2f, 0.0f, -2.2f), Vec2f(0.0f, 0.0f),
                        Vec2f(2.0f, 0.0f), Vec2f(2.0f, 2.0f), Vec2f(0.0f, 2.0f), idRecv);
        AddQuad(sSc, Point3f(-1.2f, 0.2f, -1.0f), Point3f(0.2f, 0.2f, -1.0f),
                Point3f(0.2f, 1.4f, -1.2f), Point3f(-1.2f, 1.4f, -1.2f), idMir);
        sSc.spherePrims.push_back(
            GpuSpherePrim{Point3f(0.35f, 0.45f, -0.10f), 0.35f, idDispGlass, 0u, 0u, 0u});

        GpuPunctualLight pt{};
        pt.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        pt.position = Point3f(0.15f, 2.0f, -0.15f);
        pt.colorIntensity = Vec3f(18.0f, 18.0f, 18.0f);
        sSc.punctualLights.push_back(pt);

        CameraParams sCam;
        sCam.position = Point3f(0.0f, 1.35f, 2.25f);
        sCam.lookAt = Point3f(0.0f, 0.35f, -0.20f);
        sCam.up = Vec3f(0.0f, 1.0f, 0.0f);
        sCam.vfovDeg = 46.0f;

        SceneResource sRes;
        sRes.Build(sSc, 0u, "", RayTraceBackend::kCWBVH8);

        RenderSettings ptRgbSet{};
        ptRgbSet.maxDepth = 5;
        ptRgbSet.enableSmsCaustics = false;
        RenderSettings smsRgbSet = ptRgbSet;
        smsRgbSet.enableSmsCaustics = true;

        RenderSettings ptSpecSet = ptRgbSet;
        ptSpecSet.enableSpectral = true;
        RenderSettings smsSpecSet = smsRgbSet;
        smsSpecSet.enableSpectral = true;

        float lumPtRgb = 0.0f;
        float lumSmsRgb = 0.0f;
        float lumPtSpec = 0.0f;
        float lumSmsSpec = 0.0f;
        std::vector<float> imgPtRgb =
            RenderResourceLinear(sRes, sCam, ptRgbSet, w, h, spp, &lumPtRgb);
        std::vector<float> imgSmsRgb =
            RenderResourceLinear(sRes, sCam, smsRgbSet, w, h, spp, &lumSmsRgb);
        std::vector<float> imgPtSpec =
            RenderResourceLinear(sRes, sCam, ptSpecSet, w, h, spp, &lumPtSpec);
        std::vector<float> imgSmsSpec =
            RenderResourceLinear(sRes, sCam, smsSpecSet, w, h, spp, &lumSmsSpec);

        smsGainRgb = lumSmsRgb - lumPtRgb;
        smsGainSpec = lumSmsSpec - lumPtSpec;
        if (smsGainRgb <= 0.02f || smsGainSpec <= 0.02f) {
            std::printf("  [DIAG 5-sms] rgb=%.4f->%.4f (+%.4f) spec=%.4f->%.4f (+%.4f)\n", lumPtRgb,
                        lumSmsRgb, smsGainRgb, lumPtSpec, lumSmsSpec, smsGainSpec);
        }
        TEST_ASSERT(!imgPtRgb.empty() && !imgSmsRgb.empty() && !imgPtSpec.empty() &&
                        !imgSmsSpec.empty(),
                    "SMS textured glossy closure receiver renders non-finite");
        TEST_ASSERT(smsGainRgb > 0.02f && smsGainSpec > 0.02f,
                    "SMS must deliver clear caustic energy gain on textured glossy closure "
                    "receiver in both RGB and spectral");
    }

    std::printf("[PASS] TestWaveA3ClosurePathAndSidecarsGpuOracle "
                "(oxRmse=%.4f/%.4f specRel=%.4f/%.4f lpeAll=%.5f regVar=%.4f->%.4f "
                "guide=%.4f->%.4f smsGain=+%.3f/+%.3f)\n",
                oxColorRmse, oxAovRmse, specRelLum, specRmse, lpeAllRmse, regVarUnreg, regVarReg,
                guideRmseOff, guideRmseOn, smsGainRgb, smsGainSpec);
    return true;
}

bool TestWaveA5SppmClosureGpuOracle() {
    using namespace pbrt;

    TEST_ASSERT(OptixBackend::IsAvailable(),
                "OptiX runtime must be available for Wave A.5 SPPM closure parity");

    struct SppmParitySuite {
        SceneResource resCw;
        SceneResource resOx;
        WavefrontIntegrator integ;
        RenderSettings sppmRgb{};
        std::vector<float> ptRgb;
        std::vector<float> sppmCw;
        std::vector<float> sppmOx;
        std::vector<float> ptSpec;
        std::vector<float> sppmSpecCw;
        std::vector<float> sppmSpecOx;
        std::vector<float> sppmCwInd;
        std::vector<float> sppmSpecCwInd;
        std::vector<uint32_t> objectId;
        float ptMeanLum = 0.0f;
        float sppmCwMeanLum = 0.0f;
        float sppmOxMeanLum = 0.0f;
        float sppmSpecCwMeanLum = 0.0f;
        float sppmSpecOxMeanLum = 0.0f;
    };

    auto runSppmSuite = [](const SceneData& sc, const CameraParams& cam, uint32_t w, uint32_t h,
                           uint32_t ptSpp, uint32_t sppmSpp, uint32_t photonsPerIter,
                           float initRadius, bool wantIndirect, SppmParitySuite* out) -> bool {
        out->resCw.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        out->resOx.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        if (!out->resOx.UsingOptix()) return false;
        out->integ.Initialize(w, h);

        RenderSettings ptRgbSet{};
        ptRgbSet.integrator = IntegratorType::kPath;
        ptRgbSet.maxDepth = 8;
        ptRgbSet.pixelFilter = PixelFilterType::kBox;
        ptRgbSet.filterRadius = 0.5f;

        out->sppmRgb = ptRgbSet;
        out->sppmRgb.integrator = IntegratorType::kSppm;
        out->sppmRgb.sppmPhotonsPerIter = photonsPerIter;
        out->sppmRgb.sppmInitialRadius = initRadius;

        RenderSettings ptSpecSet = ptRgbSet;
        ptSpecSet.enableSpectral = true;
        RenderSettings sppmSpecSet = out->sppmRgb;
        sppmSpecSet.enableSpectral = true;

        GpuRenderExtras ptExtras{};
        ptExtras.objectId = &out->objectId;
        out->ptRgb = RenderResourceLinear(out->integ, out->resCw, cam, ptRgbSet, ptSpp,
                                          &out->ptMeanLum, &ptExtras);

        GpuRenderExtras indExtras{};
        indExtras.indirect = &out->sppmCwInd;
        out->sppmCw =
            RenderResourceLinear(out->integ, out->resCw, cam, out->sppmRgb, sppmSpp,
                                 &out->sppmCwMeanLum, wantIndirect ? &indExtras : nullptr);

        out->sppmOx = RenderResourceLinear(out->integ, out->resOx, cam, out->sppmRgb, sppmSpp,
                                           &out->sppmOxMeanLum);
        out->ptSpec = RenderResourceLinear(out->integ, out->resCw, cam, ptSpecSet, ptSpp);

        GpuRenderExtras specIndExtras{};
        specIndExtras.indirect = &out->sppmSpecCwInd;
        out->sppmSpecCw =
            RenderResourceLinear(out->integ, out->resCw, cam, sppmSpecSet, sppmSpp,
                                 &out->sppmSpecCwMeanLum, wantIndirect ? &specIndExtras : nullptr);

        out->sppmSpecOx = RenderResourceLinear(out->integ, out->resOx, cam, sppmSpecSet, sppmSpp,
                                               &out->sppmSpecOxMeanLum);

        return !out->ptRgb.empty() && !out->sppmCw.empty() && !out->sppmOx.empty() &&
               !out->ptSpec.empty() && !out->sppmSpecCw.empty() && !out->sppmSpecOx.empty();
    };

    auto addClosedRoom = [](SceneData& sc, float xHalf, float yTop, float zNear, float zFar,
                            uint32_t floorMat, uint32_t floorObj, uint32_t wallMat,
                            uint32_t wallObj) {
        AddQuadWithObjectId(sc, Point3f(-xHalf, 0.0f, zNear), Point3f(xHalf, 0.0f, zNear),
                            Point3f(xHalf, 0.0f, zFar), Point3f(-xHalf, 0.0f, zFar), floorMat,
                            floorObj);
        AddQuadWithObjectId(sc, Point3f(-xHalf, yTop, zFar), Point3f(xHalf, yTop, zFar),
                            Point3f(xHalf, yTop, zNear), Point3f(-xHalf, yTop, zNear), wallMat,
                            wallObj);
        AddQuadWithObjectId(sc, Point3f(-xHalf, 0.0f, zFar), Point3f(xHalf, 0.0f, zFar),
                            Point3f(xHalf, yTop, zFar), Point3f(-xHalf, yTop, zFar), wallMat,
                            wallObj);
        AddQuadWithObjectId(sc, Point3f(xHalf, 0.0f, zNear), Point3f(-xHalf, 0.0f, zNear),
                            Point3f(-xHalf, yTop, zNear), Point3f(xHalf, yTop, zNear), wallMat,
                            wallObj);
        AddQuadWithObjectId(sc, Point3f(-xHalf, 0.0f, zNear), Point3f(-xHalf, 0.0f, zFar),
                            Point3f(-xHalf, yTop, zFar), Point3f(-xHalf, yTop, zNear), wallMat,
                            wallObj);
        AddQuadWithObjectId(sc, Point3f(xHalf, 0.0f, zFar), Point3f(xHalf, 0.0f, zNear),
                            Point3f(xHalf, yTop, zNear), Point3f(xHalf, yTop, zFar), wallMat,
                            wallObj);
    };

    auto relDiff = [](double a, double b) -> float {
        return static_cast<float>(std::fabs(a - b) / std::max(1e-4, std::fabs(b)));
    };

    ObjectMaskMetrics plSplitCw{};
    ObjectMaskMetrics plUnsplitCw{};
    float partAOxRel = 0.0f;
    float partASpecOxRel = 0.0f;
    {
        SceneData matSc = CreateBuiltinScene(BuiltinSceneId::kMaterials);
        const CameraParams& cam = matSc.ActiveCamera();
        uint32_t plasticObjId = 0u;
        for (size_t mi = 0u; mi < matSc.materials.size(); ++mi) {
            if (static_cast<MaterialType>(matSc.materials[mi].type) == MaterialType::kPlastic) {
                plasticObjId = static_cast<uint32_t>(mi) + 1u;
                break;
            }
        }
        TEST_ASSERT(plasticObjId != 0u, "kMaterials scene must contain a kPlastic sphere");

        const uint32_t wA = 64u;
        const uint32_t hA = 64u;
        SppmParitySuite suite;
        TEST_ASSERT(runSppmSuite(matSc, cam, wA, hA, 16u, 8u, 24576u, 0.12f, false, &suite),
                    "Part A kMaterials renders produced non-finite values or inactive OptiX");
        TEST_ASSERT(suite.ptMeanLum > 0.10f, "Part A kMaterials PT render unexpectedly dark");

        RenderSettings sppmUnsplit = suite.sppmRgb;
        sppmUnsplit.sppmGlossyThreshold = 0.05f;
        std::vector<float> unsplitCw =
            RenderResourceLinear(suite.integ, suite.resCw, cam, sppmUnsplit, 8u);
        TEST_ASSERT(!unsplitCw.empty(), "Part A unsplit SPPM produced non-finite values");

        plSplitCw =
            MeasureObjectMask(suite.sppmCw, suite.ptRgb, suite.objectId, plasticObjId, wA, hA);
        plUnsplitCw =
            MeasureObjectMask(unsplitCw, suite.ptRgb, suite.objectId, plasticObjId, wA, hA);
        ObjectMaskMetrics plSplitOx =
            MeasureObjectMask(suite.sppmOx, suite.ptRgb, suite.objectId, plasticObjId, wA, hA);
        ObjectMaskMetrics plSplitSpecCw =
            MeasureObjectMask(suite.sppmSpecCw, suite.ptSpec, suite.objectId, plasticObjId, wA, hA);
        ObjectMaskMetrics plSplitSpecOx =
            MeasureObjectMask(suite.sppmSpecOx, suite.ptSpec, suite.objectId, plasticObjId, wA, hA);

        TEST_ASSERT(plSplitCw.count >= 200u && plSplitCw.interior >= 150u,
                    "Part A blue kPlastic sphere mask unexpectedly small");
        TEST_ASSERT(relDiff(plSplitCw.meanLum, plSplitCw.refMeanLum) < 0.10f &&
                        relDiff(plSplitSpecCw.meanLum, plSplitSpecCw.refMeanLum) < 0.10f,
                    "Part A kPlastic SPPM mean luminance must match PT within < 10%");
        TEST_ASSERT(plSplitCw.lapRms < plUnsplitCw.lapRms * 0.72f &&
                        plSplitCw.rgbRmse < plUnsplitCw.rgbRmse * 0.90f,
                    "Part A roughness-split SPPM must reduce coat-speckle lapRms and RMSE vs "
                    "unsplit SPPM (momonga-7t9)");
        TEST_ASSERT(plSplitCw.lapRms < 0.09f && plSplitSpecCw.lapRms < 0.09f,
                    "Part A kPlastic SPPM spatial speckle exceeded bound");

        partAOxRel = relDiff(suite.sppmOxMeanLum, suite.sppmCwMeanLum);
        partASpecOxRel = relDiff(suite.sppmSpecOxMeanLum, suite.sppmSpecCwMeanLum);
        TEST_ASSERT(partAOxRel < 0.02f && partASpecOxRel < 0.02f &&
                        relDiff(plSplitOx.meanLum, plSplitCw.meanLum) < 0.02f &&
                        relDiff(plSplitSpecOx.meanLum, plSplitSpecCw.meanLum) < 0.02f,
                    "Part A kMaterials SPPM CWBVH8 vs OptiX parity failed");
        TEST_ASSERT(relDiff(plSplitSpecCw.meanLum, plSplitCw.meanLum) < 0.10f,
                    "Part A kPlastic SPPM RGB vs Spectral parity failed");
    }

    float partBPrinErr = 0.0f;
    float partBTransGain = 0.0f;
    float partBCtrGain = 0.0f;
    float partBOxRel = 0.0f;
    {
        SceneData sc{};
        sc.name = "wave_a5_sppm_mixed_std";
        sc.enableSky = false;

        uint32_t idWall = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.55f, 0.55f, 0.55f), 0.25f));
        GpuMaterial mPrin = MakePrincipledMaterial(Vec3f(0.45f, 0.52f, 0.62f), 0.0f, 0.55f);
        mPrin.clearcoat = 0.85f;
        mPrin.clearcoatRoughness = 0.08f;
        mPrin.sheenColor = Vec3f(0.85f, 0.35f, 0.65f);
        mPrin.sheenRoughness = 0.40f;
        mPrin.iridescence = 0.75f;
        mPrin.iridescenceIor = 1.35f;
        mPrin.iridescenceThicknessNm = 420.0f;
        GpuMaterialExt extPrin{};
        InitDefaultMaterialExt(&extPrin);
        extPrin.coatColor = Vec3f(0.95f, 0.90f, 1.0f);
        extPrin.coatDarkening = 0.50f;
        uint32_t idPrin = sc.AddMaterial(mPrin, &extPrin);

        uint32_t idGlass =
            sc.AddMaterial(MakeGlassMaterial(Vec3f(0.98f, 0.99f, 1.0f), 1.52f, 0.0f));
        uint32_t idTrans = sc.AddMaterial(
            MakeTranslucentMaterial(Vec3f(0.02f, 0.02f, 0.02f), Vec3f(0.90f, 0.80f, 0.55f)));
        uint32_t idEmit = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.0f)));

        constexpr uint32_t kObjPrinFloor = 10u;
        constexpr uint32_t kObjPrinBlock = 11u;
        constexpr uint32_t kObjGlass = 12u;
        constexpr uint32_t kObjTrans = 13u;
        constexpr uint32_t kObjWall = 14u;

        addClosedRoom(sc, 1.6f, 2.2f, 2.4f, -2.2f, idPrin, kObjPrinFloor, idWall, kObjWall);

        AddQuad(sc, Point3f(-0.75f, 2.18f, -0.35f), Point3f(0.75f, 2.18f, -0.35f),
                Point3f(0.75f, 2.18f, 0.85f), Point3f(-0.75f, 2.18f, 0.85f), idEmit,
                Vec3f(14.0f, 13.5f, 13.0f));

        {
            const size_t start = sc.mesh.shading.size();
            AddBox(sc, Point3f(-1.10f, 0.01f, -0.55f), Point3f(-0.30f, 0.45f, 0.15f),
                   Point3f(-0.70f, 0.01f, -0.20f), 15.0f, idPrin);
            for (size_t i = start; i < sc.mesh.shading.size(); ++i) {
                sc.mesh.shading[i].objectId = kObjPrinBlock;
            }
        }
        AddSphereWithObjectId(sc, Point3f(-0.70f, 0.78f, -0.20f), 0.32f, idGlass, kObjGlass, 28,
                              14);

        AddQuadWithObjectId(sc, Point3f(0.10f, 0.15f, -0.25f), Point3f(1.25f, 0.15f, -0.25f),
                            Point3f(1.25f, 1.35f, -0.25f), Point3f(0.10f, 1.35f, -0.25f), idTrans,
                            kObjTrans);
        AddSphereWithObjectId(sc, Point3f(0.68f, 0.75f, -0.95f), 0.34f, idGlass, kObjGlass, 28, 14);
        GpuPunctualLight backPt{};
        backPt.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        backPt.position = Point3f(0.68f, 0.80f, -1.75f);
        backPt.colorIntensity = Vec3f(28.0f, 27.0f, 25.0f);
        sc.punctualLights.push_back(backPt);

        CameraParams cam{};
        cam.position = Point3f(0.0f, 1.05f, 2.05f);
        cam.lookAt = Point3f(0.0f, 0.65f, -0.25f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 46.0f;

        const uint32_t wB = 48u;
        const uint32_t hB = 48u;
        SppmParitySuite suite;
        TEST_ASSERT(runSppmSuite(sc, cam, wB, hB, 12u, 8u, 24576u, 0.06f, true, &suite),
                    "Part B renders produced non-finite values or inactive OptiX");

        for (uint32_t objId : {kObjPrinBlock, kObjPrinFloor}) {
            ObjectMaskMetrics cw =
                MeasureObjectMask(suite.sppmCw, suite.ptRgb, suite.objectId, objId, wB, hB);
            ObjectMaskMetrics ox =
                MeasureObjectMask(suite.sppmOx, suite.ptRgb, suite.objectId, objId, wB, hB);
            ObjectMaskMetrics scw =
                MeasureObjectMask(suite.sppmSpecCw, suite.ptSpec, suite.objectId, objId, wB, hB);
            ObjectMaskMetrics sox =
                MeasureObjectMask(suite.sppmSpecOx, suite.ptSpec, suite.objectId, objId, wB, hB);

            const uint32_t minPx = (objId == kObjPrinBlock) ? 150u : 250u;
            TEST_ASSERT(cw.count >= minPx, "Part B kPrincipled object mask unexpectedly small");
            if (objId == kObjPrinFloor) {
                ObjectMaskMetrics ind =
                    MeasureObjectMask(suite.sppmCwInd, {}, suite.objectId, objId, wB, hB);
                TEST_ASSERT(ind.meanLum > 0.10,
                            "Part B kPrincipled floor SPPM indirect photon contribution missing");
            }

            const float errRgb = relDiff(cw.meanLum, cw.refMeanLum);
            const float errSpec = relDiff(scw.meanLum, scw.refMeanLum);
            partBPrinErr = std::max(partBPrinErr, errRgb);
            TEST_ASSERT(
                errRgb < 0.15f && errSpec < 0.15f,
                "Part B kPrincipled (coat+sheen+iridescence) SPPM vs PT luminosity parity failed");
            TEST_ASSERT(relDiff(ox.meanLum, cw.meanLum) < 0.02f &&
                            relDiff(sox.meanLum, scw.meanLum) < 0.02f,
                        "Part B kPrincipled CWBVH8 vs OptiX parity failed");
            TEST_ASSERT(relDiff(scw.meanLum, cw.meanLum) < 0.10f,
                        "Part B kPrincipled RGB vs Spectral parity failed");
        }

        ObjectMaskMetrics transPt =
            MeasureObjectMask(suite.ptRgb, {}, suite.objectId, kObjTrans, wB, hB);
        ObjectMaskMetrics transCw =
            MeasureObjectMask(suite.sppmCw, suite.ptRgb, suite.objectId, kObjTrans, wB, hB);
        ObjectMaskMetrics transIndCw =
            MeasureObjectMask(suite.sppmCwInd, {}, suite.objectId, kObjTrans, wB, hB);
        ObjectMaskMetrics transOx =
            MeasureObjectMask(suite.sppmOx, suite.ptRgb, suite.objectId, kObjTrans, wB, hB);
        ObjectMaskMetrics transSpecCw =
            MeasureObjectMask(suite.sppmSpecCw, suite.ptSpec, suite.objectId, kObjTrans, wB, hB);
        ObjectMaskMetrics transSpecIndCw =
            MeasureObjectMask(suite.sppmSpecCwInd, {}, suite.objectId, kObjTrans, wB, hB);
        ObjectMaskMetrics transSpecOx =
            MeasureObjectMask(suite.sppmSpecOx, suite.ptSpec, suite.objectId, kObjTrans, wB, hB);

        TEST_ASSERT(transCw.count >= 250u, "Part B kTranslucent mask unexpectedly small");

        const Point3f backCausticPt(0.68f, 0.72f, -0.25f);
        const float ptCtrLum =
            Luminance(SampleProjectedWorldRgb(suite.ptRgb, wB, hB, cam, backCausticPt, 2));
        const float sppmCtrLum =
            Luminance(SampleProjectedWorldRgb(suite.sppmCw, wB, hB, cam, backCausticPt, 2));
        const float sppmIndCtrLum =
            Luminance(SampleProjectedWorldRgb(suite.sppmCwInd, wB, hB, cam, backCausticPt, 2));
        const float ptSpecCtrLum =
            Luminance(SampleProjectedWorldRgb(suite.ptSpec, wB, hB, cam, backCausticPt, 2));
        const float sppmSpecCtrLum =
            Luminance(SampleProjectedWorldRgb(suite.sppmSpecCw, wB, hB, cam, backCausticPt, 2));
        const float sppmSpecIndCtrLum =
            Luminance(SampleProjectedWorldRgb(suite.sppmSpecCwInd, wB, hB, cam, backCausticPt, 2));

        partBTransGain = static_cast<float>(transCw.meanLum / std::max(1e-4, transCw.refMeanLum));
        partBCtrGain = sppmCtrLum / std::max(1e-4f, ptCtrLum);
        TEST_ASSERT(transIndCw.meanLum > 3.5 && transSpecIndCw.meanLum > 3.5,
                    "Part B kTranslucent back-side SPPM indirect splats unexpectedly weak");
        TEST_ASSERT(
            partBTransGain > 1.5f && transCw.peakLum > transPt.peakLum * 10.0f &&
                partBCtrGain > 6.0f && sppmIndCtrLum > ptCtrLum * 6.0f &&
                sppmSpecCtrLum > ptSpecCtrLum * 6.0f && sppmSpecIndCtrLum > ptSpecCtrLum * 6.0f,
            "Part B kTranslucent failed to accumulate transmitted back-side caustic splats");

        partBOxRel = std::max(relDiff(suite.sppmOxMeanLum, suite.sppmCwMeanLum),
                              relDiff(suite.sppmSpecOxMeanLum, suite.sppmSpecCwMeanLum));
        TEST_ASSERT(partBOxRel < 0.02f && relDiff(transOx.meanLum, transCw.meanLum) < 0.02f &&
                        relDiff(transSpecOx.meanLum, transSpecCw.meanLum) < 0.02f,
                    "Part B CWBVH8 vs OptiX parity failed");
        TEST_ASSERT(relDiff(suite.sppmSpecCwMeanLum, suite.sppmCwMeanLum) < 0.08f &&
                        relDiff(transSpecCw.meanLum, transCw.meanLum) < 0.08f,
                    "Part B RGB vs Spectral parity failed");
    }

    float partCMaxPtRel = 0.0f;
    float partCMaxOxRel = 0.0f;
    float partCMaxSpecRel = 0.0f;
    {
        SceneData sc{};
        sc.name = "wave_a5_sppm_special";
        sc.enableSky = false;

        uint32_t idWall = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.55f, 0.55f, 0.55f), 0.25f));
        uint32_t idEmit = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.0f)));
        uint32_t idSss = sc.AddMaterial(MakeSubsurfaceMaterial(
            Vec3f(0.85f, 0.42f, 0.32f), Vec3f(0.015f, 0.010f, 0.008f), 1.35f, 0.0f));
        uint32_t idHair = sc.AddMaterial(MakeHairMaterial(0.32f, 0.45f, 0.25f, 0.28f, 1.55f));
        uint32_t idLayBot =
            sc.AddMaterial(MakePlasticMaterial(Vec3f(0.22f, 0.65f, 0.42f), Vec3f(0.6f), 0.28f));
        uint32_t idLayered = sc.AddMaterial(MakeLayeredMaterial(idLayBot, 1.5f, 0.08f, 0.05f));

        const uint32_t kObjSss = idSss + 1u;
        const uint32_t kObjHair = idHair + 1u;
        const uint32_t kObjLayered = idLayered + 1u;
        constexpr uint32_t kObjWall = 100u;

        addClosedRoom(sc, 2.0f, 2.2f, 2.8f, -1.6f, idWall, kObjWall, idWall, kObjWall);

        AddQuad(sc, Point3f(-1.3f, 2.18f, -0.6f), Point3f(1.3f, 2.18f, -0.6f),
                Point3f(1.3f, 2.18f, 1.4f), Point3f(-1.3f, 2.18f, 1.4f), idEmit,
                Vec3f(9.0f, 8.8f, 8.5f));

        AddSphereWithObjectId(sc, Point3f(-0.85f, 0.42f, 0.0f), 0.38f, idSss, kObjSss, 32, 16);

        for (int k = 0; k < 12; ++k) {
            float t = static_cast<float>(k) / 11.0f;
            float x = -0.28f + t * 0.56f;
            float bend = (t - 0.5f) * 0.16f;
            GpuCurve c{};
            c.p0 = Point3f(x, 0.05f, 0.04f);
            c.w0 = 0.050f;
            c.p1 = Point3f(x + bend * 0.5f, 0.35f, 0.10f);
            c.w1 = 0.040f;
            c.p2 = Point3f(x + bend * 0.9f, 0.65f, -0.04f);
            c.matId = idHair;
            c.p3 = Point3f(x + bend * 1.1f, 0.95f, 0.04f);
            c.flags = PackCurveFlags(CurveBasis::kBezier, CurveType::kCylinder);
            sc.curves.push_back(c);
        }

        AddSphereWithObjectId(sc, Point3f(0.85f, 0.42f, 0.0f), 0.38f, idLayered, kObjLayered, 32,
                              16);

        CameraParams cam{};
        cam.position = Point3f(0.0f, 0.80f, 2.45f);
        cam.lookAt = Point3f(0.0f, 0.50f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 46.0f;

        const uint32_t wC = 48u;
        const uint32_t hC = 48u;
        SppmParitySuite suite;
        TEST_ASSERT(runSppmSuite(sc, cam, wC, hC, 12u, 8u, 16384u, 0.06f, true, &suite),
                    "Part C special closure renders produced non-finite values or inactive OptiX");
        TEST_ASSERT(relDiff(suite.sppmOxMeanLum, suite.sppmCwMeanLum) < 0.02f &&
                        relDiff(suite.sppmSpecOxMeanLum, suite.sppmSpecCwMeanLum) < 0.02f,
                    "Part C whole-image CWBVH8 vs OptiX parity failed");

        const uint32_t specialObjs[3] = {kObjSss, kObjHair, kObjLayered};
        for (uint32_t objId : specialObjs) {
            ObjectMaskMetrics mCw =
                MeasureObjectMask(suite.sppmCw, suite.ptRgb, suite.objectId, objId, wC, hC);
            ObjectMaskMetrics mInd =
                MeasureObjectMask(suite.sppmCwInd, {}, suite.objectId, objId, wC, hC);
            ObjectMaskMetrics mOx =
                MeasureObjectMask(suite.sppmOx, suite.ptRgb, suite.objectId, objId, wC, hC);
            ObjectMaskMetrics mSpecCw =
                MeasureObjectMask(suite.sppmSpecCw, suite.ptSpec, suite.objectId, objId, wC, hC);
            ObjectMaskMetrics mSpecOx =
                MeasureObjectMask(suite.sppmSpecOx, suite.ptSpec, suite.objectId, objId, wC, hC);

            const float ptRelRgb = relDiff(mCw.meanLum, mCw.refMeanLum);
            const float ptRelSpec = relDiff(mSpecCw.meanLum, mSpecCw.refMeanLum);
            const float oxRelRgb = relDiff(mOx.meanLum, mCw.meanLum);
            const float oxRelSpec = relDiff(mSpecOx.meanLum, mSpecCw.meanLum);
            const float specRel = relDiff(mSpecCw.meanLum, mCw.meanLum);

            partCMaxPtRel = std::max({partCMaxPtRel, ptRelRgb, ptRelSpec});
            partCMaxOxRel = std::max({partCMaxOxRel, oxRelRgb, oxRelSpec});
            partCMaxSpecRel = std::max(partCMaxSpecRel, specRel);

            TEST_ASSERT(mCw.count >= 100u && mCw.meanLum > 0.25 && mSpecCw.meanLum > 0.25 &&
                            mInd.meanLum > 0.04,
                        "Part C special closure mask missing or dark");
            TEST_ASSERT(ptRelRgb < 0.12f && ptRelSpec < 0.12f,
                        "Part C special closure SPPM vs PT mean luminance parity failed");
            TEST_ASSERT(oxRelRgb < 0.03f && oxRelSpec < 0.03f,
                        "Part C special closure CWBVH8 vs OptiX parity failed");
            TEST_ASSERT(specRel < 0.08f, "Part C special closure RGB vs Spectral parity failed");
        }
    }

    std::printf("[PASS] TestWaveA5SppmClosureGpuOracle "
                "(partA[split=%.4f unsplit=%.4f lap=%.4f->%.4f ox=%.2f%%/%.2f%%] "
                "partB[prinErr=%.2f%% transGain=%.2fx ctrGain=%.1fx ox=%.2f%%] "
                "partC[maxPtErr=%.2f%% maxOx=%.2f%% maxSpec=%.2f%%])\n",
                plSplitCw.meanLum, plUnsplitCw.meanLum, plUnsplitCw.lapRms, plSplitCw.lapRms,
                partAOxRel * 100.0f, partASpecOxRel * 100.0f, partBPrinErr * 100.0f, partBTransGain,
                partBCtrGain, partBOxRel * 100.0f, partCMaxPtRel * 100.0f, partCMaxOxRel * 100.0f,
                partCMaxSpecRel * 100.0f);
    return true;
}

namespace {

constexpr uint32_t kWaveA4HeroCount = 6u;

struct WaveA4RestirHeroConfig {
    uint32_t objectIds[kWaveA4HeroCount] = {101u, 102u, 103u, 104u, 105u, 106u};
    uint32_t minPixels[kWaveA4HeroCount] = {70u, 70u, 70u, 70u, 180u, 120u};
    const char* names[kWaveA4HeroCount] = {"prinExt",     "mixMatteMetal", "anisoMetal",
                                           "roughMirror", "procBackWall",  "normFloor"};
};

void BuildWaveA4RestirClosureScene(SceneData* outSc, CameraParams* outCam,
                                   const WaveA4RestirHeroConfig& cfg) {
    SceneData& sc = *outSc;
    sc = SceneData{};
    sc.name = "wave_a4_restir_closure_oracle";
    sc.enableSky = false;

    const int32_t texChecker = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(MakeCheckerTexture(32u, 32u, Vec3f(0.86f, 0.36f, 0.24f),
                                             Vec3f(0.24f, 0.62f, 0.84f), 4.0f, 4.0f));

    HostTexture rmPrinTex;
    rmPrinTex.width = 16u;
    rmPrinTex.height = 16u;
    rmPrinTex.isSRGB = false;
    rmPrinTex.rgbaLinear.resize(16u * 16u * 4u);
    for (uint32_t y = 0u; y < 16u; ++y) {
        for (uint32_t x = 0u; x < 16u; ++x) {
            const bool alt = (((x / 4u) + (y / 4u)) & 1u) != 0u;
            const size_t p = (static_cast<size_t>(y) * 16u + x) * 4u;
            rmPrinTex.rgbaLinear[p + 0u] = 0.0f;
            rmPrinTex.rgbaLinear[p + 1u] = alt ? 0.80f : 0.48f;
            rmPrinTex.rgbaLinear[p + 2u] = alt ? 0.65f : 0.25f;
            rmPrinTex.rgbaLinear[p + 3u] = 1.0f;
        }
    }
    const int32_t texRmPrin = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(std::move(rmPrinTex));

    HostTexture rmSmoothTex;
    rmSmoothTex.width = 4u;
    rmSmoothTex.height = 4u;
    rmSmoothTex.isSRGB = false;
    rmSmoothTex.rgbaLinear.resize(4u * 4u * 4u);
    for (size_t i = 0u; i < 16u; ++i) {
        rmSmoothTex.rgbaLinear[i * 4u + 0u] = 0.0f;
        rmSmoothTex.rgbaLinear[i * 4u + 1u] = 0.0625f;
        rmSmoothTex.rgbaLinear[i * 4u + 2u] = 1.0f;
        rmSmoothTex.rgbaLinear[i * 4u + 3u] = 1.0f;
    }
    const int32_t texRmSmooth = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(std::move(rmSmoothTex));

    HostTexture floorNrmTex;
    floorNrmTex.width = 16u;
    floorNrmTex.height = 16u;
    floorNrmTex.isSRGB = false;
    floorNrmTex.rgbaLinear.resize(16u * 16u * 4u);
    for (uint32_t y = 0u; y < 16u; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / 16.0f;
        for (uint32_t x = 0u; x < 16u; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / 16.0f;
            const float nx = sinf(2.0f * kPi * u * 2.0f) * 0.30f;
            const float ny = cosf(2.0f * kPi * v * 2.0f) * 0.30f;
            const float nz = sqrtf(fmaxf(0.0f, 1.0f - nx * nx - ny * ny));
            const size_t p = (static_cast<size_t>(y) * 16u + x) * 4u;
            floorNrmTex.rgbaLinear[p + 0u] = nx * 0.5f + 0.5f;
            floorNrmTex.rgbaLinear[p + 1u] = ny * 0.5f + 0.5f;
            floorNrmTex.rgbaLinear[p + 2u] = nz * 0.5f + 0.5f;
            floorNrmTex.rgbaLinear[p + 3u] = 1.0f;
        }
    }
    const int32_t texFloorNrm = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(std::move(floorNrmTex));

    const uint32_t idWallWhite =
        sc.AddMaterial(MakeMatteMaterial(Vec3f(0.68f, 0.68f, 0.66f), 0.30f));
    const uint32_t idWallRed = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.76f, 0.22f, 0.18f), 0.50f));
    const uint32_t idEmit = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.0f)));

    GpuMaterial mFloor = MakePrincipledMaterial(Vec3f(0.62f, 0.60f, 0.56f), 0.0f, 0.65f);
    mFloor.normalTexId = texFloorNrm;
    mFloor.normalScale = 1.0f;
    const uint32_t idNormFloor = sc.AddMaterial(mFloor);

    GpuMaterial mSecSmooth = MakePrincipledMaterial(Vec3f(0.55f, 0.62f, 0.58f), 0.25f, 0.80f);
    mSecSmooth.roughMetalTexId = texRmSmooth;
    const uint32_t idSecSmooth = sc.AddMaterial(mSecSmooth);

    GpuMaterial mPrin = MakePrincipledMaterial(Vec3f(1.0f), 0.70f, 0.60f);
    mPrin.albedoTexId = texChecker;
    mPrin.roughMetalTexId = texRmPrin;
    mPrin.specularFactor = 0.25f;
    mPrin.sheenColor = Vec3f(0.85f, 0.35f, 0.55f);
    mPrin.sheenRoughness = 0.22f;
    mPrin.iridescence = 0.85f;
    mPrin.iridescenceIor = 1.45f;
    mPrin.iridescenceThicknessNm = 480.0f;
    mPrin.clearcoat = 0.08f;
    mPrin.clearcoatRoughness = 0.24f;
    mPrin.flags |= kMatFlagHasExt;
    GpuMaterialExt extPrin{};
    InitDefaultMaterialExt(&extPrin);
    extPrin.coatColor = Vec3f(0.90f, 0.70f, 0.30f);
    extPrin.coatIor = 1.80f;
    extPrin.coatDarkening = 0.70f;
    extPrin.specularTintFactor = 0.50f;
    const uint32_t idPrinExt = sc.AddMaterial(mPrin, &extPrin);

    const uint32_t idMixMatte =
        sc.AddMaterial(MakeMatteMaterial(Vec3f(0.76f, 0.32f, 0.24f), 0.70f));
    const uint32_t idMixMetal = sc.AddMaterial(
        MakeMetalMaterial(Vec3f(0.18f, 0.42f, 1.37f), Vec3f(3.42f, 2.35f, 1.77f), 0.32f));
    GpuMaterialExt extMix{};
    InitDefaultMaterialExt(&extMix);
    extMix.mixAmount = 0.50f;
    extMix.mixMatId0 = idMixMatte;
    extMix.mixMatId1 = idMixMetal;
    const uint32_t idMix = sc.AddMaterial(MakeMixMaterial(Vec3f(0.65f, 0.48f, 0.30f)), &extMix);

    const uint32_t idAnisoMetal = sc.AddMaterial(
        MakeMetalMaterial(Vec3f(0.24f, 0.62f, 1.18f), Vec3f(3.55f, 2.55f, 2.18f), 0.24f, 0.68f));

    GpuMaterial mRoughMir = MakeMirrorMaterial(Vec3f(0.88f, 0.84f, 0.76f));
    mRoughMir.roughness = 0.30f;
    mRoughMir.roughnessV = 0.30f;
    const uint32_t idRoughMir = sc.AddMaterial(mRoughMir);

    GpuMaterial mProc = MakePrincipledMaterial(Vec3f(1.0f), 0.0f, 0.50f);
    mProc.flags |= kMatFlagProcedural;
    const uint32_t idProcWall = sc.AddMaterial(mProc);

    GpuProceduralNode procAlb{};
    procAlb.type = static_cast<uint32_t>(ProceduralNodeType::kChecker3D);
    procAlb.coordSpace = static_cast<uint32_t>(ProceduralCoordSpace::kWorld);
    procAlb.scale = 2.5f;
    procAlb.offset = Vec3f(0.13f, 0.17f, 0.23f);
    procAlb.colorA = Vec3f(0.80f, 0.60f, 0.28f);
    procAlb.colorB = Vec3f(0.24f, 0.44f, 0.76f);
    const int32_t nProcAlb = static_cast<int32_t>(sc.proceduralNodes.size());
    sc.proceduralNodes.push_back(procAlb);

    GpuProceduralNode procRough{};
    procRough.type = static_cast<uint32_t>(ProceduralNodeType::kChecker3D);
    procRough.coordSpace = static_cast<uint32_t>(ProceduralCoordSpace::kWorld);
    procRough.scale = 2.5f;
    procRough.offset = Vec3f(0.45f, 0.31f, 0.23f);
    procRough.colorA = Vec3f(0.32f);
    procRough.colorB = Vec3f(0.76f);
    const int32_t nProcRough = static_cast<int32_t>(sc.proceduralNodes.size());
    sc.proceduralNodes.push_back(procRough);

    HostProceduralMaterialBinding procBind{};
    procBind.matId = idProcWall;
    procBind.albedoReplace = true;
    procBind.channelNode[static_cast<size_t>(ProceduralChannel::kAlbedo)] = nProcAlb;
    procBind.channelNode[static_cast<size_t>(ProceduralChannel::kRoughness)] = nProcRough;
    sc.proceduralBindings.push_back(procBind);

    constexpr float kX = 1.50f;
    constexpr float kY = 2.40f;
    constexpr float kZNear = 2.60f;
    constexpr float kZFar = -1.60f;
    constexpr uint32_t kObjRoom = 100u;
    constexpr uint32_t kObjSecBounce = 107u;

    AddQuadWithObjectId(sc, Point3f(-kX, 0.0f, kZNear), Point3f(kX, 0.0f, kZNear),
                        Point3f(kX, 0.0f, kZFar), Point3f(-kX, 0.0f, kZFar), idNormFloor,
                        cfg.objectIds[5]);
    AddQuadWithObjectId(sc, Point3f(-kX, kY, kZFar), Point3f(kX, kY, kZFar),
                        Point3f(kX, kY, kZNear), Point3f(-kX, kY, kZNear), idWallWhite, kObjRoom);
    AddQuadWithObjectId(sc, Point3f(-kX, 0.0f, kZFar), Point3f(kX, 0.0f, kZFar),
                        Point3f(kX, kY, kZFar), Point3f(-kX, kY, kZFar), idProcWall,
                        cfg.objectIds[4]);
    AddQuadWithObjectId(sc, Point3f(kX, 0.0f, kZNear), Point3f(-kX, 0.0f, kZNear),
                        Point3f(-kX, kY, kZNear), Point3f(kX, kY, kZNear), idWallWhite, kObjRoom);
    AddQuadWithObjectId(sc, Point3f(-kX, 0.0f, kZNear), Point3f(-kX, 0.0f, kZFar),
                        Point3f(-kX, kY, kZFar), Point3f(-kX, kY, kZNear), idWallRed, kObjRoom);
    AddQuadWithObjectId(sc, Point3f(kX, 0.0f, kZFar), Point3f(kX, 0.0f, kZNear),
                        Point3f(kX, kY, kZNear), Point3f(kX, kY, kZFar), idSecSmooth,
                        kObjSecBounce);

    AddSphereWithObjectId(sc, Point3f(-0.78f, 1.08f, -0.55f), 0.34f, idPrinExt, cfg.objectIds[0],
                          20, 12);
    AddSphereWithObjectId(sc, Point3f(0.78f, 1.08f, -0.55f), 0.34f, idMix, cfg.objectIds[1], 20,
                          12);
    const Vec3f anisoN = Normalize(Vec3f(0.22f, 0.42f, 0.88f));
    const Vec3f anisoU = Normalize(Cross(Vec3f(-0.55f, 0.83f, 0.0f), anisoN));
    const Vec3f anisoV = Normalize(Cross(anisoN, anisoU));
    const Point3f anisoC(-0.50f, 0.48f, 0.28f);
    constexpr float kAnisoHalf = 0.32f;
    AddQuadWithObjectId(sc, anisoC - anisoU * kAnisoHalf - anisoV * kAnisoHalf,
                        anisoC + anisoU * kAnisoHalf - anisoV * kAnisoHalf,
                        anisoC + anisoU * kAnisoHalf + anisoV * kAnisoHalf,
                        anisoC - anisoU * kAnisoHalf + anisoV * kAnisoHalf, idAnisoMetal,
                        cfg.objectIds[2]);
    AddSphereWithObjectId(sc, Point3f(0.42f, 0.36f, 0.32f), 0.33f, idRoughMir, cfg.objectIds[3], 20,
                          12);

    AddQuad(sc, Point3f(-1.10f, kY - 0.02f, -0.55f), Point3f(-0.12f, kY - 0.02f, -0.55f),
            Point3f(-0.12f, kY - 0.02f, 0.65f), Point3f(-1.10f, kY - 0.02f, 0.65f), idEmit,
            Vec3f(9.0f, 7.8f, 6.2f));
    AddQuad(sc, Point3f(0.12f, kY - 0.02f, -0.55f), Point3f(1.10f, kY - 0.02f, -0.55f),
            Point3f(1.10f, kY - 0.02f, 0.65f), Point3f(0.12f, kY - 0.02f, 0.65f), idEmit,
            Vec3f(6.2f, 7.8f, 10.0f));

    GpuPunctualLight ptLight{};
    ptLight.type = static_cast<uint32_t>(PunctualLightType::kPoint);
    ptLight.position = Point3f(0.0f, 1.85f, -0.15f);
    ptLight.colorIntensity = Vec3f(3.0f, 1.8f, 4.2f);
    sc.punctualLights.push_back(ptLight);

    CameraParams cam{};
    cam.position = Point3f(0.0f, 1.12f, 2.48f);
    cam.lookAt = Point3f(0.0f, 0.78f, -0.25f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 48.0f;
    *outCam = cam;
}

bool VerifyWaveA4HeroMasks(const char* label, const std::vector<float>& img,
                           const std::vector<float>& ref, const std::vector<uint32_t>& objIds,
                           const WaveA4RestirHeroConfig& cfg, uint32_t w, uint32_t h,
                           float maxRelDiff, float* outMaxRel) {
    float worstRel = 0.0f;
    bool allOk = true;
    for (uint32_t k = 0u; k < kWaveA4HeroCount; ++k) {
        const ObjectMaskMetrics m = MeasureObjectMask(img, ref, objIds, cfg.objectIds[k], w, h);
        const float rel =
            static_cast<float>(std::fabs(m.meanLum - m.refMeanLum) / std::max(1e-4, m.refMeanLum));
        worstRel = std::max(worstRel, rel);
        if (m.count < cfg.minPixels[k] || m.meanLum <= 0.04 || rel >= maxRelDiff) {
            std::printf("  [DIAG WaveA4 %s/%s] px=%u lum=%.4f ref=%.4f rel=%.4f (limit=%.3f)\n",
                        label, cfg.names[k], m.count, m.meanLum, m.refMeanLum, rel, maxRelDiff);
            allOk = false;
        }
    }
    if (outMaxRel != nullptr) {
        *outMaxRel = worstRel;
    }
    return allOk;
}

} // namespace

bool TestWaveA4RestirClosureGpuOracle() {
    TEST_ASSERT(OptixBackend::IsAvailable(),
                "OptiX runtime must be available for Wave A.4 ReSTIR closure parity oracle");

    constexpr uint32_t kW = 48u;
    constexpr uint32_t kH = 48u;
    constexpr uint32_t kPtSpp = 40u;
    constexpr uint32_t kRestirSpp = 36u;

    WaveA4RestirHeroConfig heroCfg{};
    SceneData sc;
    CameraParams cam{};
    BuildWaveA4RestirClosureScene(&sc, &cam, heroCfg);

    SceneResource cwRes;
    cwRes.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
    SceneResource oxRes;
    oxRes.Build(sc, 0u, "", RayTraceBackend::kOptiX);
    TEST_ASSERT(oxRes.UsingOptix(),
                "OptiX backend must be active for Wave A.4 ReSTIR closure parity oracle");

    WavefrontIntegrator integ;
    integ.Initialize(kW, kH);

    auto renderClean = [&](const SceneResource& res, const RenderSettings& set, uint32_t spp,
                           float* outLum, GpuRenderExtras* extras = nullptr) -> std::vector<float> {
        integ.ClearRestirHistory();
        return RenderResourceLinear(integ, res, cam, set, spp, outLum, extras);
    };

    auto relDiff = [](float a, float b) -> float { return fabsf(a - b) / fmaxf(1e-4f, fabsf(b)); };

    RenderSettings ptRgbSet = MakeTestRenderSettings(4, false, false);
    ptRgbSet.indirectClamp = 12.0f;
    RenderSettings diRgbSet = ptRgbSet;
    diRgbSet.enableRestirDI = true;
    diRgbSet.restirSpatialSamples = 4u;
    diRgbSet.restirSpatialPasses = 1u;

    RenderSettings giRgbSet = ptRgbSet;
    giRgbSet.enableRestirGI = true;
    giRgbSet.restirSpatialSamples = 4u;
    giRgbSet.restirSpatialPasses = 1u;

    RenderSettings diGiRgbSet = diRgbSet;
    diGiRgbSet.enableRestirGI = true;

    RenderSettings ptSpecSet = ptRgbSet;
    ptSpecSet.enableSpectral = true;
    RenderSettings diGiSpecSet = diGiRgbSet;
    diGiSpecSet.enableSpectral = true;

    std::vector<uint32_t> objIds;
    GpuRenderExtras ptExtras{};
    ptExtras.objectId = &objIds;
    float ptRgbLum = 0.0f;
    std::vector<float> ptRgb = renderClean(cwRes, ptRgbSet, kPtSpp, &ptRgbLum, &ptExtras);
    TEST_ASSERT(!ptRgb.empty() && ptRgbLum > 0.15f && objIds.size() == kW * kH,
                "Wave A.4 RGB PT reference render failed or unexpectedly dark");

    float diRgbLum = 0.0f;
    std::vector<float> diRgb = renderClean(cwRes, diRgbSet, kRestirSpp, &diRgbLum);
    TEST_ASSERT(!diRgb.empty(), "Wave A.4 RGB ReSTIR DI produced non-finite pixels");
    const float diLumRel = relDiff(diRgbLum, ptRgbLum);
    const float diRmse = ComputeReinhardRmse(diRgb, ptRgb);
    float diHeroMaxRel = 1.0f;
    const bool diHeroesOk = VerifyWaveA4HeroMasks("rgb-DI", diRgb, ptRgb, objIds, heroCfg, kW, kH,
                                                  0.10f, &diHeroMaxRel);
    if (diLumRel >= 0.04f || diRmse >= 0.04f || !diHeroesOk) {
        std::printf("  [DIAG WaveA4 rgb-DI] lum=%.4f ref=%.4f rel=%.4f rmse=%.4f heroMax=%.4f\n",
                    diRgbLum, ptRgbLum, diLumRel, diRmse, diHeroMaxRel);
    }
    TEST_ASSERT(diLumRel < 0.04f && diRmse < 0.04f && diHeroesOk,
                "Wave A.4 RGB ReSTIR DI closure parity vs PT failed");

    std::vector<float> giDirect;
    std::vector<float> giIndirect;
    GpuRenderExtras giExtras{};
    giExtras.direct = &giDirect;
    giExtras.indirect = &giIndirect;
    float giRgbLum = 0.0f;
    std::vector<float> giRgb = renderClean(cwRes, giRgbSet, kRestirSpp, &giRgbLum, &giExtras);
    TEST_ASSERT(!giRgb.empty() && giDirect.size() == giRgb.size() &&
                    giIndirect.size() == giRgb.size(),
                "Wave A.4 RGB ReSTIR GI produced non-finite pixels or missing AOVs");
    float maxDirIndErr = 0.0f;
    for (size_t i = 0u; i < giRgb.size(); ++i) {
        maxDirIndErr = std::max(maxDirIndErr, fabsf((giDirect[i] + giIndirect[i]) - giRgb[i]));
    }
    const float giLumRel = relDiff(giRgbLum, ptRgbLum);
    const float giRmse = ComputeReinhardRmse(giRgb, ptRgb);
    float giHeroMaxRel = 1.0f;
    const bool giHeroesOk = VerifyWaveA4HeroMasks("rgb-GI", giRgb, ptRgb, objIds, heroCfg, kW, kH,
                                                  0.08f, &giHeroMaxRel);
    if (giLumRel >= 0.04f || giRmse >= 0.05f || maxDirIndErr >= 1e-3f || !giHeroesOk) {
        std::printf("  [DIAG WaveA4 rgb-GI] lum=%.4f ref=%.4f rel=%.4f rmse=%.4f heroMax=%.4f "
                    "dirIndErr=%.6f\n",
                    giRgbLum, ptRgbLum, giLumRel, giRmse, giHeroMaxRel, maxDirIndErr);
    }
    TEST_ASSERT(giLumRel < 0.04f && giRmse < 0.05f && maxDirIndErr < 1e-3f && giHeroesOk,
                "Wave A.4 RGB ReSTIR GI closure parity or direct+indirect identity failed");

    float diGiCwLum = 0.0f;
    float diGiOxLum = 0.0f;
    std::vector<float> diGiCw = renderClean(cwRes, diGiRgbSet, kRestirSpp, &diGiCwLum);
    std::vector<float> diGiOx = renderClean(oxRes, diGiRgbSet, kRestirSpp, &diGiOxLum);
    TEST_ASSERT(!diGiCw.empty() && !diGiOx.empty(),
                "Wave A.4 simultaneous ReSTIR DI+GI render produced non-finite pixels");
    const float diGiLumRel = relDiff(diGiCwLum, ptRgbLum);
    const float diGiRmse = ComputeReinhardRmse(diGiCw, ptRgb);
    const float oxLumRel = relDiff(diGiOxLum, diGiCwLum);
    const float oxRmse = ComputeReinhardRmse(diGiOx, diGiCw);
    float diGiHeroMaxRel = 1.0f;
    float oxHeroMaxRel = 1.0f;
    const bool diGiHeroesOk = VerifyWaveA4HeroMasks("rgb-DIGI", diGiCw, ptRgb, objIds, heroCfg, kW,
                                                    kH, 0.095f, &diGiHeroMaxRel);
    const bool oxHeroesOk = VerifyWaveA4HeroMasks("optix-DIGI", diGiOx, diGiCw, objIds, heroCfg, kW,
                                                  kH, 0.03f, &oxHeroMaxRel);
    if (diGiLumRel >= 0.05f || diGiRmse >= 0.055f || oxLumRel >= 0.03f || oxRmse >= 0.03f ||
        !diGiHeroesOk || !oxHeroesOk) {
        std::printf("  [DIAG WaveA4 rgb-DIGI] lum=%.4f ref=%.4f rel=%.4f rmse=%.4f heroMax=%.4f "
                    "oxRel=%.4f oxRmse=%.4f oxHero=%.4f\n",
                    diGiCwLum, ptRgbLum, diGiLumRel, diGiRmse, diGiHeroMaxRel, oxLumRel, oxRmse,
                    oxHeroMaxRel);
    }
    TEST_ASSERT(diGiLumRel < 0.05f && diGiRmse < 0.055f && diGiHeroesOk,
                "Wave A.4 simultaneous RGB ReSTIR DI+GI closure parity vs PT failed");
    TEST_ASSERT(oxLumRel < 0.03f && oxRmse < 0.03f && oxHeroesOk,
                "Wave A.4 simultaneous RGB ReSTIR DI+GI CWBVH8 vs OptiX parity failed");

    float ptSpecLum = 0.0f;
    float diGiSpecLum = 0.0f;
    std::vector<float> ptSpec = renderClean(cwRes, ptSpecSet, kPtSpp, &ptSpecLum);
    std::vector<float> diGiSpec = renderClean(cwRes, diGiSpecSet, kRestirSpp, &diGiSpecLum);
    TEST_ASSERT(!ptSpec.empty() && !diGiSpec.empty() && ptSpecLum > 0.15f,
                "Wave A.4 Spectral PT or ReSTIR DI+GI render failed");
    const float specLumRel = relDiff(diGiSpecLum, ptSpecLum);
    const float specRmse = ComputeReinhardRmse(diGiSpec, ptSpec);
    float specHeroMaxRel = 1.0f;
    const bool specHeroesOk = VerifyWaveA4HeroMasks("spec-DIGI", diGiSpec, ptSpec, objIds, heroCfg,
                                                    kW, kH, 0.10f, &specHeroMaxRel);
    if (specLumRel >= 0.05f || specRmse >= 0.06f || !specHeroesOk) {
        std::printf("  [DIAG WaveA4 spec-DIGI] lum=%.4f ref=%.4f rel=%.4f rmse=%.4f heroMax=%.4f\n",
                    diGiSpecLum, ptSpecLum, specLumRel, specRmse, specHeroMaxRel);
    }
    TEST_ASSERT(specLumRel < 0.05f && specRmse < 0.06f && specHeroesOk,
                "Wave A.4 Spectral ReSTIR DI+GI closure parity vs Spectral PT failed");

    std::printf("[PASS] TestWaveA4RestirClosureGpuOracle "
                "(di[rel=%.2f%% rmse=%.4f hero=%.2f%%] gi[rel=%.2f%% rmse=%.4f hero=%.2f%% "
                "sumErr=%.5f] diGi[rel=%.2f%% rmse=%.4f hero=%.2f%%] ox[rel=%.2f%% rmse=%.4f] "
                "spec[rel=%.2f%% rmse=%.4f hero=%.2f%%])\n",
                diLumRel * 100.0f, diRmse, diHeroMaxRel * 100.0f, giLumRel * 100.0f, giRmse,
                giHeroMaxRel * 100.0f, maxDirIndErr, diGiLumRel * 100.0f, diGiRmse,
                diGiHeroMaxRel * 100.0f, oxLumRel * 100.0f, oxRmse, specLumRel * 100.0f, specRmse,
                specHeroMaxRel * 100.0f);
    return true;
}

namespace {

struct RestirDiNoSpatialMetrics {
    float litFracCase2F0 = 0.0f;
    float carryRateCase1 = 0.0f;
    float carryRateCase2 = 0.0f;
    float staticRelDiff = 1.0f;
    float staticRmse = 1.0f;
};

void BuildRestirDiAliasingTestScene(SceneData* outSc, CameraParams* outCam) {
    SceneData& sc = *outSc;
    sc = SceneData{};
    sc.name = "wave_a4_di_no_spatial_aliasing";
    sc.enableSky = false;

    const uint32_t idFloor = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.80f), 0.0f));
    const uint32_t idBaffle = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.05f), 0.0f));
    const uint32_t idEmit = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.0f)));

    AddQuad(sc, Point3f(-3.0f, 0.0f, 3.0f), Point3f(3.0f, 0.0f, 3.0f), Point3f(3.0f, 0.0f, -3.0f),
            Point3f(-3.0f, 0.0f, -3.0f), idFloor);
    AddQuad(sc, Point3f(-4.0f, 1.88f, -4.0f), Point3f(4.0f, 1.88f, -4.0f),
            Point3f(4.0f, 1.88f, 0.40f), Point3f(-4.0f, 1.88f, 0.40f), idBaffle);

    constexpr float kHw = 0.10f;
    constexpr float kLightY = 2.00f;
    constexpr float kOccZ[3] = {-1.20f, -0.70f, -0.20f};
    for (int iz = 0; iz < 3; ++iz) {
        for (int ix = 0; ix < 4; ++ix) {
            const float cx = -0.90f + static_cast<float>(ix) * 0.60f;
            const float cz = kOccZ[iz];
            AddQuad(sc, Point3f(cx - kHw, kLightY, cz - kHw), Point3f(cx + kHw, kLightY, cz - kHw),
                    Point3f(cx + kHw, kLightY, cz + kHw), Point3f(cx - kHw, kLightY, cz + kHw),
                    idEmit, Vec3f(12.0f));
        }
    }
    for (int ix = 0; ix < 2; ++ix) {
        const float cx = -0.90f + static_cast<float>(ix) * 0.60f;
        AddQuad(sc, Point3f(cx - kHw, kLightY, 0.05f - kHw),
                Point3f(cx + kHw, kLightY, 0.05f - kHw), Point3f(cx + kHw, kLightY, 0.05f + kHw),
                Point3f(cx - kHw, kLightY, 0.05f + kHw), idEmit, Vec3f(12.0f));
    }
    for (int ix = 0; ix < 2; ++ix) {
        const float cx = -0.30f + static_cast<float>(ix) * 0.60f;
        AddQuad(sc, Point3f(cx - kHw, kLightY, 1.00f - kHw),
                Point3f(cx + kHw, kLightY, 1.00f - kHw), Point3f(cx + kHw, kLightY, 1.00f + kHw),
                Point3f(cx - kHw, kLightY, 1.00f + kHw), idEmit, Vec3f(12.0f));
    }

    CameraParams cam{};
    cam.position = Point3f(0.0f, 1.15f, 1.05f);
    cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 40.0f;
    *outCam = cam;
}

bool VerifyRestirDiNoSpatialBufferAliasing(RestirDiNoSpatialMetrics* outM) {
    constexpr uint32_t kW = 48u;
    constexpr uint32_t kH = 48u;
    constexpr uint32_t kPix = kW * kH;
    SceneData sc;
    CameraParams cam{};
    BuildRestirDiAliasingTestScene(&sc, &cam);
    SceneResource res;
    res.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);

    WavefrontIntegrator integ;
    integ.Initialize(kW, kH);

    auto measureCarry = [&](const RenderSettings& set, float* outLitFrac, float* outCarry) -> bool {
        integ.ClearRestirHistory();
        integ.ResetFilm();
        integ.RenderSamples(res, cam, set, 1u);
        integ.ResolveAOVs();
        std::vector<float> img0 = integ.Film().linearColor.DownloadVector();
        integ.RenderSamples(res, cam, set, 1u);
        integ.ResolveAOVs();
        std::vector<float> img01 = integ.Film().linearColor.DownloadVector();
        if (!AllFiniteBuffer(img0) || !AllFiniteBuffer(img01)) return false;

        uint32_t litF0 = 0u;
        uint32_t carriedF1 = 0u;
        for (uint32_t p = 0u; p < kPix; ++p) {
            const Vec3f c0(img0[p * 3u + 0u], img0[p * 3u + 1u], img0[p * 3u + 2u]);
            const Vec3f c01(img01[p * 3u + 0u], img01[p * 3u + 1u], img01[p * 3u + 2u]);
            const Vec3f c1 = c01 * 2.0f - c0;
            if (Luminance(c0) > 0.05f) {
                ++litF0;
                if (Luminance(c1) > 0.01f) ++carriedF1;
            }
        }
        *outLitFrac = static_cast<float>(litF0) / static_cast<float>(kPix);
        *outCarry =
            (litF0 > 0u) ? (static_cast<float>(carriedF1) / static_cast<float>(litF0)) : 0.0f;
        TEST_ASSERT(litF0 >= 100u,
                    "ReSTIR DI no-spatial aliasing test produced too few lit pixels");
        return true;
    };

    RenderSettings case1Set = MakeTestRenderSettings(1, false, false);
    case1Set.pixelFilter = PixelFilterType::kBox;
    case1Set.filterRadius = DefaultFilterRadius(PixelFilterType::kBox);
    case1Set.enableRestirDI = true;
    case1Set.restirCandidates = 1u;
    case1Set.restirSpatialSamples = 0u;
    case1Set.restirSpatialPasses = 1u;

    RenderSettings case2Set = case1Set;
    case2Set.restirSpatialSamples = 3u;
    case2Set.restirSpatialPasses = 0u;

    float litFrac1 = 0.0f;
    if (!measureCarry(case1Set, &litFrac1, &outM->carryRateCase1)) return false;
    if (!measureCarry(case2Set, &outM->litFracCase2F0, &outM->carryRateCase2)) return false;

    integ.ClearRestirHistory();
    integ.ResetFilm();
    for (uint32_t f = 0u; f < 6u; ++f) {
        CameraParams movedCam = cam;
        movedCam.position.x += static_cast<float>(f) * 0.04f;
        movedCam.lookAt.x += static_cast<float>(f) * 0.04f;
        integ.ResetFilmAsync();
        integ.RenderSamples(res, movedCam, case1Set, 1u);
        integ.ResolveAOVs();
        std::vector<float> mv = integ.Film().linearColor.DownloadVector();
        TEST_ASSERT(AllFiniteBuffer(mv), "Moving camera ReSTIR DI zero-spatial produced NaN/Inf");
    }

    RenderSettings ptSet = MakeTestRenderSettings(1, false, false);
    float ptLum = 0.0f;
    float diLum = 0.0f;
    integ.ClearRestirHistory();
    std::vector<float> ptImg = RenderResourceLinear(integ, res, cam, ptSet, 48u, &ptLum);
    integ.ClearRestirHistory();
    std::vector<float> diImg = RenderResourceLinear(integ, res, cam, case1Set, 48u, &diLum);
    TEST_ASSERT(!ptImg.empty() && !diImg.empty() && ptLum > 0.02f,
                "Static ReSTIR DI zero-spatial render failed");
    outM->staticRelDiff = fabsf(diLum - ptLum) / fmaxf(1e-4f, ptLum);
    outM->staticRmse = ComputeReinhardRmse(diImg, ptImg);
    return true;
}

struct SpectralGiChromaticMetrics {
    float redDomRel = 1.0f;
    float blueDomRel = 1.0f;
    float redSupMaxRatio = 1.0f;
    float blueSupMaxRatio = 1.0f;
    float redSupRatioDiff = 1.0f;
    float blueSupRatioDiff = 1.0f;
};

Vec3f MeasureMaskMeanRgb(const std::vector<float>& img, const std::vector<uint32_t>& objIds,
                         uint32_t targetId, uint32_t* outCount) {
    double sumR = 0.0;
    double sumG = 0.0;
    double sumB = 0.0;
    uint32_t count = 0u;
    const size_t n = objIds.size();
    for (size_t p = 0u; p < n; ++p) {
        if (objIds[p] != targetId) continue;
        sumR += static_cast<double>(img[p * 3u + 0u]);
        sumG += static_cast<double>(img[p * 3u + 1u]);
        sumB += static_cast<double>(img[p * 3u + 2u]);
        ++count;
    }
    if (outCount != nullptr) *outCount = count;
    if (count == 0u) return Vec3f(0.0f);
    const double inv = 1.0 / static_cast<double>(count);
    return Vec3f(static_cast<float>(sumR * inv), static_cast<float>(sumG * inv),
                 static_cast<float>(sumB * inv));
}

bool VerifySpectralRestirGiFallbackChromaticity(SpectralGiChromaticMetrics* outM) {
    constexpr uint32_t kW = 48u;
    constexpr uint32_t kH = 48u;
    constexpr uint32_t kObjRed = 10u;
    constexpr uint32_t kObjBlue = 20u;

    SceneData sc;
    sc.name = "wave_a4_spectral_gi_fallback";
    sc.enableSky = false;

    const uint32_t idRed = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.90f, 0.02f, 0.02f), 0.25f));
    const uint32_t idBlue = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.02f, 0.02f, 0.90f), 0.25f));
    const uint32_t idMirror = sc.AddMaterial(MakeMirrorMaterial(Vec3f(0.95f)));
    const uint32_t idBaffle = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.01f), 0.0f));
    const uint32_t idEmit = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.0f)));

    AddQuadWithObjectId(sc, Point3f(-3.0f, 0.0f, 1.10f), Point3f(0.0f, 0.0f, 1.10f),
                        Point3f(0.0f, 0.0f, -3.0f), Point3f(-3.0f, 0.0f, -3.0f), idRed, kObjRed);
    AddQuadWithObjectId(sc, Point3f(0.0f, 0.0f, 1.10f), Point3f(3.0f, 0.0f, 1.10f),
                        Point3f(3.0f, 0.0f, -3.0f), Point3f(0.0f, 0.0f, -3.0f), idBlue, kObjBlue);
    AddQuad(sc, Point3f(-3.5f, 2.0f, -3.5f), Point3f(3.5f, 2.0f, -3.5f), Point3f(3.5f, 2.0f, 3.5f),
            Point3f(-3.5f, 2.0f, 3.5f), idMirror);
    AddQuad(sc, Point3f(-3.5f, -0.5f, 1.12f), Point3f(3.5f, -0.5f, 1.12f),
            Point3f(3.5f, 1.10f, 1.12f), Point3f(-3.5f, 1.10f, 1.12f), idBaffle);
    AddQuad(sc, Point3f(-1.8f, 0.60f, 2.40f), Point3f(1.8f, 0.60f, 2.40f),
            Point3f(1.8f, 0.60f, 1.20f), Point3f(-1.8f, 0.60f, 1.20f), idEmit, Vec3f(40.0f));

    CameraParams cam{};
    cam.position = Point3f(0.0f, 0.90f, 1.05f);
    cam.lookAt = Point3f(0.0f, 0.0f, -0.50f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 42.0f;

    SceneResource res;
    res.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);

    WavefrontIntegrator integ;
    integ.Initialize(kW, kH);

    RenderSettings ptSet = MakeTestRenderSettings(4, true, false);
    ptSet.indirectClamp = 100.0f;
    RenderSettings giSet = ptSet;
    giSet.enableRestirGI = true;
    giSet.restirSpatialSamples = 4u;
    giSet.restirSpatialPasses = 1u;

    std::vector<uint32_t> objIds;
    std::vector<float> ptDirect;
    GpuRenderExtras ptExtras{};
    ptExtras.objectId = &objIds;
    ptExtras.direct = &ptDirect;
    float ptLum = 0.0f;
    float giLum = 0.0f;
    integ.ClearRestirHistory();
    std::vector<float> ptSpec =
        RenderResourceLinear(integ, res, cam, ptSet, 48u, &ptLum, &ptExtras);
    integ.ClearRestirHistory();
    std::vector<float> giSpec = RenderResourceLinear(integ, res, cam, giSet, 48u, &giLum);
    TEST_ASSERT(!ptSpec.empty() && !giSpec.empty() && objIds.size() == kW * kH &&
                    ptDirect.size() == ptSpec.size(),
                "Spectral ReSTIR GI fallback test render failed");

    uint32_t redCnt = 0u;
    uint32_t blueCnt = 0u;
    const Vec3f ptRedDir = MeasureMaskMeanRgb(ptDirect, objIds, kObjRed, &redCnt);
    const Vec3f ptBlueDir = MeasureMaskMeanRgb(ptDirect, objIds, kObjBlue, &blueCnt);
    const Vec3f ptRed = MeasureMaskMeanRgb(ptSpec, objIds, kObjRed, nullptr);
    const Vec3f ptBlue = MeasureMaskMeanRgb(ptSpec, objIds, kObjBlue, nullptr);
    const Vec3f giRed = MeasureMaskMeanRgb(giSpec, objIds, kObjRed, nullptr);
    const Vec3f giBlue = MeasureMaskMeanRgb(giSpec, objIds, kObjBlue, nullptr);

    if (redCnt < 400u || blueCnt < 400u || MaxComponent(ptRedDir) >= 1e-3f ||
        MaxComponent(ptBlueDir) >= 1e-3f || ptRed.x <= 0.15f || ptBlue.z <= 0.15f) {
        std::printf("  [DIAG SpecGi pre] redCnt=%u blueCnt=%u ptRedDir=(%.4f,%.4f,%.4f) "
                    "ptBlueDir=(%.4f,%.4f,%.4f) ptRed=(%.4f,%.4f,%.4f) ptBlue=(%.4f,%.4f,%.4f)\n",
                    redCnt, blueCnt, ptRedDir.x, ptRedDir.y, ptRedDir.z, ptBlueDir.x, ptBlueDir.y,
                    ptBlueDir.z, ptRed.x, ptRed.y, ptRed.z, ptBlue.x, ptBlue.y, ptBlue.z);
    }
    TEST_ASSERT(redCnt >= 400u && blueCnt >= 400u && MaxComponent(ptRedDir) < 1e-3f &&
                    MaxComponent(ptBlueDir) < 1e-3f && ptRed.x > 0.15f && ptBlue.z > 0.15f,
                "Spectral GI fallback test geometry violated indirect-only mirror precondition");

    outM->redDomRel = fabsf(giRed.x - ptRed.x) / fmaxf(1e-4f, ptRed.x);
    outM->blueDomRel = fabsf(giBlue.z - ptBlue.z) / fmaxf(1e-4f, ptBlue.z);
    const float ptRedGr = ptRed.y / fmaxf(1e-4f, ptRed.x);
    const float ptRedBr = ptRed.z / fmaxf(1e-4f, ptRed.x);
    const float giRedGr = giRed.y / fmaxf(1e-4f, giRed.x);
    const float giRedBr = giRed.z / fmaxf(1e-4f, giRed.x);
    outM->redSupMaxRatio = fmaxf(giRedGr, giRedBr);
    outM->redSupRatioDiff = fmaxf(fabsf(giRedGr - ptRedGr), fabsf(giRedBr - ptRedBr));

    const float ptBlueRb = ptBlue.x / fmaxf(1e-4f, ptBlue.z);
    const float ptBlueGb = ptBlue.y / fmaxf(1e-4f, ptBlue.z);
    const float giBlueRb = giBlue.x / fmaxf(1e-4f, giBlue.z);
    const float giBlueGb = giBlue.y / fmaxf(1e-4f, giBlue.z);
    outM->blueSupMaxRatio = fmaxf(giBlueRb, giBlueGb);
    outM->blueSupRatioDiff = fmaxf(fabsf(giBlueRb - ptBlueRb), fabsf(giBlueGb - ptBlueGb));
    return true;
}

struct RestirDiRisBiasMetrics {
    float di1RelDiff = 1.0f;
    float di8RelDiff = 1.0f;
    float di8Rmse = 1.0f;
    float di8SpatRelDiff = 1.0f;
    float di8SpatRmse = 1.0f;
};

bool VerifyRestirDiRisCandidateUnbiasedness(RestirDiRisBiasMetrics* outM) {
    constexpr uint32_t kW = 48u;
    constexpr uint32_t kH = 48u;
    constexpr uint32_t kSpp = 64u;

    SceneData sc;
    sc.name = "wave_a4_restir_di_ris_bias";
    sc.enableSky = false;

    const uint32_t idFloor = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.80f), 0.0f));
    const uint32_t idBlocker = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.02f), 0.0f));
    const uint32_t idEmit = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.0f)));

    AddQuad(sc, Point3f(-3.0f, 0.0f, 3.0f), Point3f(3.0f, 0.0f, 3.0f), Point3f(3.0f, 0.0f, -3.0f),
            Point3f(-3.0f, 0.0f, -3.0f), idFloor);
    AddQuad(sc, Point3f(-1.55f, 1.28f, -1.45f), Point3f(-0.15f, 1.28f, -1.45f),
            Point3f(-0.15f, 1.28f, -0.05f), Point3f(-1.55f, 1.28f, -0.05f), idBlocker);
    AddQuad(sc, Point3f(-1.05f, 1.40f, -0.95f), Point3f(-0.65f, 1.40f, -0.95f),
            Point3f(-0.65f, 1.40f, -0.55f), Point3f(-1.05f, 1.40f, -0.55f), idEmit, Vec3f(40.0f));
    AddQuad(sc, Point3f(1.10f, 2.80f, 0.65f), Point3f(1.50f, 2.80f, 0.65f),
            Point3f(1.50f, 2.80f, 1.05f), Point3f(1.10f, 2.80f, 1.05f), idEmit, Vec3f(40.0f));

    CameraParams cam{};
    cam.position = Point3f(0.0f, 0.90f, 1.35f);
    cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 38.0f;

    SceneResource res;
    res.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);

    WavefrontIntegrator integ;
    integ.Initialize(kW, kH);

    auto makeSet = [&](bool enableDi, uint32_t cands, uint32_t spatK, uint32_t spatPasses) {
        RenderSettings s = MakeTestRenderSettings(1, false, false);
        s.enableRestirDI = enableDi;
        s.restirCandidates = cands;
        s.restirSpatialSamples = spatK;
        s.restirSpatialPasses = spatPasses;
        s.pixelFilter = PixelFilterType::kBox;
        s.filterRadius = DefaultFilterRadius(PixelFilterType::kBox);
        return s;
    };

    float ptLum = 0.0f;
    float di1Lum = 0.0f;
    float di8Lum = 0.0f;
    float di8SpatLum = 0.0f;

    integ.ClearRestirHistory();
    std::vector<float> ptImg =
        RenderResourceLinear(integ, res, cam, makeSet(false, 8u, 0u, 0u), kSpp, &ptLum);
    integ.ClearRestirHistory();
    std::vector<float> di1Img =
        RenderResourceLinear(integ, res, cam, makeSet(true, 1u, 0u, 0u), kSpp, &di1Lum);
    integ.ClearRestirHistory();
    std::vector<float> di8Img =
        RenderResourceLinear(integ, res, cam, makeSet(true, 8u, 0u, 0u), kSpp, &di8Lum);
    integ.ClearRestirHistory();
    std::vector<float> di8SpatImg =
        RenderResourceLinear(integ, res, cam, makeSet(true, 8u, 4u, 1u), kSpp, &di8SpatLum);

    TEST_ASSERT(AllFiniteBuffer(ptImg) && AllFiniteBuffer(di1Img) && AllFiniteBuffer(di8Img) &&
                    AllFiniteBuffer(di8SpatImg) && ptLum > 0.05f,
                "ReSTIR DI RIS bias oracle render produced non-finite or dark output");

    outM->di1RelDiff = fabsf(di1Lum - ptLum) / fmaxf(1e-4f, ptLum);
    outM->di8RelDiff = fabsf(di8Lum - ptLum) / fmaxf(1e-4f, ptLum);
    outM->di8Rmse = ComputeReinhardRmse(di8Img, ptImg);
    outM->di8SpatRelDiff = fabsf(di8SpatLum - ptLum) / fmaxf(1e-4f, ptLum);
    outM->di8SpatRmse = ComputeReinhardRmse(di8SpatImg, ptImg);
    return true;
}

} // namespace

bool TestWaveA4RestirBugFixesGpuOracle() {
    RestirDiNoSpatialMetrics noSpat{};
    TEST_ASSERT(VerifyRestirDiNoSpatialBufferAliasing(&noSpat),
                "VerifyRestirDiNoSpatialBufferAliasing failed");
    if (noSpat.carryRateCase1 < 0.85f || noSpat.carryRateCase2 < 0.85f ||
        noSpat.litFracCase2F0 >= 0.25f || noSpat.staticRelDiff >= 0.04f ||
        noSpat.staticRmse >= 0.04f) {
        std::printf("  [DIAG WaveA4-Bugs DI-noSpat] carry1=%.4f carry2=%.4f lit2F0=%.4f "
                    "staticRel=%.4f staticRmse=%.4f\n",
                    noSpat.carryRateCase1, noSpat.carryRateCase2, noSpat.litFracCase2F0,
                    noSpat.staticRelDiff, noSpat.staticRmse);
    }
    TEST_ASSERT(noSpat.carryRateCase1 >= 0.85f && noSpat.carryRateCase2 >= 0.85f &&
                    noSpat.litFracCase2F0 < 0.25f && noSpat.staticRelDiff < 0.04f &&
                    noSpat.staticRmse < 0.04f,
                "ReSTIR DI no-spatial reservoir aliasing or spatialPasses == 0 regression");

    SpectralGiChromaticMetrics specGi{};
    TEST_ASSERT(VerifySpectralRestirGiFallbackChromaticity(&specGi),
                "VerifySpectralRestirGiFallbackChromaticity failed");
    if (specGi.redDomRel >= 0.08f || specGi.blueDomRel >= 0.08f || specGi.redSupMaxRatio >= 0.06f ||
        specGi.blueSupMaxRatio >= 0.06f || specGi.redSupRatioDiff >= 0.03f ||
        specGi.blueSupRatioDiff >= 0.03f) {
        std::printf("  [DIAG WaveA4-Bugs SpecGi] redDomRel=%.4f blueDomRel=%.4f redSupMax=%.4f "
                    "blueSupMax=%.4f redSupDiff=%.4f blueSupDiff=%.4f\n",
                    specGi.redDomRel, specGi.blueDomRel, specGi.redSupMaxRatio,
                    specGi.blueSupMaxRatio, specGi.redSupRatioDiff, specGi.blueSupRatioDiff);
    }
    TEST_ASSERT(specGi.redDomRel < 0.08f && specGi.blueDomRel < 0.08f &&
                    specGi.redSupMaxRatio < 0.06f && specGi.blueSupMaxRatio < 0.06f &&
                    specGi.redSupRatioDiff < 0.03f && specGi.blueSupRatioDiff < 0.03f,
                "Spectral ReSTIR GI WriteGiCapFallbackDev chromaticity distortion regression");

    RestirDiRisBiasMetrics risBias{};
    TEST_ASSERT(VerifyRestirDiRisCandidateUnbiasedness(&risBias),
                "VerifyRestirDiRisCandidateUnbiasedness failed");
    if (risBias.di1RelDiff >= 0.03f || risBias.di8RelDiff >= 0.03f || risBias.di8Rmse >= 0.035f ||
        risBias.di8SpatRelDiff >= 0.035f || risBias.di8SpatRmse >= 0.035f) {
        std::printf("  [DIAG WaveA4-Bugs DI-RIS] di1Rel=%.4f di8Rel=%.4f di8Rmse=%.4f "
                    "di8SpatRel=%.4f di8SpatRmse=%.4f\n",
                    risBias.di1RelDiff, risBias.di8RelDiff, risBias.di8Rmse, risBias.di8SpatRelDiff,
                    risBias.di8SpatRmse);
    }
    TEST_ASSERT(risBias.di1RelDiff < 0.03f && risBias.di8RelDiff < 0.03f &&
                    risBias.di8Rmse < 0.035f && risBias.di8SpatRelDiff < 0.035f &&
                    risBias.di8SpatRmse < 0.035f,
                "ReSTIR DI Sobol RIS candidate selection bias regression");

    std::printf("[PASS] TestWaveA4RestirBugFixesGpuOracle "
                "(diNoSpat[carry1=%.3f carry2=%.3f lit2F0=%.3f rel=%.2f%% rmse=%.4f] "
                "specGi[redRel=%.2f%% blueRel=%.2f%% redSup=%.4f blueSup=%.4f] "
                "risBias[di1=%.2f%% di8=%.2f%% rmse=%.4f spat=%.2f%% spatRmse=%.4f])\n",
                noSpat.carryRateCase1, noSpat.carryRateCase2, noSpat.litFracCase2F0,
                noSpat.staticRelDiff * 100.0f, noSpat.staticRmse, specGi.redDomRel * 100.0f,
                specGi.blueDomRel * 100.0f, specGi.redSupMaxRatio, specGi.blueSupMaxRatio,
                risBias.di1RelDiff * 100.0f, risBias.di8RelDiff * 100.0f, risBias.di8Rmse,
                risBias.di8SpatRelDiff * 100.0f, risBias.di8SpatRmse);
    return true;
}

} // namespace pbrt_tests
