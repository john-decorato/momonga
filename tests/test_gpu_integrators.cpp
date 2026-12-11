#include "test_harness.hpp"
#include "test_kernels.hpp"

#include "accel/bvh_cache.hpp"
#include "accel/cwbvh_traversal.cuh"
#include "camera/realistic_camera.cuh"
#include "core/cuda_check.cuh"
#include "core/device_buffer.cuh"
#include "core/math.cuh"
#include "display/image_io.hpp"
#include "gpu/caustics_sms.cuh"
#include "gpu/path_guiding.cuh"
#include "gpu/restir_gi.cuh"
#include "gpu/wavefront_integrator.hpp"
#include "lights/env_map.hpp"
#include "lights/ies_loader.hpp"
#include "lights/light_eval.cuh"
#include "lights/physical_sky.hpp"
#include "materials/bsdf_eval.cuh"
#include "materials/hair_bsdf.cuh"
#include "materials/layered_bsdf.cuh"
#include "materials/medium_stack.cuh"
#include "sampling/pixel_filter.cuh"
#include "sampling/sampler.cuh"
#include "scene/builtin_scenes.hpp"
#include "scene/dds_loader.hpp"
#include "scene/loaders/gltf_loader.hpp"
#include "scene/loaders/mtlx_loader.hpp"
#include "scene/loaders/usd_loader.hpp"
#include "scene/procedural_shader.cuh"
#include "scene/scene_loader.hpp"
#include "scene/subdiv_displace.hpp"
#include "spectral/spectrum.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace pbrt_tests {

using namespace pbrt;

bool TestP13RestirDiHardeningParity() {
    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;

    auto renderToLinear = [&](const SceneResource& res, const CameraParams& cam,
                              const RenderSettings& set, uint32_t spp, float* lumOut,
                              std::vector<float>* directOut = nullptr) -> std::vector<float> {
        WavefrontIntegrator integ;
        integ.Initialize(kW, kH);
        integ.RenderSamples(res, cam, set, spp);
        integ.ResolveAOVs();
        std::vector<float> col = integ.Film().linearColor.DownloadVector();
        if (directOut != nullptr) {
            *directOut = integ.Film().linearDirect.DownloadVector();
        }
        float lumSum = 0.0f;
        for (uint32_t i = 0u; i < kW * kH; ++i) {
            Vec3f c(col[i * 3u], col[i * 3u + 1u], col[i * 3u + 2u]);
            if (!IsFinite(c)) return {};
            lumSum += Luminance(c);
        }
        if (lumOut != nullptr) *lumOut = lumSum / static_cast<float>(kW * kH);
        return col;
    };
    auto computeRmse = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        if (a.size() != b.size() || a.empty()) return 1e9f;
        float sq = 0.0f;
        for (size_t i = 0u; i < a.size(); ++i) {
            float d = a[i] - b[i];
            sq += d * d;
        }
        return sqrtf(sq / static_cast<float>(a.size()));
    };

    auto computeReinhardRmse = [](const std::vector<float>& a,
                                  const std::vector<float>& b) -> float {
        if (a.size() != b.size() || a.empty()) return 1e9f;
        float sq = 0.0f;
        for (size_t i = 0u; i < a.size(); ++i) {
            float ta = fmaxf(0.0f, a[i]) / (1.0f + fmaxf(0.0f, a[i]));
            float tb = fmaxf(0.0f, b[i]) / (1.0f + fmaxf(0.0f, b[i]));
            float d = ta - tb;
            sq += d * d;
        }
        return sqrtf(sq / static_cast<float>(a.size()));
    };

    // 1. Crisp hard shadows + multi-pass spatial ReSTIR DI parity against 64 spp PT reference
    // Clean matte + rough-glossy Cornell box without glass/mirror caustic spheres so direct
    // hard-shadow convergence is isolated from 16 spp caustic fireflies.
    SceneData hardSc;
    hardSc.ActiveCamera() = CreateBuiltinScene(BuiltinSceneId::kCornell).ActiveCamera();
    uint32_t mWhite = static_cast<uint32_t>(hardSc.materials.size());
    hardSc.materials.push_back(MakeMatteMaterial(Vec3f(0.72f, 0.72f, 0.70f)));
    uint32_t mRed = static_cast<uint32_t>(hardSc.materials.size());
    hardSc.materials.push_back(MakeMatteMaterial(Vec3f(0.68f, 0.12f, 0.10f)));
    uint32_t mGreen = static_cast<uint32_t>(hardSc.materials.size());
    hardSc.materials.push_back(MakeMatteMaterial(Vec3f(0.12f, 0.62f, 0.14f)));
    uint32_t mLight = static_cast<uint32_t>(hardSc.materials.size());
    hardSc.materials.push_back(MakeMatteMaterial(Vec3f(1.0f)));
    uint32_t mBox = static_cast<uint32_t>(hardSc.materials.size());
    hardSc.materials.push_back(MakePrincipledMaterial(Vec3f(0.75f, 0.55f, 0.35f), 0.0f, 0.35f));

    AddQuad(hardSc, Point3f(-1.0f, 0.0f, 1.0f), Point3f(1.0f, 0.0f, 1.0f),
            Point3f(1.0f, 0.0f, -1.0f), Point3f(-1.0f, 0.0f, -1.0f), mWhite);
    AddQuad(hardSc, Point3f(-1.0f, 2.0f, -1.0f), Point3f(1.0f, 2.0f, -1.0f),
            Point3f(1.0f, 2.0f, 1.0f), Point3f(-1.0f, 2.0f, 1.0f), mWhite);
    AddQuad(hardSc, Point3f(-1.0f, 0.0f, -1.0f), Point3f(1.0f, 0.0f, -1.0f),
            Point3f(1.0f, 2.0f, -1.0f), Point3f(-1.0f, 2.0f, -1.0f), mWhite);
    AddQuad(hardSc, Point3f(-1.0f, 0.0f, 1.0f), Point3f(-1.0f, 0.0f, -1.0f),
            Point3f(-1.0f, 2.0f, -1.0f), Point3f(-1.0f, 2.0f, 1.0f), mRed);
    AddQuad(hardSc, Point3f(1.0f, 0.0f, -1.0f), Point3f(1.0f, 0.0f, 1.0f),
            Point3f(1.0f, 2.0f, 1.0f), Point3f(1.0f, 2.0f, -1.0f), mGreen);
    AddQuad(hardSc, Point3f(-0.35f, 1.98f, -0.35f), Point3f(0.35f, 1.98f, -0.35f),
            Point3f(0.35f, 1.98f, 0.35f), Point3f(-0.35f, 1.98f, 0.35f), mLight,
            Vec3f(12.0f, 11.0f, 10.0f));
    AddBox(hardSc, Point3f(-0.55f, 0.01f, -0.45f), Point3f(-0.05f, 1.05f, 0.05f), Point3f(0.0f),
           15.0f, mBox);
    AddBox(hardSc, Point3f(0.20f, 0.01f, 0.05f), Point3f(0.62f, 0.72f, 0.48f), Point3f(0.0f),
           -22.0f, mBox);
    SceneResource hardRes;
    hardRes.Build(hardSc, 0u, "", RayTraceBackend::kAuto);

    RenderSettings ptSet;
    ptSet.maxDepth = 4;
    ptSet.enableRestirDI = false;
    float ptHardLum = 0.0f;
    std::vector<float> ptHardDir;
    std::vector<float> ptHardImg =
        renderToLinear(hardRes, hardSc.ActiveCamera(), ptSet, 64u, &ptHardLum, &ptHardDir);

    RenderSettings diSet = ptSet;
    diSet.enableRestirDI = true;
    diSet.restirSpatialSamples = 4u;
    diSet.restirSpatialPasses = 2u;
    float diHardLum = 0.0f;
    std::vector<float> diHardDir;
    std::vector<float> diHardImg =
        renderToLinear(hardRes, hardSc.ActiveCamera(), diSet, 64u, &diHardLum, &diHardDir);
    float hardRmse = computeRmse(ptHardImg, diHardImg);
    float directRmse = computeRmse(ptHardDir, diHardDir);
    TEST_ASSERT(!ptHardImg.empty() && !diHardImg.empty(), "Hard-shadow DI render non-finite");
    TEST_ASSERT(fabsf(ptHardLum - diHardLum) < 0.03f && directRmse < 0.035f && hardRmse < 0.06f,
                "ReSTIR DI hard-shadow multi-pass parity failed");

    // 2. Interop: Spectral + homogeneous fog + camera vignetting + triMotion
    SceneData interSc = CreateBuiltinScene(BuiltinSceneId::kCornell);
    size_t boxStart = interSc.mesh.geom.size();
    uint32_t mMoving = static_cast<uint32_t>(interSc.materials.size());
    interSc.materials.push_back(MakePrincipledMaterial(Vec3f(0.25f, 0.65f, 0.85f), 0.0f, 0.35f));
    AddBox(interSc, Point3f(-0.35f, 0.02f, -0.25f), Point3f(0.15f, 0.68f, 0.25f), Point3f(0.0f),
           0.0f, mMoving);
    interSc.triMotion.resize(interSc.mesh.geom.size());
    for (size_t i = boxStart; i < interSc.mesh.geom.size(); ++i) {
        interSc.triMotion[i].dv0 = Vec3f(0.35f, 0.0f, 0.0f);
        interSc.triMotion[i].dv1 = Vec3f(0.35f, 0.0f, 0.0f);
        interSc.triMotion[i].dv2 = Vec3f(0.35f, 0.0f, 0.0f);
    }
    GpuMedium fog{};
    fog.type = static_cast<uint32_t>(MediumType::kHomogeneous);
    fog.bMin = Point3f(-1.2f, -0.1f, -1.2f);
    fog.bMax = Point3f(1.2f, 2.2f, 1.2f);
    fog.sigmaA = Vec3f(0.04f, 0.06f, 0.08f);
    fog.sigmaS = Vec3f(0.05f, 0.05f, 0.05f);
    fog.g = 0.25f;
    interSc.media.push_back(fog);
    SceneResource interRes;
    interRes.Build(interSc, 0u, "", RayTraceBackend::kAuto);

    CameraParams vigCam = interSc.ActiveCamera();
    vigCam.vignetteStrength = 0.8f;
    vigCam.shutterOpen = 0.0f;
    vigCam.shutterClose = 1.0f;

    RenderSettings spPtSet;
    spPtSet.maxDepth = 4;
    spPtSet.enableSpectral = true;
    spPtSet.enableRestirDI = false;
    float spPtLum = 0.0f;
    std::vector<float> spPtImg = renderToLinear(interRes, vigCam, spPtSet, 96u, &spPtLum);

    RenderSettings spDiSet = spPtSet;
    spDiSet.enableRestirDI = true;
    spDiSet.restirSpatialSamples = 3u;
    spDiSet.restirSpatialPasses = 1u;
    float spDiLum = 0.0f;
    std::vector<float> spDiImg = renderToLinear(interRes, vigCam, spDiSet, 96u, &spDiLum);
    float spRmse = computeReinhardRmse(spPtImg, spDiImg);
    TEST_ASSERT(!spPtImg.empty() && !spDiImg.empty(), "Spectral/media ReSTIR DI render failed");
    TEST_ASSERT(fabsf(spPtLum - spDiLum) < 0.04f && spRmse < 0.04f,
                "ReSTIR DI spectral+media+vignetting+motion parity failed");

    // 3. SMS caustics must not be suppressed when ReSTIR DI is active
    SceneData smsSc;
    uint32_t mFloor = static_cast<uint32_t>(smsSc.materials.size());
    smsSc.materials.push_back(MakeMatteMaterial(Vec3f(0.8f, 0.8f, 0.8f)));
    uint32_t mGlass = static_cast<uint32_t>(smsSc.materials.size());
    smsSc.materials.push_back(MakeGlassMaterial(Vec3f(1.0f), 1.5f));
    uint32_t mMirror = static_cast<uint32_t>(smsSc.materials.size());
    smsSc.materials.push_back(MakeMirrorMaterial(Vec3f(1.0f)));
    AddQuad(smsSc, Point3f(-2.0f, 0.0f, 2.0f), Point3f(2.0f, 0.0f, 2.0f),
            Point3f(2.0f, 0.0f, -2.0f), Point3f(-2.0f, 0.0f, -2.0f), mFloor);
    AddSphere(smsSc, Point3f(-0.55f, 0.55f, 0.0f), 0.35f, mGlass, 16, 8);
    // Overhead mirror quad providing a physically valid 1-bounce two-segment SMS caustic onto floor
    AddQuad(smsSc, Point3f(-0.9f, 1.4f, -0.7f), Point3f(0.9f, 1.4f, -0.7f),
            Point3f(0.9f, 1.4f, 0.7f), Point3f(-0.9f, 1.4f, 0.7f), mMirror);
    GpuPunctualLight ptLight{};
    ptLight.type = static_cast<uint32_t>(PunctualLightType::kPoint);
    ptLight.position = Point3f(0.0f, 0.9f, 0.9f);
    ptLight.colorIntensity = Vec3f(12.0f, 12.0f, 12.0f);
    smsSc.punctualLights.push_back(ptLight);
    SceneResource smsRes;
    smsRes.Build(smsSc, 0u, "", RayTraceBackend::kAuto);

    CameraParams smsCam;
    smsCam.position = Point3f(0.0f, 1.3f, 2.4f);
    smsCam.lookAt = Point3f(0.0f, 0.25f, 0.0f);
    smsCam.up = Vec3f(0.0f, 1.0f, 0.0f);
    smsCam.vfovDeg = 42.0f;

    WavefrontIntegrator smsInteg;
    smsInteg.Initialize(32u, 32u);
    RenderSettings smsOffSet;
    smsOffSet.maxDepth = 4;
    smsOffSet.enableRestirDI = true;
    smsOffSet.enableSmsCaustics = false;
    smsInteg.RenderSamples(smsRes, smsCam, smsOffSet, 8u);
    smsInteg.ResolveAOVs();
    std::vector<float> noSmsImg = smsInteg.Film().linearColor.DownloadVector();

    smsInteg.ResetFilm();
    RenderSettings smsOnSet = smsOffSet;
    smsOnSet.enableSmsCaustics = true;
    smsInteg.RenderSamples(smsRes, smsCam, smsOnSet, 8u);
    smsInteg.ResolveAOVs();
    std::vector<float> yesSmsImg = smsInteg.Film().linearColor.DownloadVector();
    float smsDiff = computeRmse(noSmsImg, yesSmsImg);
    if (smsDiff <= 1e-4f) {
        std::printf("  [DIAG P13 SMS] smsDiff=%.6f specPrims=%u optix=%d\n", smsDiff,
                    smsRes.SpecularPrimCount(), smsRes.UsingOptix() ? 1 : 0);
    }
    TEST_ASSERT(smsDiff > 1e-4f, "Primary SMS caustics were suppressed under ReSTIR DI");

    // 4. Adaptive sampling G-buffer preservation + motion vector temporal reprojection check
    WavefrontIntegrator adInteg;
    adInteg.Initialize(32u, 32u);
    RenderSettings adSet;
    adSet.maxDepth = 3;
    adSet.enableRestirDI = true;
    adSet.adaptiveThreshold = 0.05f;
    adSet.adaptiveMinSpp = 4u;
    adInteg.RenderSamples(hardRes, hardSc.ActiveCamera(), adSet, 16u);
    adInteg.ResolveAOVs();
    std::vector<float> adImg = adInteg.Film().linearColor.DownloadVector();
    float adLumSum = 0.0f;
    for (size_t i = 0u; i < 32u * 32u; ++i) {
        Vec3f c(adImg[i * 3u], adImg[i * 3u + 1u], adImg[i * 3u + 2u]);
        TEST_ASSERT(IsFinite(c), "Adaptive ReSTIR DI produced non-finite pixel");
        adLumSum += Luminance(c);
    }
    float adLum = adLumSum / 1024.0f;
    TEST_ASSERT(fabsf(adLum - diHardLum) < 0.05f, "Adaptive ReSTIR DI luminance diverged");

    // Dynamic motion vector temporal reprojection (camera translation across consecutive frames)
    adInteg.ResetFilm();
    adSet.adaptiveThreshold = 0.0f;
    adInteg.RenderSamples(hardRes, hardSc.ActiveCamera(), adSet, 4u);
    adInteg.ResolveAOVs();
    adInteg.ResetFilm();
    CameraParams movedCam = hardSc.ActiveCamera();
    movedCam.position.x += 0.2f;
    movedCam.lookAt.x += 0.2f;
    adInteg.RenderSamples(hardRes, movedCam, adSet, 4u);
    adInteg.ResolveAOVs();
    std::vector<float> mvImg = adInteg.Film().linearColor.DownloadVector();
    for (float v : mvImg) {
        TEST_ASSERT(std::isfinite(v), "Reprojected ReSTIR DI frame had NaN/Inf");
    }

    std::printf("[PASS] TestP13RestirDiHardeningParity (hardRmse=%.4f, directRmse=%.4f, "
                "spRmse=%.4f, smsDiff=%.4f, adLum=%.3f)\n",
                hardRmse, directRmse, spRmse, smsDiff, adLum);
    return true;
}

bool TestP13RestirGiOverhaulAndTiersE2E() {
    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;

    // 1. Checkerboard wall + normal-mapped panel + glossy metal + mirror secondary bounce
    SceneData sc = CreateBuiltinScene(BuiltinSceneId::kCornell);
    HostTexture checker = MakeCheckerTexture(64u, 64u, Vec3f(0.85f, 0.25f, 0.15f),
                                             Vec3f(0.20f, 0.35f, 0.85f), 4.0f, 4.0f);
    uint32_t texChecker = static_cast<uint32_t>(sc.textures.size());
    sc.textures.push_back(std::move(checker));

    HostTexture nrmTex;
    nrmTex.width = 32u;
    nrmTex.height = 32u;
    nrmTex.isSRGB = false;
    nrmTex.rgba8.resize(32u * 32u * 4u);
    for (uint32_t y = 0u; y < 32u; ++y) {
        for (uint32_t x = 0u; x < 32u; ++x) {
            float fx = sinf(static_cast<float>(x) * 0.4f) * 0.35f;
            float fy = cosf(static_cast<float>(y) * 0.4f) * 0.35f;
            float fz = sqrtf(fmaxf(0.0f, 1.0f - fx * fx - fy * fy));
            size_t idx = (static_cast<size_t>(y) * 32u + x) * 4u;
            nrmTex.rgba8[idx + 0u] = static_cast<uint8_t>((fx * 0.5f + 0.5f) * 255.0f);
            nrmTex.rgba8[idx + 1u] = static_cast<uint8_t>((fy * 0.5f + 0.5f) * 255.0f);
            nrmTex.rgba8[idx + 2u] = static_cast<uint8_t>((fz * 0.5f + 0.5f) * 255.0f);
            nrmTex.rgba8[idx + 3u] = 255u;
        }
    }
    uint32_t texNormal = static_cast<uint32_t>(sc.textures.size());
    sc.textures.push_back(std::move(nrmTex));

    GpuMaterial mCheckerWall = MakeMatteMaterial(Vec3f(0.9f));
    mCheckerWall.albedoTexId = static_cast<int32_t>(texChecker);
    uint32_t idChecker = static_cast<uint32_t>(sc.materials.size());
    sc.materials.push_back(mCheckerWall);

    GpuMaterial mNormalPanel = MakeMatteMaterial(Vec3f(0.75f, 0.72f, 0.65f));
    mNormalPanel.normalTexId = static_cast<int32_t>(texNormal);
    mNormalPanel.normalScale = 1.0f;
    uint32_t idNormPanel = static_cast<uint32_t>(sc.materials.size());
    sc.materials.push_back(mNormalPanel);

    uint32_t idCopper = static_cast<uint32_t>(sc.materials.size());
    sc.materials.push_back(MakePrincipledMaterial(Vec3f(0.92f, 0.55f, 0.32f), 1.0f, 0.14f));
    uint32_t idMirror = static_cast<uint32_t>(sc.materials.size());
    sc.materials.push_back(MakeMirrorMaterial(Vec3f(0.92f)));

    AddQuad(sc, Point3f(-0.98f, 0.02f, -0.96f), Point3f(0.98f, 0.02f, -0.96f),
            Point3f(0.98f, 1.98f, -0.96f), Point3f(-0.98f, 1.98f, -0.96f), idChecker);
    AddQuad(sc, Point3f(-0.95f, 0.01f, -0.85f), Point3f(0.95f, 0.01f, -0.85f),
            Point3f(0.95f, 0.01f, 0.85f), Point3f(-0.95f, 0.01f, 0.85f), idNormPanel);
    AddSphere(sc, Point3f(-0.38f, 0.42f, -0.15f), 0.35f, idCopper, 24, 12);
    AddBox(sc, Point3f(0.22f, 0.02f, -0.45f), Point3f(0.72f, 0.92f, 0.05f), Point3f(0.0f), -25.0f,
           idMirror);

    SceneResource res;
    res.Build(sc, 0u, "", RayTraceBackend::kAuto);

    auto statsVsRef = [&](const std::vector<float>& img, const std::vector<float>* ref,
                          float* lumOut, float* rmseOut) -> bool {
        float lumSum = 0.0f;
        float sq = 0.0f;
        for (uint32_t i = 0u; i < kW * kH; ++i) {
            Vec3f c(img[i * 3u], img[i * 3u + 1u], img[i * 3u + 2u]);
            if (!IsFinite(c)) return false;
            lumSum += Luminance(c);
            if (ref != nullptr) {
                for (int k = 0; k < 3; ++k) {
                    float a = fmaxf(0.0f, img[i * 3u + static_cast<size_t>(k)]);
                    float b = fmaxf(0.0f, (*ref)[i * 3u + static_cast<size_t>(k)]);
                    float ta = a / (1.0f + a);
                    float tb = b / (1.0f + b);
                    float d = ta - tb;
                    sq += d * d;
                }
            }
        }
        *lumOut = lumSum / static_cast<float>(kW * kH);
        *rmseOut = (ref != nullptr) ? sqrtf(sq / static_cast<float>(img.size())) : 0.0f;
        return true;
    };

    constexpr uint32_t kGiSpp = 64u;
    RenderSettings ptSet;
    ptSet.maxDepth = 5;
    ptSet.enableRestirGI = false;
    WavefrontIntegrator ptInteg;
    ptInteg.Initialize(kW, kH);
    ptInteg.RenderSamples(res, sc.ActiveCamera(), ptSet, kGiSpp);
    ptInteg.ResolveAOVs();
    std::vector<float> ptImg = ptInteg.Film().linearColor.DownloadVector();

    RenderSettings giSet = ptSet;
    giSet.enableRestirGI = true;
    giSet.restirSpatialSamples = 4u;
    giSet.restirSpatialPasses = 2u;
    WavefrontIntegrator giInteg;
    giInteg.Initialize(kW, kH);
    giInteg.RenderSamples(res, sc.ActiveCamera(), giSet, kGiSpp);
    giInteg.ResolveAOVs();
    std::vector<float> giImg = giInteg.Film().linearColor.DownloadVector();
    std::vector<float> giDir = giInteg.Film().linearDirect.DownloadVector();
    std::vector<float> giInd = giInteg.Film().linearIndirect.DownloadVector();

    float ptLum = 0.0f;
    float giLum = 0.0f;
    float dummy = 0.0f;
    float giRmse = 0.0f;
    TEST_ASSERT(statsVsRef(ptImg, nullptr, &ptLum, &dummy) &&
                    statsVsRef(giImg, &ptImg, &giLum, &giRmse),
                "ReSTIR GI overhaul render failed");
    TEST_ASSERT(fabsf(ptLum - giLum) < 0.05f && giRmse < 0.05f,
                "ReSTIR GI overhaul parity vs PT failed");
    for (size_t i = 0u; i < giImg.size(); ++i) {
        TEST_ASSERT(giDir[i] <= giImg[i] + 1e-3f && fabsf((giDir[i] + giInd[i]) - giImg[i]) < 1e-3f,
                    "ReSTIR GI linearDirect + linearIndirect != linearColor");
    }

    // Simultaneous ReSTIR DI + ReSTIR GI parity vs PT
    {
        RenderSettings diGiSet = giSet;
        diGiSet.enableRestirDI = true;
        WavefrontIntegrator diGiInteg;
        diGiInteg.Initialize(kW, kH);
        diGiInteg.RenderSamples(res, sc.ActiveCamera(), diGiSet, 32u);
        diGiInteg.ResolveAOVs();
        std::vector<float> diGiImg = diGiInteg.Film().linearColor.DownloadVector();
        float diGiLum = 0.0f, diGiRmse = 0.0f;
        TEST_ASSERT(statsVsRef(diGiImg, &ptImg, &diGiLum, &diGiRmse) &&
                        fabsf(diGiLum - ptLum) < 0.06f && diGiRmse < 0.07f,
                    "Simultaneous ReSTIR DI + ReSTIR GI diverged from PT");
    }

    // 2. Bounce-sliced (Tier 2: 0..2, 2..5) & 2x2 Tiled (Tier 3) ReSTIR GI parity
    WavefrontIntegrator slicedInteg;
    slicedInteg.Initialize(kW, kH);
    const RenderTile fullTile{0u, 0u, kW, kH};
    for (uint32_t s = 0u; s < kGiSpp; ++s) {
        slicedInteg.RenderTileBounceRange(res, sc.ActiveCamera(), giSet, fullTile, s, 0, 2);
        slicedInteg.RenderTileBounceRange(res, sc.ActiveCamera(), giSet, fullTile, s, 2, 5);
        slicedInteg.SetCompletedSampleCount(s + 1u);
    }
    slicedInteg.ResolveAOVs();
    std::vector<float> slicedImg = slicedInteg.Film().linearColor.DownloadVector();
    float slicedLum = 0.0f;
    float slicedRmse = 0.0f;
    TEST_ASSERT(statsVsRef(slicedImg, &giImg, &slicedLum, &slicedRmse),
                "Bounce-sliced ReSTIR GI failed");
    TEST_ASSERT(fabsf(slicedLum - giLum) < 0.03f && slicedRmse < 0.03f,
                "Tier 2 bounce-sliced ReSTIR GI diverged from full-frame");

    WavefrontIntegrator tiledInteg;
    tiledInteg.Initialize(kW, kH);
    const RenderTile tiles[4] = {
        {0u, 0u, 32u, 32u}, {32u, 0u, 32u, 32u}, {0u, 32u, 32u, 32u}, {32u, 32u, 32u, 32u}};
    for (uint32_t s = 0u; s < kGiSpp; ++s) {
        for (const RenderTile& tl : tiles) {
            tiledInteg.RenderTileBounceRange(res, sc.ActiveCamera(), giSet, tl, s, 0, 5);
        }
        tiledInteg.SetCompletedSampleCount(s + 1u);
    }
    tiledInteg.ResolveAOVs();
    std::vector<float> tiledImg = tiledInteg.Film().linearColor.DownloadVector();
    float tiledLum = 0.0f;
    float tiledRmse = 0.0f;
    TEST_ASSERT(statsVsRef(tiledImg, &giImg, &tiledLum, &tiledRmse), "Tiled ReSTIR GI failed");
    TEST_ASSERT(fabsf(tiledLum - giLum) < 0.04f && tiledRmse < 0.05f,
                "Tier 3 tiled ReSTIR GI diverged from full-frame");

    // 3. ReSTIR GI + spectral + homogeneous fog + triMotion parity vs PT
    SceneData spSc = CreateBuiltinScene(BuiltinSceneId::kCornell);
    size_t spBoxStart = spSc.mesh.geom.size();
    uint32_t mBox = static_cast<uint32_t>(spSc.materials.size());
    spSc.materials.push_back(MakePrincipledMaterial(Vec3f(0.85f, 0.72f, 0.22f), 0.0f, 0.30f));
    AddBox(spSc, Point3f(-0.35f, 0.02f, -0.30f), Point3f(0.15f, 0.65f, 0.20f), Point3f(0.0f), 0.0f,
           mBox);
    spSc.triMotion.resize(spSc.mesh.geom.size());
    for (size_t i = spBoxStart; i < spSc.mesh.geom.size(); ++i) {
        spSc.triMotion[i].dv0 = Vec3f(0.28f, 0.0f, 0.0f);
        spSc.triMotion[i].dv1 = Vec3f(0.28f, 0.0f, 0.0f);
        spSc.triMotion[i].dv2 = Vec3f(0.28f, 0.0f, 0.0f);
    }
    GpuMedium fog{};
    fog.type = static_cast<uint32_t>(MediumType::kHomogeneous);
    fog.bMin = Point3f(-1.2f, -0.1f, -1.2f);
    fog.bMax = Point3f(1.2f, 2.2f, 1.2f);
    fog.sigmaA = Vec3f(0.03f, 0.05f, 0.07f);
    fog.sigmaS = Vec3f(0.04f, 0.04f, 0.04f);
    fog.g = 0.2f;
    spSc.media.push_back(fog);
    SceneResource spRes;
    spRes.Build(spSc, 0u, "", RayTraceBackend::kAuto);

    CameraParams mbCam = spSc.ActiveCamera();
    mbCam.shutterOpen = 0.0f;
    mbCam.shutterClose = 1.0f;

    WavefrontIntegrator spPtInteg;
    spPtInteg.Initialize(kW, kH);
    RenderSettings spPtSet;
    spPtSet.maxDepth = 4;
    spPtSet.enableSpectral = true;
    spPtSet.enableRestirGI = false;
    spPtInteg.RenderSamples(spRes, mbCam, spPtSet, 64u);
    spPtInteg.ResolveAOVs();
    std::vector<float> spPtImg = spPtInteg.Film().linearColor.DownloadVector();

    WavefrontIntegrator spGiInteg;
    spGiInteg.Initialize(kW, kH);
    RenderSettings spGiSet = spPtSet;
    spGiSet.enableRestirGI = true;
    spGiSet.restirSpatialSamples = 3u;
    spGiSet.restirSpatialPasses = 1u;
    spGiInteg.RenderSamples(spRes, mbCam, spGiSet, 64u);
    spGiInteg.ResolveAOVs();
    std::vector<float> spGiImg = spGiInteg.Film().linearColor.DownloadVector();

    float spPtLum = 0.0f;
    float spGiLum = 0.0f;
    float spRmse = 0.0f;
    TEST_ASSERT(statsVsRef(spPtImg, nullptr, &spPtLum, &dummy) &&
                    statsVsRef(spGiImg, &spPtImg, &spGiLum, &spRmse),
                "Spectral/media ReSTIR GI failed");
    TEST_ASSERT(fabsf(spPtLum - spGiLum) < 0.045f && spRmse < 0.06f,
                "ReSTIR GI spectral+media+motion parity failed");

    std::printf(
        "[PASS] TestP13RestirGiOverhaulAndTiersE2E (giRmse=%.4f, slicedRmse=%.4f, tiledRmse=%.4f, "
        "spRmse=%.4f)\n",
        giRmse, slicedRmse, tiledRmse, spRmse);
    return true;
}

bool TestP14SpectralHWSSAndRgb2SpecOracle() {
    // Host RGB2Spec LUT MAE and 4-lambda vs 1-lambda variance are verified in test_host.
    auto renderResource = [&](const SceneResource& res, const CameraParams& cam, uint32_t w,
                              uint32_t h, const RenderSettings& set, uint32_t spp,
                              std::vector<float>* albedoOut = nullptr,
                              float* meanLumOut = nullptr) -> std::vector<float> {
        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        integ.RenderSamples(res, cam, set, spp);
        integ.ResolveAOVs();
        std::vector<float> lin = integ.Film().linearColor.DownloadVector();
        if (albedoOut != nullptr) {
            *albedoOut = integ.Film().linearAlbedo.DownloadVector();
        }
        if (meanLumOut != nullptr) {
            float sumL = 0.0f;
            for (uint32_t i = 0u; i < w * h; ++i) {
                Vec3f c(lin[i * 3u], lin[i * 3u + 1u], lin[i * 3u + 2u]);
                if (!IsFinite(c)) return {};
                sumL += Luminance(c);
            }
            *meanLumOut = sumL / static_cast<float>(w * h);
        }
        return lin;
    };

    auto renderScene = [&](const SceneData& sc, const CameraParams& cam, uint32_t w, uint32_t h,
                           const RenderSettings& set, uint32_t spp,
                           std::vector<float>* albedoOut = nullptr,
                           float* meanLumOut = nullptr) -> std::vector<float> {
        SceneResource res;
        res.Build(sc, 0u, "", RayTraceBackend::kAuto);
        return renderResource(res, cam, w, h, set, spp, albedoOut, meanLumOut);
    };

    auto computeRmse = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        if (a.size() != b.size() || a.empty()) return 1e9f;
        float err = 0.0f;
        for (size_t i = 0u; i < a.size(); ++i) {
            float d = Clamp(a[i], 0.0f, 4.0f) - Clamp(b[i], 0.0f, 4.0f);
            err += d * d;
        }
        return sqrtf(err / static_cast<float>(a.size()));
    };

    // 1. RGB vs 4-wavelength HWSS Cornell Box parity + Depth-0 Chromatic Albedo AOV
    SceneData cornell = CreateBuiltinScene(BuiltinSceneId::kCornell);
    RenderSettings rgbSet;
    rgbSet.maxDepth = 5;
    rgbSet.enableSpectral = false;
    RenderSettings hwssSet = rgbSet;
    hwssSet.enableSpectral = true;

    constexpr uint32_t kCW = 64u;
    constexpr uint32_t kCH = 64u;
    float lumCornellRgb = 0.0f;
    float lumCornellHwss = 0.0f;
    std::vector<float> hwssAlbedo;
    std::vector<float> cornellRgb = renderScene(cornell, cornell.ActiveCamera(), kCW, kCH, rgbSet,
                                                32u, nullptr, &lumCornellRgb);
    std::vector<float> cornellHwss = renderScene(cornell, cornell.ActiveCamera(), kCW, kCH, hwssSet,
                                                 32u, &hwssAlbedo, &lumCornellHwss);
    TEST_ASSERT(!cornellRgb.empty() && !cornellHwss.empty(),
                "Cornell spectral render had non-finite pixels");
    float cornellLumRelDiff = fabsf(lumCornellHwss - lumCornellRgb) / fmaxf(1e-4f, lumCornellRgb);
    float cornellRmse = computeRmse(cornellRgb, cornellHwss);
    TEST_ASSERT(cornellLumRelDiff < 0.05f && cornellRmse < 0.07f,
                "RGB vs 4-lambda HWSS Cornell parity drifted beyond tolerance");

    float leftR = 0.0f;
    float leftG = 0.0f;
    float rightR = 0.0f;
    float rightG = 0.0f;
    for (uint32_t y = 24u; y < 40u; ++y) {
        uint32_t idxL = (y * kCW + 8u) * 3u;
        leftR += hwssAlbedo[idxL + 0u];
        leftG += hwssAlbedo[idxL + 1u];
        uint32_t idxR = (y * kCW + (kCW - 9u)) * 3u;
        rightR += hwssAlbedo[idxR + 0u];
        rightG += hwssAlbedo[idxR + 1u];
    }
    TEST_ASSERT(leftR > 2.0f * leftG && rightG > 2.0f * rightR,
                "Depth-0 Albedo AOV was spectrally collapsed instead of preserving RGB");

    // 3. Dispersive Glass + Measured Au Conductor SPD + 3200K Blackbody Light E2E
    SceneData dispScene = CreateBuiltinScene(BuiltinSceneId::kCornell);
    if (dispScene.materials.size() > 4u) {
        dispScene.materials[4].dispersionAbbe = 14.0f;
        dispScene.materials[4].eta = 1.65f;
    }
    if (dispScene.materials.size() > 5u) {
        dispScene.materialSpectral.resize(dispScene.materials.size());
        // Measured Johnson & Christy Au optical constants (nm, value) across [400..700] nm
        const float auEta[14] = {400.0f, 1.66f,  450.0f, 1.48f,  500.0f, 0.92f,  550.0f,
                                 0.42f,  600.0f, 0.24f,  650.0f, 0.17f,  700.0f, 0.16f};
        const float auK[14] = {400.0f, 1.96f,  450.0f, 1.88f,  500.0f, 1.87f,  550.0f,
                               2.55f,  600.0f, 3.09f,  650.0f, 3.60f,  700.0f, 4.10f};
        auto addTabCurve = [&](const float* pairs, uint32_t count) -> int32_t {
            GpuSpectralCurve c{};
            c.type = static_cast<uint32_t>(SpectralCurveType::kTabulated);
            c.offset = static_cast<uint32_t>(dispScene.spdSamples.size());
            c.count = count;
            for (uint32_t k = 0u; k < count; ++k) {
                dispScene.spdSamples.push_back(make_float2(pairs[k * 2u], pairs[k * 2u + 1u]));
            }
            int32_t id = static_cast<int32_t>(dispScene.spectralCurves.size());
            dispScene.spectralCurves.push_back(c);
            return id;
        };
        dispScene.materialSpectral[5].etaSpdId = addTabCurve(auEta, 7u);
        dispScene.materialSpectral[5].kSpdId = addTabCurve(auK, 7u);
    }
    if (!dispScene.areaLights.empty()) {
        float cieYSum = 0.0f;
        for (int i = 0; i < 64; ++i) {
            float lam = kLambdaMin + (static_cast<float>(i) + 0.5f) * (kLambdaSpan / 64.0f);
            cieYSum += EvalBlackbodyNormalized(3200.0f, lam) * EvalCieXYZ(lam).y;
        }
        float targetLum = fmaxf(1.0f, Luminance(dispScene.areaLights[0].radiance));
        float bbScale = targetLum / fmaxf(1e-5f, (kCieNormY / 64.0f) * cieYSum);
        GpuSpectralCurve bbCurve{};
        bbCurve.type = static_cast<uint32_t>(SpectralCurveType::kBlackbody);
        bbCurve.offset = static_cast<uint32_t>(dispScene.spdSamples.size());
        bbCurve.count = 1u;
        bbCurve.param0 = 3200.0f;
        dispScene.spdSamples.push_back(make_float2(bbScale, 0.0f));
        int32_t bbId = static_cast<int32_t>(dispScene.spectralCurves.size());
        dispScene.spectralCurves.push_back(bbCurve);
        for (auto& al : dispScene.areaLights) {
            al.spdId = bbId;
        }
    }
    float lumDisp = 0.0f;
    std::vector<float> dispImg =
        renderScene(dispScene, dispScene.ActiveCamera(), 64u, 64u, hwssSet, 32u, nullptr, &lumDisp);
    TEST_ASSERT(!dispImg.empty() && lumDisp > 0.1f, "Dispersive Au/blackbody HWSS render failed");
    float meanRDisp = 0.0f;
    float meanBDisp = 0.0f;
    for (size_t i = 0u; i < 64u * 64u; ++i) {
        meanRDisp += dispImg[i * 3u + 0u];
        meanBDisp += dispImg[i * 3u + 2u];
    }
    TEST_ASSERT(meanRDisp > 1.25f * meanBDisp,
                "3200K blackbody + Au render did not show warm tint");

    // 3. Dispersive vs Achromatic RealisticCamera
    SceneData lensScene = CreateBuiltinScene(BuiltinSceneId::kCornell);
    lensScene.ActiveCamera().type = CameraType::kRealistic;
    lensScene.ActiveCamera().lensPresetId = 1u;
    lensScene.ActiveCamera().apertureBlades = 6;
    lensScene.ActiveCamera().vignetteStrength = 0.2f;
    SceneResource lensRes;
    lensRes.Build(lensScene, 0u, "", RayTraceBackend::kAuto);
    RenderSettings lensAchSet = rgbSet;
    lensAchSet.samplerType = SamplerType::kZSobol;
    lensAchSet.targetSpp = 128u;
    lensAchSet.indirectClamp = 10.0f;
    RenderSettings lensDispSet = hwssSet;
    lensDispSet.samplerType = SamplerType::kZSobol;
    lensDispSet.targetSpp = 128u;
    lensDispSet.indirectClamp = 10.0f;
    float lumLensAch = 0.0f, lumLensDisp = 0.0f;
    constexpr uint32_t kLW = 32u;
    constexpr uint32_t kLH = 32u;
    std::vector<float> lensAch = renderResource(lensRes, lensScene.ActiveCamera(), kLW, kLH,
                                                lensAchSet, 128u, nullptr, &lumLensAch);
    std::vector<float> lensDisp = renderResource(lensRes, lensScene.ActiveCamera(), kLW, kLH,
                                                 lensDispSet, 128u, nullptr, &lumLensDisp);
    float lensDiff = computeRmse(lensAch, lensDisp);
    float lensLumRel = fabsf(lumLensDisp - lumLensAch) / fmaxf(1e-4f, lumLensAch);
    float skyHfNoise = 0.0f;
    if (lensAch.empty() || lensDisp.empty() || lumLensDisp <= 0.05f || lensLumRel >= 0.08f ||
        lensDiff <= 0.002f || lensDiff >= 0.14f) {
        std::printf("  [DIAG Lens] lumDisp=%.4f lumRel=%.4f lensDiff=%.4f\n", lumLensDisp,
                    lensLumRel, lensDiff);
    }
    TEST_ASSERT(!lensAch.empty() && !lensDisp.empty() && lumLensDisp > 0.05f &&
                    lensLumRel < 0.08f && lensDiff > 0.002f && lensDiff < 0.14f,
                "Dispersive vs achromatic lens comparison failed");

    // 4. Spectral Participating Media + Beer-Lambert Glass Parity
    SceneData medScene = CreateBuiltinScene(BuiltinSceneId::kShowcase);
    GpuMedium fog =
        MakeHomogeneousMedium(Vec3f(0.08f, 0.18f, 0.35f), Vec3f(0.12f, 0.12f, 0.12f), 0.25f, 20.0f);
    fog.bMin = Point3f(-2.5f, -0.5f, -2.5f);
    fog.bMax = Point3f(2.5f, 3.0f, 2.5f);
    medScene.media.push_back(fog);
    for (auto& m : medScene.materials) {
        if (static_cast<MaterialType>(m.type) == MaterialType::kGlass) {
            m.attenuationSigma = Vec3f(1.2f, 0.25f, 0.1f);
        }
    }
    SceneResource medRes;
    medRes.Build(medScene, 0u, "", RayTraceBackend::kAuto);
    float lumMedRgb = 0.0f, lumMedHwss = 0.0f;
    std::vector<float> medRgb =
        renderResource(medRes, medScene.ActiveCamera(), 64u, 64u, rgbSet, 24u, nullptr, &lumMedRgb);
    std::vector<float> medHwss = renderResource(medRes, medScene.ActiveCamera(), 64u, 64u, hwssSet,
                                                24u, nullptr, &lumMedHwss);
    float medLumRelDiff = fabsf(lumMedHwss - lumMedRgb) / fmaxf(1e-4f, lumMedRgb);
    float medRmse = computeRmse(medRgb, medHwss);
    TEST_ASSERT(!medRgb.empty() && !medHwss.empty() && medLumRelDiff < 0.06f && medRmse < 0.08f,
                "Spectral participating media + Beer-Lambert parity failed");

    std::printf("[PASS] TestP14SpectralHWSSAndRgb2SpecOracle (cornellRmse=%.4f, mediaRmse=%.4f, "
                "lensDiff=%.4f, skyHf=%.4f)\n",
                cornellRmse, medRmse, lensDiff, skyHfNoise);
    return true;
}

bool TestP15PathGuidingAndSmsProductionOracle() {
    auto computeRmse = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        if (a.size() != b.size() || a.empty()) return 1e9f;
        float err = 0.0f;
        for (size_t i = 0u; i < a.size(); ++i) {
            float d = Clamp(a[i], 0.0f, 8.0f) - Clamp(b[i], 0.0f, 8.0f);
            err += d * d;
        }
        return sqrtf(err / static_cast<float>(a.size()));
    };

    auto renderLinear = [&](const SceneResource& res, const CameraParams& cam, uint32_t w,
                            uint32_t h, const RenderSettings& set, uint32_t spp,
                            float* meanLumOut = nullptr) -> std::vector<float> {
        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        integ.RenderSamples(res, cam, set, spp);
        integ.ResolveAOVs();
        std::vector<float> lin = integ.Film().linearColor.DownloadVector();
        if (meanLumOut != nullptr) {
            float sum = 0.0f;
            for (uint32_t i = 0u; i < w * h; ++i) {
                Vec3f c(lin[i * 3u], lin[i * 3u + 1u], lin[i * 3u + 2u]);
                if (!IsFinite(c)) return {};
                sum += Luminance(c);
            }
            *meanLumOut = sum / static_cast<float>(w * h);
        }
        return lin;
    };

    auto renderLinearOffset = [&](const SceneResource& res, const CameraParams& cam, uint32_t w,
                                  uint32_t h, const RenderSettings& set, uint32_t startSpp,
                                  uint32_t spp, float* meanLumOut = nullptr) -> std::vector<float> {
        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        integ.RenderTileSamples(res, cam, set, RenderTile{0u, 0u, w, h}, startSpp, spp);
        integ.SetCompletedSampleCount(spp);
        integ.ResolveAOVs();
        std::vector<float> lin = integ.Film().linearColor.DownloadVector();
        if (meanLumOut != nullptr) {
            float sum = 0.0f;
            for (uint32_t i = 0u; i < w * h; ++i) {
                Vec3f c(lin[i * 3u], lin[i * 3u + 1u], lin[i * 3u + 2u]);
                if (!IsFinite(c)) return {};
                sum += Luminance(c);
            }
            *meanLumOut = sum / static_cast<float>(w * h);
        }
        return lin;
    };

    // Host guiding EM/hash & SMS analytic math are verified in test_host.
    // 1. Guiding E2E: Occluded Indirect Baffle Box (64x64)
    float lumGOff = 0.0f, lumGOn = 0.0f, rmseGOff = 0.0f, rmseGOn = 0.0f;
    {
        SceneData gSc;
        uint32_t mWall = static_cast<uint32_t>(gSc.materials.size());
        gSc.materials.push_back(MakeMatteMaterial(Vec3f(0.75f, 0.75f, 0.75f)));
        uint32_t mRed = static_cast<uint32_t>(gSc.materials.size());
        gSc.materials.push_back(MakeMatteMaterial(Vec3f(0.8f, 0.2f, 0.2f)));
        uint32_t mGreen = static_cast<uint32_t>(gSc.materials.size());
        gSc.materials.push_back(MakeMatteMaterial(Vec3f(0.2f, 0.8f, 0.2f)));
        uint32_t mEmit = static_cast<uint32_t>(gSc.materials.size());
        gSc.materials.push_back(MakeMatteMaterial(Vec3f(1.0f, 1.0f, 1.0f)));

        // Outer closed box [-1.2, 1.2] x [0, 2.0] x [-1.2, 2.5]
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

        // Opaque baffle at x = -0.25 from y=0 to y=1.68 (narrow 0.32m slit near ceiling)
        AddBox(gSc, Point3f(-0.30f, 0.0f, -1.2f), Point3f(-0.20f, 1.68f, 2.5f), Point3f(0.0f), 0.0f,
               mWall);

        // Bright hidden area light in left alcove facing +Y into alcove ceiling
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

        RenderSettings gBase;
        gBase.maxDepth = 5;
        gBase.rrStartDepth = 4;
        gBase.enablePathGuiding = false;

        RenderSettings gGuided = gBase;
        gGuided.enablePathGuiding = true;

        float lumGRef = 0.0f;
        std::vector<float> imgRef = renderLinear(gRes, gCam, 64u, 64u, gBase, 512u, &lumGRef);
        std::vector<float> imgOff =
            renderLinearOffset(gRes, gCam, 64u, 64u, gBase, 512u, 64u, &lumGOff);
        std::vector<float> imgOn =
            renderLinearOffset(gRes, gCam, 64u, 64u, gGuided, 512u, 64u, &lumGOn);

        rmseGOff = computeRmse(imgRef, imgOff);
        rmseGOn = computeRmse(imgRef, imgOn);
        float relLumDiff = fabsf(lumGOn - lumGRef) / fmaxf(1e-4f, lumGRef);
        if (lumGRef <= 0.02f || relLumDiff >= 0.08f || rmseGOn >= rmseGOff * 0.92f) {
            std::printf("  [DIAG Guiding] lumRef=%.4f lumOff=%.4f lumOn=%.4f rel=%.4f "
                        "rmseOff=%.4f rmseOn=%.4f\n",
                        lumGRef, lumGOff, lumGOn, relLumDiff, rmseGOff, rmseGOn);
        }
        TEST_ASSERT(!imgRef.empty() && !imgOff.empty() && !imgOn.empty() && lumGRef > 0.02f &&
                        relLumDiff < 0.08f && rmseGOn < rmseGOff * 0.92f,
                    "Path guiding baffle box unbiasedness or variance reduction failed");
    }

    // 2. SMS E2E 1: Area-Light Mirror Caustic Energy Parity (Zero Double-Counting, 64x64)
    float mirrorE2ERel = 1.0f, mirrorE2ERmse = 1.0f;
    {
        SceneData smSc;
        uint32_t mFloor = static_cast<uint32_t>(smSc.materials.size());
        smSc.materials.push_back(MakeMatteMaterial(Vec3f(0.75f, 0.75f, 0.75f)));
        uint32_t mMir = static_cast<uint32_t>(smSc.materials.size());
        smSc.materials.push_back(MakeMirrorMaterial(Vec3f(0.95f, 0.95f, 0.95f)));
        uint32_t mEmit = static_cast<uint32_t>(smSc.materials.size());
        smSc.materials.push_back(MakeMatteMaterial(Vec3f(1.0f, 1.0f, 1.0f)));

        AddQuad(smSc, Point3f(-2.0f, 0.0f, 2.0f), Point3f(2.0f, 0.0f, 2.0f),
                Point3f(2.0f, 0.0f, -2.0f), Point3f(-2.0f, 0.0f, -2.0f), mFloor);
        // Large tilted mirror quad behind floor reflecting area light onto floor
        AddQuad(smSc, Point3f(-1.2f, 0.1f, -0.7f), Point3f(1.2f, 0.1f, -0.7f),
                Point3f(1.2f, 1.7f, -1.2f), Point3f(-1.2f, 1.7f, -1.2f), mMir);
        // Large overhead quad light facing down toward floor & mirror
        AddQuad(smSc, Point3f(-0.6f, 2.2f, -0.2f), Point3f(0.6f, 2.2f, -0.2f),
                Point3f(0.6f, 2.2f, 1.0f), Point3f(-0.6f, 2.2f, 1.0f), mEmit,
                Vec3f(10.0f, 10.0f, 10.0f));

        SceneResource smRes;
        smRes.Build(smSc, 0u, "", RayTraceBackend::kCWBVH8);

        CameraParams smCam;
        smCam.position = Point3f(0.0f, 1.3f, 2.3f);
        smCam.lookAt = Point3f(0.0f, 0.45f, -0.3f);
        smCam.up = Vec3f(0.0f, 1.0f, 0.0f);
        smCam.vfovDeg = 48.0f;

        RenderSettings ptSet;
        ptSet.maxDepth = 5;
        ptSet.enableSmsCaustics = false;
        RenderSettings smsSet = ptSet;
        smsSet.enableSmsCaustics = true;

        float lumPt = 0.0f, lumSms = 0.0f;
        std::vector<float> imgPt = renderLinear(smRes, smCam, 64u, 64u, ptSet, 128u, &lumPt);
        std::vector<float> imgSms = renderLinear(smRes, smCam, 64u, 64u, smsSet, 64u, &lumSms);
        mirrorE2ERel = fabsf(lumSms - lumPt) / fmaxf(1e-4f, lumPt);
        mirrorE2ERmse = computeRmse(imgPt, imgSms);
        if (mirrorE2ERel >= 0.06f || mirrorE2ERmse >= 0.06f) {
            std::printf("  [DIAG SMS E2E 1] lumPt=%.5f lumSms=%.5f rel=%.5f rmse=%.5f\n", lumPt,
                        lumSms, mirrorE2ERel, mirrorE2ERmse);
        }
        TEST_ASSERT(!imgPt.empty() && !imgSms.empty() && mirrorE2ERel < 0.06f &&
                        mirrorE2ERmse < 0.06f,
                    "SMS area-light mirror energy parity failed or double-counted");
    }

    // 8. SMS E2E 2: Two-Segment Blocker Occlusion (xDiff -> xSpec blocked, xSpec -> xLight clear)
    float unblockedLum = 0.0f, blockedLum = 0.0f;
    {
        auto buildOcclusionScene = [&](bool addBlocker) -> SceneData {
            SceneData sc;
            uint32_t mFloor = static_cast<uint32_t>(sc.materials.size());
            sc.materials.push_back(MakeMatteMaterial(Vec3f(0.8f, 0.8f, 0.8f)));
            uint32_t mMir = static_cast<uint32_t>(sc.materials.size());
            sc.materials.push_back(MakeMirrorMaterial(Vec3f(1.0f, 1.0f, 1.0f)));
            uint32_t mBlack = static_cast<uint32_t>(sc.materials.size());
            sc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f, 0.0f, 0.0f)));

            AddQuad(sc, Point3f(-2.0f, 0.0f, 2.0f), Point3f(2.0f, 0.0f, 2.0f),
                    Point3f(2.0f, 0.0f, -2.0f), Point3f(-2.0f, 0.0f, -2.0f), mFloor);
            // Overhead flat mirror at y = 1.6 facing -Y
            AddQuad(sc, Point3f(-1.0f, 1.6f, -1.0f), Point3f(1.0f, 1.6f, -1.0f),
                    Point3f(1.0f, 1.6f, 1.0f), Point3f(-1.0f, 1.6f, 1.0f), mMir);
            // Shield flush to floor (y=0..1.5, width [-2.5,2.5]) so direct NEE to z<0.2 floor is 0
            AddQuad(sc, Point3f(-2.5f, 0.0f, 0.2f), Point3f(2.5f, 0.0f, 0.2f),
                    Point3f(2.5f, 1.5f, 0.2f), Point3f(-2.5f, 1.5f, 0.2f), mBlack);
            if (addBlocker) {
                // Horizontal baffle blocking xDiff (y=0, z<0) <-> xSpec (y=1.6) without touching
                // xSpec <-> xLight (z>0.2)
                AddQuad(sc, Point3f(-2.5f, 0.7f, 0.1f), Point3f(2.5f, 0.7f, 0.1f),
                        Point3f(2.5f, 0.7f, -2.2f), Point3f(-2.5f, 0.7f, -2.2f), mBlack);
            }
            GpuPunctualLight pt{};
            pt.type = static_cast<uint32_t>(PunctualLightType::kPoint);
            pt.position = Point3f(0.0f, 0.2f, 0.9f);
            pt.colorIntensity = Vec3f(25.0f, 25.0f, 25.0f);
            sc.punctualLights.push_back(pt);
            return sc;
        };

        CameraParams occCam;
        occCam.position = Point3f(0.0f, 0.35f, -1.2f);
        occCam.lookAt = Point3f(0.0f, 0.0f, -0.35f);
        occCam.up = Vec3f(0.0f, 1.0f, 0.0f);
        occCam.vfovDeg = 35.0f;

        RenderSettings occSet;
        occSet.maxDepth = 3;
        occSet.enableSmsCaustics = true;

        SceneData unblkSc = buildOcclusionScene(false);
        SceneResource unblkRes;
        unblkRes.Build(unblkSc, 0u, "", RayTraceBackend::kCWBVH8);
        renderLinear(unblkRes, occCam, 32u, 32u, occSet, 4u, &unblockedLum);

        SceneData blkSc = buildOcclusionScene(true);
        SceneResource blkRes;
        blkRes.Build(blkSc, 0u, "", RayTraceBackend::kCWBVH8);
        renderLinear(blkRes, occCam, 32u, 32u, occSet, 4u, &blockedLum);
        if (unblockedLum <= 0.02f || blockedLum >= 1e-4f) {
            std::printf("  [DIAG SMS E2E 2] unblockedLum=%.6f blockedLum=%.6f\n", unblockedLum,
                        blockedLum);
        }
        TEST_ASSERT(unblockedLum > 0.02f && blockedLum < 1e-4f,
                    "SMS two-segment visibility leaked through xDiff->xSpec blocker");
    }

    // 9. SMS E2E 3: Point Light + TLAS Mirror + Dispersive Analytic Sphere + Spectral + OptiX
    // Parity
    float causticPtLum = 0.0f, causticSmsLum = 0.0f, optixParityRel = 1.0f;
    {
        SceneData cSc;
        uint32_t mFloor = static_cast<uint32_t>(cSc.materials.size());
        cSc.materials.push_back(MakeMatteMaterial(Vec3f(0.75f, 0.75f, 0.75f)));
        uint32_t mMir = static_cast<uint32_t>(cSc.materials.size());
        cSc.materials.push_back(MakeMirrorMaterial(Vec3f(0.95f, 0.92f, 0.85f)));
        uint32_t mDispGlass = static_cast<uint32_t>(cSc.materials.size());
        GpuMaterial dg = MakeGlassMaterial(Vec3f(1.0f, 1.0f, 1.0f), 1.55f);
        dg.dispersionAbbe = 25.0f;
        cSc.materials.push_back(dg);

        // Static floor mesh + BLAS instanced tilted mirror
        AddQuad(cSc, Point3f(-2.2f, 0.0f, 2.2f), Point3f(2.2f, 0.0f, 2.2f),
                Point3f(2.2f, 0.0f, -2.2f), Point3f(-2.2f, 0.0f, -2.2f), mFloor);
        HostTriangleMesh mirBlas;
        TriGeom tg0{}, tg1{};
        tg0.v0 = Point3f(-0.7f, -0.5f, 0.0f);
        tg0.v1 = Point3f(0.7f, -0.5f, 0.0f);
        tg0.v2 = Point3f(0.7f, 0.5f, 0.0f);
        tg1.v0 = tg0.v0;
        tg1.v1 = tg0.v2;
        tg1.v2 = Point3f(-0.7f, 0.5f, 0.0f);
        TriShading ts0{};
        ts0.n0 = ts0.n1 = ts0.n2 = Normal3f(0.0f, 0.0f, 1.0f);
        ts0.geomNormal = Normal3f(0.0f, 0.0f, 1.0f);
        ts0.matId = mMir;
        ts0.lightId = -1;
        mirBlas.geom.push_back(tg0);
        mirBlas.geom.push_back(tg1);
        mirBlas.shading.push_back(ts0);
        mirBlas.shading.push_back(ts0);
        cSc.blasMeshes.push_back(std::move(mirBlas));
        cSc.instances.push_back(
            HostInstanceDesc{0u, Mat4f::Translate(Vec3f(-0.75f, 0.7f, -0.8f)) *
                                     Mat4f::Rotate(23.0f, Vec3f(0.0f, 1.0f, 0.0f))});

        // Analytic dispersive glass sphere
        cSc.spherePrims.push_back(
            GpuSpherePrim{Point3f(0.55f, 0.45f, -0.15f), 0.35f, mDispGlass, 0u, 0u, 0u});

        GpuPunctualLight pt{};
        pt.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        pt.position = Point3f(0.15f, 2.0f, -0.15f);
        pt.colorIntensity = Vec3f(14.0f, 14.0f, 14.0f);
        cSc.punctualLights.push_back(pt);

        CameraParams cCam;
        cCam.position = Point3f(0.0f, 1.35f, 2.25f);
        cCam.lookAt = Point3f(0.0f, 0.45f, -0.2f);
        cCam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cCam.vfovDeg = 46.0f;

        SceneResource cwRes;
        cwRes.Build(cSc, 0u, "", RayTraceBackend::kCWBVH8);

        RenderSettings ptSet;
        ptSet.maxDepth = 5;
        ptSet.enableSmsCaustics = false;
        RenderSettings smsSet = ptSet;
        smsSet.enableSmsCaustics = true;
        RenderSettings specSet = smsSet;
        specSet.enableSpectral = true;

        std::vector<float> imgOff = renderLinear(cwRes, cCam, 64u, 64u, ptSet, 32u, &causticPtLum);
        std::vector<float> imgSms =
            renderLinear(cwRes, cCam, 64u, 64u, smsSet, 32u, &causticSmsLum);
        float causticSpecLum = 0.0f;
        std::vector<float> imgSpec =
            renderLinear(cwRes, cCam, 64u, 64u, specSet, 32u, &causticSpecLum);

        if (causticSmsLum <= causticPtLum + 0.02f || causticSpecLum <= 0.05f) {
            std::printf("  [DIAG SMS E2E 3] ptLum=%.5f smsLum=%.5f specLum=%.5f specPrims=%u\n",
                        causticPtLum, causticSmsLum, causticSpecLum, cwRes.SpecularPrimCount());
        }
        TEST_ASSERT(!imgOff.empty() && !imgSms.empty() && !imgSpec.empty() &&
                        causticSmsLum > causticPtLum + 0.02f && causticSpecLum > 0.05f,
                    "Point-light TLAS mirror + analytic sphere SMS caustic failed");

        SceneResource oxRes;
        oxRes.Build(cSc, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(oxRes.UsingOptix(), "OptiX must be active for SMS parity oracle");
        float lumOx = 0.0f;
        std::vector<float> imgOx = renderLinear(oxRes, cCam, 64u, 64u, smsSet, 32u, &lumOx);
        optixParityRel = fabsf(lumOx - causticSmsLum) / fmaxf(1e-4f, causticSmsLum);
        float rmseOx = computeRmse(imgSms, imgOx);
        TEST_ASSERT(!imgOx.empty() && optixParityRel < 0.05f && rmseOx < 0.05f,
                    "OptiX vs CWBVH8 SMS parity failed");
    }

    std::printf("[PASS] TestP15PathGuidingAndSmsProductionOracle (rmseOff=%.4f->rmseOn=%.4f, "
                "areaRel=%.4f, blk=%.5f, caustic=+%.3f, oxRel=%.4f)\n",
                rmseGOff, rmseGOn, mirrorE2ERel, blockedLum, causticSmsLum - causticPtLum,
                optixParityRel);
    return true;
}

bool TestP16QmcFiltersAndAdaptiveOracle() {
    auto computeRmse = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        if (a.size() != b.size() || a.empty()) return 1e9f;
        float err = 0.0f;
        for (size_t i = 0u; i < a.size(); ++i) {
            float d = Clamp(a[i], 0.0f, 8.0f) - Clamp(b[i], 0.0f, 8.0f);
            err += d * d;
        }
        return sqrtf(err / static_cast<float>(a.size()));
    };

    auto computeBox2x2Rmse = [](const std::vector<float>& a, const std::vector<float>& b,
                                uint32_t w, uint32_t h) -> float {
        uint32_t bw = w / 2u;
        uint32_t bh = h / 2u;
        if (bw == 0u || bh == 0u) return 1e9f;
        float err = 0.0f;
        uint32_t cnt = 0u;
        for (uint32_t by = 0u; by < bh; ++by) {
            for (uint32_t bx = 0u; bx < bw; ++bx) {
                for (uint32_t c = 0u; c < 3u; ++c) {
                    float va = 0.0f;
                    float vb = 0.0f;
                    for (uint32_t dy = 0u; dy < 2u; ++dy) {
                        for (uint32_t dx = 0u; dx < 2u; ++dx) {
                            uint32_t idx = ((by * 2u + dy) * w + (bx * 2u + dx)) * 3u + c;
                            va += Clamp(a[idx], 0.0f, 8.0f);
                            vb += Clamp(b[idx], 0.0f, 8.0f);
                        }
                    }
                    float diff = 0.25f * (va - vb);
                    err += diff * diff;
                    ++cnt;
                }
            }
        }
        return sqrtf(err / static_cast<float>(cnt));
    };

    auto renderLinear = [&](const SceneResource& res, const CameraParams& cam, uint32_t w,
                            uint32_t h, RenderSettings set, uint32_t spp,
                            float* meanLumOut = nullptr,
                            SampleStats* stOut = nullptr) -> std::vector<float> {
        set.targetSpp = spp;
        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        SampleStats st = integ.RenderSamples(res, cam, set, spp);
        integ.ResolveAOVs();
        if (stOut != nullptr) *stOut = st;
        std::vector<float> lin = integ.Film().linearColor.DownloadVector();
        if (meanLumOut != nullptr) {
            float sum = 0.0f;
            for (uint32_t i = 0u; i < w * h; ++i) {
                Vec3f c(lin[i * 3u], lin[i * 3u + 1u], lin[i * 3u + 2u]);
                if (!IsFinite(c)) return {};
                sum += Luminance(c);
            }
            *meanLumOut = sum / static_cast<float>(w * h);
        }
        return lin;
    };

    // Host 256D Sobol, blue-noise, and pixel-filter math live in test_host.
    // 1. White-Field Filter Conservation + High-Freq Mitchell vs Gaussian Comparison
    {
        SceneData whiteSc;
        whiteSc.enableSky = false;
        HostEnvMap whiteEnv;
        whiteEnv.width = 8u;
        whiteEnv.height = 4u;
        whiteEnv.rgbaFloat.assign(8u * 4u * 4u, 1.0f);
        whiteSc.SetPrimaryEnvMap(std::move(whiteEnv));
        SceneResource whiteRes;
        whiteRes.Build(whiteSc, 0u, "", RayTraceBackend::kCWBVH8);

        const PixelFilterType fTypes[4] = {PixelFilterType::kBox, PixelFilterType::kGaussian,
                                           PixelFilterType::kMitchell,
                                           PixelFilterType::kBlackmanHarris};
        for (int fi = 0; fi < 4; ++fi) {
            RenderSettings fs;
            fs.maxDepth = 1;
            fs.pixelFilter = fTypes[fi];
            fs.filterRadius = (fTypes[fi] == PixelFilterType::kMitchell)
                                  ? 2.0f
                                  : ((fTypes[fi] == PixelFilterType::kBox) ? 0.5f : 1.5f);
            std::vector<float> img =
                renderLinear(whiteRes, whiteSc.ActiveCamera(), 32u, 32u, fs, 16u);
            float maxBias = 0.0f;
            for (float v : img)
                maxBias = fmaxf(maxBias, fabsf(v - 1.0f));
            TEST_ASSERT(maxBias < 2e-3f, "Constant white-field filter conservation biased");
        }

        // High-frequency checkerboard edge test (64x64 @ 16 spp) comparing Gaussian vs Mitchell
        SceneData chkSc;
        uint32_t mWhite = static_cast<uint32_t>(chkSc.materials.size());
        chkSc.materials.push_back(MakeMatteMaterial(Vec3f(0.95f, 0.95f, 0.95f)));
        uint32_t mDark = static_cast<uint32_t>(chkSc.materials.size());
        chkSc.materials.push_back(MakeMatteMaterial(Vec3f(0.05f, 0.05f, 0.05f)));
        uint32_t mEmit = static_cast<uint32_t>(chkSc.materials.size());
        chkSc.materials.push_back(MakeMatteMaterial(Vec3f(1.0f, 1.0f, 1.0f)));
        constexpr int kTiles = 72;
        float span = 3.6f;
        float step = span / static_cast<float>(kTiles);
        for (int tz = 0; tz < kTiles; ++tz) {
            for (int tx = 0; tx < kTiles; ++tx) {
                float x0 = -1.8f + static_cast<float>(tx) * step;
                float z0 = -1.8f + static_cast<float>(tz) * step;
                uint32_t matIdx = ((tx + tz) & 1) ? mWhite : mDark;
                AddQuad(chkSc, Point3f(x0, 0.0f, z0 + step), Point3f(x0 + step, 0.0f, z0 + step),
                        Point3f(x0 + step, 0.0f, z0), Point3f(x0, 0.0f, z0), matIdx);
            }
        }
        chkSc.enableSky = false;
        // Downward-facing (-Y) ceiling area light illuminating the checkerboard
        AddQuad(chkSc, Point3f(-2.5f, 3.0f, -2.5f), Point3f(2.5f, 3.0f, -2.5f),
                Point3f(2.5f, 3.0f, 2.5f), Point3f(-2.5f, 3.0f, 2.5f), mEmit,
                Vec3f(3.0f, 3.0f, 3.0f));
        CameraParams chkCam;
        chkCam.position = Point3f(0.0f, 1.25f, 1.95f);
        chkCam.lookAt = Point3f(0.0f, 0.0f, -0.25f);
        chkCam.up = Vec3f(0.0f, 1.0f, 0.0f);
        chkCam.vfovDeg = 48.0f;

        SceneResource chkRes;
        chkRes.Build(chkSc, 0u, "", RayTraceBackend::kCWBVH8);

        RenderSettings gaussSet;
        gaussSet.maxDepth = 2;
        gaussSet.pixelFilter = PixelFilterType::kGaussian;
        gaussSet.filterRadius = 1.5f;
        RenderSettings mitchellSet = gaussSet;
        mitchellSet.pixelFilter = PixelFilterType::kMitchell;
        mitchellSet.filterRadius = 2.0f;

        std::vector<float> fGauss = renderLinear(chkRes, chkCam, 64u, 64u, gaussSet, 16u);
        std::vector<float> fMitchell = renderLinear(chkRes, chkCam, 64u, 64u, mitchellSet, 16u);
        float filterDiff = computeRmse(fGauss, fMitchell);
        TEST_ASSERT(filterDiff > 0.01f,
                    "Mitchell negative lobes produced negligible filter difference");
    }

    // 2. E2E Sampler & Adaptive Sampling Oracles on Cornell Box (96x96)
    float rmseIndepBox = 0.0f;
    float rmseSobolBox = 0.0f;
    float rmseZSobolBox = 0.0f;
    float adaptRmse = 0.0f;
    float adaptRayFrac = 1.0f;
    uint32_t falseBlackPinholes = 0u;
    {
        constexpr uint32_t kAW = 96u;
        constexpr uint32_t kAH = 96u;
        constexpr uint32_t kASpp = 128u;
        SceneData sd = CreateBuiltinScene(BuiltinSceneId::kCornell);
        SceneResource res;
        res.Build(sd, 0u, "", RayTraceBackend::kCWBVH8);

        RenderSettings refSet;
        refSet.maxDepth = 5;
        refSet.samplerType = SamplerType::kZSobol;
        std::vector<float> imgRef = renderLinear(res, sd.ActiveCamera(), kAW, kAH, refSet, kASpp);

        RenderSettings smpSet = refSet;
        smpSet.samplerType = SamplerType::kIndependent;
        std::vector<float> imgIndep = renderLinear(res, sd.ActiveCamera(), kAW, kAH, smpSet, 4u);
        smpSet.samplerType = SamplerType::kOwenSobol;
        std::vector<float> imgSobol = renderLinear(res, sd.ActiveCamera(), kAW, kAH, smpSet, 4u);
        smpSet.samplerType = SamplerType::kZSobol;
        std::vector<float> imgZSobol = renderLinear(res, sd.ActiveCamera(), kAW, kAH, smpSet, 4u);

        rmseIndepBox = computeBox2x2Rmse(imgRef, imgIndep, kAW, kAH);
        rmseSobolBox = computeBox2x2Rmse(imgRef, imgSobol, kAW, kAH);
        rmseZSobolBox = computeBox2x2Rmse(imgRef, imgZSobol, kAW, kAH);
        TEST_ASSERT(rmseZSobolBox < rmseIndepBox && rmseZSobolBox < rmseSobolBox,
                    "ZSobol failed E2E 2x2 filtered error reduction vs Independent/OwenSobol");

        // Adaptive vs Uniform 128 SPP (with ReSTIR DI + indirectClamp)
        RenderSettings adRefSet = refSet;
        adRefSet.indirectClamp = 10.0f;
        adRefSet.enableRestirDI = true;
        SampleStats refSt{};
        std::vector<float> adRef =
            renderLinear(res, sd.ActiveCamera(), kAW, kAH, adRefSet, kASpp, nullptr, &refSt);

        RenderSettings adSet = adRefSet;
        adSet.adaptiveThreshold = 0.05f;
        adSet.adaptiveMinSpp = 8u;
        adSet.targetSpp = kASpp;
        WavefrontIntegrator adInteg;
        adInteg.Initialize(kAW, kAH);
        SampleStats adaptSt = adInteg.RenderSamples(res, sd.ActiveCamera(), adSet, kASpp);
        adInteg.ResolveAOVs();
        std::vector<float> adCol = adInteg.Film().linearColor.DownloadVector();
        adaptRmse = computeRmse(adRef, adCol);
        adaptRayFrac = static_cast<float>(adaptSt.raysTraced) /
                       fmaxf(1.0f, static_cast<float>(refSt.raysTraced));
        for (uint32_t i = 0u; i < kAW * kAH; ++i) {
            float rLum = Luminance(Vec3f(adRef[i * 3u], adRef[i * 3u + 1u], adRef[i * 3u + 2u]));
            float aLum = Luminance(Vec3f(adCol[i * 3u], adCol[i * 3u + 1u], adCol[i * 3u + 2u]));
            if (rLum > 0.03f && aLum < 0.004f) {
                ++falseBlackPinholes;
            }
        }
        TEST_ASSERT(adaptSt.convergedPixels > 1200u && adaptRayFrac < 0.85f && adaptRmse < 0.04f &&
                        falseBlackPinholes <= 2u,
                    "Adaptive 96x96 Cornell failed ray reduction, pinhole check, or RMSE parity");
    }

    // 5. Adaptive Early-Exit + Tiled Adaptive + Dark-Pixel Anti-False-Convergence
    uint32_t earlyExitSpp = 64u;
    {
        // Early exit on bright flat scene
        SceneData flatSc;
        flatSc.enableSky = false;
        HostEnvMap flatEnv;
        flatEnv.width = 8u;
        flatEnv.height = 4u;
        flatEnv.rgbaFloat.assign(8u * 4u * 4u, 0.8f);
        flatSc.SetPrimaryEnvMap(std::move(flatEnv));
        SceneResource flatRes;
        flatRes.Build(flatSc, 0u, "", RayTraceBackend::kCWBVH8);

        WavefrontIntegrator earlyInteg;
        earlyInteg.Initialize(64u, 64u);
        RenderSettings earlySet;
        earlySet.maxDepth = 1;
        earlySet.adaptiveThreshold = 0.05f;
        earlySet.adaptiveMinSpp = 4u;
        earlySet.targetSpp = 64u;
        SampleStats earlySt =
            earlyInteg.RenderSamples(flatRes, flatSc.ActiveCamera(), earlySet, 64u);
        earlyExitSpp = earlySt.completedSamples;
        TEST_ASSERT(earlySt.allConverged && earlySt.completedSamples < 64u,
                    "Adaptive early-exit failed to terminate before 64 SPP budget");

        // Tier 3 Tiled Adaptive (2x2 tiles of 32x32 on 64x64 Cornell)
        SceneData sd = CreateBuiltinScene(BuiltinSceneId::kCornell);
        SceneResource res;
        res.Build(sd, 0u, "", RayTraceBackend::kCWBVH8);
        RenderSettings tileBase;
        tileBase.maxDepth = 4;
        tileBase.targetSpp = 16u;
        RenderSettings tileAdapt = tileBase;
        tileAdapt.adaptiveThreshold = 0.03f;
        tileAdapt.adaptiveMinSpp = 4u;

        WavefrontIntegrator tBaseInteg, tAdaptInteg;
        tBaseInteg.Initialize(64u, 64u);
        tAdaptInteg.Initialize(64u, 64u);
        uint64_t baseTileRays = 0ull;
        uint64_t adaptTileRays = 0ull;
        for (uint32_t s = 0u; s < 16u; ++s) {
            for (uint32_t ty = 0u; ty < 64u; ty += 32u) {
                for (uint32_t tx = 0u; tx < 64u; tx += 32u) {
                    RenderTile tl{tx, ty, 32u, 32u};
                    baseTileRays +=
                        tBaseInteg
                            .RenderTileBounceRange(res, sd.ActiveCamera(), tileBase, tl, s, 0, 4)
                            .raysTraced;
                    adaptTileRays +=
                        tAdaptInteg
                            .RenderTileBounceRange(res, sd.ActiveCamera(), tileAdapt, tl, s, 0, 4)
                            .raysTraced;
                }
            }
            tBaseInteg.SetCompletedSampleCount(s + 1u);
            tAdaptInteg.SetCompletedSampleCount(s + 1u);
        }
        tBaseInteg.ResolveAOVs();
        tAdaptInteg.ResolveAOVs();
        std::vector<float> bCol = tBaseInteg.Film().linearColor.DownloadVector();
        std::vector<float> aCol = tAdaptInteg.Film().linearColor.DownloadVector();
        float bLum = 0.0f;
        float aLum = 0.0f;
        for (uint32_t i = 0u; i < 64u * 64u; ++i) {
            bLum += Luminance(Vec3f(bCol[i * 3u], bCol[i * 3u + 1u], bCol[i * 3u + 2u]));
            aLum += Luminance(Vec3f(aCol[i * 3u], aCol[i * 3u + 1u], aCol[i * 3u + 2u]));
        }
        bLum /= static_cast<float>(64u * 64u);
        aLum /= static_cast<float>(64u * 64u);
        TEST_ASSERT(adaptTileRays < baseTileRays && fabsf(aLum - bLum) < 0.03f,
                    "Tier 3 tiled adaptive sampling failed ray reduction or luminance parity");

        // Dark-pixel anti-false-convergence: hit zero-albedo surface must not converge at n=4
        SceneData darkSc;
        uint32_t mBlack = static_cast<uint32_t>(darkSc.materials.size());
        darkSc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f, 0.0f, 0.0f)));
        AddQuad(darkSc, Point3f(-2.0f, -2.0f, 0.0f), Point3f(2.0f, -2.0f, 0.0f),
                Point3f(2.0f, 2.0f, 0.0f), Point3f(-2.0f, 2.0f, 0.0f), mBlack);
        darkSc.ActiveCamera().position = Point3f(0.0f, 0.0f, 3.0f);
        darkSc.ActiveCamera().lookAt = Point3f(0.0f, 0.0f, 0.0f);
        SceneResource darkRes;
        darkRes.Build(darkSc, 0u, "", RayTraceBackend::kCWBVH8);
        WavefrontIntegrator darkInteg;
        darkInteg.Initialize(32u, 32u);
        RenderSettings darkSet;
        darkSet.maxDepth = 2;
        darkSet.adaptiveThreshold = 0.02f;
        darkSet.adaptiveMinSpp = 4u;
        SampleStats darkSt = darkInteg.RenderSamples(darkRes, darkSc.ActiveCamera(), darkSet, 4u);
        TEST_ASSERT(darkSt.convergedPixels == 0u,
                    "Dark hit pixels falsely converged at minSpp=4 before 16-sample floor");
    }

    std::printf("[PASS] TestP16QmcFiltersAndAdaptiveOracle (box2x2=%.4f<%.4f/%.4f, adRays=%.0f%%, "
                "adRmse=%.4f, pinholes=%u, earlyExit=%u/64)\n",
                rmseZSobolBox, rmseSobolBox, rmseIndepBox, 100.0f * adaptRayFrac, adaptRmse,
                falseBlackPinholes, earlyExitSpp);
    return true;
}

bool TestGpuBsdfSpectralMatrixOracle() {
    constexpr uint32_t kW = 16u;
    constexpr uint32_t kH = 16u;
    constexpr uint32_t kSpp = 32u;
    WavefrontIntegrator sharedInteg;
    sharedInteg.Initialize(kW, kH);

    auto renderMeanAndCheck = [&](const SceneResource& res, const CameraParams& cam, bool spectral,
                                  Vec3f* albedoCenterOut = nullptr) -> Vec3f {
        sharedInteg.ResetFilm();
        RenderSettings s;
        s.maxDepth = 6;
        s.rrStartDepth = 4;
        s.enableSpectral = spectral;
        s.enableRestirDI = false;
        s.enableRestirGI = false;
        sharedInteg.RenderSamples(res, cam, s, kSpp);
        sharedInteg.ResolveAOVs();
        std::vector<float> lin = sharedInteg.Film().linearColor.DownloadVector();
        float sr = 0.0f;
        float sg = 0.0f;
        float sb = 0.0f;
        for (uint32_t i = 0u; i < kW * kH; ++i) {
            Vec3f c(lin[i * 3u + 0u], lin[i * 3u + 1u], lin[i * 3u + 2u]);
            if (!IsFinite(c) || c.x < -1e-4f || c.y < -1e-4f || c.z < -1e-4f) {
                return Vec3f(-1.0f);
            }
            sr += c.x;
            sg += c.y;
            sb += c.z;
        }
        if (albedoCenterOut != nullptr) {
            std::vector<float> alb = sharedInteg.Film().linearAlbedo.DownloadVector();
            uint32_t cPix = (kH / 2u) * kW + (kW / 2u);
            *albedoCenterOut = Vec3f(alb[cPix * 3u + 0u], alb[cPix * 3u + 1u], alb[cPix * 3u + 2u]);
        }
        float invN = 1.0f / static_cast<float>(kW * kH);
        return Vec3f(sr * invN, sg * invN, sb * invN);
    };

    auto makeSphereScene = [](const std::vector<GpuMaterial>& mats,
                              const std::vector<GpuMaterialExt>& exts,
                              uint32_t sphereMatId) -> SceneData {
        SceneData sc;
        sc.materials = mats;
        sc.materialExt = exts;
        for (size_t i = 0; i < sc.materials.size(); ++i) {
            if (i < sc.materialExt.size() && MaterialExtHasNonDefault(sc.materialExt[i])) {
                sc.materials[i].flags |= kMatFlagHasExt;
            }
        }
        AddSphere(sc, Point3f(0.0f, 0.0f, 0.0f), 1.0f, sphereMatId, 16u, 24u);
        HostEnvMap sphereEnv;
        sphereEnv.width = 4u;
        sphereEnv.height = 2u;
        sphereEnv.rgbaFloat.assign(4u * 2u * 4u, 1.0f);
        sc.SetPrimaryEnvMap(std::move(sphereEnv));
        sc.ActiveCamera().position = Point3f(0.0f, 0.0f, 2.4f);
        sc.ActiveCamera().lookAt = Point3f(0.0f, 0.0f, 0.0f);
        sc.ActiveCamera().vfovDeg = 42.0f;
        return sc;
    };

    auto defaultExt = []() -> GpuMaterialExt {
        GpuMaterialExt e{};
        InitDefaultMaterialExt(&e);
        return e;
    };

    struct GpuParityCase {
        const char* name;
        std::vector<GpuMaterial> mats;
        std::vector<GpuMaterialExt> exts;
        uint32_t sphereMatId;
        float maxChanDiff;
    };

    std::vector<GpuParityCase> cases;

    // Every single MaterialType (12 sphere types + kInterface checked separately below)
    cases.push_back({"kMatte",
                     {MakeMatteMaterial(Vec3f(0.75f, 0.30f, 0.20f), 0.4f)},
                     {defaultExt()},
                     0u,
                     0.05f});
    cases.push_back(
        {"kMirror", {MakeMirrorMaterial(Vec3f(0.85f, 0.70f, 0.55f))}, {defaultExt()}, 0u, 0.05f});
    cases.push_back({"kGlass",
                     {MakeGlassMaterial(Vec3f(0.85f, 0.92f, 0.80f), 1.5f, 0.35f)},
                     {defaultExt()},
                     0u,
                     0.06f});
    cases.push_back(
        {"kMetal",
         {MakeMetalMaterial(Vec3f(0.18f, 0.42f, 1.37f), Vec3f(3.42f, 2.35f, 1.77f), 0.25f)},
         {defaultExt()},
         0u,
         0.06f});
    cases.push_back({"kPlastic",
                     {MakePlasticMaterial(Vec3f(0.25f, 0.65f, 0.35f), Vec3f(0.9f), 0.30f)},
                     {defaultExt()},
                     0u,
                     0.06f});
    cases.push_back(
        {"kTranslucent",
         {MakeTranslucentMaterial(Vec3f(0.45f, 0.25f, 0.20f), Vec3f(0.20f, 0.45f, 0.30f))},
         {defaultExt()},
         0u,
         0.06f});
    cases.push_back({"kSubstrate",
                     {MakeSubstrateMaterial(Vec3f(0.60f, 0.25f, 0.55f), Vec3f(0.8f), 0.35f)},
                     {defaultExt()},
                     0u,
                     0.06f});
    cases.push_back(
        {"kSubsurface",
         {MakeSubsurfaceMaterial(Vec3f(0.80f, 0.45f, 0.35f), Vec3f(0.15f, 0.08f, 0.06f))},
         {defaultExt()},
         0u,
         0.08f});
    cases.push_back(
        {"kHair", {MakeHairMaterial(0.4f, 0.5f, 0.30f, 0.30f)}, {defaultExt()}, 0u, 0.08f});
    cases.push_back({"kLayered",
                     {MakeMatteMaterial(Vec3f(0.70f, 0.25f, 0.20f), 0.2f),
                      MakeLayeredMaterial(0u, 1.5f, 0.15f, 0.1f)},
                     {defaultExt(), defaultExt()},
                     1u,
                     0.08f});

    // kPrincipled Uber grid on GPU
    {
        GpuMaterial mDiel = MakePrincipledMaterial(Vec3f(0.25f, 0.55f, 0.80f), 0.0f, 0.40f);
        cases.push_back({"kPrincipled(diel)", {mDiel}, {defaultExt()}, 0u, 0.06f});

        GpuMaterial mMet = MakePrincipledMaterial(Vec3f(0.85f, 0.60f, 0.25f), 1.0f, 0.35f);
        cases.push_back({"kPrincipled(metal)", {mMet}, {defaultExt()}, 0u, 0.06f});

        GpuMaterial mGlass = MakePrincipledMaterial(Vec3f(0.80f, 0.90f, 0.85f), 0.0f, 0.35f);
        GpuMaterialExt eGlass = defaultExt();
        eGlass.transmissionWeight = 0.9f;
        cases.push_back({"kPrincipled(glass)", {mGlass}, {eGlass}, 0u, 0.07f});

        GpuMaterial mThinSss = MakePrincipledMaterial(Vec3f(0.75f, 0.50f, 0.35f), 0.0f, 0.40f);
        mThinSss.flags |= kMatFlagThinWalled;
        GpuMaterialExt eThinSss = defaultExt();
        eThinSss.transmissionWeight = 0.5f;
        eThinSss.subsurfaceWeight = 0.5f;
        cases.push_back({"kPrincipled(thin+glass+sss)", {mThinSss}, {eThinSss}, 0u, 0.07f});

        GpuMaterial mMetGlass = MakePrincipledMaterial(Vec3f(0.70f, 0.80f, 0.55f), 0.5f, 0.40f);
        GpuMaterialExt eMetGlass = defaultExt();
        eMetGlass.transmissionWeight = 0.5f;
        cases.push_back({"kPrincipled(metal+glass)", {mMetGlass}, {eMetGlass}, 0u, 0.07f});
    }

    // kMix over kMatte, kMetal, kPlastic, kSubstrate, kGlass, kMirror, kPrincipled
    auto addMixCase = [&](const char* name, const GpuMaterial& a, const GpuMaterial& b, float tol) {
        GpuMaterialExt eMix = defaultExt();
        eMix.mixAmount = 0.5f;
        eMix.mixMatId0 = 0u;
        eMix.mixMatId1 = 1u;
        cases.push_back(
            {name, {a, b, MakeMixMaterial()}, {defaultExt(), defaultExt(), eMix}, 2u, tol});
    };
    addMixCase("kMix(kMatte,kMetal)", MakeMatteMaterial(Vec3f(0.20f, 0.35f, 0.80f), 0.25f),
               MakeMetalMaterial(Vec3f(0.18f, 0.42f, 1.37f), Vec3f(3.42f, 2.35f, 1.77f), 0.2f),
               0.06f);
    addMixCase("kMix(kPlastic,kSubstrate)",
               MakePlasticMaterial(Vec3f(0.75f, 0.30f, 0.25f), Vec3f(0.9f), 0.3f),
               MakeSubstrateMaterial(Vec3f(0.25f, 0.70f, 0.40f), Vec3f(0.8f), 0.35f), 0.06f);
    addMixCase("kMix(kGlass,kMirror)", MakeGlassMaterial(Vec3f(0.85f, 0.90f, 0.80f), 1.5f, 0.30f),
               MakeMirrorMaterial(Vec3f(0.90f, 0.75f, 0.60f)), 0.07f);
    addMixCase("kMix(kPrincipled,kMatte)",
               MakePrincipledMaterial(Vec3f(0.75f, 0.55f, 0.25f), 0.6f, 0.35f),
               MakeMatteMaterial(Vec3f(0.25f, 0.65f, 0.55f), 0.4f), 0.06f);

    float worstDiff = 0.0f;
    for (const auto& c : cases) {
        SceneData sc = makeSphereScene(c.mats, c.exts, c.sphereMatId);
        SceneResource res;
        res.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        Vec3f rgbMean = renderMeanAndCheck(res, sc.ActiveCamera(), false);
        Vec3f specMean = renderMeanAndCheck(res, sc.ActiveCamera(), true);
        if (rgbMean.x < 0.0f || specMean.x < 0.0f) {
            std::fprintf(stderr, "FAIL: TestGpuBsdfSpectralMatrixOracle '%s' non-finite pixel\n",
                         c.name);
            return false;
        }
        float diff = MaxComponent(Abs(rgbMean - specMean));
        if (diff > worstDiff) worstDiff = diff;
        if (diff > c.maxChanDiff) {
            std::fprintf(stderr,
                         "FAIL: TestGpuBsdfSpectralMatrixOracle '%s' RGB=(%.3f,%.3f,%.3f) vs "
                         "Spec=(%.3f,%.3f,%.3f) diff=%.4f > %.4f\n",
                         c.name, rgbMean.x, rgbMean.y, rgbMean.z, specMean.x, specMean.y,
                         specMean.z, diff, c.maxChanDiff);
            return false;
        }
    }

    // kInterface RGB vs Spectral + AOV pass-through parity
    {
        SceneData ifSc;
        ifSc.materials.push_back(MakeMatteMaterial(Vec3f(0.75f, 0.30f, 0.25f)));
        ifSc.materials.push_back(MakeInterfaceMaterial());
        AddQuad(ifSc, Point3f(-2.0f, -2.0f, 0.0f), Point3f(2.0f, -2.0f, 0.0f),
                Point3f(2.0f, 2.0f, 0.0f), Point3f(-2.0f, 2.0f, 0.0f), 0u);
        AddQuad(ifSc, Point3f(-2.0f, -2.0f, 1.0f), Point3f(2.0f, -2.0f, 1.0f),
                Point3f(2.0f, 2.0f, 1.0f), Point3f(-2.0f, 2.0f, 1.0f), 1u);
        HostEnvMap ifEnv;
        ifEnv.width = 4u;
        ifEnv.height = 2u;
        ifEnv.rgbaFloat.assign(4u * 2u * 4u, 1.0f);
        ifSc.SetPrimaryEnvMap(std::move(ifEnv));
        ifSc.ActiveCamera().position = Point3f(0.0f, 0.0f, 3.0f);
        ifSc.ActiveCamera().lookAt = Point3f(0.0f, 0.0f, 0.0f);
        ifSc.ActiveCamera().vfovDeg = 40.0f;
        SceneResource ifRes;
        ifRes.Build(ifSc, 0u, "", RayTraceBackend::kCWBVH8);
        Vec3f albRgb(0.0f);
        Vec3f albSpec(0.0f);
        Vec3f rgbMean = renderMeanAndCheck(ifRes, ifSc.ActiveCamera(), false, &albRgb);
        Vec3f specMean = renderMeanAndCheck(ifRes, ifSc.ActiveCamera(), true, &albSpec);
        TEST_ASSERT(rgbMean.x >= 0.0f && specMean.x >= 0.0f,
                    "kInterface GPU matrix render produced non-finite pixel");
        TEST_ASSERT(MaxComponent(Abs(rgbMean - specMean)) < 0.05f,
                    "kInterface GPU spectral vs RGB radiance mismatch");
        TEST_ASSERT(MaxComponent(Abs(albRgb - Vec3f(0.75f, 0.30f, 0.25f))) < 0.02f &&
                        MaxComponent(Abs(albSpec - Vec3f(0.75f, 0.30f, 0.25f))) < 0.02f,
                    "kInterface GPU primary albedo AOV mismatch");
    }

    std::printf("[PASS] TestGpuBsdfSpectralMatrixOracle (cases=%zu+interface, worstDiff=%.4f)\n",
                cases.size(), worstDiff);
    return true;
}

bool TestP22Slice4SssGpuOracle() {
    auto makeWhiteEnv = [](SceneData* sc) {
        HostEnvMap env;
        env.width = 4u;
        env.height = 2u;
        env.rgbaFloat.assign(4u * 2u * 4u, 1.0f);
        sc->SetPrimaryEnvMap(std::move(env));
    };

    auto renderCenterRgb = [](const SceneData& sc, const CameraParams& cam,
                              const RenderSettings& settings, RayTraceBackend be, uint32_t spp,
                              uint32_t w = 32u, uint32_t h = 32u,
                              std::vector<float>* outImg = nullptr) -> Vec3f {
        SceneResource res;
        res.Build(sc, 0u, "", be);
        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        integ.RenderSamples(res, cam, settings, spp);
        integ.ResolveAOVs();
        std::vector<float> col = integ.Film().linearColor.DownloadVector();
        if (outImg != nullptr) *outImg = col;
        Vec3f acc(0.0f);
        uint32_t cnt = 0u;
        uint32_t x0 = w / 3u;
        uint32_t x1 = (w * 2u) / 3u;
        uint32_t y0 = h / 3u;
        uint32_t y1 = (h * 2u) / 3u;
        for (uint32_t y = 0u; y < h; ++y) {
            for (uint32_t x = 0u; x < w; ++x) {
                size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
                Vec3f c(col[idx], col[idx + 1u], col[idx + 2u]);
                if (!IsFinite(c)) return Vec3f(-1.0f);
                if (x >= x0 && x < x1 && y >= y0 && y < y1) {
                    acc += c;
                    ++cnt;
                }
            }
        }
        return (cnt > 0u) ? (acc / static_cast<float>(cnt)) : Vec3f(0.0f);
    };

    // -----------------------------------------------------------------------
    // (a) Embedded-object isolation (CWBVH8 & OptiX):
    //     White SSS box (objId=1) with embedded pure-red matte sphere (objId=2)
    //     right behind the front face -> front face must stay neutral white!
    // -----------------------------------------------------------------------
    Vec3f isoCwbvh(0.0f);
    Vec3f isoOptix(0.0f);
    float isoNeutralCwbvh = 0.0f;
    float isoNeutralOptix = 0.0f;
    {
        SceneData sc;
        GpuMaterial mSss = MakeSubsurfaceMaterial(Vec3f(0.95f), Vec3f(0.15f), 1.35f, 0.0f);
        mSss.roughness = 0.15f;
        mSss.roughnessV = 0.15f;
        GpuMaterial mRed = MakeMatteMaterial(Vec3f(1.0f, 0.0f, 0.0f));
        sc.materials.push_back(mSss);
        sc.materials.push_back(mRed);

        AddBox(sc, Point3f(-0.8f, -0.8f, -0.8f), Point3f(0.8f, 0.8f, 0.8f), Point3f(0.0f), 0.0f,
               0u);
        size_t boxTriEnd = sc.mesh.shading.size();
        for (size_t i = 0u; i < boxTriEnd; ++i)
            sc.mesh.shading[i].objectId = 1u;

        AddSphere(sc, Point3f(0.0f, 0.0f, 0.55f), 0.22f, 1u, 16, 8);
        for (size_t i = boxTriEnd; i < sc.mesh.shading.size(); ++i) {
            sc.mesh.shading[i].objectId = 2u;
        }
        makeWhiteEnv(&sc);

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.0f, 2.3f);
        cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        cam.vfovDeg = 36.0f;

        RenderSettings settings;
        settings.maxDepth = 6;
        settings.sssMaxSteps = 128;

        isoCwbvh = renderCenterRgb(sc, cam, settings, RayTraceBackend::kCWBVH8, 16u);
        TEST_ASSERT(isoCwbvh.x >= 0.0f && Luminance(isoCwbvh) > 0.30f,
                    "CWBVH8 SSS embedded-object render failed or too dark");
        isoNeutralCwbvh = fabsf(isoCwbvh.x - isoCwbvh.z) / fmaxf(1e-4f, isoCwbvh.y);
        if (isoNeutralCwbvh >= 0.05f) {
            std::fprintf(stderr,
                         "FAIL: CWBVH8 SSS objectId bleed RGB=(%.4f,%.4f,%.4f) neutral=%.4f\n",
                         isoCwbvh.x, isoCwbvh.y, isoCwbvh.z, isoNeutralCwbvh);
            return false;
        }

#if !defined(PBRT_HAS_OPTIX)
        TEST_ASSERT(false, "OptiX support is required for SSS objectId isolation parity");
#else
        TEST_ASSERT(OptixBackend::IsAvailable(), "OptiX runtime must be available");
        {
            isoOptix = renderCenterRgb(sc, cam, settings, RayTraceBackend::kOptiX, 16u);
            TEST_ASSERT(isoOptix.x >= 0.0f && Luminance(isoOptix) > 0.30f,
                        "OptiX SSS embedded-object render failed or too dark");
            isoNeutralOptix = fabsf(isoOptix.x - isoOptix.z) / fmaxf(1e-4f, isoOptix.y);
            float parityDiff = MaxComponent(Abs(isoOptix - isoCwbvh));
            if (isoNeutralOptix >= 0.05f || parityDiff >= 0.08f) {
                std::fprintf(stderr,
                             "FAIL: OptiX SSS objectId isolation/parity optix=(%.4f,%.4f,%.4f) "
                             "cwbvh=(%.4f,%.4f,%.4f) neutral=%.4f diff=%.4f\n",
                             isoOptix.x, isoOptix.y, isoOptix.z, isoCwbvh.x, isoCwbvh.y, isoCwbvh.z,
                             isoNeutralOptix, parityDiff);
                return false;
            }
        }
#endif
    }

    // -----------------------------------------------------------------------
    // (b) Textured SSS exit & spectral parity (albedoTexId + sssMfpTexId)
    // -----------------------------------------------------------------------
    float texContrastRatio = 0.0f;
    float specDiff = 0.0f;
    {
        SceneData sc;
        HostTexture albTex = MakeCheckerTexture(32u, 32u, Vec3f(0.95f, 0.85f, 0.75f),
                                                Vec3f(0.15f, 0.12f, 0.10f), 2.0f, 2.0f);
        HostTexture mfpTex = MakeCheckerTexture(32u, 32u, Vec3f(1.0f, 0.8f, 0.6f),
                                                Vec3f(0.25f, 0.25f, 0.25f), 2.0f, 2.0f);
        sc.textures.push_back(albTex);
        sc.textures.push_back(mfpTex);

        GpuMaterial mSss = MakeSubsurfaceMaterial(Vec3f(1.0f), Vec3f(0.08f), 1.35f, 0.0f);
        mSss.albedoTexId = 0;
        mSss.roughness = 0.1f;
        mSss.roughnessV = 0.1f;
        mSss.flags |= kMatFlagHasExt;
        GpuMaterialExt ext{};
        InitDefaultMaterialExt(&ext);
        ext.sssMfpTexId = 1;
        ext.sssScale = 1.0f;
        sc.materials.push_back(mSss);
        sc.materialExt.push_back(ext);

        AddBox(sc, Point3f(-1.0f, -1.0f, -0.5f), Point3f(1.0f, 1.0f, 0.5f), Point3f(0.0f), 0.0f,
               0u);
        makeWhiteEnv(&sc);

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.0f, 2.2f);
        cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        cam.vfovDeg = 42.0f;

        RenderSettings sRgb;
        sRgb.maxDepth = 6;
        sRgb.sssMaxSteps = 128;
        sRgb.enableSpectral = false;
        std::vector<float> imgRgb;
        Vec3f rgbMean =
            renderCenterRgb(sc, cam, sRgb, RayTraceBackend::kCWBVH8, 16u, 32u, 32u, &imgRgb);
        TEST_ASSERT(rgbMean.x >= 0.0f, "Textured SSS RGB render non-finite");

        // Compare top-left vs top-right quadrants of the front face (different checker cells)
        auto quadLum = [&](uint32_t x0, uint32_t x1, uint32_t y0, uint32_t y1) -> float {
            float acc = 0.0f;
            uint32_t n = 0u;
            for (uint32_t y = y0; y < y1; ++y) {
                for (uint32_t x = x0; x < x1; ++x) {
                    size_t idx = (static_cast<size_t>(y) * 32u + x) * 3u;
                    acc += Luminance(Vec3f(imgRgb[idx], imgRgb[idx + 1u], imgRgb[idx + 2u]));
                    ++n;
                }
            }
            return acc / static_cast<float>(n);
        };
        float lA = quadLum(9u, 14u, 9u, 14u);
        float lB = quadLum(18u, 23u, 9u, 14u);
        float hiL = fmaxf(lA, lB);
        float loL = fminf(lA, lB);
        texContrastRatio = hiL / fmaxf(1e-4f, loL);
        TEST_ASSERT(texContrastRatio > 1.35f,
                    "Textured SSS checkerboard failed to preserve bright vs dark exit contrast");

        RenderSettings sSpec = sRgb;
        sSpec.enableSpectral = true;
        Vec3f specMean = renderCenterRgb(sc, cam, sSpec, RayTraceBackend::kCWBVH8, 16u, 32u, 32u);
        TEST_ASSERT(specMean.x >= 0.0f, "Textured SSS spectral render non-finite");
        specDiff = MaxComponent(Abs(rgbMean - specMean));
        if (specDiff >= 0.08f) {
            std::fprintf(stderr,
                         "FAIL: Textured SSS RGB=(%.4f,%.4f,%.4f) vs Spec=(%.4f,%.4f,%.4f) "
                         "diff=%.4f\n",
                         rgbMean.x, rgbMean.y, rgbMean.z, specMean.x, specMean.y, specMean.z,
                         specDiff);
            return false;
        }
    }

    // -----------------------------------------------------------------------
    // (c) Dedicated walk-step decoupling: maxDepth=4 with sssMaxSteps=128 vs 8
    // -----------------------------------------------------------------------
    float lumSteps128 = 0.0f;
    float lumSteps8 = 0.0f;
    {
        SceneData sc;
        GpuMaterial mSss = MakeSubsurfaceMaterial(Vec3f(0.99f), Vec3f(0.04f), 1.35f, 0.0f);
        mSss.flags |= kMatFlagHasExt;
        GpuMaterialExt ext{};
        InitDefaultMaterialExt(&ext);
        ext.sssMode = kSssModeRandomWalkStandard;
        sc.materials.push_back(mSss);
        sc.materialExt.push_back(ext);

        AddBox(sc, Point3f(-1.2f, -1.2f, -1.2f), Point3f(1.2f, 1.2f, 1.2f), Point3f(0.0f), 0.0f,
               0u);
        makeWhiteEnv(&sc);

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.0f, 2.8f);
        cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        cam.vfovDeg = 35.0f;

        RenderSettings s128;
        s128.maxDepth = 4;
        s128.sssMaxSteps = 128;
        Vec3f rgb128 = renderCenterRgb(sc, cam, s128, RayTraceBackend::kCWBVH8, 16u);

        RenderSettings s8 = s128;
        s8.sssMaxSteps = 8;
        Vec3f rgb8 = renderCenterRgb(sc, cam, s8, RayTraceBackend::kCWBVH8, 16u);

        lumSteps128 = Luminance(rgb128);
        lumSteps8 = Luminance(rgb8);
        if (lumSteps128 <= 0.65f || lumSteps128 <= lumSteps8 * 1.15f) {
            std::fprintf(stderr, "FAIL: SSS walk decoupling maxDepth=4 lum128=%.4f lum8=%.4f\n",
                         lumSteps128, lumSteps8);
            return false;
        }
    }

    // -----------------------------------------------------------------------
    // (d) Burley mode (sssMode == 2) GPU render & thick-slab RW comparison
    // -----------------------------------------------------------------------
    Vec3f burleyRgb(0.0f);
    Vec3f rwSlabRgb(0.0f);
    {
        auto makeSlabScene = [&](uint32_t mode) {
            SceneData sc;
            GpuMaterial mSss = MakeSubsurfaceMaterial(Vec3f(0.80f, 0.55f, 0.35f),
                                                      Vec3f(0.12f, 0.06f, 0.03f), 1.35f, 0.0f);
            mSss.flags |= kMatFlagHasExt;
            GpuMaterialExt ext{};
            InitDefaultMaterialExt(&ext);
            ext.sssMode = mode;
            sc.materials.push_back(mSss);
            sc.materialExt.push_back(ext);
            AddBox(sc, Point3f(-2.0f, -2.0f, -1.5f), Point3f(2.0f, 2.0f, 0.5f), Point3f(0.0f), 0.0f,
                   0u);
            makeWhiteEnv(&sc);
            return sc;
        };
        CameraParams cam;
        cam.position = Point3f(0.0f, 0.0f, 2.5f);
        cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        cam.vfovDeg = 32.0f;
        RenderSettings settings;
        settings.maxDepth = 6;
        settings.sssMaxSteps = 128;

        burleyRgb = renderCenterRgb(makeSlabScene(kSssModeBurleyDiffusion), cam, settings,
                                    RayTraceBackend::kCWBVH8, 32u);
        rwSlabRgb = renderCenterRgb(makeSlabScene(kSssModeRandomWalkDwivedi), cam, settings,
                                    RayTraceBackend::kCWBVH8, 32u);
        float burleyDiff = MaxComponent(Abs(burleyRgb - rwSlabRgb));
        if (burleyRgb.x < 0.0f || !(burleyRgb.x > burleyRgb.y && burleyRgb.y > burleyRgb.z) ||
            burleyDiff >= 0.15f) {
            std::fprintf(stderr,
                         "FAIL: Burley GPU render burley=(%.4f,%.4f,%.4f) rw=(%.4f,%.4f,%.4f) "
                         "diff=%.4f\n",
                         burleyRgb.x, burleyRgb.y, burleyRgb.z, rwSlabRgb.x, rwSlabRgb.y,
                         rwSlabRgb.z, burleyDiff);
            return false;
        }
    }

    std::printf("[PASS] TestP22Slice4SssGpuOracle (isoCwbvh=%.4f isoOptix=%.4f texRatio=%.2f "
                "specDiff=%.4f lum128=%.4f lum8=%.4f burley=(%.3f,%.3f,%.3f) "
                "rw=(%.3f,%.3f,%.3f))\n",
                isoNeutralCwbvh, isoNeutralOptix, texContrastRatio, specDiff, lumSteps128,
                lumSteps8, burleyRgb.x, burleyRgb.y, burleyRgb.z, rwSlabRgb.x, rwSlabRgb.y,
                rwSlabRgb.z);
    return true;
}

bool TestP22LayeredMultiSppConvergenceOracle() {
    struct PatchStats {
        bool allFinite = true;
        Vec3f meanRgb = Vec3f(0.0f);
        float meanLum = 0.0f;
        float minLum = 1e30f;
        float varLum = 0.0f;
    };

    auto buildStudioScene = [](const GpuMaterial& bottomMat) -> SceneData {
        SceneData sc;
        sc.materials.push_back(bottomMat);
        GpuMaterial layered = MakeLayeredMaterial(0u, 1.5f, 0.08f, 0.03f, Vec3f(0.08f));
        sc.materials.push_back(layered);
        GpuMaterial lightMat = MakeMatteMaterial(Vec3f(0.0f));
        sc.materials.push_back(lightMat);

        AddBox(sc, Point3f(-1.5f, -1.5f, -0.2f), Point3f(1.5f, 1.5f, 0.0f), Point3f(0.0f), 0.0f,
               1u);
        AddQuad(sc, Point3f(-2.0f, -2.0f, 3.8f), Point3f(-2.0f, 2.0f, 3.8f),
                Point3f(2.0f, 2.0f, 3.8f), Point3f(2.0f, -2.0f, 3.8f), 2u, Vec3f(2.2f, 2.2f, 2.2f));
        HostEnvMap sssEnv;
        sssEnv.width = 4u;
        sssEnv.height = 2u;
        sssEnv.rgbaFloat.assign(4u * 2u * 4u, 0.45f);
        sc.SetPrimaryEnvMap(std::move(sssEnv));
        return sc;
    };

    auto evalPatch = [](const SceneResource& res, const CameraParams& cam, bool spectral,
                        uint32_t spp, uint32_t w = 32u, uint32_t h = 32u) -> PatchStats {
        RenderSettings settings;
        settings.maxDepth = 4;
        settings.rrStartDepth = 3;
        settings.enableSpectral = spectral;
        settings.targetSpp = spp;

        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        integ.RenderSamples(res, cam, settings, spp);
        integ.ResolveAOVs();
        std::vector<float> col = integ.Film().linearColor.DownloadVector();

        PatchStats st{};
        const uint32_t x0 = w / 4u;
        const uint32_t x1 = (w * 3u) / 4u;
        const uint32_t y0 = h / 4u;
        const uint32_t y1 = (h * 3u) / 4u;
        std::vector<float> lums;
        lums.reserve(static_cast<size_t>(x1 - x0) * (y1 - y0));

        Vec3f sumRgb(0.0f);
        float sumLum = 0.0f;
        for (uint32_t y = 0u; y < h; ++y) {
            for (uint32_t x = 0u; x < w; ++x) {
                size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
                Vec3f c(col[idx], col[idx + 1u], col[idx + 2u]);
                if (!IsFinite(c)) {
                    st.allFinite = false;
                    return st;
                }
                if (x >= x0 && x < x1 && y >= y0 && y < y1) {
                    float lum = Luminance(c);
                    sumRgb += c;
                    sumLum += lum;
                    if (lum < st.minLum) st.minLum = lum;
                    lums.push_back(lum);
                }
            }
        }
        float invN = 1.0f / static_cast<float>(lums.size());
        st.meanRgb = sumRgb * invN;
        st.meanLum = sumLum * invN;
        float varAcc = 0.0f;
        for (float l : lums) {
            float d = l - st.meanLum;
            varAcc += d * d;
        }
        st.varLum = varAcc * invN;
        return st;
    };

    CameraParams cam;
    cam.position = Point3f(0.0f, 0.0f, 3.0f);
    cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    cam.vfovDeg = 20.0f;

    const char* caseNames[2] = {"coateddiffuse", "coatedconductor"};
    const GpuMaterial caseBottoms[2] = {
        MakeMatteMaterial(Vec3f(0.75f, 0.35f, 0.22f)),
        MakeMetalMaterial(Vec3f(0.27f, 0.67f, 1.31f), Vec3f(3.60f, 2.62f, 2.29f), 0.22f),
    };

    for (int caseIdx = 0; caseIdx < 2; ++caseIdx) {
        const char* caseName = caseNames[caseIdx];
        SceneData sc = buildStudioScene(caseBottoms[caseIdx]);
        SceneResource res;
        res.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);

        Vec3f mean64Modes[2] = {Vec3f(0.0f), Vec3f(0.0f)};
        for (int specIdx = 0; specIdx < 2; ++specIdx) {
            bool spectral = (specIdx == 1);
            const char* modeStr = spectral ? "spectral" : "rgb";

            PatchStats s1 = evalPatch(res, cam, spectral, 1u);
            PatchStats s16 = evalPatch(res, cam, spectral, 16u);
            PatchStats s64 = evalPatch(res, cam, spectral, 64u);
            mean64Modes[specIdx] = s64.meanRgb;

            if (!s1.allFinite || !s16.allFinite || !s64.allFinite) {
                std::fprintf(stderr, "FAIL: %s (%s) produced NaN/Inf pixels\n", caseName, modeStr);
                return false;
            }
            if (s64.minLum <= 0.05f) {
                std::fprintf(stderr,
                             "FAIL: %s (%s) black-speckle detected at 64 spp: minCenterLum=%.4f\n",
                             caseName, modeStr, s64.minLum);
                return false;
            }
            if (!(s1.varLum > 1e-4f && s16.varLum < 0.6f * s1.varLum &&
                  s64.varLum < 0.25f * s1.varLum && s64.varLum < s16.varLum)) {
                std::fprintf(stderr,
                             "FAIL: %s (%s) variance did not decay (frozen layerSeed?): "
                             "var1=%.6f var16=%.6f var64=%.6f\n",
                             caseName, modeStr, s1.varLum, s16.varLum, s64.varLum);
                return false;
            }
            float rel1 = fabsf(s1.meanLum - s64.meanLum) / fmaxf(0.05f, s64.meanLum);
            float rel16 = fabsf(s16.meanLum - s64.meanLum) / fmaxf(0.05f, s64.meanLum);
            if (rel1 >= 0.20f || rel16 >= 0.08f) {
                std::fprintf(stderr,
                             "FAIL: %s (%s) mean radiance drift across SPP: "
                             "m1=%.4f m16=%.4f m64=%.4f (rel1=%.3f rel16=%.3f)\n",
                             caseName, modeStr, s1.meanLum, s16.meanLum, s64.meanLum, rel1, rel16);
                return false;
            }
        }

        float rgbSpecDiff = MaxComponent(Abs(mean64Modes[0] - mean64Modes[1]));
        if (rgbSpecDiff >= 0.12f) {
            std::fprintf(stderr,
                         "FAIL: %s RGB vs spectral 64-SPP mismatch: rgb=(%.4f,%.4f,%.4f) "
                         "spec=(%.4f,%.4f,%.4f) diff=%.4f\n",
                         caseName, mean64Modes[0].x, mean64Modes[0].y, mean64Modes[0].z,
                         mean64Modes[1].x, mean64Modes[1].y, mean64Modes[1].z, rgbSpecDiff);
            return false;
        }
    }

    std::printf("[PASS] TestP22LayeredMultiSppConvergenceOracle\n");
    return true;
}

bool TestP23UnifiedLightAndAnalyticOracle() {
    auto renderToLinear = [](const SceneResource& res, const CameraParams& cam,
                             const RenderSettings& set, uint32_t w, uint32_t h, uint32_t spp,
                             float* lumOut) -> std::vector<float> {
        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        integ.RenderSamples(res, cam, set, spp);
        integ.ResolveAOVs();
        std::vector<float> col = integ.Film().linearColor.DownloadVector();
        float lumSum = 0.0f;
        for (uint32_t i = 0u; i < w * h; ++i) {
            Vec3f c(col[i * 3u], col[i * 3u + 1u], col[i * 3u + 2u]);
            if (!IsFinite(c)) return {};
            lumSum += Luminance(c);
        }
        if (lumOut != nullptr) *lumOut = lumSum / static_cast<float>(w * h);
        return col;
    };

    auto computeReinhardRmse = [](const std::vector<float>& a,
                                  const std::vector<float>& b) -> float {
        if (a.size() != b.size() || a.empty()) return 1e9f;
        float sq = 0.0f;
        for (size_t i = 0u; i < a.size(); ++i) {
            float ta = fmaxf(0.0f, a[i]) / (1.0f + fmaxf(0.0f, a[i]));
            float tb = fmaxf(0.0f, b[i]) / (1.0f + fmaxf(0.0f, b[i]));
            float d = ta - tb;
            sq += d * d;
        }
        return sqrtf(sq / static_cast<float>(a.size()));
    };

    auto projectToPixel = [](const CameraParams& cam, uint32_t w, uint32_t h, const Point3f& p,
                             int* outX, int* outY) -> bool {
        Vec3f fwd = Normalize(cam.lookAt - cam.position);
        Vec3f right = Normalize(Cross(fwd, cam.up));
        Vec3f up = Normalize(Cross(right, fwd));
        Vec3f d = p - cam.position;
        float z = Dot(d, fwd);
        if (z <= 1e-4f) return false;
        float tanY = tanf(Radians(cam.vfovDeg) * 0.5f);
        float tanX = tanY * (static_cast<float>(w) / static_cast<float>(h));
        float ndcX = Dot(d, right) / (z * tanX);
        float ndcY = Dot(d, up) / (z * tanY);
        *outX = static_cast<int>((ndcX * 0.5f + 0.5f) * static_cast<float>(w));
        *outY = static_cast<int>((0.5f - 0.5f * ndcY) * static_cast<float>(h));
        return (*outX >= 0 && *outX < static_cast<int>(w) && *outY >= 0 &&
                *outY < static_cast<int>(h));
    };

    auto samplePixelMean = [](const std::vector<float>& col, uint32_t w, uint32_t h, int cx, int cy,
                              int rad) -> Vec3f {
        Vec3f sum(0.0f);
        int cnt = 0;
        for (int dy = -rad; dy <= rad; ++dy) {
            int y = cy + dy;
            if (y < 0 || y >= static_cast<int>(h)) continue;
            for (int dx = -rad; dx <= rad; ++dx) {
                int x = cx + dx;
                if (x < 0 || x >= static_cast<int>(w)) continue;
                size_t idx = (static_cast<size_t>(y) * w + static_cast<size_t>(x)) * 3u;
                sum += Vec3f(col[idx], col[idx + 1u], col[idx + 2u]);
                ++cnt;
            }
        }
        return (cnt > 0) ? (sum / static_cast<float>(cnt)) : Vec3f(0.0f);
    };

    // Part A: Analytic kSphere, kDisk, sheared kQuad camera visibility, Optix/CWBVH8, Spectral,
    // ReSTIR
    float oxRelA = 0.0f;
    float specRelA = 0.0f;
    float restirRelA = 0.0f;
    {
        SceneData sc;
        uint32_t mFloor = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.65f, 0.65f, 0.65f)));
        AddQuad(sc, Point3f(-3.5f, 0.0f, 3.5f), Point3f(3.5f, 0.0f, 3.5f),
                Point3f(3.5f, 0.0f, -3.5f), Point3f(-3.5f, 0.0f, -3.5f), mFloor);

        GpuPunctualLight sph{};
        sph.type = static_cast<uint32_t>(PunctualLightType::kSphere);
        sph.position = Point3f(-1.20f, 1.15f, 0.0f);
        sph.radius = 0.34f;
        sph.colorIntensity = Vec3f(6.5f, 2.2f, 0.9f);
        sc.punctualLights.push_back(sph);

        GpuPunctualLight dsk{};
        dsk.type = static_cast<uint32_t>(PunctualLightType::kDisk);
        dsk.position = Point3f(0.0f, 1.15f, 0.0f);
        dsk.direction = Normalize(Vec3f(0.0f, -0.90f, 0.43589f));
        dsk.radius = 0.36f;
        dsk.colorIntensity = Vec3f(1.4f, 6.5f, 1.8f);
        sc.punctualLights.push_back(dsk);

        GpuPunctualLight qd{};
        qd.type = static_cast<uint32_t>(PunctualLightType::kQuad);
        qd.position = Point3f(0.85f, 0.80f, -0.08f);
        qd.edgeU = Vec3f(0.55f, 0.0f, 0.0f);
        qd.edgeV = Vec3f(0.45f, 0.55f, 0.25f);
        qd.colorIntensity = Vec3f(1.5f, 2.2f, 7.5f);
        sc.punctualLights.push_back(qd);

        CameraParams cam;
        cam.position = Point3f(0.0f, 1.05f, 3.60f);
        cam.lookAt = Point3f(0.0f, 0.65f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 42.0f;

        SceneResource cwRes;
        cwRes.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        SceneResource oxRes;
        oxRes.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(cwRes.HasAnalyticLights() && oxRes.HasAnalyticLights() &&
                        cwRes.PunctualLightCount() == 3u && oxRes.PunctualLightCount() == 3u &&
                        cwRes.LightNodeCount() > 0u,
                    "Analytic lights must populate unified LightBVH and hasAnalyticLights flag");

        constexpr uint32_t kW = 96u;
        constexpr uint32_t kH = 64u;
        RenderSettings ptSet;
        ptSet.maxDepth = 4;

        float lumCw = 0.0f;
        float lumOx = 0.0f;
        float lumSpec = 0.0f;
        float lumRestir = 0.0f;
        std::vector<float> imgCw = renderToLinear(cwRes, cam, ptSet, kW, kH, 16u, &lumCw);
        std::vector<float> imgOx = renderToLinear(oxRes, cam, ptSet, kW, kH, 16u, &lumOx);

        RenderSettings specSet = ptSet;
        specSet.enableSpectral = true;
        std::vector<float> imgSpec = renderToLinear(cwRes, cam, specSet, kW, kH, 16u, &lumSpec);

        RenderSettings restirSet = ptSet;
        restirSet.enableRestirDI = true;
        restirSet.enableRestirGI = false;
        std::vector<float> imgRestir =
            renderToLinear(cwRes, cam, restirSet, kW, kH, 32u, &lumRestir);

        TEST_ASSERT(!imgCw.empty() && !imgOx.empty() && !imgSpec.empty() && !imgRestir.empty(),
                    "Analytic lights rendering produced non-finite pixels");

        int sx = 0, sy = 0, dx = 0, dy = 0, qx = 0, qy = 0, qOutX = 0, qOutY = 0;
        bool projOk =
            projectToPixel(cam, kW, kH, sph.position, &sx, &sy) &&
            projectToPixel(cam, kW, kH, dsk.position, &dx, &dy) &&
            projectToPixel(cam, kW, kH, qd.position + 0.5f * (qd.edgeU + qd.edgeV), &qx, &qy) &&
            projectToPixel(cam, kW, kH, qd.position - 0.25f * qd.edgeU + 0.85f * qd.edgeV, &qOutX,
                           &qOutY);
        TEST_ASSERT(projOk, "Projected analytic light targets out of frame");

        Vec3f pixSph = samplePixelMean(imgCw, kW, kH, sx, sy, 0);
        Vec3f pixDsk = samplePixelMean(imgCw, kW, kH, dx, dy, 0);
        Vec3f pixQuad = samplePixelMean(imgCw, kW, kH, qx, qy, 0);
        Vec3f pixQuadOut = samplePixelMean(imgCw, kW, kH, qOutX, qOutY, 0);
        Vec3f pixFloor =
            samplePixelMean(imgCw, kW, kH, static_cast<int>(kW / 2u), static_cast<int>(kH) - 8, 2);
        TEST_ASSERT(pixSph.x > 3.0f && pixSph.x > pixSph.y * 1.5f && pixSph.x > pixSph.z * 2.0f,
                    "Analytic kSphere primary camera visibility failed");
        TEST_ASSERT(pixDsk.y > 3.0f && pixDsk.y > pixDsk.x * 1.5f && pixDsk.y > pixDsk.z * 1.5f,
                    "Analytic kDisk primary camera visibility failed");
        TEST_ASSERT(pixQuad.z > 3.5f && pixQuad.z > pixQuad.x * 1.5f &&
                        pixQuad.z > pixQuad.y * 1.5f,
                    "Analytic sheared kQuad primary camera visibility failed");
        TEST_ASSERT(Luminance(pixQuadOut) < 0.5f,
                    "Sheared kQuad wrongly hit outside parallelogram in bounding rectangle corner");
        TEST_ASSERT(Luminance(pixFloor) > 0.08f,
                    "Floor did not receive NEE illumination from analytic lights");

        oxRelA = fabsf(lumOx - lumCw) / fmaxf(1e-4f, lumCw);
        float rmseOx = computeReinhardRmse(imgCw, imgOx);
        TEST_ASSERT(oxRelA < 0.03f && rmseOx < 0.03f,
                    "OptiX vs CWBVH8 analytic light parity failed");

        specRelA = fabsf(lumSpec - lumCw) / fmaxf(1e-4f, lumCw);
        float rmseSpec = computeReinhardRmse(imgCw, imgSpec);
        TEST_ASSERT(specRelA < 0.08f && rmseSpec < 0.08f,
                    "RGB vs spectral HWSS analytic light parity failed");

        restirRelA = fabsf(lumRestir - lumCw) / fmaxf(1e-4f, lumCw);
        TEST_ASSERT(restirRelA < 0.08f, "ReSTIR DI analytic light parity failed");
    }

    // Part B: Unbiased MIS & Energy Parity: Sheared Analytic kQuad vs Identical 2-Tri GpuAreaLight
    float quadMisRel = 0.0f;
    float quadMisOxRel = 0.0f;
    {
        Point3f qPos(-0.55f, 1.35f, -0.25f);
        Vec3f qU(0.95f, 0.0f, 0.0f);
        Vec3f qV(0.45f, 0.25f, 0.75f);
        Vec3f qRad(8.0f, 7.5f, 6.5f);

        auto buildBaseFloor = [](SceneData* sc) {
            uint32_t mFloor = static_cast<uint32_t>(sc->materials.size());
            sc->materials.push_back(
                MakePrincipledMaterial(Vec3f(0.75f, 0.72f, 0.68f), 0.25f, 0.20f));
            AddQuad(*sc, Point3f(-3.0f, 0.0f, 3.0f), Point3f(3.0f, 0.0f, 3.0f),
                    Point3f(3.0f, 0.0f, -3.0f), Point3f(-3.0f, 0.0f, -3.0f), mFloor);
        };

        SceneData scAnalytic;
        buildBaseFloor(&scAnalytic);
        GpuPunctualLight qd{};
        qd.type = static_cast<uint32_t>(PunctualLightType::kQuad);
        qd.position = qPos;
        qd.edgeU = qU;
        qd.edgeV = qV;
        qd.colorIntensity = qRad;
        scAnalytic.punctualLights.push_back(qd);

        SceneData scTri;
        buildBaseFloor(&scTri);
        uint32_t mEmit = static_cast<uint32_t>(scTri.materials.size());
        scTri.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(scTri, qPos, qPos + qU, qPos + qU + qV, qPos + qV, mEmit, qRad);

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.85f, 2.65f);
        cam.lookAt = Point3f(0.0f, 0.50f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 46.0f;

        SceneResource resAnCw, resAnOx, resTriCw;
        resAnCw.Build(scAnalytic, 0u, "", RayTraceBackend::kCWBVH8);
        resAnOx.Build(scAnalytic, 0u, "", RayTraceBackend::kOptiX);
        resTriCw.Build(scTri, 0u, "", RayTraceBackend::kCWBVH8);

        RenderSettings set;
        set.maxDepth = 3;
        float lumAnCw = 0.0f, lumAnOx = 0.0f, lumTri = 0.0f;
        std::vector<float> imgAnCw = renderToLinear(resAnCw, cam, set, 64u, 48u, 64u, &lumAnCw);
        std::vector<float> imgAnOx = renderToLinear(resAnOx, cam, set, 64u, 48u, 64u, &lumAnOx);
        std::vector<float> imgTri = renderToLinear(resTriCw, cam, set, 64u, 48u, 64u, &lumTri);

        quadMisRel = fabsf(lumAnCw - lumTri) / fmaxf(1e-4f, lumTri);
        quadMisOxRel = fabsf(lumAnOx - lumTri) / fmaxf(1e-4f, lumTri);
        float rmseAnTri = computeReinhardRmse(imgAnCw, imgTri);
        float rmseOxTri = computeReinhardRmse(imgAnOx, imgTri);
        TEST_ASSERT(!imgAnCw.empty() && !imgAnOx.empty() && !imgTri.empty() && lumTri > 0.25f &&
                        quadMisRel < 0.025f && quadMisOxRel < 0.025f && rmseAnTri < 0.04f &&
                        rmseOxTri < 0.04f,
                    "Sheared analytic kQuad MIS/energy diverged from identical 2-tri area light");
    }

    // Part C: Instanced Emissive BLAS Mesh + RefitInstances + CWBVH8/OptiX Parity
    float instOxRel = 0.0f;
    float instRefitRatio = 0.0f;
    {
        SceneData instSc;
        uint32_t mFloor = static_cast<uint32_t>(instSc.materials.size());
        instSc.materials.push_back(MakeMatteMaterial(Vec3f(0.70f, 0.70f, 0.70f)));
        AddQuad(instSc, Point3f(-3.5f, 0.0f, 3.5f), Point3f(3.5f, 0.0f, 3.5f),
                Point3f(3.5f, 0.0f, -3.5f), Point3f(-3.5f, 0.0f, -3.5f), mFloor);

        uint32_t mEmit = static_cast<uint32_t>(instSc.materials.size());
        GpuMaterial emitMat = MakeMatteMaterial(Vec3f(0.0f));
        emitMat.flags |= kMatFlagHasExt;
        instSc.materials.push_back(emitMat);
        instSc.materialExt.resize(instSc.materials.size());
        for (GpuMaterialExt& ext : instSc.materialExt) {
            InitDefaultMaterialExt(&ext);
        }
        instSc.materialExt[mEmit].emissionColor = Vec3f(6.0f, 5.0f, 4.0f);
        instSc.materialExt[mEmit].emissionScale = 1.0f;

        HostTriangleMesh emitBlas;
        Point3f p0(-0.35f, -0.35f, 0.0f);
        Point3f p1(0.35f, -0.35f, 0.0f);
        Point3f p2(0.35f, 0.35f, 0.0f);
        Point3f p3(-0.35f, 0.35f, 0.0f);
        auto pushEmitTri = [&](const Point3f& a, const Point3f& b, const Point3f& c, int32_t lid) {
            TriGeom tg{};
            tg.v0 = a;
            tg.v1 = b;
            tg.v2 = c;
            tg.origTriIdx = static_cast<uint32_t>(emitBlas.geom.size());
            tg.flags = kTriFlagNone;
            TriShading ts{};
            Normal3f gn(0.0f, 0.0f, 1.0f);
            ts.n0 = ts.n1 = ts.n2 = ts.geomNormal = gn;
            ts.matId = mEmit;
            ts.lightId = lid;
            ts.uv0 = Vec2f(0.0f, 0.0f);
            ts.uv1 = Vec2f(1.0f, 0.0f);
            ts.uv2 = Vec2f(1.0f, 1.0f);
            emitBlas.geom.push_back(tg);
            emitBlas.shading.push_back(ts);
        };
        pushEmitTri(p0, p1, p2, 0);
        pushEmitTri(p0, p2, p3, 1);
        instSc.blasMeshes.push_back(std::move(emitBlas));

        Mat4f tilt = Mat4f::Rotate(35.0f, Vec3f(1.0f, 0.0f, 0.0f));
        instSc.instances.push_back(
            HostInstanceDesc{0u, Mat4f::Translate(Vec3f(-1.1f, 1.35f, -0.1f)) * tilt});
        instSc.instances.push_back(
            HostInstanceDesc{0u, Mat4f::Translate(Vec3f(1.1f, 1.35f, -0.1f)) * tilt});

        CameraParams cam;
        cam.position = Point3f(0.0f, 1.15f, 3.20f);
        cam.lookAt = Point3f(0.0f, 0.55f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 46.0f;

        SceneResource cwRes, oxRes;
        cwRes.Build(instSc, 0u, "", RayTraceBackend::kCWBVH8);
        oxRes.Build(instSc, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(cwRes.LightCount() == 4u && oxRes.LightCount() == 4u,
                    "Instanced emissive BLAS must expand to 4 LightBVH area lights");

        RenderSettings set;
        set.maxDepth = 3;
        constexpr uint32_t kW = 64u;
        constexpr uint32_t kH = 48u;
        float lumCw = 0.0f, lumOx = 0.0f;
        std::vector<float> imgCw = renderToLinear(cwRes, cam, set, kW, kH, 16u, &lumCw);
        std::vector<float> imgOx = renderToLinear(oxRes, cam, set, kW, kH, 16u, &lumOx);

        Vec3f leftFloor = samplePixelMean(imgCw, kW, kH, 16, static_cast<int>(kH) - 6, 2);
        Vec3f rightFloor = samplePixelMean(imgCw, kW, kH, 48, static_cast<int>(kH) - 6, 2);
        instOxRel = fabsf(lumOx - lumCw) / fmaxf(1e-4f, lumCw);
        float rmseOx = computeReinhardRmse(imgCw, imgOx);
        TEST_ASSERT(!imgCw.empty() && !imgOx.empty() && Luminance(leftFloor) > 0.10f &&
                        Luminance(rightFloor) > 0.10f && instOxRel < 0.03f && rmseOx < 0.03f,
                    "Instanced emissive mesh NEE/parity failed");

        // Move right emissive instance much closer to right floor and refit Light BVH
        instSc.instances[1].objToWorld = Mat4f::Translate(Vec3f(1.1f, 0.52f, 0.25f)) * tilt;
        cwRes.RefitInstances(instSc);
        oxRes.RefitInstances(instSc);
        float lumRefitCw = 0.0f, lumRefitOx = 0.0f;
        std::vector<float> imgRefitCw = renderToLinear(cwRes, cam, set, kW, kH, 16u, &lumRefitCw);
        std::vector<float> imgRefitOx = renderToLinear(oxRes, cam, set, kW, kH, 16u, &lumRefitOx);
        Vec3f rightFloorMoved =
            samplePixelMean(imgRefitCw, kW, kH, 48, static_cast<int>(kH) - 6, 2);
        instRefitRatio = Luminance(rightFloorMoved) / fmaxf(1e-4f, Luminance(rightFloor));
        float rmseRefitOx = computeReinhardRmse(imgRefitCw, imgRefitOx);
        TEST_ASSERT(!imgRefitCw.empty() && !imgRefitOx.empty() && instRefitRatio > 1.25f &&
                        rmseRefitOx < 0.03f,
                    "Instanced emissive LightBVH refit did not update right-floor radiance");
    }

    // Part D: Multi-Directional-Light Power-Weighted CDF Sampling & Analytic Irradiance
    float dirCwRedRel = 0.0f;
    float dirCwBlueRel = 0.0f;
    float dirOxRedRel = 0.0f;
    float dirOxBlueRel = 0.0f;
    {
        SceneData dirSc;
        uint32_t mFloor = static_cast<uint32_t>(dirSc.materials.size());
        dirSc.materials.push_back(MakeMatteMaterial(Vec3f(0.8f, 0.8f, 0.8f)));
        AddQuad(dirSc, Point3f(-4.0f, 0.0f, 4.0f), Point3f(4.0f, 0.0f, 4.0f),
                Point3f(4.0f, 0.0f, -4.0f), Point3f(-4.0f, 0.0f, -4.0f), mFloor);

        GpuPunctualLight dirRed{};
        dirRed.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
        dirRed.direction = Normalize(Vec3f(-0.3f, -1.0f, 0.0f));
        dirRed.colorIntensity = Vec3f(4.0f, 0.0f, 0.0f);
        dirSc.punctualLights.push_back(dirRed);

        GpuPunctualLight dirBlue{};
        dirBlue.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
        dirBlue.direction = Normalize(Vec3f(0.2f, -1.0f, 0.3f));
        dirBlue.colorIntensity = Vec3f(0.0f, 0.0f, 16.0f);
        dirSc.punctualLights.push_back(dirBlue);

        CameraParams cam;
        cam.position = Point3f(0.0f, 2.5f, 0.0f);
        cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        cam.up = Vec3f(0.0f, 0.0f, -1.0f);
        cam.vfovDeg = 40.0f;

        SceneResource dirCw, dirOx;
        dirCw.Build(dirSc, 0u, "", RayTraceBackend::kCWBVH8);
        dirOx.Build(dirSc, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(dirCw.LightBVH().HostDirectionalIndices().size() == 2u &&
                        dirOx.LightBVH().HostDirectionalIndices().size() == 2u,
                    "2-directional-light scene did not populate directional tables");

        constexpr uint32_t kDW = 32u;
        constexpr uint32_t kDH = 32u;
        RenderSettings dirSet;
        dirSet.maxDepth = 1;
        float lumCw = 0.0f, lumOx = 0.0f, lumRestir = 0.0f;
        std::vector<float> imgCw = renderToLinear(dirCw, cam, dirSet, kDW, kDH, 64u, &lumCw);
        std::vector<float> imgOx = renderToLinear(dirOx, cam, dirSet, kDW, kDH, 64u, &lumOx);

        RenderSettings dirRestirSet = dirSet;
        dirRestirSet.enableRestirDI = true;
        dirRestirSet.enableRestirGI = false;
        std::vector<float> imgRestir =
            renderToLinear(dirCw, cam, dirRestirSet, kDW, kDH, 64u, &lumRestir);

        float cos0 = fmaxf(0.0f, -dirRed.direction.y);
        float cos1 = fmaxf(0.0f, -dirBlue.direction.y);
        Vec3f expected((0.8f / kPi) * 4.0f * cos0, 0.0f, (0.8f / kPi) * 16.0f * cos1);

        Vec3f meanCw = samplePixelMean(imgCw, kDW, kDH, 16, 16, 4);
        Vec3f meanOx = samplePixelMean(imgOx, kDW, kDH, 16, 16, 4);
        Vec3f meanRestir = samplePixelMean(imgRestir, kDW, kDH, 16, 16, 4);

        dirCwRedRel = fabsf(meanCw.x - expected.x) / fmaxf(1e-4f, expected.x);
        dirCwBlueRel = fabsf(meanCw.z - expected.z) / fmaxf(1e-4f, expected.z);
        dirOxRedRel = fabsf(meanOx.x - expected.x) / fmaxf(1e-4f, expected.x);
        dirOxBlueRel = fabsf(meanOx.z - expected.z) / fmaxf(1e-4f, expected.z);
        float dirRestirRedRel = fabsf(meanRestir.x - expected.x) / fmaxf(1e-4f, expected.x);
        float dirRestirBlueRel = fabsf(meanRestir.z - expected.z) / fmaxf(1e-4f, expected.z);

        TEST_ASSERT(!imgCw.empty() && !imgOx.empty() && !imgRestir.empty() && dirCwRedRel < 0.05f &&
                        dirCwBlueRel < 0.05f && meanCw.y < 1e-4f && dirOxRedRel < 0.05f &&
                        dirOxBlueRel < 0.05f && meanOx.y < 1e-4f && dirRestirRedRel < 0.08f &&
                        dirRestirBlueRel < 0.08f,
                    "2-directional-light red/blue analytic irradiance oracle failed");
    }

    std::printf("[PASS] TestP23UnifiedLightAndAnalyticOracle (oxRel=%.4f specRel=%.4f "
                "restirRel=%.4f quadMisRel=%.4f quadMisOxRel=%.4f instOxRel=%.4f "
                "refitRatio=%.2fx dirCw=(%.4f,%.4f) dirOx=(%.4f,%.4f))\n",
                oxRelA, specRelA, restirRelA, quadMisRel, quadMisOxRel, instOxRel, instRefitRatio,
                dirCwRedRel, dirCwBlueRel, dirOxRedRel, dirOxBlueRel);
    return true;
}

bool TestP23IesAndGoboGpuOracle() {
    auto renderToLinear = [](const SceneResource& res, const CameraParams& cam,
                             const RenderSettings& set, uint32_t w, uint32_t h, uint32_t spp,
                             float* lumOut) -> std::vector<float> {
        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        integ.RenderSamples(res, cam, set, spp);
        integ.ResolveAOVs();
        std::vector<float> col = integ.Film().linearColor.DownloadVector();
        float lumSum = 0.0f;
        for (uint32_t i = 0u; i < w * h; ++i) {
            Vec3f c(col[i * 3u], col[i * 3u + 1u], col[i * 3u + 2u]);
            if (!IsFinite(c)) return {};
            lumSum += Luminance(c);
        }
        if (lumOut != nullptr) *lumOut = lumSum / static_cast<float>(w * h);
        return col;
    };

    auto computeReinhardRmse = [](const std::vector<float>& a,
                                  const std::vector<float>& b) -> float {
        if (a.size() != b.size() || a.empty()) return 1e9f;
        float sq = 0.0f;
        for (size_t i = 0u; i < a.size(); ++i) {
            float ta = fmaxf(0.0f, a[i]) / (1.0f + fmaxf(0.0f, a[i]));
            float tb = fmaxf(0.0f, b[i]) / (1.0f + fmaxf(0.0f, b[i]));
            float d = ta - tb;
            sq += d * d;
        }
        return sqrtf(sq / static_cast<float>(a.size()));
    };

    auto projectToPixel = [](const CameraParams& cam, uint32_t w, uint32_t h, const Point3f& p,
                             int* outX, int* outY) -> bool {
        Vec3f fwd = Normalize(cam.lookAt - cam.position);
        Vec3f right = Normalize(Cross(fwd, cam.up));
        Vec3f up = Normalize(Cross(right, fwd));
        Vec3f d = p - cam.position;
        float z = Dot(d, fwd);
        if (z <= 1e-4f) return false;
        float tanY = tanf(Radians(cam.vfovDeg) * 0.5f);
        float tanX = tanY * (static_cast<float>(w) / static_cast<float>(h));
        float ndcX = Dot(d, right) / (z * tanX);
        float ndcY = Dot(d, up) / (z * tanY);
        *outX = static_cast<int>((ndcX * 0.5f + 0.5f) * static_cast<float>(w));
        *outY = static_cast<int>((0.5f - 0.5f * ndcY) * static_cast<float>(h));
        return (*outX >= 0 && *outX < static_cast<int>(w) && *outY >= 0 &&
                *outY < static_cast<int>(h));
    };

    auto samplePixelMean = [](const std::vector<float>& col, uint32_t w, uint32_t h, int cx, int cy,
                              int rad) -> Vec3f {
        Vec3f sum(0.0f);
        int cnt = 0;
        for (int dy = -rad; dy <= rad; ++dy) {
            int y = cy + dy;
            if (y < 0 || y >= static_cast<int>(h)) continue;
            for (int dx = -rad; dx <= rad; ++dx) {
                int x = cx + dx;
                if (x < 0 || x >= static_cast<int>(w)) continue;
                size_t idx = (static_cast<size_t>(y) * w + static_cast<size_t>(x)) * 3u;
                sum += Vec3f(col[idx], col[idx + 1u], col[idx + 2u]);
                ++cnt;
            }
        }
        return (cnt > 0) ? (sum / static_cast<float>(cnt)) : Vec3f(0.0f);
    };

    // Part A: Asymmetric Type-C IES 1-channel float texture, wrap seam, lobe ratio, kSphere IES,
    // OptiX/CWBVH8 parity, and RGB/spectral parity
    float iesOxRel = 0.0f;
    float iesSpecRel = 0.0f;
    float iesSeamDiff = 0.0f;
    float iesContrast = 0.0f;
    float sphereIesOxRel = 0.0f;
    {
        const std::string iesAsym = "IESNA:LM-63-1995\nTILT=NONE\n"
                                    "1 1000 1.0 4 5 1 2 0 0 0\n1.0 1.0 50.0\n"
                                    "0.0 30.0 60.0 90.0\n"
                                    "0.0 90.0 180.0 270.0 360.0\n"
                                    "1000.0 1000.0 800.0 0.0\n"
                                    "1000.0 600.0 400.0 0.0\n"
                                    "1000.0 40.0 20.0 0.0\n"
                                    "1000.0 600.0 400.0 0.0\n"
                                    "1000.0 1000.0 800.0 0.0\n";
        HostTexture iesTex;
        TEST_ASSERT(LoadIESProfileFromMemory(iesAsym, &iesTex) && iesTex.HasRLinear() &&
                        iesTex.wrap == TextureWrap::kRepeat && iesTex.wrapV == TextureWrap::kClamp,
                    "Asymmetric IES load failed");

        SceneData sc;
        uint32_t mFloor = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.75f, 0.75f, 0.75f)));
        AddQuad(sc, Point3f(-3.5f, 0.0f, 3.5f), Point3f(3.5f, 0.0f, 3.5f),
                Point3f(3.5f, 0.0f, -3.5f), Point3f(-3.5f, 0.0f, -3.5f), mFloor);
        sc.textures.push_back(iesTex);

        GpuPunctualLight pl{};
        pl.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        pl.position = Point3f(0.0f, 1.25f, 0.0f);
        pl.direction = Vec3f(0.0f, -1.0f, 0.0f);
        pl.edgeU = Vec3f(1.0f, 0.0f, 0.0f);
        pl.colorIntensity = Vec3f(12.0f, 11.0f, 10.0f);
        pl.flags = kPunctualFlagScalarProfile;
        pl.SetProfileTexId(0);
        sc.punctualLights.push_back(pl);

        CameraParams cam;
        cam.position = Point3f(0.0f, 5.0f, 0.01f);
        cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        cam.up = Vec3f(0.0f, 0.0f, -1.0f);
        cam.vfovDeg = 55.0f;

        SceneResource cwRes, oxRes;
        cwRes.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        oxRes.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(cwRes.LightBVH().HostPunctualLights()[0].profileDistId >= 0,
                    "IES GPU scene missing 2D profileDistId");

        constexpr uint32_t kW = 96u;
        constexpr uint32_t kH = 72u;
        RenderSettings set;
        set.maxDepth = 2;
        float lumCw = 0.0f, lumOx = 0.0f, lumSpec = 0.0f;
        std::vector<float> imgCw = renderToLinear(cwRes, cam, set, kW, kH, 8u, &lumCw);
        std::vector<float> imgOx = renderToLinear(oxRes, cam, set, kW, kH, 8u, &lumOx);

        RenderSettings specSet = set;
        specSet.enableSpectral = true;
        std::vector<float> imgSpec = renderToLinear(cwRes, cam, specSet, kW, kH, 16u, &lumSpec);

        int bx = 0, by = 0, dx = 0, dy = 0, sxP = 0, syP = 0, sxN = 0, syN = 0;
        TEST_ASSERT(projectToPixel(cam, kW, kH, Point3f(1.25f, 0.0f, 0.0f), &bx, &by) &&
                        projectToPixel(cam, kW, kH, Point3f(-1.25f, 0.0f, 0.0f), &dx, &dy) &&
                        projectToPixel(cam, kW, kH, Point3f(1.25f, 0.0f, 0.06f), &sxP, &syP) &&
                        projectToPixel(cam, kW, kH, Point3f(1.25f, 0.0f, -0.06f), &sxN, &syN),
                    "IES projection points out of frame");
        float bLum = Luminance(samplePixelMean(imgCw, kW, kH, bx, by, 1));
        float dLum = Luminance(samplePixelMean(imgCw, kW, kH, dx, dy, 1));
        float seamPlus = Luminance(samplePixelMean(imgCw, kW, kH, sxP, syP, 1));
        float seamMinus = Luminance(samplePixelMean(imgCw, kW, kH, sxN, syN, 1));
        iesContrast = bLum / fmaxf(1e-5f, dLum);
        iesSeamDiff = fabsf(seamPlus - seamMinus) / fmaxf(1e-4f, 0.5f * (seamPlus + seamMinus));
        iesOxRel = fabsf(lumOx - lumCw) / fmaxf(1e-4f, lumCw);
        iesSpecRel = fabsf(lumSpec - lumCw) / fmaxf(1e-4f, lumCw);
        float rmseOx = computeReinhardRmse(imgCw, imgOx);
        float rmseSpec = computeReinhardRmse(imgCw, imgSpec);
        TEST_ASSERT(!imgCw.empty() && !imgOx.empty() && !imgSpec.empty() && iesContrast > 8.0f &&
                        iesSeamDiff < 0.08f && iesOxRel < 0.03f && rmseOx < 0.03f &&
                        iesSpecRel < 0.08f && rmseSpec < 0.08f,
                    "IES GPU wrap seam, lobe contrast, OptiX/CWBVH8, or spectral parity failed");

        // Analytic kSphere light with IES profile
        sc.punctualLights[0].type = static_cast<uint32_t>(PunctualLightType::kSphere);
        sc.punctualLights[0].radius = 0.25f;
        sc.punctualLights[0].colorIntensity = Vec3f(25.0f, 23.0f, 20.0f);
        SceneResource sphCw, sphOx;
        sphCw.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        sphOx.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        float sLumCw = 0.0f, sLumOx = 0.0f;
        std::vector<float> sImgCw = renderToLinear(sphCw, cam, set, 64u, 48u, 16u, &sLumCw);
        std::vector<float> sImgOx = renderToLinear(sphOx, cam, set, 64u, 48u, 16u, &sLumOx);
        int sbx = 0, sby = 0, sdx = 0, sdy = 0;
        TEST_ASSERT(projectToPixel(cam, 64u, 48u, Point3f(1.25f, 0.0f, 0.0f), &sbx, &sby) &&
                        projectToPixel(cam, 64u, 48u, Point3f(-1.25f, 0.0f, 0.0f), &sdx, &sdy),
                    "Sphere IES projection out of frame");
        float sbLum = Luminance(samplePixelMean(sImgCw, 64u, 48u, sbx, sby, 1));
        float sdLum = Luminance(samplePixelMean(sImgCw, 64u, 48u, sdx, sdy, 1));
        sphereIesOxRel = fabsf(sLumOx - sLumCw) / fmaxf(1e-4f, sLumCw);
        float sRmseOx = computeReinhardRmse(sImgCw, sImgOx);
        TEST_ASSERT(!sImgCw.empty() && !sImgOx.empty() && sbLum > 6.0f * sdLum &&
                        sphereIesOxRel < 0.03f && sRmseOx < 0.03f,
                    "Analytic kSphere IES lobe or OptiX/CWBVH8 parity failed");

        // Analytic kDisk light with IES profile
        sc.punctualLights[0].type = static_cast<uint32_t>(PunctualLightType::kDisk);
        sc.punctualLights[0].radius = 0.25f;
        sc.punctualLights[0].colorIntensity = Vec3f(25.0f, 23.0f, 20.0f);
        SceneResource dskCw, dskOx;
        dskCw.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        dskOx.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        float dLumCw = 0.0f, dLumOx = 0.0f;
        std::vector<float> dImgCw = renderToLinear(dskCw, cam, set, 64u, 48u, 16u, &dLumCw);
        std::vector<float> dImgOx = renderToLinear(dskOx, cam, set, 64u, 48u, 16u, &dLumOx);
        float dbLum = Luminance(samplePixelMean(dImgCw, 64u, 48u, sbx, sby, 1));
        float ddLum = Luminance(samplePixelMean(dImgCw, 64u, 48u, sdx, sdy, 1));
        float diskIesOxRel = fabsf(dLumOx - dLumCw) / fmaxf(1e-4f, dLumCw);
        float dRmseOx = computeReinhardRmse(dImgCw, dImgOx);
        TEST_ASSERT(!dImgCw.empty() && !dImgOx.empty() && dbLum > 6.0f * ddLum &&
                        diskIesOxRel < 0.03f && dRmseOx < 0.03f,
                    "Analytic kDisk IES lobe or OptiX/CWBVH8 parity failed");
    }

    // Part B: Gobo spotlight with goboAspect=2.0 and goboRollRad=45 deg
    float goboOxRel = 0.0f;
    float goboRollDiff = 0.0f;
    {
        HostTexture goboTex;
        goboTex.width = 64u;
        goboTex.height = 64u;
        goboTex.wrap = TextureWrap::kBlack;
        goboTex.wrapV = TextureWrap::kBlack;
        goboTex.isHDR = true;
        goboTex.rgbaLinear.resize(64u * 64u * 4u, 1.0f);
        for (uint32_t y = 0u; y < 64u; ++y) {
            float v = (static_cast<float>(y) + 0.5f) / 64.0f;
            bool inStripe = fabsf(v - 0.5f) < 0.14f;
            for (uint32_t x = 0u; x < 64u; ++x) {
                size_t idx = (static_cast<size_t>(y) * 64u + x) * 4u;
                Vec3f c = inStripe ? Vec3f(2.0f, 0.2f, 0.2f) : Vec3f(0.2f, 0.2f, 0.6f);
                goboTex.rgbaLinear[idx + 0u] = c.x;
                goboTex.rgbaLinear[idx + 1u] = c.y;
                goboTex.rgbaLinear[idx + 2u] = c.z;
                goboTex.rgbaLinear[idx + 3u] = 1.0f;
            }
        }

        SceneData sc;
        uint32_t mWall = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.8f, 0.8f, 0.8f)));
        AddQuad(sc, Point3f(-4.0f, -3.0f, 0.0f), Point3f(4.0f, -3.0f, 0.0f),
                Point3f(4.0f, 3.0f, 0.0f), Point3f(-4.0f, 3.0f, 0.0f), mWall);
        sc.textures.push_back(goboTex);

        GpuPunctualLight gobo{};
        gobo.type = static_cast<uint32_t>(PunctualLightType::kSpot);
        gobo.flags = kPunctualFlagGobo;
        gobo.position = Point3f(0.0f, 0.0f, 2.0f);
        gobo.direction = Vec3f(0.0f, 0.0f, -1.0f);
        gobo.edgeU = Vec3f(1.0f, 0.0f, 0.0f);
        gobo.cosOuter = cosf(Radians(22.5f)); // fov=45 -> half-height on wall = 0.8284
        gobo.cosInner = gobo.cosOuter;
        gobo.goboAspect = 2.0f; // half-width on wall = 1.6569
        gobo.goboRollRad = 0.0f;
        gobo.colorIntensity = Vec3f(12.0f);
        gobo.SetProfileTexId(0);
        sc.punctualLights.push_back(gobo);

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.0f, 5.0f);
        cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 46.0f;

        SceneResource resUnrolled;
        resUnrolled.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        constexpr uint32_t kW = 96u;
        constexpr uint32_t kH = 72u;
        RenderSettings set;
        set.maxDepth = 2;
        float lumUnrolled = 0.0f;
        std::vector<float> imgUnrolled =
            renderToLinear(resUnrolled, cam, set, kW, kH, 8u, &lumUnrolled);

        int wx = 0, wy = 0, vx = 0, vy = 0, ox = 0, oy = 0, dx = 0, dy = 0;
        TEST_ASSERT(projectToPixel(cam, kW, kH, Point3f(1.35f, 0.0f, 0.0f), &wx, &wy) &&
                        projectToPixel(cam, kW, kH, Point3f(0.0f, 1.35f, 0.0f), &vx, &vy) &&
                        projectToPixel(cam, kW, kH, Point3f(1.90f, 0.0f, 0.0f), &ox, &oy) &&
                        projectToPixel(cam, kW, kH, Point3f(0.65f, -0.65f, 0.0f), &dx, &dy),
                    "Gobo target projection out of frame");
        Vec3f pixWide = samplePixelMean(imgUnrolled, kW, kH, wx, wy, 1);
        Vec3f pixTallOut = samplePixelMean(imgUnrolled, kW, kH, vx, vy, 1);
        Vec3f pixWideOut = samplePixelMean(imgUnrolled, kW, kH, ox, oy, 1);
        Vec3f pixDiagUnrolled = samplePixelMean(imgUnrolled, kW, kH, dx, dy, 1);
        TEST_ASSERT(pixWide.x > 0.25f && pixWide.x > 2.0f * pixWide.z &&
                        Luminance(pixTallOut) < 1e-4f && Luminance(pixWideOut) < 1e-4f &&
                        pixDiagUnrolled.z > pixDiagUnrolled.x,
                    "Gobo aspect=2.0 or border clipping failed");

        sc.punctualLights[0].goboRollRad = Radians(45.0f);
        SceneResource resRolledCw, resRolledOx;
        resRolledCw.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        resRolledOx.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        float lumRolledCw = 0.0f, lumRolledOx = 0.0f;
        std::vector<float> imgRolledCw =
            renderToLinear(resRolledCw, cam, set, kW, kH, 8u, &lumRolledCw);
        std::vector<float> imgRolledOx =
            renderToLinear(resRolledOx, cam, set, kW, kH, 8u, &lumRolledOx);

        int cx = 0, cy = 0;
        TEST_ASSERT(projectToPixel(cam, kW, kH, Point3f(0.65f, 0.65f, 0.0f), &cx, &cy),
                    "Gobo clipped diag out of frame");
        Vec3f pixDiagRolled = samplePixelMean(imgRolledCw, kW, kH, dx, dy, 1);
        Vec3f pixDiagClipped = samplePixelMean(imgRolledCw, kW, kH, cx, cy, 1);
        goboRollDiff = computeReinhardRmse(imgUnrolled, imgRolledCw);
        goboOxRel = fabsf(lumRolledOx - lumRolledCw) / fmaxf(1e-4f, lumRolledCw);
        float rmseGoboOx = computeReinhardRmse(imgRolledCw, imgRolledOx);
        TEST_ASSERT(!imgRolledCw.empty() && !imgRolledOx.empty() &&
                        pixDiagRolled.x > 2.0f * pixDiagRolled.z &&
                        Luminance(pixDiagClipped) < 1e-4f && goboRollDiff > 0.05f &&
                        goboOxRel < 0.03f && rmseGoboOx < 0.03f,
                    "Gobo 45-deg roll or OptiX/CWBVH8 parity failed");
    }

    std::printf("[PASS] TestP23IesAndGoboGpuOracle (iesContrast=%.2f iesSeam=%.4f "
                "iesOxRel=%.4f iesSpecRel=%.4f sphOxRel=%.4f goboRollRmse=%.4f "
                "goboOxRel=%.4f)\n",
                iesContrast, iesSeamDiff, iesOxRel, iesSpecRel, sphereIesOxRel, goboRollDiff,
                goboOxRel);
    return true;
}

bool TestP23EnvPortalsAndHillaireSkyGpuOracle() {
    auto renderToLinear = [](const SceneResource& res, const CameraParams& cam,
                             const RenderSettings& set, uint32_t w, uint32_t h, uint32_t spp,
                             float* lumOut) -> std::vector<float> {
        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        integ.RenderSamples(res, cam, set, spp);
        integ.ResolveAOVs();
        std::vector<float> col = integ.Film().linearColor.DownloadVector();
        float lumSum = 0.0f;
        for (uint32_t i = 0u; i < w * h; ++i) {
            Vec3f c(col[i * 3u], col[i * 3u + 1u], col[i * 3u + 2u]);
            if (!IsFinite(c)) return {};
            lumSum += Luminance(c);
        }
        if (lumOut != nullptr) *lumOut = lumSum / static_cast<float>(w * h);
        return col;
    };

    auto computeReinhardRmse = [](const std::vector<float>& a,
                                  const std::vector<float>& b) -> float {
        if (a.size() != b.size() || a.empty()) return 1e9f;
        float sq = 0.0f;
        for (size_t i = 0u; i < a.size(); ++i) {
            float ta = fmaxf(0.0f, a[i]) / (1.0f + fmaxf(0.0f, a[i]));
            float tb = fmaxf(0.0f, b[i]) / (1.0f + fmaxf(0.0f, b[i]));
            float d = ta - tb;
            sq += d * d;
        }
        return sqrtf(sq / static_cast<float>(a.size()));
    };

    auto roiMeanAndVariance = [](const std::vector<float>& col, uint32_t w, uint32_t x0,
                                 uint32_t y0, uint32_t x1, uint32_t y1, Vec3f* meanOut,
                                 float* lumVarOut) {
        double sumLum = 0.0;
        double sumLum2 = 0.0;
        Vec3f rgbSum(0.0f);
        uint32_t count = 0u;
        for (uint32_t y = y0; y < y1; ++y) {
            for (uint32_t x = x0; x < x1; ++x) {
                const size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
                Vec3f c(col[idx], col[idx + 1u], col[idx + 2u]);
                float l = Luminance(c);
                rgbSum += c;
                sumLum += static_cast<double>(l);
                sumLum2 += static_cast<double>(l) * static_cast<double>(l);
                ++count;
            }
        }
        double n = static_cast<double>(std::max(1u, count));
        double meanL = sumLum / n;
        double varL = std::max(0.0, sumLum2 / n - meanL * meanL);
        if (meanOut != nullptr) *meanOut = rgbSum / static_cast<float>(std::max(1u, count));
        if (lumVarOut != nullptr) *lumVarOut = static_cast<float>(varL);
    };

    // Part A: Portal Light variance reduction (>= 2x lower) & unbiasedness + CWBVH8/OptiX parity.
    float portalUnbiasedRel = 0.0f;
    float portalVarRatio = 0.0f;
    float portalOxRel = 0.0f;
    {
        constexpr uint32_t kW = 64u;
        constexpr uint32_t kH = 64u;
        SceneData sc;
        uint32_t wallMat = 0u;
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.65f, 0.65f, 0.65f)));
        // Floor
        AddQuad(sc, Point3f(-2.0f, 0.0f, -2.0f), Point3f(-2.0f, 0.0f, 2.0f),
                Point3f(2.0f, 0.0f, 2.0f), Point3f(2.0f, 0.0f, -2.0f), wallMat);
        // Back wall (-Z), Front wall (+Z), Left wall (-X), Right wall (+X)
        AddQuad(sc, Point3f(-2.0f, 0.0f, -2.0f), Point3f(2.0f, 0.0f, -2.0f),
                Point3f(2.0f, 3.0f, -2.0f), Point3f(-2.0f, 3.0f, -2.0f), wallMat);
        AddQuad(sc, Point3f(2.0f, 0.0f, 2.0f), Point3f(-2.0f, 0.0f, 2.0f),
                Point3f(-2.0f, 3.0f, 2.0f), Point3f(2.0f, 3.0f, 2.0f), wallMat);
        AddQuad(sc, Point3f(-2.0f, 0.0f, 2.0f), Point3f(-2.0f, 0.0f, -2.0f),
                Point3f(-2.0f, 3.0f, -2.0f), Point3f(-2.0f, 3.0f, 2.0f), wallMat);
        AddQuad(sc, Point3f(2.0f, 0.0f, -2.0f), Point3f(2.0f, 0.0f, 2.0f),
                Point3f(2.0f, 3.0f, 2.0f), Point3f(2.0f, 3.0f, -2.0f), wallMat);
        // Ceiling with small 0.6 x 0.6 window centered at (0, 3.0, 0)
        constexpr float kHWin = 0.30f;
        AddQuad(sc, Point3f(-2.0f, 3.0f, -2.0f), Point3f(-kHWin, 3.0f, -2.0f),
                Point3f(-kHWin, 3.0f, 2.0f), Point3f(-2.0f, 3.0f, 2.0f), wallMat);
        AddQuad(sc, Point3f(kHWin, 3.0f, -2.0f), Point3f(2.0f, 3.0f, -2.0f),
                Point3f(2.0f, 3.0f, 2.0f), Point3f(kHWin, 3.0f, 2.0f), wallMat);
        AddQuad(sc, Point3f(-kHWin, 3.0f, -2.0f), Point3f(kHWin, 3.0f, -2.0f),
                Point3f(kHWin, 3.0f, -kHWin), Point3f(-kHWin, 3.0f, -kHWin), wallMat);
        AddQuad(sc, Point3f(-kHWin, 3.0f, kHWin), Point3f(kHWin, 3.0f, kHWin),
                Point3f(kHWin, 3.0f, 2.0f), Point3f(-kHWin, 3.0f, 2.0f), wallMat);

        HostEnvMap portalEnv;
        portalEnv.width = 32u;
        portalEnv.height = 16u;
        portalEnv.rgbaFloat.assign(static_cast<size_t>(32u) * 16u * 4u, 15.0f);
        sc.SetPrimaryEnvMap(std::move(portalEnv), "", 1.0f, 0.0f);

        CameraParams cam;
        cam.position = Point3f(0.0f, 1.4f, 1.5f);
        cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 42.0f;

        RenderSettings set;
        set.maxDepth = 10;
        set.rrStartDepth = 8;
        set.enableRestirDI = false;
        set.samplerType = SamplerType::kZSobol;

        SceneResource resOffCw;
        resOffCw.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        float lumOffLow = 0.0f, lumOffHigh = 0.0f;
        std::vector<float> imgOffLow = renderToLinear(resOffCw, cam, set, kW, kH, 8u, &lumOffLow);
        std::vector<float> imgOffHigh =
            renderToLinear(resOffCw, cam, set, kW, kH, 512u, &lumOffHigh);

        sc.portals.push_back(
            MakePortalLight(Point3f(-kHWin, 3.0f, -kHWin), Point3f(kHWin, 3.0f, -kHWin),
                            Point3f(kHWin, 3.0f, kHWin), Point3f(-kHWin, 3.0f, kHWin)));
        SceneResource resOnCw, resOnOx;
        resOnCw.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        resOnOx.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        float lumOnLow = 0.0f, lumOnHigh = 0.0f, lumOnOx = 0.0f;
        std::vector<float> imgOnLow = renderToLinear(resOnCw, cam, set, kW, kH, 8u, &lumOnLow);
        std::vector<float> imgOnHigh = renderToLinear(resOnCw, cam, set, kW, kH, 64u, &lumOnHigh);
        std::vector<float> imgOnOx = renderToLinear(resOnOx, cam, set, kW, kH, 64u, &lumOnOx);

        float varOff = 0.0f, varOn = 0.0f;
        roiMeanAndVariance(imgOffLow, kW, 18u, 18u, 46u, 46u, nullptr, &varOff);
        roiMeanAndVariance(imgOnLow, kW, 18u, 18u, 46u, 46u, nullptr, &varOn);
        portalVarRatio = varOff / fmaxf(1e-9f, varOn);
        portalUnbiasedRel = fabsf(lumOnHigh - lumOffHigh) / fmaxf(1e-4f, lumOffHigh);
        portalOxRel = fabsf(lumOnOx - lumOnHigh) / fmaxf(1e-4f, lumOnHigh);
        float rmseOx = computeReinhardRmse(imgOnHigh, imgOnOx);
        TEST_ASSERT(lumOffHigh > 0.05f && portalVarRatio >= 2.0f && portalUnbiasedRel < 0.04f &&
                        portalOxRel < 0.03f && rmseOx < 0.03f,
                    "Portal light variance reduction, unbiasedness, or OptiX parity failed");
    }

    // Part B: Fallback procedural sky NEE + multiple infinite lights + 3D rotation + RGB tint.
    float procSkyOxRel = 0.0f;
    float procSkySpecRel = 0.0f;
    float multiInfOxRel = 0.0f;
    float multiInfSpecRel = 0.0f;
    {
        constexpr uint32_t kW = 64u;
        constexpr uint32_t kH = 64u;
        SceneData scSky;
        scSky.materials.push_back(MakeMatteMaterial(Vec3f(0.7f, 0.7f, 0.7f)));
        AddQuad(scSky, Point3f(-4.0f, 0.0f, -4.0f), Point3f(-4.0f, 0.0f, 4.0f),
                Point3f(4.0f, 0.0f, 4.0f), Point3f(4.0f, 0.0f, -4.0f), 0u);
        AddSphere(scSky, Point3f(0.0f, 0.7f, 0.0f), 0.7f, 0u);
        scSky.enableSky = true;
        scSky.skyIntensity = 2.0f;

        CameraParams cam;
        cam.position = Point3f(0.0f, 1.2f, 3.2f);
        cam.lookAt = Point3f(0.0f, 0.6f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 42.0f;

        RenderSettings set;
        set.maxDepth = 3;
        set.rrStartDepth = 3;
        set.enableRestirDI = false;

        SceneResource resSkyCw, resSkyOx;
        resSkyCw.Build(scSky, 0u, "", RayTraceBackend::kCWBVH8);
        resSkyOx.Build(scSky, 0u, "", RayTraceBackend::kOptiX);
        float lumCw = 0.0f, lumOx = 0.0f, lumSp = 0.0f;
        std::vector<float> imgCw = renderToLinear(resSkyCw, cam, set, kW, kH, 16u, &lumCw);
        std::vector<float> imgOx = renderToLinear(resSkyOx, cam, set, kW, kH, 16u, &lumOx);
        RenderSettings setSp = set;
        setSp.enableSpectral = true;
        std::vector<float> imgSp = renderToLinear(resSkyCw, cam, setSp, kW, kH, 16u, &lumSp);
        procSkyOxRel = fabsf(lumOx - lumCw) / fmaxf(1e-4f, lumCw);
        procSkySpecRel = fabsf(lumSp - lumCw) / fmaxf(1e-4f, lumCw);
        TEST_ASSERT(lumCw > 0.2f && procSkyOxRel < 0.03f && procSkySpecRel < 0.04f &&
                        computeReinhardRmse(imgCw, imgOx) < 0.03f &&
                        computeReinhardRmse(imgCw, imgSp) < 0.04f,
                    "Fallback procedural sky NEE parity failed");

        HostEnvMap zenithEnv;
        zenithEnv.width = 64u;
        zenithEnv.height = 32u;
        zenithEnv.rgbaFloat.assign(static_cast<size_t>(64u) * 32u * 4u, 0.02f);
        for (uint32_t y = 0u; y < 5u; ++y) {
            for (uint32_t x = 0u; x < 64u; ++x) {
                const size_t idx = (static_cast<size_t>(y) * 64u + x) * 4u;
                zenithEnv.rgbaFloat[idx] = 8.0f;
                zenithEnv.rgbaFloat[idx + 1u] = 8.0f;
                zenithEnv.rgbaFloat[idx + 2u] = 8.0f;
            }
        }
        SceneData scMulti;
        scMulti.materials.push_back(MakeMatteMaterial(Vec3f(0.75f, 0.75f, 0.75f)));
        AddSphere(scMulti, Point3f(0.0f, 0.0f, 0.0f), 0.9f, 0u);
        HostInfiniteLight ilRed;
        ilRed.envMap = zenithEnv;
        ilRed.tint = Vec3f(3.0f, 0.1f, 0.1f);
        ilRed.rotEulerDeg = Vec3f(0.0f, 0.0f, 90.0f);
        scMulti.infiniteLights.push_back(ilRed);
        HostInfiniteLight ilBlue;
        ilBlue.envMap = zenithEnv;
        ilBlue.tint = Vec3f(0.1f, 0.1f, 3.0f); // Blue lobe rotated from +Y toward +X
        ilBlue.rotEulerDeg = Vec3f(0.0f, 0.0f, -90.0f);
        scMulti.infiniteLights.push_back(ilBlue);

        CameraParams camSph;
        camSph.position = Point3f(0.0f, 0.0f, 2.8f);
        camSph.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        camSph.up = Vec3f(0.0f, 1.0f, 0.0f);
        camSph.vfovDeg = 42.0f;

        SceneResource resMultiCw, resMultiOx;
        resMultiCw.Build(scMulti, 0u, "", RayTraceBackend::kCWBVH8);
        resMultiOx.Build(scMulti, 0u, "", RayTraceBackend::kOptiX);
        float mCw = 0.0f, mOx = 0.0f, mSp = 0.0f;
        std::vector<float> imgMCw = renderToLinear(resMultiCw, camSph, set, kW, kH, 16u, &mCw);
        std::vector<float> imgMOx = renderToLinear(resMultiOx, camSph, set, kW, kH, 16u, &mOx);
        std::vector<float> imgMSp = renderToLinear(resMultiCw, camSph, setSp, kW, kH, 16u, &mSp);
        Vec3f leftSph(0.0f), rightSph(0.0f);
        roiMeanAndVariance(imgMCw, kW, 18u, 26u, 28u, 38u, &leftSph, nullptr);
        roiMeanAndVariance(imgMCw, kW, 36u, 26u, 46u, 38u, &rightSph, nullptr);
        multiInfOxRel = fabsf(mOx - mCw) / fmaxf(1e-4f, mCw);
        multiInfSpecRel = fabsf(mSp - mCw) / fmaxf(1e-4f, mCw);
        TEST_ASSERT(leftSph.x > leftSph.z * 2.5f && rightSph.z > rightSph.x * 2.5f &&
                        multiInfOxRel < 0.03f && multiInfSpecRel < 0.04f &&
                        computeReinhardRmse(imgMCw, imgMOx) < 0.03f &&
                        computeReinhardRmse(imgMCw, imgMSp) < 0.04f,
                    "Multiple infinite lights with 3D rotation and RGB tint failed");
    }

    // Part C: Hillaire physical sky + analytic sun disk MIS + aerial perspective.
    float sunPeakRatio = 0.0f;
    float skyOxRel = 0.0f;
    float skySpecRel = 0.0f;
    float aerialDiffRmse = 0.0f;
    float aerialOxRel = 0.0f;
    {
        constexpr uint32_t kW = 64u;
        constexpr uint32_t kH = 64u;
        SceneData scSky;
        scSky.materials.push_back(MakeMatteMaterial(Vec3f(0.55f, 0.55f, 0.55f)));
        scSky.materials.push_back(MakePrincipledMaterial(Vec3f(0.9f, 0.9f, 0.9f), 0.95f, 0.08f));
        AddQuad(scSky, Point3f(-8.0f, 0.0f, -8.0f), Point3f(-8.0f, 0.0f, 8.0f),
                Point3f(8.0f, 0.0f, 8.0f), Point3f(8.0f, 0.0f, -8.0f), 0u);
        AddSphere(scSky, Point3f(0.0f, 0.65f, 0.0f), 0.65f, 1u);
        scSky.usePhysicalSky = true;
        scSky.physicalSky.sunElevationDeg = 20.0f;
        scSky.physicalSky.sunAzimuthDeg = -90.0f;
        scSky.physicalSky.turbidity = 2.2f;
        scSky.physicalSky.sunAngularRadiusDeg = 1.5f;

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.9f, 3.0f);
        cam.lookAt = Point3f(0.0f, 1.4f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 50.0f;

        RenderSettings set;
        set.maxDepth = 3;
        set.rrStartDepth = 3;
        set.enableRestirDI = false;

        SceneResource resCw, resOx;
        resCw.Build(scSky, 0u, "", RayTraceBackend::kCWBVH8);
        resOx.Build(scSky, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(resCw.PunctualLightCount() == 0u && resCw.View().sunDisk != nullptr,
                    "Physical sky should not have duplicate directional lights");

        float lumCw = 0.0f, lumOx = 0.0f, lumSp = 0.0f;
        std::vector<float> imgCw = renderToLinear(resCw, cam, set, kW, kH, 16u, &lumCw);
        std::vector<float> imgOx = renderToLinear(resOx, cam, set, kW, kH, 16u, &lumOx);
        RenderSettings setSp = set;
        setSp.enableSpectral = true;
        std::vector<float> imgSp = renderToLinear(resCw, cam, setSp, kW, kH, 16u, &lumSp);

        float maxUpperCenter = 0.0f;
        for (uint32_t y = 2u; y < 30u; ++y) {
            for (uint32_t x = 22u; x < 42u; ++x) {
                const size_t idx = (static_cast<size_t>(y) * kW + x) * 3u;
                maxUpperCenter = std::max(
                    maxUpperCenter, Luminance(Vec3f(imgCw[idx], imgCw[idx + 1u], imgCw[idx + 2u])));
            }
        }
        Vec3f cornerSky(0.0f);
        roiMeanAndVariance(imgCw, kW, 2u, 2u, 12u, 12u, &cornerSky, nullptr);
        sunPeakRatio = maxUpperCenter / fmaxf(1e-4f, Luminance(cornerSky));
        skyOxRel = fabsf(lumOx - lumCw) / fmaxf(1e-4f, lumCw);
        skySpecRel = fabsf(lumSp - lumCw) / fmaxf(1e-4f, lumCw);
        TEST_ASSERT(sunPeakRatio > 15.0f && skyOxRel < 0.04f && skySpecRel < 0.05f &&
                        computeReinhardRmse(imgCw, imgOx) < 0.04f &&
                        computeReinhardRmse(imgCw, imgSp) < 0.05f,
                    "Hillaire physical sky or analytic sun disk MIS parity failed");

        SceneData scSkyBoost = scSky;
        SceneLightingCliOverrides skyOv;
        skyOv.physicalSky = true;
        skyOv.envIntensity = 2.5f;
        TEST_ASSERT(ApplyLightingOverrides(skyOv, &scSkyBoost),
                    "ApplyLightingOverrides failed on physical sky scene");
        SceneResource resBoost;
        resBoost.Build(scSkyBoost, 0u, "", RayTraceBackend::kCWBVH8);
        float lumBoost = 0.0f;
        (void)renderToLinear(resBoost, cam, set, kW, kH, 8u, &lumBoost);
        TEST_ASSERT(fabsf((lumBoost / fmaxf(1e-4f, lumCw)) - 2.5f) < 0.15f,
                    "Physical sky CLI envIntensity override did not scale rendered radiance");

        HostEnvMap greenEnv;
        greenEnv.width = 8u;
        greenEnv.height = 4u;
        greenEnv.rgbaFloat.resize(8u * 4u * 4u);
        for (size_t pi = 0u; pi < 32u; ++pi) {
            greenEnv.rgbaFloat[pi * 4u + 0u] = 0.05f;
            greenEnv.rgbaFloat[pi * 4u + 1u] = 4.0f;
            greenEnv.rgbaFloat[pi * 4u + 2u] = 0.05f;
            greenEnv.rgbaFloat[pi * 4u + 3u] = 1.0f;
        }
        resBoost.SetEnvMap(greenEnv, 1.0f, 0.0f);
        float lumGreen = 0.0f;
        std::vector<float> imgGreen = renderToLinear(resBoost, cam, set, kW, kH, 8u, &lumGreen);
        Vec3f greenCorner(0.0f);
        roiMeanAndVariance(imgGreen, kW, 2u, 2u, 12u, 12u, &greenCorner, nullptr);
        TEST_ASSERT(greenCorner.y > 3.5f && greenCorner.y > 20.0f * greenCorner.x &&
                        greenCorner.y > 20.0f * greenCorner.z,
                    "SetEnvMap did not replace physical sky with HDRI on GPU");

        // Aerial perspective over 3 km distance
        SceneData scApOff;
        scApOff.materials.push_back(MakeMatteMaterial(Vec3f(0.15f, 0.10f, 0.08f)));
        AddQuad(scApOff, Point3f(-3000.0f, -1500.0f, -3500.0f),
                Point3f(3000.0f, -1500.0f, -3500.0f), Point3f(3000.0f, 1500.0f, -3500.0f),
                Point3f(-3000.0f, 1500.0f, -3500.0f), 0u);
        scApOff.usePhysicalSky = true;
        scApOff.physicalSky.sunElevationDeg = 25.0f;
        scApOff.physicalSky.sunAzimuthDeg = 45.0f;
        scApOff.physicalSky.turbidity = 3.0f;
        scApOff.physicalSky.enableAerialPerspective = false;

        SceneData scApOn = scApOff;
        scApOn.physicalSky.enableAerialPerspective = true;
        scApOn.physicalSky.aerialPerspectiveScale = 1.0f;

        CameraParams camDist;
        camDist.position = Point3f(0.0f, 10.0f, 0.0f);
        camDist.lookAt = Point3f(0.0f, 10.0f, -3500.0f);
        camDist.up = Vec3f(0.0f, 1.0f, 0.0f);
        camDist.vfovDeg = 35.0f;

        SceneResource resApOff, resApOnCw, resApOnOx;
        resApOff.Build(scApOff, 0u, "", RayTraceBackend::kCWBVH8);
        resApOnCw.Build(scApOn, 0u, "", RayTraceBackend::kCWBVH8);
        resApOnOx.Build(scApOn, 0u, "", RayTraceBackend::kOptiX);
        float lumApOff = 0.0f, lumApOnCw = 0.0f, lumApOnOx = 0.0f;
        std::vector<float> imgApOff = renderToLinear(resApOff, camDist, set, kW, kH, 8u, &lumApOff);
        std::vector<float> imgApOnCw =
            renderToLinear(resApOnCw, camDist, set, kW, kH, 8u, &lumApOnCw);
        std::vector<float> imgApOnOx =
            renderToLinear(resApOnOx, camDist, set, kW, kH, 8u, &lumApOnOx);
        aerialDiffRmse = computeReinhardRmse(imgApOff, imgApOnCw);
        aerialOxRel = fabsf(lumApOnOx - lumApOnCw) / fmaxf(1e-4f, lumApOnCw);
        TEST_ASSERT(aerialDiffRmse > 0.05f && lumApOnCw > lumApOff && aerialOxRel < 0.03f &&
                        computeReinhardRmse(imgApOnCw, imgApOnOx) < 0.03f,
                    "Aerial perspective haze shift or OptiX parity failed");
    }

    std::printf("[PASS] TestP23EnvPortalsAndHillaireSkyGpuOracle (portalVar=%.2fx "
                "portalUnbiased=%.4f portalOxRel=%.4f procSkyOxRel=%.4f procSkySpecRel=%.4f "
                "multiOxRel=%.4f multiSpecRel=%.4f sunPeak=%.1fx skyOxRel=%.4f "
                "skySpecRel=%.4f apDiff=%.4f apOxRel=%.4f)\n",
                portalVarRatio, portalUnbiasedRel, portalOxRel, procSkyOxRel, procSkySpecRel,
                multiInfOxRel, multiInfSpecRel, sunPeakRatio, skyOxRel, skySpecRel, aerialDiffRmse,
                aerialOxRel);
    return true;
}

bool TestP24VolumetricTransportOracles() {
    auto renderLinear = [](const SceneResource& res, const CameraParams& cam,
                           const RenderSettings& set, uint32_t w, uint32_t h, uint32_t spp,
                           std::vector<float>* volAovOut = nullptr,
                           std::vector<float>* volScatterAovOut = nullptr) -> std::vector<float> {
        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        integ.RenderSamples(res, cam, set, spp);
        integ.ResolveAOVs();
        std::vector<float> col = integ.Film().linearColor.DownloadVector();
        for (uint32_t i = 0u; i < w * h; ++i) {
            Vec3f c(col[i * 3u], col[i * 3u + 1u], col[i * 3u + 2u]);
            if (!IsFinite(c)) return {};
        }
        if (volAovOut != nullptr) *volAovOut = integ.Film().linearVolume.DownloadVector();
        if (volScatterAovOut != nullptr) {
            *volScatterAovOut = integ.Film().linearVolumeScatter.DownloadVector();
        }
        return col;
    };

    auto roiMeanAndVar = [](const std::vector<float>& img, uint32_t w, uint32_t x0, uint32_t y0,
                            uint32_t x1, uint32_t y1, Vec3f* meanOut, float* lumVarOut) {
        Vec3f sum(0.0f);
        double lumSum = 0.0;
        double lumSq = 0.0;
        uint32_t n = 0u;
        for (uint32_t y = y0; y < y1; ++y) {
            for (uint32_t x = x0; x < x1; ++x) {
                size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
                Vec3f c(img[idx], img[idx + 1u], img[idx + 2u]);
                sum += c;
                double l = static_cast<double>(Luminance(c));
                lumSum += l;
                lumSq += l * l;
                ++n;
            }
        }
        if (meanOut != nullptr) {
            *meanOut = (n > 0u) ? (sum / static_cast<float>(n)) : Vec3f(0.0f);
        }
        if (lumVarOut != nullptr && n > 1u) {
            double mu = lumSum / static_cast<double>(n);
            *lumVarOut =
                static_cast<float>(std::max(0.0, lumSq / static_cast<double>(n) - mu * mu));
        }
    };

    // 1. Miller spectral tracking on strongly chromatic medium (sigma_t = (4.0, 0.2, 0.2)):
    //    Beer-Lambert match + RGB vs HWSS Spectral parity + CWBVH8 vs OptiX parity
    float millerBeerErr = 0.0f;
    float millerSpecRel = 0.0f;
    float millerOxRel = 0.0f;
    {
        SceneData sc;
        sc.enableSky = false;
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(sc, Point3f(-4.0f, -4.0f, -2.0f), Point3f(4.0f, -4.0f, -2.0f),
                Point3f(4.0f, 4.0f, -2.0f), Point3f(-4.0f, 4.0f, -2.0f), 0u,
                Vec3f(10.0f, 10.0f, 10.0f));
        sc.media.push_back(
            MakeBoundedHomogeneousMedium(Point3f(-4.0f, -4.0f, -1.5f), Point3f(4.0f, 4.0f, -0.5f),
                                         Vec3f(3.6f, 0.1f, 0.1f), Vec3f(0.4f, 0.1f, 0.1f), 0.0f));
        CameraParams cam;
        cam.position = Point3f(0.0f, 0.0f, 1.5f);
        cam.lookAt = Point3f(0.0f, 0.0f, -2.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 18.0f;

        SceneResource cwRes, oxRes;
        cwRes.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        oxRes.Build(sc, 0u, "", RayTraceBackend::kOptiX);

        RenderSettings setRgb;
        setRgb.maxDepth = 2;
        setRgb.volumeMaxDepth = 2;
        setRgb.enableEquiangular = false;
        RenderSettings setSpec = setRgb;
        setSpec.enableSpectral = true;

        constexpr uint32_t kW = 32u, kH = 32u;
        std::vector<float> imgCw = renderLinear(cwRes, cam, setRgb, kW, kH, 64u);
        std::vector<float> imgOx = renderLinear(oxRes, cam, setRgb, kW, kH, 64u);
        std::vector<float> imgSp = renderLinear(cwRes, cam, setSpec, kW, kH, 64u);
        TEST_ASSERT(!imgCw.empty() && !imgOx.empty() && !imgSp.empty(),
                    "Miller chromatic medium render failed");
        Vec3f mCw(0.0f), mOx(0.0f), mSp(0.0f);
        roiMeanAndVar(imgCw, kW, 10u, 10u, 22u, 22u, &mCw, nullptr);
        roiMeanAndVar(imgOx, kW, 10u, 10u, 22u, 22u, &mOx, nullptr);
        roiMeanAndVar(imgSp, kW, 10u, 10u, 22u, 22u, &mSp, nullptr);
        // Pure Beer-Lambert lower bound (10*exp(-4), 10*exp(-0.2), 10*exp(-0.2)) plus tiny
        // single-scatter in-scattering: red must be heavily attenuated while G/B stay high
        float expectedG = 10.0f * expf(-0.2f);
        float expectedR = 10.0f * expf(-4.0f);
        millerBeerErr = fabsf(mCw.y - expectedG) / expectedG;
        millerSpecRel = fabsf(Luminance(mSp) - Luminance(mCw)) / fmaxf(1e-4f, Luminance(mCw));
        millerOxRel = fabsf(Luminance(mOx) - Luminance(mCw)) / fmaxf(1e-4f, Luminance(mCw));
        TEST_ASSERT(mCw.x > expectedR * 0.85f && mCw.x < expectedR * 2.5f &&
                        mCw.y > 20.0f * mCw.x && millerBeerErr < 0.08f && millerSpecRel < 0.05f &&
                        millerOxRel < 0.02f,
                    "Miller chromatic medium failed Beer-Lambert or RGB/Spectral/OptiX parity");
    }

    // 2. Capless 2-level HDDA on high-majorant (>256 null steps) heterogeneous cloud + unbounded
    //    fog past old 60m horizon cutoff
    float thickRelErr = 0.0f;
    float thickOxRel = 0.0f;
    float infFogErr = 0.0f;
    {
        // Part 2a: 32^3 sparse volume where center ray traverses density=1.0 over L=2.0 (true
        // tau=2.0, T=exp(-2)=0.13534) while adjacent voxel in every center macro-cell has
        // density=160.0 -> majorant*L = 320 >> 128/256 old step caps!
        SceneData sc;
        sc.enableSky = false;
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(sc, Point3f(-3.0f, -3.0f, -3.0f), Point3f(3.0f, -3.0f, -3.0f),
                Point3f(3.0f, 3.0f, -3.0f), Point3f(-3.0f, 3.0f, -3.0f), 0u,
                Vec3f(10.0f, 10.0f, 10.0f));

        HostVolumeGrid grid;
        grid.nx = 32u;
        grid.ny = 32u;
        grid.nz = 32u;
        grid.bMin = Point3f(-1.0f, -1.0f, -1.0f);
        grid.bMax = Point3f(1.0f, 1.0f, 1.0f);
        grid.density.assign(32u * 32u * 32u, 1.0f);
        // Place density=160 spike at voxel (19, 19, iz) in adjacent macro-cell (cx=9,cy=9):
        // 3x3x3 macro-cell dilation propagates majorant 160*1.05=168 into center macro-cell (8,8),
        // requiring ~336 null steps (>128/256) while keeping 3 voxels of separation (0 trilinear
        // bleed) from the center ray through voxel (16, 16).
        for (uint32_t iz = 0u; iz < 32u; ++iz) {
            grid.density[(iz * 32u + 19u) * 32u + 19u] = 160.0f;
            grid.density[(iz * 32u + 12u) * 32u + 12u] = 160.0f;
        }
        sc.volumes.push_back(std::move(grid));

        GpuMedium hetMed{};
        hetMed.bMin = Point3f(-1.0f, -1.0f, -1.0f);
        hetMed.bMax = Point3f(1.0f, 1.0f, 1.0f);
        hetMed.sigmaA = Vec3f(1.0f, 1.0f, 1.0f);
        hetMed.sigmaS = Vec3f(0.0f, 0.0f, 0.0f);
        hetMed.type = static_cast<uint32_t>(MediumType::kHeterogeneousGrid);
        hetMed.isBounded = 1u;
        hetMed.volumeIdx = 0;
        hetMed.densityScale = 1.0f;
        hetMed.gridDim = 16u;
        sc.media.push_back(hetMed);

        CameraParams cam;
        // Aim straight through voxel (16, 16, iz) at world (0.015, 0.015, z), avoiding (17,17)
        cam.position = Point3f(0.015f, 0.015f, 2.0f);
        cam.lookAt = Point3f(0.015f, 0.015f, -3.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 0.6f;

        SceneResource cwRes, oxRes;
        cwRes.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        oxRes.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        RenderSettings set;
        set.maxDepth = 2;
        set.volumeMaxDepth = 2;
        set.enableEquiangular = false;
        std::vector<float> imgCw = renderLinear(cwRes, cam, set, 16u, 16u, 128u);
        std::vector<float> imgOx = renderLinear(oxRes, cam, set, 16u, 16u, 128u);
        TEST_ASSERT(!imgCw.empty() && !imgOx.empty(), "Thick heterogeneous cloud render failed");
        Vec3f mCw(0.0f), mOx(0.0f);
        roiMeanAndVar(imgCw, 16u, 6u, 6u, 10u, 10u, &mCw, nullptr);
        roiMeanAndVar(imgOx, 16u, 6u, 6u, 10u, 10u, &mOx, nullptr);
        float expectedL = 10.0f * expf(-2.0f);
        thickRelErr = fabsf(Luminance(mCw) - expectedL) / expectedL;
        thickOxRel = fabsf(Luminance(mOx) - Luminance(mCw)) / fmaxf(1e-4f, Luminance(mCw));
        TEST_ASSERT(thickRelErr < 0.08f && thickOxRel < 0.05f,
                    "High-majorant (>256 null steps) heterogeneous cloud showed step-cap bias");

        // Part 2b: Unbounded fog past old 60m horizon cutoff (z = -120)
        SceneData scInf;
        scInf.enableSky = false;
        scInf.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(scInf, Point3f(-30.0f, -30.0f, -120.0f), Point3f(30.0f, -30.0f, -120.0f),
                Point3f(30.0f, 30.0f, -120.0f), Point3f(-30.0f, 30.0f, -120.0f), 0u,
                Vec3f(20.0f, 20.0f, 20.0f));
        scInf.media.push_back(MakeHomogeneousMedium(Vec3f(0.02f), Vec3f(0.0f), 0.0f));
        CameraParams camInf;
        camInf.position = Point3f(0.0f, 0.0f, 0.0f);
        camInf.lookAt = Point3f(0.0f, 0.0f, -120.0f);
        camInf.up = Vec3f(0.0f, 1.0f, 0.0f);
        camInf.vfovDeg = 8.0f;
        SceneResource infRes;
        infRes.Build(scInf, 0u, "", RayTraceBackend::kCWBVH8);
        std::vector<float> imgInf = renderLinear(infRes, camInf, set, 16u, 16u, 16u);
        TEST_ASSERT(!imgInf.empty(), "Unbounded fog render failed");
        Vec3f mInf(0.0f);
        roiMeanAndVar(imgInf, 16u, 6u, 6u, 10u, 10u, &mInf, nullptr);
        float expectedInf = 20.0f * expf(-0.02f * 120.0f);
        infFogErr = fabsf(Luminance(mInf) - expectedInf) / expectedInf;
        TEST_ASSERT(infFogErr < 0.03f,
                    "Unbounded fog failed Beer-Lambert beyond old 60m horizon cutoff");
    }

    // 3. Planck blackbody * sigma_a(x) + Emissive-Volume NEE + heterogeneous med.emission
    float emVolFloorLum = 0.0f;
    float emVolOxRel = 0.0f;
    float emVolSpecRel = 0.0f;
    {
        SceneData sc;
        sc.enableSky = false;
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.85f, 0.85f, 0.85f)));
        AddQuad(sc, Point3f(-3.0f, 0.0f, 3.0f), Point3f(3.0f, 0.0f, 3.0f),
                Point3f(3.0f, 0.0f, -3.0f), Point3f(-3.0f, 0.0f, -3.0f), 0u);

        HostVolumeGrid fireGrid;
        fireGrid.nx = 16u;
        fireGrid.ny = 16u;
        fireGrid.nz = 16u;
        fireGrid.bMin = Point3f(-0.6f, 0.5f, -0.6f);
        fireGrid.bMax = Point3f(0.6f, 1.7f, 0.6f);
        fireGrid.density.assign(16u * 16u * 16u, 0.0f);
        fireGrid.temperature.assign(16u * 16u * 16u, 0.0f);
        for (uint32_t z = 0u; z < 16u; ++z) {
            for (uint32_t y = 0u; y < 16u; ++y) {
                for (uint32_t x = 0u; x < 16u; ++x) {
                    Vec3f uvw((static_cast<float>(x) + 0.5f) / 16.0f,
                              (static_cast<float>(y) + 0.5f) / 16.0f,
                              (static_cast<float>(z) + 0.5f) / 16.0f);
                    float r = Length(uvw - Vec3f(0.5f));
                    if (r < 0.42f) {
                        size_t idx = (static_cast<size_t>(z) * 16u + y) * 16u + x;
                        fireGrid.density[idx] = 1.0f;
                        fireGrid.temperature[idx] = 1.0f;
                    }
                }
            }
        }
        sc.volumes.push_back(fireGrid);

        GpuMedium fireMed{};
        fireMed.bMin = Point3f(-0.6f, 0.5f, -0.6f);
        fireMed.bMax = Point3f(0.6f, 1.7f, 0.6f);
        fireMed.sigmaA = Vec3f(1.5f, 1.5f, 1.5f);
        fireMed.sigmaS = Vec3f(0.1f, 0.1f, 0.1f);
        fireMed.type = static_cast<uint32_t>(MediumType::kHeterogeneousGrid);
        fireMed.isBounded = 1u;
        fireMed.volumeIdx = 0;
        fireMed.densityScale = 1.0f;
        fireMed.gridDim = 16u;
        fireMed.blackbodyIntensity = 2.0f;
        fireMed.blackbodyTempScale = 3200.0f;
        sc.media.push_back(fireMed);

        CameraParams cam;
        cam.position = Point3f(0.0f, 1.4f, 3.2f);
        cam.lookAt = Point3f(0.0f, 0.45f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 42.0f;

        SceneResource cwRes, oxRes;
        cwRes.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        oxRes.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(cwRes.Volumes().EmissiveCellCount() > 0u &&
                        cwRes.Volumes().EmissiveTotalPower() > 0.0f,
                    "Emissive volume alias table was not built for hot fire plume");

        RenderSettings setRgb;
        setRgb.maxDepth = 3;
        setRgb.volumeMaxDepth = 2;
        RenderSettings setSpec = setRgb;
        setSpec.enableSpectral = true;

        constexpr uint32_t kW = 48u, kH = 48u;
        std::vector<float> imgCw = renderLinear(cwRes, cam, setRgb, kW, kH, 32u);
        std::vector<float> imgOx = renderLinear(oxRes, cam, setRgb, kW, kH, 32u);
        std::vector<float> imgSp = renderLinear(cwRes, cam, setSpec, kW, kH, 32u);
        TEST_ASSERT(!imgCw.empty() && !imgOx.empty() && !imgSp.empty(),
                    "Emissive fire plume render failed");

        // Bottom-center ROI sees the diffuse white floor lit ONLY by emissive-volume NEE + bounce
        Vec3f flCw(0.0f), flOx(0.0f), flSp(0.0f);
        roiMeanAndVar(imgCw, kW, 14u, 32u, 34u, 44u, &flCw, nullptr);
        roiMeanAndVar(imgOx, kW, 14u, 32u, 34u, 44u, &flOx, nullptr);
        roiMeanAndVar(imgSp, kW, 14u, 32u, 34u, 44u, &flSp, nullptr);
        emVolFloorLum = Luminance(flCw);
        emVolOxRel = fabsf(Luminance(flOx) - emVolFloorLum) / fmaxf(1e-4f, emVolFloorLum);
        emVolSpecRel = fabsf(Luminance(flSp) - emVolFloorLum) / fmaxf(1e-4f, emVolFloorLum);
        TEST_ASSERT(emVolFloorLum > 0.05f && flCw.x > flCw.y && flCw.y > flCw.z &&
                        emVolOxRel < 0.05f && emVolSpecRel < 0.08f,
                    "Planck emissive-volume NEE floor illumination or parity failed");

        // Heterogeneous med.emission (non-blackbody green glow)
        SceneData scEm = sc;
        scEm.media[0].blackbodyIntensity = 0.0f;
        scEm.media[0].emission = Vec3f(0.1f, 4.0f, 0.2f);
        SceneResource emRes;
        emRes.Build(scEm, 0u, "", RayTraceBackend::kCWBVH8);
        std::vector<float> imgEm = renderLinear(emRes, cam, setRgb, 32u, 32u, 16u);
        Vec3f flEm(0.0f);
        roiMeanAndVar(imgEm, 32u, 10u, 22u, 22u, 30u, &flEm, nullptr);
        TEST_ASSERT(flEm.y > 0.05f && flEm.y > 5.0f * flEm.x,
                    "Heterogeneous med.emission was not honored in volume/NEE");
    }

    // 4. Equiangular sampling unbiasedness & variance reduction (>2.5x) on point light in fog
    float eqUnbiasedRel = 0.0f;
    float eqVarRatio = 0.0f;
    {
        SceneData sc;
        sc.enableSky = false;
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        GpuPunctualLight pt{};
        pt.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        pt.position = Point3f(0.18f, 0.0f, -2.5f);
        pt.colorIntensity = Vec3f(12.0f, 12.0f, 12.0f);
        sc.punctualLights.push_back(pt);
        sc.media.push_back(MakeHomogeneousMedium(Vec3f(0.02f), Vec3f(0.28f), 0.0f));

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.0f, 1.5f);
        cam.lookAt = Point3f(0.0f, 0.0f, -2.5f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 35.0f;

        SceneResource res;
        res.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);

        RenderSettings setEqOn;
        setEqOn.maxDepth = 2;
        setEqOn.volumeMaxDepth = 1;
        setEqOn.enableEquiangular = true;
        RenderSettings setEqOff = setEqOn;
        setEqOff.enableEquiangular = false;

        constexpr uint32_t kW = 48u, kH = 48u;
        std::vector<float> imgOnMean = renderLinear(res, cam, setEqOn, kW, kH, 64u);
        std::vector<float> imgOffMean = renderLinear(res, cam, setEqOff, kW, kH, 64u);
        Vec3f mOn(0.0f), mOff(0.0f);
        roiMeanAndVar(imgOnMean, kW, 4u, 4u, kW - 4u, kH - 4u, &mOn, nullptr);
        roiMeanAndVar(imgOffMean, kW, 4u, 4u, kW - 4u, kH - 4u, &mOff, nullptr);
        eqUnbiasedRel = fabsf(Luminance(mOn) - Luminance(mOff)) / fmaxf(1e-4f, Luminance(mOff));

        // Compare low-spp pixel-wise MSE against the converged equiangular reference across halo
        std::vector<float> imgOnLow = renderLinear(res, cam, setEqOn, kW, kH, 2u);
        std::vector<float> imgOffLow = renderLinear(res, cam, setEqOff, kW, kH, 2u);
        double mseOn = 0.0;
        double mseOff = 0.0;
        uint32_t cnt = 0u;
        for (uint32_t y = 16u; y < 32u; ++y) {
            for (uint32_t x = 16u; x < 36u; ++x) {
                size_t idx = (static_cast<size_t>(y) * kW + x) * 3u;
                double refL = static_cast<double>(
                    Luminance(Vec3f(imgOnMean[idx], imgOnMean[idx + 1u], imgOnMean[idx + 2u])));
                double onL = static_cast<double>(
                    Luminance(Vec3f(imgOnLow[idx], imgOnLow[idx + 1u], imgOnLow[idx + 2u])));
                double offL = static_cast<double>(
                    Luminance(Vec3f(imgOffLow[idx], imgOffLow[idx + 1u], imgOffLow[idx + 2u])));
                mseOn += (onL - refL) * (onL - refL);
                mseOff += (offL - refL) * (offL - refL);
                ++cnt;
            }
        }
        eqVarRatio = static_cast<float>(mseOff / std::max(1e-12, mseOn));
        TEST_ASSERT(Luminance(mOn) > 0.05f && eqUnbiasedRel < 0.06f && eqVarRatio > 2.5f,
                    "Equiangular MIS failed unbiasedness (<6%) or variance reduction (>2.5x)");
    }

    // 5. Phase functions (kRayleigh, kDualHG, kHgDraine, kMie) + spatially varying g
    float mieVsRayleigh = 0.0f;
    float phaseOxRel = 0.0f;
    float spatialGRatio = 0.0f;
    {
        auto renderPhaseSlab = [&](PhaseFunctionType pType, float g1, float g2, float blend,
                                   float alpha, RayTraceBackend backend) -> float {
            SceneData sc;
            sc.enableSky = false;
            sc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
            GpuPunctualLight dirL{};
            dirL.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
            // Light shines toward +Z (directly toward camera -> forward scatter angle)
            dirL.direction = Vec3f(0.0f, 0.0f, 1.0f);
            dirL.colorIntensity = Vec3f(6.0f, 6.0f, 6.0f);
            sc.punctualLights.push_back(dirL);
            GpuMedium m = MakeBoundedHomogeneousMedium(Point3f(-2.0f, -2.0f, -1.5f),
                                                       Point3f(2.0f, 2.0f, -0.5f), Vec3f(0.05f),
                                                       Vec3f(0.45f), g1);
            m.phaseType = static_cast<uint32_t>(pType);
            m.phaseG2 = g2;
            m.phaseBlend = blend;
            m.phaseAlpha = alpha;
            sc.media.push_back(m);

            CameraParams cam;
            cam.position = Point3f(0.0f, 0.0f, 1.8f);
            cam.lookAt = Point3f(0.0f, 0.0f, -1.0f);
            cam.up = Vec3f(0.0f, 1.0f, 0.0f);
            cam.vfovDeg = 20.0f;

            SceneResource res;
            res.Build(sc, 0u, "", backend);
            RenderSettings set;
            set.maxDepth = 2;
            set.volumeMaxDepth = 1;
            std::vector<float> img = renderLinear(res, cam, set, 24u, 24u, 16u);
            Vec3f mean(0.0f);
            roiMeanAndVar(img, 24u, 6u, 6u, 18u, 18u, &mean, nullptr);
            return Luminance(mean);
        };

        float lumRayleigh = renderPhaseSlab(PhaseFunctionType::kRayleigh, 0.0f, 0.0f, 0.0f, 1.0f,
                                            RayTraceBackend::kCWBVH8);
        float lumMie = renderPhaseSlab(PhaseFunctionType::kMie, 0.0f, 0.0f, 0.0f, 10.0f,
                                       RayTraceBackend::kCWBVH8);
        float lumDualCw = renderPhaseSlab(PhaseFunctionType::kDualHenyeyGreenstein, 0.75f, -0.35f,
                                          0.35f, 1.0f, RayTraceBackend::kCWBVH8);
        float lumDualOx = renderPhaseSlab(PhaseFunctionType::kDualHenyeyGreenstein, 0.75f, -0.35f,
                                          0.35f, 1.0f, RayTraceBackend::kOptiX);
        float lumDraineCw = renderPhaseSlab(PhaseFunctionType::kHgDraine, 0.6f, 0.75f, 0.5f, 2.0f,
                                            RayTraceBackend::kCWBVH8);
        float lumDraineOx = renderPhaseSlab(PhaseFunctionType::kHgDraine, 0.6f, 0.75f, 0.5f, 2.0f,
                                            RayTraceBackend::kOptiX);
        mieVsRayleigh = lumMie / fmaxf(1e-5f, lumRayleigh);
        phaseOxRel = std::max(fabsf(lumDualOx - lumDualCw) / fmaxf(1e-4f, lumDualCw),
                              fabsf(lumDraineOx - lumDraineCw) / fmaxf(1e-4f, lumDraineCw));
        TEST_ASSERT(lumRayleigh > 0.05f && mieVsRayleigh > 2.5f && lumDualCw > lumRayleigh &&
                        lumDraineCw > lumRayleigh && phaseOxRel < 0.04f,
                    "Phase function angular signatures or CWBVH8/OptiX parity failed");

        // Spatially varying g channel in sparse volume: left half g=+0.82 vs right half g=-0.72
        SceneData scG;
        scG.enableSky = false;
        scG.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        GpuPunctualLight dirL{};
        dirL.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
        dirL.direction = Vec3f(0.0f, 0.0f, 1.0f);
        dirL.colorIntensity = Vec3f(6.0f, 6.0f, 6.0f);
        scG.punctualLights.push_back(dirL);

        HostVolumeGrid gGrid;
        gGrid.nx = 16u;
        gGrid.ny = 16u;
        gGrid.nz = 16u;
        gGrid.bMin = Point3f(-1.5f, -1.0f, -1.0f);
        gGrid.bMax = Point3f(1.5f, 1.0f, 0.0f);
        gGrid.density.assign(16u * 16u * 16u, 0.8f);
        gGrid.gGrid.assign(16u * 16u * 16u, 0.0f);
        for (uint32_t z = 0u; z < 16u; ++z) {
            for (uint32_t y = 0u; y < 16u; ++y) {
                for (uint32_t x = 0u; x < 16u; ++x) {
                    size_t idx = (static_cast<size_t>(z) * 16u + y) * 16u + x;
                    gGrid.gGrid[idx] = (x < 8u) ? 0.82f : -0.72f;
                }
            }
        }
        scG.volumes.push_back(std::move(gGrid));
        GpuMedium gMed{};
        gMed.bMin = Point3f(-1.5f, -1.0f, -1.0f);
        gMed.bMax = Point3f(1.5f, 1.0f, 0.0f);
        gMed.sigmaA = Vec3f(0.05f);
        gMed.sigmaS = Vec3f(0.8f);
        gMed.type = static_cast<uint32_t>(MediumType::kHeterogeneousGrid);
        gMed.isBounded = 1u;
        gMed.volumeIdx = 0;
        gMed.densityScale = 1.0f;
        gMed.gridDim = 16u;
        scG.media.push_back(gMed);

        CameraParams camG;
        camG.position = Point3f(0.0f, 0.0f, 2.5f);
        camG.lookAt = Point3f(0.0f, 0.0f, -0.5f);
        camG.up = Vec3f(0.0f, 1.0f, 0.0f);
        camG.vfovDeg = 35.0f;
        SceneResource resG;
        resG.Build(scG, 0u, "", RayTraceBackend::kCWBVH8);
        RenderSettings setG;
        setG.maxDepth = 2;
        setG.volumeMaxDepth = 1;
        std::vector<float> imgG = renderLinear(resG, camG, setG, 32u, 24u, 24u);
        Vec3f mLeft(0.0f), mRight(0.0f);
        roiMeanAndVar(imgG, 32u, 4u, 8u, 12u, 16u, &mLeft, nullptr);
        roiMeanAndVar(imgG, 32u, 20u, 8u, 28u, 16u, &mRight, nullptr);
        spatialGRatio = Luminance(mLeft) / fmaxf(1e-5f, Luminance(mRight));
        TEST_ASSERT(spatialGRatio > 2.5f, "Spatially varying g channel did not produce asymmetry");
    }

    // 6. Dedicated volumeMaxDepth (1 vs 6 at fixed maxDepth=2) + linearVolume & linearVolumeScatter
    //    AOVs
    float multiScatterGain = 0.0f;
    float volAovCenter = 0.0f;
    float volScatterCenter = 0.0f;
    float volAovBg = 0.0f;
    {
        SceneData sc;
        sc.enableSky = false;
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(sc, Point3f(-1.5f, 2.2f, -1.5f), Point3f(1.5f, 2.2f, -1.5f),
                Point3f(1.5f, 2.2f, 1.5f), Point3f(-1.5f, 2.2f, 1.5f), 0u,
                Vec3f(18.0f, 18.0f, 18.0f));
        sc.media.push_back(MakeBoundedHomogeneousMedium(Point3f(-0.85f, -0.85f, -0.85f),
                                                        Point3f(0.85f, 0.85f, 0.85f), Vec3f(0.02f),
                                                        Vec3f(3.2f), 0.25f));

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.0f, 4.2f);
        cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 42.0f;

        SceneResource res;
        res.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);

        RenderSettings set1;
        set1.maxDepth = 2;
        set1.volumeMaxDepth = 1;
        RenderSettings set6 = set1;
        set6.volumeMaxDepth = 6;

        constexpr uint32_t kW = 48u, kH = 48u;
        std::vector<float> img1 = renderLinear(res, cam, set1, kW, kH, 32u);
        std::vector<float> volAov, volScatterAov;
        std::vector<float> img6 =
            renderLinear(res, cam, set6, kW, kH, 32u, &volAov, &volScatterAov);
        TEST_ASSERT(!img1.empty() && !img6.empty() && volAov.size() == kW * kH * 3u &&
                        volScatterAov.size() == kW * kH * 3u,
                    "volumeMaxDepth / Volume AOV render failed");

        for (size_t i = 0u; i < volAov.size(); ++i) {
            TEST_ASSERT(isfinite(volAov[i]) && volAov[i] >= 0.0f && isfinite(volScatterAov[i]) &&
                            volScatterAov[i] >= 0.0f,
                        "Volume AOV contained non-finite or negative value");
        }

        Vec3f c1(0.0f), c6(0.0f), vC(0.0f), vsC(0.0f), vBg(0.0f), vsBg(0.0f);
        roiMeanAndVar(img1, kW, 18u, 18u, 30u, 30u, &c1, nullptr);
        roiMeanAndVar(img6, kW, 18u, 18u, 30u, 30u, &c6, nullptr);
        roiMeanAndVar(volAov, kW, 18u, 18u, 30u, 30u, &vC, nullptr);
        roiMeanAndVar(volScatterAov, kW, 18u, 18u, 30u, 30u, &vsC, nullptr);
        roiMeanAndVar(volAov, kW, 0u, 0u, 5u, 5u, &vBg, nullptr);
        roiMeanAndVar(volScatterAov, kW, 0u, 0u, 5u, 5u, &vsBg, nullptr);

        multiScatterGain = Luminance(c6) / fmaxf(1e-5f, Luminance(c1));
        volAovCenter = Luminance(vC);
        volScatterCenter = Luminance(vsC);
        volAovBg = Luminance(vBg) + Luminance(vsBg);
        TEST_ASSERT(multiScatterGain > 1.25f && volAovCenter > 0.05f && volScatterCenter > 0.02f &&
                        volAovCenter >= volScatterCenter * 0.95f && volAovBg == 0.0f,
                    "volumeMaxDepth multi-scatter gain or Volume AOVs failed");
    }

    // 7. Multi-volume order independence ([cloud, fire] vs [fire, cloud])
    float multiVolOrderErr = 0.0f;
    {
        auto buildPairScene = [&](bool fireFirst) -> SceneData {
            SceneData sc;
            sc.enableSky = false;
            sc.materials.push_back(MakeMatteMaterial(Vec3f(0.4f)));
            // Bright backdrop quad behind overlapping volumes
            AddQuad(sc, Point3f(-2.0f, -2.0f, -2.0f), Point3f(2.0f, -2.0f, -2.0f),
                    Point3f(2.0f, 2.0f, -2.0f), Point3f(-2.0f, 2.0f, -2.0f), 0u,
                    Vec3f(2.0f, 2.0f, 2.0f));

            HostVolumeGrid cloudGrid;
            cloudGrid.nx = 8u;
            cloudGrid.ny = 8u;
            cloudGrid.nz = 8u;
            cloudGrid.bMin = Point3f(-0.9f, -0.9f, -0.9f);
            cloudGrid.bMax = Point3f(0.9f, 0.9f, 0.9f);
            cloudGrid.density.assign(512u, 0.7f);

            HostVolumeGrid fireGrid;
            fireGrid.nx = 8u;
            fireGrid.ny = 8u;
            fireGrid.nz = 8u;
            fireGrid.bMin = Point3f(-0.7f, -0.7f, -0.7f);
            fireGrid.bMax = Point3f(0.7f, 0.7f, 0.7f);
            fireGrid.density.assign(512u, 0.5f);
            fireGrid.temperature.assign(512u, 1.0f);

            GpuMedium cloudMed{};
            cloudMed.type = static_cast<uint32_t>(MediumType::kHeterogeneousGrid);
            cloudMed.bMin = cloudGrid.bMin;
            cloudMed.bMax = cloudGrid.bMax;
            cloudMed.sigmaA = Vec3f(0.25f, 0.35f, 0.45f);
            cloudMed.sigmaS = Vec3f(0.6f, 0.5f, 0.4f);
            cloudMed.densityScale = 1.0f;
            cloudMed.isBounded = 1u;
            cloudMed.gridDim = 16u;

            GpuMedium fireMed{};
            fireMed.type = static_cast<uint32_t>(MediumType::kHeterogeneousGrid);
            fireMed.bMin = fireGrid.bMin;
            fireMed.bMax = fireGrid.bMax;
            fireMed.sigmaA = Vec3f(0.3f, 0.3f, 0.3f);
            fireMed.sigmaS = Vec3f(0.15f, 0.15f, 0.15f);
            fireMed.densityScale = 1.0f;
            fireMed.blackbodyTempScale = 2200.0f;
            fireMed.blackbodyIntensity = 0.08f;
            fireMed.isBounded = 1u;
            fireMed.gridDim = 16u;

            if (fireFirst) {
                fireMed.volumeIdx = 0;
                cloudMed.volumeIdx = 1;
                sc.volumes.push_back(std::move(fireGrid));
                sc.volumes.push_back(std::move(cloudGrid));
                sc.media.push_back(fireMed);
                sc.media.push_back(cloudMed);
            } else {
                cloudMed.volumeIdx = 0;
                fireMed.volumeIdx = 1;
                sc.volumes.push_back(std::move(cloudGrid));
                sc.volumes.push_back(std::move(fireGrid));
                sc.media.push_back(cloudMed);
                sc.media.push_back(fireMed);
            }
            return sc;
        };

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.0f, 3.0f);
        cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 38.0f;
        RenderSettings set;
        set.maxDepth = 2;
        set.volumeMaxDepth = 2;

        SceneData scAB = buildPairScene(false);
        SceneData scBA = buildPairScene(true);
        SceneResource resAB, resBA;
        resAB.Build(scAB, 0u, "", RayTraceBackend::kCWBVH8);
        resBA.Build(scBA, 0u, "", RayTraceBackend::kCWBVH8);

        std::vector<float> imgAB = renderLinear(resAB, cam, set, 32u, 32u, 96u);
        std::vector<float> imgBA = renderLinear(resBA, cam, set, 32u, 32u, 96u);
        Vec3f mAB(0.0f), mBA(0.0f);
        roiMeanAndVar(imgAB, 32u, 10u, 10u, 22u, 22u, &mAB, nullptr);
        roiMeanAndVar(imgBA, 32u, 10u, 10u, 22u, 22u, &mBA, nullptr);
        float lumAB = Luminance(mAB);
        float lumBA = Luminance(mBA);
        multiVolOrderErr = fabsf(lumAB - lumBA) / fmaxf(1e-4f, 0.5f * (lumAB + lumBA));
        TEST_ASSERT(lumAB > 0.1f && multiVolOrderErr < 0.02f,
                    "Overlapping multi-volume [cloud, fire] vs [fire, cloud] order mismatch");
    }

    // 8. Glass sphere (matId > ifaceMatId, equal priority) inside a kInterface medium volume
    float glassInIfaceDiff = 0.0f;
    {
        auto buildGlassInIfaceScene = [&](bool withGlassSphere) -> SceneData {
            SceneData sc;
            sc.enableSky = false;
            // mat 0: kInterface fog box (lower matId, equal priority 10)
            sc.materials.push_back(MakeInterfaceMaterial(10u));
            sc.materials[0].flags |= kMatFlagHasExt;
            sc.materialExt.resize(4u);
            for (auto& ext : sc.materialExt)
                InitDefaultMaterialExt(&ext);
            sc.materialExt[0].insideMediumId = 0;
            // mat 1: bright left backdrop
            sc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
            // mat 2: dark right backdrop
            sc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
            // mat 3: kGlass sphere (matId 3 > ifaceMatId 0, equal priority 10!)
            sc.materials.push_back(MakeGlassMaterial(Vec3f(1.0f), Vec3f(1.0f), 1.52f, 0.0f));
            sc.materials[3].dielectricPriority = 10u;

            sc.media.push_back(MakeMeshBoundedHomogeneousMedium(Vec3f(0.02f), Vec3f(0.03f), 0.0f,
                                                                Vec3f(0.0f), 10u));

            // Split bright-left / dark-right background at z = -2 so refraction inverts left/right
            AddQuad(sc, Point3f(-4.0f, -3.0f, -2.0f), Point3f(0.0f, -3.0f, -2.0f),
                    Point3f(0.0f, 3.0f, -2.0f), Point3f(-4.0f, 3.0f, -2.0f), 1u,
                    Vec3f(6.0f, 6.0f, 6.0f));
            AddQuad(sc, Point3f(0.0f, -3.0f, -2.0f), Point3f(4.0f, -3.0f, -2.0f),
                    Point3f(4.0f, 3.0f, -2.0f), Point3f(0.0f, 3.0f, -2.0f), 2u,
                    Vec3f(0.05f, 0.05f, 0.05f));

            // kInterface box enclosing z in [-1.2, 1.2]
            AddBox(sc, Point3f(-1.6f, -1.6f, -1.2f), Point3f(1.6f, 1.6f, 1.2f), Point3f(0.0f), 0.0f,
                   0u);
            if (withGlassSphere) {
                AddSphere(sc, Point3f(0.0f, 0.0f, 0.0f), 0.72f, 3u, 20u, 32u);
            }
            return sc;
        };

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.0f, 3.2f);
        cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 36.0f;
        RenderSettings set;
        set.maxDepth = 8;
        set.volumeMaxDepth = 2;

        SceneData scNoGlass = buildGlassInIfaceScene(false);
        SceneData scGlass = buildGlassInIfaceScene(true);
        SceneResource resNoGlass, resGlass;
        resNoGlass.Build(scNoGlass, 0u, "", RayTraceBackend::kCWBVH8);
        resGlass.Build(scGlass, 0u, "", RayTraceBackend::kCWBVH8);

        std::vector<float> imgNoGlass = renderLinear(resNoGlass, cam, set, 32u, 32u, 16u);
        std::vector<float> imgGlass = renderLinear(resGlass, cam, set, 32u, 32u, 16u);
        // Right half of sphere should refract bright left wall into dark right region
        Vec3f noGlassR(0.0f), glassR(0.0f);
        roiMeanAndVar(imgNoGlass, 32u, 17u, 12u, 22u, 20u, &noGlassR, nullptr);
        roiMeanAndVar(imgGlass, 32u, 17u, 12u, 22u, 20u, &glassR, nullptr);
        glassInIfaceDiff = fabsf(Luminance(glassR) - Luminance(noGlassR));
        TEST_ASSERT(Luminance(glassR) > Luminance(noGlassR) + 0.5f,
                    "Glass sphere inside kInterface medium was erased as a false interface");
    }

    std::printf("[PASS] TestP24VolumetricTransportOracles (millerErr=%.4f millerSpec=%.4f "
                "millerOx=%.4f thickErr=%.4f thickOx=%.4f infFogErr=%.4f emVolFloor=%.4f "
                "emVolOx=%.4f emVolSpec=%.4f eqUnbiased=%.4f eqVar=%.2fx mieRayleigh=%.2fx "
                "phaseOx=%.4f spatialG=%.2fx volDepthGain=%.2fx volAov=%.3f/%.3f bg=%.4f "
                "orderErr=%.4f glassInIface=%.2f)\n",
                millerBeerErr, millerSpecRel, millerOxRel, thickRelErr, thickOxRel, infFogErr,
                emVolFloorLum, emVolOxRel, emVolSpecRel, eqUnbiasedRel, eqVarRatio, mieVsRayleigh,
                phaseOxRel, spatialGRatio, multiScatterGain, volAovCenter, volScatterCenter,
                volAovBg, multiVolOrderErr, glassInIfaceDiff);
    return true;
}

bool TestP25RealisticCameraAndModesGpuOracle() {
    using namespace pbrt;
    std::printf("Running TestP25RealisticCameraAndModesGpuOracle...\n");

    auto renderWithStats = [](const SceneResource& res, const CameraParams& cam,
                              const RenderSettings& set, uint32_t w, uint32_t h, uint32_t spp,
                              SampleStats* outStats) -> std::vector<float> {
        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        SampleStats st = integ.RenderSamples(res, cam, set, spp);
        integ.ResolveAOVs();
        if (outStats != nullptr) *outStats = st;
        return integ.Film().linearColor.DownloadVector();
    };

    auto pixelLum = [](const std::vector<float>& img, uint32_t w, uint32_t x, uint32_t y) -> float {
        size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
        return 0.2126f * img[idx] + 0.7152f * img[idx + 1u] + 0.0722f * img[idx + 2u];
    };

    auto roiMeanLum = [&](const std::vector<float>& img, uint32_t w, uint32_t x0, uint32_t y0,
                          uint32_t x1, uint32_t y1) -> float {
        double sum = 0.0;
        uint32_t cnt = 0u;
        for (uint32_t y = y0; y < y1; ++y) {
            for (uint32_t x = x0; x < x1; ++x) {
                sum += static_cast<double>(pixelLum(img, w, x, y));
                ++cnt;
            }
        }
        return (cnt > 0u) ? static_cast<float>(sum / static_cast<double>(cnt)) : 0.0f;
    };

    auto roiHorizContrast = [&](const std::vector<float>& img, uint32_t w, uint32_t x0, uint32_t y0,
                                uint32_t x1, uint32_t y1) -> float {
        if (x1 <= x0 + 1u || y1 <= y0) return 0.0f;
        std::vector<float> colMean(x1 - x0, 0.0f);
        float invRows = 1.0f / static_cast<float>(y1 - y0);
        double meanAll = 0.0;
        for (uint32_t x = x0; x < x1; ++x) {
            double s = 0.0;
            for (uint32_t y = y0; y < y1; ++y) {
                s += static_cast<double>(pixelLum(img, w, x, y));
            }
            float cm = static_cast<float>(s) * invRows;
            colMean[x - x0] = cm;
            meanAll += static_cast<double>(cm);
        }
        meanAll /= static_cast<double>(colMean.size());
        double var = 0.0;
        for (float cm : colMean) {
            double d = static_cast<double>(cm) - meanAll;
            var += d * d;
        }
        return static_cast<float>(sqrt(var / static_cast<double>(colMean.size())));
    };

    RenderSettings baseSet;
    baseSet.maxDepth = 2;
    baseSet.samplerType = SamplerType::kZSobol;
    baseSet.pixelFilter = PixelFilterType::kBox;
    baseSet.filterRadius = 0.5f;

    float focusContrastRatio = 0.0f;
    {
        SceneData sc;
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        for (int s = -36; s < 36; ++s) {
            float x0 = static_cast<float>(s) * 0.005f;
            float x1 = x0 + 0.005f;
            Vec3f em = ((s & 1) == 0) ? Vec3f(2.0f) : Vec3f(0.02f);
            AddQuad(sc, Point3f(x0, -0.4f, 0.0f), Point3f(x1, -0.4f, 0.0f), Point3f(x1, 0.4f, 0.0f),
                    Point3f(x0, 0.4f, 0.0f), 0u, em);
        }
        SceneResource res;
        res.Build(sc, 0u, "", RayTraceBackend::kAuto);

        CameraParams camInFocus;
        camInFocus.type = CameraType::kRealistic;
        camInFocus.lensPresetId = 1u;
        camInFocus.position = Point3f(0.0f, 0.0f, 0.65f);
        camInFocus.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        camInFocus.up = Vec3f(0.0f, 1.0f, 0.0f);
        camInFocus.focalDistance = 0.65f;
        camInFocus.lensRadius = 0.007f;
        camInFocus.vignetteStrength = 0.0f;

        CameraParams camDefocus = camInFocus;
        camDefocus.focalDistance = 10.0f;

        constexpr uint32_t kW = 192u, kH = 64u, kSpp = 16u;
        RenderSettings set = baseSet;
        set.targetSpp = kSpp;
        std::vector<float> imgIn = renderWithStats(res, camInFocus, set, kW, kH, kSpp, nullptr);
        std::vector<float> imgOut = renderWithStats(res, camDefocus, set, kW, kH, kSpp, nullptr);

        float cIn = roiHorizContrast(imgIn, kW, 48u, 16u, 144u, 48u);
        float cOut = roiHorizContrast(imgOut, kW, 48u, 16u, 144u, 48u);
        focusContrastRatio = cIn / fmaxf(1e-5f, cOut);
        if (!(cIn > 0.20f && focusContrastRatio > 2.0f)) {
            std::printf("  [DIAG Focus] cIn=%.4f cOut=%.4f ratio=%.3f\n", cIn, cOut,
                        focusContrastRatio);
        }
        TEST_ASSERT(
            cIn > 0.20f && focusContrastRatio > 2.0f,
            "Realistic camera focused at target did not have higher contrast than defocused");
    }

    float natVigRatio = 0.0f;
    double realRayFraction = 1.0;
    {
        SceneData sc;
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(sc, Point3f(-25.0f, -25.0f, -2.0f), Point3f(25.0f, -25.0f, -2.0f),
                Point3f(25.0f, 25.0f, -2.0f), Point3f(-25.0f, 25.0f, -2.0f), 0u, Vec3f(1.5f));
        SceneResource res;
        res.Build(sc, 0u, "", RayTraceBackend::kAuto);

        CameraParams cam;
        cam.type = CameraType::kRealistic;
        cam.lensPresetId = 2u;
        cam.position = Point3f(0.0f, 0.0f, 0.0f);
        cam.lookAt = Point3f(0.0f, 0.0f, -1.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.focalDistance = 2.0f;
        cam.vignetteStrength = 0.0f;
        cam.apertureBlades = 6;

        constexpr uint32_t kW = 64u, kH = 48u, kSpp = 16u;
        RenderSettings set = baseSet;
        set.targetSpp = kSpp;
        SampleStats st{};
        std::vector<float> img = renderWithStats(res, cam, set, kW, kH, kSpp, &st);
        float centerLum = roiMeanLum(img, kW, 26u, 18u, 38u, 30u);
        float cornerLum = roiMeanLum(img, kW, 1u, 1u, 9u, 9u);
        natVigRatio = cornerLum / fmaxf(1e-5f, centerLum);
        uint64_t fullBudget = static_cast<uint64_t>(kW) * kH * kSpp;
        realRayFraction = static_cast<double>(st.raysTraced) / static_cast<double>(fullBudget);
        TEST_ASSERT(centerLum > 0.3f && natVigRatio < 0.80f,
                    "Realistic camera lacked natural optical vignetting when vignetteStrength==0");
        TEST_ASSERT(st.raysTraced < fullBudget,
                    "Realistic camera did not skip clipped zero-weight rays during compaction");
    }

    float flipSsim = 0.0f;
    float edgeDispSep = 0.0f;
    {
        SceneData sc;
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(sc, Point3f(-2.0f, -1.5f, 0.0f), Point3f(-0.05f, -1.5f, 0.0f),
                Point3f(-0.05f, 1.5f, 0.0f), Point3f(-2.0f, 1.5f, 0.0f), 0u,
                Vec3f(2.0f, 0.1f, 0.1f));
        AddQuad(sc, Point3f(0.05f, -1.5f, 0.0f), Point3f(2.0f, -1.5f, 0.0f),
                Point3f(2.0f, 1.5f, 0.0f), Point3f(0.05f, 1.5f, 0.0f), 0u, Vec3f(0.1f, 0.2f, 2.0f));
        SceneResource res;
        res.Build(sc, 0u, "", RayTraceBackend::kAuto);

        CameraParams camA;
        camA.type = CameraType::kRealistic;
        camA.lensPresetId = 1u;
        camA.position = Point3f(0.0f, 0.0f, 3.0f);
        camA.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        camA.up = Vec3f(0.0f, 1.0f, 0.0f);
        camA.focalDistance = 3.0f;
        camA.flipX = false;

        CameraParams camB = camA;
        camB.flipX = true;

        constexpr uint32_t kW = 48u, kH = 32u, kSpp = 64u;
        RenderSettings set = baseSet;
        set.targetSpp = kSpp;
        std::vector<float> imgA = renderWithStats(res, camA, set, kW, kH, kSpp, nullptr);
        std::vector<float> imgB = renderWithStats(res, camB, set, kW, kH, kSpp, nullptr);

        double muA = 0.0, muB = 0.0, unflippedDiff = 0.0;
        const size_t nPix = static_cast<size_t>(kW) * kH * 3u;
        for (uint32_t y = 0u; y < kH; ++y) {
            for (uint32_t x = 0u; x < kW; ++x) {
                uint32_t mx = kW - 1u - x;
                for (uint32_t c = 0u; c < 3u; ++c) {
                    double va = imgA[(static_cast<size_t>(y) * kW + x) * 3u + c];
                    double vbMir = imgB[(static_cast<size_t>(y) * kW + mx) * 3u + c];
                    double vbRaw = imgB[(static_cast<size_t>(y) * kW + x) * 3u + c];
                    muA += va;
                    muB += vbMir;
                    unflippedDiff += fabs(va - vbRaw);
                }
            }
        }
        muA /= static_cast<double>(nPix);
        muB /= static_cast<double>(nPix);
        double varA = 0.0, varB = 0.0, covAB = 0.0;
        for (uint32_t y = 0u; y < kH; ++y) {
            for (uint32_t x = 0u; x < kW; ++x) {
                uint32_t mx = kW - 1u - x;
                for (uint32_t c = 0u; c < 3u; ++c) {
                    double da = imgA[(static_cast<size_t>(y) * kW + x) * 3u + c] - muA;
                    double db = imgB[(static_cast<size_t>(y) * kW + mx) * 3u + c] - muB;
                    varA += da * da;
                    varB += db * db;
                    covAB += da * db;
                }
            }
        }
        varA /= static_cast<double>(nPix);
        varB /= static_cast<double>(nPix);
        covAB /= static_cast<double>(nPix);
        const double c1 = 0.0001;
        const double c2 = 0.0009;
        flipSsim = static_cast<float>(((2.0 * muA * muB + c1) * (2.0 * covAB + c2)) /
                                      ((muA * muA + muB * muB + c1) * (varA + varB + c2)));
        double meanUnflippedDiff = unflippedDiff / static_cast<double>(nPix);
        if (!(meanUnflippedDiff > 0.25 && flipSsim > 0.99f)) {
            std::printf("  [DIAG flipX] unflippedDiff=%.4f flipSsim=%.5f\n", meanUnflippedDiff,
                        flipSsim);
        }
        TEST_ASSERT(meanUnflippedDiff > 0.25 && flipSsim > 0.99f,
                    "Realistic camera flipX did not mirror image accurately");

        SceneData scDisp;
        scDisp.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(scDisp, Point3f(1.25f, -1.2f, 0.0f), Point3f(1.45f, -1.2f, 0.0f),
                Point3f(1.45f, 1.2f, 0.0f), Point3f(1.25f, 1.2f, 0.0f), 0u, Vec3f(4.0f));
        SceneResource resDisp;
        resDisp.Build(scDisp, 0u, "", RayTraceBackend::kAuto);
        CameraParams camDisp = camA;
        camDisp.lensPresetId = 2u;
        RenderSettings specSet = baseSet;
        specSet.enableSpectral = true;
        specSet.targetSpp = 64u;
        std::vector<float> imgSpec =
            renderWithStats(resDisp, camDisp, specSet, 96u, 48u, 64u, nullptr);
        double sumR = 0.0, sumB = 0.0, sumXR = 0.0, sumXB = 0.0;
        for (uint32_t y = 12u; y < 36u; ++y) {
            for (uint32_t x = 48u; x < 96u; ++x) {
                size_t idx = (static_cast<size_t>(y) * 96u + x) * 3u;
                double r = fmax(0.0, static_cast<double>(imgSpec[idx + 0u]));
                double b = fmax(0.0, static_cast<double>(imgSpec[idx + 2u]));
                sumR += r;
                sumB += b;
                sumXR += static_cast<double>(x) * r;
                sumXB += static_cast<double>(x) * b;
            }
        }
        TEST_ASSERT(sumR > 1.0 && sumB > 1.0, "Off-axis dispersion bar not visible");
        edgeDispSep = static_cast<float>(fabs((sumXR / sumR) - (sumXB / sumB)));
        if (edgeDispSep <= 0.05f) {
            std::printf("  [DIAG DispGPU] sumR=%.2f sumB=%.2f sep=%.4fpx\n", sumR, sumB,
                        edgeDispSep);
        }
        TEST_ASSERT(edgeDispSep > 0.05f,
                    "Realistic spectral camera did not separate R and B channels off-axis");
    }

    double fishRayFrac = 1.0;
    {
        SceneData sc;
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddBox(sc, Point3f(-10.0f, -10.0f, -10.0f), Point3f(10.0f, 10.0f, 10.0f), Point3f(0.0f),
               0.0f, 0u);
        sc.enableSky = false;
        AddQuad(sc, Point3f(-20.0f, -20.0f, -2.0f), Point3f(20.0f, -20.0f, -2.0f),
                Point3f(20.0f, 20.0f, -2.0f), Point3f(-20.0f, 20.0f, -2.0f), 0u, Vec3f(2.0f));
        SceneResource res;
        res.Build(sc, 0u, "", RayTraceBackend::kAuto);

        CameraParams cam;
        cam.type = CameraType::kFisheye;
        cam.fisheyeFovDeg = 180.0f;
        cam.position = Point3f(0.0f, 0.0f, 0.0f);
        cam.lookAt = Point3f(0.0f, 0.0f, -1.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);

        constexpr uint32_t kW = 64u, kH = 64u, kSpp = 4u;
        RenderSettings set = baseSet;
        set.targetSpp = kSpp;
        SampleStats st{};
        std::vector<float> img = renderWithStats(res, cam, set, kW, kH, kSpp, &st);

        float corner = pixelLum(img, kW, 1u, 1u) + pixelLum(img, kW, kW - 2u, 1u) +
                       pixelLum(img, kW, 1u, kH - 2u) + pixelLum(img, kW, kW - 2u, kH - 2u);
        float center = pixelLum(img, kW, kW / 2u, kH / 2u);
        uint64_t fullBudget = static_cast<uint64_t>(kW) * kH * kSpp;
        fishRayFrac = static_cast<double>(st.raysTraced) / static_cast<double>(fullBudget);
        TEST_ASSERT(corner == 0.0f && center > 1.0f && fishRayFrac > 0.70 && fishRayFrac < 0.86,
                    "Fisheye camera did not clip corners or compact rays to pi/4 disk");
    }

    float odsParallaxPx = 0.0f;
    {
        SceneData sc;
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(sc, Point3f(-0.15f, -0.6f, -1.5f), Point3f(0.15f, -0.6f, -1.5f),
                Point3f(0.15f, 0.6f, -1.5f), Point3f(-0.15f, 0.6f, -1.5f), 0u, Vec3f(3.0f));
        SceneResource res;
        res.Build(sc, 0u, "", RayTraceBackend::kAuto);

        CameraParams camZero;
        camZero.type = CameraType::kSphericalStereo;
        camZero.interocularDist = 0.0f;
        camZero.position = Point3f(0.0f, 0.0f, 0.0f);
        camZero.lookAt = Point3f(0.0f, 0.0f, -1.0f);
        camZero.up = Vec3f(0.0f, 1.0f, 0.0f);

        constexpr uint32_t kW = 96u, kH = 64u, kSpp = 4u;
        RenderSettings set = baseSet;
        set.targetSpp = kSpp;
        std::vector<float> imgZero = renderWithStats(res, camZero, set, kW, kH, kSpp, nullptr);
        double diffZero = 0.0;
        for (uint32_t y = 0u; y < kH / 2u; ++y) {
            for (uint32_t x = 0u; x < kW; ++x) {
                diffZero +=
                    fabs(pixelLum(imgZero, kW, x, y) - pixelLum(imgZero, kW, x, y + kH / 2u));
            }
        }
        diffZero /= static_cast<double>(kW * (kH / 2u));
        TEST_ASSERT(diffZero < 0.02, "ODS with IPD=0 did not produce matching top/bottom halves");

        CameraParams camStereo = camZero;
        camStereo.interocularDist = 0.45f;
        std::vector<float> imgStereo = renderWithStats(res, camStereo, set, kW, kH, kSpp, nullptr);
        auto halfCentroidX = [&](uint32_t yStart, uint32_t yEnd) -> float {
            double sw = 0.0, sxw = 0.0;
            for (uint32_t y = yStart; y < yEnd; ++y) {
                for (uint32_t x = 0u; x < kW; ++x) {
                    double l = pixelLum(imgStereo, kW, x, y);
                    sw += l;
                    sxw += static_cast<double>(x) * l;
                }
            }
            return (sw > 1e-6) ? static_cast<float>(sxw / sw) : -1.0f;
        };
        float uLeft = halfCentroidX(0u, kH / 2u);
        float uRight = halfCentroidX(kH / 2u, kH);
        odsParallaxPx = uLeft - uRight;
        TEST_ASSERT(uLeft > 0.0f && uRight > 0.0f && odsParallaxPx > 2.0f,
                    "ODS stereo did not produce expected left-vs-right horizontal parallax");
    }

    float shiftDeltaPx = 0.0f;
    float tiltRatioFlip = 0.0f;
    float radialShiftPx = 0.0f;
    double catsEyeRayRatio = 1.0;
    float bokehPsfDelta = 0.0f;
    {
        SceneData scDot;
        scDot.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(scDot, Point3f(-0.15f, -0.15f, -2.0f), Point3f(0.15f, -0.15f, -2.0f),
                Point3f(0.15f, 0.15f, -2.0f), Point3f(-0.15f, 0.15f, -2.0f), 0u, Vec3f(4.0f));
        AddQuad(scDot, Point3f(0.60f, -0.15f, -2.0f), Point3f(0.85f, -0.15f, -2.0f),
                Point3f(0.85f, 0.15f, -2.0f), Point3f(0.60f, 0.15f, -2.0f), 0u, Vec3f(4.0f));
        SceneResource resDot;
        resDot.Build(scDot, 0u, "", RayTraceBackend::kAuto);

        CameraParams camBase;
        camBase.position = Point3f(0.0f, 0.0f, 0.0f);
        camBase.lookAt = Point3f(0.0f, 0.0f, -1.0f);
        camBase.up = Vec3f(0.0f, 1.0f, 0.0f);
        camBase.vfovDeg = 60.0f;

        constexpr uint32_t kW = 64u, kH = 64u, kSpp = 4u;
        RenderSettings set = baseSet;
        set.targetSpp = kSpp;

        auto centroidXRange = [&](const std::vector<float>& img, uint32_t x0, uint32_t x1) {
            double sw = 0.0, sxw = 0.0;
            for (uint32_t y = 20u; y < 44u; ++y) {
                for (uint32_t x = x0; x < x1; ++x) {
                    double l = pixelLum(img, kW, x, y);
                    sw += l;
                    sxw += static_cast<double>(x) * l;
                }
            }
            return (sw > 1e-6) ? static_cast<float>(sxw / sw) : -1.0f;
        };

        std::vector<float> imgPlain = renderWithStats(resDot, camBase, set, kW, kH, kSpp, nullptr);
        CameraParams camShift = camBase;
        camShift.shiftX = 0.4f;
        std::vector<float> imgShift = renderWithStats(resDot, camShift, set, kW, kH, kSpp, nullptr);
        float cPlain = centroidXRange(imgPlain, 0u, kW);
        float cShift = centroidXRange(imgShift, 0u, kW);
        shiftDeltaPx = cPlain - cShift;
        TEST_ASSERT(shiftDeltaPx > 6.0f,
                    "Camera shiftX did not shift projected image horizontally");

        CameraParams camDist = camBase;
        camDist.radialK1 = 0.5f;
        std::vector<float> imgDist = renderWithStats(resDot, camDist, set, kW, kH, kSpp, nullptr);
        float outerPlain = centroidXRange(imgPlain, 40u, kW);
        float outerDist = centroidXRange(imgDist, 40u, kW);
        radialShiftPx = outerPlain - outerDist;
        TEST_ASSERT(radialShiftPx > 2.0f, "Radial distortion k1 did not warp outer target inward");

        SceneData scTilt;
        scTilt.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        for (int s = 0; s < 36; ++s) {
            float xl0 = -1.80f + static_cast<float>(s) * 0.05f;
            float xl1 = xl0 + 0.05f;
            Vec3f emL = ((s & 1) == 0) ? Vec3f(2.5f) : Vec3f(0.02f);
            AddQuad(scTilt, Point3f(xl0, -1.2f, -1.4f), Point3f(xl1, -1.2f, -1.4f),
                    Point3f(xl1, 1.2f, -1.4f), Point3f(xl0, 1.2f, -1.4f), 0u, emL);

            float xr0 = 0.0f + static_cast<float>(s) * 0.13f;
            float xr1 = xr0 + 0.13f;
            Vec3f emR = ((s & 1) == 0) ? Vec3f(2.5f) : Vec3f(0.02f);
            AddQuad(scTilt, Point3f(xr0, -3.0f, -3.6f), Point3f(xr1, -3.0f, -3.6f),
                    Point3f(xr1, 3.0f, -3.6f), Point3f(xr0, 3.0f, -3.6f), 0u, emR);
        }
        SceneResource resTilt;
        resTilt.Build(scTilt, 0u, "", RayTraceBackend::kAuto);

        CameraParams camTiltPos = camBase;
        camTiltPos.vfovDeg = 55.0f;
        camTiltPos.lensRadius = 0.16f;
        camTiltPos.focalDistance = 2.1f;
        camTiltPos.tiltYDeg = 48.0f;

        CameraParams camTiltNeg = camTiltPos;
        camTiltNeg.tiltYDeg = -48.0f;

        RenderSettings tiltSet = baseSet;
        tiltSet.targetSpp = 16u;
        std::vector<float> imgTP =
            renderWithStats(resTilt, camTiltPos, tiltSet, 128u, 48u, 16u, nullptr);
        std::vector<float> imgTN =
            renderWithStats(resTilt, camTiltNeg, tiltSet, 128u, 48u, 16u, nullptr);
        float cPL = roiHorizContrast(imgTP, 128u, 12u, 12u, 52u, 36u);
        float cPR = roiHorizContrast(imgTP, 128u, 76u, 12u, 116u, 36u);
        float cNL = roiHorizContrast(imgTN, 128u, 12u, 12u, 52u, 36u);
        float cNR = roiHorizContrast(imgTN, 128u, 76u, 12u, 116u, 36u);
        float gainL = cNL / fmaxf(1e-5f, cPL);
        float gainR = cNR / fmaxf(1e-5f, cPR);
        tiltRatioFlip = fminf(gainL, gainR);
        TEST_ASSERT(
            cNL > 0.35f && cNR > 0.35f && tiltRatioFlip > 3.0f,
            "Scheimpflug tiltY did not align plane of sharp focus across near-left and far-right");

        SceneData scWall;
        scWall.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(scWall, Point3f(-20.0f, -20.0f, -2.0f), Point3f(20.0f, -20.0f, -2.0f),
                Point3f(20.0f, 20.0f, -2.0f), Point3f(-20.0f, 20.0f, -2.0f), 0u, Vec3f(1.5f));
        SceneResource resWall;
        resWall.Build(scWall, 0u, "", RayTraceBackend::kAuto);

        CameraParams camNoCat = camBase;
        camNoCat.lensRadius = 0.08f;
        camNoCat.focalDistance = 2.0f;
        camNoCat.catsEyeStrength = 0.0f;
        CameraParams camCat = camNoCat;
        camCat.catsEyeStrength = 0.85f;

        SampleStats stNoCat{}, stCat{};
        RenderSettings catSet = baseSet;
        catSet.targetSpp = 8u;
        std::vector<float> imgNoCat =
            renderWithStats(resWall, camNoCat, catSet, 64u, 64u, 8u, &stNoCat);
        std::vector<float> imgCat = renderWithStats(resWall, camCat, catSet, 64u, 64u, 8u, &stCat);
        catsEyeRayRatio = static_cast<double>(stCat.raysTraced) /
                          static_cast<double>(std::max<uint64_t>(1ull, stNoCat.raysTraced));
        float catCorner = roiMeanLum(imgCat, 64u, 0u, 0u, 8u, 8u);
        float catCenter = roiMeanLum(imgCat, 64u, 28u, 28u, 36u, 36u);
        TEST_ASSERT(catsEyeRayRatio < 0.88 && catCorner < 0.65f * catCenter,
                    "Cat's-eye vignetting did not clip off-axis aperture rays or darken corners");

        SceneData scBokeh;
        scBokeh.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(scBokeh, Point3f(-0.03f, -0.03f, -1.2f), Point3f(0.03f, -0.03f, -1.2f),
                Point3f(0.03f, 0.03f, -1.2f), Point3f(-0.03f, 0.03f, -1.2f), 0u, Vec3f(80.0f));
        SceneResource resBokeh;
        resBokeh.Build(scBokeh, 0u, "", RayTraceBackend::kAuto);

        auto makeQuadrantMask = [](bool topLeft) -> HostTexture {
            HostTexture t;
            t.width = 16u;
            t.height = 16u;
            t.rLinear.assign(16u * 16u, 0.0f);
            for (uint32_t y = 0u; y < 16u; ++y) {
                for (uint32_t x = 0u; x < 16u; ++x) {
                    bool inQuad = topLeft ? (x < 6u && y < 6u) : (x >= 10u && y >= 10u);
                    if (inQuad) t.rLinear[y * 16u + x] = 1.0f;
                }
            }
            return t;
        };

        CameraParams camBokehTL = camBase;
        camBokehTL.lensRadius = 0.22f;
        camBokehTL.focalDistance = 12.0f;
        camBokehTL.apertureMap = makeQuadrantMask(true);

        CameraParams camBokehBR = camBokehTL;
        camBokehBR.apertureMap = makeQuadrantMask(false);

        RenderSettings bokehSet = baseSet;
        bokehSet.targetSpp = 32u;
        std::vector<float> imgTL =
            renderWithStats(resBokeh, camBokehTL, bokehSet, 64u, 64u, 32u, nullptr);
        std::vector<float> imgBR =
            renderWithStats(resBokeh, camBokehBR, bokehSet, 64u, 64u, 32u, nullptr);

        auto psfCentroid = [&](const std::vector<float>& img) -> Vec2f {
            double sw = 0.0, sxw = 0.0, syw = 0.0;
            for (uint32_t y = 0u; y < 64u; ++y) {
                for (uint32_t x = 0u; x < 64u; ++x) {
                    double l = pixelLum(img, 64u, x, y);
                    sw += l;
                    sxw += static_cast<double>(x) * l;
                    syw += static_cast<double>(y) * l;
                }
            }
            return (sw > 1e-6) ? Vec2f(static_cast<float>(sxw / sw), static_cast<float>(syw / sw))
                               : Vec2f(-1.0f, -1.0f);
        };
        Vec2f cTL = psfCentroid(imgTL);
        Vec2f cBR = psfCentroid(imgBR);
        bokehPsfDelta = hypotf(cTL.x - cBR.x, cTL.y - cBR.y);
        TEST_ASSERT(cTL.x >= 0.0f && cBR.x >= 0.0f && bokehPsfDelta > 6.0f,
                    "Custom bokeh aperture map did not steer out-of-focus highlight PSF");
    }

    std::printf("[PASS] TestP25RealisticCameraAndModesGpuOracle (focusRatio=%.2fx natVig=%.3f "
                "realRays=%.3f flipSsim=%.4f edgeDisp=%.2fpx fishRays=%.3f odsPar=%.2fpx "
                "shift=%.2fpx tiltFlip=%.2fx radDist=%.2fpx catRays=%.3f bokehPsf=%.2fpx)\n",
                focusContrastRatio, natVigRatio, realRayFraction, flipSsim, edgeDispSep,
                fishRayFrac, odsParallaxPx, shiftDeltaPx, tiltRatioFlip, radialShiftPx,
                catsEyeRayRatio, bokehPsfDelta);
    return true;
}

bool TestP25RayDiffAndAnisoTex2DGradGpuOracle() {
    auto renderLinear = [](const SceneResource& res, const CameraParams& cam,
                           const RenderSettings& set, uint32_t w, uint32_t h,
                           uint32_t spp) -> std::vector<float> {
        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        integ.RenderSamples(res, cam, set, spp);
        integ.ResolveAOVs();
        std::vector<float> col = integ.Film().linearColor.DownloadVector();
        for (float v : col) {
            if (!std::isfinite(v)) return {};
        }
        return col;
    };

    auto pixelLum = [](const std::vector<float>& img, uint32_t w, uint32_t x, uint32_t y) -> float {
        size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
        return Luminance(Vec3f(img[idx], img[idx + 1u], img[idx + 2u]));
    };

    auto computeRmseAndSsim = [](const std::vector<float>& a, const std::vector<float>& b,
                                 float* outRmse, float* outSsim) {
        size_t n = a.size();
        double mse = 0.0;
        double meanA = 0.0;
        double meanB = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            double va = static_cast<double>(a[i]) / (1.0 + static_cast<double>(a[i]));
            double vb = static_cast<double>(b[i]) / (1.0 + static_cast<double>(b[i]));
            double d = va - vb;
            mse += d * d;
            meanA += va;
            meanB += vb;
        }
        double invN = 1.0 / static_cast<double>(std::max<size_t>(1u, n));
        meanA *= invN;
        meanB *= invN;
        double varA = 0.0;
        double varB = 0.0;
        double cov = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            double va = static_cast<double>(a[i]) / (1.0 + static_cast<double>(a[i])) - meanA;
            double vb = static_cast<double>(b[i]) / (1.0 + static_cast<double>(b[i])) - meanB;
            varA += va * va;
            varB += vb * vb;
            cov += va * vb;
        }
        varA *= invN;
        varB *= invN;
        cov *= invN;
        constexpr double c1 = 0.01 * 0.01;
        constexpr double c2 = 0.03 * 0.03;
        *outRmse = static_cast<float>(std::sqrt(mse * invN));
        *outSsim = static_cast<float>(((2.0 * meanA * meanB + c1) * (2.0 * cov + c2)) /
                                      ((meanA * meanA + meanB * meanB + c1) * (varA + varB + c2)));
    };

    auto makeStripeTex = [](uint32_t dim, uint32_t cycles, bool vertical) -> HostTexture {
        HostTexture tex;
        tex.width = dim;
        tex.height = dim;
        tex.rgbaLinear.resize(static_cast<size_t>(dim) * dim * 4u);
        for (uint32_t y = 0u; y < dim; ++y) {
            float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(dim);
            for (uint32_t x = 0u; x < dim; ++x) {
                float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(dim);
                float coord = vertical ? u : v;
                int band = static_cast<int>(floorf(coord * static_cast<float>(cycles) * 2.0f));
                float val = (band & 1) ? 0.88f : 0.12f;
                size_t idx = (static_cast<size_t>(y) * dim + x) * 4u;
                tex.rgbaLinear[idx + 0u] = val;
                tex.rgbaLinear[idx + 1u] = val;
                tex.rgbaLinear[idx + 2u] = val;
                tex.rgbaLinear[idx + 3u] = 1.0f;
            }
        }
        return tex;
    };

    auto addTexturedQuad = [](SceneData& sc, const Point3f& p0, const Point3f& p1,
                              const Point3f& p2, const Point3f& p3, const Vec2f& uv0,
                              const Vec2f& uv1, const Vec2f& uv2, const Vec2f& uv3,
                              uint32_t matId) {
        Normal3f gn = Normalize(Cross(p1 - p0, p2 - p0));
        auto pushTri = [&](const Point3f& a, const Point3f& b, const Point3f& c, const Vec2f& ua,
                           const Vec2f& ub, const Vec2f& uc) {
            TriGeom tg{};
            tg.v0 = a;
            tg.v1 = b;
            tg.v2 = c;
            tg.origTriIdx = static_cast<uint32_t>(sc.mesh.geom.size());
            tg.flags = kTriFlagNone;
            TriShading ts{};
            ts.n0 = ts.n1 = ts.n2 = ts.geomNormal = gn;
            ts.uv0 = ua;
            ts.uv1 = ub;
            ts.uv2 = uc;
            ts.matId = matId;
            ts.lightId = -1;
            sc.mesh.geom.push_back(tg);
            sc.mesh.shading.push_back(ts);
        };
        pushTri(p0, p1, p2, uv0, uv1, uv2);
        pushTri(p0, p2, p3, uv0, uv2, uv3);
    };

    auto roiStdDev = [&](const std::vector<float>& img, uint32_t w, uint32_t x0, uint32_t y0,
                         uint32_t x1, uint32_t y1, float* meanOut) -> float {
        double sum = 0.0;
        double sum2 = 0.0;
        uint32_t cnt = 0u;
        for (uint32_t y = y0; y < y1; ++y) {
            for (uint32_t x = x0; x < x1; ++x) {
                double l = static_cast<double>(pixelLum(img, w, x, y));
                sum += l;
                sum2 += l * l;
                ++cnt;
            }
        }
        double inv = 1.0 / static_cast<double>(std::max(1u, cnt));
        double mean = sum * inv;
        double var = std::max(0.0, sum2 * inv - mean * mean);
        if (meanOut != nullptr) *meanOut = static_cast<float>(mean);
        return static_cast<float>(std::sqrt(var));
    };

    float anisoSharpLeft = 0.0f;
    float anisoSmoothRight = 0.0f;
    float anisoOxRmse = 0.0f;
    float anisoOxSsim = 0.0f;
    {
        SceneData sc;
        sc.textures.push_back(makeStripeTex(512u, 16u, true));
        sc.textures.push_back(makeStripeTex(512u, 128u, false));

        GpuMaterial mLeft = MakeMatteMaterial(Vec3f(1.0f));
        mLeft.albedoTexId = 0;
        sc.materials.push_back(mLeft);

        GpuMaterial mRight = MakeMatteMaterial(Vec3f(1.0f));
        mRight.albedoTexId = 1;
        sc.materials.push_back(mRight);

        addTexturedQuad(sc, Point3f(-4.0f, 0.0f, 2.0f), Point3f(0.0f, 0.0f, 2.0f),
                        Point3f(0.0f, 0.0f, -18.0f), Point3f(-4.0f, 0.0f, -18.0f),
                        Vec2f(0.0f, 0.0f), Vec2f(1.0f, 0.0f), Vec2f(1.0f, 5.0f), Vec2f(0.0f, 5.0f),
                        0u);
        addTexturedQuad(sc, Point3f(0.0f, 0.0f, 2.0f), Point3f(4.0f, 0.0f, 2.0f),
                        Point3f(4.0f, 0.0f, -18.0f), Point3f(0.0f, 0.0f, -18.0f), Vec2f(0.0f, 0.0f),
                        Vec2f(1.0f, 0.0f), Vec2f(1.0f, 5.0f), Vec2f(0.0f, 5.0f), 1u);

        GpuPunctualLight sun{};
        sun.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
        sun.direction = Vec3f(0.0f, -1.0f, 0.0f);
        sun.colorIntensity = Vec3f(kPi);
        sc.punctualLights.push_back(sun);

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.70f, 2.0f);
        cam.lookAt = Point3f(0.0f, 0.0f, -3.5f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 42.0f;

        SceneResource resCw, resOx;
        resCw.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        resOx.Build(sc, 0u, "", RayTraceBackend::kOptiX);

        RenderSettings set;
        set.maxDepth = 1;
        set.pixelFilter = PixelFilterType::kBox;
        set.filterRadius = 0.5f;
        set.targetSpp = 16u;

        constexpr uint32_t kW = 128u;
        constexpr uint32_t kH = 96u;
        std::vector<float> imgCw = renderLinear(resCw, cam, set, kW, kH, 16u);
        std::vector<float> imgOx = renderLinear(resOx, cam, set, kW, kH, 16u);
        TEST_ASSERT(!imgCw.empty() && !imgOx.empty(), "Grazing anisotropic render non-finite");

        float meanL = 0.0f;
        float meanR = 0.0f;
        anisoSharpLeft = roiStdDev(imgCw, kW, 16u, 46u, 56u, 62u, &meanL);
        anisoSmoothRight = roiStdDev(imgCw, kW, 72u, 46u, 112u, 62u, &meanR);
        computeRmseAndSsim(imgCw, imgOx, &anisoOxRmse, &anisoOxSsim);

        TEST_ASSERT(anisoSharpLeft > 0.18f && anisoSmoothRight < 0.04f &&
                        anisoSharpLeft > 5.0f * anisoSmoothRight && fabsf(meanR - 0.50f) < 0.05f,
                    "Anisotropic tex2DGrad failed grazing sharpness vs along-view anti-aliasing");
        TEST_ASSERT(anisoOxRmse < 0.015f && anisoOxSsim > 0.99f,
                    "OptiX vs CWBVH8 parity failed on grazing anisotropic textured plane");
    }

    float mirSharpLeft = 0.0f;
    float mirSmoothRight = 0.0f;
    float mirOxRmse = 0.0f;
    float mirOxSsim = 0.0f;
    {
        SceneData sc;
        sc.textures.push_back(makeStripeTex(512u, 16u, true));
        sc.textures.push_back(makeStripeTex(512u, 128u, false));

        GpuMaterial mLeft = MakeMatteMaterial(Vec3f(1.0f));
        mLeft.albedoTexId = 0;
        sc.materials.push_back(mLeft);

        GpuMaterial mRight = MakeMatteMaterial(Vec3f(1.0f));
        mRight.albedoTexId = 1;
        sc.materials.push_back(mRight);

        sc.materials.push_back(MakeMirrorMaterial(Vec3f(1.0f)));

        addTexturedQuad(sc, Point3f(-4.0f, 0.0f, 18.5f), Point3f(0.0f, 0.0f, 18.5f),
                        Point3f(0.0f, 0.0f, -1.5f), Point3f(-4.0f, 0.0f, -1.5f), Vec2f(0.0f, 5.0f),
                        Vec2f(1.0f, 5.0f), Vec2f(1.0f, 0.0f), Vec2f(0.0f, 0.0f), 0u);
        addTexturedQuad(sc, Point3f(0.0f, 0.0f, 18.5f), Point3f(4.0f, 0.0f, 18.5f),
                        Point3f(4.0f, 0.0f, -1.5f), Point3f(0.0f, 0.0f, -1.5f), Vec2f(0.0f, 5.0f),
                        Vec2f(1.0f, 5.0f), Vec2f(1.0f, 0.0f), Vec2f(0.0f, 0.0f), 1u);

        AddQuad(sc, Point3f(-5.0f, 0.0f, -1.5f), Point3f(5.0f, 0.0f, -1.5f),
                Point3f(5.0f, 3.0f, -1.5f), Point3f(-5.0f, 3.0f, -1.5f), 2u);

        GpuPunctualLight sun{};
        sun.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
        sun.direction = Vec3f(0.0f, -1.0f, 0.0f);
        sun.colorIntensity = Vec3f(kPi);
        sc.punctualLights.push_back(sun);

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.70f, 0.5f);
        cam.lookAt = Point3f(0.0f, 0.35f, -1.5f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 42.0f;

        SceneResource resCw, resOx;
        resCw.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        resOx.Build(sc, 0u, "", RayTraceBackend::kOptiX);

        RenderSettings set;
        set.maxDepth = 3;
        set.pixelFilter = PixelFilterType::kBox;
        set.filterRadius = 0.5f;
        set.targetSpp = 16u;

        constexpr uint32_t kW = 128u;
        constexpr uint32_t kH = 96u;
        std::vector<float> imgCw = renderLinear(resCw, cam, set, kW, kH, 16u);
        std::vector<float> imgOx = renderLinear(resOx, cam, set, kW, kH, 16u);
        TEST_ASSERT(!imgCw.empty() && !imgOx.empty(), "Mirror-reflected grazing render non-finite");

        float meanL = 0.0f;
        float meanR = 0.0f;
        mirSharpLeft = roiStdDev(imgCw, kW, 16u, 46u, 56u, 62u, &meanL);
        mirSmoothRight = roiStdDev(imgCw, kW, 72u, 46u, 112u, 62u, &meanR);
        computeRmseAndSsim(imgCw, imgOx, &mirOxRmse, &mirOxSsim);

        TEST_ASSERT(mirSharpLeft > 0.15f && mirSmoothRight < 0.04f &&
                        mirSharpLeft > 4.0f * mirSmoothRight && fabsf(meanR - 0.50f) < 0.06f,
                    "Mirror-reflected grazing plane did not propagate anisotropic RayDifferential");
        TEST_ASSERT(mirOxRmse < 0.015f && mirOxSsim > 0.99f,
                    "OptiX vs CWBVH8 parity failed on mirror-reflected grazing textured plane");
    }

    float orthoStd = 0.0f;
    float orthoMean = 0.0f;
    float orthoOxRmse = 0.0f;
    {
        SceneData sc;
        sc.textures.push_back(
            MakeCheckerTexture(512u, 512u, Vec3f(0.10f), Vec3f(0.90f), 128.0f, 128.0f));
        GpuMaterial mChk = MakeMatteMaterial(Vec3f(1.0f));
        mChk.albedoTexId = 0;
        sc.materials.push_back(mChk);

        addTexturedQuad(sc, Point3f(-2.0f, -2.0f, 0.0f), Point3f(2.0f, -2.0f, 0.0f),
                        Point3f(2.0f, 2.0f, 0.0f), Point3f(-2.0f, 2.0f, 0.0f), Vec2f(0.0f, 0.0f),
                        Vec2f(1.0f, 0.0f), Vec2f(1.0f, 1.0f), Vec2f(0.0f, 1.0f), 0u);

        GpuPunctualLight frontLight{};
        frontLight.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
        frontLight.direction = Vec3f(0.0f, 0.0f, -1.0f);
        frontLight.colorIntensity = Vec3f(kPi);
        sc.punctualLights.push_back(frontLight);

        CameraParams cam;
        cam.type = CameraType::kOrthographic;
        cam.position = Point3f(0.0f, 0.0f, 3.0f);
        cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.hasScreenWindow = true;
        cam.screenWindow[0] = -2.0f;
        cam.screenWindow[1] = 2.0f;
        cam.screenWindow[2] = -2.0f;
        cam.screenWindow[3] = 2.0f;

        SceneResource resCw, resOx;
        resCw.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        resOx.Build(sc, 0u, "", RayTraceBackend::kOptiX);

        RenderSettings set;
        set.maxDepth = 1;
        set.pixelFilter = PixelFilterType::kBox;
        set.filterRadius = 0.5f;
        set.targetSpp = 1u;

        std::vector<float> imgCw = renderLinear(resCw, cam, set, 64u, 64u, 1u);
        std::vector<float> imgOx = renderLinear(resOx, cam, set, 64u, 64u, 1u);
        TEST_ASSERT(!imgCw.empty() && !imgOx.empty(), "Orthographic mip render non-finite");

        orthoStd = roiStdDev(imgCw, 64u, 8u, 8u, 56u, 56u, &orthoMean);
        float orthoSsim = 0.0f;
        computeRmseAndSsim(imgCw, imgOx, &orthoOxRmse, &orthoSsim);
        TEST_ASSERT(orthoStd < 0.03f && fabsf(orthoMean - 0.50f) < 0.03f && orthoOxRmse < 0.015f,
                    "Orthographic camera RayDifferential did not mip-filter high-freq checker");
    }

    float realOxRmse = 0.0f;
    float realOxSsim = 0.0f;
    float envOxRmse = 0.0f;
    float envOxSsim = 0.0f;
    {
        SceneData sc;
        sc.textures.push_back(MakeCheckerTexture(256u, 256u, Vec3f(0.20f, 0.35f, 0.75f),
                                                 Vec3f(0.85f, 0.75f, 0.25f), 16.0f, 16.0f));
        GpuMaterial mTex = MakeMatteMaterial(Vec3f(1.0f));
        mTex.albedoTexId = 0;
        sc.materials.push_back(mTex);

        addTexturedQuad(sc, Point3f(-4.0f, -2.0f, -4.0f), Point3f(4.0f, -2.0f, -4.0f),
                        Point3f(4.0f, 4.0f, -4.0f), Point3f(-4.0f, 4.0f, -4.0f), Vec2f(0.0f, 0.0f),
                        Vec2f(2.0f, 0.0f), Vec2f(2.0f, 2.0f), Vec2f(0.0f, 2.0f), 0u);
        addTexturedQuad(sc, Point3f(4.0f, -2.0f, 4.0f), Point3f(-4.0f, -2.0f, 4.0f),
                        Point3f(-4.0f, 4.0f, 4.0f), Point3f(4.0f, 4.0f, 4.0f), Vec2f(0.0f, 0.0f),
                        Vec2f(2.0f, 0.0f), Vec2f(2.0f, 2.0f), Vec2f(0.0f, 2.0f), 0u);
        addTexturedQuad(sc, Point3f(-4.0f, -2.0f, 4.0f), Point3f(-4.0f, -2.0f, -4.0f),
                        Point3f(-4.0f, 4.0f, -4.0f), Point3f(-4.0f, 4.0f, 4.0f), Vec2f(0.0f, 0.0f),
                        Vec2f(2.0f, 0.0f), Vec2f(2.0f, 2.0f), Vec2f(0.0f, 2.0f), 0u);
        addTexturedQuad(sc, Point3f(4.0f, -2.0f, -4.0f), Point3f(4.0f, -2.0f, 4.0f),
                        Point3f(4.0f, 4.0f, 4.0f), Point3f(4.0f, 4.0f, -4.0f), Vec2f(0.0f, 0.0f),
                        Vec2f(2.0f, 0.0f), Vec2f(2.0f, 2.0f), Vec2f(0.0f, 2.0f), 0u);
        addTexturedQuad(sc, Point3f(-4.0f, -2.0f, 4.0f), Point3f(4.0f, -2.0f, 4.0f),
                        Point3f(4.0f, -2.0f, -4.0f), Point3f(-4.0f, -2.0f, -4.0f),
                        Vec2f(0.0f, 0.0f), Vec2f(2.0f, 0.0f), Vec2f(2.0f, 2.0f), Vec2f(0.0f, 2.0f),
                        0u);

        GpuPunctualLight pt{};
        pt.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        pt.position = Point3f(0.0f, 2.0f, 0.0f);
        pt.colorIntensity = Vec3f(45.0f);
        sc.punctualLights.push_back(pt);

        SceneResource resCw, resOx;
        resCw.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        resOx.Build(sc, 0u, "", RayTraceBackend::kOptiX);

        RenderSettings set;
        set.maxDepth = 2;
        set.targetSpp = 16u;

        CameraParams camReal;
        camReal.type = CameraType::kRealistic;
        camReal.lensPresetId = 1u;
        camReal.position = Point3f(0.0f, 0.5f, 1.5f);
        camReal.lookAt = Point3f(0.0f, 0.5f, -4.0f);
        camReal.up = Vec3f(0.0f, 1.0f, 0.0f);
        camReal.focalDistance = 5.5f;
        camReal.lensRadius = 0.008f;

        std::vector<float> realCw = renderLinear(resCw, camReal, set, 64u, 64u, 16u);
        std::vector<float> realOx = renderLinear(resOx, camReal, set, 64u, 64u, 16u);
        TEST_ASSERT(!realCw.empty() && !realOx.empty(), "Realistic camera RayDiff non-finite");
        float realMean = 0.0f;
        roiStdDev(realCw, 64u, 8u, 8u, 56u, 56u, &realMean);
        computeRmseAndSsim(realCw, realOx, &realOxRmse, &realOxSsim);
        TEST_ASSERT(realMean > 0.05f && realOxRmse < 0.025f && realOxSsim > 0.98f,
                    "Realistic camera RayDifferential parity or exposure failed");

        CameraParams camEnv;
        camEnv.type = CameraType::kEnvironment;
        camEnv.position = Point3f(0.0f, 0.5f, 0.0f);
        camEnv.lookAt = Point3f(0.0f, 0.5f, -1.0f);
        camEnv.up = Vec3f(0.0f, 1.0f, 0.0f);

        std::vector<float> envCw = renderLinear(resCw, camEnv, set, 64u, 32u, 16u);
        std::vector<float> envOx = renderLinear(resOx, camEnv, set, 64u, 32u, 16u);
        TEST_ASSERT(!envCw.empty() && !envOx.empty(), "Environment camera RayDiff non-finite");
        float envMean = 0.0f;
        roiStdDev(envCw, 64u, 4u, 8u, 60u, 28u, &envMean);
        computeRmseAndSsim(envCw, envOx, &envOxRmse, &envOxSsim);
        TEST_ASSERT(envMean > 0.05f && envOxRmse < 0.015f && envOxSsim > 0.99f,
                    "Environment camera RayDifferential parity or exposure failed");
    }

    std::printf("[PASS] TestP25RayDiffAndAnisoTex2DGradGpuOracle (anisoL=%.3f anisoR=%.3f "
                "anisoOx=(%.4f,%.4f) mirL=%.3f mirR=%.3f mirOx=(%.4f,%.4f) orthoStd=%.4f "
                "orthoMean=%.3f realOx=(%.4f,%.4f) envOx=(%.4f,%.4f))\n",
                anisoSharpLeft, anisoSmoothRight, anisoOxRmse, anisoOxSsim, mirSharpLeft,
                mirSmoothRight, mirOxRmse, mirOxSsim, orthoStd, orthoMean, realOxRmse, realOxSsim,
                envOxRmse, envOxSsim);
    return true;
}

} // namespace pbrt_tests
