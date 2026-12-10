#include "test_harness.hpp"
#include "test_kernels.hpp"

#include "accel/bvh_cache.hpp"
#include "accel/cwbvh_traversal.cuh"
#include "camera/realistic_camera.cuh"
#include "core/cuda_check.cuh"
#include "core/device_buffer.cuh"
#include "core/math.cuh"
#include "denoise/oidn_denoiser.hpp"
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
    hardSc.defaultCamera = CreateBuiltinScene(BuiltinSceneId::kCornell).defaultCamera;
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
        renderToLinear(hardRes, hardSc.defaultCamera, ptSet, 64u, &ptHardLum, &ptHardDir);

    RenderSettings diSet = ptSet;
    diSet.enableRestirDI = true;
    diSet.restirSpatialSamples = 4u;
    diSet.restirSpatialPasses = 2u;
    float diHardLum = 0.0f;
    std::vector<float> diHardDir;
    std::vector<float> diHardImg =
        renderToLinear(hardRes, hardSc.defaultCamera, diSet, 64u, &diHardLum, &diHardDir);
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

    CameraParams vigCam = interSc.defaultCamera;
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
    adInteg.RenderSamples(hardRes, hardSc.defaultCamera, adSet, 16u);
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
    adInteg.RenderSamples(hardRes, hardSc.defaultCamera, adSet, 4u);
    adInteg.ResolveAOVs();
    adInteg.ResetFilm();
    CameraParams movedCam = hardSc.defaultCamera;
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
    ptInteg.RenderSamples(res, sc.defaultCamera, ptSet, kGiSpp);
    ptInteg.ResolveAOVs();
    std::vector<float> ptImg = ptInteg.Film().linearColor.DownloadVector();

    RenderSettings giSet = ptSet;
    giSet.enableRestirGI = true;
    giSet.restirSpatialSamples = 4u;
    giSet.restirSpatialPasses = 2u;
    WavefrontIntegrator giInteg;
    giInteg.Initialize(kW, kH);
    giInteg.RenderSamples(res, sc.defaultCamera, giSet, kGiSpp);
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
        diGiInteg.RenderSamples(res, sc.defaultCamera, diGiSet, 32u);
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
        slicedInteg.RenderTileBounceRange(res, sc.defaultCamera, giSet, fullTile, s, 0, 2);
        slicedInteg.RenderTileBounceRange(res, sc.defaultCamera, giSet, fullTile, s, 2, 5);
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
            tiledInteg.RenderTileBounceRange(res, sc.defaultCamera, giSet, tl, s, 0, 5);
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

    CameraParams mbCam = spSc.defaultCamera;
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
    std::vector<float> cornellRgb =
        renderScene(cornell, cornell.defaultCamera, kCW, kCH, rgbSet, 32u, nullptr, &lumCornellRgb);
    std::vector<float> cornellHwss = renderScene(cornell, cornell.defaultCamera, kCW, kCH, hwssSet,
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
        renderScene(dispScene, dispScene.defaultCamera, 64u, 64u, hwssSet, 32u, nullptr, &lumDisp);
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
    lensScene.defaultCamera.type = CameraType::kRealistic;
    lensScene.defaultCamera.lensPresetId = 1u;
    lensScene.defaultCamera.apertureBlades = 6;
    lensScene.defaultCamera.vignetteStrength = 0.2f;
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
    std::vector<float> lensAch = renderResource(lensRes, lensScene.defaultCamera, kLW, kLH,
                                                lensAchSet, 128u, nullptr, &lumLensAch);
    std::vector<float> lensDisp = renderResource(lensRes, lensScene.defaultCamera, kLW, kLH,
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
        renderResource(medRes, medScene.defaultCamera, 64u, 64u, rgbSet, 24u, nullptr, &lumMedRgb);
    std::vector<float> medHwss = renderResource(medRes, medScene.defaultCamera, 64u, 64u, hwssSet,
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
        whiteSc.envMap = std::move(whiteEnv);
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
                renderLinear(whiteRes, whiteSc.defaultCamera, 32u, 32u, fs, 16u);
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
        std::vector<float> imgRef = renderLinear(res, sd.defaultCamera, kAW, kAH, refSet, kASpp);

        RenderSettings smpSet = refSet;
        smpSet.samplerType = SamplerType::kIndependent;
        std::vector<float> imgIndep = renderLinear(res, sd.defaultCamera, kAW, kAH, smpSet, 4u);
        smpSet.samplerType = SamplerType::kOwenSobol;
        std::vector<float> imgSobol = renderLinear(res, sd.defaultCamera, kAW, kAH, smpSet, 4u);
        smpSet.samplerType = SamplerType::kZSobol;
        std::vector<float> imgZSobol = renderLinear(res, sd.defaultCamera, kAW, kAH, smpSet, 4u);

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
            renderLinear(res, sd.defaultCamera, kAW, kAH, adRefSet, kASpp, nullptr, &refSt);

        RenderSettings adSet = adRefSet;
        adSet.adaptiveThreshold = 0.05f;
        adSet.adaptiveMinSpp = 8u;
        adSet.targetSpp = kASpp;
        WavefrontIntegrator adInteg;
        adInteg.Initialize(kAW, kAH);
        SampleStats adaptSt = adInteg.RenderSamples(res, sd.defaultCamera, adSet, kASpp);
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
        flatSc.envMap = std::move(flatEnv);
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
            earlyInteg.RenderSamples(flatRes, flatSc.defaultCamera, earlySet, 64u);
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
                            .RenderTileBounceRange(res, sd.defaultCamera, tileBase, tl, s, 0, 4)
                            .raysTraced;
                    adaptTileRays +=
                        tAdaptInteg
                            .RenderTileBounceRange(res, sd.defaultCamera, tileAdapt, tl, s, 0, 4)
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
        darkSc.defaultCamera.position = Point3f(0.0f, 0.0f, 3.0f);
        darkSc.defaultCamera.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        SceneResource darkRes;
        darkRes.Build(darkSc, 0u, "", RayTraceBackend::kCWBVH8);
        WavefrontIntegrator darkInteg;
        darkInteg.Initialize(32u, 32u);
        RenderSettings darkSet;
        darkSet.maxDepth = 2;
        darkSet.adaptiveThreshold = 0.02f;
        darkSet.adaptiveMinSpp = 4u;
        SampleStats darkSt = darkInteg.RenderSamples(darkRes, darkSc.defaultCamera, darkSet, 4u);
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
        sc.envMap.width = 4u;
        sc.envMap.height = 2u;
        sc.envMap.rgbaFloat.assign(4u * 2u * 4u, 1.0f);
        sc.defaultCamera.position = Point3f(0.0f, 0.0f, 2.4f);
        sc.defaultCamera.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        sc.defaultCamera.vfovDeg = 42.0f;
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
        Vec3f rgbMean = renderMeanAndCheck(res, sc.defaultCamera, false);
        Vec3f specMean = renderMeanAndCheck(res, sc.defaultCamera, true);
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
        ifSc.envMap.width = 4u;
        ifSc.envMap.height = 2u;
        ifSc.envMap.rgbaFloat.assign(4u * 2u * 4u, 1.0f);
        ifSc.defaultCamera.position = Point3f(0.0f, 0.0f, 3.0f);
        ifSc.defaultCamera.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        ifSc.defaultCamera.vfovDeg = 40.0f;
        SceneResource ifRes;
        ifRes.Build(ifSc, 0u, "", RayTraceBackend::kCWBVH8);
        Vec3f albRgb(0.0f);
        Vec3f albSpec(0.0f);
        Vec3f rgbMean = renderMeanAndCheck(ifRes, ifSc.defaultCamera, false, &albRgb);
        Vec3f specMean = renderMeanAndCheck(ifRes, ifSc.defaultCamera, true, &albSpec);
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
        sc->envMap.width = 4u;
        sc->envMap.height = 2u;
        sc->envMap.rgbaFloat.assign(4u * 2u * 4u, 1.0f);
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
        sc.envMap.width = 4u;
        sc.envMap.height = 2u;
        sc.envMap.rgbaFloat.assign(4u * 2u * 4u, 0.45f);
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

} // namespace pbrt_tests
