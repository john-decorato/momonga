#include "test_gpu_helpers.hpp"
#include "test_harness.hpp"
#include "test_kernels.hpp"

#include "accel/bvh_cache.hpp"
#include "accel/cwbvh_traversal.cuh"
#include "camera/realistic_camera.cuh"
#include "core/cuda_check.cuh"
#include "core/device_buffer.cuh"
#include "core/math.cuh"
#include "denoise/denoiser.hpp"
#include "display/image_io.hpp"
#include "gpu/caustics_sms.cuh"
#include "gpu/path_guiding.cuh"
#include "gpu/restir_gi.cuh"
#include "gpu/wavefront_closure.cuh"
#include "gpu/wavefront_integrator.hpp"
#include "gpu/wavefront_launchers.hpp"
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
    GpuRenderExtras ptHardExtras{};
    ptHardExtras.direct = &ptHardDir;
    std::vector<float> ptHardImg = RenderResourceLinear(hardRes, hardSc.ActiveCamera(), ptSet, kW,
                                                        kH, 64u, &ptHardLum, &ptHardExtras);

    RenderSettings diSet = ptSet;
    diSet.enableRestirDI = true;
    diSet.restirSpatialSamples = 4u;
    diSet.restirSpatialPasses = 2u;
    float diHardLum = 0.0f;
    std::vector<float> diHardDir;
    GpuRenderExtras diHardExtras{};
    diHardExtras.direct = &diHardDir;
    std::vector<float> diHardImg = RenderResourceLinear(hardRes, hardSc.ActiveCamera(), diSet, kW,
                                                        kH, 64u, &diHardLum, &diHardExtras);
    float hardRmse = ComputeImageRmse(ptHardImg, diHardImg);
    float directRmse = ComputeImageRmse(ptHardDir, diHardDir);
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
    std::vector<float> spPtImg =
        RenderResourceLinear(interRes, vigCam, spPtSet, kW, kH, 96u, &spPtLum);

    RenderSettings spDiSet = spPtSet;
    spDiSet.enableRestirDI = true;
    spDiSet.restirSpatialSamples = 3u;
    spDiSet.restirSpatialPasses = 1u;
    float spDiLum = 0.0f;
    std::vector<float> spDiImg =
        RenderResourceLinear(interRes, vigCam, spDiSet, kW, kH, 96u, &spDiLum);
    float spRmse = ComputeReinhardRmse(spPtImg, spDiImg);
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
    float smsDiff = ComputeImageRmse(noSmsImg, yesSmsImg);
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
    GpuRenderExtras hwssExtras{};
    hwssExtras.albedo = &hwssAlbedo;
    std::vector<float> cornellRgb =
        RenderSceneLinear(cornell, cornell.ActiveCamera(), rgbSet, kCW, kCH, 32u,
                          RayTraceBackend::kAuto, &lumCornellRgb);
    std::vector<float> cornellHwss =
        RenderSceneLinear(cornell, cornell.ActiveCamera(), hwssSet, kCW, kCH, 32u,
                          RayTraceBackend::kAuto, &lumCornellHwss, &hwssExtras);
    TEST_ASSERT(!cornellRgb.empty() && !cornellHwss.empty(),
                "Cornell spectral render had non-finite pixels");
    float cornellLumRelDiff = fabsf(lumCornellHwss - lumCornellRgb) / fmaxf(1e-4f, lumCornellRgb);
    float cornellRmse = ComputeClampedRmse(cornellRgb, cornellHwss, 4.0f);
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
    std::vector<float> dispImg = RenderSceneLinear(dispScene, dispScene.ActiveCamera(), hwssSet,
                                                   64u, 64u, 32u, RayTraceBackend::kAuto, &lumDisp);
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
    std::vector<float> lensAch = RenderResourceLinear(lensRes, lensScene.ActiveCamera(), lensAchSet,
                                                      kLW, kLH, 128u, &lumLensAch);
    std::vector<float> lensDisp = RenderResourceLinear(lensRes, lensScene.ActiveCamera(),
                                                       lensDispSet, kLW, kLH, 128u, &lumLensDisp);
    float lensDiff = ComputeClampedRmse(lensAch, lensDisp, 4.0f);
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
        RenderResourceLinear(medRes, medScene.ActiveCamera(), rgbSet, 64u, 64u, 24u, &lumMedRgb);
    std::vector<float> medHwss =
        RenderResourceLinear(medRes, medScene.ActiveCamera(), hwssSet, 64u, 64u, 24u, &lumMedHwss);
    float medLumRelDiff = fabsf(lumMedHwss - lumMedRgb) / fmaxf(1e-4f, lumMedRgb);
    float medRmse = ComputeClampedRmse(medRgb, medHwss, 4.0f);
    TEST_ASSERT(!medRgb.empty() && !medHwss.empty() && medLumRelDiff < 0.06f && medRmse < 0.08f,
                "Spectral participating media + Beer-Lambert parity failed");

    std::printf("[PASS] TestP14SpectralHWSSAndRgb2SpecOracle (cornellRmse=%.4f, mediaRmse=%.4f, "
                "lensDiff=%.4f, skyHf=%.4f)\n",
                cornellRmse, medRmse, lensDiff, skyHfNoise);
    return true;
}

bool TestP15PathGuidingAndSmsProductionOracle() {
    auto renderLinearOffset = [&](const SceneResource& res, const CameraParams& cam, uint32_t w,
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
        std::vector<float> imgRef =
            RenderResourceLinear(gRes, gCam, gBase, 64u, 64u, 512u, &lumGRef);
        std::vector<float> imgOff =
            renderLinearOffset(gRes, gCam, 64u, 64u, gBase, 512u, 64u, &lumGOff);
        std::vector<float> imgOn =
            renderLinearOffset(gRes, gCam, 64u, 64u, gGuided, 512u, 64u, &lumGOn);

        rmseGOff = ComputeClampedRmse(imgRef, imgOff, 8.0f);
        rmseGOn = ComputeClampedRmse(imgRef, imgOn, 8.0f);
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
        std::vector<float> imgPt =
            RenderResourceLinear(smRes, smCam, ptSet, 64u, 64u, 128u, &lumPt);
        std::vector<float> imgSms =
            RenderResourceLinear(smRes, smCam, smsSet, 64u, 64u, 64u, &lumSms);
        mirrorE2ERel = fabsf(lumSms - lumPt) / fmaxf(1e-4f, lumPt);
        mirrorE2ERmse = ComputeClampedRmse(imgPt, imgSms, 8.0f);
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
        RenderResourceLinear(unblkRes, occCam, occSet, 32u, 32u, 4u, &unblockedLum);

        SceneData blkSc = buildOcclusionScene(true);
        SceneResource blkRes;
        blkRes.Build(blkSc, 0u, "", RayTraceBackend::kCWBVH8);
        RenderResourceLinear(blkRes, occCam, occSet, 32u, 32u, 4u, &blockedLum);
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

        std::vector<float> imgOff =
            RenderResourceLinear(cwRes, cCam, ptSet, 64u, 64u, 32u, &causticPtLum);
        std::vector<float> imgSms =
            RenderResourceLinear(cwRes, cCam, smsSet, 64u, 64u, 32u, &causticSmsLum);
        float causticSpecLum = 0.0f;
        std::vector<float> imgSpec =
            RenderResourceLinear(cwRes, cCam, specSet, 64u, 64u, 32u, &causticSpecLum);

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
        std::vector<float> imgOx = RenderResourceLinear(oxRes, cCam, smsSet, 64u, 64u, 32u, &lumOx);
        optixParityRel = fabsf(lumOx - causticSmsLum) / fmaxf(1e-4f, causticSmsLum);
        float rmseOx = ComputeClampedRmse(imgSms, imgOx, 8.0f);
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
            fs.targetSpp = 16u;
            std::vector<float> img =
                RenderResourceLinear(whiteRes, whiteSc.ActiveCamera(), fs, 32u, 32u, 16u);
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

        gaussSet.targetSpp = 16u;
        mitchellSet.targetSpp = 16u;
        std::vector<float> fGauss = RenderResourceLinear(chkRes, chkCam, gaussSet, 64u, 64u, 16u);
        std::vector<float> fMitchell =
            RenderResourceLinear(chkRes, chkCam, mitchellSet, 64u, 64u, 16u);
        float filterDiff = ComputeClampedRmse(fGauss, fMitchell, 8.0f);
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
        refSet.targetSpp = kASpp;
        std::vector<float> imgRef =
            RenderResourceLinear(res, sd.ActiveCamera(), refSet, kAW, kAH, kASpp);

        RenderSettings smpSet = refSet;
        smpSet.targetSpp = 4u;
        smpSet.samplerType = SamplerType::kIndependent;
        std::vector<float> imgIndep =
            RenderResourceLinear(res, sd.ActiveCamera(), smpSet, kAW, kAH, 4u);
        smpSet.samplerType = SamplerType::kOwenSobol;
        std::vector<float> imgSobol =
            RenderResourceLinear(res, sd.ActiveCamera(), smpSet, kAW, kAH, 4u);
        smpSet.samplerType = SamplerType::kZSobol;
        std::vector<float> imgZSobol =
            RenderResourceLinear(res, sd.ActiveCamera(), smpSet, kAW, kAH, 4u);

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
        GpuRenderExtras refExtras{};
        refExtras.stats = &refSt;
        std::vector<float> adRef = RenderResourceLinear(res, sd.ActiveCamera(), adRefSet, kAW, kAH,
                                                        kASpp, nullptr, &refExtras);

        RenderSettings adSet = adRefSet;
        adSet.adaptiveThreshold = 0.05f;
        adSet.adaptiveMinSpp = 8u;
        adSet.targetSpp = kASpp;
        SampleStats adaptSt{};
        GpuRenderExtras adaptExtras{};
        adaptExtras.stats = &adaptSt;
        std::vector<float> adCol = RenderResourceLinear(res, sd.ActiveCamera(), adSet, kAW, kAH,
                                                        kASpp, nullptr, &adaptExtras);
        adaptRmse = ComputeClampedRmse(adRef, adCol, 8.0f);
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
                                  Vec3f* albedoCenterOut = nullptr,
                                  uint32_t sppOverride = 0u) -> Vec3f {
        sharedInteg.ResetFilm();
        RenderSettings s;
        s.maxDepth = 6;
        s.rrStartDepth = 4;
        s.enableSpectral = spectral;
        s.enableRestirDI = false;
        s.enableRestirGI = false;
        sharedInteg.RenderSamples(res, cam, s, (sppOverride > 0u) ? sppOverride : kSpp);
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
        uint32_t caseSpp =
            (static_cast<MaterialType>(c.mats[c.sphereMatId].type) == MaterialType::kSubsurface)
                ? 128u
                : kSpp;
        Vec3f rgbMean = renderMeanAndCheck(res, sc.ActiveCamera(), false, nullptr, caseSpp);
        Vec3f specMean = renderMeanAndCheck(res, sc.ActiveCamera(), true, nullptr, caseSpp);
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
        std::vector<float> col = RenderSceneLinear(sc, cam, settings, w, h, spp, be);
        if (col.empty()) return Vec3f(-1.0f);
        if (outImg != nullptr) *outImg = col;
        return RoiMeanRgb(col, w, w / 3u, h / 3u, (w * 2u) / 3u, (h * 2u) / 3u);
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
            renderCenterRgb(sc, cam, sRgb, RayTraceBackend::kCWBVH8, 128u, 32u, 32u, &imgRgb);
        TEST_ASSERT(rgbMean.x >= 0.0f, "Textured SSS RGB render non-finite");

        // Compare top-left vs top-right quadrants of the front face (different checker cells)
        float lA = RoiMeanLuminance(imgRgb, 32u, 9u, 9u, 14u, 14u);
        float lB = RoiMeanLuminance(imgRgb, 32u, 18u, 9u, 23u, 14u);
        float hiL = fmaxf(lA, lB);
        float loL = fminf(lA, lB);
        texContrastRatio = hiL / fmaxf(1e-4f, loL);
        TEST_ASSERT(texContrastRatio > 1.35f,
                    "Textured SSS checkerboard failed to preserve bright vs dark exit contrast");

        RenderSettings sSpec = sRgb;
        sSpec.enableSpectral = true;
        Vec3f specMean = renderCenterRgb(sc, cam, sSpec, RayTraceBackend::kCWBVH8, 128u, 32u, 32u);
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
        std::vector<float> imgCw = RenderResourceLinear(cwRes, cam, ptSet, kW, kH, 16u, &lumCw);
        std::vector<float> imgOx = RenderResourceLinear(oxRes, cam, ptSet, kW, kH, 16u, &lumOx);

        RenderSettings specSet = ptSet;
        specSet.enableSpectral = true;
        std::vector<float> imgSpec =
            RenderResourceLinear(cwRes, cam, specSet, kW, kH, 16u, &lumSpec);

        RenderSettings restirSet = ptSet;
        restirSet.enableRestirDI = true;
        restirSet.enableRestirGI = false;
        std::vector<float> imgRestir =
            RenderResourceLinear(cwRes, cam, restirSet, kW, kH, 32u, &lumRestir);

        TEST_ASSERT(!imgCw.empty() && !imgOx.empty() && !imgSpec.empty() && !imgRestir.empty(),
                    "Analytic lights rendering produced non-finite pixels");

        int sx = 0, sy = 0, dx = 0, dy = 0, qx = 0, qy = 0, qOutX = 0, qOutY = 0;
        bool projOk =
            ProjectWorldToPixel(cam, kW, kH, sph.position, &sx, &sy) &&
            ProjectWorldToPixel(cam, kW, kH, dsk.position, &dx, &dy) &&
            ProjectWorldToPixel(cam, kW, kH, qd.position + 0.5f * (qd.edgeU + qd.edgeV), &qx,
                                &qy) &&
            ProjectWorldToPixel(cam, kW, kH, qd.position - 0.25f * qd.edgeU + 0.85f * qd.edgeV,
                                &qOutX, &qOutY);
        TEST_ASSERT(projOk, "Projected analytic light targets out of frame");

        Vec3f pixSph = SamplePixelNeighborhoodRgb(imgCw, kW, kH, sx, sy, 0);
        Vec3f pixDsk = SamplePixelNeighborhoodRgb(imgCw, kW, kH, dx, dy, 0);
        Vec3f pixQuad = SamplePixelNeighborhoodRgb(imgCw, kW, kH, qx, qy, 0);
        Vec3f pixQuadOut = SamplePixelNeighborhoodRgb(imgCw, kW, kH, qOutX, qOutY, 0);
        Vec3f pixFloor = SamplePixelNeighborhoodRgb(imgCw, kW, kH, static_cast<int>(kW / 2u),
                                                    static_cast<int>(kH) - 8, 2);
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
        float rmseOx = ComputeReinhardRmse(imgCw, imgOx);
        TEST_ASSERT(oxRelA < 0.03f && rmseOx < 0.03f,
                    "OptiX vs CWBVH8 analytic light parity failed");

        specRelA = fabsf(lumSpec - lumCw) / fmaxf(1e-4f, lumCw);
        float rmseSpec = ComputeReinhardRmse(imgCw, imgSpec);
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
        std::vector<float> imgAnCw =
            RenderResourceLinear(resAnCw, cam, set, 64u, 48u, 64u, &lumAnCw);
        std::vector<float> imgAnOx =
            RenderResourceLinear(resAnOx, cam, set, 64u, 48u, 64u, &lumAnOx);
        std::vector<float> imgTri =
            RenderResourceLinear(resTriCw, cam, set, 64u, 48u, 64u, &lumTri);

        quadMisRel = fabsf(lumAnCw - lumTri) / fmaxf(1e-4f, lumTri);
        quadMisOxRel = fabsf(lumAnOx - lumTri) / fmaxf(1e-4f, lumTri);
        float rmseAnTri = ComputeReinhardRmse(imgAnCw, imgTri);
        float rmseOxTri = ComputeReinhardRmse(imgAnOx, imgTri);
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
        std::vector<float> imgCw = RenderResourceLinear(cwRes, cam, set, kW, kH, 16u, &lumCw);
        std::vector<float> imgOx = RenderResourceLinear(oxRes, cam, set, kW, kH, 16u, &lumOx);

        Vec3f leftFloor =
            SamplePixelNeighborhoodRgb(imgCw, kW, kH, 16, static_cast<int>(kH) - 6, 2);
        Vec3f rightFloor =
            SamplePixelNeighborhoodRgb(imgCw, kW, kH, 48, static_cast<int>(kH) - 6, 2);
        instOxRel = fabsf(lumOx - lumCw) / fmaxf(1e-4f, lumCw);
        float rmseOx = ComputeReinhardRmse(imgCw, imgOx);
        TEST_ASSERT(!imgCw.empty() && !imgOx.empty() && Luminance(leftFloor) > 0.10f &&
                        Luminance(rightFloor) > 0.10f && instOxRel < 0.03f && rmseOx < 0.03f,
                    "Instanced emissive mesh NEE/parity failed");

        // Move right emissive instance much closer to right floor and refit Light BVH
        instSc.instances[1].objToWorld = Mat4f::Translate(Vec3f(1.1f, 0.52f, 0.25f)) * tilt;
        cwRes.RefitInstances(instSc);
        oxRes.RefitInstances(instSc);
        float lumRefitCw = 0.0f, lumRefitOx = 0.0f;
        std::vector<float> imgRefitCw =
            RenderResourceLinear(cwRes, cam, set, kW, kH, 16u, &lumRefitCw);
        std::vector<float> imgRefitOx =
            RenderResourceLinear(oxRes, cam, set, kW, kH, 16u, &lumRefitOx);
        Vec3f rightFloorMoved =
            SamplePixelNeighborhoodRgb(imgRefitCw, kW, kH, 48, static_cast<int>(kH) - 6, 2);
        instRefitRatio = Luminance(rightFloorMoved) / fmaxf(1e-4f, Luminance(rightFloor));
        float rmseRefitOx = ComputeReinhardRmse(imgRefitCw, imgRefitOx);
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
        std::vector<float> imgCw = RenderResourceLinear(dirCw, cam, dirSet, kDW, kDH, 64u, &lumCw);
        std::vector<float> imgOx = RenderResourceLinear(dirOx, cam, dirSet, kDW, kDH, 64u, &lumOx);

        RenderSettings dirRestirSet = dirSet;
        dirRestirSet.enableRestirDI = true;
        dirRestirSet.enableRestirGI = false;
        std::vector<float> imgRestir =
            RenderResourceLinear(dirCw, cam, dirRestirSet, kDW, kDH, 64u, &lumRestir);

        float cos0 = fmaxf(0.0f, -dirRed.direction.y);
        float cos1 = fmaxf(0.0f, -dirBlue.direction.y);
        Vec3f expected((0.8f / kPi) * 4.0f * cos0, 0.0f, (0.8f / kPi) * 16.0f * cos1);

        Vec3f meanCw = SamplePixelNeighborhoodRgb(imgCw, kDW, kDH, 16, 16, 4);
        Vec3f meanOx = SamplePixelNeighborhoodRgb(imgOx, kDW, kDH, 16, 16, 4);
        Vec3f meanRestir = SamplePixelNeighborhoodRgb(imgRestir, kDW, kDH, 16, 16, 4);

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
        std::vector<float> imgCw = RenderResourceLinear(cwRes, cam, set, kW, kH, 8u, &lumCw);
        std::vector<float> imgOx = RenderResourceLinear(oxRes, cam, set, kW, kH, 8u, &lumOx);

        RenderSettings specSet = set;
        specSet.enableSpectral = true;
        std::vector<float> imgSpec =
            RenderResourceLinear(cwRes, cam, specSet, kW, kH, 16u, &lumSpec);

        int bx = 0, by = 0, dx = 0, dy = 0, sxP = 0, syP = 0, sxN = 0, syN = 0;
        TEST_ASSERT(ProjectWorldToPixel(cam, kW, kH, Point3f(1.25f, 0.0f, 0.0f), &bx, &by) &&
                        ProjectWorldToPixel(cam, kW, kH, Point3f(-1.25f, 0.0f, 0.0f), &dx, &dy) &&
                        ProjectWorldToPixel(cam, kW, kH, Point3f(1.25f, 0.0f, 0.06f), &sxP, &syP) &&
                        ProjectWorldToPixel(cam, kW, kH, Point3f(1.25f, 0.0f, -0.06f), &sxN, &syN),
                    "IES projection points out of frame");
        float bLum = Luminance(SamplePixelNeighborhoodRgb(imgCw, kW, kH, bx, by, 1));
        float dLum = Luminance(SamplePixelNeighborhoodRgb(imgCw, kW, kH, dx, dy, 1));
        float seamPlus = Luminance(SamplePixelNeighborhoodRgb(imgCw, kW, kH, sxP, syP, 1));
        float seamMinus = Luminance(SamplePixelNeighborhoodRgb(imgCw, kW, kH, sxN, syN, 1));
        iesContrast = bLum / fmaxf(1e-5f, dLum);
        iesSeamDiff = fabsf(seamPlus - seamMinus) / fmaxf(1e-4f, 0.5f * (seamPlus + seamMinus));
        iesOxRel = fabsf(lumOx - lumCw) / fmaxf(1e-4f, lumCw);
        iesSpecRel = fabsf(lumSpec - lumCw) / fmaxf(1e-4f, lumCw);
        float rmseOx = ComputeReinhardRmse(imgCw, imgOx);
        float rmseSpec = ComputeReinhardRmse(imgCw, imgSpec);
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
        std::vector<float> sImgCw = RenderResourceLinear(sphCw, cam, set, 64u, 48u, 16u, &sLumCw);
        std::vector<float> sImgOx = RenderResourceLinear(sphOx, cam, set, 64u, 48u, 16u, &sLumOx);
        int sbx = 0, sby = 0, sdx = 0, sdy = 0;
        TEST_ASSERT(ProjectWorldToPixel(cam, 64u, 48u, Point3f(1.25f, 0.0f, 0.0f), &sbx, &sby) &&
                        ProjectWorldToPixel(cam, 64u, 48u, Point3f(-1.25f, 0.0f, 0.0f), &sdx, &sdy),
                    "Sphere IES projection out of frame");
        float sbLum = Luminance(SamplePixelNeighborhoodRgb(sImgCw, 64u, 48u, sbx, sby, 1));
        float sdLum = Luminance(SamplePixelNeighborhoodRgb(sImgCw, 64u, 48u, sdx, sdy, 1));
        sphereIesOxRel = fabsf(sLumOx - sLumCw) / fmaxf(1e-4f, sLumCw);
        float sRmseOx = ComputeReinhardRmse(sImgCw, sImgOx);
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
        std::vector<float> dImgCw = RenderResourceLinear(dskCw, cam, set, 64u, 48u, 16u, &dLumCw);
        std::vector<float> dImgOx = RenderResourceLinear(dskOx, cam, set, 64u, 48u, 16u, &dLumOx);
        float dbLum = Luminance(SamplePixelNeighborhoodRgb(dImgCw, 64u, 48u, sbx, sby, 1));
        float ddLum = Luminance(SamplePixelNeighborhoodRgb(dImgCw, 64u, 48u, sdx, sdy, 1));
        float diskIesOxRel = fabsf(dLumOx - dLumCw) / fmaxf(1e-4f, dLumCw);
        float dRmseOx = ComputeReinhardRmse(dImgCw, dImgOx);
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
            RenderResourceLinear(resUnrolled, cam, set, kW, kH, 8u, &lumUnrolled);

        int wx = 0, wy = 0, vx = 0, vy = 0, ox = 0, oy = 0, dx = 0, dy = 0;
        TEST_ASSERT(ProjectWorldToPixel(cam, kW, kH, Point3f(1.35f, 0.0f, 0.0f), &wx, &wy) &&
                        ProjectWorldToPixel(cam, kW, kH, Point3f(0.0f, 1.35f, 0.0f), &vx, &vy) &&
                        ProjectWorldToPixel(cam, kW, kH, Point3f(1.90f, 0.0f, 0.0f), &ox, &oy) &&
                        ProjectWorldToPixel(cam, kW, kH, Point3f(0.65f, -0.65f, 0.0f), &dx, &dy),
                    "Gobo target projection out of frame");
        Vec3f pixWide = SamplePixelNeighborhoodRgb(imgUnrolled, kW, kH, wx, wy, 1);
        Vec3f pixTallOut = SamplePixelNeighborhoodRgb(imgUnrolled, kW, kH, vx, vy, 1);
        Vec3f pixWideOut = SamplePixelNeighborhoodRgb(imgUnrolled, kW, kH, ox, oy, 1);
        Vec3f pixDiagUnrolled = SamplePixelNeighborhoodRgb(imgUnrolled, kW, kH, dx, dy, 1);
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
            RenderResourceLinear(resRolledCw, cam, set, kW, kH, 8u, &lumRolledCw);
        std::vector<float> imgRolledOx =
            RenderResourceLinear(resRolledOx, cam, set, kW, kH, 8u, &lumRolledOx);

        int cx = 0, cy = 0;
        TEST_ASSERT(ProjectWorldToPixel(cam, kW, kH, Point3f(0.65f, 0.65f, 0.0f), &cx, &cy),
                    "Gobo clipped diag out of frame");
        Vec3f pixDiagRolled = SamplePixelNeighborhoodRgb(imgRolledCw, kW, kH, dx, dy, 1);
        Vec3f pixDiagClipped = SamplePixelNeighborhoodRgb(imgRolledCw, kW, kH, cx, cy, 1);
        goboRollDiff = ComputeReinhardRmse(imgUnrolled, imgRolledCw);
        goboOxRel = fabsf(lumRolledOx - lumRolledCw) / fmaxf(1e-4f, lumRolledCw);
        float rmseGoboOx = ComputeReinhardRmse(imgRolledCw, imgRolledOx);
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
        std::vector<float> imgOffLow =
            RenderResourceLinear(resOffCw, cam, set, kW, kH, 8u, &lumOffLow);
        std::vector<float> imgOffHigh =
            RenderResourceLinear(resOffCw, cam, set, kW, kH, 512u, &lumOffHigh);

        sc.portals.push_back(
            MakePortalLight(Point3f(-kHWin, 3.0f, -kHWin), Point3f(kHWin, 3.0f, -kHWin),
                            Point3f(kHWin, 3.0f, kHWin), Point3f(-kHWin, 3.0f, kHWin)));
        SceneResource resOnCw, resOnOx;
        resOnCw.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        resOnOx.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        float lumOnLow = 0.0f, lumOnHigh = 0.0f, lumOnOx = 0.0f;
        std::vector<float> imgOnLow =
            RenderResourceLinear(resOnCw, cam, set, kW, kH, 8u, &lumOnLow);
        std::vector<float> imgOnHigh =
            RenderResourceLinear(resOnCw, cam, set, kW, kH, 64u, &lumOnHigh);
        std::vector<float> imgOnOx = RenderResourceLinear(resOnOx, cam, set, kW, kH, 64u, &lumOnOx);

        float varOff = 0.0f, varOn = 0.0f;
        RoiMeanAndVariance(imgOffLow, kW, 18u, 18u, 46u, 46u, nullptr, &varOff);
        RoiMeanAndVariance(imgOnLow, kW, 18u, 18u, 46u, 46u, nullptr, &varOn);
        portalVarRatio = varOff / fmaxf(1e-9f, varOn);
        portalUnbiasedRel = fabsf(lumOnHigh - lumOffHigh) / fmaxf(1e-4f, lumOffHigh);
        portalOxRel = fabsf(lumOnOx - lumOnHigh) / fmaxf(1e-4f, lumOnHigh);
        float rmseOx = ComputeReinhardRmse(imgOnHigh, imgOnOx);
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
        std::vector<float> imgCw = RenderResourceLinear(resSkyCw, cam, set, kW, kH, 16u, &lumCw);
        std::vector<float> imgOx = RenderResourceLinear(resSkyOx, cam, set, kW, kH, 16u, &lumOx);
        RenderSettings setSp = set;
        setSp.enableSpectral = true;
        std::vector<float> imgSp = RenderResourceLinear(resSkyCw, cam, setSp, kW, kH, 16u, &lumSp);
        procSkyOxRel = fabsf(lumOx - lumCw) / fmaxf(1e-4f, lumCw);
        procSkySpecRel = fabsf(lumSp - lumCw) / fmaxf(1e-4f, lumCw);
        TEST_ASSERT(lumCw > 0.2f && procSkyOxRel < 0.03f && procSkySpecRel < 0.04f &&
                        ComputeReinhardRmse(imgCw, imgOx) < 0.03f &&
                        ComputeReinhardRmse(imgCw, imgSp) < 0.04f,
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
        std::vector<float> imgMCw =
            RenderResourceLinear(resMultiCw, camSph, set, kW, kH, 16u, &mCw);
        std::vector<float> imgMOx =
            RenderResourceLinear(resMultiOx, camSph, set, kW, kH, 16u, &mOx);
        std::vector<float> imgMSp =
            RenderResourceLinear(resMultiCw, camSph, setSp, kW, kH, 16u, &mSp);
        Vec3f leftSph(0.0f), rightSph(0.0f);
        RoiMeanAndVariance(imgMCw, kW, 18u, 26u, 28u, 38u, &leftSph, nullptr);
        RoiMeanAndVariance(imgMCw, kW, 36u, 26u, 46u, 38u, &rightSph, nullptr);
        multiInfOxRel = fabsf(mOx - mCw) / fmaxf(1e-4f, mCw);
        multiInfSpecRel = fabsf(mSp - mCw) / fmaxf(1e-4f, mCw);
        TEST_ASSERT(leftSph.x > leftSph.z * 2.5f && rightSph.z > rightSph.x * 2.5f &&
                        multiInfOxRel < 0.03f && multiInfSpecRel < 0.04f &&
                        ComputeReinhardRmse(imgMCw, imgMOx) < 0.03f &&
                        ComputeReinhardRmse(imgMCw, imgMSp) < 0.04f,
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
        std::vector<float> imgCw = RenderResourceLinear(resCw, cam, set, kW, kH, 16u, &lumCw);
        std::vector<float> imgOx = RenderResourceLinear(resOx, cam, set, kW, kH, 16u, &lumOx);
        RenderSettings setSp = set;
        setSp.enableSpectral = true;
        std::vector<float> imgSp = RenderResourceLinear(resCw, cam, setSp, kW, kH, 16u, &lumSp);

        float maxUpperCenter = 0.0f;
        for (uint32_t y = 2u; y < 30u; ++y) {
            for (uint32_t x = 22u; x < 42u; ++x) {
                const size_t idx = (static_cast<size_t>(y) * kW + x) * 3u;
                maxUpperCenter = std::max(
                    maxUpperCenter, Luminance(Vec3f(imgCw[idx], imgCw[idx + 1u], imgCw[idx + 2u])));
            }
        }
        Vec3f cornerSky(0.0f);
        RoiMeanAndVariance(imgCw, kW, 2u, 2u, 12u, 12u, &cornerSky, nullptr);
        sunPeakRatio = maxUpperCenter / fmaxf(1e-4f, Luminance(cornerSky));
        skyOxRel = fabsf(lumOx - lumCw) / fmaxf(1e-4f, lumCw);
        skySpecRel = fabsf(lumSp - lumCw) / fmaxf(1e-4f, lumCw);
        TEST_ASSERT(sunPeakRatio > 15.0f && skyOxRel < 0.04f && skySpecRel < 0.05f &&
                        ComputeReinhardRmse(imgCw, imgOx) < 0.04f &&
                        ComputeReinhardRmse(imgCw, imgSp) < 0.05f,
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
        (void)RenderResourceLinear(resBoost, cam, set, kW, kH, 8u, &lumBoost);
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
        std::vector<float> imgGreen =
            RenderResourceLinear(resBoost, cam, set, kW, kH, 8u, &lumGreen);
        Vec3f greenCorner(0.0f);
        RoiMeanAndVariance(imgGreen, kW, 2u, 2u, 12u, 12u, &greenCorner, nullptr);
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
        std::vector<float> imgApOff =
            RenderResourceLinear(resApOff, camDist, set, kW, kH, 8u, &lumApOff);
        std::vector<float> imgApOnCw =
            RenderResourceLinear(resApOnCw, camDist, set, kW, kH, 8u, &lumApOnCw);
        std::vector<float> imgApOnOx =
            RenderResourceLinear(resApOnOx, camDist, set, kW, kH, 8u, &lumApOnOx);
        aerialDiffRmse = ComputeReinhardRmse(imgApOff, imgApOnCw);
        aerialOxRel = fabsf(lumApOnOx - lumApOnCw) / fmaxf(1e-4f, lumApOnCw);
        TEST_ASSERT(aerialDiffRmse > 0.05f && lumApOnCw > lumApOff && aerialOxRel < 0.03f &&
                        ComputeReinhardRmse(imgApOnCw, imgApOnOx) < 0.03f,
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
        std::vector<float> imgCw = RenderResourceLinear(cwRes, cam, setRgb, kW, kH, 64u);
        std::vector<float> imgOx = RenderResourceLinear(oxRes, cam, setRgb, kW, kH, 64u);
        std::vector<float> imgSp = RenderResourceLinear(cwRes, cam, setSpec, kW, kH, 64u);
        TEST_ASSERT(!imgCw.empty() && !imgOx.empty() && !imgSp.empty(),
                    "Miller chromatic medium render failed");
        Vec3f mCw(0.0f), mOx(0.0f), mSp(0.0f);
        RoiMeanAndVariance(imgCw, kW, 10u, 10u, 22u, 22u, &mCw, nullptr);
        RoiMeanAndVariance(imgOx, kW, 10u, 10u, 22u, 22u, &mOx, nullptr);
        RoiMeanAndVariance(imgSp, kW, 10u, 10u, 22u, 22u, &mSp, nullptr);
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
        std::vector<float> imgCw = RenderResourceLinear(cwRes, cam, set, 16u, 16u, 128u);
        std::vector<float> imgOx = RenderResourceLinear(oxRes, cam, set, 16u, 16u, 128u);
        TEST_ASSERT(!imgCw.empty() && !imgOx.empty(), "Thick heterogeneous cloud render failed");
        Vec3f mCw(0.0f), mOx(0.0f);
        RoiMeanAndVariance(imgCw, 16u, 6u, 6u, 10u, 10u, &mCw, nullptr);
        RoiMeanAndVariance(imgOx, 16u, 6u, 6u, 10u, 10u, &mOx, nullptr);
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
        std::vector<float> imgInf = RenderResourceLinear(infRes, camInf, set, 16u, 16u, 16u);
        TEST_ASSERT(!imgInf.empty(), "Unbounded fog render failed");
        Vec3f mInf(0.0f);
        RoiMeanAndVariance(imgInf, 16u, 6u, 6u, 10u, 10u, &mInf, nullptr);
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
        std::vector<float> imgCw = RenderResourceLinear(cwRes, cam, setRgb, kW, kH, 32u);
        std::vector<float> imgOx = RenderResourceLinear(oxRes, cam, setRgb, kW, kH, 32u);
        std::vector<float> imgSp = RenderResourceLinear(cwRes, cam, setSpec, kW, kH, 32u);
        TEST_ASSERT(!imgCw.empty() && !imgOx.empty() && !imgSp.empty(),
                    "Emissive fire plume render failed");

        // Bottom-center ROI sees the diffuse white floor lit ONLY by emissive-volume NEE + bounce
        Vec3f flCw(0.0f), flOx(0.0f), flSp(0.0f);
        RoiMeanAndVariance(imgCw, kW, 14u, 32u, 34u, 44u, &flCw, nullptr);
        RoiMeanAndVariance(imgOx, kW, 14u, 32u, 34u, 44u, &flOx, nullptr);
        RoiMeanAndVariance(imgSp, kW, 14u, 32u, 34u, 44u, &flSp, nullptr);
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
        std::vector<float> imgEm = RenderResourceLinear(emRes, cam, setRgb, 32u, 32u, 16u);
        Vec3f flEm(0.0f);
        RoiMeanAndVariance(imgEm, 32u, 10u, 22u, 22u, 30u, &flEm, nullptr);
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
        std::vector<float> imgOnMean = RenderResourceLinear(res, cam, setEqOn, kW, kH, 64u);
        std::vector<float> imgOffMean = RenderResourceLinear(res, cam, setEqOff, kW, kH, 64u);
        Vec3f mOn(0.0f), mOff(0.0f);
        RoiMeanAndVariance(imgOnMean, kW, 4u, 4u, kW - 4u, kH - 4u, &mOn, nullptr);
        RoiMeanAndVariance(imgOffMean, kW, 4u, 4u, kW - 4u, kH - 4u, &mOff, nullptr);
        eqUnbiasedRel = fabsf(Luminance(mOn) - Luminance(mOff)) / fmaxf(1e-4f, Luminance(mOff));

        // Compare low-spp pixel-wise MSE against the converged equiangular reference across halo
        std::vector<float> imgOnLow = RenderResourceLinear(res, cam, setEqOn, kW, kH, 2u);
        std::vector<float> imgOffLow = RenderResourceLinear(res, cam, setEqOff, kW, kH, 2u);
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
            std::vector<float> img = RenderResourceLinear(res, cam, set, 24u, 24u, 16u);
            Vec3f mean(0.0f);
            RoiMeanAndVariance(img, 24u, 6u, 6u, 18u, 18u, &mean, nullptr);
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
        std::vector<float> imgG = RenderResourceLinear(resG, camG, setG, 32u, 24u, 24u);
        Vec3f mLeft(0.0f), mRight(0.0f);
        RoiMeanAndVariance(imgG, 32u, 4u, 8u, 12u, 16u, &mLeft, nullptr);
        RoiMeanAndVariance(imgG, 32u, 20u, 8u, 28u, 16u, &mRight, nullptr);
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
        std::vector<float> img1 = RenderResourceLinear(res, cam, set1, kW, kH, 32u);
        std::vector<float> volAov, volScatterAov;
        GpuRenderExtras volExtras{};
        volExtras.volume = &volAov;
        volExtras.volumeScatter = &volScatterAov;
        std::vector<float> img6 =
            RenderResourceLinear(res, cam, set6, kW, kH, 32u, nullptr, &volExtras);
        TEST_ASSERT(!img1.empty() && !img6.empty() && volAov.size() == kW * kH * 3u &&
                        volScatterAov.size() == kW * kH * 3u,
                    "volumeMaxDepth / Volume AOV render failed");

        for (size_t i = 0u; i < volAov.size(); ++i) {
            TEST_ASSERT(isfinite(volAov[i]) && volAov[i] >= 0.0f && isfinite(volScatterAov[i]) &&
                            volScatterAov[i] >= 0.0f,
                        "Volume AOV contained non-finite or negative value");
        }

        Vec3f c1(0.0f), c6(0.0f), vC(0.0f), vsC(0.0f), vBg(0.0f), vsBg(0.0f);
        RoiMeanAndVariance(img1, kW, 18u, 18u, 30u, 30u, &c1, nullptr);
        RoiMeanAndVariance(img6, kW, 18u, 18u, 30u, 30u, &c6, nullptr);
        RoiMeanAndVariance(volAov, kW, 18u, 18u, 30u, 30u, &vC, nullptr);
        RoiMeanAndVariance(volScatterAov, kW, 18u, 18u, 30u, 30u, &vsC, nullptr);
        RoiMeanAndVariance(volAov, kW, 0u, 0u, 5u, 5u, &vBg, nullptr);
        RoiMeanAndVariance(volScatterAov, kW, 0u, 0u, 5u, 5u, &vsBg, nullptr);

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

        std::vector<float> imgAB = RenderResourceLinear(resAB, cam, set, 32u, 32u, 96u);
        std::vector<float> imgBA = RenderResourceLinear(resBA, cam, set, 32u, 32u, 96u);
        Vec3f mAB(0.0f), mBA(0.0f);
        RoiMeanAndVariance(imgAB, 32u, 10u, 10u, 22u, 22u, &mAB, nullptr);
        RoiMeanAndVariance(imgBA, 32u, 10u, 10u, 22u, 22u, &mBA, nullptr);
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

        std::vector<float> imgNoGlass = RenderResourceLinear(resNoGlass, cam, set, 32u, 32u, 16u);
        std::vector<float> imgGlass = RenderResourceLinear(resGlass, cam, set, 32u, 32u, 16u);
        // Right half of sphere should refract bright left wall into dark right region
        Vec3f noGlassR(0.0f), glassR(0.0f);
        RoiMeanAndVariance(imgNoGlass, 32u, 17u, 12u, 22u, 20u, &noGlassR, nullptr);
        RoiMeanAndVariance(imgGlass, 32u, 17u, 12u, 22u, 20u, &glassR, nullptr);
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
        GpuRenderExtras extras{};
        extras.stats = outStats;
        extras.checkFinite = false;
        return RenderResourceLinear(res, cam, set, w, h, spp, nullptr, &extras);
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
                s += static_cast<double>(PixelLuminance(img, w, x, y));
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
        float centerLum = RoiMeanLuminance(img, kW, 26u, 18u, 38u, 30u);
        float cornerLum = RoiMeanLuminance(img, kW, 1u, 1u, 9u, 9u);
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

        float corner = PixelLuminance(img, kW, 1u, 1u) + PixelLuminance(img, kW, kW - 2u, 1u) +
                       PixelLuminance(img, kW, 1u, kH - 2u) +
                       PixelLuminance(img, kW, kW - 2u, kH - 2u);
        float center = PixelLuminance(img, kW, kW / 2u, kH / 2u);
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
                diffZero += fabs(PixelLuminance(imgZero, kW, x, y) -
                                 PixelLuminance(imgZero, kW, x, y + kH / 2u));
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
                    double l = PixelLuminance(imgStereo, kW, x, y);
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
                    double l = PixelLuminance(img, kW, x, y);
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
        float catCorner = RoiMeanLuminance(imgCat, 64u, 0u, 0u, 8u, 8u);
        float catCenter = RoiMeanLuminance(imgCat, 64u, 28u, 28u, 36u, 36u);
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
                    double l = PixelLuminance(img, 64u, x, y);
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

    auto roiStdDev = [](const std::vector<float>& img, uint32_t w, uint32_t x0, uint32_t y0,
                        uint32_t x1, uint32_t y1, float* meanOut) -> float {
        Vec3f meanRgb(0.0f);
        float lumVar = 0.0f;
        RoiMeanAndVariance(img, w, x0, y0, x1, y1, &meanRgb, &lumVar);
        if (meanOut != nullptr) *meanOut = Luminance(meanRgb);
        return std::sqrt(lumVar);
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

        AddTexturedQuad(sc, Point3f(-4.0f, 0.0f, 2.0f), Point3f(0.0f, 0.0f, 2.0f),
                        Point3f(0.0f, 0.0f, -18.0f), Point3f(-4.0f, 0.0f, -18.0f),
                        Vec2f(0.0f, 0.0f), Vec2f(1.0f, 0.0f), Vec2f(1.0f, 5.0f), Vec2f(0.0f, 5.0f),
                        0u);
        AddTexturedQuad(sc, Point3f(0.0f, 0.0f, 2.0f), Point3f(4.0f, 0.0f, 2.0f),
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
        std::vector<float> imgCw = RenderResourceLinear(resCw, cam, set, kW, kH, 16u);
        std::vector<float> imgOx = RenderResourceLinear(resOx, cam, set, kW, kH, 16u);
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

        AddTexturedQuad(sc, Point3f(-4.0f, 0.0f, 18.5f), Point3f(0.0f, 0.0f, 18.5f),
                        Point3f(0.0f, 0.0f, -1.5f), Point3f(-4.0f, 0.0f, -1.5f), Vec2f(0.0f, 5.0f),
                        Vec2f(1.0f, 5.0f), Vec2f(1.0f, 0.0f), Vec2f(0.0f, 0.0f), 0u);
        AddTexturedQuad(sc, Point3f(0.0f, 0.0f, 18.5f), Point3f(4.0f, 0.0f, 18.5f),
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
        std::vector<float> imgCw = RenderResourceLinear(resCw, cam, set, kW, kH, 16u);
        std::vector<float> imgOx = RenderResourceLinear(resOx, cam, set, kW, kH, 16u);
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

        AddTexturedQuad(sc, Point3f(-2.0f, -2.0f, 0.0f), Point3f(2.0f, -2.0f, 0.0f),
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

        std::vector<float> imgCw = RenderResourceLinear(resCw, cam, set, 64u, 64u, 1u);
        std::vector<float> imgOx = RenderResourceLinear(resOx, cam, set, 64u, 64u, 1u);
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

        AddTexturedQuad(sc, Point3f(-4.0f, -2.0f, -4.0f), Point3f(4.0f, -2.0f, -4.0f),
                        Point3f(4.0f, 4.0f, -4.0f), Point3f(-4.0f, 4.0f, -4.0f), Vec2f(0.0f, 0.0f),
                        Vec2f(2.0f, 0.0f), Vec2f(2.0f, 2.0f), Vec2f(0.0f, 2.0f), 0u);
        AddTexturedQuad(sc, Point3f(4.0f, -2.0f, 4.0f), Point3f(-4.0f, -2.0f, 4.0f),
                        Point3f(-4.0f, 4.0f, 4.0f), Point3f(4.0f, 4.0f, 4.0f), Vec2f(0.0f, 0.0f),
                        Vec2f(2.0f, 0.0f), Vec2f(2.0f, 2.0f), Vec2f(0.0f, 2.0f), 0u);
        AddTexturedQuad(sc, Point3f(-4.0f, -2.0f, 4.0f), Point3f(-4.0f, -2.0f, -4.0f),
                        Point3f(-4.0f, 4.0f, -4.0f), Point3f(-4.0f, 4.0f, 4.0f), Vec2f(0.0f, 0.0f),
                        Vec2f(2.0f, 0.0f), Vec2f(2.0f, 2.0f), Vec2f(0.0f, 2.0f), 0u);
        AddTexturedQuad(sc, Point3f(4.0f, -2.0f, -4.0f), Point3f(4.0f, -2.0f, 4.0f),
                        Point3f(4.0f, 4.0f, 4.0f), Point3f(4.0f, 4.0f, -4.0f), Vec2f(0.0f, 0.0f),
                        Vec2f(2.0f, 0.0f), Vec2f(2.0f, 2.0f), Vec2f(0.0f, 2.0f), 0u);
        AddTexturedQuad(sc, Point3f(-4.0f, -2.0f, 4.0f), Point3f(4.0f, -2.0f, 4.0f),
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

        std::vector<float> realCw = RenderResourceLinear(resCw, camReal, set, 64u, 64u, 16u);
        std::vector<float> realOx = RenderResourceLinear(resOx, camReal, set, 64u, 64u, 16u);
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

        std::vector<float> envCw = RenderResourceLinear(resCw, camEnv, set, 64u, 32u, 16u);
        std::vector<float> envOx = RenderResourceLinear(resOx, camEnv, set, 64u, 32u, 16u);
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

bool TestP41CropBounceRegVisGpuOracle() {
    using namespace pbrt;

    const bool hasOptix = OptixBackend::IsAvailable();

    float cropInsideRmse = 0.0f;
    {
        SceneData sc = CreateBuiltinScene(BuiltinSceneId::kCornell);
        SceneResource res;
        res.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);

        const uint32_t w = 64u, h = 64u, spp = 16u;
        RenderSettings fullSet;
        fullSet.maxDepth = 4;
        fullSet.targetSpp = spp;
        std::vector<float> fullImg =
            RenderResourceLinear(res, sc.ActiveCamera(), fullSet, w, h, spp);
        TEST_ASSERT(!fullImg.empty(), "Crop full-frame render had non-finite pixels");

        RenderSettings cropSet = fullSet;
        cropSet.cropWindow = RenderCropWindow{0.25f, 0.75f, 0.25f, 0.75f};
        std::vector<uint32_t> cropSamples;
        GpuRenderExtras cropExtras{};
        cropExtras.pixelSamples = &cropSamples;
        std::vector<float> cropImg =
            RenderResourceLinear(res, sc.ActiveCamera(), cropSet, w, h, spp, nullptr, &cropExtras);
        TEST_ASSERT(!cropImg.empty() && cropSamples.size() == w * h,
                    "Crop window render failed or sample count buffer mismatch");

        double sqInside = 0.0;
        size_t insideCh = 0u;
        for (uint32_t y = 0u; y < h; ++y) {
            for (uint32_t x = 0u; x < w; ++x) {
                uint32_t pix = y * w + x;
                bool inside = (x >= 16u && x < 48u && y >= 16u && y < 48u);
                size_t b = static_cast<size_t>(pix) * 3u;
                if (inside) {
                    TEST_ASSERT(cropSamples[pix] == spp,
                                "Inside-crop pixelSamples did not equal spp");
                    for (size_t c = 0; c < 3u; ++c) {
                        double d = static_cast<double>(cropImg[b + c]) -
                                   static_cast<double>(fullImg[b + c]);
                        sqInside += d * d;
                        ++insideCh;
                    }
                } else {
                    TEST_ASSERT(cropSamples[pix] == 0u, "Outside-crop pixelSamples must be 0");
                    TEST_ASSERT(cropImg[b] == 0.0f && cropImg[b + 1] == 0.0f &&
                                    cropImg[b + 2] == 0.0f,
                                "Outside-crop pixel RGB must be exact 0.0");
                }
            }
        }
        cropInsideRmse = static_cast<float>(std::sqrt(sqInside / static_cast<double>(insideCh)));
        float cropCenterLum = RoiMeanLuminance(cropImg, w, 16u, 16u, 48u, 48u);
        TEST_ASSERT(cropCenterLum > 0.05f && cropInsideRmse < 1e-4f,
                    "Crop window inside-region luminance or full-frame match failed");

        SceneData flatSc;
        flatSc.AddMaterial(MakeMatteMaterial(Vec3f(0.5f, 0.5f, 0.5f)));
        HostEnvMap flatEnv;
        flatEnv.width = 8u;
        flatEnv.height = 4u;
        flatEnv.rgbaFloat.assign(8u * 4u * 4u, 0.8f);
        flatSc.SetPrimaryEnvMap(std::move(flatEnv));
        SceneResource flatRes;
        flatRes.Build(flatSc, 0u, "", RayTraceBackend::kCWBVH8);

        RenderSettings adaptCropSet = cropSet;
        adaptCropSet.maxDepth = 1;
        adaptCropSet.targetSpp = 64u;
        adaptCropSet.adaptiveThreshold = 0.05f;
        adaptCropSet.adaptiveMinSpp = 4u;
        WavefrontIntegrator adaptInteg;
        adaptInteg.Initialize(w, h);
        SampleStats adaptSt =
            adaptInteg.RenderSamples(flatRes, flatSc.ActiveCamera(), adaptCropSet, 64u);
        TEST_ASSERT(adaptSt.totalPixels == 32u * 32u,
                    "Adaptive crop RenderSamples must report crop pixel count in totalPixels");
        TEST_ASSERT(adaptSt.allConverged && adaptSt.convergedPixels == 32u * 32u &&
                        adaptSt.completedSamples < 64u,
                    "Adaptive crop RenderSamples must converge and early-exit before max spp");
    }

    float diffD0Mean = 0.0f;
    float diffD4Mean = 0.0f;
    float transT0Mean = 0.0f;
    float transT6Mean = 0.0f;
    {
        SceneData sc = CreateBuiltinScene(BuiltinSceneId::kCornell);
        SceneResource res;
        res.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);

        const uint32_t w = 64u, h = 64u, spp = 32u;
        RenderSettings setD0;
        setD0.maxDepth = 5;
        setD0.maxDiffuseDepth = 0;
        setD0.targetSpp = spp;
        std::vector<float> imgD0 = RenderResourceLinear(res, sc.ActiveCamera(), setD0, w, h, spp);

        RenderSettings setD4 = setD0;
        setD4.maxDiffuseDepth = 4;
        std::vector<float> imgD4 = RenderResourceLinear(res, sc.ActiveCamera(), setD4, w, h, spp);
        TEST_ASSERT(!imgD0.empty() && !imgD4.empty(), "maxDiffuseDepth render non-finite");

        diffD0Mean = RoiMeanLuminance(imgD0, w, 8u, 16u, 56u, 56u);
        diffD4Mean = RoiMeanLuminance(imgD4, w, 8u, 16u, 56u, 56u);
        TEST_ASSERT(diffD0Mean > 0.05f && diffD4Mean > diffD0Mean * 1.25f,
                    "maxDiffuseDepth=0 must keep direct light while dropping indirect color bleed");

        SceneData scGlass;
        scGlass.materials.push_back(MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.0f));
        scGlass.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        GpuSpherePrim sph{};
        sph.center = Point3f(0.0f, 0.0f, 0.0f);
        sph.radius = 0.7f;
        sph.matId = 0u;
        scGlass.spherePrims.push_back(sph);

        AddQuadWithObjectId(scGlass, Point3f(-4.0f, -4.0f, -3.0f), Point3f(4.0f, -4.0f, -3.0f),
                            Point3f(4.0f, 4.0f, -3.0f), Point3f(-4.0f, 4.0f, -3.0f), 1u, 2u, 0);
        scGlass.mesh.shading[1].lightId = 1;
        for (uint32_t ti = 0u; ti < 2u; ++ti) {
            const TriGeom& tg = scGlass.mesh.geom[ti];
            GpuAreaLight al{};
            al.v0 = tg.v0;
            al.v1 = tg.v1;
            al.v2 = tg.v2;
            Vec3f cr = Cross(tg.v1 - tg.v0, tg.v2 - tg.v0);
            al.area = 0.5f * Length(cr);
            al.normal = Normal3f(Normalize(cr));
            al.radiance = Vec3f(4.0f, 4.0f, 4.0f);
            scGlass.areaLights.push_back(al);
        }
        CameraParams camG;
        camG.position = Point3f(0.0f, 0.0f, 2.5f);
        camG.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        camG.up = Vec3f(0.0f, 1.0f, 0.0f);
        camG.vfovDeg = 45.0f;

        SceneResource resG;
        resG.Build(scGlass, 0u, "", RayTraceBackend::kCWBVH8);

        RenderSettings setT0;
        setT0.maxDepth = 6;
        setT0.maxTransmissionDepth = 0;
        setT0.targetSpp = 16u;
        std::vector<float> imgT0 = RenderResourceLinear(resG, camG, setT0, 64u, 64u, 16u);

        RenderSettings setT6 = setT0;
        setT6.maxTransmissionDepth = 6;
        std::vector<float> imgT6 = RenderResourceLinear(resG, camG, setT6, 64u, 64u, 16u);
        TEST_ASSERT(!imgT0.empty() && !imgT6.empty(), "maxTransmissionDepth render non-finite");

        transT0Mean = RoiMeanLuminance(imgT0, 64u, 22u, 22u, 42u, 42u);
        transT6Mean = RoiMeanLuminance(imgT6, 64u, 22u, 22u, 42u, 42u);
        TEST_ASSERT(transT6Mean > 0.8f && transT0Mean < transT6Mean * 0.2f,
                    "maxTransmissionDepth=0 must block glass transmission");
    }

    float primMirrorDiff = 0.0f;
    float floorRegLum = 0.0f;
    float floorUnregLum = 0.0f;
    {
        SceneData scReg;
        scReg.materials.push_back(MakeMatteMaterial(Vec3f(0.85f, 0.85f, 0.85f)));
        scReg.materials.push_back(MakeMirrorMaterial(Vec3f(0.98f, 0.98f, 0.98f)));
        scReg.materials.push_back(MakeMatteMaterial(Vec3f(0.0f, 0.0f, 0.0f)));
        scReg.materials.push_back(MakeMatteMaterial(Vec3f(0.85f, 0.25f, 0.25f)));

        AddQuadWithObjectId(scReg, Point3f(0.0f, -1.0f, -2.5f), Point3f(0.0f, -1.0f, 4.5f),
                            Point3f(0.0f, 3.0f, 4.5f), Point3f(0.0f, 3.0f, -2.5f), 2u, 6u);

        AddQuadWithObjectId(scReg, Point3f(0.0f, 0.0f, 2.0f), Point3f(1.8f, 0.0f, 2.0f),
                            Point3f(1.8f, 0.0f, -2.0f), Point3f(0.0f, 0.0f, -2.0f), 0u, 1u);
        AddQuadWithObjectId(scReg, Point3f(0.0f, 1.5f, -2.0f), Point3f(3.0f, 1.5f, -2.0f),
                            Point3f(3.0f, 1.5f, 2.0f), Point3f(0.0f, 1.5f, 2.0f), 1u, 2u);
        AddQuadWithObjectId(scReg, Point3f(1.8f, 0.0f, -2.0f), Point3f(1.8f, 0.0f, 2.0f),
                            Point3f(1.8f, 1.0f, 2.0f), Point3f(1.8f, 1.0f, -2.0f), 2u, 3u);

        AddQuadWithObjectId(scReg, Point3f(-3.0f, 0.0f, -1.5f), Point3f(-0.2f, 0.0f, -1.5f),
                            Point3f(-0.2f, 2.5f, -1.5f), Point3f(-3.0f, 2.5f, -1.5f), 1u, 4u);
        AddQuadWithObjectId(scReg, Point3f(-3.5f, -1.0f, 4.0f), Point3f(-0.05f, -1.0f, 4.0f),
                            Point3f(-0.05f, 3.0f, 4.0f), Point3f(-3.5f, 3.0f, 4.0f), 3u, 5u);

        GpuPunctualLight ptRight{};
        ptRight.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        ptRight.position = Point3f(2.4f, 0.6f, 0.0f);
        ptRight.colorIntensity = Vec3f(120.0f, 120.0f, 120.0f);
        scReg.punctualLights.push_back(ptRight);

        GpuPunctualLight ptLeft{};
        ptLeft.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        ptLeft.position = Point3f(-1.6f, 1.2f, 2.0f);
        ptLeft.colorIntensity = Vec3f(60.0f, 60.0f, 60.0f);
        scReg.punctualLights.push_back(ptLeft);

        CameraParams camR;
        camR.position = Point3f(0.0f, 0.55f, 2.6f);
        camR.lookAt = Point3f(0.0f, 0.45f, -1.0f);
        camR.up = Vec3f(0.0f, 1.0f, 0.0f);
        camR.vfovDeg = 55.0f;

        SceneResource resReg;
        resReg.Build(scReg, 0u, "", RayTraceBackend::kCWBVH8);

        RenderSettings setUnreg;
        setUnreg.maxDepth = 5;
        setUnreg.targetSpp = 48u;
        setUnreg.enablePathRegularization = false;
        std::vector<float> imgUnreg = RenderResourceLinear(resReg, camR, setUnreg, 64u, 64u, 48u);

        RenderSettings setReg = setUnreg;
        setReg.enablePathRegularization = true;
        std::vector<float> imgReg = RenderResourceLinear(resReg, camR, setReg, 64u, 64u, 48u);
        TEST_ASSERT(!imgUnreg.empty() && !imgReg.empty(), "Path regularization render non-finite");

        float primMirUnreg = RoiMeanLuminance(imgUnreg, 64u, 8u, 16u, 26u, 44u);
        float primMirReg = RoiMeanLuminance(imgReg, 64u, 8u, 16u, 26u, 44u);
        primMirrorDiff = fabsf(primMirReg - primMirUnreg);
        TEST_ASSERT(primMirUnreg > 0.05f && primMirrorDiff < primMirUnreg * 0.1f + 0.02f,
                    "Path regularization must preserve primary mirror sharpness");

        floorUnregLum = RoiMeanLuminance(imgUnreg, 64u, 36u, 44u, 52u, 58u);
        floorRegLum = RoiMeanLuminance(imgReg, 64u, 36u, 44u, 52u, 58u);
        TEST_ASSERT(
            floorUnregLum < 0.01f && floorRegLum > 0.5f,
            "Path regularization must recover diffuse->mirror->point-light indirect energy");
    }

    float objVisRmseA = 0.0f;
    float objVisRmseB = 0.0f;
    float envVisRmse = 0.0f;
    float areaVisRmse = 0.0f;
    {
        auto buildObjVisScene = [&](uint8_t blockerMask) -> SceneData {
            SceneData sc;
            sc.materials.push_back(MakeMatteMaterial(Vec3f(0.8f, 0.8f, 0.8f)));
            sc.materials.push_back(MakeMatteMaterial(Vec3f(0.9f, 0.1f, 0.1f)));
            AddQuadWithObjectId(sc, Point3f(-3.0f, 0.0f, 3.0f), Point3f(3.0f, 0.0f, 3.0f),
                                Point3f(3.0f, 0.0f, -3.0f), Point3f(-3.0f, 0.0f, -3.0f), 0u, 1u);
            AddQuadWithObjectId(sc, Point3f(-0.7f, 1.0f, 0.7f), Point3f(0.7f, 1.0f, 0.7f),
                                Point3f(0.7f, 1.0f, -0.7f), Point3f(-0.7f, 1.0f, -0.7f), 1u, 2u);
            GpuPunctualLight pt{};
            pt.type = static_cast<uint32_t>(PunctualLightType::kPoint);
            pt.position = Point3f(0.0f, 3.0f, 0.0f);
            pt.colorIntensity = Vec3f(45.0f, 45.0f, 45.0f);
            sc.punctualLights.push_back(pt);
            sc.SetObjectVisibilityMask(2u, blockerMask);
            return sc;
        };

        CameraParams camObj;
        camObj.position = Point3f(0.0f, 2.2f, 2.8f);
        camObj.lookAt = Point3f(0.0f, 0.35f, 0.0f);
        camObj.up = Vec3f(0.0f, 1.0f, 0.0f);
        camObj.vfovDeg = 50.0f;

        RenderSettings visSet;
        visSet.maxDepth = 3;
        visSet.targetSpp = 24u;

        SceneData scA = buildObjVisScene(static_cast<uint8_t>(kVisAll & ~kVisCamera));
        SceneResource resACw;
        resACw.Build(scA, 0u, "", RayTraceBackend::kCWBVH8);
        std::vector<float> imgACw = RenderResourceLinear(resACw, camObj, visSet, 64u, 64u, 24u);
        TEST_ASSERT(!imgACw.empty(), "Object vis Case A render non-finite");
        float shadowLumA = RoiMeanLuminance(imgACw, 64u, 26u, 36u, 38u, 46u);
        float litFloorLumA = RoiMeanLuminance(imgACw, 64u, 4u, 48u, 16u, 58u);
        size_t blkPix = (24u * 64u + 32u) * 3u;
        TEST_ASSERT(litFloorLumA > 0.2f && shadowLumA < litFloorLumA * 0.25f &&
                        fabsf(imgACw[blkPix] - imgACw[blkPix + 2u]) < 0.1f,
                    "Camera-hidden object must be invisible to camera while still casting shadow");
        if (hasOptix) {
            SceneResource resAOx;
            resAOx.Build(scA, 0u, "", RayTraceBackend::kOptiX);
            std::vector<float> imgAOx = RenderResourceLinear(resAOx, camObj, visSet, 64u, 64u, 24u);
            objVisRmseA = ComputeImageRmse(imgACw, imgAOx);
            TEST_ASSERT(objVisRmseA < 0.01f, "CWBVH8 vs OptiX object-vis Case A RMSE >= 0.01");
        }

        SceneData scB = buildObjVisScene(static_cast<uint8_t>(kVisAll & ~kVisShadow));
        SceneResource resBCw;
        resBCw.Build(scB, 0u, "", RayTraceBackend::kCWBVH8);
        std::vector<float> imgBCw = RenderResourceLinear(resBCw, camObj, visSet, 64u, 64u, 24u);
        TEST_ASSERT(!imgBCw.empty(), "Object vis Case B render non-finite");
        float shadowLumB = RoiMeanLuminance(imgBCw, 64u, 26u, 36u, 38u, 46u);
        float litFloorLumB = RoiMeanLuminance(imgBCw, 64u, 4u, 48u, 16u, 58u);
        TEST_ASSERT(imgBCw[blkPix] > imgBCw[blkPix + 2u] * 3.0f && shadowLumB > litFloorLumB * 0.7f,
                    "Shadow-disabled object must remain camera-visible while casting no shadow");
        if (hasOptix) {
            SceneResource resBOx;
            resBOx.Build(scB, 0u, "", RayTraceBackend::kOptiX);
            std::vector<float> imgBOx = RenderResourceLinear(resBOx, camObj, visSet, 64u, 64u, 24u);
            objVisRmseB = ComputeImageRmse(imgBCw, imgBOx);
            TEST_ASSERT(objVisRmseB < 0.01f, "CWBVH8 vs OptiX object-vis Case B RMSE >= 0.01");
        }

        SceneData scEnv;
        scEnv.materials.push_back(MakeMatteMaterial(Vec3f(0.8f, 0.8f, 0.8f)));
        GpuSpherePrim sph{};
        sph.center = Point3f(0.0f, 0.0f, 0.0f);
        sph.radius = 0.8f;
        sph.matId = 0u;
        scEnv.spherePrims.push_back(sph);
        HostInfiniteLight inf{};
        inf.envMap.width = 4u;
        inf.envMap.height = 2u;
        inf.envMap.rgbaFloat.assign(4u * 2u * 4u, 2.0f);
        scEnv.infiniteLights.push_back(inf);
        scEnv.SetInfiniteLightVisibilityMask(0u, static_cast<uint8_t>(kVisAll & ~kVisCamera));

        CameraParams camEnv;
        camEnv.position = Point3f(0.0f, 0.0f, 3.0f);
        camEnv.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        camEnv.up = Vec3f(0.0f, 1.0f, 0.0f);
        camEnv.vfovDeg = 45.0f;

        SceneResource resEnvCw;
        resEnvCw.Build(scEnv, 0u, "", RayTraceBackend::kCWBVH8);
        std::vector<float> imgEnvCw = RenderResourceLinear(resEnvCw, camEnv, visSet, 64u, 64u, 24u);
        TEST_ASSERT(!imgEnvCw.empty(), "Env light vis render non-finite");
        float bgCornerLum = RoiMeanLuminance(imgEnvCw, 64u, 0u, 0u, 10u, 10u);
        float sphereCenterLum = RoiMeanLuminance(imgEnvCw, 64u, 24u, 24u, 40u, 40u);
        TEST_ASSERT(bgCornerLum < 1e-5f && sphereCenterLum > 0.5f,
                    "Camera-hidden env light must leave black background while lighting sphere");
        if (hasOptix) {
            SceneResource resEnvOx;
            resEnvOx.Build(scEnv, 0u, "", RayTraceBackend::kOptiX);
            std::vector<float> imgEnvOx =
                RenderResourceLinear(resEnvOx, camEnv, visSet, 64u, 64u, 24u);
            envVisRmse = ComputeImageRmse(imgEnvCw, imgEnvOx);
            TEST_ASSERT(envVisRmse < 0.01f, "CWBVH8 vs OptiX env-vis RMSE >= 0.01");
        }

        SceneData scArea;
        scArea.materials.push_back(MakeMatteMaterial(Vec3f(0.8f, 0.8f, 0.8f)));
        scArea.materials.push_back(MakeMatteMaterial(Vec3f(0.0f, 0.0f, 0.0f)));
        AddQuadWithObjectId(scArea, Point3f(-3.0f, 0.0f, 3.0f), Point3f(3.0f, 0.0f, 3.0f),
                            Point3f(3.0f, 0.0f, -3.0f), Point3f(-3.0f, 0.0f, -3.0f), 0u, 1u);
        AddQuadWithObjectId(scArea, Point3f(-1.2f, 1.0f, -1.5f), Point3f(1.2f, 1.0f, -1.5f),
                            Point3f(1.2f, 2.4f, -1.5f), Point3f(-1.2f, 2.4f, -1.5f), 1u, 2u, 0);
        scArea.mesh.shading[3].lightId = 1;
        for (uint32_t ti = 2u; ti < 4u; ++ti) {
            const TriGeom& tg = scArea.mesh.geom[ti];
            GpuAreaLight al{};
            al.v0 = tg.v0;
            al.v1 = tg.v1;
            al.v2 = tg.v2;
            Vec3f cr = Cross(tg.v1 - tg.v0, tg.v2 - tg.v0);
            al.area = 0.5f * Length(cr);
            al.normal = Normal3f(Normalize(cr));
            al.radiance = Vec3f(5.0f, 5.0f, 5.0f);
            scArea.areaLights.push_back(al);
        }
        scArea.SetAreaLightVisibilityMask(0u, static_cast<uint8_t>(kVisAll & ~kVisDiffuse));
        scArea.SetAreaLightVisibilityMask(1u, static_cast<uint8_t>(kVisAll & ~kVisDiffuse));

        CameraParams camArea;
        camArea.position = Point3f(0.0f, 1.2f, 2.5f);
        camArea.lookAt = Point3f(0.0f, 0.9f, -1.5f);
        camArea.up = Vec3f(0.0f, 1.0f, 0.0f);
        camArea.vfovDeg = 55.0f;

        SceneResource resAreaCw;
        resAreaCw.Build(scArea, 0u, "", RayTraceBackend::kCWBVH8);
        std::vector<float> imgAreaCw =
            RenderResourceLinear(resAreaCw, camArea, visSet, 64u, 64u, 24u);
        TEST_ASSERT(!imgAreaCw.empty(), "Area light vis render non-finite");
        float emitterRoiLum = RoiMeanLuminance(imgAreaCw, 64u, 24u, 8u, 40u, 24u);
        float floorRoiLum = RoiMeanLuminance(imgAreaCw, 64u, 20u, 46u, 44u, 60u);
        TEST_ASSERT(emitterRoiLum > 2.0f && floorRoiLum < 1e-4f,
                    "Diffuse-hidden area light must remain camera-visible while dark on floor");
        if (hasOptix) {
            SceneResource resAreaOx;
            resAreaOx.Build(scArea, 0u, "", RayTraceBackend::kOptiX);
            std::vector<float> imgAreaOx =
                RenderResourceLinear(resAreaOx, camArea, visSet, 64u, 64u, 24u);
            areaVisRmse = ComputeImageRmse(imgAreaCw, imgAreaOx);
            TEST_ASSERT(areaVisRmse < 0.01f, "CWBVH8 vs OptiX area-vis RMSE >= 0.01");
        }
    }

    std::printf("[PASS] TestP41CropBounceRegVisGpuOracle (cropRmse=%.5f diff=%.3f/%.3f "
                "trans=%.3f/%.3f reg=(primDiff=%.4f flr=%.4f/%.4f) oxRmse=(%.5f,%.5f,%.5f,%.5f))\n",
                cropInsideRmse, diffD0Mean, diffD4Mean, transT0Mean, transT6Mean, primMirrorDiff,
                floorUnregLum, floorRegLum, objVisRmseA, objVisRmseB, envVisRmse, areaVisRmse);
    return true;
}

bool TestP41HoldoutCatcherLinkingGpuOracle() {
    struct PassRenderResult {
        std::vector<float> rgb;
        std::vector<float> alpha;
        std::vector<float> shadowCatcher;
        bool valid = false;
    };
    auto renderPasses = [&](const SceneResource& res, const CameraParams& cam,
                            const RenderSettings& settings, uint32_t w, uint32_t h, uint32_t spp,
                            const std::string& exrOutPath = "") -> PassRenderResult {
        PassRenderResult out{};
        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        integ.ResetFilm();
        integ.RenderSamples(res, cam, settings, spp);
        integ.ResolveAOVs();

        const size_t pixels = static_cast<size_t>(w) * h;
        out.rgb.resize(pixels * 3u);
        integ.Film().linearColor.Download(out.rgb.data(), out.rgb.size());
        for (float v : out.rgb) {
            if (!std::isfinite(v)) return out;
        }
        if (integ.Film().passBuffers.HasAlpha()) {
            out.alpha.resize(pixels);
            integ.Film().passBuffers.linearAlpha.Download(out.alpha.data(), pixels);
            for (float v : out.alpha) {
                if (!std::isfinite(v)) return out;
            }
        }
        if (integ.Film().passBuffers.HasShadowCatcher()) {
            out.shadowCatcher.resize(pixels * 3u);
            integ.Film().passBuffers.linearShadowCatcher.Download(out.shadowCatcher.data(),
                                                                  pixels * 3u);
            for (float v : out.shadowCatcher) {
                if (!std::isfinite(v)) return out;
            }
        }
        if (!exrOutPath.empty()) {
            ExrWriteOptions exrOpts;
            exrOpts.multilayer = true;
            if (!ExportFilmExr(exrOutPath, integ, w, h, settings, false, exrOpts)) {
                return out;
            }
        }
        out.valid = true;
        return out;
    };

    auto roiMaxRgb = [](const std::vector<float>& img, uint32_t w, uint32_t x0, uint32_t y0,
                        uint32_t x1, uint32_t y1) -> float {
        float m = 0.0f;
        for (uint32_t y = y0; y < y1; ++y) {
            for (uint32_t x = x0; x < x1; ++x) {
                size_t p = (static_cast<size_t>(y) * w + x) * 3u;
                m = std::max(m, std::max(img[p + 0u], std::max(img[p + 1u], img[p + 2u])));
            }
        }
        return m;
    };
    auto roiScalarStats = [](const std::vector<float>& buf, uint32_t w, uint32_t x0, uint32_t y0,
                             uint32_t x1, uint32_t y1, float* outMin, float* outMax) -> float {
        double s = 0.0;
        float mn = 1e30f;
        float mx = -1e30f;
        size_t n = 0;
        for (uint32_t y = y0; y < y1; ++y) {
            for (uint32_t x = x0; x < x1; ++x) {
                float v = buf[static_cast<size_t>(y) * w + x];
                s += v;
                mn = std::min(mn, v);
                mx = std::max(mx, v);
                ++n;
            }
        }
        if (outMin != nullptr) *outMin = mn;
        if (outMax != nullptr) *outMax = mx;
        return (n > 0) ? static_cast<float>(s / static_cast<double>(n)) : 0.0f;
    };

    const bool hasOptix = OptixBackend::IsAvailable();
    const uint32_t w = 64u, h = 64u;

    float holdoutBeautyRmse = 0.0f;
    float holdoutAlphaRmse = 0.0f;
    {
        SceneData sc;
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.8f, 0.8f, 0.8f)));
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.85f, 0.15f, 0.15f)));
        GpuMaterial holdMat = MakeMatteMaterial(Vec3f(0.8f, 0.8f, 0.8f));
        holdMat.flags |= kMatFlagHoldout;
        sc.materials.push_back(holdMat);

        AddQuadWithObjectId(sc, Point3f(-3.5f, 0.0f, 3.5f), Point3f(3.5f, 0.0f, 3.5f),
                            Point3f(3.5f, 0.0f, -3.5f), Point3f(-3.5f, 0.0f, -3.5f), 0u, 1u);
        AddQuadWithObjectId(sc, Point3f(-3.5f, 0.0f, -2.2f), Point3f(3.5f, 0.0f, -2.2f),
                            Point3f(3.5f, 3.8f, -2.2f), Point3f(-3.5f, 3.8f, -2.2f), 1u, 2u);
        AddSphereWithObjectId(sc, Point3f(0.0f, 1.05f, 0.0f), 0.55f, 2u, 3u);

        GpuPunctualLight pt{};
        pt.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        pt.position = Point3f(0.0f, 3.2f, 0.3f);
        pt.colorIntensity = Vec3f(55.0f, 55.0f, 55.0f);
        sc.punctualLights.push_back(pt);

        CameraParams cam;
        cam.position = Point3f(0.0f, 1.35f, 3.2f);
        cam.lookAt = Point3f(0.0f, 0.75f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 50.0f;

        RenderSettings settings;
        settings.maxDepth = 3;
        settings.targetSpp = 24u;

        SceneResource resCw;
        resCw.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        PassRenderResult cw = renderPasses(resCw, cam, settings, w, h, 24u);
        TEST_ASSERT(cw.valid && !cw.alpha.empty(), "Holdout CWBVH8 render or alpha missing");

        float holdMaxRgb = roiMaxRgb(cw.rgb, w, 28u, 22u, 36u, 30u);
        float holdMinA = 0.0f, holdMaxA = 0.0f;
        roiScalarStats(cw.alpha, w, 28u, 22u, 36u, 30u, &holdMinA, &holdMaxA);
        TEST_ASSERT(holdMaxRgb < 1e-6f && holdMaxA < 1e-6f,
                    "Holdout sphere pixels must have exact (0,0,0) beauty and alpha == 0");

        Vec3f wallRgb = RoiMeanRgb(cw.rgb, w, 6u, 18u, 16u, 28u);
        float wallMinA = 0.0f, wallMaxA = 0.0f;
        roiScalarStats(cw.alpha, w, 6u, 18u, 16u, 28u, &wallMinA, &wallMaxA);
        TEST_ASSERT(wallRgb.x > 0.12f && wallRgb.x > wallRgb.z * 3.0f && wallMinA > 0.99f,
                    "Lit red wall behind holdout must have red beauty and alpha == 1");

        float shFloorLum = Luminance(RoiMeanRgb(cw.rgb, w, 27u, 45u, 37u, 52u));
        float litFloorLum = Luminance(RoiMeanRgb(cw.rgb, w, 4u, 46u, 14u, 56u));
        float flrMinA = 0.0f, flrMaxA = 0.0f;
        roiScalarStats(cw.alpha, w, 27u, 45u, 37u, 52u, &flrMinA, &flrMaxA);
        TEST_ASSERT(litFloorLum > 0.15f && shFloorLum < litFloorLum * 0.25f && flrMinA > 0.99f,
                    "Holdout sphere must still cast a real shadow onto the diffuse floor");

        if (hasOptix) {
            SceneResource resOx;
            resOx.Build(sc, 0u, "", RayTraceBackend::kOptiX);
            PassRenderResult ox = renderPasses(resOx, cam, settings, w, h, 24u);
            TEST_ASSERT(ox.valid && !ox.alpha.empty(), "Holdout OptiX render failed");
            holdoutBeautyRmse = ComputeImageRmse(cw.rgb, ox.rgb);
            holdoutAlphaRmse = ComputeImageRmse(cw.alpha, ox.alpha);
            TEST_ASSERT(holdoutBeautyRmse < 0.01f && holdoutAlphaRmse < 0.01f,
                        "Holdout CWBVH8 vs OptiX parity RMSE >= 0.01");
        }
    }

    float scBeautyRmse = 0.0f;
    float scPassRmse = 0.0f;
    {
        SceneData sc;
        GpuMaterial scMat = MakeMatteMaterial(Vec3f(0.5f, 0.5f, 0.5f));
        scMat.flags |= kMatFlagShadowCatcher;
        sc.materials.push_back(scMat);
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.85f, 0.2f, 0.2f)));

        AddQuadWithObjectId(sc, Point3f(-4.0f, 0.0f, 4.0f), Point3f(4.0f, 0.0f, 4.0f),
                            Point3f(4.0f, 0.0f, -4.0f), Point3f(-4.0f, 0.0f, -4.0f), 0u, 1u);
        AddSphereWithObjectId(sc, Point3f(0.0f, 1.1f, 0.0f), 0.55f, 1u, 2u);

        HostInfiniteLight env{};
        env.envMap.width = 4u;
        env.envMap.height = 2u;
        env.envMap.rgbaFloat.resize(4u * 2u * 4u);
        for (size_t p = 0; p < 8u; ++p) {
            env.envMap.rgbaFloat[p * 4u + 0u] = 0.4f;
            env.envMap.rgbaFloat[p * 4u + 1u] = 0.6f;
            env.envMap.rgbaFloat[p * 4u + 2u] = 0.9f;
            env.envMap.rgbaFloat[p * 4u + 3u] = 1.0f;
        }
        sc.infiniteLights.push_back(env);

        GpuPunctualLight pt{};
        pt.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        pt.position = Point3f(0.0f, 3.5f, 0.3f);
        pt.colorIntensity = Vec3f(120.0f, 120.0f, 120.0f);
        sc.punctualLights.push_back(pt);

        CameraParams cam;
        cam.position = Point3f(0.0f, 1.4f, 3.3f);
        cam.lookAt = Point3f(0.0f, 0.6f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 50.0f;

        RenderSettings settings;
        settings.maxDepth = 3;
        settings.targetSpp = 48u;

        const std::filesystem::path tmpExr =
            std::filesystem::temp_directory_path() / "momonga_test_p41_sc_multilayer.exr";

        SceneResource resCw;
        resCw.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        PassRenderResult cw = renderPasses(resCw, cam, settings, w, h, 48u, tmpExr.string());
        TEST_ASSERT(cw.valid && !cw.alpha.empty() && !cw.shadowCatcher.empty(),
                    "Shadow catcher CWBVH8 render or pass buffers missing");

        Vec3f unoccRatio = RoiMeanRgb(cw.shadowCatcher, w, 4u, 46u, 14u, 56u);
        float unoccAlpha = roiScalarStats(cw.alpha, w, 4u, 46u, 14u, 56u, nullptr, nullptr);
        Vec3f unoccBeauty = RoiMeanRgb(cw.rgb, w, 4u, 46u, 14u, 56u);
        TEST_ASSERT(unoccRatio.x > 0.92f && unoccRatio.y > 0.92f && unoccRatio.z > 0.92f &&
                        unoccAlpha < 0.05f,
                    "Unshadowed shadow-catcher pixels must have ratio ~ (1,1,1) and alpha < 0.05");
        TEST_ASSERT(fabsf(unoccBeauty.x - 0.4f) < 0.06f && fabsf(unoccBeauty.y - 0.6f) < 0.06f &&
                        fabsf(unoccBeauty.z - 0.9f) < 0.06f,
                    "Unshadowed shadow-catcher beauty must match background environment color");

        Vec3f shRatio = RoiMeanRgb(cw.shadowCatcher, w, 29u, 39u, 35u, 45u);
        float shAlpha = roiScalarStats(cw.alpha, w, 29u, 39u, 35u, 45u, nullptr, nullptr);
        Vec3f shBeauty = RoiMeanRgb(cw.rgb, w, 29u, 39u, 35u, 45u);
        TEST_ASSERT(
            Luminance(shRatio) < 0.35f && shAlpha > 0.65f,
            "Shadowed catcher pixels beneath sphere must have ratio < 0.35 and alpha > 0.65");
        TEST_ASSERT(Luminance(shBeauty) < Luminance(unoccBeauty) * 0.45f,
                    "Shadowed catcher beauty must be darkened by shadow ratio");

        float sphMinA = 0.0f, sphMaxA = 0.0f;
        roiScalarStats(cw.alpha, w, 28u, 19u, 36u, 27u, &sphMinA, &sphMaxA);
        Vec3f sphSc = RoiMeanRgb(cw.shadowCatcher, w, 28u, 19u, 36u, 27u);
        TEST_ASSERT(sphMinA > 0.99f && sphSc.x > 0.99f && sphSc.y > 0.99f && sphSc.z > 0.99f,
                    "CG sphere pixels must have alpha == 1 and neutral shadowCatcher == (1,1,1)");

        ExrReadInfo exrInfo;
        std::string exrErr;
        TEST_ASSERT(ReadExrFile(tmpExr.string(), &exrInfo, &exrErr),
                    "ReadExrFile failed on shadow-catcher EXR");
        const auto itAlpha = exrInfo.channels.find("alpha.Y");
        const auto itScR = exrInfo.channels.find("shadowCatcher.R");
        const auto itScG = exrInfo.channels.find("shadowCatcher.G");
        const auto itScB = exrInfo.channels.find("shadowCatcher.B");
        TEST_ASSERT(itAlpha != exrInfo.channels.end() && itScR != exrInfo.channels.end() &&
                        itScG != exrInfo.channels.end() && itScB != exrInfo.channels.end(),
                    "Multilayer EXR missing alpha.Y or shadowCatcher.R/G/B channels");
        float maxExrDiff = 0.0f;
        for (size_t pi = 0; pi < static_cast<size_t>(w) * h; ++pi) {
            maxExrDiff = std::max(maxExrDiff, fabsf(itAlpha->second[pi] - cw.alpha[pi]));
            maxExrDiff = std::max(maxExrDiff, fabsf(itScR->second[pi] - cw.shadowCatcher[pi * 3u]));
        }
        TEST_ASSERT(maxExrDiff < 1e-5f, "Multilayer EXR alpha/shadowCatcher values mismatch GPU");
        std::error_code ec;
        std::filesystem::remove(tmpExr, ec);

        if (hasOptix) {
            SceneResource resOx;
            resOx.Build(sc, 0u, "", RayTraceBackend::kOptiX);
            PassRenderResult ox = renderPasses(resOx, cam, settings, w, h, 48u);
            TEST_ASSERT(ox.valid && !ox.shadowCatcher.empty(),
                        "Shadow catcher OptiX render failed");
            scBeautyRmse = ComputeImageRmse(cw.rgb, ox.rgb);
            scPassRmse = ComputeImageRmse(cw.shadowCatcher, ox.shadowCatcher);
            TEST_ASSERT(scBeautyRmse < 0.01f && scPassRmse < 0.01f,
                        "Shadow catcher CWBVH8 vs OptiX parity RMSE >= 0.01");
        }
    }

    float lightLinkRmse = 0.0f;
    {
        SceneData sc;
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.85f, 0.85f, 0.85f)));
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f, 0.0f, 0.0f)));

        AddSphereWithObjectId(sc, Point3f(-1.05f, 0.0f, 0.0f), 0.65f, 0u, 1u);
        AddSphereWithObjectId(sc, Point3f(1.05f, 0.0f, 0.0f), 0.65f, 0u, 2u);
        AddQuadWithObjectId(sc, Point3f(0.0f, -1.5f, -1.5f), Point3f(0.0f, -1.5f, 1.0f),
                            Point3f(0.0f, 1.5f, 1.0f), Point3f(0.0f, 1.5f, -1.5f), 1u, 4u);

        GpuPunctualLight redPt{};
        redPt.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        redPt.position = Point3f(0.0f, 1.0f, 2.2f);
        redPt.colorIntensity = Vec3f(45.0f, 0.0f, 0.0f);
        sc.punctualLights.push_back(redPt);

        size_t emStart = sc.mesh.geom.size();
        AddQuadWithObjectId(sc, Point3f(-1.2f, 2.2f, 0.2f), Point3f(1.2f, 2.2f, 0.2f),
                            Point3f(1.2f, 2.2f, 2.0f), Point3f(-1.2f, 2.2f, 2.0f), 1u, 3u, 0);
        sc.mesh.shading[emStart + 1u].lightId = 1;
        for (size_t ti = emStart; ti < emStart + 2u; ++ti) {
            const TriGeom& tg = sc.mesh.geom[ti];
            GpuAreaLight al{};
            al.v0 = tg.v0;
            al.v1 = tg.v1;
            al.v2 = tg.v2;
            Vec3f cr = Cross(tg.v1 - tg.v0, tg.v2 - tg.v0);
            al.area = 0.5f * Length(cr);
            al.normal = Normal3f(Normalize(cr));
            al.radiance = Vec3f(0.0f, 0.0f, 12.0f);
            sc.areaLights.push_back(al);
        }

        sc.SetObjectLightLinkBits(1u, 1ull << 0u);
        sc.SetObjectLightLinkBits(2u, 1ull << 1u);
        sc.SetPunctualLightLinkMask(0u, 1ull << 0u);
        sc.SetAreaLightLinkMask(0u, 1ull << 1u);
        sc.SetAreaLightLinkMask(1u, 1ull << 1u);

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.0f, 3.8f);
        cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 48.0f;

        RenderSettings settings;
        settings.maxDepth = 2;
        settings.targetSpp = 32u;

        SceneResource resCw;
        resCw.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        PassRenderResult cw = renderPasses(resCw, cam, settings, w, h, 32u);
        TEST_ASSERT(cw.valid, "Light linking CWBVH8 render failed");

        Vec3f leftSph = RoiMeanRgb(cw.rgb, w, 10u, 26u, 20u, 38u);
        Vec3f rightSph = RoiMeanRgb(cw.rgb, w, 44u, 26u, 54u, 38u);
        TEST_ASSERT(leftSph.x > 0.15f && leftSph.x > 5.0f * leftSph.z && leftSph.z < 1e-3f,
                    "Left sphere (objId=1) must receive ONLY red light");
        TEST_ASSERT(rightSph.z > 0.15f && rightSph.z > 5.0f * rightSph.x && rightSph.x < 1e-3f,
                    "Right sphere (objId=2) must receive ONLY blue light");

        if (hasOptix) {
            SceneResource resOx;
            resOx.Build(sc, 0u, "", RayTraceBackend::kOptiX);
            PassRenderResult ox = renderPasses(resOx, cam, settings, w, h, 32u);
            TEST_ASSERT(ox.valid, "Light linking OptiX render failed");
            lightLinkRmse = ComputeImageRmse(cw.rgb, ox.rgb);
            TEST_ASSERT(lightLinkRmse < 0.01f, "Light linking CWBVH8 vs OptiX parity RMSE >= 0.01");
        }
    }

    float shadowLinkRefRmseCw = 0.0f;
    float shadowLinkRefRmseOx = 0.0f;
    float shadowLinkParityRmse = 0.0f;
    {
        auto buildShadowLinkScene = [&](bool includeBlocker) -> SceneData {
            SceneData sc;
            sc.materials.push_back(MakeMatteMaterial(Vec3f(0.8f, 0.8f, 0.8f)));
            sc.materials.push_back(MakeMatteMaterial(Vec3f(0.9f, 0.1f, 0.1f)));

            AddQuadWithObjectId(sc, Point3f(-3.0f, 0.0f, 3.0f), Point3f(3.0f, 0.0f, 3.0f),
                                Point3f(3.0f, 0.0f, -3.0f), Point3f(-3.0f, 0.0f, -3.0f), 0u, 1u);
            if (includeBlocker) {
                AddQuadWithObjectId(sc, Point3f(-0.7f, 1.0f, 0.7f), Point3f(0.7f, 1.0f, 0.7f),
                                    Point3f(0.7f, 1.0f, -0.7f), Point3f(-0.7f, 1.0f, -0.7f), 1u,
                                    2u);
            }
            GpuPunctualLight pt{};
            pt.type = static_cast<uint32_t>(PunctualLightType::kPoint);
            pt.position = Point3f(0.0f, 3.0f, 0.0f);
            pt.colorIntensity = Vec3f(45.0f, 45.0f, 45.0f);
            sc.punctualLights.push_back(pt);

            if (includeBlocker) {
                sc.SetObjectShadowLinkBits(1u, 1ull << 0u);
                sc.SetObjectShadowLinkBits(2u, 1ull << 1u);
                sc.SetPunctualLightShadowMask(0u, 1ull << 0u);
            }
            return sc;
        };

        CameraParams cam;
        cam.position = Point3f(0.0f, 2.2f, 2.8f);
        cam.lookAt = Point3f(0.0f, 0.35f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 50.0f;

        RenderSettings settings;
        settings.maxDepth = 1;
        settings.targetSpp = 24u;

        SceneData scRef = buildShadowLinkScene(false);
        SceneResource resRef;
        resRef.Build(scRef, 0u, "", RayTraceBackend::kCWBVH8);
        PassRenderResult refImg = renderPasses(resRef, cam, settings, w, h, 24u);
        TEST_ASSERT(refImg.valid, "Shadow-link blocker-less reference render failed");

        SceneData scBlk = buildShadowLinkScene(true);
        SceneResource resCw;
        resCw.Build(scBlk, 0u, "", RayTraceBackend::kCWBVH8);
        PassRenderResult cw = renderPasses(resCw, cam, settings, w, h, 24u);
        TEST_ASSERT(cw.valid, "Shadow-link CWBVH8 render failed");

        Vec3f blkRgb = RoiMeanRgb(cw.rgb, w, 28u, 20u, 36u, 28u);
        TEST_ASSERT(blkRgb.x > 0.2f && blkRgb.x > 3.0f * blkRgb.z,
                    "Shadow-unlinked blocker must remain visible to camera");
        shadowLinkRefRmseCw = ComputeRoiRmse(cw.rgb, refImg.rgb, w, 26u, 36u, 38u, 46u);
        TEST_ASSERT(shadowLinkRefRmseCw < 0.01f,
                    "CWBVH8 floor beneath shadow-unlinked blocker diverged from blocker-less ref");

        if (hasOptix) {
            SceneResource resOx;
            resOx.Build(scBlk, 0u, "", RayTraceBackend::kOptiX);
            PassRenderResult ox = renderPasses(resOx, cam, settings, w, h, 24u);
            TEST_ASSERT(ox.valid, "Shadow-link OptiX render failed");
            shadowLinkRefRmseOx = ComputeRoiRmse(ox.rgb, refImg.rgb, w, 26u, 36u, 38u, 46u);
            shadowLinkParityRmse = ComputeImageRmse(cw.rgb, ox.rgb);
            TEST_ASSERT(shadowLinkRefRmseOx < 0.01f && shadowLinkParityRmse < 0.01f,
                        "OptiX shadow-linking ref or CWBVH8 parity RMSE >= 0.01");
        }
    }

    std::printf("[PASS] TestP41HoldoutCatcherLinkingGpuOracle "
                "(holdoutOx=(%.5f,%.5f) scOx=(%.5f,%.5f) linkOx=%.5f "
                "shLinkRef=(%.5f,%.5f) shLinkOx=%.5f)\n",
                holdoutBeautyRmse, holdoutAlphaRmse, scBeautyRmse, scPassRmse, lightLinkRmse,
                shadowLinkRefRmseCw, shadowLinkRefRmseOx, shadowLinkParityRmse);
    return true;
}

bool TestP41LpeLightGroupsCryptomatteGpuOracle() {
    bool hasOptix = false;
#if defined(PBRT_HAS_OPTIX)
    hasOptix = true;
#endif

    float lgSumRmseCw = 1.0f;
    float lgParityRmse = 0.0f;
    {
        const uint32_t w = 64u;
        const uint32_t h = 48u;
        const size_t pixels = static_cast<size_t>(w) * h;

        SceneData sc;
        sc.AddMaterial(MakeMatteMaterial(Vec3f(0.75f, 0.75f, 0.75f)));
        sc.AddMaterial(MakeMatteMaterial(Vec3f(0.0f, 0.0f, 0.0f)));

        uint8_t gWarm = sc.GetOrAddLightGroup("warm");
        uint8_t gCool = sc.GetOrAddLightGroup("cool");
        uint8_t gSky = sc.GetOrAddLightGroup("sky");

        AddQuadWithObjectId(sc, Point3f(-3.0f, 0.0f, 3.0f), Point3f(3.0f, 0.0f, 3.0f),
                            Point3f(3.0f, 0.0f, -3.0f), Point3f(-3.0f, 0.0f, -3.0f), 0u, 1u);
        AddQuadWithObjectId(sc, Point3f(-3.0f, 0.0f, -2.0f), Point3f(3.0f, 0.0f, -2.0f),
                            Point3f(3.0f, 3.0f, -2.0f), Point3f(-3.0f, 3.0f, -2.0f), 0u, 2u);

        size_t warmStart = sc.areaLights.size();
        AddQuadWithObjectId(sc, Point3f(-2.2f, 2.0f, -0.5f), Point3f(-1.2f, 2.0f, -0.5f),
                            Point3f(-1.2f, 2.0f, 0.5f), Point3f(-2.2f, 2.0f, 0.5f), 1u, 3u,
                            Vec3f(14.0f, 3.0f, 0.4f));
        for (size_t li = warmStart; li < sc.areaLights.size(); ++li) {
            sc.SetAreaLightGroup(static_cast<uint32_t>(li), gWarm);
        }

        GpuPunctualLight coolPt{};
        coolPt.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        coolPt.position = Point3f(1.6f, 1.8f, 0.0f);
        coolPt.colorIntensity = Vec3f(0.5f, 3.5f, 18.0f);
        sc.punctualLights.push_back(coolPt);
        sc.SetPunctualLightGroup(0u, gCool);

        HostInfiniteLight skyInf{};
        skyInf.envMap.width = 4u;
        skyInf.envMap.height = 2u;
        skyInf.envMap.rgbaFloat.resize(4u * 2u * 4u);
        for (size_t k = 0u; k < 8u; ++k) {
            skyInf.envMap.rgbaFloat[k * 4u + 0u] = 0.08f;
            skyInf.envMap.rgbaFloat[k * 4u + 1u] = 0.32f;
            skyInf.envMap.rgbaFloat[k * 4u + 2u] = 0.12f;
            skyInf.envMap.rgbaFloat[k * 4u + 3u] = 1.0f;
        }
        sc.infiniteLights.push_back(skyInf);
        sc.SetInfiniteLightGroup(0u, gSky);

        CameraParams cam;
        cam.position = Point3f(0.0f, 1.4f, 3.4f);
        cam.lookAt = Point3f(0.0f, 0.7f, -0.5f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 48.0f;

        RenderSettings settings;
        settings.maxDepth = 4;
        settings.targetSpp = 16u;
        settings.enableLightGroups = true;

        auto runLightGroupPass = [&](RayTraceBackend backend, std::vector<float>* outBeauty,
                                     std::vector<std::vector<float>>* outGroups) {
            SceneResource res;
            res.Build(sc, 0u, "", backend);
            WavefrontIntegrator integ;
            integ.Initialize(w, h);
            integ.RenderSamples(res, cam, settings, 16u);
            integ.ResolveAOVs();

            outBeauty->resize(pixels * 3u);
            integ.Film().linearColor.Download(outBeauty->data(), pixels * 3u);

            uint32_t gCount = integ.Film().passBuffers.lightGroupCount;
            std::vector<float> allG(static_cast<size_t>(gCount) * pixels * 3u, 0.0f);
            integ.Film().passBuffers.linearLightGroups.Download(allG.data(), allG.size());
            outGroups->assign(gCount, std::vector<float>(pixels * 3u, 0.0f));
            for (uint32_t g = 0u; g < gCount; ++g) {
                std::memcpy((*outGroups)[g].data(),
                            allG.data() + static_cast<size_t>(g) * pixels * 3u,
                            pixels * 3u * sizeof(float));
            }
        };

        std::vector<float> beautyCw;
        std::vector<std::vector<float>> groupsCw;
        runLightGroupPass(RayTraceBackend::kCWBVH8, &beautyCw, &groupsCw);
        TEST_ASSERT(groupsCw.size() == 4u, "Expected 4 light groups (default, warm, cool, sky)");

        Vec3f warmMean = RoiMeanRgb(groupsCw[gWarm], w, 4u, 20u, 60u, 44u);
        Vec3f coolMean = RoiMeanRgb(groupsCw[gCool], w, 4u, 20u, 60u, 44u);
        Vec3f skyMean = RoiMeanRgb(groupsCw[gSky], w, 4u, 20u, 60u, 44u);
        TEST_ASSERT(warmMean.x > 0.05f && warmMean.x > 3.0f * warmMean.z,
                    "lightgroup_warm must be strongly warm (R > 3*B)");
        TEST_ASSERT(coolMean.z > 0.05f && coolMean.z > 3.0f * coolMean.x,
                    "lightgroup_cool must be strongly cool (B > 3*R)");
        TEST_ASSERT(skyMean.y > 0.02f && skyMean.y > skyMean.x,
                    "lightgroup_sky must capture green environment light");

        std::vector<float> sumCw(pixels * 3u, 0.0f);
        for (size_t g = 0u; g < groupsCw.size(); ++g) {
            for (size_t i = 0u; i < sumCw.size(); ++i) {
                sumCw[i] += groupsCw[g][i];
            }
        }
        lgSumRmseCw = ComputeImageRmse(sumCw, beautyCw);
        TEST_ASSERT(lgSumRmseCw < 1e-4f,
                    "Light groups additive energy conservation sum(lightGroups) == beauty failed");

        if (hasOptix) {
            std::vector<float> beautyOx;
            std::vector<std::vector<float>> groupsOx;
            runLightGroupPass(RayTraceBackend::kOptiX, &beautyOx, &groupsOx);
            std::vector<float> sumOx(pixels * 3u, 0.0f);
            for (size_t g = 0u; g < groupsOx.size(); ++g) {
                for (size_t i = 0u; i < sumOx.size(); ++i) {
                    sumOx[i] += groupsOx[g][i];
                }
            }
            TEST_ASSERT(ComputeImageRmse(sumOx, beautyOx) < 1e-4f,
                        "OptiX light groups additive energy conservation failed");
            lgParityRmse = ComputeImageRmse(beautyCw, beautyOx);
            for (size_t g = 0u; g < groupsCw.size(); ++g) {
                lgParityRmse = std::max(lgParityRmse, ComputeImageRmse(groupsCw[g], groupsOx[g]));
            }
            TEST_ASSERT(lgParityRmse < 0.01f, "Light groups CWBVH8 <-> OptiX parity RMSE >= 0.01");
        }
    }

    float lpeAllRmseCw = 1.0f;
    float lpeWarmRmseCw = 1.0f;
    float lpeParityRmse = 0.0f;
    {
        const uint32_t w = 64u;
        const uint32_t h = 48u;
        const size_t pixels = static_cast<size_t>(w) * h;

        SceneData sc;
        sc.AddMaterial(MakeMatteMaterial(Vec3f(0.75f, 0.75f, 0.75f)));
        sc.AddMaterial(MakeMatteMaterial(Vec3f(0.80f, 0.12f, 0.12f)));
        sc.AddMaterial(MakeMatteMaterial(Vec3f(0.12f, 0.80f, 0.12f)));
        sc.AddMaterial(MakeMirrorMaterial(Vec3f(0.95f, 0.95f, 0.95f)));
        sc.AddMaterial(MakeGlassMaterial(Vec3f(0.98f, 0.98f, 0.98f), 1.5f, 0.0f));
        sc.AddMaterial(MakeMatteMaterial(Vec3f(0.0f, 0.0f, 0.0f)));

        uint8_t gWarm = sc.GetOrAddLightGroup("warm");
        uint8_t gCool = sc.GetOrAddLightGroup("cool");

        AddQuadWithObjectId(sc, Point3f(-2, 0, 2), Point3f(2, 0, 2), Point3f(2, 0, -2),
                            Point3f(-2, 0, -2), 0u, 1u);
        AddQuadWithObjectId(sc, Point3f(-2, 3, -2), Point3f(2, 3, -2), Point3f(2, 3, 2),
                            Point3f(-2, 3, 2), 0u, 2u);
        AddQuadWithObjectId(sc, Point3f(-2, 0, -2), Point3f(2, 0, -2), Point3f(2, 3, -2),
                            Point3f(-2, 3, -2), 0u, 3u);
        AddQuadWithObjectId(sc, Point3f(-2, 0, 2), Point3f(-2, 0, -2), Point3f(-2, 3, -2),
                            Point3f(-2, 3, 2), 1u, 4u);
        AddQuadWithObjectId(sc, Point3f(2, 0, -2), Point3f(2, 0, 2), Point3f(2, 3, 2),
                            Point3f(2, 3, -2), 2u, 5u);

        size_t warmStart = sc.areaLights.size();
        AddQuadWithObjectId(sc, Point3f(-0.55f, 2.95f, -1.2f), Point3f(0.55f, 2.95f, -1.2f),
                            Point3f(0.55f, 2.95f, -0.3f), Point3f(-0.55f, 2.95f, -0.3f), 5u, 6u,
                            Vec3f(12.0f, 7.0f, 3.0f));
        for (size_t li = warmStart; li < sc.areaLights.size(); ++li) {
            sc.SetAreaLightGroup(static_cast<uint32_t>(li), gWarm);
        }
        size_t coolStart = sc.areaLights.size();
        AddQuadWithObjectId(sc, Point3f(-0.35f, 2.25f, -1.96f), Point3f(0.35f, 2.25f, -1.96f),
                            Point3f(0.35f, 2.75f, -1.96f), Point3f(-0.35f, 2.75f, -1.96f), 5u, 7u,
                            Vec3f(2.0f, 5.0f, 10.0f));
        for (size_t li = coolStart; li < sc.areaLights.size(); ++li) {
            sc.SetAreaLightGroup(static_cast<uint32_t>(li), gCool);
        }

        AddSphere(sc, Point3f(-0.9f, 0.65f, -0.5f), 0.6f, 3u, 32, 16);
        AddSphere(sc, Point3f(0.9f, 0.65f, -0.5f), 0.6f, 4u, 32, 16);

        CameraParams cam;
        cam.position = Point3f(0.0f, 1.35f, 3.2f);
        cam.lookAt = Point3f(0.0f, 1.15f, -0.5f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 50.0f;

        RenderSettings settings;
        settings.maxDepth = 6;
        settings.targetSpp = 16u;
        settings.enableLightGroups = true;
        settings.lpeExpressions = {
            {"all", "C.*L"},
            {"direct_diff", "C<RD>L"},
            {"indirect_diff", "C<RD>.+L"},
            {"specular", "C<RS>.*L"},
            {"trans", "C<TS>.*L"},
            {"direct_light", "CL"},
            {"warm_only", "C.*<L.'warm'>"},
        };

        struct LpeRunResult {
            std::vector<float> beauty;
            std::vector<float> direct;
            std::vector<float> lgWarm;
            std::vector<std::vector<float>> lpes;
        };

        auto runLpePass = [&](RayTraceBackend backend) -> LpeRunResult {
            LpeRunResult out;
            SceneResource res;
            res.Build(sc, 0u, "", backend);
            WavefrontIntegrator integ;
            integ.Initialize(w, h);
            integ.RenderSamples(res, cam, settings, 16u);
            integ.ResolveAOVs();

            out.beauty.resize(pixels * 3u);
            out.direct.resize(pixels * 3u);
            integ.Film().linearColor.Download(out.beauty.data(), pixels * 3u);
            integ.Film().linearDirect.Download(out.direct.data(), pixels * 3u);

            uint32_t gCount = integ.Film().passBuffers.lightGroupCount;
            std::vector<float> allG(static_cast<size_t>(gCount) * pixels * 3u, 0.0f);
            integ.Film().passBuffers.linearLightGroups.Download(allG.data(), allG.size());
            out.lgWarm.assign(allG.begin() + static_cast<ptrdiff_t>(gWarm * pixels * 3u),
                              allG.begin() + static_cast<ptrdiff_t>((gWarm + 1u) * pixels * 3u));

            uint32_t nLpe = integ.Film().passBuffers.lpeCount;
            std::vector<float> allL(static_cast<size_t>(nLpe) * pixels * 3u, 0.0f);
            integ.Film().passBuffers.linearLpe.Download(allL.data(), allL.size());
            out.lpes.assign(nLpe, std::vector<float>(pixels * 3u, 0.0f));
            for (uint32_t k = 0u; k < nLpe; ++k) {
                std::memcpy(out.lpes[k].data(), allL.data() + static_cast<size_t>(k) * pixels * 3u,
                            pixels * 3u * sizeof(float));
            }
            return out;
        };

        LpeRunResult cw = runLpePass(RayTraceBackend::kCWBVH8);
        TEST_ASSERT(cw.lpes.size() == 7u, "Expected 7 LPE AOV layers");

        lpeAllRmseCw = ComputeImageRmse(cw.lpes[0], cw.beauty);
        TEST_ASSERT(lpeAllRmseCw < 1e-4f, "lpe_all (C.*L) must equal beauty (RMSE < 1e-4)");

        lpeWarmRmseCw = ComputeImageRmse(cw.lpes[6], cw.lgWarm);
        TEST_ASSERT(lpeWarmRmseCw < 1e-4f,
                    "lpe_warm_only (C.*<L.'warm'>) must equal lightgroup_warm (RMSE < 1e-4)");

        float diffDirectMatch = ComputeRoiRmse(cw.lpes[1], cw.direct, w, 29u, 22u, 35u, 30u);
        TEST_ASSERT(diffDirectMatch < 1e-4f,
                    "lpe_direct_diff (C<RD>L) must match linearDirect on matte wall ROI");
        Vec3f wallIndirect = RoiMeanRgb(cw.lpes[2], w, 29u, 22u, 35u, 30u);
        TEST_ASSERT(
            Luminance(wallIndirect) > 0.01f,
            "lpe_indirect_diff (C<RD>.+L) must capture indirect bounce light on matte wall");
        Vec3f wallSpec = RoiMeanRgb(cw.lpes[3], w, 29u, 22u, 35u, 30u);
        Vec3f wallTrans = RoiMeanRgb(cw.lpes[4], w, 29u, 22u, 35u, 30u);
        Vec3f wallCl = RoiMeanRgb(cw.lpes[5], w, 29u, 22u, 35u, 30u);
        TEST_ASSERT(Luminance(wallSpec) < 1e-5f && Luminance(wallTrans) < 1e-5f &&
                        Luminance(wallCl) < 1e-5f,
                    "lpe_specular, lpe_trans, and lpe_direct_light must be 0 on matte wall ROI");

        Vec3f emitCl = RoiMeanRgb(cw.lpes[5], w, 30u, 8u, 34u, 11u);
        Vec3f emitIndirect = RoiMeanRgb(cw.lpes[2], w, 30u, 8u, 34u, 11u);
        TEST_ASSERT(Luminance(emitCl) > 1.0f && Luminance(emitIndirect) < 1e-5f,
                    "Directly visible emitter must be bright in CL and 0 in C<RD>.+L");

        Vec3f mirrorSpec = RoiMeanRgb(cw.lpes[3], w, 15u, 28u, 23u, 36u);
        Vec3f glassTrans = RoiMeanRgb(cw.lpes[4], w, 41u, 28u, 49u, 36u);
        TEST_ASSERT(Luminance(mirrorSpec) > 0.05f,
                    "lpe_specular (C<RS>.*L) must be bright on mirror sphere");
        TEST_ASSERT(Luminance(glassTrans) > 0.05f,
                    "lpe_trans (C<TS>.*L) must be bright on glass sphere");

        if (hasOptix) {
            LpeRunResult ox = runLpePass(RayTraceBackend::kOptiX);
            TEST_ASSERT(ComputeImageRmse(ox.lpes[0], ox.beauty) < 1e-4f,
                        "OptiX lpe_all must equal beauty");
            lpeParityRmse = ComputeImageRmse(cw.beauty, ox.beauty);
            for (size_t k = 0u; k < cw.lpes.size(); ++k) {
                lpeParityRmse = std::max(lpeParityRmse, ComputeImageRmse(cw.lpes[k], ox.lpes[k]));
            }
            TEST_ASSERT(lpeParityRmse < 0.01f, "LPE CWBVH8 <-> OptiX parity RMSE >= 0.01");
        }

        {
            SceneData pSc;
            GpuMaterial prinMat = MakePrincipledMaterial(Vec3f(0.8f, 0.8f, 0.8f), 0.5f, 0.0f);
            pSc.AddMaterial(prinMat);
            AddQuadWithObjectId(pSc, Point3f(-3.0f, -3.0f, 0.0f), Point3f(3.0f, -3.0f, 0.0f),
                                Point3f(3.0f, 3.0f, 0.0f), Point3f(-3.0f, 3.0f, 0.0f), 0u, 1u);
            GpuPunctualLight pl{};
            pl.type = static_cast<uint32_t>(PunctualLightType::kPoint);
            pl.position = Point3f(2.0f, 2.0f, 2.5f);
            pl.colorIntensity = Vec3f(20.0f, 20.0f, 20.0f);
            pSc.punctualLights.push_back(pl);

            CameraParams pCam;
            pCam.position = Point3f(-1.5f, 0.0f, 3.0f);
            pCam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
            pCam.up = Vec3f(0.0f, 1.0f, 0.0f);
            pCam.vfovDeg = 45.0f;

            SceneResource pRes;
            pRes.Build(pSc, 0u, "", RayTraceBackend::kCWBVH8);
            RenderSettings pSet;
            pSet.maxDepth = 2;
            pSet.targetSpp = 8u;
            pSet.enableRestirDI = true;
            pSet.enableLightGroups = true;
            pSet.lpeExpressions = {{"all", "C.*L"}, {"diff", "C<RD>L"}};

            WavefrontIntegrator pInteg;
            pInteg.Initialize(32u, 32u);
            pInteg.RenderSamples(pRes, pCam, pSet, 8u);
            pInteg.ResolveAOVs();

            std::vector<float> pBeauty = pInteg.Film().linearColor.DownloadVector();
            std::vector<float> pLpeAll(32u * 32u * 3u, 0.0f);
            std::vector<float> pLpeDiff(32u * 32u * 3u, 0.0f);
            std::vector<float> allBuf = pInteg.Film().passBuffers.linearLpe.DownloadVector();
            std::copy_n(allBuf.data(), 32u * 32u * 3u, pLpeAll.data());
            std::copy_n(allBuf.data() + 32u * 32u * 3u, 32u * 32u * 3u, pLpeDiff.data());

            Vec3f meanBeauty = RoiMeanRgb(pBeauty, 32u, 8u, 8u, 24u, 24u);
            Vec3f meanDiff = RoiMeanRgb(pLpeDiff, 32u, 8u, 8u, 24u, 24u);
            TEST_ASSERT(ComputeImageRmse(pLpeAll, pBeauty) < 1e-4f,
                        "LPE all must match beauty even when enableRestirDI=true");
            TEST_ASSERT(Luminance(meanBeauty) > 0.1f &&
                            Luminance(meanDiff) > 0.5f * Luminance(meanBeauty),
                        "Dielectric kPrincipled NEE must classify off-specular direct light as "
                        "C<RD>L");
        }
    }

    uint32_t boundaryPixelCount = 0u;
    {
        const uint32_t w = 64u;
        const uint32_t h = 48u;
        const size_t pixels = static_cast<size_t>(w) * h;

        SceneData sc;
        sc.AddMaterial(MakeMatteMaterial(Vec3f(0.8f, 0.2f, 0.2f)));
        sc.AddMaterial(MakeMatteMaterial(Vec3f(0.2f, 0.2f, 0.8f)));
        sc.SetMaterialName(0u, "mat_red");
        sc.SetMaterialName(1u, "mat_blue");
        sc.SetObjectName(1u, "hero_left");
        sc.SetObjectName(2u, "hero_right");

        AddQuadWithObjectId(sc, Point3f(-3.0f, -2.0f, 0.0f), Point3f(-0.04f, -2.0f, 0.0f),
                            Point3f(0.04f, 2.0f, 0.0f), Point3f(-3.0f, 2.0f, 0.0f), 0u, 1u);
        AddQuadWithObjectId(sc, Point3f(-0.04f, -2.0f, 0.0f), Point3f(3.0f, -2.0f, 0.0f),
                            Point3f(3.0f, 2.0f, 0.0f), Point3f(0.04f, 2.0f, 0.0f), 1u, 2u);

        GpuPunctualLight pt{};
        pt.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        pt.position = Point3f(0.0f, 0.0f, 3.0f);
        pt.colorIntensity = Vec3f(12.0f, 12.0f, 12.0f);
        sc.punctualLights.push_back(pt);

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.0f, 3.0f);
        cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 45.0f;

        RenderSettings settings;
        settings.maxDepth = 2;
        settings.targetSpp = 16u;
        settings.enableCryptomatte = true;
        settings.enableLightGroups = true;
        settings.lpeExpressions = {{"all", "C.*L"}};

        const uint32_t hLeft = CryptoHashToFloatBits(CryptoMurmurHash3_32("hero_left", 9u, 0u));
        const uint32_t hRight = CryptoHashToFloatBits(CryptoMurmurHash3_32("hero_right", 10u, 0u));
        const uint32_t hMatRed = CryptoHashToFloatBits(CryptoMurmurHash3_32("mat_red", 7u, 0u));
        const uint32_t hMatBlue = CryptoHashToFloatBits(CryptoMurmurHash3_32("mat_blue", 8u, 0u));

        SceneResource resCw;
        resCw.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        WavefrontIntegrator integCw;
        integCw.Initialize(w, h);
        integCw.RenderSamples(resCw, cam, settings, 16u);
        integCw.ResolveAOVs();

        std::vector<float> cObj(kCryptoLayerCount * pixels * 4u, 0.0f);
        std::vector<float> cMat(kCryptoLayerCount * pixels * 4u, 0.0f);
        integCw.Film().passBuffers.linearCryptoObj.Download(cObj.data(), cObj.size());
        integCw.Film().passBuffers.linearCryptoMat.Download(cMat.data(), cMat.size());

        size_t pLeft = (24u * w + 10u) * 4u;
        TEST_ASSERT(FloatToBits(cObj[pLeft + 0u]) == hLeft &&
                        fabsf(cObj[pLeft + 1u] - 1.0f) < 1e-4f && cObj[pLeft + 3u] == 0.0f,
                    "Interior left pixel must have rank0=hero_left cov=1.0");
        TEST_ASSERT(FloatToBits(cMat[pLeft + 0u]) == hMatRed &&
                        fabsf(cMat[pLeft + 1u] - 1.0f) < 1e-4f,
                    "Interior left pixel must have rank0=mat_red cov=1.0");

        size_t pRight = (24u * w + 54u) * 4u;
        TEST_ASSERT(FloatToBits(cObj[pRight + 0u]) == hRight &&
                        fabsf(cObj[pRight + 1u] - 1.0f) < 1e-4f && cObj[pRight + 3u] == 0.0f,
                    "Interior right pixel must have rank0=hero_right cov=1.0");
        TEST_ASSERT(FloatToBits(cMat[pRight + 0u]) == hMatBlue &&
                        fabsf(cMat[pRight + 1u] - 1.0f) < 1e-4f,
                    "Interior right pixel must have rank0=mat_blue cov=1.0");

        for (uint32_t y = 4u; y < h - 4u; ++y) {
            for (uint32_t x = 28u; x < 36u; ++x) {
                size_t p = (static_cast<size_t>(y) * w + x) * 4u;
                uint32_t id0 = FloatToBits(cObj[p + 0u]);
                float cov0 = cObj[p + 1u];
                uint32_t id1 = FloatToBits(cObj[p + 2u]);
                float cov1 = cObj[p + 3u];
                if (cov0 > 0.05f && cov1 > 0.05f) {
                    TEST_ASSERT(fabsf(cov0 + cov1 - 1.0f) < 1e-4f,
                                "Boundary pixel rank0.cov + rank1.cov must sum to 1.0");
                    bool bothPresent =
                        ((id0 == hLeft && id1 == hRight) || (id0 == hRight && id1 == hLeft));
                    TEST_ASSERT(bothPresent,
                                "Boundary pixel must contain both hero_left and hero_right hashes");
                    ++boundaryPixelCount;
                }
            }
        }
        TEST_ASSERT(boundaryPixelCount >= 4u,
                    "Expected >= 4 anti-aliased Cryptomatte boundary pixels along seam");

        const std::filesystem::path tmpExr =
            std::filesystem::temp_directory_path() / "momonga_test_p41_gpu_multilayer.exr";
        ExrWriteOptions exrOpts;
        exrOpts.multilayer = true;
        TEST_ASSERT(ExportFilmExr(tmpExr.string(), integCw, w, h, settings, false, exrOpts),
                    "ExportFilmExr multilayer failed for Cryptomatte/LightGroups/LPE");

        ExrReadInfo exrInfo;
        std::string exrErr;
        TEST_ASSERT(ReadExrFile(tmpExr.string(), &exrInfo, &exrErr),
                    "ReadExrFile failed on exported EXR");

        auto hasChannel = [&](const char* cname) -> bool {
            return exrInfo.channels.find(cname) != exrInfo.channels.end();
        };
        TEST_ASSERT(hasChannel("crypto_object00.R") && hasChannel("crypto_object01.A") &&
                        hasChannel("crypto_object02.R") && hasChannel("crypto_material00.R") &&
                        hasChannel("crypto_material01.G") && hasChannel("crypto_material02.A") &&
                        hasChannel("lightgroup_default.R") && hasChannel("lpe_all.R"),
                    "Exported multilayer EXR missing Cryptomatte, LightGroup, or LPE channels");

        auto getAttr = [&](const std::string& aname) -> std::string {
            const auto it = exrInfo.stringAttrs.find(aname);
            return (it != exrInfo.stringAttrs.end()) ? it->second : std::string{};
        };
        const std::string objPfx = "cryptomatte/" + CryptoLayerPrefixId("crypto_object") + "/";
        const std::string matPfx = "cryptomatte/" + CryptoLayerPrefixId("crypto_material") + "/";
        const std::string objManifest = getAttr(objPfx + "manifest");
        const std::string matManifest = getAttr(matPfx + "manifest");
        TEST_ASSERT(getAttr(objPfx + "name") == "crypto_object" &&
                        getAttr(objPfx + "hash") == "MurmurHash3_32" &&
                        getAttr(objPfx + "conversion") == "uint32_to_float32" &&
                        !objManifest.empty(),
                    "Missing crypto_object Cryptomatte 1.2.0 header attributes");
        TEST_ASSERT(getAttr(matPfx + "name") == "crypto_material" && !matManifest.empty(),
                    "Missing crypto_material Cryptomatte 1.2.0 header attributes");

        auto findCh = [&](const char* cname) -> const float* {
            const auto it = exrInfo.channels.find(cname);
            return (it != exrInfo.channels.end()) ? it->second.data() : nullptr;
        };
        const float* exrObjR = findCh("crypto_object00.R");
        const float* exrMatR = findCh("crypto_material00.R");
        TEST_ASSERT(exrObjR != nullptr && exrMatR != nullptr, "Missing EXR crypto R channels");

        auto decodeManifestEntry = [](const std::string& manifest, uint32_t bits) -> std::string {
            char hex[16];
            std::snprintf(hex, sizeof(hex), "\"%08x\"", bits);
            size_t pos = manifest.find(hex);
            if (pos == std::string::npos) return {};
            size_t colon = manifest.rfind(':', pos);
            if (colon == std::string::npos || colon < 2u) return {};
            size_t qEnd = manifest.rfind('"', colon);
            if (qEnd == std::string::npos || qEnd == 0u) return {};
            size_t qStart = manifest.rfind('"', qEnd - 1u);
            if (qStart == std::string::npos) return {};
            return manifest.substr(qStart + 1u, qEnd - qStart - 1u);
        };

        size_t idxL = 24u * w + 10u;
        size_t idxR = 24u * w + 54u;
        TEST_ASSERT(decodeManifestEntry(objManifest, FloatToBits(exrObjR[idxL])) == "hero_left",
                    "EXR manifest decode failed for hero_left");
        TEST_ASSERT(decodeManifestEntry(objManifest, FloatToBits(exrObjR[idxR])) == "hero_right",
                    "EXR manifest decode failed for hero_right");
        TEST_ASSERT(decodeManifestEntry(matManifest, FloatToBits(exrMatR[idxL])) == "mat_red",
                    "EXR manifest decode failed for mat_red");
        TEST_ASSERT(decodeManifestEntry(matManifest, FloatToBits(exrMatR[idxR])) == "mat_blue",
                    "EXR manifest decode failed for mat_blue");

        std::error_code ec;
        std::filesystem::remove(tmpExr, ec);

        if (hasOptix) {
            SceneResource resOx;
            resOx.Build(sc, 0u, "", RayTraceBackend::kOptiX);
            WavefrontIntegrator integOx;
            integOx.Initialize(w, h);
            integOx.RenderSamples(resOx, cam, settings, 16u);
            integOx.ResolveAOVs();

            std::vector<float> cObjOx(kCryptoLayerCount * pixels * 4u, 0.0f);
            integOx.Film().passBuffers.linearCryptoObj.Download(cObjOx.data(), cObjOx.size());
            TEST_ASSERT(FloatToBits(cObjOx[pLeft + 0u]) == hLeft &&
                            fabsf(cObjOx[pLeft + 1u] - 1.0f) < 1e-4f &&
                            FloatToBits(cObjOx[pRight + 0u]) == hRight &&
                            fabsf(cObjOx[pRight + 1u] - 1.0f) < 1e-4f,
                        "OptiX Cryptomatte interior IDs/coverage mismatch");
        }
    }

    std::printf("[PASS] TestP41LpeLightGroupsCryptomatteGpuOracle "
                "(lgSumRmse=%.6f lgOx=%.5f lpeAll=%.6f lpeWarm=%.6f lpeOx=%.5f seamPx=%u)\n",
                lgSumRmseCw, lgParityRmse, lpeAllRmseCw, lpeWarmRmseCw, lpeParityRmse,
                boundaryPixelCount);
    return true;
}

bool TestP41SppmSdsCausticsGpuOracle() {
    using namespace pbrt;

    const bool hasOptix = OptixBackend::IsAvailable();

    auto computeImageStats = [](const std::vector<float>& rgb, uint32_t w, uint32_t h,
                                double* outMeanLum, uint32_t* outNonFinite) {
        double sumLum = 0.0;
        uint32_t bad = 0u;
        const size_t n = static_cast<size_t>(w) * h;
        for (size_t i = 0; i < n; ++i) {
            float r = rgb[i * 3u + 0u];
            float g = rgb[i * 3u + 1u];
            float b = rgb[i * 3u + 2u];
            if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) {
                ++bad;
                continue;
            }
            sumLum += static_cast<double>(Luminance(Vec3f(r, g, b)));
        }
        *outMeanLum = (n > 0u) ? (sumLum / static_cast<double>(n)) : 0.0;
        *outNonFinite = bad;
    };

    auto repeatRmse = [&](const SceneResource& res, const CameraParams& cam,
                          const RenderSettings& settings, uint32_t w, uint32_t h, uint32_t spp,
                          double* outMeanLum, uint32_t* outNonFinite) {
        GpuRenderExtras noFinite{};
        noFinite.checkFinite = false;
        std::vector<float> a =
            RenderResourceLinear(res, cam, settings, w, h, spp, nullptr, &noFinite);
        std::vector<float> b =
            RenderResourceLinear(res, cam, settings, w, h, spp, nullptr, &noFinite);
        double lumA = 0.0, lumB = 0.0;
        uint32_t badA = 0u, badB = 0u;
        computeImageStats(a, w, h, &lumA, &badA);
        computeImageStats(b, w, h, &lumB, &badB);
        if (outMeanLum != nullptr) *outMeanLum = lumA;
        if (outNonFinite != nullptr) *outNonFinite = badA + badB;
        return ComputeImageRmse(a, b);
    };

    struct MaskMetrics {
        uint32_t count = 0u;
        uint32_t interior = 0u;
        double meanLum = 0.0;
        double refMeanLum = 0.0;
        float rgbRmse = 0.0f;
        float lapRms = 0.0f;
        float refLapRms = 0.0f;
    };

    auto measureMask = [](const std::vector<float>& img, const std::vector<float>& ref,
                          const std::vector<uint32_t>& objIds, uint32_t targetId, uint32_t w,
                          uint32_t h) {
        MaskMetrics m{};
        double sum = 0.0, refSum = 0.0, sqDiff = 0.0, lapSq = 0.0, refLapSq = 0.0;
        auto lumAt = [](const std::vector<float>& buf, size_t idx) {
            const size_t k = idx * 3u;
            return static_cast<double>(Luminance(Vec3f(buf[k], buf[k + 1u], buf[k + 2u])));
        };
        for (uint32_t y = 1u; y + 1u < h; ++y) {
            for (uint32_t x = 1u; x + 1u < w; ++x) {
                const size_t pIdx = static_cast<size_t>(y) * w + x;
                if (objIds[pIdx] != targetId) continue;
                ++m.count;
                sum += lumAt(img, pIdx);
                refSum += lumAt(ref, pIdx);
                for (size_t ch = 0u; ch < 3u; ++ch) {
                    double d = static_cast<double>(img[pIdx * 3u + ch]) -
                               static_cast<double>(ref[pIdx * 3u + ch]);
                    sqDiff += d * d;
                }
                if (objIds[pIdx - 1u] == targetId && objIds[pIdx + 1u] == targetId &&
                    objIds[pIdx - w] == targetId && objIds[pIdx + w] == targetId) {
                    double dImg =
                        lumAt(img, pIdx) - 0.25 * (lumAt(img, pIdx - 1u) + lumAt(img, pIdx + 1u) +
                                                   lumAt(img, pIdx - w) + lumAt(img, pIdx + w));
                    double dRef =
                        lumAt(ref, pIdx) - 0.25 * (lumAt(ref, pIdx - 1u) + lumAt(ref, pIdx + 1u) +
                                                   lumAt(ref, pIdx - w) + lumAt(ref, pIdx + w));
                    lapSq += dImg * dImg;
                    refLapSq += dRef * dRef;
                    ++m.interior;
                }
            }
        }
        if (m.count > 0u) {
            m.meanLum = sum / static_cast<double>(m.count);
            m.refMeanLum = refSum / static_cast<double>(m.count);
            m.rgbRmse = static_cast<float>(std::sqrt(sqDiff / static_cast<double>(m.count * 3u)));
        }
        if (m.interior > 0u) {
            m.lapRms = static_cast<float>(std::sqrt(lapSq / static_cast<double>(m.interior)));
            m.refLapRms = static_cast<float>(std::sqrt(refLapSq / static_cast<double>(m.interior)));
        }
        return m;
    };

    double meanPt = 0.0;
    double meanSppmCw = 0.0;
    double meanSppmOx = 0.0;
    float cornellRelErr = 0.0f;
    float cornellOxErr = 0.0f;
    MaskMetrics goldCw{};
    float goldOxRmse = 0.0f;
    float cornellDetCwRmse = 0.0f;
    float cornellDetOxRmse = 0.0f;
    {
        SceneData cornell = CreateBuiltinScene(BuiltinSceneId::kCornell);
        const CameraParams& cam = cornell.ActiveCamera();
        const uint32_t w = 128u;
        const uint32_t h = 128u;

        SceneResource resCw;
        resCw.Build(cornell, 0u, "", RayTraceBackend::kCWBVH8);

        RenderSettings ptSettings{};
        ptSettings.integrator = IntegratorType::kPath;
        ptSettings.maxDepth = 8;
        ptSettings.pixelFilter = PixelFilterType::kBox;
        ptSettings.filterRadius = 0.5f;

        WavefrontIntegrator ptInteg;
        ptInteg.Initialize(w, h);
        ptInteg.RenderSamples(resCw, cam, ptSettings, 64u);
        ptInteg.ResolveAOVs();
        std::vector<float> ptRgb = ptInteg.Film().linearColor.DownloadVector();
        std::vector<uint32_t> ptObjIds = ptInteg.Film().objectId.DownloadVector();
        uint32_t ptBad = 0u;
        computeImageStats(ptRgb, w, h, &meanPt, &ptBad);
        TEST_ASSERT(ptBad == 0u, "Cornell PT produced NaN/Inf pixels");
        TEST_ASSERT(meanPt > 0.1, "Cornell PT mean luminance unexpectedly dark");

        TEST_ASSERT(!ptInteg.SppmState().IsAllocated(),
                    "Default path tracing must not allocate SPPM buffers");

        RenderSettings sppmSettings{};
        sppmSettings.integrator = IntegratorType::kSppm;
        sppmSettings.maxDepth = 8;
        sppmSettings.sppmPhotonsPerIter = 131072u;
        sppmSettings.sppmInitialRadius = 0.06f;
        sppmSettings.pixelFilter = PixelFilterType::kBox;
        sppmSettings.filterRadius = 0.5f;

        WavefrontIntegrator sppmCw;
        sppmCw.Initialize(w, h);
        sppmCw.RenderSamples(resCw, cam, sppmSettings, 32u);
        sppmCw.ResolveAOVs();
        std::vector<float> sppmCwRgb = sppmCw.Film().linearColor.DownloadVector();
        uint32_t sppmCwBad = 0u;
        computeImageStats(sppmCwRgb, w, h, &meanSppmCw, &sppmCwBad);
        TEST_ASSERT(sppmCwBad == 0u, "Cornell SPPM (CWBVH8) produced NaN/Inf pixels");
        cornellRelErr = static_cast<float>(std::fabs(meanSppmCw - meanPt) / meanPt);
        TEST_ASSERT(cornellRelErr < 0.05f, "Cornell SPPM mean luminance must match PT within < 5%");
        TEST_ASSERT(sppmCw.SppmState().totalPhotonsEmitted == 32ull * 131072ull,
                    "SPPM totalPhotonsEmitted mismatch");

        std::vector<float> radii = sppmCw.SppmState().radius.DownloadVector();
        double meanRad = 0.0;
        for (float r : radii)
            meanRad += static_cast<double>(r);
        meanRad /= static_cast<double>(radii.size());
        TEST_ASSERT(meanRad < static_cast<double>(sppmSettings.sppmInitialRadius) * 0.9,
                    "Cornell SPPM search radius must shrink progressively");

        uint32_t goldObjId = 0u;
        for (size_t mi = 0u; mi < cornell.materials.size(); ++mi) {
            if (static_cast<MaterialType>(cornell.materials[mi].type) == MaterialType::kMetal) {
                goldObjId = static_cast<uint32_t>(mi) + 1u;
                break;
            }
        }
        TEST_ASSERT(goldObjId != 0u, "Cornell scene must contain a kMetal gold sphere material");
        goldCw = measureMask(sppmCwRgb, ptRgb, ptObjIds, goldObjId, w, h);
        TEST_ASSERT(goldCw.count >= 500u && goldCw.interior >= 400u,
                    "Cornell gold sphere mask unexpectedly small");
        const float goldMeanRelErr = static_cast<float>(
            std::fabs(goldCw.meanLum - goldCw.refMeanLum) / std::max(1e-4, goldCw.refMeanLum));
        TEST_ASSERT(goldMeanRelErr < 0.08f,
                    "Cornell SPPM gold sphere mean luminance must match PT within < 8%");
        TEST_ASSERT(goldCw.rgbRmse < 0.25f,
                    "Cornell SPPM gold sphere RGB RMSE vs PT must be < 0.25");
        TEST_ASSERT(goldCw.lapRms < goldCw.refLapRms * 1.4f,
                    "Cornell SPPM gold sphere local speckle must stay within 1.4x of PT");

        RenderSettings detSettings = sppmSettings;
        detSettings.sppmPhotonsPerIter = 65536u;
        uint32_t detCwBad = 0u;
        cornellDetCwRmse = repeatRmse(resCw, cam, detSettings, w, h, 8u, nullptr, &detCwBad);
        TEST_ASSERT(detCwBad == 0u && cornellDetCwRmse <= 1e-4f,
                    "Cornell SPPM (CWBVH8) repeat runs must be deterministic (RMSE <= 1e-4)");

        if (hasOptix) {
            SceneResource resOx;
            resOx.Build(cornell, 0u, "", RayTraceBackend::kOptiX);
            std::vector<float> sppmOxRgb =
                RenderResourceLinear(resOx, cam, sppmSettings, w, h, 32u);
            uint32_t sppmOxBad = 0u;
            computeImageStats(sppmOxRgb, w, h, &meanSppmOx, &sppmOxBad);
            TEST_ASSERT(sppmOxBad == 0u, "Cornell SPPM (OptiX) produced NaN/Inf pixels");
            cornellOxErr = static_cast<float>(std::fabs(meanSppmOx - meanSppmCw) / meanSppmCw);
            TEST_ASSERT(cornellOxErr < 0.02f,
                        "Cornell SPPM CWBVH8 vs OptiX mean luminance must match within < 2%");

            MaskMetrics goldOx = measureMask(sppmOxRgb, ptRgb, ptObjIds, goldObjId, w, h);
            goldOxRmse = goldOx.rgbRmse;
            TEST_ASSERT(
                std::fabs(goldOx.meanLum - goldCw.meanLum) / std::max(1e-4, goldCw.meanLum) < 0.02,
                "Cornell SPPM gold sphere CWBVH8 vs OptiX mean must match within < 2%");
            TEST_ASSERT(goldOx.rgbRmse < 0.25f,
                        "Cornell SPPM (OptiX) gold sphere RGB RMSE vs PT must be < 0.25");

            uint32_t detOxBad = 0u;
            cornellDetOxRmse = repeatRmse(resOx, cam, detSettings, w, h, 8u, nullptr, &detOxBad);
            TEST_ASSERT(detOxBad == 0u && cornellDetOxRmse <= 1e-4f,
                        "Cornell SPPM (OptiX) repeat runs must be deterministic (RMSE <= 1e-4)");
        }
    }

    float sdsCausticPeak = 0.0f;
    float sdsFloorAmbient = 0.0f;
    float sdsCausticMeanSppm = 0.0f;
    float sdsCausticMeanPt = 0.0f;
    float sdsOxRelDiff = 0.0f;
    {
        SceneData sds{};
        sds.name = "sppm_sds_caustic";
        sds.enableSky = false;

        uint32_t mFloor = sds.AddMaterial(MakeMatteMaterial(Vec3f(0.82f, 0.82f, 0.82f)));
        uint32_t mGlass =
            sds.AddMaterial(MakeGlassMaterial(Vec3f(0.99f, 0.99f, 0.99f), 1.5f, 0.0f));
        uint32_t mMirror = sds.AddMaterial(MakeMirrorMaterial(Vec3f(0.98f, 0.98f, 0.98f)));

        AddQuad(sds, {-2.0f, 0.0f, 2.0f}, {2.0f, 0.0f, 2.0f}, {2.0f, 0.0f, -2.0f},
                {-2.0f, 0.0f, -2.0f}, mFloor);
        AddQuad(sds, {-1.8f, 0.0f, -1.2f}, {1.8f, 0.0f, -1.2f}, {1.8f, 2.4f, -1.2f},
                {-1.8f, 2.4f, -1.2f}, mMirror);
        AddSphere(sds, {0.0f, 0.56f, 0.0f}, 0.36f, mGlass, 48, 24);

        GpuPunctualLight pl{};
        pl.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        pl.position = Point3f(0.0f, 3.2f, 0.0f);
        pl.colorIntensity = Vec3f(80.0f, 80.0f, 80.0f);
        sds.punctualLights.push_back(pl);

        CameraParams& cam = sds.ActiveCamera();
        cam.position = Point3f(0.0f, 1.15f, -0.15f);
        cam.lookAt = Point3f(0.0f, 0.0f, -2.4f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 42.0f;

        const uint32_t w = 96u;
        const uint32_t h = 96u;
        SceneResource resCw;
        resCw.Build(sds, 0u, "", RayTraceBackend::kCWBVH8);

        RenderSettings ptSet{};
        ptSet.integrator = IntegratorType::kPath;
        ptSet.maxDepth = 8;
        ptSet.pixelFilter = PixelFilterType::kBox;
        ptSet.filterRadius = 0.5f;

        WavefrontIntegrator ptInteg;
        ptInteg.Initialize(w, h);
        ptInteg.RenderSamples(resCw, cam, ptSet, 24u);
        ptInteg.ResolveAOVs();
        std::vector<float> ptRgb = ptInteg.Film().linearColor.DownloadVector();

        RenderSettings sppmSet{};
        sppmSet.integrator = IntegratorType::kSppm;
        sppmSet.maxDepth = 8;
        sppmSet.sppmPhotonsPerIter = 262144u;
        sppmSet.sppmInitialRadius = 0.045f;
        sppmSet.pixelFilter = PixelFilterType::kBox;
        sppmSet.filterRadius = 0.5f;

        WavefrontIntegrator sppmCw;
        sppmCw.Initialize(w, h);
        sppmCw.RenderSamples(resCw, cam, sppmSet, 24u);
        sppmCw.ResolveAOVs();
        std::vector<float> sppmRgb = sppmCw.Film().linearColor.DownloadVector();

        double meanSppmAll = 0.0;
        uint32_t badSppm = 0u;
        computeImageStats(sppmRgb, w, h, &meanSppmAll, &badSppm);
        TEST_ASSERT(badSppm == 0u, "SDS SPPM (CWBVH8) produced NaN/Inf pixels");

        auto regionStats = [&](const std::vector<float>& img, uint32_t x0, uint32_t y0, uint32_t x1,
                               uint32_t y1, float* outMean, float* outPeak) {
            double sum = 0.0;
            float peak = 0.0f;
            uint32_t cnt = 0u;
            for (uint32_t y = y0; y < y1; ++y) {
                for (uint32_t x = x0; x < x1; ++x) {
                    size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
                    float lum = Luminance(Vec3f(img[idx], img[idx + 1u], img[idx + 2u]));
                    sum += static_cast<double>(lum);
                    if (lum > peak) peak = lum;
                    ++cnt;
                }
            }
            *outMean = (cnt > 0u) ? static_cast<float>(sum / static_cast<double>(cnt)) : 0.0f;
            *outPeak = peak;
        };

        float ptPeak = 0.0f;
        regionStats(ptRgb, 41u, 41u, 55u, 55u, &sdsCausticMeanPt, &ptPeak);
        regionStats(sppmRgb, 41u, 41u, 55u, 55u, &sdsCausticMeanSppm, &sdsCausticPeak);

        float ambientPeak = 0.0f;
        regionStats(sppmRgb, 8u, 60u, 24u, 76u, &sdsFloorAmbient, &ambientPeak);

        TEST_ASSERT(sdsFloorAmbient > 0.2f,
                    "SDS scene outer floor should be brightly lit by direct point light");
        TEST_ASSERT(sdsCausticPeak > 2.5f * sdsFloorAmbient,
                    "SDS SPPM must focus a bright caustic peak (>2.5x floor ambient) in mirror");
        TEST_ASSERT(sdsCausticMeanSppm > 3.0f * std::max(0.05f, sdsCausticMeanPt),
                    "SDS SPPM caustic region must vastly exceed unidirectional PT (>3x)");

        std::vector<float> radii = sppmCw.SppmState().radius.DownloadVector();
        float centerRadius = radii[48u * w + 48u];
        TEST_ASSERT(centerRadius < sppmSet.sppmInitialRadius,
                    "SDS SPPM search radius at caustic center must shrink progressively");

        if (hasOptix) {
            SceneResource resOx;
            resOx.Build(sds, 0u, "", RayTraceBackend::kOptiX);
            WavefrontIntegrator sppmOx;
            sppmOx.Initialize(w, h);
            sppmOx.RenderSamples(resOx, cam, sppmSet, 24u);
            sppmOx.ResolveAOVs();
            std::vector<float> sppmOxRgb = sppmOx.Film().linearColor.DownloadVector();
            double meanOxAll = 0.0;
            uint32_t badOx = 0u;
            computeImageStats(sppmOxRgb, w, h, &meanOxAll, &badOx);
            TEST_ASSERT(badOx == 0u, "SDS SPPM (OptiX) produced NaN/Inf pixels");
            sdsOxRelDiff = static_cast<float>(std::fabs(meanOxAll - meanSppmAll) /
                                              std::max(1e-4, meanSppmAll));
            TEST_ASSERT(sdsOxRelDiff < 0.03f,
                        "SDS SPPM CWBVH8 vs OptiX mean luminance must match within < 3%");
        }
    }

    float chromaSpreadVar = 0.0f;
    float maxPixelChroma = 0.0f;
    {
        SceneData disp{};
        disp.name = "sppm_spectral_dispersion";
        disp.enableSky = false;

        uint32_t mFloor = disp.AddMaterial(MakeMatteMaterial(Vec3f(0.85f, 0.85f, 0.85f)));
        GpuMaterial dispGlass = MakeGlassMaterial(Vec3f(0.99f, 0.99f, 0.99f), 1.65f, 0.0f);
        dispGlass.dispersionAbbe = 12.0f;
        uint32_t mGlass = disp.AddMaterial(dispGlass);

        AddQuad(disp, {-2.5f, 0.0f, 2.5f}, {2.5f, 0.0f, 2.5f}, {2.5f, 0.0f, -2.5f},
                {-2.5f, 0.0f, -2.5f}, mFloor);
        AddSphere(disp, {0.0f, 0.45f, 0.0f}, 0.42f, mGlass, 48, 24);

        GpuPunctualLight pl{};
        pl.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        pl.position = Point3f(1.5f, 2.4f, 0.0f);
        pl.colorIntensity = Vec3f(110.0f, 110.0f, 110.0f);
        disp.punctualLights.push_back(pl);

        CameraParams& cam = disp.ActiveCamera();
        cam.position = Point3f(-0.35f, 2.1f, 1.35f);
        cam.lookAt = Point3f(-0.35f, 0.0f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 42.0f;

        const uint32_t w = 96u;
        const uint32_t h = 96u;
        SceneResource resCw;
        resCw.Build(disp, 0u, "", RayTraceBackend::kCWBVH8);

        RenderSettings specSet{};
        specSet.integrator = IntegratorType::kSppm;
        specSet.enableSpectral = true;
        specSet.maxDepth = 8;
        specSet.sppmPhotonsPerIter = 262144u;
        specSet.sppmInitialRadius = 0.04f;
        specSet.pixelFilter = PixelFilterType::kBox;
        specSet.filterRadius = 0.5f;

        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        integ.RenderSamples(resCw, cam, specSet, 20u);
        integ.ResolveAOVs();

        std::vector<float> rgb = integ.Film().linearColor.DownloadVector();
        double meanLum = 0.0;
        uint32_t bad = 0u;
        computeImageStats(rgb, w, h, &meanLum, &bad);
        TEST_ASSERT(bad == 0u, "Spectral SPPM produced NaN/Inf pixels");
        TEST_ASSERT(meanLum > 0.1, "Spectral SPPM render unexpectedly dark");

        std::vector<float> spreads;
        spreads.reserve(w * h);
        const size_t n = static_cast<size_t>(w) * h;
        for (size_t i = 0; i < n; ++i) {
            float r = rgb[i * 3u + 0u];
            float g = rgb[i * 3u + 1u];
            float b = rgb[i * 3u + 2u];
            float lum = Luminance(Vec3f(r, g, b));
            if (lum > 1.5f) {
                float sp = std::max({r, g, b}) - std::min({r, g, b});
                spreads.push_back(sp);
                if (sp > maxPixelChroma) maxPixelChroma = sp;
            }
        }
        TEST_ASSERT(spreads.size() >= 16u,
                    "Spectral SPPM should produce a bright dispersive caustic region");
        double meanSp = 0.0;
        for (float sp : spreads)
            meanSp += static_cast<double>(sp);
        meanSp /= static_cast<double>(spreads.size());
        double varSp = 0.0;
        for (float sp : spreads) {
            double d = static_cast<double>(sp) - meanSp;
            varSp += d * d;
        }
        chromaSpreadVar = static_cast<float>(varSp / static_cast<double>(spreads.size()));
        TEST_ASSERT(maxPixelChroma > 0.5f && chromaSpreadVar > 0.01f,
                    "Spectral SPPM dispersive caustic must show clear chromatic RGB separation");
    }

    {
        SceneData tpSc;
        tpSc.AddMaterial(MakeMatteMaterial(Vec3f(0.8f, 0.8f, 0.8f)));
        GpuMaterial prinGlass = MakePrincipledMaterial(Vec3f(1.0f, 1.0f, 1.0f), 0.001f, 0.0f);
        prinGlass.eta = 1.5f;
        GpuMaterialExt prinExt{};
        InitDefaultMaterialExt(&prinExt);
        prinExt.transmissionWeight = 1.0f;
        uint32_t prinGlassMat = tpSc.AddMaterial(prinGlass, &prinExt);

        AddQuad(tpSc, Point3f(-2.5f, 0.0f, -2.5f), Point3f(-2.5f, 0.0f, 2.5f),
                Point3f(2.5f, 0.0f, 2.5f), Point3f(2.5f, 0.0f, -2.5f), 0u);
        AddSphere(tpSc, Point3f(0.0f, 0.45f, 0.0f), 0.4f, prinGlassMat, 48, 24);

        GpuPunctualLight pl{};
        pl.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        pl.position = Point3f(0.0f, 3.0f, 0.0f);
        pl.colorIntensity = Vec3f(45.0f, 45.0f, 45.0f);
        tpSc.punctualLights.push_back(pl);

        CameraParams tpCam;
        tpCam.position = Point3f(0.0f, 1.4f, 2.4f);
        tpCam.lookAt = Point3f(0.0f, 0.15f, 0.0f);
        tpCam.up = Vec3f(0.0f, 1.0f, 0.0f);
        tpCam.vfovDeg = 42.0f;

        SceneResource tpRes;
        tpRes.Build(tpSc, 0u, "", RayTraceBackend::kCWBVH8);

        RenderSettings tpSet{};
        tpSet.integrator = IntegratorType::kSppm;
        tpSet.maxDepth = 8;
        tpSet.sppmPhotonsPerIter = 131072u;
        tpSet.sppmInitialRadius = 0.04f;
        tpSet.enableLightGroups = true;

        const uint32_t w = 64u, h = 64u;
        WavefrontIntegrator tpInteg;
        tpInteg.Initialize(w, h);
        tpInteg.RenderSamples(tpRes, tpCam, tpSet, 8u);
        tpInteg.ResolveAOVs();

        TEST_ASSERT(!tpInteg.Film().passBuffers.HasLightGroups() &&
                        !tpInteg.Film().passBuffers.HasLpe() &&
                        !tpInteg.Film().passBuffers.HasShadowCatcher(),
                    "SPPM must disable Light Groups, LPE, and Shadow Catcher pass buffers");
        std::vector<float> tpRgb = tpInteg.Film().linearColor.DownloadVector();
        double tpMean = 0.0;
        uint32_t tpBad = 0u;
        computeImageStats(tpRgb, w, h, &tpMean, &tpBad);
        TEST_ASSERT(tpBad == 0u && tpMean > 0.05,
                    "SPPM transmissive kPrincipled render had NaN/Inf or was unexpectedly dark");
        float peakLum = 0.0f;
        for (uint32_t y = 32u; y < 56u; ++y) {
            for (uint32_t x = 20u; x < 44u; ++x) {
                size_t b = (static_cast<size_t>(y) * w + x) * 3u;
                float lum = Luminance(Vec3f(tpRgb[b], tpRgb[b + 1], tpRgb[b + 2]));
                if (lum > peakLum) peakLum = lum;
            }
        }
        TEST_ASSERT(peakLum > 1.5f,
                    "SPPM transmissive kPrincipled sphere must focus a bright refractive caustic");
    }

    {
        SceneData denseSc;
        uint32_t mWhite = denseSc.AddMaterial(MakeMatteMaterial(Vec3f(0.8f, 0.8f, 0.8f)));
        AddQuad(denseSc, Point3f(-0.45f, 0.0f, -0.45f), Point3f(-0.45f, 0.0f, 0.45f),
                Point3f(0.45f, 0.0f, 0.45f), Point3f(0.45f, 0.0f, -0.45f), mWhite);
        AddQuad(denseSc, Point3f(-1.5f, 1.5f, -1.5f), Point3f(1.5f, 1.5f, -1.5f),
                Point3f(1.5f, 1.5f, 1.5f), Point3f(-1.5f, 1.5f, 1.5f), mWhite);
        AddQuad(denseSc, Point3f(-1.5f, 0.0f, -1.5f), Point3f(-1.5f, 1.5f, -1.5f),
                Point3f(1.5f, 1.5f, -1.5f), Point3f(1.5f, 0.0f, -1.5f), mWhite);
        GpuPunctualLight dpl{};
        dpl.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        dpl.position = Point3f(0.0f, 1.15f, -1.0f);
        dpl.colorIntensity = Vec3f(45.0f, 45.0f, 45.0f);
        denseSc.punctualLights.push_back(dpl);

        CameraParams denseCam;
        denseCam.position = Point3f(0.0f, 0.85f, 0.0f);
        denseCam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        denseCam.up = Vec3f(0.0f, 0.0f, -1.0f);
        denseCam.vfovDeg = 45.0f;

        const uint32_t dw = 64u, dh = 64u;
        SceneResource denseRes;
        denseRes.Build(denseSc, 0u, "", RayTraceBackend::kCWBVH8);

        RenderSettings denseSet{};
        denseSet.integrator = IntegratorType::kSppm;
        denseSet.maxDepth = 6;
        denseSet.sppmPhotonsPerIter = 65536u;
        denseSet.sppmInitialRadius = 0.45f;
        denseSet.pixelFilter = PixelFilterType::kBox;
        denseSet.filterRadius = 0.5f;

        WavefrontIntegrator denseInteg;
        denseInteg.Initialize(dw, dh);
        denseInteg.RenderSamples(denseRes, denseCam, denseSet, 4u);
        denseInteg.ResolveAOVs();

        std::vector<float> denseInd = denseInteg.Film().linearIndirect.DownloadVector();
        double indSum = 0.0;
        uint32_t zeroPixels = 0u;
        const size_t totalDensePix = static_cast<size_t>(dw) * dh;
        for (size_t i = 0; i < totalDensePix; ++i) {
            float lum =
                Luminance(Vec3f(denseInd[i * 3u], denseInd[i * 3u + 1u], denseInd[i * 3u + 2u]));
            TEST_ASSERT(std::isfinite(lum), "Dense-bucket SPPM produced NaN/Inf");
            indSum += static_cast<double>(lum);
            if (lum <= 1e-4f) ++zeroPixels;
        }
        double indMean = indSum / static_cast<double>(totalDensePix);
        TEST_ASSERT(indMean > 0.05 && zeroPixels == 0u,
                    "Dense-bucket SPPM (>512 VPs in one cell) must splat every visible point "
                    "without bucket-walk truncation");
    }

    float alphaDetCwRmse = 0.0f;
    float alphaDetOxRmse = 0.0f;
    {
        SceneData abSc{};
        abSc.name = "sppm_alpha_blend_determinism";
        abSc.enableSky = false;
        uint32_t mWall = abSc.AddMaterial(MakeMatteMaterial(Vec3f(0.82f, 0.82f, 0.82f)));
        GpuMaterial alphaMat = MakeMatteMaterial(Vec3f(0.85f, 0.45f, 0.15f));
        alphaMat.flags |= kMatFlagAlphaBlend;
        alphaMat.opacity = 0.5f;
        uint32_t mAlpha = abSc.AddMaterial(alphaMat);
        AddQuad(abSc, Point3f(-1.5f, 0.0f, -1.5f), Point3f(-1.5f, 0.0f, 1.5f),
                Point3f(1.5f, 0.0f, 1.5f), Point3f(1.5f, 0.0f, -1.5f), mWall);
        AddQuad(abSc, Point3f(-1.5f, 2.0f, -1.5f), Point3f(1.5f, 2.0f, -1.5f),
                Point3f(1.5f, 2.0f, 1.5f), Point3f(-1.5f, 2.0f, 1.5f), mWall);
        AddQuad(abSc, Point3f(-1.4f, 0.9f, -1.4f), Point3f(-1.4f, 0.9f, 1.4f),
                Point3f(1.4f, 0.9f, 1.4f), Point3f(1.4f, 0.9f, -1.4f), mAlpha);
        GpuPunctualLight apl{};
        apl.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        apl.position = Point3f(0.0f, 1.75f, -0.2f);
        apl.colorIntensity = Vec3f(35.0f, 35.0f, 35.0f);
        abSc.punctualLights.push_back(apl);

        CameraParams abCam;
        abCam.position = Point3f(0.0f, 0.45f, 1.4f);
        abCam.lookAt = Point3f(0.0f, 0.55f, -0.5f);
        abCam.up = Vec3f(0.0f, 1.0f, 0.0f);
        abCam.vfovDeg = 55.0f;

        RenderSettings abSet{};
        abSet.integrator = IntegratorType::kSppm;
        abSet.maxDepth = 6;
        abSet.sppmPhotonsPerIter = 32768u;
        abSet.sppmInitialRadius = 0.08f;
        abSet.pixelFilter = PixelFilterType::kBox;
        abSet.filterRadius = 0.5f;

        auto checkAlphaDet = [&](RayTraceBackend backend, float* outRmse) {
            SceneResource res;
            res.Build(abSc, 0u, "", backend);
            double lum = 0.0;
            uint32_t bad = 0u;
            *outRmse = repeatRmse(res, abCam, abSet, 64u, 64u, 4u, &lum, &bad);
            return bad == 0u && lum > 0.01 && *outRmse <= 1e-4f;
        };
        TEST_ASSERT(checkAlphaDet(RayTraceBackend::kCWBVH8, &alphaDetCwRmse),
                    "Alpha-blend SPPM (CWBVH8) repeat runs must be finite, lit, and deterministic");
        if (hasOptix) {
            TEST_ASSERT(
                checkAlphaDet(RayTraceBackend::kOptiX, &alphaDetOxRmse),
                "Alpha-blend SPPM (OptiX) repeat runs must be finite, lit, and deterministic");
        }
    }

    MaskMetrics pmCw{};
    float pmRelErr = 0.0f;
    float pmOxErr = 0.0f;
    {
        SceneData pmSc{};
        pmSc.name = "sppm_punctual_glossy_metal";
        pmSc.enableSky = false;
        uint32_t mFloor = pmSc.AddMaterial(MakeMatteMaterial(Vec3f(0.22f, 0.22f, 0.22f)));
        uint32_t mMetal = pmSc.AddMaterial(
            MakeMetalMaterial(Vec3f(0.18f, 0.42f, 1.37f), Vec3f(3.42f, 2.35f, 1.77f), 0.12f));
        AddQuad(pmSc, Point3f(-3.0f, 0.0f, 3.0f), Point3f(3.0f, 0.0f, 3.0f),
                Point3f(3.0f, 0.0f, -3.0f), Point3f(-3.0f, 0.0f, -3.0f), mFloor);
        AddSphere(pmSc, Point3f(0.0f, 0.5f, 0.0f), 0.5f, mMetal, 48, 24);
        GpuPunctualLight ppl{};
        ppl.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        ppl.position = Point3f(0.6f, 2.4f, 1.6f);
        ppl.colorIntensity = Vec3f(60.0f, 60.0f, 60.0f);
        pmSc.punctualLights.push_back(ppl);

        CameraParams pmCam{};
        pmCam.position = Point3f(0.0f, 1.15f, 2.35f);
        pmCam.lookAt = Point3f(0.0f, 0.45f, 0.0f);
        pmCam.up = Vec3f(0.0f, 1.0f, 0.0f);
        pmCam.vfovDeg = 42.0f;

        RenderSettings pmPtSet{};
        pmPtSet.integrator = IntegratorType::kPath;
        pmPtSet.maxDepth = 8;
        pmPtSet.pixelFilter = PixelFilterType::kBox;
        pmPtSet.filterRadius = 0.5f;

        RenderSettings pmSppmSet = pmPtSet;
        pmSppmSet.integrator = IntegratorType::kSppm;
        pmSppmSet.sppmPhotonsPerIter = 65536u;
        pmSppmSet.sppmInitialRadius = 0.05f;

        SceneResource pmResCw;
        pmResCw.Build(pmSc, 0u, "", RayTraceBackend::kCWBVH8);
        std::vector<uint32_t> pmObjIds;
        GpuRenderExtras pmExtras{};
        pmExtras.objectId = &pmObjIds;
        std::vector<float> pmPtRgb =
            RenderResourceLinear(pmResCw, pmCam, pmPtSet, 64u, 64u, 64u, nullptr, &pmExtras);
        std::vector<float> pmSppmCwRgb =
            RenderResourceLinear(pmResCw, pmCam, pmSppmSet, 64u, 64u, 32u);
        double pmLum = 0.0;
        uint32_t pmBad = 0u;
        computeImageStats(pmSppmCwRgb, 64u, 64u, &pmLum, &pmBad);
        TEST_ASSERT(pmBad == 0u, "Punctual-metal SPPM (CWBVH8) produced NaN/Inf pixels");

        pmCw = measureMask(pmSppmCwRgb, pmPtRgb, pmObjIds, mMetal + 1u, 64u, 64u);
        pmRelErr = static_cast<float>(std::fabs(pmCw.meanLum - pmCw.refMeanLum) /
                                      std::max(1e-4, pmCw.refMeanLum));
        TEST_ASSERT(pmCw.count >= 200u && pmCw.refMeanLum > 0.25 && pmCw.meanLum > 0.25,
                    "Punctual-metal SPPM sphere must preserve direct delta point-light highlight");
        TEST_ASSERT(pmRelErr < 0.15f,
                    "Punctual-metal SPPM sphere mean luminance must match PT within < 15%");

        if (hasOptix) {
            SceneResource pmResOx;
            pmResOx.Build(pmSc, 0u, "", RayTraceBackend::kOptiX);
            std::vector<float> pmSppmOxRgb =
                RenderResourceLinear(pmResOx, pmCam, pmSppmSet, 64u, 64u, 32u);
            computeImageStats(pmSppmOxRgb, 64u, 64u, &pmLum, &pmBad);
            TEST_ASSERT(pmBad == 0u, "Punctual-metal SPPM (OptiX) produced NaN/Inf pixels");
            MaskMetrics pmOx = measureMask(pmSppmOxRgb, pmPtRgb, pmObjIds, mMetal + 1u, 64u, 64u);
            pmOxErr = static_cast<float>(std::fabs(pmOx.meanLum - pmCw.meanLum) /
                                         std::max(1e-4, pmCw.meanLum));
            TEST_ASSERT(
                pmOxErr < 0.05f,
                "Punctual-metal SPPM CWBVH8 vs OptiX sphere mean luminance must match within < 5%");
        }
    }

    std::printf("[PASS] TestP41SppmSdsCausticsGpuOracle "
                "(cornellPt=%.4f sppmCw=%.4f relErr=%.2f%% oxErr=%.2f%% | "
                "gold[rmse=%.4f oxRmse=%.4f lap=%.4f/%.4f] | "
                "punctualMetal[pt=%.4f sppm=%.4f relErr=%.2f%% oxErr=%.2f%%] | "
                "det[cornell=%.2e/%.2e alpha=%.2e/%.2e] | "
                "sdsPeak=%.2f amb=%.2f sppmMean=%.2f ptMean=%.2f oxDiff=%.2f%% | "
                "dispMaxChroma=%.2f chromaVar=%.4f)\n",
                meanPt, meanSppmCw, cornellRelErr * 100.0f, cornellOxErr * 100.0f, goldCw.rgbRmse,
                goldOxRmse, goldCw.lapRms, goldCw.refLapRms, pmCw.refMeanLum, pmCw.meanLum,
                pmRelErr * 100.0f, pmOxErr * 100.0f, cornellDetCwRmse, cornellDetOxRmse,
                alphaDetCwRmse, alphaDetOxRmse, sdsCausticPeak, sdsFloorAmbient, sdsCausticMeanSppm,
                sdsCausticMeanPt, sdsOxRelDiff * 100.0f, maxPixelChroma, chromaSpreadVar);
    return true;
}

bool TestP42BloomColorMgmtAndAlphaGpuOracle() {
    auto rgbaRmse = [](const std::vector<uchar4>& a, const std::vector<uchar4>& b) -> float {
        if (a.size() != b.size() || a.empty()) return 1.0f;
        double sumSq = 0.0;
        for (size_t i = 0u; i < a.size(); ++i) {
            const double dr = (static_cast<double>(a[i].x) - static_cast<double>(b[i].x)) / 255.0;
            const double dg = (static_cast<double>(a[i].y) - static_cast<double>(b[i].y)) / 255.0;
            const double db = (static_cast<double>(a[i].z) - static_cast<double>(b[i].z)) / 255.0;
            sumSq += dr * dr + dg * dg + db * db;
        }
        return static_cast<float>(std::sqrt(sumSq / static_cast<double>(a.size() * 3u)));
    };

    auto roiRgbaLuma = [](const std::vector<uchar4>& img, uint32_t w, uint32_t x0, uint32_t y0,
                          uint32_t x1, uint32_t y1) -> float {
        double sum = 0.0;
        uint32_t count = 0u;
        for (uint32_t y = y0; y < y1; ++y) {
            for (uint32_t x = x0; x < x1; ++x) {
                const uchar4 p = img[static_cast<size_t>(y) * w + x];
                const double r = static_cast<double>(p.x) / 255.0;
                const double g = static_cast<double>(p.y) / 255.0;
                const double b = static_cast<double>(p.z) / 255.0;
                sum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
                ++count;
            }
        }
        return (count > 0u) ? static_cast<float>(sum / static_cast<double>(count)) : 0.0f;
    };

    auto tonemapRgba8 = [](WavefrontIntegrator& integ, const RenderSettings& set, uint32_t w,
                           uint32_t h) -> std::vector<uchar4> {
        DeviceBuffer<uchar4> dOut(static_cast<size_t>(w) * h);
        integ.TonemapToRGBA8(dOut.Data(), set, false);
        return dOut.DownloadVector();
    };

    float bloomHaloDelta = 0.0f;
    float resIndepRelDiff = 0.0f;
    float tiledParityRmse = 1.0f;
    float bakeMaxFormulaErr = 1.0f;
    float postExpDarkHalo = 0.0f;
    float softKneeDarkHalo = 0.0f;

    {
        SceneData halfSc;
        uint32_t mBlack = halfSc.AddMaterial(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(halfSc, Point3f(-2.0f, -2.0f, -2.0f), Point3f(0.0f, -2.0f, -2.0f),
                Point3f(0.0f, 2.0f, -2.0f), Point3f(-2.0f, 2.0f, -2.0f), mBlack,
                Vec3f(0.6f, 0.6f, 0.6f));
        AddQuad(halfSc, Point3f(0.0f, -2.0f, -2.0f), Point3f(2.0f, -2.0f, -2.0f),
                Point3f(2.0f, 2.0f, -2.0f), Point3f(0.0f, 2.0f, -2.0f), mBlack, Vec3f(0.0f));

        CameraParams halfCam{};
        halfCam.position = Point3f(0.0f, 0.0f, 0.0f);
        halfCam.lookAt = Point3f(0.0f, 0.0f, -2.0f);
        halfCam.up = Vec3f(0.0f, 1.0f, 0.0f);
        halfCam.vfovDeg = 55.0f;

        SceneResource halfRes;
        halfRes.Build(halfSc, 0u, "", RayTraceBackend::kAuto);

        constexpr uint32_t kW = 128u;
        constexpr uint32_t kH = 128u;
        RenderSettings set{};
        set.maxDepth = 2;
        set.pixelFilter = PixelFilterType::kBox;
        set.filterRadius = 0.5f;
        set.tonemap = TonemapMode::kLinearClamp;

        WavefrontIntegrator integ;
        integ.Initialize(kW, kH);
        integ.RenderSamples(halfRes, halfCam, set, 4u);
        integ.ResolveAOVs();

        RenderSettings exp0Set = set;
        exp0Set.exposure = 0.0f;
        exp0Set.bloomStrength = 0.8f;
        exp0Set.bloomThreshold = 1.5f;
        exp0Set.bloomKnee = 0.0f;
        exp0Set.bloomRadius = 1.0f;
        exp0Set.bloomScatter = 0.7f;
        const std::vector<uchar4> exp0Img = tonemapRgba8(integ, exp0Set, kW, kH);
        const float darkLumExp0 = roiRgbaLuma(exp0Img, kW, 72u, 16u, 112u, 112u);

        RenderSettings exp2Set = exp0Set;
        exp2Set.exposure = 2.0f;
        const std::vector<uchar4> exp2Img = tonemapRgba8(integ, exp2Set, kW, kH);
        postExpDarkHalo = roiRgbaLuma(exp2Img, kW, 72u, 16u, 112u, 112u);
        TEST_ASSERT(darkLumExp0 < 1e-4f && postExpDarkHalo > 0.03f,
                    "Post-exposure bloom did not remain zero at 0EV and activate at +2EV");

        RenderSettings hardKneeSet = set;
        hardKneeSet.exposure = 0.0f;
        hardKneeSet.bloomStrength = 1.0f;
        hardKneeSet.bloomThreshold = 0.8f;
        hardKneeSet.bloomKnee = 0.0f;
        const std::vector<uchar4> hardKneeImg = tonemapRgba8(integ, hardKneeSet, kW, kH);
        const float hardKneeDarkLum = roiRgbaLuma(hardKneeImg, kW, 72u, 16u, 112u, 112u);

        RenderSettings softKneeSet = hardKneeSet;
        softKneeSet.bloomKnee = 0.8f;
        const std::vector<uchar4> softKneeImg = tonemapRgba8(integ, softKneeSet, kW, kH);
        softKneeDarkHalo = roiRgbaLuma(softKneeImg, kW, 72u, 16u, 112u, 112u);
        TEST_ASSERT(hardKneeDarkLum < 1e-4f && softKneeDarkHalo > 0.015f,
                    "Bloom soft knee did not activate smoothly below threshold");
    }

    SceneData cornellSc = CreateBuiltinScene(BuiltinSceneId::kCornell);
    CameraParams cornellCam = cornellSc.ActiveCamera();
    SceneResource cornellRes;
    cornellRes.Build(cornellSc, 0u, "", RayTraceBackend::kAuto);

    constexpr uint32_t kW128 = 128u;
    constexpr uint32_t kH128 = 128u;
    constexpr uint32_t kW256 = 256u;
    constexpr uint32_t kH256 = 256u;

    RenderSettings cornellBase{};
    cornellBase.maxDepth = 4;
    cornellBase.pixelFilter = PixelFilterType::kBox;
    cornellBase.filterRadius = 0.5f;
    cornellBase.tonemap = TonemapMode::kACES;

    WavefrontIntegrator integ128;
    integ128.Initialize(kW128, kH128);
    integ128.RenderSamples(cornellRes, cornellCam, cornellBase, 16u);
    integ128.ResolveAOVs();

    WavefrontIntegrator integ256;
    integ256.Initialize(kW256, kH256);
    integ256.RenderSamples(cornellRes, cornellCam, cornellBase, 16u);
    integ256.ResolveAOVs();

    RenderSettings bloomSet = cornellBase;
    bloomSet.bloomStrength = 0.5f;
    bloomSet.bloomThreshold = 1.2f;
    bloomSet.bloomKnee = 0.5f;
    bloomSet.bloomRadius = 1.0f;
    bloomSet.bloomScatter = 0.7f;

    const std::vector<uchar4> noBloomRgba = tonemapRgba8(integ128, cornellBase, kW128, kH128);
    const std::vector<uchar4> bloomRgba = tonemapRgba8(integ128, bloomSet, kW128, kH128);
    const float upperNoBloom = roiRgbaLuma(noBloomRgba, kW128, 16u, 8u, 112u, 44u);
    const float upperBloom = roiRgbaLuma(bloomRgba, kW128, 16u, 8u, 112u, 44u);
    bloomHaloDelta = upperBloom - upperNoBloom;
    TEST_ASSERT(bloomHaloDelta > 0.02f,
                "Mipmap bloom did not brighten upper ceiling halo around Cornell area light");

    const std::vector<float> rawLin128 = integ128.Film().linearColor.DownloadVector();
    const std::vector<float> rawLin256 = integ256.Film().linearColor.DownloadVector();
    auto meanUpperBloomEnergy = [](WavefrontIntegrator& integ, const std::vector<float>& raw,
                                   const RenderSettings& set, uint32_t w, uint32_t h) -> float {
        DeviceBuffer<float> dBaked(static_cast<size_t>(w) * h * 3u);
        integ.BakeBloomToLinearAsync(dBaked, set, false);
        CUDA_CHECK(cudaStreamSynchronize(integ.Stream()));
        const std::vector<float> baked = dBaked.DownloadVector();
        double sum = 0.0;
        uint32_t count = 0u;
        for (uint32_t y = 0u; y < h / 2u; ++y) {
            for (uint32_t x = 0u; x < w; ++x) {
                const size_t base = (static_cast<size_t>(y) * w + x) * 3u;
                const Vec3f diff(baked[base + 0u] - raw[base + 0u],
                                 baked[base + 1u] - raw[base + 1u],
                                 baked[base + 2u] - raw[base + 2u]);
                sum += static_cast<double>(Luminance(diff));
                ++count;
            }
        }
        return static_cast<float>(sum / static_cast<double>(count));
    };
    const float bloomEnergy128 = meanUpperBloomEnergy(integ128, rawLin128, bloomSet, kW128, kH128);
    const float bloomEnergy256 = meanUpperBloomEnergy(integ256, rawLin256, bloomSet, kW256, kH256);
    resIndepRelDiff = fabsf(bloomEnergy256 - bloomEnergy128) / fmaxf(1e-5f, bloomEnergy128);
    TEST_ASSERT(bloomEnergy128 > 0.05f && bloomEnergy256 > 0.05f && resIndepRelDiff < 0.35f,
                "Mipmap bloom energy was not resolution-independent between 128x128 and 256x256");

    {
        RenderSettings tiledSet = bloomSet;
        tiledSet.tonemap = TonemapMode::kAgX;
        tiledSet.colorMgmt.agxLook = AgXLook::kPunchy;
        tiledSet.colorMgmt.whiteBalanceTempK = 5200.0f;
        tiledSet.colorMgmt.contrast = 1.15f;
        tiledSet.colorMgmt.saturation = 1.20f;

        const std::vector<uchar4> fullRef = tonemapRgba8(integ128, tiledSet, kW128, kH128);
        DeviceBuffer<uchar4> dTiled(static_cast<size_t>(kW128) * kH128);
        dTiled.ZeroAsync(integ128.Stream());
        const RenderTile tiles[4] = {
            {0u, 0u, 64u, 64u},
            {64u, 0u, 64u, 64u},
            {0u, 64u, 64u, 64u},
            {64u, 64u, 64u, 64u},
        };
        for (const RenderTile& t : tiles) {
            integ128.TonemapTileToRGBA8Async(dTiled.Data(), t, tiledSet, false);
        }
        CUDA_CHECK(cudaStreamSynchronize(integ128.Stream()));
        const std::vector<uchar4> tiledOut = dTiled.DownloadVector();
        tiledParityRmse = rgbaRmse(fullRef, tiledOut);
        TEST_ASSERT(tiledParityRmse == 0.0f,
                    "Tier 3 TonemapTileToRGBA8Async did not exactly match TonemapToRGBA8Async");
    }

    {
        RenderSettings bakeSet = bloomSet;
        bakeSet.exposure = 1.0f;
        bakeSet.bloomStrength = 0.5f;

        DeviceBuffer<float> dBaked(static_cast<size_t>(kW128) * kH128 * 3u);
        integ128.BakeBloomToLinearAsync(dBaked, bakeSet, false);
        const float* dBloomMip0 = integ128.ComputeBloomAsync(bakeSet, false);
        TEST_ASSERT(dBloomMip0 != nullptr, "ComputeBloomAsync returned null when bloom active");
        CUDA_CHECK(cudaStreamSynchronize(integ128.Stream()));

        const std::vector<float> rawLin = integ128.Film().linearColor.DownloadVector();
        const std::vector<float> bakedLin = dBaked.DownloadVector();
        std::vector<float> bloomHost(static_cast<size_t>(kW128) * kH128 * 3u, 0.0f);
        CUDA_CHECK(cudaMemcpy(bloomHost.data(), dBloomMip0, bloomHost.size() * sizeof(float),
                              cudaMemcpyDeviceToHost));

        const float scale = bakeSet.bloomStrength * exp2f(-bakeSet.exposure);
        bakeMaxFormulaErr = 0.0f;
        double rawUpper = 0.0;
        double bakedUpper = 0.0;
        for (size_t i = 0u; i < bakedLin.size(); ++i) {
            TEST_ASSERT(std::isfinite(bakedLin[i]), "BakeBloomToLinearAsync emitted NaN/Inf");
            const float expected = fmaxf(0.0f, rawLin[i] + bloomHost[i] * scale);
            bakeMaxFormulaErr = fmaxf(bakeMaxFormulaErr, fabsf(bakedLin[i] - expected));
        }
        for (uint32_t y = 8u; y < 44u; ++y) {
            for (uint32_t x = 16u; x < 112u; ++x) {
                const size_t b = (static_cast<size_t>(y) * kW128 + x) * 3u;
                rawUpper += Luminance(Vec3f(rawLin[b], rawLin[b + 1u], rawLin[b + 2u]));
                bakedUpper += Luminance(Vec3f(bakedLin[b], bakedLin[b + 1u], bakedLin[b + 2u]));
            }
        }
        const float haloGain =
            static_cast<float>((bakedUpper - rawUpper) / static_cast<double>(36u * 96u));
        TEST_ASSERT(bakeMaxFormulaErr < 1e-4f && haloGain > 0.05f,
                    "Bloom EXR bake deviated from linear + bloom * strength * 2^-exposure");
    }

    float agxPunchyRmse = 0.0f;
    float agxGoldenRmse = 0.0f;
    float ocioMeanAbsErr = 1.0f;
    float cubeSwapRmse = 1.0f;
    float rgba16MaxDiff = 1.0f;
    {
        RenderSettings agxNone = cornellBase;
        agxNone.tonemap = TonemapMode::kAgX;
        agxNone.colorMgmt.agxLook = AgXLook::kNone;
        RenderSettings agxPunchy = agxNone;
        agxPunchy.colorMgmt.agxLook = AgXLook::kPunchy;
        RenderSettings agxGolden = agxNone;
        agxGolden.colorMgmt.agxLook = AgXLook::kGolden;

        const std::vector<uchar4> imgNone = tonemapRgba8(integ128, agxNone, kW128, kH128);
        const std::vector<uchar4> imgPunchy = tonemapRgba8(integ128, agxPunchy, kW128, kH128);
        const std::vector<uchar4> imgGolden = tonemapRgba8(integ128, agxGolden, kW128, kH128);
        agxPunchyRmse = rgbaRmse(imgNone, imgPunchy);
        agxGoldenRmse = rgbaRmse(imgNone, imgGolden);
        const float punchyVsGolden = rgbaRmse(imgPunchy, imgGolden);
        TEST_ASSERT(agxPunchyRmse > 0.02f && agxGoldenRmse > 0.02f && punchyVsGolden > 0.02f,
                    "GPU AgX looks (kNone/kPunchy/kGolden) did not produce distinct outputs");

        auto meanRbRatio = [](const std::vector<uchar4>& img) -> float {
            double sumR = 0.0;
            double sumB = 0.0;
            for (const uchar4& p : img) {
                sumR += static_cast<double>(p.x);
                sumB += static_cast<double>(p.z);
            }
            return static_cast<float>(sumR / fmax(1.0, sumB));
        };
        RenderSettings wb6500 = cornellBase;
        RenderSettings wb4000 = cornellBase;
        wb4000.colorMgmt.whiteBalanceTempK = 4000.0f;
        RenderSettings wb9000 = cornellBase;
        wb9000.colorMgmt.whiteBalanceTempK = 9000.0f;

        const float rb6500 = meanRbRatio(tonemapRgba8(integ128, wb6500, kW128, kH128));
        const float rb4000 = meanRbRatio(tonemapRgba8(integ128, wb4000, kW128, kH128));
        const float rb9000 = meanRbRatio(tonemapRgba8(integ128, wb9000, kW128, kH128));
        TEST_ASSERT(rb4000 < rb6500 - 0.10f && rb9000 > rb6500 + 0.10f,
                    "GPU Bradford white balance 4000K/9000K did not shift R/B in opposite ways");

        RenderSettings spAces = cornellBase;
        spAces.colorMgmt.outputColorSpace = ColorSpace::kACEScg;
        RenderSettings sp2020 = cornellBase;
        sp2020.colorMgmt.outputColorSpace = ColorSpace::kRec2020;
        RenderSettings spP3 = cornellBase;
        spP3.colorMgmt.outputColorSpace = ColorSpace::kDisplayP3;

        const std::vector<uchar4> imgSrgb = tonemapRgba8(integ128, cornellBase, kW128, kH128);
        const std::vector<uchar4> imgAces = tonemapRgba8(integ128, spAces, kW128, kH128);
        const std::vector<uchar4> img2020 = tonemapRgba8(integ128, sp2020, kW128, kH128);
        const std::vector<uchar4> imgP3 = tonemapRgba8(integ128, spP3, kW128, kH128);

        TEST_ASSERT(rgbaRmse(imgSrgb, imgAces) > 0.015f && rgbaRmse(imgSrgb, img2020) > 0.015f &&
                        rgbaRmse(imgSrgb, imgP3) > 0.015f && rgbaRmse(imgAces, imgP3) > 0.015f,
                    "GPU wide-gamut output spaces did not produce distinct chromatic transforms");

        RenderSettings ocioSet = cornellBase;
        ocioSet.colorMgmt.ocioConfig = "builtin://cg";
        ocioSet.colorMgmt.lutIntensity = 1.0f;
        const std::vector<uchar4> ocioGpu = tonemapRgba8(integ128, ocioSet, kW128, kH128);

        std::vector<float> cpuRgb = integ128.Film().linearColor.DownloadVector();
        std::string ocioErr;
        const size_t pixCount = static_cast<size_t>(kW128) * kH128;
        TEST_ASSERT(ApplyOcioCpuDirect(ocioSet.colorMgmt, cpuRgb.data(), pixCount, &ocioErr),
                    ocioErr.c_str());

        double absErrSum = 0.0;
        for (size_t i = 0u; i < pixCount; ++i) {
            const float gpuR = static_cast<float>(ocioGpu[i].x) / 255.0f;
            const float gpuG = static_cast<float>(ocioGpu[i].y) / 255.0f;
            const float gpuB = static_cast<float>(ocioGpu[i].z) / 255.0f;
            const float cpuR = Clamp(cpuRgb[i * 3u + 0u], 0.0f, 1.0f);
            const float cpuG = Clamp(cpuRgb[i * 3u + 1u], 0.0f, 1.0f);
            const float cpuB = Clamp(cpuRgb[i * 3u + 2u], 0.0f, 1.0f);
            absErrSum += fabs(static_cast<double>(gpuR - cpuR)) +
                         fabs(static_cast<double>(gpuG - cpuG)) +
                         fabs(static_cast<double>(gpuB - cpuB));
        }
        ocioMeanAbsErr = static_cast<float>(absErrSum / static_cast<double>(pixCount * 3u));
        TEST_ASSERT(ocioMeanAbsErr < 0.015f,
                    "GPU OCIO builtin://cg tex3D LUT differed from CPU ApplyOcioCpuDirect");

        const std::string swapCubePath =
            (std::filesystem::temp_directory_path() / "momonga_p42_gpu_rb_swap.cube").string();
        TempFileGuard swapCubeGuard(swapCubePath);
        {
            constexpr uint32_t kN = 9u;
            std::ofstream ofs(swapCubePath, std::ios::binary);
            TEST_ASSERT(ofs.good(), "Failed to create temporary R/B swap .cube LUT");
            ofs << "TITLE \"Momonga GPU RB Swap\"\n"
                << "LUT_3D_SIZE 9\n"
                << "DOMAIN_MIN 0.0 0.0 0.0\n"
                << "DOMAIN_MAX 1.0 1.0 1.0\n";
            char line[96] = {};
            for (uint32_t bi = 0u; bi < kN; ++bi) {
                const float bf = static_cast<float>(bi) / static_cast<float>(kN - 1u);
                for (uint32_t gi = 0u; gi < kN; ++gi) {
                    const float gf = static_cast<float>(gi) / static_cast<float>(kN - 1u);
                    for (uint32_t ri = 0u; ri < kN; ++ri) {
                        const float rf = static_cast<float>(ri) / static_cast<float>(kN - 1u);
                        std::snprintf(line, sizeof(line), "%.6f %.6f %.6f\n", bf, gf, rf);
                        ofs << line;
                    }
                }
            }
            TEST_ASSERT(ofs.good(), "Failed writing temporary R/B swap .cube LUT");
        }

        RenderSettings cubeSet = cornellBase;
        cubeSet.colorMgmt.lutPath = swapCubePath;
        cubeSet.colorMgmt.lutIntensity = 1.0f;
        const std::vector<uchar4> swapGpu = tonemapRgba8(integ128, cubeSet, kW128, kH128);
        std::vector<uchar4> expectedSwap = imgSrgb;
        for (uchar4& p : expectedSwap) {
            std::swap(p.x, p.z);
        }
        cubeSwapRmse = rgbaRmse(swapGpu, expectedSwap);
        const float origVsSwap = rgbaRmse(swapGpu, imgSrgb);
        TEST_ASSERT(cubeSwapRmse < 0.01f && origVsSwap > 0.05f,
                    "GPU .cube 3D LUT did not accurately swap R and B channels");

        DeviceBuffer<ushort4> dOut16(pixCount);
        integ128.TonemapToRGBA16Async(dOut16.Data(), kW128, kH128, cornellBase, false);
        CUDA_CHECK(cudaStreamSynchronize(integ128.Stream()));
        const std::vector<ushort4> img16 = dOut16.DownloadVector();

        rgba16MaxDiff = 0.0f;
        uint32_t fineCodes = 0u;
        for (size_t i = 0u; i < pixCount; ++i) {
            const float r8 = static_cast<float>(imgSrgb[i].x) / 255.0f;
            const float g8 = static_cast<float>(imgSrgb[i].y) / 255.0f;
            const float b8 = static_cast<float>(imgSrgb[i].z) / 255.0f;
            const float r16 = static_cast<float>(img16[i].x) / 65535.0f;
            const float g16 = static_cast<float>(img16[i].y) / 65535.0f;
            const float b16 = static_cast<float>(img16[i].z) / 65535.0f;
            rgba16MaxDiff = fmaxf(rgba16MaxDiff, fabsf(r16 - r8));
            rgba16MaxDiff = fmaxf(rgba16MaxDiff, fabsf(g16 - g8));
            rgba16MaxDiff = fmaxf(rgba16MaxDiff, fabsf(b16 - b8));
            TEST_ASSERT(img16[i].w == 65535u, "Opaque RGBA16 alpha must be 65535");
            if ((img16[i].x % 257u) != 0u || (img16[i].y % 257u) != 0u ||
                (img16[i].z % 257u) != 0u) {
                ++fineCodes;
            }
        }
        TEST_ASSERT(
            rgba16MaxDiff <= (1.0f / 255.0f) + 1e-4f && fineCodes > pixCount / 2u,
            "TonemapToRGBA16Async did not match RGBA8 quantization or preserve 16-bit precision");
    }

    float fgLitLuma = 0.0f;
    {
        SceneData skySc;
        skySc.enableSky = true;
        skySc.skyIntensity = 1.5f;
        uint32_t mWhite = skySc.AddMaterial(MakeMatteMaterial(Vec3f(0.8f, 0.8f, 0.8f)));
        AddSphere(skySc, Point3f(0.0f, 0.0f, -2.5f), 0.65f, mWhite, 32, 24);

        CameraParams skyCam{};
        skyCam.position = Point3f(0.0f, 0.0f, 0.0f);
        skyCam.lookAt = Point3f(0.0f, 0.0f, -2.5f);
        skyCam.up = Vec3f(0.0f, 1.0f, 0.0f);
        skyCam.vfovDeg = 55.0f;

        SceneResource skyRes;
        skyRes.Build(skySc, 0u, "", RayTraceBackend::kAuto);

        constexpr uint32_t kW = 64u;
        constexpr uint32_t kH = 64u;
        RenderSettings opaqueSet{};
        opaqueSet.maxDepth = 4;
        opaqueSet.pixelFilter = PixelFilterType::kBox;
        opaqueSet.filterRadius = 0.5f;
        opaqueSet.transparentBackground = false;

        WavefrontIntegrator opaqueInteg;
        opaqueInteg.Initialize(kW, kH);
        opaqueInteg.RenderSamples(skyRes, skyCam, opaqueSet, 8u);
        opaqueInteg.ResolveAOVs();
        const std::vector<uchar4> opaqueImg = tonemapRgba8(opaqueInteg, opaqueSet, kW, kH);

        for (const uchar4& p : opaqueImg) {
            TEST_ASSERT(p.w == 255u, "Opaque background must produce alpha == 255 everywhere");
        }
        const float opaqueSkyCorner = roiRgbaLuma(opaqueImg, kW, 1u, 1u, 10u, 10u);
        TEST_ASSERT(opaqueSkyCorner > 0.15f, "Opaque background sky corners must be visible");

        RenderSettings transpSet = opaqueSet;
        transpSet.transparentBackground = true;
        WavefrontIntegrator transpInteg;
        transpInteg.Initialize(kW, kH);
        transpInteg.RenderSamples(skyRes, skyCam, transpSet, 8u);
        transpInteg.ResolveAOVs();
        const std::vector<uchar4> transpImg = tonemapRgba8(transpInteg, transpSet, kW, kH);

        DeviceBuffer<ushort4> dTransp16(static_cast<size_t>(kW) * kH);
        transpInteg.TonemapToRGBA16Async(dTransp16.Data(), kW, kH, transpSet, false);
        CUDA_CHECK(cudaStreamSynchronize(transpInteg.Stream()));
        const std::vector<ushort4> transpImg16 = dTransp16.DownloadVector();

        for (uint32_t y = 1u; y < 10u; ++y) {
            for (uint32_t x = 1u; x < 10u; ++x) {
                const size_t idx = static_cast<size_t>(y) * kW + x;
                const uchar4 p8 = transpImg[idx];
                const ushort4 p16 = transpImg16[idx];
                TEST_ASSERT(p8.w == 0u && p8.x == 0u && p8.y == 0u && p8.z == 0u,
                            "Transparent sky pixel must have RGBA8 == (0,0,0,0)");
                TEST_ASSERT(p16.w == 0u && p16.x == 0u && p16.y == 0u && p16.z == 0u,
                            "Transparent sky pixel must have RGBA16 == (0,0,0,0)");
            }
        }
        for (uint32_t y = 26u; y < 38u; ++y) {
            for (uint32_t x = 26u; x < 38u; ++x) {
                const size_t idx = static_cast<size_t>(y) * kW + x;
                TEST_ASSERT(transpImg[idx].w == 255u && transpImg16[idx].w == 65535u,
                            "Opaque foreground sphere must have full alpha in RGBA8 and RGBA16");
            }
        }
        fgLitLuma = roiRgbaLuma(transpImg, kW, 26u, 26u, 38u, 38u);
        const float opaqueFgLuma = roiRgbaLuma(opaqueImg, kW, 26u, 26u, 38u, 38u);
        TEST_ASSERT(fgLitLuma > 0.25f && fabsf(fgLitLuma - opaqueFgLuma) < 0.05f,
                    "Foreground sphere lost environment illumination under transparentBackground");
    }

    std::printf("[PASS] TestP42BloomColorMgmtAndAlphaGpuOracle "
                "(bloomDelta=%.3f postExp=%.3f softKnee=%.3f resRelDiff=%.2f%% tiledRmse=%.4f "
                "bakeErr=%.2e | agxPunchy=%.3f agxGolden=%.3f ocioMae=%.4f cubeSwapRmse=%.4f "
                "rgba16MaxDiff=%.4f | fgLit=%.3f)\n",
                bloomHaloDelta, postExpDarkHalo, softKneeDarkHalo, resIndepRelDiff * 100.0f,
                tiledParityRmse, bakeMaxFormulaErr, agxPunchyRmse, agxGoldenRmse, ocioMeanAbsErr,
                cubeSwapRmse, rgba16MaxDiff, fgLitLuma);
    return true;
}

bool TestP42ExportPipelineGpuOracle() {
    using namespace pbrt;

    SceneData sc;
    sc.name = "p42_export_oracle";
    sc.enableSky = true;
    sc.skyIntensity = 1.2f;
    const uint32_t mFloor = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.75f, 0.75f, 0.75f)));
    const uint32_t mEmit = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.1f, 0.1f, 0.1f)));
    AddQuad(sc, Point3f(-2.5f, -0.75f, 1.5f), Point3f(2.5f, -0.75f, 1.5f),
            Point3f(2.5f, -0.75f, -4.5f), Point3f(-2.5f, -0.75f, -4.5f), mFloor);
    AddSphere(sc, Point3f(0.0f, 0.15f, -2.4f), 0.55f, mEmit, 24, 16, Vec3f(14.0f, 9.0f, 4.0f));

    CameraParams cam{};
    cam.position = Point3f(0.0f, 0.3f, 0.5f);
    cam.lookAt = Point3f(0.0f, 0.0f, -2.4f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 52.0f;

    SceneResource res;
    res.Build(sc, 0u, "", RayTraceBackend::kAuto);

    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;
    const size_t kPix = static_cast<size_t>(kW) * kH;

    RenderSettings settings{};
    settings.maxDepth = 4;
    settings.pixelFilter = PixelFilterType::kBox;
    settings.filterRadius = 0.5f;
    settings.bloomStrength = 0.6f;
    settings.bloomThreshold = 0.8f;
    settings.bloomKnee = 0.4f;
    settings.bloomBakeExr = true;
    settings.transparentBackground = true;
    settings.colorMgmt.outputColorSpace = ColorSpace::kACEScg;

    WavefrontIntegrator integ;
    integ.Initialize(kW, kH);
    const SampleStats st = integ.RenderSamples(res, cam, settings, 8u);
    integ.ResolveAOVs();

    const std::filesystem::path tmpDir = std::filesystem::temp_directory_path();
    const std::string unbakedExrPath = (tmpDir / "momonga_p42_gpu_unbaked.exr").string();
    const std::string bakedExrPath = (tmpDir / "momonga_p42_gpu_baked.exr").string();
    const std::string png16Path = (tmpDir / "momonga_p42_gpu_export.png").string();
    const std::string jpgPath = (tmpDir / "momonga_p42_gpu_export.jpg").string();
    const std::string pfmPath = (tmpDir / "momonga_p42_gpu_export.pfm").string();
    const std::string hdrPath = (tmpDir / "momonga_p42_gpu_export.hdr").string();
    TempFileGuard gUnbaked(unbakedExrPath);
    TempFileGuard gBaked(bakedExrPath);
    TempFileGuard gPng16(png16Path);
    TempFileGuard gJpg(jpgPath);
    TempFileGuard gPfm(pfmPath);
    TempFileGuard gHdr(hdrPath);

    ExrWriteOptions unbakedOpts{};
    unbakedOpts.compression = ExrCompression::kZip;
    unbakedOpts.pixelType = ExrPixelType::kHalf;
    unbakedOpts.multilayer = true;
    unbakedOpts.bakeBloom = false;
    unbakedOpts.includeAlpha = true;
    unbakedOpts.colorSpace = ColorSpace::kACEScg;

    ExrWriteOptions bakedOpts = unbakedOpts;
    bakedOpts.bakeBloom = true;

    const ExrMetadata meta = BuildExrMetadata(
        cam, kW, kH, sc.name, "path", res.BackendName(), "disabled", "aces", ColorSpace::kACEScg,
        8u, settings.maxDepth, st.gpuTimeMs, settings.exposure, settings.bloomStrength, true);

    TEST_ASSERT(ExportFilmExr(unbakedExrPath, integ, kW, kH, settings, false, unbakedOpts, &meta),
                "ExportFilmExr (unbaked ZIP+HALF multilayer) failed");
    TEST_ASSERT(ExportFilmExr(bakedExrPath, integ, kW, kH, settings, false, bakedOpts, &meta),
                "ExportFilmExr (baked ZIP+HALF multilayer) failed");

    ExrReadInfo rdUnbaked;
    ExrReadInfo rdBaked;
    std::string exrErr;
    TEST_ASSERT(ReadExrFile(unbakedExrPath, &rdUnbaked, &exrErr), exrErr.c_str());
    TEST_ASSERT(ReadExrFile(bakedExrPath, &rdBaked, &exrErr), exrErr.c_str());

    TEST_ASSERT(rdBaked.width == kW && rdBaked.height == kH &&
                    rdBaked.compression == ExrCompression::kZip,
                "GPU exported EXR dimensions or compression mismatch");
    TEST_ASSERT(rdBaked.channelPixelTypes.at("R") == ExrPixelType::kHalf &&
                    rdBaked.channelPixelTypes.at("A") == ExrPixelType::kHalf &&
                    rdBaked.channelPixelTypes.at("depth.Z") == ExrPixelType::kFloat,
                "GPU exported EXR must store beauty RGBA as HALF and depth.Z as FLOAT");
    TEST_ASSERT(rdBaked.channels.count("bloom.R") == 1u &&
                    rdBaked.channels.count("bloom.G") == 1u &&
                    rdBaked.channels.count("bloom.B") == 1u,
                "GPU multilayer EXR missing bloom.R/G/B layer");

    const ColorSpaceChromaticities acesChr = GetColorSpaceChromaticities(ColorSpace::kACEScg);
    TEST_ASSERT(rdBaked.hasChromaticities &&
                    fabsf(rdBaked.chromaticities.rX - acesChr.rX) < 1e-5f &&
                    fabsf(rdBaked.chromaticities.wX - acesChr.wX) < 1e-5f,
                "GPU exported EXR missing ACEScg chromaticities");
    TEST_ASSERT(rdBaked.m44fAttrs.count("worldToCamera") == 1u &&
                    rdBaked.m44fAttrs.count("worldToNDC") == 1u,
                "GPU exported EXR missing camera matrices");

    double unbakedLumSum = 0.0;
    double bakedLumSum = 0.0;
    double bloomLumSum = 0.0;
    for (size_t i = 0u; i < kPix; ++i) {
        const Vec3f uRgb(rdUnbaked.channels.at("R")[i], rdUnbaked.channels.at("G")[i],
                         rdUnbaked.channels.at("B")[i]);
        const Vec3f bRgb(rdBaked.channels.at("R")[i], rdBaked.channels.at("G")[i],
                         rdBaked.channels.at("B")[i]);
        const Vec3f blRgb(rdBaked.channels.at("bloom.R")[i], rdBaked.channels.at("bloom.G")[i],
                          rdBaked.channels.at("bloom.B")[i]);
        TEST_ASSERT(IsFinite(uRgb) && IsFinite(bRgb) && IsFinite(blRgb),
                    "GPU exported EXR contains NaN/Inf");
        unbakedLumSum += Luminance(uRgb);
        bakedLumSum += Luminance(bRgb);
        bloomLumSum += Luminance(blRgb);
    }
    const float unbakedMeanLum = static_cast<float>(unbakedLumSum / static_cast<double>(kPix));
    const float bakedMeanLum = static_cast<float>(bakedLumSum / static_cast<double>(kPix));
    const float bloomMeanLum = static_cast<float>(bloomLumSum / static_cast<double>(kPix));
    TEST_ASSERT(bloomMeanLum > 0.05f && bakedMeanLum > unbakedMeanLum + 0.05f,
                "GPU baked EXR beauty did not increase over unbaked with active bloom");

    const auto& rdAlpha = rdBaked.channels.at("A");
    TEST_ASSERT(rdAlpha[1u * kW + 1u] < 1e-3f && rdAlpha[(kH / 2u) * kW + (kW / 2u)] > 0.95f,
                "GPU exported EXR beauty alpha channel did not separate sky vs foreground");

    TEST_ASSERT(
        ExportFilmImage(png16Path, integ, kW, kH, settings, false, bakedOpts, &meta, true, 90),
        "ExportFilmImage PNG16 failed");
    TEST_ASSERT(
        ExportFilmImage(jpgPath, integ, kW, kH, settings, false, bakedOpts, &meta, false, 90),
        "ExportFilmImage JPEG failed");
    TEST_ASSERT(
        ExportFilmImage(pfmPath, integ, kW, kH, settings, false, bakedOpts, &meta, false, 90),
        "ExportFilmImage PFM failed");
    TEST_ASSERT(
        ExportFilmImage(hdrPath, integ, kW, kH, settings, false, bakedOpts, &meta, false, 90),
        "ExportFilmImage Radiance HDR failed");

    HostTexture texPng16;
    TEST_ASSERT(LoadTextureFromFile(png16Path, false, &texPng16) && texPng16.width == kW &&
                    texPng16.height == kH && texPng16.HasRgbaLinear(),
                "GPU exported PNG16 failed to decode as 16-bit RGBA");
    TEST_ASSERT(texPng16.rgbaLinear[(1u * kW + 1u) * 4u + 3u] < 1e-3f &&
                    texPng16.rgbaLinear[((kH / 2u) * kW + (kW / 2u)) * 4u + 3u] > 0.95f,
                "GPU exported PNG16 alpha did not preserve transparent background");

    HostTexture texJpg;
    TEST_ASSERT(LoadTextureFromFile(jpgPath, false, &texJpg) && texJpg.width == kW &&
                    texJpg.height == kH && texJpg.HasRgba8(),
                "GPU exported JPEG failed to decode");
    uint32_t jpgNonZero = 0u;
    for (size_t i = 0u; i < kPix; ++i) {
        if (texJpg.rgba8[i * 4u] > 10u || texJpg.rgba8[i * 4u + 1u] > 10u ||
            texJpg.rgba8[i * 4u + 2u] > 10u) {
            ++jpgNonZero;
        }
    }
    TEST_ASSERT(jpgNonZero > kPix / 8u, "GPU exported JPEG appears unexpectedly blank");

    uint32_t pw = 0u;
    uint32_t ph = 0u;
    std::vector<float> pfmRgba;
    TEST_ASSERT(LoadFloatImageFromFile(pfmPath, &pw, &ph, &pfmRgba, false) && pw == kW && ph == kH,
                "GPU exported PFM failed to decode");
    float pfmPeak = 0.0f;
    for (size_t i = 0u; i < kPix * 4u; ++i) {
        TEST_ASSERT(std::isfinite(pfmRgba[i]), "GPU exported PFM contains NaN/Inf");
        if ((i % 4u) < 3u) pfmPeak = fmaxf(pfmPeak, pfmRgba[i]);
    }
    TEST_ASSERT(pfmPeak > 1.5f, "GPU exported PFM did not preserve HDR > 1.5 radiance");

    uint32_t rw = 0u;
    uint32_t rh = 0u;
    std::vector<float> hdrRgba;
    TEST_ASSERT(LoadFloatImageFromFile(hdrPath, &rw, &rh, &hdrRgba, false) && rw == kW && rh == kH,
                "GPU exported Radiance HDR failed to decode");
    float hdrPeak = 0.0f;
    for (size_t i = 0u; i < kPix * 4u; ++i) {
        TEST_ASSERT(std::isfinite(hdrRgba[i]), "GPU exported Radiance HDR contains NaN/Inf");
        if ((i % 4u) < 3u) hdrPeak = fmaxf(hdrPeak, hdrRgba[i]);
    }
    TEST_ASSERT(hdrPeak > 1.5f, "GPU exported Radiance HDR did not preserve HDR > 1.5 radiance");

    std::printf("[PASS] TestP42ExportPipelineGpuOracle "
                "(unbakedLum=%.3f bakedLum=%.3f bloomLum=%.3f pfmPeak=%.2f hdrPeak=%.2f)\n",
                unbakedMeanLum, bakedMeanLum, bloomMeanLum, pfmPeak, hdrPeak);
    return true;
}

bool TestP43CliFlagsAndAovRenderOracle() {
    using namespace pbrt;

    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;
    constexpr size_t kPix = static_cast<size_t>(kW) * kH;

    SceneData cornell = CreateBuiltinScene(BuiltinSceneId::kCornell);
    SceneResource cornellRes;
    cornellRes.Build(cornell, 0u, "", RayTraceBackend::kAuto);
    WavefrontIntegrator integ;
    integ.Initialize(kW, kH);

    {
        RenderSettings rrLow;
        rrLow.maxDepth = 8;
        rrLow.rrStartDepth = 1;
        rrLow.targetSpp = 16u;

        RenderSettings rrHigh = rrLow;
        rrHigh.rrStartDepth = 8;

        std::vector<float> rgbLow;
        std::vector<float> rgbHigh;
        const double meanLow = RenderWithIntegratorCheckFinite(cornellRes, cornell.ActiveCamera(),
                                                               rrLow, 16u, &integ, &rgbLow);
        const double meanHigh = RenderWithIntegratorCheckFinite(cornellRes, cornell.ActiveCamera(),
                                                                rrHigh, 16u, &integ, &rgbHigh);
        const double relDiff = std::fabs(meanLow - meanHigh) / std::max(meanHigh, 1e-4);
        TEST_ASSERT(meanLow > 0.05 && meanHigh > 0.05 && relDiff < 0.25,
                    "rrStartDepth=1 vs rrStartDepth=8 unbiased mean luminance oracle failed");
    }

    {
        std::vector<float> linNormal(kPix * 3u, 0.0f);
        std::vector<float> linAlbedo(kPix * 3u, 0.0f);
        std::vector<float> linDepth(kPix, 0.0f);
        integ.Film().linearNormal.Download(linNormal.data(), linNormal.size());
        integ.Film().linearAlbedo.Download(linAlbedo.data(), linAlbedo.size());
        integ.Film().linearDepth.Download(linDepth.data(), linDepth.size());

        DeviceBuffer<uchar4> dRgba(kPix);
        std::vector<uchar4> hNormal(kPix);
        std::vector<uchar4> hAlbedo(kPix);
        std::vector<uchar4> hDepth(kPix);

        RenderSettings aovSet;
        aovSet.aovMode = AOVViewMode::kNormal;
        integ.TonemapToRGBA8(dRgba.Data(), aovSet, false);
        dRgba.Download(hNormal.data(), kPix);

        aovSet.aovMode = AOVViewMode::kAlbedo;
        integ.TonemapToRGBA8(dRgba.Data(), aovSet, false);
        dRgba.Download(hAlbedo.data(), kPix);

        aovSet.aovMode = AOVViewMode::kDepth;
        integ.TonemapToRGBA8(dRgba.Data(), aovSet, false);
        dRgba.Download(hDepth.data(), kPix);

        auto toU8 = [](float lin) -> int {
            return static_cast<int>(Clamp(LinearToSRGB(lin), 0.0f, 1.0f) * 255.0f + 0.5f);
        };

        int maxErrNormal = 0;
        int maxErrAlbedo = 0;
        int maxErrDepth = 0;
        double normVsAlbedoDiff = 0.0;
        double normVsDepthDiff = 0.0;
        for (size_t i = 0u; i < kPix; ++i) {
            const int expNr = toU8(linNormal[i * 3u + 0u] * 0.5f + 0.5f);
            const int expNg = toU8(linNormal[i * 3u + 1u] * 0.5f + 0.5f);
            const int expNb = toU8(linNormal[i * 3u + 2u] * 0.5f + 0.5f);
            maxErrNormal = std::max(maxErrNormal, std::abs(static_cast<int>(hNormal[i].x) - expNr));
            maxErrNormal = std::max(maxErrNormal, std::abs(static_cast<int>(hNormal[i].y) - expNg));
            maxErrNormal = std::max(maxErrNormal, std::abs(static_cast<int>(hNormal[i].z) - expNb));

            const int expAr = toU8(linAlbedo[i * 3u + 0u]);
            const int expAg = toU8(linAlbedo[i * 3u + 1u]);
            const int expAb = toU8(linAlbedo[i * 3u + 2u]);
            maxErrAlbedo = std::max(maxErrAlbedo, std::abs(static_cast<int>(hAlbedo[i].x) - expAr));
            maxErrAlbedo = std::max(maxErrAlbedo, std::abs(static_cast<int>(hAlbedo[i].y) - expAg));
            maxErrAlbedo = std::max(maxErrAlbedo, std::abs(static_cast<int>(hAlbedo[i].z) - expAb));

            const float zNorm = 1.0f / (1.0f + 0.1f * fmaxf(0.0f, linDepth[i]));
            const int expD = toU8(zNorm);
            maxErrDepth = std::max(maxErrDepth, std::abs(static_cast<int>(hDepth[i].x) - expD));
            maxErrDepth = std::max(maxErrDepth, std::abs(static_cast<int>(hDepth[i].y) - expD));
            maxErrDepth = std::max(maxErrDepth, std::abs(static_cast<int>(hDepth[i].z) - expD));

            const double dnA =
                static_cast<double>(hNormal[i].x) - static_cast<double>(hAlbedo[i].x);
            const double dnD = static_cast<double>(hNormal[i].y) - static_cast<double>(hDepth[i].y);
            normVsAlbedoDiff += dnA * dnA;
            normVsDepthDiff += dnD * dnD;
        }
        const double normAlbRmse = std::sqrt(normVsAlbedoDiff / static_cast<double>(kPix)) / 255.0;
        const double normDepRmse = std::sqrt(normVsDepthDiff / static_cast<double>(kPix)) / 255.0;
        TEST_ASSERT(maxErrNormal <= 2 && maxErrAlbedo <= 2 && maxErrDepth <= 2,
                    "AOVViewMode kNormal/kAlbedo/kDepth tonemap mismatch against resolved AOVs");
        TEST_ASSERT(normAlbRmse > 0.05 && normDepRmse > 0.05,
                    "AOV modes kNormal, kAlbedo, and kDepth did not produce distinct outputs");
    }

    {
        CameraParams camWide = cornell.ActiveCamera();
        CameraParams camTele = cornell.ActiveCamera();
        CameraCliOverrides ovWide;
        ovWide.focalLengthMm = 24.0f;
        CameraCliOverrides ovTele;
        ovTele.focalLengthMm = 85.0f;
        ApplyCameraCliOverrides(ovWide, &camWide, kW, kH);
        ApplyCameraCliOverrides(ovTele, &camTele, kW, kH);
        TEST_ASSERT(camWide.vfovDeg > camTele.vfovDeg + 30.0f,
                    "focalLengthMm=24 must yield a much wider vFOV than focalLengthMm=85");

        RenderSettings fovSet;
        fovSet.maxDepth = 4;
        fovSet.targetSpp = 4u;
        std::vector<float> rgbWide;
        std::vector<float> rgbTele;
        const double meanWide =
            RenderWithIntegratorCheckFinite(cornellRes, camWide, fovSet, 4u, &integ, &rgbWide);
        const double meanTele =
            RenderWithIntegratorCheckFinite(cornellRes, camTele, fovSet, 4u, &integ, &rgbTele);
        const double fovRmse = ComputeImageRmseDouble(rgbWide, rgbTele);
        TEST_ASSERT(meanWide > 0.05 && meanTele > 0.05 && fovRmse > 0.05,
                    "focalLengthMm 24mm vs 85mm failed to produce distinct framing");
    }

    {
        SceneData manyLights = CreateBuiltinScene(BuiltinSceneId::kManyLights);
        SceneResource mlRes;
        mlRes.Build(manyLights, 0u, "", RayTraceBackend::kAuto);

        RenderSettings rsLow;
        rsLow.maxDepth = 4;
        rsLow.enableRestirDI = true;
        rsLow.restirCandidates = 1u;
        rsLow.restirSpatialSamples = 0u;
        rsLow.targetSpp = 4u;

        RenderSettings rsHigh = rsLow;
        rsHigh.restirCandidates = 16u;
        rsHigh.restirSpatialSamples = 4u;

        std::vector<float> rgbLow;
        std::vector<float> rgbHigh;
        const double meanLow = RenderWithIntegratorCheckFinite(mlRes, manyLights.ActiveCamera(),
                                                               rsLow, 4u, &integ, &rgbLow);
        const double meanHigh = RenderWithIntegratorCheckFinite(mlRes, manyLights.ActiveCamera(),
                                                                rsHigh, 4u, &integ, &rgbHigh);
        const double relMeanDiff = std::fabs(meanLow - meanHigh) / std::max(meanHigh, 1e-4);
        const double diffRmse = ComputeImageRmseDouble(rgbLow, rgbHigh);
        TEST_ASSERT(meanLow > 0.05 && meanHigh > 0.05 && relMeanDiff < 0.35 && diffRmse > 1e-3,
                    "restirCandidates/restirSpatialSamples on many_lights oracle failed");
    }

    {
        SceneData bokehSc;
        const uint32_t mEmit = bokehSc.AddMaterial(MakeMatteMaterial(Vec3f(1.0f)));
        AddQuad(bokehSc, Point3f(-0.04f, -0.04f, -2.0f), Point3f(0.04f, -0.04f, -2.0f),
                Point3f(0.04f, 0.04f, -2.0f), Point3f(-0.04f, 0.04f, -2.0f), mEmit,
                Vec3f(80.0f, 80.0f, 80.0f));
        SceneResource bokehRes;
        bokehRes.Build(bokehSc, 0u, "", RayTraceBackend::kAuto);

        CameraParams camRot0{};
        camRot0.position = Point3f(0.0f, 0.0f, 1.5f);
        camRot0.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        camRot0.up = Vec3f(0.0f, 1.0f, 0.0f);
        camRot0.vfovDeg = 45.0f;
        camRot0.lensRadius = 0.25f;
        camRot0.focalDistance = 1.0f;
        camRot0.apertureBlades = 5;

        CameraCliOverrides ovRot0;
        ovRot0.apertureRotationDeg = 0.0f;
        ApplyCameraCliOverrides(ovRot0, &camRot0, kW, kH);

        CameraParams camRot36 = camRot0;
        CameraCliOverrides ovRot36;
        ovRot36.apertureRotationDeg = 36.0f;
        ApplyCameraCliOverrides(ovRot36, &camRot36, kW, kH);

        RenderSettings bokehSet;
        bokehSet.maxDepth = 2;
        bokehSet.targetSpp = 32u;

        std::vector<float> rgbRot0;
        std::vector<float> rgbRot36;
        const double mean0 =
            RenderWithIntegratorCheckFinite(bokehRes, camRot0, bokehSet, 32u, &integ, &rgbRot0);
        const double mean36 =
            RenderWithIntegratorCheckFinite(bokehRes, camRot36, bokehSet, 32u, &integ, &rgbRot36);
        const double bokehRmse = ComputeImageRmseDouble(rgbRot0, rgbRot36);
        const double relEnergyDiff = std::fabs(mean0 - mean36) / std::max(mean0, 1e-4);
        TEST_ASSERT(mean0 > 0.05 && mean36 > 0.05 && relEnergyDiff < 0.15 && bokehRmse > 0.05,
                    "apertureRotation 0 vs 36 deg failed to rotate 5-blade polygonal bokeh");
    }

    std::printf("[PASS] TestP43CliFlagsAndAovRenderOracle\n");
    return true;
}

bool TestP43LiveSceneUpdatesAndPixelProbeGpuOracle() {
    using namespace pbrt;

    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;
    constexpr size_t kPix = static_cast<size_t>(kW) * kH;

    WavefrontIntegrator integ;
    integ.Initialize(kW, kH);

    RenderSettings baseSet;
    baseSet.maxDepth = 4;
    baseSet.targetSpp = 4u;

    SceneData cornell = CreateBuiltinScene(BuiltinSceneId::kCornell);
    SceneResource cornellRes;
    cornellRes.Build(cornell, 0u, "", RayTraceBackend::kAuto);

    std::vector<float> rgbBase;
    const double meanBase = RenderWithIntegratorCheckFinite(cornellRes, cornell.ActiveCamera(),
                                                            baseSet, 4u, &integ, &rgbBase);
    TEST_ASSERT(meanBase > 0.05, "Cornell baseline render mean luminance too low");

    Denoiser denoiser(DenoiserBackendPref::kAuto, cornellRes.Optix().SharedContext());
    TEST_ASSERT(denoiser.IsReady(), "Denoiser failed to initialize for pixel probe test");
    TEST_ASSERT(denoiser.Denoise(kW, kH, integ.Film().linearColor.Data(),
                                 integ.Film().linearAlbedo.Data(), integ.Film().linearNormal.Data(),
                                 integ.Film().denoisedColor.Data(), integ.Stream()),
                "Denoiser failed during pixel probe test");
    CUDA_CHECK(cudaStreamSynchronize(integ.Stream()));

    PixelProbeResult probeBase;
    {
        TEST_ASSERT(!integ.ProbeFilmPixel(kW, 0u, false, &probeBase) &&
                        !integ.ProbeFilmPixel(0u, kH, false, &probeBase) &&
                        !integ.ProbeFilmPixel(0u, 0u, false, nullptr),
                    "ProbeFilmPixel must reject out-of-bounds coordinates and null output");

        const uint32_t px = kW / 2u;
        const uint32_t py = kH / 2u;
        const size_t pix = static_cast<size_t>(py) * kW + px;

        std::vector<float> dlColor(kPix * 3u, 0.0f);
        std::vector<float> dlDenoised(kPix * 3u, 0.0f);
        std::vector<float> dlDepth(kPix, 0.0f);
        std::vector<float> dlPos(kPix * 3u, 0.0f);
        std::vector<float> dlAlbedo(kPix * 3u, 0.0f);
        std::vector<float> dlNormal(kPix * 3u, 0.0f);
        std::vector<float> dlObjId(kPix, 0.0f);
        std::vector<uint32_t> dlSamples(kPix, 0u);
        std::vector<uint32_t> dlHits(kPix, 0u);

        integ.Film().linearColor.Download(dlColor.data(), dlColor.size());
        integ.Film().denoisedColor.Download(dlDenoised.data(), dlDenoised.size());
        integ.Film().linearDepth.Download(dlDepth.data(), dlDepth.size());
        integ.Film().linearPos.Download(dlPos.data(), dlPos.size());
        integ.Film().linearAlbedo.Download(dlAlbedo.data(), dlAlbedo.size());
        integ.Film().linearNormal.Download(dlNormal.data(), dlNormal.size());
        integ.Film().linearObjectId.Download(dlObjId.data(), dlObjId.size());
        integ.Film().pixelSamples.Download(dlSamples.data(), dlSamples.size());
        integ.Film().hitSamples.Download(dlHits.data(), dlHits.size());

        TEST_ASSERT(integ.ProbeFilmPixel(px, py, true, &probeBase),
                    "ProbeFilmPixel failed on center pixel");

        const Vec3f expColor(dlColor[pix * 3u + 0u], dlColor[pix * 3u + 1u],
                             dlColor[pix * 3u + 2u]);
        const Vec3f expDenoised(dlDenoised[pix * 3u + 0u], dlDenoised[pix * 3u + 1u],
                                dlDenoised[pix * 3u + 2u]);
        const Point3f expPos(dlPos[pix * 3u + 0u], dlPos[pix * 3u + 1u], dlPos[pix * 3u + 2u]);
        const Vec3f expAlbedo(dlAlbedo[pix * 3u + 0u], dlAlbedo[pix * 3u + 1u],
                              dlAlbedo[pix * 3u + 2u]);
        const Vec3f expNormal(dlNormal[pix * 3u + 0u], dlNormal[pix * 3u + 1u],
                              dlNormal[pix * 3u + 2u]);
        const uint32_t expObjId = static_cast<uint32_t>(std::lround(std::max(0.0f, dlObjId[pix])));

        TEST_ASSERT(probeBase.valid && probeBase.hasHit && probeBase.x == px && probeBase.y == py &&
                        probeBase.depth > 0.5f && probeBase.depth < 10.0f &&
                        probeBase.sampleCount >= 1u && probeBase.hitCount >= 1u &&
                        probeBase.hasDenoised && Luminance(expDenoised) > 0.01f &&
                        Luminance(probeBase.denoisedRgb) > 0.01f,
                    "ProbeFilmPixel metadata, hit flags, or non-zero denoised output mismatch");
        TEST_ASSERT(Length(probeBase.linearRgb - expColor) < 1e-6f &&
                        Length(probeBase.denoisedRgb - expDenoised) < 1e-6f &&
                        fabsf(probeBase.luminance - Luminance(probeBase.linearRgb)) < 1e-6f &&
                        fabsf(probeBase.depth - dlDepth[pix]) < 1e-6f &&
                        Length(probeBase.worldPos - expPos) < 1e-6f &&
                        Length(probeBase.albedo - expAlbedo) < 1e-6f &&
                        Length(probeBase.normal - expNormal) < 1e-6f &&
                        probeBase.objectId == expObjId && probeBase.sampleCount == dlSamples[pix] &&
                        probeBase.hitCount == dlHits[pix],
                    "ProbeFilmPixel values diverge from resolved GPU film AOV buffers");

        const std::filesystem::path tmpDir = std::filesystem::temp_directory_path();
        const std::string aovHdrPath = (tmpDir / "momonga_p43_aov_normal.hdr").string();
        const std::string aovPfmPath = (tmpDir / "momonga_p43_aov_depth.pfm").string();
        const std::string exrBeautyPath = (tmpDir / "momonga_p43_exr_beauty.exr").string();
        const std::string exrDenPath = (tmpDir / "momonga_p43_exr_denoised.exr").string();
        TempFileGuard gHdr(aovHdrPath);
        TempFileGuard gPfm(aovPfmPath);
        TempFileGuard gExrB(exrBeautyPath);
        TempFileGuard gExrD(exrDenPath);

        ExrWriteOptions singleExrOpts{};
        singleExrOpts.multilayer = false;

        RenderSettings nrmSet = baseSet;
        nrmSet.aovMode = AOVViewMode::kNormal;
        TEST_ASSERT(ExportFilmImage(aovHdrPath, integ, kW, kH, nrmSet, true, singleExrOpts),
                    "ExportFilmImage HDR failed for normal AOV");
        uint32_t nw = 0u;
        uint32_t nh = 0u;
        std::vector<float> hdrNrm;
        TEST_ASSERT(LoadFloatImageFromFile(aovHdrPath, &nw, &nh, &hdrNrm, false) && nw == kW &&
                        nh == kH,
                    "Failed to decode exported normal HDR");
        const Vec3f exportedNrm(hdrNrm[pix * 4u + 0u], hdrNrm[pix * 4u + 1u],
                                hdrNrm[pix * 4u + 2u]);
        TEST_ASSERT(Length(exportedNrm - Max(expNormal, Vec3f(0.0f))) < 0.02f &&
                        Length(exportedNrm - probeBase.denoisedRgb) > 0.2f,
                    "HDR export with kNormal exported denoised beauty instead of normal AOV");

        RenderSettings depSet = baseSet;
        depSet.aovMode = AOVViewMode::kDepth;
        TEST_ASSERT(ExportFilmImage(aovPfmPath, integ, kW, kH, depSet, true, singleExrOpts),
                    "ExportFilmImage PFM failed for depth AOV");
        uint32_t dw = 0u;
        uint32_t dh = 0u;
        std::vector<float> pfmDep;
        TEST_ASSERT(LoadFloatImageFromFile(aovPfmPath, &dw, &dh, &pfmDep, false) && dw == kW &&
                        dh == kH && fabsf(pfmDep[pix * 4u] - dlDepth[pix]) < 1e-4f,
                    "PFM export with kDepth did not match linearDepth");

        RenderSettings beautySet = baseSet;
        beautySet.aovMode = AOVViewMode::kBeauty;
        RenderSettings denSet = baseSet;
        denSet.aovMode = AOVViewMode::kDenoised;
        TEST_ASSERT(ExportFilmExr(exrBeautyPath, integ, kW, kH, beautySet, true, singleExrOpts) &&
                        ExportFilmExr(exrDenPath, integ, kW, kH, denSet, true, singleExrOpts),
                    "Single-layer ExportFilmExr failed");
        ExrReadInfo rdBeauty;
        ExrReadInfo rdDen;
        std::string exrErr;
        TEST_ASSERT(ReadExrFile(exrBeautyPath, &rdBeauty, &exrErr) &&
                        ReadExrFile(exrDenPath, &rdDen, &exrErr),
                    "Failed to read exported single-layer EXRs");
        const Vec3f exrB(rdBeauty.channels.at("R")[pix], rdBeauty.channels.at("G")[pix],
                         rdBeauty.channels.at("B")[pix]);
        const Vec3f exrD(rdDen.channels.at("R")[pix], rdDen.channels.at("G")[pix],
                         rdDen.channels.at("B")[pix]);
        TEST_ASSERT(Length(exrB - expColor) < 1e-4f && Length(exrD - expDenoised) < 1e-4f,
                    "ExportFilmExr did not honor aovMode for beauty vs denoised buffer");
    }

    std::vector<float> rgbMat;
    double meanMat = 0.0;
    {
        cornell.materials[0].albedo = Vec3f(0.10f, 0.15f, 0.85f);
        cornellRes.UpdateMaterials(cornell);
        meanMat = RenderWithIntegratorCheckFinite(cornellRes, cornell.ActiveCamera(), baseSet, 4u,
                                                  &integ, &rgbMat);
        PixelProbeResult probeMat;
        TEST_ASSERT(integ.ProbeFilmPixel(kW / 2u, kH / 2u, false, &probeMat) && probeMat.valid &&
                        probeMat.hasHit,
                    "ProbeFilmPixel failed after UpdateMaterials");
        const double matRmse = ComputeImageRmseDouble(rgbBase, rgbMat);
        const float albDiff = Length(probeMat.albedo - probeBase.albedo);
        TEST_ASSERT(meanMat > 0.02 && matRmse > 0.05 && albDiff > 0.2f,
                    "UpdateMaterials without Build did not measurably change material shading");
    }

    {
        for (GpuAreaLight& al : cornell.areaLights) {
            al.radiance = al.radiance * 4.0f;
            al.power *= 4.0f;
        }
        cornellRes.UpdateLights(cornell);

        std::vector<float> rgb4x;
        const double mean4x = RenderWithIntegratorCheckFinite(cornellRes, cornell.ActiveCamera(),
                                                              baseSet, 4u, &integ, &rgb4x);
        const double scaleRatio = mean4x / std::max(meanMat, 1e-5);
        TEST_ASSERT(std::fabs(scaleRatio - 4.0) < 0.05,
                    "UpdateLights 4x area light scale failed to scale radiance proportionally");

        GpuPunctualLight pointLight{};
        pointLight.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        pointLight.position = Point3f(0.0f, 1.35f, 0.45f);
        pointLight.colorIntensity = Vec3f(25.0f, 25.0f, 25.0f);
        cornell.punctualLights.push_back(pointLight);
        cornellRes.UpdateLights(cornell);
        TEST_ASSERT(cornellRes.PunctualLightCount() == 1u,
                    "UpdateLights did not upload added punctual light");

        std::vector<float> rgbPoint;
        const double meanPoint = RenderWithIntegratorCheckFinite(cornellRes, cornell.ActiveCamera(),
                                                                 baseSet, 4u, &integ, &rgbPoint);
        TEST_ASSERT(meanPoint > mean4x * 1.15,
                    "UpdateLights punctual light addition did not increase scene brightness");

        TEST_ASSERT(OptixBackend::IsAvailable(), "OptiX runtime must be available");
        for (RayTraceBackend be : {RayTraceBackend::kCWBVH8, RayTraceBackend::kOptiX}) {
            SceneData emitSc = CreateBuiltinScene(BuiltinSceneId::kCornell);
            SceneResource emitRes;
            emitRes.Build(emitSc, 0u, "", be);

            std::vector<float> rgbPre;
            const double meanPre = RenderWithIntegratorCheckFinite(emitRes, emitSc.ActiveCamera(),
                                                                   baseSet, 2u, &integ, &rgbPre);
            TEST_ASSERT(meanPre > 0.05, "Cornell pre-edit brightness too low");

            ClearMaterialAreaLights(&emitSc, 3u);
            GpuMaterialExt& extLight = emitSc.EnsureMaterialExt(3u);
            extLight.emissionColor = Vec3f(0.0f);
            extLight.emissionScale = 0.0f;
            RefreshSceneAreaLights(&emitSc);
            emitRes.UpdateMaterials(emitSc);
            emitRes.UpdateLights(emitSc);
            TEST_ASSERT(emitSc.areaLights.empty() && emitRes.LightCount() == 0u,
                        "Disabling Cornell ceiling light left stale area lights");

            std::vector<float> rgbOff;
            const double meanOff = RenderWithIntegratorCheckFinite(emitRes, emitSc.ActiveCamera(),
                                                                   baseSet, 2u, &integ, &rgbOff);
            TEST_ASSERT(meanOff >= 0.0 && meanOff < 1e-4,
                        "Disabling Cornell ceiling light failed to drop brightness to zero");

            GpuMaterialExt& extWall = emitSc.EnsureMaterialExt(0u);
            extWall.emissionColor = Vec3f(2.0f, 1.5f, 1.0f);
            extWall.emissionScale = 1.0f;
            RefreshSceneAreaLights(&emitSc);
            emitRes.UpdateMaterials(emitSc);
            emitRes.UpdateLights(emitSc);
            TEST_ASSERT(!emitSc.areaLights.empty() &&
                            emitRes.LightCount() == static_cast<uint32_t>(emitSc.areaLights.size()),
                        "Enabling matte emission did not populate areaLights / LightBVH");

            std::vector<float> rgbOn;
            const double meanOn = RenderWithIntegratorCheckFinite(emitRes, emitSc.ActiveCamera(),
                                                                  baseSet, 2u, &integ, &rgbOn);
            PixelProbeResult probeOn{};
            TEST_ASSERT(integ.ProbeFilmPixel(kW / 2u, kH / 2u, false, &probeOn) && probeOn.valid &&
                            probeOn.hasHit,
                        "ProbeFilmPixel failed after enabling material emission");
            TEST_ASSERT(
                meanOn > 0.5 && probeOn.linearRgb.x > 1.5f,
                "Enabling matte emission did not sync GPU TriShading.lightId on primary hit");
        }
    }

    {
        SceneData skySc;
        const uint32_t mGround = skySc.AddMaterial(MakeMatteMaterial(Vec3f(0.5f, 0.5f, 0.5f)));
        AddQuad(skySc, {-6.0f, 0.0f, 6.0f}, {6.0f, 0.0f, 6.0f}, {6.0f, 0.0f, -6.0f},
                {-6.0f, 0.0f, -6.0f}, mGround);
        AddSphere(skySc, {0.0f, 0.45f, 0.0f}, 0.45f, mGround, 24, 12);
        CameraParams& skyCam = skySc.ActiveCamera();
        skyCam.position = Point3f(0.0f, 0.8f, 3.0f);
        skyCam.lookAt = Point3f(0.0f, 1.3f, 0.0f);
        skyCam.up = Vec3f(0.0f, 1.0f, 0.0f);
        skyCam.vfovDeg = 55.0f;
        skySc.usePhysicalSky = false;
        skySc.enableSky = false;

        SceneResource skyRes;
        skyRes.Build(skySc, 0u, "", RayTraceBackend::kAuto);

        std::vector<float> rgbDark;
        const double meanDark = RenderWithIntegratorCheckFinite(skyRes, skySc.ActiveCamera(),
                                                                baseSet, 4u, &integ, &rgbDark);
        PixelProbeResult probeDark;
        TEST_ASSERT(integ.ProbeFilmPixel(kW / 2u, 4u, false, &probeDark) && probeDark.valid &&
                        !probeDark.hasHit && probeDark.luminance < 1e-5f && meanDark < 1e-5,
                    "Sky scene without lights or sky must render black");

        skySc.usePhysicalSky = true;
        skySc.physicalSky.sunElevationDeg = 45.0f;
        skySc.physicalSky.sunAzimuthDeg = 20.0f;
        skyRes.UpdateEnvironmentAndSky(skySc);
        TEST_ASSERT(skyRes.HasEnvMap() && skyRes.HasSunDisk(),
                    "UpdateEnvironmentAndSky failed to activate physical sky and sun disk");

        std::vector<float> rgbSky45;
        const double meanSky45 = RenderWithIntegratorCheckFinite(skyRes, skySc.ActiveCamera(),
                                                                 baseSet, 4u, &integ, &rgbSky45);
        PixelProbeResult probeSky45;
        TEST_ASSERT(integ.ProbeFilmPixel(kW / 2u, 4u, false, &probeSky45) && probeSky45.valid &&
                        !probeSky45.hasHit && probeSky45.luminance > 0.1f && meanSky45 > 0.1,
                    "UpdateEnvironmentAndSky physical sky (45 deg) failed to illuminate sky");

        skySc.physicalSky.sunElevationDeg = 5.0f;
        skyRes.UpdateEnvironmentAndSky(skySc);

        std::vector<float> rgbSky5;
        const double meanSky5 = RenderWithIntegratorCheckFinite(skyRes, skySc.ActiveCamera(),
                                                                baseSet, 4u, &integ, &rgbSky5);
        PixelProbeResult probeSky5;
        TEST_ASSERT(integ.ProbeFilmPixel(kW / 2u, 4u, false, &probeSky5) && probeSky5.valid &&
                        !probeSky5.hasHit,
                    "ProbeFilmPixel failed on low-elevation sky");
        const double skyRmse = ComputeImageRmseDouble(rgbSky45, rgbSky5);
        const float skyPixelDiff = Length(probeSky45.linearRgb - probeSky5.linearRgb);
        TEST_ASSERT(
            meanSky5 > 0.02 && skyRmse > 0.05 && skyPixelDiff > 0.1f,
            "UpdateEnvironmentAndSky sun elevation shift (45 -> 5 deg) failed to alter sky");
    }

    {
        SceneData fogSc = CreateBuiltinScene(BuiltinSceneId::kCornell);
        SceneResource fogRes;
        fogRes.Build(fogSc, 0u, "", RayTraceBackend::kAuto);

        RenderSettings fogSet;
        fogSet.maxDepth = 4;
        fogSet.targetSpp = 8u;

        std::vector<float> rgbNoFog;
        const double meanNoFog = RenderWithIntegratorCheckFinite(fogRes, fogSc.ActiveCamera(),
                                                                 fogSet, 8u, &integ, &rgbNoFog);

        fogSc.media.push_back(MakeHomogeneousMedium(Vec3f(0.12f, 0.12f, 0.12f),
                                                    Vec3f(0.55f, 0.55f, 0.55f), 0.0f, kInfinity));
        fogRes.UpdateMedia(fogSc);
        TEST_ASSERT(fogRes.HasMedia() && fogRes.MediumCount() == 1u,
                    "UpdateMedia failed to enable homogeneous fog medium");

        std::vector<float> rgbFog;
        const double meanFog = RenderWithIntegratorCheckFinite(fogRes, fogSc.ActiveCamera(), fogSet,
                                                               8u, &integ, &rgbFog);
        const double fogRmse = ComputeImageRmseDouble(rgbNoFog, rgbFog);
        const double relFogDiff = std::fabs(meanFog - meanNoFog) / std::max(meanNoFog, 1e-4);
        TEST_ASSERT(meanFog > 0.01 && fogRmse > 0.05 && relFogDiff > 0.05,
                    "UpdateMedia homogeneous fog failed to change scene transmittance/radiance");

        SceneData volSc = CreateBuiltinScene(BuiltinSceneId::kVolumes);
        TEST_ASSERT(volSc.media.size() == 3u && volSc.media[0].isBounded == 1u,
                    "kVolumes must start with bounded homogeneous medium");
        const Vec3f origSigmaS = volSc.media[0].sigmaS;
        const Point3f origBMin = volSc.media[0].bMin;
        const Point3f origBMax = volSc.media[0].bMax;

        SceneResource volRes;
        volRes.Build(volSc, 0u, "", RayTraceBackend::kAuto);

        ApplyGlobalFogEdit(&volSc, 0.25f, 0.2f, PhaseFunctionType::kHenyeyGreenstein);
        volRes.UpdateMedia(volSc);
        TEST_ASSERT(volSc.media.size() == 4u && volSc.media[0].isBounded == 1u &&
                        Length(volSc.media[0].sigmaS - origSigmaS) < 1e-6f &&
                        volRes.MediumCount() == 4u,
                    "Adding unbounded fog corrupted kVolumes bounded homogeneous medium");
        std::vector<float> rgbVolFog;
        const double meanVolFog = RenderWithIntegratorCheckFinite(volRes, volSc.ActiveCamera(),
                                                                  baseSet, 2u, &integ, &rgbVolFog);
        TEST_ASSERT(meanVolFog > 0.01, "kVolumes with added global fog failed finite render check");

        ApplyGlobalFogEdit(&volSc, 0.0f, 0.2f, PhaseFunctionType::kHenyeyGreenstein);
        volRes.UpdateMedia(volSc);
        TEST_ASSERT(
            volSc.media.size() == 3u && volSc.media[0].isBounded == 1u &&
                Length(volSc.media[0].sigmaS - origSigmaS) < 1e-6f &&
                Length(volSc.media[0].bMin - origBMin) < 1e-6f &&
                Length(volSc.media[0].bMax - origBMax) < 1e-6f && volRes.MediumCount() == 3u,
            "Removing unbounded fog deleted or altered kVolumes bounded homogeneous medium");
    }

    std::printf("[PASS] TestP43LiveSceneUpdatesAndPixelProbeGpuOracle\n");
    return true;
}

bool TestWaveA2ClosureStage1GpuOracle() {
    using namespace pbrt;
    using namespace pbrt_test_kernels;

    auto makeConstTex = [](uint32_t w, uint32_t h, float r, float g, float b, float a,
                           TextureFilter filter = TextureFilter::kPoint) -> HostTexture {
        HostTexture t{};
        t.width = w;
        t.height = h;
        t.filter = filter;
        t.wrap = TextureWrap::kRepeat;
        t.isSRGB = false;
        t.isHDR = true;
        t.rgbaLinear.resize(static_cast<size_t>(w) * h * 4u);
        for (size_t k = 0u; k < static_cast<size_t>(w) * h; ++k) {
            t.rgbaLinear[k * 4u + 0u] = r;
            t.rgbaLinear[k * 4u + 1u] = g;
            t.rgbaLinear[k * 4u + 2u] = b;
            t.rgbaLinear[k * 4u + 3u] = a;
        }
        return t;
    };

    auto makeBumpRampTex = [](uint32_t dim, float slopeU, float slopeV) -> HostTexture {
        HostTexture t{};
        t.width = dim;
        t.height = dim;
        t.filter = TextureFilter::kLinear;
        t.wrap = TextureWrap::kClamp;
        t.isSRGB = false;
        t.isHDR = true;
        t.rgbaLinear.resize(static_cast<size_t>(dim) * dim * 4u);
        for (uint32_t y = 0u; y < dim; ++y) {
            for (uint32_t x = 0u; x < dim; ++x) {
                float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(dim);
                float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(dim);
                float h = 0.1f + slopeU * u + slopeV * v;
                size_t idx = (static_cast<size_t>(y) * dim + x) * 4u;
                t.rgbaLinear[idx + 0u] = h;
                t.rgbaLinear[idx + 1u] = h;
                t.rgbaLinear[idx + 2u] = h;
                t.rgbaLinear[idx + 3u] = 1.0f;
            }
        }
        return t;
    };

    auto packVcol = [](const Vec3f& c) -> uint32_t {
        uint32_t r = static_cast<uint32_t>(Clamp(c.x, 0.0f, 1.0f) * 255.0f + 0.5f);
        uint32_t g = static_cast<uint32_t>(Clamp(c.y, 0.0f, 1.0f) * 255.0f + 0.5f);
        uint32_t b = static_cast<uint32_t>(Clamp(c.z, 0.0f, 1.0f) * 255.0f + 0.5f);
        return r | (g << 8u) | (b << 16u) | 0xFF000000u;
    };

    auto unpackVcol = [](uint32_t vp) -> Vec3f {
        if (vp == 0xFFFFFFFFu) return Vec3f(1.0f);
        return Vec3f(static_cast<float>(vp & 0xFFu) * (1.0f / 255.0f),
                     static_cast<float>((vp >> 8u) & 0xFFu) * (1.0f / 255.0f),
                     static_cast<float>((vp >> 16u) & 0xFFu) * (1.0f / 255.0f));
    };

    SceneData sc;

    const int32_t texAlbedo = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeConstTex(4u, 4u, 0.50f, 0.80f, 0.40f, 1.0f));
    const int32_t texRoughMetal = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeConstTex(4u, 4u, 0.60f, 0.50f, 0.75f, 1.0f));
    const int32_t texNormal = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeConstTex(4u, 4u, 0.65f, 0.35f, 0.90f, 1.0f));
    const int32_t texBump = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeBumpRampTex(8u, 0.32f, 0.24f));
    const int32_t texEmissive = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeConstTex(4u, 4u, 0.80f, 0.40f, 0.20f, 1.0f));
    const int32_t texMixHigh = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeConstTex(4u, 4u, 0.96f, 0.0f, 0.0f, 1.0f));
    const int32_t texCoat = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeConstTex(4u, 4u, 0.80f, 0.60f, 0.0f, 1.0f));
    const int32_t texSheenColor = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeConstTex(4u, 4u, 0.70f, 0.50f, 0.90f, 1.0f));
    const int32_t texSheenRough = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeConstTex(4u, 4u, 0.0f, 0.0f, 0.0f, 0.65f));
    const int32_t texAniso = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeConstTex(4u, 4u, 0.85f, 0.75f, 0.60f, 1.0f));
    const int32_t texTrans = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeConstTex(4u, 4u, 0.70f, 0.0f, 0.0f, 1.0f));
    const int32_t texDiffTrans = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeConstTex(4u, 4u, 0.60f, 0.80f, 0.50f, 0.75f));

    GpuMaterial matMedGlass = MakeGlassMaterial(Vec3f(1.0f), Vec3f(0.95f), 1.42f, 0.0f);
    matMedGlass.dielectricPriority = 20u;
    const uint32_t mDielectricMed = sc.AddMaterial(matMedGlass);

    GpuMaterial matMatte = MakeMatteMaterial(Vec3f(0.80f, 0.60f, 0.50f), 0.50f);
    matMatte.albedoTexId = texAlbedo;
    matMatte.roughMetalTexId = texRoughMetal;
    matMatte.normalTexId = texNormal;
    matMatte.bumpTexId = texBump;
    matMatte.normalScale = 0.8f;
    matMatte.emissiveTexId = texEmissive;
    matMatte.flags |= kMatFlagHasExt;
    GpuMaterialExt extMatte{};
    InitDefaultMaterialExt(&extMatte);
    extMatte.emissionColor = Vec3f(2.0f, 1.5f, 0.5f);
    extMatte.emissionScale = 1.5f;
    const uint32_t mMatte = sc.AddMaterial(matMatte, &extMatte);

    GpuMaterial matMirror = MakeMirrorMaterial(Vec3f(0.95f, 0.92f, 0.88f));
    const uint32_t mMirror = sc.AddMaterial(matMirror);

    GpuMaterial matGlassSmooth =
        MakeGlassMaterial(Vec3f(0.98f, 0.98f, 0.98f), Vec3f(0.85f, 0.95f, 0.90f), 1.62f, 0.0f);
    matGlassSmooth.dispersionAbbe = 42.0f;
    matGlassSmooth.iridescence = 0.45f;
    matGlassSmooth.iridescenceIor = 1.35f;
    matGlassSmooth.iridescenceThicknessNm = 380.0f;
    const uint32_t mGlassSmooth = sc.AddMaterial(matGlassSmooth);

    GpuMaterial matGlassRough = MakeGlassMaterial(Vec3f(0.96f, 0.94f, 0.92f),
                                                  Vec3f(0.80f, 0.88f, 0.94f), 1.55f, 0.25f, 0.12f);
    const uint32_t mGlassRough = sc.AddMaterial(matGlassRough);

    GpuMaterial matMetal =
        MakeMetalMaterial(Vec3f(0.28f, 0.42f, 1.15f), Vec3f(3.40f, 2.50f, 1.90f), 0.35f, 0.08f);
    matMetal.flags |= kMatFlagHasExt;
    GpuMaterialExt extMetal{};
    InitDefaultMaterialExt(&extMetal);
    extMetal.anisotropyTexId = texAniso;
    extMetal.anisotropyRotation = 0.50f;
    const uint32_t mMetal = sc.AddMaterial(matMetal, &extMetal);

    GpuMaterial matPlastic =
        MakePlasticMaterial(Vec3f(0.70f, 0.30f, 0.20f), Vec3f(0.90f, 0.90f, 0.90f), 0.18f, 1.50f);
    matPlastic.albedoTexId = texAlbedo;
    matPlastic.iridescence = 0.30f;
    matPlastic.iridescenceIor = 1.32f;
    matPlastic.iridescenceThicknessNm = 310.0f;
    const uint32_t mPlastic = sc.AddMaterial(matPlastic);

    GpuMaterial matSubstrate =
        MakeSubstrateMaterial(Vec3f(0.60f, 0.50f, 0.40f), Vec3f(0.30f, 0.35f, 0.40f), 0.22f, 0.12f);
    const uint32_t mSubstrate = sc.AddMaterial(matSubstrate);

    GpuMaterial matTranslucent =
        MakeTranslucentMaterial(Vec3f(0.60f, 0.80f, 0.40f), Vec3f(0.30f, 0.50f, 0.20f));
    matTranslucent.specular = Vec3f(0.40f, 0.40f, 0.40f);
    matTranslucent.roughness = 0.25f;
    matTranslucent.roughnessV = 0.25f;
    matTranslucent.albedoTexId = texAlbedo;
    const uint32_t mTranslucent = sc.AddMaterial(matTranslucent);

    GpuMaterial matPrinUber =
        MakePrincipledMaterial(Vec3f(0.80f, 0.60f, 0.40f), 0.25f, 0.30f, 1.52f, 0.15f);
    matPrinUber.clearcoat = 0.80f;
    matPrinUber.clearcoatRoughness = 0.12f;
    matPrinUber.sheenColor = Vec3f(0.90f, 0.70f, 0.60f);
    matPrinUber.sheenRoughness = 0.45f;
    matPrinUber.iridescence = 0.35f;
    matPrinUber.iridescenceIor = 1.36f;
    matPrinUber.iridescenceThicknessNm = 410.0f;
    matPrinUber.emissiveTexId = texEmissive;
    matPrinUber.flags |= kMatFlagHasExt;
    GpuMaterialExt extPrinUber{};
    InitDefaultMaterialExt(&extPrinUber);
    extPrinUber.coatColor = Vec3f(0.90f, 0.80f, 1.00f);
    extPrinUber.coatIor = 1.60f;
    extPrinUber.coatDarkening = 0.50f;
    extPrinUber.coatTexId = texCoat;
    extPrinUber.coatRoughTexId = texCoat;
    extPrinUber.sheenColorTexId = texSheenColor;
    extPrinUber.sheenRoughTexId = texSheenRough;
    extPrinUber.transmissionWeight = 0.30f;
    extPrinUber.transmissionTexId = texTrans;
    extPrinUber.diffuseTransmissionWeight = 0.25f;
    extPrinUber.diffuseTransmissionColor = Vec3f(0.80f, 0.90f, 0.70f);
    extPrinUber.diffuseTransmissionTexId = texDiffTrans;
    extPrinUber.diffuseTransmissionColorTexId = texDiffTrans;
    extPrinUber.anisotropyTexId = texAniso;
    extPrinUber.anisotropyRotation = 0.35f;
    extPrinUber.emissionColor = Vec3f(0.50f, 0.25f, 0.10f);
    extPrinUber.emissionScale = 2.0f;
    const uint32_t mPrinUber = sc.AddMaterial(matPrinUber, &extPrinUber);

    GpuMaterial matPrinProc =
        MakePrincipledMaterial(Vec3f(0.50f, 0.50f, 0.50f), 0.10f, 0.40f, 1.50f);
    matPrinProc.flags |= kMatFlagProcedural;
    const uint32_t mPrinProc = sc.AddMaterial(matPrinProc);

    GpuMaterial matInterface = MakeInterfaceMaterial(15u);
    const uint32_t mInterface = sc.AddMaterial(matInterface);

    GpuMaterial matUnlit = MakeMatteMaterial(Vec3f(0.90f, 0.40f, 0.15f));
    matUnlit.flags |= kMatFlagUnlit;
    const uint32_t mUnlit = sc.AddMaterial(matUnlit);

    GpuMaterial matHoldout = MakeMatteMaterial(Vec3f(0.20f, 0.20f, 0.20f));
    matHoldout.flags |= kMatFlagHoldout;
    const uint32_t mHoldout = sc.AddMaterial(matHoldout);

    GpuMaterial matShadowCatcher = MakeMatteMaterial(Vec3f(0.50f, 0.50f, 0.50f));
    matShadowCatcher.flags |= kMatFlagShadowCatcher;
    const uint32_t mShadowCatcher = sc.AddMaterial(matShadowCatcher);

    GpuMaterial matSss = MakeSubsurfaceMaterial(Vec3f(0.85f, 0.55f, 0.45f),
                                                Vec3f(0.04f, 0.02f, 0.015f), 1.38f, 0.35f);
    matSss.roughness = 0.20f;
    matSss.roughnessV = 0.20f;
    matSss.flags |= kMatFlagHasExt;
    GpuMaterialExt extSss{};
    InitDefaultMaterialExt(&extSss);
    extSss.sssMode = 2u;
    extSss.sssScale = 1.50f;
    extSss.sssDwivediWeight = 0.70f;
    const uint32_t mSubsurface = sc.AddMaterial(matSss, &extSss);

    GpuMaterial matHair = MakeHairMaterial(0.40f, 0.60f, 0.05f, 0.10f, 1.55f);
    matHair.flags |= kMatFlagHasExt;
    GpuMaterialExt extHair{};
    InitDefaultMaterialExt(&extHair);
    extHair.hairColorMode = 1u;
    extHair.hairSigmaA = Vec3f(0.35f, 0.65f, 1.15f);
    extHair.hairCuticleAngle = 3.0f;
    extHair.hairMedullaWeight = 0.25f;
    extHair.hairMedullaRadius = 0.40f;
    extHair.hairDualScatter = 0.50f;
    const uint32_t mHair = sc.AddMaterial(matHair, &extHair);

    GpuMaterial matLayeredCollapseAir = MakeLayeredMaterial(mPlastic, 1.0f, 0.05f, 0.0f);
    const uint32_t mLayeredCollapseAir = sc.AddMaterial(matLayeredCollapseAir);

    GpuMaterial matLayeredCollapseMed = MakeLayeredMaterial(mSubstrate, 1.42f, 0.05f, 0.0f);
    const uint32_t mLayeredCollapseMed = sc.AddMaterial(matLayeredCollapseMed);

    GpuMaterial matLayBotRich =
        MakePrincipledMaterial(Vec3f(0.75f, 0.45f, 0.35f), 0.40f, 0.06f, 1.50f);
    matLayBotRich.albedoTexId = texAlbedo;
    matLayBotRich.roughMetalTexId = texRoughMetal;
    matLayBotRich.sheenColor = Vec3f(0.60f, 0.50f, 0.40f);
    matLayBotRich.flags |= kMatFlagHasExt;
    GpuMaterialExt extLayBotRich{};
    InitDefaultMaterialExt(&extLayBotRich);
    extLayBotRich.sheenColorTexId = texSheenColor;
    extLayBotRich.transmissionWeight = 0.20f;
    extLayBotRich.transmissionTexId = texTrans;
    extLayBotRich.coatIor = 1.55f;
    const uint32_t mLayBotRich = sc.AddMaterial(matLayBotRich, &extLayBotRich);

    GpuMaterial matLayeredSpecial =
        MakeLayeredMaterial(mLayBotRich, 1.52f, 0.08f, 0.25f, Vec3f(0.30f, 0.12f, 0.06f));
    matLayeredSpecial.normalTexId = texNormal;
    matLayeredSpecial.roughMetalTexId = texRoughMetal;
    matLayeredSpecial.emissiveTexId = texEmissive;
    matLayeredSpecial.flags |= kMatFlagHasExt | kMatFlagProcedural;
    GpuMaterialExt extLayeredSpecial{};
    InitDefaultMaterialExt(&extLayeredSpecial);
    extLayeredSpecial.emissionColor = Vec3f(1.0f, 1.0f, 1.0f);
    extLayeredSpecial.emissionScale = 1.5f;
    extLayeredSpecial.anisotropyRotation = 0.25f;
    const uint32_t mLayeredSpecial = sc.AddMaterial(matLayeredSpecial, &extLayeredSpecial);

    GpuMaterial matLayeredNoBotExt =
        MakeLayeredMaterial(mSubstrate, 1.48f, 0.12f, 0.15f, Vec3f(0.10f, 0.20f, 0.30f));
    const uint32_t mLayeredNoBotExt = sc.AddMaterial(matLayeredNoBotExt);

    GpuMaterial matMixHop2Std = MakeMixMaterial(Vec3f(0.5f));
    GpuMaterialExt extMixHop2Std{};
    InitDefaultMaterialExt(&extMixHop2Std);
    extMixHop2Std.mixAmount = 1.0f;
    extMixHop2Std.mixAmountTexId = texMixHigh;
    extMixHop2Std.mixMatId0 = mMatte;
    extMixHop2Std.mixMatId1 = mPlastic;
    const uint32_t mMixHop2Std = sc.AddMaterial(matMixHop2Std, &extMixHop2Std);

    GpuMaterial matMixHop1ToStd = MakeMixMaterial(Vec3f(0.5f));
    GpuMaterialExt extMixHop1ToStd{};
    InitDefaultMaterialExt(&extMixHop1ToStd);
    extMixHop1ToStd.mixAmount = 1.0f;
    extMixHop1ToStd.mixAmountTexId = texMixHigh;
    extMixHop1ToStd.mixMatId0 = mHair;
    extMixHop1ToStd.mixMatId1 = mMixHop2Std;
    const uint32_t mMixHop1ToStd = sc.AddMaterial(matMixHop1ToStd, &extMixHop1ToStd);

    GpuMaterial matMixHop2Spec = MakeMixMaterial(Vec3f(0.5f));
    GpuMaterialExt extMixHop2Spec{};
    InitDefaultMaterialExt(&extMixHop2Spec);
    extMixHop2Spec.mixAmount = 1.0f;
    extMixHop2Spec.mixAmountTexId = texMixHigh;
    extMixHop2Spec.mixMatId0 = mSubstrate;
    extMixHop2Spec.mixMatId1 = mHair;
    const uint32_t mMixHop2Spec = sc.AddMaterial(matMixHop2Spec, &extMixHop2Spec);

    GpuMaterial matMixHop1ToSpec = MakeMixMaterial(Vec3f(0.5f));
    GpuMaterialExt extMixHop1ToSpec{};
    InitDefaultMaterialExt(&extMixHop1ToSpec);
    extMixHop1ToSpec.mixAmount = 1.0f;
    extMixHop1ToSpec.mixAmountTexId = texMixHigh;
    extMixHop1ToSpec.mixMatId0 = mMatte;
    extMixHop1ToSpec.mixMatId1 = mMixHop2Spec;
    const uint32_t mMixHop1ToSpec = sc.AddMaterial(matMixHop1ToSpec, &extMixHop1ToSpec);

    auto addConstProcNode = [&](const Vec3f& val) -> int32_t {
        int32_t idx = static_cast<int32_t>(sc.proceduralNodes.size());
        GpuProceduralNode node{};
        node.type = static_cast<uint32_t>(ProceduralNodeType::kConstant);
        node.colorA = val;
        sc.proceduralNodes.push_back(node);
        return idx;
    };

    const Vec3f kProcPrinAlbedo(0.32f, 0.74f, 0.48f);
    const float kProcPrinRough = 0.24f;
    const float kProcPrinMetal = 0.62f;
    const float kProcPrinCoat = 0.55f;
    const Vec3f kProcPrinEmit(0.90f, 0.45f, 0.20f);
    const Vec3f kProcPrinWorldN = Normalize(Vec3f(0.18f, -0.12f, 0.976f));
    {
        HostProceduralMaterialBinding b{};
        b.matId = mPrinProc;
        b.albedoReplace = true;
        b.normalIsWorldSpace = true;
        b.channelNode[static_cast<size_t>(ProceduralChannel::kAlbedo)] =
            addConstProcNode(kProcPrinAlbedo);
        b.channelNode[static_cast<size_t>(ProceduralChannel::kRoughness)] =
            addConstProcNode(Vec3f(kProcPrinRough));
        b.channelNode[static_cast<size_t>(ProceduralChannel::kMetallic)] =
            addConstProcNode(Vec3f(kProcPrinMetal));
        b.channelNode[static_cast<size_t>(ProceduralChannel::kClearcoat)] =
            addConstProcNode(Vec3f(kProcPrinCoat));
        b.channelNode[static_cast<size_t>(ProceduralChannel::kEmission)] =
            addConstProcNode(kProcPrinEmit);
        b.channelNode[static_cast<size_t>(ProceduralChannel::kNormal)] =
            addConstProcNode(kProcPrinWorldN);
        sc.proceduralBindings.push_back(b);
    }

    const Vec3f kProcLayAlbMul(0.80f, 0.90f, 0.70f);
    const Vec3f kProcLayEmit(0.40f, 0.60f, 0.80f);
    {
        HostProceduralMaterialBinding b{};
        b.matId = mLayeredSpecial;
        b.albedoReplace = false;
        b.channelNode[static_cast<size_t>(ProceduralChannel::kAlbedo)] =
            addConstProcNode(kProcLayAlbMul);
        b.channelNode[static_cast<size_t>(ProceduralChannel::kEmission)] =
            addConstProcNode(kProcLayEmit);
        sc.proceduralBindings.push_back(b);
    }

    AddQuad(sc, Point3f(-1.0f, -1.0f, 0.0f), Point3f(1.0f, -1.0f, 0.0f), Point3f(1.0f, 1.0f, 0.0f),
            Point3f(-1.0f, 1.0f, 0.0f), mMatte);

    SceneResource sceneRes;
    sceneRes.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
    TEST_ASSERT(sceneRes.TextureCount() == static_cast<uint32_t>(sc.textures.size()),
                "SceneResource failed to upload all Wave A.2 test textures");
    TEST_ASSERT(sceneRes.HasProceduralShaders(),
                "SceneResource failed to compile procedural graphs");

    const DeviceSceneView sceneView = sceneRes.View();
    const uint32_t kDepth = 1u;
    const uint32_t kSampleIdx = 3u;
    const uint32_t kActiveWidth = 64u;
    const uint32_t kSamplerCfg = 0u;

    auto findMixPixel = [&](uint32_t startPix, float w0, float w1, bool wantPick0,
                            bool wantPick1) -> uint32_t {
        uint32_t basePair = 4u + kDepth * 8u;
        for (uint32_t pix = startPix; pix < startPix + 4096u; ++pix) {
            uint32_t seed = HashCombine(pix, kDepth * 0x85EBCA6Bu + 0xC2B2AE35u);
            uint32_t sk = ComputeSampleKey(pix, kActiveWidth, kSampleIdx, kSamplerCfg);
            float u0 = SampleQmc1D(sk, basePair * 2u + 10u, seed, kSamplerCfg);
            float u1 = SampleQmc1D(sk, basePair * 2u + 11u, seed, kSamplerCfg);
            if (((u0 < w0) == wantPick0) && ((u1 < w1) == wantPick1)) {
                return pix;
            }
        }
        return startPix;
    };

    struct alignas(16) SyntheticHit {
        GpuRayDiff rayDiff{};
        MediumStack medStack{};
        uint32_t pix = 0u;
        uint32_t matId = 0u;
        uint32_t matFlags = 0u;
        float errDist = 1e-4f;
        Point3f p{0.1f, -0.2f, 0.3f};
        float coneWidth = 0.015f;
        Vec3f wo = Normalize(Vec3f(0.18f, 0.24f, 0.954f));
        float coneSpread = 0.004f;
        Normal3f ng{0.0f, 0.0f, 1.0f};
        float rayTime = 0.25f;
        Normal3f ns{0.0f, 0.0f, 1.0f};
        float heroLambda = 540.0f;
        Vec3f dpdu{1.0f, 0.0f, 0.0f};
        float betaW = 0.55f;
        Vec3f beta{0.8f, 0.7f, 0.6f};
        uint32_t vcolPacked = 0xFFFFFFFFu;
        Vec2f uv{0.375f, 0.375f};
        uint32_t rayDepthState = PackRayDepthState(1u, 0u, 0u, 0xFFu);
        uint32_t objectId = 1u;
        uint32_t pathState = 0u;
        uint32_t pad0 = 0u;
        uint32_t pad1 = 0u;
        uint32_t pad2 = 0u;
    };

    auto makeHit = [&](uint32_t pix, uint32_t matId, uint32_t extraFlags = 0u) -> SyntheticHit {
        SyntheticHit h{};
        h.pix = pix;
        h.matId = matId;
        h.matFlags = extraFlags;
        h.p = Point3f(0.1f * static_cast<float>(pix % 17u), -0.05f * static_cast<float>(pix % 11u),
                      0.2f + 0.01f * static_cast<float>(pix % 7u));
        h.errDist = 1e-4f * static_cast<float>(1u + (pix % 5u));
        h.wo = Normalize(Vec3f(0.18f, 0.24f, 0.954f));
        h.ng = Normal3f(0.0f, 0.0f, 1.0f);
        h.ns = Normal3f(0.0f, 0.0f, 1.0f);
        h.dpdu = Vec3f(1.0f, 0.0f, 0.0f);
        h.beta = Vec3f(0.5f + 0.02f * static_cast<float>(pix % 13u), 0.7f, 0.9f);
        h.uv = Vec2f(0.375f, 0.375f);
        h.rayDepthState = PackRayDepthState(kDepth, pix % 3u, pix % 2u, 0x7Fu);
        h.coneWidth = 0.01f * static_cast<float>(1u + (pix % 4u));
        h.coneSpread = 0.002f * static_cast<float>(1u + (pix % 3u));
        h.rayTime = 0.1f * static_cast<float>(pix % 9u);
        h.heroLambda = 440.0f + 15.0f * static_cast<float>(pix % 12u);
        h.betaW = 0.4f + 0.03f * static_cast<float>(pix % 9u);
        h.objectId = 1000u + pix;
        h.rayDiff = MakeRayDiff(Point3f(h.p.x + 0.003f, h.p.y, h.p.z), h.wo,
                                Point3f(h.p.x, h.p.y + 0.003f, h.p.z), h.wo);
        h.pathState = IncrementDiffuseBounces(0u);
        return h;
    };

    const MediumStack kMedStackInGlass = PushMediumEntry(MakeEmptyMediumStack(), mDielectricMed,
                                                         false, sc.materials.data(), nullptr);

    auto uploadMaterialHits = [&](const std::vector<SyntheticHit>& hits, MaterialEvalQueue& mq) {
        const uint32_t n = static_cast<uint32_t>(hits.size());
        const uint32_t cap = std::max(n, 64u);
        mq.Resize(cap);
        mq.mediumStack.Allocate(cap);
        mq.spectral.Allocate(cap);
        mq.objectId.Allocate(cap);
        mq.rayDiff.Allocate(cap);
        mq.procResolved.Allocate(cap);
        mq.pathState.Allocate(cap);

        std::vector<float> px(cap, 0.0f), py(cap, 0.0f), pz(cap, 0.0f), errDist(cap, 0.0f);
        std::vector<uint32_t> woOct(cap, 0u), ngOct(cap, 0u), nsOct(cap, 0u), dpduOct(cap, 0u);
        std::vector<uint32_t> vcol(cap, 0xFFFFFFFFu), matIdFlags(cap, 0u), pix(cap, 0u);
        std::vector<float> bR(cap, 0.0f), bG(cap, 0.0f), bB(cap, 0.0f), uvX(cap, 0.0f),
            uvY(cap, 0.0f);
        std::vector<uint32_t> depthSt(cap, 0u), objId(cap, 0u), pathSt(cap, 0u);
        std::vector<float> coneW(cap, 0.0f), coneS(cap, 0.0f), coneFp(cap, 0.0f), rTime(cap, 0.0f);
        std::vector<float> hLam(cap, 0.0f), bW(cap, 0.0f);
        std::vector<uint32_t> medIds(static_cast<size_t>(cap) * kMaxMediumStackDepth, 0u);
        std::vector<uint64_t> medMeta(cap, 0ull);
        std::vector<GpuRayDiff> rDiff(cap, GpuRayDiff::Invalid());
        std::vector<float4> uvGrad(cap, make_float4(0.0f, 0.0f, 0.0f, 0.0f));

        for (uint32_t i = 0u; i < n; ++i) {
            const SyntheticHit& h = hits[i];
            px[i] = h.p.x;
            py[i] = h.p.y;
            pz[i] = h.p.z;
            errDist[i] = h.errDist;
            woOct[i] = EncodeOctUnit(h.wo);
            ngOct[i] = EncodeOctUnit(h.ng);
            nsOct[i] = EncodeOctUnit(h.ns);
            dpduOct[i] = EncodeOctUnit(h.dpdu);
            vcol[i] = h.vcolPacked;
            bR[i] = h.beta.x;
            bG[i] = h.beta.y;
            bB[i] = h.beta.z;
            uvX[i] = h.uv.x;
            uvY[i] = h.uv.y;
            matIdFlags[i] = (h.matId & kMatIdMask) | (h.matFlags & ~kMatIdMask);
            pix[i] = h.pix;
            depthSt[i] = h.rayDepthState;
            coneW[i] = h.coneWidth;
            coneS[i] = h.coneSpread;
            coneFp[i] = 0.0f;
            rTime[i] = h.rayTime;
            hLam[i] = h.heroLambda;
            bW[i] = h.betaW;
            objId[i] = h.objectId;
            rDiff[i] = h.rayDiff;
            pathSt[i] = h.pathState;
            StoreMediumStack(medIds.data(), medMeta.data(), cap, i, h.medStack);
        }

        mq.px.Upload(px);
        mq.py.Upload(py);
        mq.pz.Upload(pz);
        mq.errDist.Upload(errDist);
        mq.woOct.Upload(woOct);
        mq.ngOct.Upload(ngOct);
        mq.nsOct.Upload(nsOct);
        mq.dpduOct.Upload(dpduOct);
        mq.vcolPacked.Upload(vcol);
        mq.betaR.Upload(bR);
        mq.betaG.Upload(bG);
        mq.betaB.Upload(bB);
        mq.uvX.Upload(uvX);
        mq.uvY.Upload(uvY);
        mq.matIdFlags.Upload(matIdFlags);
        mq.pixelIdx.Upload(pix);
        mq.rayDepthState.Upload(depthSt);
        mq.coneWidth.Upload(coneW);
        mq.coneSpread.Upload(coneS);
        mq.coneFootprint.Upload(coneFp);
        mq.rayTime.Upload(rTime);
        mq.mediumStack.ids.Upload(medIds);
        mq.mediumStack.meta.Upload(medMeta);
        mq.spectral.heroLambda.Upload(hLam);
        mq.spectral.weightW.Upload(bW);
        mq.objectId.data.Upload(objId);
        mq.rayDiff.diff.data.Upload(rDiff);
        mq.rayDiff.uvGrad.data.Upload(uvGrad);
        mq.pathState.data.Upload(pathSt);
        mq.procResolved.Reset(nullptr);
        mq.count.Upload(&n, 1u);
    };

    struct alignas(16) ExpectedStage1 {
        SurfaceClosure closure{};
        GpuMaterial botMat{};
        GpuMaterialExt botExt{};
        Normal3f ns{};
        uint32_t dpduOct = 0u;
        uint32_t hitFlags = 0u;
        ClosureTier expectedTier = ClosureTier::kStandard;
        bool hasBotMat = false;
        bool hasBotExt = false;
        uint8_t pad0 = 0u;
        uint32_t pad1 = 0u;
        uint32_t pad2 = 0u;
    };

    auto evalHostNormalAndBump = [&](const GpuMaterial& mat, uint32_t matFlags, const Normal3f& ng,
                                     Normal3f ns, uint32_t dpduOct) -> Normal3f {
        Vec3f dpdu = ((matFlags & kMatFlagHasTangent) != 0u) ? DecodeOctUnit(dpduOct) : Vec3f(0.0f);
        float bitanSign = ((matFlags & kMatFlagBitangentSignNeg) != 0u) ? -1.0f : 1.0f;
        if (mat.normalTexId == texNormal) {
            Frame nf = Frame::FromZAndTangent(ns, dpdu);
            Vec3f nTS = DecodeTangentNormalTexel(make_float4(0.65f, 0.35f, 0.90f, 1.0f), false,
                                                 false, mat.normalScale);
            Normal3f nsMap =
                Normal3f(Normalize(nf.x * nTS.x + (nf.y * bitanSign) * nTS.y + nf.z * nTS.z));
            if (Dot(nsMap, ng) * Dot(ns, ng) > 0.0f) ns = nsMap;
        }
        if (mat.bumpTexId == texBump) {
            Frame bf = Frame::FromZAndTangent(ns, dpdu);
            float scale = (mat.normalScale > 0.0f) ? mat.normalScale : 1.0f;
            float dHdU = Clamp(0.32f * scale, -8.0f, 8.0f);
            float dHdV = Clamp(0.24f * scale, -8.0f, 8.0f);
            Normal3f nsB = Normalize(ns - Normal3f(dHdU * bf.x + (dHdV * bitanSign) * bf.y));
            if (Dot(nsB, ng) * Dot(ns, ng) > 0.0f) ns = nsB;
        }
        return ns;
    };

    auto evalHostAniso = [&](const GpuMaterialExt* ext, const Normal3f& ns, GpuMaterial* mat,
                             uint32_t* dpduOctOut) {
        if (ext == nullptr) return;
        bool hasAnisoTex = (ext->anisotropyTexId == texAniso);
        if (!hasAnisoTex && (ext->anisotropyRotation == 0.0f || dpduOctOut == nullptr)) return;
        Vec2f dir(1.0f, 0.0f);
        bool hasDir = (ext->anisotropyRotation != 0.0f);
        if (hasAnisoTex) {
            Vec2f tDir(0.85f * 2.0f - 1.0f, 0.75f * 2.0f - 1.0f);
            float len = std::sqrt(tDir.x * tDir.x + tDir.y * tDir.y);
            if (len > 1e-5f) {
                dir = Vec2f(tDir.x / len, tDir.y / len);
                hasDir = true;
            }
            float b = 0.60f;
            float rU2 = mat->roughness * mat->roughness;
            float rV2 = mat->roughnessV * mat->roughnessV;
            mat->roughness = Clamp(std::sqrt(std::max(0.0f, Lerp(b * b, rV2, rU2))), 0.02f, 1.0f);
        }
        if (hasDir && dpduOctOut != nullptr) {
            if (ext->anisotropyRotation != 0.0f) {
                float cs = std::cos(ext->anisotropyRotation);
                float sn = std::sin(ext->anisotropyRotation);
                dir = Vec2f(dir.x * cs - dir.y * sn, dir.x * sn + dir.y * cs);
            }
            Frame tf = Frame::FromZAndTangent(ns, DecodeOctUnit(*dpduOctOut));
            *dpduOctOut = EncodeOctUnit(Normalize(dir.x * tf.x + dir.y * tf.y));
        }
    };

    auto evalHostStage1 = [&](const SyntheticHit& h, bool allowSpecial,
                              uint32_t bounceCtrl) -> ExpectedStage1 {
        ExpectedStage1 exp{};
        uint32_t matId = h.matId;
        if (allowSpecial) {
            uint32_t basePair = 4u + kDepth * 8u;
            uint32_t seed = HashCombine(h.pix, kDepth * 0x85EBCA6Bu + 0xC2B2AE35u);
            uint32_t sk = ComputeSampleKey(h.pix, kActiveWidth, kSampleIdx, kSamplerCfg);
            for (int d = 0;
                 d < 4 && static_cast<MaterialType>(sc.materials[matId].type) == MaterialType::kMix;
                 ++d) {
                const GpuMaterialExt& me = sc.materialExt[matId];
                float w = me.mixAmount;
                if (me.mixAmountTexId == texMixHigh) w = Clamp(w * 0.96f, 0.0f, 1.0f);
                float u = SampleQmc1D(sk, basePair * 2u + 10u + static_cast<uint32_t>(d), seed,
                                      kSamplerCfg);
                matId = (u < w) ? me.mixMatId1 : me.mixMatId0;
            }
        }

        uint32_t topMed = ResolveTopDielectricMatId(h.medStack, sc.materials.data());
        float medEta1 = ResolveIncidentEtaFromTopMatId(topMed, sc.materials.data());
        Normal3f ng = DecodeOctNormal(EncodeOctUnit(h.ng));
        Normal3f ns = DecodeOctNormal(EncodeOctUnit(h.ns));
        bool hasTan = (h.matFlags & kMatFlagHasTangent) != 0u;
        uint32_t dpduOct = hasTan ? EncodeOctUnit(h.dpdu) : 0u;
        bool regularize =
            IsPathRegularizationEnabled(bounceCtrl) && PathHasNonSpecular(h.pathState);

        auto mType = static_cast<MaterialType>(sc.materials[matId].type);
        if (allowSpecial && mType == MaterialType::kLayered) {
            GpuMaterial topMat = sc.materials[matId];
            const GpuMaterialExt* topExt =
                (topMat.flags & kMatFlagHasExt) != 0u ? &sc.materialExt[matId] : nullptr;
            ns = evalHostNormalAndBump(topMat, h.matFlags, ng, ns, dpduOct);
            if (topMat.roughMetalTexId == texRoughMetal) {
                topMat.roughness = std::max(0.02f, topMat.roughness * 0.50f);
                topMat.roughnessV = std::max(0.02f, topMat.roughnessV * 0.50f);
            }
            evalHostAniso(topExt, ns, &topMat, hasTan ? &dpduOct : nullptr);

            Vec3f procEmit(-1.0f, -1.0f, -1.0f);
            if (matId == mLayeredSpecial) {
                topMat.albedo *= kProcLayAlbMul;
                procEmit = kProcLayEmit;
            }

            uint32_t botId = topMat.layerBottomMatId;
            GpuMaterial botMat = sc.materials[botId];
            GpuMaterialExt botExt{};
            bool botHasExt = (botMat.flags & kMatFlagHasExt) != 0u;
            if (botHasExt) botExt = sc.materialExt[botId];
            if (botMat.albedoTexId == texAlbedo) {
                botMat.albedo *= Vec3f(0.50f, 0.80f, 0.40f);
            }
            if (botMat.roughMetalTexId == texRoughMetal) {
                botMat.roughness = std::max(0.02f, botMat.roughness * 0.50f);
                botMat.roughnessV = std::max(0.02f, botMat.roughnessV * 0.50f);
                botMat.metallic = Clamp(botMat.metallic * 0.75f, 0.0f, 1.0f);
            }
            if (botHasExt) {
                if (botExt.sheenColorTexId == texSheenColor) {
                    botMat.sheenColor *= Vec3f(0.70f, 0.50f, 0.90f);
                }
                if (botExt.transmissionTexId == texTrans) {
                    botExt.transmissionWeight =
                        Clamp(botExt.transmissionWeight * 0.70f, 0.0f, 1.0f);
                }
            }
            if (matId == mLayeredSpecial) {
                botMat.albedo *= kProcLayAlbMul;
            }
            botMat.albedo *= unpackVcol(h.vcolPacked);
            if (regularize) {
                ApplyPathRegularizationRoughness(&botMat.roughness, &botMat.roughnessV,
                                                 &botMat.clearcoatRoughness, botMat.clearcoat,
                                                 bounceCtrl, h.pathState);
            }

            ClosureBuildParams bp{};
            bp.mediumEta1 = medEta1;
            bp.hairH = Clamp(2.0f * h.uv.y - 1.0f, -1.0f, 1.0f);
            bp.matId = matId;
            bp.materials = sc.materials.data();
            bp.materialExt = sc.materialExt.data();
            bp.materialCount = static_cast<uint32_t>(sc.materials.size());
            bp.layeredBotMat = &botMat;
            bp.layeredBotExt = botHasExt ? &botExt : nullptr;

            SurfaceClosure c = BuildClosureFromMaterial(topMat, topExt, bp);
            if (regularize) ApplyClosureRegularization(&c, kPathRegularizeMinRoughness);

            bool isLay = ClosureHasFlag(c, kClosureFlagLayered);
            if (isLay) {
                c.aovAlbedo = ClampVec(botMat.albedo, 0.0f, 1.0f);
                c.aovMetallic = Clamp(botMat.metallic, 0.0f, 1.0f);
                Vec3f em =
                    (procEmit.x >= 0.0f && topExt != nullptr)
                        ? (topExt->emissionColor * procEmit * topExt->emissionScale)
                        : ((topExt != nullptr) ? (topExt->emissionColor * topExt->emissionScale)
                                               : Vec3f(0.0f));
                if (topMat.emissiveTexId == texEmissive) em *= Vec3f(0.80f, 0.40f, 0.20f);
                c.emission = em;
            } else {
                c.emission = ((botMat.flags & kMatFlagUnlit) != 0u) ? botMat.albedo : Vec3f(0.0f);
            }

            exp.expectedTier = c.tier;
            exp.closure = c;
            exp.ns = ns;
            exp.dpduOct = dpduOct;
            exp.hasBotMat = isLay;
            exp.botMat = botMat;
            exp.hasBotExt = isLay && botHasExt;
            exp.botExt = botExt;
            uint32_t hf = 0u;
            if ((h.matFlags & kMatFlagPrimaryAov) != 0u) hf |= kClosureHitFlagPrimaryAov;
            if ((h.matFlags & kMatFlagFromAreaLight) != 0u) hf |= kClosureHitFlagFromAreaLight;
            if ((h.matFlags & kMatFlagFromNonSms) != 0u) hf |= kClosureHitFlagFromNonSms;
            if (hasTan) hf |= kClosureHitFlagHasTangent;
            if ((h.matFlags & kMatFlagDeferredAlpha) != 0u) hf |= kClosureHitFlagDeferredAlpha;
            if (exp.hasBotExt) hf |= kClosureHitFlagHasLayeredBotExt;
            exp.hitFlags = hf;
            return exp;
        }

        GpuMaterial mat = sc.materials[matId];
        GpuMaterialExt extLoc{};
        GpuMaterialExt* extPtr = nullptr;
        if ((mat.flags & kMatFlagHasExt) != 0u) {
            extLoc = sc.materialExt[matId];
            extPtr = &extLoc;
        }
        if (matId == mPrinProc) {
            ns = Normal3f(kProcPrinWorldN);
        }
        ns = evalHostNormalAndBump(mat, h.matFlags, ng, ns, dpduOct);
        if (mat.albedoTexId == texAlbedo) {
            mat.albedo *= Vec3f(0.50f, 0.80f, 0.40f);
            if (mType == MaterialType::kTranslucent) mat.k *= Vec3f(0.50f, 0.80f, 0.40f);
        }
        if (mat.roughMetalTexId == texRoughMetal) {
            bool isMatteCat =
                (static_cast<MaterialCategory>(mat.category) == MaterialCategory::kMatte);
            if (isMatteCat) {
                mat.roughness = Clamp(mat.roughness * 0.50f, 0.0f, 1.0f);
                mat.roughnessV = mat.roughness;
            } else {
                mat.roughness = std::max(0.02f, mat.roughness * 0.50f);
                mat.roughnessV = std::max(0.02f, mat.roughnessV * 0.50f);
                mat.metallic = Clamp(mat.metallic * 0.75f, 0.0f, 1.0f);
            }
        }
        if (extPtr != nullptr) {
            if (extPtr->coatTexId == texCoat)
                mat.clearcoat = Clamp(mat.clearcoat * 0.80f, 0.0f, 1.0f);
            if (extPtr->sheenColorTexId == texSheenColor) {
                mat.sheenColor *= Vec3f(0.70f, 0.50f, 0.90f);
            }
            if (extPtr->transmissionTexId == texTrans && mType == MaterialType::kPrincipled) {
                extPtr->transmissionWeight = Clamp(extPtr->transmissionWeight * 0.70f, 0.0f, 1.0f);
            }
            if (extPtr->coatRoughTexId == texCoat) {
                mat.clearcoatRoughness = Clamp(mat.clearcoatRoughness * 0.60f, 0.01f, 1.0f);
            }
            if (extPtr->sheenRoughTexId == texSheenRough) {
                mat.sheenRoughness = Clamp(mat.sheenRoughness * 0.65f, 0.01f, 1.0f);
            }
            evalHostAniso(extPtr, ns, &mat, hasTan ? &dpduOct : nullptr);
            if (extPtr->diffuseTransmissionTexId == texDiffTrans) {
                extPtr->diffuseTransmissionWeight =
                    Clamp(extPtr->diffuseTransmissionWeight * 0.75f, 0.0f, 1.0f);
            }
            if (extPtr->diffuseTransmissionColorTexId == texDiffTrans) {
                extPtr->diffuseTransmissionColor *= Vec3f(0.60f, 0.80f, 0.50f);
            }
        }

        Vec3f procEmit(-1.0f, -1.0f, -1.0f);
        if (matId == mPrinProc) {
            mat.albedo = kProcPrinAlbedo;
            mat.roughness = kProcPrinRough;
            mat.roughnessV = kProcPrinRough;
            mat.metallic = kProcPrinMetal;
            mat.clearcoat = kProcPrinCoat;
            procEmit = kProcPrinEmit;
        }
        Vec3f vc = unpackVcol(h.vcolPacked);
        mat.albedo *= vc;
        if (mType == MaterialType::kTranslucent) mat.k *= vc;

        ClosureBuildParams bp{};
        bp.mediumEta1 = medEta1;
        bp.hairH = (allowSpecial && mType == MaterialType::kHair)
                       ? Clamp(2.0f * h.uv.y - 1.0f, -1.0f, 1.0f)
                       : 0.0f;
        bp.matId = matId;
        bp.materials = sc.materials.data();
        bp.materialExt = sc.materialExt.data();
        bp.materialCount = static_cast<uint32_t>(sc.materials.size());
        SurfaceClosure c = BuildClosureFromMaterial(mat, extPtr, bp);

        if ((mat.flags & kMatFlagUnlit) != 0u) {
            c.emission = mat.albedo;
        } else {
            Vec3f em(0.0f);
            if (procEmit.x >= 0.0f) {
                if (extPtr != nullptr) {
                    em = (Luminance(extPtr->emissionColor) > 0.0f)
                             ? (extPtr->emissionColor * procEmit * extPtr->emissionScale)
                             : (procEmit * extPtr->emissionScale);
                } else {
                    em = procEmit;
                }
            } else if (extPtr != nullptr) {
                em = extPtr->emissionColor * extPtr->emissionScale;
            }
            if (mat.emissiveTexId == texEmissive) em *= Vec3f(0.80f, 0.40f, 0.20f);
            c.emission = em;
        }

        if (regularize) ApplyClosureRegularization(&c, kPathRegularizeMinRoughness);

        exp.expectedTier = c.tier;
        exp.closure = c;
        exp.ns = ns;
        exp.dpduOct = dpduOct;
        uint32_t hf = 0u;
        if ((h.matFlags & kMatFlagPrimaryAov) != 0u) hf |= kClosureHitFlagPrimaryAov;
        if ((h.matFlags & kMatFlagFromAreaLight) != 0u) hf |= kClosureHitFlagFromAreaLight;
        if ((h.matFlags & kMatFlagFromNonSms) != 0u) hf |= kClosureHitFlagFromNonSms;
        if (hasTan) hf |= kClosureHitFlagHasTangent;
        if ((h.matFlags & kMatFlagDeferredAlpha) != 0u) hf |= kClosureHitFlagDeferredAlpha;
        exp.hitFlags = hf;
        return exp;
    };

    auto nearTol = [](float a, float b, float absTol = 1e-3f, float relTol = 2e-3f) -> bool {
        if (!std::isfinite(a) || !std::isfinite(b)) return false;
        float diff = std::fabs(a - b);
        return diff <= absTol + relTol * std::max(std::fabs(a), std::fabs(b));
    };

    auto nearVecTol = [&](const Vec3f& a, const Vec3f& b, float absTol = 1e-3f,
                          float relTol = 2e-3f) -> bool {
        return nearTol(a.x, b.x, absTol, relTol) && nearTol(a.y, b.y, absTol, relTol) &&
               nearTol(a.z, b.z, absTol, relTol);
    };

    auto nearF4Tol = [&](float4 a, float4 b, float absTol = 1e-3f, float relTol = 2e-3f) -> bool {
        return nearTol(a.x, b.x, absTol, relTol) && nearTol(a.y, b.y, absTol, relTol) &&
               nearTol(a.z, b.z, absTol, relTol) && nearTol(a.w, b.w, absTol, relTol);
    };

    auto verifyTierQueue =
        [&](ClosureQueue& q, bool isSpecialTier, const LayeredBottomSidecar* layBot,
            const std::vector<SyntheticHit>& allHits, const std::vector<ExpectedStage1>& allExp,
            const ClosureStage2Params& s2Params, const std::vector<ClosureStage2Result>& gpuS2,
            uint32_t* outMatchedCount) -> bool {
        uint32_t count = 0u;
        q.count.Download(&count, 1u);
        uint32_t expectedCount = 0u;
        for (const ExpectedStage1& e : allExp) {
            if ((e.expectedTier == ClosureTier::kSpecial) == isSpecialTier) ++expectedCount;
        }
        TEST_ASSERT(count == expectedCount, "ClosureQueue count mismatch vs expected tier count");
        if (count == 0u) {
            *outMatchedCount = 0u;
            return true;
        }

        auto downloadCount = [count](const auto& buf) {
            using ElemT = std::remove_const_t<std::remove_pointer_t<decltype(buf.Data())>>;
            std::vector<ElemT> out(count);
            buf.Download(out.data(), count);
            return out;
        };
        const auto dPx = downloadCount(q.px);
        const auto dPy = downloadCount(q.py);
        const auto dPz = downloadCount(q.pz);
        const auto dErr = downloadCount(q.errDist);
        const auto dWoOct = downloadCount(q.woOct);
        const auto dNgOct = downloadCount(q.ngOct);
        const auto dNsOct = downloadCount(q.nsOct);
        const auto dDpduOct = downloadCount(q.dpduOct);
        const auto dBetaR = downloadCount(q.betaR);
        const auto dBetaG = downloadCount(q.betaG);
        const auto dBetaB = downloadCount(q.betaB);
        const auto dPix = downloadCount(q.pixelIdx);
        const auto dHitFlags = downloadCount(q.hitFlags);
        const auto dDepthSt = downloadCount(q.rayDepthState);
        const auto dConeW = downloadCount(q.coneWidth);
        const auto dConeS = downloadCount(q.coneSpread);
        const auto dRayTime = downloadCount(q.rayTime);
        std::vector<SurfaceClosure> dClosures;
        q.DownloadClosures(&dClosures, count);
        const auto dMedIds = q.mediumStack.ids.DownloadVector();
        const auto dMedMeta = downloadCount(q.mediumStack.meta);
        const auto dHeroLam = downloadCount(q.spectral.heroLambda);
        const auto dBetaW = downloadCount(q.spectral.weightW);
        const auto dObjId = downloadCount(q.objectId.data);
        const auto dRayDiff = downloadCount(q.rayDiff.data);
        const auto dPathSt = downloadCount(q.pathState.data);

        std::vector<GpuMaterial> dBotMat;
        std::vector<GpuMaterialExt> dBotExt;
        if (isSpecialTier && layBot != nullptr && layBot->IsAllocated()) {
            dBotMat = downloadCount(layBot->botMat);
            dBotExt = downloadCount(layBot->botExt);
        }

        std::vector<bool> seen(allHits.size(), false);
        uint32_t matched = 0u;
        for (uint32_t slot = 0u; slot < count; ++slot) {
            uint32_t pix = dPix[slot];
            size_t hi = allHits.size();
            for (size_t k = 0u; k < allHits.size(); ++k) {
                if (allHits[k].pix == pix) {
                    hi = k;
                    break;
                }
            }
            TEST_ASSERT(hi < allHits.size(), "ClosureQueue emitted unknown pixelIdx");
            TEST_ASSERT(!seen[hi], "ClosureQueue emitted duplicate pixelIdx");
            seen[hi] = true;
            ++matched;

            const SyntheticHit& h = allHits[hi];
            const ExpectedStage1& e = allExp[hi];
            TEST_ASSERT((e.expectedTier == ClosureTier::kSpecial) == isSpecialTier,
                        "Closure routed to wrong tier");

            TEST_ASSERT(Near(dPx[slot], h.p.x, 1e-6f) && Near(dPy[slot], h.p.y, 1e-6f) &&
                            Near(dPz[slot], h.p.z, 1e-6f) && Near(dErr[slot], h.errDist, 1e-7f),
                        "ClosureQueue position/errDist passthrough mismatch");
            TEST_ASSERT(dWoOct[slot] == EncodeOctUnit(h.wo) && dNgOct[slot] == EncodeOctUnit(h.ng),
                        "ClosureQueue woOct or unflipped ngOct passthrough mismatch");
            TEST_ASSERT(Near(dBetaR[slot], h.beta.x, 1e-6f) &&
                            Near(dBetaG[slot], h.beta.y, 1e-6f) &&
                            Near(dBetaB[slot], h.beta.z, 1e-6f),
                        "ClosureQueue beta passthrough mismatch");
            TEST_ASSERT(dDepthSt[slot] == h.rayDepthState &&
                            Near(dConeW[slot], h.coneWidth, 1e-6f) &&
                            Near(dConeS[slot], h.coneSpread, 1e-6f) &&
                            Near(dRayTime[slot], h.rayTime, 1e-6f),
                        "ClosureQueue depth/cone/time passthrough mismatch");
            TEST_ASSERT(dHitFlags[slot] == e.hitFlags, "ClosureQueue hitFlags mismatch");

            Normal3f gpuNs = DecodeOctNormal(dNsOct[slot]);
            TEST_ASSERT(Length(Vec3f(gpuNs) - Vec3f(e.ns)) < 2e-3f,
                        "ClosureQueue post-normal/bump nsOct mismatch");
            if ((e.hitFlags & kClosureHitFlagHasTangent) != 0u) {
                Vec3f gpuTan = DecodeOctUnit(dDpduOct[slot]);
                Vec3f expTan = DecodeOctUnit(e.dpduOct);
                TEST_ASSERT(Length(gpuTan - expTan) < 2e-3f,
                            "ClosureQueue post-aniso dpduOct mismatch");
            } else {
                TEST_ASSERT(dDpduOct[slot] == 0u,
                            "ClosureQueue dpduOct must be 0 when kClosureHitFlagHasTangent unset");
            }

            MediumStack gpuMed = LoadMediumStack(dMedIds.data(), dMedMeta.data(), q.capacity, slot);
            TEST_ASSERT(gpuMed.meta == h.medStack.meta, "ClosureQueue mediumStack meta mismatch");
            for (int k = 0; k < kMaxMediumStackDepth; ++k) {
                if (MediumStackSlotRefCount(h.medStack, k) > 0u) {
                    TEST_ASSERT(gpuMed.ids[k] == h.medStack.ids[k],
                                "ClosureQueue mediumStack slot id mismatch");
                }
            }
            TEST_ASSERT(Near(dHeroLam[slot], h.heroLambda, 1e-5f) &&
                            Near(dBetaW[slot], h.betaW, 1e-6f),
                        "ClosureQueue spectral sidecar mismatch");
            TEST_ASSERT(dObjId[slot] == h.objectId, "ClosureQueue objectId sidecar mismatch");
            TEST_ASSERT(dRayDiff[slot].IsValid() == h.rayDiff.IsValid() &&
                            Near(dRayDiff[slot].rxO.x, h.rayDiff.rxO.x, 1e-6f) &&
                            Near(dRayDiff[slot].ryO.y, h.rayDiff.ryO.y, 1e-6f),
                        "ClosureQueue rayDiff sidecar mismatch");
            TEST_ASSERT(dPathSt[slot] == h.pathState, "ClosureQueue pathState sidecar mismatch");

            const SurfaceClosure& gc = dClosures[slot];
            const SurfaceClosure& ec = e.closure;
            TEST_ASSERT(gc.tier == ec.tier && gc.flags == ec.flags &&
                            gc.sourceMatId == ec.sourceMatId &&
                            gc.dielectricPriority == ec.dielectricPriority &&
                            gc.specialSubMatId == ec.specialSubMatId &&
                            gc.lobeCount == ec.lobeCount && gc.sssMode == ec.sssMode,
                        "SurfaceClosure discrete header field mismatch");
            TEST_ASSERT(nearTol(gc.mediumEta1, ec.mediumEta1, 1e-4f) &&
                            nearTol(gc.dispersionAbbe, ec.dispersionAbbe, 1e-4f) &&
                            nearTol(gc.iridescence, ec.iridescence, 1e-4f) &&
                            nearTol(gc.iridescenceIor, ec.iridescenceIor, 1e-4f) &&
                            nearTol(gc.iridescenceThicknessNm, ec.iridescenceThicknessNm, 1e-3f) &&
                            nearTol(gc.opaqueScale, ec.opaqueScale, 1e-4f) &&
                            nearTol(gc.coatWeight, ec.coatWeight, 1e-4f) &&
                            nearVecTol(gc.coatColor, ec.coatColor, 1e-4f) &&
                            nearVecTol(gc.sheenColor, ec.sheenColor, 1e-4f) &&
                            nearTol(gc.sheenRoughness, ec.sheenRoughness, 1e-4f) &&
                            nearTol(gc.hairH, ec.hairH, 1e-4f) &&
                            nearTol(gc.hairDualScatter, ec.hairDualScatter, 1e-4f) &&
                            nearVecTol(gc.aovAlbedo, ec.aovAlbedo, 2e-3f) &&
                            nearTol(gc.aovRoughness, ec.aovRoughness, 2e-3f) &&
                            nearTol(gc.aovMetallic, ec.aovMetallic, 2e-3f) &&
                            nearVecTol(gc.emission, ec.emission, 2e-3f),
                        "SurfaceClosure scalar/color header field mismatch");

            for (uint8_t li = 0u; li < ec.lobeCount; ++li) {
                const ClosureLobe& gl = gc.lobes[li];
                const ClosureLobe& el = ec.lobes[li];
                TEST_ASSERT(gl.kind == el.kind && gl.fresnelKind == el.fresnelKind &&
                                gl.attenKind == el.attenKind && gl.spdSlot == el.spdSlot &&
                                gl.flags == el.flags,
                            "ClosureLobe metadata mismatch");
                TEST_ASSERT(nearVecTol(gl.colorA, el.colorA, 2e-3f) &&
                                nearVecTol(gl.colorB, el.colorB, 2e-3f) &&
                                nearTol(gl.weight, el.weight, 1e-3f) &&
                                nearTol(gl.sampleWeight, el.sampleWeight, 1e-3f) &&
                                nearTol(gl.roughnessU, el.roughnessU, 2e-3f) &&
                                nearTol(gl.roughnessV, el.roughnessV, 2e-3f) &&
                                nearTol(gl.eta, el.eta, 1e-4f) &&
                                nearTol(gl.param0, el.param0, 1e-3f) &&
                                nearTol(gl.param1, el.param1, 1e-3f) &&
                                nearTol(gl.param2, el.param2, 1e-3f),
                            "ClosureLobe continuous parameter mismatch");
            }

            if (e.hasBotMat) {
                TEST_ASSERT(slot < dBotMat.size(), "layeredBotMat sidecar missing slot");
                TEST_ASSERT(dBotMat[slot].type == e.botMat.type &&
                                nearVecTol(dBotMat[slot].albedo, e.botMat.albedo, 2e-3f) &&
                                nearTol(dBotMat[slot].roughness, e.botMat.roughness, 2e-3f) &&
                                nearTol(dBotMat[slot].metallic, e.botMat.metallic, 2e-3f) &&
                                nearVecTol(dBotMat[slot].sheenColor, e.botMat.sheenColor, 2e-3f),
                            "layeredBotMat evaluated material mismatch");
                if (e.hasBotExt) {
                    TEST_ASSERT((dHitFlags[slot] & kClosureHitFlagHasLayeredBotExt) != 0u &&
                                    slot < dBotExt.size(),
                                "layeredBotExt flag or storage missing");
                    TEST_ASSERT(nearTol(dBotExt[slot].transmissionWeight,
                                        e.botExt.transmissionWeight, 2e-3f) &&
                                    nearTol(dBotExt[slot].coatIor, e.botExt.coatIor, 1e-4f),
                                "layeredBotExt evaluated parameter mismatch");
                } else {
                    TEST_ASSERT((dHitFlags[slot] & kClosureHitFlagHasLayeredBotExt) == 0u,
                                "kClosureHitFlagHasLayeredBotExt set when bottom has no ext");
                }
            }

            const ClosureStage2Result& gr = gpuS2[slot];
            bool hasTan = (dHitFlags[slot] & kClosureHitFlagHasTangent) != 0u;
            Frame frame = hasTan ? Frame::FromZAndTangent(gpuNs, DecodeOctUnit(dDpduOct[slot]))
                                 : Frame::FromZ(gpuNs);
            Vec3f woLocal = frame.ToLocal(DecodeOctUnit(dWoOct[slot]));
            Vec3f wiLocal = Normalize(s2Params.wiLocal);

            uint32_t topMedId = LoadTopDielectricMatId(dMedIds.data(), dMedMeta.data(), q.capacity,
                                                       slot, sc.materials.data());
            ClosureSpectralContext hostSctx{};
            hostSctx.dielectricELut = kDielectricELutHost;
            hostSctx.dielectricEAvgLut = kDielectricEAvgHost;
            hostSctx.sheenLtcLut = kSheenLtcLutHost;
            hostSctx.materials = sc.materials.data();
            hostSctx.materialExt = sc.materialExt.data();
            hostSctx.materialCount = static_cast<uint32_t>(sc.materials.size());
            hostSctx.layerSeed = s2Params.layerSeed;
            hostSctx.rgb2specLut = kRgb2SpecLutHost;
            hostSctx.topMedMatId = topMedId;
            hostSctx.etaTMedMatId = 0xFFFFFFFFu;
            if (isSpecialTier && ClosureHasFlag(gc, kClosureFlagLayered) && slot < dBotMat.size()) {
                hostSctx.layeredBotMat = &dBotMat[slot];
                if ((dHitFlags[slot] & kClosureHitFlagHasLayeredBotExt) != 0u &&
                    slot < dBotExt.size()) {
                    hostSctx.layeredBotExt = &dBotExt[slot];
                }
            }
            ClosureEvalContext hostCtx = ToClosureEvalContext(hostSctx);

            SampledWavelengths sw{};
            float heroLam = (dHeroLam[slot] != 0.0f) ? dHeroLam[slot] : s2Params.defaultHeroLambda;
            ReconstructHeroWavelengths(heroLam, &sw);

            ClosureEvalResult hEv =
                isSpecialTier
                    ? EvalClosure(gc, woLocal, wiLocal, hostCtx, s2Params.lobeMask)
                    : EvalClosureStandard(gc, woLocal, wiLocal, hostCtx, s2Params.lobeMask);
            ClosureSample hSp =
                isSpecialTier ? SampleClosure(gc, woLocal, s2Params.uSample, s2Params.uChoice,
                                              hostCtx, s2Params.lobeMask)
                              : SampleClosureStandard(gc, woLocal, s2Params.uSample,
                                                      s2Params.uChoice, hostCtx, s2Params.lobeMask);
            ClosureSpectralEvalResult hSev =
                isSpecialTier
                    ? EvalClosureSpectral4(gc, woLocal, wiLocal, sw, hostSctx, s2Params.lobeMask)
                    : EvalClosureStandardSpectral4(gc, woLocal, wiLocal, sw, hostSctx,
                                                   s2Params.lobeMask);
            ClosureSpectralSample hSsp =
                isSpecialTier
                    ? SampleClosureSpectral4(gc, woLocal, s2Params.uSample, s2Params.uChoice, sw,
                                             hostSctx, s2Params.lobeMask)
                    : SampleClosureStandardSpectral4(gc, woLocal, s2Params.uSample,
                                                     s2Params.uChoice, sw, hostSctx,
                                                     s2Params.lobeMask);

            auto packFlagsHost = [](const ClosureSample& s, bool termSec) -> uint32_t {
                uint32_t f = 0u;
                if (s.valid) f |= 1u << 0u;
                if (s.isDelta) f |= 1u << 1u;
                if (s.isTransmission) f |= 1u << 2u;
                if (s.isDiffuse) f |= 1u << 3u;
                if (termSec) f |= 1u << 4u;
                return f;
            };

            TEST_ASSERT(nearVecTol(gr.rgbEvalF, hEv.f, 2e-3f, 5e-3f) &&
                            nearTol(gr.rgbEvalPdfFwd, hEv.pdfFwd, 2e-3f, 5e-3f) &&
                            nearTol(gr.rgbEvalPdfRev, hEv.pdfRev, 2e-3f, 5e-3f),
                        "GPU Stage 2 RGB EvalClosure parity mismatch vs host reference");
            TEST_ASSERT(gr.rgbSampleFlags == packFlagsHost(hSp, false) &&
                            nearVecTol(gr.rgbSampleWi, hSp.wiLocal, 2e-3f, 5e-3f) &&
                            nearVecTol(gr.rgbSampleF, hSp.f, 2e-3f, 5e-3f) &&
                            nearTol(gr.rgbSamplePdfFwd, hSp.pdfFwd, 2e-3f, 5e-3f) &&
                            nearTol(gr.rgbSamplePdfRev, hSp.pdfRev, 2e-3f, 5e-3f),
                        "GPU Stage 2 RGB SampleClosure parity mismatch vs host reference");
            TEST_ASSERT(nearF4Tol(gr.specEvalF4, hSev.f4, 2e-3f, 5e-3f) &&
                            nearTol(gr.specEvalPdfFwd, hSev.pdfFwd, 2e-3f, 5e-3f) &&
                            nearTol(gr.specEvalPdfRev, hSev.pdfRev, 2e-3f, 5e-3f),
                        "GPU Stage 2 Spectral4 EvalClosure parity mismatch vs host reference");
            TEST_ASSERT(gr.specSampleFlags == packFlagsHost(hSsp.sample, hSsp.terminateSecondary) &&
                            nearVecTol(gr.specSampleWi, hSsp.sample.wiLocal, 2e-3f, 5e-3f) &&
                            nearF4Tol(gr.specSampleW4, hSsp.w4, 2e-3f, 5e-3f) &&
                            nearTol(gr.specSamplePdfFwd, hSsp.sample.pdfFwd, 2e-3f, 5e-3f) &&
                            nearTol(gr.specSamplePdfRev, hSsp.sample.pdfRev, 2e-3f, 5e-3f),
                        "GPU Stage 2 Spectral4 SampleClosure parity mismatch vs host reference");
        }

        *outMatchedCount = matched;
        return true;
    };

    const ClosureStage2Params s2Params{};
    MaterialEvalQueue matQ;
    ClosureQueues closureQ;
    DeviceBuffer<ClosureStage2Result> dS2Std(64u);
    DeviceBuffer<ClosureStage2Result> dS2Spec(64u);
    dS2Std.Zero();
    dS2Spec.Zero();

    std::vector<SyntheticHit> stdHits;
    {
        SyntheticHit hMatte = makeHit(10u, mMatte,
                                      kMatFlagPrimaryAov | kMatFlagHasTangent |
                                          kMatFlagBitangentSignNeg | kMatFlagDeferredAlpha);
        hMatte.vcolPacked = packVcol(Vec3f(0.80f, 0.50f, 0.90f));
        stdHits.push_back(hMatte);

        stdHits.push_back(makeHit(11u, mMirror, kMatFlagFromNonSms));

        SyntheticHit hGlass = makeHit(12u, mGlassSmooth, kMatFlagFromAreaLight);
        hGlass.medStack = kMedStackInGlass;
        stdHits.push_back(hGlass);

        stdHits.push_back(makeHit(13u, mGlassRough, 0u));
        stdHits.push_back(makeHit(14u, mMetal, kMatFlagHasTangent));
        stdHits.push_back(makeHit(15u, mPlastic, kMatFlagPrimaryAov));
        stdHits.push_back(makeHit(16u, mSubstrate, 0u));

        SyntheticHit hTrans = makeHit(17u, mTranslucent, 0u);
        hTrans.vcolPacked = packVcol(Vec3f(0.60f, 0.75f, 0.85f));
        stdHits.push_back(hTrans);

        stdHits.push_back(makeHit(18u, mPrinUber, kMatFlagHasTangent | kMatFlagPrimaryAov));
        stdHits.push_back(makeHit(19u, mPrinProc, kMatFlagPrimaryAov));
        stdHits.push_back(makeHit(20u, mInterface, 0u));
        stdHits.push_back(makeHit(21u, mUnlit, kMatFlagPrimaryAov));
        stdHits.push_back(makeHit(22u, mHoldout, kMatFlagPrimaryAov));
        stdHits.push_back(makeHit(23u, mShadowCatcher, kMatFlagPrimaryAov));
    }

    closureQ.Resize(64u, false);
    TEST_ASSERT(closureQ.standard.capacity == 64u && closureQ.special.capacity == 0u &&
                    !closureQ.layeredBottom.IsAllocated(),
                "ClosureQueues::Resize(cap, false) must keep special/layeredBottom unallocated");
    closureQ.EnsureMediumStackAllocated();
    closureQ.standard.mediumStack.Reset(nullptr);
    closureQ.EnsureSpectralAllocated();
    closureQ.EnsureObjectIdAllocated();
    closureQ.EnsureRayDiffAllocated();
    closureQ.EnsurePathStateAllocated();

    uploadMaterialHits(stdHits, matQ);
    kernels::LaunchEvalProceduralShaders(1u, sceneView, matQ.GetView(), nullptr);
    closureQ.ResetCountsAsync(nullptr);
    kernels::LaunchEvalSurfaceClosure(false, 1u, sceneView, matQ.GetView(), closureQ.GetView(),
                                      kDepth, kSampleIdx, kActiveWidth, kSamplerCfg,
                                      kBounceCtrlDefault, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(nullptr));

    LaunchTestClosureStage2Standard(sceneView, closureQ.standard.GetView(), s2Params,
                                    dS2Std.Data());
    std::vector<ClosureStage2Result> pass1S2 = dS2Std.DownloadVector();

    std::vector<ExpectedStage1> pass1Exp;
    pass1Exp.reserve(stdHits.size());
    for (const SyntheticHit& h : stdHits) {
        pass1Exp.push_back(evalHostStage1(h, false, kBounceCtrlDefault));
    }
    uint32_t pass1Matched = 0u;
    TEST_ASSERT(verifyTierQueue(closureQ.standard, false, nullptr, stdHits, pass1Exp, s2Params,
                                pass1S2, &pass1Matched),
                "Pass 1 (standard-only) verification failed");
    TEST_ASSERT(pass1Matched == static_cast<uint32_t>(stdHits.size()),
                "Pass 1 matched count mismatch");

    closureQ.EnsureLayeredBottomAllocated(64u);
    closureQ.special.mediumStack.Reset(nullptr);
    TEST_ASSERT(
        closureQ.special.capacity == 64u && closureQ.layeredBottom.IsAllocated() &&
            closureQ.special.mediumStack.IsAllocated() && closureQ.special.spectral.IsAllocated() &&
            closureQ.special.objectId.IsAllocated() && closureQ.special.rayDiff.IsAllocated() &&
            closureQ.special.pathState.IsAllocated(),
        "EnsureLayeredBottomAllocated failed to allocate special or mirror sidecars");

    std::vector<SyntheticHit> fullHits = stdHits;
    fullHits.push_back(makeHit(30u, mSubsurface, kMatFlagPrimaryAov));

    SyntheticHit hHair = makeHit(31u, mHair, kMatFlagHasTangent);
    hHair.uv = Vec2f(0.25f, 0.80f);
    fullHits.push_back(hHair);

    fullHits.push_back(makeHit(32u, mLayeredCollapseAir, kMatFlagPrimaryAov));

    SyntheticHit hLayColMed = makeHit(33u, mLayeredCollapseMed, 0u);
    hLayColMed.medStack = kMedStackInGlass;
    fullHits.push_back(hLayColMed);

    SyntheticHit hLaySpec = makeHit(34u, mLayeredSpecial, kMatFlagHasTangent | kMatFlagPrimaryAov);
    hLaySpec.vcolPacked = packVcol(Vec3f(0.85f, 0.70f, 0.90f));
    fullHits.push_back(hLaySpec);

    fullHits.push_back(makeHit(35u, mLayeredNoBotExt, 0u));

    const uint32_t pixMixToStd = findMixPixel(40u, 0.96f, 0.96f, true, true);
    fullHits.push_back(makeHit(pixMixToStd, mMixHop1ToStd, 0u));

    const uint32_t pixMixToSpec = findMixPixel(pixMixToStd + 1u, 0.96f, 0.96f, true, true);
    SyntheticHit hMixSpec = makeHit(pixMixToSpec, mMixHop1ToSpec, kMatFlagHasTangent);
    hMixSpec.uv = Vec2f(0.50f, 0.20f);
    fullHits.push_back(hMixSpec);

    uploadMaterialHits(fullHits, matQ);
    kernels::LaunchEvalProceduralShaders(1u, sceneView, matQ.GetView(), nullptr);
    closureQ.ResetCountsAsync(nullptr);
    kernels::LaunchEvalSurfaceClosure(true, 1u, sceneView, matQ.GetView(), closureQ.GetView(),
                                      kDepth, kSampleIdx, kActiveWidth, kSamplerCfg,
                                      kBounceCtrlDefault, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(nullptr));

    LaunchTestClosureStage2Standard(sceneView, closureQ.standard.GetView(), s2Params,
                                    dS2Std.Data());
    LaunchTestClosureStage2Special(sceneView, closureQ.GetView(), s2Params, dS2Spec.Data());
    std::vector<ClosureStage2Result> pass2S2Std = dS2Std.DownloadVector();
    std::vector<ClosureStage2Result> pass2S2Spec = dS2Spec.DownloadVector();

    std::vector<ExpectedStage1> pass2Exp;
    pass2Exp.reserve(fullHits.size());
    for (const SyntheticHit& h : fullHits) {
        pass2Exp.push_back(evalHostStage1(h, true, kBounceCtrlDefault));
    }
    uint32_t pass2StdMatched = 0u;
    uint32_t pass2SpecMatched = 0u;
    TEST_ASSERT(verifyTierQueue(closureQ.standard, false, nullptr, fullHits, pass2Exp, s2Params,
                                pass2S2Std, &pass2StdMatched),
                "Pass 2 (standard tier) verification failed");
    TEST_ASSERT(verifyTierQueue(closureQ.special, true, &closureQ.layeredBottom, fullHits, pass2Exp,
                                s2Params, pass2S2Spec, &pass2SpecMatched),
                "Pass 2 (special tier) verification failed");
    TEST_ASSERT(pass2StdMatched == static_cast<uint32_t>(stdHits.size()) + 3u &&
                    pass2SpecMatched == 5u,
                "Pass 2 tier split counts mismatch (expected std+3 collapsed/mix, 5 special)");

    const uint32_t kRegBounceCtrl = PackBounceControl(-1, -1, -1, -1, true);
    std::vector<SyntheticHit> regHits;
    {
        SyntheticHit hMirNoReg = makeHit(200u, mMirror, 0u);
        hMirNoReg.pathState = 0u;
        regHits.push_back(hMirNoReg);

        SyntheticHit hMirReg = makeHit(201u, mMirror, 0u);
        hMirReg.pathState = SetPathNonSpecular(0u);
        regHits.push_back(hMirReg);

        SyntheticHit hGlassNoReg = makeHit(202u, mGlassSmooth, 0u);
        hGlassNoReg.pathState = 0u;
        regHits.push_back(hGlassNoReg);

        SyntheticHit hGlassReg = makeHit(203u, mGlassSmooth, 0u);
        hGlassReg.pathState = SetPathNonSpecular(0u);
        regHits.push_back(hGlassReg);

        SyntheticHit hIfcReg = makeHit(204u, mInterface, 0u);
        hIfcReg.pathState = SetPathNonSpecular(0u);
        regHits.push_back(hIfcReg);

        SyntheticHit hHairReg = makeHit(205u, mHair, kMatFlagHasTangent);
        hHairReg.pathState = SetPathNonSpecular(0u);
        hHairReg.uv = Vec2f(0.4f, 0.7f);
        regHits.push_back(hHairReg);

        SyntheticHit hLayReg = makeHit(206u, mLayeredSpecial, kMatFlagHasTangent);
        hLayReg.pathState = SetPathNonSpecular(0u);
        regHits.push_back(hLayReg);
    }

    uploadMaterialHits(regHits, matQ);
    kernels::LaunchEvalProceduralShaders(1u, sceneView, matQ.GetView(), nullptr);
    closureQ.ResetCountsAsync(nullptr);
    kernels::LaunchEvalSurfaceClosure(true, 1u, sceneView, matQ.GetView(), closureQ.GetView(),
                                      kDepth, kSampleIdx, kActiveWidth, kSamplerCfg, kRegBounceCtrl,
                                      nullptr);
    CUDA_CHECK(cudaStreamSynchronize(nullptr));

    LaunchTestClosureStage2Standard(sceneView, closureQ.standard.GetView(), s2Params,
                                    dS2Std.Data());
    LaunchTestClosureStage2Special(sceneView, closureQ.GetView(), s2Params, dS2Spec.Data());
    std::vector<ClosureStage2Result> pass3S2Std = dS2Std.DownloadVector();
    std::vector<ClosureStage2Result> pass3S2Spec = dS2Spec.DownloadVector();

    std::vector<ExpectedStage1> pass3Exp;
    pass3Exp.reserve(regHits.size());
    for (const SyntheticHit& h : regHits) {
        pass3Exp.push_back(evalHostStage1(h, true, kRegBounceCtrl));
    }
    uint32_t pass3StdMatched = 0u;
    uint32_t pass3SpecMatched = 0u;
    TEST_ASSERT(verifyTierQueue(closureQ.standard, false, nullptr, regHits, pass3Exp, s2Params,
                                pass3S2Std, &pass3StdMatched),
                "Pass 3 (regularized standard tier) verification failed");
    TEST_ASSERT(verifyTierQueue(closureQ.special, true, &closureQ.layeredBottom, regHits, pass3Exp,
                                s2Params, pass3S2Spec, &pass3SpecMatched),
                "Pass 3 (regularized special tier) verification failed");
    TEST_ASSERT(pass3StdMatched == 5u && pass3SpecMatched == 2u,
                "Pass 3 regularized tier split count mismatch");

    {
        std::vector<uint32_t> dStdPix(pass3StdMatched);
        std::vector<SurfaceClosure> dStdCl;
        closureQ.standard.pixelIdx.Download(dStdPix.data(), pass3StdMatched);
        closureQ.standard.DownloadClosures(&dStdCl, pass3StdMatched);
        for (uint32_t s = 0u; s < pass3StdMatched; ++s) {
            if (dStdPix[s] == 200u) {
                TEST_ASSERT(static_cast<ClosureLobeKind>(dStdCl[s].lobes[0].kind) ==
                                ClosureLobeKind::kDeltaReflect,
                            "Unregularized mirror must stay kDeltaReflect");
            } else if (dStdPix[s] == 201u) {
                TEST_ASSERT(
                    static_cast<ClosureLobeKind>(dStdCl[s].lobes[0].kind) ==
                            ClosureLobeKind::kMicrofacetReflect &&
                        Near(dStdCl[s].lobes[0].roughnessU, kPathRegularizeMinRoughness, 1e-5f),
                    "Regularized mirror must convert to kMicrofacetReflect at r=0.15");
            } else if (dStdPix[s] == 202u) {
                TEST_ASSERT(static_cast<ClosureLobeKind>(dStdCl[s].lobes[0].kind) ==
                                ClosureLobeKind::kDeltaGlass,
                            "Unregularized glass must stay kDeltaGlass");
            } else if (dStdPix[s] == 203u) {
                TEST_ASSERT(
                    static_cast<ClosureLobeKind>(dStdCl[s].lobes[0].kind) ==
                            ClosureLobeKind::kMicrofacetGlass &&
                        Near(dStdCl[s].lobes[0].roughnessU, kPathRegularizeMinRoughness, 1e-5f),
                    "Regularized glass must convert to kMicrofacetGlass at r=0.15");
            } else if (dStdPix[s] == 204u) {
                TEST_ASSERT(ClosureIsInterface(dStdCl[s]) &&
                                (dStdCl[s].lobes[0].flags & kLobeFlagDelta) != 0u,
                            "Regularization must leave kInterface delta untouched");
            }
        }
        std::vector<uint32_t> dSpecPix(pass3SpecMatched);
        std::vector<SurfaceClosure> dSpecCl;
        std::vector<GpuMaterial> dSpecBot(pass3SpecMatched);
        closureQ.special.pixelIdx.Download(dSpecPix.data(), pass3SpecMatched);
        closureQ.special.DownloadClosures(&dSpecCl, pass3SpecMatched);
        closureQ.layeredBottom.botMat.Download(dSpecBot.data(), pass3SpecMatched);
        for (uint32_t s = 0u; s < pass3SpecMatched; ++s) {
            if (dSpecPix[s] == 205u) {
                TEST_ASSERT(
                    Near(dSpecCl[s].lobes[0].roughnessU, kPathRegularizeMinRoughness, 1e-5f) &&
                        Near(dSpecCl[s].lobes[0].roughnessV, kPathRegularizeMinRoughness, 1e-5f),
                    "Regularized kHair must clamp roughnessU/V to 0.15");
            } else if (dSpecPix[s] == 206u) {
                TEST_ASSERT(
                    Near(dSpecCl[s].lobes[0].roughnessU, kPathRegularizeMinRoughness, 1e-5f) &&
                        Near(dSpecBot[s].roughness, kPathRegularizeMinRoughness, 1e-5f),
                    "Regularized kLayered must clamp both top closure and layeredBotMat");
            }
        }
    }

    std::printf("[PASS] TestWaveA2ClosureStage1GpuOracle "
                "(pass1=%u pass2=(%u std, %u spec) pass3Reg=(%u std, %u spec))\n",
                pass1Matched, pass2StdMatched, pass2SpecMatched, pass3StdMatched, pass3SpecMatched);
    return true;
}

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

    struct MaskMetrics {
        uint32_t count = 0u;
        uint32_t interior = 0u;
        double meanLum = 0.0;
        double refMeanLum = 0.0;
        Vec3f meanAlb{0.0f};
        float rgbRmse = 0.0f;
        float lapRms = 0.0f;
        float refLapRms = 0.0f;
        float peakLum = 0.0f;
    };

    auto computeMask = [](const std::vector<float>& img, const std::vector<float>& ref,
                          const std::vector<uint32_t>& objIds, uint32_t targetId, uint32_t w,
                          uint32_t h, const std::vector<float>* alb = nullptr) -> MaskMetrics {
        MaskMetrics m{};
        double sum = 0.0;
        double refSum = 0.0;
        double sqDiff = 0.0;
        double lapSq = 0.0;
        double refLapSq = 0.0;
        double albR = 0.0;
        double albG = 0.0;
        double albB = 0.0;
        auto lumAt = [](const std::vector<float>& buf, size_t idx) -> double {
            const size_t k = idx * 3u;
            return static_cast<double>(Luminance(Vec3f(buf[k], buf[k + 1u], buf[k + 2u])));
        };
        for (uint32_t y = 1u; y + 1u < h; ++y) {
            for (uint32_t x = 1u; x + 1u < w; ++x) {
                const size_t pIdx = static_cast<size_t>(y) * w + x;
                if (objIds[pIdx] != targetId) continue;
                ++m.count;
                const double l = lumAt(img, pIdx);
                sum += l;
                if (static_cast<float>(l) > m.peakLum) m.peakLum = static_cast<float>(l);
                if (!ref.empty()) {
                    refSum += lumAt(ref, pIdx);
                    for (size_t ch = 0u; ch < 3u; ++ch) {
                        const double d = static_cast<double>(img[pIdx * 3u + ch]) -
                                         static_cast<double>(ref[pIdx * 3u + ch]);
                        sqDiff += d * d;
                    }
                }
                if (alb != nullptr) {
                    albR += static_cast<double>((*alb)[pIdx * 3u + 0u]);
                    albG += static_cast<double>((*alb)[pIdx * 3u + 1u]);
                    albB += static_cast<double>((*alb)[pIdx * 3u + 2u]);
                }
                if (objIds[pIdx - 1u] == targetId && objIds[pIdx + 1u] == targetId &&
                    objIds[pIdx - w] == targetId && objIds[pIdx + w] == targetId) {
                    const double dImg = l - 0.25 * (lumAt(img, pIdx - 1u) + lumAt(img, pIdx + 1u) +
                                                    lumAt(img, pIdx - w) + lumAt(img, pIdx + w));
                    lapSq += dImg * dImg;
                    if (!ref.empty()) {
                        const double dRef = lumAt(ref, pIdx) -
                                            0.25 * (lumAt(ref, pIdx - 1u) + lumAt(ref, pIdx + 1u) +
                                                    lumAt(ref, pIdx - w) + lumAt(ref, pIdx + w));
                        refLapSq += dRef * dRef;
                    }
                    ++m.interior;
                }
            }
        }
        if (m.count > 0u) {
            const double invC = 1.0 / static_cast<double>(m.count);
            m.meanLum = sum * invC;
            m.refMeanLum = refSum * invC;
            m.rgbRmse = static_cast<float>(std::sqrt(sqDiff / static_cast<double>(m.count * 3u)));
            if (alb != nullptr) {
                m.meanAlb = Vec3f(static_cast<float>(albR * invC), static_cast<float>(albG * invC),
                                  static_cast<float>(albB * invC));
            }
        }
        if (m.interior > 0u) {
            const double invI = 1.0 / static_cast<double>(m.interior);
            m.lapRms = static_cast<float>(std::sqrt(lapSq * invI));
            m.refLapRms = static_cast<float>(std::sqrt(refLapSq * invI));
        }
        return m;
    };

    struct RenderOut {
        std::vector<float> color;
        std::vector<float> indirect;
        std::vector<float> albedo;
        std::vector<uint32_t> objectId;
        float meanLum = 0.0f;
        bool valid = false;
    };

    auto runRender = [](WavefrontIntegrator* integ, const SceneResource& res,
                        const CameraParams& cam, const RenderSettings& settings, uint32_t spp,
                        bool wantExtras) -> RenderOut {
        RenderOut out{};
        integ->ResetFilm();
        integ->RenderSamples(res, cam, settings, spp);
        integ->ResolveAOVs();
        out.color = integ->Film().linearColor.DownloadVector();
        out.valid = AllFiniteBuffer(out.color);
        if (!out.valid) return out;
        out.meanLum = MeanImageLuminance(out.color);
        if (wantExtras) {
            out.indirect = integ->Film().linearIndirect.DownloadVector();
            out.albedo = integ->Film().linearAlbedo.DownloadVector();
            out.objectId = integ->Film().objectId.DownloadVector();
            out.valid = AllFiniteBuffer(out.indirect) && AllFiniteBuffer(out.albedo);
        }
        return out;
    };

    auto relDiff = [](double a, double b) -> float {
        return static_cast<float>(std::fabs(a - b) / std::max(1e-4, std::fabs(b)));
    };

    // -----------------------------------------------------------------------
    // Part A: kMaterials kPlastic (roughness=0.16) coat-speckle reduction (momonga-7t9)
    // -----------------------------------------------------------------------
    MaskMetrics plSplitCw{};
    MaskMetrics plUnsplitCw{};
    MaskMetrics plSplitOx{};
    MaskMetrics plSplitSpecCw{};
    MaskMetrics plSplitSpecOx{};
    float partAOxRel = 0.0f;
    float partASpecOxRel = 0.0f;
    {
        SceneData matSc = CreateBuiltinScene(BuiltinSceneId::kMaterials);
        const CameraParams& cam = matSc.ActiveCamera();
        uint32_t plasticObjId = 0u;
        Vec3f plasticAlbedo(0.0f);
        for (size_t mi = 0u; mi < matSc.materials.size(); ++mi) {
            if (static_cast<MaterialType>(matSc.materials[mi].type) == MaterialType::kPlastic) {
                plasticObjId = static_cast<uint32_t>(mi) + 1u;
                plasticAlbedo = matSc.materials[mi].albedo;
                break;
            }
        }
        TEST_ASSERT(plasticObjId != 0u, "kMaterials scene must contain a kPlastic sphere");

        SceneResource resCw;
        resCw.Build(matSc, 0u, "", RayTraceBackend::kCWBVH8);
        SceneResource resOx;
        resOx.Build(matSc, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(resOx.UsingOptix(), "Part A OptiX backend must be active");

        const uint32_t wA = 64u;
        const uint32_t hA = 64u;
        WavefrontIntegrator integ;
        integ.Initialize(wA, hA);

        RenderSettings ptRgb{};
        ptRgb.integrator = IntegratorType::kPath;
        ptRgb.maxDepth = 8;
        ptRgb.pixelFilter = PixelFilterType::kBox;
        ptRgb.filterRadius = 0.5f;

        RenderSettings sppmSplit = ptRgb;
        sppmSplit.integrator = IntegratorType::kSppm;
        sppmSplit.sppmPhotonsPerIter = 24576u;
        sppmSplit.sppmInitialRadius = 0.12f;
        TEST_ASSERT(sppmSplit.sppmGlossyThreshold >= 0.25f,
                    "Default SPPM glossy threshold must stay >= 0.25 to split kPlastic coat");
        sppmSplit.sppmGlossyThreshold = 0.25f;

        RenderSettings sppmUnsplit = sppmSplit;
        sppmUnsplit.sppmGlossyThreshold = 0.05f;

        RenderSettings ptSpec = ptRgb;
        ptSpec.enableSpectral = true;
        RenderSettings sppmSplitSpec = sppmSplit;
        sppmSplitSpec.enableSpectral = true;

        RenderOut ptOut = runRender(&integ, resCw, cam, ptRgb, 16u, true);
        RenderOut splitCwOut = runRender(&integ, resCw, cam, sppmSplit, 8u, false);
        RenderOut unsplitCwOut = runRender(&integ, resCw, cam, sppmUnsplit, 8u, false);
        RenderOut splitOxOut = runRender(&integ, resOx, cam, sppmSplit, 8u, false);

        RenderOut ptSpecOut = runRender(&integ, resCw, cam, ptSpec, 16u, false);
        RenderOut splitSpecCwOut = runRender(&integ, resCw, cam, sppmSplitSpec, 8u, false);
        RenderOut splitSpecOxOut = runRender(&integ, resOx, cam, sppmSplitSpec, 8u, false);

        TEST_ASSERT(ptOut.valid && splitCwOut.valid && unsplitCwOut.valid && splitOxOut.valid &&
                        ptSpecOut.valid && splitSpecCwOut.valid && splitSpecOxOut.valid,
                    "Part A kMaterials renders produced non-finite values");
        TEST_ASSERT(ptOut.meanLum > 0.05f && splitCwOut.meanLum > 0.05f &&
                        splitSpecCwOut.meanLum > 0.05f,
                    "Part A kMaterials render unexpectedly dark");

        plSplitCw = computeMask(splitCwOut.color, ptOut.color, ptOut.objectId, plasticObjId, wA, hA,
                                &ptOut.albedo);
        plUnsplitCw =
            computeMask(unsplitCwOut.color, ptOut.color, ptOut.objectId, plasticObjId, wA, hA);
        plSplitOx =
            computeMask(splitOxOut.color, ptOut.color, ptOut.objectId, plasticObjId, wA, hA);
        plSplitSpecCw = computeMask(splitSpecCwOut.color, ptSpecOut.color, ptOut.objectId,
                                    plasticObjId, wA, hA);
        plSplitSpecOx = computeMask(splitSpecOxOut.color, ptSpecOut.color, ptOut.objectId,
                                    plasticObjId, wA, hA);

        TEST_ASSERT(plSplitCw.count >= 200u && plSplitCw.interior >= 150u,
                    "Part A blue kPlastic sphere mask unexpectedly small");
        TEST_ASSERT(MaxComponent(Abs(plSplitCw.meanAlb - plasticAlbedo)) < 0.05f,
                    "Part A blue kPlastic sphere albedo mismatch");
        TEST_ASSERT(relDiff(plSplitCw.meanLum, plSplitCw.refMeanLum) < 0.10f &&
                        relDiff(plSplitSpecCw.meanLum, plSplitSpecCw.refMeanLum) < 0.10f,
                    "Part A kPlastic SPPM mean luminance must match PT within < 10%");
        TEST_ASSERT(plSplitCw.lapRms < plUnsplitCw.lapRms * 0.72f &&
                        plSplitCw.rgbRmse < plUnsplitCw.rgbRmse * 0.90f,
                    "Part A roughness-split SPPM must reduce coat-speckle lapRms and RMSE vs "
                    "unsplit SPPM (momonga-7t9)");
        TEST_ASSERT(plSplitCw.lapRms < 0.09f && plSplitSpecCw.lapRms < 0.09f,
                    "Part A kPlastic SPPM spatial speckle exceeded bound");

        partAOxRel = relDiff(splitOxOut.meanLum, splitCwOut.meanLum);
        partASpecOxRel = relDiff(splitSpecOxOut.meanLum, splitSpecCwOut.meanLum);
        TEST_ASSERT(partAOxRel < 0.02f && partASpecOxRel < 0.02f &&
                        relDiff(plSplitOx.meanLum, plSplitCw.meanLum) < 0.02f &&
                        relDiff(plSplitSpecOx.meanLum, plSplitSpecCw.meanLum) < 0.02f,
                    "Part A kMaterials SPPM CWBVH8 vs OptiX parity failed");
        TEST_ASSERT(relDiff(plSplitSpecCw.meanLum, plSplitCw.meanLum) < 0.10f,
                    "Part A kPlastic SPPM RGB vs Spectral parity failed");
    }

    // -----------------------------------------------------------------------
    // Part B: Closed-room mixed standard closures (kPrincipled + kTranslucent + kGlass)
    // -----------------------------------------------------------------------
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

        // Closed room
        AddQuadWithObjectId(sc, Point3f(-1.6f, 0.0f, 2.4f), Point3f(1.6f, 0.0f, 2.4f),
                            Point3f(1.6f, 0.0f, -2.2f), Point3f(-1.6f, 0.0f, -2.2f), idPrin,
                            kObjPrinFloor);
        AddQuadWithObjectId(sc, Point3f(-1.6f, 2.2f, -2.2f), Point3f(1.6f, 2.2f, -2.2f),
                            Point3f(1.6f, 2.2f, 2.4f), Point3f(-1.6f, 2.2f, 2.4f), idWall,
                            kObjWall);
        AddQuadWithObjectId(sc, Point3f(-1.6f, 0.0f, -2.2f), Point3f(1.6f, 0.0f, -2.2f),
                            Point3f(1.6f, 2.2f, -2.2f), Point3f(-1.6f, 2.2f, -2.2f), idWall,
                            kObjWall);
        AddQuadWithObjectId(sc, Point3f(1.6f, 0.0f, 2.4f), Point3f(-1.6f, 0.0f, 2.4f),
                            Point3f(-1.6f, 2.2f, 2.4f), Point3f(1.6f, 2.2f, 2.4f), idWall,
                            kObjWall);
        AddQuadWithObjectId(sc, Point3f(-1.6f, 0.0f, 2.4f), Point3f(-1.6f, 0.0f, -2.2f),
                            Point3f(-1.6f, 2.2f, -2.2f), Point3f(-1.6f, 2.2f, 2.4f), idWall,
                            kObjWall);
        AddQuadWithObjectId(sc, Point3f(1.6f, 0.0f, -2.2f), Point3f(1.6f, 0.0f, 2.4f),
                            Point3f(1.6f, 2.2f, 2.4f), Point3f(1.6f, 2.2f, -2.2f), idWall,
                            kObjWall);

        // Main ceiling area light (downward -Y)
        AddQuad(sc, Point3f(-0.75f, 2.18f, -0.35f), Point3f(0.75f, 2.18f, -0.35f),
                Point3f(0.75f, 2.18f, 0.85f), Point3f(-0.75f, 2.18f, 0.85f), idEmit,
                Vec3f(14.0f, 13.5f, 13.0f));

        // Left kPrincipled block + glass sphere above floor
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

        // Right thin kTranslucent panel backlit through second refractive glass sphere by point
        // light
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

        SceneResource resCw;
        resCw.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        SceneResource resOx;
        resOx.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(resOx.UsingOptix(), "Part B OptiX backend must be active");

        const uint32_t wB = 48u;
        const uint32_t hB = 48u;
        WavefrontIntegrator integ;
        integ.Initialize(wB, hB);

        RenderSettings ptRgb{};
        ptRgb.integrator = IntegratorType::kPath;
        ptRgb.maxDepth = 8;
        ptRgb.pixelFilter = PixelFilterType::kBox;
        ptRgb.filterRadius = 0.5f;

        RenderSettings sppmRgb = ptRgb;
        sppmRgb.integrator = IntegratorType::kSppm;
        sppmRgb.sppmPhotonsPerIter = 24576u;
        sppmRgb.sppmInitialRadius = 0.06f;

        RenderSettings ptSpec = ptRgb;
        ptSpec.enableSpectral = true;
        RenderSettings sppmSpec = sppmRgb;
        sppmSpec.enableSpectral = true;

        RenderOut ptOut = runRender(&integ, resCw, cam, ptRgb, 12u, true);
        RenderOut sppmCwOut = runRender(&integ, resCw, cam, sppmRgb, 8u, true);
        RenderOut sppmOxOut = runRender(&integ, resOx, cam, sppmRgb, 8u, false);
        RenderOut ptSpecOut = runRender(&integ, resCw, cam, ptSpec, 12u, false);
        RenderOut sppmSpecCwOut = runRender(&integ, resCw, cam, sppmSpec, 8u, true);
        RenderOut sppmSpecOxOut = runRender(&integ, resOx, cam, sppmSpec, 8u, false);

        TEST_ASSERT(ptOut.valid && sppmCwOut.valid && sppmOxOut.valid && ptSpecOut.valid &&
                        sppmSpecCwOut.valid && sppmSpecOxOut.valid,
                    "Part B renders produced non-finite values");

        MaskMetrics prinBlkCw =
            computeMask(sppmCwOut.color, ptOut.color, ptOut.objectId, kObjPrinBlock, wB, hB);
        MaskMetrics prinBlkOx =
            computeMask(sppmOxOut.color, ptOut.color, ptOut.objectId, kObjPrinBlock, wB, hB);
        MaskMetrics prinBlkSpecCw = computeMask(sppmSpecCwOut.color, ptSpecOut.color,
                                                ptOut.objectId, kObjPrinBlock, wB, hB);
        MaskMetrics prinBlkSpecOx = computeMask(sppmSpecOxOut.color, ptSpecOut.color,
                                                ptOut.objectId, kObjPrinBlock, wB, hB);

        MaskMetrics prinFlrCw =
            computeMask(sppmCwOut.color, ptOut.color, ptOut.objectId, kObjPrinFloor, wB, hB);
        MaskMetrics prinFlrIndCw =
            computeMask(sppmCwOut.indirect, {}, ptOut.objectId, kObjPrinFloor, wB, hB);
        MaskMetrics prinFlrOx =
            computeMask(sppmOxOut.color, ptOut.color, ptOut.objectId, kObjPrinFloor, wB, hB);
        MaskMetrics prinFlrSpecCw = computeMask(sppmSpecCwOut.color, ptSpecOut.color,
                                                ptOut.objectId, kObjPrinFloor, wB, hB);
        MaskMetrics prinFlrSpecOx = computeMask(sppmSpecOxOut.color, ptSpecOut.color,
                                                ptOut.objectId, kObjPrinFloor, wB, hB);

        MaskMetrics transPt = computeMask(ptOut.color, {}, ptOut.objectId, kObjTrans, wB, hB);
        MaskMetrics transCw =
            computeMask(sppmCwOut.color, ptOut.color, ptOut.objectId, kObjTrans, wB, hB);
        MaskMetrics transIndCw =
            computeMask(sppmCwOut.indirect, {}, ptOut.objectId, kObjTrans, wB, hB);
        MaskMetrics transOx =
            computeMask(sppmOxOut.color, ptOut.color, ptOut.objectId, kObjTrans, wB, hB);
        MaskMetrics transSpecCw =
            computeMask(sppmSpecCwOut.color, ptSpecOut.color, ptOut.objectId, kObjTrans, wB, hB);
        MaskMetrics transSpecIndCw =
            computeMask(sppmSpecCwOut.indirect, {}, ptOut.objectId, kObjTrans, wB, hB);
        MaskMetrics transSpecOx =
            computeMask(sppmSpecOxOut.color, ptSpecOut.color, ptOut.objectId, kObjTrans, wB, hB);

        TEST_ASSERT(prinBlkCw.count >= 150u && prinFlrCw.count >= 250u && transCw.count >= 250u,
                    "Part B object masks unexpectedly small");
        TEST_ASSERT(prinFlrIndCw.meanLum > 0.10,
                    "Part B kPrincipled floor SPPM indirect photon contribution missing");

        partBPrinErr = std::max(relDiff(prinBlkCw.meanLum, prinBlkCw.refMeanLum),
                                relDiff(prinFlrCw.meanLum, prinFlrCw.refMeanLum));
        float partBPrinSpecErr = std::max(relDiff(prinBlkSpecCw.meanLum, prinBlkSpecCw.refMeanLum),
                                          relDiff(prinFlrSpecCw.meanLum, prinFlrSpecCw.refMeanLum));
        TEST_ASSERT(
            partBPrinErr < 0.15f && partBPrinSpecErr < 0.15f,
            "Part B kPrincipled (coat+sheen+iridescence) SPPM vs PT luminosity parity failed");

        const Point3f backCausticPt(0.68f, 0.72f, -0.25f);
        const float ptCtrLum =
            Luminance(SampleProjectedWorldRgb(ptOut.color, wB, hB, cam, backCausticPt, 2));
        const float sppmCtrLum =
            Luminance(SampleProjectedWorldRgb(sppmCwOut.color, wB, hB, cam, backCausticPt, 2));
        const float sppmIndCtrLum =
            Luminance(SampleProjectedWorldRgb(sppmCwOut.indirect, wB, hB, cam, backCausticPt, 2));
        const float ptSpecCtrLum =
            Luminance(SampleProjectedWorldRgb(ptSpecOut.color, wB, hB, cam, backCausticPt, 2));
        const float sppmSpecCtrLum =
            Luminance(SampleProjectedWorldRgb(sppmSpecCwOut.color, wB, hB, cam, backCausticPt, 2));
        const float sppmSpecIndCtrLum = Luminance(
            SampleProjectedWorldRgb(sppmSpecCwOut.indirect, wB, hB, cam, backCausticPt, 2));

        partBTransGain = static_cast<float>(transCw.meanLum / std::max(1e-4, transCw.refMeanLum));
        partBCtrGain = sppmCtrLum / std::max(1e-4f, ptCtrLum);
        TEST_ASSERT(transIndCw.meanLum > 3.5 && transSpecIndCw.meanLum > 3.5,
                    "Part B kTranslucent back-side SPPM indirect splats unexpectedly weak");
        TEST_ASSERT(
            partBTransGain > 1.5f && transCw.peakLum > transPt.peakLum * 10.0f &&
                partBCtrGain > 6.0f && sppmIndCtrLum > ptCtrLum * 6.0f &&
                sppmSpecCtrLum > ptSpecCtrLum * 6.0f && sppmSpecIndCtrLum > ptSpecCtrLum * 6.0f,
            "Part B kTranslucent failed to accumulate transmitted back-side caustic splats");

        partBOxRel = std::max(relDiff(sppmOxOut.meanLum, sppmCwOut.meanLum),
                              relDiff(sppmSpecOxOut.meanLum, sppmSpecCwOut.meanLum));
        TEST_ASSERT(partBOxRel < 0.02f && relDiff(prinBlkOx.meanLum, prinBlkCw.meanLum) < 0.02f &&
                        relDiff(prinFlrOx.meanLum, prinFlrCw.meanLum) < 0.02f &&
                        relDiff(transOx.meanLum, transCw.meanLum) < 0.02f &&
                        relDiff(prinBlkSpecOx.meanLum, prinBlkSpecCw.meanLum) < 0.02f &&
                        relDiff(prinFlrSpecOx.meanLum, prinFlrSpecCw.meanLum) < 0.02f &&
                        relDiff(transSpecOx.meanLum, transSpecCw.meanLum) < 0.02f,
                    "Part B CWBVH8 vs OptiX parity failed");
        TEST_ASSERT(relDiff(sppmSpecCwOut.meanLum, sppmCwOut.meanLum) < 0.08f &&
                        relDiff(prinBlkSpecCw.meanLum, prinBlkCw.meanLum) < 0.10f &&
                        relDiff(prinFlrSpecCw.meanLum, prinFlrCw.meanLum) < 0.10f &&
                        relDiff(transSpecCw.meanLum, transCw.meanLum) < 0.08f,
                    "Part B RGB vs Spectral parity failed");
    }

    // -----------------------------------------------------------------------
    // Part C: Special closures in SPPM (kSubsurface, kHair, kLayered)
    // -----------------------------------------------------------------------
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

        // Studio box
        AddQuadWithObjectId(sc, Point3f(-2.0f, 0.0f, 2.8f), Point3f(2.0f, 0.0f, 2.8f),
                            Point3f(2.0f, 0.0f, -1.6f), Point3f(-2.0f, 0.0f, -1.6f), idWall,
                            kObjWall);
        AddQuadWithObjectId(sc, Point3f(-2.0f, 2.2f, -1.6f), Point3f(2.0f, 2.2f, -1.6f),
                            Point3f(2.0f, 2.2f, 2.8f), Point3f(-2.0f, 2.2f, 2.8f), idWall,
                            kObjWall);
        AddQuadWithObjectId(sc, Point3f(-2.0f, 0.0f, -1.6f), Point3f(2.0f, 0.0f, -1.6f),
                            Point3f(2.0f, 2.2f, -1.6f), Point3f(-2.0f, 2.2f, -1.6f), idWall,
                            kObjWall);
        AddQuadWithObjectId(sc, Point3f(2.0f, 0.0f, 2.8f), Point3f(-2.0f, 0.0f, 2.8f),
                            Point3f(-2.0f, 2.2f, 2.8f), Point3f(2.0f, 2.2f, 2.8f), idWall,
                            kObjWall);
        AddQuadWithObjectId(sc, Point3f(-2.0f, 0.0f, 2.8f), Point3f(-2.0f, 0.0f, -1.6f),
                            Point3f(-2.0f, 2.2f, -1.6f), Point3f(-2.0f, 2.2f, 2.8f), idWall,
                            kObjWall);
        AddQuadWithObjectId(sc, Point3f(2.0f, 0.0f, -1.6f), Point3f(2.0f, 0.0f, 2.8f),
                            Point3f(2.0f, 2.2f, 2.8f), Point3f(2.0f, 2.2f, -1.6f), idWall,
                            kObjWall);

        // Broad overhead area light (downward -Y)
        AddQuad(sc, Point3f(-1.3f, 2.18f, -0.6f), Point3f(1.3f, 2.18f, -0.6f),
                Point3f(1.3f, 2.18f, 1.4f), Point3f(-1.3f, 2.18f, 1.4f), idEmit,
                Vec3f(9.0f, 8.8f, 8.5f));

        // Left: kSubsurface sphere
        AddSphereWithObjectId(sc, Point3f(-0.85f, 0.42f, 0.0f), 0.38f, idSss, kObjSss, 32, 16);

        // Center: kHair curve bundle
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

        // Right: kLayered sphere (clearcoat over diffuse bottom)
        AddSphereWithObjectId(sc, Point3f(0.85f, 0.42f, 0.0f), 0.38f, idLayered, kObjLayered, 32,
                              16);

        CameraParams cam{};
        cam.position = Point3f(0.0f, 0.80f, 2.45f);
        cam.lookAt = Point3f(0.0f, 0.50f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 46.0f;

        SceneResource resCw;
        resCw.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        SceneResource resOx;
        resOx.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(resOx.UsingOptix(), "Part C OptiX backend must be active");

        const uint32_t wC = 48u;
        const uint32_t hC = 48u;
        WavefrontIntegrator integ;
        integ.Initialize(wC, hC);

        RenderSettings ptRgb{};
        ptRgb.integrator = IntegratorType::kPath;
        ptRgb.maxDepth = 8;
        ptRgb.pixelFilter = PixelFilterType::kBox;
        ptRgb.filterRadius = 0.5f;

        RenderSettings sppmRgb = ptRgb;
        sppmRgb.integrator = IntegratorType::kSppm;
        sppmRgb.sppmPhotonsPerIter = 16384u;
        sppmRgb.sppmInitialRadius = 0.06f;

        RenderSettings ptSpec = ptRgb;
        ptSpec.enableSpectral = true;
        RenderSettings sppmSpec = sppmRgb;
        sppmSpec.enableSpectral = true;

        RenderOut ptOut = runRender(&integ, resCw, cam, ptRgb, 12u, true);
        RenderOut sppmCwOut = runRender(&integ, resCw, cam, sppmRgb, 8u, true);
        RenderOut sppmOxOut = runRender(&integ, resOx, cam, sppmRgb, 8u, false);
        RenderOut ptSpecOut = runRender(&integ, resCw, cam, ptSpec, 12u, false);
        RenderOut sppmSpecCwOut = runRender(&integ, resCw, cam, sppmSpec, 8u, false);
        RenderOut sppmSpecOxOut = runRender(&integ, resOx, cam, sppmSpec, 8u, false);

        TEST_ASSERT(ptOut.valid && sppmCwOut.valid && sppmOxOut.valid && ptSpecOut.valid &&
                        sppmSpecCwOut.valid && sppmSpecOxOut.valid,
                    "Part C special closure renders produced non-finite values");
        TEST_ASSERT(relDiff(sppmOxOut.meanLum, sppmCwOut.meanLum) < 0.02f &&
                        relDiff(sppmSpecOxOut.meanLum, sppmSpecCwOut.meanLum) < 0.02f,
                    "Part C whole-image CWBVH8 vs OptiX parity failed");

        const uint32_t specialObjs[3] = {kObjSss, kObjHair, kObjLayered};
        for (uint32_t objId : specialObjs) {
            MaskMetrics mCw =
                computeMask(sppmCwOut.color, ptOut.color, ptOut.objectId, objId, wC, hC);
            MaskMetrics mInd = computeMask(sppmCwOut.indirect, {}, ptOut.objectId, objId, wC, hC);
            MaskMetrics mOx =
                computeMask(sppmOxOut.color, ptOut.color, ptOut.objectId, objId, wC, hC);
            MaskMetrics mSpecCw =
                computeMask(sppmSpecCwOut.color, ptSpecOut.color, ptOut.objectId, objId, wC, hC);
            MaskMetrics mSpecOx =
                computeMask(sppmSpecOxOut.color, ptSpecOut.color, ptOut.objectId, objId, wC, hC);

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

} // namespace pbrt_tests
