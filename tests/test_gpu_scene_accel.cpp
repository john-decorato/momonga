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
using pbrt_test_kernels::LaunchOracleBVH;

bool TestCWBVHOracleAllScenes() {
    BuiltinSceneId scenes[5] = {
        BuiltinSceneId::kCornell, BuiltinSceneId::kMaterials, BuiltinSceneId::kManyLights,
        BuiltinSceneId::kVolumes, BuiltinSceneId::kShowcase,
    };

    for (BuiltinSceneId sid : scenes) {
        SceneData sd = CreateBuiltinScene(sid);
        SceneResource res;
        res.Build(sd);
        TEST_ASSERT(res.GetBVHStats().maxDepth <= static_cast<uint32_t>(kCWBVHSharedStackDepth),
                    "CWBVH8 maxDepth exceeds shared traversal stack capacity");
        const uint32_t triCount = res.GetBVHStats().triCount;

        constexpr uint32_t kRayCount = 4096;
        std::vector<Ray> hostRays(kRayCount);
        Vec3f fwd = Normalize(sd.defaultCamera.lookAt - sd.defaultCamera.position);
        Vec3f right = Normalize(Cross(fwd, sd.defaultCamera.up));
        Vec3f up = Cross(right, fwd);

        for (uint32_t i = 0; i < kRayCount; ++i) {
            if (i < kRayCount / 2) {
                Vec2f u = SobolSample2D(i, 0, 12345u);
                float sx = (2.0f * u.x - 1.0f) * 0.6f;
                float sy = (2.0f * u.y - 1.0f) * 0.6f;
                hostRays[i] = Ray(sd.defaultCamera.position, Normalize(fwd + sx * right + sy * up),
                                  kInfinity);
            } else {
                Vec2f uPos = SobolSample2D(i, 1, 54321u);
                Vec2f uDir = SobolSample2D(i, 2, 99991u);
                Point3f o((uPos.x - 0.5f) * 4.0f, 0.2f + uPos.y * 2.5f, (uDir.x - 0.5f) * 4.0f);
                Vec3f d = SampleUniformSphere(uDir);
                hostRays[i] = Ray(o, d, kInfinity);
            }
        }

        DeviceBuffer<Ray> dRays(kRayCount);
        dRays.Upload(hostRays);
        DeviceBuffer<uint32_t> dMismatch(1);
        dMismatch.Zero();

        LaunchOracleBVH(res.Accel().DeviceNodes(), res.Accel().DeviceTriGeom(), triCount,
                        dRays.Data(), kRayCount, dMismatch.Data());

        uint32_t mismatches = 0;
        dMismatch.Download(&mismatches, 1);
        if (mismatches != 0) {
            std::fprintf(stderr, "FAIL: CWBVH8 oracle mismatches on scene '%s': %u / %u\n",
                         SceneIdToName(sid), mismatches, kRayCount);
            return false;
        }
    }

    std::printf("[PASS] TestCWBVHOracleAllScenes (4096 rays x 5 scenes = 0 mismatches)\n");
    return true;
}

bool TestAlphaMaskTraversalAndShadows() {
    SceneData sd;
    uint32_t matteWhite = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(MakeMatteMaterial(Vec3f(0.8f, 0.8f, 0.8f)));

    HostTexture maskTex;
    maskTex.width = 2u;
    maskTex.height = 2u;
    maskTex.wrap = TextureWrap::kClamp;
    maskTex.isSRGB = true;
    maskTex.rgba8 = {
        0u, 255u, 0u, 0u, 0u, 255u, 0u, 255u, // row 0: left alpha=0, right alpha=255
        0u, 255u, 0u, 0u, 0u, 255u, 0u, 255u, // row 1: left alpha=0, right alpha=255
    };
    int32_t maskTexId = static_cast<int32_t>(sd.textures.size());
    sd.textures.push_back(maskTex);

    GpuMaterial cutMat = MakeMatteMaterial(Vec3f(1.0f, 1.0f, 1.0f));
    cutMat.albedoTexId = maskTexId;
    cutMat.flags |= kMatFlagAlphaMask;
    cutMat.alphaCutoff = 0.5f;
    uint32_t cutMatId = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(cutMat);

    // Matte floor at y = 0
    AddTriangle(sd, Point3f(-3.0f, 0.0f, -3.0f), Point3f(3.0f, 0.0f, -3.0f),
                Point3f(3.0f, 0.0f, 3.0f), Normal3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 1.0f, 0.0f),
                Normal3f(0.0f, 1.0f, 0.0f), Vec2f(0.0f), Vec2f(1.0f, 0.0f), Vec2f(1.0f, 1.0f),
                matteWhite);
    AddTriangle(sd, Point3f(-3.0f, 0.0f, -3.0f), Point3f(3.0f, 0.0f, 3.0f),
                Point3f(-3.0f, 0.0f, 3.0f), Normal3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 1.0f, 0.0f),
                Normal3f(0.0f, 1.0f, 0.0f), Vec2f(0.0f), Vec2f(1.0f, 1.0f), Vec2f(0.0f, 1.0f),
                matteWhite);

    // Alpha-masked card at y = 1.0 (left x<0 transparent, right x>0 opaque)
    AddTriangle(sd, Point3f(-2.0f, 1.0f, -2.0f), Point3f(2.0f, 1.0f, -2.0f),
                Point3f(2.0f, 1.0f, 2.0f), Normal3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 1.0f, 0.0f),
                Normal3f(0.0f, 1.0f, 0.0f), Vec2f(0.0f, 0.0f), Vec2f(1.0f, 0.0f), Vec2f(1.0f, 1.0f),
                cutMatId);
    AddTriangle(sd, Point3f(-2.0f, 1.0f, -2.0f), Point3f(2.0f, 1.0f, 2.0f),
                Point3f(-2.0f, 1.0f, 2.0f), Normal3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 1.0f, 0.0f),
                Normal3f(0.0f, 1.0f, 0.0f), Vec2f(0.0f, 0.0f), Vec2f(1.0f, 1.0f), Vec2f(0.0f, 1.0f),
                cutMatId);

    // Directional punctual light straight down (-Y) so left half of floor is lit and right is
    // shadowed
    GpuPunctualLight sun{};
    sun.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
    sun.direction = Vec3f(0.0f, -1.0f, 0.0f);
    sun.colorIntensity = Vec3f(8.0f, 8.0f, 8.0f);
    sd.punctualLights.push_back(sun);

    // Camera below the card looking down at floor (0, 0, 0) AND test primary pass-through from
    // above
    SceneResource res;
    res.Build(sd);
    WavefrontIntegrator integ;
    integ.Initialize(64u, 64u);
    RenderSettings settings;
    settings.maxDepth = 2;

    // 1) Camera above card at y = 2.5 looking down at (0, 0, 0)
    CameraParams camAbove;
    camAbove.position = Point3f(0.0f, 2.5f, 0.0f);
    camAbove.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    camAbove.up = Vec3f(0.0f, 0.0f, -1.0f);
    camAbove.vfovDeg = 60.0f;
    integ.RenderSamples(res, camAbove, settings, 4u);
    integ.ResolveAOVs();
    std::vector<float> albAbove = integ.Film().linearAlbedo.DownloadVector();
    // Left side (x = 12, y = 32) passes through alpha=0 card and hits white matte floor (R ~ 0.8)
    // Right side (x = 52, y = 32) hits opaque green card (R ~ 0.0, G ~ 1.0)
    size_t idxLeft = (32u * 64u + 12u) * 3u;
    size_t idxRight = (32u * 64u + 52u) * 3u;
    TEST_ASSERT(albAbove[idxLeft + 0u] > 0.6f && albAbove[idxRight + 0u] < 0.1f &&
                    albAbove[idxRight + 1u] > 0.8f,
                "Primary alpha-mask cutout failed");

    // 2) Camera below card at y = 0.6 looking down at floor (verifies shadow ray cutout)
    integ.ResetFilm();
    CameraParams camBelow;
    camBelow.position = Point3f(0.0f, 0.6f, 0.0f);
    camBelow.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    camBelow.up = Vec3f(0.0f, 0.0f, -1.0f);
    camBelow.vfovDeg = 75.0f;
    integ.RenderSamples(res, camBelow, settings, 4u);
    integ.ResolveAOVs();
    std::vector<float> colBelow = integ.Film().linearColor.DownloadVector();
    float lumLit =
        Luminance(Vec3f(colBelow[idxLeft + 0u], colBelow[idxLeft + 1u], colBelow[idxLeft + 2u]));
    float lumShadow =
        Luminance(Vec3f(colBelow[idxRight + 0u], colBelow[idxRight + 1u], colBelow[idxRight + 2u]));
    TEST_ASSERT(lumLit > 1.0f && lumShadow < 0.05f, "Shadow ray alpha-mask cutout failed");

    std::printf("[PASS] TestAlphaMaskTraversalAndShadows\n");
    return true;
}

bool TestOptixBackendOracle() {
#if !defined(PBRT_HAS_OPTIX)
    TEST_ASSERT(false, "OptiX support is required for TestOptixBackendOracle");
#else
    TEST_ASSERT(OptixBackend::IsAvailable(),
                "OptiX runtime must be available for TestOptixBackendOracle");

    auto renderAndMeanLum = [](const SceneData& sd, const CameraParams& cam,
                               RayTraceBackend backend, uint32_t w, uint32_t h, uint32_t spp,
                               int maxDepth, bool& outUsedOptix, bool& outIsTwoLevel,
                               float& outMeanLum, std::vector<float>* outCol = nullptr) -> bool {
        SceneResource res;
        res.Build(sd, 0u, "", backend);
        outUsedOptix = res.UsingOptix();
        outIsTwoLevel = res.IsTwoLevel();

        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        RenderSettings settings;
        settings.maxDepth = maxDepth;
        settings.sortRays = true;
        integ.RenderSamples(res, cam, settings, spp);
        integ.ResolveAOVs();

        std::vector<float> col = integ.Film().linearColor.DownloadVector();
        float lumSum = 0.0f;
        const uint32_t pxCount = w * h;
        for (uint32_t i = 0u; i < pxCount; ++i) {
            Vec3f c(col[i * 3u + 0u], col[i * 3u + 1u], col[i * 3u + 2u]);
            TEST_ASSERT(IsFinite(c), "Non-finite pixel in TestOptixBackendOracle render");
            lumSum += Luminance(c);
        }
        outMeanLum = lumSum / static_cast<float>(pxCount);
        if (outCol != nullptr) {
            *outCol = std::move(col);
        }
        return true;
    };

    // 1. Flat Cornell Box: CWBVH8 vs OptiX
    SceneData cornell = CreateBuiltinScene(BuiltinSceneId::kCornell);
    bool usedOptix = false;
    bool isTwoLevel = false;
    float lumCornellCwbvh = 0.0f;
    float lumCornellOptix = 0.0f;
    if (!renderAndMeanLum(cornell, cornell.defaultCamera, RayTraceBackend::kCWBVH8, 64u, 64u, 8u, 4,
                          usedOptix, isTwoLevel, lumCornellCwbvh)) {
        return false;
    }
    TEST_ASSERT(!usedOptix && !isTwoLevel, "Expected flat CWBVH8 for Cornell");
    if (!renderAndMeanLum(cornell, cornell.defaultCamera, RayTraceBackend::kOptiX, 64u, 64u, 8u, 4,
                          usedOptix, isTwoLevel, lumCornellOptix)) {
        return false;
    }
    TEST_ASSERT(usedOptix && !isTwoLevel, "Expected flat OptiX for Cornell");
    TEST_ASSERT(lumCornellOptix > 0.05f, "OptiX Cornell render unexpectedly dark");
    float cornellDiff = fabsf(lumCornellOptix - lumCornellCwbvh);
    TEST_ASSERT(cornellDiff < 0.025f, "OptiX vs CWBVH8 Cornell mean luminance diverged");

    // 2. Two-level TLAS with mirrored instance (negative determinant) + sky
    SceneData baseSphere;
    baseSphere.materials.push_back(MakePrincipledMaterial(Vec3f(0.75f, 0.45f, 0.25f), 0.1f, 0.3f));
    AddSphere(baseSphere, Point3f(0.0f, 0.0f, 0.0f), 0.6f, 0u, 16, 8);

    SceneData tlasScene;
    tlasScene.materials = baseSphere.materials;
    tlasScene.blasMeshes.push_back(baseSphere.mesh);
    tlasScene.enableSky = true;
    tlasScene.skyIntensity = 1.0f;
    tlasScene.instances.push_back(HostInstanceDesc{0u, Mat4f::Translate(Vec3f(-1.2f, 0.7f, 0.0f))});
    tlasScene.instances.push_back(
        HostInstanceDesc{0u, Mat4f::Translate(Vec3f(1.2f, 0.7f, 0.0f)) *
                                 Mat4f::Rotate(35.0f, Vec3f(0.3f, 1.0f, 0.2f)) *
                                 Mat4f::Scale(Vec3f(-1.1f, 1.0f, 0.9f))});
    AddQuad(tlasScene, Point3f(-5.0f, 0.0f, -5.0f), Point3f(-5.0f, 0.0f, 5.0f),
            Point3f(5.0f, 0.0f, 5.0f), Point3f(5.0f, 0.0f, -5.0f), 0u);
    AddQuad(tlasScene, Point3f(-2.0f, 4.5f, -2.0f), Point3f(2.0f, 4.5f, -2.0f),
            Point3f(2.0f, 4.5f, 2.0f), Point3f(-2.0f, 4.5f, 2.0f), 0u, Vec3f(6.0f));

    CameraParams tlasCam;
    tlasCam.position = Point3f(0.0f, 1.8f, 4.8f);
    tlasCam.lookAt = Point3f(0.0f, 0.7f, 0.0f);
    tlasCam.up = Vec3f(0.0f, 1.0f, 0.0f);
    tlasCam.vfovDeg = 45.0f;

    float lumTlasCwbvh = 0.0f;
    float lumTlasOptix = 0.0f;
    if (!renderAndMeanLum(tlasScene, tlasCam, RayTraceBackend::kCWBVH8, 64u, 64u, 8u, 4, usedOptix,
                          isTwoLevel, lumTlasCwbvh)) {
        return false;
    }
    TEST_ASSERT(!usedOptix && isTwoLevel, "Expected 2-level CWBVH8 TLAS");
    if (!renderAndMeanLum(tlasScene, tlasCam, RayTraceBackend::kOptiX, 64u, 64u, 8u, 4, usedOptix,
                          isTwoLevel, lumTlasOptix)) {
        return false;
    }
    TEST_ASSERT(usedOptix && isTwoLevel, "Expected 2-level OptiX IAS");
    float tlasDiff = fabsf(lumTlasOptix - lumTlasCwbvh);
    TEST_ASSERT(tlasDiff < 0.025f, "OptiX vs CWBVH8 two-level mirrored TLAS diverged");

    // 3. Alpha-masked cutout quad (primary + shadow ray anyhit)
    SceneData alphaScene;
    uint32_t matteFloor = static_cast<uint32_t>(alphaScene.materials.size());
    alphaScene.materials.push_back(MakeMatteMaterial(Vec3f(0.8f, 0.8f, 0.8f)));

    HostTexture maskTex;
    maskTex.width = 2u;
    maskTex.height = 2u;
    maskTex.wrap = TextureWrap::kClamp;
    maskTex.isSRGB = true;
    maskTex.rgba8 = {
        0u, 255u, 0u, 0u, 0u, 255u, 0u, 255u, // row 0: left alpha=0, right alpha=255
        0u, 255u, 0u, 0u, 0u, 255u, 0u, 255u, // row 1: left alpha=0, right alpha=255
    };
    int32_t maskTexId = static_cast<int32_t>(alphaScene.textures.size());
    alphaScene.textures.push_back(maskTex);

    GpuMaterial cutMat = MakeMatteMaterial(Vec3f(1.0f, 1.0f, 1.0f));
    cutMat.albedoTexId = maskTexId;
    cutMat.flags |= kMatFlagAlphaMask;
    cutMat.alphaCutoff = 0.5f;
    uint32_t cutMatId = static_cast<uint32_t>(alphaScene.materials.size());
    alphaScene.materials.push_back(cutMat);

    AddTriangle(alphaScene, Point3f(-3.0f, 0.0f, -3.0f), Point3f(3.0f, 0.0f, -3.0f),
                Point3f(3.0f, 0.0f, 3.0f), Normal3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 1.0f, 0.0f),
                Normal3f(0.0f, 1.0f, 0.0f), Vec2f(0.0f), Vec2f(1.0f, 0.0f), Vec2f(1.0f, 1.0f),
                matteFloor);
    AddTriangle(alphaScene, Point3f(-3.0f, 0.0f, -3.0f), Point3f(3.0f, 0.0f, 3.0f),
                Point3f(-3.0f, 0.0f, 3.0f), Normal3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 1.0f, 0.0f),
                Normal3f(0.0f, 1.0f, 0.0f), Vec2f(0.0f), Vec2f(1.0f, 1.0f), Vec2f(0.0f, 1.0f),
                matteFloor);
    AddTriangle(alphaScene, Point3f(-2.0f, 1.0f, -2.0f), Point3f(2.0f, 1.0f, -2.0f),
                Point3f(2.0f, 1.0f, 2.0f), Normal3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 1.0f, 0.0f),
                Normal3f(0.0f, 1.0f, 0.0f), Vec2f(0.0f, 0.0f), Vec2f(1.0f, 0.0f), Vec2f(1.0f, 1.0f),
                cutMatId);
    AddTriangle(alphaScene, Point3f(-2.0f, 1.0f, -2.0f), Point3f(2.0f, 1.0f, 2.0f),
                Point3f(-2.0f, 1.0f, 2.0f), Normal3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 1.0f, 0.0f),
                Normal3f(0.0f, 1.0f, 0.0f), Vec2f(0.0f, 0.0f), Vec2f(1.0f, 1.0f), Vec2f(0.0f, 1.0f),
                cutMatId);

    GpuPunctualLight sun{};
    sun.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
    sun.direction = Vec3f(0.0f, -1.0f, 0.0f);
    sun.colorIntensity = Vec3f(8.0f, 8.0f, 8.0f);
    alphaScene.punctualLights.push_back(sun);

    CameraParams camBelow;
    camBelow.position = Point3f(0.0f, 0.6f, 0.0f);
    camBelow.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    camBelow.up = Vec3f(0.0f, 0.0f, -1.0f);
    camBelow.vfovDeg = 75.0f;

    std::vector<float> alphaColCwbvh;
    std::vector<float> alphaColOptix;
    float lumAlphaCwbvh = 0.0f;
    float lumAlphaOptix = 0.0f;
    if (!renderAndMeanLum(alphaScene, camBelow, RayTraceBackend::kCWBVH8, 64u, 64u, 8u, 2,
                          usedOptix, isTwoLevel, lumAlphaCwbvh, &alphaColCwbvh)) {
        return false;
    }
    if (!renderAndMeanLum(alphaScene, camBelow, RayTraceBackend::kOptiX, 64u, 64u, 8u, 2, usedOptix,
                          isTwoLevel, lumAlphaOptix, &alphaColOptix)) {
        return false;
    }
    TEST_ASSERT(usedOptix, "Expected OptiX for alpha-mask test");
    size_t idxLeft = (32u * 64u + 12u) * 3u;
    size_t idxRight = (32u * 64u + 52u) * 3u;
    float lumLitOptix = Luminance(Vec3f(alphaColOptix[idxLeft + 0u], alphaColOptix[idxLeft + 1u],
                                        alphaColOptix[idxLeft + 2u]));
    float lumShadowOptix = Luminance(Vec3f(
        alphaColOptix[idxRight + 0u], alphaColOptix[idxRight + 1u], alphaColOptix[idxRight + 2u]));
    TEST_ASSERT(lumLitOptix > 1.0f && lumShadowOptix < 0.05f,
                "OptiX shadow ray alpha-mask cutout failed");
    float alphaDiff = fabsf(lumAlphaOptix - lumAlphaCwbvh);
    TEST_ASSERT(alphaDiff < 0.025f, "OptiX vs CWBVH8 alpha-mask render diverged");

    std::printf("[PASS] TestOptixBackendOracle (cornellDiff=%.4f, tlasDiff=%.4f, alphaDiff=%.4f)\n",
                cornellDiff, tlasDiff, alphaDiff);
    return true;
#endif
}

bool TestPhase3HomogeneousMediumBeerLambert() {
    SceneData base;
    uint32_t mLight = static_cast<uint32_t>(base.materials.size());
    base.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
    AddQuad(base, Point3f(-3.0f, -3.0f, -4.0f), Point3f(3.0f, -3.0f, -4.0f),
            Point3f(3.0f, 3.0f, -4.0f), Point3f(-3.0f, 3.0f, -4.0f), mLight, Vec3f(10.0f));

    CameraParams cam;
    cam.position = Point3f(0.0f, 0.0f, 0.0f);
    cam.lookAt = Point3f(0.0f, 0.0f, -1.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 45.0f;
    RenderSettings settings;
    settings.maxDepth = 4;

    auto evalCenter = [&](const SceneData& sc, RayTraceBackend be, uint32_t spp) {
        SceneResource res;
        res.Build(sc, 0u, "", be);
        WavefrontIntegrator integ;
        integ.Initialize(16u, 16u);
        integ.RenderSamples(res, cam, settings, spp);
        integ.ResolveAOVs();
        std::vector<float> col = integ.Film().linearColor.DownloadVector();
        size_t cIdx = (8u * 16u + 8u) * 3u;
        return Vec3f(col[cIdx], col[cIdx + 1u], col[cIdx + 2u]);
    };

    Vec3f refCenter = evalCenter(base, RayTraceBackend::kCWBVH8, 4u);
    SceneData absorbed = base;
    absorbed.media.push_back(MakeBoundedHomogeneousMedium(
        Point3f(-2.5f, -2.5f, -4.0f), Point3f(2.5f, 2.5f, -1.0f), Vec3f(0.5f), Vec3f(0.0f), 0.0f));
    Vec3f absCwbvh = evalCenter(absorbed, RayTraceBackend::kCWBVH8, 4u);
    float expectedTr = std::exp(-0.5f * 3.0f);
    float gotRatio = absCwbvh.x / std::max(1e-4f, refCenter.x);
    TEST_ASSERT(fabsf(gotRatio - expectedTr) < 0.02f,
                "Beer-Lambert homogeneous absorption failed analytical check");

#if !defined(PBRT_HAS_OPTIX)
    TEST_ASSERT(false, "OptiX support is required for Beer-Lambert parity");
#else
    TEST_ASSERT(OptixBackend::IsAvailable(), "OptiX runtime must be available");
    Vec3f absOptix = evalCenter(absorbed, RayTraceBackend::kOptiX, 4u);
    TEST_ASSERT(fabsf(absOptix.x - absCwbvh.x) < 0.05f, "OptiX vs CWBVH8 Beer-Lambert mismatch");
#endif

    // Scattering fog around directional spotlight
    SceneData fogScene;
    uint32_t mFloor = static_cast<uint32_t>(fogScene.materials.size());
    fogScene.materials.push_back(MakeMatteMaterial(Vec3f(0.4f)));
    AddQuad(fogScene, Point3f(-5.0f, -1.0f, 5.0f), Point3f(5.0f, -1.0f, 5.0f),
            Point3f(5.0f, -1.0f, -5.0f), Point3f(-5.0f, -1.0f, -5.0f), mFloor);
    GpuPunctualLight spot{};
    spot.type = static_cast<uint32_t>(PunctualLightType::kSpot);
    spot.position = Point3f(0.0f, 2.5f, -2.0f);
    spot.direction = Vec3f(0.0f, -1.0f, 0.0f);
    spot.colorIntensity = Vec3f(40.0f);
    spot.cosOuter = std::cos(Radians(35.0f));
    spot.cosInner = std::cos(Radians(20.0f));
    fogScene.punctualLights.push_back(spot);
    fogScene.media.push_back(MakeHomogeneousMedium(Vec3f(0.04f), Vec3f(0.28f), 0.6f, 20.0f));

    SceneResource fogRes;
    fogRes.Build(fogScene, 0u, "", RayTraceBackend::kCWBVH8);
    WavefrontIntegrator fogInteg;
    fogInteg.Initialize(24u, 24u);
    CameraParams fogCam;
    fogCam.position = Point3f(0.0f, 0.6f, 2.5f);
    fogCam.lookAt = Point3f(0.0f, 0.4f, -2.0f);
    fogCam.up = Vec3f(0.0f, 1.0f, 0.0f);
    fogCam.vfovDeg = 45.0f;
    fogInteg.RenderSamples(fogRes, fogCam, settings, 8u);
    fogInteg.ResolveAOVs();
    std::vector<float> fogCol = fogInteg.Film().linearColor.DownloadVector();
    float upperAirLum = 0.0f;
    for (uint32_t y = 2u; y < 8u; ++y) {
        for (uint32_t x = 8u; x < 16u; ++x) {
            size_t idx = (static_cast<size_t>(y) * 24u + x) * 3u;
            Vec3f c(fogCol[idx], fogCol[idx + 1u], fogCol[idx + 2u]);
            TEST_ASSERT(IsFinite(c), "NaN/Inf in homogeneous fog scatter");
            upperAirLum += Luminance(c);
        }
    }
    upperAirLum /= 48.0f;
    TEST_ASSERT(upperAirLum > 0.01f, "Expected volumetric in-scattering in air beam");

    std::printf("[PASS] TestPhase3HomogeneousMediumBeerLambert (ratio=%.4f exp=%.4f beam=%.3f)\n",
                gotRatio, expectedTr, upperAirLum);
    return true;
}

bool TestNestedDielectricsAndOptixVolumesParity() {
    // 1. Verify nested glass+water sphere on right renders finite non-black radiance
    SceneData sd;
    uint32_t mFloor = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(MakeMatteMaterial(Vec3f(0.6f)));
    uint32_t mGlassOuter = static_cast<uint32_t>(sd.materials.size());
    GpuMaterial gOuter = MakeGlassMaterial(Vec3f(0.95f, 0.98f, 1.0f), 1.5f, 0.02f);
    gOuter.dielectricPriority = 20u;
    sd.materials.push_back(gOuter);
    uint32_t mWaterInner = static_cast<uint32_t>(sd.materials.size());
    GpuMaterial gInner = MakeGlassMaterial(Vec3f(0.4f, 0.8f, 1.0f), 1.33f, 0.02f);
    gInner.dielectricPriority = 10u;
    gInner.attenuationSigma = Vec3f(0.4f, 0.05f, 0.02f);
    sd.materials.push_back(gInner);

    AddQuad(sd, Point3f(-4.0f, 0.0f, -4.0f), Point3f(4.0f, 0.0f, -4.0f), Point3f(4.0f, 0.0f, 4.0f),
            Point3f(-4.0f, 0.0f, 4.0f), mFloor);
    AddSphere(sd, Point3f(0.75f, 0.55f, 0.0f), 0.55f, mGlassOuter, 20, 10);
    AddSphere(sd, Point3f(0.75f, 0.55f, 0.0f), 0.42f, mWaterInner, 16, 8);
    sd.enableSky = true;
    sd.skyIntensity = 1.4f;

    SceneResource res;
    res.Build(sd);
    WavefrontIntegrator integ;
    integ.Initialize(32u, 32u);
    CameraParams cam;
    cam.position = Point3f(0.0f, 1.0f, 3.0f);
    cam.lookAt = Point3f(0.0f, 0.55f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 45.0f;
    RenderSettings settings;
    settings.maxDepth = 8;
    integ.RenderSamples(res, cam, settings, 8u);
    integ.ResolveAOVs();

    std::vector<float> col = integ.Film().linearColor.DownloadVector();
    float rightLum = 0.0f;
    uint32_t rightCount = 0u;
    for (uint32_t y = 8u; y < 24u; ++y) {
        for (uint32_t x = 18u; x <= 27u; ++x) {
            size_t idx = (static_cast<size_t>(y) * 32u + x) * 3u;
            Vec3f c(col[idx], col[idx + 1u], col[idx + 2u]);
            TEST_ASSERT(IsFinite(c), "NaN/Inf on nested glass+water sphere");
            rightLum += Luminance(c);
            ++rightCount;
        }
    }
    rightLum /= static_cast<float>(rightCount);
    TEST_ASSERT(rightLum > 0.05f, "Nested glass+water sphere rendered black");

    // 2. OptiX vs CWBVH8 parity on kVolumes (OptiX required; zero silent skip)
    float volDiff = 0.0f;
#if !defined(PBRT_HAS_OPTIX)
    TEST_ASSERT(false, "OptiX support is required for volumes parity");
#else
    TEST_ASSERT(OptixBackend::IsAvailable(), "OptiX runtime must be available for volumes parity");
    {
        SceneData volSd = CreateBuiltinScene(BuiltinSceneId::kVolumes);
        SceneResource cwRes;
        cwRes.Build(volSd, 0u, "", RayTraceBackend::kCWBVH8);
        SceneResource oxRes;
        oxRes.Build(volSd, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(oxRes.UsingOptix(), "OptiX volumes build failed to activate OptiX");

        RenderSettings vSet;
        vSet.maxDepth = 4;
        WavefrontIntegrator cwInteg;
        cwInteg.Initialize(32u, 32u);
        cwInteg.RenderSamples(cwRes, volSd.defaultCamera, vSet, 16u);
        cwInteg.ResolveAOVs();

        WavefrontIntegrator oxInteg;
        oxInteg.Initialize(32u, 32u);
        oxInteg.RenderSamples(oxRes, volSd.defaultCamera, vSet, 16u);
        oxInteg.ResolveAOVs();

        std::vector<float> cwCol = cwInteg.Film().linearColor.DownloadVector();
        std::vector<float> oxCol = oxInteg.Film().linearColor.DownloadVector();
        float cwMean = 0.0f;
        float oxMean = 0.0f;
        for (size_t i = 0u; i < 32u * 32u; ++i) {
            Vec3f a(cwCol[i * 3u], cwCol[i * 3u + 1u], cwCol[i * 3u + 2u]);
            Vec3f b(oxCol[i * 3u], oxCol[i * 3u + 1u], oxCol[i * 3u + 2u]);
            TEST_ASSERT(IsFinite(a) && IsFinite(b), "NaN/Inf in kVolumes CWBVH8/OptiX parity");
            cwMean += Luminance(a);
            oxMean += Luminance(b);
        }
        cwMean /= 1024.0f;
        oxMean /= 1024.0f;
        volDiff = fabsf(cwMean - oxMean) / fmaxf(1e-4f, cwMean);
        TEST_ASSERT(volDiff < 0.15f, "CWBVH8 vs OptiX kVolumes mean luminance diverged");
    }
#endif

    std::printf("[PASS] TestNestedDielectricsAndOptixVolumesParity (glassLum=%.3f, volDiff=%.3f)\n",
                rightLum, volDiff);
    return true;
}

bool TestP1AovHitSampleNormalization() {
    SceneData sd;
    uint32_t mWhite = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(MakeMatteMaterial(Vec3f(0.95f, 0.95f, 0.95f)));
    AddSphere(sd, Point3f(0.0f, 0.0f, 0.0f), 0.7f, mWhite, 32, 16);
    sd.enableSky = true;
    sd.skyIntensity = 1.5f;

    CameraParams cam;
    cam.position = Point3f(0.0f, 0.0f, 2.8f);
    cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 45.0f;

    SceneResource res;
    res.Build(sd, 0u, "", RayTraceBackend::kCWBVH8);

    WavefrontIntegrator integ;
    integ.Initialize(32u, 32u);
    RenderSettings settings;
    settings.maxDepth = 2;
    settings.pixelFilter = PixelFilterType::kGaussian;
    settings.filterRadius = 1.5f;
    integ.RenderSamples(res, cam, settings, 16u);
    integ.ResolveAOVs();

    std::vector<uint32_t> pixSmp = integ.Film().pixelSamples.DownloadVector();
    std::vector<uint32_t> hitSmp = integ.Film().hitSamples.DownloadVector();
    std::vector<float> alb = integ.Film().linearAlbedo.DownloadVector();
    std::vector<float> nrm = integ.Film().linearNormal.DownloadVector();

    uint32_t partialEdges = 0u;
    uint32_t pureMiss = 0u;
    float worstPartialAlb = 1.0f;
    float worstPartialNrmErr = 0.0f;
    for (uint32_t i = 0u; i < 32u * 32u; ++i) {
        Vec3f a(alb[i * 3u], alb[i * 3u + 1u], alb[i * 3u + 2u]);
        Vec3f n(nrm[i * 3u], nrm[i * 3u + 1u], nrm[i * 3u + 2u]);
        TEST_ASSERT(IsFinite(a) && IsFinite(n), "AOV hit normalization produced NaN/Inf");
        if (hitSmp[i] > 0u) {
            float nErr = fabsf(Length(n) - 1.0f);
            TEST_ASSERT(nErr < 0.05f, "Hit normal not unit length");
            TEST_ASSERT(Luminance(a) > 0.85f,
                        "Partial/hit albedo diluted by sky misses instead of hitSamples");
            if (hitSmp[i] < pixSmp[i]) {
                ++partialEdges;
                worstPartialAlb = fminf(worstPartialAlb, Luminance(a));
                worstPartialNrmErr = fmaxf(worstPartialNrmErr, nErr);
            }
        } else {
            ++pureMiss;
            TEST_ASSERT(Length(a) == 0.0f && Length(n) == 0.0f,
                        "Pure sky miss pixel should have zero albedo/normal");
        }
    }
    TEST_ASSERT(partialEdges > 0u && pureMiss > 0u,
                "Expected both partial silhouette edge pixels and pure sky miss pixels");
    std::printf("[PASS] TestP1AovHitSampleNormalization (edges=%u, misses=%u, minEdgeAlb=%.4f, "
                "maxNrmErr=%.5f)\n",
                partialEdges, pureMiss, worstPartialAlb, worstPartialNrmErr);
    return true;
}

bool TestP1TemporalAndTiledOptixDenoiser() {
#if !defined(PBRT_HAS_OPTIX)
    TEST_ASSERT(false, "OptiX support is required for TestP1TemporalAndTiledOptixDenoiser");
#else
    TEST_ASSERT(OptixBackend::IsAvailable(),
                "OptiX runtime must be available for TestP1TemporalAndTiledOptixDenoiser");
    SceneData sd = CreateBuiltinScene(BuiltinSceneId::kCornell);
    SceneResource res;
    res.Build(sd, 0u, "", RayTraceBackend::kOptiX);

    constexpr uint32_t kW = 128u;
    constexpr uint32_t kH = 128u;
    WavefrontIntegrator integ;
    integ.Initialize(kW, kH);
    RenderSettings settings;
    settings.maxDepth = 4;

    // Frame 1
    CameraParams cam1 = sd.defaultCamera;
    integ.RenderSamples(res, cam1, settings, 4u);
    integ.ResolveAOVs();

    OidnDenoiser denoiser(DenoiserBackendPref::kOptiX);
    TEST_ASSERT(denoiser.IsReady() && denoiser.UsingOptiX(),
                "Strict kOptiX denoiser failed to initialize");
    TEST_ASSERT(denoiser.Denoise(kW, kH, integ.Film().linearColor.Data(),
                                 integ.Film().linearAlbedo.Data(), integ.Film().linearNormal.Data(),
                                 integ.Film().denoisedColor.Data(), integ.Stream(),
                                 integ.Film().linearMotion.Data(), true),
                "Temporal OptiX denoiser frame 1 failed");

    // Frame 2 (shifted camera)
    integ.ResetFilm();
    CameraParams cam2 = sd.defaultCamera;
    cam2.position.x += 0.25f;
    integ.RenderSamples(res, cam2, settings, 4u);
    integ.ResolveAOVs();
    std::vector<float> noisy4 = integ.Film().linearColor.DownloadVector();

    // Spatial AOV denoise on frame 2
    TEST_ASSERT(denoiser.Denoise(kW, kH, integ.Film().linearColor.Data(),
                                 integ.Film().linearAlbedo.Data(), integ.Film().linearNormal.Data(),
                                 integ.Film().denoisedColor.Data(), integ.Stream(), nullptr, true),
                "Spatial OptiX AOV denoiser failed");
    std::vector<float> spatialOut = integ.Film().denoisedColor.DownloadVector();

    // Temporal AOV denoise on frame 2 re-using frame 1 internal guide layers + motion flow
    TEST_ASSERT(denoiser.Denoise(kW, kH, integ.Film().linearColor.Data(),
                                 integ.Film().linearAlbedo.Data(), integ.Film().linearNormal.Data(),
                                 integ.Film().denoisedColor.Data(), integ.Stream(),
                                 integ.Film().linearMotion.Data(), false),
                "Temporal OptiX AOV denoiser frame 2 failed");
    std::vector<float> temporalOut = integ.Film().denoisedColor.DownloadVector();

    // Reference at 64 spp for frame 2
    WavefrontIntegrator refInteg;
    refInteg.Initialize(kW, kH);
    refInteg.RenderSamples(res, cam2, settings, 64u);
    refInteg.ResolveAOVs();
    std::vector<float> ref64 = refInteg.Film().linearColor.DownloadVector();

    auto computeRmse = [&](const std::vector<float>& img) -> float {
        float sq = 0.0f;
        for (size_t i = 0u; i < img.size(); ++i) {
            TEST_ASSERT(std::isfinite(img[i]), "Denoiser produced NaN/Inf");
            float d = img[i] - ref64[i];
            sq += d * d;
        }
        return sqrtf(sq / static_cast<float>(img.size()));
    };
    float noisyRmse = computeRmse(noisy4);
    float spatialRmse = computeRmse(spatialOut);
    float temporalRmse = computeRmse(temporalOut);
    TEST_ASSERT(spatialRmse < noisyRmse && temporalRmse < noisyRmse,
                "OptiX AOV/Temporal denoiser failed to reduce RMSE vs 64 spp reference");

    // Verify tiled execution (>1024 px width) cleanly handles multiple tiles
    constexpr uint32_t kTileW = 1100u;
    constexpr uint32_t kTileH = 64u;
    DeviceBuffer<float> dCol(kTileW * kTileH * 3u);
    DeviceBuffer<float> dAlb(kTileW * kTileH * 3u);
    DeviceBuffer<float> dNrm(kTileW * kTileH * 3u);
    DeviceBuffer<float> dMot(kTileW * kTileH * 2u);
    DeviceBuffer<float> dOut(kTileW * kTileH * 3u);
    std::vector<float> hCol(kTileW * kTileH * 3u, 0.5f);
    std::vector<float> hAlb(kTileW * kTileH * 3u, 0.8f);
    std::vector<float> hNrm(kTileW * kTileH * 3u, 0.0f);
    for (uint32_t i = 0u; i < kTileW * kTileH; ++i)
        hNrm[i * 3u + 2u] = 1.0f;
    dCol.Upload(hCol);
    dAlb.Upload(hAlb);
    dNrm.Upload(hNrm);
    dMot.Zero();
    TEST_ASSERT(denoiser.Denoise(kTileW, kTileH, dCol.Data(), dAlb.Data(), dNrm.Data(), dOut.Data(),
                                 nullptr, dMot.Data(), true),
                "Tiled temporal OptiX denoiser (>1024 px) failed");
    std::vector<float> hTileOut = dOut.DownloadVector();
    for (float v : hTileOut) {
        TEST_ASSERT(std::isfinite(v), "Tiled OptiX denoiser produced NaN/Inf");
    }

    std::printf("[PASS] TestP1TemporalAndTiledOptixDenoiser (noisy=%.4f, spatial=%.4f, "
                "temporal=%.4f, tiledOK)\n",
                noisyRmse, spatialRmse, temporalRmse);
#endif
    return true;
}

bool TestP12OptixMotionBlurAndRefitParity() {
    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;
    constexpr uint32_t kSpp = 16u;

    auto renderToLinear = [&](const SceneResource& res, const CameraParams& cam,
                              float* meanLumOut) -> std::vector<float> {
        WavefrontIntegrator integ;
        integ.Initialize(kW, kH);
        RenderSettings settings;
        settings.maxDepth = 4;
        integ.RenderSamples(res, cam, settings, kSpp);
        integ.ResolveAOVs();

        std::vector<float> col = integ.Film().linearColor.DownloadVector();
        float lumSum = 0.0f;
        for (uint32_t i = 0u; i < kW * kH; ++i) {
            Vec3f c(col[i * 3u], col[i * 3u + 1u], col[i * 3u + 2u]);
            if (!IsFinite(c)) return {};
            lumSum += Luminance(c);
        }
        *meanLumOut = lumSum / static_cast<float>(kW * kH);
        return col;
    };

    auto computeRmse = [&](const std::vector<float>& a, const std::vector<float>& b) -> float {
        if (a.size() != b.size() || a.empty()) return 999.0f;
        float sq = 0.0f;
        for (size_t i = 0u; i < a.size(); ++i) {
            float d = a[i] - b[i];
            sq += d * d;
        }
        return sqrtf(sq / static_cast<float>(a.size()));
    };

    // 1. Flat triangle motion blur parity (OptiX vs CWBVH8)
    SceneData triSc;
    uint32_t mFloor = static_cast<uint32_t>(triSc.materials.size());
    triSc.materials.push_back(MakeMatteMaterial(Vec3f(0.45f, 0.45f, 0.48f)));
    uint32_t mOrange = static_cast<uint32_t>(triSc.materials.size());
    triSc.materials.push_back(MakePrincipledMaterial(Vec3f(0.92f, 0.30f, 0.08f), 0.0f, 0.35f));
    uint32_t mLight = static_cast<uint32_t>(triSc.materials.size());
    triSc.materials.push_back(MakeMatteMaterial(Vec3f(1.0f)));

    AddQuad(triSc, Point3f(-3.5f, 0.0f, 3.5f), Point3f(3.5f, 0.0f, 3.5f),
            Point3f(3.5f, 0.0f, -3.5f), Point3f(-3.5f, 0.0f, -3.5f), mFloor);
    AddQuad(triSc, Point3f(-3.5f, 0.0f, -1.6f), Point3f(3.5f, 0.0f, -1.6f),
            Point3f(3.5f, 2.8f, -1.6f), Point3f(-3.5f, 2.8f, -1.6f), mFloor);
    AddQuad(triSc, Point3f(-1.2f, 2.6f, -0.6f), Point3f(1.2f, 2.6f, -0.6f),
            Point3f(1.2f, 2.6f, 0.8f), Point3f(-1.2f, 2.6f, 0.8f), mLight, Vec3f(7.5f, 7.3f, 7.0f));
    size_t boxStart = triSc.mesh.geom.size();
    AddBox(triSc, Point3f(-0.85f, 0.02f, -0.35f), Point3f(-0.25f, 0.72f, 0.35f),
           Point3f(-0.55f, 0.37f, 0.0f), 18.0f, mOrange);
    triSc.triMotion.resize(triSc.mesh.geom.size());
    for (size_t i = boxStart; i < triSc.mesh.geom.size(); ++i) {
        triSc.triMotion[i].dv0 = Vec3f(1.1f, 0.0f, 0.0f);
        triSc.triMotion[i].dv1 = Vec3f(1.1f, 0.0f, 0.0f);
        triSc.triMotion[i].dv2 = Vec3f(1.1f, 0.0f, 0.0f);
    }
    triSc.enableSky = true;
    triSc.skyIntensity = 0.5f;

    CameraParams cam;
    cam.position = Point3f(0.0f, 1.05f, 2.8f);
    cam.lookAt = Point3f(0.0f, 0.45f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 42.0f;
    cam.shutterOpen = 0.0f;
    cam.shutterClose = 1.0f;

    SceneResource cwbvhTriRes;
    cwbvhTriRes.Build(triSc, 0u, "", RayTraceBackend::kCWBVH8);
    float cwTriLum = 0.0f;
    std::vector<float> cwTriImg = renderToLinear(cwbvhTriRes, cam, &cwTriLum);
    TEST_ASSERT(!cwTriImg.empty() && cwTriLum > 0.05f, "CWBVH8 triMotion render failed");

    float triRmse = 0.0f;
#if !defined(PBRT_HAS_OPTIX)
    TEST_ASSERT(false, "OptiX support is required for TestP12OptixMotionBlurAndRefitParity");
#else
    TEST_ASSERT(OptixBackend::IsAvailable(), "OptiX runtime must be available");
    {
        SceneResource optixTriRes;
        optixTriRes.Build(triSc, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(optixTriRes.UsingOptix() && optixTriRes.HasGeomMotionBlur(),
                    "OptiX flat triMotion failed to select OptiX backend");
        float oxTriLum = 0.0f;
        std::vector<float> oxTriImg = renderToLinear(optixTriRes, cam, &oxTriLum);
        TEST_ASSERT(!oxTriImg.empty(), "OptiX triMotion render produced non-finite values");
        triRmse = computeRmse(cwTriImg, oxTriImg);
        TEST_ASSERT(fabsf(cwTriLum - oxTriLum) < 0.02f && triRmse < 0.035f,
                    "OptiX vs CWBVH8 triMotion parity failed");
    }
#endif

    // 2. Two-level instance motion blur parity (OptiX OptixMatrixMotionTransform vs CWBVH8)
    SceneData instSc;
    uint32_t imFloor = static_cast<uint32_t>(instSc.materials.size());
    instSc.materials.push_back(MakeMatteMaterial(Vec3f(0.50f, 0.50f, 0.52f)));
    uint32_t imGreen = static_cast<uint32_t>(instSc.materials.size());
    instSc.materials.push_back(MakePrincipledMaterial(Vec3f(0.18f, 0.78f, 0.25f), 0.0f, 0.28f));
    uint32_t imBlue = static_cast<uint32_t>(instSc.materials.size());
    instSc.materials.push_back(MakePrincipledMaterial(Vec3f(0.20f, 0.42f, 0.90f), 0.8f, 0.20f));
    uint32_t imLight = static_cast<uint32_t>(instSc.materials.size());
    instSc.materials.push_back(MakeMatteMaterial(Vec3f(1.0f)));

    AddQuad(instSc, Point3f(-3.5f, 0.0f, 3.5f), Point3f(3.5f, 0.0f, 3.5f),
            Point3f(3.5f, 0.0f, -3.5f), Point3f(-3.5f, 0.0f, -3.5f), imFloor);
    AddQuad(instSc, Point3f(-1.2f, 2.6f, -0.6f), Point3f(1.2f, 2.6f, -0.6f),
            Point3f(1.2f, 2.6f, 0.8f), Point3f(-1.2f, 2.6f, 0.8f), imLight,
            Vec3f(7.5f, 7.3f, 7.0f));

    SceneData tmpA;
    tmpA.materials = instSc.materials;
    AddBox(tmpA, Point3f(-0.28f, -0.28f, -0.28f), Point3f(0.28f, 0.28f, 0.28f), Point3f(0.0f), 0.0f,
           imGreen);
    SceneData tmpB;
    tmpB.materials = instSc.materials;
    AddBox(tmpB, Point3f(-0.25f, -0.25f, -0.25f), Point3f(0.25f, 0.25f, 0.25f), Point3f(0.0f), 0.0f,
           imBlue);
    instSc.blasMeshes.push_back(std::move(tmpA.mesh));
    instSc.blasMeshes.push_back(std::move(tmpB.mesh));
    instSc.instances.push_back(HostInstanceDesc{0u, Mat4f::Translate(Vec3f(-0.75f, 0.30f, 0.10f))});
    instSc.instances.push_back(HostInstanceDesc{1u, Mat4f::Translate(Vec3f(0.35f, 0.26f, -0.30f))});
    instSc.instanceEndTransforms.push_back(Mat4f::Translate(Vec3f(-0.05f, 0.30f, 0.35f)) *
                                           Mat4f::Rotate(32.0f, Vec3f(0.0f, 1.0f, 0.0f)));
    instSc.instanceEndTransforms.push_back(Mat4f::Translate(Vec3f(0.85f, 0.72f, -0.15f)) *
                                           Mat4f::Rotate(26.0f, Vec3f(1.0f, 0.0f, 0.0f)));
    instSc.enableSky = true;
    instSc.skyIntensity = 0.5f;

    SceneResource cwbvhInstRes;
    cwbvhInstRes.Build(instSc, 0u, "", RayTraceBackend::kCWBVH8);
    float cwInstLum = 0.0f;
    std::vector<float> cwInstImg = renderToLinear(cwbvhInstRes, cam, &cwInstLum);
    TEST_ASSERT(!cwInstImg.empty() && cwInstLum > 0.05f, "CWBVH8 instMotion render failed");

    float instRmse = 0.0f;
#if !defined(PBRT_HAS_OPTIX)
    TEST_ASSERT(false, "OptiX support is required for instMotion parity");
#else
    TEST_ASSERT(OptixBackend::IsAvailable(), "OptiX runtime must be available");
    {
        SceneResource optixInstRes;
        optixInstRes.Build(instSc, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(optixInstRes.UsingOptix() && optixInstRes.IsTwoLevel() &&
                        optixInstRes.HasGeomMotionBlur(),
                    "OptiX two-level instance motion failed to activate");
        float oxInstLum = 0.0f;
        std::vector<float> oxInstImg = renderToLinear(optixInstRes, cam, &oxInstLum);
        TEST_ASSERT(!oxInstImg.empty(), "OptiX instMotion render produced non-finite values");
        instRmse = computeRmse(cwInstImg, oxInstImg);
        TEST_ASSERT(fabsf(cwInstLum - oxInstLum) < 0.02f && instRmse < 0.035f,
                    "OptiX vs CWBVH8 instance motion parity failed");

        // 3. OptiX RefitFlat + RefitTLAS instance-count resize without BLAS rebuild
        SceneData refitFlatSc;
        refitFlatSc.materials.push_back(MakeMatteMaterial(Vec3f(0.9f, 0.2f, 0.2f)));
        AddBox(refitFlatSc, Point3f(-0.3f, -0.3f, -0.3f), Point3f(0.3f, 0.3f, 0.3f), Point3f(0.0f),
               0.0f, 0u);
        refitFlatSc.enableSky = true;
        SceneResource optixFlatRefit;
        optixFlatRefit.Build(refitFlatSc, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(optixFlatRefit.UsingOptix(), "Expected OptiX for flat refit");
        for (TriGeom& tg : refitFlatSc.mesh.geom) {
            tg.v0.y += 1.0f;
            tg.v1.y += 1.0f;
            tg.v2.y += 1.0f;
        }
        optixFlatRefit.RefitFlatMesh(refitFlatSc);
        TEST_ASSERT(optixFlatRefit.UsingOptix() &&
                        optixFlatRefit.Optix().WorldBounds().pMin.y > 0.65f,
                    "OptiX RefitFlatMesh did not update bounds in-place");

        SceneData resizeSc = instSc;
        resizeSc.instanceEndTransforms.clear();
        SceneResource optixResizeRes;
        optixResizeRes.Build(resizeSc, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(optixResizeRes.UsingOptix() && optixResizeRes.InstanceCount() == 3u,
                    "Expected 3 initial OptiX instances (2 user + staticMesh)");
        resizeSc.instances.push_back(
            HostInstanceDesc{0u, Mat4f::Translate(Vec3f(0.0f, 0.9f, -0.2f))});
        optixResizeRes.RefitInstances(resizeSc);
        TEST_ASSERT(optixResizeRes.UsingOptix() && optixResizeRes.InstanceCount() == 4u,
                    "OptiX RefitInstances failed to grow instance count");
        resizeSc.instances.resize(1);
        optixResizeRes.RefitInstances(resizeSc);
        TEST_ASSERT(optixResizeRes.UsingOptix() && optixResizeRes.InstanceCount() == 2u,
                    "OptiX RefitInstances failed to shrink instance count");
    }
#endif

    std::printf("[PASS] TestP12OptixMotionBlurAndRefitParity (triRmse=%.4f, instRmse=%.4f)\n",
                triRmse, instRmse);
    return true;
}

bool TestP12OptixHardwareCurvesAndSpheresParity() {
    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;
    constexpr uint32_t kSpp = 16u;

    SceneData sc;
    uint32_t mFloor = static_cast<uint32_t>(sc.materials.size());
    sc.materials.push_back(MakeMatteMaterial(Vec3f(0.50f, 0.49f, 0.46f)));
    uint32_t mWall = static_cast<uint32_t>(sc.materials.size());
    sc.materials.push_back(MakeMatteMaterial(Vec3f(0.18f, 0.21f, 0.26f)));
    uint32_t mLight = static_cast<uint32_t>(sc.materials.size());
    sc.materials.push_back(MakeMatteMaterial(Vec3f(1.0f)));
    uint32_t mCoral = static_cast<uint32_t>(sc.materials.size());
    sc.materials.push_back(MakeMatteMaterial(Vec3f(0.88f, 0.28f, 0.20f)));
    uint32_t mBrass = static_cast<uint32_t>(sc.materials.size());
    sc.materials.push_back(MakePrincipledMaterial(Vec3f(0.95f, 0.78f, 0.42f), 1.0f, 0.14f));
    uint32_t mGlass = static_cast<uint32_t>(sc.materials.size());
    sc.materials.push_back(MakeGlassMaterial(Vec3f(0.96f, 0.98f, 1.0f), 1.50f, 0.0f));
    uint32_t mHair = static_cast<uint32_t>(sc.materials.size());
    sc.materials.push_back(MakeHairMaterial(0.55f, 0.32f, 0.15f, 0.28f, 1.55f));

    AddQuad(sc, Point3f(-3.5f, 0.0f, 3.5f), Point3f(3.5f, 0.0f, 3.5f), Point3f(3.5f, 0.0f, -3.5f),
            Point3f(-3.5f, 0.0f, -3.5f), mFloor);
    AddQuad(sc, Point3f(-3.5f, 0.0f, -1.6f), Point3f(3.5f, 0.0f, -1.6f), Point3f(3.5f, 2.8f, -1.6f),
            Point3f(-3.5f, 2.8f, -1.6f), mWall);
    AddQuad(sc, Point3f(-1.2f, 2.55f, -0.5f), Point3f(1.2f, 2.55f, -0.5f),
            Point3f(1.2f, 2.55f, 0.9f), Point3f(-1.2f, 2.55f, 0.9f), mLight,
            Vec3f(7.5f, 7.2f, 6.8f));

    sc.spherePrims.push_back(
        GpuSpherePrim{Point3f(-0.78f, 0.34f, 0.18f), 0.34f, mCoral, 0u, 0u, 0u});
    sc.spherePrims.push_back(
        GpuSpherePrim{Point3f(-0.18f, 0.38f, 0.30f), 0.38f, mBrass, 0u, 0u, 0u});
    sc.spherePrims.push_back(
        GpuSpherePrim{Point3f(-0.48f, 0.30f, -0.45f), 0.30f, mGlass, 0u, 0u, 0u});

    for (int k = 0; k < 12; ++k) {
        float t = static_cast<float>(k) / 11.0f;
        float x = 0.28f + t * 0.72f;
        float bend = (t - 0.5f) * 0.25f;
        GpuCurve c{};
        c.p0 = Point3f(x, 0.02f, 0.05f);
        c.w0 = 0.065f;
        c.p1 = Point3f(x + bend * 0.6f, 0.42f, 0.20f);
        c.w1 = 0.015f;
        c.p2 = Point3f(x + bend * 1.1f, 0.85f, -0.14f);
        c.matId = mHair;
        c.p3 = Point3f(x + bend * 1.4f, 1.24f, 0.08f);
        sc.curves.push_back(c);
    }
    sc.enableSky = true;
    sc.skyIntensity = 0.45f;

    CameraParams cam;
    cam.position = Point3f(0.0f, 0.95f, 2.65f);
    cam.lookAt = Point3f(0.0f, 0.52f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 42.0f;

    auto renderBackend = [&](RayTraceBackend be, float* lumOut,
                             bool* usedHwOut) -> std::vector<float> {
        SceneResource res;
        res.Build(sc, 0u, "", be);
        *usedHwOut = res.UsingOptix() && res.Optix().HasHwExtraPrims();
        WavefrontIntegrator integ;
        integ.Initialize(kW, kH);
        RenderSettings settings;
        settings.maxDepth = 5;
        integ.RenderSamples(res, cam, settings, kSpp);
        integ.ResolveAOVs();

        std::vector<float> col = integ.Film().linearColor.DownloadVector();
        float lumSum = 0.0f;
        for (uint32_t i = 0u; i < kW * kH; ++i) {
            Vec3f c(col[i * 3u], col[i * 3u + 1u], col[i * 3u + 2u]);
            if (!IsFinite(c)) return {};
            lumSum += Luminance(c);
        }
        *lumOut = lumSum / static_cast<float>(kW * kH);
        return col;
    };

    float cwLum = 0.0f;
    bool cwHw = false;
    std::vector<float> cwImg = renderBackend(RayTraceBackend::kCWBVH8, &cwLum, &cwHw);
    TEST_ASSERT(!cwImg.empty() && cwLum > 0.05f && !cwHw, "CWBVH8 curve+sphere render failed");

    float rmse = 0.0f;
#if !defined(PBRT_HAS_OPTIX)
    TEST_ASSERT(false, "OptiX support is required for TestP12OptixHardwareCurvesAndSpheresParity");
#else
    TEST_ASSERT(OptixBackend::IsAvailable(), "OptiX runtime must be available");
    {
        float oxLum = 0.0f;
        bool oxHw = false;
        std::vector<float> oxImg = renderBackend(RayTraceBackend::kOptiX, &oxLum, &oxHw);
        TEST_ASSERT(oxHw && !oxImg.empty(), "OptiX hardware curve+sphere build/render failed");
        float sq = 0.0f;
        for (size_t i = 0u; i < cwImg.size(); ++i) {
            float d = cwImg[i] - oxImg[i];
            sq += d * d;
        }
        rmse = sqrtf(sq / static_cast<float>(cwImg.size()));
        TEST_ASSERT(fabsf(cwLum - oxLum) < 0.02f && rmse < 0.035f,
                    "OptiX hardware curves/spheres parity failed");

        SceneData primOnly;
        primOnly.materials.push_back(MakeMatteMaterial(Vec3f(0.8f, 0.3f, 0.2f)));
        primOnly.spherePrims.push_back(
            GpuSpherePrim{Point3f(0.0f, 0.5f, 0.0f), 0.45f, 0u, 0u, 0u, 0u});
        primOnly.enableSky = true;
        SceneResource primOnlyRes;
        primOnlyRes.Build(primOnly, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(primOnlyRes.UsingOptix() && primOnlyRes.Optix().IsReady() &&
                        primOnlyRes.Optix().HasHwExtraPrims(),
                    "OptiX extra-prims-only scene failed to initialize");
    }
#endif

    std::printf("[PASS] TestP12OptixHardwareCurvesAndSpheresParity (lum=%.3f, rmse=%.4f)\n", cwLum,
                rmse);
    return true;
}

bool TestP12BvhCacheTwoLevelRefitAndFingerprint() {
    std::string cachePath = std::string(PBRT_SOURCE_DIR) + "/build/test_p12_tlas_refit.bvhcache";
    TempFileGuard cacheGuard(cachePath);

    SceneData sc;
    sc.materials.push_back(MakeMatteMaterial(Vec3f(0.8f, 0.25f, 0.2f)));
    AddSphere(sc, Point3f(0.0f, 0.0f, 0.0f), 0.4f, 0u, 12, 6);
    HostTriangleMesh sphereMesh = std::move(sc.mesh);
    sc.blasMeshes.push_back(std::move(sphereMesh));
    sc.instances.push_back(HostInstanceDesc{0u, Mat4f::Translate(Vec3f(-1.0f, 0.0f, 0.0f))});
    sc.instances.push_back(HostInstanceDesc{0u, Mat4f::Translate(Vec3f(0.5f, 0.0f, 0.0f))});
    sc.enableSky = true;

    SceneResource buildRes;
    buildRes.Build(sc, 0u, cachePath, RayTraceBackend::kCWBVH8);
    TEST_ASSERT(!buildRes.LoadedFromCache(), "Expected initial build to miss cache");

    SceneResource cachedRes;
    cachedRes.Build(sc, 0u, cachePath, RayTraceBackend::kCWBVH8);
    TEST_ASSERT(cachedRes.LoadedFromCache(), "Expected second build to hit cache");

    // RefitTLAS after loading two-level BVH from cache (previously broke due to empty
    // blasLocalBounds)
    sc.instances[1].objToWorld = Mat4f::Translate(Vec3f(2.5f, 0.0f, 0.0f));
    cachedRes.RefitInstances(sc);
    TEST_ASSERT(cachedRes.Accel().WorldBounds().pMax.x > 2.7f,
                "RefitInstances after LoadBVHCache failed to update TLAS bounds");

    // Verify fingerprint invalidation on normal, UV, motion, and area light changes
    SceneData base = CreateBuiltinScene(BuiltinSceneId::kCornell);
    uint64_t fp0 = ComputeSceneAccelFingerprint(base.mesh, base.blasMeshes, base.instances,
                                                base.areaLights, nullptr, nullptr);
    SceneData nrmMod = base;
    nrmMod.mesh.shading[0].n0.x += 0.25f;
    TEST_ASSERT(ComputeSceneAccelFingerprint(nrmMod.mesh, nrmMod.blasMeshes, nrmMod.instances,
                                             nrmMod.areaLights) != fp0,
                "Fingerprint ignored triangle normal mutation");

    SceneData uvMod = base;
    uvMod.mesh.shading[0].uv0.x += 0.5f;
    TEST_ASSERT(ComputeSceneAccelFingerprint(uvMod.mesh, uvMod.blasMeshes, uvMod.instances,
                                             uvMod.areaLights) != fp0,
                "Fingerprint ignored triangle UV mutation");

    std::vector<TriGeomMotion> tm(base.mesh.geom.size());
    tm[0].dv0 = Vec3f(0.2f, 0.0f, 0.0f);
    TEST_ASSERT(ComputeSceneAccelFingerprint(base.mesh, base.blasMeshes, base.instances,
                                             base.areaLights, &tm, nullptr) != fp0,
                "Fingerprint ignored triMotion mutation");

    std::vector<Mat4f> instEnd(sc.instances.size(), Mat4f::Identity());
    uint64_t fpInst = ComputeSceneAccelFingerprint(sc.mesh, sc.blasMeshes, sc.instances,
                                                   sc.areaLights, nullptr, &instEnd);
    instEnd[0] = Mat4f::Translate(Vec3f(0.0f, 1.0f, 0.0f));
    TEST_ASSERT(ComputeSceneAccelFingerprint(sc.mesh, sc.blasMeshes, sc.instances, sc.areaLights,
                                             nullptr, &instEnd) != fpInst,
                "Fingerprint ignored instanceEndTransforms mutation");

    SceneData lightMod = base;
    lightMod.areaLights[0].v0.x += 0.1f;
    TEST_ASSERT(ComputeSceneAccelFingerprint(lightMod.mesh, lightMod.blasMeshes, lightMod.instances,
                                             lightMod.areaLights) != fp0,
                "Fingerprint ignored areaLight geometry mutation");

    // Watertight edge-tie check on exact shared edge between two triangles
    TriGeom triA{};
    triA.v0 = Point3f(0.0f, 0.0f, 0.0f);
    triA.v1 = Point3f(1.0f, 0.0f, 0.0f);
    triA.v2 = Point3f(1.0f, 1.0f, 0.0f);
    TriGeom triB{};
    triB.v0 = Point3f(0.0f, 0.0f, 0.0f);
    triB.v1 = Point3f(1.0f, 1.0f, 0.0f);
    triB.v2 = Point3f(0.0f, 1.0f, 0.0f);
    Ray edgeRay(Point3f(0.5f, 0.5f, 1.0f), Normalize(Vec3f(0.0f, 0.0f, -1.0f)), 10.0f);
    WatertightRay wray = MakeWatertightRay(edgeRay.d);
    RayHit hA{};
    RayHit hB{};
    bool hitEdge =
        IntersectTriangleWatertightPrecomputed(edgeRay, wray, triA.v0, triA.v1, triA.v2, 0u, &hA) ||
        IntersectTriangleWatertightPrecomputed(edgeRay, wray, triB.v0, triB.v1, triB.v2, 1u, &hB);
    TEST_ASSERT(hitEdge, "Watertight shared-edge ray missed both triangles");

    // Flat BVH cache round-trip + stale fingerprint rejection (merged from TestBVHCacheRoundTrip)
    {
        std::string flatCachePath =
            std::string(PBRT_SOURCE_DIR) + "/build/test_p12_flat_roundtrip.bvhcache";
        TempFileGuard flatGuard(flatCachePath);
        SceneResource flatBuild;
        flatBuild.Build(base, 0u, flatCachePath, RayTraceBackend::kCWBVH8);
        TEST_ASSERT(!flatBuild.LoadedFromCache(), "Expected flat cache initial miss");
        SceneResource flatLoad;
        flatLoad.Build(base, 0u, flatCachePath, RayTraceBackend::kCWBVH8);
        TEST_ASSERT(flatLoad.LoadedFromCache() &&
                        flatLoad.GetBVHStats().nodeCount == flatBuild.GetBVHStats().nodeCount &&
                        flatLoad.GetBVHStats().triCount == flatBuild.GetBVHStats().triCount,
                    "Flat BVH cache round-trip count mismatch");
        CWBVHBackend badAccel;
        LightBVHResource badLightBvh;
        TEST_ASSERT(!LoadBVHCache(flatCachePath, fp0 ^ 1ull, &badAccel, &badLightBvh),
                    "BVH cache failed to reject mismatched fingerprint");
    }

    std::printf("[PASS] TestP12BvhCacheTwoLevelRefitAndFingerprint\n");
    return true;
}

} // namespace pbrt_tests
