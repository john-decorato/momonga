#include "test_harness.hpp"
#include "test_kernels.hpp"

#include "accel/bvh_cache.hpp"
#include "accel/cwbvh_traversal.cuh"
#include "camera/realistic_camera.cuh"
#include "core/cuda_check.cuh"
#include "core/device_buffer.cuh"
#include "core/math.cuh"
#include "denoise/denoiser.hpp"
#include "denoise/optix_denoiser.hpp"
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
        Vec3f fwd = Normalize(sd.ActiveCamera().lookAt - sd.ActiveCamera().position);
        Vec3f right = Normalize(Cross(fwd, sd.ActiveCamera().up));
        Vec3f up = Cross(right, fwd);

        for (uint32_t i = 0; i < kRayCount; ++i) {
            if (i < kRayCount / 2) {
                Vec2f u = SobolSample2D(i, 0, 12345u);
                float sx = (2.0f * u.x - 1.0f) * 0.6f;
                float sy = (2.0f * u.y - 1.0f) * 0.6f;
                hostRays[i] = Ray(sd.ActiveCamera().position, Normalize(fwd + sx * right + sy * up),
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
    if (!renderAndMeanLum(cornell, cornell.ActiveCamera(), RayTraceBackend::kCWBVH8, 64u, 64u, 8u,
                          4, usedOptix, isTwoLevel, lumCornellCwbvh)) {
        return false;
    }
    TEST_ASSERT(!usedOptix && !isTwoLevel, "Expected flat CWBVH8 for Cornell");
    if (!renderAndMeanLum(cornell, cornell.ActiveCamera(), RayTraceBackend::kOptiX, 64u, 64u, 8u, 4,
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
        cwInteg.RenderSamples(cwRes, volSd.ActiveCamera(), vSet, 16u);
        cwInteg.ResolveAOVs();

        WavefrontIntegrator oxInteg;
        oxInteg.Initialize(32u, 32u);
        oxInteg.RenderSamples(oxRes, volSd.ActiveCamera(), vSet, 16u);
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
    cudaStream_t nbStream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&nbStream, cudaStreamNonBlocking));
    integ.SetStream(nbStream);
    RenderSettings settings;
    settings.maxDepth = 2;
    settings.pixelFilter = PixelFilterType::kGaussian;
    settings.filterRadius = 1.5f;
    integ.RenderSamples(res, cam, settings, 16u);
    integ.ResolveAOVsAsync();

    const std::filesystem::path tmpDir = std::filesystem::temp_directory_path();
    const std::string exrPath = (tmpDir / "test_e2e_aov_export.exr").string();
    const std::string pngPath = (tmpDir / "test_e2e_aov_export.png").string();
    TempFileGuard exrGuard(exrPath);
    TempFileGuard pngGuard(pngPath);
    TEST_ASSERT(ExportFilmExr(exrPath, integ.Film(), 32u, 32u, false, true, integ.Stream()),
                "ExportFilmExr failed on non-blocking stream after ResolveAOVsAsync");
    TEST_ASSERT(ExportFilmPng(pngPath, integ, 32u, 32u, settings, false),
                "ExportFilmPng failed on non-blocking stream");
    integ.SetStream(nullptr);
    CUDA_CHECK(cudaStreamDestroy(nbStream));

    std::vector<uint32_t> pixSmp = integ.Film().pixelSamples.DownloadVector();
    std::vector<uint32_t> hitSmp = integ.Film().hitSamples.DownloadVector();
    std::vector<float> alb = integ.Film().linearAlbedo.DownloadVector();
    std::vector<float> nrm = integ.Film().linearNormal.DownloadVector();
    std::vector<float> dep = integ.Film().linearDepth.DownloadVector();

    {
        HostTexture pngTex;
        TEST_ASSERT(LoadTextureFromFile(pngPath, true, &pngTex) && pngTex.width == 32u &&
                        pngTex.height == 32u,
                    "ExportFilmPng output could not be decoded back at 32x32");
        const Vec4f centerPng = pngTex.FetchLinearTexel(16u, 16u);
        const Vec4f cornerPng = pngTex.FetchLinearTexel(0u, 0u);
        TEST_ASSERT(Luminance(Vec3f(centerPng.x, centerPng.y, centerPng.z)) > 0.1f &&
                        Luminance(Vec3f(cornerPng.x, cornerPng.y, cornerPng.z)) > 0.1f,
                    "ExportFilmPng produced blank sphere or sky pixels");

        std::ifstream ifs(exrPath, std::ios::binary);
        TEST_ASSERT(ifs.good(), "Failed to open ExportFilmExr output");
        const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)),
                                         std::istreambuf_iterator<char>());
        auto readU32 = [&](size_t off) -> uint32_t {
            uint32_t v = 0u;
            std::memcpy(&v, bytes.data() + off, sizeof(v));
            return v;
        };
        auto readU64 = [&](size_t off) -> uint64_t {
            uint64_t v = 0ull;
            std::memcpy(&v, bytes.data() + off, sizeof(v));
            return v;
        };
        auto readF32 = [&](size_t off) -> float {
            float v = 0.0f;
            std::memcpy(&v, bytes.data() + off, sizeof(v));
            return v;
        };
        TEST_ASSERT(bytes.size() > 64u && readU32(0u) == 20000630u && readU32(4u) == 2u,
                    "ExportFilmExr wrote invalid OpenEXR header");
        size_t pos = 8u;
        std::vector<std::string> chNames;
        while (pos < bytes.size() && bytes[pos] != 0u) {
            std::string attrName(reinterpret_cast<const char*>(bytes.data() + pos));
            pos += attrName.size() + 1u;
            std::string attrType(reinterpret_cast<const char*>(bytes.data() + pos));
            pos += attrType.size() + 1u;
            const uint32_t attrSize = readU32(pos);
            pos += 4u;
            const size_t attrEnd = pos + attrSize;
            if (attrName == "channels") {
                size_t cp = pos;
                while (cp < attrEnd && bytes[cp] != 0u) {
                    std::string cn(reinterpret_cast<const char*>(bytes.data() + cp));
                    cp += cn.size() + 1u + 16u;
                    chNames.push_back(std::move(cn));
                }
            }
            pos = attrEnd;
        }
        ++pos;
        TEST_ASSERT(chNames.size() == 32u,
                    "ExportFilmExr multilayer output must contain all 32 canonical AOV channels");
        auto findCh = [&](const char* name) -> int {
            for (size_t i = 0u; i < chNames.size(); ++i) {
                if (chNames[i] == name) return static_cast<int>(i);
            }
            return -1;
        };
        const int chAlbR = findCh("albedo.R");
        const int chDepth = findCh("depth.Z");
        const int chNrmZ = findCh("normal.Z");
        const int chSmp = findCh("samples.Y");
        TEST_ASSERT(chAlbR >= 0 && chDepth >= 0 && chNrmZ >= 0 && chSmp >= 0,
                    "ExportFilmExr multilayer output missing core AOV channels");
        auto readExrPix = [&](uint32_t x, uint32_t y, int chIdx) -> float {
            const uint64_t rowOff = readU64(pos + static_cast<size_t>(y) * sizeof(uint64_t));
            const size_t dataBase = static_cast<size_t>(rowOff) + 8u;
            return readF32(dataBase + (static_cast<size_t>(chIdx) * 32u + x) * sizeof(float));
        };
        const size_t centerIdx = 16u * 32u + 16u;
        TEST_ASSERT(std::fabs(readExrPix(16u, 16u, chAlbR) - alb[centerIdx * 3u]) < 1e-5f &&
                        std::fabs(readExrPix(16u, 16u, chNrmZ) - nrm[centerIdx * 3u + 2u]) <
                            1e-5f &&
                        std::fabs(readExrPix(16u, 16u, chDepth) - dep[centerIdx]) < 1e-5f &&
                        std::fabs(readExrPix(16u, 16u, chSmp) - 16.0f) < 1e-5f &&
                        readExrPix(0u, 0u, chAlbR) == 0.0f && readExrPix(0u, 0u, chDepth) == 0.0f,
                    "ExportFilmExr scanline pixels disagreed with GPU AOV buffers");
    }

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
    CameraParams cam1 = sd.ActiveCamera();
    integ.RenderSamples(res, cam1, settings, 4u);
    integ.ResolveAOVs();

    Denoiser denoiser(DenoiserBackendPref::kOptiX, res.Optix().SharedContext());
    TEST_ASSERT(denoiser.IsReady() && denoiser.UsingOptiX(),
                "Strict kOptiX denoiser failed to initialize");
    TEST_ASSERT(denoiser.Denoise(kW, kH, integ.Film().linearColor.Data(),
                                 integ.Film().linearAlbedo.Data(), integ.Film().linearNormal.Data(),
                                 integ.Film().denoisedColor.Data(), integ.Stream(),
                                 integ.Film().linearMotion.Data(), true),
                "Temporal OptiX denoiser frame 1 failed");

    // Frame 2 (shifted camera)
    integ.ResetFilm();
    CameraParams cam2 = sd.ActiveCamera();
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

    denoiser.SetPreference(DenoiserBackendPref::kOIDN);
    TEST_ASSERT(denoiser.IsReady() && !denoiser.UsingOptiX(),
                "Denoiser facade failed to switch to OIDN backend");
    TEST_ASSERT(denoiser.Denoise(kW, kH, integ.Film().linearColor.Data(),
                                 integ.Film().linearAlbedo.Data(), integ.Film().linearNormal.Data(),
                                 integ.Film().denoisedColor.Data(), integ.Stream()),
                "OIDN denoiser backend failed");
    std::vector<float> oidnOut = integ.Film().denoisedColor.DownloadVector();
    float oidnRmse = computeRmse(oidnOut);
    TEST_ASSERT(oidnRmse < noisyRmse, "OIDN denoiser failed to reduce RMSE vs 64 spp reference");

    OptixDenoiserWrapper standaloneOptixDn;
    {
        OptixBackend transientBackend;
        TEST_ASSERT(transientBackend.Initialize(), "Transient OptixBackend failed to initialize");
        TEST_ASSERT(standaloneOptixDn.Initialize(transientBackend.SharedContext()),
                    "OptixDenoiserWrapper failed to initialize with shared context");
        transientBackend.Shutdown();
    }
    TEST_ASSERT(standaloneOptixDn.Denoise(kW, kH, integ.Film().linearColor.Data(),
                                          integ.Film().linearAlbedo.Data(),
                                          integ.Film().linearNormal.Data(),
                                          integ.Film().denoisedColor.Data(), integ.Stream()),
                "OptixDenoiserWrapper failed after OptixBackend destruction");
    std::vector<float> postShutdownOut = integ.Film().denoisedColor.DownloadVector();
    float postShutdownRmse = computeRmse(postShutdownOut);
    TEST_ASSERT(postShutdownRmse < noisyRmse,
                "OptixDenoiserWrapper RMSE degraded after OptixBackend destruction");

    denoiser.SetPreference(DenoiserBackendPref::kOptiX);
    TEST_ASSERT(denoiser.IsReady() && denoiser.UsingOptiX(),
                "Denoiser facade failed to switch back to OptiX");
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
    instSc.instanceKeyTransforms = {
        {instSc.instances[0].objToWorld, instSc.instances[1].objToWorld},
        {Mat4f::Translate(Vec3f(-0.05f, 0.30f, 0.35f)) *
             Mat4f::Rotate(32.0f, Vec3f(0.0f, 1.0f, 0.0f)),
         Mat4f::Translate(Vec3f(0.85f, 0.72f, -0.15f)) *
             Mat4f::Rotate(26.0f, Vec3f(1.0f, 0.0f, 0.0f))},
    };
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
        resizeSc.instanceKeyTransforms.clear();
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
    auto makeSceneFpInputs = [](const SceneData& s) {
        SceneAccelBuildInputs in{};
        in.accel.staticMesh = &s.mesh;
        in.accel.blasMeshes = &s.blasMeshes;
        in.accel.instances = &s.instances;
        in.areaLights = &s.areaLights;
        return in;
    };
    SceneData base = CreateBuiltinScene(BuiltinSceneId::kCornell);
    uint64_t fp0 = ComputeSceneAccelFingerprint(makeSceneFpInputs(base));
    SceneData nrmMod = base;
    nrmMod.mesh.shading[0].n0.x += 0.25f;
    TEST_ASSERT(ComputeSceneAccelFingerprint(makeSceneFpInputs(nrmMod)) != fp0,
                "Fingerprint ignored triangle normal mutation");

    SceneData uvMod = base;
    uvMod.mesh.shading[0].uv0.x += 0.5f;
    TEST_ASSERT(ComputeSceneAccelFingerprint(makeSceneFpInputs(uvMod)) != fp0,
                "Fingerprint ignored triangle UV mutation");

    std::vector<TriGeomMotion> tm(base.mesh.geom.size());
    tm[0].dv0 = Vec3f(0.2f, 0.0f, 0.0f);
    {
        SceneAccelBuildInputs tmIn = makeSceneFpInputs(base);
        tmIn.accel.flatMotion.triMotion = &tm;
        TEST_ASSERT(ComputeSceneAccelFingerprint(tmIn) != fp0,
                    "Fingerprint ignored triMotion mutation");
    }

    InstanceKeyframesByTime instKeys(2u,
                                     std::vector<Mat4f>(sc.instances.size(), Mat4f::Identity()));
    SceneAccelBuildInputs instFpIn = makeSceneFpInputs(sc);
    instFpIn.accel.twoLevelMotion.instanceKeyTransforms = &instKeys;
    uint64_t fpInst = ComputeSceneAccelFingerprint(instFpIn);
    instKeys[1][0] = Mat4f::Translate(Vec3f(0.0f, 1.0f, 0.0f));
    TEST_ASSERT(ComputeSceneAccelFingerprint(instFpIn) != fpInst,
                "Fingerprint ignored instanceKeyTransforms mutation");

    SceneData lightMod = base;
    lightMod.areaLights[0].v0.x += 0.1f;
    TEST_ASSERT(ComputeSceneAccelFingerprint(makeSceneFpInputs(lightMod)) != fp0,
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

bool TestP24SparseVolumeTransformsAndInstancing() {
    // Build a sparse tapered diamond plume with spatially varying reddish albedo
    HostVolumeGrid src;
    src.nx = 48u;
    src.ny = 48u;
    src.nz = 48u;
    src.bMin = Point3f(-0.75f, -0.75f, -0.75f);
    src.bMax = Point3f(0.75f, 0.75f, 0.75f);
    const size_t nVox = static_cast<size_t>(src.nx) * src.ny * src.nz;
    src.density.assign(nVox, 0.0f);
    src.albedo.assign(nVox * 3u, 0.0f);
    for (uint32_t z = 0u; z < src.nz; ++z) {
        float pz = ((static_cast<float>(z) + 0.5f) / static_cast<float>(src.nz)) * 2.0f - 1.0f;
        for (uint32_t y = 0u; y < src.ny; ++y) {
            float py = ((static_cast<float>(y) + 0.5f) / static_cast<float>(src.ny)) * 2.0f - 1.0f;
            for (uint32_t x = 0u; x < src.nx; ++x) {
                float px =
                    ((static_cast<float>(x) + 0.5f) / static_cast<float>(src.nx)) * 2.0f - 1.0f;
                float d = std::fabs(px) / 0.45f + std::fabs(py) / 0.90f + std::fabs(pz) / 0.45f;
                if (d < 1.0f) {
                    size_t idx = (static_cast<size_t>(z) * src.ny + y) * src.nx + x;
                    src.density[idx] = 1.0f - d;
                    src.albedo[idx * 3u + 0u] = 0.95f;
                    src.albedo[idx * 3u + 1u] = 0.35f;
                    src.albedo[idx * 3u + 2u] = 0.10f;
                }
            }
        }
    }

    // Round-trip through BOTH real .vdb and real .nvdb on disk
    std::string vdbPath = std::string(PBRT_SOURCE_DIR) + "/build/test_p24_gpu.vdb";
    std::string nvdbPath = std::string(PBRT_SOURCE_DIR) + "/build/test_p24_gpu.nvdb";
    TempFileGuard vdbGuard(vdbPath);
    TempFileGuard nvdbGuard(nvdbPath);
    TEST_ASSERT(SaveVdbFile(vdbPath, src, true), "SaveVdbFile failed in GPU test");
    TEST_ASSERT(SaveNanoVdbFile(nvdbPath, src, true), "SaveNanoVdbFile failed in GPU test");

    HostVolumeGrid loadedVdb;
    HostVolumeGrid loadedNvdb;
    TEST_ASSERT(LoadVolumeFile(vdbPath, &loadedVdb), "LoadVolumeFile(.vdb) failed in GPU test");
    TEST_ASSERT(LoadVolumeFile(nvdbPath, &loadedNvdb), "LoadVolumeFile(.nvdb) failed in GPU test");
    const size_t vdbVox = static_cast<size_t>(loadedVdb.nx) * loadedVdb.ny * loadedVdb.nz;
    const size_t nvdbVox = static_cast<size_t>(loadedNvdb.nx) * loadedNvdb.ny * loadedNvdb.nz;
    TEST_ASSERT(vdbVox > 0u && vdbVox == nvdbVox && loadedVdb.nx == loadedNvdb.nx &&
                    loadedVdb.ny == loadedNvdb.ny && loadedVdb.nz == loadedNvdb.nz,
                "Loaded VDB and NanoVDB active bounds mismatch");
    TEST_ASSERT(loadedVdb.albedo.size() == vdbVox * 3u && loadedNvdb.albedo.size() == nvdbVox * 3u,
                "Loaded VDB/NanoVDB missing albedo channel");
    for (size_t i = 0u; i < vdbVox; ++i) {
        TEST_ASSERT(std::fabs(loadedVdb.density[i] - loadedNvdb.density[i]) < 1e-4f,
                    "VDB vs NanoVDB density mismatch");
    }

    // Create a scene with 1 shared volume (volumeIdx = 0) instanced twice with distinct affine
    // xforms
    SceneData sc;
    uint32_t mDark = static_cast<uint32_t>(sc.materials.size());
    sc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
    AddQuad(sc, Point3f(-6.0f, -2.0f, -4.0f), Point3f(6.0f, -2.0f, -4.0f),
            Point3f(6.0f, 4.0f, -4.0f), Point3f(-6.0f, 4.0f, -4.0f), mDark);

    GpuPunctualLight keyLight{};
    keyLight.type = static_cast<uint32_t>(PunctualLightType::kPoint);
    keyLight.position = Point3f(0.0f, 2.5f, 3.0f);
    keyLight.colorIntensity = Vec3f(800.0f);
    sc.punctualLights.push_back(keyLight);

    sc.volumes.push_back(std::move(loadedVdb));

    auto pushXform = [&](const Mat4f& m) -> int32_t {
        int32_t idx = static_cast<int32_t>(sc.mediumTransforms.size());
        sc.mediumTransforms.push_back(MakeGpuMediumTransformFrom3x4(Affine3x4::FromMat4f(m)));
        return idx;
    };

    Mat4f leftXf = Mat4f::Translate(Vec3f(-1.25f, 0.0f, 0.0f)) *
                   Mat4f::Rotate(35.0f, Vec3f(0.0f, 0.0f, 1.0f)) *
                   Mat4f::Scale(Vec3f(1.1f, 1.1f, 1.1f));
    Mat4f rightXf = Mat4f::Translate(Vec3f(1.25f, 0.0f, 0.0f)) *
                    Mat4f::Rotate(-40.0f, Vec3f(0.0f, 0.0f, 1.0f)) *
                    Mat4f::Scale(Vec3f(1.0f, 1.2f, 1.0f));

    GpuMedium inst0{};
    inst0.type = static_cast<uint32_t>(MediumType::kHeterogeneousGrid);
    inst0.sigmaA = Vec3f(0.1f);
    inst0.sigmaS = Vec3f(6.0f);
    inst0.g = 0.2f;
    inst0.densityScale = 1.0f;
    inst0.volumeIdx = 0;
    inst0.transformIdx = pushXform(leftXf);

    GpuMedium inst1 = inst0;
    inst1.transformIdx = pushXform(rightXf);

    sc.media.push_back(inst0);
    sc.media.push_back(inst1);

    CameraParams cam;
    cam.position = Point3f(0.0f, 0.0f, 4.8f);
    cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 42.0f;

    auto renderPass = [&](RayTraceBackend be, bool spectral, uint32_t* outSparseCount,
                          uint32_t* outAllocBricks, uint32_t* outTotalBricks,
                          std::vector<float>* outRgb) -> bool {
        SceneResource res;
        res.Build(sc, 0u, "", be);
        if (outSparseCount != nullptr) *outSparseCount = res.Volumes().SparseVolumeCount();
        if (outAllocBricks != nullptr) *outAllocBricks = res.Volumes().AllocatedBrickCount();
        if (outTotalBricks != nullptr) *outTotalBricks = res.Volumes().TotalBrickCount();
        TEST_ASSERT(res.Volumes().SparseVolumeCount() == 1u,
                    "Instanced volumes must share a single GpuSparseVolumeDesc");
        TEST_ASSERT(res.Volumes().TransformCount() == 2u, "Expected 2 GpuMediumTransform entries");
        TEST_ASSERT(res.Volumes().AllocatedBrickCount() < res.Volumes().TotalBrickCount(),
                    "Expected sparse brick allocation to skip empty bricks");
        TEST_ASSERT(res.Volumes().GpuMemoryBytes() > 0u, "Expected non-zero GPU volume memory");

        RenderSettings settings;
        settings.maxDepth = 4;
        settings.enableSpectral = spectral;
        WavefrontIntegrator integ;
        integ.Initialize(64u, 32u);
        integ.RenderSamples(res, cam, settings, 16u);
        integ.ResolveAOVs();
        *outRgb = integ.Film().linearColor.DownloadVector();
        return true;
    };

    uint32_t sparseCount = 0u;
    uint32_t allocBricks = 0u;
    uint32_t totalBricks = 0u;
    std::vector<float> rgbCw;
    std::vector<float> rgbOptix;
    std::vector<float> rgbSpec;
    if (!renderPass(RayTraceBackend::kCWBVH8, false, &sparseCount, &allocBricks, &totalBricks,
                    &rgbCw)) {
        return false;
    }
    if (!renderPass(RayTraceBackend::kCWBVH8, true, nullptr, nullptr, nullptr, &rgbSpec)) {
        return false;
    }

#if !defined(PBRT_HAS_OPTIX)
    TEST_ASSERT(false, "OptiX support is required for sparse volume parity");
#else
    TEST_ASSERT(OptixBackend::IsAvailable(), "OptiX runtime must be available");
    if (!renderPass(RayTraceBackend::kOptiX, false, nullptr, nullptr, nullptr, &rgbOptix)) {
        return false;
    }
#endif

    auto regionMeanRgb = [](const std::vector<float>& buf, uint32_t x0, uint32_t x1, uint32_t y0,
                            uint32_t y1) -> Vec3f {
        Vec3f sum(0.0f);
        uint32_t count = 0u;
        for (uint32_t y = y0; y < y1; ++y) {
            for (uint32_t x = x0; x < x1; ++x) {
                size_t idx = (static_cast<size_t>(y) * 64u + x) * 3u;
                sum.x += buf[idx + 0u];
                sum.y += buf[idx + 1u];
                sum.z += buf[idx + 2u];
                ++count;
            }
        }
        return sum * (1.0f / static_cast<float>(std::max(1u, count)));
    };

    for (float v : rgbCw)
        TEST_ASSERT(std::isfinite(v), "NaN/Inf in CWBVH8 sparse volume render");
    for (float v : rgbOptix)
        TEST_ASSERT(std::isfinite(v), "NaN/Inf in OptiX sparse volume render");
    for (float v : rgbSpec) {
        TEST_ASSERT(std::isfinite(v), "NaN/Inf in Spectral sparse volume render");
    }

    Vec3f leftRgb = regionMeanRgb(rgbCw, 18u, 24u, 12u, 20u);
    Vec3f midRgb = regionMeanRgb(rgbCw, 29u, 35u, 12u, 20u);
    Vec3f rightRgb = regionMeanRgb(rgbCw, 40u, 46u, 12u, 20u);

    TEST_ASSERT(Luminance(leftRgb) > 0.15f && Luminance(rightRgb) > 0.15f,
                "Expected both rotated/translated volume instances to scatter brightly");
    TEST_ASSERT(Luminance(midRgb) < 0.01f, "Expected empty gap between separated volume instances");
    TEST_ASSERT(leftRgb.x > leftRgb.z * 4.0f && rightRgb.x > rightRgb.z * 4.0f,
                "Expected spatially varying red-orange volume albedo channel on GPU");

    Vec3f allCw = regionMeanRgb(rgbCw, 0u, 64u, 0u, 32u);
    Vec3f allOptix = regionMeanRgb(rgbOptix, 0u, 64u, 0u, 32u);
    Vec3f allSpec = regionMeanRgb(rgbSpec, 0u, 64u, 0u, 32u);
    float optixRelDiff =
        std::fabs(Luminance(allOptix) - Luminance(allCw)) / std::max(1e-4f, Luminance(allCw));
    float specRelDiff =
        std::fabs(Luminance(allSpec) - Luminance(allCw)) / std::max(1e-4f, Luminance(allCw));
    TEST_ASSERT(optixRelDiff < 0.08f, "OptiX vs CWBVH8 sparse volume luminance diverged");
    TEST_ASSERT(specRelDiff < 0.15f, "Spectral vs RGB sparse volume luminance diverged");

    std::printf("[PASS] TestP24SparseVolumeTransformsAndInstancing (descs=%u bricks=%u/%u "
                "left=%.3f mid=%.3f right=%.3f optixDiff=%.3f specDiff=%.3f)\n",
                sparseCount, allocBricks, totalBricks, Luminance(leftRgb), Luminance(midRgb),
                Luminance(rightRgb), optixRelDiff, specRelDiff);
    return true;
}

bool TestP24MeshBoundedMediaAndNestedDielectricsOracle() {
#if !defined(PBRT_HAS_OPTIX)
    TEST_ASSERT(false, "OptiX support is required for Phase 2.4 mesh-bounded media parity");
#else
    TEST_ASSERT(OptixBackend::IsAvailable(), "OptiX runtime must be available");
#endif

    auto renderImage = [](const SceneData& sc, const CameraParams& cam, RayTraceBackend be,
                          uint32_t w, uint32_t h, uint32_t spp, int maxDepth,
                          bool spectral = false) -> std::vector<float> {
        SceneResource res;
        res.Build(sc, 0u, "", be);
        RenderSettings settings;
        settings.maxDepth = maxDepth;
        settings.enableSpectral = spectral;
        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        integ.RenderSamples(res, cam, settings, spp);
        integ.ResolveAOVs();
        return integ.Film().linearColor.DownloadVector();
    };

    auto pixelRgb = [](const std::vector<float>& img, uint32_t w, uint32_t x, uint32_t y) -> Vec3f {
        size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
        return Vec3f(img[idx + 0u], img[idx + 1u], img[idx + 2u]);
    };

    auto regionMeanRgb = [](const std::vector<float>& img, uint32_t w, uint32_t x0, uint32_t x1,
                            uint32_t y0, uint32_t y1) -> Vec3f {
        Vec3f sum(0.0f);
        uint32_t count = 0u;
        for (uint32_t y = y0; y < y1; ++y) {
            for (uint32_t x = x0; x < x1; ++x) {
                size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
                sum.x += img[idx + 0u];
                sum.y += img[idx + 1u];
                sum.z += img[idx + 2u];
                ++count;
            }
        }
        return sum * (1.0f / static_cast<float>(std::max(1u, count)));
    };

    auto attachInterfaceMaterial = [](SceneData& sc, int32_t insideMedId,
                                      int32_t outsideMedId = -1) -> uint32_t {
        uint32_t matId = static_cast<uint32_t>(sc.materials.size());
        GpuMaterial m = MakeInterfaceMaterial();
        m.flags |= kMatFlagHasExt;
        sc.materials.push_back(m);
        GpuMaterialExt defExt{};
        InitDefaultMaterialExt(&defExt);
        if (sc.materialExt.size() < sc.materials.size()) {
            sc.materialExt.resize(sc.materials.size(), defExt);
        }
        sc.materialExt[matId].insideMediumId = insideMedId;
        sc.materialExt[matId].outsideMediumId = outsideMedId;
        return matId;
    };

    // 1. Mesh-bounded absorbing/scattering/emissive cube with kInterface boundary
    float beerLambertErrCw = 0.0f;
    float beerLambertErrOptix = 0.0f;
    {
        SceneData base;
        uint32_t mLight = static_cast<uint32_t>(base.materials.size());
        base.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(base, Point3f(-6.0f, -6.0f, -4.0f), Point3f(6.0f, -6.0f, -4.0f),
                Point3f(6.0f, 6.0f, -4.0f), Point3f(-6.0f, 6.0f, -4.0f), mLight, Vec3f(10.0f));

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.0f, 0.0f);
        cam.lookAt = Point3f(0.0f, 0.0f, -1.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 60.0f;

        std::vector<float> refImg =
            renderImage(base, cam, RayTraceBackend::kCWBVH8, 32u, 32u, 4u, 4);
        Vec3f refCenter = regionMeanRgb(refImg, 32u, 15u, 17u, 15u, 17u);
        Vec3f refOutside = regionMeanRgb(refImg, 32u, 1u, 3u, 15u, 17u);

        SceneData cubeSc = base;
        int32_t medId = static_cast<int32_t>(cubeSc.media.size());
        cubeSc.media.push_back(MakeMeshBoundedHomogeneousMedium(
            Vec3f(0.45f, 0.25f, 0.70f), Vec3f(0.0f), 0.0f, Vec3f(0.0f), 10u));
        uint32_t mIface = attachInterfaceMaterial(cubeSc, medId, -1);
        AddBox(cubeSc, Point3f(-0.3f, -0.3f, -3.0f), Point3f(0.3f, 0.3f, -1.0f),
               Point3f(0.0f, 0.0f, -2.0f), 0.0f, mIface);

        std::vector<float> cwImg =
            renderImage(cubeSc, cam, RayTraceBackend::kCWBVH8, 32u, 32u, 4u, 4);
        std::vector<float> oxImg =
            renderImage(cubeSc, cam, RayTraceBackend::kOptiX, 32u, 32u, 4u, 4);

        Vec3f cwCenter = regionMeanRgb(cwImg, 32u, 15u, 17u, 15u, 17u);
        Vec3f oxCenter = regionMeanRgb(oxImg, 32u, 15u, 17u, 15u, 17u);
        Vec3f cwOutside = regionMeanRgb(cwImg, 32u, 1u, 3u, 15u, 17u);
        Vec3f oxOutside = regionMeanRgb(oxImg, 32u, 1u, 3u, 15u, 17u);

        Vec3f expTr(std::exp(-0.45f * 2.0f), std::exp(-0.25f * 2.0f), std::exp(-0.70f * 2.0f));
        Vec3f gotCw(cwCenter.x / refCenter.x, cwCenter.y / refCenter.y, cwCenter.z / refCenter.z);
        Vec3f gotOx(oxCenter.x / refCenter.x, oxCenter.y / refCenter.y, oxCenter.z / refCenter.z);
        beerLambertErrCw = MaxComponent(Abs(gotCw - expTr));
        beerLambertErrOptix = MaxComponent(Abs(gotOx - expTr));
        TEST_ASSERT(beerLambertErrCw < 0.02f,
                    "CWBVH8 mesh-bounded kInterface Beer-Lambert failed 2% analytical check");
        TEST_ASSERT(beerLambertErrOptix < 0.02f,
                    "OptiX mesh-bounded kInterface Beer-Lambert failed 2% analytical check");
        float outCwErr = fabsf(cwOutside.x / refOutside.x - 1.0f);
        float outOxErr = fabsf(oxOutside.x / refOutside.x - 1.0f);
        TEST_ASSERT(outCwErr < 0.02f && outOxErr < 0.02f,
                    "Mesh-bounded medium must not attenuate rays outside its mesh");

        // Mesh-bounded scattering + emission inside kInterface cube (black backdrop)
        SceneData emitSc;
        uint32_t mBlack = static_cast<uint32_t>(emitSc.materials.size());
        emitSc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(emitSc, Point3f(-6.0f, -6.0f, -4.0f), Point3f(6.0f, -6.0f, -4.0f),
                Point3f(6.0f, 6.0f, -4.0f), Point3f(-6.0f, 6.0f, -4.0f), mBlack);
        GpuPunctualLight sideLight{};
        sideLight.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        sideLight.position = Point3f(2.0f, 1.0f, -2.0f);
        sideLight.colorIntensity = Vec3f(12.0f);
        emitSc.punctualLights.push_back(sideLight);

        GpuMedium emitMed = MakeMeshBoundedHomogeneousMedium(Vec3f(0.15f), Vec3f(0.25f), 0.1f,
                                                             Vec3f(1.2f, 0.25f, 0.05f), 10u);
        emitSc.media.push_back(emitMed);
        uint32_t mEmitIface = attachInterfaceMaterial(emitSc, 0, -1);
        AddBox(emitSc, Point3f(-0.3f, -0.3f, -3.0f), Point3f(0.3f, 0.3f, -1.0f),
               Point3f(0.0f, 0.0f, -2.0f), 0.0f, mEmitIface);

        std::vector<float> emCw =
            renderImage(emitSc, cam, RayTraceBackend::kCWBVH8, 32u, 32u, 16u, 4);
        std::vector<float> emOx =
            renderImage(emitSc, cam, RayTraceBackend::kOptiX, 32u, 32u, 16u, 4);
        Vec3f emInCw = regionMeanRgb(emCw, 32u, 14u, 18u, 14u, 18u);
        Vec3f emOutCw = regionMeanRgb(emCw, 32u, 1u, 3u, 14u, 18u);
        Vec3f emInOx = regionMeanRgb(emOx, 32u, 14u, 18u, 14u, 18u);
        float emRelDiff =
            fabsf(Luminance(emInOx) - Luminance(emInCw)) / std::max(1e-4f, Luminance(emInCw));
        TEST_ASSERT(emInCw.x > 0.8f && emInCw.x > emInCw.z * 2.5f,
                    "Expected warm emissive+scattering radiance inside mesh-bounded cube");
        TEST_ASSERT(Luminance(emOutCw) < 1e-3f,
                    "Expected zero radiance outside mesh-bounded emissive/scattering cube");
        TEST_ASSERT(emRelDiff < 0.08f,
                    "OptiX vs CWBVH8 mesh-bounded emissive/scattering cube diverged");
    }

    // 2. Shadow ray through kInterface colored absorbing mesh casts analytical colored shadow
    float shadowRatioErrCw = 0.0f;
    float shadowRatioErrOptix = 0.0f;
    {
        SceneData shSc;
        uint32_t mFloor = static_cast<uint32_t>(shSc.materials.size());
        shSc.materials.push_back(MakeMatteMaterial(Vec3f(0.8f)));
        AddQuad(shSc, Point3f(-4.0f, 0.0f, 4.0f), Point3f(4.0f, 0.0f, 4.0f),
                Point3f(4.0f, 0.0f, -4.0f), Point3f(-4.0f, 0.0f, -4.0f), mFloor);

        GpuPunctualLight sun{};
        sun.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
        sun.direction = Vec3f(0.0f, -1.0f, 0.0f);
        sun.colorIntensity = Vec3f(10.0f);
        shSc.punctualLights.push_back(sun);

        shSc.media.push_back(MakeMeshBoundedHomogeneousMedium(Vec3f(0.2f, 1.2f, 2.0f), Vec3f(0.0f),
                                                              0.0f, Vec3f(0.0f), 10u));
        uint32_t mIface = attachInterfaceMaterial(shSc, 0, -1);
        AddBox(shSc, Point3f(-0.6f, 1.0f, -0.6f), Point3f(0.6f, 2.0f, 0.6f),
               Point3f(0.0f, 1.5f, 0.0f), 0.0f, mIface);

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.9f, 2.2f);
        cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 50.0f;

        // maxDepth = 1 isolates pure direct lighting + shadow ray transmittance
        std::vector<float> shCw = renderImage(shSc, cam, RayTraceBackend::kCWBVH8, 32u, 32u, 4u, 1);
        std::vector<float> shOx = renderImage(shSc, cam, RayTraceBackend::kOptiX, 32u, 32u, 4u, 1);

        // Center pixel sees floor at (0,0,0) under box; far left sees unshadowed floor
        Vec3f underCw = regionMeanRgb(shCw, 32u, 15u, 17u, 15u, 17u);
        Vec3f underOx = regionMeanRgb(shOx, 32u, 15u, 17u, 15u, 17u);
        Vec3f litCw = regionMeanRgb(shCw, 32u, 1u, 3u, 15u, 17u);

        float expGR = std::exp(-(1.2f - 0.2f) * 1.0f);
        float expBR = std::exp(-(2.0f - 0.2f) * 1.0f);
        float expRTr = std::exp(-0.2f * 1.0f);
        shadowRatioErrCw = std::max(fabsf((underCw.y / underCw.x) - expGR),
                                    fabsf((underCw.z / underCw.x) - expBR));
        shadowRatioErrOptix = std::max(fabsf((underOx.y / underOx.x) - expGR),
                                       fabsf((underOx.z / underOx.x) - expBR));
        TEST_ASSERT(shadowRatioErrCw < 0.02f && fabsf((underCw.x / litCw.x) - expRTr) < 0.02f,
                    "CWBVH8 colored shadow through kInterface failed analytical channel ratio");
        TEST_ASSERT(shadowRatioErrOptix < 0.02f && fabsf((underOx.x / litCw.x) - expRTr) < 0.02f,
                    "OptiX colored shadow through kInterface failed analytical channel ratio");
    }

    // 3. Zero-bounce kInterface pass-through at maxDepth = 2 across 2 boxes (4 crossings)
    float passErrCw = 0.0f;
    float passErrOptix = 0.0f;
    {
        SceneData ptSc;
        uint32_t mLight = static_cast<uint32_t>(ptSc.materials.size());
        ptSc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(ptSc, Point3f(-4.0f, -4.0f, -5.0f), Point3f(4.0f, -4.0f, -5.0f),
                Point3f(4.0f, 4.0f, -5.0f), Point3f(-4.0f, 4.0f, -5.0f), mLight, Vec3f(10.0f));

        ptSc.media.push_back(
            MakeMeshBoundedHomogeneousMedium(Vec3f(0.20f), Vec3f(0.0f), 0.0f, Vec3f(0.0f), 10u));
        ptSc.media.push_back(
            MakeMeshBoundedHomogeneousMedium(Vec3f(0.30f), Vec3f(0.0f), 0.0f, Vec3f(0.0f), 15u));
        uint32_t mIf0 = attachInterfaceMaterial(ptSc, 0, -1);
        uint32_t mIf1 = attachInterfaceMaterial(ptSc, 1, -1);
        AddBox(ptSc, Point3f(-1.5f, -1.5f, -2.0f), Point3f(1.5f, 1.5f, -1.0f),
               Point3f(0.0f, 0.0f, -1.5f), 0.0f, mIf0);
        AddBox(ptSc, Point3f(-1.5f, -1.5f, -4.0f), Point3f(1.5f, 1.5f, -3.0f),
               Point3f(0.0f, 0.0f, -3.5f), 0.0f, mIf1);

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.0f, 0.0f);
        cam.lookAt = Point3f(0.0f, 0.0f, -1.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 45.0f;

        std::vector<float> ptCw = renderImage(ptSc, cam, RayTraceBackend::kCWBVH8, 16u, 16u, 4u, 2);
        std::vector<float> ptOx = renderImage(ptSc, cam, RayTraceBackend::kOptiX, 16u, 16u, 4u, 2);
        Vec3f cCw = pixelRgb(ptCw, 16u, 8u, 8u);
        Vec3f cOx = pixelRgb(ptOx, 16u, 8u, 8u);
        float expRad = 10.0f * std::exp(-(0.20f * 1.0f + 0.30f * 1.0f));
        passErrCw = fabsf(cCw.x - expRad) / expRad;
        passErrOptix = fabsf(cOx.x - expRad) / expRad;
        TEST_ASSERT(passErrCw < 0.02f && passErrOptix < 0.02f,
                    "Zero-bounce kInterface pass-through at maxDepth=2 failed across 4 crossings");
    }

    // 4. Camera initial medium (cameraMediumId >= 0) attenuates to exp(-sigma_t * d)
    float camMedErrCw = 0.0f;
    float camMedErrOptix = 0.0f;
    {
        SceneData cmSc;
        uint32_t mLight = static_cast<uint32_t>(cmSc.materials.size());
        cmSc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(cmSc, Point3f(-4.0f, -4.0f, -3.0f), Point3f(4.0f, -4.0f, -3.0f),
                Point3f(4.0f, 4.0f, -3.0f), Point3f(-4.0f, 4.0f, -3.0f), mLight, Vec3f(10.0f));
        cmSc.media.push_back(MakeMeshBoundedHomogeneousMedium(Vec3f(0.3f, 0.6f, 0.9f), Vec3f(0.0f),
                                                              0.0f, Vec3f(0.0f), 5u));
        cmSc.cameraMediumId = 0;

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.0f, 0.0f);
        cam.lookAt = Point3f(0.0f, 0.0f, -1.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 45.0f;

        std::vector<float> cmCw = renderImage(cmSc, cam, RayTraceBackend::kCWBVH8, 16u, 16u, 4u, 2);
        std::vector<float> cmOx = renderImage(cmSc, cam, RayTraceBackend::kOptiX, 16u, 16u, 4u, 2);
        Vec3f cCw = pixelRgb(cmCw, 16u, 8u, 8u);
        Vec3f cOx = pixelRgb(cmOx, 16u, 8u, 8u);
        Vec3f expRad(10.0f * std::exp(-0.3f * 3.0f), 10.0f * std::exp(-0.6f * 3.0f),
                     10.0f * std::exp(-0.9f * 3.0f));
        camMedErrCw = MaxComponent(Abs(cCw - expRad) / expRad);
        camMedErrOptix = MaxComponent(Abs(cOx - expRad) / expRad);
        TEST_ASSERT(camMedErrCw < 0.02f && camMedErrOptix < 0.02f,
                    "Camera initial medium (cameraMediumId) Beer-Lambert attenuation mismatch");
    }

    // 5. Submerged chrome sphere inside colored dielectric water + nested glass sphere
    float subOptixDiff = 0.0f;
    float subSpecDiff = 0.0f;
    {
        SceneData subSc;
        uint32_t mFloor = static_cast<uint32_t>(subSc.materials.size());
        subSc.materials.push_back(MakeMatteMaterial(Vec3f(0.7f)));

        uint32_t mWater = static_cast<uint32_t>(subSc.materials.size());
        GpuMaterial water = MakeGlassMaterial(Vec3f(1.0f), 1.33f, 0.01f);
        water.dielectricPriority = 10u;
        water.attenuationSigma = Vec3f(0.40f, 0.08f, 0.03f);
        subSc.materials.push_back(water);

        uint32_t mChrome = static_cast<uint32_t>(subSc.materials.size());
        subSc.materials.push_back(MakeMetalMaterial(Vec3f(3.0f), Vec3f(3.5f), 0.15f));

        uint32_t mGlass = static_cast<uint32_t>(subSc.materials.size());
        GpuMaterial glass = MakeGlassMaterial(Vec3f(0.98f, 0.99f, 1.0f), 1.52f, 0.02f);
        glass.dielectricPriority = 20u;
        subSc.materials.push_back(glass);

        AddQuad(subSc, Point3f(-5.0f, 0.0f, 5.0f), Point3f(5.0f, 0.0f, 5.0f),
                Point3f(5.0f, 0.0f, -5.0f), Point3f(-5.0f, 0.0f, -5.0f), mFloor);
        AddBox(subSc, Point3f(-1.6f, 0.02f, -1.2f), Point3f(1.6f, 1.4f, 1.2f),
               Point3f(0.0f, 0.71f, 0.0f), 0.0f, mWater);
        AddSphere(subSc, Point3f(-0.6f, 0.65f, 0.0f), 0.45f, mChrome, 24, 12);
        AddSphere(subSc, Point3f(0.6f, 0.65f, 0.0f), 0.45f, mGlass, 24, 12);
        subSc.enableSky = true;
        subSc.skyIntensity = 1.5f;

        CameraParams cam;
        cam.position = Point3f(0.0f, 1.2f, 3.6f);
        cam.lookAt = Point3f(0.0f, 0.65f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 45.0f;

        std::vector<float> subCw =
            renderImage(subSc, cam, RayTraceBackend::kCWBVH8, 32u, 32u, 16u, 8, false);
        std::vector<float> subOx =
            renderImage(subSc, cam, RayTraceBackend::kOptiX, 32u, 32u, 16u, 8, false);
        std::vector<float> subSpec =
            renderImage(subSc, cam, RayTraceBackend::kCWBVH8, 32u, 32u, 16u, 8, true);

        for (float v : subCw)
            TEST_ASSERT(std::isfinite(v), "NaN/Inf in CWBVH8 submerged dielectric scene");
        for (float v : subOx)
            TEST_ASSERT(std::isfinite(v), "NaN/Inf in OptiX submerged dielectric scene");
        for (float v : subSpec)
            TEST_ASSERT(std::isfinite(v), "NaN/Inf in Spectral submerged dielectric scene");

        Vec3f meanCw = regionMeanRgb(subCw, 32u, 6u, 26u, 8u, 26u);
        Vec3f meanOx = regionMeanRgb(subOx, 32u, 6u, 26u, 8u, 26u);
        Vec3f meanSpec = regionMeanRgb(subSpec, 32u, 6u, 26u, 8u, 26u);
        TEST_ASSERT(Luminance(meanCw) > 0.2f && meanCw.z > meanCw.x * 1.15f,
                    "Expected cyan/blue Beer-Lambert water absorption around submerged spheres");
        subOptixDiff =
            fabsf(Luminance(meanOx) - Luminance(meanCw)) / std::max(1e-4f, Luminance(meanCw));
        subSpecDiff =
            fabsf(Luminance(meanSpec) - Luminance(meanCw)) / std::max(1e-4f, Luminance(meanCw));
        TEST_ASSERT(subOptixDiff < 0.08f,
                    "OptiX vs CWBVH8 submerged chrome + nested glass parity diverged");
        TEST_ASSERT(subSpecDiff < 0.15f,
                    "Spectral vs RGB submerged chrome + nested glass parity diverged");
    }

    std::printf("[PASS] TestP24MeshBoundedMediaAndNestedDielectricsOracle "
                "(beerErr=%.4f/%.4f shErr=%.4f/%.4f ptErr=%.4f/%.4f camErr=%.4f/%.4f "
                "subOx=%.3f subSpec=%.3f)\n",
                beerLambertErrCw, beerLambertErrOptix, shadowRatioErrCw, shadowRatioErrOptix,
                passErrCw, passErrOptix, camMedErrCw, camMedErrOptix, subOptixDiff, subSpecDiff);
    return true;
}

bool TestP25MotionBlurSlerpMultiKeyAndParityOracle() {
    auto renderToLinear = [](const SceneResource& res, const CameraParams& cam, uint32_t w,
                             uint32_t h, uint32_t spp, int maxDepth,
                             float* meanLumOut) -> std::vector<float> {
        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        RenderSettings settings;
        settings.maxDepth = maxDepth;
        integ.RenderSamples(res, cam, settings, spp);
        integ.ResolveAOVs();

        std::vector<float> col = integ.Film().linearColor.DownloadVector();
        double lumSum = 0.0;
        for (uint32_t i = 0u; i < w * h; ++i) {
            Vec3f c(col[i * 3u], col[i * 3u + 1u], col[i * 3u + 2u]);
            if (!IsFinite(c)) return {};
            lumSum += static_cast<double>(Luminance(c));
        }
        *meanLumOut = static_cast<float>(lumSum / static_cast<double>(w * h));
        return col;
    };

    auto computeRmse = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        if (a.size() != b.size() || a.empty()) return 999.0f;
        double sq = 0.0;
        for (size_t i = 0u; i < a.size(); ++i) {
            double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            sq += d * d;
        }
        return static_cast<float>(std::sqrt(sq / static_cast<double>(a.size())));
    };

    auto sampleRegionMean = [](const std::vector<float>& img, uint32_t w, uint32_t h, uint32_t x0,
                               uint32_t x1, uint32_t y0, uint32_t y1) -> Vec3f {
        x1 = std::min(x1, w);
        y1 = std::min(y1, h);
        Vec3f sum(0.0f);
        uint32_t n = 0u;
        for (uint32_t y = y0; y < y1; ++y) {
            for (uint32_t x = x0; x < x1; ++x) {
                size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
                sum += Vec3f(img[idx], img[idx + 1u], img[idx + 2u]);
                ++n;
            }
        }
        return (n > 0u) ? (sum / static_cast<float>(n)) : Vec3f(0.0f);
    };

#if !defined(PBRT_HAS_OPTIX)
    TEST_ASSERT(false,
                "OptiX support is required for TestP25MotionBlurSlerpMultiKeyAndParityOracle");
#endif
    TEST_ASSERT(OptixBackend::IsAvailable(), "OptiX runtime must be available");

    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;

    float rotParityRmse = 0.0f;
    {
        SceneData rotSc;
        uint32_t mBg = static_cast<uint32_t>(rotSc.materials.size());
        rotSc.materials.push_back(MakeMatteMaterial(Vec3f(0.04f, 0.05f, 0.07f)));
        uint32_t mOrange = static_cast<uint32_t>(rotSc.materials.size());
        rotSc.materials.push_back(MakeMatteMaterial(Vec3f(0.95f, 0.30f, 0.06f)));
        uint32_t mLight = static_cast<uint32_t>(rotSc.materials.size());
        rotSc.materials.push_back(MakeMatteMaterial(Vec3f(1.0f)));

        AddQuad(rotSc, Point3f(-3.0f, -3.0f, -1.0f), Point3f(3.0f, -3.0f, -1.0f),
                Point3f(3.0f, 3.0f, -1.0f), Point3f(-3.0f, 3.0f, -1.0f), mBg);
        AddQuad(rotSc, Point3f(-2.0f, 2.0f, 3.0f), Point3f(2.0f, 2.0f, 3.0f),
                Point3f(2.0f, -2.0f, 3.0f), Point3f(-2.0f, -2.0f, 3.0f), mLight,
                Vec3f(4.0f, 4.0f, 4.0f));

        SceneData blasTmp;
        blasTmp.materials = rotSc.materials;
        AddBox(blasTmp, Point3f(0.50f, -0.14f, -0.12f), Point3f(0.80f, 0.14f, 0.12f),
               Point3f(0.65f, 0.0f, 0.0f), 0.0f, mOrange);
        rotSc.blasMeshes.push_back(std::move(blasTmp.mesh));
        rotSc.instances.push_back(HostInstanceDesc{0u, Mat4f::Identity()});
        rotSc.instanceKeyTransforms = {
            {Mat4f::Identity()},
            {Mat4f::Rotate(150.0f, Vec3f(0.0f, 0.0f, 1.0f))},
        };
        rotSc.motionTimeStart = 0.2f;
        rotSc.motionTimeEnd = 0.8f;
        rotSc.enableSky = true;
        rotSc.skyIntensity = 0.4f;

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.0f, 2.6f);
        cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 48.0f;

        SceneResource cwRes;
        cwRes.Build(rotSc, 0u, "", RayTraceBackend::kCWBVH8);
        SceneResource oxRes;
        oxRes.Build(rotSc, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(oxRes.UsingOptix() && oxRes.HasGeomMotionBlur(),
                    "OptiX failed to activate SRT motion blur");

        CameraParams camMid = cam;
        camMid.shutterOpen = 0.5f;
        camMid.shutterClose = 0.5f;
        float midLumCw = 0.0f;
        float midLumOx = 0.0f;
        std::vector<float> midCw = renderToLinear(cwRes, camMid, kW, kH, 8u, 2, &midLumCw);
        std::vector<float> midOx = renderToLinear(oxRes, camMid, kW, kH, 8u, 2, &midLumOx);
        TEST_ASSERT(!midCw.empty() && !midOx.empty(), "Midpoint 150 deg render non-finite");

        Vec3f slerpSpotCw = sampleRegionMean(midCw, kW, kH, 34u, 40u, 12u, 18u);
        Vec3f slerpSpotOx = sampleRegionMean(midOx, kW, kH, 34u, 40u, 12u, 18u);
        Vec3f shrinkSpotCw = sampleRegionMean(midCw, kW, kH, 31u, 36u, 25u, 30u);
        if (!(slerpSpotCw.x > 0.35f && slerpSpotCw.x > slerpSpotCw.z * 3.0f &&
              slerpSpotOx.x > 0.35f && slerpSpotOx.x > slerpSpotOx.z * 3.0f)) {
            std::fprintf(stderr,
                         "  [DIAG] TestP25 rotMid: midLumCw=%.4f midLumOx=%.4f "
                         "slerpCw=(%.3f,%.3f,%.3f) slerpOx=(%.3f,%.3f,%.3f) "
                         "shrinkCw=(%.3f,%.3f,%.3f) midRmse=%.4f\n",
                         midLumCw, midLumOx, slerpSpotCw.x, slerpSpotCw.y, slerpSpotCw.z,
                         slerpSpotOx.x, slerpSpotOx.y, slerpSpotOx.z, shrinkSpotCw.x,
                         shrinkSpotCw.y, shrinkSpotCw.z, computeRmse(midCw, midOx));
        }
        TEST_ASSERT(slerpSpotCw.x > 0.35f && slerpSpotCw.x > slerpSpotCw.z * 3.0f &&
                        slerpSpotOx.x > 0.35f && slerpSpotOx.x > slerpSpotOx.z * 3.0f,
                    "150 deg SLERP midpoint box did not appear at full radius on CWBVH8/OptiX");
        TEST_ASSERT(shrinkSpotCw.x < 0.12f,
                    "150 deg rotation collapsed toward origin (matrix-lerp shrinkage artifact)");

        CameraParams camBlur = cam;
        camBlur.shutterOpen = 0.2f;
        camBlur.shutterClose = 0.8f;
        float cwLum = 0.0f;
        float oxLum = 0.0f;
        std::vector<float> cwImg = renderToLinear(cwRes, camBlur, kW, kH, 24u, 3, &cwLum);
        std::vector<float> oxImg = renderToLinear(oxRes, camBlur, kW, kH, 24u, 3, &oxLum);
        rotParityRmse = computeRmse(cwImg, oxImg);
        float relDiff = fabsf(cwLum - oxLum) / std::max(1e-4f, cwLum);
        TEST_ASSERT(relDiff < 0.025f && rotParityRmse < 0.03f,
                    "OptiX OptixSRTMotionTransform vs CWBVH8 SLERP 150 deg parity failed");
    }

    float cam3KeyDiff = 0.0f;
    {
        SceneData camSc;
        uint32_t mRed = static_cast<uint32_t>(camSc.materials.size());
        camSc.materials.push_back(MakeMatteMaterial(Vec3f(0.95f, 0.10f, 0.10f)));
        uint32_t mGreen = static_cast<uint32_t>(camSc.materials.size());
        camSc.materials.push_back(MakeMatteMaterial(Vec3f(0.10f, 0.95f, 0.15f)));
        uint32_t mBlue = static_cast<uint32_t>(camSc.materials.size());
        camSc.materials.push_back(MakeMatteMaterial(Vec3f(0.10f, 0.25f, 0.98f)));
        uint32_t mYellow = static_cast<uint32_t>(camSc.materials.size());
        camSc.materials.push_back(MakeMatteMaterial(Vec3f(1.0f, 0.95f, 0.10f)));

        AddBox(camSc, Point3f(-0.9f, -1.0f, -3.2f), Point3f(0.9f, 1.0f, -2.8f), Point3f(0.0f), 0.0f,
               mRed, Vec3f(2.5f, 0.2f, 0.2f));
        AddBox(camSc, Point3f(2.1f, -1.0f, -2.1f), Point3f(3.0f, 1.0f, -0.9f),
               Point3f(2.5f, 0.0f, -1.5f), 30.0f, mGreen, Vec3f(0.2f, 2.5f, 0.3f));
        AddBox(camSc, Point3f(2.1f, -1.0f, 0.9f), Point3f(3.0f, 1.0f, 2.1f),
               Point3f(2.5f, 0.0f, 1.5f), -30.0f, mBlue, Vec3f(0.2f, 0.4f, 2.5f));
        AddBox(camSc, Point3f(-1.2f, 2.4f, -1.2f), Point3f(1.2f, 2.8f, 1.2f), Point3f(0.0f), 0.0f,
               mYellow, Vec3f(6.0f, 5.5f, 0.5f));

        SceneResource res;
        res.Build(camSc, 0u, "", RayTraceBackend::kCWBVH8);

        CameraParams staticCam;
        staticCam.position = Point3f(0.0f, 0.0f, 0.0f);
        staticCam.lookAt = Point3f(0.0f, 0.0f, -1.0f);
        staticCam.up = Vec3f(0.0f, 1.0f, 0.0f);
        staticCam.vfovDeg = 50.0f;

        const Point3f panEndLookAt(sinf(Radians(120.0f)), 0.0f, -cosf(Radians(120.0f)));
        CameraParams closedShutterCam = staticCam;
        closedShutterCam.motionKeyframes = {
            CameraKeyframe{0.0f, Point3f(0.0f, 0.0f, 0.0f), Point3f(0.0f, 0.0f, -1.0f),
                           Vec3f(0.0f, 1.0f, 0.0f)},
            CameraKeyframe{1.0f, Point3f(0.0f, 0.0f, 0.0f), panEndLookAt, Vec3f(0.0f, 1.0f, 0.0f)},
        };
        closedShutterCam.shutterOpen = 0.0f;
        closedShutterCam.shutterClose = 0.0f;

        float lStatic = 0.0f, lClosed = 0.0f;
        std::vector<float> imgStatic = renderToLinear(res, staticCam, 32u, 32u, 8u, 2, &lStatic);
        std::vector<float> imgClosed =
            renderToLinear(res, closedShutterCam, 32u, 32u, 8u, 2, &lClosed);
        float closedDiff = computeRmse(imgStatic, imgClosed);
        TEST_ASSERT(closedDiff < 1e-4f,
                    "Camera with [0.0, 0.0] shutter blurred instead of staying sharp");

        CameraParams panCam = closedShutterCam;
        panCam.shutterOpen = 0.2f;
        panCam.shutterClose = 0.8f;
        panCam.motionKeyframes[0].time = 0.2f;
        panCam.motionKeyframes[1].time = 0.8f;
        float lPan = 0.0f;
        std::vector<float> imgPan = renderToLinear(res, panCam, 32u, 32u, 16u, 2, &lPan);
        float panVsStatic = computeRmse(imgStatic, imgPan);
        Vec3f panCenter = sampleRegionMean(imgPan, 32u, 32u, 8u, 24u, 8u, 24u);
        TEST_ASSERT(panVsStatic > 0.25f && panCenter.y > 0.20f,
                    "120 deg SLERP camera pan across [0.2, 0.8] did not sweep through arc");

        CameraParams cam3k = staticCam;
        cam3k.shutterOpen = 0.0f;
        cam3k.shutterClose = 1.0f;
        cam3k.motionKeyframes = {
            CameraKeyframe{0.0f, Point3f(0.0f), Point3f(0.0f, 0.0f, -1.0f),
                           Vec3f(0.0f, 1.0f, 0.0f)},
            CameraKeyframe{0.5f, Point3f(0.0f), Point3f(0.0f, 1.0f, -0.05f),
                           Vec3f(0.0f, 0.0f, 1.0f)},
            CameraKeyframe{1.0f, Point3f(0.0f),
                           Point3f(sinf(Radians(120.0f)), 0.0f, -cosf(Radians(120.0f))),
                           Vec3f(0.0f, 1.0f, 0.0f)},
        };
        CameraParams cam2k = closedShutterCam;
        cam2k.shutterOpen = 0.0f;
        cam2k.shutterClose = 1.0f;
        float l2k = 0.0f, l3k = 0.0f;
        std::vector<float> img2k = renderToLinear(res, cam2k, 32u, 32u, 16u, 2, &l2k);
        std::vector<float> img3k = renderToLinear(res, cam3k, 32u, 32u, 16u, 2, &l3k);
        cam3KeyDiff = computeRmse(img2k, img3k);
        TEST_ASSERT(cam3KeyDiff > 0.25f && l3k > l2k * 1.15f,
                    "3-keyframe curved camera motion did not diverge from 2-keyframe endpoints");
    }

    float arcParityRmse = 0.0f;
    {
        SceneData arcSc;
        uint32_t mBg = static_cast<uint32_t>(arcSc.materials.size());
        arcSc.materials.push_back(MakeMatteMaterial(Vec3f(0.03f)));
        uint32_t mCyan = static_cast<uint32_t>(arcSc.materials.size());
        arcSc.materials.push_back(MakeMatteMaterial(Vec3f(0.1f, 0.9f, 0.95f)));
        uint32_t mLight = static_cast<uint32_t>(arcSc.materials.size());
        arcSc.materials.push_back(MakeMatteMaterial(Vec3f(1.0f)));

        AddQuad(arcSc, Point3f(-4.0f, -3.0f, -1.0f), Point3f(4.0f, -3.0f, -1.0f),
                Point3f(4.0f, 3.0f, -1.0f), Point3f(-4.0f, 3.0f, -1.0f), mBg);
        AddQuad(arcSc, Point3f(-2.0f, 2.0f, 3.0f), Point3f(2.0f, 2.0f, 3.0f),
                Point3f(2.0f, -2.0f, 3.0f), Point3f(-2.0f, -2.0f, 3.0f), mLight, Vec3f(4.0f));

        SceneData blasTmp;
        blasTmp.materials = arcSc.materials;
        AddBox(blasTmp, Point3f(-0.22f, -0.22f, -0.22f), Point3f(0.22f, 0.22f, 0.22f),
               Point3f(0.0f), 0.0f, mCyan);
        arcSc.blasMeshes.push_back(std::move(blasTmp.mesh));
        arcSc.instances.push_back(
            HostInstanceDesc{0u, Mat4f::Translate(Vec3f(-1.2f, -0.3f, 0.0f))});
        arcSc.instanceKeyTransforms = {
            {Mat4f::Translate(Vec3f(-1.2f, -0.3f, 0.0f))},
            {Mat4f::Translate(Vec3f(-0.4f, 0.75f, 0.0f))},
            {Mat4f::Translate(Vec3f(0.4f, 0.75f, 0.0f))},
            {Mat4f::Translate(Vec3f(1.2f, -0.3f, 0.0f))},
        };
        arcSc.motionTimeStart = 0.0f;
        arcSc.motionTimeEnd = 1.0f;

        SceneData chordSc = arcSc;
        chordSc.instanceKeyTransforms = {
            {Mat4f::Translate(Vec3f(-1.2f, -0.3f, 0.0f))},
            {Mat4f::Translate(Vec3f(1.2f, -0.3f, 0.0f))},
        };

        CameraParams camMid;
        camMid.position = Point3f(0.0f, 0.75f, 2.4f);
        camMid.lookAt = Point3f(0.0f, 0.75f, 0.0f);
        camMid.up = Vec3f(0.0f, 1.0f, 0.0f);
        camMid.vfovDeg = 42.0f;
        camMid.shutterOpen = 0.5f;
        camMid.shutterClose = 0.5f;

        SceneResource cwArc, oxArc, cwChord;
        cwArc.Build(arcSc, 0u, "", RayTraceBackend::kCWBVH8);
        oxArc.Build(arcSc, 0u, "", RayTraceBackend::kOptiX);
        cwChord.Build(chordSc, 0u, "", RayTraceBackend::kCWBVH8);

        float lCw = 0.0f, lOx = 0.0f, lChord = 0.0f;
        std::vector<float> imgCw = renderToLinear(cwArc, camMid, 32u, 32u, 8u, 2, &lCw);
        std::vector<float> imgOx = renderToLinear(oxArc, camMid, 32u, 32u, 8u, 2, &lOx);
        std::vector<float> imgChord = renderToLinear(cwChord, camMid, 32u, 32u, 8u, 2, &lChord);

        Vec3f centerCw = sampleRegionMean(imgCw, 32u, 32u, 13u, 19u, 13u, 19u);
        Vec3f centerOx = sampleRegionMean(imgOx, 32u, 32u, 13u, 19u, 13u, 19u);
        Vec3f centerChord = sampleRegionMean(imgChord, 32u, 32u, 13u, 19u, 13u, 19u);
        arcParityRmse = computeRmse(imgCw, imgOx);
        TEST_ASSERT(centerCw.z > 0.35f && centerOx.z > 0.35f && centerChord.z < 0.08f,
                    "K=4 curved instance arc failed to hit off-chord midpoint while 2-key missed");
        TEST_ASSERT(arcParityRmse < 0.025f, "K=4 curved instance arc CWBVH8 vs OptiX mismatch");
    }

    float normalRatio = 0.0f;
    float uvScaleRmse = 0.0f;
    {
        SceneData nrmSc;
        uint32_t mGlossy = static_cast<uint32_t>(nrmSc.materials.size());
        nrmSc.materials.push_back(MakeMatteMaterial(Vec3f(0.85f, 0.85f, 0.85f)));
        GpuPunctualLight dirL{};
        dirL.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
        dirL.direction = Normalize(Vec3f(-0.95f, -0.25f, -0.15f));
        dirL.colorIntensity = Vec3f(3.0f, 3.0f, 3.0f);
        nrmSc.punctualLights.push_back(dirL);

        Normal3f nStart = Normalize(Normal3f(-0.85f, 0.0f, 0.52f));
        Normal3f nEnd = Normalize(Normal3f(0.85f, 0.0f, 0.52f));
        AddTriangle(nrmSc, Point3f(-1.5f, -1.5f, 0.0f), Point3f(1.5f, -1.5f, 0.0f),
                    Point3f(1.5f, 1.5f, 0.0f), nStart, nStart, nStart, mGlossy);
        AddTriangle(nrmSc, Point3f(-1.5f, -1.5f, 0.0f), Point3f(1.5f, 1.5f, 0.0f),
                    Point3f(-1.5f, 1.5f, 0.0f), nStart, nStart, nStart, mGlossy);

        SceneData nrmStaticSc = nrmSc;
        nrmSc.triMotion.resize(nrmSc.mesh.geom.size());
        nrmSc.triNormalMotion.resize(nrmSc.mesh.geom.size());
        Vec3f dn = nEnd - nStart;
        for (size_t i = 0; i < nrmSc.triNormalMotion.size(); ++i) {
            nrmSc.triNormalMotion[i].dn0 = dn;
            nrmSc.triNormalMotion[i].dn1 = dn;
            nrmSc.triNormalMotion[i].dn2 = dn;
        }

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.0f, 2.5f);
        cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 40.0f;
        cam.shutterOpen = 0.95f;
        cam.shutterClose = 0.95f;

        SceneResource resDynCw, resDynOx, resStatCw;
        resDynCw.Build(nrmSc, 0u, "", RayTraceBackend::kCWBVH8);
        resDynOx.Build(nrmSc, 0u, "", RayTraceBackend::kOptiX);
        resStatCw.Build(nrmStaticSc, 0u, "", RayTraceBackend::kCWBVH8);

        float lDynCw = 0.0f, lDynOx = 0.0f, lStatCw = 0.0f;
        std::vector<float> imgDynCw = renderToLinear(resDynCw, cam, 32u, 32u, 4u, 2, &lDynCw);
        std::vector<float> imgDynOx = renderToLinear(resDynOx, cam, 32u, 32u, 4u, 2, &lDynOx);
        std::vector<float> imgStatCw = renderToLinear(resStatCw, cam, 32u, 32u, 4u, 2, &lStatCw);
        normalRatio = lDynCw / std::max(1e-4f, lStatCw);
        TEST_ASSERT(normalRatio > 3.0f && fabsf(lDynCw - lDynOx) < 0.02f,
                    "triNormalMotion (dn0..dn2) did not update shading normals across rayTime");

        SceneData uvSc;
        HostTexture checker;
        checker.width = 16u;
        checker.height = 16u;
        checker.isSRGB = false;
        checker.rgba8.resize(16u * 16u * 4u);
        for (uint32_t y = 0u; y < 16u; ++y) {
            for (uint32_t x = 0u; x < 16u; ++x) {
                uint8_t v = (((x >> 1u) ^ (y >> 1u)) & 1u) ? 230u : 30u;
                size_t p = (static_cast<size_t>(y) * 16u + x) * 4u;
                checker.rgba8[p + 0u] = v;
                checker.rgba8[p + 1u] = v;
                checker.rgba8[p + 2u] = v;
                checker.rgba8[p + 3u] = 255u;
            }
        }
        uvSc.textures.push_back(std::move(checker));
        GpuMaterial mTex = MakeMatteMaterial(Vec3f(1.0f));
        mTex.albedoTexId = 0;
        uvSc.materials.push_back(mTex);
        uvSc.enableSky = true;
        uvSc.skyIntensity = 1.0f;

        SceneData blasQuad;
        blasQuad.materials = uvSc.materials;
        AddTriangle(blasQuad, Point3f(-0.5f, -0.5f, 0.0f), Point3f(0.5f, -0.5f, 0.0f),
                    Point3f(0.5f, 0.5f, 0.0f), Normal3f(0.0f, 0.0f, 1.0f),
                    Normal3f(0.0f, 0.0f, 1.0f), Normal3f(0.0f, 0.0f, 1.0f), Vec2f(0.0f, 0.0f),
                    Vec2f(4.0f, 0.0f), Vec2f(4.0f, 4.0f), 0u);
        AddTriangle(blasQuad, Point3f(-0.5f, -0.5f, 0.0f), Point3f(0.5f, 0.5f, 0.0f),
                    Point3f(-0.5f, 0.5f, 0.0f), Normal3f(0.0f, 0.0f, 1.0f),
                    Normal3f(0.0f, 0.0f, 1.0f), Normal3f(0.0f, 0.0f, 1.0f), Vec2f(0.0f, 0.0f),
                    Vec2f(4.0f, 4.0f), Vec2f(0.0f, 4.0f), 0u);
        uvSc.blasMeshes.push_back(std::move(blasQuad.mesh));

        SceneData uvStaticSc = uvSc;
        uvStaticSc.instances.push_back(HostInstanceDesc{0u, Mat4f::Scale(Vec3f(2.0f, 2.0f, 1.0f))});

        uvSc.instances.push_back(HostInstanceDesc{0u, Mat4f::Scale(Vec3f(0.25f, 0.25f, 1.0f))});
        uvSc.instanceKeyTransforms = {
            {Mat4f::Scale(Vec3f(0.25f, 0.25f, 1.0f))},
            {Mat4f::Scale(Vec3f(2.0f, 2.0f, 1.0f))},
        };

        CameraParams camEnd = cam;
        camEnd.shutterOpen = 1.0f;
        camEnd.shutterClose = 1.0f;

        SceneResource resUvMotCw, resUvMotOx, resUvStatCw;
        resUvMotCw.Build(uvSc, 0u, "", RayTraceBackend::kCWBVH8);
        resUvMotOx.Build(uvSc, 0u, "", RayTraceBackend::kOptiX);
        resUvStatCw.Build(uvStaticSc, 0u, "", RayTraceBackend::kCWBVH8);
        float lUmCw = 0.0f, lUmOx = 0.0f, lUs = 0.0f;
        std::vector<float> imgUmCw = renderToLinear(resUvMotCw, camEnd, 32u, 32u, 8u, 2, &lUmCw);
        std::vector<float> imgUmOx = renderToLinear(resUvMotOx, camEnd, 32u, 32u, 8u, 2, &lUmOx);
        std::vector<float> imgUs = renderToLinear(resUvStatCw, camEnd, 32u, 32u, 8u, 2, &lUs);
        uvScaleRmse = std::max(computeRmse(imgUmCw, imgUs), computeRmse(imgUmOx, imgUs));
        TEST_ASSERT(uvScaleRmse < 0.02f,
                    "Motion-time uvScale on scaled moving instance mismatched static Scale(2.0)");
    }

    float combinedParityRmse = 0.0f;
    {
        SceneData combSc;
        uint32_t mBg = static_cast<uint32_t>(combSc.materials.size());
        combSc.materials.push_back(MakeMatteMaterial(Vec3f(0.05f)));
        uint32_t mMag = static_cast<uint32_t>(combSc.materials.size());
        combSc.materials.push_back(MakeMatteMaterial(Vec3f(0.92f, 0.18f, 0.72f)));
        uint32_t mLight = static_cast<uint32_t>(combSc.materials.size());
        combSc.materials.push_back(MakeMatteMaterial(Vec3f(1.0f)));

        AddQuad(combSc, Point3f(-4.0f, -3.0f, -1.2f), Point3f(4.0f, -3.0f, -1.2f),
                Point3f(4.0f, 3.0f, -1.2f), Point3f(-4.0f, 3.0f, -1.2f), mBg);
        AddQuad(combSc, Point3f(-2.0f, 2.0f, 3.0f), Point3f(2.0f, 2.0f, 3.0f),
                Point3f(2.0f, -2.0f, 3.0f), Point3f(-2.0f, -2.0f, 3.0f), mLight, Vec3f(4.0f));

        SceneData blasBox;
        blasBox.materials = combSc.materials;
        AddBox(blasBox, Point3f(-0.25f, -0.25f, -0.25f), Point3f(0.25f, 0.25f, 0.25f),
               Point3f(0.0f), 0.0f, mMag);
        std::vector<TriGeomMotion> bMot(blasBox.mesh.geom.size());
        for (TriGeomMotion& tm : bMot) {
            tm.dv0 = Vec3f(0.0f, 0.70f, 0.0f);
            tm.dv1 = Vec3f(0.0f, 0.70f, 0.0f);
            tm.dv2 = Vec3f(0.0f, 0.70f, 0.0f);
        }
        combSc.blasMeshes.push_back(std::move(blasBox.mesh));
        combSc.blasTriMotion.push_back(std::move(bMot));
        combSc.instances.push_back(
            HostInstanceDesc{0u, Mat4f::Translate(Vec3f(-0.6f, -0.2f, 0.0f))});
        combSc.instanceKeyTransforms = {
            {Mat4f::Translate(Vec3f(-0.6f, -0.2f, 0.0f))},
            {Mat4f::Translate(Vec3f(0.6f, -0.2f, 0.0f)) *
             Mat4f::Rotate(45.0f, Vec3f(0.0f, 0.0f, 1.0f))},
        };
        combSc.enableSky = true;
        combSc.skyIntensity = 0.4f;

        SceneData instOnlySc = combSc;
        instOnlySc.blasTriMotion.clear();

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.2f, 2.8f);
        cam.lookAt = Point3f(0.0f, 0.2f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 46.0f;
        cam.shutterOpen = 0.0f;
        cam.shutterClose = 1.0f;

        SceneResource cwComb, oxComb, cwInstOnly;
        cwComb.Build(combSc, 0u, "", RayTraceBackend::kCWBVH8);
        oxComb.Build(combSc, 0u, "", RayTraceBackend::kOptiX);
        cwInstOnly.Build(instOnlySc, 0u, "", RayTraceBackend::kCWBVH8);

        float lCw = 0.0f, lOx = 0.0f, lIo = 0.0f;
        std::vector<float> imgCw = renderToLinear(cwComb, cam, kW, kH, 16u, 3, &lCw);
        std::vector<float> imgOx = renderToLinear(oxComb, cam, kW, kH, 16u, 3, &lOx);
        std::vector<float> imgIo = renderToLinear(cwInstOnly, cam, kW, kH, 16u, 3, &lIo);
        combinedParityRmse = computeRmse(imgCw, imgOx);
        float vsInstOnly = computeRmse(imgCw, imgIo);
        TEST_ASSERT(vsInstOnly > 0.04f,
                    "Combined BLAS deformation + instance motion matched instance-only motion");
        TEST_ASSERT(combinedParityRmse < 0.03f && fabsf(lCw - lOx) < 0.02f,
                    "Combined deformation + instance motion CWBVH8 vs OptiX parity failed");

        TEST_ASSERT(oxComb.Optix().HasBlasTriMotion(),
                    "Expected OptiX combined scene to report HasBlasTriMotion before refit");
        SceneData staticComb = combSc;
        staticComb.blasTriMotion.clear();
        staticComb.instanceKeyTransforms.clear();
        staticComb.instances[0].objToWorld = Mat4f::Translate(Vec3f(0.15f, -0.2f, 0.0f));
        oxComb.RefitInstances(staticComb);
        cwComb.RefitInstances(staticComb);
        TEST_ASSERT(!oxComb.Optix().HasBlasTriMotion() && !oxComb.HasGeomMotionBlur() &&
                        oxComb.Optix().DeviceTriMotion() == nullptr,
                    "OptiX RefitInstances did not rebuild static accel after BLAS tri motion");
        TEST_ASSERT(!cwComb.Accel().HasBlasTriMotion() &&
                        cwComb.Accel().DeviceTriMotion() == nullptr,
                    "CWBVH8 RefitInstances did not clear stale BLAS motion buffers");
        float lCwRefit = 0.0f, lOxRefit = 0.0f;
        std::vector<float> imgCwRefit = renderToLinear(cwComb, cam, kW, kH, 8u, 3, &lCwRefit);
        std::vector<float> imgOxRefit = renderToLinear(oxComb, cam, kW, kH, 8u, 3, &lOxRefit);
        TEST_ASSERT(computeRmse(imgCwRefit, imgOxRefit) < 0.025f,
                    "Post-refit CWBVH8 vs OptiX parity failed after clearing BLAS motion");
    }

    float stbvhFlatRmse = 0.0f;
    float stbvhTlasRmse = 0.0f;
    {
        SceneData fastFlat;
        uint32_t mBg = static_cast<uint32_t>(fastFlat.materials.size());
        fastFlat.materials.push_back(MakeMatteMaterial(Vec3f(0.08f)));
        uint32_t mGold = static_cast<uint32_t>(fastFlat.materials.size());
        fastFlat.materials.push_back(MakeMatteMaterial(Vec3f(0.95f, 0.78f, 0.12f)));
        AddQuad(fastFlat, Point3f(-5.0f, -3.0f, -1.2f), Point3f(5.0f, -3.0f, -1.2f),
                Point3f(5.0f, 3.0f, -1.2f), Point3f(-5.0f, 3.0f, -1.2f), mBg);
        size_t boxStart = fastFlat.mesh.geom.size();
        AddBox(fastFlat, Point3f(-2.2f, -0.3f, -0.3f), Point3f(-1.6f, 0.3f, 0.3f), Point3f(0.0f),
               0.0f, mGold);
        fastFlat.triMotion.resize(fastFlat.mesh.geom.size());
        for (size_t i = boxStart; i < fastFlat.mesh.geom.size(); ++i) {
            fastFlat.triMotion[i].dv0 = Vec3f(3.8f, 0.0f, 0.0f);
            fastFlat.triMotion[i].dv1 = Vec3f(3.8f, 0.0f, 0.0f);
            fastFlat.triMotion[i].dv2 = Vec3f(3.8f, 0.0f, 0.0f);
        }
        fastFlat.enableSky = true;
        fastFlat.skyIntensity = 1.0f;

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.0f, 4.2f);
        cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 46.0f;
        cam.shutterOpen = 0.0f;
        cam.shutterClose = 1.0f;

        SceneResource cwFlat, oxFlat;
        cwFlat.Build(fastFlat, 0u, "", RayTraceBackend::kCWBVH8);
        oxFlat.Build(fastFlat, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(cwFlat.Accel().TemporalBinCount() > 1u,
                    "Expected STBVH temporalBinCount > 1 on fast-moving flat scene");
        float lCwF = 0.0f, lOxF = 0.0f;
        std::vector<float> imgCwF = renderToLinear(cwFlat, cam, kW, kH, 16u, 2, &lCwF);
        std::vector<float> imgOxF = renderToLinear(oxFlat, cam, kW, kH, 16u, 2, &lOxF);
        stbvhFlatRmse = computeRmse(imgCwF, imgOxF);
        TEST_ASSERT(stbvhFlatRmse < 0.025f && fabsf(lCwF - lOxF) / std::max(1e-4f, lCwF) < 0.02f,
                    "STBVH flat scene CWBVH8 vs OptiX parity failed");
        SceneData staticFlat = fastFlat;
        staticFlat.triMotion.clear();
        cwFlat.RefitFlatMesh(staticFlat);
        TEST_ASSERT(cwFlat.Accel().TemporalBinCount() == 1u &&
                        cwFlat.Accel().DeviceTriMotion() == nullptr,
                    "CWBVH8 RefitFlat did not reset STBVH temporal bins and motion buffers");

        SceneData fastTlas;
        fastTlas.materials = fastFlat.materials;
        AddQuad(fastTlas, Point3f(-5.0f, -3.0f, -1.2f), Point3f(5.0f, -3.0f, -1.2f),
                Point3f(5.0f, 3.0f, -1.2f), Point3f(-5.0f, 3.0f, -1.2f), mBg);
        SceneData boxTmp;
        boxTmp.materials = fastFlat.materials;
        AddBox(boxTmp, Point3f(-0.3f, -0.3f, -0.3f), Point3f(0.3f, 0.3f, 0.3f), Point3f(0.0f), 0.0f,
               mGold);
        fastTlas.blasMeshes.push_back(std::move(boxTmp.mesh));
        fastTlas.instances.push_back(
            HostInstanceDesc{0u, Mat4f::Translate(Vec3f(-1.9f, 0.0f, 0.0f))});
        fastTlas.instanceKeyTransforms = {
            {Mat4f::Translate(Vec3f(-1.9f, 0.0f, 0.0f))},
            {Mat4f::Translate(Vec3f(1.9f, 0.0f, 0.0f))},
        };
        fastTlas.enableSky = true;
        fastTlas.skyIntensity = 1.0f;

        SceneResource cwTlas, oxTlas;
        cwTlas.Build(fastTlas, 0u, "", RayTraceBackend::kCWBVH8);
        oxTlas.Build(fastTlas, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(cwTlas.Accel().TemporalBinCount() > 1u,
                    "Expected STBVH temporalBinCount > 1 on fast-moving TLAS scene");
        float lCwT = 0.0f, lOxT = 0.0f;
        std::vector<float> imgCwT = renderToLinear(cwTlas, cam, kW, kH, 16u, 2, &lCwT);
        std::vector<float> imgOxT = renderToLinear(oxTlas, cam, kW, kH, 16u, 2, &lOxT);
        stbvhTlasRmse = computeRmse(imgCwT, imgOxT);
        TEST_ASSERT(stbvhTlasRmse < 0.025f && fabsf(lCwT - lOxT) / std::max(1e-4f, lCwT) < 0.02f,
                    "STBVH TLAS scene CWBVH8 vs OptiX parity failed");
    }

    std::printf("[PASS] TestP25MotionBlurSlerpMultiKeyAndParityOracle "
                "(rotRmse=%.4f cam3kDiff=%.3f arcRmse=%.4f nrmRatio=%.2f uvRmse=%.4f "
                "combRmse=%.4f stbvhFlat=%.4f stbvhTlas=%.4f)\n",
                rotParityRmse, cam3KeyDiff, arcParityRmse, normalRatio, uvScaleRmse,
                combinedParityRmse, stbvhFlatRmse, stbvhTlasRmse);
    return true;
}

bool TestP31ExtraPrimsAndVolScatterOracle() {
    auto computeRmse = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        if (a.size() != b.size() || a.empty()) return 1e9f;
        double sq = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            sq += d * d;
        }
        return static_cast<float>(std::sqrt(sq / static_cast<double>(a.size())));
    };
    auto computeSsim = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        if (a.size() != b.size() || a.empty()) return 0.0f;
        size_t nPix = a.size() / 3u;
        double muA = 0.0;
        double muB = 0.0;
        std::vector<double> lumA(nPix);
        std::vector<double> lumB(nPix);
        for (size_t i = 0; i < nPix; ++i) {
            double la = 0.2126 * a[i * 3u] + 0.7152 * a[i * 3u + 1u] + 0.0722 * a[i * 3u + 2u];
            double lb = 0.2126 * b[i * 3u] + 0.7152 * b[i * 3u + 1u] + 0.0722 * b[i * 3u + 2u];
            lumA[i] = std::min(la, 1.0);
            lumB[i] = std::min(lb, 1.0);
            muA += lumA[i];
            muB += lumB[i];
        }
        muA /= static_cast<double>(nPix);
        muB /= static_cast<double>(nPix);
        double varA = 0.0;
        double varB = 0.0;
        double cov = 0.0;
        for (size_t i = 0; i < nPix; ++i) {
            double da = lumA[i] - muA;
            double db = lumB[i] - muB;
            varA += da * da;
            varB += db * db;
            cov += da * db;
        }
        varA /= static_cast<double>(nPix);
        varB /= static_cast<double>(nPix);
        cov /= static_cast<double>(nPix);
        constexpr double c1 = 0.01 * 0.01;
        constexpr double c2 = 0.03 * 0.03;
        return static_cast<float>(((2.0 * muA * muB + c1) * (2.0 * cov + c2)) /
                                  ((muA * muA + muB * muB + c1) * (varA + varB + c2)));
    };
    auto renderScene = [](const SceneResource& res, const CameraParams& cam, uint32_t w, uint32_t h,
                          uint32_t spp, int maxDepth, bool spectral,
                          float* outLum) -> std::vector<float> {
        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        RenderSettings settings;
        settings.maxDepth = maxDepth;
        settings.enableSpectral = spectral;
        integ.RenderSamples(res, cam, settings, spp);
        integ.ResolveAOVs();
        std::vector<float> col = integ.Film().linearColor.DownloadVector();
        double lumSum = 0.0;
        for (uint32_t i = 0u; i < w * h; ++i) {
            Vec3f c(col[i * 3u], col[i * 3u + 1u], col[i * 3u + 2u]);
            if (!IsFinite(c)) return {};
            lumSum += static_cast<double>(Luminance(c));
        }
        if (outLum != nullptr) *outLum = static_cast<float>(lumSum / static_cast<double>(w * h));
        return col;
    };

    auto makeXform = [](const Mat4f& m) -> GpuExtraPrimTransform {
        GpuExtraPrimTransform xf{};
        for (int i = 0; i < 12; ++i) {
            xf.objToWorld[i] = m.m[static_cast<size_t>(i)];
        }
        InvertAffine3x4(xf.objToWorld, xf.worldToObj);
        return xf;
    };

    float mixedRmse = 0.0f;
    float mixedSsim = 0.0f;
    float spectralRelDiff = 0.0f;
    {
        constexpr uint32_t kW = 64u;
        constexpr uint32_t kH = 64u;
        constexpr uint32_t kSpp = 16u;

        SceneData sc;
        uint32_t mFloor = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.45f, 0.45f, 0.43f)));
        uint32_t mRed = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.82f, 0.22f, 0.18f)));
        uint32_t mGreen = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.20f, 0.72f, 0.28f)));
        uint32_t mBlue = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.18f, 0.36f, 0.85f)));
        uint32_t mGold = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.88f, 0.68f, 0.20f)));
        uint32_t mCyan = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.20f, 0.78f, 0.82f)));
        uint32_t mPurple = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.72f, 0.24f, 0.76f)));

        AddQuad(sc, Point3f(-4.5f, 0.0f, 4.5f), Point3f(4.5f, 0.0f, 4.5f),
                Point3f(4.5f, 0.0f, -4.5f), Point3f(-4.5f, 0.0f, -4.5f), mFloor);
        sc.enableSky = true;
        sc.skyIntensity = 0.85f;
        sc.motionTimeStart = 0.0f;
        sc.motionTimeEnd = 1.0f;

        {
            GpuCurve c{};
            c.p0 = Point3f(-1.55f, 0.05f, 0.20f);
            c.p1 = Point3f(-1.35f, 0.55f, 0.35f);
            c.p2 = Point3f(-1.50f, 1.05f, 0.10f);
            c.p3 = Point3f(-1.25f, 1.55f, 0.25f);
            c.w0 = 0.14f;
            c.w1 = 0.08f;
            c.matId = mRed;
            c.flags = PackCurveFlags(CurveBasis::kBSpline, CurveType::kCylinder);
            sc.curves.push_back(c);
            GpuCurveExt ext{};
            ext.transformIdx = 0xFFFFFFFFu;
            ext.motionIdx = 0xFFFFFFFFu;
            sc.curveExts.push_back(ext);
        }
        {
            GpuCurve c{};
            c.p0 = Point3f(-1.10f, 0.05f, -0.10f);
            c.p1 = Point3f(-0.95f, 0.45f, 0.10f);
            c.p2 = Point3f(-0.80f, 1.05f, -0.05f);
            c.p3 = Point3f(-0.95f, 1.50f, 0.15f);
            c.w0 = 0.13f;
            c.w1 = 0.09f;
            c.matId = mGreen;
            c.flags = PackCurveFlags(CurveBasis::kCatmullRom, CurveType::kFlat);
            sc.curves.push_back(c);
            GpuCurveExt ext{};
            ext.transformIdx = 0xFFFFFFFFu;
            ext.motionIdx = 0xFFFFFFFFu;
            sc.curveExts.push_back(ext);
        }
        {
            GpuCurve c{};
            c.p0 = Point3f(-0.55f, 0.10f, 0.15f);
            c.p1 = Point3f(-0.45f, 0.55f, 0.25f);
            c.p2 = Point3f(-0.35f, 1.00f, 0.10f);
            c.p3 = Point3f(-0.45f, 1.45f, 0.20f);
            c.w0 = 0.18f;
            c.w1 = 0.12f;
            c.matId = mGold;
            c.flags = PackCurveFlags(CurveBasis::kBezier, CurveType::kRibbon);
            sc.curves.push_back(c);
            GpuCurveExt ext{};
            ext.n0 = Normal3f(0.0f, 0.0f, 1.0f);
            ext.n1 = Normalize(Normal3f(0.35f, 0.0f, 0.94f));
            ext.transformIdx = 0xFFFFFFFFu;
            ext.motionIdx = 0xFFFFFFFFu;
            sc.curveExts.push_back(ext);
        }

        {
            uint32_t xfIdx = static_cast<uint32_t>(sc.extraPrimTransforms.size());
            sc.extraPrimTransforms.push_back(
                makeXform(Mat4f::Translate(Vec3f(-0.02f, 0.45f, 0.15f)) *
                          Mat4f::Rotate(-90.0f, Vec3f(1.0f, 0.0f, 0.0f))));
            GpuAnalyticPrim ap{};
            ap.type = static_cast<uint32_t>(AnalyticPrimType::kPartialSphere);
            ap.matId = mBlue;
            ap.p0 = 0.34f;
            ap.p1 = -0.22f;
            ap.p2 = 0.24f;
            ap.p3 = 1.65f * kPi;
            ap.transformIdx = xfIdx;
            ap.motionIdx = 0xFFFFFFFFu;
            sc.analyticPrims.push_back(ap);
        }
        {
            uint32_t xfIdx = static_cast<uint32_t>(sc.extraPrimTransforms.size());
            sc.extraPrimTransforms.push_back(
                makeXform(Mat4f::Translate(Vec3f(0.56f, 0.05f, 0.10f)) *
                          Mat4f::Rotate(-90.0f, Vec3f(1.0f, 0.0f, 0.0f))));
            GpuAnalyticPrim ap{};
            ap.type = static_cast<uint32_t>(AnalyticPrimType::kCylinder);
            ap.matId = mCyan;
            ap.p0 = 0.22f;
            ap.p1 = 0.0f;
            ap.p2 = 0.78f;
            ap.p3 = 1.75f * kPi;
            ap.transformIdx = xfIdx;
            ap.motionIdx = 0xFFFFFFFFu;
            sc.analyticPrims.push_back(ap);
        }
        {
            uint32_t xfIdx = static_cast<uint32_t>(sc.extraPrimTransforms.size());
            sc.extraPrimTransforms.push_back(
                makeXform(Mat4f::Translate(Vec3f(1.08f, 0.05f, 0.08f)) *
                          Mat4f::Rotate(-90.0f, Vec3f(1.0f, 0.0f, 0.0f))));
            GpuAnalyticPrim ap{};
            ap.type = static_cast<uint32_t>(AnalyticPrimType::kCone);
            ap.matId = mPurple;
            ap.p0 = 0.28f;
            ap.p1 = 0.85f;
            ap.p2 = 2.0f * kPi;
            ap.transformIdx = xfIdx;
            ap.motionIdx = 0xFFFFFFFFu;
            sc.analyticPrims.push_back(ap);
        }
        {
            uint32_t xfIdx = static_cast<uint32_t>(sc.extraPrimTransforms.size());
            sc.extraPrimTransforms.push_back(
                makeXform(Mat4f::Translate(Vec3f(0.05f, 1.15f, -0.10f)) *
                          Mat4f::Rotate(14.0f, Vec3f(0.0f, 1.0f, 0.0f))));
            GpuAnalyticPrim ap{};
            ap.type = static_cast<uint32_t>(AnalyticPrimType::kDisk);
            ap.matId = mGold;
            ap.p0 = 0.0f;
            ap.p1 = 0.36f;
            ap.p2 = 0.14f;
            ap.p3 = 1.65f * kPi;
            ap.transformIdx = xfIdx;
            ap.motionIdx = 0xFFFFFFFFu;
            sc.analyticPrims.push_back(ap);
        }
        {
            uint32_t xfIdx = static_cast<uint32_t>(sc.extraPrimTransforms.size());
            sc.extraPrimTransforms.push_back(
                makeXform(Mat4f::Translate(Vec3f(0.70f, 0.95f, -0.15f)) *
                          Mat4f::Rotate(-90.0f, Vec3f(1.0f, 0.0f, 0.0f))));
            GpuAnalyticPrim ap{};
            ap.type = static_cast<uint32_t>(AnalyticPrimType::kParaboloid);
            ap.matId = mRed;
            ap.p0 = 0.28f;
            ap.p1 = 0.02f;
            ap.p2 = 0.55f;
            ap.p3 = 2.0f * kPi;
            ap.transformIdx = xfIdx;
            ap.motionIdx = 0xFFFFFFFFu;
            sc.analyticPrims.push_back(ap);
        }
        {
            GpuAnalyticPrim ptSph{};
            ptSph.type = static_cast<uint32_t>(AnalyticPrimType::kPoint);
            ptSph.matId = mGreen;
            ptSph.p0 = 1.42f;
            ptSph.p1 = 1.15f;
            ptSph.p2 = 0.20f;
            ptSph.p3 = 0.18f;
            ptSph.transformIdx = 0xFFFFFFFFu;
            ptSph.motionIdx = 0xFFFFFFFFu;
            sc.analyticPrims.push_back(ptSph);

            GpuAnalyticPrim ptDisc{};
            ptDisc.type = static_cast<uint32_t>(AnalyticPrimType::kPoint);
            ptDisc.matId = mBlue;
            ptDisc.p0 = 1.42f;
            ptDisc.p1 = 0.68f;
            ptDisc.p2 = 0.25f;
            ptDisc.p3 = 0.18f;
            ptDisc.q0 = 0.0f;
            ptDisc.q1 = 0.2f;
            ptDisc.q2 = 1.0f;
            ptDisc.transformIdx = 0xFFFFFFFFu;
            ptDisc.motionIdx = 0xFFFFFFFFu;
            sc.analyticPrims.push_back(ptDisc);
        }
        {
            uint32_t motIdx = static_cast<uint32_t>(sc.extraPrimMotion.size());
            Mat4f mStart = Mat4f::Translate(Vec3f(-0.35f, 1.18f, 0.35f)) *
                           Mat4f::Rotate(-20.0f, Vec3f(0.0f, 0.0f, 1.0f));
            Mat4f mEnd = Mat4f::Translate(Vec3f(-0.10f, 1.30f, 0.35f)) *
                         Mat4f::Rotate(20.0f, Vec3f(0.0f, 0.0f, 1.0f));
            GpuExtraPrimMotion mot{};
            mot.startSrt = DecomposeAffine3x4ToSRT(mStart.m.data(), 0.0f);
            mot.endSrt = DecomposeAffine3x4ToSRT(mEnd.m.data(), 1.0f);
            sc.extraPrimMotion.push_back(mot);

            GpuAnalyticPrim ap{};
            ap.type = static_cast<uint32_t>(AnalyticPrimType::kCylinder);
            ap.matId = mPurple;
            ap.p0 = 0.13f;
            ap.p1 = -0.22f;
            ap.p2 = 0.22f;
            ap.p3 = 2.0f * kPi;
            ap.transformIdx = 0xFFFFFFFFu;
            ap.motionIdx = motIdx;
            sc.analyticPrims.push_back(ap);
        }

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.92f, 3.65f);
        cam.lookAt = Point3f(0.0f, 0.72f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 42.0f;
        cam.shutterOpen = 0.0f;
        cam.shutterClose = 1.0f;

        SceneResource cwRes;
        cwRes.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        float cwLum = 0.0f;
        std::vector<float> cwImg = renderScene(cwRes, cam, kW, kH, kSpp, 4, false, &cwLum);
        TEST_ASSERT(!cwImg.empty() && cwLum > 0.10f, "CWBVH8 P3.1 mixed extra prim render failed");

        float spLum = 0.0f;
        std::vector<float> spImg = renderScene(cwRes, cam, kW, kH, kSpp, 4, true, &spLum);
        TEST_ASSERT(!spImg.empty() && spLum > 0.10f,
                    "Spectral P3.1 mixed extra prim render failed");
        spectralRelDiff = fabsf(cwLum - spLum) / std::max(1e-4f, cwLum);
        TEST_ASSERT(spectralRelDiff < 0.08f, "RGB vs Spectral P3.1 mixed extra prim parity failed");

#if !defined(PBRT_HAS_OPTIX)
        TEST_ASSERT(false, "OptiX support is required for TestP31ExtraPrimsAndVolScatterOracle");
#else
        TEST_ASSERT(OptixBackend::IsAvailable(), "OptiX runtime must be available");
        SceneResource oxRes;
        oxRes.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(oxRes.UsingOptix() && oxRes.Optix().HasHwExtraPrims(),
                    "OptiX did not build hardware/custom extra prim GAS");
        float oxLum = 0.0f;
        std::vector<float> oxImg = renderScene(oxRes, cam, kW, kH, kSpp, 4, false, &oxLum);
        TEST_ASSERT(!oxImg.empty() && oxLum > 0.10f, "OptiX P3.1 mixed extra prim render failed");
        mixedRmse = computeRmse(cwImg, oxImg);
        mixedSsim = computeSsim(cwImg, oxImg);
        TEST_ASSERT(mixedRmse < 0.01f && mixedSsim > 0.99f,
                    "P3.1 mixed extra prims CWBVH8 vs OptiX parity failed");
#endif
    }

    float volCwLum = 0.0f;
    float volOxLum = 0.0f;
    float volRmse = 0.0f;
    {
        constexpr uint32_t kW = 64u;
        constexpr uint32_t kH = 64u;
        constexpr uint32_t kSpp = 24u;

        SceneData sc;
        uint32_t mBlack = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f, 0.0f, 0.0f)));

        uint32_t xfDisk = static_cast<uint32_t>(sc.extraPrimTransforms.size());
        sc.extraPrimTransforms.push_back(makeXform(Mat4f::Translate(Vec3f(0.0f, 0.0f, -2.5f))));
        GpuAnalyticPrim backDisk{};
        backDisk.type = static_cast<uint32_t>(AnalyticPrimType::kDisk);
        backDisk.matId = mBlack;
        backDisk.p0 = 0.0f;
        backDisk.p1 = 8.0f;
        backDisk.p2 = 0.0f;
        backDisk.p3 = 2.0f * kPi;
        backDisk.transformIdx = xfDisk;
        backDisk.motionIdx = 0xFFFFFFFFu;
        sc.analyticPrims.push_back(backDisk);

        sc.spherePrims.push_back(
            GpuSpherePrim{Point3f(-0.45f, 0.0f, -1.2f), 0.45f, mBlack, 0u, 0u, 0u});
        GpuCurve fgCurve{};
        fgCurve.p0 = Point3f(0.35f, -0.7f, -1.1f);
        fgCurve.p1 = Point3f(0.45f, -0.2f, -1.1f);
        fgCurve.p2 = Point3f(0.35f, 0.3f, -1.1f);
        fgCurve.p3 = Point3f(0.45f, 0.8f, -1.1f);
        fgCurve.w0 = 0.25f;
        fgCurve.w1 = 0.25f;
        fgCurve.matId = mBlack;
        fgCurve.flags = PackCurveFlags(CurveBasis::kBSpline, CurveType::kCylinder);
        sc.curves.push_back(fgCurve);
        GpuCurveExt fgExt{};
        fgExt.transformIdx = 0xFFFFFFFFu;
        fgExt.motionIdx = 0xFFFFFFFFu;
        sc.curveExts.push_back(fgExt);

        GpuMedium med{};
        med.sigmaA = Vec3f(0.02f, 0.02f, 0.02f);
        med.sigmaS = Vec3f(0.45f, 0.45f, 0.45f);
        med.g = 0.15f;
        med.type = static_cast<uint32_t>(MediumType::kHomogeneous);
        med.bMin = Point3f(-10.0f, -10.0f, -10.0f);
        med.bMax = Point3f(10.0f, 10.0f, 10.0f);
        sc.media.push_back(med);

        GpuPunctualLight ptLight{};
        ptLight.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        ptLight.position = Point3f(0.25f, 0.30f, 0.40f);
        ptLight.colorIntensity = Vec3f(18.0f, 16.0f, 14.0f);
        sc.punctualLights.push_back(ptLight);

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.0f, 2.2f);
        cam.lookAt = Point3f(0.0f, 0.0f, -1.2f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 45.0f;

        SceneResource cwRes;
        cwRes.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        std::vector<float> cwImg = renderScene(cwRes, cam, kW, kH, kSpp, 4, false, &volCwLum);
        TEST_ASSERT(!cwImg.empty() && volCwLum > 0.04f,
                    "Expected strong positive volumetric in-scattering in front of black extra "
                    "prims on CWBVH8");

#if !defined(PBRT_HAS_OPTIX)
        TEST_ASSERT(false, "OptiX support is required for volumetric extra-prim parity");
#else
        SceneResource oxRes;
        oxRes.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(oxRes.UsingOptix() && oxRes.Optix().HasHwExtraPrims(),
                    "OptiX volumetric extra-prim scene did not enable HW extra prims");
        std::vector<float> oxImg = renderScene(oxRes, cam, kW, kH, kSpp, 4, false, &volOxLum);
        TEST_ASSERT(!oxImg.empty() && volOxLum > 0.04f,
                    "Expected strong positive volumetric in-scattering in front of black extra "
                    "prims on OptiX");
        volRmse = computeRmse(cwImg, oxImg);
        float volRel = fabsf(volCwLum - volOxLum) / std::max(1e-4f, volCwLum);
        TEST_ASSERT(volRel < 0.08f && volRmse < 0.04f,
                    "Volumetric scattering in front of extra prims CWBVH8 vs OptiX parity failed");
#endif
    }

    float scaleRmse = 0.0f;
    {
        constexpr uint32_t kW = 64u;
        constexpr uint32_t kH = 64u;
        constexpr uint32_t kSpp = 4u;

        SceneData sc;
        uint32_t mA = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.75f, 0.35f, 0.25f)));
        uint32_t mB = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.25f, 0.65f, 0.78f)));
        sc.enableSky = true;
        sc.skyIntensity = 0.8f;

        uint32_t rng = 0x51A7E123u;
        auto rnd = [&]() -> float {
            rng = rng * 1664525u + 1013904223u;
            return static_cast<float>(rng & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
        };
        for (uint32_t i = 0u; i < 1000u; ++i) {
            Point3f b((rnd() - 0.5f) * 6.0f, (rnd() - 0.5f) * 4.0f, (rnd() - 0.5f) * 4.0f);
            GpuCurve c{};
            c.p0 = b;
            c.p1 = b + Vec3f(0.05f, 0.14f, 0.03f);
            c.p2 = b + Vec3f(-0.04f, 0.28f, -0.02f);
            c.p3 = b + Vec3f(0.03f, 0.42f, 0.04f);
            c.w0 = 0.04f;
            c.w1 = 0.02f;
            c.matId = (i & 1u) ? mA : mB;
            c.flags = PackCurveFlags((i % 3u == 0u) ? CurveBasis::kBSpline : CurveBasis::kBezier,
                                     CurveType::kCylinder);
            sc.curves.push_back(c);
        }
        for (uint32_t i = 0u; i < 500u; ++i) {
            Point3f c((rnd() - 0.5f) * 6.0f, (rnd() - 0.5f) * 4.0f, (rnd() - 0.5f) * 4.0f);
            sc.spherePrims.push_back(GpuSpherePrim{c, 0.05f + 0.04f * rnd(), mA, 0u, 0u, 0u});
        }
        for (uint32_t i = 0u; i < 500u; ++i) {
            GpuAnalyticPrim ap{};
            ap.type = static_cast<uint32_t>(AnalyticPrimType::kPoint);
            ap.matId = mB;
            ap.p0 = (rnd() - 0.5f) * 6.0f;
            ap.p1 = (rnd() - 0.5f) * 4.0f;
            ap.p2 = (rnd() - 0.5f) * 4.0f;
            ap.p3 = 0.04f + 0.04f * rnd();
            ap.transformIdx = 0xFFFFFFFFu;
            ap.motionIdx = 0xFFFFFFFFu;
            sc.analyticPrims.push_back(ap);
        }

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.0f, 6.2f);
        cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 45.0f;

        SceneResource cwRes;
        cwRes.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        float cwLum = 0.0f;
        std::vector<float> cwImg = renderScene(cwRes, cam, kW, kH, kSpp, 3, false, &cwLum);
        TEST_ASSERT(!cwImg.empty() && cwLum > 0.05f, "2000 extra prims CWBVH8 render failed");

#if !defined(PBRT_HAS_OPTIX)
        TEST_ASSERT(false, "OptiX support is required for 2000-prim scaling sanity");
#else
        SceneResource oxRes;
        oxRes.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        float oxLum = 0.0f;
        std::vector<float> oxImg = renderScene(oxRes, cam, kW, kH, kSpp, 3, false, &oxLum);
        TEST_ASSERT(!oxImg.empty() && oxLum > 0.05f, "2000 extra prims OptiX render failed");
        scaleRmse = computeRmse(cwImg, oxImg);
        TEST_ASSERT(scaleRmse < 0.025f, "2000 extra prims CWBVH8 vs OptiX parity failed");
#endif
    }

    std::printf("[PASS] TestP31ExtraPrimsAndVolScatterOracle "
                "(mixedRmse=%.5f mixedSsim=%.5f specDiff=%.4f volCw=%.4f volOx=%.4f "
                "volRmse=%.4f scale2kRmse=%.4f)\n",
                mixedRmse, mixedSsim, spectralRelDiff, volCwLum, volOxLum, volRmse, scaleRmse);
    return true;
}

bool TestP31InstancingMasksOverridesAndGpuBvhOracle() {
    auto computeRmse = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        if (a.size() != b.size() || a.empty()) return 1e9f;
        double sq = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            sq += d * d;
        }
        return static_cast<float>(std::sqrt(sq / static_cast<double>(a.size())));
    };
    auto computeSsim = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        if (a.size() != b.size() || a.empty()) return 0.0f;
        size_t nPix = a.size() / 3u;
        double muA = 0.0;
        double muB = 0.0;
        std::vector<double> lumA(nPix);
        std::vector<double> lumB(nPix);
        for (size_t i = 0; i < nPix; ++i) {
            double la = 0.2126 * a[i * 3u] + 0.7152 * a[i * 3u + 1u] + 0.0722 * a[i * 3u + 2u];
            double lb = 0.2126 * b[i * 3u] + 0.7152 * b[i * 3u + 1u] + 0.0722 * b[i * 3u + 2u];
            lumA[i] = std::min(la, 1.0);
            lumB[i] = std::min(lb, 1.0);
            muA += lumA[i];
            muB += lumB[i];
        }
        muA /= static_cast<double>(nPix);
        muB /= static_cast<double>(nPix);
        double varA = 0.0;
        double varB = 0.0;
        double cov = 0.0;
        for (size_t i = 0; i < nPix; ++i) {
            double da = lumA[i] - muA;
            double db = lumB[i] - muB;
            varA += da * da;
            varB += db * db;
            cov += da * db;
        }
        varA /= static_cast<double>(nPix);
        varB /= static_cast<double>(nPix);
        cov /= static_cast<double>(nPix);
        constexpr double c1 = 0.01 * 0.01;
        constexpr double c2 = 0.03 * 0.03;
        return static_cast<float>(((2.0 * muA * muB + c1) * (2.0 * cov + c2)) /
                                  ((muA * muA + muB * muB + c1) * (varA + varB + c2)));
    };
    auto renderScene = [](const SceneResource& res, const CameraParams& cam, uint32_t w, uint32_t h,
                          uint32_t spp, int maxDepth,
                          float* outLum = nullptr) -> std::vector<float> {
        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        RenderSettings settings;
        settings.maxDepth = maxDepth;
        integ.RenderSamples(res, cam, settings, spp);
        integ.ResolveAOVs();
        std::vector<float> col = integ.Film().linearColor.DownloadVector();
        double lumSum = 0.0;
        for (uint32_t i = 0u; i < w * h; ++i) {
            Vec3f c(col[i * 3u], col[i * 3u + 1u], col[i * 3u + 2u]);
            if (!IsFinite(c)) return {};
            lumSum += static_cast<double>(Luminance(c));
        }
        if (outLum != nullptr) *outLum = static_cast<float>(lumSum / static_cast<double>(w * h));
        return col;
    };
    auto sampleRegionRgb = [](const std::vector<float>& img, uint32_t w, uint32_t h,
                              const CameraParams& cam, const Point3f& worldPt,
                              int radiusPx = 1) -> Vec3f {
        Vec3f fwd = Normalize(cam.lookAt - cam.position);
        Vec3f right = Normalize(Cross(fwd, cam.up));
        Vec3f up = Cross(right, fwd);
        Vec3f rel = worldPt - cam.position;
        float z = Dot(rel, fwd);
        if (z <= 1e-4f) return Vec3f(0.0f);
        float tanHalf = std::tan(Radians(0.5f * cam.vfovDeg));
        float aspect = static_cast<float>(w) / static_cast<float>(h);
        float sx = Dot(rel, right) / (z * tanHalf);
        float sy = Dot(rel, up) / (z * tanHalf);
        float uPx = (sx / aspect) * 0.5f + 0.5f;
        float vPx = 0.5f - sy * 0.5f;
        int cx =
            std::clamp(static_cast<int>(uPx * static_cast<float>(w)), 0, static_cast<int>(w) - 1);
        int cy =
            std::clamp(static_cast<int>(vPx * static_cast<float>(h)), 0, static_cast<int>(h) - 1);
        Vec3f sum(0.0f);
        int cnt = 0;
        for (int dy = -radiusPx; dy <= radiusPx; ++dy) {
            int y = std::clamp(cy + dy, 0, static_cast<int>(h) - 1);
            for (int dx = -radiusPx; dx <= radiusPx; ++dx) {
                int x = std::clamp(cx + dx, 0, static_cast<int>(w) - 1);
                size_t idx = (static_cast<size_t>(y) * w + static_cast<size_t>(x)) * 3u;
                sum += Vec3f(img[idx], img[idx + 1u], img[idx + 2u]);
                ++cnt;
            }
        }
        return (cnt > 0) ? (sum / static_cast<float>(cnt)) : Vec3f(0.0f);
    };

    float subARmse = 0.0f;
    float subASsim = 0.0f;
    {
        constexpr uint32_t kW = 96u;
        constexpr uint32_t kH = 64u;
        constexpr uint32_t kSpp = 32u;

        SceneData sc;
        HostTexture alphaTex;
        alphaTex.width = 16u;
        alphaTex.height = 16u;
        alphaTex.isSRGB = false;
        alphaTex.wrap = TextureWrap::kClamp;
        alphaTex.rgba8.resize(16u * 16u * 4u, 255u);
        for (uint32_t ty = 0u; ty < 16u; ++ty) {
            for (uint32_t tx = 0u; tx < 16u; ++tx) {
                bool opaque = ((tx < 8u) == (ty < 8u));
                alphaTex.rgba8[(ty * 16u + tx) * 4u + 3u] = opaque ? 255u : 0u;
            }
        }
        sc.textures.push_back(alphaTex);

        auto pushMat = [&](const GpuMaterial& m, const Vec3f& em = Vec3f(0.0f)) -> uint32_t {
            uint32_t id = static_cast<uint32_t>(sc.materials.size());
            sc.materials.push_back(m);
            GpuMaterialExt ext{};
            InitDefaultMaterialExt(&ext);
            if (Luminance(em) > 0.0f) {
                ext.emissionColor = em;
                ext.emissionScale = 1.0f;
            }
            sc.materialExt.push_back(ext);
            return id;
        };

        uint32_t mFloor = pushMat(MakeMatteMaterial(Vec3f(0.55f, 0.55f, 0.55f)));
        uint32_t mGray = pushMat(MakeMatteMaterial(Vec3f(0.45f, 0.45f, 0.45f)));
        uint32_t mRed = pushMat(MakeMatteMaterial(Vec3f(0.85f, 0.08f, 0.06f)));
        uint32_t mGreen = pushMat(MakeMatteMaterial(Vec3f(0.08f, 0.82f, 0.10f)));
        GpuMaterial emMat = MakeMatteMaterial(Vec3f(0.1f));
        emMat.flags |= kMatFlagDoubleSided;
        uint32_t mEmissive = pushMat(emMat, Vec3f(12.0f, 10.0f, 6.0f));
        GpuMaterial alphaMat = MakeMatteMaterial(Vec3f(0.88f, 0.10f, 0.78f));
        alphaMat.flags |= kMatFlagAlphaMask;
        alphaMat.albedoTexId = 0;
        alphaMat.alphaCutoff = 0.5f;
        uint32_t mAlpha = pushMat(alphaMat);

        AddQuad(sc, Point3f(-5.0f, -0.60f, 5.0f), Point3f(5.0f, -0.60f, 5.0f),
                Point3f(5.0f, -0.60f, -5.0f), Point3f(-5.0f, -0.60f, -5.0f), mFloor);
        sc.enableSky = true;
        sc.skyIntensity = 0.40f;

        SceneData tmpQuad;
        tmpQuad.materials = sc.materials;
        AddQuad(tmpQuad, Point3f(-0.45f, -0.45f, 0.0f), Point3f(0.45f, -0.45f, 0.0f),
                Point3f(0.45f, 0.45f, 0.0f), Point3f(-0.45f, 0.45f, 0.0f), mGray);
        sc.blasMeshes.push_back(std::move(tmpQuad.mesh));

        HostInstanceGroup gLeaf;
        HostInstanceDesc leaf{};
        leaf.blasIdx = 0u;
        leaf.objToWorld = Mat4f::Identity();
        gLeaf.leafInstances.push_back(leaf);

        HostInstanceGroup gMidLeft;
        gMidLeft.childGroups.push_back(
            HostChildGroupRef{0u, Mat4f::Translate(Vec3f(-0.55f, 0.0f, 0.0f)), mRed, kVisAll});
        gMidLeft.childGroups.push_back(
            HostChildGroupRef{0u, Mat4f::Translate(Vec3f(0.55f, 0.0f, 0.0f)), mGreen, kVisAll});

        HostInstanceGroup gMidRight;
        gMidRight.childGroups.push_back(
            HostChildGroupRef{0u, Mat4f::Translate(Vec3f(-0.55f, 0.0f, 0.0f)), mEmissive, kVisAll});
        gMidRight.childGroups.push_back(
            HostChildGroupRef{0u, Mat4f::Translate(Vec3f(0.55f, 0.0f, 0.0f)), mAlpha, kVisAll});

        HostInstanceGroup gRoot;
        gRoot.childGroups.push_back(
            HostChildGroupRef{1u, Mat4f::Translate(Vec3f(-1.10f, 0.0f, 0.0f))});
        gRoot.childGroups.push_back(
            HostChildGroupRef{2u, Mat4f::Translate(Vec3f(1.10f, 0.0f, 0.0f))});

        sc.instanceGroups = {gLeaf, gMidLeft, gMidRight, gRoot};
        sc.groupInstances.push_back(HostGroupInstance{3u, Mat4f::Identity()});

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.10f, 4.35f);
        cam.lookAt = Point3f(0.0f, -0.08f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 36.0f;

        SceneResource cwRes;
        cwRes.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        std::vector<float> cwImg = renderScene(cwRes, cam, kW, kH, kSpp, 4);
        TEST_ASSERT(!cwImg.empty(), "Subtest A CWBVH8 render failed");

        auto checkSubA = [&](const std::vector<float>& img, const char* tag) -> bool {
            Vec3f cRed = sampleRegionRgb(img, kW, kH, cam, Point3f(-1.65f, 0.0f, 0.0f), 1);
            Vec3f cGreen = sampleRegionRgb(img, kW, kH, cam, Point3f(-0.55f, 0.0f, 0.0f), 1);
            Vec3f cEm = sampleRegionRgb(img, kW, kH, cam, Point3f(0.55f, 0.0f, 0.0f), 1);
            Vec3f cFloorUnderRed =
                sampleRegionRgb(img, kW, kH, cam, Point3f(-1.65f, -0.60f, 0.35f), 1);
            Vec3f cFloorUnderEm =
                sampleRegionRgb(img, kW, kH, cam, Point3f(0.55f, -0.60f, 0.35f), 1);
            Vec3f cAlphaOpaque =
                sampleRegionRgb(img, kW, kH, cam, Point3f(1.65f - 0.22f, -0.22f, 0.0f), 0);
            Vec3f cAlphaClear =
                sampleRegionRgb(img, kW, kH, cam, Point3f(1.65f - 0.22f, 0.22f, 0.0f), 0);
            if (!(cRed.x > 2.5f * cRed.y && cRed.x > 2.5f * cRed.z)) {
                std::fprintf(stderr,
                             "FAIL Subtest A (%s): red override mismatch (%.3f,%.3f,%.3f)\n", tag,
                             cRed.x, cRed.y, cRed.z);
                return false;
            }
            if (!(cGreen.y > 2.5f * cGreen.x && cGreen.y > 2.5f * cGreen.z)) {
                std::fprintf(stderr,
                             "FAIL Subtest A (%s): green override mismatch (%.3f,%.3f,%.3f)\n", tag,
                             cGreen.x, cGreen.y, cGreen.z);
                return false;
            }
            if (!(Luminance(cEm) > 4.0f)) {
                std::fprintf(stderr, "FAIL Subtest A (%s): emissive override too dim (%.3f)\n", tag,
                             Luminance(cEm));
                return false;
            }
            if (!(Luminance(cFloorUnderEm) > 1.8f * Luminance(cFloorUnderRed))) {
                std::fprintf(stderr,
                             "FAIL Subtest A (%s): emissive override did not illuminate floor "
                             "(underEm=%.3f underRed=%.3f)\n",
                             tag, Luminance(cFloorUnderEm), Luminance(cFloorUnderRed));
                return false;
            }
            if (!(cAlphaOpaque.x > 2.0f * cAlphaOpaque.y &&
                  cAlphaOpaque.z > 2.0f * cAlphaOpaque.y)) {
                std::fprintf(stderr,
                             "FAIL Subtest A (%s): alpha-cutout opaque square mismatch "
                             "(%.3f,%.3f,%.3f)\n",
                             tag, cAlphaOpaque.x, cAlphaOpaque.y, cAlphaOpaque.z);
                return false;
            }
            if (!(cAlphaClear.z > cAlphaClear.x && cAlphaClear.y > 0.15f)) {
                std::fprintf(stderr,
                             "FAIL Subtest A (%s): alpha-cutout transparent square did not pass "
                             "sky through (%.3f,%.3f,%.3f)\n",
                             tag, cAlphaClear.x, cAlphaClear.y, cAlphaClear.z);
                return false;
            }
            return true;
        };
        TEST_ASSERT(checkSubA(cwImg, "CWBVH8"), "Subtest A CWBVH8 behavioral check failed");

#if !defined(PBRT_HAS_OPTIX)
        TEST_ASSERT(false, "OptiX support is required for Subtest A parity");
#else
        TEST_ASSERT(OptixBackend::IsAvailable(), "OptiX runtime must be available");
        SceneResource oxRes;
        oxRes.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(oxRes.UsingOptix(), "Subtest A OptiX backend not active");
        std::vector<float> oxImg = renderScene(oxRes, cam, kW, kH, kSpp, 4);
        TEST_ASSERT(!oxImg.empty(), "Subtest A OptiX render failed");
        TEST_ASSERT(checkSubA(oxImg, "OptiX"), "Subtest A OptiX behavioral check failed");
        subARmse = computeRmse(cwImg, oxImg);
        subASsim = computeSsim(cwImg, oxImg);
        TEST_ASSERT(subARmse < 0.01f && subASsim > 0.99f,
                    "Subtest A nested hierarchy + overrides CWBVH8 vs OptiX parity failed");
#endif
    }

    float subBRmse = 0.0f;
    float subBSsim = 0.0f;
    {
        constexpr uint32_t kW = 96u;
        constexpr uint32_t kH = 64u;
        constexpr uint32_t kSpp = 16u;

        SceneData sc;
        uint32_t mFloor = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.75f, 0.75f, 0.75f)));
        uint32_t mMirror = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMirrorMaterial(Vec3f(0.95f, 0.95f, 0.95f)));
        uint32_t mRed = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.88f, 0.08f, 0.08f)));
        uint32_t mGreen = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.08f, 0.85f, 0.08f)));
        uint32_t mBlue = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.08f, 0.14f, 0.88f)));

        AddQuad(sc, Point3f(-6.0f, 0.0f, 6.0f), Point3f(6.0f, 0.0f, 6.0f),
                Point3f(6.0f, 0.0f, -6.0f), Point3f(-6.0f, 0.0f, -6.0f), mFloor);
        AddQuad(sc, Point3f(-3.8f, 0.0f, -1.6f), Point3f(3.8f, 0.0f, -1.6f),
                Point3f(3.8f, 3.0f, -1.6f), Point3f(-3.8f, 3.0f, -1.6f), mMirror);

        GpuPunctualLight sun{};
        sun.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
        sun.direction = Normalize(Vec3f(0.0f, -1.0f, 0.0f));
        sun.colorIntensity = Vec3f(3.0f, 3.0f, 3.0f);
        sc.punctualLights.push_back(sun);
        sc.enableSky = true;
        sc.skyIntensity = 0.15f;

        SceneData tmpBox;
        tmpBox.materials = sc.materials;
        AddBox(tmpBox, Point3f(-0.38f, -0.38f, -0.38f), Point3f(0.38f, 0.38f, 0.38f), Point3f(0.0f),
               0.0f, mFloor);
        sc.blasMeshes.push_back(std::move(tmpBox.mesh));

        HostInstanceDesc iNoCam{};
        iNoCam.blasIdx = 0u;
        iNoCam.objToWorld = Mat4f::Translate(Vec3f(-1.4f, 0.85f, 0.0f));
        iNoCam.materialOverride = mRed;
        iNoCam.visibilityMask = static_cast<uint8_t>(kVisAll & ~kVisCamera);
        sc.instances.push_back(iNoCam);

        HostInstanceDesc iNoShad{};
        iNoShad.blasIdx = 0u;
        iNoShad.objToWorld = Mat4f::Translate(Vec3f(0.0f, 0.85f, 0.0f));
        iNoShad.materialOverride = mGreen;
        iNoShad.visibilityMask = static_cast<uint8_t>(kVisAll & ~kVisShadow);
        sc.instances.push_back(iNoShad);

        HostInstanceDesc iCamOnly{};
        iCamOnly.blasIdx = 0u;
        iCamOnly.objToWorld = Mat4f::Translate(Vec3f(1.4f, 0.85f, 0.0f));
        iCamOnly.materialOverride = mBlue;
        iCamOnly.visibilityMask = kVisCamera;
        sc.instances.push_back(iCamOnly);

        CameraParams cam;
        cam.position = Point3f(0.0f, 2.25f, 4.75f);
        cam.lookAt = Point3f(0.0f, 0.75f, -0.5f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 42.0f;

        auto checkSubB = [&](const std::vector<float>& img, const char* tag) -> bool {
            Vec3f dirRed = sampleRegionRgb(img, kW, kH, cam, Point3f(-1.4f, 0.85f, 0.38f), 1);
            Vec3f dirGreen = sampleRegionRgb(img, kW, kH, cam, Point3f(0.0f, 0.85f, 0.38f), 1);
            Vec3f dirBlue = sampleRegionRgb(img, kW, kH, cam, Point3f(1.4f, 0.85f, 0.38f), 1);
            Vec3f mirRed = sampleRegionRgb(img, kW, kH, cam, Point3f(-1.4f, 0.85f, -3.2f), 1);
            Vec3f mirGreen = sampleRegionRgb(img, kW, kH, cam, Point3f(0.0f, 0.85f, -3.2f), 1);
            Vec3f mirBlue = sampleRegionRgb(img, kW, kH, cam, Point3f(1.4f, 0.85f, -3.2f), 1);
            Vec3f flRed = sampleRegionRgb(img, kW, kH, cam, Point3f(-1.4f, 0.0f, 0.0f), 1);
            Vec3f flGreen = sampleRegionRgb(img, kW, kH, cam, Point3f(0.0f, 0.0f, 0.0f), 1);
            Vec3f flBlue = sampleRegionRgb(img, kW, kH, cam, Point3f(1.4f, 0.0f, 0.0f), 1);

            if (dirRed.x > 1.8f * dirRed.y) {
                std::fprintf(stderr,
                             "FAIL Subtest B (%s): ~kVisCamera cube was visible to camera "
                             "(%.3f,%.3f,%.3f)\n",
                             tag, dirRed.x, dirRed.y, dirRed.z);
                return false;
            }
            if (!(mirRed.x > 2.5f * mirRed.y && mirRed.x > 2.5f * mirRed.z)) {
                std::fprintf(stderr,
                             "FAIL Subtest B (%s): ~kVisCamera cube missing from mirror "
                             "(%.3f,%.3f,%.3f)\n",
                             tag, mirRed.x, mirRed.y, mirRed.z);
                return false;
            }
            if (!(Luminance(flRed) < 0.35f * Luminance(flGreen))) {
                std::fprintf(stderr,
                             "FAIL Subtest B (%s): shadow mask check failed (flRed=%.3f "
                             "flGreen=%.3f)\n",
                             tag, Luminance(flRed), Luminance(flGreen));
                return false;
            }
            if (!(dirGreen.y > 2.5f * dirGreen.x && mirGreen.y > 2.5f * mirGreen.x)) {
                std::fprintf(stderr,
                             "FAIL Subtest B (%s): ~kVisShadow cube direct/mirror mismatch\n", tag);
                return false;
            }
            if (!(dirBlue.z > 2.5f * dirBlue.x && mirBlue.z < 1.8f * mirBlue.x &&
                  Luminance(flBlue) > 0.65f)) {
                std::fprintf(stderr,
                             "FAIL Subtest B (%s): kVisCamera-only cube failed direct/mirror/shadow"
                             " check (dirB=%.3f,%.3f,%.3f mirB=%.3f,%.3f,%.3f flB=%.3f)\n",
                             tag, dirBlue.x, dirBlue.y, dirBlue.z, mirBlue.x, mirBlue.y, mirBlue.z,
                             Luminance(flBlue));
                return false;
            }
            return true;
        };

        SceneResource cwRes;
        cwRes.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        std::vector<float> cwImg = renderScene(cwRes, cam, kW, kH, kSpp, 4);
        TEST_ASSERT(!cwImg.empty() && checkSubB(cwImg, "CWBVH8"),
                    "Subtest B CWBVH8 visibility mask check failed");

#if !defined(PBRT_HAS_OPTIX)
        TEST_ASSERT(false, "OptiX support is required for Subtest B parity");
#else
        SceneResource oxRes;
        oxRes.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        std::vector<float> oxImg = renderScene(oxRes, cam, kW, kH, kSpp, 4);
        TEST_ASSERT(!oxImg.empty() && checkSubB(oxImg, "OptiX"),
                    "Subtest B OptiX visibility mask check failed");
        subBRmse = computeRmse(cwImg, oxImg);
        subBSsim = computeSsim(cwImg, oxImg);
        TEST_ASSERT(subBRmse < 0.01f && subBSsim > 0.99f,
                    "Subtest B ray visibility masks CWBVH8 vs OptiX parity failed");
#endif
    }

    float subB2Rmse = 0.0f;
    float subB2Ssim = 0.0f;
    {
        TEST_ASSERT(GetExtraVisMask(0u) == 0xFFu && GetExtraVisMask(PackExtraVisMask(0u)) == 0u &&
                        GetExtraVisMask(PackCurveFlags(CurveBasis::kBezier, CurveType::kCylinder,
                                                       false, false, 0u)) == 0u,
                    "Explicit 0x00u extra-primitive visibility mask check failed");

        constexpr uint32_t kW = 64u;
        constexpr uint32_t kH = 64u;
        constexpr uint32_t kSpp = 16u;

        SceneData sc;
        uint32_t mFloor = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.85f, 0.85f, 0.85f)));
        uint32_t mMirror = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMirrorMaterial(Vec3f(0.98f, 0.98f, 0.98f)));
        uint32_t mRed = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.92f, 0.12f, 0.10f)));
        uint32_t mGreen = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.10f, 0.88f, 0.14f)));
        uint32_t mBlue = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.12f, 0.24f, 0.94f)));

        AddQuad(sc, Point3f(-4.5f, 0.0f, 4.5f), Point3f(4.5f, 0.0f, 4.5f),
                Point3f(4.5f, 0.0f, -4.5f), Point3f(-4.5f, 0.0f, -4.5f), mFloor);
        AddQuad(sc, Point3f(-4.5f, 0.0f, -1.6f), Point3f(4.5f, 0.0f, -1.6f),
                Point3f(4.5f, 3.2f, -1.6f), Point3f(-4.5f, 3.2f, -1.6f), mMirror);

        GpuPunctualLight sun{};
        sun.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
        sun.direction = Vec3f(0.0f, -1.0f, 0.0f);
        sun.colorIntensity = Vec3f(3.0f, 3.0f, 3.0f);
        sc.punctualLights.push_back(sun);
        sc.enableSky = true;
        sc.skyIntensity = 0.15f;

        GpuSpherePrim spNoCam{};
        spNoCam.center = Point3f(-1.2f, 0.85f, 0.0f);
        spNoCam.radius = 0.42f;
        spNoCam.matId = mRed;
        spNoCam.flags = PackExtraVisMask(kVisAll & ~kVisCamera);
        sc.spherePrims.push_back(spNoCam);

        GpuSpherePrim spHidden{};
        spHidden.center = Point3f(0.0f, 1.3f, 2.2f);
        spHidden.radius = 0.65f;
        spHidden.matId = mRed;
        spHidden.flags = PackExtraVisMask(0u);
        sc.spherePrims.push_back(spHidden);

        GpuAnalyticPrim cylNoShad{};
        cylNoShad.type = static_cast<uint32_t>(AnalyticPrimType::kCylinder);
        cylNoShad.matId = mGreen;
        cylNoShad.flags = PackExtraVisMask(kVisAll & ~kVisShadow);
        cylNoShad.objectId = 42u;
        cylNoShad.p0 = 0.36f;
        cylNoShad.p1 = -0.38f;
        cylNoShad.p2 = 0.38f;
        cylNoShad.p3 = 2.0f * kPi;
        cylNoShad.transformIdx = static_cast<uint32_t>(sc.extraPrimTransforms.size());
        cylNoShad.motionIdx = 0xFFFFFFFFu;
        {
            Mat4f o2w = Mat4f::Translate(Vec3f(0.0f, 0.85f, 0.0f)) *
                        Mat4f::Rotate(90.0f, Vec3f(1.0f, 0.0f, 0.0f));
            Mat4f w2o = o2w.Inverse();
            GpuExtraPrimTransform xf{};
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 4; ++c) {
                    xf.objToWorld[r * 4 + c] = o2w(r, c);
                    xf.worldToObj[r * 4 + c] = w2o(r, c);
                }
            }
            sc.extraPrimTransforms.push_back(xf);
        }
        sc.analyticPrims.push_back(cylNoShad);

        GpuCurve cvNoCam{};
        cvNoCam.p0 = Point3f(1.2f, 0.45f, 0.0f);
        cvNoCam.p1 = Point3f(1.2f, 0.72f, 0.0f);
        cvNoCam.p2 = Point3f(1.2f, 0.98f, 0.0f);
        cvNoCam.p3 = Point3f(1.2f, 1.25f, 0.0f);
        cvNoCam.w0 = 0.65f;
        cvNoCam.w1 = 0.65f;
        cvNoCam.matId = mBlue;
        cvNoCam.flags = PackCurveFlags(CurveBasis::kBezier, CurveType::kCylinder, false, false,
                                       kVisAll & ~kVisCamera);
        sc.curves.push_back(cvNoCam);

        CameraParams cam;
        cam.position = Point3f(0.0f, 2.25f, 4.75f);
        cam.lookAt = Point3f(0.0f, 0.75f, -0.5f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 42.0f;

        auto checkSubB2 = [&](const std::vector<float>& img, const char* tag) -> bool {
            Vec3f dirSp = sampleRegionRgb(img, kW, kH, cam, Point3f(-1.2f, 0.85f, 0.42f), 1);
            Vec3f mirSp = sampleRegionRgb(img, kW, kH, cam, Point3f(-1.2f, 0.85f, -3.2f), 1);
            Vec3f flSp = sampleRegionRgb(img, kW, kH, cam, Point3f(-1.2f, 0.0f, 0.0f), 1);

            Vec3f dirCyl = sampleRegionRgb(img, kW, kH, cam, Point3f(0.0f, 0.85f, 0.36f), 1);
            Vec3f mirCyl = sampleRegionRgb(img, kW, kH, cam, Point3f(0.0f, 0.85f, -3.2f), 1);
            Vec3f flCyl = sampleRegionRgb(img, kW, kH, cam, Point3f(0.0f, 0.0f, 0.0f), 1);

            Vec3f dirCv = sampleRegionRgb(img, kW, kH, cam, Point3f(1.2f, 0.85f, 0.32f), 1);
            Vec3f mirCv = sampleRegionRgb(img, kW, kH, cam, Point3f(1.2f, 0.85f, -3.2f), 1);
            Vec3f flCv = sampleRegionRgb(img, kW, kH, cam, Point3f(1.2f, 0.0f, 0.0f), 1);

            if (dirSp.x > 1.8f * dirSp.y || !(mirSp.x > 2.2f * mirSp.y)) {
                std::fprintf(stderr,
                             "FAIL Subtest B2 (%s): ~kVisCamera sphere check failed "
                             "(dir=%.3f,%.3f,%.3f mir=%.3f,%.3f,%.3f)\n",
                             tag, dirSp.x, dirSp.y, dirSp.z, mirSp.x, mirSp.y, mirSp.z);
                return false;
            }
            if (!(dirCyl.y > 2.2f * dirCyl.x && mirCyl.y > 2.2f * mirCyl.x &&
                  Luminance(flSp) < 0.35f * Luminance(flCyl) &&
                  Luminance(flCv) < 0.45f * Luminance(flCyl))) {
                std::fprintf(stderr,
                             "FAIL Subtest B2 (%s): ~kVisShadow analytic / shadow check failed "
                             "(dirCyl=%.3f,%.3f flSp=%.3f flCyl=%.3f flCv=%.3f)\n",
                             tag, dirCyl.x, dirCyl.y, Luminance(flSp), Luminance(flCyl),
                             Luminance(flCv));
                return false;
            }
            if (dirCv.z > 1.8f * dirCv.x || !(mirCv.z > 2.2f * mirCv.x)) {
                std::fprintf(stderr,
                             "FAIL Subtest B2 (%s): ~kVisCamera curve check failed "
                             "(dir=%.3f,%.3f,%.3f mir=%.3f,%.3f,%.3f)\n",
                             tag, dirCv.x, dirCv.y, dirCv.z, mirCv.x, mirCv.y, mirCv.z);
                return false;
            }
            return true;
        };

        SceneResource cwRes;
        cwRes.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        std::vector<float> cwImg = renderScene(cwRes, cam, kW, kH, kSpp, 4);
        TEST_ASSERT(!cwImg.empty() && checkSubB2(cwImg, "CWBVH8"),
                    "Subtest B2 CWBVH8 extra-prim visibility mask check failed");

#if !defined(PBRT_HAS_OPTIX)
        TEST_ASSERT(false, "OptiX support is required for Subtest B2 parity");
#else
        SceneResource oxRes;
        oxRes.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        std::vector<float> oxImg = renderScene(oxRes, cam, kW, kH, kSpp, 4);
        TEST_ASSERT(!oxImg.empty() && checkSubB2(oxImg, "OptiX"),
                    "Subtest B2 OptiX extra-prim visibility mask check failed");
        subB2Rmse = computeRmse(cwImg, oxImg);
        subB2Ssim = computeSsim(cwImg, oxImg);
        TEST_ASSERT(subB2Rmse < 0.005f && subB2Ssim > 0.999f,
                    "Subtest B2 extra-prim visibility masks CWBVH8 vs OptiX parity failed");
#endif
    }

    float refitCwRmse = 0.0f;
    float refitCwSsim = 0.0f;
    float refitOxRmse = 0.0f;
    float refitOxSsim = 0.0f;
    {
        constexpr uint32_t kW = 64u;
        constexpr uint32_t kH = 64u;
        constexpr uint32_t kSpp = 16u;

        auto makeDeformScene = [](bool deformed) -> SceneData {
            SceneData sc;
            uint32_t mFloor = static_cast<uint32_t>(sc.materials.size());
            sc.materials.push_back(MakeMatteMaterial(Vec3f(0.55f, 0.55f, 0.52f)));
            uint32_t mA = static_cast<uint32_t>(sc.materials.size());
            sc.materials.push_back(MakeMatteMaterial(Vec3f(0.82f, 0.24f, 0.18f)));
            uint32_t mB = static_cast<uint32_t>(sc.materials.size());
            sc.materials.push_back(MakeMatteMaterial(Vec3f(0.20f, 0.72f, 0.34f)));
            uint32_t mC = static_cast<uint32_t>(sc.materials.size());
            sc.materials.push_back(MakeMatteMaterial(Vec3f(0.20f, 0.38f, 0.85f)));

            AddQuad(sc, Point3f(-4.0f, 0.0f, 4.0f), Point3f(4.0f, 0.0f, 4.0f),
                    Point3f(4.0f, 0.0f, -4.0f), Point3f(-4.0f, 0.0f, -4.0f), mFloor);
            AddSphere(sc, Point3f(-1.0f, 0.55f, 0.0f), 0.45f, mA, 24, 12);
            AddSphere(sc, Point3f(0.0f, 0.55f, -0.3f), 0.45f, mB, 24, 12);
            AddSphere(sc, Point3f(1.0f, 0.55f, 0.1f), 0.45f, mC, 24, 12);

            if (deformed) {
                for (size_t i = 2u; i < sc.mesh.geom.size(); ++i) {
                    auto deformPt = [](Point3f p) -> Point3f {
                        float dy = 0.25f + 0.12f * std::sin(p.x * 3.0f);
                        return Point3f(p.x * 0.85f + 0.35f, p.y * 1.20f + dy, p.z - 0.30f);
                    };
                    TriGeom& tg = sc.mesh.geom[i];
                    tg.v0 = deformPt(tg.v0);
                    tg.v1 = deformPt(tg.v1);
                    tg.v2 = deformPt(tg.v2);
                    Vec3f crossN = Cross(tg.v1 - tg.v0, tg.v2 - tg.v0);
                    float nLen = Length(crossN);
                    if (nLen > 1e-8f) {
                        sc.mesh.shading[i].geomNormal = crossN / nLen;
                    }
                }
            }
            GpuPunctualLight sun{};
            sun.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
            sun.direction = Normalize(Vec3f(-0.3f, -1.0f, -0.4f));
            sun.colorIntensity = Vec3f(2.4f, 2.3f, 2.1f);
            sc.punctualLights.push_back(sun);
            sc.enableSky = true;
            sc.skyIntensity = 0.45f;
            return sc;
        };

        SceneData scInit = makeDeformScene(false);
        SceneData scDef = makeDeformScene(true);

        CameraParams cam;
        cam.position = Point3f(0.0f, 1.45f, 3.85f);
        cam.lookAt = Point3f(0.15f, 0.75f, -0.20f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 42.0f;

        SceneResource cwRefit;
        cwRefit.Build(scInit, 0u, "", RayTraceBackend::kCWBVH8);
        cwRefit.RefitFlatMeshGPU(scDef);
        {
            std::string staleCachePath =
                std::string(PBRT_SOURCE_DIR) + "/build/test_r5_stale_refit.bvhcache";
            TempFileGuard staleGuard(staleCachePath);
            TEST_ASSERT(
                !SaveBVHCache(staleCachePath, 0x1234ull, cwRefit.Accel(), cwRefit.LightBVH()) &&
                    !std::filesystem::exists(staleCachePath),
                "SaveBVHCache must refuse to serialize stale CWBVH8 host mirrors");
        }
        TEST_ASSERT(cwRefit.AccelMut().RefitFlatDevice(),
                    "CWBVHBackend::RefitFlatDevice must return true on valid flat BVH");

        SceneResource cwFresh;
        cwFresh.Build(scDef, 0u, "", RayTraceBackend::kCWBVH8);

        std::vector<float> imgRefit = renderScene(cwRefit, cam, kW, kH, kSpp, 3);
        std::vector<float> imgFresh = renderScene(cwFresh, cam, kW, kH, kSpp, 3);
        TEST_ASSERT(!imgRefit.empty() && !imgFresh.empty(), "Subtest C render failed");
        refitCwRmse = computeRmse(imgRefit, imgFresh);
        refitCwSsim = computeSsim(imgRefit, imgFresh);
        TEST_ASSERT(refitCwRmse < 0.005f && refitCwSsim > 0.999f,
                    "GPU CWBVH8 refit disagreed with fresh CPU Embree CWBVH8");

#if !defined(PBRT_HAS_OPTIX)
        TEST_ASSERT(false, "OptiX support is required for Subtest C parity");
#else
        SceneResource oxFresh;
        oxFresh.Build(scDef, 0u, "", RayTraceBackend::kOptiX);
        std::vector<float> imgOx = renderScene(oxFresh, cam, kW, kH, kSpp, 3);
        TEST_ASSERT(!imgOx.empty(), "Subtest C OptiX render failed");
        refitOxRmse = computeRmse(imgRefit, imgOx);
        refitOxSsim = computeSsim(imgRefit, imgOx);
        TEST_ASSERT(refitOxRmse < 0.005f && refitOxSsim > 0.999f,
                    "GPU CWBVH8 refit disagreed with OptiX");
#endif
    }

    float lbvhCwRmse = 0.0f;
    float lbvhCwSsim = 0.0f;
    float lbvhOxRmse = 0.0f;
    float lbvhOxSsim = 0.0f;
    uint32_t lbvhTriCount = 0u;
    uint32_t lbvhNodeCount = 0u;
    {
        constexpr uint32_t kW = 64u;
        constexpr uint32_t kH = 64u;
        constexpr uint32_t kSpp = 16u;

        SceneData sc;
        uint32_t mFloor = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.55f, 0.55f, 0.52f)));
        uint32_t mRed = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.84f, 0.22f, 0.16f)));
        uint32_t mGreen = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.18f, 0.74f, 0.30f)));
        uint32_t mBlue = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.20f, 0.38f, 0.86f)));
        uint32_t mGold = static_cast<uint32_t>(sc.materials.size());
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.88f, 0.70f, 0.18f)));

        AddQuad(sc, Point3f(-5.0f, 0.0f, 5.0f), Point3f(5.0f, 0.0f, 5.0f),
                Point3f(5.0f, 0.0f, -5.0f), Point3f(-5.0f, 0.0f, -5.0f), mFloor);
        AddSphere(sc, Point3f(-1.2f, 0.55f, 0.2f), 0.48f, mRed, 32, 18);
        AddSphere(sc, Point3f(-0.35f, 0.55f, -0.35f), 0.48f, mGreen, 32, 18);
        AddSphere(sc, Point3f(0.50f, 0.55f, 0.15f), 0.48f, mBlue, 32, 18);
        AddSphere(sc, Point3f(1.30f, 0.55f, -0.25f), 0.48f, mGold, 32, 18);
        TEST_ASSERT(sc.mesh.geom.size() >= 2000u,
                    "Subtest D requires >= 2,000 triangles for GPU LBVH builder");

        GpuPunctualLight sun{};
        sun.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
        sun.direction = Normalize(Vec3f(0.25f, -1.0f, -0.35f));
        sun.colorIntensity = Vec3f(2.5f, 2.4f, 2.2f);
        sc.punctualLights.push_back(sun);
        sc.enableSky = true;
        sc.skyIntensity = 0.45f;

        CameraParams cam;
        cam.position = Point3f(0.0f, 1.55f, 4.10f);
        cam.lookAt = Point3f(0.05f, 0.50f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 42.0f;

        SceneResource cwEmbree;
        cwEmbree.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);

        SceneResource cwLbvh;
        cwLbvh.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        cwLbvh.BuildFlatLBVHGPU(sc);
        lbvhTriCount = cwLbvh.GetBVHStats().triCount;
        lbvhNodeCount = cwLbvh.GetBVHStats().nodeCount;
        TEST_ASSERT(lbvhTriCount == static_cast<uint32_t>(sc.mesh.geom.size()) &&
                        lbvhNodeCount > 0u && cwLbvh.GetBVHStats().maxDepth > 0u,
                    "GPU LBVH/PLOC CWBVH8 build stats invalid");

        std::string lbvhCachePath =
            std::string(PBRT_SOURCE_DIR) + "/build/test_r5_lbvh_guard.bvhcache";
        TempFileGuard lbvhCacheGuard(lbvhCachePath);
        SceneAccelBuildInputs lbvhFpIn{};
        lbvhFpIn.accel.staticMesh = &sc.mesh;
        lbvhFpIn.accel.blasMeshes = &sc.blasMeshes;
        lbvhFpIn.accel.instances = &sc.instances;
        lbvhFpIn.areaLights = &sc.areaLights;
        lbvhFpIn.punctualLights = &sc.punctualLights;
        const uint64_t lbvhFp = ComputeSceneAccelFingerprint(lbvhFpIn);
        TEST_ASSERT(!SaveBVHCache(lbvhCachePath, lbvhFp, cwLbvh.Accel(), cwLbvh.LightBVH()) &&
                        !std::filesystem::exists(lbvhCachePath),
                    "SaveBVHCache must refuse to serialize device-only LBVH state");

        std::vector<float> imgEmbree = renderScene(cwEmbree, cam, kW, kH, kSpp, 3);
        std::vector<float> imgLbvh = renderScene(cwLbvh, cam, kW, kH, kSpp, 3);
        TEST_ASSERT(!imgEmbree.empty() && !imgLbvh.empty(), "Subtest D render failed");
        lbvhCwRmse = computeRmse(imgLbvh, imgEmbree);
        lbvhCwSsim = computeSsim(imgLbvh, imgEmbree);
        TEST_ASSERT(lbvhCwRmse < 0.005f && lbvhCwSsim > 0.999f,
                    "GPU LBVH/PLOC CWBVH8 disagreed with CPU Embree CWBVH8");

#if !defined(PBRT_HAS_OPTIX)
        TEST_ASSERT(false, "OptiX support is required for Subtest D parity");
#else
        SceneResource oxRef;
        oxRef.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        std::vector<float> imgOx = renderScene(oxRef, cam, kW, kH, kSpp, 3);
        TEST_ASSERT(!imgOx.empty(), "Subtest D OptiX render failed");
        lbvhOxRmse = computeRmse(imgLbvh, imgOx);
        lbvhOxSsim = computeSsim(imgLbvh, imgOx);
        TEST_ASSERT(lbvhOxRmse < 0.005f && lbvhOxSsim > 0.999f,
                    "GPU LBVH/PLOC CWBVH8 disagreed with OptiX");
#endif

        TEST_ASSERT(cwLbvh.AccelMut().SyncHostMirrorsFromDevice(),
                    "SyncHostMirrorsFromDevice failed on GPU LBVH");
        TEST_ASSERT(SaveBVHCache(lbvhCachePath, lbvhFp, cwLbvh.Accel(), cwLbvh.LightBVH()),
                    "SaveBVHCache failed after SyncHostMirrorsFromDevice");
        SceneResource cwReloaded;
        cwReloaded.Build(sc, 0u, lbvhCachePath, RayTraceBackend::kCWBVH8);
        TEST_ASSERT(cwReloaded.LoadedFromCache(),
                    "SceneResource::Build did not hit synced GPU LBVH cache");
        std::vector<float> imgReloaded = renderScene(cwReloaded, cam, kW, kH, kSpp, 3);
        TEST_ASSERT(!imgReloaded.empty() && computeRmse(imgReloaded, imgEmbree) < 0.005f &&
                        computeSsim(imgReloaded, imgEmbree) > 0.999f,
                    "Reloaded GPU LBVH cache render disagreed with Embree CWBVH8");
    }

    std::printf("[PASS] TestP31InstancingMasksOverridesAndGpuBvhOracle "
                "(subA=%.5f/%.5f subB=%.5f/%.5f subB2=%.5f/%.5f refitCw=%.5f/%.5f "
                "refitOx=%.5f/%.5f lbvh[%u tris,%u nodes] Cw=%.5f/%.5f Ox=%.5f/%.5f)\n",
                subARmse, subASsim, subBRmse, subBSsim, subB2Rmse, subB2Ssim, refitCwRmse,
                refitCwSsim, refitOxRmse, refitOxSsim, lbvhTriCount, lbvhNodeCount, lbvhCwRmse,
                lbvhCwSsim, lbvhOxRmse, lbvhOxSsim);
    return true;
}

bool TestP31SubdivDisplaceGpuRenderOracle() {
    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;
    constexpr uint32_t kSpp = 16u;

    auto renderImage = [](const SceneResource& res, const CameraParams& cam,
                          float* outMeanLum) -> std::vector<float> {
        WavefrontIntegrator integ;
        integ.Initialize(kW, kH);
        RenderSettings settings;
        settings.maxDepth = 3;
        settings.sortRays = true;
        integ.RenderSamples(res, cam, settings, kSpp);
        integ.ResolveAOVs();
        std::vector<float> col = integ.Film().linearColor.DownloadVector();
        double lumSum = 0.0;
        const size_t nPx = static_cast<size_t>(kW) * kH;
        for (size_t i = 0u; i < nPx; ++i) {
            Vec3f c(col[i * 3u + 0u], col[i * 3u + 1u], col[i * 3u + 2u]);
            if (!IsFinite(c)) return {};
            lumSum += static_cast<double>(Luminance(c));
        }
        if (outMeanLum != nullptr) {
            *outMeanLum = static_cast<float>(lumSum / static_cast<double>(nPx));
        }
        return col;
    };

    auto computeRmse = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        if (a.size() != b.size() || a.empty()) return 1e9f;
        double sumSq = 0.0;
        for (size_t i = 0u; i < a.size(); ++i) {
            double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            sumSq += d * d;
        }
        return static_cast<float>(std::sqrt(sumSq / static_cast<double>(a.size())));
    };

    auto computeSsim = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        if (a.size() != b.size() || a.empty()) return 0.0f;
        const size_t nPx = a.size() / 3u;
        double ma = 0.0;
        double mb = 0.0;
        for (size_t i = 0u; i < nPx; ++i) {
            double la = 0.2126 * a[i * 3u] + 0.7152 * a[i * 3u + 1u] + 0.0722 * a[i * 3u + 2u];
            double lb = 0.2126 * b[i * 3u] + 0.7152 * b[i * 3u + 1u] + 0.0722 * b[i * 3u + 2u];
            ma += la;
            mb += lb;
        }
        ma /= static_cast<double>(nPx);
        mb /= static_cast<double>(nPx);
        double va = 0.0;
        double vb = 0.0;
        double cov = 0.0;
        for (size_t i = 0u; i < nPx; ++i) {
            double la = 0.2126 * a[i * 3u] + 0.7152 * a[i * 3u + 1u] + 0.0722 * a[i * 3u + 2u] - ma;
            double lb = 0.2126 * b[i * 3u] + 0.7152 * b[i * 3u + 1u] + 0.0722 * b[i * 3u + 2u] - mb;
            va += la * la;
            vb += lb * lb;
            cov += la * lb;
        }
        va /= static_cast<double>(nPx);
        vb /= static_cast<double>(nPx);
        cov /= static_cast<double>(nPx);
        constexpr double c1 = 1e-4;
        constexpr double c2 = 9e-4;
        return static_cast<float>(((2.0 * ma * mb + c1) * (2.0 * cov + c2)) /
                                  ((ma * ma + mb * mb + c1) * (va + vb + c2)));
    };

    const std::string tmpExrPath =
        (std::filesystem::temp_directory_path() / "test_p31_gpu_disp.exr").string();
    TempFileGuard exrGuard(tmpExrPath);
    {
        std::vector<float> rgb(8u * 8u * 3u, 0.0f);
        for (uint32_t y = 0u; y < 8u; ++y) {
            for (uint32_t x = 0u; x < 8u; ++x) {
                float u = (static_cast<float>(x) + 0.5f) / 8.0f;
                float v = (static_cast<float>(y) + 0.5f) / 8.0f;
                float h = 0.6f + 1.2f * std::sin(u * 2.0f * kPi) * std::cos(v * 2.0f * kPi);
                size_t idx = (static_cast<size_t>(y) * 8u + x) * 3u;
                rgb[idx + 0u] = h;
                rgb[idx + 1u] = h;
                rgb[idx + 2u] = h;
            }
        }
        TEST_ASSERT(SaveEXR(tmpExrPath, 8u, 8u, rgb.data()), "SaveEXR failed in GPU subdiv oracle");
    }

    HostTexture exrTex;
    TEST_ASSERT(LoadTextureFromFile(tmpExrPath, false, &exrTex) && exrTex.isHDR,
                "LoadTextureFromFile failed for HDR EXR in GPU subdiv oracle");

    SceneData baseScene;
    baseScene.enableSky = false;
    GpuMaterial mRed = MakeMatteMaterial(Vec3f(0.82f, 0.22f, 0.18f));
    GpuMaterial mBlue = MakePrincipledMaterial(Vec3f(0.20f, 0.35f, 0.85f), 0.1f, 0.35f);
    GpuMaterial mLight = MakeMatteMaterial(Vec3f(0.0f));
    mLight.flags |= kMatFlagHasExt;
    GpuMaterialExt extDef{};
    InitDefaultMaterialExt(&extDef);
    GpuMaterialExt extLight = extDef;
    extLight.emissionColor = Vec3f(14.0f, 13.0f, 11.0f);
    extLight.emissionScale = 1.0f;

    baseScene.materials = {mRed, mBlue, mLight};
    baseScene.materialExt = {extDef, extDef, extLight};

    AddTriangle(baseScene, {-1.2f, -1.0f, 0.0f}, {0.0f, -1.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f},
                {0.5f, 0.0f}, {0.5f, 1.0f}, 0u);
    AddTriangle(baseScene, {-1.2f, -1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {-1.2f, 1.0f, 0.0f},
                {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f},
                {0.5f, 1.0f}, {0.0f, 1.0f}, 0u);
    AddTriangle(baseScene, {0.0f, -1.0f, 0.0f}, {1.2f, -1.0f, 0.0f}, {1.2f, 1.0f, 0.0f},
                {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {0.5f, 0.0f},
                {1.0f, 0.0f}, {1.0f, 1.0f}, 1u);
    AddTriangle(baseScene, {0.0f, -1.0f, 0.0f}, {1.2f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {0.5f, 0.0f},
                {1.0f, 1.0f}, {0.5f, 1.0f}, 1u);

    AddQuad(baseScene, {-1.0f, 2.2f, 0.8f}, {1.0f, 2.2f, 0.8f}, {1.0f, 2.2f, 2.2f},
            {-1.0f, 2.2f, 2.2f}, 2u);
    RefreshSceneAreaLights(&baseScene);
    TEST_ASSERT(baseScene.areaLights.size() == 2u, "Expected 2 base emissive triangles");

    CameraParams cam;
    cam.position = Point3f(0.0f, 0.2f, 3.2f);
    cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 45.0f;

    SceneResource baseRes;
    baseRes.Build(baseScene, 0u, "", RayTraceBackend::kCWBVH8);
    float baseLum = 0.0f;
    std::vector<float> imgBase = renderImage(baseRes, cam, &baseLum);
    TEST_ASSERT(!imgBase.empty() && baseLum > 0.05f, "Base render failed or dark");

    SceneData subScene = baseScene;
    SubdivOptions sOpts;
    sOpts.scheme = SubdivScheme::kCatmullClark;
    sOpts.levels = 2u;
    sOpts.boundaryRule = SubdivBoundaryRule::kEdgeAndCorner;
    subScene.mesh = SubdivideMesh(subScene.mesh, sOpts);

    DisplacementOptions dOpts;
    dOpts.scale = 0.45f;
    dOpts.midlevel = 0.0f;
    dOpts.isVector = false;
    dOpts.recomputeNormals = true;
    DisplaceMesh(&subScene.mesh, exrTex, dOpts);
    RefreshSceneAreaLights(&subScene);

    TEST_ASSERT(subScene.areaLights.size() > 8u,
                "Emissive quad did not re-expand into subdivided area lights");
    for (size_t i = 0u; i < subScene.mesh.shading.size(); ++i) {
        const TriShading& ts = subScene.mesh.shading[i];
        if (ts.matId == 2u) {
            TEST_ASSERT(ts.lightId >= 0 &&
                            static_cast<size_t>(ts.lightId) < subScene.areaLights.size(),
                        "Emissive subdivided triangle missing valid refreshed lightId");
        }
    }

    SceneResource cwRes;
    cwRes.Build(subScene, 0u, "", RayTraceBackend::kCWBVH8);
    float subCwLum = 0.0f;
    std::vector<float> imgCw = renderImage(cwRes, cam, &subCwLum);
    TEST_ASSERT(!imgCw.empty(), "CWBVH8 subdivided/displaced render produced NaNs or failed");
    TEST_ASSERT(subCwLum > 0.05f,
                "Subdivided/displaced scene with refreshed area lights unexpectedly dark");

    const float baseVsSubSsim = computeSsim(imgCw, imgBase);
    TEST_ASSERT(baseVsSubSsim < 0.95f,
                "Subdivided + HDR-EXR displaced mesh did not visibly differ from base mesh");

    float parityRmse = 0.0f;
    float paritySsim = 1.0f;
#if !defined(PBRT_HAS_OPTIX)
    TEST_ASSERT(false, "OptiX support is required for TestP31SubdivDisplaceGpuRenderOracle");
#else
    SceneResource oxRes;
    oxRes.Build(subScene, 0u, "", RayTraceBackend::kOptiX);
    float subOxLum = 0.0f;
    std::vector<float> imgOx = renderImage(oxRes, cam, &subOxLum);
    TEST_ASSERT(!imgOx.empty(), "OptiX subdivided/displaced render produced NaNs or failed");
    parityRmse = computeRmse(imgCw, imgOx);
    paritySsim = computeSsim(imgCw, imgOx);
    TEST_ASSERT(parityRmse < 0.01f && paritySsim > 0.99f,
                "CWBVH8 vs OptiX parity failed on subdivided/displaced scene");
#endif

    std::printf("[PASS] TestP31SubdivDisplaceGpuRenderOracle "
                "(tris=%zu lights=%zu baseLum=%.3f subLum=%.3f baseVsSubSsim=%.4f "
                "cwVsOxRmse=%.5f cwVsOxSsim=%.5f)\n",
                subScene.mesh.geom.size(), subScene.areaLights.size(), baseLum, subCwLum,
                baseVsSubSsim, parityRmse, paritySsim);
    return true;
}

bool TestP31GpuSkinningAndAnimatedLightsOracle() {
    constexpr uint32_t kW = 96u;
    constexpr uint32_t kH = 96u;
    constexpr uint32_t kSpp = 16u;

    auto renderImage = [](const SceneResource& res, const CameraParams& cam, Vec3f* outMeanRgb) {
        WavefrontIntegrator integrator;
        integrator.Initialize(kW, kH);
        RenderSettings settings;
        settings.maxDepth = 3;
        settings.rrStartDepth = 3;
        settings.enableRestirDI = false;
        settings.sortRays = true;
        settings.targetSpp = kSpp;
        settings.samplerType = SamplerType::kZSobol;

        integrator.RenderSamples(res, cam, settings, kSpp);
        integrator.ResolveAOVs();
        std::vector<float> img = integrator.Film().linearColor.DownloadVector();
        double sumR = 0.0;
        double sumG = 0.0;
        double sumB = 0.0;
        for (size_t i = 0u; i + 2u < img.size(); i += 3u) {
            if (!std::isfinite(img[i]) || !std::isfinite(img[i + 1u]) ||
                !std::isfinite(img[i + 2u])) {
                return std::vector<float>{};
            }
            sumR += img[i];
            sumG += img[i + 1u];
            sumB += img[i + 2u];
        }
        if (outMeanRgb != nullptr) {
            const double px = static_cast<double>(kW * kH);
            *outMeanRgb = Vec3f(static_cast<float>(sumR / px), static_cast<float>(sumG / px),
                                static_cast<float>(sumB / px));
        }
        return img;
    };

    auto computeRmse = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        if (a.size() != b.size() || a.empty()) return 1e9f;
        double sumSq = 0.0;
        for (size_t i = 0u; i < a.size(); ++i) {
            double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            sumSq += d * d;
        }
        return static_cast<float>(std::sqrt(sumSq / static_cast<double>(a.size())));
    };

    auto computeSsim = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        if (a.size() != b.size() || a.empty()) return 0.0f;
        const size_t n = a.size() / 3u;
        double ma = 0.0;
        double mb = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            double la = 0.2126 * a[i * 3u] + 0.7152 * a[i * 3u + 1u] + 0.0722 * a[i * 3u + 2u];
            double lb = 0.2126 * b[i * 3u] + 0.7152 * b[i * 3u + 1u] + 0.0722 * b[i * 3u + 2u];
            ma += la;
            mb += lb;
        }
        ma /= static_cast<double>(n);
        mb /= static_cast<double>(n);
        double va = 0.0;
        double vb = 0.0;
        double cov = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            double la =
                (0.2126 * a[i * 3u] + 0.7152 * a[i * 3u + 1u] + 0.0722 * a[i * 3u + 2u]) - ma;
            double lb =
                (0.2126 * b[i * 3u] + 0.7152 * b[i * 3u + 1u] + 0.0722 * b[i * 3u + 2u]) - mb;
            va += la * la;
            vb += lb * lb;
            cov += la * lb;
        }
        va /= static_cast<double>(n);
        vb /= static_cast<double>(n);
        cov /= static_cast<double>(n);
        constexpr double c1 = 0.0001;
        constexpr double c2 = 0.0009;
        return static_cast<float>(((2.0 * ma * mb + c1) * (2.0 * cov + c2)) /
                                  ((ma * ma + mb * mb + c1) * (va + vb + c2)));
    };

    auto buildTwistCylinderScene = []() -> SceneData {
        SceneData sd;
        sd.materials.push_back(MakeMatteMaterial(Vec3f(0.75f, 0.62f, 0.48f)));
        sd.materials.push_back(MakeMatteMaterial(Vec3f(0.35f, 0.38f, 0.42f)));

        AddQuad(sd, Point3f(-3.0f, -0.9f, -3.0f), Point3f(3.0f, -0.9f, -3.0f),
                Point3f(3.0f, -0.9f, 3.0f), Point3f(-3.0f, -0.9f, 3.0f), 1u);

        const uint32_t segU = 16u;
        const uint32_t segV = 8u;
        const float radius = 0.55f;
        const float halfH = 0.80f;

        DeformableMeshBinding dm{};
        dm.nodeIdx = 0;
        dm.triStart = static_cast<uint32_t>(sd.mesh.geom.size());

        MorphTargetData bulge{};
        for (uint32_t iv = 0u; iv <= segV; ++iv) {
            const float vFrac = static_cast<float>(iv) / static_cast<float>(segV);
            const float y = -halfH + 2.0f * halfH * vFrac;
            const float midBell = std::sin(vFrac * kPi);
            for (uint32_t iu = 0u; iu <= segU; ++iu) {
                const float uFrac = static_cast<float>(iu) / static_cast<float>(segU);
                const float ang = uFrac * 2.0f * kPi;
                const float ca = std::cos(ang);
                const float sa = std::sin(ang);

                DeformableVertex dv{};
                dv.basePos = Point3f(radius * ca, y, radius * sa);
                dv.baseNormal = Normal3f(ca, 0.0f, sa);
                dv.baseTangent = Vec4f(-sa, 0.0f, ca, 1.0f);
                dv.joints[0] = 0u;
                dv.joints[1] = 1u;
                dv.weights[0] = 1.0f - vFrac;
                dv.weights[1] = vFrac;
                dm.restVerts.push_back(dv);

                bulge.posDeltas.push_back(Vec3f(0.12f * midBell * ca, 0.0f, 0.12f * midBell * sa));
                bulge.normalDeltas.push_back(Vec3f(0.0f, 0.15f * std::cos(vFrac * kPi), 0.0f));
                bulge.tangentDeltas.push_back(Vec3f(0.0f, 0.0f, 0.0f));
            }
        }
        dm.morphTargets.push_back(std::move(bulge));

        const uint32_t strideU = segU + 1u;
        auto pushTriWithExtra = [&](uint32_t i0, uint32_t i1, uint32_t i2) {
            const DeformableVertex& a = dm.restVerts[i0];
            const DeformableVertex& b = dm.restVerts[i1];
            const DeformableVertex& c = dm.restVerts[i2];
            AddTriangle(sd, a.basePos, b.basePos, c.basePos, a.baseNormal, b.baseNormal,
                        c.baseNormal, 0u);
            dm.triVertIndices.push_back(i0);
            dm.triVertIndices.push_back(i1);
            dm.triVertIndices.push_back(i2);
            ++dm.triCount;
        };

        for (uint32_t iv = 0u; iv < segV; ++iv) {
            for (uint32_t iu = 0u; iu < segU; ++iu) {
                uint32_t i00 = iv * strideU + iu;
                uint32_t i10 = iv * strideU + (iu + 1u);
                uint32_t i01 = (iv + 1u) * strideU + iu;
                uint32_t i11 = (iv + 1u) * strideU + (iu + 1u);
                pushTriWithExtra(i00, i01, i10);
                pushTriWithExtra(i10, i01, i11);
            }
        }

        sd.mesh.vertexExtra.resize(sd.mesh.geom.size());
        for (TriVertexExtra& ve : sd.mesh.vertexExtra) {
            ve.tangent0 = Vec4f(1.0f, 0.0f, 0.0f, 1.0f);
            ve.tangent1 = Vec4f(1.0f, 0.0f, 0.0f, 1.0f);
            ve.tangent2 = Vec4f(1.0f, 0.0f, 0.0f, 1.0f);
            ve.vcol0 = ve.vcol1 = ve.vcol2 = 0xFFFFFFFFu;
            ve.extraFlags = kTriExtraTangents;
        }

        AnimNode meshNode{};
        meshNode.skinIdx = 0;
        meshNode.baseMorphWeights = {0.0f};
        AnimNode j0{};
        AnimNode j1{};
        sd.animation.nodes = {meshNode, j0, j1};
        sd.animation.skins.push_back(AnimSkin{{1, 2}, {Mat4f::Identity(), Mat4f::Identity()}});
        sd.animation.deformBindings.push_back(std::move(dm));
        sd.animation.wrapMode = AnimWrapMode::kClamp;

        AnimClip clip;
        clip.name = "Twist180";
        clip.duration = 1.0f;
        AnimSampler rotSmp{{0.0f, 0.5f, 1.0f},
                           {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, std::sin(0.25f * kPi), 0.0f,
                            std::cos(0.25f * kPi), 0.0f, 1.0f, 0.0f, 0.0f},
                           4u,
                           AnimInterpType::kLinear};
        AnimSampler morphSmp{{0.0f, 1.0f}, {0.0f, 0.5f}, 1u, AnimInterpType::kLinear};
        clip.samplers = {rotSmp, morphSmp};
        clip.channels = {
            AnimChannel{2, AnimPathType::kRotation, 0u},
            AnimChannel{0, AnimPathType::kWeights, 1u},
        };
        sd.animation.clips.push_back(std::move(clip));

        GpuPunctualLight keyLight{};
        keyLight.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        keyLight.position = Point3f(2.0f, 2.5f, 3.0f);
        keyLight.colorIntensity = Vec3f(24.0f, 22.0f, 20.0f);
        sd.punctualLights.push_back(keyLight);

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.2f, 2.8f);
        cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 42.0f;
        sd.ActiveCamera() = cam;
        return sd;
    };

    SceneData baseCyl = buildTwistCylinderScene();
    const CameraParams cylCam = baseCyl.ActiveCamera();

    SceneResource cwRes;
    cwRes.Build(baseCyl, 0u, "", RayTraceBackend::kCWBVH8);

#if !defined(PBRT_HAS_OPTIX)
    TEST_ASSERT(false, "OptiX support is required for TestP31GpuSkinningAndAnimatedLightsOracle");
#endif
    SceneResource oxRes;
    oxRes.Build(baseCyl, 0u, "", RayTraceBackend::kOptiX);

    SceneData lbsCwScene = baseCyl;
    lbsCwScene.animation.skinningMode = SkinningMode::kLinearBlend;
    cwRes.SkinAndRefitMeshGPU(lbsCwScene, 1.0f);
    std::vector<float> imgCwLbs = renderImage(cwRes, cylCam, nullptr);
    TEST_ASSERT(!imgCwLbs.empty(), "CWBVH8 GPU LBS render failed or had NaNs");

    SceneData lbsOxScene = baseCyl;
    lbsOxScene.animation.skinningMode = SkinningMode::kLinearBlend;
    oxRes.SkinAndRefitMeshGPU(lbsOxScene, 1.0f);
    std::vector<float> imgOxLbs = renderImage(oxRes, cylCam, nullptr);
    TEST_ASSERT(!imgOxLbs.empty(), "OptiX GPU LBS render failed or had NaNs");

    SceneData lbsCpuRef = baseCyl;
    lbsCpuRef.animation.skinningMode = SkinningMode::kLinearBlend;
    EvaluateSceneAnimation(&lbsCpuRef, 1.0f);
    SceneResource cwRefLbs;
    cwRefLbs.Build(lbsCpuRef, 0u, "", RayTraceBackend::kCWBVH8);
    std::vector<float> imgCwRefLbs = renderImage(cwRefLbs, cylCam, nullptr);
    SceneResource oxRefLbs;
    oxRefLbs.Build(lbsCpuRef, 0u, "", RayTraceBackend::kOptiX);
    std::vector<float> imgOxRefLbs = renderImage(oxRefLbs, cylCam, nullptr);

    const float lbsCwRmse = computeRmse(imgCwLbs, imgCwRefLbs);
    const float lbsCwSsim = computeSsim(imgCwLbs, imgCwRefLbs);
    const float lbsOxRmse = computeRmse(imgOxLbs, imgOxRefLbs);
    const float lbsOxSsim = computeSsim(imgOxLbs, imgOxRefLbs);
    TEST_ASSERT(lbsCwRmse < 0.002f && lbsCwSsim > 0.999f,
                "CWBVH8 GPU LBS skinning diverged from CPU reference");
    TEST_ASSERT(lbsOxRmse < 0.002f && lbsOxSsim > 0.999f,
                "OptiX GPU LBS skinning diverged from CPU reference");

    SceneData dqsCwScene = baseCyl;
    dqsCwScene.animation.skinningMode = SkinningMode::kDualQuaternion;
    cwRes.SkinAndRefitMeshGPU(dqsCwScene, 1.0f);
    std::vector<float> imgCwDqs = renderImage(cwRes, cylCam, nullptr);
    TEST_ASSERT(!imgCwDqs.empty(), "CWBVH8 GPU DQS render failed or had NaNs");

    SceneData dqsOxScene = baseCyl;
    dqsOxScene.animation.skinningMode = SkinningMode::kDualQuaternion;
    oxRes.SkinAndRefitMeshGPU(dqsOxScene, 1.0f);
    std::vector<float> imgOxDqs = renderImage(oxRes, cylCam, nullptr);
    TEST_ASSERT(!imgOxDqs.empty(), "OptiX GPU DQS render failed or had NaNs");

    SceneData dqsCpuRef = baseCyl;
    dqsCpuRef.animation.skinningMode = SkinningMode::kDualQuaternion;
    EvaluateSceneAnimation(&dqsCpuRef, 1.0f);
    SceneResource cwRefDqs;
    cwRefDqs.Build(dqsCpuRef, 0u, "", RayTraceBackend::kCWBVH8);
    std::vector<float> imgCwRefDqs = renderImage(cwRefDqs, cylCam, nullptr);
    SceneResource oxRefDqs;
    oxRefDqs.Build(dqsCpuRef, 0u, "", RayTraceBackend::kOptiX);
    std::vector<float> imgOxRefDqs = renderImage(oxRefDqs, cylCam, nullptr);

    const float dqsCwRmse = computeRmse(imgCwDqs, imgCwRefDqs);
    const float dqsCwSsim = computeSsim(imgCwDqs, imgCwRefDqs);
    const float dqsOxRmse = computeRmse(imgOxDqs, imgOxRefDqs);
    const float dqsOxSsim = computeSsim(imgOxDqs, imgOxRefDqs);
    TEST_ASSERT(dqsCwRmse < 0.002f && dqsCwSsim > 0.999f,
                "CWBVH8 GPU DQS skinning diverged from CPU reference");
    TEST_ASSERT(dqsOxRmse < 0.002f && dqsOxSsim > 0.999f,
                "OptiX GPU DQS skinning diverged from CPU reference");

    const float lbsVsDqsSsim = computeSsim(imgCwLbs, imgCwDqs);
    TEST_ASSERT(lbsVsDqsSsim < 0.95f,
                "LBS and DQS did not visibly differ on 180-deg twist cylinder");

    SceneData ptrScene;
    ptrScene.materials.push_back(MakeMatteMaterial(Vec3f(0.85f, 0.10f, 0.10f)));
    AddSphere(ptrScene, Point3f(0.0f, 0.0f, 0.0f), 0.75f, 0u, 32, 16);

    GpuPunctualLight ptLight{};
    ptLight.type = static_cast<uint32_t>(PunctualLightType::kPoint);
    ptLight.position = Point3f(0.0f, 1.5f, 2.5f);
    ptLight.colorIntensity = Vec3f(4.0f, 4.0f, 4.0f);
    ptrScene.punctualLights.push_back(ptLight);

    AnimClip ptrClip;
    ptrClip.name = "LightAndMatPtr";
    ptrClip.duration = 0.5f;
    ptrClip.samplers.push_back(AnimSampler{{0.0f, 0.5f}, {4.0f, 16.0f}, 1u});
    ptrClip.samplers.push_back(
        AnimSampler{{0.0f, 0.5f}, {0.85f, 0.10f, 0.10f, 1.0f, 0.10f, 0.15f, 0.85f, 1.0f}, 4u});
    ptrClip.propertyChannels = {
        AnimPropertyChannel{AnimPropertyTarget::kLightIntensity, 0u, 0u},
        AnimPropertyChannel{AnimPropertyTarget::kMaterialBaseColor, 0u, 1u},
    };
    ptrScene.animation.clips.push_back(std::move(ptrClip));
    ptrScene.animation.wrapMode = AnimWrapMode::kClamp;

    CameraParams ptrCam;
    ptrCam.position = Point3f(0.0f, 0.0f, 2.6f);
    ptrCam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    ptrCam.up = Vec3f(0.0f, 1.0f, 0.0f);
    ptrCam.vfovDeg = 42.0f;

    SceneResource ptrCwRes;
    ptrCwRes.Build(ptrScene, 0u, "", RayTraceBackend::kCWBVH8);
    SceneResource ptrOxRes;
    ptrOxRes.Build(ptrScene, 0u, "", RayTraceBackend::kOptiX);

    Vec3f rgbCw0(0.0f);
    std::vector<float> imgPtrCw0 = renderImage(ptrCwRes, ptrCam, &rgbCw0);
    TEST_ASSERT(!imgPtrCw0.empty() && rgbCw0.x > 3.0f * rgbCw0.z,
                "Initial t=0 render should be red-dominated");

    SceneData ptrCwAnim = ptrScene;
    AnimEvalDirtyFlags dCw = ptrCwRes.SkinAndRefitMeshGPU(ptrCwAnim, 0.5f);
    TEST_ASSERT(dCw.lightsDirty && dCw.materialsDirty,
                "SkinAndRefitMeshGPU did not flag lightsDirty & materialsDirty");
    Vec3f rgbCw1(0.0f);
    std::vector<float> imgPtrCw1 = renderImage(ptrCwRes, ptrCam, &rgbCw1);
    TEST_ASSERT(!imgPtrCw1.empty() && rgbCw1.z > 3.0f * rgbCw1.x && rgbCw1.z > 10.0f * rgbCw0.z,
                "Animated light intensity + material color did not update CWBVH8 render");

    SceneData ptrOxAnim = ptrScene;
    AnimEvalDirtyFlags dOx = ptrOxRes.SkinAndRefitMeshGPU(ptrOxAnim, 0.5f);
    TEST_ASSERT(dOx.lightsDirty && dOx.materialsDirty,
                "OptiX SkinAndRefitMeshGPU did not flag lightsDirty & materialsDirty");
    Vec3f rgbOx1(0.0f);
    std::vector<float> imgPtrOx1 = renderImage(ptrOxRes, ptrCam, &rgbOx1);
    TEST_ASSERT(!imgPtrOx1.empty() && rgbOx1.z > 3.0f * rgbOx1.x && rgbOx1.z > 10.0f * rgbCw0.z,
                "Animated light intensity + material color did not update OptiX render");

    const float ptrParityRmse = computeRmse(imgPtrCw1, imgPtrOx1);
    const float ptrParitySsim = computeSsim(imgPtrCw1, imgPtrOx1);
    TEST_ASSERT(ptrParityRmse < 0.01f && ptrParitySsim > 0.99f,
                "Animated light/material CWBVH8 vs OptiX parity failed");

    std::printf("[PASS] TestP31GpuSkinningAndAnimatedLightsOracle "
                "(lbs[cw=%.5f/%.5f ox=%.5f/%.5f] dqs[cw=%.5f/%.5f ox=%.5f/%.5f] "
                "lbsVsDqsSsim=%.4f ptr[rgb0=(%.3f,%.3f,%.3f) rgb1=(%.3f,%.3f,%.3f) "
                "cwVsOx=%.5f/%.5f])\n",
                lbsCwRmse, lbsCwSsim, lbsOxRmse, lbsOxSsim, dqsCwRmse, dqsCwSsim, dqsOxRmse,
                dqsOxSsim, lbsVsDqsSsim, rgbCw0.x, rgbCw0.y, rgbCw0.z, rgbCw1.x, rgbCw1.y, rgbCw1.z,
                ptrParityRmse, ptrParitySsim);
    return true;
}

} // namespace pbrt_tests
