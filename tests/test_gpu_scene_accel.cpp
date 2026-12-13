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

#include <lightusd-next.hh>
#include <writer/usdc-writer.hh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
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
        Normal3f dn = nEnd - nStart;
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
            mot.startSrt = DecomposeAffine3x4ToSRT(mStart.Data(), 0.0f);
            mot.endSrt = DecomposeAffine3x4ToSRT(mEnd.Data(), 1.0f);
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
                        sc.mesh.shading[i].geomNormal = Normal3f(crossN / nLen);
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

namespace {

struct P32RenderOut {
    std::vector<float> color;
    std::vector<float> albedo;
    std::vector<float> normal;
    std::vector<float> roughness;
    std::vector<float> metallic;
    size_t texVramBytes = 0u;
};

float ComputeImageRmse(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 1e9f;
    double sumSq = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sumSq += d * d;
    }
    return static_cast<float>(std::sqrt(sumSq / static_cast<double>(a.size())));
}

float ComputeImageSsim(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.size() < 3u) return 0.0f;
    const size_t nPx = a.size() / 3u;
    double ma = 0.0;
    double mb = 0.0;
    for (size_t i = 0u; i < nPx; ++i) {
        ma += 0.2126 * a[i * 3u] + 0.7152 * a[i * 3u + 1u] + 0.0722 * a[i * 3u + 2u];
        mb += 0.2126 * b[i * 3u] + 0.7152 * b[i * 3u + 1u] + 0.0722 * b[i * 3u + 2u];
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
}

void AddUvQuadZ(SceneData& sd, float x0, float y0, float x1, float y1, float z, float u0, float v0,
                float u1, float v1, uint32_t matId, const Vec3f& emission = Vec3f(0.0f)) {
    const Normal3f n(0.0f, 0.0f, 1.0f);
    AddTriangle(sd, Point3f(x0, y0, z), Point3f(x1, y0, z), Point3f(x1, y1, z), n, n, n,
                Vec2f(u0, v0), Vec2f(u1, v0), Vec2f(u1, v1), matId, emission);
    AddTriangle(sd, Point3f(x0, y0, z), Point3f(x1, y1, z), Point3f(x0, y1, z), n, n, n,
                Vec2f(u0, v0), Vec2f(u1, v1), Vec2f(u0, v1), matId, emission);
}

void RenderP32SceneAovs(const SceneData& sd, const CameraParams& cam, RayTraceBackend backend,
                        uint32_t w, uint32_t h, uint32_t spp, P32RenderOut* out,
                        bool enableSpectral = false, int maxDepth = 2) {
    SceneResource res;
    res.Build(sd, 0u, "", backend);
    out->texVramBytes = res.TextureVramBytes();
    WavefrontIntegrator integ;
    integ.Initialize(w, h);
    RenderSettings settings{};
    settings.maxDepth = maxDepth;
    settings.sortRays = false;
    settings.enableSpectral = enableSpectral;
    integ.RenderSamples(res, cam, settings, spp);
    integ.ResolveAOVs();
    out->color = integ.Film().linearColor.DownloadVector();
    out->albedo = integ.Film().linearAlbedo.DownloadVector();
    out->normal = integ.Film().linearNormal.DownloadVector();
    out->roughness = integ.Film().linearRoughness.DownloadVector();
    out->metallic = integ.Film().linearMetallic.DownloadVector();
}

Vec3f PxVec3At(const std::vector<float>& buf, uint32_t w, uint32_t px, uint32_t py) {
    const size_t i = (static_cast<size_t>(py) * w + px) * 3u;
    return Vec3f(buf[i + 0u], buf[i + 1u], buf[i + 2u]);
}

bool AllFiniteBuffer(const std::vector<float>& buf) {
    for (float v : buf) {
        if (!std::isfinite(v)) return false;
    }
    return true;
}

} // namespace

bool TestP32TextureFilteringToksvigUdimOracle() {
#if !defined(PBRT_HAS_OPTIX)
    TEST_ASSERT(false, "OptiX support is required for TestP32TextureFilteringToksvigUdimOracle");
#else
    TEST_ASSERT(OptixBackend::IsAvailable(),
                "OptiX runtime must be available for TestP32TextureFilteringToksvigUdimOracle");

    auto computeRmse = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        return ComputeImageRmse(a, b);
    };
    auto computeSsim = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        return ComputeImageSsim(a, b);
    };
    auto addUvQuad = [](SceneData& sd, float x0, float y0, float x1, float y1, float z, float u0,
                        float v0, float u1, float v1, uint32_t matId,
                        const Vec3f& emission = Vec3f(0.0f)) {
        AddUvQuadZ(sd, x0, y0, x1, y1, z, u0, v0, u1, v1, matId, emission);
    };
    using RenderOut = P32RenderOut;
    auto renderScene = [](const SceneData& sd, const CameraParams& cam, RayTraceBackend backend,
                          uint32_t w, uint32_t h, uint32_t spp,
                          RenderOut* out) { RenderP32SceneAovs(sd, cam, backend, w, h, spp, out); };
    auto pxVec3 = [](const std::vector<float>& buf, uint32_t w, uint32_t px, uint32_t py) -> Vec3f {
        return PxVec3At(buf, w, px, py);
    };

    CameraParams camFront;
    camFront.position = Point3f(0.0f, 0.0f, 4.0f);
    camFront.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    camFront.up = Vec3f(0.0f, 1.0f, 0.0f);
    camFront.vfovDeg = 45.0f;

    {
        auto makeWrapTex = [](TextureWrap wu, TextureWrap wv) -> HostTexture {
            HostTexture t;
            t.width = 2u;
            t.height = 2u;
            t.wrap = wu;
            t.wrapV = wv;
            t.filter = TextureFilter::kPoint;
            t.isSRGB = false;
            t.rgba8 = {
                255u, 0u, 0u, 255u, 0u, 255u, 0u, 255u, 0u, 0u, 255u, 255u, 255u, 255u, 0u, 255u,
            };
            return t;
        };

        SceneData sdWrap;
        sdWrap.enableSky = true;
        sdWrap.skyIntensity = 1.0f;
        sdWrap.textures.push_back(makeWrapTex(TextureWrap::kMirror, TextureWrap::kRepeat));
        sdWrap.textures.push_back(makeWrapTex(TextureWrap::kRepeat, TextureWrap::kRepeat));
        sdWrap.textures.push_back(makeWrapTex(TextureWrap::kRepeat, TextureWrap::kMirror));
        sdWrap.textures.push_back(makeWrapTex(TextureWrap::kMirror, TextureWrap::kMirror));
        for (uint32_t m = 0u; m < 4u; ++m) {
            GpuMaterial mat = MakeMatteMaterial(Vec3f(1.0f, 1.0f, 1.0f));
            mat.albedoTexId = static_cast<int32_t>(m);
            sdWrap.materials.push_back(mat);
        }
        addUvQuad(sdWrap, -4.8f, -0.5f, -2.8f, 0.5f, 0.0f, 1.1f, 1.1f, 1.4f, 1.4f, 0u);
        addUvQuad(sdWrap, -2.2f, -0.5f, -0.2f, 0.5f, 0.0f, 1.1f, 1.1f, 1.4f, 1.4f, 1u);
        addUvQuad(sdWrap, 0.2f, -0.5f, 2.2f, 0.5f, 0.0f, 1.1f, 1.1f, 1.4f, 1.4f, 2u);
        addUvQuad(sdWrap, 2.8f, -0.5f, 4.8f, 0.5f, 0.0f, 1.1f, 1.1f, 1.4f, 1.4f, 3u);

        CameraParams camWide = camFront;
        camWide.position = Point3f(0.0f, 0.0f, 5.0f);
        RenderOut outWrap;
        renderScene(sdWrap, camWide, RayTraceBackend::kCWBVH8, 64u, 16u, 2u, &outWrap);

        const Vec3f c0 = pxVec3(outWrap.albedo, 64u, 17u, 8u);
        const Vec3f c1 = pxVec3(outWrap.albedo, 64u, 27u, 8u);
        const Vec3f c2 = pxVec3(outWrap.albedo, 64u, 36u, 8u);
        const Vec3f c3 = pxVec3(outWrap.albedo, 64u, 46u, 8u);
        TEST_ASSERT(c0.x < 0.02f && c0.y > 0.95f && c0.z < 0.02f,
                    "kMirror/kRepeat quad failed to select Green");
        TEST_ASSERT(c1.x > 0.95f && c1.y < 0.02f && c1.z < 0.02f,
                    "kRepeat/kRepeat quad failed to select Red");
        TEST_ASSERT(c2.x < 0.02f && c2.y < 0.02f && c2.z > 0.95f,
                    "kRepeat/kMirror quad failed to select Blue");
        TEST_ASSERT(c3.x > 0.95f && c3.y > 0.95f && c3.z < 0.02f,
                    "kMirror/kMirror quad failed to select Yellow");

        SceneData sdFilt;
        sdFilt.enableSky = true;
        sdFilt.skyIntensity = 1.0f;
        HostTexture tPoint;
        tPoint.width = 2u;
        tPoint.height = 1u;
        tPoint.wrap = TextureWrap::kClamp;
        tPoint.filter = TextureFilter::kPoint;
        tPoint.isSRGB = false;
        tPoint.rgba8 = {0u, 0u, 0u, 255u, 255u, 255u, 255u, 255u};
        HostTexture tLinear = tPoint;
        tLinear.filter = TextureFilter::kLinear;
        sdFilt.textures = {tPoint, tLinear};

        GpuMaterial mPt = MakeMatteMaterial(Vec3f(1.0f));
        mPt.albedoTexId = 0;
        GpuMaterial mLin = MakeMatteMaterial(Vec3f(1.0f));
        mLin.albedoTexId = 1;
        sdFilt.materials = {mPt, mLin};
        addUvQuad(sdFilt, -3.2f, -0.6f, -0.4f, 0.6f, 0.0f, 0.1f, 0.0f, 0.9f, 1.0f, 0u);
        addUvQuad(sdFilt, 0.4f, -0.6f, 3.2f, 0.6f, 0.0f, 0.1f, 0.0f, 0.9f, 1.0f, 1u);

        RenderOut outFilt;
        renderScene(sdFilt, camWide, RayTraceBackend::kCWBVH8, 64u, 16u, 1u, &outFilt);
        uint32_t ptBlack = 0u;
        uint32_t ptWhite = 0u;
        uint32_t ptMid = 0u;
        for (uint32_t px = 21u; px <= 29u; ++px) {
            float v = pxVec3(outFilt.albedo, 64u, px, 8u).x;
            if (v < 0.02f) {
                ++ptBlack;
            } else if (v > 0.98f) {
                ++ptWhite;
            } else {
                ++ptMid;
            }
        }
        uint32_t linMid = 0u;
        float prevLin = -1.0f;
        bool monotonic = true;
        for (uint32_t px = 34u; px <= 42u; ++px) {
            float v = pxVec3(outFilt.albedo, 64u, px, 8u).x;
            if (v > 0.10f && v < 0.90f) ++linMid;
            if (prevLin >= 0.0f && v + 1e-4f < prevLin) monotonic = false;
            prevLin = v;
        }
        TEST_ASSERT(ptBlack >= 3u && ptWhite >= 3u && ptMid == 0u,
                    "kPoint filtering produced blended texels or missed step transition");
        TEST_ASSERT(linMid >= 4u && monotonic,
                    "kLinear filtering did not produce monotonic linear gradient");
    }

    {
        HostTexture tAlphaBase;
        tAlphaBase.width = 64u;
        tAlphaBase.height = 64u;
        tAlphaBase.wrap = TextureWrap::kRepeat;
        tAlphaBase.filter = TextureFilter::kLinear;
        tAlphaBase.isSRGB = false;
        tAlphaBase.rgba8.resize(64u * 64u * 4u, 0u);
        for (uint32_t y = 0u; y < 64u; ++y) {
            for (uint32_t x = 0u; x < 64u; ++x) {
                size_t idx = (static_cast<size_t>(y) * 64u + x) * 4u;
                if ((x & 1u) == 0u) {
                    tAlphaBase.rgba8[idx + 0u] = 255u;
                    tAlphaBase.rgba8[idx + 1u] = 255u;
                    tAlphaBase.rgba8[idx + 2u] = 255u;
                    tAlphaBase.rgba8[idx + 3u] = 255u;
                }
            }
        }
        HostTexture tStd = tAlphaBase;
        tStd.mipMode = TextureMipMode::kStandard;
        HostTexture tPremult = tAlphaBase;
        tPremult.mipMode = TextureMipMode::kPremultipliedAlpha;

        SceneData sdPrem;
        sdPrem.enableSky = true;
        sdPrem.skyIntensity = 1.0f;
        sdPrem.textures = {tStd, tPremult};

        GpuMaterial mStd = MakeMatteMaterial(Vec3f(1.0f));
        mStd.albedoTexId = 0;
        mStd.flags |= kMatFlagAlphaMask;
        mStd.alphaCutoff = 0.25f;
        GpuMaterial mPre = mStd;
        mPre.albedoTexId = 1;
        sdPrem.materials = {mStd, mPre};

        addUvQuad(sdPrem, -2.0f, -0.6f, -0.5f, 0.6f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0u);
        addUvQuad(sdPrem, 0.5f, -0.6f, 2.0f, 0.6f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1u);

        CameraParams camDist = camFront;
        camDist.position = Point3f(0.0f, 0.0f, 5.0f);
        RenderOut outPrem;
        renderScene(sdPrem, camDist, RayTraceBackend::kCWBVH8, 32u, 16u, 2u, &outPrem);

        const float albStd = pxVec3(outPrem.albedo, 32u, 11u, 8u).x;
        const float albPre = pxVec3(outPrem.albedo, 32u, 20u, 8u).x;
        TEST_ASSERT(albStd > 0.38f && albStd < 0.62f,
                    "Standard alpha mip did not average down toward 0.5 as expected");
        TEST_ASSERT(albPre > 0.94f,
                    "Premultiplied-alpha mipmap suffered dark edge bleed from transparent black");
    }

    {
        HostTexture tNormBase;
        tNormBase.width = 64u;
        tNormBase.height = 64u;
        tNormBase.wrap = TextureWrap::kRepeat;
        tNormBase.filter = TextureFilter::kLinear;
        tNormBase.isSRGB = false;
        tNormBase.rgba8.resize(64u * 64u * 4u, 255u);
        const Vec3f nA = Normalize(Vec3f(0.5f, 0.0f, 0.8660254f));
        const Vec3f nB = Normalize(Vec3f(-0.5f, 0.0f, 0.8660254f));
        auto toU8 = [](float x) -> uint8_t {
            return static_cast<uint8_t>(std::lround(Clamp(x * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f));
        };
        for (uint32_t y = 0u; y < 64u; ++y) {
            for (uint32_t x = 0u; x < 64u; ++x) {
                size_t idx = (static_cast<size_t>(y) * 64u + x) * 4u;
                const Vec3f& n = ((x & 1u) == 0u) ? nA : nB;
                tNormBase.rgba8[idx + 0u] = toU8(n.x);
                tNormBase.rgba8[idx + 1u] = toU8(n.y);
                tNormBase.rgba8[idx + 2u] = toU8(n.z);
                tNormBase.rgba8[idx + 3u] = 64u;
            }
        }
        HostTexture tNormStd = tNormBase;
        tNormStd.mipMode = TextureMipMode::kStandard;
        HostTexture tNormTok = tNormBase;
        tNormTok.mipMode = TextureMipMode::kNormalToksvig;

        SceneData sdClose;
        sdClose.enableSky = true;
        sdClose.skyIntensity = 1.0f;
        sdClose.textures.push_back(tNormTok);
        GpuMaterial mTok = MakePrincipledMaterial(Vec3f(0.8f, 0.8f, 0.8f), 0.0f, 0.20f);
        mTok.normalTexId = 0;
        mTok.normalScale = 1.0f;
        sdClose.materials.push_back(mTok);
        addUvQuad(sdClose, -1.6f, -1.6f, 1.6f, 1.6f, 0.0f, 0.48f, 0.48f, 0.52f, 0.52f, 0u);

        CameraParams camClose = camFront;
        camClose.position = Point3f(0.0f, 0.0f, 2.0f);
        RenderOut outClose;
        renderScene(sdClose, camClose, RayTraceBackend::kCWBVH8, 32u, 32u, 2u, &outClose);
        const float closeRough = outClose.roughness[16u * 32u + 16u];
        TEST_ASSERT(std::fabs(closeRough - 0.20f) < 0.03f,
                    "Toksvig mip 0 failed to preserve base roughness");

        SceneData sdDist;
        sdDist.enableSky = false;
        sdDist.textures = {tNormStd, tNormTok};
        GpuMaterial mStd = MakePrincipledMaterial(Vec3f(0.9f, 0.9f, 0.9f), 1.0f, 0.20f);
        mStd.normalTexId = 0;
        mStd.normalScale = 1.0f;
        GpuMaterial mTokD = mStd;
        mTokD.normalTexId = 1;
        GpuMaterial mLight = MakeMatteMaterial(Vec3f(0.0f));
        mLight.flags |= kMatFlagHasExt;
        GpuMaterialExt extDef{};
        InitDefaultMaterialExt(&extDef);
        GpuMaterialExt extLight = extDef;
        extLight.emissionColor = Vec3f(20.0f, 20.0f, 20.0f);
        extLight.emissionScale = 1.0f;
        sdDist.materials = {mStd, mTokD, mLight};
        sdDist.materialExt = {extDef, extDef, extLight};

        addUvQuad(sdDist, -2.0f, -0.6f, -0.4f, 0.6f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0u);
        addUvQuad(sdDist, 0.4f, -0.6f, 2.0f, 0.6f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1u);
        AddQuad(sdDist, Point3f(-2.5f, -0.35f, 6.5f), Point3f(-2.5f, 0.35f, 6.5f),
                Point3f(2.5f, 0.35f, 6.5f), Point3f(2.5f, -0.35f, 6.5f), 2u);
        RefreshSceneAreaLights(&sdDist);

        CameraParams camDist = camFront;
        camDist.position = Point3f(0.0f, 0.0f, 5.5f);
        RenderOut outTok;
        renderScene(sdDist, camDist, RayTraceBackend::kCWBVH8, 32u, 16u, 8u, &outTok);

        const float rStd = outTok.roughness[8u * 32u + 11u];
        const float rTok = outTok.roughness[8u * 32u + 20u];
        const float lumStd = Luminance(pxVec3(outTok.color, 32u, 11u, 8u));
        const float lumTok = Luminance(pxVec3(outTok.color, 32u, 20u, 8u));
        TEST_ASSERT(std::fabs(rStd - 0.20f) < 0.03f,
                    "Non-Toksvig normal map unexpectedly altered roughness");
        TEST_ASSERT(rTok > 0.55f && rTok > rStd + 0.30f,
                    "Toksvig normal map mip failed to increase linearRoughness AOV");
        TEST_ASSERT(std::fabs(lumTok - lumStd) > 0.05f,
                    "Toksvig roughness increase did not alter specular reflection radiance");
    }

    {
        auto writeU32 = [](std::vector<uint8_t>* dst, uint32_t v) {
            for (int i = 0; i < 4; ++i)
                dst->push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
        };
        auto makeDx10Dds = [&](uint32_t dxgiFmt, uint32_t w, uint32_t h, uint32_t mipCount,
                               const std::vector<uint8_t>& payload) -> std::vector<uint8_t> {
            std::vector<uint8_t> dds;
            dds.reserve(148u + payload.size());
            writeU32(&dds, 0x20534444u);
            writeU32(&dds, 124u);
            writeU32(&dds, 0x00021007u);
            writeU32(&dds, h);
            writeU32(&dds, w);
            writeU32(&dds, 0u);
            writeU32(&dds, 0u);
            writeU32(&dds, mipCount);
            for (int i = 0; i < 11; ++i)
                writeU32(&dds, 0u);
            writeU32(&dds, 32u);
            writeU32(&dds, 0x00000004u);
            writeU32(&dds, 0x30315844u);
            for (int i = 0; i < 5; ++i)
                writeU32(&dds, 0u);
            writeU32(&dds, 0x00401008u);
            for (int i = 0; i < 4; ++i)
                writeU32(&dds, 0u);
            writeU32(&dds, dxgiFmt);
            writeU32(&dds, 3u);
            writeU32(&dds, 0u);
            writeU32(&dds, 1u);
            writeU32(&dds, 0u);
            dds.insert(dds.end(), payload.begin(), payload.end());
            return dds;
        };
        auto writeBlkBits = [](uint8_t* blk, uint32_t bitPos, uint32_t count, uint32_t val) {
            for (uint32_t i = 0u; i < count; ++i) {
                if (((val >> i) & 1u) != 0u) {
                    const uint32_t pos = bitPos + i;
                    blk[pos >> 3u] = static_cast<uint8_t>(blk[pos >> 3u] | (1u << (pos & 7u)));
                }
            }
        };

        uint8_t bc7Blk[16]{};
        writeBlkBits(bc7Blk, 0u, 7u, 0x40u);
        writeBlkBits(bc7Blk, 7u, 7u, 100u);
        writeBlkBits(bc7Blk, 14u, 7u, 100u);
        writeBlkBits(bc7Blk, 21u, 7u, 25u);
        writeBlkBits(bc7Blk, 28u, 7u, 25u);
        writeBlkBits(bc7Blk, 35u, 7u, 64u);
        writeBlkBits(bc7Blk, 42u, 7u, 64u);
        writeBlkBits(bc7Blk, 49u, 7u, 127u);
        writeBlkBits(bc7Blk, 56u, 7u, 127u);
        std::vector<uint8_t> bc7Pay;
        for (int b = 0; b < 23; ++b)
            bc7Pay.insert(bc7Pay.end(), bc7Blk, bc7Blk + 16);
        std::vector<uint8_t> bc7Dds = makeDx10Dds(98u, 16u, 16u, 5u, bc7Pay);
        HostTexture bc7Tex;
        TEST_ASSERT(LoadDdsFromMemory(bc7Dds.data(), bc7Dds.size(), false, &bc7Tex) &&
                        bc7Tex.bcMips.size() == 5u && bc7Tex.bcMips[4].width == 1u &&
                        bc7Tex.bcMips[4].height == 1u,
                    "BC7 16x16 full 5-mip chain DDS decode failed");
        bc7Tex.filter = TextureFilter::kPoint;

        SceneData sdBc7;
        sdBc7.enableSky = true;
        sdBc7.skyIntensity = 1.0f;
        sdBc7.textures.push_back(bc7Tex);
        GpuMaterial mBc7 = MakeMatteMaterial(Vec3f(1.0f));
        mBc7.albedoTexId = 0;
        sdBc7.materials.push_back(mBc7);
        addUvQuad(sdBc7, -1.5f, -1.5f, 1.5f, 1.5f, 0.0f, 0.1f, 0.1f, 0.9f, 0.9f, 0u);

        CameraParams camNear = camFront;
        camNear.position = Point3f(0.0f, 0.0f, 2.0f);
        RenderOut outBc7;
        renderScene(sdBc7, camNear, RayTraceBackend::kCWBVH8, 16u, 16u, 1u, &outBc7);
        TEST_ASSERT(outBc7.texVramBytes == 368u, "BC7 16x16->1x1 mipmap TextureVramBytes mismatch");
        const Vec3f albBc7 = pxVec3(outBc7.albedo, 16u, 8u, 8u);
        TEST_ASSERT(std::fabs(albBc7.x - 200.0f / 255.0f) < 0.02f &&
                        std::fabs(albBc7.y - 50.0f / 255.0f) < 0.02f &&
                        std::fabs(albBc7.z - 128.0f / 255.0f) < 0.02f,
                    "BC7 GPU albedo mismatch vs decoded block");

        std::vector<uint8_t> bc5sPay(16u, 0u);
        bc5sPay[0] = static_cast<uint8_t>(static_cast<int8_t>(-64));
        bc5sPay[1] = static_cast<uint8_t>(static_cast<int8_t>(-64));
        bc5sPay[8] = static_cast<uint8_t>(static_cast<int8_t>(63));
        bc5sPay[9] = static_cast<uint8_t>(static_cast<int8_t>(63));
        std::vector<uint8_t> bc5sDds = makeDx10Dds(84u, 4u, 4u, 1u, bc5sPay);
        HostTexture bc5sTex;
        TEST_ASSERT(LoadDdsFromMemory(bc5sDds.data(), bc5sDds.size(), false, &bc5sTex) &&
                        bc5sTex.bcFormat == CompressedTexFormat::kBC5S,
                    "BC5S DDS decode failed");
        std::vector<HostTexture> cpuBc5Vec = {bc5sTex};
        const Vec4f cpuSigned = SampleSceneTextureBilinear(cpuBc5Vec, 0, Vec2f(0.5f, 0.5f));
        const float expectedZ =
            std::sqrt(std::max(0.0f, 1.0f - cpuSigned.x * cpuSigned.x - cpuSigned.y * cpuSigned.y));
        const Vec3f expectedN = Normalize(Vec3f(cpuSigned.x, cpuSigned.y, expectedZ));

        SceneData sdBc5s;
        sdBc5s.enableSky = true;
        sdBc5s.skyIntensity = 1.0f;
        sdBc5s.textures.push_back(bc5sTex);
        GpuMaterial mBc5s = MakeMatteMaterial(Vec3f(0.75f, 0.75f, 0.75f));
        mBc5s.normalTexId = 0;
        mBc5s.normalScale = 1.0f;
        mBc5s.flags |= kMatFlagNormalTwoChannel;
        sdBc5s.materials.push_back(mBc5s);
        addUvQuad(sdBc5s, -1.5f, -1.5f, 1.5f, 1.5f, 0.0f, 0.1f, 0.9f, 0.9f, 0.1f, 0u);

        RenderOut outBc5s;
        renderScene(sdBc5s, camNear, RayTraceBackend::kCWBVH8, 16u, 16u, 1u, &outBc5s);
        const Vec3f gpuN = pxVec3(outBc5s.normal, 16u, 8u, 8u);
        TEST_ASSERT(std::fabs(gpuN.x - expectedN.x) < 0.03f &&
                        std::fabs(gpuN.y - expectedN.y) < 0.03f &&
                        std::fabs(gpuN.z - expectedN.z) < 0.03f,
                    "BC5S signed normal GPU decoding mismatch vs CPU");

        std::vector<uint8_t> bc6NegPay(16u, 0u);
        writeBlkBits(bc6NegPay.data(), 0u, 5u, 0x03u);
        const uint32_t negEnc = static_cast<uint32_t>(-240) & 0x3FFu;
        writeBlkBits(bc6NegPay.data(), 5u, 10u, negEnc);
        writeBlkBits(bc6NegPay.data(), 35u, 10u, negEnc);
        std::vector<uint8_t> bc6NegDds = makeDx10Dds(96u, 4u, 4u, 1u, bc6NegPay);
        HostTexture bc6NegTex;
        TEST_ASSERT(LoadDdsFromMemory(bc6NegDds.data(), bc6NegDds.size(), false, &bc6NegTex) &&
                        bc6NegTex.bcFormat == CompressedTexFormat::kBC6H_SF16 && bc6NegTex.isHDR,
                    "BC6H_SF16 negative channel DDS load failed");
        bc6NegTex.EnsureRgbaLinear();
        TEST_ASSERT(!bc6NegTex.rgbaLinear.empty() && bc6NegTex.rgbaLinear[0] < -0.5f,
                    "BC6H_SF16 negative channel CPU decode failed");

        std::vector<uint8_t> bc6HdrPay(16u, 0u);
        writeBlkBits(bc6HdrPay.data(), 0u, 5u, 0x03u);
        writeBlkBits(bc6HdrPay.data(), 5u, 10u, 264u);
        writeBlkBits(bc6HdrPay.data(), 15u, 10u, 0u);
        writeBlkBits(bc6HdrPay.data(), 25u, 10u, 240u);
        writeBlkBits(bc6HdrPay.data(), 35u, 10u, 264u);
        writeBlkBits(bc6HdrPay.data(), 45u, 10u, 0u);
        writeBlkBits(bc6HdrPay.data(), 55u, 10u, 240u);
        std::vector<uint8_t> bc6HdrDds = makeDx10Dds(96u, 4u, 4u, 1u, bc6HdrPay);
        HostTexture bc6HdrTex;
        TEST_ASSERT(LoadDdsFromMemory(bc6HdrDds.data(), bc6HdrDds.size(), false, &bc6HdrTex) &&
                        bc6HdrTex.bcFormat == CompressedTexFormat::kBC6H_SF16 && bc6HdrTex.isHDR,
                    "BC6H_SF16 HDR DDS load failed");
        HostTexture bc6Cpu = bc6HdrTex;
        bc6Cpu.EnsureRgbaLinear();
        TEST_ASSERT(bc6Cpu.rgbaLinear.size() >= 4u, "BC6H_SF16 EnsureRgbaLinear failed");
        const Vec3f cpuHdr(bc6Cpu.rgbaLinear[0], bc6Cpu.rgbaLinear[1], bc6Cpu.rgbaLinear[2]);
        TEST_ASSERT(cpuHdr.x > 1.8f && cpuHdr.z > 0.5f,
                    "BC6H_SF16 CPU decode did not produce HDR values");

        SceneData sdBc6;
        sdBc6.enableSky = false;
        sdBc6.textures.push_back(bc6HdrTex);
        GpuMaterial mBc6 = MakeMatteMaterial(Vec3f(0.0f));
        mBc6.emissiveTexId = 0;
        mBc6.flags |= kMatFlagHasExt;
        GpuMaterialExt extDef{};
        InitDefaultMaterialExt(&extDef);
        GpuMaterialExt extEm = extDef;
        extEm.emissionColor = Vec3f(1.0f, 1.0f, 1.0f);
        extEm.emissionScale = 1.0f;
        sdBc6.materials.push_back(mBc6);
        sdBc6.materialExt.push_back(extEm);
        addUvQuad(sdBc6, -1.5f, -1.5f, 1.5f, 1.5f, 0.0f, 0.1f, 0.1f, 0.9f, 0.9f, 0u,
                  Vec3f(1.0f, 1.0f, 1.0f));
        RefreshSceneAreaLights(&sdBc6);

        RenderOut outBc6;
        renderScene(sdBc6, camNear, RayTraceBackend::kCWBVH8, 16u, 16u, 1u, &outBc6);
        const Vec3f gpuHdr = pxVec3(outBc6.color, 16u, 8u, 8u);
        TEST_ASSERT(std::fabs(gpuHdr.x - cpuHdr.x) < 0.05f &&
                        std::fabs(gpuHdr.y - cpuHdr.y) < 0.05f &&
                        std::fabs(gpuHdr.z - cpuHdr.z) < 0.05f,
                    "BC6H_SF16 HDR GPU emission mismatch vs CPU");
    }

    {
        const std::filesystem::path tmpDir = std::filesystem::temp_directory_path();
        const std::string tile1001 = (tmpDir / "p32_udim_1001.png").string();
        const std::string tile1002 = (tmpDir / "p32_udim_1002.png").string();
        const std::string tile1011 = (tmpDir / "p32_udim_1011.png").string();
        const std::string tile1012 = (tmpDir / "p32_udim_1012.png").string();
        const std::string udimPattern = (tmpDir / "p32_udim_<UDIM>.png").string();
        TempFileGuard g1001(tile1001);
        TempFileGuard g1002(tile1002);
        TempFileGuard g1011(tile1011);
        TempFileGuard g1012(tile1012);

        auto writeSolidTile = [](const std::string& p, uint8_t r, uint8_t g, uint8_t b,
                                 bool topHalfCutout) {
            std::vector<uint8_t> px(8u * 8u * 4u, 255u);
            for (uint32_t y = 0u; y < 8u; ++y) {
                for (uint32_t x = 0u; x < 8u; ++x) {
                    size_t i = (static_cast<size_t>(y) * 8u + x) * 4u;
                    px[i + 0u] = r;
                    px[i + 1u] = g;
                    px[i + 2u] = b;
                    px[i + 3u] = (topHalfCutout && y >= 4u) ? 0u : 255u;
                }
            }
            return SavePNG(p, 8u, 8u, px.data());
        };
        TEST_ASSERT(writeSolidTile(tile1001, 230u, 30u, 30u, false) &&
                        writeSolidTile(tile1002, 30u, 230u, 30u, false) &&
                        writeSolidTile(tile1011, 30u, 30u, 230u, false) &&
                        writeSolidTile(tile1012, 230u, 230u, 30u, true),
                    "Failed to write synthetic UDIM tile PNGs");

        SceneData sdUdim;
        sdUdim.enableSky = true;
        sdUdim.skyIntensity = 1.0f;
        const int32_t udimTexId = LoadUdimTextureFromPattern(
            udimPattern, false, &sdUdim.textures, TextureWrap::kClamp, TextureWrap::kSameAsU,
            TextureFilter::kPoint, TextureMipMode::kStandard);
        TEST_ASSERT(udimTexId >= 0 && sdUdim.textures[udimTexId].udim.Active() &&
                        sdUdim.textures[udimTexId].udim.uCount == 2u &&
                        sdUdim.textures[udimTexId].udim.vCount == 2u,
                    "LoadUdimTextureFromPattern failed for 2x2 tiles");

        const Vec4f s1001 =
            SampleSceneTextureBilinear(sdUdim.textures, udimTexId, Vec2f(0.5f, 0.5f));
        const Vec4f s1002 =
            SampleSceneTextureBilinear(sdUdim.textures, udimTexId, Vec2f(1.5f, 0.5f));
        const Vec4f s1011 =
            SampleSceneTextureBilinear(sdUdim.textures, udimTexId, Vec2f(0.5f, 1.5f));
        const Vec4f s1012Cut =
            SampleSceneTextureBilinear(sdUdim.textures, udimTexId, Vec2f(1.5f, 1.85f));
        TEST_ASSERT(s1001.x > 0.8f && s1002.y > 0.8f && s1011.z > 0.8f && s1012Cut.w < 0.1f,
                    "SampleSceneTextureBilinear UDIM lookup mismatch");

        GpuMaterial mUdim = MakeMatteMaterial(Vec3f(1.0f));
        mUdim.albedoTexId = udimTexId;
        mUdim.flags |= kMatFlagAlphaMask;
        mUdim.alphaCutoff = 0.5f;
        GpuMaterial mBack = MakeMatteMaterial(Vec3f(0.15f, 0.85f, 0.85f));
        sdUdim.materials = {mUdim, mBack};
        addUvQuad(sdUdim, -1.2f, -1.2f, 1.2f, 1.2f, 0.0f, 0.1f, 0.1f, 1.9f, 1.9f, 0u);
        addUvQuad(sdUdim, -2.5f, -2.5f, 2.5f, 2.5f, -0.5f, 0.0f, 0.0f, 1.0f, 1.0f, 1u);

        CameraParams camUdim = camFront;
        camUdim.position = Point3f(0.0f, 0.0f, 3.6f);
        RenderOut outCw;
        RenderOut outOx;
        renderScene(sdUdim, camUdim, RayTraceBackend::kCWBVH8, 32u, 32u, 2u, &outCw);
        renderScene(sdUdim, camUdim, RayTraceBackend::kOptiX, 32u, 32u, 2u, &outOx);

        const float udimRmse = computeRmse(outCw.color, outOx.color);
        const float udimSsim = computeSsim(outCw.color, outOx.color);
        TEST_ASSERT(udimRmse < 0.005f && udimSsim > 0.999f,
                    "UDIM + UDIM alpha cutout CWBVH8 vs OptiX parity failed");

        bool sawRed = false;
        bool sawGreen = false;
        bool sawBlue = false;
        bool sawCyanCutout = false;
        for (uint32_t py = 6u; py < 26u; ++py) {
            for (uint32_t px = 6u; px < 26u; ++px) {
                const Vec3f a = pxVec3(outCw.albedo, 32u, px, py);
                if (a.x > 0.8f && a.y < 0.2f && a.z < 0.2f) sawRed = true;
                if (a.y > 0.8f && a.x < 0.2f && a.z < 0.2f) sawGreen = true;
                if (a.z > 0.8f && a.x < 0.2f && a.y < 0.2f) sawBlue = true;
                if (a.x < 0.25f && a.y > 0.75f && a.z > 0.75f) sawCyanCutout = true;
            }
        }
        TEST_ASSERT(sawRed && sawGreen && sawBlue && sawCyanCutout,
                    "UDIM render missed expected tile colors or alpha cutout backdrop");

        const std::string disp1001 = (tmpDir / "p32_disp_1001.png").string();
        const std::string disp1002 = (tmpDir / "p32_disp_1002.png").string();
        const std::string disp1011 = (tmpDir / "p32_disp_1011.png").string();
        const std::string disp1012 = (tmpDir / "p32_disp_1012.png").string();
        const std::string dispPat = (tmpDir / "p32_disp_<UDIM>.png").string();
        TempFileGuard d1(disp1001);
        TempFileGuard d2(disp1002);
        TempFileGuard d3(disp1011);
        TempFileGuard d4(disp1012);
        TEST_ASSERT(writeSolidTile(disp1001, 26u, 26u, 26u, false) &&
                        writeSolidTile(disp1002, 77u, 77u, 77u, false) &&
                        writeSolidTile(disp1011, 153u, 153u, 153u, false) &&
                        writeSolidTile(disp1012, 230u, 230u, 230u, false),
                    "Failed to write UDIM displacement tiles");
        std::vector<HostTexture> dispTexs;
        const int32_t dispId = LoadUdimTextureFromPattern(dispPat, false, &dispTexs);
        TEST_ASSERT(dispId >= 0, "Failed to load UDIM displacement pattern");
        SceneData dispSd;
        dispSd.materials.push_back(MakeMatteMaterial(Vec3f(0.5f)));
        auto pushDispTri = [&](const Vec2f& uvCenter) {
            const Normal3f ny(0.0f, 1.0f, 0.0f);
            AddTriangle(dispSd, Point3f(uvCenter.x, 0.0f, uvCenter.y),
                        Point3f(uvCenter.x + 0.1f, 0.0f, uvCenter.y),
                        Point3f(uvCenter.x, 0.0f, uvCenter.y + 0.1f), ny, ny, ny, uvCenter,
                        uvCenter, uvCenter, 0u);
        };
        pushDispTri(Vec2f(0.5f, 0.5f));
        pushDispTri(Vec2f(1.5f, 0.5f));
        pushDispTri(Vec2f(0.5f, 1.5f));
        pushDispTri(Vec2f(1.5f, 1.5f));
        DisplacementOptions dopts{};
        dopts.scale = 1.0f;
        dopts.midlevel = 0.0f;
        dopts.recomputeNormals = false;
        DisplaceMesh(&dispSd.mesh, dispTexs[dispId], dopts, &dispTexs);
        TEST_ASSERT(dispSd.mesh.geom[0].v0.y < dispSd.mesh.geom[1].v0.y &&
                        dispSd.mesh.geom[1].v0.y < dispSd.mesh.geom[2].v0.y &&
                        dispSd.mesh.geom[2].v0.y < dispSd.mesh.geom[3].v0.y,
                    "DisplaceMesh UDIM tile heights out of expected monotonic order");

        const std::string gltfBin = (tmpDir / "p32_test.bin").string();
        const std::string gltfPath = (tmpDir / "p32_test.gltf").string();
        TempFileGuard gBin(gltfBin);
        TempFileGuard gGltf(gltfPath);
        {
            std::vector<uint8_t> binBytes(68u, 0u);
            const float pos[9] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
            const float uv[6] = {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f};
            const uint16_t idx[3] = {0u, 1u, 2u};
            std::memcpy(binBytes.data(), pos, sizeof(pos));
            std::memcpy(binBytes.data() + 36u, uv, sizeof(uv));
            std::memcpy(binBytes.data() + 60u, idx, sizeof(idx));
            std::ofstream bf(gltfBin, std::ios::binary);
            bf.write(reinterpret_cast<const char*>(binBytes.data()),
                     static_cast<std::streamsize>(binBytes.size()));

            std::string json;
            json += "{\n";
            json += "  \"asset\": {\"version\": \"2.0\"},\n";
            json += "  \"buffers\": [{\"uri\": \"p32_test.bin\", \"byteLength\": 68}],\n";
            json += "  \"bufferViews\": [\n";
            json += "    {\"buffer\": 0, \"byteOffset\": 0, \"byteLength\": 36},\n";
            json += "    {\"buffer\": 0, \"byteOffset\": 36, \"byteLength\": 24},\n";
            json += "    {\"buffer\": 0, \"byteOffset\": 60, \"byteLength\": 6}\n";
            json += "  ],\n";
            json += "  \"accessors\": [\n";
            json += "    {\"bufferView\": 0, \"componentType\": 5126, \"count\": 3, \"type\": "
                    "\"VEC3\", \"min\": [0,0,0], \"max\": [1,1,0]},\n";
            json += "    {\"bufferView\": 1, \"componentType\": 5126, \"count\": 3, \"type\": "
                    "\"VEC2\"},\n";
            json += "    {\"bufferView\": 2, \"componentType\": 5123, \"count\": 3, \"type\": "
                    "\"SCALAR\"}\n";
            json += "  ],\n";
            json += "  \"samplers\": [\n";
            json += "    {\"magFilter\": 9728, \"minFilter\": 9728, \"wrapS\": 33648, \"wrapT\": "
                    "10497},\n";
            json += "    {\"magFilter\": 9729, \"minFilter\": 9987, \"wrapS\": 33071, \"wrapT\": "
                    "33648}\n";
            json += "  ],\n";
            json += "  \"images\": [\n";
            json += "    {\"uri\": \"p32_udim_1001.png\"},\n";
            json += "    {\"uri\": \"p32_udim_1002.png\"}\n";
            json += "  ],\n";
            json += "  \"textures\": [{\"sampler\": 0, \"source\": 0}, {\"sampler\": 1, "
                    "\"source\": 1}],\n";
            json += "  \"materials\": [{\n";
            json += "    \"alphaMode\": \"MASK\", \"alphaCutoff\": 0.4,\n";
            json += "    \"pbrMetallicRoughness\": {\"baseColorTexture\": {\"index\": 0}},\n";
            json += "    \"normalTexture\": {\"index\": 1}\n";
            json += "  }],\n";
            json += "  \"meshes\": [{\"primitives\": [{\"attributes\": {\"POSITION\": 0, "
                    "\"TEXCOORD_0\": 1}, \"indices\": 2, \"material\": 0}]}],\n";
            json += "  \"nodes\": [{\"mesh\": 0}],\n";
            json += "  \"scenes\": [{\"nodes\": [0]}],\n";
            json += "  \"scene\": 0\n";
            json += "}\n";
            std::ofstream gf(gltfPath, std::ios::binary);
            gf.write(json.data(), static_cast<std::streamsize>(json.size()));
        }
        SceneData gltfScene;
        TEST_ASSERT(LoadGltfScene(gltfPath, &gltfScene) && gltfScene.textures.size() == 2u,
                    "LoadGltfScene sampler/mipMode test failed to load");
        TEST_ASSERT(gltfScene.textures[0].wrap == TextureWrap::kMirror &&
                        gltfScene.textures[0].wrapV == TextureWrap::kRepeat &&
                        gltfScene.textures[0].filter == TextureFilter::kPoint &&
                        gltfScene.textures[0].mipMode == TextureMipMode::kPremultipliedAlpha,
                    "glTF baseColor alphaMode MASK sampler/mipMode mismatch");
        TEST_ASSERT(gltfScene.textures[1].wrap == TextureWrap::kClamp &&
                        gltfScene.textures[1].wrapV == TextureWrap::kMirror &&
                        gltfScene.textures[1].filter == TextureFilter::kLinear &&
                        gltfScene.textures[1].mipMode == TextureMipMode::kNormalToksvig,
                    "glTF normalTexture sampler/mipMode mismatch");

        const std::string pbrtPath = (tmpDir / "p32_udim_merge.pbrt").string();
        TempFileGuard gPbrt(pbrtPath);
        {
            std::string udimFwd = udimPattern;
            std::replace(udimFwd.begin(), udimFwd.end(), '\\', '/');
            std::string pbrtTxt;
            pbrtTxt += "WorldBegin\n";
            pbrtTxt += "Texture \"u\" \"spectrum\" \"imagemap\" \"string filename\" [\"";
            pbrtTxt += udimFwd;
            pbrtTxt += "\"]\n";
            pbrtTxt += "Material \"matte\" \"texture Kd\" \"u\"\n";
            pbrtTxt += "Shape \"trianglemesh\" \"integer indices\" [0 1 2] ";
            pbrtTxt += "\"point P\" [0 0 0 1 0 0 0 1 0] \"float st\" [0 0 2 0 0 2]\n";
            std::ofstream pf(pbrtPath, std::ios::binary);
            pf.write(pbrtTxt.data(), static_cast<std::streamsize>(pbrtTxt.size()));
        }
        SceneData targetScene;
        HostTexture dummyTex;
        dummyTex.width = 1u;
        dummyTex.height = 1u;
        dummyTex.rgba8 = {10u, 10u, 10u, 255u};
        targetScene.textures.push_back(dummyTex);
        targetScene.textures.push_back(dummyTex);
        TEST_ASSERT(AppendSceneFromFile(pbrtPath, &targetScene),
                    "AppendSceneFromFile failed on UDIM PBRT scene");
        int32_t mergedCtrlId = -1;
        for (size_t i = 2u; i < targetScene.textures.size(); ++i) {
            if (targetScene.textures[i].udim.Active()) {
                mergedCtrlId = static_cast<int32_t>(i);
                break;
            }
        }
        TEST_ASSERT(mergedCtrlId >= 2, "Merged scene did not preserve UDIM controller texture");
        for (int32_t tid : targetScene.textures[mergedCtrlId].udim.tileTexIds) {
            TEST_ASSERT(tid >= 2 && tid < static_cast<int32_t>(targetScene.textures.size()),
                        "AppendSceneFromFile did not remap udim.tileTexIds by texOffset");
        }
        const Vec4f mergedSample =
            SampleSceneTextureBilinear(targetScene.textures, mergedCtrlId, Vec2f(1.5f, 0.5f));
        TEST_ASSERT(mergedSample.y > 0.75f && mergedSample.x < 0.05f && mergedSample.z < 0.05f,
                    "Merged UDIM tile sample after texOffset remapping returned wrong tile");
    }

    std::printf("[PASS] TestP32TextureFilteringToksvigUdimOracle\n");
    return true;
#endif
}

bool TestP32ProceduralGraphGpuOracle() {
#if !defined(PBRT_HAS_OPTIX)
    TEST_ASSERT(false, "OptiX support is required for TestP32ProceduralGraphGpuOracle");
#else
    TEST_ASSERT(OptixBackend::IsAvailable(),
                "OptiX runtime must be available for TestP32ProceduralGraphGpuOracle");

    auto pushNode = [](SceneData& sd, const GpuProceduralNode& n) -> int32_t {
        const int32_t idx = static_cast<int32_t>(sd.proceduralNodes.size());
        sd.proceduralNodes.push_back(n);
        return idx;
    };

    CameraParams camFront;
    camFront.position = Point3f(0.0f, 0.0f, 3.6f);
    camFront.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    camFront.up = Vec3f(0.0f, 1.0f, 0.0f);
    camFront.vfovDeg = 45.0f;

    {
        SceneData sd;
        sd.enableSky = true;
        sd.skyIntensity = 1.0f;

        HostTexture nTex;
        nTex.width = 4u;
        nTex.height = 4u;
        nTex.isSRGB = false;
        nTex.wrap = TextureWrap::kRepeat;
        nTex.wrapV = TextureWrap::kRepeat;
        nTex.rgbaLinear.resize(4u * 4u * 4u);
        for (uint32_t y = 0u; y < 4u; ++y) {
            for (uint32_t x = 0u; x < 4u; ++x) {
                float sx = (x < 2u) ? 0.85f : 0.15f;
                float sy = (y < 2u) ? 0.78f : 0.22f;
                size_t idx = (static_cast<size_t>(y) * 4u + x) * 4u;
                nTex.rgbaLinear[idx + 0u] = sx;
                nTex.rgbaLinear[idx + 1u] = sy;
                nTex.rgbaLinear[idx + 2u] = 0.92f;
                nTex.rgbaLinear[idx + 3u] = 1.0f;
            }
        }
        sd.textures.push_back(nTex);

        GpuMaterial mLight = MakeMatteMaterial(Vec3f(0.0f));
        mLight.flags |= kMatFlagHasExt;
        GpuMaterialExt extLight{};
        InitDefaultMaterialExt(&extLight);
        extLight.emissionColor = Vec3f(8.0f, 8.0f, 8.0f);
        extLight.emissionScale = 1.0f;
        uint32_t lightMatId = sd.AddMaterial(mLight, &extLight);

        uint32_t backMatId = sd.AddMaterial(MakeMatteMaterial(Vec3f(0.10f, 0.85f, 0.85f)));

        GpuMaterial mHero = MakePrincipledMaterial(Vec3f(1.0f), 0.5f, 0.4f);
        mHero.flags |= kMatFlagProcedural | kMatFlagAlphaMask;
        mHero.alphaCutoff = 0.5f;
        mHero.normalScale = 0.7f;
        mHero.iridescence = 0.5f;
        mHero.iridescenceThicknessNm = 350.0f;
        uint32_t heroMatId = sd.AddMaterial(mHero);

        GpuProceduralNode coord{};
        coord.type = static_cast<uint32_t>(ProceduralNodeType::kCoord);
        int32_t nCoord = pushNode(sd, coord);

        GpuProceduralNode dw{};
        dw.type = static_cast<uint32_t>(ProceduralNodeType::kDomainWarp);
        dw.inputA = nCoord;
        dw.scale = 1.8f;
        dw.param0 = 0.35f;
        int32_t nWarp = pushNode(sd, dw);

        GpuProceduralNode fbm{};
        fbm.type = static_cast<uint32_t>(ProceduralNodeType::kFbm3D);
        fbm.inputA = nWarp;
        fbm.scale = 2.0f;
        fbm.octaves = 4u;
        int32_t nFbm = pushNode(sd, fbm);

        GpuProceduralNode vor{};
        vor.type = static_cast<uint32_t>(ProceduralNodeType::kVoronoi3D);
        vor.inputA = nWarp;
        vor.scale = 2.2f;
        vor.mode = 2u;
        vor.param1 = 1.0f;
        int32_t nVor = pushNode(sd, vor);

        GpuProceduralNode mixFV{};
        mixFV.type = static_cast<uint32_t>(ProceduralNodeType::kMix);
        mixFV.inputA = nFbm;
        mixFV.inputB = nVor;
        mixFV.param0 = 0.4f;
        int32_t nMixFV = pushNode(sd, mixFV);

        sd.proceduralRampStops = {
            GpuColorRampStop{0.0f, 0.15f, 0.25f, 0.85f},
            GpuColorRampStop{0.35f, 0.20f, 0.75f, 0.45f},
            GpuColorRampStop{0.70f, 0.90f, 0.65f, 0.15f},
            GpuColorRampStop{1.0f, 0.92f, 0.20f, 0.25f},
        };
        GpuProceduralNode ramp{};
        ramp.type = static_cast<uint32_t>(ProceduralNodeType::kColorRamp);
        ramp.inputA = nMixFV;
        ramp.rampStart = 0u;
        ramp.rampCount = 4u;
        ramp.mode = 2u;
        int32_t nRamp = pushNode(sd, ramp);

        GpuProceduralNode hsv{};
        hsv.type = static_cast<uint32_t>(ProceduralNodeType::kHsv);
        hsv.inputA = nRamp;
        hsv.offset = Vec3f(0.05f, 1.05f, 1.0f);
        hsv.param0 = 1.0f;
        int32_t nAlbedo = pushNode(sd, hsv);

        GpuProceduralNode chkR{};
        chkR.type = static_cast<uint32_t>(ProceduralNodeType::kChecker3D);
        chkR.scale = 2.0f;
        chkR.colorA = Vec3f(0.10f);
        chkR.colorB = Vec3f(0.85f);
        int32_t nRough = pushNode(sd, chkR);

        GpuProceduralNode chkM{};
        chkM.type = static_cast<uint32_t>(ProceduralNodeType::kChecker3D);
        chkM.scale = 1.5f;
        chkM.offset = Vec3f(0.4f, 0.4f, 0.0f);
        chkM.colorA = Vec3f(0.05f);
        chkM.colorB = Vec3f(0.95f);
        int32_t nMetal = pushNode(sd, chkM);

        GpuProceduralNode triN{};
        triN.type = static_cast<uint32_t>(ProceduralNodeType::kTriplanar);
        triN.mode = 2u;
        triN.texId = 0;
        triN.scale = 2.0f;
        triN.param0 = 4.0f;
        int32_t nNormal = pushNode(sd, triN);

        GpuProceduralNode gab{};
        gab.type = static_cast<uint32_t>(ProceduralNodeType::kGabor3D);
        gab.scale = 4.0f;
        gab.param0 = 2.0f;
        int32_t nBump = pushNode(sd, gab);

        GpuProceduralNode emit{};
        emit.type = static_cast<uint32_t>(ProceduralNodeType::kMix);
        emit.inputA = nMixFV;
        emit.colorA = Vec3f(0.0f);
        emit.colorB = Vec3f(0.4f, 0.25f, 0.05f);
        emit.param0 = 0.5f;
        int32_t nEmit = pushNode(sd, emit);

        GpuProceduralNode cut{};
        cut.type = static_cast<uint32_t>(ProceduralNodeType::kChecker3D);
        cut.mode = 1u;
        cut.scale = 1.0f;
        cut.colorA = Vec3f(0.0f);
        cut.colorB = Vec3f(1.0f);
        int32_t nOpacity = pushNode(sd, cut);

        GpuProceduralNode coat{};
        coat.type = static_cast<uint32_t>(ProceduralNodeType::kConstant);
        coat.colorA = Vec3f(0.75f);
        int32_t nCoat = pushNode(sd, coat);

        GpuProceduralNode cRough{};
        cRough.type = static_cast<uint32_t>(ProceduralNodeType::kConstant);
        cRough.colorA = Vec3f(0.15f);
        int32_t nCRough = pushNode(sd, cRough);

        GpuProceduralNode iridThick{};
        iridThick.type = static_cast<uint32_t>(ProceduralNodeType::kConstant);
        iridThick.colorA = Vec3f(420.0f);
        int32_t nIridThick = pushNode(sd, iridThick);

        HostProceduralMaterialBinding heroBind;
        heroBind.matId = heroMatId;
        heroBind.albedoReplace = true;
        heroBind.normalIsWorldSpace = true;
        heroBind.bumpStrength = 0.35f;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kAlbedo)] = nAlbedo;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kRoughness)] = nRough;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kMetallic)] = nMetal;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kNormal)] = nNormal;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kBump)] = nBump;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kEmission)] = nEmit;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kOpacity)] = nOpacity;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kClearcoat)] = nCoat;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kClearcoatRough)] = nCRough;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kSheen)] = nCoat;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kSheenRough)] = nCRough;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kIridescence)] = nCoat;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kIridescenceThick)] =
            nIridThick;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kSss)] = nCRough;
        sd.proceduralBindings.push_back(heroBind);

        AddUvQuadZ(sd, -1.2f, -1.2f, 1.2f, 1.2f, 0.0f, 0.0f, 0.0f, 2.0f, 2.0f, heroMatId);
        AddUvQuadZ(sd, -2.5f, -2.5f, 2.5f, 2.5f, -0.4f, 0.0f, 0.0f, 1.0f, 1.0f, backMatId);
        AddQuad(sd, Point3f(-1.2f, 1.8f, 1.5f), Point3f(-1.2f, 1.8f, 2.5f),
                Point3f(1.2f, 1.8f, 2.5f), Point3f(1.2f, 1.8f, 1.5f), lightMatId);
        RefreshSceneAreaLights(&sd);

        P32RenderOut outCw;
        P32RenderOut outOx;
        RenderP32SceneAovs(sd, camFront, RayTraceBackend::kCWBVH8, 32u, 32u, 4u, &outCw, false, 3);
        RenderP32SceneAovs(sd, camFront, RayTraceBackend::kOptiX, 32u, 32u, 4u, &outOx, false, 3);
        TEST_ASSERT(AllFiniteBuffer(outCw.color) && AllFiniteBuffer(outOx.color) &&
                        AllFiniteBuffer(outCw.albedo) && AllFiniteBuffer(outCw.normal),
                    "Multi-channel DAG produced NaN/Inf in render/AOVs");

        const float cwOxRmse = ComputeImageRmse(outCw.color, outOx.color);
        const float cwOxSsim = ComputeImageSsim(outCw.color, outOx.color);
        TEST_ASSERT(cwOxRmse < 0.005f && cwOxSsim > 0.998f,
                    "Multi-channel procedural DAG CWBVH8 vs OptiX parity failed");

        float minR = 1e9f;
        float maxR = -1e9f;
        float minM = 1e9f;
        float maxM = -1e9f;
        float maxNx = 0.0f;
        bool sawCutoutCyan = false;
        bool sawHeroAlbedo = false;
        for (uint32_t py = 6u; py < 26u; ++py) {
            for (uint32_t px = 6u; px < 26u; ++px) {
                size_t pix = static_cast<size_t>(py) * 32u + px;
                minR = std::min(minR, outCw.roughness[pix]);
                maxR = std::max(maxR, outCw.roughness[pix]);
                minM = std::min(minM, outCw.metallic[pix]);
                maxM = std::max(maxM, outCw.metallic[pix]);
                Vec3f nAov = PxVec3At(outCw.normal, 32u, px, py);
                maxNx = std::max(maxNx, std::fabs(nAov.x));
                Vec3f alb = PxVec3At(outCw.albedo, 32u, px, py);
                if (alb.x < 0.2f && alb.y > 0.7f && alb.z > 0.7f) {
                    sawCutoutCyan = true;
                } else if (alb.x > 0.25f || alb.z > 0.35f) {
                    sawHeroAlbedo = true;
                }
            }
        }
        TEST_ASSERT((maxR - minR) > 0.35f && (maxM - minM) > 0.35f && maxNx > 0.05f &&
                        sawCutoutCyan && sawHeroAlbedo,
                    "AOVs did not reflect procedural roughness/metallic/normal/albedo/cutout");

        P32RenderOut outHeroSpecCw, outHeroSpecOx;
        RenderP32SceneAovs(sd, camFront, RayTraceBackend::kCWBVH8, 24u, 24u, 4u, &outHeroSpecCw,
                           true, 3);
        RenderP32SceneAovs(sd, camFront, RayTraceBackend::kOptiX, 24u, 24u, 4u, &outHeroSpecOx,
                           true, 3);
        TEST_ASSERT(AllFiniteBuffer(outHeroSpecCw.color) && AllFiniteBuffer(outHeroSpecOx.color),
                    "Hero DAG spectral render produced NaN/Inf");
        TEST_ASSERT(ComputeImageRmse(outHeroSpecCw.color, outHeroSpecOx.color) < 0.005f &&
                        ComputeImageSsim(outHeroSpecCw.color, outHeroSpecOx.color) > 0.998f,
                    "Hero DAG Spectral CWBVH8 vs OptiX parity failed");

        SceneData sdSpec = sd;
        sdSpec.materials[heroMatId].flags &= ~kMatFlagAlphaMask;
        sdSpec.materials[heroMatId].iridescence = 0.0f;
        sdSpec.proceduralBindings[0]
            .channelNode[static_cast<size_t>(ProceduralChannel::kClearcoat)] = -1;
        sdSpec.proceduralBindings[0]
            .channelNode[static_cast<size_t>(ProceduralChannel::kIridescence)] = -1;
        P32RenderOut outRgb, outSpecCw;
        RenderP32SceneAovs(sdSpec, camFront, RayTraceBackend::kCWBVH8, 24u, 24u, 16u, &outRgb,
                           false, 2);
        RenderP32SceneAovs(sdSpec, camFront, RayTraceBackend::kCWBVH8, 24u, 24u, 16u, &outSpecCw,
                           true, 2);
        TEST_ASSERT(AllFiniteBuffer(outSpecCw.color),
                    "Spectral procedural render produced NaN/Inf");
        const float rgbSpecRmse = ComputeImageRmse(outRgb.color, outSpecCw.color);
        const float rgbSpecSsim = ComputeImageSsim(outRgb.color, outSpecCw.color);
        TEST_ASSERT(rgbSpecRmse < 0.06f && rgbSpecSsim > 0.98f,
                    "RGB vs Spectral procedural render parity failed");
    }

    {
        auto buildInstancedScene = [](const Mat4f& xf) -> SceneData {
            SceneData sd;
            sd.enableSky = true;
            sd.skyIntensity = 1.0f;
            GpuMaterial mat = MakeMatteMaterial(Vec3f(1.0f));
            mat.flags |= kMatFlagProcedural;
            uint32_t matId = sd.AddMaterial(mat);
            GpuProceduralNode chk{};
            chk.type = static_cast<uint32_t>(ProceduralNodeType::kChecker3D);
            chk.coordSpace = 0u;
            chk.scale = 2.5f;
            chk.colorA = Vec3f(0.15f, 0.25f, 0.85f);
            chk.colorB = Vec3f(0.90f, 0.70f, 0.15f);
            sd.proceduralNodes.push_back(chk);
            HostProceduralMaterialBinding b;
            b.matId = matId;
            b.albedoReplace = true;
            b.channelNode[static_cast<size_t>(ProceduralChannel::kAlbedo)] = 0;
            sd.proceduralBindings.push_back(b);

            SceneData tmp;
            tmp.materials = sd.materials;
            AddUvQuadZ(tmp, -1.0f, -1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, matId);
            sd.blasMeshes.push_back(std::move(tmp.mesh));
            sd.instances.push_back(HostInstanceDesc{0u, xf});
            return sd;
        };

        SceneData sdA = buildInstancedScene(Mat4f::Identity());
        CameraParams camA = camFront;
        camA.position = Point3f(0.0f, 0.0f, 3.0f);
        camA.lookAt = Point3f(0.0f, 0.0f, 0.0f);

        Mat4f xfB = Mat4f::Translate(Vec3f(5.0f, -2.5f, 4.0f)) *
                    Mat4f::Rotate(90.0f, Vec3f(0.0f, 1.0f, 0.0f));
        SceneData sdB = buildInstancedScene(xfB);
        CameraParams camB = camFront;
        camB.position = Point3f(8.0f, -2.5f, 4.0f);
        camB.lookAt = Point3f(5.0f, -2.5f, 4.0f);

        P32RenderOut outA_cw, outB_cw, outB_ox;
        RenderP32SceneAovs(sdA, camA, RayTraceBackend::kCWBVH8, 24u, 24u, 2u, &outA_cw);
        RenderP32SceneAovs(sdB, camB, RayTraceBackend::kCWBVH8, 24u, 24u, 2u, &outB_cw);
        RenderP32SceneAovs(sdB, camB, RayTraceBackend::kOptiX, 24u, 24u, 2u, &outB_ox);

        const float prefDiff = ComputeImageRmse(outA_cw.albedo, outB_cw.albedo);
        const float prefOxDiff = ComputeImageRmse(outB_cw.albedo, outB_ox.albedo);
        TEST_ASSERT(prefDiff < 1e-4f && prefOxDiff < 1e-4f,
                    "Instanced object-space Pref procedural albedo drifted under transform");
    }

    {
        SceneData aoSd;
        aoSd.enableSky = true;
        aoSd.skyIntensity = 1.0f;
        GpuMaterial mAo = MakeMatteMaterial(Vec3f(1.0f));
        mAo.flags |= kMatFlagProcedural;
        uint32_t mId = aoSd.AddMaterial(mAo);
        GpuProceduralNode aoNode{};
        aoNode.type = static_cast<uint32_t>(ProceduralNodeType::kAmbientOcclusion);
        aoNode.param0 = 2.5f;
        aoNode.param1 = 1.2f;
        aoNode.colorA = Vec3f(0.05f);
        aoNode.colorB = Vec3f(0.95f);
        aoSd.proceduralNodes.push_back(aoNode);
        HostProceduralMaterialBinding b;
        b.matId = mId;
        b.albedoReplace = true;
        b.channelNode[static_cast<size_t>(ProceduralChannel::kAlbedo)] = 0;
        aoSd.proceduralBindings.push_back(b);

        AddQuad(aoSd, Point3f(-2.0f, 0.0f, -1.5f), Point3f(-2.0f, 0.0f, 1.5f),
                Point3f(-1.2f, 0.0f, 1.5f), Point3f(-1.2f, 0.0f, -1.5f), mId);
        AddQuad(aoSd, Point3f(-1.2f, 0.0f, -1.5f), Point3f(-1.2f, 0.0f, 1.5f),
                Point3f(3.0f, 0.0f, 1.5f), Point3f(3.0f, 0.0f, -1.5f), mId);
        AddQuad(aoSd, Point3f(-2.0f, 0.0f, -4.0f), Point3f(-2.0f, 4.0f, -4.0f),
                Point3f(-2.0f, 4.0f, 4.0f), Point3f(-2.0f, 0.0f, 4.0f), mId);

        CameraParams camAo;
        camAo.position = Point3f(0.2f, 2.8f, 3.2f);
        camAo.lookAt = Point3f(-0.2f, 0.2f, 0.0f);
        camAo.up = Vec3f(0.0f, 1.0f, 0.0f);
        camAo.vfovDeg = 50.0f;

        P32RenderOut aoCw, aoOx;
        RenderP32SceneAovs(aoSd, camAo, RayTraceBackend::kCWBVH8, 32u, 24u, 2u, &aoCw);
        RenderP32SceneAovs(aoSd, camAo, RayTraceBackend::kOptiX, 32u, 24u, 2u, &aoOx);

        const float aoRmse = ComputeImageRmse(aoCw.color, aoOx.color);
        const float aoSsim = ComputeImageSsim(aoCw.color, aoOx.color);
        TEST_ASSERT(aoRmse < 0.005f && aoSsim > 0.998f,
                    "Embree-baked kAmbientOcclusion CWBVH8 vs OptiX parity failed");
        float cornerLum = PxVec3At(aoCw.albedo, 32u, 8u, 15u).x;
        float openLum = PxVec3At(aoCw.albedo, 32u, 26u, 15u).x;
        TEST_ASSERT(
            cornerLum < 0.75f && openLum > cornerLum + 0.12f,
            "kAmbientOcclusion AOV failed to darken interior corner relative to open floor");
    }

    {
        SceneData wideSd;
        wideSd.enableSky = true;
        wideSd.skyIntensity = 1.0f;
        GpuMaterial wMat = MakeMatteMaterial(Vec3f(1.0f));
        wMat.flags |= kMatFlagProcedural;
        uint32_t matId = wideSd.AddMaterial(wMat);

        std::vector<int32_t> chain(10);
        const Vec3f stepC(0.01f, 0.008f, 0.006f);
        GpuProceduralNode s0{};
        s0.type = static_cast<uint32_t>(ProceduralNodeType::kConstant);
        s0.colorA = stepC;
        chain[0] = pushNode(wideSd, s0);
        for (size_t k = 1u; k < 10u; ++k) {
            GpuProceduralNode sk{};
            sk.type = static_cast<uint32_t>(ProceduralNodeType::kMath);
            sk.inputA = chain[k - 1u];
            sk.colorB = stepC;
            sk.mode = 0u;
            chain[k] = pushNode(wideSd, sk);
        }
        int32_t cur = chain[9];
        for (size_t k = 0u; k < 10u; ++k) {
            GpuProceduralNode rk{};
            rk.type = static_cast<uint32_t>(ProceduralNodeType::kMath);
            rk.inputA = cur;
            rk.inputB = chain[k];
            rk.mode = 0u;
            cur = pushNode(wideSd, rk);
        }
        HostProceduralMaterialBinding wb;
        wb.matId = matId;
        wb.albedoReplace = true;
        wb.channelNode[static_cast<size_t>(ProceduralChannel::kAlbedo)] = cur;
        wideSd.proceduralBindings.push_back(wb);
        AddUvQuadZ(wideSd, -2.0f, -2.0f, 2.0f, 2.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, matId);

        P32RenderOut wCw, wOx;
        RenderP32SceneAovs(wideSd, camFront, RayTraceBackend::kCWBVH8, 16u, 16u, 2u, &wCw);
        RenderP32SceneAovs(wideSd, camFront, RayTraceBackend::kOptiX, 16u, 16u, 2u, &wOx);
        TEST_ASSERT(AllFiniteBuffer(wCw.color) && AllFiniteBuffer(wOx.color),
                    "Wide-DAG (>8 live regs) GPU render produced NaN/Inf");
        const Vec3f cPix = PxVec3At(wCw.albedo, 16u, 8u, 8u);
        const Vec3f expected = stepC * 65.0f;
        TEST_ASSERT(std::fabs(cPix.x - expected.x) < 2e-3f &&
                        std::fabs(cPix.y - expected.y) < 2e-3f &&
                        std::fabs(cPix.z - expected.z) < 2e-3f,
                    "Wide-DAG (>8 live regs) GPU scratchSlots albedo value mismatch");
        TEST_ASSERT(ComputeImageRmse(wCw.color, wOx.color) < 0.005f,
                    "Wide-DAG CWBVH8 vs OptiX parity failed");
    }

    {
        SceneData ifcSd;
        ifcSd.enableSky = false;
        GpuMaterial mLight = MakeMatteMaterial(Vec3f(0.0f));
        mLight.flags |= kMatFlagHasExt;
        GpuMaterialExt extL{};
        InitDefaultMaterialExt(&extL);
        extL.emissionColor = Vec3f(12.0f, 11.0f, 10.0f);
        extL.emissionScale = 1.0f;
        uint32_t lightId = ifcSd.AddMaterial(mLight, &extL);

        uint32_t floorId = ifcSd.AddMaterial(MakeMatteMaterial(Vec3f(0.85f)));
        uint32_t glassId =
            ifcSd.AddMaterial(MakeGlassMaterial(Vec3f(1.0f), Vec3f(1.0f), 1.0f, 0.0f, 0.0f));

        GpuMaterial mCut = MakeMatteMaterial(Vec3f(0.8f, 0.2f, 0.2f));
        mCut.flags |= kMatFlagProcedural | kMatFlagAlphaMask;
        mCut.alphaCutoff = 0.5f;
        uint32_t cutId = ifcSd.AddMaterial(mCut);
        GpuProceduralNode cutNode{};
        cutNode.type = static_cast<uint32_t>(ProceduralNodeType::kChecker3D);
        cutNode.mode = 1u;
        cutNode.scale = 2.0f;
        cutNode.colorA = Vec3f(0.0f);
        cutNode.colorB = Vec3f(1.0f);
        ifcSd.proceduralNodes.push_back(cutNode);
        HostProceduralMaterialBinding cb;
        cb.matId = cutId;
        cb.channelNode[static_cast<size_t>(ProceduralChannel::kOpacity)] = 0;
        ifcSd.proceduralBindings.push_back(cb);

        AddUvQuadZ(ifcSd, -2.0f, -2.0f, 2.0f, 2.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f, floorId);
        AddUvQuadZ(ifcSd, -1.2f, -1.2f, 1.2f, 1.2f, 0.5f, 0.0f, 0.0f, 1.0f, 1.0f, cutId);
        AddUvQuadZ(ifcSd, -1.8f, -1.8f, 1.8f, 1.8f, 1.2f, 0.0f, 0.0f, 1.0f, 1.0f, glassId);
        AddQuad(ifcSd, Point3f(-0.4f, -0.4f, 2.5f), Point3f(0.4f, -0.4f, 2.5f),
                Point3f(0.4f, 0.4f, 2.5f), Point3f(-0.4f, 0.4f, 2.5f), lightId);
        RefreshSceneAreaLights(&ifcSd);

        CameraParams camIfc = camFront;
        camIfc.position = Point3f(0.0f, 0.0f, 1.0f);
        camIfc.lookAt = Point3f(0.0f, 0.0f, -1.0f);
        P32RenderOut ifcCw, ifcOx;
        RenderP32SceneAovs(ifcSd, camIfc, RayTraceBackend::kCWBVH8, 24u, 24u, 4u, &ifcCw, false, 4);
        RenderP32SceneAovs(ifcSd, camIfc, RayTraceBackend::kOptiX, 24u, 24u, 4u, &ifcOx, false, 4);
        const float ifcRmse = ComputeImageRmse(ifcCw.color, ifcOx.color);
        const float ifcSsim = ComputeImageSsim(ifcCw.color, ifcOx.color);
        TEST_ASSERT(AllFiniteBuffer(ifcCw.color) && ifcRmse < 0.005f && ifcSsim > 0.998f,
                    "Interface + Procedural Opacity shadow CWBVH8 vs OptiX parity failed");
    }

    {
        SceneData emZeroSd;
        emZeroSd.enableSky = false;
        GpuMaterial emMat = MakeMatteMaterial(Vec3f(0.1f));
        emMat.flags |= kMatFlagProcedural | kMatFlagHasExt;
        GpuMaterialExt emExt{};
        InitDefaultMaterialExt(&emExt);
        emExt.emissionColor = Vec3f(1.0f);
        emExt.emissionScale = 0.0f;
        uint32_t emMatId = emZeroSd.AddMaterial(emMat, &emExt);
        GpuProceduralNode emConst{};
        emConst.type = static_cast<uint32_t>(ProceduralNodeType::kConstant);
        emConst.colorA = Vec3f(10.0f, 6.0f, 2.0f);
        int32_t emNode = pushNode(emZeroSd, emConst);
        HostProceduralMaterialBinding emBind;
        emBind.matId = emMatId;
        emBind.channelNode[static_cast<size_t>(ProceduralChannel::kEmission)] = emNode;
        emZeroSd.proceduralBindings.push_back(emBind);
        AddUvQuadZ(emZeroSd, -2.0f, -2.0f, 2.0f, 2.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, emMatId);

        P32RenderOut emOutCw, emOutOx;
        RenderP32SceneAovs(emZeroSd, camFront, RayTraceBackend::kCWBVH8, 16u, 16u, 2u, &emOutCw);
        RenderP32SceneAovs(emZeroSd, camFront, RayTraceBackend::kOptiX, 16u, 16u, 2u, &emOutOx);
        const Vec3f emPixCw = PxVec3At(emOutCw.color, 16u, 8u, 8u);
        const Vec3f emPixOx = PxVec3At(emOutOx.color, 16u, 8u, 8u);
        TEST_ASSERT(Luminance(emPixCw) < 1e-5f && Luminance(emPixOx) < 1e-5f,
                    "emissionScale == 0.0f failed to keep procedural emission zeroed");

        SceneData mirSd;
        mirSd.enableSky = true;
        mirSd.skyIntensity = 1.0f;
        GpuMaterial mirMat = MakeMirrorMaterial(Vec3f(1.0f));
        mirMat.flags |= kMatFlagProcedural;
        uint32_t mirMatId = mirSd.AddMaterial(mirMat);
        GpuProceduralNode mirCol{};
        mirCol.type = static_cast<uint32_t>(ProceduralNodeType::kConstant);
        mirCol.colorA = Vec3f(0.10f, 0.85f, 0.20f);
        int32_t mirNode = pushNode(mirSd, mirCol);
        HostProceduralMaterialBinding mirBind;
        mirBind.matId = mirMatId;
        mirBind.albedoReplace = true;
        mirBind.channelNode[static_cast<size_t>(ProceduralChannel::kAlbedo)] = mirNode;
        mirSd.proceduralBindings.push_back(mirBind);
        AddUvQuadZ(mirSd, -2.0f, -2.0f, 2.0f, 2.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, mirMatId);

        P32RenderOut mirOutCw, mirOutOx;
        RenderP32SceneAovs(mirSd, camFront, RayTraceBackend::kCWBVH8, 16u, 16u, 2u, &mirOutCw);
        RenderP32SceneAovs(mirSd, camFront, RayTraceBackend::kOptiX, 16u, 16u, 2u, &mirOutOx);
        const Vec3f mirAlbCw = PxVec3At(mirOutCw.albedo, 16u, 8u, 8u);
        const Vec3f mirColCw = PxVec3At(mirOutCw.color, 16u, 8u, 8u);
        const Vec3f mirAlbOx = PxVec3At(mirOutOx.albedo, 16u, 8u, 8u);
        const Vec3f mirColOx = PxVec3At(mirOutOx.color, 16u, 8u, 8u);
        TEST_ASSERT(mirAlbCw.y > 0.75f && mirAlbCw.x < 0.20f && mirColCw.y > mirColCw.x * 2.5f &&
                        mirAlbOx.y > 0.75f && mirColOx.y > mirColOx.x * 2.5f,
                    "kMirror procedural albedo failed to drive reflectance and primary AOV");

        SceneData mixSd;
        mixSd.enableSky = true;
        mixSd.skyIntensity = 1.0f;

        uint32_t childRedId = mixSd.AddMaterial(MakeMatteMaterial(Vec3f(0.9f, 0.05f, 0.05f)));
        GpuMaterial childProc = MakeMatteMaterial(Vec3f(1.0f));
        childProc.flags |= kMatFlagProcedural;
        uint32_t childProcId = mixSd.AddMaterial(childProc);

        GpuMaterial mixMat = MakeMixMaterial(Vec3f(0.5f));
        GpuMaterialExt mixExt{};
        InitDefaultMaterialExt(&mixExt);
        mixExt.mixAmount = 1.0f;
        mixExt.mixMatId0 = childRedId;
        mixExt.mixMatId1 = childProcId;
        uint32_t mixMatId = mixSd.AddMaterial(mixMat, &mixExt);

        GpuProceduralNode mixAlb{};
        mixAlb.type = static_cast<uint32_t>(ProceduralNodeType::kChecker3D);
        mixAlb.coordSpace = 0u;
        mixAlb.scale = 1.0f;
        mixAlb.offset = Vec3f(0.0f, 0.0f, 0.5f);
        mixAlb.colorA = Vec3f(0.10f, 0.85f, 0.25f);
        mixAlb.colorB = Vec3f(0.12f, 0.35f, 0.88f);
        int32_t nMixAlb = pushNode(mixSd, mixAlb);
        GpuProceduralNode mixNorm{};
        mixNorm.type = static_cast<uint32_t>(ProceduralNodeType::kConstant);
        mixNorm.colorA = Vec3f(0.45f, 0.0f, 0.893f);
        int32_t nMixNorm = pushNode(mixSd, mixNorm);

        HostProceduralMaterialBinding mixChildBind;
        mixChildBind.matId = childProcId;
        mixChildBind.albedoReplace = true;
        mixChildBind.channelNode[static_cast<size_t>(ProceduralChannel::kAlbedo)] = nMixAlb;
        mixChildBind.channelNode[static_cast<size_t>(ProceduralChannel::kNormal)] = nMixNorm;
        mixSd.proceduralBindings.push_back(mixChildBind);

        SceneData mixBlasTmp;
        mixBlasTmp.materials = mixSd.materials;
        AddUvQuadZ(mixBlasTmp, -2.0f, -2.0f, 2.0f, 2.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, mixMatId);
        mixSd.blasMeshes.push_back(std::move(mixBlasTmp.mesh));
        mixSd.instances.push_back(HostInstanceDesc{0u, Mat4f::Translate(Vec3f(0.5f, 0.0f, 0.0f))});

        CameraParams camMix = camFront;
        camMix.position = Point3f(0.5f, 0.0f, 3.6f);
        camMix.lookAt = Point3f(0.5f, 0.0f, 0.0f);

        P32RenderOut mixOutCw, mixOutOx;
        RenderP32SceneAovs(mixSd, camMix, RayTraceBackend::kCWBVH8, 16u, 16u, 2u, &mixOutCw);
        RenderP32SceneAovs(mixSd, camMix, RayTraceBackend::kOptiX, 16u, 16u, 2u, &mixOutOx);
        const Vec3f mixAlbLeft = PxVec3At(mixOutCw.albedo, 16u, 5u, 6u);
        const Vec3f mixAlbRight = PxVec3At(mixOutCw.albedo, 16u, 10u, 6u);
        const Vec3f mixNormCw = PxVec3At(mixOutCw.normal, 16u, 10u, 6u);
        const Vec3f mixAlbLeftOx = PxVec3At(mixOutOx.albedo, 16u, 5u, 6u);
        const Vec3f mixAlbRightOx = PxVec3At(mixOutOx.albedo, 16u, 10u, 6u);
        const Vec3f mixNormOx = PxVec3At(mixOutOx.normal, 16u, 10u, 6u);
        const float mixRmse = ComputeImageRmse(mixOutCw.color, mixOutOx.color);
        const bool mixOk =
            (mixAlbLeft.y > 0.70f && mixAlbLeft.x < 0.25f && mixAlbRight.z > 0.75f &&
             mixAlbRight.x < 0.25f && std::fabs(mixNormCw.x) > 0.25f && mixAlbLeftOx.y > 0.70f &&
             mixAlbRightOx.z > 0.75f && std::fabs(mixNormOx.x) > 0.25f && mixRmse < 0.005f);
        if (!mixOk) {
            std::printf("  [6c diag] albL=(%.3f,%.3f,%.3f) albR=(%.3f,%.3f,%.3f) "
                        "nCw=(%.3f,%.3f,%.3f) nOx=(%.3f,%.3f,%.3f) rmse=%.5f\n",
                        mixAlbLeft.x, mixAlbLeft.y, mixAlbLeft.z, mixAlbRight.x, mixAlbRight.y,
                        mixAlbRight.z, mixNormCw.x, mixNormCw.y, mixNormCw.z, mixNormOx.x,
                        mixNormOx.y, mixNormOx.z, mixRmse);
        }
        TEST_ASSERT(mixOk, "kMix -> procedural child failed to resolve procResolved/nsOct/parity");
    }

    std::printf("[PASS] TestP32ProceduralGraphGpuOracle\n");
    return true;
#endif
}

bool TestP32LoaderProceduralRenderGpuOracle() {
#if !defined(PBRT_HAS_OPTIX)
    TEST_ASSERT(false, "P3.2 loader procedural GPU oracle requires PBRT_HAS_OPTIX");
    return false;
#else
    const std::filesystem::path tmpDir = std::filesystem::temp_directory_path();
    auto writeSolidPng = [](const std::string& path, uint32_t w, uint32_t h, uint8_t r, uint8_t g,
                            uint8_t b, uint8_t a) {
        std::vector<uint8_t> px(static_cast<size_t>(w) * h * 4u);
        for (size_t i = 0u; i < static_cast<size_t>(w) * h; ++i) {
            px[i * 4u + 0u] = r;
            px[i * 4u + 1u] = g;
            px[i * 4u + 2u] = b;
            px[i * 4u + 3u] = a;
        }
        return SavePNG(path, w, h, px.data());
    };

    const std::string udim1001 = (tmpDir / "p32_gpu_l4_udim.1001.png").string();
    const std::string udim1002 = (tmpDir / "p32_gpu_l4_udim.1002.png").string();
    const std::string normPng = (tmpDir / "p32_gpu_l4_norm.png").string();
    TempFileGuard gU1(udim1001);
    TempFileGuard gU2(udim1002);
    TempFileGuard gNorm(normPng);

    TEST_ASSERT(writeSolidPng(udim1001, 4u, 4u, 235u, 65u, 15u, 255u) &&
                    writeSolidPng(udim1002, 4u, 4u, 15u, 70u, 235u, 255u) &&
                    writeSolidPng(normPng, 4u, 4u, 215u, 145u, 210u, 255u),
                "SavePNG failed for P32 GPU loader test textures");

    CameraParams cam{};
    cam.position = Point3f(0.0f, 0.0f, 2.2f);
    cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 55.0f;

    constexpr uint32_t kW = 48u;
    constexpr uint32_t kH = 24u;
    constexpr uint32_t kSpp = 4u;

    const std::string pbrtPath = (tmpDir / "p32_gpu_l4_pbrt.pbrt").string();
    TempFileGuard gPbrt(pbrtPath);
    {
        std::ofstream pf(pbrtPath);
        pf << "WorldBegin\n"
           << "Texture \"udim_tex\" \"spectrum\" \"imagemap\" \"string filename\" [ "
              "\"p32_gpu_l4_udim.<UDIM>.png\" ] \"string wrap\" [ \"mirror\" ] "
              "\"string filter\" [ \"point\" ]\n"
           << "Texture \"fbm_tex\" \"spectrum\" \"fbm\" \"integer octaves\" [ 3 ] "
              "\"float roughness\" [ 0.5 ]\n"
           << "Texture \"mix_alb\" \"spectrum\" \"mix\" \"texture tex1\" \"udim_tex\" "
              "\"texture tex2\" \"fbm_tex\" \"float amount\" [ 0.15 ]\n"
           << "Texture \"dots_r\" \"float\" \"dots\" \"float inside\" [ 0.1 ] "
              "\"float outside\" [ 0.85 ] \"float uscale\" [ 4.0 ] \"float vscale\" [ 2.0 ]\n"
           << "Texture \"norm_t\" \"spectrum\" \"imagemap\" \"string filename\" [ "
              "\"p32_gpu_l4_norm.png\" ]\n"
           << "Texture \"alpha_c\" \"float\" \"checkerboard\" \"integer dimension\" [ 2 ] "
              "\"float tex1\" [ 0.0 ] \"float tex2\" [ 1.0 ] \"float uscale\" [ 2.0 ] "
              "\"float vscale\" [ 1.0 ]\n"
           << "Material \"disney\" \"texture color\" \"mix_alb\" \"texture roughness\" \"dots_r\" "
              "\"float metallic\" [ 0.1 ] \"texture normalmap\" \"norm_t\" "
              "\"texture alpha\" \"alpha_c\"\n"
           << "Shape \"trianglemesh\" \"point P\" [ -1.5 -0.75 0  1.5 -0.75 0  1.5 0.75 0  -1.5 "
              "0.75 0 ] \"float st\" [ 0 0  2 0  2 1  0 1 ] \"integer indices\" [ 0 1 2  0 2 3 ]\n"
           << "Material \"matte\" \"rgb Kd\" [ 0.1 0.85 0.15 ]\n"
           << "Shape \"trianglemesh\" \"point P\" [ -3 -2 -1  3 -2 -1  3 2 -1  -3 2 -1 ] "
              "\"float st\" [ 0 0  1 0  1 1  0 1 ] \"integer indices\" [ 0 1 2  0 2 3 ]\n"
           << "AttributeBegin\n"
           << "AreaLightSource \"diffuse\" \"rgb L\" [ 18 18 18 ]\n"
           << "Material \"matte\" \"rgb Kd\" [ 0 0 0 ]\n"
           << "Shape \"trianglemesh\" \"point P\" [ -1 -1 2.6  1 -1 2.6  1 1 2.6  -1 1 2.6 ] "
              "\"integer indices\" [ 0 1 2  0 2 3 ]\n"
           << "AttributeEnd\n"
           << "WorldEnd\n";
    }

    {
        SceneData pbrtSc;
        TEST_ASSERT(LoadSceneFromFile(pbrtPath, &pbrtSc),
                    "Failed to load P32 GPU PBRT procedural scene");
        P32RenderOut cw, ox;
        RenderP32SceneAovs(pbrtSc, cam, RayTraceBackend::kCWBVH8, kW, kH, kSpp, &cw);
        RenderP32SceneAovs(pbrtSc, cam, RayTraceBackend::kOptiX, kW, kH, kSpp, &ox);

        const float rmse = ComputeImageRmse(cw.color, ox.color);
        const float ssim = ComputeImageSsim(cw.color, ox.color);
        const float albRmse = ComputeImageRmse(cw.albedo, ox.albedo);
        TEST_ASSERT(AllFiniteBuffer(cw.color) && AllFiniteBuffer(cw.albedo) &&
                        AllFiniteBuffer(cw.normal) && rmse < 0.005f && ssim > 0.998f &&
                        albRmse < 0.005f,
                    "PBRT procedural/UDIM/cutout CWBVH8 vs OptiX parity failed");

        const Vec3f leftAlb = PxVec3At(cw.albedo, kW, 14u, 12u);
        const Vec3f holeAlb = PxVec3At(cw.albedo, kW, 20u, 12u);
        const Vec3f rightAlb = PxVec3At(cw.albedo, kW, 27u, 12u);
        const Vec3f solidNorm = PxVec3At(cw.normal, kW, 14u, 12u);
        TEST_ASSERT(holeAlb.y > 0.55f && holeAlb.x < 0.25f,
                    "PBRT alpha cutout hole did not reveal green backdrop");
        TEST_ASSERT(leftAlb.x > rightAlb.x + 0.25f && rightAlb.z > leftAlb.z + 0.25f,
                    "PBRT UDIM 1001 vs 1002 albedo contrast missing");
        TEST_ASSERT(std::fabs(solidNorm.x) > 0.1f,
                    "PBRT Toksvig normalmap did not perturb primary AOV normal");
    }

    const std::string mtlxPath = (tmpDir / "p32_gpu_l4_mat.mtlx").string();
    TempFileGuard gMtlx(mtlxPath);
    {
        std::ofstream mf(mtlxPath);
        mf << "<?xml version=\"1.0\"?>\n"
           << "<materialx version=\"1.38\">\n"
           << "  <nodegraph name=\"NG\">\n"
           << "    <position name=\"pos\" type=\"vector3\" />\n"
           << "    <texcoord name=\"uv\" type=\"vector2\" />\n"
           << "    <fractal3d name=\"f3d\" type=\"float\">\n"
           << "      <input name=\"position\" type=\"vector3\" nodename=\"pos\" />\n"
           << "      <input name=\"octaves\" type=\"integer\" value=\"3\" />\n"
           << "    </fractal3d>\n"
           << "    <ramplr name=\"ramp\" type=\"color3\">\n"
           << "      <input name=\"texcoord\" type=\"vector2\" nodename=\"uv\" />\n"
           << "      <input name=\"valuel\" type=\"color3\" value=\"0.15, 0.2, 0.9\" />\n"
           << "      <input name=\"valuer\" type=\"color3\" value=\"0.9, 0.2, 0.15\" />\n"
           << "    </ramplr>\n"
           << "    <image name=\"udimImg\" type=\"color3\">\n"
           << "      <input name=\"file\" type=\"filename\" "
              "value=\"p32_gpu_l4_udim.&lt;UDIM&gt;.png\" />\n"
           << "      <input name=\"uaddressmode\" type=\"string\" value=\"mirror\" />\n"
           << "      <input name=\"vaddressmode\" type=\"string\" value=\"clamp\" />\n"
           << "      <input name=\"filtertype\" type=\"string\" value=\"closest\" />\n"
           << "    </image>\n"
           << "    <mix name=\"albMix\" type=\"color3\">\n"
           << "      <input name=\"fg\" type=\"color3\" nodename=\"udimImg\" />\n"
           << "      <input name=\"bg\" type=\"color3\" nodename=\"ramp\" />\n"
           << "      <input name=\"mix\" type=\"float\" value=\"0.75\" />\n"
           << "    </mix>\n"
           << "    <normalmap name=\"nrm\">\n"
           << "      <input name=\"in\" type=\"vector3\" nodename=\"nrmImg\" />\n"
           << "    </normalmap>\n"
           << "    <image name=\"nrmImg\" type=\"vector3\">\n"
           << "      <input name=\"file\" type=\"filename\" value=\"p32_gpu_l4_norm.png\" />\n"
           << "    </image>\n"
           << "    <output name=\"outAlb\" type=\"color3\" nodename=\"albMix\" />\n"
           << "    <output name=\"outRough\" type=\"float\" nodename=\"f3d\" />\n"
           << "    <output name=\"outNrm\" type=\"vector3\" nodename=\"nrm\" />\n"
           << "  </nodegraph>\n"
           << "  <open_pbr_surface name=\"Surf\" type=\"surfaceshader\">\n"
           << "    <input name=\"base_color\" type=\"color3\" nodegraph=\"NG\" output=\"outAlb\" "
              "/>\n"
           << "    <input name=\"specular_roughness\" type=\"float\" nodegraph=\"NG\" "
              "output=\"outRough\" />\n"
           << "    <input name=\"normal\" type=\"vector3\" nodegraph=\"NG\" output=\"outNrm\" />\n"
           << "  </open_pbr_surface>\n"
           << "  <displacement name=\"Disp\" type=\"displacementshader\">\n"
           << "    <input name=\"displacement\" type=\"float\" nodegraph=\"NG\" "
              "output=\"outRough\" />\n"
           << "    <input name=\"scale\" type=\"float\" value=\"0.12\" />\n"
           << "  </displacement>\n"
           << "  <surfacematerial name=\"Mat\" type=\"material\">\n"
           << "    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"Surf\" />\n"
           << "    <input name=\"displacementshader\" type=\"displacementshader\" "
              "nodename=\"Disp\" />\n"
           << "  </surfacematerial>\n"
           << "</materialx>\n";
    }

    {
        SceneData mtlxSc;
        MaterialXResult mres;
        TEST_ASSERT(LoadMaterialXFile(mtlxPath, &mres), "LoadMaterialXFile failed for GPU oracle");
        const uint32_t mId = AppendMaterialXResult(&mtlxSc, mres);
        const uint32_t lightId =
            mtlxSc.AddMaterial(MakePrincipledMaterial(Vec3f(0.0f), 0.0f, 0.5f));
        AddUvQuadZ(mtlxSc, -1.5f, -0.75f, 1.5f, 0.75f, 0.0f, 0.0f, 0.0f, 2.0f, 1.0f, mId);
        DisplacementOptions dispOpts;
        dispOpts.scale = mres.displacement.scale;
        dispOpts.midlevel = mres.displacement.midlevel;
        dispOpts.recomputeNormals = true;
        DisplaceMeshProcedural(&mtlxSc.mesh, mtlxSc, dispOpts, mId);
        AddUvQuadZ(mtlxSc, -1.0f, -1.0f, 1.0f, 1.0f, 2.6f, 0.0f, 0.0f, 1.0f, 1.0f, lightId,
                   Vec3f(18.0f));
        RefreshSceneAreaLights(&mtlxSc);

        P32RenderOut cw, ox;
        RenderP32SceneAovs(mtlxSc, cam, RayTraceBackend::kCWBVH8, kW, kH, kSpp, &cw);
        RenderP32SceneAovs(mtlxSc, cam, RayTraceBackend::kOptiX, kW, kH, kSpp, &ox);

        const float rmse = ComputeImageRmse(cw.color, ox.color);
        const float ssim = ComputeImageSsim(cw.color, ox.color);
        TEST_ASSERT(AllFiniteBuffer(cw.color) && rmse < 0.005f && ssim > 0.998f,
                    "MaterialX procedural/UDIM/displacement CWBVH8 vs OptiX parity failed");
        const Vec3f leftAlb = PxVec3At(cw.albedo, kW, 14u, 12u);
        const Vec3f rightAlb = PxVec3At(cw.albedo, kW, 34u, 12u);
        TEST_ASSERT(leftAlb.x > rightAlb.x + 0.15f && rightAlb.z > leftAlb.z + 0.15f,
                    "MaterialX GPU UDIM/ramp albedo contrast missing");
    }

    const std::string usdPath = (tmpDir / "p32_gpu_l4_scene.usda").string();
    TempFileGuard gUsd(usdPath);
    {
        std::ofstream uf(usdPath);
        uf << "#usda 1.0\n"
           << "def Material \"UsdMat\" {\n"
           << "    token outputs:surface.connect = </UsdMat/Surf.outputs:surface>\n"
           << "    def Shader \"Surf\" {\n"
           << "        uniform token info:id = \"UsdPreviewSurface\"\n"
           << "        color3f inputs:diffuseColor.connect = </UsdMat/MixAlb.outputs:out>\n"
           << "        float inputs:roughness.connect = </UsdMat/Fbm.outputs:out>\n"
           << "        float inputs:metallic = 0.0\n"
           << "        normal3f inputs:normal.connect = </UsdMat/NormTex.outputs:rgb>\n"
           << "        float inputs:opacity.connect = </UsdMat/CutRamp.outputs:out>\n"
           << "        float inputs:opacityThreshold = 0.5\n"
           << "    }\n"
           << "    def Shader \"PrimUV\" {\n"
           << "        uniform token info:id = \"UsdPrimvarReader_float2\"\n"
           << "    }\n"
           << "    def Shader \"XformUV\" {\n"
           << "        uniform token info:id = \"UsdTransform2d\"\n"
           << "        float2 inputs:in.connect = </UsdMat/PrimUV.outputs:result>\n"
           << "        float2 inputs:scale = (1.0, 1.0)\n"
           << "        float inputs:rotation = 0.0\n"
           << "        float2 inputs:translation = (0.0, 0.0)\n"
           << "    }\n"
           << "    def Shader \"UdimTex\" {\n"
           << "        uniform token info:id = \"UsdUVTexture\"\n"
           << "        asset inputs:file = @p32_gpu_l4_udim.<UDIM>.png@\n"
           << "        token inputs:wrapS = \"mirror\"\n"
           << "        token inputs:wrapT = \"clamp\"\n"
           << "        token inputs:filtertype = \"closest\"\n"
           << "        float2 inputs:st.connect = </UsdMat/XformUV.outputs:result>\n"
           << "    }\n"
           << "    def Shader \"NormTex\" {\n"
           << "        uniform token info:id = \"UsdUVTexture\"\n"
           << "        asset inputs:file = @p32_gpu_l4_norm.png@\n"
           << "        token inputs:sourceColorSpace = \"raw\"\n"
           << "        float4 inputs:scale = (2, 2, 2, 1)\n"
           << "        float4 inputs:bias = (-1, -1, -1, 0)\n"
           << "    }\n"
           << "    def Shader \"Fbm\" {\n"
           << "        uniform token info:id = \"ND_fractal3d_float\"\n"
           << "        int inputs:octaves = 3\n"
           << "    }\n"
           << "    def Shader \"CutRamp\" {\n"
           << "        uniform token info:id = \"ND_ramplr_float\"\n"
           << "        float inputs:valuel = 0.0\n"
           << "        float inputs:valuer = 1.0\n"
           << "    }\n"
           << "    def Shader \"MixAlb\" {\n"
           << "        uniform token info:id = \"ND_mix_color3\"\n"
           << "        color3f inputs:fg.connect = </UsdMat/UdimTex.outputs:rgb>\n"
           << "        color3f inputs:bg = (0.1, 0.1, 0.1)\n"
           << "        float inputs:mix = 0.9\n"
           << "    }\n"
           << "}\n"
           << "def Material \"BackMat\" {\n"
           << "    token outputs:surface.connect = </BackMat/S.outputs:surface>\n"
           << "    def Shader \"S\" {\n"
           << "        uniform token info:id = \"UsdPreviewSurface\"\n"
           << "        color3f inputs:diffuseColor = (0.1, 0.85, 0.15)\n"
           << "        float inputs:roughness = 0.8\n"
           << "    }\n"
           << "}\n"
           << "def Material \"MtlxMat\" {\n"
           << "    asset mtlx:sourceAsset = @p32_gpu_l4_mat.mtlx@\n"
           << "}\n"
           << "def Mesh \"FrontQuad\" {\n"
           << "    rel material:binding = </UsdMat>\n"
           << "    point3f[] points = [(-1.5, -0.75, 0), (0.6, -0.75, 0), (0.6, 0.75, 0), (-1.5, "
              "0.75, 0)]\n"
           << "    int[] faceVertexCounts = [4]\n"
           << "    int[] faceVertexIndices = [0, 1, 2, 3]\n"
           << "    float2[] primvars:st = [(0, 0), (2, 0), (2, 1), (0, 1)]\n"
           << "}\n"
           << "def Mesh \"RightMtlxQuad\" {\n"
           << "    rel material:binding = </MtlxMat>\n"
           << "    point3f[] points = [(0.7, -0.75, 0), (1.6, -0.75, 0), (1.6, 0.75, 0), (0.7, "
              "0.75, 0)]\n"
           << "    int[] faceVertexCounts = [4]\n"
           << "    int[] faceVertexIndices = [0, 1, 2, 3]\n"
           << "    float2[] primvars:st = [(0, 0), (2, 0), (2, 1), (0, 1)]\n"
           << "}\n"
           << "def Mesh \"BackdropQuad\" {\n"
           << "    rel material:binding = </BackMat>\n"
           << "    point3f[] points = [(-3, -2, -1), (3, -2, -1), (3, 2, -1), (-3, 2, -1)]\n"
           << "    int[] faceVertexCounts = [4]\n"
           << "    int[] faceVertexIndices = [0, 1, 2, 3]\n"
           << "}\n"
           << "def RectLight \"KeyLight\" {\n"
           << "    float inputs:intensity = 18.0\n"
           << "    float inputs:width = 2.0\n"
           << "    float inputs:height = 2.0\n"
           << "    double3 xformOp:translate = (0, 0, 2.6)\n"
           << "    uniform token[] xformOpOrder = [\"xformOp:translate\"]\n"
           << "}\n";
    }

    {
        SceneData usdSc;
        TEST_ASSERT(LoadSceneFromFile(usdPath, &usdSc), "Failed to load P32 GPU USDA scene");
        P32RenderOut cw, ox;
        RenderP32SceneAovs(usdSc, cam, RayTraceBackend::kCWBVH8, kW, kH, kSpp, &cw);
        RenderP32SceneAovs(usdSc, cam, RayTraceBackend::kOptiX, kW, kH, kSpp, &ox);

        const float rmse = ComputeImageRmse(cw.color, ox.color);
        const float ssim = ComputeImageSsim(cw.color, ox.color);
        TEST_ASSERT(AllFiniteBuffer(cw.color) && AllFiniteBuffer(cw.albedo) &&
                        AllFiniteBuffer(cw.normal) && rmse < 0.005f && ssim > 0.998f,
                    "USD procedural/UDIM/mtlx-ref CWBVH8 vs OptiX parity failed");

        const Vec3f holeAlb = PxVec3At(cw.albedo, kW, 12u, 12u);
        const Vec3f u1001Alb = PxVec3At(cw.albedo, kW, 18u, 12u);
        const Vec3f u1002Alb = PxVec3At(cw.albedo, kW, 26u, 12u);
        const Vec3f mtlxAlb = PxVec3At(cw.albedo, kW, 37u, 12u);
        const Vec3f usdNorm = PxVec3At(cw.normal, kW, 20u, 12u);
        TEST_ASSERT(holeAlb.y > 0.55f && holeAlb.x < 0.25f,
                    "USD ND_ramplr opacity cutout did not reveal green backdrop");
        TEST_ASSERT(u1001Alb.x > u1002Alb.x + 0.2f && u1002Alb.z > u1001Alb.z + 0.2f,
                    "USD UDIM 1001 vs 1002 contrast missing");
        TEST_ASSERT(Luminance(mtlxAlb) > 0.05f && std::fabs(usdNorm.x) > 0.1f,
                    "USD .mtlx quad or Toksvig normal output invalid");
    }

    std::printf("[PASS] TestP32LoaderProceduralRenderGpuOracle\n");
    return true;
#endif
}

bool TestP33SceneLoadersRenderGpuOracle() {
#if !defined(PBRT_HAS_OPTIX)
    TEST_ASSERT(false, "P3.3 scene loaders GPU render oracle requires PBRT_HAS_OPTIX");
    return false;
#else
    TEST_ASSERT(OptixBackend::IsAvailable(),
                "OptiX runtime must be available for TestP33SceneLoadersRenderGpuOracle");

    struct ScopedTempDir {
        std::filesystem::path dir;
        explicit ScopedTempDir(std::filesystem::path p) : dir(std::move(p)) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
            std::filesystem::create_directories(dir, ec);
        }
        ~ScopedTempDir() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
        ScopedTempDir(const ScopedTempDir&) = delete;
        ScopedTempDir& operator=(const ScopedTempDir&) = delete;
    };

    const ScopedTempDir tmp(std::filesystem::temp_directory_path() / "momonga_p33_gpu_oracle");
    const TempFileGuard rootGuardMarker((tmp.dir / "marker.tmp").string());
    const std::filesystem::path& workDir = tmp.dir;

    auto writeText = [](const std::filesystem::path& p, const std::string& s) -> bool {
        std::ofstream ofs(p, std::ios::binary);
        if (!ofs) return false;
        ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
        return static_cast<bool>(ofs);
    };
    auto writeBin = [](const std::filesystem::path& p, const void* data, size_t nbytes) -> bool {
        std::ofstream ofs(p, std::ios::binary);
        if (!ofs) return false;
        ofs.write(static_cast<const char*>(data), static_cast<std::streamsize>(nbytes));
        return static_cast<bool>(ofs);
    };
    auto writePng = [](const std::filesystem::path& p, uint32_t w, uint32_t h,
                       const std::vector<uint8_t>& rgba) -> bool {
        return SavePNG(p.string(), w, h, rgba.data());
    };
    auto writeTga = [](const std::filesystem::path& p, uint16_t w, uint16_t h,
                       const std::vector<uint8_t>& rgba) -> bool {
        uint8_t hdr[18]{};
        hdr[2] = 2u;
        hdr[12] = static_cast<uint8_t>(w & 0xFFu);
        hdr[13] = static_cast<uint8_t>((w >> 8u) & 0xFFu);
        hdr[14] = static_cast<uint8_t>(h & 0xFFu);
        hdr[15] = static_cast<uint8_t>((h >> 8u) & 0xFFu);
        hdr[16] = 32u;
        hdr[17] = 0x28u;
        std::ofstream ofs(p, std::ios::binary);
        if (!ofs) return false;
        ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        for (size_t i = 0u; i + 3u < rgba.size(); i += 4u) {
            const uint8_t bgra[4] = {rgba[i + 2u], rgba[i + 1u], rgba[i], rgba[i + 3u]};
            ofs.write(reinterpret_cast<const char*>(bgra), 4);
        }
        return static_cast<bool>(ofs);
    };

    constexpr uint32_t kW = 48u;
    constexpr uint32_t kH = 24u;
    WavefrontIntegrator integ;
    integ.Initialize(kW, kH);

    auto render = [&](const SceneData& sd, const CameraParams& cam, RayTraceBackend backend,
                      uint32_t spp, P32RenderOut* out, bool enableSpectral = false,
                      int maxDepth = 3) {
        SceneResource res;
        res.Build(sd, 0u, "", backend);
        integ.ResetFilm();
        RenderSettings settings{};
        settings.maxDepth = maxDepth;
        settings.sortRays = false;
        settings.enableSpectral = enableSpectral;
        integ.RenderSamples(res, cam, settings, spp);
        integ.ResolveAOVs();
        out->color = integ.Film().linearColor.DownloadVector();
        out->albedo = integ.Film().linearAlbedo.DownloadVector();
        out->normal = integ.Film().linearNormal.DownloadVector();
    };

    auto meanLuminance = [](const std::vector<float>& rgb) -> float {
        const size_t n = rgb.size() / 3u;
        double sum = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            sum +=
                0.2126 * rgb[i * 3u + 0u] + 0.7152 * rgb[i * 3u + 1u] + 0.0722 * rgb[i * 3u + 2u];
        }
        return (n > 0u) ? static_cast<float>(sum / static_cast<double>(n)) : 0.0f;
    };

    auto renderParityPair = [&](const SceneData& sd, const CameraParams& cam, uint32_t spp,
                                int maxDepth, const char* label, P32RenderOut* outCw,
                                P32RenderOut* outOx, float* outRmse, float* outSsim,
                                float* outLum) -> bool {
        render(sd, cam, RayTraceBackend::kCWBVH8, spp, outCw, false, maxDepth);
        render(sd, cam, RayTraceBackend::kOptiX, spp, outOx, false, maxDepth);
        TEST_ASSERT(AllFiniteBuffer(outCw->color) && AllFiniteBuffer(outCw->albedo) &&
                        AllFiniteBuffer(outCw->normal) && AllFiniteBuffer(outOx->color),
                    "Non-finite pixel in P3.3 GPU render oracle");
        *outRmse = ComputeImageRmse(outCw->color, outOx->color);
        *outSsim = ComputeImageSsim(outCw->color, outOx->color);
        *outLum = meanLuminance(outCw->color);
        if (*outRmse >= 0.015f || *outSsim <= 0.995f) {
            std::fprintf(stderr, "FAIL [%s] CWBVH8 vs OptiX parity rmse=%.5f ssim=%.5f\n", label,
                         *outRmse, *outSsim);
            return false;
        }
        return true;
    };

    CameraParams camFront{};
    camFront.position = Point3f(0.0f, 0.0f, 3.0f);
    camFront.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    camFront.up = Vec3f(0.0f, 1.0f, 0.0f);
    camFront.vfovDeg = 50.0f;

    float gltfUnlitRmse = 0.0f, gltfVarARmse = 0.0f, gltfDtRmse = 0.0f;
    float gltfVarASsim = 0.0f, gltfVariantSsim = 0.0f, gltfDtRatio = 0.0f;
    {
        const std::filesystem::path quadTexPath = workDir / "gltf_quad.png";
        const std::filesystem::path occTexPath = workDir / "gltf_occ.png";
        const std::filesystem::path binPath = workDir / "gltf_geom.bin";
        const std::filesystem::path gltfPath = workDir / "p33_features.gltf";
        const TempFileGuard gQ(quadTexPath.string()), gO(occTexPath.string()), gB(binPath.string()),
            gG(gltfPath.string());

        TEST_ASSERT(writePng(quadTexPath, 2u, 2u,
                             {
                                 255u,
                                 0u,
                                 0u,
                                 255u,
                                 0u,
                                 255u,
                                 0u,
                                 255u,
                                 0u,
                                 0u,
                                 255u,
                                 255u,
                                 255u,
                                 255u,
                                 0u,
                                 255u,
                             }),
                    "write gltf_quad.png");
        TEST_ASSERT(writePng(occTexPath, 2u, 2u,
                             {
                                 51u,
                                 51u,
                                 51u,
                                 255u,
                                 51u,
                                 51u,
                                 51u,
                                 255u,
                                 51u,
                                 51u,
                                 51u,
                                 255u,
                                 51u,
                                 51u,
                                 51u,
                                 255u,
                             }),
                    "write gltf_occ.png");

        struct GltfVert {
            float p[3];
            float uv0[2];
            float uv1[2];
            float col[4];
        };
        std::vector<GltfVert> verts;
        std::vector<uint16_t> idx;
        auto pushQuad = [&](float x0, float y0, float x1, float y1, const float uv0[2],
                            const float uv1[2], const float col[4]) {
            const uint16_t base = static_cast<uint16_t>(verts.size());
            const float xs[4] = {x0, x1, x1, x0};
            const float ys[4] = {y0, y0, y1, y1};
            for (int k = 0; k < 4; ++k) {
                GltfVert v{};
                v.p[0] = xs[k];
                v.p[1] = ys[k];
                v.p[2] = 0.0f;
                v.uv0[0] = uv0[0];
                v.uv0[1] = uv0[1];
                v.uv1[0] = uv1[0];
                v.uv1[1] = uv1[1];
                std::memcpy(v.col, col, sizeof(v.col));
                verts.push_back(v);
            }
            const uint16_t qidx[6] = {
                base, static_cast<uint16_t>(base + 1u), static_cast<uint16_t>(base + 2u),
                base, static_cast<uint16_t>(base + 2u), static_cast<uint16_t>(base + 3u)};
            idx.insert(idx.end(), qidx, qidx + 6);
        };
        const float uvZero[2] = {0.1f, 0.1f};
        const float uvOne[2] = {0.1f, 0.8f};
        const float colWhite[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        const float colGreen[4] = {0.15f, 0.95f, 0.2f, 1.0f};

        pushQuad(-2.2f, -1.0f, -0.2f, 1.0f, uvZero, uvZero, colWhite);
        pushQuad(0.2f, -1.0f, 2.2f, 1.0f, uvZero, uvZero, colWhite);
        pushQuad(-2.5f, -1.1f, -0.1f, 1.1f, uvZero, uvZero, colWhite);
        pushQuad(0.05f, -1.0f, 0.75f, 1.0f, uvZero, uvZero, colGreen);
        pushQuad(0.90f, -1.0f, 1.60f, 1.0f, uvZero, uvZero, colWhite);
        pushQuad(1.75f, -1.0f, 2.45f, 1.0f, uvZero, uvOne, colWhite);

        const size_t vertsBytes = verts.size() * sizeof(GltfVert);
        const size_t idxBytes = idx.size() * sizeof(uint16_t);
        std::vector<uint8_t> binBuf(vertsBytes + idxBytes);
        std::memcpy(binBuf.data(), verts.data(), vertsBytes);
        std::memcpy(binBuf.data() + vertsBytes, idx.data(), idxBytes);
        TEST_ASSERT(writeBin(binPath, binBuf.data(), binBuf.size()), "write gltf_geom.bin");

        auto makeAcc = [&](int count, const char* type, int compType, size_t byteOff,
                           size_t bv) -> std::string {
            std::ostringstream oss;
            oss << "{ \"bufferView\": " << bv << ", \"byteOffset\": " << byteOff
                << ", \"componentType\": " << compType << ", \"count\": " << count
                << ", \"type\": \"" << type << "\" }";
            return oss.str();
        };
        const int vCount = static_cast<int>(verts.size());
        std::ostringstream json;
        json << "{\n"
             << "  \"asset\": { \"version\": \"2.0\" },\n"
             << "  \"extensionsUsed\": [\n"
             << "    \"KHR_materials_unlit\", \"KHR_materials_diffuse_transmission\",\n"
             << "    \"KHR_materials_variants\", \"KHR_texture_transform\", "
                "\"KHR_lights_punctual\"\n"
             << "  ],\n"
             << "  \"extensions\": {\n"
             << "    \"KHR_materials_variants\": { \"variants\": [ { \"name\": \"VariantA\" }, { "
                "\"name\": \"VariantB\" } ] },\n"
             << "    \"KHR_lights_punctual\": { \"lights\": [\n"
             << "      { \"type\": \"directional\", \"color\": [1, 1, 1], \"intensity\": 5.0 },\n"
             << "      { \"type\": \"directional\", \"color\": [1, 1, 1], \"intensity\": 8.0 }\n"
             << "    ] }\n"
             << "  },\n"
             << "  \"buffers\": [{ \"uri\": \"gltf_geom.bin\", \"byteLength\": " << binBuf.size()
             << " }],\n"
             << "  \"bufferViews\": [\n"
             << "    { \"buffer\": 0, \"byteOffset\": 0, \"byteLength\": " << vertsBytes
             << ", \"byteStride\": " << sizeof(GltfVert) << " },\n"
             << "    { \"buffer\": 0, \"byteOffset\": " << vertsBytes
             << ", \"byteLength\": " << idxBytes << " }\n"
             << "  ],\n"
             << "  \"accessors\": [\n"
             << "    " << makeAcc(vCount, "VEC3", 5126, 0u, 0u) << ",\n"
             << "    " << makeAcc(vCount, "VEC2", 5126, 12u, 0u) << ",\n"
             << "    " << makeAcc(vCount, "VEC2", 5126, 20u, 0u) << ",\n"
             << "    " << makeAcc(vCount, "VEC4", 5126, 28u, 0u) << ",\n"
             << "    { \"bufferView\": 1, \"byteOffset\": 0, \"componentType\": 5123, \"count\": "
             << 6 << ", \"type\": \"SCALAR\" },\n"
             << "    { \"bufferView\": 1, \"byteOffset\": " << (1 * 12)
             << ", \"componentType\": 5123, \"count\": 6, \"type\": \"SCALAR\" },\n"
             << "    { \"bufferView\": 1, \"byteOffset\": " << (2 * 12)
             << ", \"componentType\": 5123, \"count\": 6, \"type\": \"SCALAR\" },\n"
             << "    { \"bufferView\": 1, \"byteOffset\": " << (3 * 12)
             << ", \"componentType\": 5123, \"count\": 6, \"type\": \"SCALAR\" },\n"
             << "    { \"bufferView\": 1, \"byteOffset\": " << (4 * 12)
             << ", \"componentType\": 5123, \"count\": 6, \"type\": \"SCALAR\" },\n"
             << "    { \"bufferView\": 1, \"byteOffset\": " << (5 * 12)
             << ", \"componentType\": 5123, \"count\": 6, \"type\": \"SCALAR\" }\n"
             << "  ],\n"
             << "  \"samplers\": [{ \"magFilter\": 9728, \"minFilter\": 9728, \"wrapS\": 33071, "
                "\"wrapT\": 33071 }],\n"
             << "  \"images\": [ { \"uri\": \"gltf_quad.png\" }, { \"uri\": \"gltf_occ.png\" } "
                "],\n"
             << "  \"textures\": [ { \"sampler\": 0, \"source\": 0 }, { \"sampler\": 0, "
                "\"source\": 1 } ],\n"
             << "  \"materials\": [\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [0.9, 0.2, 0.1, 1] }, "
                "\"extensions\": { \"KHR_materials_unlit\": {} } },\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [0.9, 0.2, 0.1, 1], "
                "\"metallicFactor\": 0.0, \"roughnessFactor\": 0.8 } },\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [0.35, 0.03, 0.03, 1], "
                "\"metallicFactor\": 0.0, \"roughnessFactor\": 0.85 } },\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [0.1, 0.95, 0.9, 1] }, "
                "\"extensions\": { \"KHR_materials_unlit\": {} } },\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [1, 1, 1, 1], "
                "\"metallicFactor\": 0.0, \"roughnessFactor\": 0.85 } },\n"
             << "    { \"occlusionTexture\": { \"index\": 1, \"strength\": 1.0 }, "
                "\"pbrMetallicRoughness\": { \"baseColorFactor\": [1, 1, 1, 1], "
                "\"metallicFactor\": 0.0, \"roughnessFactor\": 0.85 } },\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [1, 1, 1, 1], "
                "\"metallicFactor\": 0.0, \"roughnessFactor\": 0.85, \"baseColorTexture\": { "
                "\"index\": 0, \"texCoord\": "
                "1, \"extensions\": { \"KHR_texture_transform\": { \"offset\": [0.6, 0.0], "
                "\"scale\": [1.0, 1.0] } } } } },\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [0.05, 0.05, 0.05, 1], "
                "\"metallicFactor\": 0.0, \"roughnessFactor\": 0.8 }, \"extensions\": { "
                "\"KHR_materials_diffuse_transmission\": { \"diffuseTransmissionFactor\": 0.85, "
                "\"diffuseTransmissionColorFactor\": [0.2, 0.95, 0.3] } } },\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [0.05, 0.05, 0.05, 1], "
                "\"metallicFactor\": 0.0, \"roughnessFactor\": 0.8 } }\n"
             << "  ],\n"
             << "  \"meshes\": [\n"
             << "    { \"primitives\": [\n"
             << "      { \"attributes\": { \"POSITION\": 0 }, \"indices\": 4, \"material\": 0 },\n"
             << "      { \"attributes\": { \"POSITION\": 0 }, \"indices\": 5, \"material\": 1 }\n"
             << "    ] },\n"
             << "    { \"primitives\": [\n"
             << "      { \"attributes\": { \"POSITION\": 0 }, \"indices\": 6, \"material\": 2, "
                "\"extensions\": { \"KHR_materials_variants\": { \"mappings\": [ { "
                "\"variants\": [0], \"material\": 2 }, { \"variants\": [1], \"material\": 3 } ] "
                "} } },\n"
             << "      { \"attributes\": { \"POSITION\": 0, \"COLOR_0\": 3 }, \"indices\": 7, "
                "\"material\": 4 },\n"
             << "      { \"attributes\": { \"POSITION\": 0, \"TEXCOORD_0\": 1 }, \"indices\": 8, "
                "\"material\": 5 },\n"
             << "      { \"attributes\": { \"POSITION\": 0, \"TEXCOORD_0\": 1, \"TEXCOORD_1\": "
                "2 }, \"indices\": 9, \"material\": 6 }\n"
             << "    ] },\n"
             << "    { \"primitives\": [\n"
             << "      { \"attributes\": { \"POSITION\": 0 }, \"indices\": 4, \"material\": 7 },\n"
             << "      { \"attributes\": { \"POSITION\": 0 }, \"indices\": 5, \"material\": 8 }\n"
             << "    ] }\n"
             << "  ],\n"
             << "  \"nodes\": [\n"
             << "    { \"mesh\": 0 },\n"
             << "    { \"mesh\": 1 },\n"
             << "    { \"extensions\": { \"KHR_lights_punctual\": { \"light\": 0 } } },\n"
             << "    { \"mesh\": 2 },\n"
             << "    { \"rotation\": [0, 1, 0, 0], \"extensions\": { \"KHR_lights_punctual\": { "
                "\"light\": 1 } } }\n"
             << "  ],\n"
             << "  \"scenes\": [\n"
             << "    { \"nodes\": [0] },\n"
             << "    { \"nodes\": [1, 2] },\n"
             << "    { \"nodes\": [3, 4] }\n"
             << "  ],\n"
             << "  \"scene\": 0\n"
             << "}\n";
        TEST_ASSERT(writeText(gltfPath, json.str()), "write p33_features.gltf");

        {
            SceneData scDark;
            SceneLoaderOptions opts0{};
            opts0.gltfSceneIndex = 0;
            TEST_ASSERT(LoadSceneFromFile(gltfPath.string(), &scDark, opts0),
                        "LoadSceneFromFile glTF scene 0 failed");
            scDark.enableSky = false;
            P32RenderOut cw, ox;
            float ssim = 0.0f, lum = 0.0f;
            if (!renderParityPair(scDark, camFront, 2u, 2, "glTF_unlit", &cw, &ox, &gltfUnlitRmse,
                                  &ssim, &lum)) {
                return false;
            }
            const Vec3f unlitPx = PxVec3At(cw.color, kW, 14u, 12u);
            const Vec3f mattePx = PxVec3At(cw.color, kW, 34u, 12u);
            TEST_ASSERT(std::fabs(unlitPx.x - 0.9f) < 0.01f &&
                            std::fabs(unlitPx.y - 0.2f) < 0.01f &&
                            std::fabs(unlitPx.z - 0.1f) < 0.01f,
                        "glTF KHR_materials_unlit failed exact emissive albedo in dark scene");
            TEST_ASSERT(Luminance(mattePx) < 1e-4f,
                        "glTF dark matte control panel must be dark without lights");
        }

        {
            SceneData scVarA, scVarB;
            SceneLoaderOptions optsA{}, optsB{};
            optsA.gltfSceneIndex = 1;
            optsA.gltfVariant = "VariantA";
            optsB.gltfSceneIndex = 1;
            optsB.gltfVariant = "VariantB";
            TEST_ASSERT(LoadSceneFromFile(gltfPath.string(), &scVarA, optsA) &&
                            LoadSceneFromFile(gltfPath.string(), &scVarB, optsB),
                        "LoadSceneFromFile glTF scene 1 variants failed");
            P32RenderOut cwA, oxA, cwB;
            float lumA = 0.0f;
            if (!renderParityPair(scVarA, camFront, 4u, 2, "glTF_varA", &cwA, &oxA, &gltfVarARmse,
                                  &gltfVarASsim, &lumA)) {
                return false;
            }
            render(scVarB, camFront, RayTraceBackend::kCWBVH8, 4u, &cwB, false, 2);
            TEST_ASSERT(AllFiniteBuffer(cwB.color), "Non-finite pixel in glTF VariantB render");
            gltfVariantSsim = ComputeImageSsim(cwA.color, cwB.color);
            const Vec3f varACol = PxVec3At(cwA.color, kW, 13u, 12u);
            const Vec3f varBCol = PxVec3At(cwB.color, kW, 13u, 12u);
            TEST_ASSERT(gltfVariantSsim < 0.90f && varACol.x > varACol.y * 2.0f &&
                            varBCol.y > varBCol.x * 2.0f,
                        "glTF KHR_materials_variants A vs B visual shift failed");

            const Vec3f vcolAlb = PxVec3At(cwA.albedo, kW, 27u, 12u);
            const Vec3f occAlb = PxVec3At(cwA.albedo, kW, 34u, 12u);
            const Vec3f uv1Alb = PxVec3At(cwA.albedo, kW, 42u, 12u);
            TEST_ASSERT(vcolAlb.y > 0.75f && vcolAlb.x < 0.25f,
                        "glTF COLOR_0 vertex color did not modulate green panel albedo");
            TEST_ASSERT(occAlb.x > 0.10f && occAlb.x < 0.30f,
                        "glTF occlusionTexture did not darken panel albedo");
            TEST_ASSERT(uv1Alb.x > 0.75f && uv1Alb.y > 0.75f && uv1Alb.z < 0.15f,
                        "glTF TEXCOORD_1 + KHR_texture_transform sampled wrong texel");
        }

        {
            SceneData scDt;
            SceneLoaderOptions opts2{};
            opts2.gltfSceneIndex = 2;
            TEST_ASSERT(LoadSceneFromFile(gltfPath.string(), &scDt, opts2),
                        "LoadSceneFromFile glTF scene 2 failed");
            P32RenderOut cw, ox;
            float ssim = 0.0f, lum = 0.0f;
            if (!renderParityPair(scDt, camFront, 4u, 2, "glTF_diffTrans", &cw, &ox, &gltfDtRmse,
                                  &ssim, &lum)) {
                return false;
            }
            const Vec3f dtCol = PxVec3At(cw.color, kW, 14u, 12u);
            const Vec3f refCol = PxVec3At(cw.color, kW, 34u, 12u);
            const float dtLum = Luminance(dtCol);
            const float refLum = std::max(1e-4f, Luminance(refCol));
            gltfDtRatio = dtLum / refLum;
            TEST_ASSERT(gltfDtRatio > 5.0f && dtCol.y > dtCol.x * 2.0f,
                        "glTF KHR_materials_diffuse_transmission back-lit ratio/tint failed");
        }
    }

    float pbrtRmse = 0.0f, pbrtSsim = 0.0f, pbrtLum = 0.0f;
    {
        const std::filesystem::path pbrtPath = workDir / "p33_scene.pbrt";
        const TempFileGuard gPbrt(pbrtPath.string());
        const std::string pbrtTxt =
            "LookAt 0 0 4.2  0 0 0  0 1 0\n"
            "Camera \"perspective\" \"float fov\" [50] \"float shutteropen\" [0.0] "
            "\"float shutterclose\" [1.0]\n"
            "WorldBegin\n"
            "  MakeNamedMaterial \"matteBlue\" \"string type\" \"diffuse\" \"rgb reflectance\" "
            "[0.15 0.35 0.90]\n"
            "  MakeNamedMaterial \"goldMirror\" \"string type\" \"conductor\" "
            "\"rgb eta\" [0.20 0.50 1.40] \"rgb k\" [3.50 2.50 1.80] \"float roughness\" [0.04]\n"
            "  MakeNamedMaterial \"mixMat\" \"string type\" \"mix\" "
            "\"string namedmaterial1\" \"matteBlue\" \"string namedmaterial2\" \"goldMirror\" "
            "\"float amount\" [0.5]\n"
            "  MakeNamedMaterial \"greenWall\" \"string type\" \"diffuse\" \"rgb reflectance\" "
            "[0.15 0.85 0.25]\n"
            "  MakeNamedMaterial \"warmBack\" \"string type\" \"diffuse\" \"rgb reflectance\" "
            "[0.70 0.50 0.35]\n"
            "  ObjectBegin \"MixCard\"\n"
            "    NamedMaterial \"mixMat\"\n"
            "    Shape \"trianglemesh\" \"point P\" [-0.65 -0.8 0  0.65 -0.8 0  0.65 0.8 0  "
            "-0.65 0.8 0] \"integer indices\" [0 1 2  0 2 3]\n"
            "  ObjectEnd\n"
            "  AttributeBegin\n"
            "    ActiveTransform StartTime\n"
            "    Translate -1.75 -0.1 0\n"
            "    ActiveTransform EndTime\n"
            "    Translate -1.15 0.1 0\n"
            "    ActiveTransform All\n"
            "    ObjectInstance \"MixCard\"\n"
            "  AttributeEnd\n"
            "  AttributeBegin\n"
            "    Translate 0.0 0.0 0.0\n"
            "    CoordinateSystem \"CenterSlot\"\n"
            "    Translate 40.0 -25.0 0.0\n"
            "    CoordSysTransform \"CenterFrameMissingFallback\"\n"
            "    CoordSysTransform \"CenterSlot\"\n"
            "    ObjectInstance \"MixCard\"\n"
            "  AttributeEnd\n"
            "  AttributeBegin\n"
            "    CoordSysTransform \"CenterSlot\"\n"
            "    Translate 1.65 0.0 0.0\n"
            "    NamedMaterial \"greenWall\"\n"
            "    Shape \"trianglemesh\" \"point P\" [-0.65 -0.8 0  0.65 -0.8 0  0.65 0.8 0  "
            "-0.65 0.8 0] \"integer indices\" [0 1 2  0 2 3]\n"
            "  AttributeEnd\n"
            "  AttributeBegin\n"
            "    NamedMaterial \"warmBack\"\n"
            "    Shape \"trianglemesh\" \"point P\" [-5 -3 -1.2  5 -3 -1.2  5 3 -1.2  -5 3 -1.2] "
            "\"integer indices\" [0 1 2  0 2 3]\n"
            "  AttributeEnd\n"
            "  AttributeBegin\n"
            "    AreaLightSource \"diffuse\" \"rgb L\" [20 19 17]\n"
            "    Material \"matte\" \"rgb Kd\" [0 0 0]\n"
            "    Shape \"trianglemesh\" \"point P\" [-2.5 1.0 3.2  2.5 1.0 3.2  2.5 3.0 3.2  "
            "-2.5 3.0 3.2] \"integer indices\" [0 2 1  0 3 2]\n"
            "  AttributeEnd\n"
            "WorldEnd\n";
        TEST_ASSERT(writeText(pbrtPath, pbrtTxt), "write p33_scene.pbrt");

        SceneData pbrtSc;
        TEST_ASSERT(LoadSceneFromFile(pbrtPath.string(), &pbrtSc),
                    "LoadSceneFromFile p33_scene.pbrt failed");
        TEST_ASSERT(pbrtSc.instances.size() == 2u && !pbrtSc.instanceKeyTransforms.empty(),
                    "PBRT ObjectInstance + ActiveTransform did not emit motion TLAS instances");
        bool hasMixMat = false;
        for (const GpuMaterial& gm : pbrtSc.materials) {
            if (static_cast<MaterialType>(gm.type) == MaterialType::kMix) hasMixMat = true;
        }
        TEST_ASSERT(hasMixMat, "PBRT Material \"mix\" did not compile to MaterialType::kMix");

        P32RenderOut cw, ox;
        if (!renderParityPair(pbrtSc, pbrtSc.ActiveCamera(), 8u, 4, "PBRT_v4", &cw, &ox, &pbrtRmse,
                              &pbrtSsim, &pbrtLum)) {
            return false;
        }
        const Vec3f leftInstPx = PxVec3At(cw.color, kW, 15u, 12u);
        const Vec3f centerMixPx = PxVec3At(cw.color, kW, 24u, 12u);
        const Vec3f rightGreenPx = PxVec3At(cw.color, kW, 34u, 12u);
        TEST_ASSERT(Luminance(leftInstPx) > 0.05f && Luminance(centerMixPx) > 0.05f &&
                        rightGreenPx.y > rightGreenPx.x * 2.0f,
                    "PBRT v4 rendered instances/mix/CoordSysTransform output invalid");
    }

    float usdRmse = 0.0f, usdSsim = 0.0f, usdRecvLum = 0.0f;
    {
        const std::string usdaTxt = R"(#usda 1.0
(
    upAxis = "Z"
)
def Material "RedMat" {
    token outputs:surface.connect = </RedMat/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.90, 0.15, 0.10)
        float inputs:roughness = 0.85
    }
}
def Material "BlueMat" {
    token outputs:surface.connect = </BlueMat/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.10, 0.25, 0.90)
        float inputs:roughness = 0.85
    }
}
def Material "RecvMat" {
    token outputs:surface.connect = </RecvMat/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.85, 0.85, 0.85)
        float inputs:roughness = 0.90
    }
}
def Material "GreenMat" {
    token outputs:surface.connect = </GreenMat/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.15, 0.85, 0.25)
        float inputs:roughness = 0.85
    }
}
def Material "EmitMat" {
    token outputs:surface.connect = </EmitMat/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.0, 0.0, 0.0)
        color3f inputs:emissiveColor = (24.0, 22.0, 20.0)
    }
}
def Mesh "SplitQuad" {
    point3f[] points = [(-1.8, 0, -0.7), (-1.0, 0, -0.7), (-1.0, 0, 0.7), (-1.8, 0, 0.7), (-0.2, 0, -0.7), (-0.2, 0, 0.7)]
    int[] faceVertexCounts = [4, 4]
    int[] faceVertexIndices = [0, 1, 2, 3, 1, 4, 5, 2]
    def GeomSubset "LeftSub" {
        uniform token elementType = "face"
        int[] indices = [0]
        rel material:binding = </RedMat>
    }
    def GeomSubset "RightSub" {
        uniform token elementType = "face"
        int[] indices = [1]
        rel material:binding = </BlueMat>
    }
}
def Mesh "ReceiverQuad" {
    point3f[] points = [(-0.05, 0.2, -0.7), (0.95, 0.2, -0.7), (0.95, 0.2, 0.7), (-0.05, 0.2, 0.7)]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0, 1, 2, 3]
    rel material:binding = </RecvMat>
}
def PointInstancer "InstScatter" {
    rel prototypes = [</InstScatter/Protos/CubeProto>]
    int[] protoIndices = [0, 0]
    point3f[] positions = [(1.45, 0.0, -0.35), (1.45, 0.0, 0.35)]
    def Scope "Protos" {
        def Cube "CubeProto" {
            double size = 0.5
            rel material:binding = </GreenMat>
        }
    }
}
def Mesh "AreaEmitter" {
    bool doubleSided = true
    point3f[] points = [(-2.5, -2.5, 1.2), (-2.5, -1.5, 2.2), (2.5, -1.5, 2.2), (2.5, -2.5, 1.2)]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0, 1, 2, 3]
    rel material:binding = </EmitMat>
}
def Camera "OrthoCam" {
    token projection = "orthographic"
    float horizontalAperture = 40.0
    float verticalAperture = 20.0
    float2 clippingRange = (0.1, 100.0)
    double3 xformOp:translate = (0, -5, 0)
    float xformOp:rotateX = 90
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
}
)";
        namespace lusd = lightusd::next;
        lusd::Stage stage;
        std::string warn, err;
        TEST_ASSERT(lusd::LoadUSDFromMemory(reinterpret_cast<const uint8_t*>(usdaTxt.data()),
                                            usdaTxt.size(), &stage, lusd::LoadUSDOptions{}, &warn,
                                            &err),
                    "LoadUSDFromMemory failed before WriteUSDCToFile");
        const std::filesystem::path usdcPath = workDir / "p33_scene.usdc";
        const TempFileGuard gUsdc(usdcPath.string());
        auto usdcRes = lusd::WriteUSDCToFile(usdcPath.string(), stage);
        TEST_ASSERT(usdcRes.success, "WriteUSDCToFile failed for P3.3 GPU test");

        SceneData usdSc;
        TEST_ASSERT(LoadSceneFromFile(usdcPath.string(), &usdSc),
                    "LoadSceneFromFile p33_scene.usdc failed");
        TEST_ASSERT(usdSc.ActiveCamera().type == CameraType::kOrthographic &&
                        usdSc.instances.size() == 2u && !usdSc.areaLights.empty(),
                    "USD .usdc missing ortho camera, PointInstancer instances, or emissiveColor "
                    "areaLight");

        P32RenderOut cw, ox;
        float lum = 0.0f;
        if (!renderParityPair(usdSc, usdSc.ActiveCamera(), 8u, 3, "USD_usdc", &cw, &ox, &usdRmse,
                              &usdSsim, &lum)) {
            return false;
        }
        const Vec3f leftSubCol = PxVec3At(cw.color, kW, 7u, 12u);
        const Vec3f rightSubCol = PxVec3At(cw.color, kW, 17u, 12u);
        const Vec3f recvCol = PxVec3At(cw.color, kW, 29u, 12u);
        const Vec3f instCol = PxVec3At(cw.color, kW, 41u, 16u);
        usdRecvLum = Luminance(recvCol);
        TEST_ASSERT(usdRecvLum > 0.05f,
                    "USD emissiveColor area light failed to illuminate matte receiver");
        TEST_ASSERT(leftSubCol.x > leftSubCol.z + 0.15f && rightSubCol.z > rightSubCol.x + 0.15f,
                    "USD GeomSubset left/right distinct colors missing");
        TEST_ASSERT(instCol.y > instCol.x * 1.5f,
                    "USD PointInstancer prototype cube not visible in ortho render");
    }

    float mtlxRmse = 0.0f, mtlxSsim = 0.0f, mtlxSpecRelDiff = 0.0f, mtlxSpecSsim = 0.0f;
    {
        const std::filesystem::path mtlxPath = workDir / "p33_multi.mtlx";
        const TempFileGuard gMtlx(mtlxPath.string());
        const std::string mtlxXml =
            "<?xml version=\"1.0\"?>\n"
            "<materialx version=\"1.38\">\n"
            "  <open_pbr_surface name=\"OpbrSurf\" type=\"surfaceshader\">\n"
            "    <input name=\"base_color\" type=\"color3\" value=\"0.25, 0.55, 0.85\" />\n"
            "    <input name=\"base_metalness\" type=\"float\" value=\"0.2\" />\n"
            "    <input name=\"specular_roughness\" type=\"float\" value=\"0.16\" />\n"
            "    <input name=\"thin_film_weight\" type=\"float\" value=\"1.0\" />\n"
            "    <input name=\"thin_film_thickness\" type=\"float\" value=\"0.45\" />\n"
            "    <input name=\"thin_film_ior\" type=\"float\" value=\"1.42\" />\n"
            "  </open_pbr_surface>\n"
            "  <surfacematerial name=\"Mat_OpbrThinFilm\" type=\"material\">\n"
            "    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"OpbrSurf\" />\n"
            "  </surfacematerial>\n"
            "  <conductor_bsdf name=\"CondBase\" type=\"BSDF\">\n"
            "    <input name=\"ior\" type=\"color3\" value=\"0.25, 0.65, 1.35\" />\n"
            "    <input name=\"extinction\" type=\"color3\" value=\"3.2, 2.4, 1.8\" />\n"
            "    <input name=\"roughness\" type=\"float\" value=\"0.12\" />\n"
            "  </conductor_bsdf>\n"
            "  <dielectric_bsdf name=\"CoatTop\" type=\"BSDF\">\n"
            "    <input name=\"ior\" type=\"float\" value=\"1.52\" />\n"
            "    <input name=\"roughness\" type=\"float\" value=\"0.06\" />\n"
            "  </dielectric_bsdf>\n"
            "  <layer name=\"LayerCoat\" type=\"BSDF\">\n"
            "    <input name=\"top\" type=\"BSDF\" nodename=\"CoatTop\" />\n"
            "    <input name=\"base\" type=\"BSDF\" nodename=\"CondBase\" />\n"
            "  </layer>\n"
            "  <surfacematerial name=\"Mat_LayerCond\" type=\"material\">\n"
            "    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"LayerCoat\" />\n"
            "  </surfacematerial>\n"
            "</materialx>\n";
        TEST_ASSERT(writeText(mtlxPath, mtlxXml), "write p33_multi.mtlx");

        SceneData mtlxSc;
        TEST_ASSERT(LoadSceneFromFile(mtlxPath.string(), &mtlxSc),
                    "LoadSceneFromFile p33_multi.mtlx failed");
        bool hasThinFilm450 = false;
        bool hasLayeredMetal = false;
        for (const GpuMaterial& gm : mtlxSc.materials) {
            if (gm.iridescence > 0.5f && std::fabs(gm.iridescenceThicknessNm - 450.0f) < 1.0f) {
                hasThinFilm450 = true;
            }
            if (static_cast<MaterialType>(gm.type) == MaterialType::kLayered &&
                gm.layerBottomMatId < mtlxSc.materials.size() &&
                static_cast<MaterialType>(mtlxSc.materials[gm.layerBottomMatId].type) ==
                    MaterialType::kMetal) {
                hasLayeredMetal = true;
            }
        }
        TEST_ASSERT(hasThinFilm450 && hasLayeredMetal,
                    "Standalone multi-material .mtlx missing OpenPBR 450nm thin_film or "
                    "layered conductor");

        P32RenderOut cw, ox, spec;
        float rgbLum = 0.0f;
        if (!renderParityPair(mtlxSc, mtlxSc.ActiveCamera(), 8u, 4, "MTLX_multi", &cw, &ox,
                              &mtlxRmse, &mtlxSsim, &rgbLum)) {
            return false;
        }
        render(mtlxSc, mtlxSc.ActiveCamera(), RayTraceBackend::kCWBVH8, 8u, &spec, true, 4);
        TEST_ASSERT(AllFiniteBuffer(spec.color), "Non-finite pixel in MaterialX spectral render");
        const float specLum = meanLuminance(spec.color);
        mtlxSpecRelDiff = std::fabs(rgbLum - specLum) / std::max(1e-4f, rgbLum);
        mtlxSpecSsim = ComputeImageSsim(cw.color, spec.color);
        const Vec3f leftSpherePx = PxVec3At(cw.color, kW, 18u, 11u);
        const Vec3f rightSpherePx = PxVec3At(cw.color, kW, 30u, 11u);
        TEST_ASSERT(rgbLum > 0.05f && Luminance(leftSpherePx) > 0.05f &&
                        Luminance(rightSpherePx) > 0.05f,
                    "MaterialX multi-material spheres rendered black");
        TEST_ASSERT(mtlxSpecRelDiff < 0.10f && mtlxSpecSsim > 0.95f,
                    "MaterialX RGB vs --spectral parity exceeded tolerance");
    }

    float objRmse = 0.0f, plyRmse = 0.0f, fbxRmse = 0.0f, stlRmse = 0.0f;
    {
        const std::filesystem::path cutTgaPath = workDir / "obj_cut.tga";
        const std::filesystem::path mtlPath = workDir / "p33_obj.mtl";
        const std::filesystem::path objPath = workDir / "p33_obj.obj";
        const TempFileGuard gTga(cutTgaPath.string()), gMtl(mtlPath.string()),
            gObj(objPath.string());
        TEST_ASSERT(writeTga(cutTgaPath, 2u, 2u,
                             {
                                 255u,
                                 255u,
                                 255u,
                                 0u,
                                 255u,
                                 255u,
                                 255u,
                                 255u,
                                 255u,
                                 255u,
                                 255u,
                                 0u,
                                 255u,
                                 255u,
                                 255u,
                                 255u,
                             }),
                    "write obj_cut.tga");
        const std::string mtlTxt = "newmtl CutoutMat\n"
                                   "Kd 0.90 0.15 0.10\n"
                                   "map_d obj_cut.tga\n"
                                   "\n"
                                   "newmtl BlendMat\n"
                                   "Kd 0.10 0.25 0.95\n"
                                   "d 0.5\n"
                                   "\n"
                                   "newmtl VcolBack\n"
                                   "Kd 1.0 1.0 1.0\n";
        const std::string objTxt = "mtllib p33_obj.mtl\n"
                                   "v -2.4 -1.2 -0.5 0.10 0.90 0.20\n"
                                   "v  2.4 -1.2 -0.5 0.10 0.90 0.20\n"
                                   "v  2.4  1.2 -0.5 0.10 0.90 0.20\n"
                                   "v -2.4  1.2 -0.5 0.10 0.90 0.20\n"
                                   "v -2.0 -0.9  0.0 1.0 1.0 1.0\n"
                                   "v -0.2 -0.9  0.0 1.0 1.0 1.0\n"
                                   "v -0.2  0.9  0.0 1.0 1.0 1.0\n"
                                   "v -2.0  0.9  0.0 1.0 1.0 1.0\n"
                                   "v  0.2 -0.9  0.0 1.0 1.0 1.0\n"
                                   "v  2.0 -0.9  0.0 1.0 1.0 1.0\n"
                                   "v  2.0  0.9  0.0 1.0 1.0 1.0\n"
                                   "v  0.2  0.9  0.0 1.0 1.0 1.0\n"
                                   "vt 0.0 0.0\n"
                                   "vt 1.0 0.0\n"
                                   "vt 1.0 1.0\n"
                                   "vt 0.0 1.0\n"
                                   "vn 0.0 0.0 1.0\n"
                                   "usemtl VcolBack\n"
                                   "f 1/1/1 2/2/1 3/3/1\n"
                                   "f 1/1/1 3/3/1 4/4/1\n"
                                   "usemtl CutoutMat\n"
                                   "f 5/1/1 6/2/1 7/3/1\n"
                                   "f 5/1/1 7/3/1 8/4/1\n"
                                   "usemtl BlendMat\n"
                                   "f 9/1/1 10/2/1 11/3/1\n"
                                   "f 9/1/1 11/3/1 12/4/1\n";
        TEST_ASSERT(writeText(mtlPath, mtlTxt) && writeText(objPath, objTxt),
                    "write p33_obj.mtl/obj");

        SceneData objSc;
        TEST_ASSERT(LoadSceneFromFile(objPath.string(), &objSc),
                    "LoadSceneFromFile p33_obj.obj failed");
        P32RenderOut cwObj, oxObj;
        float objSsim = 0.0f, objLum = 0.0f;
        if (!renderParityPair(objSc, camFront, 4u, 3, "OBJ", &cwObj, &oxObj, &objRmse, &objSsim,
                              &objLum)) {
            return false;
        }
        const Vec3f holePx = PxVec3At(cwObj.color, kW, 11u, 12u);
        const Vec3f cutSolidPx = PxVec3At(cwObj.color, kW, 19u, 12u);
        const Vec3f blendPx = PxVec3At(cwObj.color, kW, 33u, 12u);
        TEST_ASSERT(objLum > 0.05f && holePx.y > holePx.x + 0.15f &&
                        cutSolidPx.x > cutSolidPx.y + 0.15f && blendPx.y > 0.10f &&
                        blendPx.z > 0.10f,
                    "OBJ cutout/alpha-blend/vertex-color render mismatch");

        const std::filesystem::path plyPath = workDir / "p33_pts.ply";
        const TempFileGuard gPly(plyPath.string());
        const std::string plyTxt = "ply\n"
                                   "format ascii 1.0\n"
                                   "element vertex 2\n"
                                   "property float x\n"
                                   "property float y\n"
                                   "property float z\n"
                                   "property uchar red\n"
                                   "property uchar green\n"
                                   "property uchar blue\n"
                                   "end_header\n"
                                   "-0.9 0.0 0.0 245 35 20\n"
                                   "0.9 0.0 0.0 20 55 245\n";
        TEST_ASSERT(writeText(plyPath, plyTxt), "write p33_pts.ply");
        SceneData plySc;
        SceneLoaderOptions plyOpts{};
        plyOpts.pointRadius = 0.55f;
        TEST_ASSERT(LoadSceneFromFile(plyPath.string(), &plySc, plyOpts),
                    "LoadSceneFromFile p33_pts.ply failed");
        TEST_ASSERT(plySc.analyticPrims.size() == 2u &&
                        plySc.analyticPrims[0].type ==
                            static_cast<uint32_t>(AnalyticPrimType::kPoint),
                    "PLY point cloud must emit AnalyticPrimType::kPoint");
        P32RenderOut cwPly, oxPly;
        float plySsim = 0.0f, plyLum = 0.0f;
        if (!renderParityPair(plySc, camFront, 4u, 2, "PLY_pts", &cwPly, &oxPly, &plyRmse, &plySsim,
                              &plyLum)) {
            return false;
        }
        const Vec3f leftPtAlb = PxVec3At(cwPly.albedo, kW, 16u, 12u);
        const Vec3f rightPtAlb = PxVec3At(cwPly.albedo, kW, 31u, 12u);
        TEST_ASSERT(plyLum > 0.05f && leftPtAlb.x > leftPtAlb.z + 0.4f &&
                        rightPtAlb.z > rightPtAlb.x + 0.4f,
                    "PLY point cloud left/right colors did not render");

        const std::filesystem::path fbxPath = workDir / "p33_scene.fbx";
        const TempFileGuard gFbx(fbxPath.string());
        const std::string fbxTxt =
            "; FBX 7.4.0 project file\n"
            "FBXHeaderExtension:  {\n"
            "  FBXHeaderVersion: 1003\n"
            "  FBXVersion: 7400\n"
            "}\n"
            "GlobalSettings:  {\n"
            "  Version: 1000\n"
            "  Properties70:  {\n"
            "    P: \"UpAxis\", \"int\", \"Integer\", \"\",1\n"
            "    P: \"UpAxisSign\", \"int\", \"Integer\", \"\",1\n"
            "    P: \"FrontAxis\", \"int\", \"Integer\", \"\",2\n"
            "    P: \"FrontAxisSign\", \"int\", \"Integer\", \"\",1\n"
            "    P: \"CoordAxis\", \"int\", \"Integer\", \"\",0\n"
            "    P: \"CoordAxisSign\", \"int\", \"Integer\", \"\",1\n"
            "    P: \"UnitScaleFactor\", \"double\", \"Number\", \"\",1\n"
            "  }\n"
            "}\n"
            "Objects:  {\n"
            "  Geometry: 100, \"Geometry::QuadGeo\", \"Mesh\" {\n"
            "    Vertices: *12 {\n"
            "      a: -220,-150,0, 220,-150,0, 220,150,0, -220,150,0\n"
            "    }\n"
            "    PolygonVertexIndex: *4 {\n"
            "      a: 0,1,2,-4\n"
            "    }\n"
            "    LayerElementNormal: 0 {\n"
            "      Version: 101\n"
            "      MappingInformationType: \"ByPolygonVertex\"\n"
            "      ReferenceInformationType: \"Direct\"\n"
            "      Normals: *12 {\n"
            "        a: 0,0,1, 0,0,1, 0,0,1, 0,0,1\n"
            "      }\n"
            "    }\n"
            "    LayerElementMaterial: 0 {\n"
            "      Version: 101\n"
            "      MappingInformationType: \"AllSame\"\n"
            "      ReferenceInformationType: \"IndexToDirect\"\n"
            "      Materials: *1 {\n"
            "        a: 0\n"
            "      }\n"
            "    }\n"
            "    Layer: 0 {\n"
            "      Version: 100\n"
            "      LayerElement: {\n"
            "        Type: \"LayerElementNormal\"\n"
            "        TypedIndex: 0\n"
            "      }\n"
            "      LayerElement: {\n"
            "        Type: \"LayerElementMaterial\"\n"
            "        TypedIndex: 0\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "  Model: 200, \"Model::QuadMesh\", \"Mesh\" {\n"
            "    Version: 232\n"
            "  }\n"
            "  Material: 300, \"Material::GreenPhong\", \"\" {\n"
            "    Version: 102\n"
            "    ShadingModel: \"phong\"\n"
            "    Properties70:  {\n"
            "      P: \"DiffuseColor\", \"ColorRGB\", \"Color\", \"\",0.2,0.8,0.25\n"
            "    }\n"
            "  }\n"
            "  NodeAttribute: 400, \"NodeAttribute::KeyLight\", \"Light\" {\n"
            "    TypeFlags: \"Light\"\n"
            "    Properties70:  {\n"
            "      P: \"LightType\", \"enum\", \"\", \"\",0\n"
            "      P: \"Color\", \"Color\", \"\", \"A\",1.0,0.95,0.9\n"
            "      P: \"Intensity\", \"Number\", \"\", \"A\",2400.0\n"
            "    }\n"
            "  }\n"
            "  Model: 401, \"Model::LightNode\", \"Light\" {\n"
            "    Version: 232\n"
            "    Properties70:  {\n"
            "      P: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",0,120,300\n"
            "    }\n"
            "  }\n"
            "  NodeAttribute: 500, \"NodeAttribute::HeroCam\", \"Camera\" {\n"
            "    TypeFlags: \"Camera\"\n"
            "    Properties70:  {\n"
            "      P: \"FieldOfView\", \"FieldOfView\", \"\", \"A\",45.0\n"
            "    }\n"
            "  }\n"
            "  Model: 501, \"Model::CamNode\", \"Camera\" {\n"
            "    Version: 232\n"
            "    Properties70:  {\n"
            "      P: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",0,0,400\n"
            "      P: \"Lcl Rotation\", \"Lcl Rotation\", \"\", \"A\",0,90,0\n"
            "    }\n"
            "  }\n"
            "}\n"
            "Connections:  {\n"
            "  C: \"OO\",200,0\n"
            "  C: \"OO\",100,200\n"
            "  C: \"OO\",300,200\n"
            "  C: \"OO\",401,0\n"
            "  C: \"OO\",400,401\n"
            "  C: \"OO\",501,0\n"
            "  C: \"OO\",500,501\n"
            "}\n";
        TEST_ASSERT(writeText(fbxPath, fbxTxt), "write p33_scene.fbx");
        SceneData fbxSc;
        TEST_ASSERT(LoadSceneFromFile(fbxPath.string(), &fbxSc),
                    "LoadSceneFromFile p33_scene.fbx failed");
        P32RenderOut cwFbx, oxFbx;
        float fbxSsim = 0.0f, fbxLum = 0.0f;
        if (!renderParityPair(fbxSc, fbxSc.ActiveCamera(), 4u, 2, "FBX", &cwFbx, &oxFbx, &fbxRmse,
                              &fbxSsim, &fbxLum)) {
            return false;
        }
        const Vec3f fbxCenterPx = PxVec3At(cwFbx.color, kW, 24u, 12u);
        TEST_ASSERT(fbxLum > 0.05f && fbxCenterPx.y > fbxCenterPx.x * 1.5f,
                    "FBX ASCII scene did not render green lit quad");

        const std::filesystem::path stlPath = workDir / "p33_bin.stl";
        const TempFileGuard gStl(stlPath.string());
        std::vector<uint8_t> stlBytes(84u, 0u);
        const char* hdrTxt = "solid p33_binary_stl_oracle";
        std::memcpy(stlBytes.data(), hdrTxt, std::strlen(hdrTxt));
        const uint32_t stlTriCount = 2u;
        std::memcpy(stlBytes.data() + 80u, &stlTriCount, 4u);
        auto appendF32 = [&](float v) {
            uint8_t b[4]{};
            std::memcpy(b, &v, 4u);
            stlBytes.insert(stlBytes.end(), b, b + 4u);
        };
        auto appendTri = [&](float x0, float y0, float z0, float x1, float y1, float z1, float x2,
                             float y2, float z2) {
            appendF32(0.0f);
            appendF32(0.0f);
            appendF32(1.0f);
            appendF32(x0);
            appendF32(y0);
            appendF32(z0);
            appendF32(x1);
            appendF32(y1);
            appendF32(z1);
            appendF32(x2);
            appendF32(y2);
            appendF32(z2);
            stlBytes.push_back(0u);
            stlBytes.push_back(0u);
        };
        appendTri(-1.5f, -1.0f, 0.0f, 1.5f, -1.0f, 0.0f, 1.5f, 1.0f, 0.0f);
        appendTri(-1.5f, -1.0f, 0.0f, 1.5f, 1.0f, 0.0f, -1.5f, 1.0f, 0.0f);
        TEST_ASSERT(writeBin(stlPath, stlBytes.data(), stlBytes.size()), "write p33_bin.stl");
        SceneData stlSc;
        TEST_ASSERT(LoadSceneFromFile(stlPath.string(), &stlSc),
                    "LoadSceneFromFile p33_bin.stl failed");
        P32RenderOut cwStl, oxStl;
        float stlSsim = 0.0f, stlLum = 0.0f;
        if (!renderParityPair(stlSc, stlSc.ActiveCamera(), 4u, 2, "STL", &cwStl, &oxStl, &stlRmse,
                              &stlSsim, &stlLum)) {
            return false;
        }
        TEST_ASSERT(stlLum > 0.05f, "Binary STL rendered black");
    }

    std::printf("[PASS] TestP33SceneLoadersRenderGpuOracle "
                "(glTF_unlit_rmse=%.5f glTF_varA_rmse=%.5f varAB_ssim=%.4f glTF_dt_ratio=%.2fx "
                "pbrt_rmse=%.5f pbrt_ssim=%.5f usd_rmse=%.5f usd_recvLum=%.3f "
                "mtlx_rmse=%.5f mtlx_specDiff=%.3f mtlx_specSsim=%.4f "
                "obj_rmse=%.5f ply_rmse=%.5f fbx_rmse=%.5f stl_rmse=%.5f)\n",
                gltfUnlitRmse, gltfVarARmse, gltfVariantSsim, gltfDtRatio, pbrtRmse, pbrtSsim,
                usdRmse, usdRecvLum, mtlxRmse, mtlxSpecRelDiff, mtlxSpecSsim, objRmse, plyRmse,
                fbxRmse, stlRmse);
    return true;
#endif
}

bool TestP52DeviceMathAndTransformKernel() {
    using namespace pbrt;
    using namespace pbrt_test_kernels;

    auto maxMat4Diff = [](const Mat4f& a, const Mat4f& b) -> float {
        float maxErr = 0.0f;
        for (int i = 0; i < 16; ++i) {
            maxErr = fmaxf(maxErr, fabsf(a.m[i] - b.m[i]));
        }
        return maxErr;
    };
    auto maxMat4IdentityErr = [](const Mat4f& a) -> float {
        float maxErr = 0.0f;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                maxErr = fmaxf(maxErr, fabsf(a(r, c) - ((r == c) ? 1.0f : 0.0f)));
            }
        }
        return maxErr;
    };

    Mat4f shear;
    shear(0, 1) = 0.5f;
    shear(0, 2) = -0.25f;
    shear(1, 2) = 0.3f;

    Mat4f perm;
    for (int i = 0; i < 16; ++i)
        perm.m[i] = 0.0f;
    perm(0, 1) = 1.0f;
    perm(1, 2) = 1.0f;
    perm(2, 0) = 1.0f;
    perm(3, 3) = 1.0f;

    Mat4f singDep;
    singDep(0, 0) = 1.0f;
    singDep(0, 1) = 2.0f;
    singDep(0, 2) = 3.0f;
    singDep(1, 0) = 4.0f;
    singDep(1, 1) = 5.0f;
    singDep(1, 2) = 6.0f;
    singDep(2, 0) = 5.0f;
    singDep(2, 1) = 7.0f;
    singDep(2, 2) = 9.0f;

    P52DeviceMathInputs hIn{};
    hIn.illCondMat = Mat4f::Scale(1e-3f, 2e-3f, 5e-4f) *
                     Mat4f::Rotate(37.0f, Vec3f(1.0f, 2.0f, 3.0f)) * shear *
                     Mat4f::Translate(Vec3f(1e5f, -5e4f, 2e5f));
    hIn.tinyDetMat = perm * Mat4f::Scale(1e-4f, 2e-4f, 5e-5f) * shear *
                     Mat4f::Translate(Vec3f(1e5f, -5e4f, 2e5f));
    hIn.singularMat = singDep;

    hIn.testPoint = Point3f(17.3f, -29.7f, 11.1f);
    hIn.testPointErrIn = Vec3f(1e-3f, 2e-3f, 1.5e-3f);
    hIn.testVec = Vec3f(0.4f, -0.8f, 1.2f);
    hIn.testNormal = Normalize(Normal3f(1.0f, 2.0f, -1.5f));
    hIn.testTangent = Normalize(Vec3f(2.0f, -1.0f, 0.0f));

    Ray baseRay(Point3f(1.0f, 2.0f, 3.0f), Normalize(Vec3f(0.3f, -0.4f, 0.8f)), 25.0f);
    hIn.testRayDiff = RayDifferential(baseRay);
    hIn.testRayDiff.hasDifferentials = true;
    hIn.testRayDiff.rxOrigin = baseRay.o + Vec3f(0.05f, 0.0f, 0.0f);
    hIn.testRayDiff.ryOrigin = baseRay.o + Vec3f(0.0f, 0.05f, 0.0f);
    hIn.testRayDiff.rxDirection = Normalize(baseRay.d + Vec3f(0.02f, 0.0f, 0.0f));
    hIn.testRayDiff.ryDirection = Normalize(baseRay.d + Vec3f(0.0f, 0.02f, 0.0f));
    hIn.testBounds = Bounds3f(Point3f(-1.0f, -2.0f, -0.5f), Point3f(2.0f, 1.0f, 3.0f));

    hIn.animStart = Transform::Translate(Vec3f(-1.0f, 0.5f, 0.0f)) *
                    Transform::Rotate(10.0f, Vec3f(0.0f, 1.0f, 0.0f)) *
                    Transform::Scale(1.0f, 1.5f, 0.75f);
    hIn.animEnd = Transform::Translate(Vec3f(3.0f, -1.5f, 2.0f)) *
                  Transform::Rotate(130.0f, Vec3f(0.0f, 1.0f, 0.0f)) *
                  Transform::Scale(2.0f, 0.5f, 1.25f);
    hIn.animStartTime = 0.2f;
    hIn.animEndTime = 0.8f;
    hIn.animEvalTime = 0.5f;
    hIn.viewEvalTime = 0.4f;
    hIn.viewT0 = 0.25f;
    hIn.viewT1 = 0.75f;

    std::vector<Transform> viewXforms = {
        Transform::Translate(Vec3f(0.0f, 0.0f, 0.0f)),
        Transform::Translate(Vec3f(1.0f, 2.0f, -1.0f)) *
            Transform::Rotate(60.0f, Vec3f(0.0f, 0.0f, 1.0f)) *
            Transform::Scale(1.5f, 0.75f, 1.25f),
        Transform::Translate(Vec3f(2.0f, 0.0f, 1.5f)) *
            Transform::Rotate(120.0f, Vec3f(0.0f, 0.0f, 1.0f)) * Transform::Scale(0.8f, 1.2f, 1.0f),
    };
    AnimatedTransform hostViewAnim =
        AnimatedTransform::FromTransforms(viewXforms, hIn.viewT0, hIn.viewT1);

    DeviceBuffer<P52DeviceMathInputs> dIn;
    dIn.Upload(std::vector<P52DeviceMathInputs>{hIn});
    DeviceBuffer<GpuDecomposedTransform> dViewKeys;
    dViewKeys.Upload(hostViewAnim.keys);
    DeviceBuffer<P52DeviceMathOutputs> dOut;
    dOut.Resize(1u);

    LaunchP52DeviceMathVerification(dIn.Data(), dViewKeys.Data(),
                                    static_cast<uint32_t>(hostViewAnim.keys.size()), dOut.Data());
    const P52DeviceMathOutputs gpu = dOut.DownloadVector()[0];

    bool hostIllOk = false;
    Mat4f hostIllInv = hIn.illCondMat.Inverse(&hostIllOk);
    bool hostTinyOk = false;
    Mat4f hostTinyInv = hIn.tinyDetMat.Inverse(&hostTinyOk);
    bool hostSingOk = true;
    Mat4f hostSingInv = hIn.singularMat.Inverse(&hostSingOk);

    float gpuIllMatDiff = maxMat4Diff(gpu.illCondInv, hostIllInv);
    float gpuIllIdErr = maxMat4IdentityErr(hIn.illCondMat * gpu.illCondInv);
    float gpuTinyMatDiff = maxMat4Diff(gpu.tinyDetInv, hostTinyInv);
    float gpuTinyIdErr = maxMat4IdentityErr(hIn.tinyDetMat * gpu.tinyDetInv);
    TEST_ASSERT(hostIllOk && gpu.illCondInvertible == 1u && gpuIllMatDiff < 1e-5f &&
                    gpuIllIdErr < 1e-5f,
                "GPU FP64 pivoted Mat4f::Inverse ill-conditioned parity failed");
    TEST_ASSERT(hostTinyOk && gpu.tinyDetInvertible == 1u && gpuTinyMatDiff < 1e-5f &&
                    gpuTinyIdErr < 1e-5f,
                "GPU FP64 pivoted Mat4f::Inverse zero-pivot tiny-det parity failed");
    TEST_ASSERT(!hostSingOk && gpu.singularInvertible == 0u &&
                    gpu.singularInv == Mat4f::Identity() && hostSingInv == Mat4f::Identity(),
                "GPU Mat4f::Inverse failed singular matrix detection");

    Transform hostXf = Transform::Translate(Vec3f(3.0f, -5.0f, 7.0f)) *
                       Transform::Rotate(33.0f, Vec3f(1.0f, 2.0f, 3.0f)) *
                       Transform::Scale(2.0f, 0.5f, 4.0f);
    Vec3f hostPtErr;
    Point3f hostPt = hostXf.ApplyPoint(hIn.testPoint, &hostPtErr);
    Vec3f hostPropErr;
    Point3f hostPropPt = hostXf.ApplyPoint(hIn.testPoint, hIn.testPointErrIn, &hostPropErr);
    Vec3f hostVec = hostXf(hIn.testVec);
    Normal3f hostNorm = hostXf(hIn.testNormal);
    RayDifferential hostRd = hostXf(hIn.testRayDiff);
    Bounds3f hostBounds = hostXf(hIn.testBounds);
    Transform hostLook = Transform::LookAt(Point3f(3.0f, 4.0f, 5.0f), Point3f(0.0f, 1.0f, -2.0f),
                                           Vec3f(0.0f, 1.0f, 0.0f));
    Transform hostOrtho = Transform::Orthographic(2.0f, 102.0f);
    Transform hostPersp = Transform::Perspective(90.0f, 1.0f, 101.0f);
    Point3f hostLookT = hostLook(Point3f(0.0f, 1.0f, -2.0f));
    Point3f hostOrthoMid = hostOrtho(Point3f(3.0f, -4.0f, 52.0f));
    Point3f hostPerspRt = hostPersp.Inverse()(hostPersp(Point3f(1.5f, -0.8f, 10.0f)));

    float xfMatParityErr = fmaxf(maxMat4Diff(gpu.composedXf.m, hostXf.m),
                                 maxMat4Diff(gpu.composedXf.mInv, hostXf.mInv));
    TEST_ASSERT(xfMatParityErr < 1e-5f && gpu.transformFlagsMask == 63u,
                "GPU Transform matrix/inverse or flags parity mismatch");
    TEST_ASSERT(Length(gpu.ptOut - hostPt) < 1e-5f && Length(gpu.ptErrOut - hostPtErr) < 1e-6f &&
                    Length(gpu.ptPropOut - hostPropPt) < 1e-5f &&
                    Length(gpu.ptPropErrOut - hostPropErr) < 1e-6f &&
                    Length(gpu.vecOut - hostVec) < 1e-5f &&
                    Length(Vec3f(gpu.normOut - hostNorm)) < 1e-5f &&
                    fabsf(gpu.normTangentDot) < 1e-5f,
                "GPU Transform Point/Error/Vec/Normal parity failed");
    TEST_ASSERT(gpu.rayDiffOut.hasDifferentials == hostRd.hasDifferentials &&
                    Length(gpu.rayDiffOut.o - hostRd.o) < 1e-5f &&
                    Length(gpu.rayDiffOut.d - hostRd.d) < 1e-5f &&
                    fabsf(gpu.rayDiffOut.tMax - hostRd.tMax) < 1e-5f &&
                    Length(gpu.rayDiffOut.rxOrigin - hostRd.rxOrigin) < 1e-5f &&
                    Length(gpu.rayDiffOut.ryOrigin - hostRd.ryOrigin) < 1e-5f &&
                    Length(gpu.rayDiffOut.rxDirection - hostRd.rxDirection) < 1e-5f &&
                    Length(gpu.rayDiffOut.ryDirection - hostRd.ryDirection) < 1e-5f &&
                    Length(gpu.boundsOut.pMin - hostBounds.pMin) < 1e-5f &&
                    Length(gpu.boundsOut.pMax - hostBounds.pMax) < 1e-5f,
                "GPU Transform RayDifferential or Bounds3f parity failed");
    TEST_ASSERT(Length(gpu.lookAtTargetOut - hostLookT) < 1e-5f &&
                    Length(gpu.orthoMidOut - hostOrthoMid) < 1e-5f &&
                    Length(gpu.perspRoundTripOut - hostPerspRt) < 1e-4f &&
                    Length(gpu.perspRoundTripOut - Point3f(1.5f, -0.8f, 10.0f)) < 1e-4f,
                "GPU LookAt / Orthographic / Perspective parity failed");

    FixedAnimatedTransform hostFixed(hIn.animStart, hIn.animStartTime, hIn.animEnd,
                                     hIn.animEndTime);
    Point3f hostFixedPt = hostFixed(hIn.animEvalTime, hIn.testPoint);
    Vec3f hostFixedVec = hostFixed(hIn.animEvalTime, hIn.testVec);
    Normal3f hostFixedNorm = hostFixed(hIn.animEvalTime, hIn.testNormal);
    Ray hostFixedRay = hostFixed(hIn.animEvalTime, static_cast<const Ray&>(hIn.testRayDiff));
    Bounds3f hostFixedMb =
        hostFixed.MotionBounds(hIn.testBounds, hIn.animStartTime, hIn.animEndTime);

    float animParityErr = fmaxf(Length(gpu.fixedAnimPt - hostFixedPt),
                                Length(Vec3f(gpu.fixedAnimNorm - hostFixedNorm)));
    TEST_ASSERT(gpu.fixedHasMotion == 1u && gpu.fixedStaticHasMotion == 0u &&
                    Length(gpu.fixedAnimPt - hostFixedPt) < 1e-5f &&
                    Length(gpu.fixedAnimVec - hostFixedVec) < 1e-5f &&
                    Length(Vec3f(gpu.fixedAnimNorm - hostFixedNorm)) < 1e-5f &&
                    Length(gpu.fixedAnimRay.o - hostFixedRay.o) < 1e-5f &&
                    Length(gpu.fixedAnimRay.d - hostFixedRay.d) < 1e-5f &&
                    Length(gpu.fixedMotionBounds.pMin - hostFixedMb.pMin) < 1e-5f &&
                    Length(gpu.fixedMotionBounds.pMax - hostFixedMb.pMax) < 1e-5f,
                "GPU FixedAnimatedTransform parity failed");

    Point3f hostViewPt = hostViewAnim(hIn.viewEvalTime, hIn.testPoint);
    Vec3f hostViewVec = hostViewAnim(hIn.viewEvalTime, hIn.testVec);
    Normal3f hostViewNorm = hostViewAnim(hIn.viewEvalTime, hIn.testNormal);
    Ray hostViewRay = hostViewAnim(hIn.viewEvalTime, static_cast<const Ray&>(hIn.testRayDiff));
    Bounds3f hostViewMb = hostViewAnim.MotionBounds(hIn.testBounds, hIn.viewT0, hIn.viewT1);
    animParityErr = fmaxf(animParityErr, Length(gpu.viewAnimPt - hostViewPt));
    TEST_ASSERT(gpu.viewHasMotion == 1u && Length(gpu.viewAnimPt - hostViewPt) < 1e-5f &&
                    Length(gpu.viewAnimVec - hostViewVec) < 1e-5f &&
                    Length(Vec3f(gpu.viewAnimNorm - hostViewNorm)) < 1e-5f &&
                    Length(gpu.viewAnimRay.o - hostViewRay.o) < 1e-5f &&
                    Length(gpu.viewAnimRay.d - hostViewRay.d) < 1e-5f &&
                    Length(gpu.viewMotionBounds.pMin - hostViewMb.pMin) < 1e-5f &&
                    Length(gpu.viewMotionBounds.pMax - hostViewMb.pMax) < 1e-5f,
                "GPU AnimatedTransformView parity failed");

    const float exactF32 = 0.015625f;
    const double exactF64 = 0.015625;
    TEST_ASSERT(fabsf(gpu.dopF32 - exactF32) < 1e-7f && fabsf(gpu.sopF32 - exactF32) < 1e-7f &&
                    std::fabs(gpu.dopF64 - exactF64) < 1e-12 &&
                    std::fabs(gpu.sopF64 - exactF64) < 1e-12,
                "GPU DifferenceOfProducts / SumOfProducts cancellation accuracy failed");

    const float trueChain = static_cast<float>((3.0 * -2.0 + 10.0) / 3.0);
    const double r0Ref = 5000.0 - std::sqrt(25000000.0 - 1.0);
    const double r1Ref = 5000.0 + std::sqrt(25000000.0 - 1.0);
    EFloat hostEt0, hostEt1;
    TEST_ASSERT(Quadratic(EFloat(1.0f), EFloat(-1e4f), EFloat(1.0f), &hostEt0, &hostEt1),
                "Host EFloat Quadratic reference failed");
    TEST_ASSERT(gpu.ivChain.InRange(trueChain) && gpu.ivChain.Width() < 2e-3f &&
                    gpu.ivQuadOk == 1u && static_cast<double>(gpu.ivRoot0.low) <= r0Ref &&
                    static_cast<double>(gpu.ivRoot0.high) >= r0Ref &&
                    static_cast<double>(gpu.ivRoot1.low) <= r1Ref &&
                    static_cast<double>(gpu.ivRoot1.high) >= r1Ref && gpu.ivRoot0.Width() < 1e-6f &&
                    gpu.ivRoot1.Width() < 1e-2f,
                "GPU hardware-rounded Interval arithmetic / Quadratic bracketing failed");
    TEST_ASSERT(gpu.efQuadOk == 1u && gpu.efRoot0.LowerBound() <= gpu.efRoot0.v &&
                    gpu.efRoot0.v <= gpu.efRoot0.UpperBound() &&
                    static_cast<double>(gpu.efRoot0.LowerBound()) <= r0Ref &&
                    static_cast<double>(gpu.efRoot0.UpperBound()) >= r0Ref &&
                    static_cast<double>(gpu.efRoot1.LowerBound()) <= r1Ref &&
                    static_cast<double>(gpu.efRoot1.UpperBound()) >= r1Ref &&
                    fabsf(gpu.efRoot0.v - hostEt0.v) < 1e-9f &&
                    fabsf(gpu.efRoot1.v - hostEt1.v) < 1e-5f,
                "GPU EFloat Quadratic parity or bracketing failed");

    RayDifferential hostScaledRd =
        RayDifferential::FromRayAndGpuDiff(hIn.testRayDiff, hIn.testRayDiff.ToGpuRayDiff());
    hostScaledRd.ScaleDifferentials(0.5f);
    TEST_ASSERT(gpu.scaledRayDiffOut.hasDifferentials &&
                    Length(gpu.scaledRayDiffOut.rxOrigin - hostScaledRd.rxOrigin) < 1e-6f &&
                    Length(gpu.scaledRayDiffOut.ryOrigin - hostScaledRd.ryOrigin) < 1e-6f &&
                    Length(gpu.scaledRayDiffOut.rxDirection - hostScaledRd.rxDirection) < 1e-6f &&
                    Length(gpu.scaledRayDiffOut.ryDirection - hostScaledRd.ryDirection) < 1e-6f,
                "GPU RayDifferential round-trip / ScaleDifferentials parity failed");

    std::printf("[PASS] TestP52DeviceMathAndTransformKernel "
                "(gpuIllIdErr=%.2e, gpuTinyIdErr=%.2e, xfParity=%.2e, animParity=%.2e, "
                "ivWidth0=%.2e)\n",
                gpuIllIdErr, gpuTinyIdErr, xfMatParityErr, animParityErr, gpu.ivRoot0.Width());
    return true;
}

bool TestP52AsyncDeviceBufferAndPinnedGpu() {
    struct ScopedTestStream {
        cudaStream_t handle = nullptr;
        ScopedTestStream() {
            CUDA_CHECK(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking));
        }
        ~ScopedTestStream() {
            if (handle != nullptr) {
                cudaError_t err =
                    cudaStreamDestroy(handle); // gpu-lint: allow-unchecked-cuda (test RAII dtor)
                (void)err;
                handle = nullptr;
            }
        }
        ScopedTestStream(const ScopedTestStream&) = delete;
        ScopedTestStream& operator=(const ScopedTestStream&) = delete;
    };

    {
        PinnedBuffer<float> pinned;
        TEST_ASSERT(pinned.Empty() && pinned.Size() == 0u && pinned.Capacity() == 0u &&
                        pinned.Data() == nullptr,
                    "Default PinnedBuffer not empty");

        pinned.Resize(256u);
        pinned.Zero();
        TEST_ASSERT(!pinned.Empty() && pinned.Size() == 256u && pinned.Capacity() == 256u &&
                        pinned.Data() != nullptr,
                    "PinnedBuffer Resize(256) metadata mismatch");
        for (std::size_t i = 0; i < 256u; ++i) {
            TEST_ASSERT(pinned[i] == 0.0f, "PinnedBuffer Zero() failed");
            pinned[i] = static_cast<float>(i) * 1.25f - 3.5f;
        }

        const PinnedBuffer<float>& constRef = pinned;
        for (std::size_t i = 0; i < 256u; ++i) {
            const float expected = static_cast<float>(i) * 1.25f - 3.5f;
            TEST_ASSERT(fabsf(constRef[i] - expected) < 1e-6f,
                        "PinnedBuffer operator[] readback mismatch");
        }

        float* origPtr = pinned.Data();
        pinned.Resize(128u);
        TEST_ASSERT(pinned.Size() == 128u && pinned.Capacity() == 256u && pinned.Data() == origPtr,
                    "PinnedBuffer shrink reallocated unexpectedly");

        PinnedBuffer<float> movedCtor(std::move(pinned));
        TEST_ASSERT(pinned.Empty() && pinned.Size() == 0u && pinned.Capacity() == 0u &&
                        pinned.Data() == nullptr,
                    "PinnedBuffer move constructor did not clear source");
        TEST_ASSERT(movedCtor.Size() == 128u && movedCtor.Capacity() == 256u &&
                        movedCtor.Data() == origPtr &&
                        fabsf(movedCtor[127] - (127.0f * 1.25f - 3.5f)) < 1e-6f,
                    "PinnedBuffer move constructor did not preserve buffer");

        PinnedBuffer<float> movedAssign(16u);
        movedAssign.Zero();
        movedAssign = std::move(movedCtor);
        TEST_ASSERT(movedCtor.Empty() && movedCtor.Data() == nullptr,
                    "PinnedBuffer move assignment did not clear source");
        TEST_ASSERT(movedAssign.Size() == 128u && movedAssign.Capacity() == 256u &&
                        movedAssign.Data() == origPtr,
                    "PinnedBuffer move assignment did not transfer buffer");

        movedAssign.Resize(512u);
        TEST_ASSERT(movedAssign.Size() == 512u && movedAssign.Capacity() == 512u &&
                        movedAssign.Data() != nullptr,
                    "PinnedBuffer grow to 512 failed");

        movedAssign.Free();
        TEST_ASSERT(movedAssign.Empty() && movedAssign.Size() == 0u &&
                        movedAssign.Capacity() == 0u && movedAssign.Data() == nullptr,
                    "PinnedBuffer Free() did not reset state");
    }

    const bool poolsSupported = SupportsStreamOrderedAlloc();
    TEST_ASSERT(poolsSupported == SupportsStreamOrderedAlloc(),
                "SupportsStreamOrderedAlloc() cache inconsistent");

    float maxRoundTripErr = 0.0f;
    {
        ScopedTestStream stream;
        DeviceBuffer<float> dBuf;
        dBuf.ResizeAsync(256u, stream.handle);
        TEST_ASSERT(dBuf.Size() == 256u && dBuf.Capacity() == 256u && dBuf.Data() != nullptr &&
                        dBuf.IsStreamOrdered() == poolsSupported,
                    "DeviceBuffer ResizeAsync(256) state mismatch");

        PinnedBuffer<float> hIn(256u);
        PinnedBuffer<float> hOut(256u);
        hOut.Zero();
        for (std::size_t i = 0; i < 256u; ++i) {
            hIn[i] = static_cast<float>(i) * 0.5f + 1.0f;
        }
        dBuf.UploadAsync(hIn, stream.handle);
        dBuf.DownloadAsync(hOut.Data(), 256u, stream.handle);
        CUDA_CHECK(cudaStreamSynchronize(stream.handle));
        for (std::size_t i = 0; i < 256u; ++i) {
            const float err = fabsf(hOut[i] - hIn[i]);
            maxRoundTripErr = fmaxf(maxRoundTripErr, err);
            TEST_ASSERT(err < 1e-6f, "UploadAsync(PinnedBuffer) round-trip mismatch");
        }

        for (std::size_t i = 0; i < 256u; ++i) {
            hIn[i] = static_cast<float>(i) * -2.0f + 100.0f;
        }
        hOut.Zero();
        dBuf.UploadAsync(hIn, 96u, stream.handle);
        TEST_ASSERT(dBuf.Size() == 96u && dBuf.Capacity() == 256u,
                    "Partial UploadAsync(PinnedBuffer, count) metadata mismatch");
        dBuf.DownloadAsync(hOut.Data(), 96u, stream.handle);
        CUDA_CHECK(cudaStreamSynchronize(stream.handle));
        for (std::size_t i = 0; i < 96u; ++i) {
            const float err = fabsf(hOut[i] - hIn[i]);
            maxRoundTripErr = fmaxf(maxRoundTripErr, err);
            TEST_ASSERT(err < 1e-6f, "Partial UploadAsync(PinnedBuffer, count) mismatch");
        }

        dBuf.ResizeAsync(1024u, stream.handle);
        TEST_ASSERT(dBuf.Size() == 1024u && dBuf.Capacity() == 1024u &&
                        dBuf.IsStreamOrdered() == poolsSupported,
                    "DeviceBuffer ResizeAsync growth to 1024 failed");
        std::vector<float> rawHost(1024u);
        for (std::size_t i = 0; i < 1024u; ++i) {
            rawHost[i] = static_cast<float>(i) * 0.25f - 50.0f;
        }
        hOut.Resize(1024u);
        hOut.Zero();
        dBuf.UploadAsync(rawHost.data(), rawHost.size(), stream.handle);
        dBuf.DownloadAsync(hOut.Data(), 1024u, stream.handle);
        CUDA_CHECK(cudaStreamSynchronize(stream.handle));
        for (std::size_t i = 0; i < 1024u; ++i) {
            const float err = fabsf(hOut[i] - rawHost[i]);
            maxRoundTripErr = fmaxf(maxRoundTripErr, err);
            TEST_ASSERT(err < 1e-6f, "UploadAsync(raw ptr) after ResizeAsync growth mismatch");
        }

        std::vector<float> vecHost(1536u);
        for (std::size_t i = 0; i < 1536u; ++i) {
            vecHost[i] = static_cast<float>(i) * 0.125f + 7.5f;
        }
        dBuf.UploadAsync(vecHost, stream.handle);
        TEST_ASSERT(dBuf.Size() == 1536u && dBuf.Capacity() == 1536u &&
                        dBuf.IsStreamOrdered() == poolsSupported,
                    "Implicit growth via UploadAsync(vector) failed");

        DeviceBuffer<float> dMoved(std::move(dBuf));
        TEST_ASSERT(dBuf.Empty() && dBuf.Data() == nullptr && !dBuf.IsStreamOrdered(),
                    "DeviceBuffer move constructor did not reset source streamOrdered_");
        TEST_ASSERT(dMoved.Size() == 1536u && dMoved.IsStreamOrdered() == poolsSupported,
                    "DeviceBuffer move constructor did not preserve streamOrdered_");

        hOut.Resize(1536u);
        hOut.Zero();
        dMoved.DownloadAsync(hOut.Data(), 1536u, stream.handle);
        CUDA_CHECK(cudaStreamSynchronize(stream.handle));
        for (std::size_t i = 0; i < 1536u; ++i) {
            const float err = fabsf(hOut[i] - vecHost[i]);
            maxRoundTripErr = fmaxf(maxRoundTripErr, err);
            TEST_ASSERT(err < 1e-6f, "Moved stream-ordered DeviceBuffer readback mismatch");
        }

        dMoved.FreeAsync(stream.handle);
        TEST_ASSERT(dMoved.Empty() && dMoved.Size() == 0u && dMoved.Capacity() == 0u &&
                        dMoved.Data() == nullptr && !dMoved.IsStreamOrdered(),
                    "DeviceBuffer FreeAsync() did not reset state");

        DeviceBuffer<float> dLifetimeTest;
        {
            ScopedTestStream streamA;
            ScopedTestStream streamB;
            PinnedBuffer<float> hA(64u);
            PinnedBuffer<float> hB(64u);
            hB.Zero();
            for (std::size_t i = 0; i < 64u; ++i)
                hA[i] = static_cast<float>(i) * 3.0f + 0.5f;
            dLifetimeTest.UploadAsync(hA, streamA.handle);

            DeviceBuffer<float> dCopyDst;
            dCopyDst.CopyFromAsync(dLifetimeTest, 64u, streamB.handle);
            TEST_ASSERT(dCopyDst.IsStreamOrdered() == poolsSupported,
                        "CopyFromAsync did not preserve stream-ordered allocation on empty dst");
            dCopyDst.DownloadAsync(hB.Data(), 64u, streamB.handle);
            CUDA_CHECK(cudaStreamSynchronize(streamB.handle));
            for (std::size_t i = 0; i < 64u; ++i) {
                TEST_ASSERT(fabsf(hB[i] - hA[i]) < 1e-6f,
                            "Cross-stream CopyFromAsync readback mismatch");
            }
            dCopyDst.FreeAsync(streamB.handle);
            CUDA_CHECK(cudaStreamSynchronize(streamA.handle));
            CUDA_CHECK(cudaStreamSynchronize(streamB.handle));
        }
        std::vector<float> hostAfterDestroy = dLifetimeTest.DownloadVector();
        TEST_ASSERT(hostAfterDestroy.size() == 64u && fabsf(hostAfterDestroy[17] - 51.5f) < 1e-6f,
                    "DownloadVector after allocation stream destruction failed");
        TEST_ASSERT(dLifetimeTest.Size() == 64u &&
                        dLifetimeTest.IsStreamOrdered() == poolsSupported,
                    "dLifetimeTest state unexpected before RAII teardown");
    }

    CUDA_SYNC_CHECK();
    PBRT_ASSERT(maxRoundTripErr < 1e-6f);
    PBRT_DASSERT(maxRoundTripErr == 0.0f);

    std::printf("[PASS] TestP52AsyncDeviceBufferAndPinnedGpu "
                "(streamOrderedPools=%s, maxErr=%.2e)\n",
                poolsSupported ? "true" : "false", maxRoundTripErr);
    return true;
}

} // namespace pbrt_tests
