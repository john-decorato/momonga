#include "test_gpu_helpers.hpp"
#include "test_harness.hpp"
#include "test_kernels.hpp"

#include "accel/bvh_cache.hpp"
#include "accel/cwbvh_traversal.cuh"
#include "camera/realistic_camera.cuh"
#include "core/cuda_check.cuh"
#include "core/device_buffer.cuh"
#include "core/interval.cuh"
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

    WavefrontIntegrator sharedInteg;
    sharedInteg.Initialize(64u, 64u);

    auto renderAndMeanLum = [&](const SceneData& sd, const CameraParams& cam,
                                RayTraceBackend backend, uint32_t w, uint32_t h, uint32_t spp,
                                int maxDepth, bool& outUsedOptix, bool& outIsTwoLevel,
                                float& outMeanLum, std::vector<float>* outCol = nullptr) -> bool {
        SceneResource res;
        res.Build(sd, 0u, "", backend);
        outUsedOptix = res.UsingOptix();
        outIsTwoLevel = res.IsTwoLevel();
        if (w != 64u || h != 64u) {
            sharedInteg.Resize(w, h);
        }

        std::vector<float> col = RenderResourceLinear(
            sharedInteg, res, cam, MakeTestRenderSettings(maxDepth, false, true), spp, &outMeanLum);
        TEST_ASSERT(!col.empty(), "Non-finite pixel in TestOptixBackendOracle render");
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
    ExrWriteOptions exrOpts;
    exrOpts.compression = ExrCompression::kNone;
    exrOpts.pixelType = ExrPixelType::kFloat;
    exrOpts.multilayer = true;
    TEST_ASSERT(ExportFilmExr(exrPath, integ, 32u, 32u, settings, false, exrOpts),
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
    const CameraParams& cam1 = sd.ActiveCamera();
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
    std::vector<float> ref64 = RenderResourceLinear(res, cam2, settings, kW, kH, 64u);
    TEST_ASSERT(!ref64.empty() && AllFiniteBuffer(noisy4) && AllFiniteBuffer(spatialOut) &&
                    AllFiniteBuffer(temporalOut),
                "Denoiser produced NaN/Inf");
    float noisyRmse = ComputeImageRmse(noisy4, ref64);
    float spatialRmse = ComputeImageRmse(spatialOut, ref64);
    float temporalRmse = ComputeImageRmse(temporalOut, ref64);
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
    TEST_ASSERT(AllFiniteBuffer(oidnOut), "OIDN denoiser produced NaN/Inf");
    float oidnRmse = ComputeImageRmse(oidnOut, ref64);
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
    TEST_ASSERT(AllFiniteBuffer(postShutdownOut), "Post-shutdown denoiser produced NaN/Inf");
    float postShutdownRmse = ComputeImageRmse(postShutdownOut, ref64);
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

    const RenderSettings settings = MakeTestRenderSettings(4);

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
    std::vector<float> cwTriImg =
        RenderResourceLinear(cwbvhTriRes, cam, settings, kW, kH, kSpp, &cwTriLum);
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
        std::vector<float> oxTriImg =
            RenderResourceLinear(optixTriRes, cam, settings, kW, kH, kSpp, &oxTriLum);
        TEST_ASSERT(!oxTriImg.empty(), "OptiX triMotion render produced non-finite values");
        triRmse = ComputeImageRmse(cwTriImg, oxTriImg);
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
    std::vector<float> cwInstImg =
        RenderResourceLinear(cwbvhInstRes, cam, settings, kW, kH, kSpp, &cwInstLum);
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
        std::vector<float> oxInstImg =
            RenderResourceLinear(optixInstRes, cam, settings, kW, kH, kSpp, &oxInstLum);
        TEST_ASSERT(!oxInstImg.empty(), "OptiX instMotion render produced non-finite values");
        instRmse = ComputeImageRmse(cwInstImg, oxInstImg);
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
        return RenderResourceLinear(res, cam, MakeTestRenderSettings(5), kW, kH, kSpp, lumOut);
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
    for (float& elem : perm.m)
        elem = 0.0f;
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
    dOut.Zero();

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
        // NOLINTBEGIN(bugprone-use-after-move)
        TEST_ASSERT(pinned.Empty() && pinned.Size() == 0u && pinned.Capacity() == 0u &&
                        pinned.Data() == nullptr,
                    "PinnedBuffer move constructor did not clear source");
        // NOLINTEND(bugprone-use-after-move)
        TEST_ASSERT(movedCtor.Size() == 128u && movedCtor.Capacity() == 256u &&
                        movedCtor.Data() == origPtr &&
                        fabsf(movedCtor[127] - (127.0f * 1.25f - 3.5f)) < 1e-6f,
                    "PinnedBuffer move constructor did not preserve buffer");

        PinnedBuffer<float> movedAssign(16u);
        movedAssign.Zero();
        movedAssign = std::move(movedCtor);
        // NOLINTBEGIN(bugprone-use-after-move)
        TEST_ASSERT(movedCtor.Empty() && movedCtor.Data() == nullptr,
                    "PinnedBuffer move assignment did not clear source");
        // NOLINTEND(bugprone-use-after-move)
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
        // NOLINTBEGIN(bugprone-use-after-move)
        TEST_ASSERT(dBuf.Empty() && dBuf.Data() == nullptr && !dBuf.IsStreamOrdered(),
                    "DeviceBuffer move constructor did not reset source streamOrdered_");
        // NOLINTEND(bugprone-use-after-move)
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
