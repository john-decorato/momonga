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

        *outRgb =
            RenderResourceLinear(res, cam, MakeTestRenderSettings(4, spectral), 64u, 32u, 16u);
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

    TEST_ASSERT(!rgbCw.empty() && AllFiniteBuffer(rgbCw), "NaN/Inf in CWBVH8 sparse volume render");
    TEST_ASSERT(!rgbOptix.empty() && AllFiniteBuffer(rgbOptix),
                "NaN/Inf in OptiX sparse volume render");
    TEST_ASSERT(!rgbSpec.empty() && AllFiniteBuffer(rgbSpec),
                "NaN/Inf in Spectral sparse volume render");

    Vec3f leftRgb = RoiMeanRgb(rgbCw, 64u, 18u, 12u, 24u, 20u);
    Vec3f midRgb = RoiMeanRgb(rgbCw, 64u, 29u, 12u, 35u, 20u);
    Vec3f rightRgb = RoiMeanRgb(rgbCw, 64u, 40u, 12u, 46u, 20u);

    TEST_ASSERT(Luminance(leftRgb) > 0.15f && Luminance(rightRgb) > 0.15f,
                "Expected both rotated/translated volume instances to scatter brightly");
    TEST_ASSERT(Luminance(midRgb) < 0.01f, "Expected empty gap between separated volume instances");
    TEST_ASSERT(leftRgb.x > leftRgb.z * 4.0f && rightRgb.x > rightRgb.z * 4.0f,
                "Expected spatially varying red-orange volume albedo channel on GPU");

    Vec3f allCw = MeanImageRgb(rgbCw);
    Vec3f allOptix = MeanImageRgb(rgbOptix);
    Vec3f allSpec = MeanImageRgb(rgbSpec);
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

        std::vector<float> refImg = RenderSceneLinear(base, cam, MakeTestRenderSettings(4), 32u,
                                                      32u, 4u, RayTraceBackend::kCWBVH8);
        Vec3f refCenter = RoiMeanRgb(refImg, 32u, 15u, 15u, 17u, 17u);
        Vec3f refOutside = RoiMeanRgb(refImg, 32u, 1u, 15u, 3u, 17u);

        SceneData cubeSc = base;
        int32_t medId = static_cast<int32_t>(cubeSc.media.size());
        cubeSc.media.push_back(MakeMeshBoundedHomogeneousMedium(
            Vec3f(0.45f, 0.25f, 0.70f), Vec3f(0.0f), 0.0f, Vec3f(0.0f), 10u));
        uint32_t mIface = attachInterfaceMaterial(cubeSc, medId, -1);
        AddBox(cubeSc, Point3f(-0.3f, -0.3f, -3.0f), Point3f(0.3f, 0.3f, -1.0f),
               Point3f(0.0f, 0.0f, -2.0f), 0.0f, mIface);

        std::vector<float> cwImg = RenderSceneLinear(cubeSc, cam, MakeTestRenderSettings(4), 32u,
                                                     32u, 4u, RayTraceBackend::kCWBVH8);
        std::vector<float> oxImg = RenderSceneLinear(cubeSc, cam, MakeTestRenderSettings(4), 32u,
                                                     32u, 4u, RayTraceBackend::kOptiX);

        Vec3f cwCenter = RoiMeanRgb(cwImg, 32u, 15u, 15u, 17u, 17u);
        Vec3f oxCenter = RoiMeanRgb(oxImg, 32u, 15u, 15u, 17u, 17u);
        Vec3f cwOutside = RoiMeanRgb(cwImg, 32u, 1u, 15u, 3u, 17u);
        Vec3f oxOutside = RoiMeanRgb(oxImg, 32u, 1u, 15u, 3u, 17u);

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

        std::vector<float> emCw = RenderSceneLinear(emitSc, cam, MakeTestRenderSettings(4), 32u,
                                                    32u, 16u, RayTraceBackend::kCWBVH8);
        std::vector<float> emOx = RenderSceneLinear(emitSc, cam, MakeTestRenderSettings(4), 32u,
                                                    32u, 16u, RayTraceBackend::kOptiX);
        Vec3f emInCw = RoiMeanRgb(emCw, 32u, 14u, 14u, 18u, 18u);
        Vec3f emOutCw = RoiMeanRgb(emCw, 32u, 1u, 14u, 3u, 18u);
        Vec3f emInOx = RoiMeanRgb(emOx, 32u, 14u, 14u, 18u, 18u);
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
        std::vector<float> shCw = RenderSceneLinear(shSc, cam, MakeTestRenderSettings(1), 32u, 32u,
                                                    4u, RayTraceBackend::kCWBVH8);
        std::vector<float> shOx = RenderSceneLinear(shSc, cam, MakeTestRenderSettings(1), 32u, 32u,
                                                    4u, RayTraceBackend::kOptiX);

        // Center pixel sees floor at (0,0,0) under box; far left sees unshadowed floor
        Vec3f underCw = RoiMeanRgb(shCw, 32u, 15u, 15u, 17u, 17u);
        Vec3f underOx = RoiMeanRgb(shOx, 32u, 15u, 15u, 17u, 17u);
        Vec3f litCw = RoiMeanRgb(shCw, 32u, 1u, 15u, 3u, 17u);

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

        std::vector<float> ptCw = RenderSceneLinear(ptSc, cam, MakeTestRenderSettings(2), 16u, 16u,
                                                    4u, RayTraceBackend::kCWBVH8);
        std::vector<float> ptOx = RenderSceneLinear(ptSc, cam, MakeTestRenderSettings(2), 16u, 16u,
                                                    4u, RayTraceBackend::kOptiX);
        Vec3f cCw = PixelRgb(ptCw, 16u, 8u, 8u);
        Vec3f cOx = PixelRgb(ptOx, 16u, 8u, 8u);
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

        std::vector<float> cmCw = RenderSceneLinear(cmSc, cam, MakeTestRenderSettings(2), 16u, 16u,
                                                    4u, RayTraceBackend::kCWBVH8);
        std::vector<float> cmOx = RenderSceneLinear(cmSc, cam, MakeTestRenderSettings(2), 16u, 16u,
                                                    4u, RayTraceBackend::kOptiX);
        Vec3f cCw = PixelRgb(cmCw, 16u, 8u, 8u);
        Vec3f cOx = PixelRgb(cmOx, 16u, 8u, 8u);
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

        std::vector<float> subCw = RenderSceneLinear(subSc, cam, MakeTestRenderSettings(8, false),
                                                     32u, 32u, 16u, RayTraceBackend::kCWBVH8);
        std::vector<float> subOx = RenderSceneLinear(subSc, cam, MakeTestRenderSettings(8, false),
                                                     32u, 32u, 16u, RayTraceBackend::kOptiX);
        std::vector<float> subSpec = RenderSceneLinear(subSc, cam, MakeTestRenderSettings(8, true),
                                                       32u, 32u, 16u, RayTraceBackend::kCWBVH8);

        TEST_ASSERT(!subCw.empty() && AllFiniteBuffer(subCw),
                    "NaN/Inf in CWBVH8 submerged dielectric scene");
        TEST_ASSERT(!subOx.empty() && AllFiniteBuffer(subOx),
                    "NaN/Inf in OptiX submerged dielectric scene");
        TEST_ASSERT(!subSpec.empty() && AllFiniteBuffer(subSpec),
                    "NaN/Inf in Spectral submerged dielectric scene");

        Vec3f meanCw = RoiMeanRgb(subCw, 32u, 6u, 8u, 26u, 26u);
        Vec3f meanOx = RoiMeanRgb(subOx, 32u, 6u, 8u, 26u, 26u);
        Vec3f meanSpec = RoiMeanRgb(subSpec, 32u, 6u, 8u, 26u, 26u);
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
        std::vector<float> midCw = RenderResourceLinear(cwRes, camMid, kW, kH, 8u, 2, &midLumCw);
        std::vector<float> midOx = RenderResourceLinear(oxRes, camMid, kW, kH, 8u, 2, &midLumOx);
        TEST_ASSERT(!midCw.empty() && !midOx.empty(), "Midpoint 150 deg render non-finite");

        Vec3f slerpSpotCw = RoiMeanRgb(midCw, kW, 34u, 12u, 40u, 18u);
        Vec3f slerpSpotOx = RoiMeanRgb(midOx, kW, 34u, 12u, 40u, 18u);
        Vec3f shrinkSpotCw = RoiMeanRgb(midCw, kW, 31u, 25u, 36u, 30u);
        if (!(slerpSpotCw.x > 0.35f && slerpSpotCw.x > slerpSpotCw.z * 3.0f &&
              slerpSpotOx.x > 0.35f && slerpSpotOx.x > slerpSpotOx.z * 3.0f)) {
            std::fprintf(stderr,
                         "  [DIAG] TestP25 rotMid: midLumCw=%.4f midLumOx=%.4f "
                         "slerpCw=(%.3f,%.3f,%.3f) slerpOx=(%.3f,%.3f,%.3f) "
                         "shrinkCw=(%.3f,%.3f,%.3f) midRmse=%.4f\n",
                         midLumCw, midLumOx, slerpSpotCw.x, slerpSpotCw.y, slerpSpotCw.z,
                         slerpSpotOx.x, slerpSpotOx.y, slerpSpotOx.z, shrinkSpotCw.x,
                         shrinkSpotCw.y, shrinkSpotCw.z, ComputeImageRmse(midCw, midOx));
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
        std::vector<float> cwImg = RenderResourceLinear(cwRes, camBlur, kW, kH, 24u, 3, &cwLum);
        std::vector<float> oxImg = RenderResourceLinear(oxRes, camBlur, kW, kH, 24u, 3, &oxLum);
        rotParityRmse = ComputeImageRmse(cwImg, oxImg);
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
        std::vector<float> imgStatic =
            RenderResourceLinear(res, staticCam, 32u, 32u, 8u, 2, &lStatic);
        std::vector<float> imgClosed =
            RenderResourceLinear(res, closedShutterCam, 32u, 32u, 8u, 2, &lClosed);
        float closedDiff = ComputeImageRmse(imgStatic, imgClosed);
        TEST_ASSERT(closedDiff < 1e-4f,
                    "Camera with [0.0, 0.0] shutter blurred instead of staying sharp");

        CameraParams panCam = closedShutterCam;
        panCam.shutterOpen = 0.2f;
        panCam.shutterClose = 0.8f;
        panCam.motionKeyframes[0].time = 0.2f;
        panCam.motionKeyframes[1].time = 0.8f;
        float lPan = 0.0f;
        std::vector<float> imgPan = RenderResourceLinear(res, panCam, 32u, 32u, 16u, 2, &lPan);
        float panVsStatic = ComputeImageRmse(imgStatic, imgPan);
        Vec3f panCenter = RoiMeanRgb(imgPan, 32u, 8u, 8u, 24u, 24u);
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
        std::vector<float> img2k = RenderResourceLinear(res, cam2k, 32u, 32u, 16u, 2, &l2k);
        std::vector<float> img3k = RenderResourceLinear(res, cam3k, 32u, 32u, 16u, 2, &l3k);
        cam3KeyDiff = ComputeImageRmse(img2k, img3k);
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
        std::vector<float> imgCw = RenderResourceLinear(cwArc, camMid, 32u, 32u, 8u, 2, &lCw);
        std::vector<float> imgOx = RenderResourceLinear(oxArc, camMid, 32u, 32u, 8u, 2, &lOx);
        std::vector<float> imgChord =
            RenderResourceLinear(cwChord, camMid, 32u, 32u, 8u, 2, &lChord);

        Vec3f centerCw = RoiMeanRgb(imgCw, 32u, 13u, 13u, 19u, 19u);
        Vec3f centerOx = RoiMeanRgb(imgOx, 32u, 13u, 13u, 19u, 19u);
        Vec3f centerChord = RoiMeanRgb(imgChord, 32u, 13u, 13u, 19u, 19u);
        arcParityRmse = ComputeImageRmse(imgCw, imgOx);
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
        for (auto& triNormMot : nrmSc.triNormalMotion) {
            triNormMot.dn0 = dn;
            triNormMot.dn1 = dn;
            triNormMot.dn2 = dn;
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
        std::vector<float> imgDynCw = RenderResourceLinear(resDynCw, cam, 32u, 32u, 4u, 2, &lDynCw);
        std::vector<float> imgDynOx = RenderResourceLinear(resDynOx, cam, 32u, 32u, 4u, 2, &lDynOx);
        std::vector<float> imgStatCw =
            RenderResourceLinear(resStatCw, cam, 32u, 32u, 4u, 2, &lStatCw);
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
        std::vector<float> imgUmCw =
            RenderResourceLinear(resUvMotCw, camEnd, 32u, 32u, 8u, 2, &lUmCw);
        std::vector<float> imgUmOx =
            RenderResourceLinear(resUvMotOx, camEnd, 32u, 32u, 8u, 2, &lUmOx);
        std::vector<float> imgUs = RenderResourceLinear(resUvStatCw, camEnd, 32u, 32u, 8u, 2, &lUs);
        uvScaleRmse = std::max(ComputeImageRmse(imgUmCw, imgUs), ComputeImageRmse(imgUmOx, imgUs));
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
        std::vector<float> imgCw = RenderResourceLinear(cwComb, cam, kW, kH, 16u, 3, &lCw);
        std::vector<float> imgOx = RenderResourceLinear(oxComb, cam, kW, kH, 16u, 3, &lOx);
        std::vector<float> imgIo = RenderResourceLinear(cwInstOnly, cam, kW, kH, 16u, 3, &lIo);
        combinedParityRmse = ComputeImageRmse(imgCw, imgOx);
        float vsInstOnly = ComputeImageRmse(imgCw, imgIo);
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
        std::vector<float> imgCwRefit = RenderResourceLinear(cwComb, cam, kW, kH, 8u, 3, &lCwRefit);
        std::vector<float> imgOxRefit = RenderResourceLinear(oxComb, cam, kW, kH, 8u, 3, &lOxRefit);
        TEST_ASSERT(ComputeImageRmse(imgCwRefit, imgOxRefit) < 0.025f,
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
        std::vector<float> imgCwF = RenderResourceLinear(cwFlat, cam, kW, kH, 16u, 2, &lCwF);
        std::vector<float> imgOxF = RenderResourceLinear(oxFlat, cam, kW, kH, 16u, 2, &lOxF);
        stbvhFlatRmse = ComputeImageRmse(imgCwF, imgOxF);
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
        std::vector<float> imgCwT = RenderResourceLinear(cwTlas, cam, kW, kH, 16u, 2, &lCwT);
        std::vector<float> imgOxT = RenderResourceLinear(oxTlas, cam, kW, kH, 16u, 2, &lOxT);
        stbvhTlasRmse = ComputeImageRmse(imgCwT, imgOxT);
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

} // namespace pbrt_tests
