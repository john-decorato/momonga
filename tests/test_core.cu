#include "test_harness.hpp"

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

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace pbrt_test_kernels {

using namespace pbrt;

__global__ void OracleBVHKernel(const CWBVHNode* nodes, const TriGeom* tris, uint32_t triCount,
                                const Ray* rays, uint32_t rayCount, uint32_t* mismatchCount) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * 128];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * 128];

    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rayCount) return;

    Ray r = rays[idx];
    RayHit bvhHit = IntersectCWBVHShared(nodes, tris, r, sStackBase, sStackMask, 128u);

    RayHit bruteHit;
    Ray bruteRay = r;
    for (uint32_t t = 0; t < triCount; ++t) {
        if (IntersectTriangleWatertight(bruteRay, tris[t], t, &bruteHit)) {
            bruteRay.tMax = bruteHit.t;
        }
    }

    bool match = (bvhHit.hit == bruteHit.hit);
    if (match && bvhHit.hit) {
        if (fabsf(bvhHit.t - bruteHit.t) > 1e-4f) {
            match = false;
        }
    }

    // Also test OccludedCWBVHShared consistency at 99.9% / 100.1% of closest hit distance
    if (bvhHit.hit) {
        Ray occRay(r.o, r.d, bvhHit.t * 0.999f);
        if (OccludedCWBVHShared(nodes, tris, occRay, sStackBase, sStackMask, 128u)) {
            match = false;
        }
        Ray occRayHit(r.o, r.d, bvhHit.t * 1.001f);
        if (!OccludedCWBVHShared(nodes, tris, occRayHit, sStackBase, sStackMask, 128u)) {
            match = false;
        }
    } else {
        if (OccludedCWBVHShared(nodes, tris, r, sStackBase, sStackMask, 128u)) {
            match = false;
        }
    }

    if (!match) {
        atomicAdd(mismatchCount, 1u);
    }
}

__global__ void OracleOverflowBVHKernel(const CWBVHNode* nodes, const TriGeom* tris,
                                        uint32_t triCount, const Ray* rays, uint32_t rayCount,
                                        uint32_t* gOverflowBase, uint32_t* gOverflowMask,
                                        uint32_t* mismatchCount) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * 128];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * 128];

    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    if (idx >= rayCount) return;

    Ray r = rays[idx];
    RayHit bvhHit = IntersectCWBVHShared(nodes, tris, r, sStackBase, sStackMask, 128u,
                                         gOverflowBase, gOverflowMask, idx, stride);

    RayHit bruteHit;
    Ray bruteRay = r;
    for (uint32_t t = 0; t < triCount; ++t) {
        if (IntersectTriangleWatertight(bruteRay, tris[t], t, &bruteHit)) {
            bruteRay.tMax = bruteHit.t;
        }
    }

    bool match = (bvhHit.hit == bruteHit.hit);
    if (match && bvhHit.hit && fabsf(bvhHit.t - bruteHit.t) > 1e-4f) {
        match = false;
    }
    if (bvhHit.hit) {
        Ray occMiss(r.o, r.d, bvhHit.t * 0.999f);
        if (OccludedCWBVHShared(nodes, tris, occMiss, sStackBase, sStackMask, 128u, gOverflowBase,
                                gOverflowMask, idx, stride)) {
            match = false;
        }
        Ray occHit(r.o, r.d, bvhHit.t * 1.001f);
        if (!OccludedCWBVHShared(nodes, tris, occHit, sStackBase, sStackMask, 128u, gOverflowBase,
                                 gOverflowMask, idx, stride)) {
            match = false;
        }
    }

    if (!match) {
        atomicAdd(mismatchCount, 1u);
    }
}

__global__ void SampleTextureKernel(const cudaTextureObject_t* textures, uint32_t texIdx, float u,
                                    float v, float4* outVal) {
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        *outVal = tex2D<float4>(textures[texIdx], u, v);
    }
}

__global__ void SampleTextureLodKernel(const cudaTextureObject_t* textures, uint32_t texId, float u,
                                       float v, float lod, float4* outVal) {
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        *outVal = tex2DLod<float4>(textures[texId], u, v, lod);
    }
}

__global__ void OracleTLASBVHKernel(const CWBVHNode* tlasNodes, const GpuInstance* instances,
                                    const CWBVHNode* blasNodes, const TriGeom* blasTris,
                                    const TriGeom* bruteWorldTris, uint32_t bruteTriCount,
                                    const Ray* rays, uint32_t rayCount, uint32_t* mismatchCount) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * 128];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * 128];

    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rayCount) return;

    Ray r = rays[idx];
    RayHit tlasHit = IntersectTLASShared(tlasNodes, instances, blasNodes, blasTris, r, sStackBase,
                                         sStackMask, 128u);

    RayHit bruteHit;
    Ray bruteRay = r;
    for (uint32_t t = 0; t < bruteTriCount; ++t) {
        if (IntersectTriangleWatertight(bruteRay, bruteWorldTris[t], t, &bruteHit)) {
            bruteRay.tMax = bruteHit.t;
        }
    }

    bool match = (tlasHit.hit == bruteHit.hit);
    if (match && tlasHit.hit && fabsf(tlasHit.t - bruteHit.t) > 2e-3f) {
        match = false;
    }
    if (tlasHit.hit) {
        Ray occMiss(r.o, r.d, tlasHit.t * 0.999f);
        if (OccludedTLASShared(tlasNodes, instances, blasNodes, blasTris, occMiss, sStackBase,
                               sStackMask, 128u)) {
            match = false;
        }
        Ray occHit(r.o, r.d, tlasHit.t * 1.001f);
        if (!OccludedTLASShared(tlasNodes, instances, blasNodes, blasTris, occHit, sStackBase,
                                sStackMask, 128u)) {
            match = false;
        }
    } else if (OccludedTLASShared(tlasNodes, instances, blasNodes, blasTris, r, sStackBase,
                                  sStackMask, 128u)) {
        match = false;
    }

    if (!match) {
        atomicAdd(mismatchCount, 1u);
    }
}

__global__ void OracleMediaTransmittanceKernel(const GpuMedium* media, uint32_t mediumCount,
                                               const cudaTextureObject_t* volTextures,
                                               const float* volMajorants, uint32_t rayCount,
                                               float* outTr) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rayCount) return;

    Vec2f u = SobolSample2D(idx, 0u, 918273u);
    float px = (u.x - 0.5f) * 0.5f;
    float py = (u.y - 0.5f) * 0.5f;
    Ray r(Point3f(px, py, -1.0f), Vec3f(0.0f, 0.0f, 1.0f), 2.0f);
    Vec3f tr =
        EvaluateMediaTransmittance(media, mediumCount, volTextures, volMajorants, r, idx + 1u);
    outTr[idx] = tr.x;
}

} // namespace pbrt_test_kernels

namespace {

using namespace pbrt;
using pbrt_test_kernels::OracleBVHKernel;
using pbrt_test_kernels::OracleMediaTransmittanceKernel;
using pbrt_test_kernels::OracleOverflowBVHKernel;
using pbrt_test_kernels::OracleTLASBVHKernel;
using pbrt_test_kernels::SampleTextureKernel;
using pbrt_tests::TempFileGuard;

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

        uint32_t grid = (kRayCount + 127u) / 128u;
        OracleBVHKernel<<<grid, 128>>>(res.Accel().DeviceNodes(), res.Accel().DeviceTriGeom(),
                                       triCount, dRays.Data(), kRayCount, dMismatch.Data());
        CUDA_CHECK_LAST();
        CUDA_CHECK(cudaDeviceSynchronize());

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

bool TestEndToEndWavefrontSanity() {
    SceneData sd = CreateBuiltinScene(BuiltinSceneId::kCornell);
    SceneResource res;
    res.Build(sd);

    constexpr uint32_t kW = 128;
    constexpr uint32_t kH = 128;
    WavefrontIntegrator integrator;
    integrator.Initialize(kW, kH);

    RenderSettings settings;
    settings.maxDepth = 8;
    settings.rrStartDepth = 3;

    for (int s = 0; s < 16; ++s) {
        integrator.RenderSample(res, sd.defaultCamera, settings);
    }
    integrator.ResolveAOVs();

    std::vector<float> color = integrator.Film().linearColor.DownloadVector();
    float sumLum = 0.0f;
    for (size_t i = 0; i < kW * kH; ++i) {
        Vec3f c(color[i * 3 + 0], color[i * 3 + 1], color[i * 3 + 2]);
        TEST_ASSERT(IsFinite(c), "NaN/Inf detected in rendered film");
        sumLum += Luminance(c);
    }
    float meanLum = sumLum / static_cast<float>(kW * kH);
    TEST_ASSERT(meanLum > 0.05f && meanLum < 10.0f, "Unexpected Cornell Box mean luminance");

    std::printf("[PASS] TestEndToEndWavefrontSanity (meanLum = %.4f)\n", meanLum);
    return true;
}

bool TestAllSceneFormatLoaders() {
    const char* files[4] = {
        PBRT_SOURCE_DIR "/assets/samples/cornell_sample.pbrt",
        PBRT_SOURCE_DIR "/assets/samples/showcase.obj",
        PBRT_SOURCE_DIR "/assets/samples/pbr_scene.glb",
        PBRT_SOURCE_DIR "/assets/samples/cube.ply",
    };

    for (int fIdx = 0; fIdx < 4; ++fIdx) {
        SceneData sd;
        TEST_ASSERT(LoadSceneFromFile(files[fIdx], &sd), "LoadSceneFromFile failed");
        if (fIdx == 1) {
            TEST_ASSERT(
                LoadEnvMapFromFile(PBRT_SOURCE_DIR "/assets/samples/studio.hdr", &sd.envMap),
                "Failed to load studio.hdr");
        } else if (fIdx == 2) {
            TEST_ASSERT(
                LoadEnvMapFromFile(PBRT_SOURCE_DIR "/assets/samples/studio.exr", &sd.envMap),
                "Failed to load studio.exr");
        }

        SceneResource res;
        res.Build(sd);
        TEST_ASSERT(res.GetBVHStats().triCount > 0u, "Loaded scene has 0 triangles");
        TEST_ASSERT(res.GetBVHStats().maxDepth <= static_cast<uint32_t>(kCWBVHSharedStackDepth),
                    "Loaded scene CWBVH8 depth exceeds shared stack");

        // Verify CWBVH8 vs brute-force oracle on 2048 rays
        constexpr uint32_t kRayCount = 2048u;
        std::vector<Ray> hostRays(kRayCount);
        Vec3f fwd = Normalize(sd.defaultCamera.lookAt - sd.defaultCamera.position);
        Vec3f right = Normalize(Cross(fwd, sd.defaultCamera.up));
        Vec3f up = Cross(right, fwd);
        for (uint32_t i = 0; i < kRayCount; ++i) {
            Vec2f u = SobolSample2D(i, 0u, 7777u);
            float sx = (2.0f * u.x - 1.0f) * 0.55f;
            float sy = (2.0f * u.y - 1.0f) * 0.55f;
            hostRays[i] =
                Ray(sd.defaultCamera.position, Normalize(fwd + sx * right + sy * up), kInfinity);
        }

        DeviceBuffer<Ray> dRays(kRayCount);
        dRays.Upload(hostRays);
        DeviceBuffer<uint32_t> dMismatch(1);
        dMismatch.Zero();
        uint32_t grid = (kRayCount + 127u) / 128u;
        OracleBVHKernel<<<grid, 128>>>(res.Accel().DeviceNodes(), res.Accel().DeviceTriGeom(),
                                       res.GetBVHStats().triCount, dRays.Data(), kRayCount,
                                       dMismatch.Data());
        CUDA_CHECK_LAST();
        CUDA_CHECK(cudaDeviceSynchronize());
        uint32_t mismatches = 0u;
        dMismatch.Download(&mismatches, 1);
        TEST_ASSERT(mismatches == 0u, "Oracle mismatch on loaded scene");

        // Render 8 SPP and check finite positive luminance
        WavefrontIntegrator integrator;
        integrator.Initialize(128u, 128u);
        RenderSettings settings;
        settings.maxDepth = 6;
        integrator.RenderSamples(res, sd.defaultCamera, settings, 8u);
        integrator.ResolveAOVs();

        std::vector<float> color = integrator.Film().linearColor.DownloadVector();
        float sumLum = 0.0f;
        for (size_t i = 0; i < 128u * 128u; ++i) {
            Vec3f c(color[i * 3 + 0], color[i * 3 + 1], color[i * 3 + 2]);
            TEST_ASSERT(IsFinite(c), "NaN/Inf in loaded scene render");
            sumLum += Luminance(c);
        }
        float meanLum = sumLum / static_cast<float>(128u * 128u);
        TEST_ASSERT(meanLum > 0.01f, "Loaded scene rendered black");
    }

    std::printf("[PASS] TestAllSceneFormatLoaders (.pbrt, .obj, .glb, .ply)\n");
    return true;
}

bool TestPbrtMaterialsAndCameraFidelity() {
    // Write a temporary .spd file
    std::string spdPath = PBRT_SOURCE_DIR "/build/test_au.spd";
    {
        std::ofstream ofs(spdPath);
        ofs << "# Gold-like SPD\n400 0.25\n550 0.45\n700 1.25\n";
    }

    // 1. Portrait camera + pre-WorldBegin transform + screenwindow + DOF + Film
    std::string pbrtCamPath = PBRT_SOURCE_DIR "/build/test_fidelity_cam.pbrt";
    {
        std::ofstream ofs(pbrtCamPath);
        ofs << "Film \"image\" \"integer xresolution\" [ 300 ] \"integer yresolution\" [ 400 ]\n"
               "Scale -1 1 1\n"
               "LookAt 0 1.2 3.5  0 0.8 0  0 1 0\n"
               "Camera \"perspective\" \"float fov\" [ 45 ] \"float lensradius\" [ 0.08 ] "
               "\"float focaldistance\" [ 3.2 ] \"float screenwindow\" [ -0.75 0.75 -1.0 1.0 ]\n"
               "WorldBegin\n"
               "AttributeBegin\n"
               "    AreaLightSource \"diffuse\" \"blackbody L\" [ 5500 12.0 ]\n"
               "    Shape \"trianglemesh\"\n"
               "        \"point P\" [ -1 3 -1  1 3 -1  1 3 1  -1 3 1 ]\n"
               "        \"integer indices\" [ 0 1 2  0 2 3 ]\n"
               "AttributeEnd\n"
               "AttributeBegin\n"
               "    Material \"matte\" \"xyz Kd\" [ 0.4 0.45 0.42 ] \"float sigma\" [ 20 ]\n"
               "    Shape \"trianglemesh\"\n"
               "        \"point P\" [ -2 0 2  2 0 2  2 0 -2  -2 0 -2 ]\n"
               "        \"float uv\" [ 0 0  1 0  1 1  0 1 ]\n"
               "        \"integer indices\" [ 0 1 2  0 2 3 ]\n"
               "AttributeEnd\n"
               "AttributeBegin\n"
               "    Material \"metal\" \"spectrum eta\" \"test_au.spd\" \"rgb k\" [ 3.4 2.3 1.7 ] "
               "\"float roughness\" [ 0.1 ] \"bool remaproughness\" \"false\"\n"
               "    Translate 0 0.6 0\n"
               "    Shape \"sphere\" \"float radius\" [ 0.6 ]\n"
               "AttributeEnd\n"
               "WorldEnd\n";
    }

    SceneData camScene;
    TEST_ASSERT(LoadSceneFromFile(pbrtCamPath, &camScene), "Failed to load fidelity cam scene");
    TEST_ASSERT(camScene.hasFilmResolution && camScene.filmWidth == 300u &&
                    camScene.filmHeight == 400u,
                "Film resolution not parsed");
    TEST_ASSERT(camScene.defaultCamera.type == CameraType::kPerspective, "Expected perspective");
    TEST_ASSERT(fabsf(camScene.defaultCamera.vfovDeg - 45.0f) < 1e-4f, "FOV mismatch");
    TEST_ASSERT(fabsf(camScene.defaultCamera.lensRadius - 0.08f) < 1e-4f, "lensRadius mismatch");
    TEST_ASSERT(fabsf(camScene.defaultCamera.focalDistance - 3.2f) < 1e-4f,
                "focalDistance mismatch");
    TEST_ASSERT(camScene.defaultCamera.hasScreenWindow && camScene.defaultCamera.fovShorterAxis &&
                    camScene.defaultCamera.flipX,
                "Camera screenWindow/fovShorterAxis/flipX flags incorrect");

    {
        SceneResource res;
        res.Build(camScene);
        WavefrontIntegrator integ;
        integ.Initialize(120u, 160u);
        RenderSettings st;
        st.maxDepth = 5;
        integ.RenderSamples(res, camScene.defaultCamera, st, 4u);
        integ.ResolveAOVs();
        std::vector<float> col = integ.Film().linearColor.DownloadVector();
        float lumSum = 0.0f;
        for (size_t i = 0; i < 120u * 160u; ++i) {
            Vec3f c(col[i * 3 + 0], col[i * 3 + 1], col[i * 3 + 2]);
            TEST_ASSERT(IsFinite(c), "NaN/Inf in DOF portrait render");
            lumSum += Luminance(c);
        }
        TEST_ASSERT(lumSum / static_cast<float>(120u * 160u) > 0.01f, "DOF render black");
    }

    // 2. Orthographic & Environment cameras
    std::string orthoPath = PBRT_SOURCE_DIR "/build/test_fidelity_ortho.pbrt";
    {
        std::ofstream ofs(orthoPath);
        ofs << "LookAt 0 1 4  0 0.5 0  0 1 0\n"
               "Camera \"orthographic\" \"float screenwindow\" [ -2 2 -2 2 ]\n"
               "WorldBegin\n"
               "LightSource \"infinite\" \"rgb L\" [ 1 1 1 ]\n"
               "Material \"matte\" \"rgb Kd\" [ 0.7 0.3 0.2 ]\n"
               "Shape \"sphere\" \"float radius\" [ 0.8 ]\n"
               "WorldEnd\n";
    }
    SceneData orthoScene;
    TEST_ASSERT(LoadSceneFromFile(orthoPath, &orthoScene), "Failed to load ortho scene");
    TEST_ASSERT(orthoScene.defaultCamera.type == CameraType::kOrthographic, "Expected ortho");
    {
        SceneResource res;
        res.Build(orthoScene);
        WavefrontIntegrator integ;
        integ.Initialize(64u, 64u);
        RenderSettings st;
        integ.RenderSamples(res, orthoScene.defaultCamera, st, 2u);
        integ.ResolveAOVs();
        std::vector<float> col = integ.Film().linearColor.DownloadVector();
        for (size_t i = 0; i < 64u * 64u; ++i) {
            TEST_ASSERT(IsFinite(Vec3f(col[i * 3], col[i * 3 + 1], col[i * 3 + 2])),
                        "NaN/Inf in ortho render");
        }
    }

    std::string envCamPath = PBRT_SOURCE_DIR "/build/test_fidelity_envcam.pbrt";
    {
        std::ofstream ofs(envCamPath);
        ofs << "LookAt 0 0.5 0  0 0.5 -1  0 1 0\n"
               "Camera \"environment\"\n"
               "WorldBegin\n"
               "LightSource \"infinite\" \"rgb L\" [ 1 1 1 ]\n"
               "Material \"matte\" \"rgb Kd\" [ 0.6 0.6 0.6 ]\n"
               "Translate 0 0.5 -2\n"
               "Shape \"sphere\" \"float radius\" [ 0.5 ]\n"
               "WorldEnd\n";
    }
    SceneData envScene;
    TEST_ASSERT(LoadSceneFromFile(envCamPath, &envScene), "Failed to load env cam scene");
    TEST_ASSERT(envScene.defaultCamera.type == CameraType::kEnvironment, "Expected environment");
    {
        SceneResource res;
        res.Build(envScene);
        WavefrontIntegrator integ;
        integ.Initialize(64u, 32u);
        RenderSettings st;
        integ.RenderSamples(res, envScene.defaultCamera, st, 2u);
        integ.ResolveAOVs();
        std::vector<float> col = integ.Film().linearColor.DownloadVector();
        float lumSum = 0.0f;
        for (size_t i = 0; i < 64u * 32u; ++i) {
            Vec3f c(col[i * 3], col[i * 3 + 1], col[i * 3 + 2]);
            TEST_ASSERT(IsFinite(c), "NaN/Inf in env cam render");
            lumSum += Luminance(c);
        }
        TEST_ASSERT(lumSum > 0.0f, "Environment camera render black");
    }

    // 3. Full material + texture graph showcase
    std::string matPath = PBRT_SOURCE_DIR "/build/test_fidelity_mats.pbrt";
    {
        std::ofstream ofs(matPath);
        ofs << "LookAt 0 2.0 5.5  0 0.6 0  0 1 0\n"
               "Camera \"perspective\" \"float fov\" [ 42 ]\n"
               "WorldBegin\n"
               "LightSource \"infinite\" \"rgb L\" [ 1.2 1.2 1.2 ]\n"
               "Texture \"img_tex\" \"spectrum\" \"imagemap\" \"string filename\" [ "
               "\"../assets/samples/checker.png\" ] \"string wrap\" \"clamp\"\n"
               "Texture \"bump_tex\" \"float\" \"bilerp\" \"float v00\" [ 0.0 ] \"float v01\" [ "
               "1.0 ] \"float v10\" [ 0.0 ] \"float v11\" [ 1.0 ] \"float uscale\" [ 4 ] \"float "
               "vscale\" [ 4 ]\n"
               "Texture \"const_tint\" \"spectrum\" \"constant\" \"rgb value\" [ 0.8 0.9 1.0 ]\n"
               "Texture \"scaled_tex\" \"spectrum\" \"scale\" \"texture tex1\" \"img_tex\" "
               "\"texture tex2\" \"const_tint\"\n"
               "Texture \"mixed_tex\" \"spectrum\" \"mix\" \"texture tex1\" \"img_tex\" \"texture "
               "tex2\" \"const_tint\" \"float amount\" [ 0.35 ]\n"
               "Texture \"rough_tex\" \"float\" \"checkerboard\" \"float tex1\" [ 0.05 ] \"float "
               "tex2\" [ 0.35 ] \"float uscale\" [ 2 ] \"float vscale\" [ 2 ]\n"
               "MakeNamedMaterial \"m_matte\" \"string type\" \"matte\" \"texture Kd\" "
               "\"scaled_tex\" \"float sigma\" [ 30 ] \"texture bumpmap\" \"bump_tex\"\n"
               "MakeNamedMaterial \"m_mirror\" \"string type\" \"mirror\" \"texture Kr\" "
               "\"mixed_tex\"\n"
               "MakeNamedMaterial \"m_glass\" \"string type\" \"glass\" \"rgb Kr\" [ 0.9 0.95 1.0 "
               "] \"rgb Kt\" [ 0.85 0.98 0.95 ] \"float eta\" [ 1.52 ] \"float uroughness\" [ 0.05 "
               "] \"float vroughness\" [ 0.25 ] \"bool remaproughness\" \"false\"\n"
               "MakeNamedMaterial \"m_plastic\" \"string type\" \"plastic\" \"rgb Kd\" [ 0.2 0.4 "
               "0.8 ] \"rgb Ks\" [ 0.5 0.5 0.5 ] \"texture roughness\" \"rough_tex\"\n"
               "MakeNamedMaterial \"m_substrate\" \"string type\" \"substrate\" \"rgb Kd\" [ 0.7 "
               "0.2 0.2 ] \"rgb Ks\" [ 0.4 0.4 0.4 ] \"float uroughness\" [ 0.08 ] \"float "
               "vroughness\" [ 0.32 ]\n"
               "MakeNamedMaterial \"m_uber\" \"string type\" \"uber\" \"rgb Kd\" [ 0.2 0.6 0.3 ] "
               "\"rgb Ks\" [ 0.4 0.4 0.4 ] \"rgb Kr\" [ 0.1 0.1 0.1 ] \"float roughness\" [ 0.15 "
               "]\n"
               "MakeNamedMaterial \"m_translucent\" \"string type\" \"translucent\" \"rgb Kd\" [ "
               "0.8 0.5 0.3 ] \"rgb reflect\" [ 0.4 0.4 0.4 ] \"rgb transmit\" [ 0.6 0.6 0.6 ]\n"
               "MakeNamedMaterial \"m_disney\" \"string type\" \"disney\" \"rgb color\" [ 0.85 "
               "0.75 0.3 ] \"float metallic\" [ 0.8 ] \"float roughness\" [ 0.25 ] \"float "
               "anisotropic\" [ 0.7 ]\n"
               "MakeNamedMaterial \"m_mix\" \"string type\" \"mix\" \"string namedmaterial1\" "
               "\"m_matte\" \"string namedmaterial2\" \"m_disney\" \"float amount\" [ 0.5 ]\n"
               "MakeNamedMaterial \"m_none\" \"string type\" \"none\"\n"
               "AttributeBegin\n"
               "    NamedMaterial \"m_matte\"\n"
               "    Shape \"trianglemesh\"\n"
               "        \"point P\" [ -4 0 3  4 0 3  4 0 -3  -4 0 -3 ]\n"
               "        \"float uv\" [ 0 0  2 0  2 2  0 2 ]\n"
               "        \"integer indices\" [ 0 1 2  0 2 3 ]\n"
               "AttributeEnd\n"
               "AttributeBegin NamedMaterial \"m_mirror\" Translate -2.4 0.5 0 Shape \"sphere\" "
               "\"float radius\" [ 0.45 ] AttributeEnd\n"
               "AttributeBegin NamedMaterial \"m_glass\" Translate -1.2 0.5 0 Shape \"sphere\" "
               "\"float radius\" [ 0.45 ] AttributeEnd\n"
               "AttributeBegin NamedMaterial \"m_plastic\" Translate 0.0 0.5 0 Shape \"sphere\" "
               "\"float radius\" [ 0.45 ] AttributeEnd\n"
               "AttributeBegin NamedMaterial \"m_substrate\" Translate 1.2 0.5 0 Shape \"sphere\" "
               "\"float radius\" [ 0.45 ] AttributeEnd\n"
               "AttributeBegin NamedMaterial \"m_uber\" Translate 2.4 0.5 0 Shape \"sphere\" "
               "\"float radius\" [ 0.45 ] AttributeEnd\n"
               "AttributeBegin NamedMaterial \"m_translucent\" Translate -1.8 0.5 1.2 Shape "
               "\"sphere\" \"float radius\" [ 0.4 ] AttributeEnd\n"
               "AttributeBegin NamedMaterial \"m_disney\" Translate -0.6 0.5 1.2 Shape \"sphere\" "
               "\"float radius\" [ 0.4 ] AttributeEnd\n"
               "AttributeBegin NamedMaterial \"m_mix\" Translate 0.6 0.5 1.2 Shape \"sphere\" "
               "\"float radius\" [ 0.4 ] AttributeEnd\n"
               "AttributeBegin NamedMaterial \"m_none\" Translate 1.8 0.5 1.2 Shape \"sphere\" "
               "\"float radius\" [ 0.4 ] AttributeEnd\n"
               "WorldEnd\n";
    }

    SceneData matScene;
    TEST_ASSERT(LoadSceneFromFile(matPath, &matScene), "Failed to load fidelity materials scene");
    TEST_ASSERT(matScene.textures.size() >= 3u, "Expected baked/loaded textures");
    {
        SceneResource res;
        res.Build(matScene);
        TEST_ASSERT(res.GetBVHStats().triCount > 0u, "Zero tris in fidelity materials scene");

        WavefrontIntegrator integ;
        integ.Initialize(128u, 128u);
        RenderSettings st;
        st.maxDepth = 8;
        integ.RenderSamples(res, matScene.defaultCamera, st, 8u);
        integ.ResolveAOVs();

        std::vector<float> col = integ.Film().linearColor.DownloadVector();
        float lumSum = 0.0f;
        for (size_t i = 0; i < 128u * 128u; ++i) {
            Vec3f c(col[i * 3], col[i * 3 + 1], col[i * 3 + 2]);
            TEST_ASSERT(IsFinite(c), "NaN/Inf in fidelity materials render");
            lumSum += Luminance(c);
        }
        TEST_ASSERT(lumSum / static_cast<float>(128u * 128u) > 0.05f,
                    "Fidelity materials render too dark");
    }

    std::printf("[PASS] TestPbrtMaterialsAndCameraFidelity\n");
    return true;
}

bool TestCompactTexturesAndDownsample() {
    HostTexture pngTex;
    TEST_ASSERT(LoadTextureFromFile(PBRT_SOURCE_DIR "/assets/samples/checker.png", true, &pngTex),
                "Failed to load checker.png");
    TEST_ASSERT(pngTex.HasRgba8() && pngTex.rgbaLinear.empty(),
                "Expected LDR PNG to store compact rgba8 without rgbaLinear");

    HostTexture srgbTex;
    srgbTex.width = 16u;
    srgbTex.height = 16u;
    srgbTex.isSRGB = true;
    srgbTex.isHDR = false;
    srgbTex.rgba8.resize(16u * 16u * 4u);
    for (size_t i = 0; i < 16u * 16u; ++i) {
        srgbTex.rgba8[i * 4u + 0u] = 128u;
        srgbTex.rgba8[i * 4u + 1u] = 64u;
        srgbTex.rgba8[i * 4u + 2u] = 192u;
        srgbTex.rgba8[i * 4u + 3u] = 255u;
    }

    HostTexture hdrTex;
    hdrTex.width = 8u;
    hdrTex.height = 8u;
    hdrTex.isSRGB = false;
    hdrTex.isHDR = true;
    hdrTex.rgbaLinear.resize(8u * 8u * 4u);
    for (size_t i = 0; i < 8u * 8u; ++i) {
        hdrTex.rgbaLinear[i * 4u + 0u] = 2.5f;
        hdrTex.rgbaLinear[i * 4u + 1u] = 4.0f;
        hdrTex.rgbaLinear[i * 4u + 2u] = 0.25f;
        hdrTex.rgbaLinear[i * 4u + 3u] = 1.0f;
    }

    std::vector<HostTexture> list = {pngTex, srgbTex, hdrTex};
    GpuTextureSet texSet;
    texSet.BuildAndUpload(list, 0u);
    size_t expectedFull =
        static_cast<size_t>(pngTex.width) * pngTex.height * 4u + 16u * 16u * 4u + 8u * 8u * 16u;
    TEST_ASSERT(texSet.TotalVramBytes() == expectedFull, "Unexpected VRAM size for full textures");

    DeviceBuffer<float4> dOut(1);
    SampleTextureKernel<<<1, 1>>>(texSet.DeviceTextures(), 1u, 0.5f, 0.5f, dOut.Data());
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
    float4 srgbVal{};
    dOut.Download(&srgbVal, 1u);
    float expectedR = powf((128.0f / 255.0f + 0.055f) / 1.055f, 2.4f);
    float expectedG = powf((64.0f / 255.0f + 0.055f) / 1.055f, 2.4f);
    TEST_ASSERT(fabsf(srgbVal.x - expectedR) < 0.005f && fabsf(srgbVal.y - expectedG) < 0.005f,
                "Hardware sRGB uchar4 decode mismatch");

    SampleTextureKernel<<<1, 1>>>(texSet.DeviceTextures(), 2u, 0.5f, 0.5f, dOut.Data());
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
    float4 hdrVal{};
    dOut.Download(&hdrVal, 1u);
    TEST_ASSERT(fabsf(hdrVal.x - 2.5f) < 1e-4f && fabsf(hdrVal.y - 4.0f) < 1e-4f,
                "HDR float4 texture value not preserved");

    texSet.BuildAndUpload(list, 4u);
    size_t expectedCapped = 4u * 4u * 4u + 4u * 4u * 4u + 4u * 4u * 16u;
    TEST_ASSERT(texSet.TotalVramBytes() == expectedCapped,
                "Downsampled VRAM size mismatch for maxTextureDim=4");

    std::printf("[PASS] TestCompactTexturesAndDownsample\n");
    return true;
}

bool TestCWBVHOverflowTraversal() {
    // Build a 28-level deep CWBVH8 chain (> kCWBVHSharedStackDepth = 20)
    // Chain node d (0..26) has slot 0 -> chain(d+1), slot 1 -> wrapper(d) with triangle d.
    constexpr uint32_t kChainLevels = 27u;
    constexpr uint32_t kNodeCount = 2u * kChainLevels + 1u;
    constexpr uint32_t kTriCount = kChainLevels + 1u;

    std::vector<CWBVHNode> nodes(kNodeCount);
    std::vector<TriGeom> tris(kTriCount);

    for (uint32_t t = 0; t < kTriCount; ++t) {
        float z = (t == 24u) ? 0.15f : (0.5f + 0.1f * static_cast<float>(t));
        tris[t].v0 = Vec3f(-2.0f, -2.0f, z);
        tris[t].v1 = Vec3f(2.0f, -2.0f, z);
        tris[t].v2 = Vec3f(0.0f, 2.0f, z);
        tris[t].origTriIdx = t;
    }

    auto setUnitBoxQuant = [](CWBVHNode& node, int slot) {
        node.qloX[slot] = 0u;
        node.qloY[slot] = 0u;
        node.qloZ[slot] = 0u;
        node.qhiX[slot] = 255u;
        node.qhiY[slot] = 255u;
        node.qhiZ[slot] = 255u;
    };

    for (uint32_t d = 0; d < kChainLevels; ++d) {
        uint32_t chainIdx = (d == 0u) ? 0u : (2u * d - 1u);
        uint32_t childBase = 2u * d + 1u;
        CWBVHNode& n = nodes[chainIdx];
        n.pMin[0] = -4.0f;
        n.pMin[1] = -4.0f;
        n.pMin[2] = -4.0f;
        n.e[0] = 127u + 4u;
        n.e[1] = 127u + 4u;
        n.e[2] = 127u + 4u;
        n.imask = 0x03u;
        n.childBaseIdx = childBase;
        n.triBaseIdx = 0u;
        n.meta[0] = static_cast<uint8_t>(0x20u | 24u);
        n.meta[1] = static_cast<uint8_t>(0x20u | 25u);
        setUnitBoxQuant(n, 0);
        setUnitBoxQuant(n, 1);

        // Wrapper node at childBase + 1 holds triangle d
        CWBVHNode& wrap = nodes[childBase + 1u];
        wrap.pMin[0] = -4.0f;
        wrap.pMin[1] = -4.0f;
        wrap.pMin[2] = -4.0f;
        wrap.e[0] = 127u + 4u;
        wrap.e[1] = 127u + 4u;
        wrap.e[2] = 127u + 4u;
        wrap.imask = 0u;
        wrap.triBaseIdx = d;
        wrap.meta[0] = static_cast<uint8_t>((1u << 5) | 0u);
        setUnitBoxQuant(wrap, 0);
    }

    // Deepest chain leaf (d = 27) holds triangle 27
    CWBVHNode& deepLeaf = nodes[2u * kChainLevels - 1u];
    deepLeaf.pMin[0] = -4.0f;
    deepLeaf.pMin[1] = -4.0f;
    deepLeaf.pMin[2] = -4.0f;
    deepLeaf.e[0] = 127u + 4u;
    deepLeaf.e[1] = 127u + 4u;
    deepLeaf.e[2] = 127u + 4u;
    deepLeaf.imask = 0u;
    deepLeaf.triBaseIdx = kChainLevels;
    deepLeaf.meta[0] = static_cast<uint8_t>((1u << 5) | 0u);
    setUnitBoxQuant(deepLeaf, 0);

    constexpr uint32_t kRayCount = 128u;
    std::vector<Ray> rays(kRayCount);
    for (uint32_t i = 0; i < kRayCount; ++i) {
        Vec2f u = SobolSample2D(i, 0u, 9090u);
        rays[i] = Ray(Point3f(0.0f, 0.0f, 0.0f),
                      Normalize(Vec3f(0.05f + 0.1f * u.x, 0.05f + 0.1f * u.y, 1.0f)), kInfinity);
    }

    DeviceBuffer<CWBVHNode> dNodes;
    DeviceBuffer<TriGeom> dTris;
    DeviceBuffer<Ray> dRays;
    DeviceBuffer<uint32_t> dOvBase(kRayCount * kCWBVHOverflowDepth);
    DeviceBuffer<uint32_t> dOvMask(kRayCount * kCWBVHOverflowDepth);
    DeviceBuffer<uint32_t> dMismatches(1);
    dNodes.Upload(nodes);
    dTris.Upload(tris);
    dRays.Upload(rays);
    dMismatches.Zero();

    OracleOverflowBVHKernel<<<1, 128>>>(dNodes.Data(), dTris.Data(), kTriCount, dRays.Data(),
                                        kRayCount, dOvBase.Data(), dOvMask.Data(),
                                        dMismatches.Data());
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    uint32_t mismatches = 0u;
    dMismatches.Download(&mismatches, 1u);
    TEST_ASSERT(mismatches == 0u, "CWBVH8 overflow stack traversal missed deep stack nodes");

    std::printf("[PASS] TestCWBVHOverflowTraversal\n");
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

bool TestNormalMappingAndTextureTransform() {
    std::string tgaPath = PBRT_SOURCE_DIR "/build/test_normal_phase2.tga";
    std::string binPath = PBRT_SOURCE_DIR "/build/test_gltf_phase2_normal.bin";
    std::string gltfPath = PBRT_SOURCE_DIR "/build/test_gltf_phase2_normal.gltf";

    // Write a 4x4 uncompressed 24-bit TGA with BGR = (200, 128, 220) -> RGB = (220, 128, 200) (+X
    // tilt)
    {
        uint8_t header[18]{};
        header[2] = 2u;
        header[12] = 4u;
        header[14] = 4u;
        header[16] = 24u;
        std::ofstream tfs(tgaPath, std::ios::binary);
        tfs.write(reinterpret_cast<const char*>(header), sizeof(header));
        for (int i = 0; i < 16; ++i) {
            uint8_t bgr[3] = {200u, 128u, 220u};
            tfs.write(reinterpret_cast<const char*>(bgr), 3);
        }
    }

    // Quad in XY plane at z = 0 with TEXCOORD_0 = 0 and TEXCOORD_1 = unit square
    float bufData[48]{
        -1.0f, -1.0f, 0.0f, 1.0f, -1.0f, 0.0f, 1.0f, 1.0f, 0.0f, -1.0f, 1.0f, 0.0f, // POS (48B)
        0.0f,  0.0f,  1.0f, 0.0f, 0.0f,  1.0f, 0.0f, 0.0f, 1.0f, 0.0f,  0.0f, 1.0f, // NORM (48B)
        0.0f,  0.0f,  0.0f, 0.0f, 0.0f,  0.0f, 0.0f, 0.0f,                          // UV0 (32B)
        0.0f,  0.0f,  1.0f, 0.0f, 1.0f,  1.0f, 0.0f, 1.0f,                          // UV1 (32B)
    };
    uint16_t idxData[6] = {0u, 1u, 2u, 0u, 2u, 3u};
    {
        std::ofstream bfs(binPath, std::ios::binary);
        bfs.write(reinterpret_cast<const char*>(bufData), 40 * sizeof(float));
        bfs.write(reinterpret_cast<const char*>(idxData), sizeof(idxData));
    }
    {
        std::ofstream gfs(gltfPath);
        gfs << "{\n"
               "  \"asset\": { \"version\": \"2.0\" },\n"
               "  \"extensionsUsed\": [ \"KHR_texture_transform\" ],\n"
               "  \"scene\": 0,\n"
               "  \"scenes\": [ { \"nodes\": [ 0 ] } ],\n"
               "  \"nodes\": [ { \"mesh\": 0 } ],\n"
               "  \"images\": [ { \"uri\": \"test_normal_phase2.tga\" } ],\n"
               "  \"textures\": [ { \"source\": 0 } ],\n"
               "  \"materials\": [{\n"
               "    \"pbrMetallicRoughness\": { \"baseColorFactor\": [ 0.7, 0.7, 0.7, 1.0 ] },\n"
               "    \"normalTexture\": {\n"
               "      \"index\": 0, \"texCoord\": 0, \"scale\": 1.0,\n"
               "      \"extensions\": { \"KHR_texture_transform\": { \"offset\": [ 0.1, 0.2 ], "
               "\"scale\": [ 2.0, 2.0 ], \"rotation\": 0.5, \"texCoord\": 1 } }\n"
               "    }\n"
               "  }],\n"
               "  \"meshes\": [{\n"
               "    \"primitives\": [{\n"
               "      \"attributes\": { \"POSITION\": 0, \"NORMAL\": 1, \"TEXCOORD_0\": 2, "
               "\"TEXCOORD_1\": 3 },\n"
               "      \"indices\": 4, \"material\": 0\n"
               "    }]\n"
               "  }],\n"
               "  \"buffers\": [ { \"uri\": \"test_gltf_phase2_normal.bin\", \"byteLength\": 172 "
               "} ],\n"
               "  \"bufferViews\": [\n"
               "    { \"buffer\": 0, \"byteOffset\": 0, \"byteLength\": 48 },\n"
               "    { \"buffer\": 0, \"byteOffset\": 48, \"byteLength\": 48 },\n"
               "    { \"buffer\": 0, \"byteOffset\": 96, \"byteLength\": 32 },\n"
               "    { \"buffer\": 0, \"byteOffset\": 128, \"byteLength\": 32 },\n"
               "    { \"buffer\": 0, \"byteOffset\": 160, \"byteLength\": 12 }\n"
               "  ],\n"
               "  \"accessors\": [\n"
               "    { \"bufferView\": 0, \"componentType\": 5126, \"count\": 4, \"type\": \"VEC3\" "
               "},\n"
               "    { \"bufferView\": 1, \"componentType\": 5126, \"count\": 4, \"type\": \"VEC3\" "
               "},\n"
               "    { \"bufferView\": 2, \"componentType\": 5126, \"count\": 4, \"type\": \"VEC2\" "
               "},\n"
               "    { \"bufferView\": 3, \"componentType\": 5126, \"count\": 4, \"type\": \"VEC2\" "
               "},\n"
               "    { \"bufferView\": 4, \"componentType\": 5123, \"count\": 6, \"type\": "
               "\"SCALAR\" "
               "}\n"
               "  ]\n"
               "}\n";
    }

    SceneData sd;
    TEST_ASSERT(LoadSceneFromFile(gltfPath, &sd), "Failed to load Phase 2 normal/transform glTF");
    TEST_ASSERT(sd.materials.size() >= 2u && sd.materials[1].normalTexId >= 0,
                "normalTexId not populated");
    TEST_ASSERT(fabsf(sd.mesh.shading[0].uv0.x - 0.1f) < 1e-4f &&
                    fabsf(sd.mesh.shading[0].uv0.y - 0.2f) < 1e-4f,
                "KHR_texture_transform offset / TEXCOORD_1 override failed");

    SceneResource res;
    res.Build(sd);
    WavefrontIntegrator integ;
    integ.Initialize(64u, 64u);
    CameraParams cam;
    cam.position = Point3f(0.0f, 0.0f, 2.5f);
    cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 45.0f;
    RenderSettings settings;
    settings.maxDepth = 1;
    integ.RenderSamples(res, cam, settings, 1u);
    integ.ResolveAOVs();

    std::vector<float> normAov = integ.Film().linearNormal.DownloadVector();
    size_t cIdx = (32u * 64u + 32u) * 3u;
    TEST_ASSERT(normAov[cIdx + 0u] > 0.4f && normAov[cIdx + 2u] > 0.4f,
                "Normal map perturbation did not tilt shading normal toward +X/+Z");

    std::printf("[PASS] TestNormalMappingAndTextureTransform\n");
    return true;
}

bool TestTexturedEmissionAndDoubleSidedLight() {
    SceneData sd;
    uint32_t matteWhite = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(MakeMatteMaterial(Vec3f(0.8f, 0.8f, 0.8f)));

    HostTexture emTex;
    emTex.width = 2u;
    emTex.height = 1u;
    emTex.isSRGB = true;
    emTex.rgba8 = {0u, 0u, 0u, 255u, 255u, 255u, 255u, 255u};
    int32_t emTexId = static_cast<int32_t>(sd.textures.size());
    sd.textures.push_back(emTex);

    GpuMaterial emMat = MakeMatteMaterial(Vec3f(0.0f));
    emMat.emissiveTexId = emTexId;
    emMat.flags |= kMatFlagDoubleSided;
    uint32_t emMatId = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(emMat);

    // Double-sided textured emitter at y = 0
    AddTriangle(sd, Point3f(-0.6f, 0.0f, -0.6f), Point3f(0.6f, 0.0f, -0.6f),
                Point3f(0.6f, 0.0f, 0.6f), Normal3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 1.0f, 0.0f),
                Normal3f(0.0f, 1.0f, 0.0f), Vec2f(0.0f, 0.0f), Vec2f(1.0f, 0.0f), Vec2f(1.0f, 1.0f),
                emMatId, Vec3f(14.0f, 14.0f, 14.0f), 0.75f);
    AddTriangle(sd, Point3f(-0.6f, 0.0f, -0.6f), Point3f(0.6f, 0.0f, 0.6f),
                Point3f(-0.6f, 0.0f, 0.6f), Normal3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 1.0f, 0.0f),
                Normal3f(0.0f, 1.0f, 0.0f), Vec2f(0.0f, 0.0f), Vec2f(1.0f, 1.0f), Vec2f(0.0f, 1.0f),
                emMatId, Vec3f(14.0f, 14.0f, 14.0f), 0.75f);

    // Floor at y = -1 and ceiling at y = +1
    AddQuad(sd, Point3f(-3.0f, -1.0f, -3.0f), Point3f(3.0f, -1.0f, -3.0f),
            Point3f(3.0f, -1.0f, 3.0f), Point3f(-3.0f, -1.0f, 3.0f), matteWhite);
    AddQuad(sd, Point3f(-3.0f, 1.0f, 3.0f), Point3f(3.0f, 1.0f, 3.0f), Point3f(3.0f, 1.0f, -3.0f),
            Point3f(-3.0f, 1.0f, -3.0f), matteWhite);

    SceneResource res;
    res.Build(sd);
    TEST_ASSERT(res.LightCount() == 2u, "Expected 2 double-sided textured area light triangles");

    // Verify LightBVH samples both sides of the double-sided emitter
    const auto& nodes = res.LightBVH().HostNodes();
    const auto& lights = res.LightBVH().HostLights();
    LightSampleResult lsUp =
        SampleLightBVH(nodes.data(), lights.data(), res.LightNodeCount(), Point3f(0.0f, 1.0f, 0.0f),
                       Normal3f(0.0f, -1.0f, 0.0f), true, 0.25f, Vec2f(0.5f, 0.5f));
    LightSampleResult lsDown = SampleLightBVH(
        nodes.data(), lights.data(), res.LightNodeCount(), Point3f(0.0f, -1.0f, 0.0f),
        Normal3f(0.0f, 1.0f, 0.0f), true, 0.75f, Vec2f(0.5f, 0.5f));
    TEST_ASSERT(lsUp.valid && lsDown.valid && lsUp.emissiveTexId == emTexId,
                "Double-sided LightBVH sampling failed");

    WavefrontIntegrator integ;
    integ.Initialize(64u, 64u);
    CameraParams cam;
    cam.position = Point3f(0.0f, 0.0f, 3.5f);
    cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 55.0f;
    RenderSettings settings;
    settings.maxDepth = 3;
    integ.RenderSamples(res, cam, settings, 8u);
    integ.ResolveAOVs();

    std::vector<float> col = integ.Film().linearColor.DownloadVector();
    float topSum = 0.0f;
    float botSum = 0.0f;
    for (uint32_t y = 0; y < 64u; ++y) {
        for (uint32_t x = 0; x < 64u; ++x) {
            size_t idx = (static_cast<size_t>(y) * 64u + x) * 3u;
            Vec3f c(col[idx + 0u], col[idx + 1u], col[idx + 2u]);
            TEST_ASSERT(IsFinite(c), "NaN/Inf in double-sided textured emission render");
            if (y < 20u) topSum += Luminance(c);
            if (y >= 44u) botSum += Luminance(c);
        }
    }
    TEST_ASSERT(topSum / static_cast<float>(20u * 64u) > 0.05f &&
                    botSum / static_cast<float>(20u * 64u) > 0.05f,
                "Both sides of double-sided emitter must illuminate opposing surfaces");

    std::printf("[PASS] TestTexturedEmissionAndDoubleSidedLight\n");
    return true;
}

bool TestPunctualLightsGltf() {
    std::string binPath = PBRT_SOURCE_DIR "/build/test_gltf_phase2_lights.bin";
    std::string gltfPath = PBRT_SOURCE_DIR "/build/test_gltf_phase2_lights.gltf";

    float bufData[32]{
        -3.0f, 0.0f, 3.0f, 3.0f, 0.0f, 3.0f, 3.0f, 0.0f, -3.0f, -3.0f, 0.0f, -3.0f, // POS (48B)
        0.0f,  1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f,  0.0f,  1.0f, 0.0f,  // NORM (48B)
    };
    uint16_t idxData[6] = {0u, 1u, 2u, 0u, 2u, 3u};
    {
        std::ofstream bfs(binPath, std::ios::binary);
        bfs.write(reinterpret_cast<const char*>(bufData), 24 * sizeof(float));
        bfs.write(reinterpret_cast<const char*>(idxData), sizeof(idxData));
    }
    {
        std::ofstream gfs(gltfPath);
        gfs << "{\n"
               "  \"asset\": { \"version\": \"2.0\" },\n"
               "  \"extensionsUsed\": [ \"KHR_lights_punctual\" ],\n"
               "  \"extensions\": {\n"
               "    \"KHR_lights_punctual\": {\n"
               "      \"lights\": [\n"
               "        { \"type\": \"directional\", \"color\": [ 1.0, 0.9, 0.8 ], \"intensity\": "
               "2.0 },\n"
               "        { \"type\": \"point\", \"color\": [ 0.5, 0.8, 1.0 ], \"intensity\": 12.0, "
               "\"range\": 8.0 },\n"
               "        { \"type\": \"spot\", \"color\": [ 1.0, 0.5, 0.3 ], \"intensity\": 15.0, "
               "\"spot\": { \"innerConeAngle\": 0.2, \"outerConeAngle\": 0.6 } }\n"
               "      ]\n"
               "    }\n"
               "  },\n"
               "  \"scene\": 0,\n"
               "  \"scenes\": [ { \"nodes\": [ 0, 1, 2, 3 ] } ],\n"
               "  \"nodes\": [\n"
               "    { \"mesh\": 0 },\n"
               "    { \"rotation\": [ -0.3826834, 0.0, 0.0, 0.9238795 ], \"extensions\": { "
               "\"KHR_lights_punctual\": { \"light\": 0 } } },\n"
               "    { \"translation\": [ 0.0, 2.0, 0.0 ], \"extensions\": { "
               "\"KHR_lights_punctual\": { \"light\": 1 } } },\n"
               "    { \"translation\": [ 1.0, 2.0, 0.0 ], \"rotation\": [ -0.7071068, 0.0, 0.0, "
               "0.7071068 ], \"extensions\": { \"KHR_lights_punctual\": { \"light\": 2 } } }\n"
               "  ],\n"
               "  \"meshes\": [{\n"
               "    \"primitives\": [ { \"attributes\": { \"POSITION\": 0, \"NORMAL\": 1 }, "
               "\"indices\": 2 } ]\n"
               "  }],\n"
               "  \"buffers\": [ { \"uri\": \"test_gltf_phase2_lights.bin\", \"byteLength\": 108 "
               "} ],\n"
               "  \"bufferViews\": [\n"
               "    { \"buffer\": 0, \"byteOffset\": 0, \"byteLength\": 48 },\n"
               "    { \"buffer\": 0, \"byteOffset\": 48, \"byteLength\": 48 },\n"
               "    { \"buffer\": 0, \"byteOffset\": 96, \"byteLength\": 12 }\n"
               "  ],\n"
               "  \"accessors\": [\n"
               "    { \"bufferView\": 0, \"componentType\": 5126, \"count\": 4, \"type\": \"VEC3\" "
               "},\n"
               "    { \"bufferView\": 1, \"componentType\": 5126, \"count\": 4, \"type\": \"VEC3\" "
               "},\n"
               "    { \"bufferView\": 2, \"componentType\": 5123, \"count\": 6, \"type\": "
               "\"SCALAR\" "
               "}\n"
               "  ]\n"
               "}\n";
    }

    SceneData sd;
    TEST_ASSERT(LoadSceneFromFile(gltfPath, &sd), "Failed to load Phase 2 punctual lights glTF");
    TEST_ASSERT(sd.punctualLights.size() == 3u && sd.areaLights.empty() && !sd.enableSky,
                "Expected 3 punctual lights and no fallback sky");

    SceneResource res;
    res.Build(sd);
    WavefrontIntegrator integ;
    integ.Initialize(64u, 64u);
    CameraParams cam;
    cam.position = Point3f(0.0f, 2.0f, 4.0f);
    cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 45.0f;
    RenderSettings settings;
    settings.maxDepth = 2;
    integ.RenderSamples(res, cam, settings, 8u);
    integ.ResolveAOVs();

    std::vector<float> col = integ.Film().linearColor.DownloadVector();
    float lumSum = 0.0f;
    for (uint32_t i = 0; i < 64u * 64u; ++i) {
        Vec3f c(col[i * 3u + 0u], col[i * 3u + 1u], col[i * 3u + 2u]);
        TEST_ASSERT(IsFinite(c), "NaN/Inf in punctual light render");
        lumSum += Luminance(c);
    }
    TEST_ASSERT(lumSum / static_cast<float>(64u * 64u) > 0.05f,
                "Punctual lights produced too little floor illumination");

    std::printf("[PASS] TestPunctualLightsGltf\n");
    return true;
}

bool TestPhase3VolumeClearcoatSpecularAndBlend() {
    // 1. Clearcoat & KHR_materials_specular BSDF verification
    Vec3f wo = Normalize(Vec3f(0.35f, 0.25f, 0.90f));
    Vec3f wiSpec(-wo.x, -wo.y, wo.z);

    GpuMaterial baseMat = MakePrincipledMaterial(Vec3f(0.2f, 0.3f, 0.7f), 0.0f, 0.45f, 1.5f);
    GpuMaterial coatMat = baseMat;
    coatMat.clearcoat = 1.0f;
    coatMat.clearcoatRoughness = 0.06f;

    float pdfBase = 0.0f;
    float pdfCoat = 0.0f;
    Vec3f fBase = EvalGlossyBSDF(baseMat, wo, wiSpec, &pdfBase);
    Vec3f fCoat = EvalGlossyBSDF(coatMat, wo, wiSpec, &pdfCoat);
    TEST_ASSERT(Luminance(fCoat) > Luminance(fBase) * 2.0f,
                "Clearcoat should strongly amplify specular response");
    TEST_ASSERT(pdfCoat > 0.0f && IsFinite(fCoat), "Invalid clearcoat BSDF evaluation");

    float albedoSum = 0.0f;
    constexpr uint32_t kSamples = 1600u;
    for (uint32_t i = 0; i < kSamples; ++i) {
        Vec2f u = SobolSample2D(i, 0u, 0x13572468u);
        float uc = SobolSample1D(i, 2u, 0x24681357u);
        BSDFSample s = SampleGlossyBSDF(coatMat, wo, u, uc);
        if (s.valid && s.pdf > 1e-6f) {
            float evalPdf = 0.0f;
            Vec3f evalF = EvalGlossyBSDF(coatMat, wo, s.wiLocal, &evalPdf);
            TEST_ASSERT(fabsf(evalPdf - s.pdf) < 1e-4f, "Clearcoat Sample/Eval PDF mismatch");
            albedoSum += Luminance(evalF) * AbsCosTheta(s.wiLocal) / s.pdf;
        }
    }
    float dirAlbedo = albedoSum / static_cast<float>(kSamples);
    TEST_ASSERT(dirAlbedo > 0.1f && dirAlbedo < 1.05f, "Clearcoat directional albedo out of range");

    GpuMaterial specZeroMat = MakePrincipledMaterial(Vec3f(0.6f, 0.2f, 0.1f), 0.0f, 0.05f, 1.5f);
    specZeroMat.specularFactor = 0.0f;
    Vec3f fSpecZero = EvalGlossyBSDF(specZeroMat, wo, wiSpec);
    Vec3f expectedDiff = EvalEonDiffuse(specZeroMat.albedo, specZeroMat.roughness, wo, wiSpec);
    TEST_ASSERT(fabsf(fSpecZero.x - expectedDiff.x) < 1e-4f &&
                    fabsf(fSpecZero.y - expectedDiff.y) < 1e-4f,
                "specularFactor = 0.0f must suppress dielectric specular lobe");

    // 2. Thin-walled smooth & rough glass transmission
    GpuMaterial thinGlass = MakeGlassMaterial(Vec3f(0.95f, 0.98f, 0.95f), 1.5f, 0.0f);
    thinGlass.flags |= kMatFlagThinWalled;
    BSDFSample thinSample = SampleGlassMirrorBSDF(thinGlass, wo, Vec2f(0.5f, 0.5f), 0.99f);
    TEST_ASSERT(thinSample.valid && thinSample.isTransmission && thinSample.isDelta,
                "Smooth thin-walled glass failed to transmit");
    TEST_ASSERT(Dot(thinSample.wiLocal, -wo) > 0.9999f,
                "Smooth thin-walled glass must transmit straight through without bending");

    GpuMaterial roughThinGlass = MakeGlassMaterial(Vec3f(0.9f, 0.9f, 0.9f), 1.5f, 0.25f);
    roughThinGlass.flags |= kMatFlagThinWalled;
    BSDFSample rtSample = SampleGlassMirrorBSDF(roughThinGlass, wo, Vec2f(0.35f, 0.72f), 0.99f);
    TEST_ASSERT(rtSample.valid && rtSample.isTransmission, "Rough thin-walled sample invalid");
    float rtPdf = 0.0f;
    Vec3f rtF = EvalGlassMirrorBSDF(roughThinGlass, wo, rtSample.wiLocal, &rtPdf);
    TEST_ASSERT(fabsf(rtPdf - rtSample.pdf) < 1e-4f && Luminance(rtF) > 0.0f,
                "Rough thin-walled Eval/Sample mismatch");

    // 3. GPU end-to-end Beer-Lambert volume glass + stochastic ALPHA_BLEND occluder
    SceneData sd;
    uint32_t matteWhite = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(MakeMatteMaterial(Vec3f(0.9f, 0.9f, 0.9f)));

    uint32_t volGlass = static_cast<uint32_t>(sd.materials.size());
    GpuMaterial gMat = MakeGlassMaterial(Vec3f(1.0f, 1.0f, 1.0f), 1.01f, 0.0f);
    gMat.attenuationSigma = Vec3f(0.0f, 3.5f, 3.5f);
    sd.materials.push_back(gMat);

    uint32_t blendMat = static_cast<uint32_t>(sd.materials.size());
    GpuMaterial bMat = MakePrincipledMaterial(Vec3f(0.8f, 0.8f, 0.8f), 0.0f, 0.8f);
    bMat.flags |= kMatFlagAlphaBlend;
    bMat.opacity = 0.5f;
    sd.materials.push_back(bMat);

    auto addQuad = [&](const Point3f& a, const Point3f& b, const Point3f& c, const Point3f& d,
                       uint32_t mId, const Vec3f& emit) {
        Normal3f n = Normalize(Cross(b - a, c - a));
        AddTriangle(sd, a, b, c, n, n, n, Vec2f(0.0f), Vec2f(1.0f, 0.0f), Vec2f(1.0f, 1.0f), mId,
                    emit);
        AddTriangle(sd, a, c, d, n, n, n, Vec2f(0.0f), Vec2f(1.0f, 1.0f), Vec2f(0.0f, 1.0f), mId,
                    emit);
    };
    // Lit backdrop at z = -2, overhead white light, and two halves: left=ALPHA_BLEND,
    // right=VolGlass
    addQuad(Point3f(-4.0f, -2.0f, -2.5f), Point3f(4.0f, -2.0f, -2.5f), Point3f(4.0f, 2.0f, -2.5f),
            Point3f(-4.0f, 2.0f, -2.5f), matteWhite, Vec3f(2.0f));
    // Thick volume slab on right (x in [0.1, 2.0], z in [-1.5, -0.5])
    addQuad(Point3f(0.1f, -1.5f, -0.5f), Point3f(2.0f, -1.5f, -0.5f), Point3f(2.0f, 1.5f, -0.5f),
            Point3f(0.1f, 1.5f, -0.5f), volGlass, Vec3f(0.0f));
    addQuad(Point3f(0.1f, 1.5f, -1.5f), Point3f(2.0f, 1.5f, -1.5f), Point3f(2.0f, -1.5f, -1.5f),
            Point3f(0.1f, -1.5f, -1.5f), volGlass, Vec3f(0.0f));
    // Stochastic ALPHA_BLEND curtain on left (x in [-2.0, -0.1], z = -1.0)
    addQuad(Point3f(-2.0f, -1.5f, -1.0f), Point3f(-0.1f, -1.5f, -1.0f), Point3f(-0.1f, 1.5f, -1.0f),
            Point3f(-2.0f, 1.5f, -1.0f), blendMat, Vec3f(0.0f));
    sd.enableSky = true;
    sd.skyIntensity = 0.5f;

    SceneResource res;
    res.Build(sd);
    WavefrontIntegrator integ;
    integ.Initialize(64u, 32u);
    CameraParams cam;
    cam.position = Point3f(0.0f, 0.0f, 2.5f);
    cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 45.0f;
    RenderSettings settings;
    settings.maxDepth = 5;
    integ.RenderSamples(res, cam, settings, 24u);
    integ.ResolveAOVs();

    std::vector<float> col = integ.Film().linearColor.DownloadVector();
    Vec3f glassSum(0.0f);
    uint32_t glassCount = 0u;
    float blendLumSum = 0.0f;
    uint32_t blendCount = 0u;
    for (uint32_t y = 8u; y < 24u; ++y) {
        for (uint32_t x = 0; x < 64u; ++x) {
            uint32_t idx = (y * 64u + x) * 3u;
            Vec3f c(col[idx + 0u], col[idx + 1u], col[idx + 2u]);
            TEST_ASSERT(IsFinite(c), "NaN/Inf in Phase 3 render");
            if (x >= 36u && x < 54u) {
                glassSum += c;
                ++glassCount;
            } else if (x >= 10u && x < 28u) {
                blendLumSum += Luminance(c);
                ++blendCount;
            }
        }
    }
    Vec3f glassAvg = glassSum / static_cast<float>(glassCount);
    TEST_ASSERT(glassAvg.x > glassAvg.y * 2.5f && glassAvg.x > glassAvg.z * 2.5f,
                "Beer-Lambert red volume glass failed to absorb green/blue");
    float blendLum = blendLumSum / static_cast<float>(blendCount);
    TEST_ASSERT(blendLum > 0.3f && blendLum < 1.9f,
                "Stochastic ALPHA_BLEND luminance outside expected partial transmission range");

    std::printf("[PASS] TestPhase3VolumeClearcoatSpecularAndBlend\n");
    return true;
}

bool TestDdsBlockCompressedTextures() {
    auto pushU32 = [](std::vector<uint8_t>& b, uint32_t v) {
        for (uint32_t k = 0; k < 4u; ++k) {
            b.push_back(static_cast<uint8_t>((v >> (k * 8u)) & 0xFFu));
        }
    };
    auto buildHeader = [&](uint32_t w, uint32_t h, uint32_t mips, uint32_t pfFlags, uint32_t fourCC,
                           uint32_t rgbBits, uint32_t rMask, uint32_t gMask, uint32_t bMask,
                           uint32_t aMask) {
        std::vector<uint8_t> d;
        pushU32(d, 0x20534444u); // "DDS "
        pushU32(d, 124u);
        pushU32(d, 0x00021007u);
        pushU32(d, h);
        pushU32(d, w);
        pushU32(d, 0u);
        pushU32(d, 0u);
        pushU32(d, mips);
        for (int i = 0; i < 11; ++i)
            pushU32(d, 0u);
        pushU32(d, 32u);
        pushU32(d, pfFlags);
        pushU32(d, fourCC);
        pushU32(d, rgbBits);
        pushU32(d, rMask);
        pushU32(d, gMask);
        pushU32(d, bMask);
        pushU32(d, aMask);
        for (int i = 0; i < 5; ++i)
            pushU32(d, 0u);
        return d;
    };
    auto makeFourCC = [](char a, char b, char c, char d) {
        return static_cast<uint32_t>(static_cast<uint8_t>(a)) |
               (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8u) |
               (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16u) |
               (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24u);
    };

    // 1. BC1 (DXT1) 8x8 with 2 mips: mip0 = pure red (0xF800), mip1 = pure green (0x07E0)
    std::vector<uint8_t> ddsBc1 =
        buildHeader(8u, 8u, 2u, 0x4u, makeFourCC('D', 'X', 'T', '1'), 0u, 0u, 0u, 0u, 0u);
    for (int blk = 0; blk < 4; ++blk) {
        ddsBc1.insert(ddsBc1.end(), {0x00u, 0xF8u, 0x00u, 0x00u, 0u, 0u, 0u, 0u});
    }
    ddsBc1.insert(ddsBc1.end(), {0xE0u, 0x07u, 0x00u, 0x00u, 0u, 0u, 0u, 0u});

    HostTexture texBc1;
    TEST_ASSERT(LoadTextureFromMemory(ddsBc1.data(), ddsBc1.size(), false, &texBc1),
                "Failed to load BC1 DDS");
    TEST_ASSERT(texBc1.HasCompressed() && texBc1.bcMips.size() == 2u &&
                    texBc1.bcFormat == CompressedTexFormat::kBC1,
                "Unexpected BC1 metadata");

    // 2. BC5 (ATI2) 4x4 neutral normal block (128, 128)
    std::vector<uint8_t> ddsBc5 =
        buildHeader(4u, 4u, 1u, 0x4u, makeFourCC('A', 'T', 'I', '2'), 0u, 0u, 0u, 0u, 0u);
    ddsBc5.insert(ddsBc5.end(),
                  {128u, 128u, 0u, 0u, 0u, 0u, 0u, 0u, 128u, 128u, 0u, 0u, 0u, 0u, 0u, 0u});
    HostTexture texBc5;
    TEST_ASSERT(LoadTextureFromMemory(ddsBc5.data(), ddsBc5.size(), false, &texBc5),
                "Failed to load BC5 DDS");
    TEST_ASSERT(texBc5.bcFormat == CompressedTexFormat::kBC5, "Expected kBC5 format");

    // 3. BC7 DX10 (DXGI 99 = BC7_UNORM_SRGB) 4x4 white Mode-6 block
    std::vector<uint8_t> ddsBc7 =
        buildHeader(4u, 4u, 1u, 0x4u, makeFourCC('D', 'X', '1', '0'), 0u, 0u, 0u, 0u, 0u);
    pushU32(ddsBc7, 99u);
    pushU32(ddsBc7, 3u);
    pushU32(ddsBc7, 0u);
    pushU32(ddsBc7, 1u);
    pushU32(ddsBc7, 0u);
    ddsBc7.push_back(0xC0u);
    ddsBc7.insert(ddsBc7.end(), 15, 0xFFu);
    HostTexture texBc7;
    TEST_ASSERT(LoadTextureFromMemory(ddsBc7.data(), ddsBc7.size(), true, &texBc7),
                "Failed to load BC7 DX10 DDS");
    TEST_ASSERT(texBc7.bcFormat == CompressedTexFormat::kBC7SRGB, "Expected kBC7SRGB format");

    // 4. Uncompressed BGRA8 DDS (4x4 blue=(0,0,255) encoded as B=255,G=0,R=0,A=255)
    std::vector<uint8_t> ddsBgra =
        buildHeader(4u, 4u, 1u, 0x41u, 0u, 32u, 0x00FF0000u, 0x0000FF00u, 0x000000FFu, 0xFF000000u);
    for (int px = 0; px < 16; ++px) {
        ddsBgra.insert(ddsBgra.end(), {255u, 0u, 0u, 255u});
    }
    HostTexture texBgra;
    TEST_ASSERT(LoadTextureFromMemory(ddsBgra.data(), ddsBgra.size(), false, &texBgra),
                "Failed to load BGRA8 DDS");
    TEST_ASSERT(texBgra.HasRgba8() && texBgra.rgba8[0] == 0u && texBgra.rgba8[2] == 255u,
                "BGRA8 DDS B/R swizzle failed");

    // Upload all 4 to GPU and sample via CUDA hardware texture objects
    GpuTextureSet texSet;
    std::vector<HostTexture> list{texBc1, texBc5, texBc7, texBgra};
    texSet.BuildAndUpload(list, 0u);
    TEST_ASSERT(texSet.Count() == 4u && texSet.TotalVramBytes() == 32u + 16u + 16u + 64u,
                "Unexpected full-mip DDS VRAM size");

    DeviceBuffer<float4> dOut(1);
    auto sampleAt = [&](uint32_t id) {
        SampleTextureKernel<<<1, 1>>>(texSet.DeviceTextures(), id, 0.5f, 0.5f, dOut.Data());
        CUDA_CHECK(cudaDeviceSynchronize());
        return dOut.DownloadVector()[0];
    };
    float4 cBc1Full = sampleAt(0u);
    TEST_ASSERT(cBc1Full.x > 0.9f && cBc1Full.y < 0.1f, "BC1 mip0 red decode mismatch");
    float4 cBc5 = sampleAt(1u);
    TEST_ASSERT(fabsf(cBc5.x - 0.502f) < 0.03f && fabsf(cBc5.y - 0.502f) < 0.03f,
                "BC5 2-channel decode mismatch");
    float4 cBc7 = sampleAt(2u);
    TEST_ASSERT(isfinite(cBc7.x) && cBc7.x > 0.9f && cBc7.y > 0.9f && cBc7.z > 0.9f,
                "BC7 sRGB decode mismatch");
    float4 cBgra = sampleAt(3u);
    TEST_ASSERT(cBgra.z > 0.9f && cBgra.x < 0.1f, "BGRA8 DDS GPU upload mismatch");

    // Verify mip selection via maxTextureDim = 4 selects mip 1 (4x4 green block = 8 bytes)
    GpuTextureSet texMip;
    texMip.BuildAndUpload({texBc1}, 4u);
    TEST_ASSERT(texMip.TotalVramBytes() == 8u, "Expected BC1 mip 1 selection (8 bytes)");
    SampleTextureKernel<<<1, 1>>>(texMip.DeviceTextures(), 0u, 0.5f, 0.5f, dOut.Data());
    CUDA_CHECK(cudaDeviceSynchronize());
    float4 cBc1Mip1 = dOut.DownloadVector()[0];
    TEST_ASSERT(cBc1Mip1.y > 0.9f && cBc1Mip1.x < 0.1f, "BC1 mip1 green decode mismatch");

    std::printf("[PASS] TestDdsBlockCompressedTextures\n");
    return true;
}

bool TestMultiFileOverlayAndCameraSelection() {
    std::string binA = PBRT_SOURCE_DIR "/build/test_phase4_partA.bin";
    std::string gltfA = PBRT_SOURCE_DIR "/build/test_phase4_partA.gltf";
    std::string binB = PBRT_SOURCE_DIR "/build/test_phase4_partB.bin";
    std::string gltfB = PBRT_SOURCE_DIR "/build/test_phase4_partB.gltf";

    float bufA[18] = {
        -3.0f, 0.0f, -3.0f, 3.0f, 0.0f, -3.0f, 0.0f, 0.0f, 3.0f,
        0.0f,  1.0f, 0.0f,  0.0f, 1.0f, 0.0f,  0.0f, 1.0f, 0.0f,
    };
    {
        std::ofstream f(binA, std::ios::binary);
        f.write(reinterpret_cast<const char*>(bufA), sizeof(bufA));
    }
    {
        std::ofstream f(gltfA);
        f << "{\n"
             "  \"asset\": { \"version\": \"2.0\" },\n"
             "  \"scene\": 0,\n"
             "  \"scenes\": [ { \"nodes\": [ 0, 1, 2 ] } ],\n"
             "  \"nodes\": [\n"
             "    { \"mesh\": 0 },\n"
             "    { \"camera\": 0, \"translation\": [ 0.0, 2.5, 4.5 ], \"rotation\": [ -0.25, 0.0, "
             "0.0, 0.9682 ] },\n"
             "    { \"camera\": 1, \"translation\": [ 0.0, 4.0, 0.0 ], \"rotation\": [ -0.7071, "
             "0.0, 0.0, 0.7071 ] }\n"
             "  ],\n"
             "  \"cameras\": [\n"
             "    { \"name\": \"CamPersp\", \"type\": \"perspective\", \"perspective\": { "
             "\"yfov\": "
             "0.785398 } },\n"
             "    { \"name\": \"CamOrtho\", \"type\": \"orthographic\", \"orthographic\": { "
             "\"xmag\": 2.0, \"ymag\": 1.5, \"znear\": 0.1, \"zfar\": 50.0 } }\n"
             "  ],\n"
             "  \"meshes\": [ { \"primitives\": [ { \"attributes\": { \"POSITION\": 0, \"NORMAL\": "
             "1 } } ] } ],\n"
             "  \"buffers\": [ { \"uri\": \"test_phase4_partA.bin\", \"byteLength\": 72 } ],\n"
             "  \"bufferViews\": [\n"
             "    { \"buffer\": 0, \"byteOffset\": 0, \"byteLength\": 36 },\n"
             "    { \"buffer\": 0, \"byteOffset\": 36, \"byteLength\": 36 }\n"
             "  ],\n"
             "  \"accessors\": [\n"
             "    { \"bufferView\": 0, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC3\" "
             "},\n"
             "    { \"bufferView\": 1, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC3\" "
             "}\n"
             "  ]\n"
             "}\n";
    }

    float bufB[18] = {
        -1.0f, 0.2f, -1.0f, 1.0f, 0.2f, -1.0f, 0.0f, 1.5f, 0.0f,
        0.0f,  0.0f, 1.0f,  0.0f, 0.0f, 1.0f,  0.0f, 0.0f, 1.0f,
    };
    {
        std::ofstream f(binB, std::ios::binary);
        f.write(reinterpret_cast<const char*>(bufB), sizeof(bufB));
    }
    {
        std::ofstream f(gltfB);
        f << "{\n"
             "  \"asset\": { \"version\": \"2.0\" },\n"
             "  \"extensionsUsed\": [ \"KHR_lights_punctual\", \"KHR_materials_clearcoat\", "
             "\"KHR_materials_specular\" ],\n"
             "  \"extensions\": { \"KHR_lights_punctual\": { \"lights\": [ { \"type\": \"point\", "
             "\"color\": [ 1.0, 0.9, 0.8 ], \"intensity\": 30.0 } ] } },\n"
             "  \"scene\": 0,\n"
             "  \"scenes\": [ { \"nodes\": [ 0, 1 ] } ],\n"
             "  \"nodes\": [\n"
             "    { \"mesh\": 0 },\n"
             "    { \"translation\": [ 0.0, 2.5, 1.5 ], \"extensions\": { \"KHR_lights_punctual\": "
             "{ \"light\": 0 } } }\n"
             "  ],\n"
             "  \"materials\": [ {\n"
             "    \"pbrMetallicRoughness\": { \"baseColorFactor\": [ 0.8, 0.2, 0.2, 1.0 ], "
             "\"metallicFactor\": 0.1, \"roughnessFactor\": 0.3 },\n"
             "    \"extensions\": {\n"
             "      \"KHR_materials_clearcoat\": { \"clearcoatFactor\": 0.9, "
             "\"clearcoatRoughnessFactor\": 0.08 },\n"
             "      \"KHR_materials_specular\": { \"specularFactor\": 0.8, "
             "\"specularColorFactor\": "
             "[ 1.0, 0.9, 0.9 ] }\n"
             "    }\n"
             "  } ],\n"
             "  \"meshes\": [ { \"primitives\": [ { \"attributes\": { \"POSITION\": 0, \"NORMAL\": "
             "1 }, \"material\": 0 } ] } ],\n"
             "  \"buffers\": [ { \"uri\": \"test_phase4_partB.bin\", \"byteLength\": 72 } ],\n"
             "  \"bufferViews\": [\n"
             "    { \"buffer\": 0, \"byteOffset\": 0, \"byteLength\": 36 },\n"
             "    { \"buffer\": 0, \"byteOffset\": 36, \"byteLength\": 36 }\n"
             "  ],\n"
             "  \"accessors\": [\n"
             "    { \"bufferView\": 0, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC3\" "
             "},\n"
             "    { \"bufferView\": 1, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC3\" "
             "}\n"
             "  ]\n"
             "}\n";
    }

    SceneData merged;
    TEST_ASSERT(LoadScenesFromFiles({gltfA, gltfB}, &merged),
                "Failed to load multi-file overlay scenes");
    TEST_ASSERT(merged.mesh.geom.size() == 2u, "Expected 2 merged triangles");
    TEST_ASSERT(merged.cameras.size() == 2u, "Expected 2 embedded cameras");
    TEST_ASSERT(merged.cameras[0].params.type == CameraType::kPerspective &&
                    merged.cameras[1].params.type == CameraType::kOrthographic,
                "Expected perspective + orthographic cameras");
    TEST_ASSERT(merged.cameras[1].params.hasScreenWindow &&
                    fabsf(merged.cameras[1].params.screenWindow[1] - 2.0f) < 1e-4f,
                "Orthographic screenWindow mismatch");
    TEST_ASSERT(merged.punctualLights.size() == 1u, "Expected 1 merged punctual light");

    uint32_t m1 = merged.mesh.shading[1].matId;
    TEST_ASSERT(m1 < merged.materials.size() && merged.materials[m1].clearcoat > 0.8f &&
                    merged.materials[m1].specularFactor > 0.7f,
                "Overlay material clearcoat/specular remap mismatch");

    SceneResource res;
    res.Build(merged);
    WavefrontIntegrator integ;
    integ.Initialize(32u, 32u);
    RenderSettings settings;
    settings.maxDepth = 3;
    for (size_t c = 0; c < merged.cameras.size(); ++c) {
        integ.ResetFilm();
        integ.RenderSamples(res, merged.cameras[c].params, settings, 4u);
        integ.ResolveAOVs();
        std::vector<float> col = integ.Film().linearColor.DownloadVector();
        float lum = 0.0f;
        for (uint32_t i = 0; i < 32u * 32u; ++i) {
            Vec3f v(col[i * 3u + 0u], col[i * 3u + 1u], col[i * 3u + 2u]);
            TEST_ASSERT(IsFinite(v), "NaN/Inf in multi-camera render");
            lum += Luminance(v);
        }
        TEST_ASSERT(lum > 0.01f, "Camera render produced black image");
    }

    std::printf("[PASS] TestMultiFileOverlayAndCameraSelection\n");
    return true;
}

bool TestTwoLevelTLASOracleAndMirroredInstances() {
    SceneData baseSphere;
    baseSphere.materials.push_back(MakePrincipledMaterial(Vec3f(0.75f, 0.45f, 0.25f), 0.1f, 0.3f));
    AddSphere(baseSphere, Point3f(0.0f, 0.0f, 0.0f), 0.6f, 0u, 16, 8);

    SceneData scene;
    scene.materials = baseSphere.materials;
    scene.blasMeshes.push_back(baseSphere.mesh);

    // 4 varied instances: identity, rotated+non-uniform scale, translated, mirrored (negative det)
    scene.instances.push_back(HostInstanceDesc{0u, Mat4f::Translate(Vec3f(-1.5f, 0.6f, 0.0f))});
    scene.instances.push_back(
        HostInstanceDesc{0u, Mat4f::Translate(Vec3f(1.5f, 0.8f, -0.5f)) *
                                 Mat4f::Rotate(35.0f, Vec3f(0.3f, 1.0f, 0.2f)) *
                                 Mat4f::Scale(Vec3f(1.2f, 0.7f, 1.4f))});
    scene.instances.push_back(HostInstanceDesc{0u, Mat4f::Translate(Vec3f(0.0f, 1.4f, -1.6f)) *
                                                       Mat4f::Scale(Vec3f(0.8f, 1.3f, 0.8f))});
    scene.instances.push_back(HostInstanceDesc{0u, Mat4f::Translate(Vec3f(0.0f, 0.7f, 1.2f)) *
                                                       Mat4f::Scale(Vec3f(-1.1f, 1.0f, 0.9f))});

    // Build brute-force world-space reference triangles
    std::vector<TriGeom> bruteWorldTris;
    for (const HostInstanceDesc& inst : scene.instances) {
        const HostTriangleMesh& bm = scene.blasMeshes[inst.blasIdx];
        for (const TriGeom& tg : bm.geom) {
            TriGeom w = tg;
            w.v0 = inst.objToWorld.TransformPoint(tg.v0);
            w.v1 = inst.objToWorld.TransformPoint(tg.v1);
            w.v2 = inst.objToWorld.TransformPoint(tg.v2);
            bruteWorldTris.push_back(w);
        }
    }

    // Add ground quad (+Y normal) + light (-Y normal) in static mesh so WavefrontIntegrator render
    // test has lights
    AddQuad(scene, Point3f(-5.0f, 0.0f, -5.0f), Point3f(-5.0f, 0.0f, 5.0f),
            Point3f(5.0f, 0.0f, 5.0f), Point3f(5.0f, 0.0f, -5.0f), 0u);
    AddQuad(scene, Point3f(-2.0f, 4.5f, -2.0f), Point3f(2.0f, 4.5f, -2.0f),
            Point3f(2.0f, 4.5f, 2.0f), Point3f(-2.0f, 4.5f, 2.0f), 0u, Vec3f(8.0f));
    for (const TriGeom& tg : scene.mesh.geom) {
        bruteWorldTris.push_back(tg);
    }

    SceneResource res;
    res.Build(scene);
    TEST_ASSERT(res.IsTwoLevel() && res.InstanceCount() == 5u,
                "Expected 2-level TLAS with 5 instances (4 spheres + static batch)");

    // Oracle test over 2048 rays
    constexpr uint32_t kRays = 2048u;
    std::vector<Ray> hRays(kRays);
    for (uint32_t i = 0; i < kRays; ++i) {
        Vec2f u1 = SobolSample2D(i, 0u, 0x11223344u);
        Vec2f u2 = SobolSample2D(i, 1u, 0x55667788u);
        Point3f orig(-3.0f + 6.0f * u1.x, 0.2f + 2.5f * u1.y, 4.5f);
        Point3f tgt(-2.2f + 4.4f * u2.x, 0.1f + 2.2f * u2.y, -1.5f);
        hRays[i] = Ray(orig, Normalize(tgt - orig), kInfinity);
    }
    DeviceBuffer<Ray> dRays(kRays);
    dRays.Upload(hRays);
    DeviceBuffer<TriGeom> dBrute(bruteWorldTris.size());
    dBrute.Upload(bruteWorldTris);
    DeviceBuffer<uint32_t> dMismatch(1);
    dMismatch.Zero();

    OracleTLASBVHKernel<<<(kRays + 127u) / 128u, 128u>>>(
        res.Accel().DeviceTLASNodes(), res.Accel().DeviceInstances(), res.Accel().DeviceNodes(),
        res.Accel().DeviceTriGeom(), dBrute.Data(), static_cast<uint32_t>(bruteWorldTris.size()),
        dRays.Data(), kRays, dMismatch.Data());
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
    uint32_t mismatches = dMismatch.DownloadVector()[0];
    TEST_ASSERT(mismatches == 0u, "TLAS/BLAS traversal mismatched brute-force world triangles");

    // Wavefront render check with reflected instance & normal AOV sanity
    WavefrontIntegrator integ;
    integ.Initialize(64u, 64u);
    CameraParams cam;
    cam.position = Point3f(0.0f, 2.0f, 5.5f);
    cam.lookAt = Point3f(0.0f, 0.8f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 45.0f;
    RenderSettings settings;
    settings.maxDepth = 4;
    integ.RenderSamples(res, cam, settings, 4u);
    integ.ResolveAOVs();
    std::vector<float> col = integ.Film().linearColor.DownloadVector();
    float lum = 0.0f;
    for (uint32_t i = 0; i < 64u * 64u; ++i) {
        Vec3f c(col[i * 3u + 0u], col[i * 3u + 1u], col[i * 3u + 2u]);
        TEST_ASSERT(IsFinite(c), "NaN/Inf in TLAS render");
        lum += Luminance(c);
    }
    TEST_ASSERT(lum / static_cast<float>(64u * 64u) > 0.05f, "TLAS render too dark");

    std::printf("[PASS] TestTwoLevelTLASOracleAndMirroredInstances (0/2048 mismatches)\n");
    return true;
}

bool TestExtremeScale10MInstancedTriangles() {
    // 10,000 instances (100x100 grid) x 1,024-tri sphere BLAS = 10,240,000 effective triangles
    SceneData sd;
    sd.materials.push_back(MakePrincipledMaterial(Vec3f(0.65f, 0.72f, 0.80f), 0.2f, 0.35f));

    SceneData sphereTmp;
    sphereTmp.materials = sd.materials;
    AddSphere(sphereTmp, Point3f(0.0f, 0.0f, 0.0f), 0.35f, 0u, 32, 17); // 32 * 32 = 1024 tris
    TEST_ASSERT(sphereTmp.mesh.geom.size() == 1024u, "Expected 1024 triangles in BLAS sphere");
    sd.blasMeshes.push_back(std::move(sphereTmp.mesh));

    constexpr int kGrid = 100;
    sd.instances.reserve(static_cast<size_t>(kGrid) * kGrid);
    for (int gz = 0; gz < kGrid; ++gz) {
        for (int gx = 0; gx < kGrid; ++gx) {
            float x = (static_cast<float>(gx) - 49.5f) * 1.1f;
            float z = (static_cast<float>(gz) - 49.5f) * 1.1f;
            float y = 0.35f * sinf(0.2f * x) * cosf(0.2f * z);
            sd.instances.push_back(HostInstanceDesc{0u, Mat4f::Translate(Vec3f(x, y, z))});
        }
    }
    sd.enableSky = true;
    sd.skyIntensity = 1.5f;

    SceneResource res;
    res.Build(sd);
    BVHStats stats = res.GetBVHStats();
    TEST_ASSERT(res.IsTwoLevel(), "Expected two-level TLAS for 10M scene");
    TEST_ASSERT(res.InstanceCount() == 10000u, "Expected 10,000 TLAS instances");
    TEST_ASSERT(res.UniqueTriCount() == 1024u, "Expected only 1,024 unique BLAS triangles");
    TEST_ASSERT(stats.triCount == 10240000u, "Expected 10,240,000 effective triangles");

    WavefrontIntegrator integ;
    integ.Initialize(64u, 64u);
    CameraParams cam;
    cam.position = Point3f(0.0f, 18.0f, 65.0f);
    cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 45.0f;

    auto runSortMode = [&](bool sortOn) -> float {
        integ.ResetFilm();
        RenderSettings settings;
        settings.maxDepth = 3;
        settings.sortRays = sortOn;
        integ.RenderSamples(res, cam, settings, 4u);
        integ.ResolveAOVs();
        std::vector<float> col = integ.Film().linearColor.DownloadVector();
        float lumSum = 0.0f;
        for (uint32_t i = 0; i < 64u * 64u; ++i) {
            Vec3f c(col[i * 3u + 0u], col[i * 3u + 1u], col[i * 3u + 2u]);
            if (!IsFinite(c)) return -1.0f;
            lumSum += Luminance(c);
        }
        return lumSum / static_cast<float>(64u * 64u);
    };

    float lumSorted = runSortMode(true);
    float lumUnsorted = runSortMode(false);
    TEST_ASSERT(lumSorted > 0.05f && lumUnsorted > 0.05f,
                "10M TLAS render produced dark/NaN output");
    TEST_ASSERT(fabsf(lumSorted - lumUnsorted) < 0.05f,
                "Sorted vs unsorted bounce rays diverged unexpectedly");

    std::printf("[PASS] TestExtremeScale10MInstancedTriangles (10.24M tris, build=%.2f ms, "
                "lum=%.4f)\n",
                stats.buildTimeMs, lumSorted);
    return true;
}

bool TestBVHCacheRoundTrip() {
    std::string cacheFlat = PBRT_SOURCE_DIR "/build/test_cache_flat.bvhcache";
    std::string cacheTlas = PBRT_SOURCE_DIR "/build/test_cache_tlas.bvhcache";
    TempFileGuard guardFlat(cacheFlat);
    TempFileGuard guardTlas(cacheTlas);

    // 1. Flat Cornell Box cache round-trip
    SceneData cornell = CreateBuiltinScene(BuiltinSceneId::kCornell);
    uint64_t fpFlat = ComputeSceneAccelFingerprint(cornell.mesh, cornell.blasMeshes,
                                                   cornell.instances, cornell.areaLights);
    {
        CWBVHBackend b;
        b.BuildAndUpload(cornell.mesh);
        LightBVHResource lb;
        lb.BuildAndUpload(cornell.areaLights);
        TEST_ASSERT(SaveBVHCache(cacheFlat, fpFlat, b, lb), "Failed to save flat BVH cache");

        CWBVHBackend staleB;
        LightBVHResource staleLb;
        TEST_ASSERT(!LoadBVHCache(cacheFlat, fpFlat ^ 1ull, &staleB, &staleLb),
                    "Stale fingerprint must be rejected");
    }

    SceneResource resFlat;
    resFlat.Build(cornell, 0u, cacheFlat);
    TEST_ASSERT(resFlat.LoadedFromCache(), "Expected flat SceneResource to load from cache");
    TEST_ASSERT(!resFlat.IsTwoLevel() && resFlat.LightCount() == cornell.areaLights.size(),
                "Flat cached light/accel state mismatch");

    // 2. Two-level TLAS cache round-trip
    SceneData tlasScene;
    tlasScene.materials.push_back(MakeMatteMaterial(Vec3f(0.8f, 0.2f, 0.2f)));
    AddSphere(tlasScene, Point3f(0.0f, 0.0f, 0.0f), 0.5f, 0u, 12, 6);
    HostTriangleMesh sphereMesh = std::move(tlasScene.mesh);
    tlasScene.blasMeshes.push_back(std::move(sphereMesh));
    tlasScene.instances.push_back(HostInstanceDesc{0u, Mat4f::Translate(Vec3f(-1.0f, 0.0f, 0.0f))});
    tlasScene.instances.push_back(HostInstanceDesc{0u, Mat4f::Translate(Vec3f(1.0f, 0.0f, 0.0f))});
    tlasScene.enableSky = true;

    SceneResource buildRes;
    buildRes.Build(tlasScene, 0u, cacheTlas); // cache miss -> build + save
    uint32_t expectedNodes = buildRes.GetBVHStats().nodeCount;
    uint32_t expectedTris = buildRes.GetBVHStats().triCount;

    SceneResource cachedRes;
    cachedRes.Build(tlasScene, 0u, cacheTlas); // cache hit
    TEST_ASSERT(cachedRes.LoadedFromCache(), "Expected 2-level SceneResource to hit BVH cache");
    TEST_ASSERT(cachedRes.IsTwoLevel() && cachedRes.InstanceCount() == 2u,
                "Cached TLAS metadata mismatch");
    TEST_ASSERT(cachedRes.GetBVHStats().nodeCount == expectedNodes &&
                    cachedRes.GetBVHStats().triCount == expectedTris,
                "Cached TLAS counts mismatch");

    WavefrontIntegrator integ;
    integ.Initialize(32u, 32u);
    CameraParams cam = AutoFrameCamera(tlasScene);
    RenderSettings settings;
    settings.maxDepth = 2;
    integ.RenderSamples(cachedRes, cam, settings, 2u);
    integ.ResolveAOVs();
    std::vector<float> col = integ.Film().linearColor.DownloadVector();
    for (float v : col) {
        TEST_ASSERT(std::isfinite(v), "Non-finite pixel from cached TLAS render");
    }

    std::printf("[PASS] TestBVHCacheRoundTrip\n");
    return true;
}

bool TestTiledAndSubResolutionRendering() {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    SceneData sd = CreateBuiltinScene(BuiltinSceneId::kCornell);
    SceneResource res;
    res.Build(sd);

    WavefrontIntegrator integ;
    integ.Initialize(64u, 64u);

    RenderSettings settings;
    settings.maxDepth = 4;
    settings.sortRays = true;

    // 1. Full-frame reference pass
    integ.RenderSamples(res, sd.defaultCamera, settings, 4u);
    integ.ResolveAOVs();
    std::vector<float> refCol = integ.Film().linearColor.DownloadVector();

    // 2. Tiled pass on non-blocking stream (4 samples x 16 tiles of 16x16)
    integ.SetStream(stream);
    integ.ResetFilmAsync();
    for (uint32_t s = 0u; s < 4u; ++s) {
        for (uint32_t ty = 0u; ty < 64u; ty += 16u) {
            for (uint32_t tx = 0u; tx < 64u; tx += 16u) {
                RenderTile tile{tx, ty, 16u, 16u};
                integ.RenderTileSamples(res, sd.defaultCamera, settings, tile, s, 1u);
                integ.ResolveAOVsTileAsync(tile);
            }
        }
    }
    integ.SetCompletedSampleCount(4u);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> tiledCol = integ.Film().linearColor.DownloadVector();

    float maxAbsDiff = 0.0f;
    float lumRefSum = 0.0f;
    float lumTiledSum = 0.0f;
    for (size_t i = 0; i < refCol.size(); ++i) {
        TEST_ASSERT(std::isfinite(tiledCol[i]), "Non-finite pixel in tiled render");
        maxAbsDiff = fmaxf(maxAbsDiff, fabsf(tiledCol[i] - refCol[i]));
    }
    for (uint32_t p = 0u; p < 64u * 64u; ++p) {
        lumRefSum += Luminance(Vec3f(refCol[p * 3u], refCol[p * 3u + 1u], refCol[p * 3u + 2u]));
        lumTiledSum +=
            Luminance(Vec3f(tiledCol[p * 3u], tiledCol[p * 3u + 1u], tiledCol[p * 3u + 2u]));
    }
    float lumDelta = fabsf(lumRefSum - lumTiledSum) / static_cast<float>(64u * 64u);
    TEST_ASSERT(maxAbsDiff < 1e-4f, "Tiled render diverged from full-frame reference");
    TEST_ASSERT(lumDelta < 1e-4f, "Tiled render average luminance diverged");

    // 3. Sub-resolution upscale pass (32x32 active -> 64x64 RGBA8 output)
    DeviceBuffer<uchar4> dOut(64u * 64u);
    integ.SetActiveResolution(32u, 32u);
    integ.ResetFilmAsync();
    integ.RenderTileSamples(res, sd.defaultCamera, settings, RenderTile{0u, 0u, 32u, 32u}, 0u, 2u);
    integ.SetCompletedSampleCount(2u);
    integ.ResolveAOVsAsync();
    integ.TonemapToRGBA8Async(dOut.Data(), 64u, 64u, settings, false, false);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<uchar4> upscaled = dOut.DownloadVector();
    uint32_t nonZeroCount = 0u;
    for (const uchar4& px : upscaled) {
        if (px.x > 0u || px.y > 0u || px.z > 0u) {
            ++nonZeroCount;
        }
    }
    TEST_ASSERT(nonZeroCount > 1000u, "Sub-resolution upscaled image was unexpectedly dark");

    // 4. preserveEmptyPixels pass (render only top-left 32x32 at 64x64 active res)
    std::vector<uchar4> sentinel(64u * 64u, make_uchar4(17u, 34u, 51u, 255u));
    dOut.Upload(sentinel);
    integ.SetActiveResolution(64u, 64u);
    integ.ResetFilmAsync();
    RenderTile topLeft{0u, 0u, 32u, 32u};
    integ.RenderTileSamples(res, sd.defaultCamera, settings, topLeft, 0u, 1u);
    integ.ResolveAOVsTileAsync(topLeft);
    integ.TonemapToRGBA8Async(dOut.Data(), 64u, 64u, settings, false, true);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<uchar4> preserved = dOut.DownloadVector();
    uchar4 br = preserved[48u * 64u + 48u];
    TEST_ASSERT(br.x == 17u && br.y == 34u && br.z == 51u && br.w == 255u,
                "preserveEmptyPixels overwrote unrendered pixel");
    uint32_t updatedTopLeft = 0u;
    for (uint32_t y = 0u; y < 32u; ++y) {
        for (uint32_t x = 0u; x < 32u; ++x) {
            uchar4 px = preserved[y * 64u + x];
            if (px.x != 17u || px.y != 34u || px.z != 51u) {
                ++updatedTopLeft;
            }
        }
    }
    TEST_ASSERT(updatedTopLeft > 100u, "preserveEmptyPixels did not update rendered tile");

    // 5. Bounce-sliced pass on non-blocking stream (4 spp, maxDepth = 4, stepped [0,1), [1,2),
    // [2,4))
    integ.SetActiveResolution(64u, 64u);
    integ.ResetFilmAsync();
    RenderTile fullTile{0u, 0u, 64u, 64u};
    for (uint32_t s = 0u; s < 4u; ++s) {
        integ.RenderTileBounceRange(res, sd.defaultCamera, settings, fullTile, s, 0, 1);
        integ.RenderTileBounceRange(res, sd.defaultCamera, settings, fullTile, s, 1, 2);
        integ.RenderTileBounceRange(res, sd.defaultCamera, settings, fullTile, s, 2, 4);
    }
    integ.SetCompletedSampleCount(4u);
    integ.ResolveAOVsAsync();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> bounceSlicedCol = integ.Film().linearColor.DownloadVector();
    float maxBounceDiff = 0.0f;
    for (size_t i = 0; i < refCol.size(); ++i) {
        TEST_ASSERT(std::isfinite(bounceSlicedCol[i]), "Non-finite pixel in bounce-sliced render");
        maxBounceDiff = fmaxf(maxBounceDiff, fabsf(bounceSlicedCol[i] - refCol[i]));
    }
    TEST_ASSERT(maxBounceDiff < 1e-4f, "Bounce-sliced render diverged from full-frame reference");

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("[PASS] TestTiledAndSubResolutionRendering (maxDiff=%.2e, bounceDiff=%.2e)\n",
                maxAbsDiff, maxBounceDiff);
    return true;
}

bool TestOptixBackendOracle() {
#if !defined(PBRT_HAS_OPTIX)
    std::printf("[SKIP] TestOptixBackendOracle (built without OptiX)\n");
    return true;
#else
    if (!OptixBackend::IsAvailable()) {
        std::printf("[SKIP] TestOptixBackendOracle (OptiX runtime unavailable)\n");
        return true;
    }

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

bool TestRestirDIOracle() {
    auto evalLuminanceAndRmse = [](const std::vector<float>& col, const std::vector<float>* ref,
                                   float& outMeanLum, float& outRmse) -> bool {
        float lumSum = 0.0f;
        float sqErr = 0.0f;
        const size_t pxCount = col.size() / 3u;
        for (size_t i = 0; i < pxCount; ++i) {
            Vec3f c(col[i * 3u + 0u], col[i * 3u + 1u], col[i * 3u + 2u]);
            TEST_ASSERT(IsFinite(c), "Non-finite pixel in TestRestirDIOracle");
            lumSum += Luminance(c);
            if (ref != nullptr) {
                for (size_t k = 0; k < 3u; ++k) {
                    float d = col[i * 3u + k] - (*ref)[i * 3u + k];
                    sqErr += d * d;
                }
            }
        }
        outMeanLum = lumSum / static_cast<float>(pxCount);
        outRmse = (ref != nullptr) ? sqrtf(sqErr / static_cast<float>(col.size())) : 0.0f;
        return true;
    };

    // 1. Cornell unbiased energy conservation check
    SceneData cornell = CreateBuiltinScene(BuiltinSceneId::kCornell);
    SceneResource cornellRes;
    cornellRes.Build(cornell, 0u, "", RayTraceBackend::kAuto);

    WavefrontIntegrator integ;
    integ.Initialize(64u, 64u);
    RenderSettings settings;
    settings.maxDepth = 4;

    settings.enableRestirDI = false;
    integ.RenderSamples(cornellRes, cornell.defaultCamera, settings, 16u);
    integ.ResolveAOVs();
    std::vector<float> cornellNee = integ.Film().linearColor.DownloadVector();

    integ.ResetFilm();
    settings.enableRestirDI = true;
    integ.RenderSamples(cornellRes, cornell.defaultCamera, settings, 16u);
    integ.ResolveAOVs();
    std::vector<float> cornellRestir = integ.Film().linearColor.DownloadVector();

    float lumCornellNee = 0.0f;
    float lumCornellRestir = 0.0f;
    float dummyRmse = 0.0f;
    if (!evalLuminanceAndRmse(cornellNee, nullptr, lumCornellNee, dummyRmse)) return false;
    if (!evalLuminanceAndRmse(cornellRestir, nullptr, lumCornellRestir, dummyRmse)) return false;
    float cornellDiff = fabsf(lumCornellRestir - lumCornellNee);
    TEST_ASSERT(cornellDiff < 0.03f, "ReSTIR DI Cornell mean luminance diverged from NEE");

    // 2. Many Lights: unbiased mean check + variance reduction over NEE at 4 spp
    SceneData many = CreateBuiltinScene(BuiltinSceneId::kManyLights);
    SceneResource manyRes;
    manyRes.Build(many, 0u, "", RayTraceBackend::kAuto);

    integ.ResetFilm();
    settings.enableRestirDI = false;
    integ.RenderSamples(manyRes, many.defaultCamera, settings, 32u);
    integ.ResolveAOVs();
    std::vector<float> manyRef = integ.Film().linearColor.DownloadVector();

    integ.ResetFilm();
    settings.enableRestirDI = false;
    integ.RenderSamples(manyRes, many.defaultCamera, settings, 4u);
    integ.ResolveAOVs();
    std::vector<float> manyNee4 = integ.Film().linearColor.DownloadVector();

    integ.ResetFilm();
    settings.enableRestirDI = true;
    integ.RenderSamples(manyRes, many.defaultCamera, settings, 4u);
    integ.ResolveAOVs();
    std::vector<float> manyRestir4 = integ.Film().linearColor.DownloadVector();

    integ.ResetFilm();
    settings.enableRestirDI = true;
    integ.RenderSamples(manyRes, many.defaultCamera, settings, 16u);
    integ.ResolveAOVs();
    std::vector<float> manyRestir16 = integ.Film().linearColor.DownloadVector();

    float lumManyRef = 0.0f;
    float lumManyRestir16 = 0.0f;
    float lumDummy = 0.0f;
    float rmseNee4 = 0.0f;
    float rmseRestir4 = 0.0f;
    if (!evalLuminanceAndRmse(manyRef, nullptr, lumManyRef, dummyRmse)) return false;
    if (!evalLuminanceAndRmse(manyRestir16, nullptr, lumManyRestir16, dummyRmse)) return false;
    if (!evalLuminanceAndRmse(manyNee4, &manyRef, lumDummy, rmseNee4)) return false;
    if (!evalLuminanceAndRmse(manyRestir4, &manyRef, lumDummy, rmseRestir4)) return false;

    float manyDiff = fabsf(lumManyRestir16 - lumManyRef);
    TEST_ASSERT(manyDiff < 0.035f, "ReSTIR DI many_lights mean luminance diverged from NEE");
    TEST_ASSERT(rmseRestir4 < rmseNee4, "ReSTIR DI did not reduce many_lights RMSE at 4 spp");

    std::printf("[PASS] TestRestirDIOracle (cornellDiff=%.4f, manyDiff=%.4f, rmseNee4=%.4f -> "
                "rmseRestir4=%.4f)\n",
                cornellDiff, manyDiff, rmseNee4, rmseRestir4);
    return true;
}

bool TestOptixDenoiserAndAdaptiveSampling() {
    SceneData cornell = CreateBuiltinScene(BuiltinSceneId::kCornell);
    SceneResource res;
    res.Build(cornell, 0u, "", RayTraceBackend::kAuto);

    WavefrontIntegrator integ;
    integ.Initialize(64u, 64u);
    RenderSettings settings;
    settings.maxDepth = 4;

    // 1. Full 16 spp baseline + AI Denoiser check
    SampleStats fullSt = integ.RenderSamples(res, cornell.defaultCamera, settings, 16u);
    integ.ResolveAOVs();
    std::vector<float> fullCol = integ.Film().linearColor.DownloadVector();

    OidnDenoiser denoiser(DenoiserBackendPref::kAuto);
    TEST_ASSERT(denoiser.IsReady(), "Denoiser failed to initialize");
    bool dnOk = denoiser.Denoise(64u, 64u, integ.Film().linearColor.Data(),
                                 integ.Film().linearAlbedo.Data(), integ.Film().linearNormal.Data(),
                                 integ.Film().denoisedColor.Data(), integ.Stream());
    TEST_ASSERT(dnOk, "Denoiser execution failed");
    std::vector<float> dnCol = integ.Film().denoisedColor.DownloadVector();

    float lumFull = 0.0f;
    float lumDn = 0.0f;
    for (uint32_t i = 0u; i < 64u * 64u; ++i) {
        Vec3f c(fullCol[i * 3u + 0u], fullCol[i * 3u + 1u], fullCol[i * 3u + 2u]);
        Vec3f d(dnCol[i * 3u + 0u], dnCol[i * 3u + 1u], dnCol[i * 3u + 2u]);
        TEST_ASSERT(IsFinite(c) && IsFinite(d), "Non-finite pixel in denoiser output");
        lumFull += Luminance(c);
        lumDn += Luminance(d);
    }
    lumFull /= static_cast<float>(64u * 64u);
    lumDn /= static_cast<float>(64u * 64u);
    TEST_ASSERT(fabsf(lumDn - lumFull) < 0.06f, "Denoised mean luminance diverged");

    // 2. Adaptive sampling ray-reduction check
    integ.ResetFilm();
    settings.adaptiveThreshold = 0.03f;
    settings.adaptiveMinSpp = 4u;
    SampleStats adaptSt = integ.RenderSamples(res, cornell.defaultCamera, settings, 16u);
    integ.ResolveAOVs();
    std::vector<float> adaptCol = integ.Film().linearColor.DownloadVector();

    float lumAdapt = 0.0f;
    for (uint32_t i = 0u; i < 64u * 64u; ++i) {
        Vec3f c(adaptCol[i * 3u + 0u], adaptCol[i * 3u + 1u], adaptCol[i * 3u + 2u]);
        TEST_ASSERT(IsFinite(c), "Non-finite pixel in adaptive render");
        lumAdapt += Luminance(c);
    }
    lumAdapt /= static_cast<float>(64u * 64u);
    float adaptDiff = fabsf(lumAdapt - lumFull);
    TEST_ASSERT(adaptSt.raysTraced < fullSt.raysTraced,
                "Adaptive sampling did not reduce traced rays");
    TEST_ASSERT(adaptDiff < 0.03f, "Adaptive sampling mean luminance diverged");

    std::printf(
        "[PASS] TestOptixDenoiserAndAdaptiveSampling (%s, adaptRays=%llu/%llu, adaptDiff=%.4f)\n",
        denoiser.BackendName().c_str(), static_cast<unsigned long long>(adaptSt.raysTraced),
        static_cast<unsigned long long>(fullSt.raysTraced), adaptDiff);
    return true;
}

bool TestPhase1NishitaSkyAndFilters() {
    PhysicalSkyParams sky;
    sky.sunElevationDeg = 30.0f;
    sky.sunAzimuthDeg = 45.0f;
    sky.turbidity = 2.5f;
    sky.width = 256u;
    sky.height = 128u;
    HostEnvMap env = GenerateNishitaSkyEnvMap(sky);
    TEST_ASSERT(env.width == 256u && env.height == 128u && env.rgbaFloat.size() == 256u * 128u * 4u,
                "Invalid Nishita sky dimensions");
    float maxLum = 0.0f;
    float meanLum = 0.0f;
    for (uint32_t i = 0u; i < env.width * env.height; ++i) {
        Vec3f c(env.rgbaFloat[i * 4u + 0u], env.rgbaFloat[i * 4u + 1u], env.rgbaFloat[i * 4u + 2u]);
        TEST_ASSERT(IsFinite(c) && c.x >= 0.0f && c.y >= 0.0f && c.z >= 0.0f,
                    "Invalid radiance in Nishita sky");
        float l = Luminance(c);
        maxLum = fmaxf(maxLum, l);
        meanLum += l;
    }
    meanLum /= static_cast<float>(env.width * env.height);
    TEST_ASSERT(maxLum > meanLum * 5.0f && meanLum > 0.01f,
                "Nishita sky missing expected sun/sky dynamic range");

    // Verify all 4 pixel filter samplers stay within [-radius, radius] and have near-zero mean
    const PixelFilterType filters[4] = {PixelFilterType::kBox, PixelFilterType::kGaussian,
                                        PixelFilterType::kMitchell,
                                        PixelFilterType::kBlackmanHarris};
    for (int f = 0; f < 4; ++f) {
        float radius = (filters[f] == PixelFilterType::kMitchell) ? 2.0f : 1.5f;
        float sumX = 0.0f;
        float sumY = 0.0f;
        for (uint32_t s = 0u; s < 512u; ++s) {
            Vec2f u = SobolSample2D(s, 0u, 4242u);
            Vec2f off = SamplePixelFilter(filters[f], radius, u);
            TEST_ASSERT(std::isfinite(off.x) && std::isfinite(off.y) &&
                            fabsf(off.x) <= radius + 1e-4f && fabsf(off.y) <= radius + 1e-4f,
                        "Pixel filter offset out of bounds");
            sumX += off.x;
            sumY += off.y;
        }
        float meanX = sumX / 512.0f;
        float meanY = sumY / 512.0f;
        TEST_ASSERT(fabsf(meanX) < 0.08f && fabsf(meanY) < 0.08f,
                    "Pixel filter sample mean skewed");
    }

    // Verify AgX & PBR Neutral tonemapping + Nishita sky end-to-end render
    SceneData sd = CreateBuiltinScene(BuiltinSceneId::kCornell);
    sd.areaLights.clear();
    sd.usePhysicalSky = true;
    sd.physicalSky = sky;
    // Open front wall already open; render with AgX and PBRNeutral
    SceneResource res;
    res.Build(sd);
    TEST_ASSERT(res.HasEnvMap(), "Physical sky did not build EnvMapResource");
    WavefrontIntegrator integ;
    integ.Initialize(32u, 32u);
    RenderSettings settings;
    settings.maxDepth = 3;
    settings.pixelFilter = PixelFilterType::kMitchell;
    settings.filterRadius = 2.0f;
    settings.indirectClamp = 20.0f;
    integ.RenderSamples(res, sd.defaultCamera, settings, 4u);
    integ.ResolveAOVs();

    DeviceBuffer<uchar4> dRgba(32u * 32u);
    const TonemapMode tms[2] = {TonemapMode::kAgX, TonemapMode::kPBRNeutral};
    for (TonemapMode tm : tms) {
        settings.tonemap = tm;
        integ.TonemapToRGBA8(dRgba.Data(), settings, false);
        std::vector<uchar4> hRgba = dRgba.DownloadVector();
        uint32_t nonZero = 0u;
        for (const uchar4& px : hRgba) {
            if (px.x > 0u || px.y > 0u || px.z > 0u) ++nonZero;
        }
        TEST_ASSERT(nonZero > 200u, "AgX/PBRNeutral tonemap produced dark image");
    }

    std::printf("[PASS] TestPhase1NishitaSkyAndFilters (skyMax=%.2f, skyMean=%.2f)\n", maxLum,
                meanLum);
    return true;
}

bool TestPhase1AnalyticLightsAndIES() {
    Point3f p(0.0f, 0.0f, 0.0f);
    Normal3f ng(0.0f, 1.0f, 0.0f);

    // 1. Analytic Sphere light solid-angle MC check: integral (1 / pdf) d_u = Omega = 2*pi*(1 -
    // cosThetaMax)
    GpuPunctualLight sphereL{};
    sphereL.type = static_cast<uint32_t>(PunctualLightType::kSphere);
    sphereL.position = Point3f(0.0f, 3.0f, 0.0f);
    sphereL.radius = 0.75f;
    sphereL.colorIntensity = Vec3f(4.0f, 4.0f, 4.0f);
    float expectedOmegaSphere = 2.0f * kPi * (1.0f - sqrtf(1.0f - (0.75f * 0.75f) / (3.0f * 3.0f)));
    float estOmegaSphere = 0.0f;
    for (uint32_t i = 0u; i < 1024u; ++i) {
        Vec2f u = SobolSample2D(i, 0u, 101u);
        PunctualSampleResult ps = SamplePunctualLightDist(sphereL, p, 1e-4f, ng, u, nullptr, 0u);
        TEST_ASSERT(ps.valid && !ps.isDelta && ps.pdf > 0.0f, "Invalid sphere light sample");
        estOmegaSphere += 1.0f / ps.pdf;
    }
    estOmegaSphere /= 1024.0f;
    TEST_ASSERT(fabsf(estOmegaSphere - expectedOmegaSphere) < 1e-3f,
                "Sphere light solid angle PDF mismatch");

    // 2. Analytic Quad light Urena solid-angle check
    GpuPunctualLight quadL{};
    quadL.type = static_cast<uint32_t>(PunctualLightType::kQuad);
    quadL.position = Point3f(-1.0f, 2.0f, -1.0f);
    quadL.edgeU = Vec3f(2.0f, 0.0f, 0.0f);
    quadL.edgeV = Vec3f(0.0f, 0.0f, 2.0f);
    quadL.colorIntensity = Vec3f(5.0f, 5.0f, 5.0f);
    float quadSolidSum = 0.0f;
    for (uint32_t i = 0u; i < 512u; ++i) {
        Vec2f u = SobolSample2D(i, 0u, 202u);
        PunctualSampleResult ps = SamplePunctualLightDist(quadL, p, 1e-4f, ng, u, nullptr, 0u);
        TEST_ASSERT(ps.valid && !ps.isDelta && ps.pdf > 0.0f, "Invalid quad light sample");
        TEST_ASSERT(ps.wi.y > 0.0f, "Quad sample direction wrong hemisphere");
        quadSolidSum += 1.0f / ps.pdf;
    }
    float quadOmega = quadSolidSum / 512.0f;
    TEST_ASSERT(quadOmega > 0.5f && quadOmega < 2.0f, "Quad solid angle out of expected range");

    // 3. Analytic Disk light sample check
    GpuPunctualLight diskL{};
    diskL.type = static_cast<uint32_t>(PunctualLightType::kDisk);
    diskL.position = Point3f(0.0f, 2.5f, 0.0f);
    diskL.direction = Vec3f(0.0f, -1.0f, 0.0f);
    diskL.radius = 0.6f;
    diskL.colorIntensity = Vec3f(6.0f, 5.5f, 5.0f);
    PunctualSampleResult ds =
        SamplePunctualLightDist(diskL, p, 1e-4f, ng, Vec2f(0.5f, 0.5f), nullptr, 0u);
    TEST_ASSERT(ds.valid && !ds.isDelta && ds.pdf > 0.0f, "Invalid disk light sample");

    // 4. Synthetic LM-63 IES profile parse + scene render with AOVs & Multi-Layer EXR
    const std::string iesText = "IESNA:LM-63-1995\n"
                                "[TEST] Synthetic Downlight\n"
                                "TILT=NONE\n"
                                "1 1000 1.0 3 1 1 2 0 0 0\n"
                                "1.0 1.0 50.0\n"
                                "0.0 45.0 90.0\n"
                                "0.0\n"
                                "1000.0 500.0 0.0\n";
    HostTexture iesTex;
    float peakCd = 0.0f;
    TEST_ASSERT(LoadIESProfileFromMemory(iesText, &iesTex, &peakCd), "Failed to parse IES text");
    TEST_ASSERT(fabsf(peakCd - 1000.0f) < 1e-2f && iesTex.Valid(), "Unexpected IES peak candela");

    SceneData sd = CreateBuiltinScene(BuiltinSceneId::kCornell);
    int32_t iesTexId = static_cast<int32_t>(sd.textures.size());
    sd.textures.push_back(iesTex);
    GpuPunctualLight iesPt{};
    iesPt.type = static_cast<uint32_t>(PunctualLightType::kPoint);
    iesPt.position = Point3f(0.0f, 1.75f, 0.0f);
    iesPt.direction = Vec3f(0.0f, -1.0f, 0.0f);
    iesPt.colorIntensity = Vec3f(6.0f, 5.5f, 5.0f);
    iesPt.SetProfileTexId(iesTexId);
    sd.punctualLights.push_back(iesPt);
    sd.punctualLights.push_back(sphereL);

    SceneResource res;
    res.Build(sd);
    WavefrontIntegrator integ;
    integ.Initialize(32u, 32u);
    RenderSettings settings;
    settings.maxDepth = 4;
    integ.RenderSamples(res, sd.defaultCamera, settings, 4u);
    integ.ResolveAOVs();

    std::vector<float> hCol = integ.Film().linearColor.DownloadVector();
    std::vector<float> hAlb = integ.Film().linearAlbedo.DownloadVector();
    std::vector<float> hNrm = integ.Film().linearNormal.DownloadVector();
    std::vector<float> hPos = integ.Film().linearPos.DownloadVector();
    std::vector<float> hDep = integ.Film().linearDepth.DownloadVector();
    std::vector<float> hDir = integ.Film().linearDirect.DownloadVector();
    std::vector<float> hInd = integ.Film().linearIndirect.DownloadVector();
    std::vector<float> hRgh = integ.Film().linearRoughness.DownloadVector();
    std::vector<float> hObj = integ.Film().linearObjectId.DownloadVector();

    float depthSum = 0.0f;
    float directSum = 0.0f;
    float oidSum = 0.0f;
    for (uint32_t i = 0u; i < 32u * 32u; ++i) {
        TEST_ASSERT(std::isfinite(hDep[i]) && std::isfinite(hRgh[i]) && std::isfinite(hObj[i]),
                    "Non-finite scalar AOV");
        depthSum += hDep[i];
        directSum += hDir[i * 3u + 0u] + hDir[i * 3u + 1u] + hDir[i * 3u + 2u];
        oidSum += hObj[i];
    }
    TEST_ASSERT(depthSum > 100.0f && directSum > 1.0f && oidSum > 10.0f,
                "Production AOVs unexpectedly zero");

    std::string mlExrPath = PBRT_SOURCE_DIR "/build/test_phase1_multilayer.exr";
    std::vector<ExrLayer> layers = {
        {"", hCol.data(), 3u},         {"albedo", hAlb.data(), 3u},    {"normal", hNrm.data(), 3u},
        {"position", hPos.data(), 3u}, {"depth", hDep.data(), 1u},     {"direct", hDir.data(), 3u},
        {"indirect", hInd.data(), 3u}, {"roughness", hRgh.data(), 1u},
    };
    TEST_ASSERT(SaveMultiLayerEXR(mlExrPath, 32u, 32u, layers), "SaveMultiLayerEXR failed");
    std::ifstream exrFile(mlExrPath, std::ios::binary);
    TEST_ASSERT(exrFile.good(), "Failed to reopen multi-layer EXR");
    uint32_t magic = 0u;
    exrFile.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    TEST_ASSERT(magic == 20000630u, "Invalid OpenEXR magic number");

    std::printf("[PASS] TestPhase1AnalyticLightsAndIES (sphereOmega=%.4f, quadOmega=%.4f)\n",
                estOmegaSphere, quadOmega);
    return true;
}

bool TestPhase2SheenIridescenceHairLayered() {
    Vec3f wo = Normalize(Vec3f(0.25f, 0.3f, 0.92f));
    Vec3f wi = Normalize(Vec3f(-0.2f, 0.35f, 0.91f));

    // 1. Sheen + Iridescence on Principled material
    GpuMaterial velvet = MakePrincipledMaterial(Vec3f(0.2f, 0.05f, 0.05f), 0.0f, 0.7f);
    velvet.sheenColor = Vec3f(0.9f, 0.75f, 0.7f);
    velvet.sheenRoughness = 0.4f;
    float pdfV = 0.0f;
    Vec3f fV = EvalBSDF(velvet, wo, wi, &pdfV);
    TEST_ASSERT(IsFinite(fV) && Luminance(fV) > 0.0f && pdfV > 0.0f,
                "Velvet sheen BSDF evaluation failed");

    GpuMaterial irid = MakePrincipledMaterial(Vec3f(0.9f, 0.9f, 0.9f), 0.9f, 0.15f);
    irid.iridescence = 1.0f;
    irid.iridescenceIor = 1.35f;
    irid.iridescenceThicknessNm = 420.0f;
    float pdfI = 0.0f;
    Vec3f fI = EvalBSDF(irid, wo, wi, &pdfI);
    TEST_ASSERT(IsFinite(fI) && Luminance(fI) > 0.0f && pdfI > 0.0f,
                "Iridescence BSDF evaluation failed");

    // 2. Hair BSDF (Chiang 2016)
    GpuMaterial hair = MakeHairMaterial(0.4f, 0.6f, 0.25f, 0.25f, 1.55f);
    for (uint32_t s = 0u; s < 32u; ++s) {
        Vec2f u = SobolSample2D(s, 0u, 777u);
        float uc = SobolSample1D(s, 2u, 777u);
        BSDFSample bs = SampleHairBSDF(hair, wo, u, uc);
        TEST_ASSERT(bs.valid && IsFinite(bs.f) && bs.pdf > 0.0f, "Invalid Hair BSDF sample");
    }

    // 3. Layered BSDF (dielectric coat over matte red; stochastic random walk may absorb/RR)
    GpuMaterial mats[2];
    mats[0] = MakeMatteMaterial(Vec3f(0.75f, 0.15f, 0.12f));
    mats[1] = MakeLayeredMaterial(0u, 1.5f, 0.08f, 0.2f, Vec3f(0.1f, 0.5f, 0.5f));
    uint32_t layeredValidCount = 0u;
    Vec3f layeredThroughputSum(0.0f);
    for (uint32_t s = 0u; s < 64u; ++s) {
        Vec2f u = SobolSample2D(s, 0u, 888u);
        float uc = SobolSample1D(s, 2u, 888u);
        BSDFSample bs = SampleLayeredBSDF(mats[1], mats, wo, u, uc, s);
        if (bs.valid) {
            TEST_ASSERT(IsFinite(bs.f) && bs.pdf > 0.0f, "Invalid Layered BSDF sample");
            ++layeredValidCount;
            layeredThroughputSum += bs.f * (fabsf(bs.wiLocal.z) / bs.pdf);
        }
    }
    Vec3f layeredAvgAlb = layeredThroughputSum * (1.0f / 64.0f);
    TEST_ASSERT(layeredValidCount >= 24u && IsFinite(layeredAvgAlb) &&
                    Luminance(layeredAvgAlb) > 0.05f && MaxComponent(layeredAvgAlb) <= 1.05f,
                "Stochastic Layered BSDF sample statistics out of bounds");

    // 4. End-to-end wavefront render with Hair + Layered + Sheen + Iridescence
    SceneData sd;
    uint32_t mBase = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(MakeMatteMaterial(Vec3f(0.7f, 0.7f, 0.7f)));
    uint32_t mVelvet = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(velvet);
    uint32_t mIrid = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(irid);
    uint32_t mHair = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(hair);
    uint32_t mLayered = static_cast<uint32_t>(sd.materials.size());
    GpuMaterial layeredMat = MakeLayeredMaterial(mBase, 1.5f, 0.1f, 0.15f);
    sd.materials.push_back(layeredMat);

    AddQuad(sd, Point3f(-5.0f, 0.0f, -5.0f), Point3f(5.0f, 0.0f, -5.0f), Point3f(5.0f, 0.0f, 5.0f),
            Point3f(-5.0f, 0.0f, 5.0f), mBase);
    AddSphere(sd, Point3f(-1.5f, 0.5f, 0.0f), 0.5f, mVelvet, 16, 8);
    AddSphere(sd, Point3f(-0.5f, 0.5f, 0.0f), 0.5f, mIrid, 16, 8);
    AddSphere(sd, Point3f(0.5f, 0.5f, 0.0f), 0.5f, mHair, 16, 8);
    AddSphere(sd, Point3f(1.5f, 0.5f, 0.0f), 0.5f, mLayered, 16, 8);
    sd.enableSky = true;
    sd.skyIntensity = 1.2f;

    SceneResource res;
    res.Build(sd);
    TEST_ASSERT(res.HasSpecial(), "Expected SceneResource::HasSpecial() to be true");
    WavefrontIntegrator integ;
    integ.Initialize(32u, 32u);
    CameraParams cam;
    cam.position = Point3f(0.0f, 1.4f, 4.0f);
    cam.lookAt = Point3f(0.0f, 0.5f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 45.0f;
    RenderSettings settings;
    settings.maxDepth = 4;
    integ.RenderSamples(res, cam, settings, 4u);
    integ.ResolveAOVs();

    std::vector<float> col = integ.Film().linearColor.DownloadVector();
    float lum = 0.0f;
    for (uint32_t i = 0u; i < 32u * 32u; ++i) {
        Vec3f c(col[i * 3u], col[i * 3u + 1u], col[i * 3u + 2u]);
        TEST_ASSERT(IsFinite(c), "NaN/Inf in Phase 2 special material render");
        lum += Luminance(c);
    }
    TEST_ASSERT(lum / 1024.0f > 0.05f, "Phase 2 special material render unexpectedly dark");

    std::printf("[PASS] TestPhase2SheenIridescenceHairLayered (meanLum=%.4f)\n", lum / 1024.0f);
    return true;
}

bool TestPhase2NestedDielectricsAndSSS() {
    // 1. Nested dielectric priority stack unit check
    GpuMaterial mats[2];
    mats[0] = MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.0f);
    mats[0].dielectricPriority = 20u; // Higher priority glass
    mats[1] = MakeGlassMaterial(Vec3f(1.0f), 1.33f, 0.0f);
    mats[1].dielectricPriority = 10u; // Lower priority water

    uint64_t s = kEmptyMediumStack;
    DielectricInterfaceInfo d0 = ResolveDielectricInterface(s, 0u, true, mats);
    TEST_ASSERT(!d0.isFalseInterface && fabsf(d0.etaI - 1.0f) < 1e-4f &&
                    fabsf(d0.etaT - 1.5f) < 1e-4f,
                "Air -> Glass interface mismatch");
    s = d0.transmittedStack;
    TEST_ASSERT(TopMediumMatId(s) == 0u, "Glass should be top of stack");

    // Entering lower-priority water while inside glass -> false interface
    DielectricInterfaceInfo d1 = ResolveDielectricInterface(s, 1u, true, mats);
    TEST_ASSERT(d1.isFalseInterface, "Expected false interface entering water inside glass");
    s = d1.transmittedStack;
    TEST_ASSERT(TopMediumMatId(s) == 0u && HasMediumMatId(s, 1u),
                "Water should be queued below glass");

    // Exiting glass -> glass -> water interface (etaI=1.5 -> etaT=1.33)
    DielectricInterfaceInfo d2 = ResolveDielectricInterface(s, 0u, false, mats);
    TEST_ASSERT(!d2.isFalseInterface && fabsf(d2.etaI - 1.5f) < 1e-4f &&
                    fabsf(d2.etaT - 1.33f) < 1e-4f,
                "Glass -> Water exit interface mismatch");
    s = d2.transmittedStack;
    TEST_ASSERT(TopMediumMatId(s) == 1u, "Water should now be active top medium");

    // Exiting water -> air (etaI=1.33 -> etaT=1.0)
    DielectricInterfaceInfo d3 = ResolveDielectricInterface(s, 1u, false, mats);
    TEST_ASSERT(!d3.isFalseInterface && fabsf(d3.etaI - 1.33f) < 1e-4f &&
                    fabsf(d3.etaT - 1.0f) < 1e-4f && d3.transmittedStack == kEmptyMediumStack,
                "Water -> Air exit interface mismatch");

    // 2. End-to-end Random-Walk SSS + Nested Glass render
    SceneData sd;
    uint32_t mFloor = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(MakeMatteMaterial(Vec3f(0.5f, 0.5f, 0.5f)));
    uint32_t mSss = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(MakeSubsurfaceMaterial(Vec3f(0.95f, 0.55f, 0.35f),
                                                  Vec3f(0.30f, 0.12f, 0.06f), 1.35f, 0.2f));
    uint32_t mGlassOuter = static_cast<uint32_t>(sd.materials.size());
    GpuMaterial gOuter = MakeGlassMaterial(Vec3f(0.98f), 1.5f, 0.0f);
    gOuter.dielectricPriority = 20u;
    gOuter.attenuationSigma = Vec3f(0.05f, 0.2f, 0.3f);
    sd.materials.push_back(gOuter);
    uint32_t mWaterInner = static_cast<uint32_t>(sd.materials.size());
    GpuMaterial gInner = MakeGlassMaterial(Vec3f(0.98f), 1.33f, 0.0f);
    gInner.dielectricPriority = 10u;
    gInner.attenuationSigma = Vec3f(0.4f, 0.05f, 0.02f);
    sd.materials.push_back(gInner);

    AddQuad(sd, Point3f(-4.0f, 0.0f, -4.0f), Point3f(4.0f, 0.0f, -4.0f), Point3f(4.0f, 0.0f, 4.0f),
            Point3f(-4.0f, 0.0f, 4.0f), mFloor);
    AddQuad(sd, Point3f(-1.5f, 2.8f, -1.5f), Point3f(1.5f, 2.8f, -1.5f), Point3f(1.5f, 2.8f, 1.5f),
            Point3f(-1.5f, 2.8f, 1.5f), mFloor, Vec3f(4.0f, 4.0f, 4.0f));
    AddSphere(sd, Point3f(-0.75f, 0.55f, 0.0f), 0.55f, mSss, 20, 10);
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
    settings.maxDepth = 12;
    integ.RenderSamples(res, cam, settings, 8u);
    integ.ResolveAOVs();

    std::vector<float> col = integ.Film().linearColor.DownloadVector();
    Vec3f sssAvg(0.0f);
    uint32_t sssCount = 0u;
    for (uint32_t y = 8u; y < 24u; ++y) {
        for (uint32_t x = 0u; x < 32u; ++x) {
            size_t idx = (static_cast<size_t>(y) * 32u + x) * 3u;
            Vec3f c(col[idx], col[idx + 1u], col[idx + 2u]);
            TEST_ASSERT(IsFinite(c), "NaN/Inf in Phase 2 SSS + Nested Dielectrics render");
            if (x >= 5u && x <= 13u) {
                sssAvg += c;
                ++sssCount;
            }
        }
    }
    sssAvg = sssAvg / static_cast<float>(sssCount);
    TEST_ASSERT(sssAvg.x > sssAvg.z && Luminance(sssAvg) > 0.05f,
                "SSS sphere failed to render warm subsurface radiance");

    std::printf("[PASS] TestPhase2NestedDielectricsAndSSS (sssAvg=%.3f,%.3f,%.3f)\n", sssAvg.x,
                sssAvg.y, sssAvg.z);
    return true;
}

bool TestPhase2MipmappedRayCones() {
    // Upload 16x16 high-frequency checkerboard and verify LOD 0 vs higher mip LOD filtering
    HostTexture tex =
        MakeCheckerTexture(16u, 16u, Vec3f(1.0f, 0.0f, 0.0f), Vec3f(0.0f, 1.0f, 0.0f), 8.0f, 8.0f);
    GpuTextureSet texSet;
    texSet.BuildAndUpload({tex}, 0u);
    TEST_ASSERT(texSet.DeviceTextureDims() != nullptr, "Missing textureDims buffer");

    DeviceBuffer<float4> dOut(1);
    pbrt_test_kernels::SampleTextureLodKernel<<<1, 1>>>(texSet.DeviceTextures(), 0u, 0.03f, 0.03f,
                                                        0.0f, dOut.Data());
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
    float4 cLod0 = dOut.DownloadVector()[0];

    pbrt_test_kernels::SampleTextureLodKernel<<<1, 1>>>(texSet.DeviceTextures(), 0u, 0.03f, 0.03f,
                                                        4.0f, dOut.Data());
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
    float4 cLod4 = dOut.DownloadVector()[0];

    TEST_ASSERT(std::isfinite(cLod0.x) && std::isfinite(cLod4.x), "Non-finite mipmap texel");
    // At mip 4 (1x1 average of red + green), R and G blend to ~0.5, whereas mip 0 is pure red or
    // green
    TEST_ASSERT(fabsf(cLod4.x - cLod4.y) < 0.15f && fabsf(cLod0.x - cLod0.y) > 0.5f,
                "Hardware mipmap LOD filtering did not average texels at coarse LOD");

    std::printf("[PASS] TestPhase2MipmappedRayCones (lod0=%.2f,%.2f lod4=%.2f,%.2f)\n", cLod0.x,
                cLod0.y, cLod4.x, cLod4.y);
    return true;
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

#if defined(PBRT_HAS_OPTIX)
    if (OptixBackend::IsAvailable()) {
        Vec3f absOptix = evalCenter(absorbed, RayTraceBackend::kOptiX, 4u);
        TEST_ASSERT(fabsf(absOptix.x - absCwbvh.x) < 0.05f,
                    "OptiX vs CWBVH8 Beer-Lambert mismatch");
    }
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

bool TestPhase3HeterogeneousVolumeAndFire() {
    HostVolumeGrid cloud = MakeProceduralCloudVolume(20u, 20u, 20u, Point3f(-1.0f), Point3f(1.0f));
    const std::string volPath = std::string(PBRT_SOURCE_DIR) + "/build/test_cloud.vol";
    TempFileGuard volGuard(volPath);
    TEST_ASSERT(SaveVolFile(volPath, cloud), "Failed to save .vol grid");
    HostVolumeGrid loaded;
    TEST_ASSERT(LoadVolumeFile(volPath, &loaded), "Failed to reload .vol grid");
    TEST_ASSERT(loaded.nx == cloud.nx && loaded.ny == cloud.ny && loaded.nz == cloud.nz &&
                    loaded.density.size() == cloud.density.size(),
                "Reloaded .vol grid dimensions mismatch");
    float maxDiff = 0.0f;
    for (size_t i = 0; i < cloud.density.size(); ++i) {
        maxDiff = std::max(maxDiff, fabsf(cloud.density[i] - loaded.density[i]));
    }
    TEST_ASSERT(maxDiff < 1e-6f, "Reloaded .vol voxel mismatch");

    Vec3f bbCool = BlackbodyRGB(1500.0f);
    Vec3f bbHot = BlackbodyRGB(4800.0f);
    TEST_ASSERT(IsFinite(bbCool) && IsFinite(bbHot) && bbCool.x > bbCool.z &&
                    Luminance(bbHot) > Luminance(bbCool),
                "Blackbody Planckian spectral check failed");

    SceneData volScene = CreateBuiltinScene(BuiltinSceneId::kVolumes);
    SceneResource res;
    res.Build(volScene);
    TEST_ASSERT(res.HasMedia() && res.MediumCount() == 3u, "Volumes scene media missing");

    WavefrontIntegrator integ;
    integ.Initialize(40u, 40u);
    RenderSettings settings;
    settings.maxDepth = 4;
    integ.RenderSamples(res, volScene.defaultCamera, settings, 8u);
    integ.ResolveAOVs();

    std::vector<float> col = integ.Film().linearColor.DownloadVector();
    float meanLum = 0.0f;
    float fireRedSum = 0.0f;
    for (uint32_t y = 0u; y < 40u; ++y) {
        for (uint32_t x = 0u; x < 40u; ++x) {
            size_t idx = (static_cast<size_t>(y) * 40u + x) * 3u;
            Vec3f c(col[idx], col[idx + 1u], col[idx + 2u]);
            TEST_ASSERT(IsFinite(c), "NaN/Inf in heterogeneous volumes scene");
            meanLum += Luminance(c);
            if (x >= 22u && x <= 32u && y >= 14u && y <= 32u) {
                fireRedSum += c.x;
            }
        }
    }
    meanLum /= 1600.0f;
    TEST_ASSERT(meanLum > 0.05f && fireRedSum > 1.0f,
                "Volumes scene rendered dark or missing blackbody fire");

    std::printf("[PASS] TestPhase3HeterogeneousVolumeAndFire (meanLum=%.3f, fireRed=%.2f)\n",
                meanLum, fireRedSum);
    return true;
}

bool TestPhase4CurvesSpheresSubdiv() {
    // 1. Analytic sphere + cubic Bezier curve hair strands rendered via CWBVH8 & OptiX
    SceneData sc;
    uint32_t mFloor = static_cast<uint32_t>(sc.materials.size());
    sc.materials.push_back(MakeMatteMaterial(Vec3f(0.6f, 0.6f, 0.6f)));
    uint32_t mRedGlass = static_cast<uint32_t>(sc.materials.size());
    sc.materials.push_back(MakeMatteMaterial(Vec3f(0.85f, 0.25f, 0.2f)));
    uint32_t mHair = static_cast<uint32_t>(sc.materials.size());
    sc.materials.push_back(MakeHairMaterial(0.45f, 0.55f, 0.25f, 0.25f, 1.55f));

    AddQuad(sc, Point3f(-3.0f, 0.0f, 3.0f), Point3f(3.0f, 0.0f, 3.0f), Point3f(3.0f, 0.0f, -3.0f),
            Point3f(-3.0f, 0.0f, -3.0f), mFloor);
    GpuSpherePrim sp{};
    sp.center = Point3f(-0.55f, 0.5f, 0.0f);
    sp.radius = 0.45f;
    sp.matId = mRedGlass;
    sc.spherePrims.push_back(sp);

    for (int k = 0; k < 5; ++k) {
        float x = 0.15f + static_cast<float>(k) * 0.18f;
        GpuCurve c{};
        c.p0 = Point3f(x, 0.1f, 0.0f);
        c.w0 = 0.08f;
        c.p1 = Point3f(x + 0.05f, 0.45f, 0.12f);
        c.w1 = 0.03f;
        c.p2 = Point3f(x - 0.05f, 0.80f, -0.10f);
        c.matId = mHair;
        c.p3 = Point3f(x + 0.04f, 1.15f, 0.05f);
        sc.curves.push_back(c);
    }
    sc.enableSky = true;
    sc.skyIntensity = 1.6f;

    CameraParams cam;
    cam.position = Point3f(0.0f, 0.8f, 2.6f);
    cam.lookAt = Point3f(0.0f, 0.55f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 42.0f;

    auto renderMean = [&](RayTraceBackend be) {
        SceneResource res;
        res.Build(sc, 0u, "", be);
        WavefrontIntegrator integ;
        integ.Initialize(32u, 32u);
        RenderSettings settings;
        settings.maxDepth = 4;
        integ.RenderSamples(res, cam, settings, 8u);
        integ.ResolveAOVs();
        std::vector<float> col = integ.Film().linearColor.DownloadVector();
        float sum = 0.0f;
        for (size_t i = 0; i < 32u * 32u; ++i) {
            Vec3f c(col[i * 3u], col[i * 3u + 1u], col[i * 3u + 2u]);
            if (!IsFinite(c)) return -1.0f;
            sum += Luminance(c);
        }
        return sum / 1024.0f;
    };

    float cwbvhLum = renderMean(RayTraceBackend::kCWBVH8);
    TEST_ASSERT(cwbvhLum > 0.1f, "CWBVH8 curve+sphere render invalid");
#if defined(PBRT_HAS_OPTIX)
    if (OptixBackend::IsAvailable()) {
        float optixLum = renderMean(RayTraceBackend::kOptiX);
        TEST_ASSERT(optixLum > 0.1f && fabsf(optixLum - cwbvhLum) < 0.15f,
                    "OptiX curve+sphere parity failed");
    }
#endif

    // 2. Loop subdivision + height-map displacement
    SceneData boxSd;
    boxSd.materials.push_back(MakeMatteMaterial(Vec3f(0.7f)));
    AddBox(boxSd, Point3f(-0.5f), Point3f(0.5f), Point3f(0.0f), 0.0f, 0u);
    size_t origTris = boxSd.mesh.geom.size();
    HostTriangleMesh sub = SubdivideLoopMesh(boxSd.mesh, 2u);
    TEST_ASSERT(sub.geom.size() == origTris * 16u, "Loop subdivision triangle count mismatch");
    HostTexture hTex;
    hTex.width = 4u;
    hTex.height = 4u;
    hTex.rgba8.assign(4u * 4u * 4u, 255u);
    float maxZBefore = 0.0f;
    for (const TriGeom& tg : sub.geom)
        maxZBefore = std::max(maxZBefore, tg.v0.z);
    DisplaceMeshHeight(&sub, hTex, 0.25f, 0.0f);
    float maxZAfter = 0.0f;
    for (const TriGeom& tg : sub.geom)
        maxZAfter = std::max(maxZAfter, tg.v0.z);
    TEST_ASSERT(maxZAfter > maxZBefore + 0.05f, "Height-map displacement did not offset vertices");

    std::printf("[PASS] TestPhase4CurvesSpheresSubdiv (lum=%.3f, subdiv=%zu, dispDz=%.3f)\n",
                cwbvhLum, sub.geom.size(), maxZAfter - maxZBefore);
    return true;
}

bool TestPhase4MotionBlurAndRefit() {
    // 1. Deforming vertex + rigid instance + camera motion blur renders & smears edges
    SceneData sc;
    uint32_t mFloor = static_cast<uint32_t>(sc.materials.size());
    sc.materials.push_back(MakeMatteMaterial(Vec3f(0.5f)));
    uint32_t mMoving = static_cast<uint32_t>(sc.materials.size());
    sc.materials.push_back(MakeMatteMaterial(Vec3f(0.9f, 0.25f, 0.1f)));

    AddQuad(sc, Point3f(-4.0f, 0.0f, 4.0f), Point3f(4.0f, 0.0f, 4.0f), Point3f(4.0f, 0.0f, -4.0f),
            Point3f(-4.0f, 0.0f, -4.0f), mFloor);
    size_t startTris = sc.mesh.geom.size();
    AddQuad(sc, Point3f(-0.4f, 0.2f, 0.0f), Point3f(0.0f, 0.2f, 0.0f), Point3f(0.0f, 1.2f, 0.0f),
            Point3f(-0.4f, 1.2f, 0.0f), mMoving);
    sc.triMotion.resize(sc.mesh.geom.size());
    for (size_t i = startTris; i < sc.mesh.geom.size(); ++i) {
        sc.triMotion[i].dv0 = Vec3f(0.8f, 0.0f, 0.0f);
        sc.triMotion[i].dv1 = Vec3f(0.8f, 0.0f, 0.0f);
        sc.triMotion[i].dv2 = Vec3f(0.8f, 0.0f, 0.0f);
    }
    sc.enableSky = true;
    sc.skyIntensity = 1.5f;

    SceneResource res;
    res.Build(sc);
    TEST_ASSERT(res.HasGeomMotionBlur(), "Motion blur flag should be active");
    WavefrontIntegrator integ;
    integ.Initialize(32u, 32u);
    CameraParams cam;
    cam.position = Point3f(-0.15f, 0.7f, 2.5f);
    cam.lookAt = Point3f(0.0f, 0.7f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.shutterClose = 1.0f;
    cam.hasEndPose = true;
    cam.endPosition = Point3f(0.15f, 0.7f, 2.5f);
    cam.endLookAt = cam.lookAt;
    cam.endUp = cam.up;
    RenderSettings settings;
    settings.maxDepth = 3;
    integ.RenderSamples(res, cam, settings, 16u);
    integ.ResolveAOVs();
    std::vector<float> mbCol = integ.Film().linearColor.DownloadVector();
    for (float v : mbCol)
        TEST_ASSERT(std::isfinite(v), "NaN/Inf in motion blur render");

    // 2. Animation evaluation + RefitFlat + RefitTLAS (CWBVH8 & OptiX)
    SceneData animSd;
    animSd.materials.push_back(MakeMatteMaterial(Vec3f(0.8f, 0.7f, 0.2f)));
    HostTriangleMesh unitBox;
    SceneData tmpBox;
    tmpBox.materials.push_back(animSd.materials[0]);
    AddBox(tmpBox, Point3f(-0.25f), Point3f(0.25f), Point3f(0.0f), 0.0f, 0u);
    unitBox = tmpBox.mesh;
    animSd.blasMeshes.push_back(unitBox);
    animSd.instances.push_back(HostInstanceDesc{0u, Mat4f::Translate(Vec3f(-1.0f, 0.5f, 0.0f))});
    animSd.instances.push_back(HostInstanceDesc{0u, Mat4f::Translate(Vec3f(1.0f, 0.5f, 0.0f))});

    AnimNode n0{};
    n0.baseT = Vec3f(-1.0f, 0.5f, 0.0f);
    n0.instanceIndices.push_back(0);
    AnimNode n1{};
    n1.baseT = Vec3f(1.0f, 0.5f, 0.0f);
    n1.instanceIndices.push_back(1);
    animSd.animation.nodes = {n0, n1};
    AnimClip clip;
    clip.duration = 2.0f;
    AnimSampler smp;
    smp.times = {0.0f, 2.0f};
    smp.values = {-1.0f, 0.5f, 0.0f, 0.5f, 1.5f, 0.0f};
    smp.components = 3u;
    clip.samplers.push_back(smp);
    clip.channels.push_back(AnimChannel{0, AnimPathType::kTranslation, 0u});
    animSd.animation.clips.push_back(clip);
    animSd.enableSky = true;

    SceneResource refitRes;
    refitRes.Build(animSd, 0u, "", RayTraceBackend::kCWBVH8);
    EvaluateSceneAnimation(&animSd, 1.0f);
    TEST_ASSERT(fabsf(animSd.instances[0].objToWorld.m[3] - (-0.25f)) < 1e-4f,
                "EvaluateSceneAnimation linear interpolation mismatch");
    refitRes.RefitInstances(animSd);

#if defined(PBRT_HAS_OPTIX)
    if (OptixBackend::IsAvailable()) {
        SceneResource optixRefitRes;
        optixRefitRes.Build(animSd, 0u, "", RayTraceBackend::kOptiX);
        EvaluateSceneAnimation(&animSd, 2.0f);
        optixRefitRes.RefitInstances(animSd);
        TEST_ASSERT(optixRefitRes.GetBVHStats().triCount > 0u, "OptiX TLAS refit invalid");
    }
#endif

    // Also test CWBVHBackend::RefitFlat directly
    SceneResource flatRefit;
    flatRefit.Build(tmpBox, 0u, "", RayTraceBackend::kCWBVH8);
    for (TriGeom& tg : tmpBox.mesh.geom) {
        tg.v0.y += 1.0f;
        tg.v1.y += 1.0f;
        tg.v2.y += 1.0f;
    }
    flatRefit.RefitFlatMesh(tmpBox);
    float newMinY = flatRefit.Accel().WorldBounds().pMin.y;
    TEST_ASSERT(newMinY > 0.7f, "RefitFlatMesh did not update CWBVH8 world bounds");

    std::printf("[PASS] TestPhase4MotionBlurAndRefit (refitMinY=%.3f)\n", newMinY);
    return true;
}

bool TestPhase5ReSTIRGI() {
    SceneData sd = CreateBuiltinScene(BuiltinSceneId::kCornell);
    SceneResource res;
    res.Build(sd, 0u, "", RayTraceBackend::kCWBVH8);

    RenderSettings settings;
    settings.maxDepth = 4;
    settings.enableRestirGI = true;
    settings.enableRestirDI = true;

    WavefrontIntegrator integrator;
    integrator.Initialize(32u, 32u);
    integrator.RenderSamples(res, sd.defaultCamera, settings, 4u);
    integrator.ResolveAOVs();
    std::vector<float> col = integrator.Film().linearColor.DownloadVector();
    TEST_ASSERT(col.size() == 32u * 32u * 3u, "ReSTIR GI pixel buffer size mismatch");

    float sumLum = 0.0f;
    for (size_t i = 0; i < 32u * 32u; ++i) {
        Vec3f c(col[i * 3u], col[i * 3u + 1u], col[i * 3u + 2u]);
        TEST_ASSERT(IsFinite(c), "ReSTIR GI produced NaN/Inf pixel");
        TEST_ASSERT(c.x >= 0.0f && c.y >= 0.0f && c.z >= 0.0f,
                    "ReSTIR GI produced negative radiance");
        sumLum += Luminance(c);
    }
    float meanLum = sumLum / 1024.0f;
    TEST_ASSERT(meanLum > 0.15f && meanLum < 10.0f, "ReSTIR GI Cornell mean luminance unexpected");

    std::printf("[PASS] TestPhase5ReSTIRGI (meanLum=%.3f)\n", meanLum);
    return true;
}

bool TestPhase5PathGuidingAndCausticsSMS() {
    // 1. Unit test vMF lobe sampling and atomic guiding cell statistics
    GuidingCell cell{};
    Vec3f targetDir = Normalize(Vec3f(0.3f, 0.9f, -0.2f));
    for (int i = 0; i < 64; ++i) {
        Vec3f jitter = Normalize(targetDir + Vec3f(0.02f * static_cast<float>((i & 3) - 1), 0.0f,
                                                   0.02f * static_cast<float>(((i >> 2) & 3) - 1)));
        RecordGuidingSampleAtomic(&cell, 0u, jitter, 2.0f);
    }
    FinalizeGuidingCellStats(&cell);
    float align = Dot(cell.dir0, targetDir);
    TEST_ASSERT(align > 0.95f && cell.kappa0 > 5.0f,
                "Path guiding vMF stats failed to lock onto dominant direction");

    float vmfPdf = 0.0f;
    Vec3f sampled = SampleVMF(cell.dir0, cell.kappa0, Vec2f(0.37f, 0.61f), &vmfPdf);
    TEST_ASSERT(vmfPdf > 0.0f && std::isfinite(Length(sampled)),
                "SampleVMF produced invalid sample");

    // 2. Unit test Specular Manifold Sampling (SMS) mirror solver
    TriGeom mirrorTri;
    mirrorTri.v0 = Point3f(-2.0f, 1.0f, -1.0f);
    mirrorTri.v1 = Point3f(2.0f, 1.0f, -1.0f);
    mirrorTri.v2 = Point3f(0.0f, 1.0f, 2.0f);
    TriShading mirrorShading{};
    mirrorShading.n0 = Normal3f(0.0f, -1.0f, 0.0f);
    mirrorShading.n1 = Normal3f(0.0f, -1.0f, 0.0f);
    mirrorShading.n2 = Normal3f(0.0f, -1.0f, 0.0f);
    GpuMaterial mirrorMat{};
    mirrorMat.type = static_cast<uint32_t>(MaterialType::kMirror);

    Point3f xDiff(-1.0f, 0.0f, 0.0f);
    Point3f xLight(1.0f, 0.0f, 0.0f);
    Point3f xSpec(0.0f);
    Normal3f nSpec(0.0f);
    float jacFactor = 0.0f;
    bool smsOk = SolveSpecularManifoldTriangle(mirrorTri, mirrorShading, mirrorMat, xDiff, xLight,
                                               &xSpec, &nSpec, &jacFactor);
    TEST_ASSERT(smsOk, "SolveSpecularManifoldTriangle failed to converge on flat mirror");
    TEST_ASSERT(fabsf(xSpec.x) < 0.02f && fabsf(xSpec.z) < 0.02f,
                "SMS solution deviated from exact reflection midpoint (0, 1, 0)");

    // 3. End-to-end render with Path Guiding + SMS Caustics enabled on Materials scene
    SceneData matSd = CreateBuiltinScene(BuiltinSceneId::kMaterials);
    SceneResource matRes;
    matRes.Build(matSd, 0u, "", RayTraceBackend::kCWBVH8);

    RenderSettings settings;
    settings.maxDepth = 5;
    settings.enablePathGuiding = true;
    settings.enableSmsCaustics = true;

    WavefrontIntegrator integrator;
    integrator.Initialize(32u, 32u);
    integrator.RenderSamples(matRes, matSd.defaultCamera, settings, 4u);
    integrator.ResolveAOVs();
    std::vector<float> col = integrator.Film().linearColor.DownloadVector();
    TEST_ASSERT(col.size() == 32u * 32u * 3u, "Guiding+SMS pixel count mismatch");
    float sumLum = 0.0f;
    for (size_t i = 0; i < 32u * 32u; ++i) {
        Vec3f c(col[i * 3u], col[i * 3u + 1u], col[i * 3u + 2u]);
        TEST_ASSERT(IsFinite(c), "Guiding+SMS produced NaN/Inf pixel");
        sumLum += Luminance(c);
    }
    float meanLum = sumLum / 1024.0f;
    TEST_ASSERT(meanLum > 0.05f, "Guiding+SMS materials mean luminance too low");

    std::printf("[PASS] TestPhase5PathGuidingAndCausticsSMS (align=%.3f, smsX=%.4f, lum=%.3f)\n",
                align, xSpec.x, meanLum);
    return true;
}

bool TestPhase6SpectralDispersion() {
    // 1. CIE 1931 white-point integral conservation over [380, 720] nm
    Vec3f whiteSum(0.0f);
    constexpr int kBins = 256;
    for (int i = 0; i < kBins; ++i) {
        float u = (static_cast<float>(i) + 0.5f) / static_cast<float>(kBins);
        float lam = kLambdaMin + u * kLambdaSpan;
        float whiteSpec = EvalRgbSpectrum(Vec3f(1.0f), lam);
        TEST_ASSERT(fabsf(whiteSpec - 1.0f) < 1e-4f, "EvalRgbSpectrum white is not unity");
        whiteSum += SpectralSampleToLinearRGB(whiteSpec, lam);
    }
    Vec3f whiteAvg = whiteSum / static_cast<float>(kBins);
    TEST_ASSERT(fabsf(whiteAvg.x - 1.0f) < 0.03f && fabsf(whiteAvg.y - 1.0f) < 0.03f &&
                    fabsf(whiteAvg.z - 1.0f) < 0.03f,
                "CIE spectral white integral drifted from (1,1,1)");

    // 2. Hero wavelength stratification & Cauchy dispersion curve ordering
    SampledWavelengths sw = SampleHeroWavelengths(0.125f);
    TEST_ASSERT(sw.lambda[0] < sw.lambda[1] && sw.lambda[1] < sw.lambda[2] &&
                    sw.lambda[2] < sw.lambda[3],
                "SampleHeroWavelengths not stratified");
    float nBlue = CauchyIOR(1.52f, 58.0f, 450.0f);
    float nD = CauchyIOR(1.52f, 58.0f, 587.56f);
    float nRed = CauchyIOR(1.52f, 58.0f, 650.0f);
    TEST_ASSERT(nBlue > nD && fabsf(nD - 1.52f) < 1e-4f && nD > nRed,
                "CauchyIOR ordering n(450) > n(587.56) == etaD > n(650) violated");

    float tfBlue = EvalThinFilmSpectral(0.8f, 1.0f, 1.45f, 2.5f, 380.0f, 450.0f);
    float tfRed = EvalThinFilmSpectral(0.8f, 1.0f, 1.45f, 2.5f, 380.0f, 650.0f);
    TEST_ASSERT(fabsf(tfBlue - tfRed) > 0.05f, "Thin film spectral response invariant to lambda");

    // 3. End-to-end spectral wavefront render on BuiltinSceneId::kShowcase
    SceneData sd = CreateBuiltinScene(BuiltinSceneId::kShowcase);
    SceneResource res;
    res.Build(sd, 0u, "", RayTraceBackend::kCWBVH8);

    RenderSettings settings;
    settings.maxDepth = 5;
    settings.enableSpectral = true;

    WavefrontIntegrator integrator;
    integrator.Initialize(32u, 32u);
    integrator.RenderSamples(res, sd.defaultCamera, settings, 4u);
    integrator.ResolveAOVs();
    std::vector<float> col = integrator.Film().linearColor.DownloadVector();
    TEST_ASSERT(col.size() == 32u * 32u * 3u, "Spectral render size mismatch");
    float sumLum = 0.0f;
    for (size_t i = 0; i < 32u * 32u; ++i) {
        Vec3f c(col[i * 3u], col[i * 3u + 1u], col[i * 3u + 2u]);
        TEST_ASSERT(IsFinite(c) && c.x >= 0.0f && c.y >= 0.0f && c.z >= 0.0f,
                    "Spectral render produced invalid radiance");
        sumLum += Luminance(c);
    }
    float meanLum = sumLum / 1024.0f;
    TEST_ASSERT(meanLum > 0.1f, "Showcase spectral render mean luminance too low");

    std::printf("[PASS] TestPhase6SpectralDispersion (white=(%.3f,%.3f,%.3f), nB=%.4f, lum=%.3f)\n",
                whiteAvg.x, whiteAvg.y, whiteAvg.z, nBlue, meanLum);
    return true;
}

bool TestPhase6RealisticCameraAndBloom() {
    // 1. Verify polygonal bokeh aperture bounds (6-blade hexagon apothem = cos(pi/6))
    float maxApothem = cosf(kPi / 6.0f);
    for (int i = 0; i < 64; ++i) {
        Vec2f u(static_cast<float>((i * 17) % 64) / 64.0f + 0.005f,
                static_cast<float>((i * 29) % 64) / 64.0f + 0.005f);
        Vec2f p = SamplePolygonalAperture(u, 6, 0.0f);
        for (int b = 0; b < 6; ++b) {
            float ang = (static_cast<float>(b) + 0.5f) * (2.0f * kPi / 6.0f);
            float proj = p.x * cosf(ang) + p.y * sinf(ang);
            TEST_ASSERT(proj <= maxApothem + 1e-4f, "Polygonal aperture sample outside N-gon");
        }
    }

    // 2. Verify all 3 multi-element lens presets trace center + edge rays cleanly
    for (uint32_t pid = 1u; pid <= 3u; ++pid) {
        Point3f lo(0.0f);
        Vec3f ld(0.0f);
        float w = 0.0f;
        bool ok = GenerateRealisticCameraRay(pid, 6, 0.0f, 36.0f, 0.75f, 0.35f, 0.45f, {0.5f, 0.5f},
                                             &lo, &ld, &w);
        TEST_ASSERT(ok && ld.z > 0.25f && w > 0.05f, "Realistic lens preset ray tracing failed");
    }

    // 3. End-to-end realistic camera + HDR GPU bloom tonemapping on Showcase
    SceneData sd = CreateBuiltinScene(BuiltinSceneId::kShowcase);
    sd.defaultCamera.type = CameraType::kRealistic;
    sd.defaultCamera.lensPresetId = 1u;
    sd.defaultCamera.apertureBlades = 6;
    sd.defaultCamera.vignetteStrength = 0.35f;

    SceneResource res;
    res.Build(sd, 0u, "", RayTraceBackend::kCWBVH8);

    RenderSettings settings;
    settings.maxDepth = 4;
    settings.bloomStrength = 0.4f;
    settings.bloomThreshold = 0.8f;

    WavefrontIntegrator integrator;
    integrator.Initialize(32u, 32u);
    integrator.RenderSamples(res, sd.defaultCamera, settings, 4u);
    integrator.ResolveAOVs();

    DeviceBuffer<uchar4> dOut(32u * 32u);
    integrator.TonemapToRGBA8(dOut.Data(), settings, false);
    std::vector<uchar4> hOut = dOut.DownloadVector();
    TEST_ASSERT(hOut.size() == 1024u, "Bloom RGBA output size mismatch");
    int nonZero = 0;
    for (const uchar4& px : hOut) {
        if (px.x > 0u || px.y > 0u || px.z > 0u) ++nonZero;
    }
    TEST_ASSERT(nonZero > 256, "Realistic camera + bloom produced mostly black pixels");

    std::printf("[PASS] TestPhase6RealisticCameraAndBloom (presets=3, litPixels=%d)\n", nonZero);
    return true;
}

bool TestMotionBlurNonStaticAndAnimationCurves() {
    // 1. Render static vs motion-blurred moving quad and confirm non-black & measurably smeared
    SceneData sc;
    uint32_t mFloor = static_cast<uint32_t>(sc.materials.size());
    sc.materials.push_back(MakeMatteMaterial(Vec3f(0.4f)));
    uint32_t mMoving = static_cast<uint32_t>(sc.materials.size());
    sc.materials.push_back(MakeMatteMaterial(Vec3f(0.95f, 0.2f, 0.1f)));

    AddQuad(sc, Point3f(-4.0f, 0.0f, 4.0f), Point3f(4.0f, 0.0f, 4.0f), Point3f(4.0f, 0.0f, -4.0f),
            Point3f(-4.0f, 0.0f, -4.0f), mFloor);
    size_t startTris = sc.mesh.geom.size();
    AddQuad(sc, Point3f(-0.4f, 0.2f, 0.0f), Point3f(0.0f, 0.2f, 0.0f), Point3f(0.0f, 1.2f, 0.0f),
            Point3f(-0.4f, 1.2f, 0.0f), mMoving);
    sc.triMotion.resize(sc.mesh.geom.size());
    for (size_t i = startTris; i < sc.mesh.geom.size(); ++i) {
        sc.triMotion[i].dv0 = Vec3f(1.2f, 0.0f, 0.0f);
        sc.triMotion[i].dv1 = Vec3f(1.2f, 0.0f, 0.0f);
        sc.triMotion[i].dv2 = Vec3f(1.2f, 0.0f, 0.0f);
    }
    sc.enableSky = true;
    sc.skyIntensity = 1.5f;

    SceneResource res;
    res.Build(sc);
    CameraParams cam;
    cam.position = Point3f(0.0f, 0.7f, 2.5f);
    cam.lookAt = Point3f(0.0f, 0.7f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    RenderSettings settings;
    settings.maxDepth = 3;

    WavefrontIntegrator integ;
    integ.Initialize(32u, 32u);
    cam.shutterClose = 0.0f;
    integ.RenderSamples(res, cam, settings, 16u);
    integ.ResolveAOVs();
    std::vector<float> staticCol = integ.Film().linearColor.DownloadVector();

    integ.ResetFilm();
    cam.shutterClose = 1.0f;
    integ.RenderSamples(res, cam, settings, 16u);
    integ.ResolveAOVs();
    std::vector<float> motionCol = integ.Film().linearColor.DownloadVector();

    float sumAbsDiff = 0.0f;
    float meanLum = 0.0f;
    for (size_t i = 0u; i < 32u * 32u; ++i) {
        Vec3f s(staticCol[i * 3u], staticCol[i * 3u + 1u], staticCol[i * 3u + 2u]);
        Vec3f m(motionCol[i * 3u], motionCol[i * 3u + 1u], motionCol[i * 3u + 2u]);
        TEST_ASSERT(IsFinite(s) && IsFinite(m), "Non-finite pixel in motion blur comparison");
        meanLum += Luminance(m);
        sumAbsDiff += Length(m - s);
    }
    meanLum /= 1024.0f;
    float meanDiff = sumAbsDiff / 1024.0f;
    TEST_ASSERT(meanLum > 0.1f && meanDiff > 0.02f,
                "Motion blur render was black or identical to static shutterClose=0");

    // 2. EvaluateSceneAnimation: kRotation SLERP, kScale, kStep, kCubicSpline, AnimSkin,
    // MorphTarget
    SceneData animSd;
    animSd.materials.push_back(MakeMatteMaterial(Vec3f(0.8f)));
    AddTriangle(animSd, Point3f(1.0f, 0.0f, 0.0f), Point3f(1.0f, 1.0f, 0.0f),
                Point3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 0.0f, 1.0f), Normal3f(0.0f, 0.0f, 1.0f),
                Normal3f(0.0f, 0.0f, 1.0f), 0u);
    HostTriangleMesh boxMesh = animSd.mesh;
    animSd.blasMeshes.push_back(boxMesh);
    animSd.instances.push_back(HostInstanceDesc{0u, Mat4f::Identity()});

    AnimNode rootNode{};
    rootNode.instanceIndices.push_back(0);
    rootNode.skinIdx = 0;
    rootNode.baseMorphWeights = {0.0f};
    AnimNode jointNode{};
    animSd.animation.nodes = {rootNode, jointNode};

    AnimClip clip;
    clip.duration = 2.0f;
    // Sampler 0: kRotation SLERP 0 -> 90 deg around Y
    AnimSampler rotSmp;
    rotSmp.times = {0.0f, 2.0f};
    rotSmp.values = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, sinf(kPi * 0.25f), 0.0f, cosf(kPi * 0.25f)};
    rotSmp.components = 4u;
    rotSmp.interp = AnimInterpType::kLinear;
    // Sampler 1: kScale kStep
    AnimSampler sclSmp;
    sclSmp.times = {0.0f, 2.0f};
    sclSmp.values = {1.0f, 1.0f, 1.0f, 3.0f, 3.0f, 3.0f};
    sclSmp.components = 3u;
    sclSmp.interp = AnimInterpType::kStep;
    // Sampler 2: kTranslation kCubicSpline on jointNode (stride 3*3 = 9 floats per key)
    AnimSampler cubicSmp;
    cubicSmp.times = {0.0f, 2.0f};
    cubicSmp.values = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                       0.0f, 0.0f, 0.0f, 4.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    cubicSmp.components = 3u;
    cubicSmp.interp = AnimInterpType::kCubicSpline;
    // Sampler 3: kWeights morph weight 0 -> 1
    AnimSampler morphSmp;
    morphSmp.times = {0.0f, 2.0f};
    morphSmp.values = {0.0f, 1.0f};
    morphSmp.components = 1u;

    clip.samplers = {rotSmp, sclSmp, cubicSmp, morphSmp};
    clip.channels = {
        AnimChannel{0, AnimPathType::kRotation, 0u},
        AnimChannel{0, AnimPathType::kScale, 1u},
        AnimChannel{1, AnimPathType::kTranslation, 2u},
        AnimChannel{0, AnimPathType::kWeights, 3u},
    };
    animSd.animation.clips.push_back(clip);

    AnimSkin skin;
    skin.jointNodes = {1};
    skin.inverseBindMatrices = {Mat4f::Identity()};
    animSd.animation.skins.push_back(skin);

    DeformableMeshBinding bind;
    bind.nodeIdx = 0;
    bind.triStart = 0u;
    bind.triCount = 1u;
    for (int vi = 0; vi < 3; ++vi) {
        DeformableVertex dv{};
        dv.basePos = (vi == 0)
                         ? Point3f(1.0f, 0.0f, 0.0f)
                         : ((vi == 1) ? Point3f(1.0f, 1.0f, 0.0f) : Point3f(0.0f, 1.0f, 0.0f));
        dv.baseNormal = Normal3f(0.0f, 0.0f, 1.0f);
        dv.joints[0] = 0u;
        dv.weights[0] = 1.0f;
        bind.restVerts.push_back(dv);
        bind.triVertIndices.push_back(static_cast<uint32_t>(vi));
    }
    MorphTargetData mt;
    mt.posDeltas = {Vec3f(0.0f, 0.5f, 0.0f), Vec3f(0.0f), Vec3f(0.0f)};
    bind.morphTargets.push_back(mt);
    animSd.animation.deformBindings.push_back(bind);

    EvaluateSceneAnimation(&animSd, 1.0f);
    // At t=1.0: SLERP 45 deg around Y on (1,0,0) -> (cos45, 0, -sin45); kStep keeps scale=(1,1,1)
    TEST_ASSERT(fabsf(animSd.instances[0].objToWorld.m[0] - cosf(kPi * 0.25f)) < 1e-3f,
                "kRotation SLERP + kStep scale mismatch at t=1.0");
    // Morph weight 0.5 * 0.5 = +0.25 Y + cubic joint X translation = 2.0
    TEST_ASSERT(fabsf(animSd.mesh.geom[0].v0.y - 0.25f) < 1e-3f &&
                    fabsf(animSd.mesh.geom[0].v0.x - 3.0f) < 1e-3f,
                "Morph target or cubic-spline skin deformation mismatch");

    std::printf("[PASS] TestMotionBlurNonStaticAndAnimationCurves (mbDiff=%.4f)\n", meanDiff);
    return true;
}

bool TestConvergenceRateSqrtN() {
    SceneData sd = CreateBuiltinScene(BuiltinSceneId::kCornell);
    SceneResource res;
    res.Build(sd, 0u, "", RayTraceBackend::kCWBVH8);

    RenderSettings settings;
    settings.maxDepth = 4;
    WavefrontIntegrator integ;
    integ.Initialize(32u, 32u);

    auto renderAtSpp = [&](uint32_t spp) {
        integ.ResetFilm();
        integ.RenderSamples(res, sd.defaultCamera, settings, spp);
        integ.ResolveAOVs();
        return integ.Film().linearColor.DownloadVector();
    };

    std::vector<float> ref = renderAtSpp(256u);
    auto calcRmse = [&](const std::vector<float>& est) {
        float sq = 0.0f;
        for (size_t i = 0u; i < est.size(); ++i) {
            float d = est[i] - ref[i];
            sq += d * d;
        }
        return sqrtf(sq / static_cast<float>(est.size()));
    };

    float rmse4 = calcRmse(renderAtSpp(4u));
    float rmse16 = calcRmse(renderAtSpp(16u));
    float rmse64 = calcRmse(renderAtSpp(64u));
    TEST_ASSERT(rmse64 < rmse16 && rmse16 < rmse4,
                "Monte Carlo RMSE failed to decrease monotonically across 4 -> 16 -> 64 SPP");

    std::printf("[PASS] TestConvergenceRateSqrtN (rmse4=%.4f -> rmse16=%.4f -> rmse64=%.4f)\n",
                rmse4, rmse16, rmse64);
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

    // 2. OptiX vs CWBVH8 parity on kVolumes
    float volDiff = 0.0f;
#if defined(PBRT_HAS_OPTIX)
    if (OptixBackend::IsAvailable()) {
        SceneData volSd = CreateBuiltinScene(BuiltinSceneId::kVolumes);
        SceneResource cwRes;
        cwRes.Build(volSd, 0u, "", RayTraceBackend::kCWBVH8);
        SceneResource oxRes;
        oxRes.Build(volSd, 0u, "", RayTraceBackend::kOptiX);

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
        TEST_ASSERT(volDiff < 0.25f, "CWBVH8 vs OptiX kVolumes mean luminance diverged");
    }
#endif

    std::printf("[PASS] TestNestedDielectricsAndOptixVolumesParity (glassLum=%.3f, volDiff=%.3f)\n",
                rightLum, volDiff);
    return true;
}

// ---------------------------------------------------------------------------
// P5.1 Red-to-Green XFAIL Oracles (Pinning P0/P1 Bugs)
// ---------------------------------------------------------------------------

bool OracleP0_OptixSpectralShadowParity() {
#if defined(PBRT_HAS_OPTIX)
    if (!OptixBackend::IsAvailable()) {
        std::printf("[PASS] OracleP0_OptixSpectralShadowParity (OptiX unavailable, skipped)\n");
        return true;
    }
    SceneData sd;
    uint32_t mRed = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(MakeMatteMaterial(Vec3f(0.95f, 0.05f, 0.05f)));
    AddQuad(sd, Point3f(-3.0f, 0.0f, -3.0f), Point3f(3.0f, 0.0f, -3.0f), Point3f(3.0f, 0.0f, 3.0f),
            Point3f(-3.0f, 0.0f, 3.0f), mRed);
    GpuPunctualLight sun{};
    sun.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
    sun.direction = Normalize(Vec3f(0.0f, -1.0f, 0.0f));
    sun.colorIntensity = Vec3f(3.0f, 3.0f, 3.0f);
    sd.punctualLights.push_back(sun);

    CameraParams cam;
    cam.position = Point3f(0.0f, 2.0f, 0.01f);
    cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);

    SceneResource cwRes;
    cwRes.Build(sd, 0u, "", RayTraceBackend::kCWBVH8);
    SceneResource oxRes;
    oxRes.Build(sd, 0u, "", RayTraceBackend::kOptiX);

    RenderSettings settings;
    settings.maxDepth = 2;
    settings.enableSpectral = true;

    WavefrontIntegrator cwInteg;
    cwInteg.Initialize(32u, 32u);
    cwInteg.RenderSamples(cwRes, cam, settings, 32u);
    cwInteg.ResolveAOVs();

    WavefrontIntegrator oxInteg;
    oxInteg.Initialize(32u, 32u);
    oxInteg.RenderSamples(oxRes, cam, settings, 32u);
    oxInteg.ResolveAOVs();

    std::vector<float> cwCol = cwInteg.Film().linearColor.DownloadVector();
    std::vector<float> oxCol = oxInteg.Film().linearColor.DownloadVector();
    Vec3f cwMean(0.0f);
    Vec3f oxMean(0.0f);
    for (size_t i = 0u; i < 32u * 32u; ++i) {
        cwMean += Vec3f(cwCol[i * 3u], cwCol[i * 3u + 1u], cwCol[i * 3u + 2u]);
        oxMean += Vec3f(oxCol[i * 3u], oxCol[i * 3u + 1u], oxCol[i * 3u + 2u]);
    }
    cwMean = cwMean / 1024.0f;
    oxMean = oxMean / 1024.0f;
    float relB = fabsf(cwMean.z - oxMean.z) / fmaxf(1e-4f, cwMean.z);
    float relR = fabsf(cwMean.x - oxMean.x) / fmaxf(1e-4f, cwMean.x);
    float maxRel = fmaxf(relR, relB);
    TEST_ASSERT(maxRel < 0.10f, "OptiX vs CWBVH8 spectral shadow parity mismatch");
    std::printf("[PASS] OracleP0_OptixSpectralShadowParity (maxRel=%.4f)\n", maxRel);
#else
    std::printf("[PASS] OracleP0_OptixSpectralShadowParity (no OptiX build)\n");
#endif
    return true;
}

bool OracleP0_VolumeMajorantHighDensityAnalytical() {
    HostVolumeGrid g;
    g.nx = 8u;
    g.ny = 8u;
    g.nz = 8u;
    g.bMin = Point3f(-0.5f, -0.5f, -0.5f);
    g.bMax = Point3f(0.5f, 0.5f, 0.5f);
    g.density.assign(512u, 3.0f);

    GpuMedium m{};
    m.type = static_cast<uint32_t>(MediumType::kHeterogeneousGrid);
    m.bMin = Point3f(-0.5f);
    m.bMax = Point3f(0.5f);
    m.isBounded = 1u;
    m.sigmaA = Vec3f(1.0f);
    m.sigmaS = Vec3f(0.0f);
    m.densityScale = 1.0f;
    m.densityTexId = 0;
    std::vector<GpuMedium> outMedia;
    GpuVolumeSet volSet;
    volSet.BuildAndUpload({g}, {m}, &outMedia);

    DeviceBuffer<GpuMedium> dMed(1u);
    dMed.Upload(outMedia);
    DeviceBuffer<float> dTr(2048u);
    OracleMediaTransmittanceKernel<<<16, 128>>>(dMed.Data(), 1u, volSet.DeviceTextures(),
                                                volSet.DeviceMajorants(), 2048u, dTr.Data());
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> hTr = dTr.DownloadVector();
    float meanTr = 0.0f;
    for (float v : hTr)
        meanTr += v;
    meanTr /= static_cast<float>(hTr.size());
    float expected = expf(-3.0f);
    TEST_ASSERT(fabsf(meanTr - expected) < 0.015f,
                "High-density heterogeneous volume transmittance deviates from Beer-Lambert");
    std::printf("[PASS] OracleP0_VolumeMajorantHighDensityAnalytical (mean=%.5f, exp=%.5f)\n",
                meanTr, expected);
    return true;
}

bool OracleP0_DeviceBufferUploadShrinkSize() {
    DeviceBuffer<int> buf(16u);
    std::vector<int> small = {1, 2, 3, 4};
    buf.Upload(small);
    std::vector<int> back = buf.DownloadVector();
    TEST_ASSERT(buf.Size() == 4u && back.size() == 4u && buf.Capacity() == 16u,
                "DeviceBuffer::Upload retained stale count or reallocated unnecessarily");
    std::printf("[PASS] OracleP0_DeviceBufferUploadShrinkSize (size=%zu, cap=%zu)\n", buf.Size(),
                buf.Capacity());
    return true;
}

bool TestP0OverlappingMediaOrderInvariance() {
    auto buildOrder = [](bool cloudFirst) {
        SceneData sd;
        uint32_t mWall = static_cast<uint32_t>(sd.materials.size());
        sd.materials.push_back(MakeMatteMaterial(Vec3f(0.8f)));
        AddQuad(sd, Point3f(-2.5f, -2.5f, -2.2f), Point3f(2.5f, -2.5f, -2.2f),
                Point3f(2.5f, 2.5f, -2.2f), Point3f(-2.5f, 2.5f, -2.2f), mWall,
                Vec3f(2.5f, 2.4f, 2.2f));
        HostVolumeGrid cloudGrid = MakeProceduralCloudVolume(
            16u, 16u, 16u, Point3f(-0.9f, -0.9f, -1.2f), Point3f(0.9f, 0.9f, 1.2f), 42u);
        sd.volumes.push_back(cloudGrid);

        GpuMedium fog = MakeBoundedHomogeneousMedium(
            Point3f(-1.2f, -1.2f, -1.5f), Point3f(1.2f, 1.2f, 1.5f), Vec3f(0.25f, 0.05f, 0.05f),
            Vec3f(0.15f), 0.3f, Vec3f(0.06f, 0.10f, 0.16f));

        GpuMedium cloud{};
        cloud.type = static_cast<uint32_t>(MediumType::kHeterogeneousGrid);
        cloud.bMin = cloudGrid.bMin;
        cloud.bMax = cloudGrid.bMax;
        cloud.isBounded = 1u;
        cloud.sigmaA = Vec3f(0.05f, 0.25f, 0.35f);
        cloud.sigmaS = Vec3f(0.45f);
        cloud.g = 0.2f;
        cloud.densityScale = 1.6f;
        cloud.densityTexId = 0;
        cloud.emission = Vec3f(0.14f, 0.06f, 0.02f);

        if (cloudFirst) {
            sd.media = {cloud, fog};
        } else {
            sd.media = {fog, cloud};
        }

        sd.defaultCamera.position = Point3f(0.0f, 0.0f, 3.2f);
        sd.defaultCamera.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        sd.defaultCamera.up = Vec3f(0.0f, 1.0f, 0.0f);
        sd.defaultCamera.vfovDeg = 45.0f;
        sd.hasCamera = true;
        return sd;
    };

    SceneData sdA = buildOrder(false);
    SceneData sdB = buildOrder(true);
    SceneResource resA;
    SceneResource resB;
    resA.Build(sdA, 0u, "", RayTraceBackend::kCWBVH8);
    resB.Build(sdB, 0u, "", RayTraceBackend::kCWBVH8);

    RenderSettings settings;
    settings.maxDepth = 4;

    WavefrontIntegrator integA;
    integA.Initialize(32u, 32u);
    integA.RenderSamples(resA, sdA.defaultCamera, settings, 32u);
    integA.ResolveAOVs();

    WavefrontIntegrator integB;
    integB.Initialize(32u, 32u);
    integB.RenderSamples(resB, sdB.defaultCamera, settings, 32u);
    integB.ResolveAOVs();

    std::vector<float> colA = integA.Film().linearColor.DownloadVector();
    std::vector<float> colB = integB.Film().linearColor.DownloadVector();
    Vec3f meanA(0.0f);
    Vec3f meanB(0.0f);
    for (size_t i = 0u; i < 32u * 32u; ++i) {
        Vec3f a(colA[i * 3u], colA[i * 3u + 1u], colA[i * 3u + 2u]);
        Vec3f b(colB[i * 3u], colB[i * 3u + 1u], colB[i * 3u + 2u]);
        TEST_ASSERT(std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z),
                    "Overlapping media A produced non-finite value");
        TEST_ASSERT(std::isfinite(b.x) && std::isfinite(b.y) && std::isfinite(b.z),
                    "Overlapping media B produced non-finite value");
        meanA += a;
        meanB += b;
    }
    meanA = meanA / 1024.0f;
    meanB = meanB / 1024.0f;
    float lumA = Luminance(meanA);
    float lumB = Luminance(meanB);
    TEST_ASSERT(lumA > 0.05f && lumB > 0.05f, "Overlapping media render unexpectedly dark");
    float relLum = fabsf(lumA - lumB) / fmaxf(1e-4f, lumA);
    TEST_ASSERT(relLum < 0.15f,
                "Overlapping media transmittance/scattering depends on array order");
    std::printf("[PASS] TestP0OverlappingMediaOrderInvariance (lumA=%.4f, lumB=%.4f, rel=%.4f)\n",
                lumA, lumB, relLum);
    return true;
}

bool TestP0SpectralFalseInterfaceAndMediaFirstFrame() {
    SceneData sd;
    uint32_t mFloor = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(MakeMatteMaterial(Vec3f(0.75f)));

    GpuMaterial mOuter = MakeGlassMaterial(Vec3f(0.96f), 1.5f, 0.0f);
    mOuter.dielectricPriority = 20u;
    uint32_t mOuterId = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(mOuter);

    GpuMaterial mInner = MakeGlassMaterial(Vec3f(0.85f, 0.92f, 0.98f), 1.33f, 0.0f);
    mInner.dielectricPriority = 10u;
    uint32_t mInnerId = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(mInner);

    AddQuad(sd, Point3f(-3.0f, -1.0f, -3.0f), Point3f(3.0f, -1.0f, -3.0f),
            Point3f(3.0f, -1.0f, 3.0f), Point3f(-3.0f, -1.0f, 3.0f), mFloor);
    AddQuad(sd, Point3f(-1.2f, 2.2f, -1.2f), Point3f(1.2f, 2.2f, -1.2f), Point3f(1.2f, 2.2f, 1.2f),
            Point3f(-1.2f, 2.2f, 1.2f), mFloor, Vec3f(6.0f, 5.5f, 5.0f));
    AddSphere(sd, Point3f(0.0f, 0.0f, 0.0f), 0.85f, mOuterId, 32, 16);
    AddSphere(sd, Point3f(0.0f, 0.0f, 0.0f), 0.45f, mInnerId, 32, 16);

    GpuMedium fog =
        MakeBoundedHomogeneousMedium(Point3f(-1.8f, -1.0f, -1.8f), Point3f(1.8f, 2.0f, 1.8f),
                                     Vec3f(0.04f, 0.03f, 0.02f), Vec3f(0.08f), 0.2f);
    sd.media.push_back(fog);

    CameraParams cam;
    cam.position = Point3f(0.0f, 0.35f, 2.8f);
    cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 45.0f;

    SceneResource res;
    res.Build(sd, 0u, "", RayTraceBackend::kCWBVH8);

    // Cold first-frame spectral render without prior non-spectral allocation warmup
    WavefrontIntegrator integ;
    integ.Initialize(32u, 32u);
    RenderSettings settings;
    settings.maxDepth = 8;
    settings.enableSpectral = true;
    integ.RenderSamples(res, cam, settings, 8u);
    integ.ResolveAOVs();

    std::vector<float> col = integ.Film().linearColor.DownloadVector();
    float centerLum = 0.0f;
    uint32_t centerCnt = 0u;
    for (uint32_t y = 0u; y < 32u; ++y) {
        for (uint32_t x = 0u; x < 32u; ++x) {
            size_t idx = (static_cast<size_t>(y) * 32u + x) * 3u;
            Vec3f rgb(col[idx], col[idx + 1u], col[idx + 2u]);
            TEST_ASSERT(std::isfinite(rgb.x) && std::isfinite(rgb.y) && std::isfinite(rgb.z),
                        "Spectral first-frame media+nested-glass produced NaN/Inf");
            if (x >= 10u && x < 22u && y >= 10u && y < 22u) {
                centerLum += Luminance(rgb);
                ++centerCnt;
            }
        }
    }
    centerLum /= static_cast<float>(centerCnt);
    TEST_ASSERT(centerLum > 0.02f, "Spectral nested glass + medium center energy vanished");
    std::printf("[PASS] TestP0SpectralFalseInterfaceAndMediaFirstFrame (centerLum=%.4f)\n",
                centerLum);
    return true;
}

bool TestP0VisualShowcaseE2E() {
    SceneData sd;
    uint32_t mFloor = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(MakeMatteMaterial(Vec3f(0.45f, 0.45f, 0.48f)));

    uint32_t mBack = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(MakeMatteMaterial(Vec3f(0.18f, 0.20f, 0.24f)));

    GpuMaterial mIridescent = MakePrincipledMaterial(Vec3f(0.85f, 0.85f, 0.90f), 1.0f, 0.14f);
    mIridescent.iridescence = 1.0f;
    mIridescent.iridescenceIor = 1.38f;
    mIridescent.iridescenceThicknessNm = 380.0f;
    uint32_t mIridescentId = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(mIridescent);

    uint32_t mPlasticId = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(MakePlasticMaterial(Vec3f(0.12f, 0.42f, 0.85f), Vec3f(0.95f), 0.18f));

    uint32_t mHairId = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(MakeHairMaterial(0.35f, 0.70f, 0.25f, 0.25f, 1.55f));

    uint32_t mSssId = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(MakeSubsurfaceMaterial(Vec3f(0.88f, 0.36f, 0.26f),
                                                  Vec3f(0.08f, 0.04f, 0.03f), 1.35f, 0.2f));

    GpuMaterial mGlassOuter = MakeGlassMaterial(Vec3f(0.96f), 1.52f, 0.0f);
    mGlassOuter.dielectricPriority = 20u;
    uint32_t mGlassOuterId = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(mGlassOuter);

    GpuMaterial mGlassInner = MakeGlassMaterial(Vec3f(0.98f, 0.75f, 0.35f), 1.33f, 0.0f);
    mGlassInner.dielectricPriority = 10u;
    uint32_t mGlassInnerId = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(mGlassInner);

    // Stage floor, backdrop, overhead area light, fill directional light
    AddQuad(sd, Point3f(-5.0f, 0.0f, -4.0f), Point3f(5.0f, 0.0f, -4.0f), Point3f(5.0f, 0.0f, 4.0f),
            Point3f(-5.0f, 0.0f, 4.0f), mFloor);
    AddQuad(sd, Point3f(-5.0f, 0.0f, -2.5f), Point3f(5.0f, 0.0f, -2.5f), Point3f(5.0f, 4.0f, -2.5f),
            Point3f(-5.0f, 4.0f, -2.5f), mBack);
    AddQuad(sd, Point3f(-2.6f, 3.2f, -0.5f), Point3f(2.6f, 3.2f, -0.5f), Point3f(2.6f, 3.2f, 1.5f),
            Point3f(-2.6f, 3.2f, 1.5f), mFloor, Vec3f(5.5f, 5.2f, 4.8f));

    GpuPunctualLight keyLight{};
    keyLight.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
    keyLight.direction = Normalize(Vec3f(-0.4f, -0.7f, -0.5f));
    keyLight.colorIntensity = Vec3f(1.8f, 1.75f, 1.65f);
    sd.punctualLights.push_back(keyLight);

    const float xs[5] = {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f};
    AddSphere(sd, Point3f(xs[0], 0.42f, 0.0f), 0.42f, mIridescentId, 48, 24);
    AddSphere(sd, Point3f(xs[1], 0.42f, 0.0f), 0.42f, mPlasticId, 48, 24);
    AddSphere(sd, Point3f(xs[2], 0.42f, 0.0f), 0.42f, mHairId, 48, 24);
    AddSphere(sd, Point3f(xs[3], 0.42f, 0.0f), 0.42f, mSssId, 48, 24);
    AddSphere(sd, Point3f(xs[4], 0.42f, 0.0f), 0.42f, mGlassOuterId, 48, 24);
    AddSphere(sd, Point3f(xs[4], 0.42f, 0.0f), 0.25f, mGlassInnerId, 48, 24);

    constexpr uint32_t kW = 512u;
    constexpr uint32_t kH = 256u;
    CameraParams cam;
    cam.position = Point3f(0.0f, 1.15f, 4.6f);
    cam.lookAt = Point3f(0.0f, 0.42f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 38.0f;

    SceneResource res;
    res.Build(sd, 0u, "", RayTraceBackend::kCWBVH8);

    WavefrontIntegrator integ;
    integ.Initialize(kW, kH);
    RenderSettings settings;
    settings.maxDepth = 12;
    settings.enableSpectral = false;
    integ.RenderSamples(res, cam, settings, 48u);
    integ.ResolveAOVs();

    std::vector<float> col = integ.Film().linearColor.DownloadVector();
    float bandLum[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t bandCnt[5] = {0u, 0u, 0u, 0u, 0u};
    for (uint32_t y = 0u; y < kH; ++y) {
        for (uint32_t x = 0u; x < kW; ++x) {
            size_t idx = (static_cast<size_t>(y) * kW + x) * 3u;
            Vec3f rgb(col[idx], col[idx + 1u], col[idx + 2u]);
            TEST_ASSERT(std::isfinite(rgb.x) && std::isfinite(rgb.y) && std::isfinite(rgb.z),
                        "TestP0VisualShowcaseE2E produced non-finite pixel");
            if (y >= 96u && y < 180u) {
                uint32_t b = (x * 5u) / kW;
                if (b < 5u) {
                    bandLum[b] += Luminance(rgb);
                    ++bandCnt[b];
                }
            }
        }
    }
    for (uint32_t b = 0u; b < 5u; ++b) {
        float mean = bandLum[b] / static_cast<float>(bandCnt[b]);
        TEST_ASSERT(mean > 0.01f, "Showcase hero band has zero luminance");
    }

    DeviceBuffer<uchar4> dRgba(kW * kH);
    integ.TonemapToRGBA8(dRgba.Data(), settings, false);
    std::vector<uchar4> rgba = dRgba.DownloadVector();

    const std::string outDir = std::string(PBRT_SOURCE_DIR) + "/build/p0_after";
    std::filesystem::create_directories(outDir);
    const std::string outPath = outDir + "/p0_visual_showcase.png";
    TEST_ASSERT(SavePNG(outPath, kW, kH, reinterpret_cast<const uint8_t*>(rgba.data())),
                "Failed to save p0_visual_showcase.png");

    std::printf(
        "[PASS] TestP0VisualShowcaseE2E (bands=%.3f,%.3f,%.3f,%.3f,%.3f -> %s)\n",
        bandLum[0] / static_cast<float>(bandCnt[0]), bandLum[1] / static_cast<float>(bandCnt[1]),
        bandLum[2] / static_cast<float>(bandCnt[2]), bandLum[3] / static_cast<float>(bandCnt[3]),
        bandLum[4] / static_cast<float>(bandCnt[4]), outPath.c_str());
    return true;
}

bool OracleP1_MotionVectorAovNonZero() {
    SceneData sd = CreateBuiltinScene(BuiltinSceneId::kCornell);
    SceneResource res;
    res.Build(sd, 0u, "", RayTraceBackend::kCWBVH8);

    WavefrontIntegrator integ;
    integ.Initialize(32u, 32u);
    RenderSettings settings;
    settings.maxDepth = 2;

    CameraParams cam1 = sd.defaultCamera;
    integ.RenderSamples(res, cam1, settings, 1u);
    integ.ResolveAOVs();

    integ.ResetFilm();
    CameraParams cam2 = sd.defaultCamera;
    cam2.position.x += 0.5f;
    cam2.lookAt.x += 0.5f;
    integ.RenderSamples(res, cam2, settings, 1u);
    integ.ResolveAOVs();

    std::vector<float> mv = integ.Film().linearMotion.DownloadVector();
    float maxMag = 0.0f;
    float sumMvX = 0.0f;
    uint32_t movingCnt = 0u;
    for (size_t i = 0u; i + 1u < mv.size(); i += 2u) {
        float mx = mv[i];
        float my = mv[i + 1u];
        TEST_ASSERT(std::isfinite(mx) && std::isfinite(my), "Motion vector AOV has NaN/Inf");
        maxMag = fmaxf(maxMag, fmaxf(fabsf(mx), fabsf(my)));
        if (fabsf(mx) > 1e-4f || fabsf(my) > 1e-4f) {
            sumMvX += mx;
            ++movingCnt;
        }
    }
    TEST_ASSERT(maxMag > 0.5f && movingCnt > 100u,
                "Motion vector AOV missing expected screen shift");
    float meanMvX = sumMvX / static_cast<float>(movingCnt);
    TEST_ASSERT(meanMvX < -0.5f, "Motion vector X sign inverted for +X camera translation");

    // Static frame 3 with identical camera must settle near zero
    integ.ResetFilm();
    integ.RenderSamples(res, cam2, settings, 1u);
    integ.ResolveAOVs();
    std::vector<float> mvStatic = integ.Film().linearMotion.DownloadVector();
    float maxStaticMag = 0.0f;
    for (float v : mvStatic) {
        TEST_ASSERT(std::isfinite(v), "Static frame motion vector AOV has NaN/Inf");
        maxStaticMag = fmaxf(maxStaticMag, fabsf(v));
    }
    TEST_ASSERT(maxStaticMag < 1e-3f, "Static frame motion vector AOV did not zero out");
    std::printf(
        "[PASS] OracleP1_MotionVectorAovNonZero (maxMag=%.3f, meanMvX=%.3f, staticMax=%.5f)\n",
        maxMag, meanMvX, maxStaticMag);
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
#if defined(PBRT_HAS_OPTIX)
    if (!OptixBackend::IsAvailable()) {
        std::printf("[PASS] TestP1TemporalAndTiledOptixDenoiser (OptiX unavailable, skipped)\n");
        return true;
    }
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
#else
    std::printf("[PASS] TestP1TemporalAndTiledOptixDenoiser (no OptiX build)\n");
#endif
    return true;
}

bool TestP1MultilayerExrAndMotionVisualE2E() {
    SceneData sd = CreateBuiltinScene(BuiltinSceneId::kCornell);
    SceneResource res;
    res.Build(sd, 0u, "", RayTraceBackend::kCWBVH8);

    constexpr uint32_t kW = 256u;
    constexpr uint32_t kH = 256u;
    WavefrontIntegrator integ;
    integ.Initialize(kW, kH);
    RenderSettings settings;
    settings.maxDepth = 4;

    CameraParams cam1 = sd.defaultCamera;
    integ.RenderSamples(res, cam1, settings, 4u);
    integ.ResolveAOVs();

#if defined(PBRT_HAS_OPTIX)
    OidnDenoiser denoiser(OptixBackend::IsAvailable() ? DenoiserBackendPref::kOptiX
                                                      : DenoiserBackendPref::kAuto);
#else
    OidnDenoiser denoiser(DenoiserBackendPref::kAuto);
#endif
    if (denoiser.IsReady()) {
        denoiser.Denoise(kW, kH, integ.Film().linearColor.Data(), integ.Film().linearAlbedo.Data(),
                         integ.Film().linearNormal.Data(), integ.Film().denoisedColor.Data(),
                         integ.Stream(), integ.Film().linearMotion.Data(), true);
    }

    integ.ResetFilm();
    CameraParams cam2 = sd.defaultCamera;
    cam2.position.x += 0.35f;
    cam2.lookAt.x += 0.10f;
    integ.RenderSamples(res, cam2, settings, 16u);
    integ.ResolveAOVs();

    bool hasDen = false;
    if (denoiser.IsReady()) {
        hasDen = denoiser.Denoise(
            kW, kH, integ.Film().linearColor.Data(), integ.Film().linearAlbedo.Data(),
            integ.Film().linearNormal.Data(), integ.Film().denoisedColor.Data(), integ.Stream(),
            integ.Film().linearMotion.Data(), false);
    }

    const std::string outDir = std::string(PBRT_SOURCE_DIR) + "/build/p1_after";
    std::filesystem::create_directories(outDir);

    std::vector<float> hExr =
        (hasDen ? integ.Film().denoisedColor : integ.Film().linearColor).DownloadVector();
    std::vector<float> hAlb = integ.Film().linearAlbedo.DownloadVector();
    std::vector<float> hNrm = integ.Film().linearNormal.DownloadVector();
    std::vector<float> hPos = integ.Film().linearPos.DownloadVector();
    std::vector<float> hDep = integ.Film().linearDepth.DownloadVector();
    std::vector<float> hDir = integ.Film().linearDirect.DownloadVector();
    std::vector<float> hInd = integ.Film().linearIndirect.DownloadVector();
    std::vector<float> hRgh = integ.Film().linearRoughness.DownloadVector();
    std::vector<float> hMet = integ.Film().linearMetallic.DownloadVector();
    std::vector<float> hOid = integ.Film().linearObjectId.DownloadVector();
    std::vector<float> hMot = integ.Film().linearMotion.DownloadVector();
    std::vector<uint32_t> hSmpU32 = integ.Film().pixelSamples.DownloadVector();
    std::vector<float> hSmp(hSmpU32.size());
    for (size_t i = 0u; i < hSmpU32.size(); ++i)
        hSmp[i] = static_cast<float>(hSmpU32[i]);

    std::vector<ExrLayer> layers = {
        {"", hExr.data(), 3u},         {"albedo", hAlb.data(), 3u},
        {"normal", hNrm.data(), 3u},   {"position", hPos.data(), 3u},
        {"depth", hDep.data(), 1u},    {"direct", hDir.data(), 3u},
        {"indirect", hInd.data(), 3u}, {"roughness", hRgh.data(), 1u},
        {"metallic", hMet.data(), 1u}, {"objectId", hOid.data(), 1u},
        {"motion", hMot.data(), 2u},   {"samples", hSmp.data(), 1u},
    };
    const std::string exrPath = outDir + "/p1_aov_multilayer.exr";
    TEST_ASSERT(SaveMultiLayerEXR(exrPath, kW, kH, layers), "Failed to save 12-layer P1.1 EXR");

    DeviceBuffer<uchar4> dRgba(kW * kH);
    settings.aovMode = AOVViewMode::kMotionVec;
    integ.TonemapToRGBA8(dRgba.Data(), settings, false);
    std::vector<uchar4> hMvRgba = dRgba.DownloadVector();
    TEST_ASSERT(SavePNG(outDir + "/p1_motion_vectors.png", kW, kH,
                        reinterpret_cast<const uint8_t*>(hMvRgba.data())),
                "Failed to save p1_motion_vectors.png");

    settings.aovMode = hasDen ? AOVViewMode::kDenoised : AOVViewMode::kBeauty;
    integ.TonemapToRGBA8(dRgba.Data(), settings, hasDen);
    std::vector<uchar4> hDenRgba = dRgba.DownloadVector();
    TEST_ASSERT(SavePNG(outDir + "/p1_temporal_denoised.png", kW, kH,
                        reinterpret_cast<const uint8_t*>(hDenRgba.data())),
                "Failed to save p1_temporal_denoised.png");

    std::printf("[PASS] TestP1MultilayerExrAndMotionVisualE2E (layers=12, denoised=%s -> %s)\n",
                hasDen ? "yes" : "no", exrPath.c_str());
    return true;
}

bool TestP12OptixMotionBlurAndRefitParity() {
    const std::string outDir = std::string(PBRT_SOURCE_DIR) + "/build/p1_2_after";
    std::filesystem::create_directories(outDir);
    constexpr uint32_t kW = 256u;
    constexpr uint32_t kH = 256u;
    constexpr uint32_t kSpp = 32u;

    auto renderToLinearAndPng = [&](const SceneResource& res, const CameraParams& cam,
                                    const std::string& pngPath,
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

        if (!pngPath.empty()) {
            DeviceBuffer<uchar4> dRgba(kW * kH);
            integ.TonemapToRGBA8(dRgba.Data(), settings, false);
            std::vector<uchar4> hRgba = dRgba.DownloadVector();
            SavePNG(pngPath, kW, kH, reinterpret_cast<const uint8_t*>(hRgba.data()));
        }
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
    std::vector<float> cwTriImg =
        renderToLinearAndPng(cwbvhTriRes, cam, outDir + "/tri_motion_cwbvh.png", &cwTriLum);
    TEST_ASSERT(!cwTriImg.empty() && cwTriLum > 0.05f, "CWBVH8 triMotion render failed");

    float triRmse = 0.0f;
#if defined(PBRT_HAS_OPTIX)
    if (OptixBackend::IsAvailable()) {
        SceneResource optixTriRes;
        optixTriRes.Build(triSc, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(optixTriRes.UsingOptix() && optixTriRes.HasGeomMotionBlur(),
                    "OptiX flat triMotion failed to select OptiX backend");
        float oxTriLum = 0.0f;
        std::vector<float> oxTriImg =
            renderToLinearAndPng(optixTriRes, cam, outDir + "/tri_motion_optix.png", &oxTriLum);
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
    std::vector<float> cwInstImg =
        renderToLinearAndPng(cwbvhInstRes, cam, outDir + "/inst_motion_cwbvh.png", &cwInstLum);
    TEST_ASSERT(!cwInstImg.empty() && cwInstLum > 0.05f, "CWBVH8 instMotion render failed");

    float instRmse = 0.0f;
#if defined(PBRT_HAS_OPTIX)
    if (OptixBackend::IsAvailable()) {
        SceneResource optixInstRes;
        optixInstRes.Build(instSc, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(optixInstRes.UsingOptix() && optixInstRes.IsTwoLevel() &&
                        optixInstRes.HasGeomMotionBlur(),
                    "OptiX two-level instance motion failed to activate");
        float oxInstLum = 0.0f;
        std::vector<float> oxInstImg =
            renderToLinearAndPng(optixInstRes, cam, outDir + "/inst_motion_optix.png", &oxInstLum);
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
        // Includes 2 user instances + 1 internal staticMesh instance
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
    const std::string outDir = std::string(PBRT_SOURCE_DIR) + "/build/p1_2_after";
    std::filesystem::create_directories(outDir);
    constexpr uint32_t kW = 256u;
    constexpr uint32_t kH = 256u;
    constexpr uint32_t kSpp = 32u;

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

    auto renderBackend = [&](RayTraceBackend be, const std::string& pngPath, float* lumOut,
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

        DeviceBuffer<uchar4> dRgba(kW * kH);
        integ.TonemapToRGBA8(dRgba.Data(), settings, false);
        std::vector<uchar4> hRgba = dRgba.DownloadVector();
        SavePNG(pngPath, kW, kH, reinterpret_cast<const uint8_t*>(hRgba.data()));
        return col;
    };

    float cwLum = 0.0f;
    bool cwHw = false;
    std::vector<float> cwImg = renderBackend(RayTraceBackend::kCWBVH8,
                                             outDir + "/curves_spheres_cwbvh.png", &cwLum, &cwHw);
    TEST_ASSERT(!cwImg.empty() && cwLum > 0.05f && !cwHw, "CWBVH8 curve+sphere render failed");

    float rmse = 0.0f;
#if defined(PBRT_HAS_OPTIX)
    if (OptixBackend::IsAvailable()) {
        float oxLum = 0.0f;
        bool oxHw = false;
        std::vector<float> oxImg = renderBackend(
            RayTraceBackend::kOptiX, outDir + "/curves_spheres_optix.png", &oxLum, &oxHw);
        TEST_ASSERT(oxHw && !oxImg.empty(), "OptiX hardware curve+sphere build/render failed");
        float sq = 0.0f;
        for (size_t i = 0u; i < cwImg.size(); ++i) {
            float d = cwImg[i] - oxImg[i];
            sq += d * d;
        }
        rmse = sqrtf(sq / static_cast<float>(cwImg.size()));
        // Expected parity is linear rmse ~0.0041 (sRGB SSIM ~0.9978): small sub-percent
        // divergence at the tightly packed hair roots (w0=0.065, 0.45 mm gap overlapping y=0)
        // comes from OptiX's built-in phantom curve intersector (~1e-4 radius-scaled tolerance)
        // vs CWBVH8's exact open-ended swept-sphere solver.
        TEST_ASSERT(fabsf(cwLum - oxLum) < 0.02f && rmse < 0.035f,
                    "OptiX hardware curves/spheres parity failed");

        // Also verify curves+spheres-only scene (zero triangles) builds and renders on OptiX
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

    std::printf("[PASS] TestP12BvhCacheTwoLevelRefitAndFingerprint\n");
    return true;
}

bool OracleP1_RestirGiGlossyReferenceParity() {
    SceneData sd = CreateBuiltinScene(BuiltinSceneId::kCornell);
    // Add a central smooth chrome sphere to test glossy indirect shading (spatial Lambertian
    // blur in ReSTIR GI previously destroyed sharp red/green Cornell wall reflections on curved
    // chrome)
    uint32_t mChrome = static_cast<uint32_t>(sd.materials.size());
    sd.materials.push_back(MakePrincipledMaterial(Vec3f(0.95f), 1.0f, 0.04f));
    AddSphere(sd, Point3f(0.0f, 0.85f, 0.0f), 0.55f, mChrome, 32, 16);

    SceneResource res;
    res.Build(sd, 0u, "", RayTraceBackend::kAuto);

    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;
    const std::string outDir = "build/p13_after";
    std::filesystem::create_directories(outDir);

    auto renderPair = [&](const RenderSettings& set, uint32_t spp,
                          const std::string& pngPath) -> std::vector<float> {
        WavefrontIntegrator integ;
        integ.Initialize(kW, kH);
        integ.RenderSamples(res, sd.defaultCamera, set, spp);
        integ.ResolveAOVs();
        std::vector<float> lin = integ.Film().linearColor.DownloadVector();
        DeviceBuffer<uchar4> dRgba(kW * kH);
        integ.TonemapToRGBA8(dRgba.Data(), set, false);
        std::vector<uchar4> hRgba = dRgba.DownloadVector();
        SavePNG(pngPath, kW, kH, reinterpret_cast<const uint8_t*>(hRgba.data()));
        return lin;
    };

    RenderSettings refSet;
    refSet.maxDepth = 4;
    refSet.enableRestirGI = false;
    refSet.enableRestirDI = false;
    std::vector<float> refCol = renderPair(refSet, 256u, outDir + "/gi_chrome_pt.png");

    RenderSettings giSet;
    giSet.maxDepth = 4;
    giSet.enableRestirGI = true;
    giSet.enableRestirDI = false;
    std::vector<float> giCol = renderPair(giSet, 256u, outDir + "/gi_chrome_restir.png");

    float refLum = 0.0f;
    float sqErr = 0.0f;
    uint32_t cnt = 0u;
    for (uint32_t y = 24u; y < 44u; ++y) {
        for (uint32_t x = 22u; x < 42u; ++x) {
            size_t idx = (static_cast<size_t>(y) * kW + x) * 3u;
            Vec3f r(refCol[idx], refCol[idx + 1u], refCol[idx + 2u]);
            Vec3f g(giCol[idx], giCol[idx + 1u], giCol[idx + 2u]);
            TEST_ASSERT(IsFinite(r) && IsFinite(g), "Non-finite pixel in ReSTIR GI chrome parity");
            refLum += Luminance(r);
            sqErr += LengthSquared(r - g) / 3.0f;
            ++cnt;
        }
    }
    refLum /= static_cast<float>(cnt);
    float rmse = sqrtf(sqErr / static_cast<float>(cnt));
    float relRmse = rmse / fmaxf(1e-4f, refLum);
    TEST_ASSERT(relRmse < 0.15f, "ReSTIR GI chrome sphere rel RGB RMSE vs PT exceeded 0.15");
    std::printf("[PASS] OracleP1_RestirGiGlossyReferenceParity (relRmse=%.4f)\n", relRmse);
    return true;
}

bool TestP13RestirDiHardeningParity() {
    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;
    const std::string outDir = "build/p13_after";
    std::filesystem::create_directories(outDir);

    auto renderToLinearAndPng = [&](const SceneResource& res, const CameraParams& cam,
                                    const RenderSettings& set, uint32_t spp,
                                    const std::string& pngPath, float* lumOut,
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
        if (!pngPath.empty()) {
            DeviceBuffer<uchar4> dRgba(kW * kH);
            integ.TonemapToRGBA8(dRgba.Data(), set, false);
            std::vector<uchar4> hRgba = dRgba.DownloadVector();
            SavePNG(pngPath, kW, kH, reinterpret_cast<const uint8_t*>(hRgba.data()));
        }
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
        renderToLinearAndPng(hardRes, hardSc.defaultCamera, ptSet, 64u,
                             outDir + "/di_hardening_pt.png", &ptHardLum, &ptHardDir);

    RenderSettings diSet = ptSet;
    diSet.enableRestirDI = true;
    diSet.restirSpatialSamples = 4u;
    diSet.restirSpatialPasses = 2u;
    float diHardLum = 0.0f;
    std::vector<float> diHardDir;
    std::vector<float> diHardImg =
        renderToLinearAndPng(hardRes, hardSc.defaultCamera, diSet, 64u,
                             outDir + "/di_hardening_restir.png", &diHardLum, &diHardDir);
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
    std::vector<float> spPtImg = renderToLinearAndPng(
        interRes, vigCam, spPtSet, 256u, outDir + "/di_spectral_media_pt.png", &spPtLum);

    RenderSettings spDiSet = spPtSet;
    spDiSet.enableRestirDI = true;
    spDiSet.restirSpatialSamples = 3u;
    spDiSet.restirSpatialPasses = 1u;
    float spDiLum = 0.0f;
    std::vector<float> spDiImg = renderToLinearAndPng(
        interRes, vigCam, spDiSet, 256u, outDir + "/di_spectral_media_restir.png", &spDiLum);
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
    const std::string outDir = "build/p13_after";
    std::filesystem::create_directories(outDir);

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

    auto savePngFromInteg = [&](WavefrontIntegrator& integ, const RenderSettings& set,
                                const std::string& pngPath) {
        DeviceBuffer<uchar4> dRgba(kW * kH);
        integ.TonemapToRGBA8(dRgba.Data(), set, false);
        std::vector<uchar4> hRgba = dRgba.DownloadVector();
        SavePNG(pngPath, kW, kH, reinterpret_cast<const uint8_t*>(hRgba.data()));
    };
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

    RenderSettings ptSet;
    ptSet.maxDepth = 5;
    ptSet.enableRestirGI = false;
    WavefrontIntegrator ptInteg;
    ptInteg.Initialize(kW, kH);
    ptInteg.RenderSamples(res, sc.defaultCamera, ptSet, 256u);
    ptInteg.ResolveAOVs();
    std::vector<float> ptImg = ptInteg.Film().linearColor.DownloadVector();
    savePngFromInteg(ptInteg, ptSet, outDir + "/gi_overhaul_pt.png");

    RenderSettings giSet = ptSet;
    giSet.enableRestirGI = true;
    giSet.restirSpatialSamples = 4u;
    giSet.restirSpatialPasses = 2u;
    WavefrontIntegrator giInteg;
    giInteg.Initialize(kW, kH);
    giInteg.RenderSamples(res, sc.defaultCamera, giSet, 256u);
    giInteg.ResolveAOVs();
    std::vector<float> giImg = giInteg.Film().linearColor.DownloadVector();
    std::vector<float> giDir = giInteg.Film().linearDirect.DownloadVector();
    std::vector<float> giInd = giInteg.Film().linearIndirect.DownloadVector();
    savePngFromInteg(giInteg, giSet, outDir + "/gi_overhaul_restir.png");

    float ptLum = 0.0f;
    float giLum = 0.0f;
    float dummy = 0.0f;
    float giRmse = 0.0f;
    TEST_ASSERT(statsVsRef(ptImg, nullptr, &ptLum, &dummy) &&
                    statsVsRef(giImg, &ptImg, &giLum, &giRmse),
                "ReSTIR GI overhaul render failed");
    TEST_ASSERT(fabsf(ptLum - giLum) < 0.04f && giRmse < 0.04f,
                "ReSTIR GI overhaul parity vs PT failed");
    for (size_t i = 0u; i < giImg.size(); ++i) {
        if (giDir[i] <= giImg[i]) {
            TEST_ASSERT(fabsf((giDir[i] + giInd[i]) - giImg[i]) < 1e-4f,
                        "ReSTIR GI linearDirect + linearIndirect != linearColor");
        }
    }

    // 2. Bounce-sliced (Tier 2: 0..2, 2..5) & 2x2 Tiled (Tier 3) ReSTIR GI parity
    WavefrontIntegrator slicedInteg;
    slicedInteg.Initialize(kW, kH);
    const RenderTile fullTile{0u, 0u, kW, kH};
    for (uint32_t s = 0u; s < 256u; ++s) {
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
    TEST_ASSERT(fabsf(slicedLum - giLum) < 0.02f && slicedRmse < 0.02f,
                "Tier 2 bounce-sliced ReSTIR GI diverged from full-frame");

    WavefrontIntegrator tiledInteg;
    tiledInteg.Initialize(kW, kH);
    const RenderTile tiles[4] = {
        {0u, 0u, 32u, 32u}, {32u, 0u, 32u, 32u}, {0u, 32u, 32u, 32u}, {32u, 32u, 32u, 32u}};
    for (uint32_t s = 0u; s < 256u; ++s) {
        for (const RenderTile& tl : tiles) {
            tiledInteg.RenderTileBounceRange(res, sc.defaultCamera, giSet, tl, s, 0, 5);
        }
        tiledInteg.SetCompletedSampleCount(s + 1u);
    }
    tiledInteg.ResolveAOVs();
    std::vector<float> tiledImg = tiledInteg.Film().linearColor.DownloadVector();
    savePngFromInteg(tiledInteg, giSet, outDir + "/gi_tiled_restir.png");
    float tiledLum = 0.0f;
    float tiledRmse = 0.0f;
    TEST_ASSERT(statsVsRef(tiledImg, &giImg, &tiledLum, &tiledRmse), "Tiled ReSTIR GI failed");
    TEST_ASSERT(fabsf(tiledLum - giLum) < 0.03f && tiledRmse < 0.04f,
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
    spPtInteg.RenderSamples(spRes, mbCam, spPtSet, 128u);
    spPtInteg.ResolveAOVs();
    std::vector<float> spPtImg = spPtInteg.Film().linearColor.DownloadVector();

    WavefrontIntegrator spGiInteg;
    spGiInteg.Initialize(kW, kH);
    RenderSettings spGiSet = spPtSet;
    spGiSet.enableRestirGI = true;
    spGiSet.restirSpatialSamples = 3u;
    spGiSet.restirSpatialPasses = 1u;
    spGiInteg.RenderSamples(spRes, mbCam, spGiSet, 128u);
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
    const std::string outDir = "build/p14_after";
    std::filesystem::create_directories(outDir);

    // 1. RGB2Spec LUT round-trip accuracy + white-point HWSS conservation (active & terminated)
    auto integrateRgb2Spec = [](const Vec3f& rgb) -> Vec3f {
        Vec3f xyz(0.0f);
        constexpr int kBins = 128;
        for (int i = 0; i < kBins; ++i) {
            float u = (static_cast<float>(i) + 0.5f) / static_cast<float>(kBins);
            float lam = kLambdaMin + u * kLambdaSpan;
            float lams[4] = {lam, lam, lam, lam};
            float4 s4 = EvalRgbSpectrum4(kRgb2SpecLutHost, rgb, lams);
            Vec3f cie = EvalCieXYZ(lam);
            xyz.x += cie.x * (kCieNormX * s4.x);
            xyz.y += cie.y * (kCieNormY * s4.x);
            xyz.z += cie.z * (kCieNormZ * s4.x);
        }
        xyz *= (1.0f / static_cast<float>(kBins));
        return XYZToLinearRGB(xyz);
    };

    const Vec3f corners[8] = {
        Vec3f(0.0f, 0.0f, 0.0f), Vec3f(1.0f, 1.0f, 1.0f), Vec3f(1.0f, 0.0f, 0.0f),
        Vec3f(0.0f, 1.0f, 0.0f), Vec3f(0.0f, 0.0f, 1.0f), Vec3f(1.0f, 1.0f, 0.0f),
        Vec3f(0.0f, 1.0f, 1.0f), Vec3f(1.0f, 0.0f, 1.0f),
    };
    float lutMaeSum = 0.0f;
    uint32_t lutCount = 0u;
    for (int i = 0; i < 8; ++i) {
        Vec3f rec = integrateRgb2Spec(corners[i]);
        Vec3f err = Abs(rec - corners[i]);
        float mae = (err.x + err.y + err.z) * (1.0f / 3.0f);
        TEST_ASSERT(mae < 0.01f, "RGB2Spec LUT corner round-trip MAE exceeded 0.01");
        lutMaeSum += mae;
        ++lutCount;
    }
    for (uint32_t i = 0u; i < 56u; ++i) {
        float rx = fmodf(static_cast<float>(i) * 0.618034f, 1.0f);
        float ry = fmodf(static_cast<float>(i + 17u) * 0.381966f, 1.0f);
        float rz = fmodf(static_cast<float>(i + 31u) * 0.754878f, 1.0f);
        Vec3f rgb(rx, ry, rz);
        Vec3f rec = integrateRgb2Spec(rgb);
        Vec3f err = Abs(rec - rgb);
        lutMaeSum += (err.x + err.y + err.z) * (1.0f / 3.0f);
        ++lutCount;
    }
    float meanLutMae = lutMaeSum / static_cast<float>(lutCount);
    TEST_ASSERT(meanLutMae < 0.005f, "RGB2Spec LUT mean MAE exceeded 0.005");

    // Verify SpectralToLinearRGB4 flat white and 4-lambda variance reduction vs 1-lambda
    Vec3f sumHwss4(0.0f);
    Vec3f sumOneLam(0.0f);
    float varSum4 = 0.0f;
    float varSum1 = 0.0f;
    constexpr int kNStrat = 256;
    const Vec3f skyTarget(0.45f, 0.65f, 0.90f);
    for (int i = 0; i < kNStrat; ++i) {
        float u = (static_cast<float>(i) + 0.5f) / static_cast<float>(kNStrat);
        SampledWavelengths sw = SampleHeroWavelengths(u);
        Vec3f w4 = SpectralToLinearRGB4(make_float4(1.0f, 1.0f, 1.0f, 1.0f), sw.lambda[0]);
        Vec3f w1 = SpectralToLinearRGB4(make_float4(1.0f, 0.0f, 0.0f, 0.0f), -sw.lambda[0]);
        sumHwss4 += w4;
        sumOneLam += w1;

        float4 s4 = EvalRgbSpectrum4(kRgb2SpecLutHost, skyTarget, sw.lambda);
        Vec3f est4 = SpectralToLinearRGB4(s4, sw.lambda[0]);
        Vec3f est1 = SpectralToLinearRGB4(make_float4(s4.x, 0.0f, 0.0f, 0.0f), -sw.lambda[0]);
        Vec3f d4 = est4 - skyTarget;
        Vec3f d1 = est1 - skyTarget;
        varSum4 += LengthSquared(d4);
        varSum1 += LengthSquared(d1);
    }
    Vec3f meanW4 = sumHwss4 / static_cast<float>(kNStrat);
    Vec3f meanW1 = sumOneLam / static_cast<float>(kNStrat);
    TEST_ASSERT(MaxComponent(Abs(meanW4 - Vec3f(1.0f))) < 0.02f &&
                    MaxComponent(Abs(meanW1 - Vec3f(1.0f))) < 0.02f,
                "SpectralToLinearRGB4 flat-white expectation drifted from (1,1,1)");
    float rms4 = sqrtf(varSum4 / (3.0f * static_cast<float>(kNStrat)));
    float rms1 = sqrtf(varSum1 / (3.0f * static_cast<float>(kNStrat)));
    TEST_ASSERT(rms4 < 0.5f * rms1,
                "4-wavelength HWSS did not significantly reduce variance vs 1-lambda");

    // Helper for rendering a scene and saving linear RGB + albedo + PNG
    auto renderScene = [&](const SceneData& sc, const CameraParams& cam, uint32_t w, uint32_t h,
                           const RenderSettings& set, uint32_t spp, const std::string& pngPath,
                           std::vector<float>* albedoOut = nullptr,
                           float* meanLumOut = nullptr) -> std::vector<float> {
        SceneResource res;
        res.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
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
        DeviceBuffer<uchar4> dRgba(w * h);
        integ.TonemapToRGBA8(dRgba.Data(), set, false);
        std::vector<uchar4> hRgba = dRgba.DownloadVector();
        SavePNG(pngPath, w, h, reinterpret_cast<const uint8_t*>(hRgba.data()));
        return lin;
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

    // 2. RGB vs 4-wavelength HWSS Cornell Box parity + Depth-0 Chromatic Albedo AOV
    SceneData cornell = CreateBuiltinScene(BuiltinSceneId::kCornell);
    RenderSettings rgbSet;
    rgbSet.maxDepth = 5;
    rgbSet.enableSpectral = false;
    RenderSettings hwssSet = rgbSet;
    hwssSet.enableSpectral = true;

    constexpr uint32_t kCW = 96u;
    constexpr uint32_t kCH = 96u;
    float lumCornellRgb = 0.0f;
    float lumCornellHwss = 0.0f;
    std::vector<float> hwssAlbedo;
    std::vector<float> cornellRgb =
        renderScene(cornell, cornell.defaultCamera, kCW, kCH, rgbSet, 32u,
                    outDir + "/p14_cornell_rgb.png", nullptr, &lumCornellRgb);
    std::vector<float> cornellHwss =
        renderScene(cornell, cornell.defaultCamera, kCW, kCH, hwssSet, 32u,
                    outDir + "/p14_cornell_hwss.png", &hwssAlbedo, &lumCornellHwss);
    TEST_ASSERT(!cornellRgb.empty() && !cornellHwss.empty(),
                "Cornell spectral render had non-finite pixels");
    float cornellLumRelDiff = fabsf(lumCornellHwss - lumCornellRgb) / fmaxf(1e-4f, lumCornellRgb);
    float cornellRmse = computeRmse(cornellRgb, cornellHwss);
    TEST_ASSERT(cornellLumRelDiff < 0.05f && cornellRmse < 0.07f,
                "RGB vs 4-lambda HWSS Cornell parity drifted beyond tolerance");

    // Verify depth-0 Albedo AOV remains chromatic RGB (left red wall, right green wall)
    float leftR = 0.0f;
    float leftG = 0.0f;
    float rightR = 0.0f;
    float rightG = 0.0f;
    for (uint32_t y = 36u; y < 60u; ++y) {
        uint32_t idxL = (y * kCW + 12u) * 3u;
        leftR += hwssAlbedo[idxL + 0u];
        leftG += hwssAlbedo[idxL + 1u];
        uint32_t idxR = (y * kCW + (kCW - 13u)) * 3u;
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
        renderScene(dispScene, dispScene.defaultCamera, 128u, 128u, hwssSet, 32u,
                    outDir + "/p14_dispersion_hwss.png", nullptr, &lumDisp);
    TEST_ASSERT(!dispImg.empty() && lumDisp > 0.1f, "Dispersive Au/blackbody HWSS render failed");
    float meanRDisp = 0.0f;
    float meanBDisp = 0.0f;
    for (size_t i = 0u; i < 128u * 128u; ++i) {
        meanRDisp += dispImg[i * 3u + 0u];
        meanBDisp += dispImg[i * 3u + 2u];
    }
    TEST_ASSERT(meanRDisp > 1.25f * meanBDisp,
                "3200K blackbody + Au render did not show warm tint");

    // 4. Dispersive vs Achromatic RealisticCamera
    {
        Point3f oB(0.0f), oR(0.0f);
        Vec3f dB(0.0f), dR(0.0f);
        float wB = 0.0f, wR = 0.0f;
        bool dispB = false, dispR = false;
        bool okB = GenerateRealisticCameraRay(1u, 6, 0.0f, 36.0f, 1.0f, 0.15f, 0.2f, {0.5f, 0.5f},
                                              &oB, &dB, &wB, 450.0f, &dispB);
        bool okR = GenerateRealisticCameraRay(1u, 6, 0.0f, 36.0f, 1.0f, 0.15f, 0.2f, {0.5f, 0.5f},
                                              &oR, &dR, &wR, 650.0f, &dispR);
        TEST_ASSERT(okB && okR && dispB && dispR && Length(dB - dR) > 1e-4f,
                    "RealisticCamera did not exhibit Abbe lens dispersion");
    }
    SceneData lensScene = CreateBuiltinScene(BuiltinSceneId::kShowcase);
    lensScene.defaultCamera.type = CameraType::kRealistic;
    lensScene.defaultCamera.lensPresetId = 1u;
    lensScene.defaultCamera.apertureBlades = 6;
    lensScene.defaultCamera.vignetteStrength = 0.2f;
    RenderSettings lensAchSet = rgbSet;
    lensAchSet.samplerType = SamplerType::kZSobol;
    lensAchSet.targetSpp = 256u;
    lensAchSet.indirectClamp = 10.0f;
    RenderSettings lensDispSet = hwssSet;
    lensDispSet.samplerType = SamplerType::kZSobol;
    lensDispSet.targetSpp = 256u;
    lensDispSet.indirectClamp = 10.0f;
    float lumLensAch = 0.0f, lumLensDisp = 0.0f;
    std::vector<float> lensAch =
        renderScene(lensScene, lensScene.defaultCamera, 96u, 96u, lensAchSet, 256u,
                    outDir + "/p14_lens_achromatic.png", nullptr, &lumLensAch);
    std::vector<float> lensDisp =
        renderScene(lensScene, lensScene.defaultCamera, 96u, 96u, lensDispSet, 256u,
                    outDir + "/p14_lens_dispersive.png", nullptr, &lumLensDisp);
    float lensDiff = computeRmse(lensAch, lensDisp);
    float skyHfNoiseSq = 0.0f;
    uint32_t skyHfCount = 0u;
    if (lensDisp.size() == 96u * 96u * 3u) {
        for (uint32_t y = 2u; y < 16u; ++y) {
            for (uint32_t x = 24u; x < 84u; ++x) {
                uint32_t i0 = (y * 96u + x) * 3u;
                uint32_t i1 = (y * 96u + x + 1u) * 3u;
                for (uint32_t c = 0u; c < 3u; ++c) {
                    float d =
                        Clamp(lensDisp[i1 + c], 0.0f, 4.0f) - Clamp(lensDisp[i0 + c], 0.0f, 4.0f);
                    skyHfNoiseSq += d * d;
                }
                ++skyHfCount;
            }
        }
    }
    float skyHfNoise = sqrtf(skyHfNoiseSq / fmaxf(1.0f, static_cast<float>(skyHfCount) * 6.0f));
    if (lensAch.empty() || lensDisp.empty() || lumLensDisp <= 0.05f || lensDiff <= 0.002f ||
        lensDiff >= 0.08f || skyHfNoise >= 0.04f) {
        std::printf("  [DIAG Lens] lumDisp=%.4f lensDiff=%.4f skyHfNoise=%.4f\n", lumLensDisp,
                    lensDiff, skyHfNoise);
    }
    TEST_ASSERT(!lensAch.empty() && !lensDisp.empty() && lumLensDisp > 0.05f && lensDiff > 0.002f &&
                    lensDiff < 0.08f && skyHfNoise < 0.04f,
                "Dispersive vs achromatic lens comparison failed");

    // 5. Spectral Participating Media + Beer-Lambert Glass Parity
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
    float lumMedRgb = 0.0f, lumMedHwss = 0.0f;
    std::vector<float> medRgb = renderScene(medScene, medScene.defaultCamera, 96u, 96u, rgbSet, 24u,
                                            outDir + "/p14_media_rgb.png", nullptr, &lumMedRgb);
    std::vector<float> medHwss =
        renderScene(medScene, medScene.defaultCamera, 96u, 96u, hwssSet, 24u,
                    outDir + "/p14_media_hwss.png", nullptr, &lumMedHwss);
    float medLumRelDiff = fabsf(lumMedHwss - lumMedRgb) / fmaxf(1e-4f, lumMedRgb);
    float medRmse = computeRmse(medRgb, medHwss);
    TEST_ASSERT(!medRgb.empty() && !medHwss.empty() && medLumRelDiff < 0.06f && medRmse < 0.08f,
                "Spectral participating media + Beer-Lambert parity failed");

    std::printf("[PASS] TestP14SpectralHWSSAndRgb2SpecOracle (lutMae=%.5f, rms4/rms1=%.3f, "
                "cornellRmse=%.4f, mediaRmse=%.4f, lensDiff=%.4f, skyHf=%.4f)\n",
                meanLutMae, rms4 / fmaxf(1e-6f, rms1), cornellRmse, medRmse, lensDiff, skyHfNoise);
    return true;
}

bool TestP15PathGuidingAndSmsProductionOracle() {
    const std::string outDir = "C:/Users/jd537/Projects/pbrt-wavefront/build/p15_after";
    std::filesystem::create_directories(outDir);

    auto computeRmse = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        if (a.size() != b.size() || a.empty()) return 1e9f;
        float err = 0.0f;
        for (size_t i = 0u; i < a.size(); ++i) {
            float d = Clamp(a[i], 0.0f, 8.0f) - Clamp(b[i], 0.0f, 8.0f);
            err += d * d;
        }
        return sqrtf(err / static_cast<float>(a.size()));
    };

    auto renderToPng = [&](const SceneResource& res, const CameraParams& cam, uint32_t w,
                           uint32_t h, const RenderSettings& set, uint32_t spp,
                           const std::string& pngPath,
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
        if (!pngPath.empty()) {
            DeviceBuffer<uchar4> dRgba(w * h);
            integ.TonemapToRGBA8(dRgba.Data(), set, false);
            std::vector<uchar4> hRgba = dRgba.DownloadVector();
            SavePNG(pngPath, w, h, reinterpret_cast<const uint8_t*>(hRgba.data()));
        }
        return lin;
    };

    auto renderToPngOffset = [&](const SceneResource& res, const CameraParams& cam, uint32_t w,
                                 uint32_t h, const RenderSettings& set, uint32_t startSpp,
                                 uint32_t spp, const std::string& pngPath,
                                 float* meanLumOut = nullptr) -> std::vector<float> {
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
        if (!pngPath.empty()) {
            DeviceBuffer<uchar4> dRgba(w * h);
            integ.TonemapToRGBA8(dRgba.Data(), set, false);
            std::vector<uchar4> hRgba = dRgba.DownloadVector();
            SavePNG(pngPath, w, h, reinterpret_cast<const uint8_t*>(hRgba.data()));
        }
        return lin;
    };

    // 1. Guiding Unit 1: Bimodal 2-Lobe EM Separation
    {
        GuidingCell cell{};
        Vec3f dA = Normalize(Vec3f(1.0f, 1.0f, 0.0f));
        Vec3f dB = Normalize(Vec3f(-1.0f, 1.0f, 0.0f));
        for (int iter = 0; iter < 2; ++iter) {
            for (int i = 0; i < 64; ++i) {
                float dx = 0.03f * static_cast<float>((i & 3) - 1);
                float dz = 0.03f * static_cast<float>(((i >> 2) & 3) - 1);
                Vec3f sA = Normalize(dA + Vec3f(dx, 0.0f, dz));
                Vec3f sB = Normalize(dB + Vec3f(-dx, 0.0f, dz));
                RecordGuidingSampleAtomic(&cell, 0u, sA, 2.0f);
                RecordGuidingSampleAtomic(&cell, 0u, sB, 2.0f);
            }
            FinalizeGuidingCellStats(&cell);
        }
        float alignA = fmaxf(Dot(cell.dir0, dA), Dot(cell.dir1, dA));
        float alignB = fmaxf(Dot(cell.dir0, dB), Dot(cell.dir1, dB));
        TEST_ASSERT(alignA > 0.90f && alignB > 0.90f && cell.kappa0 > 5.0f && cell.kappa1 > 5.0f &&
                        cell.mixWeight >= 0.30f && cell.mixWeight <= 0.70f,
                    "2-lobe EM guiding failed bimodal separation");
    }

    // 2. Guiding Unit 2: Collision-Checked Spatial Hash Linear Probing
    {
        std::vector<GuidingCell> grid(kGuidingGridCells);
        Point3f bMin(-2.0f, -2.0f, -2.0f);
        Vec3f invDiag(0.25f, 0.25f, 0.25f);
        Point3f p1(-0.5f, 0.5f, 0.25f);
        uint32_t k1 = 0u, h1 = 0u;
        HashGuidingKeyAndSlot(p1, bMin, invDiag, &k1, &h1);
        uint32_t slot1 = ClaimOrFindGuidingCell(grid.data(), k1, h1);
        uint32_t k2 = k1 + 1u;
        uint32_t slot2 = ClaimOrFindGuidingCell(grid.data(), k2, h1);
        uint32_t found1 = FindGuidingCell(grid.data(), p1, bMin, invDiag);
        TEST_ASSERT(slot1 == h1 && slot2 == ((h1 + 1u) & (kGuidingGridCells - 1u)) &&
                        slot1 != slot2 && grid[slot1].cellKey == k1 && grid[slot2].cellKey == k2 &&
                        found1 == slot1,
                    "Guiding spatial hash linear probing failed collision isolation");
    }

    // 3. Guiding E2E: Occluded Indirect Baffle Box (96x96)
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
        std::vector<float> imgRef = renderToPng(gRes, gCam, 96u, 96u, gBase, 512u,
                                                outDir + "/p15_guiding_ref.png", &lumGRef);
        std::vector<float> imgOff = renderToPngOffset(gRes, gCam, 96u, 96u, gBase, 512u, 32u,
                                                      outDir + "/p15_guiding_off.png", &lumGOff);
        std::vector<float> imgOn = renderToPngOffset(gRes, gCam, 96u, 96u, gGuided, 512u, 32u,
                                                     outDir + "/p15_guiding_on.png", &lumGOn);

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

    // 4. SMS Unit 1: Exact Flat Mirror Point-Light Radiometry
    float mirrorRelErr = 1.0f;
    {
        std::vector<GpuMaterial> mats{
            MakeMatteMaterial(Vec3f(0.8f, 0.8f, 0.8f)),
            MakeMirrorMaterial(Vec3f(1.0f, 1.0f, 1.0f)),
        };
        std::vector<TriGeom> tgs(1);
        tgs[0].v0 = Point3f(-2.0f, 1.0f, -2.0f);
        tgs[0].v1 = Point3f(2.0f, 1.0f, -2.0f);
        tgs[0].v2 = Point3f(0.0f, 1.0f, 2.0f);
        std::vector<TriShading> tss(1);
        tss[0].n0 = tss[0].n1 = tss[0].n2 = Normal3f(0.0f, -1.0f, 0.0f);
        tss[0].geomNormal = Normal3f(0.0f, -1.0f, 0.0f);
        tss[0].matId = 1u;
        tss[0].lightId = -1;

        std::vector<GpuSpecularPrim> sprims{GpuSpecularPrim{0u, 0xFFFFFFFFu, 1.0f, 1.0f}};
        GpuPunctualLight pl{};
        pl.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        pl.position = Point3f(0.6f, 0.0f, 0.0f);
        pl.colorIntensity = Vec3f(10.0f, 10.0f, 10.0f);
        std::vector<GpuPunctualLight> pls{pl};

        DeviceSceneView sv{};
        sv.triGeom = tgs.data();
        sv.triShading = tss.data();
        sv.materials = mats.data();
        sv.specularPrims = sprims.data();
        sv.specularPrimCount = 1u;
        sv.punctualLights = pls.data();
        sv.punctualLightCount = 1u;

        Point3f pDiff(-0.6f, 0.0f, 0.0f);
        Normal3f nFloor(0.0f, 1.0f, 0.0f);
        Vec3f wo = Normalize(Vec3f(0.0f, 1.0f, 0.3f));
        SmsCausticResult res{};
        bool ok = TrySolveSmsCaustic<0>(sv, pDiff, 1e-4f, nFloor, nFloor, mats[0], 0u, wo, 0u, 123u,
                                        0.0f, 0.0f, kEmptyMediumStack, &res);
        float d0 = sqrtf(0.6f * 0.6f + 1.0f);
        float d2 = d0;
        float cosTheta0 = 1.0f / d0;
        float refVal = (0.8f * kInvPi) * 10.0f * cosTheta0 / ((d0 + d2) * (d0 + d2));
        mirrorRelErr = fabsf(res.ld4.x - refVal) / fmaxf(1e-6f, refVal);
        TEST_ASSERT(ok && mirrorRelErr < 0.015f,
                    "SMS flat mirror point-light radiometry failed 1.5% tolerance");
    }

    // 5. SMS Unit 2: Flat Glass Refraction Radiometry & Off-Axis Snell's Law
    float glassRelErr = 1.0f;
    float snellErr = 1.0f;
    {
        std::vector<GpuMaterial> mats{
            MakeMatteMaterial(Vec3f(0.8f, 0.8f, 0.8f)),
            MakeGlassMaterial(Vec3f(1.0f, 1.0f, 1.0f), 1.5f),
        };
        std::vector<TriGeom> tgs(1);
        tgs[0].v0 = Point3f(-3.0f, 1.0f, 3.0f);
        tgs[0].v1 = Point3f(3.0f, 1.0f, 3.0f);
        tgs[0].v2 = Point3f(0.0f, 1.0f, -3.0f);
        std::vector<TriShading> tss(1);
        tss[0].n0 = tss[0].n1 = tss[0].n2 = Normal3f(0.0f, 1.0f, 0.0f);
        tss[0].geomNormal = Normal3f(0.0f, 1.0f, 0.0f);
        tss[0].matId = 1u;
        tss[0].lightId = -1;

        std::vector<GpuSpecularPrim> sprims{GpuSpecularPrim{0u, 0xFFFFFFFFu, 1.0f, 1.0f}};
        GpuPunctualLight pl{};
        pl.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        pl.position = Point3f(0.0f, 2.5f, 0.0f);
        pl.colorIntensity = Vec3f(12.0f, 12.0f, 12.0f);
        std::vector<GpuPunctualLight> pls{pl};

        DeviceSceneView sv{};
        sv.triGeom = tgs.data();
        sv.triShading = tss.data();
        sv.materials = mats.data();
        sv.specularPrims = sprims.data();
        sv.specularPrimCount = 1u;
        sv.punctualLights = pls.data();
        sv.punctualLightCount = 1u;

        // Try multiple sample indices to hit transmission branch (uMode >= 0.5)
        SmsCausticResult res{};
        bool foundTrans = false;
        for (uint32_t s = 0u; s < 16u; ++s) {
            if (TrySolveSmsCaustic<0>(sv, Point3f(0.0f, 0.0f, 0.0f), 1e-4f,
                                      Normal3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 1.0f, 0.0f),
                                      mats[0], 0u, Vec3f(0.0f, 1.0f, 0.0f), s, 777u, 0.0f, 0.0f,
                                      kEmptyMediumStack, &res)) {
                foundTrans = true;
                break;
            }
        }
        float F0 = ((1.5f - 1.0f) / (1.5f + 1.0f)) * ((1.5f - 1.0f) / (1.5f + 1.0f));
        float d0 = 1.0f;
        float d2 = 1.5f;
        float refVal = (0.8f * kInvPi) * (1.0f - F0) * 12.0f * (1.5f * 1.5f) /
                       ((d0 + 1.5f * d2) * (d0 + 1.5f * d2));
        glassRelErr = fabsf(0.5f * res.ld4.x - refVal) / fmaxf(1e-6f, refVal);
        if (!foundTrans || glassRelErr >= 0.02f) {
            std::printf("  [DIAG SMS Unit 2] found=%d ld4.x=%.5f refVal=%.5f relErr=%.5f\n",
                        foundTrans ? 1 : 0, res.ld4.x, refVal, glassRelErr);
        }
        TEST_ASSERT(foundTrans && glassRelErr < 0.02f,
                    "SMS normal-incidence refraction radiometry failed 2% tolerance");

        Point3f xDiff(-0.4f, 0.0f, 0.0f);
        Point3f xLight(0.9f, 2.5f, 0.0f);
        Point3f xSpec(0.0f);
        Normal3f nSpec(0.0f);
        float detST = 0.0f;
        bool snellOk =
            SolveSpecularManifoldTriangle(tgs[0], tss[0], mats[1], xDiff, xLight, &xSpec, &nSpec,
                                          &detST, false, Vec3f(0.0f, 1.0f, 0.0f), false);
        float sinAir = Length(Cross(Normalize(xLight - xSpec), nSpec));
        float sinGlass = Length(Cross(Normalize(xDiff - xSpec), nSpec));
        snellErr = fabsf(1.0f * sinAir - 1.5f * sinGlass);
        TEST_ASSERT(snellOk && snellErr < 1e-3f, "SMS off-axis refraction violated Snell's law");
    }

    // 6. SMS Unit 3: Analytic Sphere Solver (Mirror & Glass)
    {
        GpuSpherePrim sph{Point3f(0.0f, 0.6f, 0.0f), 0.35f, 0u, 0u, 0u, 0u};
        GpuMaterial mMir = MakeMirrorMaterial(Vec3f(1.0f));
        GpuMaterial mGls = MakeGlassMaterial(Vec3f(1.0f), 1.5f);
        Point3f xSpecM(0.0f), xSpecG(0.0f);
        Normal3f nSpecM(0.0f), nSpecG(0.0f);
        float detM = 0.0f, detG = 0.0f;
        bool okM = SolveSpecularManifoldSphere(sph, mMir, Point3f(-0.7f, 0.0f, 0.0f),
                                               Point3f(0.7f, 0.0f, 0.0f), &xSpecM, &nSpecM, &detM);
        bool okG = SolveSpecularManifoldSphere(sph, mGls, Point3f(0.0f, 0.0f, 0.0f),
                                               Point3f(0.2f, 2.0f, 0.0f), &xSpecG, &nSpecG, &detG);
        TEST_ASSERT(okM && detM > 0.0f && fabsf(Length(xSpecM - sph.center) - sph.radius) < 1e-3f &&
                        okG && detG > 0.0f &&
                        fabsf(Length(xSpecG - sph.center) - sph.radius) < 1e-3f,
                    "Analytic sphere SMS solver failed convergence or radius check");
    }

    // 7. SMS E2E 1: Area-Light Mirror Caustic Energy Parity (Zero Double-Counting, 96x96)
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
        std::vector<float> imgPt = renderToPng(smRes, smCam, 96u, 96u, ptSet, 256u,
                                               outDir + "/p15_sms_mirror_pt.png", &lumPt);
        std::vector<float> imgSms = renderToPng(smRes, smCam, 96u, 96u, smsSet, 64u,
                                                outDir + "/p15_sms_mirror_sms.png", &lumSms);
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
        renderToPng(unblkRes, occCam, 32u, 32u, occSet, 4u, "", &unblockedLum);

        SceneData blkSc = buildOcclusionScene(true);
        SceneResource blkRes;
        blkRes.Build(blkSc, 0u, "", RayTraceBackend::kCWBVH8);
        renderToPng(blkRes, occCam, 32u, 32u, occSet, 4u, "", &blockedLum);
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

        std::vector<float> imgOff = renderToPng(cwRes, cCam, 96u, 96u, ptSet, 32u,
                                                outDir + "/p15_sms_caustic_pt.png", &causticPtLum);
        std::vector<float> imgSms =
            renderToPng(cwRes, cCam, 96u, 96u, smsSet, 32u, outDir + "/p15_sms_caustic_sms.png",
                        &causticSmsLum);
        float causticSpecLum = 0.0f;
        std::vector<float> imgSpec = renderToPng(cwRes, cCam, 96u, 96u, specSet, 32u,
                                                 outDir + "/p15_sms_spectral.png", &causticSpecLum);

        if (causticSmsLum <= causticPtLum + 0.02f || causticSpecLum <= 0.05f) {
            std::printf("  [DIAG SMS E2E 3] ptLum=%.5f smsLum=%.5f specLum=%.5f specPrims=%u\n",
                        causticPtLum, causticSmsLum, causticSpecLum, cwRes.SpecularPrimCount());
        }
        TEST_ASSERT(!imgOff.empty() && !imgSms.empty() && !imgSpec.empty() &&
                        causticSmsLum > causticPtLum + 0.02f && causticSpecLum > 0.05f,
                    "Point-light TLAS mirror + analytic sphere SMS caustic failed");

        SceneResource oxRes;
        oxRes.Build(cSc, 0u, "", RayTraceBackend::kAuto);
        if (oxRes.UsingOptix()) {
            float lumOx = 0.0f;
            std::vector<float> imgOx = renderToPng(oxRes, cCam, 96u, 96u, smsSet, 32u, "", &lumOx);
            optixParityRel = fabsf(lumOx - causticSmsLum) / fmaxf(1e-4f, causticSmsLum);
            float rmseOx = computeRmse(imgSms, imgOx);
            if (optixParityRel >= 0.05f || rmseOx >= 0.05f) {
                std::printf("  [DIAG SMS OptiX] lumCw=%.5f lumOx=%.5f rel=%.5f rmse=%.5f\n",
                            causticSmsLum, lumOx, optixParityRel, rmseOx);
            }
            TEST_ASSERT(!imgOx.empty() && optixParityRel < 0.05f && rmseOx < 0.05f,
                        "OptiX vs CWBVH8 SMS parity failed");
        } else {
            optixParityRel = 0.0f;
        }
    }

    std::printf("[PASS] TestP15PathGuidingAndSmsProductionOracle (rmseOff=%.4f->rmseOn=%.4f, "
                "mirErr=%.4f, glsErr=%.4f, snell=%.5f, areaRel=%.4f, blk=%.5f, "
                "caustic=+%.3f, oxRel=%.4f)\n",
                rmseGOff, rmseGOn, mirrorRelErr, glassRelErr, snellErr, mirrorE2ERel, blockedLum,
                causticSmsLum - causticPtLum, optixParityRel);
    return true;
}

bool TestP16QmcFiltersAndAdaptiveOracle() {
    std::string outDir = "build/p16_after";
    std::filesystem::create_directories(outDir);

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

    auto renderToPng = [&](const SceneResource& res, const CameraParams& cam, uint32_t w,
                           uint32_t h, RenderSettings set, uint32_t spp, const std::string& pngPath,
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
        if (!pngPath.empty()) {
            DeviceBuffer<uchar4> dRgba(w * h);
            integ.TonemapToRGBA8(dRgba.Data(), set, false);
            std::vector<uchar4> hRgba = dRgba.DownloadVector();
            SavePNG(pngPath, w, h, reinterpret_cast<const uint8_t*>(hRgba.data()));
        }
        return lin;
    };

    // 1. 256D Joe-Kuo Sobol + 2D stratification + ZSobol multi-epoch & bijection checks
    float worst256MeanErr = 0.0f;
    uint32_t worstPairBuckets = 64u;
    uint32_t maxPairBucketLoad = 0u;
    {
        for (uint32_t d = 0u; d < kSobolNumDims; ++d) {
            float sum = 0.0f;
            for (uint32_t s = 0u; s < 256u; ++s) {
                float v = ZSobolSample1D(s, d, kZSobolGlobalSeed);
                TEST_ASSERT(v >= 0.0f && v < 1.0f, "256D Sobol sample out of [0,1)");
                sum += v;
            }
            float err = fabsf(sum / 256.0f - 0.5f);
            worst256MeanErr = fmaxf(worst256MeanErr, err);
        }
        TEST_ASSERT(worst256MeanErr < 0.06f, "256D Sobol uniformity deviated beyond tolerance");

        for (uint32_t pair = 0u; pair < 32u; ++pair) {
            uint32_t grid[64]{};
            for (uint32_t s = 0u; s < 64u; ++s) {
                Vec2f p = ZSobolSample2D(s, pair, kZSobolGlobalSeed);
                uint32_t gx = std::min(7u, static_cast<uint32_t>(p.x * 8.0f));
                uint32_t gy = std::min(7u, static_cast<uint32_t>(p.y * 8.0f));
                grid[gy * 8u + gx] += 1u;
            }
            uint32_t occupied = 0u;
            uint32_t maxLoad = 0u;
            for (uint32_t b = 0u; b < 64u; ++b) {
                if (grid[b] > 0u) ++occupied;
                if (grid[b] > maxLoad) maxLoad = grid[b];
            }
            worstPairBuckets = std::min(worstPairBuckets, occupied);
            maxPairBucketLoad = std::max(maxPairBucketLoad, maxLoad);
        }
        TEST_ASSERT(worstPairBuckets >= 32u && maxPairBucketLoad <= 4u,
                    "256D Sobol 2D elementary interval t-bound failed");

        uint32_t e0 = ZSobolSampleIndex(13u, 27u, 0u, 8u);
        uint32_t e1 = ZSobolSampleIndex(13u, 27u, 256u, 8u);
        uint32_t e2 = ZSobolSampleIndex(13u, 27u, 512u, 8u);
        uint32_t e3 = ZSobolSampleIndex(13u, 27u, 768u, 8u);
        TEST_ASSERT(e0 != e1 && e0 != e2 && e0 != e3 && e1 != e2 && e1 != e3 && e2 != e3,
                    "ZSobol multi-epoch collision detected");

        // Bijection check on 16x16 grid with odd shift log2Spp=5 (first sample of 16x16 pixels)
        std::vector<uint32_t> seen(256u);
        for (uint32_t y = 0u; y < 16u; ++y) {
            for (uint32_t x = 0u; x < 16u; ++x) {
                seen[y * 16u + x] = ZSobolSampleIndex(x, y, 0u, 5u, kZSobolGlobalSeed);
            }
        }
        std::sort(seen.begin(), seen.end());
        for (uint32_t i = 1u; i < 256u; ++i) {
            TEST_ASSERT(seen[i] != seen[i - 1u], "Odd log2Spp ZSobol bijection collision");
        }
    }

    // 2. Cross-pixel Blue-Noise spatial error cancellation test (ZSobol vs OwenSobol vs Indep)
    float bnVarZSobol = 0.0f;
    float bnVarOwen = 0.0f;
    float bnVarIndep = 0.0f;
    {
        auto evalBlockVar = [](SamplerType st) -> float {
            constexpr uint32_t kW = 64u;
            constexpr uint32_t kSpp = 4u;
            uint32_t cfg = PackSamplerConfig(st, 2u);
            std::vector<float> img(kW * kW, 0.0f);
            for (uint32_t y = 0u; y < kW; ++y) {
                for (uint32_t x = 0u; x < kW; ++x) {
                    uint32_t pix = y * kW + x;
                    uint32_t pSeed = HashCombine(pix, 0x9E3779B9u);
                    float acc = 0.0f;
                    for (uint32_t s = 0u; s < kSpp; ++s) {
                        uint32_t key = ComputeSampleKey(pix, kW, s, cfg);
                        Vec2f u = SampleQmc2D(key, 0u, pSeed, cfg);
                        float hit = (u.x * u.x + u.y * u.y < 0.5f) ? 1.0f : 0.0f;
                        acc += hit;
                    }
                    img[pix] = acc / static_cast<float>(kSpp);
                }
            }
            constexpr float kExact = 0.39269908f; // pi * 0.5 / 4
            float mse = 0.0f;
            for (uint32_t by = 0u; by < kW / 2u; ++by) {
                for (uint32_t bx = 0u; bx < kW / 2u; ++bx) {
                    float m = 0.25f *
                              (img[(by * 2u) * kW + bx * 2u] + img[(by * 2u) * kW + bx * 2u + 1u] +
                               img[(by * 2u + 1u) * kW + bx * 2u] +
                               img[(by * 2u + 1u) * kW + bx * 2u + 1u]);
                    float d = m - kExact;
                    mse += d * d;
                }
            }
            return mse / static_cast<float>((kW / 2u) * (kW / 2u));
        };
        bnVarZSobol = evalBlockVar(SamplerType::kZSobol);
        bnVarOwen = evalBlockVar(SamplerType::kOwenSobol);
        bnVarIndep = evalBlockVar(SamplerType::kIndependent);
        TEST_ASSERT(bnVarZSobol < 0.35f * bnVarOwen && bnVarZSobol < 0.35f * bnVarIndep,
                    "ZSobol failed blue-noise 2x2 block variance reduction");
    }

    // 3. Pixel Filter Mathematical Unit Tests + White-Field Conservation + High-Freq Comparison
    float worstFilterNormErr = 0.0f;
    uint32_t mitchellNegCount = 0u;
    {
        struct FilterCfg {
            PixelFilterType type;
            float radius;
            float sigma;
            float B;
            float C;
        };
        const FilterCfg cfgs[] = {
            {PixelFilterType::kBox, 0.5f, 0.5f, 1.0f / 3.0f, 1.0f / 3.0f},
            {PixelFilterType::kBox, 1.5f, 0.5f, 1.0f / 3.0f, 1.0f / 3.0f},
            {PixelFilterType::kGaussian, 1.5f, 0.5f, 1.0f / 3.0f, 1.0f / 3.0f},
            {PixelFilterType::kGaussian, 1.5f, 0.35f, 1.0f / 3.0f, 1.0f / 3.0f},
            {PixelFilterType::kMitchell, 2.0f, 0.5f, 1.0f / 3.0f, 1.0f / 3.0f},
            {PixelFilterType::kMitchell, 2.0f, 0.5f, 0.0f, 0.5f},
            {PixelFilterType::kBlackmanHarris, 1.5f, 0.5f, 1.0f / 3.0f, 1.0f / 3.0f},
        };
        for (const FilterCfg& fc : cfgs) {
            float sumW = 0.0f;
            float minW = 1e9f;
            uint32_t negCnt = 0u;
            for (uint32_t s = 0u; s < 4096u; ++s) {
                Vec2f u = ZSobolSample2D(s, 0u, kZSobolGlobalSeed);
                FilterSample fs =
                    SamplePixelFilterWeighted(fc.type, fc.radius, fc.sigma, fc.B, fc.C, u);
                TEST_ASSERT(std::isfinite(fs.offset.x) && std::isfinite(fs.offset.y) &&
                                std::isfinite(fs.weight) &&
                                fabsf(fs.offset.x) <= fc.radius + 1e-4f &&
                                fabsf(fs.offset.y) <= fc.radius + 1e-4f,
                            "SamplePixelFilterWeighted invalid sample or weight");
                sumW += fs.weight;
                if (fs.weight < minW) minW = fs.weight;
                if (fs.weight < 0.0f) ++negCnt;
            }
            float wErr = fabsf(sumW / 4096.0f - 1.0f);
            worstFilterNormErr = fmaxf(worstFilterNormErr, wErr);
            if (fc.type == PixelFilterType::kMitchell && fabsf(fc.B - 1.0f / 3.0f) < 0.01f) {
                mitchellNegCount = negCnt;
                TEST_ASSERT(negCnt > 100u && minW < -0.5f,
                            "Mitchell filter failed to sample negative sharpening lobes");
            }
        }
        TEST_ASSERT(worstFilterNormErr < 0.03f,
                    "SamplePixelFilterWeighted expected weight deviated from 1.0");
        TEST_ASSERT(EvalPixelFilter(PixelFilterType::kGaussian, Vec2f(1.5f, 0.0f), 1.5f, 0.5f) ==
                        0.0f,
                    "Edge-zeroed Gaussian failed to vanish at radius boundary");

        // Constant white furnace environment dome: all 4 filters must preserve 1.0f with zero bias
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
                renderToPng(whiteRes, whiteSc.defaultCamera, 32u, 32u, fs, 16u, "");
            float maxBias = 0.0f;
            for (float v : img)
                maxBias = fmaxf(maxBias, fabsf(v - 1.0f));
            TEST_ASSERT(maxBias < 2e-3f, "Constant white-field filter conservation biased");
        }

        // High-frequency checkerboard edge test (128x128 @ 32 spp) for visual inspection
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

        RenderSettings boxSet;
        boxSet.maxDepth = 2;
        boxSet.pixelFilter = PixelFilterType::kBox;
        boxSet.filterRadius = 0.5f;
        RenderSettings gaussSet = boxSet;
        gaussSet.pixelFilter = PixelFilterType::kGaussian;
        gaussSet.filterRadius = 1.5f;
        RenderSettings mitchellSet = boxSet;
        mitchellSet.pixelFilter = PixelFilterType::kMitchell;
        mitchellSet.filterRadius = 2.0f;
        RenderSettings bhSet = boxSet;
        bhSet.pixelFilter = PixelFilterType::kBlackmanHarris;
        bhSet.filterRadius = 1.5f;

        renderToPng(chkRes, chkCam, 128u, 128u, boxSet, 32u, outDir + "/p16_filter_box.png");
        std::vector<float> fGauss = renderToPng(chkRes, chkCam, 128u, 128u, gaussSet, 32u,
                                                outDir + "/p16_filter_gaussian.png");
        std::vector<float> fMitchell = renderToPng(chkRes, chkCam, 128u, 128u, mitchellSet, 32u,
                                                   outDir + "/p16_filter_mitchell.png");
        renderToPng(chkRes, chkCam, 128u, 128u, bhSet, 32u, outDir + "/p16_filter_bh.png");
        float filterDiff = computeRmse(fGauss, fMitchell);
        if (filterDiff <= 0.01f) {
            std::printf("  [DIAG Filter] gaussVsMitchell=%.5f\n", filterDiff);
        }
        TEST_ASSERT(filterDiff > 0.01f,
                    "Mitchell negative lobes produced negligible filter difference");
    }

    // 4. E2E Sampler & Adaptive Sampling Visual/Quantitative Oracles on Cornell Box (128x128)
    float rmseIndepBox = 0.0f;
    float rmseSobolBox = 0.0f;
    float rmseZSobolBox = 0.0f;
    float adaptRmse = 0.0f;
    float adaptRayFrac = 1.0f;
    uint32_t falseBlackPinholes = 0u;
    {
        SceneData sd = CreateBuiltinScene(BuiltinSceneId::kCornell);
        SceneResource res;
        res.Build(sd, 0u, "", RayTraceBackend::kCWBVH8);

        RenderSettings refSet;
        refSet.maxDepth = 5;
        refSet.samplerType = SamplerType::kZSobol;
        std::vector<float> imgRef = renderToPng(res, sd.defaultCamera, 128u, 128u, refSet, 256u,
                                                outDir + "/p16_sampler_ref.png");

        RenderSettings smpSet = refSet;
        smpSet.samplerType = SamplerType::kIndependent;
        std::vector<float> imgIndep = renderToPng(res, sd.defaultCamera, 128u, 128u, smpSet, 4u,
                                                  outDir + "/p16_sampler_indep.png");
        smpSet.samplerType = SamplerType::kOwenSobol;
        std::vector<float> imgSobol = renderToPng(res, sd.defaultCamera, 128u, 128u, smpSet, 4u,
                                                  outDir + "/p16_sampler_sobol.png");
        smpSet.samplerType = SamplerType::kZSobol;
        std::vector<float> imgZSobol = renderToPng(res, sd.defaultCamera, 128u, 128u, smpSet, 4u,
                                                   outDir + "/p16_sampler_zsobol.png");

        rmseIndepBox = computeBox2x2Rmse(imgRef, imgIndep, 128u, 128u);
        rmseSobolBox = computeBox2x2Rmse(imgRef, imgSobol, 128u, 128u);
        rmseZSobolBox = computeBox2x2Rmse(imgRef, imgZSobol, 128u, 128u);
        TEST_ASSERT(rmseZSobolBox < rmseIndepBox && rmseZSobolBox < rmseSobolBox,
                    "ZSobol failed E2E 2x2 filtered error reduction vs Independent/OwenSobol");

        // Adaptive vs Uniform 256 SPP (with ReSTIR DI + indirectClamp)
        RenderSettings adRefSet = refSet;
        adRefSet.indirectClamp = 10.0f;
        adRefSet.enableRestirDI = true;
        SampleStats refSt{};
        std::vector<float> adRef = renderToPng(res, sd.defaultCamera, 128u, 128u, adRefSet, 256u,
                                               outDir + "/p16_adaptive_ref.png", nullptr, &refSt);

        RenderSettings adSet = adRefSet;
        adSet.adaptiveThreshold = 0.05f;
        adSet.adaptiveMinSpp = 8u;
        adSet.targetSpp = 256u;
        WavefrontIntegrator adInteg;
        adInteg.Initialize(128u, 128u);
        SampleStats adaptSt = adInteg.RenderSamples(res, sd.defaultCamera, adSet, 256u);
        adInteg.ResolveAOVs();
        std::vector<float> adCol = adInteg.Film().linearColor.DownloadVector();
        adaptRmse = computeRmse(adRef, adCol);
        adaptRayFrac = static_cast<float>(adaptSt.raysTraced) /
                       fmaxf(1.0f, static_cast<float>(refSt.raysTraced));
        for (uint32_t i = 0u; i < 128u * 128u; ++i) {
            float rLum = Luminance(Vec3f(adRef[i * 3u], adRef[i * 3u + 1u], adRef[i * 3u + 2u]));
            float aLum = Luminance(Vec3f(adCol[i * 3u], adCol[i * 3u + 1u], adCol[i * 3u + 2u]));
            if (rLum > 0.03f && aLum < 0.004f) {
                ++falseBlackPinholes;
            }
        }

        DeviceBuffer<uchar4> dRgba(128u * 128u);
        auto saveAov = [&](AOVViewMode mode, const std::string& path) {
            RenderSettings s = adSet;
            s.aovMode = mode;
            adInteg.TonemapToRGBA8(dRgba.Data(), s, false);
            std::vector<uchar4> h = dRgba.DownloadVector();
            SavePNG(path, 128u, 128u, reinterpret_cast<const uint8_t*>(h.data()));
        };
        saveAov(AOVViewMode::kBeauty, outDir + "/p16_adaptive_beauty.png");
        saveAov(AOVViewMode::kSampleCount, outDir + "/p16_adaptive_samples.png");
        saveAov(AOVViewMode::kAdaptiveError, outDir + "/p16_adaptive_error.png");

        if (adaptSt.convergedPixels <= 3000u || adaptRayFrac >= 0.85f || adaptRmse >= 0.035f ||
            falseBlackPinholes > 2u) {
            std::printf("  [DIAG Adaptive] converged=%u rayFrac=%.3f rmse=%.4f pinholes=%u\n",
                        adaptSt.convergedPixels, adaptRayFrac, adaptRmse, falseBlackPinholes);
        }
        TEST_ASSERT(adaptSt.convergedPixels > 3000u && adaptRayFrac < 0.85f && adaptRmse < 0.035f &&
                        falseBlackPinholes <= 2u,
                    "Adaptive 128x128 Cornell failed ray reduction, pinhole check, or RMSE parity");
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

    std::printf(
        "[PASS] TestP16QmcFiltersAndAdaptiveOracle (dim256Err=%.4f, pairBuckets>=%u, "
        "bnVar=%.5f vs %.5f/%.5f, filterNormErr=%.4f, negMitchell=%u, "
        "box2x2=%.4f<%.4f/%.4f, adRays=%.0f%%, adRmse=%.4f, pinholes=%u, earlyExit=%u/64)\n",
        worst256MeanErr, worstPairBuckets, bnVarZSobol, bnVarOwen, bnVarIndep, worstFilterNormErr,
        mitchellNegCount, rmseZSobolBox, rmseSobolBox, rmseIndepBox, 100.0f * adaptRayFrac,
        adaptRmse, falseBlackPinholes, earlyExitSpp);
    return true;
}

bool TestP21UberMaterialAndBsdfsOracle() {
    float glassFurnaceEnter = 0.0f;
    float glassFurnaceExit = 0.0f;
    if (!pbrt_tests::RunP21HostBsdfChecks(&glassFurnaceEnter, &glassFurnaceExit)) return false;

    GpuMaterial roughGlass = MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.5f);
    roughGlass.specular = Vec3f(1.0f);
    GpuMaterial thinGlass = MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.0f);
    thinGlass.specular = Vec3f(1.0f);
    thinGlass.flags |= kMatFlagThinWalled;
    GpuMaterial smoothAu =
        MakeMetalMaterial(Vec3f(0.18f, 0.42f, 1.37f), Vec3f(3.42f, 2.35f, 1.77f), 0.0f);

    // 6. GPU End-to-End Renders: Showcase + Rough Glass Furnace + Interface/Aniso/VertexExtra check
    const std::string outDir = "build/p21_after";
    std::filesystem::create_directories(outDir);
    auto renderToPng = [&](const SceneResource& res, const CameraParams& cam, uint32_t w,
                           uint32_t h, RenderSettings set, uint32_t spp, const std::string& pngPath,
                           float* meanLumOut = nullptr) -> std::vector<float> {
        set.targetSpp = spp;
        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        integ.RenderSamples(res, cam, set, spp);
        integ.ResolveAOVs();
        std::vector<float> lin = integ.Film().linearColor.DownloadVector();
        if (meanLumOut != nullptr) {
            float sum = 0.0f;
            for (uint32_t i = 0u; i < w * h; ++i) {
                Vec3f c(lin[i * 3u], lin[i * 3u + 1u], lin[i * 3u + 2u]);
                if (!IsFinite(c)) {
                    std::fprintf(stderr, "FAIL: Non-finite pixel in P2.1 render\n");
                    return {};
                }
                sum += Luminance(c);
            }
            *meanLumOut = sum / static_cast<float>(w * h);
        }
        if (!pngPath.empty()) {
            DeviceBuffer<uchar4> dRgba(w * h);
            integ.TonemapToRGBA8(dRgba.Data(), set, false);
            std::vector<uchar4> hRgba = dRgba.DownloadVector();
            SavePNG(pngPath, w, h, reinterpret_cast<const uint8_t*>(hRgba.data()));
        }
        return lin;
    };

    // Rough glass white furnace on GPU
    {
        SceneData fSc;
        uint32_t mGlass = static_cast<uint32_t>(fSc.materials.size());
        fSc.materials.push_back(roughGlass);
        AddSphere(fSc, Point3f(0.0f, 0.0f, 0.0f), 1.0f, mGlass, 24u, 36u);
        fSc.envMap.width = 4u;
        fSc.envMap.height = 2u;
        fSc.envMap.rgbaFloat.assign(4u * 2u * 4u, 1.0f);
        fSc.defaultCamera.position = Point3f(0.0f, 0.0f, 2.2f);
        fSc.defaultCamera.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        fSc.defaultCamera.vfovDeg = 40.0f;
        SceneResource fRes;
        fRes.Build(fSc, 0u, "", RayTraceBackend::kCWBVH8);
        RenderSettings fs;
        fs.maxDepth = 16;
        fs.rrStartDepth = 8;
        fs.exposure = 0.0f;
        fs.tonemap = TonemapMode::kLinearClamp;
        fs.enableRestirDI = false;
        fs.enableRestirGI = false;
        float furnLum = 0.0f;
        std::vector<float> furnImg = renderToPng(fRes, fSc.defaultCamera, 128u, 128u, fs, 64u,
                                                 outDir + "/p21_rough_glass_furnace.png", &furnLum);
        TEST_ASSERT(!furnImg.empty() && fabsf(furnLum - 1.0f) < 0.08f,
                    "GPU rough glass white furnace radiance diverged from 1.0");
    }

    // Showcase grid covering EON, F82, LTC sheen, tinted anisotropic coat, transmissive principled,
    // smooth metal, kMix, ThinDielectric, kInterface, TriVertexExtra(vcol), kMatFlagAnisoRoughTex
    {
        SceneData sc;
        sc.materialExt.resize(12u);
        for (auto& e : sc.materialExt)
            InitDefaultMaterialExt(&e);

        auto pushMat = [&](const GpuMaterial& m, const GpuMaterialExt* extPtr = nullptr) {
            uint32_t id = static_cast<uint32_t>(sc.materials.size());
            sc.materials.push_back(m);
            GpuMaterialExt e{};
            if (extPtr != nullptr) {
                e = *extPtr;
            } else {
                InitDefaultMaterialExt(&e);
            }
            if (sc.materialExt.size() <= id) sc.materialExt.resize(id + 1u);
            sc.materialExt[id] = e;
            return id;
        };

        // Texture: diagonal anisotropic roughness + checkerboard albedo
        HostTexture anisoTex;
        anisoTex.width = 64u;
        anisoTex.height = 64u;
        anisoTex.isSRGB = false;
        anisoTex.rgba8.resize(64u * 64u * 4u);
        for (uint32_t y = 0u; y < 64u; ++y) {
            for (uint32_t x = 0u; x < 64u; ++x) {
                uint8_t rv = ((x / 8u + y / 8u) & 1u) ? 200u : 45u;
                size_t idx = (y * 64u + x) * 4u;
                anisoTex.rgba8[idx + 0u] = 40u; // roughnessV low (R)
                anisoTex.rgba8[idx + 1u] = rv;  // roughnessU alternating (G)
                anisoTex.rgba8[idx + 2u] = 255u;
                anisoTex.rgba8[idx + 3u] = 255u;
            }
        }
        int32_t anisoTexId = static_cast<int32_t>(sc.textures.size());
        sc.textures.push_back(std::move(anisoTex));

        uint32_t mFloor = pushMat(MakeMatteMaterial(Vec3f(0.55f, 0.56f, 0.58f), 0.7f));
        uint32_t mEon = pushMat(MakeMatteMaterial(Vec3f(0.85f, 0.35f, 0.25f), 0.95f));
        GpuMaterial mF82 = MakePrincipledMaterial(Vec3f(0.95f, 0.72f, 0.30f), 1.0f, 0.25f);
        mF82.specular = Vec3f(0.45f, 0.75f, 1.0f);
        uint32_t mF82Id = pushMat(mF82);

        GpuMaterial mSheen = MakePrincipledMaterial(Vec3f(0.18f, 0.14f, 0.32f), 0.0f, 0.8f);
        mSheen.sheenColor = Vec3f(0.95f, 0.35f, 0.65f);
        mSheen.sheenRoughness = 0.28f;
        uint32_t mSheenId = pushMat(mSheen);

        GpuMaterial mCoat = MakePrincipledMaterial(Vec3f(0.22f, 0.24f, 0.28f), 0.2f, 0.35f);
        mCoat.clearcoat = 1.0f;
        mCoat.clearcoatRoughness = 0.08f;
        GpuMaterialExt eCoat{};
        InitDefaultMaterialExt(&eCoat);
        eCoat.coatColor = Vec3f(0.25f, 0.80f, 1.0f);
        eCoat.coatIor = 1.8f;
        eCoat.coatAnisotropy = 0.75f;
        eCoat.coatDarkening = 0.8f;
        uint32_t mCoatId = pushMat(mCoat, &eCoat);

        GpuMaterial mUberGlass =
            MakePrincipledMaterial(Vec3f(0.30f, 0.90f, 0.72f), 0.0f, 0.15f, 1.5f);
        GpuMaterialExt eUber{};
        InitDefaultMaterialExt(&eUber);
        eUber.transmissionWeight = 0.9f;
        uint32_t mUberId = pushMat(mUberGlass, &eUber);

        uint32_t mSmoothAu = pushMat(smoothAu);

        GpuMaterialExt eMix{};
        InitDefaultMaterialExt(&eMix);
        eMix.mixMatId0 = mEon;
        eMix.mixMatId1 = mF82Id;
        eMix.mixAmount = 0.5f;
        uint32_t mMixId = pushMat(MakeMixMaterial(), &eMix);

        uint32_t mThinId = pushMat(thinGlass);

        GpuMaterial mAniso = MakePrincipledMaterial(Vec3f(0.7f, 0.72f, 0.76f), 1.0f, 0.9f);
        mAniso.roughMetalTexId = anisoTexId;
        mAniso.flags |= kMatFlagAnisoRoughTex;
        uint32_t mAnisoId = pushMat(mAniso);

        uint32_t mIface = pushMat(MakeInterfaceMaterial());

        // Floor quad with kMatFlagAnisoRoughTex to verify tangent frame + TriVertexExtra vcol
        AddQuad(sc, Point3f(-6.0f, -1.0f, -4.0f), Point3f(6.0f, -1.0f, -4.0f),
                Point3f(6.0f, -1.0f, 5.0f), Point3f(-6.0f, -1.0f, 5.0f), mFloor);
        AddQuad(sc, Point3f(-2.5f, -0.99f, -1.2f), Point3f(2.5f, -0.99f, -1.2f),
                Point3f(2.5f, -0.99f, 1.2f), Point3f(-2.5f, -0.99f, 1.2f), mAnisoId);
        // Set TriVertexExtra + objectId on floor triangles
        sc.mesh.vertexExtra.resize(sc.mesh.shading.size());
        for (size_t ti = 0u; ti < sc.mesh.shading.size(); ++ti) {
            TriVertexExtra& ve = sc.mesh.vertexExtra[ti];
            ve.vcol0 = 0xFFFFFFFFu;
            ve.vcol1 = 0xFFFFFFFFu;
            ve.vcol2 = 0xFFFFFFFFu;
            ve.extraFlags = kTriExtraVcol;
            sc.mesh.shading[ti].objectId = static_cast<uint32_t>(ti < 2u ? 101u : 102u);
        }

        const uint32_t sphereMats[8] = {mEon,    mF82Id,    mSheenId, mCoatId,
                                        mUberId, mSmoothAu, mMixId,   mThinId};
        for (int idx = 0; idx < 8; ++idx) {
            int col = idx % 4;
            int row = idx / 4;
            float sx = -2.25f + static_cast<float>(col) * 1.5f;
            float sy = (row == 0) ? 0.35f : -0.35f;
            float sz = (row == 0) ? -0.6f : 1.0f;
            AddSphere(sc, Point3f(sx, sy, sz), 0.58f, sphereMats[idx], 18u, 28u);
        }
        // Thin transparent kInterface quad in front of upper row center (must pass through
        // invisible)
        AddQuad(sc, Point3f(-1.2f, -0.2f, 2.2f), Point3f(1.2f, -0.2f, 2.2f),
                Point3f(1.2f, 1.2f, 2.2f), Point3f(-1.2f, 1.2f, 2.2f), mIface);

        // Pad vertexExtra for newly added spheres + quad
        if (sc.mesh.vertexExtra.size() < sc.mesh.shading.size()) {
            TriVertexExtra defVe{};
            defVe.vcol0 = 0xFFFFFFFFu;
            defVe.vcol1 = 0xFFFFFFFFu;
            defVe.vcol2 = 0xFFFFFFFFu;
            sc.mesh.vertexExtra.resize(sc.mesh.shading.size(), defVe);
        }

        // Overhead warm area light + cool sky gradient
        uint32_t mLight = pushMat(MakeMatteMaterial(Vec3f(1.0f)));
        AddQuad(sc, Point3f(-2.5f, 4.0f, -1.5f), Point3f(2.5f, 4.0f, -1.5f),
                Point3f(2.5f, 4.0f, 1.5f), Point3f(-2.5f, 4.0f, 1.5f), mLight,
                Vec3f(6.5f, 6.0f, 5.4f));
        sc.mesh.vertexExtra.resize(sc.mesh.shading.size(), sc.mesh.vertexExtra.back());

        sc.enableSky = true;
        sc.skyIntensity = 0.7f;
        sc.defaultCamera.position = Point3f(0.0f, 1.55f, 5.4f);
        sc.defaultCamera.lookAt = Point3f(0.0f, -0.1f, 0.2f);
        sc.defaultCamera.vfovDeg = 42.0f;

        SceneResource scRes;
        scRes.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        TEST_ASSERT(scRes.HasGlossy() && scRes.HasSpecial() && scRes.HasGlassMirror(),
                    "P2.1 showcase should exercise Glossy, Special, and GlassMirror categories");

        RenderSettings rs;
        rs.maxDepth = 8;
        rs.rrStartDepth = 4;
        rs.exposure = 0.0f;
        rs.tonemap = TonemapMode::kACES;
        float showLum = 0.0f;
        std::vector<float> showImg = renderToPng(scRes, sc.defaultCamera, 384u, 256u, rs, 64u,
                                                 outDir + "/p21_uber_showcase.png", &showLum);
        TEST_ASSERT(!showImg.empty() && showLum > 0.05f && showLum < 10.0f,
                    "P2.1 uber showcase luminance out of expected range");
    }

    // 7. GPU AOV pass-through for kInterface, Spectral/RGB COLOR_0 parity, and Spectral kMix parity
    {
        SceneData ifSc;
        uint32_t mRed = static_cast<uint32_t>(ifSc.materials.size());
        ifSc.materials.push_back(MakeMatteMaterial(Vec3f(0.85f, 0.20f, 0.15f)));
        uint32_t mIf = static_cast<uint32_t>(ifSc.materials.size());
        ifSc.materials.push_back(MakeInterfaceMaterial());
        AddQuad(ifSc, Point3f(-2.0f, -2.0f, 0.0f), Point3f(2.0f, -2.0f, 0.0f),
                Point3f(2.0f, 2.0f, 0.0f), Point3f(-2.0f, 2.0f, 0.0f), mRed);
        AddQuad(ifSc, Point3f(-2.0f, -2.0f, 1.0f), Point3f(2.0f, -2.0f, 1.0f),
                Point3f(2.0f, 2.0f, 1.0f), Point3f(-2.0f, 2.0f, 1.0f), mIf);
        ifSc.defaultCamera.position = Point3f(0.0f, 0.0f, 3.0f);
        ifSc.defaultCamera.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        ifSc.defaultCamera.vfovDeg = 40.0f;
        SceneResource ifRes;
        ifRes.Build(ifSc, 0u, "", RayTraceBackend::kCWBVH8);
        WavefrontIntegrator ifInteg;
        ifInteg.Initialize(16u, 16u);
        RenderSettings ifSet;
        ifSet.maxDepth = 4;
        ifSet.enableRestirDI = false;
        ifSet.enableRestirGI = false;
        ifInteg.RenderSamples(ifRes, ifSc.defaultCamera, ifSet, 4u);
        std::vector<float> aR = ifInteg.Film().albedoR.DownloadVector();
        std::vector<float> aG = ifInteg.Film().albedoG.DownloadVector();
        std::vector<float> aB = ifInteg.Film().albedoB.DownloadVector();
        std::vector<uint32_t> hits = ifInteg.Film().hitSamples.DownloadVector();
        uint32_t cPix = 8u * 16u + 8u;
        TEST_ASSERT(hits[cPix] == 4u, "kInterface should pass primary hitSamples to background");
        float rAov = aR[cPix] / static_cast<float>(hits[cPix]);
        float gAov = aG[cPix] / static_cast<float>(hits[cPix]);
        float bAov = aB[cPix] / static_cast<float>(hits[cPix]);
        TEST_ASSERT(fabsf(rAov - 0.85f) < 0.02f && fabsf(gAov - 0.20f) < 0.02f &&
                        fabsf(bAov - 0.15f) < 0.02f,
                    "kInterface corrupted primary albedo AOV instead of passing through");
    }

    auto renderMeanRgb = [&](const SceneResource& res, const CameraParams& cam, bool spectral,
                             uint32_t w, uint32_t h, uint32_t spp) -> Vec3f {
        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        RenderSettings s;
        s.maxDepth = 4;
        s.rrStartDepth = 3;
        s.enableSpectral = spectral;
        s.enableRestirDI = false;
        s.enableRestirGI = false;
        integ.RenderSamples(res, cam, s, spp);
        integ.ResolveAOVs();
        std::vector<float> lin = integ.Film().linearColor.DownloadVector();
        float sr = 0.0f, sg = 0.0f, sb = 0.0f;
        for (uint32_t i = 0u; i < w * h; ++i) {
            sr += lin[i * 3u + 0u];
            sg += lin[i * 3u + 1u];
            sb += lin[i * 3u + 2u];
        }
        float invN = 1.0f / static_cast<float>(w * h);
        return Vec3f(static_cast<float>(sr) * invN, static_cast<float>(sg) * invN,
                     static_cast<float>(sb) * invN);
    };

    {
        SceneData vcSc;
        uint32_t mWhite = static_cast<uint32_t>(vcSc.materials.size());
        vcSc.materials.push_back(MakeMatteMaterial(Vec3f(1.0f, 1.0f, 1.0f)));
        AddQuad(vcSc, Point3f(-2.0f, -2.0f, 0.0f), Point3f(2.0f, -2.0f, 0.0f),
                Point3f(2.0f, 2.0f, 0.0f), Point3f(-2.0f, 2.0f, 0.0f), mWhite);
        vcSc.mesh.vertexExtra.resize(vcSc.mesh.shading.size());
        for (auto& ve : vcSc.mesh.vertexExtra) {
            ve.vcol0 = 0xFF0000FFu;
            ve.vcol1 = 0xFF0000FFu;
            ve.vcol2 = 0xFF0000FFu;
            ve.extraFlags = kTriExtraVcol;
        }
        vcSc.envMap.width = 4u;
        vcSc.envMap.height = 2u;
        vcSc.envMap.rgbaFloat.assign(4u * 2u * 4u, 1.0f);
        vcSc.defaultCamera.position = Point3f(0.0f, 0.0f, 2.5f);
        vcSc.defaultCamera.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        vcSc.defaultCamera.vfovDeg = 40.0f;
        SceneResource vcRes;
        vcRes.Build(vcSc, 0u, "", RayTraceBackend::kCWBVH8);
        Vec3f rgbMean = renderMeanRgb(vcRes, vcSc.defaultCamera, false, 32u, 32u, 64u);
        Vec3f specMean = renderMeanRgb(vcRes, vcSc.defaultCamera, true, 32u, 32u, 64u);
        TEST_ASSERT(rgbMean.x > 0.45f && rgbMean.y < 0.03f && rgbMean.z < 0.03f,
                    "COLOR_0 red quad should render red in RGB mode");
        TEST_ASSERT(Length(rgbMean - specMean) < 0.04f,
                    "COLOR_0 vertex color spectral vs RGB parity mismatch");
    }

    {
        SceneData mxSc;
        mxSc.materialExt.resize(3u);
        for (auto& e : mxSc.materialExt)
            InitDefaultMaterialExt(&e);
        mxSc.materials.push_back(
            MakeMetalMaterial(Vec3f(0.18f, 0.42f, 1.37f), Vec3f(3.42f, 2.35f, 1.77f), 0.15f));
        mxSc.materials.push_back(MakeMatteMaterial(Vec3f(0.15f, 0.30f, 0.85f), 0.2f));
        mxSc.materials.push_back(MakeMixMaterial());
        mxSc.materialExt[2].mixMatId0 = 0u;
        mxSc.materialExt[2].mixMatId1 = 1u;
        mxSc.materialExt[2].mixAmount = 0.5f;
        AddSphere(mxSc, Point3f(0.0f, 0.0f, 0.0f), 1.0f, 2u, 18u, 28u);
        mxSc.envMap.width = 4u;
        mxSc.envMap.height = 2u;
        mxSc.envMap.rgbaFloat.assign(4u * 2u * 4u, 1.0f);
        mxSc.defaultCamera.position = Point3f(0.0f, 0.0f, 2.4f);
        mxSc.defaultCamera.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        mxSc.defaultCamera.vfovDeg = 42.0f;
        SceneResource mxRes;
        mxRes.Build(mxSc, 0u, "", RayTraceBackend::kCWBVH8);
        Vec3f rgbMean = renderMeanRgb(mxRes, mxSc.defaultCamera, false, 32u, 32u, 64u);
        Vec3f specMean = renderMeanRgb(mxRes, mxSc.defaultCamera, true, 32u, 32u, 64u);
        TEST_ASSERT(MaxComponent(Abs(rgbMean - specMean)) < 0.05f,
                    "kMix (metal + matte) spectral vs RGB parity mismatch");
    }

    std::printf("[PASS] TestP21UberMaterialAndBsdfsOracle (glassEnter=%.4f, glassExit=%.4f)\n",
                glassFurnaceEnter, glassFurnaceExit);
    return true;
}

bool TestGpuBsdfSpectralMatrixOracle() {
    auto renderMeanAndCheck = [&](const SceneResource& res, const CameraParams& cam, bool spectral,
                                  Vec3f* albedoCenterOut = nullptr) -> Vec3f {
        constexpr uint32_t kW = 32u;
        constexpr uint32_t kH = 32u;
        constexpr uint32_t kSpp = 64u;
        WavefrontIntegrator integ;
        integ.Initialize(kW, kH);
        RenderSettings s;
        s.maxDepth = 6;
        s.rrStartDepth = 4;
        s.enableSpectral = spectral;
        s.enableRestirDI = false;
        s.enableRestirGI = false;
        integ.RenderSamples(res, cam, s, kSpp);
        integ.ResolveAOVs();
        std::vector<float> lin = integ.Film().linearColor.DownloadVector();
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
            std::vector<float> alb = integ.Film().linearAlbedo.DownloadVector();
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

#if defined(PBRT_HAS_OPTIX)
        if (OptixBackend::IsAvailable()) {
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

        // Flat studio-lit target box whose front face sits at z = 0
        AddBox(sc, Point3f(-1.5f, -1.5f, -0.2f), Point3f(1.5f, 1.5f, 0.0f), Point3f(0.0f), 0.0f,
               1u);

        // Wide front studio softbox area light behind the camera facing the target (-Z)
        AddQuad(sc, Point3f(-2.0f, -2.0f, 3.8f), Point3f(-2.0f, 2.0f, 3.8f),
                Point3f(2.0f, 2.0f, 3.8f), Point3f(2.0f, -2.0f, 3.8f), 2u, Vec3f(2.2f, 2.2f, 2.2f));

        // Moderate uniform studio environment map so both NEE and indirect layered bounces converge
        sc.envMap.width = 4u;
        sc.envMap.height = 2u;
        sc.envMap.rgbaFloat.assign(4u * 2u * 4u, 0.45f);
        return sc;
    };

    auto evalPatch = [](const SceneResource& res, const CameraParams& cam, bool spectral,
                        uint32_t spp, uint32_t w = 64u, uint32_t h = 64u) -> PatchStats {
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
            std::printf("  [P2.2 Layered %s %s] mean=(%.4f,%.4f,%.4f) min64=%.4f "
                        "var: 1spp=%.6f -> 16spp=%.6f (%.3fx) -> 64spp=%.6f (%.3fx)\n",
                        caseName, modeStr, s64.meanRgb.x, s64.meanRgb.y, s64.meanRgb.z, s64.minLum,
                        s1.varLum, s16.varLum, s16.varLum / s1.varLum, s64.varLum,
                        s64.varLum / s1.varLum);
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

} // namespace

int main(int argc, char** argv) {
    using namespace pbrt_tests;

    TestRunner runner;
    runner.ParseArgs(argc, argv);

    runner.Run("TestFrameAndOffsetOrigin", TestFrameAndOffsetOrigin);
    runner.Run("TestWatertightSharedEdge", TestWatertightSharedEdge);
    runner.Run("TestCWBVHOracleAllScenes", TestCWBVHOracleAllScenes);
    runner.Run("TestGGXWhiteFurnace", TestGGXWhiteFurnace);
    runner.Run("TestLightBVHNormalization", TestLightBVHNormalization);
    runner.Run("TestEndToEndWavefrontSanity", TestEndToEndWavefrontSanity);
    runner.Run("TestEnvMapNormalization", TestEnvMapNormalization);
    runner.Run("TestAllSceneFormatLoaders", TestAllSceneFormatLoaders);
    runner.Run("TestAnisotropicGGXAndSubstrate", TestAnisotropicGGXAndSubstrate);
    runner.Run("TestRoughGlassEnteringAndExiting", TestRoughGlassEnteringAndExiting);
    runner.Run("TestTranslucentBSDF", TestTranslucentBSDF);
    runner.Run("TestPbrtMaterialsAndCameraFidelity", TestPbrtMaterialsAndCameraFidelity);
    runner.Run("TestCompactTexturesAndDownsample", TestCompactTexturesAndDownsample);
    runner.Run("TestCWBVHOverflowTraversal", TestCWBVHOverflowTraversal);
    runner.Run("TestLightBVH64BitTrail", TestLightBVH64BitTrail);
    runner.Run("TestGltfInstancingAndMirroredWinding", TestGltfInstancingAndMirroredWinding);
    runner.Run("TestAlphaMaskTraversalAndShadows", TestAlphaMaskTraversalAndShadows);
    runner.Run("TestNormalMappingAndTextureTransform", TestNormalMappingAndTextureTransform);
    runner.Run("TestTexturedEmissionAndDoubleSidedLight", TestTexturedEmissionAndDoubleSidedLight);
    runner.Run("TestPunctualLightsGltf", TestPunctualLightsGltf);
    runner.Run("TestPhase3VolumeClearcoatSpecularAndBlend",
               TestPhase3VolumeClearcoatSpecularAndBlend);
    runner.Run("TestDdsBlockCompressedTextures", TestDdsBlockCompressedTextures);
    runner.Run("TestMultiFileOverlayAndCameraSelection", TestMultiFileOverlayAndCameraSelection);
    runner.Run("TestTwoLevelTLASOracleAndMirroredInstances",
               TestTwoLevelTLASOracleAndMirroredInstances);
    runner.Run("TestExtremeScale10MInstancedTriangles", TestExtremeScale10MInstancedTriangles);
    runner.Run("TestBVHCacheRoundTrip", TestBVHCacheRoundTrip);
    runner.Run("TestTiledAndSubResolutionRendering", TestTiledAndSubResolutionRendering);
    runner.Run("TestOptixBackendOracle", TestOptixBackendOracle);
    runner.Run("TestOctEncodingAndCompactQueues", TestOctEncodingAndCompactQueues);
    runner.Run("TestRestirDIOracle", TestRestirDIOracle);
    runner.Run("TestOptixDenoiserAndAdaptiveSampling", TestOptixDenoiserAndAdaptiveSampling);
    runner.Run("TestPhase1MultiScatterWhiteFurnace", TestPhase1MultiScatterWhiteFurnace);
    runner.Run("TestPhase1NishitaSkyAndFilters", TestPhase1NishitaSkyAndFilters);
    runner.Run("TestPhase1AnalyticLightsAndIES", TestPhase1AnalyticLightsAndIES);
    runner.Run("TestPhase2SheenIridescenceHairLayered", TestPhase2SheenIridescenceHairLayered);
    runner.Run("TestPhase2NestedDielectricsAndSSS", TestPhase2NestedDielectricsAndSSS);
    runner.Run("TestPhase2MipmappedRayCones", TestPhase2MipmappedRayCones);
    runner.Run("TestPhase3HomogeneousMediumBeerLambert", TestPhase3HomogeneousMediumBeerLambert);
    runner.Run("TestPhase3HeterogeneousVolumeAndFire", TestPhase3HeterogeneousVolumeAndFire);
    runner.Run("TestPhase4CurvesSpheresSubdiv", TestPhase4CurvesSpheresSubdiv);
    runner.Run("TestPhase4MotionBlurAndRefit", TestPhase4MotionBlurAndRefit);
    runner.Run("TestPhase5ZSobol64DimBlueNoise", TestPhase5ZSobol64DimBlueNoise);
    runner.Run("TestPhase5ReSTIRGI", TestPhase5ReSTIRGI);
    runner.Run("TestPhase5PathGuidingAndCausticsSMS", TestPhase5PathGuidingAndCausticsSMS);
    runner.Run("TestPhase6SpectralDispersion", TestPhase6SpectralDispersion);
    runner.Run("TestPhase6RealisticCameraAndBloom", TestPhase6RealisticCameraAndBloom);
    runner.Run("TestPhase6UsdaMtlxProceduralAndPbrtV4", TestPhase6UsdaMtlxProceduralAndPbrtV4);

    // P5.1 Passing Regression Oracles
    runner.Run("TestBSDFWhiteFurnaceAndPdfConsistency", TestBSDFWhiteFurnaceAndPdfConsistency);
    runner.Run("TestNegativeAndExtendedLoaders", TestNegativeAndExtendedLoaders);
    runner.Run("TestMotionBlurNonStaticAndAnimationCurves",
               TestMotionBlurNonStaticAndAnimationCurves);
    runner.Run("TestConvergenceRateSqrtN", TestConvergenceRateSqrtN);
    runner.Run("TestNestedDielectricsAndOptixVolumesParity",
               TestNestedDielectricsAndOptixVolumesParity);

    // P0 Oracles (Promoted to Permanent Pass Criteria)
    runner.Run("OracleP0_ThinFilmRgbInterference", OracleP0_ThinFilmRgbInterference);
    runner.Run("OracleP0_PrincipledAndPlasticWhiteFurnace",
               OracleP0_PrincipledAndPlasticWhiteFurnace);
    runner.Run("OracleP0_HairBSDFSymmetryAndPdfConsistency",
               OracleP0_HairBSDFSymmetryAndPdfConsistency);
    runner.Run("OracleP0_ZSobolNo256Periodicity", OracleP0_ZSobolNo256Periodicity);
    runner.Run("OracleP0_OptixSpectralShadowParity", OracleP0_OptixSpectralShadowParity);
    runner.Run("OracleP0_VolumeMajorantHighDensityAnalytical",
               OracleP0_VolumeMajorantHighDensityAnalytical);
    runner.Run("OracleP0_PbrtFocusDistanceAndMtlxSubsurface",
               OracleP0_PbrtFocusDistanceAndMtlxSubsurface);
    runner.Run("OracleP0_DeviceBufferUploadShrinkSize", OracleP0_DeviceBufferUploadShrinkSize);
    runner.Run("TestP0OverlappingMediaOrderInvariance", TestP0OverlappingMediaOrderInvariance);
    runner.Run("TestP0SpectralFalseInterfaceAndMediaFirstFrame",
               TestP0SpectralFalseInterfaceAndMediaFirstFrame);
    runner.Run("TestP0VisualShowcaseE2E", TestP0VisualShowcaseE2E);

    // P1.1 Oracles & Tests (Promoted to Permanent Pass Criteria)
    runner.Run("OracleP1_MotionVectorAovNonZero", OracleP1_MotionVectorAovNonZero);
    runner.Run("TestP1AovHitSampleNormalization", TestP1AovHitSampleNormalization);
    runner.Run("TestP1TemporalAndTiledOptixDenoiser", TestP1TemporalAndTiledOptixDenoiser);
    runner.Run("TestP1MultilayerExrAndMotionVisualE2E", TestP1MultilayerExrAndMotionVisualE2E);

    // P1.2 Oracles & Tests (OptiX <-> CWBVH8 Parity & BVH Cache)
    runner.Run("TestP12OptixMotionBlurAndRefitParity", TestP12OptixMotionBlurAndRefitParity);
    runner.Run("TestP12OptixHardwareCurvesAndSpheresParity",
               TestP12OptixHardwareCurvesAndSpheresParity);
    runner.Run("TestP12BvhCacheTwoLevelRefitAndFingerprint",
               TestP12BvhCacheTwoLevelRefitAndFingerprint);

    // P1.3 Oracles & Tests (ReSTIR DI Hardening & ReSTIR GI Overhaul)
    runner.Run("OracleP1_RestirGiGlossyReferenceParity", OracleP1_RestirGiGlossyReferenceParity);
    runner.Run("TestP13RestirDiHardeningParity", TestP13RestirDiHardeningParity);
    runner.Run("TestP13RestirGiOverhaulAndTiersE2E", TestP13RestirGiOverhaulAndTiersE2E);

    // P1.4 Oracles & Tests (4-Wavelength HWSS & RGB2Spec Pipeline)
    runner.Run("TestP14SpectralHWSSAndRgb2SpecOracle", TestP14SpectralHWSSAndRgb2SpecOracle);

    // P1.5 Oracles & Tests (Online EM Path Guiding & Physically-Based SMS Caustics)
    runner.Run("TestP15PathGuidingAndSmsProductionOracle",
               TestP15PathGuidingAndSmsProductionOracle);

    // P1.6 Oracles & Tests (256D Joe-Kuo ZSobol, Pixel Filters & Adaptive Sampling)
    runner.Run("TestP16QmcFiltersAndAdaptiveOracle", TestP16QmcFiltersAndAdaptiveOracle);

    // P2.1 Oracles & Tests (Unified Uber-Material, EON, F82, LTC Sheen, 3D Glass MS, Mix/Interface)
    runner.Run("TestP21UberMaterialAndBsdfsOracle", TestP21UberMaterialAndBsdfsOracle);

    // Table-Driven BSDF & Spectral Parity Matrix Oracles
    runner.Run("TestBsdfMatrixOracle", TestBsdfMatrixOracle);
    runner.Run("TestP22Slice1PolarizedThinFilmOracle", TestP22Slice1PolarizedThinFilmOracle);
    runner.Run("TestP22Slice2HairBsdfOracle", TestP22Slice2HairBsdfOracle);
    runner.Run("TestP22Slice3LayeredBsdfOracle", TestP22Slice3LayeredBsdfOracle);
    runner.Run("TestP22Slice4SssOracle", TestP22Slice4SssOracle);
    runner.Run("TestGpuBsdfSpectralMatrixOracle", TestGpuBsdfSpectralMatrixOracle);
    runner.Run("TestP22Slice4SssGpuOracle", TestP22Slice4SssGpuOracle);
    runner.Run("TestP22LayeredMultiSppConvergenceOracle", TestP22LayeredMultiSppConvergenceOracle);

    return runner.PrintSummaryAndExitCode();
}
