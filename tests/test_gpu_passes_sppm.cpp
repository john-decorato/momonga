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
        for (const auto& groupImg : groupsCw) {
            for (size_t i = 0u; i < sumCw.size(); ++i) {
                sumCw[i] += groupImg[i];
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
            for (const auto& groupImg : groupsOx) {
                for (size_t i = 0u; i < sumOx.size(); ++i) {
                    sumOx[i] += groupImg[i];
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

    double meanPt = 0.0;
    double meanSppmCw = 0.0;
    double meanSppmOx = 0.0;
    float cornellRelErr = 0.0f;
    float cornellOxErr = 0.0f;
    ObjectMaskMetrics goldCw{};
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
        goldCw = MeasureObjectMask(sppmCwRgb, ptRgb, ptObjIds, goldObjId, w, h);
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

            ObjectMaskMetrics goldOx =
                MeasureObjectMask(sppmOxRgb, ptRgb, ptObjIds, goldObjId, w, h);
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

    ObjectMaskMetrics pmCw{};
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

        pmCw = MeasureObjectMask(pmSppmCwRgb, pmPtRgb, pmObjIds, mMetal + 1u, 64u, 64u);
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
            ObjectMaskMetrics pmOx =
                MeasureObjectMask(pmSppmOxRgb, pmPtRgb, pmObjIds, mMetal + 1u, 64u, 64u);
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

} // namespace pbrt_tests
