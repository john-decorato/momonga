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

bool TestP31ExtraPrimsAndVolScatterOracle() {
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
        std::vector<float> cwImg = RenderResourceLinear(cwRes, cam, kW, kH, kSpp, 4, &cwLum, false);
        TEST_ASSERT(!cwImg.empty() && cwLum > 0.10f, "CWBVH8 P3.1 mixed extra prim render failed");

        float spLum = 0.0f;
        std::vector<float> spImg = RenderResourceLinear(cwRes, cam, kW, kH, kSpp, 4, &spLum, true);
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
        std::vector<float> oxImg = RenderResourceLinear(oxRes, cam, kW, kH, kSpp, 4, &oxLum, false);
        TEST_ASSERT(!oxImg.empty() && oxLum > 0.10f, "OptiX P3.1 mixed extra prim render failed");
        mixedRmse = ComputeImageRmse(cwImg, oxImg);
        mixedSsim = ComputeImageSsim(cwImg, oxImg, true);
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
        std::vector<float> cwImg =
            RenderResourceLinear(cwRes, cam, kW, kH, kSpp, 4, &volCwLum, false);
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
        std::vector<float> oxImg =
            RenderResourceLinear(oxRes, cam, kW, kH, kSpp, 4, &volOxLum, false);
        TEST_ASSERT(!oxImg.empty() && volOxLum > 0.04f,
                    "Expected strong positive volumetric in-scattering in front of black extra "
                    "prims on OptiX");
        volRmse = ComputeImageRmse(cwImg, oxImg);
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
        std::vector<float> cwImg = RenderResourceLinear(cwRes, cam, kW, kH, kSpp, 3, &cwLum, false);
        TEST_ASSERT(!cwImg.empty() && cwLum > 0.05f, "2000 extra prims CWBVH8 render failed");

#if !defined(PBRT_HAS_OPTIX)
        TEST_ASSERT(false, "OptiX support is required for 2000-prim scaling sanity");
#else
        SceneResource oxRes;
        oxRes.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        float oxLum = 0.0f;
        std::vector<float> oxImg = RenderResourceLinear(oxRes, cam, kW, kH, kSpp, 3, &oxLum, false);
        TEST_ASSERT(!oxImg.empty() && oxLum > 0.05f, "2000 extra prims OptiX render failed");
        scaleRmse = ComputeImageRmse(cwImg, oxImg);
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
        sc.groupInstances.push_back(HostGroupInstance{
            3u, Mat4f::Identity(), kNoMaterialOverride, kVisAll, 0xFFFFFFFFu, {}});

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.10f, 4.35f);
        cam.lookAt = Point3f(0.0f, -0.08f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 36.0f;

        SceneResource cwRes;
        cwRes.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        std::vector<float> cwImg = RenderResourceLinear(cwRes, cam, kW, kH, kSpp, 4);
        TEST_ASSERT(!cwImg.empty(), "Subtest A CWBVH8 render failed");

        auto checkSubA = [&](const std::vector<float>& img, const char* tag) -> bool {
            Vec3f cRed = SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(-1.65f, 0.0f, 0.0f), 1);
            Vec3f cGreen =
                SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(-0.55f, 0.0f, 0.0f), 1);
            Vec3f cEm = SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(0.55f, 0.0f, 0.0f), 1);
            Vec3f cFloorUnderRed =
                SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(-1.65f, -0.60f, 0.35f), 1);
            Vec3f cFloorUnderEm =
                SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(0.55f, -0.60f, 0.35f), 1);
            Vec3f cAlphaOpaque =
                SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(1.65f - 0.22f, -0.22f, 0.0f), 0);
            Vec3f cAlphaClear =
                SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(1.65f - 0.22f, 0.22f, 0.0f), 0);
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
        std::vector<float> oxImg = RenderResourceLinear(oxRes, cam, kW, kH, kSpp, 4);
        TEST_ASSERT(!oxImg.empty(), "Subtest A OptiX render failed");
        TEST_ASSERT(checkSubA(oxImg, "OptiX"), "Subtest A OptiX behavioral check failed");
        subARmse = ComputeImageRmse(cwImg, oxImg);
        subASsim = ComputeImageSsim(cwImg, oxImg, true);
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
            Vec3f dirRed =
                SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(-1.4f, 0.85f, 0.38f), 1);
            Vec3f dirGreen =
                SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(0.0f, 0.85f, 0.38f), 1);
            Vec3f dirBlue =
                SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(1.4f, 0.85f, 0.38f), 1);
            Vec3f mirRed =
                SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(-1.4f, 0.85f, -3.2f), 1);
            Vec3f mirGreen =
                SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(0.0f, 0.85f, -3.2f), 1);
            Vec3f mirBlue =
                SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(1.4f, 0.85f, -3.2f), 1);
            Vec3f flRed = SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(-1.4f, 0.0f, 0.0f), 1);
            Vec3f flGreen = SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(0.0f, 0.0f, 0.0f), 1);
            Vec3f flBlue = SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(1.4f, 0.0f, 0.0f), 1);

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
        std::vector<float> cwImg = RenderResourceLinear(cwRes, cam, kW, kH, kSpp, 4);
        TEST_ASSERT(!cwImg.empty() && checkSubB(cwImg, "CWBVH8"),
                    "Subtest B CWBVH8 visibility mask check failed");

#if !defined(PBRT_HAS_OPTIX)
        TEST_ASSERT(false, "OptiX support is required for Subtest B parity");
#else
        SceneResource oxRes;
        oxRes.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        std::vector<float> oxImg = RenderResourceLinear(oxRes, cam, kW, kH, kSpp, 4);
        TEST_ASSERT(!oxImg.empty() && checkSubB(oxImg, "OptiX"),
                    "Subtest B OptiX visibility mask check failed");
        subBRmse = ComputeImageRmse(cwImg, oxImg);
        subBSsim = ComputeImageSsim(cwImg, oxImg, true);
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
            Vec3f dirSp =
                SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(-1.2f, 0.85f, 0.42f), 1);
            Vec3f mirSp =
                SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(-1.2f, 0.85f, -3.2f), 1);
            Vec3f flSp = SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(-1.2f, 0.0f, 0.0f), 1);

            Vec3f dirCyl =
                SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(0.0f, 0.85f, 0.36f), 1);
            Vec3f mirCyl =
                SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(0.0f, 0.85f, -3.2f), 1);
            Vec3f flCyl = SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(0.0f, 0.0f, 0.0f), 1);

            Vec3f dirCv = SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(1.2f, 0.85f, 0.32f), 1);
            Vec3f mirCv = SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(1.2f, 0.85f, -3.2f), 1);
            Vec3f flCv = SampleProjectedWorldRgb(img, kW, kH, cam, Point3f(1.2f, 0.0f, 0.0f), 1);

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
        std::vector<float> cwImg = RenderResourceLinear(cwRes, cam, kW, kH, kSpp, 4);
        TEST_ASSERT(!cwImg.empty() && checkSubB2(cwImg, "CWBVH8"),
                    "Subtest B2 CWBVH8 extra-prim visibility mask check failed");

#if !defined(PBRT_HAS_OPTIX)
        TEST_ASSERT(false, "OptiX support is required for Subtest B2 parity");
#else
        SceneResource oxRes;
        oxRes.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        std::vector<float> oxImg = RenderResourceLinear(oxRes, cam, kW, kH, kSpp, 4);
        TEST_ASSERT(!oxImg.empty() && checkSubB2(oxImg, "OptiX"),
                    "Subtest B2 OptiX extra-prim visibility mask check failed");
        subB2Rmse = ComputeImageRmse(cwImg, oxImg);
        subB2Ssim = ComputeImageSsim(cwImg, oxImg, true);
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

        std::vector<float> imgRefit = RenderResourceLinear(cwRefit, cam, kW, kH, kSpp, 3);
        std::vector<float> imgFresh = RenderResourceLinear(cwFresh, cam, kW, kH, kSpp, 3);
        TEST_ASSERT(!imgRefit.empty() && !imgFresh.empty(), "Subtest C render failed");
        refitCwRmse = ComputeImageRmse(imgRefit, imgFresh);
        refitCwSsim = ComputeImageSsim(imgRefit, imgFresh, true);
        TEST_ASSERT(refitCwRmse < 0.005f && refitCwSsim > 0.999f,
                    "GPU CWBVH8 refit disagreed with fresh CPU Embree CWBVH8");

#if !defined(PBRT_HAS_OPTIX)
        TEST_ASSERT(false, "OptiX support is required for Subtest C parity");
#else
        SceneResource oxFresh;
        oxFresh.Build(scDef, 0u, "", RayTraceBackend::kOptiX);
        std::vector<float> imgOx = RenderResourceLinear(oxFresh, cam, kW, kH, kSpp, 3);
        TEST_ASSERT(!imgOx.empty(), "Subtest C OptiX render failed");
        refitOxRmse = ComputeImageRmse(imgRefit, imgOx);
        refitOxSsim = ComputeImageSsim(imgRefit, imgOx, true);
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

        std::vector<float> imgEmbree = RenderResourceLinear(cwEmbree, cam, kW, kH, kSpp, 3);
        std::vector<float> imgLbvh = RenderResourceLinear(cwLbvh, cam, kW, kH, kSpp, 3);
        TEST_ASSERT(!imgEmbree.empty() && !imgLbvh.empty(), "Subtest D render failed");
        lbvhCwRmse = ComputeImageRmse(imgLbvh, imgEmbree);
        lbvhCwSsim = ComputeImageSsim(imgLbvh, imgEmbree, true);
        TEST_ASSERT(lbvhCwRmse < 0.005f && lbvhCwSsim > 0.999f,
                    "GPU LBVH/PLOC CWBVH8 disagreed with CPU Embree CWBVH8");

#if !defined(PBRT_HAS_OPTIX)
        TEST_ASSERT(false, "OptiX support is required for Subtest D parity");
#else
        SceneResource oxRef;
        oxRef.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        std::vector<float> imgOx = RenderResourceLinear(oxRef, cam, kW, kH, kSpp, 3);
        TEST_ASSERT(!imgOx.empty(), "Subtest D OptiX render failed");
        lbvhOxRmse = ComputeImageRmse(imgLbvh, imgOx);
        lbvhOxSsim = ComputeImageSsim(imgLbvh, imgOx, true);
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
        std::vector<float> imgReloaded = RenderResourceLinear(cwReloaded, cam, kW, kH, kSpp, 3);
        TEST_ASSERT(!imgReloaded.empty() && ComputeImageRmse(imgReloaded, imgEmbree) < 0.005f &&
                        ComputeImageSsim(imgReloaded, imgEmbree, true) > 0.999f,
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
    std::vector<float> imgBase = RenderResourceLinear(baseRes, cam, kW, kH, kSpp, 3, &baseLum);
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
    std::vector<float> imgCw = RenderResourceLinear(cwRes, cam, kW, kH, kSpp, 3, &subCwLum);
    TEST_ASSERT(!imgCw.empty(), "CWBVH8 subdivided/displaced render produced NaNs or failed");
    TEST_ASSERT(subCwLum > 0.05f,
                "Subdivided/displaced scene with refreshed area lights unexpectedly dark");

    const float baseVsSubSsim = ComputeImageSsim(imgCw, imgBase);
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
    std::vector<float> imgOx = RenderResourceLinear(oxRes, cam, kW, kH, kSpp, 3, &subOxLum);
    TEST_ASSERT(!imgOx.empty(), "OptiX subdivided/displaced render produced NaNs or failed");
    parityRmse = ComputeImageRmse(imgCw, imgOx);
    paritySsim = ComputeImageSsim(imgCw, imgOx);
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

    RenderSettings skinSettings = MakeTestRenderSettings(3);
    skinSettings.targetSpp = kSpp;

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

                bulge.posDeltas.emplace_back(0.12f * midBell * ca, 0.0f, 0.12f * midBell * sa);
                bulge.normalDeltas.emplace_back(0.0f, 0.15f * std::cos(vFrac * kPi), 0.0f);
                bulge.tangentDeltas.emplace_back(0.0f, 0.0f, 0.0f);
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
    const CameraParams& cylCam = baseCyl.ActiveCamera();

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
    std::vector<float> imgCwLbs = RenderResourceLinear(cwRes, cylCam, skinSettings, kW, kH, kSpp);
    TEST_ASSERT(!imgCwLbs.empty(), "CWBVH8 GPU LBS render failed or had NaNs");

    SceneData lbsOxScene = baseCyl;
    lbsOxScene.animation.skinningMode = SkinningMode::kLinearBlend;
    oxRes.SkinAndRefitMeshGPU(lbsOxScene, 1.0f);
    std::vector<float> imgOxLbs = RenderResourceLinear(oxRes, cylCam, skinSettings, kW, kH, kSpp);
    TEST_ASSERT(!imgOxLbs.empty(), "OptiX GPU LBS render failed or had NaNs");

    SceneData lbsCpuRef = baseCyl;
    lbsCpuRef.animation.skinningMode = SkinningMode::kLinearBlend;
    EvaluateSceneAnimation(&lbsCpuRef, 1.0f);
    SceneResource cwRefLbs;
    cwRefLbs.Build(lbsCpuRef, 0u, "", RayTraceBackend::kCWBVH8);
    std::vector<float> imgCwRefLbs =
        RenderResourceLinear(cwRefLbs, cylCam, skinSettings, kW, kH, kSpp);
    SceneResource oxRefLbs;
    oxRefLbs.Build(lbsCpuRef, 0u, "", RayTraceBackend::kOptiX);
    std::vector<float> imgOxRefLbs =
        RenderResourceLinear(oxRefLbs, cylCam, skinSettings, kW, kH, kSpp);

    const float lbsCwRmse = ComputeImageRmse(imgCwLbs, imgCwRefLbs);
    const float lbsCwSsim = ComputeImageSsim(imgCwLbs, imgCwRefLbs);
    const float lbsOxRmse = ComputeImageRmse(imgOxLbs, imgOxRefLbs);
    const float lbsOxSsim = ComputeImageSsim(imgOxLbs, imgOxRefLbs);
    TEST_ASSERT(lbsCwRmse < 0.002f && lbsCwSsim > 0.999f,
                "CWBVH8 GPU LBS skinning diverged from CPU reference");
    TEST_ASSERT(lbsOxRmse < 0.002f && lbsOxSsim > 0.999f,
                "OptiX GPU LBS skinning diverged from CPU reference");

    SceneData dqsCwScene = baseCyl;
    dqsCwScene.animation.skinningMode = SkinningMode::kDualQuaternion;
    cwRes.SkinAndRefitMeshGPU(dqsCwScene, 1.0f);
    std::vector<float> imgCwDqs = RenderResourceLinear(cwRes, cylCam, skinSettings, kW, kH, kSpp);
    TEST_ASSERT(!imgCwDqs.empty(), "CWBVH8 GPU DQS render failed or had NaNs");

    SceneData dqsOxScene = baseCyl;
    dqsOxScene.animation.skinningMode = SkinningMode::kDualQuaternion;
    oxRes.SkinAndRefitMeshGPU(dqsOxScene, 1.0f);
    std::vector<float> imgOxDqs = RenderResourceLinear(oxRes, cylCam, skinSettings, kW, kH, kSpp);
    TEST_ASSERT(!imgOxDqs.empty(), "OptiX GPU DQS render failed or had NaNs");

    SceneData dqsCpuRef = baseCyl;
    dqsCpuRef.animation.skinningMode = SkinningMode::kDualQuaternion;
    EvaluateSceneAnimation(&dqsCpuRef, 1.0f);
    SceneResource cwRefDqs;
    cwRefDqs.Build(dqsCpuRef, 0u, "", RayTraceBackend::kCWBVH8);
    std::vector<float> imgCwRefDqs =
        RenderResourceLinear(cwRefDqs, cylCam, skinSettings, kW, kH, kSpp);
    SceneResource oxRefDqs;
    oxRefDqs.Build(dqsCpuRef, 0u, "", RayTraceBackend::kOptiX);
    std::vector<float> imgOxRefDqs =
        RenderResourceLinear(oxRefDqs, cylCam, skinSettings, kW, kH, kSpp);

    const float dqsCwRmse = ComputeImageRmse(imgCwDqs, imgCwRefDqs);
    const float dqsCwSsim = ComputeImageSsim(imgCwDqs, imgCwRefDqs);
    const float dqsOxRmse = ComputeImageRmse(imgOxDqs, imgOxRefDqs);
    const float dqsOxSsim = ComputeImageSsim(imgOxDqs, imgOxRefDqs);
    TEST_ASSERT(dqsCwRmse < 0.002f && dqsCwSsim > 0.999f,
                "CWBVH8 GPU DQS skinning diverged from CPU reference");
    TEST_ASSERT(dqsOxRmse < 0.002f && dqsOxSsim > 0.999f,
                "OptiX GPU DQS skinning diverged from CPU reference");

    const float lbsVsDqsSsim = ComputeImageSsim(imgCwLbs, imgCwDqs);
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

    std::vector<float> imgPtrCw0 =
        RenderResourceLinear(ptrCwRes, ptrCam, skinSettings, kW, kH, kSpp);
    const Vec3f rgbCw0 = MeanImageRgb(imgPtrCw0);
    TEST_ASSERT(!imgPtrCw0.empty() && rgbCw0.x > 3.0f * rgbCw0.z,
                "Initial t=0 render should be red-dominated");

    SceneData ptrCwAnim = ptrScene;
    AnimEvalDirtyFlags dCw = ptrCwRes.SkinAndRefitMeshGPU(ptrCwAnim, 0.5f);
    TEST_ASSERT(dCw.lightsDirty && dCw.materialsDirty,
                "SkinAndRefitMeshGPU did not flag lightsDirty & materialsDirty");
    std::vector<float> imgPtrCw1 =
        RenderResourceLinear(ptrCwRes, ptrCam, skinSettings, kW, kH, kSpp);
    const Vec3f rgbCw1 = MeanImageRgb(imgPtrCw1);
    TEST_ASSERT(!imgPtrCw1.empty() && rgbCw1.z > 3.0f * rgbCw1.x && rgbCw1.z > 10.0f * rgbCw0.z,
                "Animated light intensity + material color did not update CWBVH8 render");

    SceneData ptrOxAnim = ptrScene;
    AnimEvalDirtyFlags dOx = ptrOxRes.SkinAndRefitMeshGPU(ptrOxAnim, 0.5f);
    TEST_ASSERT(dOx.lightsDirty && dOx.materialsDirty,
                "OptiX SkinAndRefitMeshGPU did not flag lightsDirty & materialsDirty");
    std::vector<float> imgPtrOx1 =
        RenderResourceLinear(ptrOxRes, ptrCam, skinSettings, kW, kH, kSpp);
    const Vec3f rgbOx1 = MeanImageRgb(imgPtrOx1);
    TEST_ASSERT(!imgPtrOx1.empty() && rgbOx1.z > 3.0f * rgbOx1.x && rgbOx1.z > 10.0f * rgbCw0.z,
                "Animated light intensity + material color did not update OptiX render");

    const float ptrParityRmse = ComputeImageRmse(imgPtrCw1, imgPtrOx1);
    const float ptrParitySsim = ComputeImageSsim(imgPtrCw1, imgPtrOx1);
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
