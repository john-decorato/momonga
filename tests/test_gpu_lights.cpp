#include "test_gpu_helpers.hpp"
#include "test_harness.hpp"

#include "core/math.cuh"
#include "gpu/wavefront_integrator.hpp"
#include "lights/env_map.hpp"
#include "lights/ies_loader.hpp"
#include "lights/light_eval.cuh"
#include "lights/physical_sky.hpp"
#include "scene/builtin_scenes.hpp"
#include "scene/scene_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace pbrt_tests {

using namespace pbrt;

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
    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;
    WavefrontIntegrator sharedInteg;
    sharedInteg.Initialize(kW, kH);

    // Part A: Portal Light variance reduction (>= 2x lower) & unbiasedness + CWBVH8/OptiX parity.
    float portalUnbiasedRel = 0.0f;
    float portalVarRatio = 0.0f;
    float portalOxRel = 0.0f;
    {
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

        SceneResource resCw;
        resCw.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        float lumOffLow = 0.0f, lumOffHigh = 0.0f;
        std::vector<float> imgOffLow =
            RenderResourceLinear(sharedInteg, resCw, cam, set, 8u, &lumOffLow);
        std::vector<float> imgOffHigh =
            RenderResourceLinear(resCw, cam, set, 128u, 128u, 64u, &lumOffHigh);

        sc.portals.push_back(
            MakePortalLight(Point3f(-kHWin, 3.0f, -kHWin), Point3f(kHWin, 3.0f, -kHWin),
                            Point3f(kHWin, 3.0f, kHWin), Point3f(-kHWin, 3.0f, kHWin)));
        resCw.UpdateEnvironmentAndSky(sc);
        SceneResource resOnOx;
        resOnOx.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        float lumOnLow = 0.0f, lumOnHigh = 0.0f, lumOnOx = 0.0f;
        std::vector<float> imgOnLow =
            RenderResourceLinear(sharedInteg, resCw, cam, set, 8u, &lumOnLow);
        std::vector<float> imgOnHigh =
            RenderResourceLinear(sharedInteg, resCw, cam, set, 32u, &lumOnHigh);
        std::vector<float> imgOnOx =
            RenderResourceLinear(sharedInteg, resOnOx, cam, set, 32u, &lumOnOx);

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
        std::vector<float> imgCw =
            RenderResourceLinear(sharedInteg, resSkyCw, cam, set, 16u, &lumCw);
        std::vector<float> imgOx =
            RenderResourceLinear(sharedInteg, resSkyOx, cam, set, 16u, &lumOx);
        RenderSettings setSp = set;
        setSp.enableSpectral = true;
        std::vector<float> imgSp =
            RenderResourceLinear(sharedInteg, resSkyCw, cam, setSp, 16u, &lumSp);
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
            RenderResourceLinear(sharedInteg, resMultiCw, camSph, set, 16u, &mCw);
        std::vector<float> imgMOx =
            RenderResourceLinear(sharedInteg, resMultiOx, camSph, set, 16u, &mOx);
        std::vector<float> imgMSp =
            RenderResourceLinear(sharedInteg, resMultiCw, camSph, setSp, 16u, &mSp);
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
        scSky.physicalSky.width = 128u;
        scSky.physicalSky.height = 64u;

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
        std::vector<float> imgCw = RenderResourceLinear(sharedInteg, resCw, cam, set, 16u, &lumCw);
        std::vector<float> imgOx = RenderResourceLinear(sharedInteg, resOx, cam, set, 16u, &lumOx);
        RenderSettings setSp = set;
        setSp.enableSpectral = true;
        std::vector<float> imgSp =
            RenderResourceLinear(sharedInteg, resCw, cam, setSp, 16u, &lumSp);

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
        resCw.UpdateEnvironmentAndSky(scSkyBoost);
        float lumBoost = 0.0f;
        (void)RenderResourceLinear(sharedInteg, resCw, cam, set, 8u, &lumBoost);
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
        resCw.SetEnvMap(greenEnv, 1.0f, 0.0f);
        float lumGreen = 0.0f;
        std::vector<float> imgGreen =
            RenderResourceLinear(sharedInteg, resCw, cam, set, 8u, &lumGreen);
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
        scApOff.physicalSky.width = 128u;
        scApOff.physicalSky.height = 64u;

        SceneData scApOn = scApOff;
        scApOn.physicalSky.enableAerialPerspective = true;
        scApOn.physicalSky.aerialPerspectiveScale = 1.0f;

        CameraParams camDist;
        camDist.position = Point3f(0.0f, 10.0f, 0.0f);
        camDist.lookAt = Point3f(0.0f, 10.0f, -3500.0f);
        camDist.up = Vec3f(0.0f, 1.0f, 0.0f);
        camDist.vfovDeg = 35.0f;

        SceneResource resApCw, resApOnOx;
        resApCw.Build(scApOff, 0u, "", RayTraceBackend::kCWBVH8);
        float lumApOff = 0.0f, lumApOnCw = 0.0f, lumApOnOx = 0.0f;
        std::vector<float> imgApOff =
            RenderResourceLinear(sharedInteg, resApCw, camDist, set, 8u, &lumApOff);
        resApCw.UpdateEnvironmentAndSky(scApOn);
        resApOnOx.Build(scApOn, 0u, "", RayTraceBackend::kOptiX);
        std::vector<float> imgApOnCw =
            RenderResourceLinear(sharedInteg, resApCw, camDist, set, 8u, &lumApOnCw);
        std::vector<float> imgApOnOx =
            RenderResourceLinear(sharedInteg, resApOnOx, camDist, set, 8u, &lumApOnOx);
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

} // namespace pbrt_tests
