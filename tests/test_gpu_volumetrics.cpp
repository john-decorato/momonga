#include "test_gpu_helpers.hpp"
#include "test_harness.hpp"

#include "core/math.cuh"
#include "gpu/wavefront_integrator.hpp"
#include "materials/medium_stack.cuh"
#include "scene/builtin_scenes.hpp"
#include "scene/scene_loader.hpp"
#include "spectral/spectrum.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace pbrt_tests {

using namespace pbrt;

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

} // namespace pbrt_tests
