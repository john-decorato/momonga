#include "test_gpu_helpers.hpp"
#include "test_harness.hpp"

#include "camera/realistic_camera.cuh"
#include "core/math.cuh"
#include "gpu/wavefront_integrator.hpp"
#include "scene/builtin_scenes.hpp"
#include "scene/scene_loader.hpp"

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

bool TestP25RealisticCameraAndModesGpuOracle() {
    using namespace pbrt;
    std::printf("Running TestP25RealisticCameraAndModesGpuOracle...\n");

    auto renderWithStats = [](const SceneResource& res, const CameraParams& cam,
                              const RenderSettings& set, uint32_t w, uint32_t h, uint32_t spp,
                              SampleStats* outStats) -> std::vector<float> {
        GpuRenderExtras extras{};
        extras.stats = outStats;
        extras.checkFinite = false;
        return RenderResourceLinear(res, cam, set, w, h, spp, nullptr, &extras);
    };

    auto roiHorizContrast = [&](const std::vector<float>& img, uint32_t w, uint32_t x0, uint32_t y0,
                                uint32_t x1, uint32_t y1) -> float {
        if (x1 <= x0 + 1u || y1 <= y0) return 0.0f;
        std::vector<float> colMean(x1 - x0, 0.0f);
        float invRows = 1.0f / static_cast<float>(y1 - y0);
        double meanAll = 0.0;
        for (uint32_t x = x0; x < x1; ++x) {
            double s = 0.0;
            for (uint32_t y = y0; y < y1; ++y) {
                s += static_cast<double>(PixelLuminance(img, w, x, y));
            }
            float cm = static_cast<float>(s) * invRows;
            colMean[x - x0] = cm;
            meanAll += static_cast<double>(cm);
        }
        meanAll /= static_cast<double>(colMean.size());
        double var = 0.0;
        for (float cm : colMean) {
            double d = static_cast<double>(cm) - meanAll;
            var += d * d;
        }
        return static_cast<float>(sqrt(var / static_cast<double>(colMean.size())));
    };

    RenderSettings baseSet;
    baseSet.maxDepth = 2;
    baseSet.samplerType = SamplerType::kZSobol;
    baseSet.pixelFilter = PixelFilterType::kBox;
    baseSet.filterRadius = 0.5f;

    float focusContrastRatio = 0.0f;
    {
        SceneData sc;
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        for (int s = -36; s < 36; ++s) {
            float x0 = static_cast<float>(s) * 0.005f;
            float x1 = x0 + 0.005f;
            Vec3f em = ((s & 1) == 0) ? Vec3f(2.0f) : Vec3f(0.02f);
            AddQuad(sc, Point3f(x0, -0.4f, 0.0f), Point3f(x1, -0.4f, 0.0f), Point3f(x1, 0.4f, 0.0f),
                    Point3f(x0, 0.4f, 0.0f), 0u, em);
        }
        SceneResource res;
        res.Build(sc, 0u, "", RayTraceBackend::kAuto);

        CameraParams camInFocus;
        camInFocus.type = CameraType::kRealistic;
        camInFocus.lensPresetId = 1u;
        camInFocus.position = Point3f(0.0f, 0.0f, 0.65f);
        camInFocus.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        camInFocus.up = Vec3f(0.0f, 1.0f, 0.0f);
        camInFocus.focalDistance = 0.65f;
        camInFocus.lensRadius = 0.007f;
        camInFocus.vignetteStrength = 0.0f;

        CameraParams camDefocus = camInFocus;
        camDefocus.focalDistance = 10.0f;

        constexpr uint32_t kW = 192u, kH = 64u, kSpp = 16u;
        RenderSettings set = baseSet;
        set.targetSpp = kSpp;
        std::vector<float> imgIn = renderWithStats(res, camInFocus, set, kW, kH, kSpp, nullptr);
        std::vector<float> imgOut = renderWithStats(res, camDefocus, set, kW, kH, kSpp, nullptr);

        float cIn = roiHorizContrast(imgIn, kW, 48u, 16u, 144u, 48u);
        float cOut = roiHorizContrast(imgOut, kW, 48u, 16u, 144u, 48u);
        focusContrastRatio = cIn / fmaxf(1e-5f, cOut);
        if (!(cIn > 0.20f && focusContrastRatio > 2.0f)) {
            std::printf("  [DIAG Focus] cIn=%.4f cOut=%.4f ratio=%.3f\n", cIn, cOut,
                        focusContrastRatio);
        }
        TEST_ASSERT(
            cIn > 0.20f && focusContrastRatio > 2.0f,
            "Realistic camera focused at target did not have higher contrast than defocused");
    }

    float natVigRatio = 0.0f;
    double realRayFraction = 1.0;
    {
        SceneData sc;
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(sc, Point3f(-25.0f, -25.0f, -2.0f), Point3f(25.0f, -25.0f, -2.0f),
                Point3f(25.0f, 25.0f, -2.0f), Point3f(-25.0f, 25.0f, -2.0f), 0u, Vec3f(1.5f));
        SceneResource res;
        res.Build(sc, 0u, "", RayTraceBackend::kAuto);

        CameraParams cam;
        cam.type = CameraType::kRealistic;
        cam.lensPresetId = 2u;
        cam.position = Point3f(0.0f, 0.0f, 0.0f);
        cam.lookAt = Point3f(0.0f, 0.0f, -1.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.focalDistance = 2.0f;
        cam.vignetteStrength = 0.0f;
        cam.apertureBlades = 6;

        constexpr uint32_t kW = 64u, kH = 48u, kSpp = 16u;
        RenderSettings set = baseSet;
        set.targetSpp = kSpp;
        SampleStats st{};
        std::vector<float> img = renderWithStats(res, cam, set, kW, kH, kSpp, &st);
        float centerLum = RoiMeanLuminance(img, kW, 26u, 18u, 38u, 30u);
        float cornerLum = RoiMeanLuminance(img, kW, 1u, 1u, 9u, 9u);
        natVigRatio = cornerLum / fmaxf(1e-5f, centerLum);
        uint64_t fullBudget = static_cast<uint64_t>(kW) * kH * kSpp;
        realRayFraction = static_cast<double>(st.raysTraced) / static_cast<double>(fullBudget);
        TEST_ASSERT(centerLum > 0.3f && natVigRatio < 0.80f,
                    "Realistic camera lacked natural optical vignetting when vignetteStrength==0");
        TEST_ASSERT(st.raysTraced < fullBudget,
                    "Realistic camera did not skip clipped zero-weight rays during compaction");
    }

    float flipSsim = 0.0f;
    float edgeDispSep = 0.0f;
    {
        SceneData sc;
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(sc, Point3f(-2.0f, -1.5f, 0.0f), Point3f(-0.05f, -1.5f, 0.0f),
                Point3f(-0.05f, 1.5f, 0.0f), Point3f(-2.0f, 1.5f, 0.0f), 0u,
                Vec3f(2.0f, 0.1f, 0.1f));
        AddQuad(sc, Point3f(0.05f, -1.5f, 0.0f), Point3f(2.0f, -1.5f, 0.0f),
                Point3f(2.0f, 1.5f, 0.0f), Point3f(0.05f, 1.5f, 0.0f), 0u, Vec3f(0.1f, 0.2f, 2.0f));
        SceneResource res;
        res.Build(sc, 0u, "", RayTraceBackend::kAuto);

        CameraParams camA;
        camA.type = CameraType::kRealistic;
        camA.lensPresetId = 1u;
        camA.position = Point3f(0.0f, 0.0f, 3.0f);
        camA.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        camA.up = Vec3f(0.0f, 1.0f, 0.0f);
        camA.focalDistance = 3.0f;
        camA.flipX = false;

        CameraParams camB = camA;
        camB.flipX = true;

        constexpr uint32_t kW = 48u, kH = 32u, kSpp = 64u;
        RenderSettings set = baseSet;
        set.targetSpp = kSpp;
        std::vector<float> imgA = renderWithStats(res, camA, set, kW, kH, kSpp, nullptr);
        std::vector<float> imgB = renderWithStats(res, camB, set, kW, kH, kSpp, nullptr);

        double muA = 0.0, muB = 0.0, unflippedDiff = 0.0;
        const size_t nPix = static_cast<size_t>(kW) * kH * 3u;
        for (uint32_t y = 0u; y < kH; ++y) {
            for (uint32_t x = 0u; x < kW; ++x) {
                uint32_t mx = kW - 1u - x;
                for (uint32_t c = 0u; c < 3u; ++c) {
                    double va = imgA[(static_cast<size_t>(y) * kW + x) * 3u + c];
                    double vbMir = imgB[(static_cast<size_t>(y) * kW + mx) * 3u + c];
                    double vbRaw = imgB[(static_cast<size_t>(y) * kW + x) * 3u + c];
                    muA += va;
                    muB += vbMir;
                    unflippedDiff += fabs(va - vbRaw);
                }
            }
        }
        muA /= static_cast<double>(nPix);
        muB /= static_cast<double>(nPix);
        double varA = 0.0, varB = 0.0, covAB = 0.0;
        for (uint32_t y = 0u; y < kH; ++y) {
            for (uint32_t x = 0u; x < kW; ++x) {
                uint32_t mx = kW - 1u - x;
                for (uint32_t c = 0u; c < 3u; ++c) {
                    double da = imgA[(static_cast<size_t>(y) * kW + x) * 3u + c] - muA;
                    double db = imgB[(static_cast<size_t>(y) * kW + mx) * 3u + c] - muB;
                    varA += da * da;
                    varB += db * db;
                    covAB += da * db;
                }
            }
        }
        varA /= static_cast<double>(nPix);
        varB /= static_cast<double>(nPix);
        covAB /= static_cast<double>(nPix);
        const double c1 = 0.0001;
        const double c2 = 0.0009;
        flipSsim = static_cast<float>(((2.0 * muA * muB + c1) * (2.0 * covAB + c2)) /
                                      ((muA * muA + muB * muB + c1) * (varA + varB + c2)));
        double meanUnflippedDiff = unflippedDiff / static_cast<double>(nPix);
        if (!(meanUnflippedDiff > 0.25 && flipSsim > 0.99f)) {
            std::printf("  [DIAG flipX] unflippedDiff=%.4f flipSsim=%.5f\n", meanUnflippedDiff,
                        flipSsim);
        }
        TEST_ASSERT(meanUnflippedDiff > 0.25 && flipSsim > 0.99f,
                    "Realistic camera flipX did not mirror image accurately");

        SceneData scDisp;
        scDisp.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(scDisp, Point3f(1.25f, -1.2f, 0.0f), Point3f(1.45f, -1.2f, 0.0f),
                Point3f(1.45f, 1.2f, 0.0f), Point3f(1.25f, 1.2f, 0.0f), 0u, Vec3f(4.0f));
        SceneResource resDisp;
        resDisp.Build(scDisp, 0u, "", RayTraceBackend::kAuto);
        CameraParams camDisp = camA;
        camDisp.lensPresetId = 2u;
        RenderSettings specSet = baseSet;
        specSet.enableSpectral = true;
        specSet.targetSpp = 64u;
        std::vector<float> imgSpec =
            renderWithStats(resDisp, camDisp, specSet, 96u, 48u, 64u, nullptr);
        double sumR = 0.0, sumB = 0.0, sumXR = 0.0, sumXB = 0.0;
        for (uint32_t y = 12u; y < 36u; ++y) {
            for (uint32_t x = 48u; x < 96u; ++x) {
                size_t idx = (static_cast<size_t>(y) * 96u + x) * 3u;
                double r = fmax(0.0, static_cast<double>(imgSpec[idx + 0u]));
                double b = fmax(0.0, static_cast<double>(imgSpec[idx + 2u]));
                sumR += r;
                sumB += b;
                sumXR += static_cast<double>(x) * r;
                sumXB += static_cast<double>(x) * b;
            }
        }
        TEST_ASSERT(sumR > 1.0 && sumB > 1.0, "Off-axis dispersion bar not visible");
        edgeDispSep = static_cast<float>(fabs((sumXR / sumR) - (sumXB / sumB)));
        if (edgeDispSep <= 0.05f) {
            std::printf("  [DIAG DispGPU] sumR=%.2f sumB=%.2f sep=%.4fpx\n", sumR, sumB,
                        edgeDispSep);
        }
        TEST_ASSERT(edgeDispSep > 0.05f,
                    "Realistic spectral camera did not separate R and B channels off-axis");
    }

    double fishRayFrac = 1.0;
    {
        SceneData sc;
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddBox(sc, Point3f(-10.0f, -10.0f, -10.0f), Point3f(10.0f, 10.0f, 10.0f), Point3f(0.0f),
               0.0f, 0u);
        sc.enableSky = false;
        AddQuad(sc, Point3f(-20.0f, -20.0f, -2.0f), Point3f(20.0f, -20.0f, -2.0f),
                Point3f(20.0f, 20.0f, -2.0f), Point3f(-20.0f, 20.0f, -2.0f), 0u, Vec3f(2.0f));
        SceneResource res;
        res.Build(sc, 0u, "", RayTraceBackend::kAuto);

        CameraParams cam;
        cam.type = CameraType::kFisheye;
        cam.fisheyeFovDeg = 180.0f;
        cam.position = Point3f(0.0f, 0.0f, 0.0f);
        cam.lookAt = Point3f(0.0f, 0.0f, -1.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);

        constexpr uint32_t kW = 64u, kH = 64u, kSpp = 4u;
        RenderSettings set = baseSet;
        set.targetSpp = kSpp;
        SampleStats st{};
        std::vector<float> img = renderWithStats(res, cam, set, kW, kH, kSpp, &st);

        float corner = PixelLuminance(img, kW, 1u, 1u) + PixelLuminance(img, kW, kW - 2u, 1u) +
                       PixelLuminance(img, kW, 1u, kH - 2u) +
                       PixelLuminance(img, kW, kW - 2u, kH - 2u);
        float center = PixelLuminance(img, kW, kW / 2u, kH / 2u);
        uint64_t fullBudget = static_cast<uint64_t>(kW) * kH * kSpp;
        fishRayFrac = static_cast<double>(st.raysTraced) / static_cast<double>(fullBudget);
        TEST_ASSERT(corner == 0.0f && center > 1.0f && fishRayFrac > 0.70 && fishRayFrac < 0.86,
                    "Fisheye camera did not clip corners or compact rays to pi/4 disk");
    }

    float odsParallaxPx = 0.0f;
    {
        SceneData sc;
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(sc, Point3f(-0.15f, -0.6f, -1.5f), Point3f(0.15f, -0.6f, -1.5f),
                Point3f(0.15f, 0.6f, -1.5f), Point3f(-0.15f, 0.6f, -1.5f), 0u, Vec3f(3.0f));
        SceneResource res;
        res.Build(sc, 0u, "", RayTraceBackend::kAuto);

        CameraParams camZero;
        camZero.type = CameraType::kSphericalStereo;
        camZero.interocularDist = 0.0f;
        camZero.position = Point3f(0.0f, 0.0f, 0.0f);
        camZero.lookAt = Point3f(0.0f, 0.0f, -1.0f);
        camZero.up = Vec3f(0.0f, 1.0f, 0.0f);

        constexpr uint32_t kW = 96u, kH = 64u, kSpp = 4u;
        RenderSettings set = baseSet;
        set.targetSpp = kSpp;
        std::vector<float> imgZero = renderWithStats(res, camZero, set, kW, kH, kSpp, nullptr);
        constexpr uint32_t kHalfH = kH / 2u;
        double diffZero = 0.0;
        for (uint32_t y = 0u; y < kHalfH; ++y) {
            for (uint32_t x = 0u; x < kW; ++x) {
                diffZero += fabs(PixelLuminance(imgZero, kW, x, y) -
                                 PixelLuminance(imgZero, kW, x, y + kHalfH));
            }
        }
        diffZero /= static_cast<double>(kW * kHalfH);
        TEST_ASSERT(diffZero < 0.02, "ODS with IPD=0 did not produce matching top/bottom halves");

        CameraParams camStereo = camZero;
        camStereo.interocularDist = 0.45f;
        std::vector<float> imgStereo = renderWithStats(res, camStereo, set, kW, kH, kSpp, nullptr);
        auto halfCentroidX = [&](uint32_t yStart, uint32_t yEnd) -> float {
            double sw = 0.0, sxw = 0.0;
            for (uint32_t y = yStart; y < yEnd; ++y) {
                for (uint32_t x = 0u; x < kW; ++x) {
                    double l = PixelLuminance(imgStereo, kW, x, y);
                    sw += l;
                    sxw += static_cast<double>(x) * l;
                }
            }
            return (sw > 1e-6) ? static_cast<float>(sxw / sw) : -1.0f;
        };
        float uLeft = halfCentroidX(0u, kH / 2u);
        float uRight = halfCentroidX(kH / 2u, kH);
        odsParallaxPx = uLeft - uRight;
        TEST_ASSERT(uLeft > 0.0f && uRight > 0.0f && odsParallaxPx > 2.0f,
                    "ODS stereo did not produce expected left-vs-right horizontal parallax");
    }

    float shiftDeltaPx = 0.0f;
    float tiltRatioFlip = 0.0f;
    float radialShiftPx = 0.0f;
    double catsEyeRayRatio = 1.0;
    float bokehPsfDelta = 0.0f;
    {
        SceneData scDot;
        scDot.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(scDot, Point3f(-0.15f, -0.15f, -2.0f), Point3f(0.15f, -0.15f, -2.0f),
                Point3f(0.15f, 0.15f, -2.0f), Point3f(-0.15f, 0.15f, -2.0f), 0u, Vec3f(4.0f));
        AddQuad(scDot, Point3f(0.60f, -0.15f, -2.0f), Point3f(0.85f, -0.15f, -2.0f),
                Point3f(0.85f, 0.15f, -2.0f), Point3f(0.60f, 0.15f, -2.0f), 0u, Vec3f(4.0f));
        SceneResource resDot;
        resDot.Build(scDot, 0u, "", RayTraceBackend::kAuto);

        CameraParams camBase;
        camBase.position = Point3f(0.0f, 0.0f, 0.0f);
        camBase.lookAt = Point3f(0.0f, 0.0f, -1.0f);
        camBase.up = Vec3f(0.0f, 1.0f, 0.0f);
        camBase.vfovDeg = 60.0f;

        constexpr uint32_t kW = 64u, kH = 64u, kSpp = 4u;
        RenderSettings set = baseSet;
        set.targetSpp = kSpp;

        auto centroidXRange = [&](const std::vector<float>& img, uint32_t x0, uint32_t x1) {
            double sw = 0.0, sxw = 0.0;
            for (uint32_t y = 20u; y < 44u; ++y) {
                for (uint32_t x = x0; x < x1; ++x) {
                    double l = PixelLuminance(img, kW, x, y);
                    sw += l;
                    sxw += static_cast<double>(x) * l;
                }
            }
            return (sw > 1e-6) ? static_cast<float>(sxw / sw) : -1.0f;
        };

        std::vector<float> imgPlain = renderWithStats(resDot, camBase, set, kW, kH, kSpp, nullptr);
        CameraParams camShift = camBase;
        camShift.shiftX = 0.4f;
        std::vector<float> imgShift = renderWithStats(resDot, camShift, set, kW, kH, kSpp, nullptr);
        float cPlain = centroidXRange(imgPlain, 0u, kW);
        float cShift = centroidXRange(imgShift, 0u, kW);
        shiftDeltaPx = cPlain - cShift;
        TEST_ASSERT(shiftDeltaPx > 6.0f,
                    "Camera shiftX did not shift projected image horizontally");

        CameraParams camDist = camBase;
        camDist.radialK1 = 0.5f;
        std::vector<float> imgDist = renderWithStats(resDot, camDist, set, kW, kH, kSpp, nullptr);
        float outerPlain = centroidXRange(imgPlain, 40u, kW);
        float outerDist = centroidXRange(imgDist, 40u, kW);
        radialShiftPx = outerPlain - outerDist;
        TEST_ASSERT(radialShiftPx > 2.0f, "Radial distortion k1 did not warp outer target inward");

        SceneData scTilt;
        scTilt.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        for (int s = 0; s < 36; ++s) {
            float xl0 = -1.80f + static_cast<float>(s) * 0.05f;
            float xl1 = xl0 + 0.05f;
            Vec3f emL = ((s & 1) == 0) ? Vec3f(2.5f) : Vec3f(0.02f);
            AddQuad(scTilt, Point3f(xl0, -1.2f, -1.4f), Point3f(xl1, -1.2f, -1.4f),
                    Point3f(xl1, 1.2f, -1.4f), Point3f(xl0, 1.2f, -1.4f), 0u, emL);

            float xr0 = 0.0f + static_cast<float>(s) * 0.13f;
            float xr1 = xr0 + 0.13f;
            Vec3f emR = ((s & 1) == 0) ? Vec3f(2.5f) : Vec3f(0.02f);
            AddQuad(scTilt, Point3f(xr0, -3.0f, -3.6f), Point3f(xr1, -3.0f, -3.6f),
                    Point3f(xr1, 3.0f, -3.6f), Point3f(xr0, 3.0f, -3.6f), 0u, emR);
        }
        SceneResource resTilt;
        resTilt.Build(scTilt, 0u, "", RayTraceBackend::kAuto);

        CameraParams camTiltPos = camBase;
        camTiltPos.vfovDeg = 55.0f;
        camTiltPos.lensRadius = 0.16f;
        camTiltPos.focalDistance = 2.1f;
        camTiltPos.tiltYDeg = 48.0f;

        CameraParams camTiltNeg = camTiltPos;
        camTiltNeg.tiltYDeg = -48.0f;

        RenderSettings tiltSet = baseSet;
        tiltSet.targetSpp = 16u;
        std::vector<float> imgTP =
            renderWithStats(resTilt, camTiltPos, tiltSet, 128u, 48u, 16u, nullptr);
        std::vector<float> imgTN =
            renderWithStats(resTilt, camTiltNeg, tiltSet, 128u, 48u, 16u, nullptr);
        float cPL = roiHorizContrast(imgTP, 128u, 12u, 12u, 52u, 36u);
        float cPR = roiHorizContrast(imgTP, 128u, 76u, 12u, 116u, 36u);
        float cNL = roiHorizContrast(imgTN, 128u, 12u, 12u, 52u, 36u);
        float cNR = roiHorizContrast(imgTN, 128u, 76u, 12u, 116u, 36u);
        float gainL = cNL / fmaxf(1e-5f, cPL);
        float gainR = cNR / fmaxf(1e-5f, cPR);
        tiltRatioFlip = fminf(gainL, gainR);
        TEST_ASSERT(
            cNL > 0.35f && cNR > 0.35f && tiltRatioFlip > 3.0f,
            "Scheimpflug tiltY did not align plane of sharp focus across near-left and far-right");

        SceneData scWall;
        scWall.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(scWall, Point3f(-20.0f, -20.0f, -2.0f), Point3f(20.0f, -20.0f, -2.0f),
                Point3f(20.0f, 20.0f, -2.0f), Point3f(-20.0f, 20.0f, -2.0f), 0u, Vec3f(1.5f));
        SceneResource resWall;
        resWall.Build(scWall, 0u, "", RayTraceBackend::kAuto);

        CameraParams camNoCat = camBase;
        camNoCat.lensRadius = 0.08f;
        camNoCat.focalDistance = 2.0f;
        camNoCat.catsEyeStrength = 0.0f;
        CameraParams camCat = camNoCat;
        camCat.catsEyeStrength = 0.85f;

        SampleStats stNoCat{}, stCat{};
        RenderSettings catSet = baseSet;
        catSet.targetSpp = 8u;
        std::vector<float> imgNoCat =
            renderWithStats(resWall, camNoCat, catSet, 64u, 64u, 8u, &stNoCat);
        std::vector<float> imgCat = renderWithStats(resWall, camCat, catSet, 64u, 64u, 8u, &stCat);
        catsEyeRayRatio = static_cast<double>(stCat.raysTraced) /
                          static_cast<double>(std::max<uint64_t>(1ull, stNoCat.raysTraced));
        float catCorner = RoiMeanLuminance(imgCat, 64u, 0u, 0u, 8u, 8u);
        float catCenter = RoiMeanLuminance(imgCat, 64u, 28u, 28u, 36u, 36u);
        TEST_ASSERT(catsEyeRayRatio < 0.88 && catCorner < 0.65f * catCenter,
                    "Cat's-eye vignetting did not clip off-axis aperture rays or darken corners");

        SceneData scBokeh;
        scBokeh.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(scBokeh, Point3f(-0.03f, -0.03f, -1.2f), Point3f(0.03f, -0.03f, -1.2f),
                Point3f(0.03f, 0.03f, -1.2f), Point3f(-0.03f, 0.03f, -1.2f), 0u, Vec3f(80.0f));
        SceneResource resBokeh;
        resBokeh.Build(scBokeh, 0u, "", RayTraceBackend::kAuto);

        auto makeQuadrantMask = [](bool topLeft) -> HostTexture {
            HostTexture t;
            t.width = 16u;
            t.height = 16u;
            t.rLinear.assign(16u * 16u, 0.0f);
            for (uint32_t y = 0u; y < 16u; ++y) {
                for (uint32_t x = 0u; x < 16u; ++x) {
                    bool inQuad = topLeft ? (x < 6u && y < 6u) : (x >= 10u && y >= 10u);
                    if (inQuad) t.rLinear[y * 16u + x] = 1.0f;
                }
            }
            return t;
        };

        CameraParams camBokehTL = camBase;
        camBokehTL.lensRadius = 0.22f;
        camBokehTL.focalDistance = 12.0f;
        camBokehTL.apertureMap = makeQuadrantMask(true);

        CameraParams camBokehBR = camBokehTL;
        camBokehBR.apertureMap = makeQuadrantMask(false);

        RenderSettings bokehSet = baseSet;
        bokehSet.targetSpp = 32u;
        std::vector<float> imgTL =
            renderWithStats(resBokeh, camBokehTL, bokehSet, 64u, 64u, 32u, nullptr);
        std::vector<float> imgBR =
            renderWithStats(resBokeh, camBokehBR, bokehSet, 64u, 64u, 32u, nullptr);

        auto psfCentroid = [&](const std::vector<float>& img) -> Vec2f {
            double sw = 0.0, sxw = 0.0, syw = 0.0;
            for (uint32_t y = 0u; y < 64u; ++y) {
                for (uint32_t x = 0u; x < 64u; ++x) {
                    double l = PixelLuminance(img, 64u, x, y);
                    sw += l;
                    sxw += static_cast<double>(x) * l;
                    syw += static_cast<double>(y) * l;
                }
            }
            return (sw > 1e-6) ? Vec2f(static_cast<float>(sxw / sw), static_cast<float>(syw / sw))
                               : Vec2f(-1.0f, -1.0f);
        };
        Vec2f cTL = psfCentroid(imgTL);
        Vec2f cBR = psfCentroid(imgBR);
        bokehPsfDelta = hypotf(cTL.x - cBR.x, cTL.y - cBR.y);
        TEST_ASSERT(cTL.x >= 0.0f && cBR.x >= 0.0f && bokehPsfDelta > 6.0f,
                    "Custom bokeh aperture map did not steer out-of-focus highlight PSF");
    }

    std::printf("[PASS] TestP25RealisticCameraAndModesGpuOracle (focusRatio=%.2fx natVig=%.3f "
                "realRays=%.3f flipSsim=%.4f edgeDisp=%.2fpx fishRays=%.3f odsPar=%.2fpx "
                "shift=%.2fpx tiltFlip=%.2fx radDist=%.2fpx catRays=%.3f bokehPsf=%.2fpx)\n",
                focusContrastRatio, natVigRatio, realRayFraction, flipSsim, edgeDispSep,
                fishRayFrac, odsParallaxPx, shiftDeltaPx, tiltRatioFlip, radialShiftPx,
                catsEyeRayRatio, bokehPsfDelta);
    return true;
}

bool TestP25RayDiffAndAnisoTex2DGradGpuOracle() {
    auto computeRmseAndSsim = [](const std::vector<float>& a, const std::vector<float>& b,
                                 float* outRmse, float* outSsim) {
        size_t n = a.size();
        double mse = 0.0;
        double meanA = 0.0;
        double meanB = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            double va = static_cast<double>(a[i]) / (1.0 + static_cast<double>(a[i]));
            double vb = static_cast<double>(b[i]) / (1.0 + static_cast<double>(b[i]));
            double d = va - vb;
            mse += d * d;
            meanA += va;
            meanB += vb;
        }
        double invN = 1.0 / static_cast<double>(std::max<size_t>(1u, n));
        meanA *= invN;
        meanB *= invN;
        double varA = 0.0;
        double varB = 0.0;
        double cov = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            double va = static_cast<double>(a[i]) / (1.0 + static_cast<double>(a[i])) - meanA;
            double vb = static_cast<double>(b[i]) / (1.0 + static_cast<double>(b[i])) - meanB;
            varA += va * va;
            varB += vb * vb;
            cov += va * vb;
        }
        varA *= invN;
        varB *= invN;
        cov *= invN;
        constexpr double c1 = 0.01 * 0.01;
        constexpr double c2 = 0.03 * 0.03;
        *outRmse = static_cast<float>(std::sqrt(mse * invN));
        *outSsim = static_cast<float>(((2.0 * meanA * meanB + c1) * (2.0 * cov + c2)) /
                                      ((meanA * meanA + meanB * meanB + c1) * (varA + varB + c2)));
    };

    auto makeStripeTex = [](uint32_t dim, uint32_t cycles, bool vertical) -> HostTexture {
        HostTexture tex;
        tex.width = dim;
        tex.height = dim;
        tex.rgbaLinear.resize(static_cast<size_t>(dim) * dim * 4u);
        for (uint32_t y = 0u; y < dim; ++y) {
            float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(dim);
            for (uint32_t x = 0u; x < dim; ++x) {
                float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(dim);
                float coord = vertical ? u : v;
                int band = static_cast<int>(floorf(coord * static_cast<float>(cycles) * 2.0f));
                float val = (band & 1) ? 0.88f : 0.12f;
                size_t idx = (static_cast<size_t>(y) * dim + x) * 4u;
                tex.rgbaLinear[idx + 0u] = val;
                tex.rgbaLinear[idx + 1u] = val;
                tex.rgbaLinear[idx + 2u] = val;
                tex.rgbaLinear[idx + 3u] = 1.0f;
            }
        }
        return tex;
    };

    auto roiStdDev = [](const std::vector<float>& img, uint32_t w, uint32_t x0, uint32_t y0,
                        uint32_t x1, uint32_t y1, float* meanOut) -> float {
        Vec3f meanRgb(0.0f);
        float lumVar = 0.0f;
        RoiMeanAndVariance(img, w, x0, y0, x1, y1, &meanRgb, &lumVar);
        if (meanOut != nullptr) *meanOut = Luminance(meanRgb);
        return std::sqrt(lumVar);
    };

    float anisoSharpLeft = 0.0f;
    float anisoSmoothRight = 0.0f;
    float anisoOxRmse = 0.0f;
    float anisoOxSsim = 0.0f;
    {
        SceneData sc;
        sc.textures.push_back(makeStripeTex(512u, 16u, true));
        sc.textures.push_back(makeStripeTex(512u, 128u, false));

        GpuMaterial mLeft = MakeMatteMaterial(Vec3f(1.0f));
        mLeft.albedoTexId = 0;
        sc.materials.push_back(mLeft);

        GpuMaterial mRight = MakeMatteMaterial(Vec3f(1.0f));
        mRight.albedoTexId = 1;
        sc.materials.push_back(mRight);

        AddTexturedQuad(sc, Point3f(-4.0f, 0.0f, 2.0f), Point3f(0.0f, 0.0f, 2.0f),
                        Point3f(0.0f, 0.0f, -18.0f), Point3f(-4.0f, 0.0f, -18.0f),
                        Vec2f(0.0f, 0.0f), Vec2f(1.0f, 0.0f), Vec2f(1.0f, 5.0f), Vec2f(0.0f, 5.0f),
                        0u);
        AddTexturedQuad(sc, Point3f(0.0f, 0.0f, 2.0f), Point3f(4.0f, 0.0f, 2.0f),
                        Point3f(4.0f, 0.0f, -18.0f), Point3f(0.0f, 0.0f, -18.0f), Vec2f(0.0f, 0.0f),
                        Vec2f(1.0f, 0.0f), Vec2f(1.0f, 5.0f), Vec2f(0.0f, 5.0f), 1u);

        GpuPunctualLight sun{};
        sun.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
        sun.direction = Vec3f(0.0f, -1.0f, 0.0f);
        sun.colorIntensity = Vec3f(kPi);
        sc.punctualLights.push_back(sun);

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.70f, 2.0f);
        cam.lookAt = Point3f(0.0f, 0.0f, -3.5f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 42.0f;

        SceneResource resCw, resOx;
        resCw.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        resOx.Build(sc, 0u, "", RayTraceBackend::kOptiX);

        RenderSettings set;
        set.maxDepth = 1;
        set.pixelFilter = PixelFilterType::kBox;
        set.filterRadius = 0.5f;
        set.targetSpp = 16u;

        constexpr uint32_t kW = 128u;
        constexpr uint32_t kH = 96u;
        std::vector<float> imgCw = RenderResourceLinear(resCw, cam, set, kW, kH, 16u);
        std::vector<float> imgOx = RenderResourceLinear(resOx, cam, set, kW, kH, 16u);
        TEST_ASSERT(!imgCw.empty() && !imgOx.empty(), "Grazing anisotropic render non-finite");

        float meanL = 0.0f;
        float meanR = 0.0f;
        anisoSharpLeft = roiStdDev(imgCw, kW, 16u, 46u, 56u, 62u, &meanL);
        anisoSmoothRight = roiStdDev(imgCw, kW, 72u, 46u, 112u, 62u, &meanR);
        computeRmseAndSsim(imgCw, imgOx, &anisoOxRmse, &anisoOxSsim);

        TEST_ASSERT(anisoSharpLeft > 0.18f && anisoSmoothRight < 0.04f &&
                        anisoSharpLeft > 5.0f * anisoSmoothRight && fabsf(meanR - 0.50f) < 0.05f,
                    "Anisotropic tex2DGrad failed grazing sharpness vs along-view anti-aliasing");
        TEST_ASSERT(anisoOxRmse < 0.015f && anisoOxSsim > 0.99f,
                    "OptiX vs CWBVH8 parity failed on grazing anisotropic textured plane");
    }

    float mirSharpLeft = 0.0f;
    float mirSmoothRight = 0.0f;
    float mirOxRmse = 0.0f;
    float mirOxSsim = 0.0f;
    {
        SceneData sc;
        sc.textures.push_back(makeStripeTex(512u, 16u, true));
        sc.textures.push_back(makeStripeTex(512u, 128u, false));

        GpuMaterial mLeft = MakeMatteMaterial(Vec3f(1.0f));
        mLeft.albedoTexId = 0;
        sc.materials.push_back(mLeft);

        GpuMaterial mRight = MakeMatteMaterial(Vec3f(1.0f));
        mRight.albedoTexId = 1;
        sc.materials.push_back(mRight);

        sc.materials.push_back(MakeMirrorMaterial(Vec3f(1.0f)));

        AddTexturedQuad(sc, Point3f(-4.0f, 0.0f, 18.5f), Point3f(0.0f, 0.0f, 18.5f),
                        Point3f(0.0f, 0.0f, -1.5f), Point3f(-4.0f, 0.0f, -1.5f), Vec2f(0.0f, 5.0f),
                        Vec2f(1.0f, 5.0f), Vec2f(1.0f, 0.0f), Vec2f(0.0f, 0.0f), 0u);
        AddTexturedQuad(sc, Point3f(0.0f, 0.0f, 18.5f), Point3f(4.0f, 0.0f, 18.5f),
                        Point3f(4.0f, 0.0f, -1.5f), Point3f(0.0f, 0.0f, -1.5f), Vec2f(0.0f, 5.0f),
                        Vec2f(1.0f, 5.0f), Vec2f(1.0f, 0.0f), Vec2f(0.0f, 0.0f), 1u);

        AddQuad(sc, Point3f(-5.0f, 0.0f, -1.5f), Point3f(5.0f, 0.0f, -1.5f),
                Point3f(5.0f, 3.0f, -1.5f), Point3f(-5.0f, 3.0f, -1.5f), 2u);

        GpuPunctualLight sun{};
        sun.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
        sun.direction = Vec3f(0.0f, -1.0f, 0.0f);
        sun.colorIntensity = Vec3f(kPi);
        sc.punctualLights.push_back(sun);

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.70f, 0.5f);
        cam.lookAt = Point3f(0.0f, 0.35f, -1.5f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 42.0f;

        SceneResource resCw, resOx;
        resCw.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        resOx.Build(sc, 0u, "", RayTraceBackend::kOptiX);

        RenderSettings set;
        set.maxDepth = 3;
        set.pixelFilter = PixelFilterType::kBox;
        set.filterRadius = 0.5f;
        set.targetSpp = 16u;

        constexpr uint32_t kW = 128u;
        constexpr uint32_t kH = 96u;
        std::vector<float> imgCw = RenderResourceLinear(resCw, cam, set, kW, kH, 16u);
        std::vector<float> imgOx = RenderResourceLinear(resOx, cam, set, kW, kH, 16u);
        TEST_ASSERT(!imgCw.empty() && !imgOx.empty(), "Mirror-reflected grazing render non-finite");

        float meanL = 0.0f;
        float meanR = 0.0f;
        mirSharpLeft = roiStdDev(imgCw, kW, 16u, 46u, 56u, 62u, &meanL);
        mirSmoothRight = roiStdDev(imgCw, kW, 72u, 46u, 112u, 62u, &meanR);
        computeRmseAndSsim(imgCw, imgOx, &mirOxRmse, &mirOxSsim);

        TEST_ASSERT(mirSharpLeft > 0.15f && mirSmoothRight < 0.04f &&
                        mirSharpLeft > 4.0f * mirSmoothRight && fabsf(meanR - 0.50f) < 0.06f,
                    "Mirror-reflected grazing plane did not propagate anisotropic RayDifferential");
        TEST_ASSERT(mirOxRmse < 0.015f && mirOxSsim > 0.99f,
                    "OptiX vs CWBVH8 parity failed on mirror-reflected grazing textured plane");
    }

    float orthoStd = 0.0f;
    float orthoMean = 0.0f;
    float orthoOxRmse = 0.0f;
    {
        SceneData sc;
        sc.textures.push_back(
            MakeCheckerTexture(512u, 512u, Vec3f(0.10f), Vec3f(0.90f), 128.0f, 128.0f));
        GpuMaterial mChk = MakeMatteMaterial(Vec3f(1.0f));
        mChk.albedoTexId = 0;
        sc.materials.push_back(mChk);

        AddTexturedQuad(sc, Point3f(-2.0f, -2.0f, 0.0f), Point3f(2.0f, -2.0f, 0.0f),
                        Point3f(2.0f, 2.0f, 0.0f), Point3f(-2.0f, 2.0f, 0.0f), Vec2f(0.0f, 0.0f),
                        Vec2f(1.0f, 0.0f), Vec2f(1.0f, 1.0f), Vec2f(0.0f, 1.0f), 0u);

        GpuPunctualLight frontLight{};
        frontLight.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
        frontLight.direction = Vec3f(0.0f, 0.0f, -1.0f);
        frontLight.colorIntensity = Vec3f(kPi);
        sc.punctualLights.push_back(frontLight);

        CameraParams cam;
        cam.type = CameraType::kOrthographic;
        cam.position = Point3f(0.0f, 0.0f, 3.0f);
        cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.hasScreenWindow = true;
        cam.screenWindow[0] = -2.0f;
        cam.screenWindow[1] = 2.0f;
        cam.screenWindow[2] = -2.0f;
        cam.screenWindow[3] = 2.0f;

        SceneResource resCw, resOx;
        resCw.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        resOx.Build(sc, 0u, "", RayTraceBackend::kOptiX);

        RenderSettings set;
        set.maxDepth = 1;
        set.pixelFilter = PixelFilterType::kBox;
        set.filterRadius = 0.5f;
        set.targetSpp = 1u;

        std::vector<float> imgCw = RenderResourceLinear(resCw, cam, set, 64u, 64u, 1u);
        std::vector<float> imgOx = RenderResourceLinear(resOx, cam, set, 64u, 64u, 1u);
        TEST_ASSERT(!imgCw.empty() && !imgOx.empty(), "Orthographic mip render non-finite");

        orthoStd = roiStdDev(imgCw, 64u, 8u, 8u, 56u, 56u, &orthoMean);
        float orthoSsim = 0.0f;
        computeRmseAndSsim(imgCw, imgOx, &orthoOxRmse, &orthoSsim);
        TEST_ASSERT(orthoStd < 0.03f && fabsf(orthoMean - 0.50f) < 0.03f && orthoOxRmse < 0.015f,
                    "Orthographic camera RayDifferential did not mip-filter high-freq checker");
    }

    float realOxRmse = 0.0f;
    float realOxSsim = 0.0f;
    float envOxRmse = 0.0f;
    float envOxSsim = 0.0f;
    {
        SceneData sc;
        sc.textures.push_back(MakeCheckerTexture(256u, 256u, Vec3f(0.20f, 0.35f, 0.75f),
                                                 Vec3f(0.85f, 0.75f, 0.25f), 16.0f, 16.0f));
        GpuMaterial mTex = MakeMatteMaterial(Vec3f(1.0f));
        mTex.albedoTexId = 0;
        sc.materials.push_back(mTex);

        AddTexturedQuad(sc, Point3f(-4.0f, -2.0f, -4.0f), Point3f(4.0f, -2.0f, -4.0f),
                        Point3f(4.0f, 4.0f, -4.0f), Point3f(-4.0f, 4.0f, -4.0f), Vec2f(0.0f, 0.0f),
                        Vec2f(2.0f, 0.0f), Vec2f(2.0f, 2.0f), Vec2f(0.0f, 2.0f), 0u);
        AddTexturedQuad(sc, Point3f(4.0f, -2.0f, 4.0f), Point3f(-4.0f, -2.0f, 4.0f),
                        Point3f(-4.0f, 4.0f, 4.0f), Point3f(4.0f, 4.0f, 4.0f), Vec2f(0.0f, 0.0f),
                        Vec2f(2.0f, 0.0f), Vec2f(2.0f, 2.0f), Vec2f(0.0f, 2.0f), 0u);
        AddTexturedQuad(sc, Point3f(-4.0f, -2.0f, 4.0f), Point3f(-4.0f, -2.0f, -4.0f),
                        Point3f(-4.0f, 4.0f, -4.0f), Point3f(-4.0f, 4.0f, 4.0f), Vec2f(0.0f, 0.0f),
                        Vec2f(2.0f, 0.0f), Vec2f(2.0f, 2.0f), Vec2f(0.0f, 2.0f), 0u);
        AddTexturedQuad(sc, Point3f(4.0f, -2.0f, -4.0f), Point3f(4.0f, -2.0f, 4.0f),
                        Point3f(4.0f, 4.0f, 4.0f), Point3f(4.0f, 4.0f, -4.0f), Vec2f(0.0f, 0.0f),
                        Vec2f(2.0f, 0.0f), Vec2f(2.0f, 2.0f), Vec2f(0.0f, 2.0f), 0u);
        AddTexturedQuad(sc, Point3f(-4.0f, -2.0f, 4.0f), Point3f(4.0f, -2.0f, 4.0f),
                        Point3f(4.0f, -2.0f, -4.0f), Point3f(-4.0f, -2.0f, -4.0f),
                        Vec2f(0.0f, 0.0f), Vec2f(2.0f, 0.0f), Vec2f(2.0f, 2.0f), Vec2f(0.0f, 2.0f),
                        0u);

        GpuPunctualLight pt{};
        pt.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        pt.position = Point3f(0.0f, 2.0f, 0.0f);
        pt.colorIntensity = Vec3f(45.0f);
        sc.punctualLights.push_back(pt);

        SceneResource resCw, resOx;
        resCw.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        resOx.Build(sc, 0u, "", RayTraceBackend::kOptiX);

        RenderSettings set;
        set.maxDepth = 2;
        set.targetSpp = 16u;

        CameraParams camReal;
        camReal.type = CameraType::kRealistic;
        camReal.lensPresetId = 1u;
        camReal.position = Point3f(0.0f, 0.5f, 1.5f);
        camReal.lookAt = Point3f(0.0f, 0.5f, -4.0f);
        camReal.up = Vec3f(0.0f, 1.0f, 0.0f);
        camReal.focalDistance = 5.5f;
        camReal.lensRadius = 0.008f;

        std::vector<float> realCw = RenderResourceLinear(resCw, camReal, set, 64u, 64u, 16u);
        std::vector<float> realOx = RenderResourceLinear(resOx, camReal, set, 64u, 64u, 16u);
        TEST_ASSERT(!realCw.empty() && !realOx.empty(), "Realistic camera RayDiff non-finite");
        float realMean = 0.0f;
        roiStdDev(realCw, 64u, 8u, 8u, 56u, 56u, &realMean);
        computeRmseAndSsim(realCw, realOx, &realOxRmse, &realOxSsim);
        TEST_ASSERT(realMean > 0.05f && realOxRmse < 0.025f && realOxSsim > 0.98f,
                    "Realistic camera RayDifferential parity or exposure failed");

        CameraParams camEnv;
        camEnv.type = CameraType::kEnvironment;
        camEnv.position = Point3f(0.0f, 0.5f, 0.0f);
        camEnv.lookAt = Point3f(0.0f, 0.5f, -1.0f);
        camEnv.up = Vec3f(0.0f, 1.0f, 0.0f);

        std::vector<float> envCw = RenderResourceLinear(resCw, camEnv, set, 64u, 32u, 16u);
        std::vector<float> envOx = RenderResourceLinear(resOx, camEnv, set, 64u, 32u, 16u);
        TEST_ASSERT(!envCw.empty() && !envOx.empty(), "Environment camera RayDiff non-finite");
        float envMean = 0.0f;
        roiStdDev(envCw, 64u, 4u, 8u, 60u, 28u, &envMean);
        computeRmseAndSsim(envCw, envOx, &envOxRmse, &envOxSsim);
        TEST_ASSERT(envMean > 0.05f && envOxRmse < 0.015f && envOxSsim > 0.99f,
                    "Environment camera RayDifferential parity or exposure failed");
    }

    std::printf("[PASS] TestP25RayDiffAndAnisoTex2DGradGpuOracle (anisoL=%.3f anisoR=%.3f "
                "anisoOx=(%.4f,%.4f) mirL=%.3f mirR=%.3f mirOx=(%.4f,%.4f) orthoStd=%.4f "
                "orthoMean=%.3f realOx=(%.4f,%.4f) envOx=(%.4f,%.4f))\n",
                anisoSharpLeft, anisoSmoothRight, anisoOxRmse, anisoOxSsim, mirSharpLeft,
                mirSmoothRight, mirOxRmse, mirOxSsim, orthoStd, orthoMean, realOxRmse, realOxSsim,
                envOxRmse, envOxSsim);
    return true;
}

} // namespace pbrt_tests
