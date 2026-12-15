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
#include "display/introspection.hpp"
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

bool TestP42BloomColorMgmtAndAlphaGpuOracle() {
    auto rgbaRmse = [](const std::vector<uchar4>& a, const std::vector<uchar4>& b) -> float {
        if (a.size() != b.size() || a.empty()) return 1.0f;
        double sumSq = 0.0;
        for (size_t i = 0u; i < a.size(); ++i) {
            const double dr = (static_cast<double>(a[i].x) - static_cast<double>(b[i].x)) / 255.0;
            const double dg = (static_cast<double>(a[i].y) - static_cast<double>(b[i].y)) / 255.0;
            const double db = (static_cast<double>(a[i].z) - static_cast<double>(b[i].z)) / 255.0;
            sumSq += dr * dr + dg * dg + db * db;
        }
        return static_cast<float>(std::sqrt(sumSq / static_cast<double>(a.size() * 3u)));
    };

    auto roiRgbaLuma = [](const std::vector<uchar4>& img, uint32_t w, uint32_t x0, uint32_t y0,
                          uint32_t x1, uint32_t y1) -> float {
        double sum = 0.0;
        uint32_t count = 0u;
        for (uint32_t y = y0; y < y1; ++y) {
            for (uint32_t x = x0; x < x1; ++x) {
                const uchar4 p = img[static_cast<size_t>(y) * w + x];
                const double r = static_cast<double>(p.x) / 255.0;
                const double g = static_cast<double>(p.y) / 255.0;
                const double b = static_cast<double>(p.z) / 255.0;
                sum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
                ++count;
            }
        }
        return (count > 0u) ? static_cast<float>(sum / static_cast<double>(count)) : 0.0f;
    };

    auto tonemapRgba8 = [](WavefrontIntegrator& integ, const RenderSettings& set, uint32_t w,
                           uint32_t h) -> std::vector<uchar4> {
        DeviceBuffer<uchar4> dOut(static_cast<size_t>(w) * h);
        integ.TonemapToRGBA8(dOut.Data(), set, false);
        return dOut.DownloadVector();
    };

    float bloomHaloDelta = 0.0f;
    float resIndepRelDiff = 0.0f;
    float tiledParityRmse = 1.0f;
    float bakeMaxFormulaErr = 1.0f;
    float postExpDarkHalo = 0.0f;
    float softKneeDarkHalo = 0.0f;

    {
        SceneData halfSc;
        uint32_t mBlack = halfSc.AddMaterial(MakeMatteMaterial(Vec3f(0.0f)));
        AddQuad(halfSc, Point3f(-2.0f, -2.0f, -2.0f), Point3f(0.0f, -2.0f, -2.0f),
                Point3f(0.0f, 2.0f, -2.0f), Point3f(-2.0f, 2.0f, -2.0f), mBlack,
                Vec3f(0.6f, 0.6f, 0.6f));
        AddQuad(halfSc, Point3f(0.0f, -2.0f, -2.0f), Point3f(2.0f, -2.0f, -2.0f),
                Point3f(2.0f, 2.0f, -2.0f), Point3f(0.0f, 2.0f, -2.0f), mBlack, Vec3f(0.0f));

        CameraParams halfCam{};
        halfCam.position = Point3f(0.0f, 0.0f, 0.0f);
        halfCam.lookAt = Point3f(0.0f, 0.0f, -2.0f);
        halfCam.up = Vec3f(0.0f, 1.0f, 0.0f);
        halfCam.vfovDeg = 55.0f;

        SceneResource halfRes;
        halfRes.Build(halfSc, 0u, "", RayTraceBackend::kAuto);

        constexpr uint32_t kW = 128u;
        constexpr uint32_t kH = 128u;
        RenderSettings set{};
        set.maxDepth = 2;
        set.pixelFilter = PixelFilterType::kBox;
        set.filterRadius = 0.5f;
        set.tonemap = TonemapMode::kLinearClamp;

        WavefrontIntegrator integ;
        integ.Initialize(kW, kH);
        integ.RenderSamples(halfRes, halfCam, set, 4u);
        integ.ResolveAOVs();

        RenderSettings exp0Set = set;
        exp0Set.exposure = 0.0f;
        exp0Set.bloomStrength = 0.8f;
        exp0Set.bloomThreshold = 1.5f;
        exp0Set.bloomKnee = 0.0f;
        exp0Set.bloomRadius = 1.0f;
        exp0Set.bloomScatter = 0.7f;
        const std::vector<uchar4> exp0Img = tonemapRgba8(integ, exp0Set, kW, kH);
        const float darkLumExp0 = roiRgbaLuma(exp0Img, kW, 72u, 16u, 112u, 112u);

        RenderSettings exp2Set = exp0Set;
        exp2Set.exposure = 2.0f;
        const std::vector<uchar4> exp2Img = tonemapRgba8(integ, exp2Set, kW, kH);
        postExpDarkHalo = roiRgbaLuma(exp2Img, kW, 72u, 16u, 112u, 112u);
        TEST_ASSERT(darkLumExp0 < 1e-4f && postExpDarkHalo > 0.03f,
                    "Post-exposure bloom did not remain zero at 0EV and activate at +2EV");

        RenderSettings hardKneeSet = set;
        hardKneeSet.exposure = 0.0f;
        hardKneeSet.bloomStrength = 1.0f;
        hardKneeSet.bloomThreshold = 0.8f;
        hardKneeSet.bloomKnee = 0.0f;
        const std::vector<uchar4> hardKneeImg = tonemapRgba8(integ, hardKneeSet, kW, kH);
        const float hardKneeDarkLum = roiRgbaLuma(hardKneeImg, kW, 72u, 16u, 112u, 112u);

        RenderSettings softKneeSet = hardKneeSet;
        softKneeSet.bloomKnee = 0.8f;
        const std::vector<uchar4> softKneeImg = tonemapRgba8(integ, softKneeSet, kW, kH);
        softKneeDarkHalo = roiRgbaLuma(softKneeImg, kW, 72u, 16u, 112u, 112u);
        TEST_ASSERT(hardKneeDarkLum < 1e-4f && softKneeDarkHalo > 0.015f,
                    "Bloom soft knee did not activate smoothly below threshold");
    }

    SceneData cornellSc = CreateBuiltinScene(BuiltinSceneId::kCornell);
    const CameraParams& cornellCam = cornellSc.ActiveCamera();
    SceneResource cornellRes;
    cornellRes.Build(cornellSc, 0u, "", RayTraceBackend::kAuto);

    constexpr uint32_t kW128 = 128u;
    constexpr uint32_t kH128 = 128u;
    constexpr uint32_t kW256 = 256u;
    constexpr uint32_t kH256 = 256u;

    RenderSettings cornellBase{};
    cornellBase.maxDepth = 4;
    cornellBase.pixelFilter = PixelFilterType::kBox;
    cornellBase.filterRadius = 0.5f;
    cornellBase.tonemap = TonemapMode::kACES;

    WavefrontIntegrator integ128;
    integ128.Initialize(kW128, kH128);
    integ128.RenderSamples(cornellRes, cornellCam, cornellBase, 16u);
    integ128.ResolveAOVs();

    WavefrontIntegrator integ256;
    integ256.Initialize(kW256, kH256);
    integ256.RenderSamples(cornellRes, cornellCam, cornellBase, 16u);
    integ256.ResolveAOVs();

    RenderSettings bloomSet = cornellBase;
    bloomSet.bloomStrength = 0.5f;
    bloomSet.bloomThreshold = 1.2f;
    bloomSet.bloomKnee = 0.5f;
    bloomSet.bloomRadius = 1.0f;
    bloomSet.bloomScatter = 0.7f;

    const std::vector<uchar4> noBloomRgba = tonemapRgba8(integ128, cornellBase, kW128, kH128);
    const std::vector<uchar4> bloomRgba = tonemapRgba8(integ128, bloomSet, kW128, kH128);
    const float upperNoBloom = roiRgbaLuma(noBloomRgba, kW128, 16u, 8u, 112u, 44u);
    const float upperBloom = roiRgbaLuma(bloomRgba, kW128, 16u, 8u, 112u, 44u);
    bloomHaloDelta = upperBloom - upperNoBloom;
    TEST_ASSERT(bloomHaloDelta > 0.02f,
                "Mipmap bloom did not brighten upper ceiling halo around Cornell area light");

    const std::vector<float> rawLin128 = integ128.Film().linearColor.DownloadVector();
    const std::vector<float> rawLin256 = integ256.Film().linearColor.DownloadVector();
    auto meanUpperBloomEnergy = [](WavefrontIntegrator& integ, const std::vector<float>& raw,
                                   const RenderSettings& set, uint32_t w, uint32_t h) -> float {
        DeviceBuffer<float> dBaked(static_cast<size_t>(w) * h * 3u);
        integ.BakeBloomToLinearAsync(dBaked, set, false);
        CUDA_CHECK(cudaStreamSynchronize(integ.Stream()));
        const std::vector<float> baked = dBaked.DownloadVector();
        double sum = 0.0;
        uint32_t count = 0u;
        for (uint32_t y = 0u; y < h / 2u; ++y) {
            for (uint32_t x = 0u; x < w; ++x) {
                const size_t base = (static_cast<size_t>(y) * w + x) * 3u;
                const Vec3f diff(baked[base + 0u] - raw[base + 0u],
                                 baked[base + 1u] - raw[base + 1u],
                                 baked[base + 2u] - raw[base + 2u]);
                sum += static_cast<double>(Luminance(diff));
                ++count;
            }
        }
        return static_cast<float>(sum / static_cast<double>(count));
    };
    const float bloomEnergy128 = meanUpperBloomEnergy(integ128, rawLin128, bloomSet, kW128, kH128);
    const float bloomEnergy256 = meanUpperBloomEnergy(integ256, rawLin256, bloomSet, kW256, kH256);
    resIndepRelDiff = fabsf(bloomEnergy256 - bloomEnergy128) / fmaxf(1e-5f, bloomEnergy128);
    TEST_ASSERT(bloomEnergy128 > 0.05f && bloomEnergy256 > 0.05f && resIndepRelDiff < 0.35f,
                "Mipmap bloom energy was not resolution-independent between 128x128 and 256x256");

    {
        RenderSettings tiledSet = bloomSet;
        tiledSet.tonemap = TonemapMode::kAgX;
        tiledSet.colorMgmt.agxLook = AgXLook::kPunchy;
        tiledSet.colorMgmt.whiteBalanceTempK = 5200.0f;
        tiledSet.colorMgmt.contrast = 1.15f;
        tiledSet.colorMgmt.saturation = 1.20f;

        const std::vector<uchar4> fullRef = tonemapRgba8(integ128, tiledSet, kW128, kH128);
        DeviceBuffer<uchar4> dTiled(static_cast<size_t>(kW128) * kH128);
        dTiled.ZeroAsync(integ128.Stream());
        const RenderTile tiles[4] = {
            {0u, 0u, 64u, 64u},
            {64u, 0u, 64u, 64u},
            {0u, 64u, 64u, 64u},
            {64u, 64u, 64u, 64u},
        };
        for (const RenderTile& t : tiles) {
            integ128.TonemapTileToRGBA8Async(dTiled.Data(), t, tiledSet, false);
        }
        CUDA_CHECK(cudaStreamSynchronize(integ128.Stream()));
        const std::vector<uchar4> tiledOut = dTiled.DownloadVector();
        tiledParityRmse = rgbaRmse(fullRef, tiledOut);
        TEST_ASSERT(tiledParityRmse == 0.0f,
                    "Tier 3 TonemapTileToRGBA8Async did not exactly match TonemapToRGBA8Async");
    }

    {
        RenderSettings bakeSet = bloomSet;
        bakeSet.exposure = 1.0f;
        bakeSet.bloomStrength = 0.5f;

        DeviceBuffer<float> dBaked(static_cast<size_t>(kW128) * kH128 * 3u);
        integ128.BakeBloomToLinearAsync(dBaked, bakeSet, false);
        const float* dBloomMip0 = integ128.ComputeBloomAsync(bakeSet, false);
        TEST_ASSERT(dBloomMip0 != nullptr, "ComputeBloomAsync returned null when bloom active");
        CUDA_CHECK(cudaStreamSynchronize(integ128.Stream()));

        const std::vector<float> rawLin = integ128.Film().linearColor.DownloadVector();
        const std::vector<float> bakedLin = dBaked.DownloadVector();
        std::vector<float> bloomHost(static_cast<size_t>(kW128) * kH128 * 3u, 0.0f);
        CUDA_CHECK(cudaMemcpy(bloomHost.data(), dBloomMip0, bloomHost.size() * sizeof(float),
                              cudaMemcpyDeviceToHost));

        const float scale = bakeSet.bloomStrength * exp2f(-bakeSet.exposure);
        bakeMaxFormulaErr = 0.0f;
        double rawUpper = 0.0;
        double bakedUpper = 0.0;
        for (size_t i = 0u; i < bakedLin.size(); ++i) {
            TEST_ASSERT(std::isfinite(bakedLin[i]), "BakeBloomToLinearAsync emitted NaN/Inf");
            const float expected = fmaxf(0.0f, rawLin[i] + bloomHost[i] * scale);
            bakeMaxFormulaErr = fmaxf(bakeMaxFormulaErr, fabsf(bakedLin[i] - expected));
        }
        for (uint32_t y = 8u; y < 44u; ++y) {
            for (uint32_t x = 16u; x < 112u; ++x) {
                const size_t b = (static_cast<size_t>(y) * kW128 + x) * 3u;
                rawUpper += Luminance(Vec3f(rawLin[b], rawLin[b + 1u], rawLin[b + 2u]));
                bakedUpper += Luminance(Vec3f(bakedLin[b], bakedLin[b + 1u], bakedLin[b + 2u]));
            }
        }
        const float haloGain =
            static_cast<float>((bakedUpper - rawUpper) / static_cast<double>(36u * 96u));
        TEST_ASSERT(bakeMaxFormulaErr < 1e-4f && haloGain > 0.05f,
                    "Bloom EXR bake deviated from linear + bloom * strength * 2^-exposure");
    }

    float agxPunchyRmse = 0.0f;
    float agxGoldenRmse = 0.0f;
    float ocioMeanAbsErr = 1.0f;
    float cubeSwapRmse = 1.0f;
    float rgba16MaxDiff = 1.0f;
    {
        RenderSettings agxNone = cornellBase;
        agxNone.tonemap = TonemapMode::kAgX;
        agxNone.colorMgmt.agxLook = AgXLook::kNone;
        RenderSettings agxPunchy = agxNone;
        agxPunchy.colorMgmt.agxLook = AgXLook::kPunchy;
        RenderSettings agxGolden = agxNone;
        agxGolden.colorMgmt.agxLook = AgXLook::kGolden;

        const std::vector<uchar4> imgNone = tonemapRgba8(integ128, agxNone, kW128, kH128);
        const std::vector<uchar4> imgPunchy = tonemapRgba8(integ128, agxPunchy, kW128, kH128);
        const std::vector<uchar4> imgGolden = tonemapRgba8(integ128, agxGolden, kW128, kH128);
        agxPunchyRmse = rgbaRmse(imgNone, imgPunchy);
        agxGoldenRmse = rgbaRmse(imgNone, imgGolden);
        const float punchyVsGolden = rgbaRmse(imgPunchy, imgGolden);
        TEST_ASSERT(agxPunchyRmse > 0.02f && agxGoldenRmse > 0.02f && punchyVsGolden > 0.02f,
                    "GPU AgX looks (kNone/kPunchy/kGolden) did not produce distinct outputs");

        auto meanRbRatio = [](const std::vector<uchar4>& img) -> float {
            double sumR = 0.0;
            double sumB = 0.0;
            for (const uchar4& p : img) {
                sumR += static_cast<double>(p.x);
                sumB += static_cast<double>(p.z);
            }
            return static_cast<float>(sumR / fmax(1.0, sumB));
        };
        const RenderSettings& wb6500 = cornellBase;
        RenderSettings wb4000 = cornellBase;
        wb4000.colorMgmt.whiteBalanceTempK = 4000.0f;
        RenderSettings wb9000 = cornellBase;
        wb9000.colorMgmt.whiteBalanceTempK = 9000.0f;

        const float rb6500 = meanRbRatio(tonemapRgba8(integ128, wb6500, kW128, kH128));
        const float rb4000 = meanRbRatio(tonemapRgba8(integ128, wb4000, kW128, kH128));
        const float rb9000 = meanRbRatio(tonemapRgba8(integ128, wb9000, kW128, kH128));
        TEST_ASSERT(rb4000 < rb6500 - 0.10f && rb9000 > rb6500 + 0.10f,
                    "GPU Bradford white balance 4000K/9000K did not shift R/B in opposite ways");

        RenderSettings spAces = cornellBase;
        spAces.colorMgmt.outputColorSpace = ColorSpace::kACEScg;
        RenderSettings sp2020 = cornellBase;
        sp2020.colorMgmt.outputColorSpace = ColorSpace::kRec2020;
        RenderSettings spP3 = cornellBase;
        spP3.colorMgmt.outputColorSpace = ColorSpace::kDisplayP3;

        const std::vector<uchar4> imgSrgb = tonemapRgba8(integ128, cornellBase, kW128, kH128);
        const std::vector<uchar4> imgAces = tonemapRgba8(integ128, spAces, kW128, kH128);
        const std::vector<uchar4> img2020 = tonemapRgba8(integ128, sp2020, kW128, kH128);
        const std::vector<uchar4> imgP3 = tonemapRgba8(integ128, spP3, kW128, kH128);

        TEST_ASSERT(rgbaRmse(imgSrgb, imgAces) > 0.015f && rgbaRmse(imgSrgb, img2020) > 0.015f &&
                        rgbaRmse(imgSrgb, imgP3) > 0.015f && rgbaRmse(imgAces, imgP3) > 0.015f,
                    "GPU wide-gamut output spaces did not produce distinct chromatic transforms");

        RenderSettings ocioSet = cornellBase;
        ocioSet.colorMgmt.ocioConfig = "builtin://cg";
        ocioSet.colorMgmt.lutIntensity = 1.0f;
        const std::vector<uchar4> ocioGpu = tonemapRgba8(integ128, ocioSet, kW128, kH128);

        std::vector<float> cpuRgb = integ128.Film().linearColor.DownloadVector();
        std::string ocioErr;
        const size_t pixCount = static_cast<size_t>(kW128) * kH128;
        TEST_ASSERT(ApplyOcioCpuDirect(ocioSet.colorMgmt, cpuRgb.data(), pixCount, &ocioErr),
                    ocioErr.c_str());

        double absErrSum = 0.0;
        for (size_t i = 0u; i < pixCount; ++i) {
            const float gpuR = static_cast<float>(ocioGpu[i].x) / 255.0f;
            const float gpuG = static_cast<float>(ocioGpu[i].y) / 255.0f;
            const float gpuB = static_cast<float>(ocioGpu[i].z) / 255.0f;
            const float cpuR = Clamp(cpuRgb[i * 3u + 0u], 0.0f, 1.0f);
            const float cpuG = Clamp(cpuRgb[i * 3u + 1u], 0.0f, 1.0f);
            const float cpuB = Clamp(cpuRgb[i * 3u + 2u], 0.0f, 1.0f);
            absErrSum += fabs(static_cast<double>(gpuR - cpuR)) +
                         fabs(static_cast<double>(gpuG - cpuG)) +
                         fabs(static_cast<double>(gpuB - cpuB));
        }
        ocioMeanAbsErr = static_cast<float>(absErrSum / static_cast<double>(pixCount * 3u));
        TEST_ASSERT(ocioMeanAbsErr < 0.015f,
                    "GPU OCIO builtin://cg tex3D LUT differed from CPU ApplyOcioCpuDirect");

        const std::string swapCubePath =
            (std::filesystem::temp_directory_path() / "momonga_p42_gpu_rb_swap.cube").string();
        TempFileGuard swapCubeGuard(swapCubePath);
        {
            constexpr uint32_t kN = 9u;
            std::ofstream ofs(swapCubePath, std::ios::binary);
            TEST_ASSERT(ofs.good(), "Failed to create temporary R/B swap .cube LUT");
            ofs << "TITLE \"Momonga GPU RB Swap\"\n"
                << "LUT_3D_SIZE 9\n"
                << "DOMAIN_MIN 0.0 0.0 0.0\n"
                << "DOMAIN_MAX 1.0 1.0 1.0\n";
            char line[96] = {};
            for (uint32_t bi = 0u; bi < kN; ++bi) {
                const float bf = static_cast<float>(bi) / static_cast<float>(kN - 1u);
                for (uint32_t gi = 0u; gi < kN; ++gi) {
                    const float gf = static_cast<float>(gi) / static_cast<float>(kN - 1u);
                    for (uint32_t ri = 0u; ri < kN; ++ri) {
                        const float rf = static_cast<float>(ri) / static_cast<float>(kN - 1u);
                        std::snprintf(line, sizeof(line), "%.6f %.6f %.6f\n", bf, gf, rf);
                        ofs << line;
                    }
                }
            }
            TEST_ASSERT(ofs.good(), "Failed writing temporary R/B swap .cube LUT");
        }

        RenderSettings cubeSet = cornellBase;
        cubeSet.colorMgmt.lutPath = swapCubePath;
        cubeSet.colorMgmt.lutIntensity = 1.0f;
        const std::vector<uchar4> swapGpu = tonemapRgba8(integ128, cubeSet, kW128, kH128);
        std::vector<uchar4> expectedSwap = imgSrgb;
        for (uchar4& p : expectedSwap) {
            std::swap(p.x, p.z);
        }
        cubeSwapRmse = rgbaRmse(swapGpu, expectedSwap);
        const float origVsSwap = rgbaRmse(swapGpu, imgSrgb);
        TEST_ASSERT(cubeSwapRmse < 0.01f && origVsSwap > 0.05f,
                    "GPU .cube 3D LUT did not accurately swap R and B channels");

        DeviceBuffer<ushort4> dOut16(pixCount);
        integ128.TonemapToRGBA16Async(dOut16.Data(), kW128, kH128, cornellBase, false);
        CUDA_CHECK(cudaStreamSynchronize(integ128.Stream()));
        const std::vector<ushort4> img16 = dOut16.DownloadVector();

        rgba16MaxDiff = 0.0f;
        uint32_t fineCodes = 0u;
        for (size_t i = 0u; i < pixCount; ++i) {
            const float r8 = static_cast<float>(imgSrgb[i].x) / 255.0f;
            const float g8 = static_cast<float>(imgSrgb[i].y) / 255.0f;
            const float b8 = static_cast<float>(imgSrgb[i].z) / 255.0f;
            const float r16 = static_cast<float>(img16[i].x) / 65535.0f;
            const float g16 = static_cast<float>(img16[i].y) / 65535.0f;
            const float b16 = static_cast<float>(img16[i].z) / 65535.0f;
            rgba16MaxDiff = fmaxf(rgba16MaxDiff, fabsf(r16 - r8));
            rgba16MaxDiff = fmaxf(rgba16MaxDiff, fabsf(g16 - g8));
            rgba16MaxDiff = fmaxf(rgba16MaxDiff, fabsf(b16 - b8));
            TEST_ASSERT(img16[i].w == 65535u, "Opaque RGBA16 alpha must be 65535");
            if ((img16[i].x % 257u) != 0u || (img16[i].y % 257u) != 0u ||
                (img16[i].z % 257u) != 0u) {
                ++fineCodes;
            }
        }
        TEST_ASSERT(
            rgba16MaxDiff <= (1.0f / 255.0f) + 1e-4f && fineCodes > pixCount / 2u,
            "TonemapToRGBA16Async did not match RGBA8 quantization or preserve 16-bit precision");
    }

    float fgLitLuma = 0.0f;
    {
        SceneData skySc;
        skySc.enableSky = true;
        skySc.skyIntensity = 1.5f;
        uint32_t mWhite = skySc.AddMaterial(MakeMatteMaterial(Vec3f(0.8f, 0.8f, 0.8f)));
        AddSphere(skySc, Point3f(0.0f, 0.0f, -2.5f), 0.65f, mWhite, 32, 24);

        CameraParams skyCam{};
        skyCam.position = Point3f(0.0f, 0.0f, 0.0f);
        skyCam.lookAt = Point3f(0.0f, 0.0f, -2.5f);
        skyCam.up = Vec3f(0.0f, 1.0f, 0.0f);
        skyCam.vfovDeg = 55.0f;

        SceneResource skyRes;
        skyRes.Build(skySc, 0u, "", RayTraceBackend::kAuto);

        constexpr uint32_t kW = 64u;
        constexpr uint32_t kH = 64u;
        RenderSettings opaqueSet{};
        opaqueSet.maxDepth = 4;
        opaqueSet.pixelFilter = PixelFilterType::kBox;
        opaqueSet.filterRadius = 0.5f;
        opaqueSet.transparentBackground = false;

        WavefrontIntegrator opaqueInteg;
        opaqueInteg.Initialize(kW, kH);
        opaqueInteg.RenderSamples(skyRes, skyCam, opaqueSet, 8u);
        opaqueInteg.ResolveAOVs();
        const std::vector<uchar4> opaqueImg = tonemapRgba8(opaqueInteg, opaqueSet, kW, kH);

        for (const uchar4& p : opaqueImg) {
            TEST_ASSERT(p.w == 255u, "Opaque background must produce alpha == 255 everywhere");
        }
        const float opaqueSkyCorner = roiRgbaLuma(opaqueImg, kW, 1u, 1u, 10u, 10u);
        TEST_ASSERT(opaqueSkyCorner > 0.15f, "Opaque background sky corners must be visible");

        RenderSettings transpSet = opaqueSet;
        transpSet.transparentBackground = true;
        WavefrontIntegrator transpInteg;
        transpInteg.Initialize(kW, kH);
        transpInteg.RenderSamples(skyRes, skyCam, transpSet, 8u);
        transpInteg.ResolveAOVs();
        const std::vector<uchar4> transpImg = tonemapRgba8(transpInteg, transpSet, kW, kH);

        DeviceBuffer<ushort4> dTransp16(static_cast<size_t>(kW) * kH);
        transpInteg.TonemapToRGBA16Async(dTransp16.Data(), kW, kH, transpSet, false);
        CUDA_CHECK(cudaStreamSynchronize(transpInteg.Stream()));
        const std::vector<ushort4> transpImg16 = dTransp16.DownloadVector();

        for (uint32_t y = 1u; y < 10u; ++y) {
            for (uint32_t x = 1u; x < 10u; ++x) {
                const size_t idx = static_cast<size_t>(y) * kW + x;
                const uchar4 p8 = transpImg[idx];
                const ushort4 p16 = transpImg16[idx];
                TEST_ASSERT(p8.w == 0u && p8.x == 0u && p8.y == 0u && p8.z == 0u,
                            "Transparent sky pixel must have RGBA8 == (0,0,0,0)");
                TEST_ASSERT(p16.w == 0u && p16.x == 0u && p16.y == 0u && p16.z == 0u,
                            "Transparent sky pixel must have RGBA16 == (0,0,0,0)");
            }
        }
        for (uint32_t y = 26u; y < 38u; ++y) {
            for (uint32_t x = 26u; x < 38u; ++x) {
                const size_t idx = static_cast<size_t>(y) * kW + x;
                TEST_ASSERT(transpImg[idx].w == 255u && transpImg16[idx].w == 65535u,
                            "Opaque foreground sphere must have full alpha in RGBA8 and RGBA16");
            }
        }
        fgLitLuma = roiRgbaLuma(transpImg, kW, 26u, 26u, 38u, 38u);
        const float opaqueFgLuma = roiRgbaLuma(opaqueImg, kW, 26u, 26u, 38u, 38u);
        TEST_ASSERT(fgLitLuma > 0.25f && fabsf(fgLitLuma - opaqueFgLuma) < 0.05f,
                    "Foreground sphere lost environment illumination under transparentBackground");
    }

    std::printf("[PASS] TestP42BloomColorMgmtAndAlphaGpuOracle "
                "(bloomDelta=%.3f postExp=%.3f softKnee=%.3f resRelDiff=%.2f%% tiledRmse=%.4f "
                "bakeErr=%.2e | agxPunchy=%.3f agxGolden=%.3f ocioMae=%.4f cubeSwapRmse=%.4f "
                "rgba16MaxDiff=%.4f | fgLit=%.3f)\n",
                bloomHaloDelta, postExpDarkHalo, softKneeDarkHalo, resIndepRelDiff * 100.0f,
                tiledParityRmse, bakeMaxFormulaErr, agxPunchyRmse, agxGoldenRmse, ocioMeanAbsErr,
                cubeSwapRmse, rgba16MaxDiff, fgLitLuma);
    return true;
}

bool TestP42ExportPipelineGpuOracle() {
    using namespace pbrt;

    SceneData sc;
    sc.name = "p42_export_oracle";
    sc.enableSky = true;
    sc.skyIntensity = 1.2f;
    const uint32_t mFloor = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.75f, 0.75f, 0.75f)));
    const uint32_t mEmit = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.1f, 0.1f, 0.1f)));
    AddQuad(sc, Point3f(-2.5f, -0.75f, 1.5f), Point3f(2.5f, -0.75f, 1.5f),
            Point3f(2.5f, -0.75f, -4.5f), Point3f(-2.5f, -0.75f, -4.5f), mFloor);
    AddSphere(sc, Point3f(0.0f, 0.15f, -2.4f), 0.55f, mEmit, 24, 16, Vec3f(14.0f, 9.0f, 4.0f));

    CameraParams cam{};
    cam.position = Point3f(0.0f, 0.3f, 0.5f);
    cam.lookAt = Point3f(0.0f, 0.0f, -2.4f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 52.0f;

    SceneResource res;
    res.Build(sc, 0u, "", RayTraceBackend::kAuto);

    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;
    const size_t kPix = static_cast<size_t>(kW) * kH;

    RenderSettings settings{};
    settings.maxDepth = 4;
    settings.pixelFilter = PixelFilterType::kBox;
    settings.filterRadius = 0.5f;
    settings.bloomStrength = 0.6f;
    settings.bloomThreshold = 0.8f;
    settings.bloomKnee = 0.4f;
    settings.bloomBakeExr = true;
    settings.transparentBackground = true;
    settings.colorMgmt.outputColorSpace = ColorSpace::kACEScg;

    WavefrontIntegrator integ;
    integ.Initialize(kW, kH);
    const SampleStats st = integ.RenderSamples(res, cam, settings, 8u);
    integ.ResolveAOVs();

    const std::filesystem::path tmpDir = std::filesystem::temp_directory_path();
    const std::string unbakedExrPath = (tmpDir / "momonga_p42_gpu_unbaked.exr").string();
    const std::string bakedExrPath = (tmpDir / "momonga_p42_gpu_baked.exr").string();
    const std::string png16Path = (tmpDir / "momonga_p42_gpu_export.png").string();
    const std::string jpgPath = (tmpDir / "momonga_p42_gpu_export.jpg").string();
    const std::string pfmPath = (tmpDir / "momonga_p42_gpu_export.pfm").string();
    const std::string hdrPath = (tmpDir / "momonga_p42_gpu_export.hdr").string();
    TempFileGuard gUnbaked(unbakedExrPath);
    TempFileGuard gBaked(bakedExrPath);
    TempFileGuard gPng16(png16Path);
    TempFileGuard gJpg(jpgPath);
    TempFileGuard gPfm(pfmPath);
    TempFileGuard gHdr(hdrPath);

    ExrWriteOptions unbakedOpts{};
    unbakedOpts.compression = ExrCompression::kZip;
    unbakedOpts.pixelType = ExrPixelType::kHalf;
    unbakedOpts.multilayer = true;
    unbakedOpts.bakeBloom = false;
    unbakedOpts.includeAlpha = true;
    unbakedOpts.colorSpace = ColorSpace::kACEScg;

    ExrWriteOptions bakedOpts = unbakedOpts;
    bakedOpts.bakeBloom = true;

    const ExrMetadata meta = BuildExrMetadata(
        cam, kW, kH, sc.name, "path", res.BackendName(), "disabled", "aces", ColorSpace::kACEScg,
        8u, settings.maxDepth, st.gpuTimeMs, settings.exposure, settings.bloomStrength, true);

    TEST_ASSERT(ExportFilmExr(unbakedExrPath, integ, kW, kH, settings, false, unbakedOpts, &meta),
                "ExportFilmExr (unbaked ZIP+HALF multilayer) failed");
    TEST_ASSERT(ExportFilmExr(bakedExrPath, integ, kW, kH, settings, false, bakedOpts, &meta),
                "ExportFilmExr (baked ZIP+HALF multilayer) failed");

    ExrReadInfo rdUnbaked;
    ExrReadInfo rdBaked;
    std::string exrErr;
    TEST_ASSERT(ReadExrFile(unbakedExrPath, &rdUnbaked, &exrErr), exrErr.c_str());
    TEST_ASSERT(ReadExrFile(bakedExrPath, &rdBaked, &exrErr), exrErr.c_str());

    TEST_ASSERT(rdBaked.width == kW && rdBaked.height == kH &&
                    rdBaked.compression == ExrCompression::kZip,
                "GPU exported EXR dimensions or compression mismatch");
    TEST_ASSERT(rdBaked.channelPixelTypes.at("R") == ExrPixelType::kHalf &&
                    rdBaked.channelPixelTypes.at("A") == ExrPixelType::kHalf &&
                    rdBaked.channelPixelTypes.at("depth.Z") == ExrPixelType::kFloat,
                "GPU exported EXR must store beauty RGBA as HALF and depth.Z as FLOAT");
    TEST_ASSERT(rdBaked.channels.count("bloom.R") == 1u &&
                    rdBaked.channels.count("bloom.G") == 1u &&
                    rdBaked.channels.count("bloom.B") == 1u,
                "GPU multilayer EXR missing bloom.R/G/B layer");

    const ColorSpaceChromaticities acesChr = GetColorSpaceChromaticities(ColorSpace::kACEScg);
    TEST_ASSERT(rdBaked.hasChromaticities &&
                    fabsf(rdBaked.chromaticities.rX - acesChr.rX) < 1e-5f &&
                    fabsf(rdBaked.chromaticities.wX - acesChr.wX) < 1e-5f,
                "GPU exported EXR missing ACEScg chromaticities");
    TEST_ASSERT(rdBaked.m44fAttrs.count("worldToCamera") == 1u &&
                    rdBaked.m44fAttrs.count("worldToNDC") == 1u,
                "GPU exported EXR missing camera matrices");

    double unbakedLumSum = 0.0;
    double bakedLumSum = 0.0;
    double bloomLumSum = 0.0;
    for (size_t i = 0u; i < kPix; ++i) {
        const Vec3f uRgb(rdUnbaked.channels.at("R")[i], rdUnbaked.channels.at("G")[i],
                         rdUnbaked.channels.at("B")[i]);
        const Vec3f bRgb(rdBaked.channels.at("R")[i], rdBaked.channels.at("G")[i],
                         rdBaked.channels.at("B")[i]);
        const Vec3f blRgb(rdBaked.channels.at("bloom.R")[i], rdBaked.channels.at("bloom.G")[i],
                          rdBaked.channels.at("bloom.B")[i]);
        TEST_ASSERT(IsFinite(uRgb) && IsFinite(bRgb) && IsFinite(blRgb),
                    "GPU exported EXR contains NaN/Inf");
        unbakedLumSum += Luminance(uRgb);
        bakedLumSum += Luminance(bRgb);
        bloomLumSum += Luminance(blRgb);
    }
    const float unbakedMeanLum = static_cast<float>(unbakedLumSum / static_cast<double>(kPix));
    const float bakedMeanLum = static_cast<float>(bakedLumSum / static_cast<double>(kPix));
    const float bloomMeanLum = static_cast<float>(bloomLumSum / static_cast<double>(kPix));
    TEST_ASSERT(bloomMeanLum > 0.05f && bakedMeanLum > unbakedMeanLum + 0.05f,
                "GPU baked EXR beauty did not increase over unbaked with active bloom");

    const auto& rdAlpha = rdBaked.channels.at("A");
    TEST_ASSERT(rdAlpha[1u * kW + 1u] < 1e-3f && rdAlpha[(kH / 2u) * kW + (kW / 2u)] > 0.95f,
                "GPU exported EXR beauty alpha channel did not separate sky vs foreground");

    TEST_ASSERT(
        ExportFilmImage(png16Path, integ, kW, kH, settings, false, bakedOpts, &meta, true, 90),
        "ExportFilmImage PNG16 failed");
    TEST_ASSERT(
        ExportFilmImage(jpgPath, integ, kW, kH, settings, false, bakedOpts, &meta, false, 90),
        "ExportFilmImage JPEG failed");
    TEST_ASSERT(
        ExportFilmImage(pfmPath, integ, kW, kH, settings, false, bakedOpts, &meta, false, 90),
        "ExportFilmImage PFM failed");
    TEST_ASSERT(
        ExportFilmImage(hdrPath, integ, kW, kH, settings, false, bakedOpts, &meta, false, 90),
        "ExportFilmImage Radiance HDR failed");

    HostTexture texPng16;
    TEST_ASSERT(LoadTextureFromFile(png16Path, false, &texPng16) && texPng16.width == kW &&
                    texPng16.height == kH && texPng16.HasRgbaLinear(),
                "GPU exported PNG16 failed to decode as 16-bit RGBA");
    TEST_ASSERT(texPng16.rgbaLinear[(1u * kW + 1u) * 4u + 3u] < 1e-3f &&
                    texPng16.rgbaLinear[((kH / 2u) * kW + (kW / 2u)) * 4u + 3u] > 0.95f,
                "GPU exported PNG16 alpha did not preserve transparent background");

    HostTexture texJpg;
    TEST_ASSERT(LoadTextureFromFile(jpgPath, false, &texJpg) && texJpg.width == kW &&
                    texJpg.height == kH && texJpg.HasRgba8(),
                "GPU exported JPEG failed to decode");
    uint32_t jpgNonZero = 0u;
    for (size_t i = 0u; i < kPix; ++i) {
        if (texJpg.rgba8[i * 4u] > 10u || texJpg.rgba8[i * 4u + 1u] > 10u ||
            texJpg.rgba8[i * 4u + 2u] > 10u) {
            ++jpgNonZero;
        }
    }
    TEST_ASSERT(jpgNonZero > kPix / 8u, "GPU exported JPEG appears unexpectedly blank");

    uint32_t pw = 0u;
    uint32_t ph = 0u;
    std::vector<float> pfmRgba;
    TEST_ASSERT(LoadFloatImageFromFile(pfmPath, &pw, &ph, &pfmRgba, false) && pw == kW && ph == kH,
                "GPU exported PFM failed to decode");
    float pfmPeak = 0.0f;
    for (size_t i = 0u; i < kPix * 4u; ++i) {
        TEST_ASSERT(std::isfinite(pfmRgba[i]), "GPU exported PFM contains NaN/Inf");
        if ((i % 4u) < 3u) pfmPeak = fmaxf(pfmPeak, pfmRgba[i]);
    }
    TEST_ASSERT(pfmPeak > 1.5f, "GPU exported PFM did not preserve HDR > 1.5 radiance");

    uint32_t rw = 0u;
    uint32_t rh = 0u;
    std::vector<float> hdrRgba;
    TEST_ASSERT(LoadFloatImageFromFile(hdrPath, &rw, &rh, &hdrRgba, false) && rw == kW && rh == kH,
                "GPU exported Radiance HDR failed to decode");
    float hdrPeak = 0.0f;
    for (size_t i = 0u; i < kPix * 4u; ++i) {
        TEST_ASSERT(std::isfinite(hdrRgba[i]), "GPU exported Radiance HDR contains NaN/Inf");
        if ((i % 4u) < 3u) hdrPeak = fmaxf(hdrPeak, hdrRgba[i]);
    }
    TEST_ASSERT(hdrPeak > 1.5f, "GPU exported Radiance HDR did not preserve HDR > 1.5 radiance");

    std::printf("[PASS] TestP42ExportPipelineGpuOracle "
                "(unbakedLum=%.3f bakedLum=%.3f bloomLum=%.3f pfmPeak=%.2f hdrPeak=%.2f)\n",
                unbakedMeanLum, bakedMeanLum, bloomMeanLum, pfmPeak, hdrPeak);
    return true;
}

bool TestP43CliFlagsAndAovRenderOracle() {
    using namespace pbrt;

    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;
    constexpr size_t kPix = static_cast<size_t>(kW) * kH;

    SceneData cornell = CreateBuiltinScene(BuiltinSceneId::kCornell);
    SceneResource cornellRes;
    cornellRes.Build(cornell, 0u, "", RayTraceBackend::kAuto);
    WavefrontIntegrator integ;
    integ.Initialize(kW, kH);

    {
        RenderSettings rrLow;
        rrLow.maxDepth = 8;
        rrLow.rrStartDepth = 1;
        rrLow.targetSpp = 16u;

        RenderSettings rrHigh = rrLow;
        rrHigh.rrStartDepth = 8;

        std::vector<float> rgbLow;
        std::vector<float> rgbHigh;
        const double meanLow = RenderWithIntegratorCheckFinite(cornellRes, cornell.ActiveCamera(),
                                                               rrLow, 16u, &integ, &rgbLow);
        const double meanHigh = RenderWithIntegratorCheckFinite(cornellRes, cornell.ActiveCamera(),
                                                                rrHigh, 16u, &integ, &rgbHigh);
        const double relDiff = std::fabs(meanLow - meanHigh) / std::max(meanHigh, 1e-4);
        TEST_ASSERT(meanLow > 0.05 && meanHigh > 0.05 && relDiff < 0.25,
                    "rrStartDepth=1 vs rrStartDepth=8 unbiased mean luminance oracle failed");
    }

    {
        std::vector<float> linNormal(kPix * 3u, 0.0f);
        std::vector<float> linAlbedo(kPix * 3u, 0.0f);
        std::vector<float> linDepth(kPix, 0.0f);
        integ.Film().linearNormal.Download(linNormal.data(), linNormal.size());
        integ.Film().linearAlbedo.Download(linAlbedo.data(), linAlbedo.size());
        integ.Film().linearDepth.Download(linDepth.data(), linDepth.size());

        DeviceBuffer<uchar4> dRgba(kPix);
        std::vector<uchar4> hNormal(kPix);
        std::vector<uchar4> hAlbedo(kPix);
        std::vector<uchar4> hDepth(kPix);

        RenderSettings aovSet;
        aovSet.aovMode = AOVViewMode::kNormal;
        integ.TonemapToRGBA8(dRgba.Data(), aovSet, false);
        dRgba.Download(hNormal.data(), kPix);

        aovSet.aovMode = AOVViewMode::kAlbedo;
        integ.TonemapToRGBA8(dRgba.Data(), aovSet, false);
        dRgba.Download(hAlbedo.data(), kPix);

        aovSet.aovMode = AOVViewMode::kDepth;
        integ.TonemapToRGBA8(dRgba.Data(), aovSet, false);
        dRgba.Download(hDepth.data(), kPix);

        auto toU8 = [](float lin) -> int {
            return static_cast<int>(std::lround(Clamp(LinearToSRGB(lin), 0.0f, 1.0f) * 255.0f));
        };

        int maxErrNormal = 0;
        int maxErrAlbedo = 0;
        int maxErrDepth = 0;
        double normVsAlbedoDiff = 0.0;
        double normVsDepthDiff = 0.0;
        for (size_t i = 0u; i < kPix; ++i) {
            const int expNr = toU8(linNormal[i * 3u + 0u] * 0.5f + 0.5f);
            const int expNg = toU8(linNormal[i * 3u + 1u] * 0.5f + 0.5f);
            const int expNb = toU8(linNormal[i * 3u + 2u] * 0.5f + 0.5f);
            maxErrNormal = std::max(maxErrNormal, std::abs(static_cast<int>(hNormal[i].x) - expNr));
            maxErrNormal = std::max(maxErrNormal, std::abs(static_cast<int>(hNormal[i].y) - expNg));
            maxErrNormal = std::max(maxErrNormal, std::abs(static_cast<int>(hNormal[i].z) - expNb));

            const int expAr = toU8(linAlbedo[i * 3u + 0u]);
            const int expAg = toU8(linAlbedo[i * 3u + 1u]);
            const int expAb = toU8(linAlbedo[i * 3u + 2u]);
            maxErrAlbedo = std::max(maxErrAlbedo, std::abs(static_cast<int>(hAlbedo[i].x) - expAr));
            maxErrAlbedo = std::max(maxErrAlbedo, std::abs(static_cast<int>(hAlbedo[i].y) - expAg));
            maxErrAlbedo = std::max(maxErrAlbedo, std::abs(static_cast<int>(hAlbedo[i].z) - expAb));

            const float zNorm = 1.0f / (1.0f + 0.1f * fmaxf(0.0f, linDepth[i]));
            const int expD = toU8(zNorm);
            maxErrDepth = std::max(maxErrDepth, std::abs(static_cast<int>(hDepth[i].x) - expD));
            maxErrDepth = std::max(maxErrDepth, std::abs(static_cast<int>(hDepth[i].y) - expD));
            maxErrDepth = std::max(maxErrDepth, std::abs(static_cast<int>(hDepth[i].z) - expD));

            const double dnA =
                static_cast<double>(hNormal[i].x) - static_cast<double>(hAlbedo[i].x);
            const double dnD = static_cast<double>(hNormal[i].y) - static_cast<double>(hDepth[i].y);
            normVsAlbedoDiff += dnA * dnA;
            normVsDepthDiff += dnD * dnD;
        }
        const double normAlbRmse = std::sqrt(normVsAlbedoDiff / static_cast<double>(kPix)) / 255.0;
        const double normDepRmse = std::sqrt(normVsDepthDiff / static_cast<double>(kPix)) / 255.0;
        TEST_ASSERT(maxErrNormal <= 2 && maxErrAlbedo <= 2 && maxErrDepth <= 2,
                    "AOVViewMode kNormal/kAlbedo/kDepth tonemap mismatch against resolved AOVs");
        TEST_ASSERT(normAlbRmse > 0.05 && normDepRmse > 0.05,
                    "AOV modes kNormal, kAlbedo, and kDepth did not produce distinct outputs");
    }

    {
        CameraParams camWide = cornell.ActiveCamera();
        CameraParams camTele = cornell.ActiveCamera();
        CameraCliOverrides ovWide;
        ovWide.focalLengthMm = 24.0f;
        CameraCliOverrides ovTele;
        ovTele.focalLengthMm = 85.0f;
        ApplyCameraCliOverrides(ovWide, &camWide, kW, kH);
        ApplyCameraCliOverrides(ovTele, &camTele, kW, kH);
        TEST_ASSERT(camWide.vfovDeg > camTele.vfovDeg + 30.0f,
                    "focalLengthMm=24 must yield a much wider vFOV than focalLengthMm=85");

        RenderSettings fovSet;
        fovSet.maxDepth = 4;
        fovSet.targetSpp = 4u;
        std::vector<float> rgbWide;
        std::vector<float> rgbTele;
        const double meanWide =
            RenderWithIntegratorCheckFinite(cornellRes, camWide, fovSet, 4u, &integ, &rgbWide);
        const double meanTele =
            RenderWithIntegratorCheckFinite(cornellRes, camTele, fovSet, 4u, &integ, &rgbTele);
        const double fovRmse = ComputeImageRmseDouble(rgbWide, rgbTele);
        TEST_ASSERT(meanWide > 0.05 && meanTele > 0.05 && fovRmse > 0.05,
                    "focalLengthMm 24mm vs 85mm failed to produce distinct framing");
    }

    {
        SceneData manyLights = CreateBuiltinScene(BuiltinSceneId::kManyLights);
        SceneResource mlRes;
        mlRes.Build(manyLights, 0u, "", RayTraceBackend::kAuto);

        RenderSettings rsLow;
        rsLow.maxDepth = 4;
        rsLow.enableRestirDI = true;
        rsLow.restirCandidates = 1u;
        rsLow.restirSpatialSamples = 0u;
        rsLow.targetSpp = 4u;

        RenderSettings rsHigh = rsLow;
        rsHigh.restirCandidates = 16u;
        rsHigh.restirSpatialSamples = 4u;

        std::vector<float> rgbLow;
        std::vector<float> rgbHigh;
        const double meanLow = RenderWithIntegratorCheckFinite(mlRes, manyLights.ActiveCamera(),
                                                               rsLow, 4u, &integ, &rgbLow);
        const double meanHigh = RenderWithIntegratorCheckFinite(mlRes, manyLights.ActiveCamera(),
                                                                rsHigh, 4u, &integ, &rgbHigh);
        const double relMeanDiff = std::fabs(meanLow - meanHigh) / std::max(meanHigh, 1e-4);
        const double diffRmse = ComputeImageRmseDouble(rgbLow, rgbHigh);
        TEST_ASSERT(meanLow > 0.05 && meanHigh > 0.05 && relMeanDiff < 0.35 && diffRmse > 1e-3,
                    "restirCandidates/restirSpatialSamples on many_lights oracle failed");
    }

    {
        SceneData bokehSc;
        const uint32_t mEmit = bokehSc.AddMaterial(MakeMatteMaterial(Vec3f(1.0f)));
        AddQuad(bokehSc, Point3f(-0.04f, -0.04f, -2.0f), Point3f(0.04f, -0.04f, -2.0f),
                Point3f(0.04f, 0.04f, -2.0f), Point3f(-0.04f, 0.04f, -2.0f), mEmit,
                Vec3f(80.0f, 80.0f, 80.0f));
        SceneResource bokehRes;
        bokehRes.Build(bokehSc, 0u, "", RayTraceBackend::kAuto);

        CameraParams camRot0{};
        camRot0.position = Point3f(0.0f, 0.0f, 1.5f);
        camRot0.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        camRot0.up = Vec3f(0.0f, 1.0f, 0.0f);
        camRot0.vfovDeg = 45.0f;
        camRot0.lensRadius = 0.25f;
        camRot0.focalDistance = 1.0f;
        camRot0.apertureBlades = 5;

        CameraCliOverrides ovRot0;
        ovRot0.apertureRotationDeg = 0.0f;
        ApplyCameraCliOverrides(ovRot0, &camRot0, kW, kH);

        CameraParams camRot36 = camRot0;
        CameraCliOverrides ovRot36;
        ovRot36.apertureRotationDeg = 36.0f;
        ApplyCameraCliOverrides(ovRot36, &camRot36, kW, kH);

        RenderSettings bokehSet;
        bokehSet.maxDepth = 2;
        bokehSet.targetSpp = 32u;

        std::vector<float> rgbRot0;
        std::vector<float> rgbRot36;
        const double mean0 =
            RenderWithIntegratorCheckFinite(bokehRes, camRot0, bokehSet, 32u, &integ, &rgbRot0);
        const double mean36 =
            RenderWithIntegratorCheckFinite(bokehRes, camRot36, bokehSet, 32u, &integ, &rgbRot36);
        const double bokehRmse = ComputeImageRmseDouble(rgbRot0, rgbRot36);
        const double relEnergyDiff = std::fabs(mean0 - mean36) / std::max(mean0, 1e-4);
        TEST_ASSERT(mean0 > 0.05 && mean36 > 0.05 && relEnergyDiff < 0.15 && bokehRmse > 0.05,
                    "apertureRotation 0 vs 36 deg failed to rotate 5-blade polygonal bokeh");
    }

    std::printf("[PASS] TestP43CliFlagsAndAovRenderOracle\n");
    return true;
}

bool TestP43LiveSceneUpdatesAndPixelProbeGpuOracle() {
    using namespace pbrt;

    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;
    constexpr size_t kPix = static_cast<size_t>(kW) * kH;

    WavefrontIntegrator integ;
    integ.Initialize(kW, kH);

    RenderSettings baseSet;
    baseSet.maxDepth = 4;
    baseSet.targetSpp = 4u;

    SceneData cornell = CreateBuiltinScene(BuiltinSceneId::kCornell);
    SceneResource cornellRes;
    cornellRes.Build(cornell, 0u, "", RayTraceBackend::kAuto);

    std::vector<float> rgbBase;
    const double meanBase = RenderWithIntegratorCheckFinite(cornellRes, cornell.ActiveCamera(),
                                                            baseSet, 4u, &integ, &rgbBase);
    TEST_ASSERT(meanBase > 0.05, "Cornell baseline render mean luminance too low");

    Denoiser denoiser(DenoiserBackendPref::kAuto, cornellRes.Optix().SharedContext());
    TEST_ASSERT(denoiser.IsReady(), "Denoiser failed to initialize for pixel probe test");
    TEST_ASSERT(denoiser.Denoise(kW, kH, integ.Film().linearColor.Data(),
                                 integ.Film().linearAlbedo.Data(), integ.Film().linearNormal.Data(),
                                 integ.Film().denoisedColor.Data(), integ.Stream()),
                "Denoiser failed during pixel probe test");
    CUDA_CHECK(cudaStreamSynchronize(integ.Stream()));

    PixelProbeResult probeBase;
    {
        TEST_ASSERT(!integ.ProbeFilmPixel(kW, 0u, false, &probeBase) &&
                        !integ.ProbeFilmPixel(0u, kH, false, &probeBase) &&
                        !integ.ProbeFilmPixel(0u, 0u, false, nullptr),
                    "ProbeFilmPixel must reject out-of-bounds coordinates and null output");

        const uint32_t px = kW / 2u;
        const uint32_t py = kH / 2u;
        const size_t pix = static_cast<size_t>(py) * kW + px;

        std::vector<float> dlColor(kPix * 3u, 0.0f);
        std::vector<float> dlDenoised(kPix * 3u, 0.0f);
        std::vector<float> dlDepth(kPix, 0.0f);
        std::vector<float> dlPos(kPix * 3u, 0.0f);
        std::vector<float> dlAlbedo(kPix * 3u, 0.0f);
        std::vector<float> dlNormal(kPix * 3u, 0.0f);
        std::vector<float> dlObjId(kPix, 0.0f);
        std::vector<uint32_t> dlSamples(kPix, 0u);
        std::vector<uint32_t> dlHits(kPix, 0u);

        integ.Film().linearColor.Download(dlColor.data(), dlColor.size());
        integ.Film().denoisedColor.Download(dlDenoised.data(), dlDenoised.size());
        integ.Film().linearDepth.Download(dlDepth.data(), dlDepth.size());
        integ.Film().linearPos.Download(dlPos.data(), dlPos.size());
        integ.Film().linearAlbedo.Download(dlAlbedo.data(), dlAlbedo.size());
        integ.Film().linearNormal.Download(dlNormal.data(), dlNormal.size());
        integ.Film().linearObjectId.Download(dlObjId.data(), dlObjId.size());
        integ.Film().pixelSamples.Download(dlSamples.data(), dlSamples.size());
        integ.Film().hitSamples.Download(dlHits.data(), dlHits.size());

        TEST_ASSERT(integ.ProbeFilmPixel(px, py, true, &probeBase),
                    "ProbeFilmPixel failed on center pixel");

        const Vec3f expColor(dlColor[pix * 3u + 0u], dlColor[pix * 3u + 1u],
                             dlColor[pix * 3u + 2u]);
        const Vec3f expDenoised(dlDenoised[pix * 3u + 0u], dlDenoised[pix * 3u + 1u],
                                dlDenoised[pix * 3u + 2u]);
        const Point3f expPos(dlPos[pix * 3u + 0u], dlPos[pix * 3u + 1u], dlPos[pix * 3u + 2u]);
        const Vec3f expAlbedo(dlAlbedo[pix * 3u + 0u], dlAlbedo[pix * 3u + 1u],
                              dlAlbedo[pix * 3u + 2u]);
        const Vec3f expNormal(dlNormal[pix * 3u + 0u], dlNormal[pix * 3u + 1u],
                              dlNormal[pix * 3u + 2u]);
        const uint32_t expObjId = static_cast<uint32_t>(std::lround(std::max(0.0f, dlObjId[pix])));

        TEST_ASSERT(probeBase.valid && probeBase.hasHit && probeBase.x == px && probeBase.y == py &&
                        probeBase.depth > 0.5f && probeBase.depth < 10.0f &&
                        probeBase.sampleCount >= 1u && probeBase.hitCount >= 1u &&
                        probeBase.hasDenoised && Luminance(expDenoised) > 0.01f &&
                        Luminance(probeBase.denoisedRgb) > 0.01f,
                    "ProbeFilmPixel metadata, hit flags, or non-zero denoised output mismatch");
        TEST_ASSERT(Length(probeBase.linearRgb - expColor) < 1e-6f &&
                        Length(probeBase.denoisedRgb - expDenoised) < 1e-6f &&
                        fabsf(probeBase.luminance - Luminance(probeBase.linearRgb)) < 1e-6f &&
                        fabsf(probeBase.depth - dlDepth[pix]) < 1e-6f &&
                        Length(probeBase.worldPos - expPos) < 1e-6f &&
                        Length(probeBase.albedo - expAlbedo) < 1e-6f &&
                        Length(probeBase.normal - expNormal) < 1e-6f &&
                        probeBase.objectId == expObjId && probeBase.sampleCount == dlSamples[pix] &&
                        probeBase.hitCount == dlHits[pix],
                    "ProbeFilmPixel values diverge from resolved GPU film AOV buffers");

        const std::filesystem::path tmpDir = std::filesystem::temp_directory_path();
        const std::string aovHdrPath = (tmpDir / "momonga_p43_aov_normal.hdr").string();
        const std::string aovPfmPath = (tmpDir / "momonga_p43_aov_depth.pfm").string();
        const std::string exrBeautyPath = (tmpDir / "momonga_p43_exr_beauty.exr").string();
        const std::string exrDenPath = (tmpDir / "momonga_p43_exr_denoised.exr").string();
        TempFileGuard gHdr(aovHdrPath);
        TempFileGuard gPfm(aovPfmPath);
        TempFileGuard gExrB(exrBeautyPath);
        TempFileGuard gExrD(exrDenPath);

        ExrWriteOptions singleExrOpts{};
        singleExrOpts.multilayer = false;

        RenderSettings nrmSet = baseSet;
        nrmSet.aovMode = AOVViewMode::kNormal;
        TEST_ASSERT(ExportFilmImage(aovHdrPath, integ, kW, kH, nrmSet, true, singleExrOpts),
                    "ExportFilmImage HDR failed for normal AOV");
        uint32_t nw = 0u;
        uint32_t nh = 0u;
        std::vector<float> hdrNrm;
        TEST_ASSERT(LoadFloatImageFromFile(aovHdrPath, &nw, &nh, &hdrNrm, false) && nw == kW &&
                        nh == kH,
                    "Failed to decode exported normal HDR");
        const Vec3f exportedNrm(hdrNrm[pix * 4u + 0u], hdrNrm[pix * 4u + 1u],
                                hdrNrm[pix * 4u + 2u]);
        TEST_ASSERT(Length(exportedNrm - Max(expNormal, Vec3f(0.0f))) < 0.02f &&
                        Length(exportedNrm - probeBase.denoisedRgb) > 0.2f,
                    "HDR export with kNormal exported denoised beauty instead of normal AOV");

        RenderSettings depSet = baseSet;
        depSet.aovMode = AOVViewMode::kDepth;
        TEST_ASSERT(ExportFilmImage(aovPfmPath, integ, kW, kH, depSet, true, singleExrOpts),
                    "ExportFilmImage PFM failed for depth AOV");
        uint32_t dw = 0u;
        uint32_t dh = 0u;
        std::vector<float> pfmDep;
        TEST_ASSERT(LoadFloatImageFromFile(aovPfmPath, &dw, &dh, &pfmDep, false) && dw == kW &&
                        dh == kH && fabsf(pfmDep[pix * 4u] - dlDepth[pix]) < 1e-4f,
                    "PFM export with kDepth did not match linearDepth");

        RenderSettings beautySet = baseSet;
        beautySet.aovMode = AOVViewMode::kBeauty;
        RenderSettings denSet = baseSet;
        denSet.aovMode = AOVViewMode::kDenoised;
        TEST_ASSERT(ExportFilmExr(exrBeautyPath, integ, kW, kH, beautySet, true, singleExrOpts) &&
                        ExportFilmExr(exrDenPath, integ, kW, kH, denSet, true, singleExrOpts),
                    "Single-layer ExportFilmExr failed");
        ExrReadInfo rdBeauty;
        ExrReadInfo rdDen;
        std::string exrErr;
        TEST_ASSERT(ReadExrFile(exrBeautyPath, &rdBeauty, &exrErr) &&
                        ReadExrFile(exrDenPath, &rdDen, &exrErr),
                    "Failed to read exported single-layer EXRs");
        const Vec3f exrB(rdBeauty.channels.at("R")[pix], rdBeauty.channels.at("G")[pix],
                         rdBeauty.channels.at("B")[pix]);
        const Vec3f exrD(rdDen.channels.at("R")[pix], rdDen.channels.at("G")[pix],
                         rdDen.channels.at("B")[pix]);
        TEST_ASSERT(Length(exrB - expColor) < 1e-4f && Length(exrD - expDenoised) < 1e-4f,
                    "ExportFilmExr did not honor aovMode for beauty vs denoised buffer");
    }

    std::vector<float> rgbMat;
    double meanMat = 0.0;
    {
        cornell.materials[0].albedo = Vec3f(0.10f, 0.15f, 0.85f);
        cornellRes.UpdateMaterials(cornell);
        meanMat = RenderWithIntegratorCheckFinite(cornellRes, cornell.ActiveCamera(), baseSet, 4u,
                                                  &integ, &rgbMat);
        PixelProbeResult probeMat;
        TEST_ASSERT(integ.ProbeFilmPixel(kW / 2u, kH / 2u, false, &probeMat) && probeMat.valid &&
                        probeMat.hasHit,
                    "ProbeFilmPixel failed after UpdateMaterials");
        const double matRmse = ComputeImageRmseDouble(rgbBase, rgbMat);
        const float albDiff = Length(probeMat.albedo - probeBase.albedo);
        TEST_ASSERT(meanMat > 0.02 && matRmse > 0.05 && albDiff > 0.2f,
                    "UpdateMaterials without Build did not measurably change material shading");
    }

    {
        for (GpuAreaLight& al : cornell.areaLights) {
            al.radiance = al.radiance * 4.0f;
            al.power *= 4.0f;
        }
        cornellRes.UpdateLights(cornell);

        std::vector<float> rgb4x;
        const double mean4x = RenderWithIntegratorCheckFinite(cornellRes, cornell.ActiveCamera(),
                                                              baseSet, 4u, &integ, &rgb4x);
        const double scaleRatio = mean4x / std::max(meanMat, 1e-5);
        TEST_ASSERT(std::fabs(scaleRatio - 4.0) < 0.05,
                    "UpdateLights 4x area light scale failed to scale radiance proportionally");

        GpuPunctualLight pointLight{};
        pointLight.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        pointLight.position = Point3f(0.0f, 1.35f, 0.45f);
        pointLight.colorIntensity = Vec3f(25.0f, 25.0f, 25.0f);
        cornell.punctualLights.push_back(pointLight);
        cornellRes.UpdateLights(cornell);
        TEST_ASSERT(cornellRes.PunctualLightCount() == 1u,
                    "UpdateLights did not upload added punctual light");

        std::vector<float> rgbPoint;
        const double meanPoint = RenderWithIntegratorCheckFinite(cornellRes, cornell.ActiveCamera(),
                                                                 baseSet, 4u, &integ, &rgbPoint);
        TEST_ASSERT(meanPoint > mean4x * 1.15,
                    "UpdateLights punctual light addition did not increase scene brightness");

        TEST_ASSERT(OptixBackend::IsAvailable(), "OptiX runtime must be available");
        for (RayTraceBackend be : {RayTraceBackend::kCWBVH8, RayTraceBackend::kOptiX}) {
            SceneData emitSc = CreateBuiltinScene(BuiltinSceneId::kCornell);
            SceneResource emitRes;
            emitRes.Build(emitSc, 0u, "", be);

            std::vector<float> rgbPre;
            const double meanPre = RenderWithIntegratorCheckFinite(emitRes, emitSc.ActiveCamera(),
                                                                   baseSet, 2u, &integ, &rgbPre);
            TEST_ASSERT(meanPre > 0.05, "Cornell pre-edit brightness too low");

            ClearMaterialAreaLights(&emitSc, 3u);
            GpuMaterialExt& extLight = emitSc.EnsureMaterialExt(3u);
            extLight.emissionColor = Vec3f(0.0f);
            extLight.emissionScale = 0.0f;
            RefreshSceneAreaLights(&emitSc);
            emitRes.UpdateMaterials(emitSc);
            emitRes.UpdateLights(emitSc);
            TEST_ASSERT(emitSc.areaLights.empty() && emitRes.LightCount() == 0u,
                        "Disabling Cornell ceiling light left stale area lights");

            std::vector<float> rgbOff;
            const double meanOff = RenderWithIntegratorCheckFinite(emitRes, emitSc.ActiveCamera(),
                                                                   baseSet, 2u, &integ, &rgbOff);
            TEST_ASSERT(meanOff >= 0.0 && meanOff < 1e-4,
                        "Disabling Cornell ceiling light failed to drop brightness to zero");

            GpuMaterialExt& extWall = emitSc.EnsureMaterialExt(0u);
            extWall.emissionColor = Vec3f(2.0f, 1.5f, 1.0f);
            extWall.emissionScale = 1.0f;
            RefreshSceneAreaLights(&emitSc);
            emitRes.UpdateMaterials(emitSc);
            emitRes.UpdateLights(emitSc);
            TEST_ASSERT(!emitSc.areaLights.empty() &&
                            emitRes.LightCount() == static_cast<uint32_t>(emitSc.areaLights.size()),
                        "Enabling matte emission did not populate areaLights / LightBVH");

            std::vector<float> rgbOn;
            const double meanOn = RenderWithIntegratorCheckFinite(emitRes, emitSc.ActiveCamera(),
                                                                  baseSet, 2u, &integ, &rgbOn);
            PixelProbeResult probeOn{};
            TEST_ASSERT(integ.ProbeFilmPixel(kW / 2u, kH / 2u, false, &probeOn) && probeOn.valid &&
                            probeOn.hasHit,
                        "ProbeFilmPixel failed after enabling material emission");
            TEST_ASSERT(
                meanOn > 0.5 && probeOn.linearRgb.x > 1.5f,
                "Enabling matte emission did not sync GPU TriShading.lightId on primary hit");
        }
    }

    {
        SceneData skySc;
        const uint32_t mGround = skySc.AddMaterial(MakeMatteMaterial(Vec3f(0.5f, 0.5f, 0.5f)));
        AddQuad(skySc, {-6.0f, 0.0f, 6.0f}, {6.0f, 0.0f, 6.0f}, {6.0f, 0.0f, -6.0f},
                {-6.0f, 0.0f, -6.0f}, mGround);
        AddSphere(skySc, {0.0f, 0.45f, 0.0f}, 0.45f, mGround, 24, 12);
        CameraParams& skyCam = skySc.ActiveCamera();
        skyCam.position = Point3f(0.0f, 0.8f, 3.0f);
        skyCam.lookAt = Point3f(0.0f, 1.3f, 0.0f);
        skyCam.up = Vec3f(0.0f, 1.0f, 0.0f);
        skyCam.vfovDeg = 55.0f;
        skySc.usePhysicalSky = false;
        skySc.enableSky = false;

        SceneResource skyRes;
        skyRes.Build(skySc, 0u, "", RayTraceBackend::kAuto);

        std::vector<float> rgbDark;
        const double meanDark = RenderWithIntegratorCheckFinite(skyRes, skySc.ActiveCamera(),
                                                                baseSet, 4u, &integ, &rgbDark);
        PixelProbeResult probeDark;
        TEST_ASSERT(integ.ProbeFilmPixel(kW / 2u, 4u, false, &probeDark) && probeDark.valid &&
                        !probeDark.hasHit && probeDark.luminance < 1e-5f && meanDark < 1e-5,
                    "Sky scene without lights or sky must render black");

        skySc.usePhysicalSky = true;
        skySc.physicalSky.sunElevationDeg = 45.0f;
        skySc.physicalSky.sunAzimuthDeg = 20.0f;
        skyRes.UpdateEnvironmentAndSky(skySc);
        TEST_ASSERT(skyRes.HasEnvMap() && skyRes.HasSunDisk(),
                    "UpdateEnvironmentAndSky failed to activate physical sky and sun disk");

        std::vector<float> rgbSky45;
        const double meanSky45 = RenderWithIntegratorCheckFinite(skyRes, skySc.ActiveCamera(),
                                                                 baseSet, 4u, &integ, &rgbSky45);
        PixelProbeResult probeSky45;
        TEST_ASSERT(integ.ProbeFilmPixel(kW / 2u, 4u, false, &probeSky45) && probeSky45.valid &&
                        !probeSky45.hasHit && probeSky45.luminance > 0.1f && meanSky45 > 0.1,
                    "UpdateEnvironmentAndSky physical sky (45 deg) failed to illuminate sky");

        skySc.physicalSky.sunElevationDeg = 5.0f;
        skyRes.UpdateEnvironmentAndSky(skySc);

        std::vector<float> rgbSky5;
        const double meanSky5 = RenderWithIntegratorCheckFinite(skyRes, skySc.ActiveCamera(),
                                                                baseSet, 4u, &integ, &rgbSky5);
        PixelProbeResult probeSky5;
        TEST_ASSERT(integ.ProbeFilmPixel(kW / 2u, 4u, false, &probeSky5) && probeSky5.valid &&
                        !probeSky5.hasHit,
                    "ProbeFilmPixel failed on low-elevation sky");
        const double skyRmse = ComputeImageRmseDouble(rgbSky45, rgbSky5);
        const float skyPixelDiff = Length(probeSky45.linearRgb - probeSky5.linearRgb);
        TEST_ASSERT(
            meanSky5 > 0.02 && skyRmse > 0.05 && skyPixelDiff > 0.1f,
            "UpdateEnvironmentAndSky sun elevation shift (45 -> 5 deg) failed to alter sky");
    }

    {
        SceneData fogSc = CreateBuiltinScene(BuiltinSceneId::kCornell);
        SceneResource fogRes;
        fogRes.Build(fogSc, 0u, "", RayTraceBackend::kAuto);

        RenderSettings fogSet;
        fogSet.maxDepth = 4;
        fogSet.targetSpp = 8u;

        std::vector<float> rgbNoFog;
        const double meanNoFog = RenderWithIntegratorCheckFinite(fogRes, fogSc.ActiveCamera(),
                                                                 fogSet, 8u, &integ, &rgbNoFog);

        fogSc.media.push_back(MakeHomogeneousMedium(Vec3f(0.12f, 0.12f, 0.12f),
                                                    Vec3f(0.55f, 0.55f, 0.55f), 0.0f, kInfinity));
        fogRes.UpdateMedia(fogSc);
        TEST_ASSERT(fogRes.HasMedia() && fogRes.MediumCount() == 1u,
                    "UpdateMedia failed to enable homogeneous fog medium");

        std::vector<float> rgbFog;
        const double meanFog = RenderWithIntegratorCheckFinite(fogRes, fogSc.ActiveCamera(), fogSet,
                                                               8u, &integ, &rgbFog);
        const double fogRmse = ComputeImageRmseDouble(rgbNoFog, rgbFog);
        const double relFogDiff = std::fabs(meanFog - meanNoFog) / std::max(meanNoFog, 1e-4);
        TEST_ASSERT(meanFog > 0.01 && fogRmse > 0.05 && relFogDiff > 0.05,
                    "UpdateMedia homogeneous fog failed to change scene transmittance/radiance");

        SceneData volSc = CreateBuiltinScene(BuiltinSceneId::kVolumes);
        TEST_ASSERT(volSc.media.size() == 3u && volSc.media[0].isBounded == 1u,
                    "kVolumes must start with bounded homogeneous medium");
        const Vec3f origSigmaS = volSc.media[0].sigmaS;
        const Point3f origBMin = volSc.media[0].bMin;
        const Point3f origBMax = volSc.media[0].bMax;

        SceneResource volRes;
        volRes.Build(volSc, 0u, "", RayTraceBackend::kAuto);

        ApplyGlobalFogEdit(&volSc, 0.25f, 0.2f, PhaseFunctionType::kHenyeyGreenstein);
        volRes.UpdateMedia(volSc);
        TEST_ASSERT(volSc.media.size() == 4u && volSc.media[0].isBounded == 1u &&
                        Length(volSc.media[0].sigmaS - origSigmaS) < 1e-6f &&
                        volRes.MediumCount() == 4u,
                    "Adding unbounded fog corrupted kVolumes bounded homogeneous medium");
        std::vector<float> rgbVolFog;
        const double meanVolFog = RenderWithIntegratorCheckFinite(volRes, volSc.ActiveCamera(),
                                                                  baseSet, 2u, &integ, &rgbVolFog);
        TEST_ASSERT(meanVolFog > 0.01, "kVolumes with added global fog failed finite render check");

        ApplyGlobalFogEdit(&volSc, 0.0f, 0.2f, PhaseFunctionType::kHenyeyGreenstein);
        volRes.UpdateMedia(volSc);
        TEST_ASSERT(
            volSc.media.size() == 3u && volSc.media[0].isBounded == 1u &&
                Length(volSc.media[0].sigmaS - origSigmaS) < 1e-6f &&
                Length(volSc.media[0].bMin - origBMin) < 1e-6f &&
                Length(volSc.media[0].bMax - origBMax) < 1e-6f && volRes.MediumCount() == 3u,
            "Removing unbounded fog deleted or altered kVolumes bounded homogeneous medium");
    }

    {
        constexpr uint32_t kProbeW = 128u;
        constexpr uint32_t kProbeH = 128u;
        constexpr uint32_t kCenterX = 64u;
        constexpr uint32_t kCenterY = 64u;
        constexpr uint32_t kLightX = 64u;
        constexpr uint32_t kLightY = 13u;

        SceneData probeCornell = CreateBuiltinScene(BuiltinSceneId::kCornell);
        RenderSettings probeSet;
        probeSet.maxDepth = 4;
        probeSet.pixelFilter = PixelFilterType::kBox;
        probeSet.filterRadius = 0.5f;
        probeSet.targetSpp = 4u;

        std::vector<RayTraceBackend> backends = {RayTraceBackend::kCWBVH8};
        if (OptixBackend::IsAvailable()) {
            backends.push_back(RayTraceBackend::kOptiX);
        }

        bool haveCwbvhPrimary = false;
        PixelBounceTrace cwbvhPrimary{};

        for (RayTraceBackend reqBackend : backends) {
            SceneResource res;
            res.Build(probeCornell, 0u, "", reqBackend);

            WavefrontIntegrator probeInteg;
            probeInteg.Initialize(kProbeW, kProbeH);
            probeInteg.RenderSamples(res, probeCornell.ActiveCamera(), probeSet, 4u);
            probeInteg.ResolveAOVs();

            PixelProbeResult filmBefore{};
            TEST_ASSERT(probeInteg.ProbeFilmPixel(kCenterX, kCenterY, false, &filmBefore) &&
                            filmBefore.valid && filmBefore.hasHit && !filmBefore.hasNonFinite &&
                            filmBefore.sampleCount == 4u && filmBefore.hitCount == 4u &&
                            filmBefore.depth > 3.5f && filmBefore.depth < 5.5f &&
                            filmBefore.luminance > 0.05f &&
                            fabsf(Length(filmBefore.normal) - 1.0f) < 0.05f &&
                            filmBefore.albedo.x > 0.5f && filmBefore.albedo.y > 0.5f &&
                            filmBefore.albedo.z > 0.5f && filmBefore.metallic < 0.05f,
                        "ProbeFilmPixel failed on Cornell center pixel");

            PixelPathTraceResult centerTrace{};
            TEST_ASSERT(probeInteg.ProbePixelPath(res, probeCornell.ActiveCamera(), probeSet,
                                                  kCenterX, kCenterY, &centerTrace) &&
                            centerTrace.valid && !centerTrace.hasNonFinite &&
                            !centerTrace.bounces.empty() && centerTrace.bounces.size() <= 4u,
                        "ProbePixelPath failed on Cornell center pixel");

            const PixelBounceTrace& b0 = centerTrace.bounces[0];
            TEST_ASSERT(
                b0.bounce == 0u && b0.hit && b0.tHit > 3.5f && b0.tHit < 5.5f && b0.primId >= 0 &&
                    b0.instanceId == -1 && b0.materialId == 0 &&
                    b0.materialCategory == ProbeMaterialCategory::kMatte &&
                    fabsf(Length(b0.rayDir) - 1.0f) < 1e-3f &&
                    fabsf(Length(b0.geoNormal) - 1.0f) < 1e-2f &&
                    fabsf(Length(b0.shadingNormal) - 1.0f) < 1e-2f && b0.geoNormal.z > 0.95f &&
                    Length(b0.throughputRGB - Vec3f(1.0f, 1.0f, 1.0f)) < 1e-4f && !b0.hasNonFinite,
                "Cornell center pixel bounce 0 geometry/material/normal oracle mismatch");
            if (centerTrace.bounces.size() > 1u) {
                const PixelBounceTrace& b1 = centerTrace.bounces[1];
                TEST_ASSERT(b0.terminatedReason == ProbeTerminatedReason::kNone &&
                                b0.bsdfPdf > 0.0f && fabsf(Length(b0.nextDir) - 1.0f) < 1e-3f &&
                                Length(b1.rayDir - b0.nextDir) < 1e-3f,
                            "Cornell center bounce 0 -> bounce 1 continuation mismatch");
            }
            TEST_ASSERT(centerTrace.bounces.back().terminatedReason != ProbeTerminatedReason::kNone,
                        "Final probe bounce must record a non-none termination reason");

            // FilmBuffer must be completely untouched by ProbePixelPath
            PixelProbeResult filmAfter{};
            TEST_ASSERT(probeInteg.ProbeFilmPixel(kCenterX, kCenterY, false, &filmAfter) &&
                            filmAfter.valid && filmAfter.sampleCount == filmBefore.sampleCount &&
                            filmAfter.hitCount == filmBefore.hitCount &&
                            Length(filmAfter.linearRgb - filmBefore.linearRgb) == 0.0f &&
                            filmAfter.depth == filmBefore.depth &&
                            filmAfter.roughness == filmBefore.roughness &&
                            filmAfter.metallic == filmBefore.metallic,
                        "ProbePixelPath mutated FilmBuffer state");

            // Ceiling area light pixel must record area_light category, emission, and termination
            PixelPathTraceResult lightTrace{};
            TEST_ASSERT(probeInteg.ProbePixelPath(res, probeCornell.ActiveCamera(), probeSet,
                                                  kLightX, kLightY, &lightTrace) &&
                            lightTrace.valid && !lightTrace.hasNonFinite &&
                            lightTrace.bounces.size() == 1u,
                        "ProbePixelPath failed on Cornell ceiling area light pixel");
            const PixelBounceTrace& lb = lightTrace.bounces[0];
            TEST_ASSERT(lb.hit && lb.primId >= 0 && lb.materialId == 3 &&
                            lb.materialCategory == ProbeMaterialCategory::kAreaLight &&
                            lb.terminatedReason == ProbeTerminatedReason::kAreaLight &&
                            lb.emissionRGB.x > 10.0f && lb.emissionRGB.y > 10.0f &&
                            lb.emissionRGB.z > 8.0f && lb.geoNormal.y < -0.95f,
                        "Cornell ceiling area light bounce oracle mismatch");

            // Out-of-bounds pixel must be rejected cleanly
            PixelPathTraceResult oobTrace{};
            TEST_ASSERT(!probeInteg.ProbePixelPath(res, probeCornell.ActiveCamera(), probeSet,
                                                   kProbeW, kCenterY, &oobTrace),
                        "ProbePixelPath must reject out-of-bounds pixel");

            if (reqBackend == RayTraceBackend::kCWBVH8) {
                cwbvhPrimary = b0;
                haveCwbvhPrimary = true;
            } else if (haveCwbvhPrimary) {
                TEST_ASSERT(b0.primId == cwbvhPrimary.primId &&
                                b0.materialId == cwbvhPrimary.materialId &&
                                b0.materialCategory == cwbvhPrimary.materialCategory &&
                                fabsf(b0.tHit - cwbvhPrimary.tHit) < 1e-4f,
                            "OptiX vs CWBVH8 ProbePixelPath primary hit parity mismatch");
            }

            PixelProbeJsonMetadata meta{probeCornell.name, res.BackendName(), kProbeW, kProbeH, 4u};
            const std::string probeJson = BuildPixelProbeJson(filmBefore, centerTrace, meta);
            TEST_ASSERT(probeJson.find("\"beautyRGB\"") != std::string::npos &&
                            probeJson.find("\"roughness\"") != std::string::npos &&
                            probeJson.find("\"metallic\"") != std::string::npos &&
                            probeJson.find("\"bounces\"") != std::string::npos &&
                            probeJson.find("\"hasNonFinite\": false") != std::string::npos,
                        "BuildPixelProbeJson missing required keys on live GPU probe");
        }

        // Sky/miss pixel trace oracle
        SceneData skyOnly;
        skyOnly.name = "probe_sky_miss";
        const uint32_t mFloor = skyOnly.AddMaterial(MakeMatteMaterial(Vec3f(0.4f)));
        AddQuad(skyOnly, {-4.0f, 0.0f, 4.0f}, {4.0f, 0.0f, 4.0f}, {4.0f, 0.0f, -4.0f},
                {-4.0f, 0.0f, -4.0f}, mFloor);
        CameraParams& scCam = skyOnly.ActiveCamera();
        scCam.position = Point3f(0.0f, 1.0f, 3.0f);
        scCam.lookAt = Point3f(0.0f, 1.8f, 0.0f);
        scCam.up = Vec3f(0.0f, 1.0f, 0.0f);
        scCam.vfovDeg = 50.0f;
        skyOnly.usePhysicalSky = true;
        skyOnly.physicalSky.sunElevationDeg = 40.0f;

        SceneResource skyRes;
        skyRes.Build(skyOnly, 0u, "", RayTraceBackend::kAuto);
        WavefrontIntegrator skyInteg;
        skyInteg.Initialize(kProbeW, kProbeH);
        PixelPathTraceResult missTrace{};
        TEST_ASSERT(skyInteg.ProbePixelPath(skyRes, scCam, probeSet, kCenterX, 4u, &missTrace) &&
                        missTrace.valid && !missTrace.hasNonFinite &&
                        missTrace.bounces.size() == 1u && !missTrace.bounces[0].hit &&
                        missTrace.bounces[0].primId == -1 &&
                        missTrace.bounces[0].materialId == -1 &&
                        missTrace.bounces[0].materialCategory == ProbeMaterialCategory::kNone &&
                        missTrace.bounces[0].terminatedReason == ProbeTerminatedReason::kMiss &&
                        Luminance(missTrace.bounces[0].emissionRGB) > 0.05f,
                    "ProbePixelPath sky miss oracle mismatch");
    }

    std::printf("[PASS] TestP43LiveSceneUpdatesAndPixelProbeGpuOracle\n");
    return true;
}

} // namespace pbrt_tests
