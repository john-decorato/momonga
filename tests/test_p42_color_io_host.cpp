#include "color/color_management.hpp"
#include "color/color_spaces.cuh"
#include "display/image_io.hpp"
#include "display/preview_window.hpp"
#include "gpu/pass_resources.cuh"
#include "scene/texture.hpp"
#include "test_harness.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace pbrt_tests {

namespace {

float MaxAbsDiff(const pbrt::Vec3f& a, const pbrt::Vec3f& b) {
    return pbrt::MaxComponent(pbrt::Abs(a - b));
}

float ChromaSpread(const pbrt::Vec3f& c) {
    float hi = pbrt::MaxComponent(c);
    float lo = fminf(c.x, fminf(c.y, c.z));
    return hi - lo;
}

bool WriteTextFile(const std::string& path, const std::string& content) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    return ofs.good();
}

} // namespace

bool TestP42ColorSpacesGradingAndOcioHost() {
    using namespace pbrt;

    const ColorSpace kAllSpaces[4] = {ColorSpace::kLinearSRGB, ColorSpace::kACEScg,
                                      ColorSpace::kRec2020, ColorSpace::kDisplayP3};
    const Vec3f kProbeColors[4] = {
        Vec3f(1.0f, 1.0f, 1.0f),
        Vec3f(0.8f, 0.2f, 0.1f),
        Vec3f(0.1f, 0.9f, 0.3f),
        Vec3f(0.2f, 0.1f, 0.95f),
    };

    for (ColorSpace cs : kAllSpaces) {
        const ColorSpaceChromaticities chr = GetColorSpaceChromaticities(cs);
        TEST_ASSERT(chr.rX > 0.6f && chr.gY > 0.55f && chr.bY > 0.03f && chr.wX > 0.3f,
                    "ColorSpaceChromaticities out of valid CIE xy bounds");

        const Mat3f fwd = GetLinearSRGBToSpaceMatrix(cs);
        const Mat3f inv = GetSpaceToLinearSRGBMatrix(cs);

        const Vec3f whiteOut = MulMat3f(fwd, Vec3f(1.0f, 1.0f, 1.0f));
        const float whiteErr = MaxAbsDiff(whiteOut, Vec3f(1.0f, 1.0f, 1.0f));
        TEST_ASSERT(whiteErr < 1e-5f, "ColorSpace white-point preservation error >= 1e-5");

        const Mat3f prod = MulMat3f(inv, fwd);
        const Mat3f ident = IdentityMat3f();
        float matErr = 0.0f;
        for (int k = 0; k < 9; ++k) {
            matErr = fmaxf(matErr, fabsf(prod.m[k] - ident.m[k]));
        }
        TEST_ASSERT(matErr < 1e-5f, "ColorSpace M_inv * M deviates from identity >= 1e-5");

        for (const Vec3f& v : kProbeColors) {
            const Vec3f rt = MulMat3f(inv, MulMat3f(fwd, v));
            const float rtErr = MaxAbsDiff(rt, v);
            TEST_ASSERT(rtErr < 1e-5f, "ColorSpace vector round-trip error >= 1e-5");
        }
    }

    const Vec3f redSRGB(1.0f, 0.0f, 0.0f);
    const Vec3f redAces = MulMat3f(GetLinearSRGBToSpaceMatrix(ColorSpace::kACEScg), redSRGB);
    const Vec3f red2020 = MulMat3f(GetLinearSRGBToSpaceMatrix(ColorSpace::kRec2020), redSRGB);
    const Vec3f redP3 = MulMat3f(GetLinearSRGBToSpaceMatrix(ColorSpace::kDisplayP3), redSRGB);
    TEST_ASSERT(redAces.x < 0.70f && redAces.y > 0.05f, "ACEScg red gamut separation failed");
    TEST_ASSERT(red2020.x < 0.70f && red2020.y > 0.05f, "Rec.2020 red gamut separation failed");
    TEST_ASSERT(redP3.x < 0.85f && redP3.y > 0.02f, "Display P3 red gamut separation failed");
    TEST_ASSERT(MaxAbsDiff(redAces, red2020) > 0.01f, "ACEScg and Rec.2020 must be distinct");
    TEST_ASSERT(MaxAbsDiff(red2020, redP3) > 0.10f, "Rec.2020 and Display P3 must be distinct");

    const Vec3f linMid(0.18f, 0.18f, 0.18f);
    const Vec3f srgbMid = LinearToDisplayTransfer(linMid, ColorSpace::kLinearSRGB);
    const Vec3f rec2020Mid = LinearToDisplayTransfer(linMid, ColorSpace::kRec2020);
    const float srgbExpected = 1.055f * powf(0.18f, 1.0f / 2.4f) - 0.055f;
    const float rec2020Expected = 1.09929683f * powf(0.18f, 0.45f) - 0.09929683f;
    TEST_ASSERT(fabsf(srgbMid.x - srgbExpected) < 1e-5f, "sRGB OETF mismatch at 0.18");
    TEST_ASSERT(fabsf(rec2020Mid.x - rec2020Expected) < 1e-5f, "Rec.2020 OETF mismatch at 0.18");
    TEST_ASSERT(fabsf(srgbMid.x - rec2020Mid.x) > 0.04f,
                "sRGB and Rec.2020 OETF should differ meaningfully at 0.18");
    TEST_ASSERT(
        MaxAbsDiff(LinearToDisplayTransfer(Vec3f(0.0f), ColorSpace::kRec2020), Vec3f(0.0f)) < 1e-6f,
        "Rec.2020 OETF zero endpoint mismatch");
    TEST_ASSERT(
        MaxAbsDiff(LinearToDisplayTransfer(Vec3f(1.0f), ColorSpace::kRec2020), Vec3f(1.0f)) < 1e-5f,
        "Rec.2020 OETF unity endpoint mismatch");

    TEST_ASSERT(TryParseEnumDescriptor(kColorSpaceDescriptors, "srgb") == ColorSpace::kLinearSRGB,
                "ColorSpace descriptor parse failed for srgb");
    TEST_ASSERT(TryParseEnumDescriptor(kColorSpaceDescriptors, "acescg") == ColorSpace::kACEScg,
                "ColorSpace descriptor parse failed for acescg");
    TEST_ASSERT(TryParseEnumDescriptor(kColorSpaceDescriptors, "rec2020") == ColorSpace::kRec2020,
                "ColorSpace descriptor parse failed for rec2020");
    TEST_ASSERT(TryParseEnumDescriptor(kColorSpaceDescriptors, "display-p3") ==
                    ColorSpace::kDisplayP3,
                "ColorSpace descriptor parse failed for display-p3");
    TEST_ASSERT(TryParseEnumDescriptor(kAgXLookDescriptors, "none") == AgXLook::kNone,
                "AgXLook descriptor parse failed for none");
    TEST_ASSERT(TryParseEnumDescriptor(kAgXLookDescriptors, "punchy") == AgXLook::kPunchy,
                "AgXLook descriptor parse failed for punchy");
    TEST_ASSERT(TryParseEnumDescriptor(kAgXLookDescriptors, "golden") == AgXLook::kGolden,
                "AgXLook descriptor parse failed for golden");

    const Mat3f wbId = BuildWhiteBalanceMatrix(6500.0f, 0.0f);
    const Mat3f identMat = IdentityMat3f();
    float wbIdErr = 0.0f;
    for (int k = 0; k < 9; ++k) {
        wbIdErr = fmaxf(wbIdErr, fabsf(wbId.m[k] - identMat.m[k]));
    }
    TEST_ASSERT(wbIdErr < 1e-6f, "WB matrix must be exact identity at 6500K / 0 tint");

    const Mat3f wbNear = BuildWhiteBalanceMatrix(6502.0f, 0.0f);
    const Vec3f nearW = MulMat3f(wbNear, Vec3f(1.0f, 1.0f, 1.0f));
    TEST_ASSERT(MaxAbsDiff(nearW, Vec3f(1.0f, 1.0f, 1.0f)) < 2e-3f,
                "WB matrix must be continuous around 6500K");

    const Vec3f wb4000 = MulMat3f(BuildWhiteBalanceMatrix(4000.0f, 0.0f), Vec3f(1.0f, 1.0f, 1.0f));
    const Vec3f wb9000 = MulMat3f(BuildWhiteBalanceMatrix(9000.0f, 0.0f), Vec3f(1.0f, 1.0f, 1.0f));
    TEST_ASSERT(wb4000.x / wb4000.z < 0.5f, "4000K WB should cool D65 white (R/B < 0.5)");
    TEST_ASSERT(wb9000.x / wb9000.z > 1.3f, "9000K WB should warm D65 white (R/B > 1.3)");

    const Vec3f wbGreen =
        MulMat3f(BuildWhiteBalanceMatrix(6500.0f, -0.5f), Vec3f(1.0f, 1.0f, 1.0f));
    const Vec3f wbMagenta =
        MulMat3f(BuildWhiteBalanceMatrix(6500.0f, 0.5f), Vec3f(1.0f, 1.0f, 1.0f));
    TEST_ASSERT(wbGreen.y > wbGreen.x && wbGreen.y > wbGreen.z,
                "Negative WB tint should shift white toward green");
    TEST_ASSERT(wbMagenta.y < wbMagenta.x && wbMagenta.y < wbMagenta.z,
                "Positive WB tint should shift white toward magenta");

    const float kWbTemps[6] = {2000.0f, 2500.0f, 4000.0f, 6500.0f, 9000.0f, 15000.0f};
    const float kWbTints[5] = {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f};
    for (float tk : kWbTemps) {
        for (float tt : kWbTints) {
            const Mat3f wbM = BuildWhiteBalanceMatrix(tk, tt);
            for (int k = 0; k < 9; ++k) {
                TEST_ASSERT(std::isfinite(wbM.m[k]) && fabsf(wbM.m[k]) < 15.0f,
                            "WB matrix entry exploded or became non-finite on valid slider domain");
            }
            const Vec3f adaptedWhite = MulMat3f(wbM, Vec3f(1.0f, 1.0f, 1.0f));
            TEST_ASSERT(IsFinite(adaptedWhite) && fabsf(adaptedWhite.x) < 15.0f &&
                            fabsf(adaptedWhite.y) < 15.0f && fabsf(adaptedWhite.z) < 15.0f &&
                            Luminance(Max(adaptedWhite, Vec3f(0.0f))) > 0.1f,
                        "WB adapted white out of physically bounded range");
        }
    }

    const float kHdrRamp[9] = {0.01f, 0.05f, 0.18f, 0.5f, 1.0f, 2.0f, 4.0f, 8.0f, 16.0f};
    const AgXLook kLooks[3] = {AgXLook::kNone, AgXLook::kPunchy, AgXLook::kGolden};
    for (AgXLook look : kLooks) {
        float prevLuma = -1.0f;
        for (float v : kHdrRamp) {
            const Vec3f out = EvalAgXTonemap(Vec3f(v, v, v), look);
            TEST_ASSERT(IsFinite(out), "AgX output must be finite");
            TEST_ASSERT(out.x >= 0.0f && out.y >= 0.0f && out.z >= 0.0f && out.x <= 1.0f &&
                            out.y <= 1.0f && out.z <= 1.0f,
                        "AgX output out of [0, 1]");
            const float luma = Luminance(out);
            TEST_ASSERT(luma > prevLuma,
                        "AgX luminance must increase monotonically along HDR ramp");
            prevLuma = luma;
        }
    }

    const Vec3f midGray(0.18f, 0.18f, 0.18f);
    const Vec3f agxBaseMid = EvalAgXTonemap(midGray, AgXLook::kNone);
    const Vec3f agxPunchyMid = EvalAgXTonemap(midGray, AgXLook::kPunchy);
    const Vec3f agxGoldenMid = EvalAgXTonemap(midGray, AgXLook::kGolden);
    TEST_ASSERT(Luminance(agxPunchyMid) < Luminance(agxBaseMid) - 0.02f,
                "AgX Punchy should deepen midtones relative to Base");
    TEST_ASSERT(agxGoldenMid.x > agxGoldenMid.y && agxGoldenMid.y > agxGoldenMid.z + 0.05f,
                "AgX Golden should impart warm R > G > B cast on neutral midtones");

    const Vec3f warmSample(0.6f, 0.25f, 0.12f);
    const Vec3f agxBaseCol = EvalAgXTonemap(warmSample, AgXLook::kNone);
    const Vec3f agxPunchyCol = EvalAgXTonemap(warmSample, AgXLook::kPunchy);
    const Vec3f agxGoldenCol = EvalAgXTonemap(warmSample, AgXLook::kGolden);
    const float satBase = ChromaSpread(agxBaseCol) / fmaxf(1e-4f, Luminance(agxBaseCol));
    const float satPunchy = ChromaSpread(agxPunchyCol) / fmaxf(1e-4f, Luminance(agxPunchyCol));
    TEST_ASSERT(satPunchy > satBase * 1.15f, "AgX Punchy must boost relative chroma over Base");
    TEST_ASSERT(MaxAbsDiff(agxGoldenCol, agxBaseCol) > 0.05f,
                "AgX Golden must visibly differ from Base");

    const Vec3f negGuard = EvalAgXTonemap(Vec3f(-2.0f, -0.5f, 0.0f), AgXLook::kPunchy);
    TEST_ASSERT(IsFinite(negGuard) && negGuard.x >= 0.0f, "AgX must guard negative inputs");
    TEST_ASSERT(Luminance(EvalACESFitted(Vec3f(4.0f))) > Luminance(EvalACESFitted(Vec3f(0.18f))),
                "ACESFitted must increase monotonically");
    TEST_ASSERT(Luminance(EvalPBRNeutralTonemap(Vec3f(4.0f))) >
                    Luminance(EvalPBRNeutralTonemap(Vec3f(0.18f))),
                "PBRNeutral must increase monotonically");

    const Vec3f gradeProbe(0.75f, 0.30f, 0.15f);
    const Vec3f gradeId = ApplyColorGrading(gradeProbe, identMat, false, 1.0f, 1.0f, Vec3f(0.0f),
                                            Vec3f(1.0f), Vec3f(1.0f), 0.0f);
    TEST_ASSERT(MaxAbsDiff(gradeId, gradeProbe) < 1e-6f,
                "ColorGrading default parameters must be exact identity");

    const Vec3f pivotOut = ApplyColorGrading(Vec3f(0.18f), identMat, false, 2.2f, 1.0f, Vec3f(0.0f),
                                             Vec3f(1.0f), Vec3f(1.0f), 0.0f);
    TEST_ASSERT(MaxAbsDiff(pivotOut, Vec3f(0.18f)) < 1e-5f,
                "ColorGrading contrast must leave 0.18 pivot invariant");
    const Vec3f darkOut = ApplyColorGrading(Vec3f(0.05f), identMat, false, 2.0f, 1.0f, Vec3f(0.0f),
                                            Vec3f(1.0f), Vec3f(1.0f), 0.0f);
    const Vec3f brightOut = ApplyColorGrading(Vec3f(0.50f), identMat, false, 2.0f, 1.0f,
                                              Vec3f(0.0f), Vec3f(1.0f), Vec3f(1.0f), 0.0f);
    TEST_ASSERT(darkOut.x < 0.05f && brightOut.x > 0.50f,
                "ColorGrading contrast > 1 must darken < 0.18 and brighten > 0.18");

    const Vec3f desat = ApplyColorGrading(gradeProbe, identMat, false, 1.0f, 0.0f, Vec3f(0.0f),
                                          Vec3f(1.0f), Vec3f(1.0f), 0.0f);
    const float expLuma = 0.2126f * gradeProbe.x + 0.7152f * gradeProbe.y + 0.0722f * gradeProbe.z;
    TEST_ASSERT(MaxAbsDiff(desat, Vec3f(expLuma)) < 1e-5f,
                "ColorGrading saturation=0 must equal Rec.709 luminance gray");

    const Vec3f hue360 = ApplyColorGrading(gradeProbe, identMat, false, 1.0f, 1.0f, Vec3f(0.0f),
                                           Vec3f(1.0f), Vec3f(1.0f), 360.0f);
    TEST_ASSERT(MaxAbsDiff(hue360, gradeProbe) < 1e-5f,
                "ColorGrading hueShift=360 must be identity");
    const Vec3f hue120 = ApplyColorGrading(gradeProbe, identMat, false, 1.0f, 1.0f, Vec3f(0.0f),
                                           Vec3f(1.0f), Vec3f(1.0f), 120.0f);
    const Vec3f expectedHue120(gradeProbe.z, gradeProbe.x, gradeProbe.y);
    TEST_ASSERT(MaxAbsDiff(hue120, expectedHue120) < 1e-5f,
                "ColorGrading hueShift=120 must cyclically rotate RGB channels");

    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const Vec3f nanSanitized = ApplyColorGrading(Vec3f(kNan, 0.5f, 0.25f), identMat, false, 1.0f,
                                                 1.0f, Vec3f(0.0f), Vec3f(1.0f), Vec3f(1.0f), 0.0f);
    TEST_ASSERT(IsFinite(nanSanitized) && nanSanitized.x == 0.0f &&
                    fabsf(nanSanitized.y - 0.5f) < 1e-6f,
                "ColorGrading must sanitize NaN inputs");

    ColorManagementConfig defaultCfg;
    TEST_ASSERT(!defaultCfg.HasColorGrade() && !defaultCfg.HasOcio() && !defaultCfg.HasLut(),
                "Default ColorManagementConfig must have no active grading/OCIO/LUT");
    ColorManagementConfig gradedCfg = defaultCfg;
    gradedCfg.contrast = 1.25f;
    TEST_ASSERT(gradedCfg.HasColorGrade(), "Modified contrast must activate HasColorGrade()");

    std::vector<Vec3f> hdrSamples;
    for (float v : kHdrRamp) {
        hdrSamples.emplace_back(v, v, v);
        hdrSamples.emplace_back(v, v * 0.45f, v * 0.15f);
        hdrSamples.emplace_back(v * 0.2f, v * 0.9f, v * 0.4f);
        hdrSamples.emplace_back(v * 0.15f, v * 0.35f, v);
    }

    auto verifyOcioLutVsCpu = [&](const ColorManagementConfig& cfg, uint32_t lutSize,
                                  const char* label, float maxTol, float rmsTol) -> bool {
        BakedColorLut3D lut;
        std::string err;
        TEST_ASSERT(BakeColorTransformToLut3D(cfg, lutSize, &lut, &err), err.c_str());
        TEST_ASSERT(lut.Valid() && lut.size == lutSize &&
                        lut.stage == LutStage::kSceneToDisplayOcio &&
                        lut.shaperMode == LutShaperMode::kLog2Ev,
                    "Baked OCIO LUT metadata mismatch");

        std::vector<float> cpuBuf(hdrSamples.size() * 3u, 0.0f);
        for (size_t i = 0u; i < hdrSamples.size(); ++i) {
            cpuBuf[i * 3u + 0u] = hdrSamples[i].x;
            cpuBuf[i * 3u + 1u] = hdrSamples[i].y;
            cpuBuf[i * 3u + 2u] = hdrSamples[i].z;
        }
        TEST_ASSERT(ApplyOcioCpuDirect(cfg, cpuBuf.data(), hdrSamples.size(), &err), err.c_str());

        float maxErr = 0.0f;
        double sumSqErr = 0.0;
        for (size_t i = 0u; i < hdrSamples.size(); ++i) {
            const Vec3f ref(cpuBuf[i * 3u + 0u], cpuBuf[i * 3u + 1u], cpuBuf[i * 3u + 2u]);
            const Vec3f sampled = SampleLut3DHost(lut.rgbaData.data(), lut.size, hdrSamples[i],
                                                  lut.domainMin, lut.domainMax, lut.shaperMode);
            TEST_ASSERT(IsFinite(ref) && IsFinite(sampled), "OCIO output must be finite");
            const Vec3f d = Abs(sampled - ref);
            maxErr = fmaxf(maxErr, MaxComponent(d));
            sumSqErr += static_cast<double>(d.x * d.x + d.y * d.y + d.z * d.z);
        }
        const float rmsErr =
            static_cast<float>(std::sqrt(sumSqErr / static_cast<double>(hdrSamples.size() * 3u)));
        std::printf("  [P4.2 OCIO] %s (%u^3): maxErr=%.6f, rmsErr=%.6f\n", label, lutSize, maxErr,
                    rmsErr);
        TEST_ASSERT(maxErr < maxTol, "OCIO baked LUT maxErr exceeded tolerance vs CPUProcessor");
        TEST_ASSERT(rmsErr < rmsTol, "OCIO baked LUT rmsErr exceeded tolerance vs CPUProcessor");
        return true;
    };

    ColorManagementConfig cgCfg;
    cgCfg.ocioConfig = "builtin://cg";
    TEST_ASSERT(verifyOcioLutVsCpu(cgCfg, 65u, "builtin://cg", 0.005f, 0.0015f),
                "builtin://cg OCIO LUT accuracy verification failed");

    ColorManagementConfig studioCfg;
    studioCfg.ocioConfig = "builtin://studio";
    TEST_ASSERT(verifyOcioLutVsCpu(studioCfg, 33u, "builtin://studio", 0.012f, 0.003f),
                "builtin://studio OCIO LUT accuracy verification failed");
    TEST_ASSERT(cgCfg.CacheKey() != studioCfg.CacheKey(),
                "Distinct OCIO configs must produce distinct CacheKey()");

    const std::filesystem::path tmpDir = std::filesystem::temp_directory_path();
    const std::string customOcioPath = (tmpDir / "momonga_p42_test_config.ocio").string();
    TempFileGuard ocioGuard(customOcioPath);

    const std::string customOcioYaml = "ocio_profile_version: 2\n"
                                       "\n"
                                       "roles:\n"
                                       "  scene_linear: Linear sRGB\n"
                                       "  default: Linear sRGB\n"
                                       "\n"
                                       "displays:\n"
                                       "  TestDisplay:\n"
                                       "    - !<View> {name: Gamma2, colorspace: DisplayGamma2}\n"
                                       "\n"
                                       "active_displays: [TestDisplay]\n"
                                       "active_views: [Gamma2]\n"
                                       "\n"
                                       "looks:\n"
                                       "  - !<Look>\n"
                                       "    name: WarmScale\n"
                                       "    process_space: Linear sRGB\n"
                                       "    transform: !<MatrixTransform> {matrix: [1.2, 0, 0, 0, "
                                       "0, 1.0, 0, 0, 0, 0, 0.7, 0, 0, 0, 0, 1]}\n"
                                       "\n"
                                       "colorspaces:\n"
                                       "  - !<ColorSpace>\n"
                                       "    name: Linear sRGB\n"
                                       "    bitdepth: 32f\n"
                                       "\n"
                                       "  - !<ColorSpace>\n"
                                       "    name: DisplayGamma2\n"
                                       "    bitdepth: 32f\n"
                                       "    from_scene_reference: !<ExponentTransform> {value: "
                                       "[0.5, 0.5, 0.5, 1.0]}\n";

    TEST_ASSERT(WriteTextFile(customOcioPath, customOcioYaml),
                "Failed to write temporary custom .ocio config");

    ColorManagementConfig customOcioCfg;
    customOcioCfg.ocioConfig = customOcioPath;
    customOcioCfg.ocioDisplay = "TestDisplay";
    customOcioCfg.ocioView = "Gamma2";

    float customPx[3] = {0.25f, 0.64f, 0.09f};
    std::string err;
    TEST_ASSERT(ApplyOcioCpuDirect(customOcioCfg, customPx, 1u, &err), err.c_str());
    TEST_ASSERT(MaxAbsDiff(Vec3f(customPx[0], customPx[1], customPx[2]), Vec3f(0.5f, 0.8f, 0.3f)) <
                    1e-4f,
                "Custom .ocio Gamma2 view did not match sqrt(c)");

    ColorManagementConfig customLookCfg = customOcioCfg;
    customLookCfg.ocioLook = "WarmScale";
    float lookPx[3] = {0.25f, 0.64f, 0.09f};
    TEST_ASSERT(ApplyOcioCpuDirect(customLookCfg, lookPx, 1u, &err), err.c_str());
    const Vec3f expectedLook(sqrtf(1.2f * 0.25f), sqrtf(0.64f), sqrtf(0.7f * 0.09f));
    TEST_ASSERT(MaxAbsDiff(Vec3f(lookPx[0], lookPx[1], lookPx[2]), expectedLook) < 1e-4f,
                "Custom .ocio WarmScale look override did not match analytic expectation");

    BakedColorLut3D customLut;
    TEST_ASSERT(BakeColorTransformToLut3D(customLookCfg, 65u, &customLut, &err), err.c_str());
    const Vec3f customLutVal =
        SampleLut3DHost(customLut.rgbaData.data(), customLut.size, Vec3f(0.25f, 0.64f, 0.09f),
                        customLut.domainMin, customLut.domainMax, customLut.shaperMode);
    TEST_ASSERT(MaxAbsDiff(customLutVal, expectedLook) < 2e-3f,
                "Custom .ocio baked LUT did not match look-overridden transform");

    const std::string cubePath = (tmpDir / "momonga_p42_test_lut.cube").string();
    TempFileGuard cubeGuard(cubePath);

    constexpr uint32_t kCubeN = 9u;
    std::string cubeText = "TITLE \"Momonga P42 Affine Test\"\n"
                           "LUT_3D_SIZE 9\n"
                           "DOMAIN_MIN 0.0 0.0 0.0\n"
                           "DOMAIN_MAX 1.0 1.0 1.0\n";
    auto evalAffineCube = [](float r, float g, float b) -> Vec3f {
        return Vec3f(0.80f * r + 0.15f * g + 0.05f * b, 0.10f * r + 0.75f * g + 0.15f * b,
                     0.05f * r + 0.10f * g + 0.85f * b);
    };
    char lineBuf[128] = {};
    for (uint32_t bi = 0u; bi < kCubeN; ++bi) {
        const float bf = static_cast<float>(bi) / static_cast<float>(kCubeN - 1u);
        for (uint32_t gi = 0u; gi < kCubeN; ++gi) {
            const float gf = static_cast<float>(gi) / static_cast<float>(kCubeN - 1u);
            for (uint32_t ri = 0u; ri < kCubeN; ++ri) {
                const float rf = static_cast<float>(ri) / static_cast<float>(kCubeN - 1u);
                const Vec3f out = evalAffineCube(rf, gf, bf);
                std::snprintf(lineBuf, sizeof(lineBuf), "%.6f %.6f %.6f\n", out.x, out.y, out.z);
                cubeText += lineBuf;
            }
        }
    }
    TEST_ASSERT(WriteTextFile(cubePath, cubeText), "Failed to write temporary .cube LUT");

    ColorManagementConfig cubeCfg;
    cubeCfg.lutPath = cubePath;
    BakedColorLut3D bakedCube;
    TEST_ASSERT(BakeColorTransformToLut3D(cubeCfg, 17u, &bakedCube, &err), err.c_str());
    TEST_ASSERT(bakedCube.Valid() && bakedCube.stage == LutStage::kPostTonemapDisplayLut &&
                    bakedCube.shaperMode == LutShaperMode::kLinear,
                "Baked .cube LUT metadata mismatch");

    const Vec3f cubeProbes[4] = {
        Vec3f(0.0f, 0.0f, 0.0f),
        Vec3f(1.0f, 1.0f, 1.0f),
        Vec3f(0.23f, 0.67f, 0.41f),
        Vec3f(0.89f, 0.12f, 0.54f),
    };
    float maxCubeErr = 0.0f;
    for (const Vec3f& p : cubeProbes) {
        const Vec3f expected = evalAffineCube(p.x, p.y, p.z);
        const Vec3f sampled =
            SampleLut3DHost(bakedCube.rgbaData.data(), bakedCube.size, p, bakedCube.domainMin,
                            bakedCube.domainMax, bakedCube.shaperMode);
        maxCubeErr = fmaxf(maxCubeErr, MaxAbsDiff(sampled, expected));

        float cpuCube[3] = {p.x, p.y, p.z};
        TEST_ASSERT(ApplyOcioCpuDirect(cubeCfg, cpuCube, 1u, &err), err.c_str());
        TEST_ASSERT(MaxAbsDiff(Vec3f(cpuCube[0], cpuCube[1], cpuCube[2]), expected) < 1e-4f,
                    "Direct CPU .cube LUT evaluation mismatch");
    }
    std::printf("  [P4.2 CUBE] affine 17^3 LUT maxErr=%.6f\n", maxCubeErr);
    TEST_ASSERT(maxCubeErr < 1e-4f, "Baked .cube 3D LUT lookup error >= 1e-4");

    BakedColorLut3D failLut;
    std::string failErr;

    ColorManagementConfig badOcio;
    badOcio.ocioConfig = (tmpDir / "momonga_nonexistent_config_12345.ocio").string();
    TEST_ASSERT(!BakeColorTransformToLut3D(badOcio, 17u, &failLut, &failErr),
                "Nonexistent .ocio config must fail");
    TEST_ASSERT(!failErr.empty(), "Nonexistent .ocio failure must provide error message");

    failErr.clear();
    ColorManagementConfig badCube;
    badCube.lutPath = (tmpDir / "momonga_nonexistent_lut_12345.cube").string();
    TEST_ASSERT(!BakeColorTransformToLut3D(badCube, 17u, &failLut, &failErr),
                "Nonexistent .cube LUT must fail");
    TEST_ASSERT(!failErr.empty(), "Nonexistent .cube failure must provide error message");

    failErr.clear();
    ColorManagementConfig badView;
    badView.ocioConfig = "builtin://cg";
    badView.ocioView = "NonexistentViewName_XYZ";
    TEST_ASSERT(!BakeColorTransformToLut3D(badView, 17u, &failLut, &failErr),
                "Invalid OCIO view name must fail");
    TEST_ASSERT(!failErr.empty(), "Invalid OCIO view failure must provide error message");

    failErr.clear();
    ColorManagementConfig badInputSpace;
    badInputSpace.ocioConfig = "builtin://cg";
    badInputSpace.ocioInputSpace = "NonexistentInputSpace_XYZ";
    TEST_ASSERT(!BakeColorTransformToLut3D(badInputSpace, 17u, &failLut, &failErr),
                "Invalid OCIO input space must fail");
    TEST_ASSERT(!failErr.empty(), "Invalid OCIO input space failure must provide error message");

    std::printf("[PASS] TestP42ColorSpacesGradingAndOcioHost\n");
    return true;
}

bool TestP42ImageIoFormatsAndExrHost() {
    using namespace pbrt;

    const std::filesystem::path tmpDir = std::filesystem::temp_directory_path();
    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 48u;
    const size_t kPix = static_cast<size_t>(kW) * kH;

    std::vector<float> beautyRgba(kPix * 4u, 0.0f);
    std::vector<float> albedoRgb(kPix * 3u, 0.0f);
    std::vector<float> depthZ(kPix, 0.0f);
    std::vector<float> cryptoObj(kPix * 4u, 0.0f);

    const uint32_t hashA = 0x3F123457u;
    const uint32_t hashB = 0x40A5B6C7u;
    for (uint32_t y = 0u; y < kH; ++y) {
        const float v = static_cast<float>(y) / static_cast<float>(kH - 1u);
        for (uint32_t x = 0u; x < kW; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(kW - 1u);
            const size_t idx = static_cast<size_t>(y) * kW + x;
            const float dx = u - 0.5f;
            const float dy = v - 0.5f;
            const float spot = 4.0f * expf(-(dx * dx + dy * dy) * 30.0f);
            beautyRgba[idx * 4u + 0u] = 0.1f + 0.8f * u + spot;
            beautyRgba[idx * 4u + 1u] = 0.1f + 0.7f * v + 0.5f * spot;
            beautyRgba[idx * 4u + 2u] = 0.2f + 0.5f * (1.0f - u) + 0.25f * spot;
            beautyRgba[idx * 4u + 3u] = (x < kW / 2u) ? 1.0f : 0.5f;

            albedoRgb[idx * 3u + 0u] = 0.25f + 0.5f * u;
            albedoRgb[idx * 3u + 1u] = 0.30f + 0.4f * v;
            albedoRgb[idx * 3u + 2u] = 0.60f - 0.3f * u;

            depthZ[idx] = 100.12345f + static_cast<float>(idx) * 0.0137f;

            const uint32_t hBits = ((x + y) % 2u == 0u) ? hashA : hashB;
            cryptoObj[idx * 4u + 0u] = CryptoBitsToFloat(hBits);
            cryptoObj[idx * 4u + 1u] = 0.75f;
            cryptoObj[idx * 4u + 2u] = CryptoBitsToFloat(hashB);
            cryptoObj[idx * 4u + 3u] = 0.25f;
        }
    }

    const std::vector<ExrLayer> baseLayers = {
        {"", beautyRgba.data(), 4u, false},
        {"albedo", albedoRgb.data(), 3u, false},
        {"depth", depthZ.data(), 1u, true},
    };
    const std::vector<ExrLayer> cryptoLayers = {
        {"", beautyRgba.data(), 4u, false},
        {"albedo", albedoRgb.data(), 3u, false},
        {"depth", depthZ.data(), 1u, true},
        {"crypto_object00", cryptoObj.data(), 4u, true},
    };
    const std::vector<ExrStringAttr> cryptoAttrs = {
        {"cryptomatte/abcdef0/name", "crypto_object"},
        {"cryptomatte/abcdef0/manifest", "{\"sphere\":\"3f123457\",\"box\":\"40a5b6c7\"}"},
    };

    CameraParams cam{};
    cam.position = Point3f(1.5f, 2.25f, 5.0f);
    cam.lookAt = Point3f(0.0f, 0.5f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 48.0f;
    cam.focalDistance = 4.2f;
    cam.lensRadius = 0.02f;
    cam.shutterOpen = 0.1f;
    cam.shutterClose = 0.9f;

    const ExrMetadata meta =
        BuildExrMetadata(cam, kW, kH, "p42_unit_scene", "path", "OptiX", "OIDN", "agx",
                         ColorSpace::kACEScg, 128u, 8, 42.5f, 0.5f, 0.3f, true);

    const ExrCompression kComps[6] = {
        ExrCompression::kNone, ExrCompression::kRle, ExrCompression::kZips,
        ExrCompression::kZip,  ExrCompression::kPiz, ExrCompression::kDwaa,
    };
    const ExrPixelType kTypes[2] = {ExrPixelType::kFloat, ExrPixelType::kHalf};

    uintmax_t noneFloatSize = 0u;
    uintmax_t noneHalfSize = 0u;

    for (ExrPixelType pt : kTypes) {
        for (ExrCompression comp : kComps) {
            const std::string compName = EnumCliName(kExrCompressionDescriptors, comp);
            const std::string ptName = EnumCliName(kExrPixelTypeDescriptors, pt);
            const std::string exrPath =
                (tmpDir / ("momonga_p42_exr_" + compName + "_" + ptName + ".exr")).string();
            TempFileGuard guard(exrPath);

            ExrWriteOptions opts{};
            opts.compression = comp;
            opts.pixelType = pt;
            opts.dwaCompressionLevel = 45.0f;
            opts.multilayer = true;
            opts.includeAlpha = true;
            opts.colorSpace = ColorSpace::kACEScg;

            const std::vector<ExrLayer>& testLayers =
                (comp == ExrCompression::kDwaa) ? baseLayers : cryptoLayers;
            TEST_ASSERT(SaveMultiLayerEXR(exrPath, kW, kH, testLayers, cryptoAttrs, opts, &meta),
                        "SaveMultiLayerEXR failed");

            const uintmax_t fileSize = std::filesystem::file_size(exrPath);
            TEST_ASSERT(fileSize > 128u, "Written EXR file is unexpectedly tiny");
            if (comp == ExrCompression::kNone && pt == ExrPixelType::kFloat) {
                noneFloatSize = fileSize;
            } else if (comp == ExrCompression::kNone && pt == ExrPixelType::kHalf) {
                noneHalfSize = fileSize;
            }

            ExrReadInfo rd;
            std::string err;
            TEST_ASSERT(ReadExrFile(exrPath, &rd, &err), err.c_str());
            TEST_ASSERT(rd.width == kW && rd.height == kH, "ReadExrFile dimensions mismatch");
            TEST_ASSERT(rd.compression == comp, "ReadExrFile compression mismatch");

            TEST_ASSERT(rd.channelPixelTypes.at("R") == pt, "Beauty R channel pixelType mismatch");
            TEST_ASSERT(rd.channelPixelTypes.at("depth.Z") == ExrPixelType::kFloat,
                        "depth.Z must remain FLOAT even in HALF mode");
            if (comp != ExrCompression::kDwaa) {
                TEST_ASSERT(rd.channelPixelTypes.at("crypto_object00.R") == ExrPixelType::kFloat,
                            "crypto_object00.R must remain FLOAT even in HALF mode");
            }

            TEST_ASSERT(rd.stringAttrs.at("software") == "Momonga Wavefront Path Tracer",
                        "EXR software attribute mismatch");
            TEST_ASSERT(rd.stringAttrs.at("momonga.scene") == "p42_unit_scene",
                        "EXR scene attribute mismatch");
            TEST_ASSERT(rd.stringAttrs.at("momonga.colorSpace") == "acescg",
                        "EXR colorSpace attribute mismatch");
            TEST_ASSERT(rd.stringAttrs.at("cryptomatte/abcdef0/name") == "crypto_object",
                        "EXR Cryptomatte string attribute mismatch");
            TEST_ASSERT(rd.intAttrs.at("momonga.spp") == 128, "EXR spp int attribute mismatch");
            TEST_ASSERT(rd.intAttrs.at("momonga.bloomBaked") == 1,
                        "EXR bloomBaked int attribute mismatch");
            TEST_ASSERT(fabsf(rd.floatAttrs.at("momonga.cameraFovDeg") - 48.0f) < 1e-5f,
                        "EXR cameraFovDeg float attribute mismatch");
            TEST_ASSERT(MaxAbsDiff(rd.v3fAttrs.at("momonga.cameraPos"), Vec3f(1.5f, 2.25f, 5.0f)) <
                            1e-5f,
                        "EXR cameraPos v3f attribute mismatch");
            TEST_ASSERT(rd.m44fAttrs.count("worldToCamera") == 1u &&
                            rd.m44fAttrs.count("worldToNDC") == 1u,
                        "EXR missing worldToCamera or worldToNDC matrix attributes");
            float matMaxDiff = 0.0f;
            for (int k = 0; k < 16; ++k) {
                matMaxDiff = fmaxf(matMaxDiff,
                                   fabsf(rd.m44fAttrs.at("worldToCamera")[static_cast<size_t>(k)] -
                                         meta.worldToCamera[k]));
                matMaxDiff =
                    fmaxf(matMaxDiff, fabsf(rd.m44fAttrs.at("worldToNDC")[static_cast<size_t>(k)] -
                                            meta.worldToNDC[k]));
            }
            TEST_ASSERT(matMaxDiff < 1e-5f, "EXR camera matrix round-trip error >= 1e-5");

            const ColorSpaceChromaticities acesChr =
                GetColorSpaceChromaticities(ColorSpace::kACEScg);
            TEST_ASSERT(rd.hasChromaticities && fabsf(rd.chromaticities.rX - acesChr.rX) < 1e-5f &&
                            fabsf(rd.chromaticities.wX - acesChr.wX) < 1e-5f,
                        "EXR ACEScg chromaticities round-trip mismatch");

            const auto& rdDepth = rd.channels.at("depth.Z");
            for (size_t i = 0u; i < kPix; ++i) {
                uint32_t expectedDepthBits = 0u;
                uint32_t actualDepthBits = 0u;
                std::memcpy(&expectedDepthBits, &depthZ[i], sizeof(uint32_t));
                std::memcpy(&actualDepthBits, &rdDepth[i], sizeof(uint32_t));
                TEST_ASSERT(expectedDepthBits == actualDepthBits, "depth.Z float32 bits corrupted");
            }
            if (comp != ExrCompression::kDwaa) {
                const auto& rdCryptoR = rd.channels.at("crypto_object00.R");
                for (size_t i = 0u; i < kPix; ++i) {
                    uint32_t expectedCryptoBits = 0u;
                    uint32_t actualCryptoBits = 0u;
                    std::memcpy(&expectedCryptoBits, &cryptoObj[i * 4u + 0u], sizeof(uint32_t));
                    std::memcpy(&actualCryptoBits, &rdCryptoR[i], sizeof(uint32_t));
                    TEST_ASSERT(expectedCryptoBits == actualCryptoBits,
                                "crypto_object00.R float32 hash bits corrupted");
                }
            }

            const auto& rdR = rd.channels.at("R");
            const auto& rdG = rd.channels.at("G");
            const auto& rdB = rd.channels.at("B");
            const auto& rdA = rd.channels.at("A");
            float maxBeautyErr = 0.0f;
            float maxAlphaErr = 0.0f;
            double sumSqBeauty = 0.0;
            for (size_t i = 0u; i < kPix; ++i) {
                const float eR = fabsf(rdR[i] - beautyRgba[i * 4u + 0u]);
                const float eG = fabsf(rdG[i] - beautyRgba[i * 4u + 1u]);
                const float eB = fabsf(rdB[i] - beautyRgba[i * 4u + 2u]);
                const float eA = fabsf(rdA[i] - beautyRgba[i * 4u + 3u]);
                maxBeautyErr = fmaxf(maxBeautyErr, fmaxf(eR, fmaxf(eG, eB)));
                maxAlphaErr = fmaxf(maxAlphaErr, eA);
                sumSqBeauty += static_cast<double>(eR * eR + eG * eG + eB * eB);
            }
            const float beautyRmse =
                static_cast<float>(std::sqrt(sumSqBeauty / static_cast<double>(kPix * 3u)));

            std::printf("  [P4.2 EXR] %-4s %-5s: size=%6llu B, maxErr=%.6f, rmse=%.6f\n",
                        compName.c_str(), ptName.c_str(), static_cast<unsigned long long>(fileSize),
                        maxBeautyErr, beautyRmse);

            if (comp != ExrCompression::kDwaa) {
                if (pt == ExrPixelType::kFloat) {
                    TEST_ASSERT(maxBeautyErr == 0.0f && maxAlphaErr == 0.0f,
                                "Lossless FLOAT EXR must round-trip bit-exact");
                } else {
                    TEST_ASSERT(maxBeautyErr < 0.0025f && maxAlphaErr < 0.001f,
                                "Lossless HALF EXR exceeded FP16 tolerance");
                }
            } else {
                if (pt == ExrPixelType::kFloat) {
                    TEST_ASSERT(maxBeautyErr < 0.05f, "DWAA FLOAT error unexpectedly high");
                } else {
                    TEST_ASSERT(beautyRmse < 0.05f && maxAlphaErr < 0.002f,
                                "DWAA HALF RMSE unexpectedly high");
                }
            }

            if (comp == ExrCompression::kZip || comp == ExrCompression::kPiz ||
                comp == ExrCompression::kDwaa) {
                const uintmax_t refSize =
                    (pt == ExrPixelType::kFloat) ? noneFloatSize : noneHalfSize;
                TEST_ASSERT(fileSize < refSize,
                            "Compressed EXR (ZIP/PIZ/DWAA) must be smaller than NONE");
            }

            if (comp == ExrCompression::kZip || comp == ExrCompression::kPiz ||
                comp == ExrCompression::kDwaa) {
                uint32_t lw = 0u;
                uint32_t lh = 0u;
                std::vector<float> loadedRgba;
                TEST_ASSERT(LoadFloatImageFromFile(exrPath, &lw, &lh, &loadedRgba, false),
                            "LoadFloatImageFromFile failed on OpenEXRCore compressed EXR");
                TEST_ASSERT(lw == kW && lh == kH && loadedRgba.size() == kPix * 4u,
                            "LoadFloatImageFromFile dimensions mismatch on EXR");
                float maxTexDiff = 0.0f;
                for (size_t i = 0u; i < kPix; ++i) {
                    maxTexDiff = fmaxf(maxTexDiff, fabsf(loadedRgba[i * 4u + 0u] - rdR[i]));
                }
                TEST_ASSERT(maxTexDiff < 1e-5f,
                            "LoadFloatImageFromFile EXR values differed from ReadExrFile");
            }
        }
    }

    {
        const std::string cryptoDwaaPath =
            (tmpDir / "momonga_p42_exr_dwaa_crypto_guard.exr").string();
        TempFileGuard guard(cryptoDwaaPath);
        ExrWriteOptions dwaaOpts{};
        dwaaOpts.compression = ExrCompression::kDwaa;
        dwaaOpts.pixelType = ExrPixelType::kHalf;
        dwaaOpts.multilayer = true;
        dwaaOpts.includeAlpha = true;
        TEST_ASSERT(
            SaveMultiLayerEXR(cryptoDwaaPath, kW, kH, cryptoLayers, cryptoAttrs, dwaaOpts, &meta),
            "SaveMultiLayerEXR with DWAA + Cryptomatte fallback failed");
        ExrReadInfo rd;
        std::string err;
        TEST_ASSERT(ReadExrFile(cryptoDwaaPath, &rd, &err), err.c_str());
        TEST_ASSERT(rd.compression == ExrCompression::kZip,
                    "DWAA with Cryptomatte must fall back to lossless ZIP");
        const auto& rdCryptoR = rd.channels.at("crypto_object00.R");
        for (size_t i = 0u; i < kPix; ++i) {
            uint32_t expBits = 0u;
            uint32_t actBits = 0u;
            std::memcpy(&expBits, &cryptoObj[i * 4u + 0u], sizeof(uint32_t));
            std::memcpy(&actBits, &rdCryptoR[i], sizeof(uint32_t));
            TEST_ASSERT(expBits == actBits,
                        "DWAA->ZIP fallback must preserve bit-exact Cryptomatte hashes");
        }
    }

    {
        constexpr uint32_t kPW = 32u;
        constexpr uint32_t kPH = 16u;
        const std::string png16Path = (tmpDir / "momonga_p42_test_16bit.png").string();
        TempFileGuard guard(png16Path);

        std::vector<uint16_t> rgba16(static_cast<size_t>(kPW) * kPH * 4u);
        for (uint32_t y = 0u; y < kPH; ++y) {
            for (uint32_t x = 0u; x < kPW; ++x) {
                const size_t i = static_cast<size_t>(y) * kPW + x;
                rgba16[i * 4u + 0u] = static_cast<uint16_t>(10000u + x * 17u + y * 113u);
                rgba16[i * 4u + 1u] = static_cast<uint16_t>(20000u + x * 31u);
                rgba16[i * 4u + 2u] = static_cast<uint16_t>(50000u - y * 701u);
                rgba16[i * 4u + 3u] = (x < kPW / 2u) ? 65535u : 32768u;
            }
        }
        TEST_ASSERT(SavePNG16(png16Path, kPW, kPH, rgba16.data()), "SavePNG16 failed");

        std::ifstream ifs(png16Path, std::ios::binary);
        uint8_t hdr[32]{};
        ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        TEST_ASSERT(ifs.good(), "Failed to read PNG16 header bytes");
        TEST_ASSERT(hdr[0] == 0x89u && hdr[1] == 'P' && hdr[2] == 'N' && hdr[3] == 'G',
                    "PNG16 magic signature mismatch");
        TEST_ASSERT(hdr[12] == 'I' && hdr[13] == 'H' && hdr[14] == 'D' && hdr[15] == 'R',
                    "PNG16 missing IHDR chunk");
        TEST_ASSERT(hdr[24] == 16u && hdr[25] == 6u, "PNG16 IHDR bitDepth!=16 or colorType!=6");

        HostTexture tex16;
        TEST_ASSERT(LoadTextureFromFile(png16Path, false, &tex16),
                    "LoadTextureFromFile failed on SavePNG16 output");
        TEST_ASSERT(tex16.width == kPW && tex16.height == kPH && tex16.HasRgbaLinear(),
                    "Loaded PNG16 texture did not decode as 16-bit linear RGBA");

        float maxPng16Err = 0.0f;
        for (size_t i = 0u; i < rgba16.size(); ++i) {
            const float expected = static_cast<float>(rgba16[i]) / 65535.0f;
            maxPng16Err = fmaxf(maxPng16Err, fabsf(tex16.rgbaLinear[i] - expected));
        }
        TEST_ASSERT(maxPng16Err < 1e-5f, "PNG16 round-trip lost 16-bit precision");
    }

    {
        constexpr uint32_t kJW = 32u;
        constexpr uint32_t kJH = 16u;
        const std::string jpgPath = (tmpDir / "momonga_p42_test.jpg").string();
        TempFileGuard guard(jpgPath);

        std::vector<uint8_t> rgba8(static_cast<size_t>(kJW) * kJH * 4u);
        for (uint32_t y = 0u; y < kJH; ++y) {
            for (uint32_t x = 0u; x < kJW; ++x) {
                const size_t i = static_cast<size_t>(y) * kJW + x;
                rgba8[i * 4u + 0u] = static_cast<uint8_t>((x * 255u) / (kJW - 1u));
                rgba8[i * 4u + 1u] = static_cast<uint8_t>((y * 255u) / (kJH - 1u));
                rgba8[i * 4u + 2u] = 128u;
                rgba8[i * 4u + 3u] = 255u;
            }
        }
        TEST_ASSERT(SaveJPEG(jpgPath, kJW, kJH, rgba8.data(), 95), "SaveJPEG failed");

        std::ifstream ifs(jpgPath, std::ios::binary);
        uint8_t soi[2]{};
        ifs.read(reinterpret_cast<char*>(soi), 2);
        TEST_ASSERT(ifs.good() && soi[0] == 0xFFu && soi[1] == 0xD8u, "JPEG SOI magic mismatch");

        HostTexture texJpg;
        TEST_ASSERT(LoadTextureFromFile(jpgPath, false, &texJpg),
                    "LoadTextureFromFile failed on SaveJPEG output");
        TEST_ASSERT(texJpg.width == kJW && texJpg.height == kJH && texJpg.HasRgba8(),
                    "Loaded JPEG dimensions mismatch");
        double sqErr = 0.0;
        for (size_t i = 0u; i < static_cast<size_t>(kJW) * kJH; ++i) {
            for (size_t c = 0u; c < 3u; ++c) {
                const double d = (static_cast<double>(texJpg.rgba8[i * 4u + c]) -
                                  static_cast<double>(rgba8[i * 4u + c])) /
                                 255.0;
                sqErr += d * d;
            }
        }
        const float jpgRmse = static_cast<float>(std::sqrt(sqErr / (kJW * kJH * 3.0)));
        TEST_ASSERT(jpgRmse < 0.05f, "JPEG decode RMSE exceeded 0.05");
    }

    {
        constexpr uint32_t kHW = 32u;
        constexpr uint32_t kHH = 16u;
        const size_t kHPix = static_cast<size_t>(kHW) * kHH;
        std::vector<float> hdrRgb(kHPix * 3u);
        for (uint32_t y = 0u; y < kHH; ++y) {
            for (uint32_t x = 0u; x < kHW; ++x) {
                const size_t i = static_cast<size_t>(y) * kHW + x;
                if (y < kHH / 2u) {
                    hdrRgb[i * 3u + 0u] = 4.5f + 0.1f * static_cast<float>(x);
                    hdrRgb[i * 3u + 1u] = 0.25f;
                    hdrRgb[i * 3u + 2u] = 0.50f;
                } else {
                    hdrRgb[i * 3u + 0u] = 0.30f;
                    hdrRgb[i * 3u + 1u] = 1.75f;
                    hdrRgb[i * 3u + 2u] = 8.25f + 0.05f * static_cast<float>(x);
                }
            }
        }

        const std::string pfmPath = (tmpDir / "momonga_p42_test.pfm").string();
        TempFileGuard pfmGuard(pfmPath);
        TEST_ASSERT(SavePFM(pfmPath, kHW, kHH, hdrRgb.data()), "SavePFM failed");

        uint32_t pw = 0u;
        uint32_t ph = 0u;
        std::vector<float> pfmRgba;
        TEST_ASSERT(LoadFloatImageFromFile(pfmPath, &pw, &ph, &pfmRgba, false),
                    "LoadFloatImageFromFile failed on SavePFM output");
        TEST_ASSERT(pw == kHW && ph == kHH && pfmRgba.size() == kHPix * 4u,
                    "Loaded PFM dimensions mismatch");
        float maxPfmDiff = 0.0f;
        for (size_t i = 0u; i < kHPix; ++i) {
            for (size_t c = 0u; c < 3u; ++c) {
                maxPfmDiff = fmaxf(maxPfmDiff, fabsf(pfmRgba[i * 4u + c] - hdrRgb[i * 3u + c]));
            }
        }
        TEST_ASSERT(maxPfmDiff == 0.0f, "PFM float32 round-trip or row orientation mismatch");

        const std::string hdrPath = (tmpDir / "momonga_p42_test.hdr").string();
        TempFileGuard hdrGuard(hdrPath);
        TEST_ASSERT(SaveRadianceHDR(hdrPath, kHW, kHH, hdrRgb.data()), "SaveRadianceHDR failed");

        uint32_t rw = 0u;
        uint32_t rh = 0u;
        std::vector<float> radRgba;
        TEST_ASSERT(LoadFloatImageFromFile(hdrPath, &rw, &rh, &radRgba, false),
                    "LoadFloatImageFromFile failed on SaveRadianceHDR output");
        TEST_ASSERT(rw == kHW && rh == kHH && radRgba.size() == kHPix * 4u,
                    "Loaded Radiance HDR dimensions mismatch");
        float maxPeakRelErr = 0.0f;
        for (size_t i = 0u; i < kHPix; ++i) {
            const float pixPeak =
                fmaxf(hdrRgb[i * 3u + 0u], fmaxf(hdrRgb[i * 3u + 1u], hdrRgb[i * 3u + 2u]));
            for (size_t c = 0u; c < 3u; ++c) {
                const float ref = hdrRgb[i * 3u + c];
                const float rel = fabsf(radRgba[i * 4u + c] - ref) / fmaxf(0.1f, pixPeak);
                maxPeakRelErr = fmaxf(maxPeakRelErr, rel);
            }
        }
        TEST_ASSERT(maxPeakRelErr < 0.01f,
                    "Radiance HDR RGBE round-trip error >= 1% of shared-exponent pixel peak");
    }

    {
        ProgressiveRenderSession sess;
        sess.ConfigureFullResolution(1280u, 720u);
        TEST_ASSERT(sess.NeedsFullResPromotionForExport(),
                    "Fresh 0-spp session must require full-res promotion for export");

        sess.BeginInteractivePass(320u, 180u, 16.0f);
        sess.completedSpp = 2u;
        TEST_ASSERT(sess.NeedsFullResPromotionForExport(),
                    "Interactive sub-res session must require full-res promotion for export");

        sess.BeginFullResPass();
        TEST_ASSERT(sess.NeedsFullResPromotionForExport(),
                    "Full-res session at 0 spp must still require promotion before export");

        sess.completedSpp = 1u;
        TEST_ASSERT(!sess.NeedsFullResPromotionForExport(),
                    "Full-res session with completedSpp >= 1 must NOT require re-promotion");
    }

    std::printf("[PASS] TestP42ImageIoFormatsAndExrHost\n");
    return true;
}

} // namespace pbrt_tests
