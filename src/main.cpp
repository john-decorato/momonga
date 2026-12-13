#include "camera/lens_presets.hpp"
#include "camera/lens_system.hpp"
#include "core/cuda_check.cuh"
#include "core/enum_descriptors.hpp"
#include "denoise/denoiser.hpp"
#include "display/image_io.hpp"
#include "display/preview_window.hpp"
#include "gpu/wavefront_integrator.hpp"
#include "lights/env_map.hpp"
#include "scene/builtin_scenes.hpp"
#include "scene/scene_loader.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace {

struct CliOptions {
    pbrt::LaunchOptions launch;
    bool headless = false;
    bool benchmark = false;
    bool hasDenoiseFlag = false;
    bool hasRestirFlag = false;
    bool filterRadiusSpecified = false;
    uint32_t spp = 64;
    bool exrMultilayer = false;
    std::string outputPng = "render.png";
    std::string outputExr;
};

struct CliExplicitFlags {
    bool spp = false;
    bool maxDepth = false;
    bool sampler = false;
    bool filter = false;
    bool filterSigma = false;
    bool filterB = false;
    bool filterC = false;
    bool outputPng = false;
    bool outputExr = false;
    bool exposure = false;
    bool cropWindow = false;
    bool regularize = false;
    bool integrator = false;
};

std::vector<float> ParseFloatListArg(const std::string& val, int expectedCount, const char* flag) {
    const char* cur = val.c_str();
    char* endPtr = nullptr;
    std::vector<float> vals(static_cast<size_t>(expectedCount), 0.0f);
    for (int i = 0; i < expectedCount; ++i) {
        vals[static_cast<size_t>(i)] = std::strtof(cur, &endPtr);
        if (endPtr == cur) {
            std::fprintf(stderr, "Invalid %s value '%s' (expected %d comma-separated floats)\n",
                         flag, val.c_str(), expectedCount);
            std::exit(EXIT_FAILURE);
        }
        if (i + 1 < expectedCount) {
            if (*endPtr != ',') {
                std::fprintf(stderr, "Invalid %s value '%s' (expected %d comma-separated floats)\n",
                             flag, val.c_str(), expectedCount);
                std::exit(EXIT_FAILURE);
            }
            cur = endPtr + 1;
        }
    }
    if (*endPtr != '\0') {
        std::fprintf(stderr, "Invalid %s value '%s' (expected %d comma-separated floats)\n", flag,
                     val.c_str(), expectedCount);
        std::exit(EXIT_FAILURE);
    }
    return vals;
}

pbrt::Vec3f ParseVec3Arg(const std::string& val, const char* flag) {
    std::vector<float> comps = ParseFloatListArg(val, 3, flag);
    return pbrt::Vec3f(comps[0], comps[1], comps[2]);
}

template <typename EnumT, size_t MaxAliases, size_t N>
EnumT ParseCliEnumStrict(const std::array<pbrt::EnumDescriptor<EnumT, MaxAliases>, N>& table,
                         const char* flagName, const std::string& rawVal) {
    const std::optional<EnumT> parsed = pbrt::TryParseEnumDescriptor(table, rawVal);
    if (!parsed.has_value()) {
        const std::string choices = pbrt::FormatEnumCliChoices(table);
        std::fprintf(stderr, "Invalid %s '%s' (expected: %s)\n", flagName, rawVal.c_str(),
                     choices.c_str());
        std::exit(EXIT_FAILURE);
    }
    return *parsed;
}

CliOptions ParseArgs(int argc, char** argv, CliExplicitFlags* cliSet = nullptr) {
    CliOptions opt;
    CliExplicitFlags explicitFlags;
    pbrt::LaunchOptions& lo = opt.launch;
    pbrt::RenderSettings& rs = lo.render;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nextStr = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(EXIT_FAILURE);
            }
            return argv[++i];
        };
        if (a == "--subdiv-levels") {
            lo.geometryOverrides.subdivLevels =
                static_cast<uint32_t>(std::max(0, std::stoi(nextStr("--subdiv-levels"))));
            continue;
        }
        if (a == "--subdiv-scheme") {
            lo.geometryOverrides.subdivScheme = ParseCliEnumStrict(
                pbrt::kSubdivSchemeDescriptors, "--subdiv-scheme", nextStr("--subdiv-scheme"));
            continue;
        }
        if (a == "--adaptive-subdiv") {
            if (i + 1 < argc &&
                (std::string(argv[i + 1]) == "0" || std::string(argv[i + 1]) == "1")) {
                lo.geometryOverrides.adaptiveSubdiv = (std::stoi(argv[++i]) != 0);
            } else {
                lo.geometryOverrides.adaptiveSubdiv = true;
            }
            continue;
        }
        if (a == "--adaptive-target-px") {
            lo.geometryOverrides.adaptiveTargetPx =
                std::max(0.25f, std::stof(nextStr("--adaptive-target-px")));
            continue;
        }
        if (a == "--displacement-map") {
            lo.geometryOverrides.displacementMap = nextStr("--displacement-map");
            continue;
        }
        if (a == "--displacement-scale") {
            lo.geometryOverrides.displacementScale = std::stof(nextStr("--displacement-scale"));
            continue;
        }
        if (a == "--displacement-midlevel") {
            lo.geometryOverrides.displacementMidlevel =
                std::stof(nextStr("--displacement-midlevel"));
            continue;
        }
        if (a == "--displacement-vector") {
            if (i + 1 < argc &&
                (std::string(argv[i + 1]) == "0" || std::string(argv[i + 1]) == "1")) {
                lo.geometryOverrides.displacementVector = (std::stoi(argv[++i]) != 0);
            } else {
                lo.geometryOverrides.displacementVector = true;
            }
            continue;
        }
        if (a == "--headless") {
            opt.headless = true;
            continue;
        }
        if (a == "--benchmark") {
            opt.benchmark = true;
            continue;
        }
        if (a == "--light-groups") {
            rs.enableLightGroups = (std::stoi(nextStr("--light-groups")) != 0);
            continue;
        }
        if (a == "--cryptomatte") {
            rs.enableCryptomatte = (std::stoi(nextStr("--cryptomatte")) != 0);
            continue;
        }
        if (a == "--lpe") {
            std::string raw = nextStr("--lpe");
            size_t eq = raw.find('=');
            if (eq == std::string::npos || eq == 0u || eq + 1u >= raw.size()) {
                std::fprintf(stderr, "Invalid --lpe '%s' (expected <name>=<expr>)\n", raw.c_str());
                std::exit(EXIT_FAILURE);
            }
            pbrt::LpeSpec spec{raw.substr(0u, eq), raw.substr(eq + 1u)};
            rs.lpeExpressions.push_back(std::move(spec));
            pbrt::GpuLpeDfa testDfa{};
            std::string lpeErr;
            if (!pbrt::CompileLpeSet(rs.lpeExpressions, {}, &testDfa, &lpeErr)) {
                std::fprintf(stderr, "Invalid --lpe '%s': %s\n", raw.c_str(), lpeErr.c_str());
                std::exit(EXIT_FAILURE);
            }
            continue;
        }
        if (a == "--scene") {
            const std::string raw = nextStr("--scene");
            const std::optional<pbrt::BuiltinSceneId> parsed = pbrt::TryParseSceneName(raw);
            if (!parsed.has_value()) {
                const std::string choices =
                    pbrt::FormatEnumCliChoices(pbrt::kBuiltinSceneDescriptors);
                if (raw.find('/') != std::string::npos || raw.find('\\') != std::string::npos ||
                    raw.find('.') != std::string::npos) {
                    std::fprintf(stderr,
                                 "Invalid --scene '%s' (expected: %s) -- use --file '%s' to load "
                                 "an external scene file\n",
                                 raw.c_str(), choices.c_str(), raw.c_str());
                } else {
                    std::fprintf(stderr, "Invalid --scene '%s' (expected: %s)\n", raw.c_str(),
                                 choices.c_str());
                }
                std::exit(EXIT_FAILURE);
            }
            lo.initialScene = *parsed;
            continue;
        }
        if (a == "--file") {
            lo.sceneFiles.push_back(nextStr("--file"));
            continue;
        }
        if (a == "--gltf-scene") {
            lo.loader.gltfSceneIndex = std::stoi(nextStr("--gltf-scene"));
            continue;
        }
        if (a == "--gltf-variant") {
            lo.loader.gltfVariant = nextStr("--gltf-variant");
            continue;
        }
        if (a == "--ply-smooth-normals") {
            if (i + 1 < argc &&
                (std::string(argv[i + 1]) == "0" || std::string(argv[i + 1]) == "1")) {
                lo.loader.plySmoothNormals = (std::stoi(argv[++i]) != 0);
            } else {
                lo.loader.plySmoothNormals = true;
            }
            continue;
        }
        if (a == "--point-radius") {
            lo.loader.pointRadius = std::max(1e-5f, std::stof(nextStr("--point-radius")));
            continue;
        }
        if (a == "--camera") {
            lo.camera.cameraIdx = std::stoi(nextStr("--camera"));
            continue;
        }
        if (a == "--cam-pos") {
            lo.camera.camPos = ParseVec3Arg(nextStr("--cam-pos"), "--cam-pos");
            continue;
        }
        if (a == "--cam-lookat") {
            lo.camera.camLookAt = ParseVec3Arg(nextStr("--cam-lookat"), "--cam-lookat");
            continue;
        }
        if (a == "--cam-up") {
            lo.camera.camUp = ParseVec3Arg(nextStr("--cam-up"), "--cam-up");
            continue;
        }
        if (a == "--cam-fov") {
            lo.camera.camFov = std::stof(nextStr("--cam-fov"));
            continue;
        }
        if (a == "--integrator") {
            rs.integrator = ParseCliEnumStrict(pbrt::kIntegratorTypeDescriptors, "--integrator",
                                               nextStr("--integrator"));
            explicitFlags.integrator = true;
            continue;
        }
        if (a == "--sppm-photons") {
            rs.sppmPhotonsPerIter =
                static_cast<uint32_t>(std::max(0, std::stoi(nextStr("--sppm-photons"))));
            continue;
        }
        if (a == "--sppm-radius") {
            rs.sppmInitialRadius = std::max(0.0f, std::stof(nextStr("--sppm-radius")));
            continue;
        }
        if (a == "--sppm-alpha") {
            rs.sppmAlpha = std::clamp(std::stof(nextStr("--sppm-alpha")), 0.01f, 1.0f);
            continue;
        }
        if (a == "--bloom") {
            rs.bloomStrength = std::stof(nextStr("--bloom"));
            continue;
        }
        if (a == "--bloom-threshold") {
            rs.bloomThreshold = std::stof(nextStr("--bloom-threshold"));
            continue;
        }
        if (a == "--bloom-knee") {
            rs.bloomKnee = std::clamp(std::stof(nextStr("--bloom-knee")), 0.0f, 1.0f);
            continue;
        }
        if (a == "--bloom-radius") {
            rs.bloomRadius = std::clamp(std::stof(nextStr("--bloom-radius")), 0.1f, 8.0f);
            continue;
        }
        if (a == "--bloom-scatter") {
            rs.bloomScatter = std::clamp(std::stof(nextStr("--bloom-scatter")), 0.0f, 1.0f);
            continue;
        }
        if (a == "--bloom-bake-exr") {
            rs.bloomBakeExr = (std::stoi(nextStr("--bloom-bake-exr")) != 0);
            continue;
        }
        if (a == "--color-space") {
            rs.colorMgmt.outputColorSpace = ParseCliEnumStrict(
                pbrt::kColorSpaceDescriptors, "--color-space", nextStr("--color-space"));
            continue;
        }
        if (a == "--agx-look") {
            rs.colorMgmt.agxLook =
                ParseCliEnumStrict(pbrt::kAgXLookDescriptors, "--agx-look", nextStr("--agx-look"));
            continue;
        }
        if (a == "--wb-temp") {
            rs.colorMgmt.whiteBalanceTempK =
                std::clamp(std::stof(nextStr("--wb-temp")), 2000.0f, 15000.0f);
            continue;
        }
        if (a == "--wb-tint") {
            rs.colorMgmt.whiteBalanceTint =
                std::clamp(std::stof(nextStr("--wb-tint")), -1.0f, 1.0f);
            continue;
        }
        if (a == "--contrast") {
            rs.colorMgmt.contrast = std::clamp(std::stof(nextStr("--contrast")), 0.05f, 10.0f);
            continue;
        }
        if (a == "--saturation") {
            rs.colorMgmt.saturation = std::max(0.0f, std::stof(nextStr("--saturation")));
            continue;
        }
        if (a == "--lift") {
            rs.colorMgmt.lift = ParseVec3Arg(nextStr("--lift"), "--lift");
            continue;
        }
        if (a == "--gamma") {
            rs.colorMgmt.gamma = ParseVec3Arg(nextStr("--gamma"), "--gamma");
            continue;
        }
        if (a == "--gain") {
            rs.colorMgmt.gain = ParseVec3Arg(nextStr("--gain"), "--gain");
            continue;
        }
        if (a == "--hue-shift") {
            rs.colorMgmt.hueShiftDeg = std::stof(nextStr("--hue-shift"));
            continue;
        }
        if (a == "--ocio-config") {
            rs.colorMgmt.ocioConfig = nextStr("--ocio-config");
            continue;
        }
        if (a == "--ocio-input") {
            rs.colorMgmt.ocioInputSpace = nextStr("--ocio-input");
            continue;
        }
        if (a == "--ocio-display") {
            rs.colorMgmt.ocioDisplay = nextStr("--ocio-display");
            continue;
        }
        if (a == "--ocio-view") {
            rs.colorMgmt.ocioView = nextStr("--ocio-view");
            continue;
        }
        if (a == "--ocio-look") {
            rs.colorMgmt.ocioLook = nextStr("--ocio-look");
            continue;
        }
        if (a == "--lut") {
            rs.colorMgmt.lutPath = nextStr("--lut");
            continue;
        }
        if (a == "--lut-intensity") {
            rs.colorMgmt.lutIntensity =
                std::clamp(std::stof(nextStr("--lut-intensity")), 0.0f, 1.0f);
            continue;
        }
        if (a == "--transparent-bg") {
            rs.transparentBackground = (std::stoi(nextStr("--transparent-bg")) != 0);
            continue;
        }
        if (a == "--exr-compression") {
            lo.exrOptions.compression =
                ParseCliEnumStrict(pbrt::kExrCompressionDescriptors, "--exr-compression",
                                   nextStr("--exr-compression"));
            continue;
        }
        if (a == "--exr-half") {
            lo.exrOptions.pixelType = (std::stoi(nextStr("--exr-half")) != 0)
                                          ? pbrt::ExrPixelType::kHalf
                                          : pbrt::ExrPixelType::kFloat;
            continue;
        }
        if (a == "--exr-dwa-level") {
            lo.exrOptions.dwaCompressionLevel =
                std::clamp(std::stof(nextStr("--exr-dwa-level")), 0.0f, 1000.0f);
            continue;
        }
        if (a == "--png16") {
            lo.png16 = (std::stoi(nextStr("--png16")) != 0);
            continue;
        }
        if (a == "--jpeg-quality") {
            lo.jpegQuality = std::clamp(std::stoi(nextStr("--jpeg-quality")), 1, 100);
            continue;
        }
        if (a == "--env") {
            lo.lighting.envMapPath = nextStr("--env");
        } else if (a == "--env-intensity") {
            lo.lighting.envIntensity = std::stof(nextStr("--env-intensity"));
        } else if (a == "--env-rot") {
            lo.lighting.envRotDeg = std::stof(nextStr("--env-rot"));
        } else if (a == "--env-tint") {
            lo.lighting.envTint = ParseVec3Arg(nextStr("--env-tint"), "--env-tint");
        } else if (a == "--env-rot3d") {
            lo.lighting.envRotEulerDeg = ParseVec3Arg(nextStr("--env-rot3d"), "--env-rot3d");
        } else if (a == "--portal") {
            std::vector<float> f = ParseFloatListArg(nextStr("--portal"), 12, "--portal");
            pbrt::GpuPortalLight portal = pbrt::MakePortalLight(
                pbrt::Point3f(f[0], f[1], f[2]), pbrt::Point3f(f[3], f[4], f[5]),
                pbrt::Point3f(f[6], f[7], f[8]), pbrt::Point3f(f[9], f[10], f[11]));
            if (portal.area > 1e-8f) {
                lo.lighting.portals.push_back(portal);
            }
        } else if (a == "--exposure") {
            rs.exposure = std::stof(nextStr("--exposure"));
            explicitFlags.exposure = true;
        } else if (a == "--sky-intensity") {
            lo.lighting.skyIntensity = std::stof(nextStr("--sky-intensity"));
        } else if (a == "--sun-dir") {
            lo.lighting.sunDir = ParseVec3Arg(nextStr("--sun-dir"), "--sun-dir");
        } else if (a == "--sun-intensity") {
            lo.lighting.sunIntensity = std::stof(nextStr("--sun-intensity"));
        } else if (a == "--sun-color") {
            lo.lighting.sunColor = ParseVec3Arg(nextStr("--sun-color"), "--sun-color");
        } else if (a == "--ies") {
            lo.lighting.iesFile = nextStr("--ies");
        } else if (a == "--ies-pos") {
            lo.lighting.iesPos = ParseVec3Arg(nextStr("--ies-pos"), "--ies-pos");
        } else if (a == "--ies-dir") {
            lo.lighting.iesDir = ParseVec3Arg(nextStr("--ies-dir"), "--ies-dir");
        } else if (a == "--ies-intensity") {
            lo.lighting.iesIntensity = std::stof(nextStr("--ies-intensity"));
        } else if (a == "--ies-color") {
            lo.lighting.iesColor = ParseVec3Arg(nextStr("--ies-color"), "--ies-color");
        } else if (a == "--ies-tilt") {
            lo.lighting.iesTiltDeg = std::stof(nextStr("--ies-tilt"));
        } else if (a == "--gobo") {
            lo.lighting.goboFile = nextStr("--gobo");
        } else if (a == "--gobo-pos") {
            lo.lighting.goboPos = ParseVec3Arg(nextStr("--gobo-pos"), "--gobo-pos");
        } else if (a == "--gobo-dir") {
            lo.lighting.goboDir = ParseVec3Arg(nextStr("--gobo-dir"), "--gobo-dir");
        } else if (a == "--gobo-fov") {
            lo.lighting.goboFovDeg = std::stof(nextStr("--gobo-fov"));
        } else if (a == "--gobo-aspect") {
            lo.lighting.goboAspect = std::stof(nextStr("--gobo-aspect"));
        } else if (a == "--gobo-roll") {
            lo.lighting.goboRollDeg = std::stof(nextStr("--gobo-roll"));
        } else if (a == "--gobo-intensity") {
            lo.lighting.goboIntensity = std::stof(nextStr("--gobo-intensity"));
        } else if (a == "--gobo-color") {
            lo.lighting.goboColor = ParseVec3Arg(nextStr("--gobo-color"), "--gobo-color");
        } else if (a == "--width") {
            lo.width = static_cast<uint32_t>(std::stoul(nextStr("--width")));
        } else if (a == "--height") {
            lo.height = static_cast<uint32_t>(std::stoul(nextStr("--height")));
        } else if (a == "--max-tex-res") {
            lo.maxTexRes = static_cast<uint32_t>(std::stoul(nextStr("--max-tex-res")));
        } else if (a == "--lens-radius") {
            lo.camera.lensRadius = std::stof(nextStr("--lens-radius"));
        } else if (a == "--focal-distance") {
            lo.camera.focalDistance = std::stof(nextStr("--focal-distance"));
        } else if (a == "--spp") {
            opt.spp = static_cast<uint32_t>(std::stoul(nextStr("--spp")));
            explicitFlags.spp = true;
        } else if (a == "--max-depth") {
            rs.maxDepth = std::stoi(nextStr("--max-depth"));
            explicitFlags.maxDepth = true;
        } else if (a == "--max-diffuse-depth") {
            rs.maxDiffuseDepth = std::max(-1, std::stoi(nextStr("--max-diffuse-depth")));
        } else if (a == "--max-glossy-depth") {
            rs.maxGlossyDepth = std::max(-1, std::stoi(nextStr("--max-glossy-depth")));
        } else if (a == "--max-transmission-depth") {
            rs.maxTransmissionDepth = std::max(-1, std::stoi(nextStr("--max-transmission-depth")));
        } else if (a == "--max-sss-depth") {
            rs.maxSssDepth = std::max(-1, std::stoi(nextStr("--max-sss-depth")));
        } else if (a == "--regularize") {
            rs.enablePathRegularization = (std::stoi(nextStr("--regularize")) != 0);
            explicitFlags.regularize = true;
        } else if (a == "--crop") {
            std::vector<float> cw = ParseFloatListArg(nextStr("--crop"), 4, "--crop");
            if (!std::isfinite(cw[0]) || !std::isfinite(cw[1]) || !std::isfinite(cw[2]) ||
                !std::isfinite(cw[3]) || cw[0] < 0.0f || cw[1] > 1.0f || cw[2] < 0.0f ||
                cw[3] > 1.0f || !(cw[0] < cw[1]) || !(cw[2] < cw[3])) {
                std::fprintf(stderr,
                             "Invalid --crop values (require 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= "
                             "1)\n");
                std::exit(EXIT_FAILURE);
            }
            rs.cropWindow = pbrt::RenderCropWindow{cw[0], cw[1], cw[2], cw[3]};
            explicitFlags.cropWindow = true;
        } else if (a == "--hide-env-camera") {
            lo.lighting.hideEnvCamera = (std::stoi(nextStr("--hide-env-camera")) != 0);
        } else if (a == "--holdout-mat") {
            int mid = std::stoi(nextStr("--holdout-mat"));
            if (mid < 0) {
                std::fprintf(stderr, "Invalid --holdout-mat %d (must be >= 0)\n", mid);
                std::exit(EXIT_FAILURE);
            }
            lo.lighting.holdoutMaterials.push_back(static_cast<uint32_t>(mid));
        } else if (a == "--shadow-catcher-mat") {
            int mid = std::stoi(nextStr("--shadow-catcher-mat"));
            if (mid < 0) {
                std::fprintf(stderr, "Invalid --shadow-catcher-mat %d (must be >= 0)\n", mid);
                std::exit(EXIT_FAILURE);
            }
            lo.lighting.shadowCatcherMaterials.push_back(static_cast<uint32_t>(mid));
        } else if (a == "--volume-max-depth") {
            rs.volumeMaxDepth = std::max(0, std::stoi(nextStr("--volume-max-depth")));
        } else if (a == "--equiangular") {
            rs.enableEquiangular = (std::stoi(nextStr("--equiangular")) != 0);
        } else if (a == "--sss-max-steps") {
            rs.sssMaxSteps = std::max(0, std::stoi(nextStr("--sss-max-steps")));
        } else if (a == "--denoise") {
            lo.enableDenoise = (std::stoi(nextStr("--denoise")) != 0);
            opt.hasDenoiseFlag = true;
        } else if (a == "--denoiser") {
            lo.denoiserPref = ParseCliEnumStrict(pbrt::kDenoiserBackendPrefDescriptors,
                                                 "--denoiser", nextStr("--denoiser"));
        } else if (a == "--restir") {
            rs.enableRestirDI = (std::stoi(nextStr("--restir")) != 0);
            opt.hasRestirFlag = true;
        } else if (a == "--restir-gi") {
            rs.enableRestirGI = (std::stoi(nextStr("--restir-gi")) != 0);
        } else if (a == "--restir-spatial-samples") {
            int k = std::stoi(nextStr("--restir-spatial-samples"));
            rs.restirSpatialSamples = static_cast<uint32_t>(std::max(0, std::min(8, k)));
        } else if (a == "--restir-spatial-passes") {
            int p = std::stoi(nextStr("--restir-spatial-passes"));
            rs.restirSpatialPasses = static_cast<uint32_t>(std::max(1, std::min(4, p)));
        } else if (a == "--path-guiding") {
            rs.enablePathGuiding = (std::stoi(nextStr("--path-guiding")) != 0);
        } else if (a == "--sms-caustics") {
            rs.enableSmsCaustics = (std::stoi(nextStr("--sms-caustics")) != 0);
        } else if (a == "--spectral") {
            rs.enableSpectral = (std::stoi(nextStr("--spectral")) != 0);
        } else if (a == "--aperture-blades") {
            lo.camera.apertureBlades = std::stoi(nextStr("--aperture-blades"));
        } else if (a == "--vignette") {
            lo.camera.vignetteStrength = std::stof(nextStr("--vignette"));
        } else if (a == "--lens-preset" || a == "--lens") {
            const std::string raw = nextStr(a.c_str());
            const std::optional<uint32_t> parsed = pbrt::TryParseLensPresetName(raw);
            if (!parsed.has_value()) {
                const std::string choices =
                    pbrt::FormatEnumCliChoices(pbrt::kLensPresetDescriptors);
                std::fprintf(stderr, "Invalid %s '%s' (expected: %s)\n", a.c_str(), raw.c_str(),
                             choices.c_str());
                std::exit(EXIT_FAILURE);
            }
            lo.camera.lensPresetId = *parsed;
        } else if (a == "--camera-type") {
            lo.camera.cameraType = ParseCliEnumStrict(pbrt::kCameraTypeDescriptors, "--camera-type",
                                                      nextStr("--camera-type"));
        } else if (a == "--lens-file") {
            lo.camera.lensFile = nextStr("--lens-file");
        } else if (a == "--sensor-width") {
            lo.camera.sensorWidthMm = std::stof(nextStr("--sensor-width"));
        } else if (a == "--aperture-diameter") {
            float diamMm = std::stof(nextStr("--aperture-diameter"));
            lo.camera.lensRadius = 0.5f * std::max(0.0f, diamMm) * 0.001f;
        } else if (a == "--aperture-map") {
            lo.camera.apertureMapPath = nextStr("--aperture-map");
        } else if (a == "--shift") {
            std::vector<float> v = ParseFloatListArg(nextStr("--shift"), 2, "--shift");
            lo.camera.shiftX = v[0];
            lo.camera.shiftY = v[1];
        } else if (a == "--tilt") {
            std::vector<float> v = ParseFloatListArg(nextStr("--tilt"), 2, "--tilt");
            lo.camera.tiltXDeg = v[0];
            lo.camera.tiltYDeg = v[1];
        } else if (a == "--radial-distortion") {
            std::vector<float> v =
                ParseFloatListArg(nextStr("--radial-distortion"), 2, "--radial-distortion");
            lo.camera.radialK1 = v[0];
            lo.camera.radialK2 = v[1];
        } else if (a == "--cats-eye") {
            lo.camera.catsEyeStrength = std::stof(nextStr("--cats-eye"));
        } else if (a == "--fisheye-fov") {
            lo.camera.fisheyeFovDeg = std::stof(nextStr("--fisheye-fov"));
        } else if (a == "--ipd") {
            lo.camera.interocularDist = std::stof(nextStr("--ipd"));
        } else if (a == "--adaptive") {
            rs.adaptiveThreshold = std::stof(nextStr("--adaptive"));
        } else if (a == "--adaptive-min-spp") {
            rs.adaptiveMinSpp =
                static_cast<uint32_t>(std::max(2, std::stoi(nextStr("--adaptive-min-spp"))));
        } else if (a == "--sampler") {
            rs.samplerType = ParseCliEnumStrict(pbrt::kSamplerTypeDescriptors, "--sampler",
                                                nextStr("--sampler"));
            explicitFlags.sampler = true;
        } else if (a == "--sort-rays") {
            rs.sortRays = (std::stoi(nextStr("--sort-rays")) != 0);
        } else if (a == "--backend") {
            const std::string raw = nextStr("--backend");
            const std::optional<pbrt::RayTraceBackend> parsed = pbrt::TryParseBackendName(raw);
            if (!parsed.has_value()) {
                std::fprintf(stderr,
                             "Invalid --backend '%s' (expected: auto, optix, cwbvh, cwbvh8)\n",
                             raw.c_str());
                std::exit(EXIT_FAILURE);
            }
            lo.backend = *parsed;
        } else if (a == "--bvh-builder") {
            std::string bb = pbrt::ToLowerAscii(nextStr("--bvh-builder"));
            if (bb != "embree" && bb != "lbvh") {
                std::fprintf(stderr, "Invalid --bvh-builder '%s' (expected 'embree' or 'lbvh')\n",
                             bb.c_str());
                std::exit(EXIT_FAILURE);
            }
            lo.geometryOverrides.bvhBuilder = std::move(bb);
        } else if (a == "--bvh-cache") {
            lo.bvhCachePath = nextStr("--bvh-cache");
        } else if (a == "--physical-sky") {
            lo.lighting.physicalSky = true;
        } else if (a == "--sun-elevation") {
            lo.lighting.sunElevationDeg = std::stof(nextStr("--sun-elevation"));
            lo.lighting.physicalSky = true;
        } else if (a == "--sun-azimuth") {
            lo.lighting.sunAzimuthDeg = std::stof(nextStr("--sun-azimuth"));
            lo.lighting.physicalSky = true;
        } else if (a == "--sky-turbidity") {
            lo.lighting.skyTurbidity = std::stof(nextStr("--sky-turbidity"));
            lo.lighting.physicalSky = true;
        } else if (a == "--sky-ground-albedo") {
            lo.lighting.skyGroundAlbedo =
                ParseVec3Arg(nextStr("--sky-ground-albedo"), "--sky-ground-albedo");
            lo.lighting.physicalSky = true;
        } else if (a == "--sky-ozone") {
            lo.lighting.skyOzone = std::stof(nextStr("--sky-ozone"));
            lo.lighting.physicalSky = true;
        } else if (a == "--sky-aerosol") {
            lo.lighting.skyAerosol = std::stof(nextStr("--sky-aerosol"));
            lo.lighting.physicalSky = true;
        } else if (a == "--sky-altitude") {
            lo.lighting.skyAltitude = std::stof(nextStr("--sky-altitude"));
            lo.lighting.physicalSky = true;
        } else if (a == "--sky-sun-radius") {
            lo.lighting.skySunRadius = std::stof(nextStr("--sky-sun-radius"));
            lo.lighting.physicalSky = true;
        } else if (a == "--sky-sun-intensity") {
            lo.lighting.skySunIntensity = std::stof(nextStr("--sky-sun-intensity"));
            lo.lighting.physicalSky = true;
        } else if (a == "--sky-aerial-perspective") {
            lo.lighting.skyAerial = (std::stoi(nextStr("--sky-aerial-perspective")) != 0);
            lo.lighting.physicalSky = true;
        } else if (a == "--sky-aerial-scale") {
            lo.lighting.skyAerialScale = std::stof(nextStr("--sky-aerial-scale"));
            lo.lighting.physicalSky = true;
        } else if (a == "--filter") {
            rs.pixelFilter = ParseCliEnumStrict(pbrt::kPixelFilterTypeDescriptors, "--filter",
                                                nextStr("--filter"));
            explicitFlags.filter = true;
            if (!opt.filterRadiusSpecified) {
                rs.filterRadius = pbrt::DefaultFilterRadius(rs.pixelFilter);
            }
        } else if (a == "--filter-radius") {
            rs.filterRadius = std::max(0.1f, std::stof(nextStr("--filter-radius")));
            opt.filterRadiusSpecified = true;
        } else if (a == "--filter-sigma") {
            rs.filterSigma = std::max(0.05f, std::stof(nextStr("--filter-sigma")));
            explicitFlags.filterSigma = true;
        } else if (a == "--filter-b") {
            rs.filterB = std::stof(nextStr("--filter-b"));
            explicitFlags.filterB = true;
        } else if (a == "--filter-c") {
            rs.filterC = std::stof(nextStr("--filter-c"));
            explicitFlags.filterC = true;
        } else if (a == "--clamp-indirect") {
            rs.indirectClamp = std::stof(nextStr("--clamp-indirect"));
        } else if (a == "--tonemap") {
            rs.tonemap = ParseCliEnumStrict(pbrt::kTonemapModeDescriptors, "--tonemap",
                                            nextStr("--tonemap"));
        } else if (a == "--exr-multilayer") {
            opt.exrMultilayer = true;
        } else if (a == "--fog-density") {
            lo.lighting.fogDensity = std::stof(nextStr("--fog-density"));
        } else if (a == "--fog-g") {
            lo.lighting.fogG = std::stof(nextStr("--fog-g"));
        } else if (a == "--fog-phase") {
            const std::string raw = nextStr("--fog-phase");
            (void)ParseCliEnumStrict(pbrt::kPhaseFunctionTypeDescriptors, "--fog-phase", raw);
            lo.lighting.fogPhase = raw;
        } else if (a == "--volume") {
            lo.lighting.volumePath = nextStr("--volume");
        } else if (a == "--volume-density") {
            lo.lighting.volumeDensityScale = std::stof(nextStr("--volume-density"));
        } else if (a == "--volume-g") {
            lo.lighting.volumeG = std::stof(nextStr("--volume-g"));
        } else if (a == "--volume-phase") {
            const std::string raw = nextStr("--volume-phase");
            (void)ParseCliEnumStrict(pbrt::kPhaseFunctionTypeDescriptors, "--volume-phase", raw);
            lo.lighting.volumePhase = raw;
        } else if (a == "--volume-phase-g2") {
            lo.lighting.volumePhaseG2 = std::stof(nextStr("--volume-phase-g2"));
        } else if (a == "--volume-phase-blend") {
            lo.lighting.volumePhaseBlend = std::stof(nextStr("--volume-phase-blend"));
        } else if (a == "--volume-phase-alpha") {
            lo.lighting.volumePhaseAlpha = std::stof(nextStr("--volume-phase-alpha"));
        } else if (a == "--volume-pos") {
            lo.lighting.volumePos = ParseVec3Arg(nextStr("--volume-pos"), "--volume-pos");
        } else if (a == "--volume-scale") {
            std::string scStr = nextStr("--volume-scale");
            if (scStr.find(',') != std::string::npos) {
                lo.lighting.volumeScale = ParseVec3Arg(scStr, "--volume-scale");
            } else {
                float u = std::stof(scStr);
                lo.lighting.volumeScale = pbrt::Vec3f(u, u, u);
            }
        } else if (a == "--volume-rot") {
            lo.lighting.volumeRotDeg = ParseVec3Arg(nextStr("--volume-rot"), "--volume-rot");
        } else if (a == "--volume-temp-scale") {
            lo.lighting.volumeTempScale = std::stof(nextStr("--volume-temp-scale"));
        } else if (a == "--volume-bb-intensity") {
            lo.lighting.volumeBlackbodyIntensity = std::stof(nextStr("--volume-bb-intensity"));
        } else if (a == "--anim-time") {
            lo.animTime = std::stof(nextStr("--anim-time"));
        } else if (a == "--anim-clip") {
            lo.geometryOverrides.animClip = nextStr("--anim-clip");
        } else if (a == "--skinning-mode") {
            lo.geometryOverrides.skinningMode = ParseCliEnumStrict(
                pbrt::kSkinningModeDescriptors, "--skinning-mode", nextStr("--skinning-mode"));
        } else if (a == "--shutter-time") {
            lo.camera.shutterTime = std::stof(nextStr("--shutter-time"));
        } else if (a == "--shutter-open") {
            lo.camera.shutterOpen = std::stof(nextStr("--shutter-open"));
        } else if (a == "--shutter-close") {
            lo.camera.shutterClose = std::stof(nextStr("--shutter-close"));
        } else if (a == "--motion-steps") {
            lo.camera.motionSteps =
                static_cast<uint32_t>(std::max(2, std::stoi(nextStr("--motion-steps"))));
        } else if (a == "--output") {
            opt.outputPng = nextStr("--output");
            explicitFlags.outputPng = true;
        } else if (a == "--exr") {
            opt.outputExr = nextStr("--exr");
            explicitFlags.outputExr = true;
        } else {
            if (a.size() >= 4u && a.compare(a.size() - 4u, 4u, ".exr") == 0) {
                std::fprintf(stderr,
                             "Unknown or unexpected CLI argument '%s' (note: --exr-multilayer is "
                             "a boolean flag; pass --exr <path.exr> --exr-multilayer)\n",
                             a.c_str());
            } else {
                std::fprintf(stderr, "Unknown or unexpected CLI argument '%s'\n", a.c_str());
            }
            std::exit(EXIT_FAILURE);
        }
    }
    lo.directiveOverrides.maxDepth = explicitFlags.maxDepth;
    lo.directiveOverrides.sampler = explicitFlags.sampler;
    lo.directiveOverrides.filter = explicitFlags.filter;
    lo.directiveOverrides.filterRadius = opt.filterRadiusSpecified;
    lo.directiveOverrides.filterSigma = explicitFlags.filterSigma;
    lo.directiveOverrides.filterB = explicitFlags.filterB;
    lo.directiveOverrides.filterC = explicitFlags.filterC;
    lo.directiveOverrides.exposure = explicitFlags.exposure;
    lo.directiveOverrides.restir = opt.hasRestirFlag;
    lo.directiveOverrides.cropWindow = explicitFlags.cropWindow;
    lo.directiveOverrides.regularize = explicitFlags.regularize;
    lo.directiveOverrides.integrator = explicitFlags.integrator;
    if (cliSet != nullptr) {
        *cliSet = explicitFlags;
    }
    return opt;
}

int RunHeadless(const CliOptions& opt, const CliExplicitFlags& cliSet) {
    const pbrt::LaunchOptions& lo = opt.launch;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    pbrt::SceneSessionLoadParams loadParams;
    loadParams.builtinScene = lo.initialScene;
    loadParams.sceneFiles = lo.sceneFiles;
    loadParams.lighting = lo.lighting;
    loadParams.camera = lo.camera;
    loadParams.geometry = lo.geometryOverrides;
    loadParams.loader = lo.loader;
    loadParams.animTime = lo.animTime;
    loadParams.width = lo.width;
    loadParams.height = lo.height;
    loadParams.bvhCachePath = lo.bvhCachePath;
    loadParams.fallbackToBuiltinOnError = false;

    pbrt::PreparedSceneSession prepared;
    if (!pbrt::LoadAndPrepareScene(loadParams, &prepared)) {
        return 1;
    }

    pbrt::SceneData& sceneData = prepared.scene;
    const pbrt::CameraParams& cam = sceneData.ActiveCamera();
    const uint32_t renderWidth = prepared.renderWidth;
    const uint32_t renderHeight = prepared.renderHeight;
    const pbrt::SceneRenderDirectives& dir = sceneData.renderDirectives;

    uint32_t effSpp = (!cliSet.spp && dir.spp.has_value() && *dir.spp > 0u) ? *dir.spp : opt.spp;
    std::string effPng = opt.outputPng;
    std::string effExr = opt.outputExr;
    if (dir.filmFilename.has_value() && !dir.filmFilename->empty()) {
        std::string fext =
            pbrt::ToLowerAscii(std::filesystem::path(*dir.filmFilename).extension().string());
        if (fext == ".exr") {
            if (!cliSet.outputExr && effExr.empty()) effExr = *dir.filmFilename;
        } else if (fext == ".png") {
            if (!cliSet.outputPng) effPng = *dir.filmFilename;
        }
    }

    pbrt::SceneResource sceneRes;
    sceneRes.Build(sceneData, lo.maxTexRes, prepared.resolvedBvhCachePath, lo.backend,
                   prepared.useGpuLbvh);
    pbrt::BVHStats bStats = sceneRes.GetBVHStats();

    pbrt::WavefrontIntegrator integrator;
    integrator.Initialize(renderWidth, renderHeight);

    pbrt::RenderSettings settings = lo.render;
    pbrt::ApplySceneRenderDirectives(dir, lo.directiveOverrides, &settings);
    settings.rrStartDepth = 3;
    settings.targetSpp = effSpp;
    settings.aovMode = lo.enableDenoise ? pbrt::AOVViewMode::kDenoised : pbrt::AOVViewMode::kBeauty;

    if (settings.colorMgmt.HasOcio() && settings.colorMgmt.HasLut()) {
        std::fprintf(stderr,
                     "[ColorMgmt] Cannot combine --ocio-config and --lut simultaneously; specify "
                     "one color transform source.\n");
        return 1;
    }
    if (settings.colorMgmt.HasOcio() || settings.colorMgmt.HasLut()) {
        pbrt::BakedColorLut3D validateLut;
        std::string colorErr;
        if (!pbrt::BakeColorTransformToLut3D(settings.colorMgmt, 17u, &validateLut, &colorErr)) {
            std::fprintf(stderr, "[ColorMgmt] Invalid color transform configuration: %s\n",
                         colorErr.c_str());
            return 1;
        }
    }

    pbrt::SampleStats st = integrator.RenderSamples(sceneRes, cam, settings, effSpp);
    uint64_t totalRays = st.raysTraced;
    double totalGpuMs = st.gpuTimeMs;
    integrator.ResolveAOVs();

    bool hasDenoised = false;
    float denoiseMs = 0.0f;
    std::string denoiseBackend = "disabled";
    if (lo.enableDenoise) {
        pbrt::Denoiser denoiser(lo.denoiserPref, sceneRes.Optix().SharedContext());
        denoiseBackend = denoiser.BackendName();
        if (!denoiser.IsReady()) {
            std::fprintf(stderr, "[Denoiser] Failed to initialize requested denoiser (%s).\n",
                         denoiseBackend.c_str());
            return 1;
        }
        hasDenoised = denoiser.Denoise(
            renderWidth, renderHeight, integrator.Film().linearColor.Data(),
            integrator.Film().linearAlbedo.Data(), integrator.Film().linearNormal.Data(),
            integrator.Film().denoisedColor.Data(), integrator.Stream());
        denoiseMs = denoiser.LastDenoiseMs();
    }

    pbrt::ExrWriteOptions exrOpts = lo.exrOptions;
    exrOpts.multilayer = opt.exrMultilayer;
    exrOpts.bakeBloom = settings.bloomBakeExr;
    exrOpts.includeAlpha =
        settings.transparentBackground || integrator.Film().passBuffers.HasAlpha();
    exrOpts.colorSpace = settings.colorMgmt.outputColorSpace;

    const pbrt::ExrMetadata exrMeta = pbrt::BuildExrMetadata(
        cam, renderWidth, renderHeight, sceneData.name,
        pbrt::EnumCliName(pbrt::kIntegratorTypeDescriptors, settings.integrator),
        sceneRes.BackendName(), denoiseBackend,
        pbrt::EnumCliName(pbrt::kTonemapModeDescriptors, settings.tonemap),
        settings.colorMgmt.outputColorSpace, effSpp, settings.maxDepth,
        static_cast<float>(totalGpuMs), settings.exposure, settings.bloomStrength,
        exrOpts.bakeBloom && settings.bloomStrength > 0.0f);

    if (!pbrt::ExportFilmImage(effPng, integrator, renderWidth, renderHeight, settings, hasDenoised,
                               exrOpts, &exrMeta, lo.png16, lo.jpegQuality)) {
        return 1;
    }

    if (!effExr.empty() && !pbrt::ExportFilmExr(effExr, integrator, renderWidth, renderHeight,
                                                settings, hasDenoised, exrOpts, &exrMeta)) {
        return 1;
    }

    double mraysPerSec =
        (totalGpuMs > 0.0) ? (static_cast<double>(totalRays) / (totalGpuMs * 1000.0)) : 0.0;
    double texMb = static_cast<double>(sceneRes.TextureVramBytes()) / (1024.0 * 1024.0);
    std::printf(
        "[%s] GPU=%s | Backend=%s | %ux%u @ %u spp | Accel: %u nodes, %u tris, depth %u (build "
        "%.2f ms) | "
        "Lights: %u (+%u punctual) | Tex: %u (%.1f MB) | Env: %s | Rays: %llu in %.2f ms "
        "(%.2f Mrays/s) | Denoise: %s (%.2f ms) -> %s\n",
        sceneData.name.c_str(), prop.name, sceneRes.BackendName(), renderWidth, renderHeight,
        effSpp, bStats.nodeCount, bStats.triCount, bStats.maxDepth, bStats.buildTimeMs,
        sceneRes.LightCount(), sceneRes.PunctualLightCount(), sceneRes.TextureCount(), texMb,
        sceneRes.HasEnvMap() ? "HDR" : "None", static_cast<unsigned long long>(totalRays),
        totalGpuMs, mraysPerSec, denoiseBackend.c_str(), denoiseMs, effPng.c_str());
    if (settings.adaptiveThreshold > 0.0f && st.totalPixels > 0u) {
        double convPct =
            100.0 * static_cast<double>(st.convergedPixels) / static_cast<double>(st.totalPixels);
        std::printf("[Adaptive] threshold=%.4f minSpp=%u | completed=%u/%u passes | "
                    "converged=%.1f%% (%u/%u)%s\n",
                    settings.adaptiveThreshold, settings.adaptiveMinSpp, st.completedSamples,
                    effSpp, convPct, st.convergedPixels, st.totalPixels,
                    st.allConverged ? " [early-exit]" : "");
    }
    if (sceneRes.IsTwoLevel()) {
        std::printf("[TLAS] instances=%u uniqueTris=%u effectiveTris=%u sortRays=%s\n",
                    sceneRes.InstanceCount(), sceneRes.UniqueTriCount(), bStats.triCount,
                    settings.sortRays ? "on" : "off");
    }

    return 0;
}

} // namespace

int main(int argc, char** argv) try {
    CliExplicitFlags cliSet;
    CliOptions opt = ParseArgs(argc, argv, &cliSet);
    if (opt.headless || opt.benchmark) {
        return RunHeadless(opt, cliSet);
    }
    pbrt::LaunchOptions lo = std::move(opt.launch);
    lo.enableDenoise = opt.hasDenoiseFlag ? lo.enableDenoise : pbrt::OptixBackend::IsAvailable();
    lo.render.enableRestirDI = opt.hasRestirFlag ? lo.render.enableRestirDI : true;
    return pbrt::RunInteractivePreview(lo);
} catch (const std::exception& e) {
    std::fprintf(stderr, "Fatal error: %s\n", e.what());
    return 1;
} catch (...) {
    std::fprintf(stderr, "Fatal unknown error\n");
    return 1;
}
