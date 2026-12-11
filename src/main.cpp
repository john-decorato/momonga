#include "camera/lens_presets.hpp"
#include "core/cuda_check.cuh"
#include "core/device_buffer.cuh"
#include "denoise/oidn_denoiser.hpp"
#include "display/image_io.hpp"
#include "display/preview_window.hpp"
#include "gpu/wavefront_integrator.hpp"
#include "lights/env_map.hpp"
#include "scene/builtin_scenes.hpp"
#include "scene/scene_loader.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

namespace {

struct CliOptions {
    bool headless = false;
    bool benchmark = false;
    bool denoise = false;
    bool hasDenoiseFlag = false;
    bool enableRestir = false;
    bool hasRestirFlag = false;
    bool enableRestirGI = false;
    uint32_t restirSpatialSamples = 3u;
    uint32_t restirSpatialPasses = 1u;
    bool enablePathGuiding = false;
    bool enableSmsCaustics = false;
    bool enableSpectral = false;
    float bloomStrength = 0.0f;
    float bloomThreshold = 1.0f;
    float adaptiveThreshold = 0.0f;
    uint32_t adaptiveMinSpp = 8u;
    pbrt::SamplerType samplerType = pbrt::SamplerType::kZSobol;
    pbrt::DenoiserBackendPref denoiserPref = pbrt::DenoiserBackendPref::kAuto;
    bool sortRays = true;
    pbrt::RayTraceBackend backend = pbrt::RayTraceBackend::kAuto;
    std::string bvhCachePath;
    pbrt::BuiltinSceneId scene = pbrt::BuiltinSceneId::kCornell;
    std::vector<std::string> sceneFiles;
    pbrt::SceneLightingCliOverrides lighting;
    pbrt::CameraCliOverrides camera;
    pbrt::SceneGeometryCliOverrides geometryOverrides;
    uint32_t width = 1280;
    uint32_t height = 720;
    bool widthSpecified = false;
    bool heightSpecified = false;
    uint32_t maxTexRes = 0;
    float exposure = 0.0f;
    uint32_t spp = 64;
    int maxDepth = 8;
    int volumeMaxDepth = 8;
    int sssMaxSteps = 128;
    bool enableEquiangular = true;
    pbrt::PixelFilterType pixelFilter = pbrt::PixelFilterType::kGaussian;
    float filterRadius = 1.5f;
    bool filterRadiusSpecified = false;
    float filterSigma = 0.5f;
    float filterB = 1.0f / 3.0f;
    float filterC = 1.0f / 3.0f;
    float indirectClamp = 0.0f;
    pbrt::TonemapMode tonemap = pbrt::TonemapMode::kACES;
    bool exrMultilayer = false;
    float animTime = 0.0f;
    std::string outputPng = "render.png";
    std::string outputExr;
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

CliOptions ParseArgs(int argc, char** argv) {
    CliOptions opt;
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
            opt.geometryOverrides.subdivLevels =
                static_cast<uint32_t>(std::max(0, std::stoi(nextStr("--subdiv-levels"))));
            continue;
        }
        if (a == "--subdiv-scheme") {
            opt.geometryOverrides.subdivScheme = nextStr("--subdiv-scheme");
            continue;
        }
        if (a == "--adaptive-subdiv") {
            if (i + 1 < argc &&
                (std::string(argv[i + 1]) == "0" || std::string(argv[i + 1]) == "1")) {
                opt.geometryOverrides.adaptiveSubdiv = (std::stoi(argv[++i]) != 0);
            } else {
                opt.geometryOverrides.adaptiveSubdiv = true;
            }
            continue;
        }
        if (a == "--adaptive-target-px") {
            opt.geometryOverrides.adaptiveTargetPx =
                std::max(0.25f, std::stof(nextStr("--adaptive-target-px")));
            continue;
        }
        if (a == "--displacement-map") {
            opt.geometryOverrides.displacementMap = nextStr("--displacement-map");
            continue;
        }
        if (a == "--displacement-scale") {
            opt.geometryOverrides.displacementScale = std::stof(nextStr("--displacement-scale"));
            continue;
        }
        if (a == "--displacement-midlevel") {
            opt.geometryOverrides.displacementMidlevel =
                std::stof(nextStr("--displacement-midlevel"));
            continue;
        }
        if (a == "--displacement-vector") {
            if (i + 1 < argc &&
                (std::string(argv[i + 1]) == "0" || std::string(argv[i + 1]) == "1")) {
                opt.geometryOverrides.displacementVector = (std::stoi(argv[++i]) != 0);
            } else {
                opt.geometryOverrides.displacementVector = true;
            }
            continue;
        }
        if (a == "--headless") {
            opt.headless = true;
        } else if (a == "--benchmark") {
            opt.benchmark = true;
        } else if (a == "--scene") {
            opt.scene = pbrt::ParseSceneName(nextStr("--scene"));
        } else if (a == "--file") {
            opt.sceneFiles.push_back(nextStr("--file"));
        } else if (a == "--camera") {
            opt.camera.cameraIdx = std::stoi(nextStr("--camera"));
        } else if (a == "--cam-pos") {
            opt.camera.camPos = ParseVec3Arg(nextStr("--cam-pos"), "--cam-pos");
            opt.camera.hasCamPos = true;
        } else if (a == "--cam-lookat") {
            opt.camera.camLookAt = ParseVec3Arg(nextStr("--cam-lookat"), "--cam-lookat");
            opt.camera.hasCamLookAt = true;
        } else if (a == "--cam-up") {
            opt.camera.camUp = ParseVec3Arg(nextStr("--cam-up"), "--cam-up");
            opt.camera.hasCamUp = true;
        } else if (a == "--cam-fov") {
            opt.camera.camFov = std::stof(nextStr("--cam-fov"));
            opt.camera.hasCamFov = true;
        } else if (a == "--env") {
            opt.lighting.envMapPath = nextStr("--env");
        } else if (a == "--env-intensity") {
            opt.lighting.envIntensity = std::stof(nextStr("--env-intensity"));
            opt.lighting.hasEnvIntensity = true;
        } else if (a == "--env-rot") {
            opt.lighting.envRotDeg = std::stof(nextStr("--env-rot"));
            opt.lighting.hasEnvRot = true;
        } else if (a == "--env-tint") {
            opt.lighting.envTint = ParseVec3Arg(nextStr("--env-tint"), "--env-tint");
            opt.lighting.hasEnvTint = true;
        } else if (a == "--env-rot3d") {
            opt.lighting.envRotEulerDeg = ParseVec3Arg(nextStr("--env-rot3d"), "--env-rot3d");
            opt.lighting.hasEnvRot3D = true;
        } else if (a == "--portal") {
            std::vector<float> f = ParseFloatListArg(nextStr("--portal"), 12, "--portal");
            pbrt::GpuPortalLight portal = pbrt::MakePortalLight(
                pbrt::Point3f(f[0], f[1], f[2]), pbrt::Point3f(f[3], f[4], f[5]),
                pbrt::Point3f(f[6], f[7], f[8]), pbrt::Point3f(f[9], f[10], f[11]));
            if (portal.area > 1e-8f) {
                opt.lighting.portals.push_back(portal);
            }
        } else if (a == "--exposure") {
            opt.exposure = std::stof(nextStr("--exposure"));
        } else if (a == "--sky-intensity") {
            opt.lighting.skyIntensity = std::stof(nextStr("--sky-intensity"));
            opt.lighting.hasSkyIntensity = true;
        } else if (a == "--sun-dir") {
            opt.lighting.sunDir = ParseVec3Arg(nextStr("--sun-dir"), "--sun-dir");
            opt.lighting.hasSun = true;
            opt.lighting.hasSunDir = true;
        } else if (a == "--sun-intensity") {
            opt.lighting.sunIntensity = std::stof(nextStr("--sun-intensity"));
            opt.lighting.hasSun = true;
            opt.lighting.hasSunIntensity = true;
        } else if (a == "--sun-color") {
            opt.lighting.sunColor = ParseVec3Arg(nextStr("--sun-color"), "--sun-color");
            opt.lighting.hasSun = true;
            opt.lighting.hasSunColor = true;
        } else if (a == "--ies") {
            opt.lighting.iesFile = nextStr("--ies");
        } else if (a == "--ies-pos") {
            opt.lighting.iesPos = ParseVec3Arg(nextStr("--ies-pos"), "--ies-pos");
        } else if (a == "--ies-dir") {
            opt.lighting.iesDir = ParseVec3Arg(nextStr("--ies-dir"), "--ies-dir");
        } else if (a == "--ies-intensity") {
            opt.lighting.iesIntensity = std::stof(nextStr("--ies-intensity"));
        } else if (a == "--ies-color") {
            opt.lighting.iesColor = ParseVec3Arg(nextStr("--ies-color"), "--ies-color");
        } else if (a == "--ies-tilt") {
            opt.lighting.iesTiltDeg = std::stof(nextStr("--ies-tilt"));
        } else if (a == "--gobo") {
            opt.lighting.goboFile = nextStr("--gobo");
        } else if (a == "--gobo-pos") {
            opt.lighting.goboPos = ParseVec3Arg(nextStr("--gobo-pos"), "--gobo-pos");
        } else if (a == "--gobo-dir") {
            opt.lighting.goboDir = ParseVec3Arg(nextStr("--gobo-dir"), "--gobo-dir");
        } else if (a == "--gobo-fov") {
            opt.lighting.goboFovDeg = std::stof(nextStr("--gobo-fov"));
        } else if (a == "--gobo-aspect") {
            opt.lighting.goboAspect = std::stof(nextStr("--gobo-aspect"));
            opt.lighting.hasGoboAspect = true;
        } else if (a == "--gobo-roll") {
            opt.lighting.goboRollDeg = std::stof(nextStr("--gobo-roll"));
        } else if (a == "--gobo-intensity") {
            opt.lighting.goboIntensity = std::stof(nextStr("--gobo-intensity"));
        } else if (a == "--gobo-color") {
            opt.lighting.goboColor = ParseVec3Arg(nextStr("--gobo-color"), "--gobo-color");
        } else if (a == "--width") {
            opt.width = static_cast<uint32_t>(std::stoul(nextStr("--width")));
            opt.widthSpecified = true;
        } else if (a == "--height") {
            opt.height = static_cast<uint32_t>(std::stoul(nextStr("--height")));
            opt.heightSpecified = true;
        } else if (a == "--max-tex-res") {
            opt.maxTexRes = static_cast<uint32_t>(std::stoul(nextStr("--max-tex-res")));
        } else if (a == "--lens-radius") {
            opt.camera.lensRadius = std::stof(nextStr("--lens-radius"));
            opt.camera.hasLensRadius = true;
        } else if (a == "--focal-distance") {
            opt.camera.focalDistance = std::stof(nextStr("--focal-distance"));
            opt.camera.hasFocalDistance = true;
        } else if (a == "--spp") {
            opt.spp = static_cast<uint32_t>(std::stoul(nextStr("--spp")));
        } else if (a == "--max-depth") {
            opt.maxDepth = std::stoi(nextStr("--max-depth"));
        } else if (a == "--volume-max-depth") {
            opt.volumeMaxDepth = std::max(0, std::stoi(nextStr("--volume-max-depth")));
        } else if (a == "--equiangular") {
            opt.enableEquiangular = (std::stoi(nextStr("--equiangular")) != 0);
        } else if (a == "--sss-max-steps") {
            opt.sssMaxSteps = std::max(0, std::stoi(nextStr("--sss-max-steps")));
        } else if (a == "--denoise") {
            opt.denoise = (std::stoi(nextStr("--denoise")) != 0);
            opt.hasDenoiseFlag = true;
        } else if (a == "--denoiser") {
            std::string dn = nextStr("--denoiser");
            if (dn == "optix") {
                opt.denoiserPref = pbrt::DenoiserBackendPref::kOptiX;
            } else if (dn == "oidn") {
                opt.denoiserPref = pbrt::DenoiserBackendPref::kOIDN;
            } else {
                opt.denoiserPref = pbrt::DenoiserBackendPref::kAuto;
            }
        } else if (a == "--restir") {
            opt.enableRestir = (std::stoi(nextStr("--restir")) != 0);
            opt.hasRestirFlag = true;
        } else if (a == "--restir-gi") {
            opt.enableRestirGI = (std::stoi(nextStr("--restir-gi")) != 0);
        } else if (a == "--restir-spatial-samples") {
            int k = std::stoi(nextStr("--restir-spatial-samples"));
            opt.restirSpatialSamples = static_cast<uint32_t>(std::max(0, std::min(8, k)));
        } else if (a == "--restir-spatial-passes") {
            int p = std::stoi(nextStr("--restir-spatial-passes"));
            opt.restirSpatialPasses = static_cast<uint32_t>(std::max(1, std::min(4, p)));
        } else if (a == "--path-guiding") {
            opt.enablePathGuiding = (std::stoi(nextStr("--path-guiding")) != 0);
        } else if (a == "--sms-caustics") {
            opt.enableSmsCaustics = (std::stoi(nextStr("--sms-caustics")) != 0);
        } else if (a == "--spectral") {
            opt.enableSpectral = (std::stoi(nextStr("--spectral")) != 0);
        } else if (a == "--bloom") {
            opt.bloomStrength = std::stof(nextStr("--bloom"));
        } else if (a == "--bloom-threshold") {
            opt.bloomThreshold = std::stof(nextStr("--bloom-threshold"));
        } else if (a == "--aperture-blades") {
            opt.camera.apertureBlades = std::stoi(nextStr("--aperture-blades"));
        } else if (a == "--vignette") {
            opt.camera.vignetteStrength = std::stof(nextStr("--vignette"));
        } else if (a == "--lens-preset" || a == "--lens") {
            opt.camera.lensPresetId = pbrt::ParseLensPresetName(nextStr(a.c_str()));
        } else if (a == "--camera-type") {
            std::string ct = nextStr("--camera-type");
            opt.camera.hasCameraType = true;
            if (ct == "orthographic" || ct == "ortho") {
                opt.camera.cameraType = pbrt::CameraType::kOrthographic;
            } else if (ct == "environment" || ct == "env") {
                opt.camera.cameraType = pbrt::CameraType::kEnvironment;
            } else if (ct == "realistic") {
                opt.camera.cameraType = pbrt::CameraType::kRealistic;
            } else if (ct == "fisheye") {
                opt.camera.cameraType = pbrt::CameraType::kFisheye;
            } else if (ct == "ods" || ct == "spherical" || ct == "spherical-stereo") {
                opt.camera.cameraType = pbrt::CameraType::kSphericalStereo;
            } else {
                opt.camera.cameraType = pbrt::CameraType::kPerspective;
            }
        } else if (a == "--lens-file") {
            opt.camera.lensFile = nextStr("--lens-file");
        } else if (a == "--sensor-width") {
            opt.camera.sensorWidthMm = std::stof(nextStr("--sensor-width"));
            opt.camera.hasSensorWidthMm = true;
        } else if (a == "--aperture-diameter") {
            float diamMm = std::stof(nextStr("--aperture-diameter"));
            opt.camera.lensRadius = 0.5f * std::max(0.0f, diamMm) * 0.001f;
            opt.camera.hasLensRadius = true;
        } else if (a == "--aperture-map") {
            opt.camera.apertureMapPath = nextStr("--aperture-map");
        } else if (a == "--shift") {
            std::vector<float> v = ParseFloatListArg(nextStr("--shift"), 2, "--shift");
            opt.camera.shiftX = v[0];
            opt.camera.shiftY = v[1];
        } else if (a == "--tilt") {
            std::vector<float> v = ParseFloatListArg(nextStr("--tilt"), 2, "--tilt");
            opt.camera.tiltXDeg = v[0];
            opt.camera.tiltYDeg = v[1];
        } else if (a == "--radial-distortion") {
            std::vector<float> v =
                ParseFloatListArg(nextStr("--radial-distortion"), 2, "--radial-distortion");
            opt.camera.radialK1 = v[0];
            opt.camera.radialK2 = v[1];
        } else if (a == "--cats-eye") {
            opt.camera.catsEyeStrength = std::stof(nextStr("--cats-eye"));
        } else if (a == "--fisheye-fov") {
            opt.camera.fisheyeFovDeg = std::stof(nextStr("--fisheye-fov"));
            opt.camera.hasFisheyeFov = true;
        } else if (a == "--ipd") {
            opt.camera.interocularDist = std::stof(nextStr("--ipd"));
            opt.camera.hasIpd = true;
        } else if (a == "--adaptive") {
            opt.adaptiveThreshold = std::stof(nextStr("--adaptive"));
        } else if (a == "--adaptive-min-spp") {
            opt.adaptiveMinSpp =
                static_cast<uint32_t>(std::max(2, std::stoi(nextStr("--adaptive-min-spp"))));
        } else if (a == "--sampler") {
            std::string smp = nextStr("--sampler");
            if (smp == "sobol" || smp == "owen-sobol") {
                opt.samplerType = pbrt::SamplerType::kOwenSobol;
            } else if (smp == "independent" || smp == "indep") {
                opt.samplerType = pbrt::SamplerType::kIndependent;
            } else {
                opt.samplerType = pbrt::SamplerType::kZSobol;
            }
        } else if (a == "--sort-rays") {
            opt.sortRays = (std::stoi(nextStr("--sort-rays")) != 0);
        } else if (a == "--backend") {
            opt.backend = pbrt::ParseBackendName(nextStr("--backend"));
        } else if (a == "--bvh-builder") {
            std::string bb = nextStr("--bvh-builder");
            std::transform(bb.begin(), bb.end(), bb.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (bb != "embree" && bb != "lbvh") {
                std::fprintf(stderr, "Invalid --bvh-builder '%s' (expected 'embree' or 'lbvh')\n",
                             bb.c_str());
                std::exit(EXIT_FAILURE);
            }
            opt.geometryOverrides.bvhBuilder = std::move(bb);
        } else if (a == "--bvh-cache") {
            opt.bvhCachePath = nextStr("--bvh-cache");
        } else if (a == "--physical-sky") {
            opt.lighting.physicalSky = true;
        } else if (a == "--sun-elevation") {
            opt.lighting.sunElevationDeg = std::stof(nextStr("--sun-elevation"));
            opt.lighting.hasSunElevation = true;
            opt.lighting.physicalSky = true;
        } else if (a == "--sun-azimuth") {
            opt.lighting.sunAzimuthDeg = std::stof(nextStr("--sun-azimuth"));
            opt.lighting.hasSunAzimuth = true;
            opt.lighting.physicalSky = true;
        } else if (a == "--sky-turbidity") {
            opt.lighting.skyTurbidity = std::stof(nextStr("--sky-turbidity"));
            opt.lighting.hasSkyTurbidity = true;
            opt.lighting.physicalSky = true;
        } else if (a == "--sky-ground-albedo") {
            opt.lighting.skyGroundAlbedo =
                ParseVec3Arg(nextStr("--sky-ground-albedo"), "--sky-ground-albedo");
            opt.lighting.hasSkyGroundAlbedo = true;
            opt.lighting.physicalSky = true;
        } else if (a == "--sky-ozone") {
            opt.lighting.skyOzone = std::stof(nextStr("--sky-ozone"));
            opt.lighting.hasSkyOzone = true;
            opt.lighting.physicalSky = true;
        } else if (a == "--sky-aerosol") {
            opt.lighting.skyAerosol = std::stof(nextStr("--sky-aerosol"));
            opt.lighting.hasSkyAerosol = true;
            opt.lighting.physicalSky = true;
        } else if (a == "--sky-altitude") {
            opt.lighting.skyAltitude = std::stof(nextStr("--sky-altitude"));
            opt.lighting.hasSkyAltitude = true;
            opt.lighting.physicalSky = true;
        } else if (a == "--sky-sun-radius") {
            opt.lighting.skySunRadius = std::stof(nextStr("--sky-sun-radius"));
            opt.lighting.hasSkySunRadius = true;
            opt.lighting.physicalSky = true;
        } else if (a == "--sky-sun-intensity") {
            opt.lighting.skySunIntensity = std::stof(nextStr("--sky-sun-intensity"));
            opt.lighting.hasSkySunIntensity = true;
            opt.lighting.physicalSky = true;
        } else if (a == "--sky-aerial-perspective") {
            opt.lighting.skyAerial = (std::stoi(nextStr("--sky-aerial-perspective")) != 0);
            opt.lighting.hasSkyAerial = true;
            opt.lighting.physicalSky = true;
        } else if (a == "--sky-aerial-scale") {
            opt.lighting.skyAerialScale = std::stof(nextStr("--sky-aerial-scale"));
            opt.lighting.hasSkyAerialScale = true;
            opt.lighting.physicalSky = true;
        } else if (a == "--filter") {
            std::string flt = nextStr("--filter");
            if (flt == "box") {
                opt.pixelFilter = pbrt::PixelFilterType::kBox;
                if (!opt.filterRadiusSpecified) opt.filterRadius = 0.5f;
            } else if (flt == "mitchell") {
                opt.pixelFilter = pbrt::PixelFilterType::kMitchell;
                if (!opt.filterRadiusSpecified) opt.filterRadius = 2.0f;
            } else if (flt == "bh" || flt == "blackman-harris") {
                opt.pixelFilter = pbrt::PixelFilterType::kBlackmanHarris;
                if (!opt.filterRadiusSpecified) opt.filterRadius = 1.5f;
            } else {
                opt.pixelFilter = pbrt::PixelFilterType::kGaussian;
                if (!opt.filterRadiusSpecified) opt.filterRadius = 1.5f;
            }
        } else if (a == "--filter-radius") {
            opt.filterRadius = std::max(0.1f, std::stof(nextStr("--filter-radius")));
            opt.filterRadiusSpecified = true;
        } else if (a == "--filter-sigma") {
            opt.filterSigma = std::max(0.05f, std::stof(nextStr("--filter-sigma")));
        } else if (a == "--filter-b") {
            opt.filterB = std::stof(nextStr("--filter-b"));
        } else if (a == "--filter-c") {
            opt.filterC = std::stof(nextStr("--filter-c"));
        } else if (a == "--clamp-indirect") {
            opt.indirectClamp = std::stof(nextStr("--clamp-indirect"));
        } else if (a == "--tonemap") {
            std::string tm = nextStr("--tonemap");
            if (tm == "reinhard") {
                opt.tonemap = pbrt::TonemapMode::kReinhard;
            } else if (tm == "linear") {
                opt.tonemap = pbrt::TonemapMode::kLinearClamp;
            } else if (tm == "agx") {
                opt.tonemap = pbrt::TonemapMode::kAgX;
            } else if (tm == "pbr-neutral" || tm == "neutral") {
                opt.tonemap = pbrt::TonemapMode::kPBRNeutral;
            } else {
                opt.tonemap = pbrt::TonemapMode::kACES;
            }
        } else if (a == "--exr-multilayer") {
            opt.exrMultilayer = true;
        } else if (a == "--fog-density") {
            opt.lighting.fogDensity = std::stof(nextStr("--fog-density"));
        } else if (a == "--fog-g") {
            opt.lighting.fogG = std::stof(nextStr("--fog-g"));
        } else if (a == "--fog-phase") {
            opt.lighting.fogPhase = nextStr("--fog-phase");
        } else if (a == "--volume") {
            opt.lighting.volumePath = nextStr("--volume");
        } else if (a == "--volume-density") {
            opt.lighting.volumeDensityScale = std::stof(nextStr("--volume-density"));
        } else if (a == "--volume-g") {
            opt.lighting.volumeG = std::stof(nextStr("--volume-g"));
        } else if (a == "--volume-phase") {
            opt.lighting.volumePhase = nextStr("--volume-phase");
        } else if (a == "--volume-phase-g2") {
            opt.lighting.volumePhaseG2 = std::stof(nextStr("--volume-phase-g2"));
        } else if (a == "--volume-phase-blend") {
            opt.lighting.volumePhaseBlend = std::stof(nextStr("--volume-phase-blend"));
        } else if (a == "--volume-phase-alpha") {
            opt.lighting.volumePhaseAlpha = std::stof(nextStr("--volume-phase-alpha"));
        } else if (a == "--volume-pos") {
            opt.lighting.volumePos = ParseVec3Arg(nextStr("--volume-pos"), "--volume-pos");
        } else if (a == "--volume-scale") {
            std::string scStr = nextStr("--volume-scale");
            if (scStr.find(',') != std::string::npos) {
                opt.lighting.volumeScale = ParseVec3Arg(scStr, "--volume-scale");
            } else {
                float u = std::stof(scStr);
                opt.lighting.volumeScale = pbrt::Vec3f(u, u, u);
            }
        } else if (a == "--volume-rot") {
            opt.lighting.volumeRotDeg = ParseVec3Arg(nextStr("--volume-rot"), "--volume-rot");
        } else if (a == "--volume-temp-scale") {
            opt.lighting.volumeTempScale = std::stof(nextStr("--volume-temp-scale"));
        } else if (a == "--volume-bb-intensity") {
            opt.lighting.volumeBlackbodyIntensity = std::stof(nextStr("--volume-bb-intensity"));
        } else if (a == "--anim-time") {
            opt.animTime = std::stof(nextStr("--anim-time"));
        } else if (a == "--anim-clip") {
            opt.geometryOverrides.animClip = nextStr("--anim-clip");
        } else if (a == "--skinning-mode") {
            opt.geometryOverrides.skinningMode = nextStr("--skinning-mode");
        } else if (a == "--shutter-time") {
            opt.camera.shutterTime = std::stof(nextStr("--shutter-time"));
        } else if (a == "--shutter-open") {
            opt.camera.shutterOpen = std::stof(nextStr("--shutter-open"));
            opt.camera.hasShutterOpen = true;
        } else if (a == "--shutter-close") {
            opt.camera.shutterClose = std::stof(nextStr("--shutter-close"));
            opt.camera.hasShutterClose = true;
        } else if (a == "--motion-steps") {
            opt.camera.motionSteps =
                static_cast<uint32_t>(std::max(2, std::stoi(nextStr("--motion-steps"))));
        } else if (a == "--output") {
            opt.outputPng = nextStr("--output");
        } else if (a == "--exr") {
            opt.outputExr = nextStr("--exr");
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
    return opt;
}

int RunHeadless(const CliOptions& opt) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    pbrt::SceneData sceneData;
    if (!opt.sceneFiles.empty()) {
        if (!pbrt::LoadScenesFromFiles(opt.sceneFiles, &sceneData)) {
            return 1;
        }
    } else {
        sceneData = pbrt::CreateBuiltinScene(opt.scene);
    }

    if (!pbrt::ApplyLightingOverrides(opt.lighting, &sceneData)) {
        return 1;
    }
    pbrt::ApplySceneAnimationOverrides(&sceneData, opt.geometryOverrides);
    pbrt::CaptureSceneAnimationMotion(&sceneData, opt.animTime, opt.camera.shutterTime,
                                      opt.camera.shutterOpen, opt.camera.shutterClose,
                                      opt.camera.hasShutterOpen, opt.camera.hasShutterClose,
                                      opt.camera.motionSteps);

    uint32_t renderWidth = opt.width;
    uint32_t renderHeight = opt.height;
    if (!opt.widthSpecified && !opt.heightSpecified && sceneData.hasFilmResolution &&
        sceneData.filmWidth > 0u && sceneData.filmHeight > 0u) {
        renderWidth = sceneData.filmWidth;
        renderHeight = sceneData.filmHeight;
    }

    pbrt::CameraParams cam = sceneData.defaultCamera;
    if (opt.camera.cameraIdx >= 0) {
        if (static_cast<size_t>(opt.camera.cameraIdx) < sceneData.cameras.size()) {
            cam = sceneData.cameras[opt.camera.cameraIdx].params;
        } else {
            std::fprintf(stderr, "Camera index %d out of range (%zu cameras available)\n",
                         opt.camera.cameraIdx, sceneData.cameras.size());
            return 1;
        }
    }
    pbrt::ApplyCameraCliOverrides(opt.camera, &cam);
    sceneData.defaultCamera = cam;
    if (!pbrt::ApplySceneGeometryOverrides(&sceneData, opt.geometryOverrides, renderHeight)) {
        return 1;
    }

    std::string resolvedCachePath = opt.bvhCachePath;
    if (resolvedCachePath == "auto" && !opt.sceneFiles.empty()) {
        resolvedCachePath = opt.sceneFiles.front() + ".bvhcache";
    }

    const bool useGpuLbvh = (opt.geometryOverrides.bvhBuilder == "lbvh");
    pbrt::SceneResource sceneRes;
    sceneRes.Build(sceneData, opt.maxTexRes, resolvedCachePath, opt.backend, useGpuLbvh);
    pbrt::BVHStats bStats = sceneRes.GetBVHStats();

    pbrt::WavefrontIntegrator integrator;
    integrator.Initialize(renderWidth, renderHeight);

    pbrt::RenderSettings settings;
    settings.maxDepth = opt.maxDepth;
    settings.volumeMaxDepth = opt.volumeMaxDepth;
    settings.enableEquiangular = opt.enableEquiangular;
    settings.sssMaxSteps = opt.sssMaxSteps;
    settings.rrStartDepth = 3;
    settings.tonemap = opt.tonemap;
    settings.exposure = opt.exposure;
    settings.sortRays = opt.sortRays;
    settings.enableRestirDI = opt.enableRestir;
    settings.enableRestirGI = opt.enableRestirGI;
    settings.restirSpatialSamples = opt.restirSpatialSamples;
    settings.restirSpatialPasses = opt.restirSpatialPasses;
    settings.enablePathGuiding = opt.enablePathGuiding;
    settings.enableSmsCaustics = opt.enableSmsCaustics;
    settings.enableSpectral = opt.enableSpectral;
    settings.bloomStrength = opt.bloomStrength;
    settings.bloomThreshold = opt.bloomThreshold;
    settings.adaptiveThreshold = opt.adaptiveThreshold;
    settings.adaptiveMinSpp = opt.adaptiveMinSpp;
    settings.samplerType = opt.samplerType;
    settings.targetSpp = opt.spp;
    settings.pixelFilter = opt.pixelFilter;
    settings.filterRadius = opt.filterRadius;
    settings.filterSigma = opt.filterSigma;
    settings.filterB = opt.filterB;
    settings.filterC = opt.filterC;
    settings.indirectClamp = opt.indirectClamp;
    settings.aovMode = opt.denoise ? pbrt::AOVViewMode::kDenoised : pbrt::AOVViewMode::kBeauty;

    pbrt::SampleStats st = integrator.RenderSamples(sceneRes, cam, settings, opt.spp);
    uint64_t totalRays = st.raysTraced;
    double totalGpuMs = st.gpuTimeMs;
    integrator.ResolveAOVs();

    bool hasDenoised = false;
    float denoiseMs = 0.0f;
    std::string denoiseBackend = "disabled";
    if (opt.denoise) {
        pbrt::OidnDenoiser denoiser(opt.denoiserPref);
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

    pbrt::DeviceBuffer<uchar4> dRgba(static_cast<size_t>(renderWidth) * renderHeight);
    integrator.TonemapToRGBA8(dRgba.Data(), settings, hasDenoised);

    std::vector<uchar4> hRgba = dRgba.DownloadVector();
    if (!pbrt::SavePNG(opt.outputPng, renderWidth, renderHeight,
                       reinterpret_cast<const uint8_t*>(hRgba.data()))) {
        return 1;
    }

    if (!opt.outputExr.empty()) {
        const auto& srcBuf =
            hasDenoised ? integrator.Film().denoisedColor : integrator.Film().linearColor;
        std::vector<float> hExr = srcBuf.DownloadVector();
        if (opt.exrMultilayer) {
            std::vector<float> hAlb = integrator.Film().linearAlbedo.DownloadVector();
            std::vector<float> hNrm = integrator.Film().linearNormal.DownloadVector();
            std::vector<float> hPos = integrator.Film().linearPos.DownloadVector();
            std::vector<float> hDep = integrator.Film().linearDepth.DownloadVector();
            std::vector<float> hDir = integrator.Film().linearDirect.DownloadVector();
            std::vector<float> hInd = integrator.Film().linearIndirect.DownloadVector();
            std::vector<float> hVol = integrator.Film().linearVolume.DownloadVector();
            std::vector<float> hVolScat = integrator.Film().linearVolumeScatter.DownloadVector();
            std::vector<float> hRgh = integrator.Film().linearRoughness.DownloadVector();
            std::vector<float> hMet = integrator.Film().linearMetallic.DownloadVector();
            std::vector<float> hOid = integrator.Film().linearObjectId.DownloadVector();
            std::vector<float> hMot = integrator.Film().linearMotion.DownloadVector();
            std::vector<uint32_t> hSmpU32 = integrator.Film().pixelSamples.DownloadVector();
            std::vector<float> hSmp(hSmpU32.size());
            for (size_t si = 0; si < hSmpU32.size(); ++si) {
                hSmp[si] = static_cast<float>(hSmpU32[si]);
            }
            std::vector<float> hErr = integrator.Film().linearError.DownloadVector();
            std::vector<pbrt::ExrLayer> layers = {
                {"", hExr.data(), 3u},
                {"albedo", hAlb.data(), 3u},
                {"normal", hNrm.data(), 3u},
                {"position", hPos.data(), 3u},
                {"depth", hDep.data(), 1u},
                {"direct", hDir.data(), 3u},
                {"indirect", hInd.data(), 3u},
                {"volume", hVol.data(), 3u},
                {"volumeScatter", hVolScat.data(), 3u},
                {"roughness", hRgh.data(), 1u},
                {"metallic", hMet.data(), 1u},
                {"objectId", hOid.data(), 1u},
                {"motion", hMot.data(), 2u},
                {"samples", hSmp.data(), 1u},
                {"error", hErr.data(), 1u},
            };
            if (!pbrt::SaveMultiLayerEXR(opt.outputExr, renderWidth, renderHeight, layers)) {
                return 1;
            }
        } else if (!pbrt::SaveEXR(opt.outputExr, renderWidth, renderHeight, hExr.data())) {
            return 1;
        }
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
        opt.spp, bStats.nodeCount, bStats.triCount, bStats.maxDepth, bStats.buildTimeMs,
        sceneRes.LightCount(), sceneRes.PunctualLightCount(), sceneRes.TextureCount(), texMb,
        sceneRes.HasEnvMap() ? "HDR" : "None", static_cast<unsigned long long>(totalRays),
        totalGpuMs, mraysPerSec, denoiseBackend.c_str(), denoiseMs, opt.outputPng.c_str());
    if (opt.adaptiveThreshold > 0.0f && st.totalPixels > 0u) {
        double convPct =
            100.0 * static_cast<double>(st.convergedPixels) / static_cast<double>(st.totalPixels);
        std::printf("[Adaptive] threshold=%.4f minSpp=%u | completed=%u/%u passes | "
                    "converged=%.1f%% (%u/%u)%s\n",
                    opt.adaptiveThreshold, opt.adaptiveMinSpp, st.completedSamples, opt.spp,
                    convPct, st.convergedPixels, st.totalPixels,
                    st.allConverged ? " [early-exit]" : "");
    }
    if (sceneRes.IsTwoLevel()) {
        std::printf("[TLAS] instances=%u uniqueTris=%u effectiveTris=%u sortRays=%s\n",
                    sceneRes.InstanceCount(), sceneRes.UniqueTriCount(), bStats.triCount,
                    opt.sortRays ? "on" : "off");
    }

    return 0;
}

} // namespace

int main(int argc, char** argv) try {
    CliOptions opt = ParseArgs(argc, argv);
    if (opt.headless || opt.benchmark) {
        return RunHeadless(opt);
    }
    pbrt::LaunchOptions lo;
    lo.initialScene = opt.scene;
    lo.sceneFiles = opt.sceneFiles;
    lo.lighting = opt.lighting;
    lo.camera = opt.camera;
    lo.geometryOverrides = opt.geometryOverrides;
    lo.width = opt.width;
    lo.height = opt.height;
    lo.maxTexRes = opt.maxTexRes;
    lo.exposure = opt.exposure;
    lo.maxDepth = opt.maxDepth;
    lo.volumeMaxDepth = opt.volumeMaxDepth;
    lo.sssMaxSteps = opt.sssMaxSteps;
    lo.enableEquiangular = opt.enableEquiangular;
    lo.enableDenoise = opt.hasDenoiseFlag ? opt.denoise : pbrt::OptixBackend::IsAvailable();
    lo.enableRestir = opt.hasRestirFlag ? opt.enableRestir : true;
    lo.restirSpatialSamples = opt.restirSpatialSamples;
    lo.restirSpatialPasses = opt.restirSpatialPasses;
    lo.adaptiveThreshold = opt.adaptiveThreshold;
    lo.adaptiveMinSpp = opt.adaptiveMinSpp;
    lo.samplerType = opt.samplerType;
    lo.denoiserPref = opt.denoiserPref;
    lo.sortRays = opt.sortRays;
    lo.backend = opt.backend;
    lo.bvhCachePath = (opt.bvhCachePath == "auto" && !opt.sceneFiles.empty())
                          ? (opt.sceneFiles.front() + ".bvhcache")
                          : opt.bvhCachePath;
    lo.pixelFilter = opt.pixelFilter;
    lo.filterRadius = opt.filterRadius;
    lo.filterSigma = opt.filterSigma;
    lo.filterB = opt.filterB;
    lo.filterC = opt.filterC;
    lo.indirectClamp = opt.indirectClamp;
    lo.tonemap = opt.tonemap;
    lo.animTime = opt.animTime;
    lo.enableRestirGI = opt.enableRestirGI;
    lo.enablePathGuiding = opt.enablePathGuiding;
    lo.enableSmsCaustics = opt.enableSmsCaustics;
    lo.enableSpectral = opt.enableSpectral;
    lo.bloomStrength = opt.bloomStrength;
    lo.bloomThreshold = opt.bloomThreshold;
    return pbrt::RunInteractivePreview(lo);
} catch (const std::exception& e) {
    std::fprintf(stderr, "Fatal error: %s\n", e.what());
    return 1;
} catch (...) {
    std::fprintf(stderr, "Fatal unknown error\n");
    return 1;
}
