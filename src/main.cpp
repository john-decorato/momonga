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
            lo.geometryOverrides.subdivScheme = nextStr("--subdiv-scheme");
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
        } else if (a == "--benchmark") {
            opt.benchmark = true;
        } else if (a == "--scene") {
            lo.initialScene = pbrt::ParseSceneName(nextStr("--scene"));
        } else if (a == "--file") {
            lo.sceneFiles.push_back(nextStr("--file"));
        } else if (a == "--camera") {
            lo.camera.cameraIdx = std::stoi(nextStr("--camera"));
        } else if (a == "--cam-pos") {
            lo.camera.camPos = ParseVec3Arg(nextStr("--cam-pos"), "--cam-pos");
            lo.camera.hasCamPos = true;
        } else if (a == "--cam-lookat") {
            lo.camera.camLookAt = ParseVec3Arg(nextStr("--cam-lookat"), "--cam-lookat");
            lo.camera.hasCamLookAt = true;
        } else if (a == "--cam-up") {
            lo.camera.camUp = ParseVec3Arg(nextStr("--cam-up"), "--cam-up");
            lo.camera.hasCamUp = true;
        } else if (a == "--cam-fov") {
            lo.camera.camFov = std::stof(nextStr("--cam-fov"));
            lo.camera.hasCamFov = true;
        } else if (a == "--env") {
            lo.lighting.envMapPath = nextStr("--env");
        } else if (a == "--env-intensity") {
            lo.lighting.envIntensity = std::stof(nextStr("--env-intensity"));
            lo.lighting.hasEnvIntensity = true;
        } else if (a == "--env-rot") {
            lo.lighting.envRotDeg = std::stof(nextStr("--env-rot"));
            lo.lighting.hasEnvRot = true;
        } else if (a == "--env-tint") {
            lo.lighting.envTint = ParseVec3Arg(nextStr("--env-tint"), "--env-tint");
            lo.lighting.hasEnvTint = true;
        } else if (a == "--env-rot3d") {
            lo.lighting.envRotEulerDeg = ParseVec3Arg(nextStr("--env-rot3d"), "--env-rot3d");
            lo.lighting.hasEnvRot3D = true;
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
        } else if (a == "--sky-intensity") {
            lo.lighting.skyIntensity = std::stof(nextStr("--sky-intensity"));
            lo.lighting.hasSkyIntensity = true;
        } else if (a == "--sun-dir") {
            lo.lighting.sunDir = ParseVec3Arg(nextStr("--sun-dir"), "--sun-dir");
            lo.lighting.hasSun = true;
            lo.lighting.hasSunDir = true;
        } else if (a == "--sun-intensity") {
            lo.lighting.sunIntensity = std::stof(nextStr("--sun-intensity"));
            lo.lighting.hasSun = true;
            lo.lighting.hasSunIntensity = true;
        } else if (a == "--sun-color") {
            lo.lighting.sunColor = ParseVec3Arg(nextStr("--sun-color"), "--sun-color");
            lo.lighting.hasSun = true;
            lo.lighting.hasSunColor = true;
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
            lo.lighting.hasGoboAspect = true;
        } else if (a == "--gobo-roll") {
            lo.lighting.goboRollDeg = std::stof(nextStr("--gobo-roll"));
        } else if (a == "--gobo-intensity") {
            lo.lighting.goboIntensity = std::stof(nextStr("--gobo-intensity"));
        } else if (a == "--gobo-color") {
            lo.lighting.goboColor = ParseVec3Arg(nextStr("--gobo-color"), "--gobo-color");
        } else if (a == "--width") {
            lo.width = static_cast<uint32_t>(std::stoul(nextStr("--width")));
            lo.widthSpecified = true;
        } else if (a == "--height") {
            lo.height = static_cast<uint32_t>(std::stoul(nextStr("--height")));
            lo.heightSpecified = true;
        } else if (a == "--max-tex-res") {
            lo.maxTexRes = static_cast<uint32_t>(std::stoul(nextStr("--max-tex-res")));
        } else if (a == "--lens-radius") {
            lo.camera.lensRadius = std::stof(nextStr("--lens-radius"));
            lo.camera.hasLensRadius = true;
        } else if (a == "--focal-distance") {
            lo.camera.focalDistance = std::stof(nextStr("--focal-distance"));
            lo.camera.hasFocalDistance = true;
        } else if (a == "--spp") {
            opt.spp = static_cast<uint32_t>(std::stoul(nextStr("--spp")));
        } else if (a == "--max-depth") {
            rs.maxDepth = std::stoi(nextStr("--max-depth"));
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
            std::string dn = nextStr("--denoiser");
            if (dn == "optix") {
                lo.denoiserPref = pbrt::DenoiserBackendPref::kOptiX;
            } else if (dn == "oidn") {
                lo.denoiserPref = pbrt::DenoiserBackendPref::kOIDN;
            } else {
                lo.denoiserPref = pbrt::DenoiserBackendPref::kAuto;
            }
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
        } else if (a == "--bloom") {
            rs.bloomStrength = std::stof(nextStr("--bloom"));
        } else if (a == "--bloom-threshold") {
            rs.bloomThreshold = std::stof(nextStr("--bloom-threshold"));
        } else if (a == "--aperture-blades") {
            lo.camera.apertureBlades = std::stoi(nextStr("--aperture-blades"));
        } else if (a == "--vignette") {
            lo.camera.vignetteStrength = std::stof(nextStr("--vignette"));
        } else if (a == "--lens-preset" || a == "--lens") {
            lo.camera.lensPresetId = pbrt::ParseLensPresetName(nextStr(a.c_str()));
        } else if (a == "--camera-type") {
            std::string ct = nextStr("--camera-type");
            lo.camera.hasCameraType = true;
            if (ct == "orthographic" || ct == "ortho") {
                lo.camera.cameraType = pbrt::CameraType::kOrthographic;
            } else if (ct == "environment" || ct == "env") {
                lo.camera.cameraType = pbrt::CameraType::kEnvironment;
            } else if (ct == "realistic") {
                lo.camera.cameraType = pbrt::CameraType::kRealistic;
            } else if (ct == "fisheye") {
                lo.camera.cameraType = pbrt::CameraType::kFisheye;
            } else if (ct == "ods" || ct == "spherical" || ct == "spherical-stereo") {
                lo.camera.cameraType = pbrt::CameraType::kSphericalStereo;
            } else {
                lo.camera.cameraType = pbrt::CameraType::kPerspective;
            }
        } else if (a == "--lens-file") {
            lo.camera.lensFile = nextStr("--lens-file");
        } else if (a == "--sensor-width") {
            lo.camera.sensorWidthMm = std::stof(nextStr("--sensor-width"));
            lo.camera.hasSensorWidthMm = true;
        } else if (a == "--aperture-diameter") {
            float diamMm = std::stof(nextStr("--aperture-diameter"));
            lo.camera.lensRadius = 0.5f * std::max(0.0f, diamMm) * 0.001f;
            lo.camera.hasLensRadius = true;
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
            lo.camera.hasFisheyeFov = true;
        } else if (a == "--ipd") {
            lo.camera.interocularDist = std::stof(nextStr("--ipd"));
            lo.camera.hasIpd = true;
        } else if (a == "--adaptive") {
            rs.adaptiveThreshold = std::stof(nextStr("--adaptive"));
        } else if (a == "--adaptive-min-spp") {
            rs.adaptiveMinSpp =
                static_cast<uint32_t>(std::max(2, std::stoi(nextStr("--adaptive-min-spp"))));
        } else if (a == "--sampler") {
            std::string smp = nextStr("--sampler");
            if (smp == "sobol" || smp == "owen-sobol") {
                rs.samplerType = pbrt::SamplerType::kOwenSobol;
            } else if (smp == "independent" || smp == "indep") {
                rs.samplerType = pbrt::SamplerType::kIndependent;
            } else {
                rs.samplerType = pbrt::SamplerType::kZSobol;
            }
        } else if (a == "--sort-rays") {
            rs.sortRays = (std::stoi(nextStr("--sort-rays")) != 0);
        } else if (a == "--backend") {
            lo.backend = pbrt::ParseBackendName(nextStr("--backend"));
        } else if (a == "--bvh-builder") {
            std::string bb = nextStr("--bvh-builder");
            std::transform(bb.begin(), bb.end(), bb.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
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
            lo.lighting.hasSunElevation = true;
            lo.lighting.physicalSky = true;
        } else if (a == "--sun-azimuth") {
            lo.lighting.sunAzimuthDeg = std::stof(nextStr("--sun-azimuth"));
            lo.lighting.hasSunAzimuth = true;
            lo.lighting.physicalSky = true;
        } else if (a == "--sky-turbidity") {
            lo.lighting.skyTurbidity = std::stof(nextStr("--sky-turbidity"));
            lo.lighting.hasSkyTurbidity = true;
            lo.lighting.physicalSky = true;
        } else if (a == "--sky-ground-albedo") {
            lo.lighting.skyGroundAlbedo =
                ParseVec3Arg(nextStr("--sky-ground-albedo"), "--sky-ground-albedo");
            lo.lighting.hasSkyGroundAlbedo = true;
            lo.lighting.physicalSky = true;
        } else if (a == "--sky-ozone") {
            lo.lighting.skyOzone = std::stof(nextStr("--sky-ozone"));
            lo.lighting.hasSkyOzone = true;
            lo.lighting.physicalSky = true;
        } else if (a == "--sky-aerosol") {
            lo.lighting.skyAerosol = std::stof(nextStr("--sky-aerosol"));
            lo.lighting.hasSkyAerosol = true;
            lo.lighting.physicalSky = true;
        } else if (a == "--sky-altitude") {
            lo.lighting.skyAltitude = std::stof(nextStr("--sky-altitude"));
            lo.lighting.hasSkyAltitude = true;
            lo.lighting.physicalSky = true;
        } else if (a == "--sky-sun-radius") {
            lo.lighting.skySunRadius = std::stof(nextStr("--sky-sun-radius"));
            lo.lighting.hasSkySunRadius = true;
            lo.lighting.physicalSky = true;
        } else if (a == "--sky-sun-intensity") {
            lo.lighting.skySunIntensity = std::stof(nextStr("--sky-sun-intensity"));
            lo.lighting.hasSkySunIntensity = true;
            lo.lighting.physicalSky = true;
        } else if (a == "--sky-aerial-perspective") {
            lo.lighting.skyAerial = (std::stoi(nextStr("--sky-aerial-perspective")) != 0);
            lo.lighting.hasSkyAerial = true;
            lo.lighting.physicalSky = true;
        } else if (a == "--sky-aerial-scale") {
            lo.lighting.skyAerialScale = std::stof(nextStr("--sky-aerial-scale"));
            lo.lighting.hasSkyAerialScale = true;
            lo.lighting.physicalSky = true;
        } else if (a == "--filter") {
            std::string flt = nextStr("--filter");
            if (flt == "box") {
                rs.pixelFilter = pbrt::PixelFilterType::kBox;
            } else if (flt == "mitchell") {
                rs.pixelFilter = pbrt::PixelFilterType::kMitchell;
            } else if (flt == "bh" || flt == "blackman-harris") {
                rs.pixelFilter = pbrt::PixelFilterType::kBlackmanHarris;
            } else {
                rs.pixelFilter = pbrt::PixelFilterType::kGaussian;
            }
            if (!opt.filterRadiusSpecified) {
                rs.filterRadius = pbrt::DefaultFilterRadius(rs.pixelFilter);
            }
        } else if (a == "--filter-radius") {
            rs.filterRadius = std::max(0.1f, std::stof(nextStr("--filter-radius")));
            opt.filterRadiusSpecified = true;
        } else if (a == "--filter-sigma") {
            rs.filterSigma = std::max(0.05f, std::stof(nextStr("--filter-sigma")));
        } else if (a == "--filter-b") {
            rs.filterB = std::stof(nextStr("--filter-b"));
        } else if (a == "--filter-c") {
            rs.filterC = std::stof(nextStr("--filter-c"));
        } else if (a == "--clamp-indirect") {
            rs.indirectClamp = std::stof(nextStr("--clamp-indirect"));
        } else if (a == "--tonemap") {
            std::string tm = nextStr("--tonemap");
            if (tm == "reinhard") {
                rs.tonemap = pbrt::TonemapMode::kReinhard;
            } else if (tm == "linear") {
                rs.tonemap = pbrt::TonemapMode::kLinearClamp;
            } else if (tm == "agx") {
                rs.tonemap = pbrt::TonemapMode::kAgX;
            } else if (tm == "pbr-neutral" || tm == "neutral") {
                rs.tonemap = pbrt::TonemapMode::kPBRNeutral;
            } else {
                rs.tonemap = pbrt::TonemapMode::kACES;
            }
        } else if (a == "--exr-multilayer") {
            opt.exrMultilayer = true;
        } else if (a == "--fog-density") {
            lo.lighting.fogDensity = std::stof(nextStr("--fog-density"));
        } else if (a == "--fog-g") {
            lo.lighting.fogG = std::stof(nextStr("--fog-g"));
        } else if (a == "--fog-phase") {
            lo.lighting.fogPhase = nextStr("--fog-phase");
        } else if (a == "--volume") {
            lo.lighting.volumePath = nextStr("--volume");
        } else if (a == "--volume-density") {
            lo.lighting.volumeDensityScale = std::stof(nextStr("--volume-density"));
        } else if (a == "--volume-g") {
            lo.lighting.volumeG = std::stof(nextStr("--volume-g"));
        } else if (a == "--volume-phase") {
            lo.lighting.volumePhase = nextStr("--volume-phase");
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
            lo.geometryOverrides.skinningMode = nextStr("--skinning-mode");
        } else if (a == "--shutter-time") {
            lo.camera.shutterTime = std::stof(nextStr("--shutter-time"));
        } else if (a == "--shutter-open") {
            lo.camera.shutterOpen = std::stof(nextStr("--shutter-open"));
            lo.camera.hasShutterOpen = true;
        } else if (a == "--shutter-close") {
            lo.camera.shutterClose = std::stof(nextStr("--shutter-close"));
            lo.camera.hasShutterClose = true;
        } else if (a == "--motion-steps") {
            lo.camera.motionSteps =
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
    const pbrt::LaunchOptions& lo = opt.launch;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    pbrt::SceneSessionLoadParams loadParams;
    loadParams.builtinScene = lo.initialScene;
    loadParams.sceneFiles = lo.sceneFiles;
    loadParams.lighting = lo.lighting;
    loadParams.camera = lo.camera;
    loadParams.geometry = lo.geometryOverrides;
    loadParams.animTime = lo.animTime;
    loadParams.width = lo.width;
    loadParams.height = lo.height;
    loadParams.widthSpecified = lo.widthSpecified;
    loadParams.heightSpecified = lo.heightSpecified;
    loadParams.bvhCachePath = lo.bvhCachePath;
    loadParams.fallbackToBuiltinOnError = false;

    pbrt::PreparedSceneSession prepared;
    if (!pbrt::LoadAndPrepareScene(loadParams, &prepared)) {
        return 1;
    }

    pbrt::SceneData& sceneData = prepared.scene;
    pbrt::CameraParams& cam = prepared.camera;
    const uint32_t renderWidth = prepared.renderWidth;
    const uint32_t renderHeight = prepared.renderHeight;

    pbrt::SceneResource sceneRes;
    sceneRes.Build(sceneData, lo.maxTexRes, prepared.resolvedBvhCachePath, lo.backend,
                   prepared.useGpuLbvh);
    pbrt::BVHStats bStats = sceneRes.GetBVHStats();

    pbrt::WavefrontIntegrator integrator;
    integrator.Initialize(renderWidth, renderHeight);

    pbrt::RenderSettings settings = lo.render;
    settings.rrStartDepth = 3;
    settings.targetSpp = opt.spp;
    settings.aovMode = lo.enableDenoise ? pbrt::AOVViewMode::kDenoised : pbrt::AOVViewMode::kBeauty;

    pbrt::SampleStats st = integrator.RenderSamples(sceneRes, cam, settings, opt.spp);
    uint64_t totalRays = st.raysTraced;
    double totalGpuMs = st.gpuTimeMs;
    integrator.ResolveAOVs();

    bool hasDenoised = false;
    float denoiseMs = 0.0f;
    std::string denoiseBackend = "disabled";
    if (lo.enableDenoise) {
        pbrt::OidnDenoiser denoiser(lo.denoiserPref);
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
    if (settings.adaptiveThreshold > 0.0f && st.totalPixels > 0u) {
        double convPct =
            100.0 * static_cast<double>(st.convergedPixels) / static_cast<double>(st.totalPixels);
        std::printf("[Adaptive] threshold=%.4f minSpp=%u | completed=%u/%u passes | "
                    "converged=%.1f%% (%u/%u)%s\n",
                    settings.adaptiveThreshold, settings.adaptiveMinSpp, st.completedSamples,
                    opt.spp, convPct, st.convergedPixels, st.totalPixels,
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
    CliOptions opt = ParseArgs(argc, argv);
    if (opt.headless || opt.benchmark) {
        return RunHeadless(opt);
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
