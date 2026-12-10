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
    int apertureBlades = 0;
    float vignetteStrength = 0.0f;
    uint32_t lensPresetId = 0u;
    float adaptiveThreshold = 0.0f;
    uint32_t adaptiveMinSpp = 8u;
    pbrt::SamplerType samplerType = pbrt::SamplerType::kZSobol;
    pbrt::DenoiserBackendPref denoiserPref = pbrt::DenoiserBackendPref::kAuto;
    bool sortRays = true;
    pbrt::RayTraceBackend backend = pbrt::RayTraceBackend::kAuto;
    std::string bvhCachePath;
    pbrt::BuiltinSceneId scene = pbrt::BuiltinSceneId::kCornell;
    std::vector<std::string> sceneFiles;
    std::string envFile;
    float envIntensity = 1.0f;
    float envRotDeg = 0.0f;
    uint32_t width = 1280;
    uint32_t height = 720;
    bool widthSpecified = false;
    bool heightSpecified = false;
    uint32_t maxTexRes = 0;
    int cameraIdx = -1;
    bool hasCamPos = false;
    pbrt::Vec3f camPos{0.0f};
    bool hasCamLookAt = false;
    pbrt::Vec3f camLookAt{0.0f};
    bool hasCamUp = false;
    pbrt::Vec3f camUp{0.0f, 1.0f, 0.0f};
    bool hasCamFov = false;
    float camFov = 42.0f;
    float exposure = 0.0f;
    bool hasSkyIntensity = false;
    float skyIntensity = 1.0f;
    bool hasEnvIntensity = false;
    bool hasSun = false;
    pbrt::Vec3f sunDir{0.25f, 0.95f, 0.20f};
    pbrt::Vec3f sunColor{1.0f, 0.94f, 0.84f};
    float sunIntensity = 12.0f;
    float lensRadius = 0.0f;
    float focalDistance = 1e6f;
    bool hasLensRadius = false;
    bool hasFocalDistance = false;
    uint32_t spp = 64;
    int maxDepth = 8;
    int sssMaxSteps = 128;
    bool physicalSky = false;
    float sunElevationDeg = 25.0f;
    float sunAzimuthDeg = 45.0f;
    float skyTurbidity = 2.0f;
    pbrt::PixelFilterType pixelFilter = pbrt::PixelFilterType::kGaussian;
    float filterRadius = 1.5f;
    bool filterRadiusSpecified = false;
    float filterSigma = 0.5f;
    float filterB = 1.0f / 3.0f;
    float filterC = 1.0f / 3.0f;
    float indirectClamp = 0.0f;
    pbrt::TonemapMode tonemap = pbrt::TonemapMode::kACES;
    bool exrMultilayer = false;
    float fogDensity = 0.0f;
    float fogG = 0.3f;
    float animTime = 0.0f;
    float shutterTime = 0.0f;
    std::string outputPng = "render.png";
    std::string outputExr;
};

pbrt::Vec3f ParseVec3Arg(const std::string& val, const char* flag) {
    const char* cur = val.c_str();
    char* endPtr = nullptr;
    float comps[3]{};
    for (int i = 0; i < 3; ++i) {
        comps[i] = std::strtof(cur, &endPtr);
        if (endPtr == cur) {
            std::fprintf(stderr, "Invalid %s value '%s' (expected x,y,z)\n", flag, val.c_str());
            std::exit(EXIT_FAILURE);
        }
        if (i < 2) {
            if (*endPtr != ',') {
                std::fprintf(stderr, "Invalid %s value '%s' (expected x,y,z)\n", flag, val.c_str());
                std::exit(EXIT_FAILURE);
            }
            cur = endPtr + 1;
        }
    }
    if (*endPtr != '\0') {
        std::fprintf(stderr, "Invalid %s value '%s' (expected x,y,z)\n", flag, val.c_str());
        std::exit(EXIT_FAILURE);
    }
    return pbrt::Vec3f(comps[0], comps[1], comps[2]);
}

void ApplyLightingOverrides(const CliOptions& opt, pbrt::SceneData* sceneData) {
    if (opt.hasSkyIntensity) {
        sceneData->enableSky = true;
        sceneData->skyIntensity = opt.skyIntensity;
    } else if (opt.hasEnvIntensity && opt.envFile.empty() && sceneData->enableSky) {
        sceneData->skyIntensity = opt.envIntensity;
    }
    if (opt.physicalSky) {
        sceneData->usePhysicalSky = true;
        sceneData->physicalSky.sunElevationDeg = opt.sunElevationDeg;
        sceneData->physicalSky.sunAzimuthDeg = opt.sunAzimuthDeg;
        sceneData->physicalSky.turbidity = opt.skyTurbidity;
    }
    if (opt.hasSun && opt.sunIntensity > 0.0f) {
        pbrt::GpuPunctualLight sun{};
        sun.type = static_cast<uint32_t>(pbrt::PunctualLightType::kDirectional);
        float len2 = pbrt::LengthSquared(opt.sunDir);
        pbrt::Vec3f toSun =
            (len2 > 1e-12f) ? pbrt::Normalize(opt.sunDir) : pbrt::Vec3f(0.0f, 1.0f, 0.0f);
        sun.direction = -toSun;
        sun.colorIntensity = opt.sunColor * opt.sunIntensity;
        sceneData->punctualLights.push_back(sun);
    }
    if (opt.fogDensity > 0.0f) {
        pbrt::Vec3f sigmaS(opt.fogDensity * 0.9f);
        pbrt::Vec3f sigmaA(opt.fogDensity * 0.1f);
        sceneData->media.push_back(pbrt::MakeHomogeneousMedium(sigmaA, sigmaS, opt.fogG, 60.0f));
    }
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
        if (a == "--headless") {
            opt.headless = true;
        } else if (a == "--benchmark") {
            opt.benchmark = true;
        } else if (a == "--scene") {
            opt.scene = pbrt::ParseSceneName(nextStr("--scene"));
        } else if (a == "--file") {
            opt.sceneFiles.push_back(nextStr("--file"));
        } else if (a == "--camera") {
            opt.cameraIdx = std::stoi(nextStr("--camera"));
        } else if (a == "--cam-pos") {
            opt.camPos = ParseVec3Arg(nextStr("--cam-pos"), "--cam-pos");
            opt.hasCamPos = true;
        } else if (a == "--cam-lookat") {
            opt.camLookAt = ParseVec3Arg(nextStr("--cam-lookat"), "--cam-lookat");
            opt.hasCamLookAt = true;
        } else if (a == "--cam-up") {
            opt.camUp = ParseVec3Arg(nextStr("--cam-up"), "--cam-up");
            opt.hasCamUp = true;
        } else if (a == "--cam-fov") {
            opt.camFov = std::stof(nextStr("--cam-fov"));
            opt.hasCamFov = true;
        } else if (a == "--env") {
            opt.envFile = nextStr("--env");
        } else if (a == "--env-intensity") {
            opt.envIntensity = std::stof(nextStr("--env-intensity"));
            opt.hasEnvIntensity = true;
        } else if (a == "--env-rot") {
            opt.envRotDeg = std::stof(nextStr("--env-rot"));
        } else if (a == "--exposure") {
            opt.exposure = std::stof(nextStr("--exposure"));
        } else if (a == "--sky-intensity") {
            opt.skyIntensity = std::stof(nextStr("--sky-intensity"));
            opt.hasSkyIntensity = true;
        } else if (a == "--sun-dir") {
            opt.sunDir = ParseVec3Arg(nextStr("--sun-dir"), "--sun-dir");
            opt.hasSun = true;
        } else if (a == "--sun-intensity") {
            opt.sunIntensity = std::stof(nextStr("--sun-intensity"));
            opt.hasSun = true;
        } else if (a == "--sun-color") {
            opt.sunColor = ParseVec3Arg(nextStr("--sun-color"), "--sun-color");
            opt.hasSun = true;
        } else if (a == "--width") {
            opt.width = static_cast<uint32_t>(std::stoul(nextStr("--width")));
            opt.widthSpecified = true;
        } else if (a == "--height") {
            opt.height = static_cast<uint32_t>(std::stoul(nextStr("--height")));
            opt.heightSpecified = true;
        } else if (a == "--max-tex-res") {
            opt.maxTexRes = static_cast<uint32_t>(std::stoul(nextStr("--max-tex-res")));
        } else if (a == "--lens-radius") {
            opt.lensRadius = std::stof(nextStr("--lens-radius"));
            opt.hasLensRadius = true;
        } else if (a == "--focal-distance") {
            opt.focalDistance = std::stof(nextStr("--focal-distance"));
            opt.hasFocalDistance = true;
        } else if (a == "--spp") {
            opt.spp = static_cast<uint32_t>(std::stoul(nextStr("--spp")));
        } else if (a == "--max-depth") {
            opt.maxDepth = std::stoi(nextStr("--max-depth"));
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
            opt.apertureBlades = std::stoi(nextStr("--aperture-blades"));
        } else if (a == "--vignette") {
            opt.vignetteStrength = std::stof(nextStr("--vignette"));
        } else if (a == "--lens-preset") {
            opt.lensPresetId = pbrt::ParseLensPresetName(nextStr("--lens-preset"));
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
        } else if (a == "--bvh-cache") {
            opt.bvhCachePath = nextStr("--bvh-cache");
        } else if (a == "--physical-sky") {
            opt.physicalSky = true;
        } else if (a == "--sun-elevation") {
            opt.sunElevationDeg = std::stof(nextStr("--sun-elevation"));
            opt.physicalSky = true;
        } else if (a == "--sun-azimuth") {
            opt.sunAzimuthDeg = std::stof(nextStr("--sun-azimuth"));
            opt.physicalSky = true;
        } else if (a == "--sky-turbidity") {
            opt.skyTurbidity = std::stof(nextStr("--sky-turbidity"));
            opt.physicalSky = true;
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
            opt.fogDensity = std::stof(nextStr("--fog-density"));
        } else if (a == "--fog-g") {
            opt.fogG = std::stof(nextStr("--fog-g"));
        } else if (a == "--anim-time") {
            opt.animTime = std::stof(nextStr("--anim-time"));
        } else if (a == "--shutter-time") {
            opt.shutterTime = std::stof(nextStr("--shutter-time"));
        } else if (a == "--output") {
            opt.outputPng = nextStr("--output");
        } else if (a == "--exr") {
            opt.outputExr = nextStr("--exr");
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

    if (!opt.envFile.empty()) {
        if (!pbrt::LoadEnvMapFromFile(opt.envFile, &sceneData.envMap)) {
            return 1;
        }
        sceneData.envMapPath = opt.envFile;
    }
    sceneData.envIntensity = opt.envIntensity;
    sceneData.envRotationDeg = opt.envRotDeg;
    ApplyLightingOverrides(opt, &sceneData);
    if (!sceneData.animation.Empty() && opt.shutterTime > 0.0f) {
        pbrt::EvaluateSceneAnimation(&sceneData, opt.animTime + opt.shutterTime);
        std::vector<pbrt::TriGeom> endGeom = sceneData.mesh.geom;
        std::vector<pbrt::Mat4f> endInst;
        endInst.reserve(sceneData.instances.size());
        for (const auto& inst : sceneData.instances)
            endInst.push_back(inst.objToWorld);

        pbrt::EvaluateSceneAnimation(&sceneData, opt.animTime);
        if (!endGeom.empty() && endGeom.size() == sceneData.mesh.geom.size()) {
            sceneData.triMotion.resize(sceneData.mesh.geom.size());
            for (size_t ti = 0; ti < sceneData.mesh.geom.size(); ++ti) {
                sceneData.triMotion[ti].dv0 = endGeom[ti].v0 - sceneData.mesh.geom[ti].v0;
                sceneData.triMotion[ti].dv1 = endGeom[ti].v1 - sceneData.mesh.geom[ti].v1;
                sceneData.triMotion[ti].dv2 = endGeom[ti].v2 - sceneData.mesh.geom[ti].v2;
            }
        }
        sceneData.instanceEndTransforms = std::move(endInst);
    } else if (!sceneData.animation.Empty() && opt.animTime > 0.0f) {
        pbrt::EvaluateSceneAnimation(&sceneData, opt.animTime);
    }

    uint32_t renderWidth = opt.width;
    uint32_t renderHeight = opt.height;
    if (!opt.widthSpecified && !opt.heightSpecified && sceneData.hasFilmResolution &&
        sceneData.filmWidth > 0u && sceneData.filmHeight > 0u) {
        renderWidth = sceneData.filmWidth;
        renderHeight = sceneData.filmHeight;
    }

    pbrt::CameraParams cam = sceneData.defaultCamera;
    if (opt.cameraIdx >= 0) {
        if (static_cast<size_t>(opt.cameraIdx) < sceneData.cameras.size()) {
            cam = sceneData.cameras[opt.cameraIdx].params;
        } else {
            std::fprintf(stderr, "Camera index %d out of range (%zu cameras available)\n",
                         opt.cameraIdx, sceneData.cameras.size());
            return 1;
        }
    }
    if (opt.hasCamPos) {
        cam.position = pbrt::Point3f(opt.camPos.x, opt.camPos.y, opt.camPos.z);
    }
    if (opt.hasCamLookAt) {
        cam.lookAt = pbrt::Point3f(opt.camLookAt.x, opt.camLookAt.y, opt.camLookAt.z);
    }
    if (opt.hasCamUp) {
        cam.up = opt.camUp;
    }
    if (opt.hasCamFov) {
        cam.vfovDeg = opt.camFov;
    }
    if (opt.hasLensRadius) {
        cam.lensRadius = opt.lensRadius;
    }
    if (opt.hasFocalDistance) {
        cam.focalDistance = opt.focalDistance;
    }
    if (opt.shutterTime > 0.0f) {
        cam.shutterOpen = 0.0f;
        cam.shutterClose = opt.shutterTime;
    }
    if (opt.apertureBlades > 0) {
        cam.apertureBlades = opt.apertureBlades;
    }
    if (opt.vignetteStrength > 0.0f) {
        cam.vignetteStrength = opt.vignetteStrength;
    }
    if (opt.lensPresetId > 0u) {
        cam.lensPresetId = opt.lensPresetId;
        cam.type = pbrt::CameraType::kRealistic;
    }

    std::string resolvedCachePath = opt.bvhCachePath;
    if (resolvedCachePath == "auto" && !opt.sceneFiles.empty()) {
        resolvedCachePath = opt.sceneFiles.front() + ".bvhcache";
    }

    pbrt::SceneResource sceneRes;
    sceneRes.Build(sceneData, opt.maxTexRes, resolvedCachePath, opt.backend);
    pbrt::BVHStats bStats = sceneRes.GetBVHStats();

    pbrt::WavefrontIntegrator integrator;
    integrator.Initialize(renderWidth, renderHeight);

    pbrt::RenderSettings settings;
    settings.maxDepth = opt.maxDepth;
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
                {"", hExr.data(), 3u},         {"albedo", hAlb.data(), 3u},
                {"normal", hNrm.data(), 3u},   {"position", hPos.data(), 3u},
                {"depth", hDep.data(), 1u},    {"direct", hDir.data(), 3u},
                {"indirect", hInd.data(), 3u}, {"roughness", hRgh.data(), 1u},
                {"metallic", hMet.data(), 1u}, {"objectId", hOid.data(), 1u},
                {"motion", hMot.data(), 2u},   {"samples", hSmp.data(), 1u},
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
    lo.envMapPath = opt.envFile;
    lo.envIntensity = opt.envIntensity;
    lo.envRotDeg = opt.envRotDeg;
    lo.width = opt.width;
    lo.height = opt.height;
    lo.maxTexRes = opt.maxTexRes;
    lo.cameraIdx = opt.cameraIdx;
    lo.hasCamPos = opt.hasCamPos;
    lo.camPos = opt.camPos;
    lo.hasCamLookAt = opt.hasCamLookAt;
    lo.camLookAt = opt.camLookAt;
    lo.hasCamUp = opt.hasCamUp;
    lo.camUp = opt.camUp;
    lo.hasCamFov = opt.hasCamFov;
    lo.camFov = opt.camFov;
    lo.exposure = opt.exposure;
    lo.maxDepth = opt.maxDepth;
    lo.enableDenoise = opt.hasDenoiseFlag ? opt.denoise : pbrt::OptixBackend::IsAvailable();
    lo.enableRestir = opt.hasRestirFlag ? opt.enableRestir : true;
    lo.adaptiveThreshold = opt.adaptiveThreshold;
    lo.adaptiveMinSpp = opt.adaptiveMinSpp;
    lo.samplerType = opt.samplerType;
    lo.denoiserPref = opt.denoiserPref;
    lo.hasLensRadius = opt.hasLensRadius;
    lo.lensRadius = opt.lensRadius;
    lo.hasFocalDistance = opt.hasFocalDistance;
    lo.focalDistance = opt.focalDistance;
    lo.hasSkyIntensity = opt.hasSkyIntensity;
    lo.skyIntensity = opt.skyIntensity;
    lo.hasEnvIntensity = opt.hasEnvIntensity;
    lo.hasSun = opt.hasSun;
    lo.sunDir = opt.sunDir;
    lo.sunColor = opt.sunColor;
    lo.sunIntensity = opt.sunIntensity;
    lo.sortRays = opt.sortRays;
    lo.backend = opt.backend;
    lo.bvhCachePath = (opt.bvhCachePath == "auto" && !opt.sceneFiles.empty())
                          ? (opt.sceneFiles.front() + ".bvhcache")
                          : opt.bvhCachePath;
    lo.physicalSky = opt.physicalSky;
    lo.sunElevationDeg = opt.sunElevationDeg;
    lo.sunAzimuthDeg = opt.sunAzimuthDeg;
    lo.skyTurbidity = opt.skyTurbidity;
    lo.pixelFilter = opt.pixelFilter;
    lo.filterRadius = opt.filterRadius;
    lo.filterSigma = opt.filterSigma;
    lo.filterB = opt.filterB;
    lo.filterC = opt.filterC;
    lo.indirectClamp = opt.indirectClamp;
    lo.tonemap = opt.tonemap;
    lo.animTime = opt.animTime;
    lo.shutterTime = opt.shutterTime;
    lo.fogDensity = opt.fogDensity;
    lo.fogG = opt.fogG;
    lo.enableRestirGI = opt.enableRestirGI;
    lo.enablePathGuiding = opt.enablePathGuiding;
    lo.enableSmsCaustics = opt.enableSmsCaustics;
    lo.enableSpectral = opt.enableSpectral;
    lo.bloomStrength = opt.bloomStrength;
    lo.bloomThreshold = opt.bloomThreshold;
    lo.apertureBlades = opt.apertureBlades;
    lo.vignetteStrength = opt.vignetteStrength;
    lo.lensPresetId = opt.lensPresetId;
    return pbrt::RunInteractivePreview(lo);
} catch (const std::exception& e) {
    std::fprintf(stderr, "Fatal error: %s\n", e.what());
    return 1;
} catch (...) {
    std::fprintf(stderr, "Fatal unknown error\n");
    return 1;
}
