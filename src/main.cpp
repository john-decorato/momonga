#include "camera/lens_presets.hpp"
#include "camera/lens_system.hpp"
#include "core/cuda_check.cuh"
#include "core/enum_descriptors.hpp"
#include "core/io_utils.hpp"
#include "denoise/denoiser.hpp"
#include "display/benchmark_harness.hpp"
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
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace {

struct CliOptions {
    pbrt::LaunchOptions launch;
    pbrt::BenchmarkConfig bench;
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

int ParseIntArg(const std::string& val, const char* flag) {
    const std::string trimmed = pbrt::TrimAscii(val);
    if (trimmed.empty()) {
        std::fprintf(stderr, "Invalid %s value '%s' (expected integer)\n", flag, val.c_str());
        std::exit(EXIT_FAILURE);
    }
    errno = 0;
    char* endPtr = nullptr;
    const long parsed = std::strtol(trimmed.c_str(), &endPtr, 10);
    if (endPtr == trimmed.c_str() || *endPtr != '\0' || errno == ERANGE ||
        parsed < static_cast<long>(std::numeric_limits<int>::min()) ||
        parsed > static_cast<long>(std::numeric_limits<int>::max())) {
        std::fprintf(stderr, "Invalid %s value '%s' (expected integer)\n", flag, val.c_str());
        std::exit(EXIT_FAILURE);
    }
    return static_cast<int>(parsed);
}

uint32_t ParseUintArg(const std::string& val, const char* flag) {
    const std::string trimmed = pbrt::TrimAscii(val);
    if (trimmed.empty() || trimmed[0] == '-') {
        std::fprintf(stderr, "Invalid %s value '%s' (expected unsigned integer)\n", flag,
                     val.c_str());
        std::exit(EXIT_FAILURE);
    }
    errno = 0;
    char* endPtr = nullptr;
    const unsigned long long parsed = std::strtoull(trimmed.c_str(), &endPtr, 10);
    if (endPtr == trimmed.c_str() || *endPtr != '\0' || errno == ERANGE ||
        parsed > static_cast<unsigned long long>(std::numeric_limits<uint32_t>::max())) {
        std::fprintf(stderr, "Invalid %s value '%s' (expected unsigned integer)\n", flag,
                     val.c_str());
        std::exit(EXIT_FAILURE);
    }
    return static_cast<uint32_t>(parsed);
}

float ParseFloatArg(const std::string& val, const char* flag) {
    const std::string trimmed = pbrt::TrimAscii(val);
    if (trimmed.empty()) {
        std::fprintf(stderr, "Invalid %s value '%s' (expected finite float)\n", flag, val.c_str());
        std::exit(EXIT_FAILURE);
    }
    errno = 0;
    char* endPtr = nullptr;
    const float parsed = std::strtof(trimmed.c_str(), &endPtr);
    if (endPtr == trimmed.c_str() || *endPtr != '\0' || !std::isfinite(parsed)) {
        std::fprintf(stderr, "Invalid %s value '%s' (expected finite float)\n", flag, val.c_str());
        std::exit(EXIT_FAILURE);
    }
    return parsed;
}

std::vector<float> ParseFloatListArg(const std::string& val, int expectedCount, const char* flag) {
    const char* cur = val.c_str();
    char* endPtr = nullptr;
    std::vector<float> vals(static_cast<size_t>(expectedCount), 0.0f);
    for (int i = 0; i < expectedCount; ++i) {
        vals[static_cast<size_t>(i)] = std::strtof(cur, &endPtr);
        if (endPtr == cur || !std::isfinite(vals[static_cast<size_t>(i)])) {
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

void PrintHelp(const char* exeName) {
    const std::string scenes = pbrt::FormatEnumCliChoices(pbrt::kBuiltinSceneDescriptors);
    const std::string subdivSchemes = pbrt::FormatEnumCliChoices(pbrt::kSubdivSchemeDescriptors);
    const std::string skinModes = pbrt::FormatEnumCliChoices(pbrt::kSkinningModeDescriptors);
    const std::string camTypes = pbrt::FormatEnumCliChoices(pbrt::kCameraTypeDescriptors);
    const std::string lensPresets = pbrt::FormatEnumCliChoices(pbrt::kLensPresetDescriptors);
    const std::string integrators = pbrt::FormatEnumCliChoices(pbrt::kIntegratorTypeDescriptors);
    const std::string samplers = pbrt::FormatEnumCliChoices(pbrt::kSamplerTypeDescriptors);
    const std::string filters = pbrt::FormatEnumCliChoices(pbrt::kPixelFilterTypeDescriptors);
    const std::string tonemaps = pbrt::FormatEnumCliChoices(pbrt::kTonemapModeDescriptors);
    const std::string aovs = pbrt::FormatEnumCliChoices(pbrt::kAovViewModeDescriptors);
    const std::string denoisers = pbrt::FormatEnumCliChoices(pbrt::kDenoiserBackendPrefDescriptors);
    const std::string phases = pbrt::FormatEnumCliChoices(pbrt::kPhaseFunctionTypeDescriptors);
    const std::string colorSpaces = pbrt::FormatEnumCliChoices(pbrt::kColorSpaceDescriptors);
    const std::string agxLooks = pbrt::FormatEnumCliChoices(pbrt::kAgXLookDescriptors);
    const std::string exrComps = pbrt::FormatEnumCliChoices(pbrt::kExrCompressionDescriptors);

    std::printf("Momonga - CUDA/OptiX Wavefront GPU Path Tracer\n"
                "Usage: %s [options]\n\n",
                (exeName != nullptr && exeName[0] != '\0') ? exeName : "momonga");

    std::printf(
        "Mode & Output:\n"
        "  -h, --help                     Show this help message and exit\n"
        "  --headless                     Render headlessly to image file(s) without opening UI\n"
        "  --benchmark                    Run multi-trial headless GPU benchmark\n"
        "  --bench-warmup <N>             Warmup passes before measured trials (default: 1)\n"
        "  --bench-trials <N>             Measured benchmark trials >= 1 (default: 3)\n"
        "  --bench-csv <path>             Write benchmark trials & summary to CSV\n"
        "  --bench-json <path>            Write benchmark trials & summary to JSON\n"
        "  --width <W>                    Film width in pixels\n"
        "  --height <H>                   Film height in pixels\n"
        "  --spp <N>                      Samples per pixel (headless/benchmark default: 64; "
        "interactive default: 0 = unlimited)\n"
        "  --max-time <sec>               Max render time limit in seconds (headless and "
        "interactive)\n"
        "  --output <path>                Primary output image (.png/.jpg/.hdr/.pfm/.exr, default: "
        "render.png)\n"
        "  --exr <path>                   Additional EXR output path\n"
        "  --exr-multilayer               Include AOV/LPE/Cryptomatte layers in EXR output\n"
        "  --exr-compression <mode>       EXR compression (%s)\n"
        "  --exr-half <0|1>               Write 16-bit half-float EXR channels\n"
        "  --exr-dwa-level <lvl>          DWAA lossy compression level (0-1000)\n"
        "  --png16 <0|1>                  Write 16-bit PNG output\n"
        "  --jpeg-quality <1-100>         JPEG quality factor (default: 92)\n\n",
        exrComps.c_str());

    std::printf(
        "Scene, Acceleration & Geometry:\n"
        "  --scene <name>                 Builtin scene (%s)\n"
        "  --file <path>                  Load external scene "
        "(.pbrt/.gltf/.glb/.obj/.ply/.stl/.fbx/"
        ".usd*)\n"
        "  --gltf-scene <idx>             Select glTF scene index\n"
        "  --gltf-variant <name>          Select glTF material variant\n"
        "  --ply-smooth-normals [0|1]     Recompute smooth vertex normals on PLY meshes\n"
        "  --point-radius <r>             Default sphere radius for point-cloud primitives\n"
        "  --backend <name>               Ray-tracing backend (auto, optix, cwbvh, cwbvh8)\n"
        "  --bvh-builder <name>           BVH builder (embree, lbvh)\n"
        "  --bvh-cache <path|auto>        BVH binary cache file path\n"
        "  --max-tex-res <px>             Clamp loaded texture resolution (0 = unlimited)\n"
        "  --subdiv-levels <N>            Subdivision surface levels\n"
        "  --subdiv-scheme <name>         Subdivision scheme (%s)\n"
        "  --adaptive-subdiv [0|1]        Enable screen-space adaptive subdivision\n"
        "  --adaptive-target-px <px>      Target edge length in pixels for adaptive subdiv\n"
        "  --displacement-map <path>      Displacement texture path\n"
        "  --displacement-scale <s>       Displacement scale\n"
        "  --displacement-midlevel <m>    Displacement zero-offset midlevel\n"
        "  --displacement-vector [0|1]    Treat displacement map as tangent-space vector map\n"
        "  --anim-time <sec>              Animation evaluation timestamp\n"
        "  --anim-clip <name>             Animation clip name\n"
        "  --skinning-mode <name>         Skinning mode (%s)\n\n",
        scenes.c_str(), subdivSchemes.c_str(), skinModes.c_str());

    std::printf(
        "Camera & Optics:\n"
        "  --camera <idx>                 Select scene camera index\n"
        "  --camera-type <type>           Camera projection (%s)\n"
        "  --cam-pos <x,y,z>              Override camera position\n"
        "  --cam-lookat <x,y,z>           Override camera look-at target\n"
        "  --cam-up <x,y,z>               Override camera up vector\n"
        "  --cam-fov <deg>                Override vertical field of view in degrees\n"
        "  --focal-length <mm>            Set focal length in mm (computes vFOV unless --cam-fov)\n"
        "  --sensor-width <mm>            Sensor width in mm (default: 36)\n"
        "  --lens-radius <r>              Thin-lens aperture radius\n"
        "  --aperture-diameter <mm>       Aperture diameter in mm (sets lens radius)\n"
        "  --focal-distance <d>           Focus distance\n"
        "  --aperture-blades <N>          Polygonal diaphragm blade count (0 = circle)\n"
        "  --aperture-rotation <deg>      Polygonal diaphragm rotation in degrees\n"
        "  --aperture-map <path>          Custom bokeh aperture mask image\n"
        "  --vignette <v>                 Optical cos^4 vignetting strength\n"
        "  --cats-eye <c>                 Cat's-eye optical vignetting strength\n"
        "  --lens-preset <name>, --lens   Realistic lens preset (%s)\n"
        "  --lens-file <path>             PBRT/Zemax lens file for realistic camera\n"
        "  --shift <x,y>                  Lens shift offset\n"
        "  --tilt <xDeg,yDeg>             Scheimpflug lens tilt in degrees\n"
        "  --radial-distortion <k1,k2>    Brown-Conrady radial distortion coefficients\n"
        "  --fisheye-fov <deg>            Fisheye field of view in degrees\n"
        "  --ipd <m>                      Spherical stereo interocular distance in meters\n"
        "  --shutter-time <t>             Shutter duration [0, t]\n"
        "  --shutter-open <t>             Shutter open timestamp\n"
        "  --shutter-close <t>            Shutter close timestamp\n"
        "  --motion-steps <N>             Camera motion keyframe count >= 2\n\n",
        camTypes.c_str(), lensPresets.c_str());

    std::printf(
        "Integrator, Sampling & Guiding:\n"
        "  --integrator <type>            Integrator (%s)\n"
        "  --max-depth <N>                Maximum path bounce depth (default: 8)\n"
        "  --max-diffuse-depth <N>        Diffuse bounce limit (-1 = unlimited)\n"
        "  --max-glossy-depth <N>         Glossy bounce limit (-1 = unlimited)\n"
        "  --max-transmission-depth <N>   Transmission bounce limit (-1 = unlimited)\n"
        "  --max-sss-depth <N>            Subsurface bounce limit (-1 = unlimited)\n"
        "  --rr-start-depth <N>           Russian roulette start bounce depth >= 1 (default: 3)\n"
        "  --regularize <0|1>             Enable path regularization\n"
        "  --clamp-indirect <v>           Indirect radiance clamp (0 = disabled)\n"
        "  --crop <x0,x1,y0,y1>           Normalized crop window (0 <= x0 < x1 <= 1)\n"
        "  --sampler <type>               Pixel sampler (%s)\n"
        "  --sort-rays <0|1>              Sort wavefront rays by material/direction\n"
        "  --spectral <0|1>               Enable hero-wavelength spectral transport\n"
        "  --adaptive <thresh>            Adaptive sampling relative error threshold\n"
        "  --adaptive-min-spp <N>         Minimum samples before adaptive convergence check\n"
        "  --filter <type>                Pixel reconstruction filter (%s)\n"
        "  --filter-radius <r>            Pixel filter radius\n"
        "  --filter-sigma <s>             Gaussian filter sigma\n"
        "  --filter-b <b>                 Mitchell filter B parameter\n"
        "  --filter-c <c>                 Mitchell filter C parameter\n"
        "  --restir <0|1>                 Enable ReSTIR DI\n"
        "  --restir-gi <0|1>              Enable ReSTIR GI\n"
        "  --restir-candidates <N>        ReSTIR DI initial light candidates [1, 64]\n"
        "  --restir-spatial <N>           ReSTIR spatial neighbor count [0, 8] (alias: "
        "--restir-spatial-samples)\n"
        "  --restir-spatial-passes <N>    ReSTIR spatial reuse passes [1, 4]\n"
        "  --path-guiding <0|1>           Enable online vMF path guiding\n"
        "  --sms-caustics <0|1>           Enable specular manifold sampling caustics\n"
        "  --sppm-photons <N>             SPPM photons emitted per iteration\n"
        "  --sppm-radius <r>              SPPM initial gather radius\n"
        "  --sppm-alpha <a>               SPPM progressive radius reduction alpha\n\n",
        integrators.c_str(), samplers.c_str(), filters.c_str());

    std::printf("Lighting, Atmosphere & Overrides:\n"
                "  --env <path>                   Environment map (.exr/.hdr)\n"
                "  --env-intensity <v>            Environment intensity multiplier\n"
                "  --env-rot <deg>                Environment azimuth rotation in degrees\n"
                "  --env-tint <r,g,b>             Environment color tint\n"
                "  --env-rot3d <rx,ry,rz>         Environment 3D Euler rotation in degrees\n"
                "  --portal <12 floats>           Portal light quad (4 x xyz vertices)\n"
                "  --sky-intensity <v>            Uniform sky intensity\n"
                "  --sun-dir <x,y,z>              Directional sun vector\n"
                "  --sun-intensity <v>            Directional sun intensity\n"
                "  --sun-color <r,g,b>            Directional sun color\n"
                "  --physical-sky                 Enable Hillaire physical sky\n"
                "  --sun-elevation <deg>          Physical sky sun elevation in degrees\n"
                "  --sun-azimuth <deg>            Physical sky sun azimuth in degrees\n"
                "  --sky-turbidity <v>            Physical sky atmospheric turbidity\n"
                "  --sky-ground-albedo <r,g,b>    Physical sky ground albedo\n"
                "  --sky-ozone <v>                Physical sky ozone multiplier\n"
                "  --sky-aerosol <v>              Physical sky aerosol multiplier\n"
                "  --sky-altitude <m>             Physical sky observer altitude in meters\n"
                "  --sky-sun-radius <deg>         Physical sky sun angular radius\n"
                "  --sky-sun-intensity <v>        Physical sky sun disk intensity\n"
                "  --sky-aerial-perspective <0|1> Enable aerial perspective\n"
                "  --sky-aerial-scale <v>         Aerial perspective distance scale\n"
                "  --ies <path>                   Add IES photometric light profile\n"
                "  --ies-pos <x,y,z>              IES light position\n"
                "  --ies-dir <x,y,z>              IES light direction\n"
                "  --ies-intensity <v>            IES light intensity\n"
                "  --ies-color <r,g,b>            IES light color\n"
                "  --ies-tilt <deg>               IES profile tilt in degrees\n"
                "  --gobo <path>                  Add gobo projected spotlight texture\n"
                "  --gobo-pos <x,y,z>             Gobo spotlight position\n"
                "  --gobo-dir <x,y,z>             Gobo spotlight direction\n"
                "  --gobo-fov <deg>               Gobo cone FOV in degrees\n"
                "  --gobo-aspect <a>              Gobo aspect ratio\n"
                "  --gobo-roll <deg>              Gobo roll in degrees\n"
                "  --gobo-intensity <v>           Gobo intensity\n"
                "  --gobo-color <r,g,b>           Gobo color\n"
                "  --fog-density <v>              Global homogeneous fog density\n"
                "  --fog-g <g>                    Global fog phase anisotropy g\n"
                "  --fog-phase <phase>            Global fog phase function (%s)\n"
                "  --volume <path>                Heterogeneous volume (.vol/.vdb/.nvdb)\n"
                "  --volume-density <v>           Volume density multiplier\n"
                "  --volume-g <g>                 Volume phase anisotropy g\n"
                "  --volume-phase <phase>         Volume phase function (%s)\n"
                "  --volume-phase-g2 <g>          Dual-HG secondary lobe g2\n"
                "  --volume-phase-blend <b>       Dual-HG blend weight\n"
                "  --volume-phase-alpha <a>       HG-Draine alpha parameter\n"
                "  --volume-pos <x,y,z>           Volume world translation\n"
                "  --volume-scale <s|x,y,z>       Volume uniform or per-axis scale\n"
                "  --volume-rot <rx,ry,rz>        Volume Euler rotation in degrees\n"
                "  --volume-temp-scale <K>        Blackbody emission temperature scale\n"
                "  --volume-bb-intensity <v>      Blackbody emission intensity\n"
                "  --volume-max-depth <N>         Maximum volume scattering depth\n"
                "  --equiangular <0|1>            Enable equiangular volume sampling\n"
                "  --sss-max-steps <N>            Maximum random-walk SSS steps\n"
                "  --hide-env-camera <0|1>        Hide environment map from primary camera rays\n"
                "  --holdout-mat <id>             Mark material ID as holdout matte\n"
                "  --shadow-catcher-mat <id>      Mark material ID as shadow catcher\n\n",
                phases.c_str(), phases.c_str());

    std::printf("Denoise, AOVs & Post-Processing:\n"
                "  --denoise <0|1>                Enable AI denoiser\n"
                "  --denoiser <pref>              Denoiser backend (%s)\n"
                "  --aov <mode>                   Display/output AOV channel (%s)\n"
                "  --light-groups <0|1>           Enable per-light-group AOV outputs\n"
                "  --cryptomatte <0|1>            Enable Cryptomatte object/material IDs\n"
                "  --lpe <name=expr>              Add Light Path Expression AOV output\n"
                "  --transparent-bg <0|1>         Transparent background alpha\n"
                "  --tonemap <mode>               Display tonemapper (%s)\n"
                "  --exposure <ev>                Exposure compensation in EV\n"
                "  --bloom <strength>             Bloom strength\n"
                "  --bloom-threshold <v>          Bloom luminance threshold\n"
                "  --bloom-knee <v>               Bloom soft-knee [0, 1]\n"
                "  --bloom-radius <r>             Bloom radius [0.1, 8]\n"
                "  --bloom-scatter <s>            Bloom mip scatter [0, 1]\n"
                "  --bloom-bake-exr <0|1>         Bake bloom into exported EXR/HDR beauty\n"
                "  --color-space <cs>             Output color space (%s)\n"
                "  --agx-look <look>              AgX look (%s)\n"
                "  --wb-temp <K>                  White balance color temperature [2000, 15000]\n"
                "  --wb-tint <t>                  White balance green-magenta tint [-1, 1]\n"
                "  --contrast <v>                 Color grading contrast [0.05, 10]\n"
                "  --saturation <v>               Color grading saturation >= 0\n"
                "  --lift <r,g,b>                 Color grading lift\n"
                "  --gamma <r,g,b>                Color grading gamma\n"
                "  --gain <r,g,b>                 Color grading gain\n"
                "  --hue-shift <deg>              Color grading hue shift in degrees\n"
                "  --ocio-config <path>           OpenColorIO config file path\n"
                "  --ocio-input <cs>              OpenColorIO input color space\n"
                "  --ocio-display <disp>          OpenColorIO display\n"
                "  --ocio-view <view>             OpenColorIO view\n"
                "  --ocio-look <look>             OpenColorIO look\n"
                "  --lut <path>                   3D .cube LUT file path\n"
                "  --lut-intensity <v>            3D LUT blend intensity [0, 1]\n",
                denoisers.c_str(), aovs.c_str(), tonemaps.c_str(), colorSpaces.c_str(),
                agxLooks.c_str());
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
        if (a == "--help" || a == "-h") {
            PrintHelp(argc > 0 ? argv[0] : "momonga");
            std::exit(EXIT_SUCCESS);
        }
        if (a == "--subdiv-levels") {
            lo.geometryOverrides.subdivLevels = static_cast<uint32_t>(
                std::max(0, ParseIntArg(nextStr("--subdiv-levels"), "--subdiv-levels")));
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
                lo.geometryOverrides.adaptiveSubdiv = (std::string(argv[++i]) == "1");
            } else {
                lo.geometryOverrides.adaptiveSubdiv = true;
            }
            continue;
        }
        if (a == "--adaptive-target-px") {
            lo.geometryOverrides.adaptiveTargetPx = std::max(
                0.25f, ParseFloatArg(nextStr("--adaptive-target-px"), "--adaptive-target-px"));
            continue;
        }
        if (a == "--displacement-map") {
            lo.geometryOverrides.displacementMap = nextStr("--displacement-map");
            continue;
        }
        if (a == "--displacement-scale") {
            lo.geometryOverrides.displacementScale =
                ParseFloatArg(nextStr("--displacement-scale"), "--displacement-scale");
            continue;
        }
        if (a == "--displacement-midlevel") {
            lo.geometryOverrides.displacementMidlevel =
                ParseFloatArg(nextStr("--displacement-midlevel"), "--displacement-midlevel");
            continue;
        }
        if (a == "--displacement-vector") {
            if (i + 1 < argc &&
                (std::string(argv[i + 1]) == "0" || std::string(argv[i + 1]) == "1")) {
                lo.geometryOverrides.displacementVector = (std::string(argv[++i]) == "1");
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
        if (a == "--bench-warmup") {
            opt.bench.warmupTrials = ParseUintArg(nextStr("--bench-warmup"), "--bench-warmup");
            continue;
        }
        if (a == "--bench-trials") {
            const uint32_t trials = ParseUintArg(nextStr("--bench-trials"), "--bench-trials");
            if (trials == 0u) {
                std::fprintf(stderr, "Invalid --bench-trials 0 (must be >= 1)\n");
                std::exit(EXIT_FAILURE);
            }
            opt.bench.measureTrials = trials;
            continue;
        }
        if (a == "--bench-csv") {
            opt.bench.csvPath = nextStr("--bench-csv");
            continue;
        }
        if (a == "--bench-json") {
            opt.bench.jsonPath = nextStr("--bench-json");
            continue;
        }
        if (a == "--light-groups") {
            rs.enableLightGroups = (ParseIntArg(nextStr("--light-groups"), "--light-groups") != 0);
            continue;
        }
        if (a == "--cryptomatte") {
            rs.enableCryptomatte = (ParseIntArg(nextStr("--cryptomatte"), "--cryptomatte") != 0);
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
            lo.loader.gltfSceneIndex = ParseIntArg(nextStr("--gltf-scene"), "--gltf-scene");
            continue;
        }
        if (a == "--gltf-variant") {
            lo.loader.gltfVariant = nextStr("--gltf-variant");
            continue;
        }
        if (a == "--ply-smooth-normals") {
            if (i + 1 < argc &&
                (std::string(argv[i + 1]) == "0" || std::string(argv[i + 1]) == "1")) {
                lo.loader.plySmoothNormals = (std::string(argv[++i]) == "1");
            } else {
                lo.loader.plySmoothNormals = true;
            }
            continue;
        }
        if (a == "--point-radius") {
            lo.loader.pointRadius =
                std::max(1e-5f, ParseFloatArg(nextStr("--point-radius"), "--point-radius"));
            continue;
        }
        if (a == "--camera") {
            lo.camera.cameraIdx = ParseIntArg(nextStr("--camera"), "--camera");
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
            lo.camera.camFov = ParseFloatArg(nextStr("--cam-fov"), "--cam-fov");
            continue;
        }
        if (a == "--integrator") {
            rs.integrator = ParseCliEnumStrict(pbrt::kIntegratorTypeDescriptors, "--integrator",
                                               nextStr("--integrator"));
            explicitFlags.integrator = true;
            continue;
        }
        if (a == "--sppm-photons") {
            rs.sppmPhotonsPerIter = static_cast<uint32_t>(
                std::max(0, ParseIntArg(nextStr("--sppm-photons"), "--sppm-photons")));
            continue;
        }
        if (a == "--sppm-radius") {
            rs.sppmInitialRadius =
                std::max(0.0f, ParseFloatArg(nextStr("--sppm-radius"), "--sppm-radius"));
            continue;
        }
        if (a == "--sppm-alpha") {
            rs.sppmAlpha =
                std::clamp(ParseFloatArg(nextStr("--sppm-alpha"), "--sppm-alpha"), 0.01f, 1.0f);
            continue;
        }
        if (a == "--bloom") {
            rs.bloomStrength = ParseFloatArg(nextStr("--bloom"), "--bloom");
            continue;
        }
        if (a == "--bloom-threshold") {
            rs.bloomThreshold = ParseFloatArg(nextStr("--bloom-threshold"), "--bloom-threshold");
            continue;
        }
        if (a == "--bloom-knee") {
            rs.bloomKnee =
                std::clamp(ParseFloatArg(nextStr("--bloom-knee"), "--bloom-knee"), 0.0f, 1.0f);
            continue;
        }
        if (a == "--bloom-radius") {
            rs.bloomRadius =
                std::clamp(ParseFloatArg(nextStr("--bloom-radius"), "--bloom-radius"), 0.1f, 8.0f);
            continue;
        }
        if (a == "--bloom-scatter") {
            rs.bloomScatter = std::clamp(
                ParseFloatArg(nextStr("--bloom-scatter"), "--bloom-scatter"), 0.0f, 1.0f);
            continue;
        }
        if (a == "--bloom-bake-exr") {
            rs.bloomBakeExr = (ParseIntArg(nextStr("--bloom-bake-exr"), "--bloom-bake-exr") != 0);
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
                std::clamp(ParseFloatArg(nextStr("--wb-temp"), "--wb-temp"), 2000.0f, 15000.0f);
            continue;
        }
        if (a == "--wb-tint") {
            rs.colorMgmt.whiteBalanceTint =
                std::clamp(ParseFloatArg(nextStr("--wb-tint"), "--wb-tint"), -1.0f, 1.0f);
            continue;
        }
        if (a == "--contrast") {
            rs.colorMgmt.contrast =
                std::clamp(ParseFloatArg(nextStr("--contrast"), "--contrast"), 0.05f, 10.0f);
            continue;
        }
        if (a == "--saturation") {
            rs.colorMgmt.saturation =
                std::max(0.0f, ParseFloatArg(nextStr("--saturation"), "--saturation"));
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
            rs.colorMgmt.hueShiftDeg = ParseFloatArg(nextStr("--hue-shift"), "--hue-shift");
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
            rs.colorMgmt.lutIntensity = std::clamp(
                ParseFloatArg(nextStr("--lut-intensity"), "--lut-intensity"), 0.0f, 1.0f);
            continue;
        }
        if (a == "--transparent-bg") {
            rs.transparentBackground =
                (ParseIntArg(nextStr("--transparent-bg"), "--transparent-bg") != 0);
            continue;
        }
        if (a == "--exr-compression") {
            lo.exrOptions.compression =
                ParseCliEnumStrict(pbrt::kExrCompressionDescriptors, "--exr-compression",
                                   nextStr("--exr-compression"));
            continue;
        }
        if (a == "--exr-half") {
            lo.exrOptions.pixelType = (ParseIntArg(nextStr("--exr-half"), "--exr-half") != 0)
                                          ? pbrt::ExrPixelType::kHalf
                                          : pbrt::ExrPixelType::kFloat;
            continue;
        }
        if (a == "--exr-dwa-level") {
            lo.exrOptions.dwaCompressionLevel = std::clamp(
                ParseFloatArg(nextStr("--exr-dwa-level"), "--exr-dwa-level"), 0.0f, 1000.0f);
            continue;
        }
        if (a == "--png16") {
            lo.png16 = (ParseIntArg(nextStr("--png16"), "--png16") != 0);
            continue;
        }
        if (a == "--jpeg-quality") {
            lo.jpegQuality =
                std::clamp(ParseIntArg(nextStr("--jpeg-quality"), "--jpeg-quality"), 1, 100);
            continue;
        }
        if (a == "--aov") {
            rs.aovMode =
                ParseCliEnumStrict(pbrt::kAovViewModeDescriptors, "--aov", nextStr("--aov"));
            lo.aovExplicit = true;
            continue;
        }
        if (a == "--env") {
            lo.lighting.envMapPath = nextStr("--env");
            continue;
        }
        if (a == "--env-intensity") {
            lo.lighting.envIntensity = ParseFloatArg(nextStr("--env-intensity"), "--env-intensity");
            continue;
        }
        if (a == "--env-rot") {
            lo.lighting.envRotDeg = ParseFloatArg(nextStr("--env-rot"), "--env-rot");
            continue;
        }
        if (a == "--env-tint") {
            lo.lighting.envTint = ParseVec3Arg(nextStr("--env-tint"), "--env-tint");
            continue;
        }
        if (a == "--env-rot3d") {
            lo.lighting.envRotEulerDeg = ParseVec3Arg(nextStr("--env-rot3d"), "--env-rot3d");
            continue;
        }
        if (a == "--portal") {
            std::vector<float> f = ParseFloatListArg(nextStr("--portal"), 12, "--portal");
            pbrt::GpuPortalLight portal = pbrt::MakePortalLight(
                pbrt::Point3f(f[0], f[1], f[2]), pbrt::Point3f(f[3], f[4], f[5]),
                pbrt::Point3f(f[6], f[7], f[8]), pbrt::Point3f(f[9], f[10], f[11]));
            if (portal.area > 1e-8f) {
                lo.lighting.portals.push_back(portal);
            }
            continue;
        }
        if (a == "--exposure") {
            rs.exposure = ParseFloatArg(nextStr("--exposure"), "--exposure");
            explicitFlags.exposure = true;
            continue;
        }
        if (a == "--sky-intensity") {
            lo.lighting.skyIntensity = ParseFloatArg(nextStr("--sky-intensity"), "--sky-intensity");
            continue;
        }
        if (a == "--sun-dir") {
            lo.lighting.sunDir = ParseVec3Arg(nextStr("--sun-dir"), "--sun-dir");
            continue;
        }
        if (a == "--sun-intensity") {
            lo.lighting.sunIntensity = ParseFloatArg(nextStr("--sun-intensity"), "--sun-intensity");
            continue;
        }
        if (a == "--sun-color") {
            lo.lighting.sunColor = ParseVec3Arg(nextStr("--sun-color"), "--sun-color");
            continue;
        }
        if (a == "--ies") {
            lo.lighting.iesFile = nextStr("--ies");
            continue;
        }
        if (a == "--ies-pos") {
            lo.lighting.iesPos = ParseVec3Arg(nextStr("--ies-pos"), "--ies-pos");
            continue;
        }
        if (a == "--ies-dir") {
            lo.lighting.iesDir = ParseVec3Arg(nextStr("--ies-dir"), "--ies-dir");
            continue;
        }
        if (a == "--ies-intensity") {
            lo.lighting.iesIntensity = ParseFloatArg(nextStr("--ies-intensity"), "--ies-intensity");
            continue;
        }
        if (a == "--ies-color") {
            lo.lighting.iesColor = ParseVec3Arg(nextStr("--ies-color"), "--ies-color");
            continue;
        }
        if (a == "--ies-tilt") {
            lo.lighting.iesTiltDeg = ParseFloatArg(nextStr("--ies-tilt"), "--ies-tilt");
            continue;
        }
        if (a == "--gobo") {
            lo.lighting.goboFile = nextStr("--gobo");
            continue;
        }
        if (a == "--gobo-pos") {
            lo.lighting.goboPos = ParseVec3Arg(nextStr("--gobo-pos"), "--gobo-pos");
            continue;
        }
        if (a == "--gobo-dir") {
            lo.lighting.goboDir = ParseVec3Arg(nextStr("--gobo-dir"), "--gobo-dir");
            continue;
        }
        if (a == "--gobo-fov") {
            lo.lighting.goboFovDeg = ParseFloatArg(nextStr("--gobo-fov"), "--gobo-fov");
            continue;
        }
        if (a == "--gobo-aspect") {
            lo.lighting.goboAspect = ParseFloatArg(nextStr("--gobo-aspect"), "--gobo-aspect");
            continue;
        }
        if (a == "--gobo-roll") {
            lo.lighting.goboRollDeg = ParseFloatArg(nextStr("--gobo-roll"), "--gobo-roll");
            continue;
        }
        if (a == "--gobo-intensity") {
            lo.lighting.goboIntensity =
                ParseFloatArg(nextStr("--gobo-intensity"), "--gobo-intensity");
            continue;
        }
        if (a == "--gobo-color") {
            lo.lighting.goboColor = ParseVec3Arg(nextStr("--gobo-color"), "--gobo-color");
            continue;
        }
        if (a == "--width") {
            lo.width = ParseUintArg(nextStr("--width"), "--width");
            continue;
        }
        if (a == "--height") {
            lo.height = ParseUintArg(nextStr("--height"), "--height");
            continue;
        }
        if (a == "--max-tex-res") {
            lo.maxTexRes = ParseUintArg(nextStr("--max-tex-res"), "--max-tex-res");
            continue;
        }
        if (a == "--lens-radius") {
            lo.camera.lensRadius = ParseFloatArg(nextStr("--lens-radius"), "--lens-radius");
            continue;
        }
        if (a == "--focal-distance") {
            lo.camera.focalDistance =
                ParseFloatArg(nextStr("--focal-distance"), "--focal-distance");
            continue;
        }
        if (a == "--focal-length") {
            const float focalMm = ParseFloatArg(nextStr("--focal-length"), "--focal-length");
            if (focalMm < 1.0f) {
                std::fprintf(stderr, "Invalid --focal-length %.3f (must be >= 1.0 mm)\n", focalMm);
                std::exit(EXIT_FAILURE);
            }
            lo.camera.focalLengthMm = focalMm;
            continue;
        }
        if (a == "--spp") {
            opt.spp = ParseUintArg(nextStr("--spp"), "--spp");
            explicitFlags.spp = true;
            continue;
        }
        if (a == "--max-time") {
            const float maxTime = ParseFloatArg(nextStr("--max-time"), "--max-time");
            if (maxTime < 0.0f) {
                std::fprintf(stderr, "Invalid --max-time %.3f (must be >= 0)\n", maxTime);
                std::exit(EXIT_FAILURE);
            }
            rs.maxRenderTimeSec = maxTime;
            continue;
        }
        if (a == "--max-depth") {
            const int depth = ParseIntArg(nextStr("--max-depth"), "--max-depth");
            if (depth <= 0) {
                std::fprintf(stderr, "Invalid --max-depth %d (must be >= 1)\n", depth);
                std::exit(EXIT_FAILURE);
            }
            rs.maxDepth = depth;
            explicitFlags.maxDepth = true;
            continue;
        }
        if (a == "--max-diffuse-depth") {
            rs.maxDiffuseDepth =
                std::max(-1, ParseIntArg(nextStr("--max-diffuse-depth"), "--max-diffuse-depth"));
            continue;
        }
        if (a == "--max-glossy-depth") {
            rs.maxGlossyDepth =
                std::max(-1, ParseIntArg(nextStr("--max-glossy-depth"), "--max-glossy-depth"));
            continue;
        }
        if (a == "--max-transmission-depth") {
            rs.maxTransmissionDepth = std::max(
                -1, ParseIntArg(nextStr("--max-transmission-depth"), "--max-transmission-depth"));
            continue;
        }
        if (a == "--max-sss-depth") {
            rs.maxSssDepth =
                std::max(-1, ParseIntArg(nextStr("--max-sss-depth"), "--max-sss-depth"));
            continue;
        }
        if (a == "--rr-start-depth") {
            const int rrDepth = ParseIntArg(nextStr("--rr-start-depth"), "--rr-start-depth");
            if (rrDepth <= 0) {
                std::fprintf(stderr, "Invalid --rr-start-depth %d (must be >= 1)\n", rrDepth);
                std::exit(EXIT_FAILURE);
            }
            rs.rrStartDepth = rrDepth;
            continue;
        }
        if (a == "--regularize") {
            rs.enablePathRegularization =
                (ParseIntArg(nextStr("--regularize"), "--regularize") != 0);
            explicitFlags.regularize = true;
            continue;
        }
        if (a == "--crop") {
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
            continue;
        }
        if (a == "--hide-env-camera") {
            lo.lighting.hideEnvCamera =
                (ParseIntArg(nextStr("--hide-env-camera"), "--hide-env-camera") != 0);
            continue;
        }
        if (a == "--holdout-mat") {
            int mid = ParseIntArg(nextStr("--holdout-mat"), "--holdout-mat");
            if (mid < 0) {
                std::fprintf(stderr, "Invalid --holdout-mat %d (must be >= 0)\n", mid);
                std::exit(EXIT_FAILURE);
            }
            lo.lighting.holdoutMaterials.push_back(static_cast<uint32_t>(mid));
            continue;
        }
        if (a == "--shadow-catcher-mat") {
            int mid = ParseIntArg(nextStr("--shadow-catcher-mat"), "--shadow-catcher-mat");
            if (mid < 0) {
                std::fprintf(stderr, "Invalid --shadow-catcher-mat %d (must be >= 0)\n", mid);
                std::exit(EXIT_FAILURE);
            }
            lo.lighting.shadowCatcherMaterials.push_back(static_cast<uint32_t>(mid));
            continue;
        }
        if (a == "--volume-max-depth") {
            rs.volumeMaxDepth =
                std::max(0, ParseIntArg(nextStr("--volume-max-depth"), "--volume-max-depth"));
            continue;
        }
        if (a == "--equiangular") {
            rs.enableEquiangular = (ParseIntArg(nextStr("--equiangular"), "--equiangular") != 0);
            continue;
        }
        if (a == "--sss-max-steps") {
            rs.sssMaxSteps =
                std::max(0, ParseIntArg(nextStr("--sss-max-steps"), "--sss-max-steps"));
            continue;
        }
        if (a == "--denoise") {
            lo.enableDenoise = (ParseIntArg(nextStr("--denoise"), "--denoise") != 0);
            opt.hasDenoiseFlag = true;
            continue;
        }
        if (a == "--denoiser") {
            lo.denoiserPref = ParseCliEnumStrict(pbrt::kDenoiserBackendPrefDescriptors,
                                                 "--denoiser", nextStr("--denoiser"));
            continue;
        }
        if (a == "--restir") {
            rs.enableRestirDI = (ParseIntArg(nextStr("--restir"), "--restir") != 0);
            opt.hasRestirFlag = true;
            continue;
        }
        if (a == "--restir-gi") {
            rs.enableRestirGI = (ParseIntArg(nextStr("--restir-gi"), "--restir-gi") != 0);
            continue;
        }
        if (a == "--restir-candidates") {
            int c = ParseIntArg(nextStr("--restir-candidates"), "--restir-candidates");
            rs.restirCandidates = static_cast<uint32_t>(std::clamp(c, 1, 64));
            continue;
        }
        if (a == "--restir-spatial" || a == "--restir-spatial-samples") {
            int k = ParseIntArg(nextStr(a.c_str()), a.c_str());
            rs.restirSpatialSamples = static_cast<uint32_t>(std::clamp(k, 0, 8));
            continue;
        }
        if (a == "--restir-spatial-passes") {
            int p = ParseIntArg(nextStr("--restir-spatial-passes"), "--restir-spatial-passes");
            rs.restirSpatialPasses = static_cast<uint32_t>(std::clamp(p, 1, 4));
            continue;
        }
        if (a == "--path-guiding") {
            rs.enablePathGuiding = (ParseIntArg(nextStr("--path-guiding"), "--path-guiding") != 0);
            continue;
        }
        if (a == "--sms-caustics") {
            rs.enableSmsCaustics = (ParseIntArg(nextStr("--sms-caustics"), "--sms-caustics") != 0);
            continue;
        }
        if (a == "--spectral") {
            rs.enableSpectral = (ParseIntArg(nextStr("--spectral"), "--spectral") != 0);
            continue;
        }
        if (a == "--aperture-blades") {
            lo.camera.apertureBlades =
                ParseIntArg(nextStr("--aperture-blades"), "--aperture-blades");
            continue;
        }
        if (a == "--aperture-rotation") {
            lo.camera.apertureRotationDeg =
                ParseFloatArg(nextStr("--aperture-rotation"), "--aperture-rotation");
            continue;
        }
        if (a == "--vignette") {
            lo.camera.vignetteStrength = ParseFloatArg(nextStr("--vignette"), "--vignette");
            continue;
        }
        if (a == "--lens-preset" || a == "--lens") {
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
            continue;
        }
        if (a == "--camera-type") {
            lo.camera.cameraType = ParseCliEnumStrict(pbrt::kCameraTypeDescriptors, "--camera-type",
                                                      nextStr("--camera-type"));
            continue;
        }
        if (a == "--lens-file") {
            lo.camera.lensFile = nextStr("--lens-file");
            continue;
        }
        if (a == "--sensor-width") {
            lo.camera.sensorWidthMm = ParseFloatArg(nextStr("--sensor-width"), "--sensor-width");
            continue;
        }
        if (a == "--aperture-diameter") {
            float diamMm = ParseFloatArg(nextStr("--aperture-diameter"), "--aperture-diameter");
            lo.camera.lensRadius = 0.5f * std::max(0.0f, diamMm) * 0.001f;
            continue;
        }
        if (a == "--aperture-map") {
            lo.camera.apertureMapPath = nextStr("--aperture-map");
            continue;
        }
        if (a == "--shift") {
            std::vector<float> v = ParseFloatListArg(nextStr("--shift"), 2, "--shift");
            lo.camera.shiftX = v[0];
            lo.camera.shiftY = v[1];
            continue;
        }
        if (a == "--tilt") {
            std::vector<float> v = ParseFloatListArg(nextStr("--tilt"), 2, "--tilt");
            lo.camera.tiltXDeg = v[0];
            lo.camera.tiltYDeg = v[1];
            continue;
        }
        if (a == "--radial-distortion") {
            std::vector<float> v =
                ParseFloatListArg(nextStr("--radial-distortion"), 2, "--radial-distortion");
            lo.camera.radialK1 = v[0];
            lo.camera.radialK2 = v[1];
            continue;
        }
        if (a == "--cats-eye") {
            lo.camera.catsEyeStrength = ParseFloatArg(nextStr("--cats-eye"), "--cats-eye");
            continue;
        }
        if (a == "--fisheye-fov") {
            lo.camera.fisheyeFovDeg = ParseFloatArg(nextStr("--fisheye-fov"), "--fisheye-fov");
            continue;
        }
        if (a == "--ipd") {
            lo.camera.interocularDist = ParseFloatArg(nextStr("--ipd"), "--ipd");
            continue;
        }
        if (a == "--adaptive") {
            rs.adaptiveThreshold = ParseFloatArg(nextStr("--adaptive"), "--adaptive");
            continue;
        }
        if (a == "--adaptive-min-spp") {
            const int minSpp = ParseIntArg(nextStr("--adaptive-min-spp"), "--adaptive-min-spp");
            if (minSpp < 2) {
                std::fprintf(stderr, "Invalid --adaptive-min-spp %d (must be >= 2)\n", minSpp);
                std::exit(EXIT_FAILURE);
            }
            rs.adaptiveMinSpp = static_cast<uint32_t>(minSpp);
            continue;
        }
        if (a == "--sampler") {
            rs.samplerType = ParseCliEnumStrict(pbrt::kSamplerTypeDescriptors, "--sampler",
                                                nextStr("--sampler"));
            explicitFlags.sampler = true;
            continue;
        }
        if (a == "--sort-rays") {
            rs.sortRays = (ParseIntArg(nextStr("--sort-rays"), "--sort-rays") != 0);
            continue;
        }
        if (a == "--backend") {
            const std::string raw = nextStr("--backend");
            const std::optional<pbrt::RayTraceBackend> parsed = pbrt::TryParseBackendName(raw);
            if (!parsed.has_value()) {
                std::fprintf(stderr,
                             "Invalid --backend '%s' (expected: auto, optix, cwbvh, cwbvh8)\n",
                             raw.c_str());
                std::exit(EXIT_FAILURE);
            }
            lo.backend = *parsed;
            continue;
        }
        if (a == "--bvh-builder") {
            std::string bb = pbrt::ToLowerAscii(nextStr("--bvh-builder"));
            if (bb != "embree" && bb != "lbvh") {
                std::fprintf(stderr, "Invalid --bvh-builder '%s' (expected 'embree' or 'lbvh')\n",
                             bb.c_str());
                std::exit(EXIT_FAILURE);
            }
            lo.geometryOverrides.bvhBuilder = std::move(bb);
            continue;
        }
        if (a == "--bvh-cache") {
            lo.bvhCachePath = nextStr("--bvh-cache");
            continue;
        }
        if (a == "--physical-sky") {
            lo.lighting.physicalSky = true;
            continue;
        }
        if (a == "--sun-elevation") {
            lo.lighting.sunElevationDeg =
                ParseFloatArg(nextStr("--sun-elevation"), "--sun-elevation");
            lo.lighting.physicalSky = true;
            continue;
        }
        if (a == "--sun-azimuth") {
            lo.lighting.sunAzimuthDeg = ParseFloatArg(nextStr("--sun-azimuth"), "--sun-azimuth");
            lo.lighting.physicalSky = true;
            continue;
        }
        if (a == "--sky-turbidity") {
            lo.lighting.skyTurbidity = ParseFloatArg(nextStr("--sky-turbidity"), "--sky-turbidity");
            lo.lighting.physicalSky = true;
            continue;
        }
        if (a == "--sky-ground-albedo") {
            lo.lighting.skyGroundAlbedo =
                ParseVec3Arg(nextStr("--sky-ground-albedo"), "--sky-ground-albedo");
            lo.lighting.physicalSky = true;
            continue;
        }
        if (a == "--sky-ozone") {
            lo.lighting.skyOzone = ParseFloatArg(nextStr("--sky-ozone"), "--sky-ozone");
            lo.lighting.physicalSky = true;
            continue;
        }
        if (a == "--sky-aerosol") {
            lo.lighting.skyAerosol = ParseFloatArg(nextStr("--sky-aerosol"), "--sky-aerosol");
            lo.lighting.physicalSky = true;
            continue;
        }
        if (a == "--sky-altitude") {
            lo.lighting.skyAltitude = ParseFloatArg(nextStr("--sky-altitude"), "--sky-altitude");
            lo.lighting.physicalSky = true;
            continue;
        }
        if (a == "--sky-sun-radius") {
            lo.lighting.skySunRadius =
                ParseFloatArg(nextStr("--sky-sun-radius"), "--sky-sun-radius");
            lo.lighting.physicalSky = true;
            continue;
        }
        if (a == "--sky-sun-intensity") {
            lo.lighting.skySunIntensity =
                ParseFloatArg(nextStr("--sky-sun-intensity"), "--sky-sun-intensity");
            lo.lighting.physicalSky = true;
            continue;
        }
        if (a == "--sky-aerial-perspective") {
            lo.lighting.skyAerial =
                (ParseIntArg(nextStr("--sky-aerial-perspective"), "--sky-aerial-perspective") != 0);
            lo.lighting.physicalSky = true;
            continue;
        }
        if (a == "--sky-aerial-scale") {
            lo.lighting.skyAerialScale =
                ParseFloatArg(nextStr("--sky-aerial-scale"), "--sky-aerial-scale");
            lo.lighting.physicalSky = true;
            continue;
        }
        if (a == "--filter") {
            rs.pixelFilter = ParseCliEnumStrict(pbrt::kPixelFilterTypeDescriptors, "--filter",
                                                nextStr("--filter"));
            explicitFlags.filter = true;
            if (!opt.filterRadiusSpecified) {
                rs.filterRadius = pbrt::DefaultFilterRadius(rs.pixelFilter);
            }
            continue;
        }
        if (a == "--filter-radius") {
            const float radius = ParseFloatArg(nextStr("--filter-radius"), "--filter-radius");
            if (radius <= 0.0f) {
                std::fprintf(stderr, "Invalid --filter-radius %.3f (must be > 0)\n", radius);
                std::exit(EXIT_FAILURE);
            }
            rs.filterRadius = radius;
            opt.filterRadiusSpecified = true;
            continue;
        }
        if (a == "--filter-sigma") {
            rs.filterSigma =
                std::max(0.05f, ParseFloatArg(nextStr("--filter-sigma"), "--filter-sigma"));
            explicitFlags.filterSigma = true;
            continue;
        }
        if (a == "--filter-b") {
            rs.filterB = ParseFloatArg(nextStr("--filter-b"), "--filter-b");
            explicitFlags.filterB = true;
            continue;
        }
        if (a == "--filter-c") {
            rs.filterC = ParseFloatArg(nextStr("--filter-c"), "--filter-c");
            explicitFlags.filterC = true;
            continue;
        }
        if (a == "--clamp-indirect") {
            rs.indirectClamp = ParseFloatArg(nextStr("--clamp-indirect"), "--clamp-indirect");
            continue;
        }
        if (a == "--tonemap") {
            rs.tonemap = ParseCliEnumStrict(pbrt::kTonemapModeDescriptors, "--tonemap",
                                            nextStr("--tonemap"));
            continue;
        }
        if (a == "--exr-multilayer") {
            opt.exrMultilayer = true;
            continue;
        }
        if (a == "--fog-density") {
            lo.lighting.fogDensity = ParseFloatArg(nextStr("--fog-density"), "--fog-density");
            continue;
        }
        if (a == "--fog-g") {
            lo.lighting.fogG = ParseFloatArg(nextStr("--fog-g"), "--fog-g");
            continue;
        }
        if (a == "--fog-phase") {
            const std::string raw = nextStr("--fog-phase");
            (void)ParseCliEnumStrict(pbrt::kPhaseFunctionTypeDescriptors, "--fog-phase", raw);
            lo.lighting.fogPhase = raw;
            continue;
        }
        if (a == "--volume") {
            lo.lighting.volumePath = nextStr("--volume");
            continue;
        }
        if (a == "--volume-density") {
            lo.lighting.volumeDensityScale =
                ParseFloatArg(nextStr("--volume-density"), "--volume-density");
            continue;
        }
        if (a == "--volume-g") {
            lo.lighting.volumeG = ParseFloatArg(nextStr("--volume-g"), "--volume-g");
            continue;
        }
        if (a == "--volume-phase") {
            const std::string raw = nextStr("--volume-phase");
            (void)ParseCliEnumStrict(pbrt::kPhaseFunctionTypeDescriptors, "--volume-phase", raw);
            lo.lighting.volumePhase = raw;
            continue;
        }
        if (a == "--volume-phase-g2") {
            lo.lighting.volumePhaseG2 =
                ParseFloatArg(nextStr("--volume-phase-g2"), "--volume-phase-g2");
            continue;
        }
        if (a == "--volume-phase-blend") {
            lo.lighting.volumePhaseBlend =
                ParseFloatArg(nextStr("--volume-phase-blend"), "--volume-phase-blend");
            continue;
        }
        if (a == "--volume-phase-alpha") {
            lo.lighting.volumePhaseAlpha =
                ParseFloatArg(nextStr("--volume-phase-alpha"), "--volume-phase-alpha");
            continue;
        }
        if (a == "--volume-pos") {
            lo.lighting.volumePos = ParseVec3Arg(nextStr("--volume-pos"), "--volume-pos");
            continue;
        }
        if (a == "--volume-scale") {
            std::string scStr = nextStr("--volume-scale");
            if (scStr.find(',') != std::string::npos) {
                lo.lighting.volumeScale = ParseVec3Arg(scStr, "--volume-scale");
            } else {
                float u = ParseFloatArg(scStr, "--volume-scale");
                lo.lighting.volumeScale = pbrt::Vec3f(u, u, u);
            }
            continue;
        }
        if (a == "--volume-rot") {
            lo.lighting.volumeRotDeg = ParseVec3Arg(nextStr("--volume-rot"), "--volume-rot");
            continue;
        }
        if (a == "--volume-temp-scale") {
            lo.lighting.volumeTempScale =
                ParseFloatArg(nextStr("--volume-temp-scale"), "--volume-temp-scale");
            continue;
        }
        if (a == "--volume-bb-intensity") {
            lo.lighting.volumeBlackbodyIntensity =
                ParseFloatArg(nextStr("--volume-bb-intensity"), "--volume-bb-intensity");
            continue;
        }
        if (a == "--anim-time") {
            lo.animTime = ParseFloatArg(nextStr("--anim-time"), "--anim-time");
            continue;
        }
        if (a == "--anim-clip") {
            lo.geometryOverrides.animClip = nextStr("--anim-clip");
            continue;
        }
        if (a == "--skinning-mode") {
            lo.geometryOverrides.skinningMode = ParseCliEnumStrict(
                pbrt::kSkinningModeDescriptors, "--skinning-mode", nextStr("--skinning-mode"));
            continue;
        }
        if (a == "--shutter-time") {
            lo.camera.shutterTime = ParseFloatArg(nextStr("--shutter-time"), "--shutter-time");
            continue;
        }
        if (a == "--shutter-open") {
            lo.camera.shutterOpen = ParseFloatArg(nextStr("--shutter-open"), "--shutter-open");
            continue;
        }
        if (a == "--shutter-close") {
            lo.camera.shutterClose = ParseFloatArg(nextStr("--shutter-close"), "--shutter-close");
            continue;
        }
        if (a == "--motion-steps") {
            lo.camera.motionSteps = static_cast<uint32_t>(
                std::max(2, ParseIntArg(nextStr("--motion-steps"), "--motion-steps")));
            continue;
        }
        if (a == "--output") {
            opt.outputPng = nextStr("--output");
            explicitFlags.outputPng = true;
            continue;
        }
        if (a == "--exr") {
            opt.outputExr = nextStr("--exr");
            explicitFlags.outputExr = true;
            continue;
        }
        if (a.size() >= 4u && a.compare(a.size() - 4u, 4u, ".exr") == 0) {
            std::fprintf(stderr,
                         "Unknown or unexpected CLI argument '%s' (note: --exr-multilayer is "
                         "a boolean flag; pass --exr <path.exr> --exr-multilayer)\n",
                         a.c_str());
        } else {
            std::fprintf(stderr,
                         "Unknown or unexpected CLI argument '%s' (run with --help for usage)\n",
                         a.c_str());
        }
        std::exit(EXIT_FAILURE);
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
    settings.targetSpp = effSpp;
    if (!lo.aovExplicit) {
        settings.aovMode =
            lo.enableDenoise ? pbrt::AOVViewMode::kDenoised : pbrt::AOVViewMode::kBeauty;
    }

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

    pbrt::SampleStats st{};
    uint64_t totalRays = 0ull;
    double totalGpuMs = 0.0;
    uint32_t completedSpp = effSpp;
    double maxTimeElapsedSec = 0.0;
    bool maxTimeTriggered = false;

    std::vector<pbrt::BenchmarkTrial> benchTrials;
    pbrt::BenchmarkSummary benchSummary{};

    if (opt.benchmark) {
        const uint32_t warmupCount = opt.bench.warmupTrials;
        const uint32_t measureCount = std::max(1u, opt.bench.measureTrials);

        for (uint32_t w = 0u; w < warmupCount; ++w) {
            integrator.ResetFilm();
            integrator.ClearRestirHistory();
            (void)integrator.RenderSamples(sceneRes, cam, settings, effSpp);
        }

        benchTrials.reserve(measureCount);
        for (uint32_t t = 0u; t < measureCount; ++t) {
            integrator.ResetFilm();
            integrator.ClearRestirHistory();
            pbrt::SampleStats trialSt = integrator.RenderSamples(sceneRes, cam, settings, effSpp);
            const double trialMs = static_cast<double>(trialSt.gpuTimeMs);
            const double trialMrays =
                (trialMs > 0.0) ? (static_cast<double>(trialSt.raysTraced) / (trialMs * 1000.0))
                                : 0.0;
            benchTrials.push_back(pbrt::BenchmarkTrial{t, trialMs, trialSt.raysTraced, trialMrays,
                                                       trialSt.completedSamples});
            st = trialSt;
        }

        benchSummary = pbrt::ComputeBenchmarkSummary(benchTrials, warmupCount);
        totalRays = benchSummary.medianTrialRays;
        totalGpuMs = benchSummary.medianTrialMs;
        completedSpp = effSpp;
    } else if (settings.maxRenderTimeSec > 0.0f) {
        using Clock = std::chrono::steady_clock;
        const auto budgetStart = Clock::now();
        const double budgetSec = static_cast<double>(settings.maxRenderTimeSec);
        const uint32_t maxTargetSpp = (effSpp > 0u) ? effSpp : std::numeric_limits<uint32_t>::max();
        completedSpp = 0u;
        while (completedSpp < maxTargetSpp) {
            const uint32_t remaining = maxTargetSpp - completedSpp;
            uint32_t batch = 1u;
            if (completedSpp > 0u) {
                const double elapsedSec =
                    std::chrono::duration<double>(Clock::now() - budgetStart).count();
                if (elapsedSec >= budgetSec) {
                    maxTimeTriggered = true;
                    break;
                }
                const double secPerSample = elapsedSec / static_cast<double>(completedSpp);
                const double remSec = std::max(0.0, budgetSec - elapsedSec);
                if (secPerSample > 1e-6) {
                    const uint32_t estFit =
                        static_cast<uint32_t>(std::floor(remSec / secPerSample));
                    batch = std::clamp(estFit, 1u, std::min(4u, remaining));
                } else {
                    batch = std::min(4u, remaining);
                }
            }
            pbrt::SampleStats batchSt = integrator.RenderSamples(sceneRes, cam, settings, batch);
            totalRays += batchSt.raysTraced;
            totalGpuMs += batchSt.gpuTimeMs;
            completedSpp += batchSt.completedSamples;
            st = batchSt;
            if (batchSt.completedSamples == 0u || batchSt.allConverged) {
                break;
            }
            const double elapsedAfter =
                std::chrono::duration<double>(Clock::now() - budgetStart).count();
            if (elapsedAfter >= budgetSec) {
                maxTimeTriggered = (completedSpp < maxTargetSpp);
                break;
            }
        }
        maxTimeElapsedSec = std::chrono::duration<double>(Clock::now() - budgetStart).count();
        st.completedSamples = completedSpp;
        st.raysTraced = totalRays;
        st.gpuTimeMs = static_cast<float>(totalGpuMs);
    } else {
        st = integrator.RenderSamples(sceneRes, cam, settings, effSpp);
        totalRays = st.raysTraced;
        totalGpuMs = st.gpuTimeMs;
    }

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

    const uint32_t reportedSpp =
        (settings.maxRenderTimeSec > 0.0f && !opt.benchmark) ? completedSpp : effSpp;
    const std::string integratorName =
        pbrt::EnumCliName(pbrt::kIntegratorTypeDescriptors, settings.integrator);

    pbrt::ExrWriteOptions exrOpts = lo.exrOptions;
    exrOpts.multilayer = opt.exrMultilayer;
    exrOpts.bakeBloom = settings.bloomBakeExr;
    exrOpts.includeAlpha =
        settings.transparentBackground || integrator.Film().passBuffers.HasAlpha();
    exrOpts.colorSpace = settings.colorMgmt.outputColorSpace;

    const pbrt::ExrMetadata exrMeta = pbrt::BuildExrMetadata(
        cam, renderWidth, renderHeight, sceneData.name, integratorName, sceneRes.BackendName(),
        denoiseBackend, pbrt::EnumCliName(pbrt::kTonemapModeDescriptors, settings.tonemap),
        settings.colorMgmt.outputColorSpace, reportedSpp, settings.maxDepth,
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

    if (opt.benchmark) {
        std::printf("[Benchmark] warmup=%u trials=%u | mean=%.2f ms median=%.2f ms p95=%.2f ms "
                    "min=%.2f ms max=%.2f ms | median=%.2f Mrays/s (mean=%.2f)\n",
                    benchSummary.warmupTrials, benchSummary.measureTrials, benchSummary.meanMs,
                    benchSummary.medianMs, benchSummary.p95Ms, benchSummary.minMs,
                    benchSummary.maxMs, benchSummary.medianMraysPerSec,
                    benchSummary.meanMraysPerSec);

        pbrt::BenchmarkMetadata benchMeta;
        benchMeta.sceneName = sceneData.name;
        benchMeta.gpuName = prop.name;
        benchMeta.backendName = sceneRes.BackendName();
        benchMeta.integratorName = integratorName;
        benchMeta.width = renderWidth;
        benchMeta.height = renderHeight;
        benchMeta.spp = effSpp;
        benchMeta.maxDepth = settings.maxDepth;
        benchMeta.bvhNodes = bStats.nodeCount;
        benchMeta.bvhTris = bStats.triCount;
        benchMeta.bvhBuildMs = bStats.buildTimeMs;

        if (!opt.bench.csvPath.empty() &&
            !pbrt::WriteBenchmarkCsv(opt.bench.csvPath, benchMeta, benchTrials, benchSummary)) {
            return 1;
        }
        if (!opt.bench.jsonPath.empty() &&
            !pbrt::WriteBenchmarkJson(opt.bench.jsonPath, benchMeta, benchTrials, benchSummary)) {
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
        reportedSpp, bStats.nodeCount, bStats.triCount, bStats.maxDepth, bStats.buildTimeMs,
        sceneRes.LightCount(), sceneRes.PunctualLightCount(), sceneRes.TextureCount(), texMb,
        sceneRes.HasEnvMap() ? "HDR" : "None", static_cast<unsigned long long>(totalRays),
        totalGpuMs, mraysPerSec, denoiseBackend.c_str(), denoiseMs, effPng.c_str());
    if (settings.maxRenderTimeSec > 0.0f && !opt.benchmark) {
        if (effSpp > 0u) {
            std::printf("[MaxTime] budget=%.2fs elapsed=%.2fs | completed=%u/%u spp%s\n",
                        static_cast<double>(settings.maxRenderTimeSec), maxTimeElapsedSec,
                        completedSpp, effSpp, maxTimeTriggered ? " [time-limit]" : "");
        } else {
            std::printf("[MaxTime] budget=%.2fs elapsed=%.2fs | completed=%u/inf spp%s\n",
                        static_cast<double>(settings.maxRenderTimeSec), maxTimeElapsedSec,
                        completedSpp, maxTimeTriggered ? " [time-limit]" : "");
        }
    }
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
    if (cliSet.spp) {
        lo.render.targetSpp = opt.spp;
    }
    return pbrt::RunInteractivePreview(lo);
} catch (const std::exception& e) {
    std::fprintf(stderr, "Fatal error: %s\n", e.what());
    return 1;
} catch (...) {
    std::fprintf(stderr, "Fatal unknown error\n");
    return 1;
}
