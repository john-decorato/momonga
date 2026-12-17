#include "camera/lens_presets.hpp"
#include "camera/lens_system.hpp"
#include "core/cuda_check.cuh"
#include "core/enum_descriptors.hpp"
#include "core/io_utils.hpp"
#include "denoise/denoiser.hpp"
#include "display/benchmark_harness.hpp"
#include "display/image_io.hpp"
#include "display/introspection.hpp"
#include "display/preview_window.hpp"
#include "gpu/wavefront_integrator.hpp"
#include "lights/env_map.hpp"
#include "scene/builtin_scenes.hpp"
#include "scene/scene_loader.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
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
    bool outputPng = false;
    bool outputExr = false;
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

enum class CliSection : uint8_t {
    kMode = 0,
    kScene,
    kCamera,
    kIntegrator,
    kLighting,
    kPost,
};

constexpr std::array<const char*, 6> kCliSectionNames = {
    "Mode & Output",
    "Scene, Acceleration & Geometry",
    "Camera & Optics",
    "Integrator, Sampling & Guiding",
    "Lighting, Atmosphere & Overrides",
    "Denoise, AOVs & Post-Processing",
};

struct CliParseContext {
    CliOptions& opt;
    CliExplicitFlags& explicitFlags;
    int argc;
    char** argv;
    int& index;
    const char* flag;

    std::string NextStr() {
        if (index + 1 >= argc) {
            std::fprintf(stderr, "Missing value for %s\n", flag);
            std::exit(EXIT_FAILURE);
        }
        return argv[++index];
    }

    bool TryConsumeOptBool01() {
        if (index + 1 < argc) {
            const std::string_view next(argv[index + 1]);
            if (next == "0" || next == "1") {
                ++index;
                return next == "1";
            }
        }
        return true;
    }
};

template <typename T> T& Target(CliOptions& o) {
    if constexpr (std::is_same_v<T, CliOptions>)
        return o;
    else if constexpr (std::is_same_v<T, pbrt::LaunchOptions>)
        return o.launch;
    else if constexpr (std::is_same_v<T, pbrt::RenderSettings>)
        return o.launch.render;
    else if constexpr (std::is_same_v<T, pbrt::ColorManagementConfig>)
        return o.launch.render.colorMgmt;
    else if constexpr (std::is_same_v<T, pbrt::SceneLightingCliOverrides>)
        return o.launch.lighting;
    else if constexpr (std::is_same_v<T, pbrt::CameraCliOverrides>)
        return o.launch.camera;
    else if constexpr (std::is_same_v<T, pbrt::SceneGeometryCliOverrides>)
        return o.launch.geometryOverrides;
    else if constexpr (std::is_same_v<T, pbrt::SceneLoaderOptions>)
        return o.launch.loader;
    else if constexpr (std::is_same_v<T, pbrt::ExrWriteOptions>)
        return o.launch.exrOptions;
    else if constexpr (std::is_same_v<T, pbrt::BenchmarkConfig>)
        return o.bench;
    else if constexpr (std::is_same_v<T, pbrt::IntrospectionOptions>)
        return o.launch.introspection;
}

struct CliBinder {
    std::function<void(CliParseContext&)> parse;
    std::function<std::string()> choices{};

    template <typename Fn, typename = std::enable_if_t<std::is_invocable_v<Fn&, CliParseContext&>>>
    CliBinder(Fn&& p) : parse(std::forward<Fn>(p)) {}

    CliBinder(std::function<void(CliParseContext&)> p, std::function<std::string()> c)
        : parse(std::move(p)), choices(std::move(c)) {}
};

struct CliFlagSpec {
    CliSection section;
    const char* name;
    const char* argSpec;
    const char* help;
    CliBinder binder;
    const char* alias = nullptr;
    const char* helpLabelOverride = nullptr;
};

template <typename StructT> CliBinder BindFlag(bool StructT::* member) {
    return [member](CliParseContext& ctx) { Target<StructT>(ctx.opt).*member = true; };
}

template <typename StructT>
CliBinder BindString(std::string StructT::* member, bool CliExplicitFlags::* expFlag = nullptr) {
    return [member, expFlag](CliParseContext& ctx) {
        Target<StructT>(ctx.opt).*member = ctx.NextStr();
        if (expFlag != nullptr) {
            ctx.explicitFlags.*expFlag = true;
        }
    };
}

template <typename StructT, typename FieldT>
CliBinder BindFloat(FieldT StructT::* member,
                    bool pbrt::RenderDirectiveOverrides::* dirFlag = nullptr) {
    return [member, dirFlag](CliParseContext& ctx) {
        Target<StructT>(ctx.opt).*member = ParseFloatArg(ctx.NextStr(), ctx.flag);
        if (dirFlag != nullptr) {
            ctx.opt.launch.directiveOverrides.*dirFlag = true;
        }
    };
}

template <typename StructT, typename FieldT>
CliBinder BindClampedFloat(FieldT StructT::* member, float lo, float hi) {
    return [member, lo, hi](CliParseContext& ctx) {
        Target<StructT>(ctx.opt).*member =
            std::clamp(ParseFloatArg(ctx.NextStr(), ctx.flag), lo, hi);
    };
}

template <typename StructT, typename FieldT>
CliBinder BindMinFloat(FieldT StructT::* member, float minVal,
                       bool pbrt::RenderDirectiveOverrides::* dirFlag = nullptr) {
    return [member, minVal, dirFlag](CliParseContext& ctx) {
        Target<StructT>(ctx.opt).*member = std::max(minVal, ParseFloatArg(ctx.NextStr(), ctx.flag));
        if (dirFlag != nullptr) {
            ctx.opt.launch.directiveOverrides.*dirFlag = true;
        }
    };
}

template <typename StructT, typename FieldT> CliBinder BindInt(FieldT StructT::* member) {
    return [member](CliParseContext& ctx) {
        Target<StructT>(ctx.opt).*member = ParseIntArg(ctx.NextStr(), ctx.flag);
    };
}

template <typename StructT, typename FieldT>
CliBinder BindMinInt(FieldT StructT::* member, int minVal) {
    return [member, minVal](CliParseContext& ctx) {
        Target<StructT>(ctx.opt).*member =
            static_cast<FieldT>(std::max(minVal, ParseIntArg(ctx.NextStr(), ctx.flag)));
    };
}

template <typename StructT, typename FieldT>
CliBinder BindClampedInt(FieldT StructT::* member, int lo, int hi) {
    return [member, lo, hi](CliParseContext& ctx) {
        Target<StructT>(ctx.opt).*member =
            static_cast<FieldT>(std::clamp(ParseIntArg(ctx.NextStr(), ctx.flag), lo, hi));
    };
}

template <typename StructT, typename FieldT>
CliBinder BindCheckedMinInt(FieldT StructT::* member, int minVal,
                            bool pbrt::RenderDirectiveOverrides::* dirFlag = nullptr) {
    return [member, minVal, dirFlag](CliParseContext& ctx) {
        const int val = ParseIntArg(ctx.NextStr(), ctx.flag);
        if (val < minVal) {
            std::fprintf(stderr, "Invalid %s %d (must be >= %d)\n", ctx.flag, val, minVal);
            std::exit(EXIT_FAILURE);
        }
        Target<StructT>(ctx.opt).*member = static_cast<FieldT>(val);
        if (dirFlag != nullptr) {
            ctx.opt.launch.directiveOverrides.*dirFlag = true;
        }
    };
}

template <typename StructT, typename FieldT>
CliBinder BindUint(FieldT StructT::* member, bool CliExplicitFlags::* expFlag = nullptr) {
    return [member, expFlag](CliParseContext& ctx) {
        Target<StructT>(ctx.opt).*member = ParseUintArg(ctx.NextStr(), ctx.flag);
        if (expFlag != nullptr) {
            ctx.explicitFlags.*expFlag = true;
        }
    };
}

template <typename StructT, typename FieldT>
CliBinder BindBool01(FieldT StructT::* member,
                     bool pbrt::RenderDirectiveOverrides::* dirFlag = nullptr) {
    return [member, dirFlag](CliParseContext& ctx) {
        Target<StructT>(ctx.opt).*member = (ParseIntArg(ctx.NextStr(), ctx.flag) != 0);
        if (dirFlag != nullptr) {
            ctx.opt.launch.directiveOverrides.*dirFlag = true;
        }
    };
}

template <typename StructT> CliBinder BindOptBool01(bool StructT::* member) {
    return [member](CliParseContext& ctx) {
        Target<StructT>(ctx.opt).*member = ctx.TryConsumeOptBool01();
    };
}

template <typename StructT, typename FieldT> CliBinder BindVec3(FieldT StructT::* member) {
    return [member](CliParseContext& ctx) {
        Target<StructT>(ctx.opt).*member = ParseVec3Arg(ctx.NextStr(), ctx.flag);
    };
}

template <typename StructT>
CliBinder BindVec2Pair(float StructT::* memberX, float StructT::* memberY) {
    return [memberX, memberY](CliParseContext& ctx) {
        const std::vector<float> v = ParseFloatListArg(ctx.NextStr(), 2, ctx.flag);
        Target<StructT>(ctx.opt).*memberX = v[0];
        Target<StructT>(ctx.opt).*memberY = v[1];
    };
}

template <typename EnumT, size_t MaxAliases, size_t N, typename StructT, typename FieldT>
CliBinder BindEnum(const std::array<pbrt::EnumDescriptor<EnumT, MaxAliases>, N>& table,
                   FieldT StructT::* member,
                   bool pbrt::RenderDirectiveOverrides::* dirFlag = nullptr) {
    return {[&table, member, dirFlag](CliParseContext& ctx) {
                Target<StructT>(ctx.opt).*member =
                    ParseCliEnumStrict(table, ctx.flag, ctx.NextStr());
                if (dirFlag != nullptr) {
                    ctx.opt.launch.directiveOverrides.*dirFlag = true;
                }
            },
            [&table]() { return pbrt::FormatEnumCliChoices(table); }};
}

template <typename EnumT, size_t MaxAliases, size_t N, typename StructT>
CliBinder BindEnumString(const std::array<pbrt::EnumDescriptor<EnumT, MaxAliases>, N>& table,
                         std::string StructT::* member) {
    return {[&table, member](CliParseContext& ctx) {
                const std::string raw = ctx.NextStr();
                (void)ParseCliEnumStrict(table, ctx.flag, raw);
                Target<StructT>(ctx.opt).*member = raw;
            },
            [&table]() { return pbrt::FormatEnumCliChoices(table); }};
}

template <typename FieldT>
CliBinder BindSkyFloat(FieldT pbrt::SceneLightingCliOverrides::* member) {
    return [member](CliParseContext& ctx) {
        ctx.opt.launch.lighting.*member = ParseFloatArg(ctx.NextStr(), ctx.flag);
        ctx.opt.launch.lighting.physicalSky = true;
    };
}

CliBinder BindMaterialIdList(std::vector<uint32_t> pbrt::SceneLightingCliOverrides::* member) {
    return [member](CliParseContext& ctx) {
        const int mid = ParseIntArg(ctx.NextStr(), ctx.flag);
        if (mid < 0) {
            std::fprintf(stderr, "Invalid %s %d (must be >= 0)\n", ctx.flag, mid);
            std::exit(EXIT_FAILURE);
        }
        (ctx.opt.launch.lighting.*member).push_back(static_cast<uint32_t>(mid));
    };
}

void PrintHelp(const char* exeName);

const std::vector<CliFlagSpec>& GetCliFlagTable() {
    using S = CliSection;
    using L = pbrt::LaunchOptions;
    using R = pbrt::RenderSettings;
    using CM = pbrt::ColorManagementConfig;
    using Light = pbrt::SceneLightingCliOverrides;
    using Cam = pbrt::CameraCliOverrides;
    using Geom = pbrt::SceneGeometryCliOverrides;
    using Load = pbrt::SceneLoaderOptions;
    using Exr = pbrt::ExrWriteOptions;
    using Bench = pbrt::BenchmarkConfig;
    using Dir = pbrt::RenderDirectiveOverrides;

    static const std::vector<CliFlagSpec>
        kSpecs =
            {{S::kMode, "--help", "", "Show this help message and exit",
              [](CliParseContext& ctx) {
                  PrintHelp(ctx.argc > 0 ? ctx.argv[0] : "momonga");
                  std::exit(EXIT_SUCCESS);
              },
              "-h", "-h, --help"},
             {S::kMode, "--headless", "", "Render headlessly to image file(s) without opening UI",
              BindFlag(&CliOptions::headless)},
             {S::kMode, "--benchmark", "", "Run multi-trial headless GPU benchmark",
              BindFlag(&CliOptions::benchmark)},
             {S::kMode, "--bench-warmup", "<N>",
              "Warmup passes before measured trials (default: 1)", BindUint(&Bench::warmupTrials)},
             {S::kMode, "--bench-trials", "<N>", "Measured benchmark trials >= 1 (default: 3)",
              [](CliParseContext& ctx) {
                  const uint32_t trials = ParseUintArg(ctx.NextStr(), ctx.flag);
                  if (trials == 0u) {
                      std::fprintf(stderr, "Invalid --bench-trials 0 (must be >= 1)\n");
                      std::exit(EXIT_FAILURE);
                  }
                  ctx.opt.bench.measureTrials = trials;
              }},
             {S::kMode, "--bench-csv", "<path>", "Write benchmark trials & summary to CSV",
              BindString(&Bench::csvPath)},
             {S::kMode, "--bench-json", "<path>", "Write benchmark trials & summary to JSON",
              BindString(&Bench::jsonPath)},
             {S::kMode, "--dump-scene-summary", "[path|-]",
              "Dump loaded host scene summary JSON (path or '-', default stdout; exits early "
              "unless --output/--exr/--probe-pixel/--benchmark is set)",
              [](CliParseContext& ctx) {
                  std::optional<std::string> nextArg;
                  if (ctx.index + 1 < ctx.argc) {
                      nextArg = std::string(ctx.argv[ctx.index + 1]);
                  }
                  std::string resolvedPath;
                  bool consumedNext = false;
                  std::string err;
                  if (!pbrt::ResolveDumpSceneSummaryArg(nextArg, &resolvedPath, &consumedNext,
                                                        &err)) {
                      std::fprintf(stderr, "%s\n", err.c_str());
                      std::exit(EXIT_FAILURE);
                  }
                  if (consumedNext) {
                      ++ctx.index;
                  }
                  ctx.opt.launch.introspection.dumpSceneSummaryPath = std::move(resolvedPath);
              }},
             {S::kMode, "--probe-pixel", "<x,y>",
              "Headless pixel probe at (x,y): emit film AOVs and sample-0 per-bounce trace JSON",
              [](CliParseContext& ctx) {
                  pbrt::PixelCoord coord{};
                  std::string err;
                  if (!pbrt::ParsePixelCoordArg(ctx.NextStr(), &coord, &err)) {
                      std::fprintf(stderr, "%s\n", err.c_str());
                      std::exit(EXIT_FAILURE);
                  }
                  ctx.opt.launch.introspection.probePixel = coord;
              }},
             {S::kMode, "--probe-out", "<path|->",
              "Output destination for --probe-pixel JSON (file path or '-', default: '-')",
              [](CliParseContext& ctx) {
                  const std::string val = ctx.NextStr();
                  std::string err;
                  if (!pbrt::ValidateIntrospectionOutputPath(val, ctx.flag, &err)) {
                      std::fprintf(stderr, "%s\n", err.c_str());
                      std::exit(EXIT_FAILURE);
                  }
                  ctx.opt.launch.introspection.probeOutPath = val;
              }},
             {S::kMode, "--width", "<W>", "Film width in pixels", BindUint(&L::width)},
             {S::kMode, "--height", "<H>", "Film height in pixels", BindUint(&L::height)},
             {S::kMode, "--spp", "<N>",
              "Samples per pixel (headless/benchmark default: 64; interactive default: 0 = "
              "unlimited)",
              BindUint(&CliOptions::spp, &CliExplicitFlags::spp)},
             {S::kMode, "--max-time", "<sec>",
              "Max render time limit in seconds (headless and interactive)",
              [](CliParseContext& ctx) {
                  const float maxTime = ParseFloatArg(ctx.NextStr(), ctx.flag);
                  if (maxTime < 0.0f) {
                      std::fprintf(stderr, "Invalid --max-time %.3f (must be >= 0)\n", maxTime);
                      std::exit(EXIT_FAILURE);
                  }
                  ctx.opt.launch.render.maxRenderTimeSec = maxTime;
              }},
             {S::kMode, "--output", "<path>",
              "Primary output image (.png/.jpg/.hdr/.pfm/.exr, default: render.png)",
              BindString(&CliOptions::outputPng, &CliExplicitFlags::outputPng)},
             {S::kMode, "--exr", "<path>", "Additional EXR output path",
              BindString(&CliOptions::outputExr, &CliExplicitFlags::outputExr)},
             {S::kMode, "--exr-multilayer", "", "Include AOV/LPE/Cryptomatte layers in EXR output",
              BindFlag(&CliOptions::exrMultilayer)},
             {S::kMode, "--exr-compression", "<mode>", "EXR compression",
              BindEnum(pbrt::kExrCompressionDescriptors, &Exr::compression)},
             {S::kMode, "--exr-half", "<0|1>", "Write 16-bit half-float EXR channels",
              [](CliParseContext& ctx) {
                  ctx.opt.launch.exrOptions.pixelType = (ParseIntArg(ctx.NextStr(), ctx.flag) != 0)
                                                            ? pbrt::ExrPixelType::kHalf
                                                            : pbrt::ExrPixelType::kFloat;
              }},
             {S::kMode, "--exr-dwa-level", "<lvl>", "DWAA lossy compression level (0-1000)",
              BindClampedFloat(&Exr::dwaCompressionLevel, 0.0f, 1000.0f)},
             {S::kMode, "--png16", "<0|1>", "Write 16-bit PNG output", BindBool01(&L::png16)},
             {S::kMode, "--jpeg-quality", "<1-100>", "JPEG quality factor (default: 92)",
              BindClampedInt(&L::jpegQuality, 1, 100)},

        {S::kScene, "--scene", "<name>", "Builtin scene",
         CliBinder(
             [](CliParseContext& ctx) {
                 const std::string raw = ctx.NextStr();
                 const std::optional<pbrt::BuiltinSceneId> parsed = pbrt::TryParseSceneName(raw);
                 if (!parsed.has_value()) {
                     const std::string choices =
                         pbrt::FormatEnumCliChoices(pbrt::kBuiltinSceneDescriptors);
                     if (raw.find('/') != std::string::npos ||
                         raw.find('\\') != std::string::npos ||
                         raw.find('.') != std::string::npos) {
                         std::fprintf(
                             stderr,
                             "Invalid --scene '%s' (expected: %s) -- use --file '%s' to load "
                             "an external scene file\n",
                             raw.c_str(), choices.c_str(), raw.c_str());
                     } else {
                         std::fprintf(stderr, "Invalid --scene '%s' (expected: %s)\n", raw.c_str(),
                                      choices.c_str());
                     }
                     std::exit(EXIT_FAILURE);
                 }
                 ctx.opt.launch.initialScene = *parsed;
             },
             []() { return pbrt::FormatEnumCliChoices(pbrt::kBuiltinSceneDescriptors); })},
        {S::kScene, "--file", "<path>",
         "Load external scene (.pbrt/.gltf/.glb/.obj/.ply/.stl/.fbx/.usd*)",
         [](CliParseContext& ctx) { ctx.opt.launch.sceneFiles.push_back(ctx.NextStr()); }},
        {S::kScene, "--gltf-scene", "<idx>", "Select glTF scene index",
         BindInt(&Load::gltfSceneIndex)},
        {S::kScene, "--gltf-variant", "<name>", "Select glTF material variant",
         BindString(&Load::gltfVariant)},
        {S::kScene, "--ply-smooth-normals", "[0|1]",
         "Recompute smooth vertex normals on PLY meshes", BindOptBool01(&Load::plySmoothNormals)},
        {S::kScene, "--point-radius", "<r>", "Default sphere radius for point-cloud primitives",
         BindMinFloat(&Load::pointRadius, 1e-5f)},
        {S::kScene, "--backend", "<name>", "Ray-tracing backend (auto, optix, cwbvh, cwbvh8)",
         [](CliParseContext& ctx) {
             const std::string raw = ctx.NextStr();
             const std::optional<pbrt::RayTraceBackend> parsed = pbrt::TryParseBackendName(raw);
             if (!parsed.has_value()) {
                 std::fprintf(stderr,
                              "Invalid --backend '%s' (expected: auto, optix, cwbvh, cwbvh8)\n",
                              raw.c_str());
                 std::exit(EXIT_FAILURE);
             }
             ctx.opt.launch.backend = *parsed;
         }},
        {S::kScene, "--bvh-builder", "<name>", "BVH builder (embree, lbvh)",
         [](CliParseContext& ctx) {
             std::string bb = pbrt::ToLowerAscii(ctx.NextStr());
             if (bb != "embree" && bb != "lbvh") {
                 std::fprintf(stderr, "Invalid --bvh-builder '%s' (expected 'embree' or 'lbvh')\n",
                              bb.c_str());
                 std::exit(EXIT_FAILURE);
             }
             ctx.opt.launch.geometryOverrides.bvhBuilder = std::move(bb);
         }},
        {S::kScene, "--bvh-cache", "<path|auto>", "BVH binary cache file path",
         BindString(&L::bvhCachePath)},
        {S::kScene, "--assets-dir", "<dir>", "Root directory for scene assets lookup",
         BindString(&L::assetsDir)},
        {S::kScene, "--cache-dir", "<dir>", "Directory for auto-generated BVH cache files",
         BindString(&L::cacheDir)},
        {S::kScene, "--max-tex-res", "<px>", "Clamp loaded texture resolution (0 = unlimited)",
         BindUint(&L::maxTexRes)},
        {S::kScene, "--subdiv-levels", "<N>", "Subdivision surface levels",
         BindMinInt(&Geom::subdivLevels, 0)},
        {S::kScene, "--subdiv-scheme", "<name>", "Subdivision scheme",
         BindEnum(pbrt::kSubdivSchemeDescriptors, &Geom::subdivScheme)},
        {S::kScene, "--adaptive-subdiv", "[0|1]", "Enable screen-space adaptive subdivision",
         BindOptBool01(&Geom::adaptiveSubdiv)},
        {S::kScene, "--adaptive-target-px", "<px>",
         "Target edge length in pixels for adaptive subdiv",
         BindMinFloat(&Geom::adaptiveTargetPx, 0.25f)},
        {S::kScene, "--displacement-map", "<path>", "Displacement texture path",
         BindString(&Geom::displacementMap)},
        {S::kScene, "--displacement-scale", "<s>", "Displacement scale",
         BindFloat(&Geom::displacementScale)},
        {S::kScene, "--displacement-midlevel", "<m>", "Displacement zero-offset midlevel",
         BindFloat(&Geom::displacementMidlevel)},
        {S::kScene, "--displacement-vector", "[0|1]",
         "Treat displacement map as tangent-space vector map",
         BindOptBool01(&Geom::displacementVector)},
        {S::kScene, "--anim-time", "<sec>", "Animation evaluation timestamp",
         BindFloat(&L::animTime)},
        {S::kScene, "--anim-clip", "<name>", "Animation clip name", BindString(&Geom::animClip)},
        {S::kScene, "--skinning-mode", "<name>", "Skinning mode",
         BindEnum(pbrt::kSkinningModeDescriptors, &Geom::skinningMode)},

        {S::kCamera, "--camera", "<idx>", "Select scene camera index", BindInt(&Cam::cameraIdx)},
        {S::kCamera, "--camera-type", "<type>", "Camera projection",
         BindEnum(pbrt::kCameraTypeDescriptors, &Cam::cameraType)},
        {S::kCamera, "--cam-pos", "<x,y,z>", "Override camera position", BindVec3(&Cam::camPos)},
        {S::kCamera, "--cam-lookat", "<x,y,z>", "Override camera look-at target",
         BindVec3(&Cam::camLookAt)},
        {S::kCamera, "--cam-up", "<x,y,z>", "Override camera up vector", BindVec3(&Cam::camUp)},
        {S::kCamera, "--cam-fov", "<deg>", "Override vertical field of view in degrees",
         BindFloat(&Cam::camFov)},
        {S::kCamera, "--focal-length", "<mm>",
         "Set focal length in mm (computes vFOV unless --cam-fov)",
         [](CliParseContext& ctx) {
             const float focalMm = ParseFloatArg(ctx.NextStr(), ctx.flag);
             if (focalMm < 1.0f) {
                 std::fprintf(stderr, "Invalid --focal-length %.3f (must be >= 1.0 mm)\n", focalMm);
                 std::exit(EXIT_FAILURE);
             }
             ctx.opt.launch.camera.focalLengthMm = focalMm;
         }},
        {S::kCamera, "--sensor-width", "<mm>", "Sensor width in mm (default: 36)",
         BindFloat(&Cam::sensorWidthMm)},
        {S::kCamera, "--lens-radius", "<r>", "Thin-lens aperture radius",
         BindFloat(&Cam::lensRadius)},
        {S::kCamera, "--aperture-diameter", "<mm>", "Aperture diameter in mm (sets lens radius)",
         [](CliParseContext& ctx) {
             const float diamMm = ParseFloatArg(ctx.NextStr(), ctx.flag);
             ctx.opt.launch.camera.lensRadius = 0.5f * std::max(0.0f, diamMm) * 0.001f;
         }},
        {S::kCamera, "--focal-distance", "<d>", "Focus distance", BindFloat(&Cam::focalDistance)},
        {S::kCamera, "--aperture-blades", "<N>", "Polygonal diaphragm blade count (0 = circle)",
         BindInt(&Cam::apertureBlades)},
        {S::kCamera, "--aperture-rotation", "<deg>", "Polygonal diaphragm rotation in degrees",
         BindFloat(&Cam::apertureRotationDeg)},
        {S::kCamera, "--aperture-map", "<path>", "Custom bokeh aperture mask image",
         BindString(&Cam::apertureMapPath)},
        {S::kCamera, "--vignette", "<v>", "Optical cos^4 vignetting strength",
         BindFloat(&Cam::vignetteStrength)},
        {S::kCamera, "--cats-eye", "<c>", "Cat's-eye optical vignetting strength",
         BindFloat(&Cam::catsEyeStrength)},
        {S::kCamera, "--lens-preset", "<name>", "Realistic lens preset",
         CliBinder(
             [](CliParseContext& ctx) {
                 const std::string raw = ctx.NextStr();
                 const std::optional<uint32_t> parsed = pbrt::TryParseLensPresetName(raw);
                 if (!parsed.has_value()) {
                     const std::string choices =
                         pbrt::FormatEnumCliChoices(pbrt::kLensPresetDescriptors);
                     std::fprintf(stderr, "Invalid %s '%s' (expected: %s)\n", ctx.flag, raw.c_str(),
                                  choices.c_str());
                     std::exit(EXIT_FAILURE);
                 }
                 ctx.opt.launch.camera.lensPresetId = *parsed;
             },
             []() { return pbrt::FormatEnumCliChoices(pbrt::kLensPresetDescriptors); }),
         "--lens", "--lens-preset <name>, --lens"},
    {S::kCamera, "--lens-file", "<path>", "PBRT/Zemax lens file for realistic camera",
     BindString(&Cam::lensFile)},
    {S::kCamera, "--shift", "<x,y>", "Lens shift offset", BindVec2Pair(&Cam::shiftX, &Cam::shiftY)},
    {S::kCamera, "--tilt", "<xDeg,yDeg>", "Scheimpflug lens tilt in degrees",
     BindVec2Pair(&Cam::tiltXDeg, &Cam::tiltYDeg)},
    {S::kCamera, "--radial-distortion", "<k1,k2>", "Brown-Conrady radial distortion coefficients",
     BindVec2Pair(&Cam::radialK1, &Cam::radialK2)},
    {S::kCamera, "--fisheye-fov", "<deg>", "Fisheye field of view in degrees",
     BindFloat(&Cam::fisheyeFovDeg)},
    {S::kCamera, "--ipd", "<m>", "Spherical stereo interocular distance in meters",
     BindFloat(&Cam::interocularDist)},
    {S::kCamera, "--shutter-time", "<t>", "Shutter duration [0, t]", BindFloat(&Cam::shutterTime)},
    {S::kCamera, "--shutter-open", "<t>", "Shutter open timestamp", BindFloat(&Cam::shutterOpen)},
    {S::kCamera, "--shutter-close", "<t>", "Shutter close timestamp",
     BindFloat(&Cam::shutterClose)},
    {S::kCamera, "--motion-steps", "<N>", "Camera motion keyframe count >= 2",
     BindMinInt(&Cam::motionSteps, 2)},

    {S::kIntegrator, "--integrator", "<type>", "Integrator",
     BindEnum(pbrt::kIntegratorTypeDescriptors, &R::integrator, &Dir::integrator)},
    {S::kIntegrator, "--max-depth", "<N>", "Maximum path bounce depth (default: 8)",
     BindCheckedMinInt(&R::maxDepth, 1, &Dir::maxDepth)},
    {S::kIntegrator, "--max-diffuse-depth", "<N>", "Diffuse bounce limit (-1 = unlimited)",
     BindMinInt(&R::maxDiffuseDepth, -1)},
    {S::kIntegrator, "--max-glossy-depth", "<N>", "Glossy bounce limit (-1 = unlimited)",
     BindMinInt(&R::maxGlossyDepth, -1)},
    {S::kIntegrator, "--max-transmission-depth", "<N>",
     "Transmission bounce limit (-1 = unlimited)", BindMinInt(&R::maxTransmissionDepth, -1)},
    {S::kIntegrator, "--max-sss-depth", "<N>", "Subsurface bounce limit (-1 = unlimited)",
     BindMinInt(&R::maxSssDepth, -1)},
    {S::kIntegrator, "--rr-start-depth", "<N>",
     "Russian roulette start bounce depth >= 1 (default: 3)",
     BindCheckedMinInt(&R::rrStartDepth, 1)},
    {S::kIntegrator, "--regularize", "<0|1>", "Enable path regularization",
     BindBool01(&R::enablePathRegularization, &Dir::regularize)},
    {S::kIntegrator, "--clamp-indirect", "<v>", "Indirect radiance clamp (0 = disabled)",
     BindFloat(&R::indirectClamp)},
    {S::kIntegrator, "--crop", "<x0,x1,y0,y1>", "Normalized crop window (0 <= x0 < x1 <= 1)",
     [](CliParseContext& ctx) {
         const std::vector<float> cw = ParseFloatListArg(ctx.NextStr(), 4, ctx.flag);
         if (!std::isfinite(cw[0]) || !std::isfinite(cw[1]) || !std::isfinite(cw[2]) ||
             !std::isfinite(cw[3]) || cw[0] < 0.0f || cw[1] > 1.0f || cw[2] < 0.0f ||
             cw[3] > 1.0f || !(cw[0] < cw[1]) || !(cw[2] < cw[3])) {
             std::fprintf(stderr,
                          "Invalid --crop values (require 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 "
                          "<= 1)\n");
             std::exit(EXIT_FAILURE);
         }
         ctx.opt.launch.render.cropWindow = pbrt::RenderCropWindow{cw[0], cw[1], cw[2], cw[3]};
         ctx.opt.launch.directiveOverrides.cropWindow = true;
     }},
     {S::kIntegrator, "--sampler", "<type>", "Pixel sampler",
      BindEnum(pbrt::kSamplerTypeDescriptors, &R::samplerType, &Dir::sampler)},
     {S::kIntegrator, "--sort-rays", "<0|1>", "Sort wavefront rays by material/direction",
      BindBool01(&R::sortRays)},
     {S::kIntegrator, "--spectral", "<0|1>", "Enable hero-wavelength spectral transport",
      BindBool01(&R::enableSpectral)},
     {S::kIntegrator, "--adaptive", "<thresh>", "Adaptive sampling relative error threshold",
      BindFloat(&R::adaptiveThreshold)},
     {S::kIntegrator, "--adaptive-min-spp", "<N>",
      "Minimum samples before adaptive convergence check",
      BindCheckedMinInt(&R::adaptiveMinSpp, 2)},
        {S::kIntegrator, "--filter", "<type>", "Pixel reconstruction filter",
         CliBinder(
             [](CliParseContext& ctx) {
                 auto& rs = ctx.opt.launch.render;
                 rs.pixelFilter =
                     ParseCliEnumStrict(pbrt::kPixelFilterTypeDescriptors, ctx.flag, ctx.NextStr());
                 ctx.opt.launch.directiveOverrides.filter = true;
                 if (!ctx.opt.filterRadiusSpecified) {
                     rs.filterRadius = pbrt::DefaultFilterRadius(rs.pixelFilter);
                 }
             },
             []() { return pbrt::FormatEnumCliChoices(pbrt::kPixelFilterTypeDescriptors); })},
        {S::kIntegrator, "--filter-radius", "<r>", "Pixel filter radius",
         [](CliParseContext& ctx) {
             const float radius = ParseFloatArg(ctx.NextStr(), ctx.flag);
             if (radius <= 0.0f) {
                 std::fprintf(stderr, "Invalid --filter-radius %.3f (must be > 0)\n", radius);
                 std::exit(EXIT_FAILURE);
             }
             ctx.opt.launch.render.filterRadius = radius;
             ctx.opt.filterRadiusSpecified = true;
             ctx.opt.launch.directiveOverrides.filterRadius = true;
         }},
     {S::kIntegrator, "--filter-sigma", "<s>", "Gaussian filter sigma",
      BindMinFloat(&R::filterSigma, 0.05f, &Dir::filterSigma)},
     {S::kIntegrator, "--filter-b", "<b>", "Mitchell filter B parameter",
      BindFloat(&R::filterB, &Dir::filterB)},
     {S::kIntegrator, "--filter-c", "<c>", "Mitchell filter C parameter",
      BindFloat(&R::filterC, &Dir::filterC)},
     {S::kIntegrator, "--restir", "<0|1>", "Enable ReSTIR DI",
      [](CliParseContext& ctx) {
          ctx.opt.launch.render.enableRestirDI = (ParseIntArg(ctx.NextStr(), ctx.flag) != 0);
          ctx.opt.hasRestirFlag = true;
          ctx.opt.launch.directiveOverrides.restir = true;
      }},
     {S::kIntegrator, "--restir-gi", "<0|1>", "Enable ReSTIR GI", BindBool01(&R::enableRestirGI)},
     {S::kIntegrator, "--restir-candidates", "<N>", "ReSTIR DI initial light candidates [1, 64]",
      BindClampedInt(&R::restirCandidates, 1, 64)},
     {S::kIntegrator, "--restir-spatial", "<N>",
      "ReSTIR spatial neighbor count [0, 8] (alias: --restir-spatial-samples)",
      BindClampedInt(&R::restirSpatialSamples, 0, 8), "--restir-spatial-samples"},
     {S::kIntegrator, "--restir-spatial-passes", "<N>", "ReSTIR spatial reuse passes [1, 4]",
      BindClampedInt(&R::restirSpatialPasses, 1, 4)},
     {S::kIntegrator, "--path-guiding", "<0|1>", "Enable online vMF path guiding",
      BindBool01(&R::enablePathGuiding)},
     {S::kIntegrator, "--sms-caustics", "<0|1>", "Enable specular manifold sampling caustics",
      BindBool01(&R::enableSmsCaustics)},
     {S::kIntegrator, "--sppm-photons", "<N>", "SPPM photons emitted per iteration",
      BindMinInt(&R::sppmPhotonsPerIter, 0)},
     {S::kIntegrator, "--sppm-radius", "<r>", "SPPM initial gather radius",
      BindMinFloat(&R::sppmInitialRadius, 0.0f)},
     {S::kIntegrator, "--sppm-alpha", "<a>", "SPPM progressive radius reduction alpha",
      BindClampedFloat(&R::sppmAlpha, 0.01f, 1.0f)},

     {S::kLighting, "--env", "<path>", "Environment map (.exr/.hdr)",
      BindString(&Light::envMapPath)},
     {S::kLighting, "--env-intensity", "<v>", "Environment intensity multiplier",
      BindFloat(&Light::envIntensity)},
     {S::kLighting, "--env-rot", "<deg>", "Environment azimuth rotation in degrees",
      BindFloat(&Light::envRotDeg)},
     {S::kLighting, "--env-tint", "<r,g,b>", "Environment color tint", BindVec3(&Light::envTint)},
     {S::kLighting, "--env-rot3d", "<rx,ry,rz>", "Environment 3D Euler rotation in degrees",
      BindVec3(&Light::envRotEulerDeg)},
     {S::kLighting, "--portal", "<12 floats>", "Portal light quad (4 x xyz vertices)",
      [](CliParseContext& ctx) {
          const std::vector<float> f = ParseFloatListArg(ctx.NextStr(), 12, ctx.flag);
          const pbrt::GpuPortalLight portal = pbrt::MakePortalLight(
              pbrt::Point3f(f[0], f[1], f[2]), pbrt::Point3f(f[3], f[4], f[5]),
              pbrt::Point3f(f[6], f[7], f[8]), pbrt::Point3f(f[9], f[10], f[11]));
          if (portal.area > 1e-8f) {
              ctx.opt.launch.lighting.portals.push_back(portal);
          }
      }},
     {S::kLighting, "--sky-intensity", "<v>", "Uniform sky intensity",
      BindFloat(&Light::skyIntensity)},
     {S::kLighting, "--sun-dir", "<x,y,z>", "Directional sun vector", BindVec3(&Light::sunDir)},
     {S::kLighting, "--sun-intensity", "<v>", "Directional sun intensity",
      BindFloat(&Light::sunIntensity)},
     {S::kLighting, "--sun-color", "<r,g,b>", "Directional sun color", BindVec3(&Light::sunColor)},
     {S::kLighting, "--physical-sky", "", "Enable Hillaire physical sky",
      BindFlag(&Light::physicalSky)},
     {S::kLighting, "--sun-elevation", "<deg>", "Physical sky sun elevation in degrees",
      BindSkyFloat(&Light::sunElevationDeg)},
     {S::kLighting, "--sun-azimuth", "<deg>", "Physical sky sun azimuth in degrees",
      BindSkyFloat(&Light::sunAzimuthDeg)},
     {S::kLighting, "--sky-turbidity", "<v>", "Physical sky atmospheric turbidity",
      BindSkyFloat(&Light::skyTurbidity)},
     {S::kLighting, "--sky-ground-albedo", "<r,g,b>", "Physical sky ground albedo",
      [](CliParseContext& ctx) {
          ctx.opt.launch.lighting.skyGroundAlbedo = ParseVec3Arg(ctx.NextStr(), ctx.flag);
          ctx.opt.launch.lighting.physicalSky = true;
      }},
     {S::kLighting, "--sky-ozone", "<v>", "Physical sky ozone multiplier",
      BindSkyFloat(&Light::skyOzone)},
     {S::kLighting, "--sky-aerosol", "<v>", "Physical sky aerosol multiplier",
      BindSkyFloat(&Light::skyAerosol)},
     {S::kLighting, "--sky-altitude", "<m>", "Physical sky observer altitude in meters",
      BindSkyFloat(&Light::skyAltitude)},
     {S::kLighting, "--sky-sun-radius", "<deg>", "Physical sky sun angular radius",
      BindSkyFloat(&Light::skySunRadius)},
     {S::kLighting, "--sky-sun-intensity", "<v>", "Physical sky sun disk intensity",
      BindSkyFloat(&Light::skySunIntensity)},
     {S::kLighting, "--sky-aerial-perspective", "<0|1>", "Enable aerial perspective",
      [](CliParseContext& ctx) {
          ctx.opt.launch.lighting.skyAerial = (ParseIntArg(ctx.NextStr(), ctx.flag) != 0);
          ctx.opt.launch.lighting.physicalSky = true;
      }},
     {S::kLighting, "--sky-aerial-scale", "<v>", "Aerial perspective distance scale",
      BindSkyFloat(&Light::skyAerialScale)},
     {S::kLighting, "--ies", "<path>", "Add IES photometric light profile",
      BindString(&Light::iesFile)},
     {S::kLighting, "--ies-pos", "<x,y,z>", "IES light position", BindVec3(&Light::iesPos)},
     {S::kLighting, "--ies-dir", "<x,y,z>", "IES light direction", BindVec3(&Light::iesDir)},
     {S::kLighting, "--ies-intensity", "<v>", "IES light intensity",
      BindFloat(&Light::iesIntensity)},
     {S::kLighting, "--ies-color", "<r,g,b>", "IES light color", BindVec3(&Light::iesColor)},
     {S::kLighting, "--ies-tilt", "<deg>", "IES profile tilt in degrees",
      BindFloat(&Light::iesTiltDeg)},
     {S::kLighting, "--gobo", "<path>", "Add gobo projected spotlight texture",
      BindString(&Light::goboFile)},
     {S::kLighting, "--gobo-pos", "<x,y,z>", "Gobo spotlight position", BindVec3(&Light::goboPos)},
     {S::kLighting, "--gobo-dir", "<x,y,z>", "Gobo spotlight direction", BindVec3(&Light::goboDir)},
     {S::kLighting, "--gobo-fov", "<deg>", "Gobo cone FOV in degrees",
      BindFloat(&Light::goboFovDeg)},
     {S::kLighting, "--gobo-aspect", "<a>", "Gobo aspect ratio", BindFloat(&Light::goboAspect)},
     {S::kLighting, "--gobo-roll", "<deg>", "Gobo roll in degrees", BindFloat(&Light::goboRollDeg)},
     {S::kLighting, "--gobo-intensity", "<v>", "Gobo intensity", BindFloat(&Light::goboIntensity)},
     {S::kLighting, "--gobo-color", "<r,g,b>", "Gobo color", BindVec3(&Light::goboColor)},
     {S::kLighting, "--fog-density", "<v>", "Global homogeneous fog density",
      BindFloat(&Light::fogDensity)},
     {S::kLighting, "--fog-g", "<g>", "Global fog phase anisotropy g", BindFloat(&Light::fogG)},
     {S::kLighting, "--fog-phase", "<phase>", "Global fog phase function",
      BindEnumString(pbrt::kPhaseFunctionTypeDescriptors, &Light::fogPhase)},
     {S::kLighting, "--volume", "<path>", "Heterogeneous volume (.vol/.vdb/.nvdb)",
      BindString(&Light::volumePath)},
     {S::kLighting, "--volume-density", "<v>", "Volume density multiplier",
      BindFloat(&Light::volumeDensityScale)},
     {S::kLighting, "--volume-g", "<g>", "Volume phase anisotropy g", BindFloat(&Light::volumeG)},
     {S::kLighting, "--volume-phase", "<phase>", "Volume phase function",
      BindEnumString(pbrt::kPhaseFunctionTypeDescriptors, &Light::volumePhase)},
     {S::kLighting, "--volume-phase-g2", "<g>", "Dual-HG secondary lobe g2",
      BindFloat(&Light::volumePhaseG2)},
     {S::kLighting, "--volume-phase-blend", "<b>", "Dual-HG blend weight",
      BindFloat(&Light::volumePhaseBlend)},
     {S::kLighting, "--volume-phase-alpha", "<a>", "HG-Draine alpha parameter",
      BindFloat(&Light::volumePhaseAlpha)},
     {S::kLighting, "--volume-pos", "<x,y,z>", "Volume world translation",
      BindVec3(&Light::volumePos)},
     {S::kLighting, "--volume-scale", "<s|x,y,z>", "Volume uniform or per-axis scale",
      [](CliParseContext& ctx) {
          const std::string scStr = ctx.NextStr();
          if (scStr.find(',') != std::string::npos) {
              ctx.opt.launch.lighting.volumeScale = ParseVec3Arg(scStr, ctx.flag);
          } else {
              const float u = ParseFloatArg(scStr, ctx.flag);
              ctx.opt.launch.lighting.volumeScale = pbrt::Vec3f(u, u, u);
          }
      }},
     {S::kLighting, "--volume-rot", "<rx,ry,rz>", "Volume Euler rotation in degrees",
      BindVec3(&Light::volumeRotDeg)},
     {S::kLighting, "--volume-temp-scale", "<K>", "Blackbody emission temperature scale",
      BindFloat(&Light::volumeTempScale)},
     {S::kLighting, "--volume-bb-intensity", "<v>", "Blackbody emission intensity",
      BindFloat(&Light::volumeBlackbodyIntensity)},
     {S::kLighting, "--volume-max-depth", "<N>", "Maximum volume scattering depth",
      BindMinInt(&R::volumeMaxDepth, 0)},
     {S::kLighting, "--equiangular", "<0|1>", "Enable equiangular volume sampling",
      BindBool01(&R::enableEquiangular)},
     {S::kLighting, "--sss-max-steps", "<N>", "Maximum random-walk SSS steps",
      BindMinInt(&R::sssMaxSteps, 0)},
     {S::kLighting, "--hide-env-camera", "<0|1>", "Hide environment map from primary camera rays",
      BindBool01(&Light::hideEnvCamera)},
     {S::kLighting, "--holdout-mat", "<id>", "Mark material ID as holdout matte",
      BindMaterialIdList(&Light::holdoutMaterials)},
     {S::kLighting, "--shadow-catcher-mat", "<id>", "Mark material ID as shadow catcher",
      BindMaterialIdList(&Light::shadowCatcherMaterials)},

     {S::kPost, "--denoise", "<0|1>", "Enable AI denoiser",
      [](CliParseContext& ctx) {
          ctx.opt.launch.enableDenoise = (ParseIntArg(ctx.NextStr(), ctx.flag) != 0);
          ctx.opt.hasDenoiseFlag = true;
      }},
     {S::kPost, "--denoiser", "<pref>", "Denoiser backend",
      BindEnum(pbrt::kDenoiserBackendPrefDescriptors, &L::denoiserPref)},
        {S::kPost, "--aov", "<mode>", "Display/output AOV channel",
         CliBinder(
             [](CliParseContext& ctx) {
                 ctx.opt.launch.render.aovMode =
                     ParseCliEnumStrict(pbrt::kAovViewModeDescriptors, ctx.flag, ctx.NextStr());
                 ctx.opt.launch.aovExplicit = true;
             },
             []() { return pbrt::FormatEnumCliChoices(pbrt::kAovViewModeDescriptors); })},
        {S::kPost, "--light-groups", "<0|1>", "Enable per-light-group AOV outputs",
         BindBool01(&R::enableLightGroups)},
        {S::kPost, "--cryptomatte", "<0|1>", "Enable Cryptomatte object/material IDs",
         BindBool01(&R::enableCryptomatte)},
        {S::kPost, "--lpe", "<name=expr>", "Add Light Path Expression AOV output",
         [](CliParseContext& ctx) {
             const std::string raw = ctx.NextStr();
             const size_t eq = raw.find('=');
             if (eq == std::string::npos || eq == 0u || eq + 1u >= raw.size()) {
                 std::fprintf(stderr, "Invalid --lpe '%s' (expected <name>=<expr>)\n", raw.c_str());
                 std::exit(EXIT_FAILURE);
             }
             auto& exprs = ctx.opt.launch.render.lpeExpressions;
             exprs.push_back(pbrt::LpeSpec{raw.substr(0u, eq), raw.substr(eq + 1u)});
             pbrt::GpuLpeDfa testDfa{};
             std::string lpeErr;
             if (!pbrt::CompileLpeSet(exprs, {}, &testDfa, &lpeErr)) {
                 std::fprintf(stderr, "Invalid --lpe '%s': %s\n", raw.c_str(), lpeErr.c_str());
                 std::exit(EXIT_FAILURE);
             }
         }},
        {S::kPost, "--transparent-bg", "<0|1>", "Transparent background alpha",
         BindBool01(&R::transparentBackground)},
        {S::kPost, "--tonemap", "<mode>", "Display tonemapper",
         BindEnum(pbrt::kTonemapModeDescriptors, &R::tonemap)},
        {S::kPost, "--exposure", "<ev>", "Exposure compensation in EV",
         BindFloat(&R::exposure, &Dir::exposure)},
        {S::kPost, "--bloom", "<strength>", "Bloom strength", BindFloat(&R::bloomStrength)},
        {S::kPost, "--bloom-threshold", "<v>", "Bloom luminance threshold",
         BindFloat(&R::bloomThreshold)},
        {S::kPost, "--bloom-knee", "<v>", "Bloom soft-knee [0, 1]",
         BindClampedFloat(&R::bloomKnee, 0.0f, 1.0f)},
        {S::kPost, "--bloom-radius", "<r>", "Bloom radius [0.1, 8]",
         BindClampedFloat(&R::bloomRadius, 0.1f, 8.0f)},
        {S::kPost, "--bloom-scatter", "<s>", "Bloom mip scatter [0, 1]",
         BindClampedFloat(&R::bloomScatter, 0.0f, 1.0f)},
        {S::kPost, "--bloom-bake-exr", "<0|1>", "Bake bloom into exported EXR/HDR beauty",
         BindBool01(&R::bloomBakeExr)},
        {S::kPost, "--color-space", "<cs>", "Output color space",
         BindEnum(pbrt::kColorSpaceDescriptors, &CM::outputColorSpace)},
        {S::kPost, "--agx-look", "<look>", "AgX look",
         BindEnum(pbrt::kAgXLookDescriptors, &CM::agxLook)},
        {S::kPost, "--wb-temp", "<K>", "White balance color temperature [2000, 15000]",
         BindClampedFloat(&CM::whiteBalanceTempK, 2000.0f, 15000.0f)},
        {S::kPost, "--wb-tint", "<t>", "White balance green-magenta tint [-1, 1]",
         BindClampedFloat(&CM::whiteBalanceTint, -1.0f, 1.0f)},
        {S::kPost, "--contrast", "<v>", "Color grading contrast [0.05, 10]",
         BindClampedFloat(&CM::contrast, 0.05f, 10.0f)},
        {S::kPost, "--saturation", "<v>", "Color grading saturation >= 0",
         BindMinFloat(&CM::saturation, 0.0f)},
        {S::kPost, "--lift", "<r,g,b>", "Color grading lift", BindVec3(&CM::lift)},
        {S::kPost, "--gamma", "<r,g,b>", "Color grading gamma", BindVec3(&CM::gamma)},
        {S::kPost, "--gain", "<r,g,b>", "Color grading gain", BindVec3(&CM::gain)},
        {S::kPost, "--hue-shift", "<deg>", "Color grading hue shift in degrees",
         BindFloat(&CM::hueShiftDeg)},
        {S::kPost, "--ocio-config", "<path>", "OpenColorIO config file path",
         BindString(&CM::ocioConfig)},
        {S::kPost, "--ocio-input", "<cs>", "OpenColorIO input color space",
         BindString(&CM::ocioInputSpace)},
        {S::kPost, "--ocio-display", "<disp>", "OpenColorIO display", BindString(&CM::ocioDisplay)},
        {S::kPost, "--ocio-view", "<view>", "OpenColorIO view", BindString(&CM::ocioView)},
        {S::kPost, "--ocio-look", "<look>", "OpenColorIO look", BindString(&CM::ocioLook)},
        {S::kPost, "--lut", "<path>", "3D .cube LUT file path", BindString(&CM::lutPath)},
        {S::kPost, "--lut-intensity", "<v>", "3D LUT blend intensity [0, 1]",
         BindClampedFloat(&CM::lutIntensity, 0.0f, 1.0f)},
    };
    return kSpecs;
}

void PrintHelp(const char* exeName) {
    std::printf("Momonga - CUDA/OptiX Wavefront GPU Path Tracer\n"
                "Usage: %s [options]\n",
                (exeName != nullptr && exeName[0] != '\0') ? exeName : "momonga");

    std::optional<CliSection> currentSection;
    for (const CliFlagSpec& spec : GetCliFlagTable()) {
        if (!currentSection.has_value() || *currentSection != spec.section) {
            currentSection = spec.section;
            std::printf("\n%s:\n", kCliSectionNames[static_cast<size_t>(spec.section)]);
        }
        std::string label;
        if (spec.helpLabelOverride != nullptr) {
            label = spec.helpLabelOverride;
        } else {
            label = spec.name;
            if (spec.argSpec != nullptr && spec.argSpec[0] != '\0') {
                label.push_back(' ');
                label += spec.argSpec;
            }
        }
        std::string desc = spec.help;
        if (spec.binder.choices) {
            desc += " (";
            desc += spec.binder.choices();
            desc.push_back(')');
        }
        std::printf("  %-30s %s\n", label.c_str(), desc.c_str());
    }
}

const CliFlagSpec* FindCliFlag(std::string_view arg) {
    for (const CliFlagSpec& spec : GetCliFlagTable()) {
        if (arg == spec.name || (spec.alias != nullptr && arg == spec.alias)) {
            return &spec;
        }
    }
    return nullptr;
}

CliOptions ParseArgs(int argc, char** argv, CliExplicitFlags* cliSet = nullptr) {
    CliOptions opt;
    CliExplicitFlags explicitFlags;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (const CliFlagSpec* spec = FindCliFlag(arg); spec != nullptr) {
            CliParseContext ctx{opt, explicitFlags, argc, argv, i, argv[i]};
            spec->binder.parse(ctx);
            continue;
        }
        if (arg.size() >= 4u && arg.substr(arg.size() - 4u) == ".exr") {
            std::fprintf(stderr,
                         "Unknown or unexpected CLI argument '%s' (note: --exr-multilayer is "
                         "a boolean flag; pass --exr <path.exr> --exr-multilayer)\n",
                         argv[i]);
        } else {
            std::fprintf(stderr,
                         "Unknown or unexpected CLI argument '%s' (run with --help for usage)\n",
                         argv[i]);
        }
        std::exit(EXIT_FAILURE);
    }
    if (cliSet != nullptr) {
        *cliSet = explicitFlags;
    }
    return opt;
}

int RunHeadless(const CliOptions& opt, const CliExplicitFlags& cliSet) {
    const pbrt::LaunchOptions& lo = opt.launch;
    const pbrt::IntrospectionOptions& intro = lo.introspection;

    if (intro.DumpToStdout() && intro.ProbeToStdout()) {
        std::fprintf(stderr,
                     "Cannot emit both --dump-scene-summary and --probe-pixel JSON to stdout "
                     "simultaneously; pass a file path to --dump-scene-summary or --probe-out.\n");
        return 1;
    }

    const pbrt::SceneSessionLoadParams loadParams = pbrt::ToSceneSessionLoadParams(lo, false);

    std::vector<std::string> textureLoadWarnings;
    pbrt::PreparedSceneSession prepared;
    {
        pbrt::ScopedTextureWarningCollector warnCollector(&textureLoadWarnings);
        if (!pbrt::LoadAndPrepareScene(loadParams, &prepared)) {
            return 1;
        }
    }

    pbrt::SceneData& sceneData = prepared.scene;
    const pbrt::CameraParams& cam = sceneData.ActiveCamera();
    const uint32_t renderWidth = prepared.renderWidth;
    const uint32_t renderHeight = prepared.renderHeight;
    const pbrt::SceneRenderDirectives& dir = sceneData.renderDirectives;

    if (intro.probePixel.has_value()) {
        std::string boundsErr;
        if (!pbrt::ValidatePixelCoordBounds(*intro.probePixel, renderWidth, renderHeight,
                                            &boundsErr)) {
            std::fprintf(stderr, "Invalid --probe-pixel: %s\n", boundsErr.c_str());
            return 1;
        }
    }

    if (intro.dumpSceneSummaryPath.has_value()) {
        pbrt::SceneSummaryOptions sumOpts;
        if (!lo.sceneFiles.empty()) {
            for (size_t i = 0u; i < lo.sceneFiles.size(); ++i) {
                if (i > 0u) sumOpts.sourceLabel += ", ";
                sumOpts.sourceLabel += lo.sceneFiles[i];
            }
        } else {
            sumOpts.sourceLabel =
                std::string("builtin:") +
                pbrt::EnumCliName(pbrt::kBuiltinSceneDescriptors, lo.initialScene);
        }
        sumOpts.renderWidth = renderWidth;
        sumOpts.renderHeight = renderHeight;
        sumOpts.loadWarnings = textureLoadWarnings;

        const std::string summaryJson = pbrt::BuildSceneSummaryJson(sceneData, sumOpts);
        std::string writeErr;
        if (!pbrt::WriteJsonOutput(*intro.dumpSceneSummaryPath, summaryJson, &writeErr)) {
            std::fprintf(stderr, "[SceneSummary] %s\n", writeErr.c_str());
            return 1;
        }
        const bool continueToRender =
            cliSet.outputPng || cliSet.outputExr || opt.benchmark || intro.probePixel.has_value();
        if (!continueToRender) {
            return 0;
        }
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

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

    pbrt::RenderSettings settings = pbrt::ResolveInitialRenderSettings(lo, &dir);
    settings.targetSpp = effSpp;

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

    if (intro.probePixel.has_value()) {
        pbrt::PixelProbeResult filmProbe{};
        if (!integrator.ProbeFilmPixel(intro.probePixel->x, intro.probePixel->y, hasDenoised,
                                       &filmProbe)) {
            std::fprintf(stderr, "[Probe] Failed to read film pixel (%u,%u)\n", intro.probePixel->x,
                         intro.probePixel->y);
            return 1;
        }
        pbrt::PixelPathTraceResult pathTrace{};
        if (!integrator.ProbePixelPath(sceneRes, cam, settings, intro.probePixel->x,
                                       intro.probePixel->y, &pathTrace)) {
            std::fprintf(stderr, "[Probe] Failed to trace pixel path (%u,%u)\n",
                         intro.probePixel->x, intro.probePixel->y);
            return 1;
        }
        pbrt::PixelProbeJsonMetadata probeMeta;
        probeMeta.sceneName = sceneData.name;
        probeMeta.backendName = sceneRes.BackendName();
        probeMeta.width = renderWidth;
        probeMeta.height = renderHeight;
        probeMeta.spp = reportedSpp;

        const std::string probeJson = pbrt::BuildPixelProbeJson(filmProbe, pathTrace, probeMeta);
        std::string writeErr;
        if (!pbrt::WriteJsonOutput(intro.probeOutPath, probeJson, &writeErr)) {
            std::fprintf(stderr, "[Probe] %s\n", writeErr.c_str());
            return 1;
        }
    }

    const pbrt::ExrWriteOptions exrOpts = pbrt::ResolveFilmExrOptions(
        lo.exrOptions, settings, opt.exrMultilayer, integrator.Film().passBuffers.HasAlpha());
    const pbrt::ExrMetadata exrMeta = pbrt::BuildFilmExrMetadata(
        cam, renderWidth, renderHeight, sceneData.name, sceneRes.BackendName(), denoiseBackend,
        settings, reportedSpp, static_cast<float>(totalGpuMs), exrOpts.bakeBloom);

    const bool writePrimaryImage = !intro.probePixel.has_value() || cliSet.outputPng;
    if (writePrimaryImage &&
        !pbrt::ExportFilmImage(effPng, integrator, renderWidth, renderHeight, settings, hasDenoised,
                               exrOpts, &exrMeta, lo.png16, lo.jpegQuality)) {
        return 1;
    }

    if (!effExr.empty() && !pbrt::ExportFilmExr(effExr, integrator, renderWidth, renderHeight,
                                                settings, hasDenoised, exrOpts, &exrMeta)) {
        return 1;
    }

    FILE* const logStream = (intro.DumpToStdout() || intro.ProbeToStdout()) ? stderr : stdout;
    if (opt.benchmark) {
        std::fprintf(logStream,
                     "[Benchmark] warmup=%u trials=%u | mean=%.2f ms median=%.2f ms p95=%.2f ms "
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
    std::fprintf(
        logStream,
        "[%s] GPU=%s | Backend=%s | %ux%u @ %u spp | Accel: %u nodes, %u tris, depth %u (build "
        "%.2f ms) | "
        "Lights: %u (+%u punctual) | Tex: %u (%.1f MB) | Env: %s | Rays: %llu in %.2f ms "
        "(%.2f Mrays/s) | Denoise: %s (%.2f ms) -> %s\n",
        sceneData.name.c_str(), prop.name, sceneRes.BackendName(), renderWidth, renderHeight,
        reportedSpp, bStats.nodeCount, bStats.triCount, bStats.maxDepth, bStats.buildTimeMs,
        sceneRes.LightCount(), sceneRes.PunctualLightCount(), sceneRes.TextureCount(), texMb,
        sceneRes.HasEnvMap() ? "HDR" : "None", static_cast<unsigned long long>(totalRays),
        totalGpuMs, mraysPerSec, denoiseBackend.c_str(), denoiseMs,
        writePrimaryImage ? effPng.c_str() : "(none)");
    if (settings.maxRenderTimeSec > 0.0f && !opt.benchmark) {
        if (effSpp > 0u) {
            std::fprintf(logStream,
                         "[MaxTime] budget=%.2fs elapsed=%.2fs | completed=%u/%u spp%s\n",
                         static_cast<double>(settings.maxRenderTimeSec), maxTimeElapsedSec,
                         completedSpp, effSpp, maxTimeTriggered ? " [time-limit]" : "");
        } else {
            std::fprintf(logStream,
                         "[MaxTime] budget=%.2fs elapsed=%.2fs | completed=%u/inf spp%s\n",
                         static_cast<double>(settings.maxRenderTimeSec), maxTimeElapsedSec,
                         completedSpp, maxTimeTriggered ? " [time-limit]" : "");
        }
    }
    if (settings.adaptiveThreshold > 0.0f && st.totalPixels > 0u) {
        double convPct =
            100.0 * static_cast<double>(st.convergedPixels) / static_cast<double>(st.totalPixels);
        std::fprintf(logStream,
                     "[Adaptive] threshold=%.4f minSpp=%u | completed=%u/%u passes | "
                     "converged=%.1f%% (%u/%u)%s\n",
                     settings.adaptiveThreshold, settings.adaptiveMinSpp, st.completedSamples,
                     effSpp, convPct, st.convergedPixels, st.totalPixels,
                     st.allConverged ? " [early-exit]" : "");
    }
    if (sceneRes.IsTwoLevel()) {
        std::fprintf(logStream, "[TLAS] instances=%u uniqueTris=%u effectiveTris=%u sortRays=%s\n",
                     sceneRes.InstanceCount(), sceneRes.UniqueTriCount(), bStats.triCount,
                     settings.sortRays ? "on" : "off");
    }

    return 0;
}

} // namespace

int main(int argc, char** argv) try {
    CliExplicitFlags cliSet;
    CliOptions opt = ParseArgs(argc, argv, &cliSet);
    if (opt.headless || opt.benchmark || opt.launch.introspection.HasAny()) {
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
