#pragma once

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#define TEST_ASSERT(cond, msg)                                                                     \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

namespace pbrt_tests {

const std::string& TestSourceDir();

struct TempFileGuard {
    std::string path;
    explicit TempFileGuard(std::string p) : path(std::move(p)) {}
    ~TempFileGuard() {
        if (!path.empty()) {
            std::remove(path.c_str());
        }
    }
    TempFileGuard(const TempFileGuard&) = delete;
    TempFileGuard& operator=(const TempFileGuard&) = delete;
};

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(std::filesystem::path p, bool cleanBeforeCreate = true)
        : dir(std::move(p)) {
        std::error_code ec;
        if (cleanBeforeCreate) {
            std::filesystem::remove_all(dir, ec);
        }
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }
    TempDirGuard(const TempDirGuard&) = delete;
    TempDirGuard& operator=(const TempDirGuard&) = delete;
};

inline bool WriteBinaryFile(const std::filesystem::path& path, const void* data, size_t size) {
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    if (size > 0u) {
        ofs.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
    }
    return ofs.good();
}

inline bool WriteBinaryFile(const std::filesystem::path& path, const std::vector<uint8_t>& bytes) {
    return WriteBinaryFile(path, bytes.data(), bytes.size());
}

inline bool WriteTextFile(const std::filesystem::path& path, const std::string& content) {
    return WriteBinaryFile(path, content.data(), content.size());
}

inline bool Near(float a, float b, float eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

template <typename T>
inline bool NearVec(const T& a, const std::type_identity_t<T>& b, float eps = 1e-4f) {
    return Near(a.x, b.x, eps) && Near(a.y, b.y, eps) && Near(a.z, b.z, eps);
}

template <typename T>
inline bool NearPt(const T& a, const std::type_identity_t<T>& b, float eps = 1e-4f) {
    return Near(a.x, b.x, eps) && Near(a.y, b.y, eps) && Near(a.z, b.z, eps);
}

template <typename T>
inline bool NearVec2(const T& a, const std::type_identity_t<T>& b, float eps = 1e-4f) {
    return Near(a.x, b.x, eps) && Near(a.y, b.y, eps);
}

struct TestTimingRecord {
    std::string name;
    double elapsedMs = 0.0;
    bool passed = false;
};

struct ListedTestRecord {
    std::string name;
    bool sanitized = false;
};

inline std::string EscapeJsonString(const std::string& input) {
    std::string out;
    out.reserve(input.size());
    for (const char ch : input) {
        switch (ch) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            out.push_back(ch);
            break;
        }
    }
    return out;
}

struct TestRunner {
    enum class ListMode : uint8_t { kNone = 0, kText = 1, kJson = 2 };

    std::string filter;
    std::string timingsJsonPath;
    bool sanitizerSuiteOnly = false;
    ListMode listMode = ListMode::kNone;
    int passed = 0;
    int failed = 0;
    int skippedByFilter = 0;
    int skippedBySuite = 0;
    bool invalidArgs = false;
    std::vector<TestTimingRecord> timings;
    std::vector<ListedTestRecord> listedTests;

    bool IsListMode() const { return listMode != ListMode::kNone; }

    void ParseArgs(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--filter" && i + 1 < argc) {
                filter = argv[++i];
            } else if (arg == "--sanitizer-suite") {
                sanitizerSuiteOnly = true;
            } else if (arg == "--list") {
                listMode = ListMode::kText;
            } else if (arg == "--list-json") {
                listMode = ListMode::kJson;
            } else if (arg == "--timings-json" && i + 1 < argc) {
                timingsJsonPath = argv[++i];
            } else {
                std::fprintf(stderr, "FAIL: unrecognized test runner argument '%s'\n", arg.c_str());
                invalidArgs = true;
            }
        }
    }

    bool MatchesFilter(const char* name) const {
        return filter.empty() || std::string(name).find(filter) != std::string::npos;
    }

    void RunImpl(const char* name, bool (*fn)(), bool inSanitizerSuite) {
        if (invalidArgs) {
            return;
        }
        if (sanitizerSuiteOnly && !inSanitizerSuite) {
            ++skippedBySuite;
            return;
        }
        if (!MatchesFilter(name)) {
            ++skippedByFilter;
            return;
        }
        if (IsListMode()) {
            listedTests.push_back({name, inSanitizerSuite});
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = fn();
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        timings.push_back({name, ms, ok});
        std::printf("  [TIME] %s: %.2f ms\n", name, ms);
        std::fflush(stdout);
        if (ok) {
            ++passed;
        } else {
            ++failed;
        }
    }

    void Run(const char* name, bool (*fn)()) { RunImpl(name, fn, false); }

    void RunSanitized(const char* name, bool (*fn)()) { RunImpl(name, fn, true); }

    void PrintListedTests() const {
        if (listMode == ListMode::kJson) {
            std::printf("[\n");
            for (size_t i = 0; i < listedTests.size(); ++i) {
                const auto& r = listedTests[i];
                const std::string escaped = EscapeJsonString(r.name);
                std::printf("  {\"name\": \"%s\", \"sanitized\": %s}%s\n", escaped.c_str(),
                            r.sanitized ? "true" : "false",
                            (i + 1 < listedTests.size()) ? "," : "");
            }
            std::printf("]\n");
        } else {
            for (const auto& r : listedTests) {
                if (r.sanitized) {
                    std::printf("%s [sanitizer]\n", r.name.c_str());
                } else {
                    std::printf("%s\n", r.name.c_str());
                }
            }
        }
        std::fflush(stdout);
    }

    void WriteTimingsJson() const {
        if (timingsJsonPath.empty()) return;
        std::ofstream ofs(timingsJsonPath);
        if (!ofs) return;
        ofs << "[\n";
        for (size_t i = 0; i < timings.size(); ++i) {
            const auto& r = timings[i];
            ofs << "  {\"name\": \"" << EscapeJsonString(r.name)
                << "\", \"elapsed_ms\": " << r.elapsedMs
                << ", \"passed\": " << (r.passed ? "true" : "false") << "}"
                << (i + 1 < timings.size() ? "," : "") << "\n";
        }
        ofs << "]\n";
    }

    int PrintSummaryAndExitCode() const {
        if (invalidArgs) {
            return 2;
        }
        if (IsListMode()) {
            PrintListedTests();
            return 0;
        }
        WriteTimingsJson();
        const int filteredOut = skippedByFilter + skippedBySuite;
        std::printf("Summary: passed=%d, failed=%d, filtered_out=%d\n", passed, failed,
                    filteredOut);
        std::fflush(stdout);
        if (passed + failed == 0) {
            std::fprintf(stderr, "FAIL: 0 tests executed.\n");
            return 1;
        }
        if (failed != 0) {
            return 1;
        }
        if (!filter.empty() || skippedByFilter > 0) {
            std::fprintf(stderr,
                         "INCOMPLETE: --filter skipped %d test(s); full suite required for pass.\n",
                         skippedByFilter);
            return 2;
        }
        std::printf("All tests passed!\n");
        return 0;
    }
};

// Pure-host BSDF & material tests (tests/test_bsdf_host.cpp)
bool TestBsdfMatrixOracle();
bool TestP22Slice1PolarizedThinFilmOracle();
bool TestP22Slice2HairBsdfOracle();
bool TestP22Slice3LayeredBsdfOracle();
bool TestP22Slice4SssOracle();

bool TestSurfaceClosureParityOracle();
bool TestSurfaceClosureSpectralOracle();
bool TestWaveA4RestirClosureClassificationHost();
bool TestWaveA5ClosureRoughnessPartitionHost();

// Pure-host math, sampling, lights, media, optics, accel, and texture tests
// (test_core_math_host.cpp, test_lights_media_host.cpp, test_optics_passes_host.cpp,
//  test_geometry_accel_host.cpp, test_textures_proc_host.cpp)
bool TestFrameAndOffsetOrigin();
bool TestWatertightSharedEdge();
bool TestLightBVHNormalization();
bool TestEnvMapNormalization();
bool TestSamplingFiltersCameraAndAnimHost();
bool TestSpectralLightsGuidingAndSmsHost();
bool TestP23LightBvhAndAnalyticHost();
bool TestP23IesGoboAndLoadersHost();
bool TestP23EnvPortalsAndHillaireSkyHost();
bool TestP24VolumeFormatsAndSparseBricks();
bool TestP24MediumStackAndInterfaceHost();
bool TestP24PhasePlanckAndEquiangularHost();
bool TestP25LensParserFocusAndExitPupilHost();
bool TestP25SlerpMotionAndStbvhHost();
bool TestP25RayDifferentialsHost();
bool TestP31MergeAutoFrameAndMicroTriOracle();
bool TestP31ExtraPrimMathAndBvhOracle();
bool TestP31HierarchyAndInstanceMasksHostOracle();
bool TestP31SubdivDisplaceAndLoadersOracle();
bool TestP31AnimSkinningAndPointersHostOracle();
bool TestImageDecodeAndSceneTextureCacheHost();
bool TestP32TextureFormatsAndDdsHost();
bool TestP32ProceduralGraphHost();
bool TestP32LoaderProceduralAndTextureWiringHost();
bool TestP33GltfParityHost();
bool TestP33PbrtParityHost();
bool TestP33MtlxParityHost();
bool TestP33UsdParityHost();
bool TestP33MeshFormatsParityHost();
bool TestP41RenderControlsHost();
bool TestP41HoldoutCatcherLinkHost();
bool TestP41LpeLightGroupCryptoHost();
bool TestP41SppmMathAndCliHost();
bool TestP52CoreMathAndStrongTypesHost();
bool TestP52TransformAndAnimatedTransformHost();
bool TestP52MemoryArenaHardeningHost();

// Pure-host color spaces, grading, AgX looks, OpenColorIO, and Image I/O tests
// (tests/test_p42_color_io_host.cpp)
bool TestP42ColorSpacesGradingAndOcioHost();
bool TestP42ImageIoFormatsAndExrHost();

bool TestP43BenchmarkAndCliOverridesHost();
bool TestP43ViewportUxHost();

// GPU scene, acceleration, OptiX, volumes, motion, geometry, and texture tests
// (test_gpu_accel_optix.cpp, test_gpu_media_motion.cpp, test_gpu_geometry_anim.cpp,
//  test_gpu_textures_loaders.cpp)
bool TestCWBVHOracleAllScenes();
bool TestAlphaMaskTraversalAndShadows();
bool TestOptixBackendOracle();
bool TestPhase3HomogeneousMediumBeerLambert();
bool TestNestedDielectricsAndOptixVolumesParity();
bool TestP1AovHitSampleNormalization();
bool TestP1TemporalAndTiledOptixDenoiser();
bool TestP12OptixMotionBlurAndRefitParity();
bool TestP12OptixHardwareCurvesAndSpheresParity();
bool TestP12BvhCacheTwoLevelRefitAndFingerprint();
bool TestP24SparseVolumeTransformsAndInstancing();
bool TestP24MeshBoundedMediaAndNestedDielectricsOracle();
bool TestP25MotionBlurSlerpMultiKeyAndParityOracle();
bool TestP31ExtraPrimsAndVolScatterOracle();
bool TestP31InstancingMasksOverridesAndGpuBvhOracle();
bool TestP31SubdivDisplaceGpuRenderOracle();
bool TestP31GpuSkinningAndAnimatedLightsOracle();
bool TestP32TextureFilteringToksvigUdimOracle();
bool TestP32ProceduralGraphGpuOracle();
bool TestP32LoaderProceduralRenderGpuOracle();
bool TestP33SceneLoadersRenderGpuOracle();
bool TestP52DeviceMathAndTransformKernel();
bool TestP52AsyncDeviceBufferAndPinnedGpu();

// GPU integrator, ReSTIR, spectral, guiding/SMS, SPPM, post/CLI, and closure oracles
// (test_gpu_sampling_bsdf.cpp, test_gpu_lights_media_optics.cpp, test_gpu_passes_sppm.cpp,
//  test_gpu_post_cli.cpp, test_gpu_closures.cpp)
bool TestP13RestirDiHardeningParity();
bool TestP13RestirGiOverhaulAndTiersE2E();
bool TestP14SpectralHWSSAndRgb2SpecOracle();
bool TestP15PathGuidingAndSmsProductionOracle();
bool TestP16QmcFiltersAndAdaptiveOracle();
bool TestGpuBsdfSpectralMatrixOracle();
bool TestP22Slice4SssGpuOracle();
bool TestP22LayeredMultiSppConvergenceOracle();
bool TestP23UnifiedLightAndAnalyticOracle();
bool TestP23IesAndGoboGpuOracle();
bool TestP23EnvPortalsAndHillaireSkyGpuOracle();
bool TestP24VolumetricTransportOracles();
bool TestP25RealisticCameraAndModesGpuOracle();
bool TestP25RayDiffAndAnisoTex2DGradGpuOracle();
bool TestP41CropBounceRegVisGpuOracle();
bool TestP41HoldoutCatcherLinkingGpuOracle();
bool TestP41LpeLightGroupsCryptomatteGpuOracle();
bool TestP41SppmSdsCausticsGpuOracle();
bool TestP42BloomColorMgmtAndAlphaGpuOracle();
bool TestP42ExportPipelineGpuOracle();
bool TestP43CliFlagsAndAovRenderOracle();
bool TestP43LiveSceneUpdatesAndPixelProbeGpuOracle();
bool TestWaveA2ClosureStage1GpuOracle();
bool TestWaveA3ClosurePathAndSidecarsGpuOracle();
bool TestWaveA4RestirClosureGpuOracle();
bool TestWaveA4RestirBugFixesGpuOracle();
bool TestWaveA5SppmClosureGpuOracle();

} // namespace pbrt_tests
