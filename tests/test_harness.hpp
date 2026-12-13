#pragma once

#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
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

struct TestTimingRecord {
    std::string name;
    double elapsedMs = 0.0;
    bool passed = false;
};

struct TestRunner {
    std::string filter;
    std::string timingsJsonPath;
    int passed = 0;
    int failed = 0;
    int skippedByFilter = 0;
    bool invalidArgs = false;
    std::vector<TestTimingRecord> timings;

    void ParseArgs(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--filter" && i + 1 < argc) {
                filter = argv[++i];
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

    void Run(const char* name, bool (*fn)()) {
        if (invalidArgs) {
            return;
        }
        if (!MatchesFilter(name)) {
            ++skippedByFilter;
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

    void WriteTimingsJson() const {
        if (timingsJsonPath.empty()) return;
        std::ofstream ofs(timingsJsonPath);
        if (!ofs) return;
        ofs << "[\n";
        for (size_t i = 0; i < timings.size(); ++i) {
            const auto& r = timings[i];
            ofs << "  {\"name\": \"" << r.name << "\", \"elapsed_ms\": " << r.elapsedMs
                << ", \"passed\": " << (r.passed ? "true" : "false") << "}"
                << (i + 1 < timings.size() ? "," : "") << "\n";
        }
        ofs << "]\n";
    }

    int PrintSummaryAndExitCode() const {
        if (invalidArgs) {
            return 2;
        }
        WriteTimingsJson();
        std::printf("Summary: passed=%d, failed=%d, filtered_out=%d\n", passed, failed,
                    skippedByFilter);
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

// Pure-host math, sampling, LUT, lights, guiding/SMS tests (tests/test_math_loaders_host.cpp)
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

// GPU scene, acceleration, OptiX, volumes, AOV, and denoiser tests (tests/test_gpu_scene_accel.cpp)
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

// GPU integrator, ReSTIR, spectral, guiding/SMS, QMC, and BSDF/SSS oracles
// (tests/test_gpu_integrators.cpp)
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

} // namespace pbrt_tests
