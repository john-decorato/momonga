#pragma once

#include <cstdio>
#include <string>
#include <utility>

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

struct TestRunner {
    bool strictOracles = false;
    std::string filter;
    int passed = 0;
    int failed = 0;
    int xfailed = 0;
    int xpassed = 0;

    void ParseArgs(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--strict-oracles") {
                strictOracles = true;
            } else if (arg == "--filter" && i + 1 < argc) {
                filter = argv[++i];
            }
        }
    }

    bool MatchesFilter(const char* name) const {
        return filter.empty() || std::string(name).find(filter) != std::string::npos;
    }

    void Run(const char* name, bool (*fn)()) {
        if (!MatchesFilter(name)) return;
        if (fn()) {
            ++passed;
        } else {
            ++failed;
        }
    }

    int PrintSummaryAndExitCode() const {
        std::printf("Summary: passed=%d, xfailed=%d, xpassed=%d, failed=%d\n", passed, xfailed,
                    xpassed, failed);
        if (failed == 0 && xpassed == 0) {
            std::printf("All tests passed!\n");
            return 0;
        }
        return 1;
    }
};

// Pure-host BSDF & material tests (tests/test_bsdf_host.cpp)
bool TestGGXWhiteFurnace();
bool TestAnisotropicGGXAndSubstrate();
bool TestRoughGlassEnteringAndExiting();
bool TestTranslucentBSDF();
bool TestPhase1MultiScatterWhiteFurnace();
bool TestBSDFWhiteFurnaceAndPdfConsistency();
bool OracleP0_ThinFilmRgbInterference();
bool OracleP0_PrincipledAndPlasticWhiteFurnace();
bool OracleP0_HairBSDFSymmetryAndPdfConsistency();
bool RunP21HostBsdfChecks(float* glassEnterOut = nullptr, float* glassExitOut = nullptr);
bool TestP21BsdfHostOracles();
bool TestBsdfMatrixOracle();
bool TestP22Slice1PolarizedThinFilmOracle();
bool TestP22Slice2HairBsdfOracle();
bool TestP22Slice3LayeredBsdfOracle();
bool TestP22Slice4SssOracle();

// Pure-host math, sampling, LUT, and scene-loader tests (tests/test_math_loaders_host.cpp)
bool TestFrameAndOffsetOrigin();
bool TestWatertightSharedEdge();
bool TestLightBVHNormalization();
bool TestEnvMapNormalization();
bool TestLightBVH64BitTrail();
bool TestGltfInstancingAndMirroredWinding();
bool TestOctEncodingAndCompactQueues();
bool TestPhase5ZSobol64DimBlueNoise();
bool TestPhase6UsdaMtlxProceduralAndPbrtV4();
bool TestNegativeAndExtendedLoaders();
bool OracleP0_ZSobolNo256Periodicity();
bool OracleP0_PbrtFocusDistanceAndMtlxSubsurface();

} // namespace pbrt_tests
