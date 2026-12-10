#include "test_harness.hpp"

int main(int argc, char** argv) {
    using namespace pbrt_tests;

    TestRunner runner;
    runner.ParseArgs(argc, argv);

    // Math, sampling, BVH/LightBVH, and scene loader host tests
    runner.Run("TestFrameAndOffsetOrigin", TestFrameAndOffsetOrigin);
    runner.Run("TestWatertightSharedEdge", TestWatertightSharedEdge);
    runner.Run("TestLightBVHNormalization", TestLightBVHNormalization);
    runner.Run("TestEnvMapNormalization", TestEnvMapNormalization);
    runner.Run("TestLightBVH64BitTrail", TestLightBVH64BitTrail);
    runner.Run("TestGltfInstancingAndMirroredWinding", TestGltfInstancingAndMirroredWinding);
    runner.Run("TestOctEncodingAndCompactQueues", TestOctEncodingAndCompactQueues);
    runner.Run("TestPhase5ZSobol64DimBlueNoise", TestPhase5ZSobol64DimBlueNoise);
    runner.Run("TestPhase6UsdaMtlxProceduralAndPbrtV4", TestPhase6UsdaMtlxProceduralAndPbrtV4);
    runner.Run("TestNegativeAndExtendedLoaders", TestNegativeAndExtendedLoaders);
    runner.Run("OracleP0_ZSobolNo256Periodicity", OracleP0_ZSobolNo256Periodicity);
    runner.Run("OracleP0_PbrtFocusDistanceAndMtlxSubsurface",
               OracleP0_PbrtFocusDistanceAndMtlxSubsurface);

    // BSDF, EON, F82, LTC sheen, dielectric MS, and Uber-material host tests
    runner.Run("TestGGXWhiteFurnace", TestGGXWhiteFurnace);
    runner.Run("TestAnisotropicGGXAndSubstrate", TestAnisotropicGGXAndSubstrate);
    runner.Run("TestRoughGlassEnteringAndExiting", TestRoughGlassEnteringAndExiting);
    runner.Run("TestTranslucentBSDF", TestTranslucentBSDF);
    runner.Run("TestPhase1MultiScatterWhiteFurnace", TestPhase1MultiScatterWhiteFurnace);
    runner.Run("TestBSDFWhiteFurnaceAndPdfConsistency", TestBSDFWhiteFurnaceAndPdfConsistency);
    runner.Run("OracleP0_ThinFilmRgbInterference", OracleP0_ThinFilmRgbInterference);
    runner.Run("OracleP0_PrincipledAndPlasticWhiteFurnace",
               OracleP0_PrincipledAndPlasticWhiteFurnace);
    runner.Run("OracleP0_HairBSDFSymmetryAndPdfConsistency",
               OracleP0_HairBSDFSymmetryAndPdfConsistency);
    runner.Run("TestP21BsdfHostOracles", TestP21BsdfHostOracles);
    runner.Run("TestBsdfMatrixOracle", TestBsdfMatrixOracle);
    runner.Run("TestP22Slice1PolarizedThinFilmOracle", TestP22Slice1PolarizedThinFilmOracle);
    runner.Run("TestP22Slice2HairBsdfOracle", TestP22Slice2HairBsdfOracle);
    runner.Run("TestP22Slice3LayeredBsdfOracle", TestP22Slice3LayeredBsdfOracle);
    runner.Run("TestP22Slice4SssOracle", TestP22Slice4SssOracle);

    return runner.PrintSummaryAndExitCode();
}
