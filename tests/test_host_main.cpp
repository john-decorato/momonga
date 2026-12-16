#include "test_main_common.hpp"

namespace {

using namespace pbrt_tests;

void RegisterHostCoreAndLightingTests(TestRunner& runner) {
    runner.Run("TestFrameAndOffsetOrigin", TestFrameAndOffsetOrigin);
    runner.Run("TestWatertightSharedEdge", TestWatertightSharedEdge);
    runner.Run("TestLightBVHNormalization", TestLightBVHNormalization);
    runner.Run("TestEnvMapNormalization", TestEnvMapNormalization);
    runner.Run("TestSamplingFiltersCameraAndAnimHost", TestSamplingFiltersCameraAndAnimHost);
    runner.Run("TestSpectralLightsGuidingAndSmsHost", TestSpectralLightsGuidingAndSmsHost);
    runner.Run("TestP23LightBvhAndAnalyticHost", TestP23LightBvhAndAnalyticHost);
    runner.Run("TestP23IesGoboAndLoadersHost", TestP23IesGoboAndLoadersHost);
    runner.Run("TestP23EnvPortalsAndHillaireSkyHost", TestP23EnvPortalsAndHillaireSkyHost);
}

void RegisterHostMediaAndOpticsTests(TestRunner& runner) {
    runner.Run("TestP24VolumeFormatsAndSparseBricks", TestP24VolumeFormatsAndSparseBricks);
    runner.Run("TestP24MediumStackAndInterfaceHost", TestP24MediumStackAndInterfaceHost);
    runner.Run("TestP24PhasePlanckAndEquiangularHost", TestP24PhasePlanckAndEquiangularHost);
    runner.Run("TestP25LensParserFocusAndExitPupilHost", TestP25LensParserFocusAndExitPupilHost);
    runner.Run("TestP25SlerpMotionAndStbvhHost", TestP25SlerpMotionAndStbvhHost);
    runner.Run("TestP25RayDifferentialsHost", TestP25RayDifferentialsHost);
}

void RegisterHostGeometryAndTextureTests(TestRunner& runner) {
    runner.Run("TestP31MergeAutoFrameAndMicroTriOracle", TestP31MergeAutoFrameAndMicroTriOracle);
    runner.Run("TestP31ExtraPrimMathAndBvhOracle", TestP31ExtraPrimMathAndBvhOracle);
    runner.Run("TestP31HierarchyAndInstanceMasksHostOracle",
               TestP31HierarchyAndInstanceMasksHostOracle);
    runner.Run("TestP31SubdivDisplaceAndLoadersOracle", TestP31SubdivDisplaceAndLoadersOracle);
    runner.Run("TestP31AnimSkinningAndPointersHostOracle",
               TestP31AnimSkinningAndPointersHostOracle);
    runner.Run("TestImageDecodeAndSceneTextureCacheHost", TestImageDecodeAndSceneTextureCacheHost);
    runner.Run("TestP32TextureFormatsAndDdsHost", TestP32TextureFormatsAndDdsHost);
    runner.Run("TestP32ProceduralGraphHost", TestP32ProceduralGraphHost);
    runner.Run("TestP32LoaderProceduralAndTextureWiringHost",
               TestP32LoaderProceduralAndTextureWiringHost);
}

void RegisterHostSceneLoaderTests(TestRunner& runner) {
    runner.Run("TestP33GltfParityHost", TestP33GltfParityHost);
    runner.Run("TestP33PbrtParityHost", TestP33PbrtParityHost);
    runner.Run("TestP33MtlxParityHost", TestP33MtlxParityHost);
    runner.Run("TestP33UsdParityHost", TestP33UsdParityHost);
    runner.Run("TestP33MeshFormatsParityHost", TestP33MeshFormatsParityHost);
}

void RegisterHostPassesAndCoreTypesTests(TestRunner& runner) {
    runner.Run("TestP41RenderControlsHost", TestP41RenderControlsHost);
    runner.Run("TestP41HoldoutCatcherLinkHost", TestP41HoldoutCatcherLinkHost);
    runner.Run("TestP41LpeLightGroupCryptoHost", TestP41LpeLightGroupCryptoHost);
    runner.Run("TestP41SppmMathAndCliHost", TestP41SppmMathAndCliHost);
    runner.Run("TestP52CoreMathAndStrongTypesHost", TestP52CoreMathAndStrongTypesHost);
    runner.Run("TestP52TransformAndAnimatedTransformHost",
               TestP52TransformAndAnimatedTransformHost);
    runner.Run("TestP52MemoryArenaHardeningHost", TestP52MemoryArenaHardeningHost);
}

void RegisterHostColorCliAndBsdfTests(TestRunner& runner) {
    runner.Run("TestP42ColorSpacesGradingAndOcioHost", TestP42ColorSpacesGradingAndOcioHost);
    runner.Run("TestP42ImageIoFormatsAndExrHost", TestP42ImageIoFormatsAndExrHost);
    runner.Run("TestP43BenchmarkAndCliOverridesHost", TestP43BenchmarkAndCliOverridesHost);
    runner.Run("TestP43ViewportUxHost", TestP43ViewportUxHost);
    runner.Run("TestBsdfMatrixOracle", TestBsdfMatrixOracle);
    runner.Run("TestP22Slice1PolarizedThinFilmOracle", TestP22Slice1PolarizedThinFilmOracle);
    runner.Run("TestP22Slice2HairBsdfOracle", TestP22Slice2HairBsdfOracle);
    runner.Run("TestP22Slice3LayeredBsdfOracle", TestP22Slice3LayeredBsdfOracle);
    runner.Run("TestP22Slice4SssOracle", TestP22Slice4SssOracle);
    runner.Run("TestSurfaceClosureParityOracle", TestSurfaceClosureParityOracle);
    runner.Run("TestSurfaceClosureSpectralOracle", TestSurfaceClosureSpectralOracle);
    runner.Run("TestWaveA4RestirClosureClassificationHost",
               TestWaveA4RestirClosureClassificationHost);
    runner.Run("TestWaveA5ClosureRoughnessPartitionHost", TestWaveA5ClosureRoughnessPartitionHost);
}

} // namespace

int main(int argc, char** argv) {
    return RunTestBinaryMain(argc, argv, nullptr, [](TestRunner& runner) {
        RegisterHostCoreAndLightingTests(runner);
        RegisterHostMediaAndOpticsTests(runner);
        RegisterHostGeometryAndTextureTests(runner);
        RegisterHostSceneLoaderTests(runner);
        RegisterHostPassesAndCoreTypesTests(runner);
        RegisterHostColorCliAndBsdfTests(runner);
    });
}
