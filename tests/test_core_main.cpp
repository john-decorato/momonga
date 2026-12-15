#include "test_harness.hpp"

#include <cstdio>

int main(int argc, char** argv) {
    using namespace pbrt_tests;
    TestRunner runner;
    runner.ParseArgs(argc, argv);

    if (!runner.IsListMode()) {
        std::printf("=== Momonga GPU Test Suite ===\n");
    }

    runner.RunSanitized("TestCWBVHOracleAllScenes", TestCWBVHOracleAllScenes);
    runner.RunSanitized("TestAlphaMaskTraversalAndShadows", TestAlphaMaskTraversalAndShadows);
    runner.Run("TestOptixBackendOracle", TestOptixBackendOracle);
    runner.Run("TestPhase3HomogeneousMediumBeerLambert", TestPhase3HomogeneousMediumBeerLambert);
    runner.Run("TestNestedDielectricsAndOptixVolumesParity",
               TestNestedDielectricsAndOptixVolumesParity);
    runner.Run("TestP1AovHitSampleNormalization", TestP1AovHitSampleNormalization);
    runner.Run("TestP1TemporalAndTiledOptixDenoiser", TestP1TemporalAndTiledOptixDenoiser);
    runner.Run("TestP12OptixMotionBlurAndRefitParity", TestP12OptixMotionBlurAndRefitParity);
    runner.Run("TestP12OptixHardwareCurvesAndSpheresParity",
               TestP12OptixHardwareCurvesAndSpheresParity);
    runner.Run("TestP12BvhCacheTwoLevelRefitAndFingerprint",
               TestP12BvhCacheTwoLevelRefitAndFingerprint);
    runner.Run("TestP24SparseVolumeTransformsAndInstancing",
               TestP24SparseVolumeTransformsAndInstancing);
    runner.Run("TestP24MeshBoundedMediaAndNestedDielectricsOracle",
               TestP24MeshBoundedMediaAndNestedDielectricsOracle);
    runner.Run("TestP25MotionBlurSlerpMultiKeyAndParityOracle",
               TestP25MotionBlurSlerpMultiKeyAndParityOracle);

    runner.Run("TestP13RestirDiHardeningParity", TestP13RestirDiHardeningParity);
    runner.Run("TestP13RestirGiOverhaulAndTiersE2E", TestP13RestirGiOverhaulAndTiersE2E);
    runner.Run("TestP14SpectralHWSSAndRgb2SpecOracle", TestP14SpectralHWSSAndRgb2SpecOracle);
    runner.Run("TestP15PathGuidingAndSmsProductionOracle",
               TestP15PathGuidingAndSmsProductionOracle);
    runner.Run("TestP16QmcFiltersAndAdaptiveOracle", TestP16QmcFiltersAndAdaptiveOracle);
    runner.Run("TestGpuBsdfSpectralMatrixOracle", TestGpuBsdfSpectralMatrixOracle);
    runner.Run("TestP22Slice4SssGpuOracle", TestP22Slice4SssGpuOracle);
    runner.Run("TestP22LayeredMultiSppConvergenceOracle", TestP22LayeredMultiSppConvergenceOracle);
    runner.Run("TestP23UnifiedLightAndAnalyticOracle", TestP23UnifiedLightAndAnalyticOracle);
    runner.Run("TestP23IesAndGoboGpuOracle", TestP23IesAndGoboGpuOracle);
    runner.Run("TestP23EnvPortalsAndHillaireSkyGpuOracle",
               TestP23EnvPortalsAndHillaireSkyGpuOracle);
    runner.Run("TestP24VolumetricTransportOracles", TestP24VolumetricTransportOracles);
    runner.Run("TestP25RealisticCameraAndModesGpuOracle", TestP25RealisticCameraAndModesGpuOracle);
    runner.Run("TestP25RayDiffAndAnisoTex2DGradGpuOracle",
               TestP25RayDiffAndAnisoTex2DGradGpuOracle);
    runner.Run("TestP31ExtraPrimsAndVolScatterOracle", TestP31ExtraPrimsAndVolScatterOracle);
    runner.Run("TestP31InstancingMasksOverridesAndGpuBvhOracle",
               TestP31InstancingMasksOverridesAndGpuBvhOracle);
    runner.Run("TestP31SubdivDisplaceGpuRenderOracle", TestP31SubdivDisplaceGpuRenderOracle);
    runner.Run("TestP31GpuSkinningAndAnimatedLightsOracle",
               TestP31GpuSkinningAndAnimatedLightsOracle);
    runner.Run("TestP32TextureFilteringToksvigUdimOracle",
               TestP32TextureFilteringToksvigUdimOracle);
    runner.Run("TestP32ProceduralGraphGpuOracle", TestP32ProceduralGraphGpuOracle);
    runner.Run("TestP32LoaderProceduralRenderGpuOracle", TestP32LoaderProceduralRenderGpuOracle);
    runner.Run("TestP33SceneLoadersRenderGpuOracle", TestP33SceneLoadersRenderGpuOracle);
    runner.RunSanitized("TestP52DeviceMathAndTransformKernel", TestP52DeviceMathAndTransformKernel);
    runner.Run("TestP52AsyncDeviceBufferAndPinnedGpu", TestP52AsyncDeviceBufferAndPinnedGpu);
    runner.Run("TestP41CropBounceRegVisGpuOracle", TestP41CropBounceRegVisGpuOracle);
    runner.Run("TestP41HoldoutCatcherLinkingGpuOracle", TestP41HoldoutCatcherLinkingGpuOracle);
    runner.Run("TestP41LpeLightGroupsCryptomatteGpuOracle",
               TestP41LpeLightGroupsCryptomatteGpuOracle);
    runner.Run("TestP41SppmSdsCausticsGpuOracle", TestP41SppmSdsCausticsGpuOracle);
    runner.Run("TestP42BloomColorMgmtAndAlphaGpuOracle", TestP42BloomColorMgmtAndAlphaGpuOracle);
    runner.Run("TestP42ExportPipelineGpuOracle", TestP42ExportPipelineGpuOracle);
    runner.Run("TestP43CliFlagsAndAovRenderOracle", TestP43CliFlagsAndAovRenderOracle);
    runner.Run("TestP43LiveSceneUpdatesAndPixelProbeGpuOracle",
               TestP43LiveSceneUpdatesAndPixelProbeGpuOracle);
    runner.RunSanitized("TestWaveA2ClosureStage1GpuOracle", TestWaveA2ClosureStage1GpuOracle);
    runner.Run("TestWaveA3ClosurePathAndSidecarsGpuOracle",
               TestWaveA3ClosurePathAndSidecarsGpuOracle);
    runner.Run("TestWaveA5SppmClosureGpuOracle", TestWaveA5SppmClosureGpuOracle);

    return runner.PrintSummaryAndExitCode();
}
