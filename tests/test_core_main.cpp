#include "test_main_common.hpp"
#if defined(PBRT_HAS_OPTIX)
#include "accel/optix_backend.hpp"
#endif

#include <cstring>

namespace {

using namespace pbrt_tests;

#if defined(PBRT_HAS_OPTIX)
void WarmupSharedOptixPipeline(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--list") == 0 || std::strcmp(argv[i], "--list-json") == 0 ||
            std::strcmp(argv[i], "--sanitizer-suite") == 0) {
            return;
        }
        if ((std::strcmp(argv[i], "--filter") == 0 ||
             std::strcmp(argv[i], "--timings-json") == 0) &&
            i + 1 < argc) {
            ++i;
            continue;
        }
        return;
    }
    if (pbrt::OptixBackend::IsAvailable()) {
        pbrt::OptixBackend warmup;
        (void)warmup.Initialize();
    }
}
#endif

void RegisterGpuAccelCoreTests(TestRunner& runner) {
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
}

void RegisterGpuMediaMotionTests(TestRunner& runner) {
    runner.Run("TestP24SparseVolumeTransformsAndInstancing",
               TestP24SparseVolumeTransformsAndInstancing);
    runner.Run("TestP24MeshBoundedMediaAndNestedDielectricsOracle",
               TestP24MeshBoundedMediaAndNestedDielectricsOracle);
    runner.Run("TestP25MotionBlurSlerpMultiKeyAndParityOracle",
               TestP25MotionBlurSlerpMultiKeyAndParityOracle);
}

void RegisterGpuSamplingBsdfTests(TestRunner& runner) {
    runner.Run("TestP13RestirDiHardeningParity", TestP13RestirDiHardeningParity);
    runner.Run("TestP13RestirGiOverhaulAndTiersE2E", TestP13RestirGiOverhaulAndTiersE2E);
    runner.Run("TestP14SpectralHWSSAndRgb2SpecOracle", TestP14SpectralHWSSAndRgb2SpecOracle);
    runner.Run("TestP15PathGuidingAndSmsProductionOracle",
               TestP15PathGuidingAndSmsProductionOracle);
    runner.Run("TestP16QmcFiltersAndAdaptiveOracle", TestP16QmcFiltersAndAdaptiveOracle);
    runner.Run("TestGpuBsdfSpectralMatrixOracle", TestGpuBsdfSpectralMatrixOracle);
    runner.Run("TestP22Slice4SssGpuOracle", TestP22Slice4SssGpuOracle);
    runner.Run("TestP22LayeredMultiSppConvergenceOracle", TestP22LayeredMultiSppConvergenceOracle);
}

void RegisterGpuLightsOpticsTests(TestRunner& runner) {
    runner.Run("TestP23UnifiedLightAndAnalyticOracle", TestP23UnifiedLightAndAnalyticOracle);
    runner.Run("TestP23IesAndGoboGpuOracle", TestP23IesAndGoboGpuOracle);
    runner.Run("TestP23EnvPortalsAndHillaireSkyGpuOracle",
               TestP23EnvPortalsAndHillaireSkyGpuOracle);
    runner.Run("TestP24VolumetricTransportOracles", TestP24VolumetricTransportOracles);
    runner.Run("TestP25RealisticCameraAndModesGpuOracle", TestP25RealisticCameraAndModesGpuOracle);
    runner.Run("TestP25RayDiffAndAnisoTex2DGradGpuOracle",
               TestP25RayDiffAndAnisoTex2DGradGpuOracle);
}

void RegisterGpuGeometryAnimTests(TestRunner& runner) {
    runner.Run("TestP31ExtraPrimsAndVolScatterOracle", TestP31ExtraPrimsAndVolScatterOracle);
    runner.Run("TestP31InstancingMasksOverridesAndGpuBvhOracle",
               TestP31InstancingMasksOverridesAndGpuBvhOracle);
    runner.Run("TestP31SubdivDisplaceGpuRenderOracle", TestP31SubdivDisplaceGpuRenderOracle);
    runner.Run("TestP31GpuSkinningAndAnimatedLightsOracle",
               TestP31GpuSkinningAndAnimatedLightsOracle);
}

void RegisterGpuTexturesAndDeviceTests(TestRunner& runner) {
    runner.Run("TestP32TextureFilteringToksvigUdimOracle",
               TestP32TextureFilteringToksvigUdimOracle);
    runner.Run("TestP32ProceduralGraphGpuOracle", TestP32ProceduralGraphGpuOracle);
    runner.Run("TestP32LoaderProceduralRenderGpuOracle", TestP32LoaderProceduralRenderGpuOracle);
    runner.Run("TestP33SceneLoadersRenderGpuOracle", TestP33SceneLoadersRenderGpuOracle);
    runner.RunSanitized("TestP52DeviceMathAndTransformKernel", TestP52DeviceMathAndTransformKernel);
    runner.Run("TestP52AsyncDeviceBufferAndPinnedGpu", TestP52AsyncDeviceBufferAndPinnedGpu);
}

void RegisterGpuPassesSppmTests(TestRunner& runner) {
    runner.Run("TestP41CropBounceRegVisGpuOracle", TestP41CropBounceRegVisGpuOracle);
    runner.Run("TestP41HoldoutCatcherLinkingGpuOracle", TestP41HoldoutCatcherLinkingGpuOracle);
    runner.Run("TestP41LpeLightGroupsCryptomatteGpuOracle",
               TestP41LpeLightGroupsCryptomatteGpuOracle);
    runner.Run("TestP41SppmSdsCausticsGpuOracle", TestP41SppmSdsCausticsGpuOracle);
}

void RegisterGpuPostCliTests(TestRunner& runner) {
    runner.Run("TestP42BloomColorMgmtAndAlphaGpuOracle", TestP42BloomColorMgmtAndAlphaGpuOracle);
    runner.Run("TestP42ExportPipelineGpuOracle", TestP42ExportPipelineGpuOracle);
    runner.Run("TestP43CliFlagsAndAovRenderOracle", TestP43CliFlagsAndAovRenderOracle);
    runner.Run("TestP43LiveSceneUpdatesAndPixelProbeGpuOracle",
               TestP43LiveSceneUpdatesAndPixelProbeGpuOracle);
}

void RegisterGpuClosureTests(TestRunner& runner) {
    runner.RunSanitized("TestWaveA2ClosureStage1GpuOracle", TestWaveA2ClosureStage1GpuOracle);
    runner.Run("TestWaveA3ClosurePathAndSidecarsGpuOracle",
               TestWaveA3ClosurePathAndSidecarsGpuOracle);
    runner.Run("TestWaveA4RestirClosureGpuOracle", TestWaveA4RestirClosureGpuOracle);
    runner.Run("TestWaveA4RestirBugFixesGpuOracle", TestWaveA4RestirBugFixesGpuOracle);
    runner.Run("TestWaveA5SppmClosureGpuOracle", TestWaveA5SppmClosureGpuOracle);
}

} // namespace

int main(int argc, char** argv) {
#if defined(PBRT_HAS_OPTIX)
    WarmupSharedOptixPipeline(argc, argv);
#endif
    return RunTestBinaryMain(argc, argv, "=== Momonga GPU Test Suite ===", [](TestRunner& runner) {
        RegisterGpuAccelCoreTests(runner);
        RegisterGpuMediaMotionTests(runner);
        RegisterGpuSamplingBsdfTests(runner);
        RegisterGpuLightsOpticsTests(runner);
        RegisterGpuGeometryAnimTests(runner);
        RegisterGpuTexturesAndDeviceTests(runner);
        RegisterGpuPassesSppmTests(runner);
        RegisterGpuPostCliTests(runner);
        RegisterGpuClosureTests(runner);
    });
}
