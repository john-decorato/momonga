# Refactoring task backlog

Follow-up refactoring queue from the P3.1 codebase audit.
Batch 1 landed in commit `ab5381d` (59 files, 1851 insertions, 2310 deletions, verified with `scripts/verify.ps1`).
Each item is scoped as one verifiable unit for a single session or fresh `poteto-agent` run so context stays small.

## Execution protocol

Run one item (or one compatible host-only pair) per session.
Do not batch unrelated `.cuh` edits with host-only refactors.

1. Read only the files listed on the chosen item and check `decisions.tsv` for prior constraints.
2. Make the smallest change that removes the duplication or state hazard.
3. Keep intentional `sm_86` 0B-spill kernel splits intact:
   - Per-`MaterialCategory` shading kernels and ReSTIR specializations (`EvalMatteKernel`, `EvalGlossyKernel`, `EvalGlassMirrorKernel`, `EvalSpecialMaterialsKernel`, layered NEE and bounce kernels, `EvalSmsCausticsKernel`).
   - Flat and TLAS trace kernels (`TraceClosestHit*`, `TraceShadowRays*`, `TraceSssRays*`, `SampleMedium*`).
   - Separate `PBRT_HD_NOINLINE` RGB and Spectral4 entrypoints (share code via templates instantiated inside those entrypoints, never by merging the entrypoints).
4. Run the fast check during iteration, then run `powershell -ExecutionPolicy Bypass -File scripts/verify.ps1` before committing.
5. Mark the item `[x]` with its commit SHA in the status table and append one row to `decisions.tsv`.

## Register headroom watchlist (`sm_86`, RTX 3080)

Any item tagged `GPU` must keep `0B` spills across all production kernels in `scripts/check_gpu_rules.py --require-ptxas --ptxas-exe build/momonga.exe`.

- **Zero headroom.** `EvalGlassMirrorKernel` (168 of 168), `EvalGlossyRestirKernel` (168 of 168), `TraceClosestHitKernel` (168 of 168), `TraceClosestHitTLASKernel` (168 of 168), `RestirGiTemporalCombineKernel` (128 of 128), `GenerateCameraRaysKernel` (80 of 80), `HandleAreaLightHitsKernel` (80 of 80), and `HandleMissRaysKernel` (80 of 80).
- **Tight headroom (+1 to +2 regs).** `EvalGlossyKernel` (167 of 168), `TraceShadowRaysInterfaceKernel` (167 of 168), `TraceShadowRaysKernel` (127 of 128), `TraceShadowRaysTLASKernel` (127 of 128), `TraceShadowRaysInterfaceTLASKernel` (166 of 168), and `ShadeVolumeScatterKernel` (126 of 128).
- **Near 255-reg ceiling.** `EvalLayeredNeeKernel<1>` (250 of 255), `SampleLayeredBounceKernel<1>` (250 of 255), `EvalLayeredStackedNeeKernel` (249 of 255), `SampleMediumFlat` (248 of 255), and `SampleMediumTLAS` (246 of 255).

## Status overview

| ID | Priority | Scope | Rebuild cost | Status | Commit | Summary |
|---|---|---|---|---|---|---|
| R1 | High | GPU | Full (~4 min) | Done | R1-R16 | Unify OptiX and CWBVH8 shadow, interface, and SSS post-trace helpers |
| R2 | High | GPU | Full (~4 min) | Done | R1-R16 | Templatize RGB and Spectral BSDF and layered random-walk cores |
| R3 | High | Host and scene | Full (~4 min) | Done | R1-R16 | Unify 2-key and N-key motion blur on `SceneData` and `CameraParams` |
| R4 | High | Host and GPU | Full (~4 min) | Done | R1-R16 | Fold `SceneData::envMap*` into `infiniteLights` and drop `DeviceEnvMapView` |
| R5 | High | Accel | Full (~4 min) | Done | R1-R16 | Fix `CWBVHBackend` stale host-mirror hazard and extract `DeviceGeometryStore` |
| R6 | High | Host | Fast (~15 s) | Done | R1-R16 | Unify EXR, HDR, and PFM host decoding and share `SceneTextureCache` |
| R7 | High | GPU | Full (~4 min) | Done | R1-R16 | Deduplicate CWBVH8 4-way traversal and extra-primitive intersection and shading |
| R8 | Medium | Host | Fast (~15 s) | Done | R1-R16 | Extract `ProgressiveRenderSession`, value structs, and shared PNG and EXR export |
| R9 | Medium | Host and denoise | Fast (~15 s) | Done | R1-R16 | Replace `OidnDenoiser` wrapper nesting with `Denoiser` facade and ref-counted OptiX context |
| R10 | Medium | GPU | Full (~4 min) | Done | R1-R16 | Deduplicate shading, dielectric interface, camera projection, and NEE helpers |
| R11 | Medium | GPU | Full (~4 min) | Done | R1-R16 | Deduplicate ratio-tracking transmittance and make queue sidecars composable |
| R12 | Medium | Host | Full (~4 min) | Done | R1-R16 | Unify `defaultCamera` and `cameras[0]`, `std::optional<T>` overrides, and enum tables |
| R13 | Medium | Accel and geometry | Full (~4 min) | Done | R1-R16 | Consolidate BVH builder, OptiX GAS, GPU reduction, and `subdiv_displace.cpp` internals |
| R14 | Medium | Host | Fast (~15 s) | Done | R1-R16 | Consolidate loader geometry, displacement, and medium helpers plus host and device physics math |
| R15 | Low | Core and headers | Full (~4 min) | Done | R1-R16 | Move `GpuCamera` out of `restir_di.cuh` and add `Affine3x4` and parameter PODs |
| R16 | Low | Sweep | Full (~4 min) | Done | R1-R16 | Clear remaining small math, queue, integrator, and loader duplicates |

Recommended execution order to limit rebuild cost:

1. Run host-only items first (`R6`, `R8`, `R9`, `R14`) because `pbrt_host` and `test_host` rebuild in about 15 seconds.
2. Run core architectural state fixes (`R5`, `R3`, `R4`, `R12`, `R13`) before GPU kernel refactors.
3. Run GPU kernel deduplication (`R1`, `R2`, `R7`, `R10`, `R11`) one item at a time with `ptxas` and `cuobjdump` spill checks after each.
4. Close with header cleanup and the small-duplicates sweep (`R15`, `R16`).

## High priority

### [x] R1. Unify OptiX and CWBVH8 shadow, interface-crossing, and SSS post-trace logic

- **Files.** `src/accel/optix_programs.cu`, `src/gpu/wavefront_trace.cu`, `src/gpu/wavefront_hit_shade.cuh`.
- **Problem.** Shadow visibility accumulation, dielectric interface-crossing continuation, and SSS triangle hit resolution are duplicated between OptiX programs and CWBVH8 trace kernels. That split causes parity drift bugs.
- **Target change.**
  - Extract shared device helpers `FinalizeShadowVisibility`, `AdvanceShadowInterfaceCrossing`, and `ResolveSssTriangleHit` into `src/gpu/wavefront_hit_shade.cuh`.
  - Call those helpers from both `src/accel/optix_programs.cu` and `src/gpu/wavefront_trace.cu`.
- **Constraints.**
  - Keep `0B` spills on `TraceShadowRaysKernel` (127 of 128), `TraceShadowRaysTLASKernel` (127 of 128), `TraceShadowRaysInterfaceKernel` (167 of 168), `TraceShadowRaysInterfaceTLASKernel` (166 of 168), and OptiX programs.
  - Update `CMakeLists.txt` `optix_programs.cu` `DEPENDS` if new transitive headers are included.
- **Verify.** Run `scripts/verify.ps1`, confirming OptiX and CWBVH8 parity (`RMSE=0.00000`, `SSIM=1.00000`) and 0B spills.

### [x] R2. Deduplicate RGB and Spectral BSDF and triple-duplicated layered random walk via templates

- **Files.** `src/materials/bsdf_eval.cuh`, `src/materials/layered_bsdf.cuh`, `src/spectral/spectral_bsdf.cuh`.
- **Problem.** Principled, conductor, dielectric, sheen, and Guo stochastic layered random-walk logic is duplicated across RGB and Spectral4 paths, along with three copies of the layered walk.
- **Target change.**
  - Factor shared BSDF and layered random-walk math into template helpers parameterized by color and Fresnel traits.
  - Instantiate those templates inside the existing separate `PBRT_HD_NOINLINE` RGB and Spectral4 entrypoints.
- **Constraints.**
  - Never merge RGB and Spectral4 entrypoints into one function. `EvalLayeredNeeKernel<1>` (250 of 255), `SampleLayeredBounceKernel<1>` (250 of 255), and `EvalLayeredStackedNeeKernel` (249 of 255) sit near the 255-register ceiling.
- **Verify.** Run `test_host.exe` BSDF physics oracles, `test_core.exe` spectral and layered parity tests, and `scripts/verify.ps1` with 0B spills.

### [x] R3. Unify dual motion-blur representations (2-key and N-key) on `SceneData` and `CameraParams`

- **Files.** `src/scene/scene.hpp`, `src/scene/scene_loader.cpp`, `src/scene/scene_geometry.cpp`, `src/scene/animation.cpp`, `src/scene/scene.cpp`.
- **Problem.** Host scene and camera structs carry parallel 2-key (`endTransform` and `hasEndPose`) and N-key (`motionKeyframes`) representations. Merge, flattening, and upload paths branch on both.
- **Target change.**
  - Standardize host motion storage on keyframe vectors for both scene transforms and `CameraParams`.
  - Extract a generic `MergeKeyframedTrack<T>` helper for scene merge paths.
  - Hoist `AnimatedTransform` construction outside the inner `k` loop in `FlattenInstanceHierarchies`.
- **Verify.** Run `test_host.exe` and `test_core.exe` motion-blur tests on both CWBVH8 and OptiX, plus `scripts/verify.ps1`.

### [x] R4. Unify primary `SceneData::envMap*` (8 loose fields) into `infiniteLights`

- **Files.** `src/scene/scene.hpp`, `src/lights/env_map.hpp`, `src/lights/env_map.cuh`, `src/scene/scene_loader.cpp`, `src/scene/loaders/pbrt_loader.cpp`, `src/scene/loaders/usd_loader.cpp`, `src/scene/scene.cpp`.
- **Problem.** Primary environment maps live in 8 loose fields on `SceneData` alongside `SceneData::infiniteLights`. Loaders, orientation transforms, emission scaling, and device uploads duplicate both paths.
- **Target change.**
  - Store the primary environment map as an entry in `SceneData::infiniteLights` with a small accessor when callers need the primary entry.
  - Migrate all host loaders, preview env switching, and GPU miss and light sampling callers, then delete legacy `DeviceEnvMapView` and the 8 loose fields in one wave.
- **Verify.** Run `scripts/verify.ps1`, confirming env-map, portal, and physical-sky tests pass on both backends with 0B spills on `HandleMissRaysKernel` (80 of 80).

### [x] R5. Fix `CWBVHBackend` stale host-mirror hazard and extract shared `DeviceGeometryStore`

- **Files.** `src/accel/embree_bvh_builder.hpp`, `src/accel/embree_bvh_builder.cpp`, `src/accel/gpu_bvh.cu`, `src/accel/optix_backend.hpp`, `src/accel/optix_backend.cpp`, `src/scene/scene.cpp`.
- **Problem.** `BuildFlatLBVHGPU` mutates device CWBVH8 buffers without updating host mirrors, leaving stale host arrays if any host path reads them. Geometry upload and two-level mesh packing are also duplicated across CWBVH8 and OptiX backends.
- **Target change.**
  - Track host-mirror validity explicitly (`hostMirrorDirty_` or `std::variant` ownership) and guard host reads or cache serialization when GPU-only LBVH state is active.
  - Extract shared `DeviceGeometryStore`, `PackedTwoLevelMesh`, and unified `AccelBuildDesc`.
  - Standardize `bool` return status on all refit methods across both backends.
- **Verify.** Run `scripts/verify.ps1`, including the 10-check `compute-sanitizer` LBVH and subdivision memcheck and racecheck suite.

### [x] R6. Unify EXR, Radiance HDR, and PFM host image decoding and add `SceneTextureCache`

- **Files.** `src/scene/texture.hpp`, `src/scene/texture.cpp`, `src/lights/env_map.cpp`, `src/scene/loaders/obj_loader.cpp`, `src/scene/loaders/gltf_loader.cpp`, `src/scene/loaders/pbrt_loader.cpp`.
- **Problem.** Image decoding (`STB_IMAGE_IMPLEMENTATION`, `TINYEXR_IMPLEMENTATION`, Radiance `.hdr`, `.pfm`) is split across `texture.cpp` and `env_map.cpp`. Each loader also keeps its own texture deduplication map with inconsistent keys.
- **Target change.**
  - Move all host image decoding into one canonical module that owns both `STB_IMAGE_IMPLEMENTATION` and `TINYEXR_IMPLEMENTATION`.
  - Introduce `SceneTextureCache` keyed on `(canonicalPathOrHash, isSRGB, wrapU, wrapV)` and migrate `obj_loader.cpp`, `gltf_loader.cpp`, and `pbrt_loader.cpp` to use it.
- **Verify.** Run a fast host build and `test_host.exe`, followed by `scripts/verify.ps1`.

### [x] R7. Deduplicate CWBVH8 4-way traversal and extra-primitive intersection and shading

- **Files.** `src/accel/cwbvh_traversal.cuh`, `src/accel/extra_primitives.cuh`, `src/accel/optix_programs.cu`.
- **Problem.** `cwbvh_traversal.cuh` repeats traversal loops across flat, TLAS, closest-hit, and any-hit variants. `extra_primitives.cuh` repeats sphere, curve, and azimuth intersection and shading math that also appears in `optix_programs.cu`.
- **Target change.**
  - Factor templated CWBVH8 traversal cores parameterized by traversal mode (`ClosestHit` or `AnyHit`, `Flat` or `TLAS`).
  - Factor shared `PBRT_HD` sphere, curve, and azimuth intersection and shading helpers consumed by both CWBVH8 and OptiX.
- **Constraints.**
  - High register sensitivity on `TraceClosestHitKernel` (168 of 168), `TraceClosestHitTLASKernel` (168 of 168), `TraceShadowRaysKernel` (127 of 128), and `TraceShadowRaysTLASKernel` (127 of 128). Check `ptxas` and `cuobjdump` register counts immediately after each refactor step.
- **Verify.** Run `scripts/verify.ps1`, confirming 0B spills and OptiX and CWBVH8 parity on curves, quadrics, and nested instances.

## Medium priority

### [x] R8. Finish `preview_window.cpp` decomposition and share PNG and EXR film export

- **Files.** `src/display/preview_window.hpp`, `src/display/preview_window.cpp`, `src/main.cpp`, new `src/display/image_io.hpp`.
- **Problem.** `preview_window.cpp` couples render-loop orchestration, ImGui panels, scene metadata, telemetry, and file export. PNG and multi-layer EXR export logic is duplicated between `main.cpp` and `preview_window.cpp`.
- **Target change.**
  - Extract `ProgressiveRenderSession`, `SceneInfo`, and `TelemetryData` value structs.
  - Extract shared PNG and multi-layer EXR film export into `src/display/image_io.hpp` and call it from both `main.cpp` and `preview_window.cpp`.
- **Verify.** Run a fast host build and `test_host.exe`, followed by `scripts/verify.ps1`.

### [x] R9. Replace `OidnDenoiser` wrapping `OptixDenoiserWrapper` with `Denoiser` facade and ref-counted OptiX context

- **Files.** `src/denoise/oidn_denoiser.hpp`, `src/denoise/oidn_denoiser.cpp`, `src/denoise/optix_denoiser.hpp`, `src/denoise/optix_denoiser.cpp`, `src/accel/optix_backend.hpp`, `src/accel/optix_backend.cpp`.
- **Problem.** `OidnDenoiser` owns and dispatches to `OptixDenoiserWrapper` internally, inverting backend ownership. OptiX device context sharing relies on raw non-owning pointers across backend and denoiser lifetimes.
- **Target change.**
  - Introduce a top-level `Denoiser` facade that selects between `OidnDenoiser` and `OptixDenoiserWrapper`.
  - Share `OptixDeviceContext` via a ref-counted handle (`std::shared_ptr` with custom deleter) owned jointly by `OptixBackend` and `OptixDenoiserWrapper`.
- **Verify.** Run `scripts/verify.ps1`, including OIDN and OptiX denoiser tests and sanitizer checks.

### [x] R10. Deduplicate GPU shading, dielectric interface, camera projection, and light or volume NEE helpers

- **Files.** `src/gpu/wavefront_shade.cu`, `src/gpu/wavefront_special.cu`, `src/gpu/wavefront_trace.cu`, `src/gpu/wavefront_common.cuh`, `src/gpu/caustics_sms.cuh`, `src/lights/light_eval.cuh`, `src/materials/material.cuh`.
- **Problem.** Shading kernels repeat dielectric interface transitions, camera projection math, and light and volume NEE evaluation. Texture slot ownership is split between `GpuMaterial::extraTexId` and `GpuMaterialExt`.
- **Target change.**
  - Extract shared device helpers for dielectric interface crossing, camera projection, and NEE setup without merging category kernels.
  - Normalize dual texture slot lookup between `GpuMaterial::extraTexId` and `GpuMaterialExt`.
- **Constraints.**
  - Watch zero-headroom kernels `EvalGlassMirrorKernel` (168 of 168), `EvalGlossyRestirKernel` (168 of 168), and `EvalGlossyKernel` (167 of 168).
- **Verify.** Run `scripts/verify.ps1` with 0B spills and all GPU integrator tests green.

### [x] R11. Deduplicate triple-duplicated ratio-tracking transmittance and make queue sidecars composable

- **Files.** `src/media/medium.cuh`, `src/spectral/spectral_eval.cuh`, `src/gpu/wavefront_queues.cuh`, `src/gpu/wavefront_integrator.cpp`.
- **Problem.** Ratio-tracking transmittance loops are duplicated three times across RGB and spectral media evaluators. Optional wavefront queue sidecar buffers (spectral, ray differentials, medium stacks) duplicate resize and reset boilerplate.
- **Target change.**
  - Factor a shared ratio-tracking core parameterized by transmittance and spectral accumulator traits.
  - Group optional queue sidecar buffers into composable sub-structs with uniform `Allocate`, `Free`, and `Reset` helpers.
- **Constraints.**
  - Watch `SampleMediumFlat` (248 of 255), `SampleMediumTLAS` (246 of 255), and `ShadeVolumeScatterKernel` (126 of 128).
- **Verify.** Run `scripts/verify.ps1` with volume, spectral, and sanitizer tests green and 0B spills.

### [x] R12. Unify `SceneData::defaultCamera` and `cameras[0]`, `std::optional<T>` overrides, and enum descriptor tables

- **Files.** `src/scene/scene.hpp`, `src/scene/animation.cpp`, `src/scene/scene_loader.hpp`, `src/scene/builtin_scenes.cpp`, `src/main.cpp`, `src/display/preview_window.cpp`.
- **Problem.** Default camera data lives in both `defaultCamera` and `cameras[0]`. CLI and loader overrides use `bool hasX` plus value pairs. Enum-to-string and ImGui label switches are duplicated across CLI, preview UI, and built-in scene descriptors.
- **Target change.**
  - Unify `defaultCamera` with `cameras` using `activeCameraIndex` or `cameras[0]` as the single source of truth.
  - Replace `bool hasX` plus `T x` override pairs with `std::optional<T>` on host-only config structs.
  - Centralize enum descriptor tables (CLI name, UI label, enum value) for shared enums (`SubdivScheme`, `SkinningMode`, denoiser, sampler, and filter modes).
- **Verify.** Run `scripts/verify.ps1`.

### [x] R13. Consolidate BVH builder, OptiX GAS, GPU reduction, and `subdiv_displace.cpp` internals

- **Files.** `src/accel/embree_bvh_builder.cpp`, `src/accel/gpu_bvh.cu`, `src/accel/gpu_skinning.cu`, `src/accel/optix_backend.cpp`, `src/scene/subdiv_displace.cpp`.
- **Problem.** Adaptive subdivision silently ignores `kCatmullClark`. OptiX SBT buffers and launch-param ring events use manual cleanup. GPU reduction, GAS build, and BVH build boilerplate is repeated.
- **Target change.**
  - Fix adaptive subdivision in `src/scene/subdiv_displace.cpp` so `kCatmullClark` is honored instead of ignored, and add a regression test in `tests/test_math_loaders_host.cpp`.
  - Wrap OptiX SBT buffers and launch-param ring `cudaEvent_t` lifecycles in small RAII helpers in `optix_backend.cpp`.
  - Consolidate repeated GAS build and GPU reduction patterns across `optix_backend.cpp`, `gpu_bvh.cu`, and `gpu_skinning.cu`.
- **Verify.** Run `scripts/verify.ps1`.

### [x] R14. Consolidate loader geometry, displacement, and medium helpers plus host and device physics math

- **Files.** `src/scene/loaders/gltf_loader.cpp`, `src/scene/loaders/pbrt_loader.cpp`, `src/scene/loaders/usd_loader.cpp`, `src/scene/loaders/mtlx_loader.hpp`, `src/camera/lens_system.cpp`, `src/lights/physical_sky.cpp`, `src/media/volume_grid.cpp`, `src/media/vdb_reader.cpp`, `src/scene/dds_loader.cpp`, `src/scene/texture.cpp`.
- **Problem.** Scene loaders duplicate triangle, normal, UV, and tangent append helpers, displacement bindings, and medium parsing. Host modules duplicate physics and math formulas already defined in device headers.
- **Target change.**
  - Extract shared host loader helpers for mesh, displacement, and medium emission.
  - Replace duplicated host physics math in `lens_system.cpp`, `physical_sky.cpp`, `volume_grid.cpp`, `vdb_reader.cpp`, `dds_loader.cpp`, and `texture.cpp` with shared `PBRT_HD` implementations where appropriate.
- **Verify.** Run a fast host build and `test_host.exe`, followed by `scripts/verify.ps1`.

## Low priority

### [x] R15. Header layering and focused value types

- **Files.** `src/gpu/restir_di.cuh`, new `src/camera/gpu_camera.cuh`, `src/core/transform.hpp`, `src/gpu/wavefront_queues.cuh`, `src/gpu/wavefront_launchers.hpp`, `src/accel/bvh_cache.cpp`.
- **Problem.** `GpuCamera` is defined inside `restir_di.cuh` instead of a camera header. Raw `float[12]` arrays stand in for 3x4 affine transforms. `LaunchResetBounceQueues` and `ComputeSceneAccelFingerprint` take long positional argument lists.
- **Target change.**
  - Move `GpuCamera` from `src/gpu/restir_di.cuh` to `src/camera/gpu_camera.cuh` and update `CMakeLists.txt` `optix_programs.cu` `DEPENDS` if included transitively.
  - Add an `Affine3x4` value type in `src/core/transform.hpp` with `static_assert` size checks.
  - Pass a `BounceQueueCounters` POD to `LaunchResetBounceQueues` and a `SceneAccelBuildInputs` struct to `ComputeSceneAccelFingerprint`.
- **Verify.** Run `scripts/verify.ps1` (`check_gpu_rules.py` checks `optix_programs.cu` `DEPENDS` and struct layouts).

### [x] R16. Remaining small math, queue, integrator, and loader duplicates

- **Files.** `src/gpu/wavefront_integrator.cpp`, `src/gpu/wavefront_queues.cuh`, `src/gpu/wavefront_common.cuh`, `src/gpu/wavefront_hit_shade.cuh`, `src/materials/sss.cuh`, `src/scene/animation.cpp`, `src/scene/loaders/mtlx_loader.hpp`, `src/scene/texture.cpp`, `src/accel/extra_primitives.cuh`.
- **Target change.** Split into two sub-units if the diff grows large:
  - **R16a (Integrator and queue cleanup).** Unify `RenderTileSamples` and `RenderTileBounceRange`, `traceShadows`, `BuildGpuCamera` and `CameraHistoryState`, `Push*` queue helpers, `AddFilmRadiance`, and `HitAreaLightQueue`. Adopt `IncrementSurfaceDepth` and `IncrementPassThroughCount` at all call sites, and replace raw int flags for `kCategoryMode`, `gi.valid`, and `restirFlags` with typed enums.
  - **R16b (Math, animation, and legacy cleanup).** Deduplicate Beer-Lambert attenuation, motion-triangle vertex evaluation (eliminate `EvalMotionTriVerts` double evaluation), `SampleSparseVolume`, `EvalAerialPerspective`, `SampleEquiangular`, `MixLayeredSeed`, `sss.cuh` Henyey-Greenstein, `IntersectRayDiffPlane`, `EvaluateAnimDecomposedAtTime`, and `TransformMotionBounds`. Use `Quaternion` in `animation.cpp`, delete legacy 2-arg `ExpandExtraPrimitiveBounds` and legacy 5-arg `LoadMaterialXFile`, and fix `GpuTextureSet::totalVramBytes_` mipmap VRAM byte undercount.
- **Verify.** Run `scripts/verify.ps1`.
