# Momonga prioritized roadmap

## Session pickup

- Read this file (`docs/ROADMAP.md`) for the current milestone order and acceptance targets, and read [`../decisions.tsv`](../decisions.tsv) for recorded choices and measurements.
- All prioritized roadmap milestones (**P0.1** through **P5.2**) are complete.
- Run `powershell -ExecutionPolicy Bypass -File scripts/verify.ps1` after any code change to `src/` or `tests/`, and append one row per milestone or architectural change to `decisions.tsv`.

## Milestone status

| Milestone | Title | Status | Commit | Notes |
|---|---|---|---|---|
| P0.1 | Memory Safety, Synchronization & Queue Integrity | Done | `a8c607b` | Completed with P0 reliability fixes |
| P0.2 | Silent Rendering & Physical-Correctness Bugs | Done | `a8c607b` | Completed with P0 correctness fixes |
| P0.3 | Broken UI Wiring & State Hygiene | Done | `a8c607b` | Completed with P0 wiring fixes |
| P1.1 | AOV Pipeline, Motion Vectors & Temporal Denoising | Done | `0e98333` | 12-layer EXR, motion vectors, temporal/tiled denoiser |
| P1.2 | OptiX <-> CWBVH8 Parity & BVH Cache Reliability | Done | `1637388` | Two-level BVH cache, motion blur, curves, sphere IS |
| P1.3 | ReSTIR DI & ReSTIR GI Unbiasedness & Interoperability | Done | `c7b3ae4` | ReSTIR DI/GI parity and deterministic medium/shadow RNG |
| P1.4 | True 4-Wavelength HWSS Spectral Pipeline | Done | `cfe6f2f` | 4-wavelength HWSS pipeline and RGB2Spec LUT |
| P1.5 | Path Guiding & SMS Caustics Production Upgrades | Done | `fd5f206` | Online EM vMF path guiding and physical SMS caustics |
| P1.6 | Sampler & Adaptive Sampling Polish | Done | `271d590` | 256D ZSobol, signed filters, tiled adaptive; follow-ups `08652f7`, `937ad33`, `12816d1`, `875ff2c` |
| P2.1 | Unified Uber-Material (`GpuMaterial` v2) & Core BSDFs | Done | `262d34c` | `GpuMaterialExt`, EON diffuse, F82, LTC sheen, 3D glass MS, Mix/Interface |
| P2.2 | Hair, Layered, SSS & Thin-Film Overhaul | Done | `main` | Polarized Airy thin-film, full Chiang hair + curve `h`, Guo stochastic `LayeredBxDF`, 128-step Dwivedi/Burley SSS with `objectId` filtering |
| P2.3 | Lighting, Light BVH, Environment Maps, Sky & IES | Done | `main` | Unified Light BVH + analytic visibility/MIS, IES A/B/C + gobo across loaders/CLI, O(1) alias env + portals + Hillaire sky + aerial perspective |
| P2.4 | Participating Media, Sparse Volumes & Nested Dielectrics | Done | `main` | Sparse FP16 brick volumes (`.vdb`/`.nvdb`/multi-ch `.vol`), affine transforms & instancing, 8-slot 32-bit ref-counted `MediumStack` + `kInterface` colored shadows, Miller spectral tracking, capless HDDA+RR, Planck * $\sigma_a$, 5 phase functions, equiangular MIS, emissive-volume NEE, `volumeMaxDepth`, volume AOVs |
| P2.5 | Camera, Multi-Element Lenses, Motion Blur & Ray Differentials | Done | `main` | Unified `.dat`/`.zmx`/preset lens compiler, thick-lens focus solver, 64-zone exit-pupil radiometry, clipped-ray compaction, fisheye/ODS/tilt-shift/radial/cat's-eye/bokeh, SE(3) SLERP + `OptixSRTMotionTransform`, >2 keyframes + `[shutterOpen, shutterClose]`, vertex normal deltas + motion `uvScale`, combined deform+instance motion, STBVH temporal splits, full `GpuRayDiff` + anisotropic `tex2DGrad` (`maxAnisotropy=8`) |
| P3.1 | Geometry, Instancing, Animation & Subdivision | Done | `main` | 12-bin SAH extra-prim BVH, recursive Bézier/B-spline/Catmull-Rom/ribbon curves, 6 analytic shapes + instancing/SLERP motion + volumetric scatter, nested instancing + per-instance overrides + 8-bit ray visibility masks, GPU CWBVH8 refit + pure-CUDA LBVH/PLOC builder, Catmull-Clark/Loop subdiv + creases + adaptive + HDR EXR/BC1-BC7/vector displace + PBRT/USD/MtlX/CLI/UI wiring, inverse-transpose + 8-bone/DQS + 6-kernel GPU compute skinning + multi-clip + `KHR_animation_pointer` + multi-file anim merge & micro-tri precision |
| P3.2 | Texture Pipeline & Procedural Shader Graph | Done | `main` | 16-bit PNG, embedded EXR/HDR, signed BC4S/BC5S/BC6H_SF16 + 18 DXGI/legacy DDS + cubemaps/arrays, Classic/BigTIFF, full WebP (`libwebp` VP8/VP8L/VP8X+ALPH), full KTX2/BasisU (`basis_universal` BasisLZ/UASTC/HDR/Zstd -> GPU BC7/BC6H + VkFormats/ZLIB/ETC2), mirror wrap, point filter, premult-alpha & cascading Toksvig normal mips, 1x1 BCn mips, UDIM host/GPU/displace/merge, 20-node 15-channel topological DAG compiler/VM (`EvalProceduralShadersKernel`), `Pref`/curvature/Embree-32-ray AO, ray-cone AA, UDN/RNM triplanar, PBRT/MaterialX/USD/glTF wiring |
| P3.3 | Scene Format Loaders Parity | Done | `main` | Pinned `pugixml`/`meshoptimizer`/`draco`/`LightUSD`/`ufbx`; full glTF 2.0/GLB, PBRT v3/v4, OpenUSD (`.usd`/`.usdc`/`.usdz`), MaterialX DOM+BSDF/nodegraph, OBJ/MTL, PLY, FBX, and STL parity; `GpuMaterialExt` 240B, `kMatFlagUnlit`, diffuse transmission, UV1 `KHR_texture_transform`, camera clip planes |
| P4.1 | Advanced Light Transport & Production Passes | Done | `main` | GPU SPPM (SDS + spectral dispersive caustics, CWBVH8/OptiX parity), OSL LPE DFA compiler + Light Groups + Cryptomatte 1.2.0 EXR, Holdout/Shadow Catcher + alpha, per-object/per-light visibility, 64-bit light/shadow linking, crop window, per-type bounce limits, path regularization |
| P4.2 | Post-Processing, Color Management & Image I/O | Done | `main` | Jimenez post-exposure mipmap bloom (Tier 3 tiled + EXR bake + `bloom` layer), OpenColorIO v2.4.2 + 65^3 GPU `tex3D` LUTs, wide-gamut ACEScg/Rec.2020/Display P3, AgX Punchy/Golden looks, Bradford WB & grading, transparent background alpha, OpenEXRCore v3.3.3 (`NONE`/`RLE`/`ZIPS`/`ZIP`/`PIZ`/`DWAA`, 16-bit HALF + float32 Cryptomatte/depth protection, camera/render/chromaticities metadata), full-res interactive EXR/Multi-EXR, 16-bit PNG/JPEG/PFM/HDR |
| P4.3 | Interactive Viewport & CLI Polish | Done | `main` | `--help`/`-h` + strict CLI validation, multi-trial `--benchmark` (warmup/mean/median/p95/CSV/JSON), `--rr-start-depth`/`--restir-candidates`/`--restir-spatial`/`--aov`/`--max-time`/`--aperture-rotation`/`--focal-length`, single-source AOV descriptors, live sky/fog/material/light GPU updates (`SyncTriShading` + `UpdateEnvironmentAndSky` + `UpdateMedia`), GPU `ProbeFilmPixel` autofocus & pixel inspector HUD, crop marquee, target SPP/time auto-stop, drag-and-drop & Win32 file dialogs, film aspect-ratio lock, GL shader compile/link checks |
| P5.1 | Test Suite & Verification Rigor | Done | `a8c607b` | Strict-oracles and extended sanitizer verification gate |
| P5.2 | Core Math, Memory & Cross-Platform Portability | Done | `main` | Strong `Point3f`/`Vec3f`/`Normal3f`, `Interval`/`EFloat`, `DifferenceOfProducts`, `Bounds2*`/`Vec2i`/`Vec3i`/`RayDifferential`/`RGBColorSpace`, guarded `TanTheta`/`Tan2Theta`, `PBRT_HD` `Transform`/`AnimatedTransform` + FP64 pivoted `Mat4f::Inverse`, `DeviceBuffer::UploadAsync` + stream-ordered `cudaMallocAsync` + `PinnedBuffer`, portable LIFO/over-aligned/OOM `MemoryArena`, `CUDA_SYNC_CHECK`/`PBRT_ASSERT`, Linux CMake/presets + multi-arch `sm_75`/`sm_86`/`sm_89`/`sm_90`/`sm_100` |

## Priority Overview

| Tier | Theme | Goal / Exit Criterion |
|---|---|---|
| **P0** | **Critical Bugs, Races & Broken Wiring** | Zero data races, zero silent queue drops, zero broken/unreachable shipped features, zero known physical-validity bugs |
| **P1** | **Stabilize Shipped Advanced Systems & Backend Parity** | Full OptiX ↔ CWBVH8 parity; unbiased ReSTIR DI/GI, true 4-λ HWSS spectral, real Path Guiding & SMS, temporal denoising via Motion Vectors |
| **P2** | **Core Physical Fidelity (Materials, Lights, Media, Camera)** | OpenPBR 1.0 / PBRT v4 material & light fidelity, sparse OpenVDB/NanoVDB + mesh-bounded media, real focus/aperture/exit-pupil lens camera, SLERP motion blur |
| **P3** | **Asset Pipeline, Loaders, Geometry & Procedural Shaders** | Production glTF/PBRT/OpenUSD/MaterialX/OBJ/PLY assets load without silent attribute/texture/extension drops; accelerated curves/spheres; wired subdiv/displacement & full DAG procedural shaders |
| **P4** | **Studio Workflow, Post-Processing, UI & Advanced Integrators** | VCM/SPPM caustics, LPE/Light Groups/Cryptomatte, mipmap bloom, OCIO/compressed EXR, complete CLI & interactive viewport UX |
| **P5** | **Test Oracles, Verification Tooling & Cross-Platform Core** | Mathematical/reference test oracles for every subsystem, strict sanitizer/CI gates, strong-typed portable core & multi-SM builds |

---

## P0 — Critical Bugs, Data Races & Broken Wiring (Fix First)

*Low-to-medium effort, highest immediate ROI. These fix active bugs in code that already exists.*

### [x] P0.1 Memory Safety, Synchronization & Queue Integrity (`a8c607b`)
1. **Fix OIDN CUDA stream data race & per-call reallocation** ([oidn_denoiser.cpp](../src/denoise/oidn_denoiser.cpp), [preview_window.cpp](../src/display/preview_window.cpp))
   - Synchronize `renderStream` before OIDN CUDA executes (or pass/bind the stream via `oidnNewCUDADevice`), and cache `oidn::BufferRef` + `filter.commit()` across frames instead of recreating on every call.
2. **Fix `DeviceBuffer::Upload` stale `count_` bug & safe destructor** ([device_buffer.cuh](../src/core/device_buffer.cuh))
   - Update `count_` when uploading fewer elements than `capacity_`, separate `size_` vs `capacity_`, and avoid `std::exit` inside `~DeviceBuffer()`.
3. **Eliminate silent queue overflows** ([wavefront_kernels.cu](../src/gpu/wavefront_kernels.cu))
   - Size `shadowQueue_` to `2 * pixelCount` whenever SMS caustics (or ReSTIR) can co-emit shadow rays alongside NEE; add an atomic overflow counter surfaced in diagnostics/tests.
4. **Fix Media + Spectral first-frame allocation race** ([wavefront_kernels.cu](../src/gpu/wavefront_kernels.cu))
   - Resize `mediumRayQueue_` *before* `EnsureSpectralAllocated()` so `mediumRayQueue_.heroLambda` is never `nullptr` on frame 0.
5. **Fix volume tracking RNG & majorant grid corruption** ([wavefront_kernels.cu](../src/gpu/wavefront_kernels.cu), [volume_grid.cpp](../src/media/volume_grid.cpp))
   - Include `sampleIdx` in `SampleMediumImpl`'s RNG seed.
   - Remove the `std::min(1.05f, ...)` clamp on macro-cell majorants and dilate macro-cell maxima by 1 voxel across neighbors for `cudaFilterModeLinear`.

### [x] P0.2 Silent Rendering & Physical-Correctness Bugs (`a8c607b`)
6. **Fix RGB Thin-Film `EvalSensitivity` unit bug** ([thin_film.cuh](../src/materials/thin_film.cuh))
   - Fix `1e-3f` → `1e-9f` (meters, matching Belcour & Barla's `pos`/`var` constants) so RGB iridescence stops underflowing to `0.0f`; also stop double-applying RGB + spectral thin-film on `kPrincipled` and pass real `cosThetaI` instead of hardcoded `0.8f` in [wavefront_kernels.cu](../src/gpu/wavefront_kernels.cu).
7. **Fix `ZSobolSampleIndex` 256 SPP periodicity & Sobol dimension collisions** ([sampler.cuh](../src/sampling/sampler.cuh), [wavefront_kernels.cu](../src/gpu/wavefront_kernels.cu))
   - Remove the 8-bit `sampleIdx` wraparound (compute dynamic `log2Spp` / Morton shifting for arbitrary SPP) and assign disjoint Sobol dimensions for `uLightPos`, `uBsdf`, `uLightPick`, `uChoice`, `uPick`, and SSS walk dims.
8. **Fix OptiX shadow raygen spectral conversion** ([optix_programs.cu](../src/accel/optix_programs.cu))
   - Read `params.shadowQ.heroLambda` and apply `SpectralSampleToLinearRGB` identically to CWBVH8 `TraceShadowRaysImpl`.
9. **Fix dropped `rayTime` and `heroLambda` on ray continuation & volume NEE** ([wavefront_kernels.cu](../src/gpu/wavefront_kernels.cu))
   - Forward `rayTime` and `heroLambda` in false-dielectric `PushNextRay` and `EvalVolumeNEE`'s `PushShadowRay`.
10. **Fix `kPlastic` and `kPrincipled` energy-conservation violations** ([bsdf_eval.cuh](../src/materials/bsdf_eval.cuh))
    - Attenuate diffuse lobe by `(1 - F)` / `(1 - E_spec)` so white-furnace reflectance never exceeds 1.0.
11. **Fix Hair BSDF wraparound, PDF/sampling bias & PBRT parameter mapping** ([hair_bsdf.cuh](../src/materials/hair_bsdf.cuh), [pbrt_loader.cpp](../src/scene/loaders/pbrt_loader.cpp))
    - Wrap `phi - kPi` into `[-kPi, kPi]` for TT lobe; align `SampleHairBSDF` lobe probabilities with `EvalHairBSDF` PDF; stop reusing `u.y` for both longitudinal & azimuthal angles; fix `eumelanin` → `hairMelanin` mapping.
12. **Fix SSS exit MIS double-counting, RNG reuse, albedo inversion & extra-primitive entry** ([wavefront_kernels.cu](../src/gpu/wavefront_kernels.cu), [wavefront_hit_shade.cuh](../src/gpu/wavefront_hit_shade.cuh))
    - Add `PowerHeuristic` MIS on SSS exit NEE + `kShadowFlagDirect`, separate `uChan` from exit Fresnel and `uDir` from exit bounce, apply Chiang multi-scatter albedo inversion, and route primary extra-primitive SSS hits through `EvalSpecialMaterialsKernel`.
13. **Fix `EvalBSDF`/`SampleBSDF` missing `MaterialCategory::kSpecial` branch** ([bsdf_eval.cuh](../src/materials/bsdf_eval.cuh)).
14. **Fix overlapping multi-medium tracking corruption** ([wavefront_kernels.cu](../src/gpu/wavefront_kernels.cu))
    - Sort media intervals / track unified extinction rather than mutating `beta`/`emissionAccum` in arbitrary array order.
15. **Fix mirrored-instance winding, PBRT `plymesh` winding, PBRT `"focusdistance"` typo, and `mtlx_loader` subsurface overwrite**
    - Apply `kInstFlagFlipWinding` in hit shading; apply `flipWinding` in `pbrt_loader.cpp:1430`; read `"focusdistance"` in `pbrt_loader.cpp:1020`; preserve coat/sheen/iridescence when subsurface is set in `mtlx_loader.cpp:130`.

### [x] P0.3 Broken UI Wiring & State Hygiene (`a8c607b`)
16. **Un-nest `kSwitchDenoiser` and `kSetAnimTime` commands** ([preview_window.cpp](../src/display/preview_window.cpp)) so both ImGui controls actually execute.
17. **Clear ReSTIR & Guiding history on render-setting resets** ([preview_window.cpp](../src/display/preview_window.cpp)) by calling `integrator.ClearRestirHistory()` alongside `ResetFilmAsync()`.
18. **Fix `OrbitCameraController` up-vector & motion-blur pose corruption** ([preview_window.cpp](../src/display/preview_window.cpp)) — preserve scene up-axis and clear stale `hasEndPose` on manual orbit.
19. **Wire `--shutter-time`, `--fog-density`, `--fog-g` into interactive mode** and reconcile interactive vs. headless ReSTIR/denoise default mismatch ([main.cpp](../src/main.cpp)).

*Verification Gate*: Build with 0 warnings + 0 spills, pass `test_core.exe`, pass `compute-sanitizer --tool memcheck/racecheck` on Cornell + Showcase + Volumes + Spectral + OptiX.

---

## P1 — Stabilize Shipped Advanced Systems & Backend Parity

*Turn every partially-working headline feature into a rock-solid, unbiased, cross-compatible subsystem.*

### [x] P1.1 AOV Pipeline, Motion Vectors & Temporal Denoising (`0e98333`)
1. **Implement Motion Vector AOV end-to-end**: Track `prevFrameCam_` (and previous instance transforms), write screen-space motion vectors into `film.motionX`/`motionY` on primary hits, and export `linearMetallic`, `linearObjectId`, `linearMotion`, and `pixelSamples` in headless `--exr-multilayer` ([main.cpp](../src/main.cpp)).
2. **Fix AOV accuracy & allocation**:
   - Track `hitSamples[pix]` separately from `pixelSamples[pix]` so miss/sky rays do not bias `albedo`/`normal`/`depth`/`pos`/`roughness`/`metallic`/`motion` toward zero.
   - Standardize Direct vs. Indirect AOV flags across miss rays, area lights, NEE, and SSS exit; fix `objectId` mode/consistency; lazily allocate optional AOV/adaptive buffers.
3. **Production-grade Denoising** ([optix_denoiser.cpp](../src/denoise/optix_denoiser.cpp), [oidn_denoiser.cpp](../src/denoise/oidn_denoiser.cpp)):
   - Transform guide normals to camera space for OptiX; share `OptixBackend`'s `OptixDeviceContext`; add tiled denoising (prevent 4K/8K OOM), `blendFactor`, and async execution; fix interactive OptiX telemetry (`denoiseMs`, `hasDenoised`).
   - Wire `OPTIX_DENOISER_MODEL_KIND_TEMPORAL` using the Motion Vector AOV and previous denoised output; add AOV/diffuse+specular split denoising and OIDN auxiliary guide prefiltering (`cleanAux = false` or explicit prefilter pass).
   - Return explicit error / status instead of silently falling back when `--denoiser optix` is explicitly requested.

### [x] P1.2 OptiX ↔ CWBVH8 Parity & BVH Cache Reliability (`1637388`)
4. **OptiX Motion Blur & Refit Parity** ([optix_backend.cpp](../src/accel/optix_backend.cpp), [optix_programs.cu](../src/accel/optix_programs.cu)):
   - Enable `usesMotionBlur = 1`, build OptiX motion GAS/IAS (`OPTIX_MOTION_FLAG_*`), pass `rayTime` into `optixTrace`, and remove the forced CWBVH8 fallback in [scene.cpp](../src/scene/scene.cpp).
   - Add `OPTIX_BUILD_FLAG_ALLOW_UPDATE` + `OptixBackend::RefitFlat`, handle TLAS instance-count resizing without rebuilding BLASes, run builds/refits on the render stream instead of `cudaDeviceSynchronize()`, and track stream completion on the launch-param ring.
5. **OptiX Hardware Curves & Spheres**: Build `OPTIX_BUILD_INPUT_TYPE_CURVES` and `OPTIX_BUILD_INPUT_TYPE_SPHERES` GASes instead of linear brute-force `IntersectExtraPrimitives` after `optixTrace`.
6. **Fix BVH Disk Cache** ([bvh_cache.cpp](../src/accel/bvh_cache.cpp), [scene.cpp](../src/scene/scene.cpp)):
   - Serialize two-level metadata (`blasLocalBounds`, `blasNodeOffsets`, `blasTriOffsets`, `blasSourceTriCounts`, `hasStaticMesh`, `userBlasCount`) so `RefitTLAS` works after cache load.
   - Include `triMotion`/`instanceEndTransforms` and full geometry/normal/UV/light fields in fingerprint; stop building `lightBvh_` before cache lookup; consider OptiX pipeline/GAS caching.
7. **CWBVH8 Hygiene**: Add `sStackTMin` to overflow stack entries, report/guard stack overflow past depth 64, add `double` edge-tie fallback in watertight triangle intersection, reuse a persistent Embree `RTCDevice`, and unify or remove dead `IntersectBackend` / local-stack fallback code.

### [x] P1.3 ReSTIR DI & ReSTIR GI Unbiasedness & Interoperability (`c7b3ae4`)
8. **ReSTIR DI Hardening** ([restir_di.cuh](../src/gpu/restir_di.cuh), [wavefront_kernels.cu](../src/gpu/wavefront_kernels.cu)):
   - Fix asymmetric pairwise spatial MIS (consistent visibility handling between canonical and neighbor weights).
   - Store `heroLambda`, `rayTime`, `camWeight`, and extended material parameters in `PrimaryGBuffer`; apply `EvaluateMediaTransmittance` and `SpectralSampleToLinearRGB` at resolve.
   - Decouple SMS caustics from `!handleByRestir` so primary caustics work with ReSTIR DI enabled; keep valid G-buffer data for converged adaptive-sampling pixels; remove dead `chosenOrigSlot`.
   - Use Motion Vector AOV for dynamic-object temporal reprojection; support higher-precision env directions (32-bit oct), configurable multi-pass spatial reuse, and QMC sampling.
9. **ReSTIR GI Overhaul** ([restir_gi.cuh](../src/gpu/restir_gi.cuh), [wavefront_kernels.cu](../src/gpu/wavefront_kernels.cu)):
   - Capture post-textured, normal-mapped BSDF parameters (not raw `mat.albedo` pre-shading) and evaluate actual glossy/matte BSDF on apply instead of pure Lambertian; remove `100.0f` clamp.
   - Replace naive `1/M` averaging with proper balance/pairwise MIS, zero `res.W[pix]` on occlusion failure, replace `1e-4f` magic offset with `OffsetRayOrigin(p, err, ng, dir)`, scale rejection thresholds to scene diagonal, and honor `settings.restirSpatialSamples`.
   - Support bounce-sliced (Tier 2) & tiled (Tier 3) modes, spectral/media/motion-blur, clean `directR/G/B` rollback, secondary glass/mirror/special hits, and remove dead `captured`/`sourcePdf` fields.

### [x] P1.4 True 4-Wavelength HWSS Spectral Pipeline (`cfe6f2f`)
10. **Activate 4-Wavelength Hero Wavelength Spectral Sampling** ([spectrum.cuh](../src/spectral/spectrum.cuh), [wavefront_queues.cuh](../src/gpu/wavefront_queues.cuh)):
    - Wire `SampledWavelengths` (4 wavelengths + CIE-$\bar{y}$ / visible importance sampling + path-termination on dispersive refraction) across all queues instead of single scalar `heroLambda`.
    - Replace 3-Gaussian `EvalRgbSpectrum` with Jakob & Hanika (2019) `RGBSigmoidPolynomial` upsampling.
    - Propagate spectral evaluation into participating media, Beer-Lambert absorption, SSS, Hair, SMS caustics, and Realistic Camera (lens dispersion).
    - Preserve native SPDs (illuminants, blackbody Planck, measured conductor $n(\lambda), k(\lambda)$, Sellmeier dispersion) from PBRT/MaterialX instead of collapsing to RGB at load time.

### [x] P1.5 Path Guiding & SMS Caustics Production Upgrades (`fd5f206`)
11. **Real Online Path Guiding** ([path_guiding.cuh](../src/gpu/path_guiding.cuh)):
    - Record path segments and backpropagate actual incoming multi-bounce radiance (post-visibility!) rather than un-occluded NEE / local throughput.
    - Replace the collapsing 2-lobe mean heuristic with real online EM/MM vMF fitting with iteration decay; add spatial hash collision keys or an adaptive SD-tree.
    - Add hemisphere truncation / cosine-BSDF product weighting, roughness-adaptive selection probability, and integration with glass, special materials, and volume phase functions; reset guiding grid on scene/setting changes.
12. **Real Specular Manifold Sampling** ([caustics_sms.cuh](../src/gpu/caustics_sms.cuh)):
    - Fix radiometry (exact manifold Jacobian, proper solid-angle/area throughput, remove `0.05f` and double `albedo`), add `pDiff -> xSpec` visibility test, and add MIS / caustic-path deduplication.
    - Support TLAS instance transforms, motion blur, glossy receivers, extra primitives (`spherePrims`), directional/env/textured area lights, and spectral dispersion.
    - Evolve from single-triangle 1-bounce Newton to multi-bounce refractive manifold solver (glass entry + exit) with cross-triangle edge walking and Zeltner et al. (2020) unbiased Bernoulli multi-solution estimator.

### [x] P1.6 Sampler & Adaptive Sampling Polish (`271d590`, follow-ups `08652f7`, `937ad33`, `12816d1`, `875ff2c`)
13. **Upgrade QMC & Adaptive Sampling** ([sampler.cuh](../src/sampling/sampler.cuh), [pixel_filter.cuh](../src/sampling/pixel_filter.cuh)):
    - Wire `ZSobolSampleIndex` consistently across `rayTime`, thin-lens `uLens`, and bounce dimensions; expand Sobol table beyond 64D using optimal Joe-Kuo direction numbers (`gen_sobol_table.py`); add selectable samplers (ZSobol, PMJ02BN, Halton, Stratified, Independent).
    - Make adaptive sampling RGB/perceptual-error-aware (not luminance-only), add host early-exit at 100% convergence, add converged-% telemetry & error-map AOV, and support Tier 3 tiled mode.
    - Support signed pixel filter weights (true Mitchell negative lobes), configurable `sigma`/`B`/`C`/`filterRadius`, Triangle & Lanczos Sinc filters.

*Verification Gate*: Unbiasedness & variance-reduction oracle tests pass for ReSTIR DI, ReSTIR GI, Path Guiding, SMS, Spectral vs RGB, and OptiX vs CWBVH8 across all scenes.

---

## P2 — Core Physical Fidelity (Materials, Lights, Media, Camera)

*Bring every core rendering model up to PBRT v4 / OpenPBR 1.0 / production quality.*

### [x] P2.1 Unified Uber-Material (`GpuMaterial` v2) & Core BSDFs (`262d34c`, quality-pass hardening on `main`)
1. **Expand `GpuMaterial` & `TriShading` Attributes** ([material.cuh](../src/materials/material.cuh), [bvh_common.cuh](../src/accel/bvh_common.cuh)):
   - Remove `extraTexId` slot contention; add dedicated texture slots (or compact texture descriptor table) for opacity/alpha, clearcoat roughness/normal, specular factor, sheen color/roughness, iridescence/thickness, anisotropy, volume thickness, occlusion, SSS weight/radius, plus per-texture UV channel & UV transform.
   - Expand `TriShading` (or sidecar vertex attribute stream) with secondary UV (`TEXCOORD_1`), vertex color (`COLOR_0`), MikkTSpace vertex tangents (`TANGENT`), and per-mesh object IDs.
   - Honor `kMatFlagDoubleSided` for backface culling vs. double-sided shading; add shading-normal shadow-terminator compensation; fix bump-map texel step & `bitangentSign`.
2. **OpenPBR 1.0 / PBRT v4 Principled & Microfacet Completeness** ([bsdf_eval.cuh](../src/materials/bsdf_eval.cuh), [microfacet.cuh](../src/materials/microfacet.cuh), [multiscatter_lut.cuh](../src/materials/multiscatter_lut.cuh)):
   - Support continuous `transmission` and `subsurface` weights inside `kPrincipled` (stop destructive hard-switching to `kGlass`/`kSubsurface`).
   - Add energy-preserving EON/Fujii diffuse roughness (all diffuse/principled/plastic/translucent materials), OpenPBR F82 metallic edge tint, full clearcoat (`coat_ior`, `coat_color`, `coat_anisotropy`, `coat_darkening`, `coat_normal`, coat multiscatter), and Zeltner (2022) LTC microfiber sheen with importance sampling.
   - Generate & wire 3D **dielectric multiscatter LUT** `E(cos, rough, eta)` (fixing TIR leakage), add multiscatter importance sampling lobes for `kMetal` & rough `kGlass`, implement exact thin-slab `ThinDielectric` (`R = 2F/(1+F)`, `T = (1-F)/(1+F)` with IOR roughness scaling), add smooth-conductor delta branch, fix anisotropic tangent frame for `kMatFlagAnisoRoughTex`, add rough specular lobe to `kTranslucent`, add Smith `GGX_G` + multiscatter to `kSubstrate`, and support `TransportMode` shading-normal adjoint correction.
   - Add runtime stochastic `MixMaterial` (supporting textured masks & heterogeneous BSDFs), zero-bounce `InterfaceMaterial`, and optional Beckmann/GTR/SGGX/measured/Fourier BSDFs.
   - Wire full texture/normal/bump/procedural/emissive-texture support into `EvalSpecialMaterialsKernel` and `roughMetalTexId` into `EvalMatteKernel`.

### [x] P2.2 Hair, Layered, SSS & Thin-Film Overhaul
3. **Hair BSDF** ([hair_bsdf.cuh](../src/materials/hair_bsdf.cuh)):
   - Pass cross-sectional offset `h ∈ [-1, 1]` from curve intersection; implement full Marschner/Chiang (`gammaO`/`gammaT`, Bravais `eta'`, cuticle tilt `alpha`, longitudinal path lengthening, `-ln(1-melanin)` & direct `sigma_a`/color-inversion modes, accurate Bessel I0, spectral support, Dual Scattering, medulla).
4. **True Stochastic Random-Walk Layered BSDF** ([layered_bsdf.cuh](../src/materials/layered_bsdf.cuh)):
   - Replace heuristic approximation with Guo et al. (2018) / PBRT v4 `LayeredBxDF` (actual Snell refraction, multi-bounce random walk, energy-conserving internal reflection, support for delta/transmissive/stacked bottom layers + textures) and wire into PBRT `coateddiffuse`/`coatedconductor` & MaterialX.
5. **Production Subsurface Scattering** ([sss.cuh](../src/materials/sss.cuh), [wavefront_kernels.cu](../src/gpu/wavefront_kernels.cu)):
   - Give SSS a dedicated walk-step budget (64–256 steps independent of `maxDepth`), rough microfacet entry/exit refraction with `(1/eta)^2` scaling, object-ID boundary checks (prevent corrupting embedded/adjacent objects), textured & spectral interior, Dwivedi guiding, and optional Burley Normalized Diffusion / Tabulated BSSRDF.
6. **Physical Polarized Thin-Film** ([thin_film.cuh](../src/materials/thin_film.cuh)):
   - Implement polarized s/p Airy Fresnel with exact DC/Fourier terms and complex conductor substrate phase shift (`k`), non-air incident medium (`mediumStack`), and enable across `kPrincipled`, `kMetal`, `kGlass`, `kPlastic`, and `kLayered`.

### [x] P2.3 Lighting, Light BVH, Environment Maps, Sky & IES
7. **Unified Power-Weighted Lighting & Light BVH** ([light_bvh.cuh](../src/lights/light_bvh.cuh), [light_bvh_builder.cpp](../src/lights/light_bvh_builder.cpp), [light_eval.cuh](../src/lights/light_eval.cuh)):
   - Insert punctual & analytic lights (and instanced emissive meshes) into the Light BVH (replacing O(N) uniform punctual selection) and weight light-category probabilities by actual power (`Luminance`).
   - Make analytic `kSphere`/`kDisk`/`kQuad` lights BVH-intersectable with full camera/reflection visibility and MIS; upgrade `kDisk` to solid-angle sampling and preserve sheared `kQuad`.
   - Activate `LightBVHNode::cosThetaE` for spot/spread/IES cones, eliminate the 64-bit `BitTrail` depth-63 overflow, add Light BVH refit for animated lights, and integrate textured area light flux + 2D texture importance sampling.
8. **Wire IES & Gobo Lights** ([ies_loader.cpp](../src/lights/ies_loader.cpp)):
   - Connect `LoadIESProfileFromFile` and `kPunctualFlagGobo` to PBRT, USD, glTF, and CLI; support `TILT=INCLUDE`/external tilt, Type A/B/C photometry, 1-channel float texture with horizontal wrap, gobo aspect/roll, and IES importance sampling.
9. **Environment Maps & Physical Sky** ([env_map.cpp](../src/lights/env_map.cpp), [physical_sky.cpp](../src/lights/physical_sky.cpp)):
   - Add **Portal Light** importance sampling for interiors, O(1) alias table / hierarchical MIP env sampling (reducing 8K HDRI VRAM), 3D rotation + RGB tint + multiple infinite lights, and NEE for fallback procedural sky.
   - Upgrade Physical Sky to Hillaire (2020) multi-scattering LUT + analytic sun disk with MIS (deduplicated from `--sun`) + atmospheric aerial perspective + configurable ground albedo/ozone/aerosols.

### [x] P2.4 Participating Media, Sparse Volumes & Nested Dielectrics
10. **OpenVDB / Standard NanoVDB & Volume Pipeline** ([volume_grid.cpp](../src/media/volume_grid.cpp)):
    - Integrate real OpenVDB (`.vdb`) and standard sparse NanoVDB (`.nvdb`) readers + multi-channel `.vol` (`density`, `temperature`, `albedo`/`sigma_s`, `velocity`), FP16/sparse storage, affine transforms, instancing, and wire `LoadVolumeFile` into PBRT/USD/CLI.
11. **Unbiased Volumetric Transport & Mesh-Bounded Media** ([medium.cuh](../src/media/medium.cuh), [medium_stack.cuh](../src/materials/medium_stack.cuh), [wavefront_kernels.cu](../src/gpu/wavefront_kernels.cu)):
    - Unify `MediumInterface` (mesh-bounded interior/exterior media + null boundary surfaces) with `mediumStack` (adding scattering, emission, shadow-ray colored absorption, non-glass `etaI`, reference counting, >4 slots/32-bit `matId`, deterministic priority, and camera initial medium).
    - Replace unweighted RGB averages with Miller et al. (2019) / PBRT v4 path-throughput-weighted spectral tracking (`r_u`/`r_l`), remove 128/256 hard step caps (use RR + hierarchical HDDA), include temperature in majorants, multiply blackbody emission by $\sigma_a(x)$ with true Planck radiance, honor `med.emission` in heterogeneous grids, and remove `maxDist` horizon cutoff on unbounded fog.
    - Add **Equiangular Sampling**, dedicated volume bounce depth limit, volume/primary-scatter AOVs, emissive-volume NEE, and phase functions (dual-HG, Rayleigh, Mie, HG-Draine, spatially varying `g`).

### [x] P2.5 Camera, Multi-Element Lenses, Motion Blur & Ray Differentials
12. **Realistic Multi-Element Camera** ([realistic_camera.cuh](../src/camera/realistic_camera.cuh), [lens_presets.hpp](../src/camera/lens_presets.hpp)):
    - Add PBRT `.dat` / Zemax lens file parser, Gaussian/binary-search focus adjustment (`focalDistance`), stop aperture scaling (`lensRadius`/`aperturediameter`), PBRT per-zone exit-pupil bounding + exact solid-angle radiometry (independent of `vignetteStrength`), skip launching clipped zero-weight rays, configurable sensor size/`screenWindow`/`flipX`, and spectral lens dispersion (chromatic aberration).
13. **SE(3) SLERP Motion Blur & Ray Differentials** ([bvh_common.cuh](../src/accel/bvh_common.cuh), [wavefront_hit_shade.cuh](../src/gpu/wavefront_hit_shade.cuh)):
    - Replace `LerpMatrix3x4` and camera basis lerp with TRS + quaternion SLERP (`AnimatedTransform`), honor actual `[shutterOpen, shutterClose]` interval, support >2 motion keyframes, interpolate vertex normals (`dn0..dn2`) & `uvScale` at `rayTime`, support combined deformation + instance motion blur, and add STBVH/MBVH temporal splits.
    - Propagate full `RayDifferential` (or fix orthographic/realistic/env ray cones) and switch texture lookups to `tex2DGrad` so `maxAnisotropy` actually takes effect.
    - Add fisheye, spherical stereo (ODS), tilt-shift, radial distortion, custom bokeh aperture texture, and cat's-eye vignetting.

---

## P3 — Asset Pipeline, Loaders, Geometry & Procedural Shaders

*Make real-world production assets render accurately out of the box.*

### [x] P3.1 Geometry, Instancing, Animation & Subdivision
1. **Accelerated Curves & Analytic Primitives** ([extra_primitives.cuh](../src/accel/extra_primitives.cuh)):
   - Build a BVH over curves and spheres (removing O(N) brute-force scans in both CWBVH8 and OptiX); implement recursive Bézier/B-spline/Catmull-Rom/ribbon curve intersection with cross-sectional `v` and error-bounded offsets; add partial spheres (`zMin`/`zMax`/`phiMax`), cylinders, cones, disks, paraboloids, point clouds, instancing, motion blur, and volumetric scattering in front of extra primitives.
2. **Multi-Level Instancing & Per-Instance Overrides**: Support nested transform hierarchies, per-instance material overrides, ray visibility masks, and GPU BVH refitting/building (LBVH/PLOC).
3. **Wire & Upgrade Subdivision & Displacement** ([subdiv_displace.cpp](../src/scene/subdiv_displace.cpp)):
   - Wire into PBRT `loopsubdiv`, USD `subdivisionScheme`, MaterialX, and CLI/UI.
   - Add Catmull-Clark quad/n-gon subdivision (or OpenSubdiv), edge/vertex creases & boundary rules, UV-seam & hard-edge preservation, flag/lightId maintenance, HDR/float EXR + BCn + vector displacement, wrap-mode support, crack-free material-boundary displacement, and adaptive screen-space tessellation.
4. **Animation & Skinning Upgrades** ([animation.cpp](../src/scene/animation.cpp)):
   - Fix normal skinning (inverse-transpose + zero-weight fallback), add morph-target normal/tangent deltas, 8-bone (`JOINTS_1`/`WEIGHTS_1`) & Dual-Quaternion Skinning, GPU compute skinning, multi-clip selection/blending, cycle protection & bounds checks, and camera/light/material animation (`KHR_animation_pointer`) with LightBVH refit.
5. **Fix Multi-File Scene Merge** ([scene_loader.cpp](../src/scene/scene_loader.cpp)) & `AutoFrameCamera`: Remap `layerBottomMatId`, `profileTexId`, `AnimNode::instanceIndices`, `DeformableMeshBinding::triStart`; pad/align `triMotion`/`instanceEndTransforms`; merge `usePhysicalSky`; include `curves`/`spherePrims` in `AutoFrameCamera`; relax hardcoded `1e-10f` micro-triangle culling.

### [x] P3.2 Texture Pipeline & Procedural Shader Graph
6. **Texture Formats, Filtering & DDS** ([texture.cpp](../src/scene/texture.cpp), [dds_loader.cpp](../src/scene/dds_loader.cpp)):
   - Add `.exr` textures (via bundled `tinyexr`), 16-bit PNG (`stbi_load_16`), embedded HDR (`stbi_loadf_from_memory`), `.ktx2`/BasisU, `.tif`, `.webp`, UDIM multi-tile lookup, and CPU BCn block decompression (fixing DDS emissives/displacement/baking).
   - Add independent U/V wrap + `MIRRORED_REPEAT`, point filtering, premultiplied-alpha & normal-map/Toksvig mipmap generation, complete BCn mip chains, accurate mipmap VRAM accounting, and missing DDS DXGI/signed-BCn/cubemap/array formats.
7. **Arbitrary-Depth Multi-Channel Procedural Shader Graph** ([procedural_shader.cuh](../src/scene/procedural_shader.cuh)):
   - Replace depth-2 limit with iterative stack/topological DAG evaluation; allow procedural outputs to drive roughness, metallic, normal/bump (analytic/FD gradients), displacement, opacity, emission, clearcoat, sheen, iridescence, and SSS.
   - Pass UV, object-space (`Pref`), and ray-cone differentials for anti-aliased filtering & mipmapped triplanar (with UDN/RNM normal blending & sharpness).
   - Expand node catalog (Simplex/Value/Gabor, turbulence/ridged/domain warp, Voronoi F2/edges/cell-ID/jitter, multi-stop spline ColorRamp, masked Mix + blend modes, full Math/HSV/AO/Curvature/Fresnel/Image/UV) and wire into PBRT, MaterialX, and USD loaders.

### [x] P3.3 Scene Format Loaders Parity
8. **glTF 2.0 / GLB** ([gltf_loader.cpp](../src/scene/loaders/gltf_loader.cpp)):
   - Per-texture UV sets & `KHR_texture_transform`, `COLOR_0`/`TANGENT`/`JOINTS_1`/`WEIGHTS_1`, `data:` base64 URIs, `occlusionTexture`, non-triangle topologies, full material extension textures (`sheen`, `iridescence`, `clearcoat`, `anisotropy`, `specular`, `volume`, `pbrSpecularGlossiness` alpha), `KHR_materials_unlit` / `diffuse_transmission` / `variants`, Draco/meshopt/BasisU/WebP, multiple scenes, camera aspect/clipping, and fix matrix-authored `AnimNode` & instanced skinned meshes.
9. **PBRT v3 / v4** ([pbrt_loader.cpp](../src/scene/loaders/pbrt_loader.cpp)):
   - Implement all `LightSource` types (`point`, `spot`, `distant`, `projection`, `goniometric`, `portal`), `ObjectBegin`/`ObjectInstance` via true TLAS instances, `ActiveTransform` inside `WorldBegin`, full `MakeNamedMedium` + `MediumInterface`, `loopsubdiv` + analytic shapes (`cylinder`/`cone`/`paraboloid`/`disk` params/`sphere` analytic/`curve` bases & ribbons), `normalmap`, `CoordinateSystem`, `Film`/`Sampler`/`Integrator`/`PixelFilter` directives, fixed relative `Include` + cycle guard, and full `disney`/`uber`/`coateddiffuse`/`coatedconductor`/`subsurface`/`mix` mappings.
10. **OpenUSD** ([usd_loader.cpp](../src/scene/loaders/usd_loader.cpp)):
    - Support `.usdc`/`.usd`/`.usdz` + composition arcs (`subLayers`, `references`, `payload`, `variants`, `PointInstancer`) — ideally via OpenUSD/TinyUSDZ integration; fix `faceVarying` normals & UVs, `upAxis`/`metersPerUnit`, full `xformOpOrder`/`orient`, `UsdUVTexture` + `.connect` + MaterialX-in-USD, `DomeLight`/`DiskLight`/`ShapingAPI` + `DistantLight -Z`, `GeomSubset`, `emissiveColor`, `.timeSamples`, and `UsdGeomCamera` apertures/ortho.
11. **MaterialX** ([mtlx_loader.cpp](../src/scene/loaders/mtlx_loader.cpp)):
    - Wire into `scene_loader.cpp` & USD, replace substring scanner with real XML parser, compile `<nodegraph>` / `<image>` / `<normalmap>` / `<displacement>` / BSDF nodes, and support full OpenPBR 1.0 + `standard_surface` inputs.
12. **OBJ / PLY & Additional Formats** ([obj_loader.cpp](../src/scene/loaders/obj_loader.cpp), [ply_loader.cpp](../src/scene/loaders/ply_loader.cpp)):
    - OBJ/MTL: load `map_Ks`, `map_Ns`, `map_Bump`/`norm`, `disp`, `map_d`, `map_Pr`, `map_Pm`, `map_Ps`, `map_Ke`, texture options, proper `dissolve` alpha-blending, smoothing groups, and vertex colors.
    - PLY: vertex colors, per-face UVs/matIDs, point clouds, negative-det winding flip, optional smooth normals.
    - Optional new formats: `.fbx`, `.abc` (Alembic), `.stl`.

---

## P4 — Studio Workflow, Post-Processing, UX & Advanced Integrators

*High-value production features for artists, look-dev, and difficult lighting transport.*

### [x] P4.1 Advanced Light Transport & Production Passes
1. **Bidirectional / Photon Integrator**: Add **SPPM (Stochastic Progressive Photon Mapping)** or **VCM / BDPT** for robust SDS caustics (underwater caustics, mirror-reflected glass caustics) where unidirectional PT and SMS struggle.
2. **Production Compositing & Look-Dev Passes**:
   - **Light Path Expressions (LPE)** and **Light Groups** (per-light relighting AOVs).
   - **Cryptomatte** ID/coverage export.
   - **Shadow Catcher**, **Holdout / Matte**, **per-object/per-light Ray Visibility Flags**, and **Light/Shadow Linking**.
   - **Render Region / Crop Window**, separate ray-type max bounce limits (diffuse/glossy/transmission/volume/SSS), and path regularization.

### [x] P4.2 Post-Processing, Color Management & Image I/O
3. **Production Bloom & Tonemapping** ([postprocess.cuh](../src/gpu/postprocess.cuh), [wavefront_kernels.cu](../src/gpu/wavefront_kernels.cu)):
   - Replace fixed 2-pass blur with a resolution-independent mipmap-pyramid Bloom (works in Tier 3 tiled mode, runs post-exposure, soft knee, bilinear upscale, optional EXR bake).
   - Add **OpenColorIO (OCIO)** / 3D LUT / wide-gamut color spaces (ACEScg, Rec.2020, Display P3), AgX look presets (Punchy/Golden), white balance / color grading, and transparent background alpha export.
4. **Image I/O Upgrades** ([image_io.cpp](../src/display/image_io.cpp)):
   - Add compressed (ZIP/PIZ/DWAA/RLE) and 16-bit HALF Multi-Layer EXR with camera/render metadata; add interactive Multi-Layer EXR export (at full resolution, never interactive sub-res); add 16-bit PNG, JPEG, PFM, and Radiance `.hdr` export.

### [x] P4.3 Interactive Viewport & CLI Polish
5. **CLI Completeness** ([main.cpp](../src/main.cpp)):
   - Add `--help` / `-h` and reject unknown flags.
   - Turn `--benchmark` into a real multi-trial benchmark harness (warmup, mean/median/p95 ms, Mrays/s, CSV/JSON output).
   - Expose missing engine flags: `--rr-start-depth`, `--restir-candidates`, `--restir-spatial`, `--adaptive-min-spp`, `--filter-radius`, `--aov`, `--crop`, `--max-time`, `--camera-type`, `--aperture-rotation`, `--focal-length`.
6. **Interactive UI & Viewport UX** ([preview_window.cpp](../src/display/preview_window.cpp)):
   - Expose all existing engine controls in ImGui: physical sky/sun, fog, realistic lens presets/blades/vignette/shutter, bloom threshold, ReSTIR/adaptive/filter tuning, animation Play/Pause/speed, Save Multi-Layer EXR.
   - Add click-to-focus autofocus, pixel inspector HUD (RGB/luminance/depth/object-ID), interactive crop marquee, target SPP auto-stop, drag-and-drop / native file picker, live material & light inspector, film aspect-ratio lock, and OpenGL shader compile/link error checks.

---

## P5 — Test Oracles, Verification Tooling & Cross-Platform Core

*Execute continuously alongside P0–P4 to lock in regressions and expand platform reach.*

### [x] P5.1 Test Suite & Verification Rigor (`a8c607b`)
1. **Replace Smoke Tests with Ground-Truth Oracles** ([test_core.cu](../tests/test_core.cu)):
   - Add reference unbiasedness, white-furnace energy conservation, reciprocity, PDF-consistency, analytical transmittance, and variance-reduction oracles for: ReSTIR GI, Path Guiding, SMS (refractive + reflective), Spectral vs. RGB, Hair, Layered, SSS, Nested Dielectrics (both spheres), Motion Blur (vertex + instance + SLERP + skinning/morphs), Ray Cones inside `WavefrontIntegrator`, and Heterogeneous Volumes (CWBVH8 + OptiX parity).
   - Expand `TestCWBVHOracleAllScenes` to include `kVolumes` and `kShowcase`.
   - Add full loader unit tests (glTF extensions, USD, MaterialX, all DDS formats, PBRT directives, PLY) + negative/malformed-input error tests.
   - Add golden-image regression (FLIP/SSIM/PSNR), $O(1/\sqrt{N})$ convergence checks, VRAM-leak rebuild stress tests, and eliminate hardcoded paths / leftover `build/` temp files.
2. **Harden Scripts & Sanitizer Coverage** ([check_gpu_rules.py](../scripts/check_gpu_rules.py), [verify.ps1](../scripts/verify.ps1), [fetch_deps.py](../scripts/fetch_deps.py), [gen_sample_assets.py](../scripts/gen_sample_assets.py)):
   - Cover all 10 GPU struct headers and all 14 missing CUDA array/texture/stream APIs in `check_gpu_rules.py`; fail `--check-ptxas` if `build.log` contains 0 `ptxas` entries.
   - Auto-discover `.cpp` files for `clang-tidy` in `verify.ps1`, enforce 0 compiler warnings in `build.log`, and run `compute-sanitizer` (`memcheck`, `racecheck`, `initcheck`, `synccheck`) across `test_core.exe` and feature scenes (OptiX, TLAS, ReSTIR DI/GI, Path Guiding, SMS, Spectral, Volumes).
   - Pin all dependency commits/tags with SHA-256 checksums in `fetch_deps.py`; expand `gen_sample_assets.py` to generate `.usda`, `.mtlx`, `.dds`, animated `.glb`, `.vol`, and `.ies` test assets.

### [x] P5.2 Core Math, Memory & Cross-Platform Portability
3. **Core Library Hardening** ([math.cuh](../src/core/math.cuh), [transform.hpp](../src/core/transform.hpp), [arena.hpp](../src/core/arena.hpp), [device_buffer.cuh](../src/core/device_buffer.cuh), [cuda_check.cuh](../src/core/cuda_check.cuh)):
   - Strong types for `Point3f`/`Vec3f`/`Normal3f`; add `Quaternion`, `RayDifferential`, `Bounds2*`, `Vec2i`/`Vec3i`, `EFloat`/`Interval`, `DifferenceOfProducts`, `RGBColorSpace`, guarded `TanTheta`/`Tan2Theta`, and complete `Bounds3f`/`Vec2f`/`Vec4f` APIs.
   - Make `Transform`/`AnimatedTransform` `PBRT_HD` with cached `{m, mInv}` and pivoted FP64 matrix inversion.
   - Add `DeviceBuffer::UploadAsync`, `PinnedBuffer`, and stream-ordered `cudaMallocAsync`; fix `Arena` `alignof(T) > 16`, destructors, and OOM checks; add `CUDA_SYNC_CHECK` / `PBRT_ASSERT` / `fflush(stderr)`.
4. **Cross-Platform & Multi-Architecture Builds** ([CMakeLists.txt](../CMakeLists.txt)):
   - Remove hardcoded Windows paths, `_aligned_malloc`, `<windows.h>`, and `sm_86`-only OptiX PTX target; add Linux support and configurable `CMAKE_CUDA_ARCHITECTURES` (`sm_75`, `sm_86`, `sm_89`, `sm_90`, `sm_100`).
