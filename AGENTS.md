# `Momonga` — Project Rules & Architecture Invariants

Momonga is a PBRT v3/v4-inspired C++20 + CUDA 13.5 wavefront GPU path tracer targeting NVIDIA Ampere (`sm_86`, RTX 3080).

## Core Invariants (Judgment Calls Not Caught by Static Lints)
1. **Right-handed PBRT math**: Use `Point3f`/`Vec3f`/`Normal3f`/`Bounds3f`/`Ray`, watertight sheared ray-triangle intersection (Woop et al. 2013), and `OffsetRayOrigin(p, pError, n, w)` via `Gamma(n)` — never magic ray-offset epsilons.
2. **Wavefront SoA pipeline**: Keep stages separated (no mega-kernel), store wavefront queues in coalesced SoA layouts, and partition shading by `MaterialCategory` with zero GPU virtual dispatch.
3. **Dual backend parity**: Keep NVIDIA OptiX hardware ray tracing and Embree-built 8-wide CWBVH8 at numerical parity across geometry, motion blur, media, and curves/spheres.
4. **Standard binary formats & visual proof**:
   - Before writing a custom binary codec/container parser (WebP, BasisU, OpenUSD, Draco, OCIO, etc.), check whether a permissive pinned third-party library belongs in `scripts/fetch_deps.py` first.
   - Always embed verified render PNGs/diff heatmaps in a user-facing artifact when reporting a rendering milestone.
5. **Windows toolchain exact paths**:
   - MSVC: `"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"`
   - Ninja: `"C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"`
   - Python 3.14: `"C:\Users\jd537\AppData\Local\Python\bin\python.exe"` (never invoke bare `python` on Windows — hits a broken WindowsApps alias)
   - `clang-format` / `clang-tidy`: `C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\Llvm\x64\bin\`
   - `compute-sanitizer`: `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\compute-sanitizer\compute-sanitizer.exe`

## Rule Enforcement Table
After any edit to `src/` or `tests/`, run `powershell -ExecutionPolicy Bypass -File scripts/verify.ps1` (unconditional, zero skip switches).

| Rule | Enforced By |
|---|---|
| Zero warnings (`/W4 /WX`, NVCC) | `scripts/check_gpu_rules.py --check-warnings` |
| Zero FP64 / bare float literals in `.cu`/`.cuh` | `scripts/check_gpu_rules.py` |
| `CUDA_CHECK` on all CUDA API calls | `scripts/check_gpu_rules.py` |
| `static_assert` size/alignment, zero unwired fields, zero new `allow-host-only` suppressions, & zero-initialized `pad*` on all `alignas(16)` GPU structs | `scripts/check_gpu_rules.py` (auto-discovered) |
| Zero `ptxas`/`cuobjdump` register spills across all production kernels | `scripts/check_gpu_rules.py --require-ptxas --ptxas-exe build/momonga.exe` |
| `optix_programs.cu` transitive headers listed in `CMakeLists.txt` `DEPENDS` | `scripts/check_gpu_rules.py` |
| OptiX/CWBVH8 `IsExtraPrimVisible`, `numPayloadValues`, named `optixTrace` SBT/ray constants, & `bvh_common.cuh` sentinels | `scripts/check_gpu_rules.py` + `optix_launch_params.cuh` + `bvh_common.cuh` |
| Cross-CTA `__threadfence()` + atomics L1 bypass (`__ldcg`/`__stcg`) | `scripts/check_gpu_rules.py` |
| Structural `CliOptions` -> `LaunchOptions` -> `RenderSettings` composition, strict CLI enum rejection (zero silent `ParseEnumDescriptor` fallbacks), & shared `LoadAndPrepareScene` | Types + `scripts/check_gpu_rules.py` |
| `SceneData` parallel material encapsulation (`AddMaterial`/`EnsureMaterialExt`/`CloneMaterial`), merge coverage, `InvalidateMeshTopologyDerivedData`, & `AppendMaterialXResult` | `scripts/check_gpu_rules.py` + `src/scene/scene.hpp` |
| Single source of truth for `PBRT_HD_NOINLINE`, FP16/sRGB (`core/math.cuh`), tangent-normal decode (`DecodeTangentNormalTexel`), & string/IO helpers (`core/io_utils.hpp`) | `scripts/check_gpu_rules.py` |
| No unconditional `cudaStreamSynchronize` inside `EnqueueTileBounceRange` | `scripts/check_gpu_rules.py` |
| No static per-pixel seeds in stochastic layered PRNG sinks; no unresolved AOV reads | `scripts/check_gpu_rules.py` |
| No silent test skips, orphan/duplicate tests, smoke-only tests, gate-skirting flags, or blank lines in `decisions.tsv` latest stretch | `scripts/check_gpu_rules.py` + `scripts/audit_test_signal.py --fail-on-hazards` |
| Chromatic visual diff gates (`--min-rmse`, `--max-psnr`) & degenerate all-black diff rejection | `.agents/skills/verify-momonga/scripts/verify_momonga.py` |
| Formatting, cached parallel `clang-tidy` (`WarningsAsErrors: '*'`), host/GPU oracles, 11-check `compute-sanitizer` (incl. LBVH+subdiv, CWBVH8 showcase, & textured glTF) | `scripts/verify.ps1` |

## Session Pickup
- Check `docs/ROADMAP.md` for the next pending milestone, dependencies, and exit criteria.
- Check `decisions.tsv` for prior architectural choices and measured metrics, and append one row per milestone or architectural change.
