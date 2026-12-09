# `Momonga` — Project Rules & Architecture Invariants

This workspace builds **Momonga**, a **PBRT v3-inspired C++20 + CUDA 13.5 Wavefront GPU Path Tracer** targeting NVIDIA Ampere (`sm_86`, RTX 3080).

## Core Architecture Invariants
1. **PBRT v3 Mathematical & Numerical Rigor**:
   - Use right-handed coordinates (`Point3f`, `Vec3f`, `Normal3f`, `Bounds3f`, `Ray`).
   - Always offset spawned shadow and bounce rays with `OffsetRayOrigin(p, pError, n, w)` using floating-point error bounds (`Gamma(n)`), never arbitrary magic epsilons.
   - Use PBRT v3 watertight ray-triangle intersection (Woop et al. 2013) with sheared coordinates.
2. **Wavefront SoA Architecture**:
   - No mega-kernel path tracing. Keep pipeline stages separated (`GenerateCameraRays`, `TraceClosestHit`, `HandleMissRays`, `HandleAreaLightHits`, `EvalMatte`, `EvalGlossy`, `EvalGlassMirror`, `EvalSpecialMaterials`, `StepSubsurface`, `SampleMedium`, `TraceShadowRays`, `UpdateAdaptiveVariance`, `ResolveAOVAndTonemap`).
   - All wavefront queues use Structure-of-Arrays (SoA) layouts for coalesced 128-byte warp memory transactions.
   - Partition shading by `MaterialCategory` (`kMatte`, `kGlossy`, `kGlassMirror`, `kSpecial`) with zero virtual dispatch on the GPU.
3. **Acceleration Structures**:
   - Geometry: Primary **NVIDIA OptiX** hardware ray tracing backend with two-level TLAS/BLAS instancing, motion blur & refit, hardware curves, and custom two-sided sphere intersection, paired with an Intel Embree 4 CPU SAH BVH collapsed into 8-wide quantized **CWBVH8** (`CWBVHNode`, 80 bytes, `alignas(16)`), split into hot `TriGeom` and cold `TriShading`.
   - Lights: Conty Estevez & Kulla **Light BVH** for $O(\log N)$ area light sampling and MIS evaluation via parent bit-trails.
4. **Toolchain & Exact Paths (Windows)**:
   - MSVC environment: `"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"`
   - Ninja: `"C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"`
   - Python 3.14: `"C:\Users\jd537\AppData\Local\Python\bin\python.exe"` (NEVER invoke bare `python` on Windows — it hits a broken WindowsApps alias).
   - `clang-format` / `clang-tidy`: `C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\Llvm\x64\bin\`
   - `compute-sanitizer`: `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\compute-sanitizer\compute-sanitizer.exe`

## Mandatory Verification Before Completion
After any code edit to `src/` or `tests/`:
1. Build with Ninja (`build/build.log`) with zero warnings.
2. Run `C:\Users\jd537\AppData\Local\Python\bin\python.exe scripts/check_gpu_rules.py --root . --check-ptxas build/build.log --check-warnings build/build.log --require-ptxas` — must report 0 violations, 0 warnings, and 0 kernel register spills.
3. Run `build/test_core.exe --strict-oracles` — all unit and oracle tests must pass.
4. For GPU kernel/memory changes, run `compute-sanitizer --tool memcheck` and `--tool racecheck` on `build/momonga.exe --headless --scene cornell --width 256 --height 256 --spp 4 --output build/sanity_memcheck.png` (or run `powershell -ExecutionPolicy Bypass -File scripts/verify.ps1 -ExtendedSanitizer -StrictOracles -RequirePtxas` for the complete gate).

## Session Pickup
- Check `docs/ROADMAP.md` for milestone order, completion status, dependencies, and exit criteria.
- Check `decisions.tsv` for prior architectural choices, measured metrics, and verified parameters, and append one row per milestone or change.
- Resume work in fresh focused sessions (one milestone per session, currently starting at `P2.2`).
