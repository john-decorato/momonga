---
name: gpu-perf-verify
description: >-
  Build, verify CUDA register pressure and zero-spill PTXAS compliance, run
  fast host BSDF and full CUDA unit/oracle tests, execute compute-sanitizer
  checks, audit milestone diffs, and benchmark headless renders. Use for any
  BSDF, material, CUDA kernel, integrator, or milestone verification task.
---

# GPU Performance & Verification Runbook

Run these exact verification steps from `C:\Users\jd537\Projects\pbrt-wavefront`. Always invoke Python via `C:\Users\jd537\AppData\Local\Python\bin\python.exe` (never bare `python`).

## Fast Iteration Order (Before Full `verify.ps1`)

Iterate fast using the real split suites (never throwaway `%TEMP%` harnesses or skipped gates):

1. **Host+Device BSDF & Math Changes (`src/materials/*.cuh`, `src/core/math.cuh`, `src/sampling/*.cuh`)**:
   - Rebuild and run the full standalone MSVC host C++ test target (zero NVCC rebuild):
     ```powershell
     cmd /c 'call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" > nul && cmake --build build --target test_host'
     .\build\test_host.exe
     ```
2. **CUDA Kernel, Shading & GPU Oracle Changes (`src/gpu/*.cu`, `src/gpu/*.cuh`, `src/accel/*.cu`, `tests/test_gpu_*.cpp`)**:
   - Build `momonga` + `test_core`, verify zero warnings/zero spills on the full binary, run `run_clang_tidy.py` whenever adding or editing host `.cpp` files (especially new TUs in `pbrt_host`), and run the full `test_core.exe`:
     ```powershell
     cmd /c 'set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin;%PATH%" && call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" > nul && cmake --build build --target momonga test_core > build\build.log 2>&1'
     C:\Users\jd537\AppData\Local\Python\bin\python.exe scripts/check_gpu_rules.py --root . --check-ptxas build/build.log --check-warnings build/build.log --require-ptxas --ptxas-exe build/momonga.exe
     C:\Users\jd537\AppData\Local\Python\bin\python.exe scripts/run_clang_tidy.py --root .
     .\build\test_core.exe
     ```
   - Note: `--filter` in `test_host.exe` / `test_core.exe` always exits with code 2 (`INCOMPLETE`) so filtered runs can never be treated as a passing gate.
3. **Fast Visual & Diff Check (Before Full Sanitizer Matrix)**:
   - Whenever shading, material, or integrator kernels change, run a quick headless `verify-momonga` render + diff heatmap (and visually inspect the PNGs) before the full `verify.ps1` run so visual bugs (frozen seeds, miswired textures, black pixels) are caught early.
4. **Full Mandatory Gate (Unconditional, Zero Skip Flags)**:
   - Run the complete automated verification suite before claiming completion:
     ```powershell
     powershell -ExecutionPolicy Bypass -File scripts/verify.ps1
     ```

## Oracle & Pre-Commit Audit Gate

Before declaring any BSDF, material, integrator, or milestone change complete:

- **BSDF & Integrator Invariants**: Every new BSDF/material/integrator path must assert:
  - `Sample` vs `Eval` PDF and value agreement (`!bs.isDelta`),
  - Directional-albedo energy conservation across **mixed** parameter combinations AND separate reflection vs. transmission splits (not just total sum, so clamped internal reflectance like `ratioR = 0` cannot hide behind a passing total),
  - GPU RGB-vs-`--spectral` parity,
  - Primary AOV buffer assertions (`linearAlbedo`, `linearNormal`, `hitSamples`) whenever touching primary hits, alpha/opacity, or pass-through interfaces.
- **No Unverified Noise Dismissals**: Never dismiss structured regions in a diff heatmap or AOV error map as Monte Carlo noise without isolating per-region signed mean bias against a higher-SPP or reference render.
- **No Unmeasured Launch-Bounds Occupancy Drops**: Never lower `__launch_bounds__` occupancy (for example `(128, 3)` -> `(128, 2)`) to clear a register spill without benchmarking before/after Mrays/s on `cornell` and `materials` and reporting the occupancy tradeoff.
- **No Unchecked Per-Sample Syncs or Baseline Throughput Regressions**: Never add unconditional per-sample `cudaStreamSynchronize()` calls inside `WavefrontIntegrator::EnqueueTileBounceRange` or allocate optional per-ray queue buffers for features inactive in a scene. Immediately after modifying `wavefront_integrator.cpp` or `wavefront_queues.cuh` (before running full `verify.ps1`), benchmark `cornell` and `materials` against saved baselines via `scripts/tools/gpu_profiler.py bench --compare ... --max-regression-pct 10` to catch pipelining stalls early.
- **Read-Only Diff Audit**: Run one read-only `git diff` audit against the milestone spec before the final verification gate to catch unwired struct/material fields, channel mismatches, and untested branches.

## Full Verification Steps

1. **Configure & Build (MSVC 18 + Ninja + CUDA 13.5)**:
   Run via `cmd /c` calling `vcvars64.bat`, adding Ninja and CUDA 13.5 `bin` to `PATH`, building into `build/`, and saving output to `build/build.log`.
2. **GPU Lint, Zero-Warning & `ptxas` Register-Spill Gate**:
   ```powershell
   C:\Users\jd537\AppData\Local\Python\bin\python.exe scripts/check_gpu_rules.py --root . --check-ptxas build/build.log --check-warnings build/build.log --require-ptxas --ptxas-exe build/momonga.exe
   ```
   Confirm **0 violations**, **0 compiler warnings**, and **0 bytes spill stores/loads** for all wavefront kernels (when an incremental build skips `wavefront_kernels.cu`, `--ptxas-exe build/momonga.exe` inspects the live production binary via `cuobjdump`).
3. **Formatting & Static Analysis**:
   - `clang-format.exe --dry-run --Werror` on all `src/` and `tests/` files (or `cmake --build build --target lint`).
   - `scripts/run_clang_tidy.py --root .` (parallel `clang-tidy` across CPU cores with `WarningsAsErrors: '*'`).
   - `scripts/audit_test_signal.py --root . --fail-on-hazards` (verifies zero silent skips, zero smoke-only tests, zero orphan/duplicate tests, zero untracked artifact dumps).
4. **Unit & Oracle Tests (Full Unfiltered Suites)**:
   - Host suite: `build/test_host.exe`
   - GPU suite: `build/test_core.exe` (both suites run all oracles strictly with zero skips and fail non-zero if `--filter` skips any test).
5. **CUDA Compute Sanitizer**:
   Run `powershell -ExecutionPolicy Bypass -File scripts/verify.ps1` to execute all 6 unconditional gates including `memcheck`, `racecheck`, `initcheck`, and `synccheck` across `cornell`, `volumes`, `showcase --spectral 1`, and `many_lights --restir 1`.
6. **Headless Benchmarks & Visual Verification**:
   Render `cornell`, `materials`, and `many_lights` at `800x600`, `64 SPP`, `--denoise 1 --benchmark`, inspect Mrays/sec, and perform end-to-end visual/EXR/heatmap verification using the [`verify-momonga`](../verify-momonga/SKILL.md) skill and [`scripts/tools/render_inspector.py`](../../../scripts/tools/render_inspector.py) (`stats`, `diff`, `aov-sheet`, `crop`).

## Windows & CUDA Toolchain Gotchas

- **PowerShell 5.1 & `cmd /c` Quoting**: Pass `vcvars64.bat` chains via a single-quoted PowerShell string variable (`$cmd = 'call "..." && ...'; cmd /c $cmd`) or Python `subprocess.run(cmd, shell=True)`. For multi-line Python snippets, pipe a here-string to stdin (`@' ... '@ | & $Python -`) or run a script file instead of inline `-c "..."`.
- **No Anonymous-Namespace `__global__` Kernels**: Never place `__global__` kernels inside `namespace { ... }` in `.cu` files; `nvcc` host stubs trigger MSVC `C4211` (`redefined extern to static`) under `/W4 /WX`. Use a named namespace instead.
- **Byte-Exact File Restoration**: Scripts that temporarily modify and restore repo files (e.g. mutation probes) must use `Path.read_bytes()` / `Path.write_bytes()` so `core.autocrlf=true` line endings stay untouched.
- **Device `__noinline__` ABI Spill Trap (`sm_86`)**: Under tight `__launch_bounds__` (e.g. `(128, 3)` at 168 regs), passing large by-value views (`DeviceSceneView`, `FilmBuffer::View`), `const&` structs, or multiple output pointers across a `PBRT_D_NOINLINE` / `PBRT_HD_NOINLINE` boundary—or duplicating heavy spectral calls like `EvalRgbOrSpd4` across branches—causes `ptxas` ABI local-memory spills (`LOCAL > 0`). Keep new optional scene descriptors behind compact device pointers on `DeviceSceneView`, keep `__noinline__` boundaries narrow (small POD / packed `float4`/`uint4` values) or inline hot NEE helpers, and unify shared spectral emission tails into one call site.
- **Verification Denominators & Post-Edit Re-Runs**: Treat skipped, unmatched, or build-failed probes in any test or mutation harness as failures rather than shrinking the denominator, and re-run `scripts/verify.ps1` on the actual final tree after any post-review fix.
