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

## Fast Pre-Check Order (Before Full `verify.ps1`)

Iterate fast before paying for a full CUDA test rebuild and sanitizer matrix:

1. **Host+Device BSDF & Math Changes (`src/materials/*.cuh`, `src/core/math.cuh`, `src/sampling/*.cuh`)**:
   - Rebuild and run the standalone MSVC host C++ test target first (seconds instead of a multi-minute NVCC rebuild; or use a `%TEMP%` `cl.exe` harness for isolated micro-checks):
     ```powershell
     cmd /c 'call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" > nul && cmake --build build --target test_host'
     .\build\test_host.exe
     ```
2. **CUDA Kernel & Shading Changes (`src/gpu/*.cu`, `src/gpu/*.cuh`, `src/accel/*.cu`)**:
   - Run the fast kernel gate (`--target momonga` + zero-warning/zero-spill PTXAS gate + `clang-format`, skipping `test_core` / `clang-tidy` / sanitizer) while iterating on register pressure:
     ```powershell
     powershell -ExecutionPolicy Bypass -File scripts/verify.ps1 -FastKernelGate
     ```
3. **Fast Visual & Diff Check (Before Paying for Full Sanitizer Matrix)**:
   - Whenever shading, material, or integrator kernels change, run a quick headless `verify-momonga` render + diff heatmap (and visually inspect the PNGs) right after `-FastKernelGate` and *before* the full sanitizer run so visual bugs (frozen seeds, miswired textures, black pixels) are caught before paying for a full `test_core` + `clang-tidy` + extended sanitizer cycle.
4. **Full Mandatory Gate (Once Fast Loops and Visual Checks Are Green)**:
   - Run the complete automated verification suite before claiming completion:
     ```powershell
     powershell -ExecutionPolicy Bypass -File scripts/verify.ps1 -ExtendedSanitizer -StrictOracles -RequirePtxas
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
   - `clang-tidy.exe` on host `.cpp` files using `build/compile_commands.json`.
4. **Unit & Oracle Tests**:
   - Fast host check: `build/test_host.exe`
   - Complete suite: `build/test_core.exe --strict-oracles` (verifying all host + GPU/CUDA oracles pass with `failed=0`).
5. **CUDA Compute Sanitizer**:
   Run `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\compute-sanitizer\compute-sanitizer.exe`:
   - `--tool memcheck --error-exitcode 1 build/momonga.exe --headless --scene cornell --width 256 --height 256 --spp 4 --output build/sanity_memcheck.png`
   - `--tool racecheck --error-exitcode 1 build/momonga.exe --headless --scene cornell --width 256 --height 256 --spp 4 --output build/sanity_racecheck.png`
   Or run the full automated verification runner (`powershell -ExecutionPolicy Bypass -File scripts/verify.ps1 -ExtendedSanitizer -StrictOracles -RequirePtxas`).
6. **Headless Benchmarks & Visual Verification**:
   Render `cornell`, `materials`, and `many_lights` at `800x600`, `64 SPP`, `--denoise 1 --benchmark`, inspect Mrays/sec, and perform end-to-end visual/EXR/heatmap verification using the [`verify-momonga`](../verify-momonga/SKILL.md) skill and [`scripts/tools/render_inspector.py`](../../../scripts/tools/render_inspector.py) (`stats`, `diff`, `aov-sheet`, `crop`).
