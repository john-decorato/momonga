---
name: gpu-perf-verify
description: >-
  Fast host-vs-GPU build iteration, BSDF/integrator physics oracle criteria,
  CUDA sm_86 register-spill avoidance patterns, multi-trial headless benchmarking,
  and pre-completion verification for Momonga. Use for any BSDF, material,
  CUDA kernel, integrator, or milestone verification task.
---

# GPU Performance & Verification Runbook

## Fast Iteration Order (Before `scripts/verify.ps1`)

Use `powershell -ExecutionPolicy Bypass -File scripts/dev.ps1` so MSVC `vcvars64.bat`, CUDA 13.5 PATH, `ptxas` watchdog, and Python 3.14 are wired automatically:

1. **Host+Device BSDF & Math** (`src/materials/*.cuh`, `src/core/*.cuh`, `src/sampling/*.cuh` — MSVC-only, ~4s):
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/dev.ps1 test host --build
   ```
2. **CUDA Kernels & GPU Oracles** (`src/gpu/*.cu`, `src/accel/*.cu`, `tests/test_gpu_*.cpp`):
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/dev.ps1 build --target momonga
   powershell -ExecutionPolicy Bypass -File scripts/dev.ps1 test core --build
   powershell -ExecutionPolicy Bypass -File scripts/dev.ps1 lint --changed
   ```
   For targeted sanitizer runs on a single new GPU kernel/test before full `verify.ps1`:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/dev.ps1 sanitize --tool memcheck --filter <TestName>
   powershell -ExecutionPolicy Bypass -File scripts/dev.ps1 sanitize --tool initcheck --filter <TestName>
   ```
3. **Visual Diff**: After shading/material/camera/integrator edits, run a quick `verify-momonga` render + diff heatmap before the full sanitizer pass.
4. **Benchmarks**: After touching `wavefront_integrator.cpp`, `wavefront_queues.cuh`, or `__launch_bounds__`, compare `cornell` and `materials` (`800x600`, `64 spp`) via `scripts/tools/gpu_profiler.py bench --trials 3 --compare <baseline.json> --max-regression-pct 10 --out <out.json>`. Never act on a single-trial regression under desktop GPU boost jitter without checking 3-trial median and spread.

## Oracle & Pre-Commit Standards

- **BSDF & Integrator Invariants**: New paths must assert:
  - `Sample` vs `Eval` PDF and value agreement (`!bs.isDelta`),
  - Directional-albedo energy conservation across mixed parameters AND separate reflection vs. transmission splits (so a zeroed branch cannot hide behind total energy),
  - GPU RGB-vs-`--spectral` parity and OptiX-vs-CWBVH8 parity,
  - Primary AOV assertions (`linearAlbedo`, `linearNormal`, `hitSamples`) when touching primary hits, opacity, or pass-through interfaces.
- **No Unverified Noise Dismissals**: Isolate per-region signed mean bias against a reference render before dismissing structured diff heatmap regions as Monte Carlo noise.
- **No Unmeasured Occupancy Drops**: Benchmark before/after Mrays/s on `cornell` and `materials` before lowering any `__launch_bounds__` occupancy ceiling.
- **Read-Only Diff Audit**: Run one read-only `git diff` audit against the milestone spec before the final `verify.ps1` and `verify-momonga` run.
- **Full-Resolution Spatial Grid Check**: Before closing any spatial-hash, grid, or clustering feature (e.g. SPPM, path guiding), inspect a rendered visual diff at `>= 384px` resolution so fixed per-cell walk/buffer caps cannot hide behind low-resolution (`64x64`) unit tests.
- **Targeted Sanitizer Coverage for Unwired GPU Kernels**: When adding a GPU kernel or `test_core` oracle (especially before wiring it into `momonga.exe`), run `scripts/dev.ps1 sanitize --tool memcheck/initcheck --target test_core --filter <TestName>` (or set `$env:NV_COMPUTE_SANITIZER_LOCAL_CONNECTION_OVERRIDE = "named-pipes"` before invoking `compute-sanitizer.exe` directly on Windows so it uses Windows Named Pipes instead of TCP sockets and avoids Windows Firewall popups). In GPU queue tests, zero-initialize output buffers/structs and download only `[0, count)` active slots rather than full-capacity `DownloadVector()` so `initcheck` stays clean.

## Windows & CUDA `sm_86` Gotchas

- **PowerShell 5.1 & Tool Paths**: Pass `vcvars64.bat` chains via a single-quoted variable (`$cmd = 'call "..." && ...'; cmd /c $cmd`). Pipe multi-line Python via here-string (`@' ... '@ | & $Python -`). Never write JSON with `Out-File -Encoding utf8` (emits a UTF-8 BOM); use `--out` or Python `encoding="utf-8"`. Full paths for non-PATH tools: `clang-format.exe` is at `"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\Llvm\x64\bin\clang-format.exe"` and `compute-sanitizer.exe` is at `"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\compute-sanitizer\compute-sanitizer.exe"` (not under `CUDA\v13.5\bin`).
- **Zero-Headroom `sm_86` Spill Avoidance**: Under tight `__launch_bounds__` (`80/80` or `168/168` regs), avoid passing large by-value views (`DeviceSceneView`, `FilmBuffer::View`), `const&` structs, or many output pointers across `PBRT_D_NOINLINE` boundaries, and avoid duplicating heavy spectral calls across branches. Keep optional tables behind compact lazy pointers, split optional heavy work into lazily-launched kernels (e.g. `GenerateCameraRayDiffsKernel`), and reload cold queue fields inside cold branches instead of keeping them live across hot loops.
- **Preventing `ptxas` Inlining Blowups**: `PBRT_HD` expands to `__forceinline__`. Mark heavy BSDF/closure evaluators called inside multi-step loops (e.g. `kLayered` walks) `PBRT_HD_NOINLINE`, and keep special-tier kernels split along RGB-vs-Spectral and Eval-vs-Sample boundaries. If a CUDA build stalls for several minutes, inspect `ptxas` CPU/RAM immediately, kill a runaway `ptxas` tree instead of waiting, and break loop-body inlining or split the kernel before retrying.
