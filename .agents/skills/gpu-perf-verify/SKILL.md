---
name: gpu-perf-verify
description: >-
  Fast host-vs-GPU build iteration, BSDF/integrator physics oracle criteria,
  CUDA sm_86 register-spill avoidance patterns, multi-trial headless benchmarking,
  and pre-completion verification for Momonga. Use for any BSDF, material,
  CUDA kernel, integrator, or milestone verification task.
---

# GPU Performance & Verification Runbook

Run from `C:\Users\jd537\Projects\pbrt-wavefront`. Always invoke Python via `C:\Users\jd537\AppData\Local\Python\bin\python.exe`.

## Fast Iteration Order (Before Full `scripts/verify.ps1`)

1. **Host+Device BSDF & Math (`src/materials/*.cuh`, `src/core/*.cuh`, `src/sampling/*.cuh`)** — MSVC-only rebuild (~4s, skips NVCC):
   ```powershell
   cmd /c 'call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" > nul && cmake --build build --target test_host'
   .\build\test_host.exe
   ```
2. **CUDA Kernels & GPU Oracles (`src/gpu/*.cu`, `src/accel/*.cu`, `tests/test_gpu_*.cpp`)**:
   ```powershell
   cmd /c 'set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin;%PATH%" && call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" > nul && cmake --build build --target momonga test_core > build\build.log 2>&1'
   C:\Users\jd537\AppData\Local\Python\bin\python.exe scripts/check_gpu_rules.py --root . --check-ptxas build/build.log --check-warnings build/build.log --require-ptxas --ptxas-exe build/momonga.exe
   C:\Users\jd537\AppData\Local\Python\bin\python.exe scripts/run_clang_tidy.py --root .
   .\build\test_core.exe
   ```
3. **Visual Diff Check**: After shading, material, camera, or integrator edits, run a quick `verify-momonga` render + diff heatmap and inspect PNGs before the full sanitizer run.
4. **Benchmarks**: After touching `wavefront_integrator.cpp`, `wavefront_queues.cuh`, or kernel launch bounds, compare `cornell` and `materials` (`800x600`, `64 spp`) against saved baselines via `scripts/tools/gpu_profiler.py bench --trials 3 --compare <baseline.json> --max-regression-pct 10 --out <out.json>`. Never act on a single-trial regression under desktop GPU boost jitter without checking 3-trial median and spread.
5. **Final Mandatory Gate**: Run `powershell -ExecutionPolicy Bypass -File scripts/verify.ps1` after the final `src/` or `tests/` edit (including post-review fixes).

## Oracle & Pre-Commit Standards

- **BSDF & Integrator Invariants**: New BSDF/material/integrator paths must assert:
  - `Sample` vs `Eval` PDF and value agreement (`!bs.isDelta`),
  - Directional-albedo energy conservation across mixed parameter combinations AND separate reflection vs. transmission splits (so a zeroed reflectance/transmission branch cannot hide behind a passing total),
  - GPU RGB-vs-`--spectral` parity and OptiX-vs-CWBVH8 parity,
  - Primary AOV assertions (`linearAlbedo`, `linearNormal`, `hitSamples`) whenever touching primary hits, opacity, or pass-through interfaces.
- **No Unverified Noise Dismissals**: Isolate per-region signed mean bias against a reference render before dismissing structured diff heatmap regions as Monte Carlo noise.
- **No Unmeasured Launch-Bounds Occupancy Drops**: Benchmark before/after Mrays/s on `cornell` and `materials` before lowering any `__launch_bounds__` occupancy ceiling.
- **Read-Only Diff Audit**: Run one read-only `git diff` audit against the milestone spec before the final `verify.ps1` and `verify-momonga` run.

## Windows & CUDA `sm_86` Gotchas

- **PowerShell 5.1 Quoting**: Pass `vcvars64.bat` chains via a single-quoted string variable (`$cmd = 'call "..." && ...'; cmd /c $cmd`). For multi-line Python snippets, pipe a here-string to stdin (`@' ... '@ | & $Python -`) instead of inline `-c "..."`. Never pipe JSON through PowerShell 5.1 `Out-File -Encoding utf8` (writes a UTF-8 BOM); use `--out` or Python `encoding="utf-8"`.
- **No Anonymous-Namespace `__global__` Kernels**: `nvcc` host stubs trigger MSVC `C4211` under `/W4 /WX`; put kernels in a named namespace.
- **Byte-Exact File Restoration**: Scripts that temporarily mutate and restore repo files (fault-injection / mutation probes) must use `Path.read_bytes()` / `Path.write_bytes()` so `core.autocrlf=true` line endings stay untouched.
- **Zero-Headroom `sm_86` Spill Avoidance**: Under tight `__launch_bounds__` (`80/80` or `168/168` regs), avoid passing large by-value views (`DeviceSceneView`, `FilmBuffer::View`), `const&` structs, or many output pointers across `PBRT_D_NOINLINE` boundaries, and avoid duplicating heavy spectral calls across branches. Keep optional scene/camera/motion/diff tables behind compact lazy pointers, split optional heavy work into a separate lazily-launched kernel (e.g. `GenerateCameraRayDiffsKernel`), and reload cold queue fields inside cold branches rather than holding them live across hot loops.
- **Honest Verification Denominators**: Treat skipped, unmatched, or build-failed probes in any test or mutation harness as failures rather than shrinking the denominator.
