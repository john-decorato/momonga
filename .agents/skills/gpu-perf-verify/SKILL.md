---
name: gpu-perf-verify
description: >-
  Build, verify CUDA register pressure and spills, run unit/oracle tests,
  execute compute-sanitizer checks, and benchmark headless renders.
---

# GPU Performance & Verification Runbook

Run these exact verification steps from `C:\Users\jd537\Projects\pbrt-wavefront`:

1. **Configure & Build (MSVC 18 + Ninja + CUDA 13.5)**:
   Run via `cmd /c` calling `vcvars64.bat`, adding Ninja and CUDA 13.5 `bin` to `PATH`, building into `build/`, and saving output to `build/build.log`.
2. **GPU Lint, Zero-Warning & `ptxas` Register-Spill Gate**:
   ```
   C:\Users\jd537\AppData\Local\Python\bin\python.exe scripts/check_gpu_rules.py --root . --check-ptxas build/build.log --check-warnings build/build.log --require-ptxas
   ```
   Confirm **0 violations**, **0 compiler warnings**, and **0 bytes spill stores/loads** for all wavefront kernels.
3. **Formatting & Static Analysis**:
   - `clang-format.exe --dry-run --Werror` on all `src/` and `tests/` files.
   - `clang-tidy.exe` on host `.cpp` files using `build/compile_commands.json`.
4. **Unit & Oracle Tests**:
   Run `build/test_core.exe --strict-oracles` and verify all tests pass (including CWBVH8 vs brute-force oracle and Light BVH normalization).
5. **CUDA Compute Sanitizer**:
   Run `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\compute-sanitizer\compute-sanitizer.exe`:
   - `--tool memcheck --error-exitcode 1 build/momonga.exe --headless --scene cornell --width 256 --height 256 --spp 4 --output build/sanity_memcheck.png`
   - `--tool racecheck --error-exitcode 1 build/momonga.exe --headless --scene cornell --width 256 --height 256 --spp 4 --output build/sanity_racecheck.png`
   Or run the full automated verification runner (`powershell -ExecutionPolicy Bypass -File scripts/verify.ps1 -ExtendedSanitizer -StrictOracles -RequirePtxas`).
6. **Headless Benchmarks & Visual Verification**:
   Render `cornell`, `materials`, and `many_lights` at `800x600`, `64 SPP`, `--denoise 1 --benchmark`, inspect Mrays/sec and inspect PNGs visually.
