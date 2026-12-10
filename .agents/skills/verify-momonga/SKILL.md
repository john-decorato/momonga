---
name: verify-momonga
description: >-
  Drive Momonga (C++20/CUDA/OptiX wavefront GPU path tracer) end-to-end through
  its real headless CLI binary, capture rendered PNG/EXR images, 4x2 AOV
  contact sheets, SSIM/PSNR regression diff heatmaps, and CLI telemetry proof
  artifacts, and clean up scratch state. Use automatically for milestone/phase
  visual verification, visual regression heatmaps, AOV/EXR inspection, and
  proving user-visible rendering, scene-loading, denoising, integrator, or
  camera behavior before reporting a feature or fix done.
---

# Verify Momonga

Use this skill to prove user-facing behavior of **Momonga** by launching the real `build/momonga.exe` binary, exercising features through the CLI interface a user invokes, inspecting the rendered images and quantitative metrics, and preserving proof artifacts after teardown.

- **Primary verified surface:** Headless CLI renderer (`build/momonga.exe --headless ...`) covering built-in scenes, external scene loaders (`.pbrt`, `.obj`, `.glb`, `.ply`, `.usda`), ray-tracing backends (`optix`, `cwbvh`), AI denoising (`optix`, `oidn`), multi-layer OpenEXR AOV export, integrators (`--restir`, `--restir-gi`, `--path-guiding`, `--sms-caustics`, `--spectral`), adaptive sampling, and camera/lens presets.
- **Secondary surface (manual only):** Interactive GLFW + OpenGL + ImGui desktop preview (`build/momonga.exe` without `--headless`/`--benchmark`). It has no IPC/UI-automation hook, requires an active desktop display, and writes `imgui.ini` in the working directory. Never launch it through this harness and never claim a headless proof verifies ImGui widgets or mouse/keyboard viewport controls.
- **Engineering gates vs. user verification:** C++ unit/oracle tests (`build/test_core.exe`), `check_gpu_rules.py`, and `compute-sanitizer` belong to `gpu-perf-verify`. This skill verifies end-to-end app behavior through `build/momonga.exe`.
- **Feature map:** Read [`features/README.md`](features/README.md) before driving a feature, then follow the matching feature recipe.

All commands below run from the repository root `c:\Users\jd537\Projects\pbrt-wavefront` in Windows PowerShell 5.1. Always invoke Python via `C:\Users\jd537\AppData\Local\Python\bin\python.exe` (never bare `python`).

## Launch

Momonga is a short-lived native GPU CLI binary (not a persistent server). Launching for verification means:

1. **Ensure `build/momonga.exe` is built from the current checkout** (required after any edit to `src/`, or if `doctor` reports the binary is missing or stale):
   ```powershell
   cmd /c 'set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin;%PATH%" && call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" > nul && cmake --preset windows-release && cmake --build build > build\build.log 2>&1'
   ```
   Wait for exit code `0` and confirm `build\momonga.exe` exists. If `third_party/` is empty on a fresh checkout, run `C:\Users\jd537\AppData\Local\Python\bin\python.exe scripts/fetch_deps.py` before configuring.
2. **Initialize an isolated per-run workspace** (creates `build/verify-runs/<run-id>/scratch/` and `build/verify-runs/<run-id>/evidence/`):
   ```powershell
   $RUN_ID = "verify-" + (Get-Date -Format "yyyyMMdd-HHmmss")
   C:\Users\jd537\AppData\Local\Python\bin\python.exe .agents/skills/verify-momonga/scripts/verify_momonga.py init --run-id $RUN_ID
   ```
   **Ready condition:** `init` exits `0` with `binary_exists: true`, AND `doctor` (below) exits `0` with `"ok": true`.
3. **Isolation & GPU concurrency rule:** Every run writes outputs and BVH caches strictly inside `build/verify-runs/<run-id>/`. Do **not** run two GPU renders concurrently on the single RTX 3080 (10 GB VRAM) — concurrent renders contend for VRAM, risk OOM, and corrupt Mrays/s timing telemetry. Never pass `--bvh-cache auto` (which mutates shared `assets/samples/` by dropping `<file>.bvhcache` beside the asset).

## Doctor

Run this read-only preflight check before driving any feature, and immediately whenever a render behaves unexpectedly:

```powershell
C:\Users\jd537\AppData\Local\Python\bin\python.exe .agents/skills/verify-momonga/scripts/verify_momonga.py doctor --run-id $RUN_ID
```

`doctor` verifies without modifying any app state:
- `build/momonga.exe` exists, is non-empty, and is newer than every source file in `src/`.
- `scripts/tools/render_inspector.py` exists and `numpy` + `PIL` import cleanly under Python 3.14.
- All required in-repo sample assets in `assets/samples/` exist (`cornell_sample.pbrt`, `showcase.obj`, `showcase.mtl`, `pbr_scene.glb`, `cube.ply`, `checker.png`, `studio.hdr`, `studio.exr`).
- An NVIDIA GPU is reachable via `nvidia-smi`.
- No stray `momonga.exe` process is already holding the GPU or an interactive window (reported as a warning).
- The initialized `build/verify-runs/<run-id>/scratch/run.json` manifest exists.

If `doctor` exits non-zero, fix the reported failure (typically rebuilding `build/momonga.exe`) before driving features.

## Drive

Drive Momonga through the harness `verify_momonga.py`, passing literal CLI flags after `--`:

```powershell
C:\Users\jd537\AppData\Local\Python\bin\python.exe .agents/skills/verify-momonga/scripts/verify_momonga.py render `
  --run-id $RUN_ID `
  --feature <feature-id> `
  --step <step-name> `
  --stats `
  -- --headless --scene cornell --width 256 --height 256 --spp 16 `
     --output build/verify-runs/$RUN_ID/evidence/<feature-id>/<step-name>.png

# Diff two renders (use --ref and --test; optionally assert --min-ssim or --max-ssim):
C:\Users\jd537\AppData\Local\Python\bin\python.exe .agents/skills/verify-momonga/scripts/verify_momonga.py diff `
  --run-id $RUN_ID `
  --feature <feature-id> `
  --step <diff-step-name> `
  --ref build/verify-runs/$RUN_ID/evidence/<feature-id>/<ref>.png `
  --test build/verify-runs/$RUN_ID/evidence/<feature-id>/<test>.png `
  --min-ssim 0.99
```

> **Scene flag gotcha:** `--scene` accepts only built-in scene names (`cornell`, `materials`, `many_lights`, `volumes`, `showcase`) and silently falls back to `cornell` on unrecognized strings. Always pass external `.pbrt`, `.obj`, `.glb`, `.ply`, or `.usda` paths with `--file <path>`.
>
> **EXR flag gotcha:** `--exr-multilayer` is a bare boolean flag that must be paired with `--exr <path.exr>` (e.g. `--exr out.exr --exr-multilayer`). Never pass `--exr-multilayer <path.exr>` without `--exr`. Both `verify_momonga.py` (when `--aov-sheet` or `--exr-multilayer` is misused) and `momonga.exe` (which rejects unknown flags and stray positional tokens) fail fast on malformed CLI arguments.

Harness capabilities:
- **`render`**: Invokes `build/momonga.exe` with `--headless` (or `--benchmark`), enforces output/cache containment inside `build/verify-runs/<run-id>/`, tracks the child PID in `scratch/pids.json`, enforces `--timeout` (default `120` s), parses Momonga's telemetry line (`GPU`, `Backend`, `Accel`, `Rays`, `Mrays/s`, `Denoise`, `[Adaptive]`, `[TLAS]`), optionally runs `render_inspector.py stats` (`--stats`) and 4x2 AOV contact-sheet export (`--aov-sheet`), and writes a structured proof transcript to `evidence/<feature-id>/<step-name>.json`. Use `--expect-exit 1` when verifying error paths (such as missing scene files or out-of-range `--camera`).
- **`diff`**: Compares two renders using `render_inspector.py diff` (RMSE, MAE, PSNR, 8x8 SSIM, worst 32x32 tile), saves an amplified false-color heatmap PNG into `evidence/<feature-id>/<step-name>_diff.png`, and supports `--min-ssim` (for parity assertions such as OptiX vs CWBVH8) and `--max-ssim` (for proving a flag visibly changes output).
- **`check-pbrt`**: Runs `render_inspector.py check-pbrt` against a `.pbrt` scene file to verify `LookAt` framing and `AreaLightSource` mesh winding, writing the JSON proof to `evidence/<feature-id>/<step-name>.json`.

Prefer built-in scenes (`cornell`, `materials`, `many_lights`, `volumes`, `showcase`) and committed `assets/samples/*` files so runs are reproducible from a clean checkout without downloading optional scenes into `assets/scenes/`.

## Evidence

All proof artifacts live in `build/verify-runs/<run-id>/evidence/<feature-id>/` (gitignored under `build/` and **never** deleted by cleanup).

Proof standards:
1. **Real user path:** Drive `build/momonga.exe --headless` with user CLI flags — never substitute unit tests or internal C++ entry points as feature proof.
2. **Action + resulting state:** Every step's `evidence/<feature-id>/<step>.json` captures the exact command, stdout telemetry, stderr, exit code, wall time, output file paths & byte sizes, and image statistics (`width`, `height`, `defects.nan_pixels == 0`, `defects.inf_pixels == 0`, luminance mean/percentiles).
3. **Visual verification:** Inspect generated `.png` renders, `_aov_sheet.png` contact sheets, and `_diff.png` heatmaps visually (using `read_file` on the PNG) alongside JSON metrics — a non-zero exit-0 PNG can still be black, misframed, or blown out.
4. **Effect & side-effect verification:** When testing a feature toggle (tonemapper, denoiser, spectral dispersion, bloom, lens preset, backend parity), capture both baseline and modified renders and run `diff` to prove the toggle produced the expected visual delta (or parity). When testing `--bvh-cache` or `--exr <path> --exr-multilayer`, assert the cache file / multi-layer EXR layers on disk.
5. **Honest error & skip reporting:** `momonga.exe` rejects unknown CLI flags and stray positional arguments with exit code `1`, but unrecognized enum values on some flags (such as `--scene` or `--denoiser`) still fall back to defaults. Always confirm flag effects via stdout telemetry or a visual `diff`. If a scene or feature cannot run (e.g., an optional asset in `assets/scenes/` is absent), report the unmet precondition instead of weakening the check.
6. **Post-fix ordering & freshness audit:** Finish any read-only diff audit and resulting `src/` fixes before capturing final `verify-momonga` proof artifacts. Any visual/benchmark run recorded before a `src/` edit or binary rebuild is stale and must be re-run against the final `build/momonga.exe` before citing it; verify freshness with `verify_momonga.py audit --run-id $RUN_ID`.

## Cleanup

Run cleanup at the end of every verification run — **and after every failed attempt** so no scratch files or hung child processes are stranded:

```powershell
C:\Users\jd537\AppData\Local\Python\bin\python.exe .agents/skills/verify-momonga/scripts/verify_momonga.py cleanup --run-id $RUN_ID
```

What cleanup does:
- Reads `build/verify-runs/<run-id>/scratch/pids.json` and terminates **only** tracked PIDs that still belong to `momonga.exe` spawned by this run (never kills by process name).
- Deletes `build/verify-runs/<run-id>/scratch/` (disposable BVH caches, temporary renders, manifests).
- Preserves `build/verify-runs/<run-id>/evidence/` untouched, enumerates every surviving proof file, and exits `0` only if `evidence/` still exists and `scratch/` is gone.

## Helpers

| Helper | Purpose | Invocation |
| --- | --- | --- |
| [`scripts/verify_momonga.py`](scripts/verify_momonga.py) | Isolated run init, read-only doctor, headless render driver, SSIM diff, PBRT check, freshness audit, and safe cleanup | `C:\Users\jd537\AppData\Local\Python\bin\python.exe .agents/skills/verify-momonga/scripts/verify_momonga.py <init\|doctor\|render\|diff\|check-pbrt\|audit\|cleanup> ...` |
| [`scripts/tools/render_inspector.py`](../../../scripts/tools/render_inspector.py) | Underlying HDR EXR/PNG stats, SSIM/PSNR diff heatmaps, 4x2 AOV contact sheets, crops, and `.pbrt` winding validator (called automatically by `verify_momonga.py`) | `C:\Users\jd537\AppData\Local\Python\bin\python.exe scripts/tools/render_inspector.py <stats\|diff\|aov-sheet\|crop\|check-pbrt> ...` |
