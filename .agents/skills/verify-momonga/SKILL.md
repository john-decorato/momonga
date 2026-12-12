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

Prove user-facing behavior through the real `build/momonga.exe --headless` binary, inspect rendered images and metrics, and preserve proof artifacts after teardown.

- **Verified surface:** Headless CLI (`build/momonga.exe --headless` / `--benchmark`). Never launch interactive GLFW/ImGui mode through this harness and never claim headless runs verify ImGui widgets or mouse/keyboard controls.
- **Feature recipes:** Read [`features/README.md`](features/README.md) before driving a feature.
- **Environment:** Run from `c:\Users\jd537\Projects\pbrt-wavefront` in Windows PowerShell 5.1; invoke Python via `C:\Users\jd537\AppData\Local\Python\bin\python.exe`.
- **Single-GPU isolation:** Run one GPU render at a time on the RTX 3080 (concurrent renders contend for 10 GB VRAM and corrupt Mrays/s timing).

## Workflow

1. **Build fresh binary** (required after any `src/` edit):
   ```powershell
   cmd /c 'set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin;%PATH%" && call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" > nul && cmake --preset windows-release && cmake --build build > build\build.log 2>&1'
   ```
   If `third_party/` is empty on a fresh checkout, run `scripts/fetch_deps.py` first.
2. **Initialize & preflight (`init` + `doctor`)**:
   ```powershell
   $PY = "C:\Users\jd537\AppData\Local\Python\bin\python.exe"
   $H = ".agents/skills/verify-momonga/scripts/verify_momonga.py"
   $RUN_ID = "verify-" + (Get-Date -Format "yyyyMMdd-HHmmss")
   & $PY $H init --run-id $RUN_ID
   & $PY $H doctor --run-id $RUN_ID
   ```
   Require `"ok": true` (`stale: false`, GPU available, sample assets present).
3. **Drive (`render`, `diff`, `check-pbrt`)**:
   ```powershell
   & $PY $H render --run-id $RUN_ID --feature <feature-id> --step <step-name> --stats `
     -- --headless --scene cornell --width 256 --height 256 --spp 16 `
        --output build/verify-runs/$RUN_ID/evidence/<feature-id>/<step-name>.png

   & $PY $H diff --run-id $RUN_ID --feature <feature-id> --step <diff-step> `
     --ref build/verify-runs/$RUN_ID/evidence/<feature-id>/<ref>.png `
     --test build/verify-runs/$RUN_ID/evidence/<feature-id>/<test>.png --min-ssim 0.99
   ```
   Use `--aov-sheet` with `--exr <path> --exr-multilayer` to export 4×2 contact sheets, `--max-ssim` to prove a flag visibly alters output, and `--expect-exit 1` for error paths.
4. **Freshness audit & teardown (always run, even after failures)**:
   ```powershell
   & $PY $H audit --run-id $RUN_ID
   & $PY $H cleanup --run-id $RUN_ID
   ```
   `cleanup` terminates only tracked child PIDs, removes `scratch/`, and preserves `evidence/`.

## Proof Standards & Silent-Fallback Gotchas

- **Visual inspection:** Open generated `.png` renders, `_aov_sheet.png` contact sheets, and `_diff.png` heatmaps with `read_file` alongside JSON stats (`nan_pixels == 0`, `inf_pixels == 0`).
- **Strict CLI parsing & black-frame guard:** `momonga.exe` rejects unknown flags AND invalid enum values (`--scene`, `--backend`, `--denoiser`, `--tonemap`, `--sampler`, `--filter`, `--camera-type`, `--lens-preset`, `--subdiv-scheme`, `--skinning-mode`, `--fog-phase`, `--volume-phase`) with exit code `1` (pointing `--scene <path>` users to `--file`). `verify_momonga.py diff` also fails if both `ref` and `test` are all-black (`max_lum <= 1e-6`, unless `--allow-black` is passed).
- **Post-fix freshness:** Finish read-only diff audits and `src/` edits before capturing final proof artifacts; verify `"stale_records": []` with `audit`.
- **Auxiliary profiler JSONs:** Save `gpu_profiler.py` JSON outputs via `--out build/verify-runs/$RUN_ID/bench/<name>.json` (never PowerShell 5.1 `Out-File -Encoding utf8`, which adds a UTF-8 BOM).
- **Reproducibility:** Prefer built-in scenes (`cornell`, `materials`, `many_lights`, `volumes`, `showcase`) and committed `assets/samples/*` files rather than optional gitignored scenes under `assets/scenes/`.
