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

Prove user-facing behavior through `build/momonga.exe --headless`, inspect rendered images and metrics, and preserve proof artifacts after teardown.

- **Scope:** Headless CLI only (`--headless` / `--benchmark`). Never launch interactive GLFW/ImGui mode or claim headless runs verify ImGui controls.
- **Single-GPU isolation:** Run one GPU render at a time on the RTX 3080 (concurrent renders contend for 10 GB VRAM and corrupt Mrays/s timing).
- **Feature recipes & gotchas:** Read [`features/README.md`](features/README.md) before driving a subsystem.

## Workflow

Rebuild `build/momonga.exe` after any `src/` edit (run `scripts/fetch_deps.py` first if `third_party/` is empty), then drive `.agents/skills/verify-momonga/scripts/verify_momonga.py` (`$H`):

```powershell
$PY = "C:\Users\jd537\AppData\Local\Python\bin\python.exe"
$H = ".agents/skills/verify-momonga/scripts/verify_momonga.py"
$RUN_ID = "verify-" + (Get-Date -Format "yyyyMMdd-HHmmss")

& $PY $H init --run-id $RUN_ID
& $PY $H doctor --run-id $RUN_ID   # require "ok": true (stale: false, GPU & sample assets present)

& $PY $H render --run-id $RUN_ID --feature <feature> --step <step> --stats `
  -- --headless --scene cornell --width 256 --height 256 --spp 16 `
     --output build/verify-runs/$RUN_ID/evidence/<feature>/<step>.png

& $PY $H diff --run-id $RUN_ID --feature <feature> --step <diff-step> `
  --ref build/verify-runs/$RUN_ID/evidence/<feature>/<ref>.png `
  --test build/verify-runs/$RUN_ID/evidence/<feature>/<test>.png --min-ssim 0.99

# Always run audit + cleanup, even after failures (removes scratch/, preserves evidence/)
& $PY $H audit --run-id $RUN_ID    # require "stale_records": []
& $PY $H cleanup --run-id $RUN_ID
```

Useful `verify_momonga.py` flags: `--aov-sheet` (with `--exr <path> --exr-multilayer`), `--max-ssim` (prove a flag visibly alters output), `--expect-exit 1` (error paths), `check-pbrt` (`.pbrt` preflight).

## Proof Standards

- **Visual inspection:** Open generated `.png` renders, `_aov_sheet.png` contact sheets, and `_diff.png` heatmaps with `read_file` alongside JSON stats (`nan_pixels == 0`, `inf_pixels == 0`).
- **Freshness:** Finish all `src/` edits before capturing final proofs so `audit` reports `"stale_records": []`.
- **Reproducibility:** Prefer built-in scenes (`cornell`, `materials`, `many_lights`, `volumes`, `showcase`) and committed `assets/samples/*` files over gitignored `assets/scenes/`.
