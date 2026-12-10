---
name: pbrt-dev-tools
description: >-
  Fast code navigation (rg/fd), canonical HDR EXR/PNG render inspection via
  scripts/tools/render_inspector.py (stats, SSIM/PSNR regression diff heatmaps,
  4x2 AOV contact sheets, crops, PBRT winding check), and CUDA profiling
  (ptxas/cuobjdump register pressure and occupancy after incremental builds,
  benchmarks, nsys/ncu) for Momonga. Use whenever searching or auditing the
  C++/CUDA codebase (instead of shell Select-String/grep), checking git diffs,
  inspecting rendered PNG/EXR stats, diagnosing visual diff heatmaps, or
  auditing GPU register pressure.
---

# `pbrt-dev-tools` Runbook

Use these tools (either directly via `pbrt-dev-tools-mcp` MCP tools or via Python CLI scripts) whenever navigating the C++/CUDA codebase, debugging visual regressions/EXR layers, validating `.pbrt` lighting winding, or inspecting GPU occupancy and throughput. `scripts/tools/render_inspector.py` is the canonical image-inspection CLI for PNG/EXR stats, diff heatmaps, AOV sheets, and crops.

## 1. MCP Server Tools (`pbrt-dev-tools-mcp`)

- `code_search` / `find_files` / `symbol_lookup`: `rg`- and `fd`-backed search across `src/` and `tests/` separating C++/CUDA definitions from references.
- `build_and_test`: Runs MSVC 18 + CUDA 13.5 incremental build into `build/build.log`, summarizes `ptxas` register/spill counts, and runs `check_gpu_rules.py` + `test_core.exe`.
- `git_summary`: Returns branch, `git status --short`, `diff --stat`, recent commits, and optional file diff.
- `inspect_render`: Computes luminance/NaN/firefly stats, generates 4×2 multilayer EXR AOV sheets, or crops pixels with nearest-neighbor zoom.
- `diff_renders`: Computes RMSE, MAE, PSNR, 8×8 SSIM, worst 32×32 tile, and optional amplified false-color heatmap PNG.
- `check_pbrt_scene`: Validates `.pbrt` `LookAt` framing and `AreaLightSource` mesh normals/winding against scene center & camera target.
- `profile_gpu`: Reports `ptxas`/`cuobjdump` register pressure & Ampere (`sm_86`) occupancy, runs headless benchmarks, or drives `ncu` / `nsys`.

## 2. Direct CLI Scripts (`C:\Users\jd537\AppData\Local\Python\bin\python.exe`)

Always invoke Python via `C:\Users\jd537\AppData\Local\Python\bin\python.exe`.

### Visual, EXR & Scene Inspector (`scripts/tools/render_inspector.py`)
- Stats on `.png` or `.exr` (`--layer beauty|albedo|normal|depth|direct|indirect|roughness`):
  `... python.exe scripts/tools/render_inspector.py stats <image> --json`
- Multi-layer EXR 4×2 contact sheet:
  `... python.exe scripts/tools/render_inspector.py aov-sheet <render.exr> --out build/aov_sheet.png --json`
- Visual regression diff + amplified false-color heatmap (writes a 3-panel `Reference | Test | Amplified Diff` composite PNG; crop the right third when embedding only the heatmap in a custom comparison strip):
  `... python.exe scripts/tools/render_inspector.py diff <ref.png> <test.png> --out build/diff.png --gain 4.0 --json`
- Python scripting note: when importing `render_inspector` directly, `load_image(Path(path), layer="beauty")` takes a `pathlib.Path` and returns `(ndarray, is_hdr, avail_layers)`.
- Nearest-neighbor inspection crop:
  `... python.exe scripts/tools/render_inspector.py crop <image> --x 240 --y 180 --w 160 --h 120 --scale 4 --out build/crop.png --json`
- Pre-render `.pbrt` camera & area-light winding validator:
  `... python.exe scripts/tools/render_inspector.py check-pbrt <scene.pbrt> --json`

### CUDA & Benchmark Profiler (`scripts/tools/gpu_profiler.py`)
- Kernel register pressure, spills, and `sm_86` occupancy (with automatic `cuobjdump` fallback when `build.log` is a C++-only incremental link):
  `... python.exe scripts/tools/gpu_profiler.py ptxas --log build/build.log --exe build/momonga.exe --json`
- Headless benchmark with optional baseline comparison and regression gate (`--save-baseline` / `--compare` / `--max-regression-pct`):
  `... python.exe scripts/tools/gpu_profiler.py bench --scene cornell --width 800 --height 600 --spp 64 --json`
- Nsight Systems kernel timeline summary:
  `... python.exe scripts/tools/gpu_profiler.py nsys --scene cornell --width 256 --height 256 --spp 4 --out build/nsys_profile --json`
- Nsight Compute kernel metrics:
  `... python.exe scripts/tools/gpu_profiler.py ncu --scene cornell --width 256 --height 256 --spp 2 --json`
