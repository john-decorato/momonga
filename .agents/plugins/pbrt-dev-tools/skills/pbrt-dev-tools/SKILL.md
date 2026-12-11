---
name: pbrt-dev-tools
description: >-
  Fast code navigation (rg/fd), canonical HDR EXR/PNG render inspection via
  scripts/tools/render_inspector.py (stats, SSIM/PSNR regression diff heatmaps,
  4x2 AOV contact sheets, crops, PBRT winding check), and CUDA profiling
  (ptxas/cuobjdump register pressure, multi-trial benchmarks, nsys/ncu) for
  Momonga. Use whenever searching the C++/CUDA codebase, inspecting rendered
  PNG/EXR stats or diff heatmaps, or auditing GPU register pressure.
---

# `pbrt-dev-tools` Runbook

Use either the `pbrt-dev-tools-mcp` MCP tools (`code_search`, `find_files`, `symbol_lookup`, `build_and_test`, `git_summary`, `inspect_render`, `diff_renders`, `check_pbrt_scene`, `profile_gpu`) or direct Python CLI calls via `C:\Users\jd537\AppData\Local\Python\bin\python.exe`.

## Visual, EXR & Scene Inspector (`scripts/tools/render_inspector.py`)
- Stats (`.png` or `.exr`, `--layer beauty|albedo|normal|depth|direct|indirect|roughness`):
  `... python.exe scripts/tools/render_inspector.py stats <image> --json`
- 4×2 multi-layer EXR AOV contact sheet:
  `... python.exe scripts/tools/render_inspector.py aov-sheet <render.exr> --out build/aov_sheet.png --json`
- Visual regression diff + 3-panel `Reference | Test | Amplified Diff` heatmap (crop right third to isolate the heatmap):
  `... python.exe scripts/tools/render_inspector.py diff <ref.png> <test.png> --out build/diff.png --gain 4.0 --json`
- Nearest-neighbor crop:
  `... python.exe scripts/tools/render_inspector.py crop <image> --x 240 --y 180 --w 160 --h 120 --scale 4 --out build/crop.png --json`
- `.pbrt` camera & area-light winding validator:
  `... python.exe scripts/tools/render_inspector.py check-pbrt <scene.pbrt> --json`
- Python API note: `render_inspector.load_image(Path(path), layer="beauty")` expects a `pathlib.Path` and returns `(ndarray, is_hdr, avail_layers)`.

## CUDA & Benchmark Profiler (`scripts/tools/gpu_profiler.py`)
- Register pressure, spills, and `sm_86` occupancy (automatic `cuobjdump` fallback on C++-only incremental links; `--out` writes BOM-free UTF-8):
  `... python.exe scripts/tools/gpu_profiler.py ptxas --log build/build.log --exe build/momonga.exe --out build/ptxas.json`
- Headless benchmark with multi-trial median and regression gate (`--trials`, `--save-baseline`, `--compare`, `--max-regression-pct`, `--out`):
  `... python.exe scripts/tools/gpu_profiler.py bench --scene cornell --width 800 --height 600 --spp 64 --trials 3 --out build/bench.json`
- Nsight Systems / Nsight Compute profiles:
  `... python.exe scripts/tools/gpu_profiler.py nsys --scene cornell --width 256 --height 256 --spp 4 --out build/nsys_profile --json`
  `... python.exe scripts/tools/gpu_profiler.py ncu --scene cornell --width 256 --height 256 --spp 2 --json`
