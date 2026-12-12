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

Prefer the `pbrt-dev-tools-mcp` MCP tools, or invoke the CLI tools directly with `C:\Users\jd537\AppData\Local\Python\bin\python.exe` (pass `--help` for full flags):

- **Render/EXR/PBRT inspector** (`scripts/tools/render_inspector.py`): subcommands `stats`, `aov-sheet`, `diff` (3-panel `Reference | Test | Amplified Diff`; crop right third to isolate heatmap), `crop`, `check-pbrt`.
  - Python API gotcha: `render_inspector.load_image(Path(path), layer="beauty")` requires a `pathlib.Path` and returns `(ndarray, is_hdr, avail_layers)`.
- **CUDA & benchmark profiler** (`scripts/tools/gpu_profiler.py`): subcommands `ptxas` (auto `cuobjdump` fallback on C++-only incremental builds), `bench` (`--trials 3 --compare`), `nsys`, `ncu`. Use `--out <file>` for BOM-free UTF-8 JSON.
