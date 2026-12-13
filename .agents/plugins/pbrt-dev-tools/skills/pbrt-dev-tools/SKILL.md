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

- **Render/EXR/PBRT inspector** (`scripts/tools/render_inspector.py`): subcommands `stats`, `aov-sheet`, `pass-sheet` (Beauty + LPEs + Light Groups + Alpha + Shadow Catcher + 6-rank Cryptomatte false-color), `diff` (3-panel `Reference | Test | Amplified Diff`; crop right third to isolate heatmap), `crop`, `check-pbrt`.
  - Python API: `render_inspector.load_image(Path(path), layer="beauty")` requires a `pathlib.Path` and returns `(HxWx3 ndarray, is_hdr, avail_layers)`. `render_inspector.read_exr(Path(path))` returns a dict with keys `width`, `height`, `channels` (`list[str]`), `raw_channels` (`dict[str, HxW float32]`), `layers` (`dict[str, HxWx3 float32]`), `rgba_layers` (`dict[str, HxWx4 float32]` for 4-channel layers like Cryptomatte `crypto_*00..02`), and `string_attrs` (`dict[str, str]` for EXR header attributes such as `cryptomatte/*/manifest`).
- **CUDA & benchmark profiler** (`scripts/tools/gpu_profiler.py`): subcommands `ptxas` (auto `cuobjdump` fallback on C++-only incremental builds), `bench` (`--trials 3 --compare`), `nsys`, `ncu`. Use `--out <file>` for BOM-free UTF-8 JSON.
