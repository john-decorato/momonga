# Momonga verification map

Maintained recipes for verifying user-facing Momonga features through `verify_momonga.py`.

## Shared Preconditions (All Feature Files)
- `$PY` is `C:\Users\jd537\AppData\Local\Python\bin\python.exe` and `$H` is `.agents/skills/verify-momonga/scripts/verify_momonga.py`.
- `$RUN_ID` is initialized and `& $PY $H doctor --run-id $RUN_ID` reports `"ok": true`.
- Interactive GLFW/ImGui widgets are manual-only and are never claimed verified by headless CLI runs.
- Every recipe finishes with `read_file` visual inspection of its PNGs/heatmaps, `audit`, and `cleanup`.

## Feature Entry Contract
Each feature file has an H1 title, one-paragraph summary, and four H2 sections in order: `Sub-features`, `How to get to it (user POV)`, `Driving it with verify_momonga.py`, and `Gotchas`.

## Features
- [Headless rendering and ray-tracing backends](./headless-render-backends.md): built-in scenes, OptiX vs CWBVH8 parity, tonemapping, HDR bloom.
- [External scene and environment loading](./external-scene-loading.md): `.pbrt`, `.obj`, `.glb`, `.ply`, `.usda` loaders, HDR/EXR env maps, Hillaire physical sky, BVH cache, invalid-file errors.
- [AI denoising and 15-layer OpenEXR AOV export](./denoising-and-exr-aovs.md): OptiX AI and OIDN denoisers, single- vs 15-layer EXR export, 4×2 AOV contact sheets.
- [Advanced integrators and adaptive sampling](./sampling-and-integrators.md): ReSTIR DI/GI, path guiding, SMS caustics, 4-wavelength HWSS spectral dispersion, samplers, pixel filters, adaptive early-exit.
- [Camera models, multi-element lenses, bokeh, and motion blur](./camera-and-optics.md): framing overrides, thin-lens DoF, custom bokeh maps, cat's-eye, tilt-shift, radial distortion, realistic `.dat`/`.zmx`/preset lenses, fisheye, ODS stereo, multi-step shutter motion blur, invalid camera errors.
