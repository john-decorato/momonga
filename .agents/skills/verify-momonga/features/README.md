# Momonga verification map

This directory is the maintained source for verifying the user-facing behavior of Momonga. Read the index before driving the app, then use the matching feature file as the recipe.

## Baseline preconditions

- Run all commands from the repository root (`c:\Users\jd537\Projects\pbrt-wavefront`) in Windows PowerShell 5.1.
- Invoke Python strictly via `C:\Users\jd537\AppData\Local\Python\bin\python.exe` (alias `$PY` below).
- Build `build/momonga.exe` from the current checkout before starting a run.
- Initialize an isolated run ID (`$RUN_ID`) with `verify_momonga.py init --run-id $RUN_ID` so all outputs and scratch caches stay inside `build/verify-runs/$RUN_ID/`.
- Run `verify_momonga.py doctor --run-id $RUN_ID` and require `"ok": true` (fresh binary, NVIDIA GPU available, sample assets present).
- Run one GPU render at a time; never contend with another running `momonga.exe` instance.

## Driving conventions

- Start every recipe from a healthy `doctor` check and an initialized `$RUN_ID`.
- Treat every command and CLI flag as literal. Keep flag names, scene names, and asset paths unchanged.
- Run every headless render through `verify_momonga.py render` with `--headless` (or `--benchmark`) and explicit `--output` paths inside `build/verify-runs/$RUN_ID/`.
- Always pass an explicit `--bvh-cache` path inside `build/verify-runs/$RUN_ID/scratch/` rather than `--bvh-cache auto`.
- Use `--stats` on every render step that expects exit code `0`, and use `verify_momonga.py diff` whenever proving parity or proving that a flag visibly changes output.
- Always run `verify_momonga.py cleanup --run-id $RUN_ID` after finishing (and after failed attempts). Cleanup removes `scratch/` and retains `evidence/`.

## Proof and skip reporting

- Capture the exact CLI command, stdout telemetry, stderr, exit code, and rendered image statistics (`evidence/<feature-id>/<step>.json`), not only the final PNG.
- Visually inspect rendered `.png` images, `_aov_sheet.png` contact sheets, and `_diff.png` heatmaps to confirm framing, lighting, and lack of visual corruption.
- For error paths, record `--expect-exit 1` and verify stderr reports a clear user-facing error message.
- Record the feature ID and entry point used with every artifact.
- Report an unreachable path (such as an optional external scene in `assets/scenes/` that is not present on disk, or interactive GLFW/ImGui UI controls not covered by the headless harness) with the attempted command and the unmet precondition.
- Do not report a skipped entry point or interactive GUI widget as verified through a headless CLI render.

## Feature entry contract

Each feature file starts with an H1 title and one paragraph describing the user-visible behavior. It then uses exactly four H2 sections in this order.

1. `Sub-features` lists short IDs with one line for each behavior.
2. `How to get to it (user POV)` lists every user entry point.
3. `Driving it with verify_momonga.py` starts with `Preconditions:` and uses labeled bullets that pair each user action with an exact command and observable result.
4. `Gotchas` lists traps that can waste or invalidate a verification run.

Keep implementation details out of the map. Name only user paths, stable handles, required state, commands, and observable proof.

## Features

- [Headless rendering and ray-tracing backends](./headless-render-backends.md) covers built-in scenes, OptiX vs CWBVH8 backend parity, tonemapping, and HDR bloom.
- [External scene and environment loading](./external-scene-loading.md) covers `.pbrt`, `.obj`, `.glb`, and `.ply` loaders, HDR/EXR environment maps, physical sky, BVH caching, and invalid-file errors.
- [AI denoising and 13-layer OpenEXR AOV export](./denoising-and-exr-aovs.md) covers OptiX AI and OIDN denoisers, single- vs 13-layer EXR export, and 4x2 AOV contact-sheet verification.
- [Advanced integrators and adaptive sampling](./sampling-and-integrators.md) covers ReSTIR DI/GI, path guiding, SMS caustics, hero-wavelength spectral dispersion, samplers, pixel filters, and adaptive early-exit.
- [Camera overrides, DoF, and realistic lenses](./camera-and-optics.md) covers camera framing overrides, thin-lens DoF, polygonal bokeh/vignetting, multi-element lens presets, and invalid camera index errors.
