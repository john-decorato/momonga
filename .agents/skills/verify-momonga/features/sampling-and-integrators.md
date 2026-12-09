# Advanced integrators and adaptive sampling

Advanced integrators and samplers let a user enable ReSTIR DI/GI for many-light scenes, online vMF path guiding and Specular Manifold Sampling (SMS) caustics, 4-wavelength Hero Wavelength Spectral Sampling (HWSS) dispersion, selectable low-discrepancy samplers and pixel filters, and tile-aware adaptive sampling with early exit.

## Sub-features

- `integrator-restir` enables `--restir 1` and `--restir-gi 1` on `many_lights` without NaNs or fireflies.
- `integrator-guiding-sms` enables `--path-guiding 1` and `--sms-caustics 1` on `materials` / `showcase`.
- `integrator-spectral` enables `--spectral 1` hero-wavelength spectral dispersion on `showcase` and produces a measurable chromatic delta relative to RGB mode.
- `sampler-filter-adaptive` drives `--sampler zsobol|sobol|independent`, `--filter mitchell|gaussian|box|blackman-harris`, and `--adaptive <thresh> --adaptive-min-spp <n>` and reports `[Adaptive]` convergence telemetry.

## How to get to it (user POV)

- Pass integrator toggles on the CLI: `--restir 1`, `--restir-gi 1`, `--path-guiding 1`, `--sms-caustics 1`, `--spectral 1`.
- Pass sampling/filtering controls: `--sampler zsobol|sobol|independent`, `--filter box|gaussian|mitchell|blackman-harris`, `--filter-radius <r>`, `--adaptive <threshold>`, `--adaptive-min-spp <n>`.
- Interactive alternative (manual GUI only, not covered by this harness): toggle `ReSTIR DI`, `ReSTIR GI`, `Path Guiding`, `SMS Caustics`, `Hero Spectral`, `Adaptive Sampling`, `Sampler`, and `Pixel Filter` in `Momonga Telemetry & Controls`.

## Driving it with verify_momonga.py

Preconditions:

- `$PY` is `C:\Users\jd537\AppData\Local\Python\bin\python.exe` and `$H` is `.agents/skills/verify-momonga/scripts/verify_momonga.py`.
- `$RUN_ID` is initialized and `& $PY $H doctor --run-id $RUN_ID` reports `"ok": true`.

- **ReSTIR DI + GI on many lights.** Render `many_lights` with ReSTIR enabled. Run `& $PY $H render --run-id $RUN_ID --feature sampling-and-integrators --step many_lights_restir --stats -- --headless --scene many_lights --restir 1 --restir-gi 1 --width 256 --height 192 --spp 16 --output build/verify-runs/$RUN_ID/evidence/sampling-and-integrators/many_lights_restir.png`. Exit code `0`, telemetry reports `[many_lights]` with `Lights: 64` (or scene's multi-light count), and `defects.nan_pixels == 0`.
- **Spectral dispersion delta on `showcase`.** Render `showcase` in RGB mode (`--step showcase_rgb`, `--spectral 0`) and in spectral mode (`--step showcase_spectral`, `--spectral 1`) at `256x192`, `16 spp`, then diff them: `& $PY $H diff --run-id $RUN_ID --feature sampling-and-integrators --step rgb_vs_spectral --ref build/verify-runs/$RUN_ID/evidence/sampling-and-integrators/showcase_rgb.png --test build/verify-runs/$RUN_ID/evidence/sampling-and-integrators/showcase_spectral.png --max-ssim 0.998`. Both renders exit `0` with `defects.nan_pixels == 0`, and diff confirms spectral transport visibly shifts dispersive optics/materials.
- **Path guiding + SMS caustics.** Run `& $PY $H render --run-id $RUN_ID --feature sampling-and-integrators --step materials_guiding_sms --stats -- --headless --scene materials --path-guiding 1 --sms-caustics 1 --width 256 --height 192 --spp 16 --output build/verify-runs/$RUN_ID/evidence/sampling-and-integrators/materials_guiding_sms.png`. Exit code `0` and `defects.nan_pixels == 0`.
- **Adaptive sampling with Mitchell filter and Z-Sobol.** Run `& $PY $H render --run-id $RUN_ID --feature sampling-and-integrators --step cornell_adaptive --stats -- --headless --scene cornell --sampler zsobol --filter mitchell --filter-radius 2.0 --adaptive 0.08 --adaptive-min-spp 4 --width 256 --height 256 --spp 32 --output build/verify-runs/$RUN_ID/evidence/sampling-and-integrators/cornell_adaptive.png`. Exit code `0`, `telemetry.adaptive` is present with `threshold == 0.08`, `min_spp == 4`, and `converged_pct > 0` (and `completed_passes <= 32`).
- **Visual proof.** Open `many_lights_restir.png`, `showcase_spectral.png`, and `cornell_adaptive.png` with `read_file` to confirm clean lighting, spectral rendering, and absence of pinhole or ringing artifacts.

## Gotchas

- `--adaptive 0.05` on a complex scene at low `--spp` may not hit `[early-exit]`; use a looser threshold (e.g., `0.08`) with `--adaptive-min-spp 4` and `--spp 32` on `cornell` to verify adaptive convergence and early exit cleanly.
- `--restir`, `--restir-gi`, `--path-guiding`, `--sms-caustics`, and `--spectral` each require an integer argument (`1` or `0`), not a bare flag; omitting `1` consumes the next token or exits with `Missing value`.
- Unknown `--sampler` or `--filter` names silently fall back to `zsobol` and `gaussian`; check spelling carefully.
