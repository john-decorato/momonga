# Advanced integrators and adaptive sampling

Enables ReSTIR DI/GI, online vMF path guiding, Specular Manifold Sampling (SMS) caustics, 4-wavelength Hero Wavelength Spectral Sampling (HWSS), selectable QMC samplers and pixel filters, and tile-aware adaptive sampling with early exit.

## Sub-features

- `integrator-restir`: runs `--restir 1 --restir-gi 1` on `many_lights` with zero NaNs/fireflies.
- `integrator-guiding-sms`: runs `--path-guiding 1 --sms-caustics 1` on `materials` / `showcase`.
- `integrator-spectral`: runs `--spectral 1` on `showcase` with a measurable chromatic delta vs RGB.
- `sampler-filter-adaptive`: drives `--sampler`, `--filter`, and `--adaptive` and emits `[Adaptive]` telemetry.

## How to get to it (user POV)

- Integrators: `--restir 1`, `--restir-gi 1`, `--path-guiding 1`, `--sms-caustics 1`, `--spectral 1`.
- Samplers/filters/adaptive: `--sampler zsobol|sobol|independent`, `--filter box|gaussian|mitchell|blackman-harris`, `--filter-radius <r>`, `--adaptive <threshold> --adaptive-min-spp <n>`.

## Driving it with verify_momonga.py

- **ReSTIR DI + GI.** Render `many_lights` (`256x192 @ 16 spp`) with `--restir 1 --restir-gi 1`.
- **Spectral dispersion delta.** Render `showcase` (`256x192 @ 16 spp`) with `--spectral 0` (`showcase_rgb`) and `--spectral 1` (`showcase_spectral`), then run `diff` with `--max-ssim 0.998`.
- **Path guiding + SMS.** Render `materials` (`256x192 @ 16 spp`) with `--path-guiding 1 --sms-caustics 1`.
- **Adaptive early-exit.** Render `cornell` (`256x256 @ 32 spp`) with `--sampler zsobol --filter mitchell --filter-radius 2.0 --adaptive 0.08 --adaptive-min-spp 4` and verify `telemetry.adaptive.converged_pct > 0` and `completed_passes <= 32`.

## Gotchas

- `--restir`, `--restir-gi`, `--path-guiding`, `--sms-caustics`, and `--spectral` take `1` or `0` (not bare flags).
- Unknown `--sampler` or `--filter` strings silently fall back to `zsobol` and `gaussian`.
- Tight `--adaptive` thresholds (e.g. `0.05`) at low SPP may not trigger `[early-exit]`; use `0.08` with `--adaptive-min-spp 4 --spp 32` on `cornell`.
