# Headless rendering and ray-tracing backends

Renders built-in scenes (`cornell`, `materials`, `many_lights`, `volumes`, `showcase`) to PNG on OptiX or CWBVH8 with selectable tonemappers and HDR bloom.

## Sub-features

- `render-builtin-optix`: renders a built-in scene on OptiX with valid telemetry and zero NaN/Inf pixels.
- `render-backend-parity`: matches `--backend cwbvh` against `--backend optix`.
- `render-tonemap-bloom`: applies `--tonemap agx|reinhard|pbr-neutral|linear` and `--bloom` with observable visual deltas.
- `render-volumes-showcase`: renders `volumes` and `showcase` without numerical defects.

## How to get to it (user POV)

- `build/momonga.exe --headless --scene <name> --width <W> --height <H> --spp <N> --output <png>`.
- Add `--backend optix|cwbvh`, `--tonemap <mode>`, and `--bloom <strength> --bloom-threshold <t>`.

## Driving it with verify_momonga.py

- **OptiX vs CWBVH8 parity.** Render `cornell` (`256x256 @ 16 spp`) with `--backend optix` (`cornell_optix`) and `--backend cwbvh` (`cornell_cwbvh`), then run `diff` with `--min-ssim 0.90`. Confirm `Backend=OptiX` / `Backend=CWBVH8` in telemetry and `nan_pixels == 0`.
- **Tonemap and bloom effect.** Render `volumes` (`256x192 @ 16 spp`) with `--tonemap aces` (`volumes_aces`) and with `--tonemap agx --bloom 0.4 --bloom-threshold 1.0` (`volumes_agx_bloom`), then run `diff` with `--max-ssim 0.995`.

## Gotchas

- Unknown `--scene`, `--tonemap`, or `--backend` strings silently fall back to `cornell`, `ACES`, or `Auto`; confirm the active values in stdout telemetry.
- Use `>= 16` SPP when asserting OptiX-vs-CWBVH8 `--min-ssim 0.90` to keep low-SPP Monte Carlo noise below the threshold.
