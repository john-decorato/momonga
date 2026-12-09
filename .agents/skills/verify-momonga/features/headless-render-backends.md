# Headless rendering and ray-tracing backends

Headless rendering lets a user render Momonga's built-in scenes (`cornell`, `materials`, `many_lights`, `volumes`, `showcase`) to PNG at arbitrary resolution and sample count using either the OptiX hardware ray-tracing backend or the CWBVH8 software backend, with selectable tonemappers and HDR bloom.

## Sub-features

- `render-builtin-optix` renders a built-in scene cleanly on the OptiX backend with valid telemetry and zero NaN/Inf pixels.
- `render-backend-parity` renders the same scene on `--backend cwbvh` and matches `--backend optix` visually and quantitatively.
- `render-tonemap-bloom` applies non-default tonemappers (`agx`, `reinhard`, `pbr-neutral`, `linear`) and `--bloom` with observable visual deltas.
- `render-volumes-showcase` renders the volumetric (`volumes`) and full-feature (`showcase`) built-in scenes without numerical defects.

## How to get to it (user POV)

- Run `build/momonga.exe --headless --scene <name> --width <W> --height <H> --spp <N> --output <png>` in a terminal.
- Add `--backend optix` or `--backend cwbvh` to select the ray-tracing backend, `--tonemap <mode>` for tonemapping, and `--bloom <strength> --bloom-threshold <t>` for HDR bloom.
- Interactive alternative (manual GUI only, not covered by this harness): launch `build/momonga.exe` without `--headless` and select `Builtin Scene`, `Ray Backend`, `Tonemap`, and `HDR Bloom` in the `Momonga Telemetry & Controls` panel.

## Driving it with verify_momonga.py

Preconditions:

- `$PY` is `C:\Users\jd537\AppData\Local\Python\bin\python.exe` and `$H` is `.agents/skills/verify-momonga/scripts/verify_momonga.py`.
- `$RUN_ID` is initialized and `& $PY $H doctor --run-id $RUN_ID` reports `"ok": true`.

- **OptiX baseline render.** Render `cornell` with OptiX. Run `& $PY $H render --run-id $RUN_ID --feature headless-render-backends --step cornell_optix --stats -- --headless --scene cornell --backend optix --width 256 --height 256 --spp 16 --output build/verify-runs/$RUN_ID/evidence/headless-render-backends/cornell_optix.png`. Exit code `0`, telemetry reports `Backend=OptiX` and `256x256 @ 16 spp`, PNG exists with `defects.nan_pixels == 0`, `defects.inf_pixels == 0`, and non-zero luminance mean.
- **CWBVH8 render.** Render the same scene and settings on CWBVH8. Run `& $PY $H render --run-id $RUN_ID --feature headless-render-backends --step cornell_cwbvh --stats -- --headless --scene cornell --backend cwbvh --width 256 --height 256 --spp 16 --output build/verify-runs/$RUN_ID/evidence/headless-render-backends/cornell_cwbvh.png`. Exit code `0`, telemetry reports `Backend=CWBVH8`, and `defects.nan_pixels == 0`.
- **Backend parity proof.** Diff OptiX vs CWBVH8. Run `& $PY $H diff --run-id $RUN_ID --feature headless-render-backends --step optix_vs_cwbvh --ref build/verify-runs/$RUN_ID/evidence/headless-render-backends/cornell_optix.png --test build/verify-runs/$RUN_ID/evidence/headless-render-backends/cornell_cwbvh.png --min-ssim 0.90`. Exit code `0`, `ssim >= 0.90`, and the false-color diff heatmap shows no geometric mismatches.
- **Tonemap and bloom effect.** Render `volumes` with default ACES and then with AgX + bloom. Run `& $PY $H render --run-id $RUN_ID --feature headless-render-backends --step volumes_aces --stats -- --headless --scene volumes --tonemap aces --width 256 --height 192 --spp 16 --output build/verify-runs/$RUN_ID/evidence/headless-render-backends/volumes_aces.png`, then `& $PY $H render --run-id $RUN_ID --feature headless-render-backends --step volumes_agx_bloom --stats -- --headless --scene volumes --tonemap agx --bloom 0.4 --bloom-threshold 1.0 --width 256 --height 192 --spp 16 --output build/verify-runs/$RUN_ID/evidence/headless-render-backends/volumes_agx_bloom.png`, then `& $PY $H diff --run-id $RUN_ID --feature headless-render-backends --step volumes_tonemap_delta --ref build/verify-runs/$RUN_ID/evidence/headless-render-backends/volumes_aces.png --test build/verify-runs/$RUN_ID/evidence/headless-render-backends/volumes_agx_bloom.png --max-ssim 0.995`. Exit code `0` for all three, proving AgX + bloom visibly alters the output (`ssim <= 0.995`) without introducing NaNs.
- **Visual proof.** Open `cornell_optix.png`, `optix_vs_cwbvh_diff.png`, and `volumes_agx_bloom.png` with `read_file` to confirm the Cornell box walls/light/boxes and volumetric cloud/fire render without clipping or black frames.

## Gotchas

- Unknown `--scene` names silently fall back to `cornell` instead of returning an error. Check the bracketed scene name in stdout (`[volumes]`, `[showcase]`) to confirm the intended scene loaded.
- Unknown `--tonemap` or `--backend` strings silently fall back to `ACES` or `Auto`. Always verify `Backend=` in telemetry or a visual `diff`.
- Omitting `--output` writes `render.png` into the repo root; always pass an explicit path inside `build/verify-runs/$RUN_ID/` (the harness enforces this).
- Even with matching seeds, OptiX and CWBVH8 can have minor Monte Carlo noise differences at low SPP; use `>= 16` SPP when checking `--min-ssim 0.90`.
