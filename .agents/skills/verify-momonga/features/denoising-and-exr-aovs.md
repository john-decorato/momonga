# AI denoising and multi-layer OpenEXR AOV export

AI denoising smooths Monte Carlo noise in low-SPP renders using either the GPU OptiX AI Denoiser or Intel Open Image Denoise (OIDN), and OpenEXR export writes either linear beauty RGB or a multi-layer AOV stack (`beauty`, `albedo`, `normal`, `position`, `depth`, `direct`, `indirect`, `volume`, `volumeScatter`, `roughness`, `metallic`, `objectId`, `motion`, `samples`, `error`).

## Sub-features

- `denoise-optix` denoises a noisy render via `--denoise 1 --denoiser optix` and reports `OptiX` in telemetry.
- `denoise-oidn` denoises the same render via `--denoise 1 --denoiser oidn` and reports `OIDN` in telemetry.
- `exr-single-layer` exports an uncompressed float OpenEXR beauty file (`--exr <path>`) with zero NaN/Inf values.
- `exr-multilayer` exports all multi-layer AOVs via `--exr <path> --exr-multilayer` and produces a clean AOV contact sheet.

## How to get to it (user POV)

- Add `--denoise 1` (and optionally `--denoiser optix` or `--denoiser oidn`) to a headless render command.
- Add `--exr <path.exr>` for single-layer linear HDR export, or `--exr <path.exr> --exr-multilayer` for multi-layer AOV export.
- Interactive alternative (manual GUI only, not covered by this harness): toggle `AI Denoise`, switch `Denoiser` / `View AOV`, and click `Save EXR` in `Momonga Telemetry & Controls`.

## Driving it with verify_momonga.py

Preconditions:

- `$PY` is `C:\Users\jd537\AppData\Local\Python\bin\python.exe` and `$H` is `.agents/skills/verify-momonga/scripts/verify_momonga.py`.
- `$RUN_ID` is initialized and `& $PY $H doctor --run-id $RUN_ID` reports `"ok": true`.

- **Noisy raw baseline.** Render `cornell` at low SPP without denoising. Run `& $PY $H render --run-id $RUN_ID --feature denoising-and-exr-aovs --step cornell_raw --stats -- --headless --scene cornell --width 256 --height 256 --spp 8 --denoise 0 --output build/verify-runs/$RUN_ID/evidence/denoising-and-exr-aovs/cornell_raw.png`. Exit code `0` and telemetry reports `Denoise: disabled`.
- **OptiX AI denoiser + multi-layer EXR + AOV contact sheet.** Run `& $PY $H render --run-id $RUN_ID --feature denoising-and-exr-aovs --step cornell_optix_exr --stats --aov-sheet -- --headless --scene cornell --width 256 --height 256 --spp 8 --denoise 1 --denoiser optix --output build/verify-runs/$RUN_ID/evidence/denoising-and-exr-aovs/cornell_optix_exr.png --exr build/verify-runs/$RUN_ID/evidence/denoising-and-exr-aovs/cornell_optix_exr.exr --exr-multilayer`. Exit code `0`, telemetry reports OptiX denoiser with `denoise_ms > 0`, `stats.exr_beauty.available_layers` contains all multi-layer AOVs (`beauty`, `albedo`, `normal`, `position`, `depth`, `direct`, `indirect`, `volume`, `volumeScatter`, `roughness`, `metallic`, `objectId`, `motion`, `samples`, `error`), `defects.nan_pixels == 0`, and `cornell_optix_exr_aov_sheet.png` is generated.
- **OIDN denoiser.** Run `& $PY $H render --run-id $RUN_ID --feature denoising-and-exr-aovs --step cornell_oidn --stats -- --headless --scene cornell --width 256 --height 256 --spp 8 --denoise 1 --denoiser oidn --output build/verify-runs/$RUN_ID/evidence/denoising-and-exr-aovs/cornell_oidn.png`. Exit code `0`, telemetry reports OIDN denoiser with `denoise_ms > 0`, and `defects.nan_pixels == 0`.
- **Denoise effect proof.** Diff raw vs OptiX denoised. Run `& $PY $H diff --run-id $RUN_ID --feature denoising-and-exr-aovs --step raw_vs_denoised --ref build/verify-runs/$RUN_ID/evidence/denoising-and-exr-aovs/cornell_raw.png --test build/verify-runs/$RUN_ID/evidence/denoising-and-exr-aovs/cornell_optix_exr.png --max-ssim 0.99`. Exit code `0`, confirming denoising visibly reduced variance (`ssim <= 0.99`) while preserving scene structure.
- **Visual proof.** Open `cornell_raw.png`, `cornell_optix_exr.png`, `cornell_oidn.png`, and `cornell_optix_exr_aov_sheet.png` with `read_file` to verify smoother walls/shadows and non-blank albedo, normal, depth, direct, indirect, and roughness panels.

## Gotchas

- When `--denoise 1` is active alongside `--exr`, the EXR beauty layer contains the denoised HDR buffer; omit `--denoise 1` (or pass `--denoise 0`) when inspecting raw noisy HDR radiance.
- Unknown `--denoiser` strings silently fall back to `Auto` (`OptiX` when available). Always check the `Denoise:` field in stdout telemetry to confirm OIDN actually ran when testing `--denoiser oidn`.
- `--exr-multilayer` is a bare boolean flag and always requires `--exr <path.exr>` alongside it.
- Multi-layer uncompressed float EXRs are large at high resolution (`~15-25 MB` at `800x600`); keep verification proofs at `256x256` unless explicitly benchmarking full-res export.
