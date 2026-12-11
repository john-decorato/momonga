# AI denoising and 15-layer OpenEXR AOV export

Smooths low-SPP Monte Carlo noise with GPU OptiX AI Denoiser or Intel OIDN, and exports single-layer beauty HDR or a 15-layer OpenEXR AOV stack (`beauty`, `albedo`, `normal`, `position`, `depth`, `direct`, `indirect`, `volume`, `volumeScatter`, `roughness`, `metallic`, `objectId`, `motion`, `samples`, `error`).

## Sub-features

- `denoise-optix`: runs `--denoise 1 --denoiser optix` and reports `OptiX` in telemetry.
- `denoise-oidn`: runs `--denoise 1 --denoiser oidn` and reports `OIDN` in telemetry.
- `exr-single-layer`: exports linear HDR beauty (`--exr <path>`) with zero NaN/Inf.
- `exr-multilayer`: exports all 15 AOV layers (`--exr <path> --exr-multilayer`) and renders a 4×2 AOV contact sheet.

## How to get to it (user POV)

- `--denoise 1 --denoiser optix|oidn`.
- `--exr <path.exr>` (single-layer) or `--exr <path.exr> --exr-multilayer` (15-layer AOVs).

## Driving it with verify_momonga.py

- **Raw vs OptiX denoised + 15-layer EXR.** Render `cornell` (`256x256 @ 8 spp`) with `--denoise 0` (`cornell_raw`) and with `--denoise 1 --denoiser optix --exr build/verify-runs/$RUN_ID/evidence/denoising-and-exr-aovs/cornell_optix_exr.exr --exr-multilayer` plus `--aov-sheet` (`cornell_optix_exr`). Confirm all 15 layers in `stats.exr_beauty.available_layers`, `denoise_ms > 0`, and `diff` raw vs denoised with `--max-ssim 0.99`.
- **OIDN denoiser.** Render `cornell` (`256x256 @ 8 spp`) with `--denoise 1 --denoiser oidn` (`cornell_oidn`) and confirm `OIDN` with `denoise_ms > 0` in telemetry.

## Gotchas

- Combining `--denoise 1` with `--exr` writes the denoised HDR buffer into the EXR beauty layer; pass `--denoise 0` for raw radiance.
- Unknown `--denoiser` strings silently fall back to `Auto`; always confirm `OIDN` in telemetry when testing OIDN.
- Uncompressed 15-layer float EXRs are ~15–25 MB at `800x600`; keep routine proofs at `256x256`–`384x384`.
