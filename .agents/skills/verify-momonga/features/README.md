# Momonga Verification Recipes & Gotchas

Non-obvious thresholds, verification recipes, and operational gotchas for `verify_momonga.py` (run `build/momonga.exe --help` for full CLI flags).

## Headless Backends, Tonemap & Bloom (`headless-render-backends`)
- **OptiX vs CWBVH8 parity:** Render `cornell` at `>= 16 spp` (`256x256`) on `--backend optix` and `--backend cwbvh`, then `diff --min-ssim 0.90` (lower SPP causes Monte Carlo noise to trip `0.90`).
- **Tonemap/bloom delta:** Render `volumes` (`256x192 @ 16 spp`) with `--tonemap aces` vs `--tonemap agx --bloom 0.4 --bloom-threshold 1.0`, then `diff --max-ssim 0.995`.

## External Scenes, Env Maps & BVH Cache (`external-scene-loading`)
- **`.pbrt` `Film` resolution:** Run `check-pbrt` on `assets/samples/cornell_sample.pbrt` (`result.ok == true`), then render omitting `--width`/`--height` to verify embedded `800x600` is honored (passing either overrides it).
- **Isolated BVH cache:** Write `--bvh-cache build/verify-runs/$RUN_ID/scratch/<name>.bvhcache` on `assets/samples/showcase.obj --backend cwbvh` and render twice (`write` + `read`), checking `files.bvh_cache.size_bytes > 0`.
- **Gotcha:** No `.usda` sample is committed under `assets/samples/`; create a temporary `.usda` in `scratch/` when verifying USD loading.

## Denoising & 15-Layer OpenEXR AOVs (`denoising-and-exr-aovs`)
- **OptiX + 15-layer EXR:** Render `cornell` (`256x256 @ 8 spp`) with `--denoise 0` vs `--denoise 1 --denoiser optix --exr <out.exr> --exr-multilayer` + `--aov-sheet`. Confirm 15 layers in `stats.exr_beauty.available_layers`, `denoise_ms > 0`, and `diff --max-ssim 0.99`.
- **OIDN:** Confirm `OIDN` with `denoise_ms > 0` in telemetry.
- **Gotchas:** `--denoise 1 --exr` writes denoised HDR into the EXR beauty layer (pass `--denoise 0` for raw radiance). Uncompressed 15-layer float EXRs are ~15–25 MB at `800x600`; keep routine proofs at `256x256`–`384x384`.

## Integrators, Spectral & Adaptive Sampling (`sampling-and-integrators`)
- **Spectral dispersion delta:** Render `showcase` (`256x192 @ 16 spp`) with `--spectral 0` vs `--spectral 1`, then `diff --max-ssim 0.998`.
- **Adaptive early-exit:** Tight thresholds (e.g. `0.05`) at low SPP may not trigger `[early-exit]`; use `cornell` (`256x256 @ 32 spp`) with `--adaptive 0.08 --adaptive-min-spp 4` and verify `telemetry.adaptive.converged_pct > 0` and `completed_passes <= 32`.
- **Gotcha:** `--restir`, `--restir-gi`, `--path-guiding`, `--sms-caustics`, and `--spectral` require an explicit `1` or `0` (not bare flags).

## SPPM & Production Passes (`sppm-and-passes`)
- **SPPM parity & SDS caustics:** Render `--integrator sppm --sppm-photons 262144 --spp 32..48 --denoise 0` on OptiX vs `--backend cwbvh` (`--min-ssim 0.99` on diffuse/caustic scenes, `--min-ssim 0.95` on glossy scenes with `|signed_mean_diff_lum| < 0.01`). When comparing un-denoised PT vs SPPM, check `signed_mean_diff_lum` rather than tight pixel SSIM (PT Monte Carlo noise lowers raw SSIM even when global radiance agrees within `< 1%`).
- **LPE, Light Groups & Cryptomatte EXR:** Render `materials` with `--restir 0 --denoise 0 --light-groups 1 --cryptomatte 1 --lpe "all=C.*L" --lpe "direct_diff=C<RD>L" --exr <out.exr> --exr-multilayer`, then inspect via `scripts/tools/render_inspector.py pass-sheet <out.exr> --out <sheet.png>` and verify `lpe_all` and `lightgroup_*` sum match beauty (`RMSE < 1e-4`) and `cryptomatte/*/manifest` string attributes are present.
- **Gotchas:** In PowerShell, always quote `--lpe "name=C<RD>L"` so `<` and `>` are not parsed as shell redirection. In `.pbrt` mirror test scenes, set `"bool remaproughness" [false]` on `conductor` with `"float roughness" [0.0]` (otherwise PBRT remaps tiny roughness to ~`0.25`).

## Camera Models, Realistic Lenses & Motion Blur (`camera-and-optics`)
- **Realistic lens focus & parity:** Render `cornell` (`384x384 @ 32 spp`) with `--camera-type realistic --lens-preset double_gauss_50mm --aperture-diameter 18 --focal-distance 3.6` on OptiX vs CWBVH8 (`--min-ssim 0.99`) and vs `--focal-distance 1.4` (`--max-ssim 0.98`).
- **Motion blur:** Render an animated `.glb` with `--shutter-open 0.0 --shutter-close 0.5 --motion-steps 8` vs `--shutter-close 0.0` (`--max-ssim 0.98`).
- **Gotchas:** Vector flags (`--cam-pos`, `--cam-lookat`, `--cam-up`, `--shift`, `--tilt`, `--radial-distortion`) require comma-separated floats with no spaces (`0.4,1.2,2.8`). Passing `--lens-preset` overrides scene `lensfile`. Realistic lenses apply natural optical vignetting and compact away clipped rays even when `--vignette 0`; extreme `--focal-distance` can darken the frame.
