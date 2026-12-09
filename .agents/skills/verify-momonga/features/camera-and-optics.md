# Camera overrides, DoF, and realistic lenses

Camera and optics controls let a user override camera position, target, up vector, and FOV from the CLI, enable thin-lens depth of field with polygonal bokeh and optical vignetting, switch to physically traced multi-element spherical lens presets (`double_gauss_50mm`, `wide_22mm`, `tele_250mm`), and get a clean error when selecting an out-of-range camera index.

## Sub-features

- `cam-framing-override` overrides `--cam-pos`, `--cam-lookat`, `--cam-up`, and `--cam-fov` and produces a visibly reframed render.
- `cam-dof-bokeh` applies `--lens-radius`, `--focal-distance`, `--aperture-blades`, and `--vignette` with measurable defocus and edge darkening.
- `cam-realistic-lens` traces rays through a multi-element spherical lens prescription (`--lens-preset double_gauss_50mm`) with zero numerical defects.
- `cam-invalid-index` rejects an out-of-range `--camera` index with exit code `1` and an error on stderr.

## How to get to it (user POV)

- Override camera pose/FOV: `--cam-pos x,y,z --cam-lookat x,y,z --cam-up x,y,z --cam-fov <deg>`.
- Enable DoF, bokeh, and vignetting: `--lens-radius <r> --focal-distance <d> --aperture-blades <n> --vignette <strength>`.
- Select a multi-element lens preset: `--lens-preset double_gauss_50mm` (or `wide_22mm`, `tele_250mm`).
- Select a named scene camera by index: `--camera <idx>`.
- Interactive alternative (manual GUI only, not covered by this harness): orbit/pan/WASD in the viewport and adjust `Scene Camera`, `Camera FOV`, `Lens Radius`, and `Focal Distance` in `Momonga Telemetry & Controls`.

## Driving it with verify_momonga.py

Preconditions:

- `$PY` is `C:\Users\jd537\AppData\Local\Python\bin\python.exe` and `$H` is `.agents/skills/verify-momonga/scripts/verify_momonga.py`.
- `$RUN_ID` is initialized and `& $PY $H doctor --run-id $RUN_ID` reports `"ok": true`.

- **Default pinhole baseline.** Render `materials` with default pinhole camera. Run `& $PY $H render --run-id $RUN_ID --feature camera-and-optics --step materials_pinhole --stats -- --headless --scene materials --width 256 --height 192 --spp 16 --output build/verify-runs/$RUN_ID/evidence/camera-and-optics/materials_pinhole.png`. Exit code `0` and `defects.nan_pixels == 0`.
- **Thin-lens DoF + 6-blade bokeh + vignetting.** Run `& $PY $H render --run-id $RUN_ID --feature camera-and-optics --step materials_dof_bokeh --stats -- --headless --scene materials --lens-radius 0.08 --focal-distance 3.0 --aperture-blades 6 --vignette 0.4 --width 256 --height 192 --spp 16 --output build/verify-runs/$RUN_ID/evidence/camera-and-optics/materials_dof_bokeh.png`. Exit code `0`, `defects.nan_pixels == 0`. Diff against `materials_pinhole.png` with `--max-ssim 0.98` to prove visible defocus and vignetting.
- **Realistic multi-element lens preset.** Run `& $PY $H render --run-id $RUN_ID --feature camera-and-optics --step materials_double_gauss --stats -- --headless --scene materials --lens-preset double_gauss_50mm --focal-distance 3.5 --width 256 --height 192 --spp 16 --output build/verify-runs/$RUN_ID/evidence/camera-and-optics/materials_double_gauss.png`. Exit code `0`, `defects.nan_pixels == 0`, and non-zero luminance mean.
- **Camera framing override.** Reframe `cornell` with `--cam-pos 0.4,1.2,2.8 --cam-lookat 0,0.8,0 --cam-fov 55`. Run `& $PY $H render --run-id $RUN_ID --feature camera-and-optics --step cornell_reframed --stats -- --headless --scene cornell --cam-pos 0.4,1.2,2.8 --cam-lookat 0,0.8,0 --cam-fov 55 --width 256 --height 256 --spp 8 --output build/verify-runs/$RUN_ID/evidence/camera-and-optics/cornell_reframed.png`. Exit code `0` and visual inspection confirms an off-axis wider-angle view.
- **Out-of-range camera index error.** Run `& $PY $H render --run-id $RUN_ID --feature camera-and-optics --step invalid_camera_err --expect-exit 1 -- --headless --scene cornell --camera 99 --width 128 --height 128 --spp 2 --output build/verify-runs/$RUN_ID/scratch/invalid_cam.png`. Exit code `1` and stderr reports `Camera index 99 out of range`.
- **Visual proof.** Open `materials_pinhole.png`, `materials_dof_bokeh.png`, `materials_double_gauss.png`, and `cornell_reframed.png` with `read_file` to verify focal plane blur, vignetting, lens tracing, and reframed perspective.

## Gotchas

- Vector flags (`--cam-pos`, `--cam-lookat`, `--cam-up`) require comma-separated floats with no spaces (`0.4,1.2,2.8`); spaces or malformed values exit immediately with `Invalid --cam-pos value`.
- Unknown `--lens-preset` strings silently fall back to pinhole (`0`). Use exact preset names: `double_gauss_50mm` (`50mm`), `wide_22mm` (`22mm`), or `tele_250mm` (`250mm`).
- Realistic lens presets trace through physical glass elements and can darken or clip rays if `--focal-distance` is set far outside the scene depth; check luminance stats and inspect the rendered PNG.
