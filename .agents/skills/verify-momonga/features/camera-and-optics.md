# Camera models, multi-element lenses, bokeh, and motion blur

Camera and optics controls support pose/FOV overrides, thin-lens DoF with polygonal or custom-texture bokeh, cat's-eye vignetting, Scheimpflug tilt-shift, radial distortion, physically traced multi-element lenses (`.dat`, `.zmx`, and presets) with focus solving and exit-pupil radiometry, fisheye, Omni-Directional Stereo (ODS), and multi-keyframe SE(3) SLERP shutter motion blur.

## Sub-features

- `cam-framing-override`: overrides `--cam-pos`, `--cam-lookat`, `--cam-up`, and `--cam-fov`.
- `cam-dof-bokeh-tilt`: applies `--lens-radius`, `--focal-distance`, `--aperture-blades`, `--aperture-map`, `--vignette`, `--cats-eye`, `--shift`, `--tilt`, and `--radial-distortion`.
- `cam-realistic-lens`: traces `--camera-type realistic` with `--lens-preset` or `--lens-file <path.dat|path.zmx>`, `--aperture-diameter <mm>`, and `--sensor-width <mm>` with focus adjustment and natural optical vignetting.
- `cam-fisheye-ods`: renders `--camera-type fisheye --fisheye-fov <deg>` and top-bottom `--camera-type ods --ipd <m>`.
- `cam-motion-blur`: renders SE(3) SLERP motion blur over `--shutter-open <t> --shutter-close <t> --motion-steps <N>`.
- `cam-invalid-index`: rejects an out-of-range `--camera` index with exit code `1`.

## How to get to it (user POV)

- Pose/FOV: `--cam-pos x,y,z --cam-lookat x,y,z --cam-up x,y,z --cam-fov <deg> --camera <idx>`.
- Thin-lens optics: `--lens-radius <r> --focal-distance <d> --aperture-blades <n> --aperture-map <img.png> --vignette <s> --cats-eye <s> --shift x,y --tilt xDeg,yDeg --radial-distortion k1,k2`.
- Camera models & realistic lenses: `--camera-type perspective|orthographic|environment|realistic|fisheye|ods`, `--lens-preset double_gauss_50mm|wide_22mm|tele_250mm`, `--lens-file <path.dat|path.zmx>`, `--aperture-diameter <mm>`, `--sensor-width <mm>`, `--fisheye-fov <deg>`, `--ipd <m>`.
- Motion blur: `--anim-time <t> --shutter-open <t0> --shutter-close <t1> --motion-steps <N>` (or `--shutter-time <dt>`).

## Driving it with verify_momonga.py

- **Realistic focus shift & backend parity.** Render `cornell` at `384x384 @ 32 spp` with `--camera-type realistic --lens-preset double_gauss_50mm --aperture-diameter 18 --focal-distance 3.6` on both `--backend optix` (`realistic_focus_optix`) and `--backend cwbvh` (`realistic_focus_cwbvh`), plus `--focal-distance 1.4` (`realistic_defocus_optix`). Diff OptiX vs CWBVH8 with `--min-ssim 0.99` and focus vs defocus with `--max-ssim 0.98`.
- **Fisheye & ODS stereo.** Render `materials` with `--camera-type fisheye --fisheye-fov 180` (`384x384 @ 24 spp`) and `--camera-type ods --ipd 0.12 --cam-pos 0,1.2,2.4 --cam-lookat 0,0.8,0` (`512x512 @ 16 spp`). Both exit `0` with `defects.nan_pixels == 0`; visual check confirms clipped circular fisheye and top/bottom stereo parallax.
- **Tilt-shift, cat's-eye, and custom bokeh.** Render `materials` with `--shift 0.15,0 --tilt 0,24 --lens-radius 0.14 --focal-distance 4.5 --cats-eye 0.55` (or pass `--aperture-map <mask.png>`). Diff against pinhole with `--max-ssim 0.98`.
- **Multi-step SLERP motion blur.** Render an animated `.glb` at `--shutter-open 0.0 --shutter-close 0.5 --motion-steps 8` and diff against `--shutter-close 0.0` with `--max-ssim 0.98`.
- **Out-of-range camera index error.** Run `& $PY $H render --run-id $RUN_ID --feature camera-and-optics --step invalid_camera_err --expect-exit 1 -- --headless --scene cornell --camera 99 --width 128 --height 128 --spp 2 --output build/verify-runs/$RUN_ID/scratch/invalid_cam.png`. Exit code `1` with stderr `Camera index 99 out of range`.

## Gotchas

- Vector flags (`--cam-pos`, `--cam-lookat`, `--cam-up`, `--shift`, `--tilt`, `--radial-distortion`) require comma-separated floats with no spaces (`0.4,1.2,2.8`).
- Unknown `--lens-preset` strings silently fall back to pinhole (`0`); use exact names `double_gauss_50mm` (`50mm`), `wide_22mm` (`22mm`), or `tele_250mm` (`250mm`). Passing `--lens-preset` overrides any scene-specified `lensfile`.
- Realistic lenses apply natural optical vignetting and compact away clipped rays even when `--vignette 0`; setting `--focal-distance` far outside scene depth can darken or blur the frame.
