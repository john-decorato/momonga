# External scene and environment loading

External scene loading lets a user render assets from `.pbrt`, `.obj`/`.mtl`, `.glb`/`.gltf`, `.ply`, and `.usda` files, light them with `.hdr`/`.exr` environment maps or analytical Nishita physical sky, reuse a disk BVH cache on subsequent loads, and receive a clear failure when an asset is missing or unsupported.

## Sub-features

- `load-pbrt-film` loads a `.pbrt` scene (`assets/samples/cornell_sample.pbrt`), honors its `Film` resolution when `--width`/`--height` are omitted, and passes camera/light winding validation.
- `load-obj-glb-ply` loads Wavefront `.obj`+`.mtl`, glTF `.glb`, and `.ply` files from `assets/samples/` with auto-framed camera and default lighting.
- `load-env-and-sky` lights a scene with `--env assets/samples/studio.hdr` (or `studio.exr`) and `--physical-sky`.
- `load-bvh-cache` writes a `.bvhcache` file to an isolated scratch path on first load and reloads it on a second invocation.
- `load-invalid-file` fails cleanly with exit code `1` and an error on stderr when given a missing file or unsupported extension.

## How to get to it (user POV)

- Run `build/momonga.exe --headless --file <path> [--file <second-path>] ...` in a terminal.
- Add `--env <path.hdr|path.exr> --env-intensity <f> --env-rot <deg>` or `--physical-sky --sun-elevation <deg> --sun-azimuth <deg>`.
- Add `--bvh-cache <cache-path>` to persist and reload the acceleration structure.
- Interactive alternative (manual GUI only, not covered by this harness): enter paths in `Scene File` / `Env Map` and click `Load`, `Append`, or `Set Env` in `Momonga Telemetry & Controls`.

## Driving it with verify_momonga.py

Preconditions:

- `$PY` is `C:\Users\jd537\AppData\Local\Python\bin\python.exe` and `$H` is `.agents/skills/verify-momonga/scripts/verify_momonga.py`.
- `$RUN_ID` is initialized and `& $PY $H doctor --run-id $RUN_ID` reports `"ok": true` (confirming all `assets/samples/*` files exist).

- **Validate `.pbrt` framing and light winding.** Run `& $PY $H check-pbrt --run-id $RUN_ID --feature external-scene-loading --step pbrt_preflight --scene assets/samples/cornell_sample.pbrt`. Exit code `0`, `result.ok == true`, and `warnings` is empty.
- **Render `.pbrt` using its embedded `Film` resolution.** Omit `--width` and `--height`. Run `& $PY $H render --run-id $RUN_ID --feature external-scene-loading --step pbrt_cornell --stats -- --headless --file assets/samples/cornell_sample.pbrt --spp 8 --output build/verify-runs/$RUN_ID/evidence/external-scene-loading/pbrt_cornell.png`. Exit code `0`, telemetry reports `[cornell_sample]` at `800x600 @ 8 spp` (matching the `.pbrt` `Film` block), `Tex: 1`, and `defects.nan_pixels == 0`.
- **Render `.glb` with HDR environment map.** Run `& $PY $H render --run-id $RUN_ID --feature external-scene-loading --step glb_env --stats -- --headless --file assets/samples/pbr_scene.glb --env assets/samples/studio.hdr --env-intensity 1.2 --width 256 --height 256 --spp 8 --output build/verify-runs/$RUN_ID/evidence/external-scene-loading/glb_env.png`. Exit code `0`, telemetry reports `Env: HDR`, non-zero triangles, and `defects.nan_pixels == 0`.
- **Render `.obj` with physical sky and isolated BVH cache (cold + warm).** Run twice against `--bvh-cache build/verify-runs/$RUN_ID/scratch/showcase.bvhcache` on `--backend cwbvh`: first `--step obj_cache_write` (`--headless --file assets/samples/showcase.obj --backend cwbvh --physical-sky --sun-elevation 30 --width 256 --height 256 --spp 4 --bvh-cache build/verify-runs/$RUN_ID/scratch/showcase.bvhcache --output build/verify-runs/$RUN_ID/evidence/external-scene-loading/obj_cache_write.png`), then `--step obj_cache_read` with the same cache path and `--output .../obj_cache_read.png`. Both exit `0`, `files.bvh_cache.exists == true` with `size_bytes > 0`, and `obj_cache_read` produces matching geometry.
- **Error path for missing or unsupported file.** Run `& $PY $H render --run-id $RUN_ID --feature external-scene-loading --step missing_file_err --expect-exit 1 -- --headless --file assets/samples/does_not_exist.pbrt --width 128 --height 128 --spp 2 --output build/verify-runs/$RUN_ID/scratch/missing.png`. Exit code `1` and stderr reports failure to load the file.
- **Visual proof.** Open `pbrt_cornell.png`, `glb_env.png`, and `obj_cache_write.png` with `read_file` to verify geometry framing, checker texture, and sky/env lighting.

## Gotchas

- Never pass `--bvh-cache auto` during verification; it writes `<asset>.bvhcache` directly inside `assets/samples/`. Always point `--bvh-cache` at `build/verify-runs/$RUN_ID/scratch/`.
- When a `.pbrt` file specifies `Film "image" "integer xresolution" ... "integer yresolution" ...`, omitting `--width` and `--height` uses the scene's resolution rather than `1280x720`; passing either `--width` or `--height` overrides the `Film` resolution.
- No `.usda` sample is committed under `assets/samples/`; if verifying `.usda`, either create a minimal `.usda` fixture in `build/verify-runs/$RUN_ID/scratch/` or report `.usda` as skipped due to missing sample asset.
- Large scenes under `assets/scenes/` (Bistro, Sponza, etc.) are gitignored and may not exist on a fresh checkout; never make baseline verification depend on them.
