# External scene and environment loading

Loads `.pbrt`, `.obj`/`.mtl`, `.glb`/`.gltf`, `.ply`, and `.usda` assets, lights them with `.hdr`/`.exr` environment maps or Hillaire (2020) physical sky, supports disk BVH caching, and exits `1` on missing or unsupported files.

## Sub-features

- `load-pbrt-film`: loads `assets/samples/cornell_sample.pbrt`, honors embedded `Film` resolution when `--width`/`--height` are omitted, and passes `check-pbrt`.
- `load-obj-glb-ply`: loads `.obj`+`.mtl`, `.glb`, and `.ply` files from `assets/samples/`.
- `load-env-and-sky`: lights scenes with `--env assets/samples/studio.hdr` (or `studio.exr`) and `--physical-sky`.
- `load-bvh-cache`: writes and reloads an isolated `.bvhcache` file under `scratch/`.
- `load-invalid-file`: exits `1` with stderr error on missing or unsupported paths.

## How to get to it (user POV)

- `build/momonga.exe --headless --file <path> [--file <second-path>] ...`.
- Add `--env <path.hdr|path.exr> --env-intensity <f> --env-rot <deg>`, `--physical-sky --sun-elevation <deg> --sun-azimuth <deg>`, or `--bvh-cache <cache-path>`.

## Driving it with verify_momonga.py

- **`.pbrt` preflight & `Film` resolution.** Run `& $PY $H check-pbrt --run-id $RUN_ID --feature external-scene-loading --step pbrt_preflight --scene assets/samples/cornell_sample.pbrt` (`result.ok == true`), then render `--file assets/samples/cornell_sample.pbrt --spp 8` omitting `--width`/`--height` and confirm `800x600` in telemetry.
- **`.glb` with HDR env.** Render `--file assets/samples/pbr_scene.glb --env assets/samples/studio.hdr --env-intensity 1.2 --width 256 --height 256 --spp 8` and confirm `Env: HDR`.
- **`.obj` with physical sky & isolated BVH cache.** Render `--file assets/samples/showcase.obj --backend cwbvh --physical-sky --sun-elevation 30 --width 256 --height 256 --spp 4 --bvh-cache build/verify-runs/$RUN_ID/scratch/showcase.bvhcache` twice (`obj_cache_write`, `obj_cache_read`) and confirm `files.bvh_cache.size_bytes > 0`.
- **Missing file error.** Run with `--expect-exit 1` on `--file assets/samples/does_not_exist.pbrt`.

## Gotchas

- Omitting `--width`/`--height` on a `.pbrt` with a `Film` block uses its embedded resolution; passing either overrides it.
- No `.usda` sample is committed under `assets/samples/`; create a temporary `.usda` in `scratch/` when verifying USD loading.
- Large scenes under `assets/scenes/` are gitignored and may be absent on a clean checkout.
