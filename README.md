# Momonga

**Momonga** is a PBRT-inspired **C++20 + CUDA 13.5 / OptiX Wavefront GPU Path Tracer** targeting NVIDIA Ampere (`sm_86`).

<p align="center">
  <img src="docs/renders/08_showcase_all_features.png" alt="Momonga Full Feature Showcase" width="820" />
</p>

## Feature Showcase

All renders below were rendered at **800×600** on an NVIDIA GeForce RTX 3080 (`Backend=OptiX` + `OptiX AI Denoiser`):

| | | |
| :---: | :---: | :---: |
| ![Showcase](docs/renders/08_showcase_all_features.png)<br><sub>**Full Feature Showcase**<br>Procedural marble, iridescence, SSS, velvet, curves & bloom</sub> | ![Volumes](docs/renders/03_volumes_cloud_fire.png)<br><sub>**Heterogeneous Volumes**<br>3D DDA cloud, blackbody fire plume & smoke</sub> | ![Cornell Fog](docs/renders/04_cornell_volumetric_fog.png)<br><sub>**Volumetric Fog**<br>Homogeneous Henyey–Greenstein medium & ceiling light beam</sub> |
| ![ReSTIR](docs/renders/05_many_lights_restir_di_gi.png)<br><sub>**Many-Lights Sampling**<br>128 area lights with ReSTIR DI & ReSTIR GI</sub> | ![Caustics](docs/renders/06_path_guiding_sms_caustics.png)<br><sub>**SMS Caustics & Path Guiding**<br>Specular Manifold Sampling & online vMF guiding</sub> | ![Spectral](docs/renders/07_spectral_prism_dispersion.png)<br><sub>**Spectral Dispersion**<br>Hero-wavelength spectral transport & Cauchy flint prism</sub> |
| ![Bokeh](docs/renders/09_bokeh_polygonal_vignette.png)<br><sub>**Polygonal Bokeh & DoF**<br>6-blade aperture stop, shallow DoF & optical vignetting</sub> | ![Nishita Sky](docs/renders/01_nishita_sky_agx.png)<br><sub>**Nishita Physical Sky**<br>Rayleigh/Mie sky dome, AgX tonemapping & Mitchell filter</sub> | ![PBRT v4](docs/renders/12_pbrtv4_curves_medium.png)<br><sub>**PBRT v4 Scene Loader**<br>`Shape "curve"`, `hair`, `MakeNamedMedium` & dispersion</sub> |

## Architecture & Capabilities

- **Wavefront SoA Pipeline**: Split GPU kernels (`GenerateCameraRays`, closest-hit tracing, `HandleMissRays`, `HandleAreaLightHits`, `EvalMatte`, `EvalGlossy`, `EvalGlassMirror`, `TraceShadowRays`, `ResolveAOV` & tonemap) using Structure-of-Arrays queues and material-category partitioning (`kMatte`, `kGlossy`, `kGlassMirror`) with zero GPU virtual dispatch.
- **Ray Tracing Backends & Acceleration**:
  - Hardware ray tracing via **NVIDIA OptiX** (`optixLaunch` / `optixAccelBuild`) with automatic fallback to an **Embree 4 → 8-wide quantized CWBVH8** (`CWBVHNode`, 80 bytes) GPU traversal backend.
  - Two-level TLAS/BLAS instancing, motion blur & refit support, two-level BVH caching/fingerprinting, hardware OptiX round cubic Bézier curves (`OPTIX_PRIMITIVE_TYPE_ROUND_CUBIC_BEZIER`; note a minor `~1e-4` radius-scaled phantom-intersector tolerance vs CWBVH8's exact swept-sphere solver on tightly packed thick curve roots), custom two-sided OptiX sphere intersection (preserving dielectric interior exits), watertight Woop ray-triangle intersection, and PBRT v3 `OffsetRayOrigin` error bounds (`Gamma(n)`).
  - **Light BVH** (Conty Estevez & Kulla) for $O(\log N)$ area-light importance sampling and MIS.
- **Integrators & Advanced Sampling**:
  - Temporal & spatial **ReSTIR DI** and **ReSTIR GI**.
  - Online von Mises–Fisher (**vMF**) Path Guiding and **Specular Manifold Sampling (SMS)** for refractive/reflective caustics.
  - 64D Z-Sobol blue-noise stratified sampling, adaptive convergence stopping, and ray sorting.
- **Materials, Spectral & Volumes**:
  - Coated diffuse/metal, anisotropic GGX, translucent, velvet sheen, thin-film iridescence, hair BSDF, random-walk subsurface scattering (SSS), multi-scatter rough dielectrics, Cauchy Abbe-number spectral dispersion (`--spectral 1`), and procedural FBM marble/wood/checker shaders.
  - Homogeneous & heterogeneous 3D voxel DDA volumes with Henyey–Greenstein phase function and Planck blackbody emission.
  - Catmull–Clark subdivision / displacement and cubic B-spline curve primitives (`Shape "curve"`).
- **Camera, Environment & Post-Processing**:
  - Thin-lens DoF, multi-element spherical lens prescriptions (`--lens-preset double_gauss_50mm`), polygonal aperture stops (`--aperture-blades`), and cosine-4th optical vignetting.
  - Analytical Nishita sky (`--physical-sky`), `.hdr`/`.exr` IBL, and `.ies` photometric profiles.
  - Box, Gaussian, Mitchell–Netravali, and Blackman–Harris pixel filters; **ACES**, **AgX**, **Khronos PBR Neutral**, **Reinhard**, and linear tonemappers; HDR bloom; **OptiX AI** & **OIDN 2.3** denoising; and single- or multi-layer uncompressed OpenEXR output (`--exr-multilayer`).
- **Scene Format Support**:
  - Built-in scenes (`cornell`, `materials`, `many_lights`, `volumes`, `showcase`) plus loaders for **PBRT v3/v4**, **OpenUSD ASCII (`.usda`)**, **glTF 2.0 / GLB**, **MaterialX (`.mtlx`)**, **Wavefront OBJ/MTL**, and **PLY**, with interactive GLFW + ImGui preview.

## Quickstart (Windows + CUDA 13.5 + MSVC)

### 1. Fetch Third-Party Dependencies
```powershell
python.exe scripts/fetch_deps.py
```
Downloads prebuilt Embree 4, OIDN 2.3, OptiX headers, GLFW, Dear ImGui, and header-only parsers (`stb`, `tinyexr`, `tinyobjloader`, `cgltf`, `miniply`) into `third_party/`.

### 2. Configure & Build
Initialize an MSVC x64 developer environment (including Ninja and CUDA 13.5 on `PATH`), then configure and build:
```powershell
cmake --preset windows-release
cmake --build build
```
Artifacts produced in `build/`: `momonga.exe` and `test_core.exe`.

### 3. Run Momonga
Launch interactive preview:
```powershell
.\build\momonga.exe --scene showcase
```
Run headless denoised renders or benchmarks:
```powershell
.\build\momonga.exe --headless --scene cornell --width 800 --height 600 --spp 128 --denoise 1 --benchmark --output build/cornell.png
.\build\momonga.exe --headless --scene volumes --tonemap agx --bloom 0.35 --bloom-threshold 1.2 --width 800 --height 600 --spp 128 --denoise 1 --output build/volumes.png
.\build\momonga.exe --headless --file assets/samples/cornell_sample.pbrt --width 800 --height 600 --spp 64 --denoise 1 --output build/sample.png
```
Export multi-layer OpenEXR (`beauty`, `albedo`, `normal`, `position`, `depth`, `direct`, `indirect`, `roughness`):
```powershell
.\build\momonga.exe --headless --scene cornell --width 800 --height 600 --spp 64 --output build/cornell.png --exr build/cornell.exr --exr-multilayer
```

### 4. Verification Suite
Run the full build, GPU rule/register-spill linter (`scripts/check_gpu_rules.py`), `clang-format`, `clang-tidy`, unit & GPU oracle test suite (`build/test_core.exe`), and CUDA `compute-sanitizer` (`memcheck` + `racecheck`):
```powershell
powershell -ExecutionPolicy Bypass -File scripts/verify.ps1
```

## License

Released under the [MIT License](LICENSE).
