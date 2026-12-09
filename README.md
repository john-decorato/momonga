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

### PBRT v4 Asset Showcase

Rendered directly from native PBRT v4 assets at **1280×720** / **1280×560 @ 256 spp** on an NVIDIA GeForce RTX 3080 (`Backend=OptiX`, 256D Z-Sobol, Mitchell filter, OptiX AI Denoiser):

| | | |
| :---: | :---: | :---: |
| ![Kitchen](docs/renders/pbrt4_kitchen.png)<br><sub>**Kitchen** (`10.96 s`)<br>1.41M tris, 18 textures, ReSTIR DI, vMF guiding & AgX</sub> | ![Breakfast Room](docs/renders/pbrt4_breakfast_room.png)<br><sub>**Breakfast Room** (`2.57 s`)<br>270K tris, `distant` sun, `.pfm` IBL, vMF guiding & ACES</sub> | ![Breakfast God-Rays](docs/renders/pbrt4_breakfast_godrays.png)<br><sub>**Breakfast Room (God-Rays)** (`4.12 s`)<br>Henyey–Greenstein fog (`g=0.86`), bloom & AgX</sub> |

| | |
| :---: | :---: |
| ![Transparent Machines 675](docs/renders/pbrt4_transparent_machines_675_spectral.png)<br><sub>**Transparent Machines — Frame 675** (`2.36 s`)<br>1.58M tris, 32-bounce 4-λ HWSS Schott `glass-BK7` Sellmeier dispersion</sub> | ![Transparent Machines 542](docs/renders/pbrt4_transparent_machines_542_spectral.png)<br><sub>**Transparent Machines — Frame 542** (`1.32 s`)<br>1.31M tris, 32-bounce 4-λ HWSS Schott `glass-BK7` Sellmeier dispersion</sub> |

## Architecture & Capabilities

- **Wavefront SoA Pipeline**: Split GPU kernels (`GenerateCameraRays`, closest-hit tracing, `HandleMissRays`, `HandleAreaLightHits`, `EvalMatte`, `EvalGlossy`, `EvalGlassMirror`, `EvalSpecialMaterials`, `StepSubsurface`, `SampleMedium`, `TraceShadowRays`, `UpdateAdaptiveVariance`, `ResolveAOV` & tonemap) using Structure-of-Arrays queues and material-category partitioning (`kMatte`, `kGlossy`, `kGlassMirror`, `kSpecial`) with zero GPU virtual dispatch.
- **Ray Tracing Backends & Acceleration**:
  - Hardware ray tracing via **NVIDIA OptiX** (`optixLaunch` / `optixAccelBuild`) with automatic fallback to an **Embree 4 → 8-wide quantized CWBVH8** (`CWBVHNode`, 80 bytes) GPU traversal backend.
  - Two-level TLAS/BLAS instancing, motion blur & refit support, two-level BVH caching/fingerprinting, hardware OptiX round cubic Bézier curves (`OPTIX_PRIMITIVE_TYPE_ROUND_CUBIC_BEZIER`; note a minor `~1e-4` radius-scaled phantom-intersector tolerance vs CWBVH8's exact swept-sphere solver on tightly packed thick curve roots), custom two-sided OptiX sphere intersection (preserving dielectric interior exits), watertight Woop ray-triangle intersection, and PBRT v3 `OffsetRayOrigin` error bounds (`Gamma(n)`).
  - **Light BVH** (Conty Estevez & Kulla) for $O(\log N)$ area-light importance sampling and MIS.
- **Integrators & Advanced Sampling**:
  - Temporal & spatial **ReSTIR DI** (visibility-verified reuse with glossy/depth/normal guards) and 3-tier **ReSTIR GI** (full-frame, sliced, and tiled unbiased secondary-bounce reuse).
  - Online EM 4-lobe von Mises–Fisher (**vMF**) Path Guiding (spatial hash grid with balance-heuristic BSDF + guiding MIS) and physically-based 1-vertex **Specular Manifold Sampling (SMS)** (Newton–Raphson half-vector solver, geometric Jacobian, unbiased Bernoulli inverse-PDF estimation for mirror/dielectric caustics; 2-vertex `L -> S -> S -> D` solid-sphere transmission caustics are beyond the 1-vertex scope).
  - **256D Joe–Kuo Z-Sobol** cross-pixel blue-noise sampling (`--sampler zsobol|sobol|independent`), **tile-aware chromatic adaptive sampling** (`--adaptive`, `--adaptive-min-spp`) using Welford per-channel RGB tracking with dark-surface Laplace UCB anti-pinhole protection, warp-ballot early-exit, Viridis sample-count/error AOV heatmaps, and ray sorting.
- **Materials, Spectral & Volumes**:
  - Coated diffuse/metal, anisotropic GGX, translucent, velvet sheen, thin-film iridescence, hair BSDF, random-walk subsurface scattering (SSS), multi-scatter rough dielectrics, true **4-wavelength Hero Wavelength Spectral Sampling (HWSS)** paired with a Jakob & Hanika **3D RGB2Spec sigmoid-polynomial LUT**, Cauchy/Sellmeier dielectric dispersion (`--spectral 1`), measured conductor SPDs, blackbody emitters, spectral participating media/Beer–Lambert absorption, dispersive multi-element camera lenses, and procedural FBM marble/wood/checker shaders.
  - Homogeneous & heterogeneous 3D voxel DDA volumes with Henyey–Greenstein phase function and Planck blackbody emission.
  - Catmull–Clark subdivision / displacement and cubic B-spline curve primitives (`Shape "curve"`).
- **Camera, Environment & Post-Processing**:
  - Thin-lens DoF, multi-element spherical lens prescriptions (`--lens-preset double_gauss_50mm`), polygonal aperture stops (`--aperture-blades`), and cosine-4th optical vignetting.
  - Analytical Nishita sky (`--physical-sky`), `.hdr`/`.exr`/`.pfm` IBL, and `.ies` photometric profiles.
  - Physically exact Box, edge-zeroed Gaussian, **signed Mitchell–Netravali** (with negative sharpening lobes via `|f(x)|` importance sampling), and Blackman–Harris pixel filters (`--filter`, `--filter-radius`, `--filter-sigma`, `--filter-b`, `--filter-c`); **ACES**, **AgX**, **Khronos PBR Neutral**, **Reinhard**, and linear tonemappers; HDR bloom; temporal & tiled **OptiX AI** (with 2D motion vectors) & **OIDN 2.3** denoising; and single- or **13-layer** uncompressed OpenEXR output (`--exr-multilayer`).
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
Export 13-layer OpenEXR (`beauty`, `albedo`, `normal`, `position`, `depth`, `direct`, `indirect`, `roughness`, `metallic`, `objectId`, `motion`, `samples`, `error`):
```powershell
.\build\momonga.exe --headless --scene cornell --width 800 --height 600 --spp 64 --sampler zsobol --filter mitchell --filter-radius 2.0 --adaptive 0.05 --adaptive-min-spp 8 --output build/cornell.png --exr build/cornell.exr --exr-multilayer
```

### 4. Verification Suite
Run the build, GPU rule/zero-warning/`ptxas` register-spill linter (`scripts/check_gpu_rules.py`), `clang-format`, `clang-tidy`, unit & GPU oracle test suite (`build/test_core.exe`), and CUDA `compute-sanitizer` (`memcheck` + `racecheck`):
```powershell
powershell -ExecutionPolicy Bypass -File scripts/verify.ps1
```
Run the full release gate (strict oracle checks, mandatory `ptxas` spill check across all compiled kernels, 76 tests in `test_core.exe --strict-oracles`, and extended multi-backend/multi-scene `compute-sanitizer` matrix):
```powershell
powershell -ExecutionPolicy Bypass -File scripts/verify.ps1 -ExtendedSanitizer -StrictOracles -RequirePtxas
```

## License

Released under the [MIT License](LICENSE).
