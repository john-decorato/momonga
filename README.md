# Momonga

**Momonga** is a PBRT v3/v4-inspired **C++20 + CUDA 13.5 / NVIDIA OptiX Wavefront GPU Path Tracer** targeting modern NVIDIA GPUs (`sm_75` through `sm_100`, tuned for Ampere `sm_86`) across Windows and Linux.

It combines a split Structure-of-Arrays (SoA) wavefront GPU architecture (125 CUDA kernels, **0 bytes of register spill** across `sm_86`) with full **OptiX ↔ Embree/LBVH CWBVH8** backend parity, **OpenPBR 1.0** shading, **4-wavelength Hero Wavelength Spectral Sampling (HWSS)**, **GPU SPPM**, **ReSTIR DI & GI**, **online vMF Path Guiding**, **Specular Manifold Sampling**, sparse **OpenVDB/NanoVDB** media, **OpenColorIO v2.4.2**, **OpenEXRCore v3.3.3**, and native production scene loaders.

<p align="center">
  <img src="docs/renders/pbrt4_watercolor.png" alt="Watercolor PBRT v4 Studio rendered in Momonga" width="900" />
  <br />
  <sub><strong>Watercolor (PBRT v4)</strong> — 24.8M effective triangles, 55 TLAS instances, 138 textures, 2 skylight portal lights, <code>diffusetransmission</code> foliage &amp; <code>coateddiffuse</code> surfaces.<br />
  Rendered at 960×720 @ 256 spp (1.12 billion rays) in <strong>15.51 s</strong> (71.96 Mrays/s) on an NVIDIA GeForce RTX 3080 with OptiX AI Denoiser, 8000 K Bradford WB &amp; AgX Punchy.</sub>
</p>

---

## PBRT v4 Production Scene Showcase

All scenes below were loaded directly from native PBRT v4 assets and rendered headlessly on a single **NVIDIA GeForce RTX 3080** (`Backend=OptiX`, 256D Joe–Kuo Z-Sobol, signed Mitchell–Netravali filter, OptiX AI Denoiser):

### Villa (Daylight & Twilight)

| | |
| :---: | :---: |
| ![Villa Daylight](docs/renders/pbrt4_villa_daylight.png)<br><sub>**Villa — Daylight** (`1280×618 @ 256 spp`, `11.26 s`, `77.33 Mrays/s`)<br>5.03M effective tris (147 TLAS instances), `thindielectric` windows, `coateddiffuse` parquet/books, vMF path guiding & AgX</sub> | ![Villa Lights On](docs/renders/pbrt4_villa_lights_on.png)<br><sub>**Villa — Lights On** (`1280×568 @ 256 spp`, `10.83 s`, `75.55 Mrays/s`)<br>5.03M effective tris, 32 area + 6 punctual blackbody spot/point lights, 5000 K Bradford WB, vMF guiding & AgX</sub> |

### Interiors, Volumetrics & Spectral Dispersion

| | | |
| :---: | :---: | :---: |
| ![Kitchen](docs/renders/pbrt4_kitchen.png)<br><sub>**Kitchen** (`1280×720 @ 256 spp`, `10.96 s`)<br>1.41M tris, 18 textures, ReSTIR DI, vMF guiding & AgX</sub> | ![Breakfast Room](docs/renders/pbrt4_breakfast_room.png)<br><sub>**Breakfast Room** (`1280×720 @ 256 spp`, `2.57 s`)<br>270K tris, `distant` sun, `.pfm` IBL, vMF guiding & ACES</sub> | ![Breakfast God-Rays](docs/renders/pbrt4_breakfast_godrays.png)<br><sub>**Breakfast Room — God-Rays** (`1280×720 @ 256 spp`, `4.12 s`)<br>Henyey–Greenstein fog (`g=0.86`), mipmap bloom & AgX</sub> |

| | |
| :---: | :---: |
| ![Transparent Machines 675](docs/renders/pbrt4_transparent_machines_675_spectral.png)<br><sub>**Transparent Machines — Frame 675** (`1280×560 @ 256 spp`, `2.36 s`)<br>1.58M tris, 32-bounce 4-λ HWSS Schott `glass-BK7` Sellmeier dispersion</sub> | ![Transparent Machines 542](docs/renders/pbrt4_transparent_machines_542_spectral.png)<br><sub>**Transparent Machines — Frame 542** (`1280×560 @ 256 spp`, `1.32 s`)<br>1.31M tris, 32-bounce 4-λ HWSS Schott `glass-BK7` Sellmeier dispersion</sub> |

---

## Feature & Optics Gallery

Rendered at **800×600** on an NVIDIA GeForce RTX 3080 (`Backend=OptiX` + `OptiX AI Denoiser`):

| | | |
| :---: | :---: | :---: |
| ![Showcase](docs/renders/08_showcase_all_features.png)<br><sub>**Full Feature Showcase**<br>Procedural marble, polarized thin-film, SSS, LTC velvet, curves & bloom</sub> | ![Volumes](docs/renders/03_volumes_cloud_fire.png)<br><sub>**Heterogeneous Volumes**<br>Sparse HDDA cloud, Planck blackbody fire plume & smoke</sub> | ![Cornell Fog](docs/renders/04_cornell_volumetric_fog.png)<br><sub>**Volumetric Fog**<br>Homogeneous Henyey–Greenstein medium & ceiling light beam</sub> |
| ![ReSTIR](docs/renders/05_many_lights_restir_di_gi.png)<br><sub>**Many-Lights Sampling**<br>128 area lights with Light BVH, ReSTIR DI & ReSTIR GI</sub> | ![Caustics](docs/renders/06_path_guiding_sms_caustics.png)<br><sub>**SMS Caustics & Path Guiding**<br>Specular Manifold Sampling & online EM vMF guiding</sub> | ![Spectral](docs/renders/07_spectral_prism_dispersion.png)<br><sub>**4-λ HWSS Spectral Dispersion**<br>Jakob–Hanika RGB2Spec LUT & Cauchy/Sellmeier prism</sub> |
| ![Bokeh](docs/renders/09_bokeh_polygonal_vignette.png)<br><sub>**Polygonal Bokeh & DoF**<br>6-blade aperture stop, shallow DoF & optical vignetting</sub> | ![Physical Sky](docs/renders/01_nishita_sky_agx.png)<br><sub>**Physical Sky & Filmic Grading**<br>Multi-scattering sky dome, AgX & signed Mitchell filter</sub> | ![PBRT v4 Curves & Media](docs/renders/12_pbrtv4_curves_medium.png)<br><sub>**Curves, Hair & Media**<br>`Shape "curve"`, Chiang hair BSDF, `MakeNamedMedium` & dispersion</sub> |

### Multi-Layer OpenEXR AOV, LPE & Cryptomatte Pipeline

<p align="center">
  <img src="docs/renders/14_aov_pass_sheet.png" alt="Multi-Layer OpenEXR AOV Contact Sheet" width="900" />
  <br />
  <sub><strong>24-Layer Compressed 16-bit HALF OpenEXR Inspection Sheet</strong> — Beauty, Albedo, World Normal, Depth (p2–p98), Direct, Indirect, Roughness &amp; Zero-Defect Diagnostics (0 NaN/Inf/fireflies), exported alongside OSL LPE passes, Light Groups, Motion Vectors, Adaptive Error, and float32 Cryptomatte 1.2.0 IDs.</sub>
</p>

---

## Wavefront GPU Architecture

Momonga separates ray generation, intersection, procedural shading, material evaluation, participating media, subsurface scattering, shadow visibility, and post-processing into coalesced Structure-of-Arrays (SoA) queues with **zero GPU virtual dispatch** and **material-category partitioning** (`kMatte`, `kGlossy`, `kGlassMirror`, `kSpecial`):

```mermaid
flowchart LR
    Cam["GenerateCameraRays\n(256D Z-Sobol / Lenses / Motion)"] --> Sort["Ray Sort\n(Material / Dir)"]
    Sort --> Trace["Closest-Hit Trace\n(OptiX RT or CWBVH8)"]
    Trace --> Med["SampleMedium\n(HDDA / Miller Spectral / Equiangular)"]
    Trace --> Miss["HandleMissRays\n(O(1) Alias IBL / Hillaire Sky / Portals)"]
    Trace --> Emissive["HandleAreaLightHits\n(Light BVH MIS)"]
    Trace --> Proc["EvalProceduralShaders\n(20-Node 15-Ch DAG VM)"]
    Proc --> Matte["EvalMatte"]
    Proc --> Glossy["EvalGlossy"]
    Proc --> Glass["EvalGlassMirror"]
    Proc --> Special["EvalSpecialMaterials\n(Layered / Hair / SSS / Mix)"]
    Special --> SSS["StepSubsurface\n(128-Step Dwivedi/Burley Walk)"]
    Matte & Glossy & Glass & Special & Med --> Restir["ReSTIR DI / GI\n+ vMF Guiding + SMS"]
    Restir --> Shadow["TraceShadowRays\n(OptiX / CWBVH8 + Medium Interface)"]
    Shadow --> Film["FilmBuffer + AOVs\n(LPE / Light Groups / Cryptomatte)"]
    Film --> Post["Denoise (OptiX AI / OIDN)\n→ Mipmap Bloom → OCIO / AgX → EXR/PNG"]
```

---

## Complete Feature Set

### Ray Tracing Backends, Acceleration & Geometry
- **Dual Backend Numerical Parity**: Hardware ray tracing via **NVIDIA OptiX** (`optixLaunch` / `optixAccelBuild`) paired with an **Embree 4 → 8-wide quantized CWBVH8** (`CWBVHNode`, 80 bytes) GPU traversal backend, plus a pure-CUDA **LBVH / PLOC** GPU builder (`--bvh-builder lbvh`) and GPU CWBVH8 refit.
- **Two-Level TLAS/BLAS & Instancing**: Nested transform hierarchies, per-instance material overrides, 8-bit ray visibility masks, and two-level fingerprinted binary BVH disk caching (`--bvh-cache`).
- **Exact Intersection & Numeric Core**: Watertight sheared ray-triangle intersection (Woop et al. 2013) with `double` edge-tie fallback, PBRT `OffsetRayOrigin(p, pError, n, w)` via `Gamma(n)`, strong non-convertible `Point3f`/`Vec3f`/`Normal3f`, `Interval`/`EFloat`, FMA `DifferenceOfProducts`, and FP64 full-pivoting matrix inversion.
- **Accelerated Curves & Analytic Primitives**: 12-bin SAH extra-primitive BVH + hardware OptiX curves/spheres supporting recursive cubic Bézier, B-spline, Catmull–Rom, and ribbon curves (`Shape "curve"`), partial spheres (`zMin`/`zMax`/`phiMax`), cylinders, cones, disks, paraboloids, and point clouds.
- **Subdivision & Displacement**: Catmull–Clark and Loop subdivision (`--subdiv-scheme`, `--subdiv-levels`) with edge/vertex creases, UV-seam preservation, screen-space adaptive tessellation (`--adaptive-subdiv`), and HDR EXR / BCn / tangent- & object-space vector displacement (`--displacement-map`).
- **Animation, Skinning & SE(3) Motion Blur**: 8-bone LBS and Dual-Quaternion Skinning (`--skinning-mode lbs|dqs`) via 6 GPU compute skinning kernels, morph-target normal/tangent deltas, multi-clip selection, `KHR_animation_pointer`, multi-keyframe TRS + quaternion SLERP (`OptixSRTMotionTransform`), `[shutterOpen, shutterClose]` intervals, combined deformation + instance motion blur, and STBVH temporal splits.

### Integrators, Sampling & Variance Reduction
- **Wavefront Path Tracing & GPU SPPM**: Full unidirectional path tracer (`--integrator path`) plus GPU **Stochastic Progressive Photon Mapping** (`--integrator sppm`, `--sppm-photons`, `--sppm-radius`, `--sppm-alpha`) for SDS and dispersive spectral caustics across both OptiX and CWBVH8.
- **ReSTIR DI & 3-Tier ReSTIR GI**: Visibility-verified temporal & spatial ReSTIR DI (pairwise MIS, motion-vector temporal reprojection, QMC candidates) and 3-tier unbiased ReSTIR GI (full-frame, bounce-sliced, and tiled) with spectral, media, and motion-blur interoperability.
- **Online Path Guiding & SMS Caustics**: Online EM 4-lobe **von Mises–Fisher (vMF)** Path Guiding (`--path-guiding 1`) with spatial hash grid and cosine-BSDF MIS, plus physically-based 1-vertex **Specular Manifold Sampling (SMS)** (`--sms-caustics 1`) with Newton–Raphson half-vector solver, geometric Jacobian, and Zeltner unbiased Bernoulli inverse-PDF estimation.
- **QMC Samplers, Adaptive Sampling & Signed Filters**: 256D Joe–Kuo **Z-Sobol** blue-noise (`--sampler zsobol`), Owen-scrambled Sobol (`owen-sobol`), and Independent samplers; tile-aware chromatic Welford RGB **adaptive sampling** (`--adaptive`, `--adaptive-min-spp`) with dark-surface Laplace UCB anti-pinhole guard and warp-ballot early exit; signed **Mitchell–Netravali** (with negative sharpening lobes), Box, edge-zeroed Gaussian, and Blackman–Harris pixel filters.
- **Path Controls**: Independent per-ray-type bounce limits (`--max-diffuse-depth`, `--max-glossy-depth`, `--max-transmission-depth`, `--max-sss-depth`, `--volume-max-depth`), path regularization (`--regularize`), Russian roulette start depth (`--rr-start-depth`), indirect radiance clamping (`--clamp-indirect`), and normalized crop windows (`--crop`).

### Materials, OpenPBR 1.0 & 4-λ Spectral Transport
- **Unified Uber-Material (`GpuMaterial` 208 B + `GpuMaterialExt` 240 B)**: 13 material types (`kMatte`, `kMirror`, `kGlass`, `kMetal`, `kPlastic`, `kPrincipled`, `kTranslucent`, `kSubstrate`, `kSubsurface`, `kHair`, `kLayered`, `kMix`, `kInterface`) with continuous `transmission`, `subsurface`, `diffuse_transmission`, `unlit`, `double-sided`, and shadow-terminator compensation.
- **OpenPBR 1.0 / PBRT v4 Core BSDFs**: Energy-preserving **EON/Fujii** diffuse roughness, **OpenPBR F82** metallic edge tint, full anisotropic GGX clearcoat (`coat_ior`, `coat_color`, `coat_anisotropy`, `coat_darkening`, `coat_normal`), **Zeltner (2022) LTC microfiber sheen**, 3D **dielectric multiscatter LUT** `E(cos, rough, eta)`, exact **`ThinDielectric`** (`R = 2F/(1+F)`, `T = (1-F)/(1+F)`), **`DiffuseTransmission`**, runtime stochastic **`MixMaterial`**, and zero-bounce **`InterfaceMaterial`**.
- **Specialized Physical Models**:
  - **Guo et al. (2018) Stochastic Random-Walk `LayeredBxDF`** for `coateddiffuse` / `coatedconductor` and stacked materials.
  - **Marschner / Chiang Hair BSDF** with cross-sectional curve offset `h`, cuticle tilt `alpha`, Bravais `eta'`, eumelanin/pheomelanin/direct-`sigma_a`/color-inversion modes, medulla, and dual scattering.
  - **Random-Walk Subsurface Scattering (SSS)** with dedicated 128-step budget (`--sss-max-steps`), Dwivedi guiding / Burley diffusion, rough dielectric entry/exit, and `objectId` boundary filtering.
  - **Polarized s/p Airy Thin-Film Iridescence** supporting both dielectric and complex conductor substrates inside non-air incident media.
- **True 4-Wavelength Hero Wavelength Spectral Sampling (`--spectral 1`)**: Jakob & Hanika **3D RGB2Spec** sigmoid-polynomial LUT, Cauchy Abbe & Schott **Sellmeier** glass dispersion (`glass-BK7`, `SF11`, `BaF10`, `FK51A`, `LaSF9`, `F5`), native measured conductor SPDs ($n(\lambda), k(\lambda)$), Planck blackbody emitters, spectral participating media, and chromatic lens dispersion.

### Lighting, Atmosphere & Participating Media
- **Unified Power-Weighted Light BVH**: Conty Estevez & Kulla Light BVH covering emissive triangle meshes, instanced area lights, and BVH-intersectable analytic sphere/disk/quad/punctual lights with cone bounds (`cosThetaE`), textured area-light importance sampling, and animation refit.
- **Environment Maps, Portals & Hillaire Physical Sky**: O(1) alias-table HDRI sampling (`.exr`/`.hdr`/`.pfm`) with 3D Euler rotation, RGB tint, multi-infinite lights, and **Portal Light** importance sampling (`--portal`); **Hillaire (2020) multi-scattering physical sky** (`--physical-sky`) with analytic sun disk MIS, configurable turbidity/ozone/aerosol/altitude/ground albedo, and atmospheric **aerial perspective**.
- **Photometric & Projected Lights**: **IES Type A/B/C** photometric profiles (`--ies`, including `TILT=INCLUDE`) and **Gobo** projected spotlights (`--gobo`, FOV, aspect, roll).
- **Sparse Volumes & Nested Dielectrics**: Sparse FP16 brick volumes from **OpenVDB (`.vdb`)**, **NanoVDB (`.nvdb`)**, and multi-channel `.vol` (`density`, `temperature`, `albedo`, `velocity`) with affine transforms and instancing; capless HDDA + Russian roulette, **Miller et al. (2019) spectral tracking**, Planck $\times \sigma_a$ blackbody emission, 5 phase functions (`hg`, `dual-hg`, `rayleigh`, `mie`, `hg-draine`), **Equiangular MIS** (`--equiangular`), emissive-volume NEE, and an **8-slot 32-bit ref-counted `MediumStack`** unifying nested dielectrics and mesh-bounded `MediumInterface` colored shadows.

### Cameras, Realistic Optics, Textures & Procedural Shader Graph
- **6 Camera Models**: Perspective, Orthographic, Environment (360°), **Realistic Multi-Element Lenses** (`--lens-preset double_gauss_50mm|wide_22mm|tele_250mm` or PBRT `.dat` / Zemax `.zmx` via `--lens-file`, thick-lens focus solver, 64-zone exit-pupil radiometry, clipped-ray compaction, chromatic dispersion), Fisheye (`--fisheye-fov`), and **Omnidirectional Stereo (ODS)** (`--ipd`).
- **Optical Effects**: Thin-lens DoF (`--lens-radius`, `--aperture-diameter`, `--focal-distance`), polygonal diaphragm blades & rotation, custom bokeh aperture mask images (`--aperture-map`), cosine-4th and cat's-eye vignetting (`--vignette`, `--cats-eye`), Scheimpflug tilt-shift (`--tilt`, `--shift`), and Brown–Conrady radial distortion (`--radial-distortion`).
- **Ray Differentials & Texture Pipeline**: Full `GpuRayDiff` propagation driving hardware anisotropic `tex2DGrad` (`maxAnisotropy=8`); 8-/16-bit PNG, EXR, HDR, DDS (18 DXGI/legacy + signed BC4S/BC5S/BC6H_SF16 + cubemaps/arrays), Classic/BigTIFF, **WebP** (`libwebp`), **KTX2 / Basis Universal** (BasisLZ/UASTC/HDR/Zstd → GPU BC7/BC6H), **UDIM** multi-tile lookup, independent U/V wrap (`repeat`/`clamp`/`mirror`), point filtering, and premultiplied-alpha + cascading **Toksvig normal mipmaps**.
- **Procedural Shader Graph VM**: Arbitrary-depth **20-node, 15-channel topological DAG** compiler & GPU VM (`EvalProceduralShadersKernel`) driving albedo, roughness, metallic, normal/bump, displacement, opacity, emission, clearcoat, sheen, iridescence, and SSS — with UV, object-space `Pref`, curvature, Embree 32-ray AO, UDN/RNM triplanar, and ray-cone anti-aliasing across PBRT, MaterialX, and USD.

### Production Passes, Post-Processing, Color Management & Studio Viewport
- **Compositing & Look-Dev Passes**: 18 selectable AOV modes (`--aov`), **OSL Light Path Expressions** (`--lpe "name=expr"`), **Light Groups** (`--light-groups`), **Cryptomatte 1.2.0** object/material IDs (`--cryptomatte`), **Holdout / Matte** (`--holdout-mat`), **Shadow Catcher** (`--shadow-catcher-mat`), transparent background alpha (`--transparent-bg`), per-object/per-light visibility, and 64-bit light/shadow linking.
- **AI Denoising**: Temporal & tiled **NVIDIA OptiX AI Denoiser** (using camera-space normals and 2D screen-space motion vectors) and **Intel OIDN 2.3.3** (CUDA GPU with auxiliary guide prefiltering).
- **Post-Processing & Color Management**: Jimenez post-exposure mipmap-pyramid HDR **Bloom** (soft knee, radius, scatter, Tier 3 tiled parity, EXR bake); **OpenColorIO v2.4.2** (`--ocio-config`) & 65³ hardware `tex3D` `.cube` LUTs (`--lut`); wide-gamut output (`sRGB`, `ACEScg`, `Rec.2020`, `Display P3`); **AgX** (`none`/`punchy`/`golden`), **ACES**, **Khronos PBR Neutral**, Reinhard, and Linear tonemappers; Bradford white balance (`--wb-temp`/`--wb-tint`) and Lift/Gamma/Gain/Contrast/Saturation/Hue grading.
- **Image I/O**: **OpenEXRCore v3.3.3** multi-layer EXR (`none`, `rle`, `zips`, `zip`, `piz`, `dwaa`; 16-bit HALF with float32 Cryptomatte/depth protection + camera/render/chromaticities metadata), plus 8-/16-bit PNG, JPEG, PFM, and Radiance `.hdr`.
- **Interactive GLFW + Dear ImGui Viewport**: Live physical sky/fog/material/light GPU updates, GPU `ProbeFilmPixel` click-to-focus autofocus & pixel inspector HUD, interactive crop marquee, animation timeline playback, target SPP/time auto-stop, drag-and-drop & native file dialogs, film aspect-ratio lock, and full-resolution multi-layer EXR export.

---

## Supported Scene & Asset Formats

| Category | Formats & Extensions | Highlights |
|---|---|---|
| **3D Scenes** | **PBRT v3/v4** (`.pbrt`), **glTF 2.0 / GLB** (`.gltf`, `.glb`), **OpenUSD** (`.usd`, `.usdc`, `.usdz`), **FBX** (`.fbx`), **Wavefront OBJ/MTL** (`.obj`), **PLY** (`.ply`), **STL** (`.stl`) | Full PBRT v4 materials (`coateddiffuse`, `coatedconductor`, `thindielectric`, `diffusetransmission`, `hair`, `subsurface`, `mix`, `interface`) & directives; glTF `KHR_materials_*`, Draco, `meshopt`, variants, skinning & `KHR_animation_pointer`; USD composition arcs (`LightUSD`) & MaterialX bindings; `ufbx` skeletal animation |
| **Materials & Shaders** | **MaterialX** (`.mtlx`), PBRT Texture Graphs | `pugixml` DOM parser, OpenPBR 1.0 & `standard_surface`, `<nodegraph>` compilation to GPU procedural DAG |
| **Textures** | `.png` (8/16-bit), `.jpg`, `.exr`, `.hdr`, `.pfm`, `.dds`, `.ktx2`, `.webp`, `.tif`/`.tiff`, UDIM (`<UDIM>`) | `libwebp`, `basis_universal` (BasisLZ/UASTC/HDR/Zstd), signed BC4S/BC5S/BC6H_SF16, Toksvig normal mips |
| **Volumes & Optics** | **OpenVDB** (`.vdb`), **NanoVDB** (`.nvdb`), `.vol`, **IES** (`.ies`), **PBRT / Zemax** lenses (`.dat`, `.zmx`) | Sparse FP16 brick storage, Type A/B/C photometry, multi-element spherical lens prescriptions |
| **Color & Output** | **OpenColorIO** (`.ocio`), `.cube` 3D LUTs; **OpenEXR** (multi-layer), 8/16-bit **PNG**, **JPEG**, **PFM**, **HDR** | OpenColorIO v2.4.2, OpenEXRCore v3.3.3 (`ZIP`/`PIZ`/`DWAA`/`RLE`, 16-bit HALF + float32 ID/depth) |

---

## Performance Highlights (NVIDIA GeForce RTX 3080)

| Scene | Resolution & SPP | Geometry / Assets | Throughput / Time |
|---|---:|---|---:|
| **Cornell Box** (`--benchmark`, 5-trial median) | `800×600 @ 64 spp` | 5.97K tris, OptiX | **431.74 Mrays/s** (`0.344 s`, sd `0.30 ms`) |
| **Materials** (`--benchmark`, 5-trial median) | `800×600 @ 64 spp` | Analytic & mesh BSDFs, OptiX | **291.14 Mrays/s** (`0.263 s`, sd `0.21 ms`) |
| **Breakfast Room** (PBRT v4) | `1280×720 @ 256 spp` | 270K tris, `.pfm` IBL, vMF guiding | **2.57 s** |
| **Transparent Machines 675** (PBRT v4) | `1280×560 @ 256 spp` | 1.58M tris, 32-bounce 4-λ HWSS BK7 | **2.36 s** |
| **Villa — Lights On** (PBRT v4) | `1280×568 @ 256 spp` | 5.03M eff. tris (147 instances), 38 lights | **75.55 Mrays/s** (`10.83 s`, 818M rays) |
| **Villa — Daylight** (PBRT v4) | `1280×618 @ 256 spp` | 5.03M eff. tris (147 instances), vMF guiding | **77.33 Mrays/s** (`11.26 s`, 870M rays) |
| **Watercolor** (PBRT v4) | `960×720 @ 256 spp` | **24.8M eff. tris**, 138 textures, 2 portals | **71.96 Mrays/s** (`15.51 s`, 1.12B rays) |

---

## Quickstart

### 1. Fetch Pinned Third-Party Dependencies
```powershell
# Windows (use a real Python 3.10+ interpreter, not the WindowsApps stub)
python scripts/fetch_deps.py
```
```bash
# Linux
python3 scripts/fetch_deps.py
```
Downloads pinned prebuilt/source dependencies into `third_party/`: **Embree 4**, **OIDN 2.3.3**, **OptiX headers**, **OpenEXR v3.3.3**, **Imath v3.1.12**, **libdeflate v1.18**, **OpenColorIO v2.4.2**, **GLFW 3.4**, **Dear ImGui v1.91.8**, **libwebp v1.5.0**, **basis_universal v2.0.2**, **pugixml v1.16**, **meshoptimizer v1.3**, **Draco 1.5.9**, **LightUSD v1.0.0**, **ufbx v0.23.1**, `stb`, `tinyexr`, `tinyobjloader`, `cgltf`, and `miniply`.

### 2. Configure & Build

**Windows (MSVC x64 + Ninja + CUDA 13.5):**
```powershell
cmake --preset windows-release          # Single-arch sm_86 -> build/
# or: cmake --preset windows-multi-arch # Multi-arch sm_75;86;89;90;100
cmake --build build
```

**Linux (GCC/Clang + Ninja + CUDA):**
```bash
cmake --preset linux-release
cmake --build build
```
Produces `momonga` (`momonga.exe`), `test_host`, and `test_core` in `build/`.

### 3. CLI & Interactive Usage

Run `.\build\momonga.exe --help` for the complete flag reference.

```powershell
# Interactive GLFW + ImGui studio preview (drag-and-drop scenes, click-to-focus, pixel HUD)
.\build\momonga.exe --scene showcase

# Render a PBRT v4 production scene with Z-Sobol, Mitchell filter, vMF guiding, AgX & OptiX AI denoising
.\build\momonga.exe --headless --file path/to/villa-daylight.pbrt `
  --width 1280 --height 618 --spp 256 --max-depth 10 --path-guiding 1 `
  --sampler zsobol --filter mitchell --denoise 1 --tonemap agx --wb-temp 6200 --exposure 2.4 `
  --output villa.png

# 4-wavelength HWSS spectral dispersion + GPU SPPM caustics
.\build\momonga.exe --headless --scene cornell --integrator sppm --sppm-photons 262144 `
  --spectral 1 --width 800 --height 600 --spp 64 --denoise 1 --output sppm_spectral.png

# Export ZIP-compressed 16-bit HALF multi-layer OpenEXR with LPEs, Light Groups & Cryptomatte 1.2.0
.\build\momonga.exe --headless --scene cornell --width 800 --height 600 --spp 128 `
  --sampler zsobol --filter mitchell --light-groups 1 --cryptomatte 1 `
  --lpe "direct_diff=C<RD>L" --lpe "indirect=C.+<RD>L" `
  --exr cornell.exr --exr-multilayer --exr-compression zip --exr-half 1 --output cornell.png

# Multi-trial headless GPU benchmark with warmup, mean/median/p95 & JSON/CSV export
.\build\momonga.exe --headless --scene cornell --width 800 --height 600 --spp 64 `
  --benchmark --bench-warmup 1 --bench-trials 5 --bench-json bench.json --output bench.png
```

### 4. Verification Suite

Momonga ships with a 6-gate automated verification suite (`scripts/verify.ps1`):
1. **Zero-Warning Release Build** (`momonga`, `test_host`, `test_core`)
2. **GPU Linter, Test-Signal Audit & Mandatory `ptxas` Spill Gate** (`scripts/check_gpu_rules.py` & `scripts/audit_test_signal.py` — **125 kernels, 0 bytes register spill**, 0 warnings, 90/90 strong-signal tests)
3. **`clang-format` Formatting Gate** (169 source/header files)
4. **Parallel `clang-tidy` Static Analysis Gate** (`WarningsAsErrors`)
5. **Host & GPU Physics/Parity Oracle Suites** (45 host loader/math/color/CLI tests in `test_host` + 45 GPU unbiasedness, white-furnace energy conservation, OptiX ↔ CWBVH8 parity, SPPM, ReSTIR, HWSS spectral, media, and motion-blur oracles in `test_core`)
6. **15-Configuration CUDA `compute-sanitizer` Matrix** (`memcheck`, `racecheck`, `initcheck`, `synccheck` across OptiX, CWBVH8, LBVH/PLOC, volumes, spectral HWSS, ReSTIR, textured glTF, SPPM, LPE/Cryptomatte, and Bloom/OCIO/EXR)

```powershell
powershell -ExecutionPolicy Bypass -File scripts/verify.ps1
```

---

## Repository Layout

| Directory | Contents |
|---|---|
| [`src/core/`](src/core/) | Strong `Point3f`/`Vec3f`/`Normal3f`, `Interval`/`EFloat`, `Quaternion`, `Transform`, `RayDifferential`, `DeviceBuffer`, `PinnedBuffer`, `MemoryArena` |
| [`src/accel/`](src/accel/) | OptiX backend & programs, Embree CWBVH8 builder/traversal, GPU LBVH/PLOC builder, extra-prim SAH BVH, GPU compute skinning, BVH cache |
| [`src/gpu/`](src/gpu/) | Wavefront SoA queues & split CUDA kernels, SPPM, ReSTIR DI/GI, vMF Path Guiding, SMS Caustics, OSL LPE compiler, mipmap Bloom |
| [`src/materials/`](src/materials/) | OpenPBR/PBRT v4 BSDFs, multiscatter & LTC LUTs, Chiang Hair, Guo `LayeredBxDF`, random-walk SSS, polarized Thin-Film, `MediumStack` |
| [`src/spectral/`](src/spectral/) | 4-λ HWSS spectral transport, Jakob–Hanika `RGB2Spec` 3D LUT, Sellmeier/Cauchy dispersion & spectral BSDF evaluation |
| [`src/lights/`](src/lights/) | Unified Light BVH, O(1) alias-table HDRI & portal lights, Hillaire physical sky LUT, IES Type A/B/C & gobo loader |
| [`src/media/`](src/media/) | OpenVDB/NanoVDB/`.vol` sparse FP16 brick loader, Miller spectral HDDA tracking, 5 phase functions, equiangular MIS |
| [`src/camera/`](src/camera/) | Multi-element `.dat`/`.zmx` lens compiler & realistic camera, thin-lens/fisheye/ODS/tilt-shift projections |
| [`src/scene/`](src/scene/) | PBRT v3/v4, glTF 2.0, OpenUSD, MaterialX, FBX, OBJ/MTL, PLY & STL loaders; texture/DDS/WebP/KTX2/UDIM; subdiv/displace; procedural DAG VM |
| [`src/color/`](src/color/) | OpenColorIO v2.4.2 integration, 65³ `tex3D` `.cube` LUTs, wide-gamut color spaces, AgX looks & Bradford WB |
| [`src/denoise/`](src/denoise/) | Temporal & tiled NVIDIA OptiX AI Denoiser and Intel OIDN 2.3.3 CUDA denoiser |
| [`src/display/`](src/display/) | OpenEXRCore v3.3.3 multi-layer I/O, 16-bit PNG/JPEG/PFM/HDR, multi-trial benchmark harness, GLFW + Dear ImGui studio viewport |
| [`tests/`](tests/) | 45 host unit tests (`test_host`) and 45 GPU physics/parity oracle tests (`test_core`) |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | Full engineering roadmap (P0.1–P5.2, all milestones completed) |

---

## License

Released under the [MIT License](LICENSE).
